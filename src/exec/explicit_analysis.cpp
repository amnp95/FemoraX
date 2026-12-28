#include "exec/explicit_analysis.hpp"
#include "exec/pieces.hpp"
#include "compile/distributed.hpp"
#include "compile/partition.hpp"
#include "parallel/comm.hpp"

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

#include "compile/batches.hpp"
#include "compile/embedded_beam_interface.hpp"
#include "compile/pile_setup.hpp"
#include "compile/local_time_stepping.hpp"
#include "compile/lts_levels.hpp"
#include "compile/registry.hpp"
#include "compile/uniform_damping_fit.hpp"
#include "exec/device_memory.hpp"
#include "exec/drm_load.hpp"
#include "exec/force_settings.hpp"
#include "exec/ground_motion.hpp"
#include "exec/internal_force.hpp"
#include "exec/progress.hpp"
#include "exec/recorders.hpp"
#include "exec/runtime.hpp"
#include "exec/tcl_time.hpp"
#include "exec/implicit_stage.hpp"
#include "exec/pml_explicit.hpp"
#include "exec/solved_contacts.hpp"
#include "io/h5.hpp"
#include "io/purpose_stages.hpp"

namespace femorax::exec {

namespace {

using Space = Kokkos::DefaultExecutionSpace;
using Index = std::int32_t;
using IVec = Kokkos::View<int*, Space>;
using CVec = Kokkos::View<std::int8_t*, Space>;

double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class T>
Kokkos::View<T*, Space> upload(const char* label, const std::vector<T>& h) {
  Kokkos::View<T*, Space> d(std::string(label), h.size());
  auto m = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < h.size(); ++i) m(i) = h[i];
  Kokkos::deep_copy(d, m);
  return d;
}

// Effective ground-motion load on equation q: -m * sum over active patterns acting in q's DOF.
KOKKOS_INLINE_FUNCTION double ground_load(double m, int dof_q, const Vec& accel, const IVec& dof,
                                          int npat) {
  double r = 0.0;
  for (int p = 0; p < npat; ++p)
    if (dof(p) == dof_q) r -= m * accel(p);
  return r;
}

// --- ExplicitDifference ----------------------------------------------------------------
// newStep: Utdot += dt * Utdotdot; Ut += dt * Utdot  (Vector::addVector(1.0, x, dt)).
// dtv: the step the velocity takes, dt except where the step changes (a dynamic purpose step: the mean of the two).
// skip: equations advanced elsewhere (the PML's stress equations, PmlExplicit::stress_step).
void ed_predict(const Vec& u, const Vec& vh, const Vec& a, double dt, double dtv, Index neq, const CVec& skip = CVec()) {
  const bool has_skip = skip.extent(0) > 0;
  Kokkos::parallel_for(
      "ed_predict", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq), KOKKOS_LAMBDA(const Index q) {
        if (has_skip && skip(q)) return;
        vh(q) += a(q) * dtv;
        u(q) += vh(q) * dt;
      });
}

// solve and update: a(n+1) = R / m; recorded v = vh + (dt/8) (3 a(n+1) + a(n)).
void ed_correct(const Vec& f, const Vec& m, const Vec& mg, const CVec& eq_dof, const Vec& g_accel, const IVec& g_dof,
                int npat, const Vec& vh, const Vec& a, const Vec& v_rec, double dt, Index neq, const CVec& skip) {
  const double halfT = dt * 0.125;
  const bool has_skip = skip.extent(0) > 0;
  Kokkos::parallel_for(
      "ed_correct", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq), KOKKOS_LAMBDA(const Index q) {
        if (has_skip && skip(q)) return;  // in a mass block (ed_block)
        const double R = -f(q) + ground_load(mg(q), eq_dof(q), g_accel, g_dof, npat);
        const double a_new = R / m(q);
        const double t = 3.0 * a_new + a(q);  // Utdotdot1 = 3 Udotdot + Utdotdot
        v_rec(q) = vh(q) + t * halfT;         // Utdot1 = Utdot + halfT * Utdotdot1
        a(q) = a_new;
      });
}

// --- CentralDifference -----------------------------------------------------------------
// newStep: garbage velocity Utdot = -c2 * Utm1 (the element damping force uses it).
void cd_garbage_velocity(const Vec& v_elem, const Vec& um, double c2, Index neq) {
  Kokkos::parallel_for(
      "cd_garbage", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq),
      KOKKOS_LAMBDA(const Index q) { v_elem(q) = um(q) * -c2; });
}

// Solve the diagonal system and update (CentralDifference::update, then Utm1 = Ut; Ut = U).
void cd_solve(const Vec& f, const Vec& m, const Vec& mg, const Vec& cm, const CVec& eq_dof, const Vec& g_accel,
              const IVec& g_dof, int npat, const Vec& u, const Vec& um, const Vec& v_rec,
              const Vec& a, double c2, double c3, double dt, Index neq, const CVec& skip) {
  const bool has_skip = skip.extent(0) > 0;
  Kokkos::parallel_for(
      "cd_solve", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq), KOKKOS_LAMBDA(const Index q) {
        if (has_skip && skip(q)) return;  // in a mass block (cd_block)
        // Utdotdot = -2 c3 Ut + c3 Utm1 (the garbage acceleration in the inertia term)
        const double ag = u(q) * (-2.0 * c3) + um(q) * c3;
        const double R = -f(q) - m(q) * ag + ground_load(mg(q), eq_dof(q), g_accel, g_dof, npat);
        const double A = m(q) * c3 + cm(q) * c2;  // tangent c3 M + c2 C, diagonal
        const double U = R / A;
        double Udot = U * 3.0;  // Udot = 3U - 4Ut + Utm1, then * c2
        Udot += u(q) * -4.0;
        Udot += um(q);
        Udot *= c2;
        const double Udotdot = (Udot - v_rec(q)) / dt;  // (Udot - Utdot) / dt
        um(q) = u(q);
        u(q) = U;
        v_rec(q) = Udot;
        a(q) = Udotdot;
      });
}

// CentralDifference with damped lumped constraint rows (docs/todo.md item 23): the update's left side holds the
// dominant lumping D of the lumped slots' alphaM masses (cm), the force their exact damping T^T diag(c) T v (the
// elements' and nodal masses' alphaM M on the expanded slots, contracted). With v the garbage velocity -c2 u(n-1)
// the two differ at rest and shift the equilibrium. f += (D - T^T diag(c) T) v gives the force D v as well, so
// both sides agree: CentralDifference with the lumped damping D for those rows, as for their lumped mass. v holds
// its slots expanded (the force evaluation did it); w is a work vector of the slots' length.
void cd_lumped_rows(const InternalForce& force, const Vec& f, const Vec& v, const Vec& w, const Vec& slot_alpha,
                    const Vec& eq_damping, Index neq) {
  const Index ns = static_cast<Index>(w.extent(0));
  Kokkos::parallel_for(
      "cd_lumped_rows_slots", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, ns), KOKKOS_LAMBDA(const Index i) {
        w(i) = i < neq ? 0.0 : slot_alpha(i - neq) * v(i);
      });
  force.contract_slots(w);  // w(q) = (T^T diag(c) T v)_q
  Kokkos::parallel_for(
      "cd_lumped_rows_force", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq), KOKKOS_LAMBDA(const Index q) {
        f(q) += eq_damping(q) * v(q) - w(q);
      });
}

// --- Mass blocks of exact constraints (rigid links, diaphragms; docs/design.md, "Exact
// constraints u = T q"): the equations coupled by T^T M T are solved per block with the
// inverse of the block's M (ExplicitDifference) or of c3 M + c2 C (CentralDifference),
// computed on the host once per stage; the diagonal kernels skip these equations. A block of any size (the
// compile step limits it): one thread per block, its work vectors in R and U (one slot per block equation).
struct MassBlocks {
  int count = 0;
  IVec start, eq;
  Kokkos::View<std::int64_t*, Space> offset;
  Vec M, inv;
  Vec R, U;       // [block equations]: each block's right-hand side and solution
  CVec in_block;  // [neq]: 1 for the equations of a block
  // On GPUs, for large blocks (OpenSees' exact pile tie: a few hundred equations a block): a warp a row and the
  // rows of every block in flight (lanes = simd_width(); row_block: each block equation's block). 1 on CPU
  // backends and for small blocks (rigid links, diaphragms): a team a block, one thread a row.
  int lanes = 1;
  IVec row_block;
  std::vector<double> host_inv;  // the inverses on the host, for the contacts
};

// The inverse of a symmetric positive definite matrix A (nb x nb, row major) by Cholesky;
// false when A is not positive definite.
bool invert_spd(int nb, const double* A, double* inv) {
  const auto n = static_cast<std::size_t>(nb);
  std::vector<double> Lv(n * n, 0.0), y(n), x(n);
  auto L = [&](int i, int j) -> double& { return Lv[static_cast<std::size_t>(i) * n + static_cast<std::size_t>(j)]; };
  for (int j = 0; j < nb; ++j) {
    double d = A[j * nb + j];
    for (int k = 0; k < j; ++k) d -= L(j, k) * L(j, k);
    if (!(d > 0.0)) return false;
    L(j, j) = std::sqrt(d);
    for (int i = j + 1; i < nb; ++i) {
      double v = A[i * nb + j];
      for (int k = 0; k < j; ++k) v -= L(i, k) * L(j, k);
      L(i, j) = v / L(j, j);
    }
  }
  for (int col = 0; col < nb; ++col) {  // solve L L^T x = e_col
    for (int i = 0; i < nb; ++i) {
      double r = i == col ? 1.0 : 0.0;
      for (int k = 0; k < i; ++k) r -= L(i, k) * y[static_cast<std::size_t>(k)];
      y[static_cast<std::size_t>(i)] = r / L(i, i);
    }
    for (int i = nb - 1; i >= 0; --i) {
      double r = y[static_cast<std::size_t>(i)];
      for (int k = i + 1; k < nb; ++k) r -= L(k, i) * x[static_cast<std::size_t>(k)];
      x[static_cast<std::size_t>(i)] = r / L(i, i);
    }
    for (int i = 0; i < nb; ++i) inv[i * nb + col] = x[static_cast<std::size_t>(i)];
  }
  return true;
}

MassBlocks upload_mass_blocks(const compile::Compiled& c) {
  MassBlocks b;
  const auto& mb = c.mass_blocks;
  b.count = static_cast<int>(mb.count());
  // The diagonal updates skip the blocks' equations and, with staged construction, the inactive ones (held).
  std::vector<std::int8_t> in(static_cast<std::size_t>(c.dofs.num_equations), 0);
  bool any = false;
  for (std::size_t q = 0; q < c.equation_active.size() && q < in.size(); ++q)
    if (!c.equation_active[q]) in[q] = 1, any = true;
  if (b.count == 0) {
    if (any) b.in_block = upload("in_block", in);
    return b;
  }
  b.start = upload("block_start", std::vector<int>(mb.start.begin(), mb.start.end()));
  b.eq = upload("block_eq", std::vector<int>(mb.eq.begin(), mb.eq.end()));
  b.offset = upload("block_offset", mb.offset);
  b.M = upload("block_M", mb.M);
  b.inv = Vec("block_inverse", mb.M.size());
  b.R = Vec("block_R", mb.eq.size());
  b.U = Vec("block_U", mb.eq.size());
  for (const auto q : mb.eq) in[static_cast<std::size_t>(q)] = 1;
  b.in_block = upload("in_block", in);
  if (simd_width() > 1 && static_cast<double>(mb.eq.size()) >= 32.0 * static_cast<double>(b.count)) {
    b.lanes = simd_width();
    std::vector<int> rb(mb.eq.size());
    for (std::size_t k = 0; k < mb.count(); ++k)
      for (int r = mb.start[k]; r < mb.start[k + 1]; ++r) rb[static_cast<std::size_t>(r)] = static_cast<int>(k);
    b.row_block = upload("block_row_block", rb);
  }
  return b;
}

// The blocks' inverses for a stage: of M (c3 = 0) or of c3 M + c2 C.
void prepare_mass_blocks(const compile::Compiled& c, MassBlocks& b, double c3, double c2, const std::string& stage) {
  if (b.count == 0) return;
  const auto& mb = c.mass_blocks;
  std::vector<double> inv(mb.M.size());
  for (std::size_t k = 0; k < mb.count(); ++k) {
    const int nb = mb.start[k + 1] - mb.start[k];
    std::vector<double> A(static_cast<std::size_t>(nb) * static_cast<std::size_t>(nb));
    for (int i = 0; i < nb * nb; ++i) {
      const auto o = static_cast<std::size_t>(mb.offset[k] + i);
      A[i] = c3 == 0.0 ? mb.M[o] : c3 * mb.M[o] + c2 * mb.C[o];
    }
    if (!invert_spd(nb, A.data(), inv.data() + mb.offset[k])) {
      const auto q = mb.eq[static_cast<std::size_t>(mb.start[k])];
      std::string node = "?";
      for (std::int32_t i = 0; i < c.dofs.num_nodes() && node == "?"; ++i)
        for (int d = 0; d < c.dofs.ndf[static_cast<std::size_t>(i)]; ++d)
          if (c.dofs.equation(i, d) == q) node = std::to_string(c.dofs.node_tag[static_cast<std::size_t>(i)]);
      throw io::ModelError("stage \"" + stage + "\": the mass of the rigidly constrained group at node " + node +
                           " is not positive definite: an explicit stage needs mass on every free DOF (give the "
                           "master or its slaves mass, including rotary inertia where they rotate)");
    }
  }
  auto h = Kokkos::create_mirror_view(b.inv);
  for (std::size_t i = 0; i < inv.size(); ++i) h(i) = inv[i];
  Kokkos::deep_copy(b.inv, h);
  b.host_inv = std::move(inv);
}

// The blocks' kernels: a team of threads per block, its threads splitting the block's rows; each row's sum runs
// over the block's columns in order on one thread, so the bits do not depend on the team's size (one thread a team on
// CPU backends, as one thread a block before). A pile with OpenSees' exact tie makes a block of a few hundred
// equations (docs/design.md, "The pile interface").
using BlockTeam = Kokkos::TeamPolicy<Space>::member_type;

// The blocks' kernels with a warp a row (MassBlocks::lanes > 1, GPUs and large blocks): two launches, the
// right-hand sides of every block's rows, then the products with the inverses and the updates; each row's sum
// split over the lanes (lane l the columns l, l + V, ...), combined by Kokkos' vector reduction in a fixed order.
int block_rows_per_team(int lanes) { return std::max(1, 256 / lanes); }

void ed_block_lanes(const MassBlocks& b, const Vec& f, const CVec& eq_dof, const Vec& g_accel, const IVec& g_dof,
                    int npat, const Vec& vh, const Vec& a, const Vec& v_rec, double dt) {
  const double halfT = dt * 0.125;
  const auto st = b.start, eq = b.eq, rb = b.row_block;
  const auto off = b.offset;
  const auto M = b.M, inv = b.inv, R = b.R;
  const int V = b.lanes, T = block_rows_per_team(V);
  const int nrow = static_cast<int>(eq.extent(0));
  const int league = (nrow + T - 1) / T;
  Kokkos::parallel_for(
      "ed_block_rhs", Kokkos::TeamPolicy<Space>(league, T, V), KOKKOS_LAMBDA(const BlockTeam& team) {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T), [&](const int r) {
          const int row = team.league_rank() * T + r;
          if (row >= nrow) return;
          const int k = rb(row);
          const int s0 = st(k), nb = st(k + 1) - s0, i = row - s0;
          const auto o = off(k);
          double sum = 0.0;
          Kokkos::parallel_reduce(
              Kokkos::ThreadVectorRange(team, nb),
              [&](const int j, double& s) { s += ground_load(M(o + i * nb + j), eq_dof(eq(s0 + j)), g_accel, g_dof, npat); },
              sum);
          Kokkos::single(Kokkos::PerThread(team), [&]() { R(row) = -f(eq(row)) + sum; });
        });
      });
  Kokkos::parallel_for(
      "ed_block_solve", Kokkos::TeamPolicy<Space>(league, T, V), KOKKOS_LAMBDA(const BlockTeam& team) {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T), [&](const int r) {
          const int row = team.league_rank() * T + r;
          if (row >= nrow) return;
          const int k = rb(row);
          const int s0 = st(k), nb = st(k + 1) - s0, i = row - s0;
          const auto o = off(k);
          double a_new = 0.0;
          Kokkos::parallel_reduce(
              Kokkos::ThreadVectorRange(team, nb), [&](const int j, double& s) { s += inv(o + i * nb + j) * R(s0 + j); },
              a_new);
          Kokkos::single(Kokkos::PerThread(team), [&]() {
            const int q = eq(row);
            v_rec(q) = vh(q) + (3.0 * a_new + a(q)) * halfT;
            a(q) = a_new;
          });
        });
      });
}

void cd_block_lanes(const MassBlocks& b, const Vec& f, const CVec& eq_dof, const Vec& g_accel, const IVec& g_dof,
                    int npat, const Vec& u, const Vec& um, const Vec& v_rec, const Vec& a, double c2, double c3,
                    double dt) {
  const auto st = b.start, eq = b.eq, rb = b.row_block;
  const auto off = b.offset;
  const auto M = b.M, inv = b.inv, R = b.R, U = b.U;
  const int V = b.lanes, T = block_rows_per_team(V);
  const int nrow = static_cast<int>(eq.extent(0));
  const int league = (nrow + T - 1) / T;
  Kokkos::parallel_for(
      "cd_block_rhs", Kokkos::TeamPolicy<Space>(league, T, V), KOKKOS_LAMBDA(const BlockTeam& team) {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T), [&](const int r) {
          const int row = team.league_rank() * T + r;
          if (row >= nrow) return;
          const int k = rb(row);
          const int s0 = st(k), nb = st(k + 1) - s0, i = row - s0;
          const auto o = off(k);
          double sum = 0.0;
          Kokkos::parallel_reduce(
              Kokkos::ThreadVectorRange(team, nb),
              [&](const int j, double& s) {
                const int qj = eq(s0 + j);
                const double ag = u(qj) * (-2.0 * c3) + um(qj) * c3;
                const double mij = M(o + i * nb + j);
                s += -mij * ag + ground_load(mij, eq_dof(qj), g_accel, g_dof, npat);
              },
              sum);
          Kokkos::single(Kokkos::PerThread(team), [&]() { R(row) = -f(eq(row)) + sum; });
        });
      });
  Kokkos::parallel_for(
      "cd_block_solve", Kokkos::TeamPolicy<Space>(league, T, V), KOKKOS_LAMBDA(const BlockTeam& team) {
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, T), [&](const int r) {
          const int row = team.league_rank() * T + r;
          if (row >= nrow) return;
          const int k = rb(row);
          const int s0 = st(k), nb = st(k + 1) - s0, i = row - s0;
          const auto o = off(k);
          double x = 0.0;
          Kokkos::parallel_reduce(
              Kokkos::ThreadVectorRange(team, nb), [&](const int j, double& s) { s += inv(o + i * nb + j) * R(s0 + j); }, x);
          Kokkos::single(Kokkos::PerThread(team), [&]() {
            U(row) = x;
            const int q = eq(row);
            double Udot = x * 3.0;
            Udot += u(q) * -4.0;
            Udot += um(q);
            Udot *= c2;
            const double Udotdot = (Udot - v_rec(q)) / dt;
            um(q) = u(q);
            u(q) = x;
            v_rec(q) = Udot;
            a(q) = Udotdot;
          });
        });
      });
}

// ExplicitDifference on the blocks: a(n+1) = M^-1 (-f + loads), as ed_correct per equation.
void ed_block(const MassBlocks& b, const Vec& f, const CVec& eq_dof, const Vec& g_accel, const IVec& g_dof, int npat,
              const Vec& vh, const Vec& a, const Vec& v_rec, double dt) {
  if (b.count == 0) return;
  if (b.lanes > 1) return ed_block_lanes(b, f, eq_dof, g_accel, g_dof, npat, vh, a, v_rec, dt);
  const double halfT = dt * 0.125;
  const auto st = b.start, eq = b.eq;
  const auto off = b.offset;
  const auto M = b.M, inv = b.inv, R = b.R;
  Kokkos::parallel_for(
      "ed_block", Kokkos::TeamPolicy<Space>(b.count, Kokkos::AUTO), KOKKOS_LAMBDA(const BlockTeam& team) {
        const int k = team.league_rank();
        const int s0 = st(k), nb = st(k + 1) - s0;
        const auto o = off(k);
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nb), [&](const int i) {
          double r = -f(eq(s0 + i));
          for (int j = 0; j < nb; ++j) r += ground_load(M(o + i * nb + j), eq_dof(eq(s0 + j)), g_accel, g_dof, npat);
          R(s0 + i) = r;
        });
        team.team_barrier();
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nb), [&](const int i) {
          double a_new = 0.0;
          for (int j = 0; j < nb; ++j) a_new += inv(o + i * nb + j) * R(s0 + j);
          const int q = eq(s0 + i);
          v_rec(q) = vh(q) + (3.0 * a_new + a(q)) * halfT;
          a(q) = a_new;
        });
      });
}

// CentralDifference on the blocks: U = (c3 M + c2 C)^-1 R, then cd_solve's updates (each row its own equation only,
// so after the barrier a row may update its equation while others still read R).
void cd_block(const MassBlocks& b, const Vec& f, const CVec& eq_dof, const Vec& g_accel, const IVec& g_dof, int npat,
              const Vec& u, const Vec& um, const Vec& v_rec, const Vec& a, double c2, double c3, double dt) {
  if (b.count == 0) return;
  if (b.lanes > 1) return cd_block_lanes(b, f, eq_dof, g_accel, g_dof, npat, u, um, v_rec, a, c2, c3, dt);
  const auto st = b.start, eq = b.eq;
  const auto off = b.offset;
  const auto M = b.M, inv = b.inv, R = b.R, U = b.U;
  Kokkos::parallel_for(
      "cd_block", Kokkos::TeamPolicy<Space>(b.count, Kokkos::AUTO), KOKKOS_LAMBDA(const BlockTeam& team) {
        const int k = team.league_rank();
        const int s0 = st(k), nb = st(k + 1) - s0;
        const auto o = off(k);
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nb), [&](const int i) {
          double r = -f(eq(s0 + i));
          for (int j = 0; j < nb; ++j) {
            const int qj = eq(s0 + j);
            const double ag = u(qj) * (-2.0 * c3) + um(qj) * c3;
            const double mij = M(o + i * nb + j);
            r += -mij * ag + ground_load(mij, eq_dof(qj), g_accel, g_dof, npat);
          }
          R(s0 + i) = r;
        });
        team.team_barrier();
        Kokkos::parallel_for(Kokkos::TeamThreadRange(team, nb), [&](const int i) {
          double x = 0.0;
          for (int j = 0; j < nb; ++j) x += inv(o + i * nb + j) * R(s0 + j);
          U(s0 + i) = x;
          const int q = eq(s0 + i);
          double Udot = x * 3.0;
          Udot += u(q) * -4.0;
          Udot += um(q);
          Udot *= c2;
          const double Udotdot = (Udot - v_rec(q)) / dt;
          um(q) = u(q);
          u(q) = x;
          v_rec(q) = Udot;
          a(q) = Udotdot;
        });
      });
}

// --- Local time stepping (docs/design.md; compile/local_time_stepping.hpp, the host reference)
// One substep of the stabilized leapfrog LTS from the force f at the mixed field (the coarse
// equations at u_n, the fine ones at z_k): g = (loads - f - ext) / m = -(w + A Pi_f z_k), then
//   k = 0: z_1 = u_n + c g (c = 1/2 tau^2 2p^2/(omega delta)), z_0 = u_n;
//   k > 0: z_{k+1} = (1 + beta_k) z_k - beta_k z_{k-1} + c g (c = tau^2 2p^2/omega beta_{k+1/2});
// and the next mixed field into u.
void lts_substep(bool first, double a1, double a2, double c, const Vec& f, const Vec& ext, const Vec& m,
                 const Vec& mg, const CVec& eq_dof, const Vec& g_accel, const IVec& g_dof, int npat, const CVec& fine,
                 const Vec& un, const Vec& z, const Vec& zp, const Vec& u, Index neq) {
  Kokkos::parallel_for(
      "lts_substep", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq), KOKKOS_LAMBDA(const Index q) {
        const double g = (-f(q) - ext(q) + ground_load(mg(q), eq_dof(q), g_accel, g_dof, npat)) / m(q);
        if (first) {
          zp(q) = un(q);
          z(q) = un(q) + c * g;
        } else {
          const double next = a1 * z(q) - a2 * zp(q) + c * g;
          zp(q) = z(q);
          z(q) = next;
        }
        u(q) = fine(q) ? z(q) : un(q);
      });
}

// --- Uniform damping under LTS (docs/design.md, "Local time stepping", step 4, Uniform damping).
// The scheme: u'' = -Q [A_u u_n - M^-1 B^T C r_n] with Q = Q(dt^2 A_u Pi_f), A_u the unrelaxed
// operator (each damped element at its stiffness of the limit dT -> 0), and the filters r driven by
// the strain of u~ = Q* u_n, the adjoint of the force's polynomial. Every operator product is a
// difference of two force evaluations of the elements touching a fine equation, taken from the
// committed state with a step context whose dT is negligible (the "elastic" context: the filters'
// stiffness multiplier is then its limit, and the difference of two evaluations is A_u times the
// difference of the fields; no kernel or physics change).

// out = a + s (b - c)
void ltsu_combine(const Vec& a, double s, const Vec& b, const Vec& c, const Vec& out, Index neq) {
  Kokkos::parallel_for(
      "ltsu_combine", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq),
      KOKKOS_LAMBDA(const Index q) { out(q) = a(q) + s * (b(q) - c(q)); });
}

// out = a - b (out may be b)
void ltsu_diff(const Vec& a, const Vec& b, const Vec& out, Index neq) {
  Kokkos::parallel_for(
      "ltsu_diff", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq),
      KOKKOS_LAMBDA(const Index q) { out(q) = a(q) - b(q); });
}

// u = s un
void ltsu_scale(const Vec& un, double s, const Vec& u, Index neq) {
  Kokkos::parallel_for(
      "ltsu_scale", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq),
      KOKKOS_LAMBDA(const Index q) { u(q) = s * un(q); });
}

// The elastic pass on the fine equations, for u~ = Q* u_n = u_n - N A_u u_n (N acts on the fine
// equations only). First: w = Pi_f A_u u_n = (f0(2 u_n) - f0(u_n)) / m on the fine equations,
// d_1 = -c w, y_1 = c u_n (c = 1/2 tau^2 2p^2/(omega delta)); then the field u_n + d_1.
void ltsu_first(double c, const Vec& t2, const Vec& t0, const Vec& m, const CVec& fine, const Vec& un, const Vec& w,
                const Vec& d, const Vec& dp, const Vec& y, const Vec& yp, const Vec& u, Index neq) {
  Kokkos::parallel_for(
      "ltsu_first", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq), KOKKOS_LAMBDA(const Index q) {
        w(q) = fine(q) ? (t2(q) - t0(q)) / m(q) : 0.0;
        dp(q) = 0.0;
        d(q) = -c * w(q);
        yp(q) = 0.0;
        y(q) = c * un(q);
        u(q) = un(q) + d(q);
      });
}

// Then, from tk = f0(u_n + d_k): y_{k+1} = (1 + beta) y_k - beta y_{k-1} + c (u_n + d_k) and
// d_{k+1} = (1 + beta) d_k - beta d_{k-1} - c (w + A_u Pi_f d_k) on the fine equations
// (c = tau^2 2p^2/omega beta_{k+1/2}); the next field u_n + d_{k+1}.
void ltsu_next(double a1, double a2, double c, const Vec& tk, const Vec& t0, const Vec& m, const CVec& fine,
               const Vec& un, const Vec& w, const Vec& d, const Vec& dp, const Vec& y, const Vec& yp, const Vec& u,
               Index neq) {
  Kokkos::parallel_for(
      "ltsu_next", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq), KOKKOS_LAMBDA(const Index q) {
        const double ynext = a1 * y(q) - a2 * yp(q) + c * (un(q) + d(q));
        yp(q) = y(q);
        y(q) = ynext;
        const double g = fine(q) ? w(q) + (tk(q) - t0(q)) / m(q) : 0.0;
        const double dnext = a1 * d(q) - a2 * dp(q) - c * g;
        dp(q) = d(q);
        d(q) = dnext;
        u(q) = un(q) + d(q);
      });
}

// u~ = 2 / dt^2 y_p on the fine equations, u_n elsewhere (the identity gives u_n there; taken
// exactly, so the elements away from the fine equations see u_n itself); the field u~.
void ltsu_utilde(double s, const Vec& y, const CVec& fine, const Vec& un, const Vec& ut, const Vec& u, Index neq) {
  Kokkos::parallel_for(
      "ltsu_utilde", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq), KOKKOS_LAMBDA(const Index q) {
        ut(q) = fine(q) ? s * y(q) : un(q);
        u(q) = ut(q);
      });
}

// CentralDifference after the LTS substeps, with mass damping in this coarse update only
// (docs/design.md, "Local time stepping", step 4; compile::lts_step_outer_damping):
// (1 + d) u(n+1) = 2 z_p - (1 - d) u(n-1), d = dt/2 C/M per equation (C = alphaM M, diagonal);
// without damping u(n+1) = -u(n-1) + 2 z_p. Then the velocity and acceleration as cd_solve.
void cd_lts_finish(const Vec& z, const Vec& un, const Vec& u, const Vec& um, const Vec& v_rec, const Vec& a,
                   const Vec& m, const Vec& cm, double c2, double dt, Index neq) {
  Kokkos::parallel_for(
      "cd_lts_finish", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq), KOKKOS_LAMBDA(const Index q) {
        const double d = 0.5 * dt * cm(q) / m(q);
        const double U = d == 0.0 ? -um(q) + 2.0 * z(q) : (2.0 * z(q) - (1.0 - d) * um(q)) / (1.0 + d);
        double Udot = U * 3.0;
        Udot += un(q) * -4.0;
        Udot += um(q);
        Udot *= c2;
        const double Udotdot = (Udot - v_rec(q)) / dt;
        um(q) = un(q);
        u(q) = U;
        v_rec(q) = Udot;
        a(q) = Udotdot;
      });
}

// ExplicitDifference after the LTS substeps: the step's acceleration 2 (z_p - u) / dt^2 in
// place of R / m, then as ed_correct.
void ed_lts_finish(const Vec& z, const Vec& un, const Vec& u, const Vec& vh, const Vec& a, const Vec& v_rec,
                   double dt, Index neq) {
  const double halfT = dt * 0.125, s = 2.0 / (dt * dt);
  Kokkos::parallel_for(
      "ed_lts_finish", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq), KOKKOS_LAMBDA(const Index q) {
        const double a_new = (z(q) - un(q)) * s;
        u(q) = un(q);
        v_rec(q) = vh(q) + (3.0 * a_new + a(q)) * halfT;
        a(q) = a_new;
      });
}

// Rayleigh stiffness damping in explicit stages. Beams, braces and shells refuse it in every explicit stage
// (docs/design.md, "Beams", step 4, and "Structures": it cuts the stable step and gives spurious damping forces in
// yielding frames). Every
// element refuses it with CentralDifference (docs/todo.md item 24): its update solves the diagonal c3 M + c2 C with the
// lumped alphaM part of C only, so stiffness damping would act on a lagged velocity and grow without bound at steps the
// stable-step check accepts (OpenSees solves the full c3 M + c2 C there); check_supported refuses it for model files
// too. ExplicitDifference takes it on solids: its stable step includes it. Implicit stages take it everywhere.
void check_stiffness_damping(const io::Model& model, const compile::Compiled& c, const io::AnalysisStep& an) {
  if (!io::is_explicit(an.integrator)) return;
  const bool cd = an.integrator == io::Integrator::CentralDifference;
  for (const auto& b : c.batches) {
    if (b.element == io::ElementType::Link) continue;  // no damping of its own
    const bool beam = io::uses_section(b.element) || b.element == io::ElementType::Cable;
    if (!beam && !cd) continue;
    for (const auto& ps : b.params) {
      const auto& g = model.elements[static_cast<std::size_t>(ps.group)];
      // A truss without -doRayleigh adds no damping force at all (OpenSees' default).
      if (b.element == io::ElementType::TrussSection && !g.truss.do_rayleigh) continue;
      if (ps.damping.betaK == 0.0 && ps.damping.betaKinit == 0.0 && ps.damping.betaKcomm == 0.0) continue;
      const std::string what = "stage \"" + an.name + "\": element group \"" + g.id + "\" (" + io::to_string(g.type) +
                               ") has Rayleigh stiffness damping, ";
      if (beam)
        throw io::ModelError(what + "which FemoraX refuses on beams, braces, cables and shells in explicit stages (it cuts the "
                                    "stable step and gives spurious damping forces in yielding structures); use "
                                    "mass-proportional damping "
                                    "(docs/design.md, \"Structures\")");
      throw io::ModelError(what + "which CentralDifference cannot apply: its update solves the mass-proportional "
                                  "damping only (OpenSees solves the full c3 M + c2 C), and the stiffness terms would "
                                  "act on a lagged velocity and grow without bound; use ExplicitDifference, whose stable "
                                  "step includes stiffness damping, or mass-proportional damping only");
    }
  }
}

// Links must not set the time step (docs/design.md, "Cables, links and yielding steel"): alone they must allow this many times
// the step of the rest of the model.
constexpr double kLinkMargin = 3.0;
// Above this share of its own stable step a cable that goes slack and tight again gains energy (Cable3d's tests).
constexpr double kCableStepRatio = 0.2;

[[noreturn]] void refuse_stiff_link(const io::Model& model, const compile::Compiled& c, const InternalForce& force,
                                    const parallel::Comm& comm, const io::AnalysisStep& an, ExplicitScheme scheme, double link_dt,
                                    double rest_dt) {
  const auto dts = force.element_critical_dts(scheme);
  io::Tag tag = -1;
  for (std::size_t b = 0; b < c.batches.size() && tag < 0; ++b)
    if (c.batches[b].element == io::ElementType::Link)
      for (std::size_t e = 0; e < dts[b].size() && tag < 0; ++e)
        if (dts[b][e] == link_dt) tag = c.batches[b].tag[e];
  tag = static_cast<io::Tag>(comm.max(static_cast<double>(tag)));
  std::string group;
  for (const auto& g : model.elements)
    if (g.type == io::ElementType::Link && std::find(g.tags.begin(), g.tags.end(), tag) != g.tags.end()) group = g.id;
  char msg[512];
  std::snprintf(msg, sizeof(msg),
                "stage \"%s\": link %lld (element group \"%s\") is too stiff for an explicit stage: alone it allows steps of up to "
                "%.3g, the rest of the model %.3g, and a link must allow %.0f times the rest's so that it does not shorten the "
                "step. Give its springs at most %.2g of their stiffness, or its nodes more mass, or tie the nodes rigidly",
                an.name.c_str(), static_cast<long long>(tag), group.c_str(), link_dt, rest_dt, kLinkMargin,
                (link_dt / (kLinkMargin * rest_dt)) * (link_dt / (kLinkMargin * rest_dt)));
  throw io::ModelError(msg);
}

// Every free DOF of an explicit stage needs mass (docs/design.md, "Structures", rule 5):
// names the first node and DOF without it.
void check_masses(const compile::Compiled& c, const io::AnalysisStep& an) {
  for (std::int32_t node = 0; node < c.dofs.num_nodes(); ++node)
    for (int d = 0; d < c.dofs.ndf[static_cast<std::size_t>(node)]; ++d) {
      const std::int32_t q = c.dofs.equation(node, d);
      // A constrained DOF's slot (embedded node): its mass is on its host's equations.
      if (q >= 0 && q < c.dofs.num_equations && !(c.lumped_mass[static_cast<std::size_t>(q)] > 0.0) &&
          (c.equation_active.empty() || c.equation_active[static_cast<std::size_t>(q)]))
        throw io::ModelError("stage \"" + an.name + "\": node " + std::to_string(c.dofs.node_tag[static_cast<std::size_t>(node)]) +
                             " DOF " + std::to_string(d + 1) +
                             " has no mass: an explicit stage needs mass on every free DOF (give its elements a "
                             "density, or add a nodal mass)");
    }
}

bool all_finite(const Vec& u) {
  int bad = 0;
  Kokkos::parallel_reduce(
      "nan_check", Kokkos::RangePolicy<Space>(0, static_cast<int>(u.extent(0))),
      KOKKOS_LAMBDA(const int q, int& b) {
        if (!Kokkos::isfinite(u(q))) ++b;  // count (a Max reduction starts at INT_MIN)
      },
      bad);
  return bad == 0;
}

std::string gb(std::int64_t b) {
  char s[32];
  std::snprintf(s, sizeof(s), "%.2f GB", static_cast<double>(b) / 1e9);
  return s;
}

}  // namespace

std::int64_t estimate_device_bytes(const io::Model& model, const compile::Compiled& c) {
  const std::int64_t neq = c.dofs.num_equations;
  std::int64_t nslots = 0, geometry = 0, tangents = 0;
  bool non_spd = false;
  for (const auto& b : c.batches) {
    nslots += static_cast<std::int64_t>(b.ndof) * b.padded;
    geometry += b.geometry_bytes();
    tangents += static_cast<std::int64_t>(b.tangent_doubles) * b.padded * 8;
    if (b.tangent != TangentSymmetry::SymmetricPositiveDefinite &&
        b.tangent != TangentSymmetry::SymmetricPositiveSemidefinite)
      non_spd = true;
  }
  std::int64_t bytes = compile::memory_estimate_bytes(c);
  bytes += SlotGather::bytes_for(nslots, nslots, neq);  // gather: slots, their list, each equation's start
  bytes += geometry;                        // geometry cache and element constants
  bytes += 3 * neq * 8;                     // velocity, previous displacement, acceleration
  bool implicit = false, gmres = non_spd;
  for (const auto& s : model.process)
    if (const auto* a = std::get_if<io::AnalysisStep>(&s.step); a && !io::is_explicit(a->integrator)) {
      implicit = true;
      // A static stage has no mass term: a semi-definite tangent gives a non-SPD operator.
      if (a->type == io::AnalysisType::Static) gmres = gmres || tangents > 0;
    } else if (std::holds_alternative<io::GravityStep>(s.step)) {  // purpose stages: their detailed stages
      implicit = true;
    } else if (const auto* sl = std::get_if<io::StaticStep>(&s.step)) {
      implicit = true;
      if (sl->solution == io::StaticSolution::Krylov) gmres = gmres || tangents > 0;
    } else if (const auto* d = std::get_if<io::DynamicStep>(&s.step); d && d->scheme == io::DynamicScheme::Implicit) {
      implicit = true;
    }
  if (implicit) {
    bytes += 10 * neq * 8;  // Newmark predictor, increment, residual, M r (3), work
    bytes += 7 * neq * 8;   // CG (4), its initial guess, Jacobi diagonal and inverse
    bytes += tangents;      // stored Gauss-point tangents
    if (gmres) bytes += (2 * 30 + 3) * neq * 8;  // GMRES(30): basis V, Z, w, r
  }
  bytes += Recorders::device_bytes_estimate(model, c);
  // Contacts solved in the step: their terms twice (by contact and by equation) and 29 values each.
  bytes += static_cast<std::int64_t>(c.contacts.eq.size()) * (9 * 8 + 3 * 4) + static_cast<std::int64_t>(c.contacts.count()) * (29 * 8 + 2 * 4);
  for (const auto& p : model.drm_patterns) {  // host work only: the header and the matching
    const io::DrmFile f = io::read_drm_header(p.path);
    const compile::DrmSetup s = compile::setup_drm(p, f, c);
    std::int64_t dofs = 0;
    for (const auto& e : s.elements) dofs += c.batches[static_cast<std::size_t>(e.batch)].ndof;
    const auto nodes = static_cast<std::int64_t>(s.node.size());
    bytes += DrmLoad::device_bytes(nodes, dofs, DrmLoad::window_samples(nodes, f.samples), c.dofs.num_equations);
    // The DRM elements' own states (Uniform-damped elastic): both sides, both buffers.
    for (const auto& e : s.elements) bytes += 2 * 2 * static_cast<std::int64_t>(c.batches[static_cast<std::size_t>(e.batch)].nstate) * 8;
    bytes += 3 * nodes * 8;  // the free field's velocity
  }
  return bytes;
}

// What a run on several processes does not take yet (docs/design.md, "Multi-node: the plan").
[[noreturn]] void refuse_on_pieces(const std::string& what) {
  throw io::UnsupportedComponent("unsupported component: " + what + " in a run on several processes (not yet; run it on one process)");
}

void check_pieces(const io::Model& model, const RunOptions& opt) {
  if (opt.local_time_stepping) refuse_on_pieces("local time stepping");
  // The spring's elements, or interfaces that the distributed setup has already tied as OpenSees does.
  const bool spring = std::any_of(model.elements.begin(), model.elements.end(), [](const auto& g) { return g.type == io::ElementType::PileSpring; });
  if (spring || opt.pile_spring) refuse_on_pieces("FemoraX's pile spring (a developer option)");
}

namespace {
RunReport run(const io::Model& model, const RunOptions& opt, const compile::DistributedPiece* given);
}  // namespace

RunReport run_model(const io::Model& model, const RunOptions& opt) { return run(model, opt, nullptr); }

RunReport run_model(const compile::DistributedPiece& piece, const RunOptions& opt) { return run(piece.model, opt, &piece); }

namespace {
RunReport run(const io::Model& model, const RunOptions& opt, const compile::DistributedPiece* given) {
  // Several processes (docs/design.md, "Multi-node: the plan"): one prints.
  const parallel::Comm& comm = parallel::Comm::world();
  if ((opt.verbose || opt.progress) && comm.size() > 1 && comm.rank() != 0) {
    RunOptions quiet = opt;
    quiet.verbose = false;
    quiet.progress = false;
    return run(model, quiet, given);
  }
  // Pile-soil interfaces: OpenSees' EmbeddedBeamInterfaceP in exact form (docs/design.md, "The pile interface"):
  // the setup ties the piles' beam DOFs to the soil in a copy of the model, which then runs as any other. The distributed
  // setup has done it.
  const auto report_piles = [&](const std::vector<compile::EbipSetup>& faces, const std::string& setup) {
    if (!opt.verbose) return;
    // With Femora's progress records the full line goes to its log, a short one to its screen (exec/progress.hpp).
    const Progress progress(opt.progress);
    for (const auto& f : faces) {
      progress.line("femorax: pile interface %s (OpenSees' EmbeddedBeamInterfaceP, exact): %d points, %d beam nodes, "
                    "%d soil nodes, the tie's condition %.1e%s\n",
                    f.name.c_str(), f.points, f.beam_nodes, f.solid_nodes, f.condition, setup.c_str());
      if (progress.enabled())
        std::printf("femorax: Pile interface %s: %d points tie %d pile nodes to %d soil nodes\n", f.name.c_str(),
                    f.points, f.beam_nodes, f.solid_nodes);
      for (const auto& w : f.warnings) std::printf("femorax: warning: %s\n", w.c_str());
    }
  };
  if (given) report_piles(given->pile_interfaces, "");
  if (!model.pile_interfaces.empty() && !opt.pile_spring) {
    io::Model tied = model;
    const double t0 = now();
    const auto faces = compile::add_embedded_beam_interfaces(tied);
    char setup[32];
    std::snprintf(setup, sizeof setup, ", setup %.2f s", now() - t0);
    report_piles(faces, setup);
    return run_model(tied, opt);
  }
  // FemoraX's measured spring (a developer option): the setup adds the piles' springs and virtual nodes to a copy
  // of the model (docs/design.md, "Embedded piles").
  if (!model.pile_interfaces.empty()) {
    io::Model with_springs = model;
    const double t0 = now();
    const auto piles = compile::add_pile_springs(with_springs);
    std::size_t solved = 0;
    for (const auto& p : piles) solved += p.table_reused ? 0 : 1;
    if (opt.verbose)
      std::printf("femorax: pile interfaces: %zu piles, %zu patch problems solved, setup %.1f s\n", piles.size(), solved, now() - t0);
    for (const auto& p : piles) {
      for (const auto& w : p.notes)
        if (opt.verbose) std::printf("femorax: pile interfaces: %s\n", w.c_str());
      for (const auto& w : p.warnings)
        if (opt.verbose) std::printf("femorax: warning: %s\n", w.c_str());
    }
    return run_model(with_springs, opt);
  }
  RunReport rep;
  const double t_start = now();

  // Compile (host). Coloring only if the developer override asks for the colored scatter.
  compile::CompileOptions co;
  co.renumbering = opt.renumbering;
  co.simd_width = simd_width();
  if (const char* o = std::getenv("FEMORAX_FORCE_SETTINGS"); o && std::string(o).find("colored") != std::string::npos)
    co.build_coloring = true;
  // Several processes: each compiles its piece of the cut (docs/design.md, "Multi-node: the plan").
  const bool pieces = given || (opt.pieces_from_processes && comm.size() > 1);
  compile::Partition part;
  // Staged construction on pieces: a shared equation's or row's activity flags OR'ed over its holders.
  compile::CombineActivity combine_activity;
  if (pieces)
    combine_activity = [&](const compile::Subdomain& sd, std::vector<std::int8_t>& flag) {
      std::vector<double> x(flag.begin(), flag.end());
      PieceExchange(comm, sd).sum(x);
      for (std::size_t i = 0; i < flag.size(); ++i) flag[i] = x[i] > 0.0 ? 1 : 0;
    };
  if (given) {  // the distributed setup cut and numbered the model (compile/distributed.hpp)
    check_pieces(model, opt);
    co.given = given;
    co.combine_activity = combine_activity;
    if (opt.verbose) std::printf("femorax: pieces (distributed setup): %s\n", given->report.c_str());
  } else if (pieces) {
    check_pieces(model, opt);
    part = compile::cut_into_pieces(model, compile::number_dofs(model, compile::file_order(model), false), comm.size(), simd_width() > 1);
    co.partition = &part;
    co.piece = comm.rank();
    co.combine_activity = combine_activity;
    if (opt.verbose) std::printf("femorax: pieces: %s\n", part.report().c_str());
  }
  compile::Compiled c = compile::compile_model(model, co);  // its masses change with staged construction
  std::vector<std::int8_t> batch_active = c.batch_active;
  std::unique_ptr<PieceExchange> exchange;
  // Every holder's masses on the shared equations. The ground-motion mass exists on a piece with constraint rows only;
  // when any piece has one, every piece takes part, a piece without one with its own lumped mass (what it contributes).
  const auto sum_piece_masses = [&](compile::Compiled& cc) {
    if (comm.max(cc.ground_mass.empty() ? 0.0 : 1.0) > 0.0 && cc.ground_mass.empty())
      cc.ground_mass.assign(cc.lumped_mass.begin(), cc.lumped_mass.begin() + cc.dofs.num_equations);
    exchange->sum(cc.lumped_mass);
    exchange->sum(cc.lumped_alpha_mass);
    if (!cc.ground_mass.empty()) exchange->sum(cc.ground_mass);
  };
  if (pieces) {
    exchange = std::make_unique<PieceExchange>(comm, c.subdomain);
    sum_piece_masses(c);
    std::vector<std::int8_t> shared(static_cast<std::size_t>(c.dofs.num_equations), 0);
    for (const auto& l : c.subdomain.shared)
      for (const auto q : l) shared[static_cast<std::size_t>(q)] = 1;
    for (const auto q : c.mass_blocks.eq)
      if (shared[static_cast<std::size_t>(q)])
        throw io::UnsupportedComponent("unsupported component: a mass block of exact constraints cut between pieces");
    for (const auto q : c.contacts.eq)
      if (q >= 0 && shared[static_cast<std::size_t>(q)])
        throw io::UnsupportedComponent("unsupported component: a contact solved in the step cut between pieces");
  }
  rep.compile_seconds = now() - t_start;
  rep.equations = pieces ? c.subdomain.global_equations : c.dofs.num_equations;

  Progress progress(opt.progress);  // Femora's progress records (exec/progress.hpp)
  // Memory check before allocating anything on the device.
  const std::int64_t neq = c.dofs.num_equations;
  rep.device_bytes_estimate = estimate_device_bytes(model, c);
  rep.device_bytes_free = device_free_memory_bytes();
  if (rep.device_bytes_free > 0 && rep.device_bytes_estimate > rep.device_bytes_free / 10 * 9) {
    throw io::ModelError("the model needs about " + gb(rep.device_bytes_estimate) + " of device memory, but " +
                         default_execution_space() + " has " + gb(rep.device_bytes_free) +
                         " free. Use a device with more memory, or (later) more GPUs.");
  }

  const double t_setup = now();
  // Developer override: FEMORAX_GEOMETRY_CACHE=on|off (Auto keeps the geometry when it fits in the device's memory).
  GeometryCache keep = GeometryCache::Auto;
  if (const char* e = std::getenv("FEMORAX_GEOMETRY_CACHE"); e && *e) keep = std::string(e) == "off" ? GeometryCache::Off : GeometryCache::On;
  InternalForce force(c, keep);
  if (pieces) force.combine_over_pieces([&comm](double x) { return comm.max(x); });
  const Choice choice = choose_force_settings(force, c);
  require_device_ok("setting up the model");
  rep.force_settings = to_string(choice.settings);
  rep.force_settings_source = choice.source;
  rep.elements = force.num_elements();
  if (pieces) rep.elements = static_cast<std::int64_t>(comm.sum(static_cast<double>(rep.elements)));
  progress.fields("MODEL", Fields()
                               .field("elements", rep.elements)
                               .field("equations", rep.equations)
                               .field("memory", rep.device_bytes_estimate)
                               .field("free", std::max<std::int64_t>(0, rep.device_bytes_free))
                               .field("device", default_execution_space())
                               .field("threads", default_concurrency())
                               .str());

  Vec m = upload("lumped_mass", c.lumped_mass);
  Vec cm = upload("lumped_alpha_mass", c.lumped_alpha_mass);
  // The ground motion's mass: without the rotary inertia the embedded rotation tie lumps onto
  // translations (exact constraints); the lumped mass otherwise.
  Vec mg = c.ground_mass.empty() ? m : upload("ground_mass", c.ground_mass);
  const CVec eq_dof = upload("eq_dof", c.eq_dof);
  MassBlocks blocks = upload_mass_blocks(c);
  // CentralDifference with damped lumped constraint rows (docs/todo.md item 23): the force takes their lumped damping.
  bool lumped_rows = !c.lumped_slot_alpha.empty();
  Vec lumped_slot_alpha = lumped_rows ? upload("lumped_slot_alpha", c.lumped_slot_alpha) : Vec();
  Vec lumped_slot_damping = lumped_rows ? upload("lumped_slot_damping", c.lumped_slot_damping) : Vec();
  Vec lumped_rows_work = lumped_rows ? Vec("lumped_rows_work", force.u.extent(0)) : Vec();
  const Vec& u = force.u;       // displacement
  const Vec& v_elem = force.v;  // velocity the elements see (ED: v(n+1/2); CD: garbage)
  Vec v_rec("velocity", static_cast<std::size_t>(neq));     // committed (recorded) velocity
  Vec a("acceleration", static_cast<std::size_t>(neq));     // committed acceleration
  Vec um("previous_displacement", static_cast<std::size_t>(neq));
  // With exact constraints the recorders read the constrained nodes' slots: the velocity and
  // acceleration copied with their slots expanded (the displacement is the force object's u).
  Vec v_out = v_rec, a_out = a;
  if (force.has_constraints()) {
    v_out = Vec("recorded_velocity", force.u.extent(0));
    a_out = Vec("recorded_acceleration", force.u.extent(0));
  }
  Kokkos::deep_copy(u, 0.0);
  GroundMotions motions(model);
  motions.set_plain_loads(model, c.plain_loads);
  motions.set_load_slots(c.load_slot_pattern);
  std::vector<std::unique_ptr<DrmLoad>> drm;
  for (const auto& p : model.drm_patterns)
    drm.push_back(std::make_unique<DrmLoad>(p, c, force, opt.drm_window_samples));
  Recorders recorders(model, c, opt.vtkhdf_single_precision);
  if (pieces) recorders.set_pieces(&comm);
  recorders.attach(force);
  if (comm.size() > 1) recorders.set_writes(comm.rank() == 0);
  // Pieces: each recorder's values from the pieces that own them, gathered to the first process when it is due.
  const auto record = [&](double t) { recorders.record(t, u, v_out, a_out); };
  // Collective checks (one value from every piece).
  const auto global_min = [&](double x) { return pieces ? comm.min(x) : x; };
  const auto failed_element = [&](bool committed) {
    const io::Tag bad = force.failed_element(committed);
    return pieces ? static_cast<io::Tag>(comm.max(static_cast<double>(bad))) : bad;
  };
  const auto finite = [&]() {
    const bool ok = all_finite(u);
    return pieces ? comm.min(ok ? 1.0 : 0.0) > 0.5 : ok;
  };
  // Static stages by dynamic relaxation on pieces: the same exchange, reductions and recorders.
  solvers::Pieces solver_pieces;
  ImplicitStage::PieceHooks implicit_hooks;
  if (pieces) {
    std::vector<double> owned(c.subdomain.owned_equation.begin(), c.subdomain.owned_equation.end());
    solver_pieces.owned = upload("owned_equations", owned);
    solver_pieces.sum = [&comm](double x) { return comm.sum(x); };
    solver_pieces.sums = [&comm](std::vector<double>& x) { comm.sum(x); };
    solver_pieces.global = upload("global_equations", c.subdomain.global_equation);
    implicit_hooks.sum = [&exchange](const Vec& x) { exchange->sum(x); };
    implicit_hooks.pieces = &solver_pieces;
    implicit_hooks.max = [&comm](double x) { return comm.max(x); };
  }
  rep.setup_seconds = now() - t_setup;
  if (opt.verbose) {
    const std::string pinning = thread_pinning();
    // OpenMP: the threads and their pinning; Kokkos' Threads backend (Windows): the threads and where their count
    // came from ("every physical core", "OMP_NUM_THREADS", ...).
    std::string threads;
    const std::string source = host_threads_source();
    if (!pinning.empty())
      threads = " (" + std::to_string(default_concurrency()) + " threads, pinning " + pinning + ")";
    else if (!source.empty())
      threads = " (" + std::to_string(default_concurrency()) + " threads, " + source.substr(0, source.find(';')) + ")";
    progress.line("femorax: %lld elements, %lld equations, force kernel %s (%s), device %s%s\n",
                static_cast<long long>(rep.elements), static_cast<long long>(neq), rep.force_settings.c_str(),
                rep.force_settings_source.c_str(), default_execution_space().c_str(), threads.c_str());
    // Uniform damping: the fit, what it gives over the band, and how to switch (docs/design.md).
    for (const auto& r : model.uniform) {
      const auto fl = registry::uniform_damping_filters(r);
      const double eta = uniform_damping_eta(r.ratio), two_pi = 2.0 * std::acos(-1.0);
      double lo = 1e300, hi = 0.0;
      for (int k = 0; k <= 50; ++k) {
        const double f = r.freq1 * std::pow(r.freq2 / r.freq1, k / 50.0);
        const double z = uniform_damping_mode(fl, eta, two_pi * f).zeta;
        lo = std::min(lo, z);
        hi = std::max(hi, z);
      }
      const double s1 = uniform_damping_mode(fl, eta, two_pi * r.freq1).frequency_ratio;
      const double s2 = uniform_damping_mode(fl, eta, two_pi * r.freq2).frequency_ratio;
      const bool femorax_fit = r.fit != "opensees";
      std::printf("femorax: Uniform damping %s (%zu elements): %.4g %% over %.4g-%.4g Hz, fit \"%s\", %d filters: "
                  "damping %.3g-%.3g %% over the band, frequency x%.3f at %.4g Hz and x%.3f at %.4g Hz%s; %s\n",
                  r.id.c_str(), r.elements.size(), 100.0 * r.ratio, r.freq1, r.freq2, r.fit.c_str(), fl.nFilter,
                  100.0 * lo, 100.0 * hi, s1, r.freq1, s2, r.freq2,
                  femorax_fit ? " (stiffness kept at the band's geometric mean)" : " (no stiffness correction)",
                  femorax_fit ? "fit = \"opensees\" reproduces OpenSees"
                              : "fit = \"femorax\" (the default) gives the target across the band");
      if (r.ratio_volume || r.ratio_shear)  // per-group ratios (docs/design.md, "Per-group ratios")
        std::printf("femorax: Uniform damping %s: per-group ratios, shear (deviatoric stress) %.4g %%, volume (mean "
                    "stress) %.4g %%%s\n",
                    r.id.c_str(), 100.0 * r.ratio_shear.value_or(r.ratio), 100.0 * r.ratio_volume.value_or(r.ratio),
                    r.ratio_shear ? " (the line above is the region's own ratio)" : " (the line above is the shear group)");
    }
  }

  SolvedContacts contacts(c.contacts);
  contacts.set_sweeps(opt.contact_tolerance, opt.contact_sweeps);
  contacts.set_way(static_cast<SolvedContacts::Way>(opt.contact_way));
  std::vector<std::int8_t> contact_active = c.contacts.active;
  // The contacts' part of a stage's report: over every process (all call it), the forces of this one's contacts alone. False
  // when none acts. A static stage's: how many are closed and slide, and their forces.
  auto summarize_contacts = [&](StageReport& st, bool dynamic) {
    const auto sum = [&](double x) { return pieces ? comm.sum(x) : x; };
    const auto most = [&](double x) { return pieces ? comm.max(x) : x; };
    st.contacts = static_cast<std::int64_t>(sum(static_cast<double>(std::count(contact_active.begin(), contact_active.end(), std::int8_t{1}))));
    if (st.contacts == 0) return false;
    const auto cs = contacts.any_active() ? contacts.summary() : SolvedContacts::Summary{};
    st.contacts_closed = static_cast<std::int64_t>(sum(static_cast<double>(cs.closed)));
    st.contacts_sliding = static_cast<std::int64_t>(sum(static_cast<double>(cs.sliding)));
    if (contacts.any_active()) st.contact_forces = contacts.forces();
    if (!dynamic) return true;
    st.contact_overlap = most(cs.overlap);
    st.contact_impact_loss = -sum(cs.impact), st.contact_friction_loss = -sum(cs.friction);
    st.contact_sweeps = most(cs.sweeps);  // of the process that takes the most
    st.contact_most_sweeps = static_cast<std::int64_t>(most(static_cast<double>(cs.most_sweeps)));
    st.contact_unfinished = static_cast<std::int64_t>(most(static_cast<double>(cs.unfinished)));
    return true;
  };
  double time = 0.0;  // the domain time
  std::unique_ptr<ImplicitStage> implicit;  // created at the first implicit stage
  ImplicitStage::RelaxationReference relaxation_reference;  // kept when the stage object is made again
  // Each material's stage (updateMaterialStage): 0 elastic, 1 plastic; the multi-yield materials start elastic,
  // DruckerPrager, J2CyclicBoundingSurface and ManzariDafalias in their own law (as in OpenSees).
  std::vector<int> material_stage(model.materials.size(), 0);
  for (std::size_t i = 0; i < model.materials.size(); ++i) material_stage[i] = io::initial_material_stage(model.materials[i]);
  auto set_stage = [&](std::size_t i, int stage) {
    // A stress the elastic stage left beyond the material's strength (J2CyclicBoundingSurface's bounding surface):
    // the material starts those points from its strength (the deviatoric stress scaled back, the mean stress kept),
    // so the next stage takes the difference as a load. Said here, with how many points and how far.
    if (stage == 1 && material_stage[i] != 1) {
      auto x = force.strength_excess(static_cast<std::int32_t>(i));
      if (pieces) {
        x.points = static_cast<std::int64_t>(comm.sum(static_cast<double>(x.points)));
        x.outside = static_cast<std::int64_t>(comm.sum(static_cast<double>(x.outside)));
        x.largest = comm.max(x.largest);
      }
      if (x.outside > 0 && opt.verbose)
        std::printf("femorax: warning: material %d (%s): %lld of its %lld points have a stress outside its strength at "
                    "the switch to its own law (the largest ||s|| / R %.4g); their deviatoric stress is scaled back onto "
                    "the bounding surface with the mean stress kept, and the next stage takes the difference as a load "
                    "(docs/deviations.md, \"J2CyclicBoundingSurface\")\n",
                    model.materials[i].tag, io::material_type_name(model.materials[i]),
                    static_cast<long long>(x.outside), static_cast<long long>(x.points), x.largest);
    }
    force.set_material_stage(static_cast<std::int32_t>(i), stage);
    material_stage[i] = stage;
  };
  // A stage's name: the step's label, or its kind and its place in /process.
  auto stage_name = [](const io::ProcessStep& step, const char* kind) {
    return step.label.empty() ? std::string(kind) + " " + step.id : step.label;
  };
  // The stage each process step runs as: an implicit (Newmark, LoadControl) or an explicit one. `purpose`: a dynamic
  // purpose step (docs/design.md, "Stages by purpose"), whose explicit step FemoraX takes from the stable step.
  auto run_implicit = [&](const io::AnalysisStep& stage) {
    const auto* an = &stage;
    check_stiffness_damping(model, c, *an);
    force.set_explicit_mass(false);  // the model's own mass (consistent where it asks for it)
    if (!implicit) {
      implicit = std::make_unique<ImplicitStage>(force, c, u, v_rec, a, choice.settings);
      if (pieces) implicit->set_pieces(implicit_hooks);
      implicit->set_relaxation_reference(relaxation_reference);
      implicit->set_progress(&progress);
      implicit->set_contacts(&contacts);
    }
    StageReport st;
    st.name = an->name;
    st.integrator = io::to_string(an->integrator);
    st.dt = an->dt;
    const double t0 = now();
    const ImplicitStageReport ir = implicit->run(*an, time, motions, recorders, opt.verbose);
    require_device_ok("stage \"" + an->name + "\"");
    st.steps = ir.steps;
    st.seconds = now() - t0;
    st.newton_iterations = ir.newton_iterations;
    st.retries = ir.retries;
    st.substepped = ir.substepped;
    st.commits = ir.commits;
    st.krylov_iterations = ir.krylov_iterations;
    st.solver = ir.solver;
    st.relaxation_pseudo_steps = ir.relaxation_pseudo_steps;
    st.relaxation_reference = ir.relaxation_reference;
    st.relaxation_pieces = ir.relaxation_pieces;
    st.relaxation_blocks = ir.relaxation_blocks;
    st.relaxation_mass_factor = ir.relaxation_mass_factor;
    st.relaxation_probes = ir.relaxation_probes;
    st.relaxation_unstable = ir.relaxation_unstable;
    if (summarize_contacts(st, false)) {
      if (opt.verbose)
        progress.line("femorax: stage %s: %lld contacts, %lld closed and %lld of them at the friction limit at the end\n", st.name.c_str(),
                      static_cast<long long>(st.contacts), static_cast<long long>(st.contacts_closed),
                      static_cast<long long>(st.contacts_sliding));
    }
    if (!finite())
      throw io::ModelError("stage \"" + an->name + "\": displacements are not finite at the end of the stage");
    rep.stages.push_back(st);
  };
  // A gravity step (docs/design.md, "Stages by purpose"): the model at rest under the loads active now (the patterns at
  // pseudo-time t + 1), balanced by dynamic relaxation; with `plastic`, the materials with an elastic stage that are
  // still elastic then switch to their own law and the model is balanced again at the same loads; then the loads are
  // held and the time is 0.
  auto run_gravity = [&](const io::GravityStep& g, const std::string& name) {
    {  // at rest
      const Vec vr = v_rec, ve = v_elem, aa = a;
      Kokkos::parallel_for(
          "gravity_at_rest", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(neq)),
          KOKKOS_LAMBDA(const Index q) {
            vr(q) = 0.0;
            ve(q) = 0.0;
            aa(q) = 0.0;
          });
      Kokkos::fence();
    }
    std::vector<std::size_t> switched;
    if (g.plastic)
      for (std::size_t i = 0; i < model.materials.size(); ++i)
        if (io::has_material_stage(model.materials[i]) && material_stage[i] == 0) switched.push_back(i);
    run_implicit(io::gravity_balance(g, switched.empty() ? name : name + " (elastic)", 1.0));
    if (!switched.empty()) {
      for (const auto i : switched) set_stage(i, 1);
      if (opt.verbose) {
        progress.line("femorax: stage %s: %zu materials switched to their own law (updateMaterialStage 1)\n",
                      name.c_str(), switched.size());
        if (progress.enabled()) std::printf("femorax: %zu materials switched to their own law\n", switched.size());
      }
      run_implicit(io::gravity_balance(g, name + " (plastic)", 0.0));
    }
    motions.load_const(time);
    time = 0.0;
  };
  auto run_explicit = [&](const io::AnalysisStep& stage, const io::DynamicStep* purpose) {
    const auto* an = &stage;
    StageReport st;
    st.name = an->name;
    st.integrator = io::to_string(an->integrator);
    st.dt = an->dt;
    check_stiffness_damping(model, c, *an);
    check_masses(c, *an);
    {  // Explicit stages lump the mass of the elements whose model asks for a consistent one.
      const auto n = force.set_explicit_mass(true);
      const auto total = pieces ? static_cast<std::int64_t>(comm.sum(static_cast<double>(n))) : n;
      if (total > 0 && rep.explicit_lumped_elements == 0 && opt.verbose) {
        progress.line("femorax: stage %s: %lld elements ask for a consistent mass; explicit stages use their lumped "
                      "mass (implicit and static stages keep the consistent one)\n",
                      an->name.c_str(), static_cast<long long>(total));
        if (progress.enabled())
          std::printf("femorax: %lld elements ask for a consistent mass: explicit stages use their lumped mass\n",
                      static_cast<long long>(total));
      }
      rep.explicit_lumped_elements = total;
    }
    if (rep.explicit_shells == 0) {  // said once a run
      std::int64_t shells = 0;
      for (const auto& b : c.batches)
        if (io::is_shell(b.element)) shells += b.count;
      rep.explicit_shells = pieces ? static_cast<std::int64_t>(comm.sum(static_cast<double>(shells))) : shells;
      if (rep.explicit_shells > 0 && opt.verbose)
        progress.line("femorax: stage %s: explicit stages give the %lld shells at least the rotary inertia that keeps "
                      "their rotations from setting the time step (their mass is unchanged)\n",
                      an->name.c_str(), static_cast<long long>(rep.explicit_shells));
    }
    const bool ed = an->integrator == io::Integrator::ExplicitDifference;
    const ExplicitScheme scheme = ed ? ExplicitScheme::ExplicitDifference : ExplicitScheme::CentralDifference;
    // Batches whose stable step cannot change keep it for the whole stage: computed once
    // here; the periodic re-check below covers only the others, with the cheap bound.
    // Its reference values come first: with them the exact check looks only at the elements that can set the step.
    const bool step_may_change = opt.stable_step_check_interval > 0 && force.stability_may_change();
    if (step_may_change && !opt.local_time_stepping) force.prepare_stability_bounds();
    const double fixed_dt = global_min(force.min_critical_dt(scheme, InternalForce::Batches::Fixed));
    const double rest_dt = std::min(fixed_dt, global_min(force.min_critical_dt(scheme, InternalForce::Batches::Changing)));
    // The links act on the masses of the elements around them, so the two limits add: 1 / dt^2 <= 1 / rest^2 + 1 / links^2.
    const double link_dt = global_min(force.min_critical_dt(scheme, InternalForce::Batches::Links));
    require_device_ok("stage \"" + an->name + "\", at its start");
    const auto with_links = [link_dt](double rest) {
      if (link_dt >= 1e300 || rest >= 1e300) return std::min(rest, link_dt);
      return rest / std::sqrt(1.0 + (rest / link_dt) * (rest / link_dt));
    };
    // A dynamic purpose step's largest step: links do not shorten it (at kLinkMargin the limit with them is still 0.949 of the
    // one without), except in a model of links and masses alone.
    const auto purpose_dt = [&](double rest) {
      return rest < 1e300 ? std::min(purpose->safety * rest, with_links(rest)) : purpose->safety * link_dt;
    };
    if (!(rest_dt > 0.0) || !(link_dt > 0.0)) {  // name the element: a zero, or not a number
      const auto dts = force.element_critical_dts(scheme);
      for (std::size_t b = 0; b < dts.size(); ++b)
        for (std::size_t e = 0; e < dts[b].size(); ++e)
          if (!(dts[b][e] > 0.0))
            throw io::ModelError("stage \"" + an->name + "\": element " + std::to_string(c.batches[b].tag[e]) + " (" +
                                 io::to_string(c.batches[b].element) + ") has no stable time step (" + std::to_string(dts[b][e]) +
                                 "): its mass or its stiffness is not a positive number");
    }
    st.critical_dt = with_links(rest_dt);
    if (purpose && rest_dt < 1e300 && link_dt < kLinkMargin * rest_dt) refuse_stiff_link(model, c, force, comm, *an, scheme, link_dt, rest_dt);
    // A dynamic purpose step (docs/design.md, "Stages by purpose"): equal steps of at most its safety factor times the
    // stable step, to its final time.
    io::AnalysisStep chosen;
    if (purpose) {
      if (opt.local_time_stepping)
        throw io::ModelError("stage \"" + an->name + "\": local time stepping needs an analysis step with its own dt (a "
                             "dynamic step takes its step from the stable step)");
      chosen = io::dynamic_stage(*purpose, an->name, time, purpose_dt(rest_dt));
      // Equal steps take a span within rounding of a multiple of the bound in that multiple; the stable step is a
      // hard bound, so a step a rounding above it (a safety factor of 1) takes one more.
      if (chosen.dt > st.critical_dt) {
        const std::int32_t n = *chosen.num_steps + 1;
        chosen.dt = (purpose->final_time - time) / static_cast<double>(n);
        chosen.num_steps = n;
      }
      an = &chosen;
      st.dt = an->dt;
    }
    // Local time stepping: the levels from every element's own stable step.
    bool lts = false;
    compile::LtsCoefficients lcoef;
    int ring = -1;
    bool lts_uniform = false;
    CVec fine_d;
    Vec un, z, zp, ext;
    Vec lu_t0, lu_w, lu_d, lu_dp, lu_y, lu_yp, lu_ut, lu_fb, lu_f;  // Uniform damping under LTS
    ForceSettings lts_settings = choice.settings;
    if (opt.local_time_stepping) {
      for (const auto& b : c.batches)
        if (b.element == io::ElementType::Cable || b.element == io::ElementType::Link)
          throw io::ModelError("stage \"" + an->name + "\": local time stepping does not support cables or links (its scheme "
                               "is for linear elements)");
      if (blocks.count > 0)
        throw io::UnsupportedComponent("unsupported component: local time stepping with rigid links or diaphragms "
                                       "(their block masses; embedded nodes are supported)");
      if (!c.load_slot_pattern.empty())
        throw io::ModelError("stage \"" + an->name + "\": local time stepping does not support element loads yet");
      // State under LTS: Uniform damping on linear materials only (its own scheme, with
      // CentralDifference); a material that can yield has no scheme yet.
      if (force.has_state() && !force.state_is_linear())
        throw io::ModelError("stage \"" + an->name + "\": local time stepping does not support materials with "
                             "history state yet (Uniform damping on elastic materials is supported)");
      if (force.has_state() && ed)
        throw io::ModelError("stage \"" + an->name + "\": local time stepping with Uniform damping needs "
                             "CentralDifference");
      lts_uniform = force.has_state();
      if (lts_uniform && motions.has_drm())
        throw io::ModelError("stage \"" + an->name + "\": local time stepping with Uniform damping does not "
                             "support H5DRM yet");
      // Mass damping with CentralDifference only so far (the coarse update's diagonal factors).
      for (const auto& rr : model.rayleigh) {
        if (rr.betaK != 0.0 || rr.betaKinit != 0.0 || rr.betaKcomm != 0.0)
          throw io::ModelError("stage \"" + an->name +
                               "\": local time stepping does not support Rayleigh stiffness damping yet");
        if (rr.alphaM != 0.0 && ed)
          throw io::ModelError("stage \"" + an->name + "\": local time stepping supports mass damping with "
                               "CentralDifference only so far (not ExplicitDifference)");
        if (rr.alphaM != 0.0 && lts_uniform)
          throw io::ModelError("stage \"" + an->name + "\": local time stepping does not support Rayleigh mass "
                               "damping together with Uniform damping yet");
      }
      const compile::LtsLevels lv = compile::assign_lts_levels(c, force.element_critical_dts(scheme), an->dt, opt.lts);
      if (lv.too_fine > 0) {
        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "stage \"%s\": %lld elements need a step finer than %d local time stepping levels give "
                      "(their smallest stable step %.6g, dt = %.6g)",
                      an->name.c_str(), static_cast<long long>(lv.too_fine), opt.lts.max_levels, lv.min_element_dt,
                      an->dt);
        throw io::ModelError(msg);
      }
      st.lts_levels = lv.levels;
      if (lv.levels > 1) {
        lts = true;
        int ratio_p = 1;
        for (int l = 1; l < lv.levels; ++l) ratio_p *= opt.lts.ratio;
        lcoef = compile::lts_coefficients(ratio_p, opt.lts_nu);
        std::vector<std::int8_t> fine(lv.equation_level.size());
        for (std::size_t q = 0; q < fine.size(); ++q) {
          fine[q] = lv.equation_level[q] > 0 ? 1 : 0;
          st.lts_fine_equations += fine[q];
        }
        fine_d = upload("lts_fine", fine);
        std::vector<std::vector<std::uint8_t>> member(lv.touched_level.size());
        for (std::size_t b = 0; b < member.size(); ++b)
          for (const auto l : lv.touched_level[b]) member[b].push_back(l > 0 ? 1 : 0);
        ring = force.add_element_subset(member);
        st.lts_substeps = ratio_p;
        st.lts_substep_elements = force.subset_elements(ring);
        // Element evaluations per coarse step: a global step at dt / p runs every element p
        // times; the two-level scheme runs the substep elements p times and the others once.
        const double all = static_cast<double>(lv.elements), sub = static_cast<double>(st.lts_substep_elements);
        st.lts_speedup = all * ratio_p / (all - sub + sub * ratio_p);
        if (lts_uniform) {
          // With Uniform damping: every element once and the substep elements 2 p + 4 times (two
          // passes of the polynomial and five evaluations around them).
          st.lts_speedup = all * ratio_p / (all + sub * (2.0 * ratio_p + 4.0));
          const auto nf = force.f.extent(0);
          lu_t0 = Vec("ltsu_t0", nf);
          lu_fb = Vec("ltsu_fb", nf);
          lu_f = Vec("ltsu_f", nf);
          lu_w = Vec("ltsu_w", static_cast<std::size_t>(neq));
          lu_d = Vec("ltsu_d", static_cast<std::size_t>(neq));
          lu_dp = Vec("ltsu_d_prev", static_cast<std::size_t>(neq));
          lu_y = Vec("ltsu_y", static_cast<std::size_t>(neq));
          lu_yp = Vec("ltsu_y_prev", static_cast<std::size_t>(neq));
          lu_ut = Vec("ltsu_utilde", static_cast<std::size_t>(neq));
        }
        un = Vec("lts_u", static_cast<std::size_t>(neq));
        z = Vec("lts_z", static_cast<std::size_t>(neq));
        zp = Vec("lts_z_prev", static_cast<std::size_t>(neq));
        ext = Vec("lts_ext", static_cast<std::size_t>(neq));
        // The substeps re-evaluate only some elements and keep the others' slots: the gather
        // scatter, the fused material path.
        lts_settings.scatter = Scatter::Gather;
        lts_settings.material = MaterialPath::Fused;
      }
    }
    if (an->dt > st.critical_dt && !lts) {
      char msg[256];
      std::snprintf(msg, sizeof(msg), "stage \"%s\": dt = %.6g exceeds the stable step %.6g of %s",
                    an->name.c_str(), an->dt, st.critical_dt, st.integrator.c_str());
      if (!an->allow_unstable_dt) throw io::ModelError(std::string(msg) + " (reduce dt, or set allow_unstable_dt)");
      if (opt.verbose) std::printf("femorax: warning: %s\n", msg);
    }
    st.min_critical_dt = st.critical_dt;
    // Cables that go slack and tight again (cable_3d.hpp); asked of every process: a piece may hold none.
    bool slackens = false;
    for (const auto& g : model.elements) slackens |= g.type == io::ElementType::Cable && !g.cable.compression;
    if (pieces) slackens = comm.max(slackens ? 1.0 : 0.0) > 0.0;
    if (slackens) {
      const double cable_dt = global_min(force.min_critical_dt(scheme, InternalForce::Batches::Cables));
      st.cable_step_ratio = an->dt / cable_dt;
      if (st.cable_step_ratio > kCableStepRatio && opt.verbose)
        std::printf("femorax: warning: stage \"%s\": the step is %.2f of the cables' own stable step. Cables that stay tight are "
                    "fine; one that goes slack and snaps tight again and again gains energy above about %.1f: give the cables "
                    "mass-proportional damping or a smaller step\n",
                    an->name.c_str(), st.cable_step_ratio, kCableStepRatio);
    }
    // Under LTS the step is the coarse level's, far above the model's smallest stable step, and
    // an LTS stage takes linear elements only, whose stable steps do not change: no re-check.
    const bool recheck = !lts && step_may_change;
    if (recheck && opt.local_time_stepping) force.prepare_stability_bounds();
    bool warned = false;
    // domainChanged: the integrator starts from the committed state.
    // A dynamic purpose step may shorten its step during the stage (the re-check below); the other stages keep theirs.
    double dt = an->dt;
    double dt_prev = dt;  // the step before: ExplicitDifference's velocity takes their mean when the step changes
    std::int64_t n_steps = an->num_steps.value_or(0);
    const Index n = static_cast<Index>(neq);
    // The equations only: u and v_elem also span the embedded nodes' slots (InternalForce).
    const std::pair<std::size_t, std::size_t> eqs{0, static_cast<std::size_t>(neq)};
    if (ed) Kokkos::deep_copy(Kokkos::subview(v_elem, eqs), v_rec);  // Utdot = committed velocity
    else Kokkos::deep_copy(um, Kokkos::subview(u, eqs));             // Utm1 = Ut ("assuming Ut-1 = Ut")
    const double c2 = 0.5 / dt, c3 = 1.0 / (dt * dt);
    // PML elements: their explicit scheme (exec/pml_explicit.hpp) with ExplicitDifference.
    PmlExplicit pml(c, force, pieces ? &comm : nullptr, exchange.get());
    if (pml.active()) {
      if (!ed)
        throw io::UnsupportedComponent("unsupported component: PML elements in stage \"" + an->name +
                                       "\" with CentralDifference: the PML's explicit scheme runs with "
                                       "ExplicitDifference (docs/design.md, \"PML\")");
      if (lts) throw io::ModelError("stage \"" + an->name + "\": local time stepping does not support PML elements");
      force.begin_dynamic_pml(choice.settings, active_pml_elements(c, force));
      pml.set_dt(dt, m);
    }
    const CVec ed_skip = pml.correct_skip(blocks.in_block);
    if (ed) prepare_mass_blocks(c, blocks, 0.0, 0.0, an->name);
    else prepare_mass_blocks(c, blocks, c3, c2, an->name);
    if (contacts.any_active()) {
      if (!ed || lts)
        throw io::UnsupportedComponent("unsupported component: contacts solved in the step in stage \"" + an->name +
                                       "\": explicit stages take them with ExplicitDifference, without local time stepping");
      contacts.withdraw(a);  // an explicit stage before this one, with its own step
      contacts.prepare(c, c.lumped_mass, blocks.count > 0 ? &blocks.host_inv : nullptr);
      contacts.clear_summary();
      contacts.resume(u, v_elem, a, dt, dt);
    }
    const double t0 = now();
    std::int64_t k = 0;
    const double final_time = an->final_time ? as_tcl_time(*an->final_time) : 0.0;
    auto more = [&] { return an->final_time ? as_tcl_time(time) < final_time : k < n_steps; };
    // Femora's progress records: simulated time, to the stage's end (a dynamic purpose step's final time, which stays
    // when its step is shortened).
    progress.start(an->name,
                   purpose ? purpose->final_time
                           : (an->final_time ? final_time : time + static_cast<double>(n_steps) * dt),
                   "s", time);
    // The LTS substeps from u = u_n at time t: z_p in z, u_n in un, u holds the last mixed
    // field (the finish kernels restore it). The loads and the DRM forces are held at t.
    const double tau2 = (dt / lcoef.p) * (dt / lcoef.p);
    auto lts_substeps = [&](double t) {
      Kokkos::deep_copy(un, Kokkos::subview(u, std::pair<std::size_t, std::size_t>{0, static_cast<std::size_t>(neq)}));
      Kokkos::deep_copy(ext, 0.0);
      motions.apply_drm(t, ext);
      force.step = StepContext{t, dt, 1};
      motions.load_factors(t, force.step);
      for (int j = 0; j < lcoef.p; ++j) {
        if (j == 0) force.compute(lts_settings);
        else force.compute_subset(lts_settings, ring);
        const bool first = j == 0;
        const double bk = first ? 0.0 : lcoef.beta[static_cast<std::size_t>(j - 1)];
        const double cc = first ? 0.5 * tau2 * lcoef.c_first : tau2 * lcoef.c_rest * lcoef.beta_half[static_cast<std::size_t>(j - 1)];
        lts_substep(first, 1.0 + bk, bk, cc, force.f, ext, m, mg, eq_dof, motions.accel(), motions.dof(),
                    motions.num_active(), fine_d, un, z, zp, u, n);
      }
    };
    // One coarse step with Uniform damping (the kernels' comment above): z_p in z, u_n in un;
    // the trial state left for the commit is the one of the damped evaluation at u~.
    auto lts_uniform_substeps = [&](double t) {
      Kokkos::deep_copy(un, Kokkos::subview(u, std::pair<std::size_t, std::size_t>{0, static_cast<std::size_t>(neq)}));
      Kokkos::deep_copy(ext, 0.0);
      motions.apply_drm(t, ext);
      // The elastic context: dT so small that dT omegac vanishes beside 2 (the filters' stiffness
      // multiplier at its limit, the unrelaxed stiffness), in a dynamic step at the same time.
      StepContext elastic{t, dt * 1e-30, 1}, damped{t, dt, 1};
      motions.load_factors(t, elastic);
      motions.load_factors(t, damped);
      const int np = lcoef.p;
      auto coef = [&](int j, double& bk, double& cc) {
        bk = j == 0 ? 0.0 : lcoef.beta[static_cast<std::size_t>(j - 1)];
        cc = j == 0 ? 0.5 * tau2 * lcoef.c_first : tau2 * lcoef.c_rest * lcoef.beta_half[static_cast<std::size_t>(j - 1)];
      };
      double bk = 0.0, cc = 0.0;
      // 1. u~ = Q* u_n: the elastic pass on the fine equations. Evaluations of the substep
      //    elements only: the other elements' slots are whatever the last full evaluation
      //    left, and cancel in every difference.
      force.step = elastic;
      force.compute_subset(lts_settings, ring);  // f0(u_n)
      Kokkos::deep_copy(lu_t0, force.f);
      ltsu_scale(un, 2.0, u, n);
      force.compute_subset(lts_settings, ring);  // f0(2 u_n): the difference is K_u u_n
      coef(0, bk, cc);
      ltsu_first(cc, force.f, lu_t0, m, fine_d, un, lu_w, lu_d, lu_dp, lu_y, lu_yp, u, n);
      for (int j = 1; j < np; ++j) {
        force.compute_subset(lts_settings, ring);  // f0(u_n + d_j)
        coef(j, bk, cc);
        ltsu_next(1.0 + bk, bk, cc, force.f, lu_t0, m, fine_d, un, lu_w, lu_d, lu_dp, lu_y, lu_yp, u, n);
      }
      ltsu_utilde(2.0 / (dt * dt), lu_y, fine_d, un, lu_ut, u, n);
      // 2. The force F = f(u~) - K_u (u~ - u_n): the damped evaluation at u~ (its filters are
      //    driven by the strain of u~) with the elastic part taken back to u_n.
      force.compute_subset(lts_settings, ring);  // f0(u~)
      ltsu_diff(force.f, lu_t0, lu_fb, n);  // K_u (u~ - u_n), from the substep elements
      force.step = damped;
      force.compute(lts_settings);  // f(u~), every element: the trial state of the step
      ltsu_diff(force.f, lu_fb, lu_fb, n);
      // 3. The acceleration Q M^-1 (F + loads): the substeps with the unrelaxed operator.
      force.step = elastic;
      Kokkos::deep_copy(Kokkos::subview(u, std::pair<std::size_t, std::size_t>{0, static_cast<std::size_t>(neq)}), un);
      force.compute_subset(lts_settings, ring);  // f0(u_n) again: its other slots are f(u~)'s now
      Kokkos::deep_copy(lu_t0, force.f);
      for (int j = 0; j < np; ++j) {
        if (j == 0) Kokkos::deep_copy(lu_f, lu_fb);
        else {
          force.compute_subset(lts_settings, ring);  // f0 at the mixed field
          ltsu_combine(lu_fb, 1.0, force.f, lu_t0, lu_f, n);
        }
        coef(j, bk, cc);
        lts_substep(j == 0, 1.0 + bk, bk, cc, lu_f, ext, m, mg, eq_dof, motions.accel(), motions.dof(),
                    motions.num_active(), fine_d, un, z, zp, u, n);
      }
      // 4. The substep elements' trial state back to the damped evaluation at u~.
      force.step = damped;
      Kokkos::deep_copy(Kokkos::subview(u, std::pair<std::size_t, std::size_t>{0, static_cast<std::size_t>(neq)}), lu_ut);
      force.compute_subset(lts_settings, ring);
    };
    // OpenSees' `initialize` (after `analysis`) commits the domain once before the first step
    // (DirectIntegrationAnalysis::initialize -> integrator commit -> Domain::commit), which records
    // the starting state at the stage's time: the t = 0 sample of Femora's earthquake recorders.
    if (an->initialize) {
      if (force.has_constraints()) {
        force.expand_displacement(u);
        force.expanded_copy(v_rec, v_out);
        force.expanded_copy(a, a_out);
      }
      record(time);
    }
    while (more()) {
      if (lts && lts_uniform) {
        motions.evaluate(time);
        Kokkos::deep_copy(v_elem, 0.0);
        lts_uniform_substeps(time);
        cd_lts_finish(z, un, u, um, v_rec, a, m, cm, c2, dt, n);
        time += dt;
      } else if (lts && ed) {
        ed_predict(u, v_elem, a, dt, dt, n);
        time += dt;
        motions.evaluate(time);
        lts_substeps(time);
        ed_lts_finish(z, un, u, v_elem, a, v_rec, dt, n);
      } else if (lts) {
        motions.evaluate(time);
        // The substeps are undamped (the damping acts in the coarse update): no velocity for
        // the elements' and the nodal masses' damping forces.
        Kokkos::deep_copy(v_elem, 0.0);
        lts_substeps(time);
        cd_lts_finish(z, un, u, um, v_rec, a, m, cm, c2, dt, n);
        time += dt;
      } else if (ed) {
        ed_predict(u, v_elem, a, dt, 0.5 * (dt_prev + dt), n, pml.stress_equations());
        dt_prev = dt;
        time += dt;
        motions.evaluate(time);
        force.step = StepContext{time, dt, 1};
        motions.load_factors(time, force.step);
        if (pml.active()) {
          pml.stress_step(force, choice.settings, u, v_elem, a, v_rec, dt);  // the PML's stresses, phase 2
          force.step.pml_phase = 1;
        }
        force.compute(choice.settings);
        motions.apply_drm(time, force.f);
        if (exchange) exchange->sum(force.f);  // pieces: every holder's force on the shared equations
        ed_correct(force.f, pml.active() ? pml.mass() : m, mg, eq_dof, motions.accel(), motions.dof(),
                   motions.num_active(), v_elem, a, v_rec, dt, n, ed_skip);
        ed_block(blocks, force.f, eq_dof, motions.accel(), motions.dof(), motions.num_active(), v_elem, a, v_rec,
                 dt);
        contacts.solve(u, v_elem, a, &v_rec, dt, dt);
      } else {
        motions.evaluate(time);  // loads at t(n)
        cd_garbage_velocity(v_elem, um, c2, n);
        force.step = StepContext{time, dt, 1};
        motions.load_factors(time, force.step);
        force.compute(choice.settings);
        motions.apply_drm(time, force.f);
        if (lumped_rows) cd_lumped_rows(force, force.f, v_elem, lumped_rows_work, lumped_slot_alpha, lumped_slot_damping, n);
        if (exchange) exchange->sum(force.f);  // pieces: every holder's force on the shared equations
        cd_block(blocks, force.f, eq_dof, motions.accel(), motions.dof(), motions.num_active(), u, um, v_rec, a,
                 c2, c3, dt);  // before cd_solve: it reads u and um of the block's equations only
        cd_solve(force.f, m, mg, cm, eq_dof, motions.accel(), motions.dof(), motions.num_active(), u, um, v_rec,
                 a, c2, c3, dt, n, blocks.in_block);
        time += dt;  // CentralDifference::commit
      }
      ++k;
      progress.update(time);
      force.commit_state();  // Domain::commit: the materials' trial state becomes committed
      motions.commit_drm();
      // The constrained nodes' values (their slots) for the recorders: only when one is due (three expands a
      // step otherwise, the largest cost of OpenSees' exact pile tie on GPUs), and at the stage's last step.
      if (force.has_constraints() && (recorders.due(time) || !more())) {
        force.expand_displacement(u);
        force.expanded_copy(v_rec, v_out);
        force.expanded_copy(a, a_out);
      }
      record(time);
      if (recheck && k % opt.stable_step_check_interval == 0) {
        // History materials change their stiffness during the stage (PressureDependMultiYield
        // with confinement), so the stable step can fall below dt.
        // The bound never overstates the step; when it falls below dt, the exact check
        // decides, so a run stops only when the stable step itself is below dt.
        // A dynamic purpose step keeps to its safety factor: the exact check when the bound is below dt / safety.
        double rest = std::min(fixed_dt, global_min(force.min_critical_dt_bound(scheme)));
        const auto most = [&](double r) { return purpose ? purpose_dt(r) : with_links(r); };
        if (dt > most(rest))
          rest = std::min(fixed_dt, global_min(force.min_critical_dt(scheme, InternalForce::Batches::Changing)));
        const double dtc = with_links(rest);
        st.min_critical_dt = std::min(st.min_critical_dt, dtc);
        if (purpose && dt > most(rest) && k < n_steps) {  // not after the last step: its time may be a residue short
          // The rest of the stage in equal steps of at most safety times the new stable step (ExplicitDifference
          // takes a new step at any step; its velocity bridges the two with their mean).
          std::int32_t left = io::equal_steps(purpose->final_time - time, most(rest), an->name);
          if ((purpose->final_time - time) / static_cast<double>(left) > dtc) ++left;  // never above the stable step
          const double was = dt;
          dt = (purpose->final_time - time) / static_cast<double>(left);
          pml.set_dt(dt, m);
          contacts.withdraw(a);
          contacts.resume(u, v_elem, a, dt, 0.5 * (was + dt));
          n_steps = k + left;
          st.dt_changes += 1;
          st.min_dt = std::min(st.min_dt > 0.0 ? st.min_dt : was, dt);
          if (opt.verbose && !progress.enabled())  // with Femora's progress records, only the stage summary's count
            std::printf("femorax: stage %s: at step %lld (t = %.6g) the stable step fell to %.6g: the step goes from "
                        "%.6g to %.6g for the remaining %d steps\n",
                        an->name.c_str(), static_cast<long long>(k), time, dtc, was, dt, left);
        } else if (dt > dtc && !warned) {
          char msg[384];
          std::snprintf(msg, sizeof(msg),
                        "stage \"%s\": at step %lld (t = %.6g) the stable step fell to %.6g (%.6g at the start of "
                        "the stage), below dt = %.6g: the material stiffened",
                        an->name.c_str(), static_cast<long long>(k), time, dtc, st.critical_dt, dt);
          if (!an->allow_unstable_dt) throw io::ModelError(std::string(msg) + " (reduce dt, or set allow_unstable_dt)");
          if (opt.verbose) std::printf("femorax: warning: %s\n", msg);
          warned = true;
        }
      }
      // A force-based beam whose element iteration failed stops the run (an explicit stage
      // cannot retry), checked with the NaN check on the just-committed state.
      if (opt.nan_check_interval > 0 && k % opt.nan_check_interval == 0) {
        require_device_ok("stage \"" + an->name + "\", at step " + std::to_string(k));
        const io::Tag bad = failed_element(true);
        if (bad >= 0)
          throw io::ModelError("stage \"" + an->name + "\": the element iteration of element " +
                               std::to_string(bad) + " (force-based beam) did not converge at or before step " +
                               std::to_string(k) + " (time " + std::to_string(time) + ")");
      }
      if (opt.nan_check_interval > 0 && k % opt.nan_check_interval == 0 && !finite()) {
        throw io::ModelError("stage \"" + an->name + "\": displacements are not finite at step " +
                             std::to_string(k) + " (t = " + std::to_string(time) +
                             "): the analysis is unstable");
      }
    }
    Kokkos::fence();
    require_device_ok("stage \"" + an->name + "\", at its end");
    if (const io::Tag bad = failed_element(true); bad >= 0)
      throw io::ModelError("stage \"" + an->name + "\": the element iteration of element " + std::to_string(bad) +
                           " (force-based beam) did not converge during the stage");
    if (!finite())
      throw io::ModelError("stage \"" + an->name + "\": displacements are not finite at the end of the stage");
    st.steps = k;
    st.seconds = now() - t0;
    summarize_contacts(st, true);
    rep.stages.push_back(st);
    progress.end(time, Fields()
                           .field("method", "explicit")
                           .field("scheme", st.integrator)
                           .field("steps", st.steps)
                           .field("dt", st.dt)
                           .field("stable", st.critical_dt)
                           .field("smallest", st.min_critical_dt)
                           .field("shortened", st.dt_changes)
                           .field("min_dt", st.min_dt)
                           .field("seconds", st.seconds)
                           .str());
    if (opt.verbose) {
      char limit[96];
      if (st.min_critical_dt < st.critical_dt) {
        std::snprintf(limit, sizeof(limit), "stable step %.6g, smallest %.6g", st.critical_dt, st.min_critical_dt);
      } else {
        std::snprintf(limit, sizeof(limit), "stable step %.6g", st.critical_dt);
      }
      progress.line("femorax: stage %s: %s, %lld steps of %.6g (%s), %.3f s (%.3f ms/step)\n", st.name.c_str(),
                  st.integrator.c_str(), static_cast<long long>(st.steps), st.dt, limit, st.seconds,
                  st.steps ? 1e3 * st.seconds / st.steps : 0.0);
      if (st.dt_changes > 0)
        progress.line("femorax: stage %s: the step was shortened %lld times as the stable step fell, to %.6g at the "
                    "least (the safety factor %.3g kept)\n",
                    st.name.c_str(), static_cast<long long>(st.dt_changes), st.min_dt, purpose ? purpose->safety : 1.0);
      if (st.contacts > 0)
        progress.line("femorax: stage %s: %lld contacts, %lld closed and %lld of them sliding at the end; largest overlap %.3g; "
                      "energy taken by impacts %.4g, by sliding %.4g; %.1f sweeps a step (at most %lld), %lld steps not converged\n",
                      st.name.c_str(), static_cast<long long>(st.contacts), static_cast<long long>(st.contacts_closed),
                      static_cast<long long>(st.contacts_sliding), st.contact_overlap, st.contact_impact_loss, st.contact_friction_loss,
                      st.contact_sweeps, static_cast<long long>(st.contact_most_sweeps), static_cast<long long>(st.contact_unfinished));
      if (lts)
        std::printf("femorax: stage %s: local time stepping, %d levels: %lld fine equations take %d substeps, "
                    "%lld elements evaluated in each substep, estimated gain over a global step %.2fx\n",
                    st.name.c_str(), st.lts_levels, static_cast<long long>(st.lts_fine_equations), st.lts_substeps,
                    static_cast<long long>(st.lts_substep_elements), st.lts_speedup);
    }
  };
  for (const auto& step : model.process) {
    progress.set_step(step.id);
    if (const auto* p = std::get_if<io::PatternStep>(&step.step)) {
      bool drm_pattern = false;
      for (auto& d : drm)
        if (d->tag() == p->tag) {
          motions.activate_drm(d.get());
          drm_pattern = true;
        }
      if (drm_pattern) continue;
      motions.activate(p->tag);
      for (const auto& [dof, vel0] : motions.initial_velocities()) {
        // UniformExcitation::setDomain: committed velocity vel0 in the pattern's DOF.
        auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v_rec);
        for (Index q = 0; q < static_cast<Index>(neq); ++q)
          if (c.eq_dof[q] == dof) h(q) = vel0;
        Kokkos::deep_copy(v_rec, h);
      }
    } else if (const auto* act = std::get_if<io::ActivationStep>(&step.step)) {
      // Staged construction (docs/design.md, "Activation and deactivation"): the batches the action names switch, the
      // masses and the activity of equations and rows follow, and every equation whose activity changed starts at rest.
      if (implicit) {  // made again with the new masses at the next implicit stage; relaxation's reference is kept
        relaxation_reference = implicit->relaxation_reference();
        implicit.reset();
      }
      const auto at = std::find(c.action_process_step.begin(), c.action_process_step.end(),
                                static_cast<std::int32_t>(&step - model.process.data()));
      const auto action = static_cast<std::int32_t>(at - c.action_process_step.begin());
      const std::vector<std::int8_t> old_eq = c.equation_active;
      batch_active = compile::batch_activity_after(c, batch_active, action);
      contact_active = compile::contact_activity_after(c, contact_active, action);
      contacts.withdraw(a);
      contacts.set_activity(contact_active, u);
      compile::assemble_masses(model, c, batch_active, combine_activity);
      if (pieces) sum_piece_masses(c);  // every holder's mass on the shared equations
      force.set_batch_activity(batch_active);
      force.set_row_activity(c.slot_active);
      force.refresh_masses(c);
      force.set_equation_activity(c.equation_active);
      m = upload("lumped_mass", c.lumped_mass);
      cm = upload("lumped_alpha_mass", c.lumped_alpha_mass);
      mg = c.ground_mass.empty() ? m : upload("ground_mass", c.ground_mass);
      blocks = upload_mass_blocks(c);
      lumped_rows = !c.lumped_slot_alpha.empty();
      lumped_slot_alpha = lumped_rows ? upload("lumped_slot_alpha", c.lumped_slot_alpha) : Vec();
      lumped_slot_damping = lumped_rows ? upload("lumped_slot_damping", c.lumped_slot_damping) : Vec();
      lumped_rows_work = lumped_rows ? Vec("lumped_rows_work", force.u.extent(0)) : Vec();
      {
        std::vector<std::int8_t> changed(static_cast<std::size_t>(neq), 0);
        std::int64_t nchanged = 0;  // over the whole model: each shared equation counted by its owner
        for (std::size_t q = 0; q < changed.size(); ++q)
          if (old_eq[q] != c.equation_active[q]) changed[q] = 1, nchanged += !pieces || c.subdomain.owned_equation[q] ? 1 : 0;
        std::int64_t named = static_cast<std::int64_t>(act->elements.size() + (act->region.empty() ? 0 : model.regions.at(act->region).size()));
        if (pieces) nchanged = comm.sum(nchanged);
        if (given) named = comm.sum(named);  // the model is this process's piece
        const CVec ch = upload("activity_changed", changed);
        const Vec vr = v_rec, ve = v_elem, aa = a, uu = u, ump = um;
        Kokkos::parallel_for(
            "activity_at_rest", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(neq)),
            KOKKOS_LAMBDA(const Index q) {
              if (!ch(q)) return;
              vr(q) = 0.0;
              ve(q) = 0.0;
              aa(q) = 0.0;
              ump(q) = uu(q);
            });
        Kokkos::fence();
        if (opt.verbose) {
          std::size_t n_on = 0;
          for (const auto x : batch_active) n_on += x ? 1 : 0;
          progress.line("femorax: process step %s: %s %s%lld elements named; %zu of %zu batches active; %lld equations "
                        "changed activity\n",
                        step.id.c_str(), act->activate ? "activate" : "deactivate",
                        act->region.empty() ? "" : ("region " + act->region + ", ").c_str(), static_cast<long long>(named), n_on,
                        batch_active.size(), static_cast<long long>(nchanged));
          if (progress.enabled())
            std::printf("femorax: %lld elements %s\n", static_cast<long long>(named), act->activate ? "activated" : "deactivated");
        }
      }
    } else if (const auto* r = std::get_if<io::RecorderStep>(&step.step)) {
      if (!recorders.activate(r->name)) throw io::ModelError("process step names an unknown recorder " + r->name);
    } else if (const auto* s = std::get_if<io::SetTimeStep>(&step.step)) {
      time = s->time;
    } else if (const auto* ms = std::get_if<io::UpdateMaterialStageStep>(&step.step)) {
      // updateMaterialStage -material <tag> -stage <stage>, for each listed material. The
      // switch to the plastic stage (elast2Plast) happens in the next state determination.
      for (const auto tag : ms->materials)
        for (std::size_t i = 0; i < model.materials.size(); ++i)
          if (model.materials[i].tag == tag) set_stage(i, ms->stage);
    } else if (const auto* lc = std::get_if<io::LoadConstStep>(&step.step)) {
      // loadConst [-time t]: UniformExcitation has no load factor to freeze and the body force
      // is constant anyway; the Plain patterns' loads stay at their value of this moment (the
      // time before -time). Then the time changes.
      motions.load_const(time);
      if (lc->time) time = *lc->time;
    } else if (const auto* an = std::get_if<io::AnalysisStep>(&step.step)) {
      if (io::is_explicit(an->integrator)) run_explicit(*an, nullptr);
      else run_implicit(*an);
    } else if (const auto* g = std::get_if<io::GravityStep>(&step.step)) {
      run_gravity(*g, stage_name(step, "gravity"));
    } else if (const auto* sl = std::get_if<io::StaticStep>(&step.step)) {
      // The loads in equal steps of pseudo-time from t to t + 1, then held (docs/design.md, "Stages by purpose").
      run_implicit(io::static_loading(*sl, stage_name(step, "static")));
      motions.load_const(time);
    } else if (const auto* d = std::get_if<io::DynamicStep>(&step.step)) {
      const std::string name = stage_name(step, "dynamic");
      if (d->scheme == io::DynamicScheme::Implicit) run_implicit(io::dynamic_stage(*d, name, time, d->dt));
      else run_explicit(io::dynamic_stage(*d, name, time, d->final_time - time), d);  // the step: from the stable step
    }
  }
  recorders.finish();
  rep.records = recorders.records_written();
  rep.total_seconds = now() - t_start;
  return rep;
}
}  // namespace

}  // namespace femorax::exec
