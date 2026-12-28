#include "exec/pml_explicit.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>

#include "io/model.hpp"
#include "physics/elements/pml_3d.hpp"

namespace femorax::exec {

namespace {

template <class T>
Kokkos::View<T*, PmlExplicit::Space> upload(const char* label, const std::vector<T>& h) {
  Kokkos::View<T*, PmlExplicit::Space> d(std::string(label), h.size());
  auto m = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < h.size(); ++i) m(i) = h[i];
  Kokkos::deep_copy(d, m);
  return d;
}

// The inverse of a symmetric positive definite matrix of order n (at most 6) by Gauss-Jordan
// elimination without pivoting (the lumped compliance blocks are diagonally dominant in their
// shear part and positive definite in their normal part).
void invert_spd(int n, double A[6][6], double X[6][6]) {
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j) X[i][j] = i == j ? 1.0 : 0.0;
  for (int k = 0; k < n; ++k) {
    const double p = A[k][k];
    if (!(p > 0.0)) throw std::runtime_error("PML: a stress block is not positive definite");
    for (int j = 0; j < n; ++j) {
      A[k][j] /= p;
      X[k][j] /= p;
    }
    for (int i = 0; i < n; ++i) {
      if (i == k) continue;
      const double f = A[i][k];
      for (int j = 0; j < n; ++j) {
        A[i][j] -= f * A[k][j];
        X[i][j] -= f * X[k][j];
      }
    }
  }
}

}  // namespace

std::vector<std::vector<std::uint8_t>> active_pml_elements(const compile::Compiled& c, const InternalForce& force) {
  std::vector<std::vector<std::uint8_t>> member(c.batches.size());
  for (std::size_t bi = 0; bi < c.batches.size(); ++bi) {
    const auto& hb = c.batches[bi];
    member[bi].assign(static_cast<std::size_t>(hb.padded), 0);
    if (hb.element == io::ElementType::PML && force.batch_active(bi))
      std::fill_n(member[bi].begin(), hb.count, std::uint8_t{1});
  }
  return member;
}

PmlExplicit::PmlExplicit(const compile::Compiled& c, InternalForce& force) {
  neq_ = c.dofs.num_equations;
  const std::size_t N = c.coords.size() / 3;
  const auto member = active_pml_elements(c, force);
  std::map<std::int32_t, std::size_t> node_index;  // internal node -> PML node
  std::vector<std::int8_t> stress(static_cast<std::size_t>(neq_), 0);
  cuu_.assign(static_cast<std::size_t>(neq_), 0.0);
  for (std::size_t bi = 0; bi < c.batches.size(); ++bi) {
    const auto& hb = c.batches[bi];
    if (hb.element != io::ElementType::PML || !force.batch_active(bi)) continue;
    active_ = true;
    const auto P = static_cast<std::size_t>(hb.padded);
    for (std::int32_t e = 0; e < hb.count; ++e) {
      const auto ee = static_cast<std::size_t>(e);
      const auto& ps = hb.params[static_cast<std::size_t>(hb.param[ee])];
      const Pml3d::Params p = ps.params<Pml3d>();
      double xe[8][3];
      for (int a = 0; a < 8; ++a) {
        const auto nd = static_cast<std::size_t>(hb.node[static_cast<std::size_t>(a) * P + ee]);
        for (int d = 0; d < 3; ++d) xe[a][d] = c.coords[static_cast<std::size_t>(d) * N + nd];
      }
      double W[4][8];
      Pml3d::lumped_weights(p, xe, W);
      const double E = p.mat.E, nu = p.mat.v;
      const double lambda = nu * E / ((1.0 + nu) * (1.0 - 2.0 * nu)), mu = 0.5 * E / (1.0 + nu);
      const double cd = (lambda + mu) / mu / (3.0 * lambda + 2.0 * mu), co = -lambda / mu / 2.0 / (3.0 * lambda + 2.0 * mu),
                   cs = 1.0 / mu;
      for (int a = 0; a < 8; ++a) {
        const auto nd = hb.node[static_cast<std::size_t>(a) * P + ee];
        for (int k = 0; k < 3; ++k) {
          const auto q = hb.eq[static_cast<std::size_t>(9 * a + k) * P + ee];
          if (q >= 0) cuu_[static_cast<std::size_t>(q)] += p.mat.rho * (W[1][a] + ps.damping.alphaM * W[0][a]);
        }
        auto it = node_index.find(nd);
        if (it == node_index.end()) {
          it = node_index.emplace(nd, node_index.size()).first;
          for (int s = 0; s < 6; ++s) {
            const auto q = hb.eq[static_cast<std::size_t>(9 * a + 3 + s) * P + ee];
            node_eq_.push_back(q);
            if (q >= 0) stress[static_cast<std::size_t>(q)] = 1;
          }
          for (int k = 0; k < 3; ++k) wa_.push_back(0.0), wb_.push_back(0.0);
        } else {
          for (int s = 0; s < 6; ++s)
            if (hb.eq[static_cast<std::size_t>(9 * a + 3 + s) * P + ee] != node_eq_[6 * it->second + static_cast<std::size_t>(s)])
              throw std::runtime_error("PML: a node's stress equations differ between its elements");
        }
        const std::size_t i = it->second;
        const double cf[3] = {cd, co, cs};
        for (int k = 0; k < 3; ++k) {
          wa_[3 * i + static_cast<std::size_t>(k)] += W[0][a] * cf[k];
          wb_[3 * i + static_cast<std::size_t>(k)] += W[1][a] * cf[k];
        }
      }
    }
  }
  if (!active_) return;
  // A stress equation shared with a displacement DOF or another node (a constraint on a stress DOF)
  // is not supported: the stress equations are solved node by node.
  std::vector<int> uses(static_cast<std::size_t>(neq_), 0);
  for (const auto q : node_eq_)
    if (q >= 0) ++uses[static_cast<std::size_t>(q)];
  for (std::size_t q = 0; q < uses.size(); ++q)
    if (uses[q] > 1 || (uses[q] == 1 && cuu_[q] != 0.0))
      throw io::UnsupportedComponent(
          "unsupported component: a PML stress DOF tied to another DOF (equalDOF or another constraint on DOFs 4 to 9 "
          "of a PML node): the explicit scheme solves each PML node's stresses on their own");
  subset_ = force.add_element_subset(member);
  stress_eq_ = upload("pml_stress_equations", stress);
  d_node_eq_ = upload("pml_node_equations", node_eq_);
  d_inv_ = Vec("pml_stress_inverse", 36 * node_index.size());
  m_eff_ = Vec("pml_effective_mass", static_cast<std::size_t>(neq_));
  d_cuu_ = upload("pml_cuu", cuu_);
}

void PmlExplicit::set_dt(double dt, const Vec& m) {
  if (!active_) return;
  // The displacement equations: m + dt/2 rho (W_b + alphaM W_a).
  {
    const Vec cu = d_cuu_, me = m_eff_, mm = m;
    const double h = 0.5 * dt;
    Kokkos::parallel_for(
        "pml_effective_mass", Kokkos::RangePolicy<Space>(0, static_cast<std::int64_t>(neq_)),
        KOKKOS_LAMBDA(const std::int64_t q) { me(q) = mm(q) + h * cu(q); });
  }
  // The stress nodes: (W_a + dt/2 W_b) C restricted to the free stress equations, inverted.
  const std::size_t nn = node_eq_.size() / 6;
  std::vector<double> inv(36 * nn, 0.0);
  for (std::size_t i = 0; i < nn; ++i) {
    double B[6][6] = {};
    for (int r = 0; r < 6; ++r)
      for (int s = 0; s < 6; ++s) {
        const int k = (r < 3 && s < 3) ? (r == s ? 0 : 1) : (r == s ? 2 : -1);
        if (k >= 0) B[r][s] = wa_[3 * i + static_cast<std::size_t>(k)] + 0.5 * dt * wb_[3 * i + static_cast<std::size_t>(k)];
      }
    int free_dof[6], nf = 0;
    for (int r = 0; r < 6; ++r)
      if (node_eq_[6 * i + static_cast<std::size_t>(r)] >= 0) free_dof[nf++] = r;
    double A[6][6], X[6][6];
    for (int r = 0; r < nf; ++r)
      for (int s = 0; s < nf; ++s) A[r][s] = B[free_dof[r]][free_dof[s]];
    invert_spd(nf, A, X);
    for (int r = 0; r < nf; ++r)
      for (int s = 0; s < nf; ++s) inv[36 * i + static_cast<std::size_t>(6 * free_dof[r] + free_dof[s])] = X[r][s];
  }
  auto h = Kokkos::create_mirror_view(d_inv_);
  for (std::size_t i = 0; i < inv.size(); ++i) h(i) = inv[i];
  Kokkos::deep_copy(d_inv_, h);
}

PmlExplicit::CVec PmlExplicit::correct_skip(const CVec& in_block) const {
  if (!active_) return in_block;
  CVec out("pml_correct_skip", static_cast<std::size_t>(neq_));
  const CVec s = stress_eq_, b = in_block;
  const bool has_b = b.extent(0) > 0;
  Kokkos::parallel_for(
      "pml_correct_skip", Kokkos::RangePolicy<Space>(0, static_cast<std::int64_t>(neq_)),
      KOKKOS_LAMBDA(const std::int64_t q) { out(q) = (s(q) != 0 || (has_b && b(q) != 0)) ? 1 : 0; });
  return out;
}

void PmlExplicit::stress_step(InternalForce& force, const ForceSettings& s, const Vec& u, const Vec& vh, const Vec& a,
                              const Vec& v_rec, double dt) const {
  if (!active_) return;
  const int saved = force.step.pml_phase;
  force.step.pml_phase = 2;
  force.compute_subset(s, subset_);
  force.step.pml_phase = saved;
  const Vec f = force.f, inv = d_inv_, uu = u, vv = vh, aa = a, vr = v_rec;
  const auto eq = d_node_eq_;
  Kokkos::parallel_for(
      "pml_stress_update", Kokkos::RangePolicy<Space>(0, static_cast<std::int64_t>(eq.extent(0) / 6)),
      KOKKOS_LAMBDA(const std::int64_t i) {
        double fs[6];
        for (int r = 0; r < 6; ++r) {
          const int q = eq(6 * i + r);
          fs[r] = q >= 0 ? f(q) : 0.0;
        }
        for (int r = 0; r < 6; ++r) {
          const int q = eq(6 * i + r);
          if (q < 0) continue;
          double sd = 0.0;
          for (int c = 0; c < 6; ++c) sd -= inv(36 * i + 6 * r + c) * fs[c];
          aa(q) = sd;
          vv(q) += dt * sd;
          vr(q) = vv(q);
          uu(q) += dt * vv(q);
        }
      });
}

}  // namespace femorax::exec
