#include "exec/implicit_stage.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <string>
#include <vector>

#include "exec/matrix_free_operator.hpp"
#include "exec/pml_explicit.hpp"
#include "exec/relax_blocks.hpp"
#include "exec/runtime.hpp"
#include "exec/tcl_time.hpp"
#include "io/h5.hpp"
#include "physics/elements/pml_3d.hpp"
#include "solvers/chebyshev.hpp"
#include "solvers/jacobi.hpp"
#include "solvers/krylov.hpp"
#include "solvers/vector_ops.hpp"

namespace femorax::exec {

namespace {

using Index = std::int32_t;
using solvers::VectorOps;

// Newmark::newStep (displ == 1): U_t = U, Udot_t = Udot, Udotdot_t = Udotdot;
// Udot = a1 Udot + a2 Udotdot_t, Udotdot = a4 Udotdot + a3 Udot_t (Vector::addVector order).
void newmark_predict(const Vec& u, const Vec& v, const Vec& a, const Vec& ut, const Vec& vt, const Vec& at,
                     double a1, double a2, double a3, double a4) {
  Kokkos::parallel_for(
      "newmark_predict", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(u.extent(0))),
      KOKKOS_LAMBDA(const Index q) {
        ut(q) = u(q);
        vt(q) = v(q);
        at(q) = a(q);
        v(q) = v(q) * a1 + at(q) * a2;
        a(q) = a(q) * a4 + vt(q) * a3;
      });
}

// Newmark::update (displ == 1): U += dU, Udot += c2 dU, Udotdot += c3 dU.
void newmark_update(const Vec& du, const Vec& u, const Vec& v, const Vec& a, double c2, double c3) {
  Kokkos::parallel_for(
      "newmark_update", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(u.extent(0))),
      KOKKOS_LAMBDA(const Index q) {
        u(q) += du(q);
        v(q) += du(q) * c2;
        a(q) += du(q) * c3;
      });
}

// B = -f - (ma: M a, or nothing) - sum over active patterns of ag_p M r_(dof p).
void form_residual(const Vec& b, const Vec& f, const Vec& ma, bool inertia, const Kokkos::View<double*, Space>& ag,
                   const Kokkos::View<int*, Space>& dof, int npat, const Vec& mr0, const Vec& mr1, const Vec& mr2) {
  Kokkos::parallel_for(
      "implicit_residual", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(b.extent(0))),
      KOKKOS_LAMBDA(const Index q) {
        double r = -f(q);
        if (inertia) r -= ma(q);
        for (int p = 0; p < npat; ++p) {
          const int d = dof(p);
          const double m = d == 0 ? mr0(q) : d == 1 ? mr1(q) : mr2(q);
          r -= ag(p) * m;
        }
        b(q) = r;
      });
}

// A relaxation load step stalls when its best unbalanced force ratio has not improved by 10 % for as many pseudo steps
// as it took to get there, and at least this many times the square root of the mass factor (a mass s times larger
// slows every mode by sqrt(s): the same pseudo time); it then goes on in pieces, down to this width (the rotated bent at
// 60 degrees needed pieces below 1/64 for part of its load path: its OpenSees procedure takes 500 load steps), and
// pieces this many in a row that settle let the width double again, up to the first stall's quarter.
constexpr std::int64_t kRelaxStallSteps = 2000;
// A model with cables waits longer: a cable's mass is scaled for its stiffness along itself, EA / L, and it swings sideways on
// its tension alone, T / L, so its pseudo motion is sqrt(EA / T) times slower than the other elements': up to about 20 in a
// cable at its working stress (a strain of 1 / 400), slower still while it is loose. With the usual window a hanging cable of 40
// pieces was cut in the middle of its first swing.
constexpr double kRelaxCableWait = 20.0;
constexpr double kRelaxSmallestPiece = 1.0 / 256.0;
constexpr int kRelaxPiecesBeforeGrowth = 2;
// The divergence watch: a piece whose unbalanced force grows to ten times its start and past twice the reference force
// (or is not finite) may diverge. From rest a stable pseudo motion swings the unbalanced force between about +-the
// applied load, so twice the reference is out of its reach; but a transient can pass it (the rotated bent after the
// sand's switch to its own law: 2.1 to 2.4 times, at every mass from 1 to 16 times). So the watch only asks: the
// piece measures lambda_max of the current tangent in the mass's coordinates (kRelaxProbeIterations power iterations
// on differences of the force) and starts again from its committed state with twice the mass, up to this factor, only
// when that is above what the mass holds (docs/design.md, "General gravity", "Relaxation that tells a transient from an
// instability"). Doubling on every trip left the bent with a pile between brick centres at 16 times the mass, its
// pieces shrinking to 1/256 without converging.
constexpr double kRelaxDivergence = 10.0;
constexpr double kRelaxDivergenceRatio = 2.0;
constexpr double kRelaxLargestMassFactor = 16.0;
constexpr int kRelaxProbeIterations = 30;
// The first pseudo steps of a piece are checked for divergence one by one (later every 10, with the convergence): a
// diverging motion strains the soil so far within a few steps that a multi-yield material's sub-stepping takes minutes.
constexpr std::int64_t kRelaxWatchedSteps = 100;
// With tie blocks the mass is exact for the probed stiffness and the soil around them is no longer over-massed by the
// ties' scaling, so it has none of the diagonal estimate's margin: twice the scale, on the whole model (the rotated
// bent's balance after the sand's switch to its own law diverged with 1; with 2 on the blocks only it diverged and
// ended at 16 times the mass, 61,687 pseudo steps; with 2 everywhere it converged in 16,940).
constexpr double kRelaxBlockSafety = 2.0;

// Dynamic relaxation's pseudo step (docs/design.md, "Dynamic relaxation for static stages"): FLAC's local damping, a
// force opposing each equation's motion, a fraction alpha of its unbalanced force:
// v += dt (r - alpha |r| sign(v)) / m, then u += dt v (the velocity at the half step, as ExplicitDifference).
void relax_update(const Vec& r, const Vec& m, const Vec& v, const Vec& u, double dt, double alpha) {
  Kokkos::parallel_for(
      "relax_update", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(u.extent(0))),
      KOKKOS_LAMBDA(const Index q) {
        const double rq = r(q), vq = v(q);
        const double sgn = vq > 0.0 ? 1.0 : vq < 0.0 ? -1.0 : 0.0;
        const double vn = vq + dt * (rq - alpha * (rq < 0.0 ? -rq : rq) * sgn) / m(q);
        v(q) = vn;
        u(q) += dt * vn;
      });
}

// Density scaling: m_q = scale d_q, with a check that every diagonal entry is positive (the first one that is not).
Index scale_mass(const Vec& d, const Vec& m, double scale) {
  Index bad = -1;
  Kokkos::parallel_reduce(
      "relax_mass", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(d.extent(0))),
      KOKKOS_LAMBDA(const Index q, Index& b) {
        m(q) = scale * d(q);
        if (!(d(q) > 0.0) && (b < 0 || q < b)) b = q;
      },
      Kokkos::Min<Index>(bad));
  return bad == Kokkos::reduction_identity<Index>::min() ? -1 : bad;
}

// y_q = x_q / sqrt(d_q), 0 where d_q is not positive: relaxation's coordinates with the diagonal mass (density scaling).
void scale_by_root(const Vec& d, const Vec& x, const Vec& y) {
  Kokkos::parallel_for(
      "relax_scale_by_root", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(x.extent(0))),
      KOKKOS_LAMBDA(const Index q) { y(q) = d(q) > 0.0 ? x(q) / Kokkos::sqrt(d(q)) : 0.0; });
}

// The power iteration's start vector, as the tie blocks' estimate (exec/relax_blocks.cpp): on a multi-node run's piece
// from each equation's number in the whole model, so the same on any cut.
void probe_start(const Vec& x, const solvers::Pieces* pieces) {
  if (pieces) {
    const auto g = pieces->global;
    Kokkos::parallel_for(
        "relax_probe_start", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(x.extent(0))),
        KOKKOS_LAMBDA(const Index q) { x(q) = 1.0 + 0.5 * Kokkos::sin(0.618 * static_cast<double>(g(q))); });
  } else {
    Kokkos::parallel_for(
        "relax_probe_start", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(x.extent(0))),
        KOKKOS_LAMBDA(const Index q) { x(q) = 1.0 + 0.5 * Kokkos::sin(0.618 * static_cast<double>(q)); });
  }
}

// The largest |x_q| (a max reduction: the same value whatever the order).
double max_abs(const Vec& x) {
  double out = 0.0;
  Kokkos::parallel_reduce(
      "relax_max_abs", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(x.extent(0))),
      KOKKOS_LAMBDA(const Index q, double& mx) {
        const double a = x(q) < 0.0 ? -x(q) : x(q);
        if (!(a <= mx)) mx = a;  // a NaN wins, so a diverged relaxation is seen
      },
      Kokkos::Max<double>(out));
  return out;
}

// sum |x_q| (the whole unbalanced load, a measurement; not deterministic across thread counts).
double sum_abs(const Vec& x) {
  double out = 0.0;
  Kokkos::parallel_reduce(
      "relax_sum_abs", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(x.extent(0))),
      KOKKOS_LAMBDA(const Index q, double& acc) { acc += x(q) < 0.0 ? -x(q) : x(q); }, out);
  return out;
}

// sum w_q |x_q| (a multi-node run: the owned equations, w = 1, then the processes' sum).
double sum_abs_weighted(const Vec& x, const solvers::ConstVector& w) {
  double out = 0.0;
  Kokkos::parallel_reduce(
      "relax_sum_abs_owned", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(x.extent(0))),
      KOKKOS_LAMBDA(const Index q, double& acc) { acc += w(q) * (x(q) < 0.0 ? -x(q) : x(q)); }, out);
  return out;
}

}  // namespace

struct ImplicitStage::Impl {
  InternalForce& force;
  const compile::Compiled& c;
  Vec u, v_committed, a;
  ForceSettings fs;
  OperatorSettings os;
  int lanes;
  std::int64_t n;
  Vec ut, vt, at, du, du0, b, tmp, mr[3];
  Vec v_out, a_out;  // with exact constraints: the recorded velocity and acceleration with slots
  std::unique_ptr<VectorOps> ops;
  // Dynamic relaxation (made at the run's first relaxation stage): the fictitious mass, the pseudo velocity, the
  // initial stiffness's diagonal, and the reference force, the largest unbalanced force at the start of a load step so far in the run: the first
  // relaxation stage starts unloaded, so it is the largest applied force (the elements' weights and the loads).
  Vec relax_m, relax_v, relax_d, relax_u0, relax_b0;  // relax_u0, relax_b0: the pieces of a stalled load step
  Vec relax_up, relax_bp;  // the stability check's saved displacement and unbalanced force
  RelaxBlocks relax_blocks;  // the tie blocks of relaxation's mass (exec/relax_blocks.hpp)
  ImplicitStage::PieceHooks hooks;  // a multi-node run's piece; empty otherwise
  Progress* progress = nullptr;      // Femora's progress records; none when null
  SolvedContacts* contacts = nullptr;  // contacts solved in the step; none when null
  std::int64_t n_model = 0;         // the whole model's equations (a piece's own count, n, differs from piece to piece)
  double relax_reference = 0.0;  // the largest unbalanced force at a load step's start so far (relaxation, UnbalanceRatio)
  double relax_reference_sum = 0.0;  // sum |unbalanced| at a load step's start, the largest so far (measurement)

  Impl(InternalForce& f, const compile::Compiled& cc, Vec u_, Vec v_, Vec a_, const ForceSettings& s)
      : force(f), c(cc), u(u_.data(), static_cast<std::size_t>(f.num_equations())),  // the equations only:
        // the force object's u also spans the embedded nodes' slots
        v_committed(std::move(v_)), a(std::move(a_)), fs(s),
        os(f.resolve(OperatorSettings{})), lanes(simd_width()), n(f.num_equations()), n_model(f.num_equations()) {
    const auto un = static_cast<std::size_t>(n);
    ut = Vec("implicit_ut", un);
    vt = Vec("implicit_vt", un);
    at = Vec("implicit_at", un);
    du = Vec("implicit_du", un);
    du0 = Vec("implicit_du0", un);
    b = Vec("implicit_b", un);
    tmp = Vec("implicit_tmp", un);
    if (f.has_constraints()) {
      v_out = Vec("implicit_v_out", f.u.extent(0));
      a_out = Vec("implicit_a_out", f.u.extent(0));
    }
    ops = std::make_unique<VectorOps>(n, lanes);
    if (os.tangent == TangentSource::Stored) force.enable_stored_tangents();
    // M r for a unit ground acceleration in each direction (the element's own mass, the
    // moving base included, plus the nodal masses): the UniformExcitation load is -ag M r.
    for (int d = 0; d < 3; ++d) {
      mr[d] = Vec("implicit_mr", un);
      force.mass_times_ground(d, os, u, mr[d]);
    }
  }
};

ImplicitStage::ImplicitStage(InternalForce& force, const compile::Compiled& c, Vec u, Vec v, Vec a,
                             const ForceSettings& force_settings)
    : impl_(std::make_unique<Impl>(force, c, std::move(u), std::move(v), std::move(a), force_settings)) {}

ImplicitStage::~ImplicitStage() = default;

ImplicitStage::RelaxationReference ImplicitStage::relaxation_reference() const {
  return {impl_->relax_reference, impl_->relax_reference_sum};
}

void ImplicitStage::set_relaxation_reference(RelaxationReference r) {
  impl_->relax_reference = r.largest;
  impl_->relax_reference_sum = r.sum;
}

void ImplicitStage::set_progress(Progress* progress) { impl_->progress = progress; }

void ImplicitStage::set_contacts(SolvedContacts* contacts) { impl_->contacts = contacts; }

void ImplicitStage::set_pieces(PieceHooks hooks) {
  impl_->hooks = std::move(hooks);
  for (auto& m : impl_->mr) impl_->hooks.sum(m);  // M r: the element masses of every piece
  // The convergence tests' norms over the whole model: the owned equations, then the processes' sum.
  impl_->ops = std::make_unique<VectorOps>(impl_->n, impl_->lanes, impl_->hooks.pieces);
  // Every setting that depends on the model's size takes the whole model's (the Krylov iteration limit).
  auto owned = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), impl_->hooks.pieces->owned);
  double count = 0.0;
  for (std::size_t q = 0; q < owned.extent(0); ++q) count += owned(q);
  impl_->n_model = std::llround(impl_->hooks.pieces->sum(count));
}

ImplicitStageReport ImplicitStage::run(const io::AnalysisStep& an, double& time, GroundMotions& motions,
                                       Recorders& recorders, bool verbose) {
  Impl& s = *impl_;
  ImplicitStageReport rep;
  const auto t_start = std::chrono::steady_clock::now();
  // Lines that Femora's progress records stand for go to its log only (exec/progress.hpp).
  const Progress no_progress;
  const Progress& out = s.progress ? *s.progress : no_progress;
  const bool is_static = an.type == io::AnalysisType::Static;
  InternalForce& force = s.force;
  const Vec& u = s.u;
  const Vec v(force.v.data(), static_cast<std::size_t>(force.num_equations()));  // the trial velocity the elements
                                                                               // see (its equations)
  const Vec& a = s.a;
  const double gamma = an.gamma, beta = an.beta;
  if (!is_static && an.newmark_form != "D")
    throw io::UnsupportedComponent("unsupported component: Newmark -form " + an.newmark_form + " in stage \"" +
                                   an.name + "\" (only the displacement form D so far)");
  // PML elements (docs/design.md, "PML"): elastic soil in static stages. In dynamic ones a layer integrates its own
  // time integrals with its Newmark parameters, so the stage's gamma and beta must be the element's (OpenSees mixes
  // the two without a check).
  bool pml = false;
  for (std::size_t bi = 0; bi < s.c.batches.size(); ++bi) {
    const auto& hb = s.c.batches[bi];
    if (hb.element != io::ElementType::PML || !force.batch_active(bi)) continue;
    pml = true;
    if (is_static) {
      if (!force.begin_static_pml())
        throw io::UnsupportedComponent("unsupported component: PML elements in the static stage \"" + an.name +
                                       "\" after a dynamic stage (the static stages come first)");
      break;
    }
    for (const auto& ps : hb.params) {
      const Pml3d::Params p = ps.params<Pml3d>();
      if (p.gamma != gamma || p.beta != beta)
        throw io::UnsupportedComponent(
            "unsupported component: PML elements with Newmark " + std::to_string(p.gamma) + " " + std::to_string(p.beta) +
            " in stage \"" + an.name + "\", whose integrator is Newmark " + std::to_string(gamma) + " " +
            std::to_string(beta) + ": the element's -Newmark gamma and beta must be the integrator's");
    }
  }
  if (pml && !is_static) force.begin_dynamic_pml(s.fs, active_pml_elements(s.c, force));

  const bool linear = an.algorithm == io::Algorithm::Linear;
  const bool modified = an.algorithm == io::Algorithm::ModifiedNewton;
  const bool factor_once = modified && an.modified_newton_factor_once;
  const bool initial = modified && an.modified_newton_initial;
  const bool stored = s.os.tangent == TangentSource::Stored;
  // Linear: OpenSees commits the stress of the state determination before the solve with
  // the strain after it (Linear::solveCurrentStep updates the domain without another
  // getStress); for a material with history that pair is inconsistent, so FemoraX refuses
  // it rather than reproduce it.
  const bool relax = is_static && an.solution == io::StaticSolution::Relaxation;
  // A multi-node run (docs/design.md, "Multi-node: the plan", step 6): every holder of a shared equation gets the same
  // force, operator product and diagonal (summed over the holders in piece order) and every reduction is over the whole
  // model, so the holders take the same Newton and Krylov steps on it, bit for bit.
  const bool pieces = static_cast<bool>(s.hooks.sum);
  // The recorders (in a multi-node run each gathers its values from the pieces that own them).
  const auto record = [&](double t, const Vec& U, const Vec& V, const Vec& A) { recorders.record(t, U, V, A); };
  const auto global_max = [&](double x) { return pieces ? s.hooks.max(x) : x; };
  if (linear && !relax && force.has_state())
    throw io::UnsupportedComponent("unsupported component: the Linear algorithm in stage \"" + an.name +
                                   "\" with a material that has history state (OpenSees would commit a stress "
                                   "inconsistent with the strain); use Newton or ModifiedNewton. Run this model "
                                   "with the OpenSees backend.");

  SolvedContacts* const contacts = s.contacts && s.contacts->any_active() ? s.contacts : nullptr;
  if (contacts && !relax)
    throw io::UnsupportedComponent("unsupported component: contacts solved in the step in stage \"" + an.name + "\": they run in "
                                   "explicit stages and in gravity and static stages solved by dynamic relaxation, not in "
                                   "stages solved by Newton's method");
  // Solver: automatic unless the model sets it.
  solvers::SolveOptions so;
  so.relative_tolerance = an.solver_tolerance.value_or(1e-12);
  so.max_iterations = an.solver_max_iterations.value_or(
      static_cast<int>(std::max<std::int64_t>(200, std::min<std::int64_t>(s.n_model, 10000))));
  // Integrator constants (Newmark::newStep, displ == 1) per step size: substeps change them.
  auto coefficients = [&](double h) -> OperatorCoefficients {
    // ModifiedNewton -initial: the initial stiffness K_0 in the stiffness term (the damping
    // keeps its own terms, as Newmark::formEleTangent with INITIAL_TANGENT).
    if (is_static) return {1.0, 0.0, 0.0, initial};
    return {1.0, gamma / (beta * h), 1.0 / (beta * h * h), initial};
  };
  MatrixFreeOperator op(force, u, coefficients(an.dt), s.os);
  if (pieces) op.set_pieces(s.hooks.sum, s.hooks.pieces);
  // Preconditioner: Jacobi (the automatic choice today). Developer override for studies:
  // FEMORAX_PRECONDITIONER=chebyshev[:degree] (not a user setting; the model file's
  // preconditioner attribute is "auto" or "jacobi").
  solvers::Jacobi jacobi_pc;
  std::unique_ptr<solvers::Chebyshev> chebyshev;
  if (const char* e = std::getenv("FEMORAX_PRECONDITIONER"); e && std::string(e).rfind("chebyshev", 0) == 0) {
    solvers::ChebyshevOptions co;
    const std::string spec(e);
    if (const auto colon = spec.find(":"); colon != std::string::npos) co.degree = std::atoi(spec.c_str() + colon + 1);
    chebyshev = std::make_unique<solvers::Chebyshev>(co, s.lanes);
  }
  solvers::Preconditioner& jacobi = chebyshev ? static_cast<solvers::Preconditioner&>(*chebyshev)
                                              : static_cast<solvers::Preconditioner&>(jacobi_pc);
  solvers::KrylovSolver solver(so, s.lanes);
  rep.solver = op.info().symmetry == solvers::Symmetry::SymmetricPositiveDefinite ? "cg" : "gmres";
  rep.preconditioner = jacobi.name();
  bool have_tangent = false;  // the preconditioner and solver are set up for the current operator
  double tangent_h = an.dt;   // the step size of the operator's coefficients
  // ModifiedNewton -factoronce keeps the tangent across steps until an attempt fails its test
  // (ModifiedNewton::solveCurrentStep resets factorOnce) or the step size changes (Femora's
  // FemoraAnalyzeTransientStep issues the algorithm again).
  bool kept_tangent = false;
  auto update_tangent = [&](double h) {
    if (h != tangent_h) {
      op.set_coefficients(coefficients(h));
      tangent_h = h;
      have_tangent = false;
    }
    if (stored) force.store_tangents(u, s.os);
    if (!have_tangent || stored) {
      jacobi.setup(op);
      solver.setup(op, &jacobi);
    }
    have_tangent = true;
  };

  // Convergence test (OpenSees default without a test: NormUnbalance 1e-6, 25 iterations).
  const io::TestType test = an.test_type.value_or(io::TestType::NormUnbalance);
  const double tol = an.test_tol.value_or(1e-6);
  const int max_iter = an.test_max_iter.value_or(25);
  const char* test_name = test == io::TestType::NormUnbalance    ? "NormUnbalance"
                          : test == io::TestType::NormDispIncr   ? "NormDispIncr"
                          : test == io::TestType::UnbalanceRatio ? "the unbalanced force ratio"
                                                                 : "EnergyIncr";

  // Velocities the elements see: the committed ones (Newmark), none (Static).
  if (is_static) Kokkos::deep_copy(v, 0.0);
  else Kokkos::deep_copy(v, s.v_committed);

  // A force-based beam whose element iteration did not converge fails the attempt (OpenSees: update()
  // returns -1 and the step fails), so recovery can retry or substep it.
  io::Tag failed_element = -1;
  auto form_unbalance = [&] {
    force.compute(s.fs);  // f_int(u) + Rayleigh damping forces at v (v = 0 in static stages)
    failed_element = force.failed_element();
    if (pieces) failed_element = static_cast<io::Tag>(s.hooks.max(static_cast<double>(failed_element)));
    motions.apply_drm(time, force.f);  // H5DRM forces (external loads) at the load time
    if (pieces) s.hooks.sum(force.f);  // a multi-node run: every holder's force on the shared equations
    if (!is_static) {
      force.apply_operator({0.0, 0.0, 1.0}, s.os, u, a, s.tmp);
      if (pieces) s.hooks.sum(s.tmp);  // M a: the masses of every holder
    }
    form_residual(s.b, force.f, s.tmp, !is_static, motions.accel(), motions.dof(), motions.num_active(), s.mr[0],
                  s.mr[1], s.mr[2]);
    force.zero_inactive(s.b);  // staged construction: inactive equations take no load and stay where they are
    if (contacts) contacts->add_forces(s.b);
  };
  // A failed solve fails the step (OpenSees: the algorithm returns an error, the analysis
  // reverts), so recovery can retry or substep it.
  std::string solve_failure;
  auto solve = [&]() -> bool {
    const auto r = solver.solve(s.b, s.du);  // initial guess: the previous increment
    rep.krylov_iterations += r.iterations;
    if (solver.fell_back()) rep.fell_back = true;
    // Linear takes the solve as the step's answer, so it must converge. Newton-type
    // algorithms accept an inexact increment (the outer test governs) once the solve has
    // reduced the residual by six orders.
    const bool good_enough = !linear && r.final_residual <= 1e-6 * r.rhs_norm;
    if (!r.converged && !good_enough) {
      solve_failure = "the " + solver.name() + " solve did not converge in " + std::to_string(r.iterations) +
                      " iterations (residual " + std::to_string(r.final_residual) + " of " +
                      std::to_string(r.rhs_norm) + ")";
      return false;
    }
    return true;
  };
  // The force the unbalanced one is measured against: the largest unbalanced force at the start of a load step so far. Cables that
  // carry the loads in the model's own geometry leave only rounding there (a bridge under its dead load), so with cables in tension
  // the loads count as well, and without loads (a net that holds itself) the tension does.
  const double tension = global_max(s.c.cable_tension);
  auto raise_reference = [&](double rmax) {
    s.relax_reference = std::max(s.relax_reference, rmax);
    if (tension == 0.0) return;
    Kokkos::deep_copy(force.f, 0.0);
    motions.apply_drm(time, force.f);
    if (pieces) s.hooks.sum(force.f);
    s.relax_reference = std::max(s.relax_reference, global_max(max_abs(Kokkos::subview(force.f, std::pair{std::size_t{0}, static_cast<std::size_t>(s.n)}))));
    if (s.relax_reference < 1e-9 * tension) s.relax_reference = tension;
  };
  auto test_value = [&] {
    switch (test) {
      case io::TestType::NormUnbalance: return s.ops->norm2(s.b);
      case io::TestType::NormDispIncr: return s.ops->norm2(s.du);
      case io::TestType::UnbalanceRatio: {  // the largest unbalanced force over the reference (relaxation's measure)
        const double rmax = global_max(max_abs(s.b));
        return s.relax_reference > 0.0 ? rmax / s.relax_reference : rmax;
      }
      case io::TestType::EnergyIncr: break;
    }
    return 0.5 * std::abs(s.ops->dot(s.du, s.b));
  };

  // Dynamic relaxation: FLAC's density scaling (docs/design.md, "Dynamic relaxation for static stages"). The inertia is
  // fictitious, so each equation's mass is lambda_max (D^-1 K_0) (1 + alpha) D_qq / 4, D the diagonal of the initial stiffness K_0
  // (an upper bound of the tangent's, so the step stays stable as the materials yield), lambda_max estimated by power
  // iteration (Chebyshev's setup, a fixed start: deterministic) with a safety factor, and the pseudo step is 1: every
  // part of the model, stiff or soft, converges at the same pace. Formed at the start of each load step.
  // A cable's stiffness turns with it, so K_0 has its bound in every direction instead (OperatorCoefficients::stiffest).
  bool cables = false;
  if (relax) {
    for (const auto& b : s.c.batches) cables |= b.element == io::ElementType::Cable;
    cables = global_max(cables ? 1.0 : 0.0) > 0.0;
  }
  double relax_lambda = 0.0;
  std::unique_ptr<MatrixFreeOperator> relax_op;
  if (relax) {
    if (!(an.relaxation_tolerance > 0.0) || !(an.relaxation_damping > 0.0 && an.relaxation_damping < 1.0) ||
        an.relaxation_max_steps <= 0)
      throw io::ModelError("stage \"" + an.name + "\": dynamic relaxation needs a tolerance > 0, a damping between 0 and 1 "
                           "and a positive step limit");
    if (!s.relax_m.data()) {
      s.relax_m = Vec("relax_m", static_cast<std::size_t>(s.n));
      s.relax_v = Vec("relax_v", static_cast<std::size_t>(s.n));
      s.relax_d = Vec("relax_d", static_cast<std::size_t>(s.n));
      s.relax_u0 = Vec("relax_u0", static_cast<std::size_t>(s.n));
      s.relax_b0 = Vec("relax_b0", static_cast<std::size_t>(s.n));
      s.relax_up = Vec("relax_up", static_cast<std::size_t>(s.n));
      s.relax_bp = Vec("relax_bp", static_cast<std::size_t>(s.n));
    }
    relax_op = std::make_unique<MatrixFreeOperator>(force, u, OperatorCoefficients{1.0, 0.0, 0.0, true, true}, s.os);
    if (pieces) relax_op->set_pieces(s.hooks.sum, s.hooks.pieces);
  }
  std::function<void(Index)> check_diagonal;  // stops the run naming a free DOF without stiffness
  bool relax_blocks_on = false;
  double relax_scale = 0.0;        // the tie blocks' scale (lambda_max (1 + alpha) / 4)
  double relax_mass_factor = an.relaxation_mass_factor;  // doubled when a piece diverges, for the rest of the stage
  auto relax_mass = [&] {
    if (stored) force.store_tangents(u, s.os);
    relax_blocks_on = false;
    // Tie blocks (docs/design.md, "General gravity"). On several processes every decision here is the whole model's
    // (each step below is collective): whether any piece has constraint rows, whether any has a block; each piece's
    // blocks are its own (the cutter keeps a tie group in one piece; a group with a shared equation keeps the
    // diagonal), and a piece without a block updates its equations by the diagonal in the blocks' coordinates.
    // The contacts take the diagonal's mass. Both are the whole model's answers: blocks.build is a collective call.
    const bool any_contacts = global_max(contacts ? 1.0 : 0.0) > 0.0;
    const bool rows = !any_contacts && global_max(s.c.dofs.num_constrained() > 0 ? 1.0 : 0.0) > 0.0;
    if (rows) {
      const auto t0 = std::chrono::steady_clock::now();
      relax_op->diagonal(s.relax_d);
      auto apply = [&](const Vec& x, const Vec& y) { relax_op->apply(x, y); };
      RelaxBlocks::PieceHooks block_hooks;
      if (pieces) {
        block_hooks.shared.assign(static_cast<std::size_t>(s.n), 0);
        for (const auto& list : s.c.subdomain.shared)
          for (const auto q : list) block_hooks.shared[static_cast<std::size_t>(q)] = 1;
        block_hooks.max = [&](double x) { return s.hooks.max(x); };
        block_hooks.pieces = s.hooks.pieces;
      }
      RelaxBlocks::Summary bs = s.relax_blocks.build(s.c, s.relax_d, apply, pieces ? &block_hooks : nullptr);
      if (pieces) {  // the whole model's numbers for the summary (each collective, on every process)
        bs.blocks = static_cast<int>(s.hooks.pieces->sum(bs.blocks));
        bs.too_large = static_cast<int>(s.hooks.pieces->sum(bs.too_large));
        bs.not_positive = static_cast<int>(s.hooks.pieces->sum(bs.not_positive));
        bs.shared = static_cast<int>(s.hooks.pieces->sum(bs.shared));
        bs.largest = static_cast<int>(global_max(bs.largest));
        bs.colours = static_cast<int>(global_max(bs.colours));
        bs.probes = static_cast<std::int64_t>(global_max(static_cast<double>(bs.probes)));
        bs.bytes = s.hooks.pieces->sum(bs.bytes);
      }
      if (verbose && bs.too_large + bs.not_positive + bs.shared > 0)
        out.line("femorax: %s | %d tie groups keep the diagonal mass (%d of more than %d equations, %d not positive "
                 "definite, %d with an equation of another piece)\n",
                    an.name.c_str(), bs.too_large + bs.not_positive + bs.shared, bs.too_large, RelaxBlocks::kMaxBlock,
                    bs.not_positive, bs.shared);
      if (global_max(s.relax_blocks.count() > 0 ? 1.0 : 0.0) > 0.0) {
        relax_lambda = s.relax_blocks.estimate(apply, s.lanes, pieces ? s.hooks.pieces : nullptr);
        relax_scale = kRelaxBlockSafety * relax_lambda * (1.0 + an.relaxation_damping) / 4.0;
        relax_blocks_on = true;
        const bool first = rep.relaxation_blocks == 0;
        rep.relaxation_blocks = std::max<std::int64_t>(rep.relaxation_blocks, bs.blocks);
        if (verbose && first) {
          out.line("femorax: %s | relaxation's mass: %d tie blocks (the largest %d equations, %.1f MB; %d colours, "
                   "%lld probes), lambda_max %.4g, %.2f s\n",
                      an.name.c_str(), bs.blocks, bs.largest, bs.bytes / 1e6, bs.colours,
                      static_cast<long long>(bs.probes), relax_lambda,
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
          std::fflush(stdout);
        }
      }
    }
    if (relax_blocks_on) {
      check_diagonal(scale_mass(s.relax_d, s.relax_m, relax_scale));
      return;
    }
    solvers::ChebyshevOptions co;
    co.power_iterations = 50;
    co.safety = 1.25;
    solvers::Chebyshev estimate(co, s.lanes);
    estimate.setup(*relax_op);
    relax_lambda = estimate.lambda_max();
    relax_op->diagonal(s.relax_d);
    // The local damping force -alpha |r| sign(v) points with the unbalanced force in the fastest mode (velocity and force
    // change sign every step there), so it acts as (1 + alpha) times the stiffness: the mass takes that factor too.
    check_diagonal(scale_mass(s.relax_d, s.relax_m, relax_mass_factor * relax_lambda * (1.0 + an.relaxation_damping) / 4.0));
  };
  auto contact_mass = [&] {  // after every change of relax_m
    if (!contacts) return;
    const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), s.relax_m);
    contacts->prepare(s.c, std::vector<double>(h.data(), h.data() + h.extent(0)), nullptr);
  };
  check_diagonal = [&](Index bad) {
    if (global_max(bad >= 0 ? 1.0 : 0.0) > 0.0) {  // every process stops
      std::string where = bad >= 0 ? "equation " + std::to_string(bad) : "an equation of another piece";
      for (std::int32_t i = 0; i < s.c.dofs.num_nodes(); ++i)
        for (int d = 0; d < s.c.dofs.ndf[static_cast<std::size_t>(i)]; ++d)
          if (s.c.dofs.equation(i, d) == bad)
            where = "node " + std::to_string(s.c.dofs.node_tag[static_cast<std::size_t>(i)]) + " DOF " + std::to_string(d + 1);
      throw io::ModelError("stage \"" + an.name + "\": dynamic relaxation needs stiffness on every free DOF; " + where +
                           " has none");
    }
  };
  std::int64_t relax_steps = 0;
  std::int64_t relax_pieces = 0;
  std::int64_t relax_probes = 0, relax_unstable = 0;  // the divergence watch's stability checks, and those unstable
  double relax_ratio = 0.0;
  double relax_ratio_sum = 0.0;  // the whole unbalanced load over the whole applied load (measurement)

  // LoadControl state (one integrator per stage, as Femora writes one per analysis).
  double dlambda = an.load_increment;
  const double dmin = an.load_min_increment.value_or(an.load_increment);
  const double dmax = an.load_max_increment.value_or(an.load_increment);
  const double spec_iter = an.load_min_increment && an.load_max_increment ? an.load_num_iter : 1;
  double last_iter = spec_iter;

  // Developer switches (not user settings): every Newton iteration's test value, for
  // comparisons with OpenSees' test print flag; every retry and substep (stage, retry, limit,
  // step size as Femora's FEMORA_PROGRESS|RETRY lines print them, then the step's time).
  const bool trace_iterations = std::getenv("FEMORAX_TRACE_ITERATIONS") != nullptr;
  const bool trace_events = std::getenv("FEMORAX_TRACE_EVENTS") != nullptr;

  // Femora's retry and substep recovery (schema 0.5): a failed step goes back to the
  // committed state and is retried at the same size up to max_retries times; then, below
  // num_sublevels, it is split into num_substeps steps one level down, each with the same
  // recovery. Static stages retry only.
  const int max_retries = an.max_retries.value_or(0);
  const int num_sublevels = is_static ? 0 : an.num_sublevels.value_or(0);
  const int num_substeps = an.num_substeps.value_or(2);
  std::string failure;  // the last failed attempt
  double attempt_time = 0.0;

  // One step of size h (static: the load increment): newStep, the algorithm, then commit and
  // record. On failure everything returns to the committed state (Domain::revertToLastCommit,
  // Newmark::revertToLastStep) and the step returns false.
  auto attempt = [&](double h) -> bool {
    const double time0 = time;
    if (is_static) {
      dlambda *= spec_iter / last_iter;
      if (dlambda < dmin) dlambda = dmin;
      else if (dlambda > dmax) dlambda = dmax;
      Kokkos::deep_copy(s.ut, u);
      time += dlambda;
      last_iter = 0;
    } else {
      const double a1 = 1.0 - gamma / beta, a2 = h * (1.0 - 0.5 * gamma / beta);
      const double a3 = -1.0 / (beta * h), a4 = 1.0 - 0.5 / beta;
      newmark_predict(u, v, a, s.ut, s.vt, s.at, a1, a2, a3, a4);
      time += h;
    }
    attempt_time = time;
    // The step every material update of this attempt belongs to (Uniform damping's filters).
    force.step = StepContext{time, is_static ? time - time0 : h, is_static ? 0 : 1};
    motions.load_factors(time, force.step);  // the element loads' factors at the trial time
    Kokkos::deep_copy(s.du0, s.du);  // the solver's initial guess, restored on failure
    motions.evaluate(time);
    const OperatorCoefficients k = coefficients(h);
    auto update = [&] {
      if (is_static) VectorOps::axpy(1.0, s.du, u);
      else newmark_update(s.du, u, v, a, k.damping, k.mass);
    };
    int iterations = 0;
    bool ok = true;
    if (relax) {
      // From rest: pseudo steps until the largest unbalanced force is below the tolerance times the reference force,
      // checked every 10 steps; the trial state is the last state determination's, committed below.
      // A load step that stalls (docs/design.md, "General gravity") goes back to its last committed state and goes on in
      // pieces: each piece relaxes b - (1 - target) b0 from rest (b0 the unbalanced force at the load step's start, the
      // target the fraction of it balanced at the piece's end) without commits, and a piece that settles is committed.
      // So the materials see one increment per piece, as a Newton step's, and never the pseudo motion's swings. The
      // first stall cuts the rest in quarters, a stalled piece is halved, down to 1/256; after two pieces in a row that
      // settle the width doubles, up to a quarter (adaptive load stepping: fine pieces where the load path is hard).
      relax_mass();
      contact_mass();
      if (contacts) contacts->commit(u);
      Kokkos::deep_copy(s.relax_u0, u);  // the last committed piece's displacement
      double done = 0.0;                 // the fraction of b0 balanced and committed
      double width = 1.0 / static_cast<double>(std::max(1, an.relaxation_pieces));
      const double widest = std::min(width, 0.25);  // the width pieces grow back to after a stall
      int settled_in_row = 0;
      // The stalls at the current start of the pieces (since the last committed piece): for the failure's message.
      std::vector<std::pair<double, double>> stalls_here;  // (best ratio, piece width)
      bool have_b0 = false;
      auto form_b0 = [&] {  // the unbalanced force at the load step's start (u = relax_u0, nothing committed yet)
        Kokkos::deep_copy(u, s.relax_u0);
        form_unbalance();
        Kokkos::deep_copy(s.relax_b0, s.b);
        have_b0 = true;
      };
      if (width < 1.0) form_b0();
      // The divergence watch's question (kRelaxDivergence): is the pseudo motion unstable, or a transient? An
      // instability grows because the mass no longer holds the current tangent: the pseudo step is stable while
      // lambda_max of the tangent in the mass's coordinates (D^-1/2 K_t D^-1/2 with the diagonal, S^-1 K_t S^-T with the
      // tie blocks) is at most what the mass was scaled for. So it is measured: power iteration on differences of the
      // force, K_t w ~ (f(u + e w) - f(u)) / e, from the estimates' start vector, times their safety 1.25. The step is a
      // Jacobian-vector product's usual one, e = sqrt(eps) (1 + |u|) / |w| (max norms): u changes by about 1.5e-8 of
      // 1 + |u|, far above its rounding and far below a change of the materials' branch. A step from the mass instead
      // (a force change of 1e-6 of the reference along the diagonal) was 1e-15 with tie blocks, whose equations the
      // diagonal does not describe: the difference was rounding, and an elastic pile read 1,537 for 2.5. A force that is
      // not finite is unstable without a measurement.
      // u and the unbalanced force are restored (the trial state is formed again from u). After a transient the piece
      // measures again only once its unbalanced force has doubled (probe_above): an instability grows on.
      auto unstable = [&](double rmax, double offset, double& probe_above) -> bool {
        if (!std::isfinite(rmax)) return true;
        if (rmax <= probe_above) return false;
        probe_above = 2.0 * rmax;
        ++relax_probes;
        const Vec& x = s.vt;  // free in static stages (Newmark's predictor)
        const Vec& w = s.at;
        const Vec& y = s.tmp;
        Kokkos::deep_copy(s.relax_up, u);
        Kokkos::deep_copy(s.relax_bp, s.b);
        probe_start(x, pieces ? s.hooks.pieces : nullptr);
        const double umax = global_max(max_abs(u));
        double lambda = 0.0;
        for (int it = 0; it < kRelaxProbeIterations; ++it) {
          const double nx = s.ops->norm2(x);
          if (!(nx > 0.0)) break;
          VectorOps::axpy(1.0 / nx - 1.0, x, x);  // x /= |x|
          if (relax_blocks_on) s.relax_blocks.upper(x, w);
          else scale_by_root(s.relax_d, x, w);
          const double dw = global_max(max_abs(w));
          if (!(dw > 0.0)) break;
          const double e = std::sqrt(std::numeric_limits<double>::epsilon()) * (1.0 + umax) / dw;
          Kokkos::deep_copy(u, s.relax_up);
          VectorOps::axpy(e, w, u);
          form_unbalance();
          if (offset != 0.0) VectorOps::axpy(offset, s.relax_b0, s.b);
          VectorOps::copy(s.relax_bp, y);
          VectorOps::axpy(-1.0, s.b, y);         // b(u) - b(u + e w) = f(u + e w) - f(u)
          VectorOps::axpy(1.0 / e - 1.0, y, y);  // / e
          if (relax_blocks_on) s.relax_blocks.lower(y, x);
          else scale_by_root(s.relax_d, y, x);
          lambda = s.ops->norm2(x);
        }
        Kokkos::deep_copy(u, s.relax_up);
        form_unbalance();
        Kokkos::deep_copy(s.b, s.relax_bp);
        const double held = relax_mass_factor * (relax_blocks_on ? kRelaxBlockSafety : 1.0) * relax_lambda;
        const bool broke = !(1.25 * lambda <= held);
        if (broke) ++relax_unstable;
        if (verbose) {
          std::printf("femorax: %s | load step %lld | the unbalanced force ratio %.3e passed the divergence watch; "
                      "lambda_max of the tangent %.4g against %.4g that the mass holds: %s\n",
                      an.name.c_str(), static_cast<long long>(rep.steps + 1),
                      s.relax_reference > 0.0 ? rmax / s.relax_reference : 0.0, 1.25 * lambda, held,
                      broke ? "unstable" : "a transient, going on");
          std::fflush(stdout);
        }
        return broke;
      };
      while (ok) {
        const double target = std::min(1.0, done + width);
        const double scale = -(1.0 - target);
        const double offset = target < 1.0 ? scale : 0.0;  // the piece's part of b0 (none in the last piece)
        double best = std::numeric_limits<double>::infinity(), best_mark = best, start_ratio = 0.0;
        double probe_above = 0.0;
        const auto stall_steps =
            static_cast<std::int64_t>(std::llround(static_cast<double>(kRelaxStallSteps) * (cables ? kRelaxCableWait : 1.0) *
                                                   std::sqrt(std::max(1.0, relax_mass_factor))));
        std::int64_t best_mark_pk = 0;
        bool stalled = false, diverged = false;
        Kokkos::deep_copy(s.relax_v, 0.0);
        for (std::int64_t pk = 0;; ++pk) {
          form_unbalance();
          if (failed_element >= 0) {
            ok = false;
            failure = "the element iteration of element " + std::to_string(failed_element) +
                      " (force-based beam) did not converge";
            break;
          }
          if (target < 1.0) VectorOps::axpy(scale, s.relax_b0, s.b);
          if (pk % 10 != 0 && pk < kRelaxWatchedSteps && relax_mass_factor < kRelaxLargestMassFactor) {
            const double rmax = global_max(max_abs(s.b));
            if ((!std::isfinite(rmax) ||
                 (s.relax_reference > 0.0 &&
                  rmax / s.relax_reference > std::max(kRelaxDivergence * start_ratio, kRelaxDivergenceRatio))) &&
                unstable(rmax, offset, probe_above)) {
              relax_ratio = s.relax_reference > 0.0 ? rmax / s.relax_reference : 0.0;
              relax_steps += pk;
              diverged = true;
              break;
            }
          }
          if (pk % 10 == 0) {
            const double rmax = global_max(max_abs(s.b));
            if (pk == 0 && std::isfinite(rmax)) raise_reference(rmax);
            relax_ratio = s.relax_reference > 0.0 ? rmax / s.relax_reference : 0.0;
            if (pk == 0) start_ratio = relax_ratio;
            if (!std::isfinite(rmax) ||
                (pk > 0 && relax_ratio > std::max(kRelaxDivergence * start_ratio, kRelaxDivergenceRatio))) {
              if (relax_mass_factor < kRelaxLargestMassFactor) {
                if (unstable(rmax, offset, probe_above)) {  // the piece again with twice the mass
                  relax_steps += pk;
                  diverged = true;
                  break;
                }
              } else if (!std::isfinite(rmax)) {
                char msg[200];
                std::snprintf(msg, sizeof(msg),
                              "dynamic relaxation diverged (the unbalanced force is not finite after %lld pseudo steps, "
                              "with %g times the mass)",
                              static_cast<long long>(pk), relax_mass_factor);
                failure = msg;
                ok = false;
                break;
              }
            }
            // Femora's progress record (exec/progress.hpp): how far the unbalanced force has fallen from the piece's
            // start towards the tolerance, on a log scale, over the stage's load steps and the pieces committed.
            if (s.progress && std::isfinite(relax_ratio)) {
              double f = 1.0;
              if (relax_ratio > an.relaxation_tolerance && start_ratio > an.relaxation_tolerance)
                f = std::clamp(std::log(start_ratio / relax_ratio) / std::log(start_ratio / an.relaxation_tolerance), 0.0,
                               1.0);
              const double steps = static_cast<double>(std::max<std::int64_t>(1, an.num_steps.value_or(1)));
              s.progress->update(100.0 * (static_cast<double>(rep.steps) + done + (target - done) * f) / steps);
            }
            // Reuse the convergence check so progress adds no device or MPI reductions. With Femora's progress
            // records their bar shows it instead.
            if (verbose && !(s.progress && s.progress->enabled()) && pk % 1000 == 0 && (pk > 0 || rep.steps == 0)) {
              const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
              std::printf("femorax: %s | load step %lld | pseudo step %lld | unbalanced force ratio %.4e "
                          "(tolerance %.2e) | stage elapsed %.1f s\n",
                          an.name.c_str(), static_cast<long long>(rep.steps + 1), static_cast<long long>(pk),
                          relax_ratio, an.relaxation_tolerance, elapsed);
              std::fflush(stdout);
            }
            if (pk == 0 || relax_ratio <= an.relaxation_tolerance || pk >= an.relaxation_max_steps) {
              const double rsum =
                  pieces ? s.hooks.pieces->sum(sum_abs_weighted(s.b, s.hooks.pieces->owned)) : sum_abs(s.b);
              if (pk == 0) s.relax_reference_sum = std::max(s.relax_reference_sum, rsum);
              relax_ratio_sum = s.relax_reference_sum > 0.0 ? rsum / s.relax_reference_sum : 0.0;
            }
            if (relax_ratio <= an.relaxation_tolerance) {
              relax_steps += pk;
              break;
            }
            if (pk >= an.relaxation_max_steps) {
              char msg[400];
              std::snprintf(msg, sizeof(msg),
                            "dynamic relaxation did not converge in %lld pseudo steps (unbalanced force ratio %.3g, "
                            "tolerance %.3g; the whole unbalanced load %.3g of the whole applied load, %.4g against "
                            "%.4g)",
                            static_cast<long long>(pk), relax_ratio, an.relaxation_tolerance, relax_ratio_sum,
                            relax_ratio_sum * s.relax_reference_sum, s.relax_reference_sum);
              failure = msg;
              relax_steps += pk;
              ok = false;
              break;
            }
            // A stall: the best ratio not 10 % better for as many pseudo steps as it took to get there (at least
            // kRelaxStallSteps sqrt(mass factor)). A slow but steady balance is never cut: pieces do not make it faster.
            best = std::min(best, relax_ratio);
            if (best <= 0.9 * best_mark) {
              best_mark = best;
              best_mark_pk = pk;
            } else if (pk - best_mark_pk > std::max(stall_steps, best_mark_pk)) {
              relax_steps += pk;
              stalled = true;
              break;
            }
          }
          if (relax_blocks_on)
            s.relax_blocks.update(s.b, s.relax_v, u, relax_mass_factor * relax_scale, an.relaxation_damping);
          else
            relax_update(s.b, s.relax_m, s.relax_v, u, 1.0, an.relaxation_damping);
          if (contacts) contacts->relax(u, s.relax_v);
        }
        if (!ok) break;
        if (diverged) {
          relax_mass_factor *= 2.0;
          if (verbose) {
            std::printf("femorax: %s | load step %lld | the pseudo motion diverged (unbalanced force ratio %.3e); going "
                        "on from %.4g of it with %g times the mass\n",
                        an.name.c_str(), static_cast<long long>(rep.steps + 1), relax_ratio, done, relax_mass_factor);
            std::fflush(stdout);
          }
          if (!relax_blocks_on)
            scale_mass(s.relax_d, s.relax_m, relax_mass_factor * relax_lambda * (1.0 + an.relaxation_damping) / 4.0);
          contact_mass();
          if (contacts) contacts->back();
          Kokkos::deep_copy(u, s.relax_u0);
          continue;
        }
        if (stalled) {
          const double next = width == 1.0 ? 0.25 : 0.5 * width;
          stalls_here.emplace_back(best, width);
          if (next < kRelaxSmallestPiece) {
            char msg[300];
            std::snprintf(msg, sizeof(msg),
                          "dynamic relaxation stalled at an unbalanced force ratio of %.3g (tolerance %.3g) in a piece "
                          "of %.4g of the load step, the smallest allowed",
                          best, an.relaxation_tolerance, width);
            failure = msg;
            failure += relaxation_floor_hint(stalls_here, an.relaxation_tolerance);
            ok = false;
            break;
          }
          if (verbose) {
            std::printf("femorax: %s | load step %lld | stalled at an unbalanced force ratio of %.3e; going on from "
                        "%.4g of it in pieces of %.4g\n",
                        an.name.c_str(), static_cast<long long>(rep.steps + 1), best, done, next);
            std::fflush(stdout);
          }
          if (contacts) contacts->back();
          if (!have_b0) form_b0();
          Kokkos::deep_copy(u, s.relax_u0);
          width = next;
          settled_in_row = 0;
          continue;
        }
        ++relax_pieces;
        if (contacts) contacts->commit(u);
        if (target >= 1.0) break;  // the last piece: committed with the load step
        force.commit_state();
        Kokkos::deep_copy(s.relax_u0, u);
        done = target;
        stalls_here.clear();
        if (width < widest && ++settled_in_row >= kRelaxPiecesBeforeGrowth) {
          width = std::min(widest, 2.0 * width);
          settled_in_row = 0;
        }
      }
      iterations = 1;
    } else if (linear) {
      update_tangent(h);
      form_unbalance();
      if (failed_element >= 0) {
        ok = false;
        failure = "the element iteration of element " + std::to_string(failed_element) +
                  " (force-based beam) did not converge";
      } else {
        ok = solve();
        if (ok) update();
        if (!ok) failure = solve_failure;
      }
      iterations = 1;
    } else {
      form_unbalance();
      // The purpose stages' test (io::TestType::UnbalanceRatio): the reference is the largest unbalanced force at the
      // start of a step so far in the run, as dynamic relaxation's.
      if (test == io::TestType::UnbalanceRatio && failed_element < 0)
        raise_reference(global_max(max_abs(s.b)));
      auto element_failed = [&] {
        if (failed_element < 0) return false;
        failure = "the element iteration of element " + std::to_string(failed_element) +
                  " (force-based beam) did not converge";
        ok = false;
        return true;
      };
      // ModifiedNewton: the tangent once per attempt, after the first unbalance; -factoronce:
      // once while it stays valid.
      if (modified && !(factor_once && kept_tangent && h == tangent_h)) update_tangent(h);
      kept_tangent = factor_once;
      int iter = 1;
      while (!element_failed()) {
        if (!modified) update_tangent(h);
        if (!solve()) {
          ok = false;
          failure = solve_failure;
          break;
        }
        update();
        form_unbalance();
        if (element_failed()) break;
        const double value = test_value();
        iterations = iter;
        if (trace_iterations) std::printf("femorax-trace: %s step %lld iteration %d %.17g\n", an.name.c_str(),
                                          static_cast<long long>(rep.steps + 1), iter, value);
        if (value <= tol) break;
        if (iter >= max_iter) {
          char msg[200];
          std::snprintf(msg, sizeof(msg), "did not converge in %d iterations (%s = %.6g, tolerance %.6g)", iter,
                        test_name, value, tol);
          failure = msg;
          ok = false;
          kept_tangent = false;  // OpenSees: factorOnce = 1 after a failed test
          break;
        }
        ++iter;
      }
    }
    rep.newton_iterations += iterations;
    if (is_static) last_iter = iterations;  // LoadControl counts the failed attempt's updates too
    if (!ok) {
      if (contacts) contacts->back();
      if (is_static) Kokkos::deep_copy(u, s.ut);
      else {
        Kokkos::deep_copy(u, s.ut);
        Kokkos::deep_copy(v, s.vt);
        Kokkos::deep_copy(a, s.at);
      }
      Kokkos::deep_copy(s.du, s.du0);
      time = time0;
      ++rep.failed_attempts;
      return false;
    }
    rep.max_newton_iterations = std::max(rep.max_newton_iterations, iterations);
    ++rep.commits;
    // commit (the materials' trial state, from the last state determination at the
    // converged displacement), then record.
    force.commit_state();
    motions.commit_drm();
    if (force.has_constraints()) {  // the constrained nodes' values (their slots), when a recorder is due
      if (recorders.due(time)) {
        force.expand_displacement(force.u);
        force.expanded_copy(is_static ? s.v_committed : v, s.v_out);
        force.expanded_copy(a, s.a_out);
      }
      record(time, force.u, s.v_out, s.a_out);
    } else {
      record(time, u, is_static ? s.v_committed : v, a);
    }
    return true;
  };

  std::function<bool(double, int)> recover = [&](double h, int level) -> bool {
    if (attempt(h)) return true;
    for (int r = 1; r <= max_retries; ++r) {
      ++rep.retries;
      if (trace_events)
        std::printf("femorax-event|RETRY|%s|%d|%d|%.15g|%.17g\n", an.name.c_str(), r, max_retries, h, time + h);
      if (attempt(h)) return true;
    }
    if (level >= num_sublevels) return false;
    ++rep.substepped;
    const double hs = h / static_cast<double>(num_substeps);
    if (trace_events)
      std::printf("femorax-event|SUBSTEP|%s|%d|%.15g|%.17g\n", an.name.c_str(), level + 1, hs, time);
    for (int i = 0; i < num_substeps; ++i)
      if (!recover(hs, level + 1)) return false;
    return true;
  };

  const double final_time = an.final_time ? as_tcl_time(*an.final_time) : 0.0;
  auto more = [&] { return an.final_time ? as_tcl_time(time) < final_time : rep.steps < *an.num_steps; };
  // OpenSees' `initialize` (after `analysis`) commits the domain once before the first step
  // (DirectIntegrationAnalysis::initialize -> integrator commit -> Domain::commit), which records the
  // starting state at the stage's time: the t = 0 sample of Femora's earthquake recorders.
  if (an.initialize) {
    if (force.has_constraints()) {
      force.expand_displacement(force.u);
      force.expanded_copy(is_static ? s.v_committed : v, s.v_out);
      force.expanded_copy(a, s.a_out);
      record(time, force.u, s.v_out, s.a_out);
    } else {
      record(time, u, is_static ? s.v_committed : v, a);
    }
  }
  // Femora's progress records (exec/progress.hpp): a stage solved by dynamic relaxation in percent of its balance
  // (updated in its pseudo steps above), a dynamic stage in simulated time, a static one in load steps.
  const bool by_time = !relax && (!is_static || an.final_time.has_value());
  auto progress_value = [&] {
    if (relax)
      return 100.0 * static_cast<double>(rep.steps) / static_cast<double>(std::max<std::int64_t>(1, an.num_steps.value_or(1)));
    return by_time ? time : static_cast<double>(rep.steps);
  };
  if (s.progress) {
    if (relax) s.progress->start(an.name, 100.0, "%", 0.0);
    else if (by_time)
      s.progress->start(an.name, an.final_time ? final_time : time + static_cast<double>(an.num_steps.value_or(0)) * an.dt,
                        "s", time);
    else s.progress->start(an.name, static_cast<double>(an.num_steps.value_or(0)), "step", 0.0);
  }
  while (more()) {
    if (!recover(an.dt, 0)) {
      char msg[512];
      std::snprintf(msg, sizeof(msg), "stage \"%s\": step %lld (t = %.10g) %s", an.name.c_str(),
                    static_cast<long long>(rep.steps + 1), attempt_time, failure.c_str());
      std::string m(msg);
      if (max_retries > 0 || num_sublevels > 0) {
        std::snprintf(msg, sizeof(msg), "; recovery exhausted (%d retries, %d sublevels of %d substeps)",
                      max_retries, num_sublevels, num_substeps);
        m += msg;
      }
      throw io::ModelError(m);
    }
    ++rep.steps;
    if (s.progress) s.progress->update(progress_value());
  }
  if (!is_static) Kokkos::deep_copy(s.v_committed, v);
  Kokkos::fence();
  rep.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  if (relax) {
    rep.relaxation_pseudo_steps = relax_steps;
    rep.relaxation_reference = s.relax_reference;
    rep.relaxation_pieces = relax_pieces;
    rep.relaxation_mass_factor = relax_mass_factor;
    rep.relaxation_probes = relax_probes;
    rep.relaxation_unstable = relax_unstable;
  }
  // The stage's END record with its numbers; its summary line goes to run.log.
  if (s.progress) {
    Fields f;
    if (relax)
      f.field("method", "relaxation")
          .field("steps", rep.steps)
          .field("pseudo_steps", relax_steps)
          .field("pieces", relax_pieces)
          .field("ratio", relax_ratio)
          .field("tolerance", an.relaxation_tolerance);
    else
      f.field("method", "implicit")
          .field("scheme", io::to_string(an.integrator))
          .field("algorithm", linear ? "Linear" : modified ? "ModifiedNewton" : "Newton")
          .field("steps", rep.steps)
          .field("newton", static_cast<double>(rep.newton_iterations) / std::max<std::int64_t>(1, rep.commits))
          .field("krylov", static_cast<double>(rep.krylov_iterations) / std::max<std::int64_t>(1, rep.newton_iterations))
          .field("solver", rep.solver)
          .field("retries", rep.retries)
          .field("substepped", rep.substepped);
    s.progress->end(progress_value(), f.field("seconds", rep.seconds).str());
  }
  if (verbose && rep.steps > 0 && relax) {
    char in_pieces[320] = "";
    if (relax_pieces > rep.steps)
      std::snprintf(in_pieces, sizeof(in_pieces), " (stalled: %lld pieces in all)", static_cast<long long>(relax_pieces));
    if (relax_mass_factor != an.relaxation_mass_factor)
      std::snprintf(in_pieces + std::strlen(in_pieces), sizeof(in_pieces) - std::strlen(in_pieces),
                    " (diverged: %g times the mass)", relax_mass_factor);
    if (relax_probes > relax_unstable)
      std::snprintf(in_pieces + std::strlen(in_pieces), sizeof(in_pieces) - std::strlen(in_pieces),
                    " (%lld transients passed the divergence watch, the mass kept)",
                    static_cast<long long>(relax_probes - relax_unstable));
    out.line("femorax: stage %s: LoadControl, dynamic relaxation, %lld steps, %.0f pseudo steps per step%s (%s, "
                "lambda_max %.4g; local damping %.2f; unbalanced force ratio %.2g at the end, tolerance %.2g; the "
                "whole unbalanced load %.2g of the whole applied load, %.4g against %.4g; the largest at a node %.4g "
                "against %.4g), %.3f s\n",
                an.name.c_str(), static_cast<long long>(rep.steps),
                static_cast<double>(relax_steps) / static_cast<double>(rep.steps), in_pieces,
                relax_blocks_on ? "tie blocks and density scaling" : "density scaling", relax_lambda,
                an.relaxation_damping,
                relax_ratio, an.relaxation_tolerance, relax_ratio_sum, relax_ratio_sum * s.relax_reference_sum,
                s.relax_reference_sum, relax_ratio * s.relax_reference, s.relax_reference, rep.seconds);
  } else if (verbose && rep.steps > 0) {
    char recovery[160] = "";
    if (rep.retries > 0 || rep.substepped > 0)
      std::snprintf(recovery, sizeof(recovery), "; recovery: %lld retries, %lld steps split into substeps",
                    static_cast<long long>(rep.retries), static_cast<long long>(rep.substepped));
    out.line("femorax: stage %s: %s, %s, %lld steps, %.2f Newton and %.1f %s+%s iterations per step%s%s, %.3f s\n",
                an.name.c_str(), io::to_string(an.integrator),
                linear ? "Linear" : modified ? "ModifiedNewton" : "Newton",
                static_cast<long long>(rep.steps), static_cast<double>(rep.newton_iterations) / rep.commits,
                static_cast<double>(rep.krylov_iterations) / std::max<std::int64_t>(1, rep.newton_iterations),
                rep.solver.c_str(), rep.preconditioner.c_str(), rep.fell_back ? " (CG fell back to GMRES)" : "",
                recovery, rep.seconds);
  }
  return rep;
}

std::string relaxation_floor_hint(const std::vector<std::pair<double, double>>& stalls, double tolerance) {
  if (stalls.size() < 3) return "";
  double lo = std::numeric_limits<double>::infinity(), hi = 0.0;
  for (const auto& [r, w] : stalls) lo = std::min(lo, r), hi = std::max(hi, r);
  if (!(hi <= 10.0 * tolerance)) return "";
  char more[400];
  std::snprintf(more, sizeof(more),
                "; at this point of the load path it stalled %zu times, at ratios from %.3g to %.3g, as the pieces "
                "shrank from %.4g to %.4g: most likely the model's rounding limit, which smaller pieces cannot "
                "lower; a tolerance above %.3g on this step lets it pass",
                stalls.size(), lo, hi, stalls.front().second, stalls.back().second, hi);
  return more;
}

}  // namespace femorax::exec
