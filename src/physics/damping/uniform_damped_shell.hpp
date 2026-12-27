#pragma once

// Uniform damping of shells (docs/design.md, "Shells", step 7): UniformDampedShellSection<Sec, NF>, a shell section that asks
// for it, and the filters its element keeps.
//
// OpenSees (commit 7c26b36b711664930be16e585a7daa82d6a5a918, ASDShellQ4 and ASDShellT3) filters the eight resultants at every
// integration point and adds the damping resultants qd (physics/damping/uniform_damping.hpp). The filters are linear in their
// input's history, with the same coefficients at every point, and the element's nodal forces are sums of its resultants with
// constant weights: filtering the nodal forces gives the same element. The internal modes stay in balance too: where
// Bq^T s = 0 at all times, Bq^T qd is zero. Of the 6 NNODE nodal forces the last node's follow from the others by equilibrium,
// so an element keeps 6 (NNODE - 1) quantities (18 and 12) where the points have 32 and 24.
// FemoraX's own (docs/deviations.md, "Shells"): the drilling stiffness's forces are damped as every other (OpenSees leaves them
// out), and the stiffness correction of FemoraX's fit.
//
// The filters in the form used here: with r_i the state of filter i, r_i' = omegac_i (q - r_i), the damping quantity is
// qd = sum_i 2 eta alpha_i (q - r_i), and the trapezoidal rule for r_i gives OpenSees' recursion for qd, which therefore need
// not be kept. The stiffness correction -kcorr (q - q_act), q_act being q when the damping started to act, is one more filter,
// of frequency 0 and weight -kcorr. State of N quantities: (NF + 2) N doubles: q, q_act, then r_1 to r_NF.

#include "physics/common/inner.hpp"
#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/damping/uniform_damping.hpp"
#include "physics/macros.hpp"

namespace femorax {

// The filters' whole contribution: adds to nothing, gives qd (without q itself) for the quantities q of the step, from the
// committed state c(k) into the trial one t(k), k < (nFilter + 2) N.
template <int N, class Committed, class Trial>
FEMORAX_HD void damp_quantities(const UniformDampingFilters& fl, double eta, double ta, double td,
                                 const StepContext& step, const Committed& c, const Trial& t, const double q[N], double qd[N]) {
  const bool acting = step.dynamic != 0 && step.t > ta && step.t < td;
  const bool tracking = step.dynamic == 0 || !(step.t > ta);
  const bool still = step.dynamic != 0 && !(step.dT > 0.0);  // no step was taken: the committed state, as OpenSees
  double before[N], now[N], r[N];
  unrolled_for<N>([&](int j) { before[j] = c(j); });
  unrolled_for<N>([&](int j) {
    now[j] = still ? before[j] : q[j];
    t(j) = now[j];
    qd[j] = 0.0;
  });
  for (int i = 0; i <= fl.nFilter; ++i) {
    const double a = i > 0 ? step.dT * fl.omegac[i - 1] : 0.0, weight = i > 0 ? 2.0 * eta * fl.alpha[i - 1] : -fl.kcorr;
    const double inverse = 1.0 / (2.0 + a), c0 = a * inverse, cL = (2.0 - a) * inverse;
    const int k = (1 + i) * N;
    // All reads before their first use: a GPU's thread then waits for its memory once a filter, not once a value.
    unrolled_for<N>([&](int j) { r[j] = c(k + j); });
    unrolled_for<N>([&](int j) {
      if (tracking && !still) r[j] = now[j];
      if (acting && !still) r[j] = c0 * (before[j] + now[j]) + cL * r[j];
      t(k + j) = r[j];
      if (acting) qd[j] += weight * (now[j] - r[j]);
    });
  }
}

template <class Sec, int NF>
struct UniformDampedShellSection {
  static_assert(ShellSection<Sec>);
  static_assert(NF >= 2 && NF <= kUniformDampingMaxFilters);
  using Base = Sec;
  static constexpr MaterialKind KIND = MaterialKind::ShellSection;
  static constexpr int NSTRAIN = Sec::NSTRAIN;
  static constexpr int NSTATE = Sec::NSTATE;  // the filters are the element's
  static constexpr int NFILTER = NF;
  static constexpr TangentSymmetry TANGENT = Sec::TANGENT;
  static constexpr bool CONSTANT_TANGENT = false;  // it depends on the step size
  static constexpr bool STABILITY_CONSTANT = !stability_may_change<Sec>();
  static constexpr bool UNCOUPLED = Sec::UNCOUPLED;
  static constexpr int NWORK = section_work_size<Sec>(), MAX_FIBERS = section_lane_items<Sec>();

  struct Params {
    typename Sec::Params mat{};
    UniformDampingFilters fl;  // fl.nFilter <= NF
    double eta = 0.0;          // the loss factor, uniform_damping_eta(ratio)
    double ta = 0.0;           // activation time
    double td = 1e20;          // deactivation time
  };

  // The section itself, without the damping.
  template <SectionStiffness Want, class Inner>
  FEMORAX_HD static void update_for(const Inner& ctx, const Params& p, Strided<const double> committed, Strided<double> trial,
                                    const double* e, double* s, double (*ks)[NSTRAIN], double* work, bool again) {
    section_update_for<Sec, Want>(ctx, work, p.mat, committed, trial, e, s, ks, again);
  }
  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial, const double* e,
                                double* s, double (*ks)[NSTRAIN]) {
    Sec::update(p.mat, committed, trial, e, s, ks);
  }
  FEMORAX_HD static bool untouched(const Params& p, Strided<const double> committed, Strided<double> trial, const double* e,
                                   double* s)
    requires requires { Sec::untouched(p.mat, committed, trial, e, s); }
  {
    return Sec::untouched(p.mat, committed, trial, e, s);
  }
  static bool lanes_pay(const Params& p) {
    if constexpr (requires { Sec::lanes_pay(p.mat); }) return Sec::lanes_pay(p.mat);
    else return true;
  }
  FEMORAX_HD static void initial_tangent(const Params& p, double (*ks)[NSTRAIN]) { Sec::initial_tangent(p.mat, ks); }
  FEMORAX_HD static void committed_tangent(const Params& p, Strided<const double> committed, double (*ks)[NSTRAIN]) {
    Sec::committed_tangent(p.mat, committed, ks);
  }
  FEMORAX_HD static void recorded_resultant(const Params& p, Strided<const double> committed, const double* e, double* s) {
    Sec::recorded_resultant(p.mat, committed, e, s);
  }
  FEMORAX_HD static void initial_state(const Params& p, Strided<double> state) {
    if constexpr (requires { Sec::initial_state(p.mat, state); }) Sec::initial_state(p.mat, state);
    else (void)p, (void)state;
  }
  FEMORAX_HD static double mass_per_area(const Params& p) { return Sec::mass_per_area(p.mat); }
  FEMORAX_HD static double rotary_inertia(const Params& p) { return Sec::rotary_inertia(p.mat); }

  // The derivative of q + qd with respect to q: what the damping multiplies the element's stiffness by.
  FEMORAX_HD static double tangent_multiplier(const Params& p, const StepContext& step) {
    if (step.dynamic == 0 || !(step.dT > 0.0) || !(step.t > p.ta) || !(step.t < p.td)) return 1.0;
    double km = 1.0 - p.fl.kcorr;
    for (int i = 0; i < p.fl.nFilter; ++i) km += 4.0 * p.eta * p.fl.alpha[i] / (2.0 + p.fl.omegac[i] * step.dT);
    return km;
  }
  // Its limit for a vanishing step, the largest: for the stable step.
  FEMORAX_HD static double stability_multiplier(const Params& p) {
    double km = 1.0 - p.fl.kcorr;
    for (int i = 0; i < p.fl.nFilter; ++i) km += 2.0 * p.eta * p.fl.alpha[i];
    return km;
  }
};

// The filters a shell section asks its element to keep (0: none), and what the damping multiplies the stiffness by.
template <class Sec>
inline constexpr int kShellFilters = [] {
  if constexpr (requires { Sec::NFILTER; }) return Sec::NFILTER;
  else return 0;
}();
template <class Sec>
FEMORAX_HD double shell_tangent_multiplier(const typename Sec::Params& p, const StepContext& step) {
  if constexpr (kShellFilters<Sec> > 0) {
    return Sec::tangent_multiplier(p, step);
  } else {
    (void)p, (void)step;
    return 1.0;
  }
}

}  // namespace femorax
