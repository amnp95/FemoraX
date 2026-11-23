#pragma once

// UniformDampedSection<Sec, NF>: Uniform damping of beams, force beams and trusses, as a section
// wrapper (docs/design.md, "Uniform damping on beams and braces").
//
// OpenSees (commit 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea) damps a beam-column on its basic
// forces: DispBeamColumn3d::getResistingForce and ForceBeamColumn3d::update call
// `theDamping->update(q)`, add the damping force T^T qd in getResistingForceIncInertia, and
// multiply the basic stiffness by `theDamping->getStiffnessMultiplier()`. The filter
// (physics/damping/uniform_damping.hpp) is linear in its input's history, with the same
// coefficients at every point of a member, so filtering each section's resultants gives the
// same member: a displacement beam's q is the integral of B^T s, hence qd(q) is the integral of
// B^T qd(s); in a force beam the sections' equilibrium s(x) + qd(s(x)) = b(x) (Se + qd(Se))
// holds with the undamped member's own deformations; and the stiffness is the member's times
// the same multiplier. So the wrapped section adds the damping to every element that uses
// sections, the truss included (OpenSees: none on TrussSection, a deliberate difference,
// docs/deviations.md), with no damping code in the elements.
//
// The wrapped section is called unchanged; its resultants s are filtered and the damping
// resultants qd added, and its tangent is multiplied by the filters' stiffness multiplier.
// FemoraX's stiffness correction (fit = "femorax", Params::fl.kcorr) as in UniformDamped: while
// the damping acts, kcorr (s - s_act) is subtracted from the resultants and kcorr ks from the
// tangent, s_act being the resultants when the damping started to act (gravity is untouched).
//
// NF is the most filters a definition may use (a compile-time bucket). State per section point:
// the wrapped section's Sec::NSTATE values first (so a fiber section's layout is unchanged), then
// the filter state of its NSTRAIN resultants, NSTRAIN * (NF + 2) values, then s_act (NSTRAIN).
// Not here: the -fact time series; the initial tangent is the section's own (OpenSees multiplies
// the initial stiffness by the current multiplier).

#include "physics/common/inner.hpp"
#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/damping/uniform_damping.hpp"
#include "physics/macros.hpp"

namespace femorax {

template <class Sec, int NF>
struct UniformDampedSection {
  static_assert(Section<Sec>);
  static_assert(NF >= 2 && NF <= kUniformDampingMaxFilters);
  using Base = Sec;
  static constexpr MaterialKind KIND = MaterialKind::Section3d;
  static constexpr int NSTRAIN = Sec::NSTRAIN;
  static constexpr int NDAMP = NSTRAIN * (NF + 2);
  static constexpr int NSTATE = Sec::NSTATE + NDAMP + NSTRAIN;
  FEMORAX_HD static constexpr SectionResponse code(int j) { return Sec::code(j); }
  static constexpr TangentSymmetry TANGENT = Sec::TANGENT;
  // The tangent depends on the step size (the stiffness multiplier).
  static constexpr bool CONSTANT_TANGENT = false;
  // The lane layout: the wrapped section's inner loop and work memory.
  static constexpr int NWORK = section_work_size<Sec>();
  static constexpr int MAX_FIBERS = section_lane_items<Sec>();

  struct Params {
    typename Sec::Params mat{};
    UniformDampingFilters fl;  // fl.nFilter <= NF
    double eta = 0.0;          // the loss factor, uniform_damping_eta(ratio)
    double ta = 0.0;           // activation time
    double td = 1e20;          // deactivation time
  };

  template <class T>
  FEMORAX_HD static Strided<T> damping_part(Strided<T> s) {
    return {s.base + static_cast<std::ptrdiff_t>(Sec::NSTATE) * s.stride, s.stride};
  }
  template <class T>
  FEMORAX_HD static Strided<T> activation_part(Strided<T> s) {
    return {s.base + static_cast<std::ptrdiff_t>(Sec::NSTATE + NDAMP) * s.stride, s.stride};
  }

  // The update with the step and the launch layer's lanes (work: NWORK doubles or nullptr): the
  // section's resultants plus the damping resultants, less the stiffness correction; its tangent
  // times the stiffness multiplier less kcorr. The filter runs on every lane with the same values.
  template <class Inner>
  FEMORAX_HD static void update(const StepContext& step, const Inner& ctx, const Params& p,
                                Strided<const double> committed, Strided<double> trial, const double* e, double* s,
                                double (*ks)[NSTRAIN], double* work) {
    section_update<Sec>(ctx, work, p.mat, committed, trial, e, s, ks);
    UniformDampingStep st;
    st.dynamic = step.dynamic != 0;
    st.t = step.t;
    st.dT = step.dT;
    st.ta = p.ta;
    st.td = p.td;
    double qd[NSTRAIN];
    uniform_damping_update<NSTRAIN>(p.fl, p.eta, st, damping_part(committed), damping_part(trial), s, qd);
    double km = uniform_damping_stiffness_multiplier(p.fl, p.eta, st);
    const bool acting = st.dynamic && st.dT > 0.0 && st.t > st.ta && st.t < st.td;
    const bool tracking = !st.dynamic || !(st.t > st.ta);
    const Strided<const double> actC = activation_part(committed);
    const Strided<double> actT = activation_part(trial);
    const double kc = acting ? p.fl.kcorr : 0.0;
    km -= kc;
    for (int a = 0; a < NSTRAIN; ++a) {
      const double s_act = tracking ? s[a] : actC[a];
      actT[a] = s_act;
      s[a] += qd[a] - kc * (s[a] - s_act);
      for (int c = 0; c < NSTRAIN; ++c) ks[a][c] *= km;
    }
  }
  // Without a step (the section concept's form): a static update.
  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial,
                                const double* e, double* s, double (*ks)[NSTRAIN]) {
    update(StepContext{}, SerialInner{}, p, committed, trial, e, s, ks, nullptr);
  }

  // What a recorder reads: the section's own resultants, without the damping (OpenSees'
  // element forces leave the damping force out; the wrapped section's state comes first).
  FEMORAX_HD static void recorded_resultant(const Params& p, Strided<const double> committed, const double* e,
                                            double* s) {
    section_recorded_resultant<Sec>(p.mat, committed, e, s);
  }

  FEMORAX_HD static void initial_tangent(const Params& p, double (*ks)[NSTRAIN]) { Sec::initial_tangent(p.mat, ks); }
  FEMORAX_HD static void committed_tangent(const Params& p, Strided<const double> committed, double (*ks)[NSTRAIN]) {
    Sec::committed_tangent(p.mat, committed, ks);
  }

  // The section's initial state; the filters start at rest (OpenSees: revertToStart zeros).
  FEMORAX_HD static void initial_state(const Params& p, Strided<double> state) {
    if constexpr (requires { Sec::initial_state(p.mat, state); }) Sec::initial_state(p.mat, state);
    else
      for (int k = 0; k < Sec::NSTATE; ++k) state[k] = 0.0;
    for (int k = Sec::NSTATE; k < NSTATE; ++k) state[k] = 0.0;
  }

  // The stable step: the largest stiffness multiplier less the correction (1 + 2 eta sum alpha_i
  // - kcorr, its limit for a vanishing step), times whatever the wrapped section declares.
  FEMORAX_HD static double stability_multiplier(const Params& p) {
    double km = 1.0 - p.fl.kcorr;
    for (int i = 0; i < p.fl.nFilter; ++i) km += 2.0 * p.eta * p.fl.alpha[i];
    return km * section_stability_multiplier<Sec>(p.mat);
  }

  FEMORAX_HD static SectionProperties properties(const Params& p) { return Sec::properties(p.mat); }
};

}  // namespace femorax
