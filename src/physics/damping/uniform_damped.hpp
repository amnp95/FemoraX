#pragma once

// UniformDamped<Mat, NF>: Uniform damping as a material wrapper (docs/design.md, "The step
// context and the damped-material wrapper"). The wrapped material is called unchanged; its
// stress at each point is filtered (physics/damping/uniform_damping.hpp) and the damping
// stress qd is added to it, and the tangent is multiplied by the filters' stiffness
// multiplier, as OpenSees' Brick does (`dd *= theDamping->getStiffnessMultiplier()`). Every
// element that updates its material through material_update (physics/contracts.hpp) then
// carries the damping force B^T qd dvol in its own force, in every kernel variant.
//
// NF is the most filters a definition may use (a compile-time bucket, like the yield
// surfaces of the multi-yield materials); the definition's own count, Params::fl.nFilter,
// may be smaller.
//
// FemoraX's stiffness correction (fit = "femorax", Params::fl.kcorr; docs/design.md): while the
// damping acts, kcorr (sig - sig_act) is subtracted from the stress and kcorr D from the
// tangent, sig_act being the material's stress when the damping started to act, so the damped
// response has the specified stiffness at the band's geometric mean and the stresses already
// there (gravity) are untouched. sig_act follows the material stress in static steps and
// before the activation time, and stays fixed from then on.
//
// Per-group ratios (docs/design.md, "Per-group ratios": Femora's `-volume` / `-shear`; for 3D
// materials): with Params::split the deviatoric stress is filtered with fl and eta (the shear
// group) and the mean stress with flv and etav (the volume group), each with its own stiffness
// multiplier and correction, and the tangent is (a_s P_dev + a_v P_vol) D (a the group's
// multiplier less its correction), the exact derivative; its symmetric part is returned, the same
// for an isotropic D (elastic soil), so the declared tangent symmetry holds. Without split (every
// region without a group keyword) the update is the one ratio's, bit for bit as before.
//
// State per point: the wrapped material's Mat::NSTATE values, then the filter state of its
// NSTRAIN stresses, NSTRAIN * (NF + 2) values (uniform_damping_update's layout), then sig_act
// (NSTRAIN values), then the filter state of the mean stress (NF + 2 values; used with split).
//
// The wrapped material's own parameters stay in Params::mat, so the material stage
// (updateMaterialStage) reaches a wrapped multi-yield material there (exec::InternalForce).
//
// Not yet here (docs/design.md, step 2b-2): the -fact time series and the compacted
// (predictor / corrector) path; a wrapped multi-yield material runs the fused update.

#include "physics/contracts.hpp"
#include "physics/damping/uniform_damping.hpp"
#include "physics/macros.hpp"

namespace femorax {

template <class Mat, int NF>
struct UniformDamped {
  static_assert(Material<Mat>);
  static_assert(NF >= 2 && NF <= kUniformDampingMaxFilters);
  using Base = Mat;
  static constexpr MaterialKind KIND = Mat::KIND;
  static constexpr int NSTRAIN = Mat::NSTRAIN;
  static constexpr int NDAMP = NSTRAIN * (NF + 2);
  static constexpr int NDAMPV = NF + 2;  // the mean stress's filters (split)
  static constexpr int NSTATE = Mat::NSTATE + NDAMP + NSTRAIN + NDAMPV;
  static constexpr TangentSymmetry TANGENT = Mat::TANGENT;
  // The tangent depends on the step size (the stiffness multiplier).
  static constexpr bool CONSTANT_TANGENT = false;
  // The stable step's tangent is the material's times a constant (stability_tangent below), so
  // it changes during a stage only if the material's does (contracts.hpp).
  static constexpr bool STABILITY_CONSTANT = !stability_may_change<Mat>();

  struct Params {
    typename Mat::Params mat;
    UniformDampingFilters fl;  // fl.nFilter <= NF
    double eta = 0.0;          // the loss factor, uniform_damping_eta(ratio)
    double ta = 0.0;           // activation time
    double td = 1e20;          // deactivation time
    // Per-group ratios: the shear group in fl / eta, the volume group in flv / etav (flv.nFilter <= NF).
    bool split = false;
    UniformDampingFilters flv;
    double etav = 0.0;
  };
  // The wrapped material's viscous term (contracts.hpp, kViscous).
  static constexpr bool VISCOUS = kViscous<Mat>;
  FEMORAX_HD static double viscous_beta(const Params& p) {
    if constexpr (kViscous<Mat>) return Mat::viscous_beta(p.mat);
    else return 0.0;
  }
  // The wrapped material's stage (updateMaterialStage), when it has stages.
  static void set_stage(Params& p, int stage)
    requires has_material_stage<Mat>
  {
    apply_material_stage<Mat>(p.mat, stage);
  }

  // The wrapped material's part of a point's state, and the filters' part.
  template <class T>
  FEMORAX_HD static Strided<T> material_part(Strided<T> s) {
    return s;
  }
  template <class T>
  FEMORAX_HD static Strided<T> damping_part(Strided<T> s) {
    return {s.base + static_cast<std::ptrdiff_t>(Mat::NSTATE) * s.stride, s.stride};
  }
  template <class T>
  FEMORAX_HD static Strided<T> activation_part(Strided<T> s) {
    return {s.base + static_cast<std::ptrdiff_t>(Mat::NSTATE + NDAMP) * s.stride, s.stride};
  }
  template <class T>
  FEMORAX_HD static Strided<T> volume_part(Strided<T> s) {
    return {s.base + static_cast<std::ptrdiff_t>(Mat::NSTATE + NDAMP + NSTRAIN) * s.stride, s.stride};
  }

  FEMORAX_HD static UniformDampingStep step_of(const StepContext& step, const Params& p) {
    UniformDampingStep s;
    s.dynamic = step.dynamic != 0;
    s.t = step.t;
    s.dT = step.dT;
    s.ta = p.ta;
    s.td = p.td;
    return s;
  }

  // The update with the step: the material's stress plus the damping stress, less the
  // stiffness correction; the material's tangent times the stiffness multiplier less kcorr.
  FEMORAX_HD static void update(const StepContext& step, const Params& p, Strided<const double> committed,
                                Strided<double> trial, const double* eps, double* sig, double (*D)[NSTRAIN]) {
    Mat::update(p.mat, material_part(committed), material_part(trial), eps, sig, D);
    const UniformDampingStep s = step_of(step, p);
    if constexpr (NSTRAIN == 6) {
      if (p.split) return update_split(p, s, committed, trial, sig, D);
    }
    double qd[NSTRAIN];
    uniform_damping_update<NSTRAIN>(p.fl, p.eta, s, damping_part(committed), damping_part(trial), sig, qd);
    double km = uniform_damping_stiffness_multiplier(p.fl, p.eta, s);
    // When the multiplier acts (a dynamic step inside (ta, td)), so does the correction.
    const bool acting = s.dynamic && s.dT > 0.0 && s.t > s.ta && s.t < s.td;
    const bool tracking = !s.dynamic || !(s.t > s.ta);
    const Strided<const double> actC = activation_part(committed);
    const Strided<double> actT = activation_part(trial);
    const double kc = acting ? p.fl.kcorr : 0.0;
    km -= kc;
    for (int a = 0; a < NSTRAIN; ++a) {
      const double sig_act = tracking ? sig[a] : actC[a];
      actT[a] = sig_act;
      sig[a] += qd[a] - kc * (sig[a] - sig_act);
      for (int c = 0; c < NSTRAIN; ++c) D[a][c] *= km;
    }
  }
  // The per-group update (3D: OpenSees' order 11 22 33 12 23 31): the deviatoric stress through
  // the shear group's filters, the mean stress through the volume group's.
  FEMORAX_HD static void update_split(const Params& p, const UniformDampingStep& s, Strided<const double> committed,
                                      Strided<double> trial, double* sig, double (*D)[NSTRAIN]) {
    const double pm = (sig[0] + sig[1] + sig[2]) / 3.0;
    double dev[6];
    for (int a = 0; a < 6; ++a) dev[a] = a < 3 ? sig[a] - pm : sig[a];
    double qdd[6], qdv[1];
    uniform_damping_update<6>(p.fl, p.eta, s, damping_part(committed), damping_part(trial), dev, qdd);
    uniform_damping_update<1>(p.flv, p.etav, s, volume_part(committed), volume_part(trial), &pm, qdv);
    const bool acting = s.dynamic && s.dT > 0.0 && s.t > s.ta && s.t < s.td;
    const bool tracking = !s.dynamic || !(s.t > s.ta);
    const double kcs = acting ? p.fl.kcorr : 0.0, kcv = acting ? p.flv.kcorr : 0.0;
    const double as = uniform_damping_stiffness_multiplier(p.fl, p.eta, s) - kcs;
    const double av = uniform_damping_stiffness_multiplier(p.flv, p.etav, s) - kcv;
    const Strided<const double> actC = activation_part(committed);
    const Strided<double> actT = activation_part(trial);
    double sig_act[6];
    for (int a = 0; a < 6; ++a) {
      sig_act[a] = tracking ? sig[a] : actC[a];
      actT[a] = sig_act[a];
    }
    const double pm_act = (sig_act[0] + sig_act[1] + sig_act[2]) / 3.0;
    for (int a = 0; a < 6; ++a) {
      const double dev_act = a < 3 ? sig_act[a] - pm_act : sig_act[a];
      sig[a] += qdd[a] - kcs * (dev[a] - dev_act);
      if (a < 3) sig[a] += qdv[0] - kcv * (pm - pm_act);
    }
    // (a_s P_dev + a_v P_vol) D, then its symmetric part
    double Dn[6][6];
    for (int c = 0; c < 6; ++c) {
      const double vol = (D[0][c] + D[1][c] + D[2][c]) / 3.0;
      for (int a = 0; a < 6; ++a) Dn[a][c] = a < 3 ? as * (D[a][c] - vol) + av * vol : as * D[a][c];
    }
    for (int a = 0; a < 6; ++a)
      for (int c = 0; c < 6; ++c) D[a][c] = 0.5 * (Dn[a][c] + Dn[c][a]);
  }

  // Without a step (the material concept's form): a static update.
  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial,
                                const double* eps, double* sig, double (*D)[NSTRAIN]) {
    update(StepContext{}, p, committed, trial, eps, sig, D);
  }

  // The material's initial state; the filters start at rest (OpenSees: revertToStart zeros).
  FEMORAX_HD static void initial_state(const Params& p, Strided<double> s) {
    if constexpr (requires { Mat::initial_state(p.mat, s); }) Mat::initial_state(p.mat, material_part(s));
    const Strided<double> d = damping_part(s);
    for (int k = 0; k < NDAMP; ++k) d[k] = 0.0;
    const Strided<double> act = activation_part(s);
    for (int k = 0; k < NSTRAIN; ++k) act[k] = 0.0;
    const Strided<double> vol = volume_part(s);
    for (int k = 0; k < NDAMPV; ++k) vol[k] = 0.0;
  }

  FEMORAX_HD static void initial_tangent(const Params& p, double (*D)[NSTRAIN]) { Mat::initial_tangent(p.mat, D); }
  FEMORAX_HD static void committed_tangent(const Params& p, Strided<const double> committed, double (*D)[NSTRAIN]) {
    Mat::committed_tangent(p.mat, material_part(committed), D);
  }
  FEMORAX_HD static double density(const Params& p) { return Mat::density(p.mat); }

  // The stable step's tangent: the material's, times the largest stiffness multiplier less the
  // correction (1 + 2 eta sum alpha_i - kcorr, its limit for a vanishing step), a bound that
  // needs no step size.
  FEMORAX_HD static double stability_multiplier(const Params& p) {
    double km = 1.0 - p.fl.kcorr;
    for (int i = 0; i < p.fl.nFilter; ++i) km += 2.0 * p.eta * p.fl.alpha[i];
    if (p.split) {  // the larger of the two groups' (a bound for any tangent)
      double kv = 1.0 - p.flv.kcorr;
      for (int i = 0; i < p.flv.nFilter; ++i) kv += 2.0 * p.etav * p.flv.alpha[i];
      if (kv > km) km = kv;
    }
    return km;
  }
  FEMORAX_HD static void stability_tangent(const Params& p, Strided<const double> committed, double (*D)[NSTRAIN]) {
    femorax::stability_tangent<Mat>(p.mat, material_part(committed), D);
    const double km = stability_multiplier(p);
    for (int a = 0; a < NSTRAIN; ++a)
      for (int c = 0; c < NSTRAIN; ++c) D[a][c] *= km;
  }
  // The material's reference and factor (contracts.hpp, ScaledStability), the constant
  // multiplier on the reference.
  FEMORAX_HD static void stability_reference(const Params& p, double (*D)[NSTRAIN])
    requires ScaledStability<Mat>
  {
    Mat::stability_reference(p.mat, D);
    const double km = stability_multiplier(p);
    for (int a = 0; a < NSTRAIN; ++a)
      for (int c = 0; c < NSTRAIN; ++c) D[a][c] *= km;
  }
  FEMORAX_HD static double stability_scale(const Params& p, Strided<const double> committed)
    requires ScaledStability<Mat>
  {
    return Mat::stability_scale(p.mat, material_part(committed));
  }
  // The wrapped material's strength_ratio (contracts.hpp, kStrengthRatio).
  FEMORAX_HD static double strength_ratio(const Params& p, Strided<const double> committed)
    requires kStrengthRatio<Mat>
  {
    return Mat::strength_ratio(p.mat, material_part(committed));
  }

  // What a recorder reads (getStress): the material's own stress, without the damping stress,
  // as OpenSees' recorders report it.
  FEMORAX_HD static void recorded_stress(const Params& p, Strided<const double> committed, Strided<double> scratch,
                                         const double* eps, double* out) {
    if constexpr (requires { Mat::recorded_stress(p.mat, committed, scratch, eps, out); }) {
      Mat::recorded_stress(p.mat, material_part(committed), scratch, eps, out);
    } else {
      static_assert(Mat::NSTATE == 0, "a material with history state needs recorded_stress");
      double D[NSTRAIN][NSTRAIN];
      Mat::update(p.mat, material_part(committed), {}, eps, out, D);
    }
  }
  // getStrain: the material's.
  FEMORAX_HD static void recorded_strain(const Params& p, Strided<const double> committed, const double* eps,
                                         double* out) {
    if constexpr (requires { Mat::recorded_strain(p.mat, committed, eps, out); }) {
      Mat::recorded_strain(p.mat, material_part(committed), eps, out);
    } else {
      for (int c = 0; c < NSTRAIN; ++c) out[c] = eps[c];
    }
  }
};

}  // namespace femorax
