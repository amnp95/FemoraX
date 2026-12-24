#pragma once

// J2CyclicBoundingSurface, three-dimensional form: Borja and Amies' total-stress bounding
// surface model for clays (Borja, R.I. and Amies, A.P. (1994), "Multiaxial cyclic plasticity
// model for clays", J. Geotech. Eng. 120(6):1051-1070), with Kelvin-Voigt viscous damping
// (Borja, Chao, Montans and Lin (1999), "Nonlinear ground response at Lotung LSST site",
// J. Geotech. Geoenviron. Eng. 125(3):187-197, eqs. 16-23). The stress update is the one
// written out by Restrepo and Taborda (2018), Int. J. Numer. Anal. Methods Geomech.
// 42:2095-2108, eqs. 3-8:
//   psi + 3 G psi ((1 - beta) / H'_n + beta / H'_{n+1}) = 2 G               (3)
//   || s_n + psi de + kappa_{n+1} (s_n + psi de - s_0) || = R               (7)
//   sigma_{n+1} = sigma_n + K tr(deps) 1 + psi de                            (8)
// with H' = h kappa^m, R = sqrt(8/3) su (su: the undrained strength in triaxial compression,
// q_max = 2 su; in simple shear the strength is R / sqrt(2) = 1.155 su), s_0 the deviatoric
// stress at the last load reversal (n : de < 0 at the image point), and the viscous stress
// D deps / dT with D = chi C^e (chi = 2 xi / omega).
//
// Port of OpenSees SRC/material/nD/UWmaterials/J2CyclicBoundingSurface.cpp and
// J2CyclicBoundingSurface3D.cpp, OpenSees commit 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea.
// Function and variable names follow the original (plastic_integrator, elastic_integrator,
// viscoElastic_integrator, calcTangent, H, getDevPart, inner_product, vector_norm,
// convert_to_stressLike, m_psi_np1, m_kappa_np1, ...) and every operation keeps its order, so
// the two read side by side and agree bit for bit on host compilers that do not contract
// multiply-adds.
//
// Two forms (the template argument OPENSEES):
// - J2CyclicBoundingSurfaceOpenSees (true): OpenSees' behaviour, bugs included, for the
//   bit-for-bit comparison with OpenSees (tests only; not registered).
// - J2CyclicBoundingSurface (false): the material FemoraX runs. The same formulation with
//   OpenSees' bugs fixed (docs/deviations.md, "J2CyclicBoundingSurface"); each fix is marked
//   "FIX" at its place:
//   1. The elastic moduli m_Ce (elastic stage, initial tangent, the viscous matrix
//      D = chi Ce) have G instead of 2G in the normal deviatoric terms (K + 2G/3 on the
//      diagonal, K - G/3 off it): an engineering-shear Voigt matrix needs 2G there and G on
//      the shear diagonal. Fixed: K 1x1 + 2G P_normal + G I_shear.
//   2. The plastic tangent (calcTangent) computes I4dev = eye - 1 / 3 * I2xI2 with integer
//      division (1 / 3 = 0), so I4dev = eye, and scales it by 0.5 psi in the normal rows too:
//      K 1x1 + 0.5 psi I. The stress update's own operator is K 1x1 + psi (I - 1x1 / 3) in
//      the normal block and psi / 2 on the shear diagonal (the symmetric part of the
//      consistent tangent, which OpenSees' comment says it intends). Fixed to that.
//   3. A step whose deviatoric strain increment is below 1e-10 returns before the viscous
//      stress and the total stress (m_stress_t_n1, what getStress returns) are updated, so
//      getStress returns the previous trial's stress (under isotropic compression from rest:
//      0 at every step), and a discarded trial's viscous stress may be committed. Fixed: the
//      total and viscous stress are computed on every path.
//   4. The local Newton iteration (on psi and kappa, from psi = 2G, kappa = 1e10 after a
//      reversal or from the last values) fails in ordinary paths: monotonic simple shear and
//      triaxial compression toward the strength with m < 1 (the first iterate takes kappa below
//      0, -5.6e-7 at step 39 of the Lotung set's monotonic shear, where pow(kappa, m + 1) in the
//      Jacobian is NaN), the first elastoplastic step after an elastic stage. After 50
//      iterations OpenSees leaves the stress at zero (setTrialStrain still succeeds) and commits
//      the last iterate's kappa and psi (often NaN). It also accepts a root with kappa < 0, where
//      H is clamped to 1e-10 and psi is 0: the deviatoric stress freezes. Fixed: where OpenSees'
//      iteration fails or ends at kappa < 0, the same equations are solved for kappa > 0 by
//      bisection (bracketed_solve); a step that starts on the bounding surface (within the
//      Newton's tolerance) keeps its stress there (kappa -> 0). A step that starts outside the
//      bounding surface (after an elastic or visco-elastic stage loaded beyond the strength),
//      where the equations have no root, starts from the stress scaled back onto the surface
//      with the mean stress kept (onto_bounding_surface; decided with the user, 2026-12-23: the
//      run warns at the switch, strength_ratio); before, such a step failed with a NaN stress.
//      Should the equations still have no root, the stress is NaN and the step fails (as the
//      PressureDependMultiYield port does with OpenSees' exit() paths).
//   5. The local Newton's convergence test is relative to its first residual, which after a
//      load reversal (and on the first plastic step) is about 1e10 times the elastic trial
//      increment over R, because the iteration starts at kappa = 1e10: the step is accepted
//      with its image point well off the bounding surface (2 to 30 % of R along ordinary
//      paths; the stress itself many times the strength after large steps). Fixed: the
//      relative part of the tolerance is capped (plastic_tolerance_base), which leaves the
//      test unchanged wherever the first residual is below 1.
//   Both forms share: m_ElastFlag, a static member in OpenSees (one stage for every
//   J2CyclicBoundingSurface material of the program; updateMaterialStage on one material
//   switches all of them), is each material's own loadStage here; m_psi_np1, never
//   initialized by OpenSees' constructor and committed by a step in the elastic stage
//   (undefined behaviour), starts at the committed psi = 2G; every update restarts from the
//   committed state (as OpenSees' setTrialStrain does), so revertToLastCommit, empty in
//   OpenSees, costs nothing.
//
// Not changed (OpenSees' behaviour kept, questions in the port's report):
// - h0 (OpenSees' "k_in", the documentation's "initial hardening parameter") is read and
//   never used: H' = h kappa^m. In Borja et al. (1999) eq. 21, H' = h kappa^m + H0 with the
//   bounding surface hardening kinematically when H0 > 0 (Chao and Borja 1998), which OpenSees
//   does not implement (its bounding surface is fixed); OpenSees runs H0 = 0.
// - The viscous stress uses the step's dT (OpenSees' ops_Dt, the domain's time increment),
//   also in static stages (LoadControl's increment), and keeps the committed viscous stress
//   when dT = 0.
// - The tangent is the symmetric operator psi (not the algorithmic tangent, which adds
//   de x dpsi/deps).
//
// Strain order: OpenSees', 11 22 33 12 23 31 with engineering shear strains; stresses in the
// same order. Compression is negative. Stage (loadStage): 0 elastic, 1 elastoplastic
// (OpenSees' initial value), 2 visco-elastic.
//
// State per point (one buffer, STATE layout below): the inviscid stress, s_0's stress, kappa,
// psi, the strain, the viscous stress (26 doubles); the OpenSees form adds the last total
// stress (32). update writes every trial value, so commit is a swap of the buffers.

#include <cmath>

#include "physics/common/divisor.hpp"
#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

// The constructor's arguments, in OpenSees' order (nDMaterial J2CyclicBoundingSurface tag G K
// su rho h m k_in chi beta; rho is the mass density).
struct J2CyclicBoundingSurfaceInput {
  double G, K, su, rho, h, m, h0, chi, beta;
};

template <bool OPENSEES>
struct J2CyclicBoundingSurfaceT {
  static constexpr MaterialKind KIND = MaterialKind::NDMaterial3D;
  static constexpr int NSTRAIN = 6;
  // Symmetric (calcTangent: "only the symetric part"); positive semi-definite: psi >= 0 and
  // psi -> 0 on the bounding surface.
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::SymmetricPositiveSemidefinite;
  static constexpr bool CONSTANT_TANGENT = false;
  // The stable step's tangent is the elastic Ce, whatever the state (stability_tangent).
  static constexpr bool STABILITY_CONSTANT = true;

  struct STATE {
    static constexpr int STRESS = 0;       // m_stress_n / m_stress_np1 (inviscid)
    static constexpr int SIGMA0 = 6;       // m_sigma0_n / m_sigma0_np1 (stress at the last reversal)
    static constexpr int KAPPA = 12;       // m_kappa_n / m_kappa_np1
    static constexpr int PSI = 13;         // m_psi_n / m_psi_np1
    static constexpr int STRAIN = 14;      // m_strain_n / m_strain_np1
    static constexpr int STRESS_VIS = 20;  // m_stress_vis_n / m_stress_vis_n1
    static constexpr int STRESS_T = 26;    // m_stress_t_n1 (OpenSees form only: the stale getStress)
  };
  static constexpr int NSTATE = OPENSEES ? 32 : 26;

  struct Params {
    int loadStage;  // OpenSees' m_ElastFlag, per material: 0 elastic, 1 elastoplastic, 2 visco-elastic
    double m_shear, m_bulk, m_su, m_density, m_h_par, m_m_par, m_h0_par, m_chi, m_beta;
    double m_R;          // sqrt(8/3) su
    double m_kappa_inf;  // 1e10
  };

  using Input = J2CyclicBoundingSurfaceInput;

  // What an update's elastoplastic integrator did (tests and diagnostics; not state).
  struct Trace {
    int branch = -1;      // -1 not the elastoplastic stage; 0 a deviatoric increment below `small`;
                          // 1 after a load reversal (or from the start); 2 loading continues
    int iterations = 0;   // OpenSees' local Newton iterations (50: not converged)
    double res0 = 0.0;    // the norm of its first residual
    double res = 0.0;     // the norm of its last residual
    int lapack = 0;       // 2 x 2 solves by LAPACK's dgesv
    int elimination = 0;  // 2 x 2 solves by OpenSees' elimination (the determinant below 1e-10)
    int bisection = -1;   // FIX 4: the bisection steps (-1: not used; -2: no root, the stress NaN)
  };

  // FIX 4: a step that starts with || s_n || / R - 1 up to this is taken as on the bounding
  // surface (the local Newton accepts image points up to about 2e-10 R off it).
  static constexpr double ON_SURFACE = 1.0e-9;

  enum Setup : int {
    Ok = 0,
    BadInput = 1,  // Poisson's ratio above 0.5 (OpenSees exits), or a value outside the model
  };

  // The constructor. OpenSees' only check is Poisson's ratio not above 0.5 (it exits); it
  // accepts the rest and computes nonsense with it. Here also refused: a value that is not
  // finite, G, K, su or h not positive, m, chi or rho negative, beta outside [0, 1] (the
  // integration's weight). OpenSees starts in the elastoplastic stage (m_ElastFlag = 1).
  FEMORAX_HD static int setup(const Input& in, Params& p) {
    const double vals[9] = {in.G, in.K, in.su, in.rho, in.h, in.m, in.h0, in.chi, in.beta};
    for (double v : vals)
      if (!std::isfinite(v)) return BadInput;
    const double m_poiss = (3. * in.K - 2. * in.G) / 2. / (3. * in.K + in.G);
    if (m_poiss > 0.5) return BadInput;
    if (!(in.G > 0.0 && in.K > 0.0 && in.su > 0.0 && in.h > 0.0 && in.m >= 0.0 && in.chi >= 0.0 && in.rho >= 0.0 &&
          in.beta >= 0.0 && in.beta <= 1.0))
      return BadInput;
    p.loadStage = 1;
    p.m_su = in.su;
    p.m_bulk = in.K;
    p.m_shear = in.G;
    p.m_R = std::sqrt(8. / 3.) * in.su;
    p.m_density = in.rho;
    p.m_kappa_inf = 1.0e10;
    p.m_h_par = in.h;
    p.m_m_par = in.m;
    p.m_h0_par = in.h0;  // not used (see the header)
    p.m_beta = in.beta;
    p.m_chi = in.chi;
    return Ok;
  }

  // The constructor's state: kappa = kappa_inf, psi = 2G, everything else zero. (OpenSees
  // leaves m_psi_np1 uninitialized; here the trial psi is the committed one wherever OpenSees
  // would keep m_psi_np1 unchanged, which with this start is what a zero-cost revert gives.)
  FEMORAX_HD static void initial_state(const Params& p, Strided<double> s) {
    for (int k = 0; k < NSTATE; ++k) s[k] = 0.0;
    s[STATE::KAPPA] = p.m_kappa_inf;
    s[STATE::PSI] = 2. * p.m_shear;
  }

  FEMORAX_HD static double density(const Params& p) { return p.m_density; }

  // || s || / R of the committed inviscid stress: above 1 + ON_SURFACE it lies outside the bounding
  // surface, as after an elastic stage loaded beyond the strength (contracts.hpp, kStrengthRatio: the
  // run reports such points when the material switches to its own law).
  FEMORAX_HD static double strength_ratio(const Params& p, Strided<const double> C) {
    double s[6], dev[6];
    for (int i = 0; i < 6; i++) s[i] = C[STATE::STRESS + i];
    getDevPart(s, dev);
    return vector_norm(dev, 6, 1) / p.m_R;
  }

  // FIX 4 (FemoraX form): a stress outside the bounding surface (|| s || / R - 1 above ON_SURFACE)
  // is scaled back onto it, the mean stress kept; a stress on or inside it is left alone.
  FEMORAX_HD static void onto_bounding_surface(const Params& p, double* stress) {
    double dev[6];
    getDevPart(stress, dev);
    const double r = vector_norm(dev, 6, 1) / p.m_R;
    if (!(r - 1.0 > ON_SURFACE)) return;
    const double mean = 1. / 3. * trace(stress);
    for (int i = 0; i < 6; i++) stress[i] = dev[i] / r + (i < 3 ? mean : 0.0);
  }

  // The viscous coefficient chi: the material's stress has a term chi Ce deps / dT, which acts
  // like Rayleigh damping betaKinit = chi on the material's elastic stiffness. The stable
  // explicit step must allow for it (docs/design.md, "Stable time step"); the element's
  // Rayleigh factors do not include it.
  static constexpr bool VISCOUS = true;  // contracts.hpp, kViscous
  FEMORAX_HD static double viscous_beta(const Params& p) { return p.m_chi; }

  // getInitialTangent: m_Ce.
  FEMORAX_HD static void initial_tangent(const Params& p, double (*D)[NSTRAIN]) { calcInitialTangent(p, D); }

  // getTangent after commitState with no time step (the committed psi; no viscous term).
  FEMORAX_HD static void committed_tangent(const Params& p, Strided<const double> committed, double (*D)[NSTRAIN]) {
    calcTangent(p, committed[STATE::PSI], 0.0, D);
  }

  // The stable step's tangent (contracts.hpp, stability_tangent): the elastic moduli, the
  // stiffest response the next step can show in every stage (psi <= 2G: a reversal restarts
  // from psi = 2G). The correct moduli in both forms (OpenSees' m_Ce is softer). Not an
  // OpenSees function.
  FEMORAX_HD static void stability_tangent(const Params& p, Strided<const double> committed, double (*D)[NSTRAIN]) {
    (void)committed;
    elastic_moduli(p, D);
  }

  // What a recorder reads after a commit: getStress, m_stress_t_n1 of the committed step (the
  // inviscid stress, plus the viscous stress outside the elastic stage, whose integrator
  // leaves the viscous stress as it was and returns the inviscid stress). The material stage
  // changes only between analysis steps, so p.loadStage is the committed step's.
  FEMORAX_HD static void recorded_stress(const Params& p, Strided<const double> committed, Strided<double> scratch,
                                         const double eps[NSTRAIN], double sig[NSTRAIN]) {
    (void)scratch, (void)eps;
    for (int i = 0; i < 6; ++i) {
      if constexpr (OPENSEES) sig[i] = committed[STATE::STRESS_T + i];
      else if (p.loadStage == 0) sig[i] = committed[STATE::STRESS + i];
      else sig[i] = committed[STATE::STRESS + i] + committed[STATE::STRESS_VIS + i];
    }
  }

  // setTrialStrain(eps) + getStress() + getTangent() with ops_Dt = 0 (no time step: the
  // viscous stress stays the committed one).
  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial,
                                const double eps[NSTRAIN], double sig[NSTRAIN], double (*D)[NSTRAIN]) {
    integrate(p, 0.0, committed, trial, eps, sig, D);
  }

  // The same with the step context (contracts.hpp, material_update): ops_Dt is the step's dT,
  // the trial time minus the committed time, as OpenSees' Domain sets it (Domain::update).
  FEMORAX_HD static void update(const StepContext& step, const Params& p, Strided<const double> committed,
                                Strided<double> trial, const double eps[NSTRAIN], double sig[NSTRAIN],
                                double (*D)[NSTRAIN]) {
    integrate(p, step.dT, committed, trial, eps, sig, D);
  }

  // update with a trace of what the elastoplastic integrator did (tests).
  FEMORAX_HD static Trace trace_update(const StepContext& step, const Params& p, Strided<const double> committed,
                                       Strided<double> trial, const double eps[NSTRAIN], double sig[NSTRAIN],
                                       double (*D)[NSTRAIN]) {
    Trace tr;
    integrate(p, step.dT, committed, trial, eps, sig, D, &tr);
    return tr;
  }

  // OpenSees' m_Ce (calcInitialTangent): K I2xI2 + G I4dev in OpenSees, K I2xI2 + 2G I4dev
  // (normal block) + G (shear diagonal) here.
  FEMORAX_HD static void calcInitialTangent(const Params& p, double (*Ce)[NSTRAIN]) {
    if constexpr (OPENSEES) {
      double I2xI2[6][6] = {}, eye[6][6] = {};
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) I2xI2[i][j] = 1;
      for (int i = 0; i < 6; i++) eye[i][i] = 1.0;
      for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) {
          const double I4dev = eye[i][j] - (1.0 / 3.0) * I2xI2[i][j];  // eye - (1.0/3.0) * I2xI2
          Ce[i][j] = p.m_bulk * I2xI2[i][j] + p.m_shear * I4dev;       // m_bulk * I2xI2 + m_shear * I4dev
        }
    } else {
      elastic_moduli(p, Ce);  // FIX 1
    }
  }

 private:
  // The isotropic elastic moduli with engineering shear strains: K 1x1 + 2G (I - 1x1 / 3) in
  // the normal block, G on the shear diagonal.
  FEMORAX_HD static void elastic_moduli(const Params& p, double (*Ce)[NSTRAIN]) {
    for (int i = 0; i < 6; i++)
      for (int j = 0; j < 6; j++) Ce[i][j] = 0.0;
    const double twoG = 2.0 * p.m_shear;
    for (int i = 0; i < 3; i++)
      for (int j = 0; j < 3; j++) Ce[i][j] = p.m_bulk + twoG * ((i == j ? 1.0 : 0.0) - 1.0 / 3.0);
    for (int i = 3; i < 6; i++) Ce[i][i] = p.m_shear;
  }

  // ---- OpenSees' helpers, with its arithmetic ------------------------------------------
  FEMORAX_HD static double trace(const double* V) { return V[0] + V[1] + V[2]; }
  FEMORAX_HD static void getDevPart(const double* V, double* out) {
    const double temp = 1. / 3. * trace(V);
    for (int i = 0; i < 6; i++) out[i] = V[i];
    for (int i = 0; i < 3; i++) out[i] = out[i] - temp;
  }
  // type 1: stress : stress, 2: strain : strain, 3: stress : strain (engineering shear).
  FEMORAX_HD static double inner_product(const double* x, const double* y, int n, int type) {
    double modifier = 1.0;
    double inner = 0.0;
    switch (type) {
      case 1: modifier = 2.0; break;
      case 2: modifier = 0.5; break;
      case 3: modifier = 1.0; break;
      default: break;
    }
    for (int i = 0; i < n; i++)
      inner += x[i] * y[i] + static_cast<double>(i > 2) * (modifier - 1.0) * x[i] * y[i];
    return inner;
  }
  FEMORAX_HD static double vector_norm(const double* x, int n, int type) { return std::sqrt(inner_product(x, x, n, type)); }
  FEMORAX_HD static void convert_to_stressLike(const double* v, double* res) {
    for (int i = 0; i < 6; i++) res[i] = v[i];
    for (int ii = 3; ii < 6; ii++) res[ii] *= 0.5;
  }
  // Vector / double (OpenSees' Vector::operator/=: 1e200 in every component for a zero divisor).
  FEMORAX_HD static void divide(double* v, int n, double fact) {
    if (fact == 0.0) {
      for (int i = 0; i < n; i++) v[i] = 1.0e200;
    } else {
      const Divisor by(fact);
      for (int i = 0; i < n; i++) v[i] = by.divide(v[i]);
    }
  }
  // Matrix * Vector (OpenSees' column loop: result(j) += M(j, i) * V(i), from 0).
  FEMORAX_HD static void mat_vec(const double (*M)[6], const double* V, double* r) {
    for (int j = 0; j < 6; j++) r[j] = 0.0;
    for (int i = 0; i < 6; i++)
      for (int j = 0; j < 6; j++) r[j] += M[j][i] * V[i];
  }

  // The hardening function H' = h kappa^m (1e-10 for kappa < 0).
  FEMORAX_HD static double H(const Params& p, double kappa) {
    if (kappa < 0) return 1.0e-10;
    return p.m_h_par * std::pow(kappa, p.m_m_par);
  }

  // Ktan.Solve(res, incVar): LAPACK's dgesv on the 2 x 2 matrix [a b; c d], LU with partial
  // pivoting, in the arithmetic of the LAPACK the reference OpenSees links (NVPL 24.7, Vista):
  // the multiplier by division, the triangular solves by the pivots' reciprocals (equal to
  // NVPL's dgesv on 20,000 random systems, bit for bit; the reference LAPACK differs in the last
  // bits: it scales by the reciprocal and divides in the solves). A singular pivot leaves the
  // right-hand side, as dgesv does (info > 0).
  FEMORAX_HD static void dgesv2(double a, double b, double c, double d, double e, double f, double& x0, double& x1) {
    double u11 = a, u12 = b, l = c, u22 = d, r0 = e, r1 = f;
    if (std::fabs(c) > std::fabs(a)) {  // idamax: the first largest
      u11 = c, u12 = d, l = a, u22 = b, r0 = f, r1 = e;
    }
    x0 = e, x1 = f;
    if (u11 == 0.0) return;
    l = l / u11;
    u22 = u22 + (-u12) * l;
    if (u22 == 0.0) return;
    if (r0 != 0.0) r1 = r1 - r0 * l;  // L y = P b
    if (r1 != 0.0) {                  // U x = y
      r1 = r1 * (1.0 / u22);
      r0 = r0 - r1 * u12;
    }
    if (r0 != 0.0) r0 = r0 * (1.0 / u11);
    x0 = r0, x1 = r1;
  }

  // The 2 x 2 solve of the local Newton step, as OpenSees writes it ("ADDED TONY: 040925"):
  // LAPACK when the determinant (of a and d made finite) passes 1e-10, otherwise an
  // elimination with row pivoting and tiny-pivot guards.
  FEMORAX_HD static void solve_step(const double (*Ktan)[2], const double* res, double* incVar, Trace* tr) {
    double a, b, c, d, e, f;
    a = Ktan[0][0];
    b = Ktan[0][1];
    c = Ktan[1][0];
    d = Ktan[1][1];
    e = res[0];
    f = res[1];
    a = std::isfinite(a) ? a : 0.0;
    d = std::isfinite(d) ? d : 0.0;
    const double det_m = a * d - b * c;
    const bool ok_cramer = std::isfinite(det_m) && std::fabs(det_m) > 1e-10;
    if (ok_cramer) {
      if (tr) ++tr->lapack;
      dgesv2(Ktan[0][0], Ktan[0][1], Ktan[1][0], Ktan[1][1], res[0], res[1], incVar[0], incVar[1]);
      return;
    }
    if (tr) ++tr->elimination;
    double aa = a, bb = b, cc = c, dd = d, ee = e, ff = f;
    // std::max({...}): the first largest by operator< (a NaN after the first element is skipped)
    const double cand[5] = {std::fabs(aa), std::fabs(bb), std::fabs(cc), std::fabs(dd), 1.0};
    double big = cand[0];
    for (int k = 1; k < 5; k++)
      if (big < cand[k]) big = cand[k];
    const double tiny = 1e-10 * big;
    if (std::fabs(aa) < tiny && std::fabs(dd) < tiny) {
      aa += tiny;
      dd += tiny;
    }
    if (!(std::fabs(aa) >= std::fabs(cc))) {  // swapping rows
      double t = aa;
      aa = cc, cc = t;
      t = bb;
      bb = dd, dd = t;
      t = ee;
      ee = ff, ff = t;
    }
    const double mm = (aa != 0.0) ? (cc / aa) : 0.0;
    double d2 = dd - mm * bb;
    const double f2 = ff - mm * ee;
    if (std::fabs(d2) < tiny) d2 = (d2 >= 0 ? 1 : -1) * tiny;
    const double dx1 = f2 / d2;
    const double dx0 = (ee - bb * dx1) / aa;
    incVar[0] = dx0;
    incVar[1] = dx1;
  }

  // calcTangent: the elastic stage's Ce; the elastoplastic stage's K I2xI2 + 0.5 psi I4dev
  // (OpenSees, with I4dev = eye: see FIX 2) or K I2xI2 + psi (I - I2xI2 / 3) + psi / 2 on the
  // shear diagonal (fixed); plus D / dT in the elastoplastic and visco-elastic stages.
  FEMORAX_HD static void calcTangent(const Params& p, double m_psi_np1, double ops_Dt, double (*Cep)[NSTRAIN]) {
    if (p.loadStage == 0) {
      calcInitialTangent(p, Cep);
      return;
    }
    if (p.loadStage == 1) {
      if constexpr (OPENSEES) {
        double I2xI2[6][6] = {}, eye[6][6] = {};
        for (int i = 0; i < 3; i++)
          for (int j = 0; j < 3; j++) I2xI2[i][j] = 1;
        for (int i = 0; i < 6; i++) eye[i][i] = 1;
        for (int i = 0; i < 6; i++)
          for (int j = 0; j < 6; j++) {
            const double I4dev = eye[i][j] - 0.0 * I2xI2[i][j];  // eye - 1 / 3 * I2xI2: integer 1 / 3 = 0
            Cep[i][j] = p.m_bulk * I2xI2[i][j] + 0.5 * m_psi_np1 * I4dev;
          }
      } else {
        // FIX 2: the stress update's operator, psi on the deviatoric tensor strain.
        for (int i = 0; i < 6; i++)
          for (int j = 0; j < 6; j++) Cep[i][j] = 0.0;
        for (int i = 0; i < 3; i++)
          for (int j = 0; j < 3; j++) Cep[i][j] = p.m_bulk + m_psi_np1 * ((i == j ? 1.0 : 0.0) - 1.0 / 3.0);
        for (int i = 3; i < 6; i++) Cep[i][i] = 0.5 * m_psi_np1;
      }
    } else if (p.loadStage == 2) {
      calcInitialTangent(p, Cep);
    } else {  // OpenSees: "m_ElastFlag not valid - returning Ce"
      calcInitialTangent(p, Cep);
      return;
    }
    if (ops_Dt > 0.0) {  // m_Cep += (1.0 / ops_Dt) * m_D
      double Ce[6][6];
      calcInitialTangent(p, Ce);
      const double fact = 1.0 / ops_Dt;
      for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) Cep[i][j] += (Ce[i][j] * p.m_chi) * fact;
    }
  }

  // The viscous stress m_stress_vis_n1: m_D * dStrain / ops_Dt, or the committed one.
  FEMORAX_HD static void viscous_stress(const Params& p, double ops_Dt, const double* dStrain,
                                        Strided<const double> C, double* vis) {
    if (ops_Dt > 0.0) {
      double Ce[6][6], m_D[6][6];
      calcInitialTangent(p, Ce);
      for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) m_D[i][j] = Ce[i][j] * p.m_chi;  // m_chi * m_Ce
      mat_vec(m_D, dStrain, vis);
      divide(vis, 6, ops_Dt);
    } else {
      for (int i = 0; i < 6; i++) vis[i] = C[STATE::STRESS_VIS + i];
    }
  }

  // integrate(): the trial state from the trial strain, the total stress and the tangent.
  // Returns the local Newton iterations (-1 without them).
  //
  // The FemoraX form reads the committed state only and writes every trial value.
  // The OpenSees form models OpenSees' members: C holds the _n members, T the _np1 members,
  // which persist from one call to the next (commit copies T into C; revert does nothing).
  // Where an OpenSees integrator leaves an _np1 member alone, this form leaves T alone, so a
  // replay that commits by copying reproduces OpenSees exactly, discarded trials included.
  FEMORAX_HD static int integrate(const Params& p, double ops_Dt, Strided<const double> C, Strided<double> T,
                                  const double* eps, double* sig, double (*D)[NSTRAIN], Trace* tr = nullptr) {
    double m_strain_n[6], m_stress_n[6], dStrain[6];  // dStrain = m_strain_np1 - m_strain_n
    for (int i = 0; i < 6; i++) {
      m_strain_n[i] = C[STATE::STRAIN + i];
      m_stress_n[i] = C[STATE::STRESS + i];
      dStrain[i] = eps[i] - m_strain_n[i];
    }
    for (int i = 0; i < 6; i++) T[STATE::STRAIN + i] = eps[i];  // m_strain_np1
    // The FemoraX form: what OpenSees' integrators leave alone is the committed value.
    if constexpr (!OPENSEES) {
      for (int i = 0; i < 6; i++) T[STATE::SIGMA0 + i] = C[STATE::SIGMA0 + i];
      T[STATE::KAPPA] = C[STATE::KAPPA];
      T[STATE::PSI] = C[STATE::PSI];
    }
    double m_stress_t_n1[6];
    int iterations = -1;

    if (p.loadStage == 0) {  // elastic_integrator: m_stress_np1 = m_stress_n + m_Ce * dStrain
      double Ce[6][6], r[6];
      calcInitialTangent(p, Ce);
      mat_vec(Ce, dStrain, r);
      for (int i = 0; i < 6; i++) {
        T[STATE::STRESS + i] = m_stress_n[i] + r[i];
        m_stress_t_n1[i] = T[STATE::STRESS + i];
      }
      if constexpr (!OPENSEES)  // m_stress_vis_n1 untouched
        for (int i = 0; i < 6; i++) T[STATE::STRESS_VIS + i] = C[STATE::STRESS_VIS + i];
    } else if (p.loadStage == 2) {  // viscoElastic_integrator
      double vis[6], Ce[6][6], r[6];
      viscous_stress(p, ops_Dt, dStrain, C, vis);
      calcInitialTangent(p, Ce);
      mat_vec(Ce, dStrain, r);
      for (int i = 0; i < 6; i++) {
        T[STATE::STRESS_VIS + i] = vis[i];
        T[STATE::STRESS + i] = m_stress_n[i] + r[i];
        m_stress_t_n1[i] = T[STATE::STRESS + i] + vis[i];
      }
    } else if (p.loadStage == 1) {  // plastic_integrator
      if constexpr (!OPENSEES) onto_bounding_surface(p, m_stress_n);  // FIX 4: a start outside the surface
      double m_sigma0_np1[6], m_stress_np1[6];
      for (int i = 0; i < 6; i++) m_sigma0_np1[i] = C[STATE::SIGMA0 + i];  // m_sigma0_np1 = m_sigma0_n
      double m_kappa_np1 = C[STATE::KAPPA], m_psi_np1 = C[STATE::PSI];
      bool complete = true;
      iterations = plastic_integrator(p, dStrain, m_stress_n, m_sigma0_np1, m_kappa_np1, m_psi_np1, m_stress_np1,
                                      complete, tr);
      for (int i = 0; i < 6; i++) {
        T[STATE::STRESS + i] = m_stress_np1[i];
        T[STATE::SIGMA0 + i] = m_sigma0_np1[i];
      }
      T[STATE::KAPPA] = m_kappa_np1;
      T[STATE::PSI] = m_psi_np1;
      bool stale = false;
      if constexpr (OPENSEES) stale = !complete;
      if (stale) {
        // OpenSees returns before the viscous and the total stress: getStress gives the last
        // trial's total stress (T, as the previous call left it), the viscous stress stays.
        if constexpr (OPENSEES)
          for (int i = 0; i < 6; i++) m_stress_t_n1[i] = T[STATE::STRESS_T + i];
      } else {  // FIX 3: the viscous and the total stress also after a tiny deviatoric increment
        double vis[6];
        viscous_stress(p, ops_Dt, dStrain, C, vis);
        for (int i = 0; i < 6; i++) {
          T[STATE::STRESS_VIS + i] = vis[i];
          m_stress_t_n1[i] = m_stress_np1[i] + vis[i];
        }
      }
    } else {  // OpenSees' integrate() does nothing for another stage
      for (int i = 0; i < 6; i++) {
        if constexpr (OPENSEES) {
          m_stress_t_n1[i] = T[STATE::STRESS_T + i];
        } else {  // not a stage: a failed step
          T[STATE::STRESS + i] = NAN;
          T[STATE::STRESS_VIS + i] = C[STATE::STRESS_VIS + i];
          m_stress_t_n1[i] = NAN;
        }
      }
    }

    for (int i = 0; i < 6; i++) {
      if constexpr (OPENSEES) T[STATE::STRESS_T + i] = m_stress_t_n1[i];
      sig[i] = m_stress_t_n1[i];
    }
    calcTangent(p, T[STATE::PSI], ops_Dt, D);
    return iterations;
  }

  // The local Newton's convergence test is res_norm < tol_rel * res_norm(first) + small, with
  // dimensionless residuals (psi's equation and || image || / R - 1). After a load reversal
  // OpenSees starts at kappa = 1e10, so the first residual is about 1e10 times the elastic
  // trial increment over R, and tol_rel * 1e10 = 1: the step is accepted with its image point
  // anywhere within that fraction of R of the bounding surface (2 to 30 % along the reference
  // paths; 40 to 60 R in a few large steps). FIX 5: the relative part is capped at
  // tol_rel (res_norm(first) taken at most 1), which leaves OpenSees' test unchanged whenever
  // its first residual is below 1 (loading that continues from a converged state).
  FEMORAX_HD static double plastic_tolerance_base(double res_norm0) {
    if constexpr (OPENSEES) return res_norm0;
    else return res_norm0 < 1.0 ? res_norm0 : 1.0;
  }

  // plastic_integrator: the stress update (8) with psi and kappa from (3) and (7) by Newton.
  // complete = false where OpenSees returns early (a deviatoric strain increment below
  // `small`). Returns the Newton iterations (50 when not converged).
  FEMORAX_HD static int plastic_integrator(const Params& p, const double* dStrain, const double* m_stress_n,
                                           double* m_sigma0_np1, double& m_kappa_np1, double& m_psi_np1,
                                           double* m_stress_np1, bool& complete, Trace* tr) {
    const double tol_rel = (1.0e-10);
    const double small = 1.0e-10;
    const double m_shear = p.m_shear, m_bulk = p.m_bulk, m_beta = p.m_beta, m_R = p.m_R, m_m_par = p.m_m_par,
                 m_h_par = p.m_h_par;
    const double eye[6] = {1.0, 1.0, 1.0, 0.0, 0.0, 0.0};
    const double m_kappa_n = m_kappa_np1, m_psi_n = m_psi_np1;  // set from the committed state by the caller

    double dStrain_dev[6];
    getDevPart(dStrain, dStrain_dev);       // incremental deviatoric strain
    const double dStrain_vol = trace(dStrain);  // incremental volumetric strain
    double dev_stress_n[6], dev_sigma0_np1[6];
    double H_n = 0.0, H_np1 = 0.0;  // H_n: not used after a reversal

    getDevPart(m_stress_n, dev_stress_n);
    getDevPart(m_sigma0_np1, dev_sigma0_np1);

    double loadingCond = -1;
    m_kappa_np1 = m_kappa_n;
    m_psi_np1 = m_psi_n;
    for (int i = 0; i < 6; i++) m_stress_np1[i] = 0.0;

    double conv[6];  // convert_to_stressLike(dStrain_dev)
    convert_to_stressLike(dStrain_dev, conv);
    const double Kdv = m_bulk * dStrain_vol;
    // m_stress_n + m_bulk * dStrain_vol * eye + m_psi_np1 * convert_to_stressLike(dStrain_dev)
    auto stress_update = [&](double psi) {
      for (int i = 0; i < 6; i++) m_stress_np1[i] = (m_stress_n[i] + Kdv * eye[i]) + conv[i] * psi;
    };

    // check loading/unloading (the normal at the image point against the strain increment)
    {
      const double c = m_kappa_n / (1 + m_kappa_n);
      double v[6];
      for (int i = 0; i < 6; i++) v[i] = dev_sigma0_np1[i] * c - dev_stress_n[i];
      loadingCond = inner_product(v, dStrain_dev, 6, 3);
    }
    if (loadingCond > 0.0) {  // unloading happened
      for (int i = 0; i < 6; i++) m_sigma0_np1[i] = m_stress_n[i];
      getDevPart(m_sigma0_np1, dev_sigma0_np1);
      loadingCond = 0.0;
    }

    double diff[6];
    for (int i = 0; i < 6; i++) diff[i] = dev_stress_n[i] - dev_sigma0_np1[i];
    const bool initial = vector_norm(diff, 6, 1) == 0.0;

    const double devStrainNorm = vector_norm(dStrain_dev, 6, 2);
    if (std::fabs(devStrainNorm) < small) {
      stress_update(m_psi_np1);
      complete = false;
      if (tr) tr->branch = 0;
      return -1;
    }

    double res[2], res_norm, Ktan[2][2], incVar[2];
    const int max_iterations = 50;
    int iteration_counter = 0;

    if (initial) {  // unloading (or beginning of loading) just happened
      m_psi_np1 = 2 * m_shear;
      m_kappa_np1 = 1.0e10;
      H_np1 = H(p, m_kappa_np1);

      auto image = [&](double* t) {  // dev_stress_n + (1.0 + kappa) * psi * convert_to_stressLike(dStrain_dev)
        const double f = (1.0 + m_kappa_np1) * m_psi_np1;
        for (int i = 0; i < 6; i++) t[i] = dev_stress_n[i] + conv[i] * f;
      };
      double t[6];
      res[0] = m_psi_np1 * (1.0 + 3.0 * m_shear * m_beta / H_np1) / (2.0 * m_shear) - 1.0;
      image(t);
      res[1] = vector_norm(t, 6, 1) / m_R - 1.0;
      res_norm = vector_norm(res, 2, 3);
      // FIX 5 (OpenSees: tol_rel * res_norm; see plastic_tolerance)
      const double tol_material = tol_rel * plastic_tolerance_base(res_norm);
      if (tr) {
        tr->branch = initial ? 1 : 2;
        tr->res0 = res_norm;
      }

      for (iteration_counter = 0; iteration_counter < max_iterations; iteration_counter++) {
        if (res_norm < tol_material + small) {
          stress_update(m_psi_np1);
          break;
        }
        double temp[6];
        image(temp);
        divide(temp, 6, vector_norm(temp, 6, 1));
        Ktan[0][0] = (1.0 + 3.0 * m_shear * m_beta / H_np1) / (2.0 * m_shear);
        Ktan[0][1] = (-3.0 * m_shear * m_psi_np1 * m_beta * m_m_par / m_h_par / std::pow(m_kappa_np1, m_m_par + 1.0)) /
                     (2.0 * m_shear);
        Ktan[1][0] = ((1 + m_kappa_np1) * inner_product(temp, dStrain_dev, 6, 3)) / m_R;
        double pc[6];
        for (int i = 0; i < 6; i++) pc[i] = conv[i] * m_psi_np1;
        Ktan[1][1] = (inner_product(temp, pc, 6, 1)) / m_R;
        solve_step(Ktan, res, incVar, tr);
        m_psi_np1 = m_psi_np1 - incVar[0];
        m_kappa_np1 = m_kappa_np1 - incVar[1];
        H_np1 = H(p, m_kappa_np1);
        res[0] = m_psi_np1 * (1.0 + 3.0 * m_shear * (+m_beta / H_np1)) / (2.0 * m_shear) - 1.0;
        image(t);
        res[1] = vector_norm(t, 6, 1) / m_R - 1.0;
        res_norm = vector_norm(res, 2, 3);
      }
    } else {  // loading continues
      H_n = H(p, m_kappa_n);
      H_np1 = H(p, m_kappa_np1);

      // dev_stress_n + (1.0 + kappa) * psi * convert_to_stressLike(dStrain_dev) + kappa * (dev_stress_n - dev_sigma0_np1)
      auto image = [&](double* t) {
        const double f = (1.0 + m_kappa_np1) * m_psi_np1;
        for (int i = 0; i < 6; i++) t[i] = (dev_stress_n[i] + conv[i] * f) + diff[i] * m_kappa_np1;
      };
      double t[6];
      res[0] = m_psi_np1 * (1.0 + 3.0 * m_shear * ((1 - m_beta) / H_n + m_beta / H_np1)) / (2.0 * m_shear) - 1.0;
      image(t);
      res[1] = vector_norm(t, 6, 1) / m_R - 1.0;
      res_norm = vector_norm(res, 2, 3);
      // FIX 5 (OpenSees: tol_rel * res_norm; see plastic_tolerance)
      const double tol_material = tol_rel * plastic_tolerance_base(res_norm);
      if (tr) {
        tr->branch = initial ? 1 : 2;
        tr->res0 = res_norm;
      }

      for (iteration_counter = 0; iteration_counter < max_iterations; iteration_counter++) {
        if (res_norm < tol_material + small) {
          stress_update(m_psi_np1);
          break;
        }
        double temp[6];
        image(temp);
        divide(temp, 6, vector_norm(temp, 6, 1));
        Ktan[0][0] = (1.0 + 3.0 * m_shear * ((1 - m_beta) / H_n + m_beta / H_np1)) / (2.0 * m_shear);
        Ktan[0][1] = (-3.0 * m_shear * m_psi_np1 * m_beta * m_m_par / m_h_par / std::pow(m_kappa_np1, m_m_par + 1.0)) /
                     (2.0 * m_shear);
        Ktan[1][0] = ((1 + m_kappa_np1) * inner_product(temp, dStrain_dev, 6, 3)) / m_R;
        double v[6];  // dev_stress_n + m_psi_np1 * convert_to_stressLike(dStrain_dev) - dev_sigma0_np1
        for (int i = 0; i < 6; i++) v[i] = (dev_stress_n[i] + conv[i] * m_psi_np1) - dev_sigma0_np1[i];
        Ktan[1][1] = (inner_product(temp, v, 6, 1)) / m_R;
        solve_step(Ktan, res, incVar, tr);
        m_psi_np1 = m_psi_np1 - incVar[0];
        m_kappa_np1 = m_kappa_np1 - incVar[1];
        H_np1 = H(p, m_kappa_np1);
        res[0] = m_psi_np1 * (1.0 + 3.0 * m_shear * ((1 - m_beta) / H_n + m_beta / H_np1)) / (2.0 * m_shear) - 1.0;
        image(t);
        res[1] = vector_norm(t, 6, 1) / m_R - 1.0;
        res_norm = vector_norm(res, 2, 3);
      }
    }
    // OpenSees: a Newton that has not converged in 50 iterations leaves m_stress_np1 at zero
    // (and kappa, psi at the last iterate, often NaN); one that converged to kappa < 0 (where
    // H is clamped to 1e-10) keeps that root, outside the model (kappa >= 0: the stress inside
    // the bounding surface). FIX 4: the same two equations solved for kappa > 0 by bisection.
    if (tr) {
      tr->iterations = iteration_counter;
      tr->res = res_norm;
    }
    if constexpr (!OPENSEES) {
      const bool failed = iteration_counter == max_iterations || !(m_kappa_np1 >= 0.0) || !std::isfinite(m_psi_np1);
      if (failed) {
        const int it = bracketed_solve(p, initial, H_n, m_kappa_n, dev_stress_n, conv, diff, m_kappa_np1, m_psi_np1);
        if (tr) tr->bisection = it < 0 ? -2 : it;
        if (it < 0) {
          for (int i = 0; i < 6; i++) m_stress_np1[i] = NAN;
          return -2;
        }
        stress_update(m_psi_np1);
        return max_iterations + 1 + it;
      }
    }
    return iteration_counter;
  }

  // FIX 4's solve. Equation (3) gives psi as a function of kappa,
  //   psi(kappa) = 2G / (1 + 3G ((1 - beta) / H_n + beta / H(kappa)))   (after a reversal: no H_n term),
  // and (7) is then one equation in kappa:
  //   F(kappa) = || s_n + (1 + kappa) psi(kappa) de + kappa (s_n - s_0) || / R - 1 = 0.
  // F < 0 as kappa -> 0 when the step starts inside the bounding surface (psi -> 0 for beta > 0;
  // for beta = 0 psi is fixed and F(0) < 0 when the explicit step stays inside), and F > 0 at
  // kappa_n (loading continues: the last image point was on the surface) or at 1e10 (after a
  // reversal). Bisection in log kappa (the geometric mean, with sqrt: the same bits on every
  // IEEE machine) between the two, to adjacent doubles. Returns the bisection steps, or -1 when
  // F has no sign change there (the stress at the step's start is on or outside the bounding
  // surface, as after an elastic stage loaded beyond the strength, or the explicit step leaves it).
  FEMORAX_HD static int bracketed_solve(const Params& p, bool initial, double H_n, double m_kappa_n,
                                        const double* dev_stress_n, const double* conv, const double* diff,
                                        double& m_kappa_np1, double& m_psi_np1) {
    const double G = p.m_shear, beta = p.m_beta;
    auto psi_of = [&](double kappa) {
      const double Hk = H(p, kappa);
      const double tb = beta == 0.0 ? 0.0 : beta / Hk;  // +inf when H(kappa) underflows: psi = 0
      const double tn = initial ? 0.0 : (1 - beta) / H_n;
      return 2.0 * G / (1.0 + 3.0 * G * (tn + tb));
    };
    auto F = [&](double kappa, double& psi) {
      psi = psi_of(kappa);
      const double f = (1.0 + kappa) * psi;
      double t[6];
      for (int i = 0; i < 6; i++) t[i] = (dev_stress_n[i] + conv[i] * f) + diff[i] * kappa;
      return vector_norm(t, 6, 1) / p.m_R - 1.0;
    };
    double lo = 1.0e-300, psi_lo;
    const double flo = F(lo, psi_lo);
    if (!(flo < 0.0)) {
      // The step starts on the bounding surface, within the local Newton's tolerance (its
      // accepted image points lie up to about 2e-10 R off the surface; with kappa ~ 0 the
      // stress is the image point): the limit kappa -> 0, psi -> psi(0) (0 for beta > 0, and
      // for beta < 1 once kappa_n ~ 0): the stress stays at the strength.
      if (flo <= ON_SURFACE) {
        m_kappa_np1 = lo;
        m_psi_np1 = psi_lo;
        return 0;
      }
      return -1;
    }
    double hi = initial ? p.m_kappa_inf : m_kappa_n, psi_hi;
    double fhi = F(hi, psi_hi);
    if (!(fhi > 0.0) && hi < p.m_kappa_inf) {
      hi = p.m_kappa_inf;
      fhi = F(hi, psi_hi);
    }
    if (!(fhi > 0.0)) return -1;
    int it = 0;
    for (; it < 200; ++it) {
      const double mid = std::sqrt(lo) * std::sqrt(hi);
      if (!(mid > lo && mid < hi)) break;
      double psi_mid;
      const double fm = F(mid, psi_mid);
      if (fm > 0.0) {
        hi = mid, fhi = fm, psi_hi = psi_mid;
      } else {
        lo = mid, psi_lo = psi_mid;
      }
    }
    m_kappa_np1 = hi;  // the end on or just outside the surface
    m_psi_np1 = psi_hi;
    return it;
  }
};

// The material FemoraX runs (OpenSees' formulation, its bugs fixed: see the header).
using J2CyclicBoundingSurface = J2CyclicBoundingSurfaceT<false>;
// OpenSees' behaviour, for the comparison with OpenSees only.
using J2CyclicBoundingSurfaceOpenSees = J2CyclicBoundingSurfaceT<true>;

static_assert(Material<J2CyclicBoundingSurface>);
static_assert(Material<J2CyclicBoundingSurfaceOpenSees>);

}  // namespace femorax
