#pragma once

// DruckerPrager, three-dimensional form: a Drucker-Prager cone with a tension cutoff,
// non-associative flow, linear kinematic hardening, linear and exponential isotropic
// hardening of the cone and exponential softening of the cutoff (K. Petek, P. Mackenzie-
// Helnwein, P. Arduino, U. Washington; the multi-surface return map of Simo and Hughes,
// "Computational Inelasticity", 1998, sections 2.5-2.6 and 3.3, with a 2 x 2 Newton for the
// two consistency parameters).
//
// Port of OpenSees SRC/material/nD/UWmaterials/DruckerPrager.cpp and DruckerPrager3D.cpp
// (DruckerPrager3D is the copy stdBrick and SSPbrick ask for, getCopy("ThreeDimensional")),
// OpenSees commit 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea. Variable names follow the original
// (mEpsilon_n_p, mBeta_n, mAlpha1_n, mElastFlag, Jact, g_contra, ...) and every operation
// keeps OpenSees' order, OpenSees' Vector and Matrix operators written out element by element,
// so the two read side by side and agree bit for bit on host compilers that do not contract
// multiply-adds.
//
// The model (OpenSees' notation; I1 = tr(sigma), s = dev(sigma), eta = s - beta, ||.|| the
// tensor norm):
//   f1 = ||eta|| + rho I1 - sqrt(2/3) Kiso(alpha1) <= 0,
//        Kiso(a) = sigma_y + theta H a + (Kinf - Ko)(1 - exp(-delta1 a))
//   f2 = I1 - T(alpha2) <= 0,  T(a) = To exp(-delta2 a),  To = sqrt(2/3) sigma_y / rho
//   plastic strain rate = gamma1 (n + rho_bar 1) + gamma2 1   (n = eta / ||eta||; OpenSees'
//                         gamma(0) and gamma(1))
//   alpha1 rate = sqrt(2/3) gamma1, alpha2 rate = rho_bar gamma1 + gamma2,
//   beta rate = (2/3) (1 - theta) H gamma1 n.
//
// Three errors of OpenSees' plastic_integrator are corrected in `update` (docs/deviations.md,
// "DruckerPrager"); `update_as_opensees` keeps them, so the reference tests can compare the
// port with OpenSees bit for bit on every path. Each is marked "OpenSees error" below:
// (1) the residual and Jacobian of the return map are assembled in a loop over the surfaces that
//     tests `Jact(i) == 1` and `Jact(i) == 2`, but Jact holds 0 or 1: the tension cutoff's
//     residual R(1) and its Jacobian g(1,1) are never formed. So f2 is never enforced: a trial
//     state beyond the cutoff alone is returned by the cone's equation (outwards, with a negative
//     multiplier), and at the corner the Newton iteration solves R(0) = 0 with gamma2 =
//     rho_bar (9 K - delta2 T) gamma1, a relation without meaning (not even in its units).
// (2) the back stress moves against the flow, beta_n+1 = beta_n - (2/3) H' gamma n, where the
//     return map (R(0), g(0,0)) assumes beta_n+1 = beta_n + (2/3) H' gamma n: kinematic
//     hardening acts as softening, and the committed state lies outside the committed surface.
// (3) the consistent tangent divides gamma by the norm of eta_n+1 instead of the trial eta (the
//     derivative of n = eta_trial / ||eta_trial||): the tangent is not the derivative of the
//     stress, and it grows without bound as a return approaches the cone's apex.
//
// What else changes, and why:
// - The elastic moduli are per point: mElastFlag = 1 (OpenSees' "elastic + param update") sets
//   K = Kref sqrt(1 + p/pa), G = Gref sqrt(1 + p/pa) from the point's mean stress at the first
//   update in that stage, and they stay for the later stages. OpenSees keeps mK, mG and mFlag as
//   members that every setTrialStrain may change and no revert restores; here the factor
//   sqrt(1 + p/pa) and mFlag are point state, written in the trial buffer and committed. With one
//   trial per commit the two agree bit for bit; when the first update in stage 1 is a trial that
//   is thrown away (or a Newton iterate that is not the last), OpenSees keeps that trial's moduli
//   and FemoraX takes them from the update that is committed.
// - OpenSees' while (!okay) loop never ends when a corner return has both multipliers below
//   gTOL (or the stress is NaN: Jact stays 0); it stops here after kMaxPasses passes, which no
//   terminating OpenSees path reaches (at most 4 passes).
// - The 2 x 2 inverse (OpenSees: Matrix::Invert, LAPACK dgetrf + dgetri) is written out as the
//   reference build's LAPACK computes it for n = 2 (see `invert`).
// - Not ported: the "state" recorder response (mState), setParameter / updateParameter other
//   than materialState (frictionalStrength, nonassociativeTerm, cohesiveIntercept,
//   shearModulus, bulkModulus), the plane-strain form, ops_InitialStateAnalysis.
//
// Stage (mElastFlag, OpenSees' setParameter "materialState", not updateMaterialStage: OpenSees'
// updateMaterialStage command has no effect on DruckerPrager, its setParameter returns -1 for
// "updateMaterialStage"): 0 elastic with the current moduli, 1 elastic with the moduli set
// once from the mean stress, 2 elastoplastic (OpenSees' default, set by the constructor).
//
// State per point (STATE layout below): committed and trial buffers of NSTATE doubles. update
// writes every trial value, so commit is a swap of the buffers and revert costs nothing
// (OpenSees' setTrialStrain restarts from the committed variables; its revertToLastCommit is
// empty).
//
// Strain order: OpenSees', 11 22 33 12 23 31 with engineering shear strains; stresses in the
// same order. Compression is negative.

#include <cmath>

#include "physics/common/divisor.hpp"
#include "physics/common/isotropic.hpp"
#include "physics/common/inner.hpp"
#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

// The constructor's arguments, in OpenSees' order (Tcl: nDMaterial DruckerPrager tag K G sigma_y
// rho rho_bar Kinf Ko delta1 delta2 H theta [massDensity = 0 [atm = 101]]). rho and rho_bar are
// the friction and dilatancy parameters, not densities.
struct DruckerPragerInput {
  double bulk, shear, s_y, r, r_bar, Kinfinity, Kinit, d1, d2, H, t;
  double massDen = 0.0;
  double atm = 101.0;
};

struct DruckerPrager {
  static constexpr MaterialKind KIND = MaterialKind::NDMaterial3D;
  static constexpr int NSTRAIN = 6;
  // General: with rho_bar != rho the flow is non-associative, and at the corner of cone and
  // cutoff the Jacobian g is not symmetric when delta2 != 0; both make getTangent's mCep
  // non-symmetric (it is symmetric for rho_bar = rho and delta2 = 0).
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::General;
  static constexpr bool CONSTANT_TANGENT = false;

  // --- State layout (offsets in one buffer) -------------------------------------------
  struct STATE {
    static constexpr int EPS_P = 0;    // mEpsilon_n_p / mEpsilon_n1_p (6, engineering shear)
    static constexpr int BETA = 6;     // mBeta_n / mBeta_n1 (6, stress components)
    static constexpr int ALPHA1 = 12;  // mAlpha1_n / mAlpha1_n1
    static constexpr int ALPHA2 = 13;  // mAlpha2_n / mAlpha2_n1
    static constexpr int FACTOR = 14;  // mK / mKref = mG / mGref (1 until a stage-1 update)
    static constexpr int FLAG = 15;    // mFlag: 1 when the next stage-1 update sets the moduli
    static constexpr int STRESS = 16;  // mSigma (6): getStress after commit
    static constexpr int JACT = 22;    // the active surfaces of the update: Jact(0) + 2 Jact(1)
    static constexpr int GAMMA0 = 23;  // gamma(0) of the update (for committed_tangent)
  };
  static constexpr int NSTATE = 24;

  struct Params {
    int mElastFlag;  // 0 elastic, 1 elastic + moduli update, 2 elastoplastic (the default)
    double mKref, mGref, mPatm;
    double msigma_y, mrho, mrho_bar, mKinf, mKo, mdelta1, mdelta2, mHard, mtheta;
    double mTo;      // the constructor's: root23 sigma_y / rho, or 1e10 for rho = 0
    double mHprime;  // initialize(): (1 - theta) H
    double massDen;
  };

  using Input = DruckerPragerInput;

  // OpenSees' static constants (one3, two3, root23 = sqrt(2.0 / 3.0), correctly rounded).
  static constexpr double one3 = 1.0 / 3.0;
  static constexpr double two3 = 2.0 / 3.0;
  static constexpr double root23 = 0.816496580927726;

  enum Setup : int { Ok = 0, BadInput = 1 };

  // The constructor (mTo, mHprime, mElastFlag = 2). OpenSees checks nothing; values that make
  // no sense for the model (and that Femora refuses) are refused here: K or G <= 0, sigma_y,
  // rho, rho_bar, Kinf, Ko, delta1, delta2, H, the density or atm < 0, theta outside [0, 1],
  // anything not finite.
  FEMORAX_HD static int setup(const Input& in, Params& p) {
    const double v[] = {in.bulk, in.shear, in.s_y, in.r, in.r_bar, in.Kinfinity, in.Kinit,
                        in.d1, in.d2, in.H, in.t, in.massDen, in.atm};
    for (double x : v)
      if (!std::isfinite(x)) return BadInput;
    if (in.bulk <= 0.0 || in.shear <= 0.0 || in.s_y < 0.0 || in.r < 0.0 || in.r_bar < 0.0 ||
        in.Kinfinity < 0.0 || in.Kinit < 0.0 || in.d1 < 0.0 || in.d2 < 0.0 || in.H < 0.0 ||
        in.t < 0.0 || in.t > 1.0 || in.massDen < 0.0 || in.atm < 0.0)
      return BadInput;
    p.mElastFlag = 2;
    p.mKref = in.bulk;
    p.mGref = in.shear;
    p.mPatm = in.atm;
    p.msigma_y = in.s_y;
    p.mrho = in.r;
    p.mrho_bar = in.r_bar;
    p.mKinf = in.Kinfinity;
    p.mKo = in.Kinit;
    p.mdelta1 = in.d1;
    p.mdelta2 = in.d2;
    p.mHard = in.H;
    p.mtheta = in.t;
    p.massDen = in.massDen;
    if (p.mrho == 0.0) p.mTo = 1e10;
    else p.mTo = root23 * p.msigma_y / p.mrho;
    p.mHprime = (1 - p.mtheta) * p.mHard;
    return Ok;
  }

  // FemoraX's updateMaterialStage (a deliberate difference: OpenSees' DruckerPrager ignores the command and takes its
  // state through `setParameter ... materialState` only; docs/deviations.md): stage 0 is mElastFlag 0 (elastic with the
  // current moduli), stage 1 is mElastFlag 2 (elastoplastic, the constructor's state). mElastFlag 1 (the moduli set
  // from the confinement) is not reachable from a model file.
  static void set_stage(Params& p, int stage) { p.mElastFlag = stage == 0 ? 0 : 2; }

  // initialize(): zero history, the reference moduli, mFlag = 1.
  FEMORAX_HD static void initial_state(const Params& p, Strided<double> s) {
    (void)p;
    for (int k = 0; k < NSTATE; ++k) s[k] = 0.0;
    s[STATE::FACTOR] = 1.0;
    s[STATE::FLAG] = 1.0;
  }

  FEMORAX_HD static double density(const Params& p) { return p.massDen; }

  // getInitialTangent with the constructor's moduli (OpenSees returns mCe, which a stage-1
  // update changes; here the reference one: what SSPbrick's stabilization reads at setDomain
  // and what betaKinit damping uses).
  FEMORAX_HD static void initial_tangent(const Params& p, double (*D)[NSTRAIN]) {
    elastic_tangent(p.mKref, p.mGref, D);
  }

  // getTangent after commitState: the tangent of the committed update, recomputed from the
  // committed stress, back stress, hardening variables, active surfaces and gamma(0) (equal to
  // update's to rounding; after a return to the cone's apex, where eta_n+1 = 0 and the direction
  // of the trial is lost, the apex limit of the hydrostatic trial).
  FEMORAX_HD static void committed_tangent(const Params& p, Strided<const double> committed, double (*D)[NSTRAIN]) {
    const double factor = committed[STATE::FACTOR];
    const double mK = p.mKref * factor, mG = p.mGref * factor;
    const int code = static_cast<int>(committed[STATE::JACT]);
    if (code == 0) {
      elastic_tangent(mK, mG, D);
      return;
    }
    const int Jact0 = code & 1, Jact1 = (code >> 1) & 1;
    double sig[6], eta[6], n[6];
    for (int i = 0; i < 6; i++) sig[i] = committed[STATE::STRESS + i];
    const double I1 = sig[0] + sig[1] + sig[2];
    for (int i = 0; i < 6; i++) eta[i] = sig[i] - (i < 3 ? I1 / 3.0 : 0.0) - committed[STATE::BETA + i];
    const double norm = tensor_norm(eta);
    const double gamma0 = committed[STATE::GAMMA0];
    double norm_trial = norm + (2 * mG + two3 * p.mHprime) * gamma0;
    const bool apex = norm < 1.0e-13 || norm < 1.0e-10 * norm_trial;
    if (apex) norm_trial = 0.0;
    for (int i = 0; i < 6; i++) n[i] = apex ? 0.0 : eta[i] / norm;
    double g[2][2], g_contra[2][2], R[2], gamma[2] = {gamma0, 0.0};
    assemble<false>(p, mK, mG, Jact0, Jact1, norm_trial, I1, gamma, committed[STATE::ALPHA1],
                    committed[STATE::ALPHA2], R, g);
    invert(g, g_contra);
    consistent_tangent<false>(p, mK, mG, Jact0, Jact1, n, norm_trial, norm_trial, gamma0, g_contra, D);
  }

  // The stable step's tangent (contracts.hpp): the elastic tangent with the point's moduli,
  // the stiffest response the next step can show (unloading is elastic). A fixed reference (the
  // constructor's moduli) times the point's factor (ScaledStability). Not an OpenSees function.
  FEMORAX_HD static void stability_reference(const Params& p, double (*D)[NSTRAIN]) {
    elastic_tangent(p.mKref, p.mGref, D);
  }
  FEMORAX_HD static double stability_scale(const Params& p, Strided<const double> committed) {
    (void)p;
    return committed[STATE::FACTOR];
  }
  FEMORAX_HD static void stability_tangent(const Params& p, Strided<const double> committed, double (*D)[NSTRAIN]) {
    const double f = stability_scale(p, committed);
    stability_reference(p, D);
    for (int i = 0; i < 6; i++)
      for (int j = 0; j < 6; j++) D[i][j] *= f;
  }

  // What a recorder reads after a commit: getStress, the committed update's stress (the
  // strain, getStrain, is the strain of the committed displacement, the recorder's default).
  FEMORAX_HD static void recorded_stress(const Params& p, Strided<const double> committed, Strided<double> scratch,
                                         const double eps[NSTRAIN], double sig[NSTRAIN]) {
    (void)p;
    (void)scratch;
    (void)eps;
    for (int i = 0; i < 6; i++) sig[i] = committed[STATE::STRESS + i];
  }

  // setTrialStrain(eps) + getStress() + getTangent(), with OpenSees' three errors corrected:
  // sig and D at the trial strain, the trial state written in full.
  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial,
                                const double eps[NSTRAIN], double sig[NSTRAIN], double (*D)[NSTRAIN]) {
    Point<false> w(p, committed, trial);
    if (w.predict(eps)) w.correct();
    w.finish(sig, D);
  }

  // The same as OpenSees 955ceb0 computes it, its three errors included (see the top of this
  // file). For the reference tests only: it reproduces OpenSees bit for bit on every path.
  FEMORAX_HD static void update_as_opensees(const Params& p, Strided<const double> committed, Strided<double> trial,
                                            const double eps[NSTRAIN], double sig[NSTRAIN], double (*D)[NSTRAIN]) {
    Point<true> w(p, committed, trial);
    if (w.predict(eps)) w.correct();
    w.finish(sig, D);
  }

  // The launch layer's predictor / corrector split (contracts.hpp, SplitMaterial): predict
  // runs the elastic predictor (the trial stress, f1 and f2, the stage-1 moduli) and finishes a
  // point that stays elastic (returns false); correct runs it again and the return map.
  template <class Ctx>
  FEMORAX_HD static bool predict(const Ctx& ctx, const Params& p, Strided<const double> committed,
                                 Strided<double> trial, const double eps[NSTRAIN], double sig[NSTRAIN],
                                 double (*D)[NSTRAIN]) {
    (void)ctx;
    Point<false> w(p, committed, trial);
    const bool plastic = w.predict(eps);
    if (!plastic) w.finish(sig, D);
    return plastic;
  }
  template <class Ctx>
  FEMORAX_HD static void correct(const Ctx& ctx, const Params& p, Strided<const double> committed,
                                 Strided<double> trial, const double eps[NSTRAIN], double sig[NSTRAIN],
                                 double (*D)[NSTRAIN]) {
    (void)ctx;
    Point<false> w(p, committed, trial);
    if (w.predict(eps)) w.correct();
    w.finish(sig, D);
  }

  // At most this many passes of the active-set loop (OpenSees' while (!okay)); terminating
  // OpenSees paths take at most 4.
  static constexpr int kMaxPasses = 20;

  // The hardening functions (Kiso, Kisoprime, T).
  FEMORAX_HD static double Kiso(const Params& p, double alpha1) {
    return p.msigma_y + p.mtheta * p.mHard * alpha1 + (p.mKinf - p.mKo) * (1 - std::exp(-p.mdelta1 * alpha1));
  }
  FEMORAX_HD static double Kisoprime(const Params& p, double alpha1) {
    return p.mtheta * p.mHard + (p.mKinf - p.mKo) * p.mdelta1 * std::exp(-p.mdelta1 * alpha1);
  }
  FEMORAX_HD static double T(const Params& p, double alpha2) { return p.mTo * std::exp(-p.mdelta2 * alpha2); }

  // mCe(i, j) = mK * mIIvol(i, j) + 2 * mG * mIIdev(i, j), without the products with zero (the same bits).
  FEMORAX_HD static double elastic_entry(double mK, double mG, int i, int j) {
    if (i < 3 && j < 3) return mK + IIdev(i, j) * (2 * mG);
    return i == j ? 0.5 * (2 * mG) : 0.0;
  }
  FEMORAX_HD static void elastic_tangent(double mK, double mG, double (*Ce)[NSTRAIN]) {
    for (int i = 0; i < 6; i++)
      for (int j = 0; j < 6; j++) Ce[i][j] = elastic_entry(mK, mG, i, j);
  }

  // g.Invert(g_contra): Matrix::Invert is LAPACK's dgetrf (partial pivoting) and dgetri, written
  // out for n = 2 with the operations of the reference build's LAPACK (NVPL 24.7 on Vista, checked
  // bit for bit on 2 million matrices: the multiplier by division, the (1,1) entry of the inverse
  // by a fused multiply-add). Reference LAPACK multiplies by the reciprocal of the pivot and does
  // not fuse; it differs in the last bit only. A zero pivot ends dgetrf (info > 0): OpenSees then
  // keeps the factors computed so far in g_contra, as here.
  FEMORAX_HD static void invert(const double g[2][2], double gc[2][2]) {
    double a11 = g[0][0], a21 = g[1][0], a12 = g[0][1], a22 = g[1][1];
    const bool swap = std::fabs(a21) > std::fabs(a11);  // idamax: the first largest
    if (swap) {
      double tmp = a11;
      a11 = a21;
      a21 = tmp;
      tmp = a12;
      a12 = a22;
      a22 = tmp;
    }
    if (a11 == 0.0) {  // info = 1: g_contra holds the matrix
      gc[0][0] = a11, gc[1][0] = a21, gc[0][1] = a12, gc[1][1] = a22;
      return;
    }
    const double l21 = a21 / a11;
    const double u22 = l21 != 0.0 ? a22 + (-a12) * l21 : a22;  // the update skipped for a zero multiplier
    if (u22 == 0.0) {  // info = 2
      gc[0][0] = a11, gc[1][0] = l21, gc[0][1] = a12, gc[1][1] = u22;
      return;
    }
    const double u11inv = 1.0 / a11;
    const double u22inv = 1.0 / u22;
    const double x12 = (-u22inv) * (a12 * u11inv);
    // dgetri's column update A(:,1) = A(:,1) - A(:,2) l21 (A(2,1) set to 0 first), fused
    double c11 = std::fma(-x12, l21, u11inv);
    double c21 = std::fma(-u22inv, l21, 0.0);
    double c12 = x12, c22 = u22inv;
    if (swap) {  // the column interchange
      double tmp = c11;
      c11 = c12;
      c12 = tmp;
      tmp = c21;
      c21 = c22;
      c22 = tmp;
    }
    gc[0][0] = c11, gc[1][0] = c21, gc[0][1] = c12, gc[1][1] = c22;
  }

 private:
  // mIIvol and mIIdev (the contravariant deviator: 1/2 on the shear diagonal).
  FEMORAX_HD static constexpr double IIvol(int i, int j) { return (i < 3 && j < 3) ? 1.0 : 0.0; }
  FEMORAX_HD static constexpr double IIdev(int i, int j) {
    if (i < 3 && j < 3) return i == j ? two3 : -one3;
    return (i == j) ? 0.5 : 0.0;
  }
  FEMORAX_HD static constexpr double I1v(int i) { return i < 3 ? 1.0 : 0.0; }  // mI1

  // sqrt(e0 e0 + e1 e1 + e2 e2 + 2 (e3 e3 + e4 e4 + e5 e5)), the contravariant norm.
  FEMORAX_HD static double tensor_norm(const double e[6]) {
    return std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2] + 2 * (e[3] * e[3] + e[4] * e[4] + e[5] * e[5]));
  }

  // The residual R and Jacobian g of the return map at gamma, alpha1, alpha2 (OpenSees forms
  // them in two places with the same code; g is the identity in the rows of inactive surfaces).
  template <bool OPENSEES>
  FEMORAX_HD static void assemble(const Params& p, double mK, double mG, int Jact0, int Jact1, double norm_eta,
                                  double Invariant_1, const double gamma[2], double alpha1, double alpha2,
                                  double R[2], double g[2][2]) {
    const double mrho = p.mrho, mrho_bar = p.mrho_bar, mHprime = p.mHprime, mdelta2 = p.mdelta2;
    g[0][0] = 1;
    g[1][1] = 1;
    g[1][0] = 0;
    g[0][1] = 0;
    R[0] = 0.0;
    R[1] = 0.0;
    // OpenSees error (1): `for (i = 0; i < 2; i++) { if (Jact(i) == 1) {R(0), g(0,0)} else if
    // (Jact(i) == 2) {R(1), g(1,1)} }` with Jact(i) in {0, 1}: surface 1's terms whenever any
    // surface is active, surface 2's never. Corrected: each active surface's own terms.
    const bool f1_terms = OPENSEES ? (Jact0 == 1 || Jact1 == 1) : (Jact0 == 1);
    const bool f2_terms = OPENSEES ? false : (Jact1 == 1);
    if (f1_terms) {
      R[0] = norm_eta - (2 * mG + two3 * mHprime) * gamma[0] + mrho * Invariant_1 -
             9 * mK * mrho * mrho_bar * gamma[0] - 9 * mK * mrho * gamma[1] - root23 * Kiso(p, alpha1);
      g[0][0] = -2 * mG - two3 * (mHprime + Kisoprime(p, alpha1)) - 9 * mK * mrho * mrho_bar;
    }
    if (f2_terms) {
      R[1] = Invariant_1 - 9 * mK * mrho_bar * gamma[0] - 9 * mK * gamma[1] - T(p, alpha2);
      g[1][1] = -9 * mK + mdelta2 * T(p, alpha2);
    }
    if (Jact0 == 1 && Jact1 == 1) {
      g[0][1] = -9 * mK * mrho;
      g[1][0] = mrho_bar * (-9 * mK + mdelta2 * T(p, alpha2));
    }
  }

  // The tangent after a plastic return (OpenSees' "update Cep"). norm_eta: the norm OpenSees
  // divides by (eta_n+1, error (3)); norm_trial: the trial norm the corrected tangent uses.
  template <bool OPENSEES>
  FEMORAX_HD static void consistent_tangent(const Params& p, double mK, double mG, int Jact0, int Jact1,
                                            const double n[6], double norm_eta, double norm_trial,
                                            double gamma0, const double g_contra[2][2], double (*mCep)[6]) {
    const double mrho = p.mrho, mrho_bar = p.mrho_bar;
    double b1[6] = {}, b2[6] = {}, temp1[6], temp2[6];
    if ((Jact0 == 1) && (Jact1 == 0)) {
      for (int i = 0; i < 6; i++) b1[i] = n[i] * (2 * mG) + I1v(i) * (3 * mK * mrho);
    } else if ((Jact0 == 0) && (Jact1 == 1)) {
      for (int i = 0; i < 6; i++) b2[i] = I1v(i) * (3 * mK);
    } else if ((Jact0 == 1) && (Jact1 == 1)) {
      for (int i = 0; i < 6; i++) b1[i] = n[i] * (2 * mG) + I1v(i) * (3 * mK * mrho);
      for (int i = 0; i < 6; i++) b2[i] = I1v(i) * (3 * mK);
    }
    for (int i = 0; i < 6; i++) temp1[i] = b1[i] * g_contra[0][0] + b2[i] * g_contra[0][1];
    for (int i = 0; i < 6; i++) temp2[i] = temp1[i] * mrho_bar + b1[i] * g_contra[1][0] + b2[i] * g_contra[1][1];
    // OpenSees error (3): 4 G^2 gamma / ||eta_n+1||, without a guard against ||eta_n+1|| = 0.
    // The derivative of n = eta_trial / ||eta_trial|| has the trial norm. A trial on the
    // hydrostatic axis (||eta_trial|| below OpenSees' 1e-13, n = 0) with the cone active is a
    // return to the apex: there gamma / ||eta_trial|| tends to -g_contra(0,0) from every
    // direction, which leaves the deviatoric stiffness 2 G + 4 G^2 g_contra(0,0) (0 for a
    // perfectly plastic apex).
    double coef;
    if (OPENSEES) coef = 4 * mG * mG / norm_eta * gamma0;
    else if (norm_trial >= 1.0e-13) coef = 4 * mG * mG / norm_trial * gamma0;
    else coef = Jact0 == 1 ? -4 * mG * mG * g_contra[0][0] : 0.0;
    double NormCep = 0.0;
    for (int i = 0; i < 6; i++) {
      for (int j = 0; j < 6; j++) {
        mCep[i][j] = elastic_entry(mK, mG, i, j) + 3 * mK * I1v(i) * temp2[j] + 2 * mG * n[i] * temp1[j] -
                     coef * (IIdev(i, j) - n[i] * n[j]);
        NormCep += mCep[i][j] * mCep[i][j];
      }
    }
    if (NormCep < 1e-10) {
      for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) mCep[i][j] = elastic_entry(mK, mG, i, j) * 1.0e-3;
    }
  }

  // One point's setTrialStrain: plastic_integrator (with updateElasticParam) split into the
  // elastic predictor and the return map, reading the committed buffer and writing the trial
  // one.
  template <bool OPENSEES>
  struct Point {
    const Params& p;
    Strided<const double> c;
    Strided<double> t;

    // Committed history (the "_n" values) and the trial values the update writes.
    double mEpsilon_n_p[6], mBeta_n[6], mAlpha1_n, mAlpha2_n;
    double mEpsilon_n1_p[6], mBeta_n1[6], mAlpha1_n1, mAlpha2_n1;
    double factor, flag;  // the trial moduli factor and mFlag
    double mK, mG, mCep[6][6];
    double mSigma[6], s[6], eta[6], Invariant_1, norm_eta, f1, f2;
    int Jact0 = 0, Jact1 = 0;
    double gamma0 = 0.0;

    FEMORAX_HD Point(const Params& p_, Strided<const double> c_, Strided<double> t_) : p(p_), c(c_), t(t_) {}

    // The elastic predictor: true if the return map is needed.
    FEMORAX_HD bool predict(const double mEpsilon[6]) {
      const double fTOL = 0.0;
      for (int i = 0; i < 6; i++) mEpsilon_n_p[i] = c[STATE::EPS_P + i];
      for (int i = 0; i < 6; i++) mBeta_n[i] = c[STATE::BETA + i];
      mAlpha1_n = c[STATE::ALPHA1];
      mAlpha2_n = c[STATE::ALPHA2];
      factor = c[STATE::FACTOR];
      flag = c[STATE::FLAG];
      mK = p.mKref * factor;
      mG = p.mGref * factor;

      // set trial state: epsilon_n1_p_trial = ..._n1_p = ..._n_p, alpha_n+1_trial, beta_n+1_trial
      for (int i = 0; i < 6; i++) mEpsilon_n1_p[i] = mEpsilon_n_p[i];
      mAlpha1_n1 = mAlpha1_n;
      mAlpha2_n1 = mAlpha2_n;
      for (int i = 0; i < 6; i++) mBeta_n1[i] = mBeta_n[i];

      // epsilon_elastic = epsilon_n+1 - epsilon_n_p; trial stress mSigma = mCe * epsilon_e
      // (Matrix * Vector: column by column, each row summed from 0 in column order)
      double epsilon_e[6];
      for (int i = 0; i < 6; i++) epsilon_e[i] = mEpsilon[i] - mEpsilon_n1_p[i];
      isotropic_product(elastic_entry(mK, mG, 0, 0), elastic_entry(mK, mG, 0, 1), elastic_entry(mK, mG, 3, 3), epsilon_e,
                        mSigma);

      Invariant_1 = (mSigma[0] + mSigma[1] + mSigma[2]);
      for (int i = 0; i < 6; i++) s[i] = mSigma[i] - I1v(i) * (Invariant_1 / 3.0);
      for (int i = 0; i < 6; i++) eta[i] = s[i] - mBeta_n[i];
      norm_eta = tensor_norm(eta);
      f1 = norm_eta + p.mrho * Invariant_1 - root23 * Kiso(p, mAlpha1_n1);
      f2 = Invariant_1 - T(p, mAlpha2_n1);

      // updateElasticParam: with mElastFlag = 1, the first update since another stage sets the
      // moduli from this trial stress (which was computed with the old ones).
      if (p.mElastFlag == 1 && flag == 1.0) {
        double Sigma_mean = -one3 * (mSigma[0] + mSigma[1] + mSigma[2]);
        if (Sigma_mean < 0.0) Sigma_mean = 0.0;  // no modulus update in tension
        factor = std::pow(1 + (Sigma_mean / p.mPatm), 0.5);
        mK = p.mKref * factor;
        mG = p.mGref * factor;
        flag = 0.0;
      } else if (p.mElastFlag != 1) {
        flag = 1.0;
      }

      if (((f1 <= fTOL) && (f2 <= fTOL)) || p.mElastFlag < 2) {
        elastic_tangent(mK, mG, mCep);
        return false;
      }
      // determine the active surfaces
      if ((f1 > fTOL) && (f2 <= fTOL)) {
        Jact0 = 1;
        Jact1 = 0;
      } else if ((f1 <= fTOL) && (f2 > fTOL)) {
        Jact0 = 0;
        Jact1 = 1;
      } else if ((f1 > fTOL) && (f2 > fTOL)) {
        Jact0 = 1;
        Jact1 = 1;
      }
      return true;
    }

    // The multi-surface return map and the consistent tangent.
    FEMORAX_HD void correct() {
      const double fTOL = 0.0, gTOL = -1.0e-10;
      const double mrho = p.mrho, mrho_bar = p.mrho_bar, mHprime = p.mHprime;
      double n[6], gamma[2], dgamma[2], R[2], g[2][2], g_contra[2][2];
      double alpha1 = mAlpha1_n, alpha2 = mAlpha2_n;
      bool okay = false;
      int count = 1;
      for (int pass = 0; !okay; ++pass) {
        alpha1 = mAlpha1_n;
        alpha2 = mAlpha2_n;
        // n = eta / norm_eta (contravariant)
        const Divisor by(norm_eta < 1.0e-13 ? 1.0 : norm_eta);
        for (int i = 0; i < 6; i++) n[i] = norm_eta < 1.0e-13 ? 0.0 : by.divide(eta[i]);
        gamma[0] = gamma[1] = 0.0;
        dgamma[0] = dgamma[1] = 0.0;
        assemble<OPENSEES>(p, mK, mG, Jact0, Jact1, norm_eta, Invariant_1, gamma, alpha1, alpha2, R, g);
        invert(g, g_contra);
        // Newton procedure for gamma1 and gamma2
        for (int m = 0; (std::fabs(std::sqrt(R[0] * R[0] + R[1] * R[1])) > 1e-10) && (m < 10); m++) {
          // dgamma = -1 * g_contra * R (Matrix * Vector: summed from 0 in column order)
          for (int j = 0; j < 2; j++) {
            dgamma[j] = 0.0;
            dgamma[j] += (-1.0 * g_contra[j][0]) * R[0];
            dgamma[j] += (-1.0 * g_contra[j][1]) * R[1];
          }
          gamma[0] += dgamma[0];
          gamma[1] += dgamma[1];
          alpha1 = mAlpha1_n + root23 * gamma[0];
          alpha2 = mAlpha2_n + mrho_bar * gamma[0] + gamma[1];
          assemble<OPENSEES>(p, mK, mG, Jact0, Jact1, norm_eta, Invariant_1, gamma, alpha1, alpha2, R, g);
          invert(g, g_contra);
        }

        // check the Kuhn-Tucker conditions
        f1 = norm_eta - (2 * mG + two3 * mHprime) * gamma[0] + mrho * Invariant_1 -
             9 * mK * mrho * mrho_bar * gamma[0] - 9 * mK * mrho * gamma[1] - root23 * Kiso(p, alpha1);
        f2 = Invariant_1 - 9 * mK * mrho_bar * gamma[0] - 9 * mK * gamma[1] - T(p, alpha2);

        if (count > 100) {
          okay = true;
          break;
        }
        if ((Jact0 == 1) && (Jact1 == 0)) {
          // f2 may be > or < f2_tr because of softening of f2 related to alpha1
          if (f2 >= fTOL) {
            Jact0 = 1;
            Jact1 = 1;
            count += 1;
          } else {
            okay = true;
          }
        } else if ((Jact0 == 0) && (Jact1 == 1)) {
          okay = true;  // f1 will always be less than f1_tr
        } else if ((Jact0 == 1) && (Jact1 == 1)) {
          if ((gamma[0] <= gTOL) && (gamma[1] > gTOL)) {
            Jact0 = 0;
            Jact1 = 1;
            count += 1;
          } else if ((gamma[0] > gTOL) && (gamma[1] <= gTOL)) {
            Jact0 = 1;
            Jact1 = 0;
            count += 1;
          } else if ((gamma[0] > gTOL) && (gamma[1] > gTOL)) {
            okay = true;
          }
        }
        if ((count > 3) && (!okay)) {
          Jact0 = 1;
          Jact1 = 1;
          count += 100;
        }
        // Not OpenSees: its loop repeats the same pass for ever when a corner return has both
        // multipliers <= gTOL, or with a NaN stress (Jact (0, 0)).
        if (pass + 1 >= kMaxPasses) okay = true;
      }

      // update everything
      mAlpha1_n1 = alpha1;
      mAlpha2_n1 = alpha2;
      gamma0 = gamma[0];

      // epsilon_n1_p = epsilon_n_p + (rho_bar gamma1 + gamma2) I1 + gamma1 n_covar
      double n_covar[6];
      for (int i = 0; i < 6; i++) n_covar[i] = i < 3 ? n[i] : 2 * n[i];
      const double a = mrho_bar * gamma[0] + gamma[1];
      for (int i = 0; i < 6; i++) mEpsilon_n1_p[i] = mEpsilon_n_p[i] + I1v(i) * a + n_covar[i] * gamma[0];

      // update sigma (and s, Invariant_1)
      const double c3 = 3 * mK * mrho_bar * gamma[0] + 3 * mK * gamma[1];
      const double d2 = 2 * mG * gamma[0];
      for (int i = 0; i < 6; i++) mSigma[i] -= I1v(i) * c3 + n[i] * d2;
      for (int i = 0; i < 6; i++) s[i] -= n[i] * d2;
      Invariant_1 -= 9 * mK * mrho_bar * gamma[0] + 9 * mK * gamma[1];

      // update beta_n1. OpenSees error (2): mBeta_n1 = mBeta_n - (2/3 H' gamma) n, the
      // opposite of the back-stress motion its return map (R(0), g(0,0)) assumes.
      const double k = two3 * mHprime * gamma[0];
      for (int i = 0; i < 6; i++) mBeta_n1[i] = OPENSEES ? mBeta_n[i] - n[i] * k : mBeta_n[i] + n[i] * k;

      // eta_n+1 = s_n+1 - beta_n+1 (OpenSees' tangent divides by its norm: error (3))
      const double norm_trial = norm_eta;
      for (int i = 0; i < 6; i++) eta[i] = s[i] - mBeta_n1[i];
      norm_eta = tensor_norm(eta);

      consistent_tangent<OPENSEES>(p, mK, mG, Jact0, Jact1, n, norm_eta, norm_trial, gamma[0], g_contra, mCep);
    }

    // getStress, getTangent, and the trial state.
    FEMORAX_HD void finish(double sig[6], double (*D)[6]) {
      for (int i = 0; i < 6; i++) sig[i] = mSigma[i];
      for (int i = 0; i < 6; i++)
        for (int j = 0; j < 6; j++) D[i][j] = mCep[i][j];
      for (int i = 0; i < 6; i++) t[STATE::EPS_P + i] = mEpsilon_n1_p[i];
      for (int i = 0; i < 6; i++) t[STATE::BETA + i] = mBeta_n1[i];
      t[STATE::ALPHA1] = mAlpha1_n1;
      t[STATE::ALPHA2] = mAlpha2_n1;
      t[STATE::FACTOR] = factor;
      t[STATE::FLAG] = flag;
      for (int i = 0; i < 6; i++) t[STATE::STRESS + i] = mSigma[i];
      t[STATE::JACT] = static_cast<double>(Jact0 + 2 * Jact1);
      t[STATE::GAMMA0] = gamma0;
    }
  };
};

static_assert(Material<DruckerPrager>);
static_assert(SplitMaterial<DruckerPrager>);
static_assert(ScaledStability<DruckerPrager>);

}  // namespace femorax
