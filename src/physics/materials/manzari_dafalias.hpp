#pragma once

// ManzariDafalias, three-dimensional form: the critical-state, bounding-surface plasticity
// model for sand of Dafalias and Manzari (2004, J. Eng. Mech. 130(6), 622-634), with the
// state parameter psi, the Lode-angle dependent bounding, dilatancy and critical surfaces,
// and the fabric-dilatancy tensor.
//
// Port of OpenSees SRC/material/nD/UWmaterials/ManzariDafalias.cpp and ManzariDafalias3D.cpp
// (A. Ghofrani, P. Arduino, U. Washington), OpenSees commit
// 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea. Function and variable names follow the original
// (integrate, elastic_integrator, explicit_integrator, ModifiedEuler, Stress_Correction,
// IntersectionFactor, GetStateDependent, NextStress, CurAlpha, ...), and every floating-point
// operation keeps OpenSees' order (its Vector and Matrix operators: element-wise operations,
// sums from 0 in index order), so the two can be read side by side and agree bit for bit on
// host compilers that do not contract multiply-adds.
//
// Ported: the integration scheme of OpenSees' default, IntScheme 1 (Modified Euler with error
// control and Stress_Correction; every IntScheme OpenSees does not list runs it too), with
// TanType 0 (the tangent is the elastic stiffness the step used; mCe). JacoType and TolR only
// act in the implicit scheme (IntScheme 2) and are kept as parameters. Not ported (setup
// refuses them): IntScheme 0, 2-9 and 45 (Backward Euler, Runge-Kutta, Forward Euler, the
// MaxStrainInc and MaxEnergyInc drivers), TanType 1 and 2 (mCep, mCep_Consistent).
//
// What changes, and why (docs/deviations.md, "ManzariDafalias"):
// - The stage (OpenSees' mElastFlag, one static member shared by every ManzariDafalias
//   material of the program) is Params::loadStage, per material.
// - Elastic2Plastic, which updateMaterialStage runs on the committed state when the stage
//   becomes 1, runs inside update on a copy of the committed state when the committed state
//   was made in another stage; the result becomes committed at the next commit. OpenSees runs
//   it on every call of updateMaterialStage 1, also when the material is already in stage 1
//   (it can then raise Mc again, or reset a stress of p < Pmin); here it runs on the switch.
// - m_Mc, which Elastic2Plastic raises for a point whose stress ratio is above Mc at the
//   switch, is per point (state MC): OpenSees changes the member of that one material
//   instance, which is one Gauss point.
// - OpenSees keeps trial values between calls (revertToLastCommit is empty), and a few
//   branches leave some of them as the previous trial set them (fabric in the elastic stage
//   and when p_n < 0; alpha when p <= small in the elastic stage). Here those values are the
//   committed ones, which is what OpenSees has after one trial per commit. The elastic
//   stiffness mCe that integrate's alpha_in test reads is the one of the previous trial: kept
//   as the committed state's CEK, CEG (the same values as OpenSees' whatever the number of
//   trials, since every trial of a step uses the committed moduli).
// - Not kept, because nothing reads them back: the elastic strain mEpsilonE (getEStrain,
//   getPStrain, getState), mDGamma, mVoidRatio (recomputed from the strain where used),
//   mCep and mCep_Consistent (TanType 1, 2), mUseElasticTan (set, never read).
// - getInitialTangent returns OpenSees' current mCe; here initial_tangent is the stiffness of
//   a new material (OpenSees' initialize(): p = P_atm in the elastoplastic stage).
// - A bug fixed (ManzariDafaliasInput::unloadingAlpha, 1 by default; 0 is OpenSees): in a
//   sub-step of ModifiedEuler whose plastic multiplier comes out negative, OpenSees moves
//   alpha by the change of the stress ratio 3 dev / tr, without the Presidual of the yield
//   function. Near p = 0 that ratio has no bound: alpha jumps (from 1.1 to 19.5 in a measured
//   case), the stress ends far outside the yield surface (q / p up to 13, f / (p + Presidual)
//   up to 630) and the next steps start from that state. Here alpha moves by the yield
//   function's ratio dev / (p + Presidual), which keeps a stress on the surface on it. Where
//   p >> Presidual the two forms differ by a step-size effect only (they converge together).
// - A second fix (ManzariDafaliasInput::substepVoidRatio, 1 by default; 0 is OpenSees):
//   ModifiedEuler's sub-steps take the void ratio at NextStrain + T dStrain in OpenSees, one
//   increment beyond the sub-step's start. Here each of the sub-step's evaluations takes it at
//   its own strain, CurStrain + T dStrain and CurStrain + (T + dT) dStrain.
// - A third (ManzariDafaliasInput::scaleStressConstants, 1 by default; 0 is OpenSees): the
//   constants OpenSees writes in kPa (TolF, the guards of 1e-10, the error's switch at a stress
//   norm of 0.5, the dilatancy limit exp(7.6349 - 7.2713 p)) are taken in the model's own unit
//   of stress, read from P_atm. A model in kPa (P_atm 100 to 102.8) keeps OpenSees' numbers.
//
// Sign convention: the element's strain and stress (OpenSees order 11 22 33 12 23 31,
// engineering shear strains, tension positive) are negated at the material boundary, as
// ManzariDafalias3D does (setTrialStrain: mEpsilon = -strain; getStress: -mSigma). Inside,
// and in the state, compression is positive; stresses are contravariant (tensor shear
// components), strains covariant (engineering shear).
//
// State per point (STATE below): committed and trial buffers of NSTATE doubles. update writes
// every trial value, so commit is a swap and revert costs nothing.

#include <cmath>

#include "physics/common/divisor.hpp"
#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

// OpenSees' tensor operations of ManzariDafalias, on 6-vectors in OpenSees' storage order.
namespace md {

constexpr double one3 = 1.0 / 3.0;
constexpr double two3 = 2.0 / 3.0;
constexpr double root23 = 0.816496580927726;   // sqrt(2.0 / 3.0), checked by the unit test
constexpr double kSqrt1_5 = 1.224744871391589;   // sqrt(1.5)
constexpr double kSqrt6 = 2.449489742783178;     // sqrt(6.0)
constexpr double kSqrt13_5 = 3.6742346141747673; // sqrt(13.5)
constexpr double small = 1e-10;
constexpr double kVeryLarge = 1.0e200;  // OpenSees' VECTOR_VERY_LARGE_VALUE (Vector /= 0)

struct V6 {
  double v[6];
  FEMORAX_HD double& operator[](int i) { return v[i]; }
  FEMORAX_HD const double& operator[](int i) const { return v[i]; }
};

FEMORAX_HD inline V6 zero6() {
  V6 r;
  for (int i = 0; i < 6; ++i) r[i] = 0.0;
  return r;
}
// mI1: the second-order identity.
FEMORAX_HD inline V6 I1() {
  V6 r = zero6();
  r[0] = r[1] = r[2] = 1.0;
  return r;
}

// Element-wise operations (OpenSees' Vector operators; double * Vector is Vector * double).
FEMORAX_HD inline V6& operator+=(V6& a, const V6& b) {
  for (int i = 0; i < 6; ++i) a[i] += b[i];
  return a;
}
FEMORAX_HD inline V6& operator-=(V6& a, const V6& b) {
  for (int i = 0; i < 6; ++i) a[i] -= b[i];
  return a;
}
FEMORAX_HD inline V6& operator*=(V6& a, double s) {
  for (int i = 0; i < 6; ++i) a[i] *= s;
  return a;
}
// Vector::operator/=: a zero divisor gives VECTOR_VERY_LARGE_VALUE in every component.
FEMORAX_HD inline V6& operator/=(V6& a, double s) {
  if (s == 0.0) {
    for (int i = 0; i < 6; ++i) a[i] = kVeryLarge;
  } else {
    const Divisor by(s);
    for (int i = 0; i < 6; ++i) a[i] = by.divide(a[i]);
  }
  return a;
}
FEMORAX_HD inline V6 operator+(V6 a, const V6& b) { return a += b; }
FEMORAX_HD inline V6 operator-(V6 a, const V6& b) { return a -= b; }
FEMORAX_HD inline V6 operator*(V6 a, double s) { return a *= s; }
FEMORAX_HD inline V6 operator*(double s, V6 a) { return a *= s; }
FEMORAX_HD inline V6 operator/(V6 a, double s) { return a /= s; }

FEMORAX_HD inline double GetTrace(const V6& v) { return v[0] + v[1] + v[2]; }

FEMORAX_HD inline V6 GetDevPart(const V6& aV) {
  const double p = GetTrace(aV);
  V6 result = aV;
  result[0] -= one3 * p;
  result[1] -= one3 * p;
  result[2] -= one3 * p;
  return result;
}

// v1.v2, both contravariant.
FEMORAX_HD inline V6 SingleDot(const V6& v1, const V6& v2) {
  V6 result;
  result[0] = v1[0] * v2[0] + v1[3] * v2[3] + v1[5] * v2[5];
  result[1] = v1[3] * v2[3] + v1[1] * v2[1] + v1[4] * v2[4];
  result[2] = v1[5] * v2[5] + v1[4] * v2[4] + v1[2] * v2[2];
  result[3] = 0.5 * (v1[0] * v2[3] + v1[3] * v2[0] + v1[3] * v2[1] + v1[1] * v2[3] + v1[5] * v2[4] + v1[4] * v2[5]);
  result[4] = 0.5 * (v1[3] * v2[5] + v1[5] * v2[3] + v1[1] * v2[4] + v1[4] * v2[1] + v1[4] * v2[2] + v1[2] * v2[4]);
  result[5] = 0.5 * (v1[0] * v2[5] + v1[5] * v2[0] + v1[3] * v2[4] + v1[4] * v2[3] + v1[5] * v2[2] + v1[2] * v2[5]);
  return result;
}

// Both contravariant: result += v1(i) * v2(i) + (i > 2) * v1(i) * v2(i).
FEMORAX_HD inline double DoubleDot2_2_Contr(const V6& v1, const V6& v2) {
  double result = 0.0;
  for (int i = 0; i < 6; ++i) {
    const double shear = i > 2 ? 1.0 : 0.0;
    result += v1[i] * v2[i] + shear * v1[i] * v2[i];
  }
  return result;
}

// One covariant, one contravariant.
FEMORAX_HD inline double DoubleDot2_2_Mixed(const V6& v1, const V6& v2) {
  double result = 0.0;
  for (int i = 0; i < 6; ++i) result += v1[i] * v2[i];
  return result;
}

FEMORAX_HD inline double GetNorm_Contr(const V6& v) { return std::sqrt(DoubleDot2_2_Contr(v, v)); }

FEMORAX_HD inline V6 ToContraviant(const V6& v1) {
  V6 res = v1;
  res[3] *= 0.5;
  res[4] *= 0.5;
  res[5] *= 0.5;
  return res;
}
FEMORAX_HD inline V6 ToCovariant(const V6& v1) {
  V6 res = v1;
  res[3] *= 2.0;
  res[4] *= 2.0;
  res[5] *= 2.0;
  return res;
}

struct M66 {
  double m[6][6];
};

// The stiffness in its contravariant-contravariant form.
FEMORAX_HD inline M66 GetStiffness(double K, double G) {
  M66 C;
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) C.m[i][j] = 0.0;
  const double a = K + 4.0 * one3 * G;
  const double b = K - 2.0 * one3 * G;
  C.m[0][0] = C.m[1][1] = C.m[2][2] = a;
  C.m[3][3] = C.m[4][4] = C.m[5][5] = G;
  C.m[0][1] = C.m[0][2] = C.m[1][2] = b;
  C.m[1][0] = C.m[2][0] = C.m[2][1] = b;
  return C;
}

// DoubleDot4_2(m1, v1) = m1 * v1 (OpenSees' Matrix * Vector: each component summed from 0 over
// the columns in order).
FEMORAX_HD inline V6 DoubleDot4_2(const M66& m1, const V6& v1) {
  V6 result;
  for (int j = 0; j < 6; ++j) {
    double s = 0.0;
    for (int i = 0; i < 6; ++i) s += m1.m[j][i] * v1[i];
    result[j] = s;
  }
  return result;
}

FEMORAX_HD inline double Macauley(double x) { return x > 0 ? x : 0.0; }

FEMORAX_HD inline double g(double cos3theta, double c) { return 2 * c / ((1 + c) - (1 - c) * cos3theta); }

FEMORAX_HD inline V6 load(Strided<const double> s, int off) {
  V6 r;
  for (int i = 0; i < 6; ++i) r[i] = s[off + i];
  return r;
}
FEMORAX_HD inline void store(Strided<double> s, int off, const V6& v) {
  for (int i = 0; i < 6; ++i) s[off + i] = v[i];
}

}  // namespace md

// The nDMaterial command's arguments (OpenSees order; the optional ones with the Tcl
// parser's defaults).
struct ManzariDafaliasInput {
  double G0, nu, e_init, Mc, c, lambda_c, e0, ksi, P_atm, m, h0, ch, nb, A0, nd, z_max, cz, Rho;
  int IntScheme = 1, TanType = 0, JacoType = 1;
  double TolF = 1.0e-7, TolR = 1.0e-7;
  // The void ratio of ModifiedEuler's sub-steps: 1 (FemoraX, the default), at the strain each
  // evaluation stands for, CurStrain + T dStrain for the first and CurStrain + (T + dT) dStrain
  // for the second and Stress_Correction; 0 (OpenSees), NextStrain + T dStrain for all, one
  // increment beyond the sub-step's start (docs/deviations.md). Not a model-file option: tests set 0.
  int substepVoidRatio = 1;
  // The constants OpenSees writes in kPa (TolF, the guards of 1e-10, the sub-step error's switch at
  // a stress norm of 0.5, the dilatancy limit exp(7.6349 - 7.2713 p)): 1 (FemoraX, the default), in
  // the model's own unit of stress (Params::kPa); 0 (OpenSees), the numbers as they are whatever
  // the units (docs/deviations.md). Not a model-file option: tests set 0.
  int scaleStressConstants = 1;
  // How ModifiedEuler moves alpha in a sub-step whose plastic multiplier comes out negative
  // (an elastic sub-step): 1 (FemoraX, the default), alpha follows the stress ratio
  // s / (p + Presidual), the yield function's, which keeps f = 0 on the surface; 0 (OpenSees),
  // 3 s / tr(sigma), whose ratio has no Presidual and grows without bound as p goes to 0
  // (docs/deviations.md). Not a model-file option: tests set 0 to reproduce OpenSees.
  int unloadingAlpha = 1;
};

struct ManzariDafalias {
  static constexpr MaterialKind KIND = MaterialKind::NDMaterial3D;
  static constexpr int NSTRAIN = 6;
  // TanType 0: the tangent is the elastic stiffness GetStiffness(K, G) with K, G > 0
  // (-1 < nu < 0.5, G0 > 0: setup checks).
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::SymmetricPositiveDefinite;
  static constexpr bool CONSTANT_TANGENT = false;

  // --- State layout (offsets in one buffer; compression positive) ----------------------
  struct STATE {
    static constexpr int EPS = 0;        // mEpsilon (the strain of the step, negated)
    static constexpr int SIG = 6;        // mSigma
    static constexpr int ALPHA = 12;     // mAlpha (back-stress ratio)
    static constexpr int ALPHA_IN = 18;  // mAlpha_in (its value at the last load reversal)
    static constexpr int FABRIC = 24;    // mFabric
    static constexpr int K = 30;         // mK, mG: commitState's moduli (of the step's stress, in
    static constexpr int G = 31;         //   the step's stage); the next step's elastic moduli
    static constexpr int CEK = 32;       // the moduli of the stiffness the step used (mCe), the
    static constexpr int CEG = 33;       //   tangent; the next step's alpha_in test reads them
    static constexpr int MC = 34;        // m_Mc (Elastic2Plastic may raise it, per point)
    static constexpr int STAGE = 35;     // the stage the state was made in
  };
  static constexpr int NSTATE = 36;

  struct Params {
    int loadStage;  // 0 elastic, 1 elastoplastic (updateMaterialStage); OpenSees' default 1
    int IntScheme, TanType, JacoType;
    int substepVoidRatio;  // ManzariDafaliasInput::substepVoidRatio
    int unloadingAlpha;    // ManzariDafaliasInput::unloadingAlpha
    double kPa, per_kPa;   // 1 kPa in the model's unit of stress (stress_unit), and its inverse
    double G0, nu, e_init, Mc, c, lambda_c, e0, ksi, P_atm, m, h0, ch, nb, A0, nd, z_max, cz, massDen;
    double TolF, TolR;  // TolF in the model's unit of stress (the input's, given in kPa, times kPa)
    double cosTol;      // sqrt of the input's TolF: OpenSees' bound on a direction cosine
    double smallStress;  // 1e-10 kPa in the model's unit of stress
    double Pmin, Presidual;  // initialize(): 1e-4 P_atm, 1e-2 P_atm
  };

  using Input = ManzariDafaliasInput;

  enum Setup : int {
    Ok = 0,
    UnsupportedScheme = 1,   // an IntScheme that does not run ModifiedEuler (not ported)
    UnsupportedTangent = 2,  // TanType != 0 (not ported)
    BadInput = 3,            // a value for which the model gives no finite response
  };

  // OpenSees' IntScheme values that run another integrator; every other value runs
  // ModifiedEuler (explicit_integrator's default).
  FEMORAX_HD static constexpr bool scheme_supported(int s) {
    return !(s == 0 || s == 2 || s == 3 || s == 4 || s == 5 || s == 6 || s == 7 || s == 8 || s == 9 || s == 45);
  }

  // 1 kPa in the unit of stress P_atm is given in: P_atm / 101.325, or the power of ten within 1.5 %
  // of it, for models that round P_atm (100 or 101 kPa: exactly 1, OpenSees' numbers; 1e5 Pa: 1000).
  static double stress_unit(double P_atm) {
    const double r = P_atm / 101.325;
    const double ten = std::pow(10.0, std::round(std::log10(r)));
    return std::fabs(r / ten - 1.0) < 0.015 ? ten : r;
  }

  // The constructor's members and initialize()'s Pmin, Presidual. OpenSees checks no value;
  // here a value with which the response is not finite (or not elastic-positive) is refused.
  FEMORAX_HD static int setup(const Input& in, Params& p) {
    p.loadStage = 1;
    p.IntScheme = in.IntScheme;
    p.TanType = in.TanType;
    p.JacoType = in.JacoType;
    p.substepVoidRatio = in.substepVoidRatio;
    p.unloadingAlpha = in.unloadingAlpha;
    p.G0 = in.G0;
    p.nu = in.nu;
    p.e_init = in.e_init;
    p.Mc = in.Mc;
    p.c = in.c;
    p.lambda_c = in.lambda_c;
    p.e0 = in.e0;
    p.ksi = in.ksi;
    p.P_atm = in.P_atm;
    p.m = in.m;
    p.h0 = in.h0;
    p.ch = in.ch;
    p.nb = in.nb;
    p.A0 = in.A0;
    p.nd = in.nd;
    p.z_max = in.z_max;
    p.cz = in.cz;
    p.massDen = in.Rho;
    p.kPa = in.scaleStressConstants && in.P_atm > 0 ? stress_unit(in.P_atm) : 1.0;
    p.per_kPa = 1.0 / p.kPa;
    p.TolF = in.TolF * p.kPa;
    p.TolR = in.TolR;
    p.cosTol = std::sqrt(in.TolF);
    p.smallStress = md::small * p.kPa;
    p.Pmin = 1.0e-4 * p.P_atm;
    p.Presidual = 1.0e-2 * p.P_atm;
    if (!scheme_supported(in.IntScheme)) return UnsupportedScheme;
    if (in.TanType != 0) return UnsupportedTangent;
    const double vals[] = {in.G0, in.nu, in.e_init, in.Mc, in.c, in.lambda_c, in.e0, in.ksi, in.P_atm,
                           in.m, in.h0, in.ch, in.nb, in.A0, in.nd, in.z_max, in.cz, in.Rho, in.TolF};
    for (double v : vals)
      if (!std::isfinite(v)) return BadInput;
    if (in.G0 <= 0 || in.P_atm <= 0 || in.nu <= -1.0 || in.nu >= 0.5 || in.c <= 0 || in.Mc <= 0 ||
        in.TolF <= 0 || in.Rho < 0 || in.e_init <= -1.0)
      return BadInput;
    return Ok;
  }

  // A new point (initialize()): zero strain, stress, back-stress, fabric; the moduli at
  // p = P_atm in the stage the material starts in (OpenSees: the static stage when the
  // material is made).
  FEMORAX_HD static void initial_state(const Params& p, Strided<double> s) {
    for (int k = 0; k < NSTATE; ++k) s[k] = 0.0;
    md::V6 mSig = md::zero6();
    mSig[0] = p.P_atm;
    mSig[1] = p.P_atm;
    mSig[2] = p.P_atm;
    double K, G;
    GetElasticModuli(p, mSig, p.loadStage, K, G);
    s[STATE::K] = K;
    s[STATE::G] = G;
    s[STATE::CEK] = K;
    s[STATE::CEG] = G;
    s[STATE::MC] = p.Mc;
    s[STATE::STAGE] = p.loadStage;
  }

  FEMORAX_HD static double density(const Params& p) { return p.massDen; }

  // The stiffness of a new material in the elastoplastic stage (OpenSees' initialize() under
  // its default stage): what SSPbrick's stabilization reads when OpenSees makes the element,
  // and what betaKinit damping uses.
  FEMORAX_HD static void initial_tangent(const Params& p, double (*D)[NSTRAIN]) {
    md::V6 mSig = md::zero6();
    mSig[0] = p.P_atm;
    mSig[1] = p.P_atm;
    mSig[2] = p.P_atm;
    double K, G;
    GetElasticModuli(p, mSig, 1, K, G);
    write_tangent(K, G, D);
  }

  // getTangent after commitState: the stiffness the committed step used.
  FEMORAX_HD static void committed_tangent(const Params& p, Strided<const double> committed, double (*D)[NSTRAIN]) {
    (void)p;
    write_tangent(committed[STATE::CEK], committed[STATE::CEG], D);
  }

  // The stable step's tangent (contracts.hpp): the elastic stiffness the next step starts
  // from, the stiffest response it can show. Stage 0: the constant elastic moduli G_ref,
  // K_ref (GetElasticModuli without the pressure factor); stage 1: commitState's K, G, which
  // are G_ref, K_ref times one factor (K / G is fixed by nu). Not an OpenSees function.
  FEMORAX_HD static void stability_tangent(const Params& p, Strided<const double> committed, double (*D)[NSTRAIN]) {
    const double s = stability_scale(p, committed);
    double R[NSTRAIN][NSTRAIN];
    stability_reference(p, R);
    for (int i = 0; i < NSTRAIN; ++i)
      for (int j = 0; j < NSTRAIN; ++j) D[i][j] = s * R[i][j];
  }
  FEMORAX_HD static void stability_reference(const Params& p, double (*D)[NSTRAIN]) {
    double K, G;
    GetElasticModuli(p, md::zero6(), 0, K, G);
    write_tangent(K, G, D);
  }
  FEMORAX_HD static double stability_scale(const Params& p, Strided<const double> committed) {
    if (p.loadStage == 0) return 1.0;
    double K, G;
    GetElasticModuli(p, md::zero6(), 0, K, G);
    return committed[STATE::G] / G;
  }

  // What a recorder reads after a commit: getStress (-mSigma, no update) and getStrain
  // (-mEpsilon) of the committed state.
  FEMORAX_HD static void recorded_stress(const Params& p, Strided<const double> committed, Strided<double> scratch,
                                         const double eps[NSTRAIN], double sig[NSTRAIN]) {
    (void)p;
    (void)scratch;
    (void)eps;
    for (int i = 0; i < NSTRAIN; ++i) sig[i] = -1.0 * committed[STATE::SIG + i];
  }
  FEMORAX_HD static void recorded_strain(const Params& p, Strided<const double> committed, const double eps[NSTRAIN],
                                         double out[NSTRAIN]) {
    (void)p;
    (void)eps;
    for (int i = 0; i < NSTRAIN; ++i) out[i] = -1.0 * committed[STATE::EPS + i];
  }

  // setTrialStrain(eps) + getStress() + getTangent(): sig and D at the trial strain, the
  // trial state written in full.
  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial,
                                const double eps[NSTRAIN], double sig[NSTRAIN], double (*D)[NSTRAIN]) {
    Point w(p, committed);
    if (w.predict(eps)) w.correct();
    w.finish(trial, sig, D);
  }

  // The same work split for the launch layer's compacted path (contracts.hpp, SplitMaterial):
  // predict finishes a point whose step is elastic (the elastic stage, or a trial stress
  // inside the yield surface) and returns false; otherwise it returns true and correct runs
  // the predictor again (cheap, and the same function, so the bits are update's) and the
  // plastic integration. The trial buffer of a point that predict sends on is complete only
  // after correct.
  template <class Ctx>
  FEMORAX_HD static bool predict(const Ctx& ctx, const Params& p, Strided<const double> committed,
                                 Strided<double> trial, const double eps[NSTRAIN], double sig[NSTRAIN],
                                 double (*D)[NSTRAIN]) {
    (void)ctx;
    Point w(p, committed);
    const bool plastic = w.predict(eps);
    if (!plastic) w.finish(trial, sig, D);
    return plastic;
  }
  template <class Ctx>
  FEMORAX_HD static void correct(const Ctx& ctx, const Params& p, Strided<const double> committed,
                                 Strided<double> trial, const double eps[NSTRAIN], double sig[NSTRAIN],
                                 double (*D)[NSTRAIN]) {
    (void)ctx;
    update(p, committed, trial, eps, sig, D);
  }

  // GetElasticModuli (all three of OpenSees' overloads compute the same): the stage is the
  // `flag` argument (OpenSees' static mElastFlag).
  FEMORAX_HD static void GetElasticModuli(const Params& p, const md::V6& sigma, int flag, double& K, double& G) {
    using namespace md;
    double pn = one3 * GetTrace(sigma);
    pn = (pn <= p.Pmin) ? p.Pmin : pn;
    if (flag == 0)
      G = p.G0 * p.P_atm * std::pow((2.97 - p.e_init), 2.0) / (1 + p.e_init);
    else
      G = p.G0 * p.P_atm * std::pow((2.97 - p.e_init), 2.0) / (1 + p.e_init) * std::sqrt(pn / p.P_atm);
    K = two3 * (1 + p.nu) / (1 - 2 * p.nu) * G;
  }

 private:
  FEMORAX_HD static void write_tangent(double K, double G, double (*D)[NSTRAIN]) {
    const md::M66 C = md::GetStiffness(K, G);
    for (int i = 0; i < NSTRAIN; ++i)
      for (int j = 0; j < NSTRAIN; ++j) D[i][j] = C.m[i][j];
  }

  // One update of one point: the committed values it starts from, the trial values it
  // computes, and OpenSees' functions as members (they read the material constants and this
  // point's m_Mc).
  struct Point {
    const Params& p;
    // The committed state (Cur...: mEpsilon_n, mSigma_n, ...), after Elastic2Plastic.
    md::V6 mEpsilon_n, mSigma_n, mAlpha_n, mAlpha_in_n, mFabric_n;
    double mK, mG, mCeK, mCeG, m_Mc;
    int stage_n;
    // The trial values (mEpsilon, mSigma, mAlpha, mAlpha_in, mFabric; the K, G of mCe).
    md::V6 mEpsilon, mSigma, mAlpha, mAlpha_in, mFabric;
    double CeK, CeG;
    // explicit_integrator's values from the predictor to the corrector.
    md::V6 dStrain, dSigma;

    FEMORAX_HD Point(const Params& pp, Strided<const double> c) : p(pp) {
      using namespace md;
      mEpsilon_n = load(c, STATE::EPS);
      mSigma_n = load(c, STATE::SIG);
      mAlpha_n = load(c, STATE::ALPHA);
      mAlpha_in_n = load(c, STATE::ALPHA_IN);
      mFabric_n = load(c, STATE::FABRIC);
      mK = c[STATE::K];
      mG = c[STATE::G];
      mCeK = c[STATE::CEK];
      mCeG = c[STATE::CEG];
      m_Mc = c[STATE::MC];
      stage_n = static_cast<int>(c[STATE::STAGE]);
    }

    // Elastic2Plastic (updateMaterialStage 1), on the committed state; mSigma == mSigma_n
    // after a commit.
    FEMORAX_HD void Elastic2Plastic() {
      using namespace md;
      if (GetTrace(mSigma_n) < 3.0 * p.Pmin) {  // OpenSees tests mSigma and mSigma_n: equal here
        mSigma_n = p.Pmin * I1();
        mAlpha_n = zero6();
        return;
      }
      double curM = kSqrt1_5 * GetNorm_Contr(GetDevPart(mSigma_n));
      const double pp = one3 * GetTrace(mSigma_n) + p.Presidual;
      curM = curM / pp;
      if (curM > m_Mc) m_Mc = 1.1 * curM;
    }

    // setTrialStrain and integrate() up to the plastic integration. Returns true when the
    // step needs it (explicit_integrator beyond its elastic check).
    FEMORAX_HD bool predict(const double eps[NSTRAIN]) {
      using namespace md;
      for (int i = 0; i < 6; ++i) mEpsilon[i] = -1.0 * eps[i];
      if (p.loadStage == 1 && stage_n != 1) Elastic2Plastic();

      // integrate(): alpha_in follows a reversal of the trial direction (the previous trial's mCe).
      V6 tmp = mEpsilon;
      tmp -= mEpsilon_n;
      const V6 trialDirection = DoubleDot4_2(GetStiffness(mCeK, mCeG), tmp);
      tmp = mAlpha_n;
      tmp -= mAlpha_in_n;
      if (DoubleDot2_2_Contr(tmp, trialDirection) < 0.0)
        mAlpha_in = mAlpha_n;
      else
        mAlpha_in = mAlpha_in_n;

      // Values a branch does not set keep the previous trial's in OpenSees: the committed ones.
      mAlpha = mAlpha_n;
      mFabric = mFabric_n;

      if (p.loadStage == 0) {
        elastic_integrator(mSigma_n, mEpsilon_n, mEpsilon, mSigma, mAlpha, CeK, CeG);
        return false;
      }
      return explicit_predict(mSigma_n, mEpsilon_n, mAlpha_n, mFabric_n, mEpsilon, mSigma, mAlpha, mFabric);
    }

    FEMORAX_HD void correct() {
      explicit_correct(mSigma_n, mEpsilon_n, mAlpha_n, mFabric_n, mAlpha_in, mEpsilon, mSigma, mAlpha, mFabric);
    }

    // The trial state (commitState's moduli of the new stress included), the stress and the
    // tangent (TanType 0: mCe), in the element's signs.
    FEMORAX_HD void finish(Strided<double> trial, double sig[NSTRAIN], double (*D)[NSTRAIN]) const {
      using namespace md;
      store(trial, STATE::EPS, mEpsilon);
      store(trial, STATE::SIG, mSigma);
      store(trial, STATE::ALPHA, mAlpha);
      store(trial, STATE::ALPHA_IN, mAlpha_in);
      store(trial, STATE::FABRIC, mFabric);
      double K, G;
      GetElasticModuli(p, mSigma, p.loadStage, K, G);
      trial[STATE::K] = K;
      trial[STATE::G] = G;
      trial[STATE::CEK] = CeK;
      trial[STATE::CEG] = CeG;
      trial[STATE::MC] = m_Mc;
      trial[STATE::STAGE] = p.loadStage;
      for (int i = 0; i < NSTRAIN; ++i) sig[i] = -1.0 * mSigma[i];
      write_tangent(CeK, CeG, D);
    }

    // --- OpenSees' functions --------------------------------------------------------

    FEMORAX_HD void elastic_integrator(const md::V6& CurStress, const md::V6& CurStrain, const md::V6& NextStrain,
                                       md::V6& NextStress, md::V6& NextAlpha, double& K, double& G) const {
      using namespace md;
      V6 dStrain0 = NextStrain;
      dStrain0 -= CurStrain;
      GetElasticModuli(p, CurStress, 0, K, G);
      const M66 aC = GetStiffness(K, G);
      NextStress = CurStress;
      NextStress += DoubleDot4_2(aC, dStrain0);
      const double pp = one3 * GetTrace(NextStress) + p.Presidual;
      if (pp > p.smallStress) NextAlpha = GetDevPart(NextStress) / pp;
    }

    // explicit_integrator up to its elastic check: true when the step is not elastic.
    FEMORAX_HD bool explicit_predict(const md::V6& CurStress, const md::V6& CurStrain, const md::V6& CurAlpha,
                                     const md::V6& CurFabric, const md::V6& NextStrain, md::V6& NextStress,
                                     md::V6& NextAlpha, md::V6& NextFabric) {
      using namespace md;
      CeK = mK;
      CeG = mG;
      dStrain = NextStrain;
      dStrain -= CurStrain;
      const M66 aC = GetStiffness(mK, mG);
      dSigma = DoubleDot4_2(aC, dStrain);
      NextStress = CurStress;
      NextStress += dSigma;
      const double f = GetF(NextStress, CurAlpha);
      const double pp = one3 * GetTrace(NextStress) + p.Presidual;
      const bool p_tr_pos = !(pp < p.Presidual);
      if (p_tr_pos && (f <= p.TolF)) {
        // A pure elastic loading or unloading.
        NextAlpha = CurAlpha;
        NextFabric = CurFabric;
        return false;
      }
      return true;
    }

    // The rest of explicit_integrator (exp_int = ModifiedEuler).
    FEMORAX_HD void explicit_correct(const md::V6& CurStress, const md::V6& CurStrain, const md::V6& CurAlpha,
                                     const md::V6& CurFabric, const md::V6& alpha_in, const md::V6& NextStrain,
                                     md::V6& NextStress, md::V6& NextAlpha, md::V6& NextFabric) const {
      using namespace md;
      const double G = mG, K = mK;
      const M66 aC = GetStiffness(K, G);
      const double fn = GetF(CurStress, CurAlpha);
      const double pn = one3 * GetTrace(CurStress) + p.Presidual;
      if (pn < p.Presidual) {
        // OpenSees: "p_n < 0, This should have not happened!"
        NextStress = p.Pmin * I1();
        NextAlpha = zero6();
        return;
      }
      if (fn > p.TolF) {
        // An illegal stress state (outside the yield surface): integrate from it.
        ModifiedEuler(CurStress, CurStrain, CurAlpha, CurFabric, alpha_in, NextStrain, NextStress, NextAlpha,
                      NextFabric, G, K);
      } else if (fn < -p.TolF) {
        // A transition from elastic to plastic.
        const double elasticRatio = IntersectionFactor(CurStress, CurStrain, NextStrain, CurAlpha, 0.0, 1.0);
        V6 dElasStrain = dStrain;
        dElasStrain *= elasticRatio;
        const V6 dSigmaE = DoubleDot4_2(aC, dElasStrain);
        ModifiedEuler(CurStress + dSigmaE, CurStrain + dElasStrain, CurAlpha, CurFabric, alpha_in, NextStrain,
                      NextStress, NextAlpha, NextFabric, G, K);
      } else if (std::fabs(fn) < p.TolF) {
        const double nrm = GetNorm_Contr(dSigma);
        if (DoubleDot2_2_Contr(GetNormalToYield(CurStress, CurAlpha), dSigma) / (nrm == 0 ? 1.0 : nrm) >
            (-p.cosTol)) {
          // A pure plastic step.
          ModifiedEuler(CurStress, CurStrain, CurAlpha, CurFabric, alpha_in, NextStrain, NextStress, NextAlpha,
                        NextFabric, G, K);
        } else {
          // An elastic unloading followed by plastic loading.
          const double elasticRatio = IntersectionFactor_Unloading(CurStress, CurStrain, NextStrain, CurAlpha);
          V6 dElasStrain = dStrain;
          dElasStrain *= elasticRatio;
          const V6 dSigmaE = DoubleDot4_2(aC, dElasStrain);
          ModifiedEuler(CurStress + dSigmaE, CurStrain + dElasStrain, CurAlpha, CurFabric, alpha_in, NextStrain,
                        NextStress, NextAlpha, NextFabric, G, K);
        }
      }
      // |fn| == TolF exactly: OpenSees sets nothing more (NextStress is the trial stress).
    }

    FEMORAX_HD void ModifiedEuler(const md::V6& CurStress, const md::V6& CurStrain, const md::V6& CurAlpha,
                                  const md::V6& CurFabric, const md::V6& alpha_in, const md::V6& NextStrain,
                                  md::V6& NextStress, md::V6& NextAlpha, md::V6& NextFabric, double G,
                                  double K) const {
      using namespace md;
      double dVolStrain;
      V6 n, d, b, R, dDevStrain, r, dStrainM, tmp0, tmp1, tmp2, tmp3;
      double Cos3Theta, h, psi, alphaBtheta, alphaDtheta, b0, A, B, C, D, pp, Kp;
      double T = 0.0, dT = 1.0;
      const double dT_min = 1e-6, TolE = 1e-4;
      V6 nStress, nAlpha, nFabric;
      V6 dSigma1, dSigma2, dAlpha1, dAlpha2, dFabric1, dFabric2;
      double temp4, curStepError, q = 1.0;
      double NextDGamma = 0.0, NextVoidRatio;
      const V6 mI1 = I1();

      dStrainM = NextStrain;
      dStrainM -= CurStrain;

      NextStress = CurStress;
      NextAlpha = CurAlpha;
      NextFabric = CurFabric;

      pp = one3 * GetTrace(NextStress) + p.Presidual;
      if (pp < p.Pmin + p.Presidual) {
        // OpenSees: "I have a problem (p < 0) - This should not happen!!!"
        NextStress = GetDevPart(NextStress) + p.Pmin * mI1;
        pp = p.Pmin;
      }

      // Bounded: T advances by at least dT_min in every pass whose dT is dT_min, and a pass
      // that does not advance T shrinks dT towards dT_min (or returns there).
      while (T < 1.0) {
        if (p.substepVoidRatio == 0) {
          // OpenSees: NextStrain + T * (NextStrain - CurStrain).
          tmp0 = dStrainM;
          tmp0 *= T;
          tmp0 += NextStrain;
        } else {
          tmp0 = dStrainM;
          tmp0 *= T;
          tmp0 += CurStrain;
        }
        NextVoidRatio = p.e_init - (1 + p.e_init) * GetTrace(tmp0);

        dVolStrain = dT * GetTrace(dStrainM);
        dDevStrain = dT * GetDevPart(dStrainM);

        // Calc Delta 1
        pp = one3 * GetTrace(NextStress) + p.Presidual;
        GetStateDependent(NextStress, NextAlpha, NextFabric, NextVoidRatio, alpha_in, n, d, b, Cos3Theta, h, psi,
                          alphaBtheta, alphaDtheta, b0, A, D, B, C, R);
        r = GetDevPart(NextStress);
        r /= pp;
        Kp = two3 * pp * h * DoubleDot2_2_Contr(b, n);
        temp4 = (Kp + 2.0 * G * (B - C * GetTrace(SingleDot(n, SingleDot(n, n)))) - K * D * DoubleDot2_2_Contr(n, r));

        if (std::fabs(temp4) < p.smallStress) {
          // Neutral loading
          dSigma1 = zero6();
          dAlpha1 = zero6();
          dFabric1 = zero6();
        } else {
          NextDGamma =
              (2.0 * G * DoubleDot2_2_Mixed(n, dDevStrain) - K * dVolStrain * DoubleDot2_2_Contr(n, r)) /
              temp4;
          if (NextDGamma < -small) {
            // OpenSees: "dGamma cannot be negative! ... Setting dGamma = 0."
            NextDGamma = 0.0;
            dSigma1 = 2.0 * G * ToContraviant(dDevStrain) + K * dVolStrain * mI1;
            dAlpha1 = unloading_alpha(NextStress, NextStress + dSigma1);
            dFabric1 = zero6();
          } else {
            tmp0 = mI1;
            tmp0 *= (K * dVolStrain);
            tmp1 = n;
            tmp1 *= B;
            tmp2 = mI1;
            tmp2 *= (-1.0 / 3.0);
            tmp2 += SingleDot(n, n);
            tmp2 *= C;
            tmp1 -= tmp2;
            tmp1 *= (2.0 * G);
            tmp3 = mI1;
            tmp3 *= (K * D);
            tmp1 += tmp3;
            tmp1 *= (-Macauley(NextDGamma));
            dSigma1 = ToContraviant(dDevStrain);
            dSigma1 *= (2.0 * G);
            dSigma1 += tmp0;
            dSigma1 += tmp1;

            dAlpha1 = b;
            dAlpha1 *= (Macauley(NextDGamma) * two3 * h);
            dFabric1 = n;
            dFabric1 *= p.z_max;
            dFabric1 += NextFabric;
            dFabric1 *= -1.0 * Macauley(NextDGamma) * p.cz * Macauley(-1.0 * D);
          }
        }

        // Calc Delta 2
        tmp0 = NextStress;
        tmp0 += dSigma1;  // NextStress + dSigma1
        pp = one3 * GetTrace(tmp0) + p.Presidual;
        if (pp < p.Presidual) {
          if (dT == dT_min) return;
          dT = std::fmax(0.1 * dT, dT_min);
          continue;
        }
        tmp1 = zero6();
        tmp1 += NextAlpha;
        tmp1 += dAlpha1;  // NextAlpha + dAlpha1
        tmp2 = zero6();
        tmp2 += NextFabric;
        tmp2 += dFabric1;  // NextFabric + dFabric1
        if (p.substepVoidRatio != 0) NextVoidRatio -= (1 + p.e_init) * dVolStrain;  // at T + dT
        GetStateDependent(tmp0, tmp1, tmp2, NextVoidRatio, alpha_in, n, d, b, Cos3Theta, h, psi, alphaBtheta,
                          alphaDtheta, b0, A, D, B, C, R);
        r = GetDevPart(tmp0);
        r /= pp;
        Kp = two3 * pp * h * DoubleDot2_2_Contr(b, n);
        temp4 = (Kp + 2.0 * G * (B - C * GetTrace(SingleDot(n, SingleDot(n, n)))) - K * D * DoubleDot2_2_Contr(n, r));

        if (std::fabs(temp4) < p.smallStress) {
          // Neutral loading
          dSigma2 = zero6();
          dAlpha2 = zero6();
          dFabric2 = zero6();
        } else {
          NextDGamma =
              (2.0 * G * DoubleDot2_2_Mixed(n, dDevStrain) - K * dVolStrain * DoubleDot2_2_Contr(n, r)) /
              temp4;
          if (NextDGamma < 0.0) {
            NextDGamma = 0.0;
            dSigma2 = 2.0 * G * ToContraviant(dDevStrain) + K * dVolStrain * mI1;
            dAlpha2 = unloading_alpha(NextStress, NextStress + dSigma2);
            dFabric2 = zero6();
          } else {
            tmp0 = mI1;
            tmp0 *= (K * dVolStrain);
            tmp1 = n;
            tmp1 *= B;
            tmp2 = mI1;
            tmp2 *= (-1.0 / 3.0);
            tmp2 += SingleDot(n, n);
            tmp2 *= C;
            tmp1 -= tmp2;
            tmp1 *= (2.0 * G);
            tmp3 = mI1;
            tmp3 *= (K * D);
            tmp1 += tmp3;
            tmp1 *= (-Macauley(NextDGamma));
            dSigma2 = ToContraviant(dDevStrain);
            dSigma2 *= (2.0 * G);
            dSigma2 += tmp0;
            dSigma2 += tmp1;

            dAlpha2 = b;
            dAlpha2 *= (Macauley(NextDGamma) * two3 * h);
            dFabric2 = n;
            dFabric2 *= p.z_max;
            dFabric2 += NextFabric;
            dFabric2 += dFabric1;
            dFabric2 *= (-1.0 * Macauley(NextDGamma) * p.cz * Macauley(-1.0 * D));
          }
        }

        nStress = dSigma1;
        nStress += dSigma2;
        nStress *= 0.5;
        nStress += NextStress;
        nFabric = dFabric1;
        nFabric += dFabric2;
        nFabric *= 0.5;
        nFabric += NextFabric;
        nAlpha = dAlpha1;
        nAlpha += dAlpha2;
        nAlpha *= 0.5;
        nAlpha += NextAlpha;

        pp = one3 * GetTrace(nStress) + p.Presidual;
        if (pp < p.Presidual) {
          if (dT == dT_min) return;
          dT = std::fmax(0.1 * dT, dT_min);
          continue;
        }

        const double stressNorm = GetNorm_Contr(NextStress);
        tmp0 = dSigma2;
        tmp0 -= dSigma1;
        if (stressNorm < 0.5 * p.kPa)
          curStepError = GetNorm_Contr(tmp0) * p.per_kPa;  // OpenSees: the error's own size, in kPa
        else
          curStepError = GetNorm_Contr(tmp0) / (2 * stressNorm);

        if (curStepError > TolE) {
          // An unsuccessful increment.
          q = std::fmax(0.8 * std::sqrt(TolE / curStepError), 0.1);
          if (dT == dT_min) {
            NextStress = nStress;
            const double eta = kSqrt13_5 * GetNorm_Contr(GetDevPart(NextStress)) / GetTrace(NextStress);
            if (eta > m_Mc) NextStress = one3 * GetTrace(NextStress) * mI1 + m_Mc / eta * GetDevPart(NextStress);
            NextAlpha = CurAlpha + 3.0 * (GetDevPart(NextStress) / GetTrace(NextStress) -
                                          GetDevPart(CurStress) / GetTrace(CurStress));
            T += dT;
          }
          dT = std::fmax(q * dT, dT_min);
        } else {
          // A successful increment.
          NextStress = nStress;
          NextAlpha = nAlpha;
          NextFabric = nFabric;
          Stress_Correction(CurStress, CurAlpha, CurFabric, alpha_in, NextStress, NextAlpha, NextFabric, NextVoidRatio,
                            G, K);
          T += dT;
          q = std::fmax(0.8 * std::sqrt(TolE / curStepError), 0.5);
          dT = std::fmax(q * dT, dT_min);
          dT = std::fmin(dT, 1 - T);
        }
      }
    }

    // The change of alpha over an elastic sub-step (a negative plastic multiplier) from the
    // stress sigma to sigma1. OpenSees: 3 (dev(sigma1) / tr(sigma1) - dev(sigma) / tr(sigma)),
    // a stress ratio without Presidual: near p = 0 it grows without bound (alpha of 20 and
    // more, a stress far outside the yield surface that Stress_Correction cannot bring back,
    // and the next steps start from an illegal state). FemoraX (unloadingAlpha 1): the
    // yield function's ratio, dev / (p + Presidual), for which f(sigma1, alpha + dAlpha) =
    // (p1 + Presidual) / (p + Presidual) f(sigma, alpha): a stress on the surface stays on it.
    FEMORAX_HD md::V6 unloading_alpha(const md::V6& sigma, const md::V6& sigma1) const {
      using namespace md;
      if (p.unloadingAlpha == 0)
        return 3.0 * (GetDevPart(sigma1) / GetTrace(sigma1) - GetDevPart(sigma) / GetTrace(sigma));
      return GetDevPart(sigma1) / (one3 * GetTrace(sigma1) + p.Presidual) -
             GetDevPart(sigma) / (one3 * GetTrace(sigma) + p.Presidual);
    }

    // Stress_Correction (mStressCorrectionInUse is always true: Femora does not change it).
    // The elastic strain and the tangent it also computes are not kept.
    FEMORAX_HD void Stress_Correction(const md::V6& CurStress, const md::V6& CurAlpha, const md::V6& CurFabric,
                                      const md::V6& alpha_in, md::V6& NextStress, md::V6& NextAlpha,
                                      md::V6& NextFabric, double NextVoidRatio, double G, double K) const {
      using namespace md;
      V6 n, d, b, R, devStress, dSigmaP, aBar, r, dfrOverdSigma, dfrOverdAlpha;
      double Cos3Theta, h, psi, alphaBtheta, alphaDtheta, b0, A, B, C, D, pp, fr, lambda;
      const int maxIter = 50;
      const V6 mI1 = I1();

      pp = one3 * GetTrace(NextStress) + p.Presidual;
      if (pp < p.Pmin + p.Presidual) {
        // p < 0 (OpenSees' Newton correction here is behind `if (false)`).
        pp = p.Pmin + p.Presidual;
        NextStress = pp * mI1;
        NextAlpha = zero6();
        return;
      }
      fr = GetF(NextStress, NextAlpha);
      if (std::fabs(fr) < p.TolF) return;  // inside the yield surface

      V6 nStress = NextStress;
      V6 nAlpha = NextAlpha;
      for (int i = 1; i <= maxIter; i++) {
        devStress = GetDevPart(nStress);
        const M66 aC = GetStiffness(K, G);
        GetStateDependent(nStress, nAlpha, NextFabric, NextVoidRatio, alpha_in, n, d, b, Cos3Theta, h, psi,
                          alphaBtheta, alphaDtheta, b0, A, D, B, C, R);
        dSigmaP = DoubleDot4_2(aC, ToCovariant(R));
        aBar = two3 * h * b;
        r = devStress / pp;
        dfrOverdSigma = n - one3 * DoubleDot2_2_Contr(n, r) * mI1;
        dfrOverdAlpha = -pp * n;
        lambda = fr / (DoubleDot2_2_Contr(dfrOverdSigma, dSigmaP) - DoubleDot2_2_Contr(dfrOverdAlpha, aBar));

        if (std::fabs(GetF(nStress - lambda * dSigmaP, nAlpha + lambda * aBar)) < std::fabs(fr)) {
          nStress -= lambda * dSigmaP;
          nAlpha += lambda * aBar;
        } else {
          lambda = fr / DoubleDot2_2_Contr(dfrOverdSigma, dfrOverdSigma);
          if (std::fabs(GetF(nStress - lambda * dfrOverdSigma, nAlpha)) < std::fabs(fr))
            nStress -= lambda * dfrOverdSigma;
          else
            return;  // OpenSees: "Couldn't decrease the yield function."
        }

        fr = GetF(nStress, nAlpha);
        if (std::fabs(fr) < p.TolF) {
          NextStress = nStress;
          NextAlpha = nAlpha;
          break;
        }

        if (i == maxIter) {
          // Still outside: bisect the step's stress increment, or go back to the step's start.
          if (GetF(CurStress, NextAlpha) < p.TolF) {
            const V6 dSigmaB = NextStress - CurStress;
            double alpha_up = 1.0;
            double alpha_mid = 0.5;
            double alpha_down = 0.0;
            double fr_old = GetF(CurStress + alpha_mid * dSigmaB, NextAlpha);
            for (int jj = 0; jj < maxIter; jj++) {
              if (fr_old < 0.0) {
                alpha_down = alpha_mid;
                alpha_mid = 0.5 * (alpha_up + alpha_mid);
              } else {
                alpha_up = alpha_mid;
                alpha_mid = 0.5 * (alpha_down + alpha_mid);
              }
              fr_old = GetF(CurStress + alpha_mid * dSigmaB, NextAlpha);
              if (std::fabs(fr_old) < p.TolF) {
                NextStress = CurStress + alpha_mid * dSigmaB;
                break;
              }
            }
          } else {
            NextStress = CurStress;
            NextAlpha = CurAlpha;
            NextFabric = CurFabric;
          }
        }
        pp = one3 * GetTrace(NextStress) + p.Presidual;
      }
    }

    FEMORAX_HD double IntersectionFactor(const md::V6& CurStress, const md::V6& CurStrain, const md::V6& NextStrain,
                                         const md::V6& CurAlpha, double a0, double a1) const {
      using namespace md;
      double a = a0;
      double G, K, f, f0, f1;
      const V6 strainInc = NextStrain - CurStrain;

      GetElasticModuli(p, CurStress, 1, K, G);
      const V6 dSigma0 = a0 * DoubleDot4_2(GetStiffness(K, G), strainInc);
      f0 = GetF(CurStress + dSigma0, CurAlpha);

      GetElasticModuli(p, CurStress, 1, K, G);
      const V6 dSigma1 = a1 * DoubleDot4_2(GetStiffness(K, G), strainInc);
      f1 = GetF(CurStress + dSigma1, CurAlpha);

      for (int i = 1; i <= 10; i++) {
        a = a1 - f1 * (a1 - a0) / (f1 - f0);
        const V6 dSigmaI = a * DoubleDot4_2(GetStiffness(K, G), strainInc);
        f = GetF(CurStress + dSigmaI, CurAlpha);
        if (std::fabs(f) < p.TolF) break;
        if (f * f0 < 0) {
          a1 = a;
          f1 = f;
        } else {
          f1 = f1 * f0 / (f0 + f);
          a0 = a;
          f0 = f;
        }
        if (i == 10) {
          a = 0;  // OpenSees: "Didn't find alpha!"
          break;
        }
      }
      if (a > 1 - small) a = 1.0;
      if (a < small) a = 0.0;
      return a;
    }

    FEMORAX_HD double IntersectionFactor_Unloading(const md::V6& CurStress, const md::V6& CurStrain,
                                                   const md::V6& NextStrain, const md::V6& CurAlpha) const {
      using namespace md;
      double a = 0.0, a0 = 0.0, a1 = 1.0, da;
      double G, K, f;
      const int nSub = 20;
      const V6 strainInc = NextStrain - CurStrain;

      GetElasticModuli(p, CurStress, 1, K, G);
      const V6 dSigmaU = DoubleDot4_2(GetStiffness(K, G), strainInc);

      for (int i = 1; i < nSub; i++) {
        da = (a1 - a0) / 2.0;
        a = a1 - da;
        f = GetF(CurStress + a * dSigmaU, CurAlpha);
        if (f > p.TolF) {
          a1 = a;
        } else if (f < -p.TolF) {
          a0 = a;
          break;
        } else {
          return a;
        }
      }
      return IntersectionFactor(CurStress, CurStrain, NextStrain, CurAlpha, a0, a1);
    }

    // Manzari's yield function.
    FEMORAX_HD double GetF(const md::V6& nStress, const md::V6& nAlpha) const {
      using namespace md;
      V6 s = GetDevPart(nStress);
      const double pp = one3 * GetTrace(nStress) + p.Presidual;
      s -= pp * nAlpha;
      return GetNorm_Contr(s) - root23 * p.m * pp;
    }

    FEMORAX_HD double GetPSI(double e, double pp) const {
      return e - (p.e0 - p.lambda_c * std::pow((pp / p.P_atm), p.ksi));
    }

    // cos(3 theta)
    FEMORAX_HD static double GetLodeAngle(const md::V6& n) {
      using namespace md;
      double Cos3Theta = kSqrt6 * GetTrace(SingleDot(n, SingleDot(n, n)));
      Cos3Theta = Cos3Theta > 1 ? 1 : Cos3Theta;
      Cos3Theta = Cos3Theta < -1 ? -1 : Cos3Theta;
      return Cos3Theta;
    }

    FEMORAX_HD md::V6 GetNormalToYield(const md::V6& stress, const md::V6& alpha) const {
      using namespace md;
      const double pp = one3 * GetTrace(stress) + p.Presidual;
      V6 n;
      if (std::fabs(pp) < p.smallStress) {
        n = zero6();
      } else {
        n = alpha;
        n *= (-pp);
        n += GetDevPart(stress);
        double normN = GetNorm_Contr(n);
        normN = (normN < p.smallStress) ? 1.0 : normN;
        n /= normN;
      }
      return n;
    }

    FEMORAX_HD void GetStateDependent(const md::V6& stress, const md::V6& alpha, const md::V6& fabric, double e,
                                      const md::V6& alpha_in, md::V6& n, md::V6& d, md::V6& b, double& cos3Theta,
                                      double& h, double& psi, double& alphaBtheta, double& alphaDtheta, double& b0,
                                      double& A, double& D, double& B, double& C, md::V6& R) const {
      using namespace md;
      V6 tmp0, tmp1;
      double D_factor = 1.0;
      double pp = one3 * GetTrace(stress) + p.Presidual;
      pp = (pp < p.smallStress) ? p.smallStress : pp;

      n = GetNormalToYield(stress, alpha);

      tmp0 = alpha;
      tmp0 -= alpha_in;
      const double AlphaAlphaInDotN = DoubleDot2_2_Contr(tmp0, n);

      psi = GetPSI(e, pp);
      cos3Theta = GetLodeAngle(n);
      alphaBtheta = g(cos3Theta, p.c) * m_Mc * std::exp(-1.0 * p.nb * psi) - p.m;
      alphaDtheta = g(cos3Theta, p.c) * m_Mc * std::exp(p.nd * psi) - p.m;
      b0 = p.G0 * p.h0 * (1.0 - p.ch * e) / std::sqrt(pp / p.P_atm);

      d = n;
      d *= (root23 * alphaDtheta);
      d -= alpha;
      b = n;
      b *= (root23 * alphaBtheta);
      b -= alpha;

      if (std::fabs(AlphaAlphaInDotN) < small)
        h = 1.0e10;
      else
        h = b0 / AlphaAlphaInDotN;

      A = p.A0 * (1 + Macauley(DoubleDot2_2_Contr(fabric, n)));
      D = A * DoubleDot2_2_Contr(d, n);

      // Limits D at small p (the constants are for p in kPa).
      if (pp < 0.05 * p.P_atm)
        D_factor = 1.0 / (1.0 + (std::exp(7.6349 - 7.2713 * (pp * p.per_kPa))));
      else
        D_factor = 1.0;
      D *= D_factor;

      B = 1.0 + 1.5 * (1 - p.c) / p.c * g(cos3Theta, p.c) * cos3Theta;
      C = 3.0 * kSqrt1_5 * (1 - p.c) / p.c * g(cos3Theta, p.c);

      R = n;
      R *= B;
      tmp0 = I1();
      tmp0 *= (-1.0 * one3);
      tmp0 += SingleDot(n, n);
      tmp0 *= C;
      tmp1 = I1();
      tmp1 *= (one3 * D);
      R -= tmp0;
      R += tmp1;
    }
  };
};

}  // namespace femorax
