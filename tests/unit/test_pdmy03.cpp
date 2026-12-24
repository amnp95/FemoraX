// PressureDependMultiYield03 properties that need no reference data: the contract, the state
// size per point, setup (errors, resets, the friction slope of each mType), the elastic stage,
// update as a pure function of the committed state (what makes commit a buffer swap and revert
// free), the stability tangent, the tangent against finite differences, objectivity, step-size
// convergence, closed forms in undrained simple shear, and the contraction factor C of
// Khosravifar, Elgamal, Lu and Li (2018). The comparison with OpenSees is
// test_pdmy03_reference.cpp.

#include "physics/materials/pressure_depend_multi_yield03.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace {

using P20 = femorax::PressureDependMultiYield03<20>;
using P40 = femorax::PressureDependMultiYield03<40>;
constexpr int N = 6;
constexpr double kPi = 3.14159265358979;  // the port's (and OpenSees') pi

static_assert(femorax::Material<P20>);
static_assert(femorax::Material<P40>);
static_assert(femorax::SplitMaterial<P20>);
static_assert(femorax::ScaledStability<P20>);
static_assert(P20::KIND == femorax::MaterialKind::NDMaterial3D);
static_assert(P20::NSTATE == 77 + 6 * 20 + 1);
static_assert(P40::NSTATE == 77 + 6 * 40 + 1);
static_assert(P20::TANGENT == femorax::TangentSymmetry::SymmetricPositiveSemidefinite);
static_assert(std::is_trivially_copyable_v<P20::Params>);

double bulk(double G, double nu) { return 2.0 * G * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu)); }

// A loose sand (the reference driver's loose_tc): triaxial-compression slope.
P20::Input loose_sand() {
  P20::Input in{};
  in.rho = 1.9;
  in.refShearModul = 7.0e4;
  in.refBulkModul = bulk(7.0e4, 0.33);
  in.frictionAng = 30.0;
  in.peakShearStra = 0.1;
  in.refPress = 101.0;
  in.pressDependCoe = 0.5;
  in.phaseTransformAng = 26.0;
  in.mType = 0;
  in.ca = 0.087;
  in.cb = 3.0;
  in.cc = 0.2;
  in.cd = 16.0;
  in.ce = 2.0;
  in.da = 0.18;
  in.db = 3.0;
  in.dc = -0.2;
  return in;
}

template <class M>
typename M::Params params(const typename M::Input& in, int stage = 0) {
  typename M::Params p{};
  EXPECT_EQ(M::setup(in, p), M::Ok);
  p.loadStage = stage;
  return p;
}

// A point's committed and trial buffers (stride 1); go() updates and commits.
template <class M>
struct Point {
  typename M::Params p;
  std::vector<double> C, T;
  double sig[N] = {}, D[N][N] = {};
  explicit Point(const typename M::Params& p_) : p(p_), C(M::NSTATE), T(M::NSTATE) {
    M::initial_state(p, c());
    M::initial_state(p, t());
  }
  femorax::Strided<double> c() { return {C.data(), 1}; }
  femorax::Strided<const double> cc() const { return {C.data(), 1}; }
  femorax::Strided<double> t() { return {T.data(), 1}; }
  void trial(const double* eps) { M::update(p, cc(), t(), eps, sig, D); }
  void go(const double* eps) {
    trial(eps);
    std::swap(C, T);
  }
};

// Isotropic consolidation in the elastic stage to the mean stress -p0, then the switch.
template <class M>
void consolidate(Point<M>& pt, double p0, double eps[N]) {
  const double e = -p0 / (3.0 * pt.p.refBulkModulus);
  for (int k = 1; k <= 5; ++k) {
    double s[N] = {e * k / 5.0, e * k / 5.0, e * k / 5.0, 0, 0, 0};
    pt.p.loadStage = 0;
    pt.go(s);
  }
  for (int i = 0; i < N; ++i) eps[i] = (i < 3) ? e : 0.0;
  pt.p.loadStage = 1;
  pt.go(eps);  // the switch: elast2Plast at the committed stress
}

double max_abs_diff(const double* a, const double* b, int n) {
  double m = 0.0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m;
}
double max_abs(const double* a, int n) {
  double m = 0.0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::abs(a[i]));
  return m;
}

// The elastic tangent with factor f (OpenSees' getTangent in the elastic case).
void elastic(double G, double K, double D[N][N]) {
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
      D[i][j] = 0.0;
      if (i == j) D[i][j] += G;
      if (i < 3 && j < 3 && i == j) D[i][j] += G;
      if (i < 3 && j < 3) D[i][j] += K - 2.0 * G / 3.0;
    }
}

TEST(PressureDependMultiYield03, StateSizePerPoint) {
  const double kb20 = 2.0 * P20::NSTATE * 8 / 1024.0, kb40 = 2.0 * P40::NSTATE * 8 / 1024.0;
  std::printf("[ PDMY03 state per Gauss point: NS 20: %d doubles x 2 = %.2f KiB; NS 40: %d x 2 = %.2f KiB ]\n",
              P20::NSTATE, kb20, P40::NSTATE, kb40);
  std::printf("[ Params: NS 20 %zu bytes, NS 40 %zu bytes ]\n", sizeof(P20::Params), sizeof(P40::Params));
  EXPECT_EQ(P20::NSTATE, 198);
  EXPECT_EQ(P40::NSTATE, 318);
}

TEST(PressureDependMultiYield03, SetupChecksInputAndResetsAsOpenSees) {
  P20::Params p{};
  auto in = loose_sand();
  ASSERT_EQ(P20::setup(in, p), P20::Ok);
  EXPECT_EQ(p.numOfSurfaces, 20);
  EXPECT_EQ(p.loadStage, 0);
  EXPECT_EQ(p.tangentFromUpdated, 0);
  EXPECT_EQ(p.refPressure, -101.0);  // compression negative, as OpenSees stores it
  EXPECT_EQ(p.size[0], 0.0);
  EXPECT_EQ(p.modulus[20], 0.0);  // the outermost surface is perfectly plastic
  for (int i = 1; i < 20; ++i) {
    EXPECT_GT(p.size[i + 1], p.size[i]);
    EXPECT_GT(p.modulus[i], 0.0);
  }
  // PressureDependMultiYield03's fixed constants.
  EXPECT_EQ(p.einit, 0.6);
  EXPECT_EQ(p.volLimit1, 0.9);
  EXPECT_EQ(p.volLimit2, 0.02);
  EXPECT_EQ(p.volLimit3, 0.7);
  EXPECT_EQ(p.contractParam4, 16.0);
  EXPECT_EQ(p.contractParam5, 2.0);

  // OpenSees' fatal checks.
  auto bad = [&](auto change) {
    auto b = loose_sand();
    change(b);
    P20::Params q{};
    return P20::setup(b, q);
  };
  EXPECT_EQ(bad([](auto& b) { b.refShearModul = 0; }), P20::BadInput);
  EXPECT_EQ(bad([](auto& b) { b.refBulkModul = -1; }), P20::BadInput);
  EXPECT_EQ(bad([](auto& b) { b.frictionAng = 0; }), P20::BadInput);
  EXPECT_EQ(bad([](auto& b) { b.frictionAng = 90; }), P20::BadInput);
  EXPECT_EQ(bad([](auto& b) { b.phaseTransformAng = 0; }), P20::BadInput);
  EXPECT_EQ(bad([](auto& b) { b.peakShearStra = 0; }), P20::BadInput);
  EXPECT_EQ(bad([](auto& b) { b.refPress = 0; }), P20::BadInput);
  EXPECT_EQ(bad([](auto& b) { b.rho = -1; }), P20::BadInput);
  // OpenSees' resets with a warning.
  in = loose_sand();
  in.cohesi = -1.0;
  in.pressDependCoe = -1.0;
  in.numberOfYieldSurf = 0;
  ASSERT_EQ(P20::setup(in, p), P20::Ok);
  EXPECT_EQ(p.cohesion, 0.3);
  EXPECT_EQ(p.pressDependCoeff, 0.5);
  EXPECT_EQ(p.numOfSurfaces, 10);
  // The bucket.
  in = loose_sand();
  in.numberOfYieldSurf = 30;
  EXPECT_EQ(P20::setup(in, p), P20::TooManySurfaces);
  P40::Params q{};
  EXPECT_EQ(P40::setup(in, q), P40::Ok);
  // User surfaces.
  const double one[] = {1e-4, 0.9};
  in = loose_sand();
  in.numberOfYieldSurf = 1;
  in.gredu = one;
  EXPECT_EQ(P20::setup(in, p), P20::TooFewPairs);
  const double too_strong[] = {1e-4, 0.9, 1e-2, 0.5};  // implies sin(phi) > 1
  in.numberOfYieldSurf = 2;
  in.gredu = too_strong;
  EXPECT_EQ(P20::setup(in, p), P20::InvalidFrictionAngle);
  const double softening[] = {1e-5, 0.99, 1e-4, 0.9, 2e-4, 0.3, 1e-2, 0.2};  // stress falls: modulus < 0
  in.numberOfYieldSurf = 4;
  in.gredu = softening;
  EXPECT_EQ(P20::setup(in, p), P20::NegativeModulus);
}

// The friction slope Mnys and the phase-transformation ratio by mType (setUpSurfaces):
// triaxial compression 6 sin / (3 - sin), extension 6 sin / (3 + sin), direct shear
// sqrt(3) sin. The outermost surface's size is Mnys (it is the surface at the peak shear
// stress, ratio 3 tau_oct / (sqrt(2) p) = Mnys). PTAng above the friction angle is kept for
// automatic surfaces (OpenSees' reset is commented out), reset for user surfaces.
TEST(PressureDependMultiYield03, MTypeSetsTheFrictionSlope) {
  for (int mType : {0, 1, 2, 7}) {
    auto in = loose_sand();
    in.mType = mType;
    const auto p = params<P20>(in);
    const double s = std::sin(30.0 * kPi / 180.), spt = std::sin(26.0 * kPi / 180.);
    double M = 6. * s / (3. - s), Mpt = 6. * spt / (3. - spt);
    if (mType == 1) M = 6. * s / (3. + s), Mpt = 6. * spt / (3. + spt);
    if (mType == 2) M = std::sqrt(3.) * s, Mpt = std::sqrt(3.) * spt;
    EXPECT_NEAR(p.size[20], M, 1e-14 * M) << "mType " << mType;
    EXPECT_EQ(p.stressRatioPT, Mpt) << "mType " << mType;
    EXPECT_EQ(p.residualPress, std::max(2 * 1.73 / M, 1e-4 * 101.0)) << "mType " << mType;
  }
  auto in = loose_sand();
  in.phaseTransformAng = 35.0;  // above the friction angle
  auto p = params<P20>(in);
  EXPECT_EQ(p.phaseTransfAngle, 35.0);
  const double s35 = std::sin(35.0 * kPi / 180.);
  EXPECT_EQ(p.stressRatioPT, 6. * s35 / (3. - s35));
  EXPECT_EQ(p.strainPTOcta, 0.0);  // no surface pair brackets it (OpenSees: uninitialized)
  // User surfaces: mType does not enter; PTAng above the backbone's friction angle reset.
  const double pairs[] = {1e-5, 0.98, 1e-4, 0.85, 1e-3, 0.35, 1e-2, 0.05};
  in.numberOfYieldSurf = 4;
  in.gredu = pairs;
  in.mType = 0;
  const auto u0 = params<P20>(in);
  in.mType = 2;
  const auto u2 = params<P20>(in);
  for (int i = 0; i <= 20; ++i) {
    EXPECT_EQ(u0.size[i], u2.size[i]);
    EXPECT_EQ(u0.modulus[i], u2.modulus[i]);
  }
  EXPECT_LT(u0.phaseTransfAngle, 35.0);
  EXPECT_EQ(u0.phaseTransfAngle, u0.frictionAngle);
}

TEST(PressureDependMultiYield03, ElasticStageIsLinearWithTheReferenceModuli) {
  auto p = params<P20>(loose_sand());
  Point<P20> pt(p);
  double D0[N][N];
  P20::initial_tangent(p, D0);
  const double eps[N] = {-1e-4, 2e-5, -3e-5, 4e-5, -1e-5, 6e-5};
  pt.go(eps);
  for (int i = 0; i < N; ++i) {
    double want = 0.0;
    for (int j = 0; j < N; ++j) want += D0[i][j] * eps[j];
    EXPECT_NEAR(pt.sig[i], want, 1e-12 * max_abs(pt.sig, N));
    for (int j = 0; j < N; ++j) EXPECT_EQ(pt.D[i][j], D0[i][j]);
  }
  double De[N][N];
  elastic(7.0e4, bulk(7.0e4, 0.33), De);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) EXPECT_EQ(D0[i][j], De[i][j]);
  // The elastic stage changes no plastic value and stores no stress0.
  EXPECT_EQ(pt.C[P20::STATE::E2P], 0.0);
  EXPECT_EQ(pt.C[P20::STATE::ONPPZ], -1.0);
  for (int k = 0; k < 6; ++k) EXPECT_EQ(pt.C[P20::STATE::STRESS0 + k], 0.0);
}

// A strain path with the stage switch and plastic loading: every update depends on the
// committed buffer only (the trial buffer may hold anything), and never writes it.
TEST(PressureDependMultiYield03, UpdateIsAPureFunctionOfTheCommittedState) {
  auto p = params<P20>(loose_sand());
  Point<P20> a(p), b(p);
  double e0[N];
  consolidate(a, 100.0, e0);
  consolidate(b, 100.0, e0);
  ASSERT_EQ(a.C, b.C);
  for (int k = 1; k <= 60; ++k) {
    double eps[N];
    for (int i = 0; i < N; ++i) eps[i] = e0[i];
    eps[5] = 2e-3 * std::sin(0.3 * k);
    eps[4] = 1e-3 * std::cos(0.2 * k);
    std::fill(b.T.begin(), b.T.end(), 1e300);  // garbage in the trial buffer
    const auto committed = b.C;
    a.trial(eps);
    b.trial(eps);
    ASSERT_EQ(b.C, committed) << "step " << k;
    for (int i = 0; i < N; ++i) ASSERT_EQ(a.sig[i], b.sig[i]) << "step " << k;
    ASSERT_EQ(std::memcmp(a.D, b.D, sizeof a.D), 0) << "step " << k;
    ASSERT_EQ(a.T, b.T) << "step " << k;
    std::swap(a.C, a.T);
    std::swap(b.C, b.T);
  }
}

// The stable step's tangent: the elastic tangent at the committed confinement.
TEST(PressureDependMultiYield03, StabilityTangentIsTheElasticTangentAtTheConfinement) {
  auto p = params<P20>(loose_sand());
  Point<P20> pt(p);
  double e0[N], D[N][N], D0[N][N], Ds[N][N];
  P20::initial_tangent(p, D0);
  P20::stability_tangent(pt.p, pt.cc(), D);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) EXPECT_EQ(D[i][j], D0[i][j]);
  consolidate(pt, 400.0, e0);
  const double f = P20::stability_scale(pt.p, pt.cc());
  const double r = pt.p.residualPress;
  EXPECT_NEAR(f, std::sqrt((400.0 + r) / (101.0 + r)), 1e-12);
  P20::stability_tangent(pt.p, pt.cc(), D);
  P20::stability_reference(pt.p, Ds);
  elastic(f * 7.0e4, f * bulk(7.0e4, 0.33), D0);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
      EXPECT_EQ(D[i][j], D0[i][j]);
      EXPECT_NEAR(Ds[i][j] * f, D[i][j], 1e-12 * D0[0][0]);
    }
}

// betaKcomm's committed tangent is getTangent after commitState: on an active surface the
// tangent of the update that made the committed state (the same trial stress, surface and
// centers), bit for bit; with no active surface the elastic tangent at the committed
// confinement.
TEST(PressureDependMultiYield03, CommittedTangentIsTheTangentAfterTheCommit) {
  auto p = params<P20>(loose_sand());
  Point<P20> pt(p);
  double e0[N];
  consolidate(pt, 100.0, e0);
  int plastic = 0, elastic_steps = 0;
  auto check = [&](int k) {
    double Dc[N][N];
    P20::committed_tangent(pt.p, pt.cc(), Dc);
    if (pt.C[P20::STATE::ACTIVE] > 0) {
      ++plastic;
      ASSERT_EQ(std::memcmp(Dc, pt.D, sizeof Dc), 0) << "step " << k;
    } else {
      ++elastic_steps;
      const double f = P20::stability_scale(pt.p, pt.cc());
      double De[N][N];
      elastic(f * 7.0e4, f * bulk(7.0e4, 0.33), De);
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) ASSERT_EQ(Dc[i][j], De[i][j]) << "step " << k;
    }
  };
  double eps[N];
  for (int k = 1; k <= 60; ++k) {
    for (int i = 0; i < N; ++i) eps[i] = e0[i];
    eps[5] = 3e-3 * std::sin(0.25 * k);
    eps[4] = 1e-3 * std::sin(0.4 * k);
    pt.go(eps);
    check(k);
    if (k % 10 == 0) {  // small reversals: elastic unloading inside the surfaces
      const double back = 3e-3 * (std::sin(0.25 * k) - std::sin(0.25 * (k - 1)));
      for (int j = 1; j <= 3; ++j) {
        eps[5] -= 1e-3 * back;
        pt.go(eps);
        check(1000 * k + j);
      }
    }
  }
  EXPECT_GT(plastic, 10);
  EXPECT_GT(elastic_steps, 0);
}

// The elastic path of the plastic stage (no surface crossed: the stress is the committed one
// plus the elastic moduli at the committed confinement times the increment, a linear map):
// FemoraX's tangent is its exact derivative. OpenSees' getTangent takes the moduli from
// updatedTrialStress, which getStress sets only in its sub-increment loop: after the switch it
// is still the zero tensor (factor (r / (r + refPress))^d), so OpenSees' tangent there is
// several times too soft (Params::tangentFromUpdated = 1 reproduces it).
TEST(PressureDependMultiYield03, ElasticPathTangentIsTheDerivativeOfTheStress) {
  auto in = loose_sand();
  auto p = params<P20>(in);
  for (int mode : {0, 1}) {
    p.tangentFromUpdated = mode;
    Point<P20> pt(p);
    double e0[N];
    consolidate(pt, 101.0, e0);
    double eps[N];
    for (int i = 0; i < N; ++i) eps[i] = e0[i];
    eps[5] = 3e-6;
    pt.go(eps);  // inside the first surface
    eps[5] = 6e-6;
    pt.trial(eps);
    ASSERT_EQ(pt.T[P20::STATE::ACTIVE], 0.0);
    double D[N][N];
    std::memcpy(D, pt.D, sizeof D);
    double worst = 0.0;
    for (int j = 0; j < N; ++j) {
      const double h = 1e-9;
      double ep[N], em[N], sp[N], sm[N];
      for (int i = 0; i < N; ++i) ep[i] = em[i] = eps[i];
      ep[j] += h;
      em[j] -= h;
      pt.trial(ep);
      std::memcpy(sp, pt.sig, sizeof sp);
      pt.trial(em);
      std::memcpy(sm, pt.sig, sizeof sm);
      for (int i = 0; i < N; ++i) worst = std::max(worst, std::abs((sp[i] - sm[i]) / (2 * h) - D[i][j]) / D[0][0]);
    }
    if (mode == 0) {
      EXPECT_LT(worst, 1e-6) << "FemoraX's elastic-path tangent against central differences";
    } else {
      const double r = p.residualPress;
      const double f0 = std::sqrt(r / (101.0 + r));  // getModulusFactor of a zero stress
      EXPECT_NEAR(D[5][5], f0 * 7.0e4, 1e-9 * 7.0e4);
      std::printf("[ elastic path after the switch: OpenSees' shear modulus %.6g = %.4f of the stress's %.6g ]\n",
                  D[5][5], D[5][5] / 7.0e4, 7.0e4);
    }
  }
}

// The plastic tangent is OpenSees' continuum elastoplastic tangent at the trial stress (on
// the trial active surface, with the plastic modulus of that surface and an associative
// volumetric part), not the derivative of the sub-incremented update: measured against
// central differences of the stress in undrained (constant-volume) simple shear.
TEST(PressureDependMultiYield03, PlasticTangentIsTheContinuumTangent) {
  auto in = loose_sand();
  auto p = params<P20>(in);
  Point<P20> pt(p);
  double e0[N];
  consolidate(pt, 101.0, e0);
  double eps[N];
  for (int i = 0; i < N; ++i) eps[i] = e0[i];
  double worst_hardening = 0.0;
  for (int k = 1; k <= 30; ++k) {
    eps[5] = 2e-5 * k;  // monotonic, below the phase transformation
    pt.go(eps);
    if (pt.C[P20::STATE::ACTIVE] == 0.0) continue;
    const double D55 = pt.D[5][5];
    const double h = 1e-9;
    double ep[N], em[N];
    for (int i = 0; i < N; ++i) ep[i] = em[i] = eps[i];
    ep[5] += h;
    em[5] -= h;
    pt.trial(ep);
    const double sp = pt.sig[5];
    pt.trial(em);
    const double fd = (sp - pt.sig[5]) / (2 * h);
    worst_hardening = std::max(worst_hardening, std::abs(D55 - fd) / fd);
    if (k % 10 == 0) std::printf("[ shear strain %.1e: tangent D55 %.6g, central difference %.6g ]\n", eps[5], D55, fd);
  }
  std::printf("[ plastic tangent against central differences, contractive hardening: up to %.1f %% ]\n",
              100 * worst_hardening);
  EXPECT_LT(worst_hardening, 0.5);  // the same order, not consistent
}

// Objectivity. Every quantity of PressureDependMultiYield's formulation is a tensor or an
// invariant, so a rotated strain history gives the rotated stresses (to rounding) when C = 1
// (cd = ce = 0). ContractionFactorC measures the static shear ratio on the horizontal plane
// (tau23, tau13; z vertical), which keeps any rotation about z, for any history. OpenSees adds
// tau12 (cFactorAllShears = 1), so a history with tau12 and unequal horizontal normal stresses
// depends on how it is turned about z. A rotation that tilts z changes the horizontal plane:
// with cd, ce > 0 that is a different problem, by design.
TEST(PressureDependMultiYield03, ObjectiveAboutTheVerticalAxis) {
  auto rotate = [](const double R[3][3], const double* v, bool engr, double* out) {
    const double f = engr ? 0.5 : 1.0;  // engineering shear strains
    const double t[3][3] = {{v[0], f * v[3], f * v[5]}, {f * v[3], v[1], f * v[4]}, {f * v[5], f * v[4], v[2]}};
    double r[3][3];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        r[i][j] = 0.0;
        for (int k = 0; k < 3; ++k)
          for (int l = 0; l < 3; ++l) r[i][j] += R[i][k] * t[k][l] * R[j][l];
      }
    out[0] = r[0][0], out[1] = r[1][1], out[2] = r[2][2];
    out[3] = r[0][1] / f, out[4] = r[1][2] / f, out[5] = r[0][2] / f;
  };
  auto rot = [](double ax, double ay, double az, double R[3][3]) {
    const double cx = std::cos(ax), sx = std::sin(ax), cy = std::cos(ay), sy = std::sin(ay), cz = std::cos(az),
                 sz = std::sin(az);
    const double Rx[3][3] = {{1, 0, 0}, {0, cx, -sx}, {0, sx, cx}};
    const double Ry[3][3] = {{cy, 0, sy}, {0, 1, 0}, {-sy, 0, cy}};
    const double Rz[3][3] = {{cz, -sz, 0}, {sz, cz, 0}, {0, 0, 1}};
    double A[3][3];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        A[i][j] = 0.0;
        for (int k = 0; k < 3; ++k) A[i][j] += Ry[i][k] * Rx[k][j];
      }
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        R[i][j] = 0.0;
        for (int k = 0; k < 3; ++k) R[i][j] += Rz[i][k] * A[k][j];
      }
  };
  // Isotropic consolidation (invariant), the switch, then 120 steps of shear in 13 and 23
  // (cycles of growing amplitude), with `all` also shear in 12 and unequal horizontal normal
  // strains; returns the largest difference between the rotated history's stresses and the
  // rotated stresses, over the largest stress.
  auto run = [&](const P20::Input& in, const double R[3][3], bool all, bool opensees_c) {
    auto p = params<P20>(in);
    p.cFactorAllShears = opensees_c ? 1 : 0;
    Point<P20> a(p), b(p);
    double e0[N];
    consolidate(a, 100.0, e0);
    consolidate(b, 100.0, e0);
    double worst = 0.0, peak = 0.0;
    for (int k = 1; k <= 120; ++k) {
      double eps[N], er[N], sr[N];
      for (int i = 0; i < N; ++i) eps[i] = e0[i];
      const double amp = 4e-4 * (1.0 + k / 30.0);
      eps[5] = amp * std::sin(0.35 * k);
      eps[4] = 0.5 * amp * std::sin(0.35 * k + 1.0);
      if (all) {
        eps[3] = 0.7 * amp * std::sin(0.35 * k + 2.0);
        eps[0] += 0.3 * amp * std::sin(0.35 * k + 0.5);
        eps[1] -= 0.2 * amp * std::sin(0.35 * k + 0.5);
      }
      rotate(R, eps, true, er);
      a.go(eps);
      b.go(er);
      rotate(R, a.sig, false, sr);
      worst = std::max(worst, max_abs_diff(sr, b.sig, N));
      peak = std::max(peak, max_abs(a.sig, N));
    }
    return worst / peak;
  };
  double Rg[3][3], Rz[3][3];
  rot(0.4, -0.7, 1.1, Rg);
  rot(0.0, 0.0, 0.9, Rz);
  auto c1 = loose_sand();
  c1.cd = 0.0;
  c1.ce = 0.0;
  const double general_c1 = run(c1, Rg, true, false);
  const double about_z = run(loose_sand(), Rz, true, false);
  const double about_z_opensees = run(loose_sand(), Rz, true, true);
  const double about_z_opensees_13_23 = run(loose_sand(), Rz, false, true);
  const double general = run(loose_sand(), Rg, true, false);
  std::printf("[ rotated histories: C = 1, a general rotation %.2e; cd 16, ce 2: about z %.2e (OpenSees' C %.2e; "
              "with shear in 13 and 23 only %.2e), a rotation that tilts z %.2e ]\n",
              general_c1, about_z, about_z_opensees, about_z_opensees_13_23, general);
  EXPECT_LT(general_c1, 1e-8);
  EXPECT_LT(about_z, 1e-8);
  EXPECT_GT(about_z_opensees, 1e-4);  // OpenSees' C depends on the turn about z (docs/deviations.md)
  EXPECT_LT(about_z_opensees_13_23, 1e-8);  // where tau12 stays 0 the two agree
  EXPECT_GT(general, 1e-4);  // the horizontal plane is the model's own
}

// Undrained monotonic simple shear to 2 % in 20 to 640 commits: the final stress converges
// as the steps shrink (the material sub-increments each step; what remains is the
// path-dependence of the commits).
TEST(PressureDependMultiYield03, StepSizeConvergence) {
  auto p = params<P20>(loose_sand());
  std::vector<std::vector<double>> finals;
  for (int n : {20, 40, 80, 160, 320, 640}) {
    Point<P20> pt(p);
    double e0[N];
    consolidate(pt, 100.0, e0);
    double eps[N];
    for (int i = 0; i < N; ++i) eps[i] = e0[i];
    for (int k = 1; k <= n; ++k) {
      eps[5] = 0.02 * k / n;
      pt.go(eps);
    }
    finals.emplace_back(pt.sig, pt.sig + N);
  }
  std::vector<double> d;
  for (std::size_t i = 0; i + 1 < finals.size(); ++i)
    d.push_back(max_abs_diff(finals[i].data(), finals[i + 1].data(), N) / max_abs(finals.back().data(), N));
  std::printf("[ final stress, steps n against 2n (20 .. 640): ");
  for (double x : d) std::printf("%.2e ", x);
  std::printf("of the largest stress ]\n");
  EXPECT_LT(d.back(), 0.01);
  EXPECT_LT(d.back(), d.front());
}

// Closed forms. Without contraction (ca = 0, nothing dilated yet) and with the phase
// transformation at the friction angle, undrained (constant-volume) simple shear from an
// isotropic state p0 = refPress keeps the mean stress exactly, is elastic (tau = G gamma) up
// to the first surface (tau_oct = peak / N, simple shear: tau_oct = sqrt(2/3) tau, gamma_oct =
// sqrt(6)/3 gamma), and ends on the plateau tau_f = Mnys (p0 + r) / sqrt(3), with the slope of
// mType: in direct shear (mType 2) tau_f = (p0 + r) sin(phi). In between it is stiffer than
// the hyperbolic backbone the surfaces were fitted to (reported, not asserted): the surface
// normal has a volumetric part ((2/3) (p + r) size^2 at a centred surface), which the
// loading function's 2G n_dev:n_dev leaves out of the deviatoric flow, so the plastic shear
// modulus is above the fitted one by a factor growing with the stress ratio (as in
// PressureDependMultiYield and in OpenSees).
TEST(PressureDependMultiYield03, UndrainedShearWithoutContractionClosedForms) {
  for (int mType : {0, 1, 2}) {
    auto in = loose_sand();
    in.mType = mType;
    in.ca = 0.0;
    in.cb = 0.0;
    in.da = 0.0;
    in.db = 1.0;
    in.phaseTransformAng = 30.0;
    in.liquefactionParam1 = 0.0;
    const auto p = params<P20>(in);
    const double r = p.residualPress, G = 7.0e4;
    const double coneHeight = 101.0 + r;
    const double peakShear = std::sqrt(2.) * coneHeight * p.size[20] / 3.;
    const double tau_f = p.size[20] * coneHeight / std::sqrt(3.);
    if (mType == 2) {
      EXPECT_NEAR(tau_f, coneHeight * std::sin(30.0 * kPi / 180.), 1e-12 * tau_f);
    }
    // The elastic range: tau = G gamma below the first surface.
    const double gamma1 = (peakShear / 20.0) / G * 3.0 / std::sqrt(6.0);
    {
      Point<P20> pt(p);
      double e0[N];
      consolidate(pt, 101.0, e0);
      double eps[N];
      for (int i = 0; i < N; ++i) eps[i] = e0[i];
      for (int k = 1; k <= 20; ++k) {
        eps[5] = 0.99 * gamma1 * k / 20;
        pt.go(eps);
        ASSERT_EQ(pt.C[P20::STATE::ACTIVE], 0.0);
        EXPECT_NEAR(pt.sig[5], G * eps[5], 1e-12 * G * gamma1);
      }
    }
    // To the plateau.
    Point<P20> pt(p);
    double e0[N];
    consolidate(pt, 101.0, e0);
    const double p0 = -(pt.sig[0] + pt.sig[1] + pt.sig[2]) / 3.0;
    ASSERT_NEAR(p0, 101.0, 1e-10);
    const double gr = (0.1 * peakShear) / (G * 0.1 - peakShear);  // octahedral reference strain
    double eps[N];
    for (int i = 0; i < N; ++i) eps[i] = e0[i];
    double worst_p = 0.0, reached = 0.0, excess = 0.0;
    const int n = 1600;
    for (int k = 1; k <= n; ++k) {
      eps[5] = 0.2 * k / n;
      pt.go(eps);
      const double pm = -(pt.sig[0] + pt.sig[1] + pt.sig[2]) / 3.0;
      worst_p = std::max(worst_p, std::abs(pm - p0) / p0);
      if (reached == 0.0 && pt.C[P20::STATE::ACTIVE] == 20.0) reached = eps[5];
      // The hyperbola, shifted by the elastic range (tau_oct at gamma_oct).
      const double t1 = peakShear / 20.0, g1 = t1 * gr / (G * gr - t1);
      const double g_oct = eps[5] * std::sqrt(6.) / 3., t_oct = pt.sig[5] * std::sqrt(2. / 3.);
      if (g_oct < t1 / G + 0.1 - g1) {
        const double h = g_oct - t1 / G + g1;  // on the hyperbola's strain axis
        excess = std::max(excess, (t_oct - G * h / (1 + h / gr)) / (t_oct > 0 ? peakShear : 1.0));
      }
    }
    const double backbone_end = ((peakShear / 20.0) / G + 0.1 - (peakShear / 20.0) * gr / (G * gr - peakShear / 20.0)) *
                                3.0 / std::sqrt(6.0);
    std::printf("[ mType %d: tau_f %.6g; the plateau from gamma %.4f (the backbone's %.4f), stress up to %.3f of the "
                "peak above it; final tau %.12g; mean stress within %.1e ]\n",
                mType, tau_f, reached, backbone_end, excess, pt.sig[5], worst_p);
    EXPECT_EQ(worst_p, 0.0);
    EXPECT_NEAR(pt.sig[5], tau_f, 1e-12 * tau_f);
    EXPECT_GT(reached, 0.5 * backbone_end);
    EXPECT_LE(reached, backbone_end);
  }
}

// The contraction factor C = (1 + (|CSR - CSR0| cd)^3) (1 + ce CSR0)^2, with CSR0 the shear
// ratio of the stress at the switch (stress0) and CSR the committed one, both over the mean
// stress at the switch (plus |r|). Paths without shear components have C = 1: their results do
// not depend on cd and ce, bit for bit.
TEST(PressureDependMultiYield03, ContractionFactor) {
  // (1) Triaxial loading, unloading and reloading in the plastic stage.
  auto path = [](const P20::Input& in) {
    auto p = params<P20>(in);
    Point<P20> pt(p);
    double e0[N];
    consolidate(pt, 100.0, e0);
    std::vector<double> out;
    double eps[N];
    for (int i = 0; i < N; ++i) eps[i] = e0[i];
    for (int k = 1; k <= 60; ++k) {
      const double d = (k <= 30 ? k : 60 - k) * 2e-4;
      eps[0] = e0[0] - d;
      eps[1] = eps[2] = e0[1] + 0.3 * d;
      pt.go(eps);
      out.insert(out.end(), pt.sig, pt.sig + N);
      out.insert(out.end(), &pt.D[0][0], &pt.D[0][0] + N * N);
      EXPECT_EQ(P20::contraction_factor(pt.p, pt.cc()), 1.0);
    }
    return out;
  };
  auto with = loose_sand(), without = loose_sand();
  without.cd = 0.0;
  without.ce = 0.0;
  EXPECT_EQ(path(with), path(without));

  // (2) The closed form at committed states after a static shear (stress0 with shear).
  auto p = params<P20>(loose_sand());
  Point<P20> pt(p);
  double e0[N];
  const double e = -100.0 / (3.0 * p.refBulkModulus);
  for (int k = 1; k <= 5; ++k) {  // the static shear in the elastic stage
    double s[N] = {e * k / 5, e * k / 5, e * k / 5, 0, 0, 3e-4 * k / 5};
    pt.go(s);
  }
  for (int i = 0; i < N; ++i) e0[i] = i < 3 ? e : 0.0;
  e0[5] = 3e-4;
  pt.p.loadStage = 1;
  pt.go(e0);
  const double* s0 = &pt.C[P20::STATE::STRESS0];
  const double r = p.residualPress;
  const double p0 = std::abs(s0[0] + s0[1] + s0[2]) / 3 + r;
  const double csr0 = std::hypot(s0[4], s0[5]) / p0;  // the horizontal plane's shear
  EXPECT_GT(csr0, 0.15);
  double cmax = 0.0;
  for (int k = 1; k <= 40; ++k) {
    double eps[N];
    for (int i = 0; i < N; ++i) eps[i] = e0[i];
    eps[5] += 1e-3 * std::sin(0.3 * k);
    pt.go(eps);
    const double* s = &pt.C[P20::STATE::STRESS];
    const double csr = std::hypot(s[4], s[5]) / p0;
    const double want = (1.0 + std::pow(std::abs(csr - csr0) * 16.0, 3.0)) * std::pow(1.0 + 2.0 * csr0, 2.0);
    const double got = P20::contraction_factor(pt.p, pt.cc());
    EXPECT_NEAR(got, want, 1e-13 * want) << "step " << k;
    cmax = std::max(cmax, got);
  }
  std::printf("[ CSR0 %.4f: C from %.4f up to %.4f along the cycles ]\n", csr0, std::pow(1.0 + 2.0 * csr0, 2.0), cmax);
}

// What C does (the paper's K-alpha mechanism): in undrained cyclic simple shear the excess
// pore pressure (the drop of the mean stress) grows with C, so with cd and, about a static
// shear (tau0 / p0 = 0.2), with ce. One cycle shape for all runs: 3 cycles of 0.02 % about the
// static strain.
TEST(PressureDependMultiYield03, ContractionFactorRaisesThePorePressure) {
  auto ru = [](double cd, double ce, double static_strain) {
    auto in = loose_sand();
    in.cd = cd;
    in.ce = ce;
    auto p = params<P20>(in);
    Point<P20> pt(p);
    const double e = -100.0 / (3.0 * p.refBulkModulus);
    for (int k = 1; k <= 5; ++k) {
      double s[N] = {e * k / 5, e * k / 5, e * k / 5, 0, 0, static_strain * k / 5};
      pt.go(s);
    }
    double eps[N] = {e, e, e, 0, 0, static_strain};
    pt.p.loadStage = 1;
    pt.go(eps);
    const double p0 = -(pt.sig[0] + pt.sig[1] + pt.sig[2]) / 3;
    for (int k = 1; k <= 3 * 24; ++k) {
      eps[5] = static_strain + 2e-4 * std::sin(2 * kPi * k / 24.0);
      pt.go(eps);
    }
    return 1.0 + (pt.sig[0] + pt.sig[1] + pt.sig[2]) / 3 / p0;  // 1 - p / p0
  };
  const double base = ru(0.0, 0.0, 0.0), with_cd = ru(16.0, 0.0, 0.0);
  const double st = ru(0.0, 0.0, 3e-4), st_ce = ru(0.0, 2.0, 3e-4);
  std::printf("[ ru after 3 cycles: C = 1 %.4f, cd 16 %.4f; static shear: C = 1 %.4f, ce 2 %.4f ]\n", base, with_cd, st,
              st_ce);
  EXPECT_GT(with_cd, 1.5 * base);
  EXPECT_GT(st_ce, 1.5 * st);
  EXPECT_LT(st_ce, 0.95);  // not liquefied: a difference of rates
}

}  // namespace
