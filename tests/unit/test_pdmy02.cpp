// PressureDependMultiYield02 properties that need no reference data: the contract, the state
// size per point, setup, the elastic stage, update as a pure function of the committed state,
// the tangent against finite differences of the stress, the stress on or inside the yield
// surfaces, objectivity, convergence with the step size, and the backbone curve against its
// closed form. The comparison with OpenSees is test_pdmy02_reference.cpp.

#include "physics/materials/pressure_depend_multi_yield02.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace {

using P20 = femorax::PressureDependMultiYield02<20>;
using P40 = femorax::PressureDependMultiYield02<40>;
constexpr int N = 6;
using Vec = std::array<double, N>;

static_assert(femorax::Material<P20>);
static_assert(femorax::Material<P40>);
static_assert(femorax::SplitMaterial<P20>);
static_assert(femorax::ScaledStability<P20>);
static_assert(P20::NSTATE == 58 + 6 * 20 + 2);
static_assert(P40::NSTATE == 58 + 6 * 40 + 2);
static_assert(P20::TANGENT == femorax::TangentSymmetry::SymmetricPositiveSemidefinite);
static_assert(std::is_trivially_copyable_v<P20::Params>);

// OpenSees' recommended parameters for a loose sand (Dr 30 %), kPa and t/m^3.
P20::Input loose() {
  P20::Input in{};
  in.rho = 1.7;
  in.refShearModul = 6.0e4;
  in.refBulkModul = 16.0e4;
  in.frictionAng = 31.0;
  in.peakShearStra = 0.1;
  in.refPress = 101.0;
  in.pressDependCoe = 0.5;
  in.phaseTransformAng = 31.0;
  in.contractionParam1 = 0.087;
  in.contractionParam3 = 0.18;
  in.dilationParam1 = 0.0;
  in.dilationParam3 = 0.0;
  in.e = 0.85;
  return in;
}

// A medium dense sand (Dr 50 %) that dilates, with liquefac2 and the Hv, Pv terms.
P20::Input medium_hv() {
  P20::Input in{};
  in.rho = 1.9;
  in.refShearModul = 10.0e4;
  in.refBulkModul = 23.3e4;
  in.frictionAng = 33.5;
  in.peakShearStra = 0.1;
  in.refPress = 101.0;
  in.pressDependCoe = 0.5;
  in.phaseTransformAng = 25.5;
  in.contractionParam1 = 0.045;
  in.contractionParam3 = 0.15;
  in.dilationParam1 = 0.06;
  in.dilationParam3 = 0.15;
  in.liquefactionParam2 = 0.05;
  in.e = 0.7;
  in.hv = 2.0e4;
  in.pv = 0.5;
  return in;
}

template <class M>
struct Point {
  typename M::Params p{};
  std::vector<double> C, T;
  explicit Point(const typename M::Params& q) : p(q), C(M::NSTATE), T(M::NSTATE) {
    M::initial_state(p, {C.data(), 1});
    M::initial_state(p, {T.data(), 1});
  }
  void trial(const Vec& eps, Vec& sig, double (*D)[N]) {
    M::update(p, {C.data(), 1}, {T.data(), 1}, eps.data(), sig.data(), D);
  }
  void step(const Vec& eps, Vec& sig, double (*D)[N]) {
    trial(eps, sig, D);
    std::swap(C, T);
  }
  // The stress of a trial strain from the committed state, the trial state left unchanged.
  Vec stress_at(const Vec& eps) const {
    std::vector<double> scratch(M::NSTATE);
    Vec sig;
    double D[N][N];
    M::update(p, {C.data(), 1}, {scratch.data(), 1}, eps.data(), sig.data(), D);
    return sig;
  }
};

// Stage 0: an oedometric consolidation to a vertical stress sv in 5 steps; then the plastic
// stage. Returns the last strain.
template <class M>
Vec consolidate(Point<M>& pt, double sv) {
  Vec eps{}, sig;
  double D[N][N];
  const double ev = -sv / (pt.p.refBulkModulus + 4.0 * pt.p.refShearModulus / 3.0);
  pt.p.loadStage = 0;
  for (int k = 1; k <= 5; ++k) {
    eps[2] = ev * k / 5;
    pt.step(eps, sig, D);
  }
  pt.p.loadStage = 1;
  return eps;
}

double max_abs(const double* a, int n) {
  double m = 0.0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::abs(a[i]));
  return m;
}

// Eigenvalues of a symmetric 6 x 6 matrix (cyclic Jacobi).
Vec eigenvalues(double (*D)[N]) {
  double A[N][N];
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) A[i][j] = 0.5 * (D[i][j] + D[j][i]);
  for (int sweep = 0; sweep < 50; ++sweep)
    for (int p = 0; p < N - 1; ++p)
      for (int q = p + 1; q < N; ++q) {
        if (std::abs(A[p][q]) < 1e-300) continue;
        const double theta = (A[q][q] - A[p][p]) / (2.0 * A[p][q]);
        const double t = (theta >= 0 ? 1.0 : -1.0) / (std::abs(theta) + std::sqrt(theta * theta + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), s = t * c;
        for (int k = 0; k < N; ++k) {
          const double akp = A[k][p], akq = A[k][q];
          A[k][p] = c * akp - s * akq;
          A[k][q] = s * akp + c * akq;
        }
        for (int k = 0; k < N; ++k) {
          const double apk = A[p][k], aqk = A[q][k];
          A[p][k] = c * apk - s * aqk;
          A[q][k] = s * apk + c * aqk;
        }
      }
  Vec ev;
  for (int i = 0; i < N; ++i) ev[i] = A[i][i];
  return ev;
}

// The yield function of surface i at the stress and centers of a state (OpenSees' yieldFunc).
template <class M>
double yield_function(const typename M::Params& p, const std::vector<double>& s, int i) {
  femorax::soil::T2 stress;
  stress.load(femorax::Strided<const double>{s.data(), 1}, M::STATE::STRESS);
  const double* dev = stress.dev;
  const double cone = stress.vol - p.residualPress;
  double w[6];
  for (int k = 0; k < 6; ++k) w[k] = dev[k] - cone * s[M::STATE::CENTERS + 6 * (i - 1) + k];
  const double dd = w[0] * w[0] + w[1] * w[1] + w[2] * w[2] + 2.0 * (w[3] * w[3] + w[4] * w[4] + w[5] * w[5]);
  const double sz = p.size[i] * cone;
  return 1.5 * dd - sz * sz;
}

TEST(PressureDependMultiYield02, StateSizePerPoint) {
  const double kb20 = 2.0 * P20::NSTATE * 8 / 1024.0, kb40 = 2.0 * P40::NSTATE * 8 / 1024.0;
  std::printf("[ PDMY02 state per Gauss point: NS 20: %d doubles x 2 = %.2f KiB; NS 40: %d x 2 = %.2f KiB ]\n",
              P20::NSTATE, kb20, P40::NSTATE, kb40);
  std::printf("[ Params: NS 20 %zu bytes, NS 40 %zu bytes ]\n", sizeof(P20::Params), sizeof(P40::Params));
  EXPECT_EQ(P20::NSTATE, 180);
  EXPECT_EQ(P40::NSTATE, 300);
}

TEST(PressureDependMultiYield02, SetupChecksTheInputAsOpenSees) {
  P20::Params p{};
  auto in = loose();
  ASSERT_EQ(P20::setup(in, p), P20::Ok);
  EXPECT_EQ(p.loadStage, 0);
  EXPECT_EQ(p.numOfSurfaces, 20);
  EXPECT_EQ(p.refPressure, -101.0);
  EXPECT_EQ(p.size[0], 0.0);
  EXPECT_EQ(p.modulus[20], 0.0);
  for (int i = 1; i < 20; ++i) {
    EXPECT_GT(p.size[i + 1], p.size[i]);
    EXPECT_GT(p.modulus[i], 0.0);
  }
  // The outermost surface is the failure cone: 6 sin(phi) / (3 - sin(phi)) at the reference
  // confinement (OpenSees' Mnys, the ratio of sqrt(3/2) |s| to p').
  const double s = std::sin(31.0 * 3.14159265358979 / 180.0);
  EXPECT_NEAR(p.size[20], 6.0 * s / (3.0 - s), 1e-14);
  // Values OpenSees resets with a warning.
  in.cohesi = -1.0;
  in.pressDependCoe = -1.0;
  in.volLimit1 = -1.0;
  ASSERT_EQ(P20::setup(in, p), P20::Ok);
  EXPECT_EQ(p.cohesion, 0.3);
  EXPECT_EQ(p.pressDependCoeff, 0.5);
  EXPECT_EQ(p.volLimit1, 0.8);
  in = loose();
  in.numberOfYieldSurf = 0;  // OpenSees: 10 surfaces
  ASSERT_EQ(P20::setup(in, p), P20::Ok);
  EXPECT_EQ(p.numOfSurfaces, 10);
  // A phase transformation angle above the friction angle is kept (PressureDependMultiYield
  // resets it to the friction angle; PressureDependMultiYield02's reset is commented out).
  in = loose();
  in.phaseTransformAng = 35.0;
  ASSERT_EQ(P20::setup(in, p), P20::Ok);
  EXPECT_EQ(p.phaseTransfAngle, 35.0);
  // Buckets and refusals.
  in = loose();
  in.numberOfYieldSurf = 30;
  EXPECT_EQ(P20::setup(in, p), P20::TooManySurfaces);
  P40::Params q{};
  EXPECT_EQ(P40::setup(in, q), P40::Ok);
  in.numberOfYieldSurf = 200;  // OpenSees: 100 surfaces
  EXPECT_EQ(P40::setup(in, q), P40::TooManySurfaces);
  for (auto bad : {&P20::Input::refShearModul, &P20::Input::refBulkModul, &P20::Input::frictionAng,
                   &P20::Input::phaseTransformAng, &P20::Input::peakShearStra, &P20::Input::refPress}) {
    in = loose();
    in.*bad = 0.0;
    EXPECT_EQ(P20::setup(in, p), P20::BadInput);
  }
  const double one_pair[] = {1e-4, 0.9};
  in = loose();
  in.numberOfYieldSurf = 1;
  in.gredu = one_pair;
  EXPECT_EQ(P20::setup(in, p), P20::TooFewPairs);
}

TEST(PressureDependMultiYield02, ElasticStageIsLinearWithTheReferenceModuli) {
  P20::Params p{};
  ASSERT_EQ(P20::setup(medium_hv(), p), P20::Ok);
  Point<P20> pt(p);
  const Vec eps = {-1e-4, 2e-5, -3e-4, 1e-4, -5e-5, 2e-5};
  Vec sig;
  double D[N][N], D0[N][N];
  pt.trial(eps, sig, D);
  P20::initial_tangent(p, D0);
  const double G = p.refShearModulus, K = p.refBulkModulus;
  for (int i = 0; i < N; ++i) {
    double want = 0.0;
    for (int j = 0; j < N; ++j) {
      EXPECT_EQ(D[i][j], D0[i][j]);
      want += D[i][j] * eps[j];
    }
    EXPECT_NEAR(sig[i], want, 1e-12 * max_abs(sig.data(), N));
  }
  EXPECT_DOUBLE_EQ(D[3][3], G);
  EXPECT_DOUBLE_EQ(D[0][0], K + 4.0 * G / 3.0);
  EXPECT_DOUBLE_EQ(D[0][1], K - 2.0 * G / 3.0);
}

// The trial buffer's contents on entry do not matter, the committed buffer is not written,
// and the same call gives the same bits: commit is a swap of the buffers, revert is free.
TEST(PressureDependMultiYield02, UpdateIsAPureFunctionOfTheCommittedState) {
  for (const auto& in : {loose(), medium_hv()}) {
    P20::Params p{};
    ASSERT_EQ(P20::setup(in, p), P20::Ok);
    Point<P20> pt(p);
    Vec eps = consolidate(pt, 100.0);
    for (int k = 1; k <= 60; ++k) {
      eps[3] = 2e-3 * std::sin(0.3 * k) * (1.0 + k / 30.0);
      eps[2] += (k % 2 ? 1 : -1) * 2e-5;
      const std::vector<double> committed = pt.C;
      std::vector<double> t1(P20::NSTATE, std::numeric_limits<double>::quiet_NaN()), t2(P20::NSTATE, 1e300);
      Vec s1, s2;
      double D1[N][N], D2[N][N];
      P20::update(pt.p, {pt.C.data(), 1}, {t1.data(), 1}, eps.data(), s1.data(), D1);
      P20::update(pt.p, {pt.C.data(), 1}, {t2.data(), 1}, eps.data(), s2.data(), D2);
      ASSERT_EQ(std::memcmp(committed.data(), pt.C.data(), sizeof(double) * P20::NSTATE), 0) << k;
      ASSERT_EQ(std::memcmp(t1.data(), t2.data(), sizeof(double) * P20::NSTATE), 0) << k;
      ASSERT_EQ(std::memcmp(s1.data(), s2.data(), sizeof s1), 0) << k;
      ASSERT_EQ(std::memcmp(D1, D2, sizeof D1), 0) << k;
      pt.C = t1;  // commit
    }
  }
}

// At a plastic-stage step that stays elastic (no surface active at its end), the stress is
// linear in the step's strain with the moduli of the stress at the start of the step, and
// the tangent is that derivative (OpenSees': the moduli of an earlier stress,
// docs/deviations.md). Central differences at isotropic compression steps after the switch,
// and at an unloading step after shear. With Hv (volumetric plasticity under compression beyond
// the largest past confinement) the tangent's bulk modulus is OpenSees' formula with the
// confinement at the end of the step, the stress's that at its start: 0.3 % apart here.
void elastic_step_tangent(const P20::Input& in, double tol) {
  P20::Params p{};
  ASSERT_EQ(P20::setup(in, p), P20::Ok);
  const char* name = in.hv != 0.0 ? "medium sand with Hv" : "loose sand";
  Point<P20> pt(p);
  // Isotropic consolidation in stage 0.
  Vec eps{}, sig;
  double D[N][N];
  pt.p.loadStage = 0;
  const double e = -100.0 / (3.0 * p.refBulkModulus);
  for (int k = 1; k <= 5; ++k) {
    eps[0] = eps[1] = eps[2] = e * k / 5;
    pt.step(eps, sig, D);
  }
  pt.p.loadStage = 1;
  auto check = [&](const Vec& at, const char* what) {
    double Dt[N][N];
    Vec s;
    std::vector<double> scratch(P20::NSTATE);
    P20::update(pt.p, {pt.C.data(), 1}, {scratch.data(), 1}, at.data(), s.data(), Dt);
    EXPECT_EQ(scratch[P20::STATE::ACTIVE], 0.0) << what << ": the step stays elastic";
    const double h = 1e-9;
    double worst = 0.0;
    for (int j = 0; j < N; ++j) {
      Vec ep = at, em = at;
      ep[j] += h;
      em[j] -= h;
      const Vec sp = pt.stress_at(ep), sm = pt.stress_at(em);
      for (int i = 0; i < N; ++i) worst = std::max(worst, std::abs((sp[i] - sm[i]) / (2 * h) - Dt[i][j]));
    }
    const double scale = max_abs(&Dt[0][0], N * N);
    std::printf("[ %s, %s: |FD - D| / |D| = %.2e, D33 / G = %.6f ]\n", name, what, worst / scale,
                Dt[3][3] / p.refShearModulus);
    EXPECT_LE(worst, tol * scale) << name << ", " << what;
  };
  for (int k = 1; k <= 3; ++k) {
    Vec at = eps;
    for (int i = 0; i < 3; ++i) at[i] = e * (1.0 + 0.05 * k);
    check(at, "isotropic compression after the switch");
    pt.step(at, sig, D);
    eps = at;
  }
  // Shear into the plastic range, then an unloading step.
  for (int k = 1; k <= 10; ++k) {
    eps[3] = 2e-3 * k / 10;
    pt.step(eps, sig, D);
  }
  EXPECT_GT(pt.C[P20::STATE::ACTIVE], 0.0);
  Vec at = eps;
  at[3] -= 2e-5;
  check(at, "unloading after shear");
}

TEST(PressureDependMultiYield02, ElasticStepTangentIsTheDerivativeOfTheStress) {
  elastic_step_tangent(loose(), 1e-6);
  elastic_step_tangent(medium_hv(), 5e-3);  // measured 2.7e-3 (the Hv formula, above)
}

// At plastic steps OpenSees' tangent is not the derivative of the stress update: it is the
// elastic tangent less the plastic part of the active surface's normal, without the coupling
// between the normal's deviatoric and volumetric parts and without the contraction and dilation
// of the flow rule; on the failure surface of a constant-volume shear its shear stiffness is
// still about half of G (MonotonicShearFollowsTheBackbone). The port keeps it (docs/
// deviations.md lists it as OpenSees' formulation, not changed). Checked: it is symmetric and
// positive semidefinite (the declared TANGENT) at every step; measured: the work it predicts
// for a small increment that continues the step, against the stress update's.
TEST(PressureDependMultiYield02, PlasticTangentIsSymmetricPositiveSemidefinite) {
  for (const auto& in : {loose(), medium_hv()}) {
    P20::Params p{};
    ASSERT_EQ(P20::setup(in, p), P20::Ok);
    Point<P20> pt(p);
    Vec eps = consolidate(pt, 100.0), sig;
    double D[N][N];
    double worst_sym = 0.0, min_eig = 0.0;
    std::vector<double> ratios;
    for (int k = 1; k <= 80; ++k) {
      Vec prev = eps;
      eps[3] = 3e-3 * std::sin(2 * 3.14159265358979 * k / 40.0);
      eps[4] = 1e-3 * std::sin(2 * 3.14159265358979 * k / 25.0);
      pt.step(eps, sig, D);
      const double scale = max_abs(&D[0][0], N * N);
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) worst_sym = std::max(worst_sym, std::abs(D[i][j] - D[j][i]) / scale);
      const Vec ev = eigenvalues(D);
      for (double v : ev) min_eig = std::min(min_eig, v / scale);
      if (pt.C[P20::STATE::ACTIVE] == 0.0) continue;
      Vec ahead = eps, de;
      for (int i = 0; i < N; ++i) {
        de[i] = 1e-3 * (eps[i] - prev[i]);
        ahead[i] += de[i];
      }
      const Vec s2 = pt.stress_at(ahead);
      double w_tangent = 0.0, w_update = 0.0;
      for (int i = 0; i < N; ++i) {
        double pred = 0.0;
        for (int j = 0; j < N; ++j) pred += D[i][j] * de[j];
        w_tangent += de[i] * pred;
        w_update += de[i] * (s2[i] - sig[i]);
      }
      if (w_update > 0.0) ratios.push_back(w_tangent / w_update);
    }
    std::sort(ratios.begin(), ratios.end());
    ASSERT_GT(ratios.size(), 20u);
    std::printf("[ %s: %zu plastic steps; de.D.de / de.dsig: min %.2f, median %.2f, max %.2f; asymmetry %.1e; "
                "smallest eigenvalue %.1e of |D| ]\n",
                in.hv != 0.0 ? "medium sand with Hv" : "loose sand", ratios.size(), ratios.front(),
                ratios[ratios.size() / 2], ratios.back(), worst_sym, min_eig);
    EXPECT_LE(worst_sym, 1e-14);
    EXPECT_GE(min_eig, -1e-12);
  }
}

// After every update the stress is on or inside the outermost (failure) surface, and on the
// active surface when one is active.
TEST(PressureDependMultiYield02, StressIsOnOrInsideTheSurfaces) {
  for (const auto& in : {loose(), medium_hv()}) {
    P20::Params p{};
    ASSERT_EQ(P20::setup(in, p), P20::Ok);
    Point<P20> pt(p);
    Vec eps = consolidate(pt, 100.0), sig;
    double D[N][N];
    double worst_outer = -1e300, worst_active = 0.0;
    int on_surface = 0;
    for (int k = 1; k <= 150; ++k) {
      eps[3] = 6e-3 * std::sin(2 * 3.14159265358979 * k / 30.0) * (k / 150.0);
      eps[5] = 2e-3 * std::sin(2 * 3.14159265358979 * k / 17.0);
      pt.step(eps, sig, D);
      const auto& s = pt.C;
      const double cone = s[P20::STATE::STRESS + femorax::soil::T2::VOL] - p.residualPress;
      const double scale = p.size[p.numOfSurfaces] * cone * p.size[p.numOfSurfaces] * cone;
      worst_outer = std::max(worst_outer, yield_function<P20>(p, s, p.numOfSurfaces) / scale);
      const int active = static_cast<int>(s[P20::STATE::ACTIVE]);
      if (active > 0) {
        ++on_surface;
        const double sa = p.size[active] * cone * p.size[active] * cone;
        worst_active = std::max(worst_active, std::abs(yield_function<P20>(p, s, active)) / sa);
      }
    }
    std::printf("[ %s: outermost surface f / (size p')^2 at most %.2e; active surface |f| / (size p')^2 at most "
                "%.2e over %d steps ]\n",
                in.hv != 0.0 ? "medium sand with Hv" : "loose sand", worst_outer, worst_active, on_surface);
    EXPECT_GT(on_surface, 50);
    EXPECT_LE(worst_outer, 1e-10);
    EXPECT_LE(worst_active, 1e-10);
  }
}

// Rotating the strain path rotates the stress: sigma(R eps R^T) = R sigma(eps) R^T.
TEST(PressureDependMultiYield02, RotatedPathGivesTheRotatedStress) {
  // A rotation by 0.7 rad about (1, 2, 3).
  double R[3][3];
  {
    const double n0 = 1.0 / std::sqrt(14.0), a[3] = {n0, 2 * n0, 3 * n0}, t = 0.7;
    const double c = std::cos(t), s = std::sin(t);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) R[i][j] = (i == j ? c : 0.0) + (1 - c) * a[i] * a[j];
    R[0][1] -= s * a[2];
    R[0][2] += s * a[1];
    R[1][0] += s * a[2];
    R[1][2] -= s * a[0];
    R[2][0] -= s * a[1];
    R[2][1] += s * a[0];
  }
  const int ii[6] = {0, 1, 2, 0, 1, 2}, jj[6] = {0, 1, 2, 1, 2, 0};
  auto rotate = [&](const Vec& v, bool engineering) {
    double T[3][3], U[3][3] = {};
    for (int k = 0; k < 6; ++k) {
      const double x = (engineering && k >= 3) ? 0.5 * v[k] : v[k];
      T[ii[k]][jj[k]] = T[jj[k]][ii[k]] = x;
    }
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 3; ++k)
          for (int l = 0; l < 3; ++l) U[i][j] += R[i][k] * T[k][l] * R[j][l];
    Vec out;
    for (int k = 0; k < 6; ++k) out[k] = (engineering && k >= 3) ? 2.0 * U[ii[k]][jj[k]] : U[ii[k]][jj[k]];
    return out;
  };
  for (const auto& in : {loose(), medium_hv()}) {
    P20::Params p{};
    ASSERT_EQ(P20::setup(in, p), P20::Ok);
    Point<P20> a(p), b(p);
    Vec eps{}, sa, sb;
    double D[N][N];
    double worst = 0.0, peak = 0.0;
    for (int k = 1; k <= 120; ++k) {
      const int stage = k <= 5 ? 0 : 1;
      a.p.loadStage = b.p.loadStage = stage;
      if (k <= 5) {
        eps[2] = -100.0 / (p.refBulkModulus + 4.0 * p.refShearModulus / 3.0) * k / 5;
      } else {
        eps[3] = 2.5e-3 * std::sin(0.21 * k);
        eps[4] = 1.0e-3 * std::sin(0.13 * k);
        eps[0] = 2e-4 * std::sin(0.17 * k);
      }
      a.step(eps, sa, D);
      b.step(rotate(eps, true), sb, D);
      const Vec ra = rotate(sa, false);
      for (int i = 0; i < N; ++i) {
        worst = std::max(worst, std::abs(ra[i] - sb[i]));
        peak = std::max(peak, std::abs(sa[i]));
      }
    }
    std::printf("[ %s: rotated path against rotated stress: %.2e of the peak stress ]\n",
                in.hv != 0.0 ? "medium sand with Hv" : "loose sand", worst / peak);
    EXPECT_LE(worst, 1e-9 * peak);
  }
}

// The stress at the end of a constant-volume shear to 1 %, against the number of steps. The
// update divides each increment into sub-increments of 1e-5 octahedral shear strain (OpenSees'
// setSubStrainRate), so steps above that size give the same stress (to rounding), and steps
// below it converge at first order: halving the step halves the change.
TEST(PressureDependMultiYield02, StressConvergesWithTheStepSize) {
  for (const auto& in : {loose(), medium_hv()}) {
    P20::Params p{};
    ASSERT_EQ(P20::setup(in, p), P20::Ok);
    auto run = [&](int n) {
      Point<P20> pt(p);
      Vec eps = consolidate(pt, 100.0), sig;
      double D[N][N];
      for (int k = 1; k <= n; ++k) {
        eps[3] = 0.01 * k / n;
        pt.step(eps, sig, D);
      }
      return sig;
    };
    auto dist = [](const Vec& a, const Vec& b) {
      double d = 0.0;
      for (int i = 0; i < N; ++i) d = std::max(d, std::abs(a[i] - b[i]));
      return d;
    };
    const char* name = in.hv != 0.0 ? "medium sand with Hv" : "loose sand";
    const Vec fine = run(40960);
    const double peak = max_abs(fine.data(), N);
    // Steps of 5e-4 to 6e-5 in shear strain: above the sub-increment.
    const Vec s20 = run(20);
    double above = 0.0;
    for (int n : {40, 80, 160}) above = std::max(above, dist(run(n), s20));
    // Steps below the sub-increment: successive halvings.
    std::vector<Vec> small;
    const int counts[] = {1280, 2560, 5120, 10240, 20480};
    for (int n : counts) small.push_back(run(n));
    std::printf("[ %s: 20 to 160 steps within %.1e of each other and %.2e of 40960 steps; below the sub-increment "
                "the change per halving:",
                name, above / peak, dist(s20, fine) / peak);
    for (std::size_t k = 0; k + 1 < small.size(); ++k) {
      const double d = dist(small[k], small[k + 1]) / peak;
      std::printf(" %.2e", d);
      if (k > 0) {
        const double rate = dist(small[k - 1], small[k]) / dist(small[k], small[k + 1]);
        EXPECT_GT(rate, 1.6) << name << " " << counts[k];
        EXPECT_LT(rate, 2.5) << name << " " << counts[k];
      }
    }
    std::printf(" ]\n");
    EXPECT_LE(above, 1e-12 * peak) << name;
    EXPECT_LE(dist(s20, fine), 5e-3 * peak) << name;
  }
}

// Without volumetric plastic flow (no contraction or dilation, no Hv) a constant-volume simple
// shear keeps the confinement, and the closed forms of setUpSurfaces hold: elastic, tau12 = G
// gamma12, until the octahedral shear stress tau_oct = sqrt(2/3) tau12 reaches the first surface
// (peak / N), and on the failure surface tau_oct = peak = sqrt(2) / 3 Mnys (p' + residualPress),
// Mnys = 6 sin(phi) / (3 - sin(phi)), at the reference confinement (computed here from the input).
// In between the response follows the hyperbola tau_oct = G gr g / (gr + g) (g_oct = sqrt(2/3)
// gamma12) that the surfaces are fitted to; it is not the hyperbola's polyline, since the
// surfaces' normals have a volumetric part that the plastic modulus does not account for
// (OpenSees' formulation), and the test reports the distance.
TEST(PressureDependMultiYield02, MonotonicShearFollowsTheBackbone) {
  P20::Input in = loose();
  in.contractionParam1 = in.contractionParam3 = in.dilationParam1 = in.dilationParam3 = 0.0;
  in.phaseTransformAng = in.frictionAng;
  P20::Params p{};
  ASSERT_EQ(P20::setup(in, p), P20::Ok);
  const double G = in.refShearModul, pi = 3.14159265358979;
  const double sinPhi = std::sin(in.frictionAng * pi / 180.), Mnys = 6. * sinPhi / (3. - sinPhi);
  double residual = 2 * in.cohesi / Mnys;
  if (residual < 0.0001 * in.atm) residual = 0.0001 * in.atm;
  const double peak = std::sqrt(2.) * (in.refPress + residual) * Mnys / 3.;
  const double gr = in.peakShearStra * peak / (G * in.peakShearStra - peak);
  const int ns = in.numberOfYieldSurf;
  // Isotropic consolidation to the reference pressure, so the modulus factor is 1.
  Point<P20> pt(p);
  Vec eps{}, sig;
  double D[N][N];
  pt.p.loadStage = 0;
  for (int k = 1; k <= 5; ++k) {
    eps[0] = eps[1] = eps[2] = -in.refPress / (3.0 * in.refBulkModul) * k / 5;
    pt.step(eps, sig, D);
  }
  pt.p.loadStage = 1;
  const double p0 = (sig[0] + sig[1] + sig[2]) / 3.0;
  const double c = std::sqrt(2.0 / 3.0);
  // Elastic to the first surface: tau_oct = peak / N at g_oct = peak / (N G).
  const double g1 = peak / ns / G / c;
  double worst_elastic = 0.0;
  for (int k = 1; k <= 10; ++k) {
    eps[3] = 0.999 * g1 * k / 10;
    pt.step(eps, sig, D);
    worst_elastic = std::max(worst_elastic, std::abs(sig[3] - G * eps[3]) / (G * eps[3]));
    ASSERT_EQ(pt.C[P20::STATE::ACTIVE], 0.0) << k;
  }
  eps[3] = 1.001 * g1;
  pt.step(eps, sig, D);
  EXPECT_EQ(pt.C[P20::STATE::ACTIVE], 1.0);
  // To 20 % in steps of 1e-5: the hyperbola, then the failure surface.
  double worst_hyp = 0.0, worst_p = 0.0, worst_fail = 0.0, d33_fail = 0.0;
  for (int k = 1; k <= 20000; ++k) {
    eps[3] = 1.001 * g1 + (0.2 - 1.001 * g1) * k / 20000;
    pt.step(eps, sig, D);
    const double t_oct = c * sig[3], g = c * eps[3];
    worst_p = std::max(worst_p, std::abs((sig[0] + sig[1] + sig[2]) / 3.0 - p0) / std::abs(p0));
    if (pt.C[P20::STATE::ACTIVE] < ns) {
      worst_hyp = std::max(worst_hyp, std::abs(t_oct / (G * gr * g / (gr + g)) - 1.0));
    } else {
      worst_fail = std::max(worst_fail, std::abs(t_oct - peak) / peak);
      d33_fail = D[3][3] / G;
    }
  }
  EXPECT_EQ(pt.C[P20::STATE::ACTIVE], static_cast<double>(ns));
  std::printf("[ backbone: elastic within %.1e of G gamma; on the failure surface tau_oct within %.1e of the "
              "closed form; between, within %.3f of the hyperbola; confinement kept within %.1e; the tangent's "
              "shear stiffness on the failure surface %.3f G ]\n",
              worst_elastic, worst_fail, worst_hyp, worst_p, d33_fail);
  EXPECT_LE(worst_elastic, 1e-12);
  EXPECT_LE(worst_fail, 1e-12);
  EXPECT_LE(worst_hyp, 0.05);  // measured 0.036
  EXPECT_LE(worst_p, 1e-12);
}

// Larger buckets give the same bits; the stability tangent is the elastic one at the committed
// confinement.
TEST(PressureDependMultiYield02, BucketsAndStabilityTangent) {
  P20::Params p{};
  P40::Params q{};
  ASSERT_EQ(P20::setup(medium_hv(), p), P20::Ok);
  ASSERT_EQ(P40::setup(medium_hv(), q), P40::Ok);
  Point<P20> a(p);
  Point<P40> b(q);
  Vec ea = consolidate(a, 150.0), eb = consolidate(b, 150.0), sa, sb;
  double Da[N][N], Db[N][N];
  for (int k = 1; k <= 60; ++k) {
    ea[3] = eb[3] = 4e-3 * std::sin(0.25 * k);
    a.step(ea, sa, Da);
    b.step(eb, sb, Db);
    ASSERT_EQ(std::memcmp(sa.data(), sb.data(), sizeof sa), 0) << k;
    ASSERT_EQ(std::memcmp(Da, Db, sizeof Da), 0) << k;
  }
  double S[N][N], R[N][N];
  P20::stability_tangent(a.p, {a.C.data(), 1}, S);
  P20::stability_reference(a.p, R);
  const double f = P20::stability_scale(a.p, {a.C.data(), 1});
  const double pm = a.C[P20::STATE::STRESS + femorax::soil::T2::VOL];
  const double want = std::pow((pm - p.residualPress) / (p.refPressure - p.residualPress), p.pressDependCoeff);
  EXPECT_DOUBLE_EQ(f, std::max(want, 1e-10));
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) EXPECT_DOUBLE_EQ(S[i][j], f * R[i][j]);
  a.p.loadStage = 0;
  EXPECT_EQ(P20::stability_scale(a.p, {a.C.data(), 1}), 1.0);
}

}  // namespace
