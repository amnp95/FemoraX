// ManzariDafalias (3D): the formulation, without OpenSees (the comparison with OpenSees is
// test_manzari_dafalias_reference.cpp). Dafalias and Manzari (2004), J. Eng. Mech. 130(6),
// 622-634, with their Toyoura sand constants (Table 1; kPa): the critical state at large
// strain (q / p = Mc in compression, c Mc in extension, psi = 0), the elastic stage and the
// elastic range against closed forms, the yield surface, objectivity, step-size convergence,
// the stage switch, the contract's state handling (the committed buffer is never written, a
// trial can be repeated or discarded), and two measured properties of OpenSees' formulation
// that FemoraX keeps (docs/deviations.md, "ManzariDafalias"): absolute tolerances and
// constants that make the response depend on the units, and the void ratio of the
// sub-steps.

#include "physics/materials/manzari_dafalias.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using M = femorax::ManzariDafalias;
using A6 = std::array<double, 6>;
constexpr double kPi = 3.14159265358979323846;

// Toyoura sand (Dafalias and Manzari 2004, Table 1), stresses in kPa unless P_atm says otherwise.
M::Input toyoura(double e_init, double P_atm = 100.0) {
  M::Input in{};
  in.G0 = 125;
  in.nu = 0.05;
  in.e_init = e_init;
  in.Mc = 1.25;
  in.c = 0.712;
  in.lambda_c = 0.019;
  in.e0 = 0.934;
  in.ksi = 0.7;
  in.P_atm = P_atm;
  in.m = 0.01;
  in.h0 = 7.05;
  in.ch = 0.968;
  in.nb = 1.1;
  in.A0 = 0.704;
  in.nd = 3.5;
  in.z_max = 4;
  in.cz = 600;
  in.Rho = 1.95;
  return in;
}
M::Params params(const M::Input& in, int stage = 0) {
  M::Params p{};
  EXPECT_EQ(M::setup(in, p), M::Ok);
  p.loadStage = stage;
  return p;
}

// One point: committed and trial buffers (contiguous), update then commit.
struct Point {
  M::Params p;
  std::vector<double> C, T;
  double sig[6], D[6][6];
  explicit Point(const M::Params& pp) : p(pp), C(M::NSTATE), T(M::NSTATE) {
    M::initial_state(p, {C.data(), 1});
    M::initial_state(p, {T.data(), 1});
  }
  void trial(const A6& e, int stage) {
    p.loadStage = stage;
    M::update(p, {C.data(), 1}, {T.data(), 1}, e.data(), sig, D);
  }
  void step(const A6& e, int stage) {
    trial(e, stage);
    std::swap(C, T);
  }
  // p and q of the last stress (compression positive).
  double pq(double& q) const {
    double s[6];
    for (int i = 0; i < 6; ++i) s[i] = -sig[i];
    const double pm = (s[0] + s[1] + s[2]) / 3;
    const double d0 = s[0] - pm, d1 = s[1] - pm, d2 = s[2] - pm;
    q = std::sqrt(1.5 * (d0 * d0 + d1 * d1 + d2 * d2 + 2 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5])));
    return pm;
  }
};

double elastic_K(const M::Params& p) {
  double K, G;
  M::GetElasticModuli(p, femorax::md::zero6(), 0, K, G);
  return K;
}

// Isotropic consolidation to p0 in the elastic stage (10 steps).
A6 consolidate(Point& w, double p0) {
  const double ev = -p0 / elastic_K(w.p);
  A6 eps{};
  for (int k = 1; k <= 10; ++k) {
    for (int i = 0; i < 3; ++i) eps[i] = ev / 3 * k / 10;
    w.step(eps, 0);
  }
  return eps;
}

// Undrained (isochoric) triaxial compression (eaxial < 0) or extension in n steps from e0.
void triaxial(Point& w, const A6& e0, double eaxial, int n) {
  for (int k = 1; k <= n; ++k) {
    const double a = eaxial * k / n;
    A6 eps = e0;
    eps[0] += -0.5 * a;
    eps[1] += -0.5 * a;
    eps[2] += a;
    w.step(eps, 1);
  }
}

// A random walk in all six strain components with reversals (after consolidation to p0).
std::vector<A6> random_walk(const M::Params& p, double p0, int n, std::uint64_t seed, double size = 1.5e-4) {
  std::vector<A6> path;
  const double ev = -p0 / elastic_K(p);
  A6 eps{}, dir{};
  for (int k = 1; k <= 10; ++k) {
    for (int i = 0; i < 3; ++i) eps[i] = ev / 3 * k / 10;
    path.push_back(eps);
  }
  std::uint64_t s = seed;
  auto rnd = [&] {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(s >> 11) * (2.0 / 9007199254740992.0) - 1.0;
  };
  for (int k = 0; k < n; ++k) {
    if (k % 12 == 0)
      for (auto& d : dir) d = size * rnd();
    if (k % 24 == 12)
      for (auto& d : dir) d = -d;
    const double tr = (dir[0] + dir[1] + dir[2]) / 3;
    for (int i = 0; i < 3; ++i) eps[i] += dir[i] - 0.8 * tr;
    for (int i = 3; i < 6; ++i) eps[i] += dir[i];
    path.push_back(eps);
  }
  return path;
}

// The yield function of the committed state (an independent evaluation).
double yield_of(const M::Params& p, const std::vector<double>& c) {
  using namespace femorax::md;
  V6 sig, alpha;
  for (int i = 0; i < 6; ++i) {
    sig[i] = c[M::STATE::SIG + i];
    alpha[i] = c[M::STATE::ALPHA + i];
  }
  const double pm = GetTrace(sig) / 3 + p.Presidual;
  const V6 s = GetDevPart(sig) - pm * alpha;
  return GetNorm_Contr(s) - std::sqrt(2.0 / 3.0) * p.m * pm;
}

TEST(ManzariDafalias, ConstantsAndSetup) {
  EXPECT_EQ(femorax::md::root23, std::sqrt(2.0 / 3.0));
  EXPECT_EQ(femorax::md::kSqrt1_5, std::sqrt(1.5));
  EXPECT_EQ(femorax::md::kSqrt6, std::sqrt(6.0));
  EXPECT_EQ(femorax::md::kSqrt13_5, std::sqrt(13.5));
  static_assert(femorax::Material<M>);
  static_assert(femorax::SplitMaterial<M>);
  static_assert(femorax::ScaledStability<M>);
  M::Params p{};
  auto in = toyoura(0.8);
  EXPECT_EQ(M::setup(in, p), M::Ok);
  EXPECT_EQ(p.loadStage, 1);  // OpenSees' default stage
  EXPECT_EQ(p.Pmin, 1.0e-4 * 100.0);
  EXPECT_EQ(p.Presidual, 1.0e-2 * 100.0);
  // Ported: IntScheme 1 and every value OpenSees' switch sends to ModifiedEuler; TanType 0.
  for (int s : {1, 10, 11, 44, -1}) {
    in.IntScheme = s;
    EXPECT_EQ(M::setup(in, p), M::Ok) << s;
  }
  for (int s : {0, 2, 3, 4, 5, 6, 7, 8, 9, 45}) {
    in.IntScheme = s;
    EXPECT_EQ(M::setup(in, p), M::UnsupportedScheme) << s;
  }
  in.IntScheme = 1;
  for (int t : {1, 2}) {
    in.TanType = t;
    EXPECT_EQ(M::setup(in, p), M::UnsupportedTangent) << t;
  }
  in.TanType = 0;
  for (double nu : {0.5, 0.6, -1.0}) {
    auto bad = in;
    bad.nu = nu;
    EXPECT_EQ(M::setup(bad, p), M::BadInput) << nu;
  }
  auto bad = in;
  bad.P_atm = 0;
  EXPECT_EQ(M::setup(bad, p), M::BadInput);
  bad = in;
  bad.c = 0;
  EXPECT_EQ(M::setup(bad, p), M::BadInput);
  bad = in;
  bad.G0 = std::nan("");
  EXPECT_EQ(M::setup(bad, p), M::BadInput);
}

// The committed buffer is never written; an update repeated from the same committed state
// gives the same bits; a discarded trial changes nothing (OpenSees' revertToLastCommit is
// empty: its trial values persist, which FemoraX's state cannot show).
TEST(ManzariDafalias, CommittedNeverWrittenAndTrialsRepeatable) {
  const auto p = params(toyoura(0.8));
  const auto path = random_walk(p, 100, 150, 3);
  Point a(p), b(p);
  for (std::size_t k = 0; k < path.size(); ++k) {
    const int stage = k < 10 ? 0 : 1;
    const std::vector<double> before = a.C;
    a.trial(path[k], stage);
    EXPECT_EQ(a.C, before) << "step " << k;
    const std::vector<double> t1 = a.T;
    double s1[6];
    std::copy(a.sig, a.sig + 6, s1);
    a.trial(path[k], stage);
    EXPECT_EQ(a.T, t1) << "step " << k;
    for (int i = 0; i < 6; ++i) EXPECT_EQ(a.sig[i], s1[i]);
    std::swap(a.C, a.T);
    // b: a discarded trial three times the increment first.
    if (k % 3 == 2) {
      A6 pre = path[k];
      for (int i = 0; i < 6; ++i) pre[i] = path[k - 1][i] + 3.0 * (path[k][i] - path[k - 1][i]);
      b.trial(pre, stage);
    }
    b.step(path[k], stage);
    EXPECT_EQ(b.C, a.C) << "step " << k;
  }
}

// Stage 0: linear isotropic elasticity with G = G0 P_atm (2.97 - e)^2 / (1 + e) and
// K = 2 (1 + nu) / (3 (1 - 2 nu)) G, whatever the path; the tangent is that stiffness.
TEST(ManzariDafalias, ElasticStageIsLinearElasticity) {
  const auto p = params(toyoura(0.735), 0);
  const double G = 125 * 100 * std::pow(2.97 - 0.735, 2) / 1.735, K = 2 * 1.05 / (3 * 0.9) * G;
  Point w(p);
  std::uint64_t s = 11;
  auto rnd = [&] {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(s >> 11) * (2.0 / 9007199254740992.0) - 1.0;
  };
  A6 eps{};
  double worst = 0;
  for (int k = 0; k < 60; ++k) {
    for (auto& e : eps) e += 2e-4 * rnd();
    w.step(eps, 0);
    const double ev = eps[0] + eps[1] + eps[2];
    for (int i = 0; i < 6; ++i) {
      const double want = i < 3 ? K * ev + 2 * G * (eps[i] - ev / 3) : G * eps[i];
      worst = std::max(worst, std::abs(w.sig[i] - want) / (G * 1e-3));
    }
    EXPECT_NEAR(w.D[0][0], K + 4 * G / 3, 1e-10 * G);
    EXPECT_NEAR(w.D[0][1], K - 2 * G / 3, 1e-10 * G);
    EXPECT_NEAR(w.D[3][3], G, 1e-10 * G);
    EXPECT_EQ(w.D[3][4], 0.0);
  }
  EXPECT_LT(worst, 1e-12);
}

// Stage 1, isotropic compression from zero stress: the stress ratio stays zero, so every step
// is elastic, with the bulk modulus of the step's start, K(p) = K_ref sqrt(p / P_atm): the
// forward Euler scheme of dp / d(ev) = K_ref sqrt(p / P_atm), whose solution is
// sqrt(p) = sqrt(p1) + K_ref (ev - ev1) / (2 sqrt(P_atm)). First-order convergence.
TEST(ManzariDafalias, IsotropicCompressionConvergesToTheClosedForm) {
  const auto p = params(toyoura(0.8), 1);
  const double Kref = elastic_K(p);
  const double ev1 = 1e-4, ev_end = 3e-3;
  std::vector<double> err;
  for (int n : {50, 100, 200, 400, 800}) {
    Point w(p);
    A6 eps{};
    for (int i = 0; i < 3; ++i) eps[i] = -ev1 / 3;
    w.step(eps, 1);
    double q;
    const double p1 = w.pq(q);
    for (int k = 1; k <= n; ++k) {
      const double ev = ev1 + (ev_end - ev1) * k / n;
      for (int i = 0; i < 3; ++i) eps[i] = -ev / 3;
      w.step(eps, 1);
      EXPECT_EQ(w.T[M::STATE::FABRIC], 0.0);
    }
    const double pend = w.pq(q);
    EXPECT_LT(q, 1e-9 * pend);
    const double exact = std::pow(std::sqrt(p1) + Kref * (ev_end - ev1) / (2 * std::sqrt(100.0)), 2);
    err.push_back(std::abs(pend - exact) / exact);
  }
  for (std::size_t i = 1; i < err.size(); ++i) EXPECT_NEAR(err[i - 1] / err[i], 2.0, 0.1);
  EXPECT_LT(err.back(), 2e-3);
  std::printf("isotropic compression, relative error at 50 ... 800 steps: %.2e %.2e %.2e %.2e %.2e\n", err[0], err[1],
              err[2], err[3], err[4]);
}

// TanType 0 (OpenSees' default) returns the elastic stiffness the step used (mCe). Inside the
// yield surface that is the exact derivative of the stress (an elastic step is linear in the
// strain increment); in plastic loading the derivative is softer.
TEST(ManzariDafalias, TangentIsTheStepsElasticStiffness) {
  const auto p = params(toyoura(0.8));
  Point w(p);
  const A6 e0 = consolidate(w, 100);
  // Load in shear (plastic), commit.
  A6 eps = e0;
  for (int k = 1; k <= 20; ++k) {
    eps[5] = 2e-3 * k / 20;
    w.step(eps, 1);
  }
  const double Kc = w.C[M::STATE::K], Gc = w.C[M::STATE::G];
  // Central differences around a small unloading (elastic) and a loading (plastic) increment.
  for (double dg : {-1e-5, 1e-5}) {
    A6 base = eps;
    base[5] += dg;
    double Dfd[6][6], Dret[6][6];
    w.trial(base, 1);
    std::copy(&w.D[0][0], &w.D[0][0] + 36, &Dret[0][0]);
    const double h = 1e-9;
    for (int j = 0; j < 6; ++j) {
      A6 ep = base, em = base;
      ep[j] += h;
      em[j] -= h;
      double sp[6];
      w.trial(ep, 1);
      std::copy(w.sig, w.sig + 6, sp);
      w.trial(em, 1);
      for (int i = 0; i < 6; ++i) Dfd[i][j] = (sp[i] - w.sig[i]) / (2 * h);
    }
    // The returned tangent: GetStiffness(K, G) of commitState's moduli.
    EXPECT_NEAR(Dret[0][0], Kc + 4.0 / 3.0 * Gc, 1e-12 * Gc);
    EXPECT_NEAR(Dret[5][5], Gc, 1e-12 * Gc);
    if (dg < 0) {
      for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) EXPECT_NEAR(Dfd[i][j], Dret[i][j], 1e-5 * Gc) << i << " " << j;
    } else {
      EXPECT_LT(Dfd[5][5], 0.9 * Dret[5][5]);
      std::printf("plastic shear loading: d tau / d gamma %.6g, returned tangent (mCe) %.6g, ratio %.4f\n", Dfd[5][5],
                  Dret[5][5], Dfd[5][5] / Dret[5][5]);
    }
  }
}

// After every committed step the stress is on (within TolF) or inside the yield surface,
// along random walks of every stage-1 path of three sands; the tangent is positive definite.
TEST(ManzariDafalias, StressOnOrInsideTheYieldSurface) {
  int plastic = 0, total = 0;
  double fmax = -1e300;
  for (double e : {0.735, 0.8, 0.93}) {
    const auto p = params(toyoura(e));
    for (std::uint64_t seed : {1u, 2u, 3u}) {
      const auto path = random_walk(p, 100, 200, seed, 3e-4);
      Point w(p);
      for (std::size_t k = 0; k < path.size(); ++k) {
        w.step(path[k], k < 10 ? 0 : 1);
        if (k < 10) continue;
        const double f = yield_of(p, w.C);
        fmax = std::max(fmax, f);
        EXPECT_LE(f, p.TolF) << "e " << e << " seed " << seed << " step " << k;
        plastic += f > -p.TolF;
        ++total;
        EXPECT_GT(w.D[3][3], 0.0);
        EXPECT_GT(w.D[0][0] - w.D[0][1], 0.0);
        EXPECT_GT(w.D[0][0] + 2 * w.D[0][1], 0.0);
      }
    }
  }
  std::printf("yield surface: %d of %d committed stage-1 steps on the surface, largest f %.2e\n", plastic, total, fmax);
  EXPECT_GT(plastic, total / 4);
}

// Rotating the strain path rotates the stress (isotropy), to rounding.
TEST(ManzariDafalias, ObjectiveUnderRotation) {
  const double a = 0.7, b = 0.4, c = 1.1;
  const double Rz[3][3] = {{std::cos(a), -std::sin(a), 0}, {std::sin(a), std::cos(a), 0}, {0, 0, 1}};
  const double Rx[3][3] = {{1, 0, 0}, {0, std::cos(b), -std::sin(b)}, {0, std::sin(b), std::cos(b)}};
  const double Ry[3][3] = {{std::cos(c), 0, std::sin(c)}, {0, 1, 0}, {-std::sin(c), 0, std::cos(c)}};
  double Q2[3][3] = {}, Q[3][3] = {};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) Q2[i][j] += Rz[i][k] * Rx[k][j];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) Q[i][j] += Q2[i][k] * Ry[k][j];
  auto rot = [&](const double* v, double* out, bool strain) {
    const double h = strain ? 0.5 : 1.0;
    const double T[3][3] = {{v[0], h * v[3], h * v[5]}, {h * v[3], v[1], h * v[4]}, {h * v[5], h * v[4], v[2]}};
    double R[3][3] = {};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 3; ++k)
          for (int l = 0; l < 3; ++l) R[i][j] += Q[i][k] * T[k][l] * Q[j][l];
    const double g = strain ? 2.0 : 1.0;
    out[0] = R[0][0];
    out[1] = R[1][1];
    out[2] = R[2][2];
    out[3] = g * R[0][1];
    out[4] = g * R[1][2];
    out[5] = g * R[2][0];
  };
  for (double e : {0.735, 0.93}) {
    const auto p = params(toyoura(e));
    const auto path = random_walk(p, 100, 200, 7);
    Point w0(p), w1(p);
    double worst = 0, smax = 0;
    for (std::size_t k = 0; k < path.size(); ++k) {
      const int stage = k < 10 ? 0 : 1;
      w0.step(path[k], stage);
      A6 er;
      rot(path[k].data(), er.data(), true);
      w1.step(er, stage);
      double sr[6];
      rot(w0.sig, sr, false);
      for (int i = 0; i < 6; ++i) {
        worst = std::max(worst, std::abs(sr[i] - w1.sig[i]));
        smax = std::max(smax, std::abs(w0.sig[i]));
      }
    }
    EXPECT_LT(worst / smax, 1e-11) << "e " << e;
    std::printf("objectivity, e %.3f: largest difference %.2e of the largest stress\n", e, worst / smax);
  }
}

// Undrained compression to 3 % axial strain: the deviator converges at first order in the
// step (the scheme lags the moduli, alpha_in and the void ratio by one step).
TEST(ManzariDafalias, StepSizeConvergence) {
  for (double e : {0.735, 0.93}) {
    std::vector<double> q;
    const std::vector<int> ns = {50, 100, 200, 400, 800, 6400};
    for (int n : ns) {
      Point w(params(toyoura(e)));
      const A6 e0 = consolidate(w, 100);
      triaxial(w, e0, -0.03, n);
      q.push_back(w.sig[2] - w.sig[0]);
    }
    std::vector<double> err;
    for (std::size_t i = 0; i + 1 < q.size(); ++i) err.push_back(std::abs(q[i] - q.back()) / std::abs(q.back()));
    for (std::size_t i = 1; i < err.size(); ++i) {
      EXPECT_GT(err[i - 1] / err[i], 1.4) << "e " << e << " n " << ns[i];
      EXPECT_LT(err[i - 1] / err[i], 3.0) << "e " << e << " n " << ns[i];
    }
    EXPECT_LT(err.back(), 2e-3);
    std::printf("undrained compression, e %.3f: relative error of q at 50 ... 800 steps: %.2e %.2e %.2e %.2e %.2e\n", e,
                err[0], err[1], err[2], err[3], err[4]);
  }
}

// Dafalias and Manzari (2004): at large strain the sand reaches the critical state, with
// q / p = M = g(theta) Mc (Mc in compression, c Mc in extension) and psi = 0
// (e = e0 - lambda_c (p / P_atm)^ksi). In OpenSees' form p is the mean stress plus
// Presidual = 0.01 P_atm, and e follows the volumetric strain from e_init.
TEST(ManzariDafalias, CriticalStateAtLargeStrain) {
  struct Case {
    double e, eaxial, M;
  };
  const Case cases[] = {{0.735, -0.4, 1.25}, {0.833, -0.4, 1.25}, {0.93, -0.6, 1.25}, {0.735, 0.4, 0.712 * 1.25},
                        {0.93, 0.4, 0.712 * 1.25}};
  for (const auto& cs : cases) {
    const auto p = params(toyoura(cs.e));
    Point w(p);
    const A6 e0 = consolidate(w, 100);
    double pmin = 1e300;
    for (int k = 1; k <= 6000; ++k) {
      const double a = cs.eaxial * k / 6000;
      A6 eps = e0;
      eps[0] += -0.5 * a;
      eps[1] += -0.5 * a;
      eps[2] += a;
      w.step(eps, 1);
      double q;
      pmin = std::min(pmin, w.pq(q));
    }
    double q;
    const double pm = w.pq(q), pr = pm + p.Presidual;
    const double tr = -(e0[0] + e0[1] + e0[2]);  // compression positive
    const double void_ratio = p.e_init - (1 + p.e_init) * tr;
    const double psi = void_ratio - (p.e0 - p.lambda_c * std::pow(pr / p.P_atm, p.ksi));
    std::printf("critical state, e %.3f, %s: p %.5g q %.5g q / (p + Presidual) %.5f (M %.4f) psi %.2e, p min %.4g\n",
                cs.e, cs.eaxial < 0 ? "compression" : "extension", pm, q, q / pr, cs.M, psi, pmin);
    EXPECT_NEAR(q / pr, cs.M, 2e-3 * cs.M) << cs.e;
    EXPECT_LT(std::abs(psi), 1e-3) << cs.e;
    // Dense sand dilates after phase transformation, loose sand contracts.
    if (cs.e < 0.8) {
      EXPECT_GT(pm, 10 * 100.0);
    }
    if (cs.e > 0.9) {
      EXPECT_LT(pm, 0.7 * 100.0);
    }
  }
}

// The stage switch (updateMaterialStage 1): Elastic2Plastic raises Mc to 1.1 times the stress
// ratio when the elastic stage left the stress beyond Mc, and replaces a stress of
// p < Pmin by Pmin I with alpha = 0. Switching back to 0 is linear elasticity again.
TEST(ManzariDafalias, StageSwitch) {
  {
    const auto p = params(toyoura(0.735));
    Point w(p);
    A6 eps = consolidate(w, 50);
    for (int k = 1; k <= 8; ++k) {
      eps[5] = 1.2e-2 * k / 8;
      w.step(eps, 0);
    }
    using namespace femorax::md;
    V6 s;
    for (int i = 0; i < 6; ++i) s[i] = w.C[M::STATE::SIG + i];
    const double curM = std::sqrt(1.5) * GetNorm_Contr(GetDevPart(s)) / (GetTrace(s) / 3 + p.Presidual);
    ASSERT_GT(curM, p.Mc);
    EXPECT_EQ(w.C[M::STATE::MC], p.Mc);
    w.step(eps, 1);  // no strain increment: the switch alone
    EXPECT_NEAR(w.C[M::STATE::MC], 1.1 * curM, 1e-14 * curM);
    for (int i = 0; i < 6; ++i) EXPECT_EQ(w.C[M::STATE::SIG + i], s[i]);  // the stress itself is kept
    w.step(eps, 1);
    EXPECT_EQ(w.C[M::STATE::MC], w.T[M::STATE::MC]);  // once only
  }
  {
    const auto p = params(toyoura(0.735));
    Point w(p);
    A6 eps{};
    eps[0] = 1e-7;  // tension
    w.step(eps, 0);
    w.step(eps, 1);
    for (int i = 0; i < 6; ++i) {
      EXPECT_EQ(w.C[M::STATE::SIG + i], i < 3 ? p.Pmin : 0.0);
      EXPECT_EQ(w.C[M::STATE::ALPHA + i], 0.0);
    }
  }
}

// The stable step's tangent: in stage 1 the stiffness the next step starts from,
// GetStiffness(K, G) of the committed moduli; in stage 0 the constant elastic stiffness.
TEST(ManzariDafalias, StabilityTangentIsTheNextStepsElasticStiffness) {
  const auto p0 = params(toyoura(0.8));
  Point w(p0);
  const auto path = random_walk(p0, 100, 60, 5);
  for (std::size_t k = 0; k < path.size(); ++k) w.step(path[k], k < 10 ? 0 : 1);
  auto p = w.p;
  double S[6][6], R[6][6];
  const femorax::Strided<const double> c{w.C.data(), 1};
  M::stability_tangent(p, c, S);
  const auto C = femorax::md::GetStiffness(w.C[M::STATE::K], w.C[M::STATE::G]);
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) EXPECT_NEAR(S[i][j], C.m[i][j], 1e-14 * C.m[0][0]);
  M::stability_reference(p, R);
  const double s = M::stability_scale(p, c);
  EXPECT_NEAR(s, w.C[M::STATE::G] / R[3][3], 1e-15 * s);
  p.loadStage = 0;
  EXPECT_EQ(M::stability_scale(p, c), 1.0);
  double E[6][6];
  M::stability_tangent(p, c, E);
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) EXPECT_EQ(E[i][j], R[i][j]);
  // The next elastic-stage step uses exactly that stiffness.
  A6 eps = path.back();
  eps[3] += 1e-5;
  w.trial(eps, 0);
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) EXPECT_EQ(w.D[i][j], R[i][j]);
}

// Recorders read OpenSees' getStress (-mSigma) and getStrain (-mEpsilon) of the committed
// state; the initial tangent is the stiffness at p = P_atm of a new material.
TEST(ManzariDafalias, RecordedValuesAndInitialTangent) {
  const auto p = params(toyoura(0.8));
  Point w(p);
  const auto path = random_walk(p, 100, 30, 8);
  for (std::size_t k = 0; k < path.size(); ++k) w.step(path[k], k < 10 ? 0 : 1);
  double sig[6], eps[6], scratch[M::NSTATE];
  const femorax::Strided<const double> c{w.C.data(), 1};
  M::recorded_stress(p, c, {scratch, 1}, path.back().data(), sig);
  M::recorded_strain(p, c, path.back().data(), eps);
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(sig[i], w.sig[i]);
    EXPECT_EQ(eps[i], path.back()[i]);
  }
  double D0[6][6];
  M::initial_tangent(p, D0);
  const double G = 125 * 100 * std::pow(2.97 - 0.8, 2) / 1.8;
  EXPECT_NEAR(D0[3][3], G, 1e-12 * G);
  Point fresh(params(toyoura(0.8), 1));
  double Dc[6][6];
  M::committed_tangent(fresh.p, {fresh.C.data(), 1}, Dc);
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) EXPECT_EQ(Dc[i][j], D0[i][j]);
}

// The predictor finishes elastic steps (the elastic stage, and a trial inside the yield
// surface) and sends plastic ones on; correct then gives update's bits.
TEST(ManzariDafalias, PredictorSplitsElasticAndPlasticSteps) {
  const auto p = params(toyoura(0.8));
  // Small increments, so that the first steps after each reversal stay inside the yield
  // surface (its width is 2 sqrt(2/3) m p, about 1.6 kPa here).
  const auto path = random_walk(p, 100, 240, 4, 1e-5);
  Point w(p);
  int elastic = 0, plastic = 0;
  for (std::size_t k = 0; k < path.size(); ++k) {
    const int stage = k < 10 ? 0 : 1;
    auto q = w.p;
    q.loadStage = stage;
    std::vector<double> T2(M::NSTATE, -1.0);
    double sig[6], D[6][6];
    const bool more = M::predict(femorax::SerialInner{}, q, {w.C.data(), 1}, {T2.data(), 1}, path[k].data(), sig, D);
    if (stage == 0) {
      EXPECT_FALSE(more);
    }
    if (more) M::correct(femorax::SerialInner{}, q, {w.C.data(), 1}, {T2.data(), 1}, path[k].data(), sig, D);
    if (stage == 1) (more ? plastic : elastic)++;
    w.step(path[k], stage);
    EXPECT_EQ(T2, w.C) << "step " << k;
    for (int i = 0; i < 6; ++i) EXPECT_EQ(sig[i], w.sig[i]);
  }
  std::printf("predictor: %d elastic and %d plastic stage-1 steps\n", elastic, plastic);
  EXPECT_GT(plastic, 100);
  EXPECT_GE(elastic, 5);
}

// The fixed bug (ManzariDafaliasInput::unloadingAlpha): OpenSees' alpha in an elastic sub-step
// of ModifiedEuler (3 dev / tr, no Presidual) throws loose sand driven near p = 0 out of the
// yield surface for good; FemoraX's (dev / (p + Presidual)) keeps it on the surface. Where p is
// large the two forms converge to the same answer as the step shrinks.
TEST(ManzariDafalias, UnloadingAlphaKeepsTheStressOnTheYieldSurface) {
  double fmax[2] = {-1e300, -1e300}, alpha_max[2] = {0, 0};
  for (int v = 0; v < 2; ++v) {
    auto in = toyoura(0.93);
    in.unloadingAlpha = v;
    const auto p = params(in);
    const auto path = random_walk(p, 100, 200, 2, 3e-4);  // OpenSees' file walk_to_zero_p
    Point w(p);
    for (std::size_t k = 0; k < path.size(); ++k) {
      w.step(path[k], k < 10 ? 0 : 1);
      if (k < 10) continue;
      using namespace femorax::md;
      V6 a;
      for (int i = 0; i < 6; ++i) a[i] = w.C[M::STATE::ALPHA + i];
      double pr = (w.C[M::STATE::SIG] + w.C[M::STATE::SIG + 1] + w.C[M::STATE::SIG + 2]) / 3 + p.Presidual;
      fmax[v] = std::max(fmax[v], yield_of(p, w.C) / pr);
      alpha_max[v] = std::max(alpha_max[v], GetNorm_Contr(a));
    }
  }
  std::printf("walk to p near 0: largest f / (p + Presidual) OpenSees' alpha %.3g (|alpha| up to %.3g), "
              "FemoraX's %.3g (|alpha| up to %.3g)\n", fmax[0], alpha_max[0], fmax[1], alpha_max[1]);
  EXPECT_GT(fmax[0], 100.0);
  EXPECT_GT(alpha_max[0], 10.0);
  EXPECT_LT(fmax[1], 1e-6);
  // Not within the bounding surface (about 1.0 here): elastic sub-steps carry alpha with the
  // stress ratio, in OpenSees as here (the dense file e2p_above_Mc reaches 12 in OpenSees).
  EXPECT_LT(alpha_max[1], 5.0);
  // Drained compression of dense sand: the two forms differ at a coarse step, agree at fine ones.
  for (int n : {100, 400}) {
    double q[2];
    for (int v = 0; v < 2; ++v) {
      auto in = toyoura(0.735);
      in.unloadingAlpha = v;
      Point w(params(in));
      const A6 e0 = consolidate(w, 100);
      for (int k = 1; k <= n; ++k) {
        const double a = -0.04 * k / n;
        A6 eps = e0;
        eps[0] += -0.35 * a;
        eps[1] += -0.35 * a;
        eps[2] += a;
        w.step(eps, 1);
      }
      q[v] = w.sig[2] - w.sig[0];
    }
    std::printf("drained compression, %d steps: q with OpenSees' alpha %.10g, FemoraX's %.10g\n", n, q[0], q[1]);
    if (n == 100) {
      EXPECT_NE(q[0], q[1]);
      EXPECT_LT(std::abs(q[0] - q[1]), 1e-3 * std::abs(q[0]));
    } else {
      EXPECT_EQ(q[0], q[1]);
    }
  }
}

// The unit of stress (docs/deviations.md): the same sand and strains in kPa, Pa, MPa and psi give
// the same stress, on a dense and a loose random walk. OpenSees' constants (TolF, the sub-step
// error's switch at a stress norm of 0.5, the dilatancy limit exp(7.6349 - 7.2713 p)) are numbers
// in kPa: its Pa and MPa models differ from its kPa model (reported) where loose sand softens.
// In a unit of 1 / 1024 kPa every stress is the kPa model's times a power of two, which rounds
// alike: the same bits, so no constant with a unit is left. In the other units the scaled numbers
// round differently, and the difference is the model's own sensitivity to rounding, measured here
// by the kPa model under strains changed by a relative 1e-15.
TEST(ManzariDafalias, TheResponseDoesNotDependOnTheUnitOfStress) {
  EXPECT_EQ(M::stress_unit(101.325), 1.0);
  EXPECT_EQ(M::stress_unit(100.0), 1.0);
  EXPECT_EQ(M::stress_unit(101.3), 1.0);
  EXPECT_EQ(M::stress_unit(1.0e5), 1000.0);
  EXPECT_EQ(M::stress_unit(101325.0), 1000.0);
  EXPECT_DOUBLE_EQ(M::stress_unit(0.1), 1.0e-3);
  EXPECT_NEAR(M::stress_unit(14.6959488), 0.1450377, 1e-7);  // psi
  struct Unit {
    const char* name;
    double per_kPa;
  };
  const Unit units[] = {{"1/1024 kPa", 1024.0}, {"Pa", 1000.0}, {"MPa", 1.0e-3}, {"psi", 0.14503773773}};
  double os_worst = 0.0;
  for (double e : {0.735, 0.93}) {
    double rounding = 0;
    {
      const auto pk = params(toyoura(e, 101.325));
      const auto path = random_walk(pk, 100, 200, 9);
      Point a(pk), b(pk);
      double worst = 0, smax = 0;
      for (std::size_t k = 0; k < path.size(); ++k) {
        A6 x = path[k];
        for (int j = 0; j < 6; ++j) x[j] *= 1.0 + ((k + j) % 2 ? 1e-15 : -1e-15);
        a.step(path[k], k < 10 ? 0 : 1);
        b.step(x, k < 10 ? 0 : 1);
        for (int j = 0; j < 6; ++j) {
          worst = std::max(worst, std::abs(a.sig[j] - b.sig[j]));
          smax = std::max(smax, std::abs(a.sig[j]));
        }
      }
      rounding = worst / smax;
      std::printf("units: e %.3f, strains changed by 1e-15: the stress by %.2e of its largest value\n", e, rounding);
    }
    for (const auto& u : units) {
      double rel[2];
      for (int fixed = 0; fixed < 2; ++fixed) {
        auto ik = toyoura(e, 101.325), iu = toyoura(e, 101.325 * u.per_kPa);
        ik.scaleStressConstants = iu.scaleStressConstants = fixed;
        const auto pk = params(ik), pu = params(iu);
        const auto path = random_walk(pk, 100, 200, 9);
        Point wk(pk), wu(pu);
        double worst = 0, smax = 0;
        for (std::size_t k = 0; k < path.size(); ++k) {
          wk.step(path[k], k < 10 ? 0 : 1);
          wu.step(path[k], k < 10 ? 0 : 1);
          for (int j = 0; j < 6; ++j) {
            worst = std::max(worst, std::abs(wk.sig[j] - wu.sig[j] / u.per_kPa));
            smax = std::max(smax, std::abs(wk.sig[j]));
          }
        }
        rel[fixed] = worst / smax;
      }
      std::printf("units: kPa against %-10s, e %.3f: largest stress difference of the largest stress %.2e (OpenSees' "
                  "constants %.2e)\n", u.name, e, rel[1], rel[0]);
      if (u.per_kPa == 1024.0) EXPECT_EQ(rel[1], 0.0) << "e " << e;
      else EXPECT_LT(rel[1], 1e-5) << u.name << " e " << e;
      os_worst = std::max(os_worst, rel[0]);
    }
  }
  EXPECT_GT(os_worst, 1e-3);
}

// The void ratio of ModifiedEuler's sub-steps (docs/deviations.md). One update integrates the
// step's equations with the committed elastic moduli held, sub-stepped to a tolerance; the same
// equations in 4,000 updates (the moduli put back after each commit) are its reference. OpenSees
// takes the void ratio one strain increment too far, an error of the step's own size; FemoraX
// takes it at each evaluation's strain, and one update's error is the sub-steps' tolerance.
// Shear that compresses or dilates, dense to loose, steps of 1e-3 and 3e-3.
TEST(ManzariDafalias, TheSubstepsTakeTheirOwnVoidRatio) {
  double mean[2] = {0, 0}, worst[2] = {0, 0};
  int n = 0;
  for (double e : {0.735, 0.85, 0.93})
    for (double lateral : {-0.35, -0.45, -0.6, 0.3})
      for (double size : {1e-3, 3e-3}) {
        for (int v = 0; v < 2; ++v) {
          auto in = toyoura(e);
          in.substepVoidRatio = v;
          Point w(params(in));
          const A6 e0 = consolidate(w, 100);
          auto at = [&](double a) {
            A6 x = e0;
            x[0] += lateral * a;
            x[1] += lateral * a;
            x[2] += a;
            return x;
          };
          for (int k = 1; k <= 40; ++k) w.step(at(-5e-3 * k / 40), 1);
          Point one = w, fine = w;
          one.step(at(-5e-3 - size), 1);
          const double K = w.C[M::STATE::K], G = w.C[M::STATE::G];
          constexpr int N = 4000;
          for (int k = 1; k <= N; ++k) {
            fine.step(at(-5e-3 - size * k / N), 1);
            fine.C[M::STATE::K] = K;
            fine.C[M::STATE::G] = G;
          }
          double err = 0, big = 0;
          for (int i = 0; i < 6; ++i) {
            err = std::max(err, std::abs(one.sig[i] - fine.sig[i]));
            big = std::max(big, std::abs(fine.sig[i]));
          }
          mean[v] += std::log(err / big);
          worst[v] = std::max(worst[v], err / big);
        }
        ++n;
      }
  for (double& m : mean) m = std::exp(m / n);
  std::printf("sub-step void ratio, one update against its equations in 4,000: OpenSees' %.2e (largest %.2e), each "
              "evaluation's own %.2e (largest %.2e); geometric means of %d steps\n",
              mean[0], worst[0], mean[1], worst[1], n);
  EXPECT_LT(mean[1], 0.05 * mean[0]);
  EXPECT_LT(worst[1], 1e-3);
  // Isochoric paths: the trace of dStrain is zero (to rounding), the two forms agree.
  double q[2];
  for (int v = 0; v < 2; ++v) {
    auto in = toyoura(0.735);
    in.substepVoidRatio = v;
    Point w(params(in));
    const A6 e0 = consolidate(w, 100);
    triaxial(w, e0, -0.03, 60);
    q[v] = w.sig[2] - w.sig[0];
  }
  EXPECT_NEAR(q[0], q[1], 1e-10 * std::abs(q[1]));
}

}  // namespace
