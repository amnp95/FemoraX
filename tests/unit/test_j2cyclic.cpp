// J2CyclicBoundingSurface: the formulation (Borja and Amies 1994; Borja et al. 1999; Restrepo
// and Taborda 2018, eqs. 3-8) checked without OpenSees: elasticity, the bounding surface, the
// strength, closed forms of simple shear (monotonic and the steady cyclic loop), step-size
// convergence, objectivity, the tangent against finite differences, commit and revert, the
// stages, the viscous stress, and the fixes of OpenSees' bugs (the header lists them; the
// comparison with OpenSees is test_j2cyclic_reference.cpp).

#include "physics/materials/elastic_isotropic.hpp"
#include "physics/materials/j2_cyclic_bounding_surface.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

namespace {

using FX = femorax::J2CyclicBoundingSurface;
using OS = femorax::J2CyclicBoundingSurfaceOpenSees;
using V6 = std::array<double, 6>;

struct Mat {
  double G, K, su, h, m, chi, beta;
};
// kPa. nu = 0.3; h = G, m = 1: the closed forms below.
constexpr Mat kClay{10000.0, 2.0 * 10000.0 * 1.3 / (3.0 * 0.4), 50.0, 10000.0, 1.0, 0.0, 0.5};

template <class M>
typename M::Params params(const Mat& c) {
  typename M::Params p{};
  EXPECT_EQ(M::setup({c.G, c.K, c.su, 2.0, c.h, c.m, 0.0, c.chi, c.beta}, p), M::Ok);
  return p;
}

double R_of(const Mat& c) { return std::sqrt(8.0 / 3.0) * c.su; }
double a_of(const Mat& c) { return R_of(c) / std::sqrt(2.0); }  // simple-shear strength 2 su / sqrt(3)
double gr_of(const Mat& c) { return a_of(c) / c.G; }

// || dev(s) || with tensor shear components (OpenSees' vector_norm(., 1)).
double dev_norm(const double* s) {
  const double p = (s[0] + s[1] + s[2]) / 3.0;
  double q = 0.0;
  for (int i = 0; i < 6; ++i) q += i < 3 ? (s[i] - p) * (s[i] - p) : 2.0 * s[i] * s[i];
  return std::sqrt(q);
}

// A material point: committed and trial buffers (stride as given), commit by swapping.
template <class M>
struct Point {
  typename M::Params p;
  int stride;
  std::vector<double> a, b;
  femorax::Strided<double> C, T;
  explicit Point(const typename M::Params& pp, int s = 1)
      : p(pp), stride(s), a(M::NSTATE * s, 0.0), b(M::NSTATE * s, 0.0), C{a.data(), s}, T{b.data(), s} {
    M::initial_state(p, C);
    M::initial_state(p, T);
  }
  V6 sig{};
  double D[6][6] = {};
  typename M::Trace trace{};
  V6 step(const V6& eps, double dT = 0.0) {
    femorax::StepContext st{};
    st.dT = dT;
    trace = M::trace_update(st, p, C, T, eps.data(), sig.data(), D);
    return sig;
  }
  void commit() {
    if constexpr (std::is_same_v<M, OS>) {
      for (int k = 0; k < M::NSTATE; ++k) C[k] = T[k];  // OpenSees' members (see the header)
    } else {
      std::swap(C.base, T.base);
    }
  }
  V6 go(const V6& eps, double dT = 0.0) {
    step(eps, dT);
    commit();
    return sig;
  }
  double kappa() const { return C[M::STATE::KAPPA]; }
  double psi() const { return C[M::STATE::PSI]; }
  V6 committed_stress() const {
    V6 s;
    for (int i = 0; i < 6; ++i) s[i] = C[M::STATE::STRESS + i];
    return s;
  }
  // The image point s + kappa (s - s0) of the committed state, over R, minus 1.
  double surface_residual(double R) const {
    double sb[6];
    for (int i = 0; i < 6; ++i) {
      const double s = C[M::STATE::STRESS + i], s0 = C[M::STATE::SIGMA0 + i];
      sb[i] = s + kappa() * (s - s0);
    }
    return dev_norm(sb) / R - 1.0;
  }
};

V6 shear31(double g) { return {0, 0, 0, 0, 0, g}; }

std::uint64_t lcg_state = 1;
double rnd() {  // [-1, 1)
  lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
  return static_cast<double>(lcg_state >> 11) * (2.0 / 9007199254740992.0) - 1.0;
}

// ---- elasticity -------------------------------------------------------------------------

TEST(J2CyclicBoundingSurface, ElasticModuliAreIsotropicElasticity) {
  const auto p = params<FX>(kClay);
  double D[6][6], De[6][6];
  FX::initial_tangent(p, D);
  const double K = kClay.K, G = kClay.G;
  femorax::ElasticIsotropic::Params ep{9.0 * K * G / (3.0 * K + G), (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G)), 2.0};
  femorax::ElasticIsotropic::initial_tangent(ep, De);
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) EXPECT_NEAR(D[i][j], De[i][j], 1e-11 * K) << i << j;
  // OpenSees' m_Ce (bug 1): K + 2G/3 and K - G/3 in the normal block, G in shear.
  double Do[6][6];
  OS::initial_tangent(params<OS>(kClay), Do);
  EXPECT_NEAR(Do[0][0], K + 2.0 * G / 3.0, 1e-11 * K);
  EXPECT_NEAR(Do[0][1], K - G / 3.0, 1e-11 * K);
  EXPECT_NEAR(Do[3][3], G, 1e-11 * G);
  // The elastic stage: sigma = Ce eps; an oedometric strain gives K0 = nu / (1 - nu).
  auto q = p;
  q.loadStage = 0;
  Point<FX> pt(q);
  const V6 s = pt.go({0, 0, -1e-3, 0, 0, 0});
  EXPECT_NEAR(s[0] / s[2], ep.v / (1.0 - ep.v), 1e-14);
  EXPECT_NEAR(s[2], -1e-3 * (K + 4.0 * G / 3.0), 1e-12 * K);
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) EXPECT_EQ(pt.D[i][j], D[i][j]);
}

TEST(J2CyclicBoundingSurface, SetupRefusesWhatOpenSeesRefuses) {
  FX::Params p{};
  EXPECT_EQ(FX::setup({10000.0, -5000.0, 50, 2, 1, 1, 0, 0, 0.5}, p), FX::BadInput);  // Poisson's ratio 3.5
  EXPECT_EQ(FX::setup({10000.0, NAN, 50, 2, 1, 1, 0, 0, 0.5}, p), FX::BadInput);
  // Accepted by OpenSees, refused here: values outside the model.
  EXPECT_EQ(FX::setup({0.0, 30000.0, 50, 2, 1, 1, 0, 0, 0.5}, p), FX::BadInput);
  EXPECT_EQ(FX::setup({10000.0, 30000.0, 0.0, 2, 1, 1, 0, 0, 0.5}, p), FX::BadInput);
  EXPECT_EQ(FX::setup({10000.0, 30000.0, 50, 2, 0.0, 1, 0, 0, 0.5}, p), FX::BadInput);
  EXPECT_EQ(FX::setup({10000.0, 30000.0, 50, 2, 1, -1, 0, 0, 0.5}, p), FX::BadInput);
  EXPECT_EQ(FX::setup({10000.0, 30000.0, 50, 2, 1, 1, 0, -0.1, 0.5}, p), FX::BadInput);
  EXPECT_EQ(FX::setup({10000.0, 30000.0, 50, 2, 1, 1, 0, 0, 1.5}, p), FX::BadInput);
  ASSERT_EQ(FX::setup({10000.0, 30000.0, 50, 2, 1, 1, 0, 0, 0.5}, p), FX::Ok);
  EXPECT_EQ(p.loadStage, 1);  // OpenSees' m_ElastFlag starts at 1
  EXPECT_EQ(p.m_R, std::sqrt(8. / 3.) * 50.0);
  EXPECT_EQ(FX::density(p), 2.0);
}

// ---- state handling ---------------------------------------------------------------------

// A random multiaxial path through the three stages, with time steps.
std::vector<std::pair<int, V6>> stage_path(const Mat& c, int n) {
  lcg_state = 77;
  std::vector<std::pair<int, V6>> path;
  V6 e{};
  const double g = gr_of(c);
  for (int k = 0; k < n; ++k) {
    const int stage = k < n / 6 ? 0 : (k < n / 3 ? 2 : (k < 5 * n / 6 ? 1 : (k % 2 ? 1 : 2)));
    for (int i = 0; i < 6; ++i) e[i] += (k < n / 3 ? 0.02 : 0.25) * g * rnd();
    path.push_back({stage, e});
  }
  return path;
}

TEST(J2CyclicBoundingSurface, CommittedStateIsNeverWrittenAndTheTrialIsWrittenInFull) {
  const Mat c{kClay.G, kClay.K, kClay.su, kClay.h, 0.7, 0.01, 0.5};
  Point<FX> pt(params<FX>(c), 3);
  for (const auto& [stage, eps] : stage_path(c, 120)) {
    pt.p.loadStage = stage;
    const std::vector<double> before = pt.a.data() == pt.C.base ? pt.a : pt.b;
    // the trial buffer filled with NaN: every value must be written
    for (int k = 0; k < FX::NSTATE; ++k) pt.T[k] = NAN;
    pt.step(eps, 0.01);
    const V6 first = pt.sig;
    // a second trial from the same committed state (a revert) gives the same bits
    V6 other = eps;
    other[5] += 1e-3;
    pt.step(other, 0.01);
    pt.step(eps, 0.01);
    for (int i = 0; i < 6; ++i) EXPECT_EQ(std::memcmp(&first[i], &pt.sig[i], 8), 0);
    const std::vector<double>& after = pt.a.data() == pt.C.base ? pt.a : pt.b;
    EXPECT_EQ(std::memcmp(before.data(), after.data(), before.size() * 8), 0);
    for (int k = 0; k < FX::NSTATE; ++k) EXPECT_FALSE(std::isnan(pt.T[k])) << k;
    pt.commit();
    // the recorder's stress is the stress the step returned
    V6 rec;
    double scratch[FX::NSTATE];
    FX::recorded_stress(pt.p, pt.C, {scratch, 1}, eps.data(), rec.data());
    for (int i = 0; i < 6; ++i) EXPECT_EQ(rec[i], first[i]);
  }
}

template <class M>
std::vector<double> run_with_stride(const Mat& c, int stride) {
  Point<M> pt(params<M>(c), stride);
  std::vector<double> out;
  for (const auto& [stage, eps] : stage_path(c, 120)) {
    pt.p.loadStage = stage;
    pt.go(eps, 0.01);
    out.insert(out.end(), pt.sig.begin(), pt.sig.end());
    for (auto& row : pt.D) out.insert(out.end(), row, row + 6);
  }
  return out;
}

TEST(J2CyclicBoundingSurface, StridedStateGivesTheSameBits) {
  const Mat c{kClay.G, kClay.K, kClay.su, kClay.h, 1.5, 0.01, 1.0};
  const auto f1 = run_with_stride<FX>(c, 1), f5 = run_with_stride<FX>(c, 5);
  ASSERT_EQ(f1.size(), f5.size());
  EXPECT_EQ(std::memcmp(f1.data(), f5.data(), f1.size() * 8), 0);
  const auto o1 = run_with_stride<OS>(c, 1), o5 = run_with_stride<OS>(c, 5);
  EXPECT_EQ(std::memcmp(o1.data(), o5.data(), o1.size() * 8), 0);
}

// ---- the stages ---------------------------------------------------------------------------

TEST(J2CyclicBoundingSurface, StagesAndTheViscousStress) {
  const Mat c{kClay.G, kClay.K, kClay.su, kClay.h, 1.0, 0.02, 0.5};
  const double K = c.K, G = c.G, chi = c.chi, dT = 0.01;
  auto p = params<FX>(c);
  double Ce[6][6];
  FX::initial_tangent(p, Ce);
  // Elastic stage, then the switch at rest: the tangent is Ce on both sides (psi = 2G at the
  // switch: the elastoplastic operator K 1x1 + psi (I - 1x1/3) + psi/2 shear equals Ce).
  p.loadStage = 0;
  Point<FX> pt(p);
  const V6 e0{0, 0, -0.2 * gr_of(c), 0, 0, 0.1 * gr_of(c)};
  pt.go(e0);
  pt.p.loadStage = 1;
  pt.go(e0);
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) EXPECT_NEAR(pt.D[i][j], Ce[i][j], 1e-12 * K) << i << j;
  // OpenSees' tangent there (bug 2): K + psi/2 = K + G on the normal diagonal, K off it.
  {
    auto po = params<OS>(c);
    po.loadStage = 0;
    Point<OS> o(po);
    o.go(e0);
    o.p.loadStage = 1;
    o.go(e0);
    EXPECT_NEAR(o.D[0][0], K + G, 1e-12 * K);
    EXPECT_NEAR(o.D[0][1], K, 1e-12 * K);
  }
  // Visco-elastic stage: sigma = sigma_n + Ce deps + chi Ce deps / dT (Kelvin-Voigt,
  // Borja et al. 1999 eq. 20 with D = chi C^e), tangent Ce (1 + chi / dT).
  pt.p.loadStage = 2;
  const V6 before = pt.committed_stress();
  const V6 de{1e-5, -2e-5, 0.5e-5, 3e-5, 0, -1e-5};
  V6 e1;
  for (int i = 0; i < 6; ++i) e1[i] = e0[i] + de[i];
  pt.step(e1, dT);
  for (int i = 0; i < 6; ++i) {
    double ce = 0.0;
    for (int j = 0; j < 6; ++j) ce += Ce[i][j] * de[j];
    EXPECT_NEAR(pt.sig[i], before[i] + ce + chi * ce / dT, 1e-10 * std::abs(before[i] + ce + chi * ce / dT) + 1e-12);
    for (int j = 0; j < 6; ++j) EXPECT_NEAR(pt.D[i][j], Ce[i][j] * (1.0 + chi / dT), 1e-12 * K);
  }
  // A deviatoric normal strain rate: FemoraX's viscous stress 2 chi G edot (the elastic
  // moduli's), OpenSees' chi G edot (bug 1 in D = chi m_Ce).
  pt.commit();
  const V6 base = pt.committed_stress();
  const V6 e2{e1[0] + 1e-5, e1[1] - 1e-5, e1[2], e1[3], e1[4], e1[5]};
  pt.step(e2, dT);
  const double vis_fx = pt.sig[0] - base[0] - 2.0 * G * 1e-5;  // minus the elastic part
  EXPECT_NEAR(vis_fx, 2.0 * chi * G * 1e-5 / dT, 1e-9 * vis_fx);
  // No time step (static): the committed viscous stress stays (OpenSees' behaviour).
  pt.commit();
  const V6 vis_c{pt.C[FX::STATE::STRESS_VIS + 0], 0, 0, 0, 0, 0};
  pt.step(e2, 0.0);
  EXPECT_EQ(pt.T[FX::STATE::STRESS_VIS], vis_c[0]);
}

// ---- the bounding surface and the strength ----------------------------------------------------

TEST(J2CyclicBoundingSurface, StrengthInSimpleShearAndTriaxialCompression) {
  // R = sqrt(8/3) su: sqrt(J2) <= R / sqrt(2), so tau <= 2 su / sqrt(3) in simple shear and
  // q <= 2 su in triaxial compression (su is the triaxial undrained strength).
  const Mat c = kClay;
  {
    Point<FX> pt(params<FX>(c));
    double tau = 0.0;
    for (int k = 1; k <= 400; ++k) tau = pt.go(shear31(400.0 * gr_of(c) * k / 400))[5];
    EXPECT_GT(tau / (2.0 * c.su / std::sqrt(3.0)), 0.99);
    EXPECT_LE(tau / (2.0 * c.su / std::sqrt(3.0)), 1.0 + 1e-12);
  }
  {
    Point<FX> pt(params<FX>(c));
    V6 s{};
    for (int k = 1; k <= 400; ++k) {
      const double e = 400.0 * gr_of(c) * k / 400;
      s = pt.go({0.5 * e, 0.5 * e, -e, 0, 0, 0});
    }
    const double q = s[0] - s[2];
    EXPECT_GT(q / (2.0 * c.su), 0.99);
    EXPECT_LE(q / (2.0 * c.su), 1.0 + 1e-12);
  }
}

// After every elastoplastic step the image point s + kappa (s - s0) is on the bounding surface
// (equation 7), kappa >= 0 and || s || <= R, along random multiaxial paths with small and large
// steps. OpenSees' form accepts image points off the surface after reversals (bug 5).
TEST(J2CyclicBoundingSurface, TheStressStaysInsideTheBoundingSurface) {
  double worst_fx = 0.0, worst_os = 0.0;
  int steps = 0, fallbacks = 0;
  for (const double m : {0.5, 1.0, 1.5})
    for (const double beta : {0.5, 1.0})
      for (const double size : {0.05, 0.5, 5.0}) {
        const Mat c{kClay.G, kClay.K, kClay.su, 0.4 * kClay.G, m, 0.0, beta};
        const double R = R_of(c), g = gr_of(c);
        Point<FX> fx(params<FX>(c));
        Point<OS> os(params<OS>(c));
        lcg_state = 1234;
        V6 e{}, dir{};
        for (int k = 0; k < 200; ++k) {
          if (k % 9 == 0)
            for (auto& d : dir) d = size * g * rnd();
          for (int i = 0; i < 6; ++i) e[i] += dir[i] * (1.0 + 0.3 * rnd());
          fx.go(e);
          os.go(e);
          ++steps;
          fallbacks += fx.trace.bisection >= 0;
          ASSERT_TRUE(std::isfinite(fx.sig[0])) << m << " " << beta << " " << size << " step " << k;
          if (fx.trace.branch <= 0) continue;  // no local solve
          EXPECT_GE(fx.kappa(), 0.0);
          EXPECT_LE(dev_norm(fx.committed_stress().data()), R * (1.0 + FX::ON_SURFACE));
          worst_fx = std::max(worst_fx, std::abs(fx.surface_residual(R)));
          if (std::isfinite(os.kappa()) && os.kappa() >= 0.0)
            worst_os = std::max(worst_os, std::abs(os.surface_residual(R)));
        }
      }
  std::printf("[ J2Cyclic ] %d steps: | image / R - 1 | at most %.2e (FemoraX), %.2e (OpenSees' form); "
              "%d steps solved by bisection\n",
              steps, worst_fx, worst_os, fallbacks);
  EXPECT_LT(worst_fx, 1e-9);
  EXPECT_GT(worst_os, 1e-2);
}

// ---- simple shear: closed forms ---------------------------------------------------------------

// Virgin simple shear (s0 = 0): kappa = (a - tau) / tau, d gamma / d tau = 1/G + 3 / (h kappa^m)
// (from s' (1 + 3G/H') = 2G e', H' = h kappa^m). For m = 1:
//   gamma(tau) = tau / G + (3/h) (a ln(a / (a - tau)) - tau).
double tau_virgin(const Mat& c, double gamma) {
  const double a = a_of(c);
  auto gam = [&](double t) {
    if (c.m == 1.0) return t / c.G + 3.0 / c.h * (a * std::log(a / (a - t)) - t);
    // Simpson on d gamma / d tau with x = t u^2 (the integrand grows as x^m from 0)
    const int n = 4000;
    double s = 0.0;
    for (int i = 0; i <= n; ++i) {
      const double u = static_cast<double>(i) / n, x = t * u * u;
      const double f = (1.0 / c.G + (i == 0 ? 0.0 : 3.0 / (c.h * std::pow((a - x) / x, c.m)))) * 2.0 * t * u;
      s += f * (i == 0 || i == n ? 1.0 : (i % 2 ? 4.0 : 2.0));
    }
    return s / (3.0 * n);
  };
  double lo = 0.0, hi = a * (1.0 - 1e-15);
  for (int i = 0; i < 200; ++i) {
    const double t = 0.5 * (lo + hi);
    (gam(t) < gamma ? lo : hi) = t;
  }
  return 0.5 * (lo + hi);
}

template <class M>
double shear_to(const Mat& c, double gamma, int n) {
  Point<M> pt(params<M>(c));
  for (int k = 1; k <= n; ++k) pt.go(shear31(gamma * k / n));
  return pt.sig[5];
}

TEST(J2CyclicBoundingSurface, MonotonicSimpleShearConvergesToTheClosedForm) {
  for (const double m : {1.0, 1.5, 0.5}) {
    for (const double beta : {0.5, 1.0}) {
      const Mat c{kClay.G, kClay.K, kClay.su, kClay.h, m, 0.0, beta};
      const double gamma = 3.0 * gr_of(c), a = a_of(c), exact = tau_virgin(c, gamma);
      double e[4];
      const int ns[4] = {40, 80, 160, 320};
      for (int k = 0; k < 4; ++k) e[k] = std::abs(shear_to<FX>(c, gamma, ns[k]) - exact) / a;
      const double order = std::log2(e[2] / e[3]);
      std::printf("[ J2Cyclic ] simple shear to 3 gamma_r, m %.1f, beta %.1f: tau / a %.4f, error / a %.2e %.2e %.2e "
                  "%.2e (40-320 steps), order %.2f\n",
                  m, beta, exact / a, e[0], e[1], e[2], e[3], order);
      if (beta == 0.5 && m >= 1.0) {  // the midpoint rule: second order
        EXPECT_NEAR(order, 2.0, 0.1);
        EXPECT_LT(e[3], 1e-5);
      } else if (beta == 0.5) {
        // m < 1: the virgin branch's plastic compliance 3 / (h kappa^m) ~ (tau / a)^m is not
        // smooth at tau = 0, and the first step's error is of order (d tau)^(1 + m)
        EXPECT_GT(order, 1.25);
        EXPECT_LT(order, 1.0 + m + 0.1);
        EXPECT_LT(e[3], 1e-4);
      } else {  // backward Euler: first order
        EXPECT_NEAR(order, 1.0, 0.1);
        EXPECT_LT(e[3], 2e-3);
      }
    }
  }
}

// Strain-controlled cycles +-gamma_a from rest shake down to a symmetric loop whose amplitude
// tau_a solves (the branch from -tau_a: kappa = (a - tau) / (tau + tau_a))
//   gamma_a = tau_a / G + (3 / (2h)) ((a + tau_a) ln((a + tau_a) / (a - tau_a)) - 2 tau_a).
// The branch is not Masing's (twice the virgin curve) unless tau_a = a: a property of the
// formulation with a fixed bounding surface (Restrepo and Taborda 2018).
TEST(J2CyclicBoundingSurface, CyclicSimpleShearShakesDownToTheClosedFormLoop) {
  const Mat c = kClay;
  const double a = a_of(c), ga = 2.0 * gr_of(c);
  auto gam = [&](double t) { return t / c.G + 1.5 / c.h * ((a + t) * std::log((a + t) / (a - t)) - 2.0 * t); };
  double lo = 0.0, hi = a * (1.0 - 1e-15);
  for (int i = 0; i < 200; ++i) {
    const double t = 0.5 * (lo + hi);
    (gam(t) < ga ? lo : hi) = t;
  }
  const double exact = 0.5 * (lo + hi);
  for (const int per : {40, 160}) {
    Point<FX> pt(params<FX>(c));
    double g = 0.0, tmax = 0.0, tmin = 0.0;
    auto go = [&](double target) {
      const double g0 = g;
      for (int k = 1; k <= per; ++k) pt.go(shear31(g0 + (target - g0) * k / per));
      g = target;
      return pt.sig[5];
    };
    go(ga);
    for (int cyc = 0; cyc < 12; ++cyc) {
      tmin = go(-ga);
      tmax = go(ga);
    }
    std::printf("[ J2Cyclic ] cycles +-2 gamma_r, %d steps a half cycle: tau %.6f / %.6f, closed form %.6f\n", per, tmin,
                tmax, exact);
    EXPECT_NEAR(tmax / exact, 1.0, per == 40 ? 1e-3 : 1e-4);
    EXPECT_NEAR(-tmin / exact, 1.0, per == 40 ? 1e-3 : 1e-4);
  }
}

// ---- objectivity ---------------------------------------------------------------------------

void to_tensor(const V6& v, double t[3][3], bool engineering) {
  const double f = engineering ? 0.5 : 1.0;
  t[0][0] = v[0], t[1][1] = v[1], t[2][2] = v[2];
  t[0][1] = t[1][0] = f * v[3];
  t[1][2] = t[2][1] = f * v[4];
  t[2][0] = t[0][2] = f * v[5];
}
V6 rotate(const double Q[3][3], const V6& v, bool engineering) {
  double t[3][3], r[3][3] = {};
  to_tensor(v, t, engineering);
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        for (int l = 0; l < 3; ++l) r[i][j] += Q[i][k] * t[k][l] * Q[j][l];
  const double f = engineering ? 2.0 : 1.0;
  return {r[0][0], r[1][1], r[2][2], f * r[0][1], f * r[1][2], f * r[2][0]};
}

TEST(J2CyclicBoundingSurface, ARotatedPathGivesTheRotatedStress) {
  const Mat c{kClay.G, kClay.K, kClay.su, 0.5 * kClay.G, 0.7, 0.0, 0.5};
  // a rotation: about (1, 2, 3) by 0.7 rad
  double n[3] = {1, 2, 3};
  const double nn = std::sqrt(14.0), th = 0.7;
  for (auto& x : n) x /= nn;
  double Q[3][3];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      const double eps_ijk = (i == j) ? 0.0 : ((j - i + 3) % 3 == 1 ? 1.0 : -1.0);
      const int k = 3 - i - j;
      Q[i][j] = std::cos(th) * (i == j) + (1 - std::cos(th)) * n[i] * n[j] - std::sin(th) * (i == j ? 0.0 : eps_ijk * n[k]);
    }
  Point<FX> a(params<FX>(c)), b(params<FX>(c));
  lcg_state = 99;
  V6 e{}, dir{};
  const double g = gr_of(c);
  double worst = 0.0;
  for (int k = 0; k < 150; ++k) {
    if (k % 10 == 0)
      for (auto& d : dir) d = 0.3 * g * rnd();
    for (int i = 0; i < 6; ++i) e[i] += dir[i];
    const V6 sa = a.go(e), sb = b.go(rotate(Q, e, true));
    const V6 ra = rotate(Q, sa, false);
    for (int i = 0; i < 6; ++i) worst = std::max(worst, std::abs(ra[i] - sb[i]) / (2.0 * c.su));
  }
  std::printf("[ J2Cyclic ] objectivity: rotated stress against the rotated path's stress: %.2e of 2 su\n", worst);
  EXPECT_LT(worst, 1e-11);
}

// ---- the tangent ------------------------------------------------------------------------------

// Central differences of the stress at a few states. The elastic stage: the tangent is exact.
// The elastoplastic stage: the returned tangent is the stress update's operator at fixed psi
// (OpenSees' "only the symmetric part"); the full derivative adds de x dpsi/deps. Its bulk part
// (a volumetric perturbation) is exact. At the first step from rest (psi -> 2G) the tangent is
// Ce, as the differences show; OpenSees' tangent there is not (bug 2).
TEST(J2CyclicBoundingSurface, TheTangentAgainstFiniteDifferences) {
  const Mat c{kClay.G, kClay.K, kClay.su, 0.5 * kClay.G, 1.5, 0.0, 0.5};
  const double g = gr_of(c), K = c.K;
  auto fd = [&](auto& pt, const V6& eps, double Dfd[6][6]) {
    for (int j = 0; j < 6; ++j) {
      const double hstep = 1e-6 * g;
      V6 ep = eps, em = eps;
      ep[j] += hstep;
      em[j] -= hstep;
      const V6 sp = pt.step(ep), sm = pt.step(em);
      for (int i = 0; i < 6; ++i) Dfd[i][j] = (sp[i] - sm[i]) / (2.0 * hstep);
    }
    pt.step(eps);
  };
  double Ce[6][6];
  auto p = params<FX>(c);
  FX::initial_tangent(p, Ce);
  {  // the first step from rest, tiny strain: the tangent and the differences are Ce
    Point<FX> pt(p);
    const V6 eps{1e-4 * g, -2e-4 * g, 0.5e-4 * g, 1e-4 * g, 0, 0.3e-4 * g};
    double Dfd[6][6];
    fd(pt, eps, Dfd);
    double wt = 0.0, wfd = 0.0;
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) {
        wt = std::max(wt, std::abs(pt.D[i][j] - Ce[i][j]) / K);
        wfd = std::max(wfd, std::abs(Dfd[i][j] - Ce[i][j]) / K);
      }
    EXPECT_LT(wt, 1e-3);
    EXPECT_LT(wfd, 1e-3);
    Point<OS> os(params<OS>(c));
    os.step(eps);
    EXPECT_GT(std::abs(os.D[0][0] - Ce[0][0]) / c.G, 0.3);  // K + 0.97 G against K + 4G/3
  }
  {  // a loading state: symmetric, positive semi-definite, the bulk part exact
    Point<FX> pt(p);
    for (int k = 1; k <= 20; ++k) pt.go({0.2 * g * k / 20, 0, -0.2 * g * k / 20, 0.5 * g * k / 20, 0, g * k / 20});
    const V6 eps{0.21 * g, 0, -0.21 * g, 0.53 * g, 0, 1.05 * g};
    double Dfd[6][6];
    fd(pt, eps, Dfd);
    double sym = 0.0, diff = 0.0, scale = 0.0;
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) {
        sym = std::max(sym, std::abs(pt.D[i][j] - pt.D[j][i]));
        diff = std::max(diff, std::abs(pt.D[i][j] - Dfd[i][j]));
        scale = std::max(scale, std::abs(Dfd[i][j]));
      }
    EXPECT_EQ(sym, 0.0);
    // bulk: d (tr sigma / 3) / d (tr eps) = K for a volumetric perturbation
    double vol_fd = 0.0;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) vol_fd += Dfd[i][j] / 9.0;
    EXPECT_NEAR(vol_fd, K, 1e-6 * K);
    std::printf("[ J2Cyclic ] tangent at a loading state against central differences: %.3f of the largest "
                "entry (the de x dpsi/deps term the symmetric operator leaves out)\n",
                diff / scale);
  }
  {  // elastic stage: exact
    auto q = p;
    q.loadStage = 0;
    Point<FX> pt(q);
    double Dfd[6][6];
    fd(pt, {1e-3, 0, -2e-3, 1e-3, 0, 0}, Dfd);
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) EXPECT_NEAR(Dfd[i][j], Ce[i][j], 1e-6 * K);
  }
}

TEST(J2CyclicBoundingSurface, StabilityTangentIsTheElasticModuli) {
  const Mat c{kClay.G, kClay.K, kClay.su, kClay.h, 1.0, 0.0, 0.5};
  Point<FX> pt(params<FX>(c));
  double Ce[6][6], Ds[6][6];
  FX::initial_tangent(pt.p, Ce);
  for (int k = 1; k <= 10; ++k) {
    pt.go(shear31(gr_of(c) * k));
    FX::stability_tangent(pt.p, pt.C, Ds);
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) EXPECT_EQ(Ds[i][j], Ce[i][j]);
  }
}

// ---- OpenSees' bugs 3 and 4, the fixed behaviour ------------------------------------------------

TEST(J2CyclicBoundingSurface, IsotropicCompressionFromRestGivesThePressure) {
  Point<FX> fx(params<FX>(kClay));
  Point<OS> os(params<OS>(kClay));
  for (int k = 1; k <= 5; ++k) {
    const double e = -1e-4 * k;
    const V6 s = fx.go({e, e, e, 0, 0, 0}), so = os.go({e, e, e, 0, 0, 0});
    EXPECT_NEAR(s[0], 3.0 * kClay.K * e, 1e-12 * kClay.K);
    EXPECT_EQ(so[0], 0.0);  // OpenSees: the stale stress of the constructor (bug 3)
    EXPECT_EQ(fx.trace.branch, 0);
  }
}

// Monotonic shear toward the strength with m < 1: OpenSees' local Newton fails near the surface
// (its stress becomes zero, bug 4); FemoraX's bisection solves equations (3) and (7) there.
TEST(J2CyclicBoundingSurface, TheLocalSolveWhereOpenSeesNewtonFails) {
  const Mat c{40000.0, 2.0 * 40000.0 * 1.45 / (3.0 * 0.1), 40.0, 48000.0, 0.7, 0.0, 0.5};  // the Lotung set
  const double g = gr_of(c), R = R_of(c);
  Point<FX> fx(params<FX>(c));
  Point<OS> os(params<OS>(c));
  int fallbacks = 0, os_zero = 0;
  for (int k = 1; k <= 40; ++k) {
    const V6 eps = shear31(8.0 * g * k / 40);
    const double kappa_n = fx.kappa();
    fx.step(eps);
    os.go(eps);
    os_zero += os.sig[5] == 0.0;
    ASSERT_TRUE(std::isfinite(fx.sig[5]));
    if (fx.trace.bisection >= 0 && fx.trace.branch == 2) {
      ++fallbacks;
      // equation (3) for the step's psi and kappa, and (7)
      const double kap = fx.T[FX::STATE::KAPPA], psi = fx.T[FX::STATE::PSI];
      const double Hn = c.h * std::pow(kappa_n, c.m), Hk = c.h * std::pow(kap, c.m);
      EXPECT_NEAR(psi * (1.0 + 3.0 * c.G * ((1 - c.beta) / Hn + c.beta / Hk)) / (2.0 * c.G), 1.0, 1e-12);
      fx.commit();
      EXPECT_NEAR(fx.surface_residual(R), 0.0, 1e-13);
    } else {
      fx.commit();
    }
    EXPECT_LT(fx.sig[5], a_of(c));
  }
  std::printf("[ J2Cyclic ] monotonic shear to 8 gamma_r, m 0.7: %d steps by bisection; OpenSees' stress zero in %d\n",
              fallbacks, os_zero);
  EXPECT_GT(fallbacks, 0);
  EXPECT_GT(os_zero, 0);
}

// A stress outside the bounding surface when the elastoplastic stage starts (an elastic stage
// loaded beyond the strength): the equations have no root with kappa >= 0 from it. FemoraX starts
// from the stress scaled back onto the surface with the mean stress kept (decided with the user,
// 2026-12-23; before, the step failed with a NaN stress); strength_ratio gives the run its warning.
// OpenSees' Newton fails or ends at kappa < 0 with psi ~ 0 (bug 4).
TEST(J2CyclicBoundingSurface, AStressBeyondTheStrengthStartsFromTheSurface) {
  auto p = params<FX>(kClay);
  p.loadStage = 0;
  const double g = gr_of(kClay), R = R_of(kClay);
  // Consolidation, unequal normal strains and shear: tau = 1.5 a and more, the mean stress p0.
  const V6 e0 = {-2e-4, -1e-4, -3e-4, 0.4 * g, -0.3 * g, 1.5 * g};
  Point<FX> pt(p);
  const V6 s0 = pt.go(e0);
  const double p0 = (s0[0] + s0[1] + s0[2]) / 3.0, r0 = dev_norm(s0.data()) / R;
  EXPECT_DOUBLE_EQ(FX::strength_ratio(p, pt.C), r0);
  EXPECT_GT(r0, 1.5);
  // The projection: on the surface, the mean stress kept, the deviatoric direction kept.
  double sp[6];
  for (int i = 0; i < 6; ++i) sp[i] = s0[i];
  FX::onto_bounding_surface(p, sp);
  EXPECT_NEAR(dev_norm(sp) / R, 1.0, 1e-15);
  EXPECT_NEAR((sp[0] + sp[1] + sp[2]) / 3.0, p0, 1e-12 * std::abs(p0));
  for (int i = 3; i < 6; ++i) EXPECT_NEAR(sp[i], s0[i] / r0, 1e-12 * a_of(kClay));
  // A stress on or inside the surface is left alone, bit for bit.
  double inside[6] = {sp[0], sp[1], sp[2], 0.5 * sp[3], 0.5 * sp[4], 0.5 * sp[5]};
  const double copy[6] = {inside[0], inside[1], inside[2], inside[3], inside[4], inside[5]};
  FX::onto_bounding_surface(p, inside);
  for (int i = 0; i < 6; ++i) EXPECT_EQ(inside[i], copy[i]);
  FX::onto_bounding_surface(p, sp);  // on the surface
  // The switch, then loading on: the stress stays on the surface (the image point within the local
  // solve's tolerance), the volumetric increment taken by the bulk modulus.
  pt.p.loadStage = 1;
  V6 e1 = e0;
  e1[5] += 0.1 * g;
  e1[0] += -1e-5;
  const V6 s1 = pt.go(e1);
  for (int i = 0; i < 6; ++i) EXPECT_TRUE(std::isfinite(s1[i])) << i;
  EXPECT_LT(dev_norm(s1.data()) / R, 1.0 + 1e-8);
  EXPECT_GT(dev_norm(s1.data()) / R, 0.99);
  EXPECT_NEAR((s1[0] + s1[1] + s1[2]) / 3.0, p0 - kClay.K * 1e-5, 1e-9 * std::abs(p0));
  EXPECT_LT(FX::strength_ratio(p, pt.C), 1.0 + 1e-8);
  // Unloading from there: inside the surface, finite.
  V6 e2 = e1;
  e2[5] -= 0.5 * g;
  const V6 s2 = pt.go(e2);
  for (int i = 0; i < 6; ++i) EXPECT_TRUE(std::isfinite(s2[i])) << i;
  EXPECT_LT(dev_norm(s2.data()) / R, 1.0);
  // OpenSees' form from the same elastic state (reported, its bug 4 kept there).
  auto po = params<OS>(kClay);
  po.loadStage = 0;
  Point<OS> os(po);
  os.go(e0);
  os.p.loadStage = 1;
  const V6 so = os.step(e1);
  std::printf("[ J2Cyclic ] a start at ||s|| / R = %.4f: FemoraX %.6f after the step, OpenSees %.6f (kappa %.3g)\n", r0,
              dev_norm(s1.data()) / R, dev_norm(so.data()) / R, os.T[OS::STATE::KAPPA]);
}

}  // namespace
