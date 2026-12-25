// DruckerPrager (3D): the formulation, independently of OpenSees (test_drucker_prager_reference.cpp
// compares with OpenSees). References: Simo and Hughes, "Computational Inelasticity" (1998),
// sections 2.3 (linear isotropic and kinematic hardening), 3.3 (radial return) and 5.2 (the
// consistent tangent); de Souza Neto, Peric and Owen, "Computational Methods for Plasticity"
// (2008), section 8.3 (the Drucker-Prager return, the apex).
//
// - the contract (concepts, sizes, the constants), setup and its refusals, the initial state;
// - elasticity: the elastic tangent, the elastic range, every stage value (0, 1 with the moduli
//   from the mean stress, 2), and what a stage change keeps;
// - the return map of the corrected update: the stress stays on or inside the cone and the cutoff
//   on random paths of every kind (compression, shear, extension through the apex), is
//   Ce : (eps - eps_p), the committed state is never written, every trial value is;
// - closed forms: von Mises with linear isotropic and with linear kinematic hardening in simple
//   shear (the slope G h / (G + h) of the tau-gamma curve), the return to the apex, the return
//   to the cutoff alone; and the three OpenSees errors the corrected update removes, each shown;
// - the consistent tangent against central differences on the cone, at the corner and on the
//   cutoff, symmetric only for associative flow without cutoff softening; OpenSees' is not;
// - objectivity (a rotated strain path gives the rotated stresses), first-order convergence of the
//   stress with the step size on a non-proportional path, the predictor / corrector split, the
//   committed tangent, the stability tangent, a NaN strain that ends.

#include "physics/materials/drucker_prager.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <vector>

namespace {

using femorax::DruckerPrager;
using femorax::Strided;
using S = DruckerPrager::STATE;
constexpr int N = 6;
constexpr int NS = DruckerPrager::NSTATE;
using Vec = std::array<double, N>;
using Mat = std::array<std::array<double, N>, N>;

static_assert(femorax::Material<DruckerPrager>);
static_assert(femorax::SplitMaterial<DruckerPrager>);
static_assert(femorax::ScaledStability<DruckerPrager>);
static_assert(DruckerPrager::NSTATE == 24);
static_assert(DruckerPrager::TANGENT == femorax::TangentSymmetry::General);

const double pi = 3.14159265358979323846;

struct Rng {  // xorshift64*: the same numbers everywhere
  std::uint64_t s;
  double sym() {
    s ^= s >> 12, s ^= s << 25, s ^= s >> 27;
    return static_cast<double>((s * 2685821657736338717ULL) >> 11) * (2.0 / 9007199254740992.0) - 1.0;
  }
};

DruckerPrager::Params make(double K, double G, double sigma_y, double rho, double rho_bar, double Kinf, double Ko,
                           double d1, double d2, double H, double theta) {
  DruckerPrager::Params p{};
  const DruckerPrager::Input in{K, G, sigma_y, rho, rho_bar, Kinf, Ko, d1, d2, H, theta, 2.0, 101.0};
  EXPECT_EQ(DruckerPrager::setup(in, p), DruckerPrager::Ok);
  return p;
}
// Mohr-Coulomb in triaxial compression: rho = 2 sqrt(2) sin(phi) / (sqrt(3) (3 - sin(phi))),
// sigma_y = 6 c cos(phi) / (3 - sin(phi)) (the reference driver's sets).
DruckerPrager::Params mc(double K, double G, double phi, double c, double rb, double Kinf, double Ko, double d1,
                         double d2, double H, double theta) {
  const double sp = std::sin(phi * pi / 180), cp = std::cos(phi * pi / 180);
  const double rho = 2 * std::sqrt(2.0) * sp / (std::sqrt(3.0) * (3 - sp));
  return make(K, G, 6 * c * cp / (3 - sp), rho, rb * rho, Kinf, Ko, d1, d2, H, theta);
}
// The reference driver's four sets, and a softening cutoff on an associative hardening cone.
DruckerPrager::Params sand() {
  auto p = mc(1e5, 4.6e4, 32, 2, 0, 0, 0, 0, 0, 0, 0);
  p.mrho_bar = 0.1;
  return p;
}
DruckerPrager::Params clay() { return make(2e5, 1e4, 60, 0, 0, 90, 60, 200, 0, 3000, 0.5); }
DruckerPrager::Params rock() { return mc(5e5, 3e5, 40, 50, 1, 150, 100, 100, 500, 2e4, 1); }
DruckerPrager::Params mixed() { return mc(1.5e5, 7e4, 35, 5, 0.5, 20, 10, 50, 100, 5000, 0.3); }
std::vector<DruckerPrager::Params> sets() { return {sand(), clay(), rock(), mixed()}; }

// One point: committed and trial buffers with a stride of 2 (value k at base[2 k]).
struct Point {
  std::array<double, 2 * NS> a{}, b{};
  bool flip = false;
  explicit Point(const DruckerPrager::Params& p) {
    DruckerPrager::initial_state(p, trial());
    commit();
  }
  Strided<const double> committed() const { return {(flip ? b : a).data(), 2}; }
  Strided<double> trial() { return {(flip ? a : b).data(), 2}; }
  Strided<double> committed_mut() { return {(flip ? b : a).data(), 2}; }
  void commit() { flip = !flip; }
  double c(int k) const { return committed()[k]; }
};

template <bool OPENSEES = false>
void update(const DruckerPrager::Params& p, Point& s, const Vec& eps, Vec& sig, Mat& D) {
  double d[N][N];
  if (OPENSEES)
    DruckerPrager::update_as_opensees(p, s.committed(), s.trial(), eps.data(), sig.data(), d);
  else
    DruckerPrager::update(p, s.committed(), s.trial(), eps.data(), sig.data(), d);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) D[i][j] = d[i][j];
}

Mat Ce(double K, double G) {
  double d[N][N];
  DruckerPrager::elastic_tangent(K, G, d);
  Mat m;
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) m[i][j] = d[i][j];
  return m;
}
Vec mul(const Mat& m, const Vec& v) {
  Vec r{};
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) r[i] += m[i][j] * v[j];
  return r;
}
double norm_contra(const Vec& e) {  // the tensor norm of a stress-like vector
  return std::sqrt(e[0] * e[0] + e[1] * e[1] + e[2] * e[2] + 2 * (e[3] * e[3] + e[4] * e[4] + e[5] * e[5]));
}

// f1 and f2 of the committed state (stress, back stress, hardening variables).
struct Yield {
  double f1, f2, scale;
};
Yield yield_of(const DruckerPrager::Params& p, const Point& s) {
  Vec sig, eta;
  for (int i = 0; i < N; ++i) sig[i] = s.c(S::STRESS + i);
  const double I1 = sig[0] + sig[1] + sig[2];
  for (int i = 0; i < N; ++i) eta[i] = sig[i] - (i < 3 ? I1 / 3 : 0.0) - s.c(S::BETA + i);
  const double k = DruckerPrager::root23 * DruckerPrager::Kiso(p, s.c(S::ALPHA1));
  const double f1 = norm_contra(eta) + p.mrho * I1 - k;
  const double f2 = I1 - DruckerPrager::T(p, s.c(S::ALPHA2));
  return {f1, f2, std::max({k, norm_contra(sig), std::abs(I1), 1.0})};
}

// A strain path through every regime: consolidation, shear, extension through the apex, back.
std::vector<Vec> random_path(const DruckerPrager::Params& p, std::uint64_t seed, int n) {
  Rng r{seed};
  const double gy = (DruckerPrager::root23 * p.msigma_y + 50.0 * p.mrho) / p.mGref;  // a strain at yield
  const double ev = -100.0 / (p.mKref + 4 * p.mGref / 3);
  std::vector<Vec> out;
  Vec e{0, 0, 0, 0, 0, 0}, dir{};
  for (int k = 0; k < n; ++k) {
    if (k % 6 == 0) {
      for (int i = 0; i < N; ++i) dir[i] = 0.5 * gy * r.sym();
      const double vol = r.sym();  // drift towards compression or tension
      for (int i = 0; i < 3; ++i) dir[i] += (vol > 0.3 ? 0.6 : vol < -0.5 ? -0.8 : 0.0) * std::abs(ev);
    }
    for (int i = 0; i < N; ++i) e[i] += dir[i] * (1.0 + 0.3 * r.sym());
    out.push_back(e);
  }
  return out;
}

// Consolidation, shear to well beyond yield (the cone hardens), the shear stress unloaded, then
// hydrostatic extension: with a hardened cone the cutoff alone is reached first.
std::vector<Vec> harden_then_extend(const DruckerPrager::Params& p, double scale) {
  const double gy = (DruckerPrager::root23 * p.msigma_y + 50.0 * p.mrho) / p.mGref;
  const double ev = -50.0 / (p.mKref + 4 * p.mGref / 3);
  std::vector<Vec> out;
  for (int k = 1; k <= 4; ++k) out.push_back({0, 0, ev * k / 4, 0, 0, 0});
  for (int k = 1; k <= 10; ++k) out.push_back({0, 0, ev, 0, 0, scale * 6 * gy * k / 10});
  // back to the shear strain of zero shear stress: unload elastically by the yield shear
  const double g_end = scale * 6 * gy;
  for (int k = 1; k <= 6; ++k) out.push_back({0, 0, ev, 0, 0, g_end - 0.7 * g_end * k / 6});
  const double g_un = out.back()[5];
  for (int k = 1; k <= 12; ++k) {
    const double e = 3 * std::abs(ev) * k / 12;
    out.push_back({e, e, ev + e, 0, 0, g_un});
  }
  return out;
}

// --- contract, setup, initial state ---------------------------------------------------

TEST(DruckerPrager, Constants) {
  EXPECT_EQ(DruckerPrager::root23, std::sqrt(2.0 / 3.0));
  EXPECT_EQ(DruckerPrager::one3, 1.0 / 3.0);
  EXPECT_EQ(DruckerPrager::two3, 2.0 / 3.0);
  std::printf("[ info ] Params %zu bytes, state %d doubles per point and buffer\n", sizeof(DruckerPrager::Params),
              DruckerPrager::NSTATE);
}

TEST(DruckerPrager, SetupAsTheConstructor) {
  const auto p = make(1e5, 5e4, 10, 0.2, 0.1, 30, 10, 5, 7, 1000, 0.25);
  EXPECT_EQ(p.mElastFlag, 2);
  EXPECT_EQ(p.mTo, DruckerPrager::root23 * 10 / 0.2);
  EXPECT_EQ(p.mHprime, (1 - 0.25) * 1000);
  EXPECT_EQ(make(1e5, 5e4, 10, 0, 0, 0, 0, 0, 0, 0, 0).mTo, 1e10);  // no cutoff without friction
  EXPECT_EQ(DruckerPrager::density(p), 2.0);
  const DruckerPrager::Input good{1e5, 5e4, 10, 0.2, 0.1, 30, 10, 5, 7, 1000, 0.25, 2, 101};
  DruckerPrager::Params q{};
  for (int k = 0; k < 13; ++k) {
    for (double bad : {-1.0, std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()}) {
      DruckerPrager::Input in = good;
      double* f[] = {&in.bulk, &in.shear,  &in.s_y, &in.r, &in.r_bar,   &in.Kinfinity, &in.Kinit,
                     &in.d1,   &in.d2,     &in.H,   &in.t, &in.massDen, &in.atm};
      *f[k] = bad;
      EXPECT_EQ(DruckerPrager::setup(in, q), DruckerPrager::BadInput) << "argument " << k << " = " << bad;
    }
  }
  DruckerPrager::Input in = good;
  in.t = 1.5;
  EXPECT_EQ(DruckerPrager::setup(in, q), DruckerPrager::BadInput);
  in = good;
  in.shear = 0;
  EXPECT_EQ(DruckerPrager::setup(in, q), DruckerPrager::BadInput);
}

TEST(DruckerPrager, InitialState) {
  const auto p = sand();
  Point s(p);
  for (int k = 0; k < NS; ++k) EXPECT_EQ(s.c(k), k == S::FACTOR || k == S::FLAG ? 1.0 : 0.0) << k;
}

// --- elasticity and the stages --------------------------------------------------------

TEST(DruckerPrager, ElasticTangentAndElasticRange) {
  const double K = 1e5, G = 4e4;
  const Mat ce = Ce(K, G);
  const double lambda = K - 2 * G / 3;
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) EXPECT_NEAR(ce[i][j], (i == j ? lambda + 2 * G : lambda), 1e-10 * K);
  for (int i = 3; i < N; ++i) EXPECT_EQ(ce[i][i], G);  // engineering shear strain
  for (const auto& p : sets()) {
    Point s(p);
    const Vec e{-2e-5, -1e-5, -3e-5, 1e-6, -2e-6, 1.5e-6};  // compression well inside every cone
    Vec sig;
    Mat D;
    update(p, s, e, sig, D);
    const Vec want = mul(Ce(p.mKref, p.mGref), e);
    for (int i = 0; i < N; ++i) EXPECT_NEAR(sig[i], want[i], 1e-12 * norm_contra(want));
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) EXPECT_EQ(D[i][j], Ce(p.mKref, p.mGref)[i][j]);
    EXPECT_EQ(s.trial()[S::JACT], 0.0);
  }
}

TEST(DruckerPrager, ElasticStagesNeverYield) {
  for (int stage : {0, 1}) {
    auto p = sand();
    p.mElastFlag = stage;
    Point s(p);
    for (int k = 1; k <= 20; ++k) {  // far beyond the cone: shear 100 times the yield strain
      Vec sig;
      Mat D;
      const double G_used = p.mGref * s.c(S::FACTOR);  // stage 1: the moduli of before at the first step
      update(p, s, {0, 0, -1e-3, 0, 0, 0.01 * k}, sig, D);
      s.commit();
      EXPECT_EQ(s.c(S::JACT), 0.0);
      EXPECT_NEAR(sig[5], G_used * 0.01 * k, 1e-14 * G_used * 0.01 * k);
      EXPECT_EQ(D[5][5], p.mGref * s.c(S::FACTOR));
      EXPECT_EQ(s.c(S::ALPHA1), 0.0);
    }
  }
}

// mElastFlag 1: the first update in that stage sets K = Kref sqrt(1 + p / pa), G likewise, from
// its trial stress, computed with the moduli of before; the stress it returns is that trial stress
// and its tangent has the new moduli. Later updates keep them, in every stage, until stage 1 is
// entered again.
TEST(DruckerPrager, StageOneSetsTheModuliFromTheMeanStress) {
  auto p = sand();
  p.mElastFlag = 0;
  Point s(p);
  const Vec e0{-4e-4, -4e-4, -4e-4, 0, 0, 0};
  Vec sig;
  Mat D;
  update(p, s, e0, sig, D);
  s.commit();
  p.mElastFlag = 1;
  const Vec e1{-5e-4, -5e-4, -5e-4, 0, 0, 0};
  update(p, s, e1, sig, D);
  const double mean1 = -(sig[0] + sig[1] + sig[2]) / 3;  // the trial stress with the old moduli
  EXPECT_DOUBLE_EQ(mean1, 3 * p.mKref * 5e-4);
  const double f = std::pow(1 + mean1 / p.mPatm, 0.5);
  EXPECT_EQ(s.trial()[S::FACTOR], f);
  EXPECT_EQ(s.trial()[S::FLAG], 0.0);
  EXPECT_EQ(D[0][0], Ce(p.mKref * f, p.mGref * f)[0][0]);
  s.commit();
  // at rest: the stress with the new moduli (a jump at constant strain, as OpenSees)
  update(p, s, e1, sig, D);
  EXPECT_NEAR(-(sig[0] + sig[1] + sig[2]) / 3, 3 * p.mKref * f * 5e-4, 1e-10);
  EXPECT_EQ(s.trial()[S::FACTOR], f);
  s.commit();
  // stage 2 and stage 0 keep the moduli; entering stage 1 again sets them anew
  p.mElastFlag = 2;
  update(p, s, e1, sig, D);
  EXPECT_EQ(s.trial()[S::FACTOR], f);
  EXPECT_EQ(s.trial()[S::FLAG], 1.0);
  s.commit();
  p.mElastFlag = 1;
  update(p, s, e0, sig, D);
  EXPECT_NE(s.trial()[S::FACTOR], f);
  // a trial in tension: no update of the moduli (the mean stress taken as 0)
  Point t(p);
  update(p, t, {1e-4, 1e-4, 1e-4, 0, 0, 0}, sig, D);
  EXPECT_EQ(t.trial()[S::FACTOR], 1.0);
  EXPECT_EQ(t.trial()[S::FLAG], 0.0);
}

// --- the return map -------------------------------------------------------------------

TEST(DruckerPrager, StressStaysOnOrInsideTheSurfacesAndCommittedIsNeverWritten) {
  long plastic = 0, corner = 0, cutoff = 0, steps = 0;
  double worst = 0.0, worst_os = 0.0;
  int set = 0;
  for (const auto& p : sets()) {
    for (std::uint64_t seed = 1; seed <= 24; ++seed) {
      Point s(p);
      const auto path = seed <= 12 ? random_path(p, seed * 7919 + set, 120)
                                   : harden_then_extend(p, 0.5 + 0.2 * static_cast<double>(seed - 12));
      for (const Vec& e : path) {
        Vec sig;
        Mat D;
        // fill the trial buffer with NaN: update must write all of it
        for (int k = 0; k < NS; ++k) s.trial()[k] = std::numeric_limits<double>::quiet_NaN();
        const auto committed_copy = s.flip ? s.b : s.a;
        update(p, s, e, sig, D);
        const auto committed_after = s.flip ? s.b : s.a;
        ASSERT_EQ(std::memcmp(committed_copy.data(), committed_after.data(), sizeof committed_copy), 0);
        for (int k = 0; k < NS; ++k) ASSERT_FALSE(std::isnan(s.trial()[k])) << k;
        // OpenSees' update from the same committed state, where the cutoff acts
        Vec sig_os;
        double D_os[N][N];
        std::array<double, 2 * NS> scratch{};
        DruckerPrager::update_as_opensees(p, s.committed(), Strided<double>{scratch.data(), 2}, e.data(), sig_os.data(),
                                          D_os);
        const bool cutoff_acts = (static_cast<int>(s.trial()[S::JACT]) & 2) != 0;
        s.commit();
        const int j = static_cast<int>(s.c(S::JACT));
        plastic += j != 0, corner += j == 3, cutoff += j == 2, ++steps;
        const Yield y = yield_of(p, s);
        worst = std::max({worst, y.f1 / y.scale, y.f2 / y.scale});
        EXPECT_LE(y.f1, 1e-9 * y.scale) << "set " << set << " seed " << seed;
        EXPECT_LE(y.f2, 1e-9 * y.scale) << "set " << set << " seed " << seed;
        if (j & 1) {
          EXPECT_NEAR(y.f1, 0.0, 1e-9 * y.scale);
        }
        if (j & 2) {
          EXPECT_NEAR(y.f2, 0.0, 1e-9 * y.scale);
        }
        // the stress is Ce : (eps - eps_p)
        Vec ee;
        for (int i = 0; i < N; ++i) ee[i] = e[i] - s.c(S::EPS_P + i);
        const Vec want = mul(Ce(p.mKref * s.c(S::FACTOR), p.mGref * s.c(S::FACTOR)), ee);
        for (int i = 0; i < N; ++i) EXPECT_NEAR(sig[i], want[i], 1e-10 * y.scale);
        if (cutoff_acts)
          for (int i = 0; i < N; ++i) worst_os = std::max(worst_os, std::abs(sig_os[i] - sig[i]) / y.scale);
      }
    }
    ++set;
  }
  std::printf("[ info ] %ld steps, %ld plastic (corner %ld, cutoff only %ld); largest f / scale %.3g; where the cutoff "
              "acts, OpenSees' update from the same state differs by up to %.3g of the scale\n",
              steps, plastic, corner, cutoff, worst, worst_os);
  EXPECT_GT(plastic, 1000);
  EXPECT_GT(corner, 50);
  EXPECT_GT(cutoff, 20);
  EXPECT_GT(worst_os, 0.1);  // OpenSees error (1): the cutoff is never enforced
}

// Von Mises (rho = 0) in simple shear with linear hardening: after yield the tau-gamma slope is
// G h / (G + h) with h = theta H / 3 (isotropic) or (1 - theta) H / 3 (kinematic); the radial
// return is exact for linear hardening, so every step size gives the closed form (Simo and Hughes,
// sections 2.3 and 3.3).
TEST(DruckerPrager, SimpleShearWithLinearHardeningIsTheClosedForm) {
  const double G = 1e4, sy = 60, H = 3000;
  const double tau_y = sy / std::sqrt(3.0), gy = tau_y / G;
  for (double theta : {1.0, 0.0, 0.4}) {
    const auto p = make(2e5, G, sy, 0, 0, 0, 0, 0, 0, H, theta);
    const double h = H / 3;  // isotropic and kinematic parts together
    Point s(p), os(p);
    double worst = 0, os_tau = 0, os_f1 = 0;
    for (int k = 1; k <= 40; ++k) {
      const double g = 10 * gy * k / 40.0;
      Vec sig, sig_os;
      Mat D, D_os;
      update(p, s, {0, 0, 0, 0, 0, g}, sig, D);
      update<true>(p, os, {0, 0, 0, 0, 0, g}, sig_os, D_os);
      s.commit();
      os.commit();
      const double want = g <= gy ? G * g : tau_y + G * h / (G + h) * (g - gy);
      worst = std::max(worst, std::abs(sig[5] - want) / want);
      os_tau = sig_os[5];
      os_f1 = std::max(os_f1, yield_of(p, os).f1);
      EXPECT_LE(yield_of(p, s).f1, 1e-9 * sy);
    }
    const double tau_end = tau_y + G * h / (G + h) * 9 * gy;
    std::printf("[ info ] theta %.1f: the corrected update within %.2g of the closed form; OpenSees' update ends at "
                "tau %.4g against %.4g, its committed state outside the surface by up to %.3g\n",
                theta, worst, os_tau, tau_end, os_f1);
    EXPECT_LT(worst, 1e-12);
    if (theta == 1.0) {  // no kinematic hardening: OpenSees' update is right
      EXPECT_NEAR(os_tau, tau_end, 1e-10 * tau_end);
      EXPECT_LE(os_f1, 1e-9 * sy);
    } else {  // OpenSees error (2): the back stress moves the wrong way
      EXPECT_LT(os_tau, tau_end - 1.0);
      EXPECT_GT(os_f1, 1.0);
    }
  }
}

// Beyond the apex: hydrostatic extension of a cone without hardening (the cutoff at the apex,
// To = sqrt(2/3) sigma_y / rho) returns to the apex, I1 = To and no deviatoric stress, with
// gamma_cone from the deviatoric trial stress and the rest of the volume change plastic
// (de Souza Neto et al., section 8.3.3). OpenSees' update ends elsewhere when the trial has a
// deviatoric part.
TEST(DruckerPrager, ReturnToTheApex) {
  for (const double rb_factor : {1.0, 0.3}) {
    const auto p = mc(1e5, 4e4, 30, 10, rb_factor, 0, 0, 0, 0, 0, 0);
    for (const double shear : {0.0, 1e-4}) {
      Point s(p), os(p);
      const Vec e{2e-4, 2e-4, 2e-4, 0, shear, 0};
      Vec sig, sig_os;
      Mat D, D_os;
      update(p, s, e, sig, D);
      update<true>(p, os, e, sig_os, D_os);
      s.commit();
      const double I1 = sig[0] + sig[1] + sig[2];
      EXPECT_NEAR(I1, p.mTo, 1e-12 * p.mTo);
      for (int i = 0; i < N; ++i) EXPECT_NEAR(sig[i] - (i < 3 ? I1 / 3 : 0), 0.0, 1e-9 * p.mTo) << i;
      EXPECT_EQ(s.c(S::JACT), 3.0);
      // gamma_cone = ||eta_trial|| / (2 G), the plastic volume change from the cutoff
      EXPECT_NEAR(s.c(S::GAMMA0), std::sqrt(2.0) * p.mGref * shear / (2 * p.mGref), 1e-15);
      const double I1_os = sig_os[0] + sig_os[1] + sig_os[2];
      double dev_os = 0;
      for (int i = 0; i < N; ++i) dev_os = std::max(dev_os, std::abs(sig_os[i] - (i < 3 ? I1_os / 3 : 0)));
      std::printf("[ info ] rho_bar / rho %.1f, shear %.0e: I1 at the apex %.6g; OpenSees' I1 %.6g, its largest "
                  "deviatoric stress %.3g\n",
                  rb_factor, shear, I1, I1_os, dev_os);
      if (shear > 0) {
        EXPECT_LT(I1_os, 0.9 * p.mTo);  // OpenSees error (1): not at the apex
      }
    }
  }
}

// The cutoff alone: with the cone hardened beyond the cutoff (alpha1 > 0), a hydrostatic
// extension between the cutoff and the cone's apex returns to I1 = T(alpha2) with a volumetric
// plastic strain only: gamma2 = (I1_trial - To) / (9 K) when delta2 = 0. OpenSees' update solves
// the cone's equation instead.
TEST(DruckerPrager, ReturnToTheCutoffAlone) {
  const auto p = mc(1e5, 4e4, 30, 10, 1.0, 0, 0, 0, 0, 2e5, 1.0);
  Point s(p), os(p);
  for (Point* q : {&s, &os}) q->committed_mut()[S::ALPHA1] = 1e-3;  // a hardened cone
  const double apex = DruckerPrager::root23 * DruckerPrager::Kiso(p, 1e-3) / p.mrho;
  ASSERT_GT(apex, 1.5 * p.mTo);
  const double I1_tr = 0.5 * (p.mTo + apex), e = I1_tr / (9 * p.mKref);
  Vec sig, sig_os;
  Mat D, D_os;
  update(p, s, {e, e, e, 0, 0, 0}, sig, D);
  update<true>(p, os, {e, e, e, 0, 0, 0}, sig_os, D_os);
  EXPECT_EQ(s.trial()[S::JACT], 2.0);
  EXPECT_NEAR(sig[0] + sig[1] + sig[2], p.mTo, 1e-12 * p.mTo);
  EXPECT_NEAR(s.trial()[S::ALPHA2], (I1_tr - p.mTo) / (9 * p.mKref), 1e-15);
  EXPECT_EQ(s.trial()[S::ALPHA1], 1e-3);
  for (int i = 0; i < 3; ++i) EXPECT_NEAR(s.trial()[S::EPS_P + i], (I1_tr - p.mTo) / (9 * p.mKref), 1e-18);
  // the tangent: no volumetric stiffness, the deviatoric one elastic
  const Mat ce = Ce(p.mKref, p.mGref);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
      const double vol = (i < 3 && j < 3) ? p.mKref : 0.0;
      EXPECT_NEAR(D[i][j], ce[i][j] - vol, 1e-9 * p.mKref) << i << j;
    }
  const double I1_os = sig_os[0] + sig_os[1] + sig_os[2];
  std::printf("[ info ] cutoff: I1 trial %.6g, returned %.6g (To %.6g); OpenSees returns %.6g\n", I1_tr,
              sig[0] + sig[1] + sig[2], p.mTo, I1_os);
  EXPECT_GT(I1_os, 1.01 * p.mTo);  // OpenSees error (1): beyond the cutoff
}

// --- the consistent tangent -----------------------------------------------------------

struct TangentCheck {
  double worst = 0, worst_os = 0;
  long checked = 0, nonsym = 0, regularized = 0;
  int by_jact[4] = {};
};

// The tangent of one update against central differences of the stress from the same committed
// state; skipped when the active set changes within the difference step.
void check_tangent(const DruckerPrager::Params& p, Point& s, const Vec& e, TangentCheck& t) {
  Vec sig, sig_os;
  Mat D, D_os;
  update(p, s, e, sig, D);
  const int jact = static_cast<int>(s.trial()[S::JACT]);
  if (jact == 0) return;
  update<true>(p, s, e, sig_os, D_os);
  const int jact_os = static_cast<int>(s.trial()[S::JACT]);
  double emax = 0;
  for (double v : e) emax = std::max(emax, std::abs(v));
  const double h = 1e-6 * emax;
  Mat fd{}, fd_os{};
  for (int j = 0; j < N; ++j) {
    Vec ep = e, em = e, sp, sm;
    ep[j] += h;
    em[j] -= h;
    Mat d;
    update(p, s, ep, sp, d);
    if (s.trial()[S::JACT] != jact) return;
    update(p, s, em, sm, d);
    if (s.trial()[S::JACT] != jact) return;
    for (int i = 0; i < N; ++i) fd[i][j] = (sp[i] - sm[i]) / (2 * h);
    update<true>(p, s, ep, sp, d);
    if (s.trial()[S::JACT] != jact_os) return;
    update<true>(p, s, em, sm, d);
    if (s.trial()[S::JACT] != jact_os) return;
    for (int i = 0; i < N; ++i) fd_os[i][j] = (sp[i] - sm[i]) / (2 * h);
  }
  // OpenSees' regularization, kept: a tangent of norm below 1e-10 (a perfectly plastic return to
  // the apex) is replaced by 1e-3 Ce; not a derivative
  {
    double nrm = 0;
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) nrm += fd[i][j] * fd[i][j];
    if (nrm < 1e-8) {  // the formula gives (nearly) zero: the regularized tangent
      ++t.regularized;
      const double f = s.trial()[S::FACTOR];
      const Mat ce = Ce(p.mKref * f, p.mGref * f);
      update(p, s, e, sig, D);
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) EXPECT_EQ(D[i][j], ce[i][j] * 1.0e-3);
      return;
    }
  }
  double dmax = 0, err = 0, err_os = 0, asym = 0;
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) dmax = std::max(dmax, std::abs(Ce(p.mKref, p.mGref)[i][j]));
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
      err = std::max(err, std::abs(D[i][j] - fd[i][j]) / dmax);
      err_os = std::max(err_os, std::abs(D_os[i][j] - fd_os[i][j]) / dmax);
      asym = std::max(asym, std::abs(D[i][j] - D[j][i]) / dmax);
    }
  t.worst = std::max(t.worst, err);
  t.worst_os = std::max(t.worst_os, err_os);
  t.nonsym += asym > 1e-6;
  ++t.checked;
  ++t.by_jact[jact];
}

TEST(DruckerPrager, ConsistentTangentIsTheDerivativeOfTheStress) {
  TangentCheck t;
  int set = 0;
  for (const auto& p : sets()) {
    for (std::uint64_t seed = 1; seed <= 6; ++seed) {
      for (const auto& path :
           {random_path(p, seed * 104729 + set, 90), harden_then_extend(p, 1.0 + 0.2 * static_cast<double>(seed))}) {
        Point s(p);
        for (const Vec& e : path) {
          check_tangent(p, s, e, t);
          Vec sig;
          Mat D;
          update(p, s, e, sig, D);
          s.commit();
        }
      }
    }
    ++set;
  }
  // associative, no cutoff softening: symmetric
  {
    const auto p = mc(1e5, 4e4, 30, 10, 1.0, 20, 10, 50, 0, 3000, 1.0);
    TangentCheck ts;
    for (std::uint64_t seed = 1; seed <= 8; ++seed) {
      Point s(p);
      for (const Vec& e : random_path(p, 99 * seed, 90)) {
        check_tangent(p, s, e, ts);
        Vec sig;
        Mat D;
        update(p, s, e, sig, D);
        s.commit();
      }
    }
    EXPECT_GT(ts.checked, 20);
    EXPECT_EQ(ts.nonsym, 0);
    EXPECT_LT(ts.worst, 1e-6);
  }
  std::printf("[ info ] %ld plastic tangents (cone %d, cutoff %d, corner %d), %ld not symmetric, %ld regularized "
              "skipped: largest difference from central differences %.3g of the elastic stiffness; OpenSees' tangent on "
              "the same steps %.3g\n",
              t.checked, t.by_jact[1], t.by_jact[2], t.by_jact[3], t.nonsym, t.regularized, t.worst, t.worst_os);
  EXPECT_GT(t.by_jact[1], 200);
  EXPECT_GT(t.by_jact[3], 5);
  EXPECT_GT(t.by_jact[2], 5);
  EXPECT_GT(t.nonsym, 10);
  EXPECT_LT(t.worst, 1e-6);
  EXPECT_GT(t.worst_os, 1e-2);  // OpenSees errors (1) and (3)
}

// OpenSees error (3) alone, on the cone with no kinematic hardening (errors 1 and 2 do not act):
// one large step of von Mises shear; OpenSees' tangent divides by ||eta_n+1|| instead of the
// trial norm.
TEST(DruckerPrager, OpenSeesTangentOnTheConeIsNotTheDerivative) {
  const auto p = make(2e5, 1e4, 60, 0, 0, 0, 0, 0, 0, 0, 0);  // perfectly plastic von Mises
  Point s(p);
  TangentCheck t;
  const double gy = 60 / std::sqrt(3.0) / 1e4;
  check_tangent(p, s, {1e-4, -2e-4, 0.5e-4, 0, 0, 5 * gy}, t);
  ASSERT_EQ(t.checked, 1);
  std::printf("[ info ] von Mises, one step to 5 times the yield strain: corrected %.3g, OpenSees %.3g\n", t.worst,
              t.worst_os);
  EXPECT_LT(t.worst, 1e-7);
  EXPECT_GT(t.worst_os, 0.1);
}

// --- objectivity, step size, split, committed and stability tangents -----------------------

// Voigt rotation of a stress-like vector (11 22 33 12 23 31); strains rotate with the engineering
// factor on the shear terms.
Vec rotate(const double R[3][3], const Vec& v, bool strain) {
  const double f = strain ? 0.5 : 1.0;
  double t[3][3] = {{v[0], f * v[3], f * v[5]}, {f * v[3], v[1], f * v[4]}, {f * v[5], f * v[4], v[2]}};
  double r[3][3] = {};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k)
        for (int l = 0; l < 3; ++l) r[i][j] += R[i][k] * t[k][l] * R[j][l];
  return {r[0][0], r[1][1], r[2][2], r[0][1] / f, r[1][2] / f, r[2][0] / f};
}

TEST(DruckerPrager, ARotatedPathGivesTheRotatedStresses) {
  const double a = 0.7, b = -1.1, c = 0.4;  // a rotation from three angles
  const double Rx[3][3] = {{1, 0, 0}, {0, std::cos(a), -std::sin(a)}, {0, std::sin(a), std::cos(a)}};
  const double Ry[3][3] = {{std::cos(b), 0, std::sin(b)}, {0, 1, 0}, {-std::sin(b), 0, std::cos(b)}};
  const double Rz[3][3] = {{std::cos(c), -std::sin(c), 0}, {std::sin(c), std::cos(c), 0}, {0, 0, 1}};
  double T[3][3] = {}, R[3][3] = {};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) T[i][j] += Ry[i][k] * Rz[k][j];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) R[i][j] += Rx[i][k] * T[k][j];
  double worst = 0;
  long plastic = 0;
  int set = 0;
  for (const auto& p : sets()) {
    Point s(p), r(p);
    for (const Vec& e : random_path(p, 31 + set, 120)) {
      Vec sig, sig_r;
      Mat D, D_r;
      update(p, s, e, sig, D);
      update(p, r, rotate(R, e, true), sig_r, D_r);
      s.commit();
      r.commit();
      plastic += s.c(S::JACT) != 0;
      const Vec want = rotate(R, sig, false);
      const double sc = std::max(norm_contra(sig), 1.0);
      for (int i = 0; i < N; ++i) worst = std::max(worst, std::abs(sig_r[i] - want[i]) / sc);
    }
    ++set;
  }
  std::printf("[ info ] %ld plastic steps; rotated stresses within %.3g\n", plastic, worst);
  EXPECT_GT(plastic, 100);
  EXPECT_LT(worst, 1e-9);
}

// Backward Euler is first order: a non-proportional path (drained triaxial compression with
// shear superposed) at 10 to 640 steps, the error at the end against 5120 steps halves with the
// step size.
TEST(DruckerPrager, StressConvergesWithTheStepSizeAtFirstOrder) {
  const auto p = mixed();
  auto end_stress = [&](int n) {
    Point s(p);
    Vec sig{};
    Mat D;
    const double ev = -100.0 / (p.mKref + 4 * p.mGref / 3);
    for (int k = 1; k <= 10; ++k) {
      update(p, s, {0, 0, ev * k / 10, 0, 0, 0}, sig, D);
      s.commit();
    }
    for (int k = 1; k <= n; ++k) {
      const double t = static_cast<double>(k) / n;
      update(p, s, {0.4e-3 * t, -0.2e-3 * t * t, ev - 2e-3 * t, 2e-3 * std::sin(pi * t), 0, 6e-3 * t}, sig, D);
      s.commit();
    }
    return sig;
  };
  const Vec ref = end_stress(5120);
  double prev = 0;
  std::printf("[ info ] steps / error:");
  for (int n = 10; n <= 640; n *= 2) {
    const Vec sig = end_stress(n);
    double err = 0;
    for (int i = 0; i < N; ++i) err = std::max(err, std::abs(sig[i] - ref[i]) / norm_contra(ref));
    std::printf(" %d %.3g", n, err);
    if (prev > 0 && n >= 40) {
      EXPECT_GT(prev / err, 1.6) << n;  // first order: about 2 per halving
      EXPECT_LT(prev / err, 2.6) << n;
    }
    prev = err;
  }
  std::printf("\n");
  EXPECT_LT(prev, 1e-3);
}

TEST(DruckerPrager, PredictorCorrectorSplitGivesTheBitsOfUpdate) {
  int set = 0;
  long plastic = 0;
  for (const auto& p : sets()) {
    Point s(p), t(p);
    for (const Vec& e : random_path(p, 5 + set, 120)) {
      Vec sig, sig2;
      double D[N][N], D2[N][N];
      DruckerPrager::update(p, s.committed(), s.trial(), e.data(), sig.data(), D);
      if (DruckerPrager::predict(femorax::SerialInner{}, p, t.committed(), t.trial(), e.data(), sig2.data(), D2)) {
        ++plastic;
        DruckerPrager::correct(femorax::SerialInner{}, p, t.committed(), t.trial(), e.data(), sig2.data(), D2);
      }
      ASSERT_EQ(std::memcmp(sig.data(), sig2.data(), sizeof sig), 0);
      ASSERT_EQ(std::memcmp(D, D2, sizeof D), 0);
      for (int k = 0; k < NS; ++k) ASSERT_EQ(s.trial()[k], t.trial()[k]) << k;
      s.commit();
      t.commit();
    }
    ++set;
  }
  EXPECT_GT(plastic, 100);
}

TEST(DruckerPrager, CommittedTangentIsTheTangentOfTheCommittedUpdate) {
  double worst = 0;
  long n = 0, apex = 0;
  int set = 0;
  for (const auto& p : sets()) {
    for (std::uint64_t seed = 1; seed <= 4; ++seed) {
      Point s(p);
      const auto path = seed <= 2 ? random_path(p, 77 * seed + set, 120) : harden_then_extend(p, 0.6 * seed);
      for (const Vec& e : path) {
        Vec sig;
        Mat D;
        update(p, s, e, sig, D);
        s.commit();
        double Dc[N][N];
        DruckerPrager::committed_tangent(p, s.committed(), Dc);
        const double sc = p.mKref * s.c(S::FACTOR) + 2 * p.mGref * s.c(S::FACTOR);
        Vec eta;
        const double I1 = sig[0] + sig[1] + sig[2];
        for (int i = 0; i < N; ++i) eta[i] = sig[i] - (i < 3 ? I1 / 3 : 0) - s.c(S::BETA + i);
        apex += s.c(S::JACT) != 0 && norm_contra(eta) < 1e-9 * std::max(std::abs(I1), 1.0);
        ++n;
        for (int i = 0; i < N; ++i)
          for (int j = 0; j < N; ++j) worst = std::max(worst, std::abs(Dc[i][j] - D[i][j]) / sc);
      }
    }
    ++set;
  }
  std::printf("[ info ] %ld committed tangents (%ld at the apex) within %.3g of the update's\n", n, apex, worst);
  EXPECT_GT(apex, 20);
  EXPECT_LT(worst, 1e-9);
}

TEST(DruckerPrager, StabilityTangentIsTheElasticTangentAtThePointsModuli) {
  auto p = sand();
  p.mElastFlag = 1;
  Point s(p);
  Vec sig;
  Mat D;
  update(p, s, {-5e-4, -5e-4, -5e-4, 0, 0, 0}, sig, D);
  s.commit();
  const double f = s.c(S::FACTOR);
  ASSERT_GT(f, 1.2);
  EXPECT_EQ(DruckerPrager::stability_scale(p, s.committed()), f);
  double Ds[N][N], D0[N][N];
  DruckerPrager::stability_tangent(p, s.committed(), Ds);
  DruckerPrager::initial_tangent(p, D0);
  const Mat ce = Ce(p.mKref * f, p.mGref * f);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
      EXPECT_NEAR(Ds[i][j], ce[i][j], 1e-15 * ce[0][0]);
      EXPECT_EQ(D0[i][j], Ce(p.mKref, p.mGref)[i][j]);
    }
  // recorded stress: the committed update's
  double rs[N];
  std::array<double, NS> scratch{};
  DruckerPrager::recorded_stress(p, s.committed(), Strided<double>{scratch.data(), 1}, nullptr, rs);
  for (int i = 0; i < N; ++i) EXPECT_EQ(rs[i], sig[i]);
}

// OpenSees' while (!okay) loop never ends on a NaN strain (no surface is marked active); the port
// stops after kMaxPasses passes.
TEST(DruckerPrager, ANaNStrainEnds) {
  const auto p = rock();
  for (bool os : {false, true}) {
    Point s(p);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    Vec sig;
    Mat D;
    if (os)
      update<true>(p, s, {nan, 0, 0, 0, 0, 0}, sig, D);
    else
      update(p, s, {nan, 0, 0, 0, 0, 0}, sig, D);
    EXPECT_TRUE(std::isnan(sig[0]));
  }
}

}  // namespace
