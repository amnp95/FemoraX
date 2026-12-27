// PlasticSteel, the yielding steel of shell plates (docs/design.md, "Cables, links and yielding steel"), against exact solutions:
//   - tension, compression and shear past yield, with isotropic and kinematic hardening; the reversal after each;
//   - equal stresses both ways yield at the yield stress, and every plastic step ends on the yield surface;
//   - the tangent is the stress's derivative, symmetric and never stiffer than the elastic one;
//   - the answer does not depend on the units, and huge strain steps stay finite and on the surface;
//   - straining never gives plastic work back.
// Against OpenSees' J2PlateFibre: test_layered_shell_section.cpp and test_inelastic_shells.cpp.

#include "physics/materials/plastic_steel.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

#include "physics/common/sym_eigen.hpp"

namespace {

using namespace femorax;
using Steel = PlasticSteel;

Steel::Params steel(double Hiso = 8.0e5, double Hkin = 2.5e6) { return Steel::make(2.0e8, 0.3, 7.85, 2.48e5, Hiso, Hkin); }

struct Point {
  explicit Point(const Steel::Params& q) : p(q) {}
  Steel::Params p;
  double a[Steel::NLAYER] = {}, b[Steel::NLAYER] = {}, sig[5] = {}, D[5][5] = {};
  void at(const double eps[5]) { Steel::update_layer(p, {a, 1}, {b, 1}, eps, sig, D); }
  void commit() { std::copy(b, b + Steel::NLAYER, a); }
  double along = 0.0, across = 0.0;  // the strains reached
  // Strained to e along 1 with the other stresses zero.
  double pull(double e) {
    double eps[5] = {e, across - p.nu * (e - along), 0, 0, 0};
    for (int it = 0; it < 60; ++it) {
      at(eps);
      if (std::fabs(sig[1]) <= 1e-13 * p.fy) break;
      eps[1] -= sig[1] / D[1][1];
    }
    EXPECT_LE(std::fabs(sig[1]), 1e-12 * p.fy);
    along = e, across = eps[1];
    return sig[0];
  }
};

// Pulled to e and back past yield the other way.
TEST(PlasticSteel, TensionFollowsTheBilinearLaw) {
  using Moduli = std::pair<double, double>;
  for (const auto& [Hiso, Hkin] : {Moduli{0.0, 0.0}, Moduli{4.0e6, 0.0}, Moduli{0.0, 4.0e6}, Moduli{1.5e6, 2.5e6}}) {
    Point x{steel(Hiso, Hkin)};
    const double E = x.p.E, fy = x.p.fy, H = Hiso + Hkin, top = 0.01;
    double s = 0.0;
    for (const double e : {0.5 * fy / E, 0.999 * fy / E, 0.003, top}) {
      s = x.pull(e);
      EXPECT_NEAR(s, e * E <= fy ? E * e : (fy + H * e) / (1.0 + H / E), 1e-11 * fy) << Hiso << " " << Hkin << " " << e;
      x.commit();
    }
    // Isotropic hardening widens the elastic range, kinematic hardening moves it.
    const double ep = top - s / E, yield = fy + Hiso * ep, back = Hkin * ep, first = back - yield;
    const double e1 = top + (first - s) / E;
    EXPECT_NEAR(x.pull(e1 + 1e-9), first + 1e-9 * E, 1e-10 * fy);
    x.commit();
    const double e2 = e1 - 0.004;
    EXPECT_NEAR(x.pull(e2), first - 0.004 * H / (1.0 + H / E), 1e-10 * fy);
  }
}

TEST(PlasticSteel, ShearYieldsAtFyOverTheRootOfThree) {
  for (int c = 2; c < 5; ++c) {
    Point x{steel()};
    const double G = x.p.E / 2.6, ty = x.p.fy / std::sqrt(3.0), H = (x.p.Hiso + x.p.Hkin) / 3.0;
    for (const double g : {0.5 * ty / G, 0.004, 0.02, 0.1}) {
      double eps[5] = {};
      eps[c] = g;
      x.at(eps);
      EXPECT_NEAR(x.sig[c], g * G <= ty ? G * g : (ty + H * g) / (1.0 + H / G), 1e-12 * ty) << c << " " << g;
      for (int i = 0; i < 5; ++i) {
        if (i != c) {
          EXPECT_EQ(x.sig[i], 0.0);
        }
      }
      x.commit();
    }
  }
}

double surface(const Steel::Params& p, const double* state, const double sig[5]) {
  double ep[5], xsi[5];
  std::copy(state, state + 5, ep);
  Steel::relative(p, sig, ep, xsi);
  return Steel::size(xsi) / (std::sqrt(2.0 / 3.0) * (p.fy + p.Hiso * state[5])) - 1.0;
}

TEST(PlasticSteel, EveryPlasticStepEndsOnTheSurfaceAndTakesWork) {
  std::mt19937 gen(17);
  std::normal_distribution<double> normal;
  int plastic = 0;
  for (int path = 0; path < 200; ++path) {
    Point x{steel(path % 3 == 0 ? 0.0 : 8.0e5, path % 4 == 0 ? 0.0 : 2.5e6)};
    double eps[5] = {};
    const double step = path % 5 == 0 ? 10.0 : 2e-3;  // every fifth path: strains of a thousand percent a step
    for (int n = 0; n < 40; ++n) {
      for (double& e : eps) e += step * normal(gen);
      x.at(eps);
      for (const double s : x.sig) ASSERT_TRUE(std::isfinite(s));
      const double off = surface(x.p, x.b, x.sig);
      EXPECT_LE(off, 1e-13 + 1e-16 * x.p.E * step / x.p.fy * 40);
      if (x.b[6] > 0.0) {
        ++plastic;
        EXPECT_GE(off, -1e-13 - 1e-16 * x.p.E * step / x.p.fy * 40);
        EXPECT_GT(x.b[5], x.a[5]);
        double work = 0.0;  // of the relative stress on the plastic strains
        double ep[5], xsi[5];
        std::copy(x.b, x.b + 5, ep);
        Steel::relative(x.p, x.sig, ep, xsi);
        for (int i = 0; i < 5; ++i) work += xsi[i] * (x.b[i] - x.a[i]);
        EXPECT_GT(work, 0.0);
        // The work equals the yield stress times the hardening variable's growth.
        EXPECT_NEAR(work, (x.p.fy + x.p.Hiso * x.b[5]) * (x.b[5] - x.a[5]), 1e-9 * work);
      } else {
        for (int i = 0; i < 6; ++i) EXPECT_EQ(x.b[i], x.a[i]);
      }
      x.commit();
      // The committed state gives back its stress.
      double sig[5], D[5][5];
      Steel::committed_layer(x.p, {x.a, 1}, eps, sig, D);
      for (int i = 0; i < 5; ++i) EXPECT_NEAR(sig[i], x.sig[i], 1e-13 * (x.p.fy + x.p.E * std::fabs(eps[i])));
    }
  }
  EXPECT_GT(plastic, 4000);
  // Equal stresses both ways yield at the yield stress.
  Point x{steel(0.0, 0.0)};
  const double eps[5] = {0.01, 0.01, 0, 0, 0};
  x.at(eps);
  EXPECT_NEAR(x.sig[0], x.p.fy, 1e-13 * x.p.fy);
  EXPECT_NEAR(x.sig[1], x.p.fy, 1e-13 * x.p.fy);
}

TEST(PlasticSteel, TheTangentIsTheDerivativeAndNeverStifferThanElastic) {
  std::mt19937 gen(19);
  std::normal_distribution<double> normal;
  double C[5][5];
  Steel::elastic_tangent(steel(), C);
  int plastic = 0;
  for (int trial = 0; trial < 300; ++trial) {
    Point x{steel(trial % 3 == 0 ? 0.0 : 8.0e5, trial % 4 == 0 ? 0.0 : 2.5e6)};
    double eps[5] = {};
    for (double& e : eps) e = 3e-3 * normal(gen);
    x.at(eps);
    x.commit();
    for (double& e : eps) e += 2e-3 * normal(gen);
    x.at(eps);
    double D[5][5];
    std::copy(&x.D[0][0], &x.D[0][0] + 25, &D[0][0]);
    const bool yields = x.b[6] != 0.0;
    plastic += yields ? 1 : 0;
    for (int j = 0; j < 5; ++j) {
      const double d = 1e-8, keep = eps[j];
      double up[5];
      eps[j] = keep + d;
      x.at(eps);
      std::copy(x.sig, x.sig + 5, up);
      const bool same = (x.b[6] != 0.0) == yields;
      eps[j] = keep - d;
      x.at(eps);
      eps[j] = keep;
      if (!same || (x.b[6] != 0.0) != yields) continue;  // a corner between the two
      for (int i = 0; i < 5; ++i) EXPECT_NEAR((up[i] - x.sig[i]) / (2 * d), D[i][j], 1e-6 * C[0][0]) << i << j;
    }
    // Symmetric; C - D has no negative eigenvalue, nor has D: the stable step of the elastic steel holds.
    double less[5][5], own[5][5];
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j) {
        EXPECT_NEAR(D[i][j], D[j][i], 1e-14 * C[0][0]);
        less[i][j] = 0.5 * (D[i][j] + D[j][i]) - C[i][j];
        own[i][j] = -0.5 * (D[i][j] + D[j][i]);
      }
    EXPECT_LE(max_eigenvalue_symmetric(less), 1e-12 * C[0][0]);
    EXPECT_LE(max_eigenvalue_symmetric(own), 1e-12 * C[0][0]);
  }
  EXPECT_GT(plastic, 200);
}

TEST(PlasticSteel, TheUnitsDoNotMatter) {
  std::mt19937 gen(23);
  std::normal_distribution<double> normal;
  std::vector<std::vector<double>> paths(60, std::vector<double>(5));
  std::vector<double> sum(5, 0.0);
  for (auto& e : paths)
    for (std::size_t i = 0; i < 5; ++i) e[i] = sum[i] += 1.5e-3 * normal(gen);
  std::vector<double> want;
  for (const double unit : {1.0, 1e3, 1e-3, 1e-6, 0.145038}) {  // kPa, Pa, MPa, GPa, psi
    const Steel::Params kpa = steel();
    Point x{Steel::make(kpa.E * unit, kpa.nu, kpa.rho, kpa.fy * unit, kpa.Hiso * unit, kpa.Hkin * unit)};
    std::vector<double> got;
    for (const auto& e : paths) {
      x.at(e.data());
      x.commit();
      for (const double s : x.sig) got.push_back(s / unit);
    }
    if (want.empty()) want = got;
    for (std::size_t i = 0; i < got.size(); ++i) EXPECT_NEAR(got[i], want[i], 1e-12 * x.p.E / unit * 1e-2);
  }
}

}  // namespace
