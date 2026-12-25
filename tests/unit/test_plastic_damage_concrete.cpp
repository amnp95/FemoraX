// PlasticDamageConcrete and its hardening laws: against OpenSees' ASDConcrete3DMaterial (reference driver concrete_material,
// which makes the concretes with OpenSees' own command) and against closed forms.

#include "concrete_reference.hpp"
#include "physics/common/small_dense.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using namespace femorax;
using C = PlasticDamageConcrete;
using V6 = std::array<double, 6>;

const char* const kConcretes[] = {"c30", "soft", "ductile"};

test::ReferenceFile read(const std::string& name) {
  auto r = test::read_reference(test::reference_data_dir() / "nd" / ("PlasticDamageConcrete_" + name + ".txt"));
  EXPECT_EQ(r.header.at("opensees_commit"), test::opensees_tetrahedra_commit);
  return r;
}

struct Point {  // the material at one point, on contiguous state
  C::Params p;
  std::array<double, C::NSTATE> committed{}, trial{};
  V6 stress{};
  double tangent[6][6] = {};
  void try_strain(const V6& e) {
    C::update(p, Strided<const double>{committed.data(), 1}, Strided<double>{trial.data(), 1}, e.data(), stress.data(), tangent);
  }
  void step(const V6& e) {
    try_strain(e);
    committed = trial;
  }
};

TEST(PlasticDamageConcrete, LawsAreOpenSees) {
  for (const std::string name : kConcretes) {
    const auto ref = read(name + "_laws");
    double worst = 0.0;
    std::size_t row = 0;
    while (row < ref.rows.size()) {
      const double size = ref.rows[row][0];
      const auto p = test::reference_concrete(ref.values("concrete"), size);
      for (const HardeningLaw* law : {&p.tension, &p.compression}) {
        const double which = law == &p.tension ? 0.0 : 1.0;
        for (int i = 0; i < law->n; ++i, ++row) {
          ASSERT_LT(row, ref.rows.size());
          const auto& r = ref.rows[row];
          ASSERT_EQ(r[0], size);
          ASSERT_EQ(r[1], which);
          const double want[3] = {r[2], r[3], r[4]}, got[3] = {law->x[i], law->y[i], law->q[i]};
          for (int k = 0; k < 3; ++k) worst = std::max(worst, std::fabs(got[k] - want[k]) / (std::fabs(want[k]) + 1e-300));
        }
      }
    }
    std::printf("  %s: %zu law points within %.1e\n", name.c_str(), ref.rows.size(), worst);
    EXPECT_LE(worst, 1e-13);
  }
}

// To rounding where the axes are principal; with shears as far as OpenSees finds the principal stresses, whose rotations stop
// at 1e-8 in stress units.
TEST(PlasticDamageConcrete, FollowsOpenSeesAlongStrainPaths) {
  for (const std::string name : kConcretes)
    for (const std::string path : {"crack", "crush", "shear", "walk"}) {
      SCOPED_TRACE(name + " " + path);
      const auto ref = read(name + "_" + path);
      Point m{test::reference_concrete(ref.values("concrete"), ref.values("size").at(0))};
      double stress = 0.0, tangent = 0.0, largest = 0.0;
      for (const auto& r : ref.rows) largest = std::max(largest, std::fabs(*std::max_element(r.begin() + 7, r.begin() + 13)));
      for (const auto& r : ref.rows) {
        V6 e;
        std::copy_n(r.begin() + 1, 6, e.begin());
        if (static_cast<int>(r[0]) % 7 == 6) {  // a trial that is thrown away leaves no trace
          V6 other;
          for (std::size_t i = 0; i < 6; ++i) other[i] = -1.7 * e[i] + 0.3e-4;
          m.try_strain(other);
        }
        m.step(e);
        for (std::size_t i = 0; i < 6; ++i) stress = std::max(stress, std::fabs(m.stress[i] - r[7 + i]) / largest);
        for (std::size_t i = 0; i < 6; ++i)
          for (std::size_t j = 0; j < 6; ++j) tangent = std::max(tangent, std::fabs(m.tangent[i][j] - r[13 + 6 * i + j]) / m.p.E);
      }
      std::printf("  %-8s %-6s stress %.1e of the largest, tangent %.1e of E\n", name.c_str(), path.c_str(), stress, tangent);
      const bool shears = path == "shear" || path == "walk";
      EXPECT_LE(stress, shears ? 1e-9 : 1e-12);
      EXPECT_LE(tangent, shears ? 1e-8 : 1e-12);
    }
}

// Without Poisson's effect a bar pulled or pushed along one axis carries its law's stress; unloading goes straight to the
// plastic strain; cracks that close give the whole stiffness back.
TEST(PlasticDamageConcrete, UniaxialClosedForms) {
  C::Params p;
  p.E = 3.0e4;
  const auto laws = compile::concrete_laws_from_strength(p.E, 30.0, 3.0, 1.0);
  compile::set_concrete_laws(p, laws, 0.0);
  const double fc = 30.0, near = 1e-7 * fc;  // OpenSees' laws work in steps of 1e-11 in strain: 1e-8 of fc in stress
  for (const double sign : {1.0, -1.0}) {
    const HardeningLaw& law = sign > 0.0 ? p.tension : p.compression;
    Point m{p};
    const double end = 1.5 * law.x[law.n - 1];
    double x = 0.0;
    for (int k = 1; k <= 400; ++k) {
      x = end * k / 400.0;
      m.step({sign * x, 0, 0, 0, 0, 0});
      const auto want = HardeningLaw::at(law, x);
      ASSERT_NEAR(m.stress[0], sign * want.y, 1e-9 * fc) << "strain " << x;  // OpenSees' laws start at y_tol, not at zero
      ASSERT_NEAR(m.stress[1], 0.0, 1e-12 * fc);
    }
    const auto top = HardeningLaw::at(law, x);
    const double plastic = top.x - top.q / p.E;
    m.step({sign * plastic, 0, 0, 0, 0, 0});
    EXPECT_NEAR(m.stress[0], 0.0, near);
    const double half = 0.5 * (x + plastic);
    m.step({sign * half, 0, 0, 0, 0, 0});
    EXPECT_NEAR(m.stress[0], sign * 0.5 * top.y, near);
    if (sign > 0.0) {  // cracked, then pushed: the concrete's own stiffness from the plastic strain on
      const double push = 0.25 * fc / p.E;
      m.step({plastic - push, 0, 0, 0, 0, 0});
      EXPECT_NEAR(m.stress[0], -0.25 * fc, near);
      EXPECT_NEAR(m.tangent[0][0], p.E, 1e-9 * p.E);
    }
  }
}

// The energy below the falling part times the element's size does not depend on the size (Bazant and Oh's crack band), within
// OpenSees' 0.1 %, until the element is so large that the law would snap back.
TEST(PlasticDamageConcrete, TheFractureEnergyDoesNotDependOnTheElement) {
  const double E = 3.0e4;
  const auto laws = compile::concrete_laws_from_strength(E, 30.0, 3.0, 50.0);
  const auto energy = [&](const HardeningLaw& law) {  // from the peak, with the unloading there, as long as the stress falls
    int peak = 0;
    for (int i = 1; i < law.n; ++i)
      if (law.y[i] > law.y[peak]) peak = i;
    while (law.y[peak + 1] == law.y[peak]) ++peak;
    const double damage = 1.0 - law.y[peak] / law.q[peak];
    double g = 0.5 * law.y[peak] * law.y[peak] / ((1.0 - damage) * E);
    for (int i = peak + 1; i < law.n && law.y[i] < law.y[i - 1]; ++i) g += 0.5 * (law.y[i] + law.y[i - 1]) * (law.x[i] - law.x[i - 1]);
    return g;
  };
  for (const auto* given : {&laws.tension, &laws.compression}) {
    const double want = 50.0 * energy(compile::concrete_law(E, *given));
    for (const double size : {5.0, 25.0, 80.0, 150.0})
      EXPECT_NEAR(size * energy(compile::concrete_law(E, *given, size, 50.0)), want, 2e-3 * want) << size;
  }
}

PlasticDamageConcrete::Params cracking_concrete(double cdf) {
  C::Params p;
  p.E = 3.0e7;
  p.nu = 0.2;
  p.cdf = cdf;
  compile::set_concrete_laws(p, {{{1e-4, 5e-4, 3e-3}, {3000.0, 900.0, 30.0}, {0.0, 0.7, 0.99}},
                                 {{5e-4, 2e-3, 1e-2}, {15000.0, 30000.0, 6000.0}, {0.0, 0.1, 0.8}}, 0.2}, 0.15);
  return p;
}

// The derivative that the search through the thickness and the shells' internal modes step with is the stress's, against central
// differences; where a difference crosses a corner of the law it is not one.
TEST(PlasticDamageConcrete, TheDerivativeIsTheStresses) {
  for (const double cdf : {0.0, 1.0}) {
    const C::Params p = cracking_concrete(cdf);
    std::mt19937_64 random(7);
    const auto in = [&] { return 2.0 * static_cast<double>(random() >> 11) / 9007199254740992.0 - 1.0; };
    std::vector<double> off;
    int damaged = 0;
    for (int t = 0; t < 2000; ++t) {
      double state[C::NSTATE] = {}, next[C::NSTATE], e[6], stress6[6], D[6][6], S[6];
      const double size = 1e-4 * std::pow(30.0, 0.5 * (1.0 + in()));
      for (double& x : e) x = size * in();
      C::update(p, {state, 1}, {next, 1}, e, stress6, D);
      std::copy(next, next + C::NSTATE, state);
      for (double& x : e) x += 0.3 * size * in();
      const auto start = C::start(p, state[6], state[7]);
      const auto at = [&](const double* x, C::Split& r) {
        C::hooke(p, x, S);
        for (int i = 0; i < 6; ++i) S[i] += state[i];
        C::split(p, S, start, r);
      };
      C::Split r, up, down;
      C::Tangent T;
      at(e, r);
      C::tangent(p, r, start, T);
      damaged += r.dt > 0.01 || r.dc > 0.01 ? 1 : 0;
      double worst = 0.0, largest = 0.0;
      for (int k = 0; k < 6; ++k) {
        const double h = 1e-6 * size, x = e[k];
        e[k] = x + h;
        at(e, up);
        e[k] = x - h;
        at(e, down);
        e[k] = x;
        for (int i = 0; i < 6; ++i) {
          const double difference = (C::stress(up, i) - C::stress(down, i)) / (2.0 * h);
          worst = std::max(worst, std::fabs(difference - T(i, k)));
          largest = std::max(largest, std::fabs(difference));
        }
      }
      off.push_back(worst / largest);
    }
    std::sort(off.begin(), off.end());
    std::printf("  cdf %.0f: %d of 2000 damaged; off by %.1e (median), %.1e (99 %%), %.1e (largest)\n", cdf, damaged, off[1000],
                off[1979], off[1999]);
    EXPECT_GT(damaged, 1000);
    EXPECT_LE(off[1000], 1e-9);
    EXPECT_LE(off[1979], 1e-7);
  }
}

// Every search through the thickness ends without stress there, also in layers that soften so much in a step that the stress
// comes close to zero, turns away and crosses it much further on.
TEST(PlasticDamageConcrete, EverySearchThroughTheThicknessEnds) {
  const C::Params p = cracking_concrete(0.0);
  std::mt19937_64 random(11);
  const auto in = [&] { return 2.0 * static_cast<double>(random() >> 11) / 9007199254740992.0 - 1.0; };
  double worst = 0.0;
  int jumps = 0;
  for (int path = 0; path < 3000; ++path) {
    double state[C::NLAYER] = {}, next[C::NLAYER], direction[5], eps[5], sig[5], D[5][5], stress6[6], T[6][6], other[C::NLAYER];
    const double top = 1e-3 * std::pow(10.0, in());
    for (double& x : direction) x = in();
    for (int k = 1; k <= 60; ++k) {
      for (int i = 0; i < 5; ++i) eps[i] = top * k / 60.0 * direction[i] * (k > 40 ? (80.0 - k) / 40.0 : 1.0);
      C::update_layer(p, {state, 1}, {next, 1}, eps, sig, D);
      const double e[6] = {eps[0], eps[1], next[8], eps[2], eps[4], eps[3]};
      C::update(p, {state, 1}, {other, 1}, e, stress6, T);
      double largest = 0.0;
      for (const double s : stress6) largest = std::max(largest, std::fabs(s));
      worst = std::max(worst, std::fabs(stress6[2]) / largest);
      jumps += std::fabs(next[8] - state[8]) > 5.0 * top / 60.0 ? 1 : 0;
      std::copy(next, next + C::NLAYER, state);
    }
  }
  std::printf("  180000 steps, %d of them jumps: at most %.1e of the largest stress left through the thickness\n", jumps, worst);
  EXPECT_GT(jumps, 100);
  EXPECT_LE(worst, 1e-5);
}

// A layer of a shell is the 3D material at the strain through the thickness that leaves no stress there.
TEST(PlasticDamageConcrete, LayersHaveNoStressThroughTheThickness) {
  for (const std::string name : {"c30", "soft"}) {
    const auto ref = read(name + "_walk");
    const auto p = test::reference_concrete(ref.values("concrete"), ref.values("size").at(0));
    std::array<double, C::NLAYER> committed{}, trial{};
    double worst = 0.0, slope = 0.0, kept = 0.0, unloaded = 0.0;
    int steps = 0, elastic = 0;
    for (const auto& r : ref.rows) {
      const double e[5] = {r[1], r[2], r[4], r[6], r[5]};  // 11 22 12 31 23
      double s[5], k[5][5];
      C::update_layer(p, Strided<const double>{committed.data(), 1}, Strided<double>{trial.data(), 1}, e, s, k);
      // The strain through the thickness, from the state: Hooke's stress there less the effective stress.
      double lo = -0.05, hi = 0.05;
      const auto through = [&](double x, V6& stress, std::array<double, C::NLAYER>& st, double t[6][6]) {
        const V6 full = {e[0], e[1], x, e[2], e[4], e[3]};
        C::update(p, Strided<const double>{committed.data(), 1}, Strided<double>{st.data(), 1}, full.data(), stress.data(), t);
        return stress[2];
      };
      V6 stress;
      std::array<double, C::NLAYER> st;
      double t[6][6];
      if (through(lo, stress, st, t) < 0.0 && through(hi, stress, st, t) > 0.0) {
        for (int i = 0; i < 80; ++i) {
          const double mid = 0.5 * (lo + hi);
          (through(mid, stress, st, t) < 0.0 ? lo : hi) = mid;
        }
        const double want[5] = {stress[0], stress[1], stress[3], stress[5], stress[4]};
        for (int i = 0; i < 5; ++i) worst = std::max(worst, std::fabs(s[i] - want[i]) / 30.0);
        ++steps;
      }
      slope = std::max(slope, std::fabs(k[0][0]) / p.E);
      committed = trial;
      // The committed state read back: the stress just computed; and the stiffness D of unloading, by 40 % of the stress. (A
      // little may still damage it: a step scales the tensile and the compressive part of the effective stress differently, and
      // each part's criterion reads both. Where cracks weaken the compression, by a share that changes the same way, the stiffness
      // is not this one either: "soft" is not compared.)
      double again[5], D[5][5], inverse[5][5], less[5], k2[5][5], back[5];
      C::committed_layer(p, Strided<const double>{committed.data(), 1}, e, again, D);
      ASSERT_TRUE(invert_small(D, inverse));
      for (int i = 0; i < 5; ++i) {
        kept = std::max(kept, std::fabs(again[i] - s[i]) / 30.0);
        back[i] = e[i];
        for (int j = 0; j < 5; ++j) back[i] -= 0.4 * inverse[i][j] * s[j];
      }
      C::update_layer(p, Strided<const double>{committed.data(), 1}, Strided<double>{trial.data(), 1}, back, less, k2);
      if (p.cdf > 0.0 || trial[6] != committed[6] || trial[7] != committed[7]) continue;
      ++elastic;
      for (int i = 0; i < 5; ++i) {
        unloaded = std::max(unloaded, std::fabs(less[i] - 0.6 * s[i]) / 30.0);
        for (int j = 0; j < 5; ++j) unloaded = std::max(unloaded, std::fabs(k2[i][j] - D[i][j]) / p.E);
      }
    }
    std::printf("  %s: %d steps, layer stresses within %.1e of fc; read back within %.1e, %d unloadings within %.1e\n",
                name.c_str(), steps, worst, kept, elastic, unloaded);
    EXPECT_GE(elastic, p.cdf > 0.0 ? 0 : 60);
    EXPECT_LE(kept, 1e-9);  // the step adds what the search's next pass would do to the stresses (kThrough); the state does not
    EXPECT_LE(unloaded, 1e-9);
    EXPECT_GE(steps, 60);
    EXPECT_LE(worst, 1e-8);
    EXPECT_LE(slope, 1.2);
  }
}

TEST(PlasticDamageConcrete, LawsThatCannotBeUsedAreRefused) {
  using compile::concrete_law;
  const double E = 3.0e4;
  EXPECT_THROW(concrete_law(E, {{0.0, 1e-4}, {0.0}, {}}), std::invalid_argument);
  EXPECT_THROW(concrete_law(E, {{0.0, 0.0}, {0.0, 0.0}, {}}), std::invalid_argument);
  EXPECT_THROW(concrete_law(E, {{}, {}, {}}), std::invalid_argument);
  std::vector<double> many(20, 1.0);
  for (std::size_t i = 0; i < many.size(); ++i) many[i] = 1e-4 * static_cast<double>(i + 1);
  EXPECT_THROW(concrete_law(E, {many, many, {}}), std::invalid_argument);
  EXPECT_THROW(compile::concrete_laws_from_strength(E, 0.0), std::invalid_argument);
}

}  // namespace
