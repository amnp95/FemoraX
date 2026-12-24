// The multi-yield materials' trial buffer: an update copies into it only the yield surfaces in which it differs from the
// committed buffer (soil::MovedSurfaces, STATE::GEN and STATE::MOVED). Whatever the buffer went through before, the
// update must give the bits it gives with a buffer of garbage, which gets the full copy.

#include "physics/materials/pressure_depend_multi_yield.hpp"
#include "physics/materials/pressure_depend_multi_yield02.hpp"
#include "physics/materials/pressure_depend_multi_yield03.hpp"
#include "physics/materials/pressure_independ_multi_yield.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using femorax::soil::MovedSurfaces;

template <class Input>
Input sand() {
  Input in{};
  in.rho = 1.9;
  in.refShearModul = 7.0e4;
  in.refBulkModul = 18.0e4;
  in.frictionAng = 32.0;
  in.peakShearStra = 0.1;
  in.refPress = 101.0;
  in.pressDependCoe = 0.5;
  in.phaseTransformAng = 27.0;
  return in;
}

void input(femorax::PressureDependMultiYieldInput& in, int surfaces) {
  in = sand<femorax::PressureDependMultiYieldInput>();
  in.contractionParam1 = 0.07;
  in.dilationParam1 = 0.4;
  in.dilationParam2 = 2.0;
  in.liquefactionParam1 = 10.0;
  in.liquefactionParam2 = 0.01;
  in.liquefactionParam4 = 1.0;
  in.numberOfYieldSurf = surfaces;
  in.e = 0.6;
  in.volLimit1 = 0.9;
  in.volLimit2 = 0.02;
  in.volLimit3 = 0.7;
  in.atm = 101.0;
  in.cohesi = 0.3;
  in.pv = 1.0;
}
void input(femorax::PressureDependMultiYield02Input& in, int surfaces) {
  in = sand<femorax::PressureDependMultiYield02Input>();
  in.contractionParam1 = 0.045;
  in.contractionParam3 = 0.15;
  in.dilationParam1 = 0.06;
  in.dilationParam3 = 0.15;
  in.numberOfYieldSurf = surfaces;
}
void input(femorax::PressureDependMultiYield03Input& in, int surfaces) {
  in = sand<femorax::PressureDependMultiYield03Input>();
  in.mType = 0;
  in.ca = 0.087;
  in.cb = 3.0;
  in.cc = 0.2;
  in.cd = 16.0;
  in.ce = 2.0;
  in.da = 0.18;
  in.db = 3.0;
  in.dc = -0.2;
  in.numberOfYieldSurf = surfaces;
}
void input(femorax::PressureIndependMultiYieldInput& in, int surfaces) {
  in.rho = 2.0;
  in.refShearModul = 60.0e3;
  in.refBulkModul = 150.0e3;
  in.cohesi = 5.0;
  in.peakShearStra = 0.1;
  in.frictionAng = 30.0;
  in.refPress = 80.0;
  in.pressDependCoe = 0.5;
  in.numberOfYieldSurf = surfaces;
}

// 6,000 updates of one point: compression in the elastic stage, the switch, then shear steps of random size and
// direction with elastic and yielding ones, load reversals, discarded trials (one or several, near and far) and now
// and then a trial made a copy of the committed buffer. Every update against one into garbage.
template <class M, int NS>
void random_history(const char* name) {
  using S = typename M::STATE;
  typename M::Input in{};
  input(in, NS);
  typename M::Params p{};
  ASSERT_EQ(M::setup(in, p), M::Ok);
  std::vector<double> C(M::NSTATE), T(M::NSTATE), G(M::NSTATE);
  M::initial_state(p, {C.data(), 1});
  M::initial_state(p, {T.data(), 1});
  std::mt19937 rng(20261223);
  const auto uniform = [&] { return static_cast<double>(rng()) / 4294967296.0; };
  double eps[6] = {}, dir[6] = {0, 0, 0, 1, 0, 0};
  long updates = 0, yielding = 0, copied = 0, copied_yielding = 0;
  const auto update = [&](const double* e) {
    const std::uint64_t copy = M::Moved::to_copy(C[S::GEN], T[S::GEN], {C.data(), 1}, {T.data(), 1}, S::MOVED);
    int surfaces = 0;
    for (int i = 1; i <= NS; ++i) surfaces += M::Moved::has(copy, i);
    double s[6], D[6][6], sg[6], Dg[6][6];
    M::update(p, {C.data(), 1}, {T.data(), 1}, e, s, D);
    for (auto& v : G) v = -7e300;
    M::update(p, {C.data(), 1}, {G.data(), 1}, e, sg, Dg);
    ASSERT_EQ(std::memcmp(T.data(), G.data(), sizeof(double) * T.size()), 0) << name << ", update " << updates;
    ASSERT_EQ(std::memcmp(s, sg, sizeof s), 0) << name << ", update " << updates;
    ASSERT_EQ(std::memcmp(D, Dg, sizeof D), 0) << name << ", update " << updates;
    ASSERT_TRUE(std::isfinite(s[0])) << name << ", update " << updates;
    ++updates;
    copied += surfaces;
    if (p.loadStage == 1 && T[S::GEN] != C[S::GEN]) {
      ++yielding;
      copied_yielding += surfaces;
    }
  };
  for (int k = 0; k < 6000; ++k) {
    p.loadStage = k < 20 ? 0 : 1;
    if (k < 20) {
      for (int c = 0; c < 3; ++c) eps[c] -= 3e-5;
    } else {
      if (uniform() < 0.02) {  // a new direction: a reversal or a turn
        const double flip = uniform() < 0.5 ? -1.0 : 1.0;
        for (int c = 0; c < 6; ++c) dir[c] = flip * dir[c] + (c < 3 ? 0.05 : 0.6) * (uniform() - 0.5);
      }
      const double size = std::pow(10.0, -7.0 + 2.5 * uniform());
      for (int c = 0; c < 6; ++c) eps[c] += size * dir[c] - 0.02 * size * eps[c] / 1e-3;
    }
    for (int discarded = uniform() < 0.2 ? 1 + static_cast<int>(2.9 * uniform()) : 0; discarded > 0; --discarded) {
      double far[6];
      const double scale = std::pow(10.0, -7.0 + 4.0 * uniform());
      for (int c = 0; c < 6; ++c) far[c] = eps[c] + scale * (uniform() - 0.5);
      update(far);
      if (testing::Test::HasFatalFailure()) return;
    }
    if (uniform() < 0.01) T = C;
    update(eps);
    if (testing::Test::HasFatalFailure()) return;
    std::swap(C, T);  // commit
  }
  std::printf("[ %s: %ld updates, %ld yielding; surfaces copied per update %.2f, per yielding one %.2f of %d ]\n", name,
              updates, yielding, static_cast<double>(copied) / static_cast<double>(updates),
              static_cast<double>(copied_yielding) / static_cast<double>(yielding), NS);
  EXPECT_GT(yielding, 1000);
  EXPECT_GT(updates - yielding, 100);  // the more surfaces, the smaller the elastic range
  EXPECT_LT(static_cast<double>(copied_yielding), 0.4 * NS * static_cast<double>(yielding));
}

TEST(MultiYieldState, TheSurfacesToCopyFollowTheGenerations) {
  using Set = MovedSurfaces<20>;
  double c[2] = {5.0, 6.0}, t[2] = {5.0, 9.0};
  const auto copy = [&](double gen_t) { return Set::to_copy(c[0], gen_t, {c, 1}, {t, 1}, 1); };
  EXPECT_EQ(copy(5.0), 0u);
  EXPECT_EQ(copy(4.0), 6u);  // the buffer the committed one was updated from
  EXPECT_EQ(copy(6.0), 9u);  // an update that was not committed
  for (const double other : {3.0, 7.0, 0.0, -1.0, 1e300, std::nan("")}) EXPECT_EQ(copy(other), Set::first(20));
}

template <int NS, int EXTRA = 0>
void check_sets() {
  using Set = MovedSurfaces<NS, EXTRA>;
  EXPECT_EQ(Set::first(0), 0u);
  EXPECT_EQ(static_cast<std::uint64_t>(static_cast<double>(Set::all())), Set::all());
  for (int k = 0; k < EXTRA; ++k) {
    ASSERT_TRUE(Set::has_extra(Set::all(), k));
    ASSERT_FALSE(Set::has_extra(Set::first(NS), k));
    for (int i = 1; i <= NS; ++i) ASSERT_FALSE(Set::has(Set::extra(k), i));
  }
  for (int n = 1; n <= NS; ++n) {
    for (int i = 1; i <= n; ++i) ASSERT_TRUE(Set::has(Set::first(n), i)) << NS << " " << n << " " << i;
    if (NS + EXTRA <= 52) {
      ASSERT_EQ(std::popcount(Set::first(n)), n);
    }
    ASSERT_TRUE(Set::has(Set::one(n), n));
    ASSERT_EQ(static_cast<std::uint64_t>(static_cast<double>(Set::first(n))), Set::first(n));  // exact in a double
  }
}
TEST(MultiYieldState, SetsHoldTheirSurfacesExactlyInADouble) {
  check_sets<1>();
  check_sets<20>();
  check_sets<40>();
  check_sets<52>();
  check_sets<53>();
  check_sets<100>();
  check_sets<1000>();
  check_sets<20, 4>();
  check_sets<40, 4>();
  check_sets<48, 4>();
  check_sets<49, 4>();
  check_sets<100, 3>();
}

TEST(MultiYieldState, PressureDependMultiYieldKeepsItsBitsWhateverTheTrialHeld) {
  random_history<femorax::PressureDependMultiYield<20>, 20>("PDMY, 20 surfaces");
  random_history<femorax::PressureDependMultiYield<40>, 40>("PDMY, 40 surfaces");
}
TEST(MultiYieldState, PressureDependMultiYield02KeepsItsBitsWhateverTheTrialHeld) {
  random_history<femorax::PressureDependMultiYield02<20>, 20>("PDMY02, 20 surfaces");
  random_history<femorax::PressureDependMultiYield02<40>, 40>("PDMY02, 40 surfaces");
  random_history<femorax::PressureDependMultiYield02<100>, 100>("PDMY02, 100 surfaces");
}
TEST(MultiYieldState, PressureDependMultiYield03KeepsItsBitsWhateverTheTrialHeld) {
  random_history<femorax::PressureDependMultiYield03<20>, 20>("PDMY03, 20 surfaces");
  random_history<femorax::PressureDependMultiYield03<40>, 40>("PDMY03, 40 surfaces");
}
TEST(MultiYieldState, PressureIndependMultiYieldKeepsItsBitsWhateverTheTrialHeld) {
  random_history<femorax::PressureIndependMultiYield<20>, 20>("PIMY, 20 surfaces");
  random_history<femorax::PressureIndependMultiYield<40>, 40>("PIMY, 40 surfaces");
}

}  // namespace
