// The pile-soil interface, compile step, step 5, first part (compile/pile_slice.hpp; docs/design.md,
// "Embedded piles"): the fine slice. A 0.6 m section pushed sideways through a 5 x 5 m slab of clay
// (PressureIndependMultiYield, cohesion 30 kPa), plane strain, the slab's sides held.
//   - the first step is elastic: twice the stiffness, half the displacement per force;
//   - the force rises and the secant stiffness falls as the soil yields (to less than half).

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <vector>

#include "compile/pile_interface.hpp"
#include "compile/pile_patch.hpp"
#include "compile/pile_slice.hpp"

namespace {

using femorax::compile::BrickNodes;
using femorax::compile::Point3;

femorax::compile::PileSlicePush push(double G, double su, const std::vector<double>& steps, std::size_t* count = nullptr, double h_near = 0.15,
                                     femorax::compile::PileSoilElement element = femorax::compile::PileSoilElement::StdBrick, double growth = 0.5,
                                     double peak_strain = 0.1) {
  const int nx = 5, ny = 5;
  std::vector<std::array<double, 3>> x;
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny; ++j)
      for (int k = 0; k <= 1; ++k) x.push_back({1.0 * i, 1.0 * j, 1.0 * k});
  std::vector<BrickNodes> bricks;
  const auto id = [&](int i, int j, int k) { return static_cast<std::int32_t>((i * (ny + 1) + j) * 2 + k); };
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      bricks.push_back({id(i, j, 0), id(i + 1, j, 0), id(i + 1, j + 1, 0), id(i, j + 1, 0), id(i, j, 1), id(i + 1, j, 1), id(i + 1, j + 1, 1), id(i, j + 1, 1)});
  const double R = 0.3;
  const std::vector<Point3> pile{{2.5, 2.5, 1.0}, {2.5, 2.5, 0.0}};
  std::vector<femorax::compile::Brick8> geo(bricks.size());
  for (std::size_t b = 0; b < geo.size(); ++b)
    for (std::size_t a = 0; a < 8; ++a) geo[b][a] = x[static_cast<std::size_t>(bricks[b][a])];
  auto pts = femorax::compile::pile_surface_points(pile, R, 12, 3);
  femorax::compile::locate_surface_points(femorax::compile::BrickSearch(geo), pts);
  std::vector<std::int32_t> patch(bricks.size());
  for (std::size_t b = 0; b < patch.size(); ++b) patch[b] = static_cast<std::int32_t>(b);
  const auto sheets = femorax::compile::brick_sheets(bricks);
  femorax::compile::PatchCutOptions opt;
  opt.h_near = h_near;
  opt.h_along = 1.0;
  opt.growth = growth;
  const auto r = femorax::compile::refine_patch(x, bricks, patch, sheets, femorax::compile::patch_cuts(x, bricks, patch, sheets, pile, R, pts, opt));
  if (count) *count = r.bricks.size();
  std::vector<std::int32_t> section;
  for (const auto& t : femorax::compile::pile_tied_nodes(r.x, pile, R, 0.25 * femorax::compile::pile_small_brick(R, opt.h_near) + 1e-9)) section.push_back(t.node);
  std::vector<char> held(r.x.size(), 0);
  for (std::size_t n = 0; n < r.x.size(); ++n) held[n] = r.x[n][0] < 1e-9 || r.x[n][0] > nx - 1e-9 || r.x[n][1] < 1e-9 || r.x[n][1] > ny - 1e-9;
  femorax::PressureIndependMultiYieldInput soil{};
  soil.rho = 0.0;
  soil.refShearModul = G;
  soil.refBulkModul = G * 2.6 / (3.0 * 0.4);  // nu = 0.3
  soil.cohesi = su;
  soil.peakShearStra = peak_strain;
  soil.frictionAng = 0.0;
  soil.refPress = 100.0;
  soil.pressDependCoe = 0.0;
  soil.numberOfYieldSurf = 20;
  soil.gredu = nullptr;
  return femorax::compile::pile_slab_push(r.x, r.bricks, soil, section, held, 2, {1.0, 0.0, 0.0}, 1.0, steps, element);
}

TEST(PileSlice, ASectionPushedThroughYieldingClay) {
  const double su = 30.0, D = 0.6, G = 30.0e3 / 2.6;
  std::vector<double> steps;
  for (int i = 1; i <= 12; ++i) steps.push_back(1e-6 + 0.03 * std::pow(i / 12.0, 2));
  steps.insert(steps.begin(), 1e-7);
  std::size_t count = 0;
  const auto c = push(G, su, steps, &count);
  ASSERT_GE(c.y.size(), 10u);
  const auto stiff = push(2.0 * G, su, {1e-7});
  ASSERT_EQ(stiff.y.size(), 1u);
  EXPECT_NEAR(stiff.p[0], 2.0 * c.p[0], 1e-6 * c.p[0]);  // the first step is elastic
  const double k0 = c.p[0] / c.y[0];
  for (std::size_t i = 1; i < c.y.size(); ++i) {
    EXPECT_GT(c.p[i], c.p[i - 1]);                                    // the force rises
    EXPECT_LE(c.p[i] / c.y[i], (1.0 + 1e-9) * c.p[i - 1] / c.y[i - 1]);  // the secant stiffness falls
  }
  EXPECT_LT(c.p.back() / c.y.back(), 0.5 * k0);
  // Not asserted yet: the limit load. A rough disc in a rigid-plastic Tresca soil has 11.9 su D (Randolph &
  // Houlsby), J2 in plane strain 2 / sqrt(3) of it; this slice is at 14 su D at 30 mm and still rising
  // (the surfaces reach the strength at 10 % shear strain, and fully integrated bricks may lock): open.
  std::printf("[pile slice] %zu small bricks, %zu of %zu steps; elastic stiffness %.4e kN/m per m (%.2f G)\n", count, c.y.size(), steps.size(), k0, k0 / G);
  for (std::size_t i = 0; i < c.y.size(); i += 3) std::printf("[pile slice]   y %.5f m: p %.2f kN/m = %.2f su D, secant / elastic %.3f\n", c.y[i], c.p[i], c.p[i] / (su * D), c.p[i] / c.y[i] / k0);
  std::printf("[pile slice]   y %.5f m: p %.2f kN/m = %.2f su D, secant / elastic %.3f\n", c.y.back(), c.p.back(), c.p.back() / (su * D), c.p.back() / c.y.back() / k0);
}

// The softening curve: the fine slice against the slab's own 1 m bricks loaded through the section's
// mean, at the same forces.
TEST(PileSlice, TheMissingFlexibilitySoftensWithTheForce) {
  const double su = 30.0, D = 0.6, R = 0.3, G = 30.0e3 / 2.6;
  std::vector<double> steps{1e-7};
  for (int i = 1; i <= 10; ++i) steps.push_back(1e-6 + 0.012 * std::pow(i / 10.0, 2));
  const auto fine = push(G, su, steps);
  ASSERT_TRUE(fine.complete);
  // The coarse slab, the pile a little off the centre of its brick as in the fine one.
  const int nx = 5, ny = 5;
  std::vector<std::array<double, 3>> x;
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny; ++j)
      for (int k = 0; k <= 1; ++k) x.push_back({1.0 * i, 1.0 * j, 1.0 * k});
  std::vector<BrickNodes> bricks;
  const auto id = [&](int i, int j, int k) { return static_cast<std::int32_t>((i * (ny + 1) + j) * 2 + k); };
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      bricks.push_back({id(i, j, 0), id(i + 1, j, 0), id(i + 1, j + 1, 0), id(i, j + 1, 0), id(i, j, 1), id(i + 1, j, 1), id(i + 1, j + 1, 1), id(i, j + 1, 1)});
  const std::vector<Point3> pile{{2.5, 2.5, 1.0}, {2.5, 2.5, 0.0}};
  std::vector<femorax::compile::Brick8> geo(bricks.size());
  for (std::size_t b = 0; b < geo.size(); ++b)
    for (std::size_t a = 0; a < 8; ++a) geo[b][a] = x[static_cast<std::size_t>(bricks[b][a])];
  auto pts = femorax::compile::pile_surface_points(pile, R, 12, 3);
  femorax::compile::locate_surface_points(femorax::compile::BrickSearch(geo), pts);
  const auto mean = femorax::compile::pile_section_mean(pts, bricks);
  double sum = 0.0;
  for (const auto& m : mean) sum += m.weight;
  EXPECT_NEAR(sum, 1.0, 1e-12);
  std::vector<char> held(x.size(), 0);
  for (std::size_t n = 0; n < x.size(); ++n) held[n] = x[n][0] < 1e-9 || x[n][0] > nx - 1e-9 || x[n][1] < 1e-9 || x[n][1] > ny - 1e-9;
  femorax::PressureIndependMultiYieldInput soil{};
  soil.refShearModul = G;
  soil.refBulkModul = G * 2.6 / (3.0 * 0.4);
  soil.cohesi = su;
  soil.peakShearStra = 0.1;
  soil.refPress = 100.0;
  soil.numberOfYieldSurf = 20;
  const auto coarse = femorax::compile::pile_slab_load(x, bricks, soil, mean, held, 2, {1.0, 0.0, 0.0}, 1.0, fine.p);
  ASSERT_TRUE(coarse.complete);
  const auto soft = femorax::compile::pile_softening(fine, coarse);
  ASSERT_EQ(soft.p.size(), fine.p.size());
  EXPECT_NEAR(soft.factor[0], 1.0, 1e-12);
  EXPECT_LT(coarse.y[0] / coarse.p[0], 0.7 * fine.y[0] / fine.p[0]);  // the coarse bricks are too stiff
  for (std::size_t i = 1; i < soft.p.size(); ++i) EXPECT_GT(soft.factor[i], soft.factor[i - 1]);  // and yield later than the soil at the pile
  EXPECT_GT(soft.factor.back(), 2.0);
  std::printf("[pile slice] elastic flexibility: fine %.4e, coarse %.4e (%.0f %%)\n", fine.y[0] / fine.p[0], coarse.y[0] / coarse.p[0], 100.0 * coarse.y[0] / coarse.p[0] / (fine.y[0] / fine.p[0]));
  for (std::size_t i = 0; i < soft.p.size(); i += 2)
    std::printf("[pile slice]   p %.2f su D: fine y %.5f, coarse y %.5f, softening %.3f\n", soft.p[i] / (su * D), fine.y[i], coarse.y[i], soft.factor[i]);
}

// The soil law itself in the slice's conditions: one brick in simple shear, plane strain. With no
// friction angle the octahedral strength is 2 sqrt(2) / 3 of the cohesion, so the largest shear stress
// is 2 / sqrt(3) of it (1.155 c): the strength the slice's limit load is to be compared with.
TEST(PileSlice, OneBrickInSimpleShearReachesTheSoilsStrength) {
  const double su = 30.0, G = 30.0e3 / 2.6;
  const std::vector<std::array<double, 3>> x{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
  const std::vector<BrickNodes> bricks{{0, 1, 2, 3, 4, 5, 6, 7}};
  femorax::PressureIndependMultiYieldInput soil{};
  soil.refShearModul = G;
  soil.refBulkModul = G * 2.6 / (3.0 * 0.4);
  soil.cohesi = su;
  soil.peakShearStra = 0.1;
  soil.refPress = 100.0;
  soil.numberOfYieldSurf = 20;
  std::vector<double> steps;
  for (int i = 1; i <= 60; ++i) steps.push_back(0.005 * i);  // shear strains to 0.3
  // The face y = 1 slides along x over the held face y = 0; nothing moves along z.
  for (const auto element : {femorax::compile::PileSoilElement::StdBrick, femorax::compile::PileSoilElement::SSPbrick}) {
    const auto c = femorax::compile::pile_slab_push(x, bricks, soil, {2, 3, 6, 7}, {1, 1, 0, 0, 1, 1, 0, 0}, 2, {1.0, 0.0, 0.0}, 1.0, steps, element);
    ASSERT_EQ(c.y.size(), steps.size());
    const auto first = femorax::compile::pile_slab_push(x, bricks, soil, {2, 3, 6, 7}, {1, 1, 0, 0, 1, 1, 0, 0}, 2, {1.0, 0.0, 0.0}, 1.0, {1e-7}, element);
    EXPECT_NEAR(first.p[0] / first.y[0], G, 1e-3 * G);  // a very small shear: the shear modulus
    EXPECT_NEAR(c.p.back(), 2.0 / std::sqrt(3.0) * su, 0.005 * su);
    EXPECT_NEAR(c.p[49], c.p.back(), 0.005 * su);  // flat at the end (25 % against 30 %)
    std::printf("[pile slice] one brick in simple shear: tau / c = %.4f at 2 %%, %.4f at 5 %%, %.4f at 10 %%, %.4f at 30 %% (2 / sqrt(3) = 1.1547)\n", c.p[3] / su, c.p[9] / su, c.p[19] / su,
                c.p.back() / su);
  }
}

// A measurement: the two elements, two sizes, pushed to 60 mm (10 % of the diameter).
TEST(PileSlice, DISABLED_TheLimitLoadByElement) {
  const double su = 30.0, D = 0.6, G = 30.0e3 / 2.6;
  std::vector<double> steps;
  for (int i = 1; i <= 60; ++i) steps.push_back(0.06 * std::pow(i / 60.0, 2));
  for (const auto element : {femorax::compile::PileSoilElement::StdBrick, femorax::compile::PileSoilElement::SSPbrick})
    for (const double h : {0.15, 0.1, 0.075}) {
      std::size_t count = 0;
      const auto c = push(G, su, steps, &count, h, element);
      std::printf("[pile slice] %s, bricks of %.3f (%zu), %zu of 60 steps:", element == femorax::compile::PileSoilElement::SSPbrick ? "SSPbrick" : "stdBrick", h, count, c.y.size());
      for (std::size_t i = 9; i < c.y.size(); i += 10) std::printf("  %.1f mm: %.2f", 1e3 * c.y[i], c.p[i] / (su * D));
      std::printf("  (su D)\n");
      std::fflush(stdout);
    }
}

// A measurement: a soil that reaches its strength at 1 % shear strain (a nearly elastic-perfectly
// plastic law), so the slice's limit load shows early; by element, brick size and growth away from
// the section.
TEST(PileSlice, DISABLED_TheLimitLoadWithAStiffBackbone) {
  const double su = 30.0, D = 0.6, G = 30.0e3 / 2.6;
  std::vector<double> steps;
  for (int i = 1; i <= 30; ++i) steps.push_back(0.03 * std::pow(i / 30.0, 2));
  struct Run {
    femorax::compile::PileSoilElement element;
    double h, growth;
  };
  using femorax::compile::PileSoilElement;
  for (const Run& r : {Run{PileSoilElement::StdBrick, 0.1, 0.5}, Run{PileSoilElement::StdBrick, 0.05, 0.5}, Run{PileSoilElement::StdBrick, 0.1, 0.15}, Run{PileSoilElement::StdBrick, 0.05, 0.15},
                       Run{PileSoilElement::SSPbrick, 0.1, 0.5}, Run{PileSoilElement::SSPbrick, 0.05, 0.15}}) {
    std::size_t count = 0;
    const auto c = push(G, su, steps, &count, r.h, r.element, r.growth, 0.01);
    std::printf("[pile slice] %s, bricks of %.3f, growth %.2f (%zu), %zu of 30 steps:", r.element == PileSoilElement::SSPbrick ? "SSPbrick" : "stdBrick", r.h, r.growth, count, c.y.size());
    for (std::size_t i = 4; i < c.y.size(); i += 5) std::printf("  %.1f mm: %.2f", 1e3 * c.y[i], c.p[i] / (su * D));
    std::printf("  (su D)\n");
    std::fflush(stdout);
  }
}

// A measurement: one more halving of the small bricks (R / 12), to see where the limit load converges.
TEST(PileSlice, DISABLED_TheLimitLoadWithVerySmallBricks) {
  const double su = 30.0, D = 0.6, G = 30.0e3 / 2.6;
  std::vector<double> steps;
  for (int i = 1; i <= 30; ++i) steps.push_back(0.03 * std::pow(i / 30.0, 2));
  std::size_t count = 0;
  const auto c = push(G, su, steps, &count, 0.025, femorax::compile::PileSoilElement::StdBrick, 0.15, 0.01);
  std::printf("[pile slice] stdBrick, bricks of 0.025, growth 0.15 (%zu), %zu of 30 steps:", count, c.y.size());
  for (std::size_t i = 4; i < c.y.size(); i += 5) std::printf("  %.1f mm: %.2f", 1e3 * c.y[i], c.p[i] / (su * D));
  std::printf("  (su D)\n");
}

}  // namespace
