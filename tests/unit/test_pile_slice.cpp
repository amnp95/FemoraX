// The pile-soil interface, compile step, step 5, first part (compile/pile_slice.hpp; docs/design.md,
// "Embedded piles"): the fine slice. A 0.6 m section pushed sideways through a 5 x 5 m slab of clay
// (PressureIndependMultiYield, cohesion 30 kPa), plane strain, the slab's sides held.
//   - the first step is elastic: twice the stiffness, half the displacement per force;
//   - the force rises and the secant stiffness falls as the soil yields (to less than half).

#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdlib>
#include <sstream>
#include <string>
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

// Sections (one or two) pushed together through a 14 x 10 m slab of 1 m bricks refined around each; the
// force on the first one.
femorax::compile::PileSlicePush push_sections(const std::vector<std::array<double, 2>>& centres, const std::vector<double>& steps, double h_near = 0.1) {
  const int nx = 14, ny = 10;
  const double R = 0.3, su = 30.0, G = 30.0e3 / 2.6;
  std::vector<std::array<double, 3>> x;
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny; ++j)
      for (int k = 0; k <= 1; ++k) x.push_back({1.0 * i, 1.0 * j, 1.0 * k});
  std::vector<BrickNodes> bricks;
  const auto id = [&](int i, int j, int k) { return static_cast<std::int32_t>((i * (ny + 1) + j) * 2 + k); };
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      bricks.push_back({id(i, j, 0), id(i + 1, j, 0), id(i + 1, j + 1, 0), id(i, j + 1, 0), id(i, j, 1), id(i + 1, j, 1), id(i + 1, j + 1, 1), id(i, j + 1, 1)});
  std::vector<femorax::compile::Brick8> geo(bricks.size());
  for (std::size_t b = 0; b < geo.size(); ++b)
    for (std::size_t a = 0; a < 8; ++a) geo[b][a] = x[static_cast<std::size_t>(bricks[b][a])];
  const femorax::compile::BrickSearch search(geo);
  std::vector<std::int32_t> patch(bricks.size());
  for (std::size_t b = 0; b < patch.size(); ++b) patch[b] = static_cast<std::int32_t>(b);
  const auto sheets = femorax::compile::brick_sheets(bricks);
  femorax::compile::PatchCutOptions opt;
  opt.h_near = h_near;
  opt.h_along = 1.0;
  std::vector<std::vector<double>> cuts;
  std::vector<std::vector<Point3>> piles;
  for (const auto& c : centres) {
    piles.push_back({{c[0], c[1], 1.0}, {c[0], c[1], 0.0}});
    auto pts = femorax::compile::pile_surface_points(piles.back(), R, 12, 3);
    femorax::compile::locate_surface_points(search, pts);
    const auto own = femorax::compile::patch_cuts(x, bricks, patch, sheets, piles.back(), R, pts, opt);
    cuts = cuts.empty() ? own : femorax::compile::merge_patch_cuts(cuts, own, 0.45 * h_near);
  }
  const auto r = femorax::compile::refine_patch(x, bricks, patch, sheets, cuts);
  std::vector<std::int32_t> section, first;
  for (std::size_t i = 0; i < piles.size(); ++i)
    for (const auto& t : femorax::compile::pile_tied_nodes(r.x, piles[i], R, 0.25 * femorax::compile::pile_small_brick(R, h_near) + 1e-9)) {
      section.push_back(t.node);
      if (i == 0) first.push_back(t.node);
    }
  std::vector<char> held(r.x.size(), 0);
  for (std::size_t n = 0; n < r.x.size(); ++n) held[n] = r.x[n][0] < 1e-9 || r.x[n][0] > nx - 1e-9 || r.x[n][1] < 1e-9 || r.x[n][1] > ny - 1e-9;
  femorax::PressureIndependMultiYieldInput soil{};
  soil.refShearModul = G;
  soil.refBulkModul = G * 2.6 / (3.0 * 0.4);
  soil.cohesi = su;
  soil.peakShearStra = 0.1;
  soil.refPress = 100.0;
  soil.numberOfYieldSurf = 20;
  return femorax::compile::pile_slab_push(r.x, r.bricks, soil, section, held, 2, {1.0, 0.0, 0.0}, 1.0, steps, femorax::compile::PileSoilElement::StdBrick, &first);
}

// The displacement at a force, on a curve.
double at_force(const femorax::compile::PileSlicePush& c, double p) {
  for (std::size_t i = 1; i < c.p.size(); ++i)
    if (c.p[i] >= p) return c.y[i - 1] + (c.y[i] - c.y[i - 1]) * (p - c.p[i - 1]) / (c.p[i] - c.p[i - 1]);
  return std::nan("");
}

// A measurement: a neighbour softens a pile; by how much beyond the elastic interaction (which the
// model's own bricks carry), against the spacing and the force. The Python study's table, with
// FemoraX's soil law.
TEST(PileSlice, DISABLED_ANeighbourSoftensAPile) {
  const double su = 30.0, D = 0.6;
  std::vector<double> steps{1e-7};
  for (int i = 1; i <= 24; ++i) steps.push_back(0.04 * std::pow(i / 24.0, 2));
  const auto single = push_sections({{7.0, 5.0}}, steps);
  std::printf("[pile pair] single: %zu steps, to %.1f su D\n", single.y.size(), single.p.back() / (su * D));
  const double forces[] = {2.0, 4.0, 6.0, 8.0, 10.0};
  for (const double sD : {2.0, 3.0, 4.0, 6.0})
    for (int side = 0; side < 2; ++side) {
      const double s = sD * D;
      const auto pair = side ? push_sections({{7.0, 5.0 - 0.5 * s}, {7.0, 5.0 + 0.5 * s}}, steps) : push_sections({{7.0 - 0.5 * s, 5.0}, {7.0 + 0.5 * s, 5.0}}, steps);
      const double elastic = (pair.y[0] / pair.p[0]) / (single.y[0] / single.p[0]);
      std::printf("[pile pair] %.1f D %-12s elastic %.3f; beyond it at 2, 4, 6, 8, 10 su D:", sD, side ? "side by side" : "in line", elastic);
      for (const double f : forces) std::printf(" %.3f", at_force(pair, f * su * D) / at_force(single, f * su * D) / elastic);
      std::printf("\n");
      std::fflush(stdout);
    }
}

// The neighbour factor read from a table: linear in spacing and force, 1 beyond the last spacing, all of
// it in line with the force and none side by side.
TEST(PileSlice, TheNeighbourFactorIsReadFromItsTable) {
  femorax::compile::PileNeighbourTable t;
  t.spacing = {2.0, 4.0};
  t.force = {2.0, 6.0};
  t.factor = {1.1, 1.5, 1.0, 1.2};
  using femorax::compile::pile_neighbour_factor;
  EXPECT_DOUBLE_EQ(pile_neighbour_factor(t, 2.0, 2.0, 1.0), 1.1);
  EXPECT_DOUBLE_EQ(pile_neighbour_factor(t, 3.0, 4.0, 1.0), 0.25 * (1.1 + 1.5 + 1.0 + 1.2));
  EXPECT_DOUBLE_EQ(pile_neighbour_factor(t, 1.6, 9.0, 1.0), 1.5);  // nearest values outside the table
  EXPECT_DOUBLE_EQ(pile_neighbour_factor(t, 4.0, 6.0, 1.0), 1.0);  // from the last spacing on: no effect
  EXPECT_DOUBLE_EQ(pile_neighbour_factor(t, 2.0, 6.0, 0.0), 1.0);  // side by side
  EXPECT_DOUBLE_EQ(pile_neighbour_factor(t, 2.0, 6.0, 0.5), std::sqrt(1.5));
}

// A measurement (release build, about 3 minutes): the table for a clay, G / c = 385.
TEST(PileSlice, DISABLED_TheNeighbourTableOfAClay) {
  femorax::PressureIndependMultiYieldInput soil{};
  soil.refShearModul = 30.0e3 / 2.6;
  soil.refBulkModul = soil.refShearModul * 2.6 / (3.0 * 0.4);
  soil.cohesi = 30.0;
  soil.peakShearStra = 0.1;
  soil.refPress = 100.0;
  soil.numberOfYieldSurf = 20;
  const auto t = femorax::compile::pile_neighbour_table(soil, {2.0, 3.0, 4.0, 6.0}, {2.0, 4.0, 6.0, 8.0, 10.0});
  for (std::size_t i = 0; i < t.spacing.size(); ++i) {
    std::printf("[pile pair] table, %.1f D in line, at 2, 4, 6, 8, 10 c D:", t.spacing[i]);
    for (std::size_t j = 0; j < t.force.size(); ++j) std::printf(" %.3f", t.factor[i * t.force.size() + j]);
    std::printf("\n");
  }
}

// The slider's chain: fitted to a softening curve it gives that curve on first loading, and after
// reversals Masing's curves, from its committed state only.
TEST(PileSlice, TheSlidersChainFollowsItsCurveAndMasingsRules) {
  using Chain = femorax::SliderChain<femorax::kPileSliderParts>;
  const double cD = 18.0, trib = 0.5, F0 = 2.0e-5;
  femorax::compile::PileSoftening curve;
  for (int i = 0; i <= 80; ++i) {
    const double x = 0.25 * i;  // to 20 c D
    curve.p.push_back(std::max(x, 1e-6) * cD);
    curve.factor.push_back(1.0 + 0.05 * x * x);  // softens more and more
  }
  Chain::Params chain;
  femorax::compile::pile_slider_chain(curve, cD, trib, F0, 1.0, chain);
  const auto backbone = [&](double f) {  // the curve's stretch beyond the spring's, at its thresholds exactly
    const double x = f / (cD * trib);
    return 0.05 * x * x * F0 * f;
  };
  const double xk[] = {0.5, 1.0, 2.0, 4.0, 6.0, 10.0, 15.0};
  std::vector<double> zero(Chain::NSTATE, 0.0), a(Chain::NSTATE), b(Chain::NSTATE), c(Chain::NSTATE);
  double stretch, compliance;
  for (const double x : xk) {
    const double f = x * cD * trib;
    Chain::update(chain, {zero.data(), 1}, {a.data(), 1}, f, stretch, compliance);
    EXPECT_NEAR(stretch, backbone(f), 1e-12 * backbone(f)) << x;
    Chain::update(chain, {zero.data(), 1}, {b.data(), 1}, -f, stretch, compliance);
    EXPECT_NEAR(stretch, -backbone(f), 1e-12 * backbone(f)) << x;
  }
  for (const double z : zero) EXPECT_EQ(z, 0.0);  // the committed state is not touched
  // Loaded to 10 c D, committed there, then unloaded and reversed: the stretch at f is
  // h(fa) - 2 h((fa - f) / 2) (Masing), and h(fa) again when reloaded to fa.
  const double fa = 10.0 * cD * trib;
  Chain::update(chain, {zero.data(), 1}, {a.data(), 1}, fa, stretch, compliance);
  const double ha = stretch;
  for (const double x : {8.0, 6.0, 2.0, -2.0, -6.0, -10.0}) {
    const double f = x * cD * trib;
    Chain::update(chain, {a.data(), 1}, {b.data(), 1}, f, stretch, compliance);
    EXPECT_NEAR(stretch, ha - 2.0 * backbone(0.5 * (fa - f)), 1e-12 * ha) << x;
  }
  // The tangent compliance is the stretch's derivative (away from the thresholds, where it jumps).
  for (const double x : {7.3, 3.1, -4.7, -9.2}) {
    const double f = x * cD * trib, df = 1e-6 * fa;
    double s0, s1, s2, c0, cc;
    Chain::update(chain, {a.data(), 1}, {c.data(), 1}, f, s0, c0);
    Chain::update(chain, {a.data(), 1}, {c.data(), 1}, f - df, s1, cc);
    Chain::update(chain, {a.data(), 1}, {c.data(), 1}, f + df, s2, cc);
    EXPECT_NEAR(c0, (s2 - s1) / (2.0 * df), 1e-8 * F0 + 1e-6 * c0) << x;
  }
  Chain::update(chain, {a.data(), 1}, {b.data(), 1}, -fa, stretch, compliance);
  EXPECT_NEAR(stretch, -ha, 1e-12 * ha);  // the loop closes
  Chain::update(chain, {b.data(), 1}, {c.data(), 1}, fa, stretch, compliance);
  EXPECT_NEAR(stretch, ha, 1e-12 * ha);
  // A small cycle inside a large one changes nothing after it is closed.
  Chain::update(chain, {a.data(), 1}, {b.data(), 1}, 0.6 * fa, stretch, compliance);
  Chain::update(chain, {b.data(), 1}, {c.data(), 1}, fa, stretch, compliance);
  EXPECT_NEAR(stretch, ha, 1e-12 * ha);
  // A neighbour's factor adds to the first-loading stretch.
  Chain::Params softer;
  femorax::compile::pile_slider_chain(curve, cD, trib, F0, 1.2, softer);
  Chain::update(softer, {zero.data(), 1}, {b.data(), 1}, fa, stretch, compliance);
  EXPECT_NEAR(stretch, (1.2 * (1.0 + 0.05 * 100.0) - 1.0) * F0 * fa, 1e-12 * ha * 10);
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

namespace {
// The physics under the slices (asked by the user, 2026-11-27: is there physics in the spring?): a rigid
// disc of radius R pushed sideways in an elastic ring held at Ro, plane strain, has the closed-form
// stiffness per length (Baguelin, Frank & Said 1977; derived again from Navier's equations for the mode
// u_r = f(r) cos t, u_t = g(r) sin t, 2026-11-27)
//   k = 8 pi G (1 - nu) / [(3 - 4 nu) ln(Ro / R) - (Ro^2 - R^2) / ((3 - 4 nu) (Ro^2 + R^2))].
// FemoraX's slab solver (the one the sliders' curves come from), on a polar mesh of the ring refined
// twice, must converge to it.
double ring_stiffness(int nr, int nt, double R, double Ro, double G, double nu, femorax::compile::PileSoilElement element) {
  const double t = 0.1;  // the slab's thickness
  std::vector<std::array<double, 3>> x;
  std::vector<femorax::compile::BrickNodes> bricks;
  const auto id = [&](int i, int j, int k) { return static_cast<std::int32_t>((i * nt + (j % nt)) * 2 + k); };
  for (int i = 0; i <= nr; ++i) {
    const double r = R * std::pow(Ro / R, static_cast<double>(i) / nr);  // graded: rings closer near the disc
    for (int j = 0; j < nt; ++j) {
      const double th = 2.0 * M_PI * j / nt;
      for (int k = 0; k < 2; ++k) x.push_back({r * std::cos(th), r * std::sin(th), t * k});
    }
  }
  for (int i = 0; i < nr; ++i)
    for (int j = 0; j < nt; ++j)
      bricks.push_back({id(i, j, 0), id(i + 1, j, 0), id(i + 1, j + 1, 0), id(i, j + 1, 0), id(i, j, 1), id(i + 1, j, 1), id(i + 1, j + 1, 1), id(i, j + 1, 1)});
  std::vector<std::int32_t> section;
  std::vector<char> held(x.size(), 0);
  for (int j = 0; j < nt; ++j)
    for (int k = 0; k < 2; ++k) {
      section.push_back(id(0, j, k));
      held[static_cast<std::size_t>(id(nr, j, k))] = 1;
    }
  femorax::PressureIndependMultiYieldInput soil{};
  soil.refShearModul = G;
  soil.refBulkModul = 2.0 * G * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu));
  soil.cohesi = 1e9;  // elastic
  soil.peakShearStra = 0.1;
  soil.refPress = 100.0;
  soil.numberOfYieldSurf = 20;
  const auto push = femorax::compile::pile_slab_push(x, bricks, soil, section, held, 2, {1.0, 0.0, 0.0}, t, {1e-6}, element);
  return push.p.front() / push.y.front();
}
}  // namespace

TEST(PileSlice, ADiscInARingHasTheClosedFormStiffness) {
  const double R = 0.3, Ro = 3.0, G = 11.5e3;
  for (const double nu : {0.3, 0.45}) {
    const double exact = 8.0 * M_PI * G * (1.0 - nu) / ((3.0 - 4.0 * nu) * std::log(Ro / R) - (Ro * Ro - R * R) / ((3.0 - 4.0 * nu) * (Ro * Ro + R * R)));
    std::vector<double> k;
    for (const int m : {1, 2, 4}) k.push_back(ring_stiffness(8 * m, 16 * m, R, Ro, G, nu, femorax::compile::PileSoilElement::StdBrick));
    std::printf("[pile slice] a rigid disc in a ring, nu %.2f: closed form %.6g; FemoraX's slab %.6g / %.6g / %.6g (ratios %.4f / %.4f / %.4f)\n", nu, exact, k[0],
                k[1], k[2], k[0] / exact, k[1] / exact, k[2] / exact);
    EXPECT_NEAR(k[2] / exact, 1.0, 0.01);
    EXPECT_LT(std::abs(k[2] / exact - 1.0), std::abs(k[0] / exact - 1.0));  // converging
  }
}

// Sand (PressureDependMultiYield, OpenSees' medium dense sand, drained): the confined slice at two
// depths' vertical stresses, fine and coarse, and the softening curve between them. Deeper (more
// confined) sand is stiffer and stronger; the coarse bricks are too stiff and yield later.
namespace {
femorax::io::NDMaterial medium_dense_sand() {
  femorax::io::PressureDependMultiYieldData d;
  d.rho = 1.9;
  d.refShearModul = 7.5e4;
  d.refBulkModul = 2.0e5;
  d.frictionAng = 33.0;
  d.peakShearStra = 0.1;
  d.refPress = 80.0;
  d.pressDependCoe = 0.5;
  d.PTAng = 27.0;
  d.contrac = 0.07;
  d.dilat1 = 0.4;
  d.dilat2 = 2.0;
  d.liquefac1 = 10.0;
  d.liquefac2 = 0.015;
  d.liquefac3 = 1.0;
  d.noYieldSurf = 20;
  return {1, d, {}};
}
}  // namespace

// The time of the setup's sand slab (the fine slab of softening_of in pile_setup.cpp: 3 x 3 bricks of
// 1 m, one brick thick, the 0.6 m section at the centre) at the vertical stresses of the 3 m pile's nodes
// in OpenSees' medium dense sand (unit weight 18.6 kN/m3; the top node at a quarter of its segment);
// FEMORAX_SAND_SIGMAS: other stresses (kPa, comma separated). Prints each slab's time, its Newton
// iterations, its failed attempts and how far the curve reached.
TEST(PileSlice, DISABLED_TheSandSlabsOfTheSetupTimed) {
  const double R = 0.3, D = 0.6, b = 1.0;
  const auto sand = medium_dense_sand();
  std::vector<double> sigmas{1.16, 9.32, 18.6, 27.9, 37.3, 46.6, 55.9};
  if (const char* v = std::getenv("FEMORAX_SAND_SIGMAS")) {
    sigmas.clear();
    std::stringstream ss(v);
    for (std::string t; std::getline(ss, t, ',');) sigmas.push_back(std::atof(t.c_str()));
  }
  std::vector<std::array<double, 3>> x;
  for (int i = 0; i <= 3; ++i)
    for (int j = 0; j <= 3; ++j)
      for (int k = 0; k <= 1; ++k) x.push_back({b * i, b * j, b * k});
  std::vector<BrickNodes> bricks;
  const auto id = [](int i, int j, int k) { return static_cast<std::int32_t>((i * 4 + j) * 2 + k); };
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      bricks.push_back({id(i, j, 0), id(i + 1, j, 0), id(i + 1, j + 1, 0), id(i, j + 1, 0), id(i, j, 1), id(i + 1, j, 1), id(i + 1, j + 1, 1), id(i, j + 1, 1)});
  std::vector<femorax::compile::Brick8> geo(bricks.size());
  for (std::size_t e = 0; e < geo.size(); ++e)
    for (std::size_t a = 0; a < 8; ++a) geo[e][a] = x[static_cast<std::size_t>(bricks[e][a])];
  const std::vector<Point3> sp{{1.5 * b, 1.5 * b, b}, {1.5 * b, 1.5 * b, 0.0}};
  auto pts = femorax::compile::pile_surface_points(sp, R, 12, 3);
  femorax::compile::locate_surface_points(femorax::compile::BrickSearch(geo), pts);
  std::vector<std::int32_t> patch(bricks.size());
  for (std::size_t e = 0; e < patch.size(); ++e) patch[e] = static_cast<std::int32_t>(e);
  const auto sheets = femorax::compile::brick_sheets(bricks);
  femorax::compile::PatchCutOptions opt;
  opt.h_near = 0.5 * R;
  opt.h_along = b;
  const auto r = femorax::compile::refine_patch(x, bricks, patch, sheets, femorax::compile::patch_cuts(x, bricks, patch, sheets, sp, R, pts, opt));
  std::vector<std::int32_t> section;
  for (const auto& t : femorax::compile::pile_tied_nodes(r.x, sp, R, 0.25 * femorax::compile::pile_small_brick(R, opt.h_near) + 1e-9 * R)) section.push_back(t.node);
  std::vector<char> held(r.x.size());
  for (std::size_t q = 0; q < r.x.size(); ++q)
    held[q] = r.x[q][0] < 1e-9 || r.x[q][0] > 3.0 - 1e-9 || r.x[q][1] < 1e-9 || r.x[q][1] > 3.0 - 1e-9;
  std::vector<double> steps{1e-7 * D};
  for (int i = 1; i <= 24; ++i) steps.push_back(1e-6 * D + 0.067 * D * (i / 24.0) * (i / 24.0));
  std::printf("[sand slab] %zu small bricks\n", r.bricks.size());
  for (const double sigma_v : sigmas) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto fine = femorax::compile::pile_slab_push(r.x, r.bricks, sand, sigma_v, section, held, 2, {1.0, 0.0, 0.0}, b, steps);
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("[sand slab] sigma_v %6.2f kPa: %6.1f s, %5d Newton iterations, %3d failed attempts, %2zu of %zu steps (to %.4f m), last force %.2f kN/m%s\n",
                sigma_v, sec, fine.iterations, fine.failed_attempts, fine.y.size(), steps.size(), fine.y.empty() ? 0.0 : fine.y.back(),
                fine.p.empty() ? 0.0 : fine.p.back(), fine.complete ? "" : " (stopped: a step failed)");
    std::fflush(stdout);
  }
}

TEST(PileSlice, DISABLED_ASandSliceAtTwoDepths) {
  const double R = 0.3, D = 0.6;
  const auto sand = medium_dense_sand();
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
  std::vector<std::int32_t> patch(bricks.size());
  for (std::size_t b = 0; b < patch.size(); ++b) patch[b] = static_cast<std::int32_t>(b);
  const auto sheets = femorax::compile::brick_sheets(bricks);
  femorax::compile::PatchCutOptions opt;
  opt.h_near = 0.5 * R;
  opt.h_along = 1.0;
  const auto r = femorax::compile::refine_patch(x, bricks, patch, sheets, femorax::compile::patch_cuts(x, bricks, patch, sheets, pile, R, pts, opt));
  std::vector<std::int32_t> section;
  for (const auto& t : femorax::compile::pile_tied_nodes(r.x, pile, R, 0.25 * femorax::compile::pile_small_brick(R, opt.h_near) + 1e-9)) section.push_back(t.node);
  const auto side = [&](const std::array<double, 3>& p) { return p[0] < 1e-9 || p[0] > nx - 1e-9 || p[1] < 1e-9 || p[1] > ny - 1e-9; };
  std::vector<char> held_f(r.x.size()), held_c(x.size());
  for (std::size_t n = 0; n < r.x.size(); ++n) held_f[n] = side(r.x[n]);
  for (std::size_t n = 0; n < x.size(); ++n) held_c[n] = side(x[n]);
  std::vector<double> steps{1e-7 * D};
  for (int i = 1; i <= 24; ++i) steps.push_back(1e-6 * D + 0.067 * D * (i / 24.0) * (i / 24.0));
  const auto mean = femorax::compile::pile_section_mean(pts, bricks);
  double k_prev = 0.0, p_prev = 0.0;
  for (const double sigma_v : {19.0, 57.0}) {  // 1 m and 3 m below the ground (unit weight 19 kN/m3)
    const auto fine = femorax::compile::pile_slab_push(r.x, r.bricks, sand, sigma_v, section, held_f, 2, {1.0, 0.0, 0.0}, 1.0, steps);
    ASSERT_GE(fine.y.size(), 5u) << "sigma_v " << sigma_v;  // shallow sand reaches its limit within the steps: the curve stops there
    for (std::size_t i = 1; i < fine.y.size(); ++i) EXPECT_GT(fine.p[i], fine.p[i - 1]);  // the force rises
    const double k0 = fine.p[0] / fine.y[0];
    EXPECT_GT(k0, k_prev);           // deeper sand is stiffer
    EXPECT_GT(fine.p.back(), p_prev);  // and stronger
    k_prev = k0;
    p_prev = fine.p.back();
    const auto coarse = femorax::compile::pile_slab_load(x, bricks, sand, sigma_v, mean, held_c, 2, {1.0, 0.0, 0.0}, 1.0, fine.p);
    const auto soft = femorax::compile::pile_softening(fine, coarse);
    std::printf("[pile slice, sand] sigma_v %.0f kPa: %zu of %zu steps, elastic stiffness %.4e kN/m per m; coarse %zu steps\n", sigma_v, fine.y.size(), steps.size(),
                k0, coarse.y.size());
    for (std::size_t i = 0; i < soft.p.size(); i += 3)
      std::printf("[pile slice, sand]   y %.5f m: p %.2f kN/m (%.2f sigma_v D), secant / elastic %.3f, softening %.3f\n", fine.y[i], fine.p[i], fine.p[i] / (sigma_v * D),
                  fine.p[i] / fine.y[i] / k0, soft.factor[i]);
  }
}
