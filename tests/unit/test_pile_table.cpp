// The pile-soil interface, compile step, step 4, first part (compile/pile_table.hpp; docs/design.md,
// "Embedded piles"): the soil's flexibility on a pile through small bricks and through the patch's own
// bricks. A 0.6 m pile, 3 m long with a free tip, at the centre of a 3 x 3 x 5 patch of 1 m bricks.
//   - both flexibilities are symmetric, the fine one positive definite and the coarse one not negative,
//     and both halve when the soil is twice as stiff;
//   - the pile stands at the centre of a square patch: sideways in x as sideways in y;
//   - the coarse bricks are too stiff: at every pile node the fine flexibility is larger, sideways and
//     along the pile, and the difference (the spring table's inverse) is positive definite.

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <array>
#include <cmath>
#include <vector>

#include "compile/pile_interface.hpp"
#include "compile/pile_patch.hpp"
#include "compile/pile_table.hpp"

namespace {

using femorax::compile::BrickNodes;
using femorax::compile::Point3;

struct Case {
  Eigen::MatrixXd fine, coarse;
  std::size_t small_bricks = 0;
};

Case flexibilities(double Esoil, bool distort) {
  const int nx = 3, ny = 3, nz = 5;
  std::vector<std::array<double, 3>> x;
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny; ++j)
      for (int k = 0; k <= nz; ++k) {
        std::array<double, 3> p{1.0 * i, 1.0 * j, 1.0 * k};
        if (distort && i > 0 && i < nx && j > 0 && j < ny && k > 0 && k < nz) p = {p[0] + 0.12 * std::sin(2.0 * k), p[1] - 0.1 * std::cos(1.7 * k + i), p[2] + 0.08 * std::sin(1.3 * i + 2.1 * j)};
        x.push_back(p);
      }
  std::vector<BrickNodes> bricks;
  const auto id = [&](int i, int j, int k) { return static_cast<std::int32_t>((i * (ny + 1) + j) * (nz + 1) + k); };
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k)
        bricks.push_back({id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k), id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)});
  const double R = 0.3;
  std::vector<Point3> pile;
  for (int i = 0; i <= 6; ++i) pile.push_back({1.5, 1.5, 5.0 - 0.5 * i});
  std::vector<femorax::compile::Brick8> geo(bricks.size());
  for (std::size_t b = 0; b < geo.size(); ++b)
    for (std::size_t a = 0; a < 8; ++a) geo[b][a] = x[static_cast<std::size_t>(bricks[b][a])];
  auto pts = femorax::compile::pile_surface_points(pile, R, 12, 3);
  femorax::compile::locate_surface_points(femorax::compile::BrickSearch(geo), pts);
  std::vector<std::int32_t> patch(bricks.size());
  for (std::size_t b = 0; b < patch.size(); ++b) patch[b] = static_cast<std::int32_t>(b);
  const auto sheets = femorax::compile::brick_sheets(bricks);
  femorax::compile::PatchCutOptions opt;
  opt.h_near = 0.2;
  opt.h_along = 0.5;
  const auto cuts = femorax::compile::patch_cuts(x, bricks, patch, sheets, pile, R, pts, opt);
  auto r = femorax::compile::refine_patch(x, bricks, patch, sheets, cuts);
  // The patch is the whole mesh here: hold its sides and its bottom, as a patch cut from a larger mesh.
  for (std::size_t n = 0; n < r.x.size(); ++n)
    r.on_cut[n] = r.x[n][0] < 1e-9 || r.x[n][0] > nx - 1e-9 || r.x[n][1] < 1e-9 || r.x[n][1] > ny - 1e-9 || r.x[n][2] < 1e-9;
  const auto tied = femorax::compile::pile_tied_nodes(r.x, pile, R, 0.5 * opt.h_near);
  const std::vector<double> E(bricks.size(), Esoil), nu(bricks.size(), 0.3);
  Case c;
  c.small_bricks = r.bricks.size();
  const auto n = static_cast<Eigen::Index>(6 * pile.size());
  const auto ff = femorax::compile::pile_fine_flexibility(r, E, nu, pile, tied);
  const auto shadows = femorax::compile::pile_shadows(pile, R, pts, bricks);
  const auto fc = femorax::compile::pile_coarse_flexibility(x, bricks, patch, E, nu, femorax::compile::held_mesh_nodes(r), shadows, pile.size());
  c.fine = Eigen::Map<const Eigen::MatrixXd>(ff.data(), n, n);
  c.coarse = Eigen::Map<const Eigen::MatrixXd>(fc.data(), n, n);
  return c;
}

TEST(PileTable, TheTwoFlexibilitiesOfAPileInItsPatch) {
  for (int distort = 0; distort < 2; ++distort) {
    const Case c = flexibilities(30.0e3, distort);
    const auto n = c.fine.rows();
    ASSERT_EQ(n, 42);
    EXPECT_LT((c.fine - c.fine.transpose()).norm(), 1e-14 * c.fine.norm());
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ef(c.fine), ec(c.coarse), ed(c.fine - c.coarse);
    EXPECT_GT(ef.eigenvalues().minCoeff(), 0.0);
    EXPECT_GT(ec.eigenvalues().minCoeff(), -1e-12 * ec.eigenvalues().maxCoeff());  // not negative; the few coarse nodes cannot give 42 independent motions
    // Twice the stiffness, half the flexibility.
    const Case c2 = flexibilities(60.0e3, distort);
    EXPECT_LT((2.0 * c2.fine - c.fine).norm(), 1e-9 * c.fine.norm());
    EXPECT_LT((2.0 * c2.coarse - c.coarse).norm(), 1e-9 * c.coarse.norm());
    // The coarse bricks are too stiff at every pile node, sideways and along the pile.
    for (Eigen::Index a = 0; a < 7; ++a)
      for (Eigen::Index k = 0; k < 3; ++k) EXPECT_GT(c.fine(6 * a + k, 6 * a + k), c.coarse(6 * a + k, 6 * a + k)) << "node " << a << " direction " << k;
    EXPECT_GT(ed.eigenvalues().minCoeff(), 0.0);
    if (!distort) {
      // The square patch with the pile at its centre: x as y.
      for (Eigen::Index a = 0; a < 7; ++a) {
        EXPECT_NEAR(c.fine(6 * a, 6 * a), c.fine(6 * a + 1, 6 * a + 1), 1e-6 * c.fine(6 * a, 6 * a));
        EXPECT_NEAR(c.coarse(6 * a, 6 * a), c.coarse(6 * a + 1, 6 * a + 1), 1e-9 * c.coarse(6 * a, 6 * a));
      }
    }
    std::printf("[pile table] %s bricks: %zu small bricks; head sideways flexibility fine %.4e, coarse %.4e (ratio %.3f); axial %.4e / %.4e; smallest eigenvalue of the difference %.3e (largest %.3e)\n",
                distort ? "distorted" : "straight", c.small_bricks, c.fine(0, 0), c.coarse(0, 0), c.fine(0, 0) / c.coarse(0, 0), c.fine(2, 2), c.coarse(2, 2),
                ed.eigenvalues().minCoeff(), ed.eigenvalues().maxCoeff());
  }
}

}  // namespace
