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

Case flexibilities(double Esoil, bool distort, double h_near = 0.2, double h_along = 0.5,
                   femorax::compile::PileTieRule rule = femorax::compile::PileTieRule::Mean) {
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
  opt.h_near = h_near;
  opt.h_along = h_along;
  const auto cuts = femorax::compile::patch_cuts(x, bricks, patch, sheets, pile, R, pts, opt);
  auto r = femorax::compile::refine_patch(x, bricks, patch, sheets, cuts);
  // The patch is the whole mesh here: hold its sides and its bottom, as a patch cut from a larger mesh.
  for (std::size_t n = 0; n < r.x.size(); ++n)
    r.on_cut[n] = r.x[n][0] < 1e-9 || r.x[n][0] > nx - 1e-9 || r.x[n][1] < 1e-9 || r.x[n][1] > ny - 1e-9 || r.x[n][2] < 1e-9;
  const std::vector<double> E(bricks.size(), Esoil), nu(bricks.size(), 0.3);
  Case c;
  c.small_bricks = r.bricks.size();
  const auto n = static_cast<Eigen::Index>(6 * pile.size());
  const auto ff = femorax::compile::pile_fine_flexibility(r, E, nu, pile, R, femorax::compile::pile_small_brick(R, opt.h_near), rule);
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
      // The default rule for the nodes inside the pile is the mean of a thin and a fat staircase circle:
      // the thin one (nodes within R) leaves the soil softer at the head than the fat one (a quarter
      // brick more).
      const Case thin = flexibilities(30.0e3, false, 0.2, 0.5, femorax::compile::PileTieRule::Within);
      const Case fat = flexibilities(30.0e3, false, 0.2, 0.5, femorax::compile::PileTieRule::QuarterBrick);
      EXPECT_LT((0.5 * (thin.fine + fat.fine) - c.fine).norm(), 1e-14 * c.fine.norm());
      for (Eigen::Index k = 0; k < 3; ++k) EXPECT_GT(thin.fine(k, k), 1.05 * fat.fine(k, k)) << "direction " << k;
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

// A vertical pile's stiffness as Euler-Bernoulli beam elements (the kinematics of the fine patch's tie),
// in global DOFs.
Eigen::MatrixXd beam_stiffness(const std::vector<Point3>& pile, double EA, double EI, double GJ) {
  double e[3][3];
  femorax::compile::pile_frame(pile.front(), pile.back(), e);
  Eigen::MatrixXd Rm = Eigen::MatrixXd::Zero(12, 12);
  for (int blk = 0; blk < 4; ++blk)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) Rm(3 * blk + i, 3 * blk + j) = e[i][j];
  const auto n = static_cast<Eigen::Index>(6 * pile.size());
  Eigen::MatrixXd K = Eigen::MatrixXd::Zero(n, n);
  for (std::size_t sg = 0; sg + 1 < pile.size(); ++sg) {
    const double h = std::sqrt(std::pow(pile[sg + 1][0] - pile[sg][0], 2) + std::pow(pile[sg + 1][1] - pile[sg][1], 2) + std::pow(pile[sg + 1][2] - pile[sg][2], 2));
    Eigen::MatrixXd k = Eigen::MatrixXd::Zero(12, 12);
    k(0, 0) = k(6, 6) = EA / h;
    k(0, 6) = k(6, 0) = -EA / h;
    k(3, 3) = k(9, 9) = GJ / h;
    k(3, 9) = k(9, 3) = -GJ / h;
    const double b[4][4] = {{12, 6 * h, -12, 6 * h}, {6 * h, 4 * h * h, -6 * h, 2 * h * h}, {-12, -6 * h, 12, -6 * h}, {6 * h, 2 * h * h, -6 * h, 4 * h * h}};
    const int iv[4] = {1, 5, 7, 11}, iw[4] = {2, 4, 8, 10};
    const double sw[4] = {1.0, -1.0, 1.0, -1.0};
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j) {
        k(iv[i], iv[j]) += EI / (h * h * h) * b[i][j];
        k(iw[i], iw[j]) += EI / (h * h * h) * sw[i] * sw[j] * b[i][j];
      }
    const auto o = static_cast<Eigen::Index>(6 * sg);
    K.block(o, o, 12, 12) += Rm.transpose() * k * Rm;
  }
  return K;
}

// "Exact when the patch is the model": the pile on the fine soil against the pile on the coarse bricks
// through the spring table. With the whole table the two are the same model on the pile; with the
// factor cut to a band the difference is what the band drops.
TEST(PileTable, TheTableMakesTheCoarsePatchAnswerAsTheFineOne) {
  for (int distort = 0; distort < 2; ++distort) {
    const Case c = flexibilities(30.0e3, distort);
    const Eigen::Index n = 42;
    std::vector<Point3> pile;
    for (int i = 0; i <= 6; ++i) pile.push_back({1.5, 1.5, 5.0 - 0.5 * i});
    const double R = 0.3, Ep = 30.0e6, A = M_PI * R * R, I = M_PI * R * R * R * R / 4.0;
    const Eigen::MatrixXd Kb = beam_stiffness(pile, Ep * A, Ep * I, Ep / 2.6 * 2.0 * I);
    Eigen::VectorXd f = Eigen::VectorXd::Zero(n);
    f(0) = 100.0;   // sideways on the head
    f(2) = -300.0;  // and down
    f(4) = 50.0;    // and a moment
    const auto rows = [&](const Eigen::MatrixXd& m) {
      std::vector<double> v(static_cast<std::size_t>(n * n));
      for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j) v[static_cast<std::size_t>(i * n + j)] = m(i, j);
      return v;
    };
    const Eigen::VectorXd q_true = (Kb + c.fine.inverse()).ldlt().solve(f);
    const auto on_table = [&](const Eigen::MatrixXd& flexibility_of_spring) -> Eigen::VectorXd {
      return (Kb + (c.coarse + flexibility_of_spring).inverse()).ldlt().solve(f);
    };
    const Eigen::VectorXd q_glue = on_table(1e-9 * c.fine.diagonal().maxCoeff() * Eigen::MatrixXd::Identity(n, n));
    double head[4] = {}, down[4] = {};
    int col = 0;
    for (const int band : {-1, 2, 1}) {
      const auto t = femorax::compile::pile_spring_table(rows(c.fine), rows(c.coarse), pile.size(), band);
      ASSERT_EQ(t.n, 42u);
      using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
      const Eigen::MatrixXd K = Eigen::Map<const RowMatrix>(t.K.data(), n, n), L = Eigen::Map<const RowMatrix>(t.L.data(), n, n);
      EXPECT_LT((L * L.transpose() - K).norm(), 1e-12 * K.norm());
      EXPECT_EQ(Eigen::LLT<Eigen::MatrixXd>(K).info(), Eigen::Success);  // positive definite, whatever the band
      if (band >= 0)
        for (Eigen::Index i = 0; i < n; ++i)
          for (Eigen::Index j = 0; j < n; ++j)
            if (std::abs(i / 6 - j / 6) > band) {
              EXPECT_EQ(K(i, j), 0.0);
            }
      const Eigen::VectorXd q = on_table(K.inverse());
      head[col] = q(0) / q_true(0);
      down[col] = q(2) / q_true(2);
      if (band < 0) {
        EXPECT_LT((q - q_true).norm(), 1e-7 * q_true.norm());
      } else {
        EXPECT_NEAR(head[col], 1.0, band == 2 ? 0.03 : 0.08);
        EXPECT_NEAR(down[col], 1.0, band == 2 ? 0.03 : 0.08);
      }
      ++col;
    }
    EXPECT_LT(q_glue(0) / q_true(0), 0.8);  // the rigid tie: the coarse bricks alone are much too stiff
    std::printf("[pile table] %s bricks, head sideways / settlement over the fine model's: rigid tie %.3f / %.3f; whole table %.6f / %.6f; band of 2 nodes %.4f / %.4f; 1 node %.4f / %.4f\n",
                distort ? "distorted" : "straight", q_glue(0) / q_true(0), q_glue(2) / q_true(2), head[0], down[0], head[1], down[1], head[2], down[2]);
  }
}

// How fine, and whether cubes are needed: the fine flexibility's head terms for several small-brick
// sizes (a measurement; run with --gtest_also_run_disabled_tests).
TEST(PileTable, DISABLED_SmallBrickSizes) {
  using femorax::compile::PileTieRule;
  const std::pair<PileTieRule, const char*> rules[] = {{PileTieRule::Within, "within R"}, {PileTieRule::QuarterBrick, "quarter brick"}, {PileTieRule::HalfBrick, "half brick"}, {PileTieRule::Mean, "mean"}};
  for (const auto& [rule, name] : rules)
    for (const double h : {0.15, 0.1, 0.075, 0.06, 0.05}) {
      const Case c = flexibilities(30.0e3, false, h, 0.5, rule);
      std::printf("[pile sizes] %-13s h_near %.3f: %6zu small bricks; head sideways %.5e, rocking %.5e, axial %.5e, mid-pile sideways %.5e\n", name, h, c.small_bricks, c.fine(0, 0),
                  c.fine(4, 4), c.fine(2, 2), c.fine(18, 18));
      std::fflush(stdout);
    }
}

}  // namespace
