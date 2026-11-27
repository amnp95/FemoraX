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
#include <Eigen/Sparse>

#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

#include "compile/pile_interface.hpp"
#include "compile/pile_patch.hpp"
#include "compile/pile_table.hpp"
#include "physics/elements/std_brick.hpp"
#include "physics/interfaces/pile_spring.hpp"
#include "physics/materials/elastic_isotropic.hpp"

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
      if (band == femorax::kPileBand) {
        // The table as the run-time physics' parameters: the same forces.
        using Spring = femorax::PileSpring<8>;
        const Spring::Params prm = femorax::compile::pile_spring_params<Spring>(t, pile);
        Eigen::VectorXd gap(n);
        for (Eigen::Index i = 0; i < n; ++i) gap(i) = 1e-3 * std::sin(0.3 + 0.9 * static_cast<double>(i));
        std::vector<double> committed(Spring::NSTATE, 0.0), trial(Spring::NSTATE), lambda(static_cast<std::size_t>(n));
        Spring::compute(prm, {committed.data(), 1}, {trial.data(), 1}, gap.data(), lambda.data());
        const Eigen::VectorXd ref = K * gap;
        for (Eigen::Index i = 0; i < n; ++i) EXPECT_NEAR(lambda[static_cast<std::size_t>(i)], ref(i), 1e-11 * ref.norm());
      } else if (band < 0) {
        EXPECT_THROW(femorax::compile::pile_spring_params<femorax::PileSpring<8>>(t, pile), std::invalid_argument);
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
// When the coarse bricks are as soft as the fine soil in a few motions (distorted bricks, docs/design.md
// "The connections along the pile"), the table floors those motions instead of refusing the pile: the
// motions where the missing flexibility is positive keep their springs, the floored ones get a spring of
// 1 / (kPileFlexibilityFloor x the fine soil's smallest flexibility), and the table stays positive definite.
TEST(PileTable, AMissingFlexibilityThatIsNotPositiveIsFloored) {
  const std::size_t nn = 2, n = 12;
  Eigen::MatrixXd Q = Eigen::MatrixXd::Random(12, 12);
  Q = Eigen::HouseholderQR<Eigen::MatrixXd>(Q).householderQ();
  Eigen::VectorXd fine_ev(12), missing_ev(12);
  for (int i = 0; i < 12; ++i) {
    fine_ev(i) = 1e-4 * (1.0 + i);
    missing_ev(i) = 0.5e-4 * (1.0 + i);
  }
  missing_ev(0) = -1e-7;  // the coarse soil softer than the fine in one motion
  const Eigen::MatrixXd Ff = Q * fine_ev.asDiagonal() * Q.transpose(), dF = Q * missing_ev.asDiagonal() * Q.transpose(), Fc = Ff - dF;
  std::vector<double> fine(n * n), coarse(n * n);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      fine[i * n + j] = Ff(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
      coarse[i * n + j] = Fc(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
    }
  const auto t = femorax::compile::pile_spring_table(fine, coarse, nn, -1);
  EXPECT_EQ(t.floored, 1);
  const Eigen::MatrixXd K = Eigen::Map<const Eigen::Matrix<double, 12, 12, Eigen::RowMajor>>(t.K.data());
  const Eigen::MatrixXd Kq = Q.transpose() * K * Q;  // diagonal in the same motions
  EXPECT_NEAR(Kq(0, 0), 1.0 / (femorax::compile::kPileFlexibilityFloor * 1e-4), 1e-6 * Kq(0, 0));
  for (int i = 1; i < 12; ++i) EXPECT_NEAR(Kq(i, i), 1.0 / missing_ev(i), 1e-8 * Kq(i, i));
  EXPECT_GT(Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(K).eigenvalues()(0), 0.0);
  // A positive missing flexibility: nothing floored, the table its inverse.
  missing_ev(0) = 0.5e-4;
  const Eigen::MatrixXd dF2 = Q * missing_ev.asDiagonal() * Q.transpose(), Fc2 = Ff - dF2;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) coarse[i * n + j] = Fc2(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
  EXPECT_EQ(femorax::compile::pile_spring_table(fine, coarse, nn, -1).floored, 0);
}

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

// A pile that stands 1 m out of the ground: its two nodes above the ground have no spring, and the table
// of its embedded part is the table of the same pile cut off at the ground surface.
TEST(PileTable, AFreeLengthAboveTheGroundHasNoSpring) {
  const int nx = 3, ny = 3, nz = 5;
  std::vector<std::array<double, 3>> x;
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny; ++j)
      for (int k = 0; k <= nz; ++k) x.push_back({1.0 * i, 1.0 * j, 1.0 * k});
  std::vector<BrickNodes> bricks;
  const auto id = [&](int i, int j, int k) { return static_cast<std::int32_t>((i * (ny + 1) + j) * (nz + 1) + k); };
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k)
        bricks.push_back({id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k), id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)});
  std::vector<femorax::compile::Brick8> geo(bricks.size());
  for (std::size_t b = 0; b < geo.size(); ++b)
    for (std::size_t a = 0; a < 8; ++a) geo[b][a] = x[static_cast<std::size_t>(bricks[b][a])];
  const femorax::compile::BrickSearch search(geo);
  std::vector<std::int32_t> patch(bricks.size());
  for (std::size_t b = 0; b < patch.size(); ++b) patch[b] = static_cast<std::int32_t>(b);
  const auto sheets = femorax::compile::brick_sheets(bricks);
  const double R = 0.3;
  const std::vector<double> E(bricks.size(), 30.0e3), nu(bricks.size(), 0.3);
  const auto table = [&](double top, int segments) {
    std::vector<Point3> pile;
    for (int i = 0; i <= segments; ++i) pile.push_back({1.45, 1.55, top - 0.5 * i});
    auto pts = femorax::compile::pile_surface_points(pile, R, 12, 3);
    femorax::compile::locate_surface_points(search, pts);
    femorax::compile::PatchCutOptions opt;
    opt.h_near = 0.3;
    opt.h_along = 0.5;
    auto r = femorax::compile::refine_patch(x, bricks, patch, sheets, femorax::compile::patch_cuts(x, bricks, patch, sheets, pile, R, pts, opt));
    for (std::size_t q = 0; q < r.x.size(); ++q) r.on_cut[q] = r.x[q][0] < 1e-9 || r.x[q][0] > nx - 1e-9 || r.x[q][1] < 1e-9 || r.x[q][1] > ny - 1e-9 || r.x[q][2] < 1e-9;
    const auto embedded = femorax::compile::pile_embedded_segments(pile.size(), pts);
    const auto fine = femorax::compile::pile_fine_flexibility(r, E, nu, pile, R, femorax::compile::pile_small_brick(R, opt.h_near), femorax::compile::PileTieRule::QuarterBrick, &embedded);
    const auto coarse = femorax::compile::pile_coarse_flexibility(x, bricks, patch, E, nu, femorax::compile::held_mesh_nodes(r), femorax::compile::pile_shadows(pile, R, pts, bricks), pile.size());
    return femorax::compile::pile_spring_table(fine, coarse, pile.size(), 2);
  };
  const auto tall = table(6.0, 8), cut = table(5.0, 6);  // from 1 m above the ground, and from the ground; the same tip
  ASSERT_EQ(tall.n, 54u);
  ASSERT_EQ(cut.n, 42u);
  EXPECT_EQ(tall.active, (std::vector<char>{0, 0, 1, 1, 1, 1, 1, 1, 1}));
  EXPECT_EQ(cut.active, (std::vector<char>(7, 1)));
  double scale = 0.0, diff = 0.0, outside = 0.0;
  for (std::size_t i = 0; i < 54; ++i)
    for (std::size_t j = 0; j < 54; ++j) {
      const double v = tall.K[i * 54 + j];
      if (i < 12 || j < 12) {
        outside = std::max(outside, std::abs(v));
        continue;
      }
      const double w = cut.K[(i - 12) * 42 + (j - 12)];
      scale = std::max(scale, std::abs(w));
      diff = std::max(diff, std::abs(v - w));
    }
  EXPECT_EQ(outside, 0.0);
  EXPECT_LT(diff, 1e-8 * scale);
}

// The patch against the whole model. A 5 x 5 x 7 model of 1 m bricks (sides and bottom held), the pile off
// the centre of its brick column, 3 m long from the ground with a free tip. The reference: the pile on
// the whole model refined. The method: the pile on the whole model's coarse bricks through a table
// measured on a patch only (the pile's bricks and rings of neighbours, cut from the model).
TEST(PileTable, APatchWithOneRingStandsForTheWholeModel) {
  const int nx = 5, ny = 5, nz = 7;
  std::vector<std::array<double, 3>> x;
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny; ++j)
      for (int k = 0; k <= nz; ++k) x.push_back({1.0 * i, 1.0 * j, 1.0 * k});
  std::vector<BrickNodes> bricks;
  const auto id = [&](int i, int j, int k) { return static_cast<std::int32_t>((i * (ny + 1) + j) * (nz + 1) + k); };
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k)
        bricks.push_back({id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k), id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)});
  const double R = 0.3, Es = 30.0e3, Ep = 30.0e6;
  std::vector<Point3> pile;
  for (int i = 0; i <= 6; ++i) pile.push_back({2.42, 2.57, 7.0 - 0.5 * i});
  std::vector<femorax::compile::Brick8> geo(bricks.size());
  for (std::size_t b = 0; b < geo.size(); ++b)
    for (std::size_t a = 0; a < 8; ++a) geo[b][a] = x[static_cast<std::size_t>(bricks[b][a])];
  auto pts = femorax::compile::pile_surface_points(pile, R, 12, 3);
  femorax::compile::locate_surface_points(femorax::compile::BrickSearch(geo), pts);
  const auto shadows = femorax::compile::pile_shadows(pile, R, pts, bricks);
  femorax::compile::PatchCutOptions opt;
  opt.h_near = 0.3;  // one small brick to the radius: enough to compare a patch with the whole model
  opt.h_along = 0.5;
  const double hb = femorax::compile::pile_small_brick(R, opt.h_near);
  const auto rule = femorax::compile::PileTieRule::QuarterBrick;
  const Eigen::Index n = 42;
  const auto matrix = [&](const std::vector<double>& v) { return Eigen::MatrixXd(Eigen::Map<const Eigen::MatrixXd>(v.data(), n, n)); };
  // The two flexibilities on a set of bricks; whole: the model itself (its sides and bottom held).
  const auto measure = [&](const std::vector<std::int32_t>& patch, bool whole, Eigen::MatrixXd& fine, Eigen::MatrixXd& coarse,
                           femorax::compile::PileSoilElement element = femorax::compile::PileSoilElement::StdBrick) {
    std::vector<BrickNodes> pb;
    for (const auto b : patch) pb.push_back(bricks[static_cast<std::size_t>(b)]);
    const auto sheets = femorax::compile::brick_sheets(pb);
    auto r = femorax::compile::refine_patch(x, bricks, patch, sheets, femorax::compile::patch_cuts(x, bricks, patch, sheets, pile, R, pts, opt));
    for (std::size_t q = 0; q < r.x.size(); ++q) {
      const bool model_side = r.x[q][0] < 1e-9 || r.x[q][0] > nx - 1e-9 || r.x[q][1] < 1e-9 || r.x[q][1] > ny - 1e-9 || r.x[q][2] < 1e-9;
      if (whole) {
        EXPECT_EQ(r.on_cut[q], 0);
      }
      if (model_side) r.on_cut[q] = 1;
    }
    const std::vector<double> E(patch.size(), Es), nu(patch.size(), 0.3);
    fine = matrix(femorax::compile::pile_fine_flexibility(r, E, nu, pile, R, hb, rule));
    coarse = matrix(femorax::compile::pile_coarse_flexibility(x, bricks, patch, E, nu, femorax::compile::held_mesh_nodes(r), shadows, pile.size(), element));
  };
  std::vector<std::int32_t> all(bricks.size());
  for (std::size_t b = 0; b < all.size(); ++b) all[b] = static_cast<std::int32_t>(b);
  Eigen::MatrixXd fine_model, coarse_model;
  measure(all, true, fine_model, coarse_model);
  const Eigen::MatrixXd Kb = beam_stiffness(pile, Ep * M_PI * R * R, Ep * M_PI * R * R * R * R / 4.0, Ep / 2.4 * M_PI * R * R * R * R / 2.0);
  const Eigen::MatrixXd truth = (Kb + fine_model.inverse()).inverse();
  const Eigen::MatrixXd glue = (Kb + (coarse_model + 1e-9 * fine_model.diagonal().maxCoeff() * Eigen::MatrixXd::Identity(n, n)).inverse()).inverse();
  std::vector<std::int32_t> seed;
  for (const auto& p : pts) seed.push_back(p.brick);
  double head[3] = {}, down[3] = {}, rock[3] = {};
  std::size_t size[3] = {};
  for (int rings = 0; rings < 3; ++rings) {
    const auto patch = femorax::compile::patch_bricks(bricks, seed, rings);
    size[rings] = patch.size();
    Eigen::MatrixXd fine, coarse;
    measure(patch, false, fine, coarse);
    const Eigen::MatrixXd G = (Kb + (coarse_model + (fine - coarse)).inverse()).inverse();  // the model's coarse bricks and the patch's table
    head[rings] = G(0, 0) / truth(0, 0);
    rock[rings] = G(4, 4) / truth(4, 4);
    down[rings] = G(2, 2) / truth(2, 2);
  }
  std::printf("[pile table] the pile on the model's coarse bricks, head sideways / rocking / settlement over the refined model's: rigid tie %.3f / %.3f / %.3f; table from the pile's own %zu bricks %.3f / %.3f / %.3f; one ring (%zu bricks) %.3f / %.3f / %.3f; two rings (%zu) %.3f / %.3f / %.3f\n",
              glue(0, 0) / truth(0, 0), glue(4, 4) / truth(4, 4), glue(2, 2) / truth(2, 2), size[0], head[0], rock[0], down[0], size[1], head[1], rock[1], down[1], size[2], head[2], rock[2], down[2]);
  // A model of SSPbrick elements: the coarse flexibilities from SSPbrick (the fine patch stays stdBrick).
  // With stdBrick's coarse flexibility in the table instead, the wrong element shows.
  {
    const auto ssp = femorax::compile::PileSoilElement::SSPbrick;
    Eigen::MatrixXd unused, coarse_model_ssp, fine, coarse_ssp, coarse_std;
    measure(all, true, unused, coarse_model_ssp, ssp);
    const auto patch = femorax::compile::patch_bricks(bricks, seed, 1);
    measure(patch, false, fine, coarse_ssp, ssp);
    measure(patch, false, fine, coarse_std);
    const Eigen::MatrixXd G = (Kb + (coarse_model_ssp + (fine - coarse_ssp)).inverse()).inverse();
    const Eigen::MatrixXd Gwrong = (Kb + (coarse_model_ssp + (fine - coarse_std)).inverse()).inverse();
    const Eigen::MatrixXd Gglue = (Kb + (coarse_model_ssp + 1e-9 * fine_model.diagonal().maxCoeff() * Eigen::MatrixXd::Identity(n, n)).inverse()).inverse();
    std::printf("[pile table] the same with SSPbrick as the model's element: rigid tie %.3f / %.3f / %.3f; one ring %.3f / %.3f / %.3f; one ring with stdBrick's coarse flexibility in the table %.3f / %.3f / %.3f\n",
                Gglue(0, 0) / truth(0, 0), Gglue(4, 4) / truth(4, 4), Gglue(2, 2) / truth(2, 2), G(0, 0) / truth(0, 0), G(4, 4) / truth(4, 4), G(2, 2) / truth(2, 2), Gwrong(0, 0) / truth(0, 0),
                Gwrong(4, 4) / truth(4, 4), Gwrong(2, 2) / truth(2, 2));
    for (const double v : {G(0, 0) / truth(0, 0), G(4, 4) / truth(4, 4), G(2, 2) / truth(2, 2)}) EXPECT_NEAR(v, 1.0, 0.03);
  }
  EXPECT_EQ(size[1], 36u);  // 3 x 3 columns, the pile's three layers and one below its tip
  for (const double v : {head[1], rock[1], down[1]}) EXPECT_NEAR(v, 1.0, 0.03);
  for (const double v : {head[2], rock[2], down[2]}) EXPECT_NEAR(v, 1.0, 0.015);
  EXPECT_LT(glue(0, 0) / truth(0, 0), 0.8);
}

// The judge: the same pile made of solid elements on a mesh fitted to its circle (a square core, a ring
// to the circle, rings out to the box; the bricks inside the circle above the tip have the pile's
// material), its head section held rigid: the 6 x 6 flexibility of the head. Box 3 x 3 x 5, sides and
// bottom held, the pile from z = 5 to z = 2 at the centre, as in the tests above.
Eigen::MatrixXd solid_pile_head_flexibility(int n, int nr1, int nr2, int nz, double Esoil, double Epile, std::size_t* count) {
  const double R = 0.3, W = 1.5, a = 0.5 * R, H = 5.0, tip = 2.0, pi = M_PI;
  const int na = 4 * n, nk = nr1 + nr2;
  std::vector<std::array<double, 2>> xy;
  for (int p = 0; p <= n; ++p)
    for (int q = 0; q <= n; ++q) xy.push_back({-a + 2 * a * p / n, -a + 2 * a * q / n});
  const auto core = [&](int p, int q) { return p * (n + 1) + q; };
  const auto unit = [&](int j, double x, double y) {  // (x, y) of side 0 turned to the side of j
    switch ((j / n) % 4) {
      case 0: return std::array<double, 2>{x, y};
      case 1: return std::array<double, 2>{-y, x};
      case 2: return std::array<double, 2>{-x, -y};
      default: return std::array<double, 2>{y, -x};
    }
  };
  const auto ring = [&](int k, int j) {  // k = 0: the core's boundary; k = nr1: the circle; k = nk: the box
    j = ((j % na) + na) % na;
    if (k == 0) {
      const int side = j / n, i = j % n;
      return side == 0 ? core(n, i) : side == 1 ? core(n - i, n) : side == 2 ? core(0, n - i) : core(i, 0);
    }
    return (n + 1) * (n + 1) + (k - 1) * na + j;
  };
  for (int k = 1; k <= nk; ++k)
    for (int j = 0; j < na; ++j) {
      const double t = -1.0 + 2.0 * (j % n) / n, phi = t * pi / 4;
      const auto c0 = unit(j, a, a * t), c1 = unit(j, R * std::cos(phi), R * std::sin(phi)), c2 = unit(j, W, W * t);
      if (k <= nr1) {
        const double s = static_cast<double>(k) / nr1;
        xy.push_back({(1 - s) * c0[0] + s * c1[0], (1 - s) * c0[1] + s * c1[1]});
      } else {
        const double s = std::pow(static_cast<double>(k - nr1) / nr2, 1.7);
        xy.push_back({(1 - s) * c1[0] + s * c2[0], (1 - s) * c1[1] + s * c2[1]});
      }
    }
  struct Quad {
    int v[4];
    bool inside;
  };
  std::vector<Quad> quads;
  for (int p = 0; p < n; ++p)
    for (int q = 0; q < n; ++q) quads.push_back({{core(p, q), core(p + 1, q), core(p + 1, q + 1), core(p, q + 1)}, true});
  for (int k = 1; k <= nk; ++k)
    for (int j = 0; j < na; ++j) quads.push_back({{ring(k - 1, j), ring(k, j), ring(k, j + 1), ring(k - 1, j + 1)}, k <= nr1});
  const int np = static_cast<int>(xy.size());
  using Brick = femorax::StdBrick<femorax::ElasticIsotropic>;
  std::vector<Eigen::Triplet<double>> ks;
  for (int l = 0; l < nz; ++l) {
    const double z0 = H * l / nz, z1 = H * (l + 1) / nz;
    for (const auto& qd : quads) {
      Brick::Params prm{};
      const bool pile = qd.inside && 0.5 * (z0 + z1) > tip;
      prm.mat.E = pile ? Epile : Esoil;
      prm.mat.v = pile ? 0.2 : 0.3;
      prm.massType = 1;
      double xe[8][3], u[24] = {}, v[24] = {}, fe[24], Ke[24][24];
      int id[8];
      for (int c = 0; c < 8; ++c) {
        id[c] = (c < 4 ? l : l + 1) * np + qd.v[c % 4];
        xe[c][0] = 1.5 + xy[static_cast<std::size_t>(qd.v[c % 4])][0];
        xe[c][1] = 1.5 + xy[static_cast<std::size_t>(qd.v[c % 4])][1];
        xe[c][2] = c < 4 ? z0 : z1;
      }
      Brick::compute<true>(prm, femorax::Rayleigh{}, xe, u, v, {}, {}, fe, Ke);
      for (int i = 0; i < 24; ++i)
        for (int j = 0; j < 24; ++j) ks.emplace_back(3 * id[i / 3] + i % 3, 3 * id[j / 3] + j % 3, Ke[i][j]);
    }
  }
  if (count) *count = quads.size() * static_cast<std::size_t>(nz);
  const int nn = np * (nz + 1);
  Eigen::SparseMatrix<double> Ks(3 * nn, 3 * nn);
  Ks.setFromTriplets(ks.begin(), ks.end());
  // u = T [the head's 6 values; the free nodes].
  const int n_in = (n + 1) * (n + 1) + nr1 * na, n_box0 = (n + 1) * (n + 1) + (nk - 1) * na;
  std::vector<int> free_of(static_cast<std::size_t>(nn), -1);
  int nf = 0;
  std::vector<Eigen::Triplet<double>> tt;
  for (int l = 0; l <= nz; ++l)
    for (int q = 0; q < np; ++q) {
      const int node = l * np + q;
      if (l == nz && q < n_in) {  // the head section: U + theta x r
        const double rx = xy[static_cast<std::size_t>(q)][0], ry = xy[static_cast<std::size_t>(q)][1];
        for (int k = 0; k < 3; ++k) tt.emplace_back(3 * node + k, k, 1.0);
        tt.emplace_back(3 * node + 0, 5, -ry);
        tt.emplace_back(3 * node + 1, 5, rx);
        tt.emplace_back(3 * node + 2, 3, ry);
        tt.emplace_back(3 * node + 2, 4, -rx);
      } else if (l > 0 && q < n_box0) {
        free_of[static_cast<std::size_t>(node)] = nf;
        for (int k = 0; k < 3; ++k) tt.emplace_back(3 * node + k, 6 + 3 * nf + k, 1.0);
        ++nf;
      }
    }
  Eigen::SparseMatrix<double> T(3 * nn, 6 + 3 * nf);
  T.setFromTriplets(tt.begin(), tt.end());
  const Eigen::SparseMatrix<double> K = T.transpose() * Ks * T;
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(K);
  Eigen::MatrixXd rhs = Eigen::MatrixXd::Zero(6 + 3 * nf, 6);
  rhs.topRows(6).setIdentity();
  return ldlt.solve(rhs).topRows(6);
}

TEST(PileTable, DISABLED_ASolidPileJudgesTheTieRules) {
  const double Es = 30.0e3, Ep = 30.0e6, R = 0.3, A = M_PI * R * R, I = M_PI * R * R * R * R / 4.0;
  std::vector<Point3> pile;
  for (int i = 0; i <= 6; ++i) pile.push_back({1.5, 1.5, 5.0 - 0.5 * i});
  const Eigen::MatrixXd Kb = beam_stiffness(pile, Ep * A, Ep * I, Ep / 2.4 * 2.0 * I);
  Eigen::MatrixXd truth;
  const int meshes[][4] = {{3, 2, 6, 30}, {4, 2, 8, 40}, {6, 3, 10, 50}};
  for (const auto& m : meshes) {
    std::size_t count = 0;
    truth = solid_pile_head_flexibility(m[0], m[1], m[2], m[3], Es, Ep, &count);
    std::printf("[pile judge] solid pile, %6zu bricks (%d around): head sideways %.5e, rocking %.5e, settlement %.5e, sideways-rocking %.5e\n", count, 4 * m[0], truth(0, 0), truth(4, 4),
                truth(2, 2), std::abs(truth(0, 4)));
    std::fflush(stdout);
  }
  using femorax::compile::PileTieRule;
  const std::pair<PileTieRule, const char*> rules[] = {{PileTieRule::Within, "within R"}, {PileTieRule::QuarterBrick, "quarter brick"}, {PileTieRule::HalfBrick, "half brick"}, {PileTieRule::Mean, "mean"}};
  for (const auto& [rule, name] : rules)
    for (const double h : {0.15, 0.1, 0.075}) {
      const Case c = flexibilities(Es, false, h, 0.5, rule);
      const Eigen::MatrixXd G = (Kb + c.fine.inverse()).inverse();
      std::printf("[pile judge] beam on the fine patch, %-13s bricks of %.3f: over the solid pile's: head sideways %.3f, rocking %.3f, settlement %.3f, sideways-rocking %.3f\n", name, h,
                  G(0, 0) / truth(0, 0), G(4, 4) / truth(4, 4), G(2, 2) / truth(2, 2), std::abs(G(0, 4)) / std::abs(truth(0, 4)));
      std::fflush(stdout);
    }
}


// The pile's node spacing (docs/design.md, "The pile's node spacing, a dimensionless rule"): a 0.6 m
// pile, 7.2 m (12 D) from the ground, in a 7.2 x 7.2 x 9.6 m box of elastic soil (sides and bottom held),
// a sideways force on its head. The method as the setup builds it: spring nodes every Delta, the
// table from the pile's bricks and one ring, banded, on the model's own bricks of size h. The
// reference: the same pile with nodes every D / 4 tied to the whole box refined (small bricks R / 2
// across, D / 4 along). Head displacement, the largest moment and its depth, over the reference's.
// Release build, several minutes: run by hand.
TEST(PileTable, DISABLED_TheNodeSpacingStudy) {
  const double R = 0.3, D = 2.0 * R, W = 7.2, Hbox = 9.6, Lp = 7.2, Es = 30.0e3, nu = 0.3, H = 10.0;
  const double xp = 3.31, yp = 3.46;
  struct Mesh {
    std::vector<std::array<double, 3>> x;
    std::vector<BrickNodes> bricks;
    std::vector<femorax::compile::Brick8> geo;
    std::vector<std::int32_t> held;
  };
  const auto mesh = [&](double h) {
    Mesh m;
    const int nx = static_cast<int>(std::lround(W / h)), nz = static_cast<int>(std::lround(Hbox / h));
    for (int i = 0; i <= nx; ++i)
      for (int j = 0; j <= nx; ++j)
        for (int k = 0; k <= nz; ++k) {
          m.x.push_back({h * i, h * j, h * k});
          if (i == 0 || i == nx || j == 0 || j == nx || k == 0) m.held.push_back(static_cast<std::int32_t>(m.x.size() - 1));
        }
    const auto id = [&](int i, int j, int k) { return static_cast<std::int32_t>((i * (nx + 1) + j) * (nz + 1) + k); };
    for (int i = 0; i < nx; ++i)
      for (int j = 0; j < nx; ++j)
        for (int k = 0; k < nz; ++k)
          m.bricks.push_back({id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k), id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)});
    m.geo.resize(m.bricks.size());
    for (std::size_t b = 0; b < m.geo.size(); ++b)
      for (std::size_t a = 0; a < 8; ++a) m.geo[b][a] = m.x[static_cast<std::size_t>(m.bricks[b][a])];
    return m;
  };
  const auto pile_of = [&](double delta) {
    std::vector<Point3> pile;
    const int ns = static_cast<int>(std::lround(Lp / delta));
    for (int i = 0; i <= ns; ++i) pile.push_back({xp, yp, Hbox - Lp * i / ns});
    return pile;
  };
  struct Response {
    double head = 0.0, moment = 0.0, depth = 0.0;
  };
  // Head force in x: the head's displacement, the largest bending moment (about y) and its depth.
  const auto response = [&](const std::vector<Point3>& pile, const Eigen::MatrixXd& flex_inv_soil, double EA, double EI, double GJ) {
    const Eigen::MatrixXd Kb = beam_stiffness(pile, EA, EI, GJ);
    const auto n = Kb.rows();
    Eigen::VectorXd f = Eigen::VectorXd::Zero(n);
    f(0) = H;
    const Eigen::VectorXd d = (Kb + flex_inv_soil).ldlt().solve(f);
    Response r;
    r.head = d(0);
    for (std::size_t sg = 0; sg + 1 < pile.size(); ++sg) {
      const Eigen::MatrixXd ke = beam_stiffness({pile[sg], pile[sg + 1]}, EA, EI, GJ);
      const Eigen::VectorXd fe = ke * d.segment(static_cast<Eigen::Index>(6 * sg), 12);
      for (const int q : {4, 10}) {
        const double M = std::abs(fe(q));
        if (M > r.moment) {
          r.moment = M;
          r.depth = Hbox - pile[sg + (q == 10 ? 1 : 0)][2];
        }
      }
    }
    return r;
  };
  const auto matrix = [](const std::vector<double>& v, Eigen::Index n) { return Eigen::MatrixXd(Eigen::Map<const Eigen::MatrixXd>(v.data(), n, n)); };
  for (const double Ep : {30.0e6, 3.0e6}) {  // E_pile / E_soil 1000 and 100
    const double A = M_PI * R * R, I = M_PI * R * R * R * R / 4.0, EA = Ep * A, EI = Ep * I, GJ = Ep / 2.4 * 2.0 * I;
    // The reference.
    Response ref;
    {
      const Mesh m = mesh(0.6);
      const auto pile = pile_of(0.25 * D);
      auto pts = femorax::compile::pile_surface_points(pile, R, 12, 3);
      femorax::compile::locate_surface_points(femorax::compile::BrickSearch(m.geo), pts);
      std::vector<std::int32_t> all(m.bricks.size());
      for (std::size_t b = 0; b < all.size(); ++b) all[b] = static_cast<std::int32_t>(b);
      const auto sheets = femorax::compile::brick_sheets(m.bricks);
      femorax::compile::PatchCutOptions opt;
      opt.h_near = 0.5 * R;
      opt.h_along = 0.25 * D;
      auto r = femorax::compile::refine_patch(m.x, m.bricks, all, sheets, femorax::compile::patch_cuts(m.x, m.bricks, all, sheets, pile, R, pts, opt));
      for (std::size_t q = 0; q < r.x.size(); ++q)
        r.on_cut[q] = r.x[q][0] < 1e-9 || r.x[q][0] > W - 1e-9 || r.x[q][1] < 1e-9 || r.x[q][1] > W - 1e-9 || r.x[q][2] < 1e-9;
      const std::vector<double> E(all.size(), Es), nus(all.size(), nu);
      const auto n = static_cast<Eigen::Index>(6 * pile.size());
      const Eigen::MatrixXd F = matrix(femorax::compile::pile_fine_flexibility(r, E, nus, pile, R, femorax::compile::pile_small_brick(R, opt.h_near)), n);
      ref = response(pile, F.inverse(), EA, EI, GJ);
      std::printf("[spacing] E_pile / E_soil %.0f: the reference (%zu small bricks): head %.4e, largest moment %.3f at %.2f m\n", Ep / Es, r.bricks.size(), ref.head, ref.moment, ref.depth);
      std::fflush(stdout);
    }
    for (const double hD : {1.0, 2.0, 4.0}) {
      const Mesh m = mesh(hD * D);
      for (const double dD : {0.5, 1.0, 1.5, 2.0, 3.0}) {
        const auto pile = pile_of(dD * D);
        const std::size_t nn = pile.size();
        const auto n = static_cast<Eigen::Index>(6 * nn);
        auto pts = femorax::compile::pile_surface_points(pile, R, 12, 3);
        femorax::compile::locate_surface_points(femorax::compile::BrickSearch(m.geo), pts);
        const auto shadows = femorax::compile::pile_shadows(pile, R, pts, m.bricks);
        std::vector<std::int32_t> seed, all(m.bricks.size());
        for (const auto& p : pts)
          if (p.brick >= 0) seed.push_back(p.brick);
        for (std::size_t b = 0; b < all.size(); ++b) all[b] = static_cast<std::int32_t>(b);
        const auto patch = femorax::compile::patch_bricks(m.bricks, seed, 1);
        std::vector<BrickNodes> pb;
        for (const auto b : patch) pb.push_back(m.bricks[static_cast<std::size_t>(b)]);
        const auto sheets = femorax::compile::brick_sheets(pb);
        femorax::compile::PatchCutOptions opt;
        opt.h_near = 0.5 * R;
        opt.h_along = dD * D;
        auto r = femorax::compile::refine_patch(m.x, m.bricks, patch, sheets, femorax::compile::patch_cuts(m.x, m.bricks, patch, sheets, pile, R, pts, opt));
        for (std::size_t q = 0; q < r.x.size(); ++q)
          if (r.x[q][0] < 1e-9 || r.x[q][0] > W - 1e-9 || r.x[q][1] < 1e-9 || r.x[q][1] > W - 1e-9 || r.x[q][2] < 1e-9) r.on_cut[q] = 1;
        const std::vector<double> E(patch.size(), Es), nus(patch.size(), nu), Eall(all.size(), Es), nuall(all.size(), nu);
        const auto fine = femorax::compile::pile_fine_flexibility(r, E, nus, pile, R, femorax::compile::pile_small_brick(R, opt.h_near));
        const auto coarse = femorax::compile::pile_coarse_flexibility(m.x, m.bricks, patch, E, nus, femorax::compile::held_mesh_nodes(r), shadows, nn);
        femorax::compile::PileSpringTable table;
        try {
          table = femorax::compile::pile_spring_table(fine, coarse, nn, femorax::kPileBand);
        } catch (const std::exception&) {
          std::printf("[spacing] E_pile / E_soil %4.0f, h / D %.0f, Delta / D %.1f: refused (the fine patch is not softer than the coarse bricks)\n", Ep / Es, hD, dD);
          std::fflush(stdout);
          continue;
        }
        Eigen::MatrixXd K(n, n);
        for (Eigen::Index i = 0; i < n; ++i)
          for (Eigen::Index j = 0; j < n; ++j) K(i, j) = table.K[static_cast<std::size_t>(i * n + j)];
        const Eigen::MatrixXd Fc = matrix(femorax::compile::pile_coarse_flexibility(m.x, m.bricks, all, Eall, nuall, m.held, shadows, nn), n);
        const Response g = response(pile, (Fc + K.inverse()).inverse(), EA, EI, GJ);
        std::printf("[spacing] E_pile / E_soil %4.0f, h / D %.0f, Delta / D %.1f: head %.3f, largest moment %.3f at %.2f m (reference %.2f m)\n", Ep / Es, hD, dD,
                    g.head / ref.head, g.moment / ref.moment, g.depth, ref.depth);
        std::fflush(stdout);
      }
    }
  }
}

}  // namespace
