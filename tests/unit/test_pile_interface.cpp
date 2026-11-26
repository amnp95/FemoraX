// The pile-soil interface, compile step, step 1 (compile/pile_interface.hpp; docs/design.md,
// "Embedded piles"): the points on a pile's surface and the brick each one lies in.
//   - the points lie on the cylinder (at the radius from the axis, perpendicular to it), and their
//     weights add up to the cylinder's area, for a vertical and an inclined pile;
//   - the frame is orthonormal and right-handed, its first axis along the pile;
//   - in straight and in distorted bricks every point is found, its shape functions sum to one and
//     map the brick's nodes back to the point, its natural coordinates are inside the brick;
//   - a pile's part above the bricks is found in no brick, the rest is;
//   - a point on the face between two bricks goes to the lower index;
//   - bad input is refused.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <numbers>
#include <vector>

#include "compile/pile_interface.hpp"
#include "io/h5.hpp"

namespace {

using femorax::compile::Brick8;
using femorax::compile::BrickSearch;
using femorax::compile::Point3;

// A grid of nx x ny x nz bricks of size h from `origin`, its nodes moved by `map`; stdBrick order.
template <class Map>
std::vector<Brick8> grid(int nx, int ny, int nz, double h, const Point3& origin, Map map) {
  static constexpr int c[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
  std::vector<Brick8> out;
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k) {
        Brick8 b;
        for (std::size_t a = 0; a < 8; ++a)
          b[a] = map(Point3{origin[0] + h * (i + c[a][0]), origin[1] + h * (j + c[a][1]), origin[2] + h * (k + c[a][2])});
        out.push_back(b);
      }
  return out;
}

Point3 same(const Point3& x) { return x; }
// A smooth distortion: sideways shifts and wavy layers, strong at every point (up to about 0.3).
Point3 distorted(const Point3& x) {
  return {x[0] + 0.22 * std::cos(1.7 * x[1] + 1.0) + 0.1 * std::sin(0.9 * x[2]),
          x[1] + 0.22 * std::sin(1.4 * x[0] + 0.6), x[2] + 0.25 * std::sin(1.3 * x[0]) * std::cos(1.1 * x[1])};
}

std::vector<Point3> pile(const Point3& head, const Point3& tip, int segments) {
  std::vector<Point3> n;
  for (int i = 0; i <= segments; ++i) {
    const double t = static_cast<double>(i) / segments;
    n.push_back({head[0] + t * (tip[0] - head[0]), head[1] + t * (tip[1] - head[1]), head[2] + t * (tip[2] - head[2])});
  }
  return n;
}

void check_on_cylinder(const std::vector<Point3>& nodes, double R, int n_around, int n_along) {
  const auto pts = femorax::compile::pile_surface_points(nodes, R, n_around, n_along);
  ASSERT_EQ(pts.size(), (nodes.size() - 1) * static_cast<std::size_t>(n_around * n_along));
  double e[3][3];
  femorax::compile::pile_frame(nodes.front(), nodes.back(), e);
  double area = 0.0, length = 0.0;
  for (std::size_t i = 0; i + 1 < nodes.size(); ++i)
    length += std::hypot(nodes[i + 1][0] - nodes[i][0], nodes[i + 1][1] - nodes[i][1], nodes[i + 1][2] - nodes[i][2]);
  for (const auto& p : pts) {
    area += p.weight;
    EXPECT_NEAR(std::hypot(p.r[0], p.r[1], p.r[2]), R, 1e-14);
    EXPECT_NEAR(p.r[0] * e[0][0] + p.r[1] * e[0][1] + p.r[2] * e[0][2], 0.0, 1e-14);  // perpendicular to the axis
    const auto& a = nodes[static_cast<std::size_t>(p.segment)];
    const auto& b = nodes[static_cast<std::size_t>(p.segment) + 1];
    for (std::size_t k = 0; k < 3; ++k) EXPECT_NEAR(p.x[k], a[k] + p.s * (b[k] - a[k]) + p.r[k], 1e-14);
    EXPECT_GT(p.s, 0.0);
    EXPECT_LT(p.s, 1.0);
  }
  EXPECT_NEAR(area, 2.0 * std::numbers::pi * R * length, 1e-12 * length);
}

TEST(PileInterface, SurfacePointsLieOnTheCylinderAndTheirWeightsAreItsArea) {
  for (int n_along = 1; n_along <= 5; ++n_along) {
    check_on_cylinder(pile({0.3, -0.2, 0.0}, {0.3, -0.2, -5.0}, 10), 0.3, 12, n_along);  // vertical
    check_on_cylinder(pile({0.0, 0.0, 0.0}, {1.5, -0.8, -4.0}, 7), 0.45, 9, n_along);    // inclined
    check_on_cylinder(pile({1.0, 2.0, 3.0}, {4.0, 2.0, 3.0}, 3), 0.2, 3, n_along);       // along x
  }
}

TEST(PileInterface, TheFrameIsOrthonormalWithItsFirstAxisAlongThePile) {
  for (const auto& tip : {Point3{0, 0, -1}, Point3{1, 0, 0}, Point3{0, 2, 0}, Point3{1.5, -0.8, -4.0}, Point3{-1, -1, -1}}) {
    double e[3][3];
    femorax::compile::pile_frame({0, 0, 0}, tip, e);
    const double len = std::hypot(tip[0], tip[1], tip[2]);
    for (std::size_t k = 0; k < 3; ++k) EXPECT_NEAR(e[0][k], tip[k] / len, 1e-15);
    for (int a = 0; a < 3; ++a)
      for (int b = 0; b < 3; ++b)
        EXPECT_NEAR(e[a][0] * e[b][0] + e[a][1] * e[b][1] + e[a][2] * e[b][2], a == b ? 1.0 : 0.0, 1e-15);
    const double det = e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) +
                       e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
    EXPECT_NEAR(det, 1.0, 1e-14);
  }
  EXPECT_TRUE(femorax::compile::pile_is_straight(pile({0, 0, 0}, {1.5, -0.8, -4.0}, 7), 1e-12));
  auto bent = pile({0, 0, 0}, {0, 0, -4.0}, 4);
  bent[2][0] += 0.01;
  EXPECT_FALSE(femorax::compile::pile_is_straight(bent, 1e-6));
}

template <class Map>
void check_located(Map map, double tol) {
  const auto bricks = grid(4, 4, 4, 2.0, {-4.0, -4.0, -8.0}, map);
  const BrickSearch search(bricks);
  // Several piles at irregular places, vertical, of different lengths, inside the bricks.
  for (const auto& [x, y, len] : {std::array{0.24, -0.03, 6.5}, std::array{-1.92, 0.25, 3.5}, std::array{1.96, -1.85, 5.5},
                                  std::array{0.0, 0.0, 7.0}, std::array{-2.0, 2.0, 4.0}}) {
    auto pts = femorax::compile::pile_surface_points(pile({x, y, -0.4}, {x, y, -0.4 - len}, 13), 0.3, 12, 3);
    femorax::compile::locate_surface_points(search, pts);
    for (const auto& p : pts) {
      ASSERT_GE(p.brick, 0) << "point at " << p.x[0] << " " << p.x[1] << " " << p.x[2];
      double sum = 0.0;
      Point3 back{};
      for (std::size_t a = 0; a < 8; ++a) {
        sum += p.N[a];
        for (std::size_t k = 0; k < 3; ++k) back[k] += p.N[a] * bricks[static_cast<std::size_t>(p.brick)][a][k];
      }
      EXPECT_NEAR(sum, 1.0, 1e-14);
      for (std::size_t k = 0; k < 3; ++k) {
        EXPECT_NEAR(back[k], p.x[k], tol);
        EXPECT_LE(std::abs(p.xi[k]), 1.0 + 1e-9);
      }
    }
  }
}

TEST(PileInterface, EveryPointIsFoundInStraightBricks) { check_located(same, 1e-12); }
TEST(PileInterface, EveryPointIsFoundInDistortedBricks) { check_located(distorted, 1e-10); }

TEST(PileInterface, ThePartAboveTheBricksIsInNoBrick) {
  const BrickSearch search(grid(3, 3, 3, 2.0, {-3.0, -3.0, -6.0}, same));  // the ground surface at z = 0
  auto pts = femorax::compile::pile_surface_points(pile({0.4, 0.2, 1.5}, {0.4, 0.2, -4.5}, 12), 0.3, 8, 2);
  femorax::compile::locate_surface_points(search, pts);
  int above = 0, below = 0;
  for (const auto& p : pts) {
    if (p.x[2] > 0.0) {
      EXPECT_EQ(p.brick, -1);
      ++above;
    } else {
      EXPECT_GE(p.brick, 0);
      ++below;
    }
  }
  EXPECT_EQ(above, 3 * 8 * 2);  // three segments of 0.5 m above the ground
  EXPECT_EQ(below, 9 * 8 * 2);
  // Far outside, and an empty list of bricks.
  Point3 xi;
  std::array<double, 8> N;
  EXPECT_EQ(search.locate({100.0, 0.0, -1.0}, xi, N), -1);
  EXPECT_EQ(BrickSearch(std::vector<Brick8>{}).locate({0.0, 0.0, 0.0}, xi, N), -1);
}

TEST(PileInterface, APointOnASharedFaceGoesToTheLowerIndex) {
  const auto bricks = grid(2, 2, 2, 1.0, {0.0, 0.0, 0.0}, same);  // index (i * 2 + j) * 2 + k
  const BrickSearch search(bricks);
  Point3 xi;
  std::array<double, 8> N;
  EXPECT_EQ(search.locate({1.0, 0.3, 0.4}, xi, N), 0);  // the face between bricks 0 and 4
  EXPECT_EQ(search.locate({0.2, 1.0, 1.0}, xi, N), 0);  // an edge of four bricks
  EXPECT_EQ(search.locate({1.0, 1.0, 1.0}, xi, N), 0);  // the corner of all eight
  EXPECT_EQ(search.locate({1.5, 1.5, 0.5}, xi, N), 6);  // inside one
  EXPECT_NEAR(xi[0], 0.0, 1e-13);
}

// The shadows under a displacement field given at the bricks' nodes: U and omega of every pile node.
template <class Map, class Field>
void shadows_under(Map map, Field u, const std::vector<Point3>& nodes, double R,
                   std::vector<int>& which, std::vector<std::array<double, 6>>& value) {
  const auto bricks = grid(4, 4, 4, 2.0, {-4.0, -4.0, -8.0}, map);
  std::vector<std::array<std::int32_t, 8>> ids(bricks.size());
  std::vector<Point3> at;  // one id per brick corner (not merged: the same value at coinciding corners)
  for (std::size_t b = 0; b < bricks.size(); ++b)
    for (std::size_t a = 0; a < 8; ++a) {
      ids[b][a] = static_cast<std::int32_t>(at.size());
      at.push_back(bricks[b][a]);
    }
  auto pts = femorax::compile::pile_surface_points(nodes, R, 12, 3);
  femorax::compile::locate_surface_points(BrickSearch(bricks), pts);
  for (const auto& sh : femorax::compile::pile_shadows(nodes, R, pts, ids)) {
    std::array<double, 6> v{};
    for (std::size_t r = 0; r < 6; ++r)
      for (const auto& t : sh.rows[r]) v[r] += t.weight * u(at[static_cast<std::size_t>(t.brick_node)])[static_cast<std::size_t>(t.dir)];
    which.push_back(sh.node);
    value.push_back(v);
  }
}

TEST(PileInterface, ARigidMotionOfTheSoilGivesEveryShadowThatMotion) {
  const Point3 a{0.013, -0.007, 0.004}, W{0.002, -0.003, 0.0015};  // translation and small rotation
  const auto rigid = [&](const Point3& x) { return Point3{a[0] + W[1] * x[2] - W[2] * x[1], a[1] + W[2] * x[0] - W[0] * x[2], a[2] + W[0] * x[1] - W[1] * x[0]}; };
  for (int distort = 0; distort < 2; ++distort)
    for (const auto& nodes : {pile({0.24, -0.03, -0.4}, {0.24, -0.03, -6.9}, 13), pile({-1.9, 0.3, -0.5}, {-0.6, 1.1, -5.5}, 9)}) {
      std::vector<int> which;
      std::vector<std::array<double, 6>> v;
      if (distort) shadows_under(distorted, rigid, nodes, 0.3, which, v);
      else shadows_under(same, rigid, nodes, 0.3, which, v);
      ASSERT_EQ(which.size(), nodes.size());
      for (std::size_t i = 0; i < which.size(); ++i) {
        const Point3 ex = rigid(nodes[static_cast<std::size_t>(which[i])]);
        for (std::size_t k = 0; k < 3; ++k) {
          EXPECT_NEAR(v[i][k], ex[k], 2e-14) << "node " << which[i];
          EXPECT_NEAR(v[i][3 + k], W[k], 2e-14) << "node " << which[i];
        }
      }
    }
}

TEST(PileInterface, AUniformStrainIsReproducedNodeByNode) {
  // u = E x with a symmetric E: the mean displacement is E x_a at every node (a field linear along
  // the pile), and the mean rotation is -e x (E e): the turn of the cross-section that follows a
  // shear between the pile's axis and its transverse directions.
  const double E[3][3] = {{1.0e-3, 4.0e-4, -3.0e-4}, {4.0e-4, -2.0e-3, 6.0e-4}, {-3.0e-4, 6.0e-4, 5.0e-4}};
  const auto strain = [&](const Point3& x) { return Point3{E[0][0] * x[0] + E[0][1] * x[1] + E[0][2] * x[2], E[1][0] * x[0] + E[1][1] * x[1] + E[1][2] * x[2], E[2][0] * x[0] + E[2][1] * x[1] + E[2][2] * x[2]}; };
  for (const auto& nodes : {pile({0.24, -0.03, -0.4}, {0.24, -0.03, -6.9}, 13), pile({-1.9, 0.3, -0.5}, {-0.6, 1.1, -5.5}, 9)}) {
    std::vector<int> which;
    std::vector<std::array<double, 6>> v;
    shadows_under(distorted, strain, nodes, 0.3, which, v);
    double e[3][3];
    femorax::compile::pile_frame(nodes.front(), nodes.back(), e);
    const Point3 Ee = strain({e[0][0], e[0][1], e[0][2]});
    const Point3 w{-(e[0][1] * Ee[2] - e[0][2] * Ee[1]), -(e[0][2] * Ee[0] - e[0][0] * Ee[2]), -(e[0][0] * Ee[1] - e[0][1] * Ee[0])};
    for (std::size_t i = 0; i < which.size(); ++i) {
      const Point3 ex = strain(nodes[static_cast<std::size_t>(which[i])]);
      for (std::size_t k = 0; k < 3; ++k) {
        EXPECT_NEAR(v[i][k], ex[k], 1e-15) << "node " << which[i];
        EXPECT_NEAR(v[i][3 + k], w[k], 1e-15) << "node " << which[i];
      }
    }
  }
}

TEST(PileInterface, OnlyThePartInTheSoilHasShadows) {
  const auto bricks = grid(3, 3, 3, 2.0, {-3.0, -3.0, -6.0}, same);  // the ground surface at z = 0
  std::vector<std::array<std::int32_t, 8>> ids(bricks.size());
  for (std::size_t b = 0; b < bricks.size(); ++b)
    for (std::size_t a = 0; a < 8; ++a) ids[b][a] = static_cast<std::int32_t>(8 * b + a);
  const auto nodes = pile({0.4, 0.2, 1.25}, {0.4, 0.2, -4.75}, 12);  // nodes every 0.5 m; the ground cuts the third segment
  auto pts = femorax::compile::pile_surface_points(nodes, 0.3, 8, 2);
  femorax::compile::locate_surface_points(BrickSearch(bricks), pts);
  std::vector<std::int32_t> left_out;
  const auto sh = femorax::compile::pile_shadows(nodes, 0.3, pts, ids, &left_out);
  EXPECT_EQ(left_out, (std::vector<std::int32_t>{0, 1, 2}));  // two above the ground, one cut by it
  ASSERT_EQ(sh.size(), 10u);                                    // nodes 3 to 12
  EXPECT_EQ(sh.front().node, 3);
  EXPECT_EQ(sh.back().node, 12);
  for (const auto& s : sh)
    for (std::size_t r = 0; r < 3; ++r) {
      double sum = 0.0;
      for (const auto& t : s.rows[r]) {
        EXPECT_EQ(t.dir, static_cast<std::int8_t>(r));
        sum += t.weight;
      }
      EXPECT_NEAR(sum, 1.0, 1e-13);  // a mean
    }
}

TEST(PileInterface, BadInputIsRefused) {
  using femorax::compile::pile_surface_points;
  using femorax::io::ModelError;
  EXPECT_THROW(pile_surface_points({{0, 0, 0}}, 0.3, 8, 2), ModelError);
  EXPECT_THROW(pile_surface_points(pile({0, 0, 0}, {0, 0, -1}, 2), 0.0, 8, 2), ModelError);
  EXPECT_THROW(pile_surface_points(pile({0, 0, 0}, {0, 0, -1}, 2), 0.3, 2, 2), ModelError);
  EXPECT_THROW(pile_surface_points(pile({0, 0, 0}, {0, 0, -1}, 2), 0.3, 8, 6), ModelError);
  EXPECT_THROW(pile_surface_points({{0, 0, 0}, {0, 0, 0}}, 0.3, 8, 2), ModelError);
}

}  // namespace
