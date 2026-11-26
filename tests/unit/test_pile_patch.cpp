// The pile-soil interface, compile step, step 3, first part (compile/pile_patch.hpp; docs/design.md,
// "Embedded piles"): the patch of bricks around a pile, and the sheets of a brick mesh.
//   - a patch: a brick and its rings of neighbours in a grid (27 and 125 bricks inside, 8 at a corner);
//   - sheets of a grid of nx x ny x nz bricks: nx + ny + nz layers, each brick's three directions in
//     three different ones, a layer holding exactly its bricks;
//   - the orientation: within a sheet every brick's direction, turned by its flip, points the same way,
//     also when bricks are numbered in other (valid) orders and the mesh is distorted;
//   - a ring of bricks closed with a half turn (a Moebius band) is reported as twisted.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <map>
#include <set>
#include <vector>

#include "compile/pile_patch.hpp"
#include "io/h5.hpp"

namespace {

using femorax::compile::BrickNodes;
using P3 = std::array<double, 3>;

struct Mesh {
  std::vector<P3> x;
  std::vector<BrickNodes> bricks;
};

// A grid of bricks; node id (i * (ny + 1) + j) * (nz + 1) + k. `turn` renumbers brick b's nodes by one of
// the valid orders of the same brick (a rotation about its zeta axis, b % 4 quarter turns; and for odd
// b / 4 the brick turned upside down), so local directions differ from brick to brick.
Mesh grid(int nx, int ny, int nz, bool turn, bool distort) {
  Mesh m;
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny; ++j)
      for (int k = 0; k <= nz; ++k) {
        P3 p{1.0 * i, 1.0 * j, 1.0 * k};
        if (distort) p = {p[0] + 0.15 * std::sin(1.3 * p[1] + 0.4 * p[2]), p[1] + 0.12 * std::cos(0.9 * p[0]), p[2] + 0.1 * std::sin(0.7 * p[0] + p[1])};
        m.x.push_back(p);
      }
  const auto id = [&](int i, int j, int k) { return static_cast<std::int32_t>((i * (ny + 1) + j) * (nz + 1) + k); };
  static constexpr int c[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k) {
        BrickNodes b;
        for (std::size_t a = 0; a < 8; ++a) b[a] = id(i + c[a][0], j + c[a][1], k + c[a][2]);
        if (turn) {
          const auto n = static_cast<int>(m.bricks.size());
          for (int q = 0; q < n % 4; ++q) b = {b[1], b[2], b[3], b[0], b[5], b[6], b[7], b[4]};  // a quarter turn about zeta
          if ((n / 4) % 2) b = {b[4], b[7], b[6], b[5], b[0], b[3], b[2], b[1]};                  // upside down (still right-handed)
        }
        m.bricks.push_back(b);
      }
  return m;
}

// The direction of local direction d of brick b in space: the mean of its four edges.
P3 direction(const Mesh& m, std::size_t b, std::size_t d) {
  P3 v{};
  for (const auto& e : femorax::compile::kBrickEdges[d])
    for (std::size_t k = 0; k < 3; ++k)
      v[k] += 0.25 * (m.x[static_cast<std::size_t>(m.bricks[b][static_cast<std::size_t>(e[1])])][k] - m.x[static_cast<std::size_t>(m.bricks[b][static_cast<std::size_t>(e[0])])][k]);
  return v;
}

TEST(PilePatch, ABrickAndItsRingsOfNeighbours) {
  const auto m = grid(5, 5, 5, false, false);
  const std::int32_t centre = (2 * 5 + 2) * 5 + 2;
  EXPECT_EQ(femorax::compile::patch_bricks(m.bricks, {centre}, 0), (std::vector<std::int32_t>{centre}));
  EXPECT_EQ(femorax::compile::patch_bricks(m.bricks, {centre}, 1).size(), 27u);
  EXPECT_EQ(femorax::compile::patch_bricks(m.bricks, {centre}, 2).size(), 125u);
  EXPECT_EQ(femorax::compile::patch_bricks(m.bricks, {0}, 1).size(), 8u);          // a corner brick
  EXPECT_EQ(femorax::compile::patch_bricks(m.bricks, {centre, centre + 1, centre}, 1).size(), 36u);  // two bricks stacked: 3 x 3 x 4
  const auto p = femorax::compile::patch_bricks(m.bricks, {centre}, 1);
  EXPECT_TRUE(std::is_sorted(p.begin(), p.end()));
  EXPECT_THROW(femorax::compile::patch_bricks(m.bricks, {999}, 1), femorax::io::ModelError);
  EXPECT_THROW(femorax::compile::patch_bricks(m.bricks, {centre}, -1), femorax::io::ModelError);
}

TEST(PilePatch, TheSheetsOfAGridAreItsLayers) {
  for (int variant = 0; variant < 4; ++variant) {
    const int nx = 3, ny = 4, nz = 5;
    const auto m = grid(nx, ny, nz, variant & 1, variant & 2);
    const auto s = femorax::compile::brick_sheets(m.bricks);
    EXPECT_EQ(s.count, nx + ny + nz);
    for (const auto t : s.twisted) EXPECT_EQ(t, 0);
    std::map<std::int32_t, std::set<int>> layer;  // sheet -> the layer indices (axis * 100 + index) of its members
    std::map<std::int32_t, int> members;
    for (std::size_t b = 0; b < m.bricks.size(); ++b) {
      const int ijk[3] = {static_cast<int>(b) / (ny * nz), (static_cast<int>(b) / nz) % ny, static_cast<int>(b) % nz};
      std::set<std::int32_t> three;
      for (std::size_t d = 0; d < 3; ++d) {
        const auto sh = s.sheet[3 * b + d];
        three.insert(sh);
        // The global axis this local direction follows (the grid is close to axis-aligned).
        const P3 v = direction(m, b, d);
        const int axis = std::abs(v[0]) > std::abs(v[1]) ? (std::abs(v[0]) > std::abs(v[2]) ? 0 : 2) : (std::abs(v[1]) > std::abs(v[2]) ? 1 : 2);
        layer[sh].insert(axis * 100 + ijk[axis]);
        ++members[sh];
      }
      EXPECT_EQ(three.size(), 3u);
    }
    for (const auto& [sh, set] : layer) {
      ASSERT_EQ(set.size(), 1u);  // one layer of one axis
      const int axis = *set.begin() / 100;
      EXPECT_EQ(members[sh], axis == 0 ? ny * nz : (axis == 1 ? nx * nz : nx * ny));
    }
  }
}

TEST(PilePatch, WithinASheetTheFlipsAlignEveryBricksDirection) {
  for (int variant = 0; variant < 4; ++variant) {
    const auto m = grid(3, 4, 5, variant & 1, variant & 2);
    const auto s = femorax::compile::brick_sheets(m.bricks);
    std::vector<P3> ref(static_cast<std::size_t>(s.count));
    std::vector<char> have(static_cast<std::size_t>(s.count), 0);
    int flips = 0;
    for (std::size_t b = 0; b < m.bricks.size(); ++b)
      for (std::size_t d = 0; d < 3; ++d) {
        P3 v = direction(m, b, d);
        if (s.flip[3 * b + d]) v = {-v[0], -v[1], -v[2]};
        flips += s.flip[3 * b + d];
        const auto sh = static_cast<std::size_t>(s.sheet[3 * b + d]);
        if (!have[sh]) {
          ref[sh] = v;
          have[sh] = 1;
        }
        EXPECT_GT(v[0] * ref[sh][0] + v[1] * ref[sh][1] + v[2] * ref[sh][2], 0.5);
      }
    if (variant & 1) {
      EXPECT_GT(flips, 0);  // the turned bricks need flips
    }
  }
}

TEST(PilePatch, ABandClosedWithAHalfTurnIsTwisted) {
  // n bricks in a ring; brick i joins cross-section i to cross-section i + 1 (four nodes each). Closed
  // straight, every sheet has an orientation; closed with a half turn of the last cross-section about
  // the ring's direction, the two sheets that run round the band meet themselves reversed.
  for (int twist = 0; twist < 2; ++twist) {
    const int n = 6;
    std::vector<BrickNodes> bricks;
    for (int i = 0; i < n; ++i) {
      std::array<std::int32_t, 4> a{4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3}, b{};
      const int j = (i + 1) % n;
      for (int q = 0; q < 4; ++q) b[static_cast<std::size_t>(q)] = 4 * j + ((i + 1 == n && twist) ? (q + 2) % 4 : q);
      bricks.push_back({a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3]});
    }
    const auto s = femorax::compile::brick_sheets(bricks);
    int twisted = 0;
    for (const auto t : s.twisted) twisted += t;
    EXPECT_EQ(s.count, n + 2);  // each brick's direction along the ring is a layer of its own; the two across the band go all the way round
    EXPECT_EQ(twisted, twist ? 2 : 0);
  }
  EXPECT_THROW(femorax::compile::brick_sheets({BrickNodes{0, 0, 2, 3, 4, 5, 6, 7}}), femorax::io::ModelError);
}

// The volume of a brick (2 x 2 x 2 Gauss points) and its smallest corner Jacobian.
double volume(const std::vector<P3>& x, const BrickNodes& b, double* min_det = nullptr) {
  static constexpr int sg[8][3] = {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1}, {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}};
  double vol = 0.0;
  for (int pass = 0; pass < 2; ++pass)
    for (int g = 0; g < 8; ++g) {
      const double s = pass == 0 ? 1.0 / std::sqrt(3.0) : 1.0;  // Gauss points, then the corners
      const double xi[3] = {s * sg[g][0], s * sg[g][1], s * sg[g][2]};
      double J[3][3] = {};
      for (std::size_t a = 0; a < 8; ++a) {
        const double dN[3] = {0.125 * sg[a][0] * (1 + sg[a][1] * xi[1]) * (1 + sg[a][2] * xi[2]), 0.125 * sg[a][1] * (1 + sg[a][0] * xi[0]) * (1 + sg[a][2] * xi[2]),
                              0.125 * sg[a][2] * (1 + sg[a][0] * xi[0]) * (1 + sg[a][1] * xi[1])};
        for (std::size_t i = 0; i < 3; ++i)
          for (std::size_t k = 0; k < 3; ++k) J[i][k] += x[static_cast<std::size_t>(b[a])][i] * dN[k];
      }
      const double det = J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
      if (pass == 0) vol += det;
      else if (min_det) *min_det = std::min(*min_det, det);
    }
  return vol;
}

TEST(PilePatch, TheSmallBricksFillThePatchExactlyAndShareTheirNodes) {
  for (int variant = 0; variant < 4; ++variant) {
    const int nx = 3, ny = 3, nz = 2;
    const auto m = grid(nx, ny, nz, variant & 1, variant & 2);
    std::vector<std::int32_t> patch(m.bricks.size());
    for (std::size_t b = 0; b < patch.size(); ++b) patch[b] = static_cast<std::int32_t>(b);
    const auto sheets = femorax::compile::brick_sheets(m.bricks);
    // Uneven cuts, another number in every sheet.
    std::vector<std::vector<double>> cuts(static_cast<std::size_t>(sheets.count));
    for (std::size_t s = 0; s < cuts.size(); ++s) {
      const int n = 2 + static_cast<int>(s % 4);
      for (int i = 0; i <= n; ++i) cuts[s].push_back(std::pow(static_cast<double>(i) / n, 1.0 + 0.3 * static_cast<double>(s % 3)));
    }
    const auto r = femorax::compile::refine_patch(m.x, m.bricks, patch, sheets, cuts);
    // The number of small bricks and nodes: per axis, the pieces of its layers add up.
    std::map<int, int> pieces;  // axis -> pieces along it (each layer counted once)
    std::set<std::int32_t> seen;
    for (std::size_t b = 0; b < m.bricks.size(); ++b)
      for (std::size_t d = 0; d < 3; ++d) {
        const auto sh = sheets.sheet[3 * b + d];
        if (!seen.insert(sh).second) continue;
        const P3 v = direction(m, b, d);
        const int axis = std::abs(v[0]) > std::abs(v[1]) ? (std::abs(v[0]) > std::abs(v[2]) ? 0 : 2) : (std::abs(v[1]) > std::abs(v[2]) ? 1 : 2);
        pieces[axis] += static_cast<int>(cuts[static_cast<std::size_t>(sh)].size()) - 1;
      }
    EXPECT_EQ(r.bricks.size(), static_cast<std::size_t>(pieces[0] * pieces[1] * pieces[2]));
    EXPECT_EQ(r.x.size(), static_cast<std::size_t>((pieces[0] + 1) * (pieces[1] + 1) * (pieces[2] + 1)));  // every shared node merged
    // Volumes: each brick's small bricks add up to it; every small brick is the right way round.
    std::vector<double> vol(m.bricks.size(), 0.0);
    double min_det = 1e300;
    for (std::size_t s = 0; s < r.bricks.size(); ++s) vol[static_cast<std::size_t>(r.parent[s])] += volume(r.x, r.bricks[s], &min_det);
    for (std::size_t b = 0; b < m.bricks.size(); ++b) EXPECT_NEAR(vol[b], volume(m.x, m.bricks[b]), 1e-12);
    EXPECT_GT(min_det, 0.0);
    // The mesh's nodes are among the small nodes, at their own places; nothing is on a cut (the patch is the mesh).
    int corners = 0;
    for (std::size_t n = 0; n < r.x.size(); ++n) {
      EXPECT_EQ(r.on_cut[n], 0);
      if (r.coarse_node[n] < 0) continue;
      ++corners;
      for (std::size_t k = 0; k < 3; ++k) EXPECT_EQ(r.x[n][k], m.x[static_cast<std::size_t>(r.coarse_node[n])][k]);
    }
    EXPECT_EQ(corners, (nx + 1) * (ny + 1) * (nz + 1));
  }
}

TEST(PilePatch, OnlyTheFacesCutFromTheMeshAreHeld) {
  // A patch of the 2 x 2 x 2 bricks at a corner of a 4 x 4 x 4 grid: three of its six sides are the
  // mesh's own boundary (free), three are cut from the mesh (held).
  const auto m = grid(4, 4, 4, true, true);
  std::vector<std::int32_t> patch;
  for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 2; ++j)
      for (int k = 0; k < 2; ++k) patch.push_back((i * 4 + j) * 4 + k);
  std::vector<BrickNodes> pb;
  for (const auto b : patch) pb.push_back(m.bricks[static_cast<std::size_t>(b)]);
  const auto sheets = femorax::compile::brick_sheets(pb);
  ASSERT_EQ(sheets.count, 6);
  const std::vector<std::vector<double>> cuts(6, {0.0, 0.25, 0.5, 0.75, 1.0});  // 4 pieces each: 8 along every side
  const auto r = femorax::compile::refine_patch(m.x, m.bricks, patch, sheets, cuts);
  ASSERT_EQ(r.x.size(), 9u * 9u * 9u);
  int held = 0;
  for (const auto h : r.on_cut) held += h;
  EXPECT_EQ(held, 9 * 9 * 9 - 8 * 8 * 8);  // the nodes of the three cut sides (an 8 x 8 x 8 block is not on them)
  // The grid's corner node itself (mesh node 0) is free; the patch's opposite corner is held.
  for (std::size_t n = 0; n < r.x.size(); ++n) {
    if (r.coarse_node[n] == 0) {
      EXPECT_EQ(r.on_cut[n], 0);
    }
    if (r.coarse_node[n] == (2 * 5 + 2) * 5 + 2) {
      EXPECT_EQ(r.on_cut[n], 1);
    }
  }
  // Bad cuts are refused.
  auto bad = cuts;
  bad[2] = {0.0, 0.6, 0.4, 1.0};
  EXPECT_THROW(femorax::compile::refine_patch(m.x, m.bricks, patch, sheets, bad), femorax::io::ModelError);
  bad[2] = {0.1, 1.0};
  EXPECT_THROW(femorax::compile::refine_patch(m.x, m.bricks, patch, sheets, bad), femorax::io::ModelError);
}

}  // namespace
