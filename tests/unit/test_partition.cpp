// Cutting a model into pieces for a multi-node run (compile/partition.hpp; docs/design.md, "Multi-node: the plan").
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>

#include "compile/dof_numbering.hpp"
#include "compile/partition.hpp"
#include "io/model.hpp"

namespace {

using femorax::io::Model;

// An n x n x n grid of 1 m stdBricks, its base fixed; material 1 elastic, material 2 PressureIndependMultiYield (the
// bricks with x < n/2 when `half_plastic`).
Model grid(int n, bool half_plastic = false) {
  Model m;
  auto id = [&](int i, int j, int k) { return 1 + i + (n + 1) * (j + (n + 1) * k); };
  for (int k = 0; k <= n; ++k)
    for (int j = 0; j <= n; ++j)
      for (int i = 0; i <= n; ++i) {
        m.nodes.tags.push_back(id(i, j, k));
        m.nodes.ndf.push_back(3);
        m.nodes.coords.insert(m.nodes.coords.end(), {1.0 * i, 1.0 * j, 1.0 * k});
        if (k == 0)
          for (int d = 1; d <= 3; ++d) m.fix.node.push_back(id(i, j, k)), m.fix.dof.push_back(d);
      }
  m.materials.push_back({1, femorax::io::ElasticIsotropicData{1e5, 0.3, 2.0}, {}});
  femorax::io::PressureIndependMultiYieldData pimy;
  m.materials.push_back({2, pimy, {}});
  femorax::io::ElementGroup elastic, plastic;
  elastic.id = "elastic", elastic.material = 1;
  plastic.id = "plastic", plastic.material = 2;
  int tag = 1;
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        auto& g = half_plastic && i < n / 2 ? plastic : elastic;
        g.tags.push_back(tag++);
        g.connectivity.insert(g.connectivity.end(), {id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k),
                                                     id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1),
                                                     id(i, j + 1, k + 1)});
      }
  m.elements.push_back(elastic);
  if (!plastic.tags.empty()) m.elements.push_back(plastic);
  return m;
}

femorax::compile::Partition cut(const Model& m, int pieces) {
  const auto n = femorax::compile::number_dofs(m, femorax::compile::file_order(m), false);
  return femorax::compile::cut_into_pieces(m, n, pieces);
}

}  // namespace

TEST(Partition, AGridIsCutIntoBalancedPieces) {
  const Model m = grid(8);
  for (const int p : {1, 2, 3, 4, 7, 8}) {
    SCOPED_TRACE(p);
    const auto part = cut(m, p);
    ASSERT_EQ(part.piece_of_element.size(), 512u);
    for (const auto q : part.piece_of_element) {
      EXPECT_GE(q, 0);
      EXPECT_LT(q, p);
    }
    std::int64_t total = 0;
    for (const auto e : part.elements) {
      EXPECT_GT(e, 0);
      total += e;
    }
    EXPECT_EQ(total, 512);
    // Every piece within one brick of its share.
    EXPECT_LE(part.imbalance(), 1.0 + p / 512.0 + 1e-12) << part.report();
    if (p > 1) {
      for (const auto b : part.border_nodes) EXPECT_GT(b, 0);
    }
    // The same pieces every time.
    EXPECT_EQ(cut(m, p).piece_of_element, part.piece_of_element);
  }
}

TEST(Partition, PiecesBalanceTheCostNotTheCount) {
  // Half the grid plastic soil (30 times an elastic brick's cost): two pieces take equal costs, so the piece with the
  // plastic half holds far fewer elements.
  const Model m = grid(8, true);
  const auto part = cut(m, 2);
  EXPECT_LE(part.imbalance(), 1.0 + 30.0 / (256 * 30.0 + 256) * 2 + 1e-9) << part.report();
  EXPECT_NE(part.elements[0], part.elements[1]);
}

TEST(Partition, TiedGroupsStayInOnePiece) {
  // A two-member column standing on the grid, its base node embedded in a brick: the members, and the brick its base
  // is tied to, in one piece whatever the number of pieces.
  Model m = grid(8);
  m.materials.push_back({3, femorax::io::ElasticSection3dData{2e8, 0.01, 1e-5, 1e-5, 8e7, 2e-5}, {}});
  for (int a = 0; a < 3; ++a) {
    m.nodes.tags.push_back(90000 + a);
    m.nodes.ndf.push_back(6);
    m.nodes.coords.insert(m.nodes.coords.end(), {3.5, 3.5, 7.5 + 1.0 * a});
  }
  femorax::io::ElementGroup beam;
  beam.id = "column";
  beam.type = femorax::io::ElementType::DispBeamColumn;
  beam.material = 3;
  beam.beam.points = 3;
  beam.beam.vecxz = {1.0, 0.0, 0.0};
  beam.tags = {9001, 9002};
  beam.connectivity = {90000, 90001, 90001, 90002};
  m.elements.push_back(beam);
  const std::int32_t host = 1 + 3 + 8 * (3 + 8 * 7);  // the brick around (3.5, 3.5, 7.5)
  femorax::io::EmbeddedNode en;
  en.node = 90000;
  en.host = host;
  m.embedded_nodes.push_back(en);
  for (const int p : {2, 4, 8}) {
    SCOPED_TRACE(p);
    const auto part = cut(m, p);
    const auto beams = part.piece_of_element.size() - 2;  // the two members come last in model order
    EXPECT_EQ(part.piece_of_element[beams], part.piece_of_element[beams + 1]);
    EXPECT_EQ(part.piece_of_element[static_cast<std::size_t>(host - 1)], part.piece_of_element[beams]);
  }
}
