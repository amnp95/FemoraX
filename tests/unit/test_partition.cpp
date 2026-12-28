// Cutting a model into pieces for a multi-node run (compile/partition.hpp; docs/design.md, "Multi-node: the plan").
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <set>
#include <utility>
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
  // A two-member column standing on the grid, its base node embedded in a brick, and another embedded node with a brace in the
  // brick beside that one. The members stay in one piece whatever the number of pieces. What an embedded node follows may lie
  // in another piece, unless a contact acts there: then every brick at the host's nodes comes along, and so does what else
  // follows one of these nodes (the brace), but not the rest of the brace's host.
  Model m = grid(8);
  m.materials.push_back({3, femorax::io::ElasticSection3dData{2e8, 0.01, 1e-5, 1e-5, 8e7, 2e-5}, {}});
  const auto add_node = [&](femorax::io::Tag tag, int ndf, double x, double y, double z) {
    m.nodes.tags.push_back(tag);
    m.nodes.ndf.push_back(ndf);
    m.nodes.coords.insert(m.nodes.coords.end(), {x, y, z});
  };
  for (int a = 0; a < 3; ++a) add_node(90000 + a, 6, 3.5, 3.5, 7.5 + 1.0 * a);
  add_node(90010, 6, 5.0, 3.5, 7.5);  // in the next brick but one along x, which shares no node with the column's host
  add_node(90011, 6, 5.0, 3.5, 9.5);
  add_node(90020, 6, 4.5, 3.5, 7.5);  // in the next brick along x
  add_node(90021, 6, 4.5, 3.5, 9.5);
  femorax::io::ElementGroup beam;
  beam.id = "members";
  beam.type = femorax::io::ElementType::DispBeamColumn;
  beam.material = 3;
  beam.beam.points = 3;
  beam.beam.vecxz = {1.0, 0.0, 0.0};
  beam.tags = {9001, 9002, 9003, 9004};
  beam.connectivity = {90000, 90001, 90001, 90002, 90010, 90011, 90020, 90021};
  m.elements.push_back(beam);
  const auto brick = [](int i, int j, int k) { return 1 + i + 8 * (j + 8 * k); };
  const std::pair<femorax::io::Tag, int> embedded[] = {{90000, brick(3, 3, 7)}, {90010, brick(5, 3, 7)}, {90020, brick(4, 3, 7)}};
  for (const auto& [node, host] : embedded) {
    femorax::io::EmbeddedNode en;
    en.node = node;
    en.host = host;
    m.embedded_nodes.push_back(en);
  }
  const std::size_t members = 8 * 8 * 8;  // the first member's place in model order
  int split = 0;
  for (const int p : {2, 4, 8, 16}) {
    SCOPED_TRACE(p);
    const auto part = cut(m, p);
    const auto piece = [&](std::size_t e) { return part.piece_of_element[e]; };
    EXPECT_EQ(piece(members), piece(members + 1));
    split += piece(static_cast<std::size_t>(brick(3, 3, 7) - 1)) != piece(members) ? 1 : 0;
  }
  EXPECT_GT(split, 0);
  // A stop under the column's base.
  add_node(90003, 3, 3.5, 3.5, 7.4);
  femorax::io::ElementGroup stop;
  stop.id = "stop";
  stop.type = femorax::io::ElementType::NodeContact;
  stop.tags = {9010};
  stop.connectivity = {90003, 90000};
  stop.contact.orients = {{0.0, 0.0, 1.0}};
  stop.contact.orient_of = {0};
  m.materials.push_back({4, femorax::io::NoMaterialData{}, {}});
  stop.material = 4;
  m.elements.push_back(stop);
  for (const int p : {2, 4, 8, 16}) {
    SCOPED_TRACE(p);
    const auto part = cut(m, p);
    const auto piece = [&](std::size_t e) { return part.piece_of_element[e]; };
    const auto home = piece(members + 4);  // the contact's
    EXPECT_EQ(piece(members), home);
    EXPECT_EQ(piece(members + 1), home);
    for (int i = 2; i <= 4; ++i)
      for (int j = 2; j <= 4; ++j)
        for (int k = 6; k <= 7; ++k) EXPECT_EQ(piece(static_cast<std::size_t>(brick(i, j, k) - 1)), home) << i << " " << j << " " << k;
    EXPECT_EQ(piece(members + 3), home);  // the brace in the next brick, which shares four nodes with the host
  }
}

#include "compile/batches.hpp"

namespace {

// The whole model's lumped mass from the pieces' partial masses, by global equation.
std::vector<double> summed_mass(const Model& m, const femorax::compile::Partition& part) {
  std::vector<double> total;
  for (int piece = 0; piece < part.pieces; ++piece) {
    femorax::compile::CompileOptions o;
    o.partition = &part;
    o.piece = piece;
    const auto c = femorax::compile::compile_model(m, o);
    total.resize(static_cast<std::size_t>(c.subdomain.global_equations), 0.0);
    for (std::int32_t q = 0; q < c.dofs.num_equations; ++q)
      total[static_cast<std::size_t>(c.subdomain.global_equation[static_cast<std::size_t>(q)])] += c.lumped_mass[static_cast<std::size_t>(q)];
  }
  return total;
}

}  // namespace

TEST(Partition, PiecesHoldEveryEquationAndTheirMassesAddUp) {
  Model m = grid(8);
  // A nodal mass on a node in the middle of the grid, likely on a border: counted once over the pieces.
  m.mass.node = {1 + 4 + 9 * (4 + 9 * 4)};
  m.mass.dof = {1};
  m.mass.value = {11.0};
  const auto whole = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
  for (const int p : {2, 3, 4}) {
    SCOPED_TRACE(p);
    const auto part = cut(m, p);
    std::vector<int> held(static_cast<std::size_t>(whole.dofs.num_equations), 0), owned(held.size(), 0);
    std::int64_t elements = 0;
    std::vector<femorax::compile::Compiled> cs;
    for (int piece = 0; piece < p; ++piece) {
      femorax::compile::CompileOptions o;
      o.partition = &part;
      o.piece = piece;
      cs.push_back(femorax::compile::compile_model(m, o));
      const auto& c = cs.back();
      EXPECT_EQ(c.subdomain.global_equations, whole.dofs.num_equations);
      for (const auto& b : c.batches) elements += b.count;
      for (std::int32_t q = 0; q < c.dofs.num_equations; ++q) {
        const auto gq = static_cast<std::size_t>(c.subdomain.global_equation[static_cast<std::size_t>(q)]);
        ++held[gq];
        owned[gq] += c.subdomain.owned_equation[static_cast<std::size_t>(q)];
      }
    }
    EXPECT_EQ(elements, 512);
    for (std::size_t q = 0; q < held.size(); ++q) {
      EXPECT_GE(held[q], 1) << q;
      EXPECT_EQ(owned[q], 1) << q;
    }
    // Shared lists: the same global equations, in the same order, on both sides.
    for (int a = 0; a < p; ++a)
      for (std::size_t na = 0; na < cs[static_cast<std::size_t>(a)].subdomain.neighbour.size(); ++na) {
        const int b = cs[static_cast<std::size_t>(a)].subdomain.neighbour[na];
        const auto& sb = cs[static_cast<std::size_t>(b)].subdomain;
        const auto it = std::find(sb.neighbour.begin(), sb.neighbour.end(), a);
        ASSERT_NE(it, sb.neighbour.end());
        const auto& la = cs[static_cast<std::size_t>(a)].subdomain.shared[na];
        const auto& lb = sb.shared[static_cast<std::size_t>(it - sb.neighbour.begin())];
        ASSERT_EQ(la.size(), lb.size());
        for (std::size_t i = 0; i < la.size(); ++i)
          EXPECT_EQ(cs[static_cast<std::size_t>(a)].subdomain.global_equation[static_cast<std::size_t>(la[i])],
                    sb.global_equation[static_cast<std::size_t>(lb[i])]);
      }
    const auto total = summed_mass(m, part);
    ASSERT_EQ(total.size(), whole.lumped_mass.size());
    for (std::size_t q = 0; q < total.size(); ++q) EXPECT_NEAR(total[q], whole.lumped_mass[q], 1e-12 * (1.0 + whole.lumped_mass[q])) << q;
  }
}

// A piece's VTKHDF recorder of an element list or a region stages only the components of its file's points, and a
// station recorder (schema 1.18) only those of its stations, not every node the piece reports: the staging is laid out
// in attach(), once the file's points are known (before 2026-12-11 a list's or region's staging held every reported
// node's components on the device and in pinned host memory).
#include "exec/internal_force.hpp"
#include "exec/recorders.hpp"
#include "parallel/comm.hpp"
TEST(Partition, SelectionRecordersStageOnlyTheirPoints) {
  const int n = 8;
  Model m = grid(n);
  const auto id = [&](int i, int j, int k) { return femorax::io::Tag{1 + i + (n + 1) * (j + (n + 1) * k)}; };
  femorax::io::VtkhdfRecorder stations, list;
  stations.file = list.file = "never_written.vtkhdf";  // never activated: nothing is written
  stations.responses = list.responses = {"disp", "accel"};
  stations.nodes = {id(n, n, n), id(0, 0, 0), id(1, 2, n / 2)};  // the base node is fixed: no component to stage
  list.elements = {1 + 3 + n * (3 + n * (n / 2))};               // one brick, its eight nodes free
  // A named array, not a braced list in the range-for: nvcc cannot deduce the latter's type.
  const std::array<std::pair<const char*, femorax::io::VtkhdfRecorder>, 2> selections{{{"s", stations}, {"l", list}}};
  for (const auto& [name, r] : selections) {
    Model mr = m;
    mr.recorders.push_back({name, r, {}});
    const auto part = cut(mr, 2);
    std::int64_t staged = 0;
    for (int piece = 0; piece < part.pieces; ++piece) {
      femorax::compile::CompileOptions o;
      o.partition = &part;
      o.piece = piece;
      const auto c = femorax::compile::compile_model(mr, o);
      std::int64_t reported = 0;
      for (const auto x : c.subdomain.reports_node) reported += x;
      EXPECT_GT(reported, 8) << name << piece;  // the old staging of a list: 2 x 3 x the free components of all of them
      femorax::exec::InternalForce force(c);
      femorax::exec::Recorders recorders(mr, c, false);
      recorders.set_pieces(&femorax::parallel::Comm::world());
      recorders.attach(force);
      // At most two responses x three components x the recorder's free points (one process here: a list's node
      // reported by the other piece is found only in a real multi-process run, so a piece may stage fewer).
      EXPECT_LE(recorders.staged_values(), 2 * 3 * (name[0] == 's' ? 2 : 8)) << name << piece;
      staged += recorders.staged_values();
    }
    if (name[0] == 's') EXPECT_EQ(staged, 2 * 3 * 2);  // the two free stations, each from one piece
    else EXPECT_GT(staged, 0);
  }
}
