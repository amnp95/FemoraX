// Activation and deactivation (docs/design.md, "Activation and deactivation"): the compile step's part. Batches keyed by
// the elements' activity signatures, the batches active at the start, and the masses and the activity of equations and
// constraint rows for a set of active batches.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include "compile/batches.hpp"
#include "io/model.hpp"

namespace {

using femorax::compile::Compiled;
using femorax::compile::CompileOptions;
using femorax::io::Model;

// A column of nx x ny x nz stdBricks of 1 m (density 2), its base fixed, and on top a layer of nx x ny bricks
// (tags from 1001) of another density (3); node tags i + 100 j + 10000 k.
constexpr int nx = 2, ny = 2, nz = 3;
std::int32_t nid(int i, int j, int k) { return 1 + i + 100 * j + 10000 * k; }

Model column(bool with_layer_action, bool deactivate_top_of_column = false) {
  Model m;
  for (int k = 0; k <= nz + 1; ++k)
    for (int j = 0; j <= ny; ++j)
      for (int i = 0; i <= nx; ++i) {
        m.nodes.tags.push_back(nid(i, j, k));
        m.nodes.ndf.push_back(3);
        m.nodes.coords.insert(m.nodes.coords.end(), {1.0 * i, 1.0 * j, 1.0 * k});
        if (k == 0)
          for (int d = 1; d <= 3; ++d) {
            m.fix.node.push_back(nid(i, j, k));
            m.fix.dof.push_back(d);
          }
      }
  m.materials.push_back({1, femorax::io::ElasticIsotropicData{1.0e5, 0.3, 2.0}, {}});
  m.materials.push_back({2, femorax::io::ElasticIsotropicData{1.0e5, 0.3, 3.0}, {}});
  auto brick = [&](femorax::io::ElementGroup& g, int i, int j, int k) {
    g.connectivity.insert(g.connectivity.end(), {nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                                                 nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)});
  };
  femorax::io::ElementGroup soil;
  soil.id = "soil";
  soil.material = 1;
  soil.lumped = true;
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        soil.tags.push_back(1 + i + nx * j + nx * ny * k);
        brick(soil, i, j, k);
      }
  m.elements.push_back(soil);
  femorax::io::ElementGroup layer;
  layer.id = "layer";
  layer.material = 2;
  layer.lumped = true;
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) {
      layer.tags.push_back(1001 + i + nx * j);
      brick(layer, i, j, nz);
    }
  m.elements.push_back(layer);
  // A nodal mass on a node of the layer only (its top corner), and one on a column node.
  m.mass.node = {nid(nx, ny, nz + 1), nid(0, 0, nz)};
  m.mass.dof = {1, 1};
  m.mass.value = {5.0, 7.0};
  m.regions["layer"] = layer.tags;
  if (with_layer_action) m.process.push_back({"a", "", femorax::io::ActivationStep{true, "layer", {}}});
  if (deactivate_top_of_column) {
    std::vector<std::int32_t> top;
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) top.push_back(1 + i + nx * j + nx * ny * (nz - 1));
    m.process.push_back({"d", "", femorax::io::ActivationStep{false, "", top}});
  }
  return m;
}

double total(const std::vector<double>& v, std::int32_t n) {
  double s = 0.0;
  for (std::int32_t i = 0; i < n; ++i) s += v[static_cast<std::size_t>(i)];
  return s;
}

}  // namespace

TEST(Activation, WithoutActionsTheBatchesAndMassesAreTodays) {
  const Compiled c = femorax::compile::compile_model(column(false), CompileOptions{});
  ASSERT_EQ(c.signatures.size(), 1u);
  for (const auto& b : c.batches) EXPECT_EQ(b.signature, 0);
  for (const auto a : c.batch_active) EXPECT_EQ(a, 1);
  for (const auto a : c.equation_active) EXPECT_EQ(a, 1);
  // Mass: the column (2 t/m3 x 12 m3) and the layer (3 x 4) on the free equations of each direction, minus what the
  // fixed base nodes take; plus the two nodal masses. Checked as the sum over the x equations against a hand count.
  const auto& n = c.dofs;
  double mx = 0.0;
  for (std::int32_t q = 0; q < n.num_equations; ++q)
    if (c.eq_dof[static_cast<std::size_t>(q)] == 0) mx += c.lumped_mass[static_cast<std::size_t>(q)];
  // Each brick's mass to its 8 nodes; the bottom layer of bricks loses its 4 base nodes: 12 + 4 x (24 - 24/2) ...
  const double column_mass = 2.0 * nx * ny * nz, layer_mass = 3.0 * nx * ny, base_share = 2.0 * nx * ny / 2.0;
  EXPECT_NEAR(mx, column_mass + layer_mass - base_share + 5.0 + 7.0, 1e-12);
}

TEST(Activation, ALayerActivatedLaterStartsInactiveAndJoinsTheMasses) {
  const Model m = column(true);
  Compiled c = femorax::compile::compile_model(m, CompileOptions{});
  ASSERT_EQ(c.action_process_step.size(), 1u);
  ASSERT_EQ(c.signatures.size(), 2u);
  int layer_batches = 0;
  for (std::size_t i = 0; i < c.batches.size(); ++i) {
    const auto& b = c.batches[i];
    const bool layer = b.signature != 0;
    for (std::int32_t e = 0; e < b.count; ++e) EXPECT_EQ(b.tag[static_cast<std::size_t>(e)] > 1000, layer);
    EXPECT_EQ(c.batch_active[i], layer ? 0 : 1);
    layer_batches += layer;
  }
  EXPECT_EQ(layer_batches, 1);
  const auto& n = c.dofs;
  auto eq_of = [&](std::int32_t tag, int d) {
    for (std::int32_t i = 0; i < n.num_nodes(); ++i)
      if (n.node_tag[static_cast<std::size_t>(i)] == tag) return n.equation(i, d);
    return -1;
  };
  // The layer's own nodes (top, k = nz + 1) are inactive; the shared nodes (k = nz) are active through the column.
  EXPECT_EQ(c.equation_active[static_cast<std::size_t>(eq_of(nid(1, 1, nz + 1), 0))], 0);
  EXPECT_EQ(c.equation_active[static_cast<std::size_t>(eq_of(nid(1, 1, nz), 0))], 1);
  // At the start: the column's mass and the column node's nodal mass only.
  double mx = 0.0;
  for (std::int32_t q = 0; q < n.num_equations; ++q)
    if (c.eq_dof[static_cast<std::size_t>(q)] == 0) mx += c.lumped_mass[static_cast<std::size_t>(q)];
  EXPECT_NEAR(mx, 2.0 * nx * ny * nz - 2.0 * nx * ny / 2.0 + 7.0, 1e-12);
  EXPECT_EQ(c.lumped_mass[static_cast<std::size_t>(eq_of(nid(1, 1, nz + 1), 0))], 0.0);
  // After the action: every mass, bit for bit the model without the action.
  const auto after = femorax::compile::batch_activity_after(c, c.batch_active, 0);
  for (const auto a : after) EXPECT_EQ(a, 1);
  femorax::compile::assemble_masses(m, c, after);
  const Compiled whole = femorax::compile::compile_model(column(false), CompileOptions{});
  ASSERT_EQ(c.lumped_mass.size(), whole.lumped_mass.size());
  EXPECT_EQ(total(c.lumped_mass, n.num_equations), total(whole.lumped_mass, n.num_equations));
  // Per equation: the batches differ in order (the layer is a batch of its own here), so compare to rounding.
  for (std::size_t q = 0; q < c.lumped_mass.size(); ++q) EXPECT_NEAR(c.lumped_mass[q], whole.lumped_mass[q], 1e-14) << q;
  for (const auto a : c.equation_active) EXPECT_EQ(a, 1);
}

TEST(Activation, DeactivationRemovesTheElementsMassesAndFreezesTheirOwnNodes) {
  // The layer activated, then the column's top row of bricks deactivated: the layer still touches the shared
  // nodes at k = nz, so those stay active; nothing becomes free.
  const Model m = column(true, true);
  Compiled c = femorax::compile::compile_model(m, CompileOptions{});
  ASSERT_EQ(c.action_process_step.size(), 2u);
  EXPECT_EQ(c.signatures.size(), 3u);
  auto act = femorax::compile::batch_activity_after(c, c.batch_active, 0);
  act = femorax::compile::batch_activity_after(c, act, 1);
  femorax::compile::assemble_masses(m, c, act);
  const auto& n = c.dofs;
  double mx = 0.0;
  for (std::int32_t q = 0; q < n.num_equations; ++q)
    if (c.eq_dof[static_cast<std::size_t>(q)] == 0) mx += c.lumped_mass[static_cast<std::size_t>(q)];
  // The column without its top row (2 x 4 x 2 m3), the layer (3 x 4), the two nodal masses.
  EXPECT_NEAR(mx, 2.0 * nx * ny * (nz - 1) - 2.0 * nx * ny / 2.0 + 3.0 * nx * ny + 5.0 + 7.0, 1e-12);
  for (const auto a : c.equation_active) EXPECT_EQ(a, 1);
}

TEST(Activation, ARowIsHeldWhileItsNodeIsInactive) {
  // A 6-DOF beam of two elements standing on the column's top, its lower node embedded in a brick; the beam
  // activated later: its slots are held until then, and its nodes' equations inactive.
  Model m = column(false);
  m.materials.push_back({3, femorax::io::ElasticSection3dData{2e8, 0.01, 1e-5, 1e-5, 8e7, 2e-5}, {}});
  for (int a = 0; a < 3; ++a) {
    m.nodes.tags.push_back(5000 + a);
    m.nodes.ndf.push_back(6);
    m.nodes.coords.insert(m.nodes.coords.end(), {0.5, 0.5, 2.5 + 1.0 * a});
  }
  femorax::io::ElementGroup beam;
  beam.id = "beam";
  beam.type = femorax::io::ElementType::DispBeamColumn;
  beam.material = 3;
  beam.beam.transf = 0;
  beam.beam.vecxz = {1.0, 0.0, 0.0};
  beam.beam.points = 3;
  beam.beam.density = 7.8;
  beam.tags = {9001, 9002};
  beam.connectivity = {5000, 5001, 5001, 5002};
  m.elements.push_back(beam);
  femorax::io::EmbeddedNode en;
  en.node = 5000;
  en.host = 1 + nx * ny * 2;  // a brick of the top row of the column (k = 2), around (0.5, 0.5, 2.5)
  m.embedded_nodes.push_back(en);
  m.process.push_back({"a", "", femorax::io::ActivationStep{true, "", {9001, 9002}}});
  Compiled c = femorax::compile::compile_model(m, CompileOptions{});
  const auto& n = c.dofs;
  ASSERT_GT(n.num_constrained(), 0);
  for (const auto a : c.slot_active) EXPECT_EQ(a, 0);
  for (std::int32_t i = 0; i < n.num_nodes(); ++i) {
    const auto tag = n.node_tag[static_cast<std::size_t>(i)];
    for (std::int32_t d = 0; d < n.ndf[static_cast<std::size_t>(i)]; ++d) {
      const auto q = n.equation(i, d);
      if (q < 0 || q >= n.num_equations) continue;
      EXPECT_EQ(c.equation_active[static_cast<std::size_t>(q)], tag >= 5000 && tag < 6000 ? 0 : 1) << tag << " " << d;
    }
  }
  const auto after = femorax::compile::batch_activity_after(c, c.batch_active, 0);
  femorax::compile::assemble_masses(m, c, after);
  for (const auto a : c.slot_active) EXPECT_EQ(a, 1);
  for (const auto a : c.equation_active) EXPECT_EQ(a, 1);
}

TEST(Activation, AnActionNamingNothingOrAnUnknownElementIsAModelError) {
  Model m = column(false);
  m.process.push_back({"a", "", femorax::io::ActivationStep{true, "nowhere", {}}});
  EXPECT_THROW(femorax::compile::compile_model(m, CompileOptions{}), femorax::io::ModelError);
  m.process.back().step = femorax::io::ActivationStep{true, "", {}};
  EXPECT_THROW(femorax::compile::compile_model(m, CompileOptions{}), femorax::io::ModelError);
  m.process.back().step = femorax::io::ActivationStep{true, "", {424242}};
  EXPECT_THROW(femorax::compile::compile_model(m, CompileOptions{}), femorax::io::ModelError);
}
