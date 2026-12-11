// Activation and deactivation (docs/design.md, "Activation and deactivation"): the compile step's part. Batches keyed by
// the elements' activity signatures, the batches active at the start, and the masses and the activity of equations and
// constraint rows for a set of active batches.
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

#include <Kokkos_Core.hpp>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>

#include "compile/batches.hpp"
#include "exec/explicit_analysis.hpp"
#include "exec/internal_force.hpp"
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
    std::vector<femorax::io::Tag> top;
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

namespace {

// u(q) from a smooth field of the node coordinates (x, y, z), scaled by s; slots untouched.
void set_field(femorax::exec::InternalForce& f, const Compiled& c, double s, int which) {
  auto h = Kokkos::create_mirror_view(f.u);
  Kokkos::deep_copy(h, f.u);
  const auto& n = c.dofs;
  const auto N = static_cast<std::size_t>(n.num_nodes());
  for (std::int32_t i = 0; i < n.num_nodes(); ++i) {
    const double x = c.coords[static_cast<std::size_t>(i)], y = c.coords[N + static_cast<std::size_t>(i)],
                 z = c.coords[2 * N + static_cast<std::size_t>(i)];
    const double fx = which == 0 ? x + 0.5 * y + 0.3 * z * z : 0.2 * y - 0.7 * x * z;
    const double fy = which == 0 ? 0.2 * x * z : 0.4 * z * z + 0.1 * x;
    const double fz = which == 0 ? 0.1 + 0.4 * z + 0.1 * x * y : 0.3 * y * z - 0.2 * x;
    const double vals[3] = {fx, fy, fz};
    for (int d = 0; d < 3; ++d) {
      const auto q = n.equation(i, d);
      if (q >= 0 && q < n.num_equations) h(q) = s * vals[d];
    }
  }
  Kokkos::deep_copy(f.u, h);
  Kokkos::deep_copy(f.v, 0.0);
}

std::vector<double> force_of(femorax::exec::InternalForce& f, const Compiled& c) {
  f.compute(femorax::exec::ForceSettings{});
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), f.f);
  return std::vector<double>(h.data(), h.data() + c.dofs.num_equations);
}

}  // namespace

// Stress-free activation through the force kernels: at the moment of activation the force does not change (bit for
// bit: the layer's strain is zero), and afterwards the layer resists only the motion since its activation.
TEST(Activation, AnActivatedLayerStartsWithoutStrain) {
  Model with = column(true), whole = column(false);
  for (Model* m : {&with, &whole})
    for (auto& g : m->elements) g.body_force = {0.0, 0.0, 0.0};
  const Compiled ca = femorax::compile::compile_model(with, CompileOptions{});
  const Compiled cw = femorax::compile::compile_model(whole, CompileOptions{});
  const double s0 = 1e-3, s1 = 7e-4;
  // A: activated at u0, then moved by delta: F_column(u0 + delta) + F_layer(delta).
  femorax::exec::InternalForce fa(ca, femorax::exec::GeometryCache::Off);
  set_field(fa, ca, s0, 0);
  const auto f_before = force_of(fa, ca);
  fa.set_batch_activity(femorax::compile::batch_activity_after(ca, ca.batch_active, 0));
  const auto f_at = force_of(fa, ca);
  for (std::size_t q = 0; q < f_at.size(); ++q) EXPECT_EQ(f_at[q], f_before[q]) << q;
  {
    auto h = Kokkos::create_mirror_view(fa.u);
    Kokkos::deep_copy(h, fa.u);
    femorax::exec::InternalForce tmp(ca, femorax::exec::GeometryCache::Off);
    set_field(tmp, ca, s1, 1);
    auto d = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), tmp.u);
    for (std::int32_t q = 0; q < ca.dofs.num_equations; ++q) h(q) += d(q);
    Kokkos::deep_copy(fa.u, h);
  }
  const auto fA = force_of(fa, ca);
  // B: the column alone at u0 + delta; C: the whole model at delta; D: the column alone at delta.
  femorax::exec::InternalForce fb(ca, femorax::exec::GeometryCache::Off);
  Kokkos::deep_copy(fb.u, fa.u);
  Kokkos::deep_copy(fb.v, 0.0);
  const auto fB = force_of(fb, ca);
  femorax::exec::InternalForce fc(cw, femorax::exec::GeometryCache::Off);
  set_field(fc, cw, s1, 1);
  const auto fC = force_of(fc, cw);
  femorax::exec::InternalForce fd(ca, femorax::exec::GeometryCache::Off);
  set_field(fd, ca, s1, 1);
  const auto fD = force_of(fd, ca);
  double peak = 0.0, err = 0.0;
  for (std::size_t q = 0; q < fA.size(); ++q) {
    peak = std::max(peak, std::abs(fC[q]));
    err = std::max(err, std::abs((fA[q] - fB[q]) - (fC[q] - fD[q])));
  }
  EXPECT_GT(peak, 0.0);
  EXPECT_LT(err, 1e-12 * peak);
}

namespace {

// The column with rollers on its sides (1D compression), its weight on, Rayleigh mass damping to settle explicit
// stages at rest: stage 1 the column alone, then the layer activated, stage 2. The vertical displacement of the
// nodes on the line x = y = 0, recorded at the end.
Model lifted_column(const std::string& file, double alphaM, int kind = 0) {  // kind: 0 explicit, 1 Newton, 2 relaxation
  Model m = column(true);
  m.fix = {};
  for (std::size_t i = 0; i < m.nodes.tags.size(); ++i) {
    const double x = m.nodes.coords[3 * i], y = m.nodes.coords[3 * i + 1], z = m.nodes.coords[3 * i + 2];
    const auto t = m.nodes.tags[i];
    if (z == 0.0) {
      for (int d = 1; d <= 3; ++d) m.fix.node.push_back(t), m.fix.dof.push_back(d);
      continue;
    }
    if (x == 0.0 || x == nx) m.fix.node.push_back(t), m.fix.dof.push_back(1);
    if (y == 0.0 || y == ny) m.fix.node.push_back(t), m.fix.dof.push_back(2);
  }
  m.mass = {};
  m.elements[0].body_force = {0.0, 0.0, -9.81 * 2.0};
  m.elements[1].body_force = {0.0, 0.0, -9.81 * 3.0};
  femorax::io::RayleighRegion r;
  r.id = "all";
  r.alphaM = alphaM;
  for (const auto& g : m.elements)
    for (const auto t : g.tags) r.elements.push_back(t);
  m.rayleigh.push_back(r);
  femorax::io::NodeRecorder nr;
  nr.file = file;
  nr.response = femorax::io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  for (int k = 0; k <= nz + 1; ++k) nr.nodes.push_back(nid(0, 0, k));
  nr.dofs = {3};
  m.recorders.push_back({"d", nr, {}});
  femorax::io::AnalysisStep st;
  st.type = femorax::io::AnalysisType::Transient;
  st.integrator = femorax::io::Integrator::CentralDifference;
  st.numberer = "Plain";
  st.system = "Diagonal";
  st.dt = 1.0e-3;
  st.num_steps = 3000;
  if (kind > 0) {
    st = {};
    st.type = femorax::io::AnalysisType::Static;
    st.integrator = femorax::io::Integrator::LoadControl;
    st.numberer = "Plain";
    st.system = "BandGeneral";
    st.num_steps = 1;
    st.load_increment = 1.0;
    st.algorithm = femorax::io::Algorithm::Newton;
    st.test_type = femorax::io::TestType::NormDispIncr;
    st.test_tol = 1e-14;
    st.test_max_iter = 10;
    if (kind == 2) {
      st.solution = femorax::io::StaticSolution::Relaxation;
      st.relaxation_tolerance = 1e-12;
    }
  }
  const auto action = m.process.front();  // the layer's activation
  m.process.clear();
  m.process.push_back({"r", "", femorax::io::RecorderStep{"d"}});
  st.name = "column";
  m.process.push_back({"s1", "", st});
  m.process.push_back(action);
  st.name = "with_layer";
  m.process.push_back({"s2", "", st});
  return m;
}

std::vector<double> last_row(const std::string& file) {
  std::ifstream in(file);
  std::vector<double> row;
  for (std::string line; std::getline(in, line);) {
    std::istringstream ss(line);
    std::vector<double> r;
    for (double v; ss >> v;) r.push_back(v);
    if (!r.empty()) row = r;
  }
  return row;
}

}  // namespace

// A column built in one lift, explicit stages damped to rest, against the closed form of staged 1D compression: the
// column settles under its own weight, then the layer placed on it compresses the column by q z / M and itself by
// gamma2 h^2 / (2 M) from the moment it exists; its own top node starts at zero.
TEST(Activation, AColumnBuiltInALiftSettlesAsTheClosedForm) {
  const auto dir = std::filesystem::temp_directory_path() / ("femorax_test_activation_" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  for (int kind = 0; kind <= 2; ++kind) {
  SCOPED_TRACE(kind == 0 ? "explicit" : kind == 1 ? "static, Newton" : "static, relaxation");
  const std::string file = (dir / ("line" + std::to_string(kind) + ".txt")).string();
  femorax::exec::RunOptions o;
  o.verbose = false;
  femorax::exec::run_model(lifted_column(file, 200.0, kind), o);
  const auto row = last_row(file);
  ASSERT_EQ(row.size(), static_cast<std::size_t>(nz + 3));
  const double E = 1.0e5, nu = 0.3, M = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu));
  const double g1 = 9.81 * 2.0, g2 = 9.81 * 3.0, H = nz, h = 1.0, q = g2 * h;
  double peak = 0.0, err = 0.0;
  for (int k = 0; k <= nz + 1; ++k) {
    const double z = k;
    double exact;
    if (k <= nz) exact = -(g1 / M) * (H * z - z * z / 2.0) - (q / M) * z;
    else exact = -(q / M) * H - (g2 / M) * (h * h / 2.0);  // the layer's top: zero at its activation
    peak = std::max(peak, std::abs(exact));
    err = std::max(err, std::abs(row[static_cast<std::size_t>(k) + 1] - exact));
    std::printf("[activation] %d z = %.0f: %.10e, closed form %.10e\n", kind, z, row[static_cast<std::size_t>(k) + 1], exact);
  }
  EXPECT_LT(err, 1e-9 * peak);
  }
  std::filesystem::remove_all(dir);
}

// Excavation: the layer (active from the start) deactivated from the column at rest; the column rebounds by the layer's
// weight, q z / M, and the layer's own top node stays where it was. Explicit and static (Newton).
TEST(Activation, ExcavatingTheLayerReleasesItsWeight) {
  const auto dir = std::filesystem::temp_directory_path() / ("femorax_test_excavation_" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  const double E = 1.0e5, nu = 0.3, M = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu));
  const double g1 = 9.81 * 2.0, g2 = 9.81 * 3.0, H = nz, h = 1.0, q = g2 * h;
  for (int kind = 0; kind <= 1; ++kind) {
    SCOPED_TRACE(kind == 0 ? "explicit" : "static, Newton");
    const std::string file = (dir / ("line" + std::to_string(kind) + ".txt")).string();
    Model m = lifted_column(file, 200.0, kind);
    m.process[2].step = femorax::io::ActivationStep{false, "layer", {}};  // the layer active from the start
    femorax::exec::RunOptions o;
    o.verbose = false;
    femorax::exec::run_model(m, o);
    const auto row = last_row(file);
    ASSERT_EQ(row.size(), static_cast<std::size_t>(nz + 3));
    double peak = 0.0, err = 0.0;
    for (int k = 0; k <= nz + 1; ++k) {
      const double z = k;
      const double before_top = -(g1 / M) * (H * H - H * H / 2.0) - (q / M) * H - (g2 / M) * (h * h / 2.0);
      const double exact = k <= nz ? -(g1 / M) * (H * z - z * z / 2.0) : before_top;
      peak = std::max(peak, std::abs(exact));
      err = std::max(err, std::abs(row[static_cast<std::size_t>(k) + 1] - exact));
    }
    EXPECT_LT(err, 1e-9 * peak);
  }
  std::filesystem::remove_all(dir);
}

// Without MPI processes (a one-process run): the communication layer is the identity.
#include "parallel/comm.hpp"
TEST(Comm, OneProcessIsTheIdentity) {
  const auto& c = femorax::parallel::Comm::world();
  EXPECT_EQ(c.rank(), 0);
  EXPECT_EQ(c.size(), 1);
  EXPECT_EQ(c.sum(2.5), 2.5);
  EXPECT_EQ(c.min(-1.0), -1.0);
  EXPECT_EQ(c.max(3.0), 3.0);
  std::vector<double> v = {1.0, 2.0};
  c.sum(v);
  EXPECT_EQ(v[1], 2.0);
}
