// Model reader (schema v0): reads the example soil column exactly, and handles every
// fixture in tests/io/make_fixtures.py the way its manifest says.

#include "io/model_reader.hpp"
#include "io/support.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace femorax::io;

fs::path fixture_dir() {
  const char* d = std::getenv("FEMORAX_IO_FIXTURES");
  return d ? fs::path(d) : fs::path();
}

struct Case {
  std::string name, expect, text, file;
};

std::vector<Case> manifest() {
  std::vector<Case> cases;
  std::ifstream in(fixture_dir() / "manifest.tsv");
  for (std::string line; std::getline(in, line);) {
    if (line.empty()) continue;
    std::istringstream row(line);
    Case c;
    std::getline(row, c.name, '\t');
    std::getline(row, c.expect, '\t');
    std::getline(row, c.text, '\t');
    std::getline(row, c.file, '\t');
    cases.push_back(c);
  }
  return cases;
}

class ReaderFixtures : public ::testing::Test {
 protected:
  void SetUp() override {
    if (fixture_dir().empty() || !fs::exists(fixture_dir() / "manifest.tsv")) {
      FAIL() << "FEMORAX_IO_FIXTURES is not set or has no manifest.tsv; run through ctest";
    }
  }
  static std::string path(const std::string& file) { return (fixture_dir() / file).string(); }
};

// ---------------------------------------------------------------------------
// The example column, field by field (schema/v0/make_example.py)
// ---------------------------------------------------------------------------
TEST_F(ReaderFixtures, ReadsExplicitSoilColumn) {
  const Model m = read_model(path("explicit.femorax.h5"));
  EXPECT_EQ(m.version.major, 1);
  EXPECT_EQ(m.version.minor, 27);
  EXPECT_EQ(m.ndm, 3);
  EXPECT_EQ(m.model_name, "layered_elastic_soil_column_explicit");
  EXPECT_TRUE(m.warnings.empty());

  // 26 levels of 4 nodes (layers of 2, 2, 5, 12 and 4 elements).
  ASSERT_EQ(m.nodes.size(), 104u);
  EXPECT_EQ(m.nodes.tags.front(), 1);
  EXPECT_EQ(m.nodes.coords[0 * 3 + 2], -18.0);
  EXPECT_EQ(m.nodes.coords[103 * 3 + 2], 0.0);
  EXPECT_EQ(m.nodes.coords[1 * 3 + 0], 1.0);
  for (auto n : m.nodes.ndf) EXPECT_EQ(n, 3);

  ASSERT_EQ(m.materials.size(), 5u);
  const auto& mat = std::get<ElasticIsotropicData>(m.materials[0].data);
  EXPECT_DOUBLE_EQ(mat.E, 2.0 * 145.0e6 * 1.3 / 1000.0);
  EXPECT_DOUBLE_EQ(mat.nu, 0.3);
  EXPECT_DOUBLE_EQ(mat.rho, 19.9 * 1000.0 / 9.81 / 1000.0);
  EXPECT_EQ(m.materials[0].meta.femora_name.value_or(""), "dense_ottawa_lower_material");

  ASSERT_EQ(m.elements.size(), 5u);
  EXPECT_EQ(m.element_count(), 25u);
  const std::vector<std::size_t> per_layer = {2, 2, 5, 12, 4};
  for (std::size_t i = 0; i < 5; ++i) {
    EXPECT_EQ(m.elements[i].size(), per_layer[i]);
    EXPECT_EQ(m.elements[i].type, ElementType::StdBrick);
    EXPECT_TRUE(m.elements[i].lumped);
    EXPECT_EQ(m.elements[i].material, static_cast<std::int32_t>(i + 1));
  }
  // First brick: bottom face nodes 1-4, top face 5-8.
  const std::vector<std::int32_t> first(m.elements[0].connectivity.begin(),
                                        m.elements[0].connectivity.begin() + 8);
  EXPECT_EQ(first, (std::vector<std::int32_t>{1, 2, 3, 4, 5, 6, 7, 8}));
  EXPECT_DOUBLE_EQ(m.elements[0].body_force[2], -9.81 * mat.rho);

  EXPECT_EQ(m.fix.node.size(), 12u);           // 4 base nodes x 3 DOFs
  EXPECT_EQ(m.equal_dof.retained.size(), 225u);  // 25 levels x 3 slaves x 3 DOFs
  EXPECT_EQ(m.equal_dof.retained[0], 5);
  EXPECT_EQ(m.equal_dof.constrained[0], 6);

  ASSERT_EQ(m.rayleigh.size(), 1u);
  EXPECT_EQ(m.rayleigh[0].elements.size(), 25u);
  EXPECT_GT(m.rayleigh[0].alphaM, 0.0);
  EXPECT_GT(m.rayleigh[0].betaK, 0.0);
  EXPECT_EQ(m.rayleigh[0].meta.femora_tag.value_or(0), 1);

  ASSERT_EQ(m.time_series.size(), 1u);
  EXPECT_FALSE(m.time_series[0].dt.has_value());
  EXPECT_EQ(m.time_series[0].time.size(), m.time_series[0].values.size());
  EXPECT_DOUBLE_EQ(m.time_series[0].factor, 9.81);

  ASSERT_EQ(m.patterns.size(), 1u);
  EXPECT_EQ(m.patterns[0].tag, 2);
  EXPECT_EQ(m.patterns[0].dof, 1);

  ASSERT_EQ(m.recorders.size(), 2u);
  ASSERT_EQ(m.process.size(), 5u);
  EXPECT_EQ(std::get<PatternStep>(m.process[0].step).tag, 2);
  EXPECT_EQ(std::get<SetTimeStep>(m.process[3].step).time, 0.0);
  const auto& a = std::get<AnalysisStep>(m.process[4].step);
  EXPECT_EQ(a.integrator, Integrator::ExplicitDifference);
  EXPECT_EQ(a.algorithm, Algorithm::Linear);
  EXPECT_DOUBLE_EQ(a.dt, 1e-4);
  EXPECT_DOUBLE_EQ(a.final_time.value(), 10.0);
  EXPECT_FALSE(a.num_steps.has_value());
  EXPECT_EQ(m.process[4].label, "Run the site-response analysis");

  EXPECT_NO_THROW(check_supported(m, Capabilities{}));
}

TEST_F(ReaderFixtures, ImplicitModelIsSupported) {
  const Model m = read_model(path("implicit_newmark.femorax.h5"));
  EXPECT_FALSE(m.elements[0].lumped);
  const auto& gravity = std::get<AnalysisStep>(m.process[0].step);
  EXPECT_EQ(gravity.integrator, Integrator::Newmark);
  EXPECT_DOUBLE_EQ(gravity.gamma, 0.6);
  EXPECT_DOUBLE_EQ(gravity.beta, 1.21 / 4.0);
  EXPECT_EQ(gravity.num_steps.value(), 30);
  EXPECT_EQ(gravity.test_type.value(), TestType::NormUnbalance);

  EXPECT_NO_THROW(check_supported(m, Capabilities{}));
  Capabilities explicit_only;
  explicit_only.implicit = false;
  EXPECT_THROW(check_supported(m, explicit_only), UnsupportedComponent);
}

TEST_F(ReaderFixtures, StaticLoadControlAndModifiedNewton) {
  // Schema 0.3: the gravity stage as a Static LoadControl analysis.
  const Model s = read_model(path("static_load_control.femorax.h5"));
  const auto& g = std::get<AnalysisStep>(s.process[0].step);
  EXPECT_EQ(g.type, AnalysisType::Static);
  EXPECT_EQ(g.integrator, Integrator::LoadControl);
  EXPECT_DOUBLE_EQ(g.load_increment, 0.1);
  EXPECT_EQ(g.load_num_iter, 2);
  EXPECT_DOUBLE_EQ(g.load_min_increment.value(), 0.05);
  EXPECT_DOUBLE_EQ(g.load_max_increment.value(), 0.2);
  EXPECT_EQ(g.num_steps.value(), 10);
  EXPECT_FALSE(g.final_time.has_value());
  EXPECT_EQ(g.dt, 0.0);
  Capabilities with_implicit;
  with_implicit.implicit = true;
  EXPECT_NO_THROW(check_supported(s, with_implicit));

  // ModifiedNewton with its options and the FemoraX solver attributes.
  const Model m = read_model(path("modified_newton.femorax.h5"));
  const auto& a = std::get<AnalysisStep>(m.process[0].step);
  EXPECT_EQ(a.algorithm, Algorithm::ModifiedNewton);
  EXPECT_FALSE(a.modified_newton_initial);
  EXPECT_TRUE(a.modified_newton_factor_once);
  EXPECT_DOUBLE_EQ(a.solver_tolerance.value(), 1e-10);
  EXPECT_EQ(a.solver_max_iterations.value(), 500);
  EXPECT_EQ(a.preconditioner, Preconditioner::Jacobi);
  EXPECT_EQ(std::get<AnalysisStep>(read_model(path("preconditioner_auto.femorax.h5")).process[0].step).preconditioner,
            Preconditioner::Auto);
  // Defaults when the attributes are absent.
  const Model n = read_model(path("implicit_newmark.femorax.h5"));
  const auto& d = std::get<AnalysisStep>(n.process[0].step);
  EXPECT_EQ(d.type, AnalysisType::Transient);
  EXPECT_FALSE(d.solver_tolerance.has_value());
  EXPECT_FALSE(d.solver_max_iterations.has_value());
  EXPECT_EQ(d.preconditioner, Preconditioner::Auto);  // absent: FemoraX chooses
}

TEST_F(ReaderFixtures, ReadsOlderMinorVersion) {
  const Model m = read_model(path("schema_0_0.femorax.h5"));
  EXPECT_EQ(m.version.minor, 0);
  EXPECT_EQ(m.nodes.size(), 104u);
}

TEST_F(ReaderFixtures, VtkhdfElementList) {
  const Model m = read_model(path("vtkhdf_elements.femorax.h5"));
  const auto& v = std::get<VtkhdfRecorder>(m.recorders[0].data);  // "site" sorts first
  EXPECT_EQ(v.elements, (std::vector<Tag>{1, 2, 25}));
  EXPECT_EQ(v.responses, (std::vector<std::string>{"accel", "disp", "vel"}));
}

// ---------------------------------------------------------------------------
// Schema 0.4: the multi-yield soil materials, material stages, element responses
// ---------------------------------------------------------------------------
Capabilities milestone2() {
  Capabilities c;
  c.pressure_depend_multi_yield = c.pressure_independ_multi_yield = c.material_stages = true;
  c.vtkhdf_element_responses = true;
  return c;
}

TEST_F(ReaderFixtures, ReadsPressureDependMultiYield) {
  const Model m = read_model(path("pdmy.femorax.h5"));
  const auto& d = std::get<PressureDependMultiYieldData>(m.materials[0].data);
  EXPECT_EQ(d.nd, 3);
  EXPECT_DOUBLE_EQ(d.rho, 2.0285);
  EXPECT_DOUBLE_EQ(d.refShearModul, 145000.0);
  EXPECT_DOUBLE_EQ(d.refBulkModul, 314166.7);
  EXPECT_DOUBLE_EQ(d.frictionAng, 40.0);
  EXPECT_DOUBLE_EQ(d.peakShearStra, 0.1);
  EXPECT_DOUBLE_EQ(d.refPress, 80.0);
  EXPECT_DOUBLE_EQ(d.pressDependCoe, 0.5);
  EXPECT_DOUBLE_EQ(d.PTAng, 27.0);
  EXPECT_DOUBLE_EQ(d.contrac, 0.03);
  EXPECT_DOUBLE_EQ(d.dilat1, 0.8);
  EXPECT_DOUBLE_EQ(d.dilat2, 5.0);
  EXPECT_EQ(d.noYieldSurf, 20);
  EXPECT_TRUE(d.pairs.empty());
  EXPECT_DOUBLE_EQ(d.e, 0.45);
  EXPECT_TRUE(has_material_stage(m.materials[0]));
  EXPECT_STREQ(material_type_name(m.materials[0]), "PressureDependMultiYield");
  EXPECT_NO_THROW(check_supported(m, milestone2()));
  Capabilities without;
  without.pressure_depend_multi_yield = false;
  EXPECT_THROW(check_supported(m, without), UnsupportedComponent);

  // Absent optional items take OpenSees' Tcl-parser defaults.
  const Model mo = read_model(path("pdmy_defaults.femorax.h5"));
  const auto& o = std::get<PressureDependMultiYieldData>(mo.materials[0].data);
  EXPECT_EQ(o.noYieldSurf, 20);
  EXPECT_DOUBLE_EQ(o.e, 0.6);
  EXPECT_DOUBLE_EQ(o.cs1, 0.9);
  EXPECT_DOUBLE_EQ(o.cs2, 0.02);
  EXPECT_DOUBLE_EQ(o.cs3, 0.7);
  EXPECT_DOUBLE_EQ(o.pa, 101.0);
  EXPECT_DOUBLE_EQ(o.c, 0.3);

  // A user backbone: negative noYieldSurf, the pairs row-major.
  const Model mb = read_model(path("pdmy_pairs.femorax.h5"));
  const auto& b = std::get<PressureDependMultiYieldData>(mb.materials[0].data);
  EXPECT_EQ(b.noYieldSurf, -5);
  ASSERT_EQ(b.pairs.size(), 10u);
  EXPECT_DOUBLE_EQ(b.pairs[0], 1e-4);
  EXPECT_DOUBLE_EQ(b.pairs[1], 0.95);
  EXPECT_DOUBLE_EQ(b.pairs[9], 0.2);

  // PTAng above the friction angle: OpenSees resets it; the reader says so.
  const Model w = read_model(path("pdmy_pt_above_friction.femorax.h5"));
  ASSERT_EQ(w.warnings.size(), 1u);
  EXPECT_NE(w.warnings[0].find("the phase transformation angle is set to the friction angle"), std::string::npos);
}

TEST_F(ReaderFixtures, ReadsPressureIndependMultiYield) {
  const Model m = read_model(path("pimy.femorax.h5"));
  const auto& d = std::get<PressureIndependMultiYieldData>(m.materials[0].data);
  EXPECT_DOUBLE_EQ(d.rho, 1.8);
  EXPECT_DOUBLE_EQ(d.refShearModul, 6.0e4);
  EXPECT_DOUBLE_EQ(d.refBulkModul, 3.0e5);
  EXPECT_DOUBLE_EQ(d.cohesi, 37.0);
  EXPECT_DOUBLE_EQ(d.peakShearStra, 0.1);
  EXPECT_DOUBLE_EQ(d.frictionAng, 0.0);
  EXPECT_DOUBLE_EQ(d.refPress, 100.0);
  EXPECT_DOUBLE_EQ(d.pressDependCoe, 0.0);
  EXPECT_EQ(d.noYieldSurf, 20);
  EXPECT_NO_THROW(check_supported(m, milestone2()));
  const Model mb = read_model(path("pimy_pairs.femorax.h5"));
  const auto& b = std::get<PressureIndependMultiYieldData>(mb.materials[0].data);
  EXPECT_EQ(b.noYieldSurf, -5);
  EXPECT_EQ(b.pairs.size(), 10u);
}

// Schema 1.22's PressureDependMultiYield02: its own names, OpenSees' Tcl defaults for the optional items.
TEST_F(ReaderFixtures, ReadsPressureDependMultiYield02) {
  const Model m = read_model(path("pdmy02.femorax.h5"));
  const auto& d = std::get<PressureDependMultiYield02Data>(m.materials[0].data);
  EXPECT_EQ(d.nd, 3);
  EXPECT_DOUBLE_EQ(d.rho, 1.9);
  EXPECT_DOUBLE_EQ(d.refShearModul, 9.0e4);
  EXPECT_DOUBLE_EQ(d.contrac1, 0.067);
  EXPECT_DOUBLE_EQ(d.contrac3, 0.23);
  EXPECT_DOUBLE_EQ(d.dilat1, 0.06);
  EXPECT_DOUBLE_EQ(d.dilat3, 0.27);
  EXPECT_DOUBLE_EQ(d.e, 0.77);
  EXPECT_EQ(d.noYieldSurf, 20);
  EXPECT_TRUE(has_material_stage(m.materials[0]));
  EXPECT_STREQ(material_type_name(m.materials[0]), "PressureDependMultiYield02");
  EXPECT_NO_THROW(check_supported(m, Capabilities{}));
  Capabilities without;
  without.pressure_depend_multi_yield02 = false;
  EXPECT_THROW(check_supported(m, without), UnsupportedComponent);
  const Model mo = read_model(path("pdmy02_defaults.femorax.h5"));
  const auto& o = std::get<PressureDependMultiYield02Data>(mo.materials[0].data);
  EXPECT_EQ(o.noYieldSurf, 20);
  EXPECT_DOUBLE_EQ(o.contrac2, 5.0);
  EXPECT_DOUBLE_EQ(o.dilat2, 3.0);
  EXPECT_DOUBLE_EQ(o.liquefac1, 1.0);
  EXPECT_DOUBLE_EQ(o.liquefac2, 0.0);
  EXPECT_DOUBLE_EQ(o.e, 0.6);
  EXPECT_DOUBLE_EQ(o.cs1, 0.9);
  EXPECT_DOUBLE_EQ(o.cs2, 0.02);
  EXPECT_DOUBLE_EQ(o.cs3, 0.7);
  EXPECT_DOUBLE_EQ(o.pa, 101.0);
  EXPECT_DOUBLE_EQ(o.c, 0.1);
  const Model mb = read_model(path("pdmy02_pairs.femorax.h5"));
  const auto& b = std::get<PressureDependMultiYield02Data>(mb.materials[0].data);
  EXPECT_EQ(b.noYieldSurf, -5);
  EXPECT_EQ(b.pairs.size(), 10u);
}

// Schema 1.23's tetrahedra: the type, the node count, the mass (consistent without `lumped`, as stdBrick) and the nodes in
// the file's order.
TEST_F(ReaderFixtures, ReadsTetrahedra) {
  struct Tetrahedron {
    const char* file;
    ElementType type;
    std::size_t nodes;
    bool lumped;
  };
  for (const Tetrahedron& c :
       {Tetrahedron{"tet4", ElementType::FourNodeTetrahedron, 4, true}, Tetrahedron{"tet10", ElementType::TenNodeTetrahedron, 10, true},
        Tetrahedron{"tet10_consistent", ElementType::TenNodeTetrahedron, 10, false}}) {
    SCOPED_TRACE(c.file);
    const Model m = read_model(path(std::string(c.file) + ".femorax.h5"));
    const auto g = std::find_if(m.elements.begin(), m.elements.end(), [](const ElementGroup& e) { return e.id == "tets"; });
    ASSERT_NE(g, m.elements.end());
    EXPECT_EQ(g->type, c.type);
    EXPECT_EQ(g->lumped, c.lumped);
    EXPECT_DOUBLE_EQ(g->body_force[2], -18.0);
    ASSERT_EQ(g->tags, std::vector<Tag>{9201});
    ASSERT_EQ(g->connectivity.size(), c.nodes);
    for (std::size_t k = 0; k < c.nodes; ++k) EXPECT_EQ(g->connectivity[k], static_cast<Tag>(9201 + k));
    EXPECT_NO_THROW(check_supported(m, Capabilities{}));
  }
}

// Schema 1.24's shells: the section, the section's direction (zeros: the elements' default) and the nodes in the file's order.
TEST_F(ReaderFixtures, ReadsShells) {
  struct Shell {
    const char* file;
    ElementType type;
    std::size_t nodes;
    double axis, Ep_mod;
  };
  for (const Shell& c : {Shell{"shell4", ElementType::FourNodeShell, 4, 1.0, 0.35}, Shell{"shell3", ElementType::ThreeNodeShell, 3, 1.0, 0.35},
                         Shell{"shell_defaults", ElementType::FourNodeShell, 4, 0.0, 1.0}}) {
    SCOPED_TRACE(c.file);
    const Model m = read_model(path(std::string(c.file) + ".femorax.h5"));
    const auto g = std::find_if(m.elements.begin(), m.elements.end(), [](const ElementGroup& e) { return e.id == "shells"; });
    ASSERT_NE(g, m.elements.end());
    EXPECT_EQ(g->type, c.type);
    EXPECT_EQ(g->shell.axis, (std::array<double, 3>{c.axis, c.axis, 0.0}));
    ASSERT_EQ(g->tags, std::vector<Tag>{9301});
    ASSERT_EQ(g->connectivity.size(), c.nodes);
    for (std::size_t k = 0; k < c.nodes; ++k) EXPECT_EQ(g->connectivity[k], static_cast<Tag>(9301 + k));
    const auto s = std::find_if(m.materials.begin(), m.materials.end(), [&](const NDMaterial& x) { return x.tag == g->material; });
    ASSERT_NE(s, m.materials.end());
    const auto& d = std::get<ElasticShellSectionData>(s->data);
    EXPECT_DOUBLE_EQ(d.E, 3.0e7);
    EXPECT_DOUBLE_EQ(d.nu, 0.2);
    EXPECT_DOUBLE_EQ(d.h, 0.3);
    EXPECT_DOUBLE_EQ(d.rho, 2.5);
    EXPECT_DOUBLE_EQ(d.Ep_mod, c.Ep_mod);
    EXPECT_NO_THROW(check_supported(m, Capabilities{}));
  }
}

// Schema 1.25's reinforced concrete: each layer's material resolved, the defaults of what the file leaves out.
TEST_F(ReaderFixtures, ReadsLayeredShells) {
  for (const bool given : {true, false}) {
    SCOPED_TRACE(given ? "layered" : "layered_defaults");
    const Model m = read_model(path(given ? "layered.femorax.h5" : "layered_defaults.femorax.h5"));
    const auto s = std::find_if(m.materials.begin(), m.materials.end(), [](const NDMaterial& x) { return is_section(x) && x.tag == 71; });
    ASSERT_NE(s, m.materials.end());
    const auto& d = std::get<LayeredShellSectionData>(s->data);
    EXPECT_EQ(d.thickness, (std::vector<double>{0.05, 0.001, 0.1, 0.001, 0.05}));
    EXPECT_EQ(d.material, (std::vector<std::int32_t>{0, 1, 0, 1, 2}));
    ASSERT_EQ(d.materials.size(), 3u);
    const auto& c = std::get<PlasticDamageConcreteData>(d.materials[0]);
    EXPECT_DOUBLE_EQ(c.E, 3.0e7);
    EXPECT_DOUBLE_EQ(c.nu, 0.2);
    EXPECT_DOUBLE_EQ(c.rho, given ? 2.4 : 0.0);
    EXPECT_DOUBLE_EQ(c.Kc, given ? 0.7 : 2.0 / 3.0);
    EXPECT_DOUBLE_EQ(c.cdf, given ? 0.1 : 0.0);
    EXPECT_DOUBLE_EQ(c.lch_ref, given ? 0.2 : 0.0);
    EXPECT_EQ(c.tension.strain, (std::vector<double>{1.0e-4, 5.0e-4, 3.0e-3}));
    EXPECT_EQ(c.compression.stress, (std::vector<double>{1.5e4, 3.0e4, 6.0e3}));
    EXPECT_EQ(c.tension.damage, given ? (std::vector<double>{0.0, 0.7, 0.99}) : std::vector<double>{});
    const auto& b = std::get<BarLayerData>(d.materials[1]);
    EXPECT_EQ(b.steel.type, 1);
    EXPECT_DOUBLE_EQ(b.steel.v[0], 4.0e5);
    EXPECT_DOUBLE_EQ(b.angle, 90.0);
    EXPECT_DOUBLE_EQ(b.rho, given ? 7.8 : 0.0);
    EXPECT_DOUBLE_EQ(std::get<ElasticIsotropicData>(d.materials[2]).E, 3.0e7);
    EXPECT_NO_THROW(check_supported(m, Capabilities{}));
  }
}

// Schema 1.26: cables, links with their laws resolved, plates of steel.
TEST_F(ReaderFixtures, ReadsCablesAndLinks) {
  const auto lines = [](const Model& m) { return *std::find_if(m.elements.begin(), m.elements.end(), [](const ElementGroup& g) { return g.id == "lines"; }); };
  for (const bool given : {true, false}) {
    SCOPED_TRACE(given ? "as given" : "defaults");
    const Model m = read_model(path(given ? "cable.femorax.h5" : "cable_defaults.femorax.h5"));
    const auto g = lines(m);
    EXPECT_EQ(g.type, ElementType::Cable);
    EXPECT_EQ(g.tags, (std::vector<Tag>{9401, 9402}));
    EXPECT_EQ(g.connectivity, (std::vector<Tag>{9401, 9402, 9402, 9403}));
    EXPECT_DOUBLE_EQ(g.cable.EA, 2.0e5);
    EXPECT_DOUBLE_EQ(g.cable.rho, 0.08);
    EXPECT_EQ(g.cable.compression, given);
    EXPECT_EQ(g.cable.tension, given ? (std::vector<double>{500.0, -20.0}) : std::vector<double>{});
    EXPECT_EQ(g.cable.node_ndf, given ? 6 : 3);
    EXPECT_NO_THROW(check_supported(m, Capabilities{}));

    const Model k = read_model(path(given ? "link.femorax.h5" : "link_defaults.femorax.h5"));
    const auto l = lines(k);
    EXPECT_EQ(l.type, ElementType::Link);
    EXPECT_EQ(l.link.directions, (std::vector<std::int32_t>{0, 2, 5}));  // counted from 0 in memory
    ASSERT_EQ(l.link.laws.size(), 3u);
    EXPECT_EQ(l.link.laws[0].type, 5);  // ElasticPP
    EXPECT_DOUBLE_EQ(l.link.laws[1].v[0], 1.0e4);
    EXPECT_EQ(l.link.laws[2].type, 0);  // Elastic
    EXPECT_DOUBLE_EQ(l.link.laws[2].v[0], 5.0e3);
    EXPECT_EQ(l.link.x, given ? (std::array<double, 3>{0.0, 0.0, 2.0}) : (std::array<double, 3>{1.0, 0.0, 0.0}));
    EXPECT_EQ(l.link.y, given ? (std::array<double, 3>{1.0, 0.0, 1.0}) : (std::array<double, 3>{0.0, 1.0, 0.0}));
    EXPECT_DOUBLE_EQ(l.link.position, given ? 0.25 : 0.5);
    EXPECT_NO_THROW(check_supported(k, Capabilities{}));

    const Model s = read_model(path(given ? "steel_plates.femorax.h5" : "steel_plates_defaults.femorax.h5"));
    const auto sec = std::find_if(s.materials.begin(), s.materials.end(), [](const NDMaterial& x) { return is_section(x) && x.tag == 71; });
    ASSERT_NE(sec, s.materials.end());
    const auto& d = std::get<LayeredShellSectionData>(sec->data);
    EXPECT_EQ(d.material, (std::vector<std::int32_t>{0, 1, 2, 1, 0}));
    const auto& p = std::get<PlasticSteelData>(d.materials[0]);
    EXPECT_DOUBLE_EQ(p.E, 2.0e8);
    EXPECT_DOUBLE_EQ(p.nu, 0.3);
    EXPECT_DOUBLE_EQ(p.fy, 2.5e5);
    EXPECT_DOUBLE_EQ(p.Hiso, given ? 1.0e6 : 0.0);
    EXPECT_DOUBLE_EQ(p.Hkin, given ? 2.0e6 : 0.0);
    EXPECT_DOUBLE_EQ(p.rho, given ? 7.85 : 0.0);
    EXPECT_NO_THROW(check_supported(s, Capabilities{}));
  }
}

// Schema 1.27: gaps and stops between nodes, embedded nodes' contacts without springs.
TEST_F(ReaderFixtures, ReadsContactsSolvedInTheStep) {
  const auto group = [](const Model& m, const char* id) { return *std::find_if(m.elements.begin(), m.elements.end(), [&](const ElementGroup& g) { return g.id == id; }); };
  for (const bool given : {true, false}) {
    SCOPED_TRACE(given ? "as given" : "defaults");
    const Model m = read_model(path(given ? "node_contact.femorax.h5" : "node_contact_defaults.femorax.h5"));
    const auto g = group(m, "stops");
    EXPECT_EQ(g.type, ElementType::NodeContact);
    EXPECT_TRUE(solved_in_step(g));
    EXPECT_EQ(g.connectivity, (std::vector<Tag>{9701, 9702, 9702, 9703}));
    EXPECT_DOUBLE_EQ(g.contact.mu, given ? 0.4 : 0.0);
    EXPECT_EQ(g.contact.gaps, given ? (std::vector<double>{0.01, 0.0}) : std::vector<double>{});
    ASSERT_EQ(g.contact.orient_of, (std::vector<std::int32_t>{0, 1}));
    EXPECT_EQ(g.contact.orients[0], (std::array<double, 3>{1.0, 0.0, 0.0}));
    EXPECT_EQ(g.contact.orients[1], (std::array<double, 3>{0.6, 0.0, 0.8}));
    EXPECT_NO_THROW(check_supported(m, Capabilities{}));
  }
  EXPECT_TRUE(solved_in_step(group(read_model(path("contact_solved.femorax.h5")), "contact")));
  EXPECT_FALSE(solved_in_step(group(read_model(path("contact_solved_0.femorax.h5")), "contact")));
}

TEST_F(ReaderFixtures, ReadsPressureDependMultiYield03) {
  const Model m = read_model(path("pdmy03.femorax.h5"));
  const auto& d = std::get<PressureDependMultiYield03Data>(m.materials[0].data);
  EXPECT_EQ(d.mType, 0);
  EXPECT_DOUBLE_EQ(d.ca, 0.067);
  EXPECT_DOUBLE_EQ(d.cd, 16.0);
  EXPECT_DOUBLE_EQ(d.dc, -0.3);
  EXPECT_STREQ(material_type_name(m.materials[0]), "PressureDependMultiYield03");
  EXPECT_NO_THROW(check_supported(m, Capabilities{}));
  const Model mo = read_model(path("pdmy03_defaults.femorax.h5"));
  const auto& o = std::get<PressureDependMultiYield03Data>(mo.materials[0].data);
  EXPECT_EQ(o.noYieldSurf, 20);
  EXPECT_DOUBLE_EQ(o.liquefac1, 1.0);
  EXPECT_DOUBLE_EQ(o.liquefac2, 0.0);
  EXPECT_DOUBLE_EQ(o.pa, 101.0);
  EXPECT_DOUBLE_EQ(o.c, 1.73);
  EXPECT_EQ(std::get<PressureDependMultiYield03Data>(read_model(path("pdmy03_direct_shear.femorax.h5")).materials[0].data).mType, 2);
}

TEST_F(ReaderFixtures, ReadsDruckerPrager) {
  const Model m = read_model(path("dp.femorax.h5"));
  const auto& d = std::get<DruckerPragerData>(m.materials[0].data);
  EXPECT_DOUBLE_EQ(d.k, 27777.78);
  EXPECT_DOUBLE_EQ(d.G, 9259.26);
  EXPECT_DOUBLE_EQ(d.sigmaY, 5.0);
  EXPECT_DOUBLE_EQ(d.rho, 0.398);
  EXPECT_DOUBLE_EQ(d.theta, 1.0);
  EXPECT_DOUBLE_EQ(d.density, 1.8);
  EXPECT_STREQ(material_type_name(m.materials[0]), "DruckerPrager");
  EXPECT_TRUE(has_material_stage(m.materials[0]));
  EXPECT_EQ(initial_material_stage(m.materials[0]), 1);
  EXPECT_NO_THROW(check_supported(m, Capabilities{}));
  const Model mo = read_model(path("dp_defaults.femorax.h5"));
  const auto& o = std::get<DruckerPragerData>(mo.materials[0].data);
  EXPECT_DOUBLE_EQ(o.density, 0.0);
  EXPECT_DOUBLE_EQ(o.atmPressure, 101.0);
}

TEST_F(ReaderFixtures, ReadsJ2CyclicBoundingSurfaceAndManzariDafalias) {
  const Model j = read_model(path("j2cyclic.femorax.h5"));
  ASSERT_TRUE(std::holds_alternative<J2CyclicBoundingSurfaceData>(j.materials[0].data));
  EXPECT_STREQ(material_type_name(j.materials[0]), "J2CyclicBoundingSurface");
  EXPECT_TRUE(has_material_stage(j.materials[0]));
  EXPECT_EQ(initial_material_stage(j.materials[0]), 1);
  EXPECT_NO_THROW(check_supported(j, Capabilities{}));
  const Model m = read_model(path("manzari_dafalias.femorax.h5"));
  const auto& d = std::get<ManzariDafaliasData>(m.materials[0].data);
  EXPECT_EQ(d.IntScheme, 1);
  EXPECT_EQ(d.TanType, 0);
  EXPECT_DOUBLE_EQ(d.TolF, 1e-7);
  EXPECT_STREQ(material_type_name(m.materials[0]), "ManzariDafalias");
  EXPECT_EQ(initial_material_stage(m.materials[0]), 1);
  EXPECT_NO_THROW(check_supported(m, Capabilities{}));
}

TEST_F(ReaderFixtures, ReadsMaterialStageActionAndElementResponses) {
  const Model m = read_model(path("stage_action.femorax.h5"));
  const auto& u = std::get<UpdateMaterialStageStep>(m.process.back().step);
  EXPECT_EQ(u.stage, 1);
  ASSERT_EQ(u.materials.size(), 1u);
  EXPECT_EQ(u.materials[0], 1);
  EXPECT_NO_THROW(check_supported(m, milestone2()));

  const Model v = read_model(path("vtkhdf_stress.femorax.h5"));
  const VtkhdfRecorder* r = nullptr;
  for (const auto& rec : v.recorders)
    if (rec.name == "site") r = &std::get<VtkhdfRecorder>(rec.data);
  ASSERT_NE(r, nullptr);
  EXPECT_EQ(r->responses, (std::vector<std::string>{"disp", "stress3D6", "strain3D6"}));
  EXPECT_NO_THROW(check_supported(v, milestone2()));
}

TEST_F(ReaderFixtures, UnsupportedIsAlsoAModelError) {
  // Callers that only distinguish "can run" from "cannot" may catch ModelError alone.
  EXPECT_THROW(read_model(path("element_type.femorax.h5")), ModelError);
}

TEST_F(ReaderFixtures, PileInterfacesAreSupported) {
  // /interfaces/piles means OpenSees' EmbeddedBeamInterfaceP (exact form, set up by run_model); FemoraX's measured
  // spring takes it instead as a developer option (docs/design.md, "The pile interface").
  for (const char* f : {"piles_interface.femorax.h5", "piles_interface_bricks.femorax.h5"}) {
    SCOPED_TRACE(f);
    const Model m = read_model(path(f));
    ASSERT_EQ(m.pile_interfaces.size(), 1u);
    EXPECT_NO_THROW(check_supported(m, Capabilities{}));
    Capabilities spring;
    spring.pile_spring = true;
    EXPECT_NO_THROW(check_supported(m, spring));
    EXPECT_EQ(m.pile_interfaces[0].n_peri, 8);  // Femora's defaults without the attributes
    EXPECT_EQ(m.pile_interfaces[0].n_long, 10);
  }
  // schema 1.15: the interface's own point counts
  const Model m = read_model(path("piles_points.femorax.h5"));
  ASSERT_EQ(m.pile_interfaces.size(), 1u);
  EXPECT_EQ(m.pile_interfaces[0].n_peri, 8);
  EXPECT_EQ(m.pile_interfaces[0].n_long, 4);
}

TEST_F(ReaderFixtures, RegionsAndActivationSteps) {
  // schema 1.16: /regions/<name> and the activate / deactivate process steps (staged construction).
  const Model a = read_model(path("activate_region.femorax.h5"));
  ASSERT_EQ(a.regions.count("lift"), 1u);
  EXPECT_EQ(a.regions.at("lift").size(), 2u);
  const auto* act = std::get_if<ActivationStep>(&a.process.back().step);
  ASSERT_NE(act, nullptr);
  EXPECT_TRUE(act->activate);
  EXPECT_EQ(act->region, "lift");
  EXPECT_TRUE(act->elements.empty());
  const Model d = read_model(path("deactivate_region_and_elements.femorax.h5"));
  const auto* de = std::get_if<ActivationStep>(&d.process.back().step);
  ASSERT_NE(de, nullptr);
  EXPECT_FALSE(de->activate);
  EXPECT_EQ(de->region, "lift");
  EXPECT_EQ(de->elements, (std::vector<Tag>{1, 2}));
  const Model e = read_model(path("activate_elements_only.femorax.h5"));
  const auto* ae = std::get_if<ActivationStep>(&e.process.back().step);
  ASSERT_NE(ae, nullptr);
  EXPECT_TRUE(ae->region.empty());
  EXPECT_EQ(ae->elements, (std::vector<Tag>{1}));
}

// ---------------------------------------------------------------------------
// Every fixture in the manifest
// ---------------------------------------------------------------------------
TEST_F(ReaderFixtures, EveryFixtureBehavesAsItsManifestSays) {
  const auto cases = manifest();
  ASSERT_GE(cases.size(), 50u);
  for (const auto& c : cases) {
    SCOPED_TRACE(c.name);
    std::string got = "no exception";
    std::string kind = "valid";
    std::vector<std::string> warnings;
    try {
      const Model m = read_model(path(c.file));
      warnings = m.warnings;
      check_supported(m, Capabilities{});
    } catch (const UnsupportedComponent& e) {
      kind = "unsupported";
      got = e.what();
    } catch (const ModelError& e) {
      kind = "invalid";
      got = e.what();
    }
    if (c.expect == "valid" || c.expect == "warning") {
      EXPECT_EQ(kind, "valid") << got;
      if (c.expect == "valid") {
        EXPECT_TRUE(warnings.empty()) << (warnings.empty() ? "" : warnings[0]);
      } else {
        ASSERT_EQ(warnings.size(), 1u);
        EXPECT_NE(warnings[0].find(c.text), std::string::npos) << warnings[0];
      }
    } else {
      EXPECT_EQ(kind, c.expect) << got;
      EXPECT_NE(got.find(c.text), std::string::npos)
          << "message: " << got << "\nexpected to contain: " << c.text;
      if (kind == "unsupported") {
        EXPECT_NE(got.find("OpenSees backend"), std::string::npos) << got;
      }
    }
  }
}

}  // namespace
