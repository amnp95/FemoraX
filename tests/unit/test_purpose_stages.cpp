// Stages by purpose (docs/design.md, "Stages by purpose"; schema 1.17): the detailed stages the gravity, static and
// dynamic steps run as, and runs of each against the detailed steps it stands for (the same bits) and closed forms.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "exec/explicit_analysis.hpp"
#include "exec/implicit_stage.hpp"
#include "io/h5.hpp"
#include "io/model.hpp"
#include "io/purpose_stages.hpp"

namespace {

namespace io = femorax::io;
using io::Model;

// --- The builders ---------------------------------------------------------------------------------------------------

TEST(PurposeStages, TheDetailedStagesTheyRunAs) {
  // Equal steps: a span that is a multiple of the step within rounding takes that multiple, not one more.
  EXPECT_EQ(io::equal_steps(1.0, 0.1, "s"), 10);
  EXPECT_EQ(io::equal_steps(0.3, 0.1, "s"), 3);
  EXPECT_EQ(io::equal_steps(1.0, 0.3, "s"), 4);
  EXPECT_EQ(io::equal_steps(0.01, 1.0, "s"), 1);
  EXPECT_THROW(io::equal_steps(0.0, 0.1, "s"), io::ModelError);
  EXPECT_THROW(io::equal_steps(1.0, INFINITY, "s"), io::ModelError);

  io::DynamicStep d;
  d.final_time = 2.0;
  const auto ex = io::dynamic_stage(d, "shake", 0.5, 0.4);
  EXPECT_EQ(ex.integrator, io::Integrator::ExplicitDifference);
  EXPECT_EQ(ex.algorithm, io::Algorithm::Linear);
  EXPECT_EQ(ex.type, io::AnalysisType::Transient);
  EXPECT_EQ(*ex.num_steps, 4);
  EXPECT_DOUBLE_EQ(ex.dt, 0.375);
  EXPECT_FALSE(ex.final_time.has_value());
  EXPECT_THROW(io::dynamic_stage(d, "shake", 2.0, 0.1), io::ModelError);  // the final time is not after the time

  d.scheme = io::DynamicScheme::Implicit;
  d.dt = 0.01;
  const auto im = io::dynamic_stage(d, "shake", 0.0, d.dt);
  EXPECT_EQ(im.integrator, io::Integrator::Newmark);
  EXPECT_EQ(im.gamma, 0.5);
  EXPECT_EQ(im.beta, 0.25);
  EXPECT_EQ(im.algorithm, io::Algorithm::Newton);
  EXPECT_EQ(*im.num_steps, 200);
  EXPECT_EQ(*im.test_type, io::TestType::UnbalanceRatio);
  EXPECT_EQ(*im.test_tol, io::kPurposeNewtonTolerance);
  EXPECT_EQ(*im.num_sublevels, io::kPurposeSublevels);
  EXPECT_EQ(*im.num_substeps, io::kPurposeSubsteps);

  io::StaticStep s;
  s.steps = 4;
  const auto st = io::static_loading(s, "push");
  EXPECT_EQ(st.type, io::AnalysisType::Static);
  EXPECT_EQ(st.integrator, io::Integrator::LoadControl);
  EXPECT_EQ(st.load_increment, 0.25);
  EXPECT_EQ(*st.num_steps, 4);
  EXPECT_EQ(st.solution, io::StaticSolution::Krylov);
  EXPECT_EQ(*st.test_type, io::TestType::UnbalanceRatio);
  EXPECT_EQ(*st.test_tol, io::kPurposeNewtonTolerance);
  s.solution = io::StaticSolution::Relaxation;
  EXPECT_EQ(io::static_loading(s, "push").solution, io::StaticSolution::Relaxation);
  EXPECT_EQ(io::static_loading(s, "push").relaxation_tolerance, 1e-5);
  // The step's tolerance (schema 1.19) replaces the solution's default.
  s.tolerance = 2e-5;
  EXPECT_EQ(io::static_loading(s, "push").relaxation_tolerance, 2e-5);
  s.solution = io::StaticSolution::Krylov;
  EXPECT_EQ(*io::static_loading(s, "push").test_tol, 2e-5);

  io::GravityStep g;
  g.tolerance = 1e-7;
  const auto gb = io::gravity_balance(g, "gravity", 1.0);
  EXPECT_EQ(gb.solution, io::StaticSolution::Relaxation);
  EXPECT_EQ(gb.relaxation_tolerance, 1e-7);
  EXPECT_EQ(gb.load_increment, 1.0);
  EXPECT_EQ(*gb.num_steps, 1);
}

// --- Runs -----------------------------------------------------------------------------------------------------------

// A column of nx x ny x nz lumped stdBricks of 1 m, its base fixed and rollers on its sides (1D compression), under its
// own weight, with Rayleigh mass damping; on top a layer of nx x ny bricks (tags from 1001, its own material) whose
// elements form the region "layer". Node tags i + 100 j + 10000 k. A Node recorder of the vertical displacement on the
// line x = y = 0, every step.
constexpr int nx = 2, ny = 2, nz = 3;
std::int32_t nid(int i, int j, int k) { return 1 + i + 100 * j + 10000 * k; }
constexpr double E = 1.0e5, nu = 0.3, rho1 = 2.0, rho2 = 3.0, grav = 9.81;
const double M = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu));

Model column(const std::string& file, double alphaM = 200.0) {
  Model m;
  for (int k = 0; k <= nz + 1; ++k)
    for (int j = 0; j <= ny; ++j)
      for (int i = 0; i <= nx; ++i) {
        const auto t = nid(i, j, k);
        m.nodes.tags.push_back(t);
        m.nodes.ndf.push_back(3);
        m.nodes.coords.insert(m.nodes.coords.end(), {1.0 * i, 1.0 * j, 1.0 * k});
        if (k == 0) {
          for (int d = 1; d <= 3; ++d) m.fix.node.push_back(t), m.fix.dof.push_back(d);
          continue;
        }
        if (i == 0 || i == nx) m.fix.node.push_back(t), m.fix.dof.push_back(1);
        if (j == 0 || j == ny) m.fix.node.push_back(t), m.fix.dof.push_back(2);
      }
  m.materials.push_back({1, io::ElasticIsotropicData{E, nu, rho1}, {}});
  m.materials.push_back({2, io::ElasticIsotropicData{E, nu, rho2}, {}});
  auto brick = [&](io::ElementGroup& g, int i, int j, int k) {
    g.connectivity.insert(g.connectivity.end(), {nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                                                 nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1),
                                                 nid(i, j + 1, k + 1)});
  };
  io::ElementGroup soil;
  soil.id = "soil";
  soil.material = 1;
  soil.lumped = true;
  soil.body_force = {0.0, 0.0, -grav * rho1};
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i) {
        soil.tags.push_back(1 + i + nx * j + nx * ny * k);
        brick(soil, i, j, k);
      }
  m.elements.push_back(soil);
  io::ElementGroup layer;
  layer.id = "layer";
  layer.material = 2;
  layer.lumped = true;
  layer.body_force = {0.0, 0.0, -grav * rho2};
  for (int j = 0; j < ny; ++j)
    for (int i = 0; i < nx; ++i) {
      layer.tags.push_back(1001 + i + nx * j);
      brick(layer, i, j, nz);
    }
  m.elements.push_back(layer);
  m.regions["layer"] = layer.tags;
  io::RayleighRegion r;
  r.id = "all";
  r.alphaM = alphaM;
  for (const auto& g : m.elements)
    for (const auto t : g.tags) r.elements.push_back(t);
  m.rayleigh.push_back(r);
  io::NodeRecorder nr;
  nr.file = file;
  nr.response = io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  for (int k = 0; k <= nz + 1; ++k) nr.nodes.push_back(nid(0, 0, k));
  nr.dofs = {3};
  m.recorders.push_back({"d", nr, {}});
  m.process.push_back({"r", "", io::RecorderStep{"d"}});
  return m;
}

// A Plain pattern (tag 5, a Constant or Linear series 5 with its factor) of a uniform pressure q on the column's top:
// the consistent nodal loads of 1 m bricks.
void add_surface_load(Model& m, double q, bool linear, double series_factor = 1.0) {
  m.simple_series.push_back({5, linear, series_factor, {}});
  io::PlainPattern p;
  p.tag = 5;
  p.series = 5;
  const int k = nz + 1;
  for (int j = 0; j <= ny; ++j)
    for (int i = 0; i <= nx; ++i) {
      const double w = ((i == 0 || i == nx) ? 0.5 : 1.0) * ((j == 0 || j == ny) ? 0.5 : 1.0);
      p.node.push_back(nid(i, j, k));
      p.dof.push_back(3);
      p.value.push_back(-q * w);
    }
  m.plain_patterns.push_back(p);
}

void run(const Model& m) {
  femorax::exec::RunOptions o;
  o.verbose = false;
  femorax::exec::run_model(m, o);
}

std::vector<std::vector<double>> rows(const std::string& file) {
  std::ifstream in(file);
  std::vector<std::vector<double>> out;
  for (std::string line; std::getline(in, line);) {
    std::istringstream ss(line);
    std::vector<double> r;
    for (double v; ss >> v;) r.push_back(v);
    if (!r.empty()) out.push_back(r);
  }
  return out;
}

std::string text(const std::string& file) {
  std::ifstream in(file);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

struct TempDir {
  std::filesystem::path path;
  explicit TempDir(const std::string& name)
      : path(std::filesystem::temp_directory_path() / ("femorax_test_" + name + "_" + std::to_string(::getpid()))) {
    std::filesystem::create_directories(path);
  }
  ~TempDir() { std::filesystem::remove_all(path); }
  std::string file(const std::string& f) const { return (path / f).string(); }
};

io::AnalysisStep relaxation(const std::string& name, double increment, double tolerance) {
  io::AnalysisStep a;
  a.name = name;
  a.type = io::AnalysisType::Static;
  a.integrator = io::Integrator::LoadControl;
  a.load_increment = increment;
  a.num_steps = 1;
  a.algorithm = io::Algorithm::Newton;
  a.numberer = "Plain";
  a.system = "BandGeneral";
  a.solution = io::StaticSolution::Relaxation;
  a.relaxation_tolerance = tolerance;
  return a;
}

// The closed form of the column under its own weight (the layer included, active from the start) and a surface load q
// on the layer: u(z) for the line's nodes k = 0 .. nz + 1.
double settled(int k, double q) {
  const double H = nz, h = 1.0, g1 = grav * rho1, g2 = grav * rho2, z = k;
  if (k <= nz) return -(g1 / M) * (H * z - z * z / 2.0) - ((g2 * h + q) / M) * z;
  const double s = z - H;  // inside the layer
  return settled(nz, q) - (g2 / M) * (h * s - s * s / 2.0) - (q / M) * s;
}

// gravity = a relaxation load step from t to t + 1, loadConst, the time 0 (no material with stages: one balance).
// Equal steps of at most the bound, a span within rounding of a multiple of the bound taking that multiple: a record's
// step read as a difference of two times (0.4 / 400 a rounding below or above) must give the record's 400 steps, as
// OpenSees takes them (the DRM box of Femora's verification gallery took 401 when this rule was made strict).
TEST(PurposeStages, EqualStepsTakeTheMultipleWithinRounding) {
  EXPECT_EQ(io::equal_steps(1.0, 1e-3, "s"), 1000);
  EXPECT_EQ(io::equal_steps(0.3, 0.1, "s"), 3);
  EXPECT_EQ(io::equal_steps(0.4, std::nextafter(0.4 / 400, 0.0), "s"), 400);
  EXPECT_EQ(io::equal_steps(0.4, std::nextafter(0.4 / 400, 1.0), "s"), 400);
  for (double span : {0.7, 1.0, 2.3, 35.0})
    for (double bound : {1e-4, 3.3e-4, 9.2e-4, 0.0123}) {
      const std::int32_t k = io::equal_steps(span, bound, "s");
      EXPECT_LE(span / k, bound * (1.0 + 1e-12)) << span << " " << bound;
      EXPECT_GT(span / (k - 1), bound) << span << " " << bound;
    }
  EXPECT_EQ(io::equal_steps(1e-9, 1.0, "s"), 1);
}

TEST(PurposeStages, GravityIsTheDetailedSequence) {
  TempDir dir("purpose_gravity");
  io::GravityStep g;
  g.tolerance = 1e-12;
  Model a = column(dir.file("a.txt"));
  add_surface_load(a, 50.0, true);
  a.process.push_back({"p", "", io::PatternStep{5}});
  a.process.push_back({"g", "", g});
  run(a);
  Model b = column(dir.file("b.txt"));
  add_surface_load(b, 50.0, true);
  b.process.push_back({"p", "", io::PatternStep{5}});
  b.process.push_back({"s", "", relaxation("gravity g", 1.0, 1e-12)});
  b.process.push_back({"lc", "", io::LoadConstStep{}});
  b.process.push_back({"t", "", io::SetTimeStep{0.0}});
  run(b);
  EXPECT_EQ(text(dir.file("a.txt")), text(dir.file("b.txt")));
  // And it is the closed form (the Linear series at pseudo-time 1: the full surface load).
  const auto r = rows(dir.file("a.txt"));
  ASSERT_EQ(r.size(), 1u);
  EXPECT_DOUBLE_EQ(r[0][0], 1.0);
  double peak = 0.0, err = 0.0;
  for (int k = 0; k <= nz + 1; ++k) {
    peak = std::max(peak, std::abs(settled(k, 50.0)));
    err = std::max(err, std::abs(r[0][static_cast<std::size_t>(k) + 1] - settled(k, 50.0)));
  }
  EXPECT_LT(err, 1e-9 * peak);
}

// A loose sand (PressureDependMultiYield), as in test_uniform_damping.cpp.
io::PressureDependMultiYieldData loose_sand() {
  io::PressureDependMultiYieldData d;
  d.rho = 19.1 / 9.81;
  d.refShearModul = 75.0e3;
  d.refBulkModul = 2.0 * d.refShearModul * 1.3 / 1.2;
  d.frictionAng = 29.0;
  d.peakShearStra = 0.1;
  d.refPress = 80.0;
  d.pressDependCoe = 0.5;
  d.PTAng = 29.0;
  d.contrac = 0.21;
  d.liquefac1 = 10.0;
  d.liquefac2 = 0.02;
  d.liquefac3 = 1.0;
  d.noYieldSurf = 20;
  d.e = 0.85;
  return d;
}

Model sand_column(const std::string& file) {
  Model m = column(file);
  m.materials[0] = {1, loose_sand(), {}};
  m.materials[1] = {2, loose_sand(), {}};
  for (auto& g : m.elements) g.body_force = {0.0, 0.0, -19.1};
  return m;
}

// With materials that have an elastic stage: balanced elastic, switched to their own law, balanced again at the same
// loads (pseudo-time unchanged), then loadConst and the time 0: the same bits as the detailed steps.
TEST(PurposeStages, GravityWithPlasticMaterialsIsTheDetailedSequence) {
  TempDir dir("purpose_gravity_plastic");
  Model a = sand_column(dir.file("a.txt"));
  a.process.push_back({"g", "", io::GravityStep{}});
  run(a);
  Model b = sand_column(dir.file("b.txt"));
  b.process.push_back({"s1", "", relaxation("gravity g (elastic)", 1.0, 1e-5)});
  b.process.push_back({"u", "", io::UpdateMaterialStageStep{{1, 2}, 1}});
  b.process.push_back({"s2", "", relaxation("gravity g (plastic)", 0.0, 1e-5)});
  b.process.push_back({"lc", "", io::LoadConstStep{}});
  b.process.push_back({"t", "", io::SetTimeStep{0.0}});
  run(b);
  EXPECT_EQ(text(dir.file("a.txt")), text(dir.file("b.txt")));
  EXPECT_EQ(rows(dir.file("a.txt")).size(), 2u);  // the two balances
  // plastic = 0: one balance, the materials stay elastic.
  Model c = sand_column(dir.file("c.txt"));
  io::GravityStep elastic;
  elastic.plastic = false;
  c.process.push_back({"g", "", elastic});
  run(c);
  EXPECT_EQ(rows(dir.file("c.txt")).size(), 1u);
}

// J2CyclicBoundingSurface loaded beyond its strength by an elastic gravity balance (docs/deviations.md): in 1D
// compression the elastic stress has ||s|| / R = (1 - K0) sv / (2 su), sv the weight above the element's middle. At the
// switch the run names the points outside the bounding surface and their largest ratio; each starts from its deviatoric
// stress scaled back onto the surface (the mean stress kept), and the plastic balance finds the overburden again with
// the deviatoric stress at the strength: the element settles by the lost vertical stress over K. An element inside
// the surface does not move.
TEST(PurposeStages, AStressBeyondJ2sStrengthIsNamedAndBalancedAgain) {
  TempDir dir("purpose_j2");
  constexpr double su = 15.0;
  const double G = E / (2.0 * (1.0 + nu)), K = E / (3.0 * (1.0 - 2.0 * nu)), K0 = nu / (1.0 - nu);
  Model m = column(dir.file("a.txt"));
  io::J2CyclicBoundingSurfaceData clay;
  clay.G = G, clay.K = K, clay.Su = su, clay.Den = rho1, clay.h = G, clay.m = 1.0, clay.beta = 0.5;
  m.materials[0] = {1, clay, {}};
  io::GravityStep g;
  g.tolerance = 1e-9;
  m.process.push_back({"u0", "", io::UpdateMaterialStageStep{{1}, 0}});
  m.process.push_back({"g", "", g});
  femorax::exec::RunOptions o;
  o.verbose = true;
  testing::internal::CaptureStdout();
  femorax::exec::run_model(m, o);
  const std::string out = testing::internal::GetCapturedStdout();

  int outside = 0;
  double largest = 0.0, extra = 0.0, peak = 0.0, err = 0.0;
  const auto r = rows(dir.file("a.txt"));
  ASSERT_EQ(r.size(), 2u);  // the elastic and the plastic balance
  for (int k = 0; k <= nz + 1; ++k) {
    if (k > 0 && k <= nz) {  // the soil element below node k
      const double sv = grav * rho2 + grav * rho1 * (nz - k + 0.5), ratio = (1.0 - K0) * sv / (2.0 * su);
      largest = std::max(largest, ratio);
      if (ratio > 1.0) {
        outside += 8 * nx * ny;
        extra += (2.0 / 3.0) * (1.0 - K0) * sv * (1.0 - 1.0 / ratio) / K;
      }
    }
    const auto i = static_cast<std::size_t>(k) + 1;
    peak = std::max(peak, std::abs(settled(k, 0.0)));
    err = std::max({err, std::abs(r[0][i] - settled(k, 0.0)), std::abs(r[1][i] - (settled(k, 0.0) - extra))});
  }
  std::printf("[ %d of %d points outside, ||s|| / R up to %.4f; the plastic balance settles the top by %.4f of the elastic "
              "settlement more; largest error %.1e ]\n",
              outside, 8 * nx * ny * nz, largest, extra / peak, err / peak);
  EXPECT_EQ(outside, 64);
  EXPECT_LT(err, 1e-6 * peak);
  char line[160];
  std::snprintf(line, sizeof line, "material 1 (J2CyclicBoundingSurface): %d of its %d points have a stress outside", outside,
                8 * nx * ny * nz);
  EXPECT_NE(out.find(line), std::string::npos) << out;
  std::snprintf(line, sizeof line, "(the largest ||s|| / R %.4g)", largest);
  EXPECT_NE(out.find(line), std::string::npos) << out;

  // Twice the strength: every point inside, no warning, no movement at the switch.
  clay.Su = 2.0 * su;
  Model b = column(dir.file("b.txt"));
  b.materials[0] = {1, clay, {}};
  b.process = m.process;
  testing::internal::CaptureStdout();
  femorax::exec::run_model(b, o);
  EXPECT_EQ(testing::internal::GetCapturedStdout().find("outside its strength"), std::string::npos);
  const auto rb = rows(dir.file("b.txt"));
  ASSERT_EQ(rb.size(), 2u);
  for (int k = 0; k <= nz + 1; ++k) {
    const auto i = static_cast<std::size_t>(k) + 1;
    EXPECT_NEAR(rb[1][i], rb[0][i], 1e-6 * peak);
  }
}

// A construction sequence (the design's example): the column at rest, the layer activated, at rest again: the closed
// form of staged 1D compression (the layer compresses the column by q z / M from the moment it exists; its own top
// starts at zero).
TEST(PurposeStages, AConstructionSequenceSettlesAsTheClosedForm) {
  TempDir dir("purpose_construction");
  io::GravityStep g;
  g.tolerance = 1e-12;
  Model m = column(dir.file("a.txt"));
  m.process.push_back({"g1", "", g});
  m.process.push_back({"a", "", io::ActivationStep{true, "layer", {}}});
  m.process.push_back({"g2", "", g});
  run(m);
  const auto r = rows(dir.file("a.txt"));
  ASSERT_EQ(r.size(), 2u);
  const double g1 = grav * rho1, g2 = grav * rho2, H = nz, h = 1.0, q = g2 * h;
  double peak = 0.0, err = 0.0;
  for (int k = 0; k <= nz + 1; ++k) {
    const double z = k;
    const double exact = k <= nz ? -(g1 / M) * (H * z - z * z / 2.0) - (q / M) * z
                                 : -(q / M) * H - (g2 / M) * (h * h / 2.0);
    peak = std::max(peak, std::abs(exact));
    err = std::max(err, std::abs(r[1][static_cast<std::size_t>(k) + 1] - exact));
  }
  EXPECT_LT(err, 1e-9 * peak);
}

// An activation makes the stage object again (with the new masses); relaxation's reference force is kept, so the
// balance after it is measured against the column's own weight, not against the new layer's smaller imbalance alone
// (docs/design.md, "General gravity").
TEST(PurposeStages, AnActivationKeepsTheRelaxationReference) {
  TempDir dir("purpose_reference");
  io::GravityStep g;
  g.tolerance = 1e-8;
  Model m = column(dir.file("a.txt"));
  m.process.push_back({"g1", "", g});
  m.process.push_back({"a", "", io::ActivationStep{true, "layer", {}}});
  m.process.push_back({"g2", "", g});
  femorax::exec::RunOptions o;
  o.verbose = false;
  const auto rep = femorax::exec::run_model(m, o);
  std::vector<femorax::exec::StageReport> balances;
  for (const auto& st : rep.stages)
    if (st.relaxation_pseudo_steps > 0) balances.push_back(st);
  ASSERT_EQ(balances.size(), 2u);
  EXPECT_GT(balances[0].relaxation_reference, 0.0);
  EXPECT_EQ(balances[1].relaxation_reference, balances[0].relaxation_reference);
}

// A recorder file that cannot be created (here the path is a directory) stops the run with a message naming it; the
// writer thread used to go on to the mesh through a writer it never made, and the run crashed.
TEST(PurposeStages, ARecorderFileThatCannotBeCreatedStopsTheRun) {
  TempDir dir("purpose_recorder_file");
  std::filesystem::create_directories(dir.file("busy.vtkhdf"));
  io::GravityStep g;
  Model m = column(dir.file("a.txt"));
  io::VtkhdfRecorder vr;
  vr.file = dir.file("busy.vtkhdf");
  vr.responses = {"disp"};
  m.recorders.push_back({"v", vr, {}});
  m.process.push_back({"rv", "", io::RecorderStep{"v"}});
  m.process.push_back({"g1", "", g});
  io::StaticStep st;
  st.steps = 3;
  m.process.push_back({"s", "", st});
  try {
    run(m);
    FAIL() << "the run should stop";
  } catch (const io::ModelError& e) {
    EXPECT_NE(std::string(e.what()).find("busy.vtkhdf"), std::string::npos) << e.what();
  }
}

// The plastic basin of Femora's basin example, coarse (docs/design.md, "General gravity"): 8 x 8 bricks of 16 m across,
// 12 rows of 4 m in six elastic layers, a bowl of soft clay (PressureIndependMultiYield, cohesion 8 kPa) under the
// surface; sides and base fixed. After the elastic balance the clay is far beyond its strength and must flow until the
// layers carry the difference: relaxation in one piece stalls near 1e-4. A Node recorder of the surface's centre line.
Model coarse_basin(const std::string& file) {
  constexpr int n = 8, rows = 12;
  auto id = [](int i, int j, int k) { return 1 + i + 10 * j + 100 * k; };
  Model m;
  for (int k = 0; k <= rows; ++k)
    for (int j = 0; j <= n; ++j)
      for (int i = 0; i <= n; ++i) {
        const auto t = id(i, j, k);
        m.nodes.tags.push_back(t);
        m.nodes.ndf.push_back(3);
        m.nodes.coords.insert(m.nodes.coords.end(), {-64.0 + 16.0 * i, -64.0 + 16.0 * j, -48.0 + 4.0 * k});
        if (k == 0 || i == 0 || i == n || j == 0 || j == n)
          for (int d = 1; d <= 3; ++d) m.fix.node.push_back(t), m.fix.dof.push_back(d);
      }
  // Top to bottom: density, Vp, Vs of each 8 m layer (basin.py's LAYERS); the clay from Vs 150, Vp 300 m/s.
  const double layers[6][3] = {{2.14205, 669.05, 353.10}, {2.14620, 785.25, 414.40}, {2.15035, 886.05, 467.60},
                               {2.15445, 976.40, 515.30}, {2.15860, 1059.05, 558.95}, {2.16275, 1135.65, 599.40}};
  for (int l = 0; l < 6; ++l) {
    const double rho = layers[l][0], vp = layers[l][1], vs = layers[l][2];
    const double G = rho * vs * vs, poisson = (vp * vp - 2 * vs * vs) / (2 * (vp * vp - vs * vs));
    m.materials.push_back({l + 1, io::ElasticIsotropicData{2 * G * (1 + poisson), poisson, rho}, {}});
  }
  io::PressureIndependMultiYieldData clay;
  clay.rho = 1.8;
  clay.refShearModul = 1.8 * 150.0 * 150.0;
  clay.refBulkModul = 1.8 * (300.0 * 300.0 - 4.0 * 150.0 * 150.0 / 3.0);
  clay.cohesi = 8.0;
  clay.peakShearStra = 0.1;
  m.materials.push_back({7, clay, {}});
  std::vector<io::ElementGroup> groups(7);
  for (int g = 0; g < 7; ++g) {
    groups[static_cast<std::size_t>(g)].id = "g" + std::to_string(g + 1);
    groups[static_cast<std::size_t>(g)].material = g + 1;
    const double rho = g < 6 ? layers[g][0] : 1.8;
    groups[static_cast<std::size_t>(g)].body_force = {0.0, 0.0, -9.81 * rho};
  }
  std::int32_t tag = 1;
  for (int k = 0; k < rows; ++k)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        const double cx = -56.0 + 16.0 * i, cy = -56.0 + 16.0 * j, cz = -46.0 + 4.0 * k;
        const bool bowl = std::sqrt(cx * cx + cy * cy + (cz - 70.0) * (cz - 70.0)) <= 85.0;
        auto& g = groups[static_cast<std::size_t>(bowl ? 6 : (rows - 1 - k) / 2)];
        g.tags.push_back(tag++);
        g.connectivity.insert(g.connectivity.end(),
                              {id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k), id(i, j, k + 1),
                               id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)});
      }
  for (auto& g : groups)
    if (!g.tags.empty()) m.elements.push_back(g);
  io::NodeRecorder nr;
  nr.file = file;
  nr.response = io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  for (int i = 1; i < n; ++i) nr.nodes.push_back(id(i, n / 2, rows));
  nr.dofs = {1, 2, 3};
  m.recorders.push_back({"d", nr, {}});
  m.process.push_back({"r", "", io::RecorderStep{"d"}});
  return m;
}

// The largest difference between two recorder files' last rows over the first's largest value.
double last_row_difference(const std::string& a, const std::string& b) {
  const auto ra = rows(a), rb = rows(b);
  if (ra.empty() || rb.empty() || ra.back().size() != rb.back().size()) return INFINITY;
  double peak = 0.0, diff = 0.0;
  for (std::size_t c = 1; c < ra.back().size(); ++c) {
    peak = std::max(peak, std::abs(ra.back()[c]));
    diff = std::max(diff, std::abs(ra.back()[c] - rb.back()[c]));
  }
  return diff / peak;
}

// A balance that stalls down to its smallest piece adds a hint to its failure when it stalled at one point at least
// three times and never above ten times the tolerance: the model's rounding limit. The stalls are those of the bent's
// push on 0.5 m bricks at tolerance 1e-5 (its log of 2026-12-18), whose step failed at pieces of 1/256.
TEST(PurposeStages, AStallAtTheRoundingLimitSaysSo) {
  using femorax::exec::relaxation_floor_hint;
  const std::vector<std::pair<double, double>> push = {{4.259e-5, 0.25},       {1.597e-5, 0.125},
                                                       {1.413e-5, 0.0625},     {1.161e-5, 0.03125},
                                                       {1.134e-5, 0.015625},   {1.147e-5, 0.0078125},
                                                       {1.003e-5, 0.00390625}};
  const std::string hint = relaxation_floor_hint(push, 1e-5);
  EXPECT_NE(hint.find("rounding limit"), std::string::npos) << hint;
  EXPECT_NE(hint.find("stalled 7 times, at ratios from 1e-05 to 4.26e-05"), std::string::npos) << hint;
  EXPECT_NE(hint.find("from 0.25 to 0.003906"), std::string::npos) << hint;
  EXPECT_NE(hint.find("a tolerance above 4.26e-05"), std::string::npos) << hint;
  // Fewer than three stalls at the point: no hint.
  EXPECT_EQ(relaxation_floor_hint({push.end() - 2, push.end()}, 1e-5), "");
  // A balance far above the tolerance has not reached a rounding limit (the pile building's plastic stage without an
  // equilibrium stalled near 1.4e-3): no hint.
  EXPECT_EQ(relaxation_floor_hint({{1.4e-3, 0.25}, {1.5e-3, 0.125}, {1.4e-3, 0.0625}}, 1e-5), "");
  EXPECT_EQ(relaxation_floor_hint({{1.2e-5, 0.25}, {1.1e-4, 0.125}, {1.1e-5, 0.0625}}, 1e-5), "");
}

// A gravity balance that stalls (the coarse basin's clay after the switch) goes back to its start and goes on in
// pieces, and converges; its answer agrees with relaxation in 16 and 32 pieces from the start, which agree with each
// other more closely still (the answer of pieces converges as they get smaller).
TEST(PurposeStages, AStalledBalanceGoesOnInPiecesAndConverges) {
  TempDir dir("purpose_pieces_basin");
  Model a = coarse_basin(dir.file("a.txt"));
  a.process.push_back({"g", "", io::GravityStep{}});
  femorax::exec::RunOptions o;
  o.verbose = false;
  const auto rep = femorax::exec::run_model(a, o);
  std::vector<femorax::exec::StageReport> balances;
  for (const auto& st : rep.stages)
    if (st.relaxation_pseudo_steps > 0) balances.push_back(st);
  ASSERT_EQ(balances.size(), 2u);
  EXPECT_EQ(balances[0].relaxation_pieces, 1);  // the elastic balance does not stall
  EXPECT_GT(balances[1].relaxation_pieces, 1);  // the balance after the switch does
  for (const int pieces : {16, 32}) {
    Model b = coarse_basin(dir.file("b" + std::to_string(pieces) + ".txt"));
    b.process.push_back({"s1", "", relaxation("gravity g (elastic)", 1.0, 1e-5)});
    b.process.push_back({"u", "", io::UpdateMaterialStageStep{{7}, 1}});
    auto plastic = relaxation("gravity g (plastic)", 0.0, 1e-5);
    plastic.relaxation_pieces = pieces;
    b.process.push_back({"s2", "", plastic});
    run(b);
  }
  const double adaptive = last_row_difference(dir.file("b32.txt"), dir.file("a.txt"));
  const double sixteen = last_row_difference(dir.file("b32.txt"), dir.file("b16.txt"));
  std::printf("coarse basin: adaptive %.3e, 16 pieces %.3e from 32 pieces; pieces %lld, pseudo steps %lld, stability "
              "checks %lld (%lld unstable)\n",
              adaptive, sixteen, static_cast<long long>(balances[1].relaxation_pieces),
              static_cast<long long>(balances[1].relaxation_pseudo_steps),
              static_cast<long long>(balances[1].relaxation_probes),
              static_cast<long long>(balances[1].relaxation_unstable));
  EXPECT_LT(adaptive, 1e-2);
  EXPECT_LT(sixteen, adaptive);
}

// A load step relaxed in N pieces is LoadControl in N steps: piece k balances b - (1 - k/N) b0 with b0 the added load,
// that is the load at k/N of the step, and commits. On the sand column under a surface load that makes it yield, 8
// pieces give the answer of 8 relaxation load steps of 1/8 within the tolerance, much closer than one piece does.
TEST(PurposeStages, ALoadStepInPiecesIsLoadControlInAsManySteps) {
  TempDir dir("purpose_pieces_load");
  auto model = [&](const std::string& f) {
    Model m = sand_column(dir.file(f));
    m.process.push_back({"g", "", io::GravityStep{}});
    add_surface_load(m, 40.0, true);
    m.process.push_back({"p", "", io::PatternStep{5}});
    return m;
  };
  Model steps = model("steps.txt");
  auto eighth = relaxation("load", 0.125, 1e-10);
  eighth.num_steps = 8;
  steps.process.push_back({"s", "", eighth});
  run(steps);
  for (const int pieces : {8, 1}) {
    Model m = model("pieces" + std::to_string(pieces) + ".txt");
    auto load = relaxation("load", 1.0, 1e-10);
    load.relaxation_pieces = pieces;
    m.process.push_back({"s", "", load});
    run(m);
  }
  const double eight = last_row_difference(dir.file("steps.txt"), dir.file("pieces8.txt"));
  const double one = last_row_difference(dir.file("steps.txt"), dir.file("pieces1.txt"));
  std::printf("sand column: 8 pieces %.3e, one piece %.3e from 8 load steps\n", eight, one);
  EXPECT_LT(eight, 1e-7);  // the force tolerance 1e-10 seen in the displacements (2.1e-8)
  EXPECT_GT(one, 100.0 * eight);
}

// A relaxation whose mass is too light diverges: the stage notices (the unbalanced force grows tenfold), measures the
// tangent's lambda_max against what the mass holds (unstable: a mass too light is never a transient), goes back to the
// load step's start and doubles the mass until the pseudo motion settles, at the answer of the stage's own mass. The
// column has no ties, so this is the diagonal mass's path (the tie blocks': PileRunOpenSeesInterface).
TEST(PurposeStages, ADivergingRelaxationDoublesItsMass) {
  TempDir dir("purpose_diverge");
  std::vector<femorax::exec::StageReport> stages;
  for (const double f : {1.0, 0.1}) {
    Model m = column(dir.file(f == 1.0 ? "own.txt" : "light.txt"));
    auto g = relaxation("gravity", 1.0, 1e-10);
    g.relaxation_mass_factor = f;
    m.process.push_back({"g", "", g});
    femorax::exec::RunOptions o;
    o.verbose = false;
    stages.push_back(femorax::exec::run_model(m, o).stages.back());
  }
  const double diff = last_row_difference(dir.file("own.txt"), dir.file("light.txt"));
  std::printf("column: the stage's own mass %lld pseudo steps; a tenth of it doubled to %g, %lld pseudo steps, %.2e from "
              "the first\n",
              static_cast<long long>(stages[0].relaxation_pseudo_steps), stages[1].relaxation_mass_factor,
              static_cast<long long>(stages[1].relaxation_pseudo_steps), diff);
  EXPECT_EQ(stages[0].relaxation_mass_factor, 1.0);
  EXPECT_EQ(stages[0].relaxation_probes, 0);  // its own mass: the watch never trips
  EXPECT_GT(stages[1].relaxation_unstable, 0);
  EXPECT_EQ(stages[1].relaxation_probes, stages[1].relaxation_unstable);
  EXPECT_GT(stages[1].relaxation_mass_factor, 0.1);
  EXPECT_LE(stages[1].relaxation_mass_factor, 1.6);
  EXPECT_LT(diff, 1e-8);
}

// static: the loads in equal steps of pseudo-time (a Linear series: 1/4, 2/4, ... of the load), each at equilibrium,
// then held: a second static step adds nothing. Newton and dynamic relaxation.
TEST(PurposeStages, AStaticStepLoadsInEqualStepsThenHoldsTheLoads) {
  TempDir dir("purpose_static");
  for (const auto solution : {io::StaticSolution::Krylov, io::StaticSolution::Relaxation}) {
    SCOPED_TRACE(solution == io::StaticSolution::Krylov ? "Newton" : "relaxation");
    Model m = column(dir.file("a.txt"));
    for (auto& g : m.elements) g.body_force = {0.0, 0.0, 0.0};
    add_surface_load(m, 80.0, true);
    io::StaticStep s;
    s.steps = 4;
    s.solution = solution;
    m.process.push_back({"p", "", io::PatternStep{5}});
    m.process.push_back({"s", "", s});
    s.steps = 2;
    m.process.push_back({"s2", "", s});
    run(m);
    const auto r = rows(dir.file("a.txt"));
    ASSERT_EQ(r.size(), 6u);
    const double tol = solution == io::StaticSolution::Krylov ? 1e-9 : 1e-4;
    for (std::size_t n = 0; n < r.size(); ++n) {
      const double t = n < 4 ? 0.25 * static_cast<double>(n + 1) : 1.0 + 0.5 * static_cast<double>(n - 3);
      EXPECT_NEAR(r[n][0], t, 1e-12);
      const double factor = std::min(t, 1.0);  // held after the first step
      double peak = 0.0, err = 0.0;
      for (int k = 0; k <= nz + 1; ++k) {
        const double exact = -factor * 80.0 * k / M;
        peak = std::max(peak, std::abs(exact));
        err = std::max(err, std::abs(r[n][static_cast<std::size_t>(k) + 1] - exact));
      }
      EXPECT_LT(err, tol * peak) << "row " << n;
    }
  }
}

// An explicit dynamic step: ExplicitDifference in equal steps of at most 0.9 times the stable step, ending at the final
// time, the same bits as the detailed stage with that step.
TEST(PurposeStages, AnExplicitDynamicStepTakesItsStepFromTheStableStep) {
  TempDir dir("purpose_explicit");
  io::GravityStep g;
  g.tolerance = 1e-10;
  io::DynamicStep d;
  d.final_time = 0.05;
  Model a = column(dir.file("a.txt"), 20.0);
  a.process.push_back({"g", "", g});
  a.process.push_back({"p", "", io::PatternStep{5}});
  a.process.push_back({"d", "", d});
  add_surface_load(a, 40.0, false);
  femorax::exec::RunOptions o;
  o.verbose = false;
  const auto rep = femorax::exec::run_model(a, o);
  ASSERT_EQ(rep.stages.size(), 2u);
  const auto& st = rep.stages[1];
  EXPECT_LE(st.dt, 0.9 * st.critical_dt);
  EXPECT_EQ(st.steps, io::equal_steps(0.05, 0.9 * st.critical_dt, "d"));
  EXPECT_NEAR(st.dt * static_cast<double>(st.steps), 0.05, 1e-15);
  EXPECT_GT(st.dt, 0.9 * st.critical_dt * (1.0 - 1.0 / static_cast<double>(st.steps)));
  const auto r = rows(dir.file("a.txt"));
  EXPECT_NEAR(r.back()[0], 0.05, 1e-14);

  Model b = column(dir.file("b.txt"), 20.0);
  b.process.push_back({"g", "", g});
  b.process.push_back({"p", "", io::PatternStep{5}});
  io::AnalysisStep ed;
  ed.name = "dynamic d";
  ed.type = io::AnalysisType::Transient;
  ed.integrator = io::Integrator::ExplicitDifference;
  ed.algorithm = io::Algorithm::Linear;
  ed.numberer = "Plain";
  ed.system = "Diagonal";
  ed.dt = st.dt;
  ed.num_steps = static_cast<std::int32_t>(st.steps);
  b.process.push_back({"d", "", ed});
  add_surface_load(b, 40.0, false);
  run(b);
  EXPECT_EQ(text(dir.file("a.txt")), text(dir.file("b.txt")));
}

// Explicit stages lump the mass of bricks that ask for a consistent one, and implicit stages get it back: gravity, an
// explicit dynamic step, then an implicit one. Through the explicit step the consistent column records the lumped
// column's bits; in the implicit step the two differ (each its own mass).
TEST(PurposeStages, ExplicitStagesLumpAConsistentMassAndImplicitOnesKeepIt) {
  TempDir dir("purpose_explicit_mass");
  auto model = [&](const std::string& f, bool lumped) {
    Model m = column(dir.file(f), 20.0);
    for (auto& g : m.elements) g.lumped = lumped;
    io::GravityStep g;
    g.tolerance = 1e-10;
    m.process.push_back({"g", "", g});
    m.process.push_back({"p", "", io::PatternStep{5}});
    io::DynamicStep d;
    d.final_time = 0.05;
    m.process.push_back({"d", "", d});
    io::DynamicStep i;
    i.final_time = 0.1;
    i.scheme = io::DynamicScheme::Implicit;
    i.dt = 0.01;
    m.process.push_back({"i", "", i});
    add_surface_load(m, 40.0, false);
    return m;
  };
  femorax::exec::RunOptions o;
  o.verbose = false;
  const auto rc = femorax::exec::run_model(model("c.txt", false), o);
  const auto rl = femorax::exec::run_model(model("l.txt", true), o);
  EXPECT_EQ(rc.explicit_lumped_elements, nx * ny * nz + nx * ny);
  EXPECT_EQ(rl.explicit_lumped_elements, 0);
  ASSERT_EQ(rc.stages.size(), 3u);
  const auto explicit_steps = static_cast<std::size_t>(rc.stages[1].steps);
  std::ifstream fc(dir.file("c.txt")), fl(dir.file("l.txt"));
  std::vector<std::string> lc, ll;
  for (std::string line; std::getline(fc, line);) lc.push_back(line);
  for (std::string line; std::getline(fl, line);) ll.push_back(line);
  ASSERT_EQ(lc.size(), 1 + explicit_steps + 5);  // gravity, the explicit steps, five Newmark steps
  ASSERT_EQ(ll.size(), lc.size());
  for (std::size_t n = 0; n < 1 + explicit_steps; ++n) EXPECT_EQ(lc[n], ll[n]) << "row " << n;
  for (std::size_t n = 1 + explicit_steps; n < lc.size(); ++n) EXPECT_NE(lc[n], ll[n]) << "row " << n;
}

// An implicit dynamic step: Newmark (average acceleration) with Newton and the unbalance-ratio test, the same bits as
// the detailed stage, and within its tolerance of a tight NormDispIncr test.
TEST(PurposeStages, AnImplicitDynamicStepIsNewmarkWithNewton) {
  TempDir dir("purpose_implicit");
  auto model = [&](const std::string& f, const io::ProcessStep& shake) {
    Model m = column(dir.file(f), 20.0);
    for (auto& g : m.elements) g.lumped = false;  // consistent mass
    io::GravityStep g;
    g.tolerance = 1e-10;
    m.process.push_back({"g", "", g});
    m.process.push_back({"p", "", io::PatternStep{5}});
    m.process.push_back(shake);
    add_surface_load(m, 40.0, false);
    return m;
  };
  io::DynamicStep d;
  d.final_time = 0.2;
  d.scheme = io::DynamicScheme::Implicit;
  d.dt = 0.01;
  run(model("a.txt", {"d", "", d}));
  io::AnalysisStep nm = io::dynamic_stage(d, "dynamic d", 0.0, d.dt);
  run(model("b.txt", {"d", "", nm}));
  EXPECT_EQ(text(dir.file("a.txt")), text(dir.file("b.txt")));
  nm.test_type = io::TestType::NormDispIncr;
  nm.test_tol = 1e-14;
  run(model("c.txt", {"d", "", nm}));
  const auto ra = rows(dir.file("a.txt")), rc = rows(dir.file("c.txt"));
  ASSERT_EQ(ra.size(), 21u);  // gravity, then 20 steps
  ASSERT_EQ(ra.size(), rc.size());
  double peak = 0.0, err = 0.0;
  for (std::size_t n = 0; n < ra.size(); ++n)
    for (std::size_t k = 1; k < ra[n].size(); ++k) {
      peak = std::max(peak, std::abs(rc[n][k]));
      err = std::max(err, std::abs(ra[n][k] - rc[n][k]));
    }
  EXPECT_LT(err, 1e-6 * peak);
  EXPECT_NEAR(ra.back()[0], 0.2, 1e-14);
}

// When the soil stiffens during an explicit dynamic step (a sand loaded to ten times its weight over the stage: its
// moduli grow with the confinement), the stable step falls and the step follows it, keeping the safety factor; the
// stage ends at its final time.
TEST(PurposeStages, AnExplicitStepShortensWhenTheSoilStiffens) {
  TempDir dir("purpose_stiffening");
  Model m = sand_column(dir.file("a.txt"));
  m.process.push_back({"g", "", io::GravityStep{}});
  m.process.push_back({"p", "", io::PatternStep{5}});
  io::DynamicStep d;
  d.final_time = 0.2;
  m.process.push_back({"d", "", d});
  add_surface_load(m, 19.1 * (nz + 1) * 10.0, true, 1.0 / d.final_time);  // the load grows over the stage
  femorax::exec::RunOptions o;
  o.verbose = false;
  o.stable_step_check_interval = 5;
  const auto rep = femorax::exec::run_model(m, o);
  const auto& st = rep.stages.back();
  EXPECT_GT(st.dt_changes, 0);
  EXPECT_LT(st.min_dt, st.dt);
  EXPECT_LT(st.min_critical_dt, st.critical_dt);
  EXPECT_LE(st.min_dt, 0.9 * st.min_critical_dt * (1.0 + 1e-12));
  const auto r = rows(dir.file("a.txt"));
  EXPECT_NEAR(r.back()[0], 0.2, 1e-12);
  for (const auto& row : r)
    for (const double v : row) EXPECT_TRUE(std::isfinite(v));
}

}  // namespace
