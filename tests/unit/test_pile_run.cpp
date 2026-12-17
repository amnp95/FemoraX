// The pile-soil interface through the solver (docs/design.md, "Embedded piles", step 8c): a model with
// soil bricks and a pile of beam elements, its interface set up by add_pile_springs, run by run_model.
//   - a static push on the pile's head gives the host's answer for the same pieces: the beam on the
//     model's coarse bricks through the setup's spring table, (Kb + (Fc + K_b^-1)^-1)^-1 f, with Fc the
//     bricks' flexibility on the shadows.

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <tuple>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unistd.h>
#include <set>
#include <vector>

#include "compile/batches.hpp"
#include "compile/embedded_beam_interface.hpp"
#include "compile/pile_interface.hpp"
#include "compile/pile_setup.hpp"
#include "compile/pile_table.hpp"
#include "exec/explicit_analysis.hpp"
#include "exec/internal_force.hpp"
#include "exec/matrix_free_operator.hpp"
#include "exec/relax_blocks.hpp"
#include "../common/synthetic_models.hpp"
#include "exec/runtime.hpp"
#include "physics/elements/pile_spring_element.hpp"
#include "reference_data.hpp"
#include "physics/elements/std_brick.hpp"
#include "physics/materials/elastic_isotropic.hpp"

namespace {

namespace fs = std::filesystem;
using femorax::io::Model;
using femorax::compile::Point3;
using Spring = femorax::PileSpring<femorax::io::kPileSpringNodes>;

constexpr int nx = 3, ny = 3, nz = 5;
constexpr double R = 0.3, Esoil = 30.0e3, nusoil = 0.3, Ep = 30.0e6;

int sid(int i, int j, int k) { return 1 + (i * (ny + 1) + j) * (nz + 1) + k; }

// above: segments of 0.5 m standing out of the ground over the 3 m in it (then segments is 6).
Model pile_model(int segments = 6, int above = 0, double radius = R) {
  Model m;
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny; ++j)
      for (int k = 0; k <= nz; ++k) {
        m.nodes.tags.push_back(sid(i, j, k));
        m.nodes.ndf.push_back(3);
        m.nodes.coords.insert(m.nodes.coords.end(), {1.0 * i, 1.0 * j, 1.0 * k});
        if (i == 0 || i == nx || j == 0 || j == ny || k == 0)
          for (int d = 1; d <= 3; ++d) {
            m.fix.node.push_back(sid(i, j, k));
            m.fix.dof.push_back(d);
          }
      }
  m.materials.push_back({1, femorax::io::ElasticIsotropicData{Esoil, nusoil, 2.0}, {}});
  const double A = M_PI * radius * radius, I = M_PI * radius * radius * radius * radius / 4.0;
  m.materials.push_back({2, femorax::io::ElasticSection3dData{Ep, A, I, I, Ep / 2.4, 2.0 * I}, {}});
  femorax::io::ElementGroup soil;
  soil.id = "soil";
  soil.type = femorax::io::ElementType::StdBrick;
  soil.material = 1;
  soil.lumped = true;
  int tag = 1;
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k) {
        soil.tags.push_back(tag++);
        soil.connectivity.insert(soil.connectivity.end(), {sid(i, j, k), sid(i + 1, j, k), sid(i + 1, j + 1, k), sid(i, j + 1, k), sid(i, j, k + 1),
                                                           sid(i + 1, j, k + 1), sid(i + 1, j + 1, k + 1), sid(i, j + 1, k + 1)});
      }
  m.elements.push_back(soil);
  if (above > 0) segments = 6 + above;
  for (int a = 0; a <= segments; ++a) {  // from the ground surface (or above it) down to z = 2, a free tip
    m.nodes.tags.push_back(1000 + a);
    m.nodes.ndf.push_back(6);
    m.nodes.coords.insert(m.nodes.coords.end(), {1.45, 1.55, above > 0 ? 5.0 + 0.5 * above - 0.5 * a : 5.0 - 3.0 * a / segments});
  }
  femorax::io::ElementGroup beam;
  beam.id = "pile";
  beam.type = femorax::io::ElementType::DispBeamColumn;
  beam.material = 2;
  beam.beam.vecxz = {1.0, 0.0, 0.0};
  beam.beam.points = 3;
  femorax::io::PileInterface face;
  face.radius = radius;
  for (int s = 0; s < segments; ++s) {
    beam.tags.push_back(500 + s);
    beam.connectivity.insert(beam.connectivity.end(), {1000 + s, 1001 + s});
    face.elements.push_back(500 + s);
  }
  m.elements.push_back(beam);
  m.pile_interfaces.push_back(face);
  return m;
}

// The pile's Euler-Bernoulli stiffness in global DOFs (a dispBeamColumn of an elastic section is exact).
Eigen::MatrixXd beam_stiffness(const std::vector<Point3>& pile) {
  const double A = M_PI * R * R, I = M_PI * R * R * R * R / 4.0, EA = Ep * A, EI = Ep * I, GJ = Ep / 2.4 * 2.0 * I;
  double e[3][3];
  femorax::compile::pile_frame(pile.front(), pile.back(), e);
  Eigen::MatrixXd Rm = Eigen::MatrixXd::Zero(12, 12);
  for (int blk = 0; blk < 4; ++blk)
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) Rm(3 * blk + i, 3 * blk + j) = e[i][j];
  const auto n = static_cast<Eigen::Index>(6 * pile.size());
  Eigen::MatrixXd K = Eigen::MatrixXd::Zero(n, n);
  for (std::size_t sg = 0; sg + 1 < pile.size(); ++sg) {
    const double h = std::abs(pile[sg + 1][2] - pile[sg][2]);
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
    K.block(static_cast<Eigen::Index>(6 * sg), static_cast<Eigen::Index>(6 * sg), 12, 12) += Rm.transpose() * k * Rm;
  }
  return K;
}

// The spring's elastic table K_b as the setup made it, from the group's bytes (size class NN).
template <int NN>
Eigen::MatrixXd table_of(const femorax::io::ElementGroup& g, int expect_nodes) {
  using S = femorax::PileSpring<NN>;
  typename S::Params sp;
  EXPECT_EQ(g.pile_class, NN);
  EXPECT_EQ(g.element_params.size(), sizeof(sp));
  std::memcpy(&sp, g.element_params.data(), sizeof(sp));
  EXPECT_EQ(sp.n, expect_nodes);
  const auto n = static_cast<Eigen::Index>(6 * expect_nodes);
  Eigen::MatrixXd Kt(n, n);
  std::vector<double> d(static_cast<std::size_t>(n)), w(static_cast<std::size_t>(S::NDOF)), col(static_cast<std::size_t>(n));
  for (Eigen::Index j = 0; j < n; ++j) {
    std::fill(d.begin(), d.end(), 0.0);
    d[static_cast<std::size_t>(j)] = 1.0;
    S::apply_table(sp, d.data(), w.data(), col.data());
    for (Eigen::Index i = 0; i < n; ++i) Kt(i, j) = col[static_cast<std::size_t>(i)];
  }
  return Kt;
}

TEST(PileRun, AStaticPushOnThePilesHeadGivesTheHostsAnswer) {
  for (const int segments : {6}) {
  Model m = pile_model(segments);
  const Model plain = m;  // before the setup: for the host's coarse flexibility
  const auto piles = femorax::compile::add_pile_springs(m);
  ASSERT_EQ(piles.size(), 1u);
  const auto& pile = piles[0];
  const auto n = static_cast<Eigen::Index>(6 * pile.nodes.size());
  // The spring's table as the setup made it.
  const auto& g = m.elements.back();
  ASSERT_EQ(g.type, femorax::io::ElementType::PileSpring);
  const int nn = segments + 1;
  const Eigen::MatrixXd Kt = nn <= 16 ? table_of<16>(g, nn) : table_of<32>(g, nn);
  // The model's bricks' flexibility on the shadows (every brick, the fixed nodes held).
  std::vector<std::array<double, 3>> x;
  for (std::size_t i = 0; i < plain.nodes.tags.size(); ++i) x.push_back({plain.nodes.coords[3 * i], plain.nodes.coords[3 * i + 1], plain.nodes.coords[3 * i + 2]});
  std::vector<femorax::compile::BrickNodes> bricks;
  std::vector<femorax::compile::Brick8> geo;
  const auto& soil = plain.elements[0];
  for (std::size_t e = 0; e < soil.tags.size(); ++e) {
    femorax::compile::BrickNodes b{};
    femorax::compile::Brick8 bx{};
    for (std::size_t a = 0; a < 8; ++a) {
      b[a] = soil.connectivity[8 * e + a] - 1;  // node tags 1.. are indices 0..
      bx[a] = x[static_cast<std::size_t>(b[a])];
    }
    bricks.push_back(b);
    geo.push_back(bx);
  }
  auto pts = femorax::compile::pile_surface_points(pile.x, R, 12, 3);
  femorax::compile::locate_surface_points(femorax::compile::BrickSearch(geo), pts);
  std::vector<std::int32_t> all(bricks.size()), held;
  for (std::size_t b = 0; b < all.size(); ++b) all[b] = static_cast<std::int32_t>(b);
  for (std::size_t r = 0; r < plain.fix.node.size(); r += 3) held.push_back(plain.fix.node[r] - 1);
  const std::vector<double> E(bricks.size(), Esoil), nu(bricks.size(), nusoil);
  const auto fc = femorax::compile::pile_coarse_flexibility(x, bricks, all, E, nu, held, femorax::compile::pile_shadows(pile.x, R, pts, bricks),
                                                            pile.nodes.size());
  const Eigen::MatrixXd Fc = Eigen::Map<const Eigen::MatrixXd>(fc.data(), n, n);
  const Eigen::MatrixXd Kb = beam_stiffness(pile.x);
  const double H = 10.0;
  Eigen::VectorXd f = Eigen::VectorXd::Zero(n);
  f(0) = H;
  const Eigen::VectorXd host = (Kb + (Fc + Kt.inverse()).inverse()).ldlt().solve(f);

  // The run: one LoadControl step with the head force.
  m.simple_series.push_back({5, true, 1.0, {}});
  femorax::io::PlainPattern pl;
  pl.tag = 9;
  pl.series = 5;
  pl.node = {1000};
  pl.dof = {1};
  pl.value = {H};
  m.plain_patterns.push_back(pl);
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_pile_run_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  femorax::io::NodeRecorder nr;
  nr.file = (dir / "head.txt").string();
  nr.response = femorax::io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  nr.nodes = {1000};
  nr.dofs = {1, 2, 3, 4, 5, 6};
  m.recorders.push_back({"d", nr, {}});
  m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
  m.process.push_back({"1", "", femorax::io::PatternStep{9}});
  femorax::io::AnalysisStep st;
  st.name = "push";
  st.type = femorax::io::AnalysisType::Static;
  st.num_steps = 1;
  st.integrator = femorax::io::Integrator::LoadControl;
  st.load_increment = 1.0;
  st.algorithm = femorax::io::Algorithm::Newton;
  st.numberer = "Plain";
  st.system = "BandGeneral";
  st.test_type = femorax::io::TestType::NormDispIncr;
  st.test_tol = 1e-14;
  st.test_max_iter = 10;
  st.solver_max_iterations = 20000;  // a static stage with Jacobi: the small-model direct solver's case
  m.process.push_back({"2", "", st});
  femorax::exec::RunOptions o;
  o.pile_spring = true;  // the hidden spring (a developer option)
  o.verbose = false;
  femorax::exec::run_model(m, o);
  std::ifstream in(nr.file);
  std::vector<double> row;
  for (std::string line; std::getline(in, line);) {
    std::istringstream ss(line);
    std::vector<double> r;
    for (double v; ss >> v;) r.push_back(v);
    if (!r.empty()) row = r;
  }
  ASSERT_EQ(row.size(), 7u);
  std::printf("[pile run] %d segments: head sideways: run %.6e, host %.6e (%.3e); rotation run %.6e host %.6e\n", segments, row[1], host(0),
              std::abs(row[1] - host(0)) / std::abs(host(0)), row[5], host(4));
  EXPECT_NEAR(row[1], host(0), 1e-8 * std::abs(host(0)));
  EXPECT_NEAR(row[5], host(4), 1e-8 * std::abs(host(4)) + 1e-14);
  }
}

// An explicit run: the same model with masses (the soil's density, the pile's 2.5 t/m3), strong
// mass-proportional damping and a constant head force, stepped with CentralDifference: it settles
// at the static answer of the run above (the spring's force in the explicit kernels, the stable step
// with the spring accepted).
TEST(PileRun, AnExplicitRunSettlesAtTheStaticAnswer) {
  const double H = 10.0;
  auto setup = [&](bool explicit_stage, const std::string& file) {
    Model m = pile_model();
    m.elements[1].beam.density = 2.5;
    femorax::compile::add_pile_springs(m);
    femorax::io::RayleighRegion reg;
    reg.id = "all";
    reg.alphaM = 40.0;
    for (const auto& g : m.elements)
      for (const auto t : g.tags) reg.elements.push_back(t);
    m.rayleigh.push_back(reg);
    m.simple_series.push_back({5, explicit_stage ? false : true, 1.0, {}});  // Constant / Linear
    femorax::io::PlainPattern pl;
    pl.tag = 9;
    pl.series = 5;
    pl.node = {1000};
    pl.dof = {1};
    pl.value = {H};
    m.plain_patterns.push_back(pl);
    femorax::io::NodeRecorder nr;
    nr.file = file;
    nr.response = femorax::io::NodeResponse::Disp;
    nr.time = true;
    nr.precision = 17;
    nr.nodes = {1000};
    nr.dofs = {1, 2, 3, 4, 5, 6};
    m.recorders.push_back({"d", nr, {}});
    m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
    m.process.push_back({"1", "", femorax::io::PatternStep{9}});
    femorax::io::AnalysisStep st;
    st.name = explicit_stage ? "shake" : "push";
    st.numberer = "Plain";
    st.system = "BandGeneral";
    if (explicit_stage) {
      st.type = femorax::io::AnalysisType::Transient;
      st.integrator = femorax::io::Integrator::CentralDifference;
      st.dt = 2.0e-5;
      st.num_steps = 60000;
    } else {
      st.type = femorax::io::AnalysisType::Static;
      st.num_steps = 1;
      st.integrator = femorax::io::Integrator::LoadControl;
      st.load_increment = 1.0;
      st.algorithm = femorax::io::Algorithm::Newton;
      st.test_type = femorax::io::TestType::NormDispIncr;
      st.test_tol = 1e-14;
      st.test_max_iter = 10;
      st.solver_max_iterations = 20000;
    }
    m.process.push_back({"2", "", st});
    return m;
  };
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_pile_run_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const auto last_row = [](const std::string& file) {
    std::ifstream in(file);
    std::vector<double> row;
    for (std::string line; std::getline(in, line);) {
      std::istringstream ss(line);
      std::vector<double> r;
      for (double v; ss >> v;) r.push_back(v);
      if (!r.empty()) row = r;
    }
    return row;
  };
  femorax::exec::RunOptions o;
  o.pile_spring = true;  // the hidden spring (a developer option)
  o.verbose = false;
  const std::string fs_ = (dir / "static.txt").string(), fe_ = (dir / "explicit.txt").string();
  femorax::exec::run_model(setup(false, fs_), o);
  femorax::exec::run_model(setup(true, fe_), o);
  const auto rs = last_row(fs_), re = last_row(fe_);
  ASSERT_EQ(rs.size(), 7u);
  ASSERT_EQ(re.size(), 7u);
  std::printf("[pile run] explicit after %.2f s: head %.6e against the static %.6e (%.2e); rotation %.6e against %.6e\n", re[0], re[1], rs[1],
              std::abs(re[1] - rs[1]) / std::abs(rs[1]), re[5], rs[5]);
  EXPECT_NEAR(re[1], rs[1], 1e-4 * std::abs(rs[1]));
  EXPECT_NEAR(re[5], rs[5], 1e-4 * std::abs(rs[5]));
}

// Yielding clay around the pile (PressureIndependMultiYield, cohesion 30 kPa, G 11.5 MPa as the elastic
// runs): the setup fits the sliders to slices of that soil; a head force in six LoadControl steps to
// 150 kN through run_model, against the same model with ElasticIsotropic soil of the same moduli. At
// small loads both agree; at 150 kN the soil (bricks and sliders) yields and the head moves further.
// Without the switch to the plastic stage both stay elastic: the elastic run (the sliders follow the stage).
// For orientation: PileYield's host model (a pile at the centre of the same block) gave 3.93 mm at
// 150 kN with a beam tied to the refined yielding block, 3.68 mm with the sliders.
TEST(PileRun, YieldingClayAroundThePileSoftensTheHead) {
  const double G = Esoil / (2.0 * (1.0 + nusoil)), K = Esoil / (3.0 * (1.0 - 2.0 * nusoil));
  auto setup = [&](bool yielding, const std::string& file, bool plastic = true) {
    Model m = pile_model();
    if (yielding) {
      femorax::io::PressureIndependMultiYieldData d;
      d.rho = 2.0;
      d.refShearModul = G;
      d.refBulkModul = K;
      d.cohesi = 30.0;
      d.peakShearStra = 0.1;
      d.frictionAng = 0.0;
      d.noYieldSurf = 20;
      m.materials[0].data = d;
    }
    const auto piles = femorax::compile::add_pile_springs(m);
    Spring::Params sp;
    std::memcpy(&sp, m.elements.back().element_params.data(), sizeof(sp));
    EXPECT_EQ(sp.sliders, 0);  // on with the plastic stage
    EXPECT_EQ(sp.slider_material[0], yielding ? 0 : -1);
    m.simple_series.push_back({5, true, 1.0, {}});
    femorax::io::PlainPattern pl;
    pl.tag = 9;
    pl.series = 5;
    pl.node = {1000};
    pl.dof = {1};
    pl.value = {150.0};
    m.plain_patterns.push_back(pl);
    femorax::io::NodeRecorder nr;
    nr.file = file;
    nr.response = femorax::io::NodeResponse::Disp;
    nr.time = true;
    nr.precision = 17;
    nr.nodes = {1000};
    nr.dofs = {1, 2, 3, 4, 5, 6};
    m.recorders.push_back({"d", nr, {}});
    m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
    if (yielding && plastic) m.process.push_back({"s", "", femorax::io::UpdateMaterialStageStep{{1}, 1}});
    m.process.push_back({"1", "", femorax::io::PatternStep{9}});
    femorax::io::AnalysisStep st;
    st.name = "push";
    st.type = femorax::io::AnalysisType::Static;
    st.num_steps = 6;
    st.integrator = femorax::io::Integrator::LoadControl;
    st.load_increment = 1.0 / 6.0;
    st.algorithm = femorax::io::Algorithm::Newton;
    st.numberer = "Plain";
    st.system = "BandGeneral";
    st.test_type = femorax::io::TestType::NormDispIncr;
    st.test_tol = 1e-10;
    st.test_max_iter = 40;
    st.solver_max_iterations = 20000;
    m.process.push_back({"2", "", st});
    return m;
  };
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_pile_run_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const auto rows_of = [](const std::string& file) {
    std::ifstream in(file);
    std::vector<std::vector<double>> rows;
    for (std::string line; std::getline(in, line);) {
      std::istringstream ss(line);
      std::vector<double> r;
      for (double v; ss >> v;) r.push_back(v);
      if (!r.empty()) rows.push_back(r);
    }
    return rows;
  };
  femorax::exec::RunOptions o;
  o.pile_spring = true;  // the hidden spring (a developer option)
  o.verbose = false;
  const std::string fe_ = (dir / "elastic.txt").string(), fy_ = (dir / "yielding.txt").string();
  femorax::exec::run_model(setup(false, fe_), o);
  femorax::exec::run_model(setup(true, fy_), o);
  const std::string f0_ = (dir / "elastic_stage.txt").string();
  femorax::exec::run_model(setup(true, f0_, false), o);
  const auto re = rows_of(fe_), ry = rows_of(fy_), r0 = rows_of(f0_);
  ASSERT_EQ(r0.size(), 6u);
  // Without the switch to the plastic stage the soil and the sliders stay elastic: the elastic run.
  for (std::size_t k = 0; k < r0.size(); ++k) EXPECT_NEAR(r0[k][1], re[k][1], 1e-9 * std::abs(re[k][1]));
  ASSERT_EQ(re.size(), 6u);
  ASSERT_EQ(ry.size(), 6u);
  for (std::size_t k = 0; k < 6; ++k)
    std::printf("[pile run] %5.0f kN: head %.4f mm with yielding clay, %.4f mm elastic (ratio %.3f)\n", 25.0 * static_cast<double>(k + 1),
                1e3 * ry[k][1], 1e3 * re[k][1], ry[k][1] / re[k][1]);
  EXPECT_LT(ry[0][1] / re[0][1], 1.25);
  EXPECT_GT(ry[5][1] / re[5][1], 1.3);
  for (std::size_t k = 1; k < 6; ++k) EXPECT_GE(ry[k][1] / re[k][1], ry[k - 1][1] / re[k - 1][1] - 1e-9);
}

// Implicit dynamics (step 8e): Newmark with Newton (the spring's tangent in the matrix-free operator)
// against CentralDifference at a fifth of its step, a sudden head force of 100 kN with light
// mass-proportional damping over 0.1 s, elastic and yielding clay (the sliders' tangent in Newton):
// the two head histories agree within the schemes' time-discretization error.
TEST(PileRun, NewmarkFollowsCentralDifference) {
  const double G = Esoil / (2.0 * (1.0 + nusoil)), K = Esoil / (3.0 * (1.0 - 2.0 * nusoil));
  for (const bool yielding : {false, true}) {
    auto setup = [&](bool explicit_stage, const std::string& file) {
      Model m = pile_model();
      m.elements[1].beam.density = 2.5;
      if (yielding) {
        femorax::io::PressureIndependMultiYieldData d;
        d.rho = 2.0;
        d.refShearModul = G;
        d.refBulkModul = K;
        d.cohesi = 30.0;
        d.peakShearStra = 0.1;
        d.noYieldSurf = 20;
        m.materials[0].data = d;
      }
      femorax::compile::add_pile_springs(m);
      femorax::io::RayleighRegion reg;
      reg.id = "all";
      reg.alphaM = 5.0;
      for (const auto& g : m.elements)
        for (const auto t : g.tags) reg.elements.push_back(t);
      m.rayleigh.push_back(reg);
      m.simple_series.push_back({5, false, 1.0, {}});
      femorax::io::PlainPattern pl;
      pl.tag = 9;
      pl.series = 5;
      pl.node = {1000};
      pl.dof = {1};
      pl.value = {100.0};
      m.plain_patterns.push_back(pl);
      femorax::io::NodeRecorder nr;
      nr.file = file;
      nr.response = femorax::io::NodeResponse::Disp;
      nr.time = true;
      nr.precision = 17;
      nr.nodes = {1000};
      nr.dofs = {1, 2, 3, 4, 5, 6};
      m.recorders.push_back({"d", nr, {}});
      m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
      if (yielding) m.process.push_back({"s", "", femorax::io::UpdateMaterialStageStep{{1}, 1}});
      m.process.push_back({"1", "", femorax::io::PatternStep{9}});
      femorax::io::AnalysisStep st;
      st.name = "shake";
      st.type = femorax::io::AnalysisType::Transient;
      st.numberer = "Plain";
      st.system = "BandGeneral";
      if (explicit_stage) {
        st.integrator = femorax::io::Integrator::CentralDifference;
        st.dt = 2.0e-5;
        st.num_steps = 5000;
      } else {
        st.integrator = femorax::io::Integrator::Newmark;
        st.gamma = 0.5;
        st.beta = 0.25;
        st.dt = 1.0e-4;
        st.num_steps = 1000;
        st.algorithm = femorax::io::Algorithm::Newton;
        st.test_type = femorax::io::TestType::NormDispIncr;
        st.test_tol = 1e-12;
        st.test_max_iter = 40;
        st.solver_max_iterations = 20000;
      }
      m.process.push_back({"2", "", st});
      return m;
    };
    const fs::path dir = fs::temp_directory_path() / ("femorax_test_pile_run_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const auto rows_of = [](const std::string& file) {
      std::ifstream in(file);
      std::vector<std::vector<double>> rows;
      for (std::string line; std::getline(in, line);) {
        std::istringstream ss(line);
        std::vector<double> r;
        for (double v; ss >> v;) r.push_back(v);
        if (!r.empty()) rows.push_back(r);
      }
      return rows;
    };
    femorax::exec::RunOptions o;
    o.pile_spring = true;  // the hidden spring (a developer option)
    o.verbose = false;
    const std::string fi = (dir / "newmark.txt").string(), fx = (dir / "central.txt").string();
    femorax::exec::run_model(setup(false, fi), o);
    femorax::exec::run_model(setup(true, fx), o);
    const auto ri = rows_of(fi), rx = rows_of(fx);
    ASSERT_EQ(ri.size(), 1000u);
    ASSERT_EQ(rx.size(), 5000u);
    double peak = 0.0, diff = 0.0;
    for (std::size_t k = 0; k < ri.size(); ++k) {
      const auto& a = ri[k];
      const auto& b = rx[5 * k + 4];
      ASSERT_NEAR(a[0], b[0], 1e-9);
      peak = std::max(peak, std::abs(a[1]));
      diff = std::max(diff, std::abs(a[1] - b[1]));
    }
    std::printf("[pile run] %s clay: Newmark against CentralDifference over 0.1 s: %.2e of the peak head displacement %.4f mm\n",
                yielding ? "yielding" : "elastic", diff / peak, 1e3 * peak);
    EXPECT_LT(diff / peak, 3e-2);  // halving both steps: 1.97e-2 -> 7.95e-3 over 0.2 s (elastic)
  }
}

// The size classes: a pile of 0.5 m segments standing 7 m (21 nodes) or 15 m (37 nodes) out of the
// ground over its 3 m in it takes the class 32 or 64: its group holds the class, its connectivity twice
// the class's nodes, its parameters the setup's table (positive definite), and the compile step builds
// its batch. (Piles of short segments cost the setup a lot: a 3 m pile of 20 segments, small bricks of
// 0.15 m along it, took more than 15 minutes; docs/handoff.md.)
TEST(PileRun, LongerPilesTakeTheLargerSizeClasses) {
  for (const int above : {14, 30}) {
    Model m = pile_model(6, above);
    femorax::compile::add_pile_springs(m);
    const auto& g = m.elements.back();
    ASSERT_EQ(g.type, femorax::io::ElementType::PileSpring);
    const int nn = 7 + above, cls = above == 14 ? 32 : 64;
    EXPECT_EQ(g.pile_class, cls);
    EXPECT_EQ(g.connectivity.size(), static_cast<std::size_t>(2 * cls));
    EXPECT_EQ(femorax::io::node_count(g), 2 * cls);
    const Eigen::MatrixXd Kt = cls == 32 ? table_of<32>(g, nn) : table_of<64>(g, nn);
    EXPECT_LT((Kt - Kt.transpose()).norm(), 1e-9 * Kt.norm());
    // The nodes above the ground have no spring; the 7 in the ground do.
    EXPECT_EQ(Kt.topRows(6 * above).norm(), 0.0);
    EXPECT_GT(Kt.bottomRightCorner(42, 42).ldlt().vectorD().minCoeff(), 0.0);
    const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
    std::size_t springs = 0;
    for (const auto& b : c.batches) springs += b.nnode == 2 * cls ? static_cast<std::size_t>(b.count) : 0u;
    EXPECT_EQ(springs, 1u);
  }
}

// Two piles of one interface 3 diameters apart in x, in yielding clay: the setup softens each pile's
// sliders by the neighbour factor (in line along x, cos^2 = 1; none along y; the node's chain in the
// lateral plane takes the mean of the two). The same piles in two interfaces get no factor and a warning instead. A synthetic
// neighbour table (factor 2 up to 4 D, 1 at 6 D) keeps the test fast.
Model two_piles(bool one_interface) {
  Model m = pile_model();
  const double G = Esoil / (2.0 * (1.0 + nusoil)), K = Esoil / (3.0 * (1.0 - 2.0 * nusoil));
  femorax::io::PressureIndependMultiYieldData d;
  d.rho = 2.0;
  d.refShearModul = G;
  d.refBulkModul = K;
  d.cohesi = 30.0;
  d.peakShearStra = 0.1;
  d.noYieldSurf = 20;
  m.materials[0].data = d;
  // Move the first pile to x = 0.6 and add a second at x = 2.4 (y as the first).
  for (std::size_t i = 0; i < m.nodes.tags.size(); ++i)
    if (m.nodes.tags[i] >= 1000) m.nodes.coords[3 * i] = 0.6;
  auto& beam = m.elements[1];
  femorax::io::PileInterface second;
  second.radius = R;
  for (int a = 0; a <= 6; ++a) {
    m.nodes.tags.push_back(2000 + a);
    m.nodes.ndf.push_back(6);
    m.nodes.coords.insert(m.nodes.coords.end(), {2.4, 1.55, 5.0 - 0.5 * a});
  }
  for (int sg = 0; sg < 6; ++sg) {
    beam.tags.push_back(600 + sg);
    beam.connectivity.insert(beam.connectivity.end(), {2000 + sg, 2001 + sg});
    (one_interface ? m.pile_interfaces[0] : second).elements.push_back(600 + sg);
  }
  if (!one_interface) m.pile_interfaces.push_back(second);
  return m;
}

TEST(PileRun, NeighboursInLineSoftenEachOthersSliders) {
  femorax::compile::PileNeighbourTable table;
  table.spacing = {2.0, 4.0, 6.0};
  table.force = {1.0, 30.0};
  table.factor = {2.0, 2.0, 2.0, 2.0, 1.0, 1.0};
  femorax::compile::PileSetupOptions opt;
  opt.neighbour_table = &table;
  // The total compliance of a pile node's chains along x and y, for the pile from node 1000.
  const auto compliance = [&](bool one_interface, std::vector<std::string>& warnings) {
    Model m = two_piles(one_interface);
    const auto piles = femorax::compile::add_pile_springs(m, opt);
    EXPECT_EQ(piles.size(), 2u);
    for (const auto& p : piles)
      for (const auto& w : p.warnings) warnings.push_back(w);
    std::array<double, 2> c{};  // x, y, summed over the nodes
    for (const auto& g : m.elements) {
      if (g.type != femorax::io::ElementType::PileSpring || g.connectivity.front() != 1000) continue;
      Spring::Params sp;
      std::memcpy(&sp, g.element_params.data(), sizeof(sp));
      for (int a = 0; a < sp.n; ++a)
        for (int dd = 0; dd < 2; ++dd) {
          const int axis = std::abs(sp.e[dd + 1][0]) > 0.5 ? 0 : 1;
          for (const double v : sp.chain[2 * a + dd].c) c[static_cast<std::size_t>(axis)] += v;
        }
    }
    return c;
  };
  std::vector<std::string> w_one, w_two;
  const auto one = compliance(true, w_one), two = compliance(false, w_two);
  std::printf("[pile run] neighbours: chain compliance along x %.4e (one interface) / %.4e (two), along y %.4e / %.4e\n", one[0], two[0], one[1],
              two[1]);
  // One chain in the lateral plane per node: the neighbour factor of the two axes averaged (in line 2,
  // side by side 1), so both axes soften alike.
  EXPECT_NEAR(one[0], one[1], 1e-9 * one[0]);
  EXPECT_GT(one[0], 1.2 * two[0]);
  EXPECT_TRUE(w_one.empty());
  ASSERT_FALSE(w_two.empty());
  EXPECT_NE(w_two.front().find("do not soften each other"), std::string::npos);
}

// The node-spacing rule as a warning: the test pile (0.5 m nodes, a quarter of its active length is
// 1.08 m) gets none; a pile 100 times softer (active length 1.16 m) gets one.
TEST(PileRun, ANodeSpacingOutsideTheRuleIsWarned) {
  for (const bool soft : {false, true}) {
    Model m = pile_model();
    auto& sec = std::get<femorax::io::ElasticSection3dData>(m.materials[1].data);
    if (soft) {
      sec.E /= 100.0;
      sec.G /= 100.0;
    }
    const auto piles = femorax::compile::add_pile_springs(m);
    ASSERT_EQ(piles.size(), 1u);
    if (soft) {
      ASSERT_EQ(piles[0].warnings.size(), 1u);
      std::printf("[pile run] %s\n", piles[0].warnings[0].c_str());
      EXPECT_NE(piles[0].warnings[0].find("active length"), std::string::npos);
    } else {
      EXPECT_TRUE(piles[0].warnings.empty());
    }
  }
}

// Step 11, reuse: in a 9 x 3 x 5 grid two piles at x = 2.45 and 5.45 (the same position in their brick
// columns, their patches away from the sides) are translated copies: the second pile reuses the first's
// patch problem (its spring is the first's bit for bit), and its table equals, to rounding, the table of the
// same pile set up alone.
Model wide_grid(const std::vector<double>& pile_x) {
  const int wx = 9, wy = 3, wz = 5;
  const auto id = [&](int i, int j, int k) { return 1 + (i * (wy + 1) + j) * (wz + 1) + k; };
  Model m;
  for (int i = 0; i <= wx; ++i)
    for (int j = 0; j <= wy; ++j)
      for (int k = 0; k <= wz; ++k) {
        m.nodes.tags.push_back(id(i, j, k));
        m.nodes.ndf.push_back(3);
        m.nodes.coords.insert(m.nodes.coords.end(), {1.0 * i, 1.0 * j, 1.0 * k});
        if (i == 0 || i == wx || j == 0 || j == wy || k == 0)
          for (int d = 1; d <= 3; ++d) {
            m.fix.node.push_back(id(i, j, k));
            m.fix.dof.push_back(d);
          }
      }
  m.materials.push_back({1, femorax::io::ElasticIsotropicData{Esoil, nusoil, 2.0}, {}});
  const double A = M_PI * R * R, I = M_PI * R * R * R * R / 4.0;
  m.materials.push_back({2, femorax::io::ElasticSection3dData{Ep, A, I, I, Ep / 2.4, 2.0 * I}, {}});
  femorax::io::ElementGroup soil;
  soil.id = "soil";
  soil.type = femorax::io::ElementType::StdBrick;
  soil.material = 1;
  soil.lumped = true;
  int tag = 1;
  for (int i = 0; i < wx; ++i)
    for (int j = 0; j < wy; ++j)
      for (int k = 0; k < wz; ++k) {
        soil.tags.push_back(tag++);
        soil.connectivity.insert(soil.connectivity.end(), {id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k), id(i, j, k + 1),
                                                           id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)});
      }
  m.elements.push_back(soil);
  femorax::io::ElementGroup beam;
  beam.id = "piles";
  beam.type = femorax::io::ElementType::DispBeamColumn;
  beam.material = 2;
  beam.beam.vecxz = {1.0, 0.0, 0.0};
  beam.beam.points = 3;
  femorax::io::PileInterface face;
  face.radius = R;
  for (std::size_t p = 0; p < pile_x.size(); ++p) {
    const int nbase = 1000 * static_cast<int>(p + 1), ebase = 500 + 100 * static_cast<int>(p);
    for (int a = 0; a <= 6; ++a) {
      m.nodes.tags.push_back(nbase + a);
      m.nodes.ndf.push_back(6);
      m.nodes.coords.insert(m.nodes.coords.end(), {pile_x[p], 1.55, 5.0 - 0.5 * a});
    }
    for (int sg = 0; sg < 6; ++sg) {
      beam.tags.push_back(ebase + sg);
      beam.connectivity.insert(beam.connectivity.end(), {nbase + sg, nbase + sg + 1});
      face.elements.push_back(ebase + sg);
    }
  }
  m.elements.push_back(beam);
  m.pile_interfaces.push_back(face);
  return m;
}

TEST(PileRun, ATranslatedPileReusesThePatchProblem) {
  Model both = wide_grid({2.45, 5.45}), alone = wide_grid({5.45});
  const auto pb = femorax::compile::add_pile_springs(both);
  const auto pa = femorax::compile::add_pile_springs(alone);
  ASSERT_EQ(pb.size(), 2u);
  ASSERT_EQ(pa.size(), 1u);
  EXPECT_FALSE(pb[0].table_reused);
  EXPECT_TRUE(pb[1].table_reused);
  EXPECT_FALSE(pa[0].table_reused);
  const auto params_of = [](const Model& m, std::int32_t head) {
    for (const auto& g : m.elements)
      if (g.type == femorax::io::ElementType::PileSpring && g.connectivity.front() == head) return g.element_params;
    return std::vector<unsigned char>{};
  };
  const auto second = params_of(both, 2000), first = params_of(both, 1000);
  ASSERT_FALSE(second.empty());
  EXPECT_TRUE(first == second);  // the two copies have one spring, bit for bit
  // The same pile solved on its own (in other absolute coordinates): the same table to rounding.
  const auto spring_of = [](const Model& m, std::int32_t head) {
    for (const auto& g : m.elements)
      if (g.type == femorax::io::ElementType::PileSpring && g.connectivity.front() == head) return table_of<16>(g, 7);
    return Eigen::MatrixXd();
  };
  const Eigen::MatrixXd Kr = spring_of(both, 2000), Ks = spring_of(alone, 1000);
  ASSERT_EQ(Kr.rows(), 42);
  ASSERT_EQ(Ks.rows(), 42);
  std::printf("[pile run] reuse: the reused table against the pile set up alone: %.2e of its largest entry\n",
              (Kr - Ks).cwiseAbs().maxCoeff() / Ks.cwiseAbs().maxCoeff());
  EXPECT_LT((Kr - Ks).cwiseAbs().maxCoeff(), 1e-9 * Ks.cwiseAbs().maxCoeff());
}

// The larger size classes through the solver: the 7-node pile set up in the classes 16, 32 and 64 (the
// unused nodes padded), the static push of the first test: the same head displacement and rotation.
TEST(PileRun, EverySizeClassGivesTheSameRun) {
  std::array<std::array<double, 2>, 3> head{};
  const int classes[3] = {16, 32, 64};
  for (int c = 0; c < 3; ++c) {
    Model m = pile_model();
    femorax::compile::PileSetupOptions opt;
    opt.min_class = classes[c];
    femorax::compile::add_pile_springs(m, opt);
    EXPECT_EQ(m.elements.back().pile_class, classes[c]);
    m.simple_series.push_back({5, true, 1.0, {}});
    femorax::io::PlainPattern pl;
    pl.tag = 9;
    pl.series = 5;
    pl.node = {1000};
    pl.dof = {1};
    pl.value = {10.0};
    m.plain_patterns.push_back(pl);
    const fs::path dir = fs::temp_directory_path() / ("femorax_test_pile_run_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    femorax::io::NodeRecorder nr;
    nr.file = (dir / ("class" + std::to_string(classes[c]) + ".txt")).string();
    nr.response = femorax::io::NodeResponse::Disp;
    nr.time = true;
    nr.precision = 17;
    nr.nodes = {1000};
    nr.dofs = {1, 5};
    m.recorders.push_back({"d", nr, {}});
    m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
    m.process.push_back({"1", "", femorax::io::PatternStep{9}});
    femorax::io::AnalysisStep st;
    st.name = "push";
    st.type = femorax::io::AnalysisType::Static;
    st.num_steps = 1;
    st.integrator = femorax::io::Integrator::LoadControl;
    st.load_increment = 1.0;
    st.algorithm = femorax::io::Algorithm::Newton;
    st.numberer = "Plain";
    st.system = "BandGeneral";
    st.test_type = femorax::io::TestType::NormDispIncr;
    st.test_tol = 1e-14;
    st.test_max_iter = 10;
    st.solver_max_iterations = 20000;
    m.process.push_back({"2", "", st});
    femorax::exec::RunOptions o;
    o.pile_spring = true;  // the hidden spring (a developer option)
    o.verbose = false;
    femorax::exec::run_model(m, o);
    std::ifstream in(nr.file);
    std::vector<double> row;
    for (std::string line; std::getline(in, line);) {
      std::istringstream ss(line);
      std::vector<double> r;
      for (double v; ss >> v;) r.push_back(v);
      if (!r.empty()) row = r;
    }
    ASSERT_EQ(row.size(), 3u);
    head[static_cast<std::size_t>(c)] = {row[1], row[2]};
  }
  std::printf("[pile run] classes 16 / 32 / 64: head %.9e / %.9e / %.9e\n", head[0][0], head[1][0], head[2][0]);
  for (int c = 1; c < 3; ++c)
    for (int q = 0; q < 2; ++q) EXPECT_NEAR(head[static_cast<std::size_t>(c)][static_cast<std::size_t>(q)], head[0][static_cast<std::size_t>(q)], 1e-9 * std::abs(head[0][static_cast<std::size_t>(q)]));
}

// run_model sets up a model's pile interfaces itself: the same run as a model set up by hand, bit for
// bit; a model set up by hand has no interfaces left, so its springs are not added twice.
TEST(PileRun, RunModelSetsUpTheInterfaces) {
  const auto head_of = [](bool by_hand) {
    Model m = pile_model();
    if (by_hand) {
      femorax::compile::add_pile_springs(m);
      EXPECT_TRUE(m.pile_interfaces.empty());
    }
    m.simple_series.push_back({5, true, 1.0, {}});
    femorax::io::PlainPattern pl;
    pl.tag = 9;
    pl.series = 5;
    pl.node = {1000};
    pl.dof = {1};
    pl.value = {10.0};
    m.plain_patterns.push_back(pl);
    const fs::path dir = fs::temp_directory_path() / ("femorax_test_pile_run_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    femorax::io::NodeRecorder nr;
    nr.file = (dir / (by_hand ? "by_hand.txt" : "by_run.txt")).string();
    nr.response = femorax::io::NodeResponse::Disp;
    nr.time = true;
    nr.precision = 17;
    nr.nodes = {1000};
    nr.dofs = {1, 5};
    m.recorders.push_back({"d", nr, {}});
    m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
    m.process.push_back({"1", "", femorax::io::PatternStep{9}});
    femorax::io::AnalysisStep st;
    st.name = "push";
    st.type = femorax::io::AnalysisType::Static;
    st.num_steps = 1;
    st.integrator = femorax::io::Integrator::LoadControl;
    st.load_increment = 1.0;
    st.algorithm = femorax::io::Algorithm::Newton;
    st.numberer = "Plain";
    st.system = "BandGeneral";
    st.test_type = femorax::io::TestType::NormDispIncr;
    st.test_tol = 1e-14;
    st.test_max_iter = 10;
    st.solver_max_iterations = 20000;
    m.process.push_back({"2", "", st});
    femorax::exec::RunOptions o;
    o.pile_spring = true;  // the hidden spring (a developer option)
    o.verbose = false;
    femorax::exec::run_model(m, o);
    std::ifstream in(nr.file);
    std::vector<double> row;
    for (std::string line; std::getline(in, line);) {
      std::istringstream ss(line);
      std::vector<double> r;
      for (double v; ss >> v;) r.push_back(v);
      if (!r.empty()) row = r;
    }
    return row;
  };
  const auto a = head_of(true), b = head_of(false);
  ASSERT_EQ(a.size(), 3u);
  ASSERT_EQ(b.size(), 3u);
  EXPECT_EQ(a[1], b[1]);
  EXPECT_EQ(a[2], b[2]);
}

// Step 11, the setup in parallel: three piles at different places in their bricks (three distinct patch
// problems) set up with one thread and with three: every spring the same, bit for bit.
TEST(PileRun, TheParallelSetupGivesTheSameSprings) {
  std::vector<std::vector<unsigned char>> params[2];
  for (int run = 0; run < 2; ++run) {
    Model m = wide_grid({2.45, 5.3, 7.65});
    femorax::compile::PileSetupOptions opt;
    opt.threads = run == 0 ? 1 : 3;
    const auto piles = femorax::compile::add_pile_springs(m, opt);
    ASSERT_EQ(piles.size(), 3u);
    for (const auto& p : piles) EXPECT_FALSE(p.table_reused);
    for (const auto& g : m.elements)
      if (g.type == femorax::io::ElementType::PileSpring) params[run].push_back(g.element_params);
  }
  ASSERT_EQ(params[0].size(), 3u);
  EXPECT_TRUE(params[0] == params[1]);
}

// A pile wider than the bricks around it (1.4 m in 1 m bricks) is warned: the method is for bricks larger
// than the pile.
TEST(PileRun, APileWiderThanItsBricksIsWarned) {
  for (const double radius : {R, 0.7}) {
    Model m = pile_model(6, 0, radius);
    const auto piles = femorax::compile::add_pile_springs(m);
    ASSERT_EQ(piles.size(), 1u);
    bool warned = false;
    for (const auto& w : piles[0].warnings) warned = warned || w.find("narrower than its diameter") != std::string::npos;
    EXPECT_EQ(warned, radius > 0.5) << "radius " << radius;
  }
}

// The section tie (PileSetupOptions::section_tie_when_resolved): a pile wider than its bricks gets no
// spring; its cross-sections are tied to the soil nodes inside its circle (weighted DOFs of the pile's
// nodes) and the bricks inside it are left out; the model runs. Off, the spring as before.
TEST(PileRun, ASectionTieWhenTheMeshResolvesThePile) {
  const auto bricks_of = [](const Model& mm) {
    std::size_t n = 0;
    for (const auto& g : mm.elements)
      if (g.type == femorax::io::ElementType::StdBrick) n += g.tags.size();
    return n;
  };
  for (const bool tie : {false, true}) {
    Model m = pile_model(6, 0, 1.1);  // bricks of 1 m, under half the pile's 2.2 m
    const std::size_t before = bricks_of(m), weighted_before = m.weighted_dofs.size();
    femorax::compile::PileSetupOptions po;
    po.section_tie_when_resolved = tie;
    const auto piles = femorax::compile::add_pile_springs(m, po);
    ASSERT_EQ(piles.size(), 1u);
    bool spring = false;
    for (const auto& g : m.elements) spring = spring || g.type == femorax::io::ElementType::PileSpring;
    EXPECT_EQ(spring, !tie);
    if (!tie) continue;
    ASSERT_FALSE(piles[0].notes.empty());
    EXPECT_NE(piles[0].notes.back().find("cross-sections are tied"), std::string::npos);
    EXPECT_LT(bricks_of(m), before);  // the bricks inside the pile are left out
    std::set<std::int32_t> pile_nodes(piles[0].nodes.begin(), piles[0].nodes.end());
    std::size_t soil_rows = 0;
    for (const auto& w : m.weighted_dofs) {
      bool on_pile = !w.terms.empty();
      for (const auto& t : w.terms) on_pile = on_pile && pile_nodes.count(t.node);
      soil_rows += on_pile ? 1 : 0;
    }
    EXPECT_GT(soil_rows, 0u);
    EXPECT_GT(m.weighted_dofs.size(), weighted_before);
    // A sideways push on the head moves it.
    femorax::io::SimpleSeries ls;
    ls.tag = 7;
    ls.linear = true;
    ls.factor = 1.0;
    m.simple_series.push_back(ls);
    femorax::io::PlainPattern pp;
    pp.tag = 8;
    pp.series = 7;
    pp.node = {piles[0].nodes.front()};
    pp.dof = {1};
    pp.value = {10.0};
    m.plain_patterns.push_back(pp);
    m.process.push_back({"p", "", femorax::io::PatternStep{8}});
    femorax::io::AnalysisStep st;
    st.name = "push";
    st.type = femorax::io::AnalysisType::Static;
    st.integrator = femorax::io::Integrator::LoadControl;
    st.load_increment = 1.0;
    st.num_steps = 1;
    st.algorithm = femorax::io::Algorithm::Linear;
    st.solver_max_iterations = 20000;
    st.numberer = "Plain";
    st.system = "BandGeneral";
    m.process.push_back({"s", "", st});
    femorax::exec::RunOptions o;
    o.pile_spring = true;  // the hidden spring (a developer option)
    EXPECT_NO_THROW(femorax::exec::run_model(m, o));
  }
}

}  // namespace

namespace {
// The soil mass in the pile's volume (docs/design.md, "The soil mass in the pile's volume"): the setup
// takes rho_soil x the pile's embedded volume off the bricks it passes through (through copies of their
// material in groups of their own, named by the material-stage steps too), the pile and every other
// element keep theirs, the element tags stay; with remove_soil_mass off the bricks are untouched.
double soil_mass(const Model& m) {
  std::unordered_map<std::int32_t, std::size_t> at;
  for (std::size_t i = 0; i < m.nodes.tags.size(); ++i) at[m.nodes.tags[i]] = i;
  double total = 0.0;
  for (const auto& g : m.elements) {
    if (g.type != femorax::io::ElementType::StdBrick) continue;
    double rho = -1.0;
    for (const auto& mt : m.materials)
      if (mt.tag == g.material)
        if (const auto* el = std::get_if<femorax::io::ElasticIsotropicData>(&mt.data)) rho = el->rho;
    EXPECT_GE(rho, 0.0);
    for (std::size_t e = 0; e < g.tags.size(); ++e) {
      double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};  // the grid's bricks are boxes
      for (std::size_t a = 0; a < 8; ++a)
        for (std::size_t k = 0; k < 3; ++k) {
          const double c = m.nodes.coords[3 * at.at(g.connectivity[8 * e + a]) + k];
          lo[k] = std::min(lo[k], c);
          hi[k] = std::max(hi[k], c);
        }
      total += rho * (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
    }
  }
  return total;
}
}  // namespace

TEST(PileRun, TheSoilMassInThePilesVolumeIsTakenOff) {
  Model m = pile_model();
  m.process.push_back({"s", "", femorax::io::UpdateMaterialStageStep{{1}, 1}});
  const double before = soil_mass(m);
  std::size_t bricks = 0;
  for (const auto& g : m.elements)
    if (g.type == femorax::io::ElementType::StdBrick) bricks += g.tags.size();
  Model off = m;
  femorax::compile::PileSetupOptions keep;
  keep.remove_soil_mass = false;
  femorax::compile::add_pile_springs(off, keep);
  EXPECT_DOUBLE_EQ(soil_mass(off), before);
  const auto piles = femorax::compile::add_pile_springs(m);
  ASSERT_EQ(piles.size(), 1u);
  ASSERT_EQ(piles[0].notes.size(), 1u);
  std::printf("[pile run] %s\n", piles[0].notes[0].c_str());
  // The pile: 0.6 m across, 3 m in the soil (each brick's filled fraction is kept to 1e-6, so bricks
  // filled alike share a material copy).
  EXPECT_NEAR(before - soil_mass(m), 2.0 * M_PI * R * R * 3.0, 1e-5 * 2.0 * M_PI * R * R * 3.0);
  std::size_t after = 0, groups = 0;
  for (const auto& g : m.elements)
    if (g.type == femorax::io::ElementType::StdBrick) {
      after += g.tags.size();
      ++groups;
    }
  EXPECT_EQ(after, bricks);
  EXPECT_GT(groups, 1u);
  const auto& stage = std::get<femorax::io::UpdateMaterialStageStep>(m.process.back().step);
  EXPECT_EQ(stage.materials.size(), groups);  // the original and every copy
  EXPECT_EQ(m.elements.back().type, femorax::io::ElementType::PileSpring);  // the springs stay last
}


// ---------------------------------------------------------------------------------------------
// OpenSees' embedded beam interface in its exact form (docs/design.md, "The pile interface", step c'): the
// interface's beam DOFs as exact rows W over the soil (compile/embedded_beam_interface.hpp), through the solver.
namespace {
// The pile model with its interface set up in OpenSees' formulation, a head force H in a Plain pattern and a
// recorder of the head's six DOFs; one stage: a static push or an explicit run (CentralDifference, alphaM 40).
// cap: a concrete brick 1 m across on the ground above the pile (not tied to the soil), the pile's head node at the
// centre of its bottom face tied to it as an embedded node with its rotations (a pile head cast into a cap), H on the
// cap's four top nodes instead of the head.
Model ebip_model(bool explicit_stage, double H, const std::string& file, double solver_tolerance = -1.0, bool setup = true,
                 bool cap = false, bool ed = false) {
  Model m = pile_model();
  m.elements[1].beam.density = 2.5;
  if (cap) {
    const double x0[2] = {0.95, 1.95}, y0[2] = {1.05, 2.05}, z0[2] = {5.0, 6.0};
    int c = 0;
    for (int k = 0; k < 2; ++k)
      for (const int corner : {0, 1, 2, 3}) {  // the brick's node order: counter-clockwise below, then above
        const int i = corner == 1 || corner == 2, j = corner >= 2;
        m.nodes.tags.push_back(3001 + c++);
        m.nodes.ndf.push_back(3);
        m.nodes.coords.insert(m.nodes.coords.end(), {x0[i], y0[j], z0[k]});
      }
    m.materials.push_back({3, femorax::io::ElasticIsotropicData{20.0e6, 0.2, 2.4}, {}});
    femorax::io::ElementGroup g;
    g.id = "cap";
    g.type = femorax::io::ElementType::StdBrick;
    g.material = 3;
    g.lumped = true;
    g.tags = {900};
    g.connectivity = {3001, 3002, 3003, 3004, 3005, 3006, 3007, 3008};
    m.elements.push_back(g);
    femorax::io::EmbeddedNode en;
    en.node = 1000;
    en.host = 900;
    en.rot = true;
    m.embedded_nodes.push_back(en);
  }
  const auto rep = setup ? femorax::compile::add_embedded_beam_interfaces(m) : std::vector<femorax::compile::EbipSetup>{};
  if (setup) {
    EXPECT_EQ(rep.size(), 1u);
  }
  if (!rep.empty())
    std::printf("[ebip run] setup: %d points, %d beam nodes, %d soil nodes, the tie's condition %.1e, %zu warnings\n", rep[0].points,
                rep[0].beam_nodes, rep[0].solid_nodes, rep[0].condition, rep[0].warnings.size());
  if (setup) {
    EXPECT_TRUE(m.pile_interfaces.empty());
  }
  if (explicit_stage) {
    femorax::io::RayleighRegion reg;
    reg.id = "all";
    reg.alphaM = 40.0;
    for (const auto& g : m.elements)
      for (const auto t : g.tags) reg.elements.push_back(t);
    m.rayleigh.push_back(reg);
  }
  m.simple_series.push_back({5, explicit_stage ? false : true, 1.0, {}});
  femorax::io::PlainPattern pl;
  pl.tag = 9;
  pl.series = 5;
  if (cap) {
    pl.node = {3005, 3006, 3007, 3008};
    pl.dof = {1, 1, 1, 1};
    pl.value = {H / 4, H / 4, H / 4, H / 4};
  } else {
    pl.node = {1000};
    pl.dof = {1};
    pl.value = {H};
  }
  m.plain_patterns.push_back(pl);
  femorax::io::NodeRecorder nr;
  nr.file = file;
  nr.response = femorax::io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  nr.nodes = {1000};
  nr.dofs = {1, 2, 3, 4, 5, 6};
  m.recorders.push_back({"d", nr, {}});
  m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
  m.process.push_back({"1", "", femorax::io::PatternStep{9}});
  femorax::io::AnalysisStep st;
  st.name = explicit_stage ? "shake" : "push";
  st.numberer = "Plain";
  st.system = "BandGeneral";
  if (explicit_stage) {
    st.type = femorax::io::AnalysisType::Transient;
    st.integrator = ed ? femorax::io::Integrator::ExplicitDifference : femorax::io::Integrator::CentralDifference;
    st.dt = 2.0e-5;
    st.num_steps = 60000;
  } else {
    st.type = femorax::io::AnalysisType::Static;
    st.num_steps = 1;
    st.integrator = femorax::io::Integrator::LoadControl;
    st.load_increment = 1.0;
    st.algorithm = femorax::io::Algorithm::Newton;
    st.test_type = femorax::io::TestType::NormDispIncr;
    st.test_tol = 1e-14;
    st.test_max_iter = 10;
    st.solver_max_iterations = 20000;
    if (solver_tolerance > 0.0) st.solver_tolerance = solver_tolerance;
  }
  m.process.push_back({"2", "", st});
  return m;
}
std::vector<double> last_row_of(const std::string& file) {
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

// A static push on the pile's head through run_model against the host: the soil's flexibility seen through the
// exact rows, F = W K_soil^-1 W^T (pile_coarse_flexibility with the rows as its "shadows"), and the pile's own
// stiffness Kb: q = (I + F Kb)^-1 F f.
TEST(PileRunOpenSeesInterface, AStaticPushGivesTheHostsAnswer) {
  const double H = 10.0;
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_ebip_run_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const std::string file = (dir / "static.txt").string();
  const char* tol = std::getenv("FEMORAX_EBIP_SOLVER_TOL");
  Model m = ebip_model(false, H, file, tol ? std::atof(tol) : -1.0);
  const Model plain = pile_model();
  const std::size_t nn = 7;
  std::vector<Point3> pile;
  for (std::size_t a = 0; a < nn; ++a) pile.push_back({1.45, 1.55, 5.0 - 3.0 * static_cast<double>(a) / 6.0});
  // The soil's stiffness on its free DOFs (the elements' own physics), the rows W (beam DOFs x soil DOFs) from the
  // model's exact weighted DOFs, and the eliminated system (K + W^T Kb W) u = W^T f, q = W u: dense, 60 equations.
  std::vector<Eigen::Index> col(3 * plain.nodes.tags.size(), -1);
  Eigen::Index ns = 0;
  {
    std::vector<char> held(plain.nodes.tags.size(), 0);
    for (const auto t : plain.fix.node) held[static_cast<std::size_t>(t - 1)] = 1;
    for (std::size_t i = 0; i < plain.nodes.tags.size(); ++i)
      if (plain.nodes.ndf[i] == 3 && !held[i])
        for (std::size_t d = 0; d < 3; ++d) col[3 * i + d] = ns++;
  }
  Eigen::MatrixXd Ks = Eigen::MatrixXd::Zero(ns, ns);
  const auto& soil = plain.elements[0];
  for (std::size_t e = 0; e < soil.tags.size(); ++e) {
    femorax::StdBrick<femorax::ElasticIsotropic>::Params p{};
    p.mat.E = Esoil;
    p.mat.v = nusoil;
    p.mat.rho = 0.0;
    double xe[8][3], u[24] = {}, v[24] = {}, fe[24], Ke[24][24];
    std::size_t nd[8];
    for (std::size_t a = 0; a < 8; ++a) {
      nd[a] = static_cast<std::size_t>(soil.connectivity[8 * e + a] - 1);
      for (std::size_t k = 0; k < 3; ++k) xe[a][k] = plain.nodes.coords[3 * nd[a] + k];
    }
    femorax::StdBrick<femorax::ElasticIsotropic>::compute<true>(p, femorax::Rayleigh{}, xe, u, v, {}, {}, fe, Ke);
    for (int i = 0; i < 24; ++i) {
      const auto gi = col[3 * nd[i / 3] + static_cast<std::size_t>(i % 3)];
      if (gi < 0) continue;
      for (int j = 0; j < 24; ++j) {
        const auto gj = col[3 * nd[j / 3] + static_cast<std::size_t>(j % 3)];
        if (gj >= 0) Ks(gi, gj) += Ke[i][j];
      }
    }
  }
  const auto n = static_cast<Eigen::Index>(6 * nn);
  Eigen::MatrixXd W = Eigen::MatrixXd::Zero(n, ns);
  ASSERT_EQ(m.weighted_dofs.size(), 6 * nn);
  for (const auto& w : m.weighted_dofs) {
    EXPECT_TRUE(w.exact);
    for (const auto& t : w.terms) {
      const auto c = col[3 * static_cast<std::size_t>(t.node - 1) + static_cast<std::size_t>(t.dof)];
      if (c >= 0) W(6 * (w.node - 1000) + w.dof, c) += t.weight;
    }
  }
  const Eigen::MatrixXd Kb = beam_stiffness(pile);
  Eigen::VectorXd f = Eigen::VectorXd::Zero(n);
  f(0) = H;
  const Eigen::VectorXd us = (Ks + W.transpose() * Kb * W).ldlt().solve(W.transpose() * f);
  const Eigen::VectorXd host = W * us;

  femorax::exec::RunOptions o;
  o.verbose = std::getenv("FEMORAX_EBIP_VERBOSE") != nullptr;
  femorax::exec::run_model(m, o);
  const auto row = last_row_of(file);
  ASSERT_EQ(row.size(), 7u);
  std::printf("[ebip run] static head: run %.6e, host %.6e (%.2e); rotation run %.6e, host %.6e\n", row[1], host(0),
              std::abs(row[1] - host(0)) / std::abs(host(0)), row[5], host(4));
  // The run and the host form W^T Kb W from weights of up to about 1e2 with heavy cancellation, in different orders,
  // so they agree to about cond(B)^2 x eps (OpenSees' tie: cond(B) about 5e4 here; docs/design.md, "The pile
  // interface"), not to rounding: measured 1.7e-7.
  EXPECT_NEAR(row[1], host(0), 1e-6 * std::abs(host(0)));
  EXPECT_NEAR(row[5], host(4), 1e-6 * std::abs(host(4)) + 1e-14);

  // Against OpenSees' own EmbeddedBeamInterfaceP on the same model (tests/reference/embedded_beam_interface/
  // make_push.py, stored): its penalty converges onto the exact tie as 1 / penalty, so FemoraX's exact form is its
  // limit; at 1e16 within 1e-8. At the user's 1e6 OpenSees' head moves 1.59 times as much.
  const auto os = femorax::test::read_reference(femorax::test::reference_data_dir() / "interface" / "EBIP_push_opensees.txt");
  ASSERT_EQ(os.header.at("opensees_commit"), femorax::test::opensees_pinned_commit);
  for (const auto& r : os.rows)
    std::printf("[ebip run] OpenSees at penalty %.0e: head %.10e (%.3e from FemoraX's exact form), rotation %.10e\n", r[0], r[1],
                (r[1] - row[1]) / row[1], r[2]);
  const auto& stiffest = os.rows.back();
  EXPECT_EQ(stiffest[0], 1e16);
  EXPECT_NEAR(row[1], stiffest[1], 1e-7 * std::abs(stiffest[1]));
  EXPECT_NEAR(row[5], stiffest[2], 1e-7 * std::abs(stiffest[2]));
  for (std::size_t i = 1; i < os.rows.size(); ++i)  // each step 100 times stiffer: closer to the exact tie
    EXPECT_LT(std::abs(os.rows[i][1] - row[1]), std::abs(os.rows[i - 1][1] - row[1]));
}

// run_model sets an interface up itself (OpenSees' interface, the default since 2026-11-29: what /interfaces/piles
// means): a model that still has its interface runs as the same model set up by hand, bit for bit, static and
// explicit; with the developer option it takes FemoraX's spring instead (another answer).
TEST(PileRunOpenSeesInterface, RunModelSetsUpTheInterface) {
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_ebip_setup_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  femorax::exec::RunOptions o;
  o.verbose = false;
  for (const bool explicit_stage : {false, true}) {
    SCOPED_TRACE(explicit_stage ? "explicit" : "static");
    const std::string a = (dir / "by_hand.txt").string(), b = (dir / "by_run.txt").string();
    femorax::exec::run_model(ebip_model(explicit_stage, 10.0, a), o);
    const Model left = ebip_model(explicit_stage, 10.0, b, -1.0, false);
    ASSERT_EQ(left.pile_interfaces.size(), 1u);
    femorax::exec::run_model(left, o);
    const auto ra = last_row_of(a), rb = last_row_of(b);
    ASSERT_EQ(ra.size(), 7u);
    ASSERT_EQ(rb.size(), 7u);
    for (std::size_t k = 0; k < ra.size(); ++k) EXPECT_EQ(ra[k], rb[k]) << k;
    if (!explicit_stage) {
      const std::string c = (dir / "spring.txt").string();
      femorax::exec::RunOptions so = o;
      so.pile_spring = true;
      femorax::exec::run_model(ebip_model(false, 10.0, c, -1.0, false), so);
      const auto rc = last_row_of(c);
      ASSERT_EQ(rc.size(), 7u);
      EXPECT_GT(std::abs(rc[1] - ra[1]), 1e-3 * std::abs(ra[1]));  // the spring is another interface
    }
  }
  fs::remove_all(dir);
}

// Each pile of an interface is tied on its own (B couples only the beam DOFs of one connected chain): two piles in
// one interface get, row for row and bit for bit, the weights each gets in an interface of its own; the brick
// search's bins give OpenSees' points (the stored OpenSees tangents of EmbeddedBeamInterface.* pass through it too).
TEST(PileRunOpenSeesInterface, EachPileOfAnInterfaceIsTiedOnItsOwn) {
  const auto add_second = [](Model& m, bool own_interface) {
    for (int a = 0; a <= 6; ++a) {
      m.nodes.tags.push_back(2000 + a);
      m.nodes.ndf.push_back(6);
      m.nodes.coords.insert(m.nodes.coords.end(), {1.45, 2.4, 5.0 - 0.5 * a});
    }
    auto& beam = m.elements[1];
    femorax::io::PileInterface second;
    second.radius = m.pile_interfaces[0].radius;
    for (int s = 0; s < 6; ++s) {
      beam.tags.push_back(600 + s);
      beam.connectivity.insert(beam.connectivity.end(), {2000 + s, 2001 + s});
      (own_interface ? second : m.pile_interfaces[0]).elements.push_back(600 + s);
    }
    if (own_interface) m.pile_interfaces.push_back(second);
  };
  const auto rows_of = [](Model m) {
    const auto rep = femorax::compile::add_embedded_beam_interfaces(m);
    std::map<std::pair<std::int32_t, int>, std::vector<std::tuple<std::int32_t, int, double>>> rows;
    for (const auto& w : m.weighted_dofs) {
      auto& r = rows[{w.node, w.dof}];
      for (const auto& t : w.terms) r.emplace_back(t.node, t.dof, t.weight);
      std::sort(r.begin(), r.end());
    }
    int piles = 0;
    for (const auto& x : rep) piles += x.piles;
    return std::make_pair(rows, piles);
  };
  Model together = pile_model(), apart = pile_model();
  add_second(together, false);
  add_second(apart, true);
  const auto [rt, pt] = rows_of(together);
  const auto [ra, pa] = rows_of(apart);
  EXPECT_EQ(pt, 2);
  EXPECT_EQ(pa, 2);
  ASSERT_EQ(rt.size(), 2u * 7u * 6u);
  ASSERT_EQ(rt.size(), ra.size());
  for (const auto& [key, terms] : rt) {
    const auto it = ra.find(key);
    ASSERT_NE(it, ra.end());
    ASSERT_EQ(terms.size(), it->second.size()) << key.first << " " << key.second;
    for (std::size_t i = 0; i < terms.size(); ++i) EXPECT_EQ(terms[i], it->second[i]) << key.first << " " << key.second;
  }
}

// Schema 1.15: the setup places each interface's own n_peri x n_long points per beam element (OpenSees' -nP, -nL),
// Femora's 8 x 10 by default. The test pile: 6 elements, every point in a brick.
TEST(PileRunOpenSeesInterface, TheInterfacesPointCountsAreUsed) {
  for (const auto& [np, nl] : {std::pair{8, 10}, std::pair{8, 4}, std::pair{12, 3}}) {
    SCOPED_TRACE(std::to_string(np) + " x " + std::to_string(nl));
    Model m = pile_model();
    m.pile_interfaces[0].n_peri = np;
    m.pile_interfaces[0].n_long = nl;
    const auto rep = femorax::compile::add_embedded_beam_interfaces(m);
    ASSERT_EQ(rep.size(), 1u);
    EXPECT_EQ(rep[0].points, 6 * np * nl);
    EXPECT_EQ(rep[0].beam_nodes, 7);
  }
}

// What OpenSees' exact tie costs in explicit stages with many piles (docs/design.md, "The pile interface", step
// (c')): the benchmark's column (explicit_force_pile_springs: n^3 bricks, a 0.6 m pile every 4 bricks, 21 nodes,
// elastic) from rest under its own weight, CentralDifference at 5e-5 s (the piles' beams set the step), against the
// soil alone and the same piles tied rigidly (each pile node embedded in its brick with its rotations). The time
// loop's seconds per step; FEMORAX_TIMING_SIDE (default 40), FEMORAX_TIMING_STEPS (default 2000).
TEST(PileRunOpenSeesInterface, DISABLED_TimingWithManyPiles) {
  const int n = std::getenv("FEMORAX_TIMING_SIDE") ? std::atoi(std::getenv("FEMORAX_TIMING_SIDE")) : 40;
  const int steps = std::getenv("FEMORAX_TIMING_STEPS") ? std::atoi(std::getenv("FEMORAX_TIMING_STEPS")) : 2000;
  const auto build = [&](int kind) {  // 0 soil, 1 rigid tie, 2 OpenSees' tie
    femorax::testing::ColumnSpec s;
    s.nx = s.ny = s.nz = n;
    s.damping = false;
    Model m = femorax::testing::soil_column(s);
    if (kind > 0) {
      const double A = M_PI * R * R, I = M_PI * R * R * R * R / 4.0;
      m.materials.push_back({900, femorax::io::ElasticSection3dData{Ep, A, I, I, Ep / 2.4, 2.0 * I}, {}});
      femorax::io::ElementGroup pile;
      pile.id = "piles";
      pile.type = femorax::io::ElementType::DispBeamColumn;
      pile.material = 900;
      pile.beam.vecxz = {1.0, 0.0, 0.0};
      pile.beam.points = 3;
      pile.beam.density = 2.5;
      femorax::io::PileInterface face;
      face.radius = R;
      const int segments = std::min(n / 2, 60);
      std::int32_t next_node = 10000000, next_elem = 10000000;
      std::vector<std::pair<std::int32_t, std::array<double, 3>>> pile_nodes;
      for (int i = 2; i < n; i += 4)
        for (int j = 2; j < n; j += 4)
          for (int k = 0; k <= segments; ++k) {
            const std::int32_t t = next_node++;
            const std::array<double, 3> x{(i + 0.5) * s.dx, (j + 0.5) * s.dy, -k * s.dz};
            m.nodes.tags.push_back(t);
            m.nodes.ndf.push_back(6);
            m.nodes.coords.insert(m.nodes.coords.end(), x.begin(), x.end());
            pile_nodes.push_back({t, x});
            if (k > 0) {
              pile.tags.push_back(next_elem);
              face.elements.push_back(next_elem++);
              pile.connectivity.insert(pile.connectivity.end(), {t - 1, t});
            }
          }
      m.elements.push_back(pile);
      if (kind == 2) {
        m.pile_interfaces.push_back(face);
      } else {
        // the rigid tie: each pile node embedded (with its rotations) in the brick below and around it
        for (const auto& [t, x] : pile_nodes) {
          const int bi = static_cast<int>(std::floor(x[0] / s.dx)), bj = static_cast<int>(std::floor(x[1] / s.dy));
          int bk = static_cast<int>(std::floor((x[2] + n * s.dz) / s.dz));
          bk = std::min(bk, n - 1);
          m.embedded_nodes.push_back({t, 1 + bi + n * (bj + n * bk), true});
        }
      }
    }
    femorax::io::AnalysisStep st;
    st.name = "shake";
    st.type = femorax::io::AnalysisType::Transient;
    st.integrator = femorax::io::Integrator::CentralDifference;
    st.dt = 5e-5;
    st.num_steps = steps;
    st.numberer = "Plain";
    st.system = "BandGeneral";
    m.process.push_back({"0", "", st});
    return m;
  };
  femorax::exec::RunOptions o;
  o.verbose = true;
  double base = 0.0;
  for (const int kind : {0, 1, 2}) {
    const auto rep = femorax::exec::run_model(build(kind), o);
    ASSERT_FALSE(rep.stages.empty());
    const double ms = 1e3 * rep.stages.back().seconds / static_cast<double>(rep.stages.back().steps);
    if (kind == 0) base = ms;
    std::printf("[ebip timing] %d^3 bricks, %s: %.3f ms a step (%.2f of the soil alone), %lld equations, stable step %.3e\n", n,
                kind == 0 ? "soil alone" : kind == 1 ? "100 piles, rigid tie" : "100 piles, OpenSees' tie",
                ms, ms / base, static_cast<long long>(rep.equations), rep.stages.back().critical_dt);
  }
}

// An explicit run with the pile's mass as an exact block over the soil it follows (CentralDifference, strong
// mass damping, a constant head force) settles at the static run's answer.
TEST(PileRunOpenSeesInterface, AnExplicitRunSettlesAtTheStaticAnswer) {
  const double H = 10.0;
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_ebip_run_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const std::string fs_ = (dir / "static.txt").string(), fe_ = (dir / "explicit.txt").string();
  femorax::exec::RunOptions o;
  o.verbose = false;
  femorax::exec::run_model(ebip_model(false, H, fs_), o);
  const Model me = ebip_model(true, H, fe_);
  {
    femorax::compile::CompileOptions co;
    const auto c = femorax::compile::compile_model(me, co);
    ASSERT_EQ(c.mass_blocks.count(), 1u);  // the pile's mass with the soil it follows: one block
    std::printf("[ebip run] the pile's mass block: %d equations\n", c.mass_blocks.start[1] - c.mass_blocks.start[0]);
  }
  femorax::exec::run_model(me, o);
  const auto rs = last_row_of(fs_), re = last_row_of(fe_);
  ASSERT_EQ(rs.size(), 7u);
  ASSERT_EQ(re.size(), 7u);
  std::printf("[ebip run] explicit after %.2f s: head %.6e against the static %.6e (%.2e); rotation %.6e against %.6e\n", re[0], re[1], rs[1],
              std::abs(re[1] - rs[1]) / std::abs(rs[1]), re[5], rs[5]);
  EXPECT_NEAR(re[1], rs[1], 1e-6 * std::abs(rs[1]));
  EXPECT_NEAR(re[5], rs[5], 1e-6 * std::abs(rs[5]) + 1e-14);
}

// A pile whose head node is held by another tie: an embedded node in a cap brick with its rotations (a pile head cast
// into a concrete block), while the head is also a node of the interface. The head keeps the cap's tie, its own six
// conditions are dropped, and the other pile nodes are tied to the soil with the head's motion as known
// (docs/deviations.md). The setup's rows; a rigid motion of soil and cap together through the DOF numbering moves the
// whole pile rigidly (the interface rows chained through the cap's tie); an explicit run (ExplicitDifference, alphaM 40)
// settles at the static push's answer (the chained rows in the explicit mass blocks); Newmark to rest gives the same
// (1.029396e-4 against 1.029399e-4 m, checked once while writing the test).
TEST(PileRunOpenSeesInterface, AHeadHeldByACapKeepsItsTie) {
  const double H = 10.0;
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_ebip_cap_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  {
    Model m = ebip_model(false, H, (dir / "unused.txt").string(), -1.0, false, true);
    const auto rep = femorax::compile::add_embedded_beam_interfaces(m);
    ASSERT_EQ(rep.size(), 1u);
    bool warned = false;
    for (const auto& w : rep[0].warnings) warned |= w.find("6 beam DOFs of the interface are tied by another constraint") != std::string::npos;
    EXPECT_TRUE(warned);
    std::size_t head_rows = 0, rows_with_head = 0;
    for (const auto& w : m.weighted_dofs) {
      head_rows += w.node == 1000;
      bool h = false;
      for (const auto& t : w.terms) h |= t.node == 1000;
      rows_with_head += h;
    }
    EXPECT_EQ(head_rows, 0u);
    EXPECT_EQ(m.weighted_dofs.size(), 6u * 6u);  // the six nodes below the head
    EXPECT_EQ(rows_with_head, m.weighted_dofs.size());
    std::vector<std::int32_t> order(m.nodes.tags.size());
    for (std::size_t i = 0; i < order.size(); ++i) order[i] = static_cast<std::int32_t>(i);
    const auto n = femorax::compile::number_dofs(m, order, false);
    const Eigen::Vector3d t(0.3, -0.7, 0.2), w(0.011, -0.004, 0.007);
    const auto rigid = [&](int node, int d) {
      const auto mi = static_cast<std::size_t>(n.node_model_index[static_cast<std::size_t>(node)]);
      const Eigen::Vector3d x(m.nodes.coords[3 * mi], m.nodes.coords[3 * mi + 1], m.nodes.coords[3 * mi + 2]);
      return d < 3 ? (t + w.cross(x))(d) : w(d - 3);
    };
    std::vector<double> q(static_cast<std::size_t>(n.num_slots), 0.0);
    for (int i = 0; i < n.num_nodes(); ++i)
      for (int d = 0; d < n.ndf[static_cast<std::size_t>(i)]; ++d) {
        const auto e = n.eq[static_cast<std::size_t>(n.dof_offset[static_cast<std::size_t>(i)] + d)];
        if (e >= 0 && e < n.num_equations) q[static_cast<std::size_t>(e)] = rigid(i, d);
      }
    double err = 0.0, scale = 0.0;
    int pile_dofs = 0;
    for (int i = 0; i < n.num_nodes(); ++i) {
      const auto tag = n.node_tag[static_cast<std::size_t>(i)];
      if (tag < 1000 || tag > 1006) continue;
      for (int d = 0; d < 6; ++d) {
        const auto e = n.eq[static_cast<std::size_t>(n.dof_offset[static_cast<std::size_t>(i)] + d)];
        ASSERT_GE(e, n.num_equations) << "pile node " << tag << " DOF " << d << " is not tied";
        const auto s = static_cast<std::size_t>(e - n.num_equations);
        double v = 0.0;
        for (auto k = n.con_start[s]; k < n.con_start[s + 1]; ++k)
          v += n.con_weight[static_cast<std::size_t>(k)] * q[static_cast<std::size_t>(n.con_eq[static_cast<std::size_t>(k)])];
        err = std::max(err, std::abs(v - rigid(i, d)));
        scale = std::max(scale, std::abs(rigid(i, d)));
        ++pile_dofs;
      }
    }
    EXPECT_EQ(pile_dofs, 42);
    std::printf("[ebip cap] the setup's condition %.1e; a rigid motion of soil and cap moves the pile within %.1e\n", rep[0].condition,
                err / scale);
    EXPECT_LT(err / scale, 1e-8);
  }
  // Explicit runs settle at the static answer with both schemes. The cap's rotation tie is a lumped constraint row
  // with alphaM damping: CentralDifference applies its lumped damping on both sides of the update (docs/todo.md item
  // 23: before, the force took the exact damping and the run settled 26 % below the static answer).
  const std::string fs_ = (dir / "static.txt").string();
  femorax::exec::RunOptions o;
  o.verbose = false;
  femorax::exec::run_model(ebip_model(false, H, fs_, -1.0, true, true), o);
  const auto rs = last_row_of(fs_);
  ASSERT_EQ(rs.size(), 7u);
  EXPECT_GT(std::abs(rs[1]), 0.0);
  for (const bool ed : {true, false}) {
    SCOPED_TRACE(ed ? "ExplicitDifference" : "CentralDifference");
    const std::string fe_ = (dir / (ed ? "ed.txt" : "cd.txt")).string();
    femorax::exec::run_model(ebip_model(true, H, fe_, -1.0, true, true, ed), o);
    const auto re = last_row_of(fe_);
    ASSERT_EQ(re.size(), 7u);
    std::printf("[ebip cap] %s after %.2f s: head %.6e against the static %.6e (%.2e); rotation %.6e against %.6e\n",
                ed ? "ExplicitDifference" : "CentralDifference", re[0], re[1], rs[1], std::abs(re[1] - rs[1]) / std::abs(rs[1]),
                re[5], rs[5]);
    EXPECT_NEAR(re[1], rs[1], 1e-6 * std::abs(rs[1]));
    EXPECT_NEAR(re[5], rs[5], 1e-6 * std::abs(rs[5]) + 1e-14);
  }
  if (!::testing::Test::HasFailure()) fs::remove_all(dir);
}

// The pile-in-cap model's static push solved by dynamic relaxation (docs/design.md, "Dynamic relaxation for static
// stages"), against the Krylov solve; a measurement, not in the regular check: at the default tolerance 1e-5 it takes
// about 495,000 pseudo steps (16 s on 16 Grace threads) where CG takes 1,686 iterations, because local damping
// removes the slowest mode at a rate of about 1 / condition (this model's tie makes it large). FEMORAX_RELAX_TOL sets
// the tolerance.
// Dynamic relaxation of the static push on the pile whose head is tied into a cap (OpenSees' exact tie, the cap's
// embedded node): the tie group's stiffness block is relaxation's mass there (exec/relax_blocks.hpp). With the
// diagonal mass the group set the scaling of the whole model: 495,000 pseudo steps (CG: 1,686 iterations); with the
// block 640, at the static Krylov solve's head displacement within 7.2e-8.
TEST(PileRunOpenSeesInterface, DynamicRelaxationOnTheCapModel) {
  const double H = 10.0;
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_ebip_relax_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  femorax::exec::RunOptions o;
  o.verbose = false;
  femorax::exec::run_model(ebip_model(false, H, (dir / "static.txt").string(), -1.0, true, true), o);
  Model mr = ebip_model(false, H, (dir / "relax.txt").string(), -1.0, true, true);
  auto& st = std::get<femorax::io::AnalysisStep>(mr.process.back().step);
  st.solution = femorax::io::StaticSolution::Relaxation;
  st.relaxation_tolerance = std::getenv("FEMORAX_RELAX_TOL") ? std::atof(std::getenv("FEMORAX_RELAX_TOL")) : 1e-5;
  o.verbose = std::getenv("FEMORAX_EBIP_VERBOSE") != nullptr;
  const auto rep = femorax::exec::run_model(mr, o);
  const auto& stage = rep.stages.back();
  EXPECT_EQ(stage.relaxation_blocks, 1);
  EXPECT_LT(stage.relaxation_pseudo_steps, 2000);
  const auto rs = last_row_of((dir / "static.txt").string()), rr = last_row_of((dir / "relax.txt").string());
  ASSERT_EQ(rr.size(), 7u);
  std::printf("[ebip cap] dynamic relaxation: %lld pseudo steps, head %.6e against the static %.6e (%.2e)\n",
              static_cast<long long>(stage.relaxation_pseudo_steps), rr[1], rs[1], std::abs(rr[1] - rs[1]) / std::abs(rs[1]));
  EXPECT_NEAR(rr[1], rs[1], 1e-6 * std::abs(rs[1]));
  fs::remove_all(dir);
}

// The soil's own weight drags the pile tied to it (with the head push): relaxation with the tie block against the
// static Krylov solve, and the same relaxation started with a tenth of its mass: the pseudo motion diverges, the stage
// doubles the mass until it does not (0.1, 0.2, ... ) and reaches the same answer.
TEST(PileRunOpenSeesInterface, DynamicRelaxationUnderTheSoilsWeight) {
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_ebip_weight_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  auto model = [&](const std::string& name, double mass_factor) {
    Model m = ebip_model(false, 10.0, (dir / name).string());
    m.elements[0].body_force = {0.0, 0.0, -9.81 * 2.0};
    if (mass_factor > 0.0) {
      auto& st = std::get<femorax::io::AnalysisStep>(m.process.back().step);
      st.solution = femorax::io::StaticSolution::Relaxation;
      st.relaxation_tolerance = 1e-7;
      st.relaxation_mass_factor = mass_factor;
    }
    return m;
  };
  femorax::exec::RunOptions o;
  o.verbose = std::getenv("FEMORAX_EBIP_VERBOSE") != nullptr;
  femorax::exec::run_model(model("krylov.txt", 0.0), o);
  const auto rk = last_row_of((dir / "krylov.txt").string());
  ASSERT_EQ(rk.size(), 7u);
  for (const double f : {1.0, 0.1}) {
    const std::string name = "relax" + std::to_string(static_cast<int>(10 * f)) + ".txt";
    const auto rep = femorax::exec::run_model(model(name, f), o);
    const auto& stage = rep.stages.back();
    const auto rr = last_row_of((dir / name).string());
    ASSERT_EQ(rr.size(), 7u);
    double worst = 0.0, peak = 0.0;
    for (std::size_t k = 1; k <= 3; ++k) {
      worst = std::max(worst, std::abs(rr[k] - rk[k]));
      peak = std::max(peak, std::abs(rk[k]));
    }
    std::printf("[ebip weight] start with %g of the mass: %lld pseudo steps, %g of it at the end; head (%.6e, %.6e, %.6e) "
                "against the Krylov solve's (%.6e, %.6e, %.6e): %.2e of the largest\n",
                f, static_cast<long long>(stage.relaxation_pseudo_steps), stage.relaxation_mass_factor, rr[1], rr[2], rr[3],
                rk[1], rk[2], rk[3], worst / peak);
    EXPECT_EQ(stage.relaxation_blocks, 1);
    EXPECT_LT(worst, 1e-5 * peak);
    if (f < 1.0) {
      EXPECT_GT(stage.relaxation_mass_factor, f);  // doubled at least once
      EXPECT_LE(stage.relaxation_mass_factor, 1.6);
    } else {
      EXPECT_EQ(stage.relaxation_mass_factor, 1.0);  // no divergence with the stage's own mass
    }
  }
  fs::remove_all(dir);
}

// The tie blocks of relaxation's mass are the probed stiffness: S^-1 K S^-T is the identity on every block and has a
// unit diagonal elsewhere (S = L on the blocks, sqrt(d) outside). The pile's tie group (the soil it follows, from
// z = 2 up) and the three groups of a node embedded in the bottom brick (its x, y and z rows) share elements, so they
// are probed in different colours: probed together their columns would mix and the identity would fail.
TEST(PileRunOpenSeesInterface, RelaxationsTieBlocksAreTheProbedStiffness) {
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_relax_blocks_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  Model m = ebip_model(false, 10.0, (dir / "static.txt").string());
  m.nodes.tags.push_back(4001);
  m.nodes.ndf.push_back(3);
  m.nodes.coords.insert(m.nodes.coords.end(), {1.4, 1.6, 0.45});
  femorax::io::EmbeddedNode en;
  en.node = 4001;
  en.host = m.elements[0].tags[static_cast<std::size_t>((1 * ny + 1) * nz + 0)];  // brick (1, 1, 0)
  m.embedded_nodes.push_back(en);
  const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
  femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Off);
  const auto n = static_cast<std::size_t>(c.dofs.num_equations);
  using Vec = femorax::exec::RelaxBlocks::Vec;
  const Vec u("u", n), d("d", n), x("x", n), y("y", n), z("z", n);
  femorax::exec::MatrixFreeOperator op(force, u, femorax::OperatorCoefficients{1.0, 0.0, 0.0, true});
  op.diagonal(d);
  auto apply = [&](const Vec& a, const Vec& b) { op.apply(a, b); };
  femorax::exec::RelaxBlocks blocks;
  const auto sum = blocks.build(c, d, apply);
  std::printf("[relax blocks] %d blocks (the largest %d equations), %d colours, %lld probes; %zu equations\n", sum.blocks,
              sum.largest, sum.colours, static_cast<long long>(sum.probes), n);
  ASSERT_EQ(sum.blocks, 4);
  EXPECT_EQ(sum.colours, 4);
  EXPECT_EQ(sum.too_large + sum.not_positive, 0);
  std::vector<int> block_of(n, -1);
  for (int b = 0; b < sum.blocks; ++b)
    for (const auto q : blocks.equations(b)) block_of[static_cast<std::size_t>(q)] = b;
  auto hz = Kokkos::create_mirror_view(z);
  double worst_diagonal = 0.0, worst_block = 0.0, worst_outside = 0.0;
  std::vector<double> per_block(static_cast<std::size_t>(sum.blocks), 0.0);
  std::vector<std::vector<double>> K(n, std::vector<double>(n));
  for (std::size_t j = 0; j < n; ++j) {
    Kokkos::deep_copy(x, 0.0);
    Kokkos::deep_copy(Kokkos::subview(x, std::make_pair(j, j + 1)), 1.0);
    op.apply(x, y);
    auto hy = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, y);
    for (std::size_t i = 0; i < n; ++i) K[i][j] = hy(i);
  }
  std::vector<double> condition(static_cast<std::size_t>(sum.blocks));
  for (int b = 0; b < sum.blocks; ++b) {
    const auto eqs = blocks.equations(b);
    Eigen::MatrixXd Kb(static_cast<Eigen::Index>(eqs.size()), static_cast<Eigen::Index>(eqs.size()));
    for (std::size_t i = 0; i < eqs.size(); ++i)
      for (std::size_t j = 0; j < eqs.size(); ++j)
        Kb(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = K[static_cast<std::size_t>(eqs[i])][static_cast<std::size_t>(eqs[j])];
    const Eigen::VectorXd ev = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(Kb).eigenvalues();
    condition[static_cast<std::size_t>(b)] = ev.maxCoeff() / ev.minCoeff();
    double asym = 0.0, big = 0.0;
    for (const auto i : blocks.equations(b))
      for (const auto j : blocks.equations(b)) {
        asym = std::max(asym, std::abs(K[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)] - K[static_cast<std::size_t>(j)][static_cast<std::size_t>(i)]));
        big = std::max(big, std::abs(K[static_cast<std::size_t>(i)][static_cast<std::size_t>(j)]));
      }
    std::printf("[relax blocks] block %d: %zu equations, K's asymmetry %.1e of its largest entry, condition %.2e\n", b,
                eqs.size(), asym / big, condition[static_cast<std::size_t>(b)]);
    EXPECT_LT(asym, 1e-14 * big);
  }
  for (std::size_t j = 0; j < n; ++j) {
    Kokkos::deep_copy(x, 0.0);
    Kokkos::deep_copy(Kokkos::subview(x, std::make_pair(j, j + 1)), 1.0);
    blocks.upper(x, y);
    op.apply(y, x);
    blocks.lower(x, z);
    Kokkos::deep_copy(hz, z);
    for (std::size_t i = 0; i < n; ++i) {
      const double e = std::abs(hz(i) - (i == j ? 1.0 : 0.0));
      if (block_of[j] >= 0 && block_of[i] == block_of[j]) per_block[static_cast<std::size_t>(block_of[j])] = std::max(per_block[static_cast<std::size_t>(block_of[j])], e);
      if (i == j)
        worst_diagonal = std::max(worst_diagonal, e);
      else if (block_of[i] >= 0 && block_of[i] == block_of[j])
        worst_block = std::max(worst_block, e);
      else
        worst_outside = std::max(worst_outside, std::abs(hz(i)));
    }
  }
  std::printf("[relax blocks] S^-1 K S^-T: diagonal within %.1e of 1, blocks' off-diagonal %.1e, the largest coupling "
              "outside a block %.3f\n", worst_diagonal, worst_block, worst_outside);
  // The inverse factor of a block is exact to about its condition number times the rounding (the pile's block, through
  // the exact tie's weights of up to 1e2: about 1e10).
  for (int b = 0; b < sum.blocks; ++b) {
    std::printf("[relax blocks] block %d: identity within %.1e (condition x eps %.1e)\n", b, per_block[static_cast<std::size_t>(b)],
                condition[static_cast<std::size_t>(b)] * 2.2e-16);
    EXPECT_LT(per_block[static_cast<std::size_t>(b)], 1e-15 + 100.0 * condition[static_cast<std::size_t>(b)] * 2.2e-16);
  }
  EXPECT_LT(worst_diagonal, 1e-5);
  EXPECT_LT(worst_block, 1e-5);
  EXPECT_GT(worst_outside, 0.05);  // groups of one colour probed together would mix columns of this size
  // The lane layout (a warp a row on GPUs) on this backend: the same bits.
  {
    const Vec r("r", n), a1("a1", n), a2("a2", n);
    auto hr = Kokkos::create_mirror_view(r);
    for (std::size_t q = 0; q < n; ++q) hr(q) = std::sin(0.7 * static_cast<double>(q) + 0.3);
    Kokkos::deep_copy(r, hr);
    const int lanes = blocks.lanes();
    const int vmax = Kokkos::TeamPolicy<>::vector_length_max();
    for (const bool lower : {true, false}) {
      blocks.set_lanes(1);
      lower ? blocks.lower(r, a1) : blocks.upper(r, a1);
      blocks.set_lanes(std::min(32, vmax));
      lower ? blocks.lower(r, a2) : blocks.upper(r, a2);
      auto h1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a1);
      auto h2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, a2);
      double worst = 0.0;
      for (std::size_t q = 0; q < n; ++q) worst = std::max(worst, std::abs(h1(q) - h2(q)));
      std::printf("[relax blocks] %s with %d lanes against one: %.1e\n", lower ? "S^-1" : "S^-T", std::min(32, vmax), worst);
      if (femorax::simd_width() == 1) EXPECT_EQ(worst, 0.0);
      else EXPECT_LT(worst, 1e-12);
    }
    blocks.set_lanes(lanes);
  }
  const double lambda = blocks.estimate(apply, femorax::simd_width());
  std::printf("[relax blocks] lambda_max of S^-1 K S^-T (with the safety 1.25): %.4f\n", lambda);
  EXPECT_GT(lambda, 1.25);  // the unit diagonal: lambda_max >= 1
  fs::remove_all(dir);
}

// Implicit dynamics with the exact tie: a sudden 100 kN head force, alphaM 5, 0.1 s; Newmark with Newton at 1e-4 s
// (the tie's T^T K T and T^T M T through the slots) against CentralDifference at 2e-5 s (the pile's mass as an
// exact block); elastic clay and yielding clay (OpenSees' tie in any soil). The two differ by their time
// discretization only.
TEST(PileRunOpenSeesInterface, NewmarkFollowsCentralDifference) {
  const double G = Esoil / (2.0 * (1.0 + nusoil)), K = Esoil / (3.0 * (1.0 - 2.0 * nusoil));
  for (const bool yielding : {false, true}) {
    auto setup = [&](bool explicit_stage, const std::string& file) {
      Model m = pile_model();
      m.elements[1].beam.density = 2.5;
      if (yielding) {
        femorax::io::PressureIndependMultiYieldData d;
        d.rho = 2.0;
        d.refShearModul = G;
        d.refBulkModul = K;
        d.cohesi = 30.0;
        d.peakShearStra = 0.1;
        d.noYieldSurf = 20;
        m.materials[0].data = d;
      }
      femorax::compile::add_embedded_beam_interfaces(m);
      femorax::io::RayleighRegion reg;
      reg.id = "all";
      reg.alphaM = 5.0;
      for (const auto& g : m.elements)
        for (const auto t : g.tags) reg.elements.push_back(t);
      m.rayleigh.push_back(reg);
      m.simple_series.push_back({5, false, 1.0, {}});
      femorax::io::PlainPattern pl;
      pl.tag = 9;
      pl.series = 5;
      pl.node = {1000};
      pl.dof = {1};
      pl.value = {100.0};
      m.plain_patterns.push_back(pl);
      femorax::io::NodeRecorder nr;
      nr.file = file;
      nr.response = femorax::io::NodeResponse::Disp;
      nr.time = true;
      nr.precision = 17;
      nr.nodes = {1000};
      nr.dofs = {1, 2, 3, 4, 5, 6};
      m.recorders.push_back({"d", nr, {}});
      m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
      if (yielding) m.process.push_back({"s", "", femorax::io::UpdateMaterialStageStep{{1}, 1}});
      m.process.push_back({"1", "", femorax::io::PatternStep{9}});
      femorax::io::AnalysisStep st;
      st.name = "shake";
      st.type = femorax::io::AnalysisType::Transient;
      st.numberer = "Plain";
      st.system = "BandGeneral";
      if (explicit_stage) {
        st.integrator = femorax::io::Integrator::CentralDifference;
        st.dt = 2.0e-5;
        st.num_steps = 5000;
      } else {
        st.integrator = femorax::io::Integrator::Newmark;
        st.gamma = 0.5;
        st.beta = 0.25;
        st.dt = 1.0e-4;
        st.num_steps = 1000;
        st.algorithm = femorax::io::Algorithm::Newton;
        st.test_type = femorax::io::TestType::NormDispIncr;
        st.test_tol = 1e-12;
        st.test_max_iter = 40;
        st.solver_max_iterations = 20000;
      }
      m.process.push_back({"2", "", st});
      return m;
    };
    const fs::path dir = fs::temp_directory_path() / ("femorax_test_ebip_run_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const auto rows_of = [](const std::string& file) {
      std::ifstream in(file);
      std::vector<std::vector<double>> rows;
      for (std::string line; std::getline(in, line);) {
        std::istringstream ss(line);
        std::vector<double> r;
        for (double v; ss >> v;) r.push_back(v);
        if (!r.empty()) rows.push_back(r);
      }
      return rows;
    };
    femorax::exec::RunOptions o;
    o.verbose = false;
    const std::string fi = (dir / "newmark.txt").string(), fx = (dir / "central.txt").string();
    femorax::exec::run_model(setup(false, fi), o);
    femorax::exec::run_model(setup(true, fx), o);
    const auto ri = rows_of(fi), rx = rows_of(fx);
    ASSERT_EQ(ri.size(), 1000u);
    ASSERT_EQ(rx.size(), 5000u);
    double peak = 0.0, diff = 0.0;
    for (std::size_t k = 0; k < ri.size(); ++k) {
      const auto& a = ri[k];
      const auto& b = rx[5 * k + 4];
      ASSERT_NEAR(a[0], b[0], 1e-9);
      peak = std::max(peak, std::abs(a[1]));
      diff = std::max(diff, std::abs(a[1] - b[1]));
    }
    std::printf("[ebip run] %s clay: Newmark against CentralDifference over 0.1 s: %.2e of the peak head displacement %.4f mm\n",
                yielding ? "yielding" : "elastic", diff / peak, 1e3 * peak);
    EXPECT_LT(diff / peak, 3e-2);
  }
}

// Implicit dynamics against OpenSees' own EmbeddedBeamInterfaceP on the same model (tests/reference/
// embedded_beam_interface/make_push.py with `newmark`, stored at penalty 1e16): a sudden 100 kN head force, alphaM 5
// on everything, Newmark at 1e-4 s, 0.1 s. The soil's mass is consistent: OpenSees' -lumped stdBrick keeps the
// consistent mass in its inertia force (docs/deviations.md, "Newmark with lumped stdBrick"), and OpenSees' model has
// FemoraX's rotary inertia of the beam as nodal masses (OpenSees' dispBeamColumn has none: without them the head differs
// by 7.1e-3). Measured: head 1.4e-7, rotation 1.5e-6 of their peaks (the tie's conditioning and Newton's tolerance).
TEST(PileRunOpenSeesInterface, NewmarkFollowsOpenSees) {
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_ebip_newmark_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const std::string file = (dir / "newmark.txt").string();
  Model m = pile_model();
  m.elements[0].lumped = false;
  m.elements[1].beam.density = 2.5;
  femorax::compile::add_embedded_beam_interfaces(m);
  femorax::io::RayleighRegion reg;
  reg.id = "all";
  reg.alphaM = 5.0;
  for (const auto& g : m.elements)
    for (const auto t : g.tags) reg.elements.push_back(t);
  m.rayleigh.push_back(reg);
  m.simple_series.push_back({5, false, 1.0, {}});
  femorax::io::PlainPattern pl;
  pl.tag = 9;
  pl.series = 5;
  pl.node = {1000};
  pl.dof = {1};
  pl.value = {100.0};
  m.plain_patterns.push_back(pl);
  femorax::io::NodeRecorder nr;
  nr.file = file;
  nr.response = femorax::io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  nr.nodes = {1000};
  nr.dofs = {1, 2, 3, 4, 5, 6};
  m.recorders.push_back({"d", nr, {}});
  m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
  m.process.push_back({"1", "", femorax::io::PatternStep{9}});
  femorax::io::AnalysisStep st;
  st.name = "shake";
  st.type = femorax::io::AnalysisType::Transient;
  st.numberer = "Plain";
  st.system = "BandGeneral";
  st.integrator = femorax::io::Integrator::Newmark;
  st.gamma = 0.5;
  st.beta = 0.25;
  st.dt = 1.0e-4;
  st.num_steps = 1000;
  st.algorithm = femorax::io::Algorithm::Newton;
  st.test_type = femorax::io::TestType::NormDispIncr;
  st.test_tol = 1e-12;
  st.test_max_iter = 40;
  st.solver_max_iterations = 20000;
  m.process.push_back({"2", "", st});
  femorax::exec::RunOptions o;
  o.verbose = false;
  femorax::exec::run_model(m, o);
  std::map<long, std::vector<double>> fx;  // by step
  {
    std::ifstream in(file);
    for (std::string line; std::getline(in, line);) {
      std::istringstream ss(line);
      std::vector<double> r;
      for (double v; ss >> v;) r.push_back(v);
      if (r.size() == 7) fx[std::lround(r[0] / 1e-4)] = r;
    }
  }
  const auto os = femorax::test::read_reference(femorax::test::reference_data_dir() / "interface" / "EBIP_newmark_opensees.txt");
  ASSERT_EQ(os.header.at("opensees_commit"), femorax::test::opensees_pinned_commit);
  ASSERT_GE(os.rows.size(), 100u);
  double peak_u = 0.0, peak_r = 0.0, du = 0.0, dr = 0.0;
  for (const auto& r : os.rows) {
    const auto it = fx.find(std::lround(r[0] / 1e-4));
    ASSERT_NE(it, fx.end()) << "time " << r[0];
    peak_u = std::max(peak_u, std::abs(r[1]));
    peak_r = std::max(peak_r, std::abs(r[5]));
    du = std::max(du, std::abs(it->second[1] - r[1]));
    dr = std::max(dr, std::abs(it->second[5] - r[5]));
  }
  std::printf("[ebip newmark] against OpenSees (penalty 1e16): head %.2e, rotation %.2e of the peaks (%.4e m, %.4e)\n", du / peak_u,
              dr / peak_r, peak_u, peak_r);
  EXPECT_LT(du, 1e-6 * peak_u);
  EXPECT_LT(dr, 1e-5 * peak_r);
  fs::remove_all(dir);
}
