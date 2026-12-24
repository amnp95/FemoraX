// Whole runs of soil columns of tetrahedra through run_model (docs/design.md, "Tetrahedra"): gravity against the closed
// form, the stable step (a run just below it stays bounded, one above it grows), explicit against implicit shaking, and
// the recorder's cells.

#include "compile/batches.hpp"
#include "exec/explicit_analysis.hpp"
#include "exec/internal_force.hpp"
#include "io/vtkhdf_writer.hpp"
#include "../common/synthetic_models.hpp"

#include <gtest/gtest.h>
#include <hdf5.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace femorax;
using io::ElementType;

const ElementType kTets[] = {ElementType::FourNodeTetrahedron, ElementType::TenNodeTetrahedron};

struct Spec {
  int nx = 2, nz = 8;
  bool lumped = false, damping = false;
};

io::Model column(ElementType type, const Spec& c) {
  femorax::testing::ColumnSpec s;
  s.nx = s.ny = c.nx;
  s.nz = c.nz;
  s.dz = 4.0 / c.nz;
  s.dx = s.dy = 2.0 / c.nx;
  s.lumped = c.lumped;
  s.damping = c.damping;
  s.element = type;
  return femorax::testing::soil_column(s);
}

std::string temp_file(const std::string& name) {
  const auto d = std::filesystem::temp_directory_path() / ("femorax_test_tetrahedra_" + std::to_string(::getpid()));
  std::filesystem::create_directories(d);
  return (d / name).string();
}

std::vector<std::vector<double>> read_rows(const std::string& file) {
  std::vector<std::vector<double>> rows;
  std::ifstream in(file);
  for (std::string line; std::getline(in, line);) {
    std::istringstream s(line);
    std::vector<double> r;
    for (double x; s >> x;) r.push_back(x);
    rows.push_back(r);
  }
  return rows;
}

// The displacement of the listed nodes in every recorded row (after the time column).
std::vector<std::vector<double>> run(io::Model m, const std::vector<io::Tag>& nodes) {
  io::NodeRecorder nr;
  nr.file = temp_file("disp.txt");
  nr.response = io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  nr.nodes = nodes;
  nr.dofs = {1, 2, 3};
  m.recorders.push_back({"disp", nr, {}});
  m.process.insert(m.process.begin(), {"recorder", "", io::RecorderStep{"disp"}});
  exec::RunOptions o;
  o.verbose = false;
  exec::run_model(m, o);
  return read_rows(nr.file);
}

io::AnalysisStep static_step() {
  io::AnalysisStep a;
  a.name = "gravity";
  a.type = io::AnalysisType::Static;
  a.num_steps = 1;
  a.integrator = io::Integrator::LoadControl;
  a.load_increment = 1.0;
  a.algorithm = io::Algorithm::Newton;
  a.numberer = "Plain";
  a.system = "BandGeneral";
  a.test_type = io::TestType::NormDispIncr;
  a.test_tol = 1e-13;
  a.test_max_iter = 10;
  return a;
}

io::AnalysisStep transient_step(bool implicit, double dt, int steps) {
  io::AnalysisStep a = static_step();
  a.name = "shake";
  a.type = io::AnalysisType::Transient;
  a.dt = dt;
  a.num_steps = steps;
  a.integrator = implicit ? io::Integrator::Newmark : io::Integrator::CentralDifference;
  a.gamma = 0.5;
  a.beta = 0.25;
  if (!implicit) a.algorithm = io::Algorithm::Linear;
  a.test_type = io::TestType::NormUnbalance;
  a.test_tol = 1e-9;
  return a;
}

void add_motion(io::Model& m) {  // one second of 0.2 g at 3 Hz along x
  io::PathSeries s;
  s.tag = 1;
  s.factor = 9.81;
  s.dt = 0.005;
  for (int i = 0; i <= 400; ++i) s.values.push_back(0.2 * std::sin(2 * M_PI * 3.0 * i * 0.005));
  m.time_series.push_back(s);
  m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
  m.process.push_back({"pattern", "", io::PatternStep{2}});
}

double constrained_modulus(const io::Model& m, int layer) {
  const auto& e = std::get<io::ElasticIsotropicData>(m.materials[static_cast<std::size_t>(layer)].data);
  return e.E * (1.0 - e.nu) / ((1.0 + e.nu) * (1.0 - 2.0 * e.nu));
}

// The settlement at height z above the base of the 4 m column, 2 m of each material, sides moving only together: the
// one-dimensional column under its body force b1 (below) and b2 (above).
double settlement(const io::Model& m, double z) {
  const double b1 = m.elements[0].body_force[2], b2 = m.elements[1].body_force[2];
  const double M1 = constrained_modulus(m, 0), M2 = constrained_modulus(m, 1), h = 2.0;
  const double below = std::min(z, h), above = z - below;
  const double top = b2 * h;  // the load of the upper layer on the lower one
  return (top * below + b1 * (h * below - 0.5 * below * below)) / M1 + b2 * (h * above - 0.5 * above * above) / M2;
}

double gravity_error(ElementType type, int n) {
  io::Model m = column(type, {n, 4 * n, false, false});
  m.process.push_back({"000000", "", static_step()});
  const auto rows = run(m, m.nodes.tags);
  EXPECT_EQ(rows.size(), 1u);
  double worst = 0.0;
  for (std::size_t i = 0; i < m.nodes.tags.size(); ++i) {
    const double want = settlement(m, m.nodes.coords[3 * i + 2] + 4.0);
    worst = std::max(worst, std::abs(rows.at(0).at(1 + 3 * i + 2) - want));
    for (std::size_t d = 0; d < 2; ++d) worst = std::max(worst, std::abs(rows[0][1 + 3 * i + d]));
  }
  return worst / std::abs(settlement(m, 4.0));
}

// The settlement is a quadratic in each layer. Every node of a level moves alike, so the column is one of line elements
// under their own weight, whose nodes lie on the exact solution for linear shape functions as for quadratic ones.
TEST(TetrahedraRun, GravityIsTheLayeredColumnsClosedForm) {
  for (const auto type : kTets) {
    SCOPED_TRACE(io::to_string(type));
    EXPECT_LT(gravity_error(type, 1), 1e-10);
    EXPECT_LT(gravity_error(type, 2), 1e-10);
  }
}

TEST(TetrahedraRun, StableBelowTheElementBoundAndNotAboveTheTrueLimit) {
  for (const auto type : kTets) {
    SCOPED_TRACE(io::to_string(type));
    const io::Model m0 = column(type, {2, 8, true, false});
    double dt;
    {
      const auto c = compile::compile_model(m0, compile::CompileOptions{});
      exec::InternalForce k(c, exec::GeometryCache::On);
      dt = k.min_critical_dt(ExplicitScheme::CentralDifference);
    }
    ASSERT_GT(dt, 0.0);
    auto peak = [&](double factor) {
      io::Model m = m0;
      auto a = transient_step(false, factor * dt, 3000);
      a.allow_unstable_dt = factor > 1.0;
      m.process.push_back({"000000", "", a});
      double p = 0.0;
      try {
        for (const auto& r : run(m, {m.nodes.tags.back(), 14}))
          for (std::size_t i = 1; i < r.size(); ++i) p = std::max(p, std::abs(r[i]));
      } catch (const io::ModelError&) {
        return 1e300;  // the run stopped at values that are not finite
      }
      return std::isfinite(p) ? p : 1e300;
    };
    const double settled = std::abs(settlement(m0, 4.0));
    const double below = peak(0.999), above = peak(1.6);
    std::printf("[ %s: element bound %.3e s; largest motion %.2f times the static one at 0.999 of it, %.1e at 1.6 ]\n",
                io::to_string(type), dt, below / settled, above / settled);
    EXPECT_LT(below, 2.5 * settled);  // gravity put on at once: twice the static motion
    EXPECT_GT(above, 1e6 * settled);
  }
}

// The same shaken column explicit (lumped mass) and implicit with that mass: what is left between them is the schemes'
// own time discretization, so it shrinks with the step.
TEST(TetrahedraRun, ExplicitFollowsNewmark) {
  for (const auto type : kTets) {
    SCOPED_TRACE(io::to_string(type));
    auto difference = [&](double dt, int steps) {
      std::vector<std::vector<double>> rows[2];
      for (const bool implicit : {false, true}) {
        io::Model m = column(type, {2, 4, true, true});
        for (auto& r : m.rayleigh) r.betaK = r.betaKinit = r.betaKcomm = 0.0;  // CentralDifference takes alphaM only
        add_motion(m);
        m.process.push_back({"000000", "", transient_step(implicit, dt, steps)});
        rows[implicit] = run(m, {14 + 9 * 3});  // on the axis, at the top
      }
      EXPECT_EQ(rows[0].size(), static_cast<std::size_t>(steps));
      EXPECT_EQ(rows[1].size(), static_cast<std::size_t>(steps));
      double worst = 0.0, peak = 0.0;
      for (std::size_t k = 0; k < rows[0].size(); ++k)
        for (std::size_t i = 1; i < 4; ++i) {
          worst = std::max(worst, std::abs(rows[0][k][i] - rows[1][k][i]));
          peak = std::max(peak, std::abs(rows[1][k][i]));
        }
      return worst / peak;
    };
    const double coarse = difference(2e-4, 400), fine = difference(1e-4, 800);
    std::printf("[ %s: explicit within %.2e of the implicit run's peak, %.2e with half the step ]\n",
                io::to_string(type), coarse, fine);
    EXPECT_LT(coarse, 5e-2);
    EXPECT_LT(fine, 0.55 * coarse);
  }
}

template <class T>
std::vector<T> read_all(hid_t f, const char* name, hid_t type) {
  const hid_t d = H5Dopen2(f, name, H5P_DEFAULT), s = H5Dget_space(d);
  std::vector<T> v(static_cast<std::size_t>(H5Sget_simple_extent_npoints(s)));
  EXPECT_GE(H5Dread(d, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()), 0);
  H5Sclose(s);
  H5Dclose(d);
  return v;
}

// The file's cells are VTK's: its cell types, and the 10-node cell's edge nodes in VTK's order (0-1, 1-2, 2-0, 0-3,
// 1-3, 2-3): every one in the middle of its edge. The stress of the settled column is its overburden.
TEST(TetrahedraRun, VtkhdfCellsAndStresses) {
  for (const auto type : kTets) {
    SCOPED_TRACE(io::to_string(type));
    io::Model m = column(type, {1, 4, false, false});
    io::VtkhdfRecorder r;
    r.file = temp_file("mesh.vtkhdf");
    std::filesystem::remove(r.file);
    r.dT = 0.0;
    r.responses = {"disp", "stress3D6", "strain3D6"};
    m.recorders.push_back({"mesh", r, {}});
    m.process.push_back({"1", "", io::RecorderStep{"mesh"}});
    m.process.push_back({"2", "", static_step()});
    exec::RunOptions o;
    o.verbose = false;
    exec::run_model(m, o);
    const hid_t f = H5Fopen(r.file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    ASSERT_GE(f, 0);
    const auto x = read_all<double>(f, "/VTKHDF/Points", H5T_NATIVE_DOUBLE);
    const auto conn = read_all<long long>(f, "/VTKHDF/Connectivity", H5T_NATIVE_LLONG);
    const auto types = read_all<unsigned char>(f, "/VTKHDF/Types", H5T_NATIVE_UCHAR);
    const auto stress = read_all<double>(f, "/VTKHDF/CellData/stress3D6", H5T_NATIVE_DOUBLE);
    H5Fclose(f);
    const std::size_t nn = type == ElementType::FourNodeTetrahedron ? 4 : 10, cells = 4 * 6;
    ASSERT_EQ(types.size(), cells);
    ASSERT_EQ(conn.size(), cells * nn);
    const std::size_t edges[6][2] = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {1, 3}, {2, 3}};
    for (std::size_t e = 0; e < cells; ++e) {
      EXPECT_EQ(types[e], nn == 4 ? 10 : 24);
      const auto at = [&](std::size_t k, std::size_t d) { return x[3 * static_cast<std::size_t>(conn[e * nn + k]) + d]; };
      for (std::size_t k = 4; k < nn; ++k)
        for (std::size_t d = 0; d < 3; ++d)
          EXPECT_NEAR(at(k, d), 0.5 * (at(edges[k - 4][0], d) + at(edges[k - 4][1], d)), 1e-14);
      if (nn == 10) {  // the average over the points is the stress at the centre: linear in z
        const double z = 0.25 * (at(0, 2) + at(1, 2) + at(2, 2) + at(3, 2));
        const double b1 = m.elements[0].body_force[2], b2 = m.elements[1].body_force[2];
        const double want = z > -2.0 ? -b2 * z : 2.0 * b2 - b1 * (z + 2.0);
        const std::size_t row = stress.size() / 6 - cells + e;  // the last record
        EXPECT_NEAR(stress[6 * row + 2], want, 1e-8 * std::abs(4.0 * b1)) << "cell " << e;
      }
    }
  }
}

TEST(TetrahedraRun, AnElementTurnedInsideOutIsRefused) {
  for (const auto type : kTets) {
    SCOPED_TRACE(io::to_string(type));
    io::Model m = column(type, {1, 2, true, false});
    auto& g = m.elements[1];
    const auto nn = static_cast<std::size_t>(io::node_count(type));
    std::swap(g.connectivity[2 * nn], g.connectivity[2 * nn + 1]);
    if (nn == 10) {  // edges 2-3 and 3-1, 1-4 and 2-4
      std::swap(g.connectivity[2 * nn + 5], g.connectivity[2 * nn + 6]);
      std::swap(g.connectivity[2 * nn + 7], g.connectivity[2 * nn + 9]);
    }
    try {
      compile::compile_model(m, compile::CompileOptions{});
      FAIL() << "the element was taken";
    } catch (const io::ModelError& e) {
      EXPECT_NE(std::string(e.what()).find("element " + std::to_string(g.tags[2]) + " has no positive volume"), std::string::npos) << e.what();
    }
  }
}

}  // namespace
