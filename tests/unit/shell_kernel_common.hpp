#pragma once

// What the shells' kernel tests share (test_shell_kernels.cpp, test_layered_shell_kernels.cpp): a curved panel, damping, vectors
// on the host and the device, whole runs with the recorded displacements, analysis stages.

#include "../common/shell_models.hpp"
#include "exec/explicit_analysis.hpp"
#include "exec/internal_force.hpp"
#include "io/model.hpp"

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace femorax::testing {

using io::ElementType;
using io::Model;

inline const ElementType kShells[] = {ElementType::FourNodeShell, ElementType::ThreeNodeShell};
inline constexpr double kPi = 3.14159265358979323846;

// A curved panel, its lower edge fixed: warped and distorted elements, two thicknesses.
inline Model panel(ElementType type, int n = 5, int m = 6, double distort = 0.15) {
  Model out = shell_surface(
      type, n, m,
      [](double s, double t) {
        return std::array<double, 3>{3.0 * s, 0.6 * std::sin(1.7 * s) + 0.2 * t * t, 4.0 * t + 0.1 * s * t};
      },
      distort, {3.0e7, 0.2, 0.25, 2.5, 1.0}, {2.0e7, 0.25, 0.12, 2.4, 0.7});
  fix_nodes(out, 1, n + 1);
  return out;
}

inline void damp(Model& m, double alphaM, double betaK, double betaKinit, double betaKcomm) {
  io::RayleighRegion r;
  r.alphaM = alphaM, r.betaK = betaK, r.betaKinit = betaKinit, r.betaKcomm = betaKcomm;
  for (const auto& g : m.elements) r.elements.insert(r.elements.end(), g.tags.begin(), g.tags.end());
  m.rayleigh.push_back(r);
}

inline exec::Vec device(const std::vector<double>& v) {
  exec::Vec d("v", v.size());
  auto h = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < v.size(); ++i) h(i) = v[i];
  Kokkos::deep_copy(d, h);
  return d;
}
inline std::vector<double> host(const exec::Vec& v) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
  return std::vector<double>(h.data(), h.data() + h.extent(0));
}
inline double largest(const std::vector<double>& v) {
  double m = 0.0;
  for (const double x : v) m = std::max(m, std::abs(x));
  return m;
}
inline double difference(const std::vector<double>& a, const std::vector<double>& b) {  // over the largest value of b
  EXPECT_EQ(a.size(), b.size());
  double d = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
  return d / largest(b);
}
inline std::vector<double> wave(std::size_t n, double amplitude, double k) {
  std::vector<double> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = amplitude * std::sin(k * static_cast<double>(i) + 0.3);
  return v;
}

inline std::string temp_file(const std::string& name) {
  const auto d = std::filesystem::temp_directory_path() / ("femorax_test_shells_" + std::to_string(::getpid()));
  std::filesystem::create_directories(d);
  return (d / name).string();
}

// The displacements (three or six, as the first node has) of the listed nodes in every recorded row, after the time.
inline std::vector<std::vector<double>> run(Model m, const std::vector<io::Tag>& nodes) {
  io::NodeRecorder nr;
  nr.file = temp_file("disp.txt");
  nr.response = io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  nr.nodes = nodes;
  for (int d = 1; d <= m.nodes.ndf[0]; ++d) nr.dofs.push_back(d);
  m.recorders.push_back({"disp", nr, {}});
  m.process.insert(m.process.begin(), {"recorder", "", io::RecorderStep{"disp"}});
  exec::RunOptions o;
  o.verbose = false;
  o.renumbering = compile::Renumbering::Off;
  exec::run_model(m, o);
  std::vector<std::vector<double>> rows;
  std::ifstream in(nr.file);
  for (std::string line; std::getline(in, line);) {
    std::istringstream s(line);
    std::vector<double> r;
    for (double x; s >> x;) r.push_back(x);
    if (!r.empty()) rows.push_back(r);
  }
  return rows;
}

enum class Kind { Static, Explicit, Newmark };
inline io::AnalysisStep stage(Kind kind, double dt, int steps) {
  io::AnalysisStep a;
  a.name = "stage";
  a.type = kind == Kind::Static ? io::AnalysisType::Static : io::AnalysisType::Transient;
  a.dt = dt;
  a.num_steps = steps;
  a.integrator = kind == Kind::Static ? io::Integrator::LoadControl
                                      : kind == Kind::Newmark ? io::Integrator::Newmark : io::Integrator::CentralDifference;
  a.load_increment = 1.0;
  a.gamma = 0.5;
  a.beta = 0.25;
  a.algorithm = kind == Kind::Explicit ? io::Algorithm::Linear : io::Algorithm::Newton;
  a.numberer = "Plain";
  a.system = "BandGeneral";
  a.test_type = io::TestType::NormDispIncr;
  a.test_tol = 1e-14;
  a.test_max_iter = 10;
  return a;
}

}  // namespace femorax::testing
