// Explicit stages on several processes (docs/design.md, "Multi-node: the plan", step 4), run by ctest with several MPI
// processes (parallel.explicit_mpi_*): a model cut into one piece per process gives the node responses of the same model
// run whole, to rounding. Exits 1 on a failure, naming it. Argument: a directory for the recorder files.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

#include "common/drm_writer.hpp"
#include "common/synthetic_models.hpp"
#include "compile/batches.hpp"
#include "exec/explicit_analysis.hpp"
#include "exec/internal_force.hpp"
#include "exec/runtime.hpp"
#include "parallel/comm.hpp"

namespace {

namespace io = femorax::io;

// A layered soil column (laminar boundary, two Rayleigh regions) under a base pulse in x, with nodal masses and a
// constant load in y on its top nodes, two stages of one scheme. CentralDifference takes mass-proportional damping only
// (docs/todo.md item 24).
io::Model column(const std::string& dir, double dt, int steps, io::Integrator integ, bool relax_first = false) {
  femorax::testing::ColumnSpec s;
  s.nx = 4, s.ny = 3, s.nz = 16;
  io::Model m = femorax::testing::soil_column(s);
  if (integ == io::Integrator::CentralDifference)
    for (auto& r : m.rayleigh) r.betaK = r.betaKinit = r.betaKcomm = 0.0;
  const int NX = s.nx + 1, NY = s.ny + 1;
  io::PathSeries ps;
  ps.tag = 1;
  ps.dt = dt;
  for (int k = 0; k <= 2 * steps + 4; ++k) {
    const double t = k * dt, T = 80 * dt;
    ps.values.push_back(t < T ? 3.0 * std::sin(M_PI * t / T) : 0.0);
  }
  m.time_series.push_back(ps);
  m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
  io::SimpleSeries ss;
  ss.tag = 5;
  m.simple_series.push_back(ss);
  io::PlainPattern pl;
  pl.tag = 3;
  pl.series = 5;
  for (int j = 0; j < NY; ++j)
    for (int i = 0; i < NX; ++i) {
      const int tag = 1 + i + NX * (j + NY * s.nz);
      pl.node.push_back(tag), pl.dof.push_back(2), pl.value.push_back(0.5 + 0.1 * i);
      m.mass.node.push_back(tag), m.mass.dof.push_back(1), m.mass.value.push_back(0.3 + 0.05 * j);
    }
  m.plain_patterns.push_back(pl);
  for (const auto& [name, response] : {std::pair<const char*, io::NodeResponse>{"d", io::NodeResponse::Disp},
                                       {"a", io::NodeResponse::Accel}}) {
    io::NodeRecorder nr;
    nr.file = dir + "/" + name + ".txt";
    nr.response = response;
    nr.time = true;
    nr.precision = 17;
    nr.nodes = m.nodes.tags;
    nr.dofs = {1, 2, 3};
    m.recorders.push_back({name, nr, {}});
    m.process.push_back({std::string("r") + name, "", io::RecorderStep{name}});
  }
  m.process.push_back({"p3", "", io::PatternStep{3}});
  if (relax_first) {  // the weight and the loads by dynamic relaxation first (a static stage)
    io::AnalysisStep st;
    st.name = "gravity";
    st.type = io::AnalysisType::Static;
    st.num_steps = 3;
    st.integrator = io::Integrator::LoadControl;
    st.load_increment = 1.0 / 3.0;
    st.algorithm = io::Algorithm::Newton;
    st.test_type = io::TestType::NormDispIncr;
    st.test_tol = 1e-12;
    st.test_max_iter = 10;
    st.solution = io::StaticSolution::Relaxation;
    st.relaxation_tolerance = 1e-12;
    m.process.push_back({st.name, "", st});
    io::LoadConstStep lc;
    lc.time = 0.0;
    m.process.push_back({"hold", "", lc});
  }
  m.process.push_back({"p2", "", io::PatternStep{2}});
  for (const char* name : {"first", "second"}) {
    io::AnalysisStep a;
    a.name = name;
    a.dt = dt;
    a.num_steps = steps;
    a.integrator = integ;
    m.process.push_back({a.name, "", a});
  }
  return m;
}

std::vector<std::vector<double>> rows(const std::string& file) {
  std::vector<std::vector<double>> out;
  std::ifstream in(file);
  for (std::string line; std::getline(in, line);) {
    std::istringstream ss(line);
    std::vector<double> r;
    for (double x; ss >> x;) r.push_back(x);
    if (!r.empty()) out.push_back(r);
  }
  return out;
}

// The column driven by an H5DRM pattern whose layer is its bottom row of elements (stations: the nodes at the two lowest
// levels; boundary: the upper one), a synthetic incident motion, ExplicitDifference with Rayleigh damping. On several
// pieces the upper ones hold no DRM node. The file is written once (`write`).
io::Model drm_column(const std::string& dir, const std::string& drm, double dt, int steps, bool write) {
  femorax::testing::ColumnSpec s;
  s.nx = 3, s.ny = 3, s.nz = 24;
  io::Model m = femorax::testing::soil_column(s);
  if (write) {
    femorax::testing::DrmData d;
    for (int k = 0; k <= 1; ++k)
      for (int j = 0; j <= s.ny; ++j)
        for (int i = 0; i <= s.nx; ++i) {
          d.xyz.insert(d.xyz.end(), {i * s.dx, j * s.dy, -s.nz * s.dz + k * s.dz});
          d.internal.push_back(k == 1 ? 1 : 0);
        }
    const auto S = d.internal.size();
    d.samples = steps + 3;
    d.dt = dt;
    d.tend = (d.samples - 1) * dt;
    d.disp.assign(3 * S * static_cast<std::size_t>(d.samples), 0.0);
    d.acc = d.disp;
    const double w = 2.0 * M_PI * 25.0, A = 1e-3, c = 200.0;
    for (std::size_t st = 0; st < S; ++st)
      for (std::int64_t n = 0; n < d.samples; ++n) {
        const double t = n * dt - (d.xyz[3 * st + 2] + s.nz * s.dz) / c;
        const double env = t > 0.0 ? 1.0 : 0.0;
        for (int comp = 0; comp < 2; ++comp) {
          const std::size_t r = (3 * st + static_cast<std::size_t>(comp)) * static_cast<std::size_t>(d.samples) + static_cast<std::size_t>(n);
          const double a = comp == 0 ? A : 0.4 * A;
          d.disp[r] = env * a * (1.0 - std::cos(w * t));
          d.acc[r] = env * a * w * w * std::cos(w * t);
        }
      }
    femorax::testing::write_drm_file(drm, d);
  }
  io::H5DrmPattern hp;
  hp.tag = 4;
  hp.file = hp.path = drm;
  m.drm_patterns.push_back(hp);
  for (const auto& [name, response] : {std::pair<const char*, io::NodeResponse>{"d", io::NodeResponse::Disp},
                                       {"a", io::NodeResponse::Accel}}) {
    io::NodeRecorder nr;
    nr.file = dir + "/" + name + ".txt";
    nr.response = response;
    nr.time = true;
    nr.precision = 17;
    nr.nodes = m.nodes.tags;
    nr.dofs = {1, 2, 3};
    m.recorders.push_back({name, nr, {}});
    m.process.push_back({std::string("r") + name, "", io::RecorderStep{name}});
  }
  m.process.push_back({"p4", "", io::PatternStep{4}});
  io::AnalysisStep a;
  a.name = "drm";
  a.dt = dt;
  a.num_steps = steps;
  a.integrator = io::Integrator::ExplicitDifference;
  m.process.push_back({a.name, "", a});
  return m;
}

// Runs `make(dir)` cut into pieces and whole, and compares the recorders d and a (at least `records` rows).
int compare(const femorax::parallel::Comm& comm, const std::string& base, const std::string& name, std::size_t records,
            const std::function<io::Model(const std::string&)>& make) {
  int failures = 0;
  const std::string pieces = base + "/" + name + "_pieces", whole = base + "/" + name + "_whole";
  if (comm.rank() == 0) {
    std::filesystem::create_directories(pieces);
    std::filesystem::create_directories(whole);
  }
  comm.barrier();
  try {
    femorax::exec::RunOptions o;
    o.verbose = true;
    femorax::exec::run_model(make(pieces), o);
    o.verbose = false;
    o.pieces_from_processes = false;
    femorax::exec::run_model(make(whole), o);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rank %d: %s\n", comm.rank(), e.what());
    ++failures;
  }
  comm.barrier();
  if (comm.rank() == 0 && failures == 0) {
    for (const char* rec : {"d", "a"}) {
      const auto A = rows(pieces + "/" + rec + ".txt"), B = rows(whole + "/" + rec + ".txt");
      if (A.size() != B.size() || A.size() < records) {
        std::fprintf(stderr, "%s %s: %zu rows on %d pieces, %zu whole\n", name.c_str(), rec, A.size(), comm.size(), B.size());
        ++failures;
        continue;
      }
      double peak = 0.0, diff = 0.0;
      for (std::size_t r = 0; r < A.size(); ++r) {
        if (A[r].size() != B[r].size()) {
          ++failures;
          break;
        }
        for (std::size_t k = 1; k < A[r].size(); ++k) {
          peak = std::max(peak, std::abs(B[r][k]));
          diff = std::max(diff, std::abs(A[r][k] - B[r][k]));
        }
        if (A[r][0] != B[r][0]) ++failures;  // the same times
      }
      std::printf("%s %s on %d pieces: %zu records, the largest difference %.3e of the peak %.4e\n", name.c_str(), rec,
                  comm.size(), A.size(), diff / peak, peak);
      if (!(peak > 0.0) || diff > 1e-10 * peak) ++failures;
    }
  }
  return failures;
}

}  // namespace

int main(int argc, char** argv) {
  femorax::Runtime runtime(argc, argv);
  const auto& comm = femorax::parallel::Comm::world();
  const std::string base = argc > 1 ? argv[1] : "explicit_mpi_out";
  int failures = 0;
  // The stable step of the column (both schemes), from its compiled model on every process.
  double dt = 0.0;
  {
    const io::Model m = column(base, 1e-3, 10, io::Integrator::ExplicitDifference);
    const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
    femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
    dt = 0.5 * std::min(force.min_critical_dt(femorax::ExplicitScheme::CentralDifference),
                        force.min_critical_dt(femorax::ExplicitScheme::ExplicitDifference));
  }
  const int steps = 300;
  for (const auto integ : {io::Integrator::CentralDifference, io::Integrator::ExplicitDifference})
    failures += compare(comm, base, integ == io::Integrator::CentralDifference ? "cd" : "ed", 2 * steps,
                        [&](const std::string& dir) { return column(dir, dt, steps, integ); });
  // Gravity by dynamic relaxation, then shaking.
  failures += compare(comm, base, "relax", 2 * steps + 3, [&](const std::string& dir) {
    return column(dir, dt, steps, io::Integrator::ExplicitDifference, true);
  });
  // H5DRM: the file written once by the first process.
  const std::string drm = base + "/input.h5drm";
  if (comm.rank() == 0) {
    std::filesystem::create_directories(base);
    drm_column(base, drm, dt, steps, true);
  }
  comm.barrier();
  failures += compare(comm, base, "drm", steps, [&](const std::string& dir) { return drm_column(dir, drm, dt, steps, false); });
  const double total = comm.sum(static_cast<double>(failures));
  if (comm.rank() == 0) std::printf("%s\n", total == 0.0 ? "every check passed" : "FAILED");
  return total == 0.0 ? 0 : 1;
}
