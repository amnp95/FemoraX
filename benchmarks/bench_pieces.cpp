// The pieces of a multi-node run, timed (docs/design.md, "Multi-node: the plan", step 8; benchmarks/README.md):
//
//   mpiexec -n P femorax_bench_pieces <n> [explicit steps] [implicit steps]
//
// An n x n x n elastic column (1 m x 1 m x 0.5 m stdBricks, laminar sides, no damping) under its own weight from rest:
// an ExplicitDifference stage at half the stable step, then a Newmark stage with Newton and CG (four times that step),
// cut into one piece per process. Prints one JSON line (the first process): the processes, the threads, the model's
// size, each stage's time per step (wall time of the time loop, the exchange included) and the Krylov iterations.
// Weak and strong scaling come from runs with several n and P. The exchange's own kernels (pack, sum in piece order)
// move 2 x 8 bytes per shared equation and neighbour each way: compulsory traffic, small next to the elements'.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "common/synthetic_models.hpp"
#include "compile/batches.hpp"
#include "exec/explicit_analysis.hpp"
#include "exec/internal_force.hpp"
#include "exec/runtime.hpp"
#include "parallel/comm.hpp"

namespace io = femorax::io;

int main(int argc, char** argv) {
  femorax::Runtime runtime(argc, argv);
  const auto& comm = femorax::parallel::Comm::world();
  if (argc < 2) {
    if (comm.rank() == 0) std::fprintf(stderr, "usage: femorax_bench_pieces <n> [explicit steps] [implicit steps]\n");
    return 2;
  }
  const int n = std::atoi(argv[1]);
  const int esteps = argc > 2 ? std::atoi(argv[2]) : 200;
  const int isteps = argc > 3 ? std::atoi(argv[3]) : 5;
  femorax::testing::ColumnSpec s;
  s.nx = s.ny = s.nz = n;
  s.damping = false;
  io::Model m = femorax::testing::soil_column(s);
  // The stable step, from one piece's worth of work on every process (the whole model: the same value everywhere).
  double dt = 0.0;
  {
    const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
    femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
    dt = 0.5 * force.min_critical_dt(femorax::ExplicitScheme::ExplicitDifference);
  }
  io::AnalysisStep e;
  e.name = "explicit";
  e.dt = dt;
  e.num_steps = esteps;
  e.integrator = io::Integrator::ExplicitDifference;
  m.process.push_back({e.name, "", e});
  if (isteps > 0) {
    io::AnalysisStep a;
    a.name = "implicit";
    a.dt = 4.0 * dt;
    a.num_steps = isteps;
    a.integrator = io::Integrator::Newmark;
    a.gamma = 0.5, a.beta = 0.25;
    a.algorithm = io::Algorithm::Newton;
    a.test_type = io::TestType::NormDispIncr;
    a.test_tol = 1e-10;
    a.test_max_iter = 10;
    m.process.push_back({a.name, "", a});
  }
  femorax::exec::RunOptions o;
  o.verbose = false;
  const auto rep = femorax::exec::run_model(m, o);
  if (comm.rank() == 0) {
    std::printf("{\"processes\": %d, \"threads\": %d, \"space\": \"%s\", \"n\": %d, \"equations\": %lld, \"elements\": %lld",
                comm.size(), femorax::default_concurrency(), femorax::default_execution_space().c_str(), n,
                static_cast<long long>(rep.equations), static_cast<long long>(rep.elements));
    for (const auto& st : rep.stages) {
      std::printf(", \"%s_us_per_step\": %.1f", st.name.c_str(), 1e6 * st.seconds / std::max<std::int64_t>(1, st.steps));
      if (st.newton_iterations > 0)
        std::printf(", \"%s_newton_per_step\": %.2f, \"%s_krylov_per_newton\": %.1f", st.name.c_str(),
                    static_cast<double>(st.newton_iterations) / std::max<std::int64_t>(1, st.steps), st.name.c_str(),
                    static_cast<double>(st.krylov_iterations) / static_cast<double>(st.newton_iterations));
    }
    std::printf(", \"compile_s\": %.2f, \"setup_s\": %.2f}\n", rep.compile_seconds, rep.setup_seconds);
  }
  return 0;
}
