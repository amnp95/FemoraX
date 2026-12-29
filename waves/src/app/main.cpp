// femora-waves run job.h5 motions.h5drm [--quiet]
#include <Kokkos_Core.hpp>
#include <cstdio>
#include <cstring>
#include <string>

#include "engine/engine.hpp"
#include "io/output.hpp"

namespace {

int usage() {
  std::fprintf(stderr, "femora-waves %s\n  femora-waves run <job.h5> <motions.h5drm> [--quiet]\n  femora-waves version\n", FW_VERSION);
  return 2;
}

void run(const std::string& in, const std::string& out, bool quiet) {
  Kokkos::Timer all, t;
  const fwaves::Job job = fwaves::read_job(in);
  const fwaves::Plan plan = fwaves::make_plan(job);
  const double planned = t.seconds();
  if (!quiet)
    std::printf("%d sources at %zu depths, %d receivers at %zu depths, %zu layers\n%.3g Hz, %.4g s, %d frequencies, distances %.4g to %.4g m\n", job.sources(), plan.source_depth.size(),
                job.receivers(), plan.receiver_depth.size(), job.material.size(), job.fmax, job.duration, plan.frequencies, plan.rmin, plan.rmax);
  const fwaves::Report r = fwaves::simulate(job, plan, fwaves::open_output(job, plan, out), !quiet);
  if (!quiet)
    std::printf("waves %.2f s, sums over wavenumbers %.2f s, adding the sources %.2f s, back to time %.2f s, file %.2f s\n"
                "%lld wavenumbers, up to %d distances, %d batches, %.1f GB on the device\n"
                "done in %.2f s (reading and planning %.2f s) on %s\n",
                r.seconds_waves, r.seconds_products, r.seconds_adding, r.seconds_time, r.seconds_file, r.wavenumbers, r.distances, r.batches, r.bytes / 1e9, all.seconds(), planned,
                Kokkos::DefaultExecutionSpace::name());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && !std::strcmp(argv[1], "version")) return std::printf("%s\n", FW_VERSION), 0;
  if (argc < 4 || std::strcmp(argv[1], "run")) return usage();
  int code = 0;
  Kokkos::initialize(argc, argv);
  try {
    run(argv[2], argv[3], argc > 4 && !std::strcmp(argv[4], "--quiet"));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "femora-waves: %s\n", e.what());
    code = 1;
  }
  Kokkos::finalize();
  return code;
}
