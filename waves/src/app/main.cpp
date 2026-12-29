// femora-waves run job.h5 motions.h5drm: all of a job. For several devices: `create` makes the file, then one program per
// device fills its share of the points with `run ... --part i/n`, i = 0 .. n - 1.
#include <Kokkos_Core.hpp>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>

#include "engine/engine.hpp"
#include "io/output.hpp"

namespace {

int usage() {
  std::fprintf(stderr,
               "femora-waves %s\n  femora-waves run <job.h5> <motions.h5drm> [--quiet]\n  femora-waves create <job.h5> <motions.h5drm>\n"
               "  femora-waves run <job.h5> <motions.h5drm> --part <i>/<n> [--quiet]\n  femora-waves version\n",
               FW_VERSION);
  return 2;
}

struct Options {
  std::string command, in, out;
  bool quiet = false;
  int part = 0, parts = 0;  // parts 0: the whole job, the file included
};

bool parse(int argc, char** argv, Options& o) {
  if (argc < 4) return false;
  o.command = argv[1], o.in = argv[2], o.out = argv[3];
  for (int i = 4; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--quiet"))
      o.quiet = true;
    else if (!std::strcmp(argv[i], "--part") && i + 1 < argc && std::sscanf(argv[i + 1], "%d/%d", &o.part, &o.parts) == 2 && o.part >= 0 && o.part < o.parts)
      ++i;
    else
      return false;
  }
  return o.command == "run" || (o.command == "create" && !o.parts);
}

void run(const Options& o) {
  Kokkos::Timer all;
  const fwaves::Job job = fwaves::read_job(o.in);
  const fwaves::Plan plan = fwaves::make_plan(job);
  const double planned = all.seconds();
  if (!o.quiet && o.part == 0)
    std::printf("%d sources at %zu depths, %d receivers at %zu depths, %zu layers\n%.3g Hz, %.4g s, %d frequencies, distances %.4g to %.4g m\n", job.sources(), plan.source_depth.size(),
                job.receivers(), plan.receiver_depth.size(), job.material.size(), job.fmax, job.duration, plan.frequencies, plan.rmin, plan.rmax);
  if (!o.parts) fwaves::create_output(job, plan, o.out);
  if (o.command == "create") return;
  const long n = job.receivers(), parts = std::max(1, o.parts);
  const fwaves::Report r = fwaves::simulate(job, plan, int(n * o.part / parts), int(n * (o.part + 1) / parts), fwaves::open_output(job, o.out), !o.quiet && o.part == 0);
  if (!o.quiet && o.part == 0)
    std::printf("waves %.2f s, sums over wavenumbers %.2f s, adding the sources %.2f s, back to time %.2f s, file %.2f s\n"
                "%lld wavenumbers, up to %d distances, %d parts, %.1f GB on the device\n"
                "done in %.2f s (reading and planning %.2f s) on %s\n",
                r.seconds_waves, r.seconds_products, r.seconds_adding, r.seconds_time, r.seconds_file, r.wavenumbers, r.distances, r.parts, r.bytes / 1e9, all.seconds(), planned,
                Kokkos::DefaultExecutionSpace::name());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && !std::strcmp(argv[1], "version")) return std::printf("%s\n", FW_VERSION), 0;
  Options options;
  if (!parse(argc, argv, options)) return usage();
  int code = 0;
  Kokkos::initialize(argc, argv);
  try {
    run(options);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "femora-waves: %s\n", e.what());
    code = 1;
  }
  Kokkos::finalize();
  return code;
}
