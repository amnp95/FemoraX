// femorax command-line program.
//
//   femorax --version        print the FemoraX version
//   femorax info             print the build configuration (Kokkos version and backends)
//   femorax check <model.h5> read and validate a model, and check this build can run it
//   femorax run <model.h5>   run a model [--renumbering off|on] [--quiet] [--progress]
//                            [--vtkhdf-precision single|double] [--distributed]
//                            --progress: each stage's start, progress and end as FEMORA_PROGRESS records for
//                            Femora (exec/progress.hpp)
//
// Kokkos options (for example --kokkos-num-threads=8) are accepted by every command.
//
// Exit status: 0 success, 1 usage error, 2 not implemented,
//              3 unsupported component (the model should run on the OpenSees backend),
//              4 invalid model file.

#include "exec/runtime.hpp"
#include <charconv>
#include <exception>

#include "modes.hpp"
#include "femorax_version.hpp"
#include "exec/explicit_analysis.hpp"
#include "exec/progress.hpp"
#include "compile/distributed.hpp"
#include "parallel/comm.hpp"
#include "io/model_reader.hpp"
#include "io/support.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <variant>
#include <string_view>

namespace {

void print_usage() {
  std::puts(
      "usage: femorax <command> [args]\n"
      "\n"
      "commands:\n"
      "  modes <model.h5> <count>   undamped initial modes as JSON (up to 2000 equations)\n"
      "  --version          print the FemoraX version\n"
      "  info               print the build configuration\n"
      "  check <model.h5>   validate a model and check this build can run it\n"
      "  run <model.h5>     run a model [--renumbering off|on] [--quiet] [--progress]\n"
      "                     [--vtkhdf-precision single|double] [--distributed]\n");
}

int cmd_info() {
  std::printf("FemoraX %s\n", femorax::version_string);
  std::printf("Kokkos %s\n", femorax::kokkos_version().c_str());
  std::printf("execution spaces:");
  for (const auto& s : femorax::enabled_execution_spaces()) std::printf(" %s", s.c_str());
  std::printf("\ndefault space: %s (concurrency %d, SIMD width %d)\n",
              femorax::default_execution_space().c_str(), femorax::default_concurrency(),
              femorax::simd_width());
  std::printf("MPI: %s\n", femorax::parallel::Comm::world().with_mpi() ? "enabled" : "disabled");
  const std::string pinning = femorax::thread_pinning();
  if (pinning == "off")
    std::printf("thread pinning: off (for the best speed on large servers: OMP_PROC_BIND=spread OMP_PLACES=threads)\n");
  else if (!pinning.empty())
    std::printf("thread pinning: %s\n", pinning.c_str());
  const std::string threads_source = femorax::host_threads_source();
  if (!threads_source.empty())
    std::printf("threads: %d (%s)\n", femorax::default_concurrency(), threads_source.c_str());
  return 0;
}

constexpr int kExitUnsupported = 3;
constexpr int kExitInvalid = 4;

// A failed run: the message, then the exit code; on several processes every process ends with it (an error seen by one
// process would leave the others waiting in their next collective call).
int fail(const char* file, const char* what, int code) {
  std::fprintf(stderr, "%s: %s\n", file, what);
  const auto& comm = femorax::parallel::Comm::world();
  if (comm.size() > 1) {
    std::fflush(stderr);
    std::fflush(stdout);
    comm.abort(code);
  }
  return code;
}

// FemoraX's measured pile spring, hidden while OpenSees' EmbeddedBeamInterfaceP is ported: a developer
// switch only (docs/design.md, "Embedded piles").
bool pile_spring_requested() {
  const char* v = std::getenv("FEMORAX_PILE_SPRING");
  return v != nullptr && std::string_view(v) == "1";
}

// Contacts solved in the step (docs/design.md): a developer switch until the model file names them. FEMORAX_SOLVED_CONTACT=1 takes
// every EmbeddedNodeContact group so; FEMORAX_CONTACT_SWEEPS (the most a step takes), FEMORAX_CONTACT_TOLERANCE and FEMORAX_CONTACT_WAY for studies.
void solve_contacts_in_step(femorax::io::Model& m, femorax::exec::RunOptions& opt) {
  if (const char* v = std::getenv("FEMORAX_SOLVED_CONTACT"); v && std::string_view(v) == "1")
    for (auto& g : m.elements) g.contact.solved = g.type == femorax::io::ElementType::EmbeddedNodeContact;
  if (const char* v = std::getenv("FEMORAX_CONTACT_SWEEPS"); v && *v) opt.contact_sweeps = std::atoi(v);
  if (const char* v = std::getenv("FEMORAX_CONTACT_TOLERANCE"); v && *v) opt.contact_tolerance = std::atof(v);
  if (const char* v = std::getenv("FEMORAX_CONTACT_WAY"); v && *v) opt.contact_way = std::atoi(v);
}

femorax::io::Capabilities build_capabilities() {
  femorax::io::Capabilities caps;
  caps.pile_spring = pile_spring_requested();
  return caps;
}

int cmd_check(const char* path) {
  try {
    const femorax::io::Model m = femorax::io::read_model(path);
    for (const auto& w : m.warnings) std::fprintf(stderr, "warning: %s\n", w.c_str());
    femorax::io::check_supported(m, build_capabilities());
    std::printf("%s: schema %d.%d, %zu nodes, %zu elements in %zu groups, %zu process steps\n",
                path, m.version.major, m.version.minor, m.nodes.size(), m.element_count(),
                m.elements.size(), m.process.size());
    std::printf("ok: valid model; every component is in this build's supported set\n");
    return 0;
  } catch (const femorax::io::UnsupportedComponent& e) {
    std::fprintf(stderr, "%s: %s\n", path, e.what());
    return kExitUnsupported;
  } catch (const femorax::io::ModelError& e) {
    std::fprintf(stderr, "%s: invalid model: %s\n", path, e.what());
    return kExitInvalid;
  }
}

}  // namespace

int main(int argc, char* argv[]) {
  // Every line leaves when it is written, also through a pipe (Femora's model.run, notebooks), where the C
  // library would otherwise hold the output until a buffer fills or the run ends. Windows' C library has no
  // line buffering (_IOLBF is full buffering there), so its output is unbuffered.
#ifdef _WIN32
  std::setvbuf(stdout, nullptr, _IONBF, 0);
#else
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
#endif

  if (argc >= 2 && std::string_view(argv[1]) == "--version") {
    std::printf("femorax %s\n", femorax::version_string);
    return 0;
  }

  // Host-only commands, without starting Kokkos.
  if (argc >= 2 && std::string_view(argv[1]) == "check") {
    if (argc != 3) {
      std::fprintf(stderr, "usage: femorax check <model.h5>\n");
      return 1;
    }
    return cmd_check(argv[2]);
  }

  femorax::Runtime runtime(argc, argv);  // strips --kokkos-* arguments from argv

  if (argc < 2) {
    print_usage();
    return 1;
  }
  const std::string_view cmd = argv[1];
  if (cmd == "info") return cmd_info();
  if (cmd == "modes") {
    int count = 0;
    if (argc == 4) {
      const std::string_view arg(argv[3]);
      const auto end = arg.data() + arg.size();
      const auto parsed = std::from_chars(arg.data(), end, count);
      if (parsed.ec != std::errc{} || parsed.ptr != end) count = 0;
    }
    if (count < 1 || femorax::parallel::Comm::world().size() != 1) {
      std::fprintf(stderr, "usage: femorax modes <model.h5> <positive count> (single process)\n");
      return 1;
    }
    try {
      const auto model = femorax::io::read_model(argv[2]);
      femorax::io::check_supported(model, build_capabilities());
      femorax::app::print_modes(model, count);
      return 0;
    } catch (const femorax::io::UnsupportedComponent& e) {
      return fail(argv[2], e.what(), kExitUnsupported);
    } catch (const std::exception& e) {
      return fail(argv[2], e.what(), kExitInvalid);
    }
  }
  if (cmd == "run") {
    if (argc < 3) {
      std::fprintf(stderr, "usage: femorax run <model.h5> [--renumbering off|on] [--quiet] [--progress] "
                           "[--vtkhdf-precision single|double] [--distributed]\n");
      return 1;
    }
    femorax::exec::RunOptions opt;
    opt.pile_spring = pile_spring_requested();
    // Several processes: each reads its own block of the file, and the processes cut and number the model together
    // (docs/design.md, "Scale-out: each process its part"); otherwise every process reads the whole model.
    bool distributed = false;
    for (int i = 3; i < argc; ++i) {
      const std::string_view a = argv[i];
      if (a == "--renumbering" && i + 1 < argc) {
        const std::string_view v = argv[++i];
        opt.renumbering = v == "off" ? femorax::compile::Renumbering::Off : femorax::compile::Renumbering::RCM;
      } else if (a == "--quiet") {
        opt.verbose = false;
      } else if (a == "--progress") {
        opt.progress = true;
      } else if (a == "--distributed") {
        distributed = true;
      } else if (a == "--vtkhdf-precision" && i + 1 < argc) {
        const std::string_view v = argv[++i];
        if (v != "single" && v != "double") {
          std::fprintf(stderr, "femorax run: --vtkhdf-precision takes single or double\n");
          return 1;
        }
        opt.vtkhdf_single_precision = v == "single";
      } else {
        std::fprintf(stderr, "femorax run: unknown option '%.*s'\n", static_cast<int>(a.size()), a.data());
        return 1;
      }
    }
    try {
      const bool first = femorax::parallel::Comm::world().rank() == 0;
      femorax::exec::RunReport r;
      if (distributed) {
        const auto piece = femorax::compile::distributed_setup(argv[2], femorax::parallel::Comm::world(), opt.renumbering);
        if (first)
          for (const auto& w : piece.model.warnings) std::fprintf(stderr, "warning: %s\n", w.c_str());
        femorax::io::check_supported(piece.model, build_capabilities());
        r = femorax::exec::run_model(piece, opt);
      } else {
        femorax::io::Model m = femorax::io::read_model(argv[2]);
        // Developer switch until schema 1.14 is read (docs/design.md, "Dynamic relaxation for static stages"): every
        // Static stage solved by dynamic relaxation, FEMORAX_STATIC_RELAXATION's value its tolerance (1 or empty: the
        // default).
        if (const char* e = std::getenv("FEMORAX_STATIC_RELAXATION"); e && *e && std::string(e) != "0")
          for (auto& step : m.process)
            if (auto* a = std::get_if<femorax::io::AnalysisStep>(&step.step); a && a->type == femorax::io::AnalysisType::Static) {
              a->solution = femorax::io::StaticSolution::Relaxation;
              const double tol = std::atof(e);
              if (tol > 0.0 && tol < 1.0) a->relaxation_tolerance = tol;
            }
        solve_contacts_in_step(m, opt);
        // Several processes (docs/design.md, "Multi-node: the plan"): one prints.
        if (first)
          for (const auto& w : m.warnings) std::fprintf(stderr, "warning: %s\n", w.c_str());
        femorax::io::check_supported(m, build_capabilities());
        r = femorax::exec::run_model(m, opt);
      }
      // With progress records Femora writes these lines to run.log only, and the run's totals end its screen.
      const femorax::exec::Progress progress(opt.progress && first);
      progress.fields("DONE", femorax::exec::Fields()
                                  .field("seconds", r.total_seconds)
                                  .field("records", r.records)
                                  .str());
      if (opt.verbose && first) {
        progress.line("femorax: done in %.3f s (compile %.3f s, setup %.3f s), %lld records written\n",
                      r.total_seconds, r.compile_seconds, r.setup_seconds, static_cast<long long>(r.records));
        progress.line("femorax: %lld equations, %lld elements; device memory estimate %.3f GB (%s free at start); "
                    "force settings %s (%s)\n",
                    static_cast<long long>(r.equations), static_cast<long long>(r.elements),
                    static_cast<double>(r.device_bytes_estimate) / 1e9,
                    r.device_bytes_free > 0
                        ? (std::to_string(static_cast<double>(r.device_bytes_free) / 1e9).substr(0, 5) + " GB").c_str()
                        : "unknown",
                    r.force_settings.c_str(), r.force_settings_source.c_str());
      }
      return 0;
    } catch (const femorax::io::UnsupportedComponent& e) {
      return fail(argv[2], e.what(), kExitUnsupported);
    } catch (const femorax::io::ModelError& e) {
      return fail(argv[2], e.what(), kExitInvalid);
    }
  }
  std::fprintf(stderr, "femorax: unknown command '%.*s'\n\n", static_cast<int>(cmd.size()),
               cmd.data());
  print_usage();
  return 1;
}
