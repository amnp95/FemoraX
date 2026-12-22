#pragma once

#include <memory>
#include <string>
#include <vector>

namespace femorax {

// Owns Kokkos initialization for the lifetime of the program (wraps Kokkos::ScopeGuard
// so callers outside src/exec/ never include Kokkos).
class Runtime {
 public:
  Runtime(int& argc, char* argv[]);
  ~Runtime();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// Names of the execution spaces enabled in this build, e.g. {"Serial", "OpenMP"}.
std::vector<std::string> enabled_execution_spaces();

// Name of Kokkos' default execution space (where kernels run unless told otherwise).
std::string default_execution_space();

// Number of threads (host) or concurrency (device) of the default execution space.
int default_concurrency();

// Number of threads that execute in lockstep on the default execution space: the warp
// (NVIDIA, 32) or wavefront (AMD, 64) width, 1 on CPU backends. Team sizes and batch
// padding derive from this at run time; nothing assumes 32 (memory contract, rule 4).
int simd_width();

// Kokkos version as "major.minor.patch".
std::string kokkos_version();

// How the host threads are pinned to cores, as the environment chose it (OMP_PROC_BIND, OMP_PLACES):
// "off" when neither is set, the setting otherwise, "not available on macOS" there (macOS has no thread
// pinning). Empty when the default execution space is not OpenMP. Reported by `femorax info` and the run
// summary; with neither set the program sets OMP_PROC_BIND=false itself (docs/release.md, "Thread pinning").
std::string thread_pinning();

// Where the thread count of Kokkos' Threads backend came from: "OMP_NUM_THREADS", "every physical core; ..." (Windows),
// "every hardware thread; ..." (elsewhere),
// "KOKKOS_NUM_THREADS" or "--kokkos-num-threads". Empty when the default execution space is not Threads (the
// Windows builds use it; OpenMP takes its count from OMP_NUM_THREADS itself). Reported by `femorax info` and the
// run summary.
std::string host_threads_source();

}  // namespace femorax
