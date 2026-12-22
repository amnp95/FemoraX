#include "exec/runtime.hpp"

#include "parallel/comm.hpp"

#include <Kokkos_Core.hpp>

#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace femorax {

namespace {
std::string g_thread_pinning;        // set once, at start-up (Runtime), before Kokkos
std::string g_host_threads_source;   // the Threads backend: where its thread count came from (set with the pinning)

// Sets an environment variable unless it is set already (Windows has no setenv).
[[maybe_unused]] void set_env_default(const char* name, const char* value) {
  if (std::getenv(name)) return;
#if defined(_WIN32)
  _putenv_s(name, value);
#else
  setenv(name, value, 0);
#endif
}

// The machine's physical cores (Windows), every core counted alike (performance and efficiency cores both);
// 0 when unknown (and elsewhere).
[[maybe_unused]] int physical_cores() {
#if defined(_WIN32)
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
  if (GetLastError() != ERROR_INSUFFICIENT_BUFFER || len == 0) return 0;
  std::vector<char> buf(len);
  if (!GetLogicalProcessorInformationEx(RelationProcessorCore,
                                        reinterpret_cast<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data()), &len))
    return 0;
  int cores = 0;
  for (DWORD at = 0; at < len;) {
    const auto* e = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + at);
    if (e->Relationship == RelationProcessorCore) ++cores;
    if (e->Size == 0) break;
    at += e->Size;
  }
  return cores;
#else
  return 0;
#endif
}

// Kokkos' Threads backend (the Windows builds': MSVC's OpenMP is too old for Kokkos) starts one thread unless told
// otherwise (its default asks hwloc, which FemoraX does not build). FemoraX gives it OMP_NUM_THREADS when set (its
// first value); otherwise, on Windows, every physical core (a second thread per core gained nothing on a 4-core laptop
// and lost up to 50 % on a small model, 2026-12-21), elsewhere every hardware thread. Kokkos' own settings win
// (--kokkos-num-threads, then KOKKOS_NUM_THREADS); the count is handed over as KOKKOS_NUM_THREADS.
struct ThreadsDefault {
  ThreadsDefault(int argc, char* argv[]) {
#if defined(KOKKOS_ENABLE_THREADS)
    if constexpr (std::is_same_v<Kokkos::DefaultHostExecutionSpace, Kokkos::Threads>) {
      for (int i = 1; i < argc; ++i)
        if (std::strncmp(argv[i], "--kokkos-num-threads", 20) == 0) {
          g_host_threads_source = "--kokkos-num-threads";
          return;
        }
      if (std::getenv("KOKKOS_NUM_THREADS")) {
        g_host_threads_source = "KOKKOS_NUM_THREADS";
        return;
      }
      int n = 0;
      if (const char* omp = std::getenv("OMP_NUM_THREADS")) n = std::atoi(omp);
      if (n >= 1) {
        g_host_threads_source = "OMP_NUM_THREADS";
      } else if ((n = physical_cores()) >= 1) {
        g_host_threads_source = "every physical core; OMP_NUM_THREADS sets the count";
      } else {
        n = static_cast<int>(std::thread::hardware_concurrency());
        if (n < 1) n = 1;
        g_host_threads_source = "every hardware thread; OMP_NUM_THREADS sets the count";
      }
      set_env_default("KOKKOS_NUM_THREADS", std::to_string(n).c_str());
    }
#else
    (void)argc;
    (void)argv;
#endif
  }
};

// Kokkos reminds on every start that OMP_PROC_BIND is not set. When the user has set neither OMP_PROC_BIND nor
// OMP_PLACES, OpenMP's own default (threads not pinned) is kept and the reminder left out: OMP_PROC_BIND=false is
// that default, and OpenMP has read its settings already (libgomp, at program start) or reads "false" as its
// default anyway (libomp, at its first parallel region). The choice is reported by `femorax info` and the run
// summary instead (docs/release.md, "Thread pinning"). A user's own settings are kept as they are.
struct PinningDefault {
  PinningDefault() {
    const char* bind = std::getenv("OMP_PROC_BIND");
    const char* places = std::getenv("OMP_PLACES");
#if defined(__APPLE__)
    g_thread_pinning = "not available on macOS";
#else
    if (bind)
      g_thread_pinning = std::string(bind) + (places ? std::string(", places ") + places : std::string());
    else if (places)
      g_thread_pinning = std::string("places ") + places;
    else
      g_thread_pinning = "off";
#endif
#if !defined(_WIN32)
    if (!bind && !places) setenv("OMP_PROC_BIND", "false", 0);
#endif
  }
};
}  // namespace

// The processes start before Kokkos and end after it (docs/design.md, "Multi-node: the plan"); Kokkos maps each
// process to its node's GPU by its local rank.
struct MpiGuard {
  MpiGuard(int& argc, char**& argv) { parallel::Comm::init(argc, argv); }
  ~MpiGuard() { parallel::Comm::finalize(); }
};

struct Runtime::Impl {
  MpiGuard mpi;
  PinningDefault pinning;  // before Kokkos starts
  ThreadsDefault threads;  // before Kokkos starts
  Kokkos::ScopeGuard guard;
  Impl(int& argc, char* argv[]) : mpi(argc, argv), threads(argc, argv), guard(argc, argv) {}
};

Runtime::Runtime(int& argc, char* argv[]) : impl_(std::make_unique<Impl>(argc, argv)) {}

Runtime::~Runtime() = default;

std::vector<std::string> enabled_execution_spaces() {
  std::vector<std::string> spaces;
#ifdef KOKKOS_ENABLE_SERIAL
  spaces.emplace_back(Kokkos::Serial::name());
#endif
#ifdef KOKKOS_ENABLE_OPENMP
  spaces.emplace_back(Kokkos::OpenMP::name());
#endif
#ifdef KOKKOS_ENABLE_THREADS
  spaces.emplace_back(Kokkos::Threads::name());
#endif
#ifdef KOKKOS_ENABLE_CUDA
  spaces.emplace_back(Kokkos::Cuda::name());
#endif
#ifdef KOKKOS_ENABLE_HIP
  spaces.emplace_back(Kokkos::HIP::name());
#endif
#ifdef KOKKOS_ENABLE_SYCL
  spaces.emplace_back(Kokkos::SYCL::name());
#endif
  return spaces;
}

std::string default_execution_space() { return Kokkos::DefaultExecutionSpace::name(); }

int default_concurrency() { return Kokkos::DefaultExecutionSpace().concurrency(); }

std::string thread_pinning() {
#ifdef KOKKOS_ENABLE_OPENMP
  if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::OpenMP>)
    return g_thread_pinning.empty() ? std::string("unknown") : g_thread_pinning;
#endif
  return {};
}

std::string host_threads_source() {
#ifdef KOKKOS_ENABLE_THREADS
  if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::Threads>)
    return g_host_threads_source.empty() ? std::string("unknown") : g_host_threads_source;
#endif
  return {};
}

int simd_width() {
  // Kokkos has no public warp-size query (TeamPolicy::vector_length_max() is an upper bound
  // on vector length, 1024 on OpenMP). Its per-backend traits are internal (Impl), so this
  // is the one place that depends on them; recheck when Kokkos is upgraded.
#if defined(KOKKOS_ENABLE_CUDA)
  if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::Cuda>)
    return Kokkos::Impl::CudaTraits::WarpSize;
#endif
#if defined(KOKKOS_ENABLE_HIP)
  if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::HIP>)
    return Kokkos::Impl::HIPTraits::WarpSize;  // 64 on CDNA (MI series), 32 on RDNA
#endif
#if defined(KOKKOS_ENABLE_SYCL)
  // Intel GPUs: the largest sub-group size the device offers (32 on Data Center GPU Max,
  // which also runs 16), the vector length Kokkos' SYCL team policies use at most.
  if constexpr (std::is_same_v<Kokkos::DefaultExecutionSpace, Kokkos::SYCL>)
    return Kokkos::TeamPolicy<Kokkos::SYCL>::vector_length_max();
#endif
  return 1;  // host backends: one lane per thread
}

std::string kokkos_version() {
  constexpr int v = KOKKOS_VERSION;
  return std::to_string(v / 10000) + "." + std::to_string((v / 100) % 100) + "." +
         std::to_string(v % 100);
}

}  // namespace femorax
