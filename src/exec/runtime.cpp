#include "exec/runtime.hpp"

#include "parallel/comm.hpp"

#include <Kokkos_Core.hpp>

#include <cstdlib>
#include <string>
#include <type_traits>

namespace femorax {

namespace {
std::string g_thread_pinning;  // set once, at start-up (Runtime), before Kokkos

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
  Kokkos::ScopeGuard guard;
  Impl(int& argc, char* argv[]) : mpi(argc, argv), guard(argc, argv) {}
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
