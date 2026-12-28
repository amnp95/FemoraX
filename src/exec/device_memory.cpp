#include "exec/device_memory.hpp"

#include "io/h5.hpp"

#include <Kokkos_Core.hpp>

#include <cstdio>
#include <string>

#if defined(__APPLE__)
#include <mach/mach.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fstream>
#endif

#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
#include "native/device_memory.hpp"
#endif

namespace femorax::exec {

namespace {
std::int64_t host_mem_available() {
#if defined(__APPLE__)
  const auto host = mach_host_self();
  vm_statistics64_data_t stats{};
  mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
  const auto result = host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&stats), &count);
  mach_port_deallocate(mach_task_self(), host);
  if (result != KERN_SUCCESS) return -1;
  // Count free and reclaimable file-backed pages, excluding anonymous memory.
  return (static_cast<std::int64_t>(stats.free_count) + stats.external_page_count) * vm_page_size;
#elif defined(_WIN32)
  // Physical memory available without paging (free, standby and zero pages): Linux's MemAvailable.
  MEMORYSTATUSEX m{};
  m.dwLength = sizeof(m);
  if (!GlobalMemoryStatusEx(&m)) return -1;
  return static_cast<std::int64_t>(m.ullAvailPhys);
#else
  std::ifstream f("/proc/meminfo");
  std::string key;
  std::int64_t kb = 0;
  std::string unit;
  while (f >> key >> kb >> unit)
    if (key == "MemAvailable:") return kb * 1024;
  return -1;
#endif
}
}  // namespace

std::int64_t device_free_memory_bytes() {
#if defined(KOKKOS_ENABLE_CUDA)
  if (!std::is_same_v<Kokkos::DefaultExecutionSpace::memory_space, Kokkos::HostSpace>)
    return native::cuda_free_memory_bytes();
#elif defined(KOKKOS_ENABLE_HIP)
  if (!std::is_same_v<Kokkos::DefaultExecutionSpace::memory_space, Kokkos::HostSpace>)
    return native::hip_free_memory_bytes();
#elif defined(KOKKOS_ENABLE_SYCL)
  if (!std::is_same_v<Kokkos::DefaultExecutionSpace::memory_space, Kokkos::HostSpace>)
    return native::sycl_free_memory_bytes();
#endif
  return host_mem_available();
}

void require_device_ok(const std::string& doing) {
  std::string error;
#if defined(KOKKOS_ENABLE_CUDA)
  error = native::cuda_last_error();
#elif defined(KOKKOS_ENABLE_HIP)
  error = native::hip_last_error();
#endif
  if (error.empty()) return;
  const std::int64_t free_b = device_free_memory_bytes();
  char room[64] = "";
  if (free_b >= 0) std::snprintf(room, sizeof(room), "; %.2f GB of its memory is free", static_cast<double>(free_b) * 1e-9);
  throw io::ModelError(doing + ": the device refused a kernel or a copy (" + error + room +
                           "). If other programs use the device, wait for them; otherwise the model needs a device with more "
                           "memory, or more devices");
}

}  // namespace femorax::exec
