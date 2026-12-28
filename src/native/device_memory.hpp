#pragma once

// Vendor-runtime device queries that Kokkos does not expose (CLAUDE.md rule 3: src/native/
// also holds such queries; they contain no kernels).

#include <cstdint>
#include <string>

namespace femorax::native {

// Free bytes on the current device from the vendor runtime (cudaMemGetInfo,
// hipMemGetInfo, the SYCL Intel extension ext_intel_free_memory); -1 when unknown or on
// error. Each is built only with its backend.
std::int64_t cuda_free_memory_bytes();
std::int64_t hip_free_memory_bytes();
std::int64_t sycl_free_memory_bytes();

// What the runtime recorded since the last call: "" when every launch and copy was accepted. A launch that a full device
// refuses (no room for the kernel's stacks) fails without a message in a Kokkos release build, and its results stay what
// they were. (SYCL throws by itself.)
std::string cuda_last_error();
std::string hip_last_error();

}  // namespace femorax::native
