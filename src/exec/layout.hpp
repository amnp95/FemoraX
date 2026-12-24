#pragma once

// The order of a batch's per-element and per-point arrays (docs/design.md, "Memory and parallelism contract", rule 2).
// Hosts: a structure of arrays over the whole batch,
//   value[k * padded + e]                   per element,
//   value[k * NGP * padded + e * NGP + gp]  per point (one thread runs an element's points one after the other).
// Devices: the same within blocks of kBlock elements, one block after the other,
//   value[(e / B) * B * n + i * B + e % B]  with n values an element, i = k, or k * NGP + gp per point.
// The threads of a block run the same instruction at the same time and read whole cache lines, as with one array over
// the batch; but a block's values are neighbours in memory (few pages for each group of threads, where the plain order
// had one for every value), and the distances between them are constants the compiler puts into the instructions.

#include <Kokkos_Core.hpp>

#include <cstddef>
#include <cstdint>

#include "exec/assembly.hpp"
#include "physics/common/strided.hpp"

namespace femorax::exec::kernels {

using Index = std::int32_t;

inline constexpr bool kDeviceSpace = !Kokkos::SpaceAccessibility<Kokkos::HostSpace, Space::memory_space>::accessible;

// The threads that run in lockstep, as a constant (exec::simd_width() asks the backend: a batch is padded to it).
#if defined(KOKKOS_ENABLE_HIP)
inline constexpr Index kBlock = 64;
#else
inline constexpr Index kBlock = 32;
#endif

// The elements to allocate for: whole blocks.
template <bool Blocked = kDeviceSpace>
constexpr Index batch_rows(Index padded) {
  return Blocked ? (padded + kBlock - 1) / kBlock * kBlock : padded;
}

// Where value k of element e is, of n values per element.
template <class I = Index, bool Blocked = kDeviceSpace>
KOKKOS_INLINE_FUNCTION constexpr I value_at(int n, int k, Index e, Index padded) {
  if constexpr (Blocked) {
    const Index in = e & (kBlock - 1);
    return static_cast<I>(e - in) * n + k * kBlock + in;
  } else {
    return static_cast<I>(k) * padded + e;
  }
}

// Element e's N values.
template <int N, class T, bool Blocked = kDeviceSpace>
KOKKOS_INLINE_FUNCTION constexpr Strided<T> element_values(T* data, Index e, Index padded) {
  return {data + value_at<std::ptrdiff_t, Blocked>(N, 0, e, padded), Blocked ? static_cast<int>(kBlock) : static_cast<int>(padded)};
}

// Element e's NGP points, N values each.
template <int NGP, int N, class T, bool Blocked = kDeviceSpace>
KOKKOS_INLINE_FUNCTION constexpr PointArray<T> element_points(T* data, Index e, Index padded) {
  if constexpr (Blocked)
    return {data + value_at<std::ptrdiff_t, true>(NGP * N, 0, e, padded), NGP * static_cast<int>(kBlock), static_cast<int>(kBlock)};
  else
    return {data + static_cast<std::ptrdiff_t>(e) * NGP, NGP * static_cast<int>(padded), 1};
}

}  // namespace femorax::exec::kernels
