// Types and small helpers of the parallel part.
#pragma once
#include <string>
#include <vector>

#include "engine/matmul.hpp"
#include "engine/plan.hpp"

namespace fwaves {

using Left = Kokkos::LayoutLeft;
template <class T>
using V1 = Kokkos::View<T*, Mem>;
template <class T>
using V2 = Kokkos::View<T**, Left, Mem>;
template <class T>
using V3 = Kokkos::View<T***, Left, Mem>;
template <class T>
using V6 = Kokkos::View<T******, Left, Mem>;

template <class T>
V1<T> to_device(const std::vector<T>& x, const std::string& name) {
  V1<T> v(Kokkos::view_alloc(name, Kokkos::WithoutInitializing), x.size());
  Kokkos::deep_copy(v, Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(x.data(), x.size()));
  return v;
}

// The work space of one iteration: its own on a device, its thread's on a host.
KOKKOS_INLINE_FUNCTION int work_slot(int i) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
  return i;
#else
  (void)i;
  return Exec::impl_hardware_thread_id();
#endif
}

struct Clock {
  Kokkos::Timer t;
  double lap() {
    Kokkos::fence();
    const double s = t.seconds();
    t.reset();
    return s;
  }
};

inline constexpr int kLanes = 64;  // most frequencies of a batch

// Frequencies and source depths that are done together.
struct Part {
  int first, n;            // frequencies
  int depth0, depths;      // source depths
  double a, b, h;          // places in the distance table: s(r) = a r + b asinh(r / h)
  double s0;               // s of the first coarse node
  int coarse, fine;        // nodes; fine node q lies at s0 + kTaps / 2 - 1 + q / kFiner
  double dk;               // wavenumber step
  double wavenumbers;      // most of any frequency and depth
  double place(double r) const { return a * r + b * std::asinh(r / h); }
};
inline constexpr int kTaps = 18, kFiner = 8;  // the filter from the coarse to the fine nodes

}  // namespace fwaves
