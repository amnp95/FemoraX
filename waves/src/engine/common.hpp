// Types and small helpers of the parallel part.
#pragma once
#include <array>
#include <stdexcept>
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

// A table of six indices, the first one fastest. Kokkos counts the places inside a view in 32 bits on NVIDIA; these
// tables grow beyond that.
template <class T>
struct Table {
  T* data = nullptr;
  long extent[6] = {}, stride[6] = {};
  KOKKOS_FUNCTION T& operator()(long a, long b, long c, long d, long e, long f) const { return data[a * stride[0] + b * stride[1] + c * stride[2] + d * stride[3] + e * stride[4] + f * stride[5]]; }
};

template <class T>
class TableStore {
 public:
  TableStore() = default;
  ~TableStore() { release(); }
  TableStore(const TableStore&) = delete;
  TableStore& operator=(const TableStore&) = delete;
  void release() {
    if (table.data) Kokkos::fence(), Kokkos::kokkos_free<Mem>(table.data);
    table = {}, capacity_ = 0;
  }
  void reserve(const char* name, size_t count) {
    if (count <= capacity_) return;
    release();
    capacity_ = count;
    table.data = static_cast<T*>(Kokkos::kokkos_malloc<Mem>(name, count * sizeof(T)));
  }
  // New extents, within what was reserved; the index `fastest` runs fastest, then the others in order, those before it
  // last. The contents are undefined.
  const Table<T>& shape(std::array<long, 6> n, int fastest = 0) {
    size_t all = 1;
    for (int j = 0; j < 6; ++j) {
      const int i = (j + fastest) % 6;
      table.extent[i] = n[i], table.stride[i] = long(all), all *= size_t(n[i]);
    }
    if (all > capacity_) throw std::logic_error("a table is larger than planned");
    return table;
  }
  Table<T> table;

 private:
  size_t capacity_ = 0;
};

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
  Plan::Steps steps;       // of the wavenumber
  double wavenumbers;      // most of any frequency and depth
  double place(double r) const { return a * r + b * std::asinh(r / h); }
};
inline constexpr int kTaps = 18, kFiner = 8;  // the filter from the coarse to the fine nodes

}  // namespace fwaves
