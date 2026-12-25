#pragma once

// Vector kernels for the solvers, with deterministic reductions.
//
// Kokkos' parallel_reduce sums in an order that depends on the number of threads, so a dot
// product could change in the last bit between a 1-thread and an 8-thread run. These
// reductions fix the order instead:
//   - the vector is cut into chunks of kChunk entries, in index order;
//   - a team of T lanes (the caller passes exec::simd_width(): 1 on CPU backends, the warp
//     or wavefront on GPUs) reduces one chunk: lane l sums entries l, l + T, l + 2T, ... of the chunk in
//     index order, then lane 0 adds the T lane sums in lane order;
//   - the chunk sums are reduced the same way, level by level, until one value is left.
// The order depends only on n and T, never on how many threads run: bit-identical for any
// thread count on a backend (host_dot reproduces it exactly, for tests).
//
// Everything is allocated in the constructor (CLAUDE.md, memory contract); the reductions
// return their values to the host, written by the last level into memory both can reach.

#include <cstdint>
#include <type_traits>
#include <vector>

#include "solvers/linear_solver.hpp"

namespace femorax::solvers {

// Memory the device writes and the host reads after a fence, without a copy (host memory on host backends).
using HostResult = Kokkos::View<double*, Kokkos::SharedHostPinnedSpace>;

class VectorOps {
 public:
  // A GPU has enough threads for shorter chunks (20 CG iterations over 182,640 equations on an H200: 2.8 ms, 3.8 with
  // 2,048); a host gains nothing from them and keeps its order.
  static constexpr std::int64_t kChunk = std::is_same_v<Space::memory_space, Kokkos::HostSpace> ? 2048 : 512;

  // For vectors of up to n entries; lanes = exec::simd_width() (src/solvers does not depend
  // on src/exec, which uses the solvers).
  VectorOps(std::int64_t n, int lanes, const Pieces* pieces = nullptr);

  int lanes() const { return lanes_; }

  double dot(const ConstVector& x, const ConstVector& y) const;
  double norm2(const ConstVector& x) const;  // sqrt(dot(x, x))

  // CG's vector work after its step length, in one pass over the vectors and one answer to wait for, not four and two:
  // x += a p, r -= a q, z = d .* r (a diagonal preconditioner), and r . r and r . z. On a host the bits
  // of the separate calls; a GPU's sums may differ from theirs in the last bit, but repeat from run to run.
  struct ResidualSums {
    double rr, rz;
  };
  ResidualSums cg_update(double a, const ConstVector& p, const ConstVector& q, const ConstVector& d, const Vector& x,
                         const Vector& r, const Vector& z) const;

  // Element-wise, no reductions (order-free, so trivially deterministic).
  static void fill(const Vector& y, double a);                                // y = a
  static void copy(const ConstVector& x, const Vector& y);                    // y = x
  static void scale(double a, const ConstVector& x, const Vector& y);         // y = a x
  static void axpy(double a, const ConstVector& x, const Vector& y);          // y += a x
  static void xpay(const ConstVector& x, double a, const Vector& y);          // y = x + a y
  static void multiply(const ConstVector& d, const ConstVector& x, const Vector& y);  // y = d .* x
  static void reciprocal(const ConstVector& d, const Vector& y);              // y = 1 / d

  // The reduction order above, on the host, for tests.
  static double host_dot(const std::vector<double>& x, const std::vector<double>& y, int lanes);

 private:
  static constexpr int kMaxSums = 2;
  template <int K, class Terms>
  void reduce(const Terms& terms, std::int64_t n, double (&sums)[K]) const;

  int lanes_;
  Vector partial_[2];  // chunk sums of the current and the next level
  HostResult result_;  // the last level's
  const Pieces* pieces_ = nullptr;  // a multi-node run: the owned equations' terms, then the processes' sum
};

}  // namespace femorax::solvers
