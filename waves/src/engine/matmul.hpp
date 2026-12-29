// C += A B and C^T += A B for matrices stored column by column (docs/method.md, "Everything is a matrix product").
#pragma once
#include <Kokkos_Core.hpp>
#ifdef FW_CUBLAS
#include <cublas_v2.h>
#endif
#include <algorithm>
#include <stdexcept>

#if defined(_OPENMP) && !defined(__CUDACC__)
#define FW_SIMD _Pragma("omp simd")
#else
#define FW_SIMD
#endif

namespace fwaves {

using Exec = Kokkos::DefaultExecutionSpace;
using Mem = Exec::memory_space;
inline constexpr bool kDevice = !Kokkos::SpaceAccessibility<Kokkos::HostSpace, Mem>::accessible;

class MatMul {
 public:
  MatMul() {
#ifdef FW_CUBLAS
    if (cublasCreate(&handle_) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS did not start");
    cublasSetStream(handle_, Exec().cuda_stream());
#endif
  }
  ~MatMul() {
#ifdef FW_CUBLAS
    cublasDestroy(handle_);
#endif
  }
  MatMul(const MatMul&) = delete;
  MatMul& operator=(const MatMul&) = delete;

  // A is m x n (leading size la), B is n x columns (lb), C is m x columns (lc).
  void add(int m, long columns, int n, const double* A, long la, const double* B, long lb, double* C, long lc) const {
    if (m <= 0 || n <= 0 || columns <= 0) return;
#ifdef FW_CUBLAS
    for (long c = 0; c < columns; c += kMost) gemm(CUBLAS_OP_N, m, int(std::min(columns - c, kMost)), n, A, la, B + c * lb, lb, C + c * lc, lc);
#else
    if constexpr (kDevice) {
      Kokkos::parallel_for("product", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, columns * m), KOKKOS_LAMBDA(long i) {
        const long r = i % m, c = i / m;
        double s = 0;
        for (int k = 0; k < n; ++k) s += A[r + k * la] * B[k + c * lb];
        C[r + c * lc] += s;
      });
    } else {
      constexpr int R = 96, W = 4;  // rows and columns that stay in the first cache
      const long rows = (m + R - 1) / R, groups = (columns + W - 1) / W;
      Kokkos::parallel_for("product", Kokkos::RangePolicy<Exec, Kokkos::Schedule<Kokkos::Dynamic>, Kokkos::IndexType<long>>(0, rows * groups), KOKKOS_LAMBDA(long t) {
        const long c0 = (t % groups) * W, r0 = (t / groups) * R;
        const int nr = int(std::min<long>(R, m - r0)), nc = int(std::min<long>(W, columns - c0));
        double y[W][R] = {};
        for (int k = 0; k < n; ++k) {
          const double* a = A + r0 + k * la;
          if (nc == W) {
            const double b0 = B[k + c0 * lb], b1 = B[k + (c0 + 1) * lb], b2 = B[k + (c0 + 2) * lb], b3 = B[k + (c0 + 3) * lb];
            FW_SIMD
            for (int i = 0; i < nr; ++i) {
              y[0][i] += a[i] * b0;
              y[1][i] += a[i] * b1;
              y[2][i] += a[i] * b2;
              y[3][i] += a[i] * b3;
            }
          } else {
            for (int c = 0; c < nc; ++c) {
              const double b = B[k + (c0 + c) * lb];
            FW_SIMD
              for (int i = 0; i < nr; ++i) y[c][i] += a[i] * b;
            }
          }
        }
        for (int c = 0; c < nc; ++c)
          for (int i = 0; i < nr; ++i) C[r0 + i + (c0 + c) * lc] += y[c][i];
      });
    }
#endif
  }

  // The same product with C stored row by row: C is columns x m (lc). For devices.
  void add_to_rows(int m, long columns, int n, const double* A, long la, const double* B, long lb, double* C, long lc) const {
    if (m <= 0 || n <= 0 || columns <= 0) return;
#ifdef FW_CUBLAS
    for (long c = 0; c < columns; c += kMost) gemm(CUBLAS_OP_T, int(std::min(columns - c, kMost)), m, n, B + c * lb, lb, A, la, C + c, lc);
#else
    Kokkos::parallel_for("product", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, columns * m), KOKKOS_LAMBDA(long i) {
      const long c = i % columns, r = i / columns;
      double s = 0;
      for (int k = 0; k < n; ++k) s += A[r + k * la] * B[k + c * lb];
      C[c + r * lc] += s;
    });
#endif
  }

 private:
#ifdef FW_CUBLAS
  static constexpr long kMost = 1L << 24;  // columns in one call
  void gemm(cublasOperation_t op, int rows, int columns, int n, const double* A, long la, const double* B, long lb, double* C, long lc) const {
    const double one = 1.0;
    if (cublasDgemm(handle_, op, op, rows, columns, n, &one, A, int(la), B, int(lb), &one, C, int(lc)) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS: a matrix product failed");
  }
  cublasHandle_t handle_{};
#endif
};

}  // namespace fwaves
