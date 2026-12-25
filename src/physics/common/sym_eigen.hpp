#pragma once

// Largest eigenvalue of a small symmetric matrix, fixed size, no heap (physics layer): Householder reflections to
// tridiagonal form (Golub & Van Loan, Algorithm 8.3.1), then bisection on the signs of the leading minors of x I - T.
// Accurate to rounding, repeated eigenvalues included (a regular brick's largest frequency is repeated, where power
// iteration would converge slowly), deterministic, and about 25 times less arithmetic than Jacobi rotations at N = 24.

#include <cmath>

#include "physics/macros.hpp"

namespace femorax {

// Reads and overwrites the lower triangle A(i, j), j <= i (references). Returns the largest eigenvalue, from above:
// x I - T is positive definite (to rounding) at the value returned.
template <int N, class Lower>
FEMORAX_HD inline double max_eigenvalue_lower(const Lower& A) {
  double d[N], e[N], v[N], p[N];  // T's diagonal and off-diagonal (e[k] >= 0 couples k and k + 1); a reflection
  double norm_sq = 0.0;
  for (int i = 0; i < N; ++i)
    for (int j = 0; j <= i; ++j) norm_sq += A(i, j) * A(i, j);
  const double negligible = 1e-34 * norm_sq;  // a column's remainder that moves no eigenvalue by a rounding error

  for (int k = 0; k + 1 < N; ++k) {
    d[k] = A(k, k);
    const double x0 = A(k + 1, k);
    double rest = 0.0;
    for (int i = k + 2; i < N; ++i) rest += A(i, k) * A(i, k);
    if (rest <= negligible) {
      e[k] = std::abs(x0);
      continue;
    }
    // Reflect column k onto its first entry: (I - beta v v^T) x = -+|x| e_1.
    e[k] = std::sqrt(x0 * x0 + rest);
    v[k + 1] = x0 >= 0.0 ? x0 + e[k] : x0 - e[k];
    for (int i = k + 2; i < N; ++i) v[i] = A(i, k);
    const double beta = 1.0 / (e[k] * std::abs(v[k + 1]));
    // A <- A - v w^T - w v^T on the remaining rows, w = p - (beta p^T v / 2) v, p = beta A v.
    for (int i = k + 1; i < N; ++i) p[i] = 0.0;
    for (int i = k + 1; i < N; ++i) {
      double sum = A(i, i) * v[i];
      for (int j = k + 1; j < i; ++j) {
        sum += A(i, j) * v[j];
        p[j] += A(i, j) * v[i];
      }
      p[i] += sum;
    }
    double pv = 0.0;
    for (int i = k + 1; i < N; ++i) {
      p[i] *= beta;
      pv += p[i] * v[i];
    }
    const double half = 0.5 * beta * pv;
    for (int i = k + 1; i < N; ++i) p[i] -= half * v[i];
    for (int i = k + 1; i < N; ++i)
      for (int j = k + 1; j <= i; ++j) A(i, j) -= v[i] * p[j] + p[i] * v[j];
  }
  d[N - 1] = A(N - 1, N - 1);

  // lo <= lambda_max <= hi: the largest diagonal entry and Gershgorin's bound.
  double lo = d[0], hi = d[0], least = d[0];
  for (int i = 0; i < N; ++i) {
    const double bound = d[i] + (i > 0 ? e[i - 1] : 0.0) + (i + 1 < N ? e[i] : 0.0);
    lo = d[i] > lo ? d[i] : lo;
    hi = bound > hi ? bound : hi;
    least = d[i] < least ? d[i] : least;
  }
  if (!(hi > lo)) return hi;
  // The minors of (x I - T) / (hi - least), whose entries are at most 1: no overflow.
  const double scale = 1.0 / (hi - least);
  for (int i = 0; i + 1 < N; ++i) e[i] = (e[i] * scale) * (e[i] * scale);
  for (int it = 0; it < 64 && hi - lo > 4e-16 * std::abs(hi); ++it) {
    const double x = 0.5 * (lo + hi);
    double before = 1.0, minor = (x - d[0]) * scale;
    for (int i = 1; i < N && minor > 0.0; ++i) {
      const double next = (x - d[i]) * scale * minor - e[i - 1] * before;
      before = minor;
      minor = next;
    }
    if (minor > 0.0) {
      hi = x;
    } else {
      lo = x;
    }
  }
  return hi;
}

template <int N>
FEMORAX_HD inline double max_eigenvalue_symmetric(double (&A)[N][N]) {
  return max_eigenvalue_lower<N>([&](int i, int j) -> double& { return A[i][j]; });
}

// The lower triangle packed by rows, N (N + 1) / 2 values.
template <int N>
FEMORAX_HD inline double max_eigenvalue_packed(double* a) {
  return max_eigenvalue_lower<N>([=](int i, int j) -> double& { return a[i * (i + 1) / 2 + j]; });
}

}  // namespace femorax
