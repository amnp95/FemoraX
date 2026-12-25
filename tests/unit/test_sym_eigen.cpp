// The largest eigenvalue of a small symmetric matrix (physics/common/sym_eigen.hpp) against matrices whose
// spectrum is known: Q diag(lambda) Q^T with random orthogonal Q, a chain of springs, and degenerate cases.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <numbers>
#include <random>
#include <vector>

#include "physics/common/sym_eigen.hpp"

namespace {

// The largest error over 100 random Q, relative to the largest |lambda|, and how far below the largest eigenvalue
// the result fell.
template <int N>
void check_spectrum(const std::function<double(int, std::mt19937_64&)>& lambda) {
  std::mt19937_64 gen(N);
  std::normal_distribution<double> normal;
  for (int trial = 0; trial < 100; ++trial) {
    double Q[N][N], A[N][N], lam[N], packed[N * (N + 1) / 2];
    for (auto& row : Q)
      for (double& q : row) q = normal(gen);
    for (int j = 0; j < N; ++j) {  // Gram-Schmidt, twice
      for (int pass = 0; pass < 2; ++pass)
        for (int k = 0; k < j; ++k) {
          double dot = 0.0;
          for (int i = 0; i < N; ++i) dot += Q[i][j] * Q[i][k];
          for (int i = 0; i < N; ++i) Q[i][j] -= dot * Q[i][k];
        }
      double norm = 0.0;
      for (int i = 0; i < N; ++i) norm += Q[i][j] * Q[i][j];
      for (int i = 0; i < N; ++i) Q[i][j] /= std::sqrt(norm);
    }
    for (int i = 0; i < N; ++i) lam[i] = lambda(i, gen);
    double largest = lam[0], scale = 0.0;
    for (const double l : lam) {
      largest = std::max(largest, l);
      scale = std::max(scale, std::abs(l));
    }
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) {
        A[i][j] = 0.0;
        for (int k = 0; k < N; ++k) A[i][j] += Q[i][k] * lam[k] * Q[j][k];
        if (j <= i) packed[i * (i + 1) / 2 + j] = A[i][j];
      }
    const double got = femorax::max_eigenvalue_symmetric(A);
    EXPECT_NEAR(got, largest, 1e-13 * scale);
    EXPECT_EQ(femorax::max_eigenvalue_packed<N>(packed), got);
  }
}

template <int N>
void check_all() {
  std::uniform_real_distribution<double> u;
  check_spectrum<N>([&](int, auto& g) { return 1e7 * u(g); });
  check_spectrum<N>([&](int, auto& g) { return 2.0 * u(g) - 1.0; });                   // indefinite
  check_spectrum<N>([&](int, auto& g) { return -3e-9 * u(g); });                       // negative
  check_spectrum<N>([](int i, auto&) { return i < N / 2 ? 0.0 : 5e12; });              // repeated, and rigid modes
  check_spectrum<N>([](int i, auto&) { return i < 3 ? 40.0 * (1 - i * 1e-15) : 1.0; });  // nearly repeated
  check_spectrum<N>([](int i, auto&) { return std::pow(10.0, -i); });                  // many decades
}

TEST(SymEigen, KnownSpectra) {
  check_all<3>();
  check_all<12>();
  check_all<24>();
}

TEST(SymEigen, ClosedForms) {
  constexpr int N = 24;  // unit springs and masses, both ends fixed: 4 sin^2(N pi / (2 (N + 1)))
  double chain[N][N] = {};
  for (int i = 0; i < N; ++i) {
    chain[i][i] = 2.0;
    if (i > 0) chain[i][i - 1] = chain[i - 1][i] = -1.0;
  }
  const double half = std::sin(N * std::numbers::pi / (2.0 * (N + 1)));
  EXPECT_NEAR(femorax::max_eigenvalue_symmetric(chain), 4.0 * half * half, 1e-14);

  double zero[4][4] = {};
  EXPECT_EQ(femorax::max_eigenvalue_symmetric(zero), 0.0);
  double identity[4][4] = {};
  for (int i = 0; i < 4; ++i) identity[i][i] = -2.5;
  EXPECT_EQ(femorax::max_eigenvalue_symmetric(identity), -2.5);
  double swap[2][2] = {{0.0, 3.0}, {3.0, 0.0}};
  EXPECT_NEAR(femorax::max_eigenvalue_symmetric(swap), 3.0, 1e-14);
  double one[1][1] = {{7.0}};
  EXPECT_EQ(femorax::max_eigenvalue_symmetric(one), 7.0);
  double diagonal[3][3] = {{1.0, 0.0, 0.0}, {0.0, 9.0, 0.0}, {0.0, 0.0, 4.0}};
  EXPECT_EQ(femorax::max_eigenvalue_symmetric(diagonal), 9.0);
}

}  // namespace
