#include "solvers/vector_ops.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace femorax::solvers {

namespace {

using Team = Kokkos::TeamPolicy<Space>::member_type;
using Scratch = Kokkos::View<double*, Space::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

std::int64_t chunks_of(std::int64_t n) { return (n + VectorOps::kChunk - 1) / VectorOps::kChunk; }

// One level of K sums: out[j * nchunks + c] = sum j over chunk c of what terms(i, s) adds to s[j], in the fixed lane
// order described in the header.
template <int K, class Terms>
struct ChunkSums {
  Terms terms;
  double* out;
  std::int64_t n, nchunks;

  KOKKOS_INLINE_FUNCTION void operator()(const Team& t) const {
    const int T = t.team_size(), l = t.team_rank();
    Scratch lane_sum(t.team_scratch(0), static_cast<std::size_t>(K) * T);
    const std::int64_t c = t.league_rank(), begin = c * VectorOps::kChunk;
    const std::int64_t len = n - begin < VectorOps::kChunk ? n - begin : VectorOps::kChunk;
    double s[K] = {};
    for (std::int64_t k = l; k < len; k += T) terms(begin + k, s);
    for (int j = 0; j < K; ++j) lane_sum(j * T + l) = s[j];
    t.team_barrier();
    if (l != 0) return;
    for (int j = 0; j < K; ++j) {
      double total = 0.0;
      for (int m = 0; m < T; ++m) total += lane_sum(j * T + m);
      out[j * nchunks + c] = total;
    }
  }
};

template <int K>
struct PartialSums {  // the previous level's
  const double* x;
  std::int64_t nchunks;
  KOKKOS_INLINE_FUNCTION void operator()(std::int64_t i, double (&s)[K]) const {
    for (int j = 0; j < K; ++j) s[j] += x[j * nchunks + i];
  }
};

// owned: each equation's weight in a multi-node run (1 or 0); empty on one process.
struct Product {
  ConstVector x, y, owned;
  bool weighted;
  KOKKOS_INLINE_FUNCTION void operator()(std::int64_t i, double (&s)[1]) const {
    s[0] += weighted ? owned(i) * x(i) * y(i) : x(i) * y(i);
  }
};

struct Update {
  double a;
  ConstVector p, q, d;
  Vector x, r, z;
  ConstVector owned;
  bool weighted;
  KOKKOS_INLINE_FUNCTION void operator()(std::int64_t i, double (&s)[2]) const {
    x(i) += a * p(i);
    const double ri = r(i) + -a * q(i), zi = d(i) * ri;
    r(i) = ri;
    z(i) = zi;
    s[0] += weighted ? owned(i) * ri * ri : ri * ri;
    s[1] += weighted ? owned(i) * ri * zi : ri * zi;
  }
};

}  // namespace

VectorOps::VectorOps(std::int64_t n, int lanes, const Pieces* pieces)
    : lanes_(lanes > 0 ? lanes : 1), pieces_(pieces) {
  const std::int64_t level1 = std::max<std::int64_t>(1, chunks_of(n));
  partial_[0] = Vector("solvers_partial0", static_cast<std::size_t>(kMaxSums * level1));
  partial_[1] = Vector("solvers_partial1", static_cast<std::size_t>(kMaxSums * std::max<std::int64_t>(1, chunks_of(level1))));
  result_ = HostResult("solvers_result", kMaxSums);
}

// K sums over n entries, level by level; the last level writes them where the host reads them.
template <int K, class Terms>
void VectorOps::reduce(const Terms& terms, std::int64_t n, double (&sums)[K]) const {
  static_assert(K <= kMaxSums);
  if (K * chunks_of(n) > static_cast<std::int64_t>(partial_[0].extent(0)))
    throw std::invalid_argument("VectorOps: a vector of " + std::to_string(n) + " entries exceeds the capacity");
  auto level = [&](const auto& t, std::int64_t len, std::int64_t nchunks, double* out) {
    Kokkos::TeamPolicy<Space> policy(static_cast<int>(nchunks), lanes_);
    policy.set_scratch_size(0, Kokkos::PerTeam(Scratch::shmem_size(static_cast<std::size_t>(K) * lanes_)));
    Kokkos::parallel_for("solvers_reduce_chunks", policy, ChunkSums<K, std::decay_t<decltype(t)>>{t, out, len, nchunks});
  };
  for (double& s : sums) s = 0.0;
  if (n > 0) {
    std::int64_t nchunks = chunks_of(n);
    int cur = 0;
    level(terms, n, nchunks, nchunks > 1 ? partial_[cur].data() : result_.data());
    while (nchunks > 1) {
      const std::int64_t next = chunks_of(nchunks);
      level(PartialSums<K>{partial_[cur].data(), nchunks}, nchunks, next, next > 1 ? partial_[cur ^ 1].data() : result_.data());
      nchunks = next;
      cur ^= 1;
    }
    Space().fence("solvers_reduce");
    for (int j = 0; j < K; ++j) sums[j] = result_(j);
  }
  if (!pieces_) return;  // a multi-node run: every process joins the sums (docs/design.md, "Multi-node: the plan")
  if (K > 1 && pieces_->sums) {
    std::vector<double> all(sums, sums + K);
    pieces_->sums(all);
    std::copy(all.begin(), all.end(), sums);
  } else {
    for (double& s : sums) s = pieces_->sum(s);
  }
}

double VectorOps::dot(const ConstVector& x, const ConstVector& y) const {
  double s[1];
  reduce(Product{x, y, pieces_ ? pieces_->owned : ConstVector(), pieces_ != nullptr},
         static_cast<std::int64_t>(x.extent(0)), s);
  return s[0];
}

VectorOps::ResidualSums VectorOps::cg_update(double a, const ConstVector& p, const ConstVector& q, const ConstVector& d,
                                             const Vector& x, const Vector& r, const Vector& z) const {
  double s[2];
  reduce(Update{a, p, q, d, x, r, z, pieces_ ? pieces_->owned : ConstVector(), pieces_ != nullptr},
         static_cast<std::int64_t>(x.extent(0)), s);
  return {s[0], s[1]};
}

double VectorOps::norm2(const ConstVector& x) const { return std::sqrt(dot(x, x)); }

// Launched like a kernel: a deep_copy without an execution space waits for the device, before and after.
void VectorOps::fill(const Vector& y, double a) { Kokkos::deep_copy(Space(), y, a); }

void VectorOps::copy(const ConstVector& x, const Vector& y) { Kokkos::deep_copy(Space(), y, x); }

void VectorOps::scale(double a, const ConstVector& x, const Vector& y) {
  Kokkos::parallel_for(
      "solvers_scale", Kokkos::RangePolicy<Space, Kokkos::IndexType<std::int64_t>>(0, x.extent(0)),
      KOKKOS_LAMBDA(const std::int64_t i) { y(i) = a * x(i); });
}

void VectorOps::axpy(double a, const ConstVector& x, const Vector& y) {
  Kokkos::parallel_for(
      "solvers_axpy", Kokkos::RangePolicy<Space, Kokkos::IndexType<std::int64_t>>(0, x.extent(0)),
      KOKKOS_LAMBDA(const std::int64_t i) { y(i) += a * x(i); });
}

void VectorOps::xpay(const ConstVector& x, double a, const Vector& y) {
  Kokkos::parallel_for(
      "solvers_xpay", Kokkos::RangePolicy<Space, Kokkos::IndexType<std::int64_t>>(0, x.extent(0)),
      KOKKOS_LAMBDA(const std::int64_t i) { y(i) = x(i) + a * y(i); });
}

void VectorOps::multiply(const ConstVector& d, const ConstVector& x, const Vector& y) {
  Kokkos::parallel_for(
      "solvers_multiply", Kokkos::RangePolicy<Space, Kokkos::IndexType<std::int64_t>>(0, x.extent(0)),
      KOKKOS_LAMBDA(const std::int64_t i) { y(i) = d(i) * x(i); });
}

void VectorOps::reciprocal(const ConstVector& d, const Vector& y) {
  Kokkos::parallel_for(
      "solvers_reciprocal", Kokkos::RangePolicy<Space, Kokkos::IndexType<std::int64_t>>(0, d.extent(0)),
      KOKKOS_LAMBDA(const std::int64_t i) { y(i) = 1.0 / d(i); });
}

double VectorOps::host_dot(const std::vector<double>& x, const std::vector<double>& y, int lanes) {
  auto level = [&](const std::vector<double>& a, const std::vector<double>* b) {
    const auto n = static_cast<std::int64_t>(a.size());
    std::vector<double> out(static_cast<std::size_t>(chunks_of(n)));
    for (std::int64_t c = 0; c < static_cast<std::int64_t>(out.size()); ++c) {
      const std::int64_t begin = c * kChunk, len = std::min(kChunk, n - begin);
      std::vector<double> lane(static_cast<std::size_t>(lanes), 0.0);
      for (int l = 0; l < lanes; ++l)
        for (std::int64_t k = l; k < len; k += lanes)
          lane[l] += b ? a[begin + k] * (*b)[begin + k] : a[begin + k];
      double total = 0.0;
      for (int l = 0; l < lanes; ++l) total += lane[l];
      out[c] = total;
    }
    return out;
  };
  if (x.empty()) return 0.0;
  std::vector<double> p = level(x, &y);
  while (p.size() > 1) p = level(p, nullptr);
  return p[0];
}

const char* to_string(Symmetry s) {
  switch (s) {
    case Symmetry::SymmetricPositiveDefinite: return "SymmetricPositiveDefinite";
    case Symmetry::Symmetric: return "Symmetric";
    case Symmetry::General: break;
  }
  return "General";
}

}  // namespace femorax::solvers
