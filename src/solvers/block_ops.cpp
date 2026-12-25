#include "solvers/block_ops.hpp"

#include <algorithm>
#include <stdexcept>

#include "solvers/vector_ops.hpp"

namespace femorax::solvers {

namespace {

using Team = Kokkos::TeamPolicy<Space>::member_type;
using Scratch = Kokkos::View<double*, Space::scratch_memory_space, Kokkos::MemoryTraits<Kokkos::Unmanaged>>;

std::int64_t chunks_of(std::int64_t n) { return (n + VectorOps::kChunk - 1) / VectorOps::kChunk; }

// One level for k columns: out[col * nchunks + c] = sum over chunk c of column col of src (its columns stride apart),
// times w, one team per (chunk, column), lanes in the fixed order of VectorOps.
void reduce_block(const double* src, std::int64_t stride, const ConstVector& w, bool with_w, std::int64_t n, int k, int lanes,
                  double* out) {
  const std::int64_t nchunks = chunks_of(n);
  const std::int64_t C = VectorOps::kChunk;
  Kokkos::TeamPolicy<Space> policy(static_cast<int>(nchunks * k), lanes);
  policy.set_scratch_size(0, Kokkos::PerTeam(Scratch::shmem_size(lanes)));
  Kokkos::parallel_for(
      "solvers_reduce_block", policy, KOKKOS_LAMBDA(const Team& t) {
        Scratch lane_sum(t.team_scratch(0), t.team_size());
        const std::int64_t c = t.league_rank() / k;
        const int col = static_cast<int>(t.league_rank() % k);
        const std::int64_t begin = c * C;
        const std::int64_t len = (n - begin < C) ? n - begin : C;
        const int T = t.team_size();
        const int l = t.team_rank();
        double s = 0.0;
        for (std::int64_t j = l; j < len; j += T)
          s += with_w ? src[col * stride + begin + j] * w(begin + j) : src[col * stride + begin + j];
        lane_sum(l) = s;
        t.team_barrier();
        if (l == 0) {
          double total = 0.0;
          for (int j = 0; j < T; ++j) total += lane_sum(j);
          out[col * nchunks + c] = total;
        }
      });
}

}  // namespace

BlockOps::BlockOps(std::int64_t n, int max_columns, int lanes, const Pieces* pieces)
    : lanes_(lanes > 0 ? lanes : 1), max_columns_(max_columns), pieces_(pieces) {
  if (pieces_) weighted_ = Vector("block_weighted", static_cast<std::size_t>(std::max<std::int64_t>(n, 1)));
  const std::int64_t level1 = std::max<std::int64_t>(1, chunks_of(n));
  const auto mc = static_cast<std::size_t>(max_columns);
  partial_[0] = Vector("block_partial0", static_cast<std::size_t>(level1) * mc);
  partial_[1] = Vector("block_partial1", static_cast<std::size_t>(std::max<std::int64_t>(1, chunks_of(level1))) * mc);
  result_ = HostResult("block_result", mc);
}

void BlockOps::dots(const Block& V, int k, const ConstVector& w, std::vector<double>& h) const {
  h.assign(static_cast<std::size_t>(k), 0.0);
  if (k == 0) return;
  if (k > max_columns_) throw std::invalid_argument("BlockOps::dots: too many columns");
  const auto n = static_cast<std::int64_t>(w.extent(0));
  const auto finish = [&] {  // a multi-node run: every process joins the sums, in rank order
    if (pieces_) {
      if (pieces_->sums) pieces_->sums(h);
      else
        for (auto& x : h) x = pieces_->sum(x);
    }
  };
  if (n == 0) {
    finish();
    return;
  }
  // The owned equations' terms only (each shared equation counted once), as VectorOps::dot.
  if (pieces_) VectorOps::multiply(pieces_->owned, w, weighted_);
  std::int64_t len = chunks_of(n);
  int cur = 0;
  reduce_block(V.data(), static_cast<std::int64_t>(V.stride(1)), pieces_ ? ConstVector(weighted_) : w, true, n, k, lanes_,
               len > 1 ? partial_[cur].data() : result_.data());
  while (len > 1) {  // the last level writes where the host reads
    const std::int64_t next = chunks_of(len);
    reduce_block(partial_[cur].data(), len, w, false, len, k, lanes_, next > 1 ? partial_[cur ^ 1].data() : result_.data());
    len = next;
    cur ^= 1;
  }
  Space().fence("solvers_block_dots");
  for (int c = 0; c < k; ++c) h[static_cast<std::size_t>(c)] = result_(c);
  finish();
}

void BlockOps::combine(const Block& V, int k, const std::vector<double>& y, double a, const Vector& w) const {
  // The coefficients travel with the launch, up to kCombine columns a launch.
  for (int first = 0; first < k; first += kCombine) {
    const int columns = std::min(kCombine, k - first);
    Kokkos::Array<double, kCombine> coef{};
    for (int c = 0; c < columns; ++c) coef[static_cast<std::size_t>(c)] = a * y[static_cast<std::size_t>(first + c)];
    Kokkos::parallel_for(
        "solvers_block_combine", Kokkos::RangePolicy<Space, Kokkos::IndexType<std::int64_t>>(0, w.extent(0)),
        KOKKOS_LAMBDA(const std::int64_t i) {
          double s = 0.0;
          for (int c = 0; c < columns; ++c) s += coef[static_cast<std::size_t>(c)] * V(i, first + c);
          w(i) += s;
        });
  }
}

double BlockOps::host_dot(const std::vector<double>& v, const std::vector<double>& w, int lanes) {
  return VectorOps::host_dot(v, w, lanes);
}

}  // namespace femorax::solvers
