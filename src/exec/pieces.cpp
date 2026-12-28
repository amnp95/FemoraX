#include "exec/pieces.hpp"

#include <algorithm>
#include <map>
#include <utility>

namespace femorax::exec {

namespace {
template <class T>
Kokkos::View<T*, PieceExchange::Space> upload(const char* label, const std::vector<T>& h) {
  Kokkos::View<T*, PieceExchange::Space> d(label, h.size());
  auto m = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < h.size(); ++i) m(i) = h[i];
  Kokkos::deep_copy(d, m);
  return d;
}
constexpr bool kHostAccessible =
    Kokkos::SpaceAccessibility<Kokkos::HostSpace, PieceExchange::Space::memory_space>::accessible;

// Memory that MPI reads and writes on the device: a block of its own of 2 MB or more. CUDA cuts smaller ones out of blocks that
// they share with other arrays, and on Grace Hopper (64 KB pages, UCX) the network card refused such a buffer of 1.2 KB that
// lay across a page's end ("ibv_reg_dmabuf_mr failed: Invalid argument"), which ended the run.
Kokkos::View<double*, PieceExchange::Space> message_buffer(const char* label, std::size_t n) {
  constexpr std::size_t kOwnBlock = (std::size_t{1} << 21) / sizeof(double);
  if (kHostAccessible || n == 0) return Kokkos::View<double*, PieceExchange::Space>(label, n);
  const Kokkos::View<double*, PieceExchange::Space> block(label, std::max(n, kOwnBlock));
  return Kokkos::subview(block, std::pair<std::size_t, std::size_t>(0, n));
}
}  // namespace

PieceExchange::PieceExchange(const parallel::Comm& comm, const compile::Subdomain& sd)
    : comm_(comm) {
  // The concatenated lists, peer by peer; each shared equation's sources in piece order.
  offset_.push_back(0);
  std::map<std::int32_t, std::vector<std::pair<int, std::int64_t>>> sources;  // local equation -> (piece, source)
  for (std::size_t j = 0; j < sd.neighbour.size(); ++j) {
    peer_.push_back(sd.neighbour[j]);
    const auto& list = sd.shared[j];
    for (std::size_t t = 0; t < list.size(); ++t) {
      const auto at = static_cast<std::int64_t>(host_send_idx_.size());
      host_send_idx_.push_back(list[t]);
      sources[list[t]].emplace_back(sd.neighbour[j], at);
    }
    offset_.push_back(static_cast<std::int64_t>(host_send_idx_.size()));
  }
  host_comb_start_.push_back(0);
  for (auto& [lq, src] : sources) {
    src.emplace_back(sd.id, -1);
    std::sort(src.begin(), src.end());
    host_comb_eq_.push_back(lq);
    for (const auto& s : src) host_comb_src_.push_back(s.second);
    host_comb_start_.push_back(static_cast<std::int32_t>(host_comb_src_.size()));
  }
  send_idx_ = upload("piece_send_idx", host_send_idx_);
  comb_eq_ = upload("piece_comb_eq", host_comb_eq_);
  comb_start_ = upload("piece_comb_start", host_comb_start_);
  comb_src_ = upload("piece_comb_src", host_comb_src_);
  send_buf_ = message_buffer("piece_send", host_send_idx_.size());
  recv_buf_ = message_buffer("piece_recv", host_send_idx_.size());
  host_send_ = Kokkos::create_mirror_view(send_buf_);
  host_recv_ = Kokkos::create_mirror_view(recv_buf_);
}

void PieceExchange::exchange_buffers() {
  std::vector<parallel::Comm::Message> sends, receives;
  const bool direct = kHostAccessible || comm_.device_aware();
  double* sb = direct ? send_buf_.data() : host_send_.data();
  double* rb = direct ? recv_buf_.data() : host_recv_.data();
  if (!direct) Kokkos::deep_copy(host_send_, send_buf_);
  for (std::size_t j = 0; j < peer_.size(); ++j) {
    const std::int64_t n = offset_[j + 1] - offset_[j];
    sends.push_back({peer_[j], sb + offset_[j], n});
    receives.push_back({peer_[j], rb + offset_[j], n});
  }
  comm_.exchange(sends, receives);
  if (!direct) Kokkos::deep_copy(recv_buf_, host_recv_);
}

void PieceExchange::sum(const Vec& x) {
  if (peer_.empty()) return;
  const auto idx = send_idx_;
  const auto sb = send_buf_;
  Kokkos::parallel_for(
      "piece_pack", Kokkos::RangePolicy<Space>(0, idx.extent(0)), KOKKOS_LAMBDA(const std::int64_t t) { sb(t) = x(idx(t)); });
  Kokkos::fence("piece_pack");
  exchange_buffers();
  const auto eq = comb_eq_;
  const auto start = comb_start_;
  const auto src = comb_src_;
  const auto rb = recv_buf_;
  Kokkos::parallel_for(
      "piece_sum", Kokkos::RangePolicy<Space>(0, eq.extent(0)), KOKKOS_LAMBDA(const std::int64_t i) {
        const std::int32_t q = eq(i);
        double s = 0.0;
        for (std::int32_t t = start(i); t < start(i + 1); ++t) s += src(t) < 0 ? x(q) : rb(src(t));
        x(q) = s;
      });
  Kokkos::fence("piece_sum");
}

void PieceExchange::sum(std::vector<double>& x) const {
  if (peer_.empty()) return;
  std::vector<double> sb(host_send_idx_.size()), rb(host_send_idx_.size());
  for (std::size_t t = 0; t < sb.size(); ++t) sb[t] = x[static_cast<std::size_t>(host_send_idx_[t])];
  std::vector<parallel::Comm::Message> sends, receives;
  for (std::size_t j = 0; j < peer_.size(); ++j) {
    const std::int64_t n = offset_[j + 1] - offset_[j];
    sends.push_back({peer_[j], sb.data() + offset_[j], n});
    receives.push_back({peer_[j], rb.data() + offset_[j], n});
  }
  comm_.exchange(sends, receives);
  for (std::size_t i = 0; i < host_comb_eq_.size(); ++i) {
    const auto q = static_cast<std::size_t>(host_comb_eq_[i]);
    double s = 0.0;
    for (std::int32_t t = host_comb_start_[i]; t < host_comb_start_[i + 1]; ++t)
      s += host_comb_src_[static_cast<std::size_t>(t)] < 0 ? x[q] : rb[static_cast<std::size_t>(host_comb_src_[static_cast<std::size_t>(t)])];
    x[q] = s;
  }
}

}  // namespace femorax::exec
