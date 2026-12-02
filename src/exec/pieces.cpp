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
}  // namespace

PieceExchange::PieceExchange(const parallel::Comm& comm, const compile::Subdomain& sd, std::int32_t local_equations)
    : comm_(comm), local_equations_(local_equations) {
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
  send_buf_ = Vec("piece_send", host_send_idx_.size());
  recv_buf_ = Vec("piece_recv", host_send_idx_.size());
  host_send_ = Kokkos::create_mirror_view(send_buf_);
  host_recv_ = Kokkos::create_mirror_view(recv_buf_);
  // The recorders' gather.
  global_equations_ = sd.global.num_equations;
  global_size_ = sd.global.num_slots;
  for (std::int32_t q = 0; q < local_equations; ++q)
    if (sd.owned_equation[static_cast<std::size_t>(q)]) {
      owned_local_.push_back(q);
      owned_global_.push_back(sd.global_equation[static_cast<std::size_t>(q)]);
    }
  slot_global_ = sd.global_slot;
  host_global_.assign(static_cast<std::size_t>(global_size_), 0.0);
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

void PieceExchange::gather_global(const Vec& local, const Vec& global) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), local);
  std::fill(host_global_.begin(), host_global_.end(), 0.0);
  for (std::size_t i = 0; i < owned_local_.size(); ++i)
    host_global_[static_cast<std::size_t>(owned_global_[i])] = h(static_cast<std::size_t>(owned_local_[i]));
  if (static_cast<std::int64_t>(h.extent(0)) > local_equations_)
    for (std::size_t k = 0; k < slot_global_.size(); ++k)
      host_global_[static_cast<std::size_t>(global_equations_ + slot_global_[k])] =
          h(static_cast<std::size_t>(local_equations_) + k);
  comm_.sum(host_global_);  // one piece gives each value, the others 0
  auto g = Kokkos::create_mirror_view(global);
  for (std::size_t i = 0; i < host_global_.size(); ++i) g(i) = host_global_[i];
  Kokkos::deep_copy(global, g);
}

}  // namespace femorax::exec
