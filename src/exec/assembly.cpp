#include "exec/assembly.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace femorax::exec {

namespace {

constexpr bool kDeviceSpace = !Kokkos::SpaceAccessibility<Kokkos::HostSpace, Space::memory_space>::accessible;
constexpr std::int64_t kShortTarget = 16;  // targets with at most this many slots are never split

template <class T>
Kokkos::View<T*, Space> upload(const char* name, const std::vector<T>& v) {
  Kokkos::View<T*, Space> d(std::string(name), v.size());
  auto h = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < v.size(); ++i) h(i) = v[i];
  Kokkos::deep_copy(d, h);
  return d;
}

}  // namespace

SlotGather::SlotGather(std::int64_t num_slots, std::int32_t num_targets,
                       const std::vector<std::pair<std::int32_t, std::int64_t>>& pairs, std::int64_t narrow_slots)
    : num_targets_(num_targets),
      slots_("gather_slots", static_cast<std::size_t>(num_slots)) {
  std::vector<std::int64_t> count(static_cast<std::size_t>(num_targets), 0);
  for (const auto& [t, s] : pairs) ++count[t];
  // The longest target sets the chunk, so that its chunks and the slots in each are about as many.
  std::int64_t chunk = pairs.empty() ? 1 : static_cast<std::int64_t>(pairs.size());
  if (kDeviceSpace && num_targets > 0)
    chunk = std::max(kShortTarget, static_cast<std::int64_t>(std::ceil(
                                       std::sqrt(static_cast<double>(*std::max_element(count.begin(), count.end()))))));

  std::vector<std::int64_t> start{0}, fill(static_cast<std::size_t>(num_targets));
  std::vector<std::int32_t> long_target, chunk_start{0};
  start.reserve(static_cast<std::size_t>(num_targets) + 1);
  for (std::int32_t t = 0; t < num_targets; ++t) {
    fill[t] = start.back();
    if (count[t] > chunk) long_target.push_back(t);
    start.push_back(start.back() + (count[t] > chunk ? 0 : count[t]));
  }
  for (const std::int32_t t : long_target) {
    fill[t] = start.back();
    for (std::int64_t n = count[t]; n > 0; n -= chunk) start.push_back(start.back() + std::min(n, chunk));
    chunk_start.push_back(static_cast<std::int32_t>(start.size() - 1 - static_cast<std::size_t>(num_targets)));
  }
  num_chunks_ = chunk_start.back();
  const auto in_order = [&](auto list) {  // stable: keeps the given order
    using Slot = typename decltype(list)::value_type;
    for (const auto& [t, s] : pairs) list[static_cast<std::size_t>(fill[t]++)] = static_cast<Slot>(s);
    return upload("gather_list", list);
  };

  start_ = upload("gather_start", start);
  if (num_slots <= narrow_slots) list_ = in_order(std::vector<std::uint32_t>(pairs.size()));
  else list64_ = in_order(std::vector<std::int64_t>(pairs.size()));
  long_target_ = upload("gather_long_target", long_target);
  chunk_start_ = upload("gather_chunk_start", chunk_start);
  chunk_sum_ = Vec("gather_chunk_sum", static_cast<std::size_t>(num_chunks_));
}

void SlotGather::gather(const Vec& targets) const {
  if (list64_.extent(0) > 0) gather_from(list64_, targets);
  else gather_from(list_, targets);
}

template <class List>
void SlotGather::gather_from(const List& list, const Vec& targets) const {
  const auto slots = slots_, chunk_sum = chunk_sum_;
  const auto start = start_;
  const std::int32_t n = num_targets_;
  using Range = Kokkos::RangePolicy<Space, Kokkos::IndexType<std::int32_t>>;
  Kokkos::parallel_for(
      "slot_gather", Range(0, n + num_chunks_), KOKKOS_LAMBDA(const std::int32_t r) {
        double sum = 0.0;
        for (std::int64_t j = start(r); j < start(r + 1); ++j) sum += slots(list(j));
        if (r < n) targets(r) = sum;
        else chunk_sum(r - n) = sum;
      });
  if (num_chunks_ == 0) return;
  const auto long_target = long_target_, chunk_start = chunk_start_;
  Kokkos::parallel_for(
      "slot_gather_long", Range(0, static_cast<std::int32_t>(long_target_.extent(0))),
      KOKKOS_LAMBDA(const std::int32_t i) {
        double sum = 0.0;
        for (std::int32_t c = chunk_start(i); c < chunk_start(i + 1); ++c) sum += chunk_sum(c);
        targets(long_target(i)) = sum;
      });
}

std::int64_t SlotGather::bytes() const {
  return static_cast<std::int64_t>(slots_.extent(0) + start_.extent(0) + list64_.extent(0) + chunk_sum_.extent(0)) * 8 +
         static_cast<std::int64_t>(list_.extent(0) + long_target_.extent(0) + chunk_start_.extent(0)) * 4;
}

}  // namespace femorax::exec
