// SlotGather (src/exec/assembly.hpp): every target gets the sum of its slots, whatever their number. A device splits
// the sums of targets with many slots into chunks (the tied sides of a laminar box); a host adds them in the given order.

#include <gtest/gtest.h>

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

#include "exec/assembly.hpp"

using femorax::exec::SlotGather;
using femorax::exec::Space;
using femorax::exec::Vec;

namespace {

constexpr bool kHost = Kokkos::SpaceAccessibility<Kokkos::HostSpace, Space::memory_space>::accessible;

std::vector<double> gathered(const SlotGather& g, std::size_t num_targets) {
  Vec t("targets", num_targets);
  Kokkos::deep_copy(t, -7.0);  // gather overwrites every target
  g.gather(t);
  const auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, t);
  std::vector<double> out(num_targets);
  for (std::size_t i = 0; i < num_targets; ++i) out[i] = h(i);
  return out;
}

// Targets with counts[t] slots each, their slots scattered over the array and the pairs interleaved.
void check(const std::vector<int>& counts) {
  std::mt19937 rng(7);
  std::vector<std::pair<std::int32_t, std::int64_t>> pairs;
  std::int64_t total = 0;
  for (const int c : counts) total += c;
  std::vector<std::int64_t> slot(static_cast<std::size_t>(total));
  for (std::int64_t i = 0; i < total; ++i) slot[static_cast<std::size_t>(i)] = i;
  std::shuffle(slot.begin(), slot.end(), rng);
  std::size_t next = 0;
  for (std::size_t t = 0; t < counts.size(); ++t)
    for (int k = 0; k < counts[t]; ++k) pairs.emplace_back(static_cast<std::int32_t>(t), slot[next++]);
  std::shuffle(pairs.begin(), pairs.end(), rng);

  const SlotGather g(total, static_cast<std::int32_t>(counts.size()), pairs);
  std::uniform_real_distribution<double> value(-1.0, 1.0);
  std::vector<double> exact(counts.size(), 0.0), size(counts.size(), 0.0);
  {
    auto h = Kokkos::create_mirror_view(g.slots());
    for (std::int64_t i = 0; i < total; ++i) h(i) = value(rng) * std::pow(10.0, static_cast<double>(i % 5));
    Kokkos::deep_copy(g.slots(), h);
    for (const auto& [t, s] : pairs) {
      exact[static_cast<std::size_t>(t)] += h(s);  // the order of the pairs
      size[static_cast<std::size_t>(t)] += std::abs(h(s));
    }
  }
  const auto a = gathered(g, counts.size()), b = gathered(g, counts.size());
  for (std::size_t t = 0; t < counts.size(); ++t) {
    if (kHost) EXPECT_EQ(a[t], exact[t]) << "target " << t << ", " << counts[t] << " slots";
    else EXPECT_NEAR(a[t], exact[t], 1e-15 * (counts[t] + 1) * size[t]) << "target " << t << ", " << counts[t] << " slots";
    EXPECT_EQ(a[t], b[t]) << "target " << t;  // the same bits at every call
  }
}

}  // namespace

TEST(SlotGather, ShortAndEmptyTargets) { check({0, 8, 1, 0, 4, 8, 2, 16, 0}); }

TEST(SlotGather, LongTargetsAmongShortOnes) { check({3, 632, 8, 0, 5056, 17, 16, 71, 72, 73, 1, 8}); }

TEST(SlotGather, OneTargetHoldsEverySlot) { check({1000}); }

TEST(SlotGather, NoSlots) { check({0, 0, 0}); }
