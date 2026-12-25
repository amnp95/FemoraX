#pragma once

// Assembly machinery shared by every kernel that adds element results into global arrays:
// the explicit internal force now, the implicit residual and stiffness (milestone 1b) next.
//
//   Out::Atomic  atomic add into the target      (fast, order varies between runs)
//   Out::Plain   plain add                       (colored launches: no two writers)
//   Out::Slots   write to the element's own slot (then SlotGather adds each target's slots
//                in a fixed precomputed order: deterministic, keeps the element order)
//
// For a vector, targets are equations. For a matrix, targets will be nonzero positions; the
// gather is the same.

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <utility>
#include <vector>

namespace femorax::exec {

using Space = Kokkos::DefaultExecutionSpace;
using Vec = Kokkos::View<double*, Space>;

enum class Out : int { Plain = 0, Atomic = 1, Slots = 2 };

// One element value out of a kernel: into target q (q < 0: dropped), or into the slot.
KOKKOS_INLINE_FUNCTION void emit(Out out, const Vec& target, const Vec& slots,
                                 std::int64_t slot, std::int32_t q, double value) {
  if (out == Out::Slots) {
    slots(slot) = value;
  } else if (q >= 0) {
    if (out == Out::Atomic) Kokkos::atomic_add(&target(q), value);
    else target(q) += value;
  }
}

// targets(t) = sum of t's slots, in the order the (target, slot) pairs were given. One thread per target; on a device a
// target with many slots (an equation of a laminar box's tied sides has hundreds, the others at most 8) would hold up
// the whole launch, so its sum is split: chunks of consecutive slots, summed beside the short targets, then the chunks'
// sums in order. The split depends on the lists only, so the bits are the same run after run; host backends keep the
// plain sum.
class SlotGather {
 public:
  // The most slots a list of 32-bit numbers can name.
  static constexpr std::int64_t kNarrowSlots = 0xffffffff;

  SlotGather() = default;
  // pairs: (target, slot) in summation order; slots are indices into a slot array of
  // num_slots entries, listed with 32 bits up to narrow_slots of them (a test lowers it). Host work, once per stage.
  SlotGather(std::int64_t num_slots, std::int32_t num_targets,
             const std::vector<std::pair<std::int32_t, std::int64_t>>& pairs, std::int64_t narrow_slots = kNarrowSlots);

  void gather(const Vec& targets) const;  // overwrites every target
  const Vec& slots() const { return slots_; }
  std::int64_t bytes() const;
  // What the slots, their list and the rows' starts will take, before they exist.
  static std::int64_t bytes_for(std::int64_t num_slots, std::int64_t num_pairs, std::int64_t num_targets) {
    return num_slots * 8 + num_pairs * (num_slots <= kNarrowSlots ? 4 : 8) + (num_targets + 1) * 8;
  }

  // gather() with one of the two lists (public for nvcc, which allows no device lambda in a private function).
  template <class List>
  void gather_from(const List& list, const Vec& targets) const;

 private:
  std::int32_t num_targets_ = 0;
  Vec slots_;
  // Row r adds slots_(list(j)), j in [start_(r), start_(r + 1)). The list is list_, or list64_ for more slots than 32
  // bits count (every gather reads it: with 64 bits it was as much memory as the slots). Rows [0, num_targets_): the
  // targets (a split one is empty); then the chunks, whose sums go to chunk_sum_. Split target i (long_target_) adds the
  // chunks [chunk_start_(i), chunk_start_(i + 1)).
  Kokkos::View<std::int64_t*, Space> start_, list64_;
  Kokkos::View<std::uint32_t*, Space> list_;
  std::int32_t num_chunks_ = 0;
  Kokkos::View<std::int32_t*, Space> long_target_, chunk_start_;
  Vec chunk_sum_;
};

}  // namespace femorax::exec
