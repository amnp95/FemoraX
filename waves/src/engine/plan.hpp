// Host side of a run: the planes of the crust, the frequencies, and for every frequency the wavenumbers that matter
// (docs/method.md, "How many frequencies and wavenumbers").
#pragma once
#include <vector>

#include "io/job.hpp"
#include "physics/sweep.hpp"

namespace fwaves {

inline constexpr double kPi = 3.14159265358979323846;

struct Plan {
  std::vector<double> source_depth, receiver_depth;     // different depths, top to bottom
  std::vector<int> depth_of_source, depth_of_receiver;  // index of each point's depth
  std::vector<double> layer_top;

  double period = 0;     // length of the time axis: 1 / frequency step
  double sigma = 0;      // small damping of the frequencies, removed at the end; keeps later waves out
  double origin = 0;     // time of the first sample of the time axis
  int frequencies = 0;   // 0 .. frequencies - 1, times 1 / period
  std::vector<double> fade;  // [frequency] the low-pass filter
  double dk = 0;         // wavenumber step; the slowest frequencies take a finer one
  static constexpr int kSlow = 8;
  double step(int i) const { return i < kSlow ? 0.25 * dk : dk; }
  double rmin = 0, rmax = 0;    // smallest and largest horizontal distance of a pair
  std::vector<double> closest;  // [source depth][receiver depth] smallest distance in space

  // For frequency i, source depth s and receiver depth r: wavenumbers above `cut` add nothing; from `soft` to `cut` they
  // fade out (soft = cut when the waves die out by themselves).
  std::vector<double> cut, soft;
  size_t at(int i, int s, int r) const { return (size_t(i) * source_depth.size() + s) * receiver_depth.size() + r; }
  std::vector<double> far;  // [frequency][source depth] largest wavenumber with a noticeable share far from the source

  Cplx omega(int i) const { return {2.0 * kPi * i / period, -sigma}; }
  // The planes for the source depths [first, last): layer boundaries, these sources, all receivers.
  std::vector<Plane> planes(int first, int last) const;
};

Plan make_plan(const Job& job);

}  // namespace fwaves
