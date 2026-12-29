// Host side of a run: the planes of the crust, the frequencies, and for every frequency the wavenumbers that matter
// (docs/method.md, "How many frequencies and wavenumbers").
#pragma once
#include <vector>

#include "io/job.hpp"
#include "physics/sweep.hpp"

namespace fwaves {

struct Plan {
  std::vector<Plane> plane;
  std::vector<double> source_depth, receiver_depth;    // different depths, top to bottom
  std::vector<int> depth_of_source, depth_of_receiver;  // index of each point's depth

  double period = 0;     // length of the time axis: 1 / frequency step
  double sigma = 0;      // small damping of the frequencies, removed at the end; keeps later waves out
  double origin = 0;     // time of the first sample of the time axis
  int frequencies = 0;   // 0 .. frequencies - 1, times 1 / period
  double dk = 0;         // wavenumber step
  double rmin = 0, rmax = 0;  // smallest and largest horizontal distance of a pair
  double closest = 0;    // smallest distance in space between a source and a receiver

  // For frequency i, source depth s and receiver depth r: wavenumbers above `cut` add nothing; from `soft` to `cut` they
  // fade out (soft = cut when the waves die out by themselves).
  std::vector<double> cut, soft;
  size_t at(int i, int s, int r) const { return (size_t(i) * source_depth.size() + s) * receiver_depth.size() + r; }
  std::vector<double> far;  // [frequency] largest wavenumber with a noticeable share far from the source: sets the distance steps

  Cplx omega(int i) const { return {2.0 * 3.14159265358979323846 * i / period, -sigma}; }
};

Plan make_plan(const Job& job);

}  // namespace fwaves
