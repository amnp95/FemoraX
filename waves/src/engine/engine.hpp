// A run: the motion of every receiver from all sources.
#pragma once
#include <functional>
#include <string>

#include "engine/plan.hpp"

namespace fwaves {

struct Report {
  double seconds_plan = 0, seconds_waves = 0, seconds_products = 0, seconds_adding = 0, seconds_time = 0, seconds_file = 0, seconds_total = 0;
  long long wavenumbers = 0;  // (frequency, wavenumber) pairs swept
  int batches = 0, frequencies = 0, distances = 0;  // distances: most nodes of the distance table in one batch
  double bytes = 0;                                 // device memory of the largest batch and the spectra
};

// Takes the motion of receivers [first, first + count): [count * 3][samples] north, east, down, for displacement (0),
// velocity (1) and acceleration (2).
using Sink = std::function<void(int field, int first, int count, int samples, const float* values)>;

Report simulate(const Job& job, const Plan& plan, const Sink& sink, bool progress);

}  // namespace fwaves
