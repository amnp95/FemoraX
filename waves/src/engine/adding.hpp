// Adds the share of every source to every receiver (docs/method.md, "Adding the sources").
#pragma once
#include "engine/common.hpp"

namespace fwaves {

// The sources in the order of their depth, on the device.
class Sources {
 public:
  Sources(const Job& job, const Plan& plan);
  // The spectra of the sources' moments at frequencies [first, first + n), start times included.
  void spectra(const Job& job, const Plan& plan, const MatMul& product, int first, int n);

  V1<double> place;             // north, east
  V1<float> moment;             // six values over `unit`
  V1<int> depth, row;           // index of the depth; its moment-rate curve
  V1<double> start;             // start time after the time axis' origin
  V1<double> rate;
  std::vector<int> first_of_depth;
  V3<float> spectrum;           // (frequency, real or imaginary, source)
  double unit = 1;
};

// Receivers [first, first + count) in an order of their own: by depth, then in small patches of neighbours, which read
// the same rows of the distance table.
struct Receivers {
  Receivers(const Job& job, const Plan& plan, int first, int count);
  static constexpr int kPatch = 16;
  V1<double> place;  // north, east
  V1<int> depth;
  V1<int> column;    // number of the receiver among [first, first + count)
  V1<int> patch;     // first receiver of every patch, and the end; the receivers of a patch have one depth
};

// `spectra`: (frequency, then its imaginary part; receiver and component north, east, down).
void add_sources(const Part& part, const Sources& sources, const Receivers& receivers, const Table<float>& table, const V2<double>& spectra);

}  // namespace fwaves
