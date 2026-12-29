// What a run needs (docs/files.md): the crust, the sources, the receivers and the settings. SI units; axes north, east, down.
#pragma once
#include <string>
#include <vector>

#include "physics/layer.hpp"

namespace fwaves {

struct Job {
  std::vector<Material> material;  // top to bottom; the last one has no lower end
  std::vector<double> thickness;   // of every layer but the last
  double reference_frequency = 1.0;

  std::vector<double> source;       // [n][3] position
  std::vector<double> moment;       // [n][6] xx yy zz xy xz yz, N m
  std::vector<double> source_time;  // [n] when each source starts, s
  std::vector<int> rate_row;        // [n] which moment-rate curve it follows
  std::vector<double> rate;         // [rows][samples] curves; the area under each is 1 when `moment` is the final moment
  int rate_samples = 0;
  double rate_dt = 0;

  std::vector<double> receiver;  // [n][3]
  std::vector<int> internal;     // [n] 1: on the inner ring of a block (DRM), 0: outer; empty: plain stations
  std::vector<double> centre;    // [3] the block's centre at the surface (the DRM file's check station)
  double spacing[3] = {0, 0, 0};

  double fmax = 0, fstop = 0;  // full up to fmax, nothing above fstop
  double dt = 0, tstart = 0, duration = 0;
  double accuracy = 1e-4;  // aimed error of the sums, relative to the motion
  std::string output;

  int sources() const { return int(source.size() / 3); }
  int receivers() const { return int(receiver.size() / 3); }
};

Job read_job(const std::string& path);

}  // namespace fwaves
