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
  std::vector<int> internal;     // [n] a block's points (DRM): 1 inner layer, 0 outer layer; empty: plain stations
  bool check_station = false;    // a block's last receiver is a station of its own (DRM_QA_Data), not a point of the block
  double spacing[3] = {0, 0, 0};
  // The axes of the results: rows are their x, y and z directions in north, east, down; `origin` is their zero point.
  double axes[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}, origin[3] = {0, 0, 0};
  bool velocity = true;          // whether the file gets the velocity too
  bool opensees = false;         // turn the z motion of a block's file around, as OpenSees' H5DRM pattern expects it

  double fmax = 0, fstop = 0;  // full up to fmax, nothing above fstop
  double dt = 0, tstart = 0, duration = 0;
  int tile = 0;  // time steps of a tile in the file; 0: every record in one piece
  double accuracy = 1e-5;  // aimed error of the sums, relative to the motion

  int sources() const { return int(source.size() / 3); }
  int receivers() const { return int(receiver.size() / 3); }
};

Job read_job(const std::string& path);

}  // namespace fwaves
