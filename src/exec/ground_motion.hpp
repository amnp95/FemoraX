#pragma once

// UniformExcitation ground motions on the device: the Path time series are copied to the
// device once, and each step one small kernel evaluates every active pattern's ground
// acceleration at the current time into a device array (no host-device traffic per step).
//
// Port of OpenSees SRC/domain/pattern/PathSeries.cpp (uniform dt) and PathTimeSeries.cpp
// (time array, including its interval walk kept from call to call), with GroundMotion's
// time < 0 rule and UniformExcitation's factor, commit 955ceb0.

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <vector>

#include "io/model.hpp"
#include "physics/contracts.hpp"

namespace femorax::exec {

class DrmLoad;

class GroundMotions {
 public:
  using Space = Kokkos::DefaultExecutionSpace;

  GroundMotions() = default;
  explicit GroundMotions(const io::Model& model);

  // Activate pattern `tag` (a process step). Returns false if it is not a UniformExcitation.
  bool activate(std::int32_t tag);

  // Evaluate every active pattern at time t into accel(): accel(p) = fact_p * series_p(t).
  void evaluate(double t);

  int num_active() const { return static_cast<int>(active_.size()); }
  // Device arrays of the active patterns: their ground accelerations (after evaluate) and
  // the 0-based DOF each acts in.
  Kokkos::View<double*, Space> accel() const { return accel_; }
  Kokkos::View<int*, Space> dof() const { return dof_; }
  // Initial velocities (vel0) of the active patterns, host side.
  std::vector<std::pair<int, double>> initial_velocities() const;

  // The Plain patterns' nodal loads (schema 1.8): their reference load vectors from the compile
  // step ([num_equations] each, in the model's plain_patterns order). activate() takes their tags
  // too. load_const(t) holds every active one at its load factor of time t from then on
  // (OpenSees' loadConst).
  void set_plain_loads(const io::Model& model, const std::vector<std::vector<double>>& loads);
  void load_const(double t);
  // The load factor of active Plain pattern k at time t: fact x series(t), or its held value.
  double plain_factor(std::size_t k, double t) const;
  // Element loads (schema 1.11): slot_pattern[s] is the Plain pattern (index into the model's
  // plain_patterns) of load-factor slot s; load_factors writes each slot's factor at time t into
  // the step context (0 for a pattern that is not active), for the kernels' element loads.
  void set_load_slots(const std::vector<std::int32_t>& slot_pattern) { load_slot_pattern_ = slot_pattern; }
  void load_factors(double t, StepContext& step) const;

  // External loads: apply_drm subtracts the active H5DRM patterns' forces (exec/drm_load.hpp,
  // owned elsewhere) and the active Plain patterns' nodal loads at time t from f, where the
  // integrator applies loads.
  void activate_drm(DrmLoad* d) { drm_.push_back(d); }
  void apply_drm(double t, const Kokkos::View<double*, Space>& f) const;
  // With the model's commit (the DRM elements' own states).
  void commit_drm() const;
  bool has_drm() const { return !drm_.empty(); }

 private:
  struct Series {
    bool uniform = true;
    double dt = 0, factor = 1, start = 0;
    bool use_last = false;
    Kokkos::View<double*, Space> values, time;
  };
  struct Pattern {
    std::int32_t tag;
    int dof;
    double fact, vel0;
    int series;
  };
  std::vector<Series> series_;
  std::vector<Pattern> patterns_;
  std::vector<int> active_;  // indices into patterns_
  Kokkos::View<double*, Space> accel_;
  Kokkos::View<int*, Space> dof_;
  Kokkos::View<int*, Space> time_loc_;  // PathTimeSeries::currentTimeLoc, per active pattern
  std::vector<DrmLoad*> drm_;
  struct Plain {
    std::int32_t tag = 0;
    bool linear = false;
    double series_factor = 1.0, fact = 1.0;
    Kokkos::View<double*, Space> load;  // [num_equations]
    bool constant = false;
    double held = 0.0;
    // A Path series (host copy; empty values: Constant or Linear).
    std::vector<double> path, path_time;
    double path_dt = 0.0;
    bool path_use_last = false;
    mutable int path_loc = 0;  // PathTimeSeries' currentTimeLoc
  };
  std::vector<Plain> plain_;
  static double host_path_factor(const Plain& p, double t);
  std::vector<int> active_plain_;  // indices into plain_
  std::vector<std::int32_t> load_slot_pattern_;  // element loads: each slot's pattern (index into plain_)
};

}  // namespace femorax::exec
