// The waves of a unit source: ten functions of distance for every pair of depths and every frequency of a part.
#pragma once
#include "engine/common.hpp"

namespace fwaves {

class Green {
 public:
  Green(const Job& job, const Plan& plan, const MatMul& product) : job_(job), plan_(plan), product_(product) {}

  // Device memory of a part, bytes.
  static double bytes(const Part& p, int receiver_depths, bool below);
  // Whether some receiver lies below some of the source depths.
  bool below(const Part& p) const { return plan_.receiver_depth.back() > plan_.source_depth[p.depth0]; }

  // (frequency, real or imaginary, function, fine node, receiver depth, source depth): spline coefficients along the nodes.
  const V6<float>& table(const Part& p);
  void release() { sums_ = waves_ = V6<double>(), table_ = V6<float>(); }

  double seconds_waves = 0, seconds_products = 0;
  long long wavenumbers = 0;

  void sweep_block(const Part& p, int k0, int nk);  // public for NVIDIA's compiler only

 private:
  const Job& job_;
  const Plan& plan_;
  const MatMul& product_;
  V6<double> sums_, waves_;
  V6<float> table_;
  Kokkos::View<double***, Mem> rd_, above_;  // (iteration, value, item) in the order of the device
  Kokkos::View<double****, Mem> below_;
  V1<Plane> plane_;
  V1<Medium> media_;
  V1<double> cut_, soft_, most_;
};

}  // namespace fwaves
