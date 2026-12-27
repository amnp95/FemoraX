#pragma once

// What the tests of single shells share (test_inelastic_shells.cpp, test_damped_shells.cpp): repeatable numbers, relative
// differences, an element's state, a warped quad (its first three nodes a triangle), sections with bars, the elements of a
// reference file.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "layered_shell_reference.hpp"
#include "physics/common/strided.hpp"
#include "reference_data.hpp"

namespace femorax::test {

inline double worst_off(const double* got, const double* want, int n) {
  double m = 0.0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(got[i] - want[i]));
  return m / max_abs(want, n);
}

// Repeatable numbers in [-1, 1].
struct Random {
  std::uint64_t seed = 11;
  double operator()() {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(seed >> 11) * (2.0 / 9007199254740992.0) - 1.0;
  }
};

// The state of one element, committed and trial, with a stride between its values.
template <class E>
struct State {
  static constexpr int kStride = 3;
  std::vector<double> a, b;
  State() : a(static_cast<std::size_t>(E::NSTATE * kStride), 0.0), b(a) {}
  PointArray<const double> committed() const { return {a.data(), kStride, E::POINT_STATE * kStride}; }
  PointArray<double> trial() { return {b.data(), kStride, E::POINT_STATE * kStride}; }
  void commit() { std::swap(a, b); }
};

inline const double kWarped[4][3] = {{0, 0, 0}, {1.3, 0.2, 0.1}, {1.1, 1.4, -0.05}, {-0.2, 0.9, 0.15}};

// The coordinates and the axis of a reference file's element.
template <class E>
void element_shape(const ReferenceFile& ref, typename E::Params& p, double (*xe)[3]) {
  const auto x = ref.values("coords"), a = ref.values("axis");
  for (std::size_t i = 0; i < 3; ++i) p.axis[i] = a[i];
  for (std::size_t n = 0; n < E::NNODE; ++n)
    for (std::size_t i = 0; i < 3; ++i) xe[n][i] = x[3 * n + i];
}

// Bars that yield at one strain in both directions of a section with unequal faces.
template <int NL>
typename LayeredShellSection<NL>::Params wall_with_bars(double hardening) {
  typename LayeredShellSection<NL>::Params p;
  p.materials[0] = elastic_layer(3.0e7, 0.2, 2.5);
  for (int k : {1, 2}) {
    LayerMaterial& bars = p.materials[k];
    bars.type = static_cast<int>(LayerType::Rebar);
    bars.bar.type = static_cast<int>(UniaxialType::Steel01);
    const double v[7] = {4.0e5, 2.0e8, hardening, 0.0, 55.0, 0.0, 55.0};
    std::copy(v, v + 7, bars.bar.v);
    set_bar_angle(bars, k == 1 ? 0.0 : 90.0);
  }
  const double t[6] = {0.03, 0.002, 0.07, 0.07, 0.001, 0.03};
  const int material[6] = {0, 1, 0, 0, 2, 0};
  LayeredShellSection<NL>::set_layers(p, 6, t);
  std::copy(material, material + 6, p.material);
  LayeredShellSection<NL>::finish(p);
  return p;
}

}  // namespace femorax::test
