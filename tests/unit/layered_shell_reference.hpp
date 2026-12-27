#pragma once

// LayeredShellSection from the header of a reference file (tests/reference/drivers/layered_sections.hpp), and the launch layer's
// lanes emulated on the host.

#include <vector>

#include "concrete_reference.hpp"
#include "physics/sections/layered_shell_section.hpp"
#include "reference_data.hpp"

namespace femorax::test {

inline LayerMaterial elastic_layer(double E, double nu, double rho) {
  LayerMaterial m;
  m.type = static_cast<int>(LayerType::Elastic);
  m.E = E, m.nu = nu, m.rho = rho;
  return m;
}

template <int NL>
typename LayeredShellSection<NL>::Params layered_section(const ReferenceFile& ref) {
  typename LayeredShellSection<NL>::Params p;
  const auto mv = ref.values("materials"), lv = ref.values("layers");
  for (std::size_t m = 0; m < mv.size() / 16; ++m) {
    const double* v = &mv[16 * m];
    LayerMaterial& to = p.materials[m];
    to.type = static_cast<int>(v[0]);
    to.E = v[1], to.nu = v[2], to.rho = v[3];
    set_bar_angle(to, v[4]);
    to.bar.type = static_cast<int>(v[5]);
    for (int k = 0; k < kUniaxialMaxParam; ++k) to.bar.v[k] = v[6 + k];
    if (to.type == static_cast<int>(LayerType::Steel)) set_steel(to, PlasticSteel::make(v[1], v[2], v[3], v[6], v[7], v[8]));
  }
  if (ref.header.count("concrete") != 0) p.concretes[0] = reference_concrete(ref.values("concrete"), ref.values("size").at(0));
  std::vector<double> t;
  for (std::size_t i = 0; i < lv.size() / 2; ++i) {
    p.material[i] = static_cast<int>(lv[2 * i]);
    t.push_back(lv[2 * i + 1]);
  }
  LayeredShellSection<NL>::set_layers(p, static_cast<int>(t.size()), t.data());
  p.shear = 1.0;  // OpenSees' layered section has no shear correction
  LayeredShellSection<NL>::finish(p);
  return p;
}

// The launch layer's lanes emulated on the host: the terms in reverse order, then the sums in index order.
struct ReversedInner {};
template <int NT, class F>
void inner_reduce_n(const ReversedInner&, int n, F&& f, double* buf, double out[NT]) {
  for (int i = n - 1; i >= 0; --i) f(i, buf + i * NT);
  for (int k = 0; k < NT; ++k) out[k] = 0.0;
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < NT; ++k) out[k] += buf[i * NT + k];
}

}  // namespace femorax::test
