#pragma once

// The concretes of the reference drivers (tests/reference/drivers/concretes.hpp), read from a file's header line
// `concrete E nu rho Kc cdf fc lch_ref n_tension n_compression Te Ts Td Ce Cs Cd`.

#include "compile/concrete_laws.hpp"
#include "reference_data.hpp"

namespace femorax::test {

// size: the element's; the laws are fitted to it where the concrete has a reference size.
inline PlasticDamageConcrete::Params reference_concrete(const std::vector<double>& v, double size) {
  PlasticDamageConcrete::Params p;
  p.E = v.at(0), p.nu = v.at(1), p.rho = v.at(2), p.Kc = v.at(3), p.cdf = v.at(4);
  const double fc = v.at(5), lch_ref = v.at(6);
  compile::ConcreteLaws laws;
  if (fc > 0.0) {
    laws = compile::concrete_laws_from_strength(p.E, fc, 0.0, lch_ref);
  } else {
    auto at = v.begin() + 9;
    const auto take = [&](double n) {
      const auto first = at;
      at += static_cast<std::ptrdiff_t>(n);
      return std::vector<double>(first, at);
    };
    for (auto* x : {&laws.tension.strain, &laws.tension.stress, &laws.tension.damage}) *x = take(v.at(7));
    for (auto* x : {&laws.compression.strain, &laws.compression.stress, &laws.compression.damage}) *x = take(v.at(8));
    laws.lch_ref = lch_ref;
  }
  compile::set_concrete_laws(p, laws, lch_ref > 0.0 ? size : 0.0);
  return p;
}

}  // namespace femorax::test
