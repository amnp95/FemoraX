#pragma once

// The product of an isotropic 6 x 6 matrix (a stiffness: a on the diagonal of the normal block, b beside it, g on the
// shear diagonal, zeros elsewhere) with a vector, without the 24 products with the zeros, which a compiler must keep
// (0 * x is not 0 for every x). For finite values the bits of the full product as OpenSees' Matrix * Vector sums it:
// each component from 0 over the columns in order.

#include "physics/macros.hpp"

namespace femorax {

FEMORAX_HD inline void isotropic_product(double a, double b, double g, const double v[6], double r[6]) {
  r[0] = 0.0 + a * v[0] + b * v[1] + b * v[2];
  r[1] = 0.0 + b * v[0] + a * v[1] + b * v[2];
  r[2] = 0.0 + b * v[0] + b * v[1] + a * v[2];
  for (int i = 3; i < 6; ++i) r[i] = 0.0 + g * v[i];
}

}  // namespace femorax
