#pragma once

// Division by one divisor many times, whose plain form is slow on a GPU. Hosts use the plain form; a GPU's quotient may
// differ from it in the last bit.

#include <cmath>

#include "physics/macros.hpp"

namespace femorax {

// a / d for several numerators a. A GPU has no double division: the compiler forms an approximate reciprocal and
// corrects the quotient, and every division tests its numerator and sends zero (a stress component often is) through a
// slow routine. Here the reciprocal is formed once and each quotient corrected by its remainder, without a test. d must
// not be zero.
struct Divisor {
  double d, r;
#if FEMORAX_DEVICE_CODE
  FEMORAX_HD explicit Divisor(double d_) : d(d_), r(1.0 / d_) {}
  FEMORAX_HD double divide(double a) const {
    const double q = a * r;
    return std::fma(std::fma(-q, d, a), r, q);
  }
#else
  FEMORAX_HD explicit Divisor(double d_) : d(d_), r(0.0) {}
  FEMORAX_HD double divide(double a) const { return a / d; }
#endif
};

}  // namespace femorax
