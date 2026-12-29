// Bessel functions J0 to J3 of a positive argument, for hosts and devices.
#pragma once
#include "physics/bessel_table.hpp"
#include "physics/cplx.hpp"

namespace fwaves {

template <int N>
FW_HD double chebyshev(const double (&c)[N], double t) {  // Clenshaw's sum
  double a = 0, b = 0;
  for (int i = N - 1; i > 0; --i) {
    const double n = 2.0 * t * a - b + c[i];
    b = a;
    a = n;
  }
  return t * a - b + c[0];
}

struct Bessel4 {
  double j[4];
};

FW_HD Bessel4 bessel(double x) {
  double j0, j1;
  if (x <= 8.0) {
    constexpr double n0[] = {FW_KNEAR0}, n1[] = {FW_KNEAR1};
    const double t = x * x / 32.0 - 1.0;
    j0 = chebyshev(n0, t);
    j1 = x * chebyshev(n1, t);
  } else {
    constexpr double p0[] = {FW_KP0}, q0[] = {FW_KQ0}, p1[] = {FW_KP1}, q1[] = {FW_KQ1};
    const double i = 1.0 / x, t = 128.0 * i * i - 1.0, a = ::sqrt(0.63661977236758134308 * i);
    // cos and sin of x - pi/4 and x - 3 pi/4 from one pair
    const double s = ::sin(x), c = ::cos(x), h = 0.70710678118654752440, u = h * (c + s), v = h * (s - c);
    j0 = a * (chebyshev(p0, t) * u - i * chebyshev(q0, t) * v);
    j1 = a * (chebyshev(p1, t) * v + i * chebyshev(q1, t) * u);
  }
  Bessel4 r;
  r.j[0] = j0;
  r.j[1] = j1;
  if (x > 0.05) {
    r.j[2] = 2.0 * j1 / x - j0;
    r.j[3] = 4.0 * r.j[2] / x - j1;
  } else {
    const double q = 0.25 * x * x;
    r.j[2] = 0.5 * q * (1.0 - q / 3.0 * (1.0 - q / 8.0));
    r.j[3] = x * q / 12.0 * (1.0 - q / 4.0 * (1.0 - q / 10.0));
  }
  return r;
}

}  // namespace fwaves
