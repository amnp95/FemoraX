// Complex numbers for the wave equations: plain, fast, the same on hosts and devices.
#pragma once
#include <cmath>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FW_HD __host__ __device__ inline
#else
#define FW_HD inline
#endif

namespace fwaves {

struct Cplx {
  double re, im;
  FW_HD Cplx() : re(0), im(0) {}
  FW_HD Cplx(double r) : re(r), im(0) {}
  FW_HD Cplx(double r, double i) : re(r), im(i) {}
};
FW_HD Cplx operator+(Cplx a, Cplx b) { return {a.re + b.re, a.im + b.im}; }
FW_HD Cplx operator-(Cplx a, Cplx b) { return {a.re - b.re, a.im - b.im}; }
FW_HD Cplx operator-(Cplx a) { return {-a.re, -a.im}; }
FW_HD Cplx operator*(Cplx a, Cplx b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
FW_HD Cplx operator*(double a, Cplx b) { return {a * b.re, a * b.im}; }
FW_HD Cplx operator*(Cplx a, double b) { return {a.re * b, a.im * b}; }
FW_HD double abs2(Cplx a) { return a.re * a.re + a.im * a.im; }
FW_HD Cplx inv(Cplx a) {
  const double s = 1.0 / abs2(a);
  return {a.re * s, -a.im * s};
}
FW_HD Cplx operator/(Cplx a, Cplx b) { return a * inv(b); }
FW_HD Cplx exp(Cplx a) {
  const double e = ::exp(a.re);
  return {e * ::cos(a.im), e * ::sin(a.im)};
}
FW_HD Cplx log(Cplx a) { return {0.5 * ::log(abs2(a)), ::atan2(a.im, a.re)}; }
// The root with a positive real part (or, on the cut, a positive imaginary one).
FW_HD Cplx sqrt(Cplx a) {
  const double m = ::sqrt(abs2(a));
  if (m == 0.0) return {0.0, 0.0};
  if (a.re >= 0.0) {
    const double t = ::sqrt(0.5 * (m + a.re));
    return {t, 0.5 * a.im / t};
  }
  const double t = ::sqrt(0.5 * (m - a.re));
  return {0.5 * ::fabs(a.im) / t, a.im < 0.0 ? -t : t};
}

// 2 x 2 matrix, row by row.
struct Mat2 {
  Cplx a, b, c, d;
};
FW_HD Mat2 operator*(const Mat2& p, const Mat2& q) {
  return {p.a * q.a + p.b * q.c, p.a * q.b + p.b * q.d, p.c * q.a + p.d * q.c, p.c * q.b + p.d * q.d};
}
FW_HD Mat2 inv(const Mat2& m) {
  const Cplx f = inv(m.a * m.d - m.b * m.c);
  return {f * m.d, -(f * m.b), -(f * m.c), f * m.a};
}
FW_HD Mat2 one_minus(const Mat2& m) { return {1.0 - m.a, -m.b, -m.c, 1.0 - m.d}; }

}  // namespace fwaves
