// Complex numbers for the wave equations: plain, fast, the same on hosts and devices. R is double, or on hosts a Pack:
// several numbers side by side, so that one pass through the layers does several wavenumbers at once.
#pragma once
#include <cmath>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define FW_HD __host__ __device__ inline
#else
#define FW_HD inline
#endif

namespace fwaves {

FW_HD double root(double x) { return ::sqrt(x); }
FW_HD double magnitude(double x) { return ::fabs(x); }
FW_HD double select(bool c, double a, double b) { return c ? a : b; }
FW_HD bool any(bool c) { return c; }
FW_HD void exp_cos_sin(double re, double im, double& e, double& c, double& s) { e = ::exp(re), c = ::cos(im), s = ::sin(im); }

template <class R>
struct CplxT {
  R re, im;
  FW_HD CplxT() : re(0.0), im(0.0) {}
  FW_HD CplxT(R r) : re(r), im(0.0) {}
  FW_HD CplxT(R r, R i) : re(r), im(i) {}
  template <class S, class = std::enable_if_t<!std::is_same_v<R, S> && std::is_arithmetic_v<S>>>
  FW_HD CplxT(S r) : re(double(r)), im(0.0) {}
  template <class S, class = std::enable_if_t<!std::is_same_v<R, S>>>
  FW_HD CplxT(const CplxT<S>& o) : re(o.re), im(o.im) {}

  FW_HD friend CplxT operator+(CplxT a, CplxT b) { return {a.re + b.re, a.im + b.im}; }
  FW_HD friend CplxT operator-(CplxT a, CplxT b) { return {a.re - b.re, a.im - b.im}; }
  FW_HD friend CplxT operator-(CplxT a) { return {-a.re, -a.im}; }
  FW_HD friend CplxT operator*(CplxT a, CplxT b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
  template <class S, class = std::enable_if_t<std::is_arithmetic_v<S> || std::is_same_v<S, R>>>
  FW_HD friend CplxT operator*(S a, CplxT b) { return {R(a) * b.re, R(a) * b.im}; }
  template <class S, class = std::enable_if_t<std::is_arithmetic_v<S> || std::is_same_v<S, R>>>
  FW_HD friend CplxT operator*(CplxT a, S b) { return {a.re * R(b), a.im * R(b)}; }
  FW_HD friend R abs2(CplxT a) { return a.re * a.re + a.im * a.im; }
  FW_HD friend CplxT inv(CplxT a) {
    const R s = R(1.0) / abs2(a);
    return {a.re * s, -a.im * s};
  }
  FW_HD friend CplxT operator/(CplxT a, CplxT b) { return a * inv(b); }
  FW_HD friend CplxT exp(CplxT a) {
    R e, c, s;
    exp_cos_sin(a.re, a.im, e, c, s);
    return {e * c, e * s};
  }
  // The root with a positive real part (or, on the cut, a positive imaginary one). Not for 0.
  FW_HD friend CplxT sqrt(CplxT a) {
    const R m = root(abs2(a)), t = root(R(0.5) * (m + magnitude(a.re))), o = R(0.5) * a.im / t;
    return {select(a.re >= R(0.0), t, magnitude(o)), select(a.re >= R(0.0), o, select(a.im < R(0.0), -t, t))};
  }
};
using Cplx = CplxT<double>;
FW_HD Cplx log(Cplx a) { return {0.5 * ::log(abs2(a)), ::atan2(a.im, a.re)}; }

// 2 x 2 matrix, row by row.
template <class R>
struct Mat2T {
  CplxT<R> a, b, c, d;
  FW_HD friend Mat2T operator*(const Mat2T& p, const Mat2T& q) {
    return {p.a * q.a + p.b * q.c, p.a * q.b + p.b * q.d, p.c * q.a + p.d * q.c, p.c * q.b + p.d * q.d};
  }
  FW_HD friend Mat2T inv(const Mat2T& m) {
    const CplxT<R> f = inv(m.a * m.d - m.b * m.c);
    return {f * m.d, -(f * m.b), -(f * m.c), f * m.a};
  }
  FW_HD friend Mat2T one_minus(const Mat2T& m) { return {1.0 - m.a, -m.b, -m.c, 1.0 - m.d}; }
};

}  // namespace fwaves
