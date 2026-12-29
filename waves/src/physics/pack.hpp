// Eight numbers side by side in the vector units of a processor (GCC and Clang; elsewhere a Pack is one number).
#pragma once
#include <cstdint>
#include <cstring>

#include "physics/cplx.hpp"

namespace fwaves {

#if (defined(__GNUC__) || defined(__clang__)) && !defined(__CUDACC__) && !defined(__HIPCC__) && !defined(__NVCOMPILER)

inline constexpr int kPack = 8;

struct Pack {
  typedef double V __attribute__((vector_size(8 * kPack)));
  typedef int64_t I __attribute__((vector_size(8 * kPack)));
  V v;
  Pack() = default;
  Pack(double x) : v(x - V{}) {}
  Pack(V x) : v(x) {}
  friend Pack operator+(Pack a, Pack b) { return a.v + b.v; }
  friend Pack operator-(Pack a, Pack b) { return a.v - b.v; }
  friend Pack operator-(Pack a) { return -a.v; }
  friend Pack operator*(Pack a, Pack b) { return a.v * b.v; }
  friend Pack operator/(Pack a, Pack b) { return a.v / b.v; }
  friend I operator<(Pack a, Pack b) { return a.v < b.v; }
  friend I operator>=(Pack a, Pack b) { return a.v >= b.v; }
  friend I operator<=(Pack a, Pack b) { return a.v <= b.v; }
  double operator[](int i) const { return v[i]; }
};
inline Pack select(Pack::I c, Pack a, Pack b) { return Pack(c ? a.v : b.v); }
inline bool any(Pack::I c) {
  int64_t s = 0;
  for (int i = 0; i < kPack; ++i) s |= c[i];
  return s != 0;
}
inline Pack root(Pack x) {
  for (int i = 0; i < kPack; ++i) x.v[i] = __builtin_sqrt(x.v[i]);
  return x;
}
inline Pack magnitude(Pack x) { return Pack(reinterpret_cast<Pack::V>(reinterpret_cast<Pack::I>(x.v) & (INT64_MAX - Pack::I{}))); }

// exp, cos and sin by the usual splitting off of whole powers of two and quarter turns, then Taylor series on what is
// left (at most ln 2 / 2 and pi / 4): errors of a few units in the last place for angles below a million.
inline void exp_cos_sin(Pack re, Pack im, Pack& e, Pack& c, Pack& s) {
  using V = Pack::V;
  using I = Pack::I;
  constexpr double big = 6755399441055744.0;  // 1.5 * 2^52: adding it rounds to a whole number, held in the last bits
  {
    const V x = re.v < -708.0 ? -708.0 - V{} : re.v, t = x * 1.4426950408889634 + big, n = t - big;
    const V r = (x - n * 0.693147180369123816490) - n * 1.90821492927058770002e-10;
    V p = 1.0 / 479001600 - V{};
    for (double f : {1.0 / 39916800, 1.0 / 3628800, 1.0 / 362880, 1.0 / 40320, 1.0 / 5040, 1.0 / 720, 1.0 / 120, 1.0 / 24, 1.0 / 6, 0.5, 1.0, 1.0}) p = p * r + f;
    const I bits = (reinterpret_cast<I>(t) - reinterpret_cast<const I&>(static_cast<const V&>(big - V{})) + 1023) << 52;
    e.v = p * reinterpret_cast<V>(bits);
  }
  {
    const V t = im.v * 0.63661977236758134308 + big, n = t - big;
    const V r = ((im.v - n * 1.57079632673412561417) - n * 6.07710050630396597660e-11) - n * 2.02226624879595063154e-21, z = r * r;
    V p = -1.0 / 1307674368000 - V{}, q = 1.0 / 20922789888000 - V{};
    for (double f : {1.0 / 6227020800, -1.0 / 39916800, 1.0 / 362880, -1.0 / 5040, 1.0 / 120, -1.0 / 6}) p = p * z + f;
    for (double f : {-1.0 / 87178291200, 1.0 / 479001600, -1.0 / 3628800, 1.0 / 40320, -1.0 / 720, 1.0 / 24, -0.5, 1.0}) q = q * z + f;
    const V sine = r + r * z * p;
    const I turns = reinterpret_cast<I>(t), swap = (turns & 1) != 0, minus_s = (turns & 2) != 0, minus_c = ((turns + 1) & 2) != 0;
    const V a = swap ? q : sine, b = swap ? sine : q;
    s.v = minus_s ? -a : a;
    c.v = minus_c ? -b : b;
  }
}
inline Pack load(const double* p, Pack) {
  Pack x;
  std::memcpy(&x, p, sizeof x);
  return x;
}
inline void store(double* p, Pack x) { std::memcpy(p, &x, sizeof x); }
// first + step * (0, 1, 2, ...)
inline Pack count(double first, double step, Pack) {
  Pack x;
  for (int i = 0; i < kPack; ++i) x.v[i] = first + step * i;
  return x;
}
template <class F>
Pack each(Pack a, const F& f) {
  for (int i = 0; i < kPack; ++i) a.v[i] = f(a.v[i], i);
  return a;
}

#else

inline constexpr int kPack = 1;
using Pack = double;

#endif

FW_HD double load(const double* p, double) { return *p; }
FW_HD void store(double* p, double x) { *p = x; }
FW_HD double count(double first, double, double) { return first; }
template <class F>
FW_HD double each(double a, const F& f) { return f(a, 0); }

}  // namespace fwaves
