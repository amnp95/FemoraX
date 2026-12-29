// Plane waves in one flat layer for one horizontal wavenumber k (docs/method.md, "One layer").
//
// Axes: along the wavenumber, across it, and down. Time factor exp(+i w t), w = 2 pi f - i sigma. The horizontal
// displacement and shear stress carry a factor i that is taken out, so that every coefficient below is a real multiple
// of a wavenumber: u_along = i X, tau_along = i mu T, u_down = Z, tau_down = mu N. Waves going up:
//   P   X = k,  Z = g,  T = 2 k g,  N = chi         SV   X = n,  Z = k,  T = chi,  N = 2 k n
// with g^2 = k^2 - (w/vp)^2, n^2 = k^2 - (w/vs)^2, chi = k^2 + n^2; going down, Z and T have the other sign.
//
// For k much larger than w/vs the two become the same and digits are lost. So the two shapes that this program works
// with are the first, P, and the second, (SV - P) / kb2 with kb2 = (w/vs)^2, which stays different down to w = 0:
//   X = x2 = -1 / (n + k),  Z = z2 = r / (g + k),  T = t2 = 2 k z2 - 1,  N = n2 = -kb2 / (n + k)^2,  r = (vs/vp)^2.
// Amplitudes (first, second) = (P + SV, kb2 SV). Over a thickness h the second also feeds the first (struct Pass).
#pragma once
#include "physics/cplx.hpp"

namespace fwaves {

// A material at one frequency: (w/vp)^2, (w/vs)^2, the shear modulus, lambda + 2 mu and (vs/vp)^2, all complex with
// damping.
struct Medium {
  Cplx ka2, kb2, mu, lam2mu, ratio;
};

struct Material {
  double vp, vs, rho, qp, qs;
};

// Q that does not depend on frequency (the usual logarithmic law; the speeds are the ones at w_ref).
FW_HD Medium medium_at(const Material& m, Cplx w, double w_ref) {
  const Cplx a = (1.0 / 3.14159265358979323846) * log(Cplx{-w.im / w_ref, w.re / w_ref});  // ln(i w / w_ref) / pi
  const Cplx vp = m.vp * (Cplx(1.0) + (1.0 / m.qp) * a), vs = m.vs * (Cplx(1.0) + (1.0 / m.qs) * a);
  const Cplx p = w / vp, s = w / vs;
  const Cplx q = vs / vp;
  return {p * p, s * s, m.rho * (vs * vs), m.rho * (vp * vp), q * q};
}

template <class R>
struct WavesT {
  R k;
  CplxT<R> g, n, chi, x2, z2, t2, n2, mu, ig, in, gap;  // ig, in: one over g and n; gap = (g - n) / kb2
};

template <class R>
FW_HD WavesT<R> waves(const Medium& m, R k) {
  using C = CplxT<R>;
  WavesT<R> w;
  w.k = k;
  w.g = sqrt(C(k * k) - C(m.ka2));
  w.n = sqrt(C(k * k) - C(m.kb2));
  w.chi = C(2.0 * k * k) - C(m.kb2);
  w.x2 = -inv(w.n + k);
  w.z2 = C(m.ratio) * inv(w.g + k);
  w.t2 = 2.0 * k * w.z2 - 1.0;
  w.n2 = -(C(m.kb2) * (w.x2 * w.x2));
  w.mu = m.mu;
  w.ig = inv(w.g);
  w.in = inv(w.n);
  w.gap = (1.0 - C(m.ratio)) * inv(w.g + w.n);
  return w;
}

// What becomes of the amplitudes over a thickness h: first' = p first + f second, second' = s second.
// p = exp(-g h), s = exp(-n h), f = (s - p) / kb2.
template <class R>
struct PassT {
  CplxT<R> p, s, f;
};
template <class R>
FW_HD PassT<R> pass(const Medium& m, const WavesT<R>& w, double h) {
  using C = CplxT<R>;
  const C p = exp(-(h * w.g)), s = exp(-(h * w.n)), c = h * w.gap, y = c * C(m.kb2);  // y = (g - n) h
  // (exp(y) - 1) / y: a series near 0
  C q = 1.0 / 40320.0;
  for (double a : {1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0}) q = q * y + a;
  const C small = p * c * q, large = (s - p) * C(inv(m.kb2));
  const auto near = abs2(y) < R(1.0 / 256.0);
  return {p, s, {select(near, small.re, large.re), select(near, small.im, large.im)}};
}
// Motion, or a reflection, seen from the other end of the thickness.
template <class R>
FW_HD Mat2T<R> operator*(const Mat2T<R>& m, const PassT<R>& t) {
  return {m.a * t.p, m.a * t.f + m.b * t.s, m.c * t.p, m.c * t.f + m.d * t.s};
}
template <class R>
FW_HD Mat2T<R> operator*(const PassT<R>& t, const Mat2T<R>& m) {
  return {t.p * m.a + t.f * m.c, t.p * m.b + t.f * m.d, t.s * m.c, t.s * m.d};
}

// Amplitudes of the two shapes, their sum and difference: s = down + up, d = up - down.
template <class R>
struct PairT {
  CplxT<R> first, second;
};
template <class R>
FW_HD PairT<R> sum_of(const WavesT<R>& w, CplxT<R> X, CplxT<R> N) {
  return {(w.n2 * X - w.x2 * N) * w.in, (w.k * N - w.chi * X) * w.in};
}
template <class R>
FW_HD PairT<R> difference_of(const WavesT<R>& w, CplxT<R> Z, CplxT<R> T) {
  return {(w.z2 * T - w.t2 * Z) * w.ig, 2.0 * w.k * Z - T};
}

// The motion (X; Z) that belongs to the sums S and differences D, one column for each amplitude they stand for.
template <class R>
FW_HD Mat2T<R> motion(const WavesT<R>& w, const Mat2T<R>& S, const Mat2T<R>& D) {
  return {w.k * S.a + w.x2 * S.c, w.k * S.b + w.x2 * S.d, w.g * D.a + w.z2 * D.c, w.g * D.b + w.z2 * D.d};
}

// Crossing an interface from material `from` into `to`. On the `from` side the waves are s = S a, d = D a for the two
// amplitudes a; on return s and d hold the same on the `to` side.
template <class R>
FW_HD void cross(const WavesT<R>& from, const WavesT<R>& to, Mat2T<R>& S, Mat2T<R>& D) {
  using C = CplxT<R>;
  const C q = from.mu / to.mu, gk2 = 2.0 * from.k * from.g;
  const Mat2T<R> u = motion(from, S, D);
  const C N1 = q * (from.chi * S.a + from.n2 * S.c), N2 = q * (from.chi * S.b + from.n2 * S.d);
  const C T1 = q * (gk2 * D.a + from.t2 * D.c), T2 = q * (gk2 * D.b + from.t2 * D.d);
  const PairT<R> s1 = sum_of(to, u.a, N1), s2 = sum_of(to, u.b, N2), d1 = difference_of(to, u.c, T1), d2 = difference_of(to, u.d, T2);
  S = {s1.first, s2.first, s1.second, s2.second};
  D = {d1.first, d2.first, d1.second, d2.second};
}

}  // namespace fwaves
