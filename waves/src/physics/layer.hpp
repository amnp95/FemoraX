// Plane waves in one flat layer for one horizontal wavenumber k (docs/method.md, "One layer").
//
// Axes: along the wavenumber, across it, and down. Time factor exp(+i w t), w = 2 pi f - i sigma. The horizontal
// displacement and shear stress carry a factor i that is taken out, so that every coefficient below is a real multiple
// of a wavenumber: u_along = i X, tau_along = i mu T, u_down = Z, tau_down = mu N.
//   P  going down: X = k,  Z = -g, T = -2 k g, N = chi      SV going down: X = n, Z = -k, T = -chi, N = 2 k n
//   P  going up:   X = k,  Z = +g, T = +2 k g, N = chi      SV going up:   X = n, Z = +k, T = +chi, N = 2 k n
// with g^2 = k^2 - (w/vp)^2, n^2 = k^2 - (w/vs)^2, chi = k^2 + n^2.
#pragma once
#include "physics/cplx.hpp"

namespace fwaves {

// A material at one frequency: (w/vp)^2, (w/vs)^2, the shear modulus and lambda + 2 mu, all complex with damping.
struct Medium {
  Cplx ka2, kb2, mu, lam2mu;
};

struct Material {
  double vp, vs, rho, qp, qs;
};

// Q that does not depend on frequency (the usual logarithmic law; the speeds are the ones at w_ref).
FW_HD Medium medium_at(const Material& m, Cplx w, double w_ref) {
  const Cplx a = (1.0 / 3.14159265358979323846) * log(Cplx{-w.im / w_ref, w.re / w_ref});  // ln(i w / w_ref) / pi
  const Cplx vp = m.vp * (Cplx(1.0) + (1.0 / m.qp) * a), vs = m.vs * (Cplx(1.0) + (1.0 / m.qs) * a);
  const Cplx p = w / vp, s = w / vs;
  return {p * p, s * s, m.rho * (vs * vs), m.rho * (vp * vp)};
}

template <class R>
struct WavesT {
  R k;
  CplxT<R> g, n, chi, mu, ig, in, ikb2;  // ig, in, ikb2: one over g, n and (w/vs)^2
};

template <class R>
FW_HD WavesT<R> waves(const Medium& m, R k) {
  using C = CplxT<R>;
  WavesT<R> w;
  w.k = k;
  w.g = sqrt(C(k * k) - C(m.ka2));
  w.n = sqrt(C(k * k) - C(m.kb2));
  w.chi = C(2.0 * k * k) - C(m.kb2);
  w.mu = m.mu;
  w.ig = inv(w.g);
  w.in = inv(w.n);
  w.ikb2 = C(inv(m.kb2));
  return w;
}

// Up- and down-going amplitudes (P, SV) and their sum and difference: s = down + up, d = up - down.
template <class R>
struct PairT {
  CplxT<R> p, s;
};
template <class R>
FW_HD PairT<R> sum_of(const WavesT<R>& w, CplxT<R> X, CplxT<R> N) {
  return {(2.0 * w.k * X - N) * w.ikb2, (w.k * N - w.chi * X) * w.in * w.ikb2};
}
template <class R>
FW_HD PairT<R> difference_of(const WavesT<R>& w, CplxT<R> Z, CplxT<R> T) {
  return {(w.k * T - w.chi * Z) * w.ig * w.ikb2, (2.0 * w.k * Z - T) * w.ikb2};
}

// Crossing an interface from material `from` into `to`. On the `from` side the waves are s = S a, d = D a for the two
// amplitudes a = (P, SV); on return s and d hold the same on the `to` side.
template <class R>
FW_HD void cross(const WavesT<R>& from, const WavesT<R>& to, Mat2T<R>& S, Mat2T<R>& D) {
  using C = CplxT<R>;
  const C q = from.mu / to.mu;
  const C gk2 = 2.0 * from.k * from.g, nk2 = 2.0 * from.k * from.n;
  const C X1 = from.k * S.a + from.n * S.c, X2 = from.k * S.b + from.n * S.d;
  const C N1 = q * (from.chi * S.a + nk2 * S.c), N2 = q * (from.chi * S.b + nk2 * S.d);
  const C Z1 = from.g * D.a + from.k * D.c, Z2 = from.g * D.b + from.k * D.d;
  const C T1 = q * (gk2 * D.a + from.chi * D.c), T2 = q * (gk2 * D.b + from.chi * D.d);
  const PairT<R> s1 = sum_of(to, X1, N1), s2 = sum_of(to, X2, N2), d1 = difference_of(to, Z1, T1), d2 = difference_of(to, Z2, T2);
  S = {s1.p, s2.p, s1.s, s2.s};
  D = {d1.p, d2.p, d1.s, d2.s};
}

}  // namespace fwaves
