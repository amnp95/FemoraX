// One pass up and one pass down through all layers for one frequency and one wavenumber: the motion at every receiver
// depth from every source depth (docs/method.md, "All depths in two passes").
#pragma once
#include "physics/layer.hpp"

namespace fwaves {

// A horizontal plane where something happens: a material change, a source depth or a receiver depth. Plane 0 is the
// free surface; `h` is the distance from the plane above it.
struct Plane {
  double h;
  int above, below;  // materials on the two sides (equal when nothing changes)
  int source, receiver;  // source depth and receiver depth at this plane, or -1
};

// What a reflection, or the motion at a receiver per unit wave, needs: a 2 x 2 matrix for P-SV and a number for SH.
template <class R>
struct ReflT {
  Mat2T<R> m;
  CplxT<R> h;
};
using Refl = ReflT<double>;

inline constexpr int kFunctions = 10;  // functions of distance per pair of depths
// Which Bessel function goes with each function: J0 (3), J1 (4), J2 (2), J3 (1).
inline constexpr int kBesselOf[kFunctions] = {0, 0, 0, 1, 1, 1, 1, 2, 2, 3};
inline constexpr int kFirstOf[5] = {0, 3, 7, 9, 10};

template <class R>
FW_HD ReflT<R> through(const ReflT<R>& r, CplxT<R> ep, CplxT<R> es) {  // reflection seen from the other side of a layer
  return {{ep * ep * r.m.a, ep * es * r.m.b, ep * es * r.m.c, es * es * r.m.d}, es * es * r.h};
}

// `rd(is)`: reflection from below at each source depth; `below(is, ir)`: motion at receiver ir under source is per unit
// wave going down; `above(ir)`: motion at receiver ir per unit wave going up. All are work space of the caller.
// `active(is)`: whether this source depth still needs this wavenumber. `out(is, ir, c, value)` takes the results.
template <class Real, class Planes, class Media, class Rd, class Below, class Above, class Active, class Out>
FW_HD void sweep(const Planes& plane, int np, const Media& medium, Real k, int nr, const Rd& rd, const Below& below,
                 const Above& above, const Active& active, const Out& out) {
  using C = CplxT<Real>;
  using Mat = Mat2T<Real>;
  using Reflection = ReflT<Real>;
  using W = WavesT<Real>;
  // Up: from the half-space at the bottom (nothing comes back) to the surface.
  Reflection R{};
  int lowest = nr;  // receivers already passed on the way up: lowest .. nr - 1
  W w = waves(medium(plane(np - 1).below), k);
  for (int b = np - 1; b >= 0; --b) {
    const Plane p = plane(b);
    if (p.receiver >= 0) {
      lowest = p.receiver;
      const Mat S{1.0 + R.m.a, R.m.b, R.m.c, 1.0 + R.m.d}, D{R.m.a - 1.0, R.m.b, R.m.c, R.m.d - 1.0};
      above(p.receiver) = Reflection{{w.k * S.a + w.n * S.c, w.k * S.b + w.n * S.d, w.g * D.a + w.k * D.c, w.g * D.b + w.k * D.d}, 1.0 + R.h};
    }
    if (p.source >= 0) {
      rd(p.source) = R;
      for (int ir = lowest; ir < nr; ++ir)
        if (!(p.receiver == ir)) below(p.source, ir) = above(ir);
    }
    if (b == 0) break;
    Reflection t{{1.0, 0.0, 0.0, 1.0}, 1.0};
    if (p.above != p.below) {
      const W v = waves(medium(p.above), k);
      Mat S{1.0 + R.m.a, R.m.b, R.m.c, 1.0 + R.m.d}, D{R.m.a - 1.0, R.m.b, R.m.c, R.m.d - 1.0};
      cross(w, v, S, D);
      const Mat down{0.5 * (S.a - D.a), 0.5 * (S.b - D.b), 0.5 * (S.c - D.c), 0.5 * (S.d - D.d)};
      const Mat up{0.5 * (S.a + D.a), 0.5 * (S.b + D.b), 0.5 * (S.c + D.c), 0.5 * (S.d + D.d)};
      t.m = inv(down);
      R.m = up * t.m;
      const C q = w.mu * w.n * inv(v.mu) * v.in, u = 1.0 + R.h, s = q * (1.0 - R.h), f = inv(u + s);
      t.h = 2.0 * f;
      R.h = (u - s) * f;
      w = v;
    }
    const C ep = exp(-(p.h * w.g)), es = exp(-(p.h * w.n));
    for (int ir = lowest; ir < nr; ++ir) {  // below plane b + everything: now per unit wave at the plane above
      Reflection v = above(ir);
      if (p.above != p.below) {
        v.m = v.m * t.m;
        v.h = v.h * t.h;
      }
      above(ir) = Reflection{{v.m.a * ep, v.m.b * es, v.m.c * ep, v.m.d * es}, v.h * es};
    }
    R = through(R, ep, es);
  }

  // Down: from the free surface. `w` is the first layer.
  {
    // No stress at the surface: T = 2 k g dP + chi dS = 0, N = chi sP + 2 k n sS = 0 for down = R up.
    const C a = w.chi, gk2 = 2.0 * k * w.g, nk2 = 2.0 * k * w.n;
    const Mat dn{-gk2, -a, a, nk2}, up{gk2, a, a, nk2};  // stress of the waves going down and up
    const Mat m = inv(dn) * up;
    R = Reflection{{-m.a, -m.b, -m.c, -m.d}, 1.0};
  }
  int passed = 0;  // receivers above or at the current plane: 0 .. passed - 1
  for (int b = 0; b < np; ++b) {
    const Plane p = plane(b);
    if (b > 0) {
      const C ep = exp(-(p.h * w.g)), es = exp(-(p.h * w.n));
      R = through(R, ep, es);
      Reflection t{{1.0, 0.0, 0.0, 1.0}, 1.0};
      if (p.above != p.below) {
        const W v = waves(medium(p.below), k);
        Mat S{1.0 + R.m.a, R.m.b, R.m.c, 1.0 + R.m.d}, D{1.0 - R.m.a, -R.m.b, -R.m.c, 1.0 - R.m.d};
        cross(w, v, S, D);
        const Mat down{0.5 * (S.a - D.a), 0.5 * (S.b - D.b), 0.5 * (S.c - D.c), 0.5 * (S.d - D.d)};
        const Mat up{0.5 * (S.a + D.a), 0.5 * (S.b + D.b), 0.5 * (S.c + D.c), 0.5 * (S.d + D.d)};
        t.m = inv(up);
        R.m = down * t.m;
        const C q = w.mu * w.n * inv(v.mu) * v.in, u = 1.0 + R.h, s = q * (1.0 - R.h), f = inv(u + s);
        t.h = 2.0 * f;
        R.h = (u - s) * f;
        w = v;
      }
      for (int ir = 0; ir < passed; ++ir) {
        Reflection v = above(ir);
        v.m = Mat{v.m.a * ep, v.m.b * es, v.m.c * ep, v.m.d * es};
        v.h = v.h * es;
        if (p.above != p.below) {
          v.m = v.m * t.m;
          v.h = v.h * t.h;
        }
        above(ir) = v;
      }
    }
    if (p.receiver >= 0) {
      passed = p.receiver + 1;
      const Mat S{1.0 + R.m.a, R.m.b, R.m.c, 1.0 + R.m.d}, D{1.0 - R.m.a, -R.m.b, -R.m.c, 1.0 - R.m.d};
      above(p.receiver) = Reflection{{w.k * S.a + w.n * S.c, w.k * S.b + w.n * S.d, w.g * D.a + w.k * D.c, w.g * D.b + w.k * D.d}, 1.0 + R.h};
    }
    if (p.source < 0 || !active(p.source)) continue;

    // The five source terms: jumps of the motion and stress at the source plane (docs/method.md, "The source").
    //   a: stretching along k (T = k); b: stretching down (Z, T); c: shear along-down (X); d, e: SH.
    const Medium m = medium(p.below);
    const C imu = inv(m.mu), il = inv(m.lam2mu), lam = 1.0 - 2.0 * (C(m.mu) * il);
    const PairT<Real> da = difference_of(w, C(0.0), k * imu), db = difference_of(w, il, -(k * lam * imu)), sc = sum_of(w, imu, C(0.0));
    // down = (s - d) / 2, up = (s + d) / 2: jumps of the two going waves
    const C jd[3][2] = {{-0.5 * da.p, -0.5 * da.s}, {-0.5 * db.p, -0.5 * db.s}, {0.5 * sc.p, 0.5 * sc.s}};
    const C ju[3][2] = {{0.5 * da.p, 0.5 * da.s}, {0.5 * db.p, 0.5 * db.s}, {0.5 * sc.p, 0.5 * sc.s}};
    const C he = 0.5 * k * imu * w.in, hd = 0.5 * imu;  // SH: d: u = 1/mu; e: stress k
    const Reflection B = rd(p.source);
    const Mat up = inv(one_minus(B.m * R.m)), dn = inv(one_minus(R.m * B.m));
    const C sh = inv(1.0 - B.h * R.h);
    C U[3][2], V[3][2];
    for (int c = 0; c < 3; ++c) {
      const C x = B.m.a * jd[c][0] + B.m.b * jd[c][1] - ju[c][0], y = B.m.c * jd[c][0] + B.m.d * jd[c][1] - ju[c][1];
      U[c][0] = up.a * x + up.b * y;
      U[c][1] = up.c * x + up.d * y;
      const C e = jd[c][0] - R.m.a * ju[c][0] - R.m.b * ju[c][1], f = jd[c][1] - R.m.c * ju[c][0] - R.m.d * ju[c][1];
      V[c][0] = dn.a * e + dn.b * f;
      V[c][1] = dn.c * e + dn.d * f;
    }
    const C Ud = sh * (B.h * hd - hd), Ue = sh * (-(B.h * he) - he);  // d: down = up = hd; e: down = -he, up = +he
    const C Vd = sh * (hd - R.h * hd), Ve = sh * (-he - R.h * he);
    for (int ir = 0; ir < nr; ++ir) {
      const bool from_below = ir < passed;
      const Reflection v = from_below ? Reflection(above(ir)) : Reflection(below(p.source, ir));
      const C(&A)[3][2] = from_below ? U : V;
      const C Xa = v.m.a * A[0][0] + v.m.b * A[0][1], Za = v.m.c * A[0][0] + v.m.d * A[0][1];
      const C Xb = v.m.a * A[1][0] + v.m.b * A[1][1], Zb = v.m.c * A[1][0] + v.m.d * A[1][1];
      const C Xc = v.m.a * A[2][0] + v.m.b * A[2][1], Zc = v.m.c * A[2][0] + v.m.d * A[2][1];
      const C Cd = v.h * (from_below ? Ud : Vd), Ce = v.h * (from_below ? Ue : Ve);
      out(p.source, ir, 0, Za);
      out(p.source, ir, 1, Zb);
      out(p.source, ir, 2, Xc + Cd);
      out(p.source, ir, 3, Zc);
      out(p.source, ir, 4, -Xa);
      out(p.source, ir, 5, -Xb);
      out(p.source, ir, 6, -(Xa + Ce));
      out(p.source, ir, 7, -Za);
      out(p.source, ir, 8, Cd - Xc);
      out(p.source, ir, 9, Xa - Ce);
    }
  }
}

}  // namespace fwaves
