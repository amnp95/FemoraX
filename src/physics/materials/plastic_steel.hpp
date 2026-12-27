#pragma once

// PlasticSteel: steel plates that yield (von Mises, with isotropic and kinematic hardening), as a layer of a LayeredShell
// section (sections/layered_shell_section.hpp): zero stress through the thickness, the transverse shears included.
//
// The equations of OpenSees SRC/material/nD/J2PlateFibre.cpp (`nDMaterial J2PlateFibre tag E nu sigmaY Hiso Hkin`; Michael H.
// Scott), OpenSees commit 7c26b36b711664930be16e585a7daa82d6a5a918; names close to it. FemoraX's own (docs/deviations.md,
// "PlasticSteel"):
// - the return to the yield surface solves for the multiplier dg alone (Simo & Taylor 1986, "A return mapping algorithm for
//   plane stress elastoplasticity"): in the sum and the difference of the two normal stresses and the three shears the relative
//   stress shrinks by 1 / (1 + dg b) each. OpenSees solves 6 equations for the stresses and dg;
// - the yield check and the solution's tolerance are relative to the yield stress; OpenSees' are fixed numbers, so its
//   behaviour changes with the units (its iteration never meets them with stresses in Pa or kPa and stops after 25 passes);
// - OpenSees' optional other yield stress in compression (sigmaYn) is left out.
//
// Newton's method on g(dg) = 1 - (2/3) Hiso dg - R / q(dg), q the size of the relative stress and R the yield radius: 1 / q is
// a power mean of linear functions, so concave, g is convex and falls, and the iteration climbs from dg = 0 to the root without
// ever passing it: no safeguard is needed.
//
// Strains and stresses in the layer's order 11 22 12 31 23 (engineering shears). State (NLAYER doubles; zeros are the
// untouched steel): 0-4 the plastic strains, 5 the hardening variable, 6 how many plastic steps led to them, with a minus sign
// when the last step was elastic. An elastic step leaves the first six as they are: when the trial state's count shows that it
// already holds them, nothing is copied. A trial buffer must therefore start as zeros or hold a state of the same point.

#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

struct PlasticSteel {
  static constexpr int NLAYER = 7;
  // A step of the return from g leaves about g^2: from here on it is the last.
  static constexpr double kLast = 1.0e-8;

  struct Params {
    double E = 0.0, nu = 0.0, rho = 0.0;
    double fy = 0.0, Hiso = 0.0, Hkin = 0.0;
    double C00 = 0.0, C01 = 0.0, G = 0.0;  // the elastic stiffness in plane stress, from E and nu (make)
  };
  FEMORAX_HD static Params make(double E, double nu, double rho, double fy, double Hiso, double Hkin) {
    const double C00 = E / (1.0 - nu * nu);
    return {E, nu, rho, fy, Hiso, Hkin, C00, nu * C00, 0.5 * E / (1.0 + nu)};
  }

  FEMORAX_HD static void elastic_tangent(const Params& p, double D[5][5]) {
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j) D[i][j] = 0.0;
    D[0][0] = D[1][1] = p.C00;
    D[0][1] = D[1][0] = p.C01;
    D[2][2] = D[3][3] = D[4][4] = p.G;
  }

  // The stress of the plastic strains ep at the strains eps.
  FEMORAX_HD static void stress(const Params& p, const double eps[5], const double ep[5], double sig[5]) {
    const double e0 = eps[0] - ep[0], e1 = eps[1] - ep[1];
    sig[0] = p.C00 * e0 + p.C01 * e1;
    sig[1] = p.C01 * e0 + p.C00 * e1;
    for (int i = 2; i < 5; ++i) sig[i] = p.G * (eps[i] - ep[i]);
  }
  // The relative stress: sig less the back stress of the plastic strains.
  FEMORAX_HD static void relative(const Params& p, const double sig[5], const double ep[5], double xsi[5]) {
    const double h = 2.0 / 3.0 * p.Hkin;
    xsi[0] = sig[0] - h * (2.0 * ep[0] + ep[1]);
    xsi[1] = sig[1] - h * (2.0 * ep[1] + ep[0]);
    for (int i = 2; i < 5; ++i) xsi[i] = sig[i] - 0.5 * h * ep[i];
  }

  // The tangent at a relative stress xsi of size q after a plastic step dg: Xi - n n^T / (n . P xsi + beta) with
  // Xi = (C^-1 + dg / (1 + (2/3) Hkin dg) P)^-1 and n = Xi P xsi (Simo & Hughes 1998, box 3.3).
  FEMORAX_HD static void plastic_tangent(const Params& p, const double xsi[5], double q, double dg, double D[5][5]) {
    const double t1 = 1.0 + 2.0 / 3.0 * p.Hkin * dg, t2 = 1.0 - 2.0 / 3.0 * p.Hiso * dg, r = dg / t1;
    // Xi in the sum and the difference of the normal components, and in the shears.
    const double Cs = p.C00 + p.C01, Cd = p.C00 - p.C01;
    const double Xs = Cs / (1.0 + r * Cs / 3.0), Xd = Cd / (1.0 + r * Cd), Xg = p.G / (1.0 + r * 2.0 * p.G);
    const double Ps = (xsi[0] + xsi[1]) / 3.0, Pd = xsi[0] - xsi[1];
    double n[5];
    n[0] = 0.5 * (Xs * Ps + Xd * Pd);
    n[1] = 0.5 * (Xs * Ps - Xd * Pd);
    for (int i = 2; i < 5; ++i) n[i] = Xg * 2.0 * xsi[i];
    double a = n[0] * 0.5 * (Ps + Pd) + n[1] * 0.5 * (Ps - Pd);
    for (int i = 2; i < 5; ++i) a += n[i] * 2.0 * xsi[i];
    a += 2.0 / 3.0 * (t1 / t2) * (p.Hiso * t1 + p.Hkin * t2) * q * q;
    const double s = 1.0 / a;
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j) D[i][j] = -s * n[i] * n[j];
    D[0][0] += 0.5 * (Xs + Xd);
    D[1][1] += 0.5 * (Xs + Xd);
    D[0][1] += 0.5 * (Xs - Xd);
    D[1][0] += 0.5 * (Xs - Xd);
    for (int i = 2; i < 5; ++i) D[i][i] += Xg;
  }
  FEMORAX_HD static double size(const double xsi[5]) {
    const double s = xsi[0] + xsi[1], d = xsi[0] - xsi[1];
    return std::sqrt(s * s / 6.0 + 0.5 * d * d + 2.0 * (xsi[2] * xsi[2] + xsi[3] * xsi[3] + xsi[4] * xsi[4]));
  }

  // Whether untouched steel stays elastic at the strains eps, with a margin for rounding.
  FEMORAX_HD static bool stays_elastic(const Params& p, const double eps[5]) {
    const double ep[5] = {};
    double sig[5];
    stress(p, eps, ep, sig);
    const double a = sig[0] + sig[1], d = sig[0] - sig[1];
    return a * a / 6.0 + 0.5 * d * d + 2.0 * (sig[2] * sig[2] + sig[3] * sig[3] + sig[4] * sig[4]) <=
           2.0 / 3.0 * p.fy * p.fy * (1.0 - 1.0e-12);
  }

  template <SectionStiffness Want = SectionStiffness::Reported>
  FEMORAX_HD static void update_layer(const Params& p, Strided<const double> committed, Strided<double> trial,
                                      const double eps[5], double sig[5], double D[5][5]) {
    double ep[5], xsi[5];
    for (int i = 0; i < 5; ++i) ep[i] = committed[i];
    const double alpha = committed[5], count = std::fabs(committed[6]);
    stress(p, eps, ep, sig);
    relative(p, sig, ep, xsi);
    const double R = 0.81649658092772603 * (p.fy + p.Hiso * alpha);  // sqrt(2/3)
    double q = size(xsi);
    if (q <= R * (1.0 + 1.0e-14)) {
      const double held = trial[6];
      if (std::fabs(held) != count) {
        for (int i = 0; i < 5; ++i) trial[i] = ep[i];
        trial[5] = alpha;
      }
      if (held != -count) trial[6] = -count;
      if constexpr (Want != SectionStiffness::None) elastic_tangent(p, D);
      return;
    }
    const double h = 2.0 / 3.0 * p.Hkin, hi = 2.0 / 3.0 * p.Hiso;
    const double bs = (p.C00 + p.C01) / 3.0 + h, bd = 2.0 * p.G + h;  // the rates of the sum, and of the difference and the shears
    const double s0 = xsi[0] + xsi[1], d0 = xsi[0] - xsi[1];
    const double A = s0 * s0 / 6.0;
    const double B = 0.5 * d0 * d0 + 2.0 * (xsi[2] * xsi[2] + xsi[3] * xsi[3] + xsi[4] * xsi[4]);
    double dg = 0.0, us = 1.0, ud = 1.0;
    for (int it = 0; it < 30; ++it) {
      const double As = A * us * us, Bd = B * ud * ud;
      const double inverse = 1.0 / (As + Bd), t = R * std::sqrt((As + Bd)) * inverse;  // R / q
      const double g = 1.0 - hi * dg - t;
      if (g <= 1.0e-14) break;
      dg += g / (hi + t * (As * bs * us + Bd * bd * ud) * inverse);
      const double ws = 1.0 + bs * dg, wd = 1.0 + bd * dg, both = 1.0 / (ws * wd);
      us = wd * both;
      ud = ws * both;
      if (g <= kLast) break;
    }
    const double s1 = s0 * us, d1 = d0 * ud;
    q = std::sqrt(A * us * us + B * ud * ud);
    xsi[0] = 0.5 * (s1 + d1);
    xsi[1] = 0.5 * (s1 - d1);
    for (int i = 2; i < 5; ++i) xsi[i] *= ud;
    ep[0] += dg * (2.0 * xsi[0] - xsi[1]) / 3.0;
    ep[1] += dg * (2.0 * xsi[1] - xsi[0]) / 3.0;
    for (int i = 2; i < 5; ++i) ep[i] += dg * 2.0 * xsi[i];
    sig[0] = xsi[0] + h * (2.0 * ep[0] + ep[1]);
    sig[1] = xsi[1] + h * (2.0 * ep[1] + ep[0]);
    for (int i = 2; i < 5; ++i) sig[i] = xsi[i] + 0.5 * h * ep[i];
    for (int i = 0; i < 5; ++i) trial[i] = ep[i];
    trial[5] = alpha + dg * 0.81649658092772603 * q;
    trial[6] = count + 1.0;
    if constexpr (Want != SectionStiffness::None) plastic_tangent(p, xsi, q, dg, D);
  }

  // The stress and the stiffness of a committed state, whose strains are eps: after a plastic step the elastoplastic stiffness
  // of the point on its yield surface.
  FEMORAX_HD static void committed_layer(const Params& p, Strided<const double> committed, const double eps[5], double sig[5],
                                         double D[5][5]) {
    double ep[5];
    for (int i = 0; i < 5; ++i) ep[i] = committed[i];
    stress(p, eps, ep, sig);
    if (committed[6] <= 0.0) {
      elastic_tangent(p, D);
      return;
    }
    double xsi[5];
    relative(p, sig, ep, xsi);
    plastic_tangent(p, xsi, size(xsi), 0.0, D);
  }
};

}  // namespace femorax
