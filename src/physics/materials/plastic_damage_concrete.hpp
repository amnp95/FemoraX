#pragma once

// PlasticDamageConcrete: concrete that cracks in tension and crushes in compression, with permanent strains and a stiffness
// that comes back when cracks close.
//
// Port of OpenSees SRC/material/nD/ASDConcrete3DMaterial.cpp (`nDMaterial ASDConcrete3D`; M. Petracca, ASDEA), OpenSees commit
// 7c26b36b711664930be16e585a7daa82d6a5a918, function compute(), and of SRC/material/nD/PlateFiberMaterial.cpp for the stress
// through a shell's thickness. The effective stress (of the uncracked material) follows Hooke's law from the last state; its
// tensile and compressive parts (its principal stresses above and below zero) drive one equivalent strain each through
// Lubliner's criterion; each has a law of points (the total strain x, the stress y, the effective stress q) that gives its
// plastic strain x - q / E and its damage 1 - y / q. The laws are made and fitted to the element's size on the host
// (compile/concrete_laws.hpp).
//
// Not ported: IMPL-EX, the crack planes (-crackPlanes: one history a direction) and the viscosity (-eta); the numerical tangent
// (-tangent). The tangent is OpenSees' default, the secant stiffness: not symmetric.
//
// FemoraX's own (docs/deviations.md, "PlasticDamageConcrete"):
// - the state is the effective stress less Hooke's stress of the total strain (6 values) and the two equivalent strains: a
//   state of zeros is the untouched material, and the strain is not kept;
// - the principal stresses by Jacobi rotations down to rounding (OpenSees stops at 1e-8 in the model's stress units);
// - in a shell the stress through the thickness is brought to zero in every evaluation from the committed strain there, down to a
//   part of the stresses' size, in a few passes (OpenSees: from the last iterate, in at most 21 passes that cracked concrete
//   can need a hundred times over).

#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/macros.hpp"

namespace femorax {

inline constexpr int kHardeningPoints = 16;

// The points of a law; the first is (0, 0, 0). Past the last one the last slope goes on where it rises, else the last value.
struct HardeningLaw {
  int n = 0;
  double x_tol = 0.0, y_tol = 0.0;
  double x[kHardeningPoints] = {}, y[kHardeningPoints] = {}, q[kHardeningPoints] = {};

  struct Point {
    double x, y, d, q;
  };
  // evaluateAt
  FEMORAX_HD static Point at(const HardeningLaw& law, double x) {
    int i = 1;
    while (i < law.n && x > law.x[i] + law.x_tol) ++i;
    double x1, x2, y1, y2, q1, q2;
    if (i < law.n) {
      x1 = law.x[i - 1], x2 = law.x[i];
      y1 = law.y[i - 1], y2 = law.y[i];
      q1 = law.q[i - 1], q2 = law.q[i];
    } else {
      const int l = law.n - 1;
      x1 = law.x[l], x2 = x;
      y1 = law.y[l], q1 = law.q[l];
      const double span = x - x1, back = x1 - law.x[l - 1];
      const double ty = (y1 - law.y[l - 1]) / back, tq = (q1 - law.q[l - 1]) / back;
      y2 = ty > 0.0 ? y1 + span * ty : y1;
      q2 = tq > 0.0 ? q1 + span * tq : q1;
    }
    const double span = x2 - x1, ratio = span > 0.0 ? (x - x1) / span : 0.0;
    double y = y1 + (y2 - y1) * ratio, q = q1 + (q2 - q1) * ratio;
    y = y > law.y_tol ? y : law.y_tol;
    q = q > law.y_tol ? q : law.y_tol;
    return {x, y, 1.0 - y / q, q};
  }
};

struct PlasticDamageConcrete {
  // The effective stress less Hooke's (11 22 33 12 23 31), the strains xt and xc; for a layer of a shell also the strain through
  // the thickness and the compressive damage.
  static constexpr int NSTATE = 8, NLAYER = 10;

  struct Params {
    double E = 0.0, nu = 0.0, rho = 0.0;
    double Kc = 2.0 / 3.0;    // the shape of the criterion under triaxial compression
    double cdf = 0.0;         // how much cracks weaken the compression
    double fcft_ratio = 1.0;  // compressive over tensile strength, at least 5 (concrete_laws.hpp)
    HardeningLaw tension, compression;
  };

  // The principal stresses s[0] >= s[1] >= s[2] of S (11 22 33 12 23 31) and their directions, the columns of V.
  FEMORAX_HD static void principal(const double S[6], double s[3], double V[3][3]) {
    double a[3] = {S[3], S[4], S[5]};  // 12 23 31: a[i] couples i and i + 1
    for (int i = 0; i < 3; ++i) {
      s[i] = S[i];
      for (int j = 0; j < 3; ++j) V[i][j] = i == j ? 1.0 : 0.0;
    }
    for (int sweep = 0; sweep < 12; ++sweep) {
      bool turned = false;
      for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        const double aij = a[i], size = std::fabs(s[i]) + std::fabs(s[j]) + std::fabs(s[k]);
        if (std::fabs(aij) <= 1e-17 * size) {
          a[i] = 0.0;
          continue;
        }
        turned = true;
        const double h = (s[j] - s[i]) / aij;
        const double t = h > 0.0 ? 2.0 / (h + std::sqrt(4.0 + h * h)) : -2.0 / (-h + std::sqrt(4.0 + h * h));
        const double c = 1.0 / std::sqrt(1.0 + t * t), sn = t * c, tau = sn / (1.0 + c);
        s[i] -= t * aij;
        s[j] += t * aij;
        a[i] = 0.0;
        const double hj = a[j], gk = a[k];  // j couples j and k, k couples k and i
        a[j] = hj + sn * (gk - hj * tau);
        a[k] = gk - sn * (hj + gk * tau);
        for (int l = 0; l < 3; ++l) {
          const double g = V[l][i], w = V[l][j];
          V[l][i] = g - sn * (w + g * tau);
          V[l][j] = w + sn * (g - w * tau);
        }
      }
      if (!turned) break;
    }
    const auto order = [&](int i, int j) {
      if (s[i] < s[j]) {
        const double t = s[i];
        s[i] = s[j];
        s[j] = t;
        for (int l = 0; l < 3; ++l) {
          const double v = V[l][i];
          V[l][i] = V[l][j];
          V[l][j] = v;
        }
      }
    };
    order(0, 1);
    order(1, 2);
    order(0, 1);
  }

  // Lubliner's criterion for s1 >= s2 >= s3, over the compressive strength.
  FEMORAX_HD static double lubliner(const Params& p, double s1, double s2, double s3) {
    constexpr double alpha = 0.16 / 1.32;  // the strength in equal biaxial compression is 1.16 of the uniaxial one
    const double gamma = 3.0 * (1.0 - p.Kc) / (2.0 * p.Kc - 1.0);
    const double beta = p.fcft_ratio * (1.0 - alpha) - (1.0 + alpha);
    const double I1 = s1 + s2 + s3, m = I1 / 3.0;
    const double J2 = 0.5 * ((s1 - m) * (s1 - m) + (s2 - m) * (s2 - m) + (s3 - m) * (s3 - m));
    return 1.0 / (1.0 - alpha) * (alpha * I1 + std::sqrt(3.0 * J2) + (s1 > 0.0 ? beta * s1 : gamma * s1));
  }

  // What one evaluation gives: the parts of the trial effective stress and their damages.
  struct Split {
    double s[3], V[3][3];    // principal effective stresses and directions
    double ST[6], SC[6];     // its tensile and compressive parts
    double xt, xc;           // the new equivalent strains
    double dc_nominal;       // the compressive damage without the step's plastic part
    double dt_plastic, dc_plastic, dt, dc;
  };

  // The principal stresses of the effective stress S and its two parts.
  FEMORAX_HD static void parts(const double S[6], Split& r) {
    principal(S, r.s, r.V);
    for (int i = 0; i < 6; ++i) r.ST[i] = 0.0;
    for (int j = 0; j < 3; ++j)
      if (r.s[j] > 0.0) {
        const double x = r.V[0][j], y = r.V[1][j], z = r.V[2][j], s = r.s[j];
        r.ST[0] += s * x * x;
        r.ST[1] += s * y * y;
        r.ST[2] += s * z * z;
        r.ST[3] += s * x * y;
        r.ST[4] += s * y * z;
        r.ST[5] += s * z * x;
      }
    for (int i = 0; i < 6; ++i) r.SC[i] = S[i] - r.ST[i];
  }

  // From the trial effective stress S and the committed strains xt, xc.
  FEMORAX_HD static void split(const Params& p, const double S[6], double xt, double xc, Split& r) {
    parts(S, r);
    HardeningLaw::Point pt = HardeningLaw::at(p.tension, xt), pc = HardeningLaw::at(p.compression, xc);
    const double xt_pl = pt.x - pt.q / p.E, xc_pl = pc.x - pc.q / p.E;
    const double c1 = r.s[0] < 0.0 ? r.s[0] : 0.0, c2 = r.s[1] < 0.0 ? r.s[1] : 0.0, c3 = r.s[2] < 0.0 ? r.s[2] : 0.0;
    const double xt_trial =
        (r.s[0] < p.tension.y_tol ? 0.0 : lubliner(p, r.s[0], r.s[1], r.s[2]) / p.fcft_ratio / p.E) + xt_pl;
    const double xc_trial = lubliner(p, c1, c2, c3) / p.E + xc_pl;
    if (xt_trial > pt.x) pt = HardeningLaw::at(p.tension, xt_trial);
    if (xc_trial > pc.x) pc = HardeningLaw::at(p.compression, xc_trial);
    r.xt = pt.x;
    r.xc = pc.x;
    const auto plastic_damage = [&](const HardeningLaw::Point& at, double plastic) {
      const double s = (at.x - plastic) * p.E;
      return s > 0.0 ? 1.0 - at.q / s : 0.0;
    };
    r.dt_plastic = plastic_damage(pt, xt_pl);
    r.dc_plastic = plastic_damage(pc, xc_pl);
    if (p.cdf > 0.0) {  // cracks weaken the compression, by the part of the stress that is tensile
      double tensile = 0.0, all = 0.0;
      for (int j = 0; j < 3; ++j) {
        const double s = r.s[j] > 0.0 ? r.s[j] * p.cdf : r.s[j];
        if (s > 0.0) tensile += s;
        all += std::fabs(s);
      }
      const double R = all > 0.0 ? tensile / all : 0.0;
      const HardeningLaw::Point aux = HardeningLaw::at(p.compression, pt.x * p.fcft_ratio);
      const double aux_plastic = plastic_damage(aux, aux.x - aux.q / p.E);
      r.dc_plastic = 1.0 - (1.0 - r.dc_plastic) * (1.0 - R * aux_plastic);
      pc.d = 1.0 - (1.0 - pc.d) * (1.0 - R * aux.d);
    }
    r.dc_nominal = pc.d;
    r.dt = pt.d + r.dt_plastic - pt.d * r.dt_plastic;
    r.dc = pc.d + r.dc_plastic - pc.d * r.dc_plastic;
  }

  FEMORAX_HD static double stress(const Split& r, int i) { return (1.0 - r.dt) * r.ST[i] + (1.0 - r.dc) * r.SC[i]; }

  // Hooke's stress.
  FEMORAX_HD static void hooke(const Params& p, const double eps[6], double S[6]) {
    const double mu = 0.5 * p.E / (1.0 + p.nu), lam = 2.0 * p.nu * mu / (1.0 - 2.0 * p.nu);
    const double volume = lam * (eps[0] + eps[1] + eps[2]);
    for (int i = 0; i < 3; ++i) {
      S[i] = volume + 2.0 * mu * eps[i];
      S[3 + i] = mu * eps[3 + i];
    }
  }

  // The secant stiffness W C0 with W = I - dt PT - dc PC. The projectors are PT = (I + Q) / 2 and PC = (I - Q) / 2, Q the sum of
  // sign(s_j) times the projector on principal direction j, so W = (1 - (dt + dc) / 2) I - (dt - dc) / 2 Q.
  FEMORAX_HD static void secant(const Params& p, const Split& r, double C[6][6]) {
    const double mu = 0.5 * p.E / (1.0 + p.nu), lam = 2.0 * p.nu * mu / (1.0 - 2.0 * p.nu);
    const double own = 1.0 - 0.5 * (r.dt + r.dc), turn = 0.5 * (r.dt - r.dc);
    double W[6][6];
    for (int i = 0; i < 6; ++i)
      for (int k = 0; k < 6; ++k) W[i][k] = i == k ? own : 0.0;
    for (int j = 0; j < 3; ++j) {
      if (r.s[j] == 0.0) continue;
      const double x = r.V[0][j], y = r.V[1][j], z = r.V[2][j], f = r.s[j] > 0.0 ? -turn : turn;
      const double n[6] = {x * x, y * y, z * z, x * y, y * z, z * x};
      for (int i = 0; i < 6; ++i)
        for (int k = 0; k < 6; ++k) W[i][k] += f * n[i] * (k < 3 ? n[k] : 2.0 * n[k]);
    }
    for (int i = 0; i < 6; ++i) {
      const double volume = lam * (W[i][0] + W[i][1] + W[i][2]);
      for (int k = 0; k < 3; ++k) {
        C[i][k] = volume + 2.0 * mu * W[i][k];
        C[i][3 + k] = mu * W[i][3 + k];
      }
    }
  }
  FEMORAX_HD static void initial_tangent(const Params& p, double C[6][6]) {
    Split r{};  // no damage
    secant(p, r, C);
  }

  FEMORAX_HD static void keep(const Split& r, const double hooke_stress[6], Strided<double> trial) {
    for (int i = 0; i < 6; ++i) trial[i] = (1.0 - r.dt_plastic) * r.ST[i] + (1.0 - r.dc_plastic) * r.SC[i] - hooke_stress[i];
    trial[6] = r.xt;
    trial[7] = r.xc;
  }

  // setTrialStrain, getStress and getTangent (order 11 22 33 12 23 31, engineering shears).
  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial, const double eps[6],
                                double sig[6], double C[6][6]) {
    double H[6], S[6];
    hooke(p, eps, H);
    for (int i = 0; i < 6; ++i) S[i] = H[i] + committed[i];
    Split r;
    split(p, S, committed[6], committed[7], r);
    for (int i = 0; i < 6; ++i) sig[i] = stress(r, i);
    secant(p, r, C);
    keep(r, H, trial);
  }

  // A layer of a shell: strains, stresses and stiffness in the order 11 22 12 31 23, the stress through the thickness zero.
  // The strain through the thickness starts from the committed one. A step with the secant stiffness stays short of the solution,
  // and hits it where the layer is not damaged further; after a poor one the slope between the last two values does better, for a
  // step at most kStretch times the last. Once the stress there has changed its sign the solution lies between two strains: a
  // crack that closes makes the layer some hundred times stiffer from one side to the other, so the next step starts from the
  // stiffer end, and after a poor one the line between the ends is taken (the Pegasus rule). A layer that softens much in one
  // step can be without stress there at three strains: the first on the way is the one that small steps lead to.
  // The search ends below kThrough of the largest effective stress.
  static constexpr double kThrough = 1e-11, kStretch = 8.0, kKink = 4.0;
  static constexpr int kThroughPasses = 40;
  FEMORAX_HD static void update_layer(const Params& p, Strided<const double> committed, Strided<double> trial,
                                      const double eps[5], double sig[5], double D[5][5]) {
    double e[6] = {eps[0], eps[1], committed[8], eps[2], eps[4], eps[3]};
    double H[6], S[6], C[6][6];
    struct End {
      double x, s, c, line;  // a strain, the stress there, the secant stiffness, and the stress as the line takes it
    } a{}, b{};              // the last one; the one across the solution
    bool between = false;
    Split r;
    for (int pass = 1;; ++pass) {
      hooke(p, e, H);
      for (int i = 0; i < 6; ++i) S[i] = H[i] + committed[i];
      split(p, S, committed[6], committed[7], r);
      secant(p, r, C);
      const double x = e[2], through = stress(r, 2), first = std::fabs(r.s[0]), last = std::fabs(r.s[2]);
      if (std::fabs(through) <= kThrough * (first > last ? first : last) || pass == kThroughPasses) break;
      End now{x, through, C[2][2], through};
      double to = x - through / now.c;
      if (pass > 1) {
        if ((through > 0.0) != (a.s > 0.0)) {
          between = true;
          b = a;
          b.line = b.s;
        } else if (between) {
          b.line *= a.s / (a.s + through);
        }
        if (between) {
          End& stiff = now.c > b.c ? now : b;
          const double soft = now.c > b.c ? b.c : now.c;
          if (stiff.c > kKink * soft) {
            to = stiff.x - stiff.s / stiff.c;
            stiff.c = 0.0;  // once from each end
          } else {
            to = x - through * (x - b.x) / (through - b.line);
          }
        } else {
          const double slope = (through - a.s) / (x - a.x), most = kStretch * std::fabs(x - a.x);
          if (slope > 0.0 && slope < now.c) to = x - through / slope;
          if (std::fabs(to - x) > most) to = x + (to > x ? most : -most);
        }
      }
      a = now;
      e[2] = to;
    }
    keep(r, H, trial);
    trial[8] = e[2];
    trial[9] = r.dc_nominal;
    in_plane(r, C, sig, D);
  }
  FEMORAX_HD static void in_plane(const Split& r, const double C[6][6], double sig[5], double D[5][5]) {
    constexpr int at[5] = {0, 1, 3, 5, 4};
    for (int i = 0; i < 5; ++i) {
      sig[i] = stress(r, at[i]);
      for (int j = 0; j < 5; ++j) D[i][j] = C[at[i]][at[j]] - C[at[i]][2] * C[2][at[j]] / C[2][2];
    }
  }
  // A layer's stress in the committed state (eps: its strains there), and its stiffness while it is not loaded further. (An
  // update to the same strains would damage it a little more: the damage follows the stress of a whole step.)
  FEMORAX_HD static void committed_layer(const Params& p, Strided<const double> committed, const double eps[5], double sig[5],
                                         double D[5][5]) {
    const double e[6] = {eps[0], eps[1], committed[8], eps[2], eps[4], eps[3]};
    double S[6], C[6][6];
    hooke(p, e, S);
    for (int i = 0; i < 6; ++i) S[i] += committed[i];
    Split r{};
    parts(S, r);
    r.dt = HardeningLaw::at(p.tension, committed[6]).d;
    r.dc = committed[9];
    secant(p, r, C);
    in_plane(r, C, sig, D);
  }
};

}  // namespace femorax
