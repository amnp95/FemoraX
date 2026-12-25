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
#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

inline constexpr int kHardeningPoints = 16;

// The points of a law; the first is (0, 0, 0). dy and dq are the slopes that lead to each point and, at 0, those past the last
// one, where the last slope goes on if it rises (set_slopes, once the points are there).
struct HardeningLaw {
  int n = 0;
  double x_tol = 0.0, y_tol = 0.0;
  double x[kHardeningPoints] = {}, y[kHardeningPoints] = {}, q[kHardeningPoints] = {};
  double dy[kHardeningPoints] = {}, dq[kHardeningPoints] = {};

  struct Point {
    double x, y, d, q, dy, dq;
  };
  FEMORAX_HD static void set_slopes(HardeningLaw& law) {
    for (int i = 1; i < law.n; ++i) {
      const double span = law.x[i] - law.x[i - 1];
      law.dy[i] = span > 0.0 ? (law.y[i] - law.y[i - 1]) / span : 0.0;
      law.dq[i] = span > 0.0 ? (law.q[i] - law.q[i - 1]) / span : 0.0;
    }
    law.dy[0] = law.dy[law.n - 1] > 0.0 ? law.dy[law.n - 1] : 0.0;
    law.dq[0] = law.dq[law.n - 1] > 0.0 ? law.dq[law.n - 1] : 0.0;
  }
  // evaluateAt
  FEMORAX_HD static Point at(const HardeningLaw& law, double x) {
    int i = 1;
    while (i < law.n && x > law.x[i] + law.x_tol) ++i;
    const int to = i < law.n ? i : 0;
    const double span = x - law.x[i - 1];
    Point p{x, law.y[i - 1] + span * law.dy[to], 0.0, law.q[i - 1] + span * law.dq[to], law.dy[to], law.dq[to]};
    if (p.y <= law.y_tol) p.y = law.y_tol, p.dy = 0.0;
    if (p.q <= law.y_tol) p.q = law.y_tol, p.dq = 0.0;
    p.d = 1.0 - p.y / p.q;
    return p;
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
    HardeningLaw::Point t, c;  // the laws at the new equivalent strains
    double dc_nominal;       // the compressive damage without the step's plastic part
    double dt_plastic, dc_plastic, dt, dc;
  };
  // The laws at a committed state, whose plastic strains the step starts from.
  struct Start {
    HardeningLaw::Point t, c;
    double t_plastic, c_plastic;
  };
  FEMORAX_HD static Start start(const Params& p, double xt, double xc) {
    Start from{HardeningLaw::at(p.tension, xt), HardeningLaw::at(p.compression, xc), 0.0, 0.0};
    from.t_plastic = from.t.x - from.t.q / p.E;
    from.c_plastic = from.c.x - from.c.q / p.E;
    return from;
  }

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

  // The damage that the plastic strain adds in a step: 1 - q over the effective stress the step would reach without it.
  FEMORAX_HD static double plastic_damage(const Params& p, const HardeningLaw::Point& at, double plastic) {
    const double s = (at.x - plastic) * p.E;
    return s > 0.0 ? 1.0 - at.q / s : 0.0;
  }
  // The part of the principal stresses that is tensile, the tensile ones scaled by cdf.
  FEMORAX_HD static double tensile_part(const Params& p, const double s[3], double& all) {
    double tensile = 0.0;
    all = 0.0;
    for (int j = 0; j < 3; ++j) {
      const double x = s[j] > 0.0 ? s[j] * p.cdf : s[j];
      if (x > 0.0) tensile += x;
      all += std::fabs(x);
    }
    return all > 0.0 ? tensile / all : 0.0;
  }

  // From the trial effective stress S.
  FEMORAX_HD static void split(const Params& p, const double S[6], const Start& from, Split& r) {
    parts(S, r);
    r.t = from.t;
    r.c = from.c;
    const double c1 = r.s[0] < 0.0 ? r.s[0] : 0.0, c2 = r.s[1] < 0.0 ? r.s[1] : 0.0, c3 = r.s[2] < 0.0 ? r.s[2] : 0.0;
    const double xt = (r.s[0] < p.tension.y_tol ? 0.0 : lubliner(p, r.s[0], r.s[1], r.s[2]) / p.fcft_ratio / p.E) + from.t_plastic;
    const double xc = lubliner(p, c1, c2, c3) / p.E + from.c_plastic;
    if (xt > r.t.x) r.t = HardeningLaw::at(p.tension, xt);
    if (xc > r.c.x) r.c = HardeningLaw::at(p.compression, xc);
    r.dt_plastic = plastic_damage(p, r.t, from.t_plastic);
    r.dc_plastic = plastic_damage(p, r.c, from.c_plastic);
    r.dc_nominal = r.c.d;
    if (p.cdf > 0.0) {  // cracks weaken the compression, by the part of the stress that is tensile
      double all;
      const double R = tensile_part(p, r.s, all);
      const HardeningLaw::Point aux = HardeningLaw::at(p.compression, r.t.x * p.fcft_ratio);
      const double aux_plastic = plastic_damage(p, aux, aux.x - aux.q / p.E);
      r.dc_plastic = 1.0 - (1.0 - r.dc_plastic) * (1.0 - R * aux_plastic);
      r.dc_nominal = 1.0 - (1.0 - r.dc_nominal) * (1.0 - R * aux.d);
    }
    r.dt = r.t.d + r.dt_plastic - r.t.d * r.dt_plastic;
    r.dc = r.dc_nominal + r.dc_plastic - r.dc_nominal * r.dc_plastic;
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
  // The derivative of the stress. In the principal directions n_j the stress is w_j s_j, w_j = 1 - dt where s_j > 0 and 1 - dc
  // elsewhere, so its change there is B ds (B = diag(w) + s_j dw_j / ds_k), and that of its shears (w_j s_j - w_k s_k) / (s_j - s_k)
  // times the effective stress's.
  struct Tangent {
    double lam, mu;
    double N[3][6];  // the projector on each direction
    double M[3][6];  // the shear between two of them: 0-1, 1-2, 2-0
    double G[3][6];  // the change of each principal stress with the strain
    double shear[3];
    FEMORAX_HD double operator()(int i, int k) const {
      double c = 0.0;
      for (int j = 0; j < 3; ++j) c += N[j][i] * G[j][k] + shear[j] * M[j][i] * M[j][k];
      return c;
    }
  };
  // d((1 - dt) or (1 - dc)) / dx along a law while the step follows it.
  FEMORAX_HD static double weight_slope(const Params& p, const HardeningLaw::Point& at, double plastic) {
    const double s = (at.x - plastic) * p.E;
    return s > 0.0 ? (at.dy - at.y * p.E / s) / s : (at.dy - at.y / at.q * at.dq) / at.q;
  }
  // How Lubliner's criterion over the compressive strength changes with the principal stresses s1 >= s2 >= s3.
  FEMORAX_HD static void lubliner_slope(const Params& p, const double s[3], double g[3]) {
    constexpr double alpha = 0.16 / 1.32;
    const double gamma = 3.0 * (1.0 - p.Kc) / (2.0 * p.Kc - 1.0);
    const double beta = p.fcft_ratio * (1.0 - alpha) - (1.0 + alpha);
    const double m = (s[0] + s[1] + s[2]) / 3.0;
    const double J2 = 0.5 * ((s[0] - m) * (s[0] - m) + (s[1] - m) * (s[1] - m) + (s[2] - m) * (s[2] - m));
    const double f = J2 > 0.0 ? 1.5 / std::sqrt(3.0 * J2) : 0.0;
    for (int j = 0; j < 3; ++j) g[j] = (alpha + f * (s[j] - m)) / (1.0 - alpha);
    g[0] += (s[0] > 0.0 ? beta : gamma) / (1.0 - alpha);
  }
  FEMORAX_HD static void tangent(const Params& p, const Split& r, const Start& from, Tangent& T) {
    T.mu = 0.5 * p.E / (1.0 + p.nu);
    T.lam = 2.0 * p.nu * T.mu / (1.0 - 2.0 * p.nu);
    const double wt = 1.0 - r.dt, wc = 1.0 - r.dc;
    double gt[3] = {}, gc[3] = {};  // dwt / ds, dwc / ds
    const bool cracks = r.t.x > from.t.x, crushes = r.c.x > from.c.x;
    double dxt[3] = {};
    if (cracks) {
      lubliner_slope(p, r.s, dxt);
      const double w = weight_slope(p, r.t, from.t_plastic);
      for (int j = 0; j < 3; ++j) {
        dxt[j] /= p.fcft_ratio * p.E;
        gt[j] = w * dxt[j];
      }
    }
    double R = 0.0, all = 0.0, lost = 1.0;  // cdf > 0: wc = its own weight times lost = 1 - R d_aux
    HardeningLaw::Point aux{};
    if (p.cdf > 0.0) {
      R = tensile_part(p, r.s, all);
      aux = HardeningLaw::at(p.compression, r.t.x * p.fcft_ratio);
      lost = 1.0 - R * aux.d;
    }
    if (crushes) {
      const double c[3] = {r.s[0] < 0.0 ? r.s[0] : 0.0, r.s[1] < 0.0 ? r.s[1] : 0.0, r.s[2] < 0.0 ? r.s[2] : 0.0};
      double dxc[3];
      lubliner_slope(p, c, dxc);
      const double w = weight_slope(p, r.c, from.c_plastic) * lost / p.E;
      for (int j = 0; j < 3; ++j) gc[j] = r.s[j] < 0.0 ? w * dxc[j] : 0.0;
    }
    if (p.cdf > 0.0 && lost > 0.0) {
      const double own = wc / lost, d_aux = -(aux.dy - aux.y / aux.q * aux.dq) / aux.q * p.fcft_ratio;
      for (int j = 0; j < 3; ++j) {
        const double dR = all > 0.0 ? (r.s[j] > 0.0 ? p.cdf * (1.0 - R) : R) / all : 0.0;
        gc[j] -= own * (dR * aux.d + R * d_aux * dxt[j]);
      }
    }
    for (int j = 0; j < 3; ++j) {
      const int k = (j + 1) % 3;
      const double x = r.V[0][j], y = r.V[1][j], z = r.V[2][j], X = r.V[0][k], Y = r.V[1][k], Z = r.V[2][k];
      const double n[6] = {x * x, y * y, z * z, x * y, y * z, z * x};
      const double m[6] = {2.0 * x * X, 2.0 * y * Y, 2.0 * z * Z, x * Y + y * X, y * Z + z * Y, z * X + x * Z};
      for (int i = 0; i < 6; ++i) T.N[j][i] = n[i], T.M[j][i] = m[i];
      const double wj = r.s[j] > 0.0 ? wt : wc, wk = r.s[k] > 0.0 ? wt : wc;
      T.shear[j] = T.mu * (wj == wk ? wj : (wj * r.s[j] - wk * r.s[k]) / (r.s[j] - r.s[k]));
    }
    for (int j = 0; j < 3; ++j) {
      const double* g = r.s[j] > 0.0 ? gt : gc;
      double b[3], sum = 0.0;
      for (int k = 0; k < 3; ++k) {
        b[k] = r.s[j] * g[k] + (j == k ? (r.s[j] > 0.0 ? wt : wc) : 0.0);
        sum += b[k];
      }
      for (int i = 0; i < 6; ++i)
        T.G[j][i] = (i < 3 ? T.lam * sum : 0.0) + 2.0 * T.mu * (b[0] * T.N[0][i] + b[1] * T.N[1][i] + b[2] * T.N[2][i]);
    }
  }
  FEMORAX_HD static void initial_tangent(const Params& p, double C[6][6]) {
    Split r{};  // no damage
    secant(p, r, C);
  }

  FEMORAX_HD static void keep(const Split& r, const double hooke_stress[6], Strided<double> trial) {
    for (int i = 0; i < 6; ++i) trial[i] = (1.0 - r.dt_plastic) * r.ST[i] + (1.0 - r.dc_plastic) * r.SC[i] - hooke_stress[i];
    trial[6] = r.t.x;
    trial[7] = r.c.x;
  }

  // setTrialStrain, getStress and getTangent (order 11 22 33 12 23 31, engineering shears).
  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial, const double eps[6],
                                double sig[6], double C[6][6]) {
    double H[6], S[6];
    hooke(p, eps, H);
    for (int i = 0; i < 6; ++i) S[i] = H[i] + committed[i];
    Split r;
    split(p, S, start(p, committed[6], committed[7]), r);
    for (int i = 0; i < 6; ++i) sig[i] = stress(r, i);
    secant(p, r, C);
    keep(r, H, trial);
  }

  // A layer of a shell: strains, stresses and stiffness in the order 11 22 12 31 23, the stress through the thickness zero.
  // Without shear through the thickness the layer is without stress there where it is without effective stress: one pass. A
  // sheared layer starts from that strain while the concrete is whole, then from the committed one, or from that of an
  // evaluation nearby (again: the trial state's). Steps with the stress's derivative; a step with the secant stiffness, which
  // stays short of the solution, where the stress there falls with the strain. Once it has changed its sign the solution lies between two strains, and a step that
  // leaves them starts from the stiffer end: a crack that closes makes the layer some hundred times stiffer from one side to
  // the other; after a poor one the line between the ends is taken (the Pegasus rule). A layer that softens much in one step can
  // be without stress there at three strains: the first on the way is the one that small steps lead to, so a step is at most
  // kStretch times the last. The stress can come close to zero and turn away again before it crosses further on: while it falls,
  // a step is at least kGrow times the last, or the search would creep there. A crushed layer may have none within kFar times
  // its other strains: the search stops there.
  // The search ends when the next step is below kThrough of the largest effective stress's strain. What that step would do
  // to the stresses is added to them, so they are off by its square; where the stress falls with the strain through the
  // thickness the search goes on to kFalling instead. The derivative there is the secant stiffness too.
  static constexpr double kThrough = 1e-9, kFalling = 1e-11, kStretch = 8.0, kGrow = 2.0, kKink = 4.0, kFar = 100.0;
  static constexpr int kThroughPasses = 40;
  template <SectionStiffness Want = SectionStiffness::Reported>
  FEMORAX_HD static void update_layer(const Params& p, Strided<const double> committed, Strided<double> trial,
                                      const double eps[5], double sig[5], double D[5][5], bool again = false) {
    double e[6] = {eps[0], eps[1], again ? trial[8] : committed[8], eps[2], eps[4], eps[3]};
    double H[6], S[6];
    struct End {
      double x, s, c, line;  // a strain, the stress there, the secant stiffness, and the stress as the line takes it
    } a{}, b{};              // the last one; the one across the solution
    bool between = false, falls = false;
    const Start from = start(p, committed[6], committed[7]);
    const bool sheared = eps[3] != 0.0 || eps[4] != 0.0 || committed[4] != 0.0 || committed[5] != 0.0;
    if (!sheared || (!again && from.t.d == 0.0 && from.c.d == 0.0)) {
      const double mu = 0.5 * p.E / (1.0 + p.nu), lam = 2.0 * p.nu * mu / (1.0 - 2.0 * p.nu);
      e[2] = -(committed[2] + lam * (eps[0] + eps[1])) / (lam + 2.0 * mu);
    }
    Split r;
    Tangent T;
    double through;
    for (int pass = 1;; ++pass) {
      hooke(p, e, H);
      for (int i = 0; i < 6; ++i) S[i] = H[i] + committed[i];
      split(p, S, from, r);
      tangent(p, r, from, T);
      through = stress(r, 2);
      const double x = e[2], slope = T(2, 2), first = std::fabs(r.s[0]), last = std::fabs(r.s[2]);
      const double size = first > last ? first : last;
      falls = !(slope > 0.0);
      if (std::fabs(through) <= (falls ? kFalling * size : kThrough * size * slope / p.E) || pass == kThroughPasses) break;
      End now{x, through, secant_through(p, r), through};
      double to = x - through / (falls ? now.c : slope);
      if (pass > 1) {
        if ((through > 0.0) != (a.s > 0.0)) {
          between = true;
          b = a;
          b.line = b.s;
        } else if (between) {
          b.line *= a.s / (a.s + through);
        }
        if (between) {
          if (!(to > (x < b.x ? x : b.x) && to < (x < b.x ? b.x : x))) {
            End& stiff = now.c > b.c ? now : b;
            const double soft = now.c > b.c ? b.c : now.c;
            if (stiff.c > kKink * soft) {
              to = stiff.x - stiff.s / stiff.c;
              stiff.c = 0.0;  // once from each end
            } else {
              to = x - through * (x - b.x) / (through - b.line);
            }
          }
        } else {
          const double last_step = std::fabs(x - a.x), most = kStretch * last_step, least = falls ? kGrow * last_step : 0.0;
          const double size_of = std::fabs(to - x), step = size_of > most ? most : size_of < least ? least : size_of;
          to = x + (to > x ? step : -step);
          double others = 0.0;
          for (int i = 0; i < 5; ++i) others += std::fabs(eps[i]);
          if (!(std::fabs(to) <= kFar * others + std::fabs(committed[8]))) break;
        }
      }
      a = now;
      e[2] = to;
    }
    keep(r, H, trial);
    trial[8] = e[2];
    trial[9] = r.dc_nominal;
    const double c = falls ? 0.0 : 1.0 / T(2, 2);
    for (int i = 0; i < 5; ++i) sig[i] = stress(r, place(i)) - T(place(i), 2) * c * through;
    if (Want == SectionStiffness::Reported || (Want == SectionStiffness::Derivative && falls)) {
      double C[6][6];
      secant(p, r, C);
      in_plane(C, D);
    } else if (Want == SectionStiffness::Derivative) {
      for (int i = 0; i < 5; ++i)
        for (int j = 0; j < 5; ++j) D[i][j] = T(place(i), place(j)) - T(place(i), 2) * c * T(2, place(j));
    }
  }
  // Where a layer's strain i (11 22 12 31 23) is among the six.
  FEMORAX_HD static constexpr int place(int i) { return i < 2 ? i : i == 2 ? 3 : i == 3 ? 5 : 4; }
  // The secant stiffness through the thickness, entry (2, 2) of secant().
  FEMORAX_HD static double secant_through(const Params& p, const Split& r) {
    const double mu = 0.5 * p.E / (1.0 + p.nu), lam = 2.0 * p.nu * mu / (1.0 - 2.0 * p.nu);
    const double own = 1.0 - 0.5 * (r.dt + r.dc), turn = 0.5 * (r.dt - r.dc);
    double w = 0.0;
    for (int j = 0; j < 3; ++j)
      if (r.s[j] != 0.0) w += (r.s[j] > 0.0 ? -turn : turn) * r.V[2][j] * r.V[2][j] * (lam + 2.0 * mu * r.V[2][j] * r.V[2][j]);
    return (lam + 2.0 * mu) * own + w;
  }
  FEMORAX_HD static void in_plane(const double C[6][6], double D[5][5]) {
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 5; ++j) D[i][j] = C[place(i)][place(j)] - C[place(i)][2] * C[2][place(j)] / C[2][2];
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
    for (int i = 0; i < 5; ++i) sig[i] = stress(r, place(i));
    in_plane(C, D);
  }
};

}  // namespace femorax
