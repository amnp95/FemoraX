#pragma once

// InelasticShellElement: FourNodeShell and ThreeNodeShell with a section that has a history (a layered one whose bars yield or
// whose concrete cracks) or whose stretch and bending couple. The Shapes, the masses and the DOF groups are ShellElement's
// (shell_element.hpp), after OpenSees' ASDShellQ4 and ASDShellT3 (commit 7c26b36b711664930be16e585a7daa82d6a5a918).
//
// What is kept per shape is not the stiffness but the strain matrices, in the section's axes (NPRECOMPUTED values).
//
// The quad's four internal membrane modes q must leave the section's forces in balance, r(d, q) = sum Bq^T s dA = 0. OpenSees
// moves them once per call from where the last call left them, so its result depends on the solver's path. Here every
// evaluation starts from the committed state: q = q0 + M d (d the element's DOFs; M the condensation -Kqq^-1 Kqd at the
// committed state; q0 carries what was still out of balance there), then q is corrected while r is above kBalance of its
// terms, at most kPasses evaluations, with the stiffness of the first pass and what each step then did to r (Broyden's method:
// concrete returns its secant stiffness, with which alone the passes gain little each). An elastic step balances at once. The force is
// (B + Bq M)^T s, so what is left of r enters it to first order. OpenSees converges to the same q when it is called repeatedly.
//
// State: the section's at every point; for elements with internal modes also q0, M and a flag (0: fresh, M is then the
// untouched section's), spread over the points' extra slots.
//
// FemoraX's own (docs/deviations.md, "Shells"): the above; the drilling stiffness and T3's shear factor come from the
// untouched section (OpenSees' intent; its layered section returns the current stiffness as the initial one).

#include <cmath>
#include <type_traits>

#include "physics/common/small_dense.hpp"
#include "physics/common/strided.hpp"
#include "physics/common/sym_eigen.hpp"
#include "physics/contracts.hpp"
#include "physics/elements/shell_element.hpp"
#include "physics/explicit_stability.hpp"
#include "physics/macros.hpp"
#include "physics/operators/element_operator.hpp"

namespace femorax {

template <class Shape_, class Sec>
struct InelasticShellElement : ShellBase<Shape_, Sec> {
  using Base = ShellBase<Shape_, Sec>;
  using Shape = Shape_;
  using Params = typename Base::Params;
  using Base::NDM, Base::NNODE, Base::NGP, Base::NDOF, Base::NGROUP, Base::PRE_WARP, Base::PRE_AREA;
  using Base::drilling_stiffness, Base::to_groups, Base::from_groups, Base::lumped_mass_dof, Base::add_mass, Base::section_axis;

  static constexpr int NMODE = Shape::NMODE;
  static constexpr int NQ = NMODE > 0 ? NMODE : 1;  // array sizes
  static constexpr int NLOCAL = 2 * NGROUP;         // the element's DOFs in its own axes: the membrane group, then the bending one
  static constexpr double kBalance = 1e-9;
  static constexpr int kPasses = 24;

  // The launch layer's lanes share the section's layers (contracts.hpp, section_update).
  static constexpr bool LANE_PARALLEL = section_work_size<Sec>() > 0;
  static constexpr int NWORK = section_work_size<Sec>(), LANE_ITEMS = section_lane_items<Sec>();

  // Per shape: R, warp, the nodes' areas, the drilling stiffness, then for each point dA, Bm, Bb (3 rows each), Bs (2 rows),
  // Bq (3 rows) and the drilling row.
  static constexpr int PRE_DRILL = PRE_AREA + NNODE, PRE_POINT = PRE_DRILL + 1;
  static constexpr int AT_BM = 1, AT_BB = AT_BM + 3 * NGROUP, AT_BS = AT_BB + 3 * NGROUP, AT_BQ = AT_BS + 2 * NGROUP,
                       AT_BD = AT_BQ + 3 * NMODE, NPOINT = AT_BD + (Shape::DRILLING ? NGROUP : 0);
  static constexpr int NPRECOMPUTED = PRE_POINT + NGP * NPOINT;

  // The element's own state: the flag, q0, M (NMODE rows of NLOCAL).
  static constexpr int NOWN = NMODE > 0 ? 1 + NMODE + NMODE * NLOCAL : 0;
  static constexpr int EXTRA = (NOWN + NGP - 1) / NGP;
  static constexpr int POINT_STATE = Sec::NSTATE + EXTRA;
  static constexpr int NSTATE = NGP * POINT_STATE;
  template <class T>
  FEMORAX_HD static T& own(const PointArray<T>& state, int k) {
    return state.point(k / EXTRA)[Sec::NSTATE + k % EXTRA];
  }

  FEMORAX_HD static void precompute(const Params& p, const double (*xe)[NDM], Strided<double> pre) {
    ShellFrame<NNODE> f;
    Shape::frame(xe, f);
    ShellPoint<NNODE, NMODE> pt[NGP];
    Shape::points(f, pt);
    double ks[8][8], area[NNODE], c, s;
    Sec::initial_tangent(p.mat, ks);
    section_axis(p, xe, f, c, s);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) pre[3 * i + j] = f.R[i][j];
    pre[PRE_WARP] = f.warp;
    Shape::node_areas(f, area);
    for (int a = 0; a < NNODE; ++a) pre[PRE_AREA + a] = area[a];
    pre[PRE_DRILL] = drilling_stiffness(ks);
    const double shear = std::sqrt(Shape::shear_factor(f, ks));
    for (int g = 0; g < NGP; ++g) {
      const int at = PRE_POINT + g * NPOINT;
      pre[at] = pt[g].dA;
      // Strains and curvatures along the section's axes, turned by the angle (c, s) from the element's.
      const auto turn = [&](double xx, double yy, double xy, int to, int stride) {
        pre[to] = c * c * xx + s * s * yy + s * c * xy;
        pre[to + stride] = s * s * xx + c * c * yy - s * c * xy;
        pre[to + 2 * stride] = 2.0 * s * c * (yy - xx) + (c * c - s * s) * xy;
      };
      for (int k = 0; k < NGROUP; ++k) {
        turn(pt[g].Bm[0][k], pt[g].Bm[1][k], pt[g].Bm[2][k], at + AT_BM + k, NGROUP);
        turn(pt[g].Bb[0][k], pt[g].Bb[1][k], pt[g].Bb[2][k], at + AT_BB + k, NGROUP);
        pre[at + AT_BS + k] = shear * (c * pt[g].Bs[0][k] + s * pt[g].Bs[1][k]);
        pre[at + AT_BS + NGROUP + k] = shear * (c * pt[g].Bs[1][k] - s * pt[g].Bs[0][k]);
        if constexpr (Shape::DRILLING) pre[at + AT_BD + k] = pt[g].Bd[k];
      }
      for (int k = 0; k < NMODE; ++k) turn(pt[g].Bq[0][k], pt[g].Bq[1][k], pt[g].Bq[2][k], at + AT_BQ + k, NMODE);
    }
  }

  // The section's deformations at point g: B d + Bq q.
  FEMORAX_HD static void strain(Strided<const double> pre, int g, const double d[NLOCAL], const double q[NQ], double e[8]) {
    const int at = PRE_POINT + g * NPOINT;
    for (int i = 0; i < 3; ++i) {
      e[i] = e[3 + i] = 0.0;
      for (int k = 0; k < NGROUP; ++k) {
        e[i] += pre[at + AT_BM + i * NGROUP + k] * d[k];
        e[3 + i] += pre[at + AT_BB + i * NGROUP + k] * d[NGROUP + k];
      }
      for (int k = 0; k < NMODE; ++k) e[i] += pre[at + AT_BQ + i * NMODE + k] * q[k];
    }
    for (int i = 0; i < 2; ++i) {
      e[6 + i] = 0.0;
      for (int k = 0; k < NGROUP; ++k) e[6 + i] += pre[at + AT_BS + i * NGROUP + k] * d[NGROUP + k];
    }
  }
  // f += dA B^T s, and r += dA Bq^T s with its terms' sizes in size (may be null).
  FEMORAX_HD static void add_force(Strided<const double> pre, int g, const double s[8], double f[NLOCAL], double r[NQ],
                                   double* size) {
    const int at = PRE_POINT + g * NPOINT;
    const double dA = pre[at];
    for (int i = 0; i < 3; ++i) {
      const double n = s[i] * dA, m = s[3 + i] * dA;
      for (int k = 0; k < NGROUP; ++k) {
        f[k] += pre[at + AT_BM + i * NGROUP + k] * n;
        f[NGROUP + k] += pre[at + AT_BB + i * NGROUP + k] * m;
      }
      for (int k = 0; k < NMODE; ++k) {
        const double t = pre[at + AT_BQ + i * NMODE + k] * n;
        r[k] += t;
        if (size != nullptr) size[k] += std::fabs(t);
      }
    }
    for (int i = 0; i < 2; ++i) {
      const double v = s[6 + i] * dA;
      for (int k = 0; k < NGROUP; ++k) f[NGROUP + k] += pre[at + AT_BS + i * NGROUP + k] * v;
    }
  }
  // The modes' stiffnesses at point g: kqq += dA Bq^T D Bq, kqd += dA Bq^T D B.
  FEMORAX_HD static void add_modes(Strided<const double> pre, int g, const double (*D)[8], double (&kqq)[NQ][NQ],
                                   double (&kqd)[NQ][NLOCAL]) {
    const int at = PRE_POINT + g * NPOINT;
    const double dA = pre[at];
    for (int a = 0; a < NMODE; ++a) {
      double bd[8];
      for (int j = 0; j < 8; ++j) {
        bd[j] = 0.0;
        for (int i = 0; i < 3; ++i) bd[j] += pre[at + AT_BQ + i * NMODE + a] * D[i][j];
        bd[j] *= dA;
      }
      for (int b = 0; b < NMODE; ++b)
        for (int j = 0; j < 3; ++j) kqq[a][b] += bd[j] * pre[at + AT_BQ + j * NMODE + b];
      for (int k = 0; k < NGROUP; ++k) {
        for (int j = 0; j < 3; ++j) {
          kqd[a][k] += bd[j] * pre[at + AT_BM + j * NGROUP + k];
          kqd[a][NGROUP + k] += bd[3 + j] * pre[at + AT_BB + j * NGROUP + k];
        }
        for (int j = 0; j < 2; ++j) kqd[a][NGROUP + k] += bd[6 + j] * pre[at + AT_BS + j * NGROUP + k];
      }
    }
  }
  // M = -kqq^-1 kqd and, with r, the step -kqq^-1 r. Modes without stiffness stay where they are.
  FEMORAX_HD static void condense(const double (&kqq)[NQ][NQ], const double (&kqd)[NQ][NLOCAL], double (&M)[NQ][NLOCAL]) {
    double inverse[NQ][NQ];
    const bool ok = invert_small(kqq, inverse);
    for (int a = 0; a < NMODE; ++a)
      for (int k = 0; k < NLOCAL; ++k) {
        M[a][k] = 0.0;
        if (ok)
          for (int b = 0; b < NMODE; ++b) M[a][k] -= inverse[a][b] * kqd[b][k];
      }
  }
  FEMORAX_HD static void mode_step(const double (&kqq)[NQ][NQ], const double r[NQ], double dq[NQ]) {
    double inverse[NQ][NQ];
    const bool ok = invert_small(kqq, inverse);
    for (int a = 0; a < NMODE; ++a) {
      dq[a] = 0.0;
      if (ok)
        for (int b = 0; b < NMODE; ++b) dq[a] -= inverse[a][b] * r[b];
    }
  }

  // The condensation of the same section stiffness D at every point (the untouched section).
  FEMORAX_HD static void uniform_modes(Strided<const double> pre, const double (*D)[8], double (&M)[NQ][NLOCAL]) {
    if constexpr (NMODE > 0) {
      double kqq[NQ][NQ] = {}, kqd[NQ][NLOCAL] = {};
      for (int g = 0; g < NGP; ++g) add_modes(pre, g, D, kqq, kqd);
      condense(kqq, kqd, M);
    } else {
      (void)pre, (void)D, (void)M;
    }
  }
  // The modes of a committed state: q0 and M.
  FEMORAX_HD static void committed_modes(const Params& p, Strided<const double> pre, const PointArray<const double>& committed,
                                         double q0[NQ], double (&M)[NQ][NLOCAL]) {
    if constexpr (NMODE > 0) {
      if (own(committed, 0) == 0.0) {
        double D[8][8];
        Sec::initial_tangent(p.mat, D);
        for (int a = 0; a < NMODE; ++a) q0[a] = 0.0;
        uniform_modes(pre, D, M);
      } else {
        for (int a = 0; a < NMODE; ++a) {
          q0[a] = own(committed, 1 + a);
          for (int k = 0; k < NLOCAL; ++k) M[a][k] = own(committed, 1 + NMODE + a * NLOCAL + k);
        }
      }
    } else {
      (void)p, (void)pre, (void)committed, (void)q0, (void)M;
    }
  }
  FEMORAX_HD static void modes_at(const double q0[NQ], const double (&M)[NQ][NLOCAL], const double d[NLOCAL], double q[NQ]) {
    for (int a = 0; a < NMODE; ++a) {
      q[a] = q0[a];
      for (int k = 0; k < NLOCAL; ++k) q[a] += M[a][k] * d[k];
    }
  }

  // One state determination: from the committed state to d (the element's DOFs in its axes), its trial state and force f in
  // those axes without the drilling part. keep_D (NGP matrices) and keep_M, unless null, get the stiffnesses there. work:
  // the section's lane work memory (may be null).
  template <class Inner>
  FEMORAX_HD static void evaluate(const Inner& ctx, double* work, const Params& p, Strided<const double> pre,
                                  const double d[NLOCAL], const PointArray<const double>& committed,
                                  const PointArray<double>& trial, double f[NLOCAL], double (*keep_D)[8][8],
                                  double (*keep_M)[NLOCAL]) {
    double q[NQ] = {}, q0[NQ] = {}, M[NQ][NLOCAL];
    committed_modes(p, pre, committed, q0, M);
    if constexpr (NMODE > 0) modes_at(q0, M, d, q);
    double r[NQ], kqq[NQ][NQ], kqd[NQ][NLOCAL];
    double slope[NQ][NQ], dq[NQ] = {};  // dr/dq: the stiffness of the first pass, then corrected by what each step did to r
    for (int pass = 1;; ++pass) {
      double size[NQ];
      for (int k = 0; k < NLOCAL; ++k) f[k] = 0.0;
      for (int a = 0; a < NQ; ++a) {
        r[a] = size[a] = 0.0;
        for (int b = 0; b < NQ; ++b) kqq[a][b] = 0.0;
        for (int k = 0; k < NLOCAL; ++k) kqd[a][k] = 0.0;
      }
      for (int g = 0; g < NGP; ++g) {
        double e[8], s[8], D[8][8];
        strain(pre, g, d, q, e);
        section_update<Sec>(ctx, work, p.mat, committed.point(g), trial.point(g), e, s, D);
        add_force(pre, g, s, f, r, size);
        if constexpr (NMODE > 0) add_modes(pre, g, D, kqq, kqd);
        if (keep_D != nullptr)
          for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j) keep_D[g][i][j] = D[i][j];
      }
      if constexpr (NMODE > 0) {
        bool balanced = true;
        for (int a = 0; a < NMODE; ++a) balanced = balanced && std::fabs(r[a]) <= kBalance * size[a];
        double step2 = 0.0;
        for (int a = 0; a < NMODE; ++a) step2 += dq[a] * dq[a];
        for (int a = 0; a < NMODE; ++a)
          for (int b = 0; b < NMODE; ++b) {
            if (pass == 1) slope[a][b] = kqq[a][b];
            else if (step2 > 0.0) slope[a][b] += r[a] * dq[b] / step2;
          }
        mode_step(slope, r, dq);
        for (int a = 0; a < NMODE; ++a) q[a] += dq[a];
        if (!balanced && pass < kPasses) continue;
      }
      break;
    }
    if constexpr (NMODE > 0) {
      condense(kqq, kqd, M);
      for (int a = 0; a < NMODE; ++a)
        for (int k = 0; k < NLOCAL; ++k) f[k] += M[a][k] * r[a];
      own(trial, 0) = 1.0;
      for (int a = 0; a < NMODE; ++a) {
        double at0 = q[a];
        for (int k = 0; k < NLOCAL; ++k) {
          at0 -= M[a][k] * d[k];
          own(trial, 1 + NMODE + a * NLOCAL + k) = M[a][k];
          if (keep_M != nullptr) keep_M[a][k] = M[a][k];
        }
        own(trial, 1 + a) = at0;
      }
    } else {
      (void)keep_M;
    }
  }

  // f += factor (B + Bq M)^T D (B + Bq M) x for the section stiffnesses D(g).
  template <class Stiffness>
  FEMORAX_HD static void add_stiffness(Strided<const double> pre, const Stiffness& D, const double (&M)[NQ][NLOCAL], double factor,
                                       const double x[NLOCAL], double f[NLOCAL]) {
    const double zero[NQ] = {};
    double q[NQ] = {}, r[NQ] = {};
    if constexpr (NMODE > 0) modes_at(zero, M, x, q);
    for (int g = 0; g < NGP; ++g) {
      double e[8], s[8];
      strain(pre, g, x, q, e);
      for (int i = 0; i < 8; ++i) {
        s[i] = 0.0;
        for (int j = 0; j < 8; ++j) s[i] += D(g, i, j) * e[j];
        s[i] *= factor;
      }
      add_force(pre, g, s, f, r, nullptr);
    }
    for (int a = 0; a < NMODE; ++a)
      for (int k = 0; k < NLOCAL; ++k) f[k] += M[a][k] * r[a];
  }
  // f += factor times the drilling stiffness times x (elastic whatever the section does).
  FEMORAX_HD static void add_drilling(Strided<const double> pre, double factor, const double x[NLOCAL], double f[NLOCAL]) {
    if constexpr (Shape::DRILLING)
      for (int g = 0; g < NGP; ++g) {
        const int at = PRE_POINT + g * NPOINT;
        double t = 0.0;
        for (int k = 0; k < NGROUP; ++k) t += pre[at + AT_BD + k] * x[k];
        t *= factor * pre[PRE_DRILL] * pre[at];
        for (int k = 0; k < NGROUP; ++k) f[k] += pre[at + AT_BD + k] * t;
      }
    else (void)pre, (void)factor, (void)x, (void)f;
  }
  // f += factor K0 x, the untouched section's stiffness.
  FEMORAX_HD static void add_initial(const Params& p, Strided<const double> pre, double factor, const double x[NLOCAL],
                                     double f[NLOCAL]) {
    double D[8][8], M[NQ][NLOCAL];
    Sec::initial_tangent(p.mat, D);
    uniform_modes(pre, D, M);
    add_stiffness(pre, [&](int, int i, int j) { return D[i][j]; }, M, factor, x, f);
    add_drilling(pre, factor, x, f);
  }

  FEMORAX_HD static void axes(Strided<const double> pre, double R[9], double& warp) {
    for (int i = 0; i < 9; ++i) R[i] = pre[i];
    warp = pre[PRE_WARP];
  }

  // What implicit stages keep per element (TangentSource::Stored): the section stiffnesses at the points and M, of the trial
  // state and of the committed one (betaKc).
  static constexpr int NKEPT = NGP * 64 + NMODE * NLOCAL, NTANGENT = 2 * NKEPT;
  FEMORAX_HD static void keep(const double (*D)[8][8], const double (&M)[NQ][NLOCAL], Strided<double> T, int at) {
    for (int g = 0; g < NGP; ++g)
      for (int i = 0; i < 64; ++i) T[at + 64 * g + i] = D[g][i / 8][i % 8];
    for (int k = 0; k < NMODE * NLOCAL; ++k) T[at + 64 * NGP + k] = M[k / NLOCAL][k % NLOCAL];
  }
  FEMORAX_HD static void add_kept(Strided<const double> pre, Strided<const double> T, int at, double factor,
                                  const double x[NLOCAL], double f[NLOCAL]) {
    double M[NQ][NLOCAL];
    for (int k = 0; k < NMODE * NLOCAL; ++k) M[k / NLOCAL][k % NLOCAL] = T[at + 64 * NGP + k];
    add_stiffness(pre, [&](int g, int i, int j) { return T[at + 64 * g + 8 * i + j]; }, M, factor, x, f);
  }
  FEMORAX_HD static void store_tangent_pre(const Params& p, Strided<const double> pre, const double* ue,
                                           const PointArray<const double>& committed, const PointArray<double>& trial,
                                           Strided<double> T) {
    double R[9], warp, d[NLOCAL], f[NLOCAL], D[NGP][8][8], M[NQ][NLOCAL], q0[NQ];
    axes(pre, R, warp);
    to_groups(R, warp, ue, d, d + NGROUP);
    evaluate(SerialInner{}, nullptr, p, pre, d, committed, trial, f, D, M);
    keep(D, M, T, 0);
    committed_modes(p, pre, committed, q0, M);
    for (int g = 0; g < NGP; ++g) Sec::committed_tangent(p.mat, committed.point(g), D[g]);
    keep(D, M, T, NKEPT);
  }
  static constexpr bool OPERATOR_IS_STORED = true;  // the launch layer has no other operator for it
  // y = (cK Kt + cC C + cM M) x, C = alphaM M + betaK Kt + betaK0 K0 + betaKc Kc; with diagonal, y is its diagonal.
  FEMORAX_HD static void operator_apply_stored_pre(const Params& p, const Rayleigh& damp, const OperatorCoefficients& k,
                                                   Strided<const double> pre, Strided<const double> T, const double* x,
                                                   bool diagonal, double* y) {
    const double kt = (k.initial ? 0.0 : k.stiffness) + k.damping * damp.betaK;
    const double k0 = (k.initial ? k.stiffness : 0.0) + k.damping * damp.betaKinit, kc = k.damping * damp.betaKcomm;
    const double mm = k.mass + k.damping * damp.alphaM;
    double R[9], warp;
    axes(pre, R, warp);
    const auto product = [&](const double* v, double* out) {
      double d[NLOCAL], f[NLOCAL] = {};
      to_groups(R, warp, v, d, d + NGROUP);
      if (kt != 0.0) add_kept(pre, T, 0, kt, d, f);
      if (kc != 0.0) add_kept(pre, T, NKEPT, kc, d, f);
      if (k0 != 0.0) add_initial(p, pre, k0, d, f);
      add_drilling(pre, kt + kc, d, f);
      from_groups(R, warp, f, f + NGROUP, out);
    };
    if (diagonal) {
      double unit[NDOF], column[NDOF];
      for (int i = 0; i < NDOF; ++i) unit[i] = 0.0;
      for (int i = 0; i < NDOF; ++i) {
        unit[i] = 1.0;
        product(unit, column);
        y[i] = column[i];
        unit[i] = 0.0;
      }
      for (int i = 0; i < NDOF; ++i) unit[i] = 1.0;
      if (mm != 0.0) add_mass(p, pre, mm, unit, y);
    } else {
      product(x, y);
      if (mm != 0.0) add_mass(p, pre, mm, x, y);
    }
  }

  // getResistingForce() plus getRayleighDampingForces(), and with WantK getTangentStiff(). The lanes share the section's layers.
  template <bool WantK, class Inner>
  FEMORAX_HD static void compute_lanes(const Inner& ctx, double* work, const Params& p, const Rayleigh& damp,
                                       Strided<const double> pre, const double* ue, const double* ve,
                                       const PointArray<const double>& committed, const PointArray<double>& trial, double* fe,
                                       double (*Ke)[NDOF]) {
    double R[9], warp, d[NLOCAL], f[NLOCAL];
    axes(pre, R, warp);
    to_groups(R, warp, ue, d, d + NGROUP);
    if (WantK || damp.betaK != 0.0) {
      double D[NGP][8][8], M[NQ][NLOCAL];
      evaluate(ctx, work, p, pre, d, committed, trial, f, D, M);
      const auto stiffness = [&](int g, int i, int j) { return D[g][i][j]; };
      if (damp.betaK != 0.0) {
        double v[NLOCAL];
        to_groups(R, warp, ve, v, v + NGROUP);
        add_stiffness(pre, stiffness, M, damp.betaK, v, f);
      }
      if constexpr (WantK)
        for (int j = 0; j < NDOF; ++j) {
          double unit[NDOF] = {}, x[NLOCAL], y[NLOCAL] = {}, column[NDOF];
          unit[j] = 1.0;
          to_groups(R, warp, unit, x, x + NGROUP);
          add_stiffness(pre, stiffness, M, 1.0, x, y);
          add_drilling(pre, 1.0, x, y);
          from_groups(R, warp, y, y + NGROUP, column);
          for (int i = 0; i < NDOF; ++i) Ke[i][j] = column[i];
        }
    } else {
      evaluate(ctx, work, p, pre, d, committed, trial, f, nullptr, nullptr);
    }
    if (damp.betaKinit != 0.0 || damp.betaKcomm != 0.0) {
      double v[NLOCAL];
      to_groups(R, warp, ve, v, v + NGROUP);
      if (damp.betaKinit != 0.0) add_initial(p, pre, damp.betaKinit, v, f);
      if (damp.betaKcomm != 0.0) {
        double D[NGP][8][8], M[NQ][NLOCAL], q0[NQ];
        committed_modes(p, pre, committed, q0, M);
        for (int g = 0; g < NGP; ++g) Sec::committed_tangent(p.mat, committed.point(g), D[g]);
        add_stiffness(pre, [&](int g, int i, int j) { return D[g][i][j]; }, M, damp.betaKcomm, v, f);
      }
      add_drilling(pre, damp.betaKcomm, v, f);
    }
    add_drilling(pre, 1.0, d, f);
    if (damp.betaK != 0.0) {
      double v[NLOCAL];
      to_groups(R, warp, ve, v, v + NGROUP);
      add_drilling(pre, damp.betaK, v, f);
    }
    from_groups(R, warp, f, f + NGROUP, fe);
    if (damp.alphaM != 0.0) add_mass(p, pre, damp.alphaM, ve, fe);
    (void)Ke;
  }
  template <bool WantK>
  FEMORAX_HD static void compute_pre(const Params& p, const Rayleigh& damp, Strided<const double> pre, const double (*)[NDM],
                                     const double* ue, const double* ve, PointArray<const double> committed,
                                     PointArray<double> trial, double* fe, double (*Ke)[NDOF]) {
    compute_lanes<WantK>(SerialInner{}, nullptr, p, damp, pre, ue, ve, committed, trial, fe, Ke);
  }
  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const Rayleigh& damp, const double (*xe)[NDM], const double* ue,
                                 const double* ve, PointArray<const double> committed, PointArray<double> trial, double* fe,
                                 double (*Ke)[NDOF]) {
    double pre[NPRECOMPUTED];
    precompute(p, xe, Strided<double>{pre, 1});
    compute_pre<WantK>(p, damp, Strided<const double>{pre, 1}, xe, ue, ve, committed, trial, fe, Ke);
  }

  // The largest omega^2 of K0 phi = omega^2 M phi, the untouched section's stiffness (the stiffest a layer gets) and the
  // element's lumped mass plus extra_mass (its share of the nodal masses; may be null). A DOF without mass is held fixed.
  FEMORAX_HD static double max_omega_sq(const Params& p, const double (*xe)[NDM], PointArray<const double>,
                                        const double* extra_mass = nullptr) {
    double pre[NPRECOMPUTED], m[NDOF], A[NDOF][NDOF], R[9], warp, D[8][8], M[NQ][NLOCAL];
    precompute(p, xe, Strided<double>{pre, 1});
    const Strided<const double> kept{pre, 1};
    axes(kept, R, warp);
    Sec::initial_tangent(p.mat, D);
    uniform_modes(kept, D, M);
    lumped_mass_dof(p, xe, m);
    if (extra_mass != nullptr)
      for (int i = 0; i < NDOF; ++i) m[i] += extra_mass[i];
    for (int j = 0; j < NDOF; ++j) {
      double unit[NDOF] = {}, x[NLOCAL], y[NLOCAL] = {}, column[NDOF];
      unit[j] = 1.0;
      to_groups(R, warp, unit, x, x + NGROUP);
      add_stiffness(kept, [&](int, int a, int b) { return D[a][b]; }, M, 1.0, x, y);
      add_drilling(kept, 1.0, x, y);
      from_groups(R, warp, y, y + NGROUP, column);
      for (int i = 0; i < NDOF; ++i) A[i][j] = m[i] > 0.0 && m[j] > 0.0 ? column[i] / std::sqrt(m[i] * m[j]) : 0.0;
    }
    return max_eigenvalue_symmetric(A);
  }
  FEMORAX_HD static double critical_dt(const Params& p, const Rayleigh& damp, ExplicitScheme scheme, const double (*xe)[NDM],
                                       PointArray<const double> committed, const double* extra_mass = nullptr) {
    return stable_dt(scheme, damp, max_omega_sq(p, xe, committed, extra_mass));
  }

  // The section's resultants at every point of the committed state, whose displacements are ue: in the section's axes and with
  // OpenSees' signs (moments: minus the contract's), for recorders.
  FEMORAX_HD static void section_forces(const Params& p, const double (*xe)[NDM], const double* ue,
                                        const PointArray<const double>& committed, double (*out)[8]) {
    double pre[NPRECOMPUTED], R[9], warp, d[NLOCAL], q[NQ] = {}, q0[NQ], M[NQ][NLOCAL];
    precompute(p, xe, Strided<double>{pre, 1});
    const Strided<const double> kept{pre, 1};
    axes(kept, R, warp);
    to_groups(R, warp, ue, d, d + NGROUP);
    committed_modes(p, kept, committed, q0, M);
    if constexpr (NMODE > 0) modes_at(q0, M, d, q);
    for (int g = 0; g < NGP; ++g) {
      double e[8], s[8];
      strain(kept, g, d, q, e);
      Sec::recorded_resultant(p.mat, committed.point(g), e, s);
      for (int i = 0; i < 8; ++i) out[g][i] = i >= 3 && i < 6 ? -s[i] : s[i];
    }
  }
};

// The element of a Shape for a section: the elastic form, which keeps its stiffness, where the section allows it.
template <class Shape, class Sec>
using ShellOf = std::conditional_t<Sec::CONSTANT_TANGENT && Sec::UNCOUPLED, ShellElement<Shape, Sec>, InelasticShellElement<Shape, Sec>>;

}  // namespace femorax
