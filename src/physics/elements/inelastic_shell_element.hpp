#pragma once

// InelasticShellElement: FourNodeShell and ThreeNodeShell with a section that has a history (a layered one whose bars yield or
// whose concrete cracks) or whose stretch and bending couple. The Shapes, the masses and the DOF groups are ShellElement's
// (shell_element.hpp), after OpenSees' ASDShellQ4 and ASDShellT3 (commit 7c26b36b711664930be16e585a7daa82d6a5a918).
//
// What is kept per shape is not the stiffness but the strain matrices, in the section's axes (NPRECOMPUTED values).
//
// The quad's four internal membrane modes q must leave the section's forces in balance, r(d, q) = sum Bq^T s dA = 0. OpenSees
// moves them once per call from where the last call left them, so its result depends on the solver's path. Here every
// evaluation starts from the committed state, at q = q0 + M d (d the element's DOFs, M how the modes of the untouched section
// follow them), and takes Newton steps with the derivative of the section's resultants until the next one would do less than
// kBalance^2 of the shell's work (r to about kBalance), at most kPasses evaluations. The next step is still added to the force,
// so what is left of r enters it to second order. OpenSees converges to the same q when it is called repeatedly.
//
// Where a crack opens on one side of the element the modes can be in balance at several q. Those where their stiffness is
// negative are not stable, and a search that takes them now and then makes the force jump: it only goes downhill
// (downhill_inverse), and no step strains the shell by more than kStretch of what it is strained already, or a mode whose
// stiffness is almost gone would run away.
//
// The stiffness (implicit stages, stiffness damping) is made of what the sections report, OpenSees' secant stiffness for
// concrete, whose derivative is not positive once it softens.
//
// State: the section's at every point; for elements with internal modes also q0, one value at each point.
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
  using Base::DAMPED, Base::NARM, Base::store_arms, Base::add_damping;

  static constexpr int NMODE = Shape::NMODE;
  static constexpr int NQ = NMODE > 0 ? NMODE : 1;  // array sizes
  static constexpr int NLOCAL = 2 * NGROUP;         // the element's DOFs in its own axes: the membrane group, then the bending one
  static constexpr double kBalance = 1e-9;
  static constexpr int kPasses = 24, kFree = 5, kCuts = 4;
  static constexpr double kCut = 0.9, kStretch = 0.3;

  // The launch layer's lanes share the section's layers (contracts.hpp, section_update).
  static constexpr bool LANE_PARALLEL = section_work_size<Sec>() > 0;
  static constexpr int NWORK = section_work_size<Sec>(), LANE_ITEMS = section_lane_items<Sec>();

  // Per shape: R, warp, the nodes' areas, the drilling stiffness, half the thickness (of a uniform plate with the section's
  // stiffnesses), then for each point dA, Bm, Bb (3 rows each), Bs (2 rows),
  // Bq (3 rows) and the drilling row.
  static constexpr int PRE_DRILL = PRE_AREA + NNODE, PRE_HALF = PRE_DRILL + 1, PRE_POINT = PRE_HALF + 1;
  static constexpr int AT_BM = 1, AT_BB = AT_BM + 3 * NGROUP, AT_BS = AT_BB + 3 * NGROUP, AT_BQ = AT_BS + 2 * NGROUP,
                       AT_BD = AT_BQ + 3 * NMODE, NPOINT = AT_BD + (Shape::DRILLING ? NGROUP : 0);
  // M, NMODE rows; the damping's arms.
  static constexpr int PRE_MODES = PRE_POINT + NGP * NPOINT, PRE_ARMS = PRE_MODES + NMODE * NLOCAL, NPRECOMPUTED = PRE_ARMS + NARM;

  // The element's own state: q0, spread over the points, then the filters of Uniform damping.
  static constexpr int EXTRA = (NMODE + NGP - 1) / NGP;
  static constexpr int AT_DAMPING = Sec::NSTATE + EXTRA, POINT_STATE = AT_DAMPING + Base::DAMPING_STATE;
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
    pre[PRE_HALF] = std::sqrt(3.0 * ks[3][3] / ks[0][0]);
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
    if constexpr (NMODE > 0) {
      double M[NQ][NLOCAL];
      uniform_modes(pre, ks, M);
      for (int a = 0; a < NMODE; ++a)
        for (int k = 0; k < NLOCAL; ++k) pre[PRE_MODES + a * NLOCAL + k] = M[a][k];
    }
    store_arms(xe, pre, PRE_ARMS);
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
  // f += dA B^T s, and r += dA Bq^T s.
  FEMORAX_HD static void add_force(Strided<const double> pre, int g, const double s[8], double f[NLOCAL], double r[NQ]) {
    const int at = PRE_POINT + g * NPOINT;
    const double dA = pre[at];
    for (int i = 0; i < 3; ++i) {
      const double n = s[i] * dA, m = s[3 + i] * dA;
      for (int k = 0; k < NGROUP; ++k) {
        f[k] += pre[at + AT_BM + i * NGROUP + k] * n;
        f[NGROUP + k] += pre[at + AT_BB + i * NGROUP + k] * m;
      }
      for (int k = 0; k < NMODE; ++k) r[k] += pre[at + AT_BQ + i * NMODE + k] * n;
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
  // What the modes do to the forces at point g: kqq += dA Bq^T D Bq, fq += dA B^T D Bq.
  FEMORAX_HD static void add_mode_forces(Strided<const double> pre, int g, const double (*D)[8], double (&kqq)[NQ][NQ],
                                         double (&fq)[NLOCAL][NQ]) {
    const int at = PRE_POINT + g * NPOINT;
    for (int a = 0; a < NMODE; ++a) {
      double s[8], f[NLOCAL] = {}, r[NQ] = {};
      for (int i = 0; i < 8; ++i) {
        s[i] = 0.0;
        for (int j = 0; j < 3; ++j) s[i] += D[i][j] * pre[at + AT_BQ + j * NMODE + a];
      }
      add_force(pre, g, s, f, r);
      for (int b = 0; b < NMODE; ++b) kqq[b][a] += r[b];
      for (int k = 0; k < NLOCAL; ++k) fq[k][a] += f[k];
    }
  }
  // M = -kqq^-1 kqd. Modes without stiffness stay where they are.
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
  // The inverse of A = L D U with the pivots' sizes in place of the pivots: A's own where A is positive, and elsewhere one whose
  // step -inverse r still leads downhill (exactly so where A is symmetric). A mode without stiffness stays where it is. A is
  // overwritten.
  FEMORAX_HD static void downhill_inverse(double (&A)[NQ][NQ], double (&inverse)[NQ][NQ]) {
    double most = 0.0, pivot[NQ];
    for (int a = 0; a < NQ; ++a) most = std::fabs(A[a][a]) > most ? std::fabs(A[a][a]) : most;
    for (int a = 0; a < NQ; ++a) {
      const double size = std::fabs(A[a][a]);
      pivot[a] = size > 1e-14 * most ? 1.0 / size : 0.0;
      const double own = A[a][a] < 0.0 ? -pivot[a] : pivot[a];
      for (int i = a + 1; i < NQ; ++i) {
        A[i][a] *= own;                                                 // L
        for (int j = a + 1; j < NQ; ++j) A[i][j] -= A[i][a] * A[a][j];  // D U, D being its diagonal
      }
      for (int j = a + 1; j < NQ; ++j) A[a][j] *= own;  // U
    }
    for (int c = 0; c < NQ; ++c) {
      double x[NQ];
      for (int i = 0; i < NQ; ++i) {
        x[i] = i == c ? 1.0 : 0.0;
        for (int j = 0; j < i; ++j) x[i] -= A[i][j] * x[j];
      }
      for (int i = NQ - 1; i >= 0; --i) {
        x[i] *= pivot[i];
        for (int j = i + 1; j < NQ; ++j) x[i] -= A[i][j] * x[j];
        inverse[i][c] = x[i];
      }
    }
  }
  // The condensation of the section stiffnesses D(g).
  template <class Stiffness>
  FEMORAX_HD static void modes_of(Strided<const double> pre, const Stiffness& D, double (&M)[NQ][NLOCAL]) {
    if constexpr (NMODE > 0) {
      double kqq[NQ][NQ] = {}, kqd[NQ][NLOCAL] = {};
      for (int g = 0; g < NGP; ++g) add_modes(pre, g, D(g), kqq, kqd);
      condense(kqq, kqd, M);
    } else {
      (void)pre, (void)D, (void)M;
    }
  }
  FEMORAX_HD static void uniform_modes(Strided<const double> pre, const double (*D)[8], double (&M)[NQ][NLOCAL]) {
    modes_of(pre, [&](int) { return D; }, M);
  }
  // Where the modes are once the element has moved from a state of it to d as an untouched one: q0 + M d.
  template <class T>
  FEMORAX_HD static void modes_at(Strided<const double> pre, const PointArray<T>& state, const double d[NLOCAL], double q[NQ]) {
    for (int a = 0; a < NMODE; ++a) {
      q[a] = own(state, a);
      for (int k = 0; k < NLOCAL; ++k) q[a] += pre[PRE_MODES + a * NLOCAL + k] * d[k];
    }
  }

  // One state determination: from the committed state to d (the element's DOFs in its axes), its trial state and force f in
  // those axes without the drilling part. With Keep, D (NGP matrices) and Md get the stiffnesses that the sections report there
  // and their condensation. work: the section's lane work memory (may be null).
  template <bool Keep, class Inner>
  FEMORAX_HD static void evaluate(const Inner& ctx, double* work, const Params& p, Strided<const double> pre,
                                  const double d[NLOCAL], const PointArray<const double>& committed,
                                  const PointArray<double>& trial, double f[NLOCAL], double (*D)[8][8], double (*Md)[NLOCAL]) {
    constexpr auto kReported = SectionStiffness::Reported;
    double e[8], s[8];
    if constexpr (NMODE > 0) {
      double q[NQ], dq[NQ] = {}, from[NQ] = {}, slope = 0.0, part = 1.0;
      int cuts = 0;
      modes_at(pre, committed, d, q);
      double kqq[NQ][NQ], fq[NLOCAL][NQ], ks[8][8];  // fq: what the modes do to f
      for (int pass = 1;; ++pass) {
        double r[NQ] = {}, work_done = 0.0, strained = 0.0;
        for (int k = 0; k < NLOCAL; ++k) {
          f[k] = 0.0;
          for (int a = 0; a < NQ; ++a) fq[k][a] = 0.0;
        }
        for (int a = 0; a < NQ; ++a)
          for (int b = 0; b < NQ; ++b) kqq[a][b] = 0.0;
        for (int g = 0; g < NGP; ++g) {
          strain(pre, g, d, q, e);
          section_update_for<Sec, SectionStiffness::Derivative>(ctx, work, p.mat, committed.point(g), trial.point(g), e, s, ks,
                                                                pass > 1);
          add_force(pre, g, s, f, r);
          for (int i = 0; i < 8; ++i) work_done += std::fabs(e[i] * s[i]) * pre[PRE_POINT + g * NPOINT];
          for (int i = 0; i < 3; ++i) strained += std::fabs(e[i]) + pre[PRE_HALF] * std::fabs(e[3 + i]);
          strained += std::fabs(e[6]) + std::fabs(e[7]);
          add_mode_forces(pre, g, ks, kqq, fq);
        }
        // Plain Newton steps settle nearly every shell, also across a closing crack. One that they do not settle takes back
        // each further step that overshoots (the residual's part along it has turned and is not smaller) to where the line
        // between its ends crosses zero.
        if (pass > kFree && pass < kPasses && cuts < kCuts) {
          double along = 0.0;
          for (int a = 0; a < NMODE; ++a) along += dq[a] * r[a];
          if (!(along <= -kCut * slope)) {
            const double t = along > 0.0 ? slope / (slope - along) : 0.0;
            part *= t > 0.1 ? t : 0.1;
            ++cuts;
            for (int a = 0; a < NMODE; ++a) q[a] = from[a] + part * dq[a];
            continue;
          }
        }
        double inverse[NQ][NQ];
        downhill_inverse(kqq, inverse);
        slope = 0.0;
        for (int a = 0; a < NMODE; ++a) {
          dq[a] = 0.0;
          for (int b = 0; b < NMODE; ++b) dq[a] -= inverse[a][b] * r[b];
          slope += dq[a] * r[a];
        }
        const bool balanced = std::fabs(slope) <= kBalance * kBalance * work_done;
        // How much of the step is taken: none after the last pass, and no more than kStretch allows.
        double added = 0.0;
        for (int g = 0; g < NGP; ++g)
          for (int i = 0; i < 3; ++i) {
            double de = 0.0;
            for (int a = 0; a < NMODE; ++a) de += pre[PRE_POINT + g * NPOINT + AT_BQ + i * NMODE + a] * dq[a];
            added += std::fabs(de);
          }
        double take = added > kStretch * strained ? kStretch * strained / added : 1.0;
        if (pass == kPasses && !balanced) take = 0.0;
        slope *= take;
        for (int a = 0; a < NMODE; ++a) dq[a] *= take;
        part = 1.0;
        cuts = 0;
        if (balanced || pass == kPasses) {
          for (int a = 0; a < NMODE; ++a)
            for (int k = 0; k < NLOCAL; ++k) f[k] += fq[k][a] * dq[a];
          break;
        }
        for (int a = 0; a < NMODE; ++a) from[a] = q[a], q[a] += dq[a];
      }
      if constexpr (Keep) {  // at the same strains, so the same trial state
        for (int g = 0; g < NGP; ++g) {
          strain(pre, g, d, q, e);
          section_update_for<Sec, kReported>(ctx, work, p.mat, committed.point(g), trial.point(g), e, s, D[g], true);
        }
        double Mk[NQ][NLOCAL];
        modes_of(pre, [&](int g) { return D[g]; }, Mk);
        for (int a = 0; a < NMODE; ++a)
          for (int k = 0; k < NLOCAL; ++k) Md[a][k] = Mk[a][k];
      }
      for (int a = 0; a < NMODE; ++a) {
        double q0 = q[a] + dq[a];
        for (int k = 0; k < NLOCAL; ++k) q0 -= pre[PRE_MODES + a * NLOCAL + k] * d[k];
        own(trial, a) = q0;
      }
    } else {
      const double q[NQ] = {};
      double r[NQ];
      for (int k = 0; k < NLOCAL; ++k) f[k] = 0.0;
      for (int g = 0; g < NGP; ++g) {
        strain(pre, g, d, q, e);
        if constexpr (Keep) {
          section_update_for<Sec, kReported>(ctx, work, p.mat, committed.point(g), trial.point(g), e, s, D[g], false);
        } else {
          double ks[8][8];
          section_update_for<Sec, SectionStiffness::None>(ctx, work, p.mat, committed.point(g), trial.point(g), e, s, ks, false);
        }
        add_force(pre, g, s, f, r);
      }
    }
    (void)D, (void)Md;
  }

  // f += factor (B + Bq M)^T D (B + Bq M) x for the section stiffnesses D(g).
  template <class Stiffness>
  FEMORAX_HD static void add_stiffness(Strided<const double> pre, const Stiffness& D, const double (&M)[NQ][NLOCAL], double factor,
                                       const double x[NLOCAL], double f[NLOCAL]) {
    double q[NQ] = {}, r[NQ] = {};
    for (int a = 0; a < NMODE; ++a) {
      q[a] = 0.0;
      for (int k = 0; k < NLOCAL; ++k) q[a] += M[a][k] * x[k];
    }
    for (int g = 0; g < NGP; ++g) {
      double e[8], s[8];
      strain(pre, g, x, q, e);
      for (int i = 0; i < 8; ++i) {
        s[i] = 0.0;
        for (int j = 0; j < 8; ++j) s[i] += D(g, i, j) * e[j];
        s[i] *= factor;
      }
      add_force(pre, g, s, f, r);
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
  // The force of evaluate's f with the drilling part and Uniform damping, in global axes.
  FEMORAX_HD static void damped_force(const Params& p, const StepContext& step, Strided<const double> pre, const double R[9],
                                      double warp, const double d[NLOCAL], const PointArray<const double>& committed,
                                      const PointArray<double>& trial, double f[NLOCAL], double* fe) {
    add_drilling(pre, 1.0, d, f);
    from_groups(R, warp, f, f + NGROUP, fe);
    add_damping(p, step, pre, PRE_ARMS, committed, trial, AT_DAMPING, fe);
  }
  FEMORAX_HD static void store_tangent_pre(const Params& p, const StepContext& step, Strided<const double> pre, const double* ue,
                                           const PointArray<const double>& committed, const PointArray<double>& trial,
                                           Strided<double> T) {
    double R[9], warp, d[NLOCAL], f[NLOCAL], D[NGP][8][8], M[NQ][NLOCAL];
    axes(pre, R, warp);
    to_groups(R, warp, ue, d, d + NGROUP);
    evaluate<true>(SerialInner{}, nullptr, p, pre, d, committed, trial, f, D, M);
    keep(D, M, T, 0);
    if constexpr (DAMPED) {  // the filters' trial state
      double fe[NDOF];
      damped_force(p, step, pre, R, warp, d, committed, trial, f, fe);
    }
    (void)step;
    for (int g = 0; g < NGP; ++g) Sec::committed_tangent(p.mat, committed.point(g), D[g]);
    modes_of(pre, [&](int g) { return D[g]; }, M);
    keep(D, M, T, NKEPT);
  }
  static constexpr bool OPERATOR_IS_STORED = true;  // the launch layer has no other operator for it
  // y = (cK Kt + cC C + cM M) x, C = alphaM M + betaK Kt + betaK0 K0 + betaKc Kc; with diagonal, y is its diagonal.
  FEMORAX_HD static void operator_apply_stored_pre(const Params& p, const Rayleigh& damp, const OperatorCoefficients& k,
                                                   Strided<const double> pre, Strided<const double> T, const double* x,
                                                   bool diagonal, double* y) {
    const double km = shell_tangent_multiplier<Sec>(p.mat, damp.step);
    const double kt = km * ((k.initial ? 0.0 : k.stiffness) + k.damping * damp.betaK);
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
    const double km = shell_tangent_multiplier<Sec>(p.mat, damp.step), betaK = damp.betaK * km;
    // Uniform damping acts on the internal forces, which then are fe's first part; what follows is Rayleigh's.
    const auto internal = [&] {
      if constexpr (DAMPED) {
        damped_force(p, damp.step, pre, R, warp, d, committed, trial, f, fe);
        for (int k = 0; k < NLOCAL; ++k) f[k] = 0.0;
      }
    };
    if (WantK || damp.betaK != 0.0) {
      double D[NGP][8][8], M[NQ][NLOCAL];
      evaluate<true>(ctx, work, p, pre, d, committed, trial, f, D, M);
      internal();
      const auto stiffness = [&](int g, int i, int j) { return D[g][i][j]; };
      if (damp.betaK != 0.0) {
        double v[NLOCAL];
        to_groups(R, warp, ve, v, v + NGROUP);
        add_stiffness(pre, stiffness, M, betaK, v, f);
      }
      if constexpr (WantK)
        for (int j = 0; j < NDOF; ++j) {
          double unit[NDOF] = {}, x[NLOCAL], y[NLOCAL] = {}, column[NDOF];
          unit[j] = 1.0;
          to_groups(R, warp, unit, x, x + NGROUP);
          add_stiffness(pre, stiffness, M, 1.0, x, y);
          add_drilling(pre, 1.0, x, y);
          from_groups(R, warp, y, y + NGROUP, column);
          for (int i = 0; i < NDOF; ++i) Ke[i][j] = km * column[i];
        }
    } else {
      evaluate<false>(ctx, work, p, pre, d, committed, trial, f, nullptr, nullptr);
      internal();
    }
    if (damp.betaKinit != 0.0 || damp.betaKcomm != 0.0) {
      double v[NLOCAL];
      to_groups(R, warp, ve, v, v + NGROUP);
      if (damp.betaKinit != 0.0) add_initial(p, pre, damp.betaKinit, v, f);
      if (damp.betaKcomm != 0.0) {
        double D[NGP][8][8], M[NQ][NLOCAL];
        for (int g = 0; g < NGP; ++g) Sec::committed_tangent(p.mat, committed.point(g), D[g]);
        modes_of(pre, [&](int g) { return D[g]; }, M);
        add_stiffness(pre, [&](int g, int i, int j) { return D[g][i][j]; }, M, damp.betaKcomm, v, f);
      }
      add_drilling(pre, damp.betaKcomm, v, f);
    }
    if constexpr (!DAMPED) add_drilling(pre, 1.0, d, f);
    if (damp.betaK != 0.0) {
      double v[NLOCAL];
      to_groups(R, warp, ve, v, v + NGROUP);
      add_drilling(pre, betaK, v, f);
    }
    if constexpr (!DAMPED) {
      from_groups(R, warp, f, f + NGROUP, fe);
    } else if (damp.betaK != 0.0 || damp.betaKinit != 0.0 || damp.betaKcomm != 0.0) {
      double rayleigh[NDOF];
      from_groups(R, warp, f, f + NGROUP, rayleigh);
      for (int i = 0; i < NDOF; ++i) fe[i] += rayleigh[i];
    }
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
    return section_stability_multiplier<Sec>(p.mat) * max_eigenvalue_symmetric(A);
  }
  FEMORAX_HD static double critical_dt(const Params& p, const Rayleigh& damp, ExplicitScheme scheme, const double (*xe)[NDM],
                                       PointArray<const double> committed, const double* extra_mass = nullptr) {
    return stable_dt(scheme, damp, max_omega_sq(p, xe, committed, extra_mass));
  }

  // The section's resultants at every point of the committed state, whose displacements are ue: in the section's axes and with
  // OpenSees' signs (moments: minus the contract's), for recorders.
  FEMORAX_HD static void section_forces(const Params& p, const double (*xe)[NDM], const double* ue,
                                        const PointArray<const double>& committed, double (*out)[8]) {
    double pre[NPRECOMPUTED], R[9], warp, d[NLOCAL], q[NQ] = {};
    precompute(p, xe, Strided<double>{pre, 1});
    const Strided<const double> kept{pre, 1};
    axes(kept, R, warp);
    to_groups(R, warp, ue, d, d + NGROUP);
    modes_at(kept, committed, d, q);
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
using ShellOf = std::conditional_t<Sec::NSTATE == 0 && Sec::UNCOUPLED, ShellElement<Shape, Sec>, InelasticShellElement<Shape, Sec>>;

}  // namespace femorax
