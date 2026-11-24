#pragma once

// ForceBeam3d<Section, NIP>: the force-based beam-column (docs/design.md, "Beams: the
// force-based beam"), step 1: the physics with any Section (the elastic section first).
// Ported from OpenSees 955ceb0, SRC/element/forceBeamColumn/ForceBeamColumn3d.cpp (update,
// getTangentStiff, getResistingForce, getInitialFlexibility) and LobattoBeamIntegration.cpp;
// variable names kept close to the originals (Se, kv, vs, fs, Ssr, dvTrial, SeTrial, ...).
//
// Deliberate difference (design.md): OpenSees' update is incremental from the last trial state;
// here every evaluation iterates from the committed state with the whole increment v - v_commit
// (the element contract: compute(committed, trial)). The elastic element is linear: the same
// result to rounding.
//
// Point state (POINT_STATE doubles per point, physics/contracts.hpp point_state_size):
//   [0, ORDER) vs, [ORDER, ORDER + ORDER^2) fs (row major), then ORDER Ssr, the section's own
//   Sec::NSTATE values, and EPP slots of the element values spread over the points:
//   Se (6), kv (36), v (6), and a flag (0: a fresh state; 1: formed; -1: the element iteration
//   did not converge, read by converged() so the step fails).
//
// Step 2: the mass, the Rayleigh damping, the matrix-free operator and the stable step, shared
// with the displacement beam (beam_common_3d.hpp) with this element's basic stiffnesses: the
// trial kv (tangent), the initial kv0 = (integrated initial flexibility)^-1 and the committed kv
// (exact: the element stores it, so betaKcomm needs no recomputation).
// Not yet: the registry and kernels (step 3), element loads (FemoraX has none), subdivision of
// the increment (OpenSees' maxSubdivisions defaults to 1: none).

#include <array>
#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/elements/beam_common_3d.hpp"
#include "physics/explicit_stability.hpp"
#include "physics/macros.hpp"
#include "physics/transformations/crd_transf_3d.hpp"

namespace femorax {

// LobattoBeamIntegration::getSectionLocations (mapped to [0, 1]) and getSectionWeights (halved:
// they sum to 1), 3 to 7 points.
template <int NIP>
struct LobattoBeamIntegration {
  static_assert(NIP >= 3 && NIP <= 7, "ForceBeam3d: 3 to 7 Lobatto points");
  FEMORAX_HD static void points(double xi[NIP], double wt[NIP]) {
    if constexpr (NIP == 3) {
      const double x[3] = {-1.0, 0.0, 1.0};
      const double w[3] = {3.33333333333333e-01, 1.33333333333333e+00, 3.33333333333334e-01};
      fill(x, w, xi, wt);
    } else if constexpr (NIP == 4) {
      const double x[4] = {-1.0, -4.47213595499958e-01, 4.47213595499958e-01, 1.0};
      const double w[4] = {1.66666666666667e-01, 8.33333333333333e-01, 8.33333333333334e-01,
                           1.66666666666666e-01};
      fill(x, w, xi, wt);
    } else if constexpr (NIP == 5) {
      const double x[5] = {-1.0, -6.54653670707977e-01, 0.0, 6.54653670707977e-01, 1.0};
      const double w[5] = {1.00000000000000e-01, 5.44444444444445e-01, 7.11111111111111e-01,
                           5.44444444444444e-01, 1.00000000000000e-01};
      fill(x, w, xi, wt);
    } else if constexpr (NIP == 6) {
      const double x[6] = {-1.0, -7.65055323929465e-01, -2.85231516480645e-01, 2.85231516480645e-01,
                           7.65055323929465e-01, 1.0};
      const double w[6] = {6.66666666666666e-02, 3.78474956297848e-01, 5.54858377035486e-01,
                           5.54858377035487e-01, 3.78474956297848e-01, 6.66666666666668e-02};
      fill(x, w, xi, wt);
    } else {
      const double x[7] = {-1.0, -8.30223896278567e-01, -4.68848793470714e-01, 0.0, 4.68848793470714e-01,
                           8.30223896278567e-01, 1.0};
      const double w[7] = {4.76190476190473e-02, 2.76826047361566e-01, 4.31745381209863e-01,
                           4.87619047619048e-01, 4.31745381209863e-01, 2.76826047361567e-01,
                           4.76190476190480e-02};
      fill(x, w, xi, wt);
    }
  }
  FEMORAX_HD static void fill(const double* x, const double* w, double* xi, double* wt) {
    for (int i = 0; i < NIP; ++i) {
      xi[i] = 0.5 * (x[i] + 1.0);
      wt[i] = w[i] * 0.5;
    }
  }
};

namespace force_beam_detail {

// The inverse of an n x n matrix (n <= 6) by Gauss-Jordan with partial pivoting; false when
// singular (OpenSees' Matrix::Solve with the identity).
template <int N>
FEMORAX_HD inline bool invert(const double (&A)[N][N], double (&Ainv)[N][N]) {
  double a[N][2 * N];
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
      a[i][j] = A[i][j];
      a[i][N + j] = i == j ? 1.0 : 0.0;
    }
  for (int c = 0; c < N; ++c) {
    int piv = c;
    for (int r = c + 1; r < N; ++r)
      if (std::fabs(a[r][c]) > std::fabs(a[piv][c])) piv = r;
    if (a[piv][c] == 0.0) return false;
    if (piv != c)
      for (int j = 0; j < 2 * N; ++j) {
        const double t = a[c][j];
        a[c][j] = a[piv][j];
        a[piv][j] = t;
      }
    const double d = 1.0 / a[c][c];
    for (int j = 0; j < 2 * N; ++j) a[c][j] *= d;
    for (int r = 0; r < N; ++r) {
      if (r == c) continue;
      const double f = a[r][c];
      if (f == 0.0) continue;
      for (int j = 0; j < 2 * N; ++j) a[r][j] -= f * a[c][j];
    }
  }
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) Ainv[i][j] = a[i][N + j];
  return true;
}

}  // namespace force_beam_detail

template <class Sec, int NIP_>
  requires Section<Sec>
struct ForceBeam3d {
  using Material = Sec;
  static constexpr int NDM = 3, NNODE = 2, NEXTRA = 0, NGP = NIP_, NDOF = 12, NEBD = 6;
  static constexpr std::array<int, NNODE> NODE_NDF = {6, 6};
  static constexpr int ORDER = Sec::NSTRAIN;
  static constexpr int NEV = 6 + 36 + 6 + 1;              // Se, kv, v, flag
  static constexpr int EPP = (NEV + NGP - 1) / NGP;       // element values per point
  static constexpr int OFF_FS = ORDER, OFF_SSR = ORDER + ORDER * ORDER, OFF_SEC = OFF_SSR + ORDER;
  static constexpr int OFF_EV = OFF_SEC + Sec::NSTATE;
  static constexpr int POINT_STATE = OFF_EV + EPP;
  static constexpr int NSTATE = NGP * POINT_STATE;
  static constexpr MaterialKind MATERIAL_KIND = MaterialKind::Section3d;
  static constexpr bool GEOMETRY_CACHEABLE = false;  // two nodes and a transformation, recomputed
  static constexpr MassType MASS = MassType::Selectable;  // lumped, or consistent with cMass
  static constexpr bool EXPLICIT = true;
  static constexpr TangentSymmetry TANGENT = Sec::TANGENT;  // kv = f^-1 is symmetric for symmetric fs
  static constexpr bool NODAL_MASS_IN_STEP = true;  // as the displacement beam (Femora's density-0 beams)
  static constexpr double DefaultLoverGJ = 1.0e-10;  // OpenSees, for sections without torsion

  struct Params {
    typename Sec::Params mat;
    CrdTransf3dParams transf;
    double rhoA = 0.0;
    double rot[3] = {0.0, 0.0, 0.0};
    int cMass = 0;
    int maxIters = 10;    // -iter maxIters tol (Femora's defaults)
    double tol = 1.0e-12;
    beam3d::BeamLoad3d load;  // element loads (eleLoad); none by default
  };

  // The section forces of the element loads at x = xL L, added to Ss
  // (ForceBeamColumn3d::computeSectionForces: s = b Se + sp).
  FEMORAX_HD static void add_load_section_forces(const beam3d::BeamLoad3d& l, double loadFactor, double xL, double L,
                                                 double sp[ORDER]) {
    const double x = xL * L;
    {
      const double wy = l.w[0] * loadFactor, wz = l.w[1] * loadFactor, wa = l.w[2] * loadFactor;
      for (int ii = 0; ii < ORDER; ii++) {
        switch (Sec::code(ii)) {
          case SectionResponse::P: sp[ii] += wa * (L - x); break;
          case SectionResponse::MZ: sp[ii] += wy * 0.5 * x * (x - L); break;
          case SectionResponse::VY: sp[ii] += wy * (x - 0.5 * L); break;
          case SectionResponse::MY: sp[ii] += wz * 0.5 * x * (L - x); break;
          case SectionResponse::VZ: sp[ii] += wz * (0.5 * L - x); break;
          default: break;
        }
      }
    }
    {
      const double Py = l.point[0] * loadFactor, Pz = l.point[1] * loadFactor, N = l.point[2] * loadFactor;
      const double aOverL = l.aOverL;
      const double a = aOverL * L;
      const double Vy1 = Py * (1.0 - aOverL);
      const double Vy2 = Py * aOverL;
      const double Vz1 = Pz * (1.0 - aOverL);
      const double Vz2 = Pz * aOverL;
      for (int ii = 0; ii < ORDER; ii++) {
        if (x <= a) {
          switch (Sec::code(ii)) {
            case SectionResponse::P: sp[ii] += N; break;
            case SectionResponse::MZ: sp[ii] -= x * Vy1; break;
            case SectionResponse::VY: sp[ii] -= Vy1; break;
            case SectionResponse::MY: sp[ii] += x * Vz1; break;
            case SectionResponse::VZ: sp[ii] += Vz1; break;
            default: break;
          }
        } else {
          switch (Sec::code(ii)) {
            case SectionResponse::MZ: sp[ii] -= (L - x) * Vy2; break;
            case SectionResponse::VY: sp[ii] += Vy2; break;
            case SectionResponse::MY: sp[ii] += (L - x) * Vz2; break;
            case SectionResponse::VZ: sp[ii] -= Vz2; break;
            default: break;
          }
        }
      }
    }
  }
  // The reactions p0 of the element loads at this step (zeros without loads).
  FEMORAX_HD static void load_reactions(const Params& p, const StepContext& step, double L, double p0[5]) {
    for (int k = 0; k < 5; ++k) p0[k] = 0.0;
    const double f = beam3d::load_factor(p.load, step);
    if (f != 0.0) beam3d::load_reactions(p.load, f, L, p0);
  }

  // The element state, gathered from the points (or written back to them).
  struct State {
    double Se[NEBD], kv[NEBD][NEBD], v[NEBD];
    double vs[NGP][ORDER], fs[NGP][ORDER][ORDER], Ssr[NGP][ORDER];
  };

  FEMORAX_HD static bool has_torsion() {
    for (int j = 0; j < ORDER; ++j)
      if (Sec::code(j) == SectionResponse::T) return true;
    return false;
  }

  // A point's values from k on (the section's own state from OFF_SEC).
  template <class T>
  FEMORAX_HD static Strided<T> from(Strided<T> pt, int k) {
    return {pt.base + static_cast<std::ptrdiff_t>(k) * pt.stride, pt.stride};
  }
  // The element value k (Se, kv, v, flag) in the points' extra slots.
  template <class T>
  FEMORAX_HD static T& ev(PointArray<T> s, int k) {
    return s.point(k / EPP)[OFF_EV + k % EPP];
  }

  // Section forces Ss = b(xL) Se at a point (update: Ss(ii) by code).
  FEMORAX_HD static void section_forces(double xL, double oneOverL, const double Se[NEBD], double Ss[ORDER]) {
    const double xL1 = xL - 1.0;
    for (int ii = 0; ii < ORDER; ii++) {
      switch (Sec::code(ii)) {
        case SectionResponse::P: Ss[ii] = Se[0]; break;
        case SectionResponse::MZ: Ss[ii] = xL1 * Se[1] + xL * Se[2]; break;
        case SectionResponse::VY: Ss[ii] = oneOverL * (Se[1] + Se[2]); break;
        case SectionResponse::MY: Ss[ii] = xL1 * Se[3] + xL * Se[4]; break;
        case SectionResponse::VZ: Ss[ii] = oneOverL * (Se[3] + Se[4]); break;
        case SectionResponse::T: Ss[ii] = Se[5]; break;
        default: Ss[ii] = 0.0; break;
      }
    }
  }

  // f += b^T fSec b wtL (update's fb and f loops, by code).
  FEMORAX_HD static void add_flexibility(double xL, double oneOverL, double wtL, const double (&fSec)[ORDER][ORDER],
                                         double (&f)[NEBD][NEBD]) {
    const double xL1 = xL - 1.0;
    double fb[ORDER][NEBD] = {};
    double tmp;
    for (int ii = 0; ii < ORDER; ii++) {
      switch (Sec::code(ii)) {
        case SectionResponse::P:
          for (int jj = 0; jj < ORDER; jj++) fb[jj][0] += fSec[jj][ii] * wtL;
          break;
        case SectionResponse::MZ:
          for (int jj = 0; jj < ORDER; jj++) {
            tmp = fSec[jj][ii] * wtL;
            fb[jj][1] += xL1 * tmp;
            fb[jj][2] += xL * tmp;
          }
          break;
        case SectionResponse::VY:
          for (int jj = 0; jj < ORDER; jj++) {
            tmp = oneOverL * fSec[jj][ii] * wtL;
            fb[jj][1] += tmp;
            fb[jj][2] += tmp;
          }
          break;
        case SectionResponse::MY:
          for (int jj = 0; jj < ORDER; jj++) {
            tmp = fSec[jj][ii] * wtL;
            fb[jj][3] += xL1 * tmp;
            fb[jj][4] += xL * tmp;
          }
          break;
        case SectionResponse::VZ:
          for (int jj = 0; jj < ORDER; jj++) {
            tmp = oneOverL * fSec[jj][ii] * wtL;
            fb[jj][3] += tmp;
            fb[jj][4] += tmp;
          }
          break;
        case SectionResponse::T:
          for (int jj = 0; jj < ORDER; jj++) fb[jj][5] += fSec[jj][ii] * wtL;
          break;
        default: break;
      }
    }
    for (int ii = 0; ii < ORDER; ii++) {
      switch (Sec::code(ii)) {
        case SectionResponse::P:
          for (int jj = 0; jj < NEBD; jj++) f[0][jj] += fb[ii][jj];
          break;
        case SectionResponse::MZ:
          for (int jj = 0; jj < NEBD; jj++) {
            tmp = fb[ii][jj];
            f[1][jj] += xL1 * tmp;
            f[2][jj] += xL * tmp;
          }
          break;
        case SectionResponse::VY:
          for (int jj = 0; jj < NEBD; jj++) {
            tmp = oneOverL * fb[ii][jj];
            f[1][jj] += tmp;
            f[2][jj] += tmp;
          }
          break;
        case SectionResponse::MY:
          for (int jj = 0; jj < NEBD; jj++) {
            tmp = fb[ii][jj];
            f[3][jj] += xL1 * tmp;
            f[4][jj] += xL * tmp;
          }
          break;
        case SectionResponse::VZ:
          for (int jj = 0; jj < NEBD; jj++) {
            tmp = oneOverL * fb[ii][jj];
            f[3][jj] += tmp;
            f[4][jj] += tmp;
          }
          break;
        case SectionResponse::T:
          for (int jj = 0; jj < NEBD; jj++) f[5][jj] += fb[ii][jj];
          break;
        default: break;
      }
    }
  }

  // vr += b^T dvs wtL (update's residual integration, by code).
  FEMORAX_HD static void add_deformation(double xL, double oneOverL, double wtL, const double dvs[ORDER],
                                         double vr[NEBD]) {
    const double xL1 = xL - 1.0;
    for (int ii = 0; ii < ORDER; ii++) {
      const double dei = dvs[ii] * wtL;
      double tmp;
      switch (Sec::code(ii)) {
        case SectionResponse::P: vr[0] += dei; break;
        case SectionResponse::MZ:
          vr[1] += xL1 * dei;
          vr[2] += xL * dei;
          break;
        case SectionResponse::VY:
          tmp = oneOverL * dei;
          vr[1] += tmp;
          vr[2] += tmp;
          break;
        case SectionResponse::MY:
          vr[3] += xL1 * dei;
          vr[4] += xL * dei;
          break;
        case SectionResponse::VZ:
          tmp = oneOverL * dei;
          vr[3] += tmp;
          vr[4] += tmp;
          break;
        case SectionResponse::T: vr[5] += dei; break;
        default: break;
      }
    }
  }

  // The section's initial flexibility fs0 = ks0^-1.
  FEMORAX_HD static void initial_flexibility(const typename Sec::Params& p, double (&fs0)[ORDER][ORDER]) {
    double ks0[ORDER][ORDER];
    Sec::initial_tangent(p, ks0);
    force_beam_detail::invert<ORDER>(ks0, fs0);
  }

  // getInitialFlexibility, inverted: the initial basic stiffness kv0.
  FEMORAX_HD static void initial_basic_stiffness(const Params& p, double L, double (&kv0)[NEBD][NEBD]) {
    double xi[NGP], wt[NGP];
    LobattoBeamIntegration<NGP>::points(xi, wt);
    double fs0[ORDER][ORDER];
    initial_flexibility(p.mat, fs0);
    double f[NEBD][NEBD] = {};
    for (int i = 0; i < NGP; ++i) add_flexibility(xi[i], 1.0 / L, wt[i] * L, fs0, f);
    if (!has_torsion()) f[5][5] = DefaultLoverGJ;
    force_beam_detail::invert<NEBD>(f, kv0);
  }

  // The committed state, a fresh one (zeros) made the initial state of setDomain
  // (initializeSectionHistoryVariables: vs = 0, fs = fs0, Ssr = 0; kv from the initial
  // flexibility; Se = 0).
  FEMORAX_HD static void load_state(const Params& p, double L, PointArray<const double> c, State& s) {
    if (ev(c, NEV - 1) == 0.0) {
      double fs0[ORDER][ORDER];
      initial_flexibility(p.mat, fs0);
      for (int a = 0; a < NEBD; ++a) {
        s.Se[a] = 0.0;
        s.v[a] = 0.0;
      }
      initial_basic_stiffness(p, L, s.kv);
      for (int i = 0; i < NGP; ++i)
        for (int a = 0; a < ORDER; ++a) {
          s.vs[i][a] = 0.0;
          s.Ssr[i][a] = 0.0;
          for (int b = 0; b < ORDER; ++b) s.fs[i][a][b] = fs0[a][b];
        }
      return;
    }
    for (int a = 0; a < NEBD; ++a) {
      s.Se[a] = ev(c, a);
      s.v[a] = ev(c, 42 + a);
      for (int b = 0; b < NEBD; ++b) s.kv[a][b] = ev(c, 6 + 6 * a + b);
    }
    for (int i = 0; i < NGP; ++i) {
      const auto pt = c.point(i);
      for (int a = 0; a < ORDER; ++a) {
        s.vs[i][a] = pt[a];
        s.Ssr[i][a] = pt[OFF_SSR + a];
        for (int b = 0; b < ORDER; ++b) s.fs[i][a][b] = pt[OFF_FS + ORDER * a + b];
      }
    }
  }

  // Whether the trial state's element iteration converged (the step fails otherwise).
  FEMORAX_HD static bool converged(PointArray<const double> t) { return ev(t, NEV - 1) >= 0.0; }

  FEMORAX_HD static void store_state(const State& s, PointArray<double> t, bool ok = true) {
    for (int a = 0; a < NEBD; ++a) {
      ev(t, a) = s.Se[a];
      ev(t, 42 + a) = s.v[a];
      for (int b = 0; b < NEBD; ++b) ev(t, 6 + 6 * a + b) = s.kv[a][b];
    }
    ev(t, NEV - 1) = ok ? 1.0 : -1.0;
    for (int i = 0; i < NGP; ++i) {
      const auto pt = t.point(i);
      for (int a = 0; a < ORDER; ++a) {
        pt[a] = s.vs[i][a];
        pt[OFF_SSR + a] = s.Ssr[i][a];
        for (int b = 0; b < ORDER; ++b) pt[OFF_FS + ORDER * a + b] = s.fs[i][a][b];
      }
    }
  }

  // update(): the element state compatible with the basic displacement v, from the committed
  // state s (overwritten with the result). Returns false when no scheme converged (the step
  // fails). The sections' own state goes from committed to trial at every point.
  template <class Inner>
  FEMORAX_HD static bool update(const StepContext& step, const Inner& ctx, double* work, const Params& p, double L,
                                const double v[NEBD], PointArray<const double> committed, PointArray<double> trial,
                                State& s) {
    const double loadFactor = beam3d::load_factor(p.load, step);
    double dv[NEBD], vin[NEBD];
    for (int a = 0; a < NEBD; ++a) {
      dv[a] = v[a] - s.v[a];
      vin[a] = s.v[a];
    }
    const double oneOverL = 1.0 / L;
    double xi[NGP], wt[NGP];
    LobattoBeamIntegration<NGP>::points(xi, wt);
    // The sections' initial flexibility: used by the second and third schemes only, so it is
    // formed when the first (Newton) has not converged. With a fiber section it is a pass over
    // every fiber on each lane, which the usual, converging update does not need.
    double fs0[ORDER][ORDER] = {};
    const State start = s;
    for (int l = 0; l < 3; l++) {
      if (l == 1) initial_flexibility(p.mat, fs0);
      State t = start;  // SeTrial = Se; kvTrial = kv; vsSubdivide = vs; ...
      double dSe[NEBD];
      for (int a = 0; a < NEBD; ++a) {
        dSe[a] = 0.0;
        for (int b = 0; b < NEBD; ++b) dSe[a] += t.kv[a][b] * dv[b];
      }
      for (int a = 0; a < NEBD; ++a) t.Se[a] += dSe[a];
      const int numIters = l == 1 ? 10 * p.maxIters : p.maxIters;
      for (int j = 0; j < numIters; j++) {
        double f[NEBD][NEBD] = {}, vr[NEBD] = {};
        for (int i = 0; i < NGP; i++) {
          const double xL = xi[i], wtL = wt[i] * L;
          double Ss[ORDER], dSs[ORDER], dvs[ORDER];
          section_forces(xL, oneOverL, t.Se, Ss);
          // Add the effects of element loads, if present: s = b*q + sp
          if (loadFactor != 0.0) add_load_section_forces(p.load, loadFactor, xL, L, Ss);
          for (int a = 0; a < ORDER; ++a) dSs[a] = Ss[a] - t.Ssr[i][a];
          const bool initial = l == 1 || (l == 2 && j == 0);
          for (int a = 0; a < ORDER; ++a) {
            dvs[a] = 0.0;
            for (int b = 0; b < ORDER; ++b) dvs[a] += (initial ? fs0[a][b] : t.fs[i][a][b]) * dSs[b];
          }
          for (int a = 0; a < ORDER; ++a) t.vs[i][a] += dvs[a];
          double ks[ORDER][ORDER];
          section_update<Sec>(step, ctx, work, p.mat, from(committed.point(i), OFF_SEC),
                              from(trial.point(i), OFF_SEC), t.vs[i], t.Ssr[i], ks);
          force_beam_detail::invert<ORDER>(ks, t.fs[i]);
          for (int a = 0; a < ORDER; ++a) dSs[a] = Ss[a] - t.Ssr[i][a];
          for (int a = 0; a < ORDER; ++a) {
            dvs[a] = 0.0;
            for (int b = 0; b < ORDER; ++b) dvs[a] += t.fs[i][a][b] * dSs[b];
          }
          add_flexibility(xL, oneOverL, wtL, t.fs[i], f);
          for (int a = 0; a < ORDER; ++a) dvs[a] += t.vs[i][a];
          add_deformation(xL, oneOverL, wtL, dvs, vr);
        }
        if (!has_torsion()) {
          f[5][5] = DefaultLoverGJ;
          vr[5] = t.Se[5] * DefaultLoverGJ;
        }
        if (!force_beam_detail::invert<NEBD>(f, t.kv)) return false;
        double r[NEBD];
        for (int a = 0; a < NEBD; ++a) r[a] = vin[a] + dv[a] - vr[a];  // dv = vin + dvTrial - vr
        double dW = 0.0;
        for (int a = 0; a < NEBD; ++a) {
          dSe[a] = 0.0;
          for (int b = 0; b < NEBD; ++b) dSe[a] += t.kv[a][b] * r[b];
          dW += r[a] * dSe[a];
        }
        for (int a = 0; a < NEBD; ++a) t.Se[a] += dSe[a];
        if (std::fabs(dW) < p.tol) {
          for (int a = 0; a < NEBD; ++a) t.v[a] = v[a];
          s = t;
          return true;
        }
      }
    }
    return false;
  }

  FEMORAX_HD static int geometry(const Params& p, const double (*xe)[NDM], CrdTransf3dGeometry& g) {
    return crd_transf_3d_geometry(p.transf, xe[0], xe[1], g);
  }

  // The trial state at the displacement ue (update from the committed state, stored into trial)
  // and the committed basic stiffness kvc. Returns false when the element iteration failed.
  // step: the force evaluation's step context, for sections that take it (damped sections).
  FEMORAX_HD static bool trial_state(const StepContext& step, const Params& p, const CrdTransf3dGeometry& g,
                                     const double* ue, PointArray<const double> committed, PointArray<double> trial,
                                     State& s, double (&kvc)[NEBD][NEBD]) {
    return trial_state(step, SerialInner{}, nullptr, p, g, ue, committed, trial, s, kvc);
  }
  // With the launch layer's inner-loop context (see compute_lanes).
  template <class Inner>
  FEMORAX_HD static bool trial_state(const StepContext& step, const Inner& ctx, double* work, const Params& p,
                                     const CrdTransf3dGeometry& g, const double* ue,
                                     PointArray<const double> committed, PointArray<double> trial, State& s,
                                     double (&kvc)[NEBD][NEBD]) {
    double v[NEBD];
    crd_transf_3d_basic_disp(p.transf, g, ue, v);
    load_state(p, g.L, committed, s);
    for (int a = 0; a < NEBD; ++a)
      for (int b = 0; b < NEBD; ++b) kvc[a][b] = s.kv[a][b];
    const bool ok = update(step, ctx, work, p, g.L, v, committed, trial, s);
    store_state(s, trial, ok);
    return ok;
  }

  // getResistingForce (q = Se) plus the Rayleigh damping forces (alphaM M + betaK Kt + betaK0 K0
  // + betaKc Kc) ve in the basic system, and with WantK getTangentStiff (kb = kv), the state
  // updated from committed into trial. An element iteration that did not converge is recorded
  // in the trial state (converged()), so the step fails.
  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const Rayleigh& damp, const double (*xe)[NDM], const double* ue,
                                 const double* ve, PointArray<const double> committed, PointArray<double> trial,
                                 double* fe, double (*Ke)[NDOF]) {
    compute_lanes<WantK>(SerialInner{}, nullptr, p, damp, xe, ue, ve, committed, trial, fe, Ke);
  }

  // The same with the launch layer's inner-loop context: a section that splits its work across
  // lanes (fibers) gets ctx and work (NWORK doubles of team scratch). The element iteration
  // itself runs on every lane with the same values: its decisions are functions of the sections'
  // reduced resultants, which every lane receives (contract rule 3).
  static constexpr bool LANE_PARALLEL = section_work_size<Sec>() > 0;
  static constexpr int NWORK = section_work_size<Sec>();
  static constexpr int LANE_ITEMS = section_lane_items<Sec>();  // the fibers of the size class
  template <bool WantK, class Inner>
  FEMORAX_HD static void compute_lanes(const Inner& ctx, double* work, const Params& p, const Rayleigh& damp,
                                       const double (*xe)[NDM], const double* ue, const double* ve,
                                       PointArray<const double> committed, PointArray<double> trial, double* fe,
                                       double (*Ke)[NDOF]) {
    CrdTransf3dGeometry g;
    geometry(p, xe, g);
    State s;
    double kvc[NEBD][NEBD];
    trial_state(damp.step, ctx, work, p, g, ue, committed, trial, s, kvc);
    double p0[5];
    load_reactions(p, damp.step, g.L, p0);
    crd_transf_3d_global_force(p.transf, g, ue, s.Se, p0, fe);
    if (damp.alphaM != 0.0 || damp.betaK != 0.0 || damp.betaKinit != 0.0 || damp.betaKcomm != 0.0) {
      double kv0[NEBD][NEBD];
      if (damp.betaKinit != 0.0) initial_basic_stiffness(p, g.L, kv0);
      beam3d::add_damping_force(p, damp, g, ve, s.Se, s.kv, kv0, kvc, fe);
    }
    if constexpr (WantK) crd_transf_3d_global_stiff(p.transf, g, s.kv, s.Se, true, Ke);
  }

  // What a recorder reads (docs/design.md, "Beam output for recorders"): the committed basic
  // forces Se, then OpenSees' "force" and "localForce". With a damped section Se holds the
  // damping too (the element's equilibrium is on the damped resultants), and the recorder reads
  // the member's own forces as OpenSees: the sections' own resultants at the two end points
  // (Lobatto: xL = 0 and 1), where s = b(xL) Se gives P, -M_i, M_j and T directly.
  FEMORAX_HD static void recorded_basic_force(const Params& p, double L, const StepContext& step,
                                              PointArray<const double> committed, double q[6]) {
    for (int a = 0; a < NEBD; ++a) q[a] = 0.0;
    if (ev(committed, NEV - 1) == 0.0) return;  // a fresh state: no force yet
    for (int a = 0; a < NEBD; ++a) q[a] = ev(committed, a);
    if constexpr (requires { Sec::NDAMP; }) {
      double e0[ORDER], e1[ORDER], s0[ORDER], s1[ORDER];
      const Strided<const double> pt0 = committed.point(0), pt1 = committed.point(NGP - 1);
      for (int a = 0; a < ORDER; ++a) {
        e0[a] = pt0[a];
        e1[a] = pt1[a];
      }
      section_recorded_resultant<Sec>(p.mat, from(pt0, OFF_SEC), e0, s0);
      section_recorded_resultant<Sec>(p.mat, from(pt1, OFF_SEC), e1, s1);
      // s = b Se + sp: the element loads' part taken out before reading Se.
      if (const double f = beam3d::load_factor(p.load, step); f != 0.0) {
        double sp0[ORDER] = {}, sp1[ORDER] = {};
        add_load_section_forces(p.load, f, 0.0, L, sp0);
        add_load_section_forces(p.load, f, 1.0, L, sp1);
        for (int j = 0; j < ORDER; ++j) {
          s0[j] -= sp0[j];
          s1[j] -= sp1[j];
        }
      }
      for (int j = 0; j < ORDER; ++j) {
        switch (Sec::code(j)) {
          case SectionResponse::P: q[0] = s0[j]; break;
          case SectionResponse::MZ: q[1] = -s0[j]; q[2] = s1[j]; break;
          case SectionResponse::MY: q[3] = -s0[j]; q[4] = s1[j]; break;
          case SectionResponse::T: q[5] = s0[j]; break;
          default: break;
        }
      }
    } else {
      (void)p, (void)L, (void)step;
    }
  }
  // step: the load factors of the element loads (none without it).
  FEMORAX_HD static void recorded_force(const Params& p, const double (*xe)[NDM], const double* ue,
                                        PointArray<const double> committed, double out[12],
                                        const StepContext& step = StepContext{}) {
    CrdTransf3dGeometry g;
    geometry(p, xe, g);
    double q[6], p0[5];
    recorded_basic_force(p, g.L, step, committed, q);
    load_reactions(p, step, g.L, p0);
    crd_transf_3d_global_force(p.transf, g, ue, q, p0, out);
  }
  FEMORAX_HD static void recorded_local_force(const Params& p, const double (*xe)[NDM], const double* ue,
                                              PointArray<const double> committed, double out[12],
                                              const StepContext& step = StepContext{}) {
    (void)ue;
    CrdTransf3dGeometry g;
    geometry(p, xe, g);
    double q[6], p0[5];
    recorded_basic_force(p, g.L, step, committed, q);
    load_reactions(p, step, g.L, p0);
    beam3d::local_force(q, g.L, p0, out);
  }

  // The undamped force and tangent (no velocities).
  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const double (*xe)[NDM], const double* ue,
                                 PointArray<const double> committed, PointArray<double> trial, double* fe,
                                 double (*Ke)[NDOF]) {
    const double ve[12] = {};
    compute<WantK>(p, Rayleigh{}, xe, ue, ve, committed, trial, fe, Ke);
  }

  // The matrix-free operator (beam_common_3d.hpp): K_t = the trial kv at ue (the state updated
  // from committed into trial), K_0 = kv0, K_c = the committed kv.
  FEMORAX_HD static void operator_apply(const Params& p, const Rayleigh& damp, const OperatorCoefficients& k,
                                        const double (*xe)[NDM], const double* ue, const double* x,
                                        PointArray<const double> committed, PointArray<double> trial, bool diagonal,
                                        double* y) {
    CrdTransf3dGeometry g;
    geometry(p, xe, g);
    State s;
    double kvc[NEBD][NEBD], kv0[NEBD][NEBD];
    trial_state(damp.step, p, g, ue, committed, trial, s, kvc);
    if (k.initial || damp.betaKinit != 0.0) initial_basic_stiffness(p, g.L, kv0);
    beam3d::operator_apply(p, damp, k, g, s.Se, s.kv, kv0, kvc, x, diagonal, y);
  }

  // The stored form of the operator (see DispBeam3d): the trial Se and kv, kv0 and the committed
  // kv of one state determination; a Krylov iteration then does not run the element iteration.
  static constexpr int NTANGENT = beam3d::kStoredTangent;
  FEMORAX_HD static void store_tangent(const Params& p, const Rayleigh& damp, const double (*xe)[NDM],
                                       const double* ue, PointArray<const double> committed,
                                       PointArray<double> trial, Strided<double> T) {
    CrdTransf3dGeometry g;
    geometry(p, xe, g);
    State s;
    double kvc[NEBD][NEBD], kv0[NEBD][NEBD];
    trial_state(damp.step, p, g, ue, committed, trial, s, kvc);
    initial_basic_stiffness(p, g.L, kv0);
    beam3d::pack_tangents(s.Se, s.kv, kv0, kvc, T);
  }
  FEMORAX_HD static void operator_apply_stored(const Params& p, const Rayleigh& damp, const OperatorCoefficients& k,
                                               const double (*xe)[NDM], Strided<const double> T, const double* x,
                                               bool diagonal, double* y) {
    CrdTransf3dGeometry g;
    geometry(p, xe, g);
    double q[6], kbt[6][6], kb0[6][6], kbc[6][6];
    beam3d::unpack_tangents(T, q, kbt, kb0, kbc);
    beam3d::operator_apply(p, damp, k, g, q, kbt, kb0, kbc, x, diagonal, y);
  }

  // The mass (beam_common_3d.hpp: lumped with the rotary inertia, or consistent with cMass).
  FEMORAX_HD static void consistent_mass(const Params& p, const CrdTransf3dGeometry& g, double (*M)[12]) {
    beam3d::consistent_mass(p, g, M);
  }
  FEMORAX_HD static void mass(const Params& p, const double (*xe)[NDM], double* Me) {
    CrdTransf3dGeometry g;
    geometry(p, xe, g);
    beam3d::mass(p, g, Me);
  }
  FEMORAX_HD static void lumped_mass_dof(const Params& p, const double (*xe)[NDM], double m[NDOF]) {
    lumped_mass(p, xe, m);
  }
  FEMORAX_HD static void lumped_mass(const Params& p, const double (*xe)[NDM], double m[NDOF]) {
    CrdTransf3dGeometry g;
    geometry(p, xe, g);
    beam3d::lumped_mass(p, g, m);
  }

  // Largest omega^2 with the lumped mass and the committed basic stiffness and forces (the
  // element eigenvalue bound); extra_mass: the element's share of nodal masses (may be null).
  FEMORAX_HD static double max_omega_sq(const Params& p, const double (*xe)[NDM], PointArray<const double> committed,
                                        const double* extra_mass = nullptr) {
    CrdTransf3dGeometry g;
    geometry(p, xe, g);
    State s;
    load_state(p, g.L, committed, s);
    // A damped section stiffens the member by at most its stability multiplier. The committed kv
    // may already hold the last step's (smaller) multiplier, so this bound is on the safe side.
    const double km = section_stability_multiplier<Sec>(p.mat);
    for (int a = 0; a < NEBD; ++a)
      for (int b = 0; b < NEBD; ++b) s.kv[a][b] *= km;
    return beam3d::max_omega_sq(p, g, s.kv, s.Se, extra_mass);
  }

  FEMORAX_HD static double critical_dt(const Params& p, const Rayleigh& damp, ExplicitScheme scheme,
                                       const double (*xe)[NDM], PointArray<const double> committed,
                                       const double* extra_mass = nullptr) {
    return stable_dt(scheme, damp, max_omega_sq(p, xe, committed, extra_mass));
  }
};

}  // namespace femorax
