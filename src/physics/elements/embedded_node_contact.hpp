#pragma once

// Port of OpenSees' EmbeddedNodeContact (pull request #1828, amnp95/OpenSees branch EmbeddedNodeContact,
// commit 326aaf6: SRC/element/CEqElement/EmbeddedNodeContact.{h,cpp}; Amin Pakzad, after
// ASDEmbeddedNodeElement (Petracca, Camata) and ZeroLengthContactASDimplex (Akan, Petracca, Camata,
// Spacone, Lai 2020)). The 3D form with 3-DOF nodes: an embedded node (Cnode) and the four corners of
// the host tetrahedron it lies in. The node sticks to, slides on, or separates from the material point
// of the tetrahedron where it lies, through a penalty Mohr-Coulomb law (Kn compression only, Kt, mu),
// integrated implicitly (a numerical tangent) or with IMPL-EX. No mass, no damping (OpenSees' getDamp
// and getResistingForceIncInertia add none). Names follow the OpenSees source.
//
// Deliberate differences (docs/deviations.md, "EmbeddedNodeContact"):
// - OpenSees runs IMPL-EX's implicit correction in commitState(). FemoraX commits by swapping state
//   buffers, so the update computes it (from the committed state and the same strain, as commitState
//   does) and writes the corrected state as the trial state: the same committed state, no commit hook.
// - The initial gap: OpenSees subtracts the nodes' displacements when the element is created; FemoraX
//   gives an element activated later its displacements from the activation on (stress-free activation),
//   so the gap here is the geometric one.
// - The stable step: the penalty acts on the masses of the bricks around it, so the bound takes the
//   nodes' assembled lumped masses (ASSEMBLED_MASS_IN_STEP); not a strict element bound.

#include <array>
#include <cmath>
#include <limits>

#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/explicit_stability.hpp"
#include "physics/macros.hpp"
#include "physics/materials/no_material.hpp"
#include "physics/operators/element_operator.hpp"

namespace femorax {

struct EmbeddedNodeContact {
  using Material = NoMaterial;
  static constexpr int NDM = 3, NNODE = 5, NEXTRA = 0, NGP = 1, NDOF = 15;
  static constexpr std::array<int, NNODE> NODE_NDF = {3, 3, 3, 3, 3};
  // The committed contact state (one point), OpenSees' StateVariables: eps_commit (3), shear_commit (2),
  // xs_commit, rs_commit, rs_commit_old, cres_commit, cres_commit_old and 1 - PC_commit (so that a
  // fresh state of zeros is OpenSees' initial state, PC = 1).
  enum : int { EPS = 0, SHEAR = 3, XS = 5, RS = 6, RS_OLD = 7, CRES = 8, CRES_OLD = 9, OPEN = 10 };
  static constexpr int POINT_STATE = 11;
  static constexpr int NSTATE = NGP * POINT_STATE;
  static constexpr MassType MASS = MassType::Lumped;
  static constexpr bool EXPLICIT = true;
  static constexpr bool GEOMETRY_CACHEABLE = false;
  static constexpr MaterialKind MATERIAL_KIND = MaterialKind::None;
  // The implicit law's numerical tangent need not be symmetric.
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::General;
  // No mass of its own: the stable step is from its nodes' assembled lumped masses.
  static constexpr bool ASSEMBLED_MASS_IN_STEP = true;

  struct Params {
    double Kn = 0.0, Kt = 0.0, mu = 0.0;
    int use_implex = 0;                       // -intType 1
    double orient[3] = {1.0, 0.0, 0.0};       // the contact normal, host towards Cnode, normalized
  };

  // The geometry: the host's shape functions at Cnode (m_N), the local frame (m_T: rows normal,
  // tangent 1, tangent 2) and the local initial gap T * gap0.
  struct Geometry {
    double N[4];
    double T[3][3];
    double Tgap0[3];
  };

  // OpenSees' computeShapeFunctions (3D): X_C = X_1 + J xi, J = [X_2 - X_1, X_3 - X_1, X_4 - X_1],
  // N = [1 - sum(xi), xi]. J xi = D by Gaussian elimination with partial pivoting (LAPACK's dgesv).
  // Returns false for a degenerate tetrahedron (OpenSees' relative tolerance on det J).
  FEMORAX_HD static bool shape_functions(const double (*xe)[NDM], double N[4]) {
    double J[3][3], D[3];
    for (int k = 0; k < 3; ++k)
      for (int j = 0; j < 3; ++j) J[j][k] = xe[k + 2][j] - xe[1][j];
    for (int j = 0; j < 3; ++j) D[j] = xe[0][j] - xe[1][j];
    const double detJ = J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
                        J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]);
    double scale = 0.0;
    for (int j = 0; j < 3; ++j)
      for (int k = 0; k < 3; ++k) scale = std::fmax(scale, std::fabs(J[j][k]));
    if (scale <= 0.0 || std::fabs(detJ) <= 1.0e-12 * scale * scale * scale) return false;
    // LU with partial pivoting, the multipliers by the pivot's reciprocal (dgetf2), then the solve.
    int piv[3] = {0, 1, 2};
    for (int c = 0; c < 3; ++c) {
      int p = c;
      for (int r = c + 1; r < 3; ++r)
        if (std::fabs(J[r][c]) > std::fabs(J[p][c])) p = r;
      if (J[p][c] == 0.0) return false;
      if (p != c) {
        for (int k = 0; k < 3; ++k) {
          const double t = J[c][k];
          J[c][k] = J[p][k];
          J[p][k] = t;
        }
        const int t = piv[c];
        piv[c] = piv[p];
        piv[p] = t;
      }
      const double r = 1.0 / J[c][c];
      for (int i = c + 1; i < 3; ++i) J[i][c] *= r;
      for (int i = c + 1; i < 3; ++i)
        for (int k = c + 1; k < 3; ++k) J[i][k] -= J[i][c] * J[c][k];
    }
    double y[3];
    for (int i = 0; i < 3; ++i) {
      y[i] = D[piv[i]];
      for (int k = 0; k < i; ++k) y[i] -= J[i][k] * y[k];
    }
    double xi[3];
    for (int i = 2; i >= 0; --i) {
      xi[i] = y[i];
      for (int k = i + 1; k < 3; ++k) xi[i] -= J[i][k] * xi[k];
      xi[i] /= J[i][i];
    }
    double sum = 0.0;
    for (int j = 0; j < 3; ++j) {
      N[j + 1] = xi[j];
      sum += xi[j];
    }
    N[0] = 1.0 - sum;
    return true;
  }

  // OpenSees' computeRotationMatrix: row 0 the normal, rows 1 and 2 the tangents.
  FEMORAX_HD static void rotation(const double orient[3], double T[3][3]) {
    const auto cross = [](const double a[3], const double b[3], double c[3]) {
      c[0] = a[1] * b[2] - a[2] * b[1];
      c[1] = a[2] * b[0] - a[0] * b[2];
      c[2] = a[0] * b[1] - a[1] * b[0];
    };
    const auto normalize = [](double v[3]) {
      double length = 0.0;
      for (int i = 0; i < 3; ++i) length += v[i] * v[i];
      length = std::sqrt(length);
      if (length == 0.0) return;
      length = 1.0 / length;
      for (int i = 0; i < 3; ++i) v[i] *= length;
    };
    const double gY[3] = {0.0, 1.0, 0.0}, gZ[3] = {0.0, 0.0, 1.0};
    double rY[3], rZ[3];
    const double dotY = orient[0] * gY[0] + orient[1] * gY[1] + orient[2] * gY[2];
    if (std::fabs(dotY) < 0.99) {
      cross(orient, gY, rZ);
      normalize(rZ);
      cross(rZ, orient, rY);
      normalize(rY);
    } else {
      cross(orient, gZ, rY);
      normalize(rY);
      cross(rY, orient, rZ);
      normalize(rZ);
    }
    for (int j = 0; j < 3; ++j) {
      T[0][j] = orient[j];
      T[1][j] = rY[j];
      T[2][j] = rZ[j];
    }
  }

  FEMORAX_HD static void geometry(const Params& p, const double (*xe)[NDM], Geometry& g) {
    if (!shape_functions(xe, g.N))
      for (int i = 0; i < 4; ++i) g.N[i] = 0.25;  // refused by the reader; never reached in a valid model
    rotation(p.orient, g.T);
    // gap0 = X_C - sum_i N_i X_Ri (the displacements are relative to the activation), then T gap0.
    double gap0[3];
    for (int j = 0; j < 3; ++j) gap0[j] = xe[0][j];
    for (int i = 1; i < NNODE; ++i)
      for (int j = 0; j < 3; ++j) gap0[j] -= g.N[i - 1] * xe[i][j];
    for (int r = 0; r < 3; ++r) {
      double v = 0.0;
      for (int j = 0; j < 3; ++j) v += g.T[r][j] * gap0[j];
      g.Tgap0[r] = v;
    }
  }

  // B(r, k): the local contact strain of the element's DOF k, factor * T(r, j) with factor 1 for Cnode
  // and -N_i for host node i (OpenSees' computeBMatrix).
  FEMORAX_HD static double B(const Geometry& g, int r, int k) {
    const int node = k / 3, j = k % 3;
    const double factor = node == 0 ? 1.0 : -g.N[node - 1];
    return factor * g.T[r][j];
  }

  // OpenSees' computeStrain: eps = B U + T gap0.
  FEMORAX_HD static void strain(const Geometry& g, const double* ue, double eps[3]) {
    for (int r = 0; r < 3; ++r) eps[r] = 0.0;
    for (int k = 0; k < NDOF; ++k) {
      const double tmp = ue[k];
      for (int r = 0; r < 3; ++r) eps[r] += B(g, r, k) * tmp;
    }
    for (int r = 0; r < 3; ++r) eps[r] += g.Tgap0[r];
  }

  // The trial contact state while it is computed: OpenSees' sv members.
  struct Trial {
    double shear[2];
    double xs, rs, cres, PC;
    double sig[3];
    double C[3][3];
  };

  // OpenSees' updateInternal(do_implex, do_tangent), from the committed state cs and the strain eps.
  FEMORAX_HD static void update_internal(const Params& p, Strided<const double> cs, const double eps[3], bool do_implex,
                                         bool do_tangent, Trial& sv) {
    const double m_Kn = p.Kn, m_Kt = p.Kt, m_mu = p.mu;
    const bool m_use_implex = p.use_implex != 0;
    const double rs_commit = cs[RS], rs_commit_old = cs[RS_OLD], cres_commit = cs[CRES], cres_commit_old = cs[CRES_OLD];
    const double PC_commit = 1.0 - cs[OPEN];
    sv.rs = rs_commit;
    sv.xs = cs[XS];
    sv.shear[0] = cs[SHEAR];
    sv.shear[1] = cs[SHEAR + 1];
    sv.cres = cres_commit;

    // As in the parent element, the IMPL-EX extrapolation uses a unit time factor.
    const double time_factor = 1.0;

    // Elastic trial.
    const double SN = m_Kn * eps[0];
    const double T1 = sv.shear[0] + m_Kt * (eps[1] - cs[EPS + 1]);
    const double T2 = sv.shear[1] + m_Kt * (eps[2] - cs[EPS + 2]);
    const double SS = std::sqrt(T1 * T1 + T2 * T2);

    // Residual shear strength.
    if (do_implex && m_use_implex) {
      sv.cres = std::fmax(0.0, cres_commit + time_factor * (cres_commit - cres_commit_old));
    } else {
      if (SN < 0.0)
        sv.cres = -m_mu * SN;
      else {
        if (!m_use_implex && eps[0] < 1.0e-6) sv.cres = 1.0e-10;
      }
    }

    // Shear stress in total stress space.
    const double SS_bar = SS + sv.xs * m_Kt;

    // Equivalent shear stress exceeding cres.
    if (do_implex && m_use_implex) {
      sv.rs = rs_commit + time_factor * (rs_commit - rs_commit_old);
    } else {
      const double rs_trial = SS_bar - sv.cres;
      sv.rs = std::fmax(sv.rs, rs_trial);
    }

    // Plastic multiplier and apparent damage.
    const double equivalent_total_strain = sv.rs / m_Kt;
    const double rs_effective = (equivalent_total_strain - sv.xs) * m_Kt + sv.cres;
    sv.xs = equivalent_total_strain;
    double damage = 0.0;
    if (sv.xs > std::numeric_limits<double>::epsilon()) {
      damage = 1.0;
      if (rs_effective > std::numeric_limits<double>::epsilon()) damage = 1.0 - sv.cres / rs_effective;
    }

    // Compressive projector.
    if (do_implex && m_use_implex)
      sv.PC = PC_commit;
    else
      sv.PC = SN <= 0.0 ? 1.0 : 0.0;
    const double SC = sv.PC * SN;

    // Effective shear.
    sv.shear[0] = (1.0 - damage) * T1;
    sv.shear[1] = (1.0 - damage) * T2;

    // Nominal stress (force).
    sv.sig[0] = SC;
    sv.sig[1] = sv.shear[0];
    sv.sig[2] = sv.shear[1];

    // Tangent (IMPL-EX: symmetric, step-wise linear); the implicit tangent is numerical (update).
    if (do_tangent) {
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) sv.C[i][j] = 0.0;
      sv.C[0][0] = sv.PC * m_Kn;
      sv.C[1][1] = sv.C[2][2] = (1.0 - damage) * m_Kt;
    }
  }

  // OpenSees' update(): the force's local values sig and the tangent C at the strain eps; the trial
  // state ts is what commitState() would commit (for IMPL-EX after its implicit correction).
  FEMORAX_HD static void update(const Params& p, Strided<const double> cs, Strided<double> ts, const double eps[3],
                                double sig[3], double C[3][3]) {
    Trial sv{};
    if (p.use_implex) {
      update_internal(p, cs, eps, true, true, sv);
      for (int i = 0; i < 3; ++i) {
        sig[i] = sv.sig[i];
        for (int j = 0; j < 3; ++j) C[i][j] = sv.C[i][j];
      }
      // commitState's implicit correction step, at the same strain.
      update_internal(p, cs, eps, false, false, sv);
    } else {
      // Implicit: the numerical tangent (the same choice as ZeroLengthContactASDimplex).
      constexpr double pert = 1.0e-9;
      double e[3] = {eps[0], eps[1], eps[2]};
      for (int j = 0; j < 3; ++j) {
        e[j] = eps[j] + pert;
        update_internal(p, cs, e, true, false, sv);
        double plus[3] = {sv.sig[0], sv.sig[1], sv.sig[2]};
        e[j] = eps[j] - pert;
        update_internal(p, cs, e, true, false, sv);
        for (int i = 0; i < 3; ++i) C[i][j] = (plus[i] - sv.sig[i]) / 2.0 / pert;
        e[j] = eps[j];
      }
      update_internal(p, cs, eps, true, false, sv);
      for (int i = 0; i < 3; ++i) sig[i] = sv.sig[i];
    }
    // The committed values after commitState(): eps, shear, xs, rs (rs_commit_old <- rs_commit), cres
    // (cres_commit_old <- cres_commit) and PC.
    for (int i = 0; i < 3; ++i) ts[EPS + i] = eps[i];
    ts[SHEAR] = sv.shear[0];
    ts[SHEAR + 1] = sv.shear[1];
    ts[XS] = sv.xs;
    ts[RS_OLD] = cs[RS];
    ts[RS] = sv.rs;
    ts[CRES_OLD] = cs[CRES];
    ts[CRES] = sv.cres;
    ts[OPEN] = 1.0 - sv.PC;
  }

  // The force B^T sig (OpenSees' getResistingForce; no inertia or damping). WantK: B^T C B.
  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const Rayleigh&, const double (*xe)[NDM], const double* ue, const double*,
                                 PointArray<const double> committed, PointArray<double> trial, double* fe, double (*Ke)[NDOF]) {
    Geometry g;
    geometry(p, xe, g);
    double eps[3], sig[3], C[3][3];
    strain(g, ue, eps);
    update(p, committed.point(0), trial.point(0), eps, sig, C);
    for (int k = 0; k < NDOF; ++k) {
      double sum = 0.0;
      for (int r = 0; r < 3; ++r) sum += B(g, r, k) * sig[r];
      fe[k] = sum;
    }
    if constexpr (WantK) {
      for (int a = 0; a < NDOF; ++a)
        for (int b = 0; b < NDOF; ++b) {
          double v = 0.0;
          for (int r = 0; r < 3; ++r)
            for (int s = 0; s < 3; ++s) v += B(g, r, a) * C[r][s] * B(g, s, b);
          Ke[a][b] = v;
        }
    }
  }

  // OpenSees' getInitialStiff: diag(Kn, Kt, Kt) in the local frame when the initial normal gap is
  // closed (T gap0 normal <= 1e-10), zero otherwise.
  FEMORAX_HD static void initial_C(const Params& p, const Geometry& g, double C0[3][3]) {
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) C0[i][j] = 0.0;
    if (g.Tgap0[0] <= 1.0e-10) {
      C0[0][0] = p.Kn;
      C0[1][1] = C0[2][2] = p.Kt;
    }
  }

  // y = cK K x with K the tangent B^T C B at ue (or, with k.initial, the initial stiffness); no mass or
  // damping term. With diagonal, y[a] is the operator's diagonal entry a.
  FEMORAX_HD static void operator_apply(const Params& p, const Rayleigh&, const OperatorCoefficients& k, const double (*xe)[NDM],
                                        const double* ue, const double* x, PointArray<const double> committed,
                                        PointArray<double> trial, bool diagonal, double* y) {
    Geometry g;
    geometry(p, xe, g);
    double C[3][3];
    if (k.initial) {
      initial_C(p, g, C);
    } else {
      double eps[3], sig[3];
      strain(g, ue, eps);
      update(p, committed.point(0), trial.point(0), eps, sig, C);
    }
    if (diagonal) {
      for (int a = 0; a < NDOF; ++a) {
        double v = 0.0;
        for (int r = 0; r < 3; ++r)
          for (int s = 0; s < 3; ++s) v += B(g, r, a) * C[r][s] * B(g, s, a);
        y[a] = k.stiffness * v;
      }
      return;
    }
    double bx[3] = {0.0, 0.0, 0.0}, cbx[3];
    for (int b = 0; b < NDOF; ++b)
      for (int r = 0; r < 3; ++r) bx[r] += B(g, r, b) * x[b];
    for (int r = 0; r < 3; ++r) {
      cbx[r] = 0.0;
      for (int s = 0; s < 3; ++s) cbx[r] += C[r][s] * bx[s];
    }
    for (int a = 0; a < NDOF; ++a) {
      double v = 0.0;
      for (int r = 0; r < 3; ++r) v += B(g, r, a) * cbx[r];
      y[a] = k.stiffness * v;
    }
  }

  FEMORAX_HD static void lumped_mass_dof(const Params&, const double (*)[NDM], double m[NDOF]) {
    for (int i = 0; i < NDOF; ++i) m[i] = 0.0;
  }
  FEMORAX_HD static void lumped_mass(const Params& p, const double (*xe)[NDM], double m[NDOF]) { lumped_mass_dof(p, xe, m); }
  FEMORAX_HD static void mass(const Params&, const double (*)[NDM], double* Me) {
    for (int i = 0; i < NDOF; ++i) Me[i] = 0.0;
  }

  // The largest omega^2 of K phi = omega^2 M phi with K = B^T diag(Kn, Kt, Kt) B (the stiffest
  // response) and M the nodes' masses (mass, NDOF values; 0 for a fixed DOF, which is left out). B's
  // rows are w (x) t_r with w = [1, -N_1, ..., -N_4] and the frame rows t_r orthonormal, so with
  // equal masses on a node's DOFs omega^2 = max(Kn, Kt) sum_i w_i^2 / m_i exactly; a node's smallest
  // mass makes it a bound otherwise.
  FEMORAX_HD static double max_omega_sq(const Params& p, const double (*xe)[NDM], PointArray<const double>,
                                        const double* mass = nullptr) {
    if (!mass) return 0.0;
    double N[4];
    if (!shape_functions(xe, N)) return 0.0;
    double sum = 0.0;
    for (int i = 0; i < NNODE; ++i) {
      const double w = i == 0 ? 1.0 : -N[i - 1];
      double m = 0.0;  // the node's smallest mass over its free DOFs, 0 when every DOF is fixed
      for (int d = 0; d < 3; ++d) {
        const double md = mass[3 * i + d];
        if (md > 0.0 && (m == 0.0 || md < m)) m = md;
      }
      if (m > 0.0) sum += w * w / m;
    }
    return std::fmax(p.Kn, p.Kt) * sum;
  }
  FEMORAX_HD static double critical_dt(const Params& p, const Rayleigh&, ExplicitScheme scheme, const double (*xe)[NDM],
                                       PointArray<const double> committed, const double* mass = nullptr) {
    return stable_dt(scheme, Rayleigh{}, max_omega_sq(p, xe, committed, mass));
  }

  // The local contact force (N, T1, T2) of a committed state at ue: OpenSees' localForce response.
  FEMORAX_HD static void local_force(const Params& p, const double (*xe)[NDM], const double* ue, Strided<const double> cs,
                                     double sig[3]) {
    Geometry g;
    geometry(p, xe, g);
    double eps[3], C[3][3], scratch[POINT_STATE];
    strain(g, ue, eps);
    update(p, cs, Strided<double>{scratch, 1}, eps, sig, C);
  }
};

}  // namespace femorax
