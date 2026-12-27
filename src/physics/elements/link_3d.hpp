#pragma once

// Link3d: springs between two nodes, up to one per local direction (three displacements, three rotations), each with a uniaxial
// law of its own: elastic, or one that slips or yields (a friction damper, a yielding damper, a bearing of constant slip force);
// docs/design.md, "Cables, links and yielding steel".
//
// After OpenSees SRC/element/twoNodeLink/TwoNodeLink.cpp (`element twoNodeLink`; Andreas Schellenberg) and, with nodes at one
// place, SRC/element/zeroLength/ZeroLength.cpp, OpenSees commit 7c26b36b711664930be16e585a7daa82d6a5a918. The axes stay as in
// the model (small rotations). FemoraX's own (docs/deviations.md, "Link"):
// - the springs sit at one point between the nodes, at the share `position` of the way from node i to node j, and each node
//   moves that point as a rigid arm: the end forces are in equilibrium in force and moment whatever the local axes are.
//   OpenSees' arms are right only for a local x axis along the nodes (its shear distances, one per transverse direction);
// - on 3-DOF nodes there is no rotation to balance the moment of a force across the line between the nodes: such a link is
//   refused when the model is read; OpenSees leaves the moment unbalanced.
//
// No mass and no damping of its own. A law's "strain" is the relative displacement or rotation, its "stress" the force or
// moment. State: kUniaxialState doubles per direction, that of an elastic spring unused.
//
// With d from node i to node j, the springs' point moves by r = u_j - u_i - (position w_i + (1 - position) w_j) x d between the
// nodes and turns by w_j - w_i. The springs give a force F and a moment M there, in the local axes one value per direction; node
// j gets F and M - (1 - position) d x F, node i gets -F and -M - position d x F.
//
// The stable step (explicit stages) is from the nodes' assembled masses (ASSEMBLED_MASS_IN_STEP): the exact largest omega^2 of
// the springs at their initial stiffness, the stiffest of every law a link takes. The masses are those of the elements around
// the link, which act on them too, so this is not a strict bound of the whole model: the explicit stage asks for a margin over
// the rest of the model (exec/explicit_analysis.cpp), and refuses a link that would shorten the step.

#include <array>
#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/common/sym_eigen.hpp"
#include "physics/contracts.hpp"
#include "physics/explicit_stability.hpp"
#include "physics/macros.hpp"
#include "physics/materials/no_material.hpp"
#include "physics/materials/uniaxial/uniaxial.hpp"
#include "physics/operators/element_operator.hpp"

namespace femorax {

inline constexpr int kLinkDirections = 6;

template <int NDF_ = 6>
struct Link3d {
  static_assert(NDF_ == 3 || NDF_ == 6, "Link3d: nodes with 3 or 6 DOFs");
  using Material = NoMaterial;
  static constexpr int NDM = 3, NNODE = 2, NEXTRA = 0, NGP = 1, NDF = NDF_, NDOF = 2 * NDF_;
  static constexpr int MAX_SPRINGS = NDF_;
  static constexpr std::array<int, NNODE> NODE_NDF = {NDF_, NDF_};
  static constexpr int POINT_STATE = MAX_SPRINGS * kUniaxialState;
  static constexpr int NSTATE = NGP * POINT_STATE;
  static constexpr MassType MASS = MassType::Lumped;
  static constexpr bool EXPLICIT = true;
  static constexpr bool GEOMETRY_CACHEABLE = false;
  static constexpr MaterialKind MATERIAL_KIND = MaterialKind::None;
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::SymmetricPositiveSemidefinite;
  static constexpr bool ASSEMBLED_MASS_IN_STEP = true;

  static constexpr int kNone = -1;  // the type of a direction without a spring

  struct Params {
    double T[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};  // the local axes x, y, z in rows
    double position = 0.5;                               // the springs' place from node i (0) to node j (1)
    // The law of each direction, 0-2: displacement along x, y, z; 3-5: rotation about them.
    UniaxialParams law[MAX_SPRINGS] = {};
    FEMORAX_HD Params() {
      for (int s = 0; s < MAX_SPRINGS; ++s) law[s].type = kNone;
    }
  };

  // The springs' elongations from the nodes' motion u.
  FEMORAX_HD static void elongations(const Params& p, const double (*xe)[NDM], const double* u, double e[MAX_SPRINGS]) {
    double r[3], w[3];
    for (int i = 0; i < 3; ++i) r[i] = u[NDF + i] - u[i];
    if constexpr (NDF == 6) {
      double d[3], a[3];
      for (int i = 0; i < 3; ++i) {
        d[i] = xe[1][i] - xe[0][i];
        a[i] = p.position * u[3 + i] + (1.0 - p.position) * u[NDF + 3 + i];
        w[i] = u[NDF + 3 + i] - u[3 + i];
      }
      r[0] -= a[1] * d[2] - a[2] * d[1];
      r[1] -= a[2] * d[0] - a[0] * d[2];
      r[2] -= a[0] * d[1] - a[1] * d[0];
    }
    for (int s = 0; s < 3; ++s) {
      e[s] = p.T[s][0] * r[0] + p.T[s][1] * r[1] + p.T[s][2] * r[2];
      if constexpr (NDF == 6) e[3 + s] = p.T[s][0] * w[0] + p.T[s][1] * w[1] + p.T[s][2] * w[2];
    }
    (void)xe, (void)w;
  }
  // The nodes' forces from the springs' q.
  FEMORAX_HD static void forces(const Params& p, const double (*xe)[NDM], const double q[MAX_SPRINGS], double* f) {
    double F[3];
    for (int i = 0; i < 3; ++i) {
      F[i] = p.T[0][i] * q[0] + p.T[1][i] * q[1] + p.T[2][i] * q[2];
      f[i] = -F[i];
      f[NDF + i] = F[i];
    }
    if constexpr (NDF == 6) {
      double d[3];
      for (int i = 0; i < 3; ++i) d[i] = xe[1][i] - xe[0][i];
      const double c[3] = {d[1] * F[2] - d[2] * F[1], d[2] * F[0] - d[0] * F[2], d[0] * F[1] - d[1] * F[0]};
      for (int i = 0; i < 3; ++i) {
        const double M = p.T[0][i] * q[3] + p.T[1][i] * q[4] + p.T[2][i] * q[5];
        f[3 + i] = -M - p.position * c[i];
        f[NDF + 3 + i] = M - (1.0 - p.position) * c[i];
      }
    }
    (void)xe;
  }
  // b[k]: the elongation of spring s from the element's DOF k (for matrices).
  FEMORAX_HD static void row(const Params& p, const double (*xe)[NDM], int s, double b[NDOF]) {
    double q[MAX_SPRINGS] = {};
    q[s] = 1.0;
    forces(p, xe, q, b);
  }

  FEMORAX_HD static Strided<const double> spring(PointArray<const double> a, int s) {
    const auto v = a.point(0);
    return {v.base + static_cast<std::ptrdiff_t>(s) * kUniaxialState * v.stride, v.stride};
  }
  FEMORAX_HD static Strided<double> spring(PointArray<double> a, int s) {
    const auto v = a.point(0);
    return {v.base + static_cast<std::ptrdiff_t>(s) * kUniaxialState * v.stride, v.stride};
  }
  // One spring's force and stiffness: the laws a link takes (io/support.cpp, check_links), none in a direction without a spring.
  FEMORAX_HD static void law_update(const UniaxialParams& u, Strided<const double> committed, Strided<double> trial, double e,
                                    double& q, double& k) {
    switch (u.type) {
      case static_cast<int>(UniaxialType::Elastic):
        k = u.v[0];
        q = k * e;
        break;
      case static_cast<int>(UniaxialType::ElasticPP):
        ElasticPP::update(ElasticPP::unpack(u.v), committed, trial, e, q, k);
        break;
      case static_cast<int>(UniaxialType::Steel01):
        Steel01::update(Steel01::unpack(u.v), committed, trial, e, q, k);
        break;
      case static_cast<int>(UniaxialType::Steel02):
        Steel02::update(Steel02::unpack(u.v), committed, trial, e, q, k);
        break;
      case static_cast<int>(UniaxialType::Hardening):
        Hardening::update(Hardening::unpack(u.v), committed, trial, e, q, k);
        break;
      default:
        q = k = 0.0;
    }
  }
  FEMORAX_HD static double law_initial_tangent(const UniaxialParams& u) {
    return u.type == kNone ? 0.0 : uniaxial_initial_tangent(u);
  }
  FEMORAX_HD static void springs(const Params& p, const double (*xe)[NDM], const double* ue, PointArray<const double> committed,
                                 PointArray<double> trial, double q[MAX_SPRINGS], double k[MAX_SPRINGS]) {
    double e[MAX_SPRINGS];
    elongations(p, xe, ue, e);
    for (int s = 0; s < MAX_SPRINGS; ++s) law_update(p.law[s], spring(committed, s), spring(trial, s), e[s], q[s], k[s]);
  }

  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const Rayleigh&, const double (*xe)[NDM], const double* ue, const double*,
                                 PointArray<const double> committed, PointArray<double> trial, double* fe,
                                 double (*Ke)[NDOF]) {
    double q[MAX_SPRINGS], k[MAX_SPRINGS];
    springs(p, xe, ue, committed, trial, q, k);
    forces(p, xe, q, fe);
    if constexpr (WantK) {
      for (int i = 0; i < NDOF; ++i)
        for (int j = 0; j < NDOF; ++j) Ke[i][j] = 0.0;
      for (int s = 0; s < MAX_SPRINGS; ++s) {
        double b[NDOF];
        row(p, xe, s, b);
        for (int i = 0; i < NDOF; ++i)
          for (int j = 0; j < NDOF; ++j) Ke[i][j] += b[i] * k[s] * b[j];
      }
    }
  }

  // y = cK (K_t or, with k.initial, K_0) x; no mass or damping term. The springs' stiffnesses are given.
  FEMORAX_HD static void operator_from(const Params& p, const OperatorCoefficients& k, const double (*xe)[NDM], const double* ks,
                                       const double* x, bool diagonal, double* y) {
    if (diagonal) {
      for (int a = 0; a < NDOF; ++a) y[a] = 0.0;
      for (int s = 0; s < MAX_SPRINGS; ++s) {
        double b[NDOF];
        row(p, xe, s, b);
        for (int a = 0; a < NDOF; ++a) y[a] += k.stiffness * ks[s] * b[a] * b[a];
      }
    } else {
      double q[MAX_SPRINGS];
      elongations(p, xe, x, q);
      for (int s = 0; s < MAX_SPRINGS; ++s) q[s] *= k.stiffness * ks[s];
      forces(p, xe, q, y);
    }
  }
  FEMORAX_HD static void operator_apply(const Params& p, const Rayleigh&, const OperatorCoefficients& k, const double (*xe)[NDM],
                                        const double* ue, const double* x, PointArray<const double> committed,
                                        PointArray<double> trial, bool diagonal, double* y) {
    double ks[MAX_SPRINGS], q[MAX_SPRINGS];
    if (k.initial) {
      for (int s = 0; s < MAX_SPRINGS; ++s) ks[s] = law_initial_tangent(p.law[s]);
    } else {
      springs(p, xe, ue, committed, trial, q, ks);
    }
    operator_from(p, k, xe, ks, x, diagonal, y);
  }
  // The stored form (TangentSource::Stored): the springs' current and initial stiffnesses.
  static constexpr int NTANGENT = 2 * MAX_SPRINGS;
  FEMORAX_HD static void store_tangent(const Params& p, const Rayleigh&, const double (*xe)[NDM], const double* ue,
                                       PointArray<const double> committed, PointArray<double> trial, Strided<double> T) {
    double q[MAX_SPRINGS], ks[MAX_SPRINGS];
    springs(p, xe, ue, committed, trial, q, ks);
    for (int s = 0; s < MAX_SPRINGS; ++s) {
      T[s] = ks[s];
      T[MAX_SPRINGS + s] = law_initial_tangent(p.law[s]);
    }
  }
  FEMORAX_HD static void operator_apply_stored(const Params& p, const Rayleigh&, const OperatorCoefficients& k,
                                               const double (*xe)[NDM], Strided<const double> T, const double* x, bool diagonal,
                                               double* y) {
    double ks[MAX_SPRINGS];
    for (int s = 0; s < MAX_SPRINGS; ++s) ks[s] = T[(k.initial ? MAX_SPRINGS : 0) + s];
    operator_from(p, k, xe, ks, x, diagonal, y);
  }

  FEMORAX_HD static void lumped_mass_dof(const Params&, const double (*)[NDM], double m[NDOF]) {
    for (int i = 0; i < NDOF; ++i) m[i] = 0.0;
  }
  FEMORAX_HD static void lumped_mass(const Params& p, const double (*xe)[NDM], double m[NDOF]) { lumped_mass_dof(p, xe, m); }
  FEMORAX_HD static void mass(const Params&, const double (*)[NDM], double* Me) {
    for (int i = 0; i < NDOF * NDOF; ++i) Me[i] = 0.0;
  }

  // The largest omega^2 of K_0 phi = omega^2 M phi with M the nodes' masses (NDOF values; a DOF without mass is held fixed):
  // the largest eigenvalue of S_ab = sqrt(k_a k_b) sum_k b_ak b_bk / m_k, one row and column per spring.
  FEMORAX_HD static double max_omega_sq(const Params& p, const double (*xe)[NDM], PointArray<const double>,
                                        const double* mass = nullptr) {
    if (!mass) return 0.0;
    double b[MAX_SPRINGS][NDOF], S[MAX_SPRINGS][MAX_SPRINGS] = {};
    for (int s = 0; s < MAX_SPRINGS; ++s) {
      const double root = std::sqrt(law_initial_tangent(p.law[s]));
      row(p, xe, s, b[s]);
      for (int k = 0; k < NDOF; ++k) b[s][k] = mass[k] > 0.0 ? b[s][k] * root / std::sqrt(mass[k]) : 0.0;
    }
    for (int i = 0; i < MAX_SPRINGS; ++i)
      for (int j = 0; j <= i; ++j)
        for (int k = 0; k < NDOF; ++k) S[i][j] += b[i][k] * b[j][k];
    return max_eigenvalue_symmetric(S);
  }
  FEMORAX_HD static double critical_dt(const Params& p, const Rayleigh&, ExplicitScheme scheme, const double (*xe)[NDM],
                                       PointArray<const double> committed, const double* mass = nullptr) {
    return stable_dt(scheme, Rayleigh{}, max_omega_sq(p, xe, committed, mass));
  }

  // What a recorder reads, 12 values as a beam: the end forces and moments in global axes, and in the link's local axes.
  FEMORAX_HD static void recorded_force(const Params& p, const double (*xe)[NDM], const double* ue,
                                        PointArray<const double> committed, double out[12],
                                        const StepContext& = StepContext{}) {
    double e[MAX_SPRINGS], q[MAX_SPRINGS], f[NDOF];
    elongations(p, xe, ue, e);
    for (int s = 0; s < MAX_SPRINGS; ++s) {
      double k, scratch[kUniaxialState];
      law_update(p.law[s], spring(committed, s), Strided<double>{scratch, 1}, e[s], q[s], k);
    }
    forces(p, xe, q, f);
    for (int i = 0; i < 12; ++i) out[i] = i % 6 < NDF ? f[i / 6 * NDF + i % 6] : 0.0;
  }
  FEMORAX_HD static void recorded_local_force(const Params& p, const double (*xe)[NDM], const double* ue,
                                              PointArray<const double> committed, double out[12],
                                              const StepContext& = StepContext{}) {
    double f[12];
    recorded_force(p, xe, ue, committed, f);
    for (int block = 0; block < 4; ++block)
      for (int i = 0; i < 3; ++i) {
        double v = 0.0;
        for (int j = 0; j < 3; ++j) v += p.T[i][j] * f[3 * block + j];
        out[3 * block + i] = v;
      }
  }
};

}  // namespace femorax
