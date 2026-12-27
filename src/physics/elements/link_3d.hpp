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
// moment. State: kUniaxialState doubles per direction, in the order of the list of directions.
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

  struct Params {
    double T[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};  // the local axes x, y, z in rows
    double position = 0.5;                               // the springs' place from node i (0) to node j (1)
    int springs = 0;
    int direction[MAX_SPRINGS] = {};  // 0-2: displacement along x, y, z; 3-5: rotation about them
    UniaxialParams law[MAX_SPRINGS] = {};
  };

  // b[s][k]: the elongation of spring s from the element's DOF k.
  struct Kinematics {
    double b[MAX_SPRINGS][NDOF];
  };
  FEMORAX_HD static void kinematics(const Params& p, const double (*xe)[NDM], Kinematics& g) {
    for (int s = 0; s < MAX_SPRINGS; ++s)
      for (int k = 0; k < NDOF; ++k) g.b[s][k] = 0.0;
    for (int s = 0; s < p.springs; ++s) {
      const double* t = p.T[p.direction[s] % 3];
      if (p.direction[s] < 3) {
        for (int i = 0; i < 3; ++i) {
          g.b[s][i] = -t[i];
          g.b[s][NDF + i] = t[i];
        }
        if constexpr (NDF == 6) {
          // A rotation w of a node moves the end of its arm r by w x r: along t by w . (r x t).
          double d[3], c[3];
          for (int i = 0; i < 3; ++i) d[i] = xe[1][i] - xe[0][i];
          c[0] = d[1] * t[2] - d[2] * t[1];
          c[1] = d[2] * t[0] - d[0] * t[2];
          c[2] = d[0] * t[1] - d[1] * t[0];
          for (int i = 0; i < 3; ++i) {
            g.b[s][3 + i] = -p.position * c[i];              // the arm of node i: position d
            g.b[s][NDF + 3 + i] = -(1.0 - p.position) * c[i];  // of node j: -(1 - position) d
          }
        }
      } else if constexpr (NDF == 6) {
        for (int i = 0; i < 3; ++i) {
          g.b[s][3 + i] = -t[i];
          g.b[s][NDF + 3 + i] = t[i];
        }
      }
    }
  }
  FEMORAX_HD static double elongation(const Kinematics& g, int s, const double* u) {
    double e = 0.0;
    for (int k = 0; k < NDOF; ++k) e += g.b[s][k] * u[k];
    return e;
  }
  FEMORAX_HD static Strided<const double> spring(PointArray<const double> a, int s) {
    const auto v = a.point(0);
    return {v.base + static_cast<std::ptrdiff_t>(s) * kUniaxialState * v.stride, v.stride};
  }
  FEMORAX_HD static Strided<double> spring(PointArray<double> a, int s) {
    const auto v = a.point(0);
    return {v.base + static_cast<std::ptrdiff_t>(s) * kUniaxialState * v.stride, v.stride};
  }

  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const Rayleigh&, const double (*xe)[NDM], const double* ue, const double*,
                                 PointArray<const double> committed, PointArray<double> trial, double* fe,
                                 double (*Ke)[NDOF]) {
    for (int i = 0; i < NDOF; ++i) fe[i] = 0.0;
    if constexpr (WantK)
      for (int i = 0; i < NDOF; ++i)
        for (int j = 0; j < NDOF; ++j) Ke[i][j] = 0.0;
    Kinematics g;
    kinematics(p, xe, g);
    for (int s = 0; s < p.springs; ++s) {
      double q, k;
      uniaxial_update(p.law[s], spring(committed, s), spring(trial, s), elongation(g, s, ue), q, k);
      for (int i = 0; i < NDOF; ++i) fe[i] += g.b[s][i] * q;
      if constexpr (WantK)
        for (int i = 0; i < NDOF; ++i)
          for (int j = 0; j < NDOF; ++j) Ke[i][j] += g.b[s][i] * k * g.b[s][j];
    }
  }

  // y = cK (K_t or, with k.initial, K_0) x; no mass or damping term. The springs' stiffnesses are given.
  FEMORAX_HD static void operator_from(const Params& p, const OperatorCoefficients& k, const double (*xe)[NDM], const double* ks,
                                       const double* x, bool diagonal, double* y) {
    for (int a = 0; a < NDOF; ++a) y[a] = 0.0;
    Kinematics g;
    kinematics(p, xe, g);
    for (int s = 0; s < p.springs; ++s) {
      const double c = k.stiffness * ks[s];
      if (diagonal) {
        for (int a = 0; a < NDOF; ++a) y[a] += c * g.b[s][a] * g.b[s][a];
      } else {
        const double q = c * elongation(g, s, x);
        for (int a = 0; a < NDOF; ++a) y[a] += g.b[s][a] * q;
      }
    }
  }
  FEMORAX_HD static void operator_apply(const Params& p, const Rayleigh&, const OperatorCoefficients& k, const double (*xe)[NDM],
                                        const double* ue, const double* x, PointArray<const double> committed,
                                        PointArray<double> trial, bool diagonal, double* y) {
    double ks[MAX_SPRINGS] = {};
    if (k.initial) {
      for (int s = 0; s < p.springs; ++s) ks[s] = uniaxial_initial_tangent(p.law[s]);
    } else {
      tangents(p, xe, ue, committed, trial, ks);
    }
    operator_from(p, k, xe, ks, x, diagonal, y);
  }
  FEMORAX_HD static void tangents(const Params& p, const double (*xe)[NDM], const double* ue, PointArray<const double> committed,
                                  PointArray<double> trial, double* ks) {
    Kinematics g;
    kinematics(p, xe, g);
    for (int s = 0; s < p.springs; ++s) {
      double q;
      uniaxial_update(p.law[s], spring(committed, s), spring(trial, s), elongation(g, s, ue), q, ks[s]);
    }
  }
  // The stored form (TangentSource::Stored): the springs' current and initial stiffnesses.
  static constexpr int NTANGENT = 2 * MAX_SPRINGS;
  FEMORAX_HD static void store_tangent(const Params& p, const Rayleigh&, const double (*xe)[NDM], const double* ue,
                                       PointArray<const double> committed, PointArray<double> trial, Strided<double> T) {
    double ks[MAX_SPRINGS] = {};
    tangents(p, xe, ue, committed, trial, ks);
    for (int s = 0; s < MAX_SPRINGS; ++s) {
      T[s] = ks[s];
      T[MAX_SPRINGS + s] = s < p.springs ? uniaxial_initial_tangent(p.law[s]) : 0.0;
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
    if (!mass || p.springs == 0) return 0.0;
    Kinematics g;
    kinematics(p, xe, g);
    double S[MAX_SPRINGS][MAX_SPRINGS] = {}, root[MAX_SPRINGS] = {};
    for (int s = 0; s < p.springs; ++s) root[s] = std::sqrt(uniaxial_initial_tangent(p.law[s]));
    for (int a = 0; a < p.springs; ++a)
      for (int b = 0; b <= a; ++b) {
        double sum = 0.0;
        for (int k = 0; k < NDOF; ++k)
          if (mass[k] > 0.0) sum += g.b[a][k] * g.b[b][k] / mass[k];
        S[a][b] = root[a] * root[b] * sum;
      }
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
    for (int i = 0; i < 12; ++i) out[i] = 0.0;
    Kinematics g;
    kinematics(p, xe, g);
    for (int s = 0; s < p.springs; ++s) {
      double q, k, scratch[kUniaxialState];
      uniaxial_update(p.law[s], spring(committed, s), Strided<double>{scratch, 1}, elongation(g, s, ue), q, k);
      for (int a = 0; a < 2; ++a)
        for (int i = 0; i < NDF; ++i) out[6 * a + i] += g.b[s][a * NDF + i] * q;
    }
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
