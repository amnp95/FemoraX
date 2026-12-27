#pragma once

// Cable3d: a straight bar between two nodes that may move and turn without limit, starts with a tension, and carries tension
// only (docs/design.md, "Cables, links and yielding steel"): the pieces of a main cable, hangers, stays, tie-downs. With
// `compression` it carries both signs: a pinned bar that turns with its nodes (a rocker link).
//
// The geometry of OpenSees SRC/element/truss/CorotTruss.cpp (`element corotTruss`; Michael H. Scott), OpenSees commit
// 7c26b36b711664930be16e585a7daa82d6a5a918: the bar's force acts along the line between the displaced nodes. FemoraX's own
// (docs/deviations.md, "Cable"):
// - the tension the model starts with (T0, at zero displacement) and "tension only" belong to the element; OpenSees wraps an
//   elastic uniaxial material in InitStressMaterial and a tension-only one;
// - EA is the stiffness of the unstressed cable: its length without tension is Lo / (1 + T0 / EA), Lo the distance between the
//   nodes of the model, so N = T0 + (EA + T0) (Ln - Lo) / Lo. OpenSees refers the strain to the stressed length Lo; its
//   CorotTruss with a stiffness of EA + T0 is this element;
// - the elongation is formed from the displacements, (2 d . du + du . du) / (Ln + Lo), not as a difference of two lengths, so
//   small motions of a long cable keep their digits.
//
// No state: the force depends on the displacements alone. Weight is the model's nodal loads, as for beams and trusses.
//
// The stable step (explicit stages). The tangent is km t t^T + (N / Ln) (I - t t^T) with km = (EA + T0) / Lo and t the bar's
// direction, and N / Ln = km - EA / Ln < km whatever the displacement. So km is the stiffest the bar gets in any direction at
// any time, omega^2 <= km max_i (1 / m1_i + 1 / m2_i), and the step found at the start of a stage holds for all of it.
// That is for a cable that stays tight. One that goes slack and snaps tight gains or loses up to about (omega dt)^2 / 8 of the
// motion's energy each time (the step passes over the corner of its law): nothing to speak of at a twentieth of this limit, a
// slow walk at a tenth, growth without end above about a fifth. On a bridge the towers' plates set a far smaller step.

#include <array>
#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/explicit_stability.hpp"
#include "physics/macros.hpp"
#include "physics/materials/no_material.hpp"
#include "physics/operators/element_operator.hpp"

namespace femorax {

template <int NDF_ = 3>
struct Cable3d {
  static_assert(NDF_ == 3 || NDF_ == 6, "Cable3d: nodes with 3 or 6 DOFs");
  using Material = NoMaterial;
  static constexpr int NDM = 3, NNODE = 2, NEXTRA = 0, NGP = 1, NDF = NDF_, NDOF = 2 * NDF_;
  static constexpr std::array<int, NNODE> NODE_NDF = {NDF_, NDF_};
  static constexpr int NSTATE = 0;
  static constexpr MassType MASS = MassType::Lumped;
  static constexpr bool EXPLICIT = true;
  static constexpr bool GEOMETRY_CACHEABLE = false;
  static constexpr MaterialKind MATERIAL_KIND = MaterialKind::None;
  // Semi-definite in tension; a compressed bar (`compression`) may lose it, which CG finds out and leaves to GMRES.
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::SymmetricPositiveSemidefinite;
  // The stable step uses the element's share of its nodes' masses (docs/design.md, "Structures").
  static constexpr bool NODAL_MASS_IN_STEP = true;

  struct Params {
    double EA = 0.0;      // axial stiffness of the unstressed cable
    double T0 = 0.0;      // tension at zero displacement
    double rho = 0.0;     // mass per length (of the length between the nodes of the model)
    int compression = 0;  // 1: carries compression too
  };

  // The bar at a displacement: its direction, length and force.
  struct State {
    double t[3];
    double Lo, Ln, N;
    bool slack;
  };
  FEMORAX_HD static double stiffness(const Params& p, double Lo) { return (p.EA + p.T0) / Lo; }
  FEMORAX_HD static double length(const double (*xe)[NDM]) {
    double s = 0.0;
    for (int i = 0; i < 3; ++i) s += (xe[1][i] - xe[0][i]) * (xe[1][i] - xe[0][i]);
    return std::sqrt(s);
  }
  // Returns false for a bar without length, in the model or as displaced (its direction is then undefined: no force).
  FEMORAX_HD static bool state(const Params& p, const double (*xe)[NDM], const double* ue, State& s) {
    double d[3], du[3], dd = 0.0, ln = 0.0;
    s.Lo = length(xe);
    for (int i = 0; i < 3; ++i) {
      d[i] = xe[1][i] - xe[0][i];
      du[i] = ue[NDF + i] - ue[i];
      dd += (2.0 * d[i] + du[i]) * du[i];
      s.t[i] = d[i] + du[i];
      ln += s.t[i] * s.t[i];
    }
    s.Ln = std::sqrt(ln);
    s.N = 0.0;
    s.slack = true;
    if (s.Lo == 0.0 || s.Ln == 0.0) return false;
    for (int i = 0; i < 3; ++i) s.t[i] /= s.Ln;
    const double N = p.T0 + stiffness(p, s.Lo) * (dd / (s.Ln + s.Lo));
    if (N < 0.0 && p.compression == 0) return true;
    s.N = N;
    s.slack = false;
    return true;
  }

  // y += c K x with the tangent of state s, K = [k -k; -k k] on the translations, k = km t t^T + (N / Ln) (I - t t^T).
  FEMORAX_HD static void add_tangent(const Params& p, const State& s, double c, const double* x, double* y) {
    if (s.slack) return;
    const double km = stiffness(p, s.Lo), kg = s.N / s.Ln;
    double d[3], along = 0.0;
    for (int i = 0; i < 3; ++i) {
      d[i] = x[NDF + i] - x[i];
      along += d[i] * s.t[i];
    }
    for (int i = 0; i < 3; ++i) {
      const double f = c * (kg * d[i] + (km - kg) * along * s.t[i]);
      y[i] -= f;
      y[NDF + i] += f;
    }
  }
  // Entry i of K's diagonal block.
  FEMORAX_HD static double tangent_entry(const Params& p, const State& s, int i, int j) {
    if (s.slack) return 0.0;
    const double km = stiffness(p, s.Lo), kg = s.N / s.Ln;
    return (km - kg) * s.t[i] * s.t[j] + (i == j ? kg : 0.0);
  }

  // The force and the Rayleigh damping force: alphaM on the cable's mass, betaK and betaKcomm with the current tangent (the
  // element has no state to keep a committed one), betaKinit with the tangent at zero displacement.
  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const Rayleigh& damp, const double (*xe)[NDM], const double* ue,
                                 const double* ve, PointArray<const double>, PointArray<double>, double* fe,
                                 double (*Ke)[NDOF]) {
    for (int i = 0; i < NDOF; ++i) fe[i] = 0.0;
    if constexpr (WantK)
      for (int i = 0; i < NDOF; ++i)
        for (int j = 0; j < NDOF; ++j) Ke[i][j] = 0.0;
    State s;
    state(p, xe, ue, s);
    for (int i = 0; i < 3; ++i) {
      fe[i] = -s.N * s.t[i];
      fe[NDF + i] = s.N * s.t[i];
    }
    if (damp.alphaM != 0.0) add_mass(p, damp.alphaM, s.Lo, ve, fe);
    if (damp.betaK + damp.betaKcomm != 0.0) add_tangent(p, s, damp.betaK + damp.betaKcomm, ve, fe);
    if (damp.betaKinit != 0.0) {
      State s0;
      initial_state_of(p, xe, s0);
      add_tangent(p, s0, damp.betaKinit, ve, fe);
    }
    if constexpr (WantK)
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          const double k = tangent_entry(p, s, i, j);
          Ke[i][j] = Ke[NDF + i][NDF + j] = k;
          Ke[NDF + i][j] = Ke[i][NDF + j] = -k;
        }
  }
  FEMORAX_HD static void initial_state_of(const Params& p, const double (*xe)[NDM], State& s0) {
    const double zero[NDOF] = {};
    state(p, xe, zero, s0);
  }

  FEMORAX_HD static void add_mass(const Params& p, double c, double Lo, const double* x, double* y) {
    const double m = c * 0.5 * p.rho * Lo;
    for (int i = 0; i < 3; ++i) {
      y[i] += m * x[i];
      y[NDF + i] += m * x[NDF + i];
    }
  }

  // y = cK (K_t or, with k.initial, K_0) x + cC C x + cM M x (docs/design.md, "The matrix-free operator"). With diagonal, y[a]
  // is the operator's diagonal entry a. With k.stiffest the stiffness is km in every direction, at least the tangent wherever
  // the cable turns and whether it is tight or slack.
  FEMORAX_HD static void operator_apply(const Params& p, const Rayleigh& damp, const OperatorCoefficients& k,
                                        const double (*xe)[NDM], const double* ue, const double* x,
                                        PointArray<const double>, PointArray<double>, bool diagonal, double* y) {
    for (int a = 0; a < NDOF; ++a) y[a] = 0.0;
    State s, s0;
    state(p, xe, ue, s);
    initial_state_of(p, xe, s0);
    if (k.stiffest) s0.N = s.N = stiffness(p, s.Lo) * s.Ln, s0.Ln = s.Ln, s0.slack = s.slack = false;  // N / Ln = km
    const double c = (k.initial ? 0.0 : k.stiffness) + k.damping * (damp.betaK + damp.betaKcomm);
    const double c0 = (k.initial ? k.stiffness : 0.0) + k.damping * damp.betaKinit;
    const double cm = k.mass + k.damping * damp.alphaM;
    if (diagonal) {
      const double m = cm * 0.5 * p.rho * s.Lo;
      for (int i = 0; i < 3; ++i) y[i] = y[NDF + i] = c * tangent_entry(p, s, i, i) + c0 * tangent_entry(p, s0, i, i) + m;
      return;
    }
    if (c != 0.0) add_tangent(p, s, c, x, y);
    if (c0 != 0.0) add_tangent(p, s0, c0, x, y);
    if (cm != 0.0) add_mass(p, cm, s.Lo, x, y);
  }

  FEMORAX_HD static void lumped_mass_dof(const Params& p, const double (*xe)[NDM], double m[NDOF]) {
    const double half = 0.5 * p.rho * length(xe);
    for (int i = 0; i < NDOF; ++i) m[i] = i % NDF < 3 ? half : 0.0;
  }
  FEMORAX_HD static void lumped_mass(const Params& p, const double (*xe)[NDM], double m[NDOF]) { lumped_mass_dof(p, xe, m); }
  FEMORAX_HD static void mass(const Params& p, const double (*xe)[NDM], double* Me) {
    double m[NDOF];
    lumped_mass_dof(p, xe, m);
    for (int a = 0; a < NDOF * NDOF; ++a) Me[a] = 0.0;
    for (int a = 0; a < NDOF; ++a) Me[a * NDOF + a] = m[a];
  }

  // The bound above; extra_mass: the element's share of the nodal masses (NDOF values, may be null). A translation without mass
  // is left out (held fixed), as the beams do.
  FEMORAX_HD static double max_omega_sq(const Params& p, const double (*xe)[NDM], PointArray<const double>,
                                        const double* extra_mass = nullptr) {
    const double Lo = length(xe);
    if (Lo == 0.0) return 0.0;
    double worst = 0.0;
    for (int i = 0; i < 3; ++i) {
      double sum = 0.0;
      for (int a = 0; a < 2; ++a) {
        const double m = 0.5 * p.rho * Lo + (extra_mass ? extra_mass[a * NDF + i] : 0.0);
        if (m > 0.0) sum += 1.0 / m;
      }
      if (sum > worst) worst = sum;
    }
    return stiffness(p, Lo) * worst;
  }
  FEMORAX_HD static double critical_dt(const Params& p, const Rayleigh& damp, ExplicitScheme scheme, const double (*xe)[NDM],
                                       PointArray<const double> committed, const double* extra_mass = nullptr) {
    return stable_dt(scheme, damp, max_omega_sq(p, xe, committed, extra_mass));
  }

  // What a recorder reads, 12 values as a truss (docs/design.md, "Beam output for recorders"): the end forces in global axes,
  // and along the cable (-N, N).
  FEMORAX_HD static void recorded_force(const Params& p, const double (*xe)[NDM], const double* ue, PointArray<const double>,
                                        double out[12], const StepContext& = StepContext{}) {
    for (int i = 0; i < 12; ++i) out[i] = 0.0;
    State s;
    state(p, xe, ue, s);
    for (int i = 0; i < 3; ++i) {
      out[i] = -s.N * s.t[i];
      out[6 + i] = s.N * s.t[i];
    }
  }
  FEMORAX_HD static void recorded_local_force(const Params& p, const double (*xe)[NDM], const double* ue,
                                              PointArray<const double>, double out[12], const StepContext& = StepContext{}) {
    for (int i = 0; i < 12; ++i) out[i] = 0.0;
    State s;
    state(p, xe, ue, s);
    out[0] = -s.N;
    out[6] = s.N;
  }
};

}  // namespace femorax
