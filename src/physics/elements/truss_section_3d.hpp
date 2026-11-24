#pragma once

// TrussSection3d: an axial bar whose stiffness comes from a section (the braces of Femora's frames).
//
// Port of OpenSees SRC/element/truss/TrussSection.cpp, OpenSees commit
// 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea (`element trussSection tag i j secTag [-rho rho]
// [-cMass flag] [-doRayleigh flag]`, the form Femora writes), in three dimensions: the strain is
// the change of length along the bar's initial direction over its length (small displacements:
// computeCurrentStrain), the section gets it as its P deformation and every other deformation
// zero (update), and the force and the stiffness are the section's P resultant and its P tangent
// along the direction cosines (getResistingForce, getTangentStiff). The nodes may have 3 or 6
// DOFs (NDF): only the translations take part; a rotation gets no stiffness and no mass from
// the bar. Mass: rho per length, lumped (rho L / 2 per node and translation) or consistent.
//
// Rayleigh damping: OpenSees' truss adds the Rayleigh damping forces (alphaM M + betaK Kt +
// betaK0 K0 + betaKc Kc) v only with -doRayleigh 1 (getDamp, getResistingForceIncInertia); 0 is
// the default, and Femora's (`doRayleigh`). Params::doRayleigh is that flag: without it the bar
// adds no damping force and no damping term to the operator, whatever its region's factors.
// The stable step: the bar has one frequency, omega^2 = (AE / L) sum_i c_i^2 (1 / m1_i + 1 / m2_i)
// with the lumped masses of its two ends (its own and its share of the nodal masses), exact for a
// diagonal mass; AE is the larger of the initial and the committed section stiffness (a yielded
// section unloads elastically: a deviation on the safe side from the committed tangent alone).
// Not ported: initial displacements of the nodes (initialDisp, staged construction), element loads.

#include <array>
#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/explicit_stability.hpp"
#include "physics/macros.hpp"
#include "physics/operators/element_operator.hpp"

namespace femorax {

template <class Sec, int NDF_ = 6>
struct TrussSection3d {
  static_assert(NDF_ == 3 || NDF_ == 6, "TrussSection3d: nodes with 3 or 6 DOFs");
  using Material = Sec;
  static constexpr int NDM = 3, NNODE = 2, NEXTRA = 0, NGP = 1, NDF = NDF_, NDOF = 2 * NDF_;
  static constexpr std::array<int, NNODE> NODE_NDF = {NDF_, NDF_};
  static constexpr int NSTATE = Sec::NSTATE;
  static constexpr int ORDER = Sec::NSTRAIN;
  static constexpr MassType MASS = MassType::Selectable;  // lumped, or consistent with cMass
  static constexpr bool EXPLICIT = true;
  static constexpr bool GEOMETRY_CACHEABLE = false;
  static constexpr MaterialKind MATERIAL_KIND = MaterialKind::Section3d;
  static constexpr TangentSymmetry TANGENT = Sec::TANGENT;
  // The stable step uses the element's share of its nodes' masses (docs/design.md, "Structures").
  static constexpr bool NODAL_MASS_IN_STEP = true;

  struct Params {
    typename Sec::Params mat;  // the section (named mat, as every element names its material)
    double rho = 0.0;          // mass per length
    int cMass = 0;             // -cMass: the consistent mass (implicit stages)
    int doRayleigh = 0;        // OpenSees' -doRayleigh: 0 by default (no damping force from the bar)
  };

  // The section's P stiffness from a tangent ks (the sum over its P responses, as OpenSees).
  FEMORAX_HD static double axial(const double (*ks)[ORDER]) {
    double AE = 0.0;
    for (int i = 0; i < ORDER; ++i)
      if (Sec::code(i) == SectionResponse::P) AE += ks[i][i];
    return AE;
  }
  FEMORAX_HD static double initial_axial(const Params& p) {
    double ks[ORDER][ORDER];
    Sec::initial_tangent(p.mat, ks);
    return axial(ks);
  }
  FEMORAX_HD static double committed_axial(const Params& p, PointArray<const double> committed) {
    double ks[ORDER][ORDER];
    Sec::committed_tangent(p.mat, committed.point(0), ks);
    return axial(ks);
  }

  // The initial length and direction cosines (setDomain). Returns false for a bar of no length.
  FEMORAX_HD static bool geometry(const double (*xe)[NDM], double& L, double cosX[3]) {
    const double dx = xe[1][0] - xe[0][0], dy = xe[1][1] - xe[0][1], dz = xe[1][2] - xe[0][2];
    L = std::sqrt(dx * dx + dy * dy + dz * dz);
    if (L == 0.0) return false;
    cosX[0] = dx / L;
    cosX[1] = dy / L;
    cosX[2] = dz / L;
    return true;
  }

  // computeCurrentStrain.
  FEMORAX_HD static double strain(const double* ue, double L, const double cosX[3]) {
    double dLength = 0.0;
    for (int i = 0; i < 3; ++i) dLength += (ue[NDF + i] - ue[i]) * cosX[i];
    return dLength / L;
  }

  // What a recorder reads (docs/design.md, "Beam output for recorders"; OpenSees 955ceb0,
  // TrussSection::getResponse): the section's own axial force P at the displacement ue and the
  // committed state; "force" (getResistingForce: -P cosX at node i, P cosX at node j) and
  // "localForce" (-P and P along the bar), each as the recorder's 12 values (three forces and
  // three moments per end, the moments zero), for 3-DOF and 6-DOF nodes alike.
  FEMORAX_HD static double recorded_axial_force(const Params& p, const double* ue, double L, const double cosX[3],
                                                PointArray<const double> committed) {
    double e[ORDER], s[ORDER];
    const double eps = strain(ue, L, cosX);
    for (int i = 0; i < ORDER; ++i) e[i] = Sec::code(i) == SectionResponse::P ? eps : 0.0;
    section_recorded_resultant<Sec>(p.mat, committed.point(0), e, s);
    double force = 0.0;
    for (int i = 0; i < ORDER; ++i)
      if (Sec::code(i) == SectionResponse::P) force += s[i];
    return force;
  }
  FEMORAX_HD static void recorded_force(const Params& p, const double (*xe)[NDM], const double* ue,
                                        PointArray<const double> committed, double out[12],
                                        const StepContext& = StepContext{}) {
    for (int i = 0; i < 12; ++i) out[i] = 0.0;
    double L, cosX[3];
    if (!geometry(xe, L, cosX)) return;
    const double force = recorded_axial_force(p, ue, L, cosX, committed);
    for (int i = 0; i < 3; ++i) {
      const double temp = cosX[i] * force;
      out[i] = -temp;
      out[6 + i] = temp;
    }
  }
  FEMORAX_HD static void recorded_local_force(const Params& p, const double (*xe)[NDM], const double* ue,
                                              PointArray<const double> committed, double out[12],
                                        const StepContext& = StepContext{}) {
    for (int i = 0; i < 12; ++i) out[i] = 0.0;
    double L, cosX[3];
    if (!geometry(xe, L, cosX)) return;
    const double force = recorded_axial_force(p, ue, L, cosX, committed);
    out[0] = -force;
    out[6] = force;
  }

  // update(), getResistingForce() plus, with doRayleigh, getRayleighDampingForces(), and with
  // WantK getTangentStiff(). ve: the nodal velocities the damping uses.
  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const Rayleigh& damp, const double (*xe)[NDM], const double* ue,
                                 const double* ve, PointArray<const double> committed, PointArray<double> trial,
                                 double* fe, double (*Ke)[NDOF]) {
    for (int i = 0; i < NDOF; ++i) {
      fe[i] = 0.0;
      if constexpr (WantK)
        for (int j = 0; j < NDOF; ++j) Ke[i][j] = 0.0;
    }
    double L, cosX[3];
    if (!geometry(xe, L, cosX)) return;
    double e[ORDER], s[ORDER], ks[ORDER][ORDER];
    const double eps = strain(ue, L, cosX);
    for (int i = 0; i < ORDER; ++i) e[i] = Sec::code(i) == SectionResponse::P ? eps : 0.0;
    section_update<Sec>(damp.step, SerialInner{}, nullptr, p.mat, committed.point(0), trial.point(0), e, s, ks);
    double force = 0.0;
    for (int i = 0; i < ORDER; ++i)
      if (Sec::code(i) == SectionResponse::P) force += s[i];
    const double AE = axial(ks);
    for (int i = 0; i < 3; ++i) {
      const double temp = cosX[i] * force;
      fe[i] = -temp;
      fe[NDF + i] = temp;
    }
    if (p.doRayleigh != 0) {
      double AEd = damp.betaK * AE;
      if (damp.betaKinit != 0.0) AEd += damp.betaKinit * initial_axial(p);
      if (damp.betaKcomm != 0.0) AEd += damp.betaKcomm * committed_axial(p, committed);
      if (AEd != 0.0) add_stiffness(AEd / L, cosX, ve, fe);
      if (damp.alphaM != 0.0) add_mass(p, damp.alphaM, L, ve, fe);
    }
    if constexpr (WantK) {
      const double k = AE / L;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          const double temp = cosX[i] * cosX[j] * k;
          Ke[i][j] = temp;
          Ke[NDF + i][j] = -temp;
          Ke[i][NDF + j] = -temp;
          Ke[NDF + i][NDF + j] = temp;
        }
    }
  }

  // The undamped force and tangent (no velocities).
  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const double (*xe)[NDM], const double* ue,
                                 PointArray<const double> committed, PointArray<double> trial, double* fe,
                                 double (*Ke)[NDOF]) {
    const double ve[NDOF] = {};
    compute<WantK>(p, Rayleigh{}, xe, ue, ve, committed, trial, fe, Ke);
  }

  // y += k (b b^T) x, b = (-cosX, cosX) on the translations: the bar's stiffness k = AE / L.
  FEMORAX_HD static void add_stiffness(double k, const double cosX[3], const double* x, double* y) {
    double d = 0.0;
    for (int i = 0; i < 3; ++i) d += (x[NDF + i] - x[i]) * cosX[i];
    for (int i = 0; i < 3; ++i) {
      const double temp = cosX[i] * k * d;
      y[i] -= temp;
      y[NDF + i] += temp;
    }
  }
  // y += c M x: the lumped or (cMass) the consistent mass.
  FEMORAX_HD static void add_mass(const Params& p, double c, double L, const double* x, double* y) {
    if (p.cMass == 0) {
      const double m = 0.5 * p.rho * L;
      for (int i = 0; i < 3; ++i) {
        y[i] += c * m * x[i];
        y[NDF + i] += c * m * x[NDF + i];
      }
    } else {
      const double m = p.rho * L / 6.0;
      for (int i = 0; i < 3; ++i) {
        y[i] += c * (2.0 * m * x[i] + m * x[NDF + i]);
        y[NDF + i] += c * (m * x[i] + 2.0 * m * x[NDF + i]);
      }
    }
  }

  // The element's matrix-free operator (docs/design.md, "The matrix-free operator"):
  //   y = cK (K_t or, with k.initial, K_0) x + cC C x + cM M x,
  // C = alphaM M + betaK K_t + betaK0 K_0 + betaKc K_c with doRayleigh, zero without. The three
  // section stiffnesses AE[3] = {current, initial, committed}. With diagonal, y[a] is the
  // operator's diagonal entry a.
  FEMORAX_HD static void operator_from(const Params& p, const Rayleigh& damp, const OperatorCoefficients& k,
                                       const double (*xe)[NDM], const double AE[3], const double* x, bool diagonal,
                                       double* y) {
    for (int a = 0; a < NDOF; ++a) y[a] = 0.0;
    double L, cosX[3];
    if (!geometry(xe, L, cosX)) return;
    const double cC = p.doRayleigh != 0 ? k.damping : 0.0;
    const double kk = ((k.initial ? 0.0 : k.stiffness) + cC * damp.betaK) * AE[0] +
                      ((k.initial ? k.stiffness : 0.0) + cC * damp.betaKinit) * AE[1] + cC * damp.betaKcomm * AE[2];
    const double mcoef = k.mass + cC * damp.alphaM;
    if (!diagonal) {
      add_stiffness(kk / L, cosX, x, y);
      if (mcoef != 0.0) add_mass(p, mcoef, L, x, y);
    } else {
      const double m = p.cMass == 0 ? 0.5 * p.rho * L : p.rho * L / 3.0;
      for (int i = 0; i < 3; ++i) y[i] = y[NDF + i] = kk / L * cosX[i] * cosX[i] + mcoef * m;
    }
  }
  FEMORAX_HD static void operator_apply(const Params& p, const Rayleigh& damp, const OperatorCoefficients& k,
                                        const double (*xe)[NDM], const double* ue, const double* x,
                                        PointArray<const double> committed, PointArray<double> trial, bool diagonal,
                                        double* y) {
    double AE[3];
    tangents(damp.step, p, xe, ue, committed, trial, AE);
    operator_from(p, damp, k, xe, AE, x, diagonal, y);
  }

  // The current (the section updated from committed into trial), initial and committed stiffness.
  FEMORAX_HD static void tangents(const StepContext& step, const Params& p, const double (*xe)[NDM],
                                  const double* ue, PointArray<const double> committed, PointArray<double> trial,
                                  double AE[3]) {
    AE[0] = AE[1] = AE[2] = 0.0;
    double L, cosX[3];
    if (!geometry(xe, L, cosX)) return;
    double e[ORDER], s[ORDER], ks[ORDER][ORDER];
    const double eps = strain(ue, L, cosX);
    for (int i = 0; i < ORDER; ++i) e[i] = Sec::code(i) == SectionResponse::P ? eps : 0.0;
    section_update<Sec>(step, SerialInner{}, nullptr, p.mat, committed.point(0), trial.point(0), e, s, ks);
    AE[0] = axial(ks);
    AE[1] = initial_axial(p);
    AE[2] = committed_axial(p, committed);
  }

  // The stored form of the operator (TangentSource::Stored): the three stiffnesses of one state
  // determination, so a Krylov iteration does not update the section again. The same numbers as
  // operator_apply at the same displacements: the same bits.
  static constexpr int NTANGENT = 3;
  FEMORAX_HD static void store_tangent(const Params& p, const Rayleigh& damp, const double (*xe)[NDM], const double* ue,
                                       PointArray<const double> committed, PointArray<double> trial,
                                       Strided<double> T) {
    double AE[3];
    tangents(damp.step, p, xe, ue, committed, trial, AE);
    for (int a = 0; a < 3; ++a) T[a] = AE[a];
  }
  FEMORAX_HD static void operator_apply_stored(const Params& p, const Rayleigh& damp, const OperatorCoefficients& k,
                                               const double (*xe)[NDM], Strided<const double> T, const double* x,
                                               bool diagonal, double* y) {
    const double AE[3] = {T[0], T[1], T[2]};
    operator_from(p, damp, k, xe, AE, x, diagonal, y);
  }

  // getMass(): the lumped mass per DOF (the rotations of 6-DOF nodes get none).
  FEMORAX_HD static void lumped_mass_dof(const Params& p, const double (*xe)[NDM], double m[NDOF]) {
    double L, cosX[3];
    const bool ok = geometry(xe, L, cosX);
    for (int i = 0; i < NDOF; ++i) m[i] = 0.0;
    if (!ok) return;
    for (int i = 0; i < 3; ++i) m[i] = m[NDF + i] = 0.5 * p.rho * L;
  }

  // getMass() with cMass: the consistent mass, rho L / 6 [2 1; 1 2] per translation.
  FEMORAX_HD static void consistent_mass(const Params& p, const double (*xe)[NDM], double (*M)[NDOF]) {
    double L, cosX[3];
    const bool ok = geometry(xe, L, cosX);
    for (int i = 0; i < NDOF; ++i)
      for (int j = 0; j < NDOF; ++j) M[i][j] = 0.0;
    if (!ok) return;
    const double m = p.rho * L / 6.0;
    for (int i = 0; i < 3; ++i) {
      M[i][i] = M[NDF + i][NDF + i] = 2.0 * m;
      M[i][NDF + i] = M[NDF + i][i] = m;
    }
  }

  // The NDOF x NDOF mass matrix (row-major, Me[a * NDOF + c]): consistent with cMass, else the
  // lumped diagonal.
  FEMORAX_HD static void mass(const Params& p, const double (*xe)[NDM], double* Me) {
    for (int a = 0; a < NDOF * NDOF; ++a) Me[a] = 0.0;
    if (p.cMass != 0) {
      double M[NDOF][NDOF];
      consistent_mass(p, xe, M);
      for (int a = 0; a < NDOF; ++a)
        for (int c = 0; c < NDOF; ++c) Me[a * NDOF + c] = M[a][c];
    } else {
      double m[NDOF];
      lumped_mass_dof(p, xe, m);
      for (int a = 0; a < NDOF; ++a) Me[a * NDOF + a] = m[a];
    }
  }
  FEMORAX_HD static void lumped_mass(const Params& p, const double (*xe)[NDM], double m[NDOF]) {
    lumped_mass_dof(p, xe, m);
  }

  // The bar's one non-zero frequency with the lumped masses of its ends: its own plus
  // extra_mass (NDOF values, the element's share of the nodal masses; may be null):
  // omega^2 = (AE / L) sum_i c_i^2 (1 / m1_i + 1 / m2_i), the exact eigenvalue of
  // K phi = omega^2 M phi for K = (AE / L) b b^T and a diagonal M. A translation without mass
  // is left out (held fixed: no inertia-driven mode), as the beams do.
  FEMORAX_HD static double omega_sq(const Params& p, const double (*xe)[NDM], double AE, const double* extra_mass) {
    double L, cosX[3];
    if (!geometry(xe, L, cosX)) return 0.0;
    double sum = 0.0;
    for (int i = 0; i < 3; ++i)
      for (int a = 0; a < 2; ++a) {
        const double m = 0.5 * p.rho * L + (extra_mass ? extra_mass[a * NDF + i] : 0.0);
        if (m > 0.0) sum += cosX[i] * cosX[i] / m;
      }
    return AE / L * sum;
  }
  FEMORAX_HD static double max_omega_sq(const Params& p, const double (*xe)[NDM], PointArray<const double> committed,
                                        const double* extra_mass = nullptr) {
    const double AE0 = initial_axial(p), AEc = committed_axial(p, committed);
    return omega_sq(p, xe, (AE0 > AEc ? AE0 : AEc) * section_stability_multiplier<Sec>(p.mat), extra_mass);
  }
  FEMORAX_HD static double critical_dt(const Params& p, const Rayleigh& damp, ExplicitScheme scheme,
                                       const double (*xe)[NDM], PointArray<const double> committed,
                                       const double* extra_mass = nullptr) {
    // Without doRayleigh the bar has no damping of its own to lower the step.
    return stable_dt(scheme, p.doRayleigh != 0 ? damp : Rayleigh{}, max_omega_sq(p, xe, committed, extra_mass));
  }
};

}  // namespace femorax
