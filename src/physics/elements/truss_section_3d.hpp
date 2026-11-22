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
// First part (docs/design.md, "Truss"): the force, the tangent, the mass and the largest
// frequency. Still to port: the Rayleigh damping forces (OpenSees adds them only with
// -doRayleigh 1), the matrix-free operator, the stable step with nodal masses. Not ported:
// initial displacements of the nodes (initialDisp, staged construction), element loads.

#include <array>
#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

template <class Sec, int NDF_ = 6>
struct TrussSection3d {
  static_assert(NDF_ == 3 || NDF_ == 6, "TrussSection3d: nodes with 3 or 6 DOFs");
  static constexpr int NDM = 3, NNODE = 2, NEXTRA = 0, NGP = 1, NDF = NDF_, NDOF = 2 * NDF_;
  static constexpr std::array<int, NNODE> NODE_NDF = {NDF_, NDF_};
  static constexpr int NSTATE = Sec::NSTATE;
  static constexpr int ORDER = Sec::NSTRAIN;
  static constexpr MassType MASS = MassType::Selectable;  // lumped, or consistent with cMass
  static constexpr bool EXPLICIT = true;
  static constexpr bool GEOMETRY_CACHEABLE = false;
  static constexpr MaterialKind MATERIAL_KIND = MaterialKind::Section3d;
  static constexpr TangentSymmetry TANGENT = Sec::TANGENT;

  struct Params {
    typename Sec::Params mat;  // the section (named mat, as every element names its material)
    double rho = 0.0;          // mass per length
    MassType mass = MassType::Lumped;
    int doRayleigh = 0;        // OpenSees' -doRayleigh: 0 by default (no damping force from the bar)
  };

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

  // update(), getResistingForce() and, with WantK, getTangentStiff().
  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const double (*xe)[NDM], const double* ue,
                                 PointArray<const double> committed, PointArray<double> trial, double* fe,
                                 double (*Ke)[NDOF]) {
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
    Sec::update(p.mat, committed.point(0), trial.point(0), e, s, ks);
    double force = 0.0, AE = 0.0;
    for (int i = 0; i < ORDER; ++i)
      if (Sec::code(i) == SectionResponse::P) {
        force += s[i];
        AE += ks[i][i];
      }
    for (int i = 0; i < 3; ++i) {
      const double temp = cosX[i] * force;
      fe[i] = -temp;
      fe[NDF + i] = temp;
    }
    if constexpr (WantK) {
      AE /= L;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          const double temp = cosX[i] * cosX[j] * AE;
          Ke[i][j] = temp;
          Ke[NDF + i][j] = -temp;
          Ke[i][NDF + j] = -temp;
          Ke[NDF + i][NDF + j] = temp;
        }
    }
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

  // The bar's one non-zero frequency with end masses m1 and m2 (its own lumped mass plus `extra`,
  // each node's share of the nodal masses along the bar): omega^2 = (AE / L) (1 / m1 + 1 / m2).
  // AE: the section's P tangent the stable step should see.
  FEMORAX_HD static double max_omega_sq(const Params& p, const double (*xe)[NDM], double AE, const double extra[2]) {
    double L, cosX[3];
    if (!geometry(xe, L, cosX)) return 0.0;
    const double m1 = 0.5 * p.rho * L + extra[0], m2 = 0.5 * p.rho * L + extra[1];
    if (!(m1 > 0.0) || !(m2 > 0.0)) return 0.0;
    return AE / L * (1.0 / m1 + 1.0 / m2);
  }
};

}  // namespace femorax
