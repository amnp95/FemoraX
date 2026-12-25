#pragma once

// ElasticShellSection: an elastic, isotropic shell section of thickness h.
//
// Port of OpenSees SRC/material/section/ElasticMembranePlateSection.cpp (`section ElasticMembranePlateSection tag E nu h rho
// Ep_mod`), OpenSees commit 7c26b36b711664930be16e585a7daa82d6a5a918: plane stress in the membrane, Ep = Ep_mod E in
// bending (a cracked slab bends more easily than it stretches), the shear stiffness 5/6 G h Ep_mod. No history.
// The moments have the sign of the contract (contracts.hpp, ShellSection): minus OpenSees'.
// FemoraX's own: the rotary inertia rho h^3 / 12 (OpenSees' shells have translational mass only).

#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

struct ElasticShellSection {
  static constexpr MaterialKind KIND = MaterialKind::ShellSection;
  static constexpr int NSTRAIN = 8;
  static constexpr int NSTATE = 0;
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::SymmetricPositiveDefinite;
  static constexpr bool CONSTANT_TANGENT = true;
  static constexpr bool UNCOUPLED = true;

  struct Params {
    double E, nu, h, rho, Ep_mod;
  };

  FEMORAX_HD static void initial_tangent(const Params& p, double (*ks)[NSTRAIN]) {
    for (int i = 0; i < NSTRAIN; ++i)
      for (int j = 0; j < NSTRAIN; ++j) ks[i][j] = 0.0;
    const double Ep = p.E * p.Ep_mod;
    const double M = p.E / (1.0 - p.nu * p.nu) * p.h;  // membrane modulus
    const double G = 0.5 * p.E / (1.0 + p.nu) * p.h;   // shear modulus
    ks[0][0] = ks[1][1] = M;
    ks[0][1] = ks[1][0] = p.nu * M;
    ks[2][2] = G;
    const double D = Ep * (p.h * p.h * p.h) / 12.0 / (1.0 - p.nu * p.nu);  // bending modulus
    ks[3][3] = ks[4][4] = D;
    ks[3][4] = ks[4][3] = p.nu * D;
    ks[5][5] = 0.5 * D * (1.0 - p.nu);
    ks[6][6] = ks[7][7] = G * (5.0 / 6.0 * p.Ep_mod);
  }
  FEMORAX_HD static void committed_tangent(const Params& p, Strided<const double>, double (*ks)[NSTRAIN]) {
    initial_tangent(p, ks);
  }
  FEMORAX_HD static void update(const Params& p, Strided<const double>, Strided<double>, const double* e, double* s,
                                double (*ks)[NSTRAIN]) {
    initial_tangent(p, ks);
    for (int i = 0; i < NSTRAIN; ++i) {
      s[i] = 0.0;
      for (int j = 0; j < NSTRAIN; ++j) s[i] += ks[i][j] * e[j];
    }
  }

  FEMORAX_HD static double mass_per_area(const Params& p) { return p.rho * p.h; }
  FEMORAX_HD static double rotary_inertia(const Params& p) { return p.rho * (p.h * p.h * p.h) / 12.0; }
};

static_assert(ShellSection<ElasticShellSection>);

}  // namespace femorax
