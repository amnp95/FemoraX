#pragma once

// Hardening: bilinear plasticity with isotropic and kinematic hardening (return mapping).
//
// Port of OpenSees SRC/material/uniaxial/HardeningMaterial.cpp, OpenSees commit
// 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea (`uniaxialMaterial Hardening tag E sigmaY H_iso
// H_kin`), with OpenSees' names and operation order, from the committed state.
//
// A deliberate difference (docs/deviations.md, "HardeningMaterial"): OpenSees' trial plastic
// strain and hardening variable survive from one setTrialStrain to the next (an elastic trial
// does not reset them, revertToLastCommit does nothing, and the "no change" test compares with
// the last trial strain), so a plastic Newton iterate followed by an elastic one commits the
// plastic iterate's plastic strain. Here every update starts from the committed values. With one
// trial per commit the two are the same, bit for bit.
//
// State (NSTATE doubles per buffer; zeros are the constructor's state):
//   0 plasticStrain  1 hardening  2 strain  3 stress  4 plastic (1: the tangent is the plastic one)

#include <cfloat>
#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

struct Hardening {
  static constexpr MaterialKind KIND = MaterialKind::Uniaxial;
  static constexpr int NSTATE = 5;
  static constexpr int NPARAM = 4;

  struct Params {
    double E, sigmaY, Hiso, Hkin;  // OpenSees member names
  };
  FEMORAX_HD static Params unpack(const double* v) { return {v[0], v[1], v[2], v[3]}; }
  FEMORAX_HD static void pack(const Params& p, double* v) {
    v[0] = p.E;
    v[1] = p.sigmaY;
    v[2] = p.Hiso;
    v[3] = p.Hkin;
  }

  FEMORAX_HD static double plastic_tangent(const Params& p) {
    return p.E * (p.Hkin + p.Hiso) / (p.E + p.Hkin + p.Hiso);
  }

  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial,
                                double strain, double& stress, double& tangent) {
    const double E = p.E, Hiso = p.Hiso, Hkin = p.Hkin;
    const double CplasticStrain = committed[0], Chardening = committed[1];
    double TplasticStrain = CplasticStrain, Thardening = Chardening;
    double Tstrain = committed[2], Tstress = committed[3];
    bool plastic = committed[4] != 0.0;

    if (!(std::fabs(Tstrain - strain) < DBL_EPSILON)) {
      // Set total strain
      Tstrain = strain;
      // Elastic trial stress
      Tstress = E * (Tstrain - CplasticStrain);
      // Compute trial stress relative to committed back stress
      const double xsi = Tstress - Hkin * CplasticStrain;
      // Compute yield criterion
      const double f = std::fabs(xsi) - (p.sigmaY + Hiso * Chardening);
      if (f <= -DBL_EPSILON * E) {
        plastic = false;  // Elastic step
      } else {
        // Plastic step: the return mapping
        const double dGamma = f / (E + Hiso + Hkin);
        const int sign = (xsi < 0) ? -1 : 1;
        Tstress -= dGamma * E * sign;
        TplasticStrain = CplasticStrain + dGamma * sign;
        Thardening = Chardening + dGamma;
        plastic = true;
      }
    }
    trial[0] = TplasticStrain;
    trial[1] = Thardening;
    trial[2] = Tstrain;
    trial[3] = Tstress;
    trial[4] = plastic ? 1.0 : 0.0;
    stress = Tstress;
    tangent = plastic ? plastic_tangent(p) : E;
  }

  FEMORAX_HD static double initial_tangent(const Params& p) { return p.E; }
  FEMORAX_HD static double committed_tangent(const Params& p, Strided<const double> committed) {
    return committed[4] != 0.0 ? plastic_tangent(p) : p.E;
  }
};

}  // namespace femorax
