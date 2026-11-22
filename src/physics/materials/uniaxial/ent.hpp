#pragma once

// ENT: elastic, no tension.
//
// Port of OpenSees SRC/material/uniaxial/ENTMaterial.cpp, OpenSees commit
// 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea (`uniaxialMaterial ENT tag E <a b>`; the short form
// has a = 0, b = 1). getStress: E strain in compression, in tension 0 (a = 0) or the smooth
// a E tanh(b strain); getTangent accordingly. State: the strain (for the committed tangent).

#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

struct ENT {
  static constexpr MaterialKind KIND = MaterialKind::Uniaxial;
  static constexpr int NSTATE = 1;
  static constexpr int NPARAM = 3;

  struct Params {
    double E, a, b;  // OpenSees member names
  };
  FEMORAX_HD static Params unpack(const double* v) { return {v[0], v[1], v[2]}; }
  FEMORAX_HD static void pack(const Params& p, double* v) {
    v[0] = p.E;
    v[1] = p.a;
    v[2] = p.b;
  }

  FEMORAX_HD static double tangent_at(const Params& p, double trialStrain) {
    if (trialStrain <= 0.0) return p.E;
    if (p.a == 0.0) return 0;
    const double tanhB = std::tanh(trialStrain * p.b);
    return p.a * p.E * p.b * (1.0 - tanhB * tanhB);
  }

  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial,
                                double trialStrain, double& stress, double& tangent) {
    (void)committed;
    trial[0] = trialStrain;
    if (trialStrain < 0.0)
      stress = p.E * trialStrain;
    else if (p.a == 0.0)
      stress = 0.0;
    else
      stress = p.a * p.E * std::tanh(trialStrain * p.b);
    tangent = tangent_at(p, trialStrain);
  }

  FEMORAX_HD static double initial_tangent(const Params& p) { return p.E; }
  FEMORAX_HD static double committed_tangent(const Params& p, Strided<const double> committed) {
    return tangent_at(p, committed[0]);
  }
};

}  // namespace femorax
