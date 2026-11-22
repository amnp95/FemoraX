#pragma once

// ElasticPP: elastic, perfectly plastic.
//
// Port of OpenSees SRC/material/uniaxial/ElasticPPMaterial.cpp, OpenSees commit
// 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea (`uniaxialMaterial ElasticPP tag E epsyP <epsyN eps0>`;
// fyp = E epsyP, fyn = E epsyN (the short form: -fyp), the signs set as the constructor does: the
// adapter does both). update is setTrialStrain with getStress and getTangent; OpenSees moves the
// plastic strain in commitState: the trial state holds the plastic strain that commit would give.
//
// State (NSTATE doubles per buffer; zeros are the constructor's state): 0 ep  1 strain (for the
// committed tangent). Not ported: the energy.

#include <cfloat>

#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

struct ElasticPP {
  static constexpr MaterialKind KIND = MaterialKind::Uniaxial;
  static constexpr int NSTATE = 2;
  static constexpr int NPARAM = 4;

  struct Params {
    double E, fyp, fyn, ezero;  // OpenSees member names
  };
  FEMORAX_HD static Params unpack(const double* v) { return {v[0], v[1], v[2], v[3]}; }
  FEMORAX_HD static void pack(const Params& p, double* v) {
    v[0] = p.E;
    v[1] = p.fyp;
    v[2] = p.fyn;
    v[3] = p.ezero;
  }

  // The stress and tangent at trialStrain with the plastic strain ep; f is the yield function.
  FEMORAX_HD static void evaluate(const Params& p, double trialStrain, double ep, double& sigtrial, double& f,
                                  double& trialStress, double& trialTangent) {
    const double E = p.E;
    sigtrial = E * (trialStrain - p.ezero - ep);
    if (sigtrial >= 0.0)
      f = sigtrial - p.fyp;
    else
      f = -sigtrial + p.fyn;
    const double fYieldSurface = -E * DBL_EPSILON;
    if (f <= fYieldSurface) {
      trialStress = sigtrial;
      trialTangent = E;
    } else {
      if (sigtrial > 0.0) {
        trialStress = p.fyp;
      } else {
        trialStress = p.fyn;
      }
      trialTangent = 0.0;
    }
  }

  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial,
                                double strain, double& stress, double& tangent) {
    double ep = committed[0];
    double sigtrial, f;
    evaluate(p, strain, ep, sigtrial, f, stress, tangent);
    // commitState()
    const double fYieldSurface = -p.E * DBL_EPSILON;
    if (f > fYieldSurface) {
      if (sigtrial > 0.0) {
        ep += f / p.E;
      } else {
        ep -= f / p.E;
      }
    }
    trial[0] = ep;
    trial[1] = strain;
  }

  FEMORAX_HD static double initial_tangent(const Params& p) { return p.E; }
  // getTangent after a commit: the trial tangent of the committed step, which the committed
  // plastic strain reproduces only on the elastic side: a step that ended on the yield surface
  // has tangent 0, and its committed ep puts the stress exactly on the surface (f = 0 > the
  // surface tolerance), so the same evaluation gives 0 again.
  FEMORAX_HD static double committed_tangent(const Params& p, Strided<const double> committed) {
    double sigtrial, f, s, t;
    evaluate(p, committed[1], committed[0], sigtrial, f, s, t);
    return t;
  }
};

}  // namespace femorax
