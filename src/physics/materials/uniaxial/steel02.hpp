#pragma once

// Steel02: the Giuffre-Menegotto-Pinto steel with isotropic strain hardening.
//
// Port of OpenSees SRC/material/uniaxial/Steel02.cpp, OpenSees commit
// 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea (`uniaxialMaterial Steel02 tag Fy E0 b <R0 cR1 cR2
// <a1 a2 a3 a4>>`; defaults R0 = 15, cR1 = 0.925, cR2 = 0.15, a1 = 0, a2 = 1, a3 = 0, a4 = 1: the
// adapter fills them in). update is setTrialStrain with getStress and getTangent, from the
// committed state, with OpenSees' names and operation order.
//
// State (NSTATE doubles per buffer; zeros are the constructor's state: kon = 0, where OpenSees'
// initial epsmax = Fy / E0 and epsmin are overwritten before they are read):
//   0 epsmin  1 epsmax  2 epspl  3 epss0  4 sigs0  5 epsr  6 sigr  7 kon (0, 1, 2, 3)  8 sig  9 eps
// The tangent is not stored: setTrialStrain never reads the committed one, and the committed
// tangent (getTangent after a commit) is the same expression of the stored values, bit for bit.
// Not ported: the initial stress sigInit (the 11-argument form), the energy, the sensitivities.

#include <cfloat>
#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

struct Steel02 {
  static constexpr MaterialKind KIND = MaterialKind::Uniaxial;
  static constexpr int NSTATE = 10;
  static constexpr int NPARAM = 10;

  struct Params {
    double Fy, E0, b, R0, cR1, cR2, a1, a2, a3, a4;  // OpenSees member names
  };
  FEMORAX_HD static Params unpack(const double* v) {
    return {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]};
  }
  FEMORAX_HD static void pack(const Params& p, double* v) {
    v[0] = p.Fy;
    v[1] = p.E0;
    v[2] = p.b;
    v[3] = p.R0;
    v[4] = p.cR1;
    v[5] = p.cR2;
    v[6] = p.a1;
    v[7] = p.a2;
    v[8] = p.a3;
    v[9] = p.a4;
  }

  // "calculate current stress sig and tangent modulus E" of setTrialStrain.
  FEMORAX_HD static void curve(const Params& p, double epsy, double eps, double epspl, double epss0, double sigs0,
                               double epsr, double sigr, double& sig, double& e) {
    const double b = p.b;
    const double xi = std::fabs((epspl - epss0) / epsy);
    const double R = p.R0 * (1.0 - (p.cR1 * xi) / (p.cR2 + xi));
    const double epsrat = (eps - epsr) / (epss0 - epsr);
    const double dum1 = 1.0 + std::pow(std::fabs(epsrat), R);
    const double dum2 = std::pow(dum1, (1 / R));
    sig = b * epsrat + (1.0 - b) * epsrat / dum2;
    sig = sig * (sigs0 - sigr) + sigr;
    e = b + (1.0 - b) / (dum1 * dum2);
    e = e * (sigs0 - sigr) / (epss0 - epsr);
  }

  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial,
                                double trialStrain, double& stress, double& tangent) {
    const double Fy = p.Fy, E0 = p.E0;
    const double Esh = p.b * E0;
    const double epsy = Fy / E0;
    const double epsP = committed[9], sigP = committed[8];
    const double eps = trialStrain;
    const double deps = eps - epsP;

    double epsmax = committed[1];
    double epsmin = committed[0];
    double epspl = committed[2];
    double epss0 = committed[3];
    double sigs0 = committed[4];
    double epsr = committed[5];
    double sigr = committed[6];
    int kon = static_cast<int>(committed[7]);
    double sig, e;
    bool done = false;

    if (kon == 0 || kon == 3) {
      if (std::fabs(deps) < 10.0 * DBL_EPSILON) {
        e = E0;
        sig = 0.0;  // sigini
        kon = 3;
        done = true;
      } else {
        epsmax = epsy;
        epsmin = -epsy;
        if (deps < 0.0) {
          kon = 2;
          epss0 = epsmin;
          sigs0 = -Fy;
          epspl = epsmin;
        } else {
          kon = 1;
          epss0 = epsmax;
          sigs0 = Fy;
          epspl = epsmax;
        }
      }
    }

    if (!done) {
      // a load reversal from negative to positive strain increment: the last reversal point and
      // the new intersection of the elastic and the strain hardening asymptotes (a3, a4 shift)
      if (kon == 2 && deps > 0.0) {
        kon = 1;
        epsr = epsP;
        sigr = sigP;
        if (epsP < epsmin) epsmin = epsP;
        const double d1 = (epsmax - epsmin) / (2.0 * (p.a4 * epsy));
        const double shft = 1.0 + p.a3 * std::pow(d1, 0.8);
        epss0 = (Fy * shft - Esh * epsy * shft - sigr + E0 * epsr) / (E0 - Esh);
        sigs0 = Fy * shft + Esh * (epss0 - epsy * shft);
        epspl = epsmax;
      } else if (kon == 1 && deps < 0.0) {
        // from positive to negative (a1, a2 shift on the compression side)
        kon = 2;
        epsr = epsP;
        sigr = sigP;
        if (epsP > epsmax) epsmax = epsP;
        const double d1 = (epsmax - epsmin) / (2.0 * (p.a2 * epsy));
        const double shft = 1.0 + p.a1 * std::pow(d1, 0.8);
        epss0 = (-Fy * shft + Esh * epsy * shft - sigr + E0 * epsr) / (E0 - Esh);
        sigs0 = -Fy * shft + Esh * (epss0 + epsy * shft);
        epspl = epsmin;
      }
      curve(p, epsy, eps, epspl, epss0, sigs0, epsr, sigr, sig, e);
    }

    trial[0] = epsmin;
    trial[1] = epsmax;
    trial[2] = epspl;
    trial[3] = epss0;
    trial[4] = sigs0;
    trial[5] = epsr;
    trial[6] = sigr;
    trial[7] = static_cast<double>(kon);
    trial[8] = sig;
    trial[9] = eps;
    stress = sig;
    tangent = e;
  }

  FEMORAX_HD static double initial_tangent(const Params& p) { return p.E0; }

  FEMORAX_HD static double committed_tangent(const Params& p, Strided<const double> committed) {
    const int kon = static_cast<int>(committed[7]);
    if (kon == 0 || kon == 3) return p.E0;
    double sig, e;
    curve(p, p.Fy / p.E0, committed[9], committed[2], committed[3], committed[4], committed[5], committed[6], sig, e);
    return e;
  }
};

}  // namespace femorax
