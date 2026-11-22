#pragma once

// Concrete01: Kent-Scott-Park concrete with degraded linear unloading and reloading, no tension.
//
// Port of OpenSees SRC/material/uniaxial/Concrete01.cpp, OpenSees commit
// 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea (`uniaxialMaterial Concrete01 tag fpc epsc0 fpcu
// epscu`; the constructor makes the four negative: the adapter does). update is setTrial (the
// function a fiber section calls: it differs from setTrialStrain in one comparison,
// `strain <= Cstrain`), from the committed state, with OpenSees' names and operation order.
//
// State (NSTATE doubles per buffer; zeros are the constructor's state):
//   0 minStrain  1 endStrain  2 unloadSlope  3 strain  4 stress  5 tangent
//   6 formed (0: unloadSlope and tangent are still 2 fpc / epsc0)
// Not ported: the energy, the sensitivities.

#include <cfloat>
#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

struct Concrete01 {
  static constexpr MaterialKind KIND = MaterialKind::Uniaxial;
  static constexpr int NSTATE = 7;
  static constexpr int NPARAM = 4;

  struct Params {
    double fpc, epsc0, fpcu, epscu;  // OpenSees member names; all negative
  };
  FEMORAX_HD static Params unpack(const double* v) { return {v[0], v[1], v[2], v[3]}; }
  FEMORAX_HD static void pack(const Params& p, double* v) {
    v[0] = p.fpc;
    v[1] = p.epsc0;
    v[2] = p.fpcu;
    v[3] = p.epscu;
  }

  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial,
                                double strain, double& stress, double& tangent) {
    const double fpc = p.fpc, epsc0 = p.epsc0, fpcu = p.fpcu, epscu = p.epscu;
    const bool formed = committed[6] != 0.0;
    const double CminStrain = committed[0], CendStrain = committed[1];
    const double CunloadSlope = formed ? committed[2] : 2 * fpc / epsc0;
    const double Cstrain = committed[3], Cstress = committed[4];
    const double Ctangent = formed ? committed[5] : 2 * fpc / epsc0;

    // Reset trial history variables to last committed state
    double TminStrain = CminStrain, TendStrain = CendStrain, TunloadSlope = CunloadSlope;
    double Tstress = Cstress, Ttangent = Ctangent, Tstrain = Cstrain;

    // Determine change in strain from last converged state
    const double dStrain = strain - Cstrain;

    if (!(std::fabs(dStrain) < DBL_EPSILON)) {
      Tstrain = strain;
      if (Tstrain > 0.0) {  // check for a quick return
        Tstress = 0;
        Ttangent = 0;
      } else {
        TunloadSlope = CunloadSlope;
        const double tempStress = Cstress + TunloadSlope * Tstrain - TunloadSlope * Cstrain;

        if (strain <= Cstrain) {  // Material goes further into compression
          TminStrain = CminStrain;
          TendStrain = CendStrain;
          // reload()
          if (Tstrain <= TminStrain) {
            TminStrain = Tstrain;
            // envelope()
            if (Tstrain > epsc0) {
              const double eta = Tstrain / epsc0;
              Tstress = fpc * (2 * eta - eta * eta);
              const double Ec0 = 2.0 * fpc / epsc0;
              Ttangent = Ec0 * (1.0 - eta);
            } else if (Tstrain > epscu) {
              Ttangent = (fpc - fpcu) / (epsc0 - epscu);
              Tstress = fpc + Ttangent * (Tstrain - epsc0);
            } else {
              Tstress = fpcu;
              Ttangent = 0.0;
            }
            // unload()
            double tempStrain = TminStrain;
            if (tempStrain < epscu) tempStrain = epscu;
            const double eta = tempStrain / epsc0;
            double ratio = 0.707 * (eta - 2.0) + 0.834;
            if (eta < 2.0) ratio = 0.145 * eta * eta + 0.13 * eta;
            TendStrain = ratio * epsc0;
            const double temp1 = TminStrain - TendStrain;
            const double Ec0 = 2.0 * fpc / epsc0;
            const double temp2 = Tstress / Ec0;
            if (temp1 > -DBL_EPSILON) {  // temp1 should always be negative
              TunloadSlope = Ec0;
            } else if (temp1 <= temp2) {
              TendStrain = TminStrain - temp1;
              TunloadSlope = Tstress / temp1;
            } else {
              TendStrain = TminStrain - temp2;
              TunloadSlope = Ec0;
            }
          } else if (Tstrain <= TendStrain) {
            Ttangent = TunloadSlope;
            Tstress = Ttangent * (Tstrain - TendStrain);
          } else {
            Tstress = 0.0;
            Ttangent = 0.0;
          }
          if (tempStress > Tstress) {
            Tstress = tempStress;
            Ttangent = TunloadSlope;
          }
        } else if (tempStress <= 0.0) {  // Material goes TOWARD tension
          Tstress = tempStress;
          Ttangent = TunloadSlope;
        } else {  // Made it into tension
          Tstress = 0.0;
          Ttangent = 0.0;
        }
      }
    }

    trial[0] = TminStrain;
    trial[1] = TendStrain;
    trial[2] = TunloadSlope;
    trial[3] = Tstrain;
    trial[4] = Tstress;
    trial[5] = Ttangent;
    trial[6] = 1.0;
    stress = Tstress;
    tangent = Ttangent;
  }

  FEMORAX_HD static double initial_tangent(const Params& p) { return 2.0 * p.fpc / p.epsc0; }
  FEMORAX_HD static double committed_tangent(const Params& p, Strided<const double> committed) {
    return committed[6] != 0.0 ? committed[5] : 2 * p.fpc / p.epsc0;
  }
};

}  // namespace femorax
