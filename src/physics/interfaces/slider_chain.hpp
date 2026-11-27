#pragma once

// The slider of the pile-soil interface (docs/design.md, "Embedded piles", step 7): what the soil that
// the coarse bricks cannot resolve gives beyond its elastic flexibility once it yields. A chain of NP
// parts in series, each a spring (compliance c_j) held by a friction block (threshold lam_j) beside it:
// under the chain's force f a part moves only while |f - e_j / c_j| exceeds its threshold, and then
// e_j = c_j (f - lam_j sign). On first loading the chain's stretch is piecewise linear in the force
// with a new part joining at each threshold; after any number of reversals it follows Masing's rules
// (unloading curves twice the first-loading one), with no rule written for it.
//
// Not a port: FemoraX's own (OpenSees has no counterpart).
//
// State (NP doubles per buffer; zeros are the unloaded chain): the parts' stretches e_j.

#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/macros.hpp"

namespace femorax {

template <int NP>
struct SliderChain {
  static constexpr int NPARTS = NP;
  static constexpr int NSTATE = NP;

  struct Params {
    double c[NP];    // compliances (stretch per force); 0: no part
    double lam[NP];  // friction thresholds (forces), rising
  };

  // The chain's stretch under `force` from the committed stretches, and its tangent compliance
  // (d stretch / d force: the sum of the moving parts' compliances). trial may be the committed
  // buffer itself only if the caller wants the state advanced in place.
  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial, double force,
                                double& stretch, double& compliance) {
    stretch = 0.0;
    compliance = 0.0;
    for (int j = 0; j < NP; ++j) {
      double e = committed[j];
      if (p.c[j] > 0.0) {
        const double sf = force - e / p.c[j];  // the force on the friction block
        if (sf > p.lam[j]) {
          e = p.c[j] * (force - p.lam[j]);
          compliance += p.c[j];
        } else if (sf < -p.lam[j]) {
          e = p.c[j] * (force + p.lam[j]);
          compliance += p.c[j];
        }
      }
      trial[j] = e;
      stretch += e;
    }
  }

  // The chain in the lateral plane (approved by the user, 2026-11-27): the force and the parts'
  // stretches are 2-vectors, each friction block slides when the length of its force exceeds its
  // threshold, along that force (a circular threshold): e_j = c_j (f - lam_j n), n = s / |s|,
  // s = f - e_j / c_j. Along one axis it is update() exactly. State: the x parts in committed_x,
  // the y parts in committed_y. compliance: d stretch / d force, 2 x 2, symmetric.
  FEMORAX_HD static void update_plane(const Params& p, Strided<const double> committed_x, Strided<const double> committed_y, Strided<double> trial_x,
                                      Strided<double> trial_y, const double force[2], double stretch[2], double compliance[2][2]) {
    stretch[0] = stretch[1] = 0.0;
    compliance[0][0] = compliance[0][1] = compliance[1][0] = compliance[1][1] = 0.0;
    for (int j = 0; j < NP; ++j) {
      double ex = committed_x[j], ey = committed_y[j];
      if (p.c[j] > 0.0) {
        const double sx = force[0] - ex / p.c[j], sy = force[1] - ey / p.c[j];
        const double len = std::sqrt(sx * sx + sy * sy);
        if (len > p.lam[j]) {
          const double nx = sx / len, ny = sy / len, r = p.lam[j] / len;
          ex = p.c[j] * (force[0] - p.lam[j] * nx);
          ey = p.c[j] * (force[1] - p.lam[j] * ny);
          // c_j (I - r (I - n n^T))
          compliance[0][0] += p.c[j] * (1.0 - r * (1.0 - nx * nx));
          compliance[1][1] += p.c[j] * (1.0 - r * (1.0 - ny * ny));
          compliance[0][1] += p.c[j] * r * nx * ny;
          compliance[1][0] += p.c[j] * r * nx * ny;
        }
      }
      trial_x[j] = ex;
      trial_y[j] = ey;
      stretch[0] += ex;
      stretch[1] += ey;
    }
  }
};

// The number of parts the setup fits (compile/pile_slice.hpp).
inline constexpr int kPileSliderParts = 14;

}  // namespace femorax
