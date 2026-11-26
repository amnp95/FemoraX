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
};

// The number of parts the setup fits (compile/pile_slice.hpp).
inline constexpr int kPileSliderParts = 14;

}  // namespace femorax
