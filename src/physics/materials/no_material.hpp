#pragma once

// No material: the pile-soil spring element's partner in the registry (docs/design.md, "Embedded
// piles", step 8). The spring's parameters are its own (one set a pile); this carries nothing.

#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

struct NoMaterial {
  static constexpr MaterialKind KIND = MaterialKind::None;
  static constexpr int NSTATE = 0;
  static constexpr int NSTRAIN = 1;
  static constexpr bool CONSTANT_TANGENT = false;
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::SymmetricPositiveSemidefinite;
  struct Params {
    int unused = 0;
  };
  FEMORAX_HD static double density(const Params&) { return 0.0; }
  FEMORAX_HD static void initial_tangent(const Params&, double (*D)[NSTRAIN]) { D[0][0] = 0.0; }
};

}  // namespace femorax
