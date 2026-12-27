#pragma once

// The law of a contact whose force is solved inside each explicit step (docs/design.md, "Contacts solved in the step"): two sides
// that may touch, press, stick, slide and part. FemoraX's own; no stiffness enters it.
//
// The force of the second side on the first: its part along the normal (pushing them apart, never pulling) and two tangential
// ones, at most mu times the normal one (Coulomb). With the gap g and the sliding d at the end of the step:
//   normal:     g >= 0, force[0] >= 0, one of them zero;
//   tangential: d = 0 while |(force[1], force[2])| <= mu force[0], else d against the force, which then has that length.
// The force that meets it is the fixed point of force = project(force - r (g, d)) for any r > 0 (one r for the normal part, one
// for both tangential ones): exec/solved_contacts.cpp iterates on it.

#include <cmath>

#include "physics/macros.hpp"

namespace femorax {

struct ContactLaw {
  // The admissible force nearest to `force`: the normal part first, then the tangential one with the normal part found.
  FEMORAX_HD static void project(double mu, double force[3]) {
    if (!(force[0] > 0.0)) {
      force[0] = force[1] = force[2] = 0.0;
      return;
    }
    const double limit = mu * force[0], t2 = force[1] * force[1] + force[2] * force[2];
    if (t2 <= limit * limit) return;
    const double scale = limit / std::sqrt(t2);
    force[1] *= scale;
    force[2] *= scale;
  }
  // Whether a force as project gives it lies on the friction limit: the contact slides (or is open).
  FEMORAX_HD static bool slides(double mu, const double force[3]) {
    const double limit = mu * force[0];
    return std::sqrt(force[1] * force[1] + force[2] * force[2]) >= limit * (1.0 - 1e-12);
  }
};

}  // namespace femorax
