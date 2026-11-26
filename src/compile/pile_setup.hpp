#pragma once

// The pile-soil interface, compile step, step 8b (docs/design.md, "Embedded piles"): from the model's
// interfaces to what the run needs. This part: each pile's nodes (from its beam elements' chain), its
// surface points in the bricks, and its shadows as virtual 6-DOF nodes whose values are weighted sums
// of the bricks' nodal displacements (io::WeightedDof). A pile node without soil around it (a free
// length above the ground) gets a virtual node with its six DOFs fixed (its spring rows are zero).
// Host code; nothing here uses Kokkos.

#include <cstdint>
#include <vector>

#include "compile/pile_interface.hpp"
#include "io/model.hpp"

namespace femorax::compile {

struct PileOfInterface {
  std::size_t interface = 0;
  std::vector<std::int32_t> nodes;    // the pile's node tags, from its head
  std::vector<std::int32_t> shadows;  // the virtual nodes' tags, one per pile node
  std::vector<Point3> x;              // the pile nodes' coordinates
  std::vector<char> embedded;         // [segment]: wholly in the soil
};

// Adds the virtual nodes, their weighted DOFs and the fixes to `model`; returns the piles. Refused: a
// pile element that is not a beam, a chain that branches or is not straight, a pile with no segment in
// the soil, a radius that is not positive.
std::vector<PileOfInterface> add_pile_shadows(io::Model& model);

}  // namespace femorax::compile
