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

namespace femorax::compile {

// Step 8b, the rest: add_pile_shadows, then each pile's spring: its patch (its bricks and one ring of
// neighbours; the model's fixed faces held), the patch refined (small bricks of R / 2 across the pile,
// the pile's shortest segment along it), the two flexibilities with the default tie rule, the table cut
// to the run-time band, and one element of type PileSpring (its nodes the pile's and their shadows,
// padded to the size class by repeating the last; its parameters the PileSpring Params as bytes) with
// one material without data. The soil's moduli from the bricks' materials: ElasticIsotropic, or a
// PressureIndependMultiYield's G and K, with the sliders fitted to
// slices of that soil (a slab of 3 x 3 of the node's brick's plan size; cohesive soils only: a friction
// angle is refused; no neighbour factor yet). Refused: a
// PressureDependMultiYield brick in a patch, bricks of both element types in one patch, a pile with more
// nodes than the size class (io::kPileSpringNodes).
std::vector<PileOfInterface> add_pile_springs(io::Model& model);

}  // namespace femorax::compile
