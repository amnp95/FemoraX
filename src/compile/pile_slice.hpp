#pragma once

// The pile-soil interface, compile step, step 5 (docs/design.md, "Embedded piles"): a slice of yielding
// soil pushed by the pile's cross-section. A slab of bricks one brick thick, the displacement across
// it held (plane strain), the nodes of the pile's section moved together step by step, the soil
// FemoraX's own PressureIndependMultiYield in stdBrick elements (plastic stage from the start). The
// force per length of pile against the displacement is the curve the springs' sliders are fitted to.
// Host code with Eigen (Newton with a sparse factorization per iteration), run once before the analysis.

#include <array>
#include <cstdint>
#include <vector>

#include "compile/pile_patch.hpp"
#include "compile/pile_table.hpp"
#include "physics/materials/pressure_independ_multi_yield.hpp"

namespace femorax::compile {

struct PileSlicePush {
  std::vector<double> y;  // the section's displacement at each converged step
  std::vector<double> p;  // the soil's force on it per length of pile
  bool complete = true;   // false when a step did not converge even cut in 1,024 parts (the curve stops before it)
};

// x, bricks: the slab (any brick mesh); axis: the global direction across the slab (0, 1 or 2), in which
// no node moves; section: the nodes that move with the pile, by `steps` (rising displacements) along the
// unit vector dir (perpendicular to axis); held[node]: 1 for the nodes that do not move; thickness: the
// slab's, to give the force per length; element: the slab's element (stdBrick's eight points lock under
// the soil's volume-preserving plastic flow; SSPbrick's one point does not).
PileSlicePush pile_slab_push(const std::vector<std::array<double, 3>>& x, const std::vector<BrickNodes>& bricks,
                             const PressureIndependMultiYieldInput& soil, const std::vector<std::int32_t>& section,
                             const std::vector<char>& held, int axis, const std::array<double, 3>& dir, double thickness,
                             const std::vector<double>& steps, PileSoilElement element = PileSoilElement::StdBrick);

// The coarse slice: the slab's own bricks, loaded through the mean displacement of the pile's section
// (as the spring loads the model's bricks through the shadow). forces: rising forces per length; the
// result's y is the mean displacement along dir.
struct PileMeanWeight {
  std::int32_t node = -1;
  double weight = 0.0;
};
// The mean over the pile's surface points (those in a brick): weights adding up to one.
std::vector<PileMeanWeight> pile_section_mean(const std::vector<PileSurfacePoint>& points, const std::vector<BrickNodes>& bricks);
PileSlicePush pile_slab_load(const std::vector<std::array<double, 3>>& x, const std::vector<BrickNodes>& bricks,
                             const PressureIndependMultiYieldInput& soil, const std::vector<PileMeanWeight>& mean,
                             const std::vector<char>& held, int axis, const std::array<double, 3>& dir, double thickness,
                             const std::vector<double>& forces, PileSoilElement element = PileSoilElement::StdBrick);

// The softening of the missing flexibility with the force per length: at each force of the fine curve,
// (the fine slice's secant flexibility - the coarse slice's at the same force) / (the same in the first,
// elastic step). 1 at small forces, rising as the soil the coarse bricks cannot resolve yields.
struct PileSoftening {
  std::vector<double> p, factor;
};
PileSoftening pile_softening(const PileSlicePush& fine, const PileSlicePush& coarse);

}  // namespace femorax::compile
