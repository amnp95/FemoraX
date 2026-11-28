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
#include "io/model.hpp"
#include "compile/pile_table.hpp"
#include "physics/elements/std_brick.hpp"
#include "physics/interfaces/slider_chain.hpp"
#include "physics/materials/pressure_independ_multi_yield.hpp"

namespace femorax::compile {

struct PileSlicePush {
  std::vector<double> y;  // the section's displacement at each converged step
  std::vector<double> p;  // the soil's force on it per length of pile
  bool complete = true;   // false when a step did not converge even cut in 1,024 parts (the curve stops before it)
  int iterations = 0;     // Newton iterations in all (each one factorization), for timing the setup
  int failed_attempts = 0;  // attempts at a step that did not converge (each then cut in half)
};

// x, bricks: the slab (any brick mesh); axis: the global direction across the slab (0, 1 or 2), in which
// no node moves; section: the nodes that move with the pile, by `steps` (rising displacements) along the
// unit vector dir (perpendicular to axis); held[node]: 1 for the nodes that do not move; thickness: the
// slab's, to give the force per length; measured: the nodes whose force is reported (the whole section
// when absent: with two piles' sections moved together, one of them); element: the slab's element (stdBrick's eight points lock under
// the soil's volume-preserving plastic flow; SSPbrick's one point does not).
PileSlicePush pile_slab_push(const std::vector<std::array<double, 3>>& x, const std::vector<BrickNodes>& bricks,
                             const PressureIndependMultiYieldInput& soil, const std::vector<std::int32_t>& section,
                             const std::vector<char>& held, int axis, const std::array<double, 3>& dir, double thickness,
                             const std::vector<double>& steps, PileSoilElement element = PileSoilElement::StdBrick,
                             const std::vector<std::int32_t>* measured = nullptr);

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

// The same for a confined soil (PressureDependMultiYield, sand): the model's own material, the slice
// first brought to the vertical effective stress sigma_v (compression positive) of its depth with the
// lateral stress K0 sigma_v of the material's elastic stage (the slab's thickness along `axis` taken
// as vertical), then the plastic stage, then pushed (or loaded through `mean`).
PileSlicePush pile_slab_push(const std::vector<std::array<double, 3>>& x, const std::vector<BrickNodes>& bricks, const io::NDMaterial& soil,
                             double sigma_v, const std::vector<std::int32_t>& section, const std::vector<char>& held, int axis,
                             const std::array<double, 3>& dir, double thickness, const std::vector<double>& steps,
                             PileSoilElement element = PileSoilElement::StdBrick);
PileSlicePush pile_slab_load(const std::vector<std::array<double, 3>>& x, const std::vector<BrickNodes>& bricks, const io::NDMaterial& soil,
                             double sigma_v, const std::vector<PileMeanWeight>& mean, const std::vector<char>& held, int axis,
                             const std::array<double, 3>& dir, double thickness, const std::vector<double>& forces,
                             PileSoilElement element = PileSoilElement::StdBrick);

// The softening of the missing flexibility with the force per length: at each force of the fine curve,
// (the fine slice's secant flexibility - the coarse slice's at the same force) / (the same in the first,
// elastic step). 1 at small forces, rising as the soil the coarse bricks cannot resolve yields.
struct PileSoftening {
  std::vector<double> p, factor;
};
PileSoftening pile_softening(const PileSlicePush& fine, const PileSlicePush& coarse);

// A block of yielding soil for the setup's host models and their tests: stdBrick elements with
// PressureIndependMultiYield soils (one, or one per brick for layers; plastic stage), their state held here. evaluate: the nodal forces
// (3 a node, added to f) and, when asked, the tangent's entries, from the committed state at the
// displacements u; commit: the last evaluation's state becomes the committed one. skip[brick]: left out.
class PileSoilBlock {
 public:
  PileSoilBlock(std::vector<std::array<double, 3>> x, std::vector<BrickNodes> bricks, const PressureIndependMultiYieldInput& soil,
                std::vector<char> skip = {});
  // Layers: soils[soil_of[brick]] for each brick.
  PileSoilBlock(std::vector<std::array<double, 3>> x, std::vector<BrickNodes> bricks, const std::vector<PressureIndependMultiYieldInput>& soils,
                std::vector<int> soil_of, std::vector<char> skip = {});
  void evaluate(const std::vector<double>& u, std::vector<double>& f, std::vector<PileTriplet>* tangent);
  void commit() { committed_ = trial_; }
  std::size_t nodes() const { return x_.size(); }

 private:
  std::vector<std::array<double, 3>> x_;
  std::vector<BrickNodes> bricks_;
  std::vector<char> skip_;
  std::vector<StdBrick<PressureIndependMultiYield<20>>::Params> params_;
  std::vector<int> soil_of_;
  std::vector<double> committed_, trial_;
};

// Step 7, the fit: the chain (physics/interfaces/slider_chain.hpp) of a pile node and lateral direction
// from a softening curve. The node's spring alone gives the stretch F0 x force (F0: the missing
// flexibility's own term for that node and direction); the soil's yielding adds
// (factor(p) - 1) F0 x force, p the force per length (force / tributary length). The chain's thresholds
// are that curve's points at fixed multiples of cohesion x diameter, and each part's compliance the
// increase of the curve's slope there (a decrease is left out: the chain can only soften). neighbour:
// a factor on the curve (pile_neighbour_factor over the pile's neighbours), 1 for a pile alone.
// Beyond the curve's last force its last factor is used.
void pile_slider_chain(const PileSoftening& curve, double cohesion_times_diameter, double tributary, double missing_flexibility,
                       double neighbour, SliderChain<kPileSliderParts>::Params& chain);

// Step 6: a neighbour in line with the load softens a pile further once the soil yields. The elastic
// part of that is carried by the model's own bricks; what is tabulated is the rest: two sections a
// spacing apart, one behind the other, pushed together through a fine slab, against one section alone:
// (displacement of the pair / of the single one at the same force on a section) / (the same in the
// first, elastic step). The slab scales with the diameter, so a table belongs to a soil, not a pile.
struct PileNeighbourTable {
  std::vector<double> spacing;  // centre to centre, in diameters, rising
  std::vector<double> force;    // per length, over cohesion x diameter, rising
  std::vector<double> factor;   // [spacing index * force.size() + force index], >= 1 as a rule
};
PileNeighbourTable pile_neighbour_table(const PressureIndependMultiYieldInput& soil, const std::vector<double>& spacings,
                                        const std::vector<double>& forces);
// The factor on a pile's softening from one neighbour: the table's value (linear in spacing and force;
// 1 beyond the largest spacing, the nearest value below the smallest and outside the forces) to the
// power cos^2 of the angle between the line of the two piles and the direction of the force: all of
// it in line, none side by side.
double pile_neighbour_factor(const PileNeighbourTable& table, double spacing_in_diameters, double force_over_cd, double cos2);

}  // namespace femorax::compile