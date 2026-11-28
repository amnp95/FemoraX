#pragma once

// The pile-soil interface, compile step, step 8b (docs/design.md, "Embedded piles"): from the model's
// interfaces to what the run needs. This part: each pile's nodes (from its beam elements' chain), its
// surface points in the bricks, and its shadows as virtual 6-DOF nodes whose values are weighted sums
// of the bricks' nodal displacements (io::WeightedDof). A pile node without soil around it (a free
// length above the ground) gets a virtual node with its six DOFs fixed (its spring rows are zero).
// Host code; nothing here uses Kokkos.

#include <cstdint>
#include <string>
#include <vector>

#include "compile/pile_interface.hpp"
#include "compile/pile_slice.hpp"
#include "io/model.hpp"

namespace femorax::compile {

struct PileOfInterface {
  std::size_t interface = 0;
  std::vector<std::int32_t> nodes;    // the pile's node tags, from its head
  std::vector<std::int32_t> shadows;  // the virtual nodes' tags, one per pile node
  std::vector<Point3> x;              // the pile nodes' coordinates
  std::vector<char> embedded;         // [segment]: wholly in the soil
  std::vector<std::string> warnings;  // from add_pile_springs: the node spacing, piles of other interfaces nearby
  std::vector<std::string> notes;     // what the setup did, for the run summary (the soil mass taken off)
  bool table_reused = false;          // its patch problem was an earlier pile's, translated (add_pile_springs)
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
// angle is refused). Piles of one interface soften each other's sliders by the neighbour factor (step 6:
// each neighbour's in-line part, cos^2 of the angle between the line of the two piles and the slider's
// axis). Warnings (PileOfInterface::warnings): piles of different interfaces closer than 6 diameters
// (they do not see each other's yielding), and a node spacing outside the node-spacing study's rule
// (docs/design.md: longer than a quarter of the pile's active length D (E_pile / E_soil)^(2/7), elastic
// sections only, or than 1.5 times the soil bricks' size along the pile), and soil bricks narrower than
// the pile's diameter (the method is for bricks larger than the pile). Refused: a
// PressureDependMultiYield brick in a patch, bricks of both element types in one patch, a pile with more
// nodes than the size class (io::kPileSpringNodes).
struct PileSetupOptions {
  // The neighbour factor (step 6) for piles of one interface in yielding soil: on by default.
  bool neighbours = true;
  // A neighbour table for every soil (tests); without one it is computed once per soil
  // (pile_neighbour_table at 2, 3, 4, 6 D and 2 to 10 c D: about 2 minutes in a release build).
  const PileNeighbourTable* neighbour_table = nullptr;
  // The spring's size class at least this (16, 32 or 64; tests): 0 takes the smallest that holds the pile.
  int min_class = 0;
  // Threads for the distinct patch problems: 0 takes the machine's, at most 16 (each problem holds a sparse
  // factorization); the results are the same for any number.
  int threads = 0;
  // Take the soil mass the coarse bricks hold in the piles' volume off those bricks (docs/design.md, "The
  // soil mass in the pile's volume"): on by default; the run summary names the mass taken off.
  bool remove_soil_mass = true;
  // The spring's band in pile nodes (tests): 0 takes the setup's rule (about one soil brick, 2 to 8).
  int band = 0;
  // Rings of bricks around a pile's own bricks in its patch (tests; 1 by default).
  int rings = 1;
  // The shadows' weights (tests): false takes the plain hat-weighted mean instead of the dual one.
  bool dual_shadows = true;
  // An experiment (tests; off by default): soil of PressureDependMultiYield around a pile taken as elastic
  // with its moduli at the geostatic confinement of each brick's centre, Gref (p' / pref)^d and the same for
  // the bulk modulus, p' = gamma z (1 + 2 K0) / 3 below the highest brick node, gamma the brick's own
  // vertical body force and K0 = nu / (1 - nu) of the reference moduli; the sliders from the sand's own
  // curve at each pile node's depth (pile_slab_push with the material and sigma_v; docs/design.md, "Sand
  // around a pile"). Off by default until it is verified against fine sand models.
  bool pressure_dependent_elastic = false;
  // Sliders on the springs of yielding soils (true); false: the elastic spring alone (a test option, to
  // tell the sliders' share of a result from the elastic table's).
  bool sliders = true;
  // Notes the fine and coarse soils' sideways flexibilities at each pile node (a test option).
  bool report_flexibilities = false;
  // A pile whose bricks are narrower than its diameter (the mesh resolves the pile, as in Femora's
  // examples) gets its cross-sections tied to the soil nodes inside its circle (each follows the section
  // as an Euler-Bernoulli beam's, within R + a quarter of a brick; the bricks inside the pile left out)
  // instead of a spring, which has nothing to add there (docs/design.md, "The section tie"). Off by default
  // until decided with the user; the bricks narrower than the pile are warned about either way.
  bool section_tie_when_resolved = false;
  // Where the section tie takes over: bricks across the pile narrower than this fraction of its diameter
  // (Femora's lateral pile, bricks of 0.4 D: the section tie within 3 % of the judge; a shaken pile on
  // bricks of 0.83 D: the spring within 2 %, the section tie 18 % high in the moment).
  double section_tie_below = 0.5;
  // Mixed piles (some segments in bricks narrower than section_tie_below of the diameter, some not):
  // false (the default) takes the spring for the whole pile; true ties the narrow segments and springs the
  // rest (an experiment: a funnel mesh, bricks 0.2 D at the head to 2 D at depth, gave head / moment 0.84 /
  // 0.83 of a refined judge mixed, 0.95 / 1.02 with the spring alone; docs/design.md, "The section tie").
  bool section_tie_partial = false;
};
// The model's pile interfaces are cleared once set up (run_model sets up a model that still has them).
std::vector<PileOfInterface> add_pile_springs(io::Model& model, const PileSetupOptions& options = {});
std::vector<PileOfInterface> add_pile_shadows(io::Model& model, bool dual_shadows);

}  // namespace femorax::compile
