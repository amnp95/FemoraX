#pragma once

// The pile-soil interface, compile step, step 4 (docs/design.md, "Embedded piles"): the soil's
// flexibility on a pile, measured twice on the pile's patch: through small bricks (the nodes inside the
// pile tied to its cross-sections) and through the patch's own bricks (loaded through the pile nodes'
// shadows). Their difference is what the coarse bricks cannot show; its inverse is the spring table.
// Host code, run once before the analysis; the patch problems are assembled and factorized with Eigen
// (CLAUDE.md, "Conventions": the one exception to "Eigen in tests only"). No Eigen type leaves the .cpp.
//
// A pile node without soil (a free length above the ground: no tied node, no shadow) has zero rows in
// both flexibilities and in the table; the table is over the other nodes.
//
// A flexibility is a dense symmetric matrix of 6 n rows (n pile nodes; per node the global
// displacements x, y, z and rotations about x, y, z), stored by rows.

#include <cstdint>
#include <stdexcept>
#include <vector>

#include "compile/pile_interface.hpp"
#include "compile/pile_patch.hpp"

namespace femorax::compile {

// The small bricks' soil (stdBrick with ElasticIsotropic, each with its parent's E and nu: [brick of the
// patch]); the tied nodes follow the pile's cross-sections as an Euler-Bernoulli beam's (cubic deflection
// between the pile nodes, the section turning with its slope; axial and twist linear); nodes on the
// patch's cut faces are held; bricks whose nodes are all tied are left out. The result is the inverse of
// the soil's stiffness condensed onto the pile nodes.
std::vector<double> pile_fine_flexibility(const PatchRefinement& refinement, const std::vector<double>& E,
                                          const std::vector<double>& nu, const std::vector<Point3>& pile_nodes,
                                          const std::vector<PileTiedNode>& tied);

// The tie of a fine patch: the small nodes' displacements u (3 a node) from the unknowns
// [the pile's DOFs (6 a pile node); the free small nodes' (3 each)], u = T q. Tied nodes follow the
// pile's cross-sections as an Euler-Bernoulli beam's; nodes on the cut faces are held (no entry).
struct PileTie {
  std::vector<PileTriplet> T;         // rows 3 x small nodes, columns 6 x pile nodes + 3 x free nodes
  std::vector<std::int32_t> free_of;  // [small node]: its index among the free nodes, or -1
  std::int32_t free_count = 0;
  std::vector<char> inside;           // [small brick]: 1 when all its nodes are tied (left out of the soil)
};
PileTie pile_tie(const PatchRefinement& refinement, const std::vector<Point3>& pile_nodes, const std::vector<PileTiedNode>& tied);

// Which small nodes count as inside the pile. The pile is round and the small bricks are not, so the
// tied nodes form a staircase circle: with the nodes within R it is a little thin (the soil comes out
// too soft), with the nodes within R + a quarter brick a little fat (too stiff), each by about the
// same amount, first order in the brick's size (docs/design.md, "The cuts placed on the pile").
// Mean, the default, is the mean of those two flexibilities: within 1.5 % of the limit for bricks of
// R / 2 to R / 6 in the head's sideways term, at the price of two condensations a pile. The others stay
// for comparisons and for a later choice (smaller bricks, a fitted tie, weights at the rim).
enum class PileTieRule {
  Mean,          // the mean of Within and QuarterBrick (the default)
  Within,        // nodes within R
  QuarterBrick,  // nodes within R + a quarter of a small brick
  HalfBrick,     // nodes within R + half a small brick (the rule of the Python study)
};
// The fine flexibility with the tied nodes chosen by a rule. small_brick: the small bricks' size across
// the pile (pile_small_brick).
std::vector<double> pile_fine_flexibility(const PatchRefinement& refinement, const std::vector<double>& E,
                                          const std::vector<double>& nu, const std::vector<Point3>& pile_nodes,
                                          double radius, double small_brick, PileTieRule rule = PileTieRule::Mean,
                                          const std::vector<char>* embedded_segments = nullptr);

// The element of the model's own bricks. The coarse flexibility must come from the element the run
// uses (SSPbrick's one point with its stabilization is softer than stdBrick's eight points); the fine
// patch always uses stdBrick.
enum class PileSoilElement { StdBrick, SSPbrick };

// The patch's own bricks: F = P K^-1 P^T, P the shadows' weights (their brick_node ids are mesh nodes),
// the mesh nodes in `held` fixed.
// A mesh node of the patch tied to the pile's cross-sections (the section tie of a segment where the mesh
// resolves the pile): its displacement in direction dir is sum weight x the pile DOF col (6 x node + DOF).
struct PileCoarseTie {
  std::int32_t node = -1;
  int dir = 0;
  std::vector<std::pair<int, double>> terms;
};
// With `tie`, the coarse patch has those nodes following the pile's sections, the pile's DOFs free and
// unloaded (no beam): the spring of the other pile nodes is then measured against a coarse model that
// already has the tie (docs/design.md, "The section tie").
std::vector<double> pile_coarse_flexibility(const std::vector<std::array<double, 3>>& mesh_x,
                                            const std::vector<BrickNodes>& mesh_bricks,
                                            const std::vector<std::int32_t>& patch, const std::vector<double>& E,
                                            const std::vector<double>& nu, const std::vector<std::int32_t>& held,
                                            const std::vector<PileShadow>& shadows, std::size_t pile_node_count,
                                            PileSoilElement element = PileSoilElement::StdBrick,
                                            const std::vector<PileCoarseTie>* tie = nullptr);

// The spring table of a pile: K = (fine - coarse)^-1 between its nodes' 6 DOFs and their shadows, as its
// Cholesky factor cut to a band along the pile: K_b = L_b L_b^T, positive definite whatever is dropped
// (cutting the flexibility or K itself is not: docs/design.md, step 0). band_nodes: the entries of L
// between DOFs of nodes further apart are dropped; negative: the whole table.
struct PileSpringTable {
  std::size_t n = 0;      // 6 x the pile's nodes
  std::vector<double> L;  // lower triangle, by rows, n x n (zeros outside the band)
  std::vector<double> K;  // L L^T, by rows
  std::vector<char> active;  // [pile node]: 1 when the node has a spring (soil around it)
  int floored = 0;           // motions where the coarse bricks were already as soft as the fine soil
  int band = -1;             // the band it was cut to (nodes; -1: the whole table)
};
// When the missing flexibility is not positive in every motion (the coarse bricks as soft as the fine
// soil in a few motions), the motions below this fraction of the fine soil's smallest flexibility are
// raised to it. Measured (docs/design.md, "The connections along the pile"; distorted bricks, stdBrick and
// SSPbrick): 0.3 with a band of kPileFlooredBand nodes or more keeps the pile within 3 % and its shear
// smooth; 0.01 (nearly a tie) needed the whole table (the band's Cholesky factor carries the stiff
// motions far); 1.0 also raises legitimate small values (one case 10 % soft).
inline constexpr double kPileFlexibilityFloor = 0.3;
inline constexpr int kPileFlooredBand = 4;  // the band at least, when some motions were floored
PileSpringTable pile_spring_table(const std::vector<double>& fine, const std::vector<double>& coarse,
                                  std::size_t pile_node_count, int band_nodes, double floor_fraction = -1.0);

// A spring table as the run-time physics' parameters (physics/interfaces/pile_spring.hpp): the banded
// factor, the pile's frame and S; the sliders' chains are the caller's to fill (params.chain,
// params.sliders). The table must have been cut to kPileMaxBand nodes or fewer (its band is the run-time band).
template <class Spring>
typename Spring::Params pile_spring_params(const PileSpringTable& table, const std::vector<Point3>& pile_nodes) {
  typename Spring::Params p{};
  const std::size_t n = pile_nodes.size();
  if (table.n != 6 * n || n < 2 || n > static_cast<std::size_t>(Spring::MAX_NODES))
    throw std::invalid_argument("pile interface: a spring table of another size than its pile, or a pile with more nodes than the size class");
  p.n = static_cast<int>(n);
  p.band = table.band;
  if (p.band < 0 || p.band > Spring::LW / 6 - 1) throw std::invalid_argument("pile interface: a spring table not cut to the run-time form's band (kPileMaxBand)");
  p.sliders = 0;
  for (int i = 0; i < Spring::NSOILS; ++i) {
    p.slider_material[i] = -1;
    p.slider_stage[i] = 0;
  }
  pile_frame(pile_nodes.front(), pile_nodes.back(), p.e);
  for (std::size_t i = 0; i < 6 * n; ++i) {
    const auto j0 = static_cast<std::size_t>(Spring::first_column(p, static_cast<int>(i)));
    for (std::size_t j = 0; j <= i; ++j) {
      const double v = table.L[i * 6 * n + j];
      if (j >= j0) p.L[i * static_cast<std::size_t>(Spring::LW) + (j - j0)] = v;
      else if (v != 0.0) throw std::invalid_argument("pile interface: a spring table with entries outside the band of the run-time form");
    }
  }
  Spring::setup(p);
  return p;
}

// The mesh nodes of a refinement that lie on its cut faces (for `held` above).
std::vector<std::int32_t> held_mesh_nodes(const PatchRefinement& refinement);

}  // namespace femorax::compile
