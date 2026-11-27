#pragma once

// The pile-soil interface, compile step, step 3 (docs/design.md, "Embedded piles"): the patch of
// bricks around a pile and what its refinement into small bricks needs to know about the mesh.
// Host code; nothing here uses Kokkos.
//
//   - patch_bricks: the bricks that hold a pile's surface points and `rings` rings of neighbours
//     around them (a neighbour shares at least one node), so also the bricks below the tip;
//   - brick_sheets: in a mesh of 8-node bricks of any shape and node order, the edges that must be cut
//     alike. Cutting one edge of a brick into pieces cuts the three edges parallel to it in the same
//     brick, and through shared faces the parallel edges of its neighbours: such a family of edges is a
//     "sheet" (a layer of bricks one brick thick). Every local direction of every brick belongs to one
//     sheet; `flip` says whether the direction runs against the sheet's orientation, so a grading (fine
//     near the pile) can be laid along a sheet consistently from brick to brick. A sheet that meets
//     itself with opposite orientations (`twisted`) can only be cut symmetrically.

#include <array>
#include <cstdint>
#include <set>
#include <vector>

#include "compile/pile_interface.hpp"

namespace femorax::compile {

using BrickNodes = std::array<std::int32_t, 8>;  // stdBrick / SSPbrick node order

// Sorted, without repetition. seed: indices of bricks (as the bricks of a pile's surface points).
std::vector<std::int32_t> patch_bricks(const std::vector<BrickNodes>& bricks, const std::vector<std::int32_t>& seed,
                                       int rings);
// The same with the bricks of each node found once (a mesh's adjacency, for many patches of one mesh).
struct BrickAdjacency {
  std::vector<std::int32_t> start, bricks;  // node n's bricks: bricks[start[n] .. start[n + 1])
};
BrickAdjacency brick_adjacency(const std::vector<BrickNodes>& bricks);
std::vector<std::int32_t> patch_bricks(const std::vector<BrickNodes>& bricks, const BrickAdjacency& adjacency, const std::vector<std::int32_t>& seed,
                                       int rings);

struct BrickSheets {
  std::int32_t count = 0;
  std::vector<std::int32_t> sheet;  // [3 * brick + d]: the sheet of local direction d (0: xi, 1: eta, 2: zeta)
  std::vector<std::int8_t> flip;    // [3 * brick + d]: 1 when +d runs against the sheet's orientation
  std::vector<std::int8_t> twisted; // [sheet]: 1 when the sheet has no consistent orientation
};
BrickSheets brick_sheets(const std::vector<BrickNodes>& bricks);

// The refinement of a patch into small bricks. cuts[s]: where sheet s is cut, 0 = t_0 < t_1 < ... < 1 in
// the sheet's orientation (a brick whose direction is flipped is cut at 1 - t); a twisted sheet needs
// symmetric cuts. Every small brick lies inside one brick of the patch (its `parent`) and has the
// parent's shape functions restricted to it, so the small bricks fill the patch exactly and nodes on
// shared faces coincide (they are merged).
struct PatchRefinement {
  std::vector<std::array<double, 3>> x;   // the small nodes
  std::vector<BrickNodes> bricks;         // the small bricks, node ids into x (stdBrick order)
  std::vector<std::int32_t> parent;       // [small brick]: its brick, an index into `patch`
  std::vector<std::int32_t> coarse_node;  // [small node]: the mesh node at the same place, or -1
  std::vector<std::int8_t> on_cut;        // [small node]: 1 on a face shared with a brick outside the patch
                                          // (where the patch is held); the mesh's own boundary is 0
};
// mesh_x, mesh_bricks: the whole mesh; patch: sorted brick indices; sheets: brick_sheets of the patch's
// bricks in the order of `patch`; held_faces: faces (their four node ids, sorted) to hold too, as the
// model's fixed faces.
PatchRefinement refine_patch(const std::vector<std::array<double, 3>>& mesh_x, const std::vector<BrickNodes>& mesh_bricks,
                             const std::vector<std::int32_t>& patch, const BrickSheets& sheets,
                             const std::vector<std::vector<double>>& cuts,
                             const std::set<std::array<std::int32_t, 4>>* held_faces = nullptr);

// The cuts of every sheet of a pile's patch: small bricks of h_near across the pile where it crosses a
// layer (its surface points' extent in the layer, plus half a small brick), of h_along along it (h_near
// again towards a head or a tip inside the patch), and growing with the distance from the pile elsewhere (size = h + growth * distance, never above the
// layer's own thickness). points: the pile's surface points, located in the whole mesh (their `brick`
// an index into mesh_bricks). Across the pile the cuts pass through its axis and every R / m from it
// (m = ceil(R / h_near)), and along it through its head and tip when they lie inside a layer, so the
// small nodes sit on the axis, at the radius and on the tip plane whatever the size. A twisted sheet
// gets symmetric cuts instead.
struct PatchCutOptions {
  double h_near = 0.0;   // across the pile (a third to a half of its radius)
  double h_along = 0.0;  // along the pile
  double growth = 0.5;
};
std::vector<std::vector<double>> patch_cuts(const std::vector<std::array<double, 3>>& mesh_x,
                                            const std::vector<BrickNodes>& mesh_bricks,
                                            const std::vector<std::int32_t>& patch, const BrickSheets& sheets,
                                            const std::vector<Point3>& pile_nodes, double radius,
                                            const std::vector<PileSurfacePoint>& points, const PatchCutOptions& options);

// An entry of a sparse matrix handed between the setup's host functions.
struct PileTriplet {
  std::int32_t row = 0, col = 0;
  double value = 0.0;
};

// The cuts of a patch refined for several piles: sheet by sheet the union of each pile's cuts, a cut
// closer than min_gap (a fraction of the sheet's thickness) to the one kept before it left out (the
// first set's cuts win), 0 and 1 always kept.
std::vector<std::vector<double>> merge_patch_cuts(const std::vector<std::vector<double>>& first,
                                                  const std::vector<std::vector<double>>& second, double min_gap);

// The size of the small bricks across the pile that patch_cuts makes: R / m, m = ceil(R / h_near).
double pile_small_brick(double radius, double h_near);

// The small nodes that move with the pile's cross-sections: those within radius + margin of the axis,
// between the pile's first and last node (the tip section included). x = axis point + r. With
// embedded_segments (pile_embedded_segments) only the nodes along those segments: the soil along a
// segment that the ground surface cuts is left out, as its upper node has no shadow.
struct PileTiedNode {
  std::int32_t node = -1;     // index into x
  std::int32_t segment = 0;   // between pile nodes segment and segment + 1
  double s = 0.0;             // 0 at the segment's first node, 1 at its second
  Point3 r{};                 // from the axis to the node (perpendicular to the axis)
};
// end_tolerance: nodes up to that far beyond the head or the tip along the axis belong to the end
// section (on distorted bricks the cut through the tip follows the bricks' shape, so the tip's layer of
// small nodes is not exactly on the tip's plane: without it the tip section can lose its nodes and turn
// freely; docs/design.md, "The connections along the pile").
std::vector<PileTiedNode> pile_tied_nodes(const std::vector<std::array<double, 3>>& x,
                                          const std::vector<Point3>& pile_nodes, double radius, double margin,
                                          const std::vector<char>* embedded_segments = nullptr, double end_tolerance = 0.0);

// The two nodes (local indices) of the four edges of local direction d, each from its - end to its + end.
inline constexpr int kBrickEdges[3][4][2] = {{{0, 1}, {3, 2}, {4, 5}, {7, 6}},
                                            {{0, 3}, {1, 2}, {4, 7}, {5, 6}},
                                            {{0, 4}, {1, 5}, {2, 6}, {3, 7}}};

}  // namespace femorax::compile
