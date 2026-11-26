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
#include <vector>

namespace femorax::compile {

using BrickNodes = std::array<std::int32_t, 8>;  // stdBrick / SSPbrick node order

// Sorted, without repetition. seed: indices of bricks (as the bricks of a pile's surface points).
std::vector<std::int32_t> patch_bricks(const std::vector<BrickNodes>& bricks, const std::vector<std::int32_t>& seed,
                                       int rings);

struct BrickSheets {
  std::int32_t count = 0;
  std::vector<std::int32_t> sheet;  // [3 * brick + d]: the sheet of local direction d (0: xi, 1: eta, 2: zeta)
  std::vector<std::int8_t> flip;    // [3 * brick + d]: 1 when +d runs against the sheet's orientation
  std::vector<std::int8_t> twisted; // [sheet]: 1 when the sheet has no consistent orientation
};
BrickSheets brick_sheets(const std::vector<BrickNodes>& bricks);

// The two nodes (local indices) of the four edges of local direction d, each from its - end to its + end.
inline constexpr int kBrickEdges[3][4][2] = {{{0, 1}, {3, 2}, {4, 5}, {7, 6}},
                                            {{0, 3}, {1, 2}, {4, 7}, {5, 6}},
                                            {{0, 4}, {1, 5}, {2, 6}, {3, 7}}};

}  // namespace femorax::compile
