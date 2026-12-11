#pragma once

// The pile-soil interface, compile step (docs/design.md, "Embedded piles"), step 1: points on the
// surface of a straight pile and the brick each of them lies in, for 8-node bricks of any shape.
// Host code; nothing here uses Kokkos.
//
//   - pile_frame: an orthonormal frame with its first axis along the pile;
//   - pile_surface_points: on the cylinder of each pile segment, n_along Gauss-Legendre points along
//     it and n_around equal sectors around it (their mid angles); the weights add up to the
//     cylinder's area 2 pi R L;
//   - BrickSearch: the brick that holds a point (bins over the bricks' bounding boxes, then the
//     natural coordinates by Newton, compile/linear_constraints.hpp); a point on a face shared by
//     two bricks goes to the one with the lower index, so the result does not depend on the order
//     of the search;
//   - locate_surface_points: brick, natural coordinates and shape functions of every point; a point
//     in no brick (a pile's free length above the ground) keeps brick = -1.

#include <array>
#include <cstdint>
#include <vector>

namespace femorax::compile {

using Point3 = std::array<double, 3>;
using Brick8 = std::array<Point3, 8>;  // stdBrick / SSPbrick node order

struct PileSurfacePoint {
  std::int32_t segment = 0;  // between pile nodes segment and segment + 1
  double s = 0.0;            // position in the segment: 0 at its first node, 1 at its second
  double theta = 0.0;        // angle around the pile, from the frame's second axis towards its third
  Point3 x{};                // coordinates
  Point3 r{};                // x minus its point on the axis (length: the radius)
  double weight = 0.0;       // the surface area the point stands for
  std::int32_t brick = -1;   // index in the list given to BrickSearch; -1: in no brick
  Point3 xi{};               // natural coordinates in that brick
  std::array<double, 8> N{}; // its shape functions there
};

// e[0]: the unit vector from a to b; e[1], e[2]: perpendicular unit vectors, right-handed. e[1]
// is the global axis least aligned with the pile, made perpendicular to it (a fixed rule, so the
// frame is the same on every machine).
void pile_frame(const Point3& a, const Point3& b, double e[3][3]);

// True when every node lies within tol (a length) of the line through the first and last node.
bool pile_is_straight(const std::vector<Point3>& nodes, double tol);

// n_along: 1 to 5 (Gauss-Legendre); n_around: at least 3.
std::vector<PileSurfacePoint> pile_surface_points(const std::vector<Point3>& nodes, double radius, int n_around,
                                                  int n_along);

class BrickSearch {
 public:
  explicit BrickSearch(std::vector<Brick8> bricks);
  // The brick that holds x, its natural coordinates and shape functions; -1 when none does.
  std::int32_t locate(const Point3& x, Point3& xi, std::array<double, 8>& N) const;
  std::size_t size() const { return bricks_.size(); }

 private:
  std::int64_t bin_of(int i, int j, int k) const { return (static_cast<std::int64_t>(i) * n_[1] + j) * n_[2] + k; }
  std::vector<Brick8> bricks_;
  std::vector<Point3> lo_, hi_;  // each brick's bounding box
  Point3 origin_{};
  double cell_ = 1.0;
  int n_[3] = {1, 1, 1};
  std::vector<std::int64_t> start_;    // bins in CSR form
  std::vector<std::int32_t> members_;  // brick indices, ascending within a bin
};

void locate_surface_points(const BrickSearch& search, std::vector<PileSurfacePoint>& points);

// Step 2: the shadow of a pile node: the soil's mean displacement and mean rotation over the pile's
// surface near that node, each a weighted sum of the displacements of the bricks' nodes.
//   U_a     = sum_p w_p psi_a(p) u(p) / D_a,                 D_a = sum_p w_p phi_a(p),
//   omega_a = (2 / R^2) (I - e e^T / 2) sum_p w_p psi_a(p) r_p x u(p) / D_a      (e: the pile's axis),
// phi_a the hat function of node a along the pile and psi_a its dual (2 N_own - N_other in each
// segment): psi_a has the hat's support, and sum_p w psi_a phi_b = D_a for b = a and 0 otherwise, so
// any field that varies linearly along the pile is reproduced node by node. A rigid motion of the
// soil gives every shadow that motion exactly; no table of the whole pile is needed for it.
// A segment counts as embedded only when every one of its points lies in a brick (the others are
// returned in `left_out`); a node with no embedded segment has no shadow.
// [segment]: 1 when every surface point of the segment lies in a brick (the rule of pile_shadows).
std::vector<char> pile_embedded_segments(std::size_t pile_node_count, const std::vector<PileSurfacePoint>& points);

struct PileShadow {
  std::int32_t node = -1;  // index of the pile node
  // rows 0-2: U (global x, y, z), rows 3-5: omega; terms (brick node, direction 0-2, weight)
  struct Term {
    std::int64_t brick_node;  // the id given in brick_nodes
    std::int8_t dir;
    double weight;
  };
  std::array<std::vector<Term>, 6> rows;
};
// brick_nodes[b][a]: an id of node a of brick b (the same id for a node shared by several bricks:
// its terms are merged). The points must come from pile_surface_points with n_along >= 2 and the same
// nodes, radius and n_around, located with locate_surface_points.
std::vector<PileShadow> pile_shadows(const std::vector<Point3>& nodes, double radius,
                                     const std::vector<PileSurfacePoint>& points,
                                     const std::vector<std::array<std::int32_t, 8>>& brick_nodes,
                                     std::vector<std::int32_t>* left_out = nullptr, bool dual = true);
// The same with 64-bit ids (node tags of a model, which may pass 2^31: schema 1.18).
std::vector<PileShadow> pile_shadows(const std::vector<Point3>& nodes, double radius,
                                     const std::vector<PileSurfacePoint>& points,
                                     const std::vector<std::array<std::int64_t, 8>>& brick_nodes,
                                     std::vector<std::int32_t>* left_out = nullptr, bool dual = true);
// dual = false (an experiment): the plain hat-weighted mean instead of the dual one (weights all positive;
// a field linear along the pile reproduced only at interior nodes of equal segments).

}  // namespace femorax::compile
