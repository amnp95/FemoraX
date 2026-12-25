#pragma once

// The distinct shapes of a batch's elements (docs/design.md, "Geometry cache"): the geometry of a small-strain element
// depends only on where its nodes lie relative to each other, and most meshes repeat a few shapes many times. The launch
// layer then stores the geometry of each shape once and gives every element the number of its shape.

#include <cstdint>
#include <vector>

namespace femorax::compile {

struct Shapes {
  std::vector<std::int32_t> of;       // [count]: the element's shape; empty when the shapes are not shared
  std::vector<std::int32_t> element;  // [shapes]: the first element with the shape, whose geometry the shape takes
};

// Two elements have the same shape when their nodes, taken from their first node, agree within the rounding of the
// coordinates themselves (kShapeUlps units in the last place of the largest coordinate along the axis), and when their
// `kind` agrees (what else the stored values depend on; empty: nothing). Nodes: node[a * padded + e]; coordinates:
// coords[d * num_nodes + n]. Shapes are numbered in the elements' order. Empty when more than count / kShapeShare shapes
// would remain: storing each element's own geometry is then as good.
inline constexpr double kShapeUlps = 16.0;
inline constexpr int kShapeShare = 2;
Shapes distinct_shapes(int nnode, std::int32_t count, std::int32_t padded, const std::vector<std::int32_t>& node,
                       const std::vector<double>& coords, std::int32_t num_nodes, const std::vector<std::int32_t>& kind);

}  // namespace femorax::compile
