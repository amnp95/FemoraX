#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "io/h5.hpp"
#include "io/model.hpp"

namespace femorax::io {

// Reads and validates a schema v0 model file (schema/v0/README.md).
//
// Throws UnsupportedComponent when the file is valid but uses something FemoraX cannot
// run (the message names it and suggests the OpenSees backend), and ModelError for
// anything else wrong with the file: wrong types or shapes, missing or unknown items,
// broken references, duplicate tags. Non-fatal findings go to Model::warnings.
//
// This checks the file against the schema only. Whether the current build can run it
// (milestone limits, explicit-stage rules) is check_supported() in io/support.hpp.
Model read_model(const std::string& filename);

// The geometry of every beam, cable, tetrahedron and shell. A beam's as its transformation computes it (schema/v0/README.md 3.3.2): a
// zero length, or a vecxz parallel to the member, is invalid (ModelError naming the element and the transformation). A
// cable's nodes must lie at different places (3.4.7). A tetrahedron must have a positive volume at every integration point (3.4), a shell a positive area there and a
// local_axis that is not across it (3.4.6). read_model calls it; the distributed setup
// calls it on each piece's model (its elements and their nodes).
void check_element_geometry(const Model& m);

// A process's block of a model file, for the distributed setup of a multi-node run (docs/design.md, "Scale-out: each
// process its part"): the file read as read_model reads it, except that /nodes and the solid element groups' tags and
// connectivity hold only block `part` of `parts` (equal blocks of rows, the first ones one row longer), and the checks
// that need every node or element are left to the setup (compile/distributed.hpp): unique node and element tags, the
// elements' nodes and their DOFs. Member groups (beams, trusses) are read whole: structures are small. The checks of
// references to nodes and elements by constraints, masses, damping regions, recorders and steps run in `femorax check`.
struct ModelBlock {
  Model model;
  std::int64_t node_begin = 0, nodes = 0;              // the block's first row of /nodes, and the file's rows
  std::vector<std::int64_t> element_begin, elements;   // per element group: the block's first row, the group's rows
};
ModelBlock read_model_block(const std::string& filename, int part, int parts);

// The rows [begin, end) of block `part` of `parts` over `rows` rows.
inline std::pair<std::int64_t, std::int64_t> block_rows(std::int64_t rows, int part, int parts) {
  const std::int64_t q = rows / parts, r = rows % parts;
  const std::int64_t begin = part * q + std::min<std::int64_t>(part, r);
  return {begin, begin + q + (part < r ? 1 : 0)};
}

}  // namespace femorax::io
