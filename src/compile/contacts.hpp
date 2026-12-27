#pragma once

// The contacts whose forces are solved inside each explicit step (docs/design.md, "Contacts solved in the step"): a node against
// another node (io::ElementType::NodeContact) or against the point of the host tetrahedron it lies in (EmbeddedNodeContact with
// `solved`). Neither is a batch of elements: a contact has no stiffness, only the motion of its two sides against each other,
//   w = H u,  w = (along the normal, along two tangents), positive along the normal when the sides part,
// with H here in the model's equations (through the constraint rows: a node of a rigid floor moves with it).

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "compile/dof_numbering.hpp"
#include "io/model.hpp"

namespace femorax::compile {

struct Contacts {
  std::vector<io::Tag> tag;
  std::vector<double> mu, gap;           // [contacts]: the friction coefficient; the gap in the model's own geometry
  std::vector<double> frame;             // [9 x contacts]: the normal and the two tangents
  std::vector<std::int32_t> start{0};    // contact c's terms start[c] .. start[c + 1]
  std::vector<std::int32_t> eq;          // [terms]: an equation, once per contact
  std::vector<double> weight;            // [3 x terms]: its part in w
  std::vector<std::int32_t> signature;   // Compiled::signatures, as a batch's
  std::vector<std::int8_t> active;       // at the start
  std::int32_t count() const { return static_cast<std::int32_t>(tag.size()); }
};

// Whether a group's contacts are solved in the step (and so are not a batch).
bool solved_in_step(const io::ElementGroup& g);

// Adds element e of group g. coords: [3 N] structure of arrays.
void add_contact(Contacts& c, const io::ElementGroup& g, std::size_t e, std::int32_t signature, const DofNumbering& n,
                 const std::unordered_map<io::Tag, std::int32_t>& internal_of_tag, const std::vector<double>& coords);

}  // namespace femorax::compile
