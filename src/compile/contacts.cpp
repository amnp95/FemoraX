#include "compile/contacts.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <string>

#include "io/h5.hpp"
#include "physics/elements/embedded_node_contact.hpp"

namespace femorax::compile {

bool solved_in_step(const io::ElementGroup& g) {
  return g.type == io::ElementType::NodeContact || (g.type == io::ElementType::EmbeddedNodeContact && g.contact.solved);
}

void add_contact(Contacts& c, const io::ElementGroup& g, std::size_t e, std::int32_t signature, const DofNumbering& n,
                 const std::unordered_map<io::Tag, std::int32_t>& internal_of_tag, const std::vector<double>& coords) {
  const auto N = static_cast<std::size_t>(n.num_nodes());
  const auto nn = static_cast<std::size_t>(io::node_count(g));
  const std::string where = std::string(io::to_string(g.type)) + " " + std::to_string(g.tags[e]) + " (element group " + g.id + ")";
  std::array<double, 3> normal{1.0, 0.0, 0.0};
  if (!g.contact.orient_of.empty()) normal = g.contact.orients[static_cast<std::size_t>(g.contact.orient_of[e])];
  const double length = std::sqrt(normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]);
  if (!(length > 0.0) || !std::isfinite(length)) throw io::ModelError(where + ": the contact normal has no direction");
  for (auto& x : normal) x /= length;
  double T[3][3];
  EmbeddedNodeContact::rotation(normal.data(), T);

  // The two sides: node 0 moves away from the other side along the normal when the gap opens. A pair's normal points from its
  // first node to its second, so there the second one counts positive.
  std::array<std::int32_t, 5> node{};
  double xe[5][3];
  for (std::size_t a = 0; a < nn; ++a) {
    node[a] = internal_of_tag.at(g.connectivity[e * nn + a]);
    for (std::size_t k = 0; k < 3; ++k) xe[a][k] = coords[k * N + static_cast<std::size_t>(node[a])];
    if (n.ndf[static_cast<std::size_t>(node[a])] < 3) throw io::ModelError(where + ": its nodes need three displacements");
  }
  double side[5] = {-1.0, 1.0, 0.0, 0.0, 0.0};
  double gap = 0.0;
  if (g.type == io::ElementType::EmbeddedNodeContact) {
    double shape[4];
    if (!EmbeddedNodeContact::shape_functions(xe, shape)) throw io::ModelError(where + ": a degenerate host tetrahedron");
    side[0] = 1.0;
    for (int k = 0; k < 4; ++k) side[k + 1] = -shape[k];
    for (std::size_t a = 0; a < nn; ++a)
      for (std::size_t k = 0; k < 3; ++k) gap += side[a] * normal[k] * xe[a][k];
  } else if (!g.contact.gaps.empty()) {
    gap = g.contact.gaps[g.contact.gaps.size() == 1 ? 0 : e];
  }
  if (!(gap >= -1e-9 * std::max(1.0, std::abs(xe[0][0]) + std::abs(xe[0][1]) + std::abs(xe[0][2]))) || !std::isfinite(gap))
    throw io::ModelError(where + ": its sides overlap by " + std::to_string(-gap) + " in the model's own geometry");

  // Each node's displacements in the equations; one that several of them share, or that a constraint row spreads, is summed.
  std::map<std::int32_t, std::array<double, 3>> terms;
  for (std::size_t a = 0; a < nn; ++a) {
    if (side[a] == 0.0) continue;
    for (int d = 0; d < 3; ++d) {
      const std::int32_t q = n.equation(node[a], d);
      if (q < 0) continue;
      auto add = [&](std::int32_t eq, double w) {
        auto& t = terms.emplace(eq, std::array<double, 3>{}).first->second;
        for (int r = 0; r < 3; ++r) t[static_cast<std::size_t>(r)] += w * side[a] * T[r][d];
      };
      if (q < n.num_equations) {
        add(q, 1.0);
      } else {
        const auto k = static_cast<std::size_t>(q - n.num_equations);
        for (auto t = n.con_start[k]; t < n.con_start[k + 1]; ++t)
          add(n.con_eq[static_cast<std::size_t>(t)], n.con_weight[static_cast<std::size_t>(t)]);
      }
    }
  }
  c.tag.push_back(g.tags[e]);
  c.mu.push_back(g.contact.mu);
  c.gap.push_back(gap);
  for (const auto& row : T) c.frame.insert(c.frame.end(), row, row + 3);
  for (const auto& [q, w] : terms) {
    c.eq.push_back(q);
    c.weight.insert(c.weight.end(), w.begin(), w.end());
  }
  c.start.push_back(static_cast<std::int32_t>(c.eq.size()));
  c.signature.push_back(signature);
}

}  // namespace femorax::compile
