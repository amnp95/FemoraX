#include "compile/pile_setup.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <unordered_map>

#include "io/h5.hpp"

namespace femorax::compile {

std::vector<PileOfInterface> add_pile_shadows(io::Model& model) {
  std::vector<PileOfInterface> out;
  if (model.pile_interfaces.empty()) return out;
  std::unordered_map<std::int32_t, std::size_t> node_at;
  for (std::size_t i = 0; i < model.nodes.tags.size(); ++i) node_at[model.nodes.tags[i]] = i;
  const auto coords = [&](std::int32_t tag) {
    const auto it = node_at.find(tag);
    if (it == node_at.end()) throw io::ModelError("pile interface: node " + std::to_string(tag) + " does not exist");
    return Point3{model.nodes.coords[3 * it->second], model.nodes.coords[3 * it->second + 1], model.nodes.coords[3 * it->second + 2]};
  };
  // Elements by tag: (group, index).
  std::unordered_map<std::int32_t, std::pair<std::size_t, std::size_t>> element_at;
  for (std::size_t g = 0; g < model.elements.size(); ++g)
    for (std::size_t e = 0; e < model.elements[g].tags.size(); ++e) element_at[model.elements[g].tags[e]] = {g, e};
  std::int32_t next_tag = 0;
  for (const auto t : model.nodes.tags) next_tag = std::max(next_tag, t);
  ++next_tag;

  for (std::size_t f = 0; f < model.pile_interfaces.size(); ++f) {
    const io::PileInterface& face = model.pile_interfaces[f];
    const std::string name = "pile interface " + std::to_string(f);
    if (!(face.radius > 0.0)) throw io::ModelError(name + ": the radius must be positive");
    // The bricks the piles may stand in.
    std::vector<Brick8> geo;
    std::vector<std::array<std::int32_t, 8>> brick_tags;
    const auto add_brick = [&](std::size_t g, std::size_t e) {
      const auto& grp = model.elements[g];
      std::array<std::int32_t, 8> t{};
      Brick8 b{};
      for (std::size_t a = 0; a < 8; ++a) {
        t[a] = grp.connectivity[8 * e + a];
        b[a] = coords(t[a]);
      }
      brick_tags.push_back(t);
      geo.push_back(b);
    };
    const auto is_brick = [](io::ElementType t) { return t == io::ElementType::StdBrick || t == io::ElementType::SSPbrick; };
    if (face.bricks.empty()) {
      for (std::size_t g = 0; g < model.elements.size(); ++g)
        if (is_brick(model.elements[g].type))
          for (std::size_t e = 0; e < model.elements[g].tags.size(); ++e) add_brick(g, e);
    } else {
      for (const auto tag : face.bricks) {
        const auto it = element_at.find(tag);
        if (it == element_at.end() || !is_brick(model.elements[it->second.first].type))
          throw io::ModelError(name + ": element " + std::to_string(tag) + " is not an 8-node brick of the model");
        add_brick(it->second.first, it->second.second);
      }
    }
    const BrickSearch search(geo);
    // The piles: the connected chains of the interface's beam elements.
    std::map<std::int32_t, std::vector<std::int32_t>> next;  // node -> its neighbours along a pile
    for (const auto tag : face.elements) {
      const auto it = element_at.find(tag);
      if (it == element_at.end() || !io::is_beam(model.elements[it->second.first].type))
        throw io::ModelError(name + ": element " + std::to_string(tag) + " is not a beam of the model");
      const auto& grp = model.elements[it->second.first];
      const std::int32_t a = grp.connectivity[2 * it->second.second], b = grp.connectivity[2 * it->second.second + 1];
      next[a].push_back(b);
      next[b].push_back(a);
    }
    std::map<std::int32_t, char> seen;
    for (const auto& [start, nb] : next) {
      if (seen[start] || nb.size() != 1) continue;  // chains are walked from an end
      std::vector<std::int32_t> chain{start};
      seen[start] = 1;
      std::int32_t prev = -1, cur = start;
      while (true) {
        const auto& n = next[cur];
        if (n.size() > 2) throw io::ModelError(name + ": a pile branches at node " + std::to_string(cur));
        std::int32_t to = -1;
        for (const auto c : n)
          if (c != prev) to = c;
        if (to < 0 || seen[to]) break;
        prev = cur;
        cur = to;
        seen[cur] = 1;
        chain.push_back(cur);
      }
      // From the head: the end higher along z (the lower tag when level).
      const Point3 x0 = coords(chain.front()), x1 = coords(chain.back());
      if (x1[2] > x0[2] || (x1[2] == x0[2] && chain.back() < chain.front())) std::reverse(chain.begin(), chain.end());
      PileOfInterface pile;
      pile.interface = f;
      pile.nodes = chain;
      for (const auto t : chain) pile.x.push_back(coords(t));
      double len = 0.0;
      for (std::size_t k = 0; k < 3; ++k) len += (pile.x.back()[k] - pile.x.front()[k]) * (pile.x.back()[k] - pile.x.front()[k]);
      if (!pile_is_straight(pile.x, 1e-6 * std::sqrt(len)))
        throw io::UnsupportedComponent("unsupported component: " + name + ": the pile from node " + std::to_string(chain.front()) +
                                       " is not straight (straight piles only so far)");
      auto pts = pile_surface_points(pile.x, face.radius, 12, 3);
      locate_surface_points(search, pts);
      pile.embedded = pile_embedded_segments(pile.x.size(), pts);
      if (std::find(pile.embedded.begin(), pile.embedded.end(), 1) == pile.embedded.end())
        throw io::ModelError(name + ": the pile from node " + std::to_string(chain.front()) + " has no segment in the bricks");
      const auto shadows = pile_shadows(pile.x, face.radius, pts, brick_tags);
      std::vector<const PileShadow*> of_node(pile.x.size(), nullptr);
      for (const auto& sh : shadows) of_node[static_cast<std::size_t>(sh.node)] = &sh;
      for (std::size_t a = 0; a < pile.x.size(); ++a) {
        const std::int32_t tag = next_tag++;
        model.nodes.tags.push_back(tag);
        model.nodes.ndf.push_back(6);
        model.nodes.coords.insert(model.nodes.coords.end(), {pile.x[a][0], pile.x[a][1], pile.x[a][2]});
        pile.shadows.push_back(tag);
        for (int d = 0; d < 6; ++d) {
          if (!of_node[a]) {
            model.fix.node.push_back(tag);
            model.fix.dof.push_back(d + 1);
            continue;
          }
          io::WeightedDof w;
          w.node = tag;
          w.dof = d;
          for (const auto& t : of_node[a]->rows[static_cast<std::size_t>(d)]) w.terms.push_back({t.brick_node, t.dir, t.weight});
          model.weighted_dofs.push_back(std::move(w));
        }
      }
      out.push_back(std::move(pile));
    }
    for (const auto& [n, nb] : next)
      if (!seen[n]) throw io::ModelError(name + ": its beam elements form a closed loop at node " + std::to_string(n));
  }
  return out;
}

}  // namespace femorax::compile
