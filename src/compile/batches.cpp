#include "compile/batches.hpp"
#include "compile/distributed.hpp"
#include "compile/partition.hpp"
#include "compile/shapes.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <tuple>
#include <unordered_map>

#include "io/h5.hpp"

namespace femorax::compile {

namespace {

std::int32_t round_up(std::int32_t n, int w) {
  w = std::max(w, 1);
  return (n + w - 1) / w * w;
}

// Greedy coloring in batch order: an element takes the smallest color not used by any
// earlier element that shares one of its equations. Deterministic.
void color(Batch& b, std::int32_t num_equations) {
  std::vector<std::int32_t> element_color(static_cast<std::size_t>(b.count), -1);
  std::vector<std::vector<std::int32_t>> used(static_cast<std::size_t>(num_equations));
  std::int32_t ncolors = 0;
  std::vector<char> taken;
  for (std::int32_t e = 0; e < b.count; ++e) {
    taken.assign(static_cast<std::size_t>(ncolors) + 1, 0);
    for (int k = 0; k < b.ndof; ++k) {
      const std::int32_t q = b.eq[static_cast<std::size_t>(k) * b.padded + e];
      if (q < 0) continue;
      for (const auto c : used[q]) taken[c] = 1;
    }
    std::int32_t c = 0;
    while (taken[c]) ++c;
    element_color[e] = c;
    ncolors = std::max(ncolors, c + 1);
    for (int k = 0; k < b.ndof; ++k) {
      const std::int32_t q = b.eq[static_cast<std::size_t>(k) * b.padded + e];
      if (q >= 0 && std::find(used[q].begin(), used[q].end(), c) == used[q].end()) used[q].push_back(c);
    }
  }
  b.color_start.assign(static_cast<std::size_t>(ncolors) + 1, 0);
  for (const auto c : element_color) ++b.color_start[c + 1];
  for (std::int32_t c = 0; c < ncolors; ++c) b.color_start[c + 1] += b.color_start[c];
  b.color_elements.resize(static_cast<std::size_t>(b.count));
  std::vector<std::int32_t> fill(b.color_start.begin(), b.color_start.end() - 1);
  for (std::int32_t e = 0; e < b.count; ++e) b.color_elements[fill[element_color[e]]++] = e;
}


// One piece of a multi-node run (docs/design.md, "Multi-node: the plan"): the whole model's numbering restricted to
// what the piece holds, renumbered locally in global order. A piece holds an equation when one of its elements touches
// it, when one of its constraint rows retains it, or (an equation nothing touches) when it is piece 0; it holds a row
// when one of its elements touches the row's constrained node (the row of a node no element touches: the lowest holder
// of what it retains). It holds a node when one of its elements touches it or when it holds all of its free DOFs. Fills
// the subdomain.
DofNumbering restrict_to_piece(const io::Model& m, const DofNumbering& g, const Partition& part, int piece,
                               Subdomain& sd) {
  const std::int32_t N = g.num_nodes(), neq = g.num_equations, nk = g.num_constrained();
  std::unordered_map<io::Tag, std::int32_t> internal_of_tag;
  for (std::int32_t i = 0; i < N; ++i) internal_of_tag[g.node_tag[static_cast<std::size_t>(i)]] = i;
  std::vector<std::vector<std::int32_t>> holders(static_cast<std::size_t>(neq));
  std::vector<std::vector<std::int32_t>> slot_pieces(static_cast<std::size_t>(nk));
  std::vector<std::int8_t> node_here(static_cast<std::size_t>(N), 0);
  // The lowest piece whose elements touch each node.
  constexpr std::int32_t kNone = std::numeric_limits<std::int32_t>::max();
  std::vector<std::int32_t> node_piece(static_cast<std::size_t>(N), kNone);
  auto add = [](std::vector<std::int32_t>& v, std::int32_t x) {
    if (std::find(v.begin(), v.end(), x) == v.end()) v.push_back(x);
  };
  std::size_t e_global = 0;
  for (const auto& grp : m.elements) {
    const int nn = io::node_count(grp);
    for (std::size_t e = 0; e < grp.size(); ++e, ++e_global) {
      const std::int32_t pe = part.piece_of_element[e_global];
      for (int a = 0; a < nn; ++a) {
        const std::int32_t i = internal_of_tag.at(grp.connectivity[e * static_cast<std::size_t>(nn) + static_cast<std::size_t>(a)]);
        if (pe == piece) node_here[static_cast<std::size_t>(i)] = 1;
        node_piece[static_cast<std::size_t>(i)] = std::min(node_piece[static_cast<std::size_t>(i)], pe);
        for (std::int32_t d = 0; d < g.ndf[static_cast<std::size_t>(i)]; ++d) {
          const std::int32_t q = g.equation(i, d);
          if (q < 0) continue;
          if (q < neq) add(holders[static_cast<std::size_t>(q)], pe);
          else add(slot_pieces[static_cast<std::size_t>(q - neq)], pe);
        }
      }
    }
  }
  for (std::int32_t k = 0; k < nk; ++k) {
    auto& sp = slot_pieces[static_cast<std::size_t>(k)];
    if (!sp.empty()) continue;
    std::int32_t best = kNone;
    for (auto t = g.con_start[static_cast<std::size_t>(k)]; t < g.con_start[static_cast<std::size_t>(k) + 1]; ++t)
      for (const auto h : holders[static_cast<std::size_t>(g.con_eq[static_cast<std::size_t>(t)])]) best = std::min(best, h);
    sp.push_back(best == kNone ? 0 : best);
  }
  const auto hold_row = [&](std::int32_t k, std::int32_t p) {
    add(slot_pieces[static_cast<std::size_t>(k)], p);
    for (auto t = g.con_start[static_cast<std::size_t>(k)]; t < g.con_start[static_cast<std::size_t>(k) + 1]; ++t)
      add(holders[static_cast<std::size_t>(g.con_eq[static_cast<std::size_t>(t)])], p);
  };
  for (std::int32_t k = 0; k < nk; ++k)
    for (std::size_t p = 0; p < slot_pieces[static_cast<std::size_t>(k)].size(); ++p) hold_row(k, slot_pieces[static_cast<std::size_t>(k)][p]);
  for (auto& h : holders)
    if (h.empty()) h.push_back(0);
  // The holders of a free DOF: its equation's, or its row's.
  const auto held_by = [&](std::int32_t q) -> std::vector<std::int32_t>& {
    return q < neq ? holders[static_cast<std::size_t>(q)] : slot_pieces[static_cast<std::size_t>(q - neq)];
  };
  // A node no element touches (a mass of its own, a diaphragm's master) needs one piece that holds all of it.
  for (std::int32_t i = 0; i < N; ++i) {
    if (node_piece[static_cast<std::size_t>(i)] != kNone) continue;
    std::int32_t lowest = kNone;
    for (std::int32_t d = 0; d < g.ndf[static_cast<std::size_t>(i)]; ++d)
      if (const std::int32_t q = g.equation(i, d); q >= 0)
        for (const auto h : held_by(q)) lowest = std::min(lowest, h);
    if (lowest == kNone) continue;
    for (std::int32_t d = 0; d < g.ndf[static_cast<std::size_t>(i)]; ++d)
      if (const std::int32_t q = g.equation(i, d); q >= neq) hold_row(q - neq, lowest);
      else if (q >= 0) add(holders[static_cast<std::size_t>(q)], lowest);
  }
  for (auto& h : holders) std::sort(h.begin(), h.end());
  for (auto& h : slot_pieces) std::sort(h.begin(), h.end());
  const auto holds = [&](std::int32_t p, std::int32_t q) {
    const auto& h = held_by(q);
    return std::binary_search(h.begin(), h.end(), p);
  };
  const auto holds_all = [&](std::int32_t p, std::int32_t i) {
    bool any = false;
    for (std::int32_t d = 0; d < g.ndf[static_cast<std::size_t>(i)]; ++d)
      if (const std::int32_t q = g.equation(i, d); q >= 0) {
        if (!holds(p, q)) return false;
        any = true;
      }
    return any;
  };
  // The piece's equations and slots, in global order.
  std::vector<std::int32_t> local_eq(static_cast<std::size_t>(neq), -1), local_slot(static_cast<std::size_t>(nk), -1);
  std::int32_t nl = 0, sl = 0;
  for (std::int32_t q = 0; q < neq; ++q)
    if (holds(piece, q)) local_eq[static_cast<std::size_t>(q)] = nl++;
  for (std::int32_t k = 0; k < nk; ++k)
    if (holds(piece, neq + k)) local_slot[static_cast<std::size_t>(k)] = sl++;
  // The piece's nodes: those its elements touch, and those whose every free DOF it holds.
  for (std::int32_t i = 0; i < N; ++i)
    if (!node_here[static_cast<std::size_t>(i)] && holds_all(piece, i)) node_here[static_cast<std::size_t>(i)] = 1;
  DofNumbering l;
  l.dof_offset = {0};
  for (std::int32_t i = 0; i < N; ++i) {
    if (!node_here[static_cast<std::size_t>(i)]) continue;
    l.node_model_index.push_back(g.node_model_index[static_cast<std::size_t>(i)]);
    l.node_tag.push_back(g.node_tag[static_cast<std::size_t>(i)]);
    l.ndf.push_back(g.ndf[static_cast<std::size_t>(i)]);
    for (std::int32_t d = 0; d < g.ndf[static_cast<std::size_t>(i)]; ++d) {
      const std::int32_t q = g.equation(i, d);
      std::int32_t lq = -1;
      if (q >= 0 && q < neq) lq = local_eq[static_cast<std::size_t>(q)];
      else if (q >= neq && local_slot[static_cast<std::size_t>(q - neq)] >= 0) lq = nl + local_slot[static_cast<std::size_t>(q - neq)];
      if (q >= 0 && lq < 0)
        throw io::ModelError("piece " + std::to_string(piece) + ": node " + std::to_string(g.node_tag[static_cast<std::size_t>(i)]) +
                             " has a DOF this piece does not hold (a constraint row cut apart)");
      l.eq.push_back(lq);
    }
    l.dof_offset.push_back(static_cast<std::int32_t>(l.eq.size()));
  }
  l.num_equations = nl;
  l.num_slots = nl + sl;
  for (std::int32_t k = 0; k < nk; ++k) {
    if (local_slot[static_cast<std::size_t>(k)] < 0) continue;
    for (auto t = g.con_start[static_cast<std::size_t>(k)]; t < g.con_start[static_cast<std::size_t>(k) + 1]; ++t) {
      const std::int32_t lq = local_eq[static_cast<std::size_t>(g.con_eq[static_cast<std::size_t>(t)])];
      if (lq < 0) throw io::ModelError("piece " + std::to_string(piece) + ": a constraint row retains an equation it does not hold");
      l.con_eq.push_back(lq);
      l.con_weight.push_back(g.con_weight[static_cast<std::size_t>(t)]);
    }
    l.con_start.push_back(static_cast<std::int64_t>(l.con_eq.size()));
    l.con_exact.push_back(g.con_exact[static_cast<std::size_t>(k)]);
  }
  // The subdomain: equations' global numbers, ownership, the neighbours' shared lists.
  sd.id = piece;
  sd.count = part.pieces;
  sd.global_equations = neq;
  sd.global_equation.assign(static_cast<std::size_t>(nl), 0);
  sd.owned_equation.assign(static_cast<std::size_t>(nl), 0);
  std::map<std::int32_t, std::vector<std::int32_t>> shared;
  for (std::int32_t q = 0; q < neq; ++q) {
    const std::int32_t lq = local_eq[static_cast<std::size_t>(q)];
    if (lq < 0) continue;
    const auto& h = holders[static_cast<std::size_t>(q)];
    sd.global_equation[static_cast<std::size_t>(lq)] = q;
    sd.owned_equation[static_cast<std::size_t>(lq)] = h.front() == piece ? 1 : 0;
    for (const auto r : h)
      if (r != piece) shared[r].push_back(lq);
  }
  for (auto& [r, list] : shared) {
    sd.neighbour.push_back(r);
    sd.shared.push_back(std::move(list));
  }
  shared.clear();
  for (std::int32_t k = 0; k < nk; ++k)
    if (const std::int32_t lk = local_slot[static_cast<std::size_t>(k)]; lk >= 0)
      for (const auto r : slot_pieces[static_cast<std::size_t>(k)])
        if (r != piece) shared[r].push_back(lk);
  for (auto& [r, list] : shared) {
    sd.slot_neighbour.push_back(r);
    sd.shared_slot.push_back(std::move(list));
  }
  // The lowest piece holding each node. A node whose DOFs are all fixed has no values to give (they are zeros), but a
  // station recorder still needs one piece to write its cell: the lowest piece whose elements touch it.
  sd.reports_node.assign(static_cast<std::size_t>(l.num_nodes()), 0);
  for (std::int32_t li = 0, i = 0; i < N; ++i) {
    if (!node_here[static_cast<std::size_t>(i)]) continue;
    std::int32_t lowest = node_piece[static_cast<std::size_t>(i)];
    for (std::int32_t d = 0; d < g.ndf[static_cast<std::size_t>(i)]; ++d)
      if (const std::int32_t q = g.equation(i, d); q >= 0) {
        for (const auto h : held_by(q))
          if (h < lowest && holds_all(h, i)) lowest = h;
        break;
      }
    sd.reports_node[static_cast<std::size_t>(li++)] = lowest == piece ? 1 : 0;
  }
  return l;
}

}  // namespace

Compiled compile_model(const io::Model& m, const CompileOptions& opt) {
  Compiled c;
  for (const auto& g : m.elements)
    for (const double T : g.cable.tension) c.cable_tension = std::max(c.cable_tension, T);
  if (opt.given) {
    c.ordering = opt.given->ordering;
    c.dofs = opt.given->dofs;
    c.subdomain = opt.given->subdomain;
  } else {
    c.ordering = compute_ordering(m, opt.renumbering);
    c.dofs = number_dofs(m, c.ordering.node_order);
    if (opt.partition && opt.partition->pieces > 1) c.dofs = restrict_to_piece(m, c.dofs, *opt.partition, opt.piece, c.subdomain);
  }
  const auto& n = c.dofs;
  const std::int32_t N = n.num_nodes();

  c.subdomain.owned_nodes.resize(static_cast<std::size_t>(N));
  for (std::int32_t i = 0; i < N; ++i) c.subdomain.owned_nodes[i] = i;

  std::unordered_map<io::Tag, std::int32_t> internal_of_tag;
  for (std::int32_t i = 0; i < N; ++i) internal_of_tag[n.node_tag[i]] = i;
  c.coords.resize(static_cast<std::size_t>(3) * N);
  for (std::int32_t i = 0; i < N; ++i)
    for (int k = 0; k < 3; ++k)
      c.coords[static_cast<std::size_t>(k) * N + i] =
          m.nodes.coords[static_cast<std::size_t>(n.node_model_index[i]) * 3 + k];
  c.eq_dof.assign(static_cast<std::size_t>(n.num_slots), -1);
  for (std::int32_t i = 0; i < N; ++i)
    for (std::int32_t d = 0; d < n.ndf[i]; ++d) {
      const std::int32_t q = n.equation(i, d);
      if (q >= 0) c.eq_dof[q] = static_cast<std::int8_t>(d);
    }

  // Materials by (kind, tag): sections have a tag space of their own (io::is_section).
  std::unordered_map<std::int64_t, std::size_t> material_by_key;
  auto key = [](bool section, std::int32_t tag) { return (static_cast<std::int64_t>(section) << 32) | static_cast<std::uint32_t>(tag); };
  for (std::size_t i = 0; i < m.materials.size(); ++i)
    material_by_key[key(io::is_section(m.materials[i]), m.materials[i].tag)] = i;
  auto material_of = [&](const io::ElementGroup& g) {
    return material_by_key.at(key(io::uses_section(g.type), g.material));
  };

  // Damping region of every element tag: the last region in file order wins (OpenSees).
  std::unordered_map<io::Tag, std::int32_t> region_of;
  for (std::size_t r = 0; r < m.rayleigh.size(); ++r)
    for (const auto e : m.rayleigh[r].elements) region_of[e] = static_cast<std::int32_t>(r);

  // Uniform damping region of every element tag (the last region wins, as for Rayleigh), and
  // each region's filters, fitted once.
  std::unordered_map<io::Tag, std::int32_t> uniform_of;
  for (std::size_t r = 0; r < m.uniform.size(); ++r)
    for (const auto e : m.uniform[r].elements) uniform_of[e] = static_cast<std::int32_t>(r);
  std::vector<registry::UniformDampingFits> uniform_filters;
  for (const auto& r : m.uniform) uniform_filters.push_back(registry::uniform_damping_fits(r));
  // Element loads (schema 1.11): each loaded element's uniform load (its pattern's loads summed)
  // and point load with the pattern's load-factor slot (io::check_supported keeps to one pattern
  // and one point load per element and to kLoadSlots patterns).
  std::vector<beam3d::BeamLoad3d> beam_loads;
  std::unordered_map<io::Tag, std::int32_t> load_of;  // element tag -> beam_loads index
  for (std::size_t k = 0; k < m.plain_patterns.size(); ++k) {
    const auto& p = m.plain_patterns[k];
    if (p.element_loads.empty()) continue;
    const int slot = static_cast<int>(c.load_slot_pattern.size());
    if (slot >= kLoadSlots) throw io::ModelError("more than " + std::to_string(kLoadSlots) + " patterns with element loads");
    c.load_slot_pattern.push_back(static_cast<std::int32_t>(k));
    for (const auto& l : p.element_loads)
      for (const auto e : l.elements) {
        const auto [it, fresh] = load_of.emplace(e, static_cast<std::int32_t>(beam_loads.size()));
        if (fresh) beam_loads.emplace_back();
        beam3d::BeamLoad3d& b = beam_loads[static_cast<std::size_t>(it->second)];
        b.slot = slot;
        if (l.point) {
          b.point[0] = l.y;
          b.point[1] = l.z;
          b.point[2] = l.x;
          b.aOverL = l.xL;
        } else {
          b.w[0] += l.y;
          b.w[1] += l.z;
          b.w[2] += l.x;
        }
      }
  }
  auto load_index = [&](io::Tag tag) {
    const auto it = load_of.find(tag);
    return it == load_of.end() ? -1 : it->second;
  };
  // Cables whose tensions differ: one parameter set per value.
  std::map<double, std::int32_t> tension_index;
  std::vector<double> tensions;
  auto tension_of = [&](const io::ElementGroup& g, std::int32_t e) -> std::int32_t {
    const auto& T = g.cable.tension;
    if (T.empty()) return -1;
    if (T.size() != 1 && T.size() != g.size())
      throw io::ModelError("cable group " + g.id + ": one tension, or one per element");
    const double t = T[T.size() == 1 ? 0 : static_cast<std::size_t>(e)];
    const auto [it, fresh] = tension_index.emplace(t, static_cast<std::int32_t>(tensions.size()));
    if (fresh) tensions.push_back(t);
    return it->second;
  };
  auto uniform_region = [&](io::Tag tag) {
    const auto it = uniform_of.find(tag);
    return it == uniform_of.end() ? -1 : it->second;
  };

  // Global element index (file order across groups) -> (group, index in group).
  std::vector<std::pair<std::int32_t, std::int32_t>> where;
  for (std::size_t g = 0; g < m.elements.size(); ++g)
    for (std::size_t e = 0; e < m.elements[g].size(); ++e)
      where.emplace_back(static_cast<std::int32_t>(g), static_cast<std::int32_t>(e));

  // Activation and deactivation (docs/design.md, "Activation and deactivation"): each action's elements and each
  // element's signature (the actions naming it, in process order). One batch per registered pair and signature, so
  // elements that switch together share batches; without actions every element has signature 0 (the batches as
  // always). Elements in renumbered order.
  std::unordered_map<io::Tag, std::vector<std::int32_t>> actions_of;  // element tag -> action ordinals
  {
    std::unordered_map<io::Tag, char> exists;
    for (const auto& g : m.elements)
      for (const auto t : g.tags) exists[t] = 1;
    for (std::size_t s = 0; s < m.process.size(); ++s) {
      const auto* act = std::get_if<io::ActivationStep>(&m.process[s].step);
      if (!act) continue;
      const auto a = static_cast<std::int32_t>(c.action_process_step.size());
      c.action_process_step.push_back(static_cast<std::int32_t>(s));
      c.action_activates.push_back(act->activate ? 1 : 0);
      std::vector<io::Tag> tags = act->elements;
      if (!act->region.empty()) {
        const auto it = m.regions.find(act->region);
        if (it == m.regions.end())
          throw io::ModelError("process step " + m.process[s].id + ": unknown region \"" + act->region + "\"");
        tags.insert(tags.end(), it->second.begin(), it->second.end());
      }
      std::sort(tags.begin(), tags.end());
      tags.erase(std::unique(tags.begin(), tags.end()), tags.end());
      // (A piece of the distributed setup may hold none of them; the reader has checked that the file names some.)
      if (tags.empty() && !opt.given) throw io::ModelError("process step " + m.process[s].id + ": the action names no element");
      for (const auto t : tags) {
        if (!exists.count(t))
          throw io::ModelError("process step " + m.process[s].id + ": element " + std::to_string(t) + " does not exist");
        actions_of[t].push_back(a);
      }
    }
  }
  std::map<std::vector<std::int32_t>, std::int32_t> signature_id{{{}, 0}};
  auto signature_of = [&](io::Tag tag) -> std::int32_t {
    const auto it = actions_of.find(tag);
    if (it == actions_of.end()) return 0;
    const auto [sit, fresh] = signature_id.emplace(it->second, static_cast<std::int32_t>(c.signatures.size()));
    if (fresh) c.signatures.push_back(it->second);
    return sit->second;
  };
  std::map<std::pair<int, std::int32_t>, std::vector<std::int32_t>> members;
  for (const auto ge : c.ordering.element_order) {
    if (opt.partition && opt.partition->pieces > 1 &&
        opt.partition->piece_of_element[static_cast<std::size_t>(ge)] != opt.piece)
      continue;  // another piece's element
    const auto& g = m.elements[where[ge].first];
    if (io::solved_in_step(g)) {
      const auto e = static_cast<std::size_t>(where[ge].second);
      add_contact(c.contacts, g, e, signature_of(g.tags[e]), n, internal_of_tag, c.coords);
      continue;
    }
    const auto& mat = m.materials[material_of(g)];
    const std::int32_t ur = uniform_region(g.tags[where[ge].second]);
    const int pair =
        registry::pair_index(g, mat, ur < 0 ? 0 : uniform_filters[static_cast<std::size_t>(ur)].filters());
    if (pair < 0) {
      throw io::UnsupportedComponent(std::string("unsupported component: element type \"") +
                                     io::to_string(g.type) + "\" with material " +
                                     std::to_string(mat.tag) +
                                     " has no kernel in this build. Run this model with the "
                                     "OpenSees backend.");
    }
    members[{pair, signature_of(g.tags[where[ge].second])}].push_back(ge);
  }

  for (const auto& [pair_signature, list] : members) {
    const int pair = pair_signature.first;
    registry::for_each_pair([&]<class E, class M>(int index) {
      if (index != pair) return;
      using Elem = typename E::template Element<typename M::Material>;
      Batch b;
      b.pair = pair;
      b.signature = pair_signature.second;
      b.element = E::type;
      b.nnode = Elem::NNODE;
      b.ndof = Elem::NDOF;
      b.nstate = Elem::NSTATE;
      if constexpr (PrecomputedElement<Elem>) b.geometry_doubles = Elem::NPRECOMPUTED;
      else if constexpr (Elem::GEOMETRY_CACHEABLE) b.geometry_doubles = Elem::NGEOM * Elem::NGP + element_constant_count<Elem>();
      {
        using Mat = typename Elem::Material;
        constexpr int NS = Mat::NSTRAIN;
        if (!Mat::CONSTANT_TANGENT) b.tangent_doubles = Elem::NGP * (is_symmetric(Mat::TANGENT) ? NS * (NS + 1) / 2 : NS * NS);
        b.tangent = Mat::TANGENT;
      }
      if constexpr (SplitMaterial<typename Elem::Material> && RebindableElement<Elem>) {
        constexpr int NS = Elem::Material::NSTRAIN;
        b.compact_bytes = Elem::NGP * ((2 * NS + NS * NS) * 8 + 2 * 4);
      }
      b.count = static_cast<std::int32_t>(list.size());
      // Value k of an element lies padded values after value k - 1. On a host an odd count keeps an element's values in
      // different sets of its caches: with 64,000 elements 200 of them met in one set of the first cache (4 lines), and
      // one element more made the force 11 to 34 % faster (72 Grace threads).
      b.padded = opt.simd_width > 1 ? round_up(b.count, opt.simd_width) : b.count | 1;
      const auto P = static_cast<std::size_t>(b.padded);
      b.tag.assign(P, -1);
      b.node.assign(static_cast<std::size_t>(b.nnode) * P, -1);
      b.eq.assign(static_cast<std::size_t>(b.ndof) * P, -1);
      b.param.assign(P, 0);

      // (group, region, uniform, element load, contact normal or cable tension, size)
      std::map<std::tuple<std::int32_t, std::int32_t, std::int32_t, std::int32_t, std::int32_t, std::int64_t>, std::int32_t> param_of;
      for (std::int32_t e = 0; e < b.count; ++e) {
        const auto [gi, ei] = where[list[e]];
        const auto& g = m.elements[gi];
        b.tag[e] = g.tags[ei];
        const auto rit = region_of.find(g.tags[ei]);
        const std::int32_t region = rit == region_of.end() ? -1 : rit->second;
        const std::int32_t uregion = uniform_region(g.tags[ei]);
        const std::int32_t eload = load_index(g.tags[ei]);
        const std::int32_t orient = g.type == io::ElementType::Cable ? tension_of(g, ei)
                                    : g.contact.orient_of.empty()  ? -1
                                                                   : g.contact.orient_of[ei];
        // A material fitted to the element's size: one parameter set per size, sizes within 1e-9 of each other as one.
        double size = 0.0;
        std::int64_t size_class = 0;
        if constexpr (requires(const double(*xe)[3]) { M::fitted(m.materials[0]); Elem::crack_band(xe); }) {
          if (M::fitted(m.materials[material_of(g)])) {
            double xe[Elem::NNODE][3];
            for (int a = 0; a < Elem::NNODE; ++a) {
              const std::int32_t node = internal_of_tag.at(g.connectivity[static_cast<std::size_t>(ei) * b.nnode + a]);
              for (int k = 0; k < 3; ++k) xe[a][k] = c.coords[static_cast<std::size_t>(k) * N + node];
            }
            size_class = std::llround(std::log(Elem::crack_band(xe)) / 1e-9);
            size = std::exp(static_cast<double>(size_class) * 1e-9);
          }
        }
        const auto [pit, fresh] = param_of.emplace(std::make_tuple(gi, region, uregion, eload, orient, size_class),
                                                   static_cast<std::int32_t>(b.params.size()));
        if (fresh) {
          ParamSet ps;
          ps.group = gi;
          ps.material = static_cast<std::int32_t>(material_of(g));
          ps.region = region;
          if (region >= 0) {
            const auto& r = m.rayleigh[region];
            ps.damping = Rayleigh{r.alphaM, r.betaK, r.betaKinit, r.betaKcomm};
          }
          // The element's own Params; a loaded beam takes its element load.
          // An EmbeddedNodeContact takes its element's normal, a cable its tension.
          auto with_load = [&](auto ep) {
            if constexpr (requires { ep.load.slot; }) {
              if (eload >= 0) ep.load = beam_loads[static_cast<std::size_t>(eload)];
            }
            if constexpr (requires { ep.orient[2]; ep.use_implex; }) {
              if (orient >= 0)
                for (int j = 0; j < 3; ++j) ep.orient[j] = g.contact.orients[static_cast<std::size_t>(orient)][static_cast<std::size_t>(j)];
            }
            if constexpr (requires { ep.T0; ep.compression; }) {
              if (orient >= 0) ep.T0 = tensions[static_cast<std::size_t>(orient)];
            }
            return registry::ParamBlob::of(ep);
          };
          if constexpr (registry::is_damped_entry<M>) {
            const auto ur = static_cast<std::size_t>(uregion);
            ps.element = with_load(E::template params<typename M::Material>(
                g, M::params(m.materials[ps.material], m.uniform[ur], uniform_filters[ur], size)));
          } else if constexpr (requires { M::params(m.materials[0], size); }) {
            ps.element = with_load(E::template params<typename M::Material>(g, M::params(m.materials[ps.material], size)));
          } else {
            ps.element = with_load(E::template params<typename M::Material>(g, M::params(m.materials[ps.material])));
          }
          b.params.push_back(ps);
        }
        b.param[e] = pit->second;

        // Node indices and equations (uniform NODE_NDF for the registered elements so far; the DOF offsets handle
        // any layout). The masses: assemble_masses.
        int k = 0;
        for (int a = 0; a < b.nnode; ++a) {
          const std::int32_t node =
              internal_of_tag.at(g.connectivity[static_cast<std::size_t>(ei) * b.nnode + a]);
          b.node[static_cast<std::size_t>(a) * P + e] = node;
          for (int d = 0; d < Elem::NODE_NDF[a]; ++d, ++k)
            b.eq[static_cast<std::size_t>(k) * P + e] = n.equation(node, d);
        }
      }
      b.share_shapes = opt.share_shapes;
      if constexpr (Elem::GEOMETRY_CACHEABLE || operator_per_shape<Elem>()) {
        // Hosts keep OpenSees' bits for solids, so there the launch layer shares equal rows only.
        if (opt.share_shapes && (opt.simd_width > 1 || operator_per_shape<Elem>())) {
          // The element constants and the precomputed operators depend on the parameters too.
          constexpr bool kParams = element_constant_count<Elem>() > 0 || operator_per_shape<Elem>();
          Shapes s = distinct_shapes(b.nnode, b.count, b.padded, b.node, c.coords, n.num_nodes(), kParams ? b.param : std::vector<std::int32_t>{});
          if (!s.of.empty()) {
            b.shape = std::move(s.of);
            b.shape.resize(P, 0);
            b.shape_element = std::move(s.element);
            b.shape_element.resize(static_cast<std::size_t>(round_up(static_cast<std::int32_t>(b.shape_element.size()), opt.simd_width)), 0);
          }
        }
      }
      if (opt.build_coloring) color(b, n.num_slots);
      c.batches.push_back(std::move(b));
    });
  }

  // Nodal masses, damped by the alphaM of their node's Rayleigh region: OpenSees' `region
  // -ele` puts the elements' nodes in the region too (MeshRegion::setElements), and a node
  // applies the region's alphaM to its own mass (Node::getUnbalancedLoadIncInertia, alphaM M v;
  // Node::getDamp in the tangent). A node takes the last region in file order that holds one
  // of its elements, as elements do (docs/design.md, "Structures: mass and damping standard").
  std::unordered_map<io::Tag, std::int32_t> node_region;
  if (!m.mass.node.empty() && !m.rayleigh.empty()) {
    std::unordered_map<io::Tag, std::pair<std::size_t, std::size_t>> element_at;  // tag -> (group, index)
    for (std::size_t g = 0; g < m.elements.size(); ++g)
      for (std::size_t e = 0; e < m.elements[g].size(); ++e) element_at[m.elements[g].tags[e]] = {g, e};
    for (std::size_t r = 0; r < m.rayleigh.size(); ++r) {
      for (const auto tag : m.rayleigh[r].elements) {
        const auto [g, e] = element_at.at(tag);
        const auto& grp = m.elements[g];
        const std::size_t nn = grp.connectivity.size() / grp.size();
        for (std::size_t a = 0; a < nn; ++a) node_region[grp.connectivity[e * nn + a]] = static_cast<std::int32_t>(r);
      }
      // The region's own nodes (schema 1.9): masses on nodes that no element of it touches.
      for (const auto node : m.rayleigh[r].nodes) node_region[node] = static_cast<std::int32_t>(r);
    }
  }
  // Nodal loads of the Plain patterns (schema 1.8), contracted onto the equations.
  for (const auto& p : m.plain_patterns) {
    std::vector<double> P(static_cast<std::size_t>(n.num_equations), 0.0);
    for (std::size_t r = 0; r < p.node.size(); ++r) {
      const auto it_node = internal_of_tag.find(p.node[r]);
      if (it_node == internal_of_tag.end()) continue;  // another piece's node
      // A node's load counts once over the pieces that hold the node.
      if (!c.subdomain.reports_node.empty() && !c.subdomain.reports_node[static_cast<std::size_t>(it_node->second)]) continue;
      const std::int32_t q = n.equation(it_node->second, p.dof[r] - 1);
      if (q < 0) continue;  // a fixed DOF takes no load
      if (q < n.num_equations) {
        P[static_cast<std::size_t>(q)] += p.value[r];
      } else {
        const auto k = static_cast<std::size_t>(q - n.num_equations);
        for (std::int64_t t = n.con_start[k]; t < n.con_start[k + 1]; ++t)
          P[static_cast<std::size_t>(n.con_eq[static_cast<std::size_t>(t)])] +=
              n.con_weight[static_cast<std::size_t>(t)] * p.value[r];
      }
    }
    c.plain_loads.push_back(std::move(P));
  }
  // Each node's Rayleigh region (for its own mass), by internal node.
  c.node_region.assign(static_cast<std::size_t>(n.num_nodes()), -1);
  for (const auto& [tag, r] : node_region) {
    const auto it = internal_of_tag.find(tag);
    if (it != internal_of_tag.end()) c.node_region[static_cast<std::size_t>(it->second)] = r;
  }
  // The batches active at the start: a batch whose first action activates it starts inactive.
  c.batch_active.assign(c.batches.size(), 1);
  auto starts_active = [&](std::int32_t signature) -> std::int8_t {
    const auto& sig = c.signatures[static_cast<std::size_t>(signature)];
    return !sig.empty() && c.action_activates[static_cast<std::size_t>(sig.front())] ? 0 : 1;
  };
  for (std::size_t i = 0; i < c.batches.size(); ++i) c.batch_active[i] = starts_active(c.batches[i].signature);
  for (const auto s : c.contacts.signature) c.contacts.active.push_back(starts_active(s));
  assemble_masses(m, c, c.batch_active, opt.combine_activity);
  return c;
}

void assemble_masses(const io::Model& m, Compiled& c, const std::vector<std::int8_t>& active,
                     const CombineActivity& combine) {
  const auto& n = c.dofs;
  const std::int32_t N = n.num_nodes(), neq = n.num_equations, nk = n.num_constrained();
  c.lumped_mass.assign(static_cast<std::size_t>(n.num_slots), 0.0);  // slots contracted below
  c.lumped_alpha_mass.assign(static_cast<std::size_t>(n.num_slots), 0.0);  // slots contracted below
  c.nodal_mass.assign(static_cast<std::size_t>(n.num_slots), 0.0);  // slots contracted below
  c.nodal_alpha_mass.assign(static_cast<std::size_t>(n.num_slots), 0.0);  // slots contracted below
  c.mass_blocks = Compiled::MassBlocks{};
  c.ground_mass.clear();
  c.lumped_slot_alpha.clear();
  c.lumped_slot_damping.clear();

  // Which equations and rows are active. A node is active when an active element uses it, or when no element uses it
  // (a lone mass, a diaphragm's master: those take the activity of the rows that retain them). An equation is active
  // when one of its DOFs is on an active node used by an element, or, for an equation of free nodes only, when it is
  // retained by no row or by a row whose own node is active. A row is active when its node is active and every
  // equation it retains is active; a held row passes no mass and (in the kernels) no force.
  c.equation_active.assign(static_cast<std::size_t>(neq), 1);
  c.slot_active.assign(static_cast<std::size_t>(nk), 1);
  // A multi-node run decides on every process at once (the flags of shared equations OR'ed over their holders).
  const bool collective = combine && c.subdomain.count > 1;
  if (collective || std::find(active.begin(), active.end(), std::int8_t{0}) != active.end()) {
    std::vector<std::int8_t> used(static_cast<std::size_t>(N), 0), on(static_cast<std::size_t>(N), 0);
    for (std::size_t bi = 0; bi < c.batches.size(); ++bi) {
      const auto& b = c.batches[bi];
      const auto P = static_cast<std::size_t>(b.padded);
      for (std::int32_t e = 0; e < b.count; ++e)
        for (int a = 0; a < b.nnode; ++a) {
          const std::int32_t node = b.node[static_cast<std::size_t>(a) * P + static_cast<std::size_t>(e)];
          if (node < 0) continue;
          used[static_cast<std::size_t>(node)] = 1;
          if (active[bi]) on[static_cast<std::size_t>(node)] = 1;
        }
    }
    std::vector<std::int32_t> slot_node(static_cast<std::size_t>(nk), -1);
    std::vector<std::int8_t> eq_on(static_cast<std::size_t>(neq), 0), eq_used(static_cast<std::size_t>(neq), 0);
    for (std::int32_t i = 0; i < N; ++i)
      for (std::int32_t d = 0; d < n.ndf[static_cast<std::size_t>(i)]; ++d) {
        const std::int32_t q = n.equation(i, d);
        if (q < 0) continue;
        if (q >= neq) {
          slot_node[static_cast<std::size_t>(q - neq)] = i;
          continue;
        }
        if (used[static_cast<std::size_t>(i)]) eq_used[static_cast<std::size_t>(q)] = 1;
        if (on[static_cast<std::size_t>(i)]) eq_on[static_cast<std::size_t>(q)] = 1;
      }
    if (collective) {
      combine(c.subdomain, eq_on);
      combine(c.subdomain, eq_used);
    }
    // A row's own node, over every piece that holds the row.
    std::vector<std::int8_t> row_on(static_cast<std::size_t>(nk), 0), row_used(static_cast<std::size_t>(nk), 0);
    for (std::int32_t k = 0; k < nk; ++k)
      if (const auto i = slot_node[static_cast<std::size_t>(k)]; i >= 0) {
        row_on[static_cast<std::size_t>(k)] = on[static_cast<std::size_t>(i)];
        row_used[static_cast<std::size_t>(k)] = used[static_cast<std::size_t>(i)];
      }
    if (collective) {
      Subdomain rows;
      rows.id = c.subdomain.id, rows.count = c.subdomain.count;
      rows.neighbour = c.subdomain.slot_neighbour, rows.shared = c.subdomain.shared_slot;
      combine(rows, row_on);
      combine(rows, row_used);
    }
    auto node_on = [&](std::int32_t k) {
      return slot_node[static_cast<std::size_t>(k)] >= 0 && (row_on[static_cast<std::size_t>(k)] || !row_used[static_cast<std::size_t>(k)]);
    };
    std::vector<std::int8_t> retained(static_cast<std::size_t>(neq), 0), retained_on(static_cast<std::size_t>(neq), 0);
    for (std::int32_t k = 0; k < nk; ++k)
      for (auto t = n.con_start[static_cast<std::size_t>(k)]; t < n.con_start[static_cast<std::size_t>(k) + 1]; ++t) {
        const auto q = static_cast<std::size_t>(n.con_eq[static_cast<std::size_t>(t)]);
        retained[q] = 1;
        if (node_on(k)) retained_on[q] = 1;
      }
    if (collective) {
      combine(c.subdomain, retained);
      combine(c.subdomain, retained_on);
    }
    for (std::int32_t q = 0; q < neq; ++q) {
      const auto u = static_cast<std::size_t>(q);
      c.equation_active[u] = eq_on[u] ? 1 : (!eq_used[u] && (!retained[u] || retained_on[u])) ? 1 : 0;
    }
    for (std::int32_t k = 0; k < nk; ++k) {
      bool ok = node_on(k);
      for (auto t = n.con_start[static_cast<std::size_t>(k)]; ok && t < n.con_start[static_cast<std::size_t>(k) + 1]; ++t)
        ok = c.equation_active[static_cast<std::size_t>(n.con_eq[static_cast<std::size_t>(t)])] != 0;
      c.slot_active[static_cast<std::size_t>(k)] = ok ? 1 : 0;
    }
  }
  auto slot_on = [&](std::int32_t q) {
    return q < neq ? c.equation_active[static_cast<std::size_t>(q)] != 0 : c.slot_active[static_cast<std::size_t>(q - neq)] != 0;
  };

  // Element masses of the active batches into their equations (fixed DOFs drop out, tied DOFs add to their shared
  // equation), and alphaM-weighted for CentralDifference; per DOF for elements whose DOFs at a node have different
  // masses (beams: rotations), per node for the solids.
  for (std::size_t bi = 0; bi < c.batches.size(); ++bi) {
    if (!active[bi]) continue;
    const Batch& b = c.batches[bi];
    registry::for_each_pair([&]<class E, class M>(int index) {
      if (index != b.pair) return;
      using Elem = typename E::template Element<typename M::Material>;
      const auto P = static_cast<std::size_t>(b.padded);
      for (std::int32_t e = 0; e < b.count; ++e) {
        double xe[Elem::NNODE][Elem::NDM];
        for (int a = 0; a < Elem::NNODE; ++a) {
          const std::int32_t node = b.node[static_cast<std::size_t>(a) * P + static_cast<std::size_t>(e)];
          for (int d = 0; d < Elem::NDM; ++d) xe[a][d] = c.coords[static_cast<std::size_t>(d) * static_cast<std::size_t>(N) + static_cast<std::size_t>(node)];
        }
        const ParamSet& ps = b.params[static_cast<std::size_t>(b.param[static_cast<std::size_t>(e)])];
        auto p = ps.template params<Elem>();
        if constexpr (requires { p.explicitMass; }) p.explicitMass = 1;  // these are the explicit stages' masses
        if constexpr (io::is_tetrahedron(E::type)) {
          // Mesh generators write tetrahedra either way round; one turned inside out would get a negative mass.
          double xl[3][Elem::NNODE];
          Elem::local_coords(xe, xl);
          if (!has_positive_volume<typename Elem::ShapeType>(xl))
            throw io::ModelError(io::no_positive_volume(b.element, b.tag[static_cast<std::size_t>(e)]));
        }
        double mk[Elem::NDOF];
        if constexpr (requires(double* x) { Elem::lumped_mass_dof(ps.template params<Elem>(), xe, x); }) {
          Elem::lumped_mass_dof(p, xe, mk);
        } else {
          double mj[Elem::NNODE];
          Elem::lumped_mass(p, xe, mj);
          int k = 0;
          for (int a = 0; a < Elem::NNODE; ++a)
            for (int d = 0; d < Elem::NODE_NDF[a]; ++d, ++k) mk[k] = mj[a];
        }
        for (int k = 0; k < Elem::NDOF; ++k) {
          const std::int32_t q = b.eq[static_cast<std::size_t>(k) * P + static_cast<std::size_t>(e)];
          if (q < 0) continue;
          c.lumped_mass[static_cast<std::size_t>(q)] += mk[k];
          c.lumped_alpha_mass[static_cast<std::size_t>(q)] += ps.damping.alphaM * mk[k];
        }
      }
    });
  }

  // Nodal masses, damped by the alphaM of their node's Rayleigh region; those on inactive equations or rows wait.
  std::unordered_map<io::Tag, std::int32_t> internal_of_tag;
  for (std::int32_t i = 0; i < N; ++i) internal_of_tag[n.node_tag[static_cast<std::size_t>(i)]] = i;
  for (std::size_t r = 0; r < m.mass.node.size(); ++r) {
    const auto it_node = internal_of_tag.find(m.mass.node[r]);
    if (it_node == internal_of_tag.end()) continue;  // another piece's node
    const std::int32_t node = it_node->second;
    const std::int32_t q = n.equation(node, m.mass.dof[r] - 1);
    // A nodal mass counts once over the pieces that hold the node.
    const bool counted = c.subdomain.reports_node.empty() || c.subdomain.reports_node[static_cast<std::size_t>(node)];
    if (q >= 0 && slot_on(q) && counted) {
      c.lumped_mass[q] += m.mass.value[r];
      c.nodal_mass[q] += m.mass.value[r];
      const std::int32_t region = c.node_region[static_cast<std::size_t>(node)];
      if (region >= 0) {
        const double am = m.rayleigh[static_cast<std::size_t>(region)].alphaM * m.mass.value[r];
        c.nodal_alpha_mass[q] += am;
        c.lumped_alpha_mass[q] += am;  // CentralDifference's damping diagonal
      }
    }
  }
  // The nodal masses' shares: each equation's nodal mass over the active element DOFs touching it.
  c.nodal_mass_share.assign(c.nodal_mass.size(), 0.0);
  {
    std::vector<std::int32_t> touching(c.nodal_mass.size(), 0);
    for (std::size_t bi = 0; bi < c.batches.size(); ++bi) {
      if (!active[bi]) continue;
      const auto& b = c.batches[bi];
      for (std::int32_t e = 0; e < b.count; ++e)
        for (int k = 0; k < b.ndof; ++k) {
          const std::int32_t q = b.eq[static_cast<std::size_t>(k) * static_cast<std::size_t>(b.padded) + static_cast<std::size_t>(e)];
          if (q >= 0) ++touching[static_cast<std::size_t>(q)];
        }
    }
    for (std::size_t q = 0; q < touching.size(); ++q)
      if (touching[q] > 0) c.nodal_mass_share[q] = c.nodal_mass[q] / touching[q];
  }
  // The constrained DOFs' masses onto their equations, for the explicit stages: row-sum
  // lumping of T^T M T for the embedded translations (weights summing to one: exact total mass
  // and centre of mass), the exact T^T M T blocks for rigid links and diaphragms (their
  // translation rows carry the master's rotations with lever arms). The nodal masses keep their
  // slots (the operator applies them exactly); so do the shares above (an element on a
  // constrained DOF sees only that DOF's own nodal mass in its stable step: conservative).
  if (n.num_constrained() > 0) {
    auto row = [&](std::int32_t k) {
      return std::pair{n.con_start[static_cast<std::size_t>(k)], n.con_start[static_cast<std::size_t>(k) + 1]};
    };
    // Equations coupled by exact rows: union-find.
    std::vector<std::int32_t> parent(static_cast<std::size_t>(neq));
    for (std::int32_t q = 0; q < neq; ++q) parent[static_cast<std::size_t>(q)] = q;
    std::function<std::int32_t(std::int32_t)> find = [&](std::int32_t q) {
      while (parent[static_cast<std::size_t>(q)] != q) q = parent[static_cast<std::size_t>(q)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(q)])];
      return q;
    };
    std::vector<std::int32_t> coupled;  // equations in an exact row with two or more terms
    for (std::int32_t k = 0; k < n.num_constrained(); ++k) {
      if (!n.con_exact[static_cast<std::size_t>(k)] || !c.slot_active[static_cast<std::size_t>(k)]) continue;
      const auto [a, b] = row(k);
      if (b - a > 1)
        for (auto t = a; t < b; ++t) coupled.push_back(n.con_eq[static_cast<std::size_t>(t)]);
      for (auto t = a + 1; t < b; ++t) {
        const auto r1 = find(n.con_eq[static_cast<std::size_t>(a)]), r2 = find(n.con_eq[static_cast<std::size_t>(t)]);
        if (r1 != r2) parent[static_cast<std::size_t>(std::max(r1, r2))] = std::min(r1, r2);
      }
    }
    std::map<std::int32_t, std::vector<std::int32_t>> members_of;  // root -> equations, ascending
    std::sort(coupled.begin(), coupled.end());
    coupled.erase(std::unique(coupled.begin(), coupled.end()), coupled.end());
    for (const auto q : coupled) members_of[find(q)].push_back(q);
    // A block of n equations costs n^2 doubles (and its inverse as many) and n^2 operations per explicit step, on
    // one thread: rigid links and diaphragms couple a few equations, a pile of OpenSees' embedded beam interface
    // the few hundred soil equations it follows.
    constexpr std::size_t kMaxBlock = 3000;
    auto& mb = c.mass_blocks;
    std::vector<std::int32_t> block_of(static_cast<std::size_t>(neq), -1), pos(static_cast<std::size_t>(neq), -1);
    for (const auto& [root, list] : members_of) {
      if (list.size() > kMaxBlock)
        throw io::UnsupportedComponent("unsupported component: exact constraints (rigid links, diaphragms, an embedded "
                                       "beam interface) couple " +
                                       std::to_string(list.size()) + " equations into one mass block (at most " +
                                       std::to_string(kMaxBlock) + " so far)");
      const auto b = static_cast<std::int32_t>(mb.count());
      for (std::size_t i = 0; i < list.size(); ++i) {
        block_of[static_cast<std::size_t>(list[i])] = b;
        pos[static_cast<std::size_t>(list[i])] = static_cast<std::int32_t>(i);
        mb.eq.push_back(list[i]);
      }
      mb.start.push_back(static_cast<std::int32_t>(mb.eq.size()));
      const auto nb = static_cast<std::int64_t>(list.size());
      mb.offset.push_back(mb.offset.back() + nb * nb);
    }
    mb.M.assign(static_cast<std::size_t>(mb.offset.back()), 0.0);
    mb.C.assign(mb.M.size(), 0.0);
    // The equations' own masses on the blocks' diagonals.
    for (std::size_t b = 0; b < mb.count(); ++b) {
      const auto nb = mb.start[b + 1] - mb.start[b];
      for (std::int32_t i = 0; i < nb; ++i) {
        const auto q = static_cast<std::size_t>(mb.eq[static_cast<std::size_t>(mb.start[b] + i)]);
        mb.M[static_cast<std::size_t>(mb.offset[b] + i * nb + i)] = c.lumped_mass[q];
        mb.C[static_cast<std::size_t>(mb.offset[b] + i * nb + i)] = c.lumped_alpha_mass[q];
      }
    }
    // The ground-motion mass (T^T M R)_q of each equation: its own mass plus w m of the slots
    // in its translational direction (a rotation's inertia takes no ground load).
    c.ground_mass.assign(c.lumped_mass.begin(), c.lumped_mass.begin() + neq);
    for (std::int32_t k = 0; k < n.num_constrained(); ++k) {
      if (!c.slot_active[static_cast<std::size_t>(k)]) continue;  // held: no mass reaches its equations
      const auto s_ = static_cast<std::size_t>(neq + k);
      const double ms = c.lumped_mass[s_], cs = c.lumped_alpha_mass[s_];
      const auto [a, b] = row(k);
      const int dir = c.eq_dof[s_];
      for (auto t = a; t < b; ++t) {
        const auto q = static_cast<std::size_t>(n.con_eq[static_cast<std::size_t>(t)]);
        if (dir < 3 && c.eq_dof[q] == dir) c.ground_mass[q] += n.con_weight[static_cast<std::size_t>(t)] * ms;
      }
      if (!n.con_exact[static_cast<std::size_t>(k)]) {
        // Dominant lumping: m |w_i| sum_j |w_j| on each equation, never below the exact
        // m w w^T (Cauchy-Schwarz), so the explicit stable step stays an upper bound. For the
        // embedded translations (weights >= 0 summing to one) it is the row-sum lumping (exact
        // total mass and centre of mass); for the rotation tie (weights summing to zero) it
        // keeps the rotary inertia that a row sum would drop.
        double S = 0.0;
        for (auto t = a; t < b; ++t) S += std::abs(n.con_weight[static_cast<std::size_t>(t)]);
        if (cs != 0.0) {
          if (c.lumped_slot_alpha.empty()) {
            c.lumped_slot_alpha.assign(static_cast<std::size_t>(n.num_constrained()), 0.0);
            c.lumped_slot_damping.assign(static_cast<std::size_t>(neq), 0.0);
          }
          c.lumped_slot_alpha[static_cast<std::size_t>(k)] = cs;
        }
        for (auto t = a; t < b; ++t) {
          const auto q = static_cast<std::size_t>(n.con_eq[static_cast<std::size_t>(t)]);
          const double w = std::abs(n.con_weight[static_cast<std::size_t>(t)]) * S;
          c.lumped_mass[q] += w * ms;
          c.lumped_alpha_mass[q] += w * cs;
          if (cs != 0.0) c.lumped_slot_damping[q] += w * cs;
          if (block_of[q] >= 0) {
            const auto bb = static_cast<std::size_t>(block_of[q]);
            const auto nb = mb.start[bb + 1] - mb.start[bb];
            const auto ii = static_cast<std::size_t>(mb.offset[bb] + pos[q] * nb + pos[q]);
            mb.M[ii] += w * ms;
            mb.C[ii] += w * cs;
          }
        }
        continue;
      }
      for (auto t1 = a; t1 < b; ++t1) {
        const auto q1 = static_cast<std::size_t>(n.con_eq[static_cast<std::size_t>(t1)]);
        const double w1 = n.con_weight[static_cast<std::size_t>(t1)];
        c.lumped_mass[q1] += w1 * w1 * ms;  // the diagonal of T^T M T
        c.lumped_alpha_mass[q1] += w1 * w1 * cs;
        if (block_of[q1] < 0) continue;  // a single equation: the diagonal is exact
        const auto bb = static_cast<std::size_t>(block_of[q1]);
        const auto nb = mb.start[bb + 1] - mb.start[bb];
        for (auto t2 = a; t2 < b; ++t2) {
          const auto q2 = static_cast<std::size_t>(n.con_eq[static_cast<std::size_t>(t2)]);
          const double w2 = n.con_weight[static_cast<std::size_t>(t2)];
          const auto ii = static_cast<std::size_t>(mb.offset[bb] + pos[q1] * nb + pos[q2]);
          mb.M[ii] += w1 * w2 * ms;
          mb.C[ii] += w1 * w2 * cs;
        }
      }
    }
    c.lumped_mass.resize(static_cast<std::size_t>(neq));
    c.lumped_alpha_mass.resize(static_cast<std::size_t>(neq));
  }
}

namespace {
void switch_activity(const Compiled& c, std::int32_t signature, std::int32_t action, std::int8_t& active) {
  const auto& sig = c.signatures[static_cast<std::size_t>(signature)];
  if (std::find(sig.begin(), sig.end(), action) != sig.end()) active = c.action_activates[static_cast<std::size_t>(action)];
}
}  // namespace

std::vector<std::int8_t> batch_activity_after(const Compiled& c, std::vector<std::int8_t> active, std::int32_t action) {
  for (std::size_t i = 0; i < c.batches.size(); ++i) switch_activity(c, c.batches[i].signature, action, active[i]);
  return active;
}

std::vector<std::int8_t> contact_activity_after(const Compiled& c, std::vector<std::int8_t> active, std::int32_t action) {
  for (std::size_t i = 0; i < active.size(); ++i) switch_activity(c, c.contacts.signature[i], action, active[i]);
  return active;
}

std::int64_t memory_estimate_bytes(const Compiled& c) {
  const std::int64_t neq = c.dofs.num_equations, N = c.dofs.num_nodes();
  std::int64_t bytes = 0;
  bytes += 3 * N * 8;    // coordinates
  bytes += 9 * neq * 8;  // u, v (two), a, f_int, mass, alpha mass, scratch
  for (const auto& b : c.batches) {
    const std::int64_t P = b.padded;
    bytes += P * 4 * (1 + b.nnode + b.ndof + 1);  // tag, nodes, equations, param index
    bytes += 2 * P * b.nstate * 8;                // material state, committed and trial
    bytes += P * b.compact_bytes;                 // compacted corrector buffers
    for (const auto& ps : b.params) bytes += static_cast<std::int64_t>(ps.element.bytes.size()) + 64;
    bytes += static_cast<std::int64_t>(b.color_elements.size() + b.color_start.size()) * 4;
  }
  return bytes;
}

}  // namespace femorax::compile
