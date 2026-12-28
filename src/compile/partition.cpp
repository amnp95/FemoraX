#include "compile/partition.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace femorax::compile {

double element_cost(const io::Model& m, const io::ElementGroup& g, bool gpu) {
  const bool section = io::uses_section(g.type);
  const io::NDMaterial* mat = nullptr;
  for (const auto& x : m.materials)
    if (x.tag == g.material) {
      if (io::is_section(x) == section) {
        mat = &x;
        break;
      }
    }
  auto fibers = [&]() -> double {
    if (mat)
      if (const auto* f = std::get_if<io::FiberSection3dData>(&mat->data)) return static_cast<double>(f->material.size());
    return 0.0;
  };
  // A layered shell over an elastic one.
  auto layers = [&]() -> double {
    if (mat)
      if (const auto* s = std::get_if<io::LayeredShellSectionData>(&mat->data)) return 5.0 * static_cast<double>(s->material.size());
    return 1.0;
  };
  switch (g.type) {
    case io::ElementType::StdBrick:
    case io::ElementType::SSPbrick:
    case io::ElementType::FourNodeTetrahedron:
    case io::ElementType::TenNodeTetrahedron: {
      const double base = g.type == io::ElementType::SSPbrick              ? 0.7
                          : g.type == io::ElementType::FourNodeTetrahedron ? 0.4
                          : g.type == io::ElementType::TenNodeTetrahedron  ? 0.8
                                                                           : 1.0;
      const bool yielding = mat && (std::holds_alternative<io::PressureDependMultiYieldData>(mat->data) ||
                                    std::holds_alternative<io::PressureIndependMultiYieldData>(mat->data));
      return yielding ? 30.0 * base : base;
    }
    case io::ElementType::DispBeamColumn:
      return 1.0 + 0.1 * g.beam.points * std::max(1.0, fibers() / 4.0);
    case io::ElementType::ForceBeamColumn:
      return 4.0 + 0.4 * g.beam.points * std::max(1.0, fibers() / 4.0);
    case io::ElementType::FourNodeShell: return 0.6 * layers();
    case io::ElementType::ThreeNodeShell: return 0.4 * layers();
    case io::ElementType::TrussSection:
      return 0.3 * std::max(1.0, fibers() / 4.0);
    case io::ElementType::Cable: return 0.2;
    case io::ElementType::Link: return 0.4;
    // Its two evaluations of a step read 6.9 KB of operators: 5 elastic bricks on 72 Grace cores, 23 on an H200 (2026-12-27).
    case io::ElementType::PML: return gpu ? 23.0 : 5.0;
    case io::ElementType::EmbeddedNodeContact:
    case io::ElementType::NodeContact: return 0.4;
    default:
      return 2.0;
  }
}

double Partition::imbalance() const {
  if (weight.empty()) return 1.0;
  const double total = std::accumulate(weight.begin(), weight.end(), 0.0);
  return total > 0.0 ? *std::max_element(weight.begin(), weight.end()) / (total / static_cast<double>(weight.size())) : 1.0;
}

std::string Partition::report() const {
  std::string s = std::to_string(pieces) + " pieces from " + std::to_string(units) + " units; the heaviest " +
                  std::to_string(imbalance()).substr(0, 5) + " times the mean;";
  for (int p = 0; p < pieces; ++p)
    s += " [" + std::to_string(p) + ": " + std::to_string(elements[static_cast<std::size_t>(p)]) + " elements, " +
         std::to_string(border_nodes[static_cast<std::size_t>(p)]) + " border nodes]";
  return s;
}

Partition cut_into_pieces(const io::Model& m, const DofNumbering& n, int pieces, bool gpu) {
  if (pieces < 1) throw std::invalid_argument("cut_into_pieces: at least one piece");
  // Elements in model order: their nodes (model node indices), centroid and cost.
  std::unordered_map<io::Tag, std::int32_t> node_index;
  for (std::size_t i = 0; i < m.nodes.tags.size(); ++i) node_index[m.nodes.tags[i]] = static_cast<std::int32_t>(i);
  std::vector<std::int64_t> start{0};
  std::vector<std::int32_t> enodes;
  std::vector<double> cx, cy, cz, cost;
  std::vector<char> structural;
  for (const auto& g : m.elements) {
    const int nn = io::node_count(g);
    const double c = element_cost(m, g, gpu);
    const bool member = io::is_member(g.type);  // a frame stays whole; a shell is cut as the soil is
    for (std::size_t e = 0; e < g.size(); ++e) {
      double x = 0.0, y = 0.0, z = 0.0;
      for (int a = 0; a < nn; ++a) {
        const auto i = node_index.at(g.connectivity[e * static_cast<std::size_t>(nn) + static_cast<std::size_t>(a)]);
        enodes.push_back(i);
        x += m.nodes.coords[3 * static_cast<std::size_t>(i)];
        y += m.nodes.coords[3 * static_cast<std::size_t>(i) + 1];
        z += m.nodes.coords[3 * static_cast<std::size_t>(i) + 2];
      }
      start.push_back(static_cast<std::int64_t>(enodes.size()));
      cx.push_back(x / nn), cy.push_back(y / nn), cz.push_back(z / nn);
      cost.push_back(c);
      structural.push_back(member ? 1 : 0);
    }
  }
  const auto E = static_cast<std::int32_t>(cost.size());
  const auto N = static_cast<std::int32_t>(m.nodes.tags.size());
  // Elements at each node.
  std::vector<std::vector<std::int32_t>> at_node(static_cast<std::size_t>(N));
  for (std::int32_t e = 0; e < E; ++e)
    for (auto t = start[static_cast<std::size_t>(e)]; t < start[static_cast<std::size_t>(e) + 1]; ++t)
      at_node[static_cast<std::size_t>(enodes[static_cast<std::size_t>(t)])].push_back(e);
  // Units: union-find over elements.
  std::vector<std::int32_t> parent(static_cast<std::size_t>(E));
  std::iota(parent.begin(), parent.end(), 0);
  std::function<std::int32_t(std::int32_t)> find = [&](std::int32_t x) {
    while (parent[static_cast<std::size_t>(x)] != x) x = parent[static_cast<std::size_t>(x)] = parent[static_cast<std::size_t>(parent[static_cast<std::size_t>(x)])];
    return x;
  };
  auto join = [&](std::int32_t a, std::int32_t b) {
    a = find(a), b = find(b);
    if (a != b) parent[static_cast<std::size_t>(std::max(a, b))] = std::min(a, b);
  };
  // Connected structural members.
  for (std::int32_t i = 0; i < N; ++i) {
    std::int32_t first = -1;
    for (const auto e : at_node[static_cast<std::size_t>(i)])
      if (structural[static_cast<std::size_t>(e)]) {
        if (first < 0) first = e;
        else join(first, e);
      }
  }
  // Constraint rows and contacts. What stays in one piece: the elements at every node of an equation that an exact row
  // retains (its mass block) or that a contact reads, and at the rows' own nodes. Any other row (an embedded node) may be
  // cut: every piece with an element at its node holds it (compile/batches.cpp); its node's elements stay with an
  // equation of the first kind that it retains. The numbering's nodes are in its internal order (node_model_index).
  const bool contacts = std::any_of(m.elements.begin(), m.elements.end(), [](const auto& g) { return io::is_contact(g.type); });
  if (n.num_constrained() > 0 || contacts) {
    const std::int32_t neq = n.num_equations, nk = n.num_constrained();
    std::vector<std::vector<std::int32_t>> nodes_of_eq(static_cast<std::size_t>(neq));
    std::vector<std::int32_t> slot_node(static_cast<std::size_t>(nk), -1), internal(static_cast<std::size_t>(N), -1);
    for (std::int32_t i = 0; i < n.num_nodes(); ++i) {
      const std::int32_t mi = n.node_model_index[static_cast<std::size_t>(i)];
      internal[static_cast<std::size_t>(mi)] = i;
      for (std::int32_t d = 0; d < n.ndf[static_cast<std::size_t>(i)]; ++d) {
        const std::int32_t q = n.equation(i, d);
        if (q < 0) continue;
        if (q < neq) nodes_of_eq[static_cast<std::size_t>(q)].push_back(mi);
        else slot_node[static_cast<std::size_t>(q - neq)] = mi;
      }
    }
    constexpr std::int32_t kCut = -2;  // an equation that pieces may share
    std::vector<std::int32_t> anchor_of(static_cast<std::size_t>(neq), kCut);  // the others: an element of their unit (-1: none)
    std::vector<char> whole_row(static_cast<std::size_t>(nk), 0);
    // The elements at a node join `anchor`, an element (-1: none yet).
    const auto join_node = [&](std::int32_t node, std::int32_t& anchor) {
      for (const auto e : at_node[static_cast<std::size_t>(node)]) {
        if (anchor < 0) anchor = e;
        else join(anchor, e);
      }
    };
    const auto join_row = [&](std::int32_t k, std::int32_t anchor) {
      const auto b = n.con_start[static_cast<std::size_t>(k)], e = n.con_start[static_cast<std::size_t>(k) + 1];
      whole_row[static_cast<std::size_t>(k)] = 1;
      if (const auto node = slot_node[static_cast<std::size_t>(k)]; node >= 0) join_node(node, anchor);
      for (auto t = b; t < e; ++t) {
        const auto q = static_cast<std::size_t>(n.con_eq[static_cast<std::size_t>(t)]);
        for (const auto node : nodes_of_eq[q]) join_node(node, anchor);
        if (anchor < 0) anchor = std::max(anchor_of[q], -1);
        else if (anchor_of[q] >= 0) join(anchor, anchor_of[q]);
      }
      for (auto t = b; t < e; ++t) {
        anchor_of[static_cast<std::size_t>(n.con_eq[static_cast<std::size_t>(t)])] = anchor;
      }
    };
    for (std::int32_t k = 0; k < nk; ++k)
      if (n.con_exact[static_cast<std::size_t>(k)]) join_row(k, -1);
    std::int32_t first = 0;
    for (const auto& g : m.elements) {
      const auto last = first + static_cast<std::int32_t>(g.size());
      for (std::int32_t e = first; io::is_contact(g.type) && e < last; ++e)
        for (auto t = start[static_cast<std::size_t>(e)]; t < start[static_cast<std::size_t>(e) + 1]; ++t) {
          const auto node = enodes[static_cast<std::size_t>(t)];
          std::int32_t anchor = e;
          join_node(node, anchor);
          for (std::int32_t d = 0; d < 3; ++d) {
            const std::int32_t q = n.equation(internal[static_cast<std::size_t>(node)], d);
            if (q >= neq) {
              join_row(q - neq, e);
            } else if (q >= 0) {
              for (const auto other : nodes_of_eq[static_cast<std::size_t>(q)]) join_node(other, anchor);
              if (anchor_of[static_cast<std::size_t>(q)] >= 0) join(e, anchor_of[static_cast<std::size_t>(q)]);
              anchor_of[static_cast<std::size_t>(q)] = e;
            }
          }
        }
      first = last;
    }
    // The other rows join the equations of the first kind that they retain; what else they retain may still be shared.
    for (std::int32_t k = 0; k < nk; ++k) {
      if (whole_row[static_cast<std::size_t>(k)]) continue;
      for (auto t = n.con_start[static_cast<std::size_t>(k)]; t < n.con_start[static_cast<std::size_t>(k) + 1]; ++t)
        if (std::int32_t a = anchor_of[static_cast<std::size_t>(n.con_eq[static_cast<std::size_t>(t)])]; a >= 0)
          join_node(slot_node[static_cast<std::size_t>(k)], a);
    }
  }
  // The units: weighted centroids and costs, numbered by their lowest element.
  std::vector<std::int32_t> unit_of(static_cast<std::size_t>(E));
  std::vector<double> ux, uy, uz, uw;
  std::unordered_map<std::int32_t, std::int32_t> unit_of_root;
  for (std::int32_t e = 0; e < E; ++e) {
    const auto r = find(e);
    auto [it, fresh] = unit_of_root.emplace(r, static_cast<std::int32_t>(uw.size()));
    if (fresh) ux.push_back(0.0), uy.push_back(0.0), uz.push_back(0.0), uw.push_back(0.0);
    const auto u = static_cast<std::size_t>(it->second);
    unit_of[static_cast<std::size_t>(e)] = it->second;
    const double w = cost[static_cast<std::size_t>(e)];
    ux[u] += w * cx[static_cast<std::size_t>(e)], uy[u] += w * cy[static_cast<std::size_t>(e)], uz[u] += w * cz[static_cast<std::size_t>(e)];
    uw[u] += w;
  }
  for (std::size_t u = 0; u < uw.size(); ++u)
    if (uw[u] > 0.0) ux[u] /= uw[u], uy[u] /= uw[u], uz[u] /= uw[u];
  // Recursive coordinate bisection of the units: each cut along the longest extent of the units' centroids, at the
  // cumulative cost closest to the share of its first side's pieces.
  std::vector<std::int32_t> piece_of_unit(uw.size(), 0);
  std::function<void(std::vector<std::int32_t>&, int, int)> cut = [&](std::vector<std::int32_t>& list, int first,
                                                                     int count) {
    if (count <= 1 || list.size() <= 1) {
      for (const auto u : list) piece_of_unit[static_cast<std::size_t>(u)] = first;
      return;
    }
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (const auto u : list) {
      const double p[3] = {ux[static_cast<std::size_t>(u)], uy[static_cast<std::size_t>(u)], uz[static_cast<std::size_t>(u)]};
      for (int d = 0; d < 3; ++d) lo[d] = std::min(lo[d], p[d]), hi[d] = std::max(hi[d], p[d]);
    }
    int axis = 0;
    for (int d = 1; d < 3; ++d)
      if (hi[d] - lo[d] > hi[axis] - lo[axis]) axis = d;
    const std::vector<double>& key = axis == 0 ? ux : axis == 1 ? uy : uz;
    std::sort(list.begin(), list.end(), [&](std::int32_t a, std::int32_t b) {
      const double ka = key[static_cast<std::size_t>(a)], kb = key[static_cast<std::size_t>(b)];
      return ka != kb ? ka < kb : a < b;
    });
    const int c1 = count / 2;
    double total = 0.0;
    for (const auto u : list) total += uw[static_cast<std::size_t>(u)];
    const double target = total * c1 / count;
    std::size_t split = 0;
    double sum = 0.0;
    while (split < list.size() && sum + 0.5 * uw[static_cast<std::size_t>(list[split])] < target) sum += uw[static_cast<std::size_t>(list[split++])];
    split = std::clamp<std::size_t>(split, 1, list.size() - 1);
    std::vector<std::int32_t> a(list.begin(), list.begin() + static_cast<std::ptrdiff_t>(split)),
        b(list.begin() + static_cast<std::ptrdiff_t>(split), list.end());
    cut(a, first, c1);
    cut(b, first + c1, count - c1);
  };
  std::vector<std::int32_t> all(uw.size());
  std::iota(all.begin(), all.end(), 0);
  cut(all, 0, pieces);

  Partition p;
  p.pieces = pieces;
  p.units = static_cast<std::int64_t>(uw.size());
  p.piece_of_element.resize(static_cast<std::size_t>(E));
  p.weight.assign(static_cast<std::size_t>(pieces), 0.0);
  p.elements.assign(static_cast<std::size_t>(pieces), 0);
  for (std::int32_t e = 0; e < E; ++e) {
    const auto piece = piece_of_unit[static_cast<std::size_t>(unit_of[static_cast<std::size_t>(e)])];
    p.piece_of_element[static_cast<std::size_t>(e)] = piece;
    p.weight[static_cast<std::size_t>(piece)] += cost[static_cast<std::size_t>(e)];
    ++p.elements[static_cast<std::size_t>(piece)];
  }
  p.border_nodes.assign(static_cast<std::size_t>(pieces), 0);
  for (std::int32_t i = 0; i < N; ++i) {
    const auto& es = at_node[static_cast<std::size_t>(i)];
    if (es.empty()) continue;
    std::vector<std::int32_t> ps;
    for (const auto e : es) ps.push_back(p.piece_of_element[static_cast<std::size_t>(e)]);
    std::sort(ps.begin(), ps.end());
    ps.erase(std::unique(ps.begin(), ps.end()), ps.end());
    if (ps.size() > 1)
      for (const auto q : ps) ++p.border_nodes[static_cast<std::size_t>(q)];
  }
  return p;
}

}  // namespace femorax::compile
