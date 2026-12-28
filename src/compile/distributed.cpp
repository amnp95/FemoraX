#include "compile/distributed.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "compile/dof_numbering.hpp"
#include "compile/embedded_beam_interface.hpp"
#include "compile/partition.hpp"
#include "io/model_reader.hpp"

namespace femorax::compile {

namespace {

using I64 = std::int64_t;
using Tag = io::Tag;
using Rows = std::vector<std::vector<I64>>;
using DRows = std::vector<std::vector<double>>;

[[noreturn]] void invalid(const std::string& s) { throw io::ModelError(s); }

// The directory process of a node tag (and of a DOF key, tag * 16 + DOF).
// Non-negative for any tag, so an invalid (negative) reference is reported as missing, not used as an index.
int dir_of(I64 tag, int processes) { return static_cast<int>(((tag % processes) + processes) % processes); }
constexpr I64 kDofKey = 16;

// Doubles in an order-preserving unsigned form, so a bisection on a coordinate is a bisection on integers.
std::uint64_t ord(double x) {
  const auto b = std::bit_cast<std::uint64_t>(x);
  return (b >> 63) ? ~b : (b | (std::uint64_t{1} << 63));
}

struct NodeData {
  I64 row = -1;  // the node's row in /nodes
  std::int32_t ndf = -1;
  double x[3] = {0.0, 0.0, 0.0};
};

// One unit of the cut: an element, or a structure (members joined by shared nodes and constraint rows).
struct Item {
  std::uint64_t k[3];  // ord of the centroid's coordinates
  I64 id = 0;          // the lowest element model index (the serial cutter's tie-break)
  double w = 0.0;
  std::int32_t part = 0;
};

bool before(const Item& a, int axis, std::uint64_t v, I64 id) {
  return a.k[axis] != v ? a.k[axis] < v : a.id < id;
}

// The parts of the bisection: pieces [first, first + count).
struct Part {
  int first = 0, count = 1;
};

// The weighted recursive coordinate bisection of compile/partition.cpp, on the items of every process at once. On
// return each item's part is a piece (Part::first of a part with one piece, or the first piece of a part that had at
// most one unit). Deterministic for a given number of processes: every decision is a function of sums in rank order.
void bisect(std::vector<Item>& items, int pieces, const parallel::Comm& comm) {
  std::vector<Part> parts{{0, pieces}};
  std::vector<std::int32_t> final_piece;  // per part, once it no longer splits: its piece
  for (;;) {
    std::vector<int> active;
    for (std::size_t p = 0; p < parts.size(); ++p)
      if (parts[p].count > 1) active.push_back(static_cast<int>(p));
    if (active.empty()) break;
    const auto na = active.size();
    std::vector<int> slot(parts.size(), -1);
    for (std::size_t a = 0; a < na; ++a) slot[static_cast<std::size_t>(active[a])] = static_cast<int>(a);
    // The local items of each active part.
    std::vector<std::vector<std::size_t>> mine(na);
    for (std::size_t i = 0; i < items.size(); ++i)
      if (const int a = slot[static_cast<std::size_t>(items[i].part)]; a >= 0) mine[static_cast<std::size_t>(a)].push_back(i);
    // Bounding boxes (of the centroids, as ord values turned back), weights and counts.
    std::vector<double> lo(3 * na, 1e300), hi(3 * na, -1e300), tw(2 * na, 0.0);
    for (std::size_t a = 0; a < na; ++a) {
      for (const auto i : mine[a]) {
        for (int d = 0; d < 3; ++d) {
          const auto b = items[i].k[d];
          const double x = std::bit_cast<double>((b >> 63) ? (b & ~(std::uint64_t{1} << 63)) : ~b);
          lo[3 * a + static_cast<std::size_t>(d)] = std::min(lo[3 * a + static_cast<std::size_t>(d)], x);
          hi[3 * a + static_cast<std::size_t>(d)] = std::max(hi[3 * a + static_cast<std::size_t>(d)], x);
        }
        tw[2 * a] += items[i].w;
        tw[2 * a + 1] += 1.0;
      }
    }
    comm.min(lo);
    comm.max(hi);
    comm.sum(tw);
    std::vector<int> axis(na, 0);
    std::vector<double> target(na, 0.0);
    std::vector<char> splits(na, 1);
    for (std::size_t a = 0; a < na; ++a) {
      const auto& P = parts[static_cast<std::size_t>(active[a])];
      if (tw[2 * a + 1] <= 1.0) splits[a] = 0;  // at most one unit: all of it to the first piece
      for (int d = 1; d < 3; ++d)
        if (hi[3 * a + static_cast<std::size_t>(d)] - lo[3 * a + static_cast<std::size_t>(d)] >
            hi[3 * a + static_cast<std::size_t>(axis[a])] - lo[3 * a + static_cast<std::size_t>(axis[a])])
          axis[a] = d;
      target[a] = tw[2 * a] * (P.count / 2) / P.count;
    }
    // Each part's local items sorted along its axis, with prefix weights: a trial cut is a binary search.
    std::vector<std::vector<double>> prefix(na);
    for (std::size_t a = 0; a < na; ++a) {
      auto& v = mine[a];
      const int ax = axis[a];
      std::sort(v.begin(), v.end(), [&](std::size_t x, std::size_t y) {
        return items[x].k[ax] != items[y].k[ax] ? items[x].k[ax] < items[y].k[ax] : items[x].id < items[y].id;
      });
      prefix[a].assign(v.size() + 1, 0.0);
      for (std::size_t t = 0; t < v.size(); ++t) prefix[a][t + 1] = prefix[a][t] + items[v[t]].w;
    }
    // The number of local items of part a before the cut (v, id) (keys below it), and their weight.
    auto below = [&](std::size_t a, std::uint64_t v, I64 id) -> std::size_t {
      const auto& list = mine[a];
      const int ax = axis[a];
      return static_cast<std::size_t>(
          std::partition_point(list.begin(), list.end(), [&](std::size_t i) { return before(items[i], ax, v, id); }) -
          list.begin());
    };
    // Stage A: the smallest coordinate value v with W(key <= (v, max id)) >= target.
    std::vector<std::uint64_t> L(na), H(na);
    for (std::size_t a = 0; a < na; ++a) {
      L[a] = ord(lo[3 * a + static_cast<std::size_t>(axis[a])]);
      H[a] = ord(hi[3 * a + static_cast<std::size_t>(axis[a])]);
    }
    constexpr I64 kMaxId = std::numeric_limits<I64>::max();
    for (;;) {
      bool any = false;
      for (std::size_t a = 0; a < na; ++a) any = any || (splits[a] && L[a] < H[a]);
      if (!any) break;
      std::vector<double> w(na, 0.0);
      std::vector<std::uint64_t> M(na);
      for (std::size_t a = 0; a < na; ++a) {
        M[a] = L[a] + (H[a] - L[a]) / 2;
        if (splits[a] && L[a] < H[a]) w[a] = prefix[a][below(a, M[a], kMaxId)];
      }
      comm.sum(w);
      for (std::size_t a = 0; a < na; ++a) {
        if (!(splits[a] && L[a] < H[a])) continue;
        if (w[a] >= target[a]) H[a] = M[a];
        else L[a] = M[a] + 1;
      }
    }
    // Stage B: among the items with that value, the smallest id with W(key <= (v, id)) >= target.
    std::vector<I64> IL(na, 0), IH(na, kMaxId - 1);
    for (;;) {
      bool any = false;
      for (std::size_t a = 0; a < na; ++a) any = any || (splits[a] && IL[a] < IH[a]);
      if (!any) break;
      std::vector<double> w(na, 0.0);
      std::vector<I64> M(na);
      for (std::size_t a = 0; a < na; ++a) {
        M[a] = IL[a] + (IH[a] - IL[a]) / 2;
        if (splits[a] && IL[a] < IH[a]) w[a] = prefix[a][below(a, L[a], M[a] + 1)];
      }
      comm.sum(w);
      for (std::size_t a = 0; a < na; ++a) {
        if (!(splits[a] && IL[a] < IH[a])) continue;
        if (w[a] >= target[a]) IH[a] = M[a];
        else IL[a] = M[a] + 1;
      }
    }
    // The boundary unit u* = (L, IL): its weight, the weight and count up to it, the midpoint rule, the clamp.
    std::vector<double> s(3 * na, 0.0);
    for (std::size_t a = 0; a < na; ++a) {
      if (!splits[a]) continue;
      const std::size_t le = below(a, L[a], IL[a] + 1), lt = below(a, L[a], IL[a]);
      s[3 * a] = prefix[a][le];
      s[3 * a + 1] = static_cast<double>(le);
      s[3 * a + 2] = prefix[a][le] - prefix[a][lt];  // the weight of u* if it is here
    }
    comm.sum(s);
    std::vector<Part> next;
    std::vector<std::int32_t> to_first(na), to_second(na);
    for (std::size_t a = 0; a < na; ++a) {
      const auto& P = parts[static_cast<std::size_t>(active[a])];
      const int c1 = P.count / 2;
      to_first[a] = static_cast<std::int32_t>(parts.size() + next.size());
      next.push_back({P.first, c1});
      to_second[a] = static_cast<std::int32_t>(parts.size() + next.size());
      next.push_back({P.first + c1, P.count - c1});
    }
    for (std::size_t a = 0; a < na; ++a) {
      const int p = active[a];
      if (!splits[a]) {  // at most one unit: all of it to the part's first piece
        parts[static_cast<std::size_t>(p)].count = 1;
        continue;
      }
      const double wle = s[3 * a], nle = s[3 * a + 1], wu = s[3 * a + 2];
      bool with_u = (wle - wu) + 0.5 * wu < target[a];
      const double nfirst = nle - (with_u ? 0.0 : 1.0);
      if (nfirst < 0.5) with_u = true;
      if (nfirst > tw[2 * a + 1] - 0.5) with_u = false;
      for (const auto i : mine[a]) {
        const bool lt = before(items[i], axis[a], L[a], IL[a]);
        const bool eq = !lt && items[i].k[axis[a]] == L[a] && items[i].id == IL[a];
        items[i].part = (lt || (eq && with_u)) ? to_first[a] : to_second[a];
      }
    }
    parts.insert(parts.end(), next.begin(), next.end());
    // A split part's own entry is retired (count 0); its items moved on.
    for (std::size_t a = 0; a < na; ++a)
      if (splits[a]) parts[static_cast<std::size_t>(active[a])].count = 0;
  }
  for (auto& it : items) it.part = parts[static_cast<std::size_t>(it.part)].first;
  (void)final_piece;
}

// Unique values of a vector, sorted.
template <class T>
void unique_sorted(std::vector<T>& v) {
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
}

// The checks of the reader's validation that need the whole model (io/model_reader.cpp, validate): every node and
// element named by masses, constraints, loads, damping regions, recorders, regions and activation steps exists, with
// the DOFs named. These lists are on every process; each process checks every P-th entry, through the directories.
template <class Ask>
void check_references(const io::Model& mb, const parallel::Comm& comm, const Ask& ask,
                      const std::unordered_set<I64>& element_directory, const std::vector<char>& whole, int max_ndf) {
  const int P = comm.size(), R = comm.rank();
  struct NodeRef {
    Tag node;
    std::int32_t dof, need;  // dof 0: the node only; need: 0, 3 (at least 3 DOFs) or 6 (exactly 6)
    std::size_t where;
  };
  struct ElementRef {
    Tag tag;
    bool beam;  // an element load: a dispBeamColumn or forceBeamColumn element
    std::size_t where;
  };
  std::vector<std::string> wheres;
  std::vector<NodeRef> nodes;
  std::vector<ElementRef> elements;
  I64 entry = 0;  // a running index over every list, the same on every process
  const auto mine = [&] { return (entry++ % P) == R; };
  const auto place = [&](std::string w) {
    wheres.push_back(std::move(w));
    return wheres.size() - 1;
  };
  const auto node = [&](Tag n, std::int32_t dof, std::int32_t need, std::size_t w) {
    if (mine()) nodes.push_back({n, dof, need, w});
  };
  const auto element = [&](Tag e, bool beam, std::size_t w) {
    if (mine()) elements.push_back({e, beam, w});
  };
  {
    const auto w = place("/mass");
    for (std::size_t i = 0; i < mb.mass.node.size(); ++i) node(mb.mass.node[i], mb.mass.dof[i], 0, w);
  }
  {
    const auto w = place("/constraints/sp/fix");
    for (std::size_t i = 0; i < mb.fix.node.size(); ++i) node(mb.fix.node[i], mb.fix.dof[i], 0, w);
  }
  {
    const auto w = place("/constraints/mp/equal_dof");
    for (std::size_t i = 0; i < mb.equal_dof.retained.size(); ++i) {
      node(mb.equal_dof.retained[i], mb.equal_dof.dof[i], 0, w);
      node(mb.equal_dof.constrained[i], mb.equal_dof.dof[i], 0, w);
    }
  }
  for (const auto& l : mb.rigid_links) {
    const auto w = place("/constraints/mp/rigid_link (" + l.type + " " + std::to_string(l.master) + " " + std::to_string(l.slave) + ")");
    node(l.master, 0, l.type == "beam" ? 6 : 3, w);
    node(l.slave, 0, l.type == "beam" ? 6 : 3, w);
  }
  for (const auto& d : mb.rigid_diaphragms) {
    const auto w = place("/constraints/mp/rigid_diaphragm (master " + std::to_string(d.master) + ")");
    node(d.master, 0, 6, w);
    for (const auto n : d.slaves) node(n, 0, 6, w);
  }
  {
    const auto w = place("/constraints/mp/embedded_node");
    for (const auto& en : mb.embedded_nodes) {
      node(en.node, 0, en.rot ? 6 : 3, w);
      if (en.host != -1) element(en.host, false, w);
      else
        for (const auto n : en.corners) node(n, 0, 3, w);
    }
  }
  for (const auto& pi : mb.pile_interfaces) {
    const auto w = place("/interfaces/piles/" + pi.name + "/bricks");
    for (const auto e : pi.bricks) element(e, false, w);
  }
  for (const auto& r : mb.rayleigh) {
    const auto wn = place("/damping/rayleigh/" + r.id + "/nodes"), we = place("/damping/rayleigh/" + r.id + "/elements");
    for (const auto n : r.nodes) node(n, 0, 0, wn);
    for (const auto e : r.elements) element(e, false, we);
  }
  for (const auto& u : mb.uniform) {
    const auto w = place("/damping/uniform/" + u.id + "/elements");
    for (const auto e : u.elements) element(e, false, w);
  }
  for (const auto& p : mb.plain_patterns) {
    const auto w = place("/patterns/" + std::to_string(p.tag) + "/node");
    for (std::size_t i = 0; i < p.node.size(); ++i) node(p.node[i], p.dof[i], 0, w);
    for (const auto& l : p.element_loads) {
      const auto wl = place("/patterns/" + std::to_string(p.tag) + "/element_loads/" + l.id + "/elements");
      for (const auto e : l.elements) element(e, true, wl);
    }
  }
  for (const auto& rec : mb.recorders) {
    const auto w = place("/recorders/" + rec.name);
    if (const auto* r = std::get_if<io::NodeRecorder>(&rec.data)) {
      for (const auto n : r->nodes)
        for (const auto d : r->dofs) node(n, d, 0, w);
    } else if (const auto* v = std::get_if<io::VtkhdfRecorder>(&rec.data)) {
      for (const auto e : v->elements) element(e, false, w);
      for (const auto n : v->nodes) node(n, 0, 0, w);  // stations (schema 1.18)
    }
  }
  for (const auto& [name, tags] : mb.regions) {
    const auto w = place("/regions/" + name + "/elements");
    for (const auto e : tags) element(e, false, w);
  }
  for (const auto& st : mb.process)
    if (const auto* a = std::get_if<io::ActivationStep>(&st.step)) {
      const auto w = place("/process/" + st.id + "/elements");
      for (const auto e : a->elements) element(e, false, w);
    }

  // The nodes.
  std::vector<Tag> tags;
  for (const auto& r : nodes) tags.push_back(r.node);
  unique_sorted(tags);
  std::unordered_map<Tag, NodeData> found;
  ask(tags, found);
  for (const auto& r : nodes) {
    const auto& where = wheres[r.where];
    const int ndf = found.at(r.node).ndf;
    if (ndf < 0) invalid(where + ": node " + std::to_string(r.node) + " does not exist");
    if (r.dof != 0 && (r.dof < 1 || r.dof > ndf))
      invalid(where + ": DOF " + std::to_string(r.dof) + " is out of range for node " + std::to_string(r.node) +
              " (ndf " + std::to_string(ndf) + ")");
    if (r.need == 6 ? ndf != 6 : ndf < r.need)
      invalid(where + ": node " + std::to_string(r.node) + " needs " + std::to_string(r.need) + " DOFs" +
              (r.need == 6 ? "" : " or more") + " (ndf " + std::to_string(ndf) + ")");
  }
  // A uniform excitation's DOF: at most the largest node DOF count of the model.
  for (const auto& pat : mb.patterns)
    if (pat.dof < 1 || pat.dof > max_ndf)
      invalid("/patterns/" + std::to_string(pat.tag) + ": dof " + std::to_string(pat.dof) + " is out of range (1 to " +
              std::to_string(max_ndf) + ")");

  // The elements. Beams (whole on every process) answer here; the others at their directory process.
  std::unordered_set<Tag> beams;
  for (std::size_t g = 0; g < mb.elements.size(); ++g)
    if (whole[g] && io::is_beam(mb.elements[g].type)) beams.insert(mb.elements[g].tags.begin(), mb.elements[g].tags.end());
  Rows q(static_cast<std::size_t>(P));
  std::vector<std::vector<const ElementRef*>> asked(static_cast<std::size_t>(P));
  for (const auto& r : elements) {
    if (beams.count(r.tag)) continue;
    const auto d = static_cast<std::size_t>(dir_of(r.tag, P));
    q[d].push_back(r.tag);
    asked[d].push_back(&r);
  }
  Rows got;
  comm.all_to_all(q, got);
  Rows answer(static_cast<std::size_t>(P));
  for (int r = 0; r < P; ++r)
    for (const auto t : got[static_cast<std::size_t>(r)]) answer[static_cast<std::size_t>(r)].push_back(element_directory.count(t) ? 1 : 0);
  Rows back;
  comm.all_to_all(answer, back);
  for (int r = 0; r < P; ++r)
    for (std::size_t t = 0; t < asked[static_cast<std::size_t>(r)].size(); ++t) {
      const auto& ref = *asked[static_cast<std::size_t>(r)][t];
      const auto& where = wheres[ref.where];
      if (!back[static_cast<std::size_t>(r)][t]) invalid(where + ": element " + std::to_string(ref.tag) + " does not exist");
      if (ref.beam)
        throw io::UnsupportedComponent("unsupported component: an element load on element " + std::to_string(ref.tag) +
                                       " (not a beam) in " + where +
                                       ". FemoraX supports dispBeamColumn and forceBeamColumn elements.");
    }
}

// Every process's list, one after the other in rank order, on every process.
std::vector<I64> share(const parallel::Comm& comm, const std::vector<I64>& mine) {
  const Rows send(static_cast<std::size_t>(comm.size()), mine);
  Rows got;
  comm.all_to_all(send, got);
  std::vector<I64> all;
  for (const auto& list : got) all.insert(all.end(), list.begin(), list.end());
  return all;
}

// Sets of nodes that stay together.
class NodeSets {
 public:
  void join(Tag a, Tag b) {
    const auto x = find(add(a)), y = find(add(b));
    if (x != y) parent_[std::max(x, y)] = std::min(x, y);
  }
  // Each set as [size, its nodes].
  std::vector<I64> lists() {
    std::map<std::size_t, std::vector<I64>> sets;
    for (std::size_t i = 0; i < node_.size(); ++i) sets[find(i)].push_back(node_[i]);
    std::vector<I64> out;
    for (const auto& [root, list] : sets) {
      out.push_back(static_cast<I64>(list.size()));
      out.insert(out.end(), list.begin(), list.end());
    }
    return out;
  }

 private:
  std::size_t add(Tag n) {
    const auto [it, fresh] = at_.emplace(n, node_.size());
    if (fresh) node_.push_back(n), parent_.push_back(it->second);
    return it->second;
  }
  std::size_t find(std::size_t x) {
    while (parent_[x] != x) x = parent_[x] = parent_[parent_[x]];
    return x;
  }
  std::unordered_map<Tag, std::size_t> at_;
  std::vector<Tag> node_;
  std::vector<std::size_t> parent_;
};

// The ties of the pile interfaces (compile/embedded_beam_interface.hpp), shared out over the processes: piles that have a node
// in common are tied by one process, from a small model of their beams and the bricks near them.
struct PileTies {
  std::vector<io::WeightedDof> rows;  // of the piles this process ties
  std::vector<EbipSetup> interfaces;  // the whole model's
};
PileTies tie_piles(const io::Model& mb, const std::vector<char>& whole, const std::unordered_map<Tag, NodeData>& known,
                   const parallel::Comm& comm) {
  PileTies out;
  if (mb.pile_interfaces.empty()) return out;
  const int P = comm.size(), R = comm.rank();
  const auto K = mb.pile_interfaces.size();
  std::unordered_map<Tag, std::pair<std::size_t, std::size_t>> beam_at;  // tag -> (group, row)
  for (std::size_t g = 0; g < mb.elements.size(); ++g)
    if (whole[g] && io::is_beam(mb.elements[g].type))
      for (std::size_t e = 0; e < mb.elements[g].size(); ++e) beam_at[mb.elements[g].tags[e]] = {g, e};
  // The interfaces' beams, the space each may have points in, and the piles that belong together.
  struct Beam {
    std::size_t interface, group, row;
    std::array<Tag, 2> node;
    double lo[3], hi[3];
  };
  std::vector<Beam> beams;
  std::vector<std::size_t> parent;
  const auto root = [&](std::size_t x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  };
  std::unordered_map<Tag, std::size_t> first_at;
  double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300}, longest = 0.0;
  for (std::size_t k = 0; k < K; ++k)
    for (const auto tag : mb.pile_interfaces[k].elements) {
      const auto [g, e] = beam_at.at(tag);
      const auto& eg = mb.elements[g];
      Beam b{k, g, e, {eg.connectivity[2 * e], eg.connectivity[2 * e + 1]}, {}, {}};
      const auto &xi = known.at(b.node[0]).x, &xj = known.at(b.node[1]).x;
      for (std::size_t d = 0; d < 3; ++d) {
        const double a = xi[d] + eg.beam.offset_i[d], c = xj[d] + eg.beam.offset_j[d], r = 1.001 * mb.pile_interfaces[k].radius;
        b.lo[d] = std::min(a, c) - r, b.hi[d] = std::max(a, c) + r;
        lo[d] = std::min(lo[d], b.lo[d]), hi[d] = std::max(hi[d], b.hi[d]);
        longest = std::max(longest, b.hi[d] - b.lo[d]);
      }
      const auto i = beams.size();
      beams.push_back(b);
      parent.push_back(i);
      for (const auto n : b.node) {
        const auto [it, fresh] = first_at.emplace(n, i);
        if (fresh) continue;
        const auto x = root(i), y = root(it->second);
        parent[std::max(x, y)] = std::min(x, y);
      }
    }
  std::vector<int> process(beams.size());
  {
    std::map<std::size_t, int> cluster;  // root -> its place
    for (std::size_t i = 0; i < beams.size(); ++i) process[i] = cluster.emplace(root(i), static_cast<int>(cluster.size())).first->second % P;
  }
  // The bricks near them, from the processes that read them: [tag, 8 nodes] and their coordinates.
  std::vector<std::unordered_map<Tag, std::size_t>> listed(K);  // the interfaces' own bricks and their places
  std::vector<std::vector<double>> listed_brick(K);
  for (std::size_t k = 0; k < K; ++k) {
    const auto& list = mb.pile_interfaces[k].bricks;
    for (std::size_t i = 0; i < list.size(); ++i) listed[k].emplace(list[i], i);
    listed_brick[k].assign(list.size(), 0.0);
  }
  Rows brick_rows(static_cast<std::size_t>(P));
  DRows brick_x(static_cast<std::size_t>(P));
  {
    const double cell = std::max(longest, 1e-300);
    using Cell = std::array<I64, 3>;
    const auto cell_of = [&](const double* x) {
      Cell c;
      for (std::size_t d = 0; d < 3; ++d) c[d] = static_cast<I64>(std::floor((x[d] - lo[d]) / cell));
      return c;
    };
    std::map<Cell, std::vector<std::size_t>> bins;  // the beams, each in every cell it reaches
    const auto each_cell = [&](const Cell& a, const Cell& b, const auto& f) {
      for (I64 i = a[0]; i <= b[0]; ++i)
        for (I64 j = a[1]; j <= b[1]; ++j)
          for (I64 k = a[2]; k <= b[2]; ++k) f(Cell{i, j, k});
    };
    for (std::size_t i = 0; i < beams.size(); ++i) each_cell(cell_of(beams[i].lo), cell_of(beams[i].hi), [&](const Cell& c) { bins[c].push_back(i); });
    for (std::size_t g = 0; g < mb.elements.size(); ++g) {
      const auto& eg = mb.elements[g];
      if (whole[g] || !io::is_brick(eg.type)) continue;
      for (std::size_t e = 0; e < eg.size(); ++e) {
        const Tag tag = eg.tags[e];
        for (std::size_t k = 0; k < K; ++k)
          if (const auto it = listed[k].find(tag); it != listed[k].end()) listed_brick[k][it->second] = 1.0;
        double bl[3] = {1e300, 1e300, 1e300}, bh[3] = {-1e300, -1e300, -1e300};
        for (std::size_t a = 0; a < 8; ++a) {
          const auto& x = known.at(eg.connectivity[8 * e + a]).x;
          for (std::size_t d = 0; d < 3; ++d) bl[d] = std::min(bl[d], x[d]), bh[d] = std::max(bh[d], x[d]);
        }
        bool near = true;
        for (std::size_t d = 0; d < 3; ++d) {
          near = near && bl[d] <= hi[d] && bh[d] >= lo[d];
          bl[d] = std::max(bl[d], lo[d]), bh[d] = std::min(bh[d], hi[d]);
        }
        if (!near) continue;
        std::set<int> to;
        each_cell(cell_of(bl), cell_of(bh), [&](const Cell& c) {
          const auto it = bins.find(c);
          if (it == bins.end()) return;
          for (const auto i : it->second) {
            const auto& b = beams[i];
            bool meets = !to.count(process[i]) && (listed[b.interface].empty() || listed[b.interface].count(tag));
            for (std::size_t d = 0; d < 3; ++d) meets = meets && bl[d] <= b.hi[d] && bh[d] >= b.lo[d];
            if (meets) to.insert(process[i]);
          }
        });
        for (const auto r : to) {
          auto& row = brick_rows[static_cast<std::size_t>(r)];
          row.push_back(tag);
          for (std::size_t a = 0; a < 8; ++a) {
            const auto n = eg.connectivity[8 * e + a];
            row.push_back(n);
            const auto& x = known.at(n).x;
            brick_x[static_cast<std::size_t>(r)].insert(brick_x[static_cast<std::size_t>(r)].end(), {x[0], x[1], x[2]});
          }
        }
      }
    }
  }
  for (std::size_t k = 0; k < K; ++k) {
    if (listed_brick[k].empty()) continue;
    comm.sum(listed_brick[k]);
    for (std::size_t i = 0; i < listed_brick[k].size(); ++i)
      if (listed_brick[k][i] == 0.0)
        invalid("/interfaces/piles/" + mb.pile_interfaces[k].name + "/bricks: element " + std::to_string(mb.pile_interfaces[k].bricks[i]) +
                " is not a stdBrick or SSPbrick element");
  }
  Rows got;
  DRows got_x;
  comm.all_to_all(brick_rows, got);
  comm.all_to_all(brick_x, got_x);
  // This process's piles as a model of their own.
  io::Model small;
  std::unordered_set<Tag> here;
  const auto add_node = [&](Tag n, int ndf, const double* x) {
    if (!here.insert(n).second) return;
    small.nodes.tags.push_back(n);
    small.nodes.ndf.push_back(ndf);
    small.nodes.coords.insert(small.nodes.coords.end(), x, x + 3);
  };
  std::unordered_set<Tag> pile_nodes, bricks_here;
  std::vector<std::vector<Tag>> elements_of(K);
  {
    std::map<std::size_t, io::ElementGroup> groups;
    std::unordered_set<Tag> added;
    for (std::size_t i = 0; i < beams.size(); ++i) {
      if (process[i] != R) continue;
      const auto& b = beams[i];
      const auto& src = mb.elements[b.group];
      auto& eg = groups[b.group];
      if (eg.tags.empty()) eg.id = src.id, eg.type = src.type, eg.material = src.material, eg.beam = src.beam;
      elements_of[b.interface].push_back(src.tags[b.row]);
      if (added.insert(src.tags[b.row]).second) {
        eg.tags.push_back(src.tags[b.row]);
        eg.connectivity.insert(eg.connectivity.end(), b.node.begin(), b.node.end());
      }
      for (const auto n : b.node) add_node(n, known.at(n).ndf, known.at(n).x), pile_nodes.insert(n);
    }
    for (auto& [g, eg] : groups) small.elements.push_back(std::move(eg));
    io::ElementGroup soil;
    soil.id = "soil", soil.type = io::ElementType::StdBrick;
    for (int r = 0; r < P; ++r) {
      const auto& rows = got[static_cast<std::size_t>(r)];
      const auto& x = got_x[static_cast<std::size_t>(r)];
      for (std::size_t t = 0; 9 * t < rows.size(); ++t) {
        soil.tags.push_back(rows[9 * t]);
        bricks_here.insert(rows[9 * t]);
        for (std::size_t a = 0; a < 8; ++a) {
          soil.connectivity.push_back(rows[9 * t + 1 + a]);
          add_node(rows[9 * t + 1 + a], 3, &x[24 * t + 3 * a]);
        }
      }
    }
    small.elements.push_back(std::move(soil));
  }
  for (std::size_t k = 0; k < K; ++k) {
    io::PileInterface pi = mb.pile_interfaces[k];
    pi.elements = elements_of[k];
    if (!pi.bricks.empty()) {
      std::erase_if(pi.bricks, [&](Tag b) { return !bricks_here.count(b); });
      if (pi.bricks.empty() && !pi.elements.empty())
        throw io::UnsupportedComponent("unsupported component: pile interface " + pi.name + ": the pile of element " +
                                       std::to_string(pi.elements.front()) + " has no point in a brick");
    }
    small.pile_interfaces.push_back(std::move(pi));
  }
  // The constraints of the piles' own nodes, which keep them.
  const auto pile_node = [&](Tag n) { return pile_nodes.count(n) > 0; };
  for (std::size_t r = 0; r < mb.fix.node.size(); ++r)
    if (pile_node(mb.fix.node[r])) small.fix.node.push_back(mb.fix.node[r]), small.fix.dof.push_back(mb.fix.dof[r]);
  for (std::size_t r = 0; r < mb.equal_dof.retained.size(); ++r)
    if (pile_node(mb.equal_dof.retained[r]) || pile_node(mb.equal_dof.constrained[r])) {
      small.equal_dof.retained.push_back(mb.equal_dof.retained[r]);
      small.equal_dof.constrained.push_back(mb.equal_dof.constrained[r]);
      small.equal_dof.dof.push_back(mb.equal_dof.dof[r]);
    }
  for (const auto& en : mb.embedded_nodes)
    if (pile_node(en.node)) small.embedded_nodes.push_back(en);
  for (const auto& l : mb.rigid_links)
    if (pile_node(l.slave)) small.rigid_links.push_back(l);
  for (auto d : mb.rigid_diaphragms) {
    std::erase_if(d.slaves, [&](Tag n) { return !pile_node(n); });
    if (!d.slaves.empty()) small.rigid_diaphragms.push_back(std::move(d));
  }
  out.interfaces = tie_embedded_beam_interfaces(small);
  out.rows = std::move(small.weighted_dofs);
  // Each interface's numbers over every process.
  std::vector<double> sums, most;
  for (const auto& f : out.interfaces) {
    for (const int x : {f.piles, f.points, f.beam_nodes, f.solid_nodes, f.searches_not_converged, f.fixed_dofs, f.tied_dofs}) sums.push_back(x);
    for (const double x : {f.condition, f.widest, static_cast<double>(f.most_nodes), f.massless ? 1.0 : 0.0}) most.push_back(x);
  }
  comm.sum(sums);
  comm.max(most);
  for (std::size_t k = 0; k < K; ++k) {
    auto& f = out.interfaces[k];
    const double *s = &sums[7 * k], *m = &most[4 * k];
    f.piles = static_cast<int>(s[0]), f.points = static_cast<int>(s[1]), f.beam_nodes = static_cast<int>(s[2]);
    f.solid_nodes = static_cast<int>(s[3]), f.searches_not_converged = static_cast<int>(s[4]);
    f.fixed_dofs = static_cast<int>(s[5]), f.tied_dofs = static_cast<int>(s[6]);
    f.condition = m[0], f.widest = m[1], f.most_nodes = static_cast<int>(m[2]), f.massless = m[3] > 0.0;
    add_warnings(f);
  }
  return out;
}

}  // namespace

DistributedPiece distributed_setup(const std::string& path, const parallel::Comm& comm, Renumbering renumbering, bool gpu) {
  const int P = comm.size(), R = comm.rank();
  io::ModelBlock block = io::read_model_block(path, R, P);
  io::Model& mb = block.model;
  const int ndm = mb.ndm;
  const std::size_t G = mb.elements.size();
  // Members (beams, trusses, cables, links) and contacts are read whole by every process, the other groups in blocks.
  std::vector<char> whole(G);
  for (std::size_t g = 0; g < G; ++g) whole[g] = io::is_member(mb.elements[g].type) || io::is_contact(mb.elements[g].type) ? 1 : 0;
  // Element model indices: the groups' offsets in the file.
  std::vector<I64> group_offset(G + 1, 0);
  for (std::size_t g = 0; g < G; ++g) group_offset[g + 1] = group_offset[g] + block.elements[g];

  // 1. The node directory.
  std::unordered_map<Tag, NodeData> directory;
  {
    Rows si(static_cast<std::size_t>(P));
    DRows sd(static_cast<std::size_t>(P));
    for (std::size_t i = 0; i < mb.nodes.size(); ++i) {
      const auto tag = mb.nodes.tags[i];
      auto& r = si[static_cast<std::size_t>(dir_of(tag, P))];
      r.insert(r.end(), {tag, block.node_begin + static_cast<I64>(i), mb.nodes.ndf[i]});
      auto& d = sd[static_cast<std::size_t>(dir_of(tag, P))];
      for (int k = 0; k < 3; ++k) d.push_back(k < ndm ? mb.nodes.coords[i * static_cast<std::size_t>(ndm) + static_cast<std::size_t>(k)] : 0.0);
    }
    Rows ri;
    DRows rd;
    comm.all_to_all(si, ri);
    comm.all_to_all(sd, rd);
    for (int r = 0; r < P; ++r) {
      const auto& a = ri[static_cast<std::size_t>(r)];
      const auto& d = rd[static_cast<std::size_t>(r)];
      for (std::size_t t = 0; 3 * t < a.size(); ++t) {
        NodeData n;
        n.row = a[3 * t + 1];
        n.ndf = static_cast<std::int32_t>(a[3 * t + 2]);
        for (int k = 0; k < 3; ++k) n.x[k] = d[3 * t + static_cast<std::size_t>(k)];
        if (!directory.emplace(a[3 * t], n).second)
          invalid("/nodes/tags: node " + std::to_string(a[3 * t]) + " appears more than once");
      }
    }
    mb.nodes = io::Nodes{};  // the block's rows now live in the directory
  }
  // Asks the directory for nodes (unique tags); missing nodes have ndf -1.
  const auto ask = [&](const std::vector<Tag>& tags, std::unordered_map<Tag, NodeData>& out) {
    Rows q(static_cast<std::size_t>(P));
    for (const auto t : tags) q[static_cast<std::size_t>(dir_of(t, P))].push_back(t);
    Rows got;
    comm.all_to_all(q, got);
    Rows ai(static_cast<std::size_t>(P));
    DRows ad(static_cast<std::size_t>(P));
    for (int r = 0; r < P; ++r)
      for (const auto t : got[static_cast<std::size_t>(r)]) {
        const auto it = directory.find(t);
        const NodeData n = it == directory.end() ? NodeData{} : it->second;
        ai[static_cast<std::size_t>(r)].insert(ai[static_cast<std::size_t>(r)].end(), {n.row, n.ndf});
        ad[static_cast<std::size_t>(r)].insert(ad[static_cast<std::size_t>(r)].end(), {n.x[0], n.x[1], n.x[2]});
      }
    Rows bi;
    DRows bd;
    comm.all_to_all(ai, bi);
    comm.all_to_all(ad, bd);
    for (int r = 0; r < P; ++r) {
      const auto& qs = q[static_cast<std::size_t>(r)];
      for (std::size_t t = 0; t < qs.size(); ++t) {
        NodeData n;
        n.row = bi[static_cast<std::size_t>(r)][2 * t];
        n.ndf = static_cast<std::int32_t>(bi[static_cast<std::size_t>(r)][2 * t + 1]);
        for (int k = 0; k < 3; ++k) n.x[k] = bd[static_cast<std::size_t>(r)][3 * t + static_cast<std::size_t>(k)];
        out[qs[t]] = n;
      }
    }
  };

  // 2. Element tags unique (the element directory: each tag at its directory process); the elements' nodes, their
  // DOFs and centroids.
  std::unordered_set<I64> element_directory;
  {
    Rows q(static_cast<std::size_t>(P));
    for (std::size_t g = 0; g < G; ++g)
      if (!whole[g] || R == 0)
        for (const auto t : mb.elements[g].tags) q[static_cast<std::size_t>(dir_of(t, P))].push_back(t);
    Rows got;
    comm.all_to_all(q, got);
    for (const auto& list : got)
      for (const auto t : list)
        if (!element_directory.insert(t).second) invalid("/elements: element " + std::to_string(t) + " appears more than once");
  }
  {
    double most = 0.0;
    for (const auto& [tag, n] : directory) most = std::max(most, static_cast<double>(n.ndf));
    check_references(mb, comm, ask, element_directory, whole, static_cast<int>(comm.max(most)));
  }
  std::unordered_set<I64>().swap(element_directory);
  std::unordered_map<Tag, NodeData> known;
  {
    std::vector<Tag> need;
    for (const auto& g : mb.elements) need.insert(need.end(), g.connectivity.begin(), g.connectivity.end());
    unique_sorted(need);
    ask(need, known);
  }
  for (std::size_t g = 0; g < G; ++g) {
    auto& eg = mb.elements[g];
    const int nn = io::node_count(eg);
    if (eg.type == io::ElementType::TrussSection && !eg.connectivity.empty())
      eg.truss.node_ndf = known.at(eg.connectivity[0]).ndf;
    if (eg.type == io::ElementType::Cable && !eg.connectivity.empty()) eg.cable.node_ndf = known.at(eg.connectivity[0]).ndf;
    if (eg.type == io::ElementType::Link && !eg.connectivity.empty()) eg.link.node_ndf = known.at(eg.connectivity[0]).ndf;
    const int need_ndf = eg.type == io::ElementType::TrussSection ? eg.truss.node_ndf
                         : eg.type == io::ElementType::Cable     ? eg.cable.node_ndf
                         : eg.type == io::ElementType::Link      ? eg.link.node_ndf
                         : io::uses_section(eg.type)             ? 6
                         : eg.type == io::ElementType::PML       ? 9
                                                                 : 3;
    const bool or_more = io::is_contact(eg.type);
    for (std::size_t e = 0; e < eg.size(); ++e)
      for (int a = 0; a < nn; ++a) {
        const auto n = eg.connectivity[e * static_cast<std::size_t>(nn) + static_cast<std::size_t>(a)];
        const int ndf = known.at(n).ndf;
        const std::string where = "/elements/" + eg.id + "/connectivity (element " + std::to_string(eg.tags[e]) + ")";
        if (ndf < 0) invalid(where + ": node " + std::to_string(n) + " does not exist");
        if (or_more ? ndf < need_ndf : ndf != need_ndf)
          invalid(where + ": node " + std::to_string(n) + " has ndf " + std::to_string(ndf) + ", the element needs " +
                  std::to_string(need_ndf) + (or_more ? " or more" : ""));
      }
  }
  const auto centroid = [&](const io::ElementGroup& eg, std::size_t e, double c[3]) {
    const int nn = io::node_count(eg);
    c[0] = c[1] = c[2] = 0.0;
    for (int a = 0; a < nn; ++a) {
      const auto& n = known.at(eg.connectivity[e * static_cast<std::size_t>(nn) + static_cast<std::size_t>(a)]);
      for (int k = 0; k < 3; ++k) c[k] += n.x[k];
    }
    for (int k = 0; k < 3; ++k) c[k] /= nn;
  };

  // 3. Units. A solid element is a unit of its own, unless it touches a node whose elements stay in one piece. Those nodes and
  // the elements read whole make up the structures, worked out alike on every process: a union-find over the elements read
  // whole and then the kept nodes.
  std::vector<std::pair<std::size_t, std::size_t>> mem;  // (group, row)
  std::unordered_map<Tag, std::vector<std::size_t>> at_node;
  for (std::size_t g = 0; g < G; ++g)
    if (whole[g])
      for (std::size_t e = 0; e < mb.elements[g].size(); ++e) {
        const int nn = io::node_count(mb.elements[g]);
        for (int a = 0; a < nn; ++a)
          at_node[mb.elements[g].connectivity[e * static_cast<std::size_t>(nn) + static_cast<std::size_t>(a)]].push_back(mem.size());
        mem.emplace_back(g, e);
      }
  std::vector<std::size_t> parent(mem.size());
  std::iota(parent.begin(), parent.end(), 0);
  std::function<std::size_t(std::size_t)> find = [&](std::size_t x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  };
  const auto join = [&](std::size_t a, std::size_t b) {
    a = find(a), b = find(b);
    if (a != b) parent[std::max(a, b)] = std::min(a, b);
  };
  // Members that share a node.
  for (const auto& [n, list] : at_node) {
    std::size_t first = mem.size();
    for (const auto m : list) {
      if (!io::is_member(mb.elements[mem[m].first].type)) continue;
      if (first == mem.size()) first = m;
      else join(first, m);
    }
  }
  // The nodes an embedded node follows: its host's eight, or its four corners.
  std::vector<std::array<Tag, 8>> follows(mb.embedded_nodes.size());
  const auto num_follows = [&](std::size_t i) { return mb.embedded_nodes[i].host == -1 ? 4 : 8; };
  if (!mb.embedded_nodes.empty()) {
    std::unordered_multimap<Tag, std::size_t> hosted;
    for (std::size_t i = 0; i < mb.embedded_nodes.size(); ++i) {
      const auto& en = mb.embedded_nodes[i];
      follows[i].fill(0);
      if (en.host == -1) std::copy(en.corners.begin(), en.corners.end(), follows[i].begin());
      else hosted.emplace(en.host, i);
    }
    std::vector<I64> found;
    for (std::size_t g = 0; g < G; ++g) {
      const auto& eg = mb.elements[g];
      if (whole[g] || !io::is_brick(eg.type)) continue;
      for (std::size_t e = 0; e < eg.size(); ++e)
        for (auto [it, end] = hosted.equal_range(eg.tags[e]); it != end; ++it) {
          found.push_back(static_cast<I64>(it->second));
          found.insert(found.end(), eg.connectivity.begin() + static_cast<std::ptrdiff_t>(8 * e),
                       eg.connectivity.begin() + static_cast<std::ptrdiff_t>(8 * e + 8));
        }
    }
    found = share(comm, found);
    for (std::size_t t = 0; t < found.size(); t += 9)
      for (std::size_t a = 0; a < 8; ++a) follows[static_cast<std::size_t>(found[t])][a] = found[t + 1 + a];
    for (std::size_t i = 0; i < follows.size(); ++i)
      if (follows[i][0] == 0)
        throw io::UnsupportedComponent("unsupported component: embedded node " + std::to_string(mb.embedded_nodes[i].node) + " in element " +
                                       std::to_string(mb.embedded_nodes[i].host) +
                                       ": the host must be an 8-node brick (stdBrick, SSPbrick) so far");
  }
  // The kept nodes: those of exact constraint rows (rigid links, diaphragms, the piles' ties) and of contacts, the nodes tied to
  // one of them by equalDOF, the hosts of an embedded node among them; and then the embedded nodes that follow one of them.
  PileTies piles = tie_piles(mb, whole, known, comm);
  std::unordered_map<Tag, std::size_t> kept;
  std::vector<Tag> kept_node;  // [parent.size() - mem.size()]
  const auto keep = [&](Tag n) {
    const auto [it, fresh] = kept.emplace(n, parent.size());
    if (fresh) {
      parent.push_back(it->second);
      kept_node.push_back(n);
      if (const auto els = at_node.find(n); els != at_node.end())
        for (const auto m : els->second) join(m, it->second);
    }
    return it->second;
  };
  for (const auto& l : mb.rigid_links) join(keep(l.slave), keep(l.master));
  for (const auto& d : mb.rigid_diaphragms)
    for (const auto s : d.slaves) join(keep(s), keep(d.master));
  if (!mb.pile_interfaces.empty()) {
    NodeSets sets;
    for (const auto& w : piles.rows)
      for (const auto& term : w.terms) sets.join(w.node, term.node);
    for (const auto& w : piles.rows) sets.join(w.node, w.node);
    const auto all = share(comm, sets.lists());
    for (std::size_t s = 0; s < all.size(); s += 1 + static_cast<std::size_t>(all[s]))
      for (std::size_t i = 1; i <= static_cast<std::size_t>(all[s]); ++i) join(keep(all[s + 1]), keep(all[s + i]));
  }
  for (std::size_t m = 0; m < mem.size(); ++m) {
    const auto& eg = mb.elements[mem[m].first];
    if (!io::is_contact(eg.type)) continue;
    const auto nn = static_cast<std::size_t>(io::node_count(eg));
    for (std::size_t a = 0; a < nn; ++a) join(m, keep(eg.connectivity[mem[m].second * nn + a]));
  }
  if (!kept_node.empty()) {
    std::unordered_multimap<Tag, Tag> tied;
    for (std::size_t r = 0; r < mb.equal_dof.retained.size(); ++r) {
      tied.emplace(mb.equal_dof.retained[r], mb.equal_dof.constrained[r]);
      tied.emplace(mb.equal_dof.constrained[r], mb.equal_dof.retained[r]);
    }
    std::unordered_multimap<Tag, std::size_t> embedded_at, followed_by;  // a node -> the embedded nodes that it is, that follow it
    for (std::size_t i = 0; i < follows.size(); ++i) {
      embedded_at.emplace(mb.embedded_nodes[i].node, i);
      for (int a = 0; a < num_follows(i); ++a) followed_by.emplace(follows[i][static_cast<std::size_t>(a)], i);
    }
    // In the order of the list, and each node's in the order of the tags, so that every process numbers the nodes alike.
    std::vector<Tag> next;
    const auto keep_next = [&](Tag n) {
      unique_sorted(next);
      for (const auto x : next) join(keep(n), keep(x));
      next.clear();
    };
    for (std::size_t at = 0; at < kept_node.size(); ++at) {
      const Tag n = kept_node[at];
      for (auto [it, end] = tied.equal_range(n); it != end; ++it) next.push_back(it->second);
      for (auto [it, end] = embedded_at.equal_range(n); it != end; ++it)
        next.insert(next.end(), follows[it->second].begin(), follows[it->second].begin() + num_follows(it->second));
      keep_next(n);
    }
    for (std::size_t at = 0; at < kept_node.size(); ++at) {
      const Tag n = kept_node[at];
      for (auto [it, end] = followed_by.equal_range(n); it != end; ++it) next.push_back(mb.embedded_nodes[it->second].node);
      keep_next(n);
    }
  }
  // This process's solid elements at kept nodes; the sets they connect, agreed on by all.
  constexpr std::size_t kFree = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> solid_group, solid_row, solid_vertex;
  for (std::size_t g = 0; g < G; ++g)
    if (!whole[g])
      for (std::size_t e = 0; e < mb.elements[g].size(); ++e) solid_group.push_back(g), solid_row.push_back(e);
  solid_vertex.assign(solid_group.size(), kFree);
  if (!kept.empty()) {
    std::vector<I64> pairs;
    for (std::size_t i = 0; i < solid_group.size(); ++i) {
      const auto& eg = mb.elements[solid_group[i]];
      const auto nn = static_cast<std::size_t>(io::node_count(eg));
      for (std::size_t a = 0; a < nn; ++a) {
        const auto it = kept.find(eg.connectivity[solid_row[i] * nn + a]);
        if (it == kept.end()) continue;
        if (solid_vertex[i] == kFree) solid_vertex[i] = it->second;
        if (find(solid_vertex[i]) == find(it->second)) continue;
        pairs.push_back(static_cast<I64>(solid_vertex[i])), pairs.push_back(static_cast<I64>(it->second));
        join(solid_vertex[i], it->second);
      }
    }
    pairs = share(comm, pairs);
    for (std::size_t t = 0; t + 1 < pairs.size(); t += 2) join(static_cast<std::size_t>(pairs[t]), static_cast<std::size_t>(pairs[t + 1]));
  }
  // The structures: their weights, their elements' centroids weighted by cost, their lowest element.
  std::vector<std::size_t> unit_of_vertex(parent.size());
  std::size_t U = 0;
  {
    std::unordered_map<std::size_t, std::size_t> unit_of_root;
    for (std::size_t v = 0; v < parent.size(); ++v) unit_of_vertex[v] = unit_of_root.emplace(find(v), unit_of_root.size()).first->second;
    U = unit_of_root.size();
  }
  constexpr double kNoElement = 1e300;
  std::vector<double> sums(4 * U, 0.0), lowest(U, kNoElement);
  const auto add_to_unit = [&](std::size_t u, std::size_t g, std::size_t e, I64 id) {
    double c[3];
    centroid(mb.elements[g], e, c);
    const double w = element_cost(mb, mb.elements[g], gpu);
    for (std::size_t k = 0; k < 3; ++k) sums[4 * u + k] += w * c[k];
    sums[4 * u + 3] += w;
    lowest[u] = std::min(lowest[u], static_cast<double>(id));
  };
  std::vector<Item> items;  // the free solid elements, then on the first process the structures
  std::vector<std::size_t> item_of(solid_group.size(), kFree);
  for (std::size_t i = 0; i < solid_group.size(); ++i) {
    const std::size_t g = solid_group[i], e = solid_row[i];
    const I64 id = group_offset[g] + block.element_begin[g] + static_cast<I64>(e);
    if (solid_vertex[i] != kFree) {
      add_to_unit(unit_of_vertex[solid_vertex[i]], g, e, id);
      continue;
    }
    double c[3];
    centroid(mb.elements[g], e, c);
    Item it;
    for (int k = 0; k < 3; ++k) it.k[k] = ord(c[k]);
    it.id = id;
    it.w = element_cost(mb, mb.elements[g], gpu);
    item_of[i] = items.size();
    items.push_back(it);
  }
  if (R == 0)  // every process has these
    for (std::size_t m = 0; m < mem.size(); ++m) add_to_unit(unit_of_vertex[m], mem[m].first, mem[m].second, group_offset[mem[m].first] + static_cast<I64>(mem[m].second));
  comm.sum(sums);
  comm.min(lowest);
  const std::size_t free_solids = items.size();
  std::size_t structures = 0;  // those with an element; the others (nodes tied to nothing but each other) go to piece 0
  std::vector<std::size_t> item_unit;
  for (std::size_t u = 0; u < U; ++u) {
    if (lowest[u] == kNoElement) continue;
    ++structures;
    if (R != 0) continue;  // the structures take part in the cut's sums once
    const double w = sums[4 * u + 3] > 0.0 ? sums[4 * u + 3] : 1.0;
    Item it;
    for (std::size_t k = 0; k < 3; ++k) it.k[k] = ord(sums[4 * u + k] / w);
    it.id = static_cast<I64>(lowest[u]);
    it.w = sums[4 * u + 3];
    items.push_back(it);
    item_unit.push_back(u);
  }

  // 4. The cut.
  bisect(items, P, comm);
  std::vector<std::int32_t> unit_piece(U, 0);
  {
    std::vector<double> up(U, 0.0);
    for (std::size_t s = 0; s < item_unit.size(); ++s) up[item_unit[s]] = items[free_solids + s].part;
    comm.sum(up);
    for (std::size_t u = 0; u < U; ++u) unit_piece[u] = static_cast<std::int32_t>(up[u]);
  }

  // 5. The solid elements move to their pieces: [group, model index, tag, connectivity ...].
  DistributedPiece out;
  io::Model& pm = out.model;
  std::vector<std::vector<std::pair<I64, std::size_t>>> mine(G);  // per group: (model index, position in its rows)
  std::vector<std::vector<Tag>> rows_tag(G), rows_conn(G);
  {
    Rows send(static_cast<std::size_t>(P));
    for (std::size_t i = 0; i < solid_group.size(); ++i) {
      const std::size_t g = solid_group[i], e = solid_row[i];
      const auto& eg = mb.elements[g];
      const int nn = io::node_count(eg);
      const auto piece = item_of[i] != kFree ? items[item_of[i]].part : unit_piece[unit_of_vertex[solid_vertex[i]]];
      auto& r = send[static_cast<std::size_t>(piece)];
      r.insert(r.end(), {static_cast<I64>(g), group_offset[g] + block.element_begin[g] + static_cast<I64>(e), eg.tags[e]});
      for (int a = 0; a < nn; ++a) r.push_back(eg.connectivity[e * static_cast<std::size_t>(nn) + static_cast<std::size_t>(a)]);
    }
    for (std::size_t g = 0; g < G; ++g)
      if (!whole[g]) {
        std::vector<Tag>().swap(mb.elements[g].tags);
        std::vector<Tag>().swap(mb.elements[g].connectivity);
      }
    Rows got;
    comm.all_to_all(send, got);
    for (const auto& list : got)
      for (std::size_t t = 0; t < list.size();) {
        const auto g = static_cast<std::size_t>(list[t]);
        const int nn = io::node_count(mb.elements[g]);
        mine[g].emplace_back(list[t + 1], rows_tag[g].size());
        rows_tag[g].push_back(list[t + 2]);
        for (int a = 0; a < nn; ++a) rows_conn[g].push_back(list[t + 3 + static_cast<std::size_t>(a)]);
        t += 3 + static_cast<std::size_t>(nn);
      }
  }
  // The piece's element groups, each in model order; members of the piece's structures.
  double my_weight = 0.0;
  std::int64_t my_elements = 0;
  std::size_t mem_at = 0;
  for (std::size_t g = 0; g < G; ++g) {
    io::ElementGroup eg = mb.elements[g];
    eg.tags.clear(), eg.connectivity.clear();
    const int nn = io::node_count(eg);
    if (whole[g]) {
      const auto& src = mb.elements[g];
      const bool own_tension = src.cable.tension.size() > 1;  // one value per cable, not one for the group
      if (own_tension) eg.cable.tension.clear();
      eg.contact.orient_of.clear(), eg.contact.gaps.clear();
      for (; mem_at < mem.size() && mem[mem_at].first == g; ++mem_at) {  // mem is in the groups' order
        if (unit_piece[unit_of_vertex[mem_at]] != R) continue;
        const std::size_t e = mem[mem_at].second;
        eg.tags.push_back(src.tags[e]);
        if (own_tension) eg.cable.tension.push_back(src.cable.tension[e]);
        if (!src.contact.orient_of.empty()) eg.contact.orient_of.push_back(src.contact.orient_of[e]);
        if (!src.contact.gaps.empty()) eg.contact.gaps.push_back(src.contact.gaps[e]);
        eg.connectivity.insert(eg.connectivity.end(), src.connectivity.begin() + static_cast<std::ptrdiff_t>(e * static_cast<std::size_t>(nn)),
                               src.connectivity.begin() + static_cast<std::ptrdiff_t>((e + 1) * static_cast<std::size_t>(nn)));
      }
    } else {
      auto& list = mine[g];
      std::sort(list.begin(), list.end());
      for (const auto& [gid, at] : list) {
        eg.tags.push_back(rows_tag[g][at]);
        eg.connectivity.insert(eg.connectivity.end(), rows_conn[g].begin() + static_cast<std::ptrdiff_t>(at * static_cast<std::size_t>(nn)),
                               rows_conn[g].begin() + static_cast<std::ptrdiff_t>((at + 1) * static_cast<std::size_t>(nn)));
      }
      std::vector<Tag>().swap(rows_tag[g]);
      std::vector<Tag>().swap(rows_conn[g]);
    }
    if (eg.tags.empty()) continue;
    my_weight += element_cost(mb, eg, gpu) * static_cast<double>(eg.size());
    my_elements += static_cast<std::int64_t>(eg.size());
    pm.elements.push_back(std::move(eg));
  }

  // 6. The piece's nodes: its elements', its structures', the nodes these follow (equalDOF's retained nodes and the hosts of
  // embedded nodes, the whole chain); and on piece 0 every node no element uses.
  // A fix on a tied node fixes its whole group; the numbering refuses a fix whose retained DOF is free (OpenSees loses
  // it), so in an accepted model the chain's root is fixed too, and every piece holding a member holds the root's fix.
  std::unordered_set<Tag> node_set;
  for (const auto& eg : pm.elements) node_set.insert(eg.connectivity.begin(), eg.connectivity.end());
  for (std::size_t i = 0; i < kept_node.size(); ++i)
    if (unit_piece[unit_of_vertex[mem.size() + i]] == R) node_set.insert(kept_node[i]);
  // Constrained node -> its retained nodes (a node may be tied to different nodes in different DOFs).
  std::unordered_map<Tag, std::vector<Tag>> retained_of;
  for (std::size_t r = 0; r < mb.equal_dof.retained.size(); ++r)
    retained_of[mb.equal_dof.constrained[r]].push_back(mb.equal_dof.retained[r]);
  for (std::size_t i = 0; i < follows.size(); ++i) {
    auto& list = retained_of[mb.embedded_nodes[i].node];
    list.insert(list.end(), follows[i].begin(), follows[i].begin() + num_follows(i));
  }
  // Adds every node the given nodes are tied to, through whole chains; returns the nodes added.
  const auto add_chains = [&](std::vector<Tag> stack) {
    std::vector<Tag> added;
    while (!stack.empty()) {
      const auto n = stack.back();
      stack.pop_back();
      const auto it = retained_of.find(n);
      if (it == retained_of.end()) continue;
      for (const auto t : it->second)
        if (node_set.insert(t).second) stack.push_back(t), added.push_back(t);
    }
    return added;
  };
  add_chains(std::vector<Tag>(node_set.begin(), node_set.end()));
  std::vector<Tag> node_list(node_set.begin(), node_set.end());
  unique_sorted(node_list);
  std::unordered_map<Tag, NodeData> nodes_here;
  std::vector<std::int64_t> border(static_cast<std::size_t>(P), 0);
  {
    // Each node's holders at its directory process: the nodes no one holds go to piece 0; a node held by several
    // pieces is a border node of each.
    Rows q(static_cast<std::size_t>(P));
    for (const auto t : node_list) q[static_cast<std::size_t>(dir_of(t, P))].push_back(t);
    Rows got;
    comm.all_to_all(q, got);
    std::unordered_map<Tag, std::int32_t> holders;
    for (int r = 0; r < P; ++r)
      for (const auto t : got[static_cast<std::size_t>(r)]) {
        const auto [it, fresh] = holders.emplace(t, 1);
        if (!fresh) ++it->second;
      }
    std::vector<double> b(static_cast<std::size_t>(P), 0.0);
    for (int r = 0; r < P; ++r)
      for (const auto t : got[static_cast<std::size_t>(r)])
        if (holders.at(t) > 1) b[static_cast<std::size_t>(r)] += 1.0;
    comm.sum(b);
    for (int r = 0; r < P; ++r) border[static_cast<std::size_t>(r)] = static_cast<std::int64_t>(b[static_cast<std::size_t>(r)]);
    Rows extra(static_cast<std::size_t>(P));
    for (const auto& [tag, n] : directory)
      if (!holders.count(tag)) extra[0].push_back(tag);
    Rows got_extra;
    comm.all_to_all(extra, got_extra);
    std::vector<Tag> got_nodes;
    for (const auto& list : got_extra)
      for (const auto t : list) got_nodes.push_back(t);
    // Piece 0 holds them, and their chains: a node no element uses may be tied to nodes of other pieces.
    node_set.insert(got_nodes.begin(), got_nodes.end());
    const auto chained = add_chains(got_nodes);
    node_list.insert(node_list.end(), got_nodes.begin(), got_nodes.end());
    node_list.insert(node_list.end(), chained.begin(), chained.end());
    unique_sorted(node_list);
  }
  ask(node_list, nodes_here);
  std::unordered_map<Tag, NodeData>().swap(directory);
  // In file order.
  {
    std::vector<std::pair<I64, Tag>> order;
    for (const auto t : node_list) {
      const auto& n = nodes_here.at(t);
      if (n.ndf < 0) invalid("node " + std::to_string(t) + " (named by a constraint) does not exist");
      order.emplace_back(n.row, t);
    }
    std::sort(order.begin(), order.end());
    for (const auto& [row, t] : order) {
      const auto& n = nodes_here.at(t);
      pm.nodes.tags.push_back(t);
      pm.nodes.ndf.push_back(n.ndf);
      for (int k = 0; k < ndm; ++k) pm.nodes.coords.push_back(n.x[k]);
    }
  }

  // 7. The piece's model: everything else, restricted to its nodes and elements.
  pm.version = mb.version, pm.ndm = mb.ndm, pm.generator = mb.generator, pm.model_name = mb.model_name, pm.units = mb.units;
  pm.materials = mb.materials;
  pm.uniaxial = mb.uniaxial;
  pm.layer_materials = mb.layer_materials;
  pm.time_series = mb.time_series, pm.simple_series = mb.simple_series, pm.patterns = mb.patterns;
  pm.drm_patterns = mb.drm_patterns, pm.recorders = mb.recorders, pm.warnings = mb.warnings;
  std::unordered_set<Tag> element_set;
  for (const auto& eg : pm.elements) element_set.insert(eg.tags.begin(), eg.tags.end());
  const auto has_node = [&](Tag n) { return node_set.count(n) > 0 || nodes_here.count(n) > 0; };
  const auto has_element = [&](Tag e) { return element_set.count(e) > 0; };
  const auto keep_elements = [&](const std::vector<Tag>& v) {
    std::vector<Tag> k;
    for (const auto e : v)
      if (has_element(e)) k.push_back(e);
    return k;
  };
  for (std::size_t r = 0; r < mb.mass.node.size(); ++r)
    if (has_node(mb.mass.node[r]))
      pm.mass.node.push_back(mb.mass.node[r]), pm.mass.dof.push_back(mb.mass.dof[r]), pm.mass.value.push_back(mb.mass.value[r]);
  for (std::size_t r = 0; r < mb.fix.node.size(); ++r)
    if (has_node(mb.fix.node[r])) pm.fix.node.push_back(mb.fix.node[r]), pm.fix.dof.push_back(mb.fix.dof[r]);
  for (std::size_t r = 0; r < mb.equal_dof.retained.size(); ++r)
    if (has_node(mb.equal_dof.constrained[r])) {
      pm.equal_dof.retained.push_back(mb.equal_dof.retained[r]);
      pm.equal_dof.constrained.push_back(mb.equal_dof.constrained[r]);
      pm.equal_dof.dof.push_back(mb.equal_dof.dof[r]);
      if (!mb.equal_dof.command.empty()) pm.equal_dof.command.push_back(mb.equal_dof.command[r]);
    }
  for (std::size_t i = 0; i < follows.size(); ++i) {
    io::EmbeddedNode en = mb.embedded_nodes[i];
    if (!has_node(en.node)) continue;
    if (en.host != -1) en.host_nodes.assign(follows[i].begin(), follows[i].end());
    pm.embedded_nodes.push_back(std::move(en));
  }
  {  // The piles' rows, from the processes that made them to the pieces that hold the piles.
    Rows ri(static_cast<std::size_t>(P));
    DRows rw(static_cast<std::size_t>(P));
    for (const auto& w : piles.rows) {
      const auto to = static_cast<std::size_t>(unit_piece[unit_of_vertex[kept.at(w.node)]]);
      ri[to].insert(ri[to].end(), {w.node, w.dof, static_cast<I64>(w.terms.size())});
      for (const auto& term : w.terms) ri[to].insert(ri[to].end(), {term.node, term.dof}), rw[to].push_back(term.weight);
    }
    std::vector<io::WeightedDof>().swap(piles.rows);
    Rows gi;
    DRows gw;
    comm.all_to_all(ri, gi);
    comm.all_to_all(rw, gw);
    for (std::size_t r = 0; r < gi.size(); ++r) {
      std::size_t at_w = 0;
      for (std::size_t s = 0; s < gi[r].size();) {
        io::WeightedDof w;
        w.node = gi[r][s], w.dof = static_cast<std::int32_t>(gi[r][s + 1]), w.exact = true;
        const auto count = static_cast<std::size_t>(gi[r][s + 2]);
        s += 3;
        for (std::size_t k = 0; k < count; ++k, s += 2) w.terms.push_back({gi[r][s], static_cast<std::int32_t>(gi[r][s + 1]), gw[r][at_w++]});
        pm.weighted_dofs.push_back(std::move(w));
      }
    }
  }
  out.pile_interfaces = std::move(piles.interfaces);
  for (const auto& l : mb.rigid_links)
    if (has_node(l.slave)) pm.rigid_links.push_back(l);
  for (const auto& d : mb.rigid_diaphragms)
    if (!d.slaves.empty() && has_node(d.slaves[0])) pm.rigid_diaphragms.push_back(d);
  for (auto r : mb.rayleigh) {
    r.elements = keep_elements(r.elements);
    std::vector<Tag> nodes;
    for (const auto n : r.nodes)
      if (has_node(n)) nodes.push_back(n);
    r.nodes = std::move(nodes);
    pm.rayleigh.push_back(std::move(r));
  }
  for (auto u : mb.uniform) {
    u.elements = keep_elements(u.elements);
    pm.uniform.push_back(std::move(u));
  }
  for (auto p : mb.plain_patterns) {
    io::PlainPattern q = p;
    q.node.clear(), q.dof.clear(), q.value.clear();
    for (std::size_t r = 0; r < p.node.size(); ++r)
      if (has_node(p.node[r])) q.node.push_back(p.node[r]), q.dof.push_back(p.dof[r]), q.value.push_back(p.value[r]);
    for (auto& l : q.element_loads) l.elements = keep_elements(l.elements);
    pm.plain_patterns.push_back(std::move(q));
  }
  // A nodal mass takes the last Rayleigh region (in file order) that holds one of its node's elements or names the
  // node (compile/batches.cpp). The piece's regions hold its own elements only, so each held mass node's region is
  // resolved over every piece holding the node (the largest region index, at the node's directory process) and the
  // node named by that region here, as the whole model would decide.
  if (!mb.rayleigh.empty() && !mb.mass.node.empty()) {  // the whole model's answer: what follows is collective
    std::vector<Tag> mass_nodes(pm.mass.node.begin(), pm.mass.node.end());
    unique_sorted(mass_nodes);
    std::unordered_map<Tag, std::int32_t> local;
    for (const auto n : mass_nodes) local[n] = -1;
    std::unordered_map<Tag, std::pair<std::size_t, std::size_t>> element_at;
    for (std::size_t g = 0; g < pm.elements.size(); ++g)
      for (std::size_t e = 0; e < pm.elements[g].size(); ++e) element_at[pm.elements[g].tags[e]] = {g, e};
    for (std::size_t r = 0; r < pm.rayleigh.size(); ++r) {
      const auto ri = static_cast<std::int32_t>(r);
      for (const auto tag : pm.rayleigh[r].elements) {
        const auto [g, e] = element_at.at(tag);
        const auto& grp = pm.elements[g];
        const auto nn = static_cast<std::size_t>(io::node_count(grp));
        for (std::size_t k = 0; k < nn; ++k)
          if (const auto it = local.find(grp.connectivity[e * nn + k]); it != local.end()) it->second = ri;
      }
      for (const auto n : pm.rayleigh[r].nodes)
        if (const auto it = local.find(n); it != local.end()) it->second = ri;
    }
    Rows q(static_cast<std::size_t>(P));
    for (const auto n : mass_nodes) q[static_cast<std::size_t>(dir_of(n, P))].insert(q[static_cast<std::size_t>(dir_of(n, P))].end(), {n, local.at(n)});
    Rows got;
    comm.all_to_all(q, got);
    std::unordered_map<Tag, std::int32_t> widest;
    for (const auto& list : got)
      for (std::size_t t = 0; t < list.size(); t += 2) {
        const auto [it, fresh] = widest.emplace(list[t], static_cast<std::int32_t>(list[t + 1]));
        if (!fresh) it->second = std::max(it->second, static_cast<std::int32_t>(list[t + 1]));
      }
    Rows answer(static_cast<std::size_t>(P));
    for (int r = 0; r < P; ++r)
      for (std::size_t t = 0; t < got[static_cast<std::size_t>(r)].size(); t += 2)
        answer[static_cast<std::size_t>(r)].push_back(widest.at(got[static_cast<std::size_t>(r)][t]));
    Rows back;
    comm.all_to_all(answer, back);
    for (int r = 0; r < P; ++r) {
      const auto& qs = q[static_cast<std::size_t>(r)];
      for (std::size_t t = 0; 2 * t < qs.size(); ++t) {
        const Tag node = qs[2 * t];
        const auto region = static_cast<std::int32_t>(back[static_cast<std::size_t>(r)][t]);
        if (region > local.at(node)) pm.rayleigh[static_cast<std::size_t>(region)].nodes.push_back(node);
      }
    }
  }
  for (const auto& [name, tags] : mb.regions) pm.regions[name] = keep_elements(tags);
  pm.process = mb.process;
  for (auto& s : pm.process)
    if (auto* a = std::get_if<io::ActivationStep>(&s.step)) a->elements = keep_elements(a->elements);
  mb = io::Model{};

  // 8. Numbering: the piece's own, then the whole model's through the DOF keys.
  out.ordering = compute_ordering(pm, renumbering);
  out.dofs = number_dofs(pm, out.ordering.node_order);
  const auto& n = out.dofs;
  const std::int32_t neq = n.num_equations;
  std::set<std::pair<Tag, std::int32_t>> constrained;  // (node, DOF 0-based) tied by equalDOF
  for (std::size_t r = 0; r < pm.equal_dof.constrained.size(); ++r)
    constrained.emplace(pm.equal_dof.constrained[r], pm.equal_dof.dof[r] - 1);
  std::vector<I64> key(static_cast<std::size_t>(neq), -1);
  for (std::int32_t i = 0; i < n.num_nodes(); ++i)
    for (std::int32_t d = 0; d < n.ndf[static_cast<std::size_t>(i)]; ++d) {
      const std::int32_t q = n.equation(i, d);
      if (q < 0 || q >= neq) continue;
      const auto tag = n.node_tag[static_cast<std::size_t>(i)];
      if (constrained.count({tag, d})) continue;
      if (key[static_cast<std::size_t>(q)] >= 0) invalid("the distributed setup: equation with two root DOFs (node " + std::to_string(tag) + ")");
      key[static_cast<std::size_t>(q)] = static_cast<I64>(tag) * kDofKey + d;
    }
  for (std::int32_t q = 0; q < neq; ++q)
    if (key[static_cast<std::size_t>(q)] < 0) invalid("the distributed setup: an equation without a root DOF");
  // The holders of each DOF key, found at its directory process; the reply lists them for every holder.
  const auto holders_of = [&](const std::vector<I64>& keys) {
    Rows q(static_cast<std::size_t>(P));
    for (const auto k : keys) q[static_cast<std::size_t>(dir_of(k / kDofKey, P))].push_back(k);
    Rows got;
    comm.all_to_all(q, got);
    std::unordered_map<I64, std::vector<std::int32_t>> h;
    for (int r = 0; r < P; ++r)
      for (const auto k : got[static_cast<std::size_t>(r)]) h[k].push_back(r);
    Rows reply(static_cast<std::size_t>(P));
    for (int r = 0; r < P; ++r)
      for (const auto k : got[static_cast<std::size_t>(r)]) {
        const auto& list = h.at(k);
        auto& out_r = reply[static_cast<std::size_t>(r)];
        out_r.push_back(static_cast<I64>(list.size()));
        out_r.insert(out_r.end(), list.begin(), list.end());
      }
    Rows back;
    comm.all_to_all(reply, back);
    std::vector<std::vector<std::int32_t>> holders(keys.size());
    std::vector<std::size_t> at(static_cast<std::size_t>(P), 0);
    for (std::size_t e = 0; e < keys.size(); ++e) {
      const int r = dir_of(keys[e] / kDofKey, P);
      const auto& b = back[static_cast<std::size_t>(r)];
      auto& t = at[static_cast<std::size_t>(r)];
      const auto count = static_cast<std::size_t>(b[t++]);
      for (std::size_t c = 0; c < count; ++c) holders[e].push_back(static_cast<std::int32_t>(b[t++]));
    }
    return holders;
  };
  const auto holders = holders_of(key);
  // Owners number their equations in their local order, after the lower pieces'.
  auto& sd = out.subdomain;
  sd.id = R, sd.count = P;
  sd.owned_equation.assign(static_cast<std::size_t>(neq), 0);
  sd.global_equation.assign(static_cast<std::size_t>(neq), -1);
  I64 owned = 0;
  for (std::int32_t e = 0; e < neq; ++e)
    if (holders[static_cast<std::size_t>(e)].front() == R) sd.owned_equation[static_cast<std::size_t>(e)] = 1, ++owned;
  const auto counts = comm.gather_all(static_cast<double>(owned));
  I64 offset = 0, total = 0;
  for (int r = 0; r < P; ++r) {
    if (r < R) offset += static_cast<I64>(counts[static_cast<std::size_t>(r)]);
    total += static_cast<I64>(counts[static_cast<std::size_t>(r)]);
  }
  sd.global_equations = total;
  {
    Rows send(static_cast<std::size_t>(P));
    I64 next = offset;
    for (std::int32_t e = 0; e < neq; ++e) {
      if (!sd.owned_equation[static_cast<std::size_t>(e)]) continue;
      sd.global_equation[static_cast<std::size_t>(e)] = next;
      for (const auto h : holders[static_cast<std::size_t>(e)])
        if (h != R) send[static_cast<std::size_t>(h)].insert(send[static_cast<std::size_t>(h)].end(), {key[static_cast<std::size_t>(e)], next});
      ++next;
    }
    Rows got;
    comm.all_to_all(send, got);
    std::unordered_map<I64, std::int32_t> local_of_key;
    for (std::int32_t e = 0; e < neq; ++e) local_of_key[key[static_cast<std::size_t>(e)]] = e;
    for (const auto& list : got)
      for (std::size_t t = 0; t + 1 < list.size(); t += 2) sd.global_equation[static_cast<std::size_t>(local_of_key.at(list[t]))] = list[t + 1];
    for (std::int32_t e = 0; e < neq; ++e)
      if (sd.global_equation[static_cast<std::size_t>(e)] < 0) invalid("the distributed setup: an equation without a number");
  }
  std::map<std::int32_t, std::vector<std::int32_t>> shared;
  for (std::int32_t e = 0; e < neq; ++e)
    for (const auto h : holders[static_cast<std::size_t>(e)])
      if (h != R) shared[h].push_back(e);
  for (auto& [h, list] : shared) {
    std::sort(list.begin(), list.end(), [&](std::int32_t a, std::int32_t b) {
      return sd.global_equation[static_cast<std::size_t>(a)] < sd.global_equation[static_cast<std::size_t>(b)];
    });
    sd.neighbour.push_back(h);
    sd.shared.push_back(std::move(list));
  }
  // The constraint rows that several pieces hold (embedded nodes), by their constrained DOF.
  {
    std::vector<I64> row_key(static_cast<std::size_t>(n.num_constrained()), -1);
    for (std::int32_t i = 0; i < n.num_nodes(); ++i)
      for (std::int32_t d = 0; d < n.ndf[static_cast<std::size_t>(i)]; ++d)
        if (const std::int32_t s = n.equation(i, d); s >= neq)
          row_key[static_cast<std::size_t>(s - neq)] = static_cast<I64>(n.node_tag[static_cast<std::size_t>(i)]) * kDofKey + d;
    const auto row_holders = holders_of(row_key);
    std::map<std::int32_t, std::vector<std::int32_t>> rows;
    for (std::size_t k = 0; k < row_key.size(); ++k)
      for (const auto h : row_holders[k])
        if (h != R) rows[h].push_back(static_cast<std::int32_t>(k));
    for (auto& [h, list] : rows) {
      std::sort(list.begin(), list.end(), [&](std::int32_t a, std::int32_t b) { return row_key[static_cast<std::size_t>(a)] < row_key[static_cast<std::size_t>(b)]; });
      sd.slot_neighbour.push_back(h);
      sd.shared_slot.push_back(std::move(list));
    }
  }
  sd.owned_nodes.resize(static_cast<std::size_t>(n.num_nodes()));
  std::iota(sd.owned_nodes.begin(), sd.owned_nodes.end(), 0);
  // The lowest piece holding each node gives its values to the recorders (Subdomain::reports_node): found at the node's
  // directory process. A piece may hold a node whose equation another piece owns without holding it (a laminar side
  // node: the equation's owner holds the retained node), so equation ownership does not decide this.
  {
    Rows tags(static_cast<std::size_t>(P)), got, reply(static_cast<std::size_t>(P)), back;
    for (std::int32_t i = 0; i < n.num_nodes(); ++i) {
      const auto tag = n.node_tag[static_cast<std::size_t>(i)];
      tags[static_cast<std::size_t>(dir_of(tag, P))].push_back(tag);
    }
    comm.all_to_all(tags, got);
    std::unordered_map<I64, std::int32_t> reporter;
    for (int r = 0; r < P; ++r)
      for (const auto t : got[static_cast<std::size_t>(r)]) reporter.emplace(t, r);  // r ascending: the first is the lowest
    for (int r = 0; r < P; ++r)
      for (const auto t : got[static_cast<std::size_t>(r)]) reply[static_cast<std::size_t>(r)].push_back(reporter.at(t));
    comm.all_to_all(reply, back);
    sd.reports_node.assign(static_cast<std::size_t>(n.num_nodes()), 0);
    std::vector<std::size_t> at(static_cast<std::size_t>(P), 0);
    for (std::int32_t i = 0; i < n.num_nodes(); ++i) {
      const auto r = static_cast<std::size_t>(dir_of(n.node_tag[static_cast<std::size_t>(i)], P));
      sd.reports_node[static_cast<std::size_t>(i)] = back[r][at[r]++] == R ? 1 : 0;
    }
  }

  // 9. The report.
  Partition part;
  part.pieces = P;
  part.units = static_cast<std::int64_t>(comm.sum(static_cast<double>(free_solids))) + static_cast<std::int64_t>(structures);
  const auto w = comm.gather_all(my_weight);
  const auto el = comm.gather_all(static_cast<double>(my_elements));
  part.weight = w;
  for (const auto x : el) part.elements.push_back(static_cast<std::int64_t>(x));
  part.border_nodes = border;
  out.report = part.report();
  io::check_element_geometry(out.model);  // read_model's check, on this piece's elements and nodes
  out.nodes = block.nodes;
  out.elements = group_offset[G];
  return out;
}

}  // namespace femorax::compile
