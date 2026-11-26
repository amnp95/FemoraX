#include "compile/pile_patch.hpp"

#include <algorithm>
#include <map>
#include <numeric>
#include <utility>

#include "io/h5.hpp"

namespace femorax::compile {

std::vector<std::int32_t> patch_bricks(const std::vector<BrickNodes>& bricks, const std::vector<std::int32_t>& seed,
                                       int rings) {
  if (rings < 0) throw io::ModelError("pile interface: the number of rings of a patch cannot be negative");
  std::map<std::int32_t, std::vector<std::int32_t>> of_node;  // node -> its bricks
  for (std::size_t b = 0; b < bricks.size(); ++b)
    for (const auto n : bricks[b]) of_node[n].push_back(static_cast<std::int32_t>(b));
  std::vector<char> in(bricks.size(), 0);
  std::vector<std::int32_t> front;
  for (const auto b : seed) {
    if (b < 0 || static_cast<std::size_t>(b) >= bricks.size())
      throw io::ModelError("pile interface: a patch is seeded with a brick that is not in the list");
    if (!in[static_cast<std::size_t>(b)]) {
      in[static_cast<std::size_t>(b)] = 1;
      front.push_back(b);
    }
  }
  for (int r = 0; r < rings; ++r) {
    std::vector<std::int32_t> next;
    for (const auto b : front)
      for (const auto n : bricks[static_cast<std::size_t>(b)])
        for (const auto c : of_node[n])
          if (!in[static_cast<std::size_t>(c)]) {
            in[static_cast<std::size_t>(c)] = 1;
            next.push_back(c);
          }
    front = std::move(next);
  }
  std::vector<std::int32_t> out;
  for (std::size_t b = 0; b < bricks.size(); ++b)
    if (in[b]) out.push_back(static_cast<std::int32_t>(b));
  return out;
}

namespace {

// Union-find with a parity: parity[i] is i's orientation relative to its parent.
struct ParityUnionFind {
  std::vector<std::int32_t> parent;
  std::vector<std::int8_t> parity, bad;  // bad[root]: an orientation conflict was met
  explicit ParityUnionFind(std::size_t n) : parent(n), parity(n, 0), bad(n, 0) { std::iota(parent.begin(), parent.end(), 0); }
  std::pair<std::int32_t, std::int8_t> find(std::int32_t i) {
    std::int8_t p = 0;
    std::int32_t r = i;
    while (parent[static_cast<std::size_t>(r)] != r) {
      p = static_cast<std::int8_t>(p ^ parity[static_cast<std::size_t>(r)]);
      r = parent[static_cast<std::size_t>(r)];
    }
    // Path compression, keeping each node's parity to the root.
    std::int8_t q = p;
    while (parent[static_cast<std::size_t>(i)] != i) {
      const auto next = parent[static_cast<std::size_t>(i)];
      const auto step = parity[static_cast<std::size_t>(i)];
      parent[static_cast<std::size_t>(i)] = r;
      parity[static_cast<std::size_t>(i)] = q;
      q = static_cast<std::int8_t>(q ^ step);
      i = next;
    }
    return {r, p};
  }
  // i and j have the same orientation when rel == 0, opposite ones when rel == 1.
  void unite(std::int32_t i, std::int32_t j, std::int8_t rel) {
    const auto [ri, pi] = find(i);
    const auto [rj, pj] = find(j);
    if (ri == rj) {
      if ((pi ^ pj) != rel) bad[static_cast<std::size_t>(ri)] = 1;
      return;
    }
    const auto lo = std::min(ri, rj), hi = std::max(ri, rj);  // the lower index is the root: a fixed result
    parent[static_cast<std::size_t>(hi)] = lo;
    parity[static_cast<std::size_t>(hi)] = static_cast<std::int8_t>(pi ^ pj ^ rel);
    bad[static_cast<std::size_t>(lo)] = static_cast<std::int8_t>(bad[static_cast<std::size_t>(lo)] | bad[static_cast<std::size_t>(hi)]);
  }
};

}  // namespace

BrickSheets brick_sheets(const std::vector<BrickNodes>& bricks) {
  const std::size_t nb = bricks.size();
  // The elements joined: the 3 nb local directions, then the mesh's edges (oriented from their lower to
  // their higher node id).
  std::map<std::pair<std::int32_t, std::int32_t>, std::int32_t> edge_id;
  for (const auto& b : bricks)
    for (const auto& dir : kBrickEdges)
      for (const auto& e : dir) {
        const auto lo = std::min(b[static_cast<std::size_t>(e[0])], b[static_cast<std::size_t>(e[1])]);
        const auto hi = std::max(b[static_cast<std::size_t>(e[0])], b[static_cast<std::size_t>(e[1])]);
        if (lo == hi) throw io::ModelError("pile interface: a brick names the same node twice");
        edge_id.emplace(std::make_pair(lo, hi), static_cast<std::int32_t>(3 * nb + edge_id.size()));
      }
  ParityUnionFind uf(3 * nb + edge_id.size());
  for (std::size_t b = 0; b < nb; ++b)
    for (std::size_t d = 0; d < 3; ++d)
      for (const auto& e : kBrickEdges[d]) {
        const auto na = bricks[b][static_cast<std::size_t>(e[0])], nc = bricks[b][static_cast<std::size_t>(e[1])];
        const auto id = edge_id.at({std::min(na, nc), std::max(na, nc)});
        uf.unite(static_cast<std::int32_t>(3 * b + d), id, static_cast<std::int8_t>(na < nc ? 0 : 1));
      }
  BrickSheets out;
  out.sheet.assign(3 * nb, -1);
  out.flip.assign(3 * nb, 0);
  std::map<std::int32_t, std::int32_t> number;  // root -> sheet, in order of first appearance
  for (std::size_t i = 0; i < 3 * nb; ++i) {
    const auto [root, par] = uf.find(static_cast<std::int32_t>(i));
    const auto it = number.emplace(root, static_cast<std::int32_t>(number.size())).first;
    out.sheet[i] = it->second;
    out.flip[i] = par;
  }
  out.count = static_cast<std::int32_t>(number.size());
  out.twisted.assign(static_cast<std::size_t>(out.count), 0);
  for (const auto& [root, s] : number) out.twisted[static_cast<std::size_t>(s)] = uf.bad[static_cast<std::size_t>(root)];
  return out;
}

}  // namespace femorax::compile
