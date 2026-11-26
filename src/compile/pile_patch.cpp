#include "compile/pile_patch.hpp"

#include <algorithm>
#include <cmath>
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

namespace {

// The four local nodes of each face: xi = -1, +1, eta = -1, +1, zeta = -1, +1.
constexpr int kFace[6][4] = {{0, 3, 7, 4}, {1, 2, 6, 5}, {0, 1, 5, 4}, {3, 2, 6, 7}, {0, 1, 2, 3}, {4, 5, 6, 7}};
constexpr int kSign[8][3] = {{-1, -1, -1}, {1, -1, -1}, {1, 1, -1}, {-1, 1, -1}, {-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}};

std::array<std::int32_t, 4> face_key(const BrickNodes& b, int f) {
  std::array<std::int32_t, 4> k{b[static_cast<std::size_t>(kFace[f][0])], b[static_cast<std::size_t>(kFace[f][1])],
                                b[static_cast<std::size_t>(kFace[f][2])], b[static_cast<std::size_t>(kFace[f][3])]};
  std::sort(k.begin(), k.end());
  return k;
}

}  // namespace

PatchRefinement refine_patch(const std::vector<std::array<double, 3>>& mesh_x, const std::vector<BrickNodes>& mesh_bricks,
                             const std::vector<std::int32_t>& patch, const BrickSheets& sheets,
                             const std::vector<std::vector<double>>& cuts) {
  const std::size_t np = patch.size();
  if (sheets.sheet.size() != 3 * np || cuts.size() != static_cast<std::size_t>(sheets.count))
    throw io::ModelError("pile interface: the sheets or their cuts do not belong to this patch");
  for (std::size_t s = 0; s < cuts.size(); ++s) {
    const auto& c = cuts[s];
    bool ok = c.size() >= 2 && c.front() == 0.0 && c.back() == 1.0;
    for (std::size_t i = 0; ok && i + 1 < c.size(); ++i) ok = c[i] < c[i + 1];
    if (ok && sheets.twisted[s])
      for (std::size_t i = 0; ok && i < c.size(); ++i) ok = std::abs(c[i] + c[c.size() - 1 - i] - 1.0) < 1e-12;
    if (!ok) throw io::ModelError("pile interface: the cuts of a sheet must rise from 0 to 1 (symmetrically in a twisted sheet)");
  }
  // Faces shared with a brick outside the patch.
  std::vector<char> in_patch(mesh_bricks.size(), 0);
  for (const auto b : patch) in_patch[static_cast<std::size_t>(b)] = 1;
  std::map<std::array<std::int32_t, 4>, int> outside;  // face -> bricks outside the patch that have it
  for (std::size_t b = 0; b < mesh_bricks.size(); ++b)
    if (!in_patch[b])
      for (int f = 0; f < 6; ++f) ++outside[face_key(mesh_bricks[b], f)];
  // Lengths, for the tolerance of the merge.
  double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
  for (const auto b : patch)
    for (const auto n : mesh_bricks[static_cast<std::size_t>(b)])
      for (std::size_t k = 0; k < 3; ++k) {
        lo[k] = std::min(lo[k], mesh_x[static_cast<std::size_t>(n)][k]);
        hi[k] = std::max(hi[k], mesh_x[static_cast<std::size_t>(n)][k]);
      }
  const double size = std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-300});
  const double tol = 1e-9 * size, cell = 64.0 * tol;
  std::map<std::array<std::int64_t, 3>, std::vector<std::int32_t>> grid;  // nodes by cell
  PatchRefinement out;
  const auto node_at = [&](const std::array<double, 3>& p) {
    std::array<std::int64_t, 3> c{};
    for (std::size_t k = 0; k < 3; ++k) c[k] = static_cast<std::int64_t>(std::floor((p[k] - lo[k]) / cell));
    for (std::int64_t i = -1; i <= 1; ++i)
      for (std::int64_t j = -1; j <= 1; ++j)
        for (std::int64_t k = -1; k <= 1; ++k) {
          const auto it = grid.find({c[0] + i, c[1] + j, c[2] + k});
          if (it == grid.end()) continue;
          for (const auto n : it->second) {
            const auto& q = out.x[static_cast<std::size_t>(n)];
            if (std::abs(q[0] - p[0]) <= tol && std::abs(q[1] - p[1]) <= tol && std::abs(q[2] - p[2]) <= tol) return n;
          }
        }
    const auto n = static_cast<std::int32_t>(out.x.size());
    out.x.push_back(p);
    out.coarse_node.push_back(-1);
    out.on_cut.push_back(0);
    grid[c].push_back(n);
    return n;
  };
  for (std::size_t l = 0; l < np; ++l) {
    const BrickNodes& cb = mesh_bricks[static_cast<std::size_t>(patch[l])];
    std::vector<double> t[3];  // natural coordinates of the cuts of each local direction, rising
    for (std::size_t d = 0; d < 3; ++d) {
      const auto& c = cuts[static_cast<std::size_t>(sheets.sheet[3 * l + d])];
      for (std::size_t i = 0; i < c.size(); ++i)
        t[d].push_back(sheets.flip[3 * l + d] ? 1.0 - 2.0 * c[c.size() - 1 - i] : 2.0 * c[i] - 1.0);
      t[d].front() = -1.0;
      t[d].back() = 1.0;
    }
    bool cut[6];
    for (int f = 0; f < 6; ++f) {
      const auto it = outside.find(face_key(cb, f));
      cut[f] = it != outside.end() && it->second > 0;
    }
    const std::size_t n0 = t[0].size(), n1 = t[1].size(), n2 = t[2].size();
    std::vector<std::int32_t> id(n0 * n1 * n2);
    for (std::size_t i = 0; i < n0; ++i)
      for (std::size_t j = 0; j < n1; ++j)
        for (std::size_t k = 0; k < n2; ++k) {
          const double xi[3] = {t[0][i], t[1][j], t[2][k]};
          std::array<double, 3> p{};
          std::int32_t corner = -1;
          for (std::size_t a = 0; a < 8; ++a) {
            const double N = 0.125 * (1.0 + kSign[a][0] * xi[0]) * (1.0 + kSign[a][1] * xi[1]) * (1.0 + kSign[a][2] * xi[2]);
            if (N == 1.0) corner = cb[a];
            for (std::size_t m = 0; m < 3; ++m) p[m] += N * mesh_x[static_cast<std::size_t>(cb[a])][m];
          }
          if (corner >= 0) p = mesh_x[static_cast<std::size_t>(corner)];  // exactly the mesh node
          const auto n = node_at(p);
          id[(i * n1 + j) * n2 + k] = n;
          if (corner >= 0) out.coarse_node[static_cast<std::size_t>(n)] = corner;
          if ((i == 0 && cut[0]) || (i + 1 == n0 && cut[1]) || (j == 0 && cut[2]) || (j + 1 == n1 && cut[3]) ||
              (k == 0 && cut[4]) || (k + 1 == n2 && cut[5]))
            out.on_cut[static_cast<std::size_t>(n)] = 1;
        }
    for (std::size_t i = 0; i + 1 < n0; ++i)
      for (std::size_t j = 0; j + 1 < n1; ++j)
        for (std::size_t k = 0; k + 1 < n2; ++k) {
          BrickNodes b;
          for (std::size_t a = 0; a < 8; ++a)
            b[a] = id[((i + (kSign[a][0] > 0)) * n1 + (j + (kSign[a][1] > 0))) * n2 + (k + (kSign[a][2] > 0))];
          out.bricks.push_back(b);
          out.parent.push_back(static_cast<std::int32_t>(l));
        }
  }
  return out;
}

}  // namespace femorax::compile
