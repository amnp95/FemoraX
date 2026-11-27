#include "compile/pile_patch.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <utility>

#include "io/h5.hpp"

namespace femorax::compile {

BrickAdjacency brick_adjacency(const std::vector<BrickNodes>& bricks) {
  std::int32_t top = -1;
  for (const auto& b : bricks)
    for (const auto n : b) {
      if (n < 0) throw io::ModelError("pile interface: a brick with a negative node id");
      top = std::max(top, n);
    }
  BrickAdjacency a;
  a.start.assign(static_cast<std::size_t>(top) + 2, 0);
  for (const auto& b : bricks)
    for (const auto n : b) ++a.start[static_cast<std::size_t>(n) + 1];
  for (std::size_t n = 1; n < a.start.size(); ++n) a.start[n] += a.start[n - 1];
  a.bricks.resize(static_cast<std::size_t>(a.start.back()));
  std::vector<std::int32_t> fill(a.start.begin(), a.start.end() - 1);
  for (std::size_t b = 0; b < bricks.size(); ++b)
    for (const auto n : bricks[b]) a.bricks[static_cast<std::size_t>(fill[static_cast<std::size_t>(n)]++)] = static_cast<std::int32_t>(b);
  return a;
}

std::vector<std::int32_t> patch_bricks(const std::vector<BrickNodes>& bricks, const std::vector<std::int32_t>& seed, int rings) {
  return patch_bricks(bricks, brick_adjacency(bricks), seed, rings);
}

std::vector<std::int32_t> patch_bricks(const std::vector<BrickNodes>& bricks, const BrickAdjacency& adj, const std::vector<std::int32_t>& seed,
                                       int rings) {
  if (rings < 0) throw io::ModelError("pile interface: the number of rings of a patch cannot be negative");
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
        for (auto k = adj.start[static_cast<std::size_t>(n)]; k < adj.start[static_cast<std::size_t>(n) + 1]; ++k) {
          const auto c = adj.bricks[static_cast<std::size_t>(k)];
          if (!in[static_cast<std::size_t>(c)]) {
            in[static_cast<std::size_t>(c)] = 1;
            next.push_back(c);
          }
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
                             const std::vector<std::vector<double>>& cuts,
                             const std::set<std::array<std::int32_t, 4>>* held_faces) {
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
      cut[f] = (it != outside.end() && it->second > 0) || (held_faces && held_faces->count(face_key(cb, f)) > 0);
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

std::vector<std::vector<double>> patch_cuts(const std::vector<std::array<double, 3>>& mesh_x,
                                            const std::vector<BrickNodes>& mesh_bricks,
                                            const std::vector<std::int32_t>& patch, const BrickSheets& sheets,
                                            const std::vector<Point3>& pile_nodes, double radius,
                                            const std::vector<PileSurfacePoint>& points, const PatchCutOptions& options) {
  const std::size_t np = patch.size(), ns = static_cast<std::size_t>(sheets.count);
  if (sheets.sheet.size() != 3 * np) throw io::ModelError("pile interface: the sheets do not belong to this patch");
  if (!(options.h_near > 0.0) || !(options.h_along > 0.0) || !(options.growth >= 0.0) || !(radius > 0.0) || pile_nodes.size() < 2)
    throw io::ModelError("pile interface: the sizes of a patch's small bricks must be positive");
  double e[3][3];
  pile_frame(pile_nodes.front(), pile_nodes.back(), e);
  const Point3 a = pile_nodes.front(), b = pile_nodes.back();
  const double len = std::sqrt((b[0] - a[0]) * (b[0] - a[0]) + (b[1] - a[1]) * (b[1] - a[1]) + (b[2] - a[2]) * (b[2] - a[2]));
  const auto distance = [&](const std::array<double, 3>& p) {  // to the pile's surface (0 inside)
    const double d[3] = {p[0] - a[0], p[1] - a[1], p[2] - a[2]};
    const double along = std::min(std::max(d[0] * e[0][0] + d[1] * e[0][1] + d[2] * e[0][2], 0.0), len);
    double r2 = 0.0;
    for (std::size_t k = 0; k < 3; ++k) r2 += (d[k] - along * e[0][k]) * (d[k] - along * e[0][k]);
    return std::max(std::sqrt(r2) - radius, 0.0);
  };
  // Per sheet: its thickness, whether it runs along the pile, the pile's extent in it, and the distance
  // of its two sides from the pile.
  std::vector<double> L(ns, 0.0), tmin(ns, 2.0), tmax(ns, -1.0), d0(ns, 1e300), d1(ns, 1e300), cosmax(ns, 0.0);
  for (std::size_t l = 0; l < np; ++l) {
    const BrickNodes& cb = mesh_bricks[static_cast<std::size_t>(patch[l])];
    for (std::size_t d = 0; d < 3; ++d) {
      const auto sh = static_cast<std::size_t>(sheets.sheet[3 * l + d]);
      double mean = 0.0, v[3] = {};
      for (const auto& ed : kBrickEdges[d]) {
        const auto& p0 = mesh_x[static_cast<std::size_t>(cb[static_cast<std::size_t>(ed[0])])];
        const auto& p1 = mesh_x[static_cast<std::size_t>(cb[static_cast<std::size_t>(ed[1])])];
        mean += 0.25 * std::sqrt((p1[0] - p0[0]) * (p1[0] - p0[0]) + (p1[1] - p0[1]) * (p1[1] - p0[1]) + (p1[2] - p0[2]) * (p1[2] - p0[2]));
        for (std::size_t k = 0; k < 3; ++k) v[k] += p1[k] - p0[k];
        const bool f = sheets.flip[3 * l + d];
        d0[sh] = std::min(d0[sh], distance(f ? p1 : p0));
        d1[sh] = std::min(d1[sh], distance(f ? p0 : p1));
      }
      L[sh] = std::max(L[sh], mean);
      const double vn = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
      if (vn > 0.0) cosmax[sh] = std::max(cosmax[sh], std::abs(v[0] * e[0][0] + v[1] * e[0][1] + v[2] * e[0][2]) / vn);
    }
  }
  // For the head and the tip in the sheets along the pile: t as a line in the position along the axis.
  std::vector<double> at(pile_nodes.size());
  for (std::size_t n = 0; n < pile_nodes.size(); ++n)
    at[n] = (pile_nodes[n][0] - a[0]) * e[0][0] + (pile_nodes[n][1] - a[1]) * e[0][1] + (pile_nodes[n][2] - a[2]) * e[0][2];
  std::vector<std::array<double, 5>> fit(ns, std::array<double, 5>{});  // n, sum a, sum t, sum a a, sum a t
  for (const auto& p : points) {
    if (p.brick < 0) continue;
    const auto it = std::lower_bound(patch.begin(), patch.end(), p.brick);
    if (it == patch.end() || *it != p.brick) continue;
    const auto l = static_cast<std::size_t>(it - patch.begin());
    for (std::size_t d = 0; d < 3; ++d) {
      const auto sh = static_cast<std::size_t>(sheets.sheet[3 * l + d]);
      double t = 0.5 * (p.xi[d] + 1.0);
      if (sheets.flip[3 * l + d]) t = 1.0 - t;
      t = std::min(std::max(t, 0.0), 1.0);
      tmin[sh] = std::min(tmin[sh], t);
      tmax[sh] = std::max(tmax[sh], t);
      const auto sg = static_cast<std::size_t>(p.segment);
      if (sg + 1 < at.size()) {
        const double ax = at[sg] + p.s * (at[sg + 1] - at[sg]);
        fit[sh][0] += 1.0;
        fit[sh][1] += ax;
        fit[sh][2] += t;
        fit[sh][3] += ax * ax;
        fit[sh][4] += ax * t;
      }
    }
  }
  std::vector<std::vector<double>> cuts(ns);
  constexpr int kSamples = 400;
  for (std::size_t sh = 0; sh < ns; ++sh) {
    const bool touched = tmax[sh] >= tmin[sh];
    const bool along = touched && cosmax[sh] > 0.70710678118654752;
    const double half = 0.5 * std::min(options.h_near, L[sh]) / L[sh];
    // Along the pile an end of its extent inside the layer is the head or the tip: fine there too.
    // Along the pile its extent in the layer is where its axis enters and leaves it (a line fitted to the
    // surface points' positions, taken to the pile's two ends), not the outermost surface points: a pile
    // that passes through the layer covers all of it, and only a head or a tip inside it is an end.
    if (along) {
      const auto& f = fit[sh];
      const double den = f[0] * f[3] - f[1] * f[1];
      if (den > 1e-12 * std::max(f[3] * f[0], 1e-300)) {
        const double beta = (f[0] * f[4] - f[1] * f[2]) / den, alpha = (f[2] - beta * f[1]) / f[0];
        const double e0 = alpha, e1 = alpha + beta * len;
        tmin[sh] = std::min(std::max(std::min(e0, e1), 0.0), 1.0);
        tmax[sh] = std::min(std::max(std::max(e0, e1), 0.0), 1.0);
      }
    }
    const bool end0 = along && tmin[sh] > 0.05, end1 = along && tmax[sh] < 0.95;
    const auto size = [&](double t) {
      double h;
      if (!touched) {
        h = options.h_near + options.growth * (d0[sh] + (d1[sh] - d0[sh]) * t);
      } else if (along && t >= tmin[sh] && t <= tmax[sh]) {
        double to_end = 1e300;
        if (end0) to_end = std::min(to_end, L[sh] * (t - tmin[sh]));
        if (end1) to_end = std::min(to_end, L[sh] * (tmax[sh] - t));
        h = std::min(options.h_along, options.h_near + options.growth * to_end);
      } else {
        h = options.h_near + options.growth * L[sh] * std::max({tmin[sh] - half - t, t - tmax[sh] - half, 0.0});
      }
      return std::min(h, L[sh]);
    };
    // Cuts that must be there (not in a twisted sheet, whose cuts are symmetric): across the pile, planes
    // through its axis and every R / m from it (m = ceil(R / h_near)), so the small nodes sit on the
    // pile's axis and at its radius whatever the size; along it, planes at its head and its tip.
    std::vector<double> anchors;
    if (touched && !sheets.twisted[sh]) {
      if (along) {
        if (end0) anchors.push_back(tmin[sh]);
        if (end1) anchors.push_back(tmax[sh]);
      } else {
        const double tc = 0.5 * (tmin[sh] + tmax[sh]);
        const double hb = pile_small_brick(radius, options.h_near);
        const int m = static_cast<int>(std::lround(radius / hb));
        const double dt = hb / L[sh];
        for (int k = -(m + 1); k <= m + 1; ++k) {
          const double t = tc + k * dt;
          if (t > 0.3 * dt && t < 1.0 - 0.3 * dt) anchors.push_back(t);
        }
      }
      std::sort(anchors.begin(), anchors.end());
    }
    anchors.insert(anchors.begin(), 0.0);
    anchors.push_back(1.0);
    // Between two of them: the number of pieces is the integral of thickness / size, the cuts at its
    // equal parts.
    auto& c = cuts[sh];
    c.assign(1, 0.0);
    for (std::size_t q = 0; q + 1 < anchors.size(); ++q) {
      const double t0 = anchors[q], t1 = anchors[q + 1];
      if (!(t1 - t0 > 1e-9)) continue;
      std::vector<double> F(kSamples + 1, 0.0);
      for (int i = 0; i < kSamples; ++i) {
        const double t = t0 + (t1 - t0) * (i + 0.5) / kSamples, tm = sheets.twisted[sh] ? 0.5 * (size(t) + size(1.0 - t)) : size(t);
        F[static_cast<std::size_t>(i) + 1] = F[static_cast<std::size_t>(i)] + (t1 - t0) * L[sh] / tm / kSamples;
      }
      const int n = std::max(1, static_cast<int>(std::ceil(F.back() - 1e-6)));
      std::size_t j = 0;
      for (int i = 1; i < n; ++i) {
        const double target = F.back() * i / n;
        while (F[j + 1] < target) ++j;
        c.push_back(t0 + (t1 - t0) * (static_cast<double>(j) + (target - F[j]) / (F[j + 1] - F[j])) / kSamples);
      }
      c.push_back(t1);
    }
    c.back() = 1.0;
    if (sheets.twisted[sh]) {
      const auto old = c;
      for (std::size_t i = 0; i < c.size(); ++i) c[i] = 0.5 * (old[i] + 1.0 - old[c.size() - 1 - i]);
      c.front() = 0.0;
      c.back() = 1.0;
    }
  }
  return cuts;
}

std::vector<std::vector<double>> merge_patch_cuts(const std::vector<std::vector<double>>& first,
                                                  const std::vector<std::vector<double>>& second, double min_gap) {
  if (first.size() != second.size() || !(min_gap >= 0.0)) throw io::ModelError("pile interface: two sets of cuts of different patches cannot be merged");
  std::vector<std::vector<double>> out(first.size());
  for (std::size_t s = 0; s < first.size(); ++s) {
    // (position, 0 for the first set and 1 for the second): at equal positions the first set comes first.
    std::vector<std::pair<double, int>> all;
    for (const double t : first[s]) all.emplace_back(t, 0);
    for (const double t : second[s]) all.emplace_back(t, 1);
    std::sort(all.begin(), all.end());
    std::vector<std::pair<double, int>> kept;
    for (const auto& c : all) {
      if (c.first <= 0.0 || c.first >= 1.0) continue;
      if (!kept.empty() && c.first - kept.back().first < min_gap) {
        if (c.second == 0 && kept.back().second == 1) kept.back() = c;  // the first set's cut replaces the second's
        continue;
      }
      if (c.first < min_gap || 1.0 - c.first < min_gap) continue;
      kept.push_back(c);
    }
    out[s].push_back(0.0);
    for (const auto& c : kept) out[s].push_back(c.first);
    out[s].push_back(1.0);
  }
  return out;
}

double pile_small_brick(double radius, double h_near) {
  if (!(radius > 0.0) || !(h_near > 0.0)) throw io::ModelError("pile interface: a pile's radius and its small bricks' size must be positive");
  return radius / std::max(1.0, std::ceil(radius / h_near - 1e-9));
}

std::vector<PileTiedNode> pile_tied_nodes(const std::vector<std::array<double, 3>>& x,
                                          const std::vector<Point3>& pile_nodes, double radius, double margin,
                                          const std::vector<char>* embedded_segments, double end_tolerance) {
  if (pile_nodes.size() < 2 || !(radius > 0.0) || !(margin >= 0.0))
    throw io::ModelError("pile interface: a pile needs two nodes or more and a positive radius");
  double e[3][3];
  pile_frame(pile_nodes.front(), pile_nodes.back(), e);
  const Point3& a = pile_nodes.front();
  std::vector<double> at(pile_nodes.size());  // each pile node's position along the axis
  for (std::size_t n = 0; n < pile_nodes.size(); ++n)
    at[n] = (pile_nodes[n][0] - a[0]) * e[0][0] + (pile_nodes[n][1] - a[1]) * e[0][1] + (pile_nodes[n][2] - a[2]) * e[0][2];
  for (std::size_t n = 0; n + 1 < at.size(); ++n)
    if (!(at[n + 1] > at[n])) throw io::ModelError("pile interface: the nodes of a pile must follow each other along its axis");
  const double tol = std::max(1e-9 * at.back(), end_tolerance);
  std::vector<PileTiedNode> out;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double d[3] = {x[i][0] - a[0], x[i][1] - a[1], x[i][2] - a[2]};
    double along = d[0] * e[0][0] + d[1] * e[0][1] + d[2] * e[0][2];
    if (along < -tol || along > at.back() + tol) continue;
    along = std::min(std::max(along, 0.0), at.back());
    PileTiedNode t;
    double r2 = 0.0;
    for (std::size_t k = 0; k < 3; ++k) {
      t.r[k] = d[k] - along * e[0][k];
      r2 += t.r[k] * t.r[k];
    }
    if (std::sqrt(r2) > radius + margin) continue;
    auto seg = static_cast<std::size_t>(std::upper_bound(at.begin(), at.end(), along) - at.begin());
    seg = std::min(std::max<std::size_t>(seg, 1), at.size() - 1) - 1;
    if (embedded_segments && !(seg < embedded_segments->size() && (*embedded_segments)[seg])) continue;
    t.node = static_cast<std::int32_t>(i);
    t.segment = static_cast<std::int32_t>(seg);
    t.s = (along - at[seg]) / (at[seg + 1] - at[seg]);
    out.push_back(t);
  }
  return out;
}

}  // namespace femorax::compile
