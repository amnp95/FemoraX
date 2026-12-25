#pragma once

// Synthetic models built in memory, the way Femora builds a layered soil column: a grid of
// stdBrick (or SSPbrick) elements, two materials (lower and upper half), body force, fixed base, laminar
// boundary as equalDOF stars at each elevation above the base (side nodes tied to the first
// one in DOFs 1 2 3), one Rayleigh region over everything and a second over the top layer
// (later region wins, as in OpenSees). With a tetrahedron as its element each brick is cut into six (Kuhn's, whose
// faces meet across bricks), the 10-node one's edge nodes in the middle of their edges. Used by tests and benchmarks.

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <string>

#include "io/model.hpp"

namespace femorax::testing {

struct ColumnSpec {
  int nx = 2, ny = 2, nz = 8;
  double dx = 1.0, dy = 1.0, dz = 0.5;
  bool lumped = true;  // stdBrick's and the tetrahedra's mass; SSPbrick always lumps
  bool damping = true;
  io::ElementType element = io::ElementType::StdBrick;
  double distortion = 0.0;  // every node moved by up to this share of the brick's sides: no two bricks alike
};

inline io::Model soil_column(const ColumnSpec& s) {
  io::Model m;
  const bool tets = io::is_tetrahedron(s.element);
  const int per_brick = tets ? 6 : 1;
  const int NX = s.nx + 1, NY = s.ny + 1, NZ = s.nz + 1;
  auto tag = [&](int i, int j, int k) { return 1 + i + NX * (j + NY * k); };
  std::uint32_t random = 1;
  const auto moved = [&](double x, double side) {  // a linear congruential generator: the same mesh on every machine
    if (s.distortion == 0.0) return x;
    random = random * 1664525u + 1013904223u;
    return x + s.distortion * side * (static_cast<double>(random >> 8) / 8388608.0 - 1.0);
  };
  for (int k = 0; k < NZ; ++k)
    for (int j = 0; j < NY; ++j)
      for (int i = 0; i < NX; ++i) {
        m.nodes.tags.push_back(tag(i, j, k));
        m.nodes.ndf.push_back(3);
        m.nodes.coords.insert(m.nodes.coords.end(),
                              {moved(i * s.dx, s.dx), moved(j * s.dy, s.dy), moved(-s.nz * s.dz + k * s.dz, s.dz)});
      }
  m.materials.push_back({1, io::ElasticIsotropicData{377000.0, 0.3, 2.0285}, {}});
  m.materials.push_back({2, io::ElasticIsotropicData{109200.0, 0.3, 2.0183}, {}});
  // The edge nodes of 10-node tetrahedra, by twice their grid position; tags after the corners'.
  std::map<std::array<int, 3>, std::int32_t> edge_nodes;
  const auto edge_node = [&](const std::array<int, 3>& a, const std::array<int, 3>& b) {
    const std::array<int, 3> at = {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
    const auto [it, added] = edge_nodes.emplace(at, static_cast<std::int32_t>(m.nodes.tags.size()) + 1);
    if (added) {
      const auto ia = static_cast<std::size_t>(tag(a[0], a[1], a[2]) - 1), ib = static_cast<std::size_t>(tag(b[0], b[1], b[2]) - 1);
      m.nodes.tags.push_back(it->second);
      m.nodes.ndf.push_back(3);
      for (std::size_t d = 0; d < 3; ++d) m.nodes.coords.push_back(0.5 * (m.nodes.coords[3 * ia + d] + m.nodes.coords[3 * ib + d]));
    }
    return it->second;
  };
  // The six tetrahedra of the brick at (i, j, k): from its lowest corner along the axes in each order.
  const auto add_tetrahedra = [&](io::ElementGroup& g, int i, int j, int k, int& etag) {
    const int orders[6][3] = {{0, 1, 2}, {1, 2, 0}, {2, 0, 1}, {0, 2, 1}, {2, 1, 0}, {1, 0, 2}};
    for (int t = 0; t < 6; ++t) {
      std::array<std::array<int, 3>, 4> v;
      v[0] = {i, j, k};
      for (std::size_t a = 0; a < 3; ++a) {
        v[a + 1] = v[a];
        ++v[a + 1][static_cast<std::size_t>(orders[t][a])];
      }
      if (t >= 3) std::swap(v[1], v[2]);  // an odd order: the other way round
      g.tags.push_back(etag++);
      for (const auto& c : v) g.connectivity.push_back(tag(c[0], c[1], c[2]));
      if (s.element == io::ElementType::TenNodeTetrahedron) {
        const std::size_t edges[6][2] = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {2, 3}, {1, 3}};
        for (const auto& e : edges) g.connectivity.push_back(edge_node(v[e[0]], v[e[1]]));
      }
    }
  };
  int etag = 1;
  for (int layer = 0; layer < 2; ++layer) {
    io::ElementGroup g;
    g.id = std::to_string(layer);
    g.type = s.element;
    g.material = layer + 1;
    g.lumped = s.lumped || s.element == io::ElementType::SSPbrick;
    g.body_force = {0.0, 0.0, layer == 0 ? -19.9 : -19.8};
    const int k0 = layer == 0 ? 0 : s.nz / 2, k1 = layer == 0 ? s.nz / 2 : s.nz;
    for (int k = k0; k < k1; ++k)
      for (int j = 0; j < s.ny; ++j)
        for (int i = 0; i < s.nx; ++i) {
          if (tets) {
            add_tetrahedra(g, i, j, k, etag);
            continue;
          }
          g.tags.push_back(etag++);
          for (int c : {tag(i, j, k), tag(i + 1, j, k), tag(i + 1, j + 1, k), tag(i, j + 1, k),
                        tag(i, j, k + 1), tag(i + 1, j, k + 1), tag(i + 1, j + 1, k + 1),
                        tag(i, j + 1, k + 1)})
            g.connectivity.push_back(c);
        }
    m.elements.push_back(g);
  }
  for (int j = 0; j < NY; ++j)
    for (int i = 0; i < NX; ++i)
      for (int d = 1; d <= 3; ++d) {
        m.fix.node.push_back(tag(i, j, 0));
        m.fix.dof.push_back(d);
      }
  for (int k = 1; k < NZ; ++k) {
    int master = -1;
    for (int j = 0; j < NY; ++j)
      for (int i = 0; i < NX; ++i) {
        if (!(i == 0 || i == s.nx || j == 0 || j == s.ny)) continue;
        if (master < 0) {
          master = tag(i, j, k);
          continue;
        }
        for (int d = 1; d <= 3; ++d) {
          m.equal_dof.retained.push_back(master);
          m.equal_dof.constrained.push_back(tag(i, j, k));
          m.equal_dof.dof.push_back(d);
        }
      }
  }
  // The edge nodes on the base are fixed, those on the sides tied to the first one of their elevation (between the
  // corners' elevations: to each other).
  std::map<int, std::int32_t> masters;
  for (const auto& [at, node] : edge_nodes) {
    const bool side = at[0] == 0 || at[0] == 2 * s.nx || at[1] == 0 || at[1] == 2 * s.ny;
    if (at[2] != 0 && !side) continue;
    const auto [it, first] = masters.emplace(at[2], at[2] % 2 == 0 ? tag(0, 0, at[2] / 2) : node);
    for (int d = 1; d <= 3; ++d) {
      if (at[2] == 0) {
        m.fix.node.push_back(node);
        m.fix.dof.push_back(d);
      } else if (it->second != node) {
        m.equal_dof.retained.push_back(it->second);
        m.equal_dof.constrained.push_back(node);
        m.equal_dof.dof.push_back(d);
      }
    }
  }
  if (s.damping) {
    io::RayleighRegion all, top;
    all.id = "000000";
    all.alphaM = 0.6;
    all.betaK = 5.8e-4;
    for (int e = 1; e < etag; ++e) all.elements.push_back(e);
    top.id = "000001";
    top.alphaM = 0.9;
    top.betaK = 3e-4;
    top.betaKinit = 1e-4;
    for (int e = etag - s.nx * s.ny * per_brick; e < etag; ++e) top.elements.push_back(e);
    m.rayleigh = {all, top};
  }
  return m;
}

}  // namespace femorax::testing
