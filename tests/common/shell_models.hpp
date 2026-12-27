#pragma once

// Surfaces of shells for the tests and the benchmarks (docs/design.md, "Shells").

#include <array>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <random>

#include "io/model.hpp"

namespace femorax::testing {

// n x m cells over (s, t) in [0, 1]^2 at x = map(s, t), nodes 1, 2, ... row by row; the inner nodes moved by up to `distort`
// of a cell. The rows of cells below m / 2 take section 1, the others section 2.
inline io::Model shell_surface(io::ElementType type, int n, int m,
                               const std::function<std::array<double, 3>(double, double)>& map, double distort,
                               const io::ElasticShellSectionData& lower, const io::ElasticShellSectionData& upper) {
  io::Model out;
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> move(-distort, distort);
  for (int j = 0; j <= m; ++j)
    for (int i = 0; i <= n; ++i) {
      const bool inner = i > 0 && j > 0 && i < n && j < m;
      const double ds = move(rng), dt = move(rng);
      const auto x = map((i + (inner ? ds : 0.0)) / n, (j + (inner ? dt : 0.0)) / m);
      out.nodes.tags.push_back(static_cast<io::Tag>(out.nodes.tags.size()) + 1);
      out.nodes.ndf.push_back(6);
      out.nodes.coords.insert(out.nodes.coords.end(), x.begin(), x.end());
    }
  out.materials.push_back({1, lower, {}});
  out.materials.push_back({2, upper, {}});
  io::Tag tag = 1;
  for (const int half : {0, 1}) {
    io::ElementGroup g;
    g.id = half == 0 ? "lower" : "upper";
    g.type = type;
    g.material = half + 1;
    for (int j = half * (m / 2); j < (half == 0 ? m / 2 : m); ++j)
      for (int i = 0; i < n; ++i) {
        const io::Tag a = j * (n + 1) + i + 1, b = a + 1, d = a + n + 1, c = d + 1;
        auto add = [&](std::initializer_list<io::Tag> nodes) {
          g.tags.push_back(tag++);
          g.connectivity.insert(g.connectivity.end(), nodes);
        };
        if (type == io::ElementType::FourNodeShell) add({a, b, c, d});
        else if ((i + j) % 2 == 0) add({a, b, c}), add({a, c, d});  // the diagonals alternate
        else add({a, b, d}), add({b, c, d});
      }
    out.elements.push_back(g);
  }
  return out;
}

// 0.2 m of concrete (30 MPa; kN, m, t) in eight layers with a mesh of bars near each face.
inline io::LayeredShellSectionData reinforced_concrete() {
  io::PlasticDamageConcreteData c;
  c.E = 3.0e7, c.nu = 0.2, c.rho = 2.4;
  c.tension = {{1.0e-4, 5.0e-4, 3.0e-3}, {3000.0, 900.0, 30.0}, {0.0, 0.7, 0.99}};
  c.compression = {{5.0e-4, 2.0e-3, 1.0e-2}, {15000.0, 30000.0, 6000.0}, {0.0, 0.1, 0.8}};
  c.lch_ref = 0.2;
  const io::UniaxialData steel{1, {4.0e5, 2.0e8, 0.01, 0.0, 55.0, 0.0, 55.0}};  // Steel01
  io::LayeredShellSectionData s;
  s.materials = {c, io::BarLayerData{steel, 0.0, 7.8}, io::BarLayerData{steel, 90.0, 7.8}};
  s.thickness = {0.025, 5e-4, 5e-4, 0.025, 0.025, 0.025, 0.025, 0.025, 0.025, 5e-4, 5e-4, 0.025};
  s.material = {0, 1, 2, 0, 0, 0, 0, 0, 0, 2, 1, 0};
  return s;
}

// A 40 mm steel plate in eight layers that yields at 350 MPa.
inline io::LayeredShellSectionData steel_plate() {
  io::LayeredShellSectionData s;
  s.materials = {io::PlasticSteelData{2.0e8, 0.3, 7.85, 3.5e5, 1.0e6, 1.0e6}};
  s.thickness.assign(8, 0.005);
  s.material.assign(8, 0);
  return s;
}

// The nodes first .. first + count - 1 held in all six DOFs.
inline void fix_nodes(io::Model& m, io::Tag first, int count) {
  for (io::Tag n = first; n < first + count; ++n)
    for (int d = 1; d <= 6; ++d) m.fix.node.push_back(n), m.fix.dof.push_back(d);
}

}  // namespace femorax::testing
