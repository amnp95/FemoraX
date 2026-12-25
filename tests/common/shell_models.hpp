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

// The nodes first .. first + count - 1 held in all six DOFs.
inline void fix_nodes(io::Model& m, io::Tag first, int count) {
  for (io::Tag n = first; n < first + count; ++n)
    for (int d = 1; d <= 6; ++d) m.fix.node.push_back(n), m.fix.dof.push_back(d);
}

}  // namespace femorax::testing
