#pragma once

// Lines of beams for tests and benchmarks: n x n columns of n beams of 1 m each, 4 m apart, their feet fixed.

#include <array>
#include <cstdint>

#include "io/model.hpp"

namespace femorax::testing {

inline io::Model beam_columns(io::ElementType type, int n, const io::NDMaterial& section) {
  io::Model m;
  m.materials.push_back(section);
  io::ElementGroup g;
  g.id = "beams";
  g.type = type;
  g.material = section.tag;
  g.beam.transf = 1;  // PDelta
  g.beam.vecxz = {1.0, 0.0, 0.0};
  g.beam.points = type == io::ElementType::ForceBeamColumn ? 5 : 3;
  g.beam.density = 7.8;
  io::Tag node = 1, elem = 1;
  for (int i = 0; i < n; ++i)
    for (int j = 0; j < n; ++j)
      for (int k = 0; k <= n; ++k) {
        m.nodes.tags.push_back(node);
        m.nodes.ndf.push_back(6);
        m.nodes.coords.insert(m.nodes.coords.end(), {4.0 * i, 4.0 * j, 1.0 * k});
        if (k == 0) {
          for (int d = 1; d <= 6; ++d) m.fix.node.push_back(node), m.fix.dof.push_back(d);
        } else {
          g.tags.push_back(elem++);
          g.connectivity.insert(g.connectivity.end(), {node - 1, node});
        }
        ++node;
      }
  m.elements.push_back(g);
  return m;
}

}  // namespace femorax::testing
