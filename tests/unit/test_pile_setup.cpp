// The pile-soil interface's setup, step 8b (compile/pile_setup.hpp; docs/design.md, "Embedded piles"):
// a model with soil bricks and a pile of beam elements becomes the same model with a virtual node per
// pile node whose six values are the soil's mean motion there.
//   - one virtual node per pile node, its six DOFs weighted sums of the soil's (or fixed above the
//     ground); the DOF numbering gives them constraint slots;
//   - a rigid motion of the soil gives every embedded shadow that translation and rotation;
//   - the pile is found from its elements in any order, from its head; a branching pile is refused.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <map>
#include <vector>

#include "compile/dof_numbering.hpp"
#include "compile/pile_setup.hpp"

#include "io/h5.hpp"

namespace {

using femorax::io::Model;

// A 3 x 3 x 5 grid of 1 m stdBricks (tags 1..), and a pile of beam elements at (1.45, 1.55) from z = top
// down to z = 2 in 0.5 m segments (node tags from 1000, element tags from 500, listed out of order).
Model model_with_pile(double top) {
  Model m;
  const int nx = 3, ny = 3, nz = 5;
  const auto id = [&](int i, int j, int k) { return 1 + (i * (ny + 1) + j) * (nz + 1) + k; };
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny; ++j)
      for (int k = 0; k <= nz; ++k) {
        m.nodes.tags.push_back(id(i, j, k));
        m.nodes.ndf.push_back(3);
        m.nodes.coords.insert(m.nodes.coords.end(), {1.0 * i, 1.0 * j, 1.0 * k});
      }
  m.materials.push_back({1, femorax::io::ElasticIsotropicData{30e3, 0.3, 2.0}, {}});
  femorax::io::ElementGroup soil;
  soil.id = "soil";
  soil.type = femorax::io::ElementType::StdBrick;
  soil.material = 1;
  soil.lumped = true;
  int tag = 1;
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k) {
        soil.tags.push_back(tag++);
        soil.connectivity.insert(soil.connectivity.end(), {id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k), id(i, j, k + 1), id(i + 1, j, k + 1),
                                                           id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)});
      }
  m.elements.push_back(soil);
  const int segments = static_cast<int>(std::lround((top - 2.0) / 0.5));
  for (int a = 0; a <= segments; ++a) {
    m.nodes.tags.push_back(1000 + a);
    m.nodes.ndf.push_back(6);
    m.nodes.coords.insert(m.nodes.coords.end(), {1.45, 1.55, top - 0.5 * a});
  }
  femorax::io::ElementGroup beam;
  beam.id = "pile";
  beam.type = femorax::io::ElementType::DispBeamColumn;
  femorax::io::PileInterface face;
  face.radius = 0.3;
  for (int s = segments - 1; s >= 0; --s) {  // out of order, and each element from its lower node
    beam.tags.push_back(500 + s);
    beam.connectivity.insert(beam.connectivity.end(), {1000 + s + 1, 1000 + s});
    face.elements.push_back(500 + s);
  }
  m.elements.push_back(beam);
  m.pile_interfaces.push_back(face);
  return m;
}

TEST(PileSetup, EveryPileNodeGetsAShadowOfTheSoilsMeanMotion) {
  Model m = model_with_pile(5.0);
  const std::size_t before = m.nodes.tags.size();
  const auto piles = femorax::compile::add_pile_shadows(m);
  ASSERT_EQ(piles.size(), 1u);
  const auto& pile = piles[0];
  ASSERT_EQ(pile.nodes.size(), 7u);
  for (std::size_t a = 0; a < 7; ++a) EXPECT_EQ(pile.nodes[a], 1000 + static_cast<int>(a));  // from the head
  EXPECT_EQ(m.nodes.tags.size(), before + 7);
  EXPECT_EQ(m.weighted_dofs.size(), 42u);
  const auto n = femorax::compile::number_dofs(m, femorax::compile::file_order(m));
  EXPECT_EQ(n.num_constrained(), 42);
  // A small rigid motion of the soil, u = a + W x X: the shadows' weighted sums give a + W x x_a and W.
  const std::array<double, 3> t{0.013, -0.007, 0.004}, W{0.002, -0.003, 0.0015};
  std::map<std::int32_t, std::array<double, 3>> u;
  for (std::size_t i = 0; i < before; ++i) {
    if (m.nodes.ndf[i] != 3) continue;
    const double* X = &m.nodes.coords[3 * i];
    u[m.nodes.tags[i]] = {t[0] + W[1] * X[2] - W[2] * X[1], t[1] + W[2] * X[0] - W[0] * X[2], t[2] + W[0] * X[1] - W[1] * X[0]};
  }
  for (const auto& w : m.weighted_dofs) {
    double v = 0.0;
    for (const auto& term : w.terms) v += term.weight * u.at(term.node)[static_cast<std::size_t>(term.dof)];
    const auto a = static_cast<std::size_t>(w.node - pile.shadows[0]);
    const auto& x = pile.x[a];
    const double expect[6] = {t[0] + W[1] * x[2] - W[2] * x[1], t[1] + W[2] * x[0] - W[0] * x[2], t[2] + W[0] * x[1] - W[1] * x[0], W[0], W[1], W[2]};
    EXPECT_NEAR(v, expect[w.dof], 2e-14) << "pile node " << a << " dof " << w.dof;
  }
}

TEST(PileSetup, AFreeLengthAndTheRefusals) {
  Model m = model_with_pile(6.0);  // 1 m above the ground surface (z = 5)
  const auto piles = femorax::compile::add_pile_shadows(m);
  ASSERT_EQ(piles.size(), 1u);
  EXPECT_EQ(piles[0].embedded, (std::vector<char>{0, 0, 1, 1, 1, 1, 1, 1}));
  EXPECT_EQ(m.weighted_dofs.size(), 42u);  // the 7 nodes from the ground surface down
  EXPECT_EQ(m.fix.node.size(), 12u);       // the two above it: fixed shadows
  EXPECT_NO_THROW(femorax::compile::number_dofs(m, femorax::compile::file_order(m)));
  // A branching pile, an element that is not a beam, a radius of zero.
  Model bad = model_with_pile(5.0);
  bad.nodes.tags.push_back(2000);
  bad.nodes.ndf.push_back(6);
  bad.nodes.coords.insert(bad.nodes.coords.end(), {2.0, 1.55, 4.0});
  bad.elements[1].tags.push_back(600);
  bad.elements[1].connectivity.insert(bad.elements[1].connectivity.end(), {1002, 2000});
  bad.pile_interfaces[0].elements.push_back(600);
  EXPECT_THROW(femorax::compile::add_pile_shadows(bad), femorax::io::ModelError);
  bad = model_with_pile(5.0);
  bad.pile_interfaces[0].elements.push_back(1);
  EXPECT_THROW(femorax::compile::add_pile_shadows(bad), femorax::io::ModelError);
  bad = model_with_pile(5.0);
  bad.pile_interfaces[0].radius = 0.0;
  EXPECT_THROW(femorax::compile::add_pile_shadows(bad), femorax::io::ModelError);
}

}  // namespace
