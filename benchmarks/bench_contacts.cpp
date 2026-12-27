// Contacts solved in the step (docs/design.md):
//   solved_contacts/<m>^2/{host,team,range}   one solve of five sweeps for a slab of m x m bricks that stands on a layer of
//                                          bricks of the same size, shifted against it: (m + 1)^2 contacts, each against a
//                                          tetrahedron of the layer, sharing the layer's nodes; host: one host thread (CPU
//                                          backends), team: one team of threads in one launch, range: a launch a part. For m = n / 6,
//                                          n and 4 n. Traffic: the contacts' terms and forces and the equations' entries, once a
//                                          sweep.

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

#include "compile/batches.hpp"
#include "exec/runtime.hpp"
#include "exec/solved_contacts.hpp"
#include "harness.hpp"

namespace femorax::bench {

namespace {

using exec::SolvedContacts;

io::Model slab_on_layer(int m) {
  io::Model out;
  out.materials.push_back({1, io::ElasticIsotropicData{3.0e7, 0.2, 2.5}, {}});
  out.materials.push_back({2, io::ElasticIsotropicData{5.0e4, 0.3, 1.9}, {}});
  out.materials.push_back({3, io::NoMaterialData{}, {}});
  const auto n1 = static_cast<io::Tag>(m + 1);
  io::Tag next = 1;
  for (const int body : {0, 1}) {  // the layer, then the slab
    const double shift = body == 0 ? 0.0 : 1.0, z0 = body == 0 ? -1.0 : 0.0;
    io::ElementGroup g;
    g.id = body == 0 ? "layer" : "slab", g.type = io::ElementType::StdBrick, g.material = 2 - body, g.lumped = true;
    const auto first = static_cast<io::Tag>(out.nodes.tags.size()) + 1;
    for (int k = 0; k < 2; ++k)
      for (int j = 0; j <= m; ++j)
        for (int i = 0; i <= m; ++i) {
          out.nodes.tags.push_back(static_cast<io::Tag>(out.nodes.tags.size()) + 1);
          out.nodes.ndf.push_back(3);
          // The slab a little smaller, so that every node of it stands on the layer.
          const double f = body == 0 ? 1.0 : 1.0 - 0.6 / m;
          out.nodes.coords.insert(out.nodes.coords.end(), {f * i + 0.31 * shift, f * j + 0.17 * shift, z0 + k});
        }
    for (io::Tag j = 0; j < m; ++j)
      for (io::Tag i = 0; i < m; ++i) {
        const io::Tag a = first + j * n1 + i, up = n1 * n1;
        g.tags.push_back(next++);
        g.connectivity.insert(g.connectivity.end(), {a, a + 1, a + n1 + 1, a + n1, a + up, a + up + 1, a + up + n1 + 1, a + up + n1});
      }
    out.elements.push_back(g);
  }
  io::ElementGroup c;
  c.id = "contacts", c.type = io::ElementType::EmbeddedNodeContact, c.material = 3;
  c.contact.solved = true, c.contact.mu = 0.5, c.contact.orients = {{0.0, 0.0, 1.0}};
  for (io::Tag n = 2 * n1 * n1 + 1; n <= 3 * n1 * n1; ++n) {
    const double x = out.nodes.coords[static_cast<std::size_t>(3 * (n - 1))], y = out.nodes.coords[static_cast<std::size_t>(3 * (n - 1) + 1)];
    const auto i = std::min<io::Tag>(static_cast<io::Tag>(x), m - 1), j = std::min<io::Tag>(static_cast<io::Tag>(y), m - 1);
    const io::Tag a = n1 * n1 + 1 + j * n1 + i;  // the brick's corner on the layer's top
    const bool lower = x - static_cast<double>(i) > y - static_cast<double>(j);
    c.tags.push_back(next++);
    c.connectivity.insert(c.connectivity.end(), {n, a, lower ? a + 1 : a + n1 + 1, lower ? a + n1 + 1 : a + n1, a - n1 * n1});
    c.contact.orient_of.push_back(0);
  }
  out.elements.push_back(c);
  for (io::Tag n = 1; n <= n1 * n1; ++n)
    for (int d = 1; d <= 3; ++d) out.fix.node.push_back(n), out.fix.dof.push_back(d);
  return out;
}

struct Case {
  compile::Compiled compiled;
  std::unique_ptr<SolvedContacts> contacts;
  SolvedContacts::Vec u, vh, a, v_rec;
};

void register_solved(Registry& registry, const Options& options) {
  if (!may_match("solved_contacts/", options.filter)) return;
  constexpr double g = 9.81, dt = 1e-4;
  for (const int m : {std::max(2, options.side() / 6), options.side(), 4 * options.side()}) {
    compile::CompileOptions co;
    co.renumbering = compile::Renumbering::RCM;
    co.simd_width = simd_width();
    const auto model = slab_on_layer(m);
    const auto shared = std::make_shared<compile::Compiled>(compile::compile_model(model, co));
    const auto neq = static_cast<std::size_t>(shared->dofs.num_equations);
    for (const auto& [way, name] : {std::pair{SolvedContacts::Way::Host, "host"}, std::pair{SolvedContacts::Way::Team, "team"},
                                    std::pair{SolvedContacts::Way::Range, "range"}}) {
      if (way == SolvedContacts::Way::Host && simd_width() > 1) continue;
      auto c = std::make_shared<Case>();
      c->compiled = *shared;
      c->contacts = std::make_unique<SolvedContacts>(c->compiled.contacts);
      c->contacts->set_way(way);
      c->contacts->set_sweeps(0.0, 5);
      c->contacts->prepare(c->compiled, c->compiled.lumped_mass, nullptr);
      c->u = SolvedContacts::Vec("u", neq), c->vh = SolvedContacts::Vec("vh", neq), c->a = SolvedContacts::Vec("a", neq), c->v_rec = SolvedContacts::Vec("v", neq);
      // The slab's weight, and pushes along it that slide some of its nodes.
      const auto h = Kokkos::create_mirror_view(c->a);
      const auto& d = c->compiled.dofs;
      for (std::int32_t i = 0; i < d.num_nodes(); ++i)
        for (int k = 0; k < 3; ++k)
          if (const auto q = d.equation(i, k); q >= 0 && d.node_tag[static_cast<std::size_t>(i)] > 2 * (m + 1) * (m + 1))
            h(static_cast<std::size_t>(q)) = k == 2 ? -g : 0.8 * g * std::sin(0.37 * static_cast<double>(q));
      Kokkos::deep_copy(c->a, h);
      const std::int64_t n = c->compiled.contacts.count(), terms = static_cast<std::int64_t>(c->compiled.contacts.eq.size());
      registry.add({.name = "solved_contacts/" + std::to_string(m) + "^2/" + name,
                    .unit = "call",
                    .bytes = 5 * (terms * (3 * 8 + 4 + 8) + n * 13 * 8 + terms * (3 * 8 + 4 + 3 * 8)),
                    .items = n,
                    .run = [c] { c->contacts->solve(c->u, c->vh, c->a, &c->v_rec, dt, dt); },
                    .gated = way == SolvedContacts::Way::Team,
                    .bound = "compute"});
    }
  }
}

}  // namespace

void register_contacts(Registry& registry, const Options&) { registry.add_group(register_solved); }

}  // namespace femorax::bench
