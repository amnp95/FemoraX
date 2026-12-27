// Shells with a layered section (concrete, bars, elastic layers) through the real kernels and whole runs (docs/design.md,
// "Shells", step 6): a curved, distorted panel, reinforced concrete below and elastic plates with bars above (both size
// classes), taken into cracking and back: the force in every kernel variant and the recorded section forces against the
// elements' own functions on the host, the implicit operator against their damping forces, an explicit and a Newmark run
// against host recurrences; the concretes' laws fitted to every element's size; what is refused.

#include "compile/batches.hpp"
#include "compile/concrete_laws.hpp"
#include "exec/force_settings.hpp"
#include "exec/internal_force.hpp"
#include "exec/runtime.hpp"
#include "io/support.hpp"
#include "physics/elements/four_node_shell.hpp"
#include "physics/elements/three_node_shell.hpp"
#include "physics/sections/layered_shell_section.hpp"
#include "shell_host.hpp"

#include <Eigen/Dense>
#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace femorax;
using namespace femorax::testing;

// Both panels: concrete with bars and elastic plates, or steel plates that yield.
struct Panel {
  ElementType type;
  bool steel;
  std::string name() const { return std::string(io::to_string(type)) + (steel ? ", steel" : ""); }
  Model model(int n = 3, int m = 4) const { return steel ? steel_panel(type, n, m) : layered_panel(type, n, m); }
};
std::vector<Panel> panels() {
  std::vector<Panel> out;
  for (const auto type : kShells) out.push_back({type, false}), out.push_back({type, true});
  return out;
}

// Shells with stiffness damping run a kernel of their own (element_kernels.hpp, kMassDampingOnly). Without it the layouts take turns
// between two commits, each time from the history the last one left, whose order in memory follows the layout.
TEST(LayeredShellKernels, ForceAndSectionForcesFollowTheElements) {
  const bool gpu = simd_width() > 1;
  for (const bool stiffness_damping : {false, true})
    for (const auto& which_panel : panels()) {
      const std::string name = which_panel.name() + (stiffness_damping ? ", stiffness damping" : "");
      SCOPED_TRACE(name);
      Model m = which_panel.model();
      if (stiffness_damping) damp(m, 0.4, 1e-3, 5e-4, 2e-4);
      else damp(m, 0.4, 0.0, 0.0, 0.0);
      const auto c = compiled(m, true);
      ASSERT_EQ(c.batches.size(), 2u);
      double worst = 0.0, layouts = 0.0, softened = 0.0;
      for (const auto cache : {exec::GeometryCache::On, exec::GeometryCache::Off}) {
        exec::InternalForce force(c, cache);
        Host host_model(c), fresh(c);
        const auto v = wave(host_model.equations(), 1e-2, 0.59);
        Kokkos::deep_copy(force.v, device(v));
        for (const double amplitude : kPath) {
          const auto u = displacement(host_model.equations(), amplitude);
          const auto want = host_model.force(u, v);
          Kokkos::deep_copy(force.u, device(u));
          Vector base[2];  // gather and colored add the same terms in different (fixed) orders
          for (auto s : exec::all_variants(force))
            for (const auto fibers : {exec::FiberLayout::Flat, exec::FiberLayout::Lanes}) {
              s.fibers = fibers;
              force.compute(s);
              const auto f = host(force.f);
              worst = std::max(worst, difference(f, want));
              if (!s.deterministic()) continue;
              auto& first = base[s.scatter == exec::Scatter::Colored];
              if (first.empty()) first = f;
              layouts = std::max(layouts, difference(f, first));
            }
          softened = std::max(softened, difference(host_model.force(u, v, false), fresh.force(u, v, false)));
          force.commit_state();
          host_model.commit();
        }
        // The recorder's section forces, of the committed state.
        std::vector<io::Tag> tags;
        for (const auto& g : m.elements) tags.insert(tags.end(), g.tags.begin(), g.tags.end());
        const exec::Vec out("out", tags.size() * 8);
        force.element_output(force.select_elements(tags), 4, out, 0);
        Vector rows(tags.size() * 8, 0.0);
        const auto u = displacement(host_model.equations(), kPath[std::size(kPath) - 1]);
        host_model.each([&](const auto& el) {
          using E = typename std::decay_t<decltype(el)>::Type;
          if constexpr (E::NNODE > 2) {
            double ue[E::NDOF], s[E::NGP][8];
            el.gather(u, ue);
            E::section_forces(el.p, el.xe, ue, el.committed, s);
            const auto row = static_cast<std::size_t>(std::find(tags.begin(), tags.end(), el.b.tag[el.e]) - tags.begin());
            for (std::size_t i = 0; i < 8; ++i)
              for (int g = 0; g < E::NGP; ++g) rows[8 * row + i] += s[g][i] / E::NGP;
          }
        });
        EXPECT_LE(difference(host(out), rows), gpu ? 1e-8 : 1e-13);
      }
      std::printf("[ %s: the kernels within %.1e of the elements' own forces, the layouts within %.1e of each other; the "
                  "committed steps change the force by %.2f of its peak ]\n", name.c_str(), worst, layouts, softened);
      EXPECT_LE(worst, gpu ? 1e-8 : 1e-12);
      EXPECT_LE(layouts, gpu ? 1e-8 : 0.0);
      EXPECT_GT(softened, 0.05);
    }
}

TEST(LayeredShellKernels, OperatorAppliesTheStoredStiffnesses) {
  for (const auto& which_panel : panels()) {
    SCOPED_TRACE(which_panel.name());
    Model m = which_panel.model(2, 2);
    damp(m, 0.3, 1e-3, 5e-4, 2e-4);
    const auto c = compiled(m);
    Host host_model(c);
    const auto n = host_model.equations();
    const auto x = wave(n, 1.0, 0.53);
    const Eigen::Map<const Eigen::VectorXd> ex(x.data(), static_cast<Eigen::Index>(n));
    double worst = 0.0;
    exec::InternalForce kept(c, exec::GeometryCache::On), recomputed(c, exec::GeometryCache::Off);
    for (const double amplitude : kPath) {
      const auto u = displacement(n, amplitude);
      const auto A = host_model.matrices(u);
      const Eigen::MatrixXd current = host_model.tangent(u);
      const exec::Vec du = device(u), dx = device(x), dy("y", n);
      for (exec::InternalForce* which : {&kept, &recomputed}) {
        exec::InternalForce& force = *which;
        EXPECT_EQ(force.tangent_symmetry(), TangentSymmetry::General);
        const exec::OperatorSettings s = force.resolve(exec::OperatorSettings{});
        EXPECT_EQ(s.tangent, exec::TangentSource::Stored);
        if (!force.has_stored_tangents()) force.enable_stored_tangents();
        force.store_tangents(du, s);
        for (const bool initial : {false, true}) {
          OperatorCoefficients k;
          k.stiffness = 1.3, k.damping = 0.7, k.mass = 2.1e4, k.initial = initial;
          Eigen::MatrixXd want = k.stiffness * (initial ? A.initial : current) + k.damping * A.damping;
          for (std::size_t i = 0; i < n; ++i) want(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i)) += k.mass * A.mass[i];
          const Eigen::VectorXd y = want * ex, diagonal = want.diagonal();
          force.apply_operator(k, s, du, dx, dy);
          worst = std::max(worst, difference(host(dy), Vector(y.data(), y.data() + n)));
          force.operator_diagonal(k, s, du, dy);
          worst = std::max(worst, difference(host(dy), Vector(diagonal.data(), diagonal.data() + n)));
        }
        Kokkos::deep_copy(force.u, du);
        force.compute(exec::default_force_settings());
        force.commit_state();
      }
      host_model.force(u, x, false);
      host_model.commit();
    }
    std::printf("[ %s: the operator and its diagonal within %.1e ]\n", which_panel.name().c_str(), worst);
    EXPECT_LE(worst, simd_width() > 1 ? 1e-7 : 1e-9);  // the reference takes the damping matrices as differences of forces
  }
}

// The panel shaken through its base until its concrete cracks: the runs against recurrences with the elements' own forces and
// tangents.
TEST(LayeredShellKernels, RunsFollowTheHostRecurrences) {
  for (const auto& which_panel : panels())
    for (const auto kind : {Kind::Explicit, Kind::Newmark}) {
      const bool ex = kind == Kind::Explicit;
      const auto name = which_panel.name() + (ex ? ", CentralDifference" : ", Newmark");
      SCOPED_TRACE(name);
      const auto r = run_against_host(which_panel.model(2, 2), kind, 3.0, (ex ? 150.0 : 80.0) * (which_panel.steel ? 2.0 : 1.0), ex ? 400 : 20);
      std::printf("[ %s: within %.1e of the host recurrence's peak %.2e; the history changes the force by %.2f ]\n", name.c_str(),
                  r.error / r.peak, r.peak, r.history);
      EXPECT_GT(r.history, 0.05);
      EXPECT_LE(r.error, 1e-7 * r.peak);
    }
}

// Every element's concrete has the laws of its own size; elements of one size share a parameter set, and a concrete that belongs
// to no size has one set.
TEST(LayeredShellKernels, ConcreteIsFittedToEveryElementsSize) {
  for (const auto type : kShells) {
    SCOPED_TRACE(io::to_string(type));
    // Four columns of cells of two widths, all of one height.
    const auto map = [](double s, double t) { return std::array<double, 3>{s < 0.5 ? 0.4 * s : 0.2 + (s - 0.5), 4.0 * t, 0.0}; };
    Model m = shell_surface(type, 4, 6, map, 0.0, {}, {});
    fix_nodes(m, 1, 5);
    auto section = reinforced_concrete();
    m.materials[0].data = section;
    m.materials[1].data = bars_and_plates();
    auto c = compiled(m);
    Host sized(c);
    std::set<double> sizes;
    const auto& concrete = std::get<io::PlasticDamageConcreteData>(section.materials[0]);
    sized.each([&](const auto& el) {
      using E = typename std::decay_t<decltype(el)>::Type;
      if constexpr (requires { el.p.mat.concretes; }) {
        if (el.b.params[0].material != 0) return;
        const double size = E::crack_band(el.xe);
        sizes.insert(std::round(size * 1e6));
        const auto want =
            compile::concrete_law(concrete.E, {concrete.tension.strain, concrete.tension.stress, concrete.tension.damage}, size, 0.2);
        const auto& got = el.p.mat.concretes[0].tension;
        ASSERT_EQ(got.n, want.n);
        for (int i = 0; i < got.n; ++i) EXPECT_NEAR(got.x[i], want.x[i], 1e-8 * want.x[got.n - 1]);
      }
    });
    EXPECT_EQ(sizes.size(), 2u);
    for (const auto& b : c.batches) EXPECT_EQ(b.params.size(), b.params[0].material == 0 ? 2u : 1u);
    std::get<io::PlasticDamageConcreteData>(section.materials[0]).lch_ref = 0.0;
    m.materials[0].data = section;
    c = compiled(m);
    for (const auto& b : c.batches) EXPECT_EQ(b.params.size(), 1u);
  }
}

TEST(LayeredShellKernels, Refusals) {
  const auto refusal = [](const std::function<void(Model&)>& change) -> std::string {
    Model m = layered_panel(ElementType::FourNodeShell);
    change(m);
    try {
      io::check_supported(m, {});
    } catch (const std::exception& e) {
      return e.what();
    }
    return "";
  };
  const auto section = [](Model& m) -> io::LayeredShellSectionData& { return std::get<io::LayeredShellSectionData>(m.materials[0].data); };
  EXPECT_EQ(refusal([](Model&) {}), "");
  EXPECT_NE(refusal([&](Model& m) {
              section(m).thickness.assign(33, 0.01);
              section(m).material.assign(33, 0);
            }).find("layered shell section 1 has 33 layers: at most 32 are supported"), std::string::npos);
  EXPECT_NE(refusal([&](Model& m) {
              for (int i = 0; i < 2; ++i) section(m).materials.push_back(section(m).materials[0]);
            }).find("has 3 concretes: at most 2 are supported"), std::string::npos);
  EXPECT_NE(refusal([&](Model& m) { section(m).materials.assign(9, io::ElasticIsotropicData{1.0, 0.2, 0.0}); })
                .find("has 9 materials: at most 8 are supported"), std::string::npos);
  EXPECT_NE(refusal([&](Model& m) { section(m).material[3] = 7; }).find("names a material it does not hold"), std::string::npos);
  EXPECT_NE(refusal([](Model& m) {
              io::UniformDampingRegion r;
              r.id = "0", r.ratio = 0.05, r.freq1 = 0.1, r.freq2 = 10.0, r.ratio_shear = 0.02;
              r.elements = {m.elements[0].tags[0]};
              m.uniform.push_back(r);
            }).find("on a beam, brace or shell (element 1)"), std::string::npos);
}

}  // namespace
