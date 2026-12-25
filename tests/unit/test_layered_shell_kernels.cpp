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
#include "shell_kernel_common.hpp"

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
using Vector = std::vector<double>;

// Twenty layers: elastic plates between bars that yield early.
io::LayeredShellSectionData bars_and_plates() {
  const io::UniaxialData steel{1, {2.0e4, 2.0e8, 0.05, 0.0, 55.0, 0.0, 55.0}};
  io::LayeredShellSectionData s;
  s.materials = {io::ElasticIsotropicData{2.0e7, 0.25, 2.2}, io::BarLayerData{steel, 30.0, 7.8}};
  for (int i = 0; i < 20; ++i) {
    s.thickness.push_back(i % 5 == 2 ? 1e-3 : 8e-3);
    s.material.push_back(i % 5 == 2 ? 1 : 0);
  }
  return s;
}
Model layered_panel(ElementType type, int n = 3, int m = 4, double distort = 0.15) {
  Model out = panel(type, n, m, distort);
  out.materials[0].data = reinforced_concrete();
  out.materials[1].data = bars_and_plates();
  return out;
}

// The model's elements on the host by their own functions, with their states.
struct Host {
  const compile::Compiled& c;
  std::vector<Vector> committed, trial;  // per batch, element after element

  explicit Host(const compile::Compiled& compiled) : c(compiled) {
    for (const auto& b : c.batches) committed.emplace_back(static_cast<std::size_t>(b.count) * static_cast<std::size_t>(b.nstate), 0.0);
    trial = committed;
  }
  void commit() { std::swap(committed, trial); }
  std::size_t equations() const { return static_cast<std::size_t>(c.dofs.num_equations); }

  // One element with what its functions take.
  template <class E>
  struct Element {
    using Type = E;
    const compile::Batch& b;
    std::size_t e;
    typename E::Params p;
    Rayleigh damping;
    double xe[E::NNODE][3];
    PointArray<const double> committed;
    PointArray<double> trial;

    std::int32_t equation(int i) const { return b.eq[static_cast<std::size_t>(i) * static_cast<std::size_t>(b.padded) + e]; }
    void gather(const Vector& from, double* to) const {
      for (int i = 0; i < E::NDOF; ++i) to[i] = equation(i) >= 0 ? from[static_cast<std::size_t>(equation(i))] : 0.0;
    }
    void scatter(const double* from, Vector& to) const {
      for (int i = 0; i < E::NDOF; ++i)
        if (equation(i) >= 0) to[static_cast<std::size_t>(equation(i))] += from[i];
    }
  };
  template <class F>
  void each(F&& f) {
    for (std::size_t i = 0; i < c.batches.size(); ++i) {
      const bool quad = c.batches[i].element == ElementType::FourNodeShell, lower = c.batches[i].params[0].material == 0;
      if (quad && lower) visit<FourNodeShell<LayeredShellSection<16>>>(i, f);
      else if (quad) visit<FourNodeShell<LayeredShellSection<32>>>(i, f);
      else if (lower) visit<ThreeNodeShell<LayeredShellSection<16>>>(i, f);
      else visit<ThreeNodeShell<LayeredShellSection<32>>>(i, f);
    }
  }

  // The force with every element's own damping (or none), from the committed state into the trial one.
  Vector force(const Vector& u, const Vector& v, bool damped = true) {
    Vector out(equations(), 0.0);
    each([&](const auto& el) {
      using E = typename std::decay_t<decltype(el)>::Type;
      double ue[E::NDOF], ve[E::NDOF], fe[E::NDOF];
      el.gather(u, ue), el.gather(v, ve);
      E::template compute<false>(el.p, damped ? el.damping : Rayleigh{}, el.xe, ue, ve, el.committed, el.trial, fe, nullptr);
      el.scatter(fe, out);
    });
    return out;
  }
  // The current stiffness.
  Eigen::MatrixXd tangent(const Vector& u) {
    const auto n = static_cast<Eigen::Index>(equations());
    Eigen::MatrixXd out = Eigen::MatrixXd::Zero(n, n);
    each([&](const auto& el) {
      using E = typename std::decay_t<decltype(el)>::Type;
      double ue[E::NDOF], zero[E::NDOF] = {}, fe[E::NDOF];
      Vector ke(E::NDOF * E::NDOF);
      el.gather(u, ue);
      E::template compute<true>(el.p, Rayleigh{}, el.xe, ue, zero, el.committed, el.trial, fe, reinterpret_cast<double(*)[E::NDOF]>(ke.data()));
      for (int i = 0; i < E::NDOF; ++i)
        for (int j = 0; j < E::NDOF; ++j)
          if (el.equation(i) >= 0 && el.equation(j) >= 0) out(el.equation(i), el.equation(j)) += ke[static_cast<std::size_t>(i * E::NDOF + j)];
    });
    return out;
  }
  // The initial stiffness and the damping matrix, from the elements' own damping forces, and M's diagonal.
  struct Matrices {
    Eigen::MatrixXd initial, damping;
    Vector mass;
  };
  Matrices matrices(const Vector& u) {
    const auto n = static_cast<Eigen::Index>(equations());
    Matrices out{Eigen::MatrixXd::Zero(n, n), Eigen::MatrixXd::Zero(n, n), Vector(equations(), 0.0)};
    each([&](const auto& el) {
      using E = typename std::decay_t<decltype(el)>::Type;
      double ue[E::NDOF], unit[E::NDOF] = {}, still[E::NDOF], fe[E::NDOF], me[E::NDOF];
      el.gather(u, ue);
      E::template compute<false>(el.p, Rayleigh{}, el.xe, ue, unit, el.committed, el.trial, still, nullptr);
      E::lumped_mass_dof(el.p, el.xe, me);
      el.scatter(me, out.mass);
      Rayleigh first;
      first.betaKinit = 1.0;
      for (int j = 0; j < E::NDOF; ++j) {
        if (el.equation(j) < 0) continue;
        unit[j] = 1.0;
        for (const auto& [A, r] : {std::pair{&out.initial, first}, std::pair{&out.damping, el.damping}}) {
          E::template compute<false>(el.p, r, el.xe, ue, unit, el.committed, el.trial, fe, nullptr);
          for (int i = 0; i < E::NDOF; ++i)
            if (el.equation(i) >= 0) (*A)(el.equation(i), el.equation(j)) += fe[i] - still[i];
        }
        unit[j] = 0.0;
      }
    });
    return out;
  }

 private:
  template <class E, class F>
  void visit(std::size_t i, F& f) {
    const auto& b = c.batches[i];
    ASSERT_EQ(b.nstate, E::NSTATE);
    const auto P = static_cast<std::size_t>(b.padded), N = static_cast<std::size_t>(c.dofs.num_nodes());
    for (std::size_t e = 0; e < static_cast<std::size_t>(b.count); ++e) {
      const auto& set = b.params[static_cast<std::size_t>(b.param[e])];
      Element<E> el{b, e, set.template params<E>(), set.damping, {}, {&committed[i][e * E::NSTATE], 1, E::POINT_STATE},
                    {&trial[i][e * E::NSTATE], 1, E::POINT_STATE}};
      for (std::size_t a = 0; a < E::NNODE; ++a)
        for (std::size_t d = 0; d < 3; ++d) el.xe[a][d] = c.coords[d * N + static_cast<std::size_t>(b.node[a * P + e])];
      f(el);
    }
  }
};

// Displacements that crack the panel, take the bars beyond yielding and come back.
constexpr double kPath[] = {2e-5, 1.2e-4, 4e-4, -1e-4, 2.5e-4};
Vector displacement(std::size_t n, double amplitude) { return wave(n, amplitude, 0.37); }

compile::Compiled compiled(const Model& m, bool coloring = false) {
  compile::CompileOptions co;
  co.simd_width = simd_width();
  co.build_coloring = coloring;
  return compile::compile_model(m, co);
}

TEST(LayeredShellKernels, ForceAndSectionForcesFollowTheElements) {
  const bool gpu = simd_width() > 1;
  for (const auto type : kShells) {
    SCOPED_TRACE(io::to_string(type));
    Model m = layered_panel(type);
    damp(m, 0.4, 1e-3, 5e-4, 2e-4);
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
        double ue[E::NDOF], s[E::NGP][8];
        el.gather(u, ue);
        E::section_forces(el.p, el.xe, ue, el.committed, s);
        const auto row = static_cast<std::size_t>(std::find(tags.begin(), tags.end(), el.b.tag[el.e]) - tags.begin());
        for (std::size_t i = 0; i < 8; ++i)
          for (int g = 0; g < E::NGP; ++g) rows[8 * row + i] += s[g][i] / E::NGP;
      });
      EXPECT_LE(difference(host(out), rows), gpu ? 1e-8 : 1e-13);
    }
    std::printf("[ %s: the kernels within %.1e of the elements' own forces, the layouts within %.1e of each other; the "
                "committed steps change the force by %.2f of its peak ]\n", io::to_string(type), worst, layouts, softened);
    EXPECT_LE(worst, gpu ? 1e-8 : 1e-12);
    EXPECT_LE(layouts, gpu ? 1e-8 : 0.0);
    EXPECT_GT(softened, 0.05);
  }
}

TEST(LayeredShellKernels, OperatorAppliesTheStoredStiffnesses) {
  for (const auto type : kShells) {
    SCOPED_TRACE(io::to_string(type));
    Model m = layered_panel(type, 2, 2);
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
    std::printf("[ %s: the operator and its diagonal within %.1e ]\n", io::to_string(type), worst);
    EXPECT_LE(worst, simd_width() > 1 ? 1e-7 : 1e-9);  // the reference takes the damping matrices as differences of forces
  }
}

// The panel shaken through its base until its concrete cracks: the runs against recurrences with the elements' own forces and
// tangents, explicit with the host's lumped mass.
TEST(LayeredShellKernels, RunsFollowTheHostRecurrences) {
  for (const auto type : kShells)
    for (const auto kind : {Kind::Explicit, Kind::Newmark}) {
      const bool ex = kind == Kind::Explicit;
      SCOPED_TRACE(std::string(io::to_string(type)) + (ex ? ", CentralDifference" : ", Newmark"));
      Model m = layered_panel(type, 2, 2);
      const double alpha = 3.0;
      damp(m, alpha, 0.0, 0.0, 0.0);
      compile::CompileOptions co;
      co.renumbering = compile::Renumbering::Off;
      const auto c = compile::compile_model(m, co);
      Host host_model(c);
      const auto n = host_model.equations();
      double dt = 2e-3;
      if (ex) {
        exec::InternalForce k(c, exec::GeometryCache::On);
        k.set_explicit_mass(true);
        dt = 0.5 * k.min_critical_dt(ExplicitScheme::CentralDifference);
      }
      const int steps = ex ? 400 : 20;
      io::PathSeries ps;
      ps.tag = 1;
      ps.dt = dt;
      for (int k = 0; k <= steps + 2; ++k) ps.values.push_back((ex ? 150.0 : 80.0) * std::sin(2.0 * kPi * k / (0.8 * steps)));
      m.time_series.push_back(ps);
      m.patterns.push_back({2, 2, 1, 0.0, 1.0, {}});  // along y
      m.process.push_back({"1", "", io::PatternStep{2}});
      auto a = stage(kind, dt, steps);
      a.test_max_iter = 200;
      a.test_tol = 1e-13;
      m.process.push_back({"2", "", a});
      const auto rows = run(m, m.nodes.tags);
      ASSERT_EQ(rows.size(), static_cast<std::size_t>(steps));

      const Vector zero(n, 0.0);
      Vector u(n, 0.0), before(n, 0.0), v(n, 0.0), acc(n, 0.0);
      Host fresh(c);
      const Vector mass = fresh.matrices(zero).mass;
      const double a0 = 4.0 / (dt * dt), a1 = 2.0 / dt;  // gamma 1/2, beta 1/4
      double peak = 0.0, err = 0.0, softened = 0.0;
      for (int k = 0; k < steps; ++k) {
        const double ag = ps.values[static_cast<std::size_t>(ex ? k : k + 1)];
        if (ex) {
          const auto f = host_model.force(u, zero, false);
          softened = std::max(softened, largest(u) > 0.0 ? difference(f, fresh.force(u, zero, false)) : 0.0);
          host_model.commit();
          for (std::size_t q = 0; q < n; ++q) {
            const double mq = c.lumped_mass[q], half = 0.5 * alpha * dt;
            const double load = -f[q] - (c.eq_dof[q] == 1 ? mq * ag : 0.0);
            const double next = (2.0 * u[q] - (1.0 - half) * before[q] + dt * dt * load / mq) / (1.0 + half);
            before[q] = u[q], u[q] = next;
          }
        } else {
          Vector un = u, an(n), vn(n);
          for (int it = 0; it < 200; ++it) {
            const Vector f = host_model.force(un, zero, false);
            Eigen::MatrixXd J = host_model.tangent(un);
            Eigen::VectorXd r(static_cast<Eigen::Index>(n));
            for (std::size_t q = 0; q < n; ++q) {
              an[q] = a0 * (un[q] - u[q]) - 2.0 * a1 * v[q] - acc[q];
              vn[q] = v[q] + 0.5 * dt * (acc[q] + an[q]);
              const auto i = static_cast<Eigen::Index>(q);
              r[i] = -f[q] - mass[q] * (an[q] + alpha * vn[q] + (c.eq_dof[q] == 1 ? ag : 0.0));
              J(i, i) += mass[q] * (a0 + alpha * a1);
            }
            const Eigen::VectorXd du = J.partialPivLu().solve(r);
            for (std::size_t q = 0; q < n; ++q) un[q] += du[static_cast<Eigen::Index>(q)];
            if (du.norm() < 1e-13) break;
          }
          for (std::size_t q = 0; q < n; ++q) {
            an[q] = a0 * (un[q] - u[q]) - 2.0 * a1 * v[q] - acc[q];
            v[q] += 0.5 * dt * (acc[q] + an[q]);
          }
          acc = an, u = un;
          const auto f = host_model.force(u, zero, false);
          softened = std::max(softened, difference(f, fresh.force(u, zero, false)));
          host_model.commit();
        }
        for (std::int32_t node = 0; node < c.dofs.num_nodes(); ++node)
          for (int d = 0; d < 6; ++d) {
            const std::int32_t q = c.dofs.equation(node, d);
            if (q < 0) continue;
            const double want = u[static_cast<std::size_t>(q)];
            peak = std::max(peak, std::abs(want));
            err = std::max(err, std::abs(rows[static_cast<std::size_t>(k)][static_cast<std::size_t>(1 + 6 * node + d)] - want));
          }
      }
      std::printf("[ %s, %s: within %.1e of the host recurrence's peak %.2e; the history changes the force by %.2f ]\n",
                  io::to_string(type), ex ? "CentralDifference" : "Newmark", err / peak, peak, softened);
      EXPECT_GT(softened, 0.05);
      EXPECT_LE(err, 1e-7 * peak);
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
      if (el.b.params[0].material != 0) return;
      const double size = E::crack_band(el.xe);
      sizes.insert(std::round(size * 1e6));
      const auto want = compile::concrete_law(concrete.E, {concrete.tension.strain, concrete.tension.stress, concrete.tension.damage}, size, 0.2);
      const auto& got = el.p.mat.concretes[0].tension;
      ASSERT_EQ(got.n, want.n);
      for (int i = 0; i < got.n; ++i) EXPECT_NEAR(got.x[i], want.x[i], 1e-8 * want.x[got.n - 1]);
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
              r.id = "0", r.ratio = 0.05, r.freq1 = 0.1, r.freq2 = 10.0;
              r.elements = {m.elements[0].tags[0]};
              m.uniform.push_back(r);
            }).find("on a shell (element 1) is not available yet"), std::string::npos);
}

}  // namespace
