#pragma once

// Shells, cables and links on the host by their own functions, the reference of the kernels' tests
// (test_layered_shell_kernels.cpp, test_damped_shell_kernels.cpp, test_cable_link_kernels.cpp): panels with layered sections, the
// elements' forces, stiffnesses and states, whole runs against recurrences made of them.

#include "compile/batches.hpp"
#include "compile/registry.hpp"
#include "exec/internal_force.hpp"
#include "exec/runtime.hpp"
#include "shell_kernel_common.hpp"

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace femorax::testing {

using Vector = std::vector<double>;

// Twenty layers: elastic plates between bars that yield early.
inline io::LayeredShellSectionData bars_and_plates() {
  const io::UniaxialData steel{1, {2.0e4, 2.0e8, 0.05, 0.0, 55.0, 0.0, 55.0}};
  io::LayeredShellSectionData s;
  s.materials = {io::ElasticIsotropicData{2.0e7, 0.25, 2.2}, io::BarLayerData{steel, 30.0, 7.8}};
  for (int i = 0; i < 20; ++i) {
    s.thickness.push_back(i % 5 == 2 ? 1e-3 : 8e-3);
    s.material.push_back(i % 5 == 2 ? 1 : 0);
  }
  return s;
}
// Steel plates that yield, in four and in twenty layers (one size class each).
inline Model steel_panel(ElementType type, int n = 3, int m = 4, double distort = 0.15) {
  Model out = panel(type, n, m, distort);
  for (const std::size_t half : {std::size_t{0}, std::size_t{1}}) {
    io::LayeredShellSectionData s;
    s.materials = {io::PlasticSteelData{2.0e8, 0.3, 7.8, 1.0e4, 4.0e6, 0.0}, io::PlasticSteelData{2.0e8, 0.3, 7.8, 1.4e4, 0.0, 6.0e6}};
    const int layers = half == 0 ? 4 : 20;
    for (int i = 0; i < layers; ++i) s.thickness.push_back(0.1 / layers), s.material.push_back(half == 1 && i % 2);
    out.materials[half].data = s;
  }
  return out;
}
inline Model layered_panel(ElementType type, int n = 3, int m = 4, double distort = 0.15) {
  Model out = panel(type, n, m, distort);
  out.materials[0].data = reinforced_concrete();
  out.materials[1].data = bars_and_plates();
  return out;
}

// The model's shells, cables and links on the host by their own functions, with their states, each batch as the registry pairs it.
struct Host {
  const compile::Compiled& c;
  std::vector<Vector> committed, trial;  // per batch, element after element
  StepContext step{};                    // of the next evaluations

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
    for (std::size_t i = 0; i < c.batches.size(); ++i)
      registry::for_each_pair([&]<class Entry, class M>(int index) {
        if constexpr (Entry::kind == MaterialKind::ShellSection || Entry::type == ElementType::Cable || Entry::type == ElementType::Link)
          if (index == c.batches[i].pair) visit<typename Entry::template Element<typename M::Material>>(i, f);
      });
  }

  // The force with every element's own damping (or none), from the committed state into the trial one.
  Vector force(const Vector& u, const Vector& v, bool damped = true) {
    Vector out(equations(), 0.0);
    each([&](const auto& el) {
      using E = typename std::decay_t<decltype(el)>::Type;
      double ue[E::NDOF], ve[E::NDOF], fe[E::NDOF];
      el.gather(u, ue), el.gather(v, ve);
      E::template compute<false>(el.p, now(damped ? el.damping : Rayleigh{}), el.xe, ue, ve, el.committed, el.trial, fe, nullptr);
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
      E::template compute<true>(el.p, now({}), el.xe, ue, zero, el.committed, el.trial, fe, reinterpret_cast<double(*)[E::NDOF]>(ke.data()));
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
      E::template compute<false>(el.p, now({}), el.xe, ue, unit, el.committed, el.trial, still, nullptr);
      E::lumped_mass_dof(el.p, el.xe, me);
      el.scatter(me, out.mass);
      Rayleigh first;
      first.betaKinit = 1.0;
      for (int j = 0; j < E::NDOF; ++j) {
        if (el.equation(j) < 0) continue;
        unit[j] = 1.0;
        for (const auto& [A, r] : {std::pair{&out.initial, first}, std::pair{&out.damping, el.damping}}) {
          E::template compute<false>(el.p, now(r), el.xe, ue, unit, el.committed, el.trial, fe, nullptr);
          for (int i = 0; i < E::NDOF; ++i)
            if (el.equation(i) >= 0) (*A)(el.equation(i), el.equation(j)) += fe[i] - still[i];
        }
        unit[j] = 0.0;
      }
    });
    return out;
  }

 private:
  Rayleigh now(Rayleigh damping) const {
    damping.step = step;
    return damping;
  }
  template <class E, class F>
  void visit(std::size_t i, F& f) {
    const auto& b = c.batches[i];
    ASSERT_EQ(b.nstate, E::NSTATE);
    const auto P = static_cast<std::size_t>(b.padded), N = static_cast<std::size_t>(c.dofs.num_nodes());
    for (std::size_t e = 0; e < static_cast<std::size_t>(b.count); ++e) {
      const auto& set = b.params[static_cast<std::size_t>(b.param[e])];
      Element<E> el{b, e, set.template params<E>(), set.damping, {}, {committed[i].data() + e * E::NSTATE, 1, point_state_size<E>()},
                    {trial[i].data() + e * E::NSTATE, 1, point_state_size<E>()}};
      for (std::size_t a = 0; a < E::NNODE; ++a)
        for (std::size_t d = 0; d < 3; ++d) el.xe[a][d] = c.coords[d * N + static_cast<std::size_t>(b.node[a * P + e])];
      f(el);
    }
  }
};

// Displacements that crack the panel, take the bars beyond yielding and come back.
inline constexpr double kPath[] = {2e-5, 1.2e-4, 4e-4, -1e-4, 2.5e-4};
inline Vector displacement(std::size_t n, double amplitude) { return wave(n, amplitude, 0.37); }

inline compile::Compiled compiled(const Model& m, bool coloring = false) {
  compile::CompileOptions co;
  co.simd_width = simd_width();
  co.build_coloring = coloring;
  return compile::compile_model(m, co);
}

inline std::int32_t node_index(const compile::Compiled& c, io::Tag tag) {
  const auto& tags = c.dofs.node_tag;
  return static_cast<std::int32_t>(std::find(tags.begin(), tags.end(), tag) - tags.begin());
}

// A model whose base is shaken along y, with alphaM everywhere: the run's displacements against the recurrence of the elements' own
// forces and tangents, explicit with the host's lumped mass, both with the step's context.
struct RunCheck {
  double error, peak, history;  // the largest difference and displacement; what the committed states change the force by
};
inline RunCheck run_against_host(Model m, Kind kind, double alpha, double amplitude, int steps) {
  const bool ex = kind == Kind::Explicit;
  const int ndf = m.nodes.ndf[0];  // of every node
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
  io::PathSeries ps;
  ps.tag = 1;
  ps.dt = dt;
  for (int k = 0; k <= steps + 2; ++k) ps.values.push_back(amplitude * std::sin(2.0 * kPi * k / (0.8 * steps)));
  m.time_series.push_back(ps);
  m.patterns.push_back({2, 2, 1, 0.0, 1.0, {}});  // along y
  m.process.push_back({"1", "", io::PatternStep{2}});
  auto a = stage(kind, dt, steps);
  a.test_max_iter = 200;
  a.test_tol = 1e-13;
  a.solver_max_iterations = 5000;  // cracked shells take GMRES long (docs/todo.md 27)
  m.process.push_back({"2", "", a});
  const auto rows = run(m, m.nodes.tags);
  EXPECT_EQ(rows.size(), static_cast<std::size_t>(steps));
  if (rows.size() != static_cast<std::size_t>(steps)) return {1.0, 0.0, 0.0};

  const Vector zero(n, 0.0);
  Vector u(n, 0.0), before(n, 0.0), v(n, 0.0), acc(n, 0.0);
  Host fresh(c);
  Vector mass = fresh.matrices(zero).mass;
  for (std::size_t i = 0; i < m.mass.node.size(); ++i) {
    const auto q = c.dofs.equation(node_index(c, m.mass.node[i]), m.mass.dof[i] - 1);
    if (q >= 0) mass[static_cast<std::size_t>(q)] += m.mass.value[i];
  }
  const double a0 = 4.0 / (dt * dt), a1 = 2.0 / dt;  // gamma 1/2, beta 1/4
  double peak = 0.0, err = 0.0, softened = 0.0;
  for (int k = 0; k < steps; ++k) {
    const double ag = ps.values[static_cast<std::size_t>(ex ? k : k + 1)];
    host_model.step = fresh.step = StepContext{(ex ? k : k + 1) * dt, dt, 1};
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
      for (int d = 0; d < ndf; ++d) {
        const std::int32_t q = c.dofs.equation(node, d);
        if (q < 0) continue;
        const double want = u[static_cast<std::size_t>(q)];
        peak = std::max(peak, std::abs(want));
        err = std::max(err, std::abs(rows[static_cast<std::size_t>(k)][static_cast<std::size_t>(1 + ndf * node + d)] - want));
      }
  }
  return {err, peak, softened};
}

}  // namespace femorax::testing
