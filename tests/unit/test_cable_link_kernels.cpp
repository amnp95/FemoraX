// Cables and links through the real kernels and whole runs (docs/design.md, "Cables, links and yielding steel"):
//   - a net of cables of different tensions, some slack, and links that slip and yield, on nodes with 3 and with 6 DOFs: the
//     force in every kernel variant, the implicit operator, the recorded forces against the elements' own functions on the
//     host; explicit and Newmark runs against host recurrences;
//   - the step rule: links do not shorten the step of a dynamic step, a link that would is refused with the stiffness that
//     passes, links alone set the step; a cable's warning;
//   - a block that slides on friction under a base acceleration it cannot follow, and a tie-down activated in a later stage;
//   - a cable hanging in its own weight, found by dynamic relaxation, against the catenary;
//   - what is refused.

#include "exec/force_settings.hpp"
#include "io/support.hpp"
#include "shell_host.hpp"

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

using namespace femorax;
using namespace femorax::testing;

io::UniaxialData elastic(double E) { return {0, {E, E}}; }
io::UniaxialData friction(double k, double fy) { return {5, {k, fy, -fy, 0.0}}; }
io::UniaxialData steel01(double fy, double E, double b) { return {1, {fy, E, b, 0.0, 55.0, 0.0, 55.0}}; }
io::UniaxialData steel02(double fy, double E, double b) { return {3, {fy, E, b, 15.0, 0.925, 0.15, 0.0, 1.0, 0.0, 1.0}}; }
io::UniaxialData hardening(double E, double fy, double Hkin) { return {7, {E, fy, 0.0, Hkin}}; }

struct Builder {
  Model m;
  int ndf;
  io::Tag element = 1;
  explicit Builder(int n) : ndf(n) { m.materials.push_back({1, io::NoMaterialData{}, {}}); }
  io::Tag node(double x, double y, double z) {
    m.nodes.tags.push_back(static_cast<io::Tag>(m.nodes.tags.size()) + 1);
    m.nodes.ndf.push_back(ndf);
    m.nodes.coords.insert(m.nodes.coords.end(), {x, y, z});
    return m.nodes.tags.back();
  }
  void fix(io::Tag n) {
    for (int d = 1; d <= ndf; ++d) m.fix.node.push_back(n), m.fix.dof.push_back(d);
  }
  void mass(io::Tag n, double value, double rotary) {
    for (int d = 1; d <= ndf; ++d) m.mass.node.push_back(n), m.mass.dof.push_back(d), m.mass.value.push_back(d <= 3 ? value : rotary);
  }
  io::ElementGroup& group(ElementType type, const std::string& id) {
    io::ElementGroup g;
    g.id = id, g.type = type, g.material = 1;
    g.cable.node_ndf = g.link.node_ndf = ndf;
    m.elements.push_back(g);
    return m.elements.back();
  }
  void add(io::ElementGroup& g, io::Tag a, io::Tag b) {
    g.tags.push_back(element++);
    g.connectivity.insert(g.connectivity.end(), {a, b});
  }
};

// Nine masses in a plane, each held by cables from anchors above and below and by links to a second mass at the same place, the
// second masses tied to each other by cables and to anchors by links of finite length.
Model net(int ndf, bool slack = true) {
  Builder b(ndf);
  std::vector<io::Tag> above, below, first, second, posts;
  for (int j = 0; j < 3; ++j)
    for (int i = 0; i < 3; ++i) {
      const double x = 2.0 * i, y = 1.5 * j, z = 0.2 * i * j;
      above.push_back(b.node(x + 0.3, y - 0.2, 2.0)), below.push_back(b.node(x - 0.4, y + 0.3, -1.6));
      first.push_back(b.node(x, y, z)), second.push_back(b.node(x, y, z)), posts.push_back(b.node(x, y, z + 1.1));
      for (const auto n : {above.back(), below.back(), posts.back()}) b.fix(n);
      b.mass(first.back(), 0.8, 0.05), b.mass(second.back(), 0.5, 0.04);
    }
  auto& stays = b.group(ElementType::Cable, "stays");
  stays.cable.EA = 6.0e3, stays.cable.rho = 0.01;
  for (std::size_t k = 0; k < 9; ++k) {
    b.add(stays, above[k], first[k]), b.add(stays, below[k], first[k]);
    b.add(stays, above[(k + 1) % 9], first[k]), b.add(stays, below[(k + 3) % 9], first[k]);
    for (int i = 0; i < 4; ++i) stays.cable.tension.push_back(slack ? (i == 1 && k % 2 == 0 ? 0.0 : 0.4 * static_cast<double>(k)) : 60.0 + i);
  }
  auto& ties = b.group(ElementType::Cable, "ties");
  ties.cable.EA = 4.0e3, ties.cable.rho = 0.02, ties.cable.compression = true, ties.cable.tension = {3.0};
  for (std::size_t j = 0; j < 3; ++j)
    for (std::size_t i = 0; i < 2; ++i) b.add(ties, second[3 * j + i], second[3 * j + i + 1]), b.add(ties, second[3 * i + j], second[3 * i + 3 + j]);
  auto& bearings = b.group(ElementType::Link, "bearings");
  bearings.link.x = {1.0, 0.3, -0.2}, bearings.link.y = {0.1, 1.0, 0.4};
  bearings.link.directions = {0, 1, 2}, bearings.link.laws = {friction(3.0e3, 1.5), steel01(2.0, 2.5e3, 0.05), elastic(4.0e3)};
  if (ndf == 6) {
    bearings.link.directions = {2, 0, 4, 1, 5, 3};
    bearings.link.laws = {elastic(4.0e3), friction(3.0e3, 1.5), elastic(150.0), steel01(2.0, 2.5e3, 0.05), hardening(200.0, 0.1, 10.0), elastic(120.0)};
  }
  for (std::size_t k = 0; k < 9; ++k) b.add(bearings, first[k], second[k]);
  auto& braces = b.group(ElementType::Link, "braces");
  braces.link.x = {0.0, 0.0, 1.0}, braces.link.y = {0.0, 1.0, 0.0};
  braces.link.position = 0.3;
  braces.link.directions = {0}, braces.link.laws = {steel02(2.5, 2.0e3, 0.03)};
  if (ndf == 6) braces.link.directions = {0, 1, 2}, braces.link.laws = {steel02(2.5, 2.0e3, 0.03), elastic(900.0), friction(700.0, 0.8)};
  for (std::size_t k = 0; k < 9; ++k) b.add(braces, second[k], posts[k]);
  return b.m;
}

// Displacements that slacken cables, make links slip and yield, and come back.
constexpr double kSteps[] = {2e-4, 1.5e-3, 6e-3, -4e-3, 1e-3};

// The nodal masses' part of a vector over the equations: value(q) += factor * m * x(q).
void add_nodal_mass(const Model& m, const compile::Compiled& c, double factor, const Vector& x, Vector& y) {
  for (std::size_t i = 0; i < m.mass.node.size(); ++i) {
    const auto q = c.dofs.equation(node_index(c, m.mass.node[i]), m.mass.dof[i] - 1);
    if (q >= 0) y[static_cast<std::size_t>(q)] += factor * m.mass.value[i] * x[static_cast<std::size_t>(q)];
  }
}

TEST(CableLinkKernels, ForceAndEndForcesFollowTheElements) {
  const bool gpu = simd_width() > 1;
  for (const int ndf : {3, 6}) {
    SCOPED_TRACE(ndf);
    Model m = net(ndf);
    const double alpha = 0.4;
    damp(m, alpha, 1e-4, 5e-5, 2e-5);
    const auto c = compiled(m, true);
    ASSERT_EQ(c.batches.size(), 2u);  // the groups of one element type share a batch, their data in parameter sets
    exec::InternalForce force(c, exec::GeometryCache::On);
    Host host_model(c), fresh(c);
    const auto n = host_model.equations();
    const auto v = wave(n, 1e-1, 0.59);
    Kokkos::deep_copy(force.v, device(v));
    double worst = 0.0, layouts = 0.0, history = 0.0;
    for (const double amplitude : kSteps) {
      const auto u = wave(n, amplitude, 0.83);
      auto want = host_model.force(u, v);
      add_nodal_mass(m, c, alpha, v, want);
      Kokkos::deep_copy(force.u, device(u));
      Vector base[2];
      for (const auto& s : exec::all_variants(force)) {
        force.compute(s);
        const auto f = host(force.f);
        worst = std::max(worst, difference(f, want));
        if (!s.deterministic()) continue;
        auto& first = base[s.scatter == exec::Scatter::Colored];
        if (first.empty()) first = f;
        layouts = std::max(layouts, difference(f, first));
      }
      history = std::max(history, difference(host_model.force(u, v, false), fresh.force(u, v, false)));
      force.commit_state();
      host_model.commit();
    }
    EXPECT_LE(worst, 1e-13);
    EXPECT_LE(layouts, gpu ? 1e-13 : 0.0);
    EXPECT_GT(history, 0.02) << "the links have slipped";

    // The recorders' end forces, of the committed state, as a truss's: 12 values in global axes and in the element's own.
    std::vector<io::Tag> tags;
    for (const auto& g : m.elements) tags.insert(tags.end(), g.tags.begin(), g.tags.end());
    const auto u = wave(n, kSteps[std::size(kSteps) - 1], 0.83);
    const int selection = force.select_elements(tags);
    double balance = 0.0;
    for (const bool local : {false, true}) {
      const exec::Vec out("out", tags.size() * 12);
      force.element_output(selection, local ? 3 : 2, out, 0);
      Vector rows(tags.size() * 12, 0.0);
      host_model.each([&](const auto& el) {
        using E = typename std::decay_t<decltype(el)>::Type;
        double ue[E::NDOF], fe[12];
        el.gather(u, ue);
        if constexpr (requires { E::recorded_local_force(el.p, el.xe, ue, el.committed, fe); }) {
          if (local) E::recorded_local_force(el.p, el.xe, ue, el.committed, fe);
          else E::recorded_force(el.p, el.xe, ue, el.committed, fe);
          const auto row = static_cast<std::size_t>(std::find(tags.begin(), tags.end(), el.b.tag[el.e]) - tags.begin());
          for (std::size_t i = 0; i < 12; ++i) rows[12 * row + i] = fe[i];
          for (int i = 0; i < 3; ++i) balance = std::max(balance, std::abs(fe[i] + fe[6 + i]));
        }
      });
      EXPECT_LE(difference(host(out), rows), 1e-12);
      EXPECT_LE(balance, 1e-12 * largest(rows));
    }
    std::printf("[ net on %d-DOF nodes: the kernels within %.1e of the elements' own forces, the layouts within %.1e; the committed "
                "steps change the force by %.2f of its peak ]\n", ndf, worst, layouts, history);
  }
}

TEST(CableLinkKernels, OperatorIsTheElementsTangent) {
  for (const int ndf : {3, 6}) {
    SCOPED_TRACE(ndf);
    Model m = net(ndf);
    const double alpha = 0.3;
    damp(m, alpha, 1e-3, 5e-4, 2e-4);
    const auto c = compiled(m);
    Host host_model(c), untouched(c);
    const auto n = host_model.equations();
    const auto x = wave(n, 1.0, 0.53);
    const Vector zero(n, 0.0), ones(n, 1.0);
    const Eigen::MatrixXd K0 = untouched.tangent(zero);
    const Eigen::Map<const Eigen::VectorXd> ex(x.data(), static_cast<Eigen::Index>(n));
    exec::InternalForce force(c, exec::GeometryCache::On);
    const exec::OperatorSettings s = force.resolve(exec::OperatorSettings{});
    force.enable_stored_tangents();
    double worst = 0.0;
    for (const double amplitude : kSteps) {
      const auto u = wave(n, amplitude, 0.83);
      const auto A = host_model.matrices(u);
      const Eigen::MatrixXd current = host_model.tangent(u);
      const exec::Vec du = device(u), dx = device(x), dy("y", n);
      force.store_tangents(du, s);
      for (const bool initial : {false, true}) {
        OperatorCoefficients k;
        k.stiffness = 1.3, k.damping = 0.7, k.mass = 2.1e3, k.initial = initial;
        Eigen::MatrixXd want = k.stiffness * (initial ? K0 : current) + k.damping * A.damping;
        Vector mass(n, 0.0);
        for (std::size_t i = 0; i < n; ++i) mass[i] = k.mass * A.mass[i];
        add_nodal_mass(m, c, k.mass + k.damping * alpha, ones, mass);
        for (std::size_t i = 0; i < n; ++i) want(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i)) += mass[i];
        const Eigen::VectorXd y = want * ex, diagonal = want.diagonal();
        force.apply_operator(k, s, du, dx, dy);
        worst = std::max(worst, difference(host(dy), Vector(y.data(), y.data() + n)));
        force.operator_diagonal(k, s, du, dy);
        worst = std::max(worst, difference(host(dy), Vector(diagonal.data(), diagonal.data() + n)));
      }
      Kokkos::deep_copy(force.u, du);
      force.compute(exec::default_force_settings());
      force.commit_state();
      host_model.force(u, x, false);
      host_model.commit();
    }
    std::printf("[ net on %d-DOF nodes: the operator and its diagonal within %.1e ]\n", ndf, worst);
    EXPECT_LE(worst, 1e-12);
  }
}

TEST(CableLinkKernels, RunsFollowTheHostRecurrences) {
  for (const int ndf : {3, 6})
    for (const auto kind : {Kind::Explicit, Kind::Newmark}) {
      SCOPED_TRACE(std::to_string(ndf) + (kind == Kind::Explicit ? " DOFs, explicit" : " DOFs, Newmark"));
      const auto r = run_against_host(net(ndf, kind == Kind::Explicit), kind, 2.0, 25.0, kind == Kind::Explicit ? 1500 : 150);
      std::printf("[ net on %d-DOF nodes, %s: within %.1e of the host recurrence's peak %.2e; slip changes the force by %.2f ]\n",
                  ndf, kind == Kind::Explicit ? "explicit" : "Newmark", r.error / r.peak, r.peak, r.history);
      EXPECT_GT(r.peak, 0.0);
      EXPECT_LE(r.error, 1e-9 * r.peak);
      EXPECT_GT(r.history, 0.02);
    }
}

// ---- The time step ----

// Two shell walls side by side, their top corners joined by a link.
Model joined_walls(double k) {
  Model m = shell_surface(ElementType::FourNodeShell, 4, 4, [](double s, double t) { return std::array<double, 3>{2.0 * s, 0.0, 2.0 * t}; },
                          0.0, {3.0e7, 0.2, 0.2, 2.5, 1.0}, {3.0e7, 0.2, 0.2, 2.5, 1.0});
  const auto nodes = static_cast<io::Tag>(m.nodes.size());
  const auto elements = m.elements;
  for (io::Tag i = 0; i < nodes; ++i) {
    const auto at = static_cast<std::size_t>(3 * i);
    m.nodes.tags.push_back(nodes + i + 1), m.nodes.ndf.push_back(6);
    const double x = m.nodes.coords[at] + 2.5, y = m.nodes.coords[at + 1], z = m.nodes.coords[at + 2];
    m.nodes.coords.insert(m.nodes.coords.end(), {x, y, z});
  }
  for (auto g : elements) {
    g.id += " right";
    for (auto& t : g.tags) t += 100;
    for (auto& t : g.connectivity) t += nodes;
    m.elements.push_back(g);
  }
  fix_nodes(m, 1, 5), fix_nodes(m, nodes + 1, 5);
  m.materials.push_back({3, io::NoMaterialData{}, {}});
  io::ElementGroup g;
  g.id = "damper", g.type = ElementType::Link, g.material = 3;
  g.link.directions = {0}, g.link.laws = {friction(k, 5.0)};
  g.tags = {1000}, g.connectivity = {nodes, nodes + 21};
  m.elements.push_back(g);
  io::PathSeries ps;
  ps.tag = 1, ps.dt = 0.01;
  for (int i = 0; i <= 20; ++i) ps.values.push_back(5.0 * std::sin(0.4 * i));
  m.time_series.push_back(ps);
  m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
  m.process.push_back({"1", "", io::PatternStep{2}});
  io::DynamicStep d;
  d.final_time = 0.02;
  m.process.push_back({"2", "", d});
  return m;
}
exec::StageReport stage_of(const Model& m) {
  exec::RunOptions o;
  o.verbose = false;
  return exec::run_model(m, o).stages.at(0);
}

TEST(CableLinkKernels, LinksDoNotShortenTheStep) {
  // The walls alone: the link taken out.
  Model alone = joined_walls(1.0);
  alone.elements.pop_back();
  const auto rest = stage_of(alone);
  // The link's own limit: the assembled masses of its two corners.
  const auto c = compiled(joined_walls(1.0));
  exec::InternalForce force(c, exec::GeometryCache::On);
  force.set_explicit_mass(true);
  const double soft = force.min_critical_dt(ExplicitScheme::ExplicitDifference, exec::InternalForce::Batches::Links);
  EXPECT_NEAR(force.min_critical_dt(ExplicitScheme::ExplicitDifference, exec::InternalForce::Batches::Fixed), rest.critical_dt,
              1e-14 * rest.critical_dt);
  const auto node = c.dofs.equation(node_index(c, 25), 0);
  const double mass = c.lumped_mass[static_cast<std::size_t>(node)];
  EXPECT_NEAR(soft, 2.0 / std::sqrt(2.0 / mass), 1e-12 * soft);
  // The stiffness at which the link allows three times the walls' step.
  const double most = std::pow(soft / (3.0 * rest.critical_dt), 2);
  const auto joined = stage_of(joined_walls(0.999 * most));
  EXPECT_EQ(joined.steps, rest.steps);
  EXPECT_EQ(joined.dt, rest.dt);
  EXPECT_NEAR(joined.critical_dt, rest.critical_dt / std::sqrt(1.0 + 0.999 / 9.0), 1e-12 * rest.critical_dt);
  EXPECT_GT(joined.critical_dt, joined.dt);
  try {
    stage_of(joined_walls(4.0 * most));
    ADD_FAILURE() << "a link four times too stiff ran";
  } catch (const io::ModelError& e) {
    const std::string what = e.what();
    EXPECT_NE(what.find("link 1000 (element group \"damper\") is too stiff"), std::string::npos) << what;
    EXPECT_NE(what.find("at most 0.25 of their stiffness"), std::string::npos) << what;
  }
  // A detailed stage's step is the user's: any link, checked against the limit of the two together.
  Model detailed = joined_walls(4.0 * most);
  detailed.process.pop_back();
  auto a = stage(Kind::Explicit, 0.9 * rest.critical_dt, 20);
  detailed.process.push_back({"2", "", a});
  EXPECT_THROW(stage_of(detailed), io::ModelError);  // 1 / sqrt(1 + 4 / 9) = 0.83
  a.dt = 0.8 * rest.critical_dt;
  detailed.process.back() = {"2", "", a};
  EXPECT_NEAR(stage_of(detailed).critical_dt, rest.critical_dt / std::sqrt(1.0 + 4.0 / 9.0), 1e-12 * rest.critical_dt);
}

// ---- Friction, activation ----

// A block on a base that accelerates more than friction can follow. In the base's frame the block is pushed by -m a and held by
// at most mu N: it moves by (a - mu g) t^2 / 2 less the spring's stretch.
TEST(CableLinkKernels, ABlockSlidesOnFriction) {
  Builder b(3);
  const auto ground = b.node(0, 0, 0), block = b.node(0, 0, 0);
  b.fix(ground), b.mass(block, 2.0, 0.0);
  auto& g = b.group(ElementType::Link, "bearing");
  const double k = 4.0e4, slip = 2.0 * 9.81 * 0.05, a = 3.0;
  g.link.directions = {0, 1, 2}, g.link.laws = {friction(k, slip), friction(k, slip), elastic(k)};
  b.add(g, ground, block);
  io::PathSeries ps;
  ps.tag = 1, ps.dt = 1.0, ps.values = {a, a, a};
  b.m.time_series.push_back(ps);
  b.m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
  b.m.process.push_back({"1", "", io::PatternStep{2}});
  io::DynamicStep d;
  d.final_time = 0.5, d.safety = 0.01;  // the link alone sets this model's step
  b.m.process.push_back({"2", "", d});
  const auto rows = run(b.m, {block});
  const auto& last = rows.back();
  const double net = a - slip / 2.0, t0 = std::sqrt(2.0 / k) * std::acos(1.0 - slip * k / (2.0 * a * k));  // slips from t0 on
  const double x0 = slip / k, v0 = a * std::sqrt(2.0 / k) * std::sin(t0 * std::sqrt(k / 2.0));
  const double t = last[0] - t0, want = x0 + v0 * t + 0.5 * net * t * t;
  std::printf("[ the sliding block: %.6f m after %.2f s, exact %.6f ]\n", -last[1], last[0], want);
  EXPECT_NEAR(-last[1], want, 2e-3 * want);
  EXPECT_EQ(last[2], 0.0);
}

// A mass that hangs on one cable; a second one, pretensioned, activated between it and the ground later: it starts without
// strain where the mass then is, and pulls with its tension.
TEST(CableLinkKernels, ACableActivatedLaterPullsWithItsTension) {
  Builder b(3);
  const auto top = b.node(0, 0, 3), mass = b.node(0, 0, 0), ground = b.node(0, 0, -2);
  b.fix(top), b.fix(ground), b.mass(mass, 1.0, 0.0);
  for (int d : {1, 2}) b.m.fix.node.push_back(mass), b.m.fix.dof.push_back(d);
  auto& hanger = b.group(ElementType::Cable, "hanger");
  hanger.cable.EA = 3000.0, hanger.cable.rho = 0.001;
  b.add(hanger, top, mass);
  auto& tie = b.group(ElementType::Cable, "tie");
  tie.cable.EA = 500.0, tie.cable.rho = 0.001, tie.cable.tension = {4.0};
  b.add(tie, ground, mass);
  io::SimpleSeries s;
  s.tag = 1, s.linear = true;
  b.m.simple_series.push_back(s);
  io::PlainPattern p;
  p.tag = 1, p.series = 1, p.node = {mass}, p.dof = {3}, p.value = {-10.0};
  b.m.plain_patterns.push_back(p);
  b.m.process.push_back({"1", "", io::PatternStep{1}});
  io::StaticStep st;
  st.steps = 2, st.tolerance = 1e-12;
  b.m.process.push_back({"2", "", st});
  io::ActivationStep act;
  act.elements = {2};
  b.m.process.push_back({"3", "", act});
  b.m.process.push_back({"4", "", st});
  const auto rows = run(b.m, {mass});
  ASSERT_EQ(rows.size(), 4u);
  const double k1 = 3000.0 / 3.0, k2 = 504.0 / 2.0, first = -10.0 / k1, second = first - 4.0 / (k1 + k2);
  EXPECT_NEAR(rows[1][3], first, 1e-10);
  EXPECT_NEAR(rows[3][3], second, 1e-10);
}

// ---- The shape of a hanging cable ----

// A cable of 40 pieces between two points at different heights, its weight on its nodes, from a straight line far from its shape:
// dynamic relaxation finds the elastic catenary. Exact: with H and V the force at the left end, a point of unstretched length s has
//   x = H s / EA + (H / w) (asinh((V - w s) / H) ... ), written below.
TEST(CableLinkKernels, RelaxationFindsTheCatenary) {
  const double span = 100.0, rise = 8.0, L = 108.0, w = 0.35, EA = 2.0e4;
  // H and V from the two end conditions, by Newton.
  const auto at = [&](double H, double V, double s, double& x, double& z) {
    const auto len = [&](double v) { return std::sqrt(H * H + v * v); };
    x = H * s / EA + H / w * (std::asinh(V / H) - std::asinh((V - w * s) / H));
    z = -(V * s - 0.5 * w * s * s) / EA - (len(V) - len(V - w * s)) / w;
  };
  double H = 20.0, V = 0.4 * w * L;
  for (int it = 0; it < 60; ++it) {
    double x, z, xh, zh, xv, zv;
    const double e = 1e-6;
    at(H, V, L, x, z), at(H + e, V, L, xh, zh), at(H, V + e, L, xv, zv);
    const double a = (xh - x) / e, b2 = (xv - x) / e, c2 = (zh - z) / e, d2 = (zv - z) / e, rx = span - x, rz = rise - z, det = a * d2 - b2 * c2;
    const double dH = (rx * d2 - b2 * rz) / det, dV = (a * rz - c2 * rx) / det, damp = std::min(1.0, 0.5 * H / std::max(std::abs(dH), 1e-30));
    H += damp * dH, V += damp * dV;
  }
  double worst[2] = {};
  for (const int pieces : {20, 40}) {
    Builder b(3);
    // The model's geometry is the taut line: the cable's pieces, longer than the line's, start slack: a negative tension stands
    // for the extra length, N = T0 + (EA + T0) (Ln - Lo) / Lo with Lo / (1 + T0 / EA) = L / pieces.
    const double chord = std::hypot(span, rise) / pieces, T0 = EA * (chord * pieces / L - 1.0);
    ASSERT_LT(T0, 0.0);
    std::vector<io::Tag> nodes;
    for (int i = 0; i <= pieces; ++i) nodes.push_back(b.node(span * i / pieces, 0.0, rise * i / pieces));
    b.fix(nodes.front()), b.fix(nodes.back());
    auto& g = b.group(ElementType::Cable, "cable");
    g.cable.EA = EA, g.cable.rho = 0.01, g.cable.tension = {T0};
    for (int i = 0; i < pieces; ++i) b.add(g, nodes[static_cast<std::size_t>(i)], nodes[static_cast<std::size_t>(i) + 1]);
    io::SimpleSeries s;
    s.tag = 1;
    b.m.simple_series.push_back(s);
    io::PlainPattern p;
    p.tag = 1, p.series = 1;
    for (int i = 1; i < pieces; ++i) p.node.push_back(nodes[static_cast<std::size_t>(i)]), p.dof.push_back(3), p.value.push_back(-w * L / pieces);
    b.m.plain_patterns.push_back(p);
    b.m.process.push_back({"1", "", io::PatternStep{1}});
    io::GravityStep grav;
    grav.tolerance = 1e-7;
    b.m.process.push_back({"2", "", grav});
    const auto rows = run(b.m, nodes);
    ASSERT_FALSE(rows.empty());
    double error = 0.0, sag = 0.0;
    for (int i = 0; i <= pieces; ++i) {
      double x, z;
      at(H, V, L * i / pieces, x, z);
      const auto k = static_cast<std::size_t>(i);
      const double dx = span * i / pieces + rows.back()[1 + 3 * k] - x, dz = rise * i / pieces + rows.back()[3 + 3 * k] - z;
      error = std::max(error, std::hypot(dx, dz));
      sag = std::max(sag, rise * i / pieces - z);
    }
    worst[pieces == 40] = error;
    std::printf("[ a hanging cable of %d pieces: within %.2e m of the catenary, sag %.2f m, H %.2f ]\n", pieces, error, sag, H);
  }
  EXPECT_LE(worst[1], 0.02);
  EXPECT_LE(worst[1], 0.35 * worst[0]) << "second order in the pieces' length";
}

// ---- A small suspension bridge ----

// A main cable on a parabola between two tower tops, hangers, and a deck on simple supports: 200 m in 20 panels. Its cables carry
// the dead load in the geometry of the model, so gravity moves nothing and leaves the deck without moments. Then a short pulse on the first
// antisymmetric shape, w_i = sin(2 pi i / n), and free vibration in an explicit stage. The cable does not stretch in this mode, so its
// nodes also move along the bridge, l du_i = -dz_i dw_i in panel i, which stretches nothing but turns the hangers: with the horizontal
// force H and the panel load P,
//   omega^2 = [sum_panels (H / l) (dw^2 + du^2) + sum_nodes (EI q^4 l w^2 + (P / h) u^2)] / [sum_nodes m_deck w^2 + m_cable (w^2 + u^2)],
// q = 2 sin(pi / n) / l the wave number of n panels, h the hangers' lengths.
struct Bridge {
  static constexpr int n = 20;
  static constexpr double l = 10.0, sag = 20.0, P = 500.0, EA = 2.0e7, EI = 2.0e6, lowest = 3.0;
  static double cable_z(int i) { const double s = 2.0 * i / n - 1.0; return lowest + sag * s * s; }
  Model m;
  std::vector<io::Tag> cable, deck;
  static double H() { return P * n * n * l / (8.0 * sag); }
  Bridge() {
    Builder b(6);
    b.m.materials.push_back({2, io::ElasticSection3dData{2.0e8, 0.2, EI / 2.0e8, EI / 2.0e8, 8.0e7, 0.01}, {}});
    for (int i = 0; i <= n; ++i) cable.push_back(b.node(i * l, 0.0, cable_z(i)));
    for (int i = 0; i <= n; ++i) deck.push_back(b.node(i * l, 0.0, 0.0));
    const auto hold = [&](io::Tag t, std::initializer_list<int> dofs) {
      for (const int d : dofs) b.m.fix.node.push_back(t), b.m.fix.dof.push_back(d);
    };
    for (int i = 0; i <= n; ++i) {
      // The nodes between cables alone: no rotations. Everything stays in the plane.
      const auto k = static_cast<std::size_t>(i);
      if (i == 0 || i == n) b.fix(cable[k]), hold(deck[k], {1, 2, 3, 4, 6});
      else hold(cable[k], {2, 4, 5, 6}), hold(deck[k], {2, 4, 6});
    }
    auto& main_cable = b.group(ElementType::Cable, "main cable");
    main_cable.cable.EA = EA, main_cable.cable.rho = 0.2;
    for (int i = 0; i < n; ++i) {
      const auto k = static_cast<std::size_t>(i);
      b.add(main_cable, cable[k], cable[k + 1]);
      main_cable.cable.tension.push_back(H() * std::hypot(l, cable_z(i + 1) - cable_z(i)) / l);
    }
    auto& hangers = b.group(ElementType::Cable, "hangers");
    hangers.cable.EA = 1.0e6, hangers.cable.rho = 0.02, hangers.cable.tension = {P};
    for (std::size_t k = 1; k < n; ++k) b.add(hangers, deck[k], cable[k]);
    auto& girder = b.group(ElementType::DispBeamColumn, "deck");
    girder.material = 2, girder.beam.transf = 0, girder.beam.vecxz = {0.0, 1.0, 0.0}, girder.beam.points = 3, girder.beam.density = 7.8;
    for (std::size_t k = 0; k < n; ++k) b.add(girder, deck[k], deck[k + 1]);
    for (std::size_t k = 1; k < n; ++k)
      for (const int d : {1, 3}) b.m.mass.node.push_back(deck[k]), b.m.mass.dof.push_back(d), b.m.mass.value.push_back(50.0);
    io::SimpleSeries s;
    s.tag = 1;
    b.m.simple_series.push_back(s);
    io::PlainPattern dead;
    dead.tag = 1, dead.series = 1;
    for (std::size_t k = 1; k < n; ++k) dead.node.push_back(deck[k]), dead.dof.push_back(3), dead.value.push_back(-P);
    b.m.plain_patterns.push_back(dead);
    b.m.process.push_back({"1", "", io::PatternStep{1}});
    b.m.process.push_back({"2", "", io::GravityStep{}});
    m = b.m;
  }
  static double frequency() {
    double K = 0.0, M = 0.0, w[n + 1], u[n + 1] = {}, seg[n];
    const double q = 2.0 * std::sin(kPi / n) / l;
    for (int i = 0; i <= n; ++i) w[i] = std::sin(2.0 * kPi * i / n);
    for (int i = 0; i < n; ++i) {
      const double dz = cable_z(i + 1) - cable_z(i), dw = w[i + 1] - w[i], du = -dz * dw / l;
      u[i + 1] = u[i] + du;
      K += H() / l * (dw * dw + du * du);
      seg[i] = 0.2 * std::hypot(l, dz);
    }
    for (int i = 1; i < n; ++i) {
      const double hanger = 0.5 * 0.02 * cable_z(i);
      K += EI * q * q * q * q * l * w[i] * w[i] + P / cable_z(i) * u[i] * u[i];
      M += (50.0 + 7.8 * 0.2 * l + hanger) * w[i] * w[i] + (0.5 * (seg[i - 1] + seg[i]) + hanger) * (w[i] * w[i] + u[i] * u[i]);
    }
    return std::sqrt(K / M) / (2.0 * kPi);
  }
};

TEST(CableLinkKernels, ASmallSuspensionBridge) {
  Bridge b;
  Model m = b.m;
  io::PathSeries pulse;
  pulse.tag = 2, pulse.dt = 0.05, pulse.values = {0.0, 1.0, 0.0, 0.0};
  m.time_series.push_back(pulse);
  io::PlainPattern push;
  push.tag = 2, push.series = 2;
  for (std::size_t k = 1; k < Bridge::n; ++k)
    push.node.push_back(b.deck[k]), push.dof.push_back(3), push.value.push_back(50.0 * std::sin(2.0 * kPi * static_cast<double>(k) / Bridge::n));
  m.plain_patterns.push_back(push);
  m.process.push_back({"3", "", io::PatternStep{2}});
  io::DynamicStep d;
  d.final_time = 24.0;
  m.process.push_back({"4", "", d});
  const auto rows = run(m, {b.deck[Bridge::n / 4], b.deck[Bridge::n / 2], b.deck[3 * Bridge::n / 4]});
  ASSERT_GT(rows.size(), 100u);
  EXPECT_LE(std::abs(rows[0][3]), 1e-6) << "the dead load is in balance: the deck stays";
  // The period from the quarter point's zero crossings.
  std::vector<double> crossings;
  double peak = 0.0, middle = 0.0;
  for (std::size_t k = 1; k < rows.size(); ++k) {
    peak = std::max(peak, std::abs(rows[k][3])), middle = std::max(middle, std::abs(rows[k][9]));
    if (rows[k][0] > 0.3 && rows[k - 1][3] < 0.0 && rows[k][3] >= 0.0)
      crossings.push_back(rows[k - 1][0] + (rows[k][0] - rows[k - 1][0]) * rows[k - 1][3] / (rows[k - 1][3] - rows[k][3]));
  }
  ASSERT_GE(crossings.size(), 3u);
  const double f = static_cast<double>(crossings.size() - 1) / (crossings.back() - crossings.front());
  const double want = Bridge::frequency();
  std::printf("[ suspension bridge: H %.0f, its first antisymmetric frequency %.5f Hz, theory %.5f; the quarter point moves %.3f m, "
              "the middle %.1e of it; %zu steps ]\n", Bridge::H(), f, want, peak, middle / peak, rows.size());
  EXPECT_NEAR(f, want, 1e-3 * want);
  EXPECT_LE(middle, 0.01 * peak);
}

// ---- What is refused ----

TEST(CableLinkKernels, Refusals) {
  const auto message = [](const Model& m) {
    try {
      io::check_supported(m, io::Capabilities{});
    } catch (const std::exception& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  EXPECT_EQ(message(net(3)), "");
  EXPECT_EQ(message(net(6)), "");
  const auto wrong = [&](int ndf, std::size_t group, const std::function<void(io::ElementGroup&)>& change, const char* text) {
    Model m = net(ndf);
    change(m.elements[group]);
    const auto what = message(m);
    EXPECT_NE(what.find(text), std::string::npos) << text << " | " << what;
  };
  wrong(3, 0, [](auto& g) { g.cable.EA = 0.0; }, "EA must be positive");
  wrong(3, 0, [](auto& g) { g.cable.rho = 0.0; }, "rho, the mass per length, must be positive");
  wrong(3, 0, [](auto& g) { g.cable.tension.pop_back(); }, "one tension, or one per element");
  wrong(3, 0, [](auto& g) { g.cable.tension = {-6.0e3}; }, "leaves it without stiffness");
  wrong(3, 2, [](auto& g) { g.link.laws[0] = {6, {1.0e3}}; }, "not Elastic, ElasticPP, Steel01, Steel02 or Hardening");
  wrong(3, 2, [](auto& g) { g.link.laws[2] = {0, {1.0e3, 10.0}}; }, "another modulus in compression");
  wrong(3, 2, [](auto& g) { g.link.directions[1] = 0; }, "is given twice");
  wrong(3, 2, [](auto& g) { g.link.directions[1] = 4; }, "is not one of its nodes'");
  wrong(3, 2, [](auto& g) { g.link.laws.pop_back(); }, "one law per direction");
  wrong(3, 2, [](auto& g) { g.link.y = g.link.x; }, "zero or parallel");
  wrong(3, 2, [](auto& g) { g.link.position = 1.5; }, "between 0 and 1");
  wrong(3, 3, [](auto& g) { g.link.directions = {1}; }, "across the line between its nodes");
  Model damped = net(6);
  io::UniformDampingRegion r;
  r.id = "1", r.ratio = 0.05, r.freq1 = 0.5, r.freq2 = 20.0, r.elements = {1};
  damped.uniform.push_back(r);
  EXPECT_NE(message(damped).find("Uniform damping"), std::string::npos) << message(damped);

  // Stiffness-proportional damping on a cable in an explicit stage, and local time stepping.
  Model m = net(3);
  damp(m, 0.0, 1e-4, 0.0, 0.0);
  m.process.push_back({"1", "", stage(Kind::Explicit, 1e-5, 2)});
  EXPECT_THROW(stage_of(m), std::runtime_error);
  Model lts = net(3);
  lts.process.push_back({"1", "", stage(Kind::Explicit, 1e-5, 2)});
  exec::RunOptions o;
  o.verbose = false, o.local_time_stepping = true;
  EXPECT_THROW(exec::run_model(lts, o), io::ModelError);
}

}  // namespace
