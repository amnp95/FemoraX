// Contacts whose forces are solved inside each explicit step (docs/design.md, "Contacts solved in the step"), against exact
// answers:
//   - a bar pressed against a stop: the wave's force; a bar that bounces off a stop; a bar that hits an equal one at rest;
//   - a block that friction holds, one that slides, across the axes of the contact too, and one that slides to rest;
//   - a rigid floor hit off its centre: the impulse of rigid bodies;
//   - the energy: what the contacts take out is what the model loses, step by step, and the time step is the bars' own;
//   - a contact that starts to act in a later stage; explicit stages one after the other; what is refused.

#include "exec/solved_contacts.hpp"
#include "shell_kernel_common.hpp"

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace {

using namespace femorax;
using namespace femorax::testing;
using Model = io::Model;
using io::ElementType;

struct Builder {
  Model m;
  int ndf;
  io::Tag element = 1;
  explicit Builder(int n = 3) : ndf(n) {
    m.materials.push_back({1, io::NoMaterialData{}, {}});
    m.materials.push_back({1, io::ElasticSection3dData{1.0, 1.0, 1.0, 1.0, 1.0, 1.0}, {}});
  }
  io::Tag node(double x, double y = 0.0, double z = 0.0) {
    m.nodes.tags.push_back(static_cast<io::Tag>(m.nodes.tags.size()) + 1);
    m.nodes.ndf.push_back(ndf);
    m.nodes.coords.insert(m.nodes.coords.end(), {x, y, z});
    return m.nodes.tags.back();
  }
  void fix(io::Tag n, int from = 1) {
    for (int d = from; d <= ndf; ++d) m.fix.node.push_back(n), m.fix.dof.push_back(d);
  }
  void mass(io::Tag n, double value, double rotary = 1.0) {
    for (int d = 1; d <= ndf; ++d) m.mass.node.push_back(n), m.mass.dof.push_back(d), m.mass.value.push_back(d <= 3 ? value : rotary);
  }
  // The contact of node `second` against node `first`, open by `gap` along the normal.
  void contact(io::Tag first, io::Tag second, std::array<double, 3> normal, double gap, double mu = 0.0) {
    io::ElementGroup g;
    g.id = "contact" + std::to_string(element), g.type = ElementType::NodeContact, g.material = 1;
    g.tags = {element++}, g.connectivity = {first, second};
    g.contact.orients = {normal}, g.contact.orient_of = {0}, g.contact.gaps = {gap}, g.contact.mu = mu;
    m.elements.push_back(g);
  }
  // A bar along x from x0, length 1, E = A = rho = 1 (so c = 1), free to move along x only.
  std::vector<io::Tag> bar(double x0, int n) {
    io::ElementGroup g;
    g.id = "bar" + std::to_string(element), g.type = ElementType::TrussSection, g.material = 1;
    g.truss.rho = 1.0, g.truss.node_ndf = ndf;
    std::vector<io::Tag> nodes;
    for (int i = 0; i <= n; ++i) nodes.push_back(node(x0 + static_cast<double>(i) / n)), fix(nodes.back(), 2);
    for (std::size_t i = 0; i + 1 < nodes.size(); ++i) {
      g.tags.push_back(element++);
      g.connectivity.insert(g.connectivity.end(), {nodes[i], nodes[i + 1]});
    }
    m.elements.push_back(g);
    return nodes;
  }
  // Forces on some DOFs, their history given every dt.
  void load(std::vector<io::Tag> nodes, std::vector<int> dofs, std::vector<double> values, double dt, std::vector<double> history) {
    const auto tag = static_cast<std::int32_t>(m.time_series.size()) + 1;
    io::PathSeries s;
    s.tag = tag, s.dt = dt, s.values = std::move(history), s.use_last = true;
    m.time_series.push_back(s);
    io::PlainPattern p;
    p.tag = 100 + tag, p.series = tag, p.node = std::move(nodes), p.dof = std::move(dofs), p.value = std::move(values);
    m.plain_patterns.push_back(p);
    m.process.push_back({"load" + std::to_string(tag), "", io::PatternStep{p.tag}});
  }
  // A bar brought to the speed v along x in the time T, without strain: the force of each node by its mass.
  void push(const std::vector<io::Tag>& bar, double v, double T) {
    const double each = v / T / static_cast<double>(bar.size() - 1);
    std::vector<double> f(bar.size(), each);
    f.front() = f.back() = 0.5 * each;
    load(bar, std::vector<int>(bar.size(), 1), f, T, {1.0, 1.0, 0.0});
    // PathSeries is linear between its values: off at T within a thousandth of it.
    auto& s = m.time_series.back();
    s.dt.reset(), s.time = {0.0, T, T * 1.001, 1e6}, s.values = {1.0, 1.0, 0.0, 0.0};
  }
  void steps(double dt, int n, io::Integrator integrator = io::Integrator::ExplicitDifference) {
    auto a = stage(Kind::Explicit, dt, n);
    a.integrator = integrator;
    m.process.push_back({"s" + std::to_string(m.process.size()), "", a});
  }
};

struct Result {
  exec::RunReport report;
  std::vector<std::vector<double>> rows;  // the time, then three (six) displacements of every node
  double u(std::size_t row, io::Tag node, int dof, int ndf = 3) const {
    return rows[row][1 + static_cast<std::size_t>(node - 1) * static_cast<std::size_t>(ndf) + static_cast<std::size_t>(dof)];
  }
};

Result run_all(Model m, double tolerance = 1e-12, int sweeps = 2000) {
  io::NodeRecorder nr;
  nr.file = temp_file("contact.txt"), nr.response = io::NodeResponse::Disp, nr.time = true, nr.precision = 17;
  nr.nodes = m.nodes.tags;
  for (int d = 1; d <= m.nodes.ndf[0]; ++d) nr.dofs.push_back(d);
  m.recorders.push_back({"disp", nr, {}});
  m.process.insert(m.process.begin(), {"recorder", "", io::RecorderStep{"disp"}});
  exec::RunOptions o;
  o.verbose = false, o.contact_tolerance = tolerance, o.contact_sweeps = sweeps;
  Result r;
  r.report = exec::run_model(m, o);
  std::ifstream in(nr.file);
  for (std::string line; std::getline(in, line);) {
    std::istringstream s(line);
    std::vector<double> row;
    for (double x; s >> x;) row.push_back(x);
    if (!row.empty()) r.rows.push_back(row);
  }
  return r;
}

// The energy of a bar between two recorded steps, which explicit difference keeps exactly without outside forces:
// v M v / 2 at the middle and u K u' / 2 with the displacements at both.
double energy(const Result& r, std::size_t row, const std::vector<io::Tag>& bar) {
  const double h = 1.0 / static_cast<double>(bar.size() - 1), dt = r.rows[row + 1][0] - r.rows[row][0];
  double e = 0.0;
  for (std::size_t i = 0; i < bar.size(); ++i) {
    const double v = (r.u(row + 1, bar[i], 0) - r.u(row, bar[i], 0)) / dt;
    e += 0.5 * (i == 0 || i + 1 == bar.size() ? 0.5 : 1.0) * h * v * v;
    if (i + 1 < bar.size())
      e += 0.5 / h * (r.u(row, bar[i + 1], 0) - r.u(row, bar[i], 0)) * (r.u(row + 1, bar[i + 1], 0) - r.u(row + 1, bar[i], 0));
  }
  return e;
}
double mean_velocity(const Result& r, std::size_t row, const std::vector<io::Tag>& bar) {
  const double dt = r.rows[row + 1][0] - r.rows[row][0];
  double p = 0.0;
  for (std::size_t i = 0; i < bar.size(); ++i)
    p += (i == 0 || i + 1 == bar.size() ? 0.5 : 1.0) * (r.u(row + 1, bar[i], 0) - r.u(row, bar[i], 0)) / dt;
  return p / static_cast<double>(bar.size() - 1);
}

// ---- Along the normal ----

// A bar that touches a stop, pressed at its other end from t = 0 on by P: the stop feels nothing until the wave arrives at
// t = 1, then 2 P until t = 3, then nothing until t = 5. No stiffness to choose, the bar's own time step.
TEST(SolvedContacts, ABarPressedAgainstAStopFeelsTheWave) {
  const auto force_at = [](int n, double t) {
    Builder b;
    const auto stop = b.node(0.0);
    b.fix(stop);
    const auto bar = b.bar(0.0, n);
    b.contact(stop, bar.front(), {1.0, 0.0, 0.0}, 0.0);
    b.load({bar.back()}, {1}, {-0.5}, 1.0, {1.0, 1.0});
    const double dt = 0.9 / n;
    b.steps(dt, static_cast<int>(std::lround(t / dt)));
    const auto r = run_all(b.m);
    EXPECT_NEAR(r.report.stages[0].critical_dt, 1.0 / n, 1e-12);  // the bar's own
    return r.report.stages[0].contact_forces[0];
  };
  EXPECT_EQ(force_at(100, 0.7), 0.0);
  double worst = 0.0;
  for (const double t : {1.6, 1.8, 2.0, 2.2, 2.4, 2.6}) worst = std::max(worst, std::abs(force_at(100, t) - 1.0));
  double after = 0.0;
  for (const double t : {3.6, 3.8, 4.0, 4.2}) after = std::max(after, std::abs(force_at(100, t)));
  std::printf("[ pressed against a stop: the force within %.2e of 2 P while it lasts, within %.2e of zero after ]\n", worst, after);
  EXPECT_LT(worst, 0.02);
  EXPECT_LT(after, 0.05);
}

// A bar of speed v hits a stop: it presses on it with rho c v A for the time 2 L / c and leaves with the speed v. What the
// contact takes out is the energy of a node that stops within one step: it goes with the size of the elements.
TEST(SolvedContacts, ABarBouncesOffAStop) {
  const double v = 0.02, T = 0.5, gap = 0.5 * v * T + 0.1 * v;  // hits at t = 0.6, 0.1 after the push
  double loss[2];
  int k = 0;
  for (const int n : {50, 200}) {
    Builder b;
    const auto stop = b.node(-gap);
    b.fix(stop);
    const auto bar = b.bar(0.0, n);
    b.contact(stop, bar.front(), {1.0, 0.0, 0.0}, gap);
    b.push(bar, -v, T);
    const double dt = 0.9 / n;
    const auto r = [&](double t) { Builder c = b; c.steps(dt, static_cast<int>(std::lround(t / dt))); return run_all(c.m); };
    const auto during = r(1.6), end = r(3.4);
    const auto row = [&](double t) { return static_cast<std::size_t>(std::lround(t / dt)); };
    const double speed = -mean_velocity(end, row(0.55), bar);  // the push lasts a whole number of steps
    EXPECT_NEAR(speed, v, 2.0 * dt * v);
    EXPECT_NEAR(during.report.stages[0].contact_forces[0], speed, 0.02 * v);
    const double before = energy(end, row(0.55), bar), after = energy(end, row(3.3), bar);
    const auto& st = end.report.stages[0];
    EXPECT_NEAR(mean_velocity(end, row(3.3), bar), speed, 0.02 * v);
    EXPECT_NEAR(st.contact_impact_loss, before - after, 1e-9 * before);
    EXPECT_GE(st.contact_impact_loss, 0.0);
    EXPECT_LT(st.contact_overlap, 1e-14);
    loss[k++] = (before - after) / before;
  }
  std::printf("[ a bar bounces: energy lost %.3f %% with 50 elements, %.3f %% with 200 ]\n", 100 * loss[0], 100 * loss[1]);
  EXPECT_LT(loss[0], 0.03);
  EXPECT_LT(loss[1], 0.35 * loss[0]);
}

// A bar of speed v hits an equal one at rest: the force is rho c v A / 2 for 2 L / c; then the first one rests and the second
// one moves with v.
TEST(SolvedContacts, ABarHitsAnEqualOne) {
  const double v = 0.02, T = 0.5, gap = 0.5 * v * T + 0.1 * v;
  const int n = 200;
  Builder b;
  const auto first = b.bar(0.0, n), second = b.bar(1.0 + gap, n);
  b.contact(first.back(), second.front(), {1.0, 0.0, 0.0}, gap);
  b.push(first, v, T);
  const double dt = 0.9 / n;
  const auto row = [&](double t) { return static_cast<std::size_t>(std::lround(t / dt)); };
  Builder c = b;
  c.steps(dt, static_cast<int>(row(1.6)));
  EXPECT_NEAR(run_all(c.m).report.stages[0].contact_forces[0], 0.5 * v, 0.015 * v);
  b.steps(dt, static_cast<int>(row(3.4)));
  const auto r = run_all(b.m);
  const double before = mean_velocity(r, row(0.55), first);
  const double v1 = mean_velocity(r, row(3.3), first), v2 = mean_velocity(r, row(3.3), second);
  std::printf("[ a bar hits an equal one: speeds after %.4f and %.4f of the speed before ]\n", v1 / before, v2 / before);
  EXPECT_NEAR(v1 + v2, before, 1e-12);
  EXPECT_NEAR(v1, 0.0, 0.01 * v);
  const double lost = energy(r, row(0.55), first) - energy(r, row(3.3), first) - energy(r, row(3.3), second);
  EXPECT_NEAR(r.report.stages[0].contact_impact_loss, lost, 1e-9 * v * v);
}

// ---- Friction ----

// A block of 2 t under its weight on a contact with mu = 0.5, pushed sideways.
struct Block : Builder {
  static constexpr double M = 2.0, g = 9.81, mu = 0.5;
  io::Tag ground, block;
  Block() {
    ground = node(0.0), block = node(0.0);
    fix(ground), mass(block, M);
    contact(ground, block, {0.0, 0.0, 1.0}, 0.0, mu);
    load({block}, {3}, {-M * g}, 1.0, {1.0, 1.0});
  }
};

TEST(SolvedContacts, ABlockSticksBelowTheFrictionLimit) {
  Block b;
  b.load({b.block, b.block}, {1, 2}, {0.99 * 0.6 * b.mu * b.M * b.g, -0.99 * 0.8 * b.mu * b.M * b.g}, 1.0, {1.0, 1.0});
  b.steps(1e-3, 1000);
  const auto r = run_all(b.m);
  const std::size_t last = r.rows.size() - 1;
  for (int d = 0; d < 3; ++d) EXPECT_LT(std::abs(r.u(last, b.block, d)), 1e-13);
  const auto& st = r.report.stages[0];
  EXPECT_NEAR(st.contact_forces[0], b.M * b.g, 1e-10);
  EXPECT_NEAR(std::hypot(st.contact_forces[1], st.contact_forces[2]), 0.99 * b.mu * b.M * b.g, 1e-10);
  EXPECT_EQ(st.contacts_closed, 1);
  EXPECT_EQ(st.contacts_sliding, 0);
}

// Pushed with 1.5 times what friction holds, along a direction between the contact's axes: it moves along it with the
// acceleration 0.5 mu g.
TEST(SolvedContacts, ABlockSlidesAboveIt) {
  Block b;
  const double F = 1.5 * b.mu * b.M * b.g;
  b.load({b.block, b.block}, {1, 2}, {0.6 * F, -0.8 * F}, 1.0, {1.0, 1.0});
  b.steps(1e-4, 5000);
  const auto r = run_all(b.m);
  const std::size_t last = r.rows.size() - 1;
  const double t = r.rows[last][0], want = 0.5 * 0.5 * b.mu * b.g * t * t;
  const double x = r.u(last, b.block, 0), y = r.u(last, b.block, 1);
  std::printf("[ a block slides %.6f m, exact %.6f ]\n", std::hypot(x, y), want);
  EXPECT_NEAR(std::hypot(x, y), want, 5e-4 * want);
  EXPECT_NEAR(y / x, -4.0 / 3.0, 1e-9);
  const auto& st = r.report.stages[0];
  EXPECT_EQ(st.contacts_sliding, 1);
  EXPECT_NEAR(st.contact_friction_loss, b.mu * b.M * b.g * std::hypot(x, y), 1e-3 * b.mu * b.M * b.g * want);
}

// Pushed for a while and then left: friction brings it to rest after v^2 / (2 mu g) more, and it stays there.
TEST(SolvedContacts, ABlockSlidesToRest) {
  Block b;
  const double a = 0.8 * b.mu * b.g, T = 0.2, dt = 1e-4;
  b.load({b.block}, {1}, {b.M * (a + b.mu * b.g)}, 1.0, {1.0});
  auto& s = b.m.time_series.back();
  s.dt.reset(), s.time = {0.0, T, T * 1.0001, 1e6}, s.values = {1.0, 1.0, 0.0, 0.0};
  b.steps(dt, 6000);
  const auto r = run_all(b.m);
  const double want = 0.5 * a * T * T + 0.5 * a * T * a * T / (b.mu * b.g);
  const std::size_t last = r.rows.size() - 1;
  std::printf("[ a block slides to rest after %.6f m, exact %.6f ]\n", r.u(last, b.block, 0), want);
  EXPECT_NEAR(r.u(last, b.block, 0), want, 1e-3 * want);
  EXPECT_NEAR(r.u(last, b.block, 0), r.u(last - 1000, b.block, 0), 1e-13);  // at rest for the last 0.1 s
  EXPECT_NEAR(std::hypot(r.report.stages[0].contact_forces[1], r.report.stages[0].contact_forces[2]), 0.0, 1e-9);
}

// ---- Rigid floors ----

// A mass hits the edge of a free rigid floor (mass, inertia, the edge off its centre): they go on together there, with the
// impulse of rigid bodies p = v / (1 / m + 1 / M + e^2 / I).
TEST(SolvedContacts, AMassHitsARigidFloorOffItsCentre) {
  const double m1 = 0.7, M = 3.0, I = 1.9, e = 1.25, v = 0.4, T = 0.1, gap = 0.5 * v * T + 0.05;
  Builder b(6);
  const auto centre = b.node(0.0, 0.0), edge = b.node(-1.0, e), other = b.node(1.0, -0.5), mass = b.node(-1.0 - gap, e);
  for (const auto n : {centre, edge, other, mass})
    for (const int d : {3, 4, 5}) b.m.fix.node.push_back(n), b.m.fix.dof.push_back(d);
  b.mass(centre, M, I), b.mass(mass, m1, 1.0);
  io::RigidDiaphragm rd;
  rd.perp = 3, rd.master = centre, rd.slaves = {edge, other};
  b.m.rigid_diaphragms.push_back(rd);
  b.contact(mass, edge, {1.0, 0.0, 0.0}, gap);
  b.load({mass}, {1}, {m1 * v / T}, 1.0, {1.0});
  auto& s = b.m.time_series.back();
  s.dt.reset(), s.time = {0.0, T, T * 1.0001, 1e6}, s.values = {1.0, 1.0, 0.0, 0.0};
  const double dt = 1e-3;
  b.steps(dt, 400);
  const auto r = run_all(b.m);
  const std::size_t row = 380;
  const auto velocity = [&](std::size_t at, io::Tag n, int d) { return (r.u(at + 1, n, d, 6) - r.u(at, n, d, 6)) / dt; };
  const double before = velocity(110, mass, 0);
  EXPECT_NEAR(before, v, 6e-3 * v);  // the push acts from the first force evaluation on
  const double p = before / (1.0 / m1 + 1.0 / M + e * e / I);
  EXPECT_NEAR(velocity(row, mass, 0), before - p / m1, 1e-12);
  EXPECT_NEAR(velocity(row, centre, 0), p / M, 1e-12);
  EXPECT_NEAR(velocity(row, centre, 5), -p * e / I, 1e-12);
  EXPECT_NEAR(velocity(row, edge, 0), velocity(row, mass, 0), 1e-12);
}

// ---- Stages ----

// Two explicit stages with different steps, a contact pressed all the while, and one that starts to act in between, at the
// place the block then has.
TEST(SolvedContacts, StagesAndActivation) {
  Block b;
  const double F = 1.2 * b.mu * b.M * b.g;
  b.load({b.block}, {1}, {F}, 1.0, {1.0, 1.0});
  const auto wall = b.node(1.0);
  b.fix(wall);
  b.contact(b.block, wall, {1.0, 0.0, 0.0}, 0.01);
  b.steps(1e-3, 400), b.steps(4e-4, 100);
  io::ActivationStep on;
  on.elements = {2};
  b.m.process.push_back({"on", "", on});
  b.steps(1e-3, 400);
  const auto r = run_all(b.m);
  const double a = 0.2 * b.mu * b.g;
  std::size_t first = 0;
  while (first < r.rows.size() && r.rows[first][0] < 0.44 - 1e-9) ++first;
  ASSERT_LT(first, r.rows.size());
  EXPECT_NEAR(r.u(first, b.block, 0), 0.5 * a * 0.44 * 0.44, 0.01 * a * 0.44 * 0.44);
  const std::size_t last = r.rows.size() - 1;
  EXPECT_NEAR(r.u(last, b.block, 0), r.u(first, b.block, 0) + 0.01, 1e-12);  // it went the gap further, and stays
  for (std::size_t i = 0; i < r.rows.size(); ++i) ASSERT_LT(std::abs(r.u(i, b.block, 2)), 1e-13) << i;
  EXPECT_NEAR(r.report.stages[2].contact_forces[3], F - b.mu * b.M * b.g, 1e-5 * b.M * b.g);  // friction still holds what it can
  EXPECT_EQ(r.report.stages[1].contacts, 1);
  EXPECT_EQ(r.report.stages[2].contacts, 2);
}

TEST(SolvedContacts, WhatIsRefused) {
  Block central;
  central.steps(1e-3, 2, io::Integrator::CentralDifference);
  EXPECT_THROW(run_all(central.m), io::UnsupportedComponent);
  Block newton;
  newton.m.process.push_back({"n", "", stage(Kind::Newmark, 1e-3, 2)});
  EXPECT_THROW(run_all(newton.m), io::UnsupportedComponent);
  Builder overlap;
  const auto p = overlap.node(0.0), q = overlap.node(0.0);
  overlap.fix(p), overlap.mass(q, 1.0);
  overlap.contact(p, q, {1.0, 0.0, 0.0}, -0.1);
  overlap.steps(1e-3, 2);
  EXPECT_THROW(run_all(overlap.m), io::ModelError);
}

}  // namespace
