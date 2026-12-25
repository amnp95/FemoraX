// Uniform damping of shells (physics/damping/uniform_damped_shell.hpp): single FourNodeShell and ThreeNodeShell elements with an
// elastic section, with yielding bars and with cracking concrete, against OpenSees' ASDShellQ4 and ASDShellT3 (reference driver
// tests/reference/drivers/damped_shell_element.cpp), against a filter on every nodal force, and against their own derivatives.

#include "physics/damping/uniform_damped_shell.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "compile/uniform_damping_fit.hpp"
#include "physics/elements/four_node_shell.hpp"
#include "physics/elements/three_node_shell.hpp"
#include "physics/sections/elastic_shell_section.hpp"
#include "shell_element_common.hpp"

namespace {

using namespace femorax;
using namespace femorax::test;

using Layered = LayeredShellSection<16>;
template <class Sec>
using Damped = UniformDampedShellSection<Sec, 8>;
static_assert(ExplicitElement<FourNodeShell<Damped<Layered>>> && PrecomputedElement<ThreeNodeShell<Damped<ElasticShellSection>>>);

template <class Sec>
void set_section(const ReferenceFile& ref, typename Sec::Params& p) {
  if constexpr (std::is_same_v<Sec, Layered>) {
    p = layered_section<16>(ref);
  } else {
    const auto v = ref.values("params");
    p = {v[0], v[1], v[2], v[3], v[4]};
  }
}

struct Worst {
  double force = 0, tangent = 0, rayleigh = 0, drilling = 0;
};

// E: the element with the damped section.
template <class E, class Sec>
void follow_opensees(const std::string& name, Worst& worst) {
  constexpr int ND = E::NDOF;
  SCOPED_TRACE(name);
  const auto files = reference_files("element", name + "_path");
  ASSERT_EQ(files.size(), 1u);
  const ReferenceFile ref = read_reference(files[0]), tan = read_reference(reference_files("element", name + "_tangent").at(0));
  EXPECT_EQ(ref.header.at("opensees_commit"), opensees_tetrahedra_commit);
  const auto rayleigh = ref.values("rayleigh"), uniform = ref.values("uniform");
  typename E::Params p;
  double xe[E::NNODE][3];
  element_shape<E>(ref, p, xe);
  set_section<Sec>(ref, p.mat.mat);
  ASSERT_TRUE(uniform_damping_fit(uniform[1], uniform[2], 0.05, p.mat.fl));
  p.mat.eta = uniform_damping_eta(uniform[0]);
  p.mat.ta = uniform[3], p.mat.td = uniform[4];
  const auto at = [](const ReferenceFile& r, const char* c) { return static_cast<std::size_t>(r.column(c)); };
  double largest = 0.0;
  for (const auto& row : ref.rows) largest = std::max(largest, max_abs(&row[at(ref, "f0")], ND));
  State<E> state;
  // OpenSees does not damp the quad's drilling stiffness: its filter, OpenSees' own form, on that part of the force.
  std::vector<double> drill_a(static_cast<std::size_t>(ND * (kUniformDampingMaxFilters + 2)), 0.0), drill_b(drill_a);
  const int parts = name.find("concrete") != std::string::npos ? 10 : 1;
  std::vector<double> last(ND, 0.0), between(ND), zero(ND, 0.0);
  double before = 0.0;
  std::size_t next = 0;
  for (const auto& row : ref.rows) {
    const double *u = &row[at(ref, "u0")], *f = &row[at(ref, "f0")], *r = &row[at(ref, "r0")], now = row[at(ref, "time")];
    const double dt = (now - before) / parts;
    double fe[ND], qd[ND];
    Rayleigh damp;
    for (int part = 1; part <= parts; ++part) {
      for (std::size_t i = 0; i < ND; ++i) between[i] = part == parts ? u[i] : last[i] + (u[i] - last[i]) * part / parts;
      damp.step.t = part == parts ? now : before + part * dt, damp.step.dT = dt, damp.step.dynamic = 1;
      E::template compute<false>(p, damp, xe, between.data(), zero.data(), state.committed(), state.trial(), fe, nullptr);
      if (part < parts) state.commit();
    }
    const UniformDampingStep s{true, now, dt, p.mat.ta, p.mat.td, 1.0};
    uniform_damping_update<ND>(p.mat.fl, p.mat.eta, s, {drill_a.data(), 1}, {drill_b.data(), 1}, r, qd);
    std::swap(drill_a, drill_b);
    for (int i = 0; i < ND; ++i) {
      worst.force = std::max(worst.force, std::fabs(fe[i] - f[i] - qd[i]) / largest);
      worst.drilling = std::max(worst.drilling, std::fabs(qd[i]) / largest);
    }
    if (next < tan.rows.size() && tan.rows[next][0] == row[0]) {
      const auto& t = tan.rows[next++];
      const double *v = &t[at(tan, "v0")], *K0 = &t[at(tan, "K0")], *Kr = &t[at(tan, "Kr0")], *d0 = &t[at(tan, "d0")];
      const double km = uniform_damping_stiffness_multiplier(p.mat.fl, p.mat.eta, s);
      double K[ND][ND], fd[ND];
      std::vector<double> want(ND * ND), d(d0, d0 + ND);
      for (std::size_t i = 0; i < ND * ND; ++i) want[i] = K0[i] + (km - 1.0) * Kr[i];
      for (std::size_t i = 0; i < ND; ++i)
        for (std::size_t j = 0; j < ND; ++j) d[i] += (rayleigh[1] + rayleigh[2]) * (km - 1.0) * Kr[i * ND + j] * v[j];
      Rayleigh both = damp;  // OpenSees multiplies the initial stiffness by km too
      both.betaK = rayleigh[1], both.betaKinit = rayleigh[2] * km;
      E::template compute<true>(p, both, xe, u, v, state.committed(), state.trial(), fd, K);
      for (int i = 0; i < ND; ++i) fd[i] -= fe[i];
      worst.tangent = std::max(worst.tangent, worst_off(&K[0][0], want.data(), ND * ND));
      worst.rayleigh = std::max(worst.rayleigh, worst_off(fd, d.data(), ND));
    }
    state.commit();
    std::copy_n(u, ND, last.begin());
    before = now;
  }
  EXPECT_EQ(next, tan.rows.size());
}

TEST(DampedShells, FollowOpenSees) {
  const auto check = [](const char* what, const Worst& w, double tolerance) {
    std::printf("  %-22s force %.1e, tangent %.1e, Rayleigh damping %.1e; the drilling stiffness's damping %.1e of the force\n", what,
                w.force, w.tangent, w.rayleigh, w.drilling);
    for (const double off : {w.force, w.tangent, w.rayleigh}) EXPECT_LE(off, tolerance) << what;
  };
  Worst a, b, c, d, e;
  follow_opensees<FourNodeShell<Damped<ElasticShellSection>>, ElasticShellSection>("DampedShellQ4_warped_slab", a);
  check("quad, elastic", a, 1e-13);
  follow_opensees<FourNodeShell<Damped<Layered>>, Layered>("DampedShellQ4_warped_wall", b);
  check("quad, yielding bars", b, 1e-10);
  follow_opensees<ThreeNodeShell<Damped<ElasticShellSection>>, ElasticShellSection>("DampedShellT3_skew_slab", c);
  check("triangle, elastic", c, 1e-13);
  follow_opensees<ThreeNodeShell<Damped<Layered>>, Layered>("DampedShellT3_skew_wall", d);
  check("triangle, yielding bars", d, 1e-12);
  follow_opensees<ThreeNodeShell<Damped<Layered>>, Layered>("DampedShellT3_skew_concrete", e);
  check("triangle, concrete", e, 3e-9);
}

template <class Sec>
typename Sec::Params section() {
  if constexpr (std::is_same_v<Sec, Layered>) return wall_with_bars<16>(0.02);
  else return {3.0e7, 0.2, 0.2, 2.4, 0.7};
}
template <class E, class Sec>
typename E::Params damped_params() {
  typename E::Params p;
  p.mat.mat = section<Sec>();
  p.axis[1] = 1.0;
  EXPECT_TRUE(uniform_damping_fit_femorax(0.05, 0.5, 20.0, 0.05, p.mat.fl));
  EXPECT_GT(p.mat.fl.kcorr, 0.0);
  p.mat.eta = uniform_damping_eta(0.05);
  return p;
}

// With FemoraX's fit: the undamped element's force plus OpenSees' filter on each of its nodal forces, less the stiffness
// correction on what they changed since the damping started to act. The last node's follow from equilibrium alone.
template <template <class> class Shell, class Sec>
void check_against_filters_on_every_force(const char* what) {
  using E = Shell<Damped<Sec>>;
  using Plain = Shell<Sec>;
  constexpr int ND = E::NDOF;
  const auto p = damped_params<E, Sec>();
  typename Plain::Params q;
  q.mat = p.mat.mat, q.axis[1] = 1.0;
  Random random;
  State<E> state;
  std::vector<double> plain_a(Plain::NSTATE + 1, 0.0), plain_b(plain_a), a(ND * (kUniformDampingMaxFilters + 2), 0.0), b(a);
  std::vector<double> u(ND, 0.0), du(ND), zero(ND, 0.0), acting(ND, 0.0), committed(ND, 0.0);
  constexpr int PS = Plain::NSTATE / Plain::NGP;
  double worst = 0.0, largest = 0.0, damping = 0.0, t = 0.0;
  auto pp = p;
  pp.mat.ta = 0.035, pp.mat.td = 0.35;
  for (int k = 1; k <= 45; ++k) {
    // Five static steps, dynamic ones (the first before ta, the last after td), one of no length.
    const bool dynamic = k > 5, still = k == 20;
    const double dt = still ? 0.0 : dynamic ? 0.01 : 0.0;
    t += dt;
    for (std::size_t i = 0; i < ND; ++i) u[i] += (i % 6 < 3 ? 6e-4 : 1e-3) * random();
    double f[ND], g[ND], qd[ND];
    Plain::template compute<false>(q, Rayleigh{}, kWarped, u.data(), zero.data(), {plain_a.data(), 1, PS}, {plain_b.data(), 1, PS}, f, nullptr);
    Rayleigh damp;
    damp.step.t = t, damp.step.dT = dt, damp.step.dynamic = dynamic;
    E::template compute<false>(pp, damp, kWarped, u.data(), zero.data(), state.committed(), state.trial(), g, nullptr);
    uniform_damping_update<ND>(p.mat.fl, p.mat.eta, {dynamic, t, dt, pp.mat.ta, pp.mat.td, 1.0}, {a.data(), 1}, {b.data(), 1}, f, qd);
    const bool acts = dynamic && t > pp.mat.ta && t < pp.mat.td;
    for (std::size_t i = 0; i < ND; ++i) {
      const double now = still ? committed[i] : f[i];
      if (!acts && t <= pp.mat.ta) acting[i] = f[i];
      const double want = f[i] + qd[i] - (acts ? p.mat.fl.kcorr * (now - acting[i]) : 0.0);
      if (!acts) {
        EXPECT_EQ(g[i], f[i]) << "step " << k;
      }
      worst = std::max(worst, std::fabs(g[i] - want));
      damping = std::max(damping, std::fabs(want - f[i]));
      largest = std::max(largest, std::fabs(f[i]));
      if (!still) committed[i] = f[i];
    }
    if (still) continue;  // thrown away
    state.commit();
    std::swap(plain_a, plain_b);
    std::swap(a, b);
  }
  std::printf("  %-22s within %.1e of the largest force; the damping up to %.2f of it\n", what, worst / largest, damping / largest);
  EXPECT_LE(worst, 1e-13 * largest);
  EXPECT_GT(damping, 0.02 * largest);
}

TEST(DampedShells, EveryNodalForceIsFiltered) {
  check_against_filters_on_every_force<FourNodeShell, ElasticShellSection>("quad, elastic");
  check_against_filters_on_every_force<ThreeNodeShell, ElasticShellSection>("triangle, elastic");
  check_against_filters_on_every_force<FourNodeShell, Layered>("quad, yielding bars");
  check_against_filters_on_every_force<ThreeNodeShell, Layered>("triangle, yielding bars");
}

// In a damped step: the tangent is the force's derivative; Rayleigh's damping forces and the matrix-free operator (stored for
// layered sections) follow from it; the lanes give the same bits; the stable step is the undamped one's over the square root of
// the stiffest response.
template <template <class> class Shell, class Sec>
void check_tangent(const char* what) {
  using E = Shell<Damped<Sec>>;
  using Plain = Shell<Sec>;
  constexpr int ND = E::NDOF;
  auto p = damped_params<E, Sec>();
  p.explicitMass = 1;
  Random random;
  State<E> state;
  std::vector<double> u(ND), v(ND), zero(ND, 0.0);
  Rayleigh step;
  step.step.dT = 0.004, step.step.dynamic = 1;
  double f[ND], g[ND], K[ND][ND], unused[ND][ND];
  for (int k = 1; k <= 2; ++k) {
    step.step.t = 0.004 * k;
    for (std::size_t i = 0; i < ND; ++i) u[i] = k * (i % 6 < 3 ? 5e-3 : 8e-3) * random(), v[i] = 0.1 * random();
    E::template compute<true>(p, step, kWarped, u.data(), zero.data(), state.committed(), state.trial(), f, K);
    if (k == 1) state.commit();
  }
  const auto force = [&](const Rayleigh& damp, double* to) {
    E::template compute<false>(p, damp, kWarped, u.data(), v.data(), state.committed(), state.trial(), to, nullptr);
  };
  const double size = max_abs(&K[0][0], ND * ND);
  double derivative = 0.0;
  for (std::size_t j = 0; j < ND; ++j) {
    const double d = 1e-8, at = u[j];
    double up[ND], down[ND];
    u[j] = at + d, force(step, up);
    u[j] = at - d, force(step, down);
    u[j] = at;
    for (std::size_t i = 0; i < ND; ++i) derivative = std::max(derivative, std::fabs((up[i] - down[i]) / (2.0 * d) - K[i][j]) / size);
  }
  // C v from the damping forces and from the operator; K x and its diagonal.
  Rayleigh damp = step;
  damp.alphaM = 0.7, damp.betaK = 2e-3, damp.betaKinit = 5e-4, damp.betaKcomm = 1e-4;
  double still[ND], y[ND];
  force(step, still);
  E::template compute<true>(p, damp, kWarped, u.data(), v.data(), state.committed(), state.trial(), f, unused);
  force(damp, g);
  double rayleigh = worst_off(g, f, ND), stored = 0.0;
  for (std::size_t i = 0; i < ND; ++i) f[i] -= still[i];
  std::vector<double> pre(E::NPRECOMPUTED);
  E::precompute(p, kWarped, {pre.data(), 1});
  const auto apply = [&](const OperatorCoefficients& k, bool diagonal) {
    if constexpr (requires { E::NTANGENT; }) {
      std::vector<double> T(E::NTANGENT);
      State<E> other = state;
      E::store_tangent_pre(p, step.step, {pre.data(), 1}, u.data(), state.committed(), other.trial(), {T.data(), 1});
      force(step, still);
      EXPECT_EQ(other.b, state.b) << "store_tangent leaves the force's trial state";
      E::operator_apply_stored_pre(p, damp, k, {pre.data(), 1}, {T.data(), 1}, v.data(), diagonal, y);
    } else {
      E::operator_apply_pre(p, damp, k, {pre.data(), 1}, v.data(), diagonal, y);
    }
  };
  apply({0.0, 1.0, 0.0, false}, false);
  rayleigh = std::max(rayleigh, worst_off(y, f, ND));
  apply({1.3, 0.0, 0.0, false}, false);
  for (std::size_t i = 0; i < ND; ++i) {
    g[i] = 0.0;
    for (std::size_t j = 0; j < ND; ++j) g[i] += 1.3 * K[i][j] * v[j];
  }
  stored = worst_off(y, g, ND);
  apply({1.3, 0.0, 0.0, false}, true);
  for (std::size_t i = 0; i < ND; ++i) g[i] = 1.3 * K[i][i];
  stored = std::max(stored, worst_off(y, g, ND));
  if constexpr (requires { E::NTANGENT; }) {
    std::vector<double> work(E::Material::NWORK);
    State<E> other = state;
    E::template compute_lanes<false>(ReversedInner{}, work.data(), p, damp, {pre.data(), 1}, u.data(), v.data(), state.committed(),
                                     other.trial(), g, nullptr);
    force(damp, y);
    for (int i = 0; i < ND; ++i) EXPECT_EQ(g[i], y[i]);
    EXPECT_EQ(other.b, state.b);
  }
  typename Plain::Params q;
  q.mat = p.mat.mat, q.axis[1] = 1.0, q.explicitMass = 1;
  std::vector<double> fresh(static_cast<std::size_t>(E::NSTATE), 0.0);
  double sum = 1.0 - p.mat.fl.kcorr;
  for (int i = 0; i < p.mat.fl.nFilter; ++i) sum += 2.0 * p.mat.eta * p.mat.fl.alpha[i];
  const auto scheme = ExplicitScheme::CentralDifference;
  const double dt = E::critical_dt(p, Rayleigh{}, scheme, kWarped, {fresh.data(), 1, E::POINT_STATE}),
               dt0 = Plain::critical_dt(q, Rayleigh{}, scheme, kWarped, {fresh.data(), 1, Plain::NSTATE / Plain::NGP});
  std::printf("  %-22s tangent within %.1e of differences, Rayleigh damping %.1e, operator %.1e; stable step %.3f of the undamped\n",
              what, derivative, rayleigh, stored, dt / dt0);
  EXPECT_LE(derivative, 1e-7);
  EXPECT_LE(rayleigh, 1e-11);
  EXPECT_LE(stored, 1e-12);
  EXPECT_NEAR(dt * std::sqrt(sum), dt0, 1e-12 * dt0);
}

TEST(DampedShells, TangentOperatorAndStableStep) {
  check_tangent<FourNodeShell, ElasticShellSection>("quad, elastic");
  check_tangent<ThreeNodeShell, ElasticShellSection>("triangle, elastic");
  check_tangent<FourNodeShell, Layered>("quad, yielding bars");
  check_tangent<ThreeNodeShell, Layered>("triangle, yielding bars");
}

}  // namespace
