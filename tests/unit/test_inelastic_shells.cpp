// FourNodeShell and ThreeNodeShell with sections that have a history (InelasticShellElement): against the elastic form, against
// OpenSees' ASDShellQ4 and ASDShellT3 with a layered section whose bars yield (reference driver
// tests/reference/drivers/layered_shell_element.cpp, data in tests/reference/data/element), and against theory.

#include "physics/elements/four_node_shell.hpp"
#include "physics/elements/three_node_shell.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "layered_shell_reference.hpp"
#include "physics/sections/elastic_shell_section.hpp"
#include "physics/sections/layered_shell_section.hpp"
#include "reference_data.hpp"

namespace {

using namespace femorax;
using namespace femorax::test;

using Layered = LayeredShellSection<32>;
using Quad = FourNodeShell<Layered>;
using Tri = ThreeNodeShell<Layered>;
static_assert(ExplicitElement<Quad> && PrecomputedElement<Quad> && CompatiblePair<Quad, Layered>);
static_assert(ExplicitElement<Tri> && PrecomputedElement<Tri> && CompatiblePair<Tri, Layered>);

double max_abs(const double* v, int n) {
  double m = 0.0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(v[i]));
  return m;
}
double worst_off(const double* got, const double* want, int n) {
  double m = 0.0;
  for (int i = 0; i < n; ++i) m = std::max(m, std::fabs(got[i] - want[i]));
  return m / max_abs(want, n);
}

// Repeatable numbers in [-1, 1].
struct Random {
  std::uint64_t seed = 11;
  double operator()() {
    seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(seed >> 11) * (2.0 / 9007199254740992.0) - 1.0;
  }
};

// The state of one element, committed and trial, with a stride between its values.
template <class E>
struct State {
  static constexpr int kStride = 3;
  std::vector<double> a, b;
  State() : a(static_cast<std::size_t>(E::NSTATE * kStride), 0.0), b(a) {}
  PointArray<const double> committed() const { return {a.data(), kStride, E::POINT_STATE * kStride}; }
  PointArray<double> trial() { return {b.data(), kStride, E::POINT_STATE * kStride}; }
  void commit() { std::swap(a, b); }
};

// With an elastic section the general form is the elastic one: force, tangent, every damping term, masses, operator, stable step.
template <class Shape>
void check_elastic_form(const double (*xe)[3]) {
  using Fast = ShellElement<Shape, ElasticShellSection>;
  using Slow = InelasticShellElement<Shape, ElasticShellSection>;
  constexpr int ND = Fast::NDOF;
  typename Fast::Params p;
  p.mat = {3.0e7, 0.2, 0.2, 2.4, 0.7};
  p.axis[1] = 1.0;
  typename Slow::Params q;
  q.mat = p.mat;
  q.axis[1] = 1.0;
  Random random;
  std::vector<double> u(ND), v(ND);
  for (int i = 0; i < ND; ++i) {
    u[static_cast<std::size_t>(i)] = 1e-3 * random();
    v[static_cast<std::size_t>(i)] = 1e-2 * random();
  }
  State<Slow> state;
  double f[ND], g[ND], K[ND][ND], L[ND][ND];
  for (const Rayleigh& damp : {Rayleigh{}, Rayleigh{0.7, 0, 0, 0}, Rayleigh{0, 2e-3, 0, 0}, Rayleigh{0, 0, 2e-3, 0}, Rayleigh{0, 0, 0, 2e-3}}) {
    Fast::template compute<true>(p, damp, xe, u.data(), v.data(), {}, {}, f, K);
    Slow::template compute<true>(q, damp, xe, u.data(), v.data(), state.committed(), state.trial(), g, L);
    EXPECT_LE(worst_off(g, f, ND), 1e-13);
    EXPECT_LE(worst_off(&L[0][0], &K[0][0], ND * ND), 1e-13);
    Slow::template compute<false>(q, damp, xe, u.data(), v.data(), state.committed(), state.trial(), g, nullptr);
    EXPECT_LE(worst_off(g, f, ND), 1e-13);
  }
  state.commit();  // the committed modes, then the operator from its stored form
  std::vector<double> pre(Slow::NPRECOMPUTED), T(Slow::NTANGENT);
  Slow::precompute(q, xe, {pre.data(), 1});
  Slow::store_tangent_pre(q, {pre.data(), 1}, u.data(), state.committed(), state.trial(), {T.data(), 1});
  const Rayleigh damp{0.7, 2e-3, 5e-4, 1e-4};
  for (const bool initial : {false, true})
    for (const bool diagonal : {false, true}) {
      const OperatorCoefficients k{1.3, 40.0, 900.0, initial};
      Fast::operator_apply(p, damp, k, xe, u.data(), v.data(), {}, {}, diagonal, f);
      Slow::operator_apply_stored_pre(q, damp, k, {pre.data(), 1}, {T.data(), 1}, v.data(), diagonal, g);
      EXPECT_LE(worst_off(g, f, ND), 1e-13) << initial << diagonal;
    }
  p.explicitMass = q.explicitMass = 1;
  Fast::lumped_mass_dof(p, xe, f);
  Slow::lumped_mass_dof(q, xe, g);
  for (int i = 0; i < ND; ++i) EXPECT_EQ(f[i], g[i]);
  const double w = Fast::max_omega_sq(p, xe, {});
  EXPECT_NEAR(Slow::max_omega_sq(q, xe, state.committed()), w, 1e-12 * w);
}

const double kWarped[4][3] = {{0, 0, 0}, {1.3, 0.2, 0.1}, {1.1, 1.4, -0.05}, {-0.2, 0.9, 0.15}};

TEST(InelasticShells, WithAnElasticSectionTheyAreTheElasticShells) {
  check_elastic_form<FourNodeShellShape>(kWarped);
  check_elastic_form<ThreeNodeShellShape>(kWarped);
}

template <class E>
typename E::Params element_from(const ReferenceFile& ref, double (*xe)[3]) {
  typename E::Params p;
  p.mat = layered_section<32>(ref);
  const auto x = ref.values("coords"), a = ref.values("axis");
  for (std::size_t i = 0; i < 3; ++i) p.axis[i] = a[i];
  for (std::size_t n = 0; n < E::NNODE; ++n)
    for (std::size_t i = 0; i < 3; ++i) xe[n][i] = x[3 * n + i];
  return p;
}

struct Worst {
  double force = 0, tangent = 0, damping = 0, membrane = 0, moment = 0, shear = 0, newton = 0;
};

template <class E>
int follow_opensees(const std::string& element, Worst& worst) {
  constexpr int ND = E::NDOF;
  int files = 0;
  for (const auto& path : reference_files("element", element + "_")) {
    const std::string name = path.filename().string();
    if (name.find("_path.txt") == std::string::npos) continue;
    ++files;
    SCOPED_TRACE(name);
    const ReferenceFile ref = read_reference(path);
    EXPECT_EQ(ref.header.at("opensees_commit"), opensees_tetrahedra_commit);
    const ReferenceFile tan = read_reference(path.parent_path() / (name.substr(0, name.size() - 8) + "tangent.txt"));
    const auto rayleigh = ref.values("rayleigh");
    double xe[E::NNODE][3];
    const auto p = element_from<E>(ref, xe);
    std::vector<double> pre(E::NPRECOMPUTED), work(Layered::NWORK), zero(ND, 0.0);
    E::precompute(p, xe, {pre.data(), 1});
    const auto at = [](const ReferenceFile& r, const char* c) { return static_cast<std::size_t>(r.column(c)); };
    double largest = 0.0;
    for (const auto& row : ref.rows) largest = std::max(largest, max_abs(&row[at(ref, "f0")], ND));
    State<E> state, other;
    std::size_t next = 0;
    for (const auto& row : ref.rows) {
      const double *u = &row[at(ref, "u0")], *f = &row[at(ref, "f0")], *g = &row[at(ref, "g0")];
      double fe[ND], again[ND];
      // A discarded evaluation elsewhere leaves nothing behind.
      std::vector<double> away(u, u + ND);
      for (double& x : away) x *= -1.5;
      E::template compute<false>(p, Rayleigh{}, xe, away.data(), zero.data(), state.committed(), state.trial(), fe, nullptr);
      E::template compute<false>(p, Rayleigh{}, xe, u, zero.data(), state.committed(), state.trial(), fe, nullptr);
      for (int i = 0; i < ND; ++i) {
        worst.force = std::max(worst.force, std::fabs(fe[i] - f[i]) / largest);
        worst.newton = std::max(worst.newton, std::fabs(g[i] - f[i]) / largest);
      }
      // Lanes sharing the layers: the same bits, force and state.
      other.a = state.a;
      E::template compute_lanes<false>(ReversedInner{}, work.data(), p, Rayleigh{}, {pre.data(), 1}, u, zero.data(), other.committed(),
                                       other.trial(), again, nullptr);
      for (int i = 0; i < ND; ++i) EXPECT_EQ(fe[i], again[i]);
      if (next < tan.rows.size() && tan.rows[next][0] == row[0]) {
        const auto& t = tan.rows[next++];
        double K[ND][ND], fd[ND], s[E::NGP][8];
        const double* v = &t[at(tan, "v0")];
        E::template compute<true>(p, Rayleigh{0.0, rayleigh[1], rayleigh[2], 0.0}, xe, u, v, state.committed(), state.trial(), fd, K);
        for (int i = 0; i < ND; ++i) fd[i] -= fe[i];
        worst.tangent = std::max(worst.tangent, worst_off(&K[0][0], &t[at(tan, "K0")], ND * ND));
        worst.damping = std::max(worst.damping, worst_off(fd, &t[at(tan, "d0")], ND));
        state.commit();
        E::section_forces(p, xe, u, state.committed(), s);
        const double* want = &t[at(tan, "s0")];
        for (int g0 = 0; g0 < E::NGP; ++g0, want += 8) {
          worst.membrane = std::max(worst.membrane, worst_off(s[g0], want, 3));
          worst.moment = std::max(worst.moment, worst_off(s[g0] + 3, want + 3, 3));
          worst.shear = std::max(worst.shear, worst_off(s[g0] + 6, want + 6, 2));
        }
      } else {
        state.commit();
      }
    }
    EXPECT_EQ(next, tan.rows.size());
  }
  return files;
}

TEST(InelasticShells, FollowOpenSeesThroughYieldingCycles) {
  Worst q, t;
  EXPECT_EQ(follow_opensees<Quad>("LayeredShellQ4", q), 4);
  EXPECT_EQ(follow_opensees<Tri>("LayeredShellT3", t), 2);
  // The triangle has no internal modes: rounding. The quad's are balanced to kBalance (1e-9): what is left enters the resultants
  // to first order and the force to second order. With kBalance = 1e-13 the force is OpenSees' within 1.8e-15.
  const auto check = [](const Worst& w, double force, double rest) {
    std::printf("  force %.1e, tangent %.1e, damping force %.1e; membrane forces %.1e, moments %.1e, shears %.1e; OpenSees in "
                "Newton's call order %.1e\n",
                w.force, w.tangent, w.damping, w.membrane, w.moment, w.shear, w.newton);
    EXPECT_LE(w.force, force);
    for (const double off : {w.tangent, w.damping, w.membrane, w.moment, w.shear}) EXPECT_LE(off, rest);
  };
  check(q, 1e-11, 1e-10);
  check(t, 1e-13, 1e-12);
}

// Bars that yield at one strain in both directions of a section with unequal faces.
template <class E>
typename E::Params wall(double hardening) {
  typename E::Params p;
  p.mat.materials[0] = elastic_layer(3.0e7, 0.2, 2.5);
  for (int k : {1, 2}) {
    LayerMaterial& bars = p.mat.materials[k];
    bars.type = static_cast<int>(LayerType::Rebar);
    bars.bar.type = static_cast<int>(UniaxialType::Steel01);
    const double v[7] = {4.0e5, 2.0e8, hardening, 0.0, 55.0, 0.0, 55.0};
    std::copy(v, v + 7, bars.bar.v);
    set_bar_angle(bars, k == 1 ? 0.0 : 90.0);
  }
  const double t[6] = {0.03, 0.002, 0.07, 0.07, 0.001, 0.03};
  const int material[6] = {0, 1, 0, 0, 2, 0};
  Layered::set_layers(p.mat, 6, t);
  std::copy(material, material + 6, p.mat.material);
  return p;
}

// The tangent is the derivative of the force on a yielded state, internal modes included.
template <class E>
void check_derivative(const double (*xe)[3]) {
  constexpr int ND = E::NDOF;
  const auto p = wall<E>(0.02);
  Random random;
  State<E> state;
  std::vector<double> u(ND), zero(ND, 0.0);
  double f[ND], up[ND], down[ND], K[ND][ND], K0[ND][ND];
  E::template compute<true>(p, Rayleigh{}, xe, u.data(), zero.data(), state.committed(), state.trial(), f, K0);
  for (const double scale : {1.0, 1.7}) {
    for (int i = 0; i < ND; ++i) u[static_cast<std::size_t>(i)] = scale * (i % 6 < 3 ? 6e-3 : 1e-2) * random();
    E::template compute<true>(p, Rayleigh{}, xe, u.data(), zero.data(), state.committed(), state.trial(), f, K);
    if (scale == 1.0) state.commit();
  }
  EXPECT_GT(worst_off(&K[0][0], &K0[0][0], ND * ND), 0.02) << "the bars should yield";
  const double size = max_abs(&K[0][0], ND * ND);
  double worst = 0.0;
  for (int j = 0; j < ND; ++j) {
    const double d = 1e-8, at = u[static_cast<std::size_t>(j)];
    u[static_cast<std::size_t>(j)] = at + d;
    E::template compute<false>(p, Rayleigh{}, xe, u.data(), zero.data(), state.committed(), state.trial(), up, nullptr);
    u[static_cast<std::size_t>(j)] = at - d;
    E::template compute<false>(p, Rayleigh{}, xe, u.data(), zero.data(), state.committed(), state.trial(), down, nullptr);
    u[static_cast<std::size_t>(j)] = at;
    for (int i = 0; i < ND; ++i) worst = std::max(worst, std::fabs((up[i] - down[i]) / (2.0 * d) - K[i][j]) / size);
  }
  std::printf("  %d nodes: the tangent within %.1e of the force's differences\n", E::NNODE, worst);
  EXPECT_LE(worst, 1e-7);
}

TEST(InelasticShells, TheTangentIsTheDerivative) {
  check_derivative<Quad>(kWarped);
  check_derivative<Tri>(kWarped);
}

// The patch test past yielding: a mesh of distorted cells stretched uniformly carries the closed form's force, the elastic
// layers' stress plus the bars' yield force, and its inner nodes are in balance.
template <class E>
void check_patch() {
  constexpr int n = 4, ND = E::NDOF;
  auto p = wall<E>(0.0);
  p.axis[0] = 1.0;
  Random random;
  double x[(n + 1) * (n + 1)][3] = {};
  for (int j = 0; j <= n; ++j)
    for (int i = 0; i <= n; ++i) {
      const bool inner = i > 0 && j > 0 && i < n && j < n;
      x[j * (n + 1) + i][0] = 0.5 * (i + (inner ? 0.25 * random() : 0.0));
      x[j * (n + 1) + i][1] = 0.4 * (j + (inner ? 0.25 * random() : 0.0));
    }
  const double exx = 0.006, eyy = -0.001;
  double total[(n + 1) * (n + 1) * 6] = {}, largest = 0.0;
  std::vector<double> zero(ND, 0.0);
  const auto element = [&](const int* node) {
    double xe[E::NNODE][3], u[ND] = {}, f[ND];
    for (int a = 0; a < E::NNODE; ++a) {
      for (int i = 0; i < 3; ++i) xe[a][i] = x[node[a]][i];
      u[6 * a] = exx * xe[a][0];
      u[6 * a + 1] = eyy * xe[a][1];
    }
    State<E> state;
    E::template compute<false>(p, Rayleigh{}, xe, u, zero.data(), state.committed(), state.trial(), f, nullptr);
    for (int k = 0; k < ND; ++k) total[6 * node[k / 6] + k % 6] += f[k];
    largest = std::max(largest, max_abs(f, ND));
  };
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i) {
      const int a = j * (n + 1) + i, c[4] = {a, a + 1, a + n + 2, a + n + 1};
      if constexpr (E::NNODE == 4) {
        element(c);
      } else {
        const int first[3] = {c[0], c[1], c[2]}, second[3] = {c[0], c[2], c[3]};
        element(first);
        element(second);
      }
    }
  double pull = 0.0;
  for (int j = 0; j <= n; ++j)
    for (int i = 0; i <= n; ++i) {
      const double* f = &total[6 * (j * (n + 1) + i)];
      if (i == n) pull += f[0];
      if (i > 0 && j > 0 && i < n && j < n) {
        EXPECT_LE(max_abs(f, 6), 1e-12 * largest);
      }
    }
  const double E0 = 3.0e7, nu = 0.2, plate = E0 / (1.0 - nu * nu) * (exx + nu * eyy) * 0.2, bars = 4.0e5 * 0.002;
  EXPECT_NEAR(pull, (plate + bars) * 0.4 * n, 1e-11 * pull);
}

TEST(InelasticShells, AYieldedPatchCarriesTheClosedFormsForce) {
  check_patch<Quad>();
  check_patch<Tri>();
}

}  // namespace
