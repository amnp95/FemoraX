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

#include "compile/concrete_laws.hpp"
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
int follow_opensees(const std::string& element, Worst& worst, bool concrete = false) {
  constexpr int ND = E::NDOF;
  int files = 0;
  for (const auto& path : reference_files("element", element + "_")) {
    const std::string name = path.filename().string();
    if (name.find("_path.txt") == std::string::npos || (name.find("concrete") != std::string::npos) != concrete) continue;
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
    std::vector<double> last(ND, 0.0), between(ND);
    for (const auto& row : ref.rows) {
      if (concrete) {  // the driver's ten commits a row
        for (int part = 1; part < 10; ++part) {
          for (std::size_t i = 0; i < ND; ++i) between[i] = last[i] + (row[at(ref, "u0") + i] - last[i]) * part / 10;
          double unused[ND];
          E::template compute<false>(p, Rayleigh{}, xe, between.data(), zero.data(), state.committed(), state.trial(), unused, nullptr);
          state.commit();
        }
        std::copy_n(&row[at(ref, "u0")], ND, last.begin());
      }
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

// The quad's modes: OpenSees needs hundreds of calls to balance them with the secant stiffness; its layers' stress through the
// thickness and FemoraX's kThrough set what is left.
TEST(InelasticShells, FollowOpenSeesThroughCrackingAndCrushing) {
  Worst q, t;
  EXPECT_EQ(follow_opensees<Quad>("LayeredShellQ4", q, true), 2);
  EXPECT_EQ(follow_opensees<Tri>("LayeredShellT3", t, true), 1);
  for (const Worst& w : {q, t})
    std::printf("  force %.1e, tangent %.1e, damping force %.1e; membrane forces %.1e, moments %.1e, shears %.1e; OpenSees in "
                "Newton's call order %.1e\n",
                w.force, w.tangent, w.damping, w.membrane, w.moment, w.shear, w.newton);
  for (const double off : {q.force, q.tangent, q.damping, q.membrane, q.moment, q.shear}) EXPECT_LE(off, 3e-8);
  for (const double off : {t.force, t.tangent, t.damping, t.membrane, t.moment, t.shear}) EXPECT_LE(off, 3e-9);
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

// The patch test past yielding and cracking: a mesh of distorted cells stretched uniformly has its inner nodes in balance and
// carries the closed form's force per width.
template <class E>
void check_patch(typename E::Params p, double exx, double eyy, double force, double tol) {
  constexpr int n = 4, ND = E::NDOF;
  p.axis[0] = 1.0;
  Random random;
  double x[(n + 1) * (n + 1)][3] = {};
  for (int j = 0; j <= n; ++j)
    for (int i = 0; i <= n; ++i) {
      const bool inner = i > 0 && j > 0 && i < n && j < n;
      x[j * (n + 1) + i][0] = 0.5 * (i + (inner ? 0.25 * random() : 0.0));
      x[j * (n + 1) + i][1] = 0.4 * (j + (inner ? 0.25 * random() : 0.0));
    }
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
  EXPECT_NEAR(pull, force * 0.4 * n, tol * pull);
}

// The elastic layers' stress plus the bars' yield force.
TEST(InelasticShells, AYieldedPatchCarriesTheClosedFormsForce) {
  const double E0 = 3.0e7, nu = 0.2, exx = 0.006, eyy = -0.001;
  const double plate = E0 / (1.0 - nu * nu) * (exx + nu * eyy) * 0.2, bars = 4.0e5 * 0.002;
  check_patch<Quad>(wall<Quad>(0.0), exx, eyy, plate + bars, 1e-11);
  check_patch<Tri>(wall<Tri>(0.0), exx, eyy, plate + bars, 1e-11);
}

// Concrete without a Poisson's ratio stretched one way follows its tension law: before the peak, and on the softening part
// (within the law's own tolerance, OpenSees' 1e-11 in strain).
template <class E>
typename E::Params plain_concrete() {
  typename E::Params p;
  const compile::ConcreteLaws laws{{{0.0, 1e-4, 1.5e-4, 6e-4, 3e-3}, {0.0, 2900.0, 3000.0, 1000.0, 30.0}, {}},
                                   {{0.0, 5e-4, 1e-3, 2e-3, 5e-3}, {0.0, 1.5e4, 2.4e4, 3.0e4, 4.0e3}, {}}};
  p.mat.concretes[0].E = 3.0e7;
  p.mat.concretes[0].rho = 2.4;
  compile::set_concrete_laws(p.mat.concretes[0], laws);
  p.mat.materials[0] = elastic_layer(3.0e7, 0.0, 2.4);
  p.mat.materials[0].type = static_cast<int>(LayerType::Concrete);
  const double t[3] = {0.07, 0.06, 0.07};
  Layered::set_layers(p.mat, 3, t);
  return p;
}

TEST(InelasticShells, ACrackedPatchCarriesItsLawsForce) {
  for (const double exx : {5e-5, 1.4e-4, 3e-4, 1.2e-3}) {
    const auto p = plain_concrete<Quad>();
    const double force = HardeningLaw::at(p.mat.concretes[0].tension, exx).y * 0.2;
    check_patch<Quad>(p, exx, 0.0, force, 1e-6);
    check_patch<Tri>(plain_concrete<Tri>(), exx, 0.0, force, 1e-6);
  }
}

// The search for the modes' balance: Newton's step where their stiffness is positive, a step downhill where it is not.
TEST(InelasticShells, TheSearchForTheModesBalanceLeadsDownhill) {
  constexpr int n = Quad::NQ;
  Random random;
  int positive = 0, turned = 0;
  for (int sample = 0; sample < 2000; ++sample) {
    double A[n][n], L[n][n] = {}, D[n], inverse[n][n], r[n];
    bool all = true;
    for (int i = 0; i < n; ++i) {
      L[i][i] = 1.0;
      for (int j = 0; j < i; ++j) L[i][j] = random();
      D[i] = (1.5 + random()) * (sample % 2 == 0 || random() > 0.0 ? 1.0 : -1.0);
      all = all && D[i] > 0.0;
      r[i] = random();
    }
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        A[i][j] = 0.0;
        for (int k = 0; k < n; ++k) A[i][j] += L[i][k] * D[k] * L[j][k];
      }
    double K[n][n];
    std::copy(&A[0][0], &A[0][0] + n * n, &K[0][0]);
    Quad::downhill_inverse(K, inverse);
    double slope = 0.0, off = 0.0;
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) {
        slope -= r[i] * inverse[i][j] * r[j];
        double product = 0.0;
        for (int k = 0; k < n; ++k) product += A[i][k] * inverse[k][j];
        off = std::max(off, std::fabs(product - (i == j ? 1.0 : 0.0)));
      }
    EXPECT_LT(slope, 0.0);
    if (all) {
      EXPECT_LE(off, 1e-12);
    }
    ++(all ? positive : turned);
  }
  EXPECT_GT(positive, 1000);
  EXPECT_GT(turned, 800);
}

// Cracked quads, each pulled, sheared and bent its own way in small steps until its concrete is far past its strength: after
// every step the modes are in balance, and in a stable one.
TEST(InelasticShells, TheModesOfCrackedQuadsRestInStableBalances) {
  constexpr int ND = Quad::NDOF, NL = Quad::NLOCAL, NQ = Quad::NQ;
  const auto p = plain_concrete<Quad>();
  std::vector<double> pre(Quad::NPRECOMPUTED), zero(ND, 0.0);
  Quad::precompute(p, kWarped, {pre.data(), 1});
  Random random;
  double worst = 0.0;
  int softened = 0;
  for (int quad = 0; quad < 100; ++quad) {
    State<Quad> state;
    double to[ND], u[ND], f[ND], R[9], warp, d[NL];
    for (int i = 0; i < ND; ++i) to[i] = (i % 6 < 3 ? 2e-3 : 4e-3) * random();
    for (int step = 1; step <= 60; ++step) {
      for (int i = 0; i < ND; ++i) u[i] = to[i] * step / 60;
      Quad::compute<false>(p, Rayleigh{}, kWarped, u, zero.data(), state.committed(), state.trial(), f, nullptr);
      Quad::axes({pre.data(), 1}, R, warp);
      Quad::to_groups(R, warp, u, d, d + Quad::NGROUP);
      double q[NQ], r[NQ] = {}, unused[NL] = {}, kqq[NQ][NQ] = {}, fq[NL][NQ] = {}, work = 0.0;
      Quad::modes_at({pre.data(), 1}, state.trial(), d, q);
      State<Quad> away = state;
      for (int g = 0; g < Quad::NGP; ++g) {
        double e[8], s[8], D[8][8];
        Quad::strain({pre.data(), 1}, g, d, q, e);
        section_update_for<Layered, SectionStiffness::Derivative>(SerialInner{}, nullptr, p.mat, away.committed().point(g),
                                                                  away.trial().point(g), e, s, D, true);
        Quad::add_force({pre.data(), 1}, g, s, unused, r);
        Quad::add_mode_forces({pre.data(), 1}, g, D, kqq, fq);
        for (int i = 0; i < 8; ++i) work += std::fabs(e[i] * s[i]) * pre[Quad::PRE_POINT + g * Quad::NPOINT];
      }
      // Gaussian elimination: positive pivots, and the work of the step that is left.
      double left = 0.0, y[NQ];
      std::copy(r, r + NQ, y);
      for (int a = 0; a < NQ; ++a) {
        EXPECT_GT(kqq[a][a], 0.0) << "quad " << quad << ", step " << step;
        for (int i = a + 1; i < NQ; ++i) {
          const double m = kqq[i][a] / kqq[a][a];
          for (int j = a; j < NQ; ++j) kqq[i][j] -= m * kqq[a][j];
          y[i] -= m * y[a];
        }
        left += y[a] * y[a] / kqq[a][a];
      }
      worst = std::max(worst, left / work);
      state.commit();
    }
    double e[8], q[NQ];
    Quad::modes_at({pre.data(), 1}, state.committed(), d, q);
    Quad::strain({pre.data(), 1}, 0, d, q, e);
    softened += std::max(e[0], e[1]) > 6e-4;
  }
  std::printf("  the work of the step that is left: %.1e of the shell's; %d quads past the law's softening\n", worst, softened);
  EXPECT_LE(worst, 1e-17);
  EXPECT_GT(softened, 20);
}

// Bending alone, uneven and past cracking: the middle surface is not strained at first, and the modes must still find their way.
TEST(InelasticShells, TheModesOfABentQuadFollowItsCracks) {
  const double square[4][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}};
  auto p = plain_concrete<Quad>();
  p.axis[0] = 1.0;
  std::vector<double> pre(Quad::NPRECOMPUTED), zero(24, 0.0);
  Quad::precompute(p, square, {pre.data(), 1});
  EXPECT_NEAR(pre[Quad::PRE_HALF], 0.1, 0.01);  // three layers, one point each
  State<Quad> state;
  double u[24] = {}, f[24];
  for (int n = 0; n < 4; ++n) u[6 * n + 4] = 8e-3 * square[n][0] * square[n][1];  // a curvature along x, larger at one side
  Quad::compute<false>(p, Rayleigh{}, square, u, zero.data(), state.committed(), state.trial(), f, nullptr);
  double d[Quad::NLOCAL], q[4], e[8], s[8], R[9], warp;
  Quad::axes({pre.data(), 1}, R, warp);
  Quad::to_groups(R, warp, u, d, d + Quad::NGROUP);
  Quad::modes_at({pre.data(), 1}, state.trial(), d, q);
  double r[4] = {};
  for (int g = 0; g < Quad::NGP; ++g) {
    double D[8][8], unused[Quad::NLOCAL] = {};
    State<Quad> away = state;
    Quad::strain({pre.data(), 1}, g, d, q, e);
    section_update_for<Layered, SectionStiffness::Derivative>(SerialInner{}, nullptr, p.mat, away.committed().point(g),
                                                              away.trial().point(g), e, s, D, true);
    Quad::add_force({pre.data(), 1}, g, s, unused, r);
  }
  std::printf("  curvature %.2e, membrane strain %.2e, axial force %.3g, bending moment %.3g; the modes' residual %.1e\n", e[3], e[0],
              s[0], s[3], max_abs(r, 4));
  EXPECT_GT(std::fabs(e[3]), 3e-3);
  EXPECT_GT(std::fabs(e[0]), 1e-5);
  EXPECT_LE(max_abs(r, 4), 1e-7 * max_abs(s, 3));
}

}  // namespace
