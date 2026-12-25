// The FourNodeShell and the ThreeNodeShell with an elastic section (docs/design.md, "Shells"): closed forms and the classic
// shell problems (MacNeal and Harder 1985; Belytschko et al. 1985), and OpenSees' own ASDShellQ4 and ASDShellT3
// (tests/reference/drivers/shell_element.cpp, data in tests/reference/data/element, from OpenSees 7c26b36): force, tangent,
// initial tangent, translational mass, Rayleigh damping forces and section resultants.
// Tolerance against OpenSees: the default for element tests, relative 1e-12 of the largest entry (docs/deviations.md).

#include "physics/elements/four_node_shell.hpp"
#include "physics/elements/three_node_shell.hpp"
#include "physics/sections/elastic_shell_section.hpp"
#include "reference_data.hpp"

#include <Eigen/Eigenvalues>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace {

using femorax::ElasticShellSection;
using femorax::ExplicitScheme;
using femorax::Rayleigh;
using namespace femorax::test;
using Quad = femorax::FourNodeShell<ElasticShellSection>;
using Tri = femorax::ThreeNodeShell<ElasticShellSection>;
static_assert(femorax::ExplicitElement<Quad> && femorax::PrecomputedElement<Quad>);
static_assert(femorax::ExplicitElement<Tri> && femorax::PrecomputedElement<Tri>);
static_assert(femorax::CompatiblePair<Quad, ElasticShellSection>);
static_assert(Quad::NPRECOMPUTED == 170 && Tri::NPRECOMPUTED == 103);

using Vec3 = std::array<double, 3>;
using Six = std::array<double, 6>;
using Section = ElasticShellSection::Params;

template <class E>
typename E::Params params(const Section& s) {
  typename E::Params p{};
  p.mat = s;
  return p;
}

template <class E>
std::vector<double> stiffness(const Section& s, const double (*xe)[3]) {
  std::vector<double> u(E::NDOF, 0.0), f(E::NDOF), K(E::NDOF * E::NDOF);
  E::template compute<true>(params<E>(s), Rayleigh{}, xe, u.data(), u.data(), {}, {}, f.data(),
                            reinterpret_cast<double(*)[E::NDOF]>(K.data()));
  return K;
}

template <class E>
std::vector<double> force(const Section& s, const double (*xe)[3], const std::vector<double>& u) {
  std::vector<double> v(E::NDOF, 0.0), f(E::NDOF);
  E::template compute<false>(params<E>(s), Rayleigh{}, xe, u.data(), v.data(), {}, {}, f.data(), nullptr);
  return f;
}

// ---- A mesh of n x m cells over (s, t) in [0, 1]^2, x = map(s, t); a cell is one FourNodeShell or two ThreeNodeShells ----

template <class E>
struct Mesh {
  int n, m;
  std::vector<Vec3> x;
  std::vector<std::array<int, E::NNODE>> elements;

  // distort: the inner nodes moved by up to this part of a cell (in s and t).
  Mesh(int n_, int m_, const std::function<Vec3(double, double)>& map, double distort = 0.0) : n(n_), m(m_) {
    std::uint64_t seed = 11;
    auto random = [&] {
      seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
      return static_cast<double>(seed >> 11) * (2.0 / 9007199254740992.0) - 1.0;
    };
    for (int j = 0; j <= m; ++j)
      for (int i = 0; i <= n; ++i) {
        const double ds = distort * random(), dt = distort * random();
        const bool in = inner(i, j);
        x.push_back(map((i + (in ? ds : 0.0)) / n, (j + (in ? dt : 0.0)) / m));
      }
    for (int j = 0; j < m; ++j)
      for (int i = 0; i < n; ++i) {
        const int a = node(i, j), b = node(i + 1, j), c = node(i + 1, j + 1), d = node(i, j + 1);
        if constexpr (E::NNODE == 4) {
          elements.push_back({a, b, c, d});
        } else if ((i + j) % 2 == 0) {  // the diagonals alternate
          elements.push_back({a, b, c});
          elements.push_back({a, c, d});
        } else {
          elements.push_back({a, b, d});
          elements.push_back({b, c, d});
        }
      }
  }
  int node(int i, int j) const { return j * (n + 1) + i; }
  bool inner(int i, int j) const { return i > 0 && j > 0 && i < n && j < m; }
  bool inner(int a) const { return inner(a % (n + 1), a / (n + 1)); }

  template <class F>
  void each(const F& f) const {
    for (const auto& e : elements) {
      double xe[E::NNODE][3];
      for (std::size_t a = 0; a < E::NNODE; ++a)
        for (std::size_t i = 0; i < 3; ++i) xe[a][i] = x[static_cast<std::size_t>(e[a])][i];
      f(e, xe);
    }
  }

  // The largest force on an inner node when every node moves with the field, over the largest force on any node of an element.
  double imbalance(const Section& s, const std::function<Six(const Vec3&)>& field) const {
    std::vector<double> total(6 * x.size(), 0.0);
    double largest = 0.0;
    each([&](const auto& e, const double(*xe)[3]) {
      std::vector<double> u;
      for (const int a : e)
        for (const double v : field(x[static_cast<std::size_t>(a)])) u.push_back(v);
      const auto f = force<E>(s, xe, u);
      for (std::size_t k = 0; k < f.size(); ++k) {
        total[6 * static_cast<std::size_t>(e[k / 6]) + k % 6] += f[k];
        largest = std::max(largest, std::abs(f[k]));
      }
    });
    double worst = 0.0;
    for (std::size_t i = 0; i < total.size(); ++i)
      if (inner(static_cast<int>(i / 6))) worst = std::max(worst, std::abs(total[i]));
    return worst / largest;
  }

  // K u = f with the DOFs of `fixed` (node, dof) held.
  std::vector<double> solve(const Section& s, const std::function<bool(int, int)>& fixed, const std::vector<double>& f) const {
    std::vector<int> eq(6 * x.size(), -1);
    int neq = 0;
    for (std::size_t i = 0; i < eq.size(); ++i)
      if (!fixed(static_cast<int>(i / 6), static_cast<int>(i % 6))) eq[i] = neq++;
    const auto K = matrix(s, eq, neq);
    Eigen::VectorXd b(neq);
    for (std::size_t i = 0; i < eq.size(); ++i)
      if (eq[i] >= 0) b(eq[i]) = f[i];
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> solver(K);
    EXPECT_EQ(solver.info(), Eigen::Success);
    EXPECT_GT(solver.vectorD().minCoeff(), 0.0) << "the model is a mechanism";
    const Eigen::VectorXd r = solver.solve(b);
    std::vector<double> u(6 * x.size(), 0.0);
    for (std::size_t i = 0; i < eq.size(); ++i)
      if (eq[i] >= 0) u[i] = r(eq[i]);
    return u;
  }
  Eigen::SparseMatrix<double> matrix(const Section& s, const std::vector<int>& eq, int neq) const {
    std::vector<Eigen::Triplet<double>> t;
    each([&](const auto& e, const double(*xe)[3]) {
      const auto K = stiffness<E>(s, xe);
      for (std::size_t i = 0; i < E::NDOF; ++i)
        for (std::size_t j = 0; j < E::NDOF; ++j) {
          const int a = eq[6 * static_cast<std::size_t>(e[i / 6]) + i % 6], b = eq[6 * static_cast<std::size_t>(e[j / 6]) + j % 6];
          if (a >= 0 && b >= 0) t.emplace_back(a, b, K[i * E::NDOF + j]);
        }
    });
    Eigen::SparseMatrix<double> K(neq, neq);
    K.setFromTriplets(t.begin(), t.end());
    return K;
  }
  // The nodal forces of a load q per area.
  std::vector<double> area_load(const Section& s, const Vec3& q) const {
    std::vector<double> f(6 * x.size(), 0.0);
    each([&](const auto& e, const double(*xe)[3]) {
      double area[E::NDOF];
      Section unit = s;
      unit.rho = 1.0 / s.h;
      E::lumped_mass_dof(params<E>(unit), xe, area);
      for (std::size_t a = 0; a < E::NNODE; ++a)
        for (std::size_t i = 0; i < 3; ++i) f[6 * static_cast<std::size_t>(e[a]) + i] += area[6 * a] * q[i];
    });
    return f;
  }
};

template <class E>
class Shells : public ::testing::Test {};
using Both = ::testing::Types<Quad, Tri>;
TYPED_TEST_SUITE(Shells, Both);

const Section kSlab{3.0e7, 0.2, 0.2, 2.4, 1.0};

// A warped element (four nodes) or a skew one, away from the origin and turned.
template <class E>
void some_element(double (&xe)[E::NNODE][3]) {
  const double q[4][3] = {{0.3, 0.1, 4.0}, {1.5, 0.4, 4.3}, {1.2, 1.6, 4.9}, {0.1, 1.1, 4.4}};
  for (int a = 0; a < E::NNODE; ++a)
    for (int i = 0; i < 3; ++i) xe[a][i] = q[a][i];
}

TYPED_TEST(Shells, RigidMotionGivesNoForceAndTheStiffnessIsSymmetricWithSixRigidModes) {
  using E = TypeParam;
  double xe[E::NNODE][3];
  some_element<E>(xe);
  const auto K = stiffness<E>(kSlab, xe);
  const double scale = max_abs(K.data(), static_cast<int>(K.size()));
  for (int mode = 0; mode < 6; ++mode) {
    const double t[3] = {mode == 0 ? 1.0 : 0.0, mode == 1 ? 1.0 : 0.0, mode == 2 ? 1.0 : 0.0};
    const double w[3] = {mode == 3 ? 1.0 : 0.0, mode == 4 ? 1.0 : 0.0, mode == 5 ? 1.0 : 0.0};
    std::vector<double> u;
    for (int a = 0; a < E::NNODE; ++a) {
      const double* r = xe[a];
      u.insert(u.end(), {t[0] + w[1] * r[2] - w[2] * r[1], t[1] + w[2] * r[0] - w[0] * r[2], t[2] + w[0] * r[1] - w[1] * r[0],
                         w[0], w[1], w[2]});
    }
    for (const double f : force<E>(kSlab, xe, u)) EXPECT_NEAR(f, 0.0, 1e-13 * scale) << "mode " << mode;
  }
  Eigen::MatrixXd A(E::NDOF, E::NDOF);
  for (int i = 0; i < E::NDOF; ++i)
    for (int j = 0; j < E::NDOF; ++j) {
      A(i, j) = K[i * E::NDOF + j];
      EXPECT_NEAR(K[i * E::NDOF + j], K[j * E::NDOF + i], 1e-14 * scale);
    }
  const Eigen::VectorXd ev = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(A).eigenvalues();
  EXPECT_LT(std::abs(ev(5)), 1e-13 * ev(E::NDOF - 1));
  EXPECT_GT(ev(6), 1e-6 * ev(E::NDOF - 1)) << "a mode without stiffness besides the rigid ones";
}

// Constant strains and constant curvatures on distorted flat meshes, in a turned plane: a solution of the plate's equations,
// so the inner nodes must be in balance.
TYPED_TEST(Shells, PatchTest) {
  using E = TypeParam;
  const double c = std::cos(0.6), s = std::sin(0.6);
  // Local axes: X = (c, 0, s), Y = (0, 1, 0), Z = (-s, 0, c).
  auto place = [&](double X, double Y) { return Vec3{c * X, Y, s * X}; };
  auto to_global = [&](const Six& l) {
    return Six{c * l[0] - s * l[2], l[1], s * l[0] + c * l[2], c * l[3] - s * l[5], l[4], s * l[3] + c * l[5]};
  };
  const Mesh<E> mesh(5, 4, [&](double a, double b) { return place(2.0 * a, 1.5 * b); }, 0.25);
  auto membrane = [&](const Vec3& p) {
    const double X = c * p[0] + s * p[2], Y = p[1];
    return to_global({1e-3 * X + 4e-4 * Y, 2e-4 * X - 5e-4 * Y, 0.0, 0.0, 0.0, 0.5 * (2e-4 - 4e-4)});
  };
  // w = (a X^2 + b Y^2) / 2 + c X Y: thin-plate kinematics, rx = w,y and ry = -w,x.
  auto bending = [&](const Vec3& p) {
    const double X = c * p[0] + s * p[2], Y = p[1], A = 1e-3, B = -6e-4, C = 4e-4;
    return to_global({0.0, 0.0, 0.5 * (A * X * X + B * Y * Y) + C * X * Y, B * Y + C * X, -(A * X + C * Y), 0.0});
  };
  const double rm = mesh.imbalance(kSlab, membrane), rb = mesh.imbalance(kSlab, bending);
  std::printf("  %d nodes: membrane %.2e, bending %.2e of the largest nodal force\n", E::NNODE, rm, rb);
  EXPECT_LT(rm, 1e-12);
  EXPECT_LT(rb, 1e-11);  // the shear stiffness, 100 times the bending one here, times the rounding of w and the rotations
}

// ---- The classic problems ----

constexpr double kPi = 3.14159265358979323846;

// Scordelis-Lo roof: a cylindrical roof on rigid diaphragms under its weight; a quarter of it. The vertical displacement at
// the middle of the free edge: 0.3024 (Belytschko et al. 1985).
template <class E>
double scordelis_lo(int n) {
  const Section s{4.32e8, 0.0, 0.25, 0.0, 1.0};
  const double R = 25.0, L = 50.0, phi = 40.0 * kPi / 180.0;
  const Mesh<E> mesh(n, n, [&](double a, double b) { return Vec3{R * std::sin(a * phi), b * L / 2, R * std::cos(a * phi)}; });
  auto fixed = [&](int node, int d) {
    const int i = node % (n + 1), j = node / (n + 1);
    if (j == 0 && (d == 0 || d == 2)) return true;                    // the diaphragm
    if (j == n && (d == 1 || d == 3 || d == 5)) return true;          // the middle of the length
    if (i == 0 && (d == 0 || d == 4 || d == 5)) return true;          // the crown
    return false;
  };
  const auto u = mesh.solve(s, fixed, mesh.area_load(s, {0.0, 0.0, -90.0}));
  return -u[6 * static_cast<std::size_t>(mesh.node(n, n)) + 2] / 0.3024;
}

// Pinched cylinder with end diaphragms: an eighth. Under the load: 1.8248e-5.
template <class E>
double pinched_cylinder(int n) {
  const Section s{3.0e6, 0.3, 3.0, 0.0, 1.0};
  const double R = 300.0, L = 600.0;
  const Mesh<E> mesh(n, n, [&](double a, double b) { return Vec3{R * std::sin(a * kPi / 2), b * L / 2, R * std::cos(a * kPi / 2)}; });
  auto fixed = [&](int node, int d) {
    const int i = node % (n + 1), j = node / (n + 1);
    if (j == 0 && (d == 0 || d == 2)) return true;
    if (j == n && (d == 1 || d == 3 || d == 5)) return true;
    if (i == 0 && (d == 0 || d == 4 || d == 5)) return true;
    if (i == n && (d == 2 || d == 3 || d == 4)) return true;
    return false;
  };
  std::vector<double> f(6 * mesh.x.size(), 0.0);
  const auto at = 6 * static_cast<std::size_t>(mesh.node(0, n)) + 2;
  f[at] = -0.25;
  return -mesh.solve(s, fixed, f)[at] / 1.8248e-5;
}

// Hemisphere with an 18 degree hole, pulled and pushed at its equator: a quarter. Under the load: 0.0940 (0.0935 without the
// hole's rounding in later papers).
template <class E>
double hemisphere(int n) {
  const Section s{6.825e7, 0.3, 0.04, 0.0, 1.0};
  const double R = 10.0;
  const Mesh<E> mesh(n, n, [&](double a, double b) {
    const double lon = a * kPi / 2, lat = b * 72.0 * kPi / 180.0;
    return Vec3{R * std::cos(lat) * std::cos(lon), R * std::cos(lat) * std::sin(lon), R * std::sin(lat)};
  });
  auto fixed = [&](int node, int d) {
    const int i = node % (n + 1), j = node / (n + 1);
    if (i == 0 && (d == 1 || d == 3 || d == 5)) return true;  // the plane y = 0
    if (i == n && (d == 0 || d == 4 || d == 5)) return true;  // the plane x = 0
    return i == n / 2 && j == 0 && d == 2;
  };
  std::vector<double> f(6 * mesh.x.size(), 0.0);
  const auto at = 6 * static_cast<std::size_t>(mesh.node(0, 0));
  f[at] = 1.0;
  f[6 * static_cast<std::size_t>(mesh.node(n, 0)) + 1] = -1.0;
  return mesh.solve(s, fixed, f)[at] / 0.0940;
}

// A cantilever twisted by 90 degrees (warped elements), with a unit force at its tip in the plane of the tip's section or
// across it: 5.424e-3 and 1.754e-3 (thickness 0.32).
template <class E>
std::array<double, 2> twisted_beam(int n) {
  const Section s{2.9e7, 0.22, 0.32, 0.0, 1.0};
  const double L = 12.0, b = 1.1;
  const int m = 2;
  const Mesh<E> mesh(n, m, [&](double a, double t) {
    const double th = a * kPi / 2, r = (t - 0.5) * b;
    return Vec3{a * L, r * std::cos(th), r * std::sin(th)};
  });
  auto fixed = [&](int node, int) { return node % (n + 1) == 0; };
  std::array<double, 2> out{};
  // At the tip the section lies along z: the force along z is in its plane.
  for (const int dir : {2, 1}) {
    std::vector<double> f(6 * mesh.x.size(), 0.0);
    for (int j = 0; j <= m; ++j)
      f[6 * static_cast<std::size_t>(mesh.node(n, j)) + static_cast<std::size_t>(dir)] = j == 0 || j == m ? 0.25 : 0.5;
    const auto u = mesh.solve(s, fixed, f);
    out[dir == 2 ? 0 : 1] = u[6 * static_cast<std::size_t>(mesh.node(n, m / 2)) + static_cast<std::size_t>(dir)] / (dir == 2 ? 5.424e-3 : 1.754e-3);
  }
  return out;
}

TYPED_TEST(Shells, ClassicProblemsConverge) {
  using E = TypeParam;
  std::printf("  %d nodes, displacement over the reference's\n", E::NNODE);
  double roof = 0, cylinder = 0, sphere = 0;
  for (const int n : {4, 8, 16, 32}) {
    roof = scordelis_lo<E>(n);
    cylinder = pinched_cylinder<E>(n);
    sphere = hemisphere<E>(n);
    std::printf("  %2d x %-2d  Scordelis-Lo %.4f  pinched cylinder %.4f  hemisphere %.4f\n", n, n, roof, cylinder, sphere);
  }
  std::array<double, 2> beam{};
  for (const int n : {6, 12, 24, 48}) {
    beam = twisted_beam<E>(n);
    std::printf("  %2d x 2   twisted beam, in plane %.4f, out of plane %.4f\n", n, beam[0], beam[1]);
  }
  EXPECT_NEAR(roof, 1.0, 0.02);
  EXPECT_NEAR(cylinder, 1.0, 0.03);
  EXPECT_NEAR(sphere, 1.0, 0.02);
  EXPECT_NEAR(beam[0], 1.0, 0.01);
  EXPECT_NEAR(beam[1], 1.0, 0.01);
}

// A square plate on simple supports, thin (h / a = 1/100) and thick (1/10): the lowest frequencies of Mindlin's plate with a
// shear factor 5/6 and rotary inertia, from its exact frequency equation for (m, n) half waves.
double mindlin_omega_sq(const Section& s, double a, int m, int n) {
  const double D = s.E * s.h * s.h * s.h / 12.0 / (1.0 - s.nu * s.nu), S = 5.0 / 6.0 * s.E * s.h / 2.0 / (1.0 + s.nu);
  const double k2 = kPi * kPi * (m * m + n * n) / a / a, rh = s.rho * s.h, ri = s.rho * s.h * s.h * s.h / 12.0;
  // (S k2 - rh w2)(D k2 + S - ri w2) - S^2 k2 = 0, the lower root.
  const double A = rh * ri, B = -(S * k2 * ri + rh * (D * k2 + S)), C = S * k2 * D * k2;
  return 2.0 * C / (-B + std::sqrt(B * B - 4.0 * A * C));
}

TYPED_TEST(Shells, PlateFrequencies) {
  using E = TypeParam;
  const int n = 16;
  for (const double h : {0.01, 0.1}) {
    const Section s{3.0e7, 0.3, h, 2.4, 1.0};
    const Mesh<E> mesh(n, n, [](double a, double b) { return Vec3{a, b, 0.0}; });
    std::vector<int> eq(6 * mesh.x.size(), -1);
    int neq = 0;
    for (std::size_t i = 0; i < eq.size(); ++i) {
      const int a = static_cast<int>(i / 6), d = static_cast<int>(i % 6), ix = a % (n + 1), iy = a / (n + 1);
      const bool sx = ix == 0 || ix == n, sy = iy == 0 || iy == n;  // hard simple supports: no rotation along the edge
      const bool held = d == 0 || d == 1 || d == 5 || (d == 2 && (sx || sy)) || (d == 3 && sx) || (d == 4 && sy);
      if (!held) eq[i] = neq++;
    }
    Eigen::MatrixXd K = mesh.matrix(s, eq, neq), M = Eigen::MatrixXd::Zero(neq, neq);
    mesh.each([&](const auto& e, const double(*xe)[3]) {
      double m[E::NDOF];
      E::lumped_mass_dof(params<E>(s), xe, m);
      for (std::size_t i = 0; i < E::NDOF; ++i) {
        const int q = eq[6 * static_cast<std::size_t>(e[i / 6]) + i % 6];
        if (q >= 0) M(q, q) += m[i];
      }
    });
    const Eigen::VectorXd w2 =
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd>(K, M, Eigen::EigenvaluesOnly).eigenvalues();
    const int waves[4][2] = {{1, 1}, {1, 2}, {2, 1}, {2, 2}};
    std::printf("  %d nodes, h / a = %.2f: frequency over Mindlin's:", E::NNODE, h);
    for (int k = 0; k < 4; ++k) {
      const double r = std::sqrt(w2(k) / mindlin_omega_sq(s, 1.0, waves[k][0], waves[k][1]));
      std::printf(" %.4f", r);
      EXPECT_NEAR(r, 1.0, 0.03) << "mode " << k;
    }
    std::printf("\n");
  }
}

// The mass: the area's, its rotary inertia, and explicit stages' larger one; the stable step's omega^2 is the element's
// largest eigenvalue, and explicit stages' rotary inertia does not let the thickness set it.
TYPED_TEST(Shells, MassAndStableStep) {
  using E = TypeParam;
  double xe[E::NNODE][3];
  some_element<E>(xe);
  femorax::ShellFrame<E::NNODE> frame;
  E::Shape::frame(xe, frame);
  auto p = params<E>(kSlab);
  double m[E::NDOF], me[E::NDOF], sum[2] = {}, scaled = 0;  // scaled: the trace of the explicit rotary inertia
  E::lumped_mass_dof(p, xe, m);
  p.explicitMass = 1;
  E::lumped_mass_dof(p, xe, me);
  for (int i = 0; i < E::NDOF; ++i) {
    if (i % 6 < 3) {
      EXPECT_EQ(m[i], me[i]);
    }
    if (i % 6 == 0) sum[0] += m[i];
    if (i % 6 == 3) sum[1] += m[i];
    if (i % 6 >= 3) scaled += me[i];
  }
  const double M = 2.4 * 0.2 * frame.area;
  EXPECT_NEAR(sum[0], M, 1e-14 * M);
  EXPECT_NEAR(sum[1], M * 0.04 / 12.0, 1e-14 * M);
  EXPECT_NEAR(scaled, M * frame.area * (2.0 * E::Shape::BENDING_INERTIA + E::Shape::DRILLING_INERTIA), 1e-14 * M);
  const auto K = stiffness<E>(kSlab, xe);
  Eigen::MatrixXd A(E::NDOF, E::NDOF);
  for (int i = 0; i < E::NDOF; ++i)
    for (int j = 0; j < E::NDOF; ++j) A(i, j) = K[i * E::NDOF + j] / std::sqrt(me[i] * me[j]);
  const double w2 = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(A, Eigen::EigenvaluesOnly).eigenvalues()(E::NDOF - 1);
  EXPECT_NEAR(E::max_omega_sq(p, xe, {}), w2, 1e-10 * w2);
  EXPECT_NEAR(E::critical_dt(p, Rayleigh{}, ExplicitScheme::CentralDifference, xe, {}), 2.0 / std::sqrt(w2), 1e-10 / std::sqrt(w2));
  // Over the time a plane-stress wave takes across a 1 m square element, its thickness 0.05 to 0.4 m.
  double square[4][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}, xs[E::NNODE][3];
  for (int a = 0; a < E::NNODE; ++a)
    for (int i = 0; i < 3; ++i) xs[a][i] = square[a][i];
  std::printf("  %d nodes, stable step over L / c, rotary inertia of explicit stages (the section's):", E::NNODE);
  for (const double h : {0.05, 0.1, 0.2, 0.4}) {
    auto q = params<E>({3.0e7, 0.2, h, 2.4, 1.0});
    const double c = std::sqrt(3.0e7 / 2.4 / (1.0 - 0.04));
    const double own = 2.0 / std::sqrt(E::max_omega_sq(q, xs, {})) * c;
    q.explicitMass = 1;
    const double larger = 2.0 / std::sqrt(E::max_omega_sq(q, xs, {})) * c;
    std::printf(" %.3f (%.3f)", larger, own);
    EXPECT_GE(larger, own * (1 - 1e-12));
    EXPECT_GT(larger, E::NNODE == 4 ? 0.9 : 0.55);  // the thickness does not set it
  }
  std::printf("\n");
}

// The operator and its diagonal are the matrices', and the kept operator gives compute's own bits.
TYPED_TEST(Shells, OperatorAndDamping) {
  using E = TypeParam;
  constexpr int ND = E::NDOF;
  double xe[E::NNODE][3], x[ND], y[ND], d[ND], f[ND], g[ND], pre[E::NPRECOMPUTED], m[ND];
  some_element<E>(xe);
  const auto p = params<E>(kSlab);
  const auto K = stiffness<E>(kSlab, xe);
  E::lumped_mass_dof(p, xe, m);
  for (int i = 0; i < ND; ++i) x[i] = std::sin(1.3 * i + 0.2);
  const Rayleigh damp{0.7, 2e-3, 5e-4, 1e-4};
  const femorax::OperatorCoefficients k{1.1, 30.0, 400.0, false};
  E::operator_apply(p, damp, k, xe, x, x, {}, {}, false, y);
  E::operator_apply(p, damp, k, xe, x, x, {}, {}, true, d);
  const double kk = 1.1 + 30.0 * 2.6e-3, mm = 400.0 + 30.0 * 0.7;
  std::vector<double> want(ND);
  for (int i = 0; i < ND; ++i) {
    want[i] = mm * m[i] * x[i];
    for (int j = 0; j < ND; ++j) want[i] += kk * K[i * ND + j] * x[j];
  }
  const double scale = max_abs(want.data(), ND);
  for (int i = 0; i < ND; ++i) {
    EXPECT_NEAR(y[i], want[i], 1e-13 * scale);
    EXPECT_NEAR(d[i], kk * K[i * ND + i] + mm * m[i], 1e-13 * scale);
  }
  E::precompute(p, xe, {pre, 1});
  E::template compute<false>(p, damp, xe, x, y, {}, {}, f, nullptr);
  E::template compute_pre<false>(p, damp, {pre, 1}, xe, x, y, {}, {}, g, nullptr);
  for (int i = 0; i < ND; ++i) EXPECT_EQ(f[i], g[i]);
}

// ---- OpenSees ----

struct Stat {
  long values = 0, bitwise = 0;
  double max_rel = 0.0;
};

void compare(const double* got, const double* want, int n, const std::string& what, std::map<std::string, Stat>& stats) {
  const double scale = max_abs(want, n);
  Stat& st = stats[what];
  for (int i = 0; i < n; ++i) {
    EXPECT_NEAR(got[i], want[i], 1e-12 * scale) << what << "[" << i << "]";
    st.bitwise += got[i] == want[i];
    ++st.values;
    if (scale > 0) st.max_rel = std::max(st.max_rel, std::abs(got[i] - want[i]) / scale);
  }
}

template <class E>
int check_files(const std::string& element, std::map<std::string, Stat>& stats) {
  constexpr int ND = E::NDOF;
  int files = 0;
  for (const auto& path : reference_files("element", element + "_")) {
    SCOPED_TRACE(path.filename().string());
    const ReferenceFile ref = read_reference(path);
    EXPECT_EQ(ref.header.at("opensees_commit"), opensees_tetrahedra_commit);
    ++files;
    const auto x = ref.values("coords"), r = ref.values("rayleigh");
    double xe[E::NNODE][3], m[ND];
    for (int n = 0; n < E::NNODE; ++n)
      for (int i = 0; i < 3; ++i) xe[n][i] = x[3 * n + i];
    const auto p = params<E>({ref.param("E"), ref.param("nu"), ref.param("h"), ref.param("rho"), ref.param("Ep_mod")});
    E::lumped_mass_dof(p, xe, m);
    for (int i = 0; i < ND; ++i)
      if (i % 6 >= 3) m[i] = 0.0;  // OpenSees' shells have no rotary inertia (docs/deviations.md, "Shells")
    if (path.filename().string().find("_mass.txt") != std::string::npos) {
      compare(m, &ref.rows.at(0)[ref.column("m0")], ND, element + " mass", stats);
      continue;
    }
    EXPECT_EQ(ref.rows.size(), 3u);
    for (const auto& row : ref.rows) {
      const double *u = &row[ref.column("u0")], *v = &row[ref.column("v0")];
      std::vector<double> zero(ND, 0.0), fe(ND), fd(ND), Ke(ND * ND);
      E::template compute<true>(p, Rayleigh{}, xe, u, zero.data(), {}, {}, fe.data(), reinterpret_cast<double(*)[ND]>(Ke.data()));
      double s[E::NGP][8];
      E::section_forces(p, xe, u, {}, s);
      if (row[0] == 0.0) {  // the rigid motion: rounding of the forces its displacements would give
        const double size = max_abs(Ke.data(), ND * ND) * max_abs(u, ND);
        for (int i = 0; i < ND; ++i) EXPECT_NEAR(fe[i], row[ref.column("f0") + i], 1e-14 * size);
      } else {
        compare(fe.data(), &row[ref.column("f0")], ND, element + " force", stats);
        // Forces and moments have units of their own.
        for (int g = 0; g < E::NGP; ++g) {
          compare(s[g], &row[ref.column("s0") + 8 * g], 3, element + " membrane forces", stats);
          compare(s[g] + 3, &row[ref.column("s0") + 8 * g + 3], 3, element + " moments", stats);
          compare(s[g] + 6, &row[ref.column("s0") + 8 * g + 6], 2, element + " shears", stats);
        }
      }
      compare(Ke.data(), &row[ref.column("K0")], ND * ND, element + " tangent", stats);
      compare(Ke.data(), &row[ref.column("K0_0")], ND * ND, element + " initial tangent", stats);
      const Rayleigh damp{0.0, r[1], r[2], r[3]};
      E::template compute<false>(p, damp, xe, zero.data(), v, {}, {}, fd.data(), nullptr);
      for (int i = 0; i < ND; ++i) fd[i] += r[0] * m[i] * v[i];
      compare(fd.data(), &row[ref.column("d0")], ND, element + " damping force", stats);
    }
  }
  return files;
}

TEST(ShellsReference, MatchOpenSees) {
  std::map<std::string, Stat> stats;
  EXPECT_EQ(check_files<Quad>("ASDShellQ4", stats), 12);
  EXPECT_EQ(check_files<Tri>("ASDShellT3", stats), 8);
  for (const auto& [name, st] : stats)
    std::printf("  %-32s %6ld/%6ld bit-identical, max error %.2e of the largest entry\n", name.c_str(), st.bitwise, st.values,
                st.max_rel);
}

}  // namespace
