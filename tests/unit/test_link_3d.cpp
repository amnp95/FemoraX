// Link3d (docs/design.md, "Cables, links and yielding steel"):
//   - against OpenSees' TwoNodeLink (tests/reference/drivers/two_node_link.cpp): a skew link of finite length, one with both
//     nodes at one place, one on 3-DOF nodes, through 120 steps that make the slipping and yielding laws slip and yield;
//   - rigid motion of the two nodes gives no force and the end forces are in equilibrium, in force and moment, whatever the axes
//     and the springs' place are;
//   - the operator, its stored form and its diagonal are the tangent's; the stable step is the exact eigenvalue;
//   - a friction damper takes energy out of an explicit run at 0.9 of its own limit, at the rate of its force.

#include "physics/elements/link_3d.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "reference_data.hpp"

namespace {

using namespace femorax;
using namespace femorax::test;

// Local axes from the direction x and a vector yp in the xy plane (OpenSees' setUp).
void axes(const double* x, const double* yp, double T[3][3]) {
  const auto cross = [](const double* a, const double* b, double* c) {
    c[0] = a[1] * b[2] - a[2] * b[1], c[1] = a[2] * b[0] - a[0] * b[2], c[2] = a[0] * b[1] - a[1] * b[0];
  };
  double z[3], y[3];
  cross(x, yp, z);
  cross(z, x, y);
  const double* v[3] = {x, y, z};
  for (int r = 0; r < 3; ++r) {
    const double n = std::sqrt(v[r][0] * v[r][0] + v[r][1] * v[r][1] + v[r][2] * v[r][2]);
    for (int i = 0; i < 3; ++i) T[r][i] = v[r][i] / n;
  }
}

template <class L>
struct Buffers {
  std::vector<double> a = std::vector<double>(static_cast<std::size_t>(3 * L::POINT_STATE), 0.0), b = a;
  PointArray<const double> committed() const { return {a.data(), 3, L::POINT_STATE}; }
  PointArray<double> trial() { return {b.data(), 3, L::POINT_STATE}; }
  void commit() { std::swap(a, b); }
};

template <int NDF>
typename Link3d<NDF>::Params link_from(const ReferenceFile& ref, double (*xe)[3]) {
  using L = Link3d<NDF>;
  typename L::Params p;
  const auto n = ref.values("nodes"), ax = ref.values("axes"), s = ref.values("springs");
  for (int i = 0; i < 6; ++i) xe[i / 3][i % 3] = n[static_cast<std::size_t>(i)];
  axes(&ax[0], &ax[3], p.T);
  p.position = ref.values("shear").at(0);
  p.springs = static_cast<int>(s.size() / 12);
  for (int i = 0; i < p.springs; ++i) {
    const double* v = &s[static_cast<std::size_t>(12 * i)];
    p.direction[i] = static_cast<int>(v[0]);
    p.law[i].type = static_cast<int>(v[1]);
    for (int k = 0; k < kUniaxialMaxParam; ++k) p.law[i].v[k] = v[2 + k];
  }
  return p;
}

template <int NDF>
void follow_opensees(const ReferenceFile& ref) {
  using L = Link3d<NDF>;
  double xe[2][3];
  const auto p = link_from<NDF>(ref, xe);
  const auto at = [&](const char* c) { return static_cast<std::size_t>(ref.column(c)); };
  const auto full = [](int k) { return static_cast<std::size_t>(k / NDF * 6 + k % NDF); };
  double size[2] = {}, k_size[2] = {}, worst_f = 0.0, worst_K = 0.0;  // forces, moments
  for (const auto& row : ref.rows)
    for (std::size_t k = 0; k < 12; ++k) {
      size[k % 6 / 3] = std::max(size[k % 6 / 3], std::fabs(row[at("f0") + k]));
      k_size[k % 6 / 3] = std::max(k_size[k % 6 / 3], std::fabs(row[at("K0") + 13 * k]));
    }
  Buffers<L> s;
  std::vector<double> K0;
  int softened = 0;
  for (const auto& row : ref.rows) {
    double u[L::NDOF], away[L::NDOF], v[L::NDOF] = {}, f[L::NDOF], K[L::NDOF][L::NDOF];
    for (int k = 0; k < L::NDOF; ++k) u[k] = row[at("u0") + full(k)], away[k] = -2.0 * u[k];
    L::template compute<false>(p, Rayleigh{}, xe, away, v, s.committed(), s.trial(), f, nullptr);  // leaves nothing behind
    L::template compute<true>(p, Rayleigh{}, xe, u, v, s.committed(), s.trial(), f, K);
    for (int k = 0; k < L::NDOF; ++k) worst_f = std::max(worst_f, std::fabs(f[k] - row[at("f0") + full(k)]) / size[k % NDF / 3]);
    if (static_cast<int>(row[0]) % 10 == 0) {
      if (K0.empty()) K0.assign(&K[0][0], &K[0][0] + L::NDOF * L::NDOF);
      softened += std::fabs(K[0][0] - K0[0]) > 0.01 * K0[0] ? 1 : 0;
      for (int i = 0; i < L::NDOF; ++i)
        for (int j = 0; j < L::NDOF; ++j)
          worst_K = std::max(worst_K, std::fabs(K[i][j] - row[at("K0") + full(i) * 12 + full(j)]) /
                                          std::sqrt(k_size[i % NDF / 3] * k_size[j % NDF / 3]));
    }
    s.commit();
  }
  std::printf("  %-6s forces within %.1e, tangents within %.1e of OpenSees'; softer in %d of 12 tangents\n",
              ref.header.at("case").c_str(), worst_f, worst_K, softened);
  EXPECT_LE(worst_f, 1e-13);
  EXPECT_LE(worst_K, 1e-13);
  EXPECT_GT(softened, 3) << "the laws should slip and yield";
}

TEST(Link3d, MatchesOpenSeesTwoNodeLink) {
  const auto files = reference_files("element", "TwoNodeLink_");
  ASSERT_EQ(files.size(), 3u);
  for (const auto& path : files) {
    const ReferenceFile ref = read_reference(path);
    ASSERT_EQ(ref.header.at("opensees_commit"), opensees_tetrahedra_commit);
    ASSERT_EQ(ref.rows.size(), 120u);
    if (ref.values("ndf").at(0) == 3.0) follow_opensees<3>(ref);
    else follow_opensees<6>(ref);
  }
}

using L6 = Link3d<6>;
UniaxialParams elastic(double k) {
  UniaxialParams u;
  u.type = static_cast<int>(UniaxialType::Elastic);
  u.v[0] = u.v[1] = k;
  return u;
}
UniaxialParams slipping(double k, double force) {
  UniaxialParams u;
  u.type = static_cast<int>(UniaxialType::ElasticPP);
  u.v[0] = k, u.v[1] = force, u.v[2] = -force;
  return u;
}

TEST(Link3d, RigidMotionGivesNoForceAndTheEndForcesBalance) {
  std::mt19937 gen(11);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  for (int trial = 0; trial < 50; ++trial) {
    L6::Params p;
    double xe[2][3], x[3], y[3];
    for (int i = 0; i < 3; ++i) xe[0][i] = 2 * uniform(gen), xe[1][i] = 2 * uniform(gen), x[i] = uniform(gen), y[i] = uniform(gen);
    axes(x, y, p.T);
    p.position = 0.5 + 0.5 * uniform(gen);
    p.springs = 6;
    for (int s = 0; s < 6; ++s) p.direction[s] = (s + trial) % 6, p.law[s] = elastic(1e4 * (1.5 + uniform(gen)));
    double w[3], t[3], u[12], v[12] = {}, f[12];
    for (int i = 0; i < 3; ++i) w[i] = uniform(gen), t[i] = uniform(gen);
    for (int a = 0; a < 2; ++a)
      for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        u[6 * a + i] = t[i] + w[j] * xe[a][k] - w[k] * xe[a][j];
        u[6 * a + 3 + i] = w[i];
      }
    Buffers<L6> s;
    L6::compute<false>(p, Rayleigh{}, xe, u, v, s.committed(), s.trial(), f, nullptr);
    for (const double x0 : f) EXPECT_NEAR(x0, 0.0, 1e-10);
    for (double& x0 : u) x0 = 0.01 * uniform(gen);
    L6::compute<false>(p, Rayleigh{}, xe, u, v, s.committed(), s.trial(), f, nullptr);
    for (int i = 0; i < 3; ++i) {
      const int j = (i + 1) % 3, k = (i + 2) % 3;
      EXPECT_NEAR(f[i] + f[6 + i], 0.0, 1e-11);
      double moment = f[3 + i] + f[9 + i];
      for (int a = 0; a < 2; ++a) moment += xe[a][j] * f[6 * a + k] - xe[a][k] * f[6 * a + j];
      EXPECT_NEAR(moment, 0.0, 1e-10);
    }
  }
}

TEST(Link3d, TheOperatorIsTheTangentAndTheStepTheExactEigenvalue) {
  L6::Params p;
  const double x[3] = {0.3, 1.0, -0.4}, y[3] = {1.0, 0.1, 0.2}, xe[2][3] = {{0, 0, 0}, {0.8, -0.3, 0.6}};
  axes(x, y, p.T);
  p.springs = 5;
  const int directions[5] = {0, 2, 3, 1, 5};
  for (int s = 0; s < 5; ++s) p.direction[s] = directions[s], p.law[s] = s % 2 == 0 ? slipping(2e4 + 3e3 * s, 40.0) : elastic(1e4 + 2e3 * s);
  std::mt19937 gen(13);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  double u[12], v[12] = {}, d[12], f[12], K[12][12], K0[12][12], T[L6::NTANGENT];
  Buffers<L6> s;
  L6::compute<true>(p, Rayleigh{}, xe, v, v, s.committed(), s.trial(), f, K0);
  for (int i = 0; i < 12; ++i) u[i] = 0.004 * uniform(gen), d[i] = uniform(gen);
  L6::compute<true>(p, Rayleigh{}, xe, u, v, s.committed(), s.trial(), f, K);
  L6::store_tangent(p, Rayleigh{}, xe, u, s.committed(), s.trial(), {T, 1});
  for (const bool initial : {false, true})
    for (const bool diagonal : {false, true}) {
      double y1[12], y2[12];
      const OperatorCoefficients k{1.7, 3.0, 5.0, initial};
      L6::operator_apply(p, Rayleigh{}, k, xe, u, d, s.committed(), s.trial(), diagonal, y1);
      L6::operator_apply_stored(p, Rayleigh{}, k, xe, {T, 1}, d, diagonal, y2);
      for (int i = 0; i < 12; ++i) {
        const auto& A = initial ? K0 : K;
        double want = 0.0;
        if (diagonal) want = 1.7 * A[i][i];
        else
          for (int j = 0; j < 12; ++j) want += 1.7 * A[i][j] * d[j];
        EXPECT_NEAR(y1[i], want, 1e-9);
        EXPECT_EQ(y1[i], y2[i]);
      }
    }
  // K0 phi = omega^2 M phi, one DOF fixed (no mass).
  double m[12], S[12][12];
  for (double& a : m) a = 1.5 + uniform(gen);
  m[7] = 0.0;
  for (int i = 0; i < 12; ++i)
    for (int j = 0; j < 12; ++j) S[i][j] = m[i] > 0.0 && m[j] > 0.0 ? K0[i][j] / std::sqrt(m[i] * m[j]) : 0.0;
  const double exact = max_eigenvalue_symmetric(S);
  EXPECT_NEAR(L6::max_omega_sq(p, xe, s.committed(), m), exact, 1e-11 * exact);
  EXPECT_EQ(L6::max_omega_sq(p, xe, s.committed()), 0.0);
}

// Explicit steps (velocities at half steps) of a mass on a friction damper, at 0.9 of the damper's own limit: while it slips the
// speed falls by the force over the mass, and it comes to rest: friction never adds energy.
TEST(Link3d, AFrictionDamperStopsAMassInAnExplicitRun) {
  using L = Link3d<3>;
  L::Params p;
  p.springs = 1;
  const double force = 5.0e4, k = 4.0e8, M = 20.0e3;
  p.law[0] = slipping(k, force);
  const double xe[2][3] = {{0, 0, 0}, {0, 0, 0}}, mass[6] = {0, 0, 0, M, M, M};
  Buffers<L> s;
  const double dt = 0.9 * L::critical_dt(p, Rayleigh{}, ExplicitScheme::ExplicitDifference, xe, s.committed(), mass);
  EXPECT_NEAR(dt, 0.9 * 2.0 / std::sqrt(k / M), 1e-15);
  double u = 0.0, v = 1.0, fastest = 0.0;
  const double stop = M * 1.0 / force;  // the time it slips
  const int steps = static_cast<int>(3.0 * stop / dt);
  double distance = 0.0;
  for (int n = 0; n < steps; ++n) {
    const double ue[6] = {0, 0, 0, u, 0, 0}, ve[6] = {};
    double f[6];
    L::compute<false>(p, Rayleigh{}, xe, ue, ve, s.committed(), s.trial(), f, nullptr);
    s.commit();
    v -= dt * f[3] / M;
    u += dt * v;
    fastest = std::max(fastest, std::fabs(v));
    if (n * dt > 0.1 * stop && n * dt < 0.9 * stop) {
      EXPECT_NEAR(v, 1.0 - n * dt / stop, 0.03);
    }
    distance = u;
  }
  EXPECT_LE(fastest, 1.0);
  // M v0^2 / (2 F), and the half step before the first force acts.
  EXPECT_NEAR(distance, 0.5 * stop + 0.5 * dt, 0.005 * stop);
  EXPECT_LE(std::fabs(v), 1.05 * force / std::sqrt(k * M) / std::sqrt(1.0 - 0.81));  // what the elastic spring keeps, as sampled
}

}  // namespace
