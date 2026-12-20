// EmbeddedNodeContact (physics/elements/embedded_node_contact.hpp), a port of OpenSees' element of pull request
// #1828: the closed forms of the pull request's own verification script (test_EmbeddedNodeContact.tcl, T1-T3), the
// tangent against the force's derivative, and the stable step's omega^2 against the eigenvalue.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <vector>

#include "physics/elements/embedded_node_contact.hpp"

namespace femorax {
namespace {

using Elem = EmbeddedNodeContact;

// The pull request's tetrahedron: corners (0,0,0), (1,0,0), (0,1,0), (0,0,1), the embedded node at (0.2,0.2,0.2).
const double kX[5][3] = {{0.2, 0.2, 0.2}, {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

Elem::Params params(int int_type, double ox = 0.0, double oy = 0.0, double oz = 1.0) {
  Elem::Params p;
  p.Kn = 1.0e4;
  p.Kt = 1.0e4;
  p.mu = 0.5;
  p.use_implex = int_type;
  const double n = std::sqrt(ox * ox + oy * oy + oz * oz);
  p.orient[0] = ox / n;
  p.orient[1] = oy / n;
  p.orient[2] = oz / n;
  return p;
}

// One element with committed and trial state, committed by a swap as the kernels do.
struct Point {
  std::vector<double> committed = std::vector<double>(Elem::POINT_STATE, 0.0);
  std::vector<double> trial = std::vector<double>(Elem::POINT_STATE, 0.0);
  PointArray<const double> c() const { return {committed.data(), 1, Elem::POINT_STATE}; }
  PointArray<double> t() { return {trial.data(), 1, Elem::POINT_STATE}; }
  void commit() { std::swap(committed, trial); }
};

// The pull request's path: the host fixed, the embedded node's x and z prescribed (Path series of T1).
double path(const std::vector<double>& t, const std::vector<double>& v, double time) {
  for (std::size_t i = 1; i < t.size(); ++i)
    if (time <= t[i]) return v[i - 1] + (v[i] - v[i - 1]) * (time - t[i - 1]) / (t[i] - t[i - 1]);
  return v.back();
}

struct Response {
  double fe[Elem::NDOF];
  double sig[3];
  double eps[3];
};

// Runs the path to `until` in steps of 0.05 with a commit after each, as OpenSees' static analysis with every DOF
// prescribed; returns the response at the last step.
Response run_to(const Elem::Params& p, Point& pt, double& time, double until) {
  Response r{};
  while (time < until - 0.025) {
    time += 0.05;
    double ue[Elem::NDOF] = {};
    ue[0] = path({0, 1, 3, 5, 6, 7, 100}, {0, 0, 0.02, 0.0, 0.0, 0.0, 0.0}, time);
    ue[2] = path({0, 1, 6, 7, 100}, {0, -0.01, -0.01, 0.01, 0.01}, time);
    Elem::compute<false>(p, Rayleigh{}, kX, ue, nullptr, pt.c(), pt.t(), r.fe, nullptr);
    // The force's local values (OpenSees' localForce): the same update from the same committed state.
    Elem::local_force(p, kX, ue, pt.c().point(0), r.sig);
    Elem::Geometry g;
    Elem::geometry(p, kX, g);
    Elem::strain(g, ue, r.eps);
    pt.commit();
  }
  return r;
}

TEST(EmbeddedNodeContact, TheShapeFunctionsAndTheFrameAreThePullRequests) {
  double N[4];
  ASSERT_TRUE(Elem::shape_functions(kX, N));
  EXPECT_NEAR(N[0], 0.4, 1e-15);
  for (int i = 1; i < 4; ++i) EXPECT_NEAR(N[i], 0.2, 1e-15);
  // -orient 0 0 1: n = +z, t1 = +y, t2 = -x.
  double T[3][3];
  Elem::rotation(params(0).orient, T);
  const double want[3][3] = {{0, 0, 1}, {0, 1, 0}, {-1, 0, 0}};
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) EXPECT_NEAR(T[i][j], want[i][j], 1e-15);
  // A flat tetrahedron is refused.
  double flat[5][3] = {{0.2, 0.2, 0}, {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {1, 1, 0}};
  EXPECT_FALSE(Elem::shape_functions(flat, N));
}

TEST(EmbeddedNodeContact, ThePullRequestsImplicitPath) {
  // T1: compression, stick, slip, unloading, reverse slip, separation.
  const auto p = params(0);
  Point pt;
  double time = 0.0;
  auto r = run_to(p, pt, time, 1.0);
  EXPECT_NEAR(r.sig[0], -100.0, 1e-6);  // N = Kn dz
  const double N[4] = {0.4, 0.2, 0.2, 0.2};
  double sum = r.fe[2];
  for (int i = 1; i <= 4; ++i) {
    EXPECT_NEAR(r.fe[3 * i + 2], N[i - 1] * 100.0, 1e-6);  // the host's reactions
    sum += r.fe[3 * i + 2];
  }
  EXPECT_NEAR(sum, 0.0, 1e-8);
  r = run_to(p, pt, time, 1.25);
  EXPECT_NEAR(std::hypot(r.sig[1], r.sig[2]), 25.0, 1e-6);  // stick: Kt ux
  r = run_to(p, pt, time, 3.0);
  EXPECT_NEAR(std::hypot(r.sig[1], r.sig[2]), 50.0, 1e-6);  // slip: mu |N|
  EXPECT_NEAR(r.eps[2], -0.02, 1e-10);                       // the local jump along t2 = -x
  r = run_to(p, pt, time, 3.5);
  EXPECT_NEAR(r.sig[2], 0.0, 1e-6);  // elastic unloading
  r = run_to(p, pt, time, 5.0);
  EXPECT_NEAR(r.sig[2], 50.0, 1e-6);  // reverse slip
  r = run_to(p, pt, time, 7.0);
  EXPECT_NEAR(r.sig[0], 0.0, 1e-8);  // separation
  EXPECT_NEAR(std::hypot(r.sig[1], r.sig[2]), 0.0, 1e-6);
  EXPECT_NEAR(r.fe[2], 0.0, 1e-8);
}

TEST(EmbeddedNodeContact, ThePullRequestsImplexPath) {
  // T2: the same path with IMPL-EX, within the pull request's tolerances.
  const auto p = params(1);
  Point pt;
  double time = 0.0;
  auto r = run_to(p, pt, time, 1.0);
  EXPECT_NEAR(r.sig[0], -100.0, 1e-6);
  r = run_to(p, pt, time, 3.0);
  EXPECT_NEAR(std::hypot(r.sig[1], r.sig[2]), 50.0, 0.5);
  r = run_to(p, pt, time, 5.0);
  EXPECT_NEAR(r.sig[2], 50.0, 0.5);
  r = run_to(p, pt, time, 7.5);
  EXPECT_NEAR(r.sig[0], 0.0, 1e-8);
}

TEST(EmbeddedNodeContact, ALinearFieldGivesNoForce) {
  // T3: u = A X + c on the host and the embedded node.
  const auto p = params(0, 0.3, 0.4, 0.866);
  double ue[Elem::NDOF];
  for (int a = 0; a < 5; ++a) {
    const double x = kX[a][0], y = kX[a][1], z = kX[a][2];
    ue[3 * a] = 0.1 + 0.01 * x + 0.02 * y;
    ue[3 * a + 1] = -0.2 - 0.03 * x + 0.01 * z;
    ue[3 * a + 2] = 0.3 + 0.02 * x + 0.01 * y - 0.02 * z;
  }
  Point pt;
  double fe[Elem::NDOF];
  Elem::compute<false>(p, Rayleigh{}, kX, ue, nullptr, pt.c(), pt.t(), fe, nullptr);
  for (double f : fe) EXPECT_NEAR(f, 0.0, 1e-8);
  Elem::Geometry g;
  Elem::geometry(p, kX, g);
  double eps[3];
  Elem::strain(g, ue, eps);
  for (double e : eps) EXPECT_NEAR(e, 0.0, 1e-12);
}

TEST(EmbeddedNodeContact, TheOperatorIsTheForcesDerivative) {
  // In compression and stick, the implicit law's operator (its numerical tangent) against central differences
  // of the force, and its diagonal; the initial operator is diag(Kn, Kt, Kt) in the local frame.
  const auto p = params(0, 0.2, -0.1, 1.0);
  double ue[Elem::NDOF] = {};
  ue[0] = 0.001, ue[1] = -0.0005, ue[2] = -0.004;
  Point pt;
  for (int dir = 0; dir < Elem::NDOF; ++dir) {
    double x[Elem::NDOF] = {}, y[Elem::NDOF], fp[Elem::NDOF], fm[Elem::NDOF], u[Elem::NDOF];
    x[dir] = 1.0;
    Elem::operator_apply(p, Rayleigh{}, OperatorCoefficients{}, kX, ue, x, pt.c(), pt.t(), false, y);
    const double h = 1e-7;
    for (int k = 0; k < Elem::NDOF; ++k) u[k] = ue[k] + (k == dir ? h : 0.0);
    Elem::compute<false>(p, Rayleigh{}, kX, u, nullptr, pt.c(), pt.t(), fp, nullptr);
    for (int k = 0; k < Elem::NDOF; ++k) u[k] = ue[k] - (k == dir ? h : 0.0);
    Elem::compute<false>(p, Rayleigh{}, kX, u, nullptr, pt.c(), pt.t(), fm, nullptr);
    for (int k = 0; k < Elem::NDOF; ++k) EXPECT_NEAR(y[k], (fp[k] - fm[k]) / (2 * h), 1e-4 * p.Kn) << dir << " " << k;
    double d[Elem::NDOF];
    Elem::operator_apply(p, Rayleigh{}, OperatorCoefficients{}, kX, ue, x, pt.c(), pt.t(), true, d);
    EXPECT_NEAR(d[dir], y[dir], 1e-9 * p.Kn);
  }
}

TEST(EmbeddedNodeContact, TheStableStepUsesTheNodesMasses) {
  // omega^2 = max(Kn, Kt) sum_i w_i^2 / m_i with equal masses on each node's DOFs: the largest eigenvalue of
  // M^-1 B^T diag(Kn, Kt, Kt) B.
  auto p = params(0, 0.3, 0.4, 0.866);
  p.Kt = 0.5e4;
  const double m[5] = {0.7, 1.3, 2.0, 0.4, 1.1};
  double mass[Elem::NDOF];
  for (int a = 0; a < 5; ++a)
    for (int d = 0; d < 3; ++d) mass[3 * a + d] = m[a];
  Elem::Geometry g;
  Elem::geometry(p, kX, g);
  Eigen::MatrixXd K = Eigen::MatrixXd::Zero(Elem::NDOF, Elem::NDOF);
  const double C[3] = {p.Kn, p.Kt, p.Kt};
  for (int a = 0; a < Elem::NDOF; ++a)
    for (int b = 0; b < Elem::NDOF; ++b)
      for (int r = 0; r < 3; ++r) K(a, b) += Elem::B(g, r, a) * C[r] * Elem::B(g, r, b);
  Eigen::VectorXd s(Elem::NDOF);
  for (int a = 0; a < Elem::NDOF; ++a) s(a) = 1.0 / std::sqrt(mass[a]);
  const Eigen::MatrixXd A = s.asDiagonal() * K * s.asDiagonal();
  const double exact = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(A).eigenvalues().maxCoeff();
  Point pt;
  const double bound = Elem::max_omega_sq(p, kX, pt.c(), mass);
  EXPECT_GE(bound, exact * (1 - 1e-12));
  EXPECT_LE(bound, 2.0 * exact);  // Kn and Kt differ: the bound takes the larger for every direction
  // With Kt = Kn the bound is the eigenvalue itself.
  p.Kt = p.Kn;
  Eigen::MatrixXd K2 = Eigen::MatrixXd::Zero(Elem::NDOF, Elem::NDOF);
  for (int a = 0; a < Elem::NDOF; ++a)
    for (int b = 0; b < Elem::NDOF; ++b)
      for (int r = 0; r < 3; ++r) K2(a, b) += Elem::B(g, r, a) * p.Kn * Elem::B(g, r, b);
  const Eigen::MatrixXd A2 = s.asDiagonal() * K2 * s.asDiagonal();
  const double exact2 = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(A2).eigenvalues().maxCoeff();
  EXPECT_NEAR(Elem::max_omega_sq(p, kX, pt.c(), mass), exact2, 1e-10 * exact2);
}

}  // namespace
}  // namespace femorax
