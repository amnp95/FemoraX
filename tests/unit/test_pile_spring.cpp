// The spring of the pile-soil interface as physics (physics/interfaces/pile_spring.hpp; docs/design.md,
// "Embedded piles", step 7): the banded table in series with a slider at each node and lateral direction.
//   - without sliders the forces are K_b gap, K_b = L L^T from the banded factor;
//   - with sliders, at every step of a path with reversals: the iteration converges, the forces are
//     K_b (gap - E g) with g the chains' stretches, and each chain's stretch is its own update under its
//     own force (the equations of the model hold); the committed state is not touched;
//   - yielding softens the lateral response, leaves the axial one alone, and leaves a force behind when
//     the gap returns to zero.

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <cmath>
#include <cstdio>
#include <vector>

#include "compile/pile_slice.hpp"
#include "physics/elements/pile_spring_element.hpp"
#include "physics/interfaces/pile_spring.hpp"

namespace {

using Spring = femorax::PileSpring<8>;
using Chain = Spring::Chain;

struct SpringCase {
  Spring::Params p{};
  Eigen::MatrixXd K, E;
};

SpringCase make(bool sliders, int band = femorax::kPileBand) {
  SpringCase s;
  Spring::Params& p = s.p;
  p.n = 7;
  p.band = band;
  p.sliders = sliders;
  const double e[3][3] = {{0.0, 0.0, -1.0}, {0.8, 0.6, 0.0}, {0.6, -0.8, 0.0}};  // a vertical pile, its lateral axes turned
  for (int i = 0; i < 3; ++i)
    for (int k = 0; k < 3; ++k) p.e[i][k] = e[i][k];
  const int nd = 6 * p.n;
  Eigen::MatrixXd L = Eigen::MatrixXd::Zero(nd, nd);
  unsigned seed = 12345u;
  const auto rnd = [&]() {
    seed = seed * 1664525u + 1013904223u;
    return (seed >> 8) / 16777216.0 - 0.5;
  };
  for (int i = 0; i < nd; ++i) {
    const int j0 = Spring::first_column(p, i);
    for (int j = j0; j <= i; ++j) {
      L(i, j) = (i == j ? 300.0 + 60.0 * rnd() : 40.0 * rnd()) * (i % 6 < 3 ? 1.0 : 0.3);  // sqrt of kN/m: K of the order of 1e5
      p.L[i * Spring::LW + (j - j0)] = L(i, j);
    }
  }
  Spring::setup(p);
  s.K = L * L.transpose();
  s.E = Eigen::MatrixXd::Zero(nd, 2 * p.n);
  for (int q = 0; q < 2 * p.n; ++q)
    for (int k = 0; k < 3; ++k) s.E(6 * (q / 2) + k, q) = e[q % 2 + 1][k];
  // Chains from a curve that softens more and more; the missing flexibility of the order of 1 / K.
  femorax::compile::PileSoftening curve;
  for (int i = 0; i <= 80; ++i) {
    const double x = 0.25 * i;
    curve.p.push_back(std::max(x, 1e-6) * 18.0);
    curve.factor.push_back(1.0 + 0.05 * x * x);
  }
  for (int q = 0; q < 2 * p.n; ++q) femorax::compile::pile_slider_chain(curve, 18.0, q < 2 ? 0.25 : 0.5, 1.0e-5, 1.0, p.chain[q]);
  return s;
}

// The chain in the lateral plane (circular thresholds): along an axis it is the chain on that axis bit for
// bit; along 45 degrees each part yields when the force's length passes its threshold (the axis-by-axis
// chains would wait for each component to pass it, at sqrt 2 times the force); its compliance is the
// stretch's derivative (finite differences) and symmetric.
TEST(PileSpring, ThePlaneChainYieldsUnderTheResultant) {
  using C = femorax::SliderChain<femorax::kPileSliderParts>;
  C::Params cp{};
  for (int j = 0; j < femorax::kPileSliderParts; ++j) {
    cp.c[j] = 1.0e-4 * (j + 1);
    cp.lam[j] = 2.0 * j;
  }
  std::vector<double> zero(C::NSTATE, 0.0), tx(C::NSTATE), ty(C::NSTATE), t1(C::NSTATE);
  // Along x.
  for (const double f : {0.5, 3.0, 11.0, -7.0}) {
    const double fa[2] = {f, 0.0};
    double st[2], cc[2][2], s1, c1;
    C::update_plane(cp, {zero.data(), 1}, {zero.data(), 1}, {tx.data(), 1}, {ty.data(), 1}, fa, st, cc);
    C::update(cp, {zero.data(), 1}, {t1.data(), 1}, f, s1, c1);
    EXPECT_EQ(st[0], s1);
    EXPECT_EQ(st[1], 0.0);
    EXPECT_EQ(cc[0][0], c1);
  }
  // Along 45 degrees, a force of length 7: the parts with thresholds below 7 move (axis by axis only those
  // below 7 / sqrt 2 = 4.95 would).
  const double f45[2] = {7.0 / std::sqrt(2.0), 7.0 / std::sqrt(2.0)};
  double st[2], cc[2][2];
  C::update_plane(cp, {zero.data(), 1}, {zero.data(), 1}, {tx.data(), 1}, {ty.data(), 1}, f45, st, cc);
  double radial = 0.0;  // the stretch along the force: sum over moving parts of c_j (7 - lam_j)
  for (int j = 0; j < femorax::kPileSliderParts; ++j)
    if (cp.lam[j] < 7.0) radial += cp.c[j] * (7.0 - cp.lam[j]);
  EXPECT_NEAR((st[0] + st[1]) / std::sqrt(2.0), radial, 1e-15);
  EXPECT_NEAR(st[0], st[1], 1e-18);
  // The compliance against finite differences, at a general point from a loaded state.
  std::vector<double> cx(C::NSTATE), cy(C::NSTATE);
  const double f0[2] = {9.0, -4.0};
  C::update_plane(cp, {zero.data(), 1}, {zero.data(), 1}, {cx.data(), 1}, {cy.data(), 1}, f0, st, cc);  // committed: after f0
  const double f1[2] = {12.0, 1.5};
  C::update_plane(cp, {cx.data(), 1}, {cy.data(), 1}, {tx.data(), 1}, {ty.data(), 1}, f1, st, cc);
  for (int k = 0; k < 2; ++k) {
    double fp[2] = {f1[0], f1[1]}, fm[2] = {f1[0], f1[1]}, sp[2], sm[2], dummy[2][2];
    fp[k] += 1e-6;
    fm[k] -= 1e-6;
    C::update_plane(cp, {cx.data(), 1}, {cy.data(), 1}, {tx.data(), 1}, {ty.data(), 1}, fp, sp, dummy);
    C::update_plane(cp, {cx.data(), 1}, {cy.data(), 1}, {tx.data(), 1}, {ty.data(), 1}, fm, sm, dummy);
    for (int i = 0; i < 2; ++i) EXPECT_NEAR((sp[i] - sm[i]) / 2e-6, cc[i][k], 1e-6 * std::abs(cc[0][0]));
  }
  EXPECT_NEAR(cc[0][1], cc[1][0], 1e-18);
}

TEST(PileSpring, TheBandedTableAlone) {
  for (const int band : {femorax::kPileBand, 4, femorax::kPileMaxBand}) {
  SCOPED_TRACE(band);
  const SpringCase s = make(false, band);
  const int nd = 42;
  // S is E^T K E inside its band, and K has no entry outside it.
  const Eigen::MatrixXd S = s.E.transpose() * s.K * s.E;
  for (int q = 0; q < 14; ++q)
    for (int r = 0; r < 14; ++r) {
      if (std::abs(q - r) <= Spring::SB) EXPECT_NEAR(s.p.S[q * (2 * Spring::SB + 1) + (r - q + Spring::SB)], S(q, r), 1e-9 * S.norm());
      else EXPECT_NEAR(S(q, r), 0.0, 1e-9 * S.norm());
    }
  Eigen::VectorXd gap(nd);
  for (int i = 0; i < nd; ++i) gap(i) = 1e-3 * std::sin(1.0 + 0.7 * i);
  std::vector<double> committed(Spring::NSTATE, 0.0), trial(Spring::NSTATE, 1.0), lambda(nd);
  Spring::compute(s.p, {committed.data(), 1}, {trial.data(), 1}, gap.data(), lambda.data());
  const Eigen::VectorXd ref = s.K * gap;
  for (int i = 0; i < nd; ++i) EXPECT_NEAR(lambda[static_cast<std::size_t>(i)], ref(i), 1e-12 * ref.norm());
  EXPECT_TRUE(Spring::converged({trial.data(), 1}));
  }
}

void sliders_path(int band) {
  SCOPED_TRACE(band);
  const SpringCase s = make(true, band);
  const int nd = 42, ns = 14;
  Eigen::VectorXd shape(nd);
  for (int a = 0; a < 7; ++a) {
    const double lateral = 4.0e-3 * std::exp(-0.5 * a), axial = 1.0e-3;
    for (int k = 0; k < 3; ++k) shape(6 * a + k) = lateral * (0.9 * s.p.e[1][k] + 0.3 * s.p.e[2][k]) + axial * s.p.e[0][k];
    for (int k = 3; k < 6; ++k) shape(6 * a + k) = 2.0e-4 * std::cos(a + k);
  }
  std::vector<double> committed(Spring::NSTATE, 0.0), trial(Spring::NSTATE), lambda(nd);
  const double path[] = {0.02, 0.2, 0.5, 1.0, 0.7, 0.2, -0.4, -1.0, -0.3, 0.0, 0.6, 1.0};
  double softest = 1.0, at_zero = 0.0, at_one[2] = {};
  int ones = 0;
  for (const double t : path) {
    const Eigen::VectorXd gap = t * shape;
    const std::vector<double> before = committed;
    Spring::compute(s.p, {committed.data(), 1}, {trial.data(), 1}, gap.data(), lambda.data());
    ASSERT_TRUE(Spring::converged({trial.data(), 1})) << t;
    EXPECT_EQ(committed, before);
    Eigen::VectorXd g(ns), lam = Eigen::Map<Eigen::VectorXd>(lambda.data(), nd);
    for (int q = 0; q < ns; ++q) {
      g(q) = 0.0;
      for (int j = 0; j < Chain::NSTATE; ++j) g(q) += trial[static_cast<std::size_t>(q * Chain::NSTATE + j)];
    }
    const Eigen::VectorXd ref = s.K * (gap - s.E * g);
    EXPECT_LT((lam - ref).norm(), 1e-10 * (s.K * shape).norm()) << t;
    // Each node's chain (in the lateral plane) under its own force gives its own stretches.
    const Eigen::VectorXd lat = s.E.transpose() * lam;
    std::vector<double> wx(Chain::NSTATE), wy(Chain::NSTATE);
    for (int a = 0; a < ns / 2; ++a) {
      const double fa[2] = {lat(2 * a), lat(2 * a + 1)};
      double stretch[2], comp[2][2];
      Chain::update_plane(s.p.chain[2 * a], {&committed[static_cast<std::size_t>(2 * a * Chain::NSTATE)], 1},
                          {&committed[static_cast<std::size_t>((2 * a + 1) * Chain::NSTATE)], 1}, {wx.data(), 1}, {wy.data(), 1}, fa, stretch, comp);
      EXPECT_NEAR(stretch[0], g(2 * a), 1e-9 * shape.cwiseAbs().maxCoeff()) << t << " node " << a;
      EXPECT_NEAR(stretch[1], g(2 * a + 1), 1e-9 * shape.cwiseAbs().maxCoeff()) << t << " node " << a;
    }
    // Against the spring without sliders: softer sideways, the same along the pile's axis far down.
    const Eigen::VectorXd elastic = s.K * gap;
    if (t != 0.0) softest = std::min(softest, lat.norm() / (s.E.transpose() * elastic).norm());
    if (t == 0.0) at_zero = lam.norm() / (s.K * shape).norm();
    if (t == 1.0 && ones < 2) at_one[ones++] = lat(0);
    committed = trial;
  }
  EXPECT_LT(softest, 0.8);     // the sliders give way under the larger gaps
  EXPECT_GT(at_zero, 0.01);    // a force stays when the gap is back at zero
  // Back at the first peak: nearly the same force. The plane chain closes its loops exactly only for loads
  // of a fixed direction; here the lateral force turns a little along the path (1e-4 of it, 2026-11-27).
  EXPECT_NEAR(at_one[0], at_one[1], 1e-3 * std::abs(at_one[0]));
}

TEST(PileSpring, TheSlidersEquationsHoldAlongAPathWithReversals) {
  sliders_path(femorax::kPileBand);
  sliders_path(femorax::kPileMaxBand);  // a wider band (several pile nodes in a soil brick)
}

// The tangent is the derivative of the forces, elastic and with sliders moving, and it is symmetric.
void tangent_check(int band) {
  SCOPED_TRACE(band);
  const SpringCase s = make(true, band);
  const int nd = 42;
  Eigen::VectorXd shape(nd);
  for (int a = 0; a < 7; ++a) {
    for (int k = 0; k < 3; ++k) shape(6 * a + k) = 4.0e-3 * std::exp(-0.5 * a) * (0.9 * s.p.e[1][k] + 0.3 * s.p.e[2][k]) + 1.0e-3 * s.p.e[0][k];
    for (int k = 3; k < 6; ++k) shape(6 * a + k) = 2.0e-4 * std::cos(a + k);
  }
  std::vector<double> committed(Spring::NSTATE, 0.0), trial(Spring::NSTATE), work(Spring::NSTATE), lambda(nd), lp(nd), lm(nd), col(nd);
  // A committed state on the way up, then a state after a reversal.
  Eigen::VectorXd g0 = 0.8 * shape;
  Spring::compute(s.p, {committed.data(), 1}, {trial.data(), 1}, g0.data(), lambda.data());
  committed = trial;
  for (const double t : {1.0, 0.37}) {
    const Eigen::VectorXd gap = t * shape;
    Spring::compute(s.p, {committed.data(), 1}, {trial.data(), 1}, gap.data(), lambda.data());
    Eigen::MatrixXd T(nd, nd), FD(nd, nd);
    for (int j = 0; j < nd; ++j) {
      Eigen::VectorXd d = Eigen::VectorXd::Zero(nd);
      d(j) = 1.0;
      Spring::tangent_apply(s.p, {committed.data(), 1}, lambda.data(), d.data(), col.data());
      const double h = 1e-9;
      Eigen::VectorXd gp = gap + h * d, gm = gap - h * d;
      Spring::compute(s.p, {committed.data(), 1}, {work.data(), 1}, gp.data(), lp.data());
      Spring::compute(s.p, {committed.data(), 1}, {work.data(), 1}, gm.data(), lm.data());
      for (int i = 0; i < nd; ++i) {
        T(i, j) = col[static_cast<std::size_t>(i)];
        FD(i, j) = (lp[static_cast<std::size_t>(i)] - lm[static_cast<std::size_t>(i)]) / (2.0 * h);
      }
    }
    EXPECT_LT((T - FD).norm(), 1e-5 * T.norm()) << t;
    EXPECT_LT((T - T.transpose()).norm(), 1e-10 * T.norm()) << t;
    EXPECT_GT((s.K - T).norm(), 1e-3 * s.K.norm()) << t;  // softer than the elastic table
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(0.5 * (T + T.transpose()));
    EXPECT_GT(eig.eigenvalues().minCoeff(), 0.0) << t;
  }
}

TEST(PileSpring, TheTangentIsTheForcesDerivative) {
  tangent_check(femorax::kPileBand);
  tangent_check(femorax::kPileMaxBand);
}

// The spring as an element: its nodes the pile's, then their shadows.
TEST(PileSpring, AsAnElement) {
  using Elem = femorax::PileSpringElement<8>;
  static_assert(Elem::NDOF == 96 && Elem::NNODE == 16);
  const SpringCase s = make(true);
  const int nd = 42, H = Elem::HALF;
  std::vector<double> ue(Elem::NDOF, 0.0), ve(Elem::NDOF, 0.0), fe(Elem::NDOF), lambda(nd), gap(nd);
  for (int i = 0; i < nd; ++i) {
    ue[static_cast<std::size_t>(i)] = 2.0e-3 * std::sin(0.4 + 0.8 * i);
    ue[static_cast<std::size_t>(H + i)] = 1.2e-3 * std::cos(0.3 * i);
    gap[static_cast<std::size_t>(i)] = ue[static_cast<std::size_t>(i)] - ue[static_cast<std::size_t>(H + i)];
  }
  for (int i = nd; i < H; ++i) ue[static_cast<std::size_t>(i)] = ue[static_cast<std::size_t>(H + i)] = 7.0;  // the unused node: ignored
  std::vector<double> committed(Elem::NSTATE, 0.0), trial(Elem::NSTATE), t2(Elem::NSTATE);
  const femorax::PointArray<const double> cv{committed.data(), 1, Elem::POINT_STATE};
  double xe[Elem::NNODE][3] = {};
  Elem::compute<false>(s.p, femorax::Rayleigh{}, xe, ue.data(), ve.data(), cv, {trial.data(), 1, Elem::POINT_STATE}, fe.data(), nullptr);
  Spring::compute(s.p, {committed.data(), 1}, {t2.data(), 1}, gap.data(), lambda.data());
  EXPECT_EQ(trial, t2);
  EXPECT_TRUE(Elem::converged(femorax::PointArray<const double>{trial.data(), 1, Elem::POINT_STATE}));
  for (int i = 0; i < H; ++i) {
    const double expect = i < nd ? lambda[static_cast<std::size_t>(i)] : 0.0;
    EXPECT_EQ(fe[static_cast<std::size_t>(i)], expect);
    EXPECT_EQ(fe[static_cast<std::size_t>(H + i)], -expect);  // the shadows take the opposite: no net force
  }
  // The pile and its shadows moving together: no force.
  std::vector<double> rigid(Elem::NDOF, 0.0), fr(Elem::NDOF);
  for (int i = 0; i < nd; ++i) rigid[static_cast<std::size_t>(i)] = rigid[static_cast<std::size_t>(H + i)] = 0.01 * (1 + i % 5);
  Elem::compute<false>(s.p, femorax::Rayleigh{}, xe, rigid.data(), ve.data(), cv, {t2.data(), 1, Elem::POINT_STATE}, fr.data(), nullptr);
  for (const double v : fr) EXPECT_EQ(v, 0.0);
  // The operator is the derivative of the force; its diagonal is the operator's; the initial one is the table.
  std::vector<double> x(Elem::NDOF), y(Elem::NDOF), yd(Elem::NDOF), fp(Elem::NDOF), fm(Elem::NDOF), up(Elem::NDOF), um(Elem::NDOF);
  for (int i = 0; i < Elem::NDOF; ++i) x[static_cast<std::size_t>(i)] = std::sin(1.0 + 0.37 * i);
  femorax::OperatorCoefficients k;
  k.stiffness = 2.5;
  const femorax::PointArray<double> tv{t2.data(), 1, Elem::POINT_STATE};
  Elem::operator_apply(s.p, femorax::Rayleigh{}, k, xe, ue.data(), x.data(), cv, tv, false, y.data());
  const double h = 1e-9;
  for (int i = 0; i < Elem::NDOF; ++i) {
    up[static_cast<std::size_t>(i)] = ue[static_cast<std::size_t>(i)] + h * x[static_cast<std::size_t>(i)];
    um[static_cast<std::size_t>(i)] = ue[static_cast<std::size_t>(i)] - h * x[static_cast<std::size_t>(i)];
  }
  Elem::compute<false>(s.p, femorax::Rayleigh{}, xe, up.data(), ve.data(), cv, tv, fp.data(), nullptr);
  Elem::compute<false>(s.p, femorax::Rayleigh{}, xe, um.data(), ve.data(), cv, tv, fm.data(), nullptr);
  double scale = 0.0, worst = 0.0;
  for (int i = 0; i < Elem::NDOF; ++i) {
    const double fd = 2.5 * (fp[static_cast<std::size_t>(i)] - fm[static_cast<std::size_t>(i)]) / (2.0 * h);
    scale = std::max(scale, std::abs(fd));
    worst = std::max(worst, std::abs(fd - y[static_cast<std::size_t>(i)]));
  }
  EXPECT_LT(worst, 1e-5 * scale);
  Elem::operator_apply(s.p, femorax::Rayleigh{}, k, xe, ue.data(), x.data(), cv, tv, true, yd.data());
  for (int j = 0; j < nd; j += 5) {
    std::vector<double> unit(Elem::NDOF, 0.0), col(Elem::NDOF);
    unit[static_cast<std::size_t>(j)] = 1.0;
    Elem::operator_apply(s.p, femorax::Rayleigh{}, k, xe, ue.data(), unit.data(), cv, tv, false, col.data());
    EXPECT_NEAR(yd[static_cast<std::size_t>(j)], col[static_cast<std::size_t>(j)], 1e-12 * std::abs(col[static_cast<std::size_t>(j)]));
    EXPECT_NEAR(yd[static_cast<std::size_t>(H + j)], col[static_cast<std::size_t>(j)], 1e-12 * std::abs(col[static_cast<std::size_t>(j)]));
  }
  k.initial = true;
  Elem::operator_apply(s.p, femorax::Rayleigh{}, k, xe, ue.data(), x.data(), cv, tv, false, y.data());
  Eigen::VectorXd dx(nd);
  for (int i = 0; i < nd; ++i) dx(i) = x[static_cast<std::size_t>(i)] - x[static_cast<std::size_t>(H + i)];
  const Eigen::VectorXd ref = 2.5 * s.K * dx;
  for (int i = 0; i < nd; ++i) EXPECT_NEAR(y[static_cast<std::size_t>(i)], ref(i), 1e-11 * ref.norm());
  // The stable step's bound: not below the largest eigenvalue of K phi = omega^2 M phi with the pile
  // DOFs' masses (the shadows held), and not far above it.
  std::vector<double> extra(Elem::NDOF, 0.0);
  Eigen::VectorXd mass(nd);
  for (int i = 0; i < nd; ++i) extra[static_cast<std::size_t>(i)] = mass(i) = (i % 6 < 3 ? 0.11 : 0.004) * (1.0 + 0.1 * (i % 4));
  const Eigen::MatrixXd Ms = mass.cwiseSqrt().cwiseInverse().asDiagonal();
  const double exact = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(Ms * s.K * Ms).eigenvalues().maxCoeff();
  const double bound = Elem::max_omega_sq(s.p, xe, cv, extra.data());
  EXPECT_GE(bound, exact);
  EXPECT_LT(bound, 3.0 * exact);
  EXPECT_EQ(Elem::max_omega_sq(s.p, xe, cv, nullptr), 0.0);
  std::printf("[pile spring] the element's omega^2 bound %.4e against the exact %.4e (%.2f)\n", bound, exact, bound / exact);
}

}  // namespace
