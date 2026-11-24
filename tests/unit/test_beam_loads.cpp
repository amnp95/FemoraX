// Element loads on beams (docs/design.md, "Element loads on beams", step 1): the physics.
// A member along x with its local axes on the global ones, the load factor in the step context.
//   - A uniform load on a cantilever (one element, node i fixed): the tip deflection
//     w L^4 / (8 E I) and rotation w L^3 / (6 E I) in both planes, and w L^2 / (2 E A) axially,
//     for the displacement beam (nodal values exact with the fixed-end forces) and the force
//     beam (exact: the load's section forces enter the element's equilibrium);
//   - the two beams' fixed-end forces at zero displacement are the same, in equilibrium with
//     the load, and scale with the load factor; no factor, no load (the same bits as before);
//   - a point load at a L on the displacement beam's cantilever: P a^2 (3 L - a) / (6 E I) and
//     P a^2 / (2 E I); on both beams its fixed-end forces are in equilibrium with it;
//   - the recorded local forces carry the load's reactions (the shears sum to the load).
// The comparison with OpenSees' classes (an element driver with eleLoad) is the next step.

#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "physics/elements/disp_beam_3d.hpp"
#include "physics/elements/force_beam_3d.hpp"
#include "physics/sections/elastic_section_3d.hpp"

namespace {

using femorax::ElasticSection3d;
using femorax::PointArray;
constexpr double E = 2.0e8, A = 0.02, Iz = 5.0e-4, Iy = 3.0e-4, G = 7.7e7, J = 6.0e-4, L = 3.5;

template <class Beam>
struct Member {
  std::unique_ptr<typename Beam::Params> p = std::make_unique<typename Beam::Params>();
  double xe[2][3] = {{1.0, 2.0, 3.0}, {1.0 + L, 2.0, 3.0}};
  std::vector<double> sc, st;
  femorax::Rayleigh damp;
  Member() : sc(Beam::NSTATE + 1, 0.0), st(Beam::NSTATE + 1, 0.0) {
    p->mat = {E, A, Iz, Iy, G, J};
    p->transf.vecxz[2] = 1.0;
    p->load.slot = 0;
    damp.step.load[0] = 1.0;
  }
  void eval(const double* u, double* f, double (*K)[12]) {
    const double ve[12] = {};
    const int ps = femorax::point_state_size<Beam>();
    Beam::template compute<true>(*p, damp, xe, u, ve, PointArray<const double>{sc.data(), 1, ps},
                                 PointArray<double>{st.data(), 1, ps}, f, K);
  }
  // The tip displacements of the cantilever (node i fixed) under the element load.
  void tip(double ut[6]) {
    double u[12] = {}, f[12], K[12][12], Kt[6][6], Ft[6][6];
    eval(u, f, K);
    for (int a = 0; a < 6; ++a)
      for (int b = 0; b < 6; ++b) Kt[a][b] = K[6 + a][6 + b];
    femorax::force_beam_detail::invert<6>(Kt, Ft);
    for (int a = 0; a < 6; ++a) {
      ut[a] = 0.0;
      for (int b = 0; b < 6; ++b) ut[a] -= Ft[a][b] * f[6 + b];
    }
    for (int a = 0; a < 6; ++a) u[6 + a] = ut[a];
    eval(u, f, K);
    double scale = 0.0;
    for (int a = 0; a < 6; ++a) scale = std::max(scale, std::fabs(f[a]));
    for (int a = 0; a < 6; ++a) EXPECT_NEAR(f[6 + a], 0.0, 1e-10 * scale) << "tip equilibrium, " << a;
  }
};

template <class Beam>
void uniform_cantilever(const char* name) {
  const double w = 12.0;
  double worst = 0.0;
  auto check = [&](double got, double want) {
    worst = std::max(worst, std::fabs(got - want) / std::fabs(want));
    EXPECT_NEAR(got, want, 1e-11 * std::fabs(want));
  };
  {
    Member<Beam> m;
    m.p->load.w[0] = w;  // local y
    double ut[6];
    m.tip(ut);
    check(ut[1], w * L * L * L * L / (8.0 * E * Iz));
    check(ut[5], w * L * L * L / (6.0 * E * Iz));
  }
  {
    Member<Beam> m;
    m.p->load.w[1] = w;  // local z
    double ut[6];
    m.tip(ut);
    check(ut[2], w * L * L * L * L / (8.0 * E * Iy));
    check(ut[4], -w * L * L * L / (6.0 * E * Iy));
  }
  {
    Member<Beam> m;
    m.p->load.w[2] = w;  // along the member
    double ut[6];
    m.tip(ut);
    check(ut[0], w * L * L / (2.0 * E * A));
  }
  std::printf("[ %s: a cantilever under uniform loads against w L^4 / (8 E I), w L^3 / (6 E I), w L^2 / (2 E A): "
              "%.2e ]\n",
              name, worst);
}

TEST(BeamLoads, UniformLoadOnACantilever) {
  uniform_cantilever<femorax::DispBeam3d<ElasticSection3d, 3>>("displacement beam");
  uniform_cantilever<femorax::ForceBeam3d<ElasticSection3d, 5>>("force beam");
}

TEST(BeamLoads, FixedEndForcesOfTheTwoBeamsAgreeAndBalanceTheLoad) {
  using D = femorax::DispBeam3d<ElasticSection3d, 3>;
  using F = femorax::ForceBeam3d<ElasticSection3d, 5>;
  Member<D> d;
  Member<F> f;
  const double w[3] = {12.0, -7.0, 5.0};
  for (int k = 0; k < 3; ++k) d.p->load.w[k] = f.p->load.w[k] = w[k];
  const double u[12] = {};
  double fd[12], ff[12], K[12][12];
  d.eval(u, fd, K);
  f.eval(u, ff, K);
  double peak = 0.0;
  for (int k = 0; k < 12; ++k) peak = std::max(peak, std::fabs(fd[k]));
  ASSERT_GT(peak, 0.0);
  for (int k = 0; k < 12; ++k) EXPECT_NEAR(fd[k], ff[k], 1e-12 * peak) << k;
  // The resisting force at zero displacement is minus the load's resultant: w L in y and z, and
  // along x; the end moments are -+ w L^2 / 12.
  EXPECT_NEAR(fd[1] + fd[7], -w[0] * L, 1e-12 * peak);
  EXPECT_NEAR(fd[2] + fd[8], -w[1] * L, 1e-12 * peak);
  EXPECT_NEAR(fd[0] + fd[6], -w[2] * L, 1e-12 * peak);
  EXPECT_NEAR(fd[5], -w[0] * L * L / 12.0, 1e-12 * peak);
  EXPECT_NEAR(fd[11], w[0] * L * L / 12.0, 1e-12 * peak);
  EXPECT_NEAR(fd[4], w[1] * L * L / 12.0, 1e-12 * peak);
  EXPECT_NEAR(fd[10], -w[1] * L * L / 12.0, 1e-12 * peak);
  // Half the factor, half the forces; no factor, none.
  d.damp.step.load[0] = 0.5;
  double half[12], none[12];
  d.eval(u, half, K);
  for (int k = 0; k < 12; ++k) EXPECT_NEAR(half[k], 0.5 * fd[k], 1e-12 * peak);
  d.damp.step.load[0] = 0.0;
  f.damp.step.load[0] = 0.0;
  d.eval(u, none, K);
  for (int k = 0; k < 12; ++k) EXPECT_EQ(none[k], 0.0);
  f.eval(u, none, K);
  for (int k = 0; k < 12; ++k) EXPECT_EQ(none[k], 0.0);
  // The recorded local forces carry the reactions: the end shears sum to the load.
  for (auto* which : {&d.damp, &f.damp}) which->step.load[0] = 1.0;
  double loc[12];
  d.eval(u, fd, K);
  D::recorded_local_force(*d.p, d.xe, u, PointArray<const double>{d.st.data(), 1, femorax::point_state_size<D>()}, loc,
                          d.damp.step);
  EXPECT_NEAR(loc[1] + loc[7], -w[0] * L, 1e-12 * peak);
  EXPECT_NEAR(loc[2] + loc[8], -w[1] * L, 1e-12 * peak);
  for (int k = 0; k < 12; ++k) EXPECT_NEAR(loc[k], fd[k], 1e-12 * peak) << "local = global here, " << k;
  f.eval(u, ff, K);
  F::recorded_local_force(*f.p, f.xe, u, PointArray<const double>{f.st.data(), 1, femorax::point_state_size<F>()}, loc,
                          f.damp.step);
  for (int k = 0; k < 12; ++k) EXPECT_NEAR(loc[k], ff[k], 1e-12 * peak) << "force beam, local = global, " << k;
}

TEST(BeamLoads, PointLoad) {
  using D = femorax::DispBeam3d<ElasticSection3d, 3>;
  using F = femorax::ForceBeam3d<ElasticSection3d, 5>;
  const double P = 40.0, aL = 0.3, a = aL * L;
  {
    Member<D> m;
    m.p->load.point[0] = P;
    m.p->load.aOverL = aL;
    double ut[6];
    m.tip(ut);
    EXPECT_NEAR(ut[1], P * a * a * (3.0 * L - a) / (6.0 * E * Iz), 1e-11 * std::fabs(ut[1]));
    EXPECT_NEAR(ut[5], P * a * a / (2.0 * E * Iz), 1e-11 * std::fabs(ut[5]));
  }
  // Both beams: the fixed-end forces balance the load (forces, and moments about node i).
  auto balance = [&]<class Beam>(Beam*) {
    Member<Beam> m;
    m.p->load.point[0] = P;
    m.p->load.point[1] = -0.5 * P;
    m.p->load.point[2] = 0.25 * P;
    m.p->load.aOverL = aL;
    const double u[12] = {};
    double f[12], K[12][12];
    m.eval(u, f, K);
    EXPECT_NEAR(f[1] + f[7], -P, 1e-12 * P);
    EXPECT_NEAR(f[2] + f[8], 0.5 * P, 1e-12 * P);
    EXPECT_NEAR(f[0] + f[6], -0.25 * P, 1e-12 * P);
    EXPECT_NEAR(f[5] + f[11] + f[7] * L, -P * a, 1e-11 * P * L);         // about z at node i
    EXPECT_NEAR(f[4] + f[10] - f[8] * L, -0.5 * P * a, 1e-11 * P * L);   // about y at node i
  };
  balance(static_cast<D*>(nullptr));
  balance(static_cast<F*>(nullptr));
}

}  // namespace
