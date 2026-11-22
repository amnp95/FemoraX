// TrussSection3d (docs/design.md, "Truss"), first part: closed forms.
//   - an elastic bar in a skew direction: the force is E A (elongation along the bar) / L along
//     the bar, equal and opposite at the two nodes, and the tangent is its derivative;
//   - rigid translation and a displacement across the bar give no force;
//   - on 6-DOF nodes the rotations get no force, stiffness or mass;
//   - the lumped mass (rho L / 2 per node and translation), the consistent mass (the same total),
//     and the frequency sqrt(4 E A / (rho L^2)) of the free bar with its lumped mass;
//   - a Steel01 fiber section yields at fy A.

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

#include "physics/elements/truss_section_3d.hpp"
#include "physics/sections/elastic_section_3d.hpp"
#include "physics/sections/fiber_section_3d.hpp"

namespace {

using namespace femorax;
constexpr double E = 2.0e8, A = 4.0e-3, rho = 0.0314;
const double xe[2][3] = {{1.0, 2.0, 0.5}, {4.0, 6.0, 12.5}};  // L = 13, cosines 3/13, 4/13, 12/13

template <int NDF>
void elastic_bar() {
  using Bar = TrussSection3d<ElasticSection3d, NDF>;
  typename Bar::Params p{};
  p.mat = {E, A, 1e-5, 1e-5, 7.7e7, 1e-5};
  p.rho = rho;
  const double L = 13.0, c[3] = {3.0 / 13.0, 4.0 / 13.0, 12.0 / 13.0};
  std::vector<double> sc(Bar::NSTATE + 1, 0.0), st(sc);
  const PointArray<const double> cs{sc.data(), 1, Bar::NSTATE};
  const PointArray<double> ts{st.data(), 1, Bar::NSTATE};
  double u[Bar::NDOF], f[Bar::NDOF], K[Bar::NDOF][Bar::NDOF];
  for (int i = 0; i < Bar::NDOF; ++i) u[i] = 1e-3 * std::sin(1.7 * i + 0.3);
  Bar::template compute<true>(p, xe, u, cs, ts, f, K);
  double dl = 0.0;
  for (int i = 0; i < 3; ++i) dl += (u[NDF + i] - u[i]) * c[i];
  const double N = E * A * dl / L;
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(f[i], -N * c[i], 1e-12 * std::fabs(N));
    EXPECT_NEAR(f[NDF + i], N * c[i], 1e-12 * std::fabs(N));
  }
  for (int i = 3; i < NDF; ++i) {  // rotations
    EXPECT_EQ(f[i], 0.0);
    EXPECT_EQ(f[NDF + i], 0.0);
  }
  // f = K u for the elastic bar; K symmetric, nothing on the rotations.
  for (int i = 0; i < Bar::NDOF; ++i) {
    double Ku = 0.0;
    for (int j = 0; j < Bar::NDOF; ++j) {
      Ku += K[i][j] * u[j];
      EXPECT_EQ(K[i][j], K[j][i]);
      if (i % NDF >= 3 || j % NDF >= 3) {
        EXPECT_EQ(K[i][j], 0.0);
      }
    }
    EXPECT_NEAR(Ku, f[i], 1e-12 * std::fabs(N));
  }
  // Rigid translation, and a relative displacement across the bar: no force.
  double ur[Bar::NDOF] = {}, ux[Bar::NDOF] = {};
  for (int i = 0; i < 3; ++i) ur[i] = ur[NDF + i] = 0.01 * (i + 1);
  ux[NDF + 0] = 4.0e-3, ux[NDF + 1] = -3.0e-3;  // (4, -3, 0) . (3, 4, 12) = 0
  for (const double* v : {ur, ux}) {
    Bar::template compute<false>(p, xe, v, cs, ts, f, nullptr);
    for (int i = 0; i < Bar::NDOF; ++i) EXPECT_NEAR(f[i], 0.0, 1e-12 * E * A * 1e-3);
  }
  // Mass.
  double m[Bar::NDOF], M[Bar::NDOF][Bar::NDOF];
  Bar::lumped_mass_dof(p, xe, m);
  Bar::consistent_mass(p, xe, M);
  for (int i = 0; i < Bar::NDOF; ++i) {
    EXPECT_DOUBLE_EQ(m[i], i % NDF < 3 ? 0.5 * rho * L : 0.0);
    double row = 0.0;
    for (int j = 0; j < Bar::NDOF; ++j) row += M[i][j];
    EXPECT_NEAR(row, m[i], 1e-15);  // the consistent mass has the lumped mass's row sums
  }
  const double none[2] = {0.0, 0.0};
  EXPECT_NEAR(Bar::max_omega_sq(p, xe, E * A, none), 4.0 * E * A / (rho * L * L), 1e-12 * 4.0 * E * A / (rho * L * L));
}

TEST(TrussSection3d, ElasticBarClosedForms) {
  elastic_bar<3>();
  elastic_bar<6>();
}

TEST(TrussSection3d, ASteel01FiberSectionYieldsAtFyA) {
  using Sec = FiberSection3d<32>;
  using Bar = TrussSection3d<Sec, 6>;
  auto p = std::make_unique<Bar::Params>();
  const double fy = 3.45e5, b = 0.01;
  p->mat.numFibers = 4;
  p->mat.GJ = 1.0;
  p->mat.materials[0].type = static_cast<int>(UniaxialType::Steel01);
  const double v[7] = {fy, E, b, 0.0, 55.0, 0.0, 55.0};
  for (int k = 0; k < 7; ++k) p->mat.materials[0].v[k] = v[k];
  for (int i = 0; i < 4; ++i) {
    p->mat.matData[3 * i] = (i < 2 ? -0.05 : 0.05);
    p->mat.matData[3 * i + 1] = (i % 2 ? -0.03 : 0.03);
    p->mat.matData[3 * i + 2] = A / 4;
    p->mat.material[i] = 0;
  }
  Sec::compute_centroid(p->mat);
  const double L = 13.0, c[3] = {3.0 / 13.0, 4.0 / 13.0, 12.0 / 13.0};
  std::vector<double> sc(Bar::NSTATE, 0.0), st(sc);
  double u[12] = {}, f[12], K[12][12];
  const double eps = 3.0 * fy / E;  // three times the yield strain
  for (int i = 0; i < 3; ++i) u[6 + i] = eps * L * c[i];
  Bar::compute<true>(*p, xe, u, PointArray<const double>{sc.data(), 1, Bar::NSTATE},
                     PointArray<double>{st.data(), 1, Bar::NSTATE}, f, K);
  const double N = A * (fy + b * E * (eps - fy / E));
  for (int i = 0; i < 3; ++i) EXPECT_NEAR(f[6 + i], N * c[i], 1e-12 * N);
  EXPECT_NEAR(K[6][6], b * E * A / L * c[0] * c[0], 1e-12 * E * A / L);
}

}  // namespace
