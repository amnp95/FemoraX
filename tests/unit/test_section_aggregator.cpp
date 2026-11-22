// SectionAggregator (docs/design.md, "Aggregator and Parallel sections"): the base section's block
// with the added uniaxial responses on the diagonal, and, in a force-based beam, a Timoshenko
// member: one element of a cantilever with elastic shear springs Vy and Vz has the tip
// flexibility L^3 / (3 E I) + L / (G As) exactly.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "physics/elements/force_beam_3d.hpp"
#include "physics/sections/elastic_section_3d.hpp"
#include "physics/sections/fiber_section_3d.hpp"
#include "physics/sections/section_aggregator.hpp"
#include "reference_data.hpp"

namespace {

using namespace femorax;
constexpr double E = 2.5e7, A = 0.5, Iz = 0.02, Iy = 0.015, G = 1.0e7, J = 0.03, L = 3.0;
constexpr double GAy = 0.8e6, GAz = 1.3e6;

using Shear = SectionAggregator<ElasticSection3d, SectionResponse::VY, SectionResponse::VZ>;
static_assert(Section<Shear>);
static_assert(Shear::NSTRAIN == 6);
static_assert(Shear::code(4) == SectionResponse::VY && Shear::code(5) == SectionResponse::VZ);
static_assert(Section<SectionAggregator<FiberSection3d<32>, SectionResponse::VY>>);

Shear::Params shear_params() {
  Shear::Params p{};
  p.base = {E, A, Iz, Iy, G, J};
  p.add[0] = uniaxial_params<ElasticUniaxial>(UniaxialType::Elastic, {GAy, GAy});
  p.add[1] = uniaxial_params<ElasticUniaxial>(UniaxialType::Elastic, {GAz, GAz});
  return p;
}

TEST(SectionAggregator, TheBaseBlockAndTheAdditionsOnTheDiagonal) {
  const Shear::Params p = shear_params();
  std::vector<double> c(Shear::NSTATE, 0.0), t(Shear::NSTATE, 0.0);
  const double e[6] = {1e-4, 2e-3, -3e-3, 5e-3, 7e-4, -9e-4};
  double s[6], ks[6][6], k0[6][6], kc[6][6];
  Shear::update(p, {c.data(), 1}, {t.data(), 1}, e, s, ks);
  EXPECT_DOUBLE_EQ(s[0], E * A * e[0]);
  EXPECT_DOUBLE_EQ(s[1], E * Iz * e[1]);
  EXPECT_DOUBLE_EQ(s[2], E * Iy * e[2]);
  EXPECT_DOUBLE_EQ(s[3], G * J * e[3]);
  EXPECT_DOUBLE_EQ(s[4], GAy * e[4]);
  EXPECT_DOUBLE_EQ(s[5], GAz * e[5]);
  Shear::initial_tangent(p, k0);
  Shear::committed_tangent(p, {t.data(), 1}, kc);
  const double diag[6] = {E * A, E * Iz, E * Iy, G * J, GAy, GAz};
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) {
      EXPECT_DOUBLE_EQ(ks[i][j], i == j ? diag[i] : 0.0);
      EXPECT_DOUBLE_EQ(k0[i][j], ks[i][j]);
      EXPECT_DOUBLE_EQ(kc[i][j], ks[i][j]);
    }
  // The additions' state sits after the base's (the elastic material keeps its strain).
  EXPECT_EQ(t[ElasticSection3d::NSTATE], e[4]);
  EXPECT_EQ(t[ElasticSection3d::NSTATE + kUniaxialState], e[5]);
}

// One force-based element of a cantilever along z (vecxz = x: the local y axis is global -y or
// y, the local z axis global x): the tip flexibilities with shear.
template <int NIP>
void timoshenko() {
  using Beam = ForceBeam3d<Shear, NIP>;
  typename Beam::Params p{};
  p.mat = shear_params();
  p.transf.vecxz[0] = 1.0;
  const double xe[2][3] = {{0.0, 0.0, 0.0}, {0.0, 0.0, L}};
  std::vector<double> sc(Beam::NSTATE, 0.0), st(Beam::NSTATE, 0.0);
  double u0[12] = {}, f[12], K[12][12];
  Beam::template compute<true>(p, xe, u0, PointArray<const double>{sc.data(), 1, Beam::POINT_STATE},
                               PointArray<double>{st.data(), 1, Beam::POINT_STATE}, f, K);
  ASSERT_TRUE(Beam::converged(PointArray<const double>{st.data(), 1, Beam::POINT_STATE}));
  double Kt[6][6], Ft[6][6];
  for (int a = 0; a < 6; ++a)
    for (int b = 0; b < 6; ++b) Kt[a][b] = K[6 + a][6 + b];
  force_beam_detail::invert<6>(Kt, Ft);
  // A force along global x is a local z force: bending about local y (Iy), shear Vz.
  const double fx = L * L * L / (3.0 * E * Iy) + L / GAz, fy = L * L * L / (3.0 * E * Iz) + L / GAy;
  EXPECT_NEAR(Ft[0][0], fx, 1e-12 * fx) << NIP;
  EXPECT_NEAR(Ft[1][1], fy, 1e-12 * fy) << NIP;
  EXPECT_NEAR(Ft[2][2], L / (E * A), 1e-12 * L / (E * A)) << NIP;
  EXPECT_NEAR(Ft[5][5], L / (G * J), 1e-12 * L / (G * J)) << NIP;
  // Shear does not change the end rotations under end moments.
  EXPECT_NEAR(std::fabs(Ft[3][3]), L / (E * Iz), 1e-12 * L / (E * Iz)) << NIP;
  EXPECT_NEAR(std::fabs(Ft[4][4]), L / (E * Iy), 1e-12 * L / (E * Iy)) << NIP;
}

TEST(SectionAggregator, AForceBeamWithShearSpringsIsATimoshenkoCantilever) {
  timoshenko<3>();
  timoshenko<5>();
  timoshenko<7>();
}

// Against OpenSees' ForceBeamColumn3d with a SectionAggregator (ElasticSection3d, Vy, Vz) in a
// Domain (tests/reference/drivers/aggregator_beam_column.cpp): the force, the tangent and the
// initial stiffness for four geometries (joint offsets included), 3, 5, 7 points and two
// displacement fields, Linear and PDelta.
double rel_diff(const double* a, const double* b, int n) {
  double d = 0.0, m = 0.0;
  for (int k = 0; k < n; ++k) {
    d = std::max(d, std::fabs(a[k] - b[k]));
    m = std::max(m, std::fabs(b[k]));
  }
  return m > 0.0 ? d / m : d;
}

template <int NIP>
void compare_row(const test::ReferenceFile& ref, const std::vector<double>& r, CrdTransfType type, double worst[3]) {
  using Beam = ForceBeam3d<Shear, NIP>;
  auto at = [&](const std::string& col) { return r[static_cast<std::size_t>(ref.column(col))]; };
  auto atk = [&](const std::string& col, int k) { return at(col + std::to_string(k)); };
  typename Beam::Params p{};
  p.mat.base = {at("E"), at("A"), at("Iz"), at("Iy"), at("G"), at("J")};
  p.mat.add[0] = uniaxial_params<ElasticUniaxial>(UniaxialType::Elastic, {at("GAy"), at("GAy")});
  p.mat.add[1] = uniaxial_params<ElasticUniaxial>(UniaxialType::Elastic, {at("GAz"), at("GAz")});
  p.transf.type = type;
  double xe[2][3];
  for (int i = 0; i < 3; ++i) {
    xe[0][i] = atk("xi", i);
    xe[1][i] = atk("xj", i);
    p.transf.vecxz[i] = atk("vecxz", i);
    p.transf.nodeIOffset[i] = atk("offi", i);
    p.transf.nodeJOffset[i] = atk("offj", i);
  }
  double ug[12], os_f[12], os_K[144], os_K0[144];
  for (int k = 0; k < 12; ++k) ug[k] = atk("ug", k), os_f[k] = atk("f", k);
  for (int k = 0; k < 144; ++k) os_K[k] = atk("K", k), os_K0[k] = atk("K0", k);
  std::vector<double> sc(Beam::NSTATE, 0.0), st(Beam::NSTATE, 0.0), st0(Beam::NSTATE, 0.0);
  const PointArray<const double> c{sc.data(), 1, Beam::POINT_STATE};
  double f[12], K[12][12], f0[12], K0[12][12];
  Beam::template compute<true>(p, xe, ug, c, {st.data(), 1, Beam::POINT_STATE}, f, K);
  const double zero[12] = {};
  Beam::template compute<true>(p, xe, zero, c, {st0.data(), 1, Beam::POINT_STATE}, f0, K0);
  worst[0] = std::max(worst[0], rel_diff(f, os_f, 12));
  worst[1] = std::max(worst[1], rel_diff(&K[0][0], os_K, 144));
  worst[2] = std::max(worst[2], rel_diff(&K0[0][0], os_K0, 144));
}

TEST(SectionAggregator, AForceBeamWithShearSpringsMatchesOpenSees) {
  for (const CrdTransfType type : {CrdTransfType::Linear, CrdTransfType::PDelta}) {
    const std::string name = type == CrdTransfType::Linear ? "Linear" : "PDelta";
    const auto ref =
        test::read_reference(std::string(FEMORAX_REFERENCE_DATA) + "/element/AggregatorBeam3d_" + name + ".txt");
    ASSERT_EQ(ref.header.at("opensees_commit"), test::opensees_pinned_commit);
    ASSERT_EQ(ref.rows.size(), 24u);
    double worst[3] = {0, 0, 0};
    for (const auto& r : ref.rows) {
      const int nip = static_cast<int>(r[static_cast<std::size_t>(ref.column("nip"))]);
      if (nip == 3) compare_row<3>(ref, r, type, worst);
      else if (nip == 5) compare_row<5>(ref, r, type, worst);
      else compare_row<7>(ref, r, type, worst);
    }
    std::printf("[ ForceBeamColumn3d with SectionAggregator (Vy, Vz), %s, against OpenSees: f %.2e, K %.2e, K0 %.2e ]\n",
                name.c_str(), worst[0], worst[1], worst[2]);
    for (int k = 0; k < 3; ++k) EXPECT_LE(worst[k], 1e-13) << k;
  }
}

}  // namespace
