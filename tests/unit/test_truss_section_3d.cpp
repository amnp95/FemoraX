// TrussSection3d (docs/design.md, "Truss"), first part: closed forms.
//   - an elastic bar in a skew direction: the force is E A (elongation along the bar) / L along
//     the bar, equal and opposite at the two nodes, and the tangent is its derivative;
//   - rigid translation and a displacement across the bar give no force;
//   - on 6-DOF nodes the rotations get no force, stiffness or mass;
//   - the lumped mass (rho L / 2 per node and translation), the consistent mass (the same total),
//     and the frequency sqrt(4 E A / (rho L^2)) of the free bar with its lumped mass;
//   - a Steel01 fiber section yields at fy A;
//   - against OpenSees' TrussSection in a Domain (tests/reference/drivers/truss_section.cpp): an
//     elastic section and a Steel01 fiber section, three geometries, 3 and 6 DOFs per node, three
//     committed states (elastic, beyond yield, unloading): the force, the tangent, the initial
//     stiffness, the lumped and the consistent mass, each Rayleigh damping force with
//     -doRayleigh 1, and no damping force without it.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <memory>
#include <vector>

#include "physics/elements/truss_section_3d.hpp"
#include "physics/sections/elastic_section_3d.hpp"
#include "physics/sections/fiber_section_3d.hpp"
#include "reference_data.hpp"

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
  const double w2 = 4.0 * E * A / (rho * L * L);
  EXPECT_NEAR(Bar::max_omega_sq(p, xe, cs), w2, 1e-12 * w2);
  // With end masses (the element's share of nodal masses): the exact eigenvalue of the 2-node bar,
  // checked against K phi = w^2 M phi for phi = M^-1 b.
  double extra[Bar::NDOF] = {};
  for (int i = 0; i < 3; ++i) extra[i] = 0.7 + 0.2 * i, extra[NDF + i] = 1.9 - 0.3 * i;
  const double w2e = Bar::max_omega_sq(p, xe, cs, extra);
  double phi[Bar::NDOF] = {}, Kphi[Bar::NDOF] = {};
  for (int i = 0; i < 3; ++i) {
    phi[i] = -c[i] / (0.5 * rho * L + extra[i]);
    phi[NDF + i] = c[i] / (0.5 * rho * L + extra[NDF + i]);
  }
  Bar::template compute<true>(p, xe, phi, cs, ts, f, K);
  for (int i = 0; i < Bar::NDOF; ++i)
    for (int j = 0; j < Bar::NDOF; ++j) Kphi[i] += K[i][j] * phi[j];
  for (int i = 0; i < 3; ++i)
    for (const int a : {i, NDF + i})
      EXPECT_NEAR(Kphi[a], w2e * (0.5 * rho * L + extra[a]) * phi[a], 1e-12 * std::fabs(Kphi[a]) + 1e-9);

  // Rayleigh damping: none without doRayleigh; with it, each factor's force is its matrix times v.
  double v[Bar::NDOF], fd[Bar::NDOF], f0[Bar::NDOF];
  for (int i = 0; i < Bar::NDOF; ++i) v[i] = 0.2 * std::cos(0.9 * i + 0.4);
  Rayleigh damp{};
  damp.alphaM = 0.3, damp.betaK = 2e-3, damp.betaKinit = 1e-3, damp.betaKcomm = 5e-4;
  Bar::template compute<false>(p, xe, u, cs, ts, f0, nullptr);
  Bar::template compute<false>(p, damp, xe, u, v, cs, ts, fd, nullptr);
  for (int i = 0; i < Bar::NDOF; ++i) EXPECT_EQ(fd[i], f0[i]);
  for (const int cm : {0, 1}) {
    p.doRayleigh = 1;
    p.cMass = cm;
    Bar::template compute<true>(p, damp, xe, u, v, cs, ts, fd, K);
    Bar::mass(p, xe, &M[0][0]);
    for (int i = 0; i < Bar::NDOF; ++i) {
      double want = f0[i];
      for (int j = 0; j < Bar::NDOF; ++j)
        want += (damp.alphaM * M[i][j] + (damp.betaK + damp.betaKinit + damp.betaKcomm) * K[i][j]) * v[j];
      EXPECT_NEAR(fd[i], want, 1e-12 * std::fabs(N) + 1e-9);
    }
    // The operator and its diagonal against the matrices; the stored form gives the same bits.
    OperatorCoefficients k{};
    k.stiffness = 1.0, k.damping = 3.0, k.mass = 400.0;
    for (const bool initial : {false, true}) {
      k.initial = initial;
      double y[Bar::NDOF], d[Bar::NDOF], ys[Bar::NDOF], T[3];
      Bar::operator_apply(p, damp, k, xe, u, v, cs, ts, false, y);
      Bar::operator_apply(p, damp, k, xe, u, v, cs, ts, true, d);
      Bar::store_tangent(p, damp, xe, u, cs, ts, Strided<double>{T, 1});
      Bar::operator_apply_stored(p, damp, k, xe, Strided<const double>{T, 1}, v, false, ys);
      for (int i = 0; i < Bar::NDOF; ++i) {
        double want = 0.0, diag = 0.0;
        for (int j = 0; j < Bar::NDOF; ++j) {
          const double a = (k.stiffness + k.damping * (damp.betaK + damp.betaKinit + damp.betaKcomm)) * K[i][j] +
                           (k.mass + k.damping * damp.alphaM) * M[i][j];
          want += a * v[j];
          if (i == j) diag = a;
        }
        EXPECT_NEAR(y[i], want, 1e-12 * E * A / L);
        EXPECT_NEAR(d[i], diag, 1e-12 * E * A / L);
        EXPECT_EQ(ys[i], y[i]);
      }
    }
  }
  // Without doRayleigh the operator has no damping term either.
  p.doRayleigh = 0;
  OperatorCoefficients kc{};
  kc.stiffness = 0.0, kc.damping = 1.0, kc.mass = 0.0;
  double y0[Bar::NDOF];
  Bar::operator_apply(p, damp, kc, xe, u, v, cs, ts, false, y0);
  for (int i = 0; i < Bar::NDOF; ++i) EXPECT_EQ(y0[i], 0.0);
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

// Against OpenSees.
struct Worst {
  double f = 0, K = 0, K0 = 0, M = 0, Mc = 0, d[4] = {0, 0, 0, 0}, off = 0;
  long values = 0, bitwise = 0;
};

template <class Sec, int NDF>
void compare_rows(const test::ReferenceFile& ref, const typename Sec::Params& sec, Worst& w) {
  using Bar = TrussSection3d<Sec, NDF>;
  auto p = std::make_unique<typename Bar::Params>();
  p->mat = sec;
  p->rho = 0.0314;
  std::vector<double> a(static_cast<std::size_t>(Bar::NSTATE) + 1, 0.0), b(a);
  double* committed = a.data();
  double* trial = b.data();
  auto col = [&](const std::string& name) { return ref.column(name); };
  const int c_x = col("xi0"), c_u = col("ug0"), c_f = col("f0"), c_K = col("K0"), c_K0 = col("K00"), c_M = col("M0"),
            c_Mc = col("Mc0"), c_v = col("vg0"), c_off = col("dOff0");
  const int c_d[4] = {col("dA0"), col("dK0"), col("dK00"), col("dKc0")};
  // The file's 6-DOF layout: DOF k of node n is entry 6 n + k.
  auto at = [](int n, int k) { return 6 * n + k; };
  for (const auto& row : ref.rows) {
    if (static_cast<int>(row[static_cast<std::size_t>(col("ndf"))]) != NDF) continue;
    if (row[static_cast<std::size_t>(col("state"))] == 0.0) {
      std::fill(a.begin(), a.end(), 0.0);
      std::fill(b.begin(), b.end(), 0.0);
    }
    double xr[2][3], u[Bar::NDOF], v[Bar::NDOF];
    for (int i = 0; i < 3; ++i) xr[0][i] = row[c_x + i], xr[1][i] = row[c_x + 3 + i];
    for (int n = 0; n < 2; ++n)
      for (int k = 0; k < NDF; ++k) u[n * NDF + k] = row[c_u + at(n, k)], v[n * NDF + k] = row[c_v + at(n, k)];
    const PointArray<const double> cs{committed, 1, Bar::NSTATE};
    const PointArray<double> ts{trial, 1, Bar::NSTATE};
    double f[Bar::NDOF], K[Bar::NDOF][Bar::NDOF];
    Bar::template compute<true>(*p, xr, u, cs, ts, f, K);
    double fs = 0.0, Ks = 0.0;
    for (int k = 0; k < 12; ++k) fs = std::max(fs, std::fabs(row[c_f + k]));
    for (int k = 0; k < 144; ++k) Ks = std::max(Ks, std::fabs(row[c_K0 + k]));
    auto diff = [&](double mine, double theirs, double scale, double& worst) {
      worst = std::max(worst, std::fabs(mine - theirs) / scale);
      w.bitwise += mine == theirs;
      ++w.values;
    };
    // The initial stiffness and the masses, column by column from the element's own functions.
    double K0m[Bar::NDOF][Bar::NDOF], Ml[Bar::NDOF * Bar::NDOF], Mc[Bar::NDOF * Bar::NDOF];
    OperatorCoefficients k0{};
    k0.initial = true;
    for (int cdof = 0; cdof < Bar::NDOF; ++cdof) {
      double e[Bar::NDOF] = {}, y[Bar::NDOF];
      e[cdof] = 1.0;
      Bar::operator_apply(*p, Rayleigh{}, k0, xr, u, e, cs, ts, false, y);
      for (int r = 0; r < Bar::NDOF; ++r) K0m[r][cdof] = y[r];
    }
    p->cMass = 0;
    Bar::mass(*p, xr, Ml);
    p->cMass = 1;
    Bar::mass(*p, xr, Mc);
    p->cMass = 0;
    double Ms = 0.0;
    for (int k = 0; k < 144; ++k) Ms = std::max(Ms, std::fabs(row[c_M + k]));
    for (int n = 0; n < 2; ++n)
      for (int k = 0; k < NDF; ++k) {
        const int i = n * NDF + k;
        diff(f[i], row[c_f + at(n, k)], fs, w.f);
        for (int m = 0; m < 2; ++m)
          for (int l = 0; l < NDF; ++l) {
            const int j = m * NDF + l, o = 12 * at(n, k) + at(m, l);
            diff(K[i][j], row[c_K + o], Ks, w.K);
            diff(K0m[i][j], row[c_K0 + o], Ks, w.K0);
            diff(Ml[i * Bar::NDOF + j], row[c_M + o], Ms, w.M);
            diff(Mc[i * Bar::NDOF + j], row[c_Mc + o], Ms, w.Mc);
          }
      }
    // Each Rayleigh factor alone with doRayleigh (the driver's values), and none without.
    double ds = 0.0;
    for (int q = 0; q < 4; ++q)
      for (int k = 0; k < 12; ++k) ds = std::max(ds, std::fabs(row[c_d[q] + k]));
    for (int q = 0; q < 4; ++q) {
      Rayleigh damp{};
      (q == 0 ? damp.alphaM : q == 1 ? damp.betaK : q == 2 ? damp.betaKinit : damp.betaKcomm) = q == 0 ? 0.7 : 1.3e-3;
      double fd[Bar::NDOF];
      p->doRayleigh = 1;
      Bar::template compute<false>(*p, damp, xr, u, v, cs, ts, fd, nullptr);
      for (int n = 0; n < 2; ++n)
        for (int k = 0; k < NDF; ++k) diff(fd[n * NDF + k] - f[n * NDF + k], row[c_d[q] + at(n, k)], ds, w.d[q]);
    }
    p->doRayleigh = 0;
    Rayleigh all{};
    all.alphaM = 0.7, all.betaK = 1.3e-3, all.betaKinit = 1.1e-3, all.betaKcomm = 0.9e-3;
    double fo[Bar::NDOF];
    Bar::template compute<false>(*p, all, xr, u, v, cs, ts, fo, nullptr);
    for (int n = 0; n < 2; ++n)
      for (int k = 0; k < NDF; ++k) {
        EXPECT_EQ(row[c_off + at(n, k)], 0.0);  // OpenSees: no Rayleigh force without -doRayleigh
        w.off = std::max(w.off, std::fabs(fo[n * NDF + k] - f[n * NDF + k]));
      }
    std::swap(committed, trial);  // commit
  }
}

TEST(TrussSection3d, MatchesOpenSees) {
  for (const std::string kind : {"elastic", "fiber"}) {
    const auto ref = test::read_reference(test::reference_data_dir() / "element" / ("TrussSection3d_" + kind + ".txt"));
    ASSERT_EQ(ref.header.at("opensees_commit"), test::opensees_pinned_commit);
    ASSERT_EQ(ref.rows.size(), 18u);
    Worst w;
    if (kind == "elastic") {
      const ElasticSection3d::Params sec = {2.0e8, 4.0e-3, 1.0e-5, 2.0e-5, 7.7e7, 3.0e-5};
      compare_rows<ElasticSection3d, 3>(ref, sec, w);
      compare_rows<ElasticSection3d, 6>(ref, sec, w);
    } else {
      using Sec = FiberSection3d<32>;
      auto sec = std::make_unique<Sec::Params>();
      sec->numFibers = 4;
      sec->GJ = 7.7e7 * 3.0e-5;
      sec->materials[0].type = static_cast<int>(UniaxialType::Steel01);
      const double v[7] = {3.45e5, 2.0e8, 0.02, 0.0, 55.0, 0.0, 55.0};
      for (int k = 0; k < 7; ++k) sec->materials[0].v[k] = v[k];
      int i = 0;
      for (const double y : {-0.05, 0.05})
        for (const double z : {-0.03, 0.03}) {
          sec->matData[3 * i] = y, sec->matData[3 * i + 1] = z, sec->matData[3 * i + 2] = 4.0e-3 / 4;
          sec->material[i++] = 0;
        }
      Sec::compute_centroid(*sec);
      compare_rows<Sec, 3>(ref, *sec, w);
      compare_rows<Sec, 6>(ref, *sec, w);
    }
    std::printf("[ TrussSection (%s section) against OpenSees: f %.2e, K %.2e, K0 %.2e, M %.2e, Mc %.2e; damping "
                "alphaM %.2e, betaK %.2e, betaK0 %.2e, betaKc %.2e; %ld of %ld values bit-identical ]\n",
                kind.c_str(), w.f, w.K, w.K0, w.M, w.Mc, w.d[0], w.d[1], w.d[2], w.d[3], w.bitwise, w.values);
    EXPECT_LE(w.f, 1e-14);
    EXPECT_LE(w.K, 1e-14);
    EXPECT_LE(w.K0, 1e-14);
    EXPECT_LE(w.M, 1e-14);
    EXPECT_LE(w.Mc, 1e-14);
    for (int q = 0; q < 4; ++q) EXPECT_LE(w.d[q], 1e-13) << q;
    EXPECT_EQ(w.off, 0.0);
  }
}

}  // namespace
