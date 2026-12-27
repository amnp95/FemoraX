// Cable3d (docs/design.md, "Cables, links and yielding steel"):
//   - against OpenSees' CorotTruss with an initial stress (tests/reference/drivers/corot_truss.cpp), whose modulus is that of the
//     stressed length: force and tangent through small motions, large turns and stretches, and slack states;
//   - the tension of a stretched and turned cable from its unstressed length; rigid motion keeps the tension;
//   - the tangent is the force's derivative; the operator and its diagonal are the tangent, damping and mass matrices;
//   - the bound of the stable step is above the exact largest eigenvalue at every displacement, and equal to it when the masses
//     are;
//   - a weight on a cable that goes slack and tight again keeps its energy in explicit steps well below the cable's own limit.

#include "physics/elements/cable_3d.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "physics/common/sym_eigen.hpp"
#include "reference_data.hpp"

namespace {

using namespace femorax;
using namespace femorax::test;

const PointArray<const double> kNone{nullptr, 1, 1};
const PointArray<double> kNoneW{nullptr, 1, 1};

template <int NDF>
void follow_opensees(const ReferenceFile& ref, bool bar, double& worst_f, double& worst_K, int& slack) {
  using C = Cable3d<NDF>;
  const auto b = ref.values("bar");  // E, A, sigInit, rho
  typename C::Params p;
  p.EA = b[0] * b[1], p.T0 = b[2] * b[1], p.rho = b[3], p.compression = bar ? 1 : 0;
  const auto at = [&](const char* c) { return static_cast<std::size_t>(ref.column(c)); };
  for (const auto& row : ref.rows) {
    if (static_cast<int>(row[0]) != NDF) continue;
    double xe[2][3], u[C::NDOF], v[C::NDOF] = {}, f[C::NDOF], K[C::NDOF][C::NDOF];
    for (int i = 0; i < 3; ++i) xe[0][i] = row[at("xi0") + static_cast<std::size_t>(i)], xe[1][i] = row[at("xj0") + static_cast<std::size_t>(i)];
    const auto full = [](int k) { return static_cast<std::size_t>(k / NDF * 6 + k % NDF); };
    for (int k = 0; k < C::NDOF; ++k) u[k] = row[at("u0") + full(k)];
    C::template compute<true>(p, Rayleigh{}, xe, u, v, kNone, kNoneW, f, K);
    typename C::State s;
    C::state(p, xe, u, s);
    slack += s.slack ? 1 : 0;
    const double size = std::fabs(s.N) + p.T0, k_size = C::stiffness(p, s.Lo);
    for (int k = 0; k < C::NDOF; ++k) {
      worst_f = std::max(worst_f, std::fabs(f[k] - row[at("f0") + full(k)]) / size);
      for (int j = 0; j < C::NDOF; ++j)
        worst_K = std::max(worst_K, std::fabs(K[k][j] - row[at("K0") + full(k) * 12 + full(j)]) / k_size);
    }
  }
}

TEST(Cable3d, MatchesOpenSeesCorotTruss) {
  const auto files = reference_files("element", "CorotTruss_");
  ASSERT_EQ(files.size(), 2u);
  int slack = 0;
  for (const auto& path : files) {
    const ReferenceFile ref = read_reference(path);
    ASSERT_EQ(ref.header.at("opensees_commit"), opensees_tetrahedra_commit);
    ASSERT_EQ(ref.rows.size(), 240u);
    double f = 0.0, K = 0.0;
    const bool bar = path.filename().string().find("_bar") != std::string::npos;
    follow_opensees<3>(ref, bar, f, K, slack);
    follow_opensees<6>(ref, bar, f, K, slack);
    std::printf("  %-22s force within %.1e, tangent within %.1e of OpenSees'\n", path.filename().c_str(), f, K);
    // OpenSees subtracts two lengths of up to 65 m to get elongations of micrometres: E A / L times their rounding.
    EXPECT_LE(f, 2e-12);
    EXPECT_LE(K, 2e-12);
  }
  EXPECT_GT(slack, 10) << "the paths should slacken the cable";
}

using C3 = Cable3d<3>;
const double kXe[2][3] = {{1.0, -2.0, 0.5}, {9.0, 4.0, -3.0}};

C3::Params cable(bool compression = false) {
  C3::Params p;
  p.EA = 3.0e6, p.T0 = 4.0e3, p.rho = 0.21, p.compression = compression ? 1 : 0;
  return p;
}

// Turned by any rotation and stretched to length Ln, the tension is EA (Ln - Lu) / Lu with Lu the unstressed length.
TEST(Cable3d, TheTensionIsThatOfTheUnstressedLength) {
  const auto p = cable();
  const double L0 = C3::length(kXe), Lu = L0 / (1.0 + p.T0 / p.EA);
  std::mt19937 gen(3);
  std::normal_distribution<double> normal;
  for (const double stretch : {1.0, 1.0 + 1e-9, 1.02, 0.9995, 0.9}) {
    double t[3], n = 0.0, u[6];
    for (double& x : t) x = normal(gen), n += x * x;
    for (int i = 0; i < 3; ++i) t[i] *= 1.0 / std::sqrt(n);
    for (int i = 0; i < 3; ++i) u[i] = 5.0 * normal(gen), u[3 + i] = kXe[0][i] + u[i] + stretch * L0 * t[i] - kXe[1][i];
    const double want = std::max(0.0, p.EA * (stretch * L0 - Lu) / Lu);
    double f[6], v[6] = {};
    C3::compute<false>(p, Rayleigh{}, kXe, u, v, kNone, kNoneW, f, nullptr);
    for (int i = 0; i < 3; ++i) {
      EXPECT_NEAR(f[3 + i], want * t[i], 1e-14 * p.EA * 4) << stretch;
      EXPECT_EQ(f[i], -f[3 + i]);
    }
    double local[12];
    C3::recorded_local_force(p, kXe, u, kNone, local);
    EXPECT_NEAR(local[6], want, 1e-14 * p.EA * 4);
  }
  // Small elongations keep their digits: a micron's stretch of a cable of 11 m.
  double u[6] = {}, f[6], v[6] = {}, dl = 0.0;
  for (int i = 0; i < 3; ++i) u[3 + i] = 1e-12 * (kXe[1][i] - kXe[0][i]);
  for (int i = 0; i < 3; ++i) dl += u[3 + i] * (kXe[1][i] - kXe[0][i]) / L0;
  auto q = p;
  q.T0 = 0.0;
  C3::compute<false>(q, Rayleigh{}, kXe, u, v, kNone, kNoneW, f, nullptr);
  EXPECT_NEAR(std::sqrt(f[3] * f[3] + f[4] * f[4] + f[5] * f[5]), q.EA * dl / L0, 1e-11 * q.EA * dl / L0);
}

TEST(Cable3d, TheTangentIsTheDerivativeAndTheOperatorItsMatrix) {
  for (const bool compression : {false, true}) {
    const auto p = cable(compression);
    std::mt19937 gen(5);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    for (int trial = 0; trial < 20; ++trial) {
      double u[6], v[6], x[6], zero[6] = {}, f[6], K[6][6], up[6], down[6];
      for (int i = 0; i < 6; ++i) u[i] = 2.0 * uniform(gen), v[i] = uniform(gen), x[i] = uniform(gen);
      C3::compute<true>(p, Rayleigh{}, kXe, u, zero, kNone, kNoneW, f, K);
      const double size = C3::stiffness(p, C3::length(kXe));
      for (int j = 0; j < 6; ++j) {
        const double d = 1e-6, keep = u[j];
        u[j] = keep + d;
        C3::compute<false>(p, Rayleigh{}, kXe, u, zero, kNone, kNoneW, up, nullptr);
        u[j] = keep - d;
        C3::compute<false>(p, Rayleigh{}, kXe, u, zero, kNone, kNoneW, down, nullptr);
        u[j] = keep;
        for (int i = 0; i < 6; ++i) EXPECT_NEAR((up[i] - down[i]) / (2 * d), K[i][j], 1e-8 * size);
      }
      // Damping force and operator from the matrices.
      const Rayleigh damp{0.7, 2e-3, 5e-4, 1e-3};
      double K0[6][6], f0[6], m[6], fd[6];
      C3::compute<true>(p, Rayleigh{}, kXe, zero, zero, kNone, kNoneW, f0, K0);
      C3::lumped_mass(p, kXe, m);
      C3::compute<false>(p, damp, kXe, u, v, kNone, kNoneW, fd, nullptr);
      for (const bool initial : {false, true}) {
        const OperatorCoefficients k{1.3, 40.0, 900.0, initial};
        double y[6], diag[6];
        C3::operator_apply(p, damp, k, kXe, u, x, kNone, kNoneW, false, y);
        C3::operator_apply(p, damp, k, kXe, u, x, kNone, kNoneW, true, diag);
        for (int i = 0; i < 6; ++i) {
          double want = 0.0, force = f[i];
          for (int j = 0; j < 6; ++j) {
            const double Cij = (damp.betaK + damp.betaKcomm) * K[i][j] + damp.betaKinit * K0[i][j] + (i == j ? damp.alphaM * m[i] : 0.0);
            const double a = 1.3 * (initial ? K0[i][j] : K[i][j]) + 40.0 * Cij + (i == j ? 900.0 * m[i] : 0.0);
            want += a * x[j];
            force += Cij * v[j];
            if (i == j) {
              EXPECT_NEAR(diag[i], a, 1e-12 * size);
            }
          }
          EXPECT_NEAR(y[i], want, 1e-12 * size);
          EXPECT_NEAR(fd[i], force, 1e-12 * size);
        }
      }
    }
  }
}

TEST(Cable3d, TheBoundOfTheStableStepHoldsAtEveryDisplacement) {
  const auto p = cable();
  std::mt19937 gen(7);
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  double tightest = 0.0;
  for (int trial = 0; trial < 300; ++trial) {
    double extra[6], m[6], u[6], v[6] = {}, f[6], K[6][6];
    for (double& e : extra) e = trial % 3 == 0 ? 0.0 : 2.0 * uniform(gen);
    C3::lumped_mass(p, kXe, m);
    for (int i = 0; i < 6; ++i) u[i] = 8.0 * (uniform(gen) - 0.5);
    C3::compute<true>(p, Rayleigh{}, kXe, u, v, kNone, kNoneW, f, K);
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) K[i][j] /= std::sqrt((m[i] + extra[i]) * (m[j] + extra[j]));
    const double exact = max_eigenvalue_symmetric(K), bound = C3::max_omega_sq(p, kXe, kNone, extra);
    EXPECT_LE(exact, bound * (1.0 + 1e-12));
    tightest = std::max(tightest, exact / bound);
  }
  EXPECT_GT(tightest, 1.0 - 1e-12);  // reached with equal masses
}

// A cable that goes slack and snaps tight gives or takes a little energy each time (the step passes over the corner of its law):
// about (omega dt)^2 / 8 of the motion's at most, either way. So it walks slowly at a tenth of the cable's own limit, does not
// matter at a twentieth (the towers' step on a suspension bridge), and grows without end at a third.
TEST(Cable3d, SlackAndTightAgainKeepsTheEnergyWellBelowItsOwnLimit) {
  C3::Params p;
  p.EA = 1.0e9, p.rho = 60.0;
  const double xe[2][3] = {{0, 0, 3.0}, {0, 0, 0}}, M = 2.27e5, g = 9.81, k = p.EA / 3.0;
  const auto largest = [&](double fraction, int steps) {  // of a weight thrown upwards at several speeds, over what it got
    const double dt = fraction * 2.0 / std::sqrt(k / M);
    double worst = 0.0;
    for (const double v0 : {0.5, 1.0, 2.0, 3.0}) {
      double u = -M * g / k, v = v0;
      int slack = 0;
      for (int n = 0; n < steps; ++n) {
        const double ue[6] = {0, 0, 0, 0, 0, u}, ve[6] = {};
        double f[6];
        C3::compute<false>(p, Rayleigh{}, xe, ue, ve, kNone, kNoneW, f, nullptr);
        slack += f[5] == 0.0 ? 1 : 0;
        const double next = v + dt * (-f[5] / M - g), mean = 0.5 * (v + next), stretch = std::max(0.0, -u);
        const double energy = 0.5 * M * mean * mean + M * g * u + 0.5 * k * stretch * stretch + 0.5 * M * g * M * g / k;
        worst = std::max(worst, energy / (0.5 * M * v0 * v0));
        v = next;
        u += dt * v;
      }
      EXPECT_GT(slack, steps / 10);
    }
    return worst;
  };
  const double twentieth = largest(0.05, 100000), tenth = largest(0.1, 50000), third = largest(0.33, 50000);
  std::printf("  the largest energy at 1/20, 1/10 and 1/3 of the cable's own limit: %.3f, %.3f, %.3g\n", twentieth, tenth, third);
  EXPECT_LE(twentieth, 1.01);
  EXPECT_LE(tenth, 1.15);
  EXPECT_GT(third, 1.5);
}

}  // namespace
