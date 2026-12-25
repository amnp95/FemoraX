// Uniform damping, step 1 (docs/design.md, "Frequency-independent damping"): the port of
// OpenSees' UniformDamping (physics/damping/uniform_damping.hpp) against OpenSees itself.
//
// - The filter fit: 5 filters for 0.1-10 Hz, log-spaced, a response within 5 % of 1.
// - Single-mode free vibration exactly as OpenSees runs it (tests/reference/damping/
//   sdof_uniform.tcl: a mass of 1 on a zeroLength spring, released from u = 1, Newmark 0.5 /
//   0.25 with Newton, 5 % over 0.1-10 Hz): the displacement history of OpenSees'
//   ZeroLength + UniformDamping at 0.1, 1 and 10 Hz, to 1e-11 of the amplitude.
// - The damping ratio measured from those histories reproduces OpenSees' (4.69 % at 0.1 Hz,
//   4.45 % at 1 Hz, 2.79 % at 10 Hz for a 5 % target): the drop that step 2 corrects with
//   FemoraX's own fit (docs/design.md).
// - Static stages and inactive times: no damping and a stiffness multiplier of 1.
// - FemoraX's fit (step 2a) and the oscillation formula; inside solid elements (step 2b-1):
//   a stdBrick mode decays exactly like the single-mode spring, rigid motion is undamped.

#include "../common/synthetic_models.hpp"
#include "compile/batches.hpp"
#include "compile/registry.hpp"
#include "compile/uniform_damping_fit.hpp"
#include "exec/force_settings.hpp"
#include "exec/internal_force.hpp"
#include "exec/layout.hpp"
#include "physics/damping/element_damping.hpp"
#include "physics/damping/uniform_damped.hpp"
#include "physics/damping/uniform_damping.hpp"
#include "physics/elements/ssp_brick.hpp"
#include "physics/elements/std_brick.hpp"
#include "physics/materials/elastic_isotropic.hpp"
#include "physics/materials/pressure_independ_multi_yield.hpp"
#include "reference_data.hpp"

#include <Eigen/Dense>
#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <array>
#include <algorithm>
#include <optional>
#include <tuple>
#include <cmath>
#include <complex>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace femorax;
constexpr double kPi = 3.14159265358979323846;

UniformDampingFilters fit_0p1_10() {
  UniformDampingFilters fl;
  EXPECT_TRUE(uniform_damping_fit(0.1, 10.0, 0.05, fl));
  return fl;
}

TEST(UniformDamping, FitIsLogSpacedAndWithinFivePercent) {
  const auto fl = fit_0p1_10();
  ASSERT_EQ(fl.nFilter, 5);
  for (int i = 0; i < fl.nFilter; ++i) {
    EXPECT_NEAR(fl.omegac[i] / (2 * kPi), std::pow(10.0, -1.0 + 0.5 * i), 1e-9);
    EXPECT_GT(fl.alpha[i], 0.0);
  }
  for (int k = 0; k <= 400; ++k) {
    const double omega = 2 * kPi * std::pow(10.0, -1.0 + 2.0 * k / 400);
    double r = 0;
    for (int j = 0; j < fl.nFilter; ++j) {
      const double w = omega / fl.omegac[j];
      r += fl.alpha[j] * 2 * w / (1 + w * w);
    }
    EXPECT_NEAR(r, 1.0, 0.05) << "at " << omega / (2 * kPi) << " Hz";
  }
}

TEST(UniformDamping, StaticAndInactiveStepsAddNothing) {
  const auto fl = fit_0p1_10();
  const int n = 1 * (fl.nFilter + 2);
  std::vector<double> C(n, 0.0), T(n, 0.0);
  const double q[1] = {3.0};
  double qd[1];
  UniformDampingStep st;  // static
  uniform_damping_update<1>(fl, 0.05, st, {C.data(), 1}, {T.data(), 1}, q, qd);
  EXPECT_EQ(qd[0], 0.0);
  for (int i = 0; i < fl.nFilter; ++i) EXPECT_EQ(T[2 + i], 3.0);  // the filters track q
  EXPECT_EQ(uniform_damping_stiffness_multiplier(fl, 0.05, st), 1.0);
  st.dynamic = true;
  st.dT = 0.01;
  st.t = 0.5;
  st.ta = 1.0;  // not yet active
  uniform_damping_update<1>(fl, 0.05, st, {C.data(), 1}, {T.data(), 1}, q, qd);
  EXPECT_EQ(qd[0], 0.0);
  EXPECT_EQ(uniform_damping_stiffness_multiplier(fl, 0.05, st), 1.0);
  st.ta = 0.0;
  EXPECT_GT(uniform_damping_stiffness_multiplier(fl, 0.05, st), 1.0);
}

struct Record {
  std::vector<double> t, u;
};

Record read_record(const std::string& name) {
  std::ifstream in(femorax::test::reference_data_dir() / "damping" / name);
  EXPECT_TRUE(in.good()) << name;
  Record r;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream is(line);
    double t, u;
    is >> t >> u;
    r.t.push_back(t);
    r.u.push_back(u);
  }
  return r;
}

// sdof_uniform.tcl as OpenSees runs it. Static step: u = 1, the filters take q = k u. Then
// Newmark (form D: OpenSees' Newmark::newStep predictor, accelerations from 0 since the
// script does not call initialize) with Newton to NormDispIncr 1e-14: the ZeroLength force
// k u + qd and tangent k (1 + km). With FemoraX's stiffness correction (fl.kcorr, 0 for
// OpenSees' fit) the force loses kcorr k (u - 1) and the tangent kcorr k: the static step's
// u = 1 is where the damping starts to act.
std::vector<double> simulate(double f, const UniformDampingFilters& fl, int steps) {
  const double eta = uniform_damping_eta(0.05), m = 1.0, gamma = 0.5, beta = 0.25;
  const double w = 2 * kPi * f, k = w * w, dt = 1.0 / f / 400.0;
  const int n = fl.nFilter + 2;
  std::vector<double> C(n, 0.0), T(n, 0.0);
  double u = 1.0, v = 0.0, a = 0.0, qd[1];
  {
    const double q[1] = {k * u};
    UniformDampingStep st;
    uniform_damping_update<1>(fl, eta, st, {C.data(), 1}, {T.data(), 1}, q, qd);
    C = T;
  }
  std::vector<double> out;
  double t = 0.0;
  for (int s = 0; s < steps; ++s) {
    UniformDampingStep st;
    st.dynamic = true;
    st.dT = dt;
    st.t = t + dt;
    const double un = u, vn = v, an = a;
    // predictor (Newmark::newStep): U unchanged
    double U = un;
    double Ud = (1.0 - gamma / beta) * vn + dt * (1.0 - 0.5 * gamma / beta) * an;
    double Udd = -1.0 / (beta * dt) * vn + (1.0 - 0.5 / beta) * an;
    const double c2 = gamma / (beta * dt), c3 = 1.0 / (beta * dt * dt);
    for (int it = 0; it < 20; ++it) {
      const double q[1] = {k * U};
      uniform_damping_update<1>(fl, eta, st, {C.data(), 1}, {T.data(), 1}, q, qd);
      const double R = -(m * Udd) - (k * U + qd[0] - fl.kcorr * (k * U - k * 1.0));
      const double K = c3 * m + k * (uniform_damping_stiffness_multiplier(fl, eta, st) - fl.kcorr);
      const double dU = R / K;
      U += dU;
      Ud += c2 * dU;
      Udd += c3 * dU;
      if (std::fabs(dU) <= 1e-14) break;
    }
    {
      const double q[1] = {k * U};
      uniform_damping_update<1>(fl, eta, st, {C.data(), 1}, {T.data(), 1}, q, qd);
    }
    C = T;  // commit
    u = U;
    v = Ud;
    a = Udd;
    t += dt;
    out.push_back(u);
  }
  return out;
}

double damping_ratio(const std::vector<double>& u) {
  std::vector<double> peaks;
  for (std::size_t i = 1; i + 1 < u.size(); ++i)
    if (u[i] > u[i - 1] && u[i] >= u[i + 1] && u[i] > 0) peaks.push_back(u[i]);
  const double d = std::log(peaks.front() / peaks.back()) / static_cast<double>(peaks.size() - 1);
  return d / std::sqrt(4 * kPi * kPi + d * d);
}

TEST(UniformDampingReference, SingleModeFreeVibrationMatchesOpenSees) {
  const auto fl = fit_0p1_10();
  const struct {
    const char* file;
    double f, zeta;  // OpenSees' measured ratio (docs/design.md)
  } cases[] = {{"sdof_uniform_0.1.txt", 0.1, 0.04691}, {"sdof_uniform_1.txt", 1.0, 0.04452},
               {"sdof_uniform_10.txt", 10.0, 0.02792}};
  for (const auto& c : cases) {
    const Record ref = read_record(c.file);
    ASSERT_EQ(ref.u.size(), 2400u) << c.file;
    const auto got = simulate(c.f, fl, static_cast<int>(ref.u.size()));
    double worst = 0;
    for (std::size_t i = 0; i < ref.u.size(); ++i) worst = std::max(worst, std::fabs(got[i] - ref.u[i]));
    std::printf("[ Uniform damping, %4g Hz: largest difference from OpenSees %.2e; damping %.3f %% (OpenSees %.3f %%) ]\n",
                c.f, worst, 100 * damping_ratio(got), 100 * damping_ratio(ref.u));
    EXPECT_LE(worst, 1e-11) << c.file;
    EXPECT_NEAR(damping_ratio(got), c.zeta, 5e-5) << c.file;
  }
}

// The damping of the oscillation in a step-by-step history, its slow part (the filters'
// own relaxation) removed: least squares of u on [e^-at cos(wd t), e^-at sin(wd t), 1, t,
// t^2] over a grid of (a, wd) around a guess, refined once. Returns the damping ratio.
double fitted_zeta(const std::vector<double>& u, double f, double zeta0, double wn0) {
  const double dt = 1.0 / f / 400.0;
  auto misfit = [&](double a, double wd) {
    double A[5][5] = {}, b[5] = {}, uu = 0;
    for (std::size_t i = 0; i < u.size(); ++i) {
      const double t = dt * static_cast<double>(i + 1), e = std::exp(-a * t);
      const double r[5] = {e * std::cos(wd * t), e * std::sin(wd * t), 1.0, t, t * t};
      for (int p = 0; p < 5; ++p) {
        for (int q = 0; q < 5; ++q) A[p][q] += r[p] * r[q];
        b[p] += r[p] * u[i];
      }
      uu += u[i] * u[i];
    }
    // residual = u.u - b^T A^-1 b (normal equations), by elimination
    double c[5], bb[5];
    for (int p = 0; p < 5; ++p) bb[p] = b[p];
    for (int col = 0; col < 5; ++col)
      for (int r2 = col + 1; r2 < 5; ++r2) {
        const double fct = A[r2][col] / A[col][col];
        for (int k = col; k < 5; ++k) A[r2][k] -= fct * A[col][k];
        bb[r2] -= fct * bb[col];
      }
    for (int r2 = 4; r2 >= 0; --r2) {
      double v = bb[r2];
      for (int k = r2 + 1; k < 5; ++k) v -= A[r2][k] * c[k];
      c[r2] = v / A[r2][r2];
    }
    double fit = 0;
    for (int p = 0; p < 5; ++p) fit += c[p] * b[p];
    return uu - fit;
  };
  double a0 = zeta0 * wn0, w0 = wn0, best = 1e300, ba = a0, bw = w0;
  for (double span : {0.3, 0.03}) {
    const double ac = ba, wc = bw;
    for (int i = -20; i <= 20; ++i)
      for (int j = -20; j <= 20; ++j) {
        const double a = ac * (1 + span * i / 20.0), wd = wc * (1 + 0.2 * span * j / 20.0);
        const double r = misfit(a, wd);
        if (r < best) {
          best = r;
          ba = a;
          bw = wd;
        }
      }
  }
  return ba / std::hypot(ba, bw);
}

TEST(UniformDamping, TheOscillationFormulaDescribesTheFilter) {
  const auto fl = fit_0p1_10();
  for (double f : {0.1, 1.0, 10.0}) {
    const auto mode = uniform_damping_mode(fl, uniform_damping_eta(0.05), 2 * kPi * f);
    const double z = fitted_zeta(simulate(f, fl, 2400), f, mode.zeta, mode.frequency_ratio * 2 * kPi * f);
    std::printf("[ OpenSees fit, %4g Hz: formula %.3f %%, frequency x%.3f; step by step %.3f %% ]\n", f, 100 * mode.zeta,
                mode.frequency_ratio, 100 * z);
    EXPECT_NEAR(z / mode.zeta, 1.0, 0.03) << f;
  }
}

TEST(UniformDamping, FemoraxFitGivesTheTargetAcrossTheBand) {
  for (const auto& band : {std::pair{0.1, 10.0}, std::pair{0.5, 20.0}, std::pair{0.2, 2.0}}) {
    for (double zeta : {0.02, 0.05, 0.10}) {
      UniformDampingFilters fl;
      ASSERT_TRUE(uniform_damping_fit_femorax(zeta, band.first, band.second, 0.05, fl));
      double lo = 1e9, hi = 0, flo = 1e9, fhi = 0;
      for (int k = 0; k <= 200; ++k) {
        const double f = band.first * std::pow(band.second / band.first, k / 200.0);
        const auto mode = uniform_damping_mode(fl, uniform_damping_eta(zeta), 2 * kPi * f);
        lo = std::min(lo, mode.zeta / zeta);
        hi = std::max(hi, mode.zeta / zeta);
        flo = std::min(flo, mode.frequency_ratio);
        fhi = std::max(fhi, mode.frequency_ratio);
      }
      // The stiffness correction: the filters' stiffening cancels at the band's geometric mean,
      // so the mode there keeps its frequency up to the damping's own (1 + (2 zeta)^2)^(1/4).
      const double eta = uniform_damping_eta(zeta), wr = 2 * kPi * std::sqrt(band.first * band.second);
      EXPECT_DOUBLE_EQ(fl.kcorr, uniform_damping_correction(fl, eta, wr));
      std::complex<double> factor = 1.0 - fl.kcorr;
      for (int i = 0; i < fl.nFilter; ++i)
        factor += 2.0 * eta * fl.alpha[i] * std::complex<double>(0.0, wr) / std::complex<double>(fl.omegac[i], wr);
      EXPECT_NEAR(factor.real(), 1.0, 1e-13);
      const double fref = uniform_damping_mode(fl, eta, wr).frequency_ratio;
      std::printf("[ FemoraX fit %4.1f %% over %g-%g Hz: %d filters, damping %.3f-%.3f of the target, kcorr %.4f, "
                  "frequency x%.4f at the reference, x%.3f-x%.3f over the band ]\n",
                  100 * zeta, band.first, band.second, fl.nFilter, lo, hi, fl.kcorr, fref, flo, fhi);
      EXPECT_GE(lo, 0.95);
      EXPECT_LE(hi, 1.05);
      EXPECT_GT(fl.kcorr, 0.0);
      EXPECT_NEAR(fref, 1.0, 0.01);
    }
  }
  // and the step-by-step filter delivers it
  UniformDampingFilters fl;
  ASSERT_TRUE(uniform_damping_fit_femorax(0.05, 0.1, 10.0, 0.05, fl));
  for (double f : {0.1, 1.0, 10.0}) {
    const auto mode = uniform_damping_mode(fl, uniform_damping_eta(0.05), 2 * kPi * f);
    const double z = fitted_zeta(simulate(f, fl, 2400), f, mode.zeta, mode.frequency_ratio * 2 * kPi * f);
    std::printf("[ FemoraX fit 5 %% over 0.1-10 Hz, %4g Hz: step by step %.3f %% ]\n", f, 100 * z);
    EXPECT_NEAR(z / 0.05, 1.0, 0.06) << f;
  }
}

// ---------------------------------------------------------------------------------------
// Step 2b-1: inside solid elements. A unit stdBrick (ElasticIsotropic, lumped mass), its four
// base nodes fixed. Its stiffness is sum_gp B^T D B dvol; the damping filters each point's
// stress and returns B^T qd dvol. Started in one of its own modes, the element stays in that
// mode, and the mode's amplitude is exactly the single-mode spring of the same frequency
// (the same filter acting on k u): the element path matches simulate() to rounding.
using Brick = StdBrick<ElasticIsotropic>;
constexpr double kXe[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};

Brick::Params brick_params() {
  Brick::Params p{};
  p.mat.E = 1.0e5;
  p.mat.v = 0.3;
  p.mat.rho = 70.0;  // heavy enough to put the first mode inside the 0.1-10 Hz band
  p.massType = 1;    // lumped
  return p;
}

// Point stresses D B u of the brick for nodal displacements u (24 values).
void brick_stresses(const Brick::Params& p, const double* u, double (*sig)[6]) {
  double xl[3][8], D[6][6];
  Brick::local_coords(kXe, xl);
  ElasticIsotropic::initial_tangent(p.mat, D);
  const auto g = Brick::recomputed_geometry(xl, p);
  for (int gp = 0; gp < 8; ++gp) {
    Brick::PointShape s;
    g.shape(gp, s);
    double eps[6];
    Brick::point_strain(s, u, eps);
    for (int a = 0; a < 6; ++a) {
      sig[gp][a] = 0;
      for (int c = 0; c < 6; ++c) sig[gp][a] += D[a][c] * eps[c];
    }
  }
}

// f = B^T sig dvol summed over the points (the element force of point stresses sig).
void brick_force(const Brick::Params& p, const double (*sig)[6], double* f) {
  double xl[3][8];
  Brick::local_coords(kXe, xl);
  uniform_damping_element_force<Brick>(Brick::recomputed_geometry(xl, p), sig, f);
}

TEST(UniformDampingElement, AStdBrickModeDecaysLikeTheSingleModeSpring) {
  const auto p = brick_params();
  // Free DOFs: the top nodes 4..7 (12 values); stiffness and lumped mass there.
  constexpr int NF = 12;
  Eigen::MatrixXd K(NF, NF), M = Eigen::MatrixXd::Zero(NF, NF);
  for (int a = 0; a < NF; ++a) {
    double u[24] = {}, sig[8][6], f[24];
    u[12 + a] = 1.0;
    brick_stresses(p, u, sig);
    brick_force(p, sig, f);
    for (int b = 0; b < NF; ++b) K(b, a) = f[12 + b];
  }
  {
    double Me[24 * 24];
    Brick::mass(p, kXe, Me);
    for (int a = 0; a < NF; ++a) M(a, a) = Me[(12 + a) * 24 + (12 + a)];
  }
  Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> eig(K, M);
  const double lambda = eig.eigenvalues()(0);
  Eigen::VectorXd phi = eig.eigenvectors().col(0);
  phi /= std::sqrt(phi.dot(M * phi));
  const double f0 = std::sqrt(lambda) / (2 * kPi), dt = 1.0 / f0 / 400.0;
  for (const bool femorax_fit : {false, true}) {
    UniformDampingFilters fl;
    if (femorax_fit) ASSERT_TRUE(uniform_damping_fit_femorax(0.05, 0.1, 10.0, 0.05, fl));
    else fl = fit_0p1_10();
    fl.kcorr = 0.0;  // the filter mechanism alone; the correction lives in UniformDamped
    const double eta = uniform_damping_eta(0.05);
    const int ns = 6 * (fl.nFilter + 2);
    std::vector<double> C(8 * ns, 0.0), T(8 * ns, 0.0);
    auto damping = [&](const Eigen::VectorXd& U, const UniformDampingStep& st, double* fd) {
      double u[24] = {}, sig[8][6], qd[8][6];
      for (int a = 0; a < NF; ++a) u[12 + a] = U(a);
      brick_stresses(p, u, sig);
      for (int gp = 0; gp < 8; ++gp)
        uniform_damping_update<6>(fl, eta, st, {C.data() + gp * ns, 1}, {T.data() + gp * ns, 1}, sig[gp], qd[gp]);
      brick_force(p, qd, fd);
    };
    // static step: u = phi, the filters take its stresses
    Eigen::VectorXd U = phi, V = Eigen::VectorXd::Zero(NF), A = Eigen::VectorXd::Zero(NF);
    {
      double fd[24];
      damping(U, UniformDampingStep{}, fd);
      C = T;
    }
    const int steps = 2400;
    const double g = 0.5, b = 0.25, c2 = g / (b * dt), c3 = 1.0 / (b * dt * dt);
    std::vector<double> amp;
    double t = 0;
    for (int n = 0; n < steps; ++n) {
      UniformDampingStep st;
      st.dynamic = true;
      st.dT = dt;
      st.t = t + dt;
      Eigen::VectorXd Ud = (1 - g / b) * V + dt * (1 - 0.5 * g / b) * A;
      Eigen::VectorXd Udd = -1.0 / (b * dt) * V + (1 - 0.5 / b) * A;
      Eigen::VectorXd Un = U;
      const double km = uniform_damping_stiffness_multiplier(fl, eta, st);
      const Eigen::MatrixXd Keff = c3 * M + km * K;
      for (int it = 0; it < 20; ++it) {
        double fd[24];
        damping(Un, st, fd);
        Eigen::VectorXd Fd(NF);
        for (int a = 0; a < NF; ++a) Fd(a) = fd[12 + a];
        const Eigen::VectorXd R = -(M * Udd) - (K * Un + Fd);
        const Eigen::VectorXd dU = Keff.ldlt().solve(R);
        Un += dU;
        Ud += c2 * dU;
        Udd += c3 * dU;
        if (dU.lpNorm<Eigen::Infinity>() <= 1e-14) break;
      }
      {
        double fd[24];
        damping(Un, st, fd);
      }
      C = T;
      U = Un;
      V = Ud;
      A = Udd;
      t += dt;
      amp.push_back(phi.dot(M * U));  // the mode's amplitude
    }
    const auto ref = simulate(f0, fl, steps);  // the single-mode spring at the brick's frequency
    double worst = 0;
    for (int n = 0; n < steps; ++n) worst = std::max(worst, std::fabs(amp[static_cast<std::size_t>(n)] - ref[static_cast<std::size_t>(n)]));
    std::printf("[ stdBrick mode at %.3f Hz, %s fit: amplitude within %.1e of the single-mode spring ]\n", f0,
                femorax_fit ? "FemoraX" : "OpenSees", worst);
    EXPECT_LE(worst, 1e-9);
  }
}

TEST(UniformDampingElement, RigidMotionGivesNoDampingForce) {
  // Every node moves by the same translation and a small rotation about z: no strain, so the
  // filtered stresses stay zero and so does the damping force, for stdBrick and SSPbrick.
  const auto fl = fit_0p1_10();
  const double eta = uniform_damping_eta(0.05);
  UniformDampingStep st;
  st.dynamic = true;
  st.dT = 0.001;
  st.t = 0.001;
  double u[24];
  for (int j = 0; j < 8; ++j) {
    u[3 * j] = 0.3 - 1e-3 * kXe[j][1];
    u[3 * j + 1] = -0.2 + 1e-3 * kXe[j][0];
    u[3 * j + 2] = 0.1;
  }
  const auto p = brick_params();
  double sig[8][6], qd[8][6], f[24];
  brick_stresses(p, u, sig);
  const int ns = 6 * (fl.nFilter + 2);
  std::vector<double> C(ns, 0.0), T(ns, 0.0);
  for (int gp = 0; gp < 8; ++gp) uniform_damping_update<6>(fl, eta, st, {C.data(), 1}, {T.data(), 1}, sig[gp], qd[gp]);
  brick_force(p, qd, f);
  double fmax = 0;
  for (double v : f) fmax = std::max(fmax, std::fabs(v));
  EXPECT_LE(fmax, 1e-9);

  using Ssp = SSPbrick<ElasticIsotropic>;
  static_assert(UniformDampedSolid<Brick> && UniformDampedSolid<Ssp>);
  static_assert(uniform_damping_quantities<Brick> == 48 && uniform_damping_quantities<Ssp> == 6);
  Ssp::Params sp{};
  sp.mat = p.mat;
  double xl[3][8];
  Ssp::local_coords(kXe, xl);
  const auto g = Ssp::recomputed_geometry(xl, sp);
  Ssp::PointShape s;
  g.shape(0, s);
  double eps[6], D[6][6], s0[6] = {}, q0[1][6];
  Ssp::point_strain(s, u, eps);
  ElasticIsotropic::initial_tangent(p.mat, D);
  for (int a = 0; a < 6; ++a)
    for (int c = 0; c < 6; ++c) s0[a] += D[a][c] * eps[c];
  uniform_damping_update<6>(fl, eta, st, {C.data(), 1}, {T.data(), 1}, s0, q0[0]);
  uniform_damping_element_force<Ssp>(g, q0, f);
  fmax = 0;
  for (double v : f) fmax = std::max(fmax, std::fabs(v));
  EXPECT_LE(fmax, 1e-9);
}

// ---------------------------------------------------------------------------------------
// Step 2b-2 (ii)-a: the damped-material wrapper, through the element's own compute (the path
// every kernel uses) with the step context in the Rayleigh struct.
using DampedEI = UniformDamped<ElasticIsotropic, 8>;
using DampedBrick = StdBrick<DampedEI>;
static_assert(Material<DampedEI>);

DampedBrick::Params damped_brick_params(const UniformDampingFilters& fl) {
  const auto pb = brick_params();
  DampedBrick::Params p{};
  p.mat.mat = pb.mat;
  p.mat.fl = fl;
  p.mat.eta = uniform_damping_eta(0.05);
  p.b[0] = p.b[1] = p.b[2] = 0.0;
  p.massType = pb.massType;
  return p;
}

TEST(UniformDampedMaterial, StaticStepsAreTheUndampedElement) {
  const auto fl = fit_0p1_10();
  const auto pd = damped_brick_params(fl);
  const auto pb = brick_params();
  double u[24], fe_d[24], fe_b[24], K_d[24][24], K_b[24][24];
  for (int a = 0; a < 24; ++a) u[a] = 1e-3 * std::sin(1.0 + a);
  const double v[24] = {};
  constexpr int NS = DampedEI::NSTATE;
  std::vector<double> C(8 * NS, 0.0), T(8 * NS, 0.0);
  Rayleigh damp;  // static: step.dynamic = 0
  DampedBrick::compute<true>(pd, damp, kXe, u, v, {C.data(), 1, NS}, {T.data(), 1, NS}, fe_d, K_d);
  Brick::compute<true>(pb, damp, kXe, u, v, {}, {}, fe_b, K_b);
  for (int a = 0; a < 24; ++a) {
    EXPECT_EQ(fe_d[a], fe_b[a]) << a;
    for (int c = 0; c < 24; ++c) EXPECT_EQ(K_d[a][c], K_b[a][c]);
  }
  // the filters took the stresses (static tracking), the damping stress stayed 0
  for (int gp = 0; gp < 8; ++gp) EXPECT_EQ(T[gp * NS + 6], 0.0);
}

TEST(UniformDampedMaterial, TheCorrectionActsOnlyOnTheChangeSinceActivation) {
  // A point carries a gravity stress from static steps; the damping then acts. At the same
  // strain the stress is the material's, bit for bit (the correction and the filters see no
  // change); at a changed strain the correction removes kcorr times the change of the
  // material stress, and the tangent is the material's times (km - kcorr).
  UniformDampingFilters fl;
  ASSERT_TRUE(uniform_damping_fit_femorax(0.05, 0.1, 10.0, 0.05, fl));
  ASSERT_GT(fl.kcorr, 0.0);
  const auto pd = damped_brick_params(fl);
  constexpr int NS = DampedEI::NSTATE;
  std::vector<double> C(NS, 0.0), T(NS, 0.0);
  const double eps_g[6] = {-1e-4, -1e-4, -3e-4, 0, 0, 0};
  double sig[6], D[6][6], sig_m[6], D_m[6][6];
  for (int s = 0; s < 3; ++s) {  // gravity: static steps, then commit
    DampedEI::update(StepContext{}, pd.mat, {C.data(), 1}, {T.data(), 1}, eps_g, sig, D);
    C = T;
  }
  const double dt = 1e-3;
  DampedEI::update(StepContext{dt, dt, 1}, pd.mat, {C.data(), 1}, {T.data(), 1}, eps_g, sig, D);
  ElasticIsotropic::update(pd.mat.mat, {}, {}, eps_g, sig_m, D_m);
  for (int a = 0; a < 6; ++a) EXPECT_EQ(sig[a], sig_m[a]) << a;
  C = T;
  // a changed strain: the stress against the undamped wrapper's (kcorr = 0) on the same state
  const double eps[6] = {-0.8e-4, -1.1e-4, -2.5e-4, 2e-5, 0, -1e-5};
  auto p0 = pd.mat;
  p0.fl.kcorr = 0.0;
  std::vector<double> T0(NS, 0.0);
  double sig0[6], D0[6][6];
  const StepContext step{2 * dt, dt, 1};
  DampedEI::update(step, pd.mat, {C.data(), 1}, {T.data(), 1}, eps, sig, D);
  DampedEI::update(step, p0, {C.data(), 1}, {T0.data(), 1}, eps, sig0, D0);
  double sig_g[6];
  ElasticIsotropic::update(pd.mat.mat, {}, {}, eps_g, sig_g, D_m);
  ElasticIsotropic::update(pd.mat.mat, {}, {}, eps, sig_m, D_m);
  const double km = uniform_damping_stiffness_multiplier(fl, pd.mat.eta, DampedEI::step_of(step, pd.mat));
  for (int a = 0; a < 6; ++a) {
    EXPECT_NEAR(sig[a], sig0[a] - fl.kcorr * (sig_m[a] - sig_g[a]), 1e-12 * std::fabs(sig_m[a]) + 1e-9) << a;
    for (int c = 0; c < 6; ++c) EXPECT_NEAR(D[a][c], D_m[a][c] * (km - fl.kcorr), 1e-9 * std::fabs(D_m[a][c]));
  }
  // the activation stress stayed the gravity stress
  for (int a = 0; a < 6; ++a) EXPECT_EQ(T[NS - DampedEI::NDAMPV - 6 + a], sig_g[a]) << a;
}

TEST(UniformDampedMaterial, ADampedStdBrickModeDecaysLikeTheSingleModeSpring) {
  // The test of step 2b-1, now through DampedBrick::compute<true> (force with the damping,
  // tangent with the multiplier) and the step context, for both fits.
  const auto pb = brick_params();
  constexpr int NF = 12, NS = DampedEI::NSTATE;
  Eigen::MatrixXd K(NF, NF), M = Eigen::MatrixXd::Zero(NF, NF);
  {
    double u0[24] = {}, v0[24] = {}, fe[24], Ke[24][24];
    Brick::compute<true>(pb, Rayleigh{}, kXe, u0, v0, {}, {}, fe, Ke);
    for (int a = 0; a < NF; ++a)
      for (int b = 0; b < NF; ++b) K(a, b) = Ke[12 + a][12 + b];
    double Me[24 * 24];
    Brick::mass(pb, kXe, Me);
    for (int a = 0; a < NF; ++a) M(a, a) = Me[(12 + a) * 24 + (12 + a)];
  }
  Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> eig(K, M);
  Eigen::VectorXd phi = eig.eigenvectors().col(0);
  phi /= std::sqrt(phi.dot(M * phi));
  const double f0 = std::sqrt(eig.eigenvalues()(0)) / (2 * kPi), dt = 1.0 / f0 / 400.0;
  for (const bool femorax_fit : {false, true}) {
    UniformDampingFilters fl;
    if (femorax_fit) ASSERT_TRUE(uniform_damping_fit_femorax(0.05, 0.1, 10.0, 0.05, fl));
    else fl = fit_0p1_10();
    const auto pd = damped_brick_params(fl);
    std::vector<double> C(8 * NS, 0.0), T(8 * NS, 0.0);
    auto element = [&](const Eigen::VectorXd& U, const StepContext& step, Eigen::VectorXd* F, Eigen::MatrixXd* Kt) {
      double u[24] = {}, v[24] = {}, fe[24], Ke[24][24];
      for (int a = 0; a < NF; ++a) u[12 + a] = U(a);
      Rayleigh damp;
      damp.step = step;
      DampedBrick::compute<true>(pd, damp, kXe, u, v, {C.data(), 1, NS}, {T.data(), 1, NS}, fe, Ke);
      if (F) {
        F->resize(NF);
        for (int a = 0; a < NF; ++a) (*F)(a) = fe[12 + a];
      }
      if (Kt) {
        Kt->resize(NF, NF);
        for (int a = 0; a < NF; ++a)
          for (int b = 0; b < NF; ++b) (*Kt)(a, b) = Ke[12 + a][12 + b];
      }
    };
    Eigen::VectorXd U = phi, V = Eigen::VectorXd::Zero(NF), A = Eigen::VectorXd::Zero(NF);
    element(U, StepContext{}, nullptr, nullptr);  // the static state: the filters take phi's stresses
    C = T;
    const double g = 0.5, b = 0.25, c2 = g / (b * dt), c3 = 1.0 / (b * dt * dt);
    const int steps = 2400;
    std::vector<double> amp;
    double t = 0;
    for (int n = 0; n < steps; ++n) {
      const StepContext step{t + dt, dt, 1};
      Eigen::VectorXd Ud = (1 - g / b) * V + dt * (1 - 0.5 * g / b) * A;
      Eigen::VectorXd Udd = -1.0 / (b * dt) * V + (1 - 0.5 / b) * A;
      Eigen::VectorXd Un = U;
      for (int it = 0; it < 20; ++it) {
        Eigen::VectorXd F;
        Eigen::MatrixXd Kt;
        element(Un, step, &F, &Kt);
        const Eigen::VectorXd R = -(M * Udd) - F;
        const Eigen::VectorXd dU = (c3 * M + Kt).ldlt().solve(R);
        Un += dU;
        Ud += c2 * dU;
        Udd += c3 * dU;
        if (dU.lpNorm<Eigen::Infinity>() <= 1e-14) break;
      }
      element(Un, step, nullptr, nullptr);
      C = T;
      U = Un;
      V = Ud;
      A = Udd;
      t += dt;
      amp.push_back(phi.dot(M * U));
    }
    const auto ref = simulate(f0, fl, steps);
    double worst = 0;
    for (int n = 0; n < steps; ++n)
      worst = std::max(worst, std::fabs(amp[static_cast<std::size_t>(n)] - ref[static_cast<std::size_t>(n)]));
    std::printf("[ damped stdBrick through compute, mode at %.3f Hz, %s fit: within %.1e of the single-mode spring ]\n",
                f0, femorax_fit ? "FemoraX" : "OpenSees", worst);
    EXPECT_LE(worst, 1e-9);
  }
}

TEST(UniformDampedMaterial, RecordersSeeTheMaterialsOwnStress) {
  const auto fl = fit_0p1_10();
  const auto pd = damped_brick_params(fl);
  const double eps[6] = {1e-4, -2e-4, 3e-5, 1e-4, 0, -5e-5};
  constexpr int NS = DampedEI::NSTATE;
  std::vector<double> C(NS, 0.0), scratch(NS, 0.0);
  double rec[6], ref[6], D[6][6];
  DampedEI::recorded_stress(pd.mat, {C.data(), 1}, {scratch.data(), 1}, eps, rec);
  ElasticIsotropic::update(pd.mat.mat, {}, {}, eps, ref, D);
  for (int a = 0; a < 6; ++a) EXPECT_EQ(rec[a], ref[a]);
}

// ---------------------------------------------------------------------------------------
// Step 2b-2 (ii)-b: damped batches from the model's Uniform damping regions, through the
// real force kernels.
// The basin's clay (PressureIndependMultiYield, 20 surfaces) as a model material.
io::PressureIndependMultiYieldData basin_clay_data() {
  io::PressureIndependMultiYieldData d;
  d.rho = 1.8;
  d.refShearModul = 1.8 * 150.0 * 150.0;
  d.refBulkModul = 1.8 * (300.0 * 300.0 - 4.0 * 150.0 * 150.0 / 3.0);
  d.cohesi = 8.0;
  d.peakShearStra = 0.1;
  d.frictionAng = 0.0;
  d.refPress = 100.0;
  d.pressDependCoe = 0.0;
  d.noYieldSurf = 20;
  return d;
}

// A loose sand (PressureDependMultiYield, 20 surfaces), as in test_material_state.cpp.
io::PressureDependMultiYieldData loose_sand_data() {
  io::PressureDependMultiYieldData d;
  d.rho = 19.1 / 9.81;
  d.refShearModul = 75.0e3;
  d.refBulkModul = 2.0 * d.refShearModul * 1.3 / 1.2;
  d.frictionAng = 29.0;
  d.peakShearStra = 0.1;
  d.refPress = 80.0;
  d.pressDependCoe = 0.5;
  d.PTAng = 29.0;
  d.contrac = 0.21;
  d.liquefac1 = 10.0;
  d.liquefac2 = 0.02;
  d.liquefac3 = 1.0;
  d.noYieldSurf = 20;
  d.e = 0.85;
  return d;
}

enum class Soil { Elastic, Pimy, Pdmy };

io::Model damped_column(bool damped, io::ElementType type, Soil soil = Soil::Elastic) {
  femorax::testing::ColumnSpec spec;
  spec.nx = 2;
  spec.ny = 2;
  spec.nz = 3;
  spec.damping = false;
  spec.element = type;
  io::Model m = femorax::testing::soil_column(spec);
  for (auto& mat : m.materials) {
    if (soil == Soil::Pimy) mat.data = basin_clay_data();
    if (soil == Soil::Pdmy) mat.data = loose_sand_data();
  }
  if (damped) {
    io::UniformDampingRegion r;
    r.id = "soil";
    r.ratio = 0.05;
    r.freq1 = 0.1;
    r.freq2 = 10.0;
    for (const auto& g : m.elements) r.elements.insert(r.elements.end(), g.tags.begin(), g.tags.end());
    m.uniform.push_back(r);
  }
  return m;
}

std::vector<double> force_at(exec::InternalForce& k, const std::vector<double>& u, const StepContext& step,
                             const exec::ForceSettings& s) {
  auto hu = Kokkos::create_mirror_view(k.u);
  for (std::size_t q = 0; q < u.size(); ++q) hu(q) = u[q];
  Kokkos::deep_copy(k.u, hu);
  Kokkos::deep_copy(k.v, 0.0);
  k.step = step;
  k.compute(s);
  auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, k.f);
  return std::vector<double>(hf.data(), hf.data() + hf.extent(0));
}

TEST(UniformDampedKernels, DampedBatchesStaticEqualUndampedAndEveryVariantAgrees) {
  for (const auto type : {io::ElementType::StdBrick, io::ElementType::SSPbrick, io::ElementType::FourNodeTetrahedron,
                          io::ElementType::TenNodeTetrahedron}) {
    SCOPED_TRACE(io::to_string(type));
    const auto cd = compile::compile_model(damped_column(true, type), compile::CompileOptions{});
    const auto cu = compile::compile_model(damped_column(false, type), compile::CompileOptions{});
    ASSERT_EQ(cd.batches.size(), 1u);
    EXPECT_GT(cd.batches[0].nstate, 0);  // the wrapper's filter state
    exec::InternalForce kd(cd, exec::GeometryCache::On), ku(cu, exec::GeometryCache::On);
    std::vector<double> u(static_cast<std::size_t>(kd.num_equations()));
    for (std::size_t q = 0; q < u.size(); ++q) u[q] = 1e-3 * std::sin(0.7 + 1.3 * static_cast<double>(q));
    const auto def = exec::default_force_settings();
    // static: the damped column is the undamped one, bit for bit
    const auto fs = force_at(kd, u, StepContext{}, def), fu = force_at(ku, u, StepContext{}, def);
    ASSERT_EQ(fs.size(), fu.size());
    for (std::size_t q = 0; q < fs.size(); ++q) EXPECT_EQ(fs[q], fu[q]) << q;
    // dynamic, at a changed displacement: the damping force appears (the stresses changed
    // since the committed state), the same in every variant
    kd.commit_state();  // the static evaluation's filter state becomes committed
    std::vector<double> u2(u.size());
    for (std::size_t q = 0; q < u.size(); ++q) u2[q] = 1.2 * u[q] + 1e-4 * std::cos(0.3 * static_cast<double>(q));
    const StepContext step{0.001, 0.001, 1};
    const auto fu2 = force_at(ku, u2, StepContext{}, def);
    const auto variants = exec::tunable_variants(kd);
    const auto first = force_at(kd, u2, step, variants[0]);
    double diff = 0, scale = 0;
    for (std::size_t q = 0; q < first.size(); ++q) {
      diff = std::max(diff, std::fabs(first[q] - fu2[q]));
      scale = std::max(scale, std::fabs(fu2[q]));
    }
    EXPECT_GT(diff, 1e-6 * scale);
    for (const auto& s : variants) {
      SCOPED_TRACE(exec::to_string(s));
      const auto f = force_at(kd, u2, step, s);
      EXPECT_EQ(std::memcmp(f.data(), first.data(), f.size() * sizeof(double)), 0);
    }
  }
}

TEST(UniformDampedKernels, DampedElasticSoilHasAFixedStableStep) {
  // A column damped in half its elements. The damped batch has state (its filters), but its
  // stable step is the elastic one times a constant, so it cannot change during a stage
  // (STABILITY_CONSTANT): no batch needs the periodic re-check, and the fixed batches' step is
  // the whole model's.
  auto m = damped_column(false, io::ElementType::StdBrick);
  io::UniformDampingRegion r;
  r.id = "half";
  r.ratio = 0.05;
  r.freq1 = 0.1;
  r.freq2 = 10.0;
  for (const auto& g : m.elements)
    for (std::size_t e = 0; e < g.tags.size(); e += 2) r.elements.push_back(g.tags[e]);
  m.uniform.push_back(r);
  const auto c = compile::compile_model(m, compile::CompileOptions{});
  ASSERT_EQ(c.batches.size(), 2u);
  exec::InternalForce k(c, exec::GeometryCache::On);
  EXPECT_TRUE(k.has_state());
  EXPECT_FALSE(k.stability_may_change());
  using B = exec::InternalForce::Batches;
  const auto s = ExplicitScheme::ExplicitDifference;
  EXPECT_EQ(k.min_critical_dt(s), k.min_critical_dt(s, B::Fixed));
  EXPECT_EQ(k.min_critical_dt(s, B::Changing), 1e300);  // nothing to re-check
  static_assert(!stability_may_change<UniformDamped<ElasticIsotropic, 8>>());
  static_assert(stability_may_change<UniformDamped<PressureIndependMultiYield<20>, 8>>());
}

TEST(UniformDampedKernels, TheStableStepAccountsForTheStiffening) {
  // The damped column's stable explicit step is the undamped one over sqrt(1 + 2 eta sum
  // alpha_i - kcorr): the wrapper's stability tangent is the material's times that bound, and without
  // Rayleigh damping the step is 2 / omega_max (docs/design.md, "Stable time step").
  for (const auto type : {io::ElementType::StdBrick, io::ElementType::SSPbrick, io::ElementType::FourNodeTetrahedron,
                          io::ElementType::TenNodeTetrahedron}) {
    SCOPED_TRACE(io::to_string(type));
    const auto md = damped_column(true, type);
    const auto cd = compile::compile_model(md, compile::CompileOptions{});
    const auto cu = compile::compile_model(damped_column(false, type), compile::CompileOptions{});
    exec::InternalForce kd(cd, exec::GeometryCache::On), ku(cu, exec::GeometryCache::On);
    const double dtd = kd.min_critical_dt(ExplicitScheme::ExplicitDifference);
    const double dtu = ku.min_critical_dt(ExplicitScheme::ExplicitDifference);
    const auto fl = registry::uniform_damping_filters(md.uniform[0]);
    double km = 1.0 - fl.kcorr;
    for (int i = 0; i < fl.nFilter; ++i) km += 2.0 * uniform_damping_eta(0.05) * fl.alpha[i];
    std::printf("[ %s: stable step %.6e undamped, %.6e damped (ratio %.6f, 1/sqrt(km) %.6f) ]\n",
                io::to_string(type), dtu, dtd, dtd / dtu, 1.0 / std::sqrt(km));
    EXPECT_LT(dtd, dtu);
    EXPECT_NEAR(dtd / dtu, 1.0 / std::sqrt(km), 1e-12);
  }
}

// ---------------------------------------------------------------------------------------
// Step 2b-2 (iv): the multi-yield materials wrapped.
using P20 = PressureIndependMultiYield<20>;
using DampedP20 = UniformDamped<P20, 32>;
static_assert(Material<DampedP20>);

DampedP20::Params damped_pimy_params(const UniformDampingFilters& fl) {
  const auto d = basin_clay_data();
  P20::Input in{};
  in.rho = d.rho;
  in.refShearModul = d.refShearModul;
  in.refBulkModul = d.refBulkModul;
  in.cohesi = d.cohesi;
  in.peakShearStra = d.peakShearStra;
  in.frictionAng = d.frictionAng;
  in.refPress = d.refPress;
  in.pressDependCoe = d.pressDependCoe;
  in.numberOfYieldSurf = d.noYieldSurf;
  DampedP20::Params p{};
  EXPECT_EQ(P20::setup(in, p.mat), P20::Ok);
  p.fl = fl;
  p.eta = uniform_damping_eta(0.05);
  return p;
}

TEST(UniformDampedMaterial, AWrappedPimyIsThePlainMaterialInStaticSteps) {
  // Through the stage switch (elastic, then plastic) and into yielding, static steps of the
  // wrapped material give the plain material's stress and tangent bit for bit.
  UniformDampingFilters fl;
  ASSERT_TRUE(uniform_damping_fit_femorax(0.05, 0.1, 10.0, 0.05, fl));
  auto pw = damped_pimy_params(fl);
  auto pm = pw.mat;
  constexpr int NW = DampedP20::NSTATE, NM = P20::NSTATE;
  std::vector<double> Cw(NW), Tw(NW), Cm(NM), Tm(NM);
  DampedP20::initial_state(pw, {Cw.data(), 1});
  DampedP20::initial_state(pw, {Tw.data(), 1});
  P20::initial_state(pm, {Cm.data(), 1});
  P20::initial_state(pm, {Tm.data(), 1});
  for (int n = 0; n < 40; ++n) {
    if (n == 3) pw.mat.loadStage = pm.loadStage = 1;  // updateMaterialStage
    const double g = n < 3 ? 0.0 : 0.004 * (n - 3);    // shear well past the peak strain 0.1
    const double eps[6] = {-1e-4, -1e-4, -1e-4, g, 0.3 * g, 0.0};
    double sw[6], sm[6], Dw[6][6], Dm[6][6];
    DampedP20::update(StepContext{}, pw, {Cw.data(), 1}, {Tw.data(), 1}, eps, sw, Dw);
    P20::update(pm, {Cm.data(), 1}, {Tm.data(), 1}, eps, sm, Dm);
    for (int a = 0; a < 6; ++a) {
      ASSERT_EQ(sw[a], sm[a]) << n << " " << a;
      for (int c = 0; c < 6; ++c) ASSERT_EQ(Dw[a][c], Dm[a][c]) << n;
    }
    Cw = Tw;
    Cm = Tm;
  }
}

TEST(UniformDampedMaterial, MultiYieldStabilityTangentsAreAReferenceTimesAFactor) {
  // contracts.hpp, ScaledStability: along a strain path through the stage switch and into
  // yielding, stability_tangent = stability_scale * stability_reference at every step, for
  // PIMY, PDMY and the damped PIMY (the cheap stable-step re-check relies on it).
  UniformDampingFilters fl;
  ASSERT_TRUE(uniform_damping_fit_femorax(0.05, 0.1, 10.0, 0.05, fl));
  io::NDMaterial sand;
  sand.tag = 1;
  sand.data = loose_sand_data();
  using P20D = PressureDependMultiYield<20>;
  const auto pdmy = registry::PressureDependMultiYieldEntry<20>::params(sand);
  auto check = [&]<class M>(typename M::Params p, const char* name) {
    static_assert(ScaledStability<M>);
    std::array<double, M::NSTATE> C{}, T{};
    M::initial_state(p, {C.data(), 1});
    M::initial_state(p, {T.data(), 1});
    double worst = 0.0, smin = 1e300, smax = 0.0;
    for (int n = 0; n < 60; ++n) {
      if (n == 5) p.loadStage = 1;
      const double g = n < 5 ? 0.0 : 0.002 * (n - 5);
      const double eps[6] = {-2e-4 - 1e-5 * n, -2e-4, -4e-4 - 2e-5 * n, g, 0.4 * g, -0.2 * g};
      double sig[6], D[6][6], Ds[6][6], Dr[6][6];
      M::update(p, {C.data(), 1}, {T.data(), 1}, eps, sig, D);
      C = T;
      M::stability_tangent(p, {C.data(), 1}, Ds);
      M::stability_reference(p, Dr);
      const double sc = M::stability_scale(p, {C.data(), 1});
      smin = std::min(smin, sc);
      smax = std::max(smax, sc);
      double scale = 0.0;
      for (int a = 0; a < 6; ++a)
        for (int b = 0; b < 6; ++b) scale = std::max(scale, std::fabs(Ds[a][b]));
      for (int a = 0; a < 6; ++a)
        for (int b = 0; b < 6; ++b) worst = std::max(worst, std::fabs(Ds[a][b] - sc * Dr[a][b]) / scale);
    }
    std::printf("[ %s: stability tangent = factor x reference within %.1e; factors %.3f-%.3f ]\n", name, worst, smin,
                smax);
    EXPECT_LE(worst, 1e-14);
    EXPECT_GT(smax, smin);  // the path changes the factor
  };
  io::NDMaterial clay;
  clay.tag = 2;
  auto frictional = basin_clay_data();
  frictional.frictionAng = 30.0;  // pressure-dependent moduli: the factor follows the confinement
  frictional.pressDependCoe = 0.5;
  frictional.cohesi = 5.0;
  frictional.refPress = 80.0;
  clay.data = frictional;
  check.template operator()<P20>(registry::PressureIndependMultiYieldEntry<20>::params(clay),
                                 "PressureIndependMultiYield");
  check.template operator()<P20D>(pdmy, "PressureDependMultiYield");
  // the wrapper: the material's factor, the reference times the constant multiplier
  const auto pw = damped_pimy_params(fl);
  std::array<double, DampedP20::NSTATE> C{};
  DampedP20::initial_state(pw, {C.data(), 1});
  double Ds[6][6], Dr[6][6];
  DampedP20::stability_tangent(pw, {C.data(), 1}, Ds);
  DampedP20::stability_reference(pw, Dr);
  const double sc = DampedP20::stability_scale(pw, {C.data(), 1});
  for (int a = 0; a < 6; ++a)
    for (int b = 0; b < 6; ++b) EXPECT_NEAR(Ds[a][b], sc * Dr[a][b], 1e-14 * std::fabs(Dr[0][0]));
}

TEST(UniformDampedMaterial, AYieldingPointStopsAddingDamping) {
  // Shear at a constant rate, dynamic steps, past the peak strain onto the perfectly plastic
  // outer surface: the material stress stops changing, so the filtered stress catches up and
  // the damping stress dies out (Huang et al.: a yielding member's damping stops growing). An
  // elastic material at the same rate keeps its damping stress.
  UniformDampingFilters fl;
  ASSERT_TRUE(uniform_damping_fit_femorax(0.05, 0.1, 10.0, 0.05, fl));
  fl.kcorr = 0.0;  // the damping stress alone
  auto pw = damped_pimy_params(fl);
  pw.mat.loadStage = 1;
  using DampedE = UniformDamped<ElasticIsotropic, 32>;
  DampedE::Params pe{};
  const double G = pw.mat.refShearModulus, K = pw.mat.refBulkModulus;
  pe.mat.E = 9 * K * G / (3 * K + G);
  pe.mat.v = (3 * K - 2 * G) / (2 * (3 * K + G));
  pe.mat.rho = 1.8;
  pe.fl = fl;
  pe.eta = pw.eta;
  constexpr int NW = DampedP20::NSTATE, NE = DampedE::NSTATE, NM = P20::NSTATE;
  std::array<double, NW> Cw{}, Tw{};
  std::array<double, NE> Ce{}, Te{};
  std::array<double, NM> Cm{}, Tm{};
  DampedP20::initial_state(pw, {Cw.data(), 1});
  DampedP20::initial_state(pw, {Tw.data(), 1});
  P20::initial_state(pw.mat, {Cm.data(), 1});
  P20::initial_state(pw.mat, {Tm.data(), 1});
  const double dt = 0.01, rate = 0.5 / 30.0;  // shear strain 0.5 after 30 s; the peak 0.1 at 6 s
  double qd_p = 0, qd_e = 0, qd_p_max = 0, qd_e_max = 0;
  for (int n = 0; n <= 3000; ++n) {
    const double t = n * dt, g = rate * t;
    const double eps[6] = {0, 0, 0, g, 0, 0};
    const StepContext step = n == 0 ? StepContext{} : StepContext{t, dt, 1};
    double sw[6], sm[6], se[6], se0[6], D[6][6];
    DampedP20::update(step, pw, {Cw.data(), 1}, {Tw.data(), 1}, eps, sw, D);
    P20::update(pw.mat, {Cm.data(), 1}, {Tm.data(), 1}, eps, sm, D);
    DampedE::update(step, pe, {Ce.data(), 1}, {Te.data(), 1}, eps, se, D);
    ElasticIsotropic::update(pe.mat, {}, {}, eps, se0, D);
    Cw = Tw;
    Cm = Tm;
    Ce = Te;
    qd_p = sw[3] - sm[3];
    qd_e = se[3] - se0[3];
    qd_p_max = std::max(qd_p_max, std::fabs(qd_p));
    qd_e_max = std::max(qd_e_max, std::fabs(qd_e));
  }
  std::printf("[ shear at %.4f /s: damping stress at 30 s %.3e (PIMY, yielded) vs %.3e (elastic); largest %.3e vs %.3e ]\n",
              rate, qd_p, qd_e, qd_p_max, qd_e_max);
  EXPECT_GT(std::fabs(qd_e), 0.0);
  EXPECT_LT(std::fabs(qd_p), 1e-3 * std::fabs(qd_e));
  EXPECT_LE(qd_p_max, qd_e_max);
}

TEST(UniformDampedKernels, DampedMultiYieldColumnsTakeTheStageAndEveryVariantAgrees) {
  for (const auto soil : {Soil::Pimy, Soil::Pdmy})
  for (const auto type : {io::ElementType::StdBrick, io::ElementType::SSPbrick, io::ElementType::FourNodeTetrahedron,
                          io::ElementType::TenNodeTetrahedron}) {
    SCOPED_TRACE(io::to_string(type));
    SCOPED_TRACE(soil == Soil::Pimy ? "PressureIndependMultiYield" : "PressureDependMultiYield");
    const auto md = damped_column(true, type, soil);
    const auto cd = compile::compile_model(md, compile::CompileOptions{});
    const auto cu = compile::compile_model(damped_column(false, type, soil), compile::CompileOptions{});
    ASSERT_EQ(cd.batches.size(), 1u);
    exec::InternalForce kd(cd, exec::GeometryCache::On), ku(cu, exec::GeometryCache::On);
    std::vector<double> u(static_cast<std::size_t>(kd.num_equations()));
    for (std::size_t q = 0; q < u.size(); ++q) u[q] = 2e-3 * std::sin(0.7 + 1.3 * static_cast<double>(q));
    const auto def = exec::default_force_settings();
    // the default settings may pick the compacted path for the undamped PDMY; the wrapped
    // material runs the fused one, so compare on the fused path
    auto fused = def;
    fused.material = exec::MaterialPath::Fused;
    for (int stage : {0, 1}) {
      SCOPED_TRACE(stage);
      for (std::size_t i = 0; i < md.materials.size(); ++i) {
        EXPECT_TRUE(kd.set_material_stage(static_cast<std::int32_t>(i), stage));
        EXPECT_TRUE(ku.set_material_stage(static_cast<std::int32_t>(i), stage));
      }
      const auto fs = force_at(kd, u, StepContext{}, fused), fu = force_at(ku, u, StepContext{}, fused);
      // Two kernels: a GPU's compiler may merge other multiply-adds in one than in the other (it does for the 10-node
      // element: docs/deviations.md, "Tolerances of other compilers and GPUs").
      double largest = 0.0;
      for (const double f : fu) largest = std::max(largest, std::fabs(f));
      const bool rounding = exec::kernels::kDeviceSpace && type == io::ElementType::TenNodeTetrahedron;
      for (std::size_t q = 0; q < fs.size(); ++q) ASSERT_NEAR(fs[q], fu[q], rounding ? 1e-14 * largest : 0.0) << q;
      kd.commit_state();
      ku.commit_state();
    }
    std::vector<double> u2(u.size());
    for (std::size_t q = 0; q < u.size(); ++q) u2[q] = 1.5 * u[q] + 1e-3 * std::cos(0.3 * static_cast<double>(q));
    const StepContext step{0.001, 0.001, 1};
    const auto variants = exec::tunable_variants(kd);
    const auto first = force_at(kd, u2, step, variants[0]);
    const auto fu2 = force_at(ku, u2, StepContext{}, fused);
    double diff = 0, scale = 0;
    for (std::size_t q = 0; q < first.size(); ++q) {
      diff = std::max(diff, std::fabs(first[q] - fu2[q]));
      scale = std::max(scale, std::fabs(fu2[q]));
    }
    EXPECT_GT(diff, 1e-6 * scale);  // the damping force
    for (const auto& s : variants) {
      SCOPED_TRACE(exec::to_string(s));
      const auto f = force_at(kd, u2, step, s);
      EXPECT_EQ(std::memcmp(f.data(), first.data(), f.size() * sizeof(double)), 0);
    }
  }
}

// ---------------------------------------------------------------------------------------
// Verification item 7: plane-wave attenuation. A vertical S wave in a uniform, Uniform-damped
// elastic column (laminar, 1 x 1 x 600 stdBrick of 1 m, Vs = 200 m/s; 5 % over 0.1-10 Hz,
// FemoraX's fit), driven from the base by a 2 Hz Ricker pulse in velocity. Between receivers
// at 100 m and 300 m the spectral ratio of the absolute velocity is exp(-|Im k| dz), with the
// wavenumber k = w sqrt(rho / (G Mc(w))) of the damped material's complex modulus
// Mc = 1 - kcorr + sum_i 2 eta alpha_i i w / (i w + omegac_i) (the continuous limit of the
// filters), and the attenuation is that of constant Q: Im k = w zeta / c within the fit's 5 %.
// Relative formulation, as UniformExcitation: f = -M 1 ag on the free x equations; rigid
// motion carries no strain, so the absolute field is the wave driven by the base motion.
TEST(UniformDampingWave, PlaneWaveAttenuationIsTheConstantQOne) {
  constexpr int NZ = 600;
  const double rho = 2.0, Vs = 200.0, nu = 0.3, G = rho * Vs * Vs, E = 2.0 * G * (1.0 + nu);
  femorax::testing::ColumnSpec spec;
  spec.nx = spec.ny = 1;
  spec.nz = NZ;
  spec.dz = 1.0;
  spec.damping = false;
  io::Model m = femorax::testing::soil_column(spec);
  for (auto& mat : m.materials) mat.data = io::ElasticIsotropicData{E, nu, rho};
  for (auto& g : m.elements) g.body_force = {0.0, 0.0, 0.0};
  io::UniformDampingRegion r;
  r.id = "soil";
  r.ratio = 0.05;
  r.freq1 = 0.1;
  r.freq2 = 10.0;
  for (const auto& g : m.elements) r.elements.insert(r.elements.end(), g.tags.begin(), g.tags.end());
  m.uniform.push_back(r);
  compile::CompileOptions co;
  co.renumbering = compile::Renumbering::Off;
  const auto c = compile::compile_model(m, co);
  exec::InternalForce k(c, exec::GeometryCache::On);
  const std::int32_t neq = c.dofs.num_equations;
  // x equations, and the receivers' x equations (node tag(0, 0, level) = 1 + 4 level)
  std::vector<double> xdir(static_cast<std::size_t>(neq), 0.0);
  std::int32_t q1 = -1, q2 = -1;
  const int z1 = 100, z2 = 300;
  for (std::int32_t i = 0; i < c.dofs.num_nodes(); ++i) {
    const std::int32_t q = c.dofs.equation(i, 0);
    if (q < 0) continue;
    xdir[static_cast<std::size_t>(q)] = 1.0;
    if (c.dofs.node_tag[i] == 1 + 4 * z1) q1 = q;
    if (c.dofs.node_tag[i] == 1 + 4 * z2) q2 = q;
  }
  ASSERT_GE(q1, 0);
  ASSERT_GE(q2, 0);
  // the base motion: a Ricker velocity pulse and its derivative
  const double fc = 2.0, t0 = 1.0, a = kPi * kPi * fc * fc;
  auto vg = [&](double t) { const double x = t - t0; return (1.0 - 2.0 * a * x * x) * std::exp(-a * x * x); };
  auto ag = [&](double t) {
    const double x = t - t0;
    return std::exp(-a * x * x) * (-6.0 * a * x + 4.0 * a * a * x * x * x);
  };
  const double dt = 1e-3, T = 4.2;  // the top's reflection reaches 300 m at 4.5 s
  const int steps = static_cast<int>(std::lround(T / dt));
  ASSERT_LT(dt, k.min_critical_dt(ExplicitScheme::ExplicitDifference));
  std::vector<double> u(static_cast<std::size_t>(neq), 0.0), v(u.size(), 0.0), rec1, rec2;
  auto hu = Kokkos::create_mirror_view(k.u);
  Kokkos::deep_copy(k.v, 0.0);
  const auto def = exec::default_force_settings();
  for (int n = 0; n <= steps; ++n) {
    const double t = n * dt;
    for (std::int32_t q = 0; q < neq; ++q) hu(q) = u[static_cast<std::size_t>(q)];
    Kokkos::deep_copy(k.u, hu);
    k.step = StepContext{t + dt, dt, 1};
    k.compute(def);
    auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, k.f);
    k.commit_state();
    // leapfrog: v at n + 1/2, u at n + 1; the recorded velocity at n is the mean of the two
    // half steps
    const double v1_old = v[static_cast<std::size_t>(q1)], v2_old = v[static_cast<std::size_t>(q2)];
    for (std::int32_t q = 0; q < neq; ++q) {
      const auto j = static_cast<std::size_t>(q);
      const double mq = c.lumped_mass[j];
      const double acc = (-mq * ag(t) * xdir[j] - hf(q)) / mq;
      v[j] += dt * acc;
      u[j] += dt * v[j];
    }
    rec1.push_back(0.5 * (v1_old + v[static_cast<std::size_t>(q1)]) + vg(t));
    rec2.push_back(0.5 * (v2_old + v[static_cast<std::size_t>(q2)]) + vg(t));
  }
  // spectra (discrete Fourier sums) and the comparison over the pulse's band
  const auto fl = registry::uniform_damping_filters(r);
  const double eta = uniform_damping_eta(r.ratio);
  double worst_exact = 0.0, zmin = 1e9, zmax = 0.0;
  for (double f = 0.7; f <= 4.01; f += 0.1) {
    const double w = 2.0 * kPi * f;
    std::complex<double> s1 = 0.0, s2 = 0.0;
    for (std::size_t n = 0; n < rec1.size(); ++n) {
      const std::complex<double> e = std::exp(std::complex<double>(0.0, -w * static_cast<double>(n) * dt));
      s1 += rec1[n] * e;
      s2 += rec2[n] * e;
    }
    const double measured = std::log(std::abs(s2) / std::abs(s1));  // ln of the ratio, < 0
    std::complex<double> Mc = 1.0 - fl.kcorr;
    for (int i = 0; i < fl.nFilter; ++i)
      Mc += 2.0 * eta * fl.alpha[i] * std::complex<double>(0.0, w) / std::complex<double>(fl.omegac[i], w);
    const std::complex<double> kw = w * std::sqrt(rho / (G * Mc));
    const double predicted = -std::fabs(kw.imag()) * (z2 - z1);
    worst_exact = std::max(worst_exact, std::fabs(measured / predicted - 1.0));
    // the constant-Q attenuation: Im k = w zeta / c, with c the phase velocity w / Re k
    const double c_phase = w / kw.real();
    const double zeta_measured = -measured * c_phase / (w * (z2 - z1));
    zmin = std::min(zmin, zeta_measured / r.ratio);
    zmax = std::max(zmax, zeta_measured / r.ratio);
  }
  std::printf("[ plane wave, 5 %% over 0.1-10 Hz: attenuation within %.2e of the complex modulus over 0.7-4 Hz; "
              "measured damping %.3f-%.3f of the target ]\n", worst_exact, zmin, zmax);
  EXPECT_LE(worst_exact, 0.02);
  EXPECT_GE(zmin, 0.95);
  EXPECT_LE(zmax, 1.05);
}

// FemoraX's fit accepts only weights with a positive static stiffness (1 - kcorr) and a positive
// stiffness at high frequency (1 + 2 eta sum alpha - kcorr). At 20 % over 0.1-10 Hz the iteration once
// returned kcorr = 2.5e6 as a fit (a negative stiffness in the run); now there is no fit.
TEST(UniformDamping, FemoraxFitIsRefusedWhenItsStiffnessWouldBeNegative) {
  for (const double zeta : {0.01, 0.02, 0.05, 0.10, 0.15}) {
    for (const auto& band : {std::pair{0.1, 10.0}, std::pair{0.5, 20.0}, std::pair{0.2, 2.0}}) {
      UniformDampingFilters fl;
      ASSERT_TRUE(uniform_damping_fit_femorax(zeta, band.first, band.second, 0.05, fl)) << zeta << " " << band.first;
      double sum = 0.0;
      for (int i = 0; i < fl.nFilter; ++i) sum += fl.alpha[i];
      EXPECT_LT(fl.kcorr, 1.0);
      EXPECT_GT(fl.kcorr, 0.0);
      EXPECT_GT(1.0 + 2.0 * uniform_damping_eta(zeta) * sum - fl.kcorr, 1.0);
    }
  }
  UniformDampingFilters fl;
  EXPECT_FALSE(uniform_damping_fit_femorax(0.20, 0.1, 10.0, 0.05, fl));
}

}  // namespace



// ---------------------------------------------------------------------------------------
// Per-group ratios (docs/design.md, "Per-group ratios": Femora's -volume / -shear): the mean
// stress filtered with the volume group's fit, the deviatoric stress with the shear group's.
namespace {

UniformDampingFilters femorax_fit(double zeta) {
  UniformDampingFilters fl;
  EXPECT_TRUE(uniform_damping_fit_femorax(zeta, 0.1, 10.0, 0.05, fl));
  return fl;
}

// A material point driven along eps(t) with dynamic steps of dt, committed after every step; the
// stresses and tangents of every step.
struct PointRun {
  std::vector<std::array<double, 6>> sig;
  std::vector<std::array<double, 36>> D;
};
template <class Eps>
PointRun run_point(const DampedEI::Params& p, Eps eps_of, int steps, double dt) {
  constexpr int NS = DampedEI::NSTATE;
  std::vector<double> C(NS, 0.0), T(NS, 0.0);
  PointRun r;
  for (int n = 1; n <= steps; ++n) {
    double eps[6], sig[6], D[6][6];
    eps_of(n * dt, eps);
    StepContext st;
    st.t = n * dt;
    st.dT = dt;
    st.dynamic = 1;
    DampedEI::update(st, p, {C.data(), 1}, {T.data(), 1}, eps, sig, D);
    std::array<double, 6> s6;
    std::array<double, 36> d36;
    for (int a = 0; a < 6; ++a) {
      s6[a] = sig[a];
      for (int c = 0; c < 6; ++c) d36[a * 6 + c] = D[a][c];
    }
    r.sig.push_back(s6);
    r.D.push_back(d36);
    std::swap(C, T);
  }
  return r;
}

DampedEI::Params point_params(double E, double nu, const UniformDampingFilters& fs, double zs, bool split,
                              const UniformDampingFilters& fv = {}, double zv = 0.0) {
  DampedEI::Params p{};
  p.mat.E = E;
  p.mat.v = nu;
  p.mat.rho = 2.0;
  p.fl = fs;
  p.eta = uniform_damping_eta(zs);
  p.split = split;
  p.flv = fv;
  p.etav = uniform_damping_eta(zv);
  return p;
}

// The loss tangent of the response sig(t) to eps(t) = A sin(w t): the last `cycles` periods fitted to
// a sin + b cos + c by least squares, tan(delta) = b / a.
double loss_tangent(const std::vector<double>& t, const std::vector<double>& y, double w, double t0) {
  double S[3][3] = {}, R[3] = {};
  for (std::size_t k = 0; k < t.size(); ++k) {
    if (t[k] < t0) continue;
    const double f[3] = {std::sin(w * t[k]), std::cos(w * t[k]), 1.0};
    for (int i = 0; i < 3; ++i) {
      R[i] += f[i] * y[k];
      for (int j = 0; j < 3; ++j) S[i][j] += f[i] * f[j];
    }
  }
  // 3 x 3 solve (Cramer)
  auto det = [](double M[3][3]) {
    return M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0]) +
           M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
  };
  const double d = det(S);
  double x[3];
  for (int c = 0; c < 3; ++c) {
    double M[3][3];
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) M[i][j] = j == c ? R[i] : S[i][j];
    x[c] = det(M) / d;
  }
  return x[1] / x[0];
}

}  // namespace

TEST(UniformDampedGroups, EqualGroupRatiosGiveTheUnsplitDamping) {
  const auto fl = femorax_fit(0.05);
  const auto p1 = point_params(2.0e5, 0.3, fl, 0.05, false);
  const auto p2 = point_params(2.0e5, 0.3, fl, 0.05, true, fl, 0.05);
  const auto eps_of = [](double t, double* e) {
    for (int a = 0; a < 6; ++a) e[a] = 1e-4 * std::sin(2.0 * kPi * (0.7 + 0.9 * a) * t + a);
  };
  const auto r1 = run_point(p1, eps_of, 600, 2e-3), r2 = run_point(p2, eps_of, 600, 2e-3);
  double smax = 0.0, ds = 0.0, dD = 0.0, Dmax = 0.0;
  for (std::size_t n = 0; n < r1.sig.size(); ++n) {
    for (int a = 0; a < 6; ++a) {
      smax = std::max(smax, std::abs(r1.sig[n][a]));
      ds = std::max(ds, std::abs(r1.sig[n][a] - r2.sig[n][a]));
    }
    for (int k = 0; k < 36; ++k) {
      Dmax = std::max(Dmax, std::abs(r1.D[n][k]));
      dD = std::max(dD, std::abs(r1.D[n][k] - r2.D[n][k]));
    }
  }
  std::printf("[groups] equal ratios: stress within %.2e of its peak, tangent within %.2e\n", ds / smax, dD / Dmax);
  EXPECT_LT(ds, 1e-12 * smax);
  EXPECT_LT(dD, 1e-12 * Dmax);
}

TEST(UniformDampedGroups, EachGroupActsOnItsOwnPartOfTheStress) {
  const auto fs = femorax_fit(0.05), fv = femorax_fit(0.01);
  const auto split = point_params(2.0e5, 0.3, fs, 0.05, true, fv, 0.01);
  const auto shear_only = point_params(2.0e5, 0.3, fs, 0.05, false);
  const auto volume_only = point_params(2.0e5, 0.3, fv, 0.01, false);
  // a deviatoric path (no volume change) sees only the shear group's damping, a volumetric one only the volume group's
  const auto dev = [](double t, double* e) {
    const double s = 1e-4 * std::sin(2.0 * kPi * 2.0 * t);
    e[0] = s; e[1] = -s; e[2] = 0.0; e[3] = 0.5 * s; e[4] = 0.3 * s; e[5] = -0.2 * s;
  };
  const auto vol = [](double t, double* e) {
    const double s = 1e-4 * std::sin(2.0 * kPi * 2.0 * t);
    e[0] = e[1] = e[2] = s; e[3] = e[4] = e[5] = 0.0;
  };
  for (const auto& [name, path, ref] : {std::tuple{"deviatoric", 0, &shear_only}, std::tuple{"volumetric", 1, &volume_only}}) {
    const auto ra = path == 0 ? run_point(split, dev, 800, 1e-3) : run_point(split, vol, 800, 1e-3);
    const auto rb = path == 0 ? run_point(*ref, dev, 800, 1e-3) : run_point(*ref, vol, 800, 1e-3);
    double smax = 0.0, ds = 0.0;
    for (std::size_t n = 0; n < ra.sig.size(); ++n)
      for (int a = 0; a < 6; ++a) {
        smax = std::max(smax, std::abs(rb.sig[n][a]));
        ds = std::max(ds, std::abs(ra.sig[n][a] - rb.sig[n][a]));
      }
    std::printf("[groups] %s path: split within %.2e of the one-ratio material at that group's ratio\n", name, ds / smax);
    EXPECT_LT(ds, 1e-12 * smax) << name;
  }
}

// SW4's layer 1 (Hayward records; docs/handoff.md 2026-11-30): xi_s 2.96 %, xi_p 1.48 %. With the shear group at
// xi_s and the volume group at the ratio that gives P waves xi_p, a harmonic P-wave strain (uniaxial, the constrained
// modulus M = K + 4 G / 3) is damped at xi_p and a shear strain at xi_s; one ratio damps both at xi_s.
TEST(UniformDampedGroups, SW4sLayerOneGetsItsPAndSWaveDamping) {
  const double rho = 2.1421, vp = 669.1, vs = 353.1, xs = 0.0296, xp = 0.0148;
  const double G = rho * vs * vs, M = rho * vp * vp, K = M - 4.0 * G / 3.0;
  const double xv = (M * xp - 4.0 / 3.0 * G * xs) / K;  // the volume group's ratio
  const double E = 9.0 * K * G / (3.0 * K + G), nu = (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G));
  const auto fs = femorax_fit(xs), fv = femorax_fit(xv);
  const auto split = point_params(E, nu, fs, xs, true, fv, xv);
  const auto one = point_params(E, nu, fs, xs, false);
  std::printf("[groups] layer 1: xi_s %.4f, xi_p %.4f -> volume ratio %.5f\n", xs, xp, xv);
  for (const double f : {0.5, 2.0, 5.0}) {
    const double w = 2.0 * kPi * f, T = 1.0 / f, dt = T / 400.0;
    const int steps = static_cast<int>(40.0 * T / dt);
    const auto pwave = [&](double t, double* e) {
      for (int a = 0; a < 6; ++a) e[a] = 0.0;
      e[0] = 1e-4 * std::sin(w * t);
    };
    const auto swave = [&](double t, double* e) {
      for (int a = 0; a < 6; ++a) e[a] = 0.0;
      e[3] = 1e-4 * std::sin(w * t);
    };
    auto zeta = [&](const DampedEI::Params& p, auto path, int comp) {
      const auto r = run_point(p, path, steps, dt);
      std::vector<double> t, y;
      for (std::size_t n = 0; n < r.sig.size(); ++n) {
        t.push_back((n + 1) * dt);
        y.push_back(r.sig[n][comp]);
      }
      return 0.5 * loss_tangent(t, y, w, 20.0 * T);
    };
    const double zp = zeta(split, pwave, 0), zs_ = zeta(split, swave, 3), zp1 = zeta(one, pwave, 0);
    std::printf("[groups] %.1f Hz: P %.4f (target %.4f), S %.4f (target %.4f); one ratio: P %.4f\n", f, zp, xp, zs_, xs, zp1);
    EXPECT_NEAR(zp, xp, 0.07 * xp) << f;
    EXPECT_NEAR(zs_, xs, 0.07 * xs) << f;
    EXPECT_NEAR(zp1, xs, 0.07 * xs) << f;  // one ratio: P waves at the shear ratio, twice SW4's
  }
  // the stable step takes the larger group's multiplier
  EXPECT_DOUBLE_EQ(DampedEI::stability_multiplier(split), std::max(DampedEI::stability_multiplier(one),
                   DampedEI::stability_multiplier(point_params(E, nu, fv, xv, false))));
}

// The region's group ratios through the compile step and the real force kernels: equal group ratios give the
// one-ratio column (to rounding), a smaller volume ratio changes the damping force, and every kernel variant
// gives the same bits.
TEST(UniformDampedGroups, TheRegionsGroupRatiosReachTheKernels) {
  for (const auto type : {io::ElementType::StdBrick, io::ElementType::SSPbrick, io::ElementType::FourNodeTetrahedron,
                          io::ElementType::TenNodeTetrahedron}) {
    SCOPED_TRACE(io::to_string(type));
    auto with = [&](std::optional<double> rv, std::optional<double> rs) {
      auto m = damped_column(true, type);
      m.uniform[0].ratio_volume = rv;
      m.uniform[0].ratio_shear = rs;
      return compile::compile_model(m, compile::CompileOptions{});
    };
    const auto c1 = with(std::nullopt, std::nullopt), c2 = with(0.05, 0.05), c3 = with(0.01, std::nullopt);
    exec::InternalForce k1(c1, exec::GeometryCache::On), k2(c2, exec::GeometryCache::On), k3(c3, exec::GeometryCache::On);
    std::vector<double> u(static_cast<std::size_t>(k1.num_equations())), u2(u.size());
    for (std::size_t q = 0; q < u.size(); ++q) {
      u[q] = 1e-3 * std::sin(0.7 + 1.3 * static_cast<double>(q));
      u2[q] = 1.2 * u[q] + 1e-4 * std::cos(0.3 * static_cast<double>(q));
    }
    const auto def = exec::default_force_settings();
    const StepContext step{0.001, 0.001, 1};
    std::vector<double> f[3];
    exec::InternalForce* ks[3] = {&k1, &k2, &k3};
    for (int i = 0; i < 3; ++i) {
      force_at(*ks[i], u, StepContext{}, def);  // a static step: the filters take the stresses
      ks[i]->commit_state();
      f[i] = force_at(*ks[i], u2, step, def);
    }
    double scale = 0, d12 = 0, d13 = 0;
    for (std::size_t q = 0; q < f[0].size(); ++q) {
      scale = std::max(scale, std::fabs(f[0][q]));
      d12 = std::max(d12, std::fabs(f[0][q] - f[1][q]));
      d13 = std::max(d13, std::fabs(f[0][q] - f[2][q]));
    }
    std::printf("[groups] %s: equal group ratios within %.2e of the force, volume ratio 1 %% changes it by %.2e\n",
                io::to_string(type), d12 / scale, d13 / scale);
    EXPECT_LT(d12, 1e-12 * scale);
    EXPECT_GT(d13, 1e-6 * scale);
    // every tunable kernel variant of the split column: the same bits
    k3.commit_state();
    const auto variants = exec::tunable_variants(k3);
    const auto first = force_at(k3, u, step, variants[0]);
    for (const auto& s : variants) {
      SCOPED_TRACE(exec::to_string(s));
      const auto g = force_at(k3, u, step, s);
      EXPECT_EQ(std::memcmp(g.data(), first.data(), g.size() * sizeof(double)), 0);
    }
  }
}
