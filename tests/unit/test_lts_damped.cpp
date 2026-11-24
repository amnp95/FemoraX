// Local time stepping with mass damping, host reference (compile/local_time_stepping.hpp,
// lts_step_damped: Grote & Mitkova's LTS-LFCN2(p), arXiv:1205.0654, section 3.3), on the 1D test
// of test_local_time_stepping.cpp (the wave equation on (0, 1), c = 1, Dirichlet ends, P1 with
// mass lumping, a coarse mesh on (0, 0.9) and a fine one on [0.9, 1) with h_f = h_c / p), with
// the damping u'' + sigma u' + A u = 0 (Rayleigh's alphaM):
//   - p = 1 is the leapfrog / Crank-Nicolson scheme (FemoraX's CentralDifference with alphaM);
//   - sigma = 0 is the unstabilized leapfrog LTS (lts_step with nu = 0);
//   - second order in the step against a small-step reference on the same mesh;
//   - the energy decays; with p = 1 it never grows from one step to the next;
//   - stability: the spectral radius of the one-step map over a sweep of the step, for several
//     sigma. Reported (docs/design.md, "Local time stepping", step 4): where the first unstable
//     step is, since the published scheme is built on the unstabilized LTS.

#include "compile/local_time_stepping.hpp"

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

using femorax::compile::lts_coefficients;
using femorax::compile::lts_step;
using femorax::compile::lts_step_damped;

struct Mesh1D {
  std::vector<double> x, h, m;
  std::vector<std::uint8_t> fine;
  std::size_t size() const { return x.size(); }
  void apply(const std::vector<double>& u, std::vector<double>& y) const {
    const std::size_t n = x.size();
    y.assign(n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
      const double left = i > 0 ? u[i - 1] : 0.0, right = i + 1 < n ? u[i + 1] : 0.0;
      y[i] = ((u[i] - left) / h[i] + (u[i] - right) / h[i + 1]) / m[i];
    }
  }
};

Mesh1D mesh(double hc, int p) {
  const int nc = static_cast<int>(std::lround(0.9 / hc)), nf = static_cast<int>(std::lround(0.1 / (hc / p)));
  std::vector<double> nodes;
  for (int i = 0; i <= nc; ++i) nodes.push_back(0.9 * i / nc);
  for (int i = 1; i <= nf; ++i) nodes.push_back(0.9 + 0.1 * i / nf);
  Mesh1D g;
  for (std::size_t e = 0; e + 1 < nodes.size(); ++e) g.h.push_back(nodes[e + 1] - nodes[e]);
  for (std::size_t i = 1; i + 1 < nodes.size(); ++i) {
    g.x.push_back(nodes[i]);
    g.m.push_back(0.5 * (g.h[i - 1] + g.h[i]));
    g.fine.push_back(nodes[i] >= 0.9 - 1e-12 ? 1 : 0);
  }
  return g;
}

using Vec = std::vector<double>;

Vec damped_step(const Mesh1D& g, int p, double dt, double sigma, const Vec& u_prev, const Vec& u) {
  Vec next;
  const Vec damp(g.size(), sigma);
  lts_step_damped(p, dt, g.fine, [&](const Vec& a, Vec& b) { g.apply(a, b); }, damp, u_prev, u, next);
  return next;
}

// The global leapfrog / Crank-Nicolson step.
Vec lfcn_step(const Mesh1D& g, double dt, double sigma, const Vec& u_prev, const Vec& u) {
  Vec a, next(g.size());
  g.apply(u, a);
  const double d = 0.5 * dt * sigma;
  for (std::size_t i = 0; i < g.size(); ++i) next[i] = (2.0 * u[i] - (1.0 - d) * u_prev[i] - dt * dt * a[i]) / (1.0 + d);
  return next;
}

double gaussian(double x) { return std::exp(-400.0 * (x - 0.5) * (x - 0.5)); }

// u_0 = a Gaussian at rest: u_{-1} = u_0 - dt^2 / 2 A u_0 (second order).
void start(const Mesh1D& g, double dt, Vec& u_prev, Vec& u) {
  u.resize(g.size());
  for (std::size_t i = 0; i < g.size(); ++i) u[i] = gaussian(g.x[i]);
  Vec a;
  g.apply(u, a);
  u_prev.resize(g.size());
  for (std::size_t i = 0; i < g.size(); ++i) u_prev[i] = u[i] - 0.5 * dt * dt * a[i];
}

double max_abs(const Vec& a) {
  double m = 0.0;
  for (const double v : a) m = std::max(m, std::fabs(v));
  return m;
}
double max_diff(const Vec& a, const Vec& b) {
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

TEST(LtsDamped, OneLevelIsLeapfrogCrankNicolson) {
  const Mesh1D g = mesh(0.02, 1);
  const double dt = 0.9 * 0.02;
  for (const double sigma : {0.0, 0.7, 20.0}) {
    Vec up, u, rp, r;
    start(g, dt, up, u);
    rp = up;
    r = u;
    double worst = 0.0;
    for (int n = 0; n < 200; ++n) {
      Vec next = damped_step(g, 1, dt, sigma, up, u), rnext = lfcn_step(g, dt, sigma, rp, r);
      up = u;
      u = next;
      rp = r;
      r = rnext;
      worst = std::max(worst, max_diff(u, r));
    }
    std::printf("[ LTS-LFCN2 with p = 1 against leapfrog / Crank-Nicolson, sigma = %g: %.2e over 200 steps ]\n", sigma,
                worst);
    EXPECT_LE(worst, 1e-12);
  }
}

TEST(LtsDamped, WithoutDampingItIsTheUnstabilizedLeapfrogLts) {
  for (const int p : {2, 3, 5}) {
    const double hc = 0.02, dt = 0.6 * hc;
    const Mesh1D g = mesh(hc, p);
    const auto c = lts_coefficients(p, 0.0);
    Vec up, u;
    start(g, dt, up, u);
    Vec rp = up, r = u;
    double worst = 0.0;
    for (int n = 0; n < 200; ++n) {
      Vec next = damped_step(g, p, dt, 0.0, up, u), rnext;
      lts_step(c, dt, g.fine, [&](const Vec& a, Vec& b) { g.apply(a, b); }, rp, r, rnext);
      up = u;
      u = next;
      rp = r;
      r = rnext;
      worst = std::max(worst, max_diff(u, r));
    }
    std::printf("[ LTS-LFCN2 without damping against the leapfrog LTS, p = %d: %.2e over 200 steps ]\n", p, worst);
    EXPECT_LE(worst, 1e-11);
  }
}

// Second order in the step: the mesh fixed, the coarse step halved, against the global scheme at
// a step 64 times smaller than the finest one used.
TEST(LtsDamped, SecondOrderInTheStep) {
  const double hc = 0.02, sigma = 2.0, T = 0.72;
  for (const int p : {2, 4}) {
    const Mesh1D g = mesh(hc, p);
    auto run = [&](int steps, bool lts) {
      const double dt = T / steps;
      Vec up, u;
      start(g, dt, up, u);
      for (int n = 0; n < steps; ++n) {
        Vec next = lts ? damped_step(g, p, dt, sigma, up, u) : lfcn_step(g, dt, sigma, up, u);
        up = u;
        u = next;
      }
      return u;
    };
    const Vec ref = run(64 * 240, false);
    double err[3];
    const int steps[3] = {60, 120, 240};  // dt = 0.6, 0.3, 0.15 h_c
    for (int k = 0; k < 3; ++k) err[k] = max_diff(run(steps[k], true), ref);
    const double o1 = std::log2(err[0] / err[1]), o2 = std::log2(err[1] / err[2]);
    std::printf("[ LTS-LFCN2, p = %d, sigma = %g: errors %.3e %.3e %.3e at dt = 0.6, 0.3, 0.15 h_c (the solution's "
                "peak %.3f): orders %.2f %.2f ]\n",
                p, sigma, err[0], err[1], err[2], max_abs(ref), o1, o2);
    EXPECT_GT(o1, 1.7);
    EXPECT_GT(o2, 1.7);
    EXPECT_LT(o2, 2.4);
  }
}

// E = 1/2 (|(u_{n+1} - u_n) / dt|_M^2 + u_{n+1}^T K u_n)
double energy(const Mesh1D& g, double dt, const Vec& u, const Vec& un) {
  Vec a;
  g.apply(u, a);
  double e = 0.0;
  for (std::size_t i = 0; i < g.size(); ++i) {
    const double v = (un[i] - u[i]) / dt;
    e += 0.5 * g.m[i] * (v * v + un[i] * a[i]);
  }
  return e;
}

TEST(LtsDamped, TheEnergyDecays) {
  const double hc = 0.02;
  for (const int p : {1, 2, 4}) {
    const Mesh1D g = mesh(hc, p);
    const double dt = 0.6 * hc, sigma = 1.5;
    Vec up, u;
    start(g, dt, up, u);
    double e0 = 0.0, eprev = 0.0, growth = 0.0, elast = 0.0;
    for (int n = 0; n < 4000; ++n) {
      Vec next = damped_step(g, p, dt, sigma, up, u);
      const double e = energy(g, dt, u, next);
      if (n == 0) e0 = e;
      else growth = std::max(growth, (e - eprev) / e0);
      eprev = elast = e;
      up = u;
      u = next;
    }
    // Continuous decay of the energy: about exp(-sigma t) (the kinetic half is damped).
    const double t = 4000 * dt;
    std::printf("[ LTS-LFCN2, p = %d, sigma = %g: energy %.3e of the initial after t = %.0f (exp(-sigma t) = %.3e); "
                "largest growth in one step %.2e of the initial ]\n",
                p, sigma, elast / e0, t, std::exp(-sigma * t), growth);
    EXPECT_LT(elast, 1e-6 * e0);
    if (p == 1) {
      EXPECT_LE(growth, 1e-14);
    }
  }
}

// The one-step map (u_n, u_{n-1}) -> (u_{n+1}, u_n) column by column, and its spectral radius.
double spectral_radius(const Mesh1D& g, int p, double dt, double sigma) {
  const auto n = static_cast<Eigen::Index>(g.size());
  Eigen::MatrixXd G = Eigen::MatrixXd::Zero(2 * n, 2 * n);
  const Vec zero(g.size(), 0.0);
  for (Eigen::Index j = 0; j < n; ++j) {
    Vec e(g.size(), 0.0);
    e[static_cast<std::size_t>(j)] = 1.0;
    const Vec a = damped_step(g, p, dt, sigma, zero, e), b = damped_step(g, p, dt, sigma, e, zero);
    for (Eigen::Index i = 0; i < n; ++i) {
      G(i, j) = a[static_cast<std::size_t>(i)];
      G(i, n + j) = b[static_cast<std::size_t>(i)];
    }
    G(n + j, j) = 1.0;
  }
  return Eigen::EigenSolver<Eigen::MatrixXd>(G, false).eigenvalues().cwiseAbs().maxCoeff();
}

// (A small mesh and 150 samples: the unoptimized builds spend minutes in the eigenvalue solves
// otherwise.)
TEST(LtsDamped, StabilityOverASweepOfTheStep) {
  const double hc = 0.1;
  for (const int p : {2, 3}) {
    const Mesh1D g = mesh(hc, p);
    for (const double sigma : {0.0, 0.5, 5.0, 50.0}) {
      double first_unstable = -1.0, worst = 0.0, worst_at = 0.0;
      int unstable = 0;
      const int samples = 150;
      for (int k = 0; k < samples; ++k) {
        const double r = 0.40 + 0.60 * (k + 0.5) / samples;  // dt / h_c in (0.4, 1.0)
        const double rho = spectral_radius(g, p, r * hc, sigma);
        if (rho > 1.0 + 1e-9) {
          if (first_unstable < 0.0) first_unstable = r;
          ++unstable;
          if (rho > worst) {
            worst = rho;
            worst_at = r;
          }
        }
      }
      std::printf("[ LTS-LFCN2 stability, p = %d, sigma = %g: %d of %d steps in dt / h_c = 0.4-1.0 unstable; the "
                  "first at %.4f, the largest spectral radius %.6f at %.4f ]\n",
                  p, sigma, unstable, samples, first_unstable, worst, worst_at);
      // Well below the coarse limit every step is stable.
      for (const double r : {0.2, 0.3, 0.4}) EXPECT_LE(spectral_radius(g, p, r * hc, sigma), 1.0 + 1e-9) << p << " " << sigma << " " << r;
    }
  }
}

// --- FemoraX's variant: the stabilized LTS with the damping in the coarse update only
// (lts_step_outer_damping) ---

Vec outer_step(const Mesh1D& g, int p, double nu, double dt, double sigma, const Vec& u_prev, const Vec& u) {
  Vec next;
  const Vec damp(g.size(), sigma);
  femorax::compile::lts_step_outer_damping(lts_coefficients(p, nu), dt, g.fine,
                                           [&](const Vec& a, Vec& b) { g.apply(a, b); }, damp, u_prev, u, next);
  return next;
}

TEST(LtsDamped, OuterDampingIsSecondOrderAndAsAccurateAsThePublishedScheme) {
  const double hc = 0.02, T = 0.72;
  for (const double sigma : {2.0, 20.0})
    for (const int p : {2, 4}) {
      const Mesh1D g = mesh(hc, p);
      auto run = [&](int steps, int which) {
        const double dt = T / steps;
        Vec up, u;
        start(g, dt, up, u);
        for (int n = 0; n < steps; ++n) {
          Vec next = which == 0   ? lfcn_step(g, dt, sigma, up, u)
                     : which == 1 ? damped_step(g, p, dt, sigma, up, u)
                                  : outer_step(g, p, 0.01, dt, sigma, up, u);
          up = u;
          u = next;
        }
        return u;
      };
      const Vec ref = run(64 * 240, 0);
      double err[3], pub[3];
      const int steps[3] = {60, 120, 240};
      for (int k = 0; k < 3; ++k) {
        err[k] = max_diff(run(steps[k], 2), ref);
        pub[k] = max_diff(run(steps[k], 1), ref);
      }
      const double o1 = std::log2(err[0] / err[1]), o2 = std::log2(err[1] / err[2]);
      std::printf("[ outer damping, p = %d, sigma = %g: errors %.3e %.3e %.3e at dt = 0.6, 0.3, 0.15 h_c (orders %.2f "
                  "%.2f); the published scheme %.3e %.3e %.3e; the peak %.3f ]\n",
                  p, sigma, err[0], err[1], err[2], o1, o2, pub[0], pub[1], pub[2], max_abs(ref));
      EXPECT_GT(o1, 1.7);
      EXPECT_GT(o2, 1.7);
      EXPECT_LT(o2, 2.4);
      for (int k = 0; k < 3; ++k) EXPECT_LE(err[k], 1.5 * pub[k]);
    }
}

double outer_radius(const Mesh1D& g, int p, double nu, double dt, double sigma) {
  const auto n = static_cast<Eigen::Index>(g.size());
  Eigen::MatrixXd G = Eigen::MatrixXd::Zero(2 * n, 2 * n);
  const Vec zero(g.size(), 0.0);
  for (Eigen::Index j = 0; j < n; ++j) {
    Vec e(g.size(), 0.0);
    e[static_cast<std::size_t>(j)] = 1.0;
    const Vec a = outer_step(g, p, nu, dt, sigma, zero, e), b = outer_step(g, p, nu, dt, sigma, e, zero);
    for (Eigen::Index i = 0; i < n; ++i) {
      G(i, j) = a[static_cast<std::size_t>(i)];
      G(i, n + j) = b[static_cast<std::size_t>(i)];
    }
    G(n + j, j) = 1.0;
  }
  return Eigen::EigenSolver<Eigen::MatrixXd>(G, false).eigenvalues().cwiseAbs().maxCoeff();
}

// With the stabilization (nu = 0.05) no step up to 0.9 of the coarse limit is unstable, for any
// damping (125 samples on a small mesh here; 500 on h_c = 0.05 gave the same: docs/design.md); without it (nu = 0) the undamped scheme's unstable steps are there.
// nu = 0.05, the solver's value (exec::RunOptions::lts_nu): on this small mesh nu = 0.01 leaves 4 of
// the 125 steps unstable even without damping (none on h_c = 0.05).
TEST(LtsDamped, OuterDampingKeepsTheStabilizedSchemesStability) {
  const double hc = 0.1;
  for (const int p : {2, 3, 5}) {
    const Mesh1D g = mesh(hc, p);
    for (const double sigma : {0.0, 0.5, 5.0, 50.0}) {
      int unstable = 0, unstable0 = 0;
      double worst = 0.0;
      const int samples = 125;
      for (int k = 0; k < samples; ++k) {
        const double r = 0.40 + 0.50 * (k + 0.5) / samples;  // dt / h_c in (0.4, 0.9)
        const double rho = outer_radius(g, p, 0.05, r * hc, sigma);
        worst = std::max(worst, rho);
        unstable += rho > 1.0 + 1e-9;
        unstable0 += outer_radius(g, p, 0.0, r * hc, sigma) > 1.0 + 1e-9;
      }
      std::printf("[ outer damping stability, p = %d, sigma = %g, dt / h_c = 0.4-0.9: %d of %d steps unstable with "
                  "nu = 0.05 (largest spectral radius %.9f), %d without stabilization ]\n",
                  p, sigma, unstable, samples, worst, unstable0);
      EXPECT_EQ(unstable, 0);
    }
  }
}

TEST(LtsDamped, OuterDampingEnergyNeverGrows) {
  const double hc = 0.02;
  for (const int p : {2, 4}) {
    const Mesh1D g = mesh(hc, p);
    const double dt = 0.8 * hc, sigma = 1.5;
    Vec up, u;
    start(g, dt, up, u);
    double e0 = 0.0, elast = 0.0;
    for (int n = 0; n < 3000; ++n) {
      Vec next = outer_step(g, p, 0.01, dt, sigma, up, u);
      const double e = energy(g, dt, u, next);
      if (n == 0) e0 = e;
      elast = e;
      up = u;
      u = next;
    }
    const double t = 3000 * dt;
    std::printf("[ outer damping, p = %d: energy %.3e of the initial after t = %.0f (exp(-sigma t) = %.3e) ]\n", p,
                elast / e0, t, std::exp(-sigma * t));
    EXPECT_LT(elast, 1e-6 * e0);
  }
}

}  // namespace
