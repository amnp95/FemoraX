// femorax_test_modes: a test tool, not part of FemoraX (docs/design.md, "Modes against
// OpenSees"). Reads a model file, forms K (the tangent at the undeformed state) and M (T^T M T
// with every constraint) column by column from the matrix-free operator, and prints the lowest
// eigenvalues omega^2 of K phi = omega^2 M phi (Eigen, dense: small models only), one per line,
// for comparison with OpenSees' `eigen`; with node tags, then one line per mode with the shape's
// six components at each of those nodes (0 for a DOF without an equation), as OpenSees'
// nodeEigenvector, up to the mode's scale. FemoraX itself has no eigen solver.
//
//   femorax_test_modes model.femorax.h5 <number of modes> [node tag ...]
//
// With `--decay ratio freq1 freq2 fit` after the mode count (and no node tags): the measured
// damping of each of those modes under Uniform damping. Every element is put in one Uniform
// damping region (the model's Rayleigh regions removed), the undeformed model is given a velocity
// in the mode's shape and stepped with the central difference scheme on the host, the forces from the
// production kernel with its step context and M^-1 from the dense M. One line per mode: the
// undamped frequency, the measured frequency over it, and the damping ratio from the decay of
// the modal coordinate's peaks over the target ratio.
//
//   femorax_test_modes model.femorax.h5 <number of modes> --decay 0.05 0.5 20 femorax
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <cstdlib>
#include <vector>

#include <Eigen/Dense>
#include <Kokkos_Core.hpp>

#include "compile/batches.hpp"
#include "exec/internal_force.hpp"
#include "io/model_reader.hpp"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: femorax_test_modes model.femorax.h5 <modes> [node tag ...]\n");
    return 2;
  }
  std::vector<int> tags;
  const bool decay = argc == 8 && std::strcmp(argv[3], "--decay") == 0;
  if (!decay)
    for (int a = 3; a < argc; ++a) tags.push_back(std::atoi(argv[a]));
  const Kokkos::ScopeGuard guard;
  femorax::io::Model m = femorax::io::read_model(argv[1]);
  double ratio = 0.0;
  if (decay) {
    femorax::io::UniformDampingRegion r;
    r.id = "all";
    r.ratio = ratio = std::atof(argv[4]);
    r.freq1 = std::atof(argv[5]);
    r.freq2 = std::atof(argv[6]);
    r.fit = argv[7];
    for (const auto& g : m.elements) r.elements.insert(r.elements.end(), g.tags.begin(), g.tags.end());
    m.rayleigh.clear();
    m.uniform.assign(1, r);
  }
  const int modes = std::atoi(argv[2]);
  const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
  femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
  const auto n = static_cast<std::size_t>(c.dofs.num_equations);
  if (n > 5000) {
    std::fprintf(stderr, "femorax_test_modes: %zu equations; dense matrices are for small models\n", n);
    return 2;
  }
  const femorax::exec::Vec x("x", n), y("y", n), u0("u0", n);
  // A model with history state applies its operator from stored tangents: one state
  // determination at the undeformed state.
  femorax::exec::OperatorSettings settings;
  settings.tangent = femorax::exec::TangentSource::Stored;
  force.enable_stored_tangents();
  force.store_tangents(u0, settings);
  const auto N = static_cast<Eigen::Index>(n);
  Eigen::MatrixXd K(N, N), M(N, N);
  for (int which = 0; which < 2; ++which) {
    femorax::OperatorCoefficients k;
    k.stiffness = which == 0 ? 1.0 : 0.0;
    k.mass = which == 0 ? 0.0 : 1.0;
    for (std::size_t j = 0; j < n; ++j) {
      Kokkos::deep_copy(x, 0.0);
      Kokkos::deep_copy(Kokkos::subview(x, j), 1.0);
      force.apply_operator(k, settings, u0, x, y);
      const auto col = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, y);
      for (std::size_t i = 0; i < n; ++i)
        (which == 0 ? K : M)(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = col(i);
    }
  }
  const double asym = (K - K.transpose()).cwiseAbs().maxCoeff() / K.cwiseAbs().maxCoeff();
  K = 0.5 * (K + K.transpose()).eval();
  M = 0.5 * (M + M.transpose()).eval();
  // M phi = mu K phi with K positive definite (M may have massless DOFs): omega^2 = 1 / mu.
  const Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es(M, K);
  if (es.info() != Eigen::Success) {
    std::fprintf(stderr, "femorax_test_modes: the eigen solve failed (K not positive definite?)\n");
    return 1;
  }
  std::fprintf(stderr, "femorax_test_modes: %zu equations, K asymmetry %.2e of its largest entry\n", n, asym);
  const auto& mu = es.eigenvalues();  // ascending: the largest mu are the lowest modes
  const int nm = std::min(modes, static_cast<int>(N));
  if (decay) {
    const Eigen::LLT<Eigen::MatrixXd> Minv(M);
    if (Minv.info() != Eigen::Success) {
      std::fprintf(stderr, "femorax_test_modes: M is not positive definite (a free DOF without mass)\n");
      return 1;
    }
    femorax::exec::ForceSettings fs;
    femorax::exec::parse_settings("flat_gather", fs);
    const double dt_crit = force.min_critical_dt(femorax::ExplicitScheme::CentralDifference);
    const double two_pi = 2.0 * std::acos(-1.0);
    auto evaluate = [&](femorax::exec::InternalForce& fo, const Eigen::VectorXd& u,
                        const femorax::StepContext& step) {
      auto hu = Kokkos::create_mirror_view(fo.u);
      Kokkos::deep_copy(hu, 0.0);
      for (std::size_t i = 0; i < n; ++i) hu(i) = u[static_cast<Eigen::Index>(i)];
      Kokkos::deep_copy(fo.u, hu);
      Kokkos::deep_copy(fo.v, 0.0);
      fo.step = step;
      fo.compute(fs);
      const auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, fo.f);
      Eigen::VectorXd f(N);
      for (std::size_t i = 0; i < n; ++i) f[static_cast<Eigen::Index>(i)] = hf(i);
      fo.commit_state();
      return f;
    };
    for (int k = 0; k < nm; ++k) {
      const double omega = std::sqrt(1.0 / mu[N - 1 - k]);
      Eigen::VectorXd phi = es.eigenvectors().col(N - 1 - k);
      phi *= 1.0e-4 / phi.cwiseAbs().maxCoeff();  // small: the fibers stay elastic
      const Eigen::VectorXd Mphi = M * phi;
      const double mm = phi.dot(Mphi);
      // At least 400 steps per period, below the stable step; 8 periods.
      const double dt = std::min(0.9 * dt_crit, two_pi / omega / 400.0);
      const long steps = static_cast<long>(8.0 * two_pi / omega / dt);
      femorax::exec::InternalForce fk(c, femorax::exec::GeometryCache::Auto);  // a fresh state
      // From the undeformed state at rest, with a velocity in the mode's shape. (Released from a
      // held shape instead, the stiffness correction of FemoraX's fit would take the held forces
      // as the state it started from, as it takes gravity, and the model would swing about
      // -kcorr / (1 - kcorr) of the held shape.)
      Eigen::VectorXd u = Eigen::VectorXd::Zero(N), um = -dt * omega * phi;
      evaluate(fk, u, femorax::StepContext{});
      std::vector<double> peak_t, peak_q;
      double q_prev = 0.0, q_prev2 = 0.0;
      for (long s = 0; s < steps; ++s) {
        const double t = static_cast<double>(s + 1) * dt;
        const Eigen::VectorXd f = evaluate(fk, u, femorax::StepContext{t, dt, 1});
        const Eigen::VectorXd next = 2.0 * u - um - dt * dt * Minv.solve(f);
        um = u;
        u = next;
        const double q = u.dot(Mphi) / mm;
        // a positive peak of the modal coordinate, refined by a parabola through three samples
        if (s > 1 && q_prev > q_prev2 && q_prev >= q && q_prev > 0.0) {
          const double den = q_prev2 - 2.0 * q_prev + q;
          const double xi = den != 0.0 ? 0.5 * (q_prev2 - q) / den : 0.0;
          peak_t.push_back(t + (xi - 1.0) * dt);
          peak_q.push_back(q_prev - 0.25 * (q_prev2 - q) * xi);
        }
        q_prev2 = q_prev;
        q_prev = q;
      }
      if (std::getenv("FEMORAX_MODES_DEBUG")) {
        std::fprintf(stderr, "mode %d: dt %.3e (stable %.3e), %ld steps, final q %.3e\n", k + 1, dt, dt_crit, steps, q_prev);
        for (std::size_t i = 0; i < peak_q.size(); ++i) std::fprintf(stderr, "  peak %zu: t %.5f q %.6f\n", i, peak_t[i], peak_q[i]);
      }
      if (peak_q.size() < 6) {
        std::fprintf(stderr, "femorax_test_modes: mode %d: %zu peaks only\n", k + 1, peak_q.size());
        return 1;
      }
      // Skip the first two peaks (the filters' start), then the log decrement over the rest.
      const std::size_t a = 2, b = peak_q.size() - 1;
      const double cycles = static_cast<double>(b - a);
      const double delta = std::log(peak_q[a] / peak_q[b]) / cycles;
      const double zeta = delta / std::sqrt(two_pi * two_pi + delta * delta);
      const double fd = cycles / (peak_t[b] - peak_t[a]);
      std::printf("%d %.6f %.6f %.6f %ld %.3e\n", k + 1, omega / two_pi, fd * two_pi / omega, zeta / ratio, steps, dt);
    }
    return 0;
  }
  for (int k = 0; k < nm; ++k) std::printf("%.16e\n", 1.0 / mu[N - 1 - k]);
  for (int k = 0; k < nm && !tags.empty(); ++k) {
    for (const int tag : tags) {
      const auto it = std::find(c.dofs.node_tag.begin(), c.dofs.node_tag.end(), tag);
      if (it == c.dofs.node_tag.end()) {
        std::fprintf(stderr, "femorax_test_modes: no node %d\n", tag);
        return 2;
      }
      const auto node = static_cast<std::int32_t>(it - c.dofs.node_tag.begin());
      for (int d = 0; d < 6; ++d) {
        const std::int32_t q = c.dofs.equation(node, d);
        const bool free = q >= 0 && q < c.dofs.num_equations;  // not fixed, not a constrained slot
        std::printf("%.16e ", free ? es.eigenvectors()(q, N - 1 - k) : 0.0);
      }
    }
    std::printf("\n");
  }
  return 0;
}
