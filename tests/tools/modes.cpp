// femorax_test_modes: a test tool, not part of FemoraX (docs/design.md, "Modes against
// OpenSees"). Reads a model file, forms K (the tangent at the undeformed state) and M (T^T M T
// with every constraint) column by column from the matrix-free operator, and prints the lowest
// eigenvalues omega^2 of K phi = omega^2 M phi (Eigen, dense: small models only), one per line,
// for comparison with OpenSees' `eigen`; with node tags, then one line per mode with the shape's
// six components at each of those nodes (0 for a DOF without an equation), as OpenSees'
// nodeEigenvector, up to the mode's scale. FemoraX itself has no eigen solver.
//
//   femorax_test_modes model.femorax.h5 <number of modes> [node tag ...]
#include <algorithm>
#include <cstdio>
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
  for (int a = 3; a < argc; ++a) tags.push_back(std::atoi(argv[a]));
  const Kokkos::ScopeGuard guard;
  const femorax::io::Model m = femorax::io::read_model(argv[1]);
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
