#include "modes.hpp"

#include <cmath>
#include <cstdio>
#include <limits>
#include <numbers>
#include <stdexcept>

#include "compile/batches.hpp"
#include "modal_matrices.hpp"

namespace femorax::app {
namespace {

// Reconstruct constrained nodal motion (including diaphragm rotations) from
// the independent equations. Fixed components are zero.
double component(const compile::DofNumbering& dofs, int q, Eigen::Ref<const Eigen::VectorXd> shape) {
  if (q < 0) return 0.0;
  if (q < dofs.num_equations) return shape[q];
  const int row = q - dofs.num_equations;
  double value = 0.0;
  for (auto j = dofs.con_start[row]; j < dofs.con_start[row + 1]; ++j)
    value += dofs.con_weight[j] * shape[dofs.con_eq[j]];
  return value;
}

}  // namespace

void print_modes(const io::Model& model, int count) {
  const auto c = compile::compile_model(model, compile::CompileOptions{});
  const auto& dofs = c.dofs;
  const int n = dofs.num_equations;
  if (n > 2000) throw std::runtime_error("dense modal analysis supports at most 2000 free equations");
  if (count > n) throw std::runtime_error("requested more modes than free equations");

  exec::InternalForce force(c, exec::GeometryCache::Auto);
  Eigen::MatrixXd K, M;
  modal_matrices(force, static_cast<std::size_t>(n), K, M);
  if (!K.allFinite() || !M.allFinite() || !K.isApprox(K.transpose(), 1e-10) || !M.isApprox(M.transpose(), 1e-10))
    throw std::runtime_error("modal analysis requires finite symmetric stiffness and mass matrices");
  K = 0.5 * (K + K.transpose()).eval();
  M = 0.5 * (M + M.transpose()).eval();
  if (Eigen::LLT<Eigen::MatrixXd>(K).info() != Eigen::Success)
    throw std::runtime_error("modal analysis requires positive definite stiffness; check supports");

  // Invert the pencil so rotational DOFs with zero mass are allowed.
  const Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> es(M, K);
  if (es.info() != Eigen::Success || !es.eigenvalues().allFinite() || !es.eigenvectors().allFinite())
    throw std::runtime_error("modal eigensolve failed");
  const auto& mu = es.eigenvalues();
  const double tol = n * std::numeric_limits<double>::epsilon() * mu.cwiseAbs().maxCoeff();
  if (mu[0] < -tol || mu[n - count] <= tol)
    throw std::runtime_error("invalid mass or too few finite modes for requested count");

  std::printf("{\"node_tags\":[");
  for (int i = 0; i < dofs.num_nodes(); ++i)
    std::printf("%s%lld", i ? "," : "", static_cast<long long>(dofs.node_tag[i]));
  std::printf("],\"frequencies\":[");
  for (int k = 0; k < count; ++k)
    std::printf("%s%.17g", k ? "," : "", 1.0 / (2.0 * std::numbers::pi * std::sqrt(mu[n - 1 - k])));
  std::printf("],\"eigenvectors\":[");
  for (int k = 0; k < count; ++k) {
    const auto shape = es.eigenvectors().col(n - 1 - k);
    std::printf("%s[", k ? "," : "");
    for (int i = 0; i < dofs.num_nodes(); ++i) {
      std::printf("%s[", i ? "," : "");
      for (int d = 0; d < dofs.ndf[i]; ++d)
        std::printf("%s%.17g", d ? "," : "", component(dofs, dofs.equation(i, d), shape));
      std::printf("]");
    }
    std::printf("]");
  }
  std::puts("]}");
}

}  // namespace femorax::app
