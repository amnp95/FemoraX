#pragma once

#include <Eigen/Dense>
#include <Kokkos_Core.hpp>

#include "exec/internal_force.hpp"

namespace femorax::app {

// Small-model modal analysis only. Probe the same constrained operators used by
// the implicit solver, one basis vector at a time, at zero displacement.
inline void modal_matrices(exec::InternalForce& force, std::size_t n, Eigen::MatrixXd& K, Eigen::MatrixXd& M) {
  const femorax::exec::Vec x("x", n), y("y", n), u0("u0", n);
  // A model with history state applies its operator from stored tangents: one state
  // determination at the undeformed state.
  femorax::exec::OperatorSettings settings;
  settings.tangent = femorax::exec::TangentSource::Stored;
  force.enable_stored_tangents();
  force.store_tangents(u0, settings);
  const auto N = static_cast<Eigen::Index>(n);
  K.resize(N, N);
  M.resize(N, N);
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
}

}  // namespace femorax::app
