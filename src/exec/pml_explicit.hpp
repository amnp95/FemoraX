#pragma once

// The PML's explicit scheme in the time loop (docs/design.md, "PML"; physics/elements/pml_3d.hpp):
// with ExplicitDifference, each step first advances the displacement equations' velocity and
// displacement (ed_predict, the stress equations skipped), then evaluates the PML elements' stress
// rows at t(n + 1/2) (phase 2) and advances each PML node's stress rate sigma and stress integral S
// with its lumped 6 x 6 block (N_a + dt/2 N_b), then evaluates every element (the PML's
// displacement rows, phase 1) and solves the displacement equations with the effective mass
// m + dt/2 (M_b + alphaM M_a) of the PML's velocity terms (ed_correct, the stress equations skipped).
//
// On the stress equations the time loop's vectors hold: u = S at t(n + 1/2), the elements' velocity
// = sigma at t(n), the acceleration = sigma' at t(n - 1/2).
//
// On several processes (docs/design.md, "PML on several processes") a layer may be cut anywhere. A border node's lumped
// blocks and velocity coefficients are the sums over its holders, and so are its stress rows in every step (an exchange of
// the shared stress equations alone), so every holder advances the same stresses, bit for bit.

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <memory>
#include <vector>

#include "compile/batches.hpp"
#include "exec/force_settings.hpp"
#include "exec/internal_force.hpp"
#include "exec/pieces.hpp"
#include "parallel/comm.hpp"

namespace femorax::exec {

// The active PML elements of the compiled model, marked per batch as InternalForce::add_element_subset takes them
// (all zero: none).
std::vector<std::vector<std::uint8_t>> active_pml_elements(const compile::Compiled& c, const InternalForce& force);

class PmlExplicit {
 public:
  using Space = Kokkos::DefaultExecutionSpace;
  using Vec = Kokkos::View<double*, Space>;
  using CVec = Kokkos::View<std::int8_t*, Space>;

  // The active PML batches of the compiled model (none: active() is false and nothing changes). On several processes, with
  // `comm` and the exchange of the shared equations, c is this process's piece and active() is the whole model's answer: the
  // constructor and stress_step are then called by every process.
  PmlExplicit(const compile::Compiled& c, InternalForce& force, const parallel::Comm* comm = nullptr,
              const PieceExchange* exchange = nullptr);
  bool active() const { return active_; }
  std::int64_t nodes() const { return static_cast<std::int64_t>(node_eq_.size() / 6); }

  // For a step dt: the displacement equations' effective mass (from the lumped mass m) and the
  // stress nodes' inverse blocks. Cheap (host, a few doubles per PML node); called when dt changes.
  void set_dt(double dt, const Vec& m);
  const Vec& mass() const { return m_eff_; }
  // 1 for the stress equations (ed_predict skips them), and with `in_block` the equations ed_correct skips.
  const CVec& stress_equations() const { return stress_eq_; }
  CVec correct_skip(const CVec& in_block) const;

  // Phase 2: the PML elements' stress rows at the step context's time with step dt, then sigma and
  // S advanced on every PML node: sigma' = -(N_a + dt/2 N_b)^-1 f_S, sigma += dt sigma', S += dt sigma
  // (sigma also into the recorded velocity v_rec, which the next stage starts from).
  void stress_step(InternalForce& force, const ForceSettings& s, const Vec& u, const Vec& vh, const Vec& a,
                   const Vec& v_rec, double dt) const;

 private:
  bool active_ = false;
  std::int64_t neq_ = 0;
  int subset_ = -1;
  // Per PML node: its 6 stress equations (-1 fixed) and the summed lumped compliance blocks of its
  // elements, W_a C and W_b C (C's three distinct entries: normal diagonal, normal off-diagonal, shear).
  std::vector<std::int32_t> node_eq_;
  std::vector<double> wa_, wb_;  // [3 per node]
  // Per equation: the PML's lumped velocity coefficient rho (W_b + alphaM W_a) on its displacement DOFs.
  std::vector<double> cuu_;
  Kokkos::View<std::int32_t*, Space> d_node_eq_;
  Vec d_cuu_;
  Vec d_inv_;  // [36 per node], (N_a + dt/2 N_b)^-1 on the free stress equations
  Vec m_eff_;
  CVec stress_eq_;
  std::unique_ptr<PieceExchange> stress_exchange_;  // the shared stress equations; null on one process
};

}  // namespace femorax::exec
