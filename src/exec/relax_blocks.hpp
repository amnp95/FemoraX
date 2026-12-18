#pragma once

// Dynamic relaxation's tie blocks (docs/design.md, "General gravity"). The equations coupled by the active constraint
// rows (OpenSees' exact pile tie, rigid links and diaphragms, embedded nodes) form groups; each group's block of the
// stiffness, K_B = L L^T, is relaxation's mass there instead of the density scaling's diagonal, and the other
// equations keep the diagonal d. A pile tied exactly to the soil it follows moves with that soil, and with a diagonal
// mass that group's pseudo motion set the scaling of the whole model: lambda_max 231 against 4.2 on the rotated
// two-pile bent of Femora's examples, a mass 55 times too heavy everywhere (its elastic balance 330,000 pseudo steps,
// 11,090 with the blocks).
//
// With S = sqrt(d) outside the blocks and L on them, a pseudo step is relaxation in S's coordinates:
//   f = S^-1 r,  v += (f - alpha |f| sign(v)) / scale,  u += S^-T v,
// with scale = lambda_max(S^-1 K S^-T) (1 + alpha) / 4, as the diagonal's density scaling, times a safety
// (exec/implicit_stage.cpp). Outside the blocks it is the diagonal step (the same motion, v in other units). The blocks' inverse Cholesky factors are formed on the host
// (FemoraX's own dense Cholesky) and applied on the device, one thread a block row, each row's sum in column order; on
// GPUs, for blocks of 32 equations or more on average (OpenSees' exact pile tie), a warp a row, its sum split over the
// lanes and combined in a fixed order (the explicit mass blocks' layout, exec/explicit_analysis.cpp).

#include <Kokkos_Core.hpp>
#include <cstdint>
#include <functional>
#include <vector>

#include "compile/batches.hpp"
#include "solvers/linear_solver.hpp"

namespace femorax::exec {

class RelaxBlocks {
 public:
  using Space = Kokkos::DefaultExecutionSpace;
  using Vec = Kokkos::View<double*, Space>;
  using Apply = std::function<void(const Vec&, const Vec&)>;  // y = K x over the equations
  // Groups larger than this keep the diagonal (a block's factor is dense: 3,000 equations take 72 MB).
  static constexpr int kMaxBlock = 3000;

  struct Summary {
    int blocks = 0, largest = 0;
    int too_large = 0, not_positive = 0;  // groups left on the diagonal
    int shared = 0;                       // groups with an equation another piece holds too (left on the diagonal)
    int colours = 0;                      // groups probed together share no element
    std::int64_t probes = 0;              // operator applications of the probes
    double bytes = 0.0;                   // the inverse factors on the device
  };

  // A run on several processes (docs/design.md, "General gravity: tie groups on several processes"). `shared`: each
  // local equation another piece holds too; a group with one keeps the diagonal, so a block's update never touches an
  // equation whose holders must update it alike (the cutter keeps a tie group in one piece, so this is a safeguard).
  // `max`: the processes' largest value; each process applies the operator (a collective call) as often as the
  // busiest one, with zero probes. `pieces`: the solvers' hooks, for the estimate's norms and start vector.
  struct PieceHooks {
    std::vector<std::int8_t> shared;
    std::function<double(double)> max;
    const solvers::Pieces* pieces = nullptr;
  };

  // The groups of c's active constraint rows (at least two equations, at most kMaxBlock), their blocks of K probed
  // through `apply` (the groups of a colour together, one application per column of its largest group), the
  // symmetric part of each factorized. d: K's diagonal over the equations (positive where it matters: the caller
  // checks). Replaces what an earlier call built. With `hooks` (several processes) every process takes part in the
  // same number of applications and keeps its vectors even without a block, so it can take part in the estimate and
  // update its equations by the diagonal.
  Summary build(const compile::Compiled& c, const Vec& d, const Apply& apply, const PieceHooks* hooks = nullptr);
  int count() const { return count_; }
  // Block b's equations, ascending (tests).
  std::vector<std::int32_t> equations(int b) const {
    return {heq_.begin() + hstart_[static_cast<std::size_t>(b)], heq_.begin() + hstart_[static_cast<std::size_t>(b) + 1]};
  }

  // lambda_max of S^-1 K S^-T: 50 power iterations from a fixed start, times 1.25 (the density scaling's safety),
  // with the deterministic reductions of the solvers; with `pieces`, over the whole model (the owned equations' terms,
  // the start from each equation's number in the whole model: the same estimate on any cut).
  double estimate(const Apply& apply, int lanes, const solvers::Pieces* pieces = nullptr);

  // One pseudo step (above): r the unbalanced force, v the pseudo velocity in S's coordinates, u the displacement.
  void update(const Vec& r, const Vec& v, const Vec& u, double scale, double alpha) const;

  // The lanes of a block row (tests: the GPU layout's code on a host backend, whose vector loops run in order).
  int lanes() const { return lanes_; }
  void set_lanes(int lanes) { lanes_ = lanes; }

  // out = S^-1 in and out = S^-T in (tests).
  void lower(const Vec& in, const Vec& out) const;
  void upper(const Vec& in, const Vec& out) const;

 private:
  using IVec = Kokkos::View<std::int32_t*, Space>;
  int count_ = 0;
  int lanes_ = 1;
  std::vector<std::int32_t> hstart_, heq_;
  IVec start_, eq_, row_block_;            // block b's equations eq_[start_[b] .. start_[b + 1]); each row's block
  Kokkos::View<std::int64_t*, Space> offset_;  // block b's inverse factor (row major) from linv_[offset_[b]]
  Kokkos::View<std::int8_t*, Space> in_block_;
  Vec linv_, d_, f_, w_, x_, y_;
};

}  // namespace femorax::exec
