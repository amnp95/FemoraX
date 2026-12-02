#pragma once
// The pieces of a multi-node run (docs/design.md, "Multi-node: the plan"): this process's exchange of shared equations
// with the neighbouring pieces, and the whole model's vectors for the recorders.
//
// Every piece holding a shared equation adds the values of all its holders in piece order (its own included), so the
// holders get the same bits and update the equation the same way: no values are sent back after the update.

#include <cstdint>
#include <vector>

#include <Kokkos_Core.hpp>

#include "compile/batches.hpp"
#include "parallel/comm.hpp"

namespace femorax::exec {

class PieceExchange {
 public:
  using Space = Kokkos::DefaultExecutionSpace;
  using Vec = Kokkos::View<double*, Space>;
  using IVec = Kokkos::View<std::int32_t*, Space>;

  PieceExchange(const parallel::Comm& comm, const compile::Subdomain& sd, std::int32_t local_equations);

  // Each shared equation's value replaced by the sum of every holder's value, in piece order: a device vector of at
  // least the local equations (force, mass), or a host one.
  void sum(const Vec& x);
  void sum(std::vector<double>& x) const;
  // The whole model's vector (its equations, then its slots) from every piece's owned equations and slots, on the first
  // process (the recorders' writer; the others' `global` is left as it is): `local` spans the local equations and, when
  // it is longer, the local slots.
  void gather_global(const Vec& local, const Vec& global);
  std::int64_t global_size() const { return global_size_; }
  std::int64_t shared_equations() const { return static_cast<std::int64_t>(host_comb_eq_.size()); }

 private:
  const parallel::Comm& comm_;
  std::vector<int> peer_;                       // neighbouring pieces (their ranks)
  std::vector<std::int64_t> offset_;            // [peer + 1]: each peer's part of the concatenated buffers
  std::vector<std::int32_t> host_send_idx_;     // concatenated shared lists (local equations)
  std::vector<std::int32_t> host_comb_eq_;      // the shared local equations
  std::vector<std::int32_t> host_comb_start_;   // [shared + 1]
  std::vector<std::int64_t> host_comb_src_;     // -1: this piece's own value, else the concatenated receive index
  IVec send_idx_, comb_eq_, comb_start_;
  Kokkos::View<std::int64_t*, Space> comb_src_;
  Vec send_buf_, recv_buf_;
  Vec::host_mirror_type host_send_, host_recv_;
  // Recorders: owned equations and local slots with their global positions.
  std::int32_t local_equations_ = 0;
  std::vector<std::int32_t> owned_local_, slot_global_;
  std::int64_t global_equations_ = 0, global_size_ = 0;
  std::vector<std::int64_t> first_positions_;  // the first process: every piece's owned positions, in rank order
  std::vector<double> mine_, first_values_, host_global_;
  void exchange_buffers();
};

}  // namespace femorax::exec
