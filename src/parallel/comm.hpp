#pragma once
// The processes of a multi-node run (docs/design.md, "Multi-node: the plan"). The only place that knows MPI: no MPI
// type appears outside src/parallel/, as no solver-library type appears outside src/solvers/. Without MPI
// (FEMORAX_ENABLE_MPI off) this is a one-process stub, so every build and test runs as before.
//
// Every reduction is deterministic for a given number of processes: each process's value is gathered in rank order and
// combined the same way on every process (not MPI_Allreduce, whose order the library chooses).

#include <cstdint>
#include <vector>

namespace femorax::parallel {

class Comm {
 public:
  // Starts and ends the processes' communication (MPI_Init / MPI_Finalize when built with MPI). femorax::Runtime calls
  // them around Kokkos; tests that need several processes too.
  static void init(int& argc, char**& argv);
  static void finalize();
  static const Comm& world();

  int rank() const { return rank_; }
  int size() const { return size_; }
  int local_rank() const { return local_rank_; }  // the rank among the processes of this node (its GPU)
  bool with_mpi() const;
  // Whether device memory may be handed to the exchange directly (CUDA-aware MPI); otherwise callers stage it.
  bool device_aware() const { return device_aware_; }

  double min(double x) const;
  double max(double x) const;
  double sum(double x) const;                 // in rank order
  std::int64_t sum(std::int64_t x) const;
  void sum(std::vector<double>& x) const;     // element by element, in rank order
  void min(std::vector<double>& x) const;     // element by element (exact in any order)
  void max(std::vector<double>& x) const;
  std::vector<double> gather_all(double x) const;  // every process's value, by rank
  // Every process's values concatenated in rank order, on the first process (empty on the others): the recorders' data,
  // each value from the one process that holds it, without a whole-model vector on every process.
  void gather_to_first(const std::vector<double>& mine, std::vector<double>& all) const;
  void gather_to_first(const std::vector<std::int64_t>& mine, std::vector<std::int64_t>& all) const;
  // Every process sends send[r] to process r and receives recv[r] from process r (recv[rank] = send[rank]), any sizes:
  // the rows of the distributed setup (node directory, elements moving to their piece). Long messages go in chunks.
  void all_to_all(const std::vector<std::vector<std::int64_t>>& send, std::vector<std::vector<std::int64_t>>& recv) const;
  void all_to_all(const std::vector<std::vector<double>>& send, std::vector<std::vector<double>>& recv) const;
  void barrier() const;
  // Ends every process with this exit code (MPI_Abort): an error seen by one process would otherwise leave the others
  // waiting in their next collective call. Without MPI: std::exit.
  [[noreturn]] void abort(int code) const;

  // Point-to-point exchange of contiguous buffers (host memory, or device memory when device_aware()): post every
  // receive and send of one exchange, then wait for all. Messages between two processes are matched by order.
  struct Message {
    int peer = 0;
    double* data = nullptr;
    std::int64_t count = 0;
  };
  void exchange(const std::vector<Message>& sends, const std::vector<Message>& receives) const;

 private:
  int rank_ = 0, size_ = 1, local_rank_ = 0;
  bool device_aware_ = false;
};

}  // namespace femorax::parallel
