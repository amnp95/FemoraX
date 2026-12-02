// The processes' reductions and exchange (src/parallel/comm.hpp), run with several MPI processes by ctest
// (parallel.comm_mpi_*). Exits 1 on the first failure, naming it.
#include <cmath>
#include <cstdio>
#include <vector>

#include "parallel/comm.hpp"

namespace {
int failures = 0;
void check(bool ok, const char* what, int rank) {
  if (!ok) {
    std::fprintf(stderr, "rank %d: %s\n", rank, what);
    ++failures;
  }
}
}  // namespace

int main(int argc, char** argv) {
  using femorax::parallel::Comm;
  Comm::init(argc, argv);
  const Comm& c = Comm::world();
  const int r = c.rank(), n = c.size();
  check(c.with_mpi(), "built with MPI", r);
  check(n >= 2, "at least two processes", r);
  // Reductions: the same value on every process; the sum in rank order.
  const double x = 1.0 / (r + 3.0);
  double expect = 0.0;
  for (int k = 0; k < n; ++k) expect += 1.0 / (k + 3.0);
  check(c.sum(x) == expect, "sum in rank order", r);
  check(c.min(x) == 1.0 / (n + 2.0), "min", r);
  check(c.max(x) == 1.0 / 3.0, "max", r);
  check(c.sum(static_cast<std::int64_t>(r + 1)) == static_cast<std::int64_t>(n) * (n + 1) / 2, "integer sum", r);
  std::vector<double> v = {static_cast<double>(r), 1.0};
  c.sum(v);
  check(v[0] == n * (n - 1) / 2.0 && v[1] == n, "vector sum", r);
  const auto all = c.gather_all(static_cast<double>(10 * r));
  for (int k = 0; k < n; ++k) check(all[static_cast<std::size_t>(k)] == 10.0 * k, "gather by rank", r);
  // A ring: each process sends its block to the next and receives the previous one's.
  std::vector<double> out(5), in(5, -1.0);
  for (int i = 0; i < 5; ++i) out[static_cast<std::size_t>(i)] = 100.0 * r + i;
  c.exchange({{(r + 1) % n, out.data(), 5}}, {{(r + n - 1) % n, in.data(), 5}});
  const int prev = (r + n - 1) % n;
  for (int i = 0; i < 5; ++i) check(in[static_cast<std::size_t>(i)] == 100.0 * prev + i, "ring exchange", r);
  c.barrier();
  if (r == 0 && failures == 0) std::printf("parallel.comm: %d processes, every check passed\n", n);
  Comm::finalize();
  return failures == 0 ? 0 : 1;
}
