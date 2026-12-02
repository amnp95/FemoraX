#include "parallel/comm.hpp"

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>

#ifdef FEMORAX_HAVE_MPI
#include <mpi.h>
#if defined(OPEN_MPI) && OPEN_MPI
#include <mpi-ext.h>
#endif
#endif

namespace femorax::parallel {

namespace {
Comm& the_world() {
  static Comm c;
  return c;
}
#ifdef FEMORAX_HAVE_MPI
bool g_started_mpi = false;
#endif
}  // namespace

const Comm& Comm::world() { return the_world(); }

bool Comm::with_mpi() const {
#ifdef FEMORAX_HAVE_MPI
  return true;
#else
  return false;
#endif
}

void Comm::init(int& argc, char**& argv) {
#ifdef FEMORAX_HAVE_MPI
  int started = 0;
  MPI_Initialized(&started);
  if (!started) {
    int provided = 0;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    g_started_mpi = true;
  }
  Comm& c = the_world();
  MPI_Comm_rank(MPI_COMM_WORLD, &c.rank_);
  MPI_Comm_size(MPI_COMM_WORLD, &c.size_);
  MPI_Comm node;
  MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, c.rank_, MPI_INFO_NULL, &node);
  MPI_Comm_rank(node, &c.local_rank_);
  MPI_Comm_free(&node);
#if defined(MPIX_CUDA_AWARE_SUPPORT) && MPIX_CUDA_AWARE_SUPPORT
  c.device_aware_ = MPIX_Query_cuda_support() == 1;
#endif
  if (const char* e = std::getenv("FEMORAX_MPI_DEVICE_AWARE")) c.device_aware_ = std::string(e) == "1";
#else
  (void)argc, (void)argv;
#endif
}

void Comm::finalize() {
#ifdef FEMORAX_HAVE_MPI
  int done = 0;
  MPI_Finalized(&done);
  if (g_started_mpi && !done) MPI_Finalize();
  g_started_mpi = false;
#endif
}

std::vector<double> Comm::gather_all(double x) const {
  std::vector<double> all(static_cast<std::size_t>(size_), x);
#ifdef FEMORAX_HAVE_MPI
  if (size_ > 1) MPI_Allgather(&x, 1, MPI_DOUBLE, all.data(), 1, MPI_DOUBLE, MPI_COMM_WORLD);
#endif
  return all;
}

double Comm::min(double x) const {
  const auto all = gather_all(x);
  return *std::min_element(all.begin(), all.end());
}

double Comm::max(double x) const {
  const auto all = gather_all(x);
  return *std::max_element(all.begin(), all.end());
}

double Comm::sum(double x) const {
  const auto all = gather_all(x);
  double s = 0.0;
  for (const double v : all) s += v;  // rank order, the same on every process
  return s;
}

std::int64_t Comm::sum(std::int64_t x) const {
  std::int64_t s = x;
#ifdef FEMORAX_HAVE_MPI
  if (size_ > 1) MPI_Allreduce(&x, &s, 1, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);  // integers: any order is exact
#endif
  return s;
}

void Comm::sum(std::vector<double>& x) const {
#ifdef FEMORAX_HAVE_MPI
  if (size_ <= 1 || x.empty()) return;
  const auto n = x.size();
  std::vector<double> all(n * static_cast<std::size_t>(size_));
  MPI_Allgather(x.data(), static_cast<int>(n), MPI_DOUBLE, all.data(), static_cast<int>(n), MPI_DOUBLE, MPI_COMM_WORLD);
  for (std::size_t i = 0; i < n; ++i) {
    double s = 0.0;
    for (int r = 0; r < size_; ++r) s += all[static_cast<std::size_t>(r) * n + i];
    x[i] = s;
  }
#else
  (void)x;
#endif
}

void Comm::barrier() const {
#ifdef FEMORAX_HAVE_MPI
  if (size_ > 1) MPI_Barrier(MPI_COMM_WORLD);
#endif
}

void Comm::exchange(const std::vector<Message>& sends, const std::vector<Message>& receives) const {
#ifdef FEMORAX_HAVE_MPI
  std::vector<MPI_Request> req;
  req.reserve(sends.size() + receives.size());
  for (const auto& m : receives) {
    req.emplace_back();
    MPI_Irecv(m.data, static_cast<int>(m.count), MPI_DOUBLE, m.peer, 0, MPI_COMM_WORLD, &req.back());
  }
  for (const auto& m : sends) {
    req.emplace_back();
    MPI_Isend(m.data, static_cast<int>(m.count), MPI_DOUBLE, m.peer, 0, MPI_COMM_WORLD, &req.back());
  }
  if (!req.empty()) MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE);
#else
  if (!sends.empty() || !receives.empty()) throw std::logic_error("Comm::exchange: one process has no peer");
#endif
}

}  // namespace femorax::parallel
