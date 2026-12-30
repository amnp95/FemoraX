#include "engine/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>

#include "engine/adding.hpp"
#include "engine/green.hpp"

namespace fwaves {
namespace {

double free_bytes() {
#ifdef KOKKOS_ENABLE_CUDA
  size_t free = 0, total = 0;
  cudaMemGetInfo(&free, &total);
  return double(free);
#else
  std::ifstream info("/proc/meminfo");
  std::string name, unit;
  for (double v; info >> name >> v >> unit;)
    if (name == "MemAvailable:") return std::min(64e9, 1024 * v);  // more than that does not make it faster
  return 8e9;
#endif
}

// Chooses the next part: these frequencies and as many source depths as belong together (similar distance tables) and fit.
class Parts {
 public:
  Parts(const Job& job, const Plan& plan, double budget) : plan_(plan), budget_(budget) {
    // The table is sampled four times per shortest wave; near a source the field changes over the distance itself, which
    // the steps in asinh(r / h) follow (docs/method.md, "The distance table").
    per_radian_ = 4.0 / (2 * kPi);
    near_ = 12.0 * per_radian_ * std::log(1.0 / job.accuracy) / std::log(1e4);
  }

  Part next(int first, int n, int depth0) const {
    const int nis = int(plan_.source_depth.size()), nir = int(plan_.receiver_depth.size());
    Part best{};
    double alone = 0;  // nodes of the depths when each has a table of its own
    for (int d = depth0; d < nis; ++d) {
      const Part own = part(first, n, d, 1), all = part(first, n, depth0, d - depth0 + 1);
      alone += own.coarse;
      const double bytes = Green::bytes(all, nir, plan_.receiver_depth.back() > plan_.source_depth[depth0]);
      if (d > depth0 && (bytes > budget_ || (all.depths > 4 && double(all.coarse) * all.depths > 1.3 * alone))) break;
      best = all;
      if (bytes > 1.5 * budget_) throw std::runtime_error("the run does not fit into the memory: a lower frequency, fewer receiver depths or a shorter distance would help");
    }
    return best;
  }

 private:
  Part part(int first, int n, int depth0, int depths) const {
    const int nir = int(plan_.receiver_depth.size()), nis = int(plan_.source_depth.size());
    Part p{};
    p.first = first, p.n = n, p.depth0 = depth0, p.depths = depths;
    double band = 0, cut = 0;
    p.h = 1e300;
    for (int s = depth0; s < depth0 + depths; ++s) {
      for (int r = 0; r < nir; ++r)
        p.h = std::min(p.h, std::max(std::fabs(plan_.source_depth[s] - plan_.receiver_depth[r]), plan_.closest[size_t(s) * nir + r] / 8));
      for (int i = first; i < first + n; i += std::max(1, n - 1)) {  // both grow with the frequency
        band = std::max(band, plan_.far[size_t(i) * nis + s]);
        const double* c = &plan_.cut[plan_.at(i, s, 0)];
        cut = std::max(cut, *std::max_element(c, c + nir));
      }
    }
    p.a = band * per_radian_, p.b = near_;
    const double s0 = std::floor(p.place(plan_.rmin)) - 3, s1 = std::ceil(p.place(plan_.rmax)) + 3;  // three coarse steps to spare for the spline's ends
    p.s0 = s0 - (kTaps / 2 - 1);
    p.fine = int(s1 - s0) * kFiner + 1;
    p.coarse = int(s1 - s0) + kTaps;
    p.steps = plan_.steps(first + n - 1);
    p.wavenumbers = std::ceil(p.steps.number(cut));
    return p;
  }

  const Plan& plan_;
  double budget_, per_radian_, near_;
};

// Back to time for receivers [start, start + nr), a block after the other: displacement, velocity, acceleration.
void to_time(const Job& job, const Plan& plan, const MatMul& product, const V2<double>& spectra, int start, int nr, const Sink& sink, Report& report) {
  Clock clock;
  const int nf = plan.frequencies, nt = int(std::floor(job.duration / job.dt + 1e-6)) + 1;
  const int block = std::max(1, std::min(nr, int(1.5e9 / (24.0 * nt))));
  // North, east, down to the axes of the results.
  Kokkos::Array<double, 9> axes;
  for (int a = 0; a < 9; ++a) axes[a] = job.opensees && a > 5 ? -job.axes[a] : job.axes[a];
  Kokkos::parallel_for("axes", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, 2L * nf * nr), KOKKOS_LAMBDA(long t) {
    const long i = t % (2 * nf), j = 3 * (t / (2 * nf));
    const double u[3] = {spectra(i, j), spectra(i, j + 1), spectra(i, j + 2)};
    for (int a = 0; a < 3; ++a) spectra(i, j + a) = axes[3 * a] * u[0] + axes[3 * a + 1] * u[1] + axes[3 * a + 2] * u[2];
  });
  V2<double> back[3];
  const auto filter = to_device(plan.fade, "filter");
  const double period = plan.period, sigma = plan.sigma, dt = job.dt;
  for (int field = 0; field < 3; ++field) {
    if (field == 1 && !job.velocity) continue;
    V2<double> C(Kokkos::view_alloc("to time", Kokkos::WithoutInitializing), nt, 2 * nf);
    Kokkos::parallel_for("to time", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>({0, 0}, {nt, nf}), KOKKOS_LAMBDA(int m, int i) {
      const double f = i / period, t = m * dt;
      // The angle from whole numbers of turns, so that long records keep their accuracy.
      const double turns = double(i) * (t / period), a = 2 * kPi * (turns - ::floor(turns));
      Cplx v = (i ? 2.0 : 1.0) / period * filter(i) * ::exp(sigma * t) * Cplx{::cos(a), ::sin(a)};
      const Cplx iw{sigma, 2 * kPi * f};
      for (int q = 0; q < field; ++q) v = v * iw;
      C(m, i) = v.re;
      C(m, i + nf) = -v.im;
    });
    back[field] = C;
  }
  V2<double> H(Kokkos::view_alloc("motion", Kokkos::WithoutInitializing), nt, 3 * size_t(block));
  V2<float> F(Kokkos::view_alloc("motion, single", Kokkos::WithoutInitializing), nt, 3 * size_t(block));
  auto host = Kokkos::create_mirror_view(F);
  for (int first = 0; first < nr; first += block) {
    const int count = std::min(block, nr - first);
    for (int field = 0; field < 3; ++field) {
      if (field == 1 && !job.velocity) continue;
      Kokkos::deep_copy(H, 0.0);
      product.add(nt, 3L * count, 2 * nf, back[field].data(), back[field].stride(1), spectra.data() + 3 * size_t(first) * spectra.stride(1), spectra.stride(1), H.data(), H.stride(1));
      // A block starts from rest. The sum over the frequencies leaves a few parts in ten thousand of the final displacement
      // before the first wave, and a local model would feel them as a blow.
      const double rest = field == 0 && !job.internal.empty() ? 1.0 : 0.0;
      Kokkos::parallel_for("single", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, 3L * count * nt), KOKKOS_LAMBDA(long t) { F(t % nt, t / nt) = float(H(t % nt, t / nt) - rest * H(0, t / nt)); });
      Kokkos::deep_copy(host, F);
      report.seconds_time += clock.lap();
      sink(field, start + first, count, nt, host.data());
      report.seconds_file += clock.lap();
    }
  }
}

}  // namespace

Report simulate(const Job& job, const Plan& plan, int begin, int end, const Sink& sink, bool progress) {
  Report report;
  Clock total, clock;
  const MatMul product;
  const int nf = plan.frequencies, nis = int(plan.source_depth.size()), nir = int(plan.receiver_depth.size()), lanes = kDevice ? kLanes : kLanes / 2;
  Sources sources(job, plan);
  Green green(job, plan, product);
  // The spectra of all receivers may not fit: then a group of receivers after the other, each with the tables made anew.
  const double budget = 0.8 * free_bytes(), each = 48.0 * nf;  // bytes of a receiver's spectra
  const int groups = std::max(1, int(std::ceil(each * (end - begin) / (0.5 * budget)))), group = (end - begin + groups - 1) / groups;
  const Parts parts(job, plan, budget - each * group);
  // All parts beforehand: groups of frequencies, each with its groups of source depths.
  std::vector<Part> all;
  for (int first = 0, n = 0; first < nf; first += n) {
    n = std::min(first < Plan::kSlow ? Plan::kSlow : lanes, nf - first);
    for (int d = 0; d < nis; d += all.back().depths) all.push_back(parts.next(first, n, d));
  }
  green.reserve(all);
  Kokkos::Timer since;
  for (int start = begin, count = 0; start < end; start += count) {
    count = std::min(group, end - start);
    const V2<double> spectra("spectra", 2 * nf, 3 * size_t(count));
    const Receivers receivers(job, plan, start, count);
    for (const Part& p : all) {
      clock.lap();
      if (p.depth0 == 0) sources.spectra(job, plan, product, p.first, p.n);
      report.seconds_adding += clock.lap();
      const Table<float>& table = green.table(p);
      clock.lap();
      add_sources(p, sources, receivers, table, spectra);
      report.seconds_adding += clock.lap();
      ++report.parts;
      report.distances = std::max(report.distances, p.fine);
      report.bytes = std::max(report.bytes, Green::bytes(p, nir, green.below(p)) + each * count);
      const int done = p.depth0 + p.depths == nis ? p.first + p.n : p.first;
      if (progress && (since.seconds() > 2 || done == nf)) std::printf("  points %d of %d, frequencies %d of %d\n", start + count - begin, end - begin, done, nf), std::fflush(stdout), since.reset();
    }
    to_time(job, plan, product, spectra, start, count, sink, report);
  }
  report.seconds_waves = green.seconds_waves, report.seconds_products = green.seconds_products, report.wavenumbers = green.wavenumbers;
  report.seconds_total = total.lap();
  return report;
}

}  // namespace fwaves
