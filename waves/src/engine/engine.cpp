#include "engine/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

#include "engine/matmul.hpp"
#include "physics/bessel.hpp"

namespace fwaves {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kBlock = 256;  // wavenumbers per block

using Left = Kokkos::LayoutLeft;
template <class T>
using V1 = Kokkos::View<T*, Mem>;
template <class T>
using V2 = Kokkos::View<T**, Left, Mem>;
using X6 = Kokkos::View<double******, Left, Mem>;
using T6 = Kokkos::View<float******, Left, Mem>;
using Work3 = Kokkos::View<double***, Mem>;   // (thread's iteration, value, item) in the order of the device
using Work4 = Kokkos::View<double****, Mem>;

template <class T>
V1<T> to_device(const std::vector<T>& x, const std::string& name) {
  V1<T> v(Kokkos::view_alloc(name, Kokkos::WithoutInitializing), x.size());
  Kokkos::deep_copy(v, Kokkos::View<const T*, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(x.data(), x.size()));
  return v;
}

// Reflections kept in a work array: one iteration's column of ten numbers per item.
template <class W>
struct Kept {
  const W& w;
  int it, a, b;
  KOKKOS_FUNCTION double& at(int i) const {
    if constexpr (W::rank == 3) return w(it, i, a);
    else return w(it, i, a, b);
  }
  KOKKOS_FUNCTION operator Refl() const {
    return {{{at(0), at(1)}, {at(2), at(3)}, {at(4), at(5)}, {at(6), at(7)}}, {at(8), at(9)}};
  }
  KOKKOS_FUNCTION const Kept& operator=(const Refl& r) const {
    at(0) = r.m.a.re, at(1) = r.m.a.im, at(2) = r.m.b.re, at(3) = r.m.b.im, at(4) = r.m.c.re, at(5) = r.m.c.im, at(6) = r.m.d.re, at(7) = r.m.d.im;
    at(8) = r.h.re, at(9) = r.h.im;
    return *this;
  }
  KOKKOS_FUNCTION const Kept& operator=(const Kept& o) const { return *this = Refl(o); }
};

double device_free_bytes() {
#ifdef KOKKOS_ENABLE_CUDA
  size_t free = 0, total = 0;
  cudaMemGetInfo(&free, &total);
  return double(free);
#else
  return 24e9;
#endif
}

// What all frequencies share for one receiver and one source: the place in the distance table, the interpolation weights,
// and the shares of the ten functions in the motion north (n), east (e) and down (z).
struct Shared {
  int node, depth;
  float w[4], z[4], n[6], e[6];
};

struct PairOf {
  V1<double> xs, xr;
  V1<float> mt;
  V1<int> ds;
  double sa, sb, sh, s0;
  int last;
  KOKKOS_FUNCTION Shared operator()(int j, int s) const {
    Shared p;
    const double dx = xr(2 * j) - xs(2 * s), dy = xr(2 * j + 1) - xs(2 * s + 1), r = ::sqrt(dx * dx + dy * dy);
    const float c = r > 0 ? float(dx / r) : 1.0f, d = r > 0 ? float(dy / r) : 0.0f;
    const double x = sa * r + sb * ::log1p(r * sh) - s0;
    p.node = Kokkos::min(Kokkos::max(int(x) - 1, 0), last);
    const float u = float(x - p.node);  // 1 .. 2 inside, 0 .. 1 at the near end
    const float a = u, b1 = u - 1, c1 = u - 2, d1 = u - 3;
    p.w[0] = -b1 * c1 * d1 / 6, p.w[1] = a * c1 * d1 / 2, p.w[2] = -a * b1 * d1 / 2, p.w[3] = a * b1 * c1 / 6;
    p.depth = ds(s);
    const float xx = mt(6 * s), yy = mt(6 * s + 1), zz = mt(6 * s + 2), xy = mt(6 * s + 3), xz = mt(6 * s + 4), yz = mt(6 * s + 5);
    const float S0 = 0.5f * (xx + yy), D = 0.5f * (xx - yy), c2 = c * c - d * d, s2 = 2 * c * d;
    const float S1 = xz * c + yz * d, T1 = yz * c - xz * d, S2 = D * c2 + xy * s2, T2 = xy * c2 - D * s2;
    p.z[0] = S0, p.z[1] = zz, p.z[2] = S1, p.z[3] = S2;                                                     // functions 0 1 3 7
    p.n[0] = c * S0, p.n[1] = c * zz, p.e[0] = d * S0, p.e[1] = d * zz;                                     // 4 5
    p.n[2] = 0.5f * (c * S1 - d * T1), p.n[3] = 0.5f * (c * S1 + d * T1);                                   // 2 8
    p.n[4] = 0.5f * (c * S2 - d * T2), p.n[5] = 0.5f * (c * S2 + d * T2);                                   // 6 9
    p.e[2] = 0.5f * (d * S1 + c * T1), p.e[3] = 0.5f * (d * S1 - c * T1);
    p.e[4] = 0.5f * (d * S2 + c * T2), p.e[5] = 0.5f * (d * S2 - c * T2);
    return p;
  }
};

// The work space of one iteration: its own on a device, its thread's on a host.
KOKKOS_INLINE_FUNCTION int work_slot(int i) {
#if defined(KOKKOS_ENABLE_CUDA) || defined(KOKKOS_ENABLE_HIP) || defined(KOKKOS_ENABLE_SYCL)
  return i;
#else
  (void)i;
  return Exec::impl_hardware_thread_id();
#endif
}

struct Clock {
  Kokkos::Timer t;
  double lap() {
    Kokkos::fence();
    const double s = t.seconds();
    t.reset();
    return s;
  }
};

class Engine {
 public:
  Engine(const Job& job, const Plan& plan) : job_(job), plan_(plan) {
    ns_ = job.sources(), nr_ = job.receivers(), nis_ = int(plan.source_depth.size()), nir_ = int(plan.receiver_depth.size()), nf_ = plan.frequencies;
    plane_ = to_device(plan.plane, "planes");
    material_ = to_device(job.material, "materials");
    // Sources in the order of their depth, then along the longer side of the fault: neighbours read the same table rows.
    std::vector<int> order(ns_);
    std::iota(order.begin(), order.end(), 0);
    double lo[2] = {1e300, 1e300}, hi[2] = {-1e300, -1e300};
    for (int i = 0; i < ns_; ++i)
      for (int a = 0; a < 2; ++a) lo[a] = std::min(lo[a], job.source[3 * i + a]), hi[a] = std::max(hi[a], job.source[3 * i + a]);
    const int axis = hi[0] - lo[0] >= hi[1] - lo[1] ? 0 : 1;
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
      if (plan.depth_of_source[a] != plan.depth_of_source[b]) return plan.depth_of_source[a] < plan.depth_of_source[b];
      return job.source[3 * a + axis] < job.source[3 * b + axis];
    });
    std::vector<double> xy(2 * size_t(ns_)), start(ns_);
    std::vector<float> moment(6 * size_t(ns_));
    std::vector<int> depth(ns_), row(ns_);
    unit_ = 0;
    for (double m : job.moment) unit_ = std::max(unit_, std::fabs(m));
    if (unit_ == 0) unit_ = 1;
    for (int i = 0; i < ns_; ++i) {
      const int o = order[i];
      xy[2 * i] = job.source[3 * o], xy[2 * i + 1] = job.source[3 * o + 1];
      for (int c = 0; c < 6; ++c) moment[6 * i + c] = float(job.moment[6 * o + c] / unit_);
      depth[i] = plan.depth_of_source[o], start[i] = job.source_time[o] - plan.origin, row[i] = job.rate_row[o];
    }
    source_ = to_device(xy, "source places"), moment_ = to_device(moment, "moments"), source_depth_ = to_device(depth, "source depths");
    start_ = to_device(start, "start times"), row_ = to_device(row, "curves");
    std::vector<double> r(2 * size_t(nr_));
    for (int i = 0; i < nr_; ++i) r[2 * i] = job.receiver[3 * i], r[2 * i + 1] = job.receiver[3 * i + 1];
    receiver_ = to_device(r, "receiver places"), receiver_depth_ = to_device(plan.depth_of_receiver, "receiver depths");
    rate_ = to_device(job.rate, "moment-rate curves");
    spectra_ = V2<double>("spectra", 2 * nf_, 3 * size_t(nr_));
    for (int s = 0; s < nis_ && !pairs_below_; ++s) pairs_below_ = plan.receiver_depth.back() > plan.source_depth[s];
    report_.frequencies = nf_;
  }

  Report run(const Sink& sink, bool progress) {
    Kokkos::Timer total;
    const double budget = 0.55 * device_free_bytes();
    for (int first = 0; first < nf_;) {
      const Batch b = batch(first, budget);
      waves(b);
      add(b);
      first += b.n;
      ++report_.batches;
      if (progress) std::printf("  frequencies %d of %d, %d distances, %.1f s\n", first, nf_, b.nodes, total.seconds()), std::fflush(stdout);
    }
    table_ = T6(), sums_ = X6(), waves_ = X6();
    to_time(sink);
    report_.seconds_total = total.seconds();
    return report_;
  }

  struct Batch {
    int first, n;     // frequencies
    int nodes;        // distances: node i lies where steps(r) = s0 + i, steps(r) = a r + b ln(1 + r / h)
    double a, b, h, s0;
    double steps(double r) const { return a * r + b * std::log1p(r / h); }
    int wavenumbers;  // most of any frequency and depth
  };

  Batch batch(int first, double budget) {
    Batch b{};
    b.first = first;
    // Distance steps: cubic interpolation of the fastest change within the aimed accuracy. Far away that is the shortest
    // wave, near a source the field changes over a part of the distance itself (docs/method.md, "The distance table").
    const double per_wave = std::pow(0.0234 / job_.accuracy, 0.25);
    for (int n = std::min(nf_ - first, kDevice ? 64 : 32);; n = std::max(1, n / 2)) {
      double band = 0, cut = 0;
      for (int i = first; i < first + n; ++i) {
        band = std::max(band, plan_.far[i]);
        cut = std::max(cut, *std::max_element(&plan_.cut[plan_.at(i, 0, 0)], &plan_.cut[plan_.at(i, 0, 0)] + size_t(nis_) * nir_));
      }
      b.n = n;
      b.a = band * per_wave, b.b = 7.0 * per_wave, b.h = plan_.closest;
      b.s0 = std::max(0.0, std::floor(b.steps(plan_.rmin)) - 2);
      b.nodes = std::max(4, int(std::ceil(b.steps(plan_.rmax) - b.s0)) + 3);
      b.wavenumbers = int(std::ceil(cut / plan_.dk));
      const double columns = 2.0 * n * nir_ * nis_ * kFunctions;
      const double need = columns * (b.nodes * 12.0 + kBlock * 8.0) + 80.0 * kBlock * n * (nis_ + nir_ + (pairs_below_ ? double(nis_) * nir_ : 0)) + 8.0 * kBlock * b.nodes * 4;
      if (need < budget || n == 1) {
        report_.bytes = std::max(report_.bytes, need + 16.0 * nf_ * 3 * nr_);
        report_.distances = std::max(report_.distances, b.nodes);
        if (need > 1.6 * budget) throw std::runtime_error("the run does not fit into the memory: fewer source depths, a lower frequency or a shorter distance would help");
        return b;
      }
    }
  }

  // The ten functions of distance for every pair of depths and every frequency of the batch.
  void waves(const Batch& b) {
    Clock clock;
    const int nis = nis_, nir = nir_, n = b.n, np = int(plan_.plane.size());
    using Kokkos::view_alloc, Kokkos::WithoutInitializing;
    if (sums_.extent_int(0) < b.nodes || sums_.extent_int(2) != n) sums_ = X6(), sums_ = X6(view_alloc("sums", WithoutInitializing), b.nodes, 2, n, nir, nis, kFunctions);
    if (waves_.extent_int(2) != n) waves_ = X6(), waves_ = X6(view_alloc("waves", WithoutInitializing), kBlock, 2, n, nir, nis, kFunctions);
    Kokkos::deep_copy(sums_, 0.0);
    const int threads = kDevice ? kBlock * n : Exec().concurrency();
    if (rd_.extent_int(0) < threads) {
      rd_ = Work3(view_alloc("reflections", WithoutInitializing), threads, 10, nis);
      above_ = Work3(view_alloc("receivers", WithoutInitializing), threads, 10, nir);
      below_ = Work4(view_alloc("receivers below", WithoutInitializing), pairs_below_ ? threads : 0, 10, nis, nir);
    }
    // Frequencies, materials at them, and the wavenumber limits.
    std::vector<Medium> medium;
    std::vector<double> cut, soft;
    for (int i = 0; i < n; ++i) {
      for (const Material& m : job_.material) medium.push_back(medium_at(m, plan_.omega(b.first + i), 2 * kPi * job_.reference_frequency));
    }
    cut.assign(&plan_.cut[plan_.at(b.first, 0, 0)], &plan_.cut[plan_.at(b.first, 0, 0)] + size_t(n) * nis * nir);
    soft.assign(&plan_.soft[plan_.at(b.first, 0, 0)], &plan_.soft[plan_.at(b.first, 0, 0)] + size_t(n) * nis * nir);
    std::vector<double> most(size_t(n) * nis, 0.0);  // of any receiver depth
    for (size_t i = 0; i < cut.size(); ++i) most[i / nir] = std::max(most[i / nir], cut[i]);
    // The nodes' distances, by Newton's method.
    std::vector<double> distance(b.nodes);
    for (int i = 0; i < b.nodes; ++i) {
      double r = i ? distance[i - 1] : plan_.rmin;
      for (int q = 0; q < 60; ++q) {
        const double e = b.steps(r) - (b.s0 + i);
        r = std::max(0.0, r - e / (b.a + b.b / (b.h + r)));
        if (std::fabs(e) < 1e-12 * (1 + b.s0 + i)) break;
      }
      distance[i] = r;
    }
    const auto dist = to_device(distance, "distances");
    const int nm = int(job_.material.size());
    const auto media = to_device(medium, "materials at the frequencies");
    const auto dcut = to_device(cut, "cut"), dsoft = to_device(soft, "soft"), dmost = to_device(most, "most");
    const auto plane = plane_;
    const auto X = waves_;
    const auto rd = rd_, above = above_;
    const auto below = below_;
    V2<double> bessel_values(view_alloc("Bessel", WithoutInitializing), b.nodes, 4 * kBlock);

    for (int k0 = 0; k0 < b.wavenumbers; k0 += kBlock) {
      const int nk = std::min(kBlock, b.wavenumbers - k0);
      const double dk = plan_.dk, scale = dk / (2 * kPi);
      Kokkos::parallel_for("sweep", Kokkos::RangePolicy<Exec, Kokkos::Schedule<Kokkos::Dynamic>>(0, nk * n).set_chunk_size(4), KOKKOS_LAMBDA(int i) {
        const int ik = i % nk, iw = i / nk;
        const double k = (k0 + ik + 0.5) * dk;
        const int it = work_slot(i);
        double largest = 0;
        for (int s = 0; s < nis; ++s) largest = Kokkos::max(largest, dmost(iw * nis + s));
        for (int s = 0; s < nis; ++s)
          if (k > dmost(iw * nis + s))
            for (int c = 0; c < kFunctions; ++c)
              for (int r = 0; r < nir; ++r) X(ik, 0, iw, r, s, c) = X(ik, 1, iw, r, s, c) = 0;
        if (k > largest) return;
        sweep([&](int p) -> const Plane& { return plane(p); }, np, [&](int m) -> const Medium& { return media(iw * nm + m); }, k, nir,
              [&](int s) { return Kept<Work3>{rd, it, s, 0}; }, [&](int s, int r) { return Kept<Work4>{below, it, s, r}; },
              [&](int r) { return Kept<Work3>{above, it, r, 0}; }, [&](int s) { return k <= dmost(iw * nis + s); },
              [&](int s, int r, int c, Cplx v) {
                const double c0 = dsoft((iw * nis + s) * nir + r), c1 = dcut((iw * nis + s) * nir + r);
                double f = k > c1 ? 0.0 : scale * k;
                if (k > c0 && k < c1) f *= 0.5 + 0.5 * ::cos(kPi * (k - c0) / (c1 - c0));
                X(ik, 0, iw, r, s, c) = f * v.re;
                X(ik, 1, iw, r, s, c) = f * v.im;
              });
      });
      report_.seconds_waves += clock.lap();
      Kokkos::parallel_for("Bessel", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>({0, 0}, {b.nodes, nk}), KOKKOS_LAMBDA(int i, int ik) {
        const Bessel4 j = bessel((k0 + ik + 0.5) * dk * dist(i));
        for (int m = 0; m < 4; ++m) bessel_values(i, ik + m * kBlock) = j.j[m];
      });
      // Source depths that still have a wave in this block (the shallow ones last longest, but any range is allowed).
      int s0 = nis, s1 = 0;
      for (int s = 0; s < nis; ++s)
        for (int i = 0; i < n; ++i)
          if (most[size_t(i) * nis + s] >= (k0 + 0.5) * dk) s0 = std::min(s0, s), s1 = std::max(s1, s + 1);
      const long columns = 2L * n * nir * std::max(0, s1 - s0);
      for (int c = 0; c < kFunctions && s1 > s0; ++c)
        product_.add(b.nodes, columns, nk, bessel_values.data() + kBesselOf[c] * kBlock * bessel_values.stride(1), bessel_values.stride(1), X.data() + s0 * X.stride(4) + c * X.stride(5), kBlock, sums_.data() + s0 * sums_.stride(4) + c * sums_.stride(5), sums_.stride(1));
      report_.seconds_products += clock.lap();
      report_.wavenumbers += (long long)(nk) * n;
    }
    // Turn the table: all frequencies of one node next to each other, in single precision.
    if (table_.extent_int(3) < b.nodes || table_.extent_int(0) != n) table_ = T6(), table_ = T6(view_alloc("table", WithoutInitializing), n, 2, kFunctions, b.nodes, nir, nis);
    const auto G = sums_;
    const auto T = table_;
    const int nodes = b.nodes;
    Kokkos::parallel_for("turn", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, long(nodes) * nir * nis), KOKKOS_LAMBDA(long t) {
      const int i = int(t % nodes), r = int(t / nodes % nir), s = int(t / nodes / nir);
      for (int c = 0; c < kFunctions; ++c)
        for (int q = 0; q < 2; ++q)
          for (int iw = 0; iw < n; ++iw) T(iw, q, c, i, r, s) = float(G(i, q, iw, r, s, c));
    });
    report_.seconds_products += clock.lap();
  }

  // Adds the share of every source to every receiver.
  void add(const Batch& b) {
    Clock clock;
    const int n = b.n, ns = ns_, nr = nr_, nf = nf_, first = b.first;
    // Spectra of the moment-rate curves (straight lines between the samples), then of every source with its start time.
    const int samples = job_.rate_samples, rows = int(job_.rate.size() / std::max(1, samples));
    V2<double> wave("exp(-i w t)", 2 * n, samples), curve("curves", 2 * n, rows);
    V1<Cplx> omega("omega", n);
    auto h = Kokkos::create_mirror_view(omega);
    for (int i = 0; i < n; ++i) h(i) = plan_.omega(first + i);
    Kokkos::deep_copy(omega, h);
    const double dt = job_.rate_dt;
    Kokkos::parallel_for("curve waves", Kokkos::RangePolicy<Exec>(0, n * samples), KOKKOS_LAMBDA(int t) {
      const int i = t % n, j = t / n;
      const Cplx w = omega(i), x = 0.5 * dt * w, f = Cplx(::sin(x.re) * ::cosh(x.im), ::cos(x.re) * ::sinh(x.im)) / x;  // sin(x) / x
      const Cplx e = dt * (f * f) * exp(Cplx{w.im * j * dt, -w.re * j * dt}) / Cplx{-w.im, w.re};                       // rate to moment: / (i w)
      wave(i, j) = e.re;
      wave(i + n, j) = e.im;
    });
    product_.add(2 * n, rows, samples, wave.data(), 2 * n, rate_.data(), samples, curve.data(), 2 * n);
    Kokkos::View<float***, Left, Mem> S(Kokkos::view_alloc("source spectra", Kokkos::WithoutInitializing), n, 2, ns);
    const auto start = start_;
    const auto row = row_;
    Kokkos::parallel_for("source spectra", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, long(ns) * n), KOKKOS_LAMBDA(long t) {
      const int i = int(t % n), s = int(t / n);
      const Cplx w = omega(i), v = Cplx(curve(i, row(s)), curve(i + n, row(s))) * exp(Cplx{w.im * start(s), -w.re * start(s)});
      S(i, 0, s) = float(v.re);
      S(i, 1, s) = float(v.im);
    });

    const auto T = table_;
    const auto Q = spectra_;
    const auto xs = source_, xr = receiver_;
    const auto mt = moment_;
    const auto ds = source_depth_, dr = receiver_depth_;
    const double unit = unit_;
    const PairOf pair{xs, xr, mt, ds, b.a, b.b, 1.0 / b.h, b.s0, b.nodes - 4};
    if constexpr (kDevice) {
      // One thread per receiver and frequency; the frequencies of a receiver run side by side.
      Kokkos::parallel_for("add", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, long(nr) * n), KOKKOS_LAMBDA(long t) {
        const int iw = int(t % n), j = int(t / n), ir = dr(j);
        double sum[6] = {};
        for (int s = 0; s < ns; ++s) {
          const Shared p = pair(j, s);
          float g[2][10];
          for (int q = 0; q < 2; ++q)
            for (int c = 0; c < 10; ++c) {
              const float* f = &T(iw, q, c, p.node, ir, p.depth);
              const long up = T.stride(3);
              g[q][c] = p.w[0] * f[0] + p.w[1] * f[up] + p.w[2] * f[2 * up] + p.w[3] * f[3 * up];
            }
          const float sr = S(iw, 0, s), si = S(iw, 1, s);
          float u[2][3];
          for (int q = 0; q < 2; ++q) {
            const float* f = g[q];
            u[q][0] = p.n[0] * f[4] + p.n[1] * f[5] + p.n[2] * f[2] + p.n[3] * f[8] + p.n[4] * f[6] + p.n[5] * f[9];
            u[q][1] = p.e[0] * f[4] + p.e[1] * f[5] + p.e[2] * f[2] + p.e[3] * f[8] + p.e[4] * f[6] + p.e[5] * f[9];
            u[q][2] = p.z[0] * f[0] + p.z[1] * f[1] + p.z[2] * f[3] + p.z[3] * f[7];
          }
          for (int a = 0; a < 3; ++a) {
            sum[a] += u[0][a] * sr - u[1][a] * si;
            sum[a + 3] += u[0][a] * si + u[1][a] * sr;
          }
        }
        for (int a = 0; a < 3; ++a) {
          Q(first + iw, 3 * j + a) = unit * sum[a];
          Q(first + iw + nf, 3 * j + a) = unit * sum[a + 3];
        }
      });
    } else {
      Kokkos::parallel_for("add", Kokkos::RangePolicy<Exec, Kokkos::Schedule<Kokkos::Dynamic>>(0, nr), KOKKOS_LAMBDA(int j) {
        const int ir = dr(j);
        double sum[6][64] = {};
        for (int s = 0; s < ns; ++s) {
          const Shared p = pair(j, s);
          float g[2][10][64];
          for (int q = 0; q < 2; ++q)
            for (int c = 0; c < 10; ++c) {
              const float *f0 = &T(0, q, c, p.node, ir, p.depth), *f1 = f0 + T.stride(3), *f2 = f1 + T.stride(3), *f3 = f2 + T.stride(3);
FW_SIMD
              for (int i = 0; i < n; ++i) g[q][c][i] = p.w[0] * f0[i] + p.w[1] * f1[i] + p.w[2] * f2[i] + p.w[3] * f3[i];
            }
          const float *sr = &S(0, 0, s), *si = &S(0, 1, s);
          float u[2][3][64];
          for (int q = 0; q < 2; ++q) {
            const auto& f = g[q];
FW_SIMD
            for (int i = 0; i < n; ++i) {
              u[q][0][i] = p.n[0] * f[4][i] + p.n[1] * f[5][i] + p.n[2] * f[2][i] + p.n[3] * f[8][i] + p.n[4] * f[6][i] + p.n[5] * f[9][i];
              u[q][1][i] = p.e[0] * f[4][i] + p.e[1] * f[5][i] + p.e[2] * f[2][i] + p.e[3] * f[8][i] + p.e[4] * f[6][i] + p.e[5] * f[9][i];
              u[q][2][i] = p.z[0] * f[0][i] + p.z[1] * f[1][i] + p.z[2] * f[3][i] + p.z[3] * f[7][i];
            }
          }
          for (int a = 0; a < 3; ++a)
FW_SIMD
            for (int i = 0; i < n; ++i) {
              sum[a][i] += u[0][a][i] * sr[i] - u[1][a][i] * si[i];
              sum[a + 3][i] += u[0][a][i] * si[i] + u[1][a][i] * sr[i];
            }
        }
        for (int a = 0; a < 3; ++a)
          for (int i = 0; i < n; ++i) {
            Q(first + i, 3 * j + a) = unit * sum[a][i];
            Q(first + i + nf, 3 * j + a) = unit * sum[a + 3][i];
          }
      });
    }
    report_.seconds_adding += clock.lap();
  }

  // Back to time, a block of receivers after the other: displacement, velocity, acceleration.
  void to_time(const Sink& sink) {
    Clock clock;
    const int nf = nf_, nt = int(std::floor(job_.duration / job_.dt + 1e-6)) + 1;
    const int block = std::max(1, std::min(nr_, int(1.5e9 / (24.0 * nt))));
    V2<double> back[3];
    const double f0 = job_.fmax, f1 = job_.fstop, period = plan_.period, sigma = plan_.sigma, dt = job_.dt;
    for (int field = 0; field < 3; ++field) {
      V2<double> C(Kokkos::view_alloc("to time", Kokkos::WithoutInitializing), nt, 2 * nf);
      Kokkos::parallel_for("to time", Kokkos::MDRangePolicy<Exec, Kokkos::Rank<2, Kokkos::Iterate::Left, Kokkos::Iterate::Left>>({0, 0}, {nt, nf}), KOKKOS_LAMBDA(int m, int i) {
        const double f = i / period, t = m * dt;
        const double fade = f <= f0 ? 1.0 : f >= f1 ? 0.0 : 0.5 + 0.5 * ::cos(kPi * (f - f0) / (f1 - f0));
        // The angle from whole numbers of turns, so that long records keep their accuracy.
        const double turns = double(i) * (t / period), a = 2 * kPi * (turns - ::floor(turns));
        Cplx v = (i ? 2.0 : 1.0) / period * fade * ::exp(sigma * t) * Cplx{::cos(a), ::sin(a)};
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
    for (int first = 0; first < nr_; first += block) {
      const int count = std::min(block, nr_ - first);
      for (int field = 0; field < 3; ++field) {
        Kokkos::deep_copy(H, 0.0);
        product_.add(nt, 3L * count, 2 * nf, back[field].data(), nt, spectra_.data() + 3 * size_t(first) * spectra_.stride(1), spectra_.stride(1), H.data(), nt);
        Kokkos::parallel_for("single", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, 3L * count * nt), KOKKOS_LAMBDA(long t) { F.data()[t] = float(H.data()[t]); });
        Kokkos::deep_copy(host, F);
        report_.seconds_time += clock.lap();
        sink(field, first, count, nt, host.data());
        report_.seconds_file += clock.lap();
      }
    }
  }

 private:
  const Job& job_;
  const Plan& plan_;
  int ns_, nr_, nis_, nir_, nf_;
  bool pairs_below_ = false;
  double unit_ = 1;
  MatMul product_;
  Report report_;
  V1<Plane> plane_;
  V1<Material> material_;
  V1<double> source_, receiver_, start_, rate_;
  V1<float> moment_;
  V1<int> source_depth_, receiver_depth_, row_;
  V2<double> spectra_;  // (frequency, then its imaginary part; receiver and component)
  X6 sums_, waves_;
  T6 table_;
  Work3 rd_, above_;
  Work4 below_;
};

}  // namespace

Report simulate(const Job& job, const Plan& plan, const Sink& sink, bool progress) { return Engine(job, plan).run(sink, progress); }

}  // namespace fwaves
