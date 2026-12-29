#include "engine/green.hpp"

#include <algorithm>
#include <cmath>

#include "physics/bessel.hpp"
#include "physics/pack.hpp"

namespace fwaves {
namespace {

constexpr int kBlock = 256;  // wavenumbers per block
// Weights of the first terms of the sum over j + 1/2 that takes the place of the integral. With them it is exact for the
// powers 1, 3 and 5, which is how all functions start: 1 + d_j with sum of d_j (j + 1/2)^p = -zeta(-p, 1/2).
double start_weight(int j) { return j == 0 ? 0.8913731812169312 : j == 1 ? 1.0096953538359787 : j == 2 ? 0.9992414847883598 : 1.0; }

using Real = std::conditional_t<kDevice, double, Pack>;  // hosts: eight wavenumbers side by side
constexpr int kSide = kDevice ? 1 : kPack;

// Reflections of a number of items kept in a work array: ten numbers each. On a device the iterations lie side by side,
// on a host each thread's numbers together.
struct Work {
  double* data;
  long iteration, value, item;
  KOKKOS_FUNCTION double* at(int it, long i) const { return data + it * iteration + i * item; }
};
Work work(V1<double>& store, const char* name, int slots, long items) {
  if (long(store.extent(0)) < 10L * kSide * slots * items) store = V1<double>(), store = V1<double>(Kokkos::view_alloc(std::string(name), Kokkos::WithoutInitializing), 10L * kSide * slots * items);
  if (kDevice) return {store.data(), 1, slots, 10L * slots};
  return {store.data(), 10L * kSide * items, kSide, 10L * kSide};
}
struct Kept {
  double* p;
  long step;
  KOKKOS_FUNCTION CplxT<Real> get(int i) const { return {load(p + 2 * i * step, Real()), load(p + (2 * i + 1) * step, Real())}; }
  KOKKOS_FUNCTION void set(int i, const CplxT<Real>& v) const { store(p + 2 * i * step, v.re), store(p + (2 * i + 1) * step, v.im); }
  KOKKOS_FUNCTION operator ReflT<Real>() const { return {{get(0), get(1), get(2), get(3)}, get(4)}; }
  KOKKOS_FUNCTION const Kept& operator=(const ReflT<Real>& r) const {
    set(0, r.m.a), set(1, r.m.b), set(2, r.m.c), set(3, r.m.d), set(4, r.h);
    return *this;
  }
  KOKKOS_FUNCTION const Kept& operator=(const Kept& o) const { return *this = ReflT<Real>(o); }
};

double bessel_i0(double x) {
  double s = 1, t = 1;
  for (int i = 1; i < 80; ++i) s += t *= (0.5 * x / i) * (0.5 * x / i);
  return s;
}

// Values between equally spaced samples of a smooth function with at least four samples per wave: a sinc under a Kaiser
// window. Row f: the point f / kFiner after the middle left sample.
std::vector<double> filter() {
  std::vector<double> w(kFiner * kTaps);
  for (int f = 0; f < kFiner; ++f) {
    double sum = 0;
    for (int t = 0; t < kTaps; ++t) {
      const double x = double(f) / kFiner - (t - (kTaps / 2 - 1)), q = x / (kTaps / 2);
      const double v = (std::fabs(x) < 1e-12 ? 1.0 : std::sin(kPi * x) / (kPi * x)) * (std::fabs(q) >= 1 ? 0.0 : bessel_i0(14.0 * std::sqrt(1 - q * q)) / bessel_i0(14.0));
      w[f * kTaps + t] = v;
      sum += v;
    }
    for (int t = 0; t < kTaps; ++t) w[f * kTaps + t] /= sum;
  }
  return w;
}

}  // namespace

double Green::bytes(const Part& p, int nir, bool below) {
  const double columns = 2.0 * p.n * nir * p.depths * kFunctions, sweep = double(kBlock) * p.n;
  return columns * (8.0 * p.coarse + 4.0 * p.fine + 8.0 * kBlock) + 80.0 * sweep * (p.depths + nir + (below ? double(p.depths) * nir : 0)) + 32.0 * kBlock * p.coarse;
}

void Green::reserve(const std::vector<Part>& parts) {
  size_t sums = 0, waves = 0, table = 0;
  for (const Part& p : parts) {
    const size_t columns = size_t(2) * p.n * plan_.receiver_depth.size() * p.depths * kFunctions;
    sums = std::max(sums, columns * p.coarse), waves = std::max(waves, columns * kBlock), table = std::max(table, columns * p.fine);
  }
  sums_.reserve("sums", sums), waves_.reserve("waves", waves), table_.reserve("table", table);
}

void Green::sweep_block(const Part& p, int k0, int nk) {
  const int n = p.n, nis = p.depths, nir = int(plan_.receiver_depth.size()), nm = int(job_.material.size()), np = int(plane_.extent(0));
  const auto plane = plane_;
  const auto media = media_;
  const auto dcut = cut_, dsoft = soft_, dmost = most_;
  const auto X = waves_.table;
  const int slots = kDevice ? kBlock * n : Exec().concurrency();
  const Work rd = work(rd_, "reflections", slots, nis), above = work(above_, "receivers", slots, nir);
  const Work below = this->below(p) ? work(below_, "receivers below", slots, long(nis) * nir) : Work{};
  const auto wavenumber = k_, weights = weight_;
  const int packs = (nk + kSide - 1) / kSide;
  Kokkos::parallel_for("sweep", Kokkos::RangePolicy<Exec, Kokkos::Schedule<Kokkos::Dynamic>>(0, packs * n).set_chunk_size(kDevice ? 4 : 1), KOKKOS_LAMBDA(int i) {
    const int ik = i % packs * kSide, iw = i / packs, it = work_slot(i);
    const double first = wavenumber(k0 + ik);  // the smallest of the wavenumbers side by side
    const Real k = load(&wavenumber(k0 + ik), Real()), weight = load(&weights(k0 + ik), Real());
    double largest = 0;
    for (int s = 0; s < nis; ++s) {
      largest = Kokkos::max(largest, dmost(iw * nis + s));
      if (first > dmost(iw * nis + s))
        for (int c = 0; c < kFunctions; ++c)
          for (int r = 0; r < nir; ++r) store(&X(ik, 0, iw, r, s, c), Real(0.0)), store(&X(ik, 1, iw, r, s, c), Real(0.0));
    }
    if (first > largest) return;
    int pair = -1;  // the source and receiver depth that `f` belongs to
    Real f = 0.0;
    sweep([&](int q) -> const Plane& { return plane(q); }, np, [&](int m) -> const Medium& { return media(iw * nm + m); }, k, nir,
          [&](int s) { return Kept{rd.at(it, s), rd.value}; }, [&](int s, int r) { return Kept{below.at(it, long(s) * nir + r), below.value}; },
          [&](int r) { return Kept{above.at(it, r), above.value}; }, [&](int s) { return first <= dmost(iw * nis + s); },
          [&](int s, int r, int c, CplxT<Real> v) {
            if (pair != s * nir + r) {
              pair = s * nir + r;
              const double c0 = dsoft((iw * nis + s) * nir + r), c1 = dcut((iw * nis + s) * nir + r);
              f = each(weight, [&](double w, int q) {
                const double x = wavenumber(k0 + ik + q);
                return x > c1 ? 0.0 : x > c0 && x < c1 ? w * 0.5 * ::erfc(4.3 * (2 * x - c0 - c1) / (c1 - c0)) : w;
              });
            }
            store(&X(ik, 0, iw, r, s, c), f * v.re);
            store(&X(ik, 1, iw, r, s, c), f * v.im);
          });
  });
}

const Table<float>& Green::table(const Part& p) {
  Clock clock;
  using Kokkos::view_alloc, Kokkos::WithoutInitializing;
  const int n = p.n, nis = p.depths, nir = int(plan_.receiver_depth.size()), coarse = p.coarse, fine = p.fine;
  const auto G = sums_.shape({coarse, 2, n, nir, nis, kFunctions}, kDevice ? 1 : 0);  // devices: the distances last, for the filter below
  const auto X = waves_.shape({kBlock, 2, n, nir, nis, kFunctions});
  const auto T = table_.shape({n, 2, kFunctions, fine, nir, nis});
  Kokkos::parallel_for("empty", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, 2L * coarse * n * nir * nis * kFunctions), KOKKOS_LAMBDA(long i) { G.data[i] = 0; });

  // The materials at the frequencies and the wavenumber limits of this part.
  std::vector<Medium> medium;
  std::vector<double> cut, soft, most;
  for (int i = p.first; i < p.first + n; ++i) {
    for (const Material& m : job_.material) medium.push_back(medium_at(m, plan_.omega(i), 2 * kPi * job_.reference_frequency));
    for (int s = p.depth0; s < p.depth0 + nis; ++s) {
      const double *c = &plan_.cut[plan_.at(i, s, 0)], *f = &plan_.soft[plan_.at(i, s, 0)];
      cut.insert(cut.end(), c, c + nir), soft.insert(soft.end(), f, f + nir), most.push_back(*std::max_element(c, c + nir));
    }
  }
  plane_ = to_device(plan_.planes(p.depth0, p.depth0 + nis), "planes"), media_ = to_device(medium, "materials");
  cut_ = to_device(cut, "cut"), soft_ = to_device(soft, "soft"), most_ = to_device(most, "most");

  // The coarse nodes' distances by Newton's method; on the other side of the source they are negative.
  std::vector<double> distance(coarse);
  for (int i = 0; i < coarse; ++i) {
    const double s = p.s0 + i;
    double r = i ? distance[i - 1] : 0.0;
    for (int q = 0; q < 80; ++q) {
      const double e = p.place(r) - s;
      r -= e / (p.a + p.b / std::sqrt(p.h * p.h + r * r));
      if (std::fabs(e) < 1e-12 * (1 + std::fabs(s))) break;
    }
    distance[i] = r;
  }
  const auto dist = to_device(distance, "distances");
  V2<double> J(view_alloc("Bessel", WithoutInitializing), coarse, 4 * kBlock);
  const int total = int(std::ceil(p.wavenumbers));
  std::vector<double> ks(total + kSide), ws(total + kSide);
  for (int i = 0; i < total + kSide; ++i) {
    double k = i ? ks[i - 1] : 0.0;
    for (int q = 0; q < 50; ++q) {
      const double e = p.steps.number(k) - (i + 0.5);
      k -= e / p.steps.slope(k);
      if (std::fabs(e) < 1e-11 * (i + 1)) break;
    }
    ks[i] = k, ws[i] = start_weight(i) * k / p.steps.slope(k) / (2 * kPi);
  }
  k_ = to_device(ks, "wavenumbers"), weight_ = to_device(ws, "weights");
  const auto wavenumber = k_;
  for (int k0 = 0; k0 < total; k0 += kBlock) {
    const int nk = std::min(kBlock, total - k0);
    sweep_block(p, k0, nk);
    seconds_waves += clock.lap();
    Kokkos::parallel_for("Bessel", Kokkos::RangePolicy<Exec>(0, coarse * nk), KOKKOS_LAMBDA(int t) {
      const int i = t % coarse, ik = t / coarse;
      const double r = dist(i);
      const Bessel4 j = bessel(wavenumber(k0 + ik) * ::fabs(r));
      for (int m = 0; m < 4; ++m) J(i, ik + m * kBlock) = r < 0 && m % 2 ? -j.j[m] : j.j[m];
    });
    // Source depths that still have a wave in this block.
    int s0 = nis, s1 = 0;
    for (size_t i = 0; i < most.size(); ++i)
      if (most[i] >= ks[k0]) s0 = std::min(s0, int(i) % nis), s1 = std::max(s1, int(i) % nis + 1);
    const long columns = 2L * n * nir * std::max(0, s1 - s0);
    s0 = std::min(s0, nis - 1);
    for (int c = 0; c < kFunctions; ++c) {
      const double* bessels = J.data() + kBesselOf[c] * kBlock * J.stride(1);
      if constexpr (kDevice)
        product_.add_to_rows(coarse, columns, nk, bessels, J.stride(1), &X(0, 0, 0, 0, s0, c), kBlock, &G(0, 0, 0, 0, s0, c), G.stride[0]);
      else
        product_.add(coarse, columns, nk, bessels, J.stride(1), &X(0, 0, 0, 0, s0, c), kBlock, &G(0, 0, 0, 0, s0, c), G.stride[1]);
    }
    seconds_products += clock.lap();
    wavenumbers += (long long)(nk) * n;
  }

  // From the coarse to the fine nodes, all frequencies of a node side by side; then in place to the coefficients of a cubic
  // spline (its recursive filter), which needs fewer nodes than interpolation between the values.
  const auto weight = to_device(filter(), "filter");
  const long next = G.stride[0];
  Kokkos::parallel_for("finer", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, long(fine) * nir * nis * (kDevice ? n : 1)), KOKKOS_LAMBDA(long t) {
    const int w0 = kDevice ? int(t % n) : 0, w1 = kDevice ? w0 + 1 : n;
    if (kDevice) t /= n;
    const int q = int(t % fine), r = int(t / fine % nir), s = int(t / fine / nir), f = q % kFiner, i0 = q / kFiner;
    for (int c = 0; c < kFunctions; ++c)
      for (int z = 0; z < 2; ++z)
        for (int iw = w0; iw < w1; ++iw) {
          const double* g = &G(i0, z, iw, r, s, c);
          double v = 0;
          for (int j = 0; j < kTaps; ++j) v += weight(f * kTaps + j) * g[j * next];
          T(iw, z, c, q, r, s) = float(v);
        }
  });
  Kokkos::parallel_for("spline", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, 2L * kFunctions * nir * nis * (kDevice ? n : 1)), KOKKOS_LAMBDA(long t) {
    const int w0 = kDevice ? int(t % n) : 0, w1 = kDevice ? w0 + 1 : n;
    if (kDevice) t /= n;
    const int z = int(t % 2), c = int(t / 2 % kFunctions), r = int(t / 2 / kFunctions % nir), s = int(t / 2 / kFunctions / nir);
    constexpr float pole = -0.26794919243112270647f;
    const long up = T.stride[3];
    float* v = &T(0, z, c, 0, r, s);
    for (int iw = w0; iw < w1; ++iw) v[iw] *= 6.0f / (1.0f - pole);
    for (int q = 1; q < fine; ++q)
      for (int iw = w0; iw < w1; ++iw) v[q * up + iw] = 6.0f * v[q * up + iw] + pole * v[(q - 1) * up + iw];
    for (int iw = w0; iw < w1; ++iw) v[(fine - 1) * up + iw] *= pole / (pole - 1.0f);
    for (int q = fine - 2; q >= 0; --q)
      for (int iw = w0; iw < w1; ++iw) v[q * up + iw] = pole * (v[(q + 1) * up + iw] - v[q * up + iw]);
  });
  seconds_products += clock.lap();
  return table_.table;
}

}  // namespace fwaves
