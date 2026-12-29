#include "engine/green.hpp"

#include <algorithm>
#include <cmath>

#include "physics/bessel.hpp"

namespace fwaves {
namespace {

constexpr int kBlock = 256;  // wavenumbers per block
// Weights of the first terms of the sum over (j + 1/2) dk that takes the place of the integral. With them it is exact for
// k, k^3 and k^5, which is how all functions start: 1 + d_j with sum of d_j (j + 1/2)^p = -zeta(-p, 1/2).
KOKKOS_INLINE_FUNCTION double start_weight(int j) { return j == 0 ? 0.8913731812169312 : j == 1 ? 1.0096953538359787 : j == 2 ? 0.9992414847883598 : 1.0; }

// Reflections kept in a work array: ten numbers per item.
template <class W>
struct Kept {
  const W& w;
  int it, a, b;
  KOKKOS_FUNCTION double& at(int i) const {
    if constexpr (W::rank == 3) return w(it, i, a);
    else return w(it, i, a, b);
  }
  KOKKOS_FUNCTION operator Refl() const { return {{{at(0), at(1)}, {at(2), at(3)}, {at(4), at(5)}, {at(6), at(7)}}, {at(8), at(9)}}; }
  KOKKOS_FUNCTION const Kept& operator=(const Refl& r) const {
    at(0) = r.m.a.re, at(1) = r.m.a.im, at(2) = r.m.b.re, at(3) = r.m.b.im, at(4) = r.m.c.re, at(5) = r.m.c.im, at(6) = r.m.d.re, at(7) = r.m.d.im;
    at(8) = r.h.re, at(9) = r.h.im;
    return *this;
  }
  KOKKOS_FUNCTION const Kept& operator=(const Kept& o) const { return *this = Refl(o); }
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

void Green::sweep_block(const Part& p, int k0, int nk) {
  const int n = p.n, nis = p.depths, nir = int(plan_.receiver_depth.size()), nm = int(job_.material.size()), np = int(plane_.extent(0));
  const auto plane = plane_;
  const auto media = media_;
  const auto dcut = cut_, dsoft = soft_, dmost = most_;
  const auto X = waves_;
  const auto rd = rd_, above = above_;
  const auto below = below_;
  const double dk = p.dk, scale = dk / (2 * kPi);
  Kokkos::parallel_for("sweep", Kokkos::RangePolicy<Exec, Kokkos::Schedule<Kokkos::Dynamic>>(0, nk * n).set_chunk_size(4), KOKKOS_LAMBDA(int i) {
    const int ik = i % nk, iw = i / nk, it = work_slot(i);
    const double k = (k0 + ik + 0.5) * dk;
    const double weight = start_weight(k0 + ik) * scale * k;
    double largest = 0;
    for (int s = 0; s < nis; ++s) {
      largest = Kokkos::max(largest, dmost(iw * nis + s));
      if (k > dmost(iw * nis + s))
        for (int c = 0; c < kFunctions; ++c)
          for (int r = 0; r < nir; ++r) X(ik, 0, iw, r, s, c) = X(ik, 1, iw, r, s, c) = 0;
    }
    if (k > largest) return;
    sweep([&](int q) -> const Plane& { return plane(q); }, np, [&](int m) -> const Medium& { return media(iw * nm + m); }, k, nir,
          [&](int s) { return Kept<Kokkos::View<double***, Mem>>{rd, it, s, 0}; }, [&](int s, int r) { return Kept<Kokkos::View<double****, Mem>>{below, it, s, r}; },
          [&](int r) { return Kept<Kokkos::View<double***, Mem>>{above, it, r, 0}; }, [&](int s) { return k <= dmost(iw * nis + s); },
          [&](int s, int r, int c, Cplx v) {
            const double c0 = dsoft((iw * nis + s) * nir + r), c1 = dcut((iw * nis + s) * nir + r);
            double f = k > c1 ? 0.0 : weight;
            if (k > c0 && k < c1) f *= 0.5 * ::erfc(4.3 * (2 * k - c0 - c1) / (c1 - c0));
            X(ik, 0, iw, r, s, c) = f * v.re;
            X(ik, 1, iw, r, s, c) = f * v.im;
          });
  });
}

const V6<float>& Green::table(const Part& p) {
  Clock clock;
  using Kokkos::view_alloc, Kokkos::WithoutInitializing;
  const int n = p.n, nis = p.depths, nir = int(plan_.receiver_depth.size()), coarse = p.coarse, fine = p.fine;
  if (sums_.extent_int(0) < coarse || sums_.extent_int(2) != n || sums_.extent_int(4) < nis)
    sums_ = V6<double>(), sums_ = V6<double>(view_alloc("sums", WithoutInitializing), coarse, 2, n, nir, nis, kFunctions);
  if (waves_.extent_int(2) != n || waves_.extent_int(4) < nis) waves_ = V6<double>(), waves_ = V6<double>(view_alloc("waves", WithoutInitializing), kBlock, 2, n, nir, nis, kFunctions);
  if (table_.extent_int(3) < fine || table_.extent_int(0) != n || table_.extent_int(5) < nis)
    table_ = V6<float>(), table_ = V6<float>(view_alloc("table", WithoutInitializing), n, 2, kFunctions, fine, nir, nis);
  Kokkos::deep_copy(sums_, 0.0);
  const int slots = kDevice ? kBlock * n : Exec().concurrency();
  if (rd_.extent_int(0) < slots || rd_.extent_int(2) < nis) {
    rd_ = above_ = {}, rd_ = Kokkos::View<double***, Mem>(view_alloc("reflections", WithoutInitializing), slots, 10, nis);
    above_ = Kokkos::View<double***, Mem>(view_alloc("receivers", WithoutInitializing), slots, 10, nir);
  }
  if (below(p) && (below_.extent_int(0) < slots || below_.extent_int(2) < nis))
    below_ = {}, below_ = Kokkos::View<double****, Mem>(view_alloc("receivers below", WithoutInitializing), slots, 10, nis, nir);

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
  const double dk = p.dk;
  const int total = int(std::ceil(p.wavenumbers));
  for (int k0 = 0; k0 < total; k0 += kBlock) {
    const int nk = std::min(kBlock, total - k0);
    sweep_block(p, k0, nk);
    seconds_waves += clock.lap();
    Kokkos::parallel_for("Bessel", Kokkos::RangePolicy<Exec>(0, coarse * nk), KOKKOS_LAMBDA(int t) {
      const int i = t % coarse, ik = t / coarse;
      const double r = dist(i);
      const Bessel4 j = bessel((k0 + ik + 0.5) * dk * ::fabs(r));
      for (int m = 0; m < 4; ++m) J(i, ik + m * kBlock) = r < 0 && m % 2 ? -j.j[m] : j.j[m];
    });
    // Source depths that still have a wave in this block.
    int s0 = nis, s1 = 0;
    for (size_t i = 0; i < most.size(); ++i)
      if (most[i] >= (k0 + 0.5) * dk) s0 = std::min(s0, int(i) % nis), s1 = std::max(s1, int(i) % nis + 1);
    const long columns = 2L * n * nir * std::max(0, s1 - s0);
    for (int c = 0; c < kFunctions && s1 > s0; ++c)
      product_.add(coarse, columns, nk, J.data() + kBesselOf[c] * kBlock * J.stride(1), J.stride(1), waves_.data() + s0 * waves_.stride(4) + c * waves_.stride(5), kBlock,
                   sums_.data() + s0 * sums_.stride(4) + c * sums_.stride(5), sums_.stride(1));
    seconds_products += clock.lap();
    wavenumbers += (long long)(nk) * n;
  }

  // From the coarse to the fine nodes, all frequencies of a node side by side; then in place to the coefficients of a cubic
  // spline (its recursive filter), which needs fewer nodes than interpolation between the values.
  const auto G = sums_;
  const auto T = table_;
  const auto weight = to_device(filter(), "filter");
  Kokkos::parallel_for("finer", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, long(fine) * nir * nis * (kDevice ? n : 1)), KOKKOS_LAMBDA(long t) {
    const int w0 = kDevice ? int(t % n) : 0, w1 = kDevice ? w0 + 1 : n;
    if (kDevice) t /= n;
    const int q = int(t % fine), r = int(t / fine % nir), s = int(t / fine / nir), f = q % kFiner, i0 = q / kFiner;
    for (int c = 0; c < kFunctions; ++c)
      for (int z = 0; z < 2; ++z)
        for (int iw = w0; iw < w1; ++iw) {
          const double* g = &G(i0, z, iw, r, s, c);
          double v = 0;
          for (int j = 0; j < kTaps; ++j) v += weight(f * kTaps + j) * g[j];
          T(iw, z, c, q, r, s) = float(v);
        }
  });
  Kokkos::parallel_for("spline", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, 2L * kFunctions * nir * nis * (kDevice ? n : 1)), KOKKOS_LAMBDA(long t) {
    const int w0 = kDevice ? int(t % n) : 0, w1 = kDevice ? w0 + 1 : n;
    if (kDevice) t /= n;
    const int z = int(t % 2), c = int(t / 2 % kFunctions), r = int(t / 2 / kFunctions % nir), s = int(t / 2 / kFunctions / nir);
    constexpr float pole = -0.26794919243112270647f;
    const long up = T.stride(3);
    float* v = &T(0, z, c, 0, r, s);
    for (int iw = w0; iw < w1; ++iw) v[iw] *= 6.0f / (1.0f - pole);
    for (int q = 1; q < fine; ++q)
      for (int iw = w0; iw < w1; ++iw) v[q * up + iw] = 6.0f * v[q * up + iw] + pole * v[(q - 1) * up + iw];
    for (int iw = w0; iw < w1; ++iw) v[(fine - 1) * up + iw] *= pole / (pole - 1.0f);
    for (int q = fine - 2; q >= 0; --q)
      for (int iw = w0; iw < w1; ++iw) v[q * up + iw] = pole * (v[(q + 1) * up + iw] - v[q * up + iw]);
  });
  seconds_products += clock.lap();
  return table_;
}

}  // namespace fwaves
