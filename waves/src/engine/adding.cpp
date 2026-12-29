#include "engine/adding.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>

namespace fwaves {
namespace {

// What all frequencies share for one receiver and one source: the place in the distance table, the weights of the cubic
// spline, and the shares of the ten functions in the motion north (n), east (e) and down (z).
struct Shared {
  int node, depth;
  float w[4], z[4], n[6], e[6];
};

struct PairOf {
  V1<double> xs, xr;
  V1<float> mt;
  V1<int> ds;
  double a, s0;
  float b, h;
  int last, depth0;
  KOKKOS_FUNCTION Shared operator()(int j, int s) const {
    Shared p;
    const double dx = xr(2 * j) - xs(2 * s), dy = xr(2 * j + 1) - xs(2 * s + 1), r = ::sqrt(dx * dx + dy * dy);
    const float rf = float(r), ri = rf > 0 ? 1.0f / rf : 0.0f, c = rf > 0 ? float(dx) * ri : 1.0f, d = float(dy) * ri, q = rf * h;
    const double x = a * r + b * ::logf(q + ::sqrtf(q * q + 1.0f)) - s0;
    p.node = Kokkos::min(Kokkos::max(int(x) - 1, 0), last);
    const float t = float(x - p.node - 1), o = 1.0f - t, sixth = 1.0f / 6.0f;
    p.w[0] = sixth * o * o * o, p.w[1] = sixth * (4.0f + t * t * (3.0f * t - 6.0f)), p.w[2] = sixth * (4.0f + o * o * (3.0f * o - 6.0f)), p.w[3] = sixth * t * t * t;
    p.depth = ds(s) - depth0;
    const float xx = mt(6 * s), yy = mt(6 * s + 1), zz = mt(6 * s + 2), xy = mt(6 * s + 3), xz = mt(6 * s + 4), yz = mt(6 * s + 5);
    const float S0 = 0.5f * (xx + yy), D = 0.5f * (xx - yy), c2 = c * c - d * d, s2 = 2 * c * d;
    const float S1 = xz * c + yz * d, T1 = yz * c - xz * d, S2 = D * c2 + xy * s2, T2 = xy * c2 - D * s2;
    p.z[0] = S0, p.z[1] = zz, p.z[2] = S1, p.z[3] = S2;                    // functions 0 1 3 7
    p.n[0] = c * S0, p.n[1] = c * zz, p.e[0] = d * S0, p.e[1] = d * zz;    // 4 5
    p.n[2] = 0.5f * (c * S1 - d * T1), p.n[3] = 0.5f * (c * S1 + d * T1);  // 2 8
    p.n[4] = 0.5f * (c * S2 - d * T2), p.n[5] = 0.5f * (c * S2 + d * T2);  // 6 9
    p.e[2] = 0.5f * (d * S1 + c * T1), p.e[3] = 0.5f * (d * S1 - c * T1);
    p.e[4] = 0.5f * (d * S2 + c * T2), p.e[5] = 0.5f * (d * S2 - c * T2);
    return p;
  }
};

}  // namespace

Sources::Sources(const Job& job, const Plan& plan) {
  const int ns = job.sources();
  // In the order of their depth, then along the longer side of the fault: neighbours read the same rows of the table.
  std::vector<int> order(ns);
  std::iota(order.begin(), order.end(), 0);
  double lo[2] = {1e300, 1e300}, hi[2] = {-1e300, -1e300};
  for (int i = 0; i < ns; ++i)
    for (int a = 0; a < 2; ++a) lo[a] = std::min(lo[a], job.source[3 * i + a]), hi[a] = std::max(hi[a], job.source[3 * i + a]);
  const int axis = hi[0] - lo[0] >= hi[1] - lo[1] ? 0 : 1;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
    if (plan.depth_of_source[a] != plan.depth_of_source[b]) return plan.depth_of_source[a] < plan.depth_of_source[b];
    return job.source[3 * a + axis] < job.source[3 * b + axis];
  });
  unit = 0;
  for (double m : job.moment) unit = std::max(unit, std::fabs(m));
  if (unit == 0) unit = 1;
  std::vector<double> xy(2 * size_t(ns)), t(ns);
  std::vector<float> m(6 * size_t(ns));
  std::vector<int> d(ns), w(ns);
  first_of_depth.assign(plan.source_depth.size() + 1, 0);
  for (int i = 0; i < ns; ++i) {
    const int o = order[i];
    xy[2 * i] = job.source[3 * o], xy[2 * i + 1] = job.source[3 * o + 1];
    for (int c = 0; c < 6; ++c) m[6 * i + c] = float(job.moment[6 * o + c] / unit);
    d[i] = plan.depth_of_source[o], t[i] = job.source_time[o] - plan.origin, w[i] = job.rate_row[o];
    ++first_of_depth[d[i] + 1];
  }
  std::partial_sum(first_of_depth.begin(), first_of_depth.end(), first_of_depth.begin());
  place = to_device(xy, "source places"), moment = to_device(m, "moments"), depth = to_device(d, "source depths");
  start = to_device(t, "start times"), row = to_device(w, "curves"), rate = to_device(job.rate, "moment-rate curves");
}

void Sources::spectra(const Job& job, const Plan& plan, const MatMul& product, int first, int n) {
  // Of the curves (straight lines between the samples), then of every source with its start time.
  const int samples = job.rate_samples, rows = int(job.rate.size() / std::max(1, samples)), ns = job.sources();
  V2<double> wave("exp(-i w t)", 2 * n, samples), curve("curves", 2 * n, rows);
  std::vector<Cplx> w0(n);
  for (int i = 0; i < n; ++i) w0[i] = plan.omega(first + i);
  const auto omega = to_device(w0, "omega");
  const double dt = job.rate_dt;
  Kokkos::parallel_for("curve waves", Kokkos::RangePolicy<Exec>(0, n * samples), KOKKOS_LAMBDA(int t) {
    const int i = t % n, j = t / n;
    const Cplx w = omega(i), x = 0.5 * dt * w, f = Cplx(::sin(x.re) * ::cosh(x.im), ::cos(x.re) * ::sinh(x.im)) / x;  // sin(x) / x
    const Cplx e = dt * (f * f) * exp(Cplx{w.im * j * dt, -w.re * j * dt}) / Cplx{-w.im, w.re};                       // rate to moment: / (i w)
    wave(i, j) = e.re;
    wave(i + n, j) = e.im;
  });
  product.add(2 * n, rows, samples, wave.data(), wave.stride(1), rate.data(), samples, curve.data(), curve.stride(1));
  if (spectrum.extent_int(0) != n) spectrum = V3<float>(), spectrum = V3<float>(Kokkos::view_alloc("source spectra", Kokkos::WithoutInitializing), n, 2, ns);
  const auto S = spectrum;
  const auto t0 = start;
  const auto which = row;
  Kokkos::parallel_for("source spectra", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, long(ns) * n), KOKKOS_LAMBDA(long t) {
    const int i = int(t % n), s = int(t / n);
    const Cplx w = omega(i), v = Cplx(curve(i, which(s)), curve(i + n, which(s))) * exp(Cplx{w.im * t0(s), -w.re * t0(s)});
    S(i, 0, s) = float(v.re);
    S(i, 1, s) = float(v.im);
  });
}

Receivers::Receivers(const Job& job, const Plan& plan, int first, int count) {
  // Along a Z-shaped curve through the plane, so that neighbours in the order are neighbours on the ground.
  double lo[2] = {1e300, 1e300}, size = 1e-9;
  const double* x = &job.receiver[3 * size_t(first)];
  for (int a = 0; a < 2; ++a) {
    double hi = -1e300;
    for (int i = 0; i < count; ++i) lo[a] = std::min(lo[a], x[3 * i + a]), hi = std::max(hi, x[3 * i + a]);
    size = std::max(size, hi - lo[a]);
  }
  std::vector<uint64_t> key(count);
  for (int i = 0; i < count; ++i) {
    key[i] = uint64_t(plan.depth_of_receiver[first + i]) << 32;
    for (int a = 0; a < 2; ++a) {
      const uint32_t v = uint32_t((x[3 * i + a] - lo[a]) / size * 65535.0);
      for (int b = 0; b < 16; ++b) key[i] |= uint64_t(v >> b & 1) << (2 * b + a);
    }
  }
  std::vector<int> order(count);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return key[a] < key[b]; });
  std::vector<double> r(2 * size_t(count));
  std::vector<int> d(count), p;
  for (int i = 0; i < count; ++i) {
    r[2 * i] = x[3 * order[i]], r[2 * i + 1] = x[3 * order[i] + 1], d[i] = plan.depth_of_receiver[first + order[i]];
    if (i == 0 || d[i] != d[i - 1] || i - p.back() == kPatch) p.push_back(i);
  }
  p.push_back(count);
  place = to_device(r, "receiver places"), depth = to_device(d, "receiver depths"), column = to_device(order, "receiver numbers"), patch = to_device(p, "patches");
}

void add_sources(const Part& part, const Sources& sources, const Receivers& receivers, const Table<float>& table, const V2<double>& spectra) {
  const int n = part.n, first = part.first, nf = int(spectra.extent(0) / 2), nr = int(receivers.depth.extent(0));
  const int s0 = sources.first_of_depth[part.depth0], s1 = sources.first_of_depth[part.depth0 + part.depths];
  const Table<float> T = table;
  const auto Q = spectra;
  const auto S = sources.spectrum;
  const auto dr = receivers.depth, at = receivers.column, patch = receivers.patch;
  const double unit = sources.unit;
  const PairOf pair{sources.place, receivers.place, sources.moment, sources.depth, kFiner * part.a, kFiner * (part.s0 + kTaps / 2 - 1), float(kFiner * part.b), float(1.0 / part.h), part.fine - 4, part.depth0};
  if constexpr (kDevice) {
    // One thread per receiver and frequency; the frequencies of a receiver run side by side.
    Kokkos::parallel_for("add", Kokkos::RangePolicy<Exec, Kokkos::IndexType<long>>(0, long(nr) * n), KOKKOS_LAMBDA(long t) {
      const int iw = int(t % n), j = int(t / n), ir = dr(j);
      const long up = T.stride[3];
      double sum[6] = {};
      for (int s = s0; s < s1; ++s) {
        const Shared p = pair(j, s);
        float u[2][3];
        for (int q = 0; q < 2; ++q) {
          float g[10];
          for (int c = 0; c < 10; ++c) {
            const float* f = &T(iw, q, c, p.node, ir, p.depth);
            g[c] = p.w[0] * f[0] + p.w[1] * f[up] + p.w[2] * f[2 * up] + p.w[3] * f[3 * up];
          }
          u[q][0] = p.n[0] * g[4] + p.n[1] * g[5] + p.n[2] * g[2] + p.n[3] * g[8] + p.n[4] * g[6] + p.n[5] * g[9];
          u[q][1] = p.e[0] * g[4] + p.e[1] * g[5] + p.e[2] * g[2] + p.e[3] * g[8] + p.e[4] * g[6] + p.e[5] * g[9];
          u[q][2] = p.z[0] * g[0] + p.z[1] * g[1] + p.z[2] * g[3] + p.z[3] * g[7];
        }
        const float sr = S(iw, 0, s), si = S(iw, 1, s);
        for (int a = 0; a < 3; ++a) {
          sum[a] += u[0][a] * sr - u[1][a] * si;
          sum[a + 3] += u[0][a] * si + u[1][a] * sr;
        }
      }
      for (int a = 0; a < 3; ++a) {
        Q(first + iw, 3 * at(j) + a) += unit * sum[a];
        Q(first + iw + nf, 3 * at(j) + a) += unit * sum[a + 3];
      }
    });
  } else {
    Kokkos::parallel_for("add", Kokkos::RangePolicy<Exec, Kokkos::Schedule<Kokkos::Dynamic>>(0, patch.extent_int(0) - 1), KOKKOS_LAMBDA(int block) {
      const int j0 = patch(block), nj = patch(block + 1) - j0, ir = dr(j0);
      const long up = T.stride[3], next = T.stride[2], half = T.stride[1];
      double sum[Receivers::kPatch][6][kLanes] = {};
      for (int s = s0; s < s1; ++s) {
        const float *sr = &S(0, 0, s), *si = &S(0, 1, s);
        for (int j = 0; j < nj; ++j) {
          const Shared p = pair(j0 + j, s);
          const float* row = &T(0, 0, 0, p.node, ir, p.depth);
          const float w0 = p.w[0], w1 = p.w[1], w2 = p.w[2], w3 = p.w[3];
          float u[2][3][kLanes];
          for (int q = 0; q < 2; ++q) {
            float g[10][kLanes];
            for (int c = 0; c < 10; ++c) {
              const float *f0 = row + q * half + c * next, *f1 = f0 + up, *f2 = f1 + up, *f3 = f2 + up;
              float* to = g[c];
              FW_SIMD
              for (int i = 0; i < n; ++i) to[i] = w0 * f0[i] + w1 * f1[i] + w2 * f2[i] + w3 * f3[i];
            }
            FW_SIMD
            for (int i = 0; i < n; ++i) {
              u[q][0][i] = p.n[0] * g[4][i] + p.n[1] * g[5][i] + p.n[2] * g[2][i] + p.n[3] * g[8][i] + p.n[4] * g[6][i] + p.n[5] * g[9][i];
              u[q][1][i] = p.e[0] * g[4][i] + p.e[1] * g[5][i] + p.e[2] * g[2][i] + p.e[3] * g[8][i] + p.e[4] * g[6][i] + p.e[5] * g[9][i];
              u[q][2][i] = p.z[0] * g[0][i] + p.z[1] * g[1][i] + p.z[2] * g[3][i] + p.z[3] * g[7][i];
            }
          }
          for (int a = 0; a < 3; ++a) {
            const float *x = u[0][a], *y = u[1][a];
            double *re = sum[j][a], *im = sum[j][a + 3];
            FW_SIMD
            for (int i = 0; i < n; ++i) {
              re[i] += x[i] * sr[i] - y[i] * si[i];
              im[i] += x[i] * si[i] + y[i] * sr[i];
            }
          }
        }
      }
      for (int j = 0; j < nj; ++j)
        for (int a = 0; a < 3; ++a)
          for (int i = 0; i < n; ++i) {
            Q(first + i, 3 * at(j0 + j) + a) += unit * sum[j][a][i];
            Q(first + i + nf, 3 * at(j0 + j) + a) += unit * sum[j][a + 3][i];
          }
    });
  }
}

}  // namespace fwaves
