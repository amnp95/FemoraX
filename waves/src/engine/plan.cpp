#include "engine/plan.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "engine/threads.hpp"

namespace fwaves {
namespace {

constexpr double kSame = 1e-3;  // depths closer than a millimetre are one
constexpr double kBump = 4 * kPi;  // shape of the low-pass filter: it rings for kBump / (pi (fstop - fmax)) before and after

std::vector<double> levels(const std::vector<double>& x, std::vector<int>& index) {
  std::vector<double> z;
  for (size_t i = 2; i < x.size(); i += 3) z.push_back(x[i]);
  std::vector<double> u = z;
  std::sort(u.begin(), u.end());
  u.erase(std::unique(u.begin(), u.end(), [](double a, double b) { return b - a < kSame; }), u.end());
  index.resize(z.size());
  for (size_t i = 0; i < z.size(); ++i) {
    size_t j = std::lower_bound(u.begin(), u.end(), z[i] - kSame) - u.begin();
    while (j + 1 < u.size() && std::fabs(u[j + 1] - z[i]) < std::fabs(u[j] - z[i])) ++j;
    index[i] = int(j);
  }
  return u;
}

int material_below(const std::vector<double>& top, double depth) {
  int m = 0;
  while (m + 1 < int(top.size()) && top[m + 1] <= depth + kSame) ++m;
  return m;
}

// Smallest distance in space between a source and a receiver for every pair of depths: point by point, or for many
// points from the rectangle around the receivers of each depth (never too far). Also the range of horizontal distances.
void distances(const Job& job, Plan& p) {
  const int ns = int(p.source_depth.size()), nr = int(p.receiver_depth.size());
  p.closest.assign(size_t(ns) * nr, 1e300);
  std::vector<double> box(4 * nr);
  for (int r = 0; r < nr; ++r) box[4 * r] = box[4 * r + 2] = 1e300, box[4 * r + 1] = box[4 * r + 3] = -1e300;
  for (int i = 0; i < job.receivers(); ++i)
    for (int a = 0; a < 2; ++a) {
      double* b = &box[4 * p.depth_of_receiver[i] + 2 * a];
      b[0] = std::min(b[0], job.receiver[3 * i + a]), b[1] = std::max(b[1], job.receiver[3 * i + a]);
    }
  const bool all = double(job.sources()) * job.receivers() < 5e7;
  p.rmin = 1e300;
  for (int i = 0; i < job.sources(); ++i) {
    const double* x = &job.source[3 * i];
    double* c = &p.closest[size_t(p.depth_of_source[i]) * nr];
    for (int r = 0; r < nr; ++r) {
      const double *b = &box[4 * r], w = p.receiver_depth[r] - x[2];
      const double u = std::max({b[0] - x[0], 0.0, x[0] - b[1]}), v = std::max({b[2] - x[1], 0.0, x[1] - b[3]});
      const double e = std::max(std::fabs(b[0] - x[0]), std::fabs(b[1] - x[0])), f = std::max(std::fabs(b[2] - x[1]), std::fabs(b[3] - x[1]));
      p.rmax = std::max(p.rmax, std::sqrt(e * e + f * f));
      if (!all) c[r] = std::min(c[r], u * u + v * v + w * w), p.rmin = std::min(p.rmin, std::sqrt(u * u + v * v));
    }
    if (!all) continue;
    for (int j = 0; j < job.receivers(); ++j) {
      const int r = p.depth_of_receiver[j];
      const double u = x[0] - job.receiver[3 * j], v = x[1] - job.receiver[3 * j + 1], w = x[2] - p.receiver_depth[r];
      c[r] = std::min(c[r], u * u + v * v + w * w), p.rmin = std::min(p.rmin, std::sqrt(u * u + v * v));
    }
  }
  for (double& c : p.closest) c = std::max(1.0, std::sqrt(c));
}

}  // namespace

std::vector<Plane> Plan::planes(int first, int last) const {
  std::vector<double> z = layer_top;
  z.insert(z.end(), source_depth.begin() + first, source_depth.begin() + last);
  z.insert(z.end(), receiver_depth.begin(), receiver_depth.end());
  std::sort(z.begin(), z.end());
  z.erase(std::unique(z.begin(), z.end(), [](double a, double b) { return b - a < kSame; }), z.end());
  std::vector<Plane> plane;
  int s = first, r = 0;
  for (size_t b = 0; b < z.size(); ++b) {
    Plane p{b ? z[b] - z[b - 1] : 0.0, 0, material_below(layer_top, z[b]), -1, -1};
    p.above = b ? plane.back().below : p.below;
    if (s < last && source_depth[s] - z[b] < kSame) p.source = s++ - first;
    if (r < int(receiver_depth.size()) && receiver_depth[r] - z[b] < kSame) p.receiver = r++;
    plane.push_back(p);
  }
  return plane;
}

// The sum over k stands for rings of sources around the real one, 2 pi / (step of k) apart. Their waves must arrive after
// the end of the time axis. What has the wavenumber k at the frequency w runs with a slowness k / w, and no ray is faster
// than that: its time is slowness times distance plus something positive. So the step may grow with k, up to the slowest
// wave. Beyond it nothing travels and a ring is felt at once: there they must simply be far away.
Plan::Steps Plan::steps(int last) const {
  const double w = 2 * kPi * std::max(last, 1) / period, slowest = w / vsmin;
  if (last < kSlow) return {(rmax + 4 * vpmax * latest) / (2 * kPi), 0.0, 1.0, 1.0, 1.0};
  return {rmax / (2 * kPi), 1.1 * w * latest / (2 * kPi), w / vpmax, 1.6 * slowest, 0.1 * slowest};
}

Plan make_plan(const Job& job) {
  Plan p;
  p.source_depth = levels(job.source, p.depth_of_source);
  p.receiver_depth = levels(job.receiver, p.depth_of_receiver);
  if (p.source_depth.front() < 0 || p.receiver_depth.front() < 0) throw std::runtime_error("a source or a receiver lies above the ground (depth below 0)");
  const int nm = int(job.material.size()), ns = int(p.source_depth.size()), nr = int(p.receiver_depth.size());
  p.layer_top.assign(nm, 0.0);
  for (int i = 1; i < nm; ++i) p.layer_top[i] = p.layer_top[i - 1] + job.thickness[i - 1];
  distances(job, p);

  // Time axis: from tstart to the end of the output and some more. Waves later than that come back at the start of the
  // axis, made smaller by exp(-sigma period). What lies before the start comes back at the end, made larger by as much:
  // the low-pass filter rings before the first wave, for a time of a few times 1 / (its width).
  p.origin = job.tstart;
  p.period = job.duration + std::max(0.1 * job.duration, job.fstop > job.fmax ? kBump / kPi / (job.fstop - job.fmax) : 0.0);
  p.sigma = std::log(1000.0) / p.period;
  p.frequencies = int(std::ceil(job.fstop * p.period)) + 1;

  // The low-pass filter from fmax to fstop: the running sum of the bump r^2 I2(b r), r^2 = 1 - x^2, which starts and ends
  // smoothly. Its ringing is over after the time that the axis has to spare. The frequencies are damped, f - i e, so the filter is needed there too: H - i e H' - e^2 / 2 H''.
  // Without that the motion between fmax and fstop would depend on the length of the record.
  p.fade.assign(p.frequencies, Cplx(1.0));
  if (job.fstop > job.fmax) {
    constexpr int n = 2000;
    std::vector<double> sum(n + 1, 0.0);
    for (int i = 0; i < n; ++i) {
      const double x = (2.0 * i + 1.0 - n) / n;
      sum[i + 1] = sum[i] + (1 - x * x) * std::cyl_bessel_i(2.0, kBump * std::sqrt(1 - x * x));
    }
    for (int i = 0; i < p.frequencies; ++i) {
      const double x = std::clamp((i / p.period - job.fmax) / (job.fstop - job.fmax), 0.0, 1.0) * n;
      const int j = std::min(int(x), n - 1);
      p.fade[i] = Cplx(1.0 - (sum[j] + (x - j) * (sum[j + 1] - sum[j])) / sum[n]);
      const double y = 2 * x / n - 1, q = 1 - y * y;  // the bump over -1 .. 1
      if (q <= 0) continue;
      const double e = p.sigma / (2 * kPi) * 2 / (job.fstop - job.fmax), r = std::sqrt(q), unit = 0.5 * n / sum[n];
      p.fade[i] = p.fade[i] + unit * Cplx{-0.5 * e * e * kBump * y * r * std::cyl_bessel_i(1.0, kBump * r), e * q * std::cyl_bessel_i(2.0, kBump * r)};
    }
  }

  p.vsmin = 1e300;
  for (const Material& m : job.material) p.vpmax = std::max(p.vpmax, m.vp), p.vsmin = std::min(p.vsmin, m.vs);
  p.latest = std::max(p.origin, 0.0) + 1.3 * p.period;  // a little more than needed: the later, the weaker

  // Which wavenumbers matter. Between a source and a receiver depth a wave with k > w / vs fades as
  // exp(-integral of sqrt(k^2 - (w / vs)^2)); it is dropped when that is below exp(-gone). The limits are smooth in
  // frequency: they are found at some frequencies and straight in between, with a little to spare.
  const double gone = std::log(1.0 / job.accuracy) + 11.0, noticeable = std::log(1.0 / job.accuracy) + 1.0;
  const int nf = p.frequencies, step = std::max(1, (nf - 1) / 60);
  p.cut.resize(size_t(nf) * ns * nr);
  p.soft.resize(p.cut.size());
  std::vector<double> wide(p.cut.size());
  in_threads(ns * nr, 32, [&](int pair) {
    const int s = pair / nr, r = pair % nr;
    const double a = std::min(p.source_depth[s], p.receiver_depth[r]), b = std::max(p.source_depth[s], p.receiver_depth[r]);
    std::vector<std::pair<double, double>> path;  // the layers in between: thickness, vs
    double slow = std::min({job.material[material_below(p.layer_top, a)].vs, job.material[material_below(p.layer_top, b)].vs,
                            job.material[material_below(p.layer_top, std::max(0.0, a - 2 * kSame))].vs});
    for (int m = 0; m < nm; ++m) {
      const double t = std::max(a, p.layer_top[m]), e = m + 1 < nm ? std::min(b, p.layer_top[m + 1]) : b;
      if (e > t) path.push_back({e - t, job.material[m].vs}), slow = std::min(slow, job.material[m].vs);
    }
    auto reach = [&](double w, double target) {  // smallest k that fades by `target`
      auto fading = [&](double k) {
        double f = 0;
        for (auto& q : path) f += q.first * std::sqrt(std::max(0.0, k * k - w * w / (q.second * q.second)));
        return f;
      };
      double l = 0, h = 1e-3;
      while (fading(h) < target && h < 1e4) l = h, h *= 2;
      for (int i = 0; i < 20; ++i) (fading(0.5 * (l + h)) < target ? l : h) = 0.5 * (l + h);
      return h;
    };
    const double near = p.closest[size_t(s) * nr + r];
    double last_gone = 0, last_noticeable = 0, next_gone = 0, next_noticeable = 0;
    for (int i = 0; i < nf; ++i) {
      if (i % step == 0) {
        if (i == 0) next_gone = reach(0.0, gone), next_noticeable = reach(0.0, noticeable);
        last_gone = next_gone, last_noticeable = next_noticeable;
        const double w = 2 * kPi * (i + step) / p.period;
        next_gone = reach(w, gone), next_noticeable = reach(w, noticeable);
      }
      const double t = double(i % step) / step, w = 2 * kPi * i / p.period;
      // At nearly the same depth nothing fades: the sum is faded out behind the slowest wave, over 100 / (closest distance).
      const double by_itself = 1.01 * ((1 - t) * last_gone + t * next_gone), waves = 1.5 * w / slow, limit = waves + 100.0 / near;
      const size_t j = p.at(i, s, r);
      p.cut[j] = std::min(by_itself, limit);
      p.soft[j] = by_itself <= limit ? p.cut[j] : waves;
      wide[j] = std::min(1.01 * ((1 - t) * last_noticeable + t * next_noticeable), 1.12 * w / p.vsmin);
    }
  });
  p.far.assign(size_t(nf) * ns, 0.0);
  for (size_t j = 0; j < wide.size(); ++j) p.far[j / nr] = std::max(p.far[j / nr], wide[j]);
  return p;
}

}  // namespace fwaves
