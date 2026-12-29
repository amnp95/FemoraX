#include "engine/plan.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <thread>

namespace fwaves {
namespace {

// Different depths, sorted; depths closer than a millimetre are one.
std::vector<double> levels(const std::vector<double>& x, std::vector<int>& index) {
  std::vector<double> z;
  for (size_t i = 2; i < x.size(); i += 3) z.push_back(x[i]);
  std::vector<double> u = z;
  std::sort(u.begin(), u.end());
  u.erase(std::unique(u.begin(), u.end(), [](double a, double b) { return b - a < 1e-3; }), u.end());
  index.resize(z.size());
  for (size_t i = 0; i < z.size(); ++i) {
    size_t j = std::lower_bound(u.begin(), u.end(), z[i] - 1e-3) - u.begin();
    while (j + 1 < u.size() && std::fabs(u[j + 1] - z[i]) < std::fabs(u[j] - z[i])) ++j;
    index[i] = int(j);
  }
  return u;
}

// f(0) .. f(n - 1) on the machine's cores (host code: the device build has no OpenMP).
template <class F>
void in_threads(int n, const F& f) {
  std::atomic<int> next{0};
  auto work = [&] {
    for (int i; (i = next++) < n;) f(i);
  };
  std::vector<std::thread> t(std::min<int>(n, std::min(32u, std::max(1u, std::thread::hardware_concurrency()))) - 1);
  for (auto& x : t) x = std::thread(work);
  work();
  for (auto& x : t) x.join();
}

}  // namespace

Plan make_plan(const Job& job) {
  Plan p;
  p.source_depth = levels(job.source, p.depth_of_source);
  p.receiver_depth = levels(job.receiver, p.depth_of_receiver);
  if (p.source_depth.front() < 0 || p.receiver_depth.front() < 0) throw std::runtime_error("a source or a receiver lies above the ground (depth below 0)");

  const int nm = int(job.material.size());
  std::vector<double> top(nm, 0.0);
  for (int i = 1; i < nm; ++i) top[i] = top[i - 1] + job.thickness[i - 1];

  // Planes: every layer boundary, source depth and receiver depth.
  std::vector<double> z{0.0};
  for (int i = 1; i < nm; ++i) z.push_back(top[i]);
  z.insert(z.end(), p.source_depth.begin(), p.source_depth.end());
  z.insert(z.end(), p.receiver_depth.begin(), p.receiver_depth.end());
  std::sort(z.begin(), z.end());
  z.erase(std::unique(z.begin(), z.end(), [](double a, double b) { return b - a < 1e-3; }), z.end());
  auto material_below = [&](double d) {
    int m = 0;
    while (m + 1 < nm && top[m + 1] <= d + 1e-3) ++m;
    return m;
  };
  auto find = [](const std::vector<double>& v, double d) {
    for (size_t i = 0; i < v.size(); ++i)
      if (std::fabs(v[i] - d) < 1e-3) return int(i);
    return -1;
  };
  for (size_t b = 0; b < z.size(); ++b) {
    const int below = material_below(z[b]);
    p.plane.push_back({b ? z[b] - z[b - 1] : 0.0, b ? p.plane.back().below : below, below, find(p.source_depth, z[b]), find(p.receiver_depth, z[b])});
  }

  // Horizontal distances, from bounding boxes for the far end and pair by pair (coarsely) for the near end.
  p.rmin = 1e300;
  double lo[2] = {1e300, 1e300}, hi[2] = {-1e300, -1e300};
  for (int i = 0; i < job.receivers(); ++i)
    for (int a = 0; a < 2; ++a) lo[a] = std::min(lo[a], job.receiver[3 * i + a]), hi[a] = std::max(hi[a], job.receiver[3 * i + a]);
  for (int i = 0; i < job.sources(); ++i) {
    double near2 = 0, far2 = 0;
    for (int a = 0; a < 2; ++a) {
      const double x = job.source[3 * i + a], u = std::max({lo[a] - x, 0.0, x - hi[a]}), v = std::max(std::fabs(lo[a] - x), std::fabs(hi[a] - x));
      near2 += u * u;
      far2 += v * v;
    }
    p.rmin = std::min(p.rmin, std::sqrt(near2));
    p.rmax = std::max(p.rmax, std::sqrt(far2));
  }

  // Closest source and receiver of every pair of depths, in space: point by point, or for many points from the
  // rectangle around the receivers of each depth (never too far).
  const int ns = int(p.source_depth.size()), nrd = int(p.receiver_depth.size());
  std::vector<double> closest(size_t(ns) * nrd, 1e300);
  const bool all = double(job.sources()) * job.receivers() < 2e8;
  std::vector<double> box(4 * nrd);
  for (int r = 0; r < nrd; ++r) box[4 * r] = box[4 * r + 2] = 1e300, box[4 * r + 1] = box[4 * r + 3] = -1e300;
  for (int i = 0; i < job.receivers(); ++i)
    for (int a = 0; a < 2; ++a) {
      double* b = &box[4 * p.depth_of_receiver[i] + 2 * a];
      b[0] = std::min(b[0], job.receiver[3 * i + a]), b[1] = std::max(b[1], job.receiver[3 * i + a]);
    }
  for (int i = 0; i < job.sources(); ++i) {
    const double* x = &job.source[3 * i];
    double* c = &closest[size_t(p.depth_of_source[i]) * nrd];
    for (int j = 0; j < (all ? job.receivers() : nrd); ++j) {
      const int r = all ? p.depth_of_receiver[j] : j;
      double u, v;
      if (all) {
        u = x[0] - job.receiver[3 * j], v = x[1] - job.receiver[3 * j + 1];
      } else {
        const double* b = &box[4 * j];
        u = std::max({b[0] - x[0], 0.0, x[0] - b[1]}), v = std::max({b[2] - x[1], 0.0, x[1] - b[3]});
      }
      const double w = p.receiver_depth[r] - x[2];
      c[r] = std::min(c[r], u * u + v * v + w * w);
    }
  }
  for (double& c : closest) c = std::max(1.0, std::sqrt(c));
  p.closest = *std::min_element(closest.begin(), closest.end());

  // Time axis: from tstart to the end of the output and a tenth more. Waves later than that come back at the start of
  // the axis, made smaller by exp(-sigma period).
  p.origin = job.tstart;
  p.period = 1.1 * job.duration;
  p.sigma = std::log(200.0) / p.period;
  p.frequencies = int(std::ceil(job.fstop * p.period)) + 1;

  // Wavenumber step: the sum over k stands for a ring of sources that repeats every 2 pi / dk; the nearest copies must
  // arrive after the end of the time axis.
  double vpmax = 0, vsmin = 1e300;
  for (const Material& m : job.material) vpmax = std::max(vpmax, m.vp), vsmin = std::min(vsmin, m.vs);
  const double last = std::max(p.origin, 0.0) + p.period;
  p.dk = 2.0 * 3.14159265358979323846 / (p.rmax + vpmax * last);

  // Which wavenumbers matter. Between a source and a receiver depth a wave with k > w / vs fades as
  // exp(-integral of sqrt(k^2 - (w / vs)^2)); it is dropped when that is below exp(-far).
  const double far = std::log(1.0 / job.accuracy) + 9.0, noticeable = std::log(1.0 / job.accuracy) + 1.0;
  p.cut.resize(size_t(p.frequencies) * ns * nrd);
  p.soft.resize(p.cut.size());
  p.far.assign(p.frequencies, 0.0);
  std::vector<double> wide(p.cut.size());
  in_threads(ns * nrd, [&](int pair) {
    const int s = pair / nrd, r = pair % nrd;
    {
      const double a = std::min(p.source_depth[s], p.receiver_depth[r]), b = std::max(p.source_depth[s], p.receiver_depth[r]);
      std::vector<std::pair<double, double>> path;  // the layers in between: thickness, vs
      double slow = std::min({job.material[material_below(a)].vs, job.material[material_below(b)].vs, job.material[material_below(std::max(0.0, a - 2e-3))].vs});
      for (int m = 0; m < nm; ++m) {
        const double t = std::max(a, top[m]), e = m + 1 < nm ? std::min(b, top[m + 1]) : b;
        if (e > t) path.push_back({e - t, job.material[m].vs}), slow = std::min(slow, job.material[m].vs);
      }
      auto fading = [&](double k, double w) {
        double f = 0;
        for (auto& q : path) f += q.first * std::sqrt(std::max(0.0, k * k - w * w / (q.second * q.second)));
        return f;
      };
      auto reach = [&](double w, double target) {  // smallest k that fades by `target`
        double l = 0, h = 1e-3;
        while (fading(h, w) < target && h < 1e4) l = h, h *= 2;
        for (int i = 0; i < 40; ++i) (fading(0.5 * (l + h), w) < target ? l : h) = 0.5 * (l + h);
        return h;
      };
      const double near = closest[size_t(s) * nrd + r];
      for (int i = 0; i < p.frequencies; ++i) {
        const double w = p.omega(i).re, by_itself = reach(w, far), limit = 2.0 * w / slow + 120.0 / near;
        const size_t j = p.at(i, s, r);
        p.cut[j] = std::min(by_itself, limit);
        p.soft[j] = by_itself <= limit ? p.cut[j] : 0.5 * limit;
        wide[j] = std::min(reach(w, noticeable), 1.12 * w / vsmin);
      }
    }
  });
  for (size_t j = 0; j < wide.size(); ++j) p.far[j / (size_t(ns) * nrd)] = std::max(p.far[j / (size_t(ns) * nrd)], wide[j]);
  return p;
}

}  // namespace fwaves
