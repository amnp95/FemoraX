// How many digits the pass through the layers loses: double against long double (four times the digits on ARM, 19 on x86),
// for random layers, depths and frequencies and wavenumbers up to 100,000 times larger than those of the slowest wave.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// The functions of the finer numbers must be known before the templates that use them.
namespace fwaves {
using Fine = long double;
inline Fine root(Fine x) { return sqrtl(x); }
inline Fine magnitude(Fine x) { return fabsl(x); }
inline Fine select(bool c, Fine a, Fine b) { return c ? a : b; }
inline void exp_cos_sin(Fine re, Fine im, Fine& e, Fine& c, Fine& s) { e = expl(re), c = cosl(im), s = sinl(im); }
}  // namespace fwaves

#include "physics/sweep.hpp"

using namespace fwaves;

namespace {

template <class R>
std::vector<CplxT<R>> run(const std::vector<Plane>& planes, const std::vector<Medium>& media, R k) {
  ReflT<R> rd, below, above;
  std::vector<CplxT<R>> out(kFunctions);
  sweep([&](int i) -> const Plane& { return planes[i]; }, int(planes.size()), [&](int m) -> const Medium& { return media[m]; }, k, 1,
        [&](int) -> ReflT<R>& { return rd; }, [&](int, int) -> ReflT<R>& { return below; }, [&](int) -> ReflT<R>& { return above; },
        [](int) { return true; }, [&](int, int, int c, CplxT<R> v) { out[c] = v; });
  return out;
}

}  // namespace

int main() {
  std::mt19937 generator(1);
  auto between = [&](double a, double b) { return a + (b - a) * (generator() / 4294967296.0); };
  auto spread = [&](double a, double b) { return std::exp(between(std::log(a), std::log(b))); };
  double worst = 0;
  int cases = 0;
  for (int t = 0; t < 30000; ++t) {
    const int n = 2 + int(between(0, 4));
    std::vector<Material> material;
    std::vector<double> top{0.0};
    double slowest = 1e9;
    for (int i = 0; i < n; ++i) {
      const double vs = spread(100, 4000);
      material.push_back({vs * between(1.5, 5), vs, 2000, 100, 50});
      slowest = std::min(slowest, vs);
      if (i) top.push_back(top.back() + spread(5, 1000));
    }
    const double period = spread(10, 1000), w = 2 * 3.14159265358979 * int(between(0, 6)) / period, damping = 6.9 / period;
    const double source = spread(5, 2000), side = between(0, 1) < 0.5 ? -1 : 1;
    const double receiver = between(0, 1) < 0.4 ? 0.0 : source + side * std::min(0.9 * source, spread(5, 500));
    const double k = spread(1, 1e5) * std::hypot(w, damping) / slowest;
    if (k * std::fabs(source - receiver) > 16) continue;  // nothing arrives
    std::vector<double> z = top;
    z.push_back(source), z.push_back(receiver);
    std::sort(z.begin(), z.end());
    z.erase(std::unique(z.begin(), z.end()), z.end());
    std::vector<Plane> planes;
    for (size_t b = 0; b < z.size(); ++b) {
      int m = 0;
      while (m + 1 < n && top[m + 1] <= z[b]) ++m;
      Plane p{b ? z[b] - z[b - 1] : 0.0, m, m, z[b] == source ? 0 : -1, z[b] == receiver ? 0 : -1};
      if (b) p.above = planes.back().below;
      planes.push_back(p);
    }
    std::vector<Medium> media;
    for (const Material& m : material) media.push_back(medium_at(m, {w, -damping}, 6.28));
    const auto a = run<double>(planes, media, k);
    const auto b = run<Fine>(planes, media, Fine(k));
    double error = 0, size = 0;
    for (int c = 0; c < kFunctions; ++c) {
      size = std::max(size, double(sqrtl(abs2(b[c]))));
      error = std::max(error, double(sqrtl(abs2(b[c] - CplxT<Fine>(Fine(a[c].re), Fine(a[c].im))))));
    }
    worst = std::isfinite(error) ? std::max(worst, error / size) : 1e300;
    ++cases;
  }
  std::printf("%d cases, largest relative error %.1e\n", cases, worst);
  return worst < 1e-12 ? 0 : 1;
}
