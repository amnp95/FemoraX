#include "compile/concrete_laws.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace femorax::compile {

namespace {

struct Point {
  double x = 0.0, y = 0.0, d = 0.0, q = 0.0;
};

// OpenSees' class HardeningLaw, its members with their names there.
struct Law {
  std::vector<Point> points;
  double x_tol = 0.0, y_tol = 0.0;
  double fracture_energy = 0.0;
  bool softens = false;
  std::size_t softening_begin = 0;

  void adjust() {
    const double E = points[1].y / points[1].x;
    for (std::size_t i = 1; i < points.size(); ++i) {
      const Point& old = points[i - 1];
      Point& p = points[i];
      double x = p.x, y = p.y, d = p.d;
      if (x <= old.x) x += x_tol;
      if (y < y_tol) y = y_tol;
      if ((y - old.y) / (x - old.x) > E) y = old.y + (x - old.x) * E;
      // The plastic strain and the damage do not fall.
      const double plastic_old = old.d < 1.0 ? old.x - old.y / ((1.0 - old.d) * E) : old.x;
      const double plastic = d < 1.0 ? x - y / ((1.0 - d) * E) : -1.0;
      if (plastic < plastic_old) d = std::min(1.0, std::max(0.0, 1.0 - y / E / (x - plastic_old)));
      if (d < old.d) d = old.d;
      // The slope is at most the damaged stiffness.
      const double secant = (1.0 - d) * E;
      if ((y - old.y) / (x - old.x) > secant) y = secant * (x - plastic_old);
      p = {x, y, d, y / (1.0 - d)};
    }
  }

  // The energy from the peak on: the unloading triangle at the peak, then the area under the falling part, extended to zero
  // stress where the law ends falling.
  void compute_fracture_energy() {
    fracture_energy = 0.0;
    softens = false;
    softening_begin = 0;
    const auto slope = [&](std::size_t i) { return (points[i].y - points[i - 1].y) / (points[i].x - points[i - 1].x); };
    std::size_t first = 1;
    while (first < points.size() && !(slope(first) < 0.0)) ++first;
    if (first == points.size()) return;
    const std::size_t begin = first - 1;
    std::size_t after = first;
    while (after < points.size() && !(slope(after) >= 0.0)) ++after;
    double tail = 0.0;
    if (after == points.size() && points.back().y > 0.0) {
      const Point& last = points.back();
      const double x3 = last.x - last.y / slope(points.size() - 1);
      tail = last.y * (x3 - last.x) / 2.0;
    }
    const double E = points[1].y / points[1].x, unloading = (1.0 - points[begin].d) * E;
    double g = std::pow(points[begin].y, 2) / unloading / 2.0;
    for (std::size_t i = begin + 1; i < after; ++i)
      g += (points[i].x - points[i - 1].x) * (points[i - 1].y + points[i].y) / 2.0;
    fracture_energy = g + tail;
    softens = true;
    softening_begin = begin;
  }

  void regularize(double size, double lch_ref) {
    const double scale = lch_ref / size;
    if (!softens || scale <= 0.0 || scale == 1.0) return;
    const Point peak = points[softening_begin];
    // At least 1 % above the energy of a law that falls straight back down (an element too large for the law).
    const double wanted = std::max(fracture_energy * scale, (peak.y * peak.x / 2.0) * 1.01);
    const double E = points[1].y / points[1].x;
    double stretch = wanted / fracture_energy;
    for (int iter = 0; iter < 10; ++iter) {
      for (std::size_t i = softening_begin + 1; i < points.size(); ++i) {
        Point& p = points[i];
        // The plastic part of the inelastic strain stays.
        double inelastic = std::max(p.x - p.y / E, 0.0);
        const double ratio = inelastic > 0.0 ? (p.x - p.q / E) / inelastic : 0.0;
        p.x = peak.x + (p.x - peak.x) * stretch;
        inelastic = std::max(p.x - p.y / E, 0.0);
        p.q = E * (p.x - inelastic * ratio);
        if (p.q > 0.0) p.d = 1.0 - p.y / p.q;
      }
      adjust();
      compute_fracture_energy();
      if (std::fabs(fracture_energy - wanted) < 1.0e-3 * wanted) break;
      stretch = wanted / fracture_energy;
    }
    adjust();
  }
};

// The damage that leaves the stress y at the total strain x with the plastic strain wanted (or the largest possible one).
double damage_for(double E, double x, double y, double plastic) {
  return 1.0 - y / ((x - std::min(plastic, x - y / E)) * E);
}

// The parabola through (x0, y0) and (x2, y2) with its tangents meeting at (x1, y1), at x.
double bezier3(double x, double x0, double x1, double x2, double y0, double y1, double y2) {
  double A = x0 - 2.0 * x1 + x2;
  if (std::fabs(A) < 1.0e-12) {
    x1 = x1 + 1.0e-6 * (x2 - x0);
    A = x0 - 2.0 * x1 + x2;
  }
  if (A == 0.0) return 0.0;
  const double B = 2.0 * (x1 - x0), C = x0 - x;
  const double t = (std::sqrt(B * B - 4.0 * A * C) - B) / (2.0 * A);
  return (y0 - 2.0 * y1 + y2) * t * t + 2.0 * (y1 - y0) * t + y0;
}

}  // namespace

ConcreteLaws concrete_laws_from_strength(double E, double fc, double ft, double lch_ref) {
  if (!(E > 0.0) || !(fc > 0.0) || ft < 0.0 || lch_ref < 0.0)
    throw std::invalid_argument("concrete laws: E and fc must be positive, ft and the reference size not negative");
  if (ft == 0.0) ft = 0.1 * fc;
  ConcreteLaws laws;
  const double ec = 2 * fc / E;
  double Gt = 0.073 * std::pow(fc, 0.18), Gc = 2 * Gt * (fc * fc) / (ft * ft);
  if (lch_ref == 0.0) {
    const double tension = 0.01 * Gt / (0.5 * ft * (ft / E));
    const double ec1 = fc / E, ec_pl = (ec - ec1) * 0.4 + ec1;
    const double compression = 0.01 * Gc / (0.5 * fc * (ec - ec_pl));
    lch_ref = std::min(compression, tension);
  }
  laws.lch_ref = lch_ref;
  {
    Gt = Gt / lch_ref;
    const double f0 = 0.9 * ft, f1 = ft, e0 = f0 / E, e1 = 1.5 * f1 / E, ep = e1 - f1 / E;
    const double f2 = 0.2 * ft, f3 = 1.0e-3 * ft, w2 = Gt / ft, w3 = 5.0 * w2;
    double e2 = w2 + f2 / E + ep;
    if (e2 <= e1) e2 = 1.001 * e1;
    double e3 = w3 + f3 / E + ep;
    if (e3 <= e2) e3 = 1.001 * e2;
    const double e4 = 10.0 * e3;
    const double plastic[6] = {0.0, 0.0, ep, 0.9 * e2, 0.8 * e3, 0.8 * e3};
    ConcreteLaw& t = laws.tension;
    t.strain = {0.0, e0, e1, e2, e3, e4};
    t.stress = {0.0, f0, f1, f2, f3, f3};
    t.damage.assign(6, 0.0);
    for (std::size_t i = 2; i < 6; ++i) t.damage[i] = damage_for(E, t.strain[i], t.stress[i], plastic[i]);
  }
  {
    Gc = Gc / lch_ref;
    const double fc0 = 0.5 * fc, ec0 = fc0 / E, ec1 = fc / E, fcr = 0.1 * fc, ec_pl = (ec - ec1) * 0.4 + ec1;
    const double Gc1 = 0.5 * fc * (ec - ec_pl), Gc2 = std::max(0.01 * Gc1, Gc - Gc1), ecr = ec + 2.0 * Gc2 / (fc + fcr);
    constexpr int nc = 10;
    ConcreteLaw& c = laws.compression;
    c.strain = {0.0, ec0};
    c.stress = {0.0, fc0};
    std::vector<double> plastic = {0.0, 0.0};
    const double dec = (ec - ec0) / (nc - 1);
    for (int i = 0; i < nc - 1; ++i) {
      const double e = ec0 + (i + 1) * dec;
      c.strain.push_back(e);
      c.stress.push_back(bezier3(e, ec0, ec1, ec, fc0, fc, fc));
      plastic.push_back(plastic.back() + 0.7 * (e - plastic.back()));
    }
    c.strain.insert(c.strain.end(), {ecr, ecr + ec0});
    c.stress.insert(c.stress.end(), {fcr, fcr});
    plastic.push_back(plastic.back() + 0.7 * (ecr - plastic.back()));
    plastic.push_back(plastic.back());
    c.damage.assign(c.strain.size(), 0.0);
    for (std::size_t i = 2; i < c.strain.size(); ++i) c.damage[i] = damage_for(E, c.strain[i], c.stress[i], plastic[i]);
  }
  return laws;
}

HardeningLaw concrete_law(double E, const ConcreteLaw& given, double size, double lch_ref) {
  const std::size_t n = given.strain.size();
  const std::vector<double> damage = given.damage.empty() ? std::vector<double>(n, 0.0) : given.damage;
  if (n == 0 || given.stress.size() != n || damage.size() != n)
    throw std::invalid_argument("concrete law: strains, stresses and damages must have the same number of values, at least one");
  Law law;
  double x_max = 0.0, y_max = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    Point p;
    p.x = std::fabs(given.strain[i]);
    p.y = std::fabs(given.stress[i]);
    p.d = std::min(1.0, std::max(0.0, damage[i]));
    x_max = std::max(x_max, p.x);
    y_max = std::max(y_max, p.y);
    law.points.push_back(p);
  }
  if (x_max == 0.0 || y_max == 0.0) throw std::invalid_argument("concrete law: every strain or every stress is zero");
  if (law.points[0].x > 0.0) {
    if (law.points[0].y == 0.0) law.points[0].y = E * law.points[0].x;
    else law.points.insert(law.points.begin(), Point{});
  } else {
    law.points[0].y = 0.0;
  }
  if (law.points.size() < 2) throw std::invalid_argument("concrete law: at least one point beside the origin is needed");
  if (law.points.size() > static_cast<std::size_t>(kHardeningPoints))
    throw std::invalid_argument("concrete law: more than " + std::to_string(kHardeningPoints) + " points, the origin included");
  law.points[0].d = 0.0;
  law.points[1].y = E * law.points[1].x;
  double dx_min = x_max, dy_min = y_max;
  for (std::size_t i = 1; i < law.points.size(); ++i) {
    const double dx = std::fabs(law.points[i].x - law.points[i - 1].x), dy = std::fabs(law.points[i].y - law.points[i - 1].y);
    if (dx > 0.0) dx_min = std::min(dx, dx_min);
    if (dy > 0.0) dy_min = std::min(dy, dy_min);
  }
  law.x_tol = 1.0e-6 * dx_min;
  law.y_tol = 1.0e-6 * dy_min;
  law.adjust();
  law.compute_fracture_energy();
  if (size > 0.0) law.regularize(size, lch_ref);

  HardeningLaw out;
  out.n = static_cast<int>(law.points.size());
  out.x_tol = law.x_tol;
  out.y_tol = law.y_tol;
  for (std::size_t i = 0; i < law.points.size(); ++i) {
    out.x[i] = law.points[i].x;
    out.y[i] = law.points[i].y;
    out.q[i] = law.points[i].q;
  }
  HardeningLaw::set_slopes(out);
  return out;
}

void set_concrete_laws(PlasticDamageConcrete::Params& p, const ConcreteLaws& laws, double size) {
  p.tension = concrete_law(p.E, laws.tension);
  p.compression = concrete_law(p.E, laws.compression);
  const auto strength = [](const HardeningLaw& law) { return *std::max_element(law.y, law.y + law.n); };
  p.fcft_ratio = std::max(5.0, strength(p.compression) / strength(p.tension));  // before the fit to the element, as OpenSees
  if (size > 0.0) {
    p.tension = concrete_law(p.E, laws.tension, size, laws.lch_ref);
    p.compression = concrete_law(p.E, laws.compression, size, laws.lch_ref);
  }
}

}  // namespace femorax::compile
