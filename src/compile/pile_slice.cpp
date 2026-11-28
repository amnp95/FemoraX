#include "compile/pile_slice.hpp"

#include <Eigen/Dense>
#include <Eigen/Sparse>

#include <algorithm>
#include <thread>
#include <exception>
#include <atomic>
#include <cmath>
#include <utility>

#include "compile/pile_interface.hpp"
#include "compile/registry.hpp"
#include "physics/materials/pressure_depend_multi_yield.hpp"
#include "io/h5.hpp"
#include "physics/elements/ssp_brick.hpp"
#include "physics/elements/std_brick.hpp"

namespace femorax::compile {

namespace {

using Mat = PressureIndependMultiYield<20>;

template <class Brick>
typename Brick::Params pimy_params(const PressureIndependMultiYieldInput& soil) {
  typename Brick::Params prm{};
  if (Mat::setup(soil, prm.mat) != Mat::Ok) throw io::ModelError("pile interface: the soil of a slice is not a valid PressureIndependMultiYield material");
  return prm;
}

// The slab solver, for any soil material of a brick (Brick::Params prm with the soil's parameters).
// axial_strain: a uniform strain across the slab imposed first (the slab's depth's geostatic state:
// with the plane's displacements held, an elastic stage step gives sigma_axis = (K + 4 G / 3) strain and
// the others K0 times it), in the material's elastic stage, then the plastic stage; 0: the plastic stage
// from the start (a soil without confinement).
template <class Brick>
PileSlicePush slab_push(const std::vector<std::array<double, 3>>& x, const std::vector<BrickNodes>& bricks, typename Brick::Params prm,
                        double axial_strain, const std::vector<std::int32_t>& section, const std::vector<char>& held, int axis,
                        const std::array<double, 3>& dir, double thickness, const std::vector<double>& steps,
                        const std::vector<double>* load = nullptr, const std::vector<std::int32_t>* measured = nullptr) {
  // With `load` (a force on every DOF for a unit force per length) the steps are forces per length and
  // nothing is moved by hand; without it they are the section's displacements.
  const std::size_t nn = x.size(), ne = bricks.size();
  if (held.size() != nn || axis < 0 || axis > 2 || !(thickness > 0.0)) throw io::ModelError("pile interface: a slice's input is inconsistent");
  using SMat = typename Brick::Material;
  prm.mat.loadStage = axial_strain != 0.0 ? 0 : 1;
  std::vector<char> in_section(nn, 0);
  for (const auto n : section) in_section[static_cast<std::size_t>(n)] = 1;
  std::vector<int> eq(3 * nn, -1);
  int nf = 0;
  for (std::size_t n = 0; n < nn; ++n)
    for (int k = 0; k < 3; ++k)
      if (!held[n] && !in_section[n] && k != axis) eq[3 * n + static_cast<std::size_t>(k)] = nf++;
  std::vector<char> active(ne, 0);
  for (std::size_t e = 0; e < ne; ++e)
    for (const auto n : bricks[e]) active[e] = active[e] || !in_section[static_cast<std::size_t>(n)];
  const std::size_t ns = static_cast<std::size_t>(SMat::NSTATE), ngp = static_cast<std::size_t>(Brick::NGP), per = ngp * ns;
  std::vector<double> committed(ne * per), trial(ne * per);
  for (std::size_t e = 0; e < ne; ++e)
    for (std::size_t g = 0; g < ngp; ++g) SMat::initial_state(prm.mat, Strided<double>{committed.data() + e * per + g * ns, 1});
  trial = committed;
  std::vector<double> u(3 * nn, 0.0), f(3 * nn);
  PileSlicePush out;
  std::vector<Eigen::Triplet<double>> kt;
  // The pattern of the slab's matrix never changes: its ordering is computed once (the same factors).
  Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
  bool analyzed = false;
  // Newton from the current u (and the committed state) to the section's displacement lambda.
  if (axial_strain != 0.0) {  // the geostatic state: every node's displacement across the slab
    double x0 = 1e300;
    for (const auto& p : x) x0 = std::min(x0, p[static_cast<std::size_t>(axis)]);
    for (std::size_t n = 0; n < nn; ++n) u[3 * n + static_cast<std::size_t>(axis)] = axial_strain * (x[n][static_cast<std::size_t>(axis)] - x0);
  }
  const auto solve_to = [&](double lambda) {
    // A confined (sand) slice's push step: an iterate that moves a node by far more than the step itself is
    // diverging, and evaluating the sand there is what costs (PressureDependMultiYield splits a strain into
    // sub-steps of 1e-4 shear and 1e-5 volume, without a bound: thousands per call at a diverging iterate in
    // shallow sand). Such an attempt fails at once and the step is cut, as when Newton runs out.
    double step = 0.0;
    if (!section.empty())
      for (std::size_t k = 0; k < 3; ++k) step = std::max(step, std::abs(lambda * dir[k] - u[3 * static_cast<std::size_t>(section[0]) + k]));
    const double diverging = axial_strain != 0.0 && step > 0.0 ? 10.0 * step : 0.0;
    for (const auto n : section)
      for (std::size_t k = 0; k < 3; ++k)
        if (static_cast<int>(k) != axis) u[3 * static_cast<std::size_t>(n) + k] = lambda * dir[k];
    bool converged = false;
    double reference = 0.0;
    // A confined (sand) slice: PressureDependMultiYield's tangent is not the exact derivative, so Newton
    // converges linearly, and behind the pile the sand goes towards no confinement, where it stalls near
    // 1e-3 of the force: 2e-3 there, enough for a curve that shapes a slider (clay keeps its 1e-9 and 40).
    const int max_it = axial_strain != 0.0 ? 60 : 40;
    const double tol = axial_strain != 0.0 ? 2e-3 : 1e-9;
    for (int it = 0; it < max_it && !converged; ++it) {
      std::fill(f.begin(), f.end(), 0.0);
      kt.clear();
      for (std::size_t e = 0; e < ne; ++e) {
        if (!active[e]) continue;
        double xe[8][3], ue[24], ve[24] = {}, fe[24], Ke[24][24];
        for (std::size_t a = 0; a < 8; ++a)
          for (std::size_t k = 0; k < 3; ++k) {
            xe[a][k] = x[static_cast<std::size_t>(bricks[e][a])][k];
            ue[3 * a + k] = u[3 * static_cast<std::size_t>(bricks[e][a]) + k];
          }
        Brick::template compute<true>(prm, Rayleigh{}, xe, ue, ve, PointArray<const double>{committed.data() + e * per, 1, static_cast<int>(ns)},
                             PointArray<double>{trial.data() + e * per, 1, static_cast<int>(ns)}, fe, Ke);
        for (std::size_t i = 0; i < 24; ++i) {
          const std::size_t gi = 3 * static_cast<std::size_t>(bricks[e][i / 3]) + i % 3;
          f[gi] += fe[i];
          if (eq[gi] < 0) continue;
          for (std::size_t j = 0; j < 24; ++j) {
            const std::size_t gj = 3 * static_cast<std::size_t>(bricks[e][j / 3]) + j % 3;
            if (eq[gj] >= 0) kt.emplace_back(eq[gi], eq[gj], Ke[i][j]);
          }
        }
      }
      Eigen::VectorXd r(nf);
      double reaction = 0.0;
      for (std::size_t g = 0; g < 3 * nn; ++g) {
        if (eq[g] >= 0) r(eq[g]) = f[g] - (load ? lambda * (*load)[g] : 0.0);
        else if (axial_strain == 0.0 || static_cast<int>(g % 3) != axis) reaction += f[g] * f[g];
      }
      if (it == 0) {
        double applied = 0.0;
        if (load)
          for (const double v : *load) applied += lambda * lambda * v * v;
        // A confined slice's reactions hold its geostatic stress, which says nothing about the push: its
        // reference is the push's own first imbalance.
        reference = axial_strain != 0.0 ? std::max({r.norm(), std::sqrt(applied), 1e-9 * std::sqrt(reaction)}) : std::max({r.norm(), std::sqrt(reaction), std::sqrt(applied)});
      }
      if (r.norm() <= tol * std::max(reference, 1e-300)) {
        converged = true;
        break;
      }
      Eigen::SparseMatrix<double> K(nf, nf);
      K.setFromTriplets(kt.begin(), kt.end());
      if (!analyzed) {
        ldlt.analyzePattern(K);
        analyzed = true;
      }
      ldlt.factorize(K);
      ++out.iterations;
      if (ldlt.info() != Eigen::Success) break;
      const Eigen::VectorXd du = ldlt.solve(-r);
      if (diverging > 0.0 && du.cwiseAbs().maxCoeff() > diverging) break;
      for (std::size_t g = 0; g < 3 * nn; ++g)
        if (eq[g] >= 0) u[g] += du(eq[g]);
    }
    return converged;
  };
  if (axial_strain != 0.0) {  // the geostatic state in the elastic stage, then the plastic stage
    if (!solve_to(0.0)) throw io::ModelError("pile interface: a slice's geostatic state did not converge");
    committed = trial;
    prm.mat.loadStage = 1;
    if (!solve_to(0.0)) throw io::ModelError("pile interface: a slice's switch to the plastic stage did not converge");
    committed = trial;
  }
  // A step that does not converge is cut in halves (from the last converged state), up to ten times.
  double reached = 0.0;
  std::vector<double> u_reached = u;
  for (const double target : steps) {
    double to = target;
    int cuts = 0;
    bool failed = false;
    while (true) {
      if (solve_to(to)) {
        committed = trial;
        reached = to;
        u_reached = u;
        if (to == target) break;
        to = target;
      } else {
        u = u_reached;
        ++out.failed_attempts;
        if (++cuts > 10) {
          failed = true;
          break;
        }
        to = 0.5 * (reached + to);
      }
    }
    if (failed) {
      out.complete = false;
      break;
    }
    if (load) {
      double work = 0.0;
      for (std::size_t g = 0; g < 3 * nn; ++g) work += (*load)[g] * u[g];
      out.y.push_back(work / thickness);  // the weighted mean displacement along dir
      out.p.push_back(target);
    } else {
      double force = 0.0;
      for (const auto n : (measured ? *measured : section))
        for (std::size_t k = 0; k < 3; ++k) force += f[3 * static_cast<std::size_t>(n) + k] * dir[k];
      out.y.push_back(target);
      out.p.push_back(force / thickness);
    }
  }
  return out;
}

}  // namespace

PileSlicePush pile_slab_push(const std::vector<std::array<double, 3>>& x, const std::vector<BrickNodes>& bricks,
                             const PressureIndependMultiYieldInput& soil, const std::vector<std::int32_t>& section,
                             const std::vector<char>& held, int axis, const std::array<double, 3>& dir, double thickness,
                             const std::vector<double>& steps, PileSoilElement element, const std::vector<std::int32_t>* measured) {
  if (element == PileSoilElement::SSPbrick) return slab_push<SSPbrick<Mat>>(x, bricks, pimy_params<SSPbrick<Mat>>(soil), 0.0, section, held, axis, dir, thickness, steps, nullptr, measured);
  return slab_push<StdBrick<Mat>>(x, bricks, pimy_params<StdBrick<Mat>>(soil), 0.0, section, held, axis, dir, thickness, steps, nullptr, measured);
}

namespace {

// The soil of a confined slice: the model's material (PressureDependMultiYield) at the vertical
// effective stress sigma_v (compression positive): the axial strain of its elastic stage that gives it.
template <class Brick>
PileSlicePush confined(const io::NDMaterial& soil, double sigma_v, const std::vector<std::array<double, 3>>& x,
                       const std::vector<BrickNodes>& bricks, const std::vector<std::int32_t>& section, const std::vector<char>& held,
                       int axis, const std::array<double, 3>& dir, double thickness, const std::vector<double>& steps,
                       const std::vector<double>* load) {
  typename Brick::Params prm{};
  prm.mat = registry::PressureDependMultiYieldEntry<Brick::Material::MAX_SURFACES>::params(soil);
  const auto& d = std::get<io::PressureDependMultiYieldData>(soil.data);
  const double strain = -sigma_v / (d.refBulkModul + 4.0 * d.refShearModul / 3.0);
  return slab_push<Brick>(x, bricks, prm, strain, section, held, axis, dir, thickness, steps, load);
}

template <template <class> class Elem>
PileSlicePush confined_any(const io::NDMaterial& soil, double sigma_v, const std::vector<std::array<double, 3>>& x,
                           const std::vector<BrickNodes>& bricks, const std::vector<std::int32_t>& section, const std::vector<char>& held,
                           int axis, const std::array<double, 3>& dir, double thickness, const std::vector<double>& steps,
                           const std::vector<double>* load) {
  const auto* d = std::get_if<io::PressureDependMultiYieldData>(&soil.data);
  if (!d) throw io::ModelError("pile interface: a confined slice needs a PressureDependMultiYield soil");
  const int ns = d->noYieldSurf < 0 ? -d->noYieldSurf : d->noYieldSurf;
  if (ns <= 20) return confined<Elem<PressureDependMultiYield<20>>>(soil, sigma_v, x, bricks, section, held, axis, dir, thickness, steps, load);
  return confined<Elem<PressureDependMultiYield<40>>>(soil, sigma_v, x, bricks, section, held, axis, dir, thickness, steps, load);
}

}  // namespace

PileSlicePush pile_slab_push(const std::vector<std::array<double, 3>>& x, const std::vector<BrickNodes>& bricks, const io::NDMaterial& soil,
                             double sigma_v, const std::vector<std::int32_t>& section, const std::vector<char>& held, int axis,
                             const std::array<double, 3>& dir, double thickness, const std::vector<double>& steps, PileSoilElement element) {
  if (element == PileSoilElement::SSPbrick) return confined_any<SSPbrick>(soil, sigma_v, x, bricks, section, held, axis, dir, thickness, steps, nullptr);
  return confined_any<StdBrick>(soil, sigma_v, x, bricks, section, held, axis, dir, thickness, steps, nullptr);
}

PileSlicePush pile_slab_load(const std::vector<std::array<double, 3>>& x, const std::vector<BrickNodes>& bricks, const io::NDMaterial& soil,
                             double sigma_v, const std::vector<PileMeanWeight>& mean, const std::vector<char>& held, int axis,
                             const std::array<double, 3>& dir, double thickness, const std::vector<double>& forces, PileSoilElement element) {
  std::vector<double> load(3 * x.size(), 0.0);
  for (const auto& m : mean)
    for (std::size_t k = 0; k < 3; ++k) load[3 * static_cast<std::size_t>(m.node) + k] += thickness * m.weight * dir[k];
  if (element == PileSoilElement::SSPbrick) return confined_any<SSPbrick>(soil, sigma_v, x, bricks, {}, held, axis, dir, thickness, forces, &load);
  return confined_any<StdBrick>(soil, sigma_v, x, bricks, {}, held, axis, dir, thickness, forces, &load);
}

PileSlicePush pile_slab_load(const std::vector<std::array<double, 3>>& x, const std::vector<BrickNodes>& bricks,
                             const PressureIndependMultiYieldInput& soil, const std::vector<PileMeanWeight>& mean,
                             const std::vector<char>& held, int axis, const std::array<double, 3>& dir, double thickness,
                             const std::vector<double>& forces, PileSoilElement element) {
  std::vector<double> load(3 * x.size(), 0.0);
  for (const auto& m : mean) {
    if (m.node < 0 || static_cast<std::size_t>(m.node) >= x.size()) throw io::ModelError("pile interface: a slice's mean names a node the slab does not have");
    for (std::size_t k = 0; k < 3; ++k) load[3 * static_cast<std::size_t>(m.node) + k] += thickness * m.weight * dir[k];
  }
  if (element == PileSoilElement::SSPbrick) return slab_push<SSPbrick<Mat>>(x, bricks, pimy_params<SSPbrick<Mat>>(soil), 0.0, {}, held, axis, dir, thickness, forces, &load);
  return slab_push<StdBrick<Mat>>(x, bricks, pimy_params<StdBrick<Mat>>(soil), 0.0, {}, held, axis, dir, thickness, forces, &load);
}

std::vector<PileMeanWeight> pile_section_mean(const std::vector<PileSurfacePoint>& points, const std::vector<BrickNodes>& bricks) {
  std::vector<std::pair<std::int32_t, double>> terms;
  double total = 0.0;
  for (const auto& p : points) {
    if (p.brick < 0) continue;
    total += p.weight;
    for (std::size_t a = 0; a < 8; ++a) terms.emplace_back(bricks[static_cast<std::size_t>(p.brick)][a], p.weight * p.N[a]);
  }
  if (!(total > 0.0)) throw io::ModelError("pile interface: a pile section outside every brick has no mean");
  std::sort(terms.begin(), terms.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  std::vector<PileMeanWeight> out;
  for (const auto& t : terms) {
    if (out.empty() || out.back().node != t.first) out.push_back({t.first, 0.0});
    out.back().weight += t.second / total;
  }
  return out;
}

PileSoftening pile_softening(const PileSlicePush& fine, const PileSlicePush& coarse) {
  // Both start with a small, elastic step. The coarse displacement at the fine curve's forces by
  // interpolation (beyond the coarse curve's last force: its last secant).
  if (fine.y.size() < 2 || coarse.y.size() < 2) throw io::ModelError("pile interface: a softening curve needs two points or more of each slice");
  const double elastic = fine.y[0] / fine.p[0] - coarse.y[0] / coarse.p[0];
  if (!(elastic > 0.0)) throw io::ModelError("pile interface: the fine slice is not softer than the coarse one");
  PileSoftening out;
  for (std::size_t i = 0; i < fine.p.size(); ++i) {
    const double p = fine.p[i];
    std::size_t j = 1;
    while (j + 1 < coarse.p.size() && coarse.p[j] < p) ++j;
    double yc;
    if (p <= coarse.p[0]) yc = coarse.y[0] * p / coarse.p[0];
    else if (p > coarse.p.back()) yc = coarse.y.back() * p / coarse.p.back();
    else yc = coarse.y[j - 1] + (coarse.y[j] - coarse.y[j - 1]) * (p - coarse.p[j - 1]) / (coarse.p[j] - coarse.p[j - 1]);
    out.p.push_back(p);
    out.factor.push_back((fine.y[i] / p - yc / p) / elastic);
  }
  return out;
}

namespace {

// One or two sections of diameter 1 pushed together along x through a 24 x 16 slab of bricks of 2
// (lengths in diameters; the soil's moduli and cohesion as given: the result's forces are per length
// and per diameter), the small bricks a sixth of the diameter; the force on the first section.
PileSlicePush push_unit_sections(const PressureIndependMultiYieldInput& soil, const std::vector<std::array<double, 2>>& centres,
                                 const std::vector<double>& steps) {
  const int nx = 12, ny = 8;
  const double b = 2.0, R = 0.5, h_near = 1.0 / 6.0;
  std::vector<std::array<double, 3>> x;
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny; ++j)
      for (int k = 0; k <= 1; ++k) x.push_back({b * i, b * j, b * k});
  std::vector<BrickNodes> bricks;
  const auto id = [&](int i, int j, int k) { return static_cast<std::int32_t>((i * (ny + 1) + j) * 2 + k); };
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      bricks.push_back({id(i, j, 0), id(i + 1, j, 0), id(i + 1, j + 1, 0), id(i, j + 1, 0), id(i, j, 1), id(i + 1, j, 1), id(i + 1, j + 1, 1), id(i, j + 1, 1)});
  std::vector<Brick8> geo(bricks.size());
  for (std::size_t e = 0; e < geo.size(); ++e)
    for (std::size_t a = 0; a < 8; ++a) geo[e][a] = x[static_cast<std::size_t>(bricks[e][a])];
  const BrickSearch search(geo);
  std::vector<std::int32_t> patch(bricks.size());
  for (std::size_t e = 0; e < patch.size(); ++e) patch[e] = static_cast<std::int32_t>(e);
  const BrickSheets sheets = brick_sheets(bricks);
  PatchCutOptions opt;
  opt.h_near = h_near;
  opt.h_along = b;
  std::vector<std::vector<double>> cuts;
  std::vector<std::vector<Point3>> piles;
  for (const auto& c : centres) {
    piles.push_back({{c[0], c[1], b}, {c[0], c[1], 0.0}});
    auto pts = pile_surface_points(piles.back(), R, 12, 3);
    locate_surface_points(search, pts);
    const auto own = patch_cuts(x, bricks, patch, sheets, piles.back(), R, pts, opt);
    cuts = cuts.empty() ? own : merge_patch_cuts(cuts, own, 0.45 * h_near / b);
  }
  const PatchRefinement r = refine_patch(x, bricks, patch, sheets, cuts);
  std::vector<std::int32_t> section, first;
  for (std::size_t i = 0; i < piles.size(); ++i)
    for (const auto& t : pile_tied_nodes(r.x, piles[i], R, 0.25 * pile_small_brick(R, h_near) + 1e-9)) {
      section.push_back(t.node);
      if (i == 0) first.push_back(t.node);
    }
  std::vector<char> held(r.x.size(), 0);
  for (std::size_t n = 0; n < r.x.size(); ++n)
    held[n] = r.x[n][0] < 1e-9 || r.x[n][0] > b * nx - 1e-9 || r.x[n][1] < 1e-9 || r.x[n][1] > b * ny - 1e-9;
  return slab_push<StdBrick<Mat>>(r.x, r.bricks, pimy_params<StdBrick<Mat>>(soil), 0.0, section, held, 2, {1.0, 0.0, 0.0}, b, steps, nullptr, &first);
}

// The displacement at a force on a curve (beyond its end: the end's secant).
double displacement_at(const PileSlicePush& c, double p) {
  if (p <= c.p.front()) return c.y.front() * p / c.p.front();
  for (std::size_t i = 1; i < c.p.size(); ++i)
    if (c.p[i] >= p) return c.y[i - 1] + (c.y[i] - c.y[i - 1]) * (p - c.p[i - 1]) / (c.p[i] - c.p[i - 1]);
  return c.y.back() * p / c.p.back();
}

}  // namespace

PileNeighbourTable pile_neighbour_table(const PressureIndependMultiYieldInput& soil, const std::vector<double>& spacings,
                                        const std::vector<double>& forces) {
  if (spacings.empty() || forces.empty() || !std::is_sorted(spacings.begin(), spacings.end()) || !std::is_sorted(forces.begin(), forces.end()) ||
      spacings.front() < 1.5 || spacings.back() > 8.0 || forces.front() <= 0.0)
    throw io::ModelError("pile interface: a neighbour table needs rising spacings between 1.5 and 8 diameters and rising positive forces");
  // Displacements in diameters: a small elastic step, then to 7 % of the diameter.
  std::vector<double> steps{1e-7};
  for (int i = 1; i <= 24; ++i) steps.push_back(0.07 * (i / 24.0) * (i / 24.0));
  const double cx = 12.0, cy = 8.0;
  // The single section and each pair are independent slab problems: solved in threads (the same
  // results for any number of threads).
  std::vector<PileSlicePush> pushes(spacings.size() + 1);
  std::vector<std::exception_ptr> errors(pushes.size());
  std::atomic<std::size_t> next{0};
  const auto worker = [&]() {
    for (std::size_t j = next++; j < pushes.size(); j = next++) {
      try {
        if (j == 0) pushes[0] = push_unit_sections(soil, {{cx, cy}}, steps);
        else pushes[j] = push_unit_sections(soil, {{cx - 0.5 * spacings[j - 1], cy}, {cx + 0.5 * spacings[j - 1], cy}}, steps);
      } catch (...) {
        errors[j] = std::current_exception();
      }
    }
  };
  {
    const unsigned nt = std::max(1u, std::min<unsigned>(std::thread::hardware_concurrency(), static_cast<unsigned>(pushes.size())));
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < nt; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
  }
  for (const auto& e : errors)
    if (e) std::rethrow_exception(e);
  const PileSlicePush& single = pushes[0];
  if (single.y.size() < 2) throw io::ModelError("pile interface: the slice of a neighbour table did not converge");
  PileNeighbourTable out;
  out.spacing = spacings;
  out.force = forces;
  for (std::size_t si = 0; si < spacings.size(); ++si) {
    const PileSlicePush& pair = pushes[si + 1];
    if (pair.y.size() < 2) throw io::ModelError("pile interface: the slice of a neighbour table did not converge");
    const double elastic = (pair.y[0] / pair.p[0]) / (single.y[0] / single.p[0]);
    for (const double f : forces) {
      // Forces per length over cohesion x diameter (the diameter is 1 here); not beyond what both curves reach.
      const double p = std::min({f * soil.cohesi, single.p.back(), pair.p.back()});
      out.factor.push_back(displacement_at(pair, p) / displacement_at(single, p) / elastic);
    }
  }
  return out;
}

PileSoilBlock::PileSoilBlock(std::vector<std::array<double, 3>> x, std::vector<BrickNodes> bricks,
                             const PressureIndependMultiYieldInput& soil, std::vector<char> skip)
    : PileSoilBlock(std::move(x), std::move(bricks), std::vector<PressureIndependMultiYieldInput>{soil}, {}, std::move(skip)) {}

PileSoilBlock::PileSoilBlock(std::vector<std::array<double, 3>> x, std::vector<BrickNodes> bricks,
                             const std::vector<PressureIndependMultiYieldInput>& soils, std::vector<int> soil_of, std::vector<char> skip)
    : x_(std::move(x)), bricks_(std::move(bricks)), skip_(std::move(skip)), soil_of_(std::move(soil_of)) {
  if (skip_.empty()) skip_.assign(bricks_.size(), 0);
  if (soil_of_.empty()) soil_of_.assign(bricks_.size(), 0);
  if (skip_.size() != bricks_.size() || soil_of_.size() != bricks_.size())
    throw io::ModelError("pile interface: a soil block's skip or soil list does not have its bricks' size");
  params_.resize(soils.size());
  for (std::size_t i = 0; i < soils.size(); ++i) {
    if (Mat::setup(soils[i], params_[i].mat) != Mat::Ok) throw io::ModelError("pile interface: the soil of a block is not a valid PressureIndependMultiYield material");
    params_[i].mat.loadStage = 1;
  }
  for (const int k : soil_of_)
    if (k < 0 || static_cast<std::size_t>(k) >= soils.size()) throw io::ModelError("pile interface: a soil block's brick names a soil it does not have");
  const std::size_t ns = static_cast<std::size_t>(Mat::NSTATE);
  committed_.assign(bricks_.size() * 8 * ns, 0.0);
  for (std::size_t e = 0; e < bricks_.size(); ++e)
    for (std::size_t g = 0; g < 8; ++g)
      Mat::initial_state(params_[static_cast<std::size_t>(soil_of_[e])].mat, Strided<double>{committed_.data() + (8 * e + g) * ns, 1});
  trial_ = committed_;
}

void PileSoilBlock::evaluate(const std::vector<double>& u, std::vector<double>& f, std::vector<PileTriplet>* tangent) {
  using Brick = StdBrick<Mat>;
  const std::size_t ns = static_cast<std::size_t>(Mat::NSTATE), per = 8 * ns;
  if (u.size() != 3 * x_.size() || f.size() != 3 * x_.size()) throw io::ModelError("pile interface: a soil block evaluated with vectors of another size");
  for (std::size_t e = 0; e < bricks_.size(); ++e) {
    if (skip_[e]) continue;
    double xe[8][3], ue[24], ve[24] = {}, fe[24], Ke[24][24];
    for (std::size_t a = 0; a < 8; ++a)
      for (std::size_t k = 0; k < 3; ++k) {
        xe[a][k] = x_[static_cast<std::size_t>(bricks_[e][a])][k];
        ue[3 * a + k] = u[3 * static_cast<std::size_t>(bricks_[e][a]) + k];
      }
    Brick::compute<true>(params_[static_cast<std::size_t>(soil_of_[e])], Rayleigh{}, xe, ue, ve, PointArray<const double>{committed_.data() + e * per, 1, static_cast<int>(ns)},
                         PointArray<double>{trial_.data() + e * per, 1, static_cast<int>(ns)}, fe, Ke);
    for (std::size_t i = 0; i < 24; ++i) {
      const auto gi = 3 * bricks_[e][i / 3] + static_cast<std::int32_t>(i % 3);
      f[static_cast<std::size_t>(gi)] += fe[i];
      if (!tangent) continue;
      for (std::size_t j = 0; j < 24; ++j) tangent->push_back({gi, 3 * bricks_[e][j / 3] + static_cast<std::int32_t>(j % 3), Ke[i][j]});
    }
  }
}

void pile_slider_chain(const PileSoftening& curve, double cohesion_times_diameter, double tributary, double missing_flexibility,
                       double neighbour, SliderChain<kPileSliderParts>::Params& chain) {
  if (curve.p.size() < 2 || curve.p.size() != curve.factor.size() || !(cohesion_times_diameter > 0.0) || !(tributary > 0.0) ||
      !(missing_flexibility > 0.0) || !(neighbour > 0.0))
    throw io::ModelError("pile interface: a slider's chain needs a softening curve and positive sizes");
  // Forces per length over cohesion x diameter at which parts join.
  static constexpr double xk[kPileSliderParts + 1] = {0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 19.0};
  const auto factor_at = [&](double p) {
    if (p <= curve.p.front()) return curve.factor.front();
    for (std::size_t i = 1; i < curve.p.size(); ++i)
      if (curve.p[i] >= p) return curve.factor[i - 1] + (curve.factor[i] - curve.factor[i - 1]) * (p - curve.p[i - 1]) / (curve.p[i] - curve.p[i - 1]);
    return curve.factor.back();
  };
  double force[kPileSliderParts + 1], stretch[kPileSliderParts + 1];
  for (int k = 0; k <= kPileSliderParts; ++k) {
    const double p = xk[k] * cohesion_times_diameter;
    force[k] = p * tributary;
    stretch[k] = std::max(neighbour * factor_at(p) - 1.0, 0.0) * missing_flexibility * force[k];  // beyond the elastic spring
  }
  double before = 0.0;
  for (int k = 0; k < kPileSliderParts; ++k) {
    const double slope = (stretch[k + 1] - stretch[k]) / (force[k + 1] - force[k]);
    chain.c[k] = std::max(slope - before, 0.0);
    chain.lam[k] = force[k];
    before += chain.c[k];
  }
}

double pile_neighbour_factor(const PileNeighbourTable& t, double spacing, double force, double cos2) {
  const std::size_t ns = t.spacing.size(), nf = t.force.size();
  if (ns == 0 || nf == 0 || t.factor.size() != ns * nf) throw io::ModelError("pile interface: an empty neighbour table");
  if (spacing >= t.spacing.back() || !(cos2 > 0.0)) return 1.0;
  const auto along_force = [&](std::size_t i) {
    if (force <= t.force.front()) return t.factor[i * nf];
    if (force >= t.force.back()) return t.factor[i * nf + nf - 1];
    std::size_t j = 1;
    while (t.force[j] < force) ++j;
    const double w = (force - t.force[j - 1]) / (t.force[j] - t.force[j - 1]);
    return (1.0 - w) * t.factor[i * nf + j - 1] + w * t.factor[i * nf + j];
  };
  double value;
  if (spacing <= t.spacing.front()) {
    value = along_force(0);
  } else {
    std::size_t i = 1;
    while (t.spacing[i] < spacing) ++i;
    const double w = (spacing - t.spacing[i - 1]) / (t.spacing[i] - t.spacing[i - 1]);
    value = (1.0 - w) * along_force(i - 1) + w * along_force(i);
  }
  return std::pow(std::max(value, 1.0), std::min(cos2, 1.0));
}

}  // namespace femorax::compile