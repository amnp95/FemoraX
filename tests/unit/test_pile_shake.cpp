// The pile-soil interface under shaking, through the real solver (docs/design.md, "Embedded piles",
// step 10): a 0.6 m pile, 3 m long with a free tip, at the centre of a 3 x 3 x 5 box of clay (1 m bricks,
// sides and bottom fixed), the box shaken at its base along x (UniformExcitation), CentralDifference.
//   - the method: the box's own bricks, the pile joined to them by the setup's spring (run_model sets
//     the interface up);
//   - the reference: a fine FemoraX model of the same box, its bricks refined around the pile (small
//     bricks of R / 2 across it), the pile's beams tied to the small nodes inside its circle (weighted
//     DOFs: each tied node follows the pile's cross-section as the beam's cubic shape), the bricks inside
//     the pile left out;
//   - also the rigid tie: the coarse box with each pile node tied to the brick it stands in (the
//     embedded-node tie, `-rot`), the stiff connection the method replaces.
// The pile head's displacement history (relative to the base) against the reference's. Elastic clay
// and yielding clay. Measurements (release build).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "compile/pile_interface.hpp"
#include "compile/pile_patch.hpp"
#include "compile/embedded_beam_interface.hpp"
#include "compile/pile_setup.hpp"
#include "compile/pile_table.hpp"
#include "exec/explicit_analysis.hpp"
#include "exec/runtime.hpp"

namespace {

namespace fs = std::filesystem;
using femorax::io::Model;
using namespace femorax::compile;

// The box (set by each test; odd sizes put the pile at the centre of the middle brick column).
int nx = 3, ny = 3, nz = 5;
double pulse = 0.25;  // the base pulse's period
std::vector<double> pile_dx = {0.0};
double brick = 1.0;  // the coarse bricks' size
bool distort = false;
int pile_segs = 6;  // the pile's segments of 0.5 m
double ff_x = 1.0, ff_y = 1.0;
bool net_pile_density = false;  // the coarse models' pile with rho_pile - rho_soil (their bricks keep the soil where the pile stands)  // the soil node recorded as the far field (m)
bool sand = false;  // the yielding soil is PressureDependMultiYield (medium dense sand, drained) with gravity first
bool implicit = false;  // Newmark with Newton (OpenSees' path) instead of CentralDifference
double settle_seconds = 0.0;  // sand, explicit: after the switch to plastic, this long with no shaking before the pulse  // the interior nodes moved by up to 0.12 bricks (smooth fields)  // the piles' x offsets from the box's centre (a group: several)
constexpr double R = 0.3, Esoil = 30.0e3, nusoil = 0.3, rho_soil = 2.0, Ep = 30.0e6, rho_pile = 2.5, su = 30.0;
constexpr std::int32_t kPileNode = 100000, kPileElem = 90000;

std::vector<std::array<double, 3>> grid_x() {
  std::vector<std::array<double, 3>> x;
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny; ++j)
      for (int k = 0; k <= nz; ++k) {
        std::array<double, 3> p{brick * i, brick * j, brick * k};
        if (distort && i > 0 && i < nx && j > 0 && j < ny && k > 0 && k < nz)
          p = {p[0] + 0.12 * brick * std::sin(1.3 * k + 0.7 * j), p[1] - 0.10 * brick * std::cos(1.1 * k + 0.9 * i), p[2] + 0.08 * brick * std::sin(1.7 * i + 1.2 * j)};
        x.push_back(p);
      }
  return x;
}
std::vector<BrickNodes> grid_bricks() {
  std::vector<BrickNodes> b;
  const auto id = [](int i, int j, int k) { return static_cast<std::int32_t>((i * (ny + 1) + j) * (nz + 1) + k); };
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k)
        b.push_back({id(i, j, k), id(i + 1, j, k), id(i + 1, j + 1, k), id(i, j + 1, k), id(i, j, k + 1), id(i + 1, j, k + 1), id(i + 1, j + 1, k + 1), id(i, j + 1, k + 1)});
  return b;
}
std::vector<Point3> pile_nodes(std::size_t pile = 0) {
  std::vector<Point3> p;
  for (int a = 0; a <= pile_segs; ++a) p.push_back({0.5 * nx * brick + pile_dx[pile] + (brick < 1.0 ? 0.25 : 0.0), 0.5 * ny * brick + (brick < 1.0 ? 0.25 : 0.0), nz * brick - 0.5 * a});
  return p;
}
std::int32_t pile_node_tag(std::size_t pile, std::size_t a) { return kPileNode + 100 * static_cast<std::int32_t>(pile) + static_cast<std::int32_t>(a); }
bool on_side(const std::array<double, 3>& p) {
  return p[0] < 1e-9 || p[0] > nx * brick - 1e-9 || p[1] < 1e-9 || p[1] > ny * brick - 1e-9 || p[2] < 1e-9;
}

// Soil (tag 1), the pile's section (tag 2), the pile's beams and nodes; the soil's nodes and bricks
// given (node tags 1.. in order).
Model base_model(const std::vector<std::array<double, 3>>& x, const std::vector<BrickNodes>& bricks, const std::vector<char>* skip, bool yielding) {
  Model m;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const auto tag = static_cast<std::int32_t>(i + 1);
    m.nodes.tags.push_back(tag);
    m.nodes.ndf.push_back(3);
    m.nodes.coords.insert(m.nodes.coords.end(), {x[i][0], x[i][1], x[i][2]});
    if (on_side(x[i]))
      for (int d = 1; d <= 3; ++d) {
        m.fix.node.push_back(tag);
        m.fix.dof.push_back(d);
      }
  }
  if (yielding && sand) {
    // OpenSees' medium dense sand (kPa, t, m): rho 1.9, Gr 7.5e4, Br 2e5, 33 degrees, gamma_max 0.1, pr 80,
    // d 0.5, PT 27 degrees, contrac 0.07, dilat 0.4 2, liquefac 10 0.015 1.
    femorax::io::PressureDependMultiYieldData d;
    d.rho = 1.9;
    d.refShearModul = 7.5e4;
    d.refBulkModul = 2.0e5;
    d.frictionAng = 33.0;
    d.peakShearStra = 0.1;
    d.refPress = 80.0;
    d.pressDependCoe = 0.5;
    d.PTAng = 27.0;
    d.contrac = 0.07;
    d.dilat1 = 0.4;
    d.dilat2 = 2.0;
    d.liquefac1 = 10.0;
    d.liquefac2 = 0.015;
    d.liquefac3 = 1.0;
    d.noYieldSurf = 20;
    m.materials.push_back({1, d, {}});
  } else if (yielding) {
    femorax::io::PressureIndependMultiYieldData d;
    d.rho = rho_soil;
    d.refShearModul = Esoil / (2.0 * (1.0 + nusoil));
    d.refBulkModul = Esoil / (3.0 * (1.0 - 2.0 * nusoil));
    d.cohesi = su;
    d.peakShearStra = 0.1;
    d.noYieldSurf = 20;
    m.materials.push_back({1, d, {}});
  } else {
    m.materials.push_back({1, femorax::io::ElasticIsotropicData{Esoil, nusoil, rho_soil}, {}});
  }
  const double A = M_PI * R * R, I = M_PI * R * R * R * R / 4.0;
  // FEMORAX_PILE_EP_FACTOR (an experiment): the pile's modulus scaled (1e-3: as soft as the soil, so the
  // ground's motion away from it shows the soil meshes alone).
  const double ep = Ep * (std::getenv("FEMORAX_PILE_EP_FACTOR") ? std::atof(std::getenv("FEMORAX_PILE_EP_FACTOR")) : 1.0);
  m.materials.push_back({2, femorax::io::ElasticSection3dData{ep, A, I, I, ep / 2.4, 2.0 * I}, {}});
  femorax::io::ElementGroup soil;
  soil.id = "soil";
  soil.type = femorax::io::ElementType::StdBrick;
  soil.material = 1;
  soil.lumped = true;
  if (yielding && sand) soil.body_force = {0.0, 0.0, -1.9 * 9.81};
  for (std::size_t e = 0; e < bricks.size(); ++e) {
    if (skip && (*skip)[e]) continue;
    soil.tags.push_back(static_cast<std::int32_t>(e + 1));
    for (const auto n : bricks[e]) soil.connectivity.push_back(n + 1);
  }
  m.elements.push_back(soil);
  femorax::io::ElementGroup beam;
  beam.id = "pile";
  beam.type = femorax::io::ElementType::DispBeamColumn;
  beam.material = 2;
  beam.beam.vecxz = {1.0, 0.0, 0.0};
  beam.beam.points = 3;
  // FEMORAX_PILE_RHO_FACTOR (an experiment): the pile's density scaled.
  const double rho_factor = std::getenv("FEMORAX_PILE_RHO_FACTOR") ? std::atof(std::getenv("FEMORAX_PILE_RHO_FACTOR")) : 1.0;
  beam.beam.density = rho_factor * ((net_pile_density && !skip) ? rho_pile - rho_soil : rho_pile);
  for (std::size_t p = 0; p < pile_dx.size(); ++p) {
    const auto pile = pile_nodes(p);
    for (std::size_t a = 0; a < pile.size(); ++a) {
      m.nodes.tags.push_back(pile_node_tag(p, a));
      m.nodes.ndf.push_back(6);
      m.nodes.coords.insert(m.nodes.coords.end(), {pile[a][0], pile[a][1], pile[a][2]});
    }
    for (std::size_t sg = 0; sg + 1 < pile.size(); ++sg) {
      beam.tags.push_back(kPileElem + 100 * static_cast<std::int32_t>(p) + static_cast<std::int32_t>(sg));
      beam.connectivity.insert(beam.connectivity.end(), {pile_node_tag(p, sg), pile_node_tag(p, sg + 1)});
    }
  }
  m.elements.push_back(beam);
  return m;
}

enum class Kind { Method, Fine, RigidTie, MethodAlone, MortarTie, Solid, Hole, OpenSeesTie };

// The truth references (docs/design.md, "Embedded piles", the references with a round pile): the box
// meshed to fit the pile's circle (a square core, rings to the circle, rings graded out to the box's
// square sides; layers of dz_near from 1 m below the tip to the ground, graded below), one pile at the
// box's centre. Kind::Solid: the pile made of bricks of the pile's material (its modulus and density
// scaled so the meshed polygon has the round section's EI and mass), its sections read by virtual
// 6-DOF nodes at the beam nodes' places (weighted DOFs: the section's area-weighted mean displacement
// and least-squares rotation), so every model is read the same way. Kind::Hole: the soil outside the
// circle only, the pile a beam whose cross-sections carry the nodes on the circle (the beam's cubic
// shape between its nodes) and the soil nodes inside the circle on the tip's plane.
struct RingMeshSize {
  int n = 4, nr1 = 2, nr2 = 12;  // core divisions per side (4 n around), rings inside the circle, rings outside
  double dz_near = 0.125;        // layer thickness from 1 m below the tip to the ground
};
RingMeshSize ring_size;

struct RingMesh {
  std::vector<std::array<double, 3>> x;
  std::vector<BrickNodes> bricks;
  std::vector<char> in_circle;  // [brick]: inside the pile's circle (in plan)
  std::vector<double> z;        // the layers' levels
  int np = 0, n_in = 0;         // nodes per layer; the first n_in of a layer lie within the circle
  std::vector<double> area;     // [node of a layer]: its share of the circle's area (0 outside)
  double A_poly = 0.0, I_poly = 0.0;
};

RingMesh ring_mesh(double tip) {
  const int n = ring_size.n, nr1 = ring_size.nr1, nr2 = ring_size.nr2;
  const double W = 0.5 * nx * brick, cx = W, cy = 0.5 * ny * brick, a = 0.5 * R, top = nz * brick;
  const int na = 4 * n, nk = nr1 + nr2;
  RingMesh m;
  std::vector<std::array<double, 2>> xy;
  for (int p = 0; p <= n; ++p)
    for (int q = 0; q <= n; ++q) xy.push_back({-a + 2 * a * p / n, -a + 2 * a * q / n});
  const auto core = [&](int p, int q) { return p * (n + 1) + q; };
  const auto unit = [&](int j, double ux, double uy) {
    switch ((j / n) % 4) {
      case 0: return std::array<double, 2>{ux, uy};
      case 1: return std::array<double, 2>{-uy, ux};
      case 2: return std::array<double, 2>{-ux, -uy};
      default: return std::array<double, 2>{uy, -ux};
    }
  };
  const auto ring = [&](int k, int j) {
    j = ((j % na) + na) % na;
    if (k == 0) {
      const int side = j / n, i = j % n;
      return side == 0 ? core(n, i) : side == 1 ? core(n - i, n) : side == 2 ? core(0, n - i) : core(i, 0);
    }
    return (n + 1) * (n + 1) + (k - 1) * na + j;
  };
  for (int k = 1; k <= nk; ++k)
    for (int j = 0; j < na; ++j) {
      const double t = -1.0 + 2.0 * (j % n) / n, phi = t * M_PI / 4;
      const auto c0 = unit(j, a, a * t), c1 = unit(j, R * std::cos(phi), R * std::sin(phi)), c2 = unit(j, W, W * t);
      if (k <= nr1) {
        const double s = static_cast<double>(k) / nr1;
        xy.push_back({(1 - s) * c0[0] + s * c1[0], (1 - s) * c0[1] + s * c1[1]});
      } else {
        const double s = std::pow(static_cast<double>(k - nr1) / nr2, 1.7);
        xy.push_back({(1 - s) * c1[0] + s * c2[0], (1 - s) * c1[1] + s * c2[1]});
      }
    }
  struct Quad {
    int v[4];
    bool inside;
  };
  std::vector<Quad> quads;
  for (int p = 0; p < n; ++p)
    for (int q = 0; q < n; ++q) quads.push_back({{core(p, q), core(p + 1, q), core(p + 1, q + 1), core(p, q + 1)}, true});
  for (int k = 1; k <= nk; ++k)
    for (int j = 0; j < na; ++j) quads.push_back({{ring(k - 1, j), ring(k, j), ring(k, j + 1), ring(k - 1, j + 1)}, k <= nr1});
  m.np = static_cast<int>(xy.size());
  m.n_in = (n + 1) * (n + 1) + nr1 * na;
  m.area.assign(static_cast<std::size_t>(m.np), 0.0);
  for (const auto& qd : quads) {
    if (!qd.inside) continue;
    double ar = 0.0;
    for (int c = 0; c < 4; ++c) {
      const auto& p0 = xy[static_cast<std::size_t>(qd.v[c])];
      const auto& p1 = xy[static_cast<std::size_t>(qd.v[(c + 1) % 4])];
      ar += 0.5 * (p0[0] * p1[1] - p1[0] * p0[1]);
    }
    for (const int v : qd.v) m.area[static_cast<std::size_t>(v)] += 0.25 * ar;
  }
  for (int j = 0; j < na; ++j) {  // the polygon on the circle: its area and second moment about y
    const auto& p0 = xy[static_cast<std::size_t>(ring(nr1, j))];
    const auto& p1 = xy[static_cast<std::size_t>(ring(nr1, j + 1))];
    const double cr = p0[0] * p1[1] - p1[0] * p0[1];
    m.A_poly += 0.5 * cr;
    m.I_poly += cr * (p0[0] * p0[0] + p0[0] * p1[0] + p1[0] * p1[0]) / 12.0;
  }
  // The layers: dz_near from the ground down to 1 m below the tip, then growing by 1.3 to the base.
  const double zf = std::max(tip - 1.0, 0.0);
  const int nf = static_cast<int>(std::lround((top - zf) / ring_size.dz_near));
  for (int l = 0; l <= nf; ++l) m.z.push_back(top - (top - zf) * l / nf);
  for (double dz = ring_size.dz_near * 1.3, zc = zf; zc > 1e-9;) {
    zc = zc - dz < 0.3 * dz ? 0.0 : zc - dz;
    m.z.push_back(zc);
    dz *= 1.3;
  }
  std::reverse(m.z.begin(), m.z.end());
  const int nl = static_cast<int>(m.z.size());
  for (int l = 0; l < nl; ++l)
    for (const auto& p : xy) m.x.push_back({cx + p[0], cy + p[1], m.z[static_cast<std::size_t>(l)]});
  for (int l = 0; l + 1 < nl; ++l)
    for (const auto& qd : quads) {
      BrickNodes b{};
      for (int c = 0; c < 8; ++c) b[static_cast<std::size_t>(c)] = static_cast<std::int32_t>((c < 4 ? l : l + 1) * m.np + qd.v[c % 4]);
      m.bricks.push_back(b);
      m.in_circle.push_back(qd.inside);
    }
  return m;
}

Model shaking_model(Kind kind, bool yielding) {
  const auto x0 = grid_x();
  const auto b0 = grid_bricks();
  const std::size_t npile = pile_dx.size();
  std::vector<Brick8> geo(b0.size());
  for (std::size_t b = 0; b < geo.size(); ++b)
    for (std::size_t a = 0; a < 8; ++a) geo[b][a] = x0[static_cast<std::size_t>(b0[b][a])];
  const BrickSearch search(geo);
  Model m;
  if (kind == Kind::Solid) {
    // The pile made of bricks (see ring_mesh); its sections read by virtual nodes at the beam nodes.
    const auto pile = pile_nodes(0);
    const double tip = pile.back()[2];
    const RingMesh rm = ring_mesh(tip);
    std::vector<char> is_pile(rm.bricks.size(), 0);
    for (std::size_t b = 0; b < rm.bricks.size(); ++b) {
      const double zc = 0.5 * (rm.x[static_cast<std::size_t>(rm.bricks[b][0])][2] + rm.x[static_cast<std::size_t>(rm.bricks[b][4])][2]);
      // FEMORAX_TRUTH_NOPILE (an experiment): the pile's bricks soil too, so the virtual nodes read the
      // soil's own motion at the pile's place (against the coarse meshes with a negligible pile).
      is_pile[b] = rm.in_circle[b] && zc > tip && !std::getenv("FEMORAX_TRUTH_NOPILE");
    }
    m = base_model(rm.x, rm.bricks, &is_pile, yielding);
    m.elements.erase(m.elements.begin() + 1);  // no beam: the pile's nodes are virtual
    const double Ic = M_PI * R * R * R * R / 4.0, Ac = M_PI * R * R;
    m.materials.push_back({3, femorax::io::ElasticIsotropicData{Ep * Ic / rm.I_poly, 0.2, rho_pile * Ac / rm.A_poly}, {}});
    femorax::io::ElementGroup sp;
    sp.id = "solid pile";
    sp.type = femorax::io::ElementType::StdBrick;
    sp.material = 3;
    sp.lumped = true;
    for (std::size_t b = 0; b < rm.bricks.size(); ++b) {
      if (!is_pile[b]) continue;
      sp.tags.push_back(static_cast<std::int32_t>(b + 1));
      for (const auto nd : rm.bricks[b]) sp.connectivity.push_back(nd + 1);
    }
    if (!sp.tags.empty()) m.elements.push_back(sp);
    const double cx = pile[0][0], cy = pile[0][1];
    for (std::size_t a = 0; a < pile.size(); ++a) {
      int l = -1;
      for (std::size_t k = 0; k < rm.z.size(); ++k)
        if (std::abs(rm.z[k] - pile[a][2]) < 1e-9) l = static_cast<int>(k);
      if (l < 0) throw std::runtime_error("ring mesh: no layer at a pile node");
      double A = 0.0, Sxx = 0.0, Syy = 0.0;
      for (int q = 0; q < rm.n_in; ++q) {
        const auto& xq = rm.x[static_cast<std::size_t>(l * rm.np + q)];
        const double w = rm.area[static_cast<std::size_t>(q)], dx = xq[0] - cx, dy = xq[1] - cy;
        A += w;
        Sxx += w * dx * dx;
        Syy += w * dy * dy;
      }
      std::array<femorax::io::WeightedDof, 6> rows;
      for (int d = 0; d < 6; ++d) {
        rows[static_cast<std::size_t>(d)].node = pile_node_tag(0, a);
        rows[static_cast<std::size_t>(d)].dof = d;
      }
      for (int q = 0; q < rm.n_in; ++q) {
        const auto node = static_cast<std::int32_t>(l * rm.np + q + 1);
        const auto& xq = rm.x[static_cast<std::size_t>(node - 1)];
        const double w = rm.area[static_cast<std::size_t>(q)], dx = xq[0] - cx, dy = xq[1] - cy;
        if (w == 0.0) continue;
        for (int d = 0; d < 3; ++d) rows[static_cast<std::size_t>(d)].terms.push_back({node, d, w / A});
        rows[3].terms.push_back({node, 2, w * dy / Syy});    // w = theta_x y - theta_y x
        rows[4].terms.push_back({node, 2, -w * dx / Sxx});
        rows[5].terms.push_back({node, 0, -w * dy / (Sxx + Syy)});  // u = -theta_z y, v = theta_z x
        rows[5].terms.push_back({node, 1, w * dx / (Sxx + Syy)});
      }
      for (auto& r : rows) m.weighted_dofs.push_back(r);
    }
    std::printf("[pile truth] solid pile: %zu bricks (%zu in the pile), %d around, %zu layers; polygon area %.4f, I %.4f of the circle's\n", rm.bricks.size(), sp.tags.size(),
                4 * ring_size.n, rm.z.size() - 1, rm.A_poly / Ac, rm.I_poly / Ic);
    return m;
  }
  if (kind == Kind::Fine || kind == Kind::Hole) {
    std::vector<std::int32_t> all(b0.size());
    for (std::size_t b = 0; b < all.size(); ++b) all[b] = static_cast<std::int32_t>(b);
    const BrickSheets sheets = brick_sheets(b0);
    PatchCutOptions opt;
    opt.h_near = 0.5 * R;
    opt.h_along = 0.5;
    std::vector<std::vector<double>> cuts;
    for (std::size_t p = 0; p < npile; ++p) {
      const auto pile = pile_nodes(p);
      auto pts = pile_surface_points(pile, R, 12, 3);
      locate_surface_points(search, pts);
      const auto own = patch_cuts(x0, b0, all, sheets, pile, R, pts, opt);
      cuts = cuts.empty() ? own : merge_patch_cuts(cuts, own, 0.45 * opt.h_near);
    }
    PatchRefinement r;
    double margin = 0.25 * pile_small_brick(R, opt.h_near) + 1e-9;
    if (kind == Kind::Hole) {  // the round mesh: the nodes on the circle and inside it are the pile's
      const RingMesh rm = ring_mesh(pile_nodes(0).back()[2]);
      r.x = rm.x;
      r.bricks = rm.bricks;
      r.parent.assign(rm.bricks.size(), 0);
      r.coarse_node.assign(rm.x.size(), -1);
      r.on_cut.assign(rm.x.size(), 0);
      margin = 1e-6 * R;
      std::printf("[pile truth] beam in a round hole: %zu bricks before the hole, %d around, %zu layers\n", rm.bricks.size(), 4 * ring_size.n, rm.z.size() - 1);
    } else {
      r = refine_patch(x0, b0, all, sheets, cuts);
    }
    // Each small node inside a pile's circle follows that pile (the tie's columns below 6 x its nodes).
    std::vector<int> owner(r.x.size(), -1);
    std::vector<std::vector<femorax::io::WeightedDof::Term>> rows(3 * r.x.size());
    // FEMORAX_PILE_UNCONNECTED (an experiment): the meshes alone, the pile tied to nothing (and the
    // bricks inside it kept), so the ground's motion shows the two soil meshes without a pile.
    const bool unconnected = std::getenv("FEMORAX_PILE_UNCONNECTED") != nullptr;
    for (std::size_t p = 0; p < npile && !unconnected; ++p) {
      const auto pile = pile_nodes(p);
      const auto tied = pile_tied_nodes(r.x, pile, R, margin);
      for (const auto& t : tied) owner[static_cast<std::size_t>(t.node)] = static_cast<int>(p);
      const PileTie tie = pile_tie(r, pile, tied);
      const int nb = static_cast<int>(6 * pile.size());
      // FEMORAX_PILE_FINE_TIE (an experiment): "lateral" keeps the tie's horizontal rows only (the
      // vertical motion of the pile's section free), "none" ties nothing (the hole in the soil only).
      const char* tie_mode = std::getenv("FEMORAX_PILE_FINE_TIE");
      const bool lateral_only = tie_mode && std::string(tie_mode) == "lateral";
      for (const auto& t : tie.T) {
        const auto n = static_cast<std::size_t>(t.row / 3);
        if (owner[n] != static_cast<int>(p) || t.col >= nb || t.value == 0.0) continue;
        if (lateral_only && t.row % 3 == 2) continue;
        rows[static_cast<std::size_t>(t.row)].push_back({pile_node_tag(p, static_cast<std::size_t>(t.col / 6)), t.col % 6, t.value});
      }
    }
    std::vector<char> inside(r.bricks.size(), 0);
    for (std::size_t b = 0; b < r.bricks.size(); ++b) {
      const int o = owner[static_cast<std::size_t>(r.bricks[b][0])];
      bool same = o >= 0;
      for (const auto nd : r.bricks[b]) same = same && owner[static_cast<std::size_t>(nd)] == o;
      // "lateral" and "keep": the soil inside the pile kept (for "keep" fully tied, so it adds only its
      // load and mass: the same loads as the coarse models, whose bricks fill the pile's volume)
      inside[b] = same && !(std::getenv("FEMORAX_PILE_FINE_TIE") && (std::string(std::getenv("FEMORAX_PILE_FINE_TIE")) == "lateral" ||
                                                                       std::string(std::getenv("FEMORAX_PILE_FINE_TIE")) == "keep"));
    }
    m = base_model(r.x, r.bricks, &inside, yielding);
    const char* tie_mode = std::getenv("FEMORAX_PILE_FINE_TIE");
    const bool no_tie = tie_mode && std::string(tie_mode) == "none";
    const bool lateral_only = tie_mode && std::string(tie_mode) == "lateral";
    for (std::size_t n = 0; n < r.x.size() && !no_tie; ++n) {
      if (owner[n] < 0 || on_side(r.x[n])) continue;
      for (int k = 0; k < (lateral_only ? 2 : 3); ++k) {
        femorax::io::WeightedDof w;
        w.node = static_cast<std::int32_t>(n + 1);
        w.dof = k;
        w.terms = rows[3 * n + static_cast<std::size_t>(k)];
        m.weighted_dofs.push_back(w);
      }
    }
  } else {
    m = base_model(x0, b0, nullptr, yielding);
    if (std::getenv("FEMORAX_PILE_UNCONNECTED")) {
      // the coarse mesh alone (see the fine branch)
    } else if (kind == Kind::Method || kind == Kind::MethodAlone) {
      femorax::io::PileInterface face;  // every pile in one interface: they soften each other
      face.radius = R;
      face.elements = m.elements[1].tags;
      m.pile_interfaces.push_back(face);
      if (std::getenv("FEMORAX_PILE_BAND") || std::getenv("FEMORAX_PILE_RINGS") || std::getenv("FEMORAX_PILE_HAT_SHADOWS") ||
          std::getenv("FEMORAX_PILE_KEEP_SOIL_MASS") || std::getenv("FEMORAX_PILE_SECTION_TIE") || std::getenv("FEMORAX_PILE_REPORT") || (sand && yielding)) {  // experiments: the setup here, with this band or rings
        femorax::compile::PileSetupOptions po;
        if (const char* band = std::getenv("FEMORAX_PILE_BAND")) po.band = std::atoi(band);
        if (const char* rings = std::getenv("FEMORAX_PILE_RINGS")) po.rings = std::atoi(rings);
        if (std::getenv("FEMORAX_PILE_HAT_SHADOWS")) po.dual_shadows = false;
        if (std::getenv("FEMORAX_PILE_KEEP_SOIL_MASS")) po.remove_soil_mass = false;
        po.pressure_dependent_elastic = sand && yielding;
        po.sliders = std::getenv("FEMORAX_PILE_NO_SLIDERS") == nullptr;  // an experiment: the elastic spring alone
        po.report_flexibilities = std::getenv("FEMORAX_PILE_REPORT") != nullptr;  // an experiment: print the setup's notes
        po.section_tie_when_resolved = std::getenv("FEMORAX_PILE_SECTION_TIE") != nullptr;  // an experiment
        const auto piles = femorax::compile::add_pile_springs(m, po);
        if (std::getenv("FEMORAX_PILE_REPORT"))
          for (const auto& pl : piles) {
            for (const auto& w : pl.warnings) std::printf("[pile setup] warning: %s\n", w.c_str());
            for (const auto& nt : pl.notes) std::printf("[pile setup] %s\n", nt.c_str());
          }
      }
      // An experiment (FEMORAX_PILE_INCLUSION = "hs" or "dilute"): the bricks the pile passes through
      // stiffened as a soil with a rigid fibre of their pile fraction f, by (1 + f) / (1 - f) (Hashin-Shtrikman's
      // bound for rigid fibres) or 1 + 2 f (a dilute rigid fibre): the pile's cross-section does not shear
      // with the soil around it, which the spring (on the pile's own motions) does not give.
      if (const char* mode = std::getenv("FEMORAX_PILE_INCLUSION"); mode && !yielding) {
        auto& soil = m.elements[0];
        femorax::io::ElementGroup stiff = soil;
        stiff.id = "soil around the pile";
        stiff.tags.clear();
        stiff.connectivity.clear();
        std::vector<femorax::io::Tag> tags, conn;
        double fsum = 0.0;
        int count = 0;
        for (std::size_t e = 0; e < b0.size(); ++e) {
          double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
          for (const auto a : b0[e])
            for (int k = 0; k < 3; ++k) {
              lo[k] = std::min(lo[k], x0[static_cast<std::size_t>(a)][static_cast<std::size_t>(k)]);
              hi[k] = std::max(hi[k], x0[static_cast<std::size_t>(a)][static_cast<std::size_t>(k)]);
            }
          bool has = false;
          double fe = 0.0;
          for (std::size_t p = 0; p < npile; ++p) {
            const auto pile = pile_nodes(p);
            const double zt = pile.back()[2], zh = pile.front()[2];
            if (pile[0][0] > lo[0] && pile[0][0] < hi[0] && pile[0][1] > lo[1] && pile[0][1] < hi[1]) {
              const double dz = std::max(0.0, std::min(hi[2], zh) - std::max(lo[2], zt));
              if (dz > 0.0) {
                has = true;
                fe += M_PI * R * R * dz / ((hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]));
              }
            }
          }
          if (has) {
            stiff.tags.push_back(soil.tags[e]);
            stiff.connectivity.insert(stiff.connectivity.end(), soil.connectivity.begin() + static_cast<std::ptrdiff_t>(8 * e),
                                      soil.connectivity.begin() + static_cast<std::ptrdiff_t>(8 * e + 8));
            fsum += fe;
            ++count;
          } else {
            tags.push_back(soil.tags[e]);
            conn.insert(conn.end(), soil.connectivity.begin() + static_cast<std::ptrdiff_t>(8 * e), soil.connectivity.begin() + static_cast<std::ptrdiff_t>(8 * e + 8));
          }
        }
        const double f = count ? fsum / count : 0.0;
        const double factor = std::string(mode) == "hs" ? (1.0 + f) / (1.0 - f) : 1.0 + 2.0 * f;
        soil.tags = tags;
        soil.connectivity = conn;
        stiff.material = 3;
        m.materials.push_back({3, femorax::io::ElasticIsotropicData{Esoil * factor, nusoil, rho_soil}, {}});
        m.elements.insert(m.elements.begin() + 1, stiff);
        std::printf("[pile shake] inclusion experiment (%s): %d bricks, pile fraction %.3f, modulus x %.3f\n", mode, count, f, factor);
      }
      if (kind == Kind::MethodAlone) {  // set up here, without the neighbour factor
        femorax::compile::PileSetupOptions po;
        po.neighbours = false;
        femorax::compile::add_pile_springs(m, po);
      }
    } else if (kind == Kind::OpenSeesTie) {
      // OpenSees' embedded beam interface in FemoraX's exact form (compile/embedded_beam_interface.hpp; Femora's
      // 8 x 10 points per beam element), as OpenSees has it: the soil's mass inside the pile's volume kept.
      femorax::io::PileInterface face;
      face.radius = R;
      face.elements = m.elements[1].tags;
      m.pile_interfaces.push_back(face);
      for (const auto& rep : femorax::compile::add_embedded_beam_interfaces(m)) {
        std::printf("[pile shake] OpenSees' interface: %d points, %d beam nodes, %d soil nodes, the tie's condition %.2e\n", rep.points,
                    rep.beam_nodes, rep.solid_nodes, rep.condition);
        for (const auto& w : rep.warnings) std::printf("[pile shake] warning: %s\n", w.c_str());
      }
    } else if (kind == Kind::MortarTie) {
      // The mortar tie, for testing only: each pile node's six DOFs equal its shadow's, the weighted mean
      // displacement and rotation of the soil over the pile's surface near the node (an integral tie
      // over the surface, as OpenSees' embedded beam interface; the method's spring made infinitely stiff).
      for (std::size_t p = 0; p < npile; ++p) {
        const auto pile = pile_nodes(p);
        auto pts = pile_surface_points(pile, R, 12, 3);
        locate_surface_points(search, pts);
        for (const auto& sh : pile_shadows(pile, R, pts, b0))
          for (std::size_t row = 0; row < 6; ++row) {
            femorax::io::WeightedDof w;
            w.node = pile_node_tag(p, static_cast<std::size_t>(sh.node));
            w.dof = static_cast<int>(row);
            for (const auto& t : sh.rows[row]) w.terms.push_back({t.brick_node + 1, t.dir, t.weight});
            m.weighted_dofs.push_back(w);
          }
      }
    } else {
      // The rigid tie: each pile node embedded (with its rotations) in the brick it stands in.
      for (std::size_t p = 0; p < npile; ++p) {
        const auto pile = pile_nodes(p);
        for (std::size_t a = 0; a < pile.size(); ++a) {
          Point3 xi{};
          std::array<double, 8> N{};
          const std::int32_t b = search.locate(pile[a], xi, N);
          if (b >= 0) m.embedded_nodes.push_back({pile_node_tag(p, a), b + 1, true});
        }
      }
    }
  }
  return m;
}

struct Shake {
  std::vector<double> head;    // the head's x displacement, every step
  std::vector<double> moment;  // the largest bending moment along the pile, every step
  double free_field = 0.0;     // the peak x displacement of the ground surface at (ff_x, ff_y)
  std::vector<double> u_env;   // the first pile: each node's largest |x displacement| over the run
  std::vector<double> m_env;   // the first pile: each element's largest |moment| over the run
};

// Runs a model through run_model under the base pulse: the head's x displacement and the largest
// bending moment along the pile (EI times each element's mean curvature, from its nodes' rotations
// about y) at every step.
Shake head_history(Model m, bool yielding, double dt, int steps, const std::string& file) {
  femorax::io::PathSeries ps;
  ps.tag = 1;
  ps.dt = dt;
  const double Tp = pulse, amp = std::getenv("FEMORAX_PILE_AMP") ? std::atof(std::getenv("FEMORAX_PILE_AMP")) : sand ? 3.0 : yielding ? 6.0 : 2.0;  // a one-sine pulse
  for (int k = 0; k <= steps + 2; ++k) {
    const double t = k * dt;
    ps.values.push_back(t < Tp ? amp * std::sin(2.0 * M_PI * t / Tp) : 0.0);
  }
  // FEMORAX_PILE_STATIC (an experiment): one static step under a horizontal body force of 2 m/s^2 on
  // the soil (no pattern, no time stepping), for the soil's static restraint by each connection.
  const bool static_run = std::getenv("FEMORAX_PILE_STATIC") != nullptr;
  if (static_run) {
    for (auto& g : m.elements)
      if (g.type == femorax::io::ElementType::StdBrick) g.body_force = {2.0 * rho_soil, 0.0, 0.0};
  } else {
    m.time_series.push_back(ps);
    m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
  }
  femorax::io::RayleighRegion reg;
  reg.id = "all";
  reg.alphaM = 1.0;
  for (const auto& g : m.elements)
    for (const auto t : g.tags) reg.elements.push_back(t);
  m.rayleigh.push_back(reg);
  femorax::io::NodeRecorder nr;
  nr.file = file;
  nr.response = femorax::io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  for (std::size_t p = 0; p < pile_dx.size(); ++p)
    for (std::size_t a = 0; a <= static_cast<std::size_t>(pile_segs); ++a) nr.nodes.push_back(pile_node_tag(p, a));
  nr.dofs = {1, 5};
  m.recorders.push_back({"d", nr, {}});
  {  // the far field: the soil node at (ff_x, ff_y, top), in every model (the refinement keeps the mesh's nodes)
    std::int32_t ff = -1;
    for (std::size_t i = 0; i < m.nodes.tags.size(); ++i)
      if (m.nodes.ndf[i] == 3 && std::abs(m.nodes.coords[3 * i] - ff_x) < 1e-9 && std::abs(m.nodes.coords[3 * i + 1] - ff_y) < 1e-9 &&
          std::abs(m.nodes.coords[3 * i + 2] - nz * brick) < 1e-9)
        ff = m.nodes.tags[i];
    if (ff >= 0) {
      femorax::io::NodeRecorder fr;
      fr.file = file + ".ff";
      fr.response = femorax::io::NodeResponse::Disp;
      fr.nodes = {ff};
      fr.dofs = {1};
      fr.precision = 17;
      m.recorders.push_back({"ff", fr, {}});
      m.process.push_back({"0f", "", femorax::io::RecorderStep{"ff"}});
    }
  }
  m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
  // FEMORAX_TRUTH_STRESS (an experiment): every element's stress (VTKHDF stress3D6) from the first step of the
  // shaking stage on, to compare the soil's stresses after gravity and settling between models.
  if (const char* sf = std::getenv("FEMORAX_TRUTH_STRESS")) {
    femorax::io::VtkhdfRecorder vr;
    vr.file = sf;
    vr.responses = {"stress3D6"};
    m.recorders.push_back({"vs", vr, {}});
    m.process.push_back({"0v", "", femorax::io::RecorderStep{"vs"}});
  }
  // FEMORAX_PILE_LINE (an experiment): the ground surface's x displacement along y = 5 (a grid line
  // of every model, 0.5 m from the pile's axis), each node's peak written to <dir>/<file>.line.csv.
  std::vector<double> line_x;
  if (std::getenv("FEMORAX_PILE_LINE")) {
    femorax::io::NodeRecorder lr;
    lr.file = file + ".line";
    lr.response = femorax::io::NodeResponse::Disp;
    lr.dofs = {1};
    lr.precision = 17;
    for (std::size_t i = 0; i < m.nodes.tags.size(); ++i)
      if (m.nodes.ndf[i] == 3 && std::abs(m.nodes.coords[3 * i + 1] - 5.0) < 1e-9 && std::abs(m.nodes.coords[3 * i + 2] - nz * brick) < 1e-9) {
        lr.nodes.push_back(m.nodes.tags[i]);
        line_x.push_back(m.nodes.coords[3 * i]);
      }
    m.recorders.push_back({"line", lr, {}});
    m.process.push_back({"0l", "", femorax::io::RecorderStep{"line"}});
  }
  if (yielding) m.process.push_back({"s", "", femorax::io::UpdateMaterialStageStep{{1}, 1}});
  if (!static_run) m.process.push_back({"1", "", femorax::io::PatternStep{2}});
  femorax::io::AnalysisStep st;
  st.name = "shake";
  st.type = femorax::io::AnalysisType::Transient;
  st.integrator = femorax::io::Integrator::CentralDifference;
  st.dt = dt;
  st.num_steps = steps;
  if (implicit) {
    st.integrator = femorax::io::Integrator::Newmark;
    st.gamma = 0.5;
    st.beta = 0.25;
    st.algorithm = femorax::io::Algorithm::Newton;
    st.test_type = femorax::io::TestType::NormDispIncr;
    st.test_tol = 1e-8;
    st.test_max_iter = 30;
    if (sand && yielding) {  // soft sand near the surface: a looser test and Femora's retry and substeps
      st.test_tol = 1e-7;
      st.test_max_iter = 50;
      st.max_retries = 3;
      st.num_sublevels = 3;
      st.num_substeps = 4;
    }
  }
  if (static_run) {
    st.type = femorax::io::AnalysisType::Static;
    st.integrator = femorax::io::Integrator::LoadControl;
    st.load_increment = 1.0;
    st.num_steps = 1;
    st.algorithm = femorax::io::Algorithm::Newton;
    st.test_type = femorax::io::TestType::NormDispIncr;
    st.test_tol = 1e-12;
    st.test_max_iter = 10;
    st.solver_tolerance = 1e-11;
    st.solver_max_iterations = 200000;
  }
  st.numberer = "Plain";
  st.system = "BandGeneral";
  m.process.push_back({"2", "", st});
  if (yielding && sand) {
    // Gravity first: one static step in the elastic stage, then the switch to plastic; the recorders and the
    // shaking after them (a static plastic step does not converge with the iterative solver: soft sand at the surface).
    std::vector<femorax::io::ProcessStep> kept;
    for (auto& ps_ : m.process)
      if (ps_.id != "s") kept.push_back(ps_);
    femorax::io::AnalysisStep g;
    g.name = "gravity";
    g.type = femorax::io::AnalysisType::Static;
    g.integrator = femorax::io::Integrator::LoadControl;
    g.load_increment = 1.0;
    g.num_steps = 1;
    g.algorithm = femorax::io::Algorithm::Newton;
    g.test_type = femorax::io::TestType::NormDispIncr;
    g.test_tol = 1e-10;
    g.test_max_iter = 30;
    g.solver_max_iterations = 200000;
    g.numberer = "Plain";
    g.system = "BandGeneral";
    std::vector<femorax::io::ProcessStep> all = {{"g0", "", g}, {"gs", "", femorax::io::UpdateMaterialStageStep{{1}, 1}}};
    if (settle_seconds > 0.0) {
      // The sand settles into its plastic state: explicit, no shaking, before the clock is set back to 0.
      femorax::io::AnalysisStep se = st;
      se.name = "settle";
      se.num_steps = static_cast<std::int32_t>(std::lround(settle_seconds / dt));
      all.push_back({"gse", "", se});
    }
    all.push_back({"gt", "", femorax::io::SetTimeStep{0.0}});  // the pulse starts at t = 0
    all.insert(all.end(), kept.begin(), kept.end());
    m.process = all;
  }
  femorax::exec::RunOptions o;
  o.pile_spring = true;  // the hidden spring (a developer option)
  o.verbose = true;
  femorax::exec::run_model(m, o);
  if (const char* line_dir = std::getenv("FEMORAX_PILE_LINE")) {
    std::vector<double> peak(line_x.size(), 0.0);
    std::ifstream lin(file + ".line");
    for (std::string line; std::getline(lin, line);) {
      std::istringstream ss(line);
      std::vector<double> r;
      for (double v; ss >> v;) r.push_back(v);
      if (r.size() != line_x.size()) continue;
      for (std::size_t i = 0; i < r.size(); ++i) peak[i] = std::max(peak[i], std::abs(r[i]));
    }
    std::ofstream out(std::string(line_dir) + "/" + fs::path(file).stem().string() + ".line.csv");
    out << "x,peak\n";
    for (std::size_t i = 0; i < peak.size(); ++i) out << line_x[i] << "," << peak[i] << "\n";
  }
  Shake h;
  const double EI = Ep * M_PI * R * R * R * R / 4.0, len = 0.5;
  std::ifstream in(file);
  for (std::string line; std::getline(in, line);) {
    std::istringstream ss(line);
    std::vector<double> r;
    for (double v; ss >> v;) r.push_back(v);
    const std::size_t per = 2 * static_cast<std::size_t>(pile_segs + 1);
    if (r.size() != 1 + per * pile_dx.size()) continue;
    h.head.push_back(r[1]);
    if (h.u_env.empty()) {
      h.u_env.assign(static_cast<std::size_t>(pile_segs + 1), 0.0);
      h.m_env.assign(static_cast<std::size_t>(pile_segs), 0.0);
    }
    for (std::size_t a = 0; a <= static_cast<std::size_t>(pile_segs); ++a) h.u_env[a] = std::max(h.u_env[a], std::abs(r[1 + 2 * a]));
    for (std::size_t a = 0; a < static_cast<std::size_t>(pile_segs); ++a)
      h.m_env[a] = std::max(h.m_env[a], std::abs(EI * (r[1 + 2 * a + 3] - r[1 + 2 * a + 1]) / len));
    double mmax = 0.0;
    for (std::size_t p = 0; p < pile_dx.size(); ++p)
      for (std::size_t a = 0; a < static_cast<std::size_t>(pile_segs); ++a) {
        const std::size_t off = 1 + per * p;
        mmax = std::max(mmax, std::abs(EI * (r[off + 2 * a + 3] - r[off + 2 * a + 1]) / len));
      }
    h.moment.push_back(mmax);
  }
  std::ifstream ffin(file + ".ff");
  for (double v; ffin >> v;) h.free_field = std::max(h.free_field, std::abs(v));
  return h;
}

void compare(int box, int depth, double period, double seconds, std::vector<double> dx = {0.0}, double brick_size = 1.0, bool distorted = false) {
  pile_dx = std::move(dx);
  distort = distorted;
  brick = brick_size;
  nx = ny = static_cast<int>(std::lround(box / brick));
  nz = static_cast<int>(std::lround(depth / brick));
  pulse = period;
  // FEMORAX_PILE_PULSE, FEMORAX_PILE_SECONDS (experiments): another pulse and run length (a pulse far
  // longer than the layer's period loads the model quasi-statically).
  if (const char* v = std::getenv("FEMORAX_PILE_PULSE")) pulse = std::atof(v);
  if (const char* v = std::getenv("FEMORAX_PILE_SECONDS")) seconds = std::atof(v);
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_pile_shake_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  // FEMORAX_PILE_IMPLICIT (an experiment): every model through Newmark with Newton at 1e-3 s (the
  // exact constraint mass T^T M T, where the explicit stages lump the tied nodes' masses).
  if (std::getenv("FEMORAX_PILE_IMPLICIT")) implicit = true;
  const double dt = std::getenv("FEMORAX_PILE_DT") ? std::atof(std::getenv("FEMORAX_PILE_DT")) : implicit ? 1.0e-3 : 2.0e-5;
  const int steps = std::getenv("FEMORAX_PILE_STATIC") ? 1 : static_cast<int>(std::lround(seconds / dt));
  for (const bool yielding : {false, true}) {
    if (yielding && std::getenv("FEMORAX_PILE_ELASTIC_ONLY")) continue;
    if (!yielding && sand) continue;  // the sand runs: PressureDependMultiYield only
    const char* what = sand ? "sand" : yielding ? "yielding" : "elastic";
    const auto fine = head_history(shaking_model(Kind::Fine, yielding), yielding, dt, steps, (dir / "fine.txt").string());
    const auto method = head_history(shaking_model(Kind::Method, yielding), yielding, dt, steps, (dir / "method.txt").string());
    const auto rigid = head_history(shaking_model(Kind::RigidTie, yielding), yielding, dt, steps, (dir / "rigid.txt").string());
    // Substeps (Femora's recovery) record too, so a run has at least `steps` records.
    const auto short_of = [&](const Shake& h) { return h.head.size() < static_cast<std::size_t>(steps); };
    if (short_of(fine) || short_of(method) || short_of(rigid)) {
      ADD_FAILURE() << "a run stopped early";
      return;
    }
    const auto peak_of = [](const std::vector<double>& v) {
      double p = 0.0;
      for (const double x : v) p = std::max(p, std::abs(x));
      return p;
    };
    if (pile_dx.size() > 1 && yielding) {
      const auto alone = head_history(shaking_model(Kind::MethodAlone, yielding), yielding, dt, steps, (dir / "alone.txt").string());
      if (alone.head.size() == fine.head.size()) {
        double ha = 0.0, ma = 0.0, hf0 = 0.0, mf0 = 0.0;
        for (std::size_t k = 0; k < fine.head.size(); ++k) {
          ha = std::max(ha, std::abs(alone.head[k]));
          ma = std::max(ma, alone.moment[k]);
          hf0 = std::max(hf0, std::abs(fine.head[k]));
          mf0 = std::max(mf0, fine.moment[k]);
        }
        std::printf("[pile shake] %zu piles, yielding clay, the spring without the neighbour factor: head %.3f, moment %.3f of the fine model's\n",
                    pile_dx.size(), ha / hf0, ma / mf0);
      }
    }
    Shake mortar_h;
    {
      const auto mortar = head_history(shaking_model(Kind::MortarTie, yielding), yielding, dt, steps, (dir / "mortar.txt").string());
      mortar_h = mortar;
      if (!short_of(mortar)) {
        double ho = 0.0, mo = 0.0, hf0 = 0.0, mf0 = 0.0;
        for (std::size_t k = 0; k < mortar.head.size(); ++k) {
          ho = std::max(ho, std::abs(mortar.head[k]));
          mo = std::max(mo, mortar.moment[k]);
        }
        for (std::size_t k = 0; k < fine.head.size(); ++k) {
          hf0 = std::max(hf0, std::abs(fine.head[k]));
          mf0 = std::max(mf0, fine.moment[k]);
        }
        std::printf("[pile shake] %s clay, the mortar tie (each pile node tied exactly to its shadow): head %.3f, moment %.3f of the fine model's\n",
                    what, ho / hf0, mo / mf0);
      } else {
        std::printf("[pile shake] %s clay, the mortar tie stopped early\n", what);
      }
    }
    const double hf = peak_of(fine.head), hm = peak_of(method.head), hr = peak_of(rigid.head);
    const double mf = peak_of(fine.moment), mm = peak_of(method.moment), mr = peak_of(rigid.moment);
    std::printf("[pile shake] %d x %d x %d %sbricks of %.2f m, %zu piles, pulse %.2f s, %s clay: the head's peak (relative to the base) fine %.3f mm, the spring %.3f, the rigid tie %.3f; the largest "
                "moment fine %.3f kN m, the spring %.3f (%.3f), the rigid tie %.3f (%.3f)\n",
                nx, ny, nz, distort ? "distorted " : "", brick, pile_dx.size(), pulse, what, 1e3 * hf, hm / hf, hr / hf, mf, mm, mm / mf, mr, mr / mf);
    {  // The envelopes along the first pile: the largest displacement at each node and moment in each element.
      const auto env_err = [](const std::vector<double>& a, const std::vector<double>& r) {
        double e = 0.0, pk = 0.0;
        for (std::size_t i = 0; i < r.size() && i < a.size(); ++i) {
          e = std::max(e, std::abs(a[i] - r[i]));
          pk = std::max(pk, r[i]);
        }
        return pk > 0.0 ? e / pk : 0.0;
      };
      std::printf("[pile shake] %s clay, the envelopes along the pile (largest difference over the fine model's largest value): displacement: the spring "
                  "%.3f, the rigid tie %.3f, the mortar tie %.3f; moment: the spring %.3f, the rigid tie %.3f, the mortar tie %.3f\n",
                  what, env_err(method.u_env, fine.u_env), env_err(rigid.u_env, fine.u_env), env_err(mortar_h.u_env, fine.u_env), env_err(method.m_env, fine.m_env),
                  env_err(rigid.m_env, fine.m_env), env_err(mortar_h.m_env, fine.m_env));
      if (const char* out_dir = std::getenv("FEMORAX_PILE_PROFILES")) {
        char name[256];
        std::snprintf(name, sizeof name, "%s/shake_%dx%dx%d_b%.2f_L%d_T%.2f_n%zu_dx%.1f_%s%s.csv", out_dir, nx, ny, nz, brick, pile_segs, pulse, pile_dx.size(), pile_dx[0], what,
                      distort ? "_dist" : "");
        std::ofstream out(name);
        out << "kind,depth,fine,spring,rigid,mortar\n";
        for (std::size_t a = 0; a < fine.u_env.size(); ++a)
          out << "u," << 0.5 * static_cast<double>(a) << "," << fine.u_env[a] << "," << method.u_env[a] << "," << rigid.u_env[a] << ","
              << (a < mortar_h.u_env.size() ? mortar_h.u_env[a] : 0.0) << "\n";
        for (std::size_t a = 0; a < fine.m_env.size(); ++a)
          out << "M," << 0.5 * static_cast<double>(a) + 0.25 << "," << fine.m_env[a] << "," << method.m_env[a] << "," << rigid.m_env[a] << ","
              << (a < mortar_h.m_env.size() ? mortar_h.m_env[a] : 0.0) << "\n";
      }
    }
    std::printf("[pile shake] %s clay, the ground's peak at (%.1f, %.1f) m: fine %.3f mm, the spring's model %.3f, the rigid tie's %.3f\n", what, ff_x, ff_y,
                1e3 * fine.free_field, method.free_field / fine.free_field, rigid.free_field / fine.free_field);
    std::fflush(stdout);
  }
}

TEST(PileShake, DISABLED_TheSpringAgainstAFineModelUnderShaking) { compare(3, 5, 0.25, 0.8); }

// The same in a bigger box (7 x 7 x 7 m) under a longer pulse (0.5 s), whose waves the coarse bricks
// resolve better: the open point of the small box's elastic moment.
TEST(PileShake, DISABLED_ABiggerBoxAndALongerPulse) { compare(7, 7, 0.5, 1.2); }

// A group under shaking: two piles 2 m (3.3 D) apart along the shaking in the 7 m box (the first pile's
// head; the largest moment of either), the method with both piles in one interface (the neighbour
// factor from the real table in yielding clay).
TEST(PileShake, DISABLED_TwoPilesInLine) { compare(7, 7, 0.5, 1.2, {-1.0, 1.0}); }

// The same group on coarse bricks of 0.5 m (the piles at the centres of their brick columns): whether
// the group's extra error is the coarse soil's between the piles (it should then shrink) or the springs'.
TEST(PileShake, DISABLED_TwoPilesInLineOnSmallerBricks) { compare(7, 7, 0.5, 1.2, {-1.0, 1.0}, 0.5); }

// One pile on the same 0.5 m bricks (smaller than the pile's 0.6 m): the single pile's error there, to
// tell the group's own part from the small bricks'.
TEST(PileShake, DISABLED_OnePileOnSmallerBricks) { compare(7, 7, 0.5, 1.2, {0.0}, 0.5); }

// One pile in the 7 m box with its interior nodes moved (bricks of every shape; the pile's own nodes stay
// on a straight line): the spring against the fine model refined from the same distorted bricks.
TEST(PileShake, DISABLED_OnePileInDistortedBricks) { compare(7, 7, 0.5, 1.2, {0.0}, 1.0, true); }

// The pair far apart: 4 m (6.7 D) in a 9 m box, and one pile alone in the same box: whether the pair's
// extra error is the piles' near-field interaction (it should then fade with the spacing).
TEST(PileShake, DISABLED_TwoPilesFarApart) {
  compare(9, 7, 0.5, 1.2, {-2.0, 2.0});
  compare(9, 7, 0.5, 1.2, {0.0});
}

// One pile where the far pair's first pile stands (2.5 m from a fixed wall of the 9 m box): whether the
// pair's error is the position (the soil's motion near the wall) rather than the second pile.
TEST(PileShake, DISABLED_OnePileOffCentre) { compare(9, 7, 0.5, 1.2, {-2.0}); }

// The method through Newmark with Newton at 1e-3 s (OpenSees' path, for a speed comparison with
// OpenSees' embedded beam interface on the same model): the peaks and the run's time, elastic and yielding.
// A longer pile with distant walls: 6 m (10 D, longer than its active length of about 4.3 m) in an
// 11 x 11 x 10 m box (5.5 m from each wall, 4 m below the tip): the slender pile's moments and the head.
TEST(PileShake, DISABLED_ALongerPileFarFromTheWalls) {
  pile_segs = 12;
  ff_x = 3.0;  // 2.5 m from the pile, 3 m from the walls
  ff_y = 5.0;
  compare(11, 10, 0.5, 1.2);
  pile_segs = 6;
  ff_x = ff_y = 1.0;
}

// The same pile under a shorter pulse (0.25 s, 4 Hz: away from the layer's first mode).
TEST(PileShake, DISABLED_ALongerPileAwayFromResonance) {
  pile_segs = 12;
  ff_x = 3.0;
  ff_y = 5.0;
  compare(11, 10, 0.25, 1.2);
  pile_segs = 6;
  ff_x = ff_y = 1.0;
}

// The longer pile with the pile's net density in the coarse models (the soil their bricks keep where the
// pile stands taken off the pile's mass), so every model has the same mass: whether the coarse models'
// extra mass is the spring's excess.
TEST(PileShake, DISABLED_ALongerPileWithItsNetDensity) {
  pile_segs = 12;
  ff_x = 3.0;
  ff_y = 5.0;
  net_pile_density = true;
  compare(11, 10, 0.5, 1.2);
  net_pile_density = false;
  pile_segs = 6;
  ff_x = ff_y = 1.0;
}

// Very long piles: 20 m in an 11 x 11 x 25 m box and 30 m in an 11 x 11 x 35 m box (5 m below the tip),
// the 0.5 s pulse, 1.5 s.
TEST(PileShake, DISABLED_A20mPile) {
  pile_segs = 40;
  ff_x = 3.0;
  ff_y = 5.0;
  compare(11, 25, 0.5, 1.5);
  pile_segs = 6;
  ff_x = ff_y = 1.0;
}
TEST(PileShake, DISABLED_A30mPile) {
  pile_segs = 60;
  ff_x = 3.0;
  ff_y = 5.0;
  compare(11, 35, 0.5, 1.5);
  pile_segs = 6;
  ff_x = ff_y = 1.0;
}

// The spring in PressureDependMultiYield sand (drained medium dense sand, gravity first), with the setup's
// experiment pressure_dependent_elastic (an elastic spring at each brick's geostatic moduli, no sliders):
// how far an elastic spring is from the fine sand model. Newmark references (exact masses).
TEST(PileShake, DISABLED_SandAround3mPile) {
  sand = implicit = true;
  compare(7, 7, 0.5, 1.2);
  sand = implicit = false;
}
TEST(PileShake, DISABLED_SandAround6mPile) {
  sand = implicit = true;
  pile_segs = 12;
  ff_x = 3.0;
  ff_y = 5.0;
  compare(11, 10, 0.5, 1.2);
  pile_segs = 6;
  ff_x = ff_y = 1.0;
  sand = implicit = false;
}

// The truth references (Kind::Solid, Kind::Hole) at two mesh sizes against the staircase fine model,
// the spring, the rigid tie and the mortar tie: the 3 m pile at the centre of the 7 m box, the 0.5 s
// pulse, Newmark at 1e-3 s (exact masses). Ratios over the finest solid pile. FEMORAX_TRUTH_CASES:
// "elastic", "yielding" or both (default); FEMORAX_TRUTH_KINDS: a subset of "sA sB hA hB fine spring
// rigid mortar" (default: all).
TEST(PileShake, DISABLED_TheTruthReferences) {
  pile_dx = {0.0};
  distort = false;
  brick = std::getenv("FEMORAX_TRUTH_BRICK") ? std::atof(std::getenv("FEMORAX_TRUTH_BRICK")) : 1.0;  // the coarse models' bricks
  // FEMORAX_TRUTH_BOX, _DEPTH (m), _SEGS (the pile's 0.5 m segments): another box and pile (default 7, 7, 6).
  const double box = std::getenv("FEMORAX_TRUTH_BOX") ? std::atof(std::getenv("FEMORAX_TRUTH_BOX")) : 7.0;
  const double depth = std::getenv("FEMORAX_TRUTH_DEPTH") ? std::atof(std::getenv("FEMORAX_TRUTH_DEPTH")) : 7.0;
  pile_segs = std::getenv("FEMORAX_TRUTH_SEGS") ? std::atoi(std::getenv("FEMORAX_TRUTH_SEGS")) : 6;
  nx = ny = static_cast<int>(std::lround(box / brick));
  nz = static_cast<int>(std::lround(depth / brick));
  pulse = 0.5;
  implicit = true;
  const double dt = std::getenv("FEMORAX_PILE_DT") ? std::atof(std::getenv("FEMORAX_PILE_DT")) : 1.0e-3;
  const double seconds = std::getenv("FEMORAX_PILE_SECONDS") ? std::atof(std::getenv("FEMORAX_PILE_SECONDS")) : 1.2;
  const int steps = static_cast<int>(std::lround(seconds / dt));
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_pile_truth_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const std::string cases = std::getenv("FEMORAX_TRUTH_CASES") ? std::getenv("FEMORAX_TRUTH_CASES") : "elastic yielding";
  const std::string kinds = std::getenv("FEMORAX_TRUTH_KINDS") ? std::getenv("FEMORAX_TRUTH_KINDS") : "sA sB hA hB fine spring rigid mortar";  // and "ebip": OpenSees' interface, exact
  const auto wanted = [&](const std::string& k) { return (" " + kinds + " ").find(" " + k + " ") != std::string::npos; };
  const RingMeshSize A{4, 2, 12, 0.125}, B{6, 3, 18, 0.0625};
  sand = std::getenv("FEMORAX_TRUTH_SAND") != nullptr;  // PressureDependMultiYield sand, gravity first
  // FEMORAX_TRUTH_EXPLICIT (sand): gravity static and elastic, the switch to plastic, then CentralDifference:
  // FEMORAX_TRUTH_SETTLE seconds with no shaking (default 1), the clock set to 0, the pulse.
  if (std::getenv("FEMORAX_TRUTH_EXPLICIT")) {
    implicit = false;
    settle_seconds = std::getenv("FEMORAX_TRUTH_SETTLE") ? std::atof(std::getenv("FEMORAX_TRUTH_SETTLE")) : 1.0;
  }
  for (const bool yielding : {false, true}) {
    if (sand && !yielding) continue;
    const std::string what = sand ? "sand" : yielding ? "yielding" : "elastic";
    if (cases.find(what) == std::string::npos) continue;
    struct Run {
      std::string name;
      Shake h;
    };
    std::vector<Run> runs;
    const auto run = [&](const std::string& name, Kind kind, const RingMeshSize& size) {
      if (!wanted(name)) return;
      ring_size = size;
      const auto t0 = std::chrono::steady_clock::now();
      Shake h = head_history(shaking_model(kind, yielding), yielding, dt, steps, (dir / (name + ".txt")).string());
      const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      if (h.head.size() < static_cast<std::size_t>(steps)) {
        std::printf("[pile truth] %s, %s: stopped early (%zu records)\n", what.c_str(), name.c_str(), h.head.size());
        return;
      }
      double hp = 0.0, mp = 0.0;
      for (std::size_t k = 0; k < h.head.size(); ++k) {
        hp = std::max(hp, std::abs(h.head[k]));
        mp = std::max(mp, h.moment[k]);
      }
      std::printf("[pile truth] %s, %-6s: head %.4f mm, largest moment %.4f kN m (%.0f s)\n", what.c_str(), name.c_str(), 1e3 * hp, mp, sec);
      std::fflush(stdout);
      runs.push_back({name, std::move(h)});
    };
    run("sA", Kind::Solid, A);
    run("sB", Kind::Solid, B);
    run("hA", Kind::Hole, A);
    run("hB", Kind::Hole, B);
    run("fine", Kind::Fine, A);
    run("spring", Kind::Method, A);
    run("rigid", Kind::RigidTie, A);
    run("mortar", Kind::MortarTie, A);
    run("ebip", Kind::OpenSeesTie, A);
    if (runs.empty()) continue;
    const Shake& ref = runs.front().h;  // the first run that finished (sB when only it and later ones run)
    const auto peak = [](const std::vector<double>& v) {
      double p = 0.0;
      for (const double x : v) p = std::max(p, std::abs(x));
      return p;
    };
    const auto env_err = [](const std::vector<double>& a, const std::vector<double>& r) {
      double e = 0.0, pk = 0.0;
      for (std::size_t i = 0; i < r.size() && i < a.size(); ++i) {
        e = std::max(e, std::abs(a[i] - r[i]));
        pk = std::max(pk, r[i]);
      }
      return pk > 0.0 ? e / pk : 0.0;
    };
    const Shake* sB = &ref;
    for (const auto& r : runs)
      if (r.name == "sB") sB = &r.h;
    for (const auto& r : runs)
      std::printf("[pile truth] %s, %-6s over the finest solid pile: head %.3f, moment %.3f; envelopes along the pile: displacement %.3f, moment %.3f\n", what.c_str(),
                  r.name.c_str(), peak(r.h.head) / peak(sB->head), peak(r.h.moment) / peak(sB->moment), env_err(r.h.u_env, sB->u_env), env_err(r.h.m_env, sB->m_env));
    if (const char* out_dir = std::getenv("FEMORAX_PILE_PROFILES")) {
      std::ofstream out(std::string(out_dir) + "/truth_" + what + ".csv");
      out << "kind,depth";
      for (const auto& r : runs) out << "," << r.name;
      out << "\n";
      for (std::size_t a = 0; a < sB->u_env.size(); ++a) {
        out << "u," << 0.5 * static_cast<double>(a);
        for (const auto& r : runs) out << "," << r.h.u_env[a];
        out << "\n";
      }
      for (std::size_t a = 0; a < sB->m_env.size(); ++a) {
        out << "M," << 0.5 * static_cast<double>(a) + 0.25;
        for (const auto& r : runs) out << "," << r.h.m_env[a];
        out << "\n";
      }
    }
    std::fflush(stdout);
  }
  implicit = sand = false;
  settle_seconds = 0.0;
  pile_segs = 6;
}

TEST(PileShake, DISABLED_TheSpringWithNewmark) {
  nx = ny = nz = 7;
  pulse = 0.5;
  pile_dx = {0.0};
  brick = 1.0;
  distort = false;
  implicit = true;
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_pile_shake_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  for (const bool yielding : {false, true}) {
    const auto h = head_history(shaking_model(Kind::Method, yielding), yielding, 1e-3, 1200, (dir / "newmark.txt").string());
    double hp = 0.0, mp = 0.0;
    for (std::size_t k = 0; k < h.head.size(); ++k) {
      hp = std::max(hp, std::abs(h.head[k]));
      mp = std::max(mp, h.moment[k]);
    }
    std::printf("[pile shake, Newmark] %s clay: %zu steps, head peak %.4f mm, largest moment %.4f kN m\n", yielding ? "yielding" : "elastic", h.head.size(),
                1e3 * hp, mp);
  }
  implicit = false;
}

}  // namespace
