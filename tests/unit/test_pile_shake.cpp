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
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

#include "compile/pile_interface.hpp"
#include "compile/pile_patch.hpp"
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
constexpr double R = 0.3, Esoil = 30.0e3, nusoil = 0.3, rho_soil = 2.0, Ep = 30.0e6, rho_pile = 2.5, su = 30.0;
constexpr std::int32_t kPileNode = 100000, kPileElem = 90000;

std::vector<std::array<double, 3>> grid_x() {
  std::vector<std::array<double, 3>> x;
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny; ++j)
      for (int k = 0; k <= nz; ++k) x.push_back({1.0 * i, 1.0 * j, 1.0 * k});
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
std::vector<Point3> pile_nodes() {
  std::vector<Point3> p;
  for (int a = 0; a <= 6; ++a) p.push_back({0.5 * nx, 0.5 * ny, 1.0 * nz - 0.5 * a});
  return p;
}
bool on_side(const std::array<double, 3>& p) { return p[0] < 1e-9 || p[0] > nx - 1e-9 || p[1] < 1e-9 || p[1] > ny - 1e-9 || p[2] < 1e-9; }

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
  if (yielding) {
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
  m.materials.push_back({2, femorax::io::ElasticSection3dData{Ep, A, I, I, Ep / 2.4, 2.0 * I}, {}});
  femorax::io::ElementGroup soil;
  soil.id = "soil";
  soil.type = femorax::io::ElementType::StdBrick;
  soil.material = 1;
  soil.lumped = true;
  for (std::size_t e = 0; e < bricks.size(); ++e) {
    if (skip && (*skip)[e]) continue;
    soil.tags.push_back(static_cast<std::int32_t>(e + 1));
    for (const auto n : bricks[e]) soil.connectivity.push_back(n + 1);
  }
  m.elements.push_back(soil);
  const auto pile = pile_nodes();
  for (std::size_t a = 0; a < pile.size(); ++a) {
    m.nodes.tags.push_back(kPileNode + static_cast<std::int32_t>(a));
    m.nodes.ndf.push_back(6);
    m.nodes.coords.insert(m.nodes.coords.end(), {pile[a][0], pile[a][1], pile[a][2]});
  }
  femorax::io::ElementGroup beam;
  beam.id = "pile";
  beam.type = femorax::io::ElementType::DispBeamColumn;
  beam.material = 2;
  beam.beam.vecxz = {1.0, 0.0, 0.0};
  beam.beam.points = 3;
  beam.beam.density = rho_pile;
  for (std::size_t s = 0; s + 1 < pile.size(); ++s) {
    beam.tags.push_back(kPileElem + static_cast<std::int32_t>(s));
    beam.connectivity.insert(beam.connectivity.end(), {kPileNode + static_cast<std::int32_t>(s), kPileNode + static_cast<std::int32_t>(s + 1)});
  }
  m.elements.push_back(beam);
  return m;
}

enum class Kind { Method, Fine, RigidTie };

Model shaking_model(Kind kind, bool yielding) {
  const auto x0 = grid_x();
  const auto b0 = grid_bricks();
  const auto pile = pile_nodes();
  Model m;
  if (kind == Kind::Fine) {
    std::vector<Brick8> geo(b0.size());
    for (std::size_t b = 0; b < geo.size(); ++b)
      for (std::size_t a = 0; a < 8; ++a) geo[b][a] = x0[static_cast<std::size_t>(b0[b][a])];
    auto pts = pile_surface_points(pile, R, 12, 3);
    locate_surface_points(BrickSearch(geo), pts);
    std::vector<std::int32_t> all(b0.size());
    for (std::size_t b = 0; b < all.size(); ++b) all[b] = static_cast<std::int32_t>(b);
    const BrickSheets sheets = brick_sheets(b0);
    PatchCutOptions opt;
    opt.h_near = 0.5 * R;
    opt.h_along = 0.5;
    PatchRefinement r = refine_patch(x0, b0, all, sheets, patch_cuts(x0, b0, all, sheets, pile, R, pts, opt));
    const auto tied = pile_tied_nodes(r.x, pile, R, 0.25 * pile_small_brick(R, opt.h_near) + 1e-9);
    const PileTie tie = pile_tie(r, pile, tied);
    m = base_model(r.x, r.bricks, &tie.inside, yielding);
    // Each tied node's three DOFs from the pile nodes' (the tie's columns below 6 x pile nodes).
    const int nb = static_cast<int>(6 * pile.size());
    std::vector<std::vector<femorax::io::WeightedDof::Term>> rows(3 * r.x.size());
    std::vector<char> is_tied(r.x.size(), 0);
    for (const auto& t : tied) is_tied[static_cast<std::size_t>(t.node)] = 1;
    for (const auto& t : tie.T) {
      const auto n = static_cast<std::size_t>(t.row / 3);
      if (!is_tied[n] || t.col >= nb || t.value == 0.0) continue;
      rows[static_cast<std::size_t>(t.row)].push_back({kPileNode + t.col / 6, t.col % 6, t.value});
    }
    for (std::size_t n = 0; n < r.x.size(); ++n) {
      if (!is_tied[n] || on_side(r.x[n])) continue;
      for (int k = 0; k < 3; ++k) {
        femorax::io::WeightedDof w;
        w.node = static_cast<std::int32_t>(n + 1);
        w.dof = k;
        w.terms = rows[3 * n + static_cast<std::size_t>(k)];
        m.weighted_dofs.push_back(w);
      }
    }
  } else {
    m = base_model(x0, b0, nullptr, yielding);
    if (kind == Kind::Method) {
      femorax::io::PileInterface face;
      face.radius = R;
      face.elements = m.elements[1].tags;
      m.pile_interfaces.push_back(face);
    } else {
      // The rigid tie: each pile node embedded (with its rotations) in the brick it stands in.
      std::vector<Brick8> geo(b0.size());
      for (std::size_t b = 0; b < geo.size(); ++b)
        for (std::size_t a = 0; a < 8; ++a) geo[b][a] = x0[static_cast<std::size_t>(b0[b][a])];
      const BrickSearch search(geo);
      for (std::size_t a = 0; a < pile.size(); ++a) {
        Point3 xi{};
        std::array<double, 8> N{};
        const std::int32_t b = search.locate(pile[a], xi, N);
        if (b < 0) continue;
        m.embedded_nodes.push_back({kPileNode + static_cast<std::int32_t>(a), b + 1, true});
      }
    }
  }
  return m;
}

struct Shake {
  std::vector<double> head;    // the head's x displacement, every step
  std::vector<double> moment;  // the largest bending moment along the pile, every step
};

// Runs a model through run_model under the base pulse: the head's x displacement and the largest
// bending moment along the pile (EI times each element's mean curvature, from its nodes' rotations
// about y) at every step.
Shake head_history(Model m, bool yielding, double dt, int steps, const std::string& file) {
  femorax::io::PathSeries ps;
  ps.tag = 1;
  ps.dt = dt;
  const double Tp = pulse, amp = yielding ? 6.0 : 2.0;  // a one-sine pulse
  for (int k = 0; k <= steps + 2; ++k) {
    const double t = k * dt;
    ps.values.push_back(t < Tp ? amp * std::sin(2.0 * M_PI * t / Tp) : 0.0);
  }
  m.time_series.push_back(ps);
  m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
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
  for (int a = 0; a <= 6; ++a) nr.nodes.push_back(kPileNode + a);
  nr.dofs = {1, 5};
  m.recorders.push_back({"d", nr, {}});
  m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
  if (yielding) m.process.push_back({"s", "", femorax::io::UpdateMaterialStageStep{{1}, 1}});
  m.process.push_back({"1", "", femorax::io::PatternStep{2}});
  femorax::io::AnalysisStep st;
  st.name = "shake";
  st.type = femorax::io::AnalysisType::Transient;
  st.integrator = femorax::io::Integrator::CentralDifference;
  st.dt = dt;
  st.num_steps = steps;
  st.numberer = "Plain";
  st.system = "BandGeneral";
  m.process.push_back({"2", "", st});
  femorax::exec::RunOptions o;
  o.verbose = true;
  femorax::exec::run_model(m, o);
  Shake h;
  const double EI = Ep * M_PI * R * R * R * R / 4.0, len = 0.5;
  std::ifstream in(file);
  for (std::string line; std::getline(in, line);) {
    std::istringstream ss(line);
    std::vector<double> r;
    for (double v; ss >> v;) r.push_back(v);
    if (r.size() != 15) continue;
    h.head.push_back(r[1]);
    double mmax = 0.0;
    for (int a = 0; a < 6; ++a) mmax = std::max(mmax, std::abs(EI * (r[static_cast<std::size_t>(2 * a + 4)] - r[static_cast<std::size_t>(2 * a + 2)]) / len));
    h.moment.push_back(mmax);
  }
  return h;
}

void compare(int box, int depth, double period, double seconds) {
  nx = ny = box;
  nz = depth;
  pulse = period;
  const fs::path dir = fs::temp_directory_path() / ("femorax_test_pile_shake_" + std::to_string(::getpid()));
  fs::create_directories(dir);
  const double dt = 2.0e-5;
  const int steps = static_cast<int>(std::lround(seconds / dt));
  for (const bool yielding : {false, true}) {
    const char* what = yielding ? "yielding" : "elastic";
    const auto fine = head_history(shaking_model(Kind::Fine, yielding), yielding, dt, steps, (dir / "fine.txt").string());
    const auto method = head_history(shaking_model(Kind::Method, yielding), yielding, dt, steps, (dir / "method.txt").string());
    const auto rigid = head_history(shaking_model(Kind::RigidTie, yielding), yielding, dt, steps, (dir / "rigid.txt").string());
    if (fine.head.size() != static_cast<std::size_t>(steps) || method.head.size() != fine.head.size() || rigid.head.size() != fine.head.size()) {
      ADD_FAILURE() << "a run stopped early";
      return;
    }
    const auto peak_of = [](const std::vector<double>& v) {
      double p = 0.0;
      for (const double x : v) p = std::max(p, std::abs(x));
      return p;
    };
    const double hf = peak_of(fine.head), hm = peak_of(method.head), hr = peak_of(rigid.head);
    const double mf = peak_of(fine.moment), mm = peak_of(method.moment), mr = peak_of(rigid.moment);
    std::printf("[pile shake] %d x %d x %d box, pulse %.2f s, %s clay: the head's peak (relative to the base) fine %.3f mm, the spring %.3f, the rigid tie %.3f; the largest "
                "moment fine %.3f kN m, the spring %.3f (%.3f), the rigid tie %.3f (%.3f)\n",
                nx, ny, nz, pulse, what, 1e3 * hf, hm / hf, hr / hf, mf, mm, mm / mf, mr, mr / mf);
    std::fflush(stdout);
  }
}

TEST(PileShake, DISABLED_TheSpringAgainstAFineModelUnderShaking) { compare(3, 5, 0.25, 0.8); }

// The same in a bigger box (7 x 7 x 7 m) under a longer pulse (0.5 s), whose waves the coarse bricks
// resolve better: the open point of the small box's elastic moment.
TEST(PileShake, DISABLED_ABiggerBoxAndALongerPulse) { compare(7, 7, 0.5, 1.2); }

}  // namespace
