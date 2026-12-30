// H5DRM end to end (exec/drm_load.hpp): the Domain Reduction Method reproduces a free field
// it is given. The free field is the response of a 1 x 1 x 8 laminar column (two layers) to a
// base acceleration pulse, run with ExplicitDifference; its total motion (the recorded
// relative motion plus the ground motion, integrated by the same recurrence) is written to a
// DRM file for the nodes of a one-element DRM layer around a 6 x 6 x 8 box of the same
// layers, whose outer faces are fixed and which has no base excitation. With the same
// element equations, the same integrator and the same step, the DRM forces make every node
// inside the layer move exactly as the free field (linear superposition of the discrete
// recurrence), to rounding: checked for every node inside and on the DRM boundary. The file
// is in the model's frame (schema 1.0: read as it is, no flip of z), or in a frame turned
// about an oblique axis, stations and motions alike, which the pattern's coordinate
// transformation turns back.

#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <unistd.h>

#include "../common/drm_writer.hpp"
#include "../common/synthetic_models.hpp"
#include "exec/explicit_analysis.hpp"
#include "io/support.hpp"

namespace {

using namespace femorax;
namespace fs = std::filesystem;
constexpr int kNz = 8, kBox = 6, kSteps = 400;
constexpr double kDz = 0.5, kDt = 2e-4;

std::string temp_file(const std::string& name) {
  const fs::path d = fs::temp_directory_path() / ("femorax_test_drm_ff_" + std::to_string(::getpid()));
  fs::create_directories(d);
  return (d / name).string();
}

std::vector<std::vector<double>> read_rows(const std::string& file) {
  std::vector<std::vector<double>> rows;
  std::ifstream in(file);
  for (std::string line; std::getline(in, line);) {
    std::istringstream s(line);
    std::vector<double> r;
    for (double x; s >> x;) r.push_back(x);
    if (!r.empty()) rows.push_back(r);
  }
  return rows;
}

// A windowed sine, zero with zero slope at t = 0 and after kPulse.
constexpr double kPulse = 0.04;
double pulse(double t) {
  if (t <= 0.0 || t >= kPulse) return 0.0;
  const double w = std::sin(M_PI * t / kPulse);
  return 4.0 * std::sin(2 * M_PI * 50.0 * t) * w * w;
}

// GroundMotions' evaluation of the Path series (PathSeries::getFactor), at the integrator's
// accumulated time.
double ag_at(const io::PathSeries& s, double t) {
  if (t < 0.0) return 0.0;
  const double incr = t / *s.dt;
  const auto i1 = static_cast<long long>(std::floor(incr));
  if (i1 + 1 >= static_cast<long long>(s.values.size())) return 0.0;
  return s.factor * (s.values[i1] + (s.values[i1 + 1] - s.values[i1]) * (incr - static_cast<double>(i1)));
}

// Newmark (average acceleration) with Newton: the implicit counterpart of explicit_stage.
io::AnalysisStep newmark_stage() {
  io::AnalysisStep a;
  a.name = "shake";
  a.type = io::AnalysisType::Transient;
  a.dt = kDt;
  a.num_steps = kSteps;
  a.integrator = io::Integrator::Newmark;
  a.gamma = 0.5;
  a.beta = 0.25;
  a.algorithm = io::Algorithm::Newton;
  a.numberer = "Plain";
  a.system = "BandGeneral";
  a.test_type = io::TestType::NormDispIncr;
  a.test_tol = 1e-13;
  a.test_max_iter = 10;
  return a;
}

io::AnalysisStep explicit_stage() {
  io::AnalysisStep a;
  a.name = "shake";
  a.dt = kDt;
  a.num_steps = kSteps;
  a.integrator = io::Integrator::ExplicitDifference;
  return a;
}

template <class Tags>
void add_node_recorder(io::Model& m, const std::string& name, const std::string& file, io::NodeResponse r,
                       const Tags& nodes) {
  io::NodeRecorder nr;
  nr.file = file;
  nr.response = r;
  nr.time = true;
  nr.precision = 17;
  nr.nodes.assign(nodes.begin(), nodes.end());
  nr.dofs = {1, 2, 3};
  m.recorders.push_back({name, nr, {}});
  m.process.push_back({"0" + name, "", io::RecorderStep{name}});
}

// damped: Rayleigh damping (the synthetic column's coefficients) in the free-field column
// and in the whole box, DRM layer included: the DRM forces then carry the layer's damping
// (docs/design.md, "Damped DRM layer"), with the free field's velocity from central
// differences of its displacement samples. Returns the largest difference from the free
// field over the box's inside, relative to the largest displacement.
enum class Damping { None, Rayleigh, Uniform };

// All elements of a model in one Uniform damping region (5 % over 0.1-10 Hz).
void damp_uniform(io::Model& m) {
  io::UniformDampingRegion r;
  r.id = "soil";
  r.ratio = 0.05;
  r.freq1 = 0.1;
  r.freq2 = 10.0;
  for (const auto& g : m.elements) r.elements.insert(r.elements.end(), g.tags.begin(), g.tags.end());
  m.uniform.push_back(r);
}

// embedded: a node (3 DOFs, no mass, no element) embedded at the centre of a brick inside the
// box (docs/design.md, "Exact constraints u = T q"): the box is unchanged, and the node's
// recorded displacement, velocity and acceleration are the mean of its host's eight corners.
// mixed: the file holds three histories for each level and every station's motion as a weighted sum of them (DRM_Data/mix).
double free_field_box(Damping damping, bool implicit = false, bool rotated = false, bool embedded = false, bool mixed = false) {

  // 1. The free field: a 1 x 1 x 8 laminar column, base pulse in x.
  femorax::testing::ColumnSpec cs;
  cs.nx = cs.ny = 1;
  cs.nz = kNz;
  cs.dz = kDz;
  cs.element = io::ElementType::SSPbrick;
  cs.damping = damping == Damping::Rayleigh;
  io::Model col = femorax::testing::soil_column(cs);
  if (damping == Damping::Uniform) damp_uniform(col);
  io::PathSeries ps;
  ps.tag = 1;
  ps.factor = 1.0;
  ps.dt = kDt;
  for (int k = 0; k <= kSteps + 2; ++k) ps.values.push_back(pulse(k * kDt));
  col.time_series.push_back(ps);
  col.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
  std::vector<std::int32_t> line;  // the corner line, base to top: node tag(0, 0, k)
  for (int k = 0; k <= kNz; ++k) line.push_back(1 + 4 * k);
  const std::string cd = temp_file("col_disp.txt"), ca = temp_file("col_accel.txt");
  add_node_recorder(col, "d", cd, io::NodeResponse::Disp, line);
  add_node_recorder(col, "a", ca, io::NodeResponse::Accel, line);
  col.process.push_back({"1", "", io::PatternStep{2}});
  col.process.push_back({"2", "", implicit ? newmark_stage() : explicit_stage()});
  exec::RunOptions o;
  o.verbose = false;
  o.renumbering = compile::Renumbering::Off;
  exec::run_model(col, o);
  const auto rd = read_rows(cd), ra = read_rows(ca);
  EXPECT_EQ(rd.size(), static_cast<std::size_t>(kSteps));
  if (rd.size() != static_cast<std::size_t>(kSteps)) return 1.0;

  // Total motion: relative + ground, the ground displacement by ExplicitDifference's own
  // recurrence (v += dt a_n, u += dt v, a at the new time) from rest.
  std::vector<double> ug(kSteps + 1, 0.0), agv(kSteps + 1, 0.0);
  {
    double v = 0.0, u = 0.0, t = 0.0, a = 0.0;
    for (int n = 0; n < kSteps; ++n) {
      if (implicit) {  // Newmark's own recurrence (average acceleration)
        const double a_new = ag_at(ps, t + kDt);
        u += kDt * v + 0.25 * kDt * kDt * (a + a_new);
        v += 0.5 * kDt * (a + a_new);
      } else {
        v += kDt * a;
        u += kDt * v;
      }
      t += kDt;
      a = ag_at(ps, t);
      ug[n + 1] = u;
      agv[n + 1] = a;
    }
  }
  // free[k][n][c]: the total free-field displacement (and acceleration) of level k after
  // step n + 1, component c.
  auto total = [&](const std::vector<std::vector<double>>& rows, const std::vector<double>& g, int n, int k, int c) {
    const double rel = rows[static_cast<std::size_t>(n)][static_cast<std::size_t>(1 + 3 * k + c)];
    return c == 0 ? rel + g[static_cast<std::size_t>(n + 1)] : rel;
  };

  // 2. The box: 6 x 6 x 8, the same layers, outer faces fixed, no laminar ties, no base
  // excitation. DRM layer: the outer ring of elements and the bottom layer.
  femorax::testing::ColumnSpec bs = cs;
  bs.nx = bs.ny = kBox;
  io::Model box = femorax::testing::soil_column(bs);
  if (damping == Damping::Uniform) damp_uniform(box);
  box.equal_dof = {};
  const int NX = kBox + 1;
  auto tag = [&](int i, int j, int k) { return 1 + i + NX * (j + NX * k); };
  for (int k = 1; k <= kNz; ++k)
    for (int j = 0; j <= kBox; ++j)
      for (int i = 0; i <= kBox; ++i)
        if (i == 0 || j == 0 || i == kBox || j == kBox)
          for (int d = 1; d <= 3; ++d) {
            box.fix.node.push_back(tag(i, j, k));
            box.fix.dof.push_back(d);
          }
  // Stations: the nodes of the layer's elements; boundary: on the surface of the inside
  // region (1 <= i, j <= 5, k >= 1).
  femorax::testing::DrmData d;
  std::vector<std::int32_t> inside;
  std::map<std::int32_t, int> level;
  for (int k = 0; k <= kNz; ++k)
    for (int j = 0; j <= kBox; ++j)
      for (int i = 0; i <= kBox; ++i) {
        const bool in_closure = i >= 1 && i <= kBox - 1 && j >= 1 && j <= kBox - 1 && k >= 1;
        const bool on_layer = !(i >= 2 && i <= kBox - 2 && j >= 2 && j <= kBox - 2 && k >= 2);
        level[tag(i, j, k)] = k;
        if (in_closure) inside.push_back(tag(i, j, k));
        if (!on_layer) continue;
        d.xyz.insert(d.xyz.end(), {static_cast<double>(i), static_cast<double>(j), -kNz * kDz + k * kDz});
        d.internal.push_back(in_closure ? 1 : 0);
      }
  const auto S = d.internal.size();
  d.samples = kSteps + 1;
  d.dt = kDt;
  d.tstart = 0.0;
  d.tend = kSteps * kDt;
  d.disp.assign(3 * S * static_cast<std::size_t>(d.samples), 0.0);
  d.acc = d.disp;
  for (std::size_t st = 0; st < S; ++st) {
    const int k = static_cast<int>(std::lround((d.xyz[3 * st + 2] + kNz * kDz) / kDz));
    for (int n = 0; n < kSteps; ++n)
      for (int c = 0; c < 3; ++c) {
        const std::size_t r = (3 * st + static_cast<std::size_t>(c)) * static_cast<std::size_t>(d.samples) +
                              static_cast<std::size_t>(n + 1);
        d.disp[r] = total(rd, ug, n, k, c);
        d.acc[r] = total(ra, agv, n, k, c);
      }
  }
  // The turned file frame: a rotation R by 40 degrees about the axis (1, 2, 2) / 3 and the
  // origin c; the file holds R^T (x - c) and R^T u, and the pattern's transformation (T = R,
  // x0 = c) turns both back.
  double R[3][3];
  const double ccen[3] = {3.0, 3.0, -4.0};
  if (rotated) {
    const double ax[3] = {1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0}, th = 40.0 * M_PI / 180.0;
    const double co = std::cos(th), si = std::sin(th);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) R[i][j] = (i == j ? co : 0.0) + (1.0 - co) * ax[i] * ax[j];
    R[0][1] -= si * ax[2];
    R[0][2] += si * ax[1];
    R[1][0] += si * ax[2];
    R[1][2] -= si * ax[0];
    R[2][0] -= si * ax[1];
    R[2][1] += si * ax[0];
    auto turn_back = [&](double* v, const double* shift) {  // v <- R^T (v - shift)
      const double w[3] = {v[0] - shift[0], v[1] - shift[1], v[2] - shift[2]};
      for (int i = 0; i < 3; ++i) v[i] = R[0][i] * w[0] + R[1][i] * w[1] + R[2][i] * w[2];
    };
    const double zero[3] = {0.0, 0.0, 0.0};
    for (std::size_t st = 0; st < S; ++st) {
      turn_back(&d.xyz[3 * st], ccen);
      for (auto* h : {&d.disp, &d.acc})
        for (std::int64_t n = 0; n < d.samples; ++n) {
          const auto at = [&](int c) {
            return (3 * st + static_cast<std::size_t>(c)) * static_cast<std::size_t>(d.samples) + static_cast<std::size_t>(n);
          };
          double v[3] = {(*h)[at(0)], (*h)[at(1)], (*h)[at(2)]};
          turn_back(v, zero);
          for (int c = 0; c < 3; ++c) (*h)[at(c)] = v[c];
        }
    }
  }
  // Every station of a level has the level's motion u. The file holds u + q, u - q and 3 u + 2 q for it, q another
  // level's motion, from the top level down and with rows nobody uses between; a station takes half and half of
  // them or a sum of all three, in turn.
  if (mixed) {
    std::vector<std::size_t> of(kNz + 1);
    std::vector<int> k_of;
    for (int k = 0; k <= kNz; ++k)
      for (int j = 0; j <= kBox; ++j)
        for (int i = 0; i <= kBox; ++i)
          if (!(i >= 2 && i <= kBox - 2 && j >= 2 && j <= kBox - 2 && k >= 2)) {
            of[static_cast<std::size_t>(k)] = k_of.size();
            k_of.push_back(k);
          }
    const auto T = static_cast<std::size_t>(d.samples);
    const std::size_t block = 9 + 4000;  // rows of a level: three histories, then unused ones
    femorax::testing::DrmData x = d;
    for (auto [from, to] : {std::pair{&d.disp, &x.disp}, std::pair{&d.acc, &x.acc}}) {
      to->assign(block * (kNz + 1) * T, 1e30);
      for (int k = 0; k <= kNz; ++k)
        for (std::size_t r = 0; r < 3 * T; ++r) {
          const double u = (*from)[3 * T * of[static_cast<std::size_t>(k)] + r], q = (*from)[3 * T * of[static_cast<std::size_t>((k + 3) % (kNz + 1))] + r];
          double* row = to->data() + block * static_cast<std::size_t>(kNz - k) * T + r;
          row[0] = u + q;
          row[3 * T] = u - q;
          row[6 * T] = 3 * u + 2 * q;
        }
    }
    x.mix_start = {0};
    for (std::size_t s = 0; s < S; ++s) {
      const auto row = static_cast<std::int32_t>(block * static_cast<std::size_t>(kNz - k_of[s]));
      if (s % 2 == 0) {  // u = (u + q) / 2 + (u - q) / 2
        x.mix_row.insert(x.mix_row.end(), {row, row + 3});
        x.mix_weight.insert(x.mix_weight.end(), {0.5, 0.5});
      } else {  // u = (3 u + 2 q) / 4 + (u - q) / 2 - (u + 0 q) / 4, the last from both others
        x.mix_row.insert(x.mix_row.end(), {row + 6, row + 3, row, row + 3});
        x.mix_weight.insert(x.mix_weight.end(), {0.25, 0.5, -0.125, -0.125});
      }
      x.mix_start.push_back(static_cast<std::int64_t>(x.mix_row.size()));
    }
    d = x;
  }
  const std::string drm = temp_file("free_field.h5drm");
  femorax::testing::write_drm_file(drm, d);
  io::H5DrmPattern hp;
  hp.tag = 3;
  hp.file = hp.path = drm;
  hp.distance_tolerance = 1e-6;
  if (rotated) {
    hp.do_coordinate_transformation = true;
    for (int i = 0; i < 3; ++i) {
      hp.x0[i] = ccen[i];
      for (int j = 0; j < 3; ++j) hp.T[i][j] = R[i][j];
    }
  }
  box.drm_patterns.push_back(hp);
  const std::string bd = temp_file("box_disp.txt");
  add_node_recorder(box, "d", bd, io::NodeResponse::Disp, inside);
  std::vector<std::int32_t> corners;
  const std::int32_t emb = 999999;
  if (embedded) {
    const int ci = 2, cj = 3, ck = 4;  // the host's lowest corner
    for (int dk = 0; dk < 2; ++dk)
      for (int dj = 0; dj < 2; ++dj)
        for (int di = 0; di < 2; ++di) corners.push_back(tag(ci + di, cj + dj, ck + dk));
    std::int32_t host = -1;
    for (const auto& g : box.elements)
      for (std::size_t e = 0; e < g.size() && host < 0; ++e) {
        int hits = 0;
        for (int a = 0; a < 8; ++a)
          hits += std::count(corners.begin(), corners.end(), g.connectivity[8 * e + static_cast<std::size_t>(a)]) > 0;
        if (hits == 8) host = g.tags[e];
      }
    EXPECT_GE(host, 0);
    std::size_t c0 = 0;
    while (box.nodes.tags[c0] != corners[0]) ++c0;
    box.nodes.tags.push_back(emb);
    box.nodes.ndf.push_back(3);
    box.nodes.coords.insert(box.nodes.coords.end(), {box.nodes.coords[3 * c0] + 0.5, box.nodes.coords[3 * c0 + 1] + 0.5,
                                                     box.nodes.coords[3 * c0 + 2] + 0.5 * kDz});
    box.embedded_nodes.push_back({emb, host, false});
    std::vector<std::int32_t> watched = corners;
    watched.push_back(emb);
    add_node_recorder(box, "ed", temp_file("emb_disp.txt"), io::NodeResponse::Disp, watched);
    add_node_recorder(box, "ev", temp_file("emb_vel.txt"), io::NodeResponse::Vel, watched);
    add_node_recorder(box, "ea", temp_file("emb_accel.txt"), io::NodeResponse::Accel, watched);
  }
  box.process.push_back({"1", "", io::PatternStep{3}});
  box.process.push_back({"2", "", implicit ? newmark_stage() : explicit_stage()});
  io::check_supported(box, io::Capabilities{});
  exec::run_model(box, o);
  const auto rb = read_rows(bd);
  EXPECT_EQ(rb.size(), static_cast<std::size_t>(kSteps));
  if (rb.size() != static_cast<std::size_t>(kSteps)) return 1.0;

  double worst = 0.0, scale = 0.0;
  for (int n = 0; n < kSteps; ++n)
    for (std::size_t q = 0; q < inside.size(); ++q) {
      const int k = level[inside[q]];
      for (int c = 0; c < 3; ++c) {
        const double want = total(rd, ug, n, k, c);
        scale = std::max(scale, std::abs(want));
        worst = std::max(worst, std::abs(rb[static_cast<std::size_t>(n)][1 + 3 * q + static_cast<std::size_t>(c)] - want));
      }
    }
  if (embedded) {
    for (const char* f : {"emb_disp.txt", "emb_vel.txt", "emb_accel.txt"}) {
      const auto re = read_rows(temp_file(f));
      EXPECT_EQ(re.size(), static_cast<std::size_t>(kSteps));
      double peak = 0.0, err = 0.0;
      for (const auto& row : re)
        for (int c = 0; c < 3; ++c) {
          double mean = 0.0;
          for (int a = 0; a < 8; ++a) mean += 0.125 * row[static_cast<std::size_t>(1 + 3 * a + c)];
          peak = std::max(peak, std::abs(mean));
          err = std::max(err, std::abs(row[static_cast<std::size_t>(1 + 3 * 8 + c)] - mean));
        }
      std::printf("[ the embedded node's %s: the mean of its host's corners within %.2e of the peak %.3e ]\n", f,
                  err / peak, peak);
      EXPECT_GT(peak, 0.0);
      EXPECT_LE(err, 1e-13 * peak) << f;
    }
  }
  std::printf("[ DRM box%s%s: %zu stations, %zu nodes inside the layer, %d steps: largest difference from the free "
              "field %.2e of its largest displacement %.3e ]\n",
              implicit ? ", implicit (Newmark, Newton)" : rotated ? ", file frame turned" : "",
              damping == Damping::Rayleigh ? " (Rayleigh-damped)" : damping == Damping::Uniform ? " (Uniform-damped)" : "",
              S, inside.size(), kSteps, worst / scale, scale);
  EXPECT_GT(scale, 1e-6);

  if (embedded) return worst / scale;
  // Streaming (drm_load.hpp): history windows of 2 samples (a new window every step) and of 7
  // (boundaries at odd steps) give the same bits as the whole history on the device.
  for (const std::int64_t w : {2, 7}) {
    SCOPED_TRACE("window " + std::to_string(w));
    exec::RunOptions ow = o;
    ow.drm_window_samples = w;
    exec::run_model(box, ow);
    const auto rw = read_rows(bd);
    EXPECT_EQ(rw.size(), rb.size());
    if (rw.size() != rb.size()) return 1.0;
    for (std::size_t n = 0; n < rb.size(); ++n) EXPECT_EQ(rw[n], rb[n]) << "step " << n;
  }
  return worst / scale;
}

TEST(DrmFreeField, TheBoxInsideTheLayerMovesAsTheFreeField) { EXPECT_LE(free_field_box(Damping::None), 1e-10); }

// With the layer's damping in the DRM forces: 8.5e-4 (the velocity's central differences
// and the half-step damping of ExplicitDifference); with OpenSees' forces (mass and stiffness
// only) the same box is off by 4.1e-2 (measured 2026-11-17).
TEST(DrmFreeField, ADampedBoxInsideADampedLayerMovesAsTheFreeField) {
  EXPECT_LE(free_field_box(Damping::Rayleigh), 2e-3);
}

// Uniform damping in the column and in the whole box, DRM layer included: the DRM forces come
// from the layer elements' own force with a state of their own for each side, so the damping
// stress of the free field is the same as in the column (no velocity estimate is needed).
TEST(DrmFreeField, AUniformDampedBoxInsideAUniformDampedLayerMovesAsTheFreeField) {
  EXPECT_LE(free_field_box(Damping::Uniform), 1e-10);
}

// The same three cases with Newmark (average acceleration) and Newton for the free field and the
// box (milestone 4, step 6: the DRM forces in implicit stages; docs/todo.md item 10).
TEST(DrmFreeField, ImplicitBoxInsideTheLayerMovesAsTheFreeField) {
  EXPECT_LE(free_field_box(Damping::None, true), 1e-8);
}
TEST(DrmFreeField, ImplicitUniformDampedBoxMovesAsTheFreeField) {
  EXPECT_LE(free_field_box(Damping::Uniform, true), 1e-8);
}
TEST(DrmFreeField, ImplicitRayleighDampedBoxMovesAsTheFreeField) {
  EXPECT_LE(free_field_box(Damping::Rayleigh, true), 2e-3);
}

// The file in a frame turned about an oblique axis (stations and motions), turned back by the
// pattern's coordinate transformation (schema 1.0): the box follows the free field as with the
// file in the model's frame. Not turning the motions puts the free field's x motion into all
// three components and fails. With Rayleigh damping the free field's velocity (from the
// displacement samples) is turned too: the same error as the unturned file, to rounding.
TEST(DrmFreeField, AFileInATurnedFrameMovesAsTheFreeField) {
  EXPECT_LE(free_field_box(Damping::None, false, true), 1e-10);
}
TEST(DrmFreeField, AUniformDampedFileInATurnedFrameMovesAsTheFreeField) {
  EXPECT_LE(free_field_box(Damping::Uniform, false, true), 1e-10);
}
TEST(DrmFreeField, ARayleighDampedFileInATurnedFrameMatchesTheUnturnedOne) {
  const double plain = free_field_box(Damping::Rayleigh), turned = free_field_box(Damping::Rayleigh, false, true);
  EXPECT_NEAR(turned, plain, 1e-9);
}

// The stations' motions as mixtures of a few histories (docs/design.md, "DRM motions on a coarse grid"): the box follows
// the free field as with one history for every station, undamped, damped, turned, and with every history window.
TEST(DrmFreeField, MixedMotionsMoveTheBoxAsTheFreeField) {
  EXPECT_LE(free_field_box(Damping::None, false, false, false, true), 1e-10);
  EXPECT_LE(free_field_box(Damping::Uniform, false, true, false, true), 1e-10);
  EXPECT_NEAR(free_field_box(Damping::Rayleigh, false, false, false, true), free_field_box(Damping::Rayleigh), 1e-9);
}

// A node embedded in a brick inside the box (exact constraints, docs/design.md): the DRM forces
// with the force vector's slots; the box still follows the free field, and the node's recorded
// displacement, velocity and acceleration are its host's (the mean of the corners at the
// centre), explicit and implicit.
TEST(DrmFreeField, AnEmbeddedNodeInsideTheBoxFollowsItsHost) {
  EXPECT_LE(free_field_box(Damping::None, false, false, true), 1e-10);
  EXPECT_LE(free_field_box(Damping::None, true, false, true), 1e-8);
}

}  // namespace
