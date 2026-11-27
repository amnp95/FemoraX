// A judge for a model file with a pile interface (a Femora example converted by the Tcl converter; schema
// 1.12): the same model with the pile's cross-sections tied to the soil nodes inside its circle (the fine
// references' tie of test_pile_shake.cpp: each tied node follows the pile's section as an Euler-Bernoulli
// beam's, the bricks inside the pile left out), on the model's own mesh and on the mesh refined around the
// pile. Where the model's bricks are smaller than the pile (Femora's examples), the spring has nothing to
// add (docs/design.md, "Embedded piles"); this says what the pile does.
//
// FEMORAX_FEMORA_MODEL: the model file; FEMORAX_FEMORA_OUT: a folder for the profiles (CSV);
// FEMORAX_FEMORA_HNEAR: the refined bricks across the pile, over R (0.5 by default).

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "compile/pile_interface.hpp"
#include "compile/pile_patch.hpp"
#include "compile/pile_setup.hpp"
#include "compile/pile_table.hpp"
#include "exec/explicit_analysis.hpp"
#include "exec/runtime.hpp"
#include "io/model_reader.hpp"

namespace {

namespace fs = std::filesystem;
using femorax::compile::BrickNodes;
using femorax::compile::Point3;
using femorax::io::Model;

struct Profile {
  std::vector<double> z, u, M;  // head first
};

Profile run_tied(const Model& m0, bool refine, double h_near_over_R, const std::string& file) {
  const auto& face = m0.pile_interfaces.at(0);
  const double R = face.radius;
  // The soil mesh: every stdBrick group's bricks (the interface's bricks are among them).
  std::map<std::int32_t, std::size_t> index_of;  // node tag -> index into the mesh nodes
  std::vector<std::array<double, 3>> x;
  std::vector<std::int32_t> tag_of;
  std::map<std::int32_t, std::size_t> node_at;
  for (std::size_t i = 0; i < m0.nodes.tags.size(); ++i) node_at[m0.nodes.tags[i]] = i;
  std::vector<BrickNodes> bricks;
  std::vector<std::size_t> soil_groups;
  for (std::size_t g = 0; g < m0.elements.size(); ++g) {
    const auto& grp = m0.elements[g];
    if (grp.type != femorax::io::ElementType::StdBrick) continue;
    soil_groups.push_back(g);
    for (std::size_t e = 0; e < grp.tags.size(); ++e) {
      BrickNodes b{};
      for (std::size_t a = 0; a < 8; ++a) {
        const auto t = grp.connectivity[8 * e + a];
        auto it = index_of.find(t);
        if (it == index_of.end()) {
          const std::size_t i = node_at.at(t);
          it = index_of.emplace(t, x.size()).first;
          x.push_back({m0.nodes.coords[3 * i], m0.nodes.coords[3 * i + 1], m0.nodes.coords[3 * i + 2]});
          tag_of.push_back(t);
        }
        b[a] = static_cast<std::int32_t>(it->second);
      }
      bricks.push_back(b);
    }
  }
  EXPECT_EQ(soil_groups.size(), 1u) << "one stdBrick group expected";
  // The pile: the interface's beams as one chain, from its highest node down.
  std::map<std::int32_t, std::vector<std::int32_t>> nb;
  for (const auto& grp : m0.elements)
    if (femorax::io::is_beam(grp.type))
      for (std::size_t e = 0; e < grp.tags.size(); ++e)
        if (std::find(face.elements.begin(), face.elements.end(), grp.tags[e]) != face.elements.end()) {
          nb[grp.connectivity[2 * e]].push_back(grp.connectivity[2 * e + 1]);
          nb[grp.connectivity[2 * e + 1]].push_back(grp.connectivity[2 * e]);
        }
  // Also the beams above the interface (a free length): the whole connected beam chain.
  std::map<std::int32_t, std::vector<std::int32_t>> all;
  for (const auto& grp : m0.elements)
    if (femorax::io::is_beam(grp.type))
      for (std::size_t e = 0; e < grp.tags.size(); ++e) {
        all[grp.connectivity[2 * e]].push_back(grp.connectivity[2 * e + 1]);
        all[grp.connectivity[2 * e + 1]].push_back(grp.connectivity[2 * e]);
      }
  std::int32_t head = -1;
  for (const auto& [t, v] : all)
    if (v.size() == 1 && (head < 0 || m0.nodes.coords[3 * node_at.at(t) + 2] > m0.nodes.coords[3 * node_at.at(head) + 2])) head = t;
  std::vector<std::int32_t> chain{head};
  while (true) {
    std::int32_t next = -1;
    for (const auto n : all[chain.back()])
      if (chain.size() < 2 || n != chain[chain.size() - 2]) next = n;
    if (next < 0) break;
    chain.push_back(next);
  }
  std::vector<Point3> pile;
  for (const auto t : chain) {
    const std::size_t i = node_at.at(t);
    pile.push_back({m0.nodes.coords[3 * i], m0.nodes.coords[3 * i + 1], m0.nodes.coords[3 * i + 2]});
  }
  // The refinement (or the model's own mesh as a refinement of itself).
  femorax::compile::PatchRefinement r;
  if (refine) {
    std::vector<std::int32_t> patch(bricks.size());
    for (std::size_t b = 0; b < patch.size(); ++b) patch[b] = static_cast<std::int32_t>(b);
    const auto sheets = femorax::compile::brick_sheets(bricks);
    std::vector<femorax::compile::Brick8> geo(bricks.size());
    for (std::size_t b = 0; b < geo.size(); ++b)
      for (std::size_t a = 0; a < 8; ++a) geo[b][a] = x[static_cast<std::size_t>(bricks[b][a])];
    auto pts = femorax::compile::pile_surface_points(pile, R, 12, 3);
    femorax::compile::locate_surface_points(femorax::compile::BrickSearch(geo), pts);
    femorax::compile::PatchCutOptions opt;
    opt.h_near = h_near_over_R * R;
    double seg = 1e300;
    for (std::size_t a = 0; a + 1 < pile.size(); ++a) seg = std::min(seg, std::abs(pile[a][2] - pile[a + 1][2]));
    opt.h_along = seg;
    r = femorax::compile::refine_patch(x, bricks, patch, sheets, femorax::compile::patch_cuts(x, bricks, patch, sheets, pile, R, pts, opt));
  } else {
    r.x = x;
    r.bricks = bricks;
    r.parent.resize(bricks.size());
    for (std::size_t b = 0; b < bricks.size(); ++b) r.parent[b] = static_cast<std::int32_t>(b);
    r.coarse_node.resize(x.size());
    for (std::size_t n = 0; n < x.size(); ++n) r.coarse_node[n] = static_cast<std::int32_t>(n);
    r.on_cut.assign(x.size(), 0);
  }
  // Brick size near the pile for the tie's margin: the smallest edge of a brick holding the pile's axis.
  double small = 1e300;
  for (const auto& b : r.bricks) {
    double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
    for (const auto n : b)
      for (int k = 0; k < 3; ++k) {
        lo[k] = std::min(lo[k], r.x[static_cast<std::size_t>(n)][static_cast<std::size_t>(k)]);
        hi[k] = std::max(hi[k], r.x[static_cast<std::size_t>(n)][static_cast<std::size_t>(k)]);
      }
    if (pile[0][0] >= lo[0] - 1e-9 && pile[0][0] <= hi[0] + 1e-9 && pile[0][1] >= lo[1] - 1e-9 && pile[0][1] <= hi[1] + 1e-9)
      small = std::min({small, hi[0] - lo[0], hi[1] - lo[1]});
  }
  const auto tied = femorax::compile::pile_tied_nodes(r.x, pile, R, 0.25 * small + 1e-9 * R, nullptr, 0.25 * small);
  const auto tie = femorax::compile::pile_tie(r, pile, tied);
  // The fixed DOFs of the new nodes: on a boundary face of the model's mesh whose four corners are all
  // fixed in that DOF (the mesh's faces are planes of a rectilinear grid in Femora's examples).
  std::map<std::int32_t, int> fixed_mask;  // tag -> bits of fixed DOFs 1..3
  for (std::size_t i = 0; i < m0.fix.node.size(); ++i) fixed_mask[m0.fix.node[i]] |= 1 << (m0.fix.dof[i] - 1);
  struct Face { std::array<double, 3> lo, hi; int mask; };
  std::vector<Face> faces;
  {
    static constexpr int fl[6][4] = {{0, 3, 7, 4}, {1, 2, 6, 5}, {0, 1, 5, 4}, {3, 2, 6, 7}, {0, 1, 2, 3}, {4, 5, 6, 7}};
    std::map<std::array<std::int32_t, 4>, int> count;
    std::map<std::array<std::int32_t, 4>, std::array<std::int32_t, 4>> orig;
    for (const auto& b : bricks)
      for (const auto& f : fl) {
        std::array<std::int32_t, 4> k{b[static_cast<std::size_t>(f[0])], b[static_cast<std::size_t>(f[1])], b[static_cast<std::size_t>(f[2])], b[static_cast<std::size_t>(f[3])]};
        const auto o = k;
        std::sort(k.begin(), k.end());
        ++count[k];
        orig[k] = o;
      }
    for (const auto& [k, c] : count) {
      if (c != 1) continue;
      Face f{{1e300, 1e300, 1e300}, {-1e300, -1e300, -1e300}, 7};
      for (const auto n : k) {
        for (std::size_t q = 0; q < 3; ++q) {
          f.lo[q] = std::min(f.lo[q], x[static_cast<std::size_t>(n)][q]);
          f.hi[q] = std::max(f.hi[q], x[static_cast<std::size_t>(n)][q]);
        }
        const auto it = fixed_mask.find(tag_of[static_cast<std::size_t>(n)]);
        f.mask &= it == fixed_mask.end() ? 0 : it->second;
      }
      if (f.mask) faces.push_back(f);
    }
  }
  // The new model.
  Model m = m0;
  m.pile_interfaces.clear();
  m.recorders.clear();
  m.process.erase(std::remove_if(m.process.begin(), m.process.end(),
                                 [](const femorax::io::ProcessStep& s) { return std::holds_alternative<femorax::io::RecorderStep>(s.step); }),
                  m.process.end());
  std::int32_t next_tag = 0;
  for (const auto t : m0.nodes.tags) next_tag = std::max(next_tag, t + 1);
  std::vector<std::int32_t> small_tag(r.x.size());
  for (std::size_t n = 0; n < r.x.size(); ++n) {
    if (r.coarse_node[n] >= 0) {
      small_tag[n] = tag_of[static_cast<std::size_t>(r.coarse_node[n])];
      continue;
    }
    small_tag[n] = next_tag++;
    m.nodes.tags.push_back(small_tag[n]);
    m.nodes.ndf.push_back(3);
    m.nodes.coords.insert(m.nodes.coords.end(), {r.x[n][0], r.x[n][1], r.x[n][2]});
    int mask = 0;
    for (const auto& f : faces) {
      bool on = true;
      for (std::size_t q = 0; q < 3 && on; ++q) on = r.x[n][q] >= f.lo[q] - 1e-9 && r.x[n][q] <= f.hi[q] + 1e-9;
      if (on) mask |= f.mask;
    }
    for (int d = 0; d < 3; ++d)
      if (mask & (1 << d)) {
        m.fix.node.push_back(small_tag[n]);
        m.fix.dof.push_back(d + 1);
      }
  }
  std::set<std::int32_t> fixed_tags;
  for (const auto t : m.fix.node) fixed_tags.insert(t);
  auto& soil = m.elements[soil_groups[0]];
  soil.tags.clear();
  soil.connectivity.clear();
  std::int32_t etag = 1;
  for (const auto& grp : m0.elements)
    for (const auto t : grp.tags) etag = std::max(etag, t + 1);
  for (std::size_t b = 0; b < r.bricks.size(); ++b) {
    if (tie.inside[b]) continue;
    soil.tags.push_back(etag++);
    for (const auto n : r.bricks[b]) soil.connectivity.push_back(small_tag[static_cast<std::size_t>(n)]);
  }
  // The tied nodes' DOFs as weighted sums of the pile's.
  std::vector<std::vector<femorax::io::WeightedDof::Term>> rows(3 * r.x.size());
  std::vector<char> is_tied(r.x.size(), 0);
  for (const auto& t : tied) is_tied[static_cast<std::size_t>(t.node)] = 1;
  const int nb6 = static_cast<int>(6 * pile.size());
  for (const auto& t : tie.T)
    if (t.col < nb6 && t.value != 0.0) rows[static_cast<std::size_t>(t.row)].push_back({chain[static_cast<std::size_t>(t.col / 6)], t.col % 6, t.value});
  for (std::size_t n = 0; n < r.x.size(); ++n) {
    if (!is_tied[n] || fixed_tags.count(small_tag[n])) continue;
    for (int k = 0; k < 3; ++k) {
      femorax::io::WeightedDof w;
      w.node = small_tag[n];
      w.dof = k;
      w.terms = rows[3 * n + static_cast<std::size_t>(k)];
      m.weighted_dofs.push_back(w);
    }
  }
  // Record the pile's x displacement and rotation about y.
  femorax::io::NodeRecorder nr;
  nr.file = file;
  nr.response = femorax::io::NodeResponse::Disp;
  nr.precision = 17;
  nr.nodes = chain;
  nr.dofs = {1, 5};
  m.recorders.push_back({"pile", nr, {}});
  m.process.insert(m.process.begin(), {"rec", "", femorax::io::RecorderStep{"pile"}});
  std::printf("[pile femora] %s: %zu bricks (%zu inside the pile left out), %zu tied nodes, small brick across the pile %.3f m\n", refine ? "refined" : "own mesh",
              r.bricks.size(), static_cast<std::size_t>(std::count(tie.inside.begin(), tie.inside.end(), 1)), tied.size(), small);
  femorax::exec::RunOptions o;
  o.verbose = true;
  femorax::exec::run_model(m, o);
  // The last record; the moment from the rotations (EI of the pile's section).
  double EI = 0.0;
  for (const auto& grp : m0.elements)
    if (femorax::io::is_beam(grp.type))
      for (const auto& mt : m0.materials)
        if (mt.tag == grp.material)
          if (const auto* s = std::get_if<femorax::io::ElasticSection3dData>(&mt.data)) EI = s->E * s->Iy;
  std::ifstream in(file);
  std::vector<double> last;
  for (std::string line; std::getline(in, line);) {
    std::istringstream ss(line);
    std::vector<double> v;
    for (double d; ss >> d;) v.push_back(d);
    if (v.size() == 2 * chain.size()) last = v;
  }
  Profile p;
  if (last.empty()) {
    ADD_FAILURE() << "no record";
    return p;
  }
  for (std::size_t a = 0; a < chain.size(); ++a) {
    p.z.push_back(pile[a][2]);
    p.u.push_back(last[2 * a]);
  }
  for (std::size_t a = 0; a + 1 < chain.size(); ++a) p.M.push_back(EI * (last[2 * a + 3] - last[2 * a + 1]) / std::abs(pile[a][2] - pile[a + 1][2]));
  return p;
}

// The setup's own section tie (PileSetupOptions::section_tie_when_resolved) through run_model: the head and
// the moments from a node recorder of the pile, as run_tied's.
Profile run_setup(const Model& m0, const std::string& file) {
  Model m = m0;
  femorax::compile::PileSetupOptions po;
  po.section_tie_when_resolved = true;
  const auto piles = femorax::compile::add_pile_springs(m, po);
  for (const auto& p : piles) {
    for (const auto& n : p.notes) std::printf("[pile femora] setup: %s\n", n.c_str());
    for (const auto& w : p.warnings) std::printf("[pile femora] setup warning: %s\n", w.c_str());
  }
  m.recorders.clear();
  m.process.erase(std::remove_if(m.process.begin(), m.process.end(),
                                 [](const femorax::io::ProcessStep& s) { return std::holds_alternative<femorax::io::RecorderStep>(s.step); }),
                  m.process.end());
  femorax::io::NodeRecorder nr;
  nr.file = file;
  nr.response = femorax::io::NodeResponse::Disp;
  nr.precision = 17;
  nr.nodes = piles.at(0).nodes;
  nr.dofs = {1, 5};
  m.recorders.push_back({"pile", nr, {}});
  m.process.insert(m.process.begin(), {"rec", "", femorax::io::RecorderStep{"pile"}});
  femorax::exec::RunOptions o;
  o.verbose = true;
  femorax::exec::run_model(m, o);
  double EI = 0.0;
  for (const auto& mt : m0.materials)
    if (const auto* s = std::get_if<femorax::io::ElasticSection3dData>(&mt.data)) EI = s->E * s->Iy;
  std::ifstream in(file);
  std::vector<double> last;
  const auto& chain = piles.at(0).nodes;
  for (std::string line; std::getline(in, line);) {
    std::istringstream ss(line);
    std::vector<double> v;
    for (double d; ss >> d;) v.push_back(d);
    if (v.size() == 2 * chain.size()) last = v;
  }
  Profile p;
  for (std::size_t a = 0; a < chain.size() && !last.empty(); ++a) {
    p.z.push_back(piles[0].x[a][2]);
    p.u.push_back(last[2 * a]);
  }
  for (std::size_t a = 0; a + 1 < p.z.size(); ++a) p.M.push_back(EI * (last[2 * a + 3] - last[2 * a + 1]) / std::abs(p.z[a] - p.z[a + 1]));
  return p;
}

TEST(PileFemora, DISABLED_TheModelsPileWithItsSectionTied) {
  const char* path = std::getenv("FEMORAX_FEMORA_MODEL");
  if (!path) GTEST_SKIP() << "FEMORAX_FEMORA_MODEL is not set";
  const std::string out = std::getenv("FEMORAX_FEMORA_OUT") ? std::getenv("FEMORAX_FEMORA_OUT") : fs::temp_directory_path().string();
  const double h = std::getenv("FEMORAX_FEMORA_HNEAR") ? std::atof(std::getenv("FEMORAX_FEMORA_HNEAR")) : 0.5;
  const Model m0 = femorax::io::read_model(path);
  ASSERT_FALSE(m0.pile_interfaces.empty());
  for (const int variant : {2, 0, 1}) {
    if (variant != 2 && std::getenv("FEMORAX_FEMORA_SETUP_ONLY")) continue;
    const bool refine = variant == 1;
    const std::string name = variant == 2 ? "setup_section_tie" : refine ? "tied_refined" : "tied_own";
    const Profile p = variant == 2 ? run_setup(m0, out + "/" + name + ".txt") : run_tied(m0, refine, h, out + "/" + name + ".txt");
    if (p.u.empty()) continue;
    double mmax = 0.0, zm = 0.0;
    for (std::size_t a = 0; a < p.M.size(); ++a)
      if (std::abs(p.M[a]) > mmax) {
        mmax = std::abs(p.M[a]);
        zm = 0.5 * (p.z[a] + p.z[a + 1]);
      }
    double ug = p.u.back();
    for (std::size_t a = 0; a + 1 < p.z.size(); ++a)
      if (p.z[a] >= 0.0 && p.z[a + 1] <= 0.0) ug = p.u[a] + (p.u[a + 1] - p.u[a]) * (0.0 - p.z[a]) / (p.z[a + 1] - p.z[a]);
    std::printf("[pile femora] %s: head %.3f mm, ground %.3f mm, largest moment %.1f kN m at z = %.2f\n", name.c_str(), 1e3 * p.u[0], 1e3 * ug, 1e-3 * mmax, zm);
    std::ofstream csv(out + "/" + name + ".csv");
    csv << "z,u,M\n";
    for (std::size_t a = 0; a < p.z.size(); ++a) csv << p.z[a] << "," << p.u[a] << "," << (a < p.M.size() ? p.M[a] : 0.0) << "\n";
  }
}

}  // namespace
