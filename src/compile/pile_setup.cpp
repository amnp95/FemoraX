#include "compile/pile_setup.hpp"

#include <algorithm>
#include <cstring>
#include <cmath>
#include <map>
#include <string>
#include <unordered_map>

#include "io/h5.hpp"

namespace femorax::compile {

std::vector<PileOfInterface> add_pile_shadows(io::Model& model) { return add_pile_shadows(model, true); }
std::vector<PileOfInterface> add_pile_shadows(io::Model& model, bool dual_shadows) {
  std::vector<PileOfInterface> out;
  if (model.pile_interfaces.empty()) return out;
  std::unordered_map<std::int32_t, std::size_t> node_at;
  for (std::size_t i = 0; i < model.nodes.tags.size(); ++i) node_at[model.nodes.tags[i]] = i;
  const auto coords = [&](std::int32_t tag) {
    const auto it = node_at.find(tag);
    if (it == node_at.end()) throw io::ModelError("pile interface: node " + std::to_string(tag) + " does not exist");
    return Point3{model.nodes.coords[3 * it->second], model.nodes.coords[3 * it->second + 1], model.nodes.coords[3 * it->second + 2]};
  };
  // Elements by tag: (group, index).
  std::unordered_map<std::int32_t, std::pair<std::size_t, std::size_t>> element_at;
  for (std::size_t g = 0; g < model.elements.size(); ++g)
    for (std::size_t e = 0; e < model.elements[g].tags.size(); ++e) element_at[model.elements[g].tags[e]] = {g, e};
  std::int32_t next_tag = 0;
  for (const auto t : model.nodes.tags) next_tag = std::max(next_tag, t);
  ++next_tag;

  for (std::size_t f = 0; f < model.pile_interfaces.size(); ++f) {
    const io::PileInterface& face = model.pile_interfaces[f];
    const std::string name = "pile interface " + std::to_string(f);
    if (!(face.radius > 0.0)) throw io::ModelError(name + ": the radius must be positive");
    // The bricks the piles may stand in.
    std::vector<Brick8> geo;
    std::vector<std::array<std::int32_t, 8>> brick_tags;
    const auto add_brick = [&](std::size_t g, std::size_t e) {
      const auto& grp = model.elements[g];
      std::array<std::int32_t, 8> t{};
      Brick8 b{};
      for (std::size_t a = 0; a < 8; ++a) {
        t[a] = grp.connectivity[8 * e + a];
        b[a] = coords(t[a]);
      }
      brick_tags.push_back(t);
      geo.push_back(b);
    };
    const auto is_brick = [](io::ElementType t) { return t == io::ElementType::StdBrick || t == io::ElementType::SSPbrick; };
    if (face.bricks.empty()) {
      for (std::size_t g = 0; g < model.elements.size(); ++g)
        if (is_brick(model.elements[g].type))
          for (std::size_t e = 0; e < model.elements[g].tags.size(); ++e) add_brick(g, e);
    } else {
      for (const auto tag : face.bricks) {
        const auto it = element_at.find(tag);
        if (it == element_at.end() || !is_brick(model.elements[it->second.first].type))
          throw io::ModelError(name + ": element " + std::to_string(tag) + " is not an 8-node brick of the model");
        add_brick(it->second.first, it->second.second);
      }
    }
    const BrickSearch search(geo);
    // The piles: the connected chains of the interface's beam elements.
    std::map<std::int32_t, std::vector<std::int32_t>> next;  // node -> its neighbours along a pile
    for (const auto tag : face.elements) {
      const auto it = element_at.find(tag);
      if (it == element_at.end() || !io::is_beam(model.elements[it->second.first].type))
        throw io::ModelError(name + ": element " + std::to_string(tag) + " is not a beam of the model");
      const auto& grp = model.elements[it->second.first];
      const std::int32_t a = grp.connectivity[2 * it->second.second], b = grp.connectivity[2 * it->second.second + 1];
      next[a].push_back(b);
      next[b].push_back(a);
    }
    std::map<std::int32_t, char> seen;
    for (const auto& [start, nb] : next) {
      if (seen[start] || nb.size() != 1) continue;  // chains are walked from an end
      std::vector<std::int32_t> chain{start};
      seen[start] = 1;
      std::int32_t prev = -1, cur = start;
      while (true) {
        const auto& n = next[cur];
        if (n.size() > 2) throw io::ModelError(name + ": a pile branches at node " + std::to_string(cur));
        std::int32_t to = -1;
        for (const auto c : n)
          if (c != prev) to = c;
        if (to < 0 || seen[to]) break;
        prev = cur;
        cur = to;
        seen[cur] = 1;
        chain.push_back(cur);
      }
      // From the head: the end higher along z (the lower tag when level).
      const Point3 x0 = coords(chain.front()), x1 = coords(chain.back());
      if (x1[2] > x0[2] || (x1[2] == x0[2] && chain.back() < chain.front())) std::reverse(chain.begin(), chain.end());
      PileOfInterface pile;
      pile.interface = f;
      pile.nodes = chain;
      for (const auto t : chain) pile.x.push_back(coords(t));
      double len = 0.0;
      for (std::size_t k = 0; k < 3; ++k) len += (pile.x.back()[k] - pile.x.front()[k]) * (pile.x.back()[k] - pile.x.front()[k]);
      if (!pile_is_straight(pile.x, 1e-6 * std::sqrt(len)))
        throw io::UnsupportedComponent("unsupported component: " + name + ": the pile from node " + std::to_string(chain.front()) +
                                       " is not straight (straight piles only so far)");
      auto pts = pile_surface_points(pile.x, face.radius, 12, 3);
      locate_surface_points(search, pts);
      pile.embedded = pile_embedded_segments(pile.x.size(), pts);
      if (std::find(pile.embedded.begin(), pile.embedded.end(), 1) == pile.embedded.end())
        throw io::ModelError(name + ": the pile from node " + std::to_string(chain.front()) + " has no segment in the bricks");
      const auto shadows = pile_shadows(pile.x, face.radius, pts, brick_tags, nullptr, dual_shadows);
      std::vector<const PileShadow*> of_node(pile.x.size(), nullptr);
      for (const auto& sh : shadows) of_node[static_cast<std::size_t>(sh.node)] = &sh;
      for (std::size_t a = 0; a < pile.x.size(); ++a) {
        const std::int32_t tag = next_tag++;
        model.nodes.tags.push_back(tag);
        model.nodes.ndf.push_back(6);
        model.nodes.coords.insert(model.nodes.coords.end(), {pile.x[a][0], pile.x[a][1], pile.x[a][2]});
        pile.shadows.push_back(tag);
        for (int d = 0; d < 6; ++d) {
          if (!of_node[a]) {
            model.fix.node.push_back(tag);
            model.fix.dof.push_back(d + 1);
            continue;
          }
          io::WeightedDof w;
          w.node = tag;
          w.dof = d;
          for (const auto& t : of_node[a]->rows[static_cast<std::size_t>(d)]) w.terms.push_back({t.brick_node, t.dir, t.weight});
          model.weighted_dofs.push_back(std::move(w));
        }
      }
      out.push_back(std::move(pile));
    }
    for (const auto& [n, nb] : next)
      if (!seen[n]) throw io::ModelError(name + ": its beam elements form a closed loop at node " + std::to_string(n));
  }
  return out;
}

}  // namespace femorax::compile

#include <atomic>
#include <exception>
#include <functional>
#include <thread>
#include <memory>
#include <set>

#include "compile/pile_patch.hpp"
#include "compile/pile_slice.hpp"
#include "compile/pile_table.hpp"
#include "physics/elements/pile_spring_element.hpp"
#include "compile/linear_constraints.hpp"
#include <cstdio>

namespace femorax::compile {

namespace {

PressureIndependMultiYieldInput pimy_input(const io::PressureIndependMultiYieldData& d) {
  PressureIndependMultiYieldInput in{};
  in.rho = d.rho;
  in.refShearModul = d.refShearModul;
  in.refBulkModul = d.refBulkModul;
  in.cohesi = d.cohesi;
  in.peakShearStra = d.peakShearStra;
  in.frictionAng = d.frictionAng;
  in.refPress = d.refPress;
  in.pressDependCoe = d.pressDependCoe;
  in.numberOfYieldSurf = d.noYieldSurf < 0 ? -d.noYieldSurf : d.noYieldSurf;
  in.gredu = d.noYieldSurf < 0 ? d.pairs.data() : nullptr;
  return in;
}

// The softening curve (pile_softening) of a section of radius R in a slab of 3 x 3 bricks of plan size
// b, one brick thick, the section at the centre: the fine slab refined (R / 2 across), the coarse one
// loaded through the section's mean; pushed to 7 % of the diameter.
// The soil of a slice: a cohesive PressureIndependMultiYield (no confinement), or the model's own
// PressureDependMultiYield at a vertical effective stress.
struct SliceSoil {
  const PressureIndependMultiYieldInput* clay = nullptr;
  const io::NDMaterial* sand = nullptr;
  double sigma_v = 0.0;
};
PileSoftening softening_of(const SliceSoil& soil, double R, double b, PileSoilElement element);
PileSoftening softening_of(const PressureIndependMultiYieldInput& soil, double R, double b, PileSoilElement element) {
  SliceSoil s;
  s.clay = &soil;
  return softening_of(s, R, b, element);
}
PileSoftening softening_of(const SliceSoil& soil, double R, double b, PileSoilElement element) {
  std::vector<std::array<double, 3>> x;
  for (int i = 0; i <= 3; ++i)
    for (int j = 0; j <= 3; ++j)
      for (int k = 0; k <= 1; ++k) x.push_back({b * i, b * j, b * k});
  std::vector<BrickNodes> bricks;
  const auto id = [](int i, int j, int k) { return static_cast<std::int32_t>((i * 4 + j) * 2 + k); };
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      bricks.push_back({id(i, j, 0), id(i + 1, j, 0), id(i + 1, j + 1, 0), id(i, j + 1, 0), id(i, j, 1), id(i + 1, j, 1), id(i + 1, j + 1, 1), id(i, j + 1, 1)});
  std::vector<Brick8> geo(bricks.size());
  for (std::size_t e = 0; e < geo.size(); ++e)
    for (std::size_t a = 0; a < 8; ++a) geo[e][a] = x[static_cast<std::size_t>(bricks[e][a])];
  const std::vector<Point3> sp{{1.5 * b, 1.5 * b, b}, {1.5 * b, 1.5 * b, 0.0}};
  auto pts = pile_surface_points(sp, R, 12, 3);
  locate_surface_points(BrickSearch(geo), pts);
  std::vector<std::int32_t> patch(bricks.size());
  for (std::size_t e = 0; e < patch.size(); ++e) patch[e] = static_cast<std::int32_t>(e);
  const BrickSheets sheets = brick_sheets(bricks);
  PatchCutOptions opt;
  opt.h_near = 0.5 * R;
  opt.h_along = b;
  const PatchRefinement r = refine_patch(x, bricks, patch, sheets, patch_cuts(x, bricks, patch, sheets, sp, R, pts, opt));
  std::vector<std::int32_t> section;
  for (const auto& t : pile_tied_nodes(r.x, sp, R, 0.25 * pile_small_brick(R, opt.h_near) + 1e-9 * R)) section.push_back(t.node);
  const auto side = [&](const std::array<double, 3>& p) {
    return p[0] < 1e-9 * b || p[0] > 3.0 * b * (1 - 1e-9) || p[1] < 1e-9 * b || p[1] > 3.0 * b * (1 - 1e-9);
  };
  std::vector<char> held_f(r.x.size()), held_c(x.size());
  for (std::size_t q = 0; q < r.x.size(); ++q) held_f[q] = side(r.x[q]);
  for (std::size_t q = 0; q < x.size(); ++q) held_c[q] = side(x[q]);
  const double D = 2.0 * R;
  std::vector<double> steps{1e-7 * D};
  for (int i = 1; i <= 24; ++i) steps.push_back(1e-6 * D + 0.067 * D * (i / 24.0) * (i / 24.0));
  const PileSlicePush fine = soil.clay ? pile_slab_push(r.x, r.bricks, *soil.clay, section, held_f, 2, {1.0, 0.0, 0.0}, b, steps)
                                      : pile_slab_push(r.x, r.bricks, *soil.sand, soil.sigma_v, section, held_f, 2, {1.0, 0.0, 0.0}, b, steps);
  if (fine.y.size() < 3) throw io::ModelError("pile interface: the fine slice of a soil did not converge");
  const auto mean = pile_section_mean(pts, bricks);
  const PileSlicePush coarse = soil.clay ? pile_slab_load(x, bricks, *soil.clay, mean, held_c, 2, {1.0, 0.0, 0.0}, b, fine.p, element)
                                        : pile_slab_load(x, bricks, *soil.sand, soil.sigma_v, mean, held_c, 2, {1.0, 0.0, 0.0}, b, fine.p, element);
  return pile_softening(fine, coarse);
}

}  // namespace

namespace {

// The vector from x to the axis of a pile (its first to last node), perpendicular to the axis e0 of the
// pile at x; false when x is beyond the other pile's ends along its axis.
bool to_axis(const Point3& x, const std::vector<Point3>& other, const double e0[3], double r[3]) {
  double u[3], len = 0.0;
  for (int q = 0; q < 3; ++q) {
    u[q] = other.back()[static_cast<std::size_t>(q)] - other.front()[static_cast<std::size_t>(q)];
    len += u[q] * u[q];
  }
  len = std::sqrt(len);
  if (!(len > 0.0)) return false;
  double t = 0.0;
  for (int q = 0; q < 3; ++q) {
    u[q] /= len;
    t += (x[static_cast<std::size_t>(q)] - other.front()[static_cast<std::size_t>(q)]) * u[q];
  }
  if (t < -1e-9 * len || t > len * (1.0 + 1e-9)) return false;
  double along = 0.0;
  for (int q = 0; q < 3; ++q) {
    r[q] = other.front()[static_cast<std::size_t>(q)] + t * u[q] - x[static_cast<std::size_t>(q)];
    along += r[q] * e0[q];
  }
  for (int q = 0; q < 3; ++q) r[q] -= along * e0[q];
  return true;
}

}  // namespace

namespace {

// The soil the coarse bricks hold where a pile stands (docs/design.md, "The soil mass in the pile's
// volume"): each brick the pile passes through takes the density rho (1 - V_pile / V_brick), through a
// copy of its material in a group of its own (the material-stage steps name the copies too). Only the
// mass changes: a brick's body force is per volume and stays. A brick more than 90 % filled keeps 10 %.
double brick_volume(const io::Model& m, const io::ElementGroup& g, std::size_t e, const std::unordered_map<std::int32_t, std::size_t>& index_of) {
  double xe[8][3];
  for (std::size_t a = 0; a < 8; ++a)
    for (std::size_t k = 0; k < 3; ++k) xe[a][k] = m.nodes.coords[3 * index_of.at(g.connectivity[8 * e + a]) + k];
  double v = 0.0;
  const double gp = 1.0 / std::sqrt(3.0);
  for (int i = 0; i < 8; ++i) {
    const std::array<double, 3> xi{(i & 1) ? gp : -gp, (i & 2) ? gp : -gp, (i & 4) ? gp : -gp};
    double N[8], dN[8][3], J[3][3] = {};
    hex8_shape(xi, N, dN);
    for (std::size_t a = 0; a < 8; ++a)
      for (std::size_t r = 0; r < 3; ++r)
        for (std::size_t c = 0; c < 3; ++c) J[r][c] += xe[a][r] * dN[a][c];
    v += std::abs(J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1]) - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0]) +
                  J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]));
  }
  return v;
}

void remove_soil_mass(io::Model& model, const std::map<std::pair<std::size_t, std::size_t>, double>& pile_volume, std::vector<PileOfInterface>& piles,
                      std::int32_t reserved_tag) {
  std::unordered_map<std::int32_t, std::size_t> index_of;
  for (std::size_t i = 0; i < model.nodes.tags.size(); ++i) index_of[model.nodes.tags[i]] = i;
  std::int32_t next_tag = 0;
  for (const auto& mt : model.materials) next_tag = std::max(next_tag, mt.tag);
  next_tag = std::max(next_tag, reserved_tag) + 1;  // after the springs' material, added last
  // (group, filled fraction in millionths) -> the elements to move
  std::map<std::pair<std::size_t, long>, std::vector<std::size_t>> moves;
  double removed = 0.0;
  int filled = 0;
  for (const auto& [where, vpile] : pile_volume) {
    const io::ElementGroup& g = model.elements[where.first];
    const double vb = brick_volume(model, g, where.second, index_of);
    double f = vb > 0.0 ? vpile / vb : 0.0;
    if (f > 0.9) {
      f = 0.9;
      ++filled;
    }
    moves[{where.first, std::lround(f * 1e6)}].push_back(where.second);
  }
  std::map<std::size_t, std::vector<char>> leaving;  // group -> elements that move out
  std::map<std::size_t, std::vector<io::ElementGroup>> added;  // group -> its new groups (placed right after it)
  for (const auto& [key, elems] : moves) {
    const io::ElementGroup& g = model.elements[key.first];
    const double keep = 1.0 - static_cast<double>(key.second) * 1e-6;
    const io::NDMaterial* mt = nullptr;
    for (const auto& m : model.materials)
      if (m.tag == g.material && !io::is_section(m)) mt = &m;
    if (!mt) continue;
    io::NDMaterial copy = *mt;
    double rho = 0.0;
    if (auto* el = std::get_if<io::ElasticIsotropicData>(&copy.data)) rho = (el->rho *= keep) / keep;
    else if (auto* pi = std::get_if<io::PressureIndependMultiYieldData>(&copy.data)) rho = (pi->rho *= keep) / keep;
    else if (auto* pd = std::get_if<io::PressureDependMultiYieldData>(&copy.data)) rho = (pd->rho *= keep) / keep;
    else continue;
    const std::int32_t original = mt->tag;
    copy.tag = next_tag++;
    io::ElementGroup moved = g;
    moved.id = g.id + "/pile volume " + std::to_string(added[key.first].size());
    moved.material = copy.tag;
    moved.tags.clear();
    moved.connectivity.clear();
    auto& out = leaving[key.first];
    out.resize(g.tags.size(), 0);
    for (const auto e : elems) {
      moved.tags.push_back(g.tags[e]);
      moved.connectivity.insert(moved.connectivity.end(), g.connectivity.begin() + static_cast<std::ptrdiff_t>(8 * e),
                                g.connectivity.begin() + static_cast<std::ptrdiff_t>(8 * e + 8));
      out[e] = 1;
      removed += rho * (1.0 - keep) * brick_volume(model, g, e, index_of);
    }
    for (auto& ps : model.process)
      if (auto* st = std::get_if<io::UpdateMaterialStageStep>(&ps.step))
        if (std::find(st->materials.begin(), st->materials.end(), original) != st->materials.end()) st->materials.push_back(copy.tag);
    model.materials.push_back(std::move(copy));
    added[key.first].push_back(std::move(moved));
  }
  for (const auto& [gi, out] : leaving) {
    io::ElementGroup& g = model.elements[gi];
    std::vector<std::int32_t> tags, conn;
    for (std::size_t e = 0; e < g.tags.size(); ++e)
      if (!out[e]) {
        tags.push_back(g.tags[e]);
        conn.insert(conn.end(), g.connectivity.begin() + static_cast<std::ptrdiff_t>(8 * e), g.connectivity.begin() + static_cast<std::ptrdiff_t>(8 * e + 8));
      }
    g.tags = std::move(tags);
    g.connectivity = std::move(conn);
  }
  // Each group's new groups right after it (the springs' groups stay last); groups emptied by the move are dropped.
  std::vector<io::ElementGroup> groups;
  for (std::size_t gi = 0; gi < model.elements.size(); ++gi) {
    if (!model.elements[gi].tags.empty()) groups.push_back(std::move(model.elements[gi]));
    if (auto it = added.find(gi); it != added.end())
      for (auto& ng : it->second) groups.push_back(std::move(ng));
  }
  model.elements = std::move(groups);
  if (!piles.empty()) {
    char msg[256];
    std::snprintf(msg, sizeof msg, "the soil mass the coarse bricks held in the piles' volume taken off: %.6g in %zu bricks", removed, pile_volume.size());
    piles.front().notes.push_back(msg);
    if (filled > 0)
      piles.front().warnings.push_back(std::to_string(filled) + " bricks are more than 90 % filled by a pile; they keep 10 % of their soil's mass "
                                       "(the spring is for bricks larger than the pile)");
  }
}

}  // namespace

std::vector<PileOfInterface> add_pile_springs(io::Model& model, const PileSetupOptions& options) {
  std::vector<PileOfInterface> piles = add_pile_shadows(model, options.dual_shadows);
  if (piles.empty()) return piles;
  // Piles of different interfaces closer than 6 diameters: they do not see each other's yielding.
  for (std::size_t i = 0; i < piles.size(); ++i)
    for (std::size_t j = i + 1; j < piles.size(); ++j) {
      if (piles[i].interface == piles[j].interface) continue;
      const double D = 2.0 * std::max(model.pile_interfaces[piles[i].interface].radius, model.pile_interfaces[piles[j].interface].radius);
      double e[3][3];
      pile_frame(piles[i].x.front(), piles[i].x.back(), e);
      double closest = 1e300;
      for (const auto& xa : piles[i].x) {
        double r[3];
        if (to_axis(xa, piles[j].x, e[0], r)) closest = std::min(closest, std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2]));
      }
      if (closest < 6.0 * D)
        piles[i].warnings.push_back("the pile from node " + std::to_string(piles[i].nodes.front()) + " (interface " + std::to_string(piles[i].interface) +
                                    ") is " + std::to_string(closest / D) + " diameters from the pile from node " + std::to_string(piles[j].nodes.front()) +
                                    " of interface " + std::to_string(piles[j].interface) +
                                    ": piles of different interfaces do not soften each other; put them in one interface");
    }
  std::map<std::int32_t, PileNeighbourTable> neighbour_tables;  // by soil material tag
  // The model's nodes by index, and their tags.
  std::unordered_map<std::int32_t, std::int32_t> index_of;
  std::vector<std::array<double, 3>> x(model.nodes.tags.size());
  for (std::size_t i = 0; i < model.nodes.tags.size(); ++i) {
    index_of[model.nodes.tags[i]] = static_cast<std::int32_t>(i);
    x[i] = {model.nodes.coords[3 * i], model.nodes.coords[3 * i + 1], model.nodes.coords[3 * i + 2]};
  }
  // Nodes whose three translations are fixed: their faces are held in the patch problems.
  std::unordered_map<std::int32_t, int> fixed_count;
  for (std::size_t r = 0; r < model.fix.node.size(); ++r)
    if (model.fix.dof[r] >= 1 && model.fix.dof[r] <= 3) ++fixed_count[index_of.at(model.fix.node[r])];
  std::unordered_map<std::int32_t, const io::NDMaterial*> material_at;
  std::int32_t none_tag = 0, next_element = 0;
  for (const auto& mt : model.materials) {
    if (!io::is_section(mt)) material_at[mt.tag] = &mt;  // sections have a tag space of their own
    none_tag = std::max(none_tag, mt.tag);
  }
  ++none_tag;
  for (const auto& g : model.elements)
    for (const auto t : g.tags) next_element = std::max(next_element, t);
  ++next_element;

  // Each interface's bricks (as add_pile_shadows takes them), by node index, with their soil, once.
  struct InterfaceBricks {
    std::vector<BrickNodes> bricks;
    std::vector<Brick8> geo;
    std::vector<double> E, nu;
    std::vector<io::ElementType> type;
    std::vector<const io::NDMaterial*> mat;
    std::vector<std::pair<std::size_t, std::size_t>> origin;  // [brick]: its element group and index in it
    std::unique_ptr<BrickSearch> search;
    BrickAdjacency adjacency;
    double ztop = 0.0;  // the highest brick node of the model (the ground surface)
  };
  std::vector<InterfaceBricks> interface_bricks(model.pile_interfaces.size());
  for (std::size_t fi = 0; fi < model.pile_interfaces.size(); ++fi) {
    const io::PileInterface& face = model.pile_interfaces[fi];
    InterfaceBricks ib;
    auto& bricks = ib.bricks;
    auto& geo = ib.geo;
    auto& E_all = ib.E;
    auto& nu_all = ib.nu;
    auto& type_all = ib.type;
    auto& mat_all = ib.mat;
    double ztop = -1e300;  // the highest brick node (the ground surface, for pressure_dependent_elastic)
    for (const auto& g : model.elements)
      if (g.type == io::ElementType::StdBrick || g.type == io::ElementType::SSPbrick)
        for (const auto t : g.connectivity) ztop = std::max(ztop, x[static_cast<std::size_t>(index_of.at(t))][2]);
    ib.ztop = ztop;
    const auto take = [&](std::size_t gi, std::size_t e) {
      const io::ElementGroup& g = model.elements[gi];
      ib.origin.push_back({gi, e});
      BrickNodes b{};
      Brick8 bx{};
      for (std::size_t a = 0; a < 8; ++a) {
        b[a] = index_of.at(g.connectivity[8 * e + a]);
        bx[a] = x[static_cast<std::size_t>(b[a])];
      }
      const io::NDMaterial& mt = *material_at.at(g.material);
      double E = 0.0, nu = 0.0;
      if (const auto* el = std::get_if<io::ElasticIsotropicData>(&mt.data)) {
        E = el->E;
        nu = el->nu;
      } else if (const auto* pi = std::get_if<io::PressureIndependMultiYieldData>(&mt.data)) {
        const double G = pi->refShearModul, K = pi->refBulkModul;
        E = 9.0 * K * G / (3.0 * K + G);
        nu = (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G));
      } else if (const auto* pd = std::get_if<io::PressureDependMultiYieldData>(&mt.data); pd && options.pressure_dependent_elastic) {
        double zc = 0.0;
        for (const auto& c : bx) zc += 0.125 * c[2];
        const double G0 = pd->refShearModul, K0m = pd->refBulkModul;
        const double nu0 = (3.0 * K0m - 2.0 * G0) / (2.0 * (3.0 * K0m + G0));
        const double k0 = nu0 / (1.0 - nu0);
        const double gamma = -g.body_force[2];
        const double pref = pd->refPress > 0.0 ? pd->refPress : pd->pa;
        const double p = std::max(gamma * (ztop - zc) * (1.0 + 2.0 * k0) / 3.0, 0.0) + pd->c;
        const double f = std::pow(p / pref, pd->pressDependCoe);
        const double G = G0 * f, K = K0m * f;
        E = 9.0 * K * G / (3.0 * K + G);
        nu = (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G));
      } else {
        E = -1.0;  // refused if the brick is in a patch
      }
      bricks.push_back(b);
      geo.push_back(bx);
      E_all.push_back(E);
      nu_all.push_back(nu);
      type_all.push_back(g.type);
      mat_all.push_back(&mt);
    };
    const auto is_brick = [](io::ElementType t) { return t == io::ElementType::StdBrick || t == io::ElementType::SSPbrick; };
    if (face.bricks.empty()) {
      for (std::size_t gi = 0; gi < model.elements.size(); ++gi)
        if (is_brick(model.elements[gi].type))
          for (std::size_t e = 0; e < model.elements[gi].tags.size(); ++e) take(gi, e);
    } else {
      std::unordered_map<std::int32_t, std::pair<std::size_t, std::size_t>> at;
      for (std::size_t g = 0; g < model.elements.size(); ++g)
        for (std::size_t e = 0; e < model.elements[g].tags.size(); ++e) at[model.elements[g].tags[e]] = {g, e};
      for (const auto t : face.bricks) take(at.at(t).first, at.at(t).second);
    }
    ib.search = std::make_unique<BrickSearch>(ib.geo);
    ib.adjacency = brick_adjacency(ib.bricks);
    interface_bricks[fi] = std::move(ib);
  }
  // Piles that are translated copies of one another (the same patch, soil and geometry relative to the
  // pile's head) share their measured flexibilities (step 11).
  std::map<std::string, std::pair<std::vector<double>, std::vector<double>>> flex_cache;

  // Pass 1 (collect) finds the distinct patch problems, which are then solved in parallel; pass 2
  // (build) makes the springs from them. The results do not depend on the threads: each problem is
  // solved alone and kept by its key.
  struct Job {
    std::string key;
    std::function<std::pair<std::vector<double>, std::vector<double>>()> run;
  };
  std::vector<Job> jobs;
  std::set<std::string> queued;
  std::map<std::pair<std::size_t, std::size_t>, double> pile_volume;  // by (element group, index in it)
  std::set<std::int32_t> inside_tied;                                  // tags of the bricks inside a section-tied pile, left out
  const auto process = [&](std::size_t k, bool collect) {
    PileOfInterface& pile = piles[k];
    const io::PileInterface& face = model.pile_interfaces[pile.interface];
    const std::string name = "pile interface " + std::to_string(pile.interface) + ", the pile from node " + std::to_string(pile.nodes.front());
    const std::size_t n = pile.nodes.size();
    if (n > static_cast<std::size_t>(io::kPileSpringMaxNodes))
      throw io::UnsupportedComponent("unsupported component: " + name + " has " + std::to_string(n) + " nodes, more than the " +
                                     std::to_string(io::kPileSpringMaxNodes) + " of the spring's largest size class");
    // The smallest size class that holds the pile: 16, 32 or 64 nodes.
    const int pile_class = std::max(n <= 16 ? 16 : n <= 32 ? 32 : 64, options.min_class <= 16 ? 16 : options.min_class <= 32 ? 32 : 64);
    const InterfaceBricks& ib = interface_bricks[pile.interface];
    const auto& bricks = ib.bricks;
    const auto& geo = ib.geo;
    const auto& E_all = ib.E;
    const auto& nu_all = ib.nu;
    const auto& type_all = ib.type;
    const auto& mat_all = ib.mat;
    auto pts = pile_surface_points(pile.x, face.radius, 12, 3);
    locate_surface_points(*ib.search, pts);
    std::vector<std::int32_t> seed;
    for (const auto& p : pts)
      if (p.brick >= 0) seed.push_back(p.brick);
    // Where the mesh resolves the pile (bricks across it narrower than section_tie_below of its diameter),
    // segment by segment: the section tie there, the spring elsewhere (docs/design.md, "The section tie").
    // A segment's width: the narrowest brick its surface points lie in, across the pile.
    std::vector<char> tie_seg(n > 0 ? n - 1 : 0, 0), tie_node(n, 0), in_soil_seg(n > 0 ? n - 1 : 0, 0);
    double across_tie = 1e300;
    if (options.section_tie_when_resolved) {
      double e_t[3][3];
      pile_frame(pile.x.front(), pile.x.back(), e_t);
      std::vector<double> across_seg(tie_seg.size(), 1e300);
      for (const auto& p : pts) {
        if (p.brick < 0) continue;
        in_soil_seg[static_cast<std::size_t>(p.segment)] = 1;
        for (int d = 1; d <= 2; ++d) {
          double lo = 1e300, hi = -1e300;
          for (const auto& c : geo[static_cast<std::size_t>(p.brick)]) {
            const double t = c[0] * e_t[d][0] + c[1] * e_t[d][1] + c[2] * e_t[d][2];
            lo = std::min(lo, t);
            hi = std::max(hi, t);
          }
          across_seg[static_cast<std::size_t>(p.segment)] = std::min(across_seg[static_cast<std::size_t>(p.segment)], hi - lo);
        }
      }
      for (std::size_t sg = 0; sg < tie_seg.size(); ++sg)
        if (across_seg[sg] < options.section_tie_below * 2.0 * face.radius) {
          tie_seg[sg] = 1;
          tie_node[sg] = tie_node[sg + 1] = 1;
          across_tie = std::min(across_tie, across_seg[sg]);
        }
    }
    bool any_tie = false, all_tie = true;
    for (std::size_t sg = 0; sg < tie_seg.size(); ++sg) {
      any_tie = any_tie || tie_seg[sg];
      if (in_soil_seg[sg] && !tie_seg[sg]) all_tie = false;
    }
    if (any_tie && !all_tie && !options.section_tie_partial) {  // a mixed pile: the spring for all of it
      std::fill(tie_seg.begin(), tie_seg.end(), 0);
      std::fill(tie_node.begin(), tie_node.end(), 0);
      any_tie = false;
      all_tie = true;
    }
    // The tie (both passes: the spring's coarse patch problem takes it too); the model is changed once.
    std::vector<PileCoarseTie> coarse_tie;
    if (any_tie) {
      PatchRefinement own;
      own.x = x;
      own.bricks = bricks;
      own.parent.resize(bricks.size());
      for (std::size_t b = 0; b < bricks.size(); ++b) own.parent[b] = static_cast<std::int32_t>(b);
      own.coarse_node.resize(x.size());
      for (std::size_t q = 0; q < x.size(); ++q) own.coarse_node[q] = static_cast<std::int32_t>(q);
      own.on_cut.assign(x.size(), 0);
      std::set<std::int32_t> soil_node;  // only the bricks' nodes (the pile's own and virtual nodes lie on its axis)
      for (const auto& b : bricks)
        for (const auto q : b) soil_node.insert(q);
      // The soil nodes of the tied segments, the one the ground surface cuts included (only soil nodes are
      // found); a node at a pile node's level is listed by both its segments.
      std::vector<PileTiedNode> tied;
      for (const auto& t : pile_tied_nodes(x, pile.x, face.radius, 0.25 * across_tie + 1e-9 * face.radius, nullptr, 0.25 * across_tie))
        if (soil_node.count(t.node) && tie_seg[static_cast<std::size_t>(t.segment)]) tied.push_back(t);
      const PileTie tie = pile_tie(own, pile.x, tied);
      {
        std::set<std::int32_t> seen_t;
        std::map<std::pair<std::int32_t, int>, std::vector<std::pair<int, double>>> by_dof;
        for (const auto& t : tie.T)
          if (t.col < static_cast<int>(6 * n) && t.value != 0.0) by_dof[{t.row / 3, t.row % 3}].push_back({t.col, t.value});
        for (const auto& t : tied) seen_t.insert(t.node);
        for (auto& [key2, terms] : by_dof)
          if (seen_t.count(key2.first)) coarse_tie.push_back({key2.first, key2.second, std::move(terms)});
      }
      if (!collect) {
      std::vector<std::int32_t> tied_nodes;
      std::unordered_map<std::int32_t, std::size_t> slot;  // node index -> its place among the tied
      for (const auto& t : tied)
        if (slot.emplace(t.node, tied_nodes.size()).second) tied_nodes.push_back(t.node);
      std::vector<std::vector<io::WeightedDof::Term>> rows(3 * tied_nodes.size());
      const int nb6 = static_cast<int>(6 * n);
      for (const auto& t : tie.T) {
        if (t.col >= nb6 || t.value == 0.0) continue;
        const auto it = slot.find(t.row / 3);
        if (it == slot.end()) continue;
        rows[3 * it->second + static_cast<std::size_t>(t.row % 3)].push_back({pile.nodes[static_cast<std::size_t>(t.col / 6)], t.col % 6, t.value});
      }
      std::set<std::pair<std::int32_t, int>> taken;
      for (const auto& w : model.weighted_dofs) taken.insert({w.node, w.dof});
      std::set<std::pair<std::int32_t, int>> fixed;
      for (std::size_t q = 0; q < model.fix.node.size(); ++q) fixed.insert({model.fix.node[q], model.fix.dof[q] - 1});
      std::size_t count = 0;
      for (std::size_t i = 0; i < tied_nodes.size(); ++i) {
        const std::int32_t tag = model.nodes.tags[static_cast<std::size_t>(tied_nodes[i])];
        for (int k2 = 0; k2 < 3; ++k2) {
          if (fixed.count({tag, k2})) continue;  // a fixed soil node stays fixed
          if (!taken.insert({tag, k2}).second)
            throw io::UnsupportedComponent("unsupported component: " + name + ": soil node " + std::to_string(tag) + " (DOF " + std::to_string(k2 + 1) +
                                           ") of its section is tied to another pile too");
          io::WeightedDof w;
          w.node = tag;
          w.dof = k2;
          w.terms = rows[3 * i + static_cast<std::size_t>(k2)];
          model.weighted_dofs.push_back(std::move(w));
        }
        ++count;
      }
      std::size_t left_out = 0;
      for (std::size_t b = 0; b < bricks.size(); ++b)
        if (tie.inside[b]) {
          inside_tied.insert(model.elements[ib.origin[b].first].tags[ib.origin[b].second]);
          ++left_out;
        }
      std::size_t nt = 0;
      for (const char c : tie_seg) nt += c ? 1 : 0;
      pile.notes.push_back(name + ": " + (all_tie ? std::string("the soil bricks around it are") : std::to_string(nt) + " of its segments stand in soil bricks") +
                           " narrower than half its diameter (" + std::to_string(across_tie) + " across), so " + (all_tie ? "its" : "their") +
                           " cross-sections are tied to the " + std::to_string(count) + " soil nodes inside its circle (" + std::to_string(left_out) +
                           " bricks inside the pile left out)" + (all_tie ? " instead of a spring" : "; the spring takes the rest of the pile"));
      }
    }
    if (any_tie && all_tie) return;
    if (!collect)  // the pile's volume in each brick (a surface point of area w stands for w R / 2 of it)
      for (const auto& p : pts)
        if (p.brick >= 0 && pile.embedded[static_cast<std::size_t>(p.segment)] && !tie_seg[static_cast<std::size_t>(p.segment)])
          pile_volume[ib.origin[static_cast<std::size_t>(p.brick)]] += 0.5 * p.weight * face.radius;
    const std::vector<std::int32_t> patch = patch_bricks(bricks, ib.adjacency, seed, std::max(options.rings, 1));
    std::vector<BrickNodes> pb;
    std::vector<double> E, nu;
    std::set<io::ElementType> types;
    std::set<std::array<std::int32_t, 4>> held_faces;
    static constexpr int faces[6][4] = {{0, 3, 7, 4}, {1, 2, 6, 5}, {0, 1, 5, 4}, {3, 2, 6, 7}, {0, 1, 2, 3}, {4, 5, 6, 7}};
    for (const auto b : patch) {
      const auto i = static_cast<std::size_t>(b);
      if (E_all[i] < 0.0)
        throw io::UnsupportedComponent("unsupported component: " + name + ": a brick of its patch has a soil other than ElasticIsotropic "
                                       "or PressureIndependMultiYield (PressureDependMultiYield around a pile is refused)");
      pb.push_back(bricks[i]);
      E.push_back(E_all[i]);
      nu.push_back(nu_all[i]);
      types.insert(type_all[i]);
      for (const auto& f : faces) {
        std::array<std::int32_t, 4> key{};
        bool all = true;
        for (std::size_t q = 0; q < 4; ++q) {
          key[q] = bricks[i][static_cast<std::size_t>(f[q])];
          const auto it = fixed_count.find(key[q]);
          all = all && it != fixed_count.end() && it->second >= 3;
        }
        std::sort(key.begin(), key.end());
        if (all) held_faces.insert(key);
      }
    }
    if (types.size() != 1) throw io::UnsupportedComponent("unsupported component: " + name + ": its patch mixes stdBrick and SSPbrick elements");
    const BrickSheets sheets = brick_sheets(pb);
    PatchCutOptions opt;
    opt.h_near = 0.5 * face.radius;
    opt.h_along = 1e300;
    for (std::size_t a = 0; a + 1 < n; ++a) {
      double len = 0.0;
      for (std::size_t q = 0; q < 3; ++q) len += (pile.x[a + 1][q] - pile.x[a][q]) * (pile.x[a + 1][q] - pile.x[a][q]);
      opt.h_along = std::min(opt.h_along, std::sqrt(len));
    }
    // The key of this pile's patch problem: everything it depends on, relative to the pile's head,
    // positions rounded to 1e-7 R.
    std::string key;
    {
      const auto put = [&key](long long v) { key.append(reinterpret_cast<const char*>(&v), sizeof v); };
      const auto len = [&](double v) { put(std::llround(v / (1e-7 * face.radius))); };
      const auto num = [&](double v) {  // nine significant digits and the exponent
        int ex = 0;
        const double mant = std::frexp(v, &ex);
        put(std::llround(mant * 1e9));
        put(ex);
      };
      len(face.radius);
      put(static_cast<long long>(n));
      put(static_cast<long long>(*types.begin()));
      for (const auto& xa : pile.x)
        for (std::size_t q = 0; q < 3; ++q) len(xa[q] - pile.x[0][q]);
      for (const char em : pile.embedded) put(em);
      for (const char ts : tie_seg) put(ts + 2);  // the section-tied segments (the coarse problem takes the tie)
      for (std::size_t i = 0; i < patch.size(); ++i) {
        const auto& bn = bricks[static_cast<std::size_t>(patch[i])];
        for (const auto node : bn)
          for (std::size_t q = 0; q < 3; ++q) len(x[static_cast<std::size_t>(node)][q] - pile.x[0][q]);
        num(E[i]);
        num(nu[i]);
        for (const auto& f : faces) {
          std::array<std::int32_t, 4> fk{};
          for (std::size_t q = 0; q < 4; ++q) fk[q] = bn[static_cast<std::size_t>(f[q])];
          std::sort(fk.begin(), fk.end());
          put(held_faces.count(fk) ? 1 : 0);
        }
      }
    }
    if (collect) {
      pile.table_reused = !queued.insert(key).second;
      if (!pile.table_reused) {
        const auto* xp = &x;
        const auto* bp = &bricks;
        const PileSoilElement element = *types.begin() == io::ElementType::SSPbrick ? PileSoilElement::SSPbrick : PileSoilElement::StdBrick;
        jobs.push_back({key, [xp, bp, patch, sheets, pts, opt, held_faces, E, nu, px = pile.x, emb = pile.embedded, R = face.radius, n, element, dual = options.dual_shadows,
                              ct = coarse_tie]() {
                          const PatchRefinement r = refine_patch(*xp, *bp, patch, sheets, patch_cuts(*xp, *bp, patch, sheets, px, R, pts, opt), &held_faces);
                          auto fine_v = pile_fine_flexibility(r, E, nu, px, R, pile_small_brick(R, opt.h_near), PileTieRule::Mean, &emb);
                          auto coarse_v = pile_coarse_flexibility(*xp, *bp, patch, E, nu, held_mesh_nodes(r), pile_shadows(px, R, pts, *bp, nullptr, dual), n, element,
                                                                  ct.empty() ? nullptr : &ct);
                          return std::make_pair(std::move(fine_v), std::move(coarse_v));
                        }});
      }
      return;
    }
    const auto cached = flex_cache.find(key);
    const std::vector<double>& fine = cached->second.first;
    const std::vector<double>& coarse = cached->second.second;
    PileSpringTable table;
    // The node-spacing study's rule (docs/design.md, "The node-spacing study"): a warning, not a refusal.
    {
      double e[3][3];
      pile_frame(pile.x.front(), pile.x.back(), e);
      double delta = 0.0, delta_min = 1e300, h = 1e300, Es = 0.0;
      for (std::size_t a = 0; a + 1 < n; ++a) {
        double len = 0.0;
        for (std::size_t q = 0; q < 3; ++q) len += (pile.x[a + 1][q] - pile.x[a][q]) * (pile.x[a + 1][q] - pile.x[a][q]);
        if (pile.embedded[a]) {
          delta = std::max(delta, std::sqrt(len));
          delta_min = std::min(delta_min, std::sqrt(len));
        }
      }
      for (std::size_t i = 0; i < patch.size(); ++i) {
        double lo = 1e300, hi = -1e300;
        for (const auto& c : geo[static_cast<std::size_t>(patch[i])]) {
          const double t = c[0] * e[0][0] + c[1] * e[0][1] + c[2] * e[0][2];
          lo = std::min(lo, t);
          hi = std::max(hi, t);
        }
        h = std::min(h, hi - lo);
        Es += E[i] / static_cast<double>(patch.size());
      }
      // The table's band: about one soil brick along the pile (docs/design.md, "The connections along
      // the pile": shorter bands lose up to 13 % in the settlement when several pile nodes share a brick).
      int band = kPileBand;
      if (delta_min < 1e300 && h < 1e300) band = static_cast<int>(std::ceil(h / delta_min - 1e-9));
      band = std::min(std::max(band, kPileBand), kPileMaxBand);
      if (options.band > 0) band = std::min(options.band, kPileMaxBand);
      // The nodes of section-tied segments get no spring: their rows and columns left out (as a free length's).
      std::vector<double> fine_m, coarse_m;
      const bool mask = std::find(tie_node.begin(), tie_node.end(), 1) != tie_node.end();
      if (mask) {
        fine_m = fine;
        coarse_m = coarse;
        const std::size_t nd6 = 6 * n;
        for (std::size_t a = 0; a < n; ++a) {
          if (!tie_node[a]) continue;
          for (std::size_t i = 6 * a; i < 6 * a + 6; ++i)
            for (std::size_t j = 0; j < nd6; ++j) fine_m[i * nd6 + j] = fine_m[j * nd6 + i] = coarse_m[i * nd6 + j] = coarse_m[j * nd6 + i] = 0.0;
        }
      }
      const std::vector<double>& fine_t = mask ? fine_m : fine;
      const std::vector<double>& coarse_t = mask ? coarse_m : coarse;
      table = pile_spring_table(fine_t, coarse_t, n, band);
      if (table.floored > 0 && band < kPileFlooredBand) table = pile_spring_table(fine_t, coarse_t, n, kPileFlooredBand);
      if (table.floored > 0)
        pile.warnings.push_back(name + ": in " + std::to_string(table.floored) + " of its motions the soil bricks around it are as soft as the fine "
                                "soil or nearly; their spring is raised to a floor (seen on distorted bricks, where the pile stays within 3 %)");
      if (options.report_flexibilities) {  // a test option: fine / coarse sideways flexibility (global x) at each node
        std::string line = name + ": fine / coarse sideways flexibility at each node from the head:";
        const std::size_t nd6 = 6 * n;
        for (std::size_t a = 0; a < n; ++a) {
          const std::size_t i = 6 * a;
          const double fc = coarse_t[i * nd6 + i];
          line += " " + (fc > 0.0 ? std::to_string(fine_t[i * nd6 + i] / fc).substr(0, 5) : std::string("-"));
        }
        pile.notes.push_back(line);
      }
      const double D = 2.0 * face.radius;
      // The bricks the pile stands in, across it: the method is for bricks larger than the pile.
      double across = 1e300;
      std::vector<std::int32_t> seed_spring;
      for (const auto& p : pts)
        if (p.brick >= 0 && !tie_seg[static_cast<std::size_t>(p.segment)]) seed_spring.push_back(p.brick);
      for (const auto b : seed_spring) {
        for (int d = 1; d <= 2; ++d) {
          double lo = 1e300, hi = -1e300;
          for (const auto& c : geo[static_cast<std::size_t>(b)]) {
            const double t = c[0] * e[d][0] + c[1] * e[d][1] + c[2] * e[d][2];
            lo = std::min(lo, t);
            hi = std::max(hi, t);
          }
          across = std::min(across, hi - lo);
        }
      }
      if (across < D)
        pile.warnings.push_back(name + ": the soil bricks around it (" + std::to_string(across) + " across) are narrower than its diameter " +
                                std::to_string(D) + "; the spring is for bricks larger than the pile (under shaking 8-9 % high in the moments on "
                                "bricks of 0.8 D, where the rigid tie of embedded nodes is about as good; docs/design.md)");
      std::string why;
      if (delta > 1.5 * h) why = "longer than 1.5 times the soil bricks' size along the pile (" + std::to_string(h) + ")";
      // The active length, for a pile of an elastic section.
      for (const auto& g : model.elements) {
        if (std::find(g.tags.begin(), g.tags.end(), face.elements.front()) == g.tags.end()) continue;
        for (const auto& mt : model.materials)
          if (mt.tag == g.material && io::is_section(mt))
            if (const auto* es = std::get_if<io::ElasticSection3dData>(&mt.data)) {
              const double Ep = es->E * std::min(es->Iz, es->Iy) / (M_PI * D * D * D * D / 64.0);
              const double La = D * std::pow(Ep / Es, 2.0 / 7.0);
              if (delta > 0.25 * La)
                why += std::string(why.empty() ? "" : ", and ") + "longer than a quarter of the pile's active length D (E_pile / E_soil)^(2/7) = " +
                       std::to_string(La);
            }
        break;
      }
      if (!why.empty())
        pile.warnings.push_back(name + ": its node spacing " + std::to_string(delta) + " is " + why +
                                "; the soil's reaction along it may be off by more than about 4 % (docs/design.md, the node-spacing study)");
    }
    const auto build = [&]<int NN>() {
      using Elem = PileSpringElement<NN>;
      typename Elem::Params params = pile_spring_params<typename Elem::Spring>(table, pile.x);
      // The sliders, at the pile nodes in PressureIndependMultiYield soil (the brick that holds the node).
      {
        const double D = 2.0 * face.radius;
        const PileSoilElement element = *types.begin() == io::ElementType::SSPbrick ? PileSoilElement::SSPbrick : PileSoilElement::StdBrick;
        const BrickSearch& search = *ib.search;
        std::map<std::pair<std::int32_t, double>, PileSoftening> curve_of;  // by material tag (and depth's stress for sand)
        const auto nd = static_cast<std::size_t>(6 * n);
        // The plan size of brick b perpendicular to the pile (the slices' brick size).
        const auto plan_size = [&](std::int32_t b) {
          double lo[3] = {1e300, 1e300, 1e300}, hi[3] = {-1e300, -1e300, -1e300};
          for (const auto& c : geo[static_cast<std::size_t>(b)])
            for (std::size_t q = 0; q < 3; ++q) {
              lo[q] = std::min(lo[q], c[q]);
              hi[q] = std::max(hi[q], c[q]);
            }
          double sz = 0.0;
          for (int d = 1; d <= 2; ++d) {
            double ext = 0.0;
            for (std::size_t q = 0; q < 3; ++q) ext += std::abs(params.e[d][q]) * (hi[q] - lo[q]);
            sz += 0.5 * ext;
          }
          return sz;
        };
        // The vertical effective stress at pile node a in PressureDependMultiYield brick b (at least a
        // quarter of its tributary length below the ground), from the brick's own vertical body force;
        // 0 when the brick has none.
        const auto sand_sigma_v = [&](std::size_t a, std::int32_t b) {
          const auto& og = model.elements[ib.origin[static_cast<std::size_t>(b)].first];
          const double gamma = -og.body_force[2];
          double trib_a = 0.0;
          for (const std::size_t s2 : {a > 0 ? a - 1 : n, a})
            if (s2 + 1 < n) trib_a += 0.5 * std::abs(pile.x[s2 + 1][2] - pile.x[s2][2]);
          return gamma > 0.0 ? gamma * std::max(ib.ztop - pile.x[a][2], 0.25 * trib_a) : 0.0;
        };
        if (options.pressure_dependent_elastic && options.sliders) {
          // Sand: one slice a depth, each a slow nonlinear slab solve; every distinct one first, in threads
          // (each slice is solved alone, so the curves do not depend on the threads).
          struct SliceJob {
            std::pair<std::int32_t, double> key;
            SliceSoil soil;
            double sz = 0.0;
          };
          std::vector<SliceJob> slices;
          for (std::size_t a = 0; a < n; ++a) {
            Point3 xi{};
            std::array<double, 8> N{};
            const std::int32_t b = search.locate(pile.x[a], xi, N);
            if (b < 0 || tie_node[a]) continue;
            const io::NDMaterial& mt = *mat_all[static_cast<std::size_t>(b)];
            if (!std::get_if<io::PressureDependMultiYieldData>(&mt.data)) continue;
            const double sigma_v = sand_sigma_v(a, b);
            if (!(sigma_v > 0.0)) continue;
            const std::pair<std::int32_t, double> skey{mt.tag, std::round(sigma_v * 1e6) / 1e6};
            bool seen = curve_of.count(skey) > 0;
            for (const auto& j : slices) seen = seen || j.key == skey;
            if (seen) continue;
            SliceJob j;
            j.key = skey;
            j.soil.sand = &mt;
            j.soil.sigma_v = sigma_v;
            j.sz = plan_size(b);
            slices.push_back(j);
          }
          unsigned nt = options.threads > 0 ? static_cast<unsigned>(options.threads) : std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
          nt = std::max(1u, std::min<unsigned>(nt, static_cast<unsigned>(slices.size())));
          std::vector<PileSoftening> curves(slices.size());
          std::vector<std::exception_ptr> errors(slices.size());
          std::atomic<std::size_t> next{0};
          const auto worker = [&]() {
            for (std::size_t j = next++; j < slices.size(); j = next++) {
              try {
                curves[j] = softening_of(slices[j].soil, face.radius, slices[j].sz, element);
              } catch (...) {
                errors[j] = std::current_exception();
              }
            }
          };
          std::vector<std::thread> pool;
          for (unsigned t = 1; t < nt; ++t) pool.emplace_back(worker);
          if (!slices.empty()) worker();
          for (auto& th : pool) th.join();
          for (std::size_t j = 0; j < slices.size(); ++j) {
            if (errors[j]) std::rethrow_exception(errors[j]);
            curve_of.emplace(slices[j].key, std::move(curves[j]));
          }
        }
        for (std::size_t a = 0; a < n; ++a) {
          Point3 xi{};
          std::array<double, 8> N{};
          const std::int32_t b = search.locate(pile.x[a], xi, N);
          if (b < 0) continue;  // above the ground: no soil, no slider
          if (tie_node[a]) continue;  // a section-tied node: no spring, no slider
          const io::NDMaterial& mt = *mat_all[static_cast<std::size_t>(b)];
          const auto* pi = std::get_if<io::PressureIndependMultiYieldData>(&mt.data);
          const auto* pd = options.pressure_dependent_elastic ? std::get_if<io::PressureDependMultiYieldData>(&mt.data) : nullptr;
          if (!pi && !pd) continue;  // elastic soil: the spring alone
          if (!options.sliders) continue;  // the elastic spring alone (a test option)
          double sigma_v = 0.0, sand_scale = 0.0;  // sand: the node's vertical effective stress; the chain's force scale
          if (pd) {
            sigma_v = sand_sigma_v(a, b);
            if (!(sigma_v > 0.0)) {
              pile.warnings.push_back(name + ": pile node " + std::to_string(a) + " stands in PressureDependMultiYield bricks without a vertical body force: no slider (the elastic spring alone)");
              continue;
            }
          }
          if (pi && (pi->frictionAng != 0.0 || pi->cohesi <= 0.0))
            throw io::UnsupportedComponent("unsupported component: " + name + ": PressureIndependMultiYield " + std::to_string(mt.tag) +
                                           " has a friction angle; the slider is fitted to a cohesive soil so far");
          // Clay: one curve a soil; sand: one a soil and depth.
          const std::pair<std::int32_t, double> ckey{mt.tag, pd ? std::round(sigma_v * 1e6) / 1e6 : 0.0};
          auto it = curve_of.find(ckey);
          if (it == curve_of.end()) {
            const double sz = plan_size(b);  // the plan size of the brick holding the node
            if (pi) {
              it = curve_of.emplace(ckey, softening_of(pimy_input(*pi), face.radius, sz, element)).first;
            } else {
              SliceSoil ss;
              ss.sand = &mt;
              ss.sigma_v = sigma_v;
              it = curve_of.emplace(ckey, softening_of(ss, face.radius, sz, element)).first;
            }
          }
          double trib = 0.0;
          for (const std::size_t s2 : {a > 0 ? a - 1 : n, a})
            if (s2 + 1 < n) {
              double len = 0.0;
              for (std::size_t q = 0; q < 3; ++q) len += (pile.x[s2 + 1][q] - pile.x[s2][q]) * (pile.x[s2 + 1][q] - pile.x[s2][q]);
              trib += 0.5 * std::sqrt(len);
            }
          double F0_axes[2] = {0.0, 0.0};
          PileSoftening curve_axes[2];
          for (int d = 0; d < 2; ++d) {
            double F0 = 0.0;
            for (std::size_t i = 0; i < 3; ++i)
              for (std::size_t j = 0; j < 3; ++j)
                F0 += params.e[d + 1][i] * params.e[d + 1][j] * (fine[(6 * a + i) * nd + 6 * a + j] - coarse[(6 * a + i) * nd + 6 * a + j]);
            if (!(F0 > 0.0)) continue;
            // The neighbours of this interface at this depth, each in line with this axis by cos^2.
            PileSoftening curve = it->second;
            if (options.neighbours && pi) {  // the neighbour table is a cohesive soil's (none for sand yet)
              std::vector<std::pair<double, double>> near;  // spacing in diameters, cos^2
              for (std::size_t m = 0; m < piles.size(); ++m) {
                if (m == k || piles[m].interface != pile.interface) continue;
                double rv[3];
                if (!to_axis(pile.x[a], piles[m].x, params.e[0], rv)) continue;
                const double dist = std::sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]);
                if (!(dist > 0.0) || dist >= 6.0 * D) continue;
                double c = 0.0;
                for (int q = 0; q < 3; ++q) c += rv[q] * params.e[d + 1][q];
                near.push_back({dist / D, c * c / (dist * dist)});
              }
              if (!near.empty()) {
                const PileNeighbourTable* table_n = options.neighbour_table;
                if (!table_n) {
                  auto tn = neighbour_tables.find(mt.tag);
                  if (tn == neighbour_tables.end())
                    tn = neighbour_tables.emplace(mt.tag, pile_neighbour_table(pimy_input(*pi), {2.0, 3.0, 4.0, 6.0}, {2.0, 4.0, 6.0, 8.0, 10.0})).first;
                  table_n = &tn->second;
                }
                for (std::size_t i = 0; i < curve.p.size(); ++i)
                  for (const auto& [sp, c2] : near) curve.factor[i] *= pile_neighbour_factor(*table_n, sp, curve.p[i] / (pi->cohesi * D), c2);
              }
            }
            F0_axes[d] = F0;
            curve_axes[d] = std::move(curve);
          }
          // One chain in the lateral plane (circular thresholds): the two axes' missing flexibilities and
          // their curves (with each axis's neighbour factor) averaged.
          if (F0_axes[0] > 0.0 || F0_axes[1] > 0.0) {
            const bool both = F0_axes[0] > 0.0 && F0_axes[1] > 0.0;
            PileSoftening curve = curve_axes[F0_axes[0] > 0.0 ? 0 : 1];
            if (both)
              for (std::size_t i = 0; i < curve.factor.size() && i < curve_axes[1].factor.size(); ++i)
                curve.factor[i] = 0.5 * (curve_axes[0].factor[i] + curve_axes[1].factor[i]);
            const double F0 = both ? 0.5 * (F0_axes[0] + F0_axes[1]) : (F0_axes[0] > 0.0 ? F0_axes[0] : F0_axes[1]);
            // The chain's thresholds at fixed multiples of a force scale: cohesion x diameter for clay; for
            // sand the curve's own last force over 15 (the thresholds then span the curve).
            if (pd)
              for (const double pv : curve.p) sand_scale = std::max(sand_scale, pv / 15.0);
            pile_slider_chain(curve, pd ? sand_scale : pi->cohesi * D, trib, F0, 1.0, params.chain[2 * a]);
            params.chain[2 * a + 1] = params.chain[2 * a];
          }
          // The sliders act once this soil's material stage is plastic (set_material_stage).
          const auto mi = static_cast<int>(&mt - model.materials.data());
          int slot = -1;
          for (int i = 0; i < Elem::Spring::NSOILS && slot < 0; ++i)
            if (params.slider_material[i] == mi) slot = i;
          for (int i = 0; i < Elem::Spring::NSOILS && slot < 0; ++i)
            if (params.slider_material[i] < 0) slot = i;
          if (slot < 0)
            throw io::UnsupportedComponent("unsupported component: " + name + ": its sliders follow more than " +
                                           std::to_string(Elem::Spring::NSOILS) + " soils");
          params.slider_material[slot] = mi;
        }
      }
      io::ElementGroup g;
      g.id = "pile_spring_" + std::to_string(k);
      g.type = io::ElementType::PileSpring;
      g.pile_class = NN;
      g.material = none_tag;
      g.tags = {next_element++};
      for (int half = 0; half < 2; ++half)
        for (std::size_t a = 0; a < static_cast<std::size_t>(NN); ++a) {
          const auto& list = half == 0 ? pile.nodes : pile.shadows;
          g.connectivity.push_back(list[std::min(a, n - 1)]);
        }
      g.element_params.resize(sizeof(typename Elem::Params));
      std::memcpy(g.element_params.data(), &params, sizeof(typename Elem::Params));
      model.elements.push_back(std::move(g));
    };
    if (pile_class == 16) build.template operator()<16>();
    else if (pile_class == 32) build.template operator()<32>();
    else build.template operator()<64>();
  };
  for (std::size_t k = 0; k < piles.size(); ++k) process(k, true);
  {
    unsigned nt = options.threads > 0 ? static_cast<unsigned>(options.threads) : std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    nt = std::max(1u, std::min<unsigned>(nt, static_cast<unsigned>(jobs.size())));
    std::vector<std::pair<std::vector<double>, std::vector<double>>> results(jobs.size());
    std::vector<std::exception_ptr> errors(jobs.size());
    std::atomic<std::size_t> next{0};
    const auto worker = [&]() {
      for (std::size_t j = next++; j < jobs.size(); j = next++) {
        try {
          results[j] = jobs[j].run();
        } catch (...) {
          errors[j] = std::current_exception();
        }
      }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < nt; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();
    for (std::size_t j = 0; j < jobs.size(); ++j) {
      if (errors[j]) std::rethrow_exception(errors[j]);  // the first in the piles' order
      flex_cache.emplace(jobs[j].key, std::move(results[j]));
    }
  }
  for (std::size_t k = 0; k < piles.size(); ++k) process(k, false);
  if (options.remove_soil_mass && !pile_volume.empty()) remove_soil_mass(model, pile_volume, piles, none_tag);
  // A section-tied pile's soil is left out where it is: the bricks inside it go (by tag: the soil mass's
  // groups were split above); no soil mass is taken off around it.
  if (!inside_tied.empty()) {
    for (auto& grp : model.elements) {
      if (grp.type != io::ElementType::StdBrick && grp.type != io::ElementType::SSPbrick) continue;
      const std::size_t nn = static_cast<std::size_t>(io::node_count(grp));
      std::vector<std::int32_t> tags, conn;
      for (std::size_t e = 0; e < grp.tags.size(); ++e) {
        if (inside_tied.count(grp.tags[e])) continue;
        tags.push_back(grp.tags[e]);
        conn.insert(conn.end(), grp.connectivity.begin() + static_cast<std::ptrdiff_t>(nn * e), grp.connectivity.begin() + static_cast<std::ptrdiff_t>(nn * (e + 1)));
      }
      grp.tags = std::move(tags);
      grp.connectivity = std::move(conn);
    }
  }
  // Last: pointers into the materials table were held above.
  model.materials.push_back({none_tag, io::NoMaterialData{}, {}});
  // The interfaces are set up: a model run (or set up) again does not add their springs twice.
  model.pile_interfaces.clear();
  return piles;
}

}  // namespace femorax::compile
