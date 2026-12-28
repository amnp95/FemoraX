#include "exec/internal_force.hpp"
#include "exec/internal_force_batch.hpp"

#include <algorithm>
#include <cstring>
#include <type_traits>
#include <unordered_map>
#include <sstream>
#include <stdexcept>
#include <string>

#include "compile/registry.hpp"
#include "io/h5.hpp"
#include "exec/device_memory.hpp"
#include "exec/compacted_kernels.hpp"
#include "exec/element_kernels.hpp"
#include "exec/operator_kernels.hpp"
#include "exec/runtime.hpp"

namespace femorax::exec {

const char* to_string(Layout l) { return l == Layout::Flat ? "flat" : l == Layout::Team ? "team" : "auto"; }
const char* to_string(Scatter s) {
  return s == Scatter::Atomic ? "atomic" : s == Scatter::Colored ? "colored" : "gather";
}
const char* to_string(Geometry g) {
  return g == Geometry::Recompute ? "recompute" : g == Geometry::Cached ? "cached" : "auto";
}
const char* to_string(MaterialPath m) { return m == MaterialPath::Fused ? "fused" : "compacted"; }

std::string to_string(const ForceSettings& s) {
  std::string r = std::string(to_string(s.layout)) + "_" + to_string(s.scatter);
  if (s.layout != Layout::Flat) r += "_ept" + std::to_string(s.elements_per_team);
  if (s.geometry != Geometry::Recompute) r += std::string("_") + to_string(s.geometry);
  if (s.material == MaterialPath::Compacted) r += "_compacted";
  if (s.fibers == FiberLayout::Flat) r += "_fibersflat";
  if (s.fibers == FiberLayout::Lanes) r += "_fiberslanes";
  return r;
}

bool parse_settings(const std::string& text, ForceSettings& out) {
  std::istringstream in(text);
  std::string part;
  ForceSettings s;
  int field = 0;
  while (std::getline(in, part, '_')) {
    if (field == 0) {
      if (part == "flat") s.layout = Layout::Flat;
      else if (part == "team") s.layout = Layout::Team;
      else if (part == "auto") s.layout = Layout::Auto;
      else return false;
    } else if (field == 1) {
      if (part == "gather") s.scatter = Scatter::Gather;
      else if (part == "atomic") s.scatter = Scatter::Atomic;
      else if (part == "colored") s.scatter = Scatter::Colored;
      else return false;
    } else if (part.rfind("ept", 0) == 0) {
      s.elements_per_team = std::atoi(part.c_str() + 3);
    } else if (part == "cached") {
      s.geometry = Geometry::Cached;
    } else if (part == "auto") {
      s.geometry = Geometry::Auto;
    } else if (part == "compacted") {
      s.material = MaterialPath::Compacted;
    } else if (part == "fibersflat") {
      s.fibers = FiberLayout::Flat;
    } else if (part == "fiberslanes") {
      s.fibers = FiberLayout::Lanes;
    } else {
      return false;
    }
    ++field;
  }
  if (field < 2) return false;
  out = s;
  return true;
}

const char* to_string(TangentSource t) {
  switch (t) {
    case TangentSource::Auto: return "auto";
    case TangentSource::Constant: return "constant";
    case TangentSource::Stored: return "stored";
    case TangentSource::Recomputed: break;
  }
  return "recomputed";
}

std::string to_string(const OperatorSettings& s) {
  return std::string(to_string(s.scatter)) + "_" + to_string(s.geometry) + "_" + to_string(s.tangent);
}



// The typed batches are instantiated in internal_force_pairs_<k>.cpp (internal_force_batch.hpp),
// declared extern here for every unit (the header is generated with the units).
}  // namespace femorax::exec
#include "internal_force_pairs_extern.hpp"
namespace femorax::exec {
using batch_impl::upload;

InternalForce::InternalForce(const compile::Compiled& c, GeometryCache cache)
    : u("u", static_cast<std::size_t>(std::max(c.dofs.num_slots, c.dofs.num_equations))),
      v("v", static_cast<std::size_t>(std::max(c.dofs.num_slots, c.dofs.num_equations))),
      f("f", static_cast<std::size_t>(std::max(c.dofs.num_slots, c.dofs.num_equations))),
      neq_(c.dofs.num_equations),
      nslots_(std::max(c.dofs.num_slots, c.dofs.num_equations)),
      nnodes_(c.dofs.num_nodes()) {
  coords_ = upload("coords", c.coords);
  // eq_dof and the nodal masses span the slots (the constrained DOFs' own), applied before the
  // contraction: T^T M T exactly.
  eq_dof_ = upload("eq_dof", c.eq_dof.empty() ? std::vector<std::int8_t>(static_cast<std::size_t>(nslots_), 0) : c.eq_dof);
  nodal_mass_ = upload("nodal_mass", c.nodal_mass.empty() ? std::vector<double>(static_cast<std::size_t>(nslots_), 0.0)
                                                          : c.nodal_mass);
  for (const double am : c.nodal_alpha_mass) nodal_damping_ |= am != 0.0;
  if (nodal_damping_) nodal_alpha_mass_ = upload("nodal_alpha_mass", c.nodal_alpha_mass);

  // Gather pairs: each equation's slots in (batch, element, DOF) order.
  std::vector<std::pair<Index, std::int64_t>> pairs;
  std::vector<std::int64_t> offsets;
  std::int64_t nslots = 0;
  for (const auto& hb : c.batches) {
    offsets.push_back(nslots);
    const Index rows = kernels::batch_rows(hb.padded);
    for (Index e = 0; e < hb.count; ++e)
      for (int k = 0; k < hb.ndof; ++k) {
        const Index q = hb.eq[static_cast<std::size_t>(k) * hb.padded + e];
        if (q >= 0) pairs.emplace_back(q, nslots + kernels::value_at<std::int64_t>(hb.ndof, k, e, rows));
      }
    nslots += static_cast<std::int64_t>(hb.ndof) * rows;
    if (!hb.has_coloring()) has_coloring_ = false;
  }

  // Geometry cache size, and whether to build it.
  registry::for_each_pair([&]<class E, class M>(int index) {
    using Elem = typename E::template Element<typename M::Material>;
    if constexpr (PrecomputedElement<Elem> || Elem::GEOMETRY_CACHEABLE) {
      for (const auto& hb : c.batches)
        if (hb.pair == index)
          cache_bytes_ += hb.geometry_bytes();
    }
  });
  if (cache == GeometryCache::Auto) {
    const std::int64_t need = compile::memory_estimate_bytes(c) + cache_bytes_ +
                              SlotGather::bytes_for(nslots, static_cast<std::int64_t>(pairs.size()), neq_);
    const std::int64_t free_b = device_free_memory_bytes();
    has_cache_ = free_b > 0 && need <= free_b / 10 * 8;  // unknown free memory: no cache
  } else {
    has_cache_ = cache == GeometryCache::On && cache_bytes_ > 0;
  }

  for (const auto& hb : c.batches) batch_tags_.push_back(hb.tag);
  std::vector<batch_impl::BatchFactory> factory(static_cast<std::size_t>(registry::num_elements * registry::num_materials),
                                                nullptr);
  [&]<int... K>(std::integer_sequence<int, K...>) {
    (batch_impl::register_batches<K>(factory.data()), ...);
  }(std::make_integer_sequence<int, batch_impl::kSplitUnits>{});
  for (std::size_t i = 0; i < c.batches.size(); ++i) {
    const auto& hb = c.batches[i];
    bool cacheable = false;
    registry::for_each_pair([&]<class E, class M>(int index) {
      using Elem = typename E::template Element<typename M::Material>;
      if (index == hb.pair) cacheable = Elem::GEOMETRY_CACHEABLE || PrecomputedElement<Elem>;
    });
    batches_.push_back(factory[static_cast<std::size_t>(hb.pair)](hb, offsets[i], has_cache_ && cacheable, coords_,
                                                                  nnodes_));
    batches_.back()->element = hb.element;
  }
  gather_ = SlotGather(nslots, nslots_, pairs);
  // Exact constraints (docs/design.md, "Exact constraints u = T q"): each slot's row in
  // equations (expand), and each equation's slots in a fixed order (contract).
  if (nslots_ > neq_) {
    const auto& d = c.dofs;
    std::vector<std::int64_t> cs(d.con_start.begin(), d.con_start.end());
    con_start_ = upload("con_start", cs);
    con_eq_ = upload("con_eq", d.con_eq);
    con_w_ = upload("con_weight", d.con_weight);
    std::vector<std::vector<std::pair<Index, double>>> of_eq(static_cast<std::size_t>(neq_));
    for (Index k = 0; k < nslots_ - neq_; ++k)
      for (auto t = d.con_start[static_cast<std::size_t>(k)]; t < d.con_start[static_cast<std::size_t>(k) + 1]; ++t)
        of_eq[static_cast<std::size_t>(d.con_eq[static_cast<std::size_t>(t)])].push_back(
            {neq_ + k, d.con_weight[static_cast<std::size_t>(t)]});
    // Only the equations that receive slots (a model with a few embedded piles has millions
    // of equations and a few hundred targets), each its slots in a fixed order.
    std::vector<std::int64_t> es{0};
    std::vector<Index> eslot, etarget;
    std::vector<double> ew;
    for (std::size_t q = 0; q < of_eq.size(); ++q) {
      if (of_eq[q].empty()) continue;
      etarget.push_back(static_cast<Index>(q));
      for (const auto& [sl, w] : of_eq[q]) {
        eslot.push_back(sl);
        ew.push_back(w);
      }
      es.push_back(static_cast<std::int64_t>(eslot.size()));
    }
    eq_target_ = upload("eq_con_target", etarget);
    ux_ = Vec("constraint_work_u", static_cast<std::size_t>(nslots_));
    xx_ = Vec("constraint_work_x", static_cast<std::size_t>(nslots_));
    yy_ = Vec("constraint_work_y", static_cast<std::size_t>(nslots_));
    eq_start_ = upload("eq_con_start", es);
    eq_slot_ = upload("eq_con_slot", eslot);
    eq_w_ = upload("eq_con_weight", ew);
    con_lanes_ = row_lanes(cs);
    eq_lanes_ = row_lanes(es);
    host_con_w_ = d.con_weight;
    host_eq_w_ = ew;
    host_eslot_ = eslot;
    host_con_start_ = cs;
  }
  // Staged construction: the batches and rows inactive at the start (a model without actions has none).
  for (std::size_t i = 0; i < batches_.size() && i < c.batch_active.size(); ++i) batches_[i]->active = c.batch_active[i] != 0;
  if (nslots_ > neq_ && !c.slot_active.empty() &&
      std::find(c.slot_active.begin(), c.slot_active.end(), std::int8_t{0}) != c.slot_active.end())
    set_row_activity(c.slot_active);
  set_equation_activity(c.equation_active);
  // The nodal masses' shares, for the stable step of elements that take them (beams).
  if (!c.nodal_mass_share.empty()) {
    bool any = false;
    for (const double x : c.nodal_mass_share) any |= x != 0.0;
    if (any) {
      const Vec share = upload("nodal_mass_share", c.nodal_mass_share);
      for (auto& b : batches_) b->set_nodal_share(share);
    }
  }
  set_assembled_masses(c);
  Kokkos::fence();
}

InternalForce::~InternalForce() = default;

void InternalForce::fill(double u0, double v0) {
  Kokkos::deep_copy(u, u0);
  Kokkos::deep_copy(v, v0);
}

std::int64_t InternalForce::num_elements() const {
  std::int64_t n = 0;
  for (const auto& b : batches_) n += b->count();
  return n;
}

std::int64_t InternalForce::device_bytes() const {
  std::int64_t n = static_cast<std::int64_t>(4 * neq_ + coords_.extent(0)) * 8 + gather_.bytes();
  for (const auto& b : batches_) n += b->device_bytes();
  return n;
}

std::vector<std::vector<double>> InternalForce::element_critical_dts(ExplicitScheme scheme) const {
  std::vector<std::vector<double>> out;
  for (const auto& b : batches_)
    out.push_back(b->active ? b->element_critical_dts(coords_, nnodes_, scheme)
                            : std::vector<double>(static_cast<std::size_t>(b->count()), 1e300));
  return out;
}

double InternalForce::min_critical_dt(ExplicitScheme scheme, Batches which) const {
  double m = 1e300;
  for (const auto& b : batches_) {
    if (!b->active) continue;
    if (which == Batches::Changing && !b->stability_may_change()) continue;
    if (which == Batches::Fixed && (b->stability_may_change() || b->element == io::ElementType::Link)) continue;
    if (which == Batches::Links && b->element != io::ElementType::Link) continue;
    if (which == Batches::Cables && b->element != io::ElementType::Cable) continue;
    m = std::min(m, b->min_critical_dt(coords_, nnodes_, scheme));
  }
  return m;
}

bool InternalForce::stability_may_change() const {
  if (wide_.may_change) return true;
  for (const auto& b : batches_)
    if (b->stability_may_change()) return true;
  return false;
}

void InternalForce::combine_over_pieces(const std::function<double(double)>& max) {
  wide_ = ModelWide{};
  const auto flag = [&](bool x) { return max(x ? 1.0 : 0.0) > 0.0; };
  ModelWide w;
  w.symmetry = static_cast<TangentSymmetry>(static_cast<int>(max(static_cast<double>(static_cast<int>(tangent_symmetry())))));
  w.state = flag(has_state());
  w.nonconstant = flag(!constant_tangents());
  w.nonlinear_state = flag(!state_is_linear());
  w.may_change = flag(stability_may_change());
  wide_ = w;
}

void InternalForce::prepare_stability_bounds() {
  for (auto& b : batches_)
    if (b->stability_may_change()) b->prepare_stability_bound(coords_, nnodes_);
}

double InternalForce::min_critical_dt_bound(ExplicitScheme scheme) const {
  double m = 1e300;
  for (const auto& b : batches_)
    if (b->active && b->stability_may_change()) m = std::min(m, b->min_critical_dt_bound(coords_, nnodes_, scheme));
  return m;
}

int InternalForce::default_elements_per_team() { return std::max(1, simd_width() / 8); }

int InternalForce::max_elements_per_team() const {
  int m = 1 << 20;
  for (const auto& b : batches_) m = std::min(m, b->max_elements_per_team());
  return m;
}

ForceSettings InternalForce::resolve(const ForceSettings& s) const {
  ForceSettings r = s;
  if (!has_cache_) r.geometry = Geometry::Recompute;
  // Auto: the batches' common choice when they agree, so that the settings name what runs; else each batch its own.
  bool layouts[2] = {}, geometries[2] = {};
  for (const auto& b : batches_) {
    const ForceSettings c = b->choose(r);
    if (c.layout != Layout::Auto) layouts[c.layout == Layout::Team] = true;
    if (c.geometry != Geometry::Auto) geometries[c.geometry == Geometry::Cached] = true;
  }
  if (r.layout == Layout::Auto && !(layouts[0] && layouts[1])) r.layout = layouts[1] ? Layout::Team : Layout::Flat;
  if (r.geometry == Geometry::Auto && !(geometries[0] && geometries[1]))
    r.geometry = geometries[1] ? Geometry::Cached : Geometry::Recompute;
  if (r.layout != Layout::Flat) {
    const int ept = r.elements_per_team > 0 ? r.elements_per_team : default_elements_per_team();
    r.elements_per_team = std::min(ept, max_elements_per_team());
  } else {
    r.elements_per_team = 0;
  }
  return r;
}

namespace {
using RowTeam = Kokkos::TeamPolicy<Space>::member_type;
// Rows a team: 256 threads a team on GPUs.
int rows_per_team(int lanes) { return std::max(1, 256 / lanes); }
}  // namespace

// The lanes for rows of the given starts: a warp a row on GPUs when the rows are long on average (32 weights
// or more), else one thread a row (the same kernel and bits as before for short rows: embedded nodes, rigid
// links, the spring's shadows).
int InternalForce::row_lanes(const std::vector<std::int64_t>& start) {
  const int w = simd_width();
  if (w <= 1 || start.size() < 2) return 1;
  const double mean = static_cast<double>(start.back() - start.front()) / static_cast<double>(start.size() - 1);
  return mean >= 32.0 ? w : 1;
}

void InternalForce::add_slot_offset(const Vec& x) const {
  if (!slot_offset_on_) return;
  const Vec off = slot_offset_;
  const Index n = neq_;
  Kokkos::parallel_for(
      "slot_offset", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, nslots_ - neq_),
      KOKKOS_LAMBDA(const Index k) { x(n + k) += off(k); });
}

bool InternalForce::batch_active(std::size_t i) const { return batches_.at(i)->active; }

void InternalForce::set_batch_activity(const std::vector<std::int8_t>& active) {
  bool any_on = false;
  for (std::size_t i = 0; i < batches_.size() && i < active.size(); ++i) any_on |= active[i] && !batches_[i]->active;
  if (any_on) expand_displacement(u);  // the reference takes the slots' current values too
  for (std::size_t i = 0; i < batches_.size() && i < active.size(); ++i) {
    const bool on = active[i] != 0;
    if (on && !batches_[i]->active) batches_[i]->activate_from(u);
    if (!on && batches_[i]->active) batches_[i]->zero_slots(gather_.slots());
    batches_[i]->active = on;
  }
  Kokkos::fence();
}

void InternalForce::set_row_activity(const std::vector<std::int8_t>& slot_active) {
  if (nslots_ <= neq_) return;
  const Index nk = nslots_ - neq_;
  // The slots' current values (with the current weights and offsets).
  copy_equations(ux_, u);
  expand_displacement(ux_);
  // The weights of the active rows; the held rows' zeroed.
  std::vector<double> cw = host_con_w_, ew = host_eq_w_;
  for (Index k = 0; k < nk; ++k)
    if (!slot_active[static_cast<std::size_t>(k)])
      for (auto t = host_con_start_[static_cast<std::size_t>(k)]; t < host_con_start_[static_cast<std::size_t>(k) + 1]; ++t)
        cw[static_cast<std::size_t>(t)] = 0.0;
  for (std::size_t t = 0; t < host_eslot_.size(); ++t)
    if (!slot_active[static_cast<std::size_t>(host_eslot_[t] - neq_)]) ew[t] = 0.0;
  Kokkos::deep_copy(con_w_, Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(cw.data(), cw.size()));
  Kokkos::deep_copy(eq_w_, Kokkos::View<const double*, Kokkos::HostSpace, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(ew.data(), ew.size()));
  // Offsets that keep every slot where it is: off = s - W' u.
  if (slot_offset_.extent(0) == 0) slot_offset_ = Vec("slot_offset", static_cast<std::size_t>(nk));
  copy_equations(yy_, u);
  expand_slots(yy_);
  const Vec off = slot_offset_, x = ux_, y = yy_;
  const Index n = neq_;
  Kokkos::parallel_for(
      "slot_activity", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, nk),
      KOKKOS_LAMBDA(const Index k) { off(k) = x(n + k) - y(n + k); });
  slot_offset_on_ = true;
  Kokkos::fence();
}

void InternalForce::set_equation_activity(const std::vector<std::int8_t>& eq_active) {
  if (std::find(eq_active.begin(), eq_active.end(), std::int8_t{0}) == eq_active.end()) {
    eq_inactive_ = {};
    return;
  }
  std::vector<std::int8_t> off(eq_active.size());
  for (std::size_t q = 0; q < off.size(); ++q) off[q] = eq_active[q] ? 0 : 1;
  eq_inactive_ = upload("eq_inactive", off);
}

void InternalForce::zero_inactive(const Vec& r) const {
  if (eq_inactive_.extent(0) == 0) return;
  const auto off = eq_inactive_;
  Kokkos::parallel_for(
      "zero_inactive", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(off.extent(0))),
      KOKKOS_LAMBDA(const Index q) {
        if (off(q)) r(q) = 0.0;
      });
}

void InternalForce::add_identity(const Kokkos::View<const double*, Space>& x, const Vec& y) const {
  if (eq_inactive_.extent(0) == 0) return;
  const auto off = eq_inactive_;
  Kokkos::parallel_for(
      "identity_inactive", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(off.extent(0))),
      KOKKOS_LAMBDA(const Index q) {
        if (off(q)) y(q) += x(q);
      });
}

void InternalForce::refresh_masses(const compile::Compiled& c) {
  nodal_mass_ = upload("nodal_mass", c.nodal_mass.empty() ? std::vector<double>(static_cast<std::size_t>(nslots_), 0.0)
                                                          : c.nodal_mass);
  bool damping = false;
  for (const double am : c.nodal_alpha_mass) damping |= am != 0.0;
  nodal_damping_ = damping;
  if (nodal_damping_) nodal_alpha_mass_ = upload("nodal_alpha_mass", c.nodal_alpha_mass);
  if (!c.nodal_mass_share.empty()) {
    const Vec share = upload("nodal_mass_share", c.nodal_mass_share);
    for (auto& b : batches_) b->set_nodal_share(share);
  }
  set_assembled_masses(c);
}

// The equations' assembled lumped masses, shared equally among the EmbeddedNodeContact and Link elements on each equation
// (an edge node of a block carries one contact element per face), for those elements' stable step. A constrained DOF (a slot)
// has what its row's equations let it move with: 1 / m = sum of w^2 / m. Only uploaded when such a batch exists.
void InternalForce::set_assembled_masses(const compile::Compiled& c) {
  bool wanted = false;
  const auto takes = [](const compile::Batch& hb) {
    return hb.element == io::ElementType::EmbeddedNodeContact || hb.element == io::ElementType::Link;
  };
  for (const auto& hb : c.batches) wanted |= takes(hb);
  if (!wanted) return;
  std::vector<double> count(static_cast<std::size_t>(nslots_), 0.0);
  const auto row = [&](Index slot, const auto& each) {
    const auto k = static_cast<std::size_t>(slot - neq_);
    for (auto t = c.dofs.con_start[k]; t < c.dofs.con_start[k + 1]; ++t)
      each(static_cast<std::size_t>(c.dofs.con_eq[static_cast<std::size_t>(t)]), c.dofs.con_weight[static_cast<std::size_t>(t)]);
  };
  for (const auto& hb : c.batches) {
    if (!takes(hb)) continue;
    const auto P = static_cast<std::size_t>(hb.padded);
    for (std::size_t e = 0; e < static_cast<std::size_t>(hb.count); ++e)
      for (std::size_t k = 0; k < static_cast<std::size_t>(hb.ndof); ++k) {
        const std::int32_t q = hb.eq[k * P + e];
        if (q >= neq_) row(q, [&](std::size_t r, double) { count[r] += 1.0; });
        else if (q >= 0) count[static_cast<std::size_t>(q)] += 1.0;
      }
  }
  std::vector<double> mass(static_cast<std::size_t>(nslots_), 0.0);
  for (std::size_t q = 0; q < c.lumped_mass.size() && q < mass.size(); ++q)
    mass[q] = count[q] > 0.0 ? c.lumped_mass[q] / count[q] : c.lumped_mass[q];
  for (Index s = neq_; s < nslots_; ++s) {
    double inverse = 0.0;
    row(s, [&](std::size_t r, double w) { inverse += mass[r] > 0.0 ? w * w / mass[r] : 0.0; });
    mass[static_cast<std::size_t>(s)] = inverse > 0.0 ? 1.0 / inverse : 0.0;
  }
  const Vec m = upload("assembled_mass", mass);
  for (auto& b : batches_) b->set_assembled_mass(m);
}

void InternalForce::expand_slots(const Vec& x) const {
  if (nslots_ <= neq_) return;
  const auto cs = con_start_;
  const auto ce = con_eq_;
  const auto cw = con_w_;
  const Index n = neq_;
  if (con_lanes_ > 1) {
    const int V = con_lanes_, R = rows_per_team(V);
    const Index rows = nslots_ - neq_;
    Kokkos::parallel_for(
        "constraint_expand_lanes", Kokkos::TeamPolicy<Space>((rows + R - 1) / R, R, V), KOKKOS_LAMBDA(const RowTeam& team) {
          Kokkos::parallel_for(Kokkos::TeamThreadRange(team, R), [&](const int r) {
            const Index k = team.league_rank() * R + r;
            if (k >= rows) return;
            const auto t0 = cs(k);
            double sum = 0.0;
            Kokkos::parallel_reduce(
                Kokkos::ThreadVectorRange(team, static_cast<int>(cs(k + 1) - t0)),
                [&](const int t, double& s) { s += cw(t0 + t) * x(ce(t0 + t)); }, sum);
            Kokkos::single(Kokkos::PerThread(team), [&]() { x(n + k) = sum; });
          });
        });
    return;
  }
  Kokkos::parallel_for(
      "constraint_expand", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, nslots_ - neq_),
      KOKKOS_LAMBDA(const Index k) {
        double sum = 0.0;
        for (auto t = cs(k); t < cs(k + 1); ++t) sum += cw(t) * x(ce(t));
        x(n + k) = sum;
      });
}

// The slots of two vectors in one launch (u and v before a force evaluation): the same sums in
// the same order as two expand_slots calls, so the same bits; one launch less per evaluation.
void InternalForce::expand_slots(const Vec& x, const Vec& y) const {
  if (nslots_ <= neq_) return;
  const auto cs = con_start_;
  const auto ce = con_eq_;
  const auto cw = con_w_;
  const Index n = neq_;
  if (con_lanes_ > 1) {
    const int V = con_lanes_, R = rows_per_team(V);
    const Index rows = nslots_ - neq_;
    Kokkos::parallel_for(
        "constraint_expand2_lanes", Kokkos::TeamPolicy<Space>((rows + R - 1) / R, R, V), KOKKOS_LAMBDA(const RowTeam& team) {
          Kokkos::parallel_for(Kokkos::TeamThreadRange(team, R), [&](const int r) {
            const Index k = team.league_rank() * R + r;
            if (k >= rows) return;
            const auto t0 = cs(k);
            const int len = static_cast<int>(cs(k + 1) - t0);
            double sx = 0.0, sy = 0.0;
            Kokkos::parallel_reduce(
                Kokkos::ThreadVectorRange(team, len), [&](const int t, double& s) { s += cw(t0 + t) * x(ce(t0 + t)); }, sx);
            Kokkos::parallel_reduce(
                Kokkos::ThreadVectorRange(team, len), [&](const int t, double& s) { s += cw(t0 + t) * y(ce(t0 + t)); }, sy);
            Kokkos::single(Kokkos::PerThread(team), [&]() {
              x(n + k) = sx;
              y(n + k) = sy;
            });
          });
        });
    return;
  }
  Kokkos::parallel_for(
      "constraint_expand2", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, nslots_ - neq_),
      KOKKOS_LAMBDA(const Index k) {
        double sx = 0.0, sy = 0.0;
        for (auto t = cs(k); t < cs(k + 1); ++t) {
          sx += cw(t) * x(ce(t));
          sy += cw(t) * y(ce(t));
        }
        x(n + k) = sx;
        y(n + k) = sy;
      });
}

void InternalForce::contract_slots(const Vec& y, bool squared) const {
  if (nslots_ <= neq_) return;
  const auto es = eq_start_;
  const auto sl = eq_slot_;
  const auto ew = eq_w_;
  const auto tg = eq_target_;
  if (eq_lanes_ > 1) {
    const int V = eq_lanes_, R = rows_per_team(V);
    const Index rows = static_cast<Index>(tg.extent(0));
    Kokkos::parallel_for(
        "constraint_contract_lanes", Kokkos::TeamPolicy<Space>((rows + R - 1) / R, R, V), KOKKOS_LAMBDA(const RowTeam& team) {
          Kokkos::parallel_for(Kokkos::TeamThreadRange(team, R), [&](const int r) {
            const Index i = team.league_rank() * R + r;
            if (i >= rows) return;
            const auto t0 = es(i);
            double sum = 0.0;
            Kokkos::parallel_reduce(
                Kokkos::ThreadVectorRange(team, static_cast<int>(es(i + 1) - t0)),
                [&](const int t, double& s) {
                  const double w = ew(t0 + t);
                  s += (squared ? w * w : w) * y(sl(t0 + t));
                },
                sum);
            Kokkos::single(Kokkos::PerThread(team), [&]() { y(tg(i)) += sum; });
          });
        });
    return;
  }
  Kokkos::parallel_for(
      "constraint_contract", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(tg.extent(0))),
      KOKKOS_LAMBDA(const Index i) {
        double sum = 0.0;
        for (auto t = es(i); t < es(i + 1); ++t) sum += (squared ? ew(t) * ew(t) : ew(t)) * y(sl(t));
        y(tg(i)) += sum;
      });
}

void InternalForce::copy_equations(const Vec& dst, const Vec& src) const {
  const std::pair<std::size_t, std::size_t> eqs{0, static_cast<std::size_t>(neq_)};
  Kokkos::deep_copy(Kokkos::subview(dst, eqs), Kokkos::subview(src, eqs));
}

void InternalForce::require_no_constraints(const char* what) const {
  if (nslots_ > neq_)
    throw io::UnsupportedComponent(std::string("unsupported component: ") + what +
                                   " with embedded nodes (exact constraints): explicit stages only so far "
                                   "(docs/design.md, \"Exact constraints u = T q\", step 2)");
}

void InternalForce::compute(const ForceSettings& settings) {
  for (auto& b : batches_) b->set_step(step);
  expand_slots(u, v);
  add_slot_offset(u);
  const ForceSettings s = resolve(settings);
  if (s.scatter == Scatter::Colored && !has_coloring_) {
    Kokkos::abort("InternalForce: colored scatter needs CompileOptions::build_coloring");
  }
  const Out out = s.scatter == Scatter::Gather ? Out::Slots
                  : s.scatter == Scatter::Atomic ? Out::Atomic
                                                 : Out::Plain;
  if (out != Out::Slots) Kokkos::deep_copy(f, 0.0);
  last_plastic_points_ = 0;
  for (auto& b : batches_)
    if (b->active) last_plastic_points_ += b->run(s, out, coords_, nnodes_, u, v, f, gather_.slots());
  if (out == Out::Slots) gather_.gather(f);
  if (nodal_damping_) {
    // The nodal masses' Rayleigh damping force alphaM M v, with the velocity the elements see
    // (OpenSees: Node::getUnbalancedLoadIncInertia).
    const Vec am = nodal_alpha_mass_, ff = f, vv = v;
    Kokkos::parallel_for(
        "nodal_damping_force", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(am.extent(0))),
        KOKKOS_LAMBDA(const Index q) { ff(q) += am(q) * vv(q); });
  }
  contract_slots(f);  // the constrained DOFs' forces onto their equations (embedded nodes)
  if (pml_static_force_.extent(0) > 0 && step.dynamic != 0) {
    const Vec held = pml_static_force_, ff = f;
    Kokkos::parallel_for(
        "pml_static_force", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, neq_),
        KOKKOS_LAMBDA(const Index q) { ff(q) += held(q); });
  }
}

bool InternalForce::begin_static_pml() {
  if (pml_stage_ == PmlStage::Dynamic) return false;
  pml_stage_ = PmlStage::Static;
  return true;
}

void InternalForce::begin_dynamic_pml(const ForceSettings& settings,
                                      const std::vector<std::vector<std::uint8_t>>& pml_elements) {
  const bool held = pml_stage_ == PmlStage::Static;
  pml_stage_ = PmlStage::Dynamic;
  if (!held) return;
  // The layer's own force at the end of the static stages: every other element's slots and the nodal masses' damping
  // left out (the next compute() fills the slots again).
  const StepContext saved = step;
  const bool nodal_damping = nodal_damping_;
  step = StepContext{saved.t, 0.0, 0};
  nodal_damping_ = false;
  Kokkos::deep_copy(gather_.slots(), 0.0);
  compute_subset(settings, add_element_subset(pml_elements));
  nodal_damping_ = nodal_damping;
  step = saved;
  pml_static_force_ = Vec("pml_static_force", static_cast<std::size_t>(neq_));
  copy_equations(pml_static_force_, f);
  for (std::size_t bi = 0; bi < batches_.size(); ++bi)
    if (!pml_elements[bi].empty() && batches_[bi]->active &&
        std::find(pml_elements[bi].begin(), pml_elements[bi].end(), std::uint8_t{1}) != pml_elements[bi].end())
      batches_[bi]->activate_from(u);
}

int InternalForce::add_element_subset(const std::vector<std::vector<std::uint8_t>>& member) {
  if (member.size() != batches_.size()) throw std::invalid_argument("add_element_subset: one flag list per batch");
  Subset sub;
  for (std::size_t bi = 0; bi < batches_.size(); ++bi) {
    std::vector<Index> list;
    for (std::size_t e = 0; e < member[bi].size(); ++e)
      if (member[bi][e]) list.push_back(static_cast<Index>(e));
    sub.count.push_back(static_cast<Index>(list.size()));
    sub.elements += static_cast<std::int64_t>(list.size());
    sub.lists.push_back(upload("subset_elements", list));
  }
  subsets_.push_back(std::move(sub));
  return static_cast<int>(subsets_.size()) - 1;
}

std::int64_t InternalForce::subset_elements(int subset) const {
  return subsets_[static_cast<std::size_t>(subset)].elements;
}

void InternalForce::compute_subset(const ForceSettings& settings, int subset) {
  for (auto& b : batches_) b->set_step(step);
  expand_slots(u, v);
  add_slot_offset(u);
  const ForceSettings s = resolve(settings);
  const Subset& sub = subsets_[static_cast<std::size_t>(subset)];
  for (std::size_t bi = 0; bi < batches_.size(); ++bi)
    if (batches_[bi]->active) batches_[bi]->run_list(s, coords_, nnodes_, u, v, gather_.slots(), sub.lists[bi], sub.count[bi]);
  gather_.gather(f);
  if (nodal_damping_) {
    const Vec am = nodal_alpha_mass_, ff = f, vv = v;
    Kokkos::parallel_for(
        "nodal_damping_force", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(am.extent(0))),
        KOKKOS_LAMBDA(const Index q) { ff(q) += am(q) * vv(q); });
  }
  contract_slots(f);
}

void InternalForce::drm_forces(int batch, const Kokkos::View<std::int32_t*, Space>& elems,
                               const Kokkos::View<std::uint32_t*, Space>& masks,
                               const Kokkos::View<std::int32_t*, Space>& node_slot, const Vec& du, const Vec& da,
                               const Vec& dv, bool damped, const Vec& sc, const Vec& st, const Vec& slots,
                               std::int64_t base) {
  batches_[static_cast<std::size_t>(batch)]->drm_forces(has_cache_, coords_, nnodes_, elems, masks, node_slot, du, da,
                                                        dv, damped, sc, st, slots, base);
}

bool InternalForce::drm_needs_state(int batch) const {
  return batches_[static_cast<std::size_t>(batch)]->drm_needs_state();
}

std::int64_t InternalForce::drm_state_doubles(int batch, Index n) const {
  return batches_[static_cast<std::size_t>(batch)]->drm_state_doubles(n);
}

bool InternalForce::has_split_material() const {
  for (const auto& b : batches_)
    if (b->split_material()) return true;
  return false;
}

// --- Matrix-free operator ---------------------------------------------------------------

namespace {

void add_nodal_mass(double c, const Vec& m, const Kokkos::View<const double*, Space>& x, const Vec& y,
                    bool diagonal) {
  if (c == 0.0) return;
  Kokkos::parallel_for(
      "operator_nodal_mass", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(m.extent(0))),
      KOKKOS_LAMBDA(const Index q) { y(q) += c * m(q) * (diagonal ? 1.0 : x(q)); });
}

}  // namespace

TangentSymmetry InternalForce::tangent_symmetry() const {
  TangentSymmetry t = wide_.symmetry;
  for (const auto& b : batches_) t = weakest(t, b->tangent_symmetry());
  return t;
}

bool InternalForce::constant_tangents() const {
  if (wide_.nonconstant) return false;
  for (const auto& b : batches_)
    if (!b->constant_tangent()) return false;
  return true;
}

int InternalForce::select_elements(const std::vector<io::Tag>& tags, bool missing_ok) {
  std::unordered_map<io::Tag, std::pair<std::size_t, Index>> where;
  for (std::size_t bi = 0; bi < batch_tags_.size(); ++bi)
    for (std::size_t e = 0; e < batch_tags_[bi].size(); ++e)
      if (batch_tags_[bi][e] >= 0) where[batch_tags_[bi][e]] = {bi, static_cast<Index>(e)};
  std::vector<std::vector<Index>> elems(batches_.size()), rows(batches_.size());
  for (std::size_t r = 0; r < tags.size(); ++r) {
    const auto it = where.find(tags[r]);
    if (it == where.end() && missing_ok) continue;  // another piece's element
    if (it == where.end()) throw io::ModelError("element output: element " + std::to_string(tags[r]) + " is not in the model");
    elems[it->second.first].push_back(it->second.second);
    rows[it->second.first].push_back(static_cast<Index>(r));
  }
  Selection s;
  for (std::size_t bi = 0; bi < batches_.size(); ++bi) {
    s.elems.push_back(upload("output_elements", elems[bi]));
    s.rows.push_back(upload("output_rows", rows[bi]));
    s.host_rows.insert(s.host_rows.end(), rows[bi].begin(), rows[bi].end());
  }
  selections_.push_back(std::move(s));
  return static_cast<int>(selections_.size()) - 1;
}

void InternalForce::element_output(int selection, int which, const Vec& out, std::int64_t offset) {
  for (auto& b : batches_) b->set_step(step);
  const auto& s = selections_.at(static_cast<std::size_t>(selection));
  for (std::size_t bi = 0; bi < batches_.size(); ++bi)
    batches_[bi]->element_output(which, s.elems[bi], s.rows[bi], out, offset, coords_, nnodes_, u);
}

io::Tag InternalForce::failed_element(bool committed) const {
  for (std::size_t i = 0; i < batches_.size(); ++i) {
    if (!batches_[i]->active || !batches_[i]->checks_convergence()) continue;
    const Index e = batches_[i]->first_failed(committed);
    if (e >= 0) return batch_tags_[i][static_cast<std::size_t>(e)];
  }
  return -1;
}

StrengthExcess InternalForce::strength_excess(std::int32_t material) const {
  StrengthExcess r;
  for (const auto& b : batches_) {
    if (!b->active) continue;
    const auto x = b->strength_excess(material);
    r.points += x.points;
    r.outside += x.outside;
    r.largest = std::max(r.largest, x.largest);
  }
  return r;
}

bool InternalForce::has_state() const {
  if (wide_.state) return true;
  for (const auto& b : batches_)
    if (b->has_state()) return true;
  return false;
}

bool InternalForce::state_is_linear() const {
  if (wide_.nonlinear_state) return false;
  for (const auto& b : batches_)
    if (b->has_state() && !b->state_is_linear()) return false;
  return true;
}

void InternalForce::commit_state() {
  for (auto& b : batches_)
    if (b->active) b->commit_state();
}

std::int64_t InternalForce::set_explicit_mass(bool lumped) {
  std::int64_t n = 0;
  for (auto& b : batches_) n += b->set_explicit_mass(lumped);
  Kokkos::fence();
  return n;
}

bool InternalForce::set_material_stage(std::int32_t material, int stage) {
  bool any = false;
  for (auto& b : batches_) any = b->set_material_stage(material, stage) || any;
  Kokkos::fence();
  return any;
}

OperatorSettings InternalForce::resolve(const OperatorSettings& s) const {
  OperatorSettings r = s;
  // The recomputed tangent would call the material without its history.
  if (r.tangent == TangentSource::Recomputed && has_state()) r.tangent = TangentSource::Stored;
  if (!has_cache_) r.geometry = Geometry::Recompute;
  if (r.geometry == Geometry::Auto) {  // the batches' choice, where they agree
    bool choices[2] = {false, false};
    for (const auto& b : batches_) {
      const Geometry g = b->operator_geometry(r.geometry);
      if (g != Geometry::Auto) choices[g == Geometry::Cached] = true;
    }
    if (choices[0] != choices[1]) r.geometry = choices[1] ? Geometry::Cached : Geometry::Recompute;
  }
  if (r.tangent == TangentSource::Auto) r.tangent = constant_tangents() ? TangentSource::Constant : TangentSource::Stored;
  if (r.tangent == TangentSource::Constant && !constant_tangents()) r.tangent = TangentSource::Stored;
  return r;
}

void InternalForce::enable_stored_tangents() {
  for (auto& b : batches_) stored_bytes_ += b->enable_stored_tangents();
  stored_ = true;
}

void InternalForce::store_tangents(const Vec& u_at, const OperatorSettings& settings) {
  if (nslots_ > neq_ && static_cast<Index>(u_at.extent(0)) < nslots_) {
    copy_equations(ux_, u_at);
    expand_slots(ux_);
    add_slot_offset(ux_);
    store_tangents(ux_, settings);
    return;
  }
  for (auto& b : batches_) b->set_step(step);
  const OperatorSettings s = resolve(settings);
  if (!has_stored_tangents()) Kokkos::abort("InternalForce::store_tangents: call enable_stored_tangents() first");
  for (auto& b : batches_)
    if (b->active) b->store_tangents(s, coords_, nnodes_, u_at);
}

void InternalForce::apply_operator(const OperatorCoefficients& k, const OperatorSettings& settings, const Vec& u_at,
                                   const Kokkos::View<const double*, Space>& x, const Vec& y) {
  if (nslots_ > neq_ && static_cast<Index>(x.extent(0)) < nslots_) {
    // Embedded nodes: the solver's vectors are equation-long; expand into the slots, apply,
    // contract (docs/design.md, "Exact constraints u = T q").
    copy_equations(ux_, u_at);
    expand_slots(ux_);
    add_slot_offset(ux_);
    copy_equations(xx_, Vec(const_cast<double*>(x.data()), x.extent(0)));
    expand_slots(xx_);
    apply_operator(k, settings, ux_, xx_, yy_);
    contract_slots(yy_);
    copy_equations(y, yy_);
    return;
  }
  for (auto& b : batches_) b->set_step(step);
  const OperatorSettings s = resolve(settings);
  if (s.tangent == TangentSource::Stored && !has_stored_tangents())
    Kokkos::abort("InternalForce: stored tangents requested without enable_stored_tangents()");
  if (s.scatter == Scatter::Colored && !has_coloring_)
    Kokkos::abort("InternalForce: colored scatter needs CompileOptions::build_coloring");
  const Out out = s.scatter == Scatter::Gather ? Out::Slots : s.scatter == Scatter::Atomic ? Out::Atomic : Out::Plain;
  if (out != Out::Slots) Kokkos::deep_copy(y, 0.0);
  // The kernels read x through a non-const view type; they never write it.
  const Vec xv(const_cast<double*>(x.data()), x.extent(0));
  for (auto& b : batches_)
    if (b->active) b->run_operator(s, false, k, out, coords_, nnodes_, u_at, xv, y, gather_.slots(), -1);
  if (out == Out::Slots) gather_.gather(y);
  add_nodal_mass(k.mass, nodal_mass_, x, y, false);
  if (nodal_damping_) add_nodal_mass(k.damping, nodal_alpha_mass_, x, y, false);
  add_identity(x, y);  // staged construction: inactive equations are identity rows
}

void InternalForce::operator_diagonal(const OperatorCoefficients& k, const OperatorSettings& settings,
                                      const Vec& u_at, const Vec& d) {
  if (nslots_ > neq_ && static_cast<Index>(d.extent(0)) < nslots_) {
    // Embedded nodes: the slots' diagonal entries onto their equations with the squared weights
    // (the diagonal of T^T A T without the cross terms: a Jacobi preconditioner's diagonal).
    copy_equations(ux_, u_at);
    expand_slots(ux_);
    add_slot_offset(ux_);
    operator_diagonal(k, settings, ux_, yy_);
    contract_slots(yy_, true);
    copy_equations(d, yy_);
    return;
  }
  for (auto& b : batches_) b->set_step(step);
  const OperatorSettings s = resolve(settings);
  if (s.tangent == TangentSource::Stored && !has_stored_tangents())
    Kokkos::abort("InternalForce: stored tangents requested without enable_stored_tangents()");
  if (s.scatter == Scatter::Colored && !has_coloring_)
    Kokkos::abort("InternalForce: colored scatter needs CompileOptions::build_coloring");
  const Out out = s.scatter == Scatter::Gather ? Out::Slots : s.scatter == Scatter::Atomic ? Out::Atomic : Out::Plain;
  if (out != Out::Slots) Kokkos::deep_copy(d, 0.0);
  for (auto& b : batches_)
    if (b->active) b->run_operator(s, true, k, out, coords_, nnodes_, u_at, d, d, gather_.slots(), -1);
  if (out == Out::Slots) gather_.gather(d);
  add_nodal_mass(k.mass, nodal_mass_, d, d, true);
  if (nodal_damping_) add_nodal_mass(k.damping, nodal_alpha_mass_, d, d, true);
  if (eq_inactive_.extent(0) > 0) {
    const auto off = eq_inactive_;
    Kokkos::parallel_for(
        "diagonal_inactive", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(off.extent(0))),
        KOKKOS_LAMBDA(const Index q) {
          if (off(q)) d(q) += 1.0;
        });
  }
}

void InternalForce::mass_times_ground(int direction, const OperatorSettings& settings, const Vec& u_at,
                                      const Vec& y) {
  if (nslots_ > neq_ && static_cast<Index>(y.extent(0)) < nslots_) {
    copy_equations(ux_, u_at);
    expand_slots(ux_);
    add_slot_offset(ux_);
    mass_times_ground(direction, settings, ux_, yy_);
    contract_slots(yy_);
    copy_equations(y, yy_);
    return;
  }
  for (auto& b : batches_) b->set_step(step);
  const OperatorSettings s = resolve(settings);
  const Out out = s.scatter == Scatter::Gather ? Out::Slots : s.scatter == Scatter::Atomic ? Out::Atomic : Out::Plain;
  if (s.scatter == Scatter::Colored && !has_coloring_)
    Kokkos::abort("InternalForce: colored scatter needs CompileOptions::build_coloring");
  if (out != Out::Slots) Kokkos::deep_copy(y, 0.0);
  const OperatorCoefficients m{0.0, 0.0, 1.0};
  for (auto& b : batches_)
    if (b->active) b->run_operator(s, false, m, out, coords_, nnodes_, u_at, y, y, gather_.slots(), direction);
  if (out == Out::Slots) gather_.gather(y);
  // Nodal masses: the free DOFs in this direction (a fixed node's mass carries no load).
  const Vec nm = nodal_mass_;
  const auto dof = eq_dof_;
  Kokkos::parallel_for(
      "ground_nodal_mass", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(nm.extent(0))),
      KOKKOS_LAMBDA(const Index q) { if (dof(q) == direction) y(q) += nm(q); });
}

}  // namespace femorax::exec
