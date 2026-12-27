#pragma once

// Composable element kernels: one template per thread layout, generic over the element
// type (any registered element), the geometry mode (template bool) and the output mode
// (exec/assembly.hpp). A new element gets every variant without new kernel code; the team
// layout needs the PointwiseElement interface and the same DOF count at every node.
//
// Included only by exec .cpp files (it contains device lambdas).

#include <unordered_map>
#include <Kokkos_Core.hpp>

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "exec/inner_kokkos.hpp"
#include "exec/assembly.hpp"
#include "exec/layout.hpp"
#include "physics/common/element_term.hpp"
#include "physics/common/inner.hpp"
#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/explicit_stability.hpp"
#include "physics/operators/element_operator.hpp"

namespace femorax::exec::kernels {

using Index = std::int32_t;

template <class Elem>
struct DevParams {
  typename Elem::Params p;
  Rayleigh damp;
};

// The stored geometry of a batch's elements (docs/design.md, "Geometry cache"), one row of values per distinct shape or,
// without repeated shapes, per element. Rows lie in the order of layout.hpp.
struct StoredGeometry {
  Vec points;     // per Gauss point: NGEOM values
  Vec constants;  // element constants (ElementTermElement): NCONST values; or precomputed operators (PrecomputedElement)
  Kokkos::View<Index*, Space> shape;  // each element's row; empty: its own
  Index rows = 0;
  KOKKOS_INLINE_FUNCTION Index row(Index e) const { return shape.extent(0) > 0 ? shape(e) : e; }
  bool shared() const { return shape.extent(0) > 0; }
};

// Device data of one batch. Plain structs (not class members): nvcc does not allow private
// types in device lambdas.
template <class Elem>
struct DevBatch {
  Index count = 0, padded = 0;
  Kokkos::View<Index*, Space> node, eq, param, color_elements;
  std::vector<Index> color_start;  // host: launch bounds per color
  // Equation space: each equation's share of the nodal masses (compile::Compiled::
  // nodal_mass_share), read by the stable step of elements with NODAL_MASS_IN_STEP; for elements
  // with ASSEMBLED_MASS_IN_STEP each equation's assembled lumped mass.
  Vec nodal_share;
  Kokkos::View<DevParams<Elem>*, Space> params;
  // Geometry cache and element constants; without them the kernels recompute both.
  StoredGeometry geometry;
  // History state, two buffers (committed and trial) of point_state_size<Elem>() values per
  // Gauss point (the material's NSTATE unless the element declares POINT_STATE). state[current] is committed;
  // commit swaps the roles (the update writes every trial value). Empty for materials
  // without state.
  Vec state[2];
  int current = 0;
  bool by_point = false;  // the buffers' order (state_of)
  bool stiffness_damping = false;  // a parameter set has a stiffness-proportional damping factor
  bool lanes_pay = true;           // no parameter set's section says otherwise (LayeredShellSection::lanes_pay)
  // Staged construction (docs/design.md, "Activation and deactivation"): a batch activated after the start reads its
  // displacements relative to those at its activation, NDOF values an element; empty otherwise.
  Vec u_ref;
  // Slot of element e's k-th value: slot_offset + value_at(NDOF, k, e, padded).
  std::int64_t slot_offset = 0;
  // The step of the next force evaluation or state determination (set by InternalForce
  // before each launch): what every material update in the kernels receives.
  StepContext step{};
};

// The element's damping for a launch: its region's Rayleigh factors and the launch's step.
KOKKOS_INLINE_FUNCTION Rayleigh with_step(const Rayleigh& d, const StepContext& step) {
  Rayleigh r = d;
  r.step = step;
  return r;
}

// The kernels that work on what a layered shell keeps leave the stiffness-proportional damping out: its code took more than
// half of the thread's stack and, H200, half of the time of 64,000 elastic steel quads (133 -> 64 us). A batch that has it, in
// implicit stages (explicit ones refuse it on members and shells), runs the kernel that forms the operators itself
// (TypedBatch::keeps).
template <class Elem>
inline constexpr bool kMassDampingOnly = PrecomputedElement<Elem> && requires { requires Elem::LANE_PARALLEL; };
template <class Elem>
KOKKOS_INLINE_FUNCTION auto kept_damping(const Rayleigh& d, const StepContext& step) {
  if constexpr (kMassDampingOnly<Elem>) return MassDamping{d.alphaM, step};
  else return with_step(d, step);
}

// Whether the element has an element-level stiffness term (physics/contracts.hpp).
template <class Elem>
inline constexpr bool kHasTerm = ElementTermElement<Elem>;

// Team-layout scratch per element, in doubles: coordinates, u, v, per (point, node) the
// three contributions (internal, body, damping) per node DOF, the element force, and for
// elements with an element-level term its initial internal and damping force (R0).
template <class Elem>
struct TeamScratch {
  static constexpr int NDFN = Elem::NODE_NDF[0];
  static constexpr int X = Elem::NNODE * Elem::NDM;
  static constexpr int U = X, V = U + Elem::NDOF, C = V + Elem::NDOF;
  static constexpr int CONTRIB = Elem::NGP * Elem::NNODE * 3 * NDFN;
  static constexpr int FE = C + CONTRIB;
  static constexpr int R0 = FE + Elem::NDOF;
  static constexpr int PER_ELEMENT = R0 + (kHasTerm<Elem> ? 2 * Elem::NDOF : 0);
};

// Element e's points in the geometry cache.
template <class Elem>
KOKKOS_INLINE_FUNCTION PointArray<const double> cache_of(const StoredGeometry& g, Index e) {
  return element_points<Elem::NGP, Elem::NGEOM>(static_cast<const double*>(g.points.data()), g.row(e), g.rows);
}

template <class Elem>
inline constexpr int kPointState = point_state_size<Elem>();

// Element e's points in a state buffer. Two orders (memory contract, rule 1: the launch layer picks the strides, physics code
// is the same):
// - the order of layout.hpp: neighbouring threads, one per element or point, read neighbouring memory;
// - by_point, on devices, for elements whose sections run their fibers or layers on vector lanes (LANE_PARALLEL): each
//   point's state in one piece, value[(e * NGP + gp) * POINT_STATE + k]: a team works on one element, and its lanes then
//   read neighbouring fibers' state (in the other order every value of every fiber has a cache line of its own).
// A batch's buffers have the order of its force kernel's layout (DevBatch::by_point, order_state), so that kernel passes a
// constant. H200, 64,000 shells of 8 yielding steel layers, a thread each: by point 1,941 us (quads) and, 128,000 triangles,
// 840 us; in the other order 1,278 and 327. On CPU backends (one thread per element, no lanes) by point was faster for some
// fiber sections and slower for others (72 Grace threads, 8,000 displacement beams: 32 fibers 357 -> 154 us, 100 fibers
// 856 -> 1,290 us; force beams and 1,000 beams within 10 %): they have the first order only.
template <class Elem>
inline constexpr bool kTwoOrders = kDeviceSpace && kPointState<Elem> > 0 && requires { requires Elem::LANE_PARALLEL; };

template <class Elem>
KOKKOS_INLINE_FUNCTION PointArray<double> state_of(const Vec& s, Index e, Index padded, bool by_point) {
  if constexpr (kTwoOrders<Elem>) {
    constexpr int ps = kPointState<Elem>;
    if (by_point) return {s.data() + static_cast<std::ptrdiff_t>(e) * Elem::NGP * ps, 1, ps};
  }
  (void)by_point;
  return element_points<Elem::NGP, kPointState<Elem>>(s.data(), e, padded);
}

// The doubles an element keeps in StoredGeometry::constants.
template <class Elem>
inline constexpr int kConstants = [] {
  if constexpr (PrecomputedElement<Elem>) return Elem::NPRECOMPUTED;
  else if constexpr (kHasTerm<Elem>) return Elem::NCONST;
  else return 0;
}();
// Row r of the constants. On devices a layered shell's lie in one piece: where shells share a row, a warp's threads read it
// from 1 cache line for 16 values, not from 16 (H200, 64,000 elastic steel quads 247 -> 133 us). Where every shell has a shape
// of its own that order is no loss for quads (481 -> 371) and costs triangles 16 % (199 -> 232, 128,000 of them). A choice at
// run time costs more than it gains.
template <class Elem>
KOKKOS_INLINE_FUNCTION Strided<double> constants_row(const StoredGeometry& g, Index r) {
  if constexpr (kDeviceSpace && kMassDampingOnly<Elem>)
    return {g.constants.data() + static_cast<std::ptrdiff_t>(r) * kConstants<Elem>, 1};
  else
    return element_values<kConstants<Elem>>(g.constants.data(), r, g.rows);
}
template <class Elem>
KOKKOS_INLINE_FUNCTION Strided<const double> constants_of(const StoredGeometry& g, Index e) {
  return constants_row<Elem>(g, g.row(e));
}

// The element's cached geometry source: the geometry cache and the element constants.
template <class Elem>
KOKKOS_INLINE_FUNCTION typename Elem::CachedGeometry cached_geometry(const StoredGeometry& g, Index e) {
  const Index row = g.row(e);
  return Elem::cached_geometry(
      element_points<Elem::NGP, Elem::NGEOM>(static_cast<const double*>(g.points.data()), row, g.rows),
      element_values<kConstants<Elem>>(static_cast<const double*>(g.constants.data()), row, g.rows));
}

// K_el's initial internal and damping force of one element (element_term_force_node at
// every node) into r0[0..NDOF) and r0[NDOF..2 NDOF). Nothing for elements without a term.
template <class Elem, class Geometry>
KOKKOS_INLINE_FUNCTION void element_term_initial(const DevParams<Elem>& pr, const Geometry& geo,
                                                 const double* ue, const double* ve, double* r0) {
  if constexpr (kHasTerm<Elem>) {
    const Strided<const double> c = geo.constants();
    double zu[Elem::NTERM], zv[Elem::NTERM];
    element_term_force_reduce<Elem>(pr.p, pr.damp, c, ue, ve, zu, zv);
    for (int j = 0; j < Elem::NNODE; ++j)
      element_term_force_node<Elem>(pr.p, pr.damp, c, zu, zv, j, r0 + 3 * j, r0 + Elem::NDOF + 3 * j);
  } else {
    (void)pr;
    (void)geo;
    (void)ue;
    (void)ve;
    (void)r0;
  }
}

// The stored geometry on the device, one row after the other, each from the element elements(row) (empty: the row itself),
// by the functions the kernels recompute it with: the geometry cache, the element constants or the precomputed operators.
template <class Elem>
KOKKOS_INLINE_FUNCTION void store_geometry(const DevParams<Elem>& pr, const double (*xe)[Elem::NDM], PointArray<double> points,
                                           Strided<double> constants) {
  if constexpr (PrecomputedElement<Elem>) {
    Elem::precompute(pr.p, xe, constants);
  } else if constexpr (Elem::GEOMETRY_CACHEABLE) {
    double xl[Elem::NDM][Elem::NNODE];
    Elem::local_coords(xe, xl);
    for (int gp = 0; gp < Elem::NGP; ++gp) Elem::point_store_geometry(xl, gp, points.point(gp));
    if constexpr (kHasTerm<Elem>) Elem::element_constants(pr.p, xl, constants);
  }
  (void)pr, (void)xe, (void)points, (void)constants;
}
template <class Elem>
inline constexpr int kGeometry = [] {
  if constexpr (PrecomputedElement<Elem>) return 0;
  else if constexpr (Elem::GEOMETRY_CACHEABLE) return Elem::NGEOM;
  else return 0;
}();
template <class Elem>
void fill_geometry(const DevBatch<Elem>& b, const Vec& coords, Index N, const Kokkos::View<Index*, Space>& elements) {
  const auto node = b.node, param = b.param;
  const auto params = b.params;
  const auto g = b.geometry;
  const Index P = b.padded;
  const bool listed = elements.extent(0) > 0;
  Kokkos::parallel_for(
      "element_geometry", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, listed ? g.rows : b.count),
      KOKKOS_LAMBDA(const Index row) {
        const Index e = listed ? elements(row) : row;
        double xe[Elem::NNODE][Elem::NDM];
        for (int a = 0; a < Elem::NNODE; ++a) {
          const Index n = node(value_at(Elem::NNODE, a, e, P));
          for (int d = 0; d < Elem::NDM; ++d) xe[a][d] = coords(d * N + n);
        }
        store_geometry<Elem>(params(param(e)), xe, element_points<Elem::NGP, kGeometry<Elem>>(g.points.data(), row, g.rows),
                             constants_row<Elem>(g, row));
      });
}

// At least so many elements a shape: the stored geometry then stays in the caches.
inline constexpr Index kFewShapes = 16;

// Value i of a row: the Gauss points' values, then the element constants.
template <class Elem>
KOKKOS_INLINE_FUNCTION double& stored_value(const StoredGeometry& g, Index row, int i) {
  constexpr int NG = kGeometry<Elem>;
  if (i < NG * Elem::NGP) return element_points<Elem::NGP, NG>(g.points.data(), row, g.rows).point(i / NG)[i % NG];
  return constants_row<Elem>(g, row)[i - NG * Elem::NGP];
}

// Hosts: b.geometry, filled with a row per element, cut to its different rows when they are few. Elements share a row
// only where all its values are equal, so every element keeps the bits of its own geometry, which are OpenSees'; a mesh
// with exact coordinates (whole and half metres) has few different rows, one of 0.3 m bricks often has not.
template <class Elem>
void share_equal_rows(DevBatch<Elem>& b) {
  constexpr int NV = kGeometry<Elem> * Elem::NGP + kConstants<Elem>;
  const StoredGeometry own = b.geometry;
  const Index count = b.count;
  const Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>> all(0, count);
  Kokkos::View<std::uint64_t*, Space> hash("row_hash", count);
  Kokkos::parallel_for("row_hash", all, KOKKOS_LAMBDA(const Index e) {
    std::uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < NV; ++i) {
      h = (h ^ Kokkos::bit_cast<std::uint64_t>(stored_value<Elem>(own, e, i))) * 0x9E3779B97F4A7C15ull;
      h ^= h >> 32;
    }
    hash(e) = h;
  });
  Kokkos::View<Index*, Space> row("batch_shape", b.padded);
  std::unordered_map<std::uint64_t, Index> row_of;
  std::vector<Index> first;
  for (Index e = 0; e < count; ++e) {
    const auto [it, fresh] = row_of.emplace(hash(e), static_cast<Index>(first.size()));
    row(e) = it->second;
    if (!fresh) continue;
    first.push_back(e);
    if (static_cast<std::int64_t>(first.size()) * kFewShapes > count) return;
  }
  StoredGeometry g;
  g.rows = static_cast<Index>(first.size()) | 1;  // odd, as the batches' own (compile/batches.cpp)
  g.shape = row;
  g.points = Vec("batch_geometry", static_cast<std::size_t>(kGeometry<Elem>) * Elem::NGP * g.rows);
  g.constants = Vec("batch_element_constants", static_cast<std::size_t>(kConstants<Elem>) * g.rows);
  for (std::size_t r = 0; r < first.size(); ++r)
    for (int i = 0; i < NV; ++i) stored_value<Elem>(g, static_cast<Index>(r), i) = stored_value<Elem>(own, first[r], i);
  // Two different rows with one hash: never seen, and then nothing is shared.
  std::int64_t different = 0;
  Kokkos::parallel_reduce("row_check", all, KOKKOS_LAMBDA(const Index e, std::int64_t& n) {
    for (int i = 0; i < NV; ++i)
      n += Kokkos::bit_cast<std::uint64_t>(stored_value<Elem>(g, row(e), i)) != Kokkos::bit_cast<std::uint64_t>(stored_value<Elem>(own, e, i));
  }, different);
  if (different == 0) b.geometry = g;
}

// Whether the kernels that apply what the batch keeps are instantiations of their own, which read no coordinates (and, in
// the operator, no u): the shells' (H200, 64,000 quads: the force 34.9 -> 30.9 us; 128,000 triangles: an operator application
// 80 -> 65 us). The PML's kernels look at run time whether the batch keeps its operators: a kernel of its own does less and
// yet takes longer there (8,000 elements: 150 -> 188 us).
template <class Elem>
inline constexpr bool kKeptKernels = PrecomputedElement<Elem> && operator_per_shape<Elem>();

// The force of one element without what kKeptKernels and the geometry cache give. A function, not code inside the kernel
// lambda: nvcc cannot capture inside if constexpr.
template <class Elem>
KOKKOS_INLINE_FUNCTION void flat_force(const DevParams<Elem>& pr, const StepContext& step, const StoredGeometry& geo, Index e,
                                       const double (*xe)[Elem::NDM], const double* ue, const double* ve,
                                       PointArray<const double> sc, PointArray<double> st, double* fe) {
  if constexpr (PrecomputedElement<Elem> && !kKeptKernels<Elem>) {
    if (geo.constants.extent(0) > 0) {
      Elem::template compute_pre<false>(pr.p, with_step(pr.damp, step), constants_of<Elem>(geo, e), xe, ue, ve, sc, st,
                                        fe, nullptr);
      return;
    }
  }
  (void)geo, (void)e;
  Elem::template compute<false>(pr.p, with_step(pr.damp, step), xe, ue, ve, sc, st, fe, nullptr);
}

// An element whose operator applies only the stiffnesses store_tangent_pre kept (shells whose section has a history).
template <class Elem>
inline constexpr bool kStoredOperator = requires { requires Elem::OPERATOR_IS_STORED; };

// The element's own operator (or its diagonal); Kept: with the operators the batch keeps (kKeptKernels; ue, xel unused).
template <class Elem, bool Kept>
KOKKOS_INLINE_FUNCTION void own_operator(const DevParams<Elem>& pr, const StepContext& step,
                                         const OperatorCoefficients& k, const StoredGeometry& geo, Index e,
                                         const double (*xel)[Elem::NDM], const double* ue, const double* xv,
                                         PointArray<const double> sc, PointArray<double> st, bool diagonal,
                                         double* ye) {
  if constexpr (kStoredOperator<Elem>) {  // never reached: its batch applies the stored form (run_operator)
    (void)pr, (void)step, (void)k, (void)geo, (void)e, (void)xel, (void)ue, (void)xv, (void)sc, (void)st, (void)diagonal, (void)ye;
    return;
  } else if constexpr (PrecomputedElement<Elem>) {
    if (Kept || (!kKeptKernels<Elem> && geo.constants.extent(0) > 0)) {
      Elem::operator_apply_pre(pr.p, with_step(pr.damp, step), k, constants_of<Elem>(geo, e), xv, diagonal, ye);
      return;
    }
  }
  (void)geo, (void)e;
  if constexpr (!Kept && !kStoredOperator<Elem>) Elem::operator_apply(pr.p, with_step(pr.damp, step), k, xel, ue, xv, sc, st, diagonal, ye);
}

// The force of one element from what its batch keeps: compute_with on the cached geometry, or compute_pre with its
// precomputed operators (kKeptKernels). A function, not code inside the kernel lambda: nvcc cannot capture
// inside if constexpr. Elements that keep neither (beams) never take this path; this keeps the lambda compilable for them.
template <class Elem>
KOKKOS_INLINE_FUNCTION void flat_cached_force(const DevParams<Elem>& pr, const StepContext& step,
                                              const StoredGeometry& geo, Index e, const double* ue, const double* ve,
                                              PointArray<const double> sc, PointArray<double> st, double* fe) {
  if constexpr (Elem::GEOMETRY_CACHEABLE) {
    typename Elem::Work work;
    Elem::template compute_with<false>(SerialInner{}, cached_geometry<Elem>(geo, e), pr.p,
                                       with_step(pr.damp, step), ue, ve, sc, st, fe, nullptr, work);
  } else if constexpr (kKeptKernels<Elem>) {
    Elem::template compute_pre<false>(pr.p, kept_damping<Elem>(pr.damp, step), constants_of<Elem>(geo, e), nullptr, ue, ve, sc, st,
                                      fe, nullptr);
  } else {
    (void)pr, (void)step, (void)geo, (void)e, (void)ue, (void)ve, (void)sc, (void)st;
    for (int k = 0; k < Elem::NDOF; ++k) fe[k] = 0.0;
  }
}

// One thread per element. Cached: from the cached geometry or the kept operators (kKeptKernels), without the coordinates.
template <class Elem, bool Cached>
void launch_flat(const DevBatch<Elem>& b, const Vec& coords, Index N, const Vec& u, const Vec& v,
                 const Vec& f, const Vec& slots, Out out, Index begin, Index end, bool by_color) {
  constexpr int NNODE = Elem::NNODE, NDOF = Elem::NDOF, NDM = Elem::NDM;
  const auto node = b.node, eq = b.eq, param = b.param, colors = b.color_elements;
  const Vec uref = b.u_ref;  // staged construction: the displacement at activation (empty: none)
  const bool has_uref = uref.extent(0) > 0;
  const auto params = b.params;
  const auto geo = b.geometry;
  const auto sc = b.state[b.current], st = b.state[1 - b.current];
  const Index P = b.padded;
  const std::int64_t base = b.slot_offset;
  const StepContext step = b.step;
  Kokkos::parallel_for(
      "element_force_flat", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(begin, end),
      KOKKOS_LAMBDA(const Index i) {
        const Index e = by_color ? colors(i) : i;
        double ue[NDOF], ve[NDOF], fe[NDOF];
        for (int k = 0; k < NDOF; ++k) {
          const Index q = eq(value_at(Elem::NDOF, k, e, P));
          ue[k] = (q >= 0 ? u(q) : 0.0) - (has_uref ? uref(value_at(Elem::NDOF, k, e, P)) : 0.0);
          ve[k] = q >= 0 ? v(q) : 0.0;
        }
        const DevParams<Elem>& pr = params(param(e));
        if (Cached) {  // a constant (template argument); nvcc cannot capture inside if constexpr
          flat_cached_force<Elem>(pr, step, geo, e, ue, ve, state_of<Elem>(sc, e, P, false), state_of<Elem>(st, e, P, false), fe);
        } else {
          double xe[NNODE][NDM];
          for (int a = 0; a < NNODE; ++a) {
            const Index n = node(value_at(Elem::NNODE, a, e, P));
            for (int d = 0; d < NDM; ++d) xe[a][d] = coords(d * N + n);
          }
          flat_force<Elem>(pr, step, geo, e, xe, ue, ve, state_of<Elem>(sc, e, P, false), state_of<Elem>(st, e, P, false), fe);
        }
        for (int k = 0; k < NDOF; ++k)
          emit(out, f, slots, base + value_at<std::int64_t>(Elem::NDOF, k, e, P), eq(value_at(Elem::NDOF, k, e, P)), fe[k]);
      });
}

// The force of one element with the lanes of launch_lanes; a precomputed element's from the operators its batch keeps.
template <class Elem, class Inner>
KOKKOS_INLINE_FUNCTION void lanes_force(const Inner& ctx, double* work, const DevParams<Elem>& pr, const StepContext& step,
                                        const StoredGeometry& geo, Index e, const double (*xe)[Elem::NDM], const double* ue,
                                        const double* ve, PointArray<const double> sc, PointArray<double> st, double* fe) {
  if constexpr (PrecomputedElement<Elem>) {
    Elem::template compute_lanes<false>(ctx, work, pr.p, kept_damping<Elem>(pr.damp, step), constants_of<Elem>(geo, e), ue, ve, sc, st, fe,
                                        nullptr);
    (void)xe;
  } else {
    Elem::template compute_lanes<false>(ctx, work, pr.p, with_step(pr.damp, step), xe, ue, ve, sc, st, fe, nullptr);
    (void)geo, (void)e;
  }
}

// One team per element, its vector lanes sharing the work inside the element's sections (the
// fibers of a fiber section; docs/design.md, "Fiber sections": the layout for GPUs when a model has
// few beams, which one thread per element would leave most of the device idle). The element's
// compute_lanes runs on every lane (private locals, the same values); the sections' inner loops
// split across the lanes with their work memory and the reductions' terms in team scratch; one
// lane emits. The same bits as launch_flat for every number of lanes.
template <class Elem>
void launch_lanes(const DevBatch<Elem>& b, const Vec& coords, Index N, const Vec& u, const Vec& v, const Vec& f,
                  const Vec& slots, Out out, Index begin, Index end, bool by_color, int lanes) {
  constexpr int NNODE = Elem::NNODE, NDOF = Elem::NDOF, NDM = Elem::NDM;
  constexpr int NWORK = Elem::NWORK, NRED = 1;  // the section's sums use its work memory
  using Policy = Kokkos::TeamPolicy<Space>;
  using Member = Policy::member_type;
  using Scratch = Kokkos::View<double*, Space::scratch_memory_space, Kokkos::MemoryUnmanaged>;
  const Index n = end - begin;
  if (n <= 0) return;
  const auto node = b.node, eq = b.eq, param = b.param, colors = b.color_elements;
  const Vec uref = b.u_ref;  // staged construction: the displacement at activation (empty: none)
  const bool has_uref = uref.extent(0) > 0;
  const auto params = b.params;
  const auto sc = b.state[b.current], st = b.state[1 - b.current];
  const Index P = b.padded;
  const std::int64_t base = b.slot_offset;
  const StepContext step = b.step;
  const auto geo = b.geometry;
  const int vl = std::max(1, std::min(lanes, Policy::vector_length_max()));
  Policy policy(n, 1, vl);
  policy.set_scratch_size(0, Kokkos::PerTeam(static_cast<std::size_t>(NWORK + NRED) * sizeof(double)));
  Kokkos::parallel_for(
      "element_force_lanes", policy, KOKKOS_LAMBDA(const Member& m) {
        const Index i = begin + m.league_rank();
        const Index e = by_color ? colors(i) : i;
        Scratch buf(m.team_scratch(0), NWORK + NRED);
        const VectorLanes<Member> ctx{m, buf.data() + NWORK, NRED};
        double ue[NDOF], ve[NDOF], fe[NDOF], xe[NNODE][NDM];
        for (int k = 0; k < NDOF; ++k) {
          const Index q = eq(value_at(Elem::NDOF, k, e, P));
          ue[k] = (q >= 0 ? u(q) : 0.0) - (has_uref ? uref(value_at(Elem::NDOF, k, e, P)) : 0.0);
          ve[k] = q >= 0 ? v(q) : 0.0;
        }
        if (!PrecomputedElement<Elem>)
          for (int a = 0; a < NNODE; ++a) {
            const Index nd = node(value_at(Elem::NNODE, a, e, P));
            for (int d = 0; d < NDM; ++d) xe[a][d] = coords(d * N + nd);
          }
        lanes_force<Elem>(ctx, buf.data(), params(param(e)), step, geo, e, xe, ue, ve, state_of<Elem>(sc, e, P, true),
                          state_of<Elem>(st, e, P, true), fe);
        Kokkos::single(Kokkos::PerThread(m), [&]() {
          for (int k = 0; k < NDOF; ++k)
            emit(out, f, slots, base + value_at<std::int64_t>(Elem::NDOF, k, e, P), eq(value_at(Elem::NDOF, k, e, P)), fe[k]);
        });
      });
}

// The stored form of an element's own operator (Elem::NTANGENT, operator_apply_stored); false
// for elements without one. Kept: with the operators the batch keeps (a precomputed element forms them otherwise).
template <class Elem, bool Kept>
KOKKOS_INLINE_FUNCTION bool element_operator_stored(const DevParams<Elem>& pr, const StepContext& step,
                                                    const OperatorCoefficients& k, const StoredGeometry& geo,
                                                    const double (*xel)[Elem::NDM], const Vec& stored, Index e,
                                                    Index P, const double* xv, bool diagonal, double* ye) {
  if constexpr (requires { Elem::NTANGENT; } && PrecomputedElement<Elem>) {
    const auto apply = [&](Strided<const double> pre) {
      Elem::operator_apply_stored_pre(pr.p, with_step(pr.damp, step), k, pre, element_values<Elem::NTANGENT>(stored.data(), e, P),
                                      xv, diagonal, ye);
    };
    if constexpr (Kept) {
      apply(constants_of<Elem>(geo, e));
    } else {
      double pre[Elem::NPRECOMPUTED];
      Elem::precompute(pr.p, xel, Strided<double>{pre, 1});
      apply(Strided<const double>{pre, 1});
    }
    return true;
  } else if constexpr (requires { Elem::NTANGENT; }) {
    (void)geo;
    Elem::operator_apply_stored(pr.p, with_step(pr.damp, step), k, xel,
                                element_values<Elem::NTANGENT>(stored.data(), e, P), xv, diagonal, ye);
    return true;
  } else {
    (void)pr, (void)step, (void)k, (void)geo, (void)xel, (void)stored, (void)e, (void)P, (void)xv, (void)diagonal, (void)ye;
    return false;
  }
}

// The matrix-free operator of elements that apply it themselves (operator_apply: beams), one
// thread per element: gather u and x (or the rigid unit translation in unit_dir at every
// element DOF, fixed ones included: the UniformExcitation load), apply or take the diagonal,
// emit through the same scatter as the force.
// stored: the element's stored operator data (Elem::NTANGENT doubles per element, element_values),
// written by launch_element_store_tangent) is applied instead
// of updating the element's state again.
template <class Elem, bool Diagonal, bool Kept>
void launch_element_operator(const DevBatch<Elem>& b, const Vec& coords, Index N, const OperatorCoefficients& k,
                             const Vec& u, const Vec& x, const Vec& y, const Vec& slots, Out out, Index begin,
                             Index end, bool by_color, int unit_dir, const Vec& stored = Vec(),
                             bool use_stored = false) {
  constexpr int NNODE = Elem::NNODE, NDOF = Elem::NDOF, NDM = Elem::NDM;
  const auto node = b.node, eq = b.eq, param = b.param, colors = b.color_elements;
  const Vec uref = b.u_ref;  // staged construction: the displacement at activation (empty: none)
  const bool has_uref = uref.extent(0) > 0;
  const auto params = b.params;
  const auto geo = b.geometry;  // precomputed operators (PrecomputedElement), when kept
  const auto sc = b.state[b.current], st = b.state[1 - b.current];
  const bool by_point = b.by_point;
  const Index P = b.padded;
  const std::int64_t base = b.slot_offset;
  const StepContext step = b.step;
  // Each DOF's place in its node, as a plain array the device lambda captures by value. nvcc cannot read the
  // element's static NODE_NDF in device code, and std::array's operator[] is a host function
  // there (warning 20013: the kernel body then silently does nothing, found 2026-11-21: the beam
  // operator returned zero on GPUs). The gather runs over the element's DOFs, a constant count: over each node's, a
  // number read at run time, xv lies in the thread's stack (H200, 64,000 FourNodeShells: 54 -> 46 us).
  int place[NDOF];
  for (int a = 0, kk = 0; a < NNODE; ++a)
    for (int d = 0; d < Elem::NODE_NDF[static_cast<std::size_t>(a)]; ++d) place[kk++] = d;
  Kokkos::parallel_for(
      Diagonal ? "element_operator_diagonal_own" : "element_operator_apply_own",
      Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(begin, end), KOKKOS_LAMBDA(const Index i) {
        const Index e = by_color ? colors(i) : i;
        const DevParams<Elem>& pr = params(param(e));
        double ue[NDOF], xv[NDOF], ye[NDOF], xel[NNODE][NDM];
        for (int kk = 0; kk < NDOF; ++kk) {
          const Index q = eq(value_at(Elem::NDOF, kk, e, P));
          if (!Kept) ue[kk] = (q >= 0 ? u(q) : 0.0) - (has_uref ? uref(value_at(Elem::NDOF, kk, e, P)) : 0.0);
          if (unit_dir >= 0) xv[kk] = place[kk] == unit_dir ? 1.0 : 0.0;
          else xv[kk] = q >= 0 ? x(q) : 0.0;
        }
        if (!Kept)  // the kept operators need neither u nor the coordinates
          for (int a = 0; a < NNODE; ++a) {
            const Index n = node(value_at(Elem::NNODE, a, e, P));
            for (int d = 0; d < NDM; ++d) xel[a][d] = coords(d * N + n);
          }
        // nvcc: a device lambda cannot first-capture inside if constexpr, so the stored form is a
        // helper (found on the H200, 2026-11-22: the host compilers accept the direct form).
        const bool done =
            use_stored && element_operator_stored<Elem, Kept>(pr, step, k, geo, xel, stored, e, P, xv, Diagonal, ye);
        if (!done)
          own_operator<Elem, Kept>(pr, step, k, geo, e, xel, ue, xv, state_of<Elem>(sc, e, P, by_point), state_of<Elem>(st, e, P, by_point),
                                   Diagonal, ye);
        for (int kk = 0; kk < NDOF; ++kk)
          emit(out, y, slots, base + value_at<std::int64_t>(Elem::NDOF, kk, e, P), eq(value_at(Elem::NDOF, kk, e, P)), ye[kk]);
      });
}

// A function, not code inside the kernel lambda: nvcc cannot capture inside if constexpr.
template <class Elem, bool Kept>
KOKKOS_INLINE_FUNCTION void store_own_tangent(const DevParams<Elem>& pr, const StepContext& step, const StoredGeometry& geo,
                                              Index e, const double (*xel)[Elem::NDM], const double* ue,
                                              PointArray<const double> sc, PointArray<double> st, Strided<double> T) {
  if constexpr (PrecomputedElement<Elem> && Kept) {
    Elem::store_tangent_pre(pr.p, step, constants_of<Elem>(geo, e), ue, sc, st, T);
  } else if constexpr (PrecomputedElement<Elem>) {
    double pre[Elem::NPRECOMPUTED];
    Elem::precompute(pr.p, xel, Strided<double>{pre, 1});
    Elem::store_tangent_pre(pr.p, step, Strided<const double>{pre, 1}, ue, sc, st, T);
  } else {
    Elem::store_tangent(pr.p, with_step(pr.damp, step), xel, ue, sc, st, T);
  }
  (void)step, (void)geo, (void)e, (void)xel;
}

// The state determination of elements that store their operator data (beams, shells with a history; Elem::NTANGENT): one
// thread per element, the element's state updated from committed into trial at u. Kept: with the operators the batch keeps.
template <class Elem, bool Kept>
void launch_element_store_tangent(const DevBatch<Elem>& b, const Vec& coords, Index N, const Vec& u,
                                  const Vec& stored) {
  constexpr int NNODE = Elem::NNODE, NDOF = Elem::NDOF, NDM = Elem::NDM;
  const auto node = b.node, eq = b.eq, param = b.param;
  const Vec uref = b.u_ref;  // staged construction: the displacement at activation (empty: none)
  const bool has_uref = uref.extent(0) > 0;
  const auto params = b.params;
  const auto sc = b.state[b.current], st = b.state[1 - b.current];
  const bool by_point = b.by_point;
  const Index P = b.padded;
  const StepContext step = b.step;
  const auto geo = b.geometry;
  Kokkos::parallel_for(
      "element_store_tangent_own", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, b.count),
      KOKKOS_LAMBDA(const Index e) {
        const DevParams<Elem>& pr = params(param(e));
        double ue[NDOF], xel[NNODE][NDM];
        for (int kk = 0; kk < NDOF; ++kk) {
          const Index q = eq(value_at(Elem::NDOF, kk, e, P));
          ue[kk] = (q >= 0 ? u(q) : 0.0) - (has_uref ? uref(value_at(Elem::NDOF, kk, e, P)) : 0.0);
        }
        for (int a = 0; a < NNODE; ++a) {
          const Index n = node(value_at(Elem::NNODE, a, e, P));
          for (int d = 0; d < NDM; ++d) xel[a][d] = coords(d * N + n);
        }
        store_own_tangent<Elem, Kept>(pr, step, geo, e, xel, ue, state_of<Elem>(sc, e, P, by_point), state_of<Elem>(st, e, P, by_point),
                                      element_values<Elem::NTANGENT>(stored.data(), e, P));
      });
}

// One thread per Gauss point, ept elements per team.
template <class Elem, bool Cached>
void launch_team(const DevBatch<Elem>& b, const Vec& coords, Index N, const Vec& u, const Vec& v,
                 const Vec& f, const Vec& slots, Out out, Index begin, Index end, bool by_color,
                 int ept) {
  static_assert(PointwiseElement<Elem>, "the team layout needs the pointwise element interface");
  using S = TeamScratch<Elem>;
  constexpr int NNODE = Elem::NNODE, NDOF = Elem::NDOF, NDM = Elem::NDM, NGP = Elem::NGP;
  constexpr int NDFN = S::NDFN, NSTRESS = Elem::Material::NSTRAIN;
  using Policy = Kokkos::TeamPolicy<Space>;
  using Member = Policy::member_type;
  using Scratch = Kokkos::View<double*, Space::scratch_memory_space, Kokkos::MemoryUnmanaged>;

  const Index n = end - begin;
  if (n <= 0) return;
  const int league = (n + ept - 1) / ept;
  const auto node = b.node, eq = b.eq, param = b.param, colors = b.color_elements;
  const Vec uref = b.u_ref;  // staged construction: the displacement at activation (empty: none)
  const bool has_uref = uref.extent(0) > 0;
  const auto params = b.params;
  const auto geo = b.geometry;
  const auto sc = b.state[b.current], st = b.state[1 - b.current];
  const Index P = b.padded;
  const std::int64_t base = b.slot_offset;
  const StepContext step = b.step;
  constexpr bool HAS_TERM = kHasTerm<Elem>;

  Policy probe(league, Kokkos::AUTO);
  const int team_size = std::min(
      ept * NGP, probe.team_size_max(KOKKOS_LAMBDA(const Member&){}, Kokkos::ParallelForTag()));
  Policy policy(league, std::max(team_size, 1));
  policy.set_scratch_size(0, Kokkos::PerTeam(static_cast<std::size_t>(ept) * S::PER_ELEMENT * sizeof(double)));

  Kokkos::parallel_for(
      "element_force_team", policy, KOKKOS_LAMBDA(const Member& m) {
        Scratch buf(m.team_scratch(0), static_cast<std::size_t>(ept) * S::PER_ELEMENT);
        const Index first = begin + m.league_rank() * ept;
        auto element = [&](int slot) -> Index {
          const Index i = first + slot;
          if (i >= end) return -1;
          return by_color ? colors(i) : i;
        };

        // 1. Gather: work item (slot, a) loads node a of element slot into scratch.
        Kokkos::parallel_for(Kokkos::TeamThreadRange(m, ept * NNODE), [&](int t) {
          const int slot = t / NNODE, a = t % NNODE;
          const Index e = element(slot);
          if (e < 0) return;
          double* g = &buf(slot * S::PER_ELEMENT);
          if (!Cached) {
            const Index nd = node(value_at(Elem::NNODE, a, e, P));
            for (int d = 0; d < NDM; ++d) g[S::X * 0 + NDM * a + d] = coords(d * N + nd);
          }
          for (int d = 0; d < NDFN; ++d) {
            const Index q = eq(value_at(Elem::NDOF, NDFN * a + d, e, P));
            g[S::U + NDFN * a + d] = (q >= 0 ? u(q) : 0.0) - (has_uref ? uref(value_at(Elem::NDOF, NDFN * a + d, e, P)) : 0.0);
            g[S::V + NDFN * a + d] = q >= 0 ? v(q) : 0.0;
          }
        });
        m.team_barrier();

        // 2. Points: work item (slot, gp) updates point gp and writes its contribution to
        // every node.
        Kokkos::parallel_for(Kokkos::TeamThreadRange(m, ept * NGP), [&](int t) {
          const int slot = t / NGP, gp = t % NGP;
          const Index e = element(slot);
          if (e < 0) return;
          double* g = &buf(slot * S::PER_ELEMENT);
          const double* ue = g + S::U;
          const double* ve = g + S::V;
          const DevParams<Elem>& pr = params(param(e));
          typename Elem::PointShape s;
          if (Cached) {  // a constant (template argument); nvcc cannot capture inside if constexpr
            Elem::point_load_geometry(gp, cache_of<Elem>(geo, e).point(gp), s);
          } else {
            // Elem::NDM, not the local NDM: MSVC does not see an enclosing function's constexpr
            // local as a constant inside a nested lambda (C2131).
            double xl[Elem::NDM][Elem::NNODE];
            Elem::local_coords(reinterpret_cast<const double(*)[Elem::NDM]>(g), xl);
            Elem::point_geometry(xl, gp, s);
          }
          double D0[NSTRESS][NSTRESS];
          if (pr.damp.betaKinit != 0.0) Elem::Material::initial_tangent(pr.p.mat, D0);
          typename Elem::PointResult r;
          double dd[NSTRESS][NSTRESS];
          Elem::point_update_shape(pr.p, with_step(pr.damp, step), s, ue, ve, state_of<Elem>(sc, e, P, false).point(gp),
                                   state_of<Elem>(st, e, P, false).point(gp), D0, r, dd);
          // The shape again from the cache: a material with history needs every register during its update.
          if (Cached && kDeviceSpace && Elem::Material::NSTATE > 0)
            Elem::point_load_geometry(gp, cache_of<Elem>(geo, e).point(gp), r.s);
          double* c = g + S::C + gp * NNODE * 3 * NDFN;
          unrolled_for<Elem::NNODE>([&](int j) {
            Elem::point_node_contribution(pr.p, pr.damp, r, ve, j, c + 3 * NDFN * j,
                                          c + 3 * NDFN * j + NDFN, c + 3 * NDFN * j + 2 * NDFN);
          });
        });
        // 2b. Element term (elements with one): work item slot writes K_el's initial
        // internal and damping force (the values Elem::compute starts from).
        if (HAS_TERM) {  // a constant; nvcc cannot capture inside if constexpr
          Kokkos::parallel_for(Kokkos::TeamThreadRange(m, ept), [&](int slot) {
            const Index e = element(slot);
            if (e < 0) return;
            double* g = &buf(slot * S::PER_ELEMENT);
            const DevParams<Elem>& pr = params(param(e));
            if (Cached) {
              element_term_initial<Elem>(pr, cached_geometry<Elem>(geo, e), g + S::U, g + S::V, g + S::R0);
            } else {
              double xl[Elem::NDM][Elem::NNODE];  // Elem::NDM: as above (MSVC)
              Elem::local_coords(reinterpret_cast<const double(*)[Elem::NDM]>(g), xl);
              element_term_initial<Elem>(pr, Elem::recomputed_geometry(xl, pr.p), g + S::U, g + S::V, g + S::R0);
            }
          });
        }
        m.team_barrier();

        // 3. Nodes: work item (slot, j) adds node j's contributions in Gauss point order
        // (the order of Elem::compute), after the element term's initial values.
        Kokkos::parallel_for(Kokkos::TeamThreadRange(m, ept * NNODE), [&](int t) {
          const int slot = t / NNODE, j = t % NNODE;
          if (element(slot) < 0) return;
          double* g = &buf(slot * S::PER_ELEMENT);
          const double* c = g + S::C;
          for (int q3 = 0; q3 < NDFN; ++q3) {
            double resid = 0.0, fdamp = 0.0;
            if (HAS_TERM) {
              resid = g[S::R0 + NDFN * j + q3];
              fdamp = g[S::R0 + NDOF + NDFN * j + q3];
            }
            for (int gp = 0; gp < NGP; ++gp) {
              const double* cj = c + gp * NNODE * 3 * NDFN + 3 * NDFN * j;
              force_sum_add(resid, fdamp, cj[q3], cj[NDFN + q3], cj[2 * NDFN + q3]);
            }
            g[S::FE + NDFN * j + q3] = force_sum(resid, fdamp);
          }
        });
        m.team_barrier();

        // 4. Out: one work item per element, its values in DOF order (as the flat kernel).
        // Tied nodes of one element share equations, so its writes must not run concurrently.
        Kokkos::parallel_for(Kokkos::TeamThreadRange(m, ept), [&](int slot) {
          const Index e = element(slot);
          if (e < 0) return;
          const double* fe = &buf(slot * S::PER_ELEMENT) + S::FE;
          for (int k = 0; k < NDOF; ++k)
            emit(out, f, slots, base + value_at<std::int64_t>(Elem::NDOF, k, e, P), eq(value_at(Elem::NDOF, k, e, P)), fe[k]);
        });
      });
}

// One element's stable step: with its share of the nodal masses for elements that take them
// (NODAL_MASS_IN_STEP: a plain trait, nvcc crashes on requires-expressions over functions here).
template <class Elem>
inline constexpr bool kNodalMassInStep = [] {
  if constexpr (requires { Elem::NODAL_MASS_IN_STEP; }) return Elem::NODAL_MASS_IN_STEP;
  else return false;
}();

// Or with its nodes' assembled lumped masses (ASSEMBLED_MASS_IN_STEP: EmbeddedNodeContact, whose penalty acts
// on the masses of the elements around it; the batch then holds those masses in nodal_share).
template <class Elem>
inline constexpr bool kAssembledMassInStep = [] {
  if constexpr (requires { Elem::ASSEMBLED_MASS_IN_STEP; }) return Elem::ASSEMBLED_MASS_IN_STEP;
  else return false;
}();

// The damping the stable step sees: the element's Rayleigh factors, and a viscous material's term as betaKinit
// (contracts.hpp, kViscous).
template <class Elem>
KOKKOS_INLINE_FUNCTION Rayleigh step_damping(const DevParams<Elem>& pr) {
  if constexpr (kViscous<typename Elem::Material>) {
    Rayleigh d = pr.damp;
    d.betaKinit += Elem::Material::viscous_beta(pr.p.mat);
    return d;
  } else {
    return pr.damp;
  }
}

template <class Elem>
KOKKOS_INLINE_FUNCTION double element_dt(const DevParams<Elem>& pr, ExplicitScheme scheme, const double (*xe)[Elem::NDM],
                                         PointArray<const double> committed, const Vec& share,
                                         const Kokkos::View<Index*, Space>& eq, Index e, Index P) {
  if constexpr (kNodalMassInStep<Elem> || kAssembledMassInStep<Elem>) {
    double extra[Elem::NDOF];
    for (int k = 0; k < Elem::NDOF; ++k) {
      const Index q = eq(value_at(Elem::NDOF, k, e, P));
      extra[k] = (q >= 0 && share.extent(0) > 0) ? share(q) : 0.0;
    }
    return Elem::critical_dt(pr.p, step_damping<Elem>(pr), scheme, xe, committed, extra);
  } else {
    (void)share, (void)eq, (void)e, (void)P;
    return Elem::critical_dt(pr.p, step_damping<Elem>(pr), scheme, xe, committed);
  }
}

// Whether an element with its material has the cheap bound of the stable step (reference_omega_sq,
// min_critical_dt_bound).
// The element declares STABILITY_BOUND (it provides NSTABILITY_REFERENCE,
// max_omega_sq_reference and max_omega_sq_bound) and its material ScaledStability. A plain
// trait, not a requires-expression over the element's functions: nvcc 12.4-12.6 (cicc)
// crashes on that expression in this translation unit (Vista gh, 2026-11-17).
template <class Elem>
inline constexpr bool kScaledStability = [] {
  if constexpr (requires { Elem::STABILITY_BOUND; }) return Elem::STABILITY_BOUND && ScaledStability<typename Elem::Material>;
  else return false;
}();

// A lower bound of element e's stable step from its reference values (ScaledStability materials).
template <class Elem>
KOKKOS_INLINE_FUNCTION double element_dt_bound(const DevParams<Elem>& pr, ExplicitScheme scheme, const Vec& ref,
                                               PointArray<const double> committed, Index e, Index P) {
  if constexpr (kScaledStability<Elem>) {
    const Strided<const double> r = element_values<Elem::NSTABILITY_REFERENCE>(static_cast<const double*>(ref.data()), e, P);
    return stable_dt(scheme, step_damping<Elem>(pr), Elem::max_omega_sq_bound(pr.p, r, committed));
  } else {
    (void)pr, (void)scheme, (void)ref, (void)committed, (void)e, (void)P;
    return 0.0;
  }
}

// Smallest stable explicit step over the batch's elements (Elem::critical_dt at the
// committed state). With reference values (ref not empty) only over the elements whose bound lies in [from, below):
// the others are left out without solving their eigenproblem.
template <class Elem>
double min_critical_dt(const DevBatch<Elem>& b, const Vec& coords, Index N, ExplicitScheme scheme, const Vec& ref = Vec(),
                       double from = 0.0, double below = 0.0) {
  const bool chosen = ref.extent(0) > 0;
  const auto node = b.node, param = b.param, eq = b.eq;
  const Vec share = b.nodal_share;
  const auto params = b.params;
  const auto sc = b.state[b.current];
  const bool by_point = b.by_point;
  const Index P = b.padded;
  double result = 0.0;
  Kokkos::parallel_reduce(
      "element_critical_dt", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, b.count),
      KOKKOS_LAMBDA(const Index e, double& m) {
        const DevParams<Elem>& pr = params(param(e));
        if (chosen) {
          const double bound = element_dt_bound<Elem>(pr, scheme, ref, state_of<Elem>(sc, e, P, by_point), e, P);
          if (bound < from || !(bound < below)) return;
        }
        double xe[Elem::NNODE][Elem::NDM];
        for (int a = 0; a < Elem::NNODE; ++a) {
          const Index n = node(value_at(Elem::NNODE, a, e, P));
          for (int d = 0; d < Elem::NDM; ++d) xe[a][d] = coords(d * N + n);
        }
        const double dt = element_dt<Elem>(pr, scheme, xe, state_of<Elem>(sc, e, P, by_point), share, eq, e, P);
        if (dt < m) m = dt;
      },
      Kokkos::Min<double>(result));
  return result;
}

// Every element's own stable step (real elements, batch order) into out[0 .. count): the
// levels of local time stepping (compile/lts_levels.hpp).
template <class Elem>
void element_critical_dts(const DevBatch<Elem>& b, const Vec& coords, Index N, ExplicitScheme scheme, const Vec& out) {
  const auto node = b.node, param = b.param, eq = b.eq;
  const Vec share = b.nodal_share;
  const auto params = b.params;
  const auto sc = b.state[b.current];
  const bool by_point = b.by_point;
  const Index P = b.padded;
  Kokkos::parallel_for(
      "element_critical_dts", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, b.count),
      KOKKOS_LAMBDA(const Index e) {
        double xe[Elem::NNODE][Elem::NDM];
        for (int a = 0; a < Elem::NNODE; ++a) {
          const Index n = node(value_at(Elem::NNODE, a, e, P));
          for (int d = 0; d < Elem::NDM; ++d) xe[a][d] = coords(d * N + n);
        }
        const DevParams<Elem>& pr = params(param(e));
        out(e) = element_dt<Elem>(pr, scheme, xe, state_of<Elem>(sc, e, P, by_point), share, eq, e, P);
      });
}

// The cheap periodic re-check for materials with ScaledStability (contracts.hpp): each
// element's omega^2 with the reference tangent, once per stage, into `ref` (per element)...
template <class Elem>
void reference_omega_sq(const DevBatch<Elem>& b, const Vec& coords, Index N, const Vec& ref) {
  const auto node = b.node, param = b.param;
  const auto params = b.params;
  const auto sc = b.state[b.current];
  const bool by_point = b.by_point;
  const Index P = b.padded;
  Kokkos::parallel_for(
      "element_reference_omega_sq", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, b.count),
      KOKKOS_LAMBDA(const Index e) {
        double xe[Elem::NNODE][Elem::NDM];
        for (int a = 0; a < Elem::NNODE; ++a) {
          const Index n = node(value_at(Elem::NNODE, a, e, P));
          for (int d = 0; d < Elem::NDM; ++d) xe[a][d] = coords(d * N + n);
        }
        Elem::max_omega_sq_reference(params(param(e)).p, xe, state_of<Elem>(sc, e, P, by_point),
                                     element_values<Elem::NSTABILITY_REFERENCE>(ref.data(), e, P));
      });
}

// ... and at each re-check the stable step from the bound: the largest factor of the
// element's points times its reference omega^2 (never below the true omega^2, so the step
// is never overstated).
template <class Elem>
double min_critical_dt_bound(const DevBatch<Elem>& b, const Vec& ref, ExplicitScheme scheme) {
  const auto param = b.param;
  const auto params = b.params;
  const auto sc = b.state[b.current];
  const bool by_point = b.by_point;
  const Index P = b.padded;
  double result = 0.0;
  Kokkos::parallel_reduce(
      "element_critical_dt_bound", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, b.count),
      KOKKOS_LAMBDA(const Index e, double& m) {
        const double dt = element_dt_bound<Elem>(params(param(e)), scheme, ref, state_of<Elem>(sc, e, P, by_point), e, P);
        if (dt < m) m = dt;
      },
      Kokkos::Min<double>(result));
  return result;
}

// min_critical_dt with the reference values at hand: the same value, from the few elements that can set it. The bound
// is never above an element's own step, so the smallest own step among the elements with the lowest bounds is above
// the answer or is it, and an element whose bound is not below that step cannot change it.
template <class Elem>
double min_critical_dt_selected(const DevBatch<Elem>& b, const Vec& coords, Index N, const Vec& ref, ExplicitScheme scheme) {
  if (b.count == 0) return min_critical_dt<Elem>(b, coords, N, scheme);
  const double lowest = min_critical_dt_bound<Elem>(b, ref, scheme);
  const double near = lowest * (1.0 + 1.0e-3);
  if (!(lowest > 0.0 && near < std::numeric_limits<double>::infinity())) return min_critical_dt<Elem>(b, coords, N, scheme);
  const double m = min_critical_dt<Elem>(b, coords, N, scheme, ref, 0.0, near);
  const double below = m * (1.0 + 1.0e-9);  // rounding in an element's own step
  return near < below ? std::min(m, min_critical_dt<Elem>(b, coords, N, scheme, ref, near, below)) : m;
}

}  // namespace femorax::exec::kernels

namespace femorax::exec::kernels {

// The default state of every point (Material::initial_state if the material has one,
// zeros otherwise) in both buffers.
template <class Elem>
void init_state(DevBatch<Elem>& b) {
  using Mat = typename Elem::Material;
  constexpr int PS = point_state_size<Elem>();  // the material's NSTATE unless the element sets it
  if constexpr (PS > 0) {
    const std::size_t n = static_cast<std::size_t>(PS) * Elem::NGP * b.padded;
    for (auto& s : b.state) s = Vec("material_state", n);
    // The material's initial state where the point holds the material's state alone; an element
    // with its own point state starts from zeros (its update knows a fresh state).
    if constexpr (PS == Mat::NSTATE &&
                  requires(const typename Mat::Params& q, Strided<double> v) { Mat::initial_state(q, v); }) {
      const auto params = b.params;
      const auto param = b.param;
      const auto s0 = b.state[0], s1 = b.state[1];
      const bool by_point = b.by_point;
      const Index P = b.padded;
      Kokkos::parallel_for(
          "material_initial_state", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, b.count),
          KOKKOS_LAMBDA(const Index e) {
            const auto& p = params(param(e)).p.mat;
            for (int gp = 0; gp < Elem::NGP; ++gp) {
              Mat::initial_state(p, state_of<Elem>(s0, e, P, by_point).point(gp));
              Mat::initial_state(p, state_of<Elem>(s1, e, P, by_point).point(gp));
            }
          });
    }
  } else {
    (void)b;
  }
}

// The batch's history in the order its next force kernel reads (state_of): moved when that changes, which only settings that
// name a layout do (a batch starts in the order of the layout it chooses).
template <class Elem>
void order_state(DevBatch<Elem>& b, bool by_point) {
  if constexpr (kTwoOrders<Elem>) {
    if (b.by_point == by_point) return;
    const Index P = b.padded;
    for (Vec& s : b.state) {
      const Vec from = s, to(Kokkos::view_alloc(Kokkos::WithoutInitializing, "material_state"), from.extent(0));
      Kokkos::parallel_for(
          "material_state_order", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, P), KOKKOS_LAMBDA(const Index e) {
            const auto x = state_of<Elem>(from, e, P, !by_point), y = state_of<Elem>(to, e, P, by_point);
            for (int gp = 0; gp < Elem::NGP; ++gp)
              for (int k = 0; k < kPointState<Elem>; ++k) y.point(gp)[k] = x.point(gp)[k];
          });
      s = to;
    }
    b.by_point = by_point;
  } else {
    (void)b, (void)by_point;
  }
}

}  // namespace femorax::exec::kernels

namespace femorax::exec::kernels {

// What a recorder reads of a material after a commit: getStress and getStrain. Materials
// with history state define recorded_stress / recorded_strain (from the committed state);
// for the others the stress is the update at the strain of the displacement and the strain
// is that strain.
template <class Mat>
KOKKOS_INLINE_FUNCTION void recorded_value(int which, const typename Mat::Params& p, Strided<const double> committed,
                                           const double* eps, double* out) {
  constexpr int NS = Mat::NSTRAIN;
  if (which == 0) {
    if constexpr (requires(Strided<double> s, const double* e, double* o) {
                    Mat::recorded_stress(p, committed, s, e, o);
                  }) {
      double scratch[Mat::NSTATE > 0 ? Mat::NSTATE : 1];
      Mat::recorded_stress(p, committed, Strided<double>{scratch, 1}, eps, out);
    } else {
      static_assert(Mat::NSTATE == 0, "a material with history state needs recorded_stress");
      double D[NS][NS];
      Mat::update(p, committed, {}, eps, out, D);
    }
  } else {
    if constexpr (requires(const double* e, double* o) { Mat::recorded_strain(p, committed, e, o); }) {
      Mat::recorded_strain(p, committed, eps, out);
    } else {
      for (int c = 0; c < NS; ++c) out[c] = eps[c];
    }
  }
}

// Element output (VTKHDF stress3D6 = which 0, strain3D6 = which 1) of the listed elements
// at displacement u and the committed state: out(offset + rows(i) * 6 + c), averaged over
// the points as the element does (Elem::average_stress / average_strain).
template <class Elem>
void launch_element_output(const DevBatch<Elem>& b, int which, const Kokkos::View<Index*, Space>& elems,
                           const Kokkos::View<Index*, Space>& rows, const Vec& out, std::int64_t offset,
                           const Vec& coords, Index N, const Vec& u) {
  using Mat = typename Elem::Material;
  constexpr int NNODE = Elem::NNODE, NDOF = Elem::NDOF, NDM = Elem::NDM, NS = Mat::NSTRAIN, NGP = Elem::NGP;
  const auto node = b.node, eq = b.eq, param = b.param;
  const Vec uref = b.u_ref;  // staged construction: the displacement at activation (empty: none)
  const bool has_uref = uref.extent(0) > 0;
  const auto params = b.params;
  const auto sc = b.state[b.current];
  const bool by_point = b.by_point;
  const Index P = b.padded;
  Kokkos::parallel_for(
      "element_output", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(elems.extent(0))),
      KOKKOS_LAMBDA(const Index i) {
        const Index e = elems(i);
        double ue[NDOF], xel[NNODE][NDM], xl[3][NNODE];
        for (int a = 0; a < NDOF; ++a) {
          const Index q = eq(value_at(Elem::NDOF, a, e, P));
          ue[a] = (q >= 0 ? u(q) : 0.0) - (has_uref ? uref(value_at(Elem::NDOF, a, e, P)) : 0.0);
        }
        for (int a = 0; a < NNODE; ++a) {
          const Index n = node(value_at(Elem::NNODE, a, e, P));
          for (int d = 0; d < NDM; ++d) xel[a][d] = coords(d * N + n);
        }
        Elem::local_coords(xel, xl);
        const auto& p = params(param(e)).p;
        double vals[NGP][NS];
        for (int gp = 0; gp < NGP; ++gp) {
          typename Elem::PointShape s;
          Elem::point_geometry(xl, gp, s);
          double eps[NS];
          Elem::point_strain(s, ue, eps);
          recorded_value<Mat>(which, p.mat, state_of<Elem>(sc, e, P, by_point).point(gp), eps, vals[gp]);
        }
        double avg[NS];
        if (which == 0) Elem::average_stress(vals, avg);
        else Elem::average_strain(vals, avg);
        for (int c = 0; c < NS; ++c) out(offset + static_cast<std::int64_t>(rows(i)) * NS + c) = avg[c];
      });
}

// A member's end forces (VTKHDF force3D, localForce3D; docs/design.md, "Beam output for recorders"): 12 values.
template <class Elem>
struct MemberForces {
  bool local;
  KOKKOS_INLINE_FUNCTION void operator()(const typename Elem::Params& p, const double (*xe)[Elem::NDM], const double* ue,
                                         const PointArray<const double>& committed, const StepContext& step, double* out) const {
    if (local) Elem::recorded_local_force(p, xe, ue, committed, out, step);
    else Elem::recorded_force(p, xe, ue, committed, out, step);
  }
};

// A shell's section forces (VTKHDF shellForce8): N11 N22 N12 M11 M22 M12 Q13 Q23, the average over its points.
template <class Elem>
struct ShellForces {
  KOKKOS_INLINE_FUNCTION void operator()(const typename Elem::Params& p, const double (*xe)[Elem::NDM], const double* ue,
                                         const PointArray<const double>& committed, const StepContext&, double* out) const {
    double s[Elem::NGP][8];
    Elem::section_forces(p, xe, ue, committed, s);
    for (int i = 0; i < 8; ++i) {
      out[i] = 0.0;
      for (int g = 0; g < Elem::NGP; ++g) out[i] += s[g][i];
      out[i] /= Elem::NGP;
    }
  }
};

// Element output of the listed elements at displacement u and the committed state: W values per element from `values`,
// out(offset + rows(i) * W + c).
template <class Elem, int W, class Values>
void launch_output(const DevBatch<Elem>& b, const Values& values, const Kokkos::View<Index*, Space>& elems,
                   const Kokkos::View<Index*, Space>& rows, const Vec& out, std::int64_t offset, const Vec& coords, Index N,
                   const Vec& u) {
  constexpr int NNODE = Elem::NNODE, NDOF = Elem::NDOF, NDM = Elem::NDM;
  const auto node = b.node, eq = b.eq, param = b.param;
  const Vec uref = b.u_ref;  // staged construction: the displacement at activation (empty: none)
  const bool has_uref = uref.extent(0) > 0;
  const auto params = b.params;
  const auto sc = b.state[b.current];
  const bool by_point = b.by_point;
  const Index P = b.padded;
  const StepContext step = b.step;  // the load factors of element loads
  Kokkos::parallel_for(
      "element_forces", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(elems.extent(0))),
      KOKKOS_LAMBDA(const Index i) {
        const Index e = elems(i);
        double ue[NDOF], xel[NNODE][NDM], vals[W];
        for (int a = 0; a < NDOF; ++a) {
          const Index q = eq(value_at(Elem::NDOF, a, e, P));
          ue[a] = (q >= 0 ? u(q) : 0.0) - (has_uref ? uref(value_at(Elem::NDOF, a, e, P)) : 0.0);
        }
        for (int a = 0; a < NNODE; ++a) {
          const Index n = node(value_at(Elem::NNODE, a, e, P));
          for (int d = 0; d < NDM; ++d) xel[a][d] = coords(d * N + n);
        }
        values(params(param(e)).p, xel, ue, state_of<Elem>(sc, e, P, by_point), step, vals);
        for (int c = 0; c < W; ++c) out(offset + static_cast<std::int64_t>(rows(i)) * W + c) = vals[c];
      });
}

// An element response the element type does not have (a brick's member forces, a beam's
// stress): zeros in its rows (`width` values each).
inline void launch_zero_output(int width, const Kokkos::View<Index*, Space>& rows, const Vec& out,
                               std::int64_t offset) {
  Kokkos::parallel_for(
      "zero_output", Kokkos::RangePolicy<Space, Kokkos::IndexType<Index>>(0, static_cast<Index>(rows.extent(0))),
      KOKKOS_LAMBDA(const Index i) {
        for (int c = 0; c < width; ++c) out(offset + static_cast<std::int64_t>(rows(i)) * width + c) = 0.0;
      });
}

}  // namespace femorax::exec::kernels
