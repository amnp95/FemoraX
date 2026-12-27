#pragma once

// Compile-time contracts for elements and materials (docs/design.md, "Element and material
// contract"). Every registered element and material must satisfy these concepts; the
// registries static_assert them, so a missing or inconsistent trait is a compile error.

#include <array>
#include <concepts>
#include <type_traits>

#include "physics/common/inner.hpp"
#include "physics/common/strided.hpp"
#include "physics/macros.hpp"

namespace femorax {

enum class MassType : int { Consistent = 0, Lumped = 1, Selectable = 2 };

enum class MaterialKind : int {
  NDMaterial3D = 0,           // 6 strains: 11 22 33 12 23 31 (engineering shear)
  NDMaterialPlaneStrain = 1,  // 3 strains: 11 22 12
  Uniaxial = 2,               // 1 strain
  Section3d = 3,              // beam section of a 3D frame: resultants named by CODE
  None = 4,                   // the element has no material of the model's (the pile-soil spring)
  ShellSection = 5,           // section of a shell: 8 resultants per length (see ShellSection)
};

// What each value of a section's deformation and resultant vector is (OpenSees'
// SectionForceDeformation codes, SRC/material/section/SectionForceDeformation.h): axial force,
// bending moments about z and y, torque, shears.
enum class SectionResponse : int { P = 2, MZ = 1, MY = 4, T = 6, VY = 3, VZ = 5 };

enum class ExplicitScheme : int { CentralDifference = 0, ExplicitDifference = 1 };

// What a tangent is known to be (docs/design.md, "Symmetry of the tangent, and the solver
// choice"). Materials declare it for D, elements for their stiffness (their own terms plus
// the material's). The implicit solver follows from the weakest declaration in a stage:
// CG for SymmetricPositiveDefinite, GMRES otherwise. Tangent storage is packed (21 values
// for 6 strains) only when the tangent is declared symmetric.
// SymmetricPositiveSemidefinite: symmetric, never indefinite, but possibly singular (an
// elastoplastic tangent at a surface with zero plastic modulus): the operator is positive
// definite when it has a mass term (implicit dynamics), otherwise treated as Symmetric.
enum class TangentSymmetry : int {
  SymmetricPositiveDefinite = 0,
  SymmetricPositiveSemidefinite = 1,
  Symmetric = 2,
  General = 3
};

FEMORAX_HD constexpr TangentSymmetry weakest(TangentSymmetry a, TangentSymmetry b) {
  return static_cast<int>(a) > static_cast<int>(b) ? a : b;
}

FEMORAX_HD constexpr bool is_symmetric(TangentSymmetry t) { return t != TangentSymmetry::General; }

// Rayleigh damping coefficients of one element (Femora assigns them per region):
//   C = alphaM*M + betaK*K_current + betaKinit*K_initial + betaKcomm*K_committed
// The step a material update belongs to: what time-dependent damping (Uniform damping,
// docs/design.md, "The step context and the damped-material wrapper") needs. The time loops
// fill it before every force evaluation and state determination; static stages (and every
// evaluation outside a stage) have dynamic = 0.
// The load factors of the patterns with element loads (docs/design.md, "Element loads on
// beams"): factor x series(t) of pattern slot k at the trial time, as a pattern's nodal loads
// take it (held by loadConst). An element's load names its slot.
inline constexpr int kLoadSlots = 4;

struct StepContext {
  double t = 0.0;   // the trial time
  double dT = 0.0;  // the step size (trial time - committed time)
  int dynamic = 0;  // 1 in Transient stages
  double load[kLoadSlots] = {0.0, 0.0, 0.0, 0.0};
  // The PML's phase (physics/elements/pml_3d.hpp): 0 in implicit and static stages; in explicit stages
  // 1 for the displacement rows at t(n+1), 2 for the stress rows at t(n+1/2). Other elements ignore it.
  int pml_phase = 0;
};

// An element's damping: the Rayleigh factors of its region, and the step context, which the
// launch layer sets per force evaluation (every element receives this struct wherever it
// updates its material).
struct Rayleigh {
  double alphaM = 0.0;
  double betaK = 0.0;
  double betaKinit = 0.0;
  double betaKcomm = 0.0;
  StepContext step{};
};
// The same without the stiffness-proportional part, whose factors are constants here: an element whose compute functions take
// any of the two leaves that part's code out of the kernels that have no use for it.
struct MassDamping {
  double alphaM = 0.0;
  static constexpr double betaK = 0.0, betaKinit = 0.0, betaKcomm = 0.0;
  StepContext step{};
};

namespace detail {

// The trait is a const int (static constexpr). Checked before any value comparison, so a
// non-constant member fails the concept instead of breaking the build.
template <class T>
inline constexpr bool is_constexpr_int = std::is_same_v<T, const int>;

template <std::size_t N>
constexpr int sum_ndf(const std::array<int, N>& ndf) {
  int s = 0;
  for (int v : ndf) s += v;
  return s;
}

template <std::size_t N>
constexpr bool all_positive(const std::array<int, N>& ndf) {
  for (int v : ndf)
    if (v <= 0) return false;
  return true;
}

}  // namespace detail

// ---------------------------------------------------------------------------
// Material contract
// ---------------------------------------------------------------------------
template <class M>
concept Material = requires {
  typename M::Params;
  requires std::is_trivially_copyable_v<typename M::Params>;
  requires std::is_same_v<decltype(M::KIND), const MaterialKind>;
  requires detail::is_constexpr_int<decltype(M::NSTRAIN)>;
  requires detail::is_constexpr_int<decltype(M::NSTATE)>;
  requires M::NSTRAIN > 0 && M::NSTATE >= 0;
  // The tangent D: its symmetry, and whether it is constant (independent of strain and
  // state, as for elastic materials, so one copy per parameter set serves every point).
  requires std::is_same_v<decltype(M::TANGENT), const TangentSymmetry>;
  requires std::is_same_v<decltype(M::CONSTANT_TANGENT), const bool>;
} && requires(const typename M::Params& p, Strided<const double> committed,
              Strided<double> trial, const double* eps, double* sig,
              double (*D)[M::NSTRAIN]) {
  { M::update(p, committed, trial, eps, sig, D) } -> std::same_as<void>;
  { M::initial_tangent(p, D) } -> std::same_as<void>;
  // Tangent at the committed state (betaKcomm damping, stable time step). A material may
  // recompute it from its committed state or keep a copy in its state.
  { M::committed_tangent(p, committed, D) } -> std::same_as<void>;
  { M::density(p) } -> std::same_as<double>;
};

// ---------------------------------------------------------------------------
// Uniaxial material contract (the fibers of a fiber section; docs/design.md, "Fiber sections")
// ---------------------------------------------------------------------------
// One strain in, the stress and the tangent out, from the committed state (the trial state
// written whole). A state of zeros is the material's initial state, so fresh buffers need no
// initialization. Parameters pack into at most a fixed number of doubles (pack / unpack), so a
// fiber's material can be chosen at run time (physics/materials/uniaxial/uniaxial.hpp).
template <class M>
concept UniaxialMaterial = requires {
  typename M::Params;
  requires std::is_trivially_copyable_v<typename M::Params>;
  requires M::KIND == MaterialKind::Uniaxial;
  requires detail::is_constexpr_int<decltype(M::NSTATE)>;
  requires detail::is_constexpr_int<decltype(M::NPARAM)>;
  requires M::NSTATE >= 0 && M::NPARAM > 0;
} && requires(const typename M::Params& p, Strided<const double> committed, Strided<double> trial,
              double strain, double& stress, double& tangent, const double* cv, double* v) {
  { M::update(p, committed, trial, strain, stress, tangent) } -> std::same_as<void>;
  { M::initial_tangent(p) } -> std::same_as<double>;
  { M::committed_tangent(p, committed) } -> std::same_as<double>;
  { M::unpack(cv) } -> std::same_as<typename M::Params>;
  { M::pack(p, v) } -> std::same_as<void>;
};

// ---------------------------------------------------------------------------
// Section contract (beam sections; docs/design.md, "Beams")
// ---------------------------------------------------------------------------
// The section's geometry for the beam's own mass (docs/design.md, "Structures"): the element
// multiplies by its density (translation rho A, rotary inertia rho J, rho Iz, rho Iy).
struct SectionProperties {
  double A = 0.0, Iz = 0.0, Iy = 0.0, J = 0.0;
};

// A section works like a material with deformations e (NSTRAIN of them, named by CODE in
// OpenSees' getType order) and resultants s: update gives s(e) and its tangent ks.
template <class S>
concept Section = requires {
  typename S::Params;
  requires std::is_trivially_copyable_v<typename S::Params>;
  requires S::KIND == MaterialKind::Section3d;
  requires detail::is_constexpr_int<decltype(S::NSTRAIN)>;
  requires detail::is_constexpr_int<decltype(S::NSTATE)>;
  requires S::NSTRAIN > 0 && S::NSTATE >= 0;
  requires std::is_same_v<decltype(S::code(0)), SectionResponse>;
  requires std::is_same_v<decltype(S::TANGENT), const TangentSymmetry>;
  requires std::is_same_v<decltype(S::CONSTANT_TANGENT), const bool>;
} && requires(const typename S::Params& p, Strided<const double> committed, Strided<double> trial,
              const double* e, double* s, double (*ks)[S::NSTRAIN]) {
  { S::update(p, committed, trial, e, s, ks) } -> std::same_as<void>;
  { S::initial_tangent(p, ks) } -> std::same_as<void>;
  { S::committed_tangent(p, committed, ks) } -> std::same_as<void>;
  { S::properties(p) } -> std::same_as<SectionProperties>;
};

// ---------------------------------------------------------------------------
// Shell section contract (docs/design.md, "Shells")
// ---------------------------------------------------------------------------
// Deformations e of the shell's reference surface in the section's axes x, y, in OpenSees' order (FXX FYY FXY MXX MYY MXY
// VXZ VYZ): the membrane strains, the curvatures and the transverse shears, engineering shears:
//   e = (u,x  v,y  u,y + v,x  |  -ry,x  rx,y  rx,x - ry,y  |  w,x + ry  w,y - rx)
// (with thin-plate kinematics the curvatures are w,xx  w,yy  2 w,xy). The resultants s are per length and work on e: s . e is
// the work per area. So a moment here is minus OpenSees' (whose sections return M = -D w,xx, the usual sign of a plate's
// moment, while its elements turn the sign back): recorders write -s[3..5].
//   mass_per_area(p), rotary_inertia(p): the integrals of rho and rho z^2 through the thickness.
//   UNCOUPLED: membrane strains give no moments or shears, and curvatures give no membrane forces.
template <class S>
concept ShellSection = requires {
  typename S::Params;
  requires std::is_trivially_copyable_v<typename S::Params>;
  requires S::KIND == MaterialKind::ShellSection;
  requires detail::is_constexpr_int<decltype(S::NSTRAIN)>;
  requires detail::is_constexpr_int<decltype(S::NSTATE)>;
  requires S::NSTRAIN == 8 && S::NSTATE >= 0;
  requires std::is_same_v<decltype(S::TANGENT), const TangentSymmetry>;
  requires std::is_same_v<decltype(S::CONSTANT_TANGENT), const bool>;
  requires std::is_same_v<decltype(S::UNCOUPLED), const bool>;
} && requires(const typename S::Params& p, Strided<const double> committed, Strided<double> trial,
              const double* e, double* s, double (*ks)[S::NSTRAIN]) {
  { S::update(p, committed, trial, e, s, ks) } -> std::same_as<void>;
  { S::initial_tangent(p, ks) } -> std::same_as<void>;
  { S::committed_tangent(p, committed, ks) } -> std::same_as<void>;
  { S::mass_per_area(p) } -> std::same_as<double>;
  { S::rotary_inertia(p) } -> std::same_as<double>;
};

// A section's update with the inner-loop context of the launch layer (docs/design.md, "Memory and
// parallelism contract", rule 3): a section that splits its own work across lanes (the fibers of
// FiberSection3d) offers update(ctx, p, committed, trial, e, s, ks, work), with NWORK doubles of
// work memory the caller provides (team scratch); every other section, and a call without work
// memory, takes the plain update. The same bits either way.
template <class S>
FEMORAX_HD constexpr int section_work_size() {
  if constexpr (requires { S::NWORK; }) return S::NWORK;
  else return 0;
}

// The items a section's inner loop runs over (the fibers of its size class), for the launch
// layer's choice of layout.
template <class S>
FEMORAX_HD constexpr int section_lane_items() {
  if constexpr (requires { S::MAX_FIBERS; }) return S::MAX_FIBERS;
  else return 1;
}

template <class S, class Inner>
FEMORAX_HD void section_update(const Inner& ctx, double* work, const typename S::Params& p,
                               Strided<const double> committed, Strided<double> trial, const double* e, double* s,
                               double (*ks)[S::NSTRAIN]) {
  if constexpr (requires { S::update(ctx, p, committed, trial, e, s, ks, work); }) {
    if (work != nullptr) {
      S::update(ctx, p, committed, trial, e, s, ks, work);
      return;
    }
  }
  (void)ctx, (void)work;
  S::update(p, committed, trial, e, s, ks);
}

// What a shell element's search needs of a section, of several evaluations from the same committed state. ks: the stiffness that the
// section reports (OpenSees': for cracked concrete a secant one), the derivative of its membrane forces by the membrane strains
// (the first 3 x 3 values; the others are left as they are), for Newton steps on the element's membrane modes, or none.
// again: the trial state is that of an evaluation near this one, from which a section with a search of its own (the strains
// through its layers' thickness) may start. A section without update_for has one stiffness, both.
enum class SectionStiffness { None, Derivative, Reported };
template <class S, SectionStiffness Want, class Inner>
FEMORAX_HD void section_update_for(const Inner& ctx, double* work, const typename S::Params& p, Strided<const double> committed,
                                   Strided<double> trial, const double* e, double* s, double (*ks)[S::NSTRAIN], bool again) {
  if constexpr (requires { S::template update_for<Want>(ctx, p, committed, trial, e, s, ks, work, again); }) {
    S::template update_for<Want>(ctx, p, committed, trial, e, s, ks, work, again);
  } else {
    (void)again;
    section_update<S>(ctx, work, p, committed, trial, e, s, ks);
  }
}

// The same with the step context (docs/design.md, "Uniform damping on beams and braces"): a
// section whose update takes the step first (the damped-section wrapper) receives it; every other
// section is called as above. Elements pass the step of their Rayleigh struct.
template <class S, class Inner>
FEMORAX_HD void section_update(const StepContext& step, const Inner& ctx, double* work, const typename S::Params& p,
                               Strided<const double> committed, Strided<double> trial, const double* e, double* s,
                               double (*ks)[S::NSTRAIN]) {
  if constexpr (requires { S::update(step, ctx, p, committed, trial, e, s, ks, work); }) {
    S::update(step, ctx, p, committed, trial, e, s, ks, work);
  } else {
    (void)step;
    section_update<S>(ctx, work, p, committed, trial, e, s, ks);
  }
}

// What a recorder reads from a section (docs/design.md, "Beam output for recorders"): its own
// resultants s at the deformations e and the committed state, without changing any state (as
// OpenSees' getStressResultant after a commit). A damped section gives the wrapped section's,
// without the damping (OpenSees' element forces leave the damping force out).
template <class S>
FEMORAX_HD void section_recorded_resultant(const typename S::Params& p, Strided<const double> committed,
                                           const double* e, double* s) {
  S::recorded_resultant(p, committed, e, s);
}

// What a section multiplies the stable step's stiffness by: 1, or a damped section's largest
// stiffness multiplier.
template <class S>
FEMORAX_HD double section_stability_multiplier(const typename S::Params& p) {
  if constexpr (requires { S::stability_multiplier(p); }) return S::stability_multiplier(p);
  else return 1.0;
}

// The material update with the step context: a material whose update takes a StepContext
// first (a damped-material wrapper) receives it; every other material is called as before.
template <class M>
FEMORAX_HD void material_update(const StepContext& step, const typename M::Params& p, Strided<const double> committed,
                                Strided<double> trial, const double* eps, double* sig, double (*D)[M::NSTRAIN]) {
  if constexpr (requires { M::update(step, p, committed, trial, eps, sig, D); }) {
    M::update(step, p, committed, trial, eps, sig, D);
  } else {
    (void)step;
    M::update(p, committed, trial, eps, sig, D);
  }
}

// ---------------------------------------------------------------------------
// Element contract
// ---------------------------------------------------------------------------
template <class E>
concept Element = requires {
  typename E::Params;
  requires std::is_trivially_copyable_v<typename E::Params>;
  requires detail::is_constexpr_int<decltype(E::NDM)>;
  requires detail::is_constexpr_int<decltype(E::NNODE)>;
  requires detail::is_constexpr_int<decltype(E::NEXTRA)>;
  requires detail::is_constexpr_int<decltype(E::NDOF)>;
  requires detail::is_constexpr_int<decltype(E::NGP)>;
  requires detail::is_constexpr_int<decltype(E::NSTATE)>;
  requires std::is_same_v<decltype(E::NODE_NDF),
                          const std::array<int, static_cast<std::size_t>(E::NNODE)>>;
  requires std::is_same_v<decltype(E::MASS), const MassType>;
  requires std::is_same_v<decltype(E::EXPLICIT), const bool>;
  // Whether geometry (shape-function derivatives, det J) may be computed once and reused:
  // true only for small-strain elements. Large-deformation or corotational elements must
  // recompute or update it (docs/design.md, "Element kernels").
  requires std::is_same_v<decltype(E::GEOMETRY_CACHEABLE), const bool>;
  requires std::is_same_v<decltype(E::MATERIAL_KIND), const MaterialKind>;
  // The stiffness's symmetry: the element's own terms combined with its material's D.
  requires std::is_same_v<decltype(E::TANGENT), const TangentSymmetry>;
  // Consistency of the sizes.
  requires E::NDM >= 1 && E::NDM <= 3;
  requires E::NNODE >= 1 && E::NEXTRA >= 0 && E::NGP >= 0 && E::NSTATE >= 0;
  requires detail::all_positive(E::NODE_NDF);
  requires E::NDOF == detail::sum_ndf(E::NODE_NDF) + E::NEXTRA;
} && requires(const typename E::Params& p, const Rayleigh& damp,
              const double (*xe)[E::NDM], const double* ue, const double* ve,
              PointArray<const double> committed, PointArray<double> trial, double* fe,
              double (*Ke)[E::NDOF], double* Me, ExplicitScheme scheme) {
  { E::template compute<true>(p, damp, xe, ue, ve, committed, trial, fe, Ke) }
      -> std::same_as<void>;
  { E::template compute<false>(p, damp, xe, ue, ve, committed, trial, fe, Ke) }
      -> std::same_as<void>;
  { E::mass(p, xe, Me) } -> std::same_as<void>;
  { E::max_omega_sq(p, xe, committed) } -> std::same_as<double>;
  { E::critical_dt(p, damp, scheme, xe, committed) } -> std::same_as<double>;
};

// An element that may appear in an explicit stage must be able to lump its mass, and gives
// the lumped (diagonal) mass per node.
template <class E>
concept ExplicitElement =
    Element<E> && E::EXPLICIT && (E::MASS == MassType::Lumped || E::MASS == MassType::Selectable) &&
    requires(const typename E::Params& p, const double (*xe)[E::NDM], double* m) {
      { E::lumped_mass(p, xe, m) } -> std::same_as<void>;
    };

// An element whose work splits into integration points (docs/design.md, "Element
// kernels"): the launch layer can then run one thread per point and reduce in shared
// memory, or compute the tangent as node-pair blocks. Elements that do not split this way
// (for example force-based beams) only satisfy Element.
template <class E>
concept PointwiseElement =
    Element<E> && (E::NGP > 0) && requires { typename E::PointShape; } &&
    requires(const typename E::Params& p, const double (*xl)[E::NNODE], int gp,
             typename E::PointShape& s, const typename E::PointShape& cs, const double* u,
             double* strain, const double* stress, double* fI,
             const double (*dd)[6], double (*KIJ)[3]) {
      { E::point_geometry(xl, gp, s) } -> std::same_as<void>;
      { E::point_strain(cs, u, strain) } -> std::same_as<void>;
      { E::point_node_force(cs, stress, gp, fI) } -> std::same_as<void>;
      { E::point_body_force(p, cs, gp, gp) } -> std::same_as<double>;
      { E::point_block_tangent(cs, dd, gp, gp, KIJ) } -> std::same_as<void>;
    };

// Geometry sources of a MatrixFreeElement (RecomputedGeometry, CachedGeometry), made by
// the element itself so the launch layer never needs their layout:
//   recomputed_geometry(xl, p)   from the local coordinates xl[3][NNODE] and the parameters
//   cached_geometry(g, c)        from the geometry cache (per point) and the element
//                                constants (per element; empty for elements without them)
// and geometry.shape(gp, s) gives point gp's shape functions.
template <class E>
concept GeometryFactories = requires(const typename E::Params& p, const double (*xl)[E::NNODE],
                                     PointArray<const double> g, Strided<const double> c) {
  { E::recomputed_geometry(xl, p) } -> std::same_as<typename E::RecomputedGeometry>;
  { E::cached_geometry(g, c) } -> std::same_as<typename E::CachedGeometry>;
};

// Whether an element reads a point's shape functions from its geometry source again after the material update instead of
// keeping them: on a GPU the update of a material with history takes every register, so 30 values kept across it go to
// the thread's stack and back, while the cache is read as fast. The same values either way.
template <class Mat, class Geometry>
inline constexpr bool kReadShapeAgain = FEMORAX_DEVICE_CODE && Geometry::STORED && Mat::NSTATE > 0;

// A pointwise element that also gives its mass per point, so the matrix-free operator
// (physics/operators/element_operator.hpp) and its diagonal apply M without forming it:
//   point_motion:        what point s contributes once for all nodes: v there (consistent mass; else unused)
//   point_mass_apply:    (M v) at node j from point s, all components (out[ndf of j])
//   point_mass_entry:    the entry of M between nodes j and k from point s, for the same
//                        component (M couples no components)
template <class E>
concept MatrixFreeElement =
    PointwiseElement<E> &&
    requires {
      typename E::RecomputedGeometry;  // shape(gp, s) from local coordinates
      typename E::CachedGeometry;      // shape(gp, s) from the geometry cache
    } &&
    GeometryFactories<E> &&
    requires(const typename E::Params& p, const typename E::PointShape& cs, const double* v,
             double* vp, int j, double* out) {
      { E::point_motion(p, cs, v, vp) } -> std::same_as<void>;
      { E::point_mass_apply(p, cs, v, vp, j, out) } -> std::same_as<void>;
      { E::point_mass_entry(p, cs, j, j) } -> std::same_as<double>;
    };

// An element with a stiffness term of its own besides the point terms B^T D B (docs/design.md,
// "Element-level terms"): SSPbrick's hourglass stabilization Kstab, later beams' and
// interfaces' element matrices. The term K_el is built from per-element constants:
//   NCONST                        doubles per element, built once from the coordinates and
//                                 the parameters by element_constants(p, xl, c) (stored in
//                                 the element-constants array, exec/layout.hpp,
//                                 or recomputed in each kernel: the same function either way;
//                                 geometry.constants() gives them to the element's code)
//   element_term_reduce(p, c, v, z)        z[NTERM]: the element-wide part of K_el v
//   element_term_node(p, c, z, j, out)     (K_el v) at node j from z
//   element_term_entry(p, c, a, b)         K_el(a, b), for diagonals and assembled references
// so that K_el v is applied without forming the NDOF x NDOF matrix in one thread
// (CLAUDE.md, performance rule 3a), and the reduction runs once per element while the node
// expansion splits across lanes (inner.hpp). K_el is constant and part of the current,
// initial and committed stiffness alike: every stiffness-proportional damping term
// includes it.
template <class E>
concept ElementTermElement =
    detail::is_constexpr_int<decltype(E::NCONST)> && detail::is_constexpr_int<decltype(E::NTERM)> &&
    (E::NCONST > 0) && (E::NTERM > 0) &&
    requires(const typename E::Params& p, const double (*xl)[E::NNODE], Strided<double> cw,
             Strided<const double> c, const double* v, double* z, int j, double* out) {
      { E::element_constants(p, xl, cw) } -> std::same_as<void>;
      { E::element_term_reduce(p, c, v, z) } -> std::same_as<void>;
      { E::element_term_node(p, c, z, j, out) } -> std::same_as<void>;
      { E::element_term_entry(p, c, j, j) } -> std::same_as<double>;
    };

// An element whose force and own operator apply constant per-element operators (a linear element
// such as the PML): NPRECOMPUTED doubles built once by precompute(p, xe, out) from its coordinates and
// parameters. The launch layer keeps them per element when they fit (the element-constants
// array, exec/layout.hpp) and calls compute_pre / operator_apply_pre with them; otherwise the
// element's own compute / operator_apply build them in every evaluation with the same function, so
// both give the same bits.
template <class E>
concept PrecomputedElement =
    detail::is_constexpr_int<decltype(E::NPRECOMPUTED)> && (E::NPRECOMPUTED > 0) &&
    requires(const typename E::Params& p, const double (*xe)[E::NDM], Strided<double> out) {
      { E::precompute(p, xe, out) } -> std::same_as<void>;
    };

// Whether those numbers depend only on where the element's nodes lie relative to each other and on its parameter set
// (OPERATOR_PER_SHAPE, a trait): elements of one shape and set then share them. Not PML's, which depend on its place.
template <class E>
FEMORAX_HD constexpr bool operator_per_shape() {
  if constexpr (requires { E::OPERATOR_PER_SHAPE; }) return E::OPERATOR_PER_SHAPE;
  else return false;
}

// Whether the element's "initial stiffness" (betaKinit damping) is its current tangent, as
// SSPbrick::getInitialStiff returns getTangentStiff. Optional trait; false when absent.
template <class E>
FEMORAX_HD constexpr bool initial_stiffness_is_tangent() {
  if constexpr (requires { E::INITIAL_STIFFNESS_IS_TANGENT; }) return E::INITIAL_STIFFNESS_IS_TANGENT;
  else return false;
}

// Doubles of element constants per element (0 without an element term).
template <class E>
FEMORAX_HD constexpr int element_constant_count() {
  if constexpr (ElementTermElement<E>) return E::NCONST;
  else return 0;
}

// A material whose update splits into an elastic predictor and a plastic corrector
// (PressureDependMultiYield): predict(ctx, p, c, t, eps, sig, D) finishes a point that stays
// elastic and returns false, or returns true for a point that needs correct(...), which
// finishes it; together they give update's bits. The launch layer's compacted path runs the
// corrector only on the points that need it.
template <class M>
concept SplitMaterial = Material<M> && requires(const typename M::Params& p, Strided<const double> c,
                                                Strided<double> t, const double* eps, double* sig,
                                                double (*D)[M::NSTRAIN]) {
  { M::predict(SerialInner{}, p, c, t, eps, sig, D) } -> std::same_as<bool>;
  { M::correct(SerialInner{}, p, c, t, eps, sig, D) } -> std::same_as<void>;
};

// An element whose material can be swapped (Elem::WithMaterial<M>), with the pointwise
// interface the compacted path's predictor pass uses.
template <class E>
concept RebindableElement = requires { typename E::template WithMaterial<typename E::Material>; };

// The material stage (updateMaterialStage: 0 elastic, 1 the material's own law). Optional: a material that
// has stages gives either its own set_stage(p, stage), which maps the two stages onto its own flags (DruckerPrager),
// or a field loadStage in its Params that takes the stage as it is (the multi-yield materials).
template <class M>
inline constexpr bool has_material_stage = requires(typename M::Params q) { M::set_stage(q, 0); } ||
                                            requires(typename M::Params q) { q.loadStage = 0; };
template <class M>
void apply_material_stage(typename M::Params& p, int stage) {
  if constexpr (requires { M::set_stage(p, stage); }) M::set_stage(p, stage);
  else p.loadStage = stage;
}

// How far a committed stress lies outside the material's strength: a stress measure over its limit
// (J2CyclicBoundingSurface: || s || / R of the bounding surface). Optional: a material whose elastic stage can leave
// the stress beyond its strength gives strength_ratio(p, committed), and the run reports the points above 1 when the
// material switches to its own law (the material then starts them from its strength). Written with prvalues: nvcc
// 12.6's cicc crashed on a requires parameter list of a similar trait.
template <class M>
inline constexpr bool kStrengthRatio = requires { M::strength_ratio(typename M::Params{}, Strided<const double>{}); };

// A viscous stress proportional to the elastic stiffness (J2CyclicBoundingSurface's chi Ce deps / dT): the stable
// explicit step treats it as Rayleigh betaKinit damping on the material's elastic stiffness. Optional: a material with
// such a term declares VISCOUS = true and viscous_beta(p) (a plain trait: nvcc rejects some requires-expressions over
// functions in device code).
template <class M>
inline constexpr bool kViscous = [] {
  if constexpr (requires { M::VISCOUS; }) return M::VISCOUS;
  else return false;
}();

// The tangent the stable time step reads: the stiffest response the material can show from
// its committed state. Optional material function stability_tangent(p, committed, D); without
// it, the committed tangent. Elastoplastic materials provide it, because their committed
// tangent is softer than the elastic unloading stiffness that bounds the next step (for
// PressureDependMultiYield, the elastic moduli at the current confinement).
template <class M>
FEMORAX_HD void stability_tangent(const typename M::Params& p, Strided<const double> committed,
                                  double (*D)[M::NSTRAIN]) {
  if constexpr (requires { M::stability_tangent(p, committed, D); }) M::stability_tangent(p, committed, D);
  else M::committed_tangent(p, committed, D);
}

// Doubles of history state per integration point: the element's POINT_STATE when it declares
// one (an element with state of its own beside its material's: the force-based beam keeps its
// section data and its element values there, read through the same point views), otherwise its
// material's NSTATE. The kernels allocate, commit and revert this much per point.
template <class E>
constexpr int point_state_size() {
  if constexpr (requires { E::POINT_STATE; }) {
    static_assert(E::POINT_STATE >= E::Material::NSTATE, "POINT_STATE holds the material's state too");
    static_assert(E::NSTATE == E::NGP * E::POINT_STATE, "NSTATE = NGP * POINT_STATE");
    return E::POINT_STATE;
  } else {
    return E::Material::NSTATE;
  }
}

// Whether the stable-step tangent can change during a stage; the explicit time loop re-checks
// the stable step only where it can. Optional constant STABILITY_CONSTANT; without it, a
// material without state is constant and one with state is not.
template <class M>
constexpr bool stability_may_change() {
  if constexpr (requires { M::STABILITY_CONSTANT; }) return !M::STABILITY_CONSTANT;
  else return M::NSTATE > 0;
}

// Optional: the stable-step tangent is a fixed reference tangent times one factor >= 0 per
// point,
//   stability_tangent(p, committed) = stability_scale(p, committed) * stability_reference(p).
// The stiffness of an element whose points all use the reference is a sum of positive
// semidefinite terms, so the element's largest omega^2 is at most the largest factor of its
// points times that of the reference: the periodic re-check needs one eigenvalue per element
// and stage, then only the factors (elements: max_omega_sq_reference, max_omega_sq_bound).
template <class M>
concept ScaledStability = requires(const typename M::Params& p, Strided<const double> c, double (*D)[M::NSTRAIN]) {
  { M::stability_scale(p, c) } -> std::same_as<double>;
  M::stability_reference(p, D);
};

// An (element, material) pair that can be instantiated as a batch.
template <class E, class M>
concept CompatiblePair = Element<E> && (Material<M> || Section<M> || ShellSection<M> || M::KIND == MaterialKind::None) && (E::MATERIAL_KIND == M::KIND);

}  // namespace femorax
