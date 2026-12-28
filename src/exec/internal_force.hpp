#pragma once

// Internal plus Rayleigh damping force of all element batches:
//   f = sum over elements of fe(u, v), assembled into equation space.
// Every registered (element, material) pair runs through the same composable kernels
// (exec/element_kernels.hpp) and assembly machinery (exec/assembly.hpp). Choices, all
// giving bit-identical element forces on a given backend:
//   Layout::Flat        one thread per element
//   Layout::Team        one thread per Gauss point, elements_per_team elements per team
//   Scatter::Gather     elements write their own slots in locality order, then each
//                       equation adds its slots in a fixed order (deterministic; default)
//   Scatter::Atomic     atomic adds (order varies between runs; developer option)
//   Scatter::Colored    one launch per color (deterministic; needs the compile step's
//                       coloring; developer option)
//   Geometry::Recompute / Geometry::Cached
//   Layout::Auto, Geometry::Auto   each batch its faster one on this backend (Batch::choose), a fixed rule of its element,
//                       material and size, never a timing: the same choice in every run
//   MaterialPath::Fused      the material update inside the element kernel
//   MaterialPath::Compacted  for split materials (PressureDependMultiYield): predictor pass,
//                            the plastic points compacted, corrector on those only, then
//                            the element kernel (exec/compacted_kernels.hpp); same bits on
//                            host backends, rounding on GPUs
// Users never choose: exec/force_settings.hpp picks the settings. All memory is allocated
// in the constructor; compute() allocates nothing.

#include <Kokkos_Core.hpp>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "compile/batches.hpp"
#include "exec/assembly.hpp"
#include "physics/operators/element_operator.hpp"

namespace femorax::exec {

enum class Layout { Flat, Team, Auto };
enum class Scatter { Gather, Atomic, Colored };
enum class Geometry { Recompute, Cached, Auto };
// Layout::Auto. A CPU runs one thread per element. So does a device once a batch fills it; a smaller batch leaves threads
// idle, and a team per element with a thread per point uses them. Team is taken for elements with several points when the
// batch has at most default_concurrency() / team_share elements; 0: never. history: a material with one, whose update
// takes longer. Measured on an H200 (270,336 threads):
// - 8 points (stdBrick), 4,224 and 11,264 elements: crossovers 4,000 to 7,000 (elastic) and 10,000 to 15,000 (PDMY, PIMY
//   and ManzariDafalias, yielding and unloading); at 512 elements Team is 1.4 and 2.5 to 4 times faster, at 262,144 Flat
//   2.8 and 1.1 to 1.4 times;
// - 4 points (TenNodeTetrahedron), 16,896 with history: crossovers between 13,000 and 24,000 (PDMY, DruckerPrager); at
//   2,058 elements Team is 2.1 and 1.6 times faster. Elastic, Flat is the faster one from 750 elements on.
constexpr int team_share(int points, bool history) {
  return points >= 8 ? (history ? 24 : 64) : (history ? 16 : 0);
}
enum class MaterialPath { Fused, Compacted };
// Beams with fiber sections and shells with layers (docs/design.md, "Fiber sections", "Shells"): Flat is one thread per
// element; Lanes a team per element with its vector lanes over the fibers or layers; Auto takes Lanes on a device whose
// threads run in lockstep (simd_width() > 1) for a batch of at most fiber_lanes_share(nodes) elements per fiber or layer of
// its size class, where one thread per element leaves most of the device idle, and Flat otherwise. The H200's crossovers
// (benchmarks/README.md):
// - beams (2 nodes): about 3,000 elements with 32 fibers, 8,000 with 100;
// - triangles (3), 16 layers: about 9,000 once they crack; at 2,000 Lanes is 4 times faster;
// - quads (4), 16 layers: 3,500 before they crack, 7,000 after; at 1,000 Lanes is 3 to 6 times faster.
// A section may say that its lanes never pay (lanes_pay: shells of elastic and steel plates only).
enum class FiberLayout { Auto, Flat, Lanes };
constexpr int fiber_lanes_share(int nodes) { return nodes == 2 ? 80 : nodes == 3 ? 512 : 256; }

const char* to_string(Layout l);
const char* to_string(Scatter s);
const char* to_string(Geometry g);
const char* to_string(MaterialPath m);

struct ForceSettings {
  Layout layout = Layout::Flat;
  Scatter scatter = Scatter::Gather;
  int elements_per_team = 0;  // team layout (and Auto's); 0 = the backend's default
  Geometry geometry = Geometry::Recompute;
  MaterialPath material = MaterialPath::Fused;  // batches without a split material: Fused
  FiberLayout fibers = FiberLayout::Auto;        // beams with fiber sections
  bool deterministic() const { return scatter != Scatter::Atomic; }
};

// "flat_gather_cached", "team_gather_ept4", "flat_gather_cached_compacted", "auto_gather_ept4_auto" (batches that choose
// differently), ...;
// parse_settings reads the same form.
std::string to_string(const ForceSettings& s);
bool parse_settings(const std::string& text, ForceSettings& out);

// The matrix-free operator (docs/design.md, "The matrix-free operator"): where the
// Gauss-point tangent comes from. Auto: Constant when every material in the model has a
// constant tangent, Stored otherwise. Constant falls back to Stored for a material whose
// tangent is not constant; Stored needs enable_stored_tangents().
enum class TangentSource { Auto, Constant, Stored, Recomputed };
const char* to_string(TangentSource t);

struct OperatorSettings {
  Scatter scatter = Scatter::Gather;
  Geometry geometry = Geometry::Auto;  // each batch's own choice; Cached falls back to Recompute without a cache
  TangentSource tangent = TangentSource::Auto;
};
std::string to_string(const OperatorSettings& s);  // "gather_cached_constant", ...

// Whether the geometry cache is built: On, Off, or Auto (built when the model, the cache
// and the work vectors fit in 80% of the device's free memory; not built if the free
// memory is unknown).
enum class GeometryCache { Auto, On, Off };

// The points of a material whose committed stress lies outside its strength (InternalForce::strength_excess).
struct StrengthExcess {
  std::int64_t points = 0;   // integration points of the material
  std::int64_t outside = 0;  // of which outside its strength
  double largest = 0.0;      // the largest ratio of the stress measure to its limit
};

class InternalForce {
 public:
  explicit InternalForce(const compile::Compiled& c, GeometryCache cache = GeometryCache::Auto);
  ~InternalForce();
  InternalForce(const InternalForce&) = delete;
  InternalForce& operator=(const InternalForce&) = delete;

  // f = internal + damping force at (u, v). Cached geometry without a cache falls back to
  // recomputing (same bits). Allocates nothing.
  void compute(const ForceSettings& settings);

  // The settings compute() runs (cache fallback, elements-per-team clamp).
  ForceSettings resolve(const ForceSettings& settings) const;

  // Equation-space vectors, device-resident. Set u and v before compute().
  Vec u, v, f;
  // The step of the next compute(), store_tangents() and operator evaluation (the time
  // loops set it; static stages and evaluations outside a stage keep dynamic = 0). Every
  // material update in the kernels receives it (physics/contracts.hpp, StepContext).
  StepContext step{};
  void fill(double u0, double v0);

  std::int32_t num_equations() const { return neq_; }
  std::int64_t num_elements() const;
  bool has_geometry_cache() const { return has_cache_; }
  // Whether a batch's material splits into predictor and corrector (MaterialPath::Compacted
  // changes something), and how many points took the corrector in the last compute.
  bool has_split_material() const;
  std::int64_t last_plastic_points() const { return last_plastic_points_; }
  bool has_coloring() const { return has_coloring_; }
  std::int64_t geometry_cache_bytes() const { return cache_bytes_; }
  std::int64_t gather_bytes() const { return gather_.bytes(); }
  // Device bytes held by this object.
  std::int64_t device_bytes() const;

  // --- Matrix-free operator: K_eff = k.stiffness K_t + k.damping C + k.mass M (with the
  // nodal masses), applied element by element through the force kernels' scatter. All
  // vectors in equation space, on the device; nothing is allocated in these calls.
  // u: the displacement whose tangent is used (Recomputed, store_tangents).
  OperatorSettings resolve(const OperatorSettings& s) const;
  void apply_operator(const OperatorCoefficients& k, const OperatorSettings& s, const Vec& u,
                      const Kokkos::View<const double*, Space>& x, const Vec& y);
  void operator_diagonal(const OperatorCoefficients& k, const OperatorSettings& s, const Vec& u,
                         const Vec& d);
  // y = M r_d for the rigid unit translation r_d in direction d (0-based) of every element
  // DOF, the moving base's fixed DOFs included, plus the nodal masses: the UniformExcitation
  // load is -ag M r_d (Brick::addInertiaLoadToUnbalance). With a consistent mass the free
  // DOFs next to the base are loaded through their coupling to it.
  void mass_times_ground(int direction, const OperatorSettings& s, const Vec& u, const Vec& y);
  // Allocates the per-point tangent storage (setup; packed for declared-symmetric tangents). Elements that work their tangent
  // out from what they keep per shape (elastic shells, damped or not) need none.
  void enable_stored_tangents();
  bool has_stored_tangents() const { return stored_; }
  std::int64_t stored_tangent_bytes() const { return stored_bytes_; }
  // State determination for TangentSource::Stored: D at every point at u.
  void store_tangents(const Vec& u, const OperatorSettings& s);
  // A multi-node run (docs/design.md, "Multi-node: the plan"): tangent_symmetry, constant_tangents, has_state,
  // state_is_linear and stability_may_change answer for the whole model, every piece's batches, so every process
  // takes the same decisions before its collective calls (the Krylov solver, the tangent source and its Jacobi setup,
  // the stable step's re-check). `max` is the processes' maximum.
  void combine_over_pieces(const std::function<double(double)>& max);
  // The weakest declared tangent symmetry over the batches (TangentSymmetry).
  TangentSymmetry tangent_symmetry() const;
  bool constant_tangents() const;  // every material has CONSTANT_TANGENT

  // Material history state (committed and trial buffers per batch). The force kernels
  // read the committed state and write the trial one; commit_state makes the trial state
  // committed (a swap: the update writes every trial value). Nothing to revert: the next
  // force evaluation starts from the committed state again.
  bool has_state() const;
  // Whether every batch with state is linear in its displacement history (Uniform damping on an
  // elastic material or section, a force-based beam with such a section): no material that can
  // yield.
  bool state_is_linear() const;
  // The tag of an element whose element iteration failed (the force-based beam) in the trial state
  // (after a force evaluation) or in the committed state (after a commit), or -1. Only batches
  // whose elements record it are read: models without force beams pay nothing.
  io::Tag failed_element(bool committed = false) const;
  // The points of model material `material` (an index into model.materials) whose committed stress lies
  // outside the material's strength, as after an elastic stage loaded beyond it (contracts.hpp,
  // kStrengthRatio; zeros for materials without such a measure). This process's points only.
  StrengthExcess strength_excess(std::int32_t material) const;
  void commit_state();
  // updateMaterialStage: sets the stage of model material `material` (index into
  // model.materials) in every parameter set that uses it. Returns false if none does.
  bool set_material_stage(std::int32_t material, int stage);
  // Explicit stages lump the mass of elements whose model asks for a consistent one (stdBrick without -lumped, beams
  // and trusses with -cMass; docs/design.md, "Structures: mass and damping standard"): `lumped` true switches them to
  // their lumped form, false restores the model's mass for implicit and static stages. Returns the number of elements
  // of this piece whose model mass is consistent.
  std::int64_t set_explicit_mass(bool lumped);

  // Element output for recorders (VTKHDF): select_elements fixes the elements (by tag) and their
  // output rows, once; element_output writes, for the current u and the committed state, each
  // element's values to out(offset + row * width + c): which 0 stress3D6, 1 strain3D6 (width 6,
  // averaged over the points as the element does), 2 force3D, 3 localForce3D (width 12, the
  // members' end forces), 4 shellForce8 (width 8, the shells' section forces averaged over the points;
  // exec::cell_response_width). An element type without the response: zeros.
  // missing_ok: a multi-node run's piece selects the elements it holds and skips the others' (their rows untouched).
  int select_elements(const std::vector<io::Tag>& tags, bool missing_ok = false);
  // The rows (positions in `tags`) a selection holds: on a piece, its own elements'.
  const std::vector<std::int32_t>& selected_rows(int selection) const {
    return selections_.at(static_cast<std::size_t>(selection)).host_rows;
  }
  void element_output(int selection, int which, const Vec& out, std::int64_t offset);

  // H5DRM effective forces of the DRM elements of batch `batch` (exec/drm_load.hpp,
  // kernels::launch_drm_forces) into slots(base + a * n + i).
  void drm_forces(int batch, const Kokkos::View<std::int32_t*, Space>& elems,
                  const Kokkos::View<std::uint32_t*, Space>& masks, const Kokkos::View<std::int32_t*, Space>& node_slot,
                  const Vec& du, const Vec& da, const Vec& dv, bool damped, const Vec& sc, const Vec& st,
                  const Vec& slots, std::int64_t base);
  // Whether batch `batch`'s DRM forces use the element's own force with a DRM state of their
  // own (a linear material with state: Uniform-damped elastic), and the doubles of that state
  // in one buffer for n DRM elements (both sides of the split).
  bool drm_needs_state(int batch) const;
  std::int64_t drm_state_doubles(int batch, std::int32_t n) const;

  // Element subsets (local time stepping, docs/design.md): member[b][e] marks element e of
  // batch b (the compile step's order, real elements); returns the subset's id. Setup work.
  int add_element_subset(const std::vector<std::vector<std::uint8_t>>& member);
  std::int64_t subset_elements(int subset) const;
  // f at (u, v) when only the subset's elements changed since the last compute() with the
  // gather scatter: the subset's elements are evaluated (fused material path) into their own
  // slots, the other elements keep the slots of that compute, then every equation adds its
  // slots. Bit for bit what compute() would give if the others' forces are unchanged.
  void compute_subset(const ForceSettings& settings, int subset);

  // Exact constraints (embedded nodes): u, v, f span the constrained DOFs' slots after the
  // equations; compute fills them from the equations first and adds their forces back after.
  // expand_slots(u) refreshes the slots of u (before recording a constrained node).
  void expand_slots(const Vec& x) const;
  void expand_slots(const Vec& x, const Vec& y) const;  // both in one launch
  void contract_slots(const Vec& y, bool squared = false) const;
  static int row_lanes(const std::vector<std::int64_t>& start);  // vector lanes for rows of these starts
  void copy_equations(const Vec& dst, const Vec& src) const;  // the first num_equations values
  // dst (num_slots long) = src's equations, then its slots expanded: a velocity or an
  // acceleration with the constrained nodes' values, for the recorders.
  void expanded_copy(const Vec& src, const Vec& dst) const {
    copy_equations(dst, src);
    expand_slots(dst);
  }
  bool has_constraints() const { return nslots_ > neq_; }
  // Staged construction (docs/design.md, "Activation and deactivation"), set between stages. Each batch's activity
  // (compile order): a batch switched on takes its reference displacement from the current u (its slots expanded)
  // and a fresh material state; one switched off has its gather slots zeroed and is not launched.
  void set_batch_activity(const std::vector<std::int8_t>& active);
  // Each constraint row's activity: an inactive row passes no motion and no force (its slot held at its value),
  // a row that turns active connects without force: every slot's offset keeps its current value continuous.
  void set_row_activity(const std::vector<std::int8_t>& slot_active);
  // The nodal masses and their shares after compile::assemble_masses changed them.
  void refresh_masses(const compile::Compiled& c);
  // The equations' assembled lumped masses for the stable step of elements that take them.
  void set_assembled_masses(const compile::Compiled& c);
  // The equations' activity (compile::Compiled::equation_active). An inactive equation is an identity row of the
  // operator (and 1 on its diagonal), so implicit and static stages leave it where it is once its residual is zeroed.
  void set_equation_activity(const std::vector<std::int8_t>& eq_active);
  void zero_inactive(const Vec& r) const;  // r on the equations: zero on the inactive ones
  // y += x on the inactive equations (identity rows of the operator). Public: nvcc does not take a device lambda in a
  // private member function.
  void add_identity(const Kokkos::View<const double*, Space>& x, const Vec& y) const;
  bool batch_active(std::size_t i) const;

  // PML layers between static and dynamic stages (docs/design.md, "PML"): elastic soil in static stages, which
  // carries the ground beside it, absorbing in dynamic ones. begin_static_pml is called at the start of every static
  // stage of a model with active PML elements (false: a dynamic stage came before, which the layer cannot go back
  // from). begin_dynamic_pml at the start of a dynamic one: after static stages it keeps the layer's static force,
  // which compute() adds from then on, and takes the current u as the displacement the layer's motion is measured
  // from. pml_elements: marks the active PML elements, as add_element_subset takes them.
  bool begin_static_pml();
  void begin_dynamic_pml(const ForceSettings& settings, const std::vector<std::vector<std::uint8_t>>& pml_elements);
  void add_slot_offset(const Vec& x) const;  // public: nvcc refuses device lambdas in private members
  // expand_slots(u) plus the rows' offsets (staged construction): for displacements (recorders).
  void expand_displacement(const Vec& x) const {
    expand_slots(x);
    add_slot_offset(x);
  }

  // Smallest stable explicit step over the elements of the chosen batches (docs/design.md,
  // "Stable time step"): all of them, or only those whose stable step can change during a
  // stage (contracts.hpp, stability_may_change), or only those whose step cannot (the links apart: they must not set a
  // stage's step), or only the links or the cables.
  enum class Batches { All, Changing, Fixed, Links, Cables };
  double min_critical_dt(ExplicitScheme scheme, Batches which = Batches::All) const;
  // Every element's own stable step, per batch (the compile step's batch order, real elements):
  // the input of the local time stepping levels (compile/lts_levels.hpp).
  std::vector<std::vector<double>> element_critical_dts(ExplicitScheme scheme) const;
  bool stability_may_change() const;
  // The periodic re-check: prepare at the start of an explicit stage (the reference omega^2
  // per element of ScaledStability materials), then a lower bound of the Changing batches'
  // stable step (exact for the batches without ScaledStability).
  void prepare_stability_bounds();
  double min_critical_dt_bound(ExplicitScheme scheme) const;

  static int default_elements_per_team();
  int max_elements_per_team() const;  // smallest over the batches' scratch needs

  struct Batch;  // one per registered pair present (internal_force.cpp)

 private:
  std::int32_t neq_ = 0, nslots_ = 0, nnodes_ = 0;
  Kokkos::View<std::int64_t*, Space> con_start_, eq_start_;
  Kokkos::View<std::int32_t*, Space> con_eq_, eq_slot_, eq_target_;
  Vec con_w_, eq_w_;
  Vec slot_offset_;  // the rows' offsets (staged construction: rows connected without force)
  bool slot_offset_on_ = false;
  // Host copies of the rows' weights (expand: per row; contract: per equation's slots), for set_row_activity.
  std::vector<double> host_con_w_, host_eq_w_;
  std::vector<std::int32_t> host_eslot_;
  std::vector<std::int64_t> host_con_start_;
  Kokkos::View<std::int8_t*, Space> eq_inactive_;  // [num_equations] 1 inactive; empty when every equation is active
  struct ModelWide {  // combine_over_pieces: the other pieces' answers
    TangentSymmetry symmetry = TangentSymmetry::SymmetricPositiveDefinite;
    bool state = false, nonconstant = false, nonlinear_state = false, may_change = false;
  } wide_;
  // Vector lanes per row for the expand and the contract: 1 (one thread a row, the plain loop) on CPU
  // backends and for short rows; simd_width() on GPUs when the rows are long (OpenSees' exact pile tie:
  // rows of a few hundred weights), so a warp sums a row and many rows are in flight.
  int con_lanes_ = 1, eq_lanes_ = 1;
  Vec ux_, xx_, yy_;  // the implicit operator's work vectors with the slots
  void require_no_constraints(const char* what) const;
  bool has_cache_ = false, has_coloring_ = true;
  enum class PmlStage { None, Static, Dynamic } pml_stage_ = PmlStage::None;
  Vec pml_static_force_;  // per equation, empty without static stages before the shaking
  std::int64_t cache_bytes_ = 0, stored_bytes_ = 0, last_plastic_points_ = 0;
  bool stored_ = false;  // enable_stored_tangents() was called
  Vec coords_;
  Vec nodal_mass_;
  Vec nodal_alpha_mass_;           // alphaM M of the nodal masses (docs/design.md, "Structures")
  bool nodal_damping_ = false;     // some nodal mass lies in a region with alphaM != 0
  Kokkos::View<std::int8_t*, Space> eq_dof_;
  SlotGather gather_;
  std::vector<std::unique_ptr<Batch>> batches_;
  std::vector<std::vector<io::Tag>> batch_tags_;        // element tags per batch (-1: padding)
  struct Selection {
    std::vector<Kokkos::View<std::int32_t*, Space>> elems, rows;  // per batch
    std::vector<std::int32_t> host_rows;                          // every row selected, in batch order
  };
  std::vector<Selection> selections_;
  struct Subset {
    std::vector<Kokkos::View<std::int32_t*, Space>> lists;  // per batch
    std::vector<std::int32_t> count;
    std::int64_t elements = 0;
  };
  std::vector<Subset> subsets_;
};

}  // namespace femorax::exec
