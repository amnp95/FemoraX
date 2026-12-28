#pragma once

// Element batches, assembly maps, lumped mass and (on request) element coloring: host data
// built once per analysis stage, laid out exactly as the device arrays (memory contract
// rule 2).
//
// One batch per registered (element, material) pair (compile/registry.hpp). Per-element
// arrays are structure of arrays, value[k * padded + e], with padded = number of elements
// rounded up to the SIMD width; padding elements are inert (equations -1, never scattered).
//
// Subdomains: the compile step sees the whole model, and everything after it works in the
// subdomain's local numbering (internal node and equation indices); global tags appear
// only in the maps kept here. For now the model is one subdomain: every node owned, no
// ghost nodes (docs/design.md, "Multi-GPU").

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "compile/contacts.hpp"
#include "compile/dof_numbering.hpp"
#include "compile/registry.hpp"
#include "compile/renumber.hpp"
#include "io/model.hpp"
#include "physics/contracts.hpp"

namespace femorax::compile {

struct ParamSet {  // one per distinct (element group, damping region) in a batch
  std::int32_t group = 0;     // index into model.elements
  std::int32_t material = 0;  // index into model.materials
  std::int32_t region = -1;   // index into model.rayleigh, -1 for none
  Rayleigh damping;
  registry::ParamBlob element;  // the element's typed Params

  template <class Elem>
  typename Elem::Params params() const {
    return element.as<typename Elem::Params>();
  }
};

struct Batch {
  int pair = -1;  // registry pair index (element entry, material entry)
  io::ElementType element = io::ElementType::StdBrick;
  int nnode = 0, ndof = 0;
  int nstate = 0;           // material history doubles per element (Elem::NSTATE), per buffer
  // Bytes per element of the compacted corrector path's buffers (exec/compacted_kernels.hpp:
  // stress, tangent and strain per point, a flag and a list entry), for split materials.
  int compact_bytes = 0;
  // Doubles per element of the geometry cache (and the element constants built with it); 0
  // when the element's geometry may not be cached.
  int geometry_doubles = 0;
  bool share_shapes = true;  // CompileOptions::share_shapes
  // GPUs: the elements' distinct shapes (compile/shapes.hpp); the geometry is stored once per shape. Empty: once per
  // element (hosts then share the rows that are equal: kernels::share_equal_rows).
  std::vector<std::int32_t> shape;          // [padded]: the element's shape (0 for padding)
  std::vector<std::int32_t> shape_element;  // [shapes, padded as the batch]: the element whose geometry the shape takes
  std::int32_t geometry_rows() const { return shape.empty() ? padded : static_cast<std::int32_t>(shape_element.size()); }
  std::int64_t geometry_bytes() const {
    return static_cast<std::int64_t>(geometry_doubles) * geometry_rows() * 8 + static_cast<std::int64_t>(shape.size()) * 4;
  }
  // Doubles per element of the stored Gauss-point tangents of implicit stages (packed when
  // the tangent is declared symmetric); 0 for materials with a constant tangent.
  int tangent_doubles = 0;
  // The material's declared tangent symmetry.
  TangentSymmetry tangent = TangentSymmetry::SymmetricPositiveDefinite;
  std::int32_t count = 0;   // real elements
  std::int32_t padded = 0;  // count rounded up to the SIMD width; without one (a host), to an odd number
  std::vector<io::Tag> tag;         // [padded]; -1 for padding
  std::vector<std::int32_t> node;   // [nnode * padded]: internal node index, -1 padding
  std::vector<std::int32_t> eq;     // [ndof * padded]: equation, -1 fixed or padding
  std::vector<std::int32_t> param;  // [padded]: index into params (0 for padding)
  std::vector<ParamSet> params;
  // Coloring, only when CompileOptions::build_coloring: no two elements of one color share
  // an equation. color_start has num_colors + 1 entries; color_elements lists batch
  // positions of each color, in batch order. Batch order itself is never changed by it.
  std::vector<std::int32_t> color_start, color_elements;
  // Activity signature (Compiled::signatures): the activation actions naming the batch's elements; 0: none. Elements
  // that switch on and off together share batches, so a batch is wholly active or inactive.
  std::int32_t signature = 0;
  std::int32_t num_colors() const {
    return color_start.empty() ? 0 : static_cast<std::int32_t>(color_start.size()) - 1;
  }
  bool has_coloring() const { return !color_start.empty(); }
};

struct Subdomain {
  int id = 0, count = 1;
  std::vector<std::int32_t> owned_nodes;  // internal node indices this subdomain owns
  std::vector<std::int32_t> ghost_nodes;  // internal node indices owned elsewhere (none yet)
  // A piece of a multi-node run (docs/design.md, "Multi-node: the plan"; count > 1): its equations in the whole model's
  // numbering, which it owns (the lowest piece touching an equation owns it: dot products), and
  // for each neighbouring piece the local equations they share, in global order (the same order on both sides).
  std::vector<std::int64_t> global_equation;  // [local equations] -> the whole model's equation
  std::int64_t global_equations = 0;
  std::vector<std::int8_t> owned_equation;    // [local equations]
  std::vector<std::int32_t> neighbour;        // the pieces sharing equations, ascending
  std::vector<std::vector<std::int32_t>> shared;  // [neighbour]: local equations, in global order
  // The constraint rows it shares with other pieces, the same way (the local rows, from 0): every piece with an element at
  // a constrained node holds its rows, and adds its own part of their forces and masses to the equations they retain.
  std::vector<std::int32_t> slot_neighbour;
  std::vector<std::vector<std::int32_t>> shared_slot;
  // [local nodes]: this piece is the lowest one holding the node: it counts the node's own masses and loads, and gives its
  // values to the recorders (every holder has them: a shared equation has the same value on every holder). Empty: one piece.
  std::vector<std::int8_t> reports_node;
};

struct Compiled {
  DofNumbering dofs;
  Ordering ordering;
  Subdomain subdomain;
  std::vector<double> coords;       // [3 * N] structure of arrays: x[N] y[N] z[N]
  std::vector<std::int8_t> eq_dof;  // [num_slots]: the nodal DOF (0-based) of each equation and slot
  std::vector<Batch> batches;
  std::vector<double> lumped_mass;  // [num_equations]: element lumped mass + nodal mass
  // The Plain patterns' reference loads, one vector per io::Model::plain_patterns entry
  // ([num_equations] each): a load on a fixed DOF dropped, one on a constrained DOF on its
  // retained equations with the constraint's weights (T^T P, OpenSees' Transformation handler).
  std::vector<std::vector<double>> plain_loads;
  Contacts contacts;           // solved in the step, not in a batch
  double cable_tension = 0.0;  // the largest tension of a cable in the model's own geometry
  // Element loads (schema 1.11): the Plain pattern (index into model.plain_patterns) of each
  // load-factor slot of the step context (StepContext::load), in pattern order.
  std::vector<std::int32_t> load_slot_pattern;
  // [num_equations]: sum over elements of alphaM_e * lumped mass (mass-proportional
  // damping coefficient per equation, for CentralDifference's diagonal system).
  std::vector<double> lumped_alpha_mass;
  // [num_slots]: the nodal masses alone (matrix-free M), the constrained DOFs' on their slots
  // (the operator applies them there, before the contraction: T^T M T exactly).
  std::vector<double> nodal_mass;
  // [num_equations]: each equation's nodal mass split equally among the element DOFs that touch
  // it (a partition of the assembled nodal mass): the share an element adds to its own mass in
  // its stable step (docs/todo.md item 22; elements that take it declare NODAL_MASS_IN_STEP).
  std::vector<double> nodal_mass_share;
  // CentralDifference with damped lumped constraint rows (docs/todo.md item 23): [num_slots - num_equations] the
  // alphaM mass of each slot of a lumped (not exact) row, zero for exact rows; [num_equations] the dominant lumping
  // of those slots' damping on the equations (their part of lumped_alpha_mass). Empty without such rows.
  std::vector<double> lumped_slot_alpha, lumped_slot_damping;
  // [num_slots]: alphaM times the nodal masses, alphaM of each node's Rayleigh region
  // (the nodal masses' damping C = alphaM M; zero without nodal masses in damped regions)
  std::vector<double> nodal_alpha_mass;
  // The explicit mass blocks of exact constraints (rigid links, diaphragms; docs/design.md,
  // "Exact constraints u = T q"): the equations coupled by T^T M T, block b's equations
  // eq[start[b] .. start[b + 1]), its dense M and alphaM M (row major, nb x nb) from
  // offset[b]. lumped_mass and lumped_alpha_mass hold the blocks' diagonals.
  struct MassBlocks {
    std::vector<std::int32_t> start{0}, eq;
    std::vector<std::int64_t> offset{0};
    std::vector<double> M, C;
    std::size_t count() const { return start.size() - 1; }
  } mass_blocks;
  // [num_equations] with exact constraints (else empty: lumped_mass serves): the mass the
  // explicit stages' ground motion acts on, (T^T M R)_q, without the rotary inertia that the
  // embedded rotation tie lumps onto translations.
  std::vector<double> ground_mass;
  // Activation and deactivation (docs/design.md, "Activation and deactivation"). signatures[s]: the actions (ordinals
  // into action_process_step) naming the elements of signature s, in process order; signature 0 names none.
  // batch_active: the batches active at the start (a batch whose first action activates it starts inactive).
  std::vector<std::vector<std::int32_t>> signatures{{}};
  std::vector<std::int32_t> action_process_step;  // [action] -> index into model.process
  std::vector<std::int8_t> action_activates;      // [action]: 1 activate, 0 deactivate
  std::vector<std::int8_t> batch_active;          // [batch], at the start
  // Set by assemble_masses for its set of active batches: [num_equations] equations an active element touches
  // (directly, or through a row whose node is active), [num_constrained] rows whose node and retained equations
  // are active. All 1 when every batch is active.
  std::vector<std::int8_t> equation_active, slot_active;
  std::vector<std::int32_t> node_region;  // [N]: the Rayleigh region damping the node's own mass, or -1
  std::vector<std::string> warnings;
};

struct Partition;
struct DistributedPiece;
// A multi-node run: a per-equation flag OR'ed over the pieces holding each equation, on every process at once (staged
// construction's activity; docs/design.md, "Multi-node: the plan"). Empty with one process.
using CombineActivity = std::function<void(const Subdomain&, std::vector<std::int8_t>&)>;
struct CompileOptions {
  Renumbering renumbering = Renumbering::RCM;
  int simd_width = 1;           // pad batches to a multiple of this (exec::simd_width()); 1: to an odd count
  bool build_coloring = false;  // only the colored scatter needs it
  // Store the geometry of elements of the same shape once. On GPUs (a SIMD width) a shape's geometry is its first
  // element's, which can differ from another's in the last bits; a host shares equal bits only (OpenSees' are kept).
  bool share_shapes = true;
  // A multi-node run: compile only this piece of the cut (its elements, the equations they touch, renumbered locally;
  // Compiled::subdomain describes the piece). Null: the whole model.
  const Partition* partition = nullptr;
  int piece = 0;
  // A piece from the distributed setup (compile/distributed.hpp): its own model's order, numbering and subdomain, taken
  // as they are. Null otherwise.
  const DistributedPiece* given = nullptr;
  CombineActivity combine_activity = {};
};

// Throws io::ModelError (constraint problems) or io::UnsupportedComponent (an element and
// material pair with no registered kernel).
Compiled compile_model(const io::Model& model, const CompileOptions& options);

// The masses for a set of active batches (docs/design.md, "Activation and deactivation"): the lumped mass and its
// alphaM part, the nodal masses and their shares, the constraint rows' masses (lumped rows and the exact mass blocks),
// the ground mass, and the activity of the equations and rows. Inactive batches give no mass; nodal masses on inactive
// equations and inactive rows are left out. compile_model calls it with its starting set; with every batch active
// it adds in the order it always did (the same bits).
void assemble_masses(const io::Model& model, Compiled& c, const std::vector<std::int8_t>& batch_active,
                     const CombineActivity& combine = {});

// The batch activity after action number `action` (an ordinal into Compiled::action_process_step).
std::vector<std::int8_t> batch_activity_after(const Compiled& c, std::vector<std::int8_t> active, std::int32_t action);
std::vector<std::int8_t> contact_activity_after(const Compiled& c, std::vector<std::int8_t> active, std::int32_t action);

// Bytes the device needs for the compiled model and an explicit stage: coordinates, maps,
// parameters, state, colorings, and the u, v, a, f, mass and external-force vectors.
// Device bytes of what the compile step's data needs on the device: coordinates, the
// batches' maps, material state and compacted-corrector buffers, parameter sets, colors.
// The run adds the force object's vectors, the gather, the geometry cache, the solvers and
// the recorders (exec::estimate_device_bytes).
std::int64_t memory_estimate_bytes(const Compiled& c);

}  // namespace femorax::compile
