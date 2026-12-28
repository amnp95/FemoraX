#pragma once

// Runs a model's process (patterns, recorders, set_time, load_const, explicit and implicit
// analysis stages) on the device. Implicit stages: exec/implicit_stage.hpp.
//
// Integrators, ported from OpenSees (commit 955ceb0), on lumped (diagonal) mass:
//   ExplicitDifference  SRC/analysis/integrator/ExplicitDifference.cpp
//     newStep: v(n+1/2) = v(n-1/2) + dt a(n); u(n+1) = u(n) + dt v(n+1/2); t += dt
//     solve:   a(n+1) = R / m, R = -f(u(n+1), v(n+1/2)) - m r ag(t)   (accel set to 0)
//     update:  recorded v = v(n+1/2) + (dt/8) (3 a(n+1) + a(n))
//   CentralDifference   SRC/analysis/integrator/CentralDifference.cpp
//     loads at t(n); "garbage" v = -u(n-1)/(2dt), a = (u(n-1) - 2u(n))/dt^2;
//     u(n+1) = R / (m/dt^2 + c/(2dt)), R = -f(u(n), v) - m a - m r ag(t(n));
//     v = (3u(n+1) - 4u(n) + u(n-1))/(2dt), a = (v - v_prev)/dt; t += dt at commit.
//     Only with lumped mass and mass-proportional damping (io/support.cpp), so the system
//     is diagonal.
// Time accumulates as in OpenSees (t += dt in double, once per step), and a final_time stage
// steps while t < final_time, as Femora's Tcl loop does.
//
// Checks: the device memory estimate before anything is allocated; the stable step at the
// start of each stage and, when a material has history (PressureDependMultiYield stiffens
// with confinement), again every stable_step_check_interval steps (stops unless
// allow_unstable_dt, which warns once with the new limit); NaN/Inf in the displacements
// every nan_check_interval steps (and at the end of each stage).

#include <cstdint>
#include <string>
#include <vector>

#include "compile/batches.hpp"
#include "compile/lts_levels.hpp"
#include "compile/renumber.hpp"
#include "io/model.hpp"

namespace femorax::exec {

struct RunOptions {
  compile::Renumbering renumbering = compile::Renumbering::RCM;
  int nan_check_interval = 100;
  int stable_step_check_interval = 100;  // 0: only at the start of each stage
  bool verbose = true;
  // Progress records for Femora on standard output (exec/progress.hpp; `femorax run --progress`): each stage's start,
  // its progress at most twice a second, and its end.
  bool progress = false;
  // Several processes (MPI): cut the model into one piece per process (docs/design.md, "Multi-node: the plan");
  // false: every process runs the whole model (tests), one writes the recorders.
  bool pieces_from_processes = true;
  bool vtkhdf_single_precision = false;  // VTKHDF responses as float32 (computation stays FP64)
  // H5DRM: history samples on the device per pattern (0: from a 256 MB budget; tests set 2).
  std::int64_t drm_window_samples = 0;
  // Local time stepping in explicit stages (docs/design.md, "Local time stepping"; step 3b,
  // a developer option until the schema option): each element at the coarsest level its own
  // stable step allows, the stage's dt as the coarse step. Two levels for now: every equation
  // above level 0 takes ratio^(levels-1) substeps (the stabilized leapfrog LTS, lts_nu). Only
  // undamped models without material state; with one level the stage is the usual one.
  bool local_time_stepping = false;
  // Pile-soil interfaces through FemoraX's measured spring (docs/design.md, "Embedded piles"): a
  // developer option, hidden while OpenSees' EmbeddedBeamInterfaceP is ported (the app sets it from
  // FEMORAX_PILE_SPRING=1). Without it a model with /interfaces/piles is refused.
  bool pile_spring = false;
  compile::LtsOptions lts{};
  double lts_nu = 0.05;
  // Contacts solved in the step (exec/solved_contacts.hpp): when the sweeps of a step stop.
  double contact_tolerance = 1e-4;
  int contact_sweeps = 200;
  int contact_way = 0;  // SolvedContacts::Way
};

struct StageReport {
  std::string name;
  std::string integrator;
  std::int64_t steps = 0;
  double dt = 0, critical_dt = 0;  // critical_dt: at the start of the stage
  double min_critical_dt = 0;       // the smallest stable step of the stage's checks
  // A dynamic purpose step (explicit): how often its step was shortened when the stable step fell, and its smallest
  // step (0 when it never changed).
  std::int64_t dt_changes = 0;
  double min_dt = 0;
  // Contacts solved in the step (docs/design.md): how many act, and at the stage's end how many are closed and slide; the largest
  // overlap at a step's end, the energy they took from the model in impacts and in sliding, the sweeps a step takes (the mean
  // and the most) and the steps that ended before the sweeps had converged.
  std::int64_t contacts = 0, contacts_closed = 0, contacts_sliding = 0;
  double contact_overlap = 0, contact_impact_loss = 0, contact_friction_loss = 0, contact_sweeps = 0;
  std::int64_t contact_most_sweeps = 0, contact_unfinished = 0;
  std::vector<double> contact_forces;  // [3 x contacts], at the stage's end: normal and two tangents (this process's contacts)
  double cable_step_ratio = 0;  // explicit stages with tension-only cables: the step over the cables' own stable step
  double seconds = 0;  // wall time of the time loop (device work included)
  // Implicit stages: Newton iterations and Krylov iterations in total, and the solver.
  std::int64_t newton_iterations = 0, krylov_iterations = 0;
  // Implicit stages, Femora's recovery: retries, steps split into substeps, and commits
  // (steps plus substeps).
  std::int64_t retries = 0, substepped = 0, commits = 0;
  std::string solver;
  // Static stages solved by dynamic relaxation: their pseudo steps, and the reference force of the unbalanced force
  // ratio at the stage's end (kept for the whole run).
  std::int64_t relaxation_pseudo_steps = 0;
  double relaxation_reference = 0.0;
  std::int64_t relaxation_pieces = 0;  // the pieces its load steps were balanced in (one each when none stalled)
  std::int64_t relaxation_blocks = 0;  // the tie blocks of relaxation's mass
  double relaxation_mass_factor = 1.0;  // relaxation's mass at the end over the density scaling's (doubled on divergence)
  std::int64_t relaxation_probes = 0, relaxation_unstable = 0;  // the divergence watch's stability checks; unstable
  // Explicit stages with local time stepping: the levels, the substeps of the fine equations
  // per step, the elements evaluated in the substeps, and the estimated gain over a global step.
  int lts_levels = 1, lts_substeps = 1;
  std::int64_t lts_fine_equations = 0, lts_substep_elements = 0;
  double lts_speedup = 1.0;
};

struct RunReport {
  std::string force_settings, force_settings_source;
  double compile_seconds = 0, setup_seconds = 0, total_seconds = 0;
  std::int64_t equations = 0, elements = 0, records = 0;
  // Elements whose model mass is consistent and which explicit stages ran with their lumped mass (0 without an
  // explicit stage or without such elements; docs/design.md, "Structures: mass and damping standard").
  std::int64_t explicit_lumped_elements = 0;
  std::int64_t explicit_shells = 0;  // shells in an explicit stage (their rotary inertia: docs/deviations.md, "Shells")
  std::int64_t device_bytes_estimate = 0, device_bytes_free = -1;
  std::vector<StageReport> stages;
};

// Throws io::ModelError (instability, NaN, memory) and io::UnsupportedComponent.
RunReport run_model(const io::Model& model, const RunOptions& options);
// A run on several processes whose model was read and cut by the distributed setup (compile/distributed.hpp): this
// process's piece, already numbered; the rest as run_model.
RunReport run_model(const compile::DistributedPiece& piece, const RunOptions& options);

// Device bytes a run of `model` allocates (checked against free memory before allocating):
// the compile step's data, the force object's vectors and gather, the geometry cache and
// element constants (assumed built), the implicit stages' vectors, stored tangents and
// Krylov work vectors (GMRES's basis when a stage's operator may be non-SPD), and the
// recorders. test_memory_estimate checks it against the allocated peak.
std::int64_t estimate_device_bytes(const io::Model& model, const compile::Compiled& c);

}  // namespace femorax::exec
