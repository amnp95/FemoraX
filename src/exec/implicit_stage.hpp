#pragma once

// Implicit analysis stages (milestone 1b), matrix-free (docs/design.md, "Linear solvers"):
// Newmark (Transient) and LoadControl (Static) with the Linear, Newton and ModifiedNewton
// algorithms and the NormUnbalance, NormDispIncr and EnergyIncr tests. Every linear solve
// runs the automatic Krylov solver (CG or GMRES, from the declared tangent symmetry) with a
// Jacobi preconditioner on the matrix-free operator K_eff = c1 K_t + c2 C + c3 M.
//
// Ported from OpenSees, commit 955ceb0:
//   Newmark.cpp (form D, displ = 1): newStep, update, revertToLastStep; c1 = 1,
//     c2 = gamma/(beta dt), c3 = 1/(beta dt^2); predictor U = U_t,
//     Udot = (1 - gamma/beta) Udot_t + dt (1 - gamma/(2 beta)) Udotdot_t,
//     Udotdot = (1 - 1/(2 beta)) Udotdot_t - Udot_t/(beta dt); update U += dU,
//     Udot += c2 dU, Udotdot += c3 dU. The residual is
//     B = P - f_int(U) - C Udot - M Udotdot - M r ag(t)  (TransientIntegrator::formUnbalance;
//     the mass is the element's own: consistent, or a true lumped mass, docs/deviations.md).
//   LoadControl.cpp: lambda += dlambda (dlambda scaled by numIter / iterations of the last
//     step, clamped to [min, max]); the domain time is lambda. Static residual
//     B = P - f_int(U) (StaticIntegrator: no damping, no inertia); tangent K_t.
//   Linear.cpp, NewtonRaphson.cpp, ModifiedNewton.cpp: Linear solves once per step; Newton:
//     B, test start, then (tangent, solve, update, B, test) until the test passes;
//     ModifiedNewton: the tangent once per step, after the first B (-initial: the initial
//     stiffness in the stiffness term; -factoronce: kept across steps until a step fails its
//     test, when OpenSees resets factorOnce, or the step size changes, when Femora's
//     FemoraAnalyzeTransientStep issues the algorithm again). Matrix-free, "the tangent" is
//     the stored Gauss-point tangents and the preconditioner built from them.
//   Femora's recovery (schema 0.5, its FemoraAnalyzeTransientStep): a failed step reverts
//     to the committed state (Domain::revertToLastCommit, Newmark::revertToLastStep; the
//     solver's initial guess too) and is retried max_retries times at the same size, then
//     split into num_substeps steps per level down to num_sublevels; each commit records.
//     Static stages retry only (LoadControl rescales its increment by the failed attempt's
//     iterations, as OpenSees' newStep does).
//   CTestNormUnbalance / CTestNormDispIncr / CTestEnergyIncr: ||B||_2, ||dU||_2,
//     |dU . B_new| / 2 against the tolerance; failure after max iterations. Default test,
//     as OpenSees' analysis without one: NormUnbalance 1e-6, 25 iterations.
//
// Solver settings, automatic unless the model sets them (schema 0.3): relative tolerance
// 1e-12 (Newton-type algorithms accept a solve that stopped at the iteration limit after
// reducing the residual by six orders; the outer test governs); maximum iterations
// min(number of equations, 10000), at least 200; preconditioner Jacobi. A looser automatic
// tolerance for Newton (1e-10) made results differ from OpenSees' direct solves by 4.5e-8
// relative on the soil column, within the Newton test but more than necessary.

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "compile/batches.hpp"
#include "exec/ground_motion.hpp"
#include "exec/internal_force.hpp"
#include "exec/progress.hpp"
#include "exec/recorders.hpp"
#include "exec/solved_contacts.hpp"
#include "io/model.hpp"
#include "solvers/linear_solver.hpp"

namespace femorax::exec {

// What a relaxation load step that stalled down to its smallest piece adds to its failure message: when it stalled at
// least three times at one point of the load path (`stalls`: each stall's best ratio and piece width, since the last
// committed piece) and never more than ten times the tolerance, the balance has most likely reached the model's
// rounding limit, which smaller pieces cannot lower, and only a larger tolerance lets it pass (the bent's push on 0.5 m
// bricks: 1.16, 1.13, 1.15e-5 at tolerance 1e-5). Otherwise nothing. Said when the step fails, never decided earlier: a
// balance that stalled as close to the tolerance three times in a row went on with smaller pieces (the bent at 60
// degrees, docs/design.md, "General gravity").
std::string relaxation_floor_hint(const std::vector<std::pair<double, double>>& stalls, double tolerance);

struct ImplicitStageReport {
  std::int64_t steps = 0;
  std::int64_t newton_iterations = 0;  // total over the stage
  std::int64_t krylov_iterations = 0;  // total over the stage
  std::string solver;                  // "cg" or "gmres"
  std::string preconditioner;          // "jacobi", "chebyshev"
  int max_newton_iterations = 0;       // in one step
  bool fell_back = false;              // a CG solve needed GMRES
  // Recovery (schema 0.5): steps counts the stage's steps (Femora's loop counter); commits
  // also counts substeps. retries: attempts repeated at the same size; substepped: steps
  // split into substeps (at any level); failed_attempts: attempts that did not converge.
  std::int64_t commits = 0, retries = 0, substepped = 0, failed_attempts = 0;
  double seconds = 0.0;  // the stage's wall time
  // Dynamic relaxation: the pseudo steps of the stage, and the reference force its unbalanced force ratio was measured
  // against at the end (the largest unbalanced force at a load step's start so far in the run).
  std::int64_t relaxation_pseudo_steps = 0;
  double relaxation_reference = 0.0;
  std::int64_t relaxation_pieces = 0;  // the pieces the load steps were balanced in (one each when none stalled)
  std::int64_t relaxation_blocks = 0;  // the tie blocks of relaxation's mass (exec/relax_blocks.hpp), the most
  double relaxation_mass_factor = 1.0;  // relaxation's mass at the end, over the density scaling's (doubled on divergence)
  // The divergence watch's stability checks, and those that found the pseudo motion unstable (the others: transients).
  std::int64_t relaxation_probes = 0, relaxation_unstable = 0;
};

class ImplicitStage {
 public:
  // u, v, a: the model's committed displacement, velocity and acceleration (equation space,
  // device), updated in place; u is force.u. Allocates its work vectors once.
  ImplicitStage(InternalForce& force, const compile::Compiled& c, Vec u, Vec v, Vec a,
                const ForceSettings& force_settings);
  ~ImplicitStage();
  ImplicitStage(const ImplicitStage&) = delete;
  ImplicitStage& operator=(const ImplicitStage&) = delete;

  // Runs stage `an` from the domain time `time` (updated). Throws io::ModelError when a step
  // does not converge.
  ImplicitStageReport run(const io::AnalysisStep& an, double& time, GroundMotions& motions,
                          Recorders& recorders, bool verbose);

  // A multi-node run's piece (docs/design.md, "Multi-node: the plan"): only dynamic relaxation so far.
  struct PieceHooks {
    std::function<void(const Vec&)> sum;     // each shared equation summed over its holders, in piece order
    const solvers::Pieces* pieces = nullptr;  // the reductions' weights and the processes' sum
    std::function<double(double)> max;       // the largest value over the processes
  };
  void set_pieces(PieceHooks hooks);

  // Dynamic relaxation's reference forces (the largest unbalanced force at a load step's start so far, and the largest
  // sum of its magnitudes), kept for the whole run: a stage object made again (at an activation) takes them over, so
  // every balance is measured against the model's full load (docs/design.md, "General gravity").
  struct RelaxationReference {
    double largest = 0.0, sum = 0.0;
  };
  RelaxationReference relaxation_reference() const;
  void set_relaxation_reference(RelaxationReference r);

  // Contacts solved in the step (exec/solved_contacts.hpp): dynamic relaxation only. None without it.
  void set_contacts(SolvedContacts* contacts);

  // Progress records for Femora (exec/progress.hpp): each stage's start, its progress and its end. None without it.
  void set_progress(Progress* progress);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace femorax::exec
