#pragma once

// The detailed analysis stages the purpose steps run as (docs/design.md, "Stages by purpose"; schema 1.17): FemoraX's
// choice of how to bring a model to rest, load it statically or run it in time, in one place. The run
// (exec::run_model) runs these through the same explicit and implicit stages as the detailed analysis steps.

#include <cstdint>
#include <string>

#include "io/h5.hpp"
#include "io/model.hpp"

namespace femorax::io {

// The Newton test of the purpose stages: the largest unbalanced force at most this fraction of the largest unbalanced
// force at the start of a step so far in the run (TestType::UnbalanceRatio), in at most kPurposeNewtonIterations.
inline constexpr double kPurposeNewtonTolerance = 1e-8;
inline constexpr std::int32_t kPurposeNewtonIterations = 25;
// The recovery of an implicit dynamic step that fails: split into 4 substeps, up to 3 levels (down to dt / 64).
inline constexpr std::int32_t kPurposeSublevels = 3;
inline constexpr std::int32_t kPurposeSubsteps = 4;

// One balance of a gravity step: one load step by dynamic relaxation at the step's tolerance, the pseudo-time
// advancing by `load_increment` (1 for the first balance, which brings the active patterns to their value at t + 1;
// 0 for the balance after the switch to the materials' own law, at the same loads).
AnalysisStep gravity_balance(const GravityStep& g, const std::string& name, double load_increment);

// A static step: `steps` LoadControl steps of 1 / steps, each by Newton with the matrix-free Krylov solve (the
// UnbalanceRatio test) or by dynamic relaxation, at the step's tolerance (schema 1.19) or the solution's default.
AnalysisStep static_loading(const StaticStep& s, const std::string& name);

// The number of equal steps of at most `dt_max` that span `span` (a span within rounding of a multiple of dt_max takes
// that multiple, not one more). At least 1; a span or step that is not positive and finite throws ModelError.
std::int32_t equal_steps(double span, double dt_max, const std::string& name);

// A dynamic step from `time` to its final time in equal steps of at most `dt_max` (the implicit scheme: the step's dt;
// the explicit scheme: safety times the stable step, which the caller computes): ExplicitDifference with the Linear
// algorithm, or Newmark (average acceleration, form D) with Newton, the UnbalanceRatio test and substeps on failure.
// A final time that is not after `time` throws ModelError.
AnalysisStep dynamic_stage(const DynamicStep& d, const std::string& name, double time, double dt_max);

}  // namespace femorax::io
