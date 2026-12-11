#include "io/purpose_stages.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace femorax::io {

namespace {

AnalysisStep base(const std::string& name) {
  AnalysisStep a;
  a.name = name;
  a.constraint_handler = ConstraintHandler::Transformation;
  a.numberer = "FemoraX";
  a.system = "FemoraX";
  return a;
}

}  // namespace

AnalysisStep gravity_balance(const GravityStep& g, const std::string& name, double load_increment) {
  AnalysisStep a = base(name);
  a.type = AnalysisType::Static;
  a.integrator = Integrator::LoadControl;
  a.load_increment = load_increment;
  a.num_steps = 1;
  a.algorithm = Algorithm::Newton;  // unused: relaxation
  a.solution = StaticSolution::Relaxation;
  a.relaxation_tolerance = g.tolerance;
  return a;
}

AnalysisStep static_loading(const StaticStep& s, const std::string& name) {
  if (s.steps < 1) throw ModelError("stage \"" + name + "\": a static step needs at least one load step");
  AnalysisStep a = base(name);
  a.type = AnalysisType::Static;
  a.integrator = Integrator::LoadControl;
  a.load_increment = 1.0 / static_cast<double>(s.steps);
  a.num_steps = s.steps;
  a.algorithm = Algorithm::Newton;
  a.solution = s.solution;
  if (s.solution == StaticSolution::Krylov) {
    a.test_type = TestType::UnbalanceRatio;
    a.test_tol = kPurposeNewtonTolerance;
    a.test_max_iter = kPurposeNewtonIterations;
  }
  return a;
}

std::int32_t equal_steps(double span, double dt_max, const std::string& name) {
  if (!(std::isfinite(span) && span > 0.0) || !(std::isfinite(dt_max) && dt_max > 0.0)) {
    char msg[200];
    std::snprintf(msg, sizeof(msg), "stage \"%s\": cannot divide a span of %.6g into steps of at most %.6g",
                  name.c_str(), span, dt_max);
    throw ModelError(msg);
  }
  // The tolerance keeps an exact quotient from taking one more step through rounding; a step that still comes out
  // above dt_max (the quotient within 1e-12 above an integer) takes one more, so no step exceeds dt_max.
  double n = std::max(1.0, std::ceil(span / dt_max * (1.0 - 1e-12)));
  if (span / n > dt_max) n += 1.0;
  if (n > 2147483647.0) {
    char msg[200];
    std::snprintf(msg, sizeof(msg), "stage \"%s\": %.6g steps of %.6g exceed the step count a stage can hold",
                  name.c_str(), n, dt_max);
    throw ModelError(msg);
  }
  return std::max<std::int32_t>(1, static_cast<std::int32_t>(n));
}

AnalysisStep dynamic_stage(const DynamicStep& d, const std::string& name, double time, double dt_max) {
  if (!(d.final_time > time)) {
    char msg[200];
    std::snprintf(msg, sizeof(msg), "stage \"%s\": the final time %.10g is not after the current time %.10g",
                  name.c_str(), d.final_time, time);
    throw ModelError(msg);
  }
  const double span = d.final_time - time;
  const std::int32_t n = equal_steps(span, dt_max, name);
  AnalysisStep a = base(name);
  a.type = AnalysisType::Transient;
  a.dt = span / static_cast<double>(n);
  a.num_steps = n;
  if (d.scheme == DynamicScheme::Explicit) {
    a.integrator = Integrator::ExplicitDifference;
    a.algorithm = Algorithm::Linear;
  } else {
    a.integrator = Integrator::Newmark;
    a.gamma = 0.5;
    a.beta = 0.25;
    a.newmark_form = "D";
    a.algorithm = Algorithm::Newton;
    a.test_type = TestType::UnbalanceRatio;
    a.test_tol = kPurposeNewtonTolerance;
    a.test_max_iter = kPurposeNewtonIterations;
    a.num_sublevels = kPurposeSublevels;
    a.num_substeps = kPurposeSubsteps;
  }
  return a;
}

}  // namespace femorax::io
