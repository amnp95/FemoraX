#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>

// Applied only at a material switch with unchanged geometry, masses and activity.
inline double update_mass_factor(double current, double before, double after) {
  if (!std::isfinite(before) || !std::isfinite(after) || before <= 0 || after <= 0)
    throw std::runtime_error("invalid critical step for switched material");
  const double ratio = before / after;
  const double factor = ratio * ratio;
  if (!std::isfinite(factor) || factor <= 0)
    throw std::runtime_error("invalid critical step ratio");
  return std::max(current, factor);
}
