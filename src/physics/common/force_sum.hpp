#pragma once

// The sum of a node's force over the element's points. A host keeps the internal force (with the body force) and the
// damping force apart and adds them at the end: OpenSees' order, so its bits. A device adds everything into the first
// value: an element's two sums of 24 values live on a GPU thread's stack, and every point reads and writes them.

#include "physics/macros.hpp"

namespace femorax {

FEMORAX_HD inline void force_sum_add(double& resid, double& fdamp, double internal, double body, double damping) {
#if FEMORAX_DEVICE_CODE
  (void)fdamp;
  resid += internal - body + damping;
#else
  resid += internal;
  resid -= body;
  fdamp += damping;
#endif
}

FEMORAX_HD inline double force_sum(const double& resid, const double& fdamp) {
#if FEMORAX_DEVICE_CODE
  (void)fdamp;
  return resid;
#else
  return resid + fdamp;
#endif
}

}  // namespace femorax
