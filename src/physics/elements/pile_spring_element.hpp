#pragma once

// The pile-soil spring as an element (docs/design.md, "Embedded piles", step 8): one element a pile.
// Its nodes are the pile's nodes (NN at most, n used) and then their shadows, the virtual nodes whose
// six values are the soil's mean displacement and rotation at each pile node (constraint slots); each
// node has 6 DOFs. The force on the pile nodes is PileSpring's lambda for gap = pile - shadow, the
// shadows take the opposite; unused nodes get nothing. No mass, no Rayleigh damping of its own (the
// sliders' hysteresis is its damping). State: PileSpring's (the sliders' parts and the flag), as one
// point's state.
//
// Not a port: FemoraX's own (OpenSees has no counterpart).

#include <array>

#include <cmath>

#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/explicit_stability.hpp"
#include "physics/interfaces/pile_spring.hpp"
#include "physics/macros.hpp"
#include "physics/materials/no_material.hpp"
#include "physics/operators/element_operator.hpp"

namespace femorax {

namespace detail {
template <std::size_t N>
constexpr std::array<int, N> all_six() {
  std::array<int, N> a{};
  for (std::size_t i = 0; i < N; ++i) a[i] = 6;
  return a;
}
}  // namespace detail

template <int NN>
struct PileSpringElement {
  using Spring = PileSpring<NN>;
  using Material = NoMaterial;
  static constexpr int NDM = 3, NNODE = 2 * NN, NEXTRA = 0, NGP = 1, NDOF = 12 * NN, HALF = 6 * NN;
  static constexpr std::array<int, NNODE> NODE_NDF = detail::all_six<static_cast<std::size_t>(NNODE)>();
  static constexpr int POINT_STATE = Spring::NSTATE;
  static constexpr int NSTATE = NGP * POINT_STATE;
  static constexpr MassType MASS = MassType::Lumped;
  static constexpr bool EXPLICIT = true;
  static constexpr bool GEOMETRY_CACHEABLE = false;
  static constexpr MaterialKind MATERIAL_KIND = MaterialKind::None;
  // K_b in series with the sliders: symmetric, positive on the gap and zero on a common motion.
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::SymmetricPositiveSemidefinite;
  // The element has no mass of its own: its stable step is from its nodes' shares of the nodal masses.
  static constexpr bool NODAL_MASS_IN_STEP = true;

  using Params = typename Spring::Params;

  // updateMaterialStage of the model's material `material`: the sliders follow the soils they were
  // fitted to (Params::slider_material). Returns whether this element follows that material.
  static bool set_material_stage(Params& p, int material, int stage) {
    bool any = false, plastic = false;
    for (int i = 0; i < kPileSliderSoils; ++i) {
      if (p.slider_material[i] < 0) continue;
      if (p.slider_material[i] == material) {
        p.slider_stage[i] = stage;
        any = true;
      }
      plastic = plastic || p.slider_stage[i] == 1;
    }
    if (any) p.sliders = plastic ? 1 : 0;
    return any;
  }

  FEMORAX_HD static void gap_of(const Params& p, const double* ue, double* gap) {
    for (int i = 0; i < 6 * Spring::used(p); ++i) gap[i] = ue[i] - ue[HALF + i];
  }

  // fe = [lambda; -lambda]. WantK: the tangent [Kt, -Kt; -Kt, Kt] (tests and reference assemblies only:
  // NDOF x NDOF values).
  template <bool WantK>
  FEMORAX_HD static void compute(const Params& p, const Rayleigh&, const double (*)[NDM], const double* ue, const double*,
                                 PointArray<const double> committed, PointArray<double> trial, double* fe, double (*Ke)[NDOF]) {
    double gap[HALF] = {}, lambda[HALF] = {};  // n of NN nodes are used: the rest stays zero
    gap_of(p, ue, gap);
    Spring::compute(p, committed.point(0), trial.point(0), gap, lambda);
    for (int i = 0; i < NDOF; ++i) fe[i] = 0.0;
    for (int i = 0; i < 6 * Spring::used(p); ++i) {
      fe[i] = lambda[i];
      fe[HALF + i] = -lambda[i];
    }
    if constexpr (WantK) {
      for (int i = 0; i < NDOF; ++i)
        for (int j = 0; j < NDOF; ++j) Ke[i][j] = 0.0;
      double d[HALF] = {}, col[HALF] = {};
      for (int j = 0; j < 6 * Spring::used(p); ++j) {
        for (int i = 0; i < 6 * Spring::used(p); ++i) d[i] = 0.0;
        d[j] = 1.0;
        Spring::tangent_apply(p, committed.point(0), lambda, d, col);
        for (int i = 0; i < 6 * Spring::used(p); ++i) {
          Ke[i][j] = Ke[HALF + i][HALF + j] = col[i];
          Ke[i][HALF + j] = Ke[HALF + i][j] = -col[i];
        }
      }
    }
  }

  // y = cK K x with K the tangent at ue (or, with k.initial, the elastic table); no mass or damping
  // term. With diagonal, y[a] is the operator's diagonal entry a.
  FEMORAX_HD static void operator_apply(const Params& p, const Rayleigh&, const OperatorCoefficients& k, const double (*)[NDM],
                                        const double* ue, const double* x, PointArray<const double> committed,
                                        PointArray<double> trial, bool diagonal, double* y) {
    for (int a = 0; a < NDOF; ++a) y[a] = 0.0;
    const int nd = 6 * Spring::used(p);
    double gap[HALF] = {}, lambda[HALF] = {}, d[HALF] = {}, out[HALF] = {}, work[HALF] = {};
    if (!k.initial) {
      gap_of(p, ue, gap);
      Spring::compute(p, committed.point(0), trial.point(0), gap, lambda);
    }
    const auto apply = [&](const double* in, double* res) {
      if (k.initial) Spring::apply_table(p, in, work, res);
      else Spring::tangent_apply(p, committed.point(0), lambda, in, res);
    };
    if (!diagonal) {
      for (int i = 0; i < nd; ++i) d[i] = x[i] - x[HALF + i];
      apply(d, out);
      for (int i = 0; i < nd; ++i) {
        y[i] = k.stiffness * out[i];
        y[HALF + i] = -k.stiffness * out[i];
      }
    } else {
      for (int j = 0; j < nd; ++j) {
        for (int i = 0; i < nd; ++i) d[i] = 0.0;
        d[j] = 1.0;
        apply(d, out);
        y[j] = y[HALF + j] = k.stiffness * out[j];
      }
    }
  }

  FEMORAX_HD static void lumped_mass_dof(const Params&, const double (*)[NDM], double m[NDOF]) {
    for (int i = 0; i < NDOF; ++i) m[i] = 0.0;
  }
  FEMORAX_HD static void lumped_mass(const Params& p, const double (*xe)[NDM], double m[NDOF]) { lumped_mass_dof(p, xe, m); }
  FEMORAX_HD static void mass(const Params&, const double (*)[NDM], double* Me) {
    for (int i = 0; i < NDOF; ++i) Me[i] = 0.0;
  }

  // An upper bound of the element's largest omega^2 with its nodes' shares of the nodal masses
  // (extra_mass, NDOF values): the stiffest response is the elastic table K_b; the shadows and every
  // pile DOF without mass are held (which raises the frequencies: still a bound), and of what is left
  // the largest row sum of |M^-1 K_b| bounds the largest eigenvalue.
  FEMORAX_HD static double max_omega_sq(const Params& p, const double (*)[NDM], PointArray<const double>,
                                        const double* extra_mass = nullptr) {
    if (!extra_mass) return 0.0;
    const int nd = 6 * Spring::used(p);
    // Two upper bounds of the largest eigenvalue of K_b phi = omega^2 M phi (massless DOFs held), the
    // smaller taken: the row sums of |M^-1 K_b| and those of |M^-1/2 K_b M^-1/2| (Gershgorin on the
    // symmetric form: much tighter when a node's rotational masses are far below its translational ones).
    double d[HALF] = {}, col[HALF] = {}, work[HALF] = {}, rows[HALF] = {}, srows[HALF] = {};
    for (int i = 0; i < nd; ++i) rows[i] = srows[i] = 0.0;
    for (int j = 0; j < nd; ++j) {
      if (!(extra_mass[j] > 0.0)) continue;
      for (int i = 0; i < nd; ++i) d[i] = 0.0;
      d[j] = 1.0;
      Spring::apply_table(p, d, work, col);
      for (int i = 0; i < nd; ++i) {
        const double a = col[i] < 0.0 ? -col[i] : col[i];
        rows[i] += a;
        if (extra_mass[i] > 0.0) srows[i] += a / std::sqrt(extra_mass[i] * extra_mass[j]);
      }
    }
    double worst = 0.0, sworst = 0.0;
    for (int i = 0; i < nd; ++i)
      if (extra_mass[i] > 0.0) {
        if (rows[i] / extra_mass[i] > worst) worst = rows[i] / extra_mass[i];
        if (srows[i] > sworst) sworst = srows[i];
      }
    return sworst < worst ? sworst : worst;
  }
  FEMORAX_HD static double critical_dt(const Params& p, const Rayleigh&, ExplicitScheme scheme, const double (*xe)[NDM],
                                       PointArray<const double> committed, const double* extra_mass = nullptr) {
    return stable_dt(scheme, Rayleigh{}, max_omega_sq(p, xe, committed, extra_mass));
  }

  // Whether the sliders' iteration converged in this state (checked as the force beam's).
  FEMORAX_HD static bool converged(PointArray<const double> state) { return Spring::converged(state.point(0)); }
};

}  // namespace femorax
