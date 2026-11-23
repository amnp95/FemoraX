#pragma once

// SectionAggregator: a base section with uniaxial materials added as further responses.
//
// Port of OpenSees SRC/material/section/SectionAggregator.cpp, OpenSees commit
// 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea (`section Aggregator tag mat1 code1 ... -section
// baseTag`, the form Femora writes): the base section's deformations come first, then one
// deformation per added material (setTrialSectionDeformation: the base with its own, each
// addition's setTrialStrain with its own); the resultants and the tangent are the base's block
// and the additions' stresses and tangents on the diagonal. Typically the shears Vy and Vz of a
// beam: the force-based beam integrates their flexibility (a Timoshenko member); the
// displacement-based beam ignores them, as OpenSees' does.
//
// The added responses are compile-time (Codes...), as every section's code(j): one instantiation
// per combination a model uses. Each addition is a uniaxial material chosen at run time
// (physics/materials/uniaxial/uniaxial.hpp). State: the base's, then kUniaxialState per addition.
// Not ported: an aggregator without a base section, sensitivities.

#include "physics/common/inner.hpp"
#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"
#include "physics/materials/uniaxial/uniaxial.hpp"

namespace femorax {

template <class Base, SectionResponse... Codes>
struct SectionAggregator {
  static constexpr MaterialKind KIND = MaterialKind::Section3d;
  static constexpr int NBASE = Base::NSTRAIN;
  static constexpr int NADD = static_cast<int>(sizeof...(Codes));
  static constexpr int NSTRAIN = NBASE + NADD;
  static constexpr int NSTATE = Base::NSTATE + NADD * kUniaxialState;
  FEMORAX_HD static constexpr SectionResponse code(int j) {
    constexpr SectionResponse added[sizeof...(Codes)] = {Codes...};
    return j < NBASE ? Base::code(j) : added[j - NBASE];
  }
  // An added material may soften: no more than symmetric.
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::Symmetric;
  static constexpr bool CONSTANT_TANGENT = false;

  struct Params {
    typename Base::Params base{};
    UniaxialParams add[sizeof...(Codes)] = {};
  };

  FEMORAX_HD static Strided<const double> addition(Strided<const double> s, int i) {
    return {s.base + static_cast<std::ptrdiff_t>(Base::NSTATE + i * kUniaxialState) * s.stride, s.stride};
  }
  FEMORAX_HD static Strided<double> addition(Strided<double> s, int i) {
    return {s.base + static_cast<std::ptrdiff_t>(Base::NSTATE + i * kUniaxialState) * s.stride, s.stride};
  }

  template <class BaseTangent, class AddTangent>
  FEMORAX_HD static void assemble(const BaseTangent& base_tangent, const AddTangent& add_tangent,
                                  double (*ks)[NSTRAIN]) {
    double kb[NBASE][NBASE];
    base_tangent(kb);
    for (int i = 0; i < NSTRAIN; ++i)
      for (int j = 0; j < NSTRAIN; ++j) ks[i][j] = (i < NBASE && j < NBASE) ? kb[i][j] : 0.0;
    for (int i = 0; i < NADD; ++i) ks[NBASE + i][NBASE + i] = add_tangent(i);
  }

  // The lane layout (docs/design.md, "Fiber sections": a team per element, its lanes over the
  // fibers): the base section's inner loop is the aggregator's, with the base's work memory.
  static constexpr int NWORK = section_work_size<Base>();
  static constexpr int MAX_FIBERS = section_lane_items<Base>();

  // setTrialSectionDeformation(e), then getStressResultant() and getSectionTangent(). work: NWORK
  // doubles for the base's lanes, or nullptr (the base's plain update). The additions run on every
  // lane with the same values (pure functions of the inputs).
  // What a recorder reads: the base's resultants and the additions' stresses at the committed
  // state (each addition updated into a scratch state that is thrown away).
  FEMORAX_HD static void recorded_resultant(const Params& p, Strided<const double> committed, const double* e,
                                            double* s) {
    section_recorded_resultant<Base>(p.base, committed, e, s);
    for (int i = 0; i < NADD; ++i) {
      double scratch[kUniaxialState], stress, tangent;
      uniaxial_update(p.add[i], addition(committed, i), Strided<double>{scratch, 1}, e[NBASE + i], stress, tangent);
      s[NBASE + i] = stress;
    }
  }

  template <class Inner>
  FEMORAX_HD static void update(const Inner& ctx, const Params& p, Strided<const double> committed,
                                Strided<double> trial, const double e[NSTRAIN], double s[NSTRAIN],
                                double (*ks)[NSTRAIN], double* work) {
    double sb[NBASE], kb[NBASE][NBASE];
    section_update<Base>(ctx, work, p.base, committed, trial, e, sb, kb);
    for (int i = 0; i < NSTRAIN; ++i)
      for (int j = 0; j < NSTRAIN; ++j) ks[i][j] = (i < NBASE && j < NBASE) ? kb[i][j] : 0.0;
    for (int i = 0; i < NBASE; ++i) s[i] = sb[i];
    for (int i = 0; i < NADD; ++i) {
      double stress, tangent;
      uniaxial_update(p.add[i], addition(committed, i), addition(trial, i), e[NBASE + i], stress, tangent);
      s[NBASE + i] = stress;
      ks[NBASE + i][NBASE + i] = tangent;
    }
  }
  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial,
                                const double e[NSTRAIN], double s[NSTRAIN], double (*ks)[NSTRAIN]) {
    update(SerialInner{}, p, committed, trial, e, s, ks, nullptr);
  }

  FEMORAX_HD static void initial_tangent(const Params& p, double (*ks)[NSTRAIN]) {
    assemble([&](double (*kb)[NBASE]) { Base::initial_tangent(p.base, kb); },
             [&](int i) { return uniaxial_initial_tangent(p.add[i]); }, ks);
  }

  FEMORAX_HD static void committed_tangent(const Params& p, Strided<const double> committed, double (*ks)[NSTRAIN]) {
    assemble([&](double (*kb)[NBASE]) { Base::committed_tangent(p.base, committed, kb); },
             [&](int i) { return uniaxial_committed_tangent(p.add[i], addition(committed, i)); }, ks);
  }

  FEMORAX_HD static void initial_state(const Params& p, Strided<double> state) {
    if constexpr (requires { Base::initial_state(p.base, state); }) Base::initial_state(p.base, state);
    for (int k = Base::NSTATE; k < NSTATE; ++k) state[k] = 0.0;
  }

  // The mass comes from the base section's geometry.
  FEMORAX_HD static SectionProperties properties(const Params& p) { return Base::properties(p.base); }
};

}  // namespace femorax
