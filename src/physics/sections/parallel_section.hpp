#pragma once

// ParallelSection: sections acting together on the same deformations; their resultants and
// tangents add.
//
// Port of OpenSees SRC/material/section/ParallelSection.cpp, OpenSees commit
// 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea (`section Parallel tag sec1 sec2 ...`):
// setTrialSectionDeformation hands every section the deformations of its own responses,
// getStressResultant and getSectionTangent add the sections' in the order of the command, from
// zero.
//
// Restricted to sections of the same responses in the same order (docs/design.md, "Aggregator and
// Parallel sections"): OpenSees takes the union of the sections' responses in the order P, Mz, Vy,
// My, Vz, T, which for equal responses in that order is each section's own. The sections are
// compile-time (Secs...), as every section's codes: one instantiation per combination a model uses.
// State: the sections' states, one after the other. Not ported: sections of different responses.

#include "physics/common/inner.hpp"
#include "physics/common/strided.hpp"
#include "physics/contracts.hpp"
#include "physics/macros.hpp"

namespace femorax {

template <class First, class... Rest>
struct ParallelSection {
  static constexpr MaterialKind KIND = MaterialKind::Section3d;
  static constexpr int NSEC = 1 + static_cast<int>(sizeof...(Rest));
 private:
  template <class... Ints>
  static constexpr int largest(int a, Ints... more) {
    int m = a;
    ((m = more > m ? more : m), ...);
    return m;
  }

 public:
  static constexpr int NSTRAIN = First::NSTRAIN;
  static_assert(((Rest::NSTRAIN == NSTRAIN) && ...), "ParallelSection: sections of the same responses only");
  static constexpr int NSTATE = First::NSTATE + (0 + ... + Rest::NSTATE);
  FEMORAX_HD static constexpr SectionResponse code(int j) { return First::code(j); }
  // A sum of symmetric tangents; positive definite only if no section softens.
  static constexpr TangentSymmetry TANGENT = TangentSymmetry::Symmetric;
  static constexpr bool CONSTANT_TANGENT = false;

  // The lane layout: every section with an inner loop of its own (fibers) gets the lanes in turn,
  // with the same work memory (each uses it within its own update only).
  static constexpr int NWORK = largest(section_work_size<First>(), section_work_size<Rest>()...);
  static constexpr int MAX_FIBERS = largest(section_lane_items<First>(), section_lane_items<Rest>()...);

  struct Params;  // defined below: First's, then the rest's, by recursion

 private:
  template <int I, class S, class... Ss>
  struct Pack {
    typename S::Params p{};
    Pack<I + 1, Ss...> rest{};
  };
  template <int I, class S>
  struct Pack<I, S> {
    typename S::Params p{};
  };

 public:
  struct Params {
    Pack<0, First, Rest...> sections{};
  };

 private:
  // Calls f(section type tag, its params, its state offset) for every section, in order.
  template <class F, class Pk, class S, class... Ss>
  FEMORAX_HD static void each(const F& f, const Pk& pk, int offset, S*, Ss*... more) {
    f(static_cast<S*>(nullptr), pk.p, offset);
    if constexpr (sizeof...(Ss) > 0) each(f, pk.rest, offset + S::NSTATE, more...);
  }
  template <class F>
  FEMORAX_HD static void for_each_section(const Params& p, const F& f) {
    each(f, p.sections, 0, static_cast<First*>(nullptr), static_cast<Rest*>(nullptr)...);
  }
  FEMORAX_HD static Strided<const double> at(Strided<const double> s, int offset) {
    return {s.base + static_cast<std::ptrdiff_t>(offset) * s.stride, s.stride};
  }
  FEMORAX_HD static Strided<double> at(Strided<double> s, int offset) {
    return {s.base + static_cast<std::ptrdiff_t>(offset) * s.stride, s.stride};
  }
  FEMORAX_HD static void zero(double* s, double (*ks)[NSTRAIN]) {
    for (int i = 0; i < NSTRAIN; ++i) {
      if (s) s[i] = 0.0;
      for (int j = 0; j < NSTRAIN; ++j) ks[i][j] = 0.0;
    }
  }
  FEMORAX_HD static void add(const double (*ki)[NSTRAIN], double (*ks)[NSTRAIN]) {
    for (int i = 0; i < NSTRAIN; ++i)
      for (int j = 0; j < NSTRAIN; ++j) ks[i][j] += ki[i][j];
  }

 public:
  // Section number `index` (0-based) of the Params, for the adapter that fills them.
  template <int Index>
  FEMORAX_HD static auto& section_params(Params& p) {
    return get<Index>(p.sections);
  }

 private:
  template <int Index, class Pk>
  FEMORAX_HD static auto& get(Pk& pk) {
    if constexpr (Index == 0) return pk.p;
    else return get<Index - 1>(pk.rest);
  }

 public:
  // setTrialSectionDeformation(e), then getStressResultant() and getSectionTangent(). work: NWORK
  // doubles for the sections' lanes, or nullptr (their plain updates).
  template <class Inner>
  FEMORAX_HD static void update(const Inner& ctx, const Params& p, Strided<const double> committed,
                                Strided<double> trial, const double e[NSTRAIN], double s[NSTRAIN],
                                double (*ks)[NSTRAIN], double* work) {
    zero(s, ks);
    for_each_section(p, [&]<class S>(S*, const typename S::Params& ps, int offset) {
      double si[NSTRAIN], ki[NSTRAIN][NSTRAIN];
      section_update<S>(ctx, section_work_size<S>() > 0 ? work : nullptr, ps, at(committed, offset),
                        at(trial, offset), e, si, ki);
      for (int i = 0; i < NSTRAIN; ++i) s[i] += si[i];
      add(ki, ks);
    });
  }
  FEMORAX_HD static void update(const Params& p, Strided<const double> committed, Strided<double> trial,
                                const double e[NSTRAIN], double s[NSTRAIN], double (*ks)[NSTRAIN]) {
    update(SerialInner{}, p, committed, trial, e, s, ks, nullptr);
  }

  // What a recorder reads: the sections' own resultants at the committed state, added.
  FEMORAX_HD static void recorded_resultant(const Params& p, Strided<const double> committed, const double* e,
                                            double* s) {
    for (int i = 0; i < NSTRAIN; ++i) s[i] = 0.0;
    for_each_section(p, [&]<class S>(S*, const typename S::Params& ps, int offset) {
      double si[NSTRAIN];
      section_recorded_resultant<S>(ps, at(committed, offset), e, si);
      for (int i = 0; i < NSTRAIN; ++i) s[i] += si[i];
    });
  }

  FEMORAX_HD static void initial_tangent(const Params& p, double (*ks)[NSTRAIN]) {
    zero(nullptr, ks);
    for_each_section(p, [&]<class S>(S*, const typename S::Params& ps, int) {
      double ki[NSTRAIN][NSTRAIN];
      S::initial_tangent(ps, ki);
      add(ki, ks);
    });
  }

  FEMORAX_HD static void committed_tangent(const Params& p, Strided<const double> committed, double (*ks)[NSTRAIN]) {
    zero(nullptr, ks);
    for_each_section(p, [&]<class S>(S*, const typename S::Params& ps, int offset) {
      double ki[NSTRAIN][NSTRAIN];
      S::committed_tangent(ps, at(committed, offset), ki);
      add(ki, ks);
    });
  }

  FEMORAX_HD static void initial_state(const Params& p, Strided<double> state) {
    for_each_section(p, [&]<class S>(S*, const typename S::Params& ps, int offset) {
      if constexpr (requires { S::initial_state(ps, at(state, offset)); }) S::initial_state(ps, at(state, offset));
      else
        for (int k = 0; k < S::NSTATE; ++k) state[offset + k] = 0.0;
    });
  }

  // The mass: the sections' areas and second moments add (each about its own centroid, as each
  // section reports them).
  FEMORAX_HD static SectionProperties properties(const Params& p) {
    SectionProperties total{};
    bool first = true;
    for_each_section(p, [&]<class S>(S*, const typename S::Params& ps, int) {
      const SectionProperties q = S::properties(ps);
      if (first) total = q;
      else total = sum(total, q);
      first = false;
    });
    return total;
  }

 private:
  FEMORAX_HD static SectionProperties sum(SectionProperties a, const SectionProperties& b) {
    return {a.A + b.A, a.Iz + b.Iz, a.Iy + b.Iy, a.J + b.J};
  }
};

}  // namespace femorax
