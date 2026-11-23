// Beam output for recorders (docs/design.md, "Beam output for recorders", step 1): what a
// recorder reads from the displacement beam, the force beam and the truss, in the physics layer.
//   - recorded_force (OpenSees' "force": getResistingForce) at the committed state equals the
//     element's own force of the step that was committed, bit for bit (elastic, and yielding
//     Steel01 fibers through load reversals), Linear and PDelta with joint offsets;
//   - recorded_local_force (OpenSees' "localForce") for a member along the global x axis with
//     its local axes on the global ones is the global force, component by component: N, both
//     shears, T and both moments at both ends, signs included; an oblique member's local forces
//     are in equilibrium (the shears from the end moments);
//   - with a Uniform-damped section the recorded forces are the member's own, without the
//     damping force (as OpenSees' responses), while the element's force carries it;
//   - the truss: -P and P along the bar, the global force along its direction cosines, on 3-DOF
//     and 6-DOF nodes.
// The values against OpenSees' recorder come with the system comparison (step 3).

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "physics/damping/uniform_damped_section.hpp"
#include "physics/elements/disp_beam_3d.hpp"
#include "physics/elements/force_beam_3d.hpp"
#include "physics/elements/truss_section_3d.hpp"
#include "physics/sections/elastic_section_3d.hpp"
#include "physics/sections/fiber_section_3d.hpp"

namespace {

using femorax::ElasticSection3d;
using femorax::FiberSection3d;
using femorax::PointArray;
constexpr double E = 2.0e8, A = 0.02, Iz = 5.0e-4, Iy = 3.0e-4, G = 7.7e7, J = 6.0e-4;

void steel_fibers(FiberSection3d<32>::Params& s) {
  s.numFibers = 24;
  s.GJ = G * J;
  s.materials[0].type = static_cast<int>(femorax::UniaxialType::Steel01);
  const double v[7] = {2.0e5, E, 0.02, 0.0, 55.0, 0.0, 55.0};
  for (int k = 0; k < 7; ++k) s.materials[0].v[k] = v[k];
  int n = 0;
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 6; ++j, ++n) {
      s.matData[3 * n] = -0.15 + (i + 0.5) * 0.075;
      s.matData[3 * n + 1] = -0.1 + (j + 0.5) * 0.2 / 6.0;
      s.matData[3 * n + 2] = 0.06 / 24.0;
      s.material[n] = 0;
    }
  FiberSection3d<32>::compute_centroid(s);
}
void set_section(ElasticSection3d::Params& s) { s = {E, A, Iz, Iy, G, J}; }
void set_section(FiberSection3d<32>::Params& s) { steel_fibers(s); }

// A beam through loading, reversal and reloading with commits: the recorded force at each
// committed state against the force of the step. Returns the largest relative difference.
template <class Beam>
double follow(bool pdelta, bool offsets, double amplitude, double* peak_out) {
  auto p = std::make_unique<typename Beam::Params>();
  set_section(p->mat);
  p->transf.type = pdelta ? femorax::CrdTransfType::PDelta : femorax::CrdTransfType::Linear;
  p->transf.vecxz[0] = 0.3;
  p->transf.vecxz[1] = -1.0;
  p->transf.vecxz[2] = 0.2;
  if (offsets) {
    p->transf.nodeIOffset[0] = 0.1;
    p->transf.nodeIOffset[2] = 0.15;
    p->transf.nodeJOffset[1] = -0.12;
  }
  const double xe[2][3] = {{0.5, -0.2, 0.1}, {2.3, 1.1, 2.6}};
  std::vector<double> sc(Beam::NSTATE + 1, 0.0), st(Beam::NSTATE + 1, 0.0);
  double worst = 0.0, peak = 0.0;
  for (int step = 0; step < 9; ++step) {
    const double a = amplitude * std::sin(0.9 * (step + 1));
    double ue[12], fe[12], out[12];
    for (int k = 0; k < 12; ++k) ue[k] = a * std::sin(1.3 * k + 0.4) * (k % 6 < 3 ? 1.0 : 0.6);
    Beam::template compute<false>(*p, xe, ue, PointArray<const double>{sc.data(), 1, femorax::point_state_size<Beam>()},
                                  PointArray<double>{st.data(), 1, femorax::point_state_size<Beam>()}, fe, nullptr);
    std::swap(sc, st);  // commit
    Beam::recorded_force(*p, xe, ue, PointArray<const double>{sc.data(), 1, femorax::point_state_size<Beam>()}, out);
    for (int k = 0; k < 12; ++k) {
      peak = std::max(peak, std::fabs(fe[k]));
      worst = std::max(worst, std::fabs(out[k] - fe[k]));
    }
    // The local end forces are in equilibrium: N, T and the shears from the end moments.
    double loc[12];
    Beam::recorded_local_force(*p, xe, ue, PointArray<const double>{sc.data(), 1, femorax::point_state_size<Beam>()}, loc);
    femorax::CrdTransf3dGeometry g;
    Beam::geometry(*p, xe, g);
    const double scale = std::max(1.0, peak);
    EXPECT_NEAR(loc[0] + loc[6], 0.0, 1e-12 * scale);
    EXPECT_NEAR(loc[3] + loc[9], 0.0, 1e-12 * scale);
    EXPECT_NEAR(loc[1] + loc[7], 0.0, 1e-12 * scale);
    EXPECT_NEAR(loc[2] + loc[8], 0.0, 1e-12 * scale);
    EXPECT_NEAR(loc[5] + loc[11] - loc[1] * g.L, 0.0, 1e-11 * scale);  // moments about z
    EXPECT_NEAR(loc[4] + loc[10] + loc[2] * g.L, 0.0, 1e-11 * scale);  // moments about y
  }
  *peak_out = peak;
  return worst / peak;
}

TEST(BeamOutput, RecordedForceIsTheCommittedStepsForce) {
  using DE = femorax::DispBeam3d<ElasticSection3d, 3>;
  using FE = femorax::ForceBeam3d<ElasticSection3d, 5>;
  using DF = femorax::DispBeam3d<FiberSection3d<32>, 3>;
  using FF = femorax::ForceBeam3d<FiberSection3d<32>, 5>;
  for (const bool pdelta : {false, true})
    for (const bool offsets : {false, true}) {
      double peak;
      EXPECT_EQ(follow<DE>(pdelta, offsets, 1.0e-3, &peak), 0.0);
      EXPECT_EQ(follow<FE>(pdelta, offsets, 1.0e-3, &peak), 0.0);
      // Yielding fibers (the amplitude passes the yield strain several times over).
      const double d = follow<DF>(pdelta, offsets, 2.0e-2, &peak);
      const double f = follow<FF>(pdelta, offsets, 2.0e-2, &peak);
      std::printf("[ recorded force against the committed step's force, yielding Steel01 fibers (%s%s): displacement "
                  "beam %.2e, force beam %.2e of the peak %.3e ]\n",
                  pdelta ? "PDelta" : "Linear", offsets ? ", joint offsets" : "", d, f, peak);
      EXPECT_LE(d, 1e-13);
      EXPECT_EQ(f, 0.0);
    }
}

// A member along global x with vecxz = global z: local x, y, z are global x, y, z, so the local
// end forces are the global ones.
template <class Beam>
void local_is_global() {
  auto p = std::make_unique<typename Beam::Params>();
  set_section(p->mat);
  p->transf.vecxz[2] = 1.0;
  const double xe[2][3] = {{1.0, 2.0, 3.0}, {4.5, 2.0, 3.0}};
  std::vector<double> sc(Beam::NSTATE + 1, 0.0), st(Beam::NSTATE + 1, 0.0);
  double ue[12], fe[12], glo[12], loc[12];
  for (int k = 0; k < 12; ++k) ue[k] = 1.0e-3 * std::sin(1.7 * k + 0.3);
  Beam::template compute<false>(*p, xe, ue, PointArray<const double>{sc.data(), 1, femorax::point_state_size<Beam>()},
                                PointArray<double>{st.data(), 1, femorax::point_state_size<Beam>()}, fe, nullptr);
  const PointArray<const double> c{st.data(), 1, femorax::point_state_size<Beam>()};
  Beam::recorded_force(*p, xe, ue, c, glo);
  Beam::recorded_local_force(*p, xe, ue, c, loc);
  double peak = 0.0;
  for (int k = 0; k < 12; ++k) peak = std::max(peak, std::fabs(glo[k]));
  ASSERT_GT(peak, 0.0);
  for (int k = 0; k < 12; ++k) {
    EXPECT_NEAR(loc[k], glo[k], 1e-12 * peak) << "component " << k;
    EXPECT_GT(std::fabs(glo[k]), 1e-6 * peak) << "component " << k << " is not exercised";
  }
}

TEST(BeamOutput, LocalForceOfAnAxisAlignedMemberIsItsGlobalForce) {
  local_is_global<femorax::DispBeam3d<ElasticSection3d, 3>>();
  local_is_global<femorax::ForceBeam3d<ElasticSection3d, 5>>();
  local_is_global<femorax::ForceBeam3d<FiberSection3d<32>, 4>>();
}

// With a damped section: the recorded forces are the undamped member's at the same displacements
// (elastic: a function of the displacement alone), the element's own force carries the damping.
template <template <class, int> class BeamT, int NIP>
void damped_member() {
  using Damped = femorax::UniformDampedSection<ElasticSection3d, 8>;
  using Beam = BeamT<Damped, NIP>;
  using Plain = BeamT<ElasticSection3d, NIP>;
  auto p = std::make_unique<typename Beam::Params>();
  auto q = std::make_unique<typename Plain::Params>();
  set_section(p->mat.mat);
  set_section(q->mat);
  p->mat.fl.nFilter = 3;
  const double wc[3] = {3.0, 30.0, 300.0}, al[3] = {0.4, 0.5, 0.6};
  for (int i = 0; i < 3; ++i) {
    p->mat.fl.omegac[i] = wc[i];
    p->mat.fl.alpha[i] = al[i];
  }
  p->mat.fl.kcorr = 0.1;
  p->mat.eta = 0.1;
  for (auto* t : {&p->transf, &q->transf}) {
    t->vecxz[0] = 0.3;
    t->vecxz[1] = -1.0;
    t->vecxz[2] = 0.2;
  }
  const double xe[2][3] = {{0.5, -0.2, 0.1}, {2.3, 1.1, 2.6}};
  std::vector<double> sc(Beam::NSTATE + 1, 0.0), st(Beam::NSTATE + 1, 0.0), pc(Plain::NSTATE + 1, 0.0), pt(Plain::NSTATE + 1, 0.0);
  const double dt = 1.0e-3, ve[12] = {};
  double worst = 0.0, worst_local = 0.0, damping = 0.0, peak = 0.0;
  for (int step = 0; step < 6; ++step) {
    double ue[12], fe[12], want[12], out[12], loc[12], want_loc[12];
    for (int k = 0; k < 12; ++k) ue[k] = 1.0e-3 * std::sin(0.8 * (step + 1)) * std::sin(1.3 * k + 0.4);
    femorax::Rayleigh damp;
    damp.step = step == 0 ? femorax::StepContext{} : femorax::StepContext{step * dt, dt, 1};
    Beam::template compute<false>(*p, damp, xe, ue, ve, PointArray<const double>{sc.data(), 1, femorax::point_state_size<Beam>()},
                                  PointArray<double>{st.data(), 1, femorax::point_state_size<Beam>()}, fe, nullptr);
    std::swap(sc, st);
    Plain::template compute<false>(*q, xe, ue, PointArray<const double>{pc.data(), 1, femorax::point_state_size<Plain>()},
                                   PointArray<double>{pt.data(), 1, femorax::point_state_size<Plain>()}, want, nullptr);
    std::swap(pc, pt);
    Beam::recorded_force(*p, xe, ue, PointArray<const double>{sc.data(), 1, femorax::point_state_size<Beam>()}, out);
    Beam::recorded_local_force(*p, xe, ue, PointArray<const double>{sc.data(), 1, femorax::point_state_size<Beam>()}, loc);
    Plain::recorded_local_force(*q, xe, ue, PointArray<const double>{pc.data(), 1, femorax::point_state_size<Plain>()}, want_loc);
    for (int k = 0; k < 12; ++k) {
      peak = std::max(peak, std::fabs(want[k]));
      worst = std::max(worst, std::fabs(out[k] - want[k]));
      worst_local = std::max(worst_local, std::fabs(loc[k] - want_loc[k]));
      if (step > 0) damping = std::max(damping, std::fabs(fe[k] - want[k]));
    }
  }
  std::printf("[ a damped member's recorded force against the undamped member's: %.2e (local %.2e) of the peak; the "
              "element's own force carries a damping force of %.2e of it ]\n",
              worst / peak, worst_local / peak, damping / peak);
  EXPECT_LE(worst, 1e-12 * peak);
  EXPECT_LE(worst_local, 1e-12 * peak);
  EXPECT_GT(damping, 0.01 * peak);
}

template <class Sec, int NIP>
using DispBeam = femorax::DispBeam3d<Sec, NIP>;
template <class Sec, int NIP>
using ForceBeam = femorax::ForceBeam3d<Sec, NIP>;

TEST(BeamOutput, ADampedMembersRecordedForceLeavesTheDampingOut) {
  damped_member<DispBeam, 3>();
  damped_member<ForceBeam, 5>();
}

template <class Sec, int NDF>
void truss(bool yielding) {
  using Bar = femorax::TrussSection3d<Sec, NDF>;
  auto p = std::make_unique<typename Bar::Params>();
  set_section(p->mat);
  const double xe[2][3] = {{0.0, 0.0, 0.0}, {3.0, 4.0, 12.0}}, c[3] = {3.0 / 13.0, 4.0 / 13.0, 12.0 / 13.0};
  std::vector<double> sc(Bar::NSTATE + 1, 0.0), st(Bar::NSTATE + 1, 0.0);
  for (int step = 0; step < 6; ++step) {
    double ue[12] = {}, fe[12], out[12], loc[12];
    const double a = (yielding ? 0.2 : 1.0e-3) * std::sin(1.1 * (step + 1));
    for (int k = 0; k < 2 * NDF; ++k) ue[k] = a * std::sin(1.3 * k + 0.4);
    Bar::template compute<false>(*p, xe, ue, PointArray<const double>{sc.data(), 1, Bar::NSTATE},
                                 PointArray<double>{st.data(), 1, Bar::NSTATE}, fe, nullptr);
    std::swap(sc, st);
    const PointArray<const double> com{sc.data(), 1, Bar::NSTATE};
    Bar::recorded_force(*p, xe, ue, com, out);
    Bar::recorded_local_force(*p, xe, ue, com, loc);
    const double P = loc[6];
    ASSERT_NE(P, 0.0);
    for (int i = 0; i < 3; ++i) {
      EXPECT_NEAR(out[i], fe[i], 1e-13 * std::fabs(P));
      EXPECT_NEAR(out[6 + i], fe[NDF + i], 1e-13 * std::fabs(P));
      EXPECT_NEAR(out[6 + i], c[i] * P, 1e-13 * std::fabs(P));
      EXPECT_EQ(out[3 + i], 0.0);
      EXPECT_EQ(out[9 + i], 0.0);
    }
    EXPECT_EQ(loc[0], -P);
    for (int k = 0; k < 12; ++k) {
      if (k != 0 && k != 6) {
        EXPECT_EQ(loc[k], 0.0);
      }
    }
  }
}

TEST(BeamOutput, TrussForcesAlongTheBar) {
  truss<ElasticSection3d, 3>(false);
  truss<ElasticSection3d, 6>(false);
  truss<FiberSection3d<32>, 3>(true);
  truss<FiberSection3d<32>, 6>(true);
}

}  // namespace
