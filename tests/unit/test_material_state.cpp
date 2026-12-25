// Material history state in the kernels (exec/internal_force.hpp): a soil column of
// PressureDependMultiYield (stdBrick and SSPbrick), driven through a sequence of
// displacement fields with the switch to the plastic stage, against a host reference that
// runs the same element physics with its own committed and trial state per point.
//   - forces bit-identical to the reference on host backends at every step (gather), to
//     rounding on GPUs; every layout and geometry mode gives the same bits; the reference
//     forms each point's tangent and the kernels' explicit force does not (stress only);
//   - a force evaluation without a commit changes nothing (trial work is redone from the
//     committed state), so Newton iterations and the auto-tune may call it freely;
//   - set_material_stage changes only the materials named;
//   - the stored tangents and the committed tangent use the state;
//   - the compacted corrector path gives the same forces and commits the same state;
//   - an explicit stage re-checks the stable step as the soil stiffens with confinement.

#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <map>
#include <string>
#include <type_traits>
#include <vector>

#include "../common/synthetic_models.hpp"
#include "compile/batches.hpp"
#include "compile/registry.hpp"
#include "exec/explicit_analysis.hpp"
#include "exec/force_settings.hpp"
#include "exec/internal_force.hpp"
#include "exec/layout.hpp"
#include "exec/runtime.hpp"

namespace {

using namespace femorax;
using compile::Compiled;
using compile::CompileOptions;
using exec::InternalForce;

constexpr bool kHost = std::is_same_v<Kokkos::DefaultExecutionSpace::memory_space, Kokkos::HostSpace>;

io::PressureDependMultiYieldData soil(bool loose) {
  io::PressureDependMultiYieldData d;
  d.rho = loose ? 19.1 / 9.81 : 19.9 / 9.81;
  d.refShearModul = loose ? 75.0e3 : 145.0e3;
  d.refBulkModul = 2.0 * d.refShearModul * 1.3 / 1.2;
  d.frictionAng = loose ? 29.0 : 40.0;
  d.peakShearStra = 0.1;
  d.refPress = 80.0;
  d.pressDependCoe = 0.5;
  d.PTAng = loose ? 29.0 : 27.0;
  d.contrac = loose ? 0.21 : 0.03;
  d.dilat1 = loose ? 0.0 : 0.8;
  d.dilat2 = loose ? 0.0 : 5.0;
  d.liquefac1 = loose ? 10.0 : 0.0;
  d.liquefac2 = loose ? 0.02 : 0.0;
  d.liquefac3 = loose ? 1.0 : 0.0;
  d.noYieldSurf = loose ? 20 : 25;  // two surface buckets (20 and 40)
  d.e = loose ? 0.85 : 0.45;
  return d;
}

// PressureIndependMultiYield: Femora's basin clay (friction 0, 20 surfaces) above and a
// frictional material (pressure-dependent moduli, 25 surfaces: the 40 bucket) below.
io::PressureIndependMultiYieldData clay(bool frictional) {
  io::PressureIndependMultiYieldData d;
  d.rho = frictional ? 2.0 : 1.8;
  d.refShearModul = frictional ? 60.0e3 : 40.5e3;
  d.refBulkModul = frictional ? 150.0e3 : 108.0e3;
  d.cohesi = frictional ? 5.0 : 8.0;
  d.peakShearStra = 0.1;
  d.frictionAng = frictional ? 30.0 : 0.0;
  d.refPress = frictional ? 80.0 : 100.0;
  d.pressDependCoe = frictional ? 0.5 : 0.0;
  d.noYieldSurf = frictional ? 25 : 20;
  return d;
}

// PressureDependMultiYield02: a medium-dense sand of 25 surfaces (the 40 bucket) below and a loose one above.
io::PressureDependMultiYield02Data soil02(bool loose) {
  io::PressureDependMultiYield02Data d;
  d.rho = loose ? 1.9 : 2.0;
  d.refShearModul = loose ? 6.0e4 : 1.0e5;
  d.refBulkModul = loose ? 1.6e5 : 2.7e5;
  d.frictionAng = loose ? 31.0 : 36.0;
  d.peakShearStra = 0.1;
  d.refPress = 101.0;
  d.pressDependCoe = 0.5;
  d.PTAng = loose ? 26.0 : 26.0;
  d.contrac1 = loose ? 0.087 : 0.045;
  d.contrac3 = loose ? 0.18 : 0.15;
  d.dilat1 = loose ? 0.0 : 0.06;
  d.dilat3 = loose ? 0.0 : 0.15;
  d.noYieldSurf = loose ? 20 : 25;
  d.liquefac2 = loose ? 0.05 : 0.0;
  d.e = loose ? 0.85 : 0.6;
  return d;
}

// PressureDependMultiYield03 (Khosravifar et al. 2018): the same sands, with the contraction factor's parameters.
io::PressureDependMultiYield03Data soil03(bool loose) {
  io::PressureDependMultiYield03Data d;
  d.rho = loose ? 1.9 : 2.0;
  d.refShearModul = loose ? 6.0e4 : 1.0e5;
  d.refBulkModul = loose ? 1.6e5 : 2.7e5;
  d.frictionAng = loose ? 31.0 : 36.0;
  d.peakShearStra = 0.1;
  d.refPress = 101.0;
  d.pressDependCoe = 0.5;
  d.PTAng = 26.0;
  d.mType = loose ? 0 : 2;
  d.ca = loose ? 0.087 : 0.045;
  d.cb = 5.0;
  d.cc = loose ? 0.18 : 0.15;
  d.cd = 16.0;
  d.ce = 2.0;
  d.da = loose ? 0.0 : 0.06;
  d.db = 3.0;
  d.dc = loose ? 0.0 : -0.2;
  d.noYieldSurf = loose ? 20 : 25;
  return d;
}

// DruckerPrager: a cohesive sand with mixed hardening below and a frictional one with saturating hardening above
// (non-associative flow in both).
io::DruckerPragerData dp(bool upper) {
  io::DruckerPragerData d;
  d.k = upper ? 6.0e4 : 1.0e5;
  d.G = upper ? 3.0e4 : 6.0e4;
  d.sigmaY = upper ? 5.0 : 10.0;
  d.rho = upper ? 0.3 : 0.4;
  d.rhoBar = upper ? 0.1 : 0.2;
  d.Kinf = upper ? 30.0 : 0.0;
  d.Ko = upper ? 10.0 : 0.0;
  d.delta1 = upper ? 50.0 : 0.0;
  d.H = upper ? 0.0 : 1.0e3;
  d.theta = upper ? 1.0 : 0.5;
  d.density = upper ? 1.9 : 2.0;
  return d;
}

// J2CyclicBoundingSurface: a stiff clay below, a soft one above (Su large enough that the oedometric loading of
// the elastic stage stays inside the bounding surface; the shear that follows yields both).
io::J2CyclicBoundingSurfaceData j2(bool upper) {
  io::J2CyclicBoundingSurfaceData d;
  d.G = upper ? 2.5e4 : 4.0e4;
  d.K = upper ? 7.0e4 : 1.0e5;
  d.Su = upper ? 40.0 : 60.0;
  d.Den = upper ? 1.7 : 1.8;
  d.h = upper ? 0.8 : 1.2;
  d.m = upper ? 1.0 : 1.5;
  d.beta = 0.5;
  return d;
}

// ManzariDafalias: Toyoura sand (Dafalias and Manzari 2004, kPa), dense below and loose above.
io::ManzariDafaliasData md(bool upper) {
  io::ManzariDafaliasData d;
  d.G0 = 125.0;
  d.nu = 0.05;
  d.e_init = upper ? 0.85 : 0.75;
  d.Mc = 1.25;
  d.c = 0.712;
  d.lambda_c = 0.019;
  d.e0 = 0.934;
  d.ksi = 0.7;
  d.P_atm = 100.0;
  d.m = 0.01;
  d.h0 = 7.05;
  d.Ch = 0.968;
  d.nb = 1.1;
  d.A0 = 0.704;
  d.nd = 3.5;
  d.z_max = 4.0;
  d.cz = 600.0;
  d.Rho = upper ? 1.9 : 2.0;
  return d;
}

// kind "PDMY", "PIMY", "PDMY02", "PDMY03", "DP", "J2" or "MD". Without stiffness damping the
// Rayleigh regions keep alphaM only, so the force reads no tangent; with it every point's tangent
// enters the force through betaK.
io::Model column(io::ElementType type, const std::string& kind = "PDMY", bool stiffness_damping = true) {
  femorax::testing::ColumnSpec s;
  s.nx = 2;
  s.ny = 2;
  s.nz = 6;
  s.element = type;
  auto m = femorax::testing::soil_column(s);
  if (kind == "PDMY") {
    m.materials[0].data = soil(false);
    m.materials[1].data = soil(true);
  } else if (kind == "PDMY02") {
    m.materials[0].data = soil02(false);
    m.materials[1].data = soil02(true);
  } else if (kind == "PDMY03") {
    m.materials[0].data = soil03(false);
    m.materials[1].data = soil03(true);
  } else if (kind == "DP") {
    m.materials[0].data = dp(false);
    m.materials[1].data = dp(true);
  } else if (kind == "J2") {
    m.materials[0].data = j2(false);
    m.materials[1].data = j2(true);
  } else if (kind == "MD") {
    m.materials[0].data = md(false);
    m.materials[1].data = md(true);
  } else {
    m.materials[0].data = clay(true);
    m.materials[1].data = clay(false);
  }
  if (!stiffness_damping)
    for (auto& r : m.rayleigh) r.betaK = r.betaKinit = r.betaKcomm = 0.0;
  return m;
}

struct ColumnCase {
  const char* kind;
  io::ElementType type;
};
const ColumnCase kColumns[] = {{"PDMY", io::ElementType::StdBrick},
                               {"PDMY", io::ElementType::SSPbrick},
                               {"PIMY", io::ElementType::StdBrick},
                               {"PIMY", io::ElementType::SSPbrick},
                               {"PDMY02", io::ElementType::StdBrick},
                               {"PDMY02", io::ElementType::SSPbrick},
                               {"PDMY03", io::ElementType::StdBrick},
                               {"PDMY03", io::ElementType::SSPbrick},
                               {"DP", io::ElementType::StdBrick},
                               {"DP", io::ElementType::SSPbrick},
                               {"J2", io::ElementType::StdBrick},
                               {"J2", io::ElementType::SSPbrick},
                               {"MD", io::ElementType::StdBrick},
                               {"MD", io::ElementType::SSPbrick},
                               {"PDMY", io::ElementType::FourNodeTetrahedron},
                               {"PDMY", io::ElementType::TenNodeTetrahedron},
                               {"PIMY", io::ElementType::FourNodeTetrahedron},
                               {"PIMY", io::ElementType::TenNodeTetrahedron},
                               {"DP", io::ElementType::TenNodeTetrahedron},
                               {"MD", io::ElementType::TenNodeTetrahedron}};

// The displacement field of step k: oedometric compression growing to step 4, then
// cyclic shear in x with a random part.
// The shear of field's steps 5 to 14. Cyclic: two reversals and a zero crossing (step 13).
// RampAndUnload: up to step 10, then back to half: yielding and one unloading, no crossing.
enum class Shear { Cyclic, RampAndUnload };

// ManzariDafalias' columns on a device take RampAndUnload. Its integration (OpenSees' sub-steps
// with error control, Stress_Correction's iterations, alpha moved by the stress ratio in a
// sub-step whose plastic multiplier is negative and by about nothing when it is slightly
// positive) is discontinuous at the rounding level, and the cyclic path drives the loose sand to
// p of 0.01-0.6 kPa through a reversal and the zero crossing, where it lands on those jumps:
// on the host the column's force moves by up to 8e-2 of its largest value when every
// displacement moves by a relative 1e-15, and the H200 (whose multiply-adds are fused) differs
// from the host by as much. On RampAndUnload the same perturbation moves it by at most 1.8e-11,
// so the device's 1e-9 means something there. The host keeps the cyclic path: it compares bits.
// The evidence: docs/deviations.md, "ManzariDafalias".
Shear device_shear(const std::string& kind) {
  return !kHost && kind == "MD" ? Shear::RampAndUnload : Shear::Cyclic;
}

std::vector<double> field(const Compiled& c, int k, double scale, Shear shear = Shear::Cyclic, double noise = 1.0) {
  std::vector<double> u(static_cast<std::size_t>(c.dofs.num_equations), 0.0);
  const std::int32_t N = c.dofs.num_nodes();
  std::uint64_t seed = 77 + k;
  for (std::int32_t i = 0; i < N; ++i) {
    const double z = c.coords[2 * N + i] + 3.0;  // height above the base
    for (int d = 0; d < 3; ++d) {
      const auto q = c.dofs.equation(i, d);
      if (q < 0) continue;
      seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
      const double r = static_cast<double>(seed >> 11) * (2.0 / 9007199254740992.0) - 1.0;
      double v = 0.0;
      if (d == 2) v = -6e-4 * z * std::min(k, 4) / 4.0;
      if (d == 0 && k > 4) {
        if (shear == Shear::Cyclic) v = 3e-3 * z * std::sin(0.7 * (k - 4));
        else v = 3e-3 * z * (k <= 10 ? (k - 4) / 6.0 : 1.0 - 0.5 * (k - 10) / 4.0);
      }
      u[q] = scale * (v + noise * 2e-6 * r);
    }
  }
  return u;
}

// Host reference: every element with its own committed and trial state, its tangent formed.
struct Reference {
  const Compiled& c;
  std::map<std::pair<int, std::int32_t>, std::vector<double>> committed, trial;  // (batch, element)

  explicit Reference(const Compiled& cc) : c(cc) {}

  template <class Elem>
  void element(std::size_t bi, const compile::Batch& b, std::int32_t e, const std::vector<double>& u,
               const std::vector<double>& v, int stage, double* fe) {
    using Mat = typename Elem::Material;
    const auto P = static_cast<std::size_t>(b.padded);
    const std::int32_t N = c.dofs.num_nodes();
    double xe[Elem::NNODE][3], ue[Elem::NDOF], ve[Elem::NDOF];
    for (int a = 0; a < Elem::NNODE; ++a)
      for (int d = 0; d < 3; ++d) xe[a][d] = c.coords[d * N + b.node[a * P + e]];
    for (int k = 0; k < Elem::NDOF; ++k) {
      const auto q = b.eq[k * P + e];
      ue[k] = q >= 0 ? u[q] : 0.0;
      ve[k] = q >= 0 ? v[q] : 0.0;
    }
    const auto& ps = b.params[b.param[e]];
    auto p = ps.params<Elem>();
    if constexpr (has_material_stage<Mat>) apply_material_stage<Mat>(p.mat, stage);
    auto& co = committed[{static_cast<int>(bi), e}];
    auto& tr = trial[{static_cast<int>(bi), e}];
    if (co.empty()) {
      co.assign(Elem::NSTATE > 0 ? Elem::NSTATE : 1, 0.0);
      tr = co;
      if constexpr (Mat::NSTATE > 0)
        for (int gp = 0; gp < Elem::NGP; ++gp) Mat::initial_state(p.mat, {co.data() + gp * Mat::NSTATE, 1});
    }
    const PointArray<const double> cv{co.data(), 1, Mat::NSTATE};
    const PointArray<double> tv{tr.data(), 1, Mat::NSTATE};
    // With the tangent formed (Ke), as an implicit stage forms it: the explicit force reads none
    // without stiffness damping, so the stress and the state must not depend on it.
    double Ke[Elem::NDOF][Elem::NDOF];
    Elem::template compute<true>(p, ps.damping, xe, ue, ve, cv, tv, fe, Ke);
  }

  // The gather order: each equation adds its contributions in (batch, element, DOF) order.
  std::vector<double> force(const std::vector<double>& u, const std::vector<double>& v, int stage) {
    std::vector<std::vector<double>> parts(static_cast<std::size_t>(c.dofs.num_equations));
    for (std::size_t bi = 0; bi < c.batches.size(); ++bi) {
      const auto& b = c.batches[bi];
      const auto P = static_cast<std::size_t>(b.padded);
      for (std::int32_t e = 0; e < b.count; ++e) {
        double fe[30];
        registry::for_each_pair([&]<class E, class M>(int index) {
          using Elem = typename E::template Element<typename M::Material>;
          if constexpr (Elem::NDOF <= 30) {  // the solids this test runs; larger elements are never its batches
            if (index == b.pair) element<Elem>(bi, b, e, u, v, stage, fe);
          }
        });
        for (int k = 0; k < b.ndof; ++k) {
          const auto q = b.eq[k * P + e];
          if (q >= 0) parts[q].push_back(fe[k]);
        }
      }
    }
    std::vector<double> f(parts.size(), 0.0);
    for (std::size_t q = 0; q < parts.size(); ++q) {
      double s = 0.0;
      for (double x : parts[q]) s += x;
      f[q] = s;
    }
    return f;
  }
  void commit() { std::swap(committed, trial); }
};

std::vector<double> run(InternalForce& k, const std::vector<double>& u, const std::vector<double>& v,
                        const exec::ForceSettings& s) {
  auto hu = Kokkos::create_mirror_view(k.u);
  auto hv = Kokkos::create_mirror_view(k.v);
  for (std::size_t i = 0; i < u.size(); ++i) {
    hu(i) = u[i];
    hv(i) = v[i];
  }
  Kokkos::deep_copy(k.u, hu);
  Kokkos::deep_copy(k.v, hv);
  k.compute(s);
  auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), k.f);
  return std::vector<double>(hf.data(), hf.data() + hf.extent(0));
}

double max_abs(const std::vector<double>& a) {
  double m = 0;
  for (double x : a) m = std::max(m, std::abs(x));
  return m;
}

// On a device: whether the host's own answer still means something, so that the device can be held to it at 1e-9.
// ManzariDafalias' jumps (Shear, above) are at the rounding level: a second host reference, every displacement a
// relative 1e-15 off, follows the first until a point lands on a jump. The bricks' columns stay together through the 14
// steps (1e-11 of the largest force); in the 10-node tetrahedra a point meets a jump from step 6 on, on every path
// tried (RoundingSensitivityOfManzariDafalias, below), and from there the values are no reference.
struct Nudged {
  Reference ref;
  bool on, together = true;
  Nudged(const Compiled& c, const std::string& kind) : ref(c), on(!kHost && kind == "MD") {}
  bool comparable(std::vector<double> u, const std::vector<double>& v, int stage, const std::vector<double>& want) {
    if (!on || !together) return together;
    for (std::size_t i = 0; i < u.size(); ++i) u[i] *= i % 2 ? 1.0 + 1e-15 : 1.0 - 1e-15;
    const auto other = ref.force(u, v, stage);
    ref.commit();
    for (std::size_t q = 0; q < want.size(); ++q) together = together && std::abs(other[q] - want[q]) <= 1e-10 * max_abs(want);
    return together;
  }
};

// Not a check: how much the host's own ManzariDafalias columns move when every displacement moves by a relative 1e-15
// (Shear, above).
TEST(MaterialState, DISABLED_RoundingSensitivityOfManzariDafalias) {
  for (const auto type : {io::ElementType::StdBrick, io::ElementType::SSPbrick, io::ElementType::TenNodeTetrahedron})
    for (const Shear shear : {Shear::Cyclic, Shear::RampAndUnload})
      for (const double noise : {0.0, 1.0, 3.0, 10.0, 30.0}) {
        const io::Model m = column(type, "MD", false);
        const Compiled c = compile_model(m, CompileOptions{});
        Reference a(c), b(c);
        double worst = 0.0;
        std::string by_step;
        for (int step = 1; step <= 14; ++step) {
          const auto u = field(c, step, 1.0, shear, noise), v = field(c, step, 0.01, shear, noise);
          auto w = u;
          for (std::size_t i = 0; i < w.size(); ++i) w[i] *= i % 2 ? 1.0 + 1e-15 : 1.0 - 1e-15;
          const auto fa = a.force(u, v, step >= 5), fb = b.force(w, v, step >= 5);
          double d = 0.0;
          for (std::size_t q = 0; q < fa.size(); ++q) d = std::max(d, std::abs(fa[q] - fb[q]) / max_abs(fa));
          worst = std::max(worst, d);
          char t[16];
          std::snprintf(t, sizeof t, " %.0e", d);
          by_step += t;
          a.commit();
          b.commit();
        }
        std::printf("[ %s, %s, random part x %.0f: %.1e of the largest force; by step%s ]\n", io::to_string(type),
                    shear == Shear::Cyclic ? "cyclic" : "ramp and unload", noise, worst,
                    by_step.c_str());
      }
}

TEST(MaterialState, MultiYieldColumnMatchesTheHostReference) {
  for (const bool stiff : {true, false}) {
    for (const auto& [kind, type] : kColumns) {
      SCOPED_TRACE(std::string(kind) + " " + io::to_string(type) + (stiff ? "" : ", alphaM only"));
      const io::Model m = column(type, kind, stiff);
      CompileOptions co;
      co.simd_width = femorax::simd_width();
      const Compiled c = compile_model(m, co);
      // The multi-yield materials: NS 40 (25 surfaces) and NS 20; DruckerPrager: one batch, two parameter sets.
      const std::string kd = kind;
      const Shear shear = device_shear(kd);
      ASSERT_EQ(c.batches.size(), kd == "DP" || kd == "J2" || kd == "MD" ? 1u : 2u);
      InternalForce k(c, exec::GeometryCache::On);
      ASSERT_TRUE(k.has_state());
      k.set_material_stage(0, 0);  // the elastic stage first, as the reference (the multi-yield materials start there)
      k.set_material_stage(1, 0);
      Reference ref(c);
      Nudged nudged(c, kd);
      int compared = 0;  // steps held to the host's values on a device
      const auto variants = exec::tunable_variants(k);
      int stage = 0;
      double worst = 0.0;
      for (int step = 1; step <= 14; ++step) {
        SCOPED_TRACE("step " + std::to_string(step));
        if (step == 5) {  // updateMaterialStage -stage 1 for both materials
          stage = 1;
          EXPECT_TRUE(k.set_material_stage(0, 1));
          EXPECT_TRUE(k.set_material_stage(1, 1));
        }
        const auto u = field(c, step, 1.0, shear), v = field(c, step, 0.01, shear);
        const auto want = ref.force(u, v, stage);
        const auto got = run(k, u, v, exec::default_force_settings());
        for (double x : want) ASSERT_TRUE(std::isfinite(x));  // a memcmp alone would pass a NaN response
        if (kHost) {
          ASSERT_EQ(std::memcmp(got.data(), want.data(), got.size() * sizeof(double)), 0);
        } else if (nudged.comparable(u, v, stage, want)) {
          for (std::size_t q = 0; q < got.size(); ++q) EXPECT_NEAR(got[q], want[q], 1e-9 * max_abs(want));
          ++compared;
        }
        for (std::size_t q = 0; q < got.size() && (kHost || nudged.together); ++q)
          worst = std::max(worst, std::abs(got[q] - want[q]) / max_abs(want));
        // Without a commit, any number of evaluations (other variants, a trial far away) leave
        // the next one unchanged.
        for (const auto& s : variants) {
          const auto again = run(k, u, v, s);
          if (exec::layouts_share_arithmetic() || s.layout == exec::default_force_settings().layout) {
            EXPECT_EQ(again, got) << exec::to_string(s);
          }
        }
        run(k, field(c, step + 7, 3.0), v, exec::default_force_settings());
        EXPECT_EQ(run(k, u, v, exec::default_force_settings()), got);
        k.commit_state();
        ref.commit();
      }
      EXPECT_GE(kHost ? 14 : compared, type == io::ElementType::TenNodeTetrahedron && kd == "MD" ? 5 : 14);
      std::printf("[ %s %s column%s, 14 steps with the stage switch: largest difference from the host reference "
                  "%.2e ]\n", io::to_string(type), kind, stiff ? "" : " (alphaM only)", worst);
    }
  }
}

// The compacted corrector path (exec/compacted_kernels.hpp) through a whole sequence: its
// trial state is the one committed, every layout and geometry mode, against the same host
// reference. Bit-identical on host backends; on GPUs the corrector is its own kernel and
// agrees to rounding.
TEST(MaterialState, CompactedCorrectorPathMatchesTheHostReference) {
  for (const bool stiff : {true, false}) {
    for (const auto& [kind, type] : kColumns) {
      if (std::string(kind) == "J2") continue;  // not a SplitMaterial: no predictor / corrector split
      SCOPED_TRACE(std::string(kind) + " " + io::to_string(type) + (stiff ? "" : ", alphaM only"));
      const Shear shear = device_shear(kind);
      const io::Model m = column(type, kind, stiff);
      CompileOptions co;
      co.simd_width = femorax::simd_width();
      const Compiled c = compile_model(m, co);
      InternalForce k(c, exec::GeometryCache::On);
      ASSERT_TRUE(k.has_split_material());
      exec::ForceSettings s = exec::default_force_settings();
      s.material = exec::MaterialPath::Compacted;
      EXPECT_EQ(exec::to_string(s).substr(exec::to_string(s).size() - 10), "_compacted");
      exec::ForceSettings parsed;
      ASSERT_TRUE(exec::parse_settings(exec::to_string(s), parsed));
      EXPECT_EQ(parsed.material, exec::MaterialPath::Compacted);
      std::vector<exec::ForceSettings> variants;
      for (const auto& v : exec::all_variants(k))
        if (v.material == exec::MaterialPath::Compacted && v.deterministic()) variants.push_back(v);
      ASSERT_FALSE(variants.empty());
      k.set_material_stage(0, 0);
      k.set_material_stage(1, 0);
      Reference ref(c);
      Nudged nudged(c, kind);
      int compared = 0;
      int stage = 0;
      double worst = 0.0;
      std::int64_t plastic = 0, points = 0;
      for (int step = 1; step <= 14; ++step) {
        SCOPED_TRACE("step " + std::to_string(step));
        if (step == 5) {
          stage = 1;
          EXPECT_TRUE(k.set_material_stage(0, 1));
          EXPECT_TRUE(k.set_material_stage(1, 1));
        }
        const auto u = field(c, step, 1.0, shear), v = field(c, step, 0.01, shear);
        const auto want = ref.force(u, v, stage);
        for (double x : want) ASSERT_TRUE(std::isfinite(x));
        const bool comparable = nudged.comparable(u, v, stage, want);
        compared += comparable;
        for (const auto& vs : variants) {  // every compacted variant, no commit between them
          const auto got = run(k, u, v, vs);
          if (kHost) {
            ASSERT_EQ(std::memcmp(got.data(), want.data(), got.size() * sizeof(double)), 0) << exec::to_string(vs);
          } else if (comparable) {
            for (std::size_t q = 0; q < got.size(); ++q) EXPECT_NEAR(got[q], want[q], 1e-9 * max_abs(want));
          }
          for (std::size_t q = 0; q < got.size() && comparable; ++q)
            worst = std::max(worst, std::abs(got[q] - want[q]) / max_abs(want));
        }
        run(k, u, v, s);  // the trial state that is committed: the compacted path's
        plastic += k.last_plastic_points();
        points += k.num_elements() * (type == io::ElementType::StdBrick ? 8 : type == io::ElementType::TenNodeTetrahedron ? 4 : 1);
        k.commit_state();
        ref.commit();
      }
      EXPECT_GE(compared, !kHost && type == io::ElementType::TenNodeTetrahedron && std::string(kind) == "MD" ? 5 : 14);
      EXPECT_GT(plastic, 0);
      EXPECT_LT(plastic, points);
      std::printf("[ %s %s column%s, compacted corrector: %lld of %lld point updates took the corrector; largest "
                  "difference from the host reference %.2e ]\n",
                  io::to_string(type), kind, stiff ? "" : " (alphaM only)", static_cast<long long>(plastic),
                  static_cast<long long>(points), worst);
    }
  }
}

// A viscous material (J2CyclicBoundingSurface's chi Ce deps / dT) lowers the explicit stable step exactly as Rayleigh
// betaKinit = chi on the same elements does (contracts.hpp, kViscous), plain and Uniform-damped.
TEST(MaterialState, AViscousMaterialLowersTheStableStepAsBetaKinit) {
  for (const auto type : {io::ElementType::StdBrick, io::ElementType::SSPbrick}) {
    SCOPED_TRACE(io::to_string(type));
    auto dt = [&](double chi, double betaKinit, bool uniform) {
      io::Model m = column(type, "J2");
      for (auto& mat : m.materials) std::get<io::J2CyclicBoundingSurfaceData>(mat.data).chi = chi;
      for (auto& r : m.rayleigh) {
        r.alphaM = r.betaK = r.betaKcomm = 0.0;
        r.betaKinit = betaKinit;
      }
      if (uniform) {
        io::UniformDampingRegion u;
        u.id = "u";
        u.ratio = 0.02;
        u.freq1 = 0.5;
        u.freq2 = 20.0;
        for (const auto& g : m.elements) u.elements.insert(u.elements.end(), g.tags.begin(), g.tags.end());
        m.uniform.push_back(u);
      }
      CompileOptions co;
      co.simd_width = femorax::simd_width();
      const Compiled c = compile_model(m, co);
      InternalForce k(c, exec::GeometryCache::On);
      return k.min_critical_dt(ExplicitScheme::ExplicitDifference);
    };
    for (const bool uniform : {false, true}) {
      const double plain = dt(0.0, 0.0, uniform), viscous = dt(2e-3, 0.0, uniform), rayleigh = dt(0.0, 2e-3, uniform);
      EXPECT_LT(viscous, 0.9 * plain);
      EXPECT_DOUBLE_EQ(viscous, rayleigh);
      std::printf("[ %s J2 column%s: stable step %.4e, with chi 2e-3 %.4e (betaKinit 2e-3: %.4e) ]\n",
                  io::to_string(type), uniform ? ", Uniform-damped" : "", plain, viscous, rayleigh);
    }
  }
}

TEST(MaterialState, StageChangesOnlyTheNamedMaterial) {
  const io::Model m = column(io::ElementType::SSPbrick);
  CompileOptions co;
  co.simd_width = femorax::simd_width();
  const Compiled c = compile_model(m, co);
  InternalForce k(c, exec::GeometryCache::On);
  const auto u0 = field(c, 4, 1.0), v = field(c, 4, 0.0);
  run(k, u0, v, exec::default_force_settings());
  k.commit_state();
  const auto u = field(c, 9, 1.0);
  const auto elastic = run(k, u, v, exec::default_force_settings());
  EXPECT_TRUE(k.set_material_stage(1, 1));       // the loose sand only
  EXPECT_FALSE(k.set_material_stage(5, 1));      // no such material in the model's batches
  const auto partly = run(k, u, v, exec::default_force_settings());
  EXPECT_TRUE(k.set_material_stage(0, 1));
  const auto plastic = run(k, u, v, exec::default_force_settings());
  EXPECT_NE(partly, elastic);
  EXPECT_NE(plastic, partly);
  EXPECT_TRUE(k.set_material_stage(0, 0));
  EXPECT_TRUE(k.set_material_stage(1, 0));
  EXPECT_EQ(run(k, u, v, exec::default_force_settings()), elastic);  // nothing was committed
}

TEST(MaterialState, OperatorUsesTheStateAndRecomputedFallsBackToStored) {
  const io::Model m = column(io::ElementType::StdBrick);
  CompileOptions co;
  co.simd_width = femorax::simd_width();
  const Compiled c = compile_model(m, co);
  InternalForce k(c, exec::GeometryCache::On);
  EXPECT_FALSE(k.constant_tangents());
  EXPECT_EQ(k.tangent_symmetry(), TangentSymmetry::SymmetricPositiveSemidefinite);
  const auto r = k.resolve(exec::OperatorSettings{exec::Scatter::Gather, exec::Geometry::Cached,
                                                  exec::TangentSource::Recomputed});
  EXPECT_EQ(r.tangent, exec::TangentSource::Stored);
  EXPECT_EQ(k.resolve(exec::OperatorSettings{}).tangent, exec::TangentSource::Stored);
  k.enable_stored_tangents();
  // Plastic state: consolidate elastically, switch, shear; then the tangent at the
  // committed state differs from the elastic one, and the operator sees it.
  const std::size_t n = static_cast<std::size_t>(k.num_equations());
  exec::Vec uv("u", n), x("x", n), y0("y0", n), y1("y1", n);
  auto set = [&](const std::vector<double>& h) {
    auto m_ = Kokkos::create_mirror_view(uv);
    for (std::size_t i = 0; i < n; ++i) m_(i) = h[i];
    Kokkos::deep_copy(uv, m_);
  };
  Kokkos::deep_copy(x, 1e-3);
  set(field(c, 0, 0.0));
  k.store_tangents(uv, {});
  k.apply_operator({1.0, 0.0, 0.0}, {}, uv, x, y0);  // elastic, zero state
  for (int step = 1; step <= 4; ++step) {
    run(k, field(c, step, 1.0), field(c, step, 0.0), exec::default_force_settings());
    k.commit_state();
  }
  k.set_material_stage(0, 1);
  k.set_material_stage(1, 1);
  const auto us = field(c, 8, 1.0);
  run(k, us, field(c, 8, 0.0), exec::default_force_settings());
  set(us);
  k.store_tangents(uv, {});
  k.apply_operator({1.0, 0.0, 0.0}, {}, uv, x, y1);
  auto h0 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y0);
  auto h1 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y1);
  double diff = 0, scale = 0;
  for (std::size_t i = 0; i < n; ++i) {
    diff = std::max(diff, std::abs(h1(i) - h0(i)));
    scale = std::max(scale, std::abs(h0(i)));
  }
  EXPECT_GT(diff, 1e-3 * scale);  // the pressure-dependent, elastoplastic tangent
  // ModifiedNewton -initial: the stiffness term uses the initial tangent (the reference
  // elastic one, what the zero state gave), whatever the state.
  exec::Vec y2("y2", n);
  k.apply_operator({1.0, 0.0, 0.0, true}, {}, uv, x, y2);
  auto h2 = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), y2);
  double d02 = 0;
  for (std::size_t i = 0; i < n; ++i) d02 = std::max(d02, std::abs(h2(i) - h0(i)));
  EXPECT_LE(d02, 1e-12 * scale);
  // The stable step reads the committed state too (finite and positive).
  const double dt = k.min_critical_dt(ExplicitScheme::ExplicitDifference);
  EXPECT_GT(dt, 0.0);
  EXPECT_TRUE(std::isfinite(dt));
}

// Gravity switched on in an explicit stage, in the plastic stage from zero stress: the
// moduli start at getModulusFactor of the residual pressure (about 7% of the reference) and
// grow with the confinement, so the stable step shrinks during the stage. A dt that is
// stable at the start stops the run at the first periodic check after it is not.
TEST(MaterialState, TheStableStepBoundNeverOverstatesTheStep) {
  // The periodic re-check (contracts.hpp, ScaledStability): each element's reference omega^2
  // once per stage, then the largest factor of its points times it. Through the stage switch
  // and loading the bound's step is never above the exact one, equal to it while every point
  // has the same factor, and close to it otherwise.
  for (const auto& [kind, type] : kColumns) {
    if (std::string(kind) == "J2") continue;  // STABILITY_CONSTANT: its stable tangent is the elastic one
    SCOPED_TRACE(std::string(kind) + " " + io::to_string(type));
    const Compiled c = compile_model(column(type, kind), CompileOptions{});
    InternalForce k(c, exec::GeometryCache::On);
    ASSERT_TRUE(k.stability_may_change());
    k.prepare_stability_bounds();
    using B = InternalForce::Batches;
    for (const auto scheme : {ExplicitScheme::ExplicitDifference, ExplicitScheme::CentralDifference}) {
      const double exact = k.min_critical_dt(scheme, B::Changing), bound = k.min_critical_dt_bound(scheme);
      EXPECT_LE(bound, exact);
      EXPECT_NEAR(bound / exact, 1.0, 1e-11);  // stage 0: every factor is 1
    }
    // With the reference values the exact check solves only the elements that can set the step (min_critical_dt_selected);
    // the reference: the smallest of every element's own step.
    const auto smallest = [&](ExplicitScheme scheme) {
      double m = 1e300;
      for (const auto& batch : k.element_critical_dts(scheme))
        for (const double dt : batch) m = std::min(m, dt);
      return m;
    };
    double lo = 1.0;
    for (int step = 1; step <= 10; ++step) {
      if (step == 3) {
        EXPECT_TRUE(k.set_material_stage(0, 1));
        EXPECT_TRUE(k.set_material_stage(1, 1));
      }
      if (step == 6) k.prepare_stability_bounds();  // at the state of a later stage's start
      // On a device ManzariDafalias takes the path of the other tests (device_shear): the cyclic one brings its loose sand
      // to almost no pressure, where a point cuts one step into so many that a launch took 40 s on an H200.
      const Shear shear = device_shear(kind);
      run(k, field(c, step, 1.0, shear), field(c, step, 0.01, shear), exec::default_force_settings());
      k.commit_state();
      const auto scheme = ExplicitScheme::ExplicitDifference;
      const double exact = k.min_critical_dt(scheme, B::Changing), bound = k.min_critical_dt_bound(scheme);
      EXPECT_LE(bound, exact) << step;
      EXPECT_NEAR(exact / smallest(scheme), 1.0, exec::kernels::kDeviceSpace ? 1e-13 : 0.0) << step;
      lo = std::min(lo, bound / exact);
    }
    std::printf("[ %s %s column: the bound's stable step is %.4f-1 of the exact one ]\n", io::to_string(type), kind,
                lo);
    EXPECT_GT(lo, 0.5);
  }
}

TEST(MaterialState, ExplicitStageStopsWhenTheStableStepFallsBelowDt) {
  auto model = [](double dt, int steps) {
    io::Model m = column(io::ElementType::SSPbrick);
    m.process.push_back({"000000", "", io::UpdateMaterialStageStep{{1, 2}, 1}});
    io::AnalysisStep a;
    a.name = "gravity";
    a.dt = dt;
    a.num_steps = steps;
    a.integrator = io::Integrator::ExplicitDifference;
    m.process.push_back({"000001", "", a});
    return m;
  };
  exec::RunOptions o;
  o.verbose = false;
  o.stable_step_check_interval = 10;
  const auto first = exec::run_model(model(1e-6, 10), o);
  const double dt0 = first.stages.at(0).critical_dt;
  ASSERT_GT(dt0, 0.0);
  EXPECT_LE(first.stages.at(0).min_critical_dt, dt0);
  try {
    exec::run_model(model(0.6 * dt0, 4000), o);
    FAIL() << "expected the stable step check to stop the run";
  } catch (const io::ModelError& e) {
    const std::string what = e.what();
    EXPECT_NE(what.find("the stable step fell to"), std::string::npos) << what;
    EXPECT_NE(what.find("allow_unstable_dt"), std::string::npos) << what;
  }
}

}  // namespace
