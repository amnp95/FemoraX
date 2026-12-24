// J2CyclicBoundingSurface (3D) against OpenSees along the strain paths of
// tests/reference/drivers/j2_cyclic_bounding_surface_material.cpp (data in
// tests/reference/data/nd/j2_cyclic_bounding_surface): the same calls in the same order (stage
// switches, ops_Dt, discarded trials, commits).
//
// - The OpenSees form (J2CyclicBoundingSurfaceOpenSees) replays every file and gives OpenSees'
//   stress, tangent, kappa and psi at every step, and the stress of every discarded trial. It
//   models OpenSees' members (the trial buffer persists between calls, commit copies it), so it
//   also reproduces OpenSees' stale stress after a discarded trial.
// - The FemoraX form (J2CyclicBoundingSurface) gives OpenSees' stress, kappa and psi bit for bit
//   on every path where none of OpenSees' bugs acts (the tangent is the corrected one), and the
//   tests below show each bug in OpenSees' own output.
// State through strided views with a stride of 3 (not contiguous), so a wrong index shows.

#include "physics/materials/j2_cyclic_bounding_surface.hpp"
#include "reference_data.hpp"

#if __has_include(<features.h>)
#include <features.h>  // __GLIBC_MINOR__
#endif
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace femorax::test;
using OS = femorax::J2CyclicBoundingSurfaceOpenSees;
using FX = femorax::J2CyclicBoundingSurface;
constexpr int kStride = 3;

// The material default (docs/deviations.md), relative to the file's largest value. Other math
// libraries' pow rounds differently in the last bits (see test_pdmy_reference.cpp).
#if defined(_MSC_VER)
constexpr double kRelTol = 3e-12;
#elif defined(__INTEL_LLVM_COMPILER) || (defined(__GLIBC__) && __GLIBC__ == 2 && __GLIBC_MINOR__ < 34)
constexpr double kRelTol = 1e-13;
#else
constexpr double kRelTol = 1e-14;
#endif

template <class M>
typename M::Params params_of(const ReferenceFile& ref) {
  femorax::J2CyclicBoundingSurfaceInput in{ref.param("G"),  ref.param("K"),  ref.param("su"),
                                           ref.param("rho"), ref.param("h"),  ref.param("m"),
                                           ref.param("h0"),  ref.param("chi"), ref.param("beta")};
  typename M::Params p{};
  EXPECT_EQ(M::setup(in, p), M::Ok) << ref.path;
  return p;
}

std::string path_of(const ReferenceFile& ref) { return ref.header.at("path"); }

struct Row {
  bool pre = false;
  double psig[6] = {};
  double sig[6] = {};
  double kappa = 0, psi = 0;
  double D[6][6] = {};
  std::vector<double> state;  // the trial state after the step (before the commit)
};

// Replays a file with material M. copy_commit: commit copies the trial buffer into the committed
// one and the trial buffer persists (OpenSees' members); otherwise the buffers swap (FemoraX).
template <class M>
std::vector<Row> replay(const ReferenceFile& ref, bool copy_commit) {
  auto p = params_of<M>(ref);
  std::vector<double> a(M::NSTATE * kStride, -7.0), b(M::NSTATE * kStride, -7.0);
  femorax::Strided<double> C{a.data(), kStride}, T{b.data(), kStride};
  M::initial_state(p, C);
  M::initial_state(p, T);
  const int c_stage = ref.column("stage"), c_dt = ref.column("dt"), c_pre = ref.column("pre"),
            c_eps = ref.column("eps0");
  std::vector<Row> out;
  double prev[6] = {};
  for (const auto& r : ref.rows) {
    Row row;
    p.loadStage = static_cast<int>(r[c_stage]);
    femorax::StepContext step{};
    step.dT = r[c_dt];
    double eps[6], D[6][6];
    for (int i = 0; i < 6; ++i) eps[i] = r[c_eps + i];
    if (r[c_pre] != 0.0) {
      row.pre = true;
      double pre[6];
      for (int i = 0; i < 6; ++i) pre[i] = prev[i] + 3.0 * (eps[i] - prev[i]);
      M::update(step, p, C, T, pre, row.psig, D);
    }
    M::update(step, p, C, T, eps, row.sig, row.D);
    row.kappa = T[M::STATE::KAPPA];
    row.psi = T[M::STATE::PSI];
    for (int k = 0; k < M::NSTATE; ++k) row.state.push_back(T[k]);
    out.push_back(row);
    if (copy_commit) {
      for (int k = 0; k < M::NSTATE; ++k) C[k] = T[k];
    } else {
      std::swap(C.base, T.base);
    }
    std::copy(eps, eps + 6, prev);
  }
  return out;
}

bool same(double x, double y) { return std::memcmp(&x, &y, sizeof x) == 0 || (std::isnan(x) && std::isnan(y)); }

struct Compare {
  long values = 0, bitwise = 0;
  double worst = 0.0;
  std::string first;
  void add(double got, double want, double scale, const std::string& where) {
    ++values;
    if (same(got, want)) {
      ++bitwise;
      return;
    }
    const double rel = (std::isnan(got) != std::isnan(want)) ? INFINITY : std::abs(got - want) / scale;
    if (rel > worst) worst = rel;
    if (first.empty()) {
      char b[160];
      std::snprintf(b, sizeof b, " (%.17g against OpenSees' %.17g)", got, want);
      first = where + b;
    }
  }
};

double file_scale(const ReferenceFile& ref, const char* first_col, int n) {
  const int c = ref.column(first_col);
  double m = 0.0;
  for (const auto& r : ref.rows)
    for (int i = 0; i < n; ++i)
      if (std::isfinite(r[c + i])) m = std::max(m, std::abs(r[c + i]));
  return m > 0.0 ? m : 1.0;
}

std::vector<ReferenceFile> all_files() {
  std::vector<ReferenceFile> files;
  for (const auto& f : reference_files("nd/j2_cyclic_bounding_surface", "J2CyclicBoundingSurface_"))
    files.push_back(read_reference(f));
  return files;
}

// A step where OpenSees' local Newton failed (zero stress at a strained state, kappa NaN) or
// ended at a root with kappa < 0 (bug 4).
bool opensees_failed(const ReferenceFile& ref, const std::vector<double>& r) {
  const int c_sig = ref.column("sig0"), c_eps = ref.column("eps0");
  bool zero = true, strained = false;
  for (int i = 0; i < 6; ++i) {
    zero = zero && r[c_sig + i] == 0.0;
    strained = strained || r[c_eps + i] != 0.0;
  }
  const double kappa = r[ref.column("kappa")];
  return r[ref.column("stage")] == 1.0 &&
         ((zero && strained && path_of(ref) != "isotropic") || std::isnan(kappa) || kappa < 0.0);
}

// || dev(s) || (OpenSees' vector_norm(., 1)) of a stress.
double dev_stress_norm(const double* s) {
  const double p = (s[0] + s[1] + s[2]) / 3.0;
  double q = 0.0;
  for (int i = 0; i < 6; ++i) q += (i < 3 ? (s[i] - p) * (s[i] - p) : 2.0 * s[i] * s[i]);
  return std::sqrt(q);
}

TEST(J2CyclicBoundingSurfaceReference, TheOpenSeesFormIsOpenSees) {
  const auto files = all_files();
  ASSERT_GE(files.size(), 40u) << "reference data missing: " << reference_data_dir();
  long values = 0, bitwise = 0;
  for (const auto& ref : files) {
    EXPECT_EQ(ref.header.at("opensees_commit"), opensees_pinned_commit);
    const auto rows = replay<OS>(ref, true);
    const double ss = file_scale(ref, "sig0", 6), sd = file_scale(ref, "D00", 36);
    const int c_sig = ref.column("sig0"), c_psig = ref.column("psig0"), c_D = ref.column("D00");
    Compare cmp;
    for (std::size_t k = 0; k < rows.size(); ++k) {
      const auto& r = ref.rows[k];
      const std::string at = ref.path + " step " + std::to_string(k);
      for (int i = 0; i < 6; ++i) {
        cmp.add(rows[k].sig[i], r[c_sig + i], ss, at + " sig" + std::to_string(i));
        if (rows[k].pre) cmp.add(rows[k].psig[i], r[c_psig + i], ss, at + " discarded trial's sig" + std::to_string(i));
      }
      cmp.add(rows[k].kappa, r[ref.column("kappa")], std::max(1.0, std::abs(r[ref.column("kappa")])), at + " kappa");
      cmp.add(rows[k].psi, r[ref.column("psi")], ss, at + " psi");
      for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) cmp.add(rows[k].D[i][j], r[c_D + 6 * i + j], sd, at + " D");
    }
    EXPECT_LE(cmp.worst, kRelTol) << cmp.first;
    values += cmp.values;
    bitwise += cmp.bitwise;
  }
  std::printf("[ J2Cyclic ] OpenSees form: %zu files, %ld of %ld values bit for bit\n", files.size(), bitwise, values);
}

// Step by step: from OpenSees' committed state (the OpenSees form's, which is OpenSees' bit for
// bit), each FemoraX step gives OpenSees' stress, kappa and psi bit for bit, except where one
// of OpenSees' bugs acts in that step, and each such step is accounted for:
//   bug 1  the elastic and visco-elastic stages (OpenSees' moduli), and the viscous stress
//          D deps / dT in the elastoplastic stage (D = chi Ce): there the inviscid state is
//          OpenSees' and only the viscous stress differs;
//   bug 3  a deviatoric increment below 1e-10: the state is OpenSees', the stress returned is not;
//   bug 4  OpenSees' local Newton failed (50 iterations) or ended at kappa < 0;
//          An elastoplastic step that starts outside the bounding surface (OpenSees' state after
//          bug 5, or after an elastic stage) starts in FemoraX from the stress scaled back onto it;
//   bug 5  OpenSees accepted a residual that FemoraX's capped tolerance does not (first residual
//          above 1, the last above 2e-10): FemoraX iterates further.
// The tangent is checked against the corrected expression of FemoraX's psi (bug 2) everywhere.
TEST(J2CyclicBoundingSurfaceReference, EachFemoraXStepIsOpenSeesWhereNoBugActs) {
  long lapack = 0, elimination = 0, same_steps = 0, after_failure = 0, bug1 = 0, bug1_viscous = 0, bug3 = 0, bug4 = 0, bug5 = 0, values = 0, bitwise = 0;
  long projected = 0;
  double farthest = 1.0;
  for (const auto& ref : all_files()) {
    auto po = params_of<OS>(ref);
    auto pf = params_of<FX>(ref);
    std::vector<double> co(OS::NSTATE), to(OS::NSTATE), cf(FX::NSTATE * kStride), tf(FX::NSTATE * kStride);
    femorax::Strided<double> Co{co.data(), 1}, To{to.data(), 1}, Cf{cf.data(), kStride}, Tf{tf.data(), kStride};
    OS::initial_state(po, Co);
    OS::initial_state(po, To);
    const int c_stage = ref.column("stage"), c_dt = ref.column("dt"), c_pre = ref.column("pre"),
              c_eps = ref.column("eps0"), c_sig = ref.column("sig0");
    const double ss = file_scale(ref, "sig0", 6), K = ref.param("K"), G = ref.param("G"), chi = ref.param("chi");
    double prev[6] = {};
    for (std::size_t k = 0; k < ref.rows.size(); ++k) {
      const auto& r = ref.rows[k];
      po.loadStage = pf.loadStage = static_cast<int>(r[c_stage]);
      femorax::StepContext step{};
      step.dT = r[c_dt];
      double eps[6], so[6], sf[6], Do[6][6], Df[6][6];
      for (int i = 0; i < 6; ++i) eps[i] = r[c_eps + i];
      if (r[c_pre] != 0.0) {
        double pre[6];
        for (int i = 0; i < 6; ++i) pre[i] = prev[i] + 3.0 * (eps[i] - prev[i]);
        OS::update(step, po, Co, To, pre, so, Do);
      }
      for (int i = 0; i < FX::NSTATE; ++i) Cf[i] = Co[i];  // OpenSees' committed state (the same layout)
      const auto tro = OS::trace_update(step, po, Co, To, eps, so, Do);
      const auto trf = FX::trace_update(step, pf, Cf, Tf, eps, sf, Df);
      lapack += tro.lapack;
      elimination += tro.elimination;
      for (int i = 0; i < 6; ++i) ASSERT_TRUE(same(so[i], r[c_sig + i])) << ref.path << " step " << k;
      const std::string at = ref.path + " step " + std::to_string(k);
      const bool dead = !std::isfinite(Cf[FX::STATE::KAPPA]) || !std::isfinite(Cf[FX::STATE::PSI]);
      const double start = FX::strength_ratio(pf, Cf);
      if (!dead && pf.loadStage == 1 && start > 1.0 + FX::ON_SURFACE) {
        // The start scaled back onto the bounding surface: a finite stress on or inside it, the mean stress moved
        // by the volumetric increment only.
        double end[6];
        for (int i = 0; i < 6; ++i) end[i] = Tf[FX::STATE::STRESS + i];
        const double dvol = (eps[0] + eps[1] + eps[2]) -
                            (co[OS::STATE::STRAIN] + co[OS::STATE::STRAIN + 1] + co[OS::STATE::STRAIN + 2]);
        const double p0 = (co[OS::STATE::STRESS] + co[OS::STATE::STRESS + 1] + co[OS::STATE::STRESS + 2]) / 3.0;
        for (int i = 0; i < 6; ++i) EXPECT_TRUE(std::isfinite(sf[i])) << at;
        EXPECT_LE(FX::strength_ratio(pf, Tf), 1.0 + 1e-8) << at;
        EXPECT_NEAR((end[0] + end[1] + end[2]) / 3.0, p0 + K * dvol, 1e-12 * ss) << at;
        ++projected;
        farthest = std::max(farthest, start);
        for (int i = 0; i < OS::NSTATE; ++i) Co[i] = To[i];
        std::copy(eps, eps + 6, prev);
        continue;
      }
      if (dead || std::isnan(sf[0])) {  // OpenSees committed a failed step's NaN, or FemoraX fails (no root)
        EXPECT_TRUE(dead || tro.iterations == 50 || To[OS::STATE::KAPPA] < 0.0) << at;
        ++after_failure;
        for (int i = 0; i < OS::NSTATE; ++i) Co[i] = To[i];
        std::copy(eps, eps + 6, prev);
        continue;
      }

      // The tangent: the stress update's operator with FemoraX's psi, plus chi Ce / dT.
      const double psi = Tf[FX::STATE::PSI], dT = step.dT;
      for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) {
          double ce = i < 3 && j < 3 ? K + 2.0 * G * ((i == j ? 1.0 : 0.0) - 1.0 / 3.0) : (i == j ? G : 0.0);
          double want = ce;
          if (pf.loadStage == 1)
            want = i < 3 && j < 3 ? K + psi * ((i == j ? 1.0 : 0.0) - 1.0 / 3.0) : (i == j ? 0.5 * psi : 0.0);
          if (pf.loadStage != 0 && dT > 0.0) want += (ce * chi) * (1.0 / dT);
          EXPECT_NEAR(Df[i][j], want, 1e-14 * std::max(K + 2.0 * G, std::abs(want))) << at << " D" << i << j;
        }

      const bool os_failed = tro.branch > 0 && (tro.iterations == 50 || !(To[OS::STATE::KAPPA] >= 0.0) ||
                                                !std::isfinite(To[OS::STATE::PSI]));
      const bool inviscid_same = same(Tf[FX::STATE::KAPPA], To[OS::STATE::KAPPA]) &&
                                 same(Tf[FX::STATE::PSI], To[OS::STATE::PSI]) &&
                                 [&] {
                                   for (int i = 0; i < 12; ++i)
                                     if (!same(Tf[i], To[i])) return false;
                                   return true;
                                 }();
      if (pf.loadStage != 1) {
        ++bug1;
      } else if (tro.branch == 0) {
        EXPECT_TRUE(inviscid_same) << at;
        ++bug3;
      } else if (os_failed) {
        ++bug4;
      } else if (trf.iterations != tro.iterations || trf.bisection != -1) {
        EXPECT_GT(tro.res0, 1.0) << at;
        EXPECT_GE(tro.res, 2e-10) << at;
        ++bug5;
      } else {
        EXPECT_TRUE(inviscid_same) << at;
        if (chi > 0.0 && dT > 0.0) {
          ++bug1_viscous;
        } else {
          for (int i = 0; i < 6; ++i) {
            ++values;
            if (same(sf[i], r[c_sig + i])) ++bitwise;
            else ADD_FAILURE() << at << " sig" << i << ": " << sf[i] << " against OpenSees' " << r[c_sig + i];
          }
          values += 2;
          bitwise += same(Tf[FX::STATE::KAPPA], r[ref.column("kappa")]) + same(Tf[FX::STATE::PSI], r[ref.column("psi")]);
          ++same_steps;
        }
      }
      for (int i = 0; i < OS::NSTATE; ++i) Co[i] = To[i];
      std::copy(eps, eps + 6, prev);
      (void)ss;
    }
  }
  std::printf("[ J2Cyclic ] FemoraX steps from OpenSees' state: %ld steps OpenSees' bit for bit (%ld of %ld stress, kappa "
              "and psi values); %ld steps fail in FemoraX or start from OpenSees' NaN state; bug 1: %ld elastic or visco-elastic steps, %ld viscous elastoplastic steps (inviscid "
              "state OpenSees'); bug 3: %ld; bug 4: %ld; bug 5: %ld\n",
              same_steps, bitwise, values, after_failure, bug1, bug1_viscous, bug3, bug4, bug5);
  std::printf("[ J2Cyclic ] %ld steps start outside the bounding surface (OpenSees' state; up to ||s|| / R = %.4f): "
              "FemoraX starts them from the surface\n",
              projected, farthest);
  EXPECT_GT(projected, 0);
  EXPECT_EQ(bitwise, values);
  EXPECT_GT(same_steps, 1000);
  // Both of OpenSees' 2 x 2 solves are exercised, so both are verified bit for bit.
  std::printf("[ J2Cyclic ] OpenSees' local 2 x 2 solves along the paths: %ld by dgesv, %ld by its elimination\n", lapack,
              elimination);
  EXPECT_GT(lapack, 100);
  EXPECT_GT(elimination, 100);
}

// Bug 1 in OpenSees' output: the elastic stage's moduli. In the oedometric path's elastic
// consolidation (eps33 only) OpenSees gives sig11 / sig33 = (K - G/3) / (K + 2G/3) and
// sig33 / eps33 = K + 2G/3, where isotropic elasticity gives (K - 2G/3) / (K + 4G/3) and
// K + 4G/3; under shear (eps31 only) both give G. The FemoraX form gives the latter.
TEST(J2CyclicBoundingSurfaceReference, OpenSeesElasticStageHasHalfTheDeviatoricNormalStiffness) {
  int checked = 0;
  for (const auto& ref : all_files()) {
    if (path_of(ref) != "oedometric") continue;
    const double G = ref.param("G"), K = ref.param("K");
    const auto fx = replay<FX>(ref, false);
    const int c_sig = ref.column("sig0"), c_eps = ref.column("eps0");
    for (std::size_t k = 0; k < ref.rows.size(); ++k) {
      const auto& r = ref.rows[k];
      if (r[ref.column("stage")] != 0.0) break;
      const double e33 = r[c_eps + 2];
      EXPECT_NEAR(r[c_sig + 2] / e33, K + 2.0 * G / 3.0, 1e-12 * K) << ref.path;   // OpenSees
      EXPECT_NEAR(r[c_sig + 0] / e33, K - G / 3.0, 1e-12 * K) << ref.path;
      EXPECT_NEAR(fx[k].sig[2] / e33, K + 4.0 * G / 3.0, 1e-12 * K) << ref.path;  // FemoraX
      EXPECT_NEAR(fx[k].sig[0] / e33, K - 2.0 * G / 3.0, 1e-12 * K) << ref.path;
      // and OpenSees' initial tangent (the same m_Ce)
      if (k == 0 && r[ref.column("pre")] == 0.0) {
        EXPECT_NEAR(r[ref.column("D00")], K + 2.0 * G / 3.0, 1e-12 * K);
        EXPECT_NEAR(r[ref.column("D33")], G, 1e-12 * G);
      }
      ++checked;
    }
    const double nu = (3.0 * K - 2.0 * G) / (2.0 * (3.0 * K + G));
    std::printf("[ J2Cyclic ] %s: elastic K0 = sig11/sig33: OpenSees %.4f, isotropic elasticity nu/(1-nu) = %.4f\n",
                ref.header.at("case").c_str(), (K - G / 3.0) / (K + 2.0 * G / 3.0), nu / (1.0 - nu));
  }
  EXPECT_EQ(checked, 4 * 8);
}

// Bug 3 in OpenSees' output: a step whose deviatoric strain increment is below 1e-10 returns
// before the total stress is updated, so getStress returns the previous trial's stress.
// - Isotropic compression from rest (every increment purely volumetric): OpenSees' stress stays 0.
// - After a discarded trial whose increment is not tiny, OpenSees returns the discarded trial's
//   stress: the result depends on the Newton iterates.
// The FemoraX form returns the stress of the strain given (K tr(eps) on the isotropic path).
TEST(J2CyclicBoundingSurfaceReference, OpenSeesReturnsAStaleStressAfterATinyDeviatoricIncrement) {
  int stale_zero = 0, stale_discarded = 0;
  for (const auto& ref : all_files()) {
    const std::string path = path_of(ref);
    if (path != "isotropic" && path != "tiny_increments") continue;
    const auto fx = replay<FX>(ref, false);
    const double K = ref.param("K");
    const int c_sig = ref.column("sig0"), c_psig = ref.column("psig0"), c_eps = ref.column("eps0");
    for (std::size_t k = 0; k < ref.rows.size(); ++k) {
      const auto& r = ref.rows[k];
      if (path == "isotropic" && k < 8) {
        for (int i = 0; i < 6; ++i) EXPECT_EQ(r[c_sig + i], 0.0) << ref.path << " step " << k;  // OpenSees
        const double p_fx = fx[k].sig[0];
        EXPECT_NEAR(p_fx, K * (r[c_eps] + r[c_eps + 1] + r[c_eps + 2]), 1e-12 * std::abs(p_fx));  // FemoraX
        ++stale_zero;
      }
      if (path == "tiny_increments" && k >= 8 && r[ref.column("pre")] != 0.0) {
        for (int i = 0; i < 6; ++i) EXPECT_EQ(r[c_sig + i], r[c_psig + i]) << ref.path << " step " << k;
        EXPECT_NE(fx[k].sig[0], r[c_sig]);
        ++stale_discarded;
      }
    }
  }
  EXPECT_EQ(stale_zero, 4 * 8);
  EXPECT_GE(stale_discarded, 4);
}

// Bug 4 in OpenSees' output: where OpenSees' local Newton fails (50 iterations: zero stress,
// kappa and psi at the last iterate) or ends at kappa < 0 (psi clamped to ~0), the FemoraX form
// solves the same equations for kappa > 0: its image point s + kappa (s - s0) lies on the
// bounding surface and 0 < psi <= 2G. A step that starts on or outside the bounding surface (no
// such root; outside, it starts from the stress scaled back onto it) and loads on keeps its stress
// at the strength: kappa -> 0, psi = 0. No step fails.
TEST(J2CyclicBoundingSurfaceReference, WhereOpenSeesLocalNewtonFails) {
  int failures = 0, solved = 0, outside = 0;
  for (const auto& ref : all_files()) {
    const auto fx = replay<FX>(ref, false);
    const double R = std::sqrt(8.0 / 3.0) * ref.param("su"), G = ref.param("G");
    for (std::size_t k = 0; k < ref.rows.size(); ++k) {
      if (!opensees_failed(ref, ref.rows[k])) continue;
      ++failures;
      const auto& st = fx[k].state;
      ASSERT_TRUE(std::isfinite(fx[k].sig[0])) << ref.path << " step " << k;
      const double kappa = st[FX::STATE::KAPPA], psi = st[FX::STATE::PSI];
      EXPECT_GT(kappa, 0.0);
      const double sn = k > 0 ? dev_stress_norm(&fx[k - 1].state[FX::STATE::STRESS]) / R : 0.0;  // the step's start
      if (sn > 1.0 + FX::ON_SURFACE) {
        ++outside;
        std::printf("[ J2Cyclic ] %s step %zu: OpenSees' Newton failed; the step starts outside the bounding "
                    "surface (||s|| / R = %.4f): FemoraX ends at ||s|| / R - 1 = %.1e, psi / 2G %.3g\n",
                    ref.path.c_str(), k, sn, dev_stress_norm(&st[FX::STATE::STRESS]) / R - 1.0, psi / (2.0 * G));
      } else {
        ++solved;
      }
      if (sn > 1.0 - FX::ON_SURFACE) EXPECT_GE(psi, 0.0);  // from the surface: the strength is held
      else EXPECT_GT(psi, 0.0);
      EXPECT_LE(psi, 2.0 * G);
      double sbar[6];
      for (int i = 0; i < 6; ++i)
        sbar[i] = st[FX::STATE::STRESS + i] + kappa * (st[FX::STATE::STRESS + i] - st[FX::STATE::SIGMA0 + i]);
      EXPECT_NEAR(dev_stress_norm(sbar) / R, 1.0, 1e-10) << ref.path << " step " << k;
    }
  }
  std::printf("[ J2Cyclic ] OpenSees' local Newton failed or ended at kappa < 0 in %d steps: FemoraX solved %d, "
              "%d start outside the bounding surface\n",
              failures, solved, outside);
  EXPECT_GT(solved, 0);
}

}  // namespace
