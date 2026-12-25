// PressureDependMultiYield02 (3D) against OpenSees along the strain paths of
// tests/reference/drivers/pdmy02_material.cpp (data in tests/reference/data/nd/
// PressureDependMultiYield02): the same calls in the same order (stage switches, discarded
// trials, commits), stress and tangent compared at every step, the state read through strided
// views with stride 3 (the other points' slots NaN, so a read outside the point shows).
//
// The reference is OpenSees' run with one trial per commit (columns sig, D). FemoraX replays
// the path with the discarded trials of the driver's second run, which do not change its
// results (update is a function of the committed state), so it must give the first run's values.
// Material tests' default tolerance, relative 1e-14 of the file's largest value; the port keeps
// OpenSees' operation order, so the test also reports how many values match bit for bit.
//
// One deliberate difference (docs/deviations.md, "PressureDependMultiYield02"): at a
// plastic-stage step that stays elastic, OpenSees' tangent takes its moduli from
// updatedTrialStress, the stress at the start of the last sub-increment of an earlier update
// (or a zero stress in a new material); FemoraX takes them from the stress at the start of the
// step. There the test checks that both are isotropic elastic tangents that differ by their
// modulus factor only, and that FemoraX's factor is that of its committed stress.
//
// Also: the predictor/corrector split gives the bits of update at every step, and the surface
// bucket (NS = 40 or 100) changes nothing; OpenSees' second run (with discarded trials) differs
// from the first where the Hv terms read its stale trial stress, and FemoraX equals the first.

#include "physics/materials/pressure_depend_multi_yield02.hpp"
#include "reference_data.hpp"

#if __has_include(<features.h>)
#include <features.h>  // __GLIBC_MINOR__
#endif
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace femorax::test;
constexpr int N = 6;
constexpr int kStride = 3;  // the point's values kStride apart, at offset 1
// As for PressureDependMultiYield (test_pdmy_reference.cpp): other compilers' and C runtimes'
// pow and exp differ from glibc's in the last bits (docs/deviations.md, "Tolerances of other
// compilers and GPUs").
#if defined(_MSC_VER)
constexpr double kRelTol = 3e-12;
#elif defined(__INTEL_LLVM_COMPILER) || (defined(__GLIBC__) && __GLIBC__ == 2 && __GLIBC_MINOR__ < 34)
constexpr double kRelTol = 1e-13;
#else
constexpr double kRelTol = 1e-14;
#endif

const std::string kDir = "nd/PressureDependMultiYield02";

template <int NS>
typename femorax::PressureDependMultiYield02<NS>::Params params_of(const ReferenceFile& ref,
                                                                   std::vector<double>& pairs) {
  using M = femorax::PressureDependMultiYield02<NS>;
  pairs = ref.values("pairs");
  typename M::Input in{};
  in.rho = ref.param("rho");
  in.refShearModul = ref.param("refShearModul");
  in.refBulkModul = ref.param("refBulkModul");
  in.frictionAng = ref.param("frictionAng");
  in.peakShearStra = ref.param("peakShearStra");
  in.refPress = ref.param("refPress");
  in.pressDependCoe = ref.param("pressDependCoe");
  in.phaseTransformAng = ref.param("PTAng");
  in.contractionParam1 = ref.param("contrac1");
  in.contractionParam3 = ref.param("contrac3");
  in.dilationParam1 = ref.param("dilat1");
  in.dilationParam3 = ref.param("dilat3");
  in.numberOfYieldSurf = static_cast<int>(ref.param("noYieldSurf"));
  in.gredu = pairs.empty() ? nullptr : pairs.data();
  in.contractionParam2 = ref.param("contrac2");
  in.dilationParam2 = ref.param("dilat2");
  in.liquefactionParam1 = ref.param("liquefac1");
  in.liquefactionParam2 = ref.param("liquefac2");
  in.e = ref.param("e");
  in.volLimit1 = ref.param("cs1");
  in.volLimit2 = ref.param("cs2");
  in.volLimit3 = ref.param("cs3");
  in.atm = ref.param("pa");
  in.cohesi = ref.param("c");
  in.hv = ref.param("hv");
  in.pv = ref.param("pv");
  typename M::Params p{};
  EXPECT_EQ(M::setup(in, p), M::Ok) << ref.path;
  return p;
}

struct Step {
  std::array<double, N> sig;
  std::array<double, N * N> D;
  bool elastic_exit;  // a plastic-stage step that stays elastic
  double factor;      // there: getModulusFactor of the stress at the start of the step
};

// Strided state of one point inside a buffer of kStride points' worth of NaN.
struct Buffer {
  std::vector<double> v;
  explicit Buffer(int nstate) : v(static_cast<std::size_t>(nstate) * kStride, std::numeric_limits<double>::quiet_NaN()) {}
  femorax::Strided<double> at() { return {v.data() + 1, kStride}; }
};

// Replays one file with discarded trials; returns every step's stress, tangent and kind.
template <int NS>
std::vector<Step> replay(const ReferenceFile& ref, bool split) {
  using M = femorax::PressureDependMultiYield02<NS>;
  std::vector<double> pairs;
  auto p = params_of<NS>(ref, pairs);
  Buffer bc(M::NSTATE), bt(M::NSTATE);
  M::initial_state(p, bc.at());
  M::initial_state(p, bt.at());
  std::vector<double> scratch(M::NSTATE);
  const int c_stage = ref.column("stage"), c_pre = ref.column("pre"), c_eps = ref.column("eps0");
  std::vector<Step> out;
  std::array<double, N> prev{};
  for (const auto& row : ref.rows) {
    p.loadStage = static_cast<int>(row[c_stage]);
    const femorax::Strided<const double> c = bc.at();
    const femorax::Strided<double> t = bt.at();
    Step s{};
    double sig[N], D[N][N];
    auto step = [&](const double* eps) {
      if (split) {
        if (M::predict(femorax::SerialInner{}, p, c, t, eps, sig, D))
          M::correct(femorax::SerialInner{}, p, c, t, eps, sig, D);
      } else {
        M::update(p, c, t, eps, sig, D);
      }
    };
    if (row[c_pre] != 0.0) {  // the discarded trial of the driver's second run: no commit
      double pre[N];
      for (int i = 0; i < N; ++i) pre[i] = prev[i] + 3.0 * (row[c_eps + i] - prev[i]);
      step(pre);
    }
    const double* eps = &row[c_eps];
    double s2[N], D2[N][N];
    s.elastic_exit = p.loadStage == 1 &&
                     !M::predict(femorax::SerialInner{}, p, c, femorax::Strided<double>{scratch.data(), 1}, eps, s2, D2);
    step(eps);
    for (int i = 0; i < N; ++i) s.sig[i] = sig[i];
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) s.D[i * N + j] = D[i][j];
    if (s.elastic_exit) {
      // The stress at the start of the step: the committed one (elast2Plast, on the first
      // plastic-stage update, keeps its volume except in tension, where it sets it to 0).
      double vol = c[M::STATE::STRESS + femorax::soil::T2::VOL];
      if (c[M::STATE::E2P] == 0.0 && vol > 0.) vol = 0.;
      s.factor = std::pow((vol - p.residualPress) / (p.refPressure - p.residualPress), p.pressDependCoeff);
      if (s.factor < 1.e-10) s.factor = 1.e-10;
    }
    out.push_back(s);
    std::swap(bc.v, bt.v);  // commit
    for (int i = 0; i < N; ++i) prev[i] = row[c_eps + i];
  }
  return out;
}

struct Stats {
  long values = 0, bitwise = 0;
  double max_rel = 0.0;
  void add(double got, double want, double scale) {
    ++values;
    if (std::memcmp(&got, &want, sizeof got) == 0) ++bitwise;
    max_rel = std::max(max_rel, std::abs(got - want) / scale);
  }
};

// An isotropic elastic tangent: zero coupling between normal and shear components, the three
// shear entries equal, D00 - D01 = 2 D33; returns D33 (the shear modulus).
double isotropic_shear_modulus(const double* D, const std::string& what) {
  const double G = D[3 * N + 3], scale = std::abs(D[0]);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) {
      if (i < 3 && j < 3) continue;
      const double want = i == j ? G : 0.0;
      EXPECT_LE(std::abs(D[i * N + j] - want), 1e-14 * scale) << what << " D" << i << j;
    }
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      if (i != j) {
        EXPECT_LE(std::abs(D[i * N + i] - D[i * N + j] - 2.0 * G), 1e-12 * scale) << what;
      }
  return G;
}

TEST(PressureDependMultiYield02Reference, MatchesOpenSeesAlongStrainPaths) {
  const auto files = reference_files(kDir, "PressureDependMultiYield02_");
  ASSERT_EQ(files.size(), 24u) << "regenerate with tests/reference/drivers/pdmy02_material.cpp";
  Stats all_sig, all_D;
  long elastic_steps = 0, stale_steps = 0;
  double stale_min = 1e300, stale_max = 0.0;
  for (const auto& path : files) {
    const auto ref = read_reference(path);
    SCOPED_TRACE(path.filename().string());
    ASSERT_EQ(ref.header.at("opensees_commit"), opensees_pinned_commit);
    const bool big = ref.param("noYieldSurf") > 20;
    const auto steps = big ? replay<40>(ref, false) : replay<20>(ref, false);
    ASSERT_EQ(steps.size(), ref.rows.size());
    const int c_sig = ref.column("sig0"), c_D = ref.column("D00");
    double sig_scale = 0.0, D_scale = 0.0;
    for (const auto& row : ref.rows) {
      sig_scale = std::max(sig_scale, max_abs(&row[c_sig], N));
      D_scale = std::max(D_scale, max_abs(&row[c_D], N * N));
    }
    Stats sig, D;
    for (std::size_t k = 0; k < steps.size(); ++k) {
      const auto& row = ref.rows[k];
      const auto& s = steps[k];
      for (int i = 0; i < N; ++i) {
        sig.add(s.sig[i], row[c_sig + i], sig_scale);
        all_sig.add(s.sig[i], row[c_sig + i], sig_scale);
      }
      if (!s.elastic_exit) {
        for (int i = 0; i < N * N; ++i) {
          D.add(s.D[i], row[c_D + i], D_scale);
          all_D.add(s.D[i], row[c_D + i], D_scale);
        }
        continue;
      }
      // The deliberate difference: both tangents isotropic, FemoraX's with the factor of the
      // stress at the start of the step, OpenSees' with that of updatedTrialStress.
      ++elastic_steps;
      const std::string at = "step " + std::to_string(k);
      const double g_fx = isotropic_shear_modulus(s.D.data(), "FemoraX " + at);
      const double g_os = isotropic_shear_modulus(&row[c_D], "OpenSees " + at);
      EXPECT_EQ(g_fx, s.factor * ref.param("refShearModul")) << at;
      if (g_os != g_fx) {
        ++stale_steps;
        stale_min = std::min(stale_min, g_os / g_fx);
        stale_max = std::max(stale_max, g_os / g_fx);
      }
    }
    EXPECT_LE(sig.max_rel, kRelTol);
    EXPECT_LE(D.max_rel, kRelTol);
    std::printf("[ %-62s stress %ld/%ld bitwise (%.1e), tangent %ld/%ld (%.1e) ]\n",
                path.filename().string().c_str(), sig.bitwise, sig.values, sig.max_rel, D.bitwise, D.values,
                D.max_rel);
  }
  std::printf("[ all: stress %ld/%ld bit for bit, max %.2e; tangent %ld/%ld bit for bit, max %.2e ]\n",
              all_sig.bitwise, all_sig.values, all_sig.max_rel, all_D.bitwise, all_D.values, all_D.max_rel);
  std::printf("[ plastic-stage steps that stay elastic: %ld; OpenSees' tangent differs at %ld, its shear modulus "
              "%.4f to %.4f times FemoraX's ]\n",
              elastic_steps, stale_steps, stale_min, stale_max);
  EXPECT_GT(elastic_steps, 0);
}

// The isotropic consolidation, then the switch: four isotropic compression steps in the
// plastic stage stay elastic, and OpenSees' tangent there is the elastic tangent at the
// factor of a zero stress, its new material's updatedTrialStress: (rp / (pref + rp))^n, about
// 4 % of the reference moduli for the 30 % sand, against the 0.995 of the actual
// confinement. FemoraX's tangent is the derivative of its stress (test_pdmy02.cpp).
TEST(PressureDependMultiYield02Reference, OpenSeesTangentAfterTheSwitchReadsAZeroStress) {
  const auto files = reference_files(kDir, "PressureDependMultiYield02_dr30_isotropic_switch");
  ASSERT_EQ(files.size(), 1u);
  const auto ref = read_reference(files[0]);
  using M = femorax::PressureDependMultiYield02<20>;
  std::vector<double> pairs;
  const auto p = params_of<20>(ref, pairs);
  const auto steps = replay<20>(ref, false);
  const int c_D = ref.column("D00"), c_stage = ref.column("stage");
  const double G = p.refShearModulus;
  const double zero_factor = std::pow((0. - p.residualPress) / (p.refPressure - p.residualPress), p.pressDependCoeff);
  int n = 0;
  for (std::size_t k = 0; k < steps.size() && k < 9; ++k) {
    if (ref.rows[k][c_stage] != 1.0) continue;
    ASSERT_TRUE(steps[k].elastic_exit) << k;
    ++n;
    EXPECT_EQ(ref.rows[k][c_D + 3 * N + 3], zero_factor * G) << k;  // OpenSees: bit for bit
    EXPECT_GT(steps[k].factor, 0.99);
    EXPECT_EQ(steps[k].D[3 * N + 3], steps[k].factor * G) << k;
    std::printf("[ step %zu: OpenSees' shear modulus %.6g G, FemoraX's %.6g G ]\n", k, zero_factor,
                steps[k].factor);
  }
  EXPECT_EQ(n, 4);
  (void)sizeof(M);
}

// The predictor/corrector split gives update's bits, and larger surface buckets change nothing.
TEST(PressureDependMultiYield02Reference, PredictorCorrectorSplitAndBucketChangeNoBits) {
  const auto files = reference_files(kDir, "PressureDependMultiYield02_");
  ASSERT_FALSE(files.empty());
  for (const auto& path : files) {
    const auto ref = read_reference(path);
    SCOPED_TRACE(path.filename().string());
    const bool big = ref.param("noYieldSurf") > 20;
    const auto a = big ? replay<40>(ref, false) : replay<20>(ref, false);
    const auto b = big ? replay<40>(ref, true) : replay<20>(ref, true);
    const auto c = replay<100>(ref, false);
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t k = 0; k < a.size(); ++k) {
      ASSERT_EQ(std::memcmp(a[k].sig.data(), b[k].sig.data(), sizeof(double) * N), 0) << k;
      ASSERT_EQ(std::memcmp(a[k].D.data(), b[k].D.data(), sizeof(double) * N * N), 0) << k;
      ASSERT_EQ(std::memcmp(a[k].sig.data(), c[k].sig.data(), sizeof(double) * N), 0) << k;
      ASSERT_EQ(std::memcmp(a[k].D.data(), c[k].D.data(), sizeof(double) * N * N), 0) << k;
    }
  }
}

// OpenSees' second run, with discarded trials, against its first: the stress changes only for
// the material with Hv (setTrialStress reads the stale trial stress of the discarded trial), the
// tangent also without Hv (getTangent reads the discarded trial's updatedTrialStress at steps
// that stay elastic); FemoraX, replaying the discarded trials, gives the first run's values.
TEST(PressureDependMultiYield02Reference, OpenSeesDependsOnDiscardedTrialsWithHv) {
  const auto files = reference_files(kDir, "PressureDependMultiYield02_");
  ASSERT_FALSE(files.empty());
  int changed_files = 0, tangent_steps = 0;
  double largest = 0.0;
  for (const auto& path : files) {
    const auto ref = read_reference(path);
    const int c_sig = ref.column("sig0"), c_dsig = ref.column("dsig0");
    const int c_D33 = ref.column("D33"), c_dD33 = ref.column("dD33");
    if (ref.param("hv") == 0.0)
      for (const auto& row : ref.rows) tangent_steps += row[c_D33] != row[c_dD33];
    double scale = 0.0, diff = 0.0;
    for (const auto& row : ref.rows) {
      scale = std::max(scale, max_abs(&row[c_sig], N));
      for (int i = 0; i < N; ++i) diff = std::max(diff, std::abs(row[c_dsig + i] - row[c_sig + i]));
    }
    if (ref.param("hv") == 0.0) {
      EXPECT_EQ(diff, 0.0) << path.filename().string();
    } else if (diff > 0.0) {
      ++changed_files;
      largest = std::max(largest, diff / scale);
    }
  }
  EXPECT_GT(changed_files, 0);
  EXPECT_GT(tangent_steps, 0);
  std::printf("[ OpenSees with discarded trials: %d files with Hv change, by up to %.2e of the peak stress; "
              "without Hv the stress is the same and the tangent (D33) changes at %d steps ]\n",
              changed_files, largest, tangent_steps);
}

}  // namespace
