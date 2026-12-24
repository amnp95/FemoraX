// PressureDependMultiYield03 (3D) against OpenSees along the strain paths of
// tests/reference/drivers/pdmy03_material.cpp (data in tests/reference/data/nd/
// PressureDependMultiYield03): the same calls in the same order (stage switches, discarded
// trials, commits), stress and tangent compared at every step, through state views with a
// stride of 3 (the other values of the buffers are NaN, so a read outside the point's own
// values would show).
//
// Three replays:
// - "OpenSees": OpenSees' getTangent (Params::tangentFromUpdated = 1), OpenSees' contraction
//   factor (Params::cFactorAllShears = 1: tau12 in the shear ratio) and OpenSees' two
//   members that are neither committed nor reverted (damage, updatedTrialStress): after a
//   discarded trial their trial values are copied into the committed buffer, which is what
//   OpenSees' instance carries into the next call. Every stress and tangent agrees with
//   OpenSees bit for bit (the test's tolerance is the material tests' relative 1e-14 for
//   other math libraries; it reports how many values match bit for bit).
// - "FemoraX": the port as the solver runs it (the tangent of the elastic path from the
//   committed stress; damage and updatedTrialStress committed with the state; the contraction
//   factor from the horizontal-plane shears tau23 and tau13). With OpenSees' contraction factor
//   (cFactorAllShears = 1) it is compared with the third replay; its own factor's effect is
//   reported (FemoraXDiffersOnlyByItsFixes).
// - "FemoraX, damage carried": FemoraX with OpenSees' contraction factor and the discarded
//   trials' damage carried over as OpenSees does. Its stress equals OpenSees' bit for bit
//   everywhere, so the stress of FemoraX with OpenSees' factor differs from OpenSees' only
//   through the damage a discarded trial leaves; its tangent equals OpenSees' except after the
//   elastic path, where it is the elastic tangent at the committed confinement.
//
// Also: the predictor/corrector split gives the bits of update at every step, and the surface
// bucket (NS = 20 or 40) changes nothing.

#include "physics/materials/pressure_depend_multi_yield03.hpp"
#include "reference_data.hpp"

#if __has_include(<features.h>)
#include <features.h>  // __GLIBC_MINOR__
#endif
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace femorax::test;
constexpr int N = 6;
// As test_pdmy_reference.cpp: other math libraries (Intel's, an older glibc, Windows' UCRT)
// round pow and exp differently in the last bit (docs/deviations.md, "Tolerances of other
// compilers and GPUs").
#if defined(_MSC_VER)
constexpr double kRelTol = 3e-12;
#elif defined(__INTEL_LLVM_COMPILER) || (defined(__GLIBC__) && __GLIBC__ == 2 && __GLIBC_MINOR__ < 34)
constexpr double kRelTol = 1e-13;
#else
constexpr double kRelTol = 1e-14;
#endif
constexpr int kStride = 3;  // state views: value k of the point at base[1 + 3 k]

template <int NS>
using Mat = femorax::PressureDependMultiYield03<NS>;

std::vector<std::filesystem::path> files() {
  return reference_files("nd/PressureDependMultiYield03", "PressureDependMultiYield03_");
}

template <int NS>
typename Mat<NS>::Params params_of(const ReferenceFile& ref, std::vector<double>& pairs) {
  using M = Mat<NS>;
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
  in.mType = static_cast<int>(ref.param("mType"));
  in.ca = ref.param("ca");
  in.cb = ref.param("cb");
  in.cc = ref.param("cc");
  in.cd = ref.param("cd");
  in.ce = ref.param("ce");
  in.da = ref.param("da");
  in.db = ref.param("db");
  in.dc = ref.param("dc");
  const int surf = static_cast<int>(ref.param("noYieldSurf"));
  in.numberOfYieldSurf = surf < 0 ? -surf : surf;  // the Tcl form: negative with pairs
  in.gredu = pairs.empty() ? nullptr : pairs.data();
  in.liquefactionParam1 = ref.param("liquefac1");
  in.liquefactionParam2 = ref.param("liquefac2");
  in.atm = ref.param("pa");
  in.cohesi = ref.param("c");
  typename M::Params p{};
  EXPECT_EQ(M::setup(in, p), M::Ok);
  return p;
}

enum class Mode { OpenSees, FemoraX, FemoraXDamageCarried };

struct Replayed {
  std::vector<std::vector<double>> out;  // per step: sig (6), D (36)
  std::vector<double> committed_volume;  // per step: the committed stress's volume before it
  std::vector<int> active;               // per step: the trial active surface after it
};

// A buffer of NSTATE values seen through a stride of kStride, the other slots NaN.
struct Buffer {
  std::vector<double> v;
  explicit Buffer(int n) : v(static_cast<std::size_t>(n) * kStride + 1, std::numeric_limits<double>::quiet_NaN()) {}
  double& operator[](int k) { return v[1 + static_cast<std::size_t>(k) * kStride]; }
  femorax::Strided<const double> c() const { return {v.data() + 1, kStride}; }
  femorax::Strided<double> t() { return {v.data() + 1, kStride}; }
};

template <int NS>
Replayed replay(const ReferenceFile& ref, Mode mode, bool split, bool opensees_c = false) {
  using M = Mat<NS>;
  std::vector<double> pairs;
  auto p = params_of<NS>(ref, pairs);
  p.tangentFromUpdated = mode == Mode::OpenSees ? 1 : 0;
  p.cFactorAllShears = mode != Mode::FemoraX || opensees_c ? 1 : 0;
  Buffer C(M::NSTATE), T(M::NSTATE);
  M::initial_state(p, C.t());
  M::initial_state(p, T.t());
  const int c_stage = ref.column("stage"), c_pre = ref.column("pre"), c_pre0 = ref.column("pre0"),
            c_eps = ref.column("eps0");
  Replayed r;
  for (const auto& row : ref.rows) {
    p.loadStage = static_cast<int>(row[c_stage]);
    double sig[N], D[N][N];
    auto step = [&](const double* eps) {
      if (split) {
        if (M::predict(femorax::SerialInner{}, p, C.c(), T.t(), eps, sig, D))
          M::correct(femorax::SerialInner{}, p, C.c(), T.t(), eps, sig, D);
      } else {
        M::update(p, C.c(), T.t(), eps, sig, D);
      }
    };
    if (row[c_pre] != 0.0) {  // the discarded trial: no commit
      step(&row[c_pre0]);
      if (mode != Mode::FemoraX) C[M::STATE::DAMAGE] = T[M::STATE::DAMAGE];  // what OpenSees' instance keeps
      if (mode == Mode::OpenSees) C[M::STATE::UPDATEDVOL] = T[M::STATE::UPDATEDVOL];
    }
    r.committed_volume.push_back(C[M::STATE::STRESS + femorax::soil::T2::VOL]);
    step(&row[c_eps]);
    std::vector<double> v(sig, sig + N);
    v.insert(v.end(), &D[0][0], &D[0][0] + N * N);
    r.out.push_back(std::move(v));
    r.active.push_back(static_cast<int>(T[M::STATE::ACTIVE]));
    std::swap(C, T);  // commitState
  }
  return r;
}

struct Scales {
  double sig = 0, D = 0;
};
Scales scales_of(const ReferenceFile& ref) {
  const int c_sig = ref.column("sig0");
  Scales s;
  for (const auto& row : ref.rows) {
    s.sig = std::max(s.sig, max_abs(&row[c_sig], N));
    s.D = std::max(s.D, max_abs(&row[c_sig + N], N * N));
  }
  return s;
}

TEST(PressureDependMultiYield03Reference, MatchesOpenSeesAlongStrainPaths) {
  const auto fs = files();
  ASSERT_GE(fs.size(), 20u) << "reference data missing in " << reference_data_dir()
                            << "; see tests/reference/README.md";
  long values = 0, bitwise = 0, files_bitwise = 0, steps = 0;
  double worst = 0.0;
  for (const auto& path : fs) {
    SCOPED_TRACE(path.filename().string());
    const ReferenceFile ref = read_reference(path);
    ASSERT_EQ(ref.header.at("opensees_commit"), opensees_pinned_commit);
    const auto got = replay<20>(ref, Mode::OpenSees, false).out;
    const int c_sig = ref.column("sig0");
    const Scales sc = scales_of(ref);
    long fv = 0, fb = 0;
    int first = -1;
    double fmax = 0.0;
    for (std::size_t k = 0; k < ref.rows.size(); ++k) {
      const double* want = &ref.rows[k][c_sig];
      for (int i = 0; i < N + N * N; ++i) {
        const double err = std::abs(got[k][i] - want[i]) / (i < N ? sc.sig : sc.D);
        fmax = std::max(fmax, err);
        EXPECT_LE(err, kRelTol) << "step " << k << (i < N ? " sig" : " D") << (i < N ? i : i - N);
        const bool same = got[k][i] == want[i];
        fb += same;
        ++fv;
        if (!same && first < 0) first = static_cast<int>(k);
      }
    }
    steps += static_cast<long>(ref.rows.size());
    values += fv;
    bitwise += fb;
    files_bitwise += fb == fv;
    worst = std::max(worst, fmax);
    if (fb != fv)
      std::printf("  %-66s %6ld/%6ld bit-identical, first difference at step %d, max %.2e\n",
                  path.filename().string().c_str(), fb, fv, first, fmax);
  }
  std::printf("PressureDependMultiYield03: %ld steps, %ld of %ld values bit-identical to OpenSees (%ld of %zu files "
              "entirely), largest difference %.2e of the file's largest value\n",
              steps, bitwise, values, files_bitwise, fs.size(), worst);
}

// The port as the solver runs it differs from OpenSees in three ways only: the damage of
// discarded trials (the stress), the elastic path's tangent, and the contraction factor's
// shear ratio (the stress, where tau12 is not zero; cd = ce = 0 makes it no difference).
TEST(PressureDependMultiYield03Reference, FemoraXDiffersOnlyByItsFixes) {
  const auto fs = files();
  ASSERT_GE(fs.size(), 20u);
  long stale = 0, plastic_steps = 0, damage_files = 0, c_files = 0;
  double stale_worst = 1.0, damage_worst = 0.0, c_worst = 0.0;
  for (const auto& path : fs) {
    SCOPED_TRACE(path.filename().string());
    const ReferenceFile ref = read_reference(path);
    const auto os = replay<20>(ref, Mode::OpenSees, false);
    const auto fx = replay<20>(ref, Mode::FemoraX, false, true);  // with OpenSees' contraction factor
    const auto fc = replay<20>(ref, Mode::FemoraXDamageCarried, false);
    const auto own = replay<20>(ref, Mode::FemoraX, false);  // with its own
    std::vector<double> pairs;
    const auto p = params_of<20>(ref, pairs);
    const int c_stage = ref.column("stage");
    const Scales sc = scales_of(ref);
    double sig_max = 0.0;
    for (std::size_t k = 0; k < ref.rows.size(); ++k) {
      for (int i = 0; i < N; ++i) {
        ASSERT_EQ(fc.out[k][i], os.out[k][i]) << "step " << k << " sig" << i;
        sig_max = std::max(sig_max, std::abs(fx.out[k][i] - os.out[k][i]) / sc.sig);
      }
      if (ref.header.at("pre_every") == "0") {  // nothing to carry: FemoraX is fc
        ASSERT_EQ(fx.out[k], fc.out[k]) << "step " << k;
      }
      if (ref.rows[k][c_stage] == 1.0) ++plastic_steps;
      bool same_D = true;
      for (int i = N; i < N + N * N; ++i) same_D = same_D && fc.out[k][i] == os.out[k][i];
      if (same_D) continue;
      // Where they differ: no active surface after the step (the elastic path), and the
      // FemoraX tangent is the elastic tangent at the committed stress.
      ++stale;
      ASSERT_EQ(fc.active[k], 0) << "step " << k;
      double conHeig = fc.committed_volume[k] - p.residualPress;
      double f = std::pow(conHeig / (p.refPressure - p.residualPress), p.pressDependCoeff);
      if (f < 1e-10) f = 1e-10;
      const double G = f * p.refShearModulus, K = f * p.refBulkModulus;
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
          double want = 0.0;
          if (i == j) want += G;
          if (i < 3 && j < 3 && i == j) want += G;
          if (i < 3 && j < 3) want += (K - 2. * G / 3.);
          EXPECT_NEAR(fc.out[k][N + 6 * i + j], want, 1e-14 * sc.D) << "step " << k << " D" << i << j;
        }
      stale_worst = std::min(stale_worst, os.out[k][N + 21] / fc.out[k][N + 21]);
    }
    double c_max = 0.0;  // the contraction factor's effect: FemoraX against FemoraX with OpenSees' factor
    for (std::size_t k = 0; k < ref.rows.size(); ++k)
      for (int i = 0; i < N; ++i) c_max = std::max(c_max, std::abs(own.out[k][i] - fx.out[k][i]) / sc.sig);
    if (ref.param("cd") == 0.0 && ref.param("ce") == 0.0) {
      EXPECT_EQ(own.out, fx.out);  // C = 1 either way
    }
    if (c_max > 0.0) {
      ++c_files;
      c_worst = std::max(c_worst, c_max);
      std::printf("  %-66s the contraction factor without tau12 changes the stress by %.2e of its largest value\n",
                  path.filename().string().c_str(), c_max);
    }
    if (sig_max > 0.0) {
      ++damage_files;
      damage_worst = std::max(damage_worst, sig_max);
      std::printf("  %-66s FemoraX's stress differs from OpenSees' by %.2e of its largest value (the damage of "
                  "discarded trials)\n",
                  path.filename().string().c_str(), sig_max);
    }
  }
  std::printf("PressureDependMultiYield03, FemoraX against OpenSees: the tangent differs at %ld of %ld plastic-stage "
              "steps (OpenSees' stale elastic moduli; its shear modulus down to %.3f of the committed one); the stress "
              "differs in %ld of %zu files, by up to %.2e of the file's largest value\n",
              stale, plastic_steps, stale_worst, damage_files, fs.size(), damage_worst);
  std::printf("PressureDependMultiYield03, FemoraX's contraction factor (no tau12): the stress differs in %ld of %zu "
              "files, by up to %.2e of the file's largest value\n",
              c_files, fs.size(), c_worst);
}

TEST(PressureDependMultiYield03Reference, PredictorCorrectorSplitAndBucketChangeNoBits) {
  const auto fs = files();
  ASSERT_GE(fs.size(), 20u);
  for (const auto& path : fs) {
    SCOPED_TRACE(path.filename().string());
    const ReferenceFile ref = read_reference(path);
    for (Mode mode : {Mode::OpenSees, Mode::FemoraX, Mode::FemoraXDamageCarried}) {
      const auto whole = replay<20>(ref, mode, false).out;
      EXPECT_EQ(replay<20>(ref, mode, true).out, whole);
      EXPECT_EQ(replay<40>(ref, mode, false).out, whole);
    }
  }
}

}  // namespace
