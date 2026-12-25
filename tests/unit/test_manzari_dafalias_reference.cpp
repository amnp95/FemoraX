// ManzariDafalias (3D) against OpenSees along the strain paths of
// tests/reference/drivers/manzari_dafalias_material.cpp (data in
// tests/reference/data/nd/manzari_dafalias): the same calls in the same order (stage switches,
// discarded trials, commits); the stress, the tangent, the back-stress ratio alpha and the
// fabric tensor compared at every step. Material tests' default tolerance, relative 1e-14 of
// the file's largest value of each quantity (docs/deviations.md); the port keeps OpenSees'
// operation order, so the test also counts the values that match bit for bit and reports the
// first step of a file that does not.
//
// The state is read and written through strided views with a stride of 3 (the committed and
// trial buffers of three points interleaved, the replayed point in the middle), and the
// predictor / corrector split gives update's bits at every step.
//
// The comparison runs with OpenSees' alpha in elastic sub-steps (ManzariDafaliasInput::
// unloadingAlpha 0); FemoraX's default (the fixed bug) is compared in the second test: OpenSees'
// bits on every path that does not take that branch.

#include "physics/materials/manzari_dafalias.hpp"
#include "reference_data.hpp"

#if __has_include(<features.h>)
#include <features.h>  // __GLIBC_MINOR__
#endif
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace femorax::test;
using M = femorax::ManzariDafalias;
constexpr int N = 6;
// Other math libraries round pow and exp differently in the last bits (as for
// PressureDependMultiYield: docs/deviations.md, "Tolerances of other compilers and GPUs").
#if defined(_MSC_VER)
constexpr double kRelTol = 3e-12;
#elif defined(__INTEL_LLVM_COMPILER) || (defined(__GLIBC__) && __GLIBC__ == 2 && __GLIBC_MINOR__ < 34)
constexpr double kRelTol = 1e-13;
#else
constexpr double kRelTol = 1e-14;
#endif

// FemoraX's fixes one by one (ManzariDafaliasInput: 0 is OpenSees).
struct Fixes {
  int unloadingAlpha, substepVoidRatio, scaleStressConstants;
};
constexpr Fixes kOpenSees{0, 0, 0}, kAlphaOnly{1, 0, 0}, kAlphaAndVoidRatio{1, 1, 0}, kConstantsOnly{0, 0, 1};
M::Params params_of(const ReferenceFile& ref, const Fixes& fixes) {
  M::Input in{};
  in.unloadingAlpha = fixes.unloadingAlpha;
  in.substepVoidRatio = fixes.substepVoidRatio;
  in.scaleStressConstants = fixes.scaleStressConstants;
  in.G0 = ref.param("G0");
  in.nu = ref.param("nu");
  in.e_init = ref.param("e_init");
  in.Mc = ref.param("Mc");
  in.c = ref.param("c");
  in.lambda_c = ref.param("lambda_c");
  in.e0 = ref.param("e0");
  in.ksi = ref.param("ksi");
  in.P_atm = ref.param("P_atm");
  in.m = ref.param("m");
  in.h0 = ref.param("h0");
  in.ch = ref.param("Ch");
  in.nb = ref.param("nb");
  in.A0 = ref.param("A0");
  in.nd = ref.param("nd");
  in.z_max = ref.param("z_max");
  in.cz = ref.param("cz");
  in.Rho = ref.param("Rho");
  in.IntScheme = static_cast<int>(ref.param("IntScheme"));
  in.TanType = static_cast<int>(ref.param("TanType"));
  in.JacoType = static_cast<int>(ref.param("JacoType"));
  in.TolF = ref.param("TolF");
  in.TolR = ref.param("TolR");
  M::Params p{};
  EXPECT_EQ(M::setup(in, p), M::Ok);
  p.loadStage = static_cast<int>(ref.param("first_stage"));
  return p;
}

// What a step gives: sig (6), the tangent's a, b, G (3), alpha (6), fabric (6).
constexpr int kOut = 21;
constexpr int kGroups[4][2] = {{0, 6}, {6, 9}, {9, 15}, {15, 21}};
const char* const kGroupName[4] = {"sig", "D", "alpha", "fabric"};

// Replays one file; returns every step's values.
std::vector<std::vector<double>> replay(const ReferenceFile& ref, bool split, const Fixes& fixes = kOpenSees) {
  auto p = params_of(ref, fixes);
  constexpr int kStride = 3;
  std::vector<double> C(kStride * M::NSTATE, -7.0), T(kStride * M::NSTATE, -7.0);
  M::initial_state(p, {C.data() + 1, kStride});
  M::initial_state(p, {T.data() + 1, kStride});
  const int c_stage = ref.column("stage"), c_pre = ref.column("pre"), c_pre0 = ref.column("pre0"),
            c_eps = ref.column("eps0");
  std::vector<std::vector<double>> out;
  for (const auto& row : ref.rows) {
    p.loadStage = static_cast<int>(row[c_stage]);
    double sig[N], D[N][N];
    const femorax::Strided<const double> c{C.data() + 1, kStride};
    const femorax::Strided<double> t{T.data() + 1, kStride};
    auto step = [&](const double* eps) {
      if (split) {
        if (M::predict(femorax::SerialInner{}, p, c, t, eps, sig, D))
          M::correct(femorax::SerialInner{}, p, c, t, eps, sig, D);
      } else {
        M::update(p, c, t, eps, sig, D);
      }
    };
    if (row[c_pre] != 0.0) step(&row[c_pre0]);  // the discarded trial: no commit
    step(&row[c_eps]);
    std::vector<double> v(sig, sig + N);
    // TanType 0: D is GetStiffness(K, G) exactly.
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) {
        const double want = i < 3 && j < 3 ? (i == j ? D[0][0] : D[0][1]) : (i == j ? D[3][3] : 0.0);
        EXPECT_EQ(D[i][j], want) << "the tangent's structure at (" << i << ", " << j << ")";
      }
    v.push_back(D[0][0]);
    v.push_back(D[0][1]);
    v.push_back(D[3][3]);
    for (int i = 0; i < 6; ++i) v.push_back(t[M::STATE::ALPHA + i]);
    for (int i = 0; i < 6; ++i) v.push_back(t[M::STATE::FABRIC + i]);
    out.push_back(std::move(v));
    std::swap(C, T);  // commitState
  }
  // The neighbouring points' values were never touched.
  for (int k = 0; k < M::NSTATE; ++k) {
    EXPECT_EQ(C[3 * k], -7.0);
    EXPECT_EQ(C[3 * k + 2], -7.0);
  }
  return out;
}

struct FileStats {
  long values = 0, bitwise = 0;
  double max_rel = 0.0;
  int first_diff = -1;  // the first step with a value that is not bit-identical
};

TEST(ManzariDafaliasReference, MatchesOpenSeesAlongStrainPaths) {
  const auto files = reference_files("nd/manzari_dafalias", "ManzariDafalias_");
  ASSERT_GE(files.size(), 20u) << "reference data missing in " << reference_data_dir()
                               << "; see tests/reference/README.md";
  long values = 0, bitwise = 0, files_bitwise = 0, steps = 0;
  double worst = 0.0;
  for (const auto& path : files) {
    SCOPED_TRACE(path.filename().string());
    const ReferenceFile ref = read_reference(path);
    ASSERT_EQ(ref.header.at("opensees_commit"), opensees_pinned_commit);
    const auto got = replay(ref, false);
    const auto split = replay(ref, true);
    const int c_sig = ref.column("sig0");
    ASSERT_EQ(ref.column("alpha0"), c_sig + 9);
    ASSERT_EQ(ref.column("fabric0"), c_sig + 15);
    double scale[4] = {0, 0, 0, 0};
    for (const auto& row : ref.rows)
      for (int g = 0; g < 4; ++g)
        scale[g] = std::max(scale[g], max_abs(&row[c_sig + kGroups[g][0]], kGroups[g][1] - kGroups[g][0]));
    FileStats st;
    for (std::size_t k = 0; k < ref.rows.size(); ++k) {
      const double* want = &ref.rows[k][c_sig];
      for (int g = 0; g < 4; ++g)
        for (int i = kGroups[g][0]; i < kGroups[g][1]; ++i) {
          const double err = std::abs(got[k][i] - want[i]) / (scale[g] > 0 ? scale[g] : 1.0);
          st.max_rel = std::max(st.max_rel, err);
          EXPECT_LE(err, kRelTol) << "step " << k << " " << kGroupName[g] << i - kGroups[g][0];
          const bool same = got[k][i] == want[i];
          st.bitwise += same;
          ++st.values;
          if (!same && st.first_diff < 0) st.first_diff = static_cast<int>(k);
          // The split gives update's bits.
          EXPECT_EQ(split[k][i], got[k][i]) << "step " << k << " " << kGroupName[g] << i - kGroups[g][0];
        }
    }
    values += st.values;
    bitwise += st.bitwise;
    files_bitwise += st.bitwise == st.values;
    steps += static_cast<long>(ref.rows.size());
    worst = std::max(worst, st.max_rel);
    if (st.bitwise != st.values)
      std::printf("  %-60s %6ld/%6ld bit-identical, first difference at step %d, max %.2e\n",
                  path.filename().string().c_str(), st.bitwise, st.values, st.first_diff, st.max_rel);
  }
  std::printf("ManzariDafalias: %ld steps, %ld of %ld values bit-identical to OpenSees (%ld of %zu files "
              "entirely), largest difference %.2e of the file's largest value\n",
              steps, bitwise, values, files_bitwise, files.size(), worst);
}

// FemoraX moves alpha in an elastic sub-step of ModifiedEuler by the yield function's stress
// ratio dev / (p + Presidual); OpenSees' 3 dev / tr has no Presidual (docs/deviations.md,
// "ManzariDafalias"). Compared alone here, the other two fixes off. Where that branch is not taken the default
// gives OpenSees' bits; where it is, the stress moves by a step-size effect (both forms
// converge to the same answer, test_manzari_dafalias.cpp), except on the path to p near 0,
// where OpenSees leaves the yield surface (f of 630 (p + Presidual): q / p reaches 13) and
// FemoraX stays on it.
TEST(ManzariDafaliasReference, FemoraXsUnloadingAlphaAgainstOpenSees) {
  // The files whose paths take the branch (with OpenSees' 33 files of 2026-12-23).
  const std::vector<std::string> takes_the_branch = {
      "ManzariDafalias_toyoura_dense_drained_like.txt",    "ManzariDafalias_toyoura_dense_e2p_above_Mc.txt",
      "ManzariDafalias_toyoura_loose_drained_like.txt",    "ManzariDafalias_toyoura_loose_liquefaction.txt",
      "ManzariDafalias_toyoura_loose_walk_to_zero_p.txt",  "ManzariDafalias_toyoura_medium_MPa_liquefaction.txt"};
  const auto files = reference_files("nd/manzari_dafalias", "ManzariDafalias_");
  ASSERT_GE(files.size(), 20u);
  for (const auto& path : files) {
    SCOPED_TRACE(path.filename().string());
    const ReferenceFile ref = read_reference(path);
    const auto got = replay(ref, false, kAlphaOnly);
    const int c_sig = ref.column("sig0");
    double scale = 0, worst = 0;
    long same = 0, n = 0;
    int first = -1;
    for (std::size_t k = 0; k < ref.rows.size(); ++k) {
      scale = std::max(scale, max_abs(&ref.rows[k][c_sig], 6));
      for (int i = 0; i < kOut; ++i) {
        const bool eq = got[k][i] == ref.rows[k][c_sig + i];
        same += eq;
        ++n;
        if (!eq && first < 0) first = static_cast<int>(k);
      }
    }
    for (std::size_t k = 0; k < ref.rows.size(); ++k)
      for (int i = 0; i < 6; ++i) worst = std::max(worst, std::abs(got[k][i] - ref.rows[k][c_sig + i]) / scale);
    // The yield function of the committed states, relative to p + Presidual.
    const auto p = params_of(ref, kAlphaOnly);
    const int c_stage = ref.column("stage");
    auto yield = [&](const double* sig, const double* alpha) {
      double s[6];
      for (int i = 0; i < 6; ++i) s[i] = -sig[i];
      const double pr = (s[0] + s[1] + s[2]) / 3 + p.Presidual;
      double r[6], nn = 0;
      for (int i = 0; i < 6; ++i) r[i] = (i < 3 ? s[i] - (pr - p.Presidual) : s[i]) - pr * alpha[i];
      for (int i = 0; i < 6; ++i) nn += (i < 3 ? 1.0 : 2.0) * r[i] * r[i];
      return (std::sqrt(nn) - std::sqrt(2.0 / 3.0) * p.m * pr) / pr;
    };
    double f_os = -1e300, f_fx = -1e300;
    for (std::size_t k = 0; k < ref.rows.size(); ++k) {
      if (ref.rows[k][c_stage] != 1.0) continue;
      f_os = std::max(f_os, yield(&ref.rows[k][c_sig], &ref.rows[k][c_sig + 9]));
      f_fx = std::max(f_fx, yield(&got[k][0], &got[k][9]));
    }
    const std::string name = path.filename().string();
    const bool branch = std::find(takes_the_branch.begin(), takes_the_branch.end(), name) != takes_the_branch.end();
    if (branch) {
      EXPECT_LT(same, n);
      std::printf("  %-55s %5ld/%5ld bit-identical, first difference at step %d, stress %.2e of the largest; "
                  "largest f / (p + Presidual): OpenSees %.2e, FemoraX %.2e\n",
                  name.c_str(), same, n, first, worst, f_os, f_fx);
    } else {
      EXPECT_EQ(same, n) << "first difference at step " << first;
    }
    // On or inside the yield surface: |f| within TolF at p + Presidual of at least Presidual.
    EXPECT_LE(f_fx, p.TolF / p.Presidual);
    if (name == "ManzariDafalias_toyoura_loose_walk_to_zero_p.txt") {
      EXPECT_GT(f_os, 100.0);
    }
  }
}

// The other two fixes, each alone (the void ratio with FemoraX's alpha on both sides: OpenSees'
// alpha near p = 0 magnifies any change). The stress constants in the model's unit: the files in kPa
// (P_atm 100 and 101.3) keep OpenSees' bits, those in MPa and Pa do not. The sub-step's void
// ratio: files whose elastoplastic steps keep the volume are OpenSees' to rounding (the trace of
// an isochoric increment is zero to rounding), the others differ (reported).
TEST(ManzariDafaliasReference, TheVoidRatioAndTheStressUnitAgainstOpenSees) {
  int kpa = 0, other = 0;
  double worst_unit = 0.0, worst_void = 0.0;
  for (const auto& path : reference_files("nd/manzari_dafalias", "ManzariDafalias_")) {
    SCOPED_TRACE(path.filename().string());
    const ReferenceFile ref = read_reference(path);
    const auto os = replay(ref, false), unit = replay(ref, false, kConstantsOnly);
    const auto al = replay(ref, false, kAlphaOnly), vr = replay(ref, false, kAlphaAndVoidRatio);
    double scale = 0, d_unit = 0, d_void = 0;
    for (std::size_t k = 0; k < os.size(); ++k)
      for (int i = 0; i < 6; ++i) {
        scale = std::max(scale, std::abs(os[k][i]));
        d_unit = std::max(d_unit, std::abs(unit[k][i] - os[k][i]));
        d_void = std::max(d_void, std::abs(vr[k][i] - al[k][i]));
      }
    const bool is_kpa = ref.param("P_atm") >= 100.0 && ref.param("P_atm") <= 102.0;
    if (is_kpa) {
      ++kpa;
      EXPECT_EQ(unit, os);  // bit for bit
    } else {
      ++other;
      worst_unit = std::max(worst_unit, d_unit / scale);
    }
    worst_void = std::max(worst_void, d_void / scale);
    std::printf("  %-58s P_atm %-8g stress constants %.2e, void ratio %.2e of the largest stress\n",
                path.filename().string().c_str(), ref.param("P_atm"), d_unit / scale, d_void / scale);
  }
  std::printf("ManzariDafalias: the stress constants in the model's unit: %d kPa files OpenSees' bits, %d others within "
              "%.2e; the sub-step's void ratio within %.2e\n",
              kpa, other, worst_unit, worst_void);
  EXPECT_GT(kpa, 20);
  EXPECT_GT(other, 5);
}

}  // namespace
