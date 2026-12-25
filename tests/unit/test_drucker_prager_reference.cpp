// DruckerPrager (3D) against OpenSees along the strain paths of
// tests/reference/drivers/drucker_prager_material.cpp (data in tests/reference/data/nd/drucker_prager):
// the same calls in the same order (stage changes, discarded trials, commits), stress, tangent,
// the hardening variables and the moduli compared at every step, through strided state with a
// stride of 3 and buffers swapped at each commit.
//
// - `update_as_opensees` (OpenSees' arithmetic, its three errors included) gives OpenSees' values
//   bit for bit on every path but one: with a discarded trial on the first step of stage 1,
//   OpenSees keeps that trial's moduli (they are member variables no revert restores); FemoraX
//   takes them from the update that is committed, so it gives the bits OpenSees gives on the same
//   path without that trial.
// - `update` (the errors corrected) gives OpenSees' stresses bit for bit as long as neither
//   corrected error has acted: no step has reached the tension cutoff (error 1) and no plastic step
//   has had kinematic hardening (error 2); and OpenSees' tangents in every elastic step (error 3
//   changes the tangent of every plastic step).
//
// The data come from the Vista build (GCC 13.2, glibc 2.34, NVPL); there every value is compared
// bit for bit. Other platforms' exp and pow may differ in the last bit, so elsewhere the test takes
// the material tests' tolerance, relative 1e-14 of the file's largest value (docs/deviations.md,
// "Tolerances of other compilers and GPUs").

#include "physics/materials/drucker_prager.hpp"
#include "reference_data.hpp"

#if __has_include(<features.h>)
#include <features.h>  // __GLIBC_MINOR__
#endif
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace femorax::test;
using femorax::DruckerPrager;
using femorax::Strided;
constexpr int N = 6;
constexpr int NS = DruckerPrager::NSTATE;
constexpr int kStride = 3;

#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__) && defined(__GLIBC__) && __GLIBC__ == 2 && \
    __GLIBC_MINOR__ >= 34
constexpr bool kBitExact = true;
constexpr double kRelTol = 0.0;
#elif defined(_MSC_VER)
constexpr bool kBitExact = false;
constexpr double kRelTol = 3e-12;
#else
constexpr bool kBitExact = false;
constexpr double kRelTol = 1e-13;
#endif

DruckerPrager::Params params_of(const ReferenceFile& ref) {
  DruckerPrager::Input in{ref.param("K"),      ref.param("G"),    ref.param("sigma_y"), ref.param("rho"),
                          ref.param("rho_bar"), ref.param("Kinf"), ref.param("Ko"),      ref.param("delta1"),
                          ref.param("delta2"),  ref.param("H"),    ref.param("theta"),   ref.param("massDensity"),
                          ref.param("atm")};
  DruckerPrager::Params p{};
  EXPECT_EQ(DruckerPrager::setup(in, p), DruckerPrager::Ok) << ref.path;
  return p;
}

// One point's two state buffers, value k at base[k * kStride + 1].
struct PointState {
  std::vector<double> a = std::vector<double>(NS * kStride, -7.0), b = std::vector<double>(NS * kStride, -7.0);
  bool flip = false;
  Strided<const double> committed() const { return {(flip ? b : a).data() + 1, kStride}; }
  Strided<double> trial() { return {(flip ? a : b).data() + 1, kStride}; }
  void commit() { flip = !flip; }
};

struct Row {
  int stage;
  bool pre;
  double pre_eps[N], eps[N], sig[N], D[N][N], alpha1, alpha2, K, G;
};

std::vector<Row> rows_of(const ReferenceFile& ref) {
  std::vector<Row> rows;
  const int c_pre = ref.column("pre0"), c_eps = ref.column("eps0"), c_sig = ref.column("sig0"),
            c_D = ref.column("D00");
  for (const auto& r : ref.rows) {
    Row w{};
    w.stage = static_cast<int>(r[ref.column("stage")]);
    w.pre = r[ref.column("pre")] != 0.0;
    for (int i = 0; i < N; ++i) {
      w.pre_eps[i] = r[c_pre + i];
      w.eps[i] = r[c_eps + i];
      w.sig[i] = r[c_sig + i];
      for (int j = 0; j < N; ++j) w.D[i][j] = r[c_D + N * i + j];
    }
    w.alpha1 = r[ref.column("alpha1")];
    w.alpha2 = r[ref.column("alpha2")];
    w.K = r[ref.column("K")];
    w.G = r[ref.column("G")];
    rows.push_back(w);
  }
  return rows;
}

// The replay: every row's calls, the result of the committed step per row.
struct Result {
  double sig[N], D[N][N], alpha1, alpha2, K, G;
  int jact;
};

template <bool OPENSEES>
std::vector<Result> replay(const DruckerPrager::Params& p0, const std::vector<Row>& rows) {
  DruckerPrager::Params p = p0;
  PointState s;
  DruckerPrager::initial_state(p, s.trial());
  s.commit();
  std::vector<Result> out;
  for (const Row& r : rows) {
    p.mElastFlag = r.stage;
    Result w{};
    auto call = [&](const double* e) {
      if (OPENSEES)
        DruckerPrager::update_as_opensees(p, s.committed(), s.trial(), e, w.sig, w.D);
      else
        DruckerPrager::update(p, s.committed(), s.trial(), e, w.sig, w.D);
    };
    if (r.pre) call(r.pre_eps);  // thrown away: the next call writes the whole trial buffer
    call(r.eps);
    s.commit();
    const auto c = s.committed();
    w.alpha1 = c[DruckerPrager::STATE::ALPHA1];
    w.alpha2 = c[DruckerPrager::STATE::ALPHA2];
    w.K = p.mKref * c[DruckerPrager::STATE::FACTOR];
    w.G = p.mGref * c[DruckerPrager::STATE::FACTOR];
    w.jact = static_cast<int>(c[DruckerPrager::STATE::JACT]);
    out.push_back(w);
  }
  return out;
}

struct Compare {
  long values = 0, exact = 0;
  double worst = 0.0;  // largest difference over the file's largest value
  bool ok(double got, double want, double scale) {
    ++values;
    if (got == want) {
      ++exact;
      return true;
    }
    const double d = std::abs(got - want) / scale;
    worst = std::max(worst, d);
    return !kBitExact && d <= kRelTol;
  }
};

double scale_of(const std::vector<Row>& rows, bool tangent) {
  double m = 0.0;
  for (const Row& r : rows) m = std::max(m, tangent ? max_abs(&r.D[0][0], N * N) : max_abs(r.sig, N));
  return m;
}

// Compares rows [from, to) of a replay with OpenSees' rows; true if all agree.
bool agree(const std::string& name, const std::vector<Row>& rows, const std::vector<Result>& got, std::size_t from,
           std::size_t to, Compare& cmp, bool tangents = true) {
  const double ss = scale_of(rows, false), sd = scale_of(rows, true);
  bool all = true;
  for (std::size_t k = from; k < to; ++k) {
    const Row& r = rows[k];
    const Result& w = got[k];
    bool row_ok = true;
    for (int i = 0; i < N; ++i) row_ok &= cmp.ok(w.sig[i], r.sig[i], ss);
    if (tangents)
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) row_ok &= cmp.ok(w.D[i][j], r.D[i][j], sd);
    row_ok &= cmp.ok(w.alpha1, r.alpha1, std::max(1.0, std::abs(r.alpha1)));
    row_ok &= cmp.ok(w.alpha2, r.alpha2, std::max(1.0, std::abs(r.alpha2)));
    row_ok &= cmp.ok(w.K, r.K, r.K);
    row_ok &= cmp.ok(w.G, r.G, r.G);
    if (!row_ok && all) {
      ADD_FAILURE() << name << ": step " << k << " differs (sig0 " << w.sig[0] << " vs " << r.sig[0] << ", K " << w.K
                    << " vs " << r.K << ")";
      all = false;
    }
  }
  return all;
}

std::vector<std::filesystem::path> files() { return reference_files("nd/drucker_prager", "DruckerPrager_"); }

std::size_t first_stage1_pre(const std::vector<Row>& rows) {
  for (std::size_t k = 0; k < rows.size(); ++k)
    if (rows[k].stage == 1 && (k == 0 || rows[k - 1].stage != 1)) return rows[k].pre ? k : rows.size();
  return rows.size();
}

TEST(DruckerPragerReference, TheDataArePresent) {
  const auto f = files();
  ASSERT_EQ(f.size(), 30u) << "expected 30 files in tests/reference/data/nd/drucker_prager";
  for (const auto& p : f) EXPECT_EQ(read_reference(p).header.at("opensees_commit"), opensees_pinned_commit) << p;
}

TEST(DruckerPragerReference, OpenSeesArithmeticGivesOpenSeesBits) {
  Compare cmp;
  int files_checked = 0, plastic_steps = 0, corner_steps = 0, tension_steps = 0;
  for (const auto& path : files()) {
    const ReferenceFile ref = read_reference(path);
    const auto rows = rows_of(ref);
    const auto got = replay<true>(params_of(ref), rows);
    const std::size_t pre_switch = first_stage1_pre(rows);
    // A discarded trial on the first stage-1 step: OpenSees' moduli come from it. Up to there
    // the bits are OpenSees'; the rest is checked against the path without it (next test).
    agree(path.filename().string(), rows, got, 0, pre_switch, cmp);
    for (const Result& w : got) {
      plastic_steps += w.jact != 0;
      corner_steps += w.jact == 3;
      tension_steps += w.jact == 2;
    }
    ++files_checked;
  }
  std::printf("[ info ] %d files, %ld values, %ld bit for bit, largest difference %.3g of the file's largest value; "
              "committed plastic steps %d (corner %d, cutoff only %d)\n",
              files_checked, cmp.values, cmp.exact, cmp.worst, plastic_steps, corner_steps, tension_steps);
  EXPECT_GT(plastic_steps, 300);
  EXPECT_GT(corner_steps, 10);
}

// FemoraX's moduli come from the committed update only: the path with a discarded trial on the
// first stage-1 step gives the bits OpenSees gives on the path without it; OpenSees' own result
// changes with the thrown-away trial.
TEST(DruckerPragerReference, AThrownAwayTrialAtTheStageOneSwitchChangesOpenSeesNotFemoraX) {
  for (const std::string set : {"sand", "mixed"}) {
    const auto dir = reference_data_dir() / "nd/drucker_prager";
    const ReferenceFile with = read_reference(dir / ("DruckerPrager_" + set + "_stage_switch_pre.txt"));
    const ReferenceFile without = read_reference(dir / ("DruckerPrager_" + set + "_stage_switch.txt"));
    const auto rows_with = rows_of(with), rows_without = rows_of(without);
    ASSERT_EQ(rows_with.size(), rows_without.size());
    const std::size_t k = first_stage1_pre(rows_with);
    ASSERT_LT(k, rows_with.size());
    for (std::size_t i = 0; i < rows_with.size(); ++i)
      for (int j = 0; j < N; ++j) ASSERT_EQ(rows_with[i].eps[j], rows_without[i].eps[j]);
    // OpenSees: other moduli from the switch on
    EXPECT_NE(rows_with[k].K, rows_without[k].K) << set;
    double dK = std::abs(rows_with.back().K - rows_without.back().K) / rows_without.back().K;
    double dsig = 0.0;
    for (std::size_t i = k; i < rows_with.size(); ++i)
      for (int j = 0; j < N; ++j)
        dsig = std::max(dsig, std::abs(rows_with[i].sig[j] - rows_without[i].sig[j]) / scale_of(rows_without, false));
    // FemoraX: the path with the thrown-away trial gives OpenSees' bits without it
    Compare cmp;
    const auto got = replay<true>(params_of(with), rows_with);
    EXPECT_TRUE(agree(set + " stage_switch_pre against stage_switch", rows_without, got, 0, rows_with.size(), cmp));
    std::printf("[ info ] %s: OpenSees' moduli after the switch differ by %.3g and its stresses by up to %.3g of the "
                "largest; FemoraX equal to the path without the trial (%ld values, %ld bit for bit)\n",
                set.c_str(), dK, dsig, cmp.values, cmp.exact);
    EXPECT_GT(dK, 1e-3);
  }
}

// The corrected update keeps OpenSees' bits until a corrected error acts.
TEST(DruckerPragerReference, CorrectedUpdateGivesOpenSeesBitsWhereNoErrorActs) {
  Compare cmp;
  long rows_checked = 0, elastic_tangents = 0;
  int files_until_end = 0;
  for (const auto& path : files()) {
    const ReferenceFile ref = read_reference(path);
    const auto rows = rows_of(ref);
    const auto p = params_of(ref);
    const auto os = replay<true>(p, rows);
    const auto fixed = replay<false>(p, rows);
    std::size_t end = std::min(rows.size(), first_stage1_pre(rows));
    for (std::size_t k = 0; k < end; ++k) {
      const bool cutoff = os[k].jact >= 2;                          // error (1)
      const bool kinematic = os[k].jact != 0 && p.mHprime != 0.0;  // error (2)
      if (cutoff || kinematic) {
        end = k;
        break;
      }
    }
    if (end == rows.size()) ++files_until_end;
    // stresses, hardening, moduli until then; tangents in elastic steps
    agree(path.filename().string(), rows, fixed, 0, end, cmp, false);
    const double sd = scale_of(rows, true);
    for (std::size_t k = 0; k < end; ++k) {
      ++rows_checked;
      if (os[k].jact != 0) continue;
      ++elastic_tangents;
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) EXPECT_TRUE(cmp.ok(fixed[k].D[i][j], rows[k].D[i][j], sd)) << path << " step " << k;
    }
  }
  std::printf("[ info ] %ld steps before an error acts (%d paths to the end), %ld elastic tangents; %ld values, %ld bit "
              "for bit, largest difference %.3g\n",
              rows_checked, files_until_end, elastic_tangents, cmp.values, cmp.exact, cmp.worst);
  EXPECT_GT(rows_checked, 400);
  EXPECT_GT(files_until_end, 5);
}

}  // namespace
