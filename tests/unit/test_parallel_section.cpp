// ParallelSection (docs/design.md, "Aggregator and Parallel sections"): sections acting together.
//   - closed forms: two elastic sections in parallel are the elastic section of the summed
//     stiffnesses (resultants, tangent, initial and committed tangent, the mass properties); the
//     sections' states sit one after the other;
//   - against OpenSees' ForceBeamColumn3d and DispBeamColumn3d with a ParallelSection of an
//     ElasticSection3d and a reinforced-concrete FiberSection3d in a Domain (tests/reference/
//     drivers/parallel_beam_column.cpp): the column of test_fiber_beam_3d driven through the same
//     yielding cycles, the force and the tangent at every step.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "physics/elements/disp_beam_3d.hpp"
#include "physics/elements/force_beam_3d.hpp"
#include "physics/sections/elastic_section_3d.hpp"
#include "physics/sections/fiber_section_3d.hpp"
#include "physics/sections/parallel_section.hpp"
#include "reference_data.hpp"

namespace {

using namespace femorax;
using namespace femorax::test;
using Fiber = FiberSection3d<32>;
using Sec = ParallelSection<ElasticSection3d, Fiber>;
static_assert(Section<Sec>);
static_assert(Sec::NSTRAIN == 4 && Sec::NSTATE == ElasticSection3d::NSTATE + Fiber::NSTATE);
static_assert(Sec::NWORK == Fiber::NWORK && Sec::MAX_FIBERS == 32);

void section_from(const ReferenceFile& ref, Sec::Params& par) {
  const auto el = ref.values("elastic");
  Sec::section_params<0>(par) = {el[0], el[1], el[2], el[3], el[4], el[5]};
  Fiber::Params& p = Sec::section_params<1>(par);
  const auto mv = ref.values("materials"), fv = ref.values("fibers");
  for (std::size_t m = 0; m < mv.size() / 8; ++m) {
    p.materials[m].type = static_cast<int>(mv[8 * m]);
    for (int k = 0; k < 7; ++k) p.materials[m].v[k] = mv[8 * m + 1 + static_cast<std::size_t>(k)];
  }
  p.numFibers = static_cast<int>(fv.size() / 4);
  ASSERT_LE(p.numFibers, Fiber::MAX_FIBERS);
  for (int i = 0; i < p.numFibers; ++i) {
    const std::size_t o = 4 * static_cast<std::size_t>(i);
    p.matData[3 * i] = fv[o];
    p.matData[3 * i + 1] = fv[o + 1];
    p.matData[3 * i + 2] = fv[o + 2];
    p.material[i] = static_cast<int>(fv[o + 3]);
  }
  p.GJ = ref.values("GJ")[0];
  Fiber::compute_centroid(p);
}

struct Worst {
  double f = 0.0, K = 0.0, K0 = 0.0;
  long values = 0, bitwise = 0;
};

template <class Beam, class Converged>
Worst run(const std::string& file, int point_state, const Converged& converged) {
  Worst w;
  const ReferenceFile ref = read_reference(reference_data_dir() / "element" / file);
  EXPECT_EQ(ref.header.at("opensees_commit"), opensees_pinned_commit);
  EXPECT_EQ(static_cast<int>(ref.values("nip")[0]), Beam::NGP);
  auto p = std::make_unique<typename Beam::Params>();
  section_from(ref, p->mat);
  const auto xi = ref.values("xi"), xj = ref.values("xj"), vz = ref.values("vecxz");
  const double xe[2][3] = {{xi[0], xi[1], xi[2]}, {xj[0], xj[1], xj[2]}};
  for (int k = 0; k < 3; ++k) p->transf.vecxz[k] = vz[static_cast<std::size_t>(k)];
  p->transf.type = file.find("PDelta") != std::string::npos ? CrdTransfType::PDelta : CrdTransfType::Linear;
  std::vector<double> a(static_cast<std::size_t>(Beam::NSTATE), 0.0), b(a);
  double* committed = a.data();
  double* trial = b.data();
  const int c_d = ref.column("dj0"), c_f = ref.column("f0"), c_K = ref.column("K0_0");
  double f_scale = 0.0, K_scale = 0.0;
  for (const auto& row : ref.rows) {
    f_scale = std::max(f_scale, max_abs(&row[c_f], 12));
    K_scale = std::max(K_scale, max_abs(&row[c_K], 144));
  }
  double u[12] = {}, f[12], K[12][12];
  for (const auto& row : ref.rows) {
    for (int k = 0; k < 6; ++k) u[6 + k] = row[c_d + k];
    Beam::template compute<true>(*p, xe, u, PointArray<const double>{committed, 1, point_state},
                                 PointArray<double>{trial, 1, point_state}, f, K);
    EXPECT_TRUE(converged(PointArray<const double>{trial, 1, point_state})) << "step " << row[0];
    const bool initial = row[0] < 0.0;
    double df = 0.0, dK = 0.0;
    for (int k = 0; k < 12; ++k) {
      if (!initial) {
        df = std::max(df, std::fabs(f[k] - row[c_f + k]) / f_scale);
        w.bitwise += (f[k] == row[c_f + k]);
        ++w.values;
      }
      for (int l = 0; l < 12; ++l) {
        dK = std::max(dK, std::fabs(K[k][l] - row[c_K + 12 * k + l]) / K_scale);
        w.bitwise += (K[k][l] == row[c_K + 12 * k + l]);
        ++w.values;
      }
    }
    if (initial) {
      w.K0 = dK;  // the first row: getInitialStiff, here the tangent of the fresh state at rest
    } else {
      w.f = std::max(w.f, df);
      w.K = std::max(w.K, dK);
      std::swap(committed, trial);  // commit
    }
  }
  std::printf("[ %s against OpenSees: f %.2e, K %.2e, K0 %.2e of the peak; %ld of %ld values bit-identical ]\n",
              file.c_str(), w.f, w.K, w.K0, w.bitwise, w.values);
  return w;
}

TEST(ParallelSection, TwoElasticSectionsAreTheirSum) {
  using Two = ParallelSection<ElasticSection3d, ElasticSection3d>;
  static_assert(Section<Two>);
  static_assert(Two::NWORK == 0);
  Two::Params p{};
  Two::section_params<0>(p) = {2.0e8, 0.01, 3.0e-4, 2.0e-4, 7.7e7, 4.0e-4};
  Two::section_params<1>(p) = {3.0e7, 0.20, 4.0e-3, 2.5e-3, 1.2e7, 5.0e-3};
  const ElasticSection3d::Params sum = {1.0, 2.0e8 * 0.01 + 3.0e7 * 0.20, 2.0e8 * 3.0e-4 + 3.0e7 * 4.0e-3,
                                        2.0e8 * 2.0e-4 + 3.0e7 * 2.5e-3, 1.0, 7.7e7 * 4.0e-4 + 1.2e7 * 5.0e-3};
  std::vector<double> c(static_cast<std::size_t>(Two::NSTATE) + 1, 0.0), t(c), cs(ElasticSection3d::NSTATE + 1, 0.0), ts(cs);
  const double e[4] = {1e-4, 2e-3, -3e-3, 5e-3};
  double s[4], ks[4][4], k0[4][4], kc[4][4], s1[4], k1[4][4];
  Two::update(p, {c.data(), 1}, {t.data(), 1}, e, s, ks);
  ElasticSection3d::update(sum, {cs.data(), 1}, {ts.data(), 1}, e, s1, k1);
  Two::initial_tangent(p, k0);
  Two::committed_tangent(p, {t.data(), 1}, kc);
  for (int i = 0; i < 4; ++i) {
    EXPECT_NEAR(s[i], s1[i], 1e-15 * std::fabs(s1[i]));
    for (int j = 0; j < 4; ++j) {
      EXPECT_NEAR(ks[i][j], k1[i][j], 1e-15 * std::fabs(k1[i][j]));
      EXPECT_EQ(k0[i][j], ks[i][j]);
      EXPECT_EQ(kc[i][j], ks[i][j]);
    }
  }
  const SectionProperties q = Two::properties(p);
  EXPECT_DOUBLE_EQ(q.A, 0.21);
  EXPECT_DOUBLE_EQ(q.Iz, 4.3e-3);
  EXPECT_DOUBLE_EQ(q.Iy, 2.7e-3);
  EXPECT_DOUBLE_EQ(q.J, 5.4e-3);
}

TEST(ParallelSection, ForceBeamMatchesOpenSeesThroughYieldingCycles) {
  using Beam = ForceBeam3d<Sec, 5>;
  static_assert(Element<Beam>);
  for (const std::string type : {"Linear", "PDelta"}) {
    const Worst w = run<Beam>("ParallelBeam3d_force_" + type + ".txt", Beam::POINT_STATE,
                              [](PointArray<const double> t) { return Beam::converged(t); });
    EXPECT_LT(w.f, 1e-12) << type;
    EXPECT_LT(w.K, 1e-12) << type;
    EXPECT_LT(w.K0, 1e-14) << type;
  }
}

TEST(ParallelSection, DisplacementBeamMatchesOpenSeesThroughYieldingCycles) {
  using Beam = DispBeam3d<Sec, 3>;
  static_assert(Element<Beam>);
  for (const std::string type : {"Linear", "PDelta"}) {
    const Worst w = run<Beam>("ParallelBeam3d_disp_" + type + ".txt", Sec::NSTATE,
                              [](PointArray<const double>) { return true; });
    EXPECT_LT(w.f, 1e-13) << type;
    EXPECT_LT(w.K, 1e-13) << type;
    EXPECT_LT(w.K0, 1e-13) << type;
  }
}

}  // namespace
