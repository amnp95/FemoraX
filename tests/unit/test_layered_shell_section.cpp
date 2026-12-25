// LayeredShellSection against OpenSees' LayeredShellFiberSection along deformation paths (reference driver
// tests/reference/drivers/layered_shell_section.cpp, data in tests/reference/data/section), closed forms, and the lane rules of
// its layer loop.

#include "physics/sections/layered_shell_section.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "physics/sections/elastic_shell_section.hpp"
#include "reference_data.hpp"

namespace {

using namespace femorax;
using namespace femorax::test;

using Sec = LayeredShellSection<32>;
constexpr int N = Sec::NSTRAIN;

LayerMaterial elastic(double E, double nu, double rho) {
  LayerMaterial m;
  m.type = static_cast<int>(LayerType::Elastic);
  m.E = E, m.nu = nu, m.rho = rho;
  return m;
}

Sec::Params from_reference(const ReferenceFile& ref) {
  Sec::Params p;
  const auto mv = ref.values("materials"), lv = ref.values("layers");
  for (std::size_t m = 0; m < mv.size() / 16; ++m) {
    const double* v = &mv[16 * m];
    LayerMaterial& to = p.materials[m];
    to.type = static_cast<int>(v[0]);
    to.E = v[1], to.nu = v[2], to.rho = v[3];
    set_bar_angle(to, v[4]);
    to.bar.type = static_cast<int>(v[5]);
    for (int k = 0; k < kUniaxialMaxParam; ++k) to.bar.v[k] = v[6 + k];
  }
  std::vector<double> t;
  for (std::size_t i = 0; i < lv.size() / 2; ++i) {
    p.material[i] = static_cast<int>(lv[2 * i]);
    t.push_back(lv[2 * i + 1]);
  }
  Sec::set_layers(p, static_cast<int>(t.size()), t.data());
  p.shear = 1.0;  // OpenSees' layered section has no shear correction
  return p;
}

// The launch layer's lanes emulated on the host: the terms in reverse order, then the sums in index order.
struct ReversedInner {};
template <int NT, class F>
void inner_reduce_n(const ReversedInner&, int n, F&& f, double* buf, double out[NT]) {
  for (int i = n - 1; i >= 0; --i) f(i, buf + i * NT);
  for (int k = 0; k < NT; ++k) out[k] = 0.0;
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < NT; ++k) out[k] += buf[i * NT + k];
}

// The sign that turns OpenSees' resultant i into the contract's.
double sign(int i) { return i >= 3 && i < 6 ? -1.0 : 1.0; }

TEST(LayeredShellSection, MatchesOpenSeesAlongDeformationPaths) {
  const auto files = reference_files("section", "LayeredShell_");
  ASSERT_EQ(files.size(), 9u) << "reference data missing in " << reference_data_dir() << "; see tests/reference/README.md";
  double worst_s = 0.0, worst_k = 0.0;
  bool yielded = false;
  for (const auto& path : files) {
    SCOPED_TRACE(path.filename().string());
    const ReferenceFile ref = read_reference(path);
    ASSERT_EQ(ref.header.at("opensees_commit"), opensees_tetrahedra_commit);
    const Sec::Params p = from_reference(ref);
    // OpenSees' bars have no density.
    EXPECT_NEAR(Sec::mass_per_area(p), ref.values("rho")[0], 1e-14 * ref.values("rho")[0]);
    const auto c_e = static_cast<std::size_t>(ref.column("e0")), c_s = static_cast<std::size_t>(ref.column("s0")),
               c_k = static_cast<std::size_t>(ref.column("ks00"));
    constexpr int kStride = 3;
    std::vector<double> a(static_cast<std::size_t>(Sec::NSTATE) * kStride, 0.0), b(a), work(Sec::NWORK);
    double *committed = a.data(), *trial = b.data();
    // Membrane forces, moments and shears each against their own largest value.
    double scale[3] = {}, k_scale[3] = {};
    const auto part = [](int i) { return i < 3 ? 0 : i < 6 ? 1 : 2; };
    for (const auto& row : ref.rows)
      for (int i = 0; i < N; ++i) {
        scale[part(i)] = std::max(scale[part(i)], std::fabs(row[c_s + static_cast<std::size_t>(i)]));
        k_scale[part(i)] = std::max(k_scale[part(i)], std::fabs(row[c_k + static_cast<std::size_t>(i * N + i)]));
      }
    const auto check_tangent = [&](const double (*ks)[N], const std::vector<double>& row) {
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) {
          const double size = std::sqrt(k_scale[part(i)] * k_scale[part(j)]);
          const double off = std::fabs(ks[i][j] - sign(i) * row[c_k + static_cast<std::size_t>(i * N + j)]) / size;
          worst_k = std::max(worst_k, off);
          EXPECT_LE(off, 1e-14) << "step " << row[0] << " ks" << i << j;
        }
    };
    double e[N], s[N], ks[N][N];
    Sec::initial_tangent(p, ks);
    check_tangent(ks, ref.rows[0]);
    double k0[N][N];
    std::copy(&ks[0][0], &ks[0][0] + N * N, &k0[0][0]);
    const double e_scale[N] = {4e-3, 4e-3, 4e-3, 0.05, 0.05, 0.05, 1e-3, 1e-3};
    for (std::size_t r = 1; r < ref.rows.size(); ++r) {
      const auto& row = ref.rows[r];
      if ((r - 1) % 7 == 6) {  // the driver's thrown-away trial
        for (int i = 0; i < N; ++i) e[i] = -1.7 * row[c_e + static_cast<std::size_t>(i)] + 0.3 * e_scale[i];
        Sec::update(p, {committed, kStride}, {trial, kStride}, e, s, ks);
      }
      for (int i = 0; i < N; ++i) e[i] = row[c_e + static_cast<std::size_t>(i)];
      Sec::update(p, {committed, kStride}, {trial, kStride}, e, s, ks);
      for (int i = 0; i < N; ++i) {
        const double off = std::fabs(s[i] - sign(i) * row[c_s + static_cast<std::size_t>(i)]), size = scale[part(i)];
        EXPECT_LE(off, 1e-14 * size) << "step " << row[0] << " s" << i;
        if (size > 0.0) worst_s = std::max(worst_s, off / size);  // the in-plane path has no transverse shear
      }
      check_tangent(ks, row);
      yielded = yielded || std::fabs(ks[1][1] - k0[1][1]) > 0.01 * k0[1][1];
      // Another lane order gives the same bits, and the committed tangent of the new state is the tangent just computed.
      double s2[N], ks2[N][N];
      std::vector<double> t2(a.size());
      Sec::update(ReversedInner{}, p, {committed, kStride}, {t2.data(), kStride}, e, s2, ks2, work.data());
      for (int i = 0; i < N; ++i) ASSERT_EQ(s2[i], s[i]);
      for (int i = 0; i < N * N; ++i) ASSERT_EQ(ks2[i / N][i % N], ks[i / N][i % N]);
      for (int k = 0; k < p.numLayers * kLayerState; ++k) {
        const bool bars = static_cast<LayerType>(p.materials[p.material[k / kLayerState]].type) == LayerType::Rebar;
        if (bars) {
          ASSERT_EQ(t2[static_cast<std::size_t>(k * kStride)], trial[k * kStride]);
        }
      }
      std::swap(committed, trial);
      Sec::committed_tangent(p, {committed, kStride}, ks2);
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
          EXPECT_NEAR(ks2[i][j], ks[i][j], 1e-14 * std::sqrt(k_scale[part(i)] * k_scale[part(j)]));
    }
  }
  EXPECT_TRUE(yielded) << "the paths should yield the bars";
  std::printf("layered shell section: resultants within %.2e, tangents within %.2e of OpenSees'\n", worst_s, worst_k);
}

// Equal elastic layers are ElasticShellSection: the membrane and, with the correction, the shears exactly; the bending less the
// layers' own, 1 / n^2 of it (one point a layer).
TEST(LayeredShellSection, ElasticLayersAreTheElasticSection) {
  const ElasticShellSection::Params plate{3.0e7, 0.2, 0.25, 2.5, 1.0};
  double want[N][N], ks[N][N];
  ElasticShellSection::initial_tangent(plate, want);
  for (const int n : {4, 10, 30}) {
    Sec::Params p;
    p.materials[0] = elastic(plate.E, plate.nu, plate.rho);
    const std::vector<double> t(static_cast<std::size_t>(n), plate.h / n);
    Sec::set_layers(p, n, t.data());
    Sec::initial_tangent(p, ks);
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) {
        const double exact = i >= 3 && i < 6 ? want[i][j] * (1.0 - 1.0 / (n * n)) : want[i][j];
        EXPECT_NEAR(ks[i][j], exact, 1e-13 * want[i < 3 ? 0 : i < 6 ? 3 : 6][i < 3 ? 0 : i < 6 ? 3 : 6]) << n << " " << i << j;
      }
    EXPECT_NEAR(Sec::mass_per_area(p), ElasticShellSection::mass_per_area(plate), 1e-14);
    EXPECT_NEAR(Sec::rotary_inertia(p), ElasticShellSection::rotary_inertia(plate), 1e-15);
  }
}

// A reinforced section in pure tension past the bars' yield carries the elastic layers' stress plus the bars' yield force, and
// bars at an angle resist as their direction cosines say.
TEST(LayeredShellSection, BarsYieldAtTheirForce) {
  Sec::Params p;
  p.materials[0] = elastic(1.0e6, 0.0, 0.0);
  LayerMaterial& bars = p.materials[1];
  bars.type = static_cast<int>(LayerType::Rebar);
  bars.bar.type = static_cast<int>(UniaxialType::Steel01);
  const double fy = 4.0e5, E = 2.0e8, steel01[7] = {fy, E, 0.0, 0.0, 55.0, 0.0, 55.0};
  std::copy(steel01, steel01 + 7, bars.bar.v);
  const double t[3] = {0.1, 0.002, 0.1};
  p.material[1] = 1;
  std::vector<double> state(Sec::NSTATE, 0.0), trial(Sec::NSTATE);
  for (const double angle : {0.0, 90.0, 35.0}) {
    set_bar_angle(bars, angle);
    Sec::set_layers(p, 3, t);
    const double c = bars.c, s = bars.s, stretch = 0.004;
    // The bars' own direction stretched: e11 = c^2, e22 = s^2, e12 = 2 c s times the stretch.
    const double e[N] = {stretch * c * c, stretch * s * s, 2.0 * stretch * c * s, 0, 0, 0, 0, 0};
    double r[N], ks[N][N];
    Sec::update(p, {state.data(), 1}, {trial.data(), 1}, e, r, ks);
    const double bar = fy * t[1], plate = 1.0e6 * 0.2 * stretch;
    EXPECT_NEAR(r[0], (bar + plate) * c * c, 1e-10 * bar) << angle;
    EXPECT_NEAR(r[1], (bar + plate) * s * s, 1e-10 * bar) << angle;
    EXPECT_NEAR(r[2], (bar + plate) * c * s, 1e-10 * bar) << angle;
    for (int i = 3; i < N; ++i) EXPECT_NEAR(r[i], 0.0, 1e-10 * bar);
  }
}

// The resultants are the derivative of the work: the stiffness, coupled by unequal faces, is symmetric and the derivative of the
// resultants.
TEST(LayeredShellSection, TheTangentIsTheDerivative) {
  const auto files = reference_files("section", "LayeredShell_wall_random");
  ASSERT_EQ(files.size(), 1u);
  const ReferenceFile ref = read_reference(files[0]);
  Sec::Params p = from_reference(ref);
  p.shear = Sec::Params{}.shear;
  std::vector<double> state(Sec::NSTATE, 0.0), trial(Sec::NSTATE);
  const double e0[N] = {2e-3, 3e-3, -1e-3, 0.02, -0.03, 0.01, 1e-3, -5e-4};
  double s[N], ks[N][N], up[N], down[N], unused[N][N];
  Sec::update(p, {state.data(), 1}, {trial.data(), 1}, e0, s, ks);
  EXPECT_GT(std::fabs(ks[1][4]), 1e-3 * std::sqrt(ks[1][1] * ks[4][4])) << "unequal faces couple stretch and bending";
  for (int j = 0; j < N; ++j) {
    double e[N];
    std::copy(e0, e0 + N, e);
    const double d = j >= 3 && j < 6 ? 1e-6 : 1e-8;
    e[j] = e0[j] + d;
    Sec::update(p, {state.data(), 1}, {trial.data(), 1}, e, up, unused);
    e[j] = e0[j] - d;
    Sec::update(p, {state.data(), 1}, {trial.data(), 1}, e, down, unused);
    for (int i = 0; i < N; ++i) {
      const double size = std::sqrt(ks[i][i] * ks[j][j]);
      EXPECT_NEAR(ks[i][j], (up[i] - down[i]) / (2.0 * d), 1e-6 * size) << i << j;
      EXPECT_NEAR(ks[i][j], ks[j][i], 1e-14 * size) << i << j;
    }
  }
}

}  // namespace
