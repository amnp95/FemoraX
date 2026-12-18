// DispBeam3d through the real kernels (docs/design.md, "Beams", step 4a: explicit stages): a
// vertical cantilever of six dispBeamColumn elements (6-DOF nodes, base fixed), the section
// elastic, Linear and PDelta, 3 integration points.
//   - the force kernel equals the host reference assembly's K u (tests/common), and every force
//     kernel variant gives the same bits (atomic: to rounding);
//   - the lumped mass: rho A L on each translation, the rotary inertia on the rotations;
//   - an explicit CentralDifference run under base shaking (run_model) follows the host
//     recurrence with the reference stiffness and the compile step's lumped mass;
//   - step 4b: the matrix-free operator cK K_t + cC C + cM M, its diagonal and the ground-motion
//     mass term equal the host reference assembly (Linear and PDelta at a displaced state, lumped
//     and consistent mass, all four Rayleigh terms, the initial-stiffness variant); a Newmark run
//     with Newton under base shaking (run_model) equals host Newmark on the reference matrices.

#include <Eigen/Dense>
#include <Eigen/SparseCholesky>
#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

#include "io/support.hpp"
#include "../common/reference_assembly.hpp"
#include "../common/synthetic_models.hpp"
#include "compile/batches.hpp"
#include "compile/registry.hpp"
#include "physics/elements/force_beam_3d.hpp"
#include "physics/elements/truss_section_3d.hpp"
#include "physics/sections/fiber_section_3d.hpp"
#include "physics/sections/parallel_section.hpp"
#include "physics/sections/section_aggregator.hpp"
#include "physics/elements/disp_beam_3d.hpp"
#include "physics/sections/elastic_section_3d.hpp"
#include "exec/explicit_analysis.hpp"
#include "exec/internal_force.hpp"
#include "exec/runtime.hpp"

namespace {

namespace fs = std::filesystem;
using femorax::io::Model;

constexpr int kElems = 6;
constexpr double kH = 6.0, E = 2.5e7, A = 0.5, Iz = 0.02, Iy = 0.015, G = 1.0e7, J = 0.03, rho = 2.4;

// Nodes 1..7 along z (x = 1, y = 2), base node 1 fixed in all six DOFs.
Model cantilever(int transf) {
  Model m;
  for (int k = 0; k <= kElems; ++k) {
    m.nodes.tags.push_back(1 + k);
    m.nodes.ndf.push_back(6);
    m.nodes.coords.insert(m.nodes.coords.end(), {1.0, 2.0, kH * k / kElems});
  }
  m.materials.push_back({1, femorax::io::ElasticSection3dData{E, A, Iz, Iy, G, J}, {}});
  femorax::io::ElementGroup g;
  g.id = "column";
  g.type = femorax::io::ElementType::DispBeamColumn;
  g.material = 1;
  g.beam.transf = transf;
  g.beam.vecxz = {1.0, 0.0, 0.0};
  g.beam.points = 3;
  g.beam.density = rho;
  for (int e = 0; e < kElems; ++e) {
    g.tags.push_back(1 + e);
    g.connectivity.insert(g.connectivity.end(), {1 + e, 2 + e});
  }
  m.elements.push_back(g);
  for (int d = 1; d <= 6; ++d) {
    m.fix.node.push_back(1);
    m.fix.dof.push_back(d);
  }
  return m;
}

std::vector<double> host(const femorax::exec::Vec& v) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
  return std::vector<double>(h.data(), h.data() + h.extent(0));
}

TEST(BeamKernels, ForceEqualsTheReferenceAssemblyInEveryVariant) {
  for (const int transf : {0, 1}) {
    const Model m = cantilever(transf);
    femorax::compile::CompileOptions co;
    co.build_coloring = true;
    const auto c = femorax::compile::compile_model(m, co);
    ASSERT_EQ(c.dofs.num_equations, 6 * kElems);
    const auto ref = femorax::testing::assemble_reference(m, c);
    femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
    const auto n = static_cast<std::size_t>(c.dofs.num_equations);
    std::vector<double> u(n);
    for (std::size_t i = 0; i < n; ++i) u[i] = 1e-4 * std::sin(0.37 * static_cast<double>(i) + 0.1);
    auto hu = Kokkos::create_mirror_view(force.u);
    for (std::size_t i = 0; i < n; ++i) hu(i) = u[i];
    Kokkos::deep_copy(force.u, hu);
    Kokkos::deep_copy(force.v, 0.0);
    // The expected force: K u for Linear; for PDelta (not linear: q0 times the chord) every
    // element's own host compute, added through the batch's equation map.
    auto ku = ref.multiply(ref.K, u);
    if (transf == 1) {
      using Beam = femorax::DispBeam3d<femorax::ElasticSection3d, 3>;
      std::fill(ku.begin(), ku.end(), 0.0);
      const auto& b = c.batches[0];
      for (std::int32_t e = 0; e < b.count; ++e) {
        const auto p = b.params[static_cast<std::size_t>(b.param[e])].params<Beam>();
        double xe[2][3], ue[12], fe[12];
        for (int a = 0; a < 2; ++a) {
          const std::int32_t node = b.node[static_cast<std::size_t>(a) * b.padded + e];
          for (int dd = 0; dd < 3; ++dd) xe[a][dd] = c.coords[static_cast<std::size_t>(dd * c.dofs.num_nodes() + node)];
        }
        for (int k = 0; k < 12; ++k) {
          const std::int32_t q = b.eq[static_cast<std::size_t>(k) * b.padded + e];
          ue[k] = q >= 0 ? u[static_cast<std::size_t>(q)] : 0.0;
        }
        Beam::compute<false>(p, xe, ue, {nullptr, 1, 0}, {nullptr, 1, 0}, fe, nullptr);
        for (int k = 0; k < 12; ++k) {
          const std::int32_t q = b.eq[static_cast<std::size_t>(k) * b.padded + e];
          if (q >= 0) ku[static_cast<std::size_t>(q)] += fe[k];
        }
      }
    }
    double peak = 0.0;
    for (const double x : ku) peak = std::max(peak, std::abs(x));
    std::vector<double> first;
    // The cached settings too: a beam has no geometry cache and must recompute (a run asks for
    // cached geometry whenever the model has a cache).
    for (const char* name : {"flat_gather", "flat_gather_cached", "flat_colored", "team_gather", "team_gather_cached",
                             "flat_atomic"}) {
      femorax::exec::ForceSettings s;
      ASSERT_TRUE(femorax::exec::parse_settings(name, s));
      force.compute(s);
      const auto f = host(force.f);
      double d = 0.0;
      for (std::size_t i = 0; i < n; ++i) d = std::max(d, std::abs(f[i] - ku[i]));
      EXPECT_LE(d, 1e-12 * peak) << name;
      if (first.empty()) {
        first = f;
      } else if (std::string(name) != "flat_atomic") {
        EXPECT_EQ(f, first) << name;
      }
    }
  }
}

TEST(BeamKernels, LumpedMassHasTheTranslationsAndTheRotaryInertia) {
  const Model m = cantilever(0);
  const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
  double trans[3] = {0, 0, 0}, rot[3] = {0, 0, 0};
  for (std::int32_t node = 0; node < c.dofs.num_nodes(); ++node)
    for (int d = 0; d < 6; ++d) {
      const std::int32_t q = c.dofs.equation(node, d);
      if (q < 0) continue;
      (d < 3 ? trans[d] : rot[d - 3]) += c.lumped_mass[static_cast<std::size_t>(q)];
    }
  // The free nodes carry the whole member's mass but the base's half element.
  const double L = kH / kElems, free_length = kH - 0.5 * L;
  for (int d = 0; d < 3; ++d) EXPECT_NEAR(trans[d], rho * A * free_length, 1e-12);
  // Member along z with vecxz = x: local x = z, y = -y... local axes (x, y, z) = (Z, -Y, X).
  EXPECT_NEAR(rot[2], rho * (Iy + Iz) * free_length, 1e-12);  // torsion about global z
  EXPECT_NEAR(rot[0], rho * Iz * free_length, 1e-12);         // local z = global x
  EXPECT_NEAR(rot[1], rho * Iy * free_length, 1e-12);         // local y = -global y
}

std::string temp_file(const std::string& name) {
  const fs::path d = fs::temp_directory_path() / ("femorax_test_beam_" + std::to_string(::getpid()));
  fs::create_directories(d);
  return (d / name).string();
}

std::vector<std::vector<double>> read_rows(const std::string& file) {
  std::vector<std::vector<double>> rows;
  std::ifstream in(file);
  for (std::string line; std::getline(in, line);) {
    std::istringstream ss(line);
    std::vector<double> r;
    for (double x; ss >> x;) r.push_back(x);
    if (!r.empty()) rows.push_back(r);
  }
  return rows;
}

TEST(BeamKernels, ExplicitRunFollowsTheHostRecurrence) {
  Model m = cantilever(0);
  femorax::compile::CompileOptions co;
  co.renumbering = femorax::compile::Renumbering::Off;  // the run's numbering (RunOptions below)
  const auto c = femorax::compile::compile_model(m, co);
  const auto ref = femorax::testing::assemble_reference(m, c);
  double dt_crit = 0.0;
  {
    femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
    dt_crit = force.min_critical_dt(femorax::ExplicitScheme::CentralDifference);
  }
  const double dt = 0.5 * dt_crit;
  const int steps = 400;
  std::printf("[ cantilever: stable step %.4e (L / c = %.4e) ]\n", dt_crit, (kH / kElems) / std::sqrt(E / rho));
  // A base acceleration pulse in x, one sample per step.
  femorax::io::PathSeries ps;
  ps.tag = 1;
  ps.dt = dt;
  for (int k = 0; k <= steps + 2; ++k) {
    const double t = k * dt, T = 60 * dt;
    ps.values.push_back(t < T ? std::sin(M_PI * t / T) * std::sin(M_PI * t / T) : 0.0);
  }
  m.time_series.push_back(ps);
  m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
  femorax::io::NodeRecorder nr;
  nr.file = temp_file("disp.txt");
  nr.response = femorax::io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  nr.nodes = m.nodes.tags;
  nr.dofs = {1, 2, 3, 4, 5, 6};
  m.recorders.push_back({"d", nr, {}});
  m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
  m.process.push_back({"1", "", femorax::io::PatternStep{2}});
  femorax::io::AnalysisStep a;
  a.name = "shake";
  a.dt = dt;
  a.num_steps = steps;
  a.integrator = femorax::io::Integrator::CentralDifference;
  m.process.push_back({"2", "", a});
  femorax::exec::RunOptions o;
  o.verbose = false;
  o.renumbering = femorax::compile::Renumbering::Off;
  femorax::exec::run_model(m, o);
  const auto rows = read_rows(nr.file);
  ASSERT_EQ(rows.size(), static_cast<std::size_t>(steps));

  // Host CentralDifference (undamped, lumped): u(n+1) = 2 u(n) - u(n-1) + dt^2 (R / m), with
  // R = -K u(n) - m ag(t_n) on the x translations; from rest with u(-1) = u(0).
  const auto nq = static_cast<std::size_t>(c.dofs.num_equations);
  std::vector<double> u(nq, 0.0), um(nq, 0.0);
  double peak = 0.0, err = 0.0;
  for (int k = 0; k < steps; ++k) {
    const auto ku = ref.multiply(ref.K, u);
    std::vector<double> next(nq);
    for (std::size_t q = 0; q < nq; ++q) {
      const double mq = c.lumped_mass[q];
      double R = -ku[q];
      if (c.eq_dof[q] == 0) R -= mq * ps.values[static_cast<std::size_t>(k)];
      next[q] = 2.0 * u[q] - um[q] + dt * dt * R / mq;
    }
    um = u;
    u = next;
    for (std::int32_t node = 0; node < c.dofs.num_nodes(); ++node)
      for (int d = 0; d < 6; ++d) {
        const std::int32_t q = c.dofs.equation(node, d);
        if (q < 0) continue;
        const double run = rows[static_cast<std::size_t>(k)][static_cast<std::size_t>(1 + 6 * node + d)];
        peak = std::max(peak, std::abs(u[static_cast<std::size_t>(q)]));
        err = std::max(err, std::abs(run - u[static_cast<std::size_t>(q)]));
      }
  }
  std::printf("[ explicit cantilever against the host recurrence: %.2e of the peak %.3e ]\n", err / peak, peak);
  EXPECT_GT(peak, 0.0);
  EXPECT_LE(err, 1e-10 * peak);
}

// What beams refuse in explicit stages: Rayleigh stiffness damping, and beams without a mass of
// their own (their nodal masses do not reach the stable step yet). Implicit stages run.
TEST(BeamKernels, RefusesWhatBeamsCannotDoYet) {
  auto stage = [](femorax::io::Integrator integ) {
    femorax::io::AnalysisStep a;
    a.name = "s";
    a.dt = 1e-5;
    a.num_steps = 1;
    a.integrator = integ;
    if (integ == femorax::io::Integrator::Newmark) {
      a.type = femorax::io::AnalysisType::Transient;
      a.gamma = 0.5;
      a.beta = 0.25;
      a.algorithm = femorax::io::Algorithm::Newton;
    }
    return a;
  };
  femorax::exec::RunOptions o;
  o.verbose = false;
  {
    Model m = cantilever(0);
    m.process.push_back({"1", "", stage(femorax::io::Integrator::Newmark)});
    EXPECT_NO_THROW(femorax::exec::run_model(m, o));
  }
  {
    Model m = cantilever(0);
    femorax::io::RayleighRegion r;
    r.betaK = 1e-3;
    r.elements = m.elements[0].tags;
    m.rayleigh.push_back(r);
    m.process.push_back({"1", "", stage(femorax::io::Integrator::CentralDifference)});
    EXPECT_THROW(femorax::exec::run_model(m, o), femorax::io::ModelError);
  }
  {  // density 0 and no nodal masses: free DOFs without mass
    Model m = cantilever(0);
    m.elements[0].beam.density = 0.0;
    m.process.push_back({"1", "", stage(femorax::io::Integrator::CentralDifference)});
    EXPECT_THROW(femorax::exec::run_model(m, o), femorax::io::ModelError);
  }
}

TEST(BeamKernels, OperatorEqualsTheReferenceAssembly) {
  using femorax::exec::Vec;
  for (const int transf : {0, 1})
    for (const bool consistent : {false, true}) {
      Model m = cantilever(transf);
      m.elements[0].beam.consistent_mass = consistent;
      femorax::io::RayleighRegion r;
      r.alphaM = 0.3, r.betaK = 1e-3, r.betaKinit = 5e-4, r.betaKcomm = 2e-4;
      r.elements = m.elements[0].tags;
      m.rayleigh.push_back(r);
      const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
      const auto n = static_cast<std::size_t>(c.dofs.num_equations);
      std::vector<double> u(n), x(n);
      for (std::size_t i = 0; i < n; ++i) {
        u[i] = 2e-4 * std::sin(0.31 * static_cast<double>(i) + 0.4);
        x[i] = std::cos(0.53 * static_cast<double>(i));
      }
      const auto ref = femorax::testing::assemble_reference(m, c, u);  // K_t at u
      femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
      auto upload = [&](const std::vector<double>& h) {
        Vec d("v", n);
        auto hm = Kokkos::create_mirror_view(d);
        for (std::size_t i = 0; i < n; ++i) hm(i) = h[i];
        Kokkos::deep_copy(d, hm);
        return d;
      };
      const Vec du = upload(u), dx = upload(x), dy("y", n);
      for (const bool initial : {false, true}) {
        femorax::OperatorCoefficients k;
        k.stiffness = 1.3, k.damping = 0.7, k.mass = 2.1, k.initial = initial;
        const auto Kx = ref.multiply(initial ? ref.K0 : ref.K, x), Cx = ref.multiply(ref.C, x),
                   Mx = ref.multiply(ref.M, x);
        femorax::exec::OperatorSettings s;
        force.apply_operator(k, s, du, dx, dy);
        const auto y = host(dy);
        double d = 0.0, mm = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
          const double want = k.stiffness * Kx[i] + k.damping * Cx[i] + k.mass * Mx[i];
          d = std::max(d, std::abs(y[i] - want));
          mm = std::max(mm, std::abs(want));
        }
        EXPECT_LE(d, 1e-12 * mm) << "transf " << transf << " consistent " << consistent << " initial " << initial;
        // The diagonal.
        force.operator_diagonal(k, s, du, dy);
        const auto dg = host(dy);
        double dd = 0.0, dm = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
          const auto pos = static_cast<std::size_t>(ref.pattern.find(static_cast<std::int32_t>(i), static_cast<std::int32_t>(i)));
          const double want = k.stiffness * (initial ? ref.K0 : ref.K)[pos] + k.damping * ref.C[pos] + k.mass * ref.M[pos];
          dd = std::max(dd, std::abs(dg[i] - want));
          dm = std::max(dm, std::abs(want));
        }
        EXPECT_LE(dd, 1e-12 * dm) << "diagonal: transf " << transf << " consistent " << consistent;
        // The stored form (the beams' operator data kept from one state determination): the same
        // bits as the form that updates the element at every application.
        femorax::exec::OperatorSettings st;
        st.tangent = femorax::exec::TangentSource::Stored;
        force.enable_stored_tangents();
        force.store_tangents(du, st);
        const Vec ds("ys", n);
        force.apply_operator(k, st, du, dx, ds);
        const auto ys = host(ds);
        for (std::size_t i = 0; i < n; ++i) ASSERT_EQ(ys[i], y[i]) << "stored operator, equation " << i;
        force.operator_diagonal(k, st, du, ds);
        const auto dgs = host(ds);
        for (std::size_t i = 0; i < n; ++i) ASSERT_EQ(dgs[i], dg[i]) << "stored diagonal, equation " << i;
      }
      // M r_d, the UniformExcitation load (the base's DOFs included in r).
      for (int dir = 0; dir < 3; ++dir) {
        force.mass_times_ground(dir, femorax::exec::OperatorSettings{}, du, dy);
        const auto mr = host(dy);
        double d = 0.0, mm = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
          d = std::max(d, std::abs(mr[i] - ref.Mr[dir][i]));
          mm = std::max(mm, std::abs(ref.Mr[dir][i]));
        }
        EXPECT_LE(d, 1e-12 * mm) << "M r, direction " << dir;
      }
    }
}

// Newmark (average acceleration) with Newton, Rayleigh damping (alphaM and betaK) and a base
// pulse in x, through run_model; the host does Newmark on the reference K, C, M (Eigen LDLT).
TEST(BeamKernels, NewmarkRunFollowsTheHostRecurrence) {
  for (const bool consistent : {false, true}) {
    Model m = cantilever(0);
    m.elements[0].beam.consistent_mass = consistent;
    femorax::io::RayleighRegion r;
    r.alphaM = 0.5, r.betaK = 2e-4;
    r.elements = m.elements[0].tags;
    m.rayleigh.push_back(r);
    femorax::compile::CompileOptions co;
    co.renumbering = femorax::compile::Renumbering::Off;
    const auto c = femorax::compile::compile_model(m, co);
    const auto ref = femorax::testing::assemble_reference(m, c);
    const double dt = 1e-3;
    const int steps = 200;
    femorax::io::PathSeries ps;
    ps.tag = 1;
    ps.dt = dt;
    for (int k = 0; k <= steps + 2; ++k) {
      const double t = k * dt, T = 0.05;
      ps.values.push_back(t < T ? std::sin(M_PI * t / T) * std::sin(M_PI * t / T) : 0.0);
    }
    m.time_series.push_back(ps);
    m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
    femorax::io::NodeRecorder nr;
    nr.file = temp_file(consistent ? "newmark_c.txt" : "newmark_l.txt");
    nr.response = femorax::io::NodeResponse::Disp;
    nr.time = true;
    nr.precision = 17;
    nr.nodes = m.nodes.tags;
    nr.dofs = {1, 2, 3, 4, 5, 6};
    m.recorders.push_back({"d", nr, {}});
    m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
    m.process.push_back({"1", "", femorax::io::PatternStep{2}});
    femorax::io::AnalysisStep a;
    a.name = "shake";
    a.type = femorax::io::AnalysisType::Transient;
    a.dt = dt;
    a.num_steps = steps;
    a.integrator = femorax::io::Integrator::Newmark;
    a.gamma = 0.5;
    a.beta = 0.25;
    a.algorithm = femorax::io::Algorithm::Newton;
    a.numberer = "Plain";
    a.system = "BandGeneral";
    a.test_type = femorax::io::TestType::NormDispIncr;
    a.test_tol = 1e-14;
    a.test_max_iter = 10;
    m.process.push_back({"2", "", a});
    femorax::exec::RunOptions o;
    o.verbose = false;
    o.renumbering = femorax::compile::Renumbering::Off;
    femorax::exec::run_model(m, o);
    const auto rows = read_rows(nr.file);
    ASSERT_EQ(rows.size(), static_cast<std::size_t>(steps));

    // Host Newmark: Khat u(n+1) = p(n+1) + M (a0 u + a2 v + a3 a) + C (a1 u + a4 v + a5 a).
    const double g = 0.5, b = 0.25;
    const double a0 = 1.0 / (b * dt * dt), a1 = g / (b * dt), a2 = 1.0 / (b * dt), a3 = 1.0 / (2 * b) - 1.0,
                 a4 = g / b - 1.0, a5 = dt / 2.0 * (g / b - 2.0);
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(ref.to_eigen(ref.effective(1.0, a1, a0)));
    const auto nq = static_cast<std::size_t>(c.dofs.num_equations);
    std::vector<double> u(nq, 0.0), v(nq, 0.0), acc(nq, 0.0);
    double peak = 0.0, err = 0.0;
    for (int k = 0; k < steps; ++k) {
      std::vector<double> wm(nq), wc(nq);
      for (std::size_t q = 0; q < nq; ++q) {
        wm[q] = a0 * u[q] + a2 * v[q] + a3 * acc[q];
        wc[q] = a1 * u[q] + a4 * v[q] + a5 * acc[q];
      }
      const auto Mw = ref.multiply(ref.M, wm), Cw = ref.multiply(ref.C, wc);
      Eigen::VectorXd rhs(static_cast<Eigen::Index>(nq));
      for (std::size_t q = 0; q < nq; ++q)
        rhs[static_cast<Eigen::Index>(q)] = -ps.values[static_cast<std::size_t>(k + 1)] * ref.Mr[0][q] + Mw[q] + Cw[q];
      const Eigen::VectorXd un = ldlt.solve(rhs);
      for (std::size_t q = 0; q < nq; ++q) {
        const double unq = un[static_cast<Eigen::Index>(q)];
        const double an = a0 * (unq - u[q]) - a2 * v[q] - a3 * acc[q];
        v[q] += dt * ((1.0 - g) * acc[q] + g * an);
        acc[q] = an;
        u[q] = unq;
      }
      for (std::int32_t node = 0; node < c.dofs.num_nodes(); ++node)
        for (int d = 0; d < 6; ++d) {
          const std::int32_t q = c.dofs.equation(node, d);
          if (q < 0) continue;
          const double run = rows[static_cast<std::size_t>(k)][static_cast<std::size_t>(1 + 6 * node + d)];
          peak = std::max(peak, std::abs(u[static_cast<std::size_t>(q)]));
          err = std::max(err, std::abs(run - u[static_cast<std::size_t>(q)]));
        }
    }
    std::printf("[ Newmark cantilever (%s mass) against the host recurrence: %.2e of the peak %.3e ]\n",
                consistent ? "consistent" : "lumped", err / peak, peak);
    EXPECT_GT(peak, 0.0);
    EXPECT_LE(err, 1e-9 * peak);
  }
}

// docs/todo.md item 22: a beam whose mass sits on its nodes (density 0, Femora's export today)
// gets the same stable step as the beam with the density, when the nodal masses are the
// element masses lumped to the nodes (each element's share is then exactly its own mass).
TEST(BeamKernels, NodalMassesEnterTheStableStep) {
  const Model dense = cantilever(0);
  femorax::compile::CompileOptions co;
  co.renumbering = femorax::compile::Renumbering::Off;
  const auto cd = femorax::compile::compile_model(dense, co);
  Model light = dense;
  light.elements[0].beam.density = 0.0;
  // The element masses as nodal masses, DOF by DOF (the compile step's lumped mass of `dense`,
  // free DOFs only; the base node's are fixed).
  for (std::int32_t node = 0; node < cd.dofs.num_nodes(); ++node)
    for (int d = 0; d < 6; ++d) {
      const std::int32_t q = cd.dofs.equation(node, d);
      if (q < 0) continue;
      light.mass.node.push_back(cd.dofs.node_tag[static_cast<std::size_t>(node)]);
      light.mass.dof.push_back(d + 1);
      light.mass.value.push_back(cd.lumped_mass[static_cast<std::size_t>(q)]);
    }
  const auto cl = femorax::compile::compile_model(light, co);
  double dt_dense = 0.0, dt_light = 0.0;
  {
    femorax::exec::InternalForce f(cd, femorax::exec::GeometryCache::Auto);
    dt_dense = f.min_critical_dt(femorax::ExplicitScheme::CentralDifference);
  }
  {
    femorax::exec::InternalForce f(cl, femorax::exec::GeometryCache::Auto);
    dt_light = f.min_critical_dt(femorax::ExplicitScheme::CentralDifference);
  }
  std::printf("[ stable step: density %.6e, nodal masses %.6e ]\n", dt_dense, dt_light);
  ASSERT_TRUE(std::isfinite(dt_light));
  // The two partitions differ only at the base element (its base node is fixed: its share of
  // that node is not there in either model) and in rounding.
  EXPECT_NEAR(dt_light, dt_dense, 1e-6 * dt_dense);
  // And the run itself goes through (an explicit stage with only nodal masses on the beams).
  Model run = light;
  femorax::io::AnalysisStep a;
  a.name = "s";
  a.dt = 0.5 * dt_light;
  a.num_steps = 5;
  a.integrator = femorax::io::Integrator::CentralDifference;
  run.process.push_back({"1", "", a});
  femorax::exec::RunOptions o;
  o.verbose = false;
  EXPECT_NO_THROW(femorax::exec::run_model(run, o));
}

// The local time stepping checkpoint for beams (docs/design.md, "Beams", step 6): a steel pile
// along the centre line of an undamped 4 x 4 x 8 soil column, its 6-DOF nodes tied to the soil
// nodes in x, y, z (equalDOF), base shaking with a smooth pulse. The pile's stable step is far
// below the soil's, so LTS puts the pile and the soil around it on fine levels; LTS at the soil's
// step must follow a global run at the finest level's step.
TEST(BeamKernels, LocalTimeSteppingWithAPileInSoil) {
  femorax::testing::ColumnSpec cs;
  cs.nx = cs.ny = 4;
  cs.nz = 8;
  cs.damping = false;
  Model m = femorax::testing::soil_column(cs);
  m.equal_dof = {};
  for (auto& g : m.elements) g.body_force = {0.0, 0.0, 0.0};
  const int NX = cs.nx + 1, NY = cs.ny + 1;
  auto soil_tag = [&](int i, int j, int k) { return 1 + i + NX * (j + NY * k); };
  // The pile: nodes 10001.. at the soil's centre-line nodes, one beam per soil layer of nodes.
  m.materials.push_back({1, femorax::io::ElasticSection3dData{2.0e8, 0.05, 4.0e-4, 4.0e-4, 7.7e7, 8.0e-4}, {}});
  femorax::io::ElementGroup pile;
  pile.id = "pile";
  pile.type = femorax::io::ElementType::DispBeamColumn;
  pile.material = 1;
  pile.beam.vecxz = {1.0, 0.0, 0.0};
  pile.beam.points = 3;
  pile.beam.density = 7.8;
  for (int k = 0; k <= cs.nz; ++k) {
    const int ts = soil_tag(2, 2, k);
    std::size_t idx = 0;
    while (m.nodes.tags[idx] != ts) ++idx;
    m.nodes.tags.push_back(10001 + k);
    m.nodes.ndf.push_back(6);
    m.nodes.coords.insert(m.nodes.coords.end(), {m.nodes.coords[3 * idx], m.nodes.coords[3 * idx + 1],
                                                 m.nodes.coords[3 * idx + 2]});
    for (int d = 1; d <= 3; ++d) {
      m.equal_dof.retained.push_back(ts);
      m.equal_dof.constrained.push_back(10001 + k);
      m.equal_dof.dof.push_back(d);
    }
    if (k < cs.nz) {
      pile.tags.push_back(50001 + k);
      pile.connectivity.insert(pile.connectivity.end(), {10001 + k, 10002 + k});
    }
  }
  m.elements.push_back(pile);
  // The stable steps, and the coarse step (0.9 of the soil's).
  femorax::compile::CompileOptions co;
  co.renumbering = femorax::compile::Renumbering::Off;
  const auto c = femorax::compile::compile_model(m, co);
  double soil_dt = 1e300, pile_dt = 1e300;
  {
    femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
    const auto dts = force.element_critical_dts(femorax::ExplicitScheme::CentralDifference);
    for (std::size_t b = 0; b < dts.size(); ++b)
      for (const double x : dts[b])
        (c.batches[b].element == femorax::io::ElementType::DispBeamColumn ? pile_dt : soil_dt) =
            std::min(c.batches[b].element == femorax::io::ElementType::DispBeamColumn ? pile_dt : soil_dt, x);
  }
  const double dt = 0.9 * soil_dt;
  const int steps = 150;
  // A smooth base pulse (zero value and slope at t = 0): the start from rest is step-independent.
  auto with_motion = [&](Model mm, double step, int n, const std::string& file, bool lts,
                         femorax::exec::RunReport* rep) {
    femorax::io::PathSeries ps;
    ps.tag = 1;
    ps.dt = step;
    const double T = 40 * dt;
    for (int k = 0; k <= n + 2; ++k) {
      const double t = k * step;
      ps.values.push_back(t < T ? std::pow(std::sin(M_PI * t / T), 2) : 0.0);
    }
    mm.time_series.push_back(ps);
    mm.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
    femorax::io::NodeRecorder nr;
    nr.file = temp_file(file);
    nr.response = femorax::io::NodeResponse::Disp;
    nr.time = true;
    nr.precision = 17;
    for (int k = 0; k <= cs.nz; ++k) nr.nodes.push_back(10001 + k);  // the pile
    nr.dofs = {1, 5};                                                 // x and the rotation about y
    mm.recorders.push_back({"d", nr, {}});
    mm.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
    mm.process.push_back({"1", "", femorax::io::PatternStep{2}});
    femorax::io::AnalysisStep a;
    a.name = "shake";
    a.dt = step;
    a.num_steps = n;
    a.integrator = femorax::io::Integrator::CentralDifference;
    mm.process.push_back({"2", "", a});
    femorax::exec::RunOptions o;
    o.verbose = false;
    o.renumbering = femorax::compile::Renumbering::Off;
    o.local_time_stepping = lts;
    const auto r = femorax::exec::run_model(mm, o);
    if (rep) *rep = r;
    return read_rows(nr.file);
  };
  femorax::exec::RunReport rep;
  const auto lts = with_motion(m, dt, steps, "lts.txt", true, &rep);
  const auto& st = rep.stages.at(0);
  const int p = st.lts_substeps;
  std::printf("[ pile in soil: soil step %.4e, pile step %.4e (ratio %.1f); %d levels, %d substeps, %lld fine "
              "equations, %lld of %lld elements in the substeps, estimated gain %.2fx ]\n",
              soil_dt, pile_dt, soil_dt / pile_dt, st.lts_levels, p, static_cast<long long>(st.lts_fine_equations),
              static_cast<long long>(st.lts_substep_elements), static_cast<long long>(rep.elements), st.lts_speedup);
  ASSERT_GE(st.lts_levels, 2);
  const auto fine = with_motion(m, dt / p, steps * p, "fine.txt", false, nullptr);
  ASSERT_EQ(lts.size(), static_cast<std::size_t>(steps));
  double peak = 0.0, err = 0.0;
  for (int k = 0; k < steps; ++k) {
    const auto& a = lts[static_cast<std::size_t>(k)];
    const auto& b = fine[static_cast<std::size_t>((k + 1) * p - 1)];
    for (std::size_t col = 1; col < a.size(); col += 2) {  // x displacements
      peak = std::max(peak, std::abs(b[col]));
      err = std::max(err, std::abs(a[col] - b[col]));
    }
  }
  std::printf("[ pile x displacement, LTS at the soil's step against a global run at dt/%d: %.2e of the peak %.3e ]\n",
              p, err / peak, peak);
  EXPECT_GT(peak, 0.0);
  EXPECT_LE(err, 1e-2 * peak);  // measured 3.05e-3 (the coarse step's time discretization)

  // With Uniform damping (docs/design.md, "Local time stepping", step 4): on the soil and the
  // pile (damped sections), on the soil only, and with the pile as force-based beams (their
  // element state is linear with an elastic section). The damped elements are stiffer, so the
  // coarse step is smaller.
  for (int variant = 0; variant < 3; ++variant) {
    Model md = m;
    if (variant == 2) md.elements.back().type = femorax::io::ElementType::ForceBeamColumn;
    femorax::io::UniformDampingRegion ur;
    ur.id = "damped";
    ur.ratio = 0.05;
    ur.freq1 = 1.0 / (400.0 * dt);
    ur.freq2 = 1.0 / (8.0 * dt);
    for (const auto& g : md.elements)
      if (variant != 1 || !femorax::io::is_beam(g.type)) ur.elements.insert(ur.elements.end(), g.tags.begin(), g.tags.end());
    md.uniform.push_back(ur);
    const double dtd = 0.75 * dt;
    femorax::exec::RunReport repd;
    const auto ltsd = with_motion(md, dtd, steps, "lts_damped.txt", true, &repd);
    const int pd = repd.stages.at(0).lts_substeps;
    ASSERT_GT(pd, 1);
    const auto fined = with_motion(md, dtd / pd, steps * pd, "fine_damped.txt", false, nullptr);
    const auto undamped = with_motion(variant == 2 ? md : m, dtd, steps, "lts_undamped.txt", true, nullptr);
    double pk = 0.0, e = 0.0, effect = 0.0;
    for (int k = 0; k < steps; ++k) {
      const auto& a = ltsd[static_cast<std::size_t>(k)];
      const auto& b = fined[static_cast<std::size_t>((k + 1) * pd - 1)];
      const auto& u0 = undamped[static_cast<std::size_t>(k)];
      for (std::size_t col = 1; col < a.size(); col += 2) {
        pk = std::max(pk, std::abs(b[col]));
        e = std::max(e, std::abs(a[col] - b[col]));
        effect = std::max(effect, std::abs(a[col] - u0[col]));
      }
    }
    const char* names[3] = {"soil and pile damped", "soil only damped", "soil and a pile of force beams damped"};
    std::printf("[ pile in soil with Uniform damping (%s), %d substeps: LTS against a global run at dt/%d: %.2e of the "
                "peak %.3e; the damping changes the run by %.2e ]\n",
                names[variant], pd, pd, e / pk, pk, effect / pk);
    EXPECT_LE(e, 1e-2 * pk);
    if (variant != 2) {
      EXPECT_GT(effect, 1e-3 * pk);
    }
  }
}

// The pile of the constraints tests: a steel pile on the centre line of an undamped 4 x 4 x 8
// soil column, its nodes tied to the soil nodes by equalDOF (x, y, z) or embedded in a brick of
// which the soil node is a corner (with rot: the rotations tied to the soil's too).
Model pile_in_column(bool embedded, bool rot = false) {
  femorax::testing::ColumnSpec cs;
  cs.nx = cs.ny = 4;
  cs.nz = 8;
  cs.damping = false;
  Model m = femorax::testing::soil_column(cs);
  m.equal_dof = {};
  for (auto& g : m.elements) g.body_force = {0.0, 0.0, 0.0};
  const int NX = cs.nx + 1, NY = cs.ny + 1;
  auto soil_tag = [&](int i, int j, int k) { return 1 + i + NX * (j + NY * k); };
  m.materials.push_back({1, femorax::io::ElasticSection3dData{2.0e8, 0.05, 4.0e-4, 4.0e-4, 7.7e7, 8.0e-4}, {}});
  femorax::io::ElementGroup pile;
  pile.id = "pile";
  pile.type = femorax::io::ElementType::DispBeamColumn;
  pile.material = 1;
  pile.beam.vecxz = {1.0, 0.0, 0.0};
  pile.beam.points = 3;
  pile.beam.density = 7.8;
  for (int k = 1; k <= cs.nz; ++k) {
    const int ts = soil_tag(2, 2, k);
    std::size_t idx = 0;
    while (m.nodes.tags[idx] != ts) ++idx;
    m.nodes.tags.push_back(10000 + k);
    m.nodes.ndf.push_back(6);
    m.nodes.coords.insert(m.nodes.coords.end(), {m.nodes.coords[3 * idx], m.nodes.coords[3 * idx + 1],
                                                 m.nodes.coords[3 * idx + 2]});
    if (embedded) {
      // A brick that has the soil node as a corner.
      int host = -1;
      for (const auto& g : m.elements) {
        if (g.type != femorax::io::ElementType::StdBrick) continue;
        for (std::size_t e = 0; e < g.size() && host < 0; ++e)
          for (int a = 0; a < 8; ++a)
            if (g.connectivity[8 * e + static_cast<std::size_t>(a)] == ts) host = g.tags[e];
        if (host >= 0) break;
      }
      m.embedded_nodes.push_back({10000 + k, host, rot});
    } else {
      for (int d = 1; d <= 3; ++d) {
        m.equal_dof.retained.push_back(ts);
        m.equal_dof.constrained.push_back(10000 + k);
        m.equal_dof.dof.push_back(d);
      }
    }
    if (k < cs.nz) {
      pile.tags.push_back(50000 + k);
      pile.connectivity.insert(pile.connectivity.end(), {10000 + k, 10001 + k});
    }
  }
  m.elements.push_back(pile);
  return m;
}

// Constraints step 2 (docs/design.md, "Exact constraints u = T q"): the pile tied into the soil
// column by embedded nodes (each pile node in a brick of which its soil node is a corner, so the
// weights are one at that corner and zero elsewhere) runs as the same pile tied by equalDOF, to
// rounding: an explicit CentralDifference run under base shaking, the pile's x displacements.
TEST(BeamKernels, EmbeddedPileRunsAsTheEqualDofPile) {
  auto pile_model = [](bool embedded) { return pile_in_column(embedded); };
  auto run_it = [&](Model mm, const std::string& file, double dt, int n, bool implicit = false) {
    femorax::io::PathSeries ps;
    ps.tag = 1;
    ps.dt = dt;
    const double T = 40 * dt;
    for (int k = 0; k <= n + 2; ++k) {
      const double t = k * dt;
      ps.values.push_back(t < T ? std::pow(std::sin(M_PI * t / T), 2) : 0.0);
    }
    mm.time_series.push_back(ps);
    mm.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
    femorax::io::NodeRecorder nr;
    nr.file = temp_file(file);
    nr.response = femorax::io::NodeResponse::Disp;
    nr.time = true;
    nr.precision = 17;
    for (int k = 1; k <= 8; ++k) nr.nodes.push_back(10000 + k);
    nr.dofs = {1, 5};
    mm.recorders.push_back({"d", nr, {}});
    mm.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
    mm.process.push_back({"1", "", femorax::io::PatternStep{2}});
    femorax::io::AnalysisStep a;
    a.name = "shake";
    a.dt = dt;
    a.num_steps = n;
    a.integrator = femorax::io::Integrator::CentralDifference;
    if (implicit) {
      a.type = femorax::io::AnalysisType::Transient;
      a.integrator = femorax::io::Integrator::Newmark;
      a.gamma = 0.5;
      a.beta = 0.25;
      a.algorithm = femorax::io::Algorithm::Newton;
      a.numberer = "Plain";
      a.system = "BandGeneral";
      a.test_type = femorax::io::TestType::NormDispIncr;
      a.test_tol = 1e-14;
      a.test_max_iter = 10;
    }
    mm.process.push_back({"2", "", a});
    femorax::exec::RunOptions o;
    o.verbose = false;
    femorax::exec::run_model(mm, o);
    return read_rows(nr.file);
  };
  const Model tied = pile_model(false), emb = pile_model(true);
  ASSERT_EQ(emb.embedded_nodes.size(), 8u);
  double dt = 0.0;
  {
    const auto c = femorax::compile::compile_model(tied, femorax::compile::CompileOptions{});
    femorax::exec::InternalForce f(c, femorax::exec::GeometryCache::Auto);
    dt = 0.5 * f.min_critical_dt(femorax::ExplicitScheme::CentralDifference);
  }
  const int steps = 300;
  const auto a = run_it(tied, "tied.txt", dt, steps), b = run_it(emb, "embedded.txt", dt, steps);
  ASSERT_EQ(a.size(), b.size());
  double peak = 0.0, err = 0.0;
  for (std::size_t k = 0; k < a.size(); ++k)
    for (std::size_t col = 1; col < a[k].size(); col += 2) {
      peak = std::max(peak, std::abs(a[k][col]));
      err = std::max(err, std::abs(a[k][col] - b[k][col]));
    }
  std::printf("[ embedded pile against the equalDOF pile (explicit, %d steps): %.2e of the peak %.3e ]\n", steps,
              err / peak, peak);
  EXPECT_GT(peak, 0.0);
  EXPECT_LE(err, 1e-10 * peak);
  // Implicit (Newmark, Newton, the matrix-free operator with the slots expanded and contracted).
  const int isteps = 40;
  const double idt = 4 * dt;
  const auto ai = run_it(tied, "tied_i.txt", idt, isteps, true), bi = run_it(emb, "embedded_i.txt", idt, isteps, true);
  ASSERT_EQ(ai.size(), bi.size());
  double ipeak = 0.0, ierr = 0.0;
  for (std::size_t k = 0; k < ai.size(); ++k)
    for (std::size_t col = 1; col < ai[k].size(); col += 2) {
      ipeak = std::max(ipeak, std::abs(ai[k][col]));
      ierr = std::max(ierr, std::abs(ai[k][col] - bi[k][col]));
    }
  std::printf("[ embedded pile against the equalDOF pile (Newmark, %d steps): %.2e of the peak %.3e ]\n", isteps,
              ierr / ipeak, ipeak);
  EXPECT_GT(ipeak, 0.0);
  EXPECT_LE(ierr, 1e-9 * ipeak);
}

// Constraints step 3 (docs/design.md, "Exact constraints u = T q"): the block masses of rigid
// links and diaphragms. A one-storey frame: four columns (two dispBeamColumn elements each,
// bases fixed) whose tops are slaves of a rigid diaphragm (perp 3) with its master off the
// centre (the floor's mass and rotary inertia on it; its uz, rx, ry fixed), and an eccentric
// mass hung on a rigid link (beam) off one column top, itself a diaphragm slave (a chain).
Model diaphragm_frame() {
  Model m;
  const double a = 2.0, b = 1.5, h = 3.0;
  const double xy[4][2] = {{-a, -b}, {a, -b}, {a, b}, {-a, b}};
  auto node = [&](std::int32_t tag, double x, double y, double z) {
    m.nodes.tags.push_back(tag);
    m.nodes.ndf.push_back(6);
    m.nodes.coords.insert(m.nodes.coords.end(), {x, y, z});
  };
  m.materials.push_back({1, femorax::io::ElasticSection3dData{2.0e8, 0.05, 4.0e-4, 3.0e-4, 7.7e7, 6.0e-4}, {}});
  femorax::io::ElementGroup g;
  g.id = "columns";
  g.type = femorax::io::ElementType::DispBeamColumn;
  g.material = 1;
  g.beam.vecxz = {1.0, 0.0, 0.0};
  g.beam.points = 3;
  g.beam.density = 7.8;
  for (int c = 0; c < 4; ++c) {
    for (int k = 0; k < 3; ++k) node(10 * (c + 1) + k, xy[c][0], xy[c][1], h * k / 2);
    for (int d = 1; d <= 6; ++d) {
      m.fix.node.push_back(10 * (c + 1));
      m.fix.dof.push_back(d);
    }
    for (int e = 0; e < 2; ++e) {
      g.tags.push_back(10 * (c + 1) + e);
      g.connectivity.insert(g.connectivity.end(), {10 * (c + 1) + e, 10 * (c + 1) + e + 1});
    }
  }
  m.elements.push_back(g);
  node(100, 0.3, -0.2, h);  // the diaphragm's master, off the centre
  femorax::io::RigidDiaphragm dg;
  dg.perp = 3;
  dg.master = 100;
  dg.slaves = {12, 22, 32, 42};
  m.rigid_diaphragms.push_back(dg);
  for (int d : {3, 4, 5}) {
    m.fix.node.push_back(100);
    m.fix.dof.push_back(d);
  }
  auto mass = [&](std::int32_t n, int d, double v) {
    m.mass.node.push_back(n);
    m.mass.dof.push_back(d);
    m.mass.value.push_back(v);
  };
  mass(100, 1, 40.0);
  mass(100, 2, 40.0);
  mass(100, 6, 40.0 * (4 * a * a + 4 * b * b) / 12.0);
  node(200, a + 0.8, b, h + 0.5);  // the eccentric mass, rigidly linked to column top 32
  m.rigid_links.push_back({"beam", 32, 200});
  for (int d = 1; d <= 3; ++d) mass(200, d, 6.0);
  for (int d = 4; d <= 6; ++d) mass(200, d, 0.5);
  return m;
}

TEST(BeamKernels, RigidMassBlocksAreTheOperatorsExactMass) {
  const Model m = diaphragm_frame();
  const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
  const auto& mb = c.mass_blocks;
  ASSERT_GE(mb.count(), 1u);
  femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
  const auto n = static_cast<std::size_t>(c.dofs.num_equations);
  femorax::exec::Vec x("x", n), y("y", n), u0("u0", n);
  // Column j of the operator's mass (the elements' lumped mass and the nodal masses on the
  // slots, contracted: T^T M T exactly) against the explicit stage's masses.
  std::vector<std::int32_t> block_of(n, -1), pos(n, -1);
  for (std::size_t k = 0; k < mb.count(); ++k)
    for (auto i = mb.start[k]; i < mb.start[k + 1]; ++i) {
      block_of[static_cast<std::size_t>(mb.eq[static_cast<std::size_t>(i)])] = static_cast<std::int32_t>(k);
      pos[static_cast<std::size_t>(mb.eq[static_cast<std::size_t>(i)])] = i - mb.start[k];
    }
  double peak = 0.0, worst = 0.0;
  for (std::size_t j = 0; j < n; ++j) {
    Kokkos::deep_copy(x, 0.0);
    Kokkos::deep_copy(Kokkos::subview(x, j), 1.0);
    force.apply_operator({0.0, 0.0, 1.0}, femorax::exec::OperatorSettings{}, u0, x, y);
    const auto col = host(y);
    for (std::size_t i = 0; i < n; ++i) {
      double expect = 0.0;
      if (i == j) expect = c.lumped_mass[i];
      if (block_of[i] >= 0 && block_of[i] == block_of[j]) {
        const auto k = static_cast<std::size_t>(block_of[i]);
        const auto nb = mb.start[k + 1] - mb.start[k];
        expect = mb.M[static_cast<std::size_t>(mb.offset[k] + pos[i] * nb + pos[j])];
      }
      peak = std::max(peak, std::abs(expect));
      worst = std::max(worst, std::abs(col[i] - expect));
    }
  }
  std::printf("[ %zu mass blocks (%d equations); the explicit masses against T^T M T: %.2e of the largest ]\n",
              mb.count(), mb.start.back(), worst / peak);
  EXPECT_LE(worst, 1e-13 * peak);
  // The coupling the lever arms give: the master's translations and its rotation.
  double off = 0.0;
  for (std::size_t k = 0; k < mb.count(); ++k) {
    const auto nb = mb.start[k + 1] - mb.start[k];
    for (int i = 0; i < nb; ++i)
      for (int j = 0; j < nb; ++j)
        if (i != j) off = std::max(off, std::abs(mb.M[static_cast<std::size_t>(mb.offset[k] + i * nb + j)]));
  }
  EXPECT_GT(off, 1.0);
}

TEST(BeamKernels, RigidDiaphragmFrameExplicitFollowsNewmark) {
  auto run_it = [&](const std::string& file, femorax::io::Integrator integ, double dt, int n) {
    Model mm = diaphragm_frame();
    femorax::io::PathSeries ps;
    ps.tag = 1;
    ps.dt = 1e-3;
    for (int k = 0; k <= 400; ++k) {
      const double t = k * 1e-3;
      ps.values.push_back(t < 0.1 ? 3.0 * std::pow(std::sin(M_PI * t / 0.1), 2) : 0.0);
    }
    mm.time_series.push_back(ps);
    mm.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
    femorax::io::NodeRecorder nr;
    nr.file = temp_file(file);
    nr.response = femorax::io::NodeResponse::Disp;
    nr.time = true;
    nr.precision = 17;
    nr.nodes = {100, 200, 22};
    nr.dofs = {1, 2, 6};
    mm.recorders.push_back({"d", nr, {}});
    mm.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
    mm.process.push_back({"1", "", femorax::io::PatternStep{2}});
    femorax::io::AnalysisStep a;
    a.name = "shake";
    a.dt = dt;
    a.num_steps = n;
    a.integrator = integ;
    if (integ == femorax::io::Integrator::Newmark) {
      a.type = femorax::io::AnalysisType::Transient;
      a.gamma = 0.5;
      a.beta = 0.25;
      a.algorithm = femorax::io::Algorithm::Newton;
      a.numberer = "Plain";
      a.system = "BandGeneral";
      a.test_type = femorax::io::TestType::NormDispIncr;
      a.test_tol = 1e-14;
      a.test_max_iter = 10;
    }
    mm.process.push_back({"2", "", a});
    femorax::exec::RunOptions o;
    o.verbose = false;
    femorax::exec::run_model(mm, o);
    return read_rows(nr.file);
  };
  double dt = 0.0;
  {
    const auto c = femorax::compile::compile_model(diaphragm_frame(), femorax::compile::CompileOptions{});
    femorax::exec::InternalForce f(c, femorax::exec::GeometryCache::Auto);
    dt = 0.5 * f.min_critical_dt(femorax::ExplicitScheme::CentralDifference);
  }
  const double T = 0.25;
  const int steps = static_cast<int>(T / dt);
  const auto ref = run_it("frame_newmark.txt", femorax::io::Integrator::Newmark, dt, steps);
  for (const auto integ : {femorax::io::Integrator::CentralDifference, femorax::io::Integrator::ExplicitDifference}) {
    const auto r = run_it("frame_explicit.txt", integ, dt, steps);
    ASSERT_EQ(r.size(), ref.size());
    double peak = 0.0, err = 0.0, rot = 0.0;
    for (std::size_t k = 0; k < r.size(); ++k)
      for (std::size_t col = 1; col < r[k].size(); ++col) {
        peak = std::max(peak, std::abs(ref[k][col]));
        err = std::max(err, std::abs(r[k][col] - ref[k][col]));
      }
    for (const auto& row : ref) rot = std::max(rot, std::abs(row[3]));  // the master's rotation
    std::printf("[ diaphragm frame, %s against Newmark (%d steps of %.3e): %.2e of the peak %.3e; twist %.2e ]\n",
                integ == femorax::io::Integrator::CentralDifference ? "CentralDifference" : "ExplicitDifference", steps,
                dt, err / peak, peak, rot);
    EXPECT_GT(rot, 1e-3 * peak);  // the eccentric mass twists the floor
    EXPECT_LE(err, 2e-4 * peak);
  }
}

// The embedded pile with its rotations tied to the soil's (-rot: half the curl of the host
// brick's displacement), constraints step 4 (docs/design.md, "Exact constraints u = T q"):
//   - the explicit lumped mass dominates the exact T^T M T of the implicit operator (their
//     difference is positive semidefinite), so the explicit stable step stays an upper bound;
//   - the ground mass is the translational mass alone (the pile's rotary inertia takes no
//     ground load);
//   - CentralDifference at half the stable step follows Newmark (whose mass is exact).
std::vector<std::vector<double>> run_pile(Model mm, const std::string& file, double dt, int n, femorax::io::Integrator integ) {
  femorax::io::PathSeries ps;
  ps.tag = 1;
  ps.dt = 1e-3;
  for (int k = 0; k <= 400; ++k) {
    const double t = k * 1e-3;
    ps.values.push_back(t < 0.05 ? std::pow(std::sin(M_PI * t / 0.05), 2) : 0.0);
  }
  mm.time_series.push_back(ps);
  mm.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
  femorax::io::NodeRecorder nr;
  nr.file = temp_file(file);
  nr.response = femorax::io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  for (int k = 1; k <= 8; ++k) nr.nodes.push_back(10000 + k);
  nr.dofs = {1, 5};
  mm.recorders.push_back({"d", nr, {}});
  mm.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
  mm.process.push_back({"1", "", femorax::io::PatternStep{2}});
  femorax::io::AnalysisStep a;
  a.name = "shake";
  a.dt = dt;
  a.num_steps = n;
  a.integrator = integ;
  if (integ == femorax::io::Integrator::Newmark) {
    a.type = femorax::io::AnalysisType::Transient;
    a.gamma = 0.5;
    a.beta = 0.25;
    a.algorithm = femorax::io::Algorithm::Newton;
    a.numberer = "Plain";
    a.system = "BandGeneral";
    a.test_type = femorax::io::TestType::NormDispIncr;
    a.test_tol = 1e-14;
    a.test_max_iter = 10;
  }
  mm.process.push_back({"2", "", a});
  femorax::exec::RunOptions o;
  o.verbose = false;
  femorax::exec::run_model(mm, o);
  return read_rows(nr.file);
}

TEST(BeamKernels, EmbeddedRotationTieLumpsADominantMass) {
  const Model m = pile_in_column(true, true);
  const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
  const auto n = static_cast<std::size_t>(c.dofs.num_equations);
  EXPECT_EQ(c.mass_blocks.count(), 0u);
  femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
  femorax::exec::Vec x("x", n), y("y", n), u0("u0", n);
  Eigen::MatrixXd D = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
  double mmax = 0.0;
  for (std::size_t j = 0; j < n; ++j) {
    Kokkos::deep_copy(x, 0.0);
    Kokkos::deep_copy(Kokkos::subview(x, j), 1.0);
    force.apply_operator({0.0, 0.0, 1.0}, femorax::exec::OperatorSettings{}, u0, x, y);
    const auto col = host(y);
    for (std::size_t i = 0; i < n; ++i) D(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = -col[i];
    D(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(j)) += c.lumped_mass[j];
    mmax = std::max(mmax, c.lumped_mass[j]);
  }
  const Eigen::MatrixXd Ds = 0.5 * (D + D.transpose());
  const double lmin = Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(Ds, Eigen::EigenvaluesOnly).eigenvalues().minCoeff();
  // The rotary inertia the lumping puts on translations, and the ground mass without it.
  double lumped = 0.0, ground = 0.0, translational = 0.0;
  for (std::size_t q = 0; q < n; ++q) {
    if (c.eq_dof[q] != 0) continue;
    lumped += c.lumped_mass[q];
    ground += c.ground_mass[q];
  }
  {
    const auto cr = femorax::compile::compile_model(pile_in_column(true, false), femorax::compile::CompileOptions{});
    for (std::size_t q = 0; q < n; ++q)
      if (cr.eq_dof[q] == 0) translational += cr.lumped_mass[q];
  }
  std::printf("[ rotation tie: smallest eigenvalue of lumped - exact %.2e (largest mass %.3e); x mass %.6e lumped, "
              "%.6e ground, %.6e without the tie ]\n",
              lmin, mmax, lumped, ground, translational);
  EXPECT_GE(lmin, -1e-12 * mmax);
  EXPECT_GT(lumped, translational);                    // the rotary inertia is kept
  EXPECT_NEAR(ground, translational, 1e-12 * ground);  // and takes no ground load

  const double dt = 0.5 * force.min_critical_dt(femorax::ExplicitScheme::CentralDifference);
  const int steps = static_cast<int>(0.04 / dt);
  const auto ref = run_pile(m, "rot_newmark.txt", dt, steps, femorax::io::Integrator::Newmark);
  const auto r = run_pile(m, "rot_cd.txt", dt, steps, femorax::io::Integrator::CentralDifference);
  ASSERT_EQ(r.size(), ref.size());
  double peak = 0.0, err = 0.0, rpeak = 0.0, rerr = 0.0;
  for (std::size_t k = 0; k < r.size(); ++k)
    for (std::size_t col = 1; col < r[k].size(); col += 2) {
      peak = std::max(peak, std::abs(ref[k][col]));
      err = std::max(err, std::abs(r[k][col] - ref[k][col]));
      rpeak = std::max(rpeak, std::abs(ref[k][col + 1]));
      rerr = std::max(rerr, std::abs(r[k][col + 1] - ref[k][col + 1]));
    }
  std::printf("[ pile with the rotation tie, CentralDifference against Newmark (%d steps): displacement %.2e of %.3e, "
              "rotation %.2e of %.3e ]\n",
              steps, err / peak, peak, rerr / rpeak, rpeak);
  EXPECT_GT(rpeak, 0.0);
  EXPECT_LE(err, 1e-3 * peak);
  EXPECT_LE(rerr, 1e-2 * rpeak);
}

// Local time stepping with embedded nodes (docs/design.md, "Exact constraints u = T q"): a constraint
// group sits in one level (an element on a constrained DOF takes the levels of its row's
// equations); the pile tied into the soil by embedded nodes, translations and the rotation tie,
// under LTS at 0.9 of the soil's step follows a global run at the finest level's step.
TEST(BeamKernels, LocalTimeSteppingWithAnEmbeddedPile) {
  for (const bool rot : {false, true}) {
    SCOPED_TRACE(rot ? "rot" : "translations");
    const Model m = pile_in_column(true, rot);
    femorax::compile::CompileOptions co;
    co.renumbering = femorax::compile::Renumbering::Off;
    const auto c = femorax::compile::compile_model(m, co);
    double soil_dt = 1e300;
    {
      femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
      const auto dts = force.element_critical_dts(femorax::ExplicitScheme::CentralDifference);
      for (std::size_t b = 0; b < dts.size(); ++b)
        if (c.batches[b].element != femorax::io::ElementType::DispBeamColumn)
          for (const double x : dts[b]) soil_dt = std::min(soil_dt, x);
    }
    const double dt = 0.9 * soil_dt;
    const int steps = 150;
    auto run_it = [&](double step, int n, const std::string& file, bool lts, femorax::exec::RunReport* rep) {
      Model mm = m;
      femorax::io::PathSeries ps;
      ps.tag = 1;
      ps.dt = step;
      const double T = 40 * dt;
      for (int k = 0; k <= n + 2; ++k) {
        const double t = k * step;
        ps.values.push_back(t < T ? std::pow(std::sin(M_PI * t / T), 2) : 0.0);
      }
      mm.time_series.push_back(ps);
      mm.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
      femorax::io::NodeRecorder nr;
      nr.file = temp_file(file);
      nr.response = femorax::io::NodeResponse::Disp;
      nr.time = true;
      nr.precision = 17;
      for (int k = 1; k <= 8; ++k) nr.nodes.push_back(10000 + k);
      nr.dofs = {1, 5};
      mm.recorders.push_back({"d", nr, {}});
      mm.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
      mm.process.push_back({"1", "", femorax::io::PatternStep{2}});
      femorax::io::AnalysisStep a;
      a.name = "shake";
      a.dt = step;
      a.num_steps = n;
      a.integrator = femorax::io::Integrator::CentralDifference;
      mm.process.push_back({"2", "", a});
      femorax::exec::RunOptions o;
      o.verbose = false;
      o.renumbering = femorax::compile::Renumbering::Off;
      o.local_time_stepping = lts;
      const auto r = femorax::exec::run_model(mm, o);
      if (rep) *rep = r;
      return read_rows(nr.file);
    };
    femorax::exec::RunReport rep;
    const auto lts = run_it(dt, steps, "emb_lts.txt", true, &rep);
    const auto& st = rep.stages.at(0);
    const int p = st.lts_substeps;
    ASSERT_GE(st.lts_levels, 2);
    const auto fine = run_it(dt / p, steps * p, "emb_fine.txt", false, nullptr);
    ASSERT_EQ(lts.size(), static_cast<std::size_t>(steps));
    double peak = 0.0, err = 0.0;
    for (int k = 0; k < steps; ++k) {
      const auto& a = lts[static_cast<std::size_t>(k)];
      const auto& b = fine[static_cast<std::size_t>((k + 1) * p - 1)];
      for (std::size_t col = 1; col < a.size(); col += 2) {
        peak = std::max(peak, std::abs(b[col]));
        err = std::max(err, std::abs(a[col] - b[col]));
      }
    }
    std::printf("[ embedded pile%s under LTS: %d levels, %d substeps, %lld of %lld elements in the substeps (gain "
                "%.2fx); against a global run at dt/%d: %.2e of the peak %.3e ]\n",
                rot ? " (rot)" : "", st.lts_levels, p, static_cast<long long>(st.lts_substep_elements),
                static_cast<long long>(rep.elements), st.lts_speedup, p, err / peak, peak);
    EXPECT_GT(peak, 0.0);
    EXPECT_LE(err, 1e-2 * peak);
  }
}

// The force-based beam through the kernels (docs/design.md, "Beams: the force-based beam", step 3):
// the elastic cantilever of six forceBeamColumn elements (5 Lobatto points) runs as the same
// cantilever of dispBeamColumn elements (the two have the same stiffness and mass for an elastic
// prismatic member): CentralDifference and Newmark under base shaking with Rayleigh damping.
TEST(BeamKernels, ForceBeamCantileverRunsAsTheDisplacementBeam) {
  for (const int transf : {0, 1}) {
    for (const bool implicit : {false, true}) {
      SCOPED_TRACE(std::string(transf ? "PDelta" : "Linear") + (implicit ? " Newmark" : " CentralDifference"));
      auto run_it = [&](femorax::io::ElementType type, const std::string& file, int fiber = 0) {
        Model m = cantilever(transf);
        for (auto& g : m.elements) {
          g.type = type;
          g.beam.points = type == femorax::io::ElementType::ForceBeamColumn ? 5 : 3;
        }
        if (fiber) {
          // Four elastic fibers of area A / 4 at (+-sqrt(Iz / A), +-sqrt(Iy / A)): the same EA, EIz,
          // EIy as the elastic section, and GJ its torsion.
          femorax::io::FiberSection3dData fs;
          fs.GJ = G * J;
          fs.materials.push_back({0, {E, E, 0, 0, 0, 0, 0}});
          for (const double sy : {-1.0, 1.0})
            for (const double sz : {-1.0, 1.0}) {
              fs.fibers.insert(fs.fibers.end(), {sy * std::sqrt(Iz / A), sz * std::sqrt(Iy / A), A / 4});
              fs.material.push_back(0);
            }
          // more fibers than the smallest size class: fibers without area change nothing
          for (int k = 4; k < fiber; ++k) {
            fs.fibers.insert(fs.fibers.end(), {0.01 * k, -0.02 * k, 0.0});
            fs.material.push_back(0);
          }
          m.materials[0].data = fs;
        }
        femorax::io::RayleighRegion rr;
        rr.alphaM = 0.4;
        for (const auto& g : m.elements) rr.elements.insert(rr.elements.end(), g.tags.begin(), g.tags.end());
        m.rayleigh.push_back(rr);
        double dt;
        {
          const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
          femorax::exec::InternalForce f(c, femorax::exec::GeometryCache::Auto);
          dt = 0.5 * f.min_critical_dt(femorax::ExplicitScheme::CentralDifference);
        }
        if (implicit) dt *= 4.0;
        const int n = 300;
        femorax::io::PathSeries ps;
        ps.tag = 1;
        ps.dt = dt;
        for (int k = 0; k <= n + 2; ++k) {
          const double t = k * dt;
          ps.values.push_back(t < 60 * dt ? std::pow(std::sin(M_PI * t / (60 * dt)), 2) : 0.0);
        }
        m.time_series.push_back(ps);
        m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
        femorax::io::NodeRecorder nr;
        nr.file = temp_file(file);
        nr.response = femorax::io::NodeResponse::Disp;
        nr.time = true;
        nr.precision = 17;
        for (int k = 2; k <= kElems + 1; ++k) nr.nodes.push_back(k);
        nr.dofs = {1, 2, 5};
        m.recorders.push_back({"d", nr, {}});
        m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
        m.process.push_back({"1", "", femorax::io::PatternStep{2}});
        femorax::io::AnalysisStep a;
        a.name = "shake";
        a.dt = dt;
        a.num_steps = n;
        a.integrator = femorax::io::Integrator::CentralDifference;
        if (implicit) {
          a.type = femorax::io::AnalysisType::Transient;
          a.integrator = femorax::io::Integrator::Newmark;
          a.gamma = 0.5;
          a.beta = 0.25;
          a.algorithm = femorax::io::Algorithm::Newton;
          a.numberer = "Plain";
          a.system = "BandGeneral";
          a.test_type = femorax::io::TestType::NormDispIncr;
          a.test_tol = 1e-14;
          a.test_max_iter = 10;
        }
        m.process.push_back({"2", "", a});
        femorax::exec::RunOptions o;
        o.verbose = false;
        femorax::exec::run_model(m, o);
        return read_rows(nr.file);
      };
      const auto d = run_it(femorax::io::ElementType::DispBeamColumn, "cant_disp.txt");
      const auto f = run_it(femorax::io::ElementType::ForceBeamColumn, "cant_force.txt");
      ASSERT_EQ(d.size(), f.size());
      double peak = 0.0, err = 0.0;
      for (std::size_t k = 0; k < d.size(); ++k)
        for (std::size_t col = 1; col < d[k].size(); ++col) {
          peak = std::max(peak, std::abs(d[k][col]));
          err = std::max(err, std::abs(d[k][col] - f[k][col]));
        }
      std::printf("[ force-beam cantilever (%s, %s) against the displacement beam: %.2e of the peak %.3e ]\n",
                  transf ? "PDelta" : "Linear", implicit ? "Newmark" : "CentralDifference", err / peak, peak);
      EXPECT_GT(peak, 0.0);
      EXPECT_LE(err, 1e-10 * peak);
      // The same members with a fiber section of elastic fibers (docs/design.md, "Fiber sections
      // and uniaxial materials", step 4): the fiber state allocated, updated and committed by the
      // kernels, the section's parameters on the device.
      const auto df = run_it(femorax::io::ElementType::DispBeamColumn, "cant_disp_fiber.txt", 4);
      const auto ff = run_it(femorax::io::ElementType::ForceBeamColumn, "cant_force_fiber.txt", 4);
      // 48 fibers: the size class 128 (the same four, and 44 without area).
      const auto d48 = run_it(femorax::io::ElementType::DispBeamColumn, "cant_disp_fiber48.txt", 48);
      const auto f48 = run_it(femorax::io::ElementType::ForceBeamColumn, "cant_force_fiber48.txt", 48);
      ASSERT_EQ(d.size(), d48.size());
      ASSERT_EQ(d.size(), f48.size());
      for (std::size_t k = 0; k < d.size(); ++k)
        for (std::size_t col = 1; col < d[k].size(); ++col) {
          EXPECT_LE(std::abs(d48[k][col] - d[k][col]), 1e-9 * peak);
          EXPECT_LE(std::abs(f48[k][col] - f[k][col]), 1e-9 * peak);
        }
      ASSERT_EQ(d.size(), df.size());
      ASSERT_EQ(d.size(), ff.size());
      double err_d = 0.0, err_f = 0.0;
      for (std::size_t k = 0; k < d.size(); ++k)
        for (std::size_t col = 1; col < d[k].size(); ++col) {
          err_d = std::max(err_d, std::abs(d[k][col] - df[k][col]));
          err_f = std::max(err_f, std::abs(f[k][col] - ff[k][col]));
        }
      std::printf("[ fiber-section cantilever (%s, %s) against the elastic section: displacement beam %.2e, force "
                  "beam %.2e of the peak ]\n",
                  transf ? "PDelta" : "Linear", implicit ? "Newmark" : "CentralDifference", err_d / peak, err_f / peak);
      EXPECT_LE(err_d, 1e-9 * peak);
      EXPECT_LE(err_f, 1e-9 * peak);
    }
  }
}

// A yielding member through the kernels (docs/design.md, "Fiber sections and uniaxial materials",
// step 4): the cantilever with a Steel01 fiber section under a base pulse strong enough to yield
// it, CentralDifference through run_model, against a host recurrence that calls the element's own
// physics (compute<false> from its committed state, committed after every step). Both beams,
// Linear and PDelta.
template <class Beam, class Entry>
void yielding_cantilever(femorax::io::ElementType type, int points, int transf, double fy_fraction) {
  using Sec = femorax::FiberSection3d<32>;
  Model m = cantilever(transf);
  for (auto& g : m.elements) {
    g.type = type;
    g.beam.points = points;
  }
  // A 0.5 x 1.0 rectangle of 4 x 6 Steel01 fibers (yield strain set below).
  femorax::io::FiberSection3dData fs;
  fs.GJ = G * J;
  const double ey = 1.0e-6 * fy_fraction;
  fs.materials.push_back({1, {E * ey, E, 0.02, 0.0, 55.0, 0.0, 55.0}});
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 6; ++j) {
      fs.fibers.insert(fs.fibers.end(), {-0.25 + (i + 0.5) * 0.125, -0.5 + (j + 0.5) / 6.0, 0.125 / 6.0});
      fs.material.push_back(0);
    }
  m.materials[0].data = fs;
  femorax::compile::CompileOptions co;
  co.renumbering = femorax::compile::Renumbering::Off;
  const auto c = femorax::compile::compile_model(m, co);
  double dt;
  {
    femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
    dt = 0.5 * force.min_critical_dt(femorax::ExplicitScheme::CentralDifference);
  }
  const int steps = 400;
  femorax::io::PathSeries ps;
  ps.tag = 1;
  ps.dt = dt;
  for (int k = 0; k <= steps + 2; ++k) {
    const double t = k * dt, T = 120 * dt;
    ps.values.push_back(t < T ? std::sin(2 * M_PI * t / T) * std::sin(M_PI * t / T) : 0.0);  // a full cycle
  }
  m.time_series.push_back(ps);
  m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
  femorax::io::NodeRecorder nr;
  nr.file = temp_file("yield_disp.txt");
  nr.response = femorax::io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  nr.nodes = m.nodes.tags;
  nr.dofs = {1, 2, 3, 4, 5, 6};
  m.recorders.push_back({"d", nr, {}});
  m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
  m.process.push_back({"1", "", femorax::io::PatternStep{2}});
  femorax::io::AnalysisStep a;
  a.name = "shake";
  a.dt = dt;
  a.num_steps = steps;
  a.integrator = femorax::io::Integrator::CentralDifference;
  m.process.push_back({"2", "", a});
  femorax::exec::RunOptions o;
  o.verbose = false;
  o.renumbering = femorax::compile::Renumbering::Off;
  femorax::exec::run_model(m, o);
  const auto rows = read_rows(nr.file);
  ASSERT_EQ(rows.size(), static_cast<std::size_t>(steps));

  // The host recurrence with the element's own physics.
  const auto p = std::make_unique<typename Beam::Params>(
      Entry::template params<Sec>(m.elements[0], femorax::registry::FiberSection3dEntry<32>::params(m.materials[0])));
  const int ps_size = femorax::point_state_size<Beam>();
  int sec_off = 0;  // where the section's state starts in a point's state
  if constexpr (requires { Beam::OFF_SEC; }) sec_off = Beam::OFF_SEC;
  const auto nstate = static_cast<std::size_t>(Beam::NGP * ps_size);
  std::vector<std::vector<double>> sc(kElems, std::vector<double>(nstate, 0.0)), st(sc);
  const auto nq = static_cast<std::size_t>(c.dofs.num_equations);
  std::vector<double> u(nq, 0.0), um(nq, 0.0);
  double peak = 0.0, err = 0.0;
  int yielded = 0;
  for (int k = 0; k < steps; ++k) {
    std::vector<double> f(nq, 0.0);
    for (int e = 0; e < kElems; ++e) {
      const double xe[2][3] = {{1.0, 2.0, kH * e / kElems}, {1.0, 2.0, kH * (e + 1) / kElems}};
      double ue[12] = {}, fe[12];
      std::int32_t eq[12];
      for (int a2 = 0; a2 < 2; ++a2)
        for (int d = 0; d < 6; ++d) {
          eq[6 * a2 + d] = c.dofs.equation(e + a2, d);
          if (eq[6 * a2 + d] >= 0) ue[6 * a2 + d] = u[static_cast<std::size_t>(eq[6 * a2 + d])];
        }
      auto& cs = sc[static_cast<std::size_t>(e)];
      auto& ts = st[static_cast<std::size_t>(e)];
      Beam::template compute<false>(*p, xe, ue, femorax::PointArray<const double>{cs.data(), 1, ps_size},
                                    femorax::PointArray<double>{ts.data(), 1, ps_size}, fe, nullptr);
      for (int i = 0; i < 12; ++i)
        if (eq[i] >= 0) f[static_cast<std::size_t>(eq[i])] += fe[i];
      std::swap(cs, ts);  // commit
      // Steel01's state value 7 is 1 on the hardening branch: a fiber that has yielded.
      for (int gp = 0; gp < Beam::NGP; ++gp)
        for (int fb = 0; fb < 24; ++fb) {
          const std::size_t at = static_cast<std::size_t>(gp * ps_size + sec_off +
                                                          fb * femorax::kUniaxialState + 7);
          yielded += cs[at] != 0.0;
        }
    }
    std::vector<double> next(nq);
    for (std::size_t q = 0; q < nq; ++q) {
      const double mq = c.lumped_mass[q];
      double R = -f[q];
      if (c.eq_dof[q] == 0) R -= mq * ps.values[static_cast<std::size_t>(k)];
      next[q] = 2.0 * u[q] - um[q] + dt * dt * R / mq;
    }
    um = u;
    u = next;
    for (std::int32_t node = 0; node < c.dofs.num_nodes(); ++node)
      for (int d = 0; d < 6; ++d) {
        const std::int32_t q = c.dofs.equation(node, d);
        if (q < 0) continue;
        const double run = rows[static_cast<std::size_t>(k)][static_cast<std::size_t>(1 + 6 * node + d)];
        peak = std::max(peak, std::abs(u[static_cast<std::size_t>(q)]));
        err = std::max(err, std::abs(run - u[static_cast<std::size_t>(q)]));
      }
  }
  std::printf("[ yielding %s cantilever (%s) against the host recurrence: %.2e of the peak %.3e; %d fiber-steps on "
              "the hardening branch ]\n",
              type == femorax::io::ElementType::ForceBeamColumn ? "force-beam" : "displacement-beam",
              transf ? "PDelta" : "Linear", err / peak, peak, yielded);
  EXPECT_GT(yielded, 100);
  EXPECT_GT(peak, 0.0);
  EXPECT_LE(err, 1e-9 * peak);
}

TEST(BeamKernels, YieldingFiberCantileverFollowsTheHostRecurrence) {
  using Sec = femorax::FiberSection3d<32>;
  for (const int transf : {0, 1}) {
    yielding_cantilever<femorax::DispBeam3d<Sec, 3>, femorax::registry::DispBeam3dEntry<3>>(
        femorax::io::ElementType::DispBeamColumn, 3, transf, 0.1);
    yielding_cantilever<femorax::ForceBeam3d<Sec, 5>, femorax::registry::ForceBeam3dEntry<5>>(
        femorax::io::ElementType::ForceBeamColumn, 5, transf, 0.1);
  }
}

// The lane layout of beams with fiber sections (docs/design.md, "Fiber sections": a team per
// element, its vector lanes over the fibers; the GPU layout) gives the bits of the flat layout:
// a yielding fiber cantilever (Steel01 and Concrete02), three force evaluations with commits
// between them, displacement and force beams. On CPU backends a team has one lane (bit for bit);
// on GPUs a warp (rounding: nvcc contracts the two kernels differently).
TEST(BeamKernels, FiberBeamsLaneLayoutGivesTheFlatLayoutsBits) {
  // The third case: the fiber section inside an Aggregator with a yielding and an elastic shear
  // spring (the aggregator hands the lanes to its base section).
  for (const int which : {0, 1, 2}) {
    const auto type = which == 0 ? femorax::io::ElementType::DispBeamColumn : femorax::io::ElementType::ForceBeamColumn;
    Model m = cantilever(1);
    for (auto& g : m.elements) {
      g.type = type;
      g.beam.points = type == femorax::io::ElementType::ForceBeamColumn ? 5 : 3;
    }
    femorax::io::FiberSection3dData fs;
    fs.GJ = G * J;
    fs.materials.push_back({1, {E * 1.0e-7, E, 0.02, 0.0, 55.0, 0.0, 55.0}});
    fs.materials.push_back({2, {-0.02 * E, -0.002, -0.004 * E, -0.006, 0.1, 0.002 * E, 0.05 * E}});
    for (int i = 0; i < 5; ++i)
      for (int j = 0; j < 6; ++j) {
        fs.fibers.insert(fs.fibers.end(), {-0.25 + (i + 0.5) * 0.1, -0.5 + (j + 0.5) / 6.0, 0.1 / 6.0});
        fs.material.push_back((i + j) % 2);
      }
    m.materials[0].data = fs;
    if (which == 2) {
      femorax::io::AggregatorSectionData ag;
      ag.base = std::make_shared<femorax::io::NDMaterial>(m.materials[0]);
      ag.additions.push_back({1, {0.8e6 * 1.0e-7, 0.8e6, 0.1, 0.0, 55.0, 0.0, 55.0}});
      ag.additions.push_back({0, {1.3e6, 1.3e6, 0, 0, 0, 0, 0}});
      ag.codes = {3, 5};
      m.materials[0].data = ag;
    }
    const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
    const auto n = static_cast<std::size_t>(c.dofs.num_equations);
    std::vector<std::vector<double>> forces[2];
    for (int layout = 0; layout < 2; ++layout) {
      femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
      femorax::exec::ForceSettings s;
      ASSERT_TRUE(femorax::exec::parse_settings(layout == 0 ? "flat_gather_fibersflat" : "flat_gather_fiberslanes", s));
      for (int step = 0; step < 3; ++step) {
        auto hu = Kokkos::create_mirror_view(force.u);
        const double amp = step == 1 ? -2.5e-6 : 2.0e-6 * (step + 1);  // loading, reversal, reloading
        for (std::size_t i = 0; i < n; ++i) hu(i) = amp * std::sin(0.37 * static_cast<double>(i) + 0.1);
        Kokkos::deep_copy(force.u, hu);
        Kokkos::deep_copy(force.v, 0.0);
        force.compute(s);
        forces[layout].push_back(host(force.f));
        force.commit_state();
      }
    }
    for (std::size_t step = 0; step < 3; ++step) {
      double peak = 0.0;
      for (const double x : forces[0][step]) peak = std::max(peak, std::abs(x));
      EXPECT_GT(peak, 0.0);
      if (femorax::simd_width() == 1) {
        EXPECT_EQ(forces[1][step], forces[0][step]) << "step " << step;
      } else {
        // GPUs: the two layouts are different kernels, and nvcc fuses multiply-adds differently in
        // them (the flat layout's running sums over the fibers become fused multiply-adds, the
        // lanes' terms are stored first): rounding, not bits (docs/design.md, "Thread layouts").
        double d = 0.0;
        for (std::size_t i = 0; i < forces[0][step].size(); ++i)
          d = std::max(d, std::abs(forces[1][step][i] - forces[0][step][i]));
        std::printf("[ fiber beams (case %d), lanes against flat, step %zu: %.2e of the peak ]\n", which, step, d / peak);
        EXPECT_LE(d, 1e-12 * peak) << "step " << step;
      }
    }
  }
}

// The Aggregator section through the kernels (docs/design.md, "Aggregator and Parallel sections",
// step 2): a cantilever of force beams whose section is the elastic one with elastic shear springs
// Vy and Vz (a Timoshenko member), and one with a fiber base. The force kernel equals the elements'
// own host force, added through the batch's equation map, in the deterministic variants; the
// aggregated cantilever is softer than the plain one (the shear flexibility). The runs: the next
// test but one.
TEST(BeamKernels, AggregatorSectionsRunThroughTheKernels) {
  for (const bool fiber : {false, true}) {
    Model m = cantilever(1);
    for (auto& g : m.elements) {
      g.type = femorax::io::ElementType::ForceBeamColumn;
      g.beam.points = 5;
    }
    auto base = std::make_shared<femorax::io::NDMaterial>(m.materials[0]);
    if (fiber) {
      femorax::io::FiberSection3dData fs;
      fs.GJ = G * J;
      fs.materials.push_back({0, {E, E, 0, 0, 0, 0, 0}});
      for (const double sy : {-1.0, 1.0})
        for (const double sz : {-1.0, 1.0}) {
          fs.fibers.insert(fs.fibers.end(), {sy * std::sqrt(Iz / A), sz * std::sqrt(Iy / A), A / 4});
          fs.material.push_back(0);
        }
      base->data = fs;
    }
    femorax::io::AggregatorSectionData ag;
    ag.base = base;
    const double GAy = 0.8e6, GAz = 1.3e6;
    ag.additions.push_back({0, {GAy, GAy, 0, 0, 0, 0, 0}});
    ag.additions.push_back({0, {GAz, GAz, 0, 0, 0, 0, 0}});
    ag.codes = {3, 5};  // Vy, Vz
    Model plain = m;
    plain.materials[0].data = base->data;
    m.materials[0].data = ag;

    auto force_at = [&](const Model& mm, const char* settings) {
      const auto c = femorax::compile::compile_model(mm, femorax::compile::CompileOptions{});
      femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
      const auto n = static_cast<std::size_t>(c.dofs.num_equations);
      auto hu = Kokkos::create_mirror_view(force.u);
      for (std::size_t i = 0; i < n; ++i) hu(i) = 1e-4 * std::sin(0.37 * static_cast<double>(i) + 0.1);
      Kokkos::deep_copy(force.u, hu);
      Kokkos::deep_copy(force.v, 0.0);
      femorax::exec::ForceSettings s;
      EXPECT_TRUE(femorax::exec::parse_settings(settings, s));
      force.compute(s);
      return host(force.f);
    };
    const auto f = force_at(m, "flat_gather");
    const auto fp = force_at(plain, "flat_gather");
    // The host reference: every element's own compute, through the equation map.
    {
      using Shear = femorax::SectionAggregator<femorax::ElasticSection3d, femorax::SectionResponse::VY,
                                               femorax::SectionResponse::VZ>;
      using ShearFiber = femorax::SectionAggregator<femorax::FiberSection3d<32>, femorax::SectionResponse::VY,
                                                    femorax::SectionResponse::VZ>;
      const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
      const auto n = static_cast<std::size_t>(c.dofs.num_equations);
      std::vector<double> u(n), want(n, 0.0);
      for (std::size_t i = 0; i < n; ++i) u[i] = 1e-4 * std::sin(0.37 * static_cast<double>(i) + 0.1);
      const auto& b = c.batches[0];
      auto element = [&]<class Beam>(std::int32_t e) {
        const auto p = std::make_unique<typename Beam::Params>(
            b.params[static_cast<std::size_t>(b.param[e])].template params<Beam>());
        double xe[2][3], ue[12], fe[12];
        for (int a = 0; a < 2; ++a) {
          const std::int32_t node = b.node[static_cast<std::size_t>(a) * b.padded + e];
          for (int dd = 0; dd < 3; ++dd) xe[a][dd] = c.coords[static_cast<std::size_t>(dd * c.dofs.num_nodes() + node)];
        }
        for (int k = 0; k < 12; ++k) {
          const std::int32_t q = b.eq[static_cast<std::size_t>(k) * b.padded + e];
          ue[k] = q >= 0 ? u[static_cast<std::size_t>(q)] : 0.0;
        }
        std::vector<double> sc(Beam::NSTATE, 0.0), st(Beam::NSTATE, 0.0);
        Beam::template compute<false>(*p, xe, ue, femorax::PointArray<const double>{sc.data(), 1, Beam::POINT_STATE},
                                      femorax::PointArray<double>{st.data(), 1, Beam::POINT_STATE}, fe, nullptr);
        for (int k = 0; k < 12; ++k) {
          const std::int32_t q = b.eq[static_cast<std::size_t>(k) * b.padded + e];
          if (q >= 0) want[static_cast<std::size_t>(q)] += fe[k];
        }
      };
      for (std::int32_t e = 0; e < b.count; ++e) {
        if (fiber) element.template operator()<femorax::ForceBeam3d<ShearFiber, 5>>(e);
        else element.template operator()<femorax::ForceBeam3d<Shear, 5>>(e);
      }
      double peak = 0.0, d = 0.0, shear = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        peak = std::max(peak, std::abs(want[i]));
        d = std::max(d, std::abs(f[i] - want[i]));
        shear = std::max(shear, std::abs(f[i] - fp[i]));
      }
      std::printf("[ aggregator (%s base) force kernel against the host elements: %.2e of the peak; the shear springs "
                  "change the force by %.2e of it ]\n",
                  fiber ? "fiber" : "elastic", d / peak, shear / peak);
      EXPECT_GT(peak, 0.0);
      EXPECT_LE(d, 1e-12 * peak);
      EXPECT_GT(shear, 1e-3 * peak);
    }
  }
}

// The Aggregator section in explicit and implicit stages (docs/design.md, "Aggregator and Parallel
// sections", step 2): the cantilever of force beams (PDelta) whose section has an elastic shear
// spring Vy and a Steel01 spring Vz that yields, on the elastic and on a fiber base, under a base cycle.
// CentralDifference through run_model against the host recurrence with the elements' own
// compute<false>, and Newmark with Newton against host Newmark with Newton on the elements' own
// force and tangent (compute<true>, a dense solve), both committing after every step: the
// additions' state is allocated, updated and committed by the kernels.
template <class Sec>
void aggregator_run(Model m, const char* label, bool implicit) {
  using Beam = femorax::ForceBeam3d<Sec, 5>;
  femorax::compile::CompileOptions co;
  co.renumbering = femorax::compile::Renumbering::Off;
  const auto c = femorax::compile::compile_model(m, co);
  double dt;
  {
    femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
    dt = 0.5 * force.min_critical_dt(femorax::ExplicitScheme::CentralDifference);
  }
  // Newmark at the explicit run's step (the mass term then dominates the tangent: at four times
  // this step Newton cycles between the two branches of a Steel01 fiber, in the host reference too).
  const int cycle = 120, steps = implicit ? 200 : 400;
  femorax::io::PathSeries ps;
  ps.tag = 1;
  ps.dt = dt;
  for (int k = 0; k <= steps + 2; ++k) {
    const double t = k * dt, T = cycle * dt;
    ps.values.push_back(t < T ? std::sin(2 * M_PI * t / T) * std::sin(M_PI * t / T) : 0.0);
  }
  m.time_series.push_back(ps);
  m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
  femorax::io::NodeRecorder nr;
  nr.file = temp_file(implicit ? "aggregator_newmark.txt" : "aggregator_cd.txt");
  nr.response = femorax::io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  nr.nodes = m.nodes.tags;
  nr.dofs = {1, 2, 3, 4, 5, 6};
  m.recorders.push_back({"d", nr, {}});
  m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
  m.process.push_back({"1", "", femorax::io::PatternStep{2}});
  femorax::io::AnalysisStep a;
  a.name = "shake";
  a.dt = dt;
  a.num_steps = steps;
  a.integrator = femorax::io::Integrator::CentralDifference;
  if (implicit) {
    a.type = femorax::io::AnalysisType::Transient;
    a.integrator = femorax::io::Integrator::Newmark;
    a.gamma = 0.5;
    a.beta = 0.25;
    a.algorithm = femorax::io::Algorithm::Newton;
    a.numberer = "Plain";
    a.system = "BandGeneral";
    a.test_type = femorax::io::TestType::NormDispIncr;
    a.test_tol = 1e-16;
    a.test_max_iter = 20;
  }
  m.process.push_back({"2", "", a});
  femorax::exec::RunOptions o;
  o.verbose = false;
  o.renumbering = femorax::compile::Renumbering::Off;
  femorax::exec::run_model(m, o);
  const auto rows = read_rows(nr.file);
  ASSERT_EQ(rows.size(), static_cast<std::size_t>(steps));

  // The host side: the elements' own physics through the batch's maps.
  const auto& b = c.batches[0];
  const auto p = std::make_unique<typename Beam::Params>(b.params[static_cast<std::size_t>(b.param[0])].template params<Beam>());
  const int ps_size = Beam::POINT_STATE;
  const auto nq = static_cast<std::size_t>(c.dofs.num_equations);
  const auto ne = static_cast<std::size_t>(b.count);
  std::vector<std::vector<double>> sc(ne, std::vector<double>(Beam::NSTATE, 0.0)), st(sc);
  // The elements' force (and tangent) at u from the committed state, into the trial state.
  auto assemble = [&](const std::vector<double>& u, std::vector<double>& f, Eigen::MatrixXd* K) {
    std::fill(f.begin(), f.end(), 0.0);
    if (K) K->setZero();
    for (std::size_t e = 0; e < ne; ++e) {
      double xe[2][3], ue[12], fe[12], Ke[12][12];
      std::int32_t eq[12];
      for (int a2 = 0; a2 < 2; ++a2) {
        const std::int32_t node = b.node[static_cast<std::size_t>(a2) * b.padded + e];
        for (int dd = 0; dd < 3; ++dd) xe[a2][dd] = c.coords[static_cast<std::size_t>(dd * c.dofs.num_nodes() + node)];
      }
      for (int k = 0; k < 12; ++k) {
        eq[k] = b.eq[static_cast<std::size_t>(k) * b.padded + e];
        ue[k] = eq[k] >= 0 ? u[static_cast<std::size_t>(eq[k])] : 0.0;
      }
      const femorax::PointArray<const double> cs{sc[e].data(), 1, ps_size};
      const femorax::PointArray<double> ts{st[e].data(), 1, ps_size};
      if (K) Beam::template compute<true>(*p, xe, ue, cs, ts, fe, Ke);
      else Beam::template compute<false>(*p, xe, ue, cs, ts, fe, nullptr);
      for (int i = 0; i < 12; ++i) {
        if (eq[i] < 0) continue;
        f[static_cast<std::size_t>(eq[i])] += fe[i];
        if (K)
          for (int j = 0; j < 12; ++j)
            if (eq[j] >= 0) (*K)(eq[i], eq[j]) += Ke[i][j];
      }
    }
  };
  int yielded = 0;
  auto commit = [&] {
    for (std::size_t e = 0; e < ne; ++e) {
      std::swap(sc[e], st[e]);
      // Steel01's state value 7 is 1 on the hardening branch: the Vz spring of each point (the
      // shaking is along x, the section's z).
      for (int gp = 0; gp < Beam::NGP; ++gp)
        yielded += sc[e][static_cast<std::size_t>(gp * ps_size + Beam::OFF_SEC + Sec::NSTATE -
                                                  femorax::kUniaxialState + 7)] != 0.0;
    }
  };
  std::vector<double> u(nq, 0.0), um(nq, 0.0), v(nq, 0.0), acc(nq, 0.0), f(nq, 0.0);
  double peak = 0.0, err = 0.0;
  const double g = 0.5, bt = 0.25;
  const double a0 = 1.0 / (bt * dt * dt), a2 = 1.0 / (bt * dt), a3 = 1.0 / (2 * bt) - 1.0;
  for (int k = 0; k < steps; ++k) {
    if (!implicit) {
      assemble(u, f, nullptr);
      commit();
      std::vector<double> next(nq);
      for (std::size_t q = 0; q < nq; ++q) {
        const double mq = c.lumped_mass[q];
        double R = -f[q];
        if (c.eq_dof[q] == 0) R -= mq * ps.values[static_cast<std::size_t>(k)];
        next[q] = 2.0 * u[q] - um[q] + dt * dt * R / mq;
      }
      um = u;
      u = next;
    } else {
      std::vector<double> un = u;
      Eigen::MatrixXd K(static_cast<Eigen::Index>(nq), static_cast<Eigen::Index>(nq));
      for (int it = 0; it < 30; ++it) {
        assemble(un, f, &K);
        Eigen::VectorXd R(static_cast<Eigen::Index>(nq));
        for (std::size_t q = 0; q < nq; ++q) {
          const double mq = c.lumped_mass[q];
          const double an = a0 * (un[q] - u[q]) - a2 * v[q] - a3 * acc[q];
          double r = -f[q] - mq * an;
          if (c.eq_dof[q] == 0) r -= mq * ps.values[static_cast<std::size_t>(k + 1)];
          R[static_cast<Eigen::Index>(q)] = r;
          K(static_cast<Eigen::Index>(q), static_cast<Eigen::Index>(q)) += a0 * mq;
        }
        const Eigen::VectorXd du = K.partialPivLu().solve(R);
        double norm = 0.0;
        for (std::size_t q = 0; q < nq; ++q) {
          un[q] += du[static_cast<Eigen::Index>(q)];
          norm = std::max(norm, std::abs(du[static_cast<Eigen::Index>(q)]));
        }
        if (norm < 1e-18) break;
      }
      assemble(un, f, nullptr);  // the converged state, committed
      commit();
      for (std::size_t q = 0; q < nq; ++q) {
        const double an = a0 * (un[q] - u[q]) - a2 * v[q] - a3 * acc[q];
        v[q] += dt * ((1.0 - g) * acc[q] + g * an);
        acc[q] = an;
        u[q] = un[q];
      }
    }
    for (std::int32_t node = 0; node < c.dofs.num_nodes(); ++node)
      for (int d = 0; d < 6; ++d) {
        const std::int32_t q = c.dofs.equation(node, d);
        if (q < 0) continue;
        const double run = rows[static_cast<std::size_t>(k)][static_cast<std::size_t>(1 + 6 * node + d)];
        peak = std::max(peak, std::abs(u[static_cast<std::size_t>(q)]));
        err = std::max(err, std::abs(run - u[static_cast<std::size_t>(q)]));
      }
  }
  std::printf("[ aggregator cantilever (%s base), %s, against the host recurrence: %.2e of the peak %.3e; %d "
              "spring-steps on the hardening branch ]\n",
              label, implicit ? "Newmark with Newton" : "CentralDifference", err / peak, peak, yielded);
  EXPECT_GT(yielded, 50);
  EXPECT_GT(peak, 0.0);
  EXPECT_LE(err, 1e-9 * peak);
}

TEST(BeamKernels, AggregatorCantileverFollowsTheHostRecurrence) {
  using femorax::SectionResponse;
  for (const bool fiber : {false, true}) {
    Model m = cantilever(1);
    for (auto& grp : m.elements) {
      grp.type = femorax::io::ElementType::ForceBeamColumn;
      grp.beam.points = 5;
    }
    auto base = std::make_shared<femorax::io::NDMaterial>(m.materials[0]);
    if (fiber) {
      // A 0.5 x 1.0 rectangle of 4 x 6 Steel01 fibers that yield.
      femorax::io::FiberSection3dData fs;
      fs.GJ = G * J;
      fs.materials.push_back({1, {E * 1.0e-7, E, 0.02, 0.0, 55.0, 0.0, 55.0}});
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 6; ++j) {
          fs.fibers.insert(fs.fibers.end(), {-0.25 + (i + 0.5) * 0.125, -0.5 + (j + 0.5) / 6.0, 0.125 / 6.0});
          fs.material.push_back(0);
        }
      base->data = fs;
    }
    femorax::io::AggregatorSectionData ag;
    ag.base = base;
    const double GAy = 0.8e6, GAz = 1.3e6;
    ag.additions.push_back({0, {GAy, GAy, 0, 0, 0, 0, 0}});
    ag.additions.push_back({1, {GAz * 1.0e-8, GAz, 0.2, 0.0, 55.0, 0.0, 55.0}});  // Steel01 in shear
    ag.codes = {3, 5};  // Vy, Vz
    m.materials[0].data = ag;
    for (const bool implicit : {false, true}) {
      if (fiber)
        aggregator_run<femorax::SectionAggregator<femorax::FiberSection3d<32>, SectionResponse::VY, SectionResponse::VZ>>(
            m, "fiber", implicit);
      else
        aggregator_run<femorax::SectionAggregator<femorax::ElasticSection3d, SectionResponse::VY, SectionResponse::VZ>>(
            m, "elastic", implicit);
    }
  }
}

// The Parallel section through the kernels (docs/design.md, "Aggregator and Parallel sections"):
// a cantilever of force beams whose section is an elastic section acting with a yielding Steel01
// fiber section (named in either order). The force kernel equals the elements' own host force,
// through three evaluations with commits (loading, reversal, reloading).
TEST(BeamKernels, ParallelSectionsRunThroughTheKernels) {
  using Par = femorax::ParallelSection<femorax::ElasticSection3d, femorax::FiberSection3d<32>>;
  using Beam = femorax::ForceBeam3d<Par, 5>;
  for (const bool fiber_first : {false, true}) {
    Model m = cantilever(1);
    for (auto& g : m.elements) {
      g.type = femorax::io::ElementType::ForceBeamColumn;
      g.beam.points = 5;
    }
    auto elastic = std::make_shared<femorax::io::NDMaterial>(m.materials[0]);
    auto fibers = std::make_shared<femorax::io::NDMaterial>(m.materials[0]);
    femorax::io::FiberSection3dData fs;
    fs.GJ = G * J;
    fs.materials.push_back({1, {E * 1.0e-7, E, 0.02, 0.0, 55.0, 0.0, 55.0}});
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 6; ++j) {
        fs.fibers.insert(fs.fibers.end(), {-0.25 + (i + 0.5) * 0.125, -0.5 + (j + 0.5) / 6.0, 0.125 / 6.0});
        fs.material.push_back(0);
      }
    fibers->data = fs;
    femorax::io::ParallelSectionData par;
    if (fiber_first) par.sections = {fibers, elastic};
    else par.sections = {elastic, fibers};
    m.materials[0].data = par;
    const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
    const auto n = static_cast<std::size_t>(c.dofs.num_equations);
    const auto& b = c.batches[0];
    const auto p = std::make_unique<Beam::Params>(b.params[static_cast<std::size_t>(b.param[0])].template params<Beam>());
    femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
    femorax::exec::ForceSettings s;
    ASSERT_TRUE(femorax::exec::parse_settings("flat_gather", s));
    const auto ne = static_cast<std::size_t>(b.count);
    std::vector<std::vector<double>> sc(ne, std::vector<double>(Beam::NSTATE, 0.0)), st(sc);
    double worst = 0.0;
    for (int step = 0; step < 3; ++step) {
      std::vector<double> u(n), want(n, 0.0);
      const double amp = step == 1 ? -2.5e-6 : 2.0e-6 * (step + 1);
      for (std::size_t i = 0; i < n; ++i) u[i] = amp * std::sin(0.37 * static_cast<double>(i) + 0.1);
      auto hu = Kokkos::create_mirror_view(force.u);
      for (std::size_t i = 0; i < n; ++i) hu(i) = u[i];
      Kokkos::deep_copy(force.u, hu);
      Kokkos::deep_copy(force.v, 0.0);
      force.compute(s);
      const auto f = host(force.f);
      force.commit_state();
      for (std::size_t e = 0; e < ne; ++e) {
        double xe[2][3], ue[12], fe[12];
        for (int a = 0; a < 2; ++a) {
          const std::int32_t node = b.node[static_cast<std::size_t>(a) * b.padded + e];
          for (int dd = 0; dd < 3; ++dd) xe[a][dd] = c.coords[static_cast<std::size_t>(dd * c.dofs.num_nodes() + node)];
        }
        for (int k = 0; k < 12; ++k) {
          const std::int32_t q = b.eq[static_cast<std::size_t>(k) * b.padded + e];
          ue[k] = q >= 0 ? u[static_cast<std::size_t>(q)] : 0.0;
        }
        Beam::compute<false>(*p, xe, ue, femorax::PointArray<const double>{sc[e].data(), 1, Beam::POINT_STATE},
                             femorax::PointArray<double>{st[e].data(), 1, Beam::POINT_STATE}, fe, nullptr);
        for (int k = 0; k < 12; ++k) {
          const std::int32_t q = b.eq[static_cast<std::size_t>(k) * b.padded + e];
          if (q >= 0) want[static_cast<std::size_t>(q)] += fe[k];
        }
        std::swap(sc[e], st[e]);
      }
      double peak = 0.0, d = 0.0;
      for (std::size_t i = 0; i < n; ++i) {
        peak = std::max(peak, std::abs(want[i]));
        d = std::max(d, std::abs(f[i] - want[i]));
      }
      EXPECT_GT(peak, 0.0);
      EXPECT_LE(d, 1e-12 * peak) << "step " << step;
      worst = std::max(worst, d / peak);
    }
    std::printf("[ parallel section (%s first) force kernel against the host elements over three committed steps: "
                "%.2e of the peak ]\n", fiber_first ? "fiber" : "elastic", worst);
  }
}

// The truss through the kernels (docs/design.md, "Truss", step 2): the cantilever of displacement
// beams with a brace (a trussSection with a section of four Steel01 fibers that yields, its own
// mass per length) from the tip to a fixed node. The force kernel equals the elements' own host
// forces; CentralDifference through run_model follows the host recurrence with the elements' own
// compute<false>, and Newmark with Newton host Newmark with Newton on the elements' own force and
// tangent (a dense solve), both committing after every step.
Model braced_cantilever(bool fiber) {
  Model m = cantilever(0);
  m.nodes.tags.push_back(100);
  m.nodes.ndf.push_back(6);
  m.nodes.coords.insert(m.nodes.coords.end(), {5.0, 2.0, 0.0});
  for (int d = 1; d <= 6; ++d) {
    m.fix.node.push_back(100);
    m.fix.dof.push_back(d);
  }
  const double Ab = 2.0e-3;
  if (fiber) {
    femorax::io::FiberSection3dData fs;
    fs.GJ = 1.0;
    fs.materials.push_back({1, {E * 2.0e-8, E, 0.05, 0.0, 55.0, 0.0, 55.0}});  // Steel01, a small yield strain
    for (const double y : {-0.05, 0.05})
      for (const double z : {-0.03, 0.03}) {
        fs.fibers.insert(fs.fibers.end(), {y, z, Ab / 4});
        fs.material.push_back(0);
      }
    m.materials.push_back({2, fs, {}});
  } else {
    m.materials.push_back({2, femorax::io::ElasticSection3dData{E, Ab, 1e-6, 1e-6, G, 1e-6}, {}});
  }
  femorax::io::ElementGroup g;
  g.id = "brace";
  g.type = femorax::io::ElementType::TrussSection;
  g.material = 2;
  g.truss.rho = 0.3;
  g.truss.node_ndf = 6;
  g.tags = {50};
  g.connectivity = {100, 1 + kElems};
  m.elements.push_back(g);
  return m;
}

template <class Sec>
void braced_run(Model m, const char* label, bool implicit) {
  using Beam = femorax::DispBeam3d<femorax::ElasticSection3d, 3>;
  using Bar = femorax::TrussSection3d<Sec, 6>;
  femorax::compile::CompileOptions co;
  co.renumbering = femorax::compile::Renumbering::Off;
  const auto c = femorax::compile::compile_model(m, co);
  ASSERT_EQ(c.batches.size(), 2u);
  const auto nq = static_cast<std::size_t>(c.dofs.num_equations);
  // The host side: every element's own physics through its batch's maps.
  const femorax::compile::Batch* bb = nullptr;
  const femorax::compile::Batch* bt = nullptr;
  for (const auto& b : c.batches) (b.element == femorax::io::ElementType::TrussSection ? bt : bb) = &b;
  ASSERT_TRUE(bb && bt);
  const auto pb = std::make_unique<Beam::Params>(bb->params[0].template params<Beam>());
  const auto pt = std::make_unique<typename Bar::Params>(bt->params[0].template params<Bar>());
  std::vector<double> tc(static_cast<std::size_t>(Bar::NSTATE) + 1, 0.0), tt(tc);
  std::vector<double> none(1, 0.0);
  auto element = [&](const femorax::compile::Batch& b, std::size_t e, const std::vector<double>& u, double (*xe)[3],
                     double* ue, std::int32_t* eq) {
    for (int a2 = 0; a2 < 2; ++a2) {
      const std::int32_t node = b.node[static_cast<std::size_t>(a2) * b.padded + e];
      for (int dd = 0; dd < 3; ++dd) xe[a2][dd] = c.coords[static_cast<std::size_t>(dd * c.dofs.num_nodes() + node)];
    }
    for (int k = 0; k < 12; ++k) {
      eq[k] = b.eq[static_cast<std::size_t>(k) * b.padded + e];
      ue[k] = eq[k] >= 0 ? u[static_cast<std::size_t>(eq[k])] : 0.0;
    }
  };
  auto assemble = [&](const std::vector<double>& u, std::vector<double>& f, Eigen::MatrixXd* K) {
    std::fill(f.begin(), f.end(), 0.0);
    if (K) K->setZero();
    auto add = [&](const std::int32_t* eq, const double* fe, const double (*Ke)[12]) {
      for (int i = 0; i < 12; ++i) {
        if (eq[i] < 0) continue;
        f[static_cast<std::size_t>(eq[i])] += fe[i];
        if (K)
          for (int j = 0; j < 12; ++j)
            if (eq[j] >= 0) (*K)(eq[i], eq[j]) += Ke[i][j];
      }
    };
    double xe[2][3], ue[12], fe[12], Ke[12][12];
    std::int32_t eq[12];
    for (std::size_t e = 0; e < static_cast<std::size_t>(bb->count); ++e) {
      element(*bb, e, u, xe, ue, eq);
      Beam::compute<true>(*pb, xe, ue, femorax::PointArray<const double>{none.data(), 1, 0},
                          femorax::PointArray<double>{none.data(), 1, 0}, fe, Ke);
      add(eq, fe, Ke);
    }
    element(*bt, 0, u, xe, ue, eq);
    Bar::template compute<true>(*pt, xe, ue, femorax::PointArray<const double>{tc.data(), 1, Bar::NSTATE},
                                femorax::PointArray<double>{tt.data(), 1, Bar::NSTATE}, fe, Ke);
    add(eq, fe, Ke);
  };
  // The force kernel at a displaced state equals the host assembly.
  {
    femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
    std::vector<double> u(nq), want(nq);
    for (std::size_t i = 0; i < nq; ++i) u[i] = 1e-5 * std::sin(0.37 * static_cast<double>(i) + 0.1);
    auto hu = Kokkos::create_mirror_view(force.u);
    for (std::size_t i = 0; i < nq; ++i) hu(i) = u[i];
    Kokkos::deep_copy(force.u, hu);
    Kokkos::deep_copy(force.v, 0.0);
    femorax::exec::ForceSettings s;
    ASSERT_TRUE(femorax::exec::parse_settings("flat_gather", s));
    force.compute(s);
    const auto f = host(force.f);
    assemble(u, want, nullptr);
    double peak = 0.0, d = 0.0;
    for (std::size_t i = 0; i < nq; ++i) {
      peak = std::max(peak, std::abs(want[i]));
      d = std::max(d, std::abs(f[i] - want[i]));
    }
    EXPECT_GT(peak, 0.0);
    EXPECT_LE(d, 1e-12 * peak);
    std::fill(tt.begin(), tt.end(), 0.0);
  }
  double dt;
  {
    femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
    dt = 0.5 * force.min_critical_dt(femorax::ExplicitScheme::CentralDifference);
  }
  const int cycle = 120, steps = implicit ? 200 : 400;
  femorax::io::PathSeries ps;
  ps.tag = 1;
  ps.dt = dt;
  for (int k = 0; k <= steps + 2; ++k) {
    const double t = k * dt, T = cycle * dt;
    ps.values.push_back(t < T ? std::sin(2 * M_PI * t / T) * std::sin(M_PI * t / T) : 0.0);
  }
  m.time_series.push_back(ps);
  m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
  femorax::io::NodeRecorder nr;
  nr.file = temp_file(implicit ? "braced_newmark.txt" : "braced_cd.txt");
  nr.response = femorax::io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  nr.nodes = m.nodes.tags;
  nr.dofs = {1, 2, 3, 4, 5, 6};
  m.recorders.push_back({"d", nr, {}});
  m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
  m.process.push_back({"1", "", femorax::io::PatternStep{2}});
  femorax::io::AnalysisStep a;
  a.name = "shake";
  a.dt = dt;
  a.num_steps = steps;
  a.integrator = femorax::io::Integrator::CentralDifference;
  if (implicit) {
    a.type = femorax::io::AnalysisType::Transient;
    a.integrator = femorax::io::Integrator::Newmark;
    a.gamma = 0.5;
    a.beta = 0.25;
    a.algorithm = femorax::io::Algorithm::Newton;
    a.numberer = "Plain";
    a.system = "BandGeneral";
    a.test_type = femorax::io::TestType::NormDispIncr;
    a.test_tol = 1e-16;
    a.test_max_iter = 20;
  }
  m.process.push_back({"2", "", a});
  femorax::exec::RunOptions o;
  o.verbose = false;
  o.renumbering = femorax::compile::Renumbering::Off;
  femorax::exec::run_model(m, o);
  const auto rows = read_rows(nr.file);
  ASSERT_EQ(rows.size(), static_cast<std::size_t>(steps));

  int yielded = 0;
  auto commit = [&] {
    std::swap(tc, tt);
    // Steel01's state value 7 is 1 on the hardening branch (the fiber section's first fiber).
    if (Bar::NSTATE > 7) yielded += tc[7] != 0.0;
  };
  std::vector<double> u(nq, 0.0), um(nq, 0.0), v(nq, 0.0), acc(nq, 0.0), f(nq, 0.0);
  double peak = 0.0, err = 0.0;
  const double gm = 0.5, bt2 = 0.25;
  const double a0 = 1.0 / (bt2 * dt * dt), a2 = 1.0 / (bt2 * dt), a3 = 1.0 / (2 * bt2) - 1.0;
  for (int k = 0; k < steps; ++k) {
    if (!implicit) {
      assemble(u, f, nullptr);
      commit();
      std::vector<double> next(nq);
      for (std::size_t q = 0; q < nq; ++q) {
        const double mq = c.lumped_mass[q];
        double R = -f[q];
        if (c.eq_dof[q] == 0) R -= mq * ps.values[static_cast<std::size_t>(k)];
        next[q] = 2.0 * u[q] - um[q] + dt * dt * R / mq;
      }
      um = u;
      u = next;
    } else {
      std::vector<double> un = u;
      Eigen::MatrixXd K(static_cast<Eigen::Index>(nq), static_cast<Eigen::Index>(nq));
      for (int it = 0; it < 30; ++it) {
        assemble(un, f, &K);
        Eigen::VectorXd R(static_cast<Eigen::Index>(nq));
        for (std::size_t q = 0; q < nq; ++q) {
          const double mq = c.lumped_mass[q];
          const double an = a0 * (un[q] - u[q]) - a2 * v[q] - a3 * acc[q];
          double r = -f[q] - mq * an;
          if (c.eq_dof[q] == 0) r -= mq * ps.values[static_cast<std::size_t>(k + 1)];
          R[static_cast<Eigen::Index>(q)] = r;
          K(static_cast<Eigen::Index>(q), static_cast<Eigen::Index>(q)) += a0 * mq;
        }
        const Eigen::VectorXd du = K.partialPivLu().solve(R);
        double norm = 0.0;
        for (std::size_t q = 0; q < nq; ++q) {
          un[q] += du[static_cast<Eigen::Index>(q)];
          norm = std::max(norm, std::abs(du[static_cast<Eigen::Index>(q)]));
        }
        if (norm < 1e-18) break;
      }
      assemble(un, f, nullptr);  // the converged state, committed
      commit();
      for (std::size_t q = 0; q < nq; ++q) {
        const double an = a0 * (un[q] - u[q]) - a2 * v[q] - a3 * acc[q];
        v[q] += dt * ((1.0 - gm) * acc[q] + gm * an);
        acc[q] = an;
        u[q] = un[q];
      }
    }
    for (std::int32_t node = 0; node < c.dofs.num_nodes(); ++node)
      for (int d = 0; d < 6; ++d) {
        const std::int32_t q = c.dofs.equation(node, d);
        if (q < 0) continue;
        const double run = rows[static_cast<std::size_t>(k)][static_cast<std::size_t>(1 + 6 * node + d)];
        peak = std::max(peak, std::abs(u[static_cast<std::size_t>(q)]));
        err = std::max(err, std::abs(run - u[static_cast<std::size_t>(q)]));
      }
  }
  std::printf("[ braced cantilever (%s brace), %s, against the host recurrence: %.2e of the peak %.3e; %d steps with "
              "the brace on its hardening branch ]\n",
              label, implicit ? "Newmark with Newton" : "CentralDifference", err / peak, peak, yielded);
  EXPECT_GT(peak, 0.0);
  EXPECT_LE(err, 1e-9 * peak);
  if (Bar::NSTATE > 7) {
    EXPECT_GT(yielded, 20);
  }
}

TEST(BeamKernels, TrussBraceFollowsTheHostRecurrence) {
  for (const bool implicit : {false, true}) {
    braced_run<femorax::ElasticSection3d>(braced_cantilever(false), "elastic", implicit);
    braced_run<femorax::FiberSection3d<32>>(braced_cantilever(true), "Steel01 fiber", implicit);
  }
}

// Explicit stages lump the mass of beams and braces with -cMass (docs/design.md, "Structures: mass and damping
// standard"): the braced cantilever with consistent masses and alphaM damping, shaken by CentralDifference and by
// ExplicitDifference, records the lumped model's bits.
TEST(BeamKernels, ExplicitStagesLumpTheConsistentMassOfMembers) {
  auto model = [](bool consistent, femorax::io::Integrator integ, const std::string& file) {
    Model m = braced_cantilever(false);
    for (auto& g : m.elements) {
      if (g.type == femorax::io::ElementType::TrussSection) g.truss.consistent_mass = consistent;
      else g.beam.consistent_mass = consistent;
    }
    femorax::io::RayleighRegion r;
    r.alphaM = 2.0;
    for (const auto& g : m.elements) r.elements.insert(r.elements.end(), g.tags.begin(), g.tags.end());
    m.rayleigh.push_back(r);
    const double dt = 1e-5;
    femorax::io::PathSeries ps;
    ps.tag = 1;
    ps.dt = dt;
    for (int k = 0; k <= 300; ++k) ps.values.push_back(std::sin(M_PI * k / 60.0));
    m.time_series.push_back(ps);
    m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
    femorax::io::NodeRecorder nr;
    nr.file = file;
    nr.response = femorax::io::NodeResponse::Disp;
    nr.time = true;
    nr.precision = 17;
    nr.nodes = m.nodes.tags;
    nr.dofs = {1, 2, 3, 4, 5, 6};
    m.recorders.push_back({"d", nr, {}});
    m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
    m.process.push_back({"1", "", femorax::io::PatternStep{2}});
    femorax::io::AnalysisStep a;
    a.name = "shake";
    a.dt = dt;
    a.num_steps = 200;
    a.integrator = integ;
    m.process.push_back({"2", "", a});
    return m;
  };
  femorax::exec::RunOptions o;
  o.verbose = false;
  for (const auto integ : {femorax::io::Integrator::CentralDifference, femorax::io::Integrator::ExplicitDifference}) {
    SCOPED_TRACE(femorax::io::to_string(integ));
    const auto fc = temp_file("consistent.txt"), fl = temp_file("lumped.txt");
    const auto rc = femorax::exec::run_model(model(true, integ, fc), o);
    const auto rl = femorax::exec::run_model(model(false, integ, fl), o);
    EXPECT_EQ(rc.explicit_lumped_elements, kElems + 1);
    EXPECT_EQ(rl.explicit_lumped_elements, 0);
    std::ifstream a(fc), b(fl);
    std::stringstream sa, sb;
    sa << a.rdbuf();
    sb << b.rdbuf();
    EXPECT_FALSE(sa.str().empty());
    EXPECT_EQ(sa.str(), sb.str());
  }
}

// Uniform damping on beams and braces (docs/design.md): every element of the braced cantilever in
// a Uniform damping region (FemoraX's fit), displacement beams, force beams and the truss brace,
// through the real kernels. A static evaluation equals the undamped model's bit for bit; a
// dynamic evaluation one step later, at another displacement, is the closed form of one filter
// step from rest: every resultant q2 becomes q2 + (km - 1 - kcorr) (q2 - q1), so for these
// linear elements f_damped(u2) = f(u2) + (km - 1 - kcorr) (f(u2) - f(u1)), the brace included;
// the stable explicit step is the undamped one over sqrt(1 + 2 eta sum alpha - kcorr). With a
// yielding fiber brace: the static bits, and a damping force.
TEST(BeamKernels, UniformDampingOnBeamsAndBraces) {
  for (const int kind : {0, 1, 2}) {  // displacement beams, force beams, force beams + fiber brace
    Model mu = braced_cantilever(kind == 2);
    if (kind > 0)
      for (auto& g : mu.elements)
        if (g.type == femorax::io::ElementType::DispBeamColumn) {
          g.type = femorax::io::ElementType::ForceBeamColumn;
          g.beam.points = 5;
        }
    Model md = mu;
    femorax::io::UniformDampingRegion r;
    r.id = "structure";
    r.ratio = 0.05;
    r.freq1 = 0.5;
    r.freq2 = 30.0;
    for (const auto& g : md.elements) r.elements.insert(r.elements.end(), g.tags.begin(), g.tags.end());
    md.uniform.push_back(r);
    const auto cu = femorax::compile::compile_model(mu, femorax::compile::CompileOptions{});
    const auto cd = femorax::compile::compile_model(md, femorax::compile::CompileOptions{});
    ASSERT_EQ(cu.dofs.num_equations, cd.dofs.num_equations);
    const auto n = static_cast<std::size_t>(cu.dofs.num_equations);
    femorax::exec::InternalForce fu(cu, femorax::exec::GeometryCache::Auto), fd(cd, femorax::exec::GeometryCache::Auto);
    femorax::exec::ForceSettings s;
    ASSERT_TRUE(femorax::exec::parse_settings("flat_gather", s));
    auto eval = [&](femorax::exec::InternalForce& k, double amp, const femorax::StepContext& step) {
      auto hu = Kokkos::create_mirror_view(k.u);
      for (std::size_t i = 0; i < n; ++i) hu(i) = amp * std::sin(0.37 * static_cast<double>(i) + 0.1);
      Kokkos::deep_copy(k.u, hu);
      Kokkos::deep_copy(k.v, 0.0);
      k.step = step;
      k.compute(s);
      return host(k.f);
    };
    const double dt = 1.0e-3;
    const auto u1 = eval(fu, 1.0e-6, femorax::StepContext{}), d1 = eval(fd, 1.0e-6, femorax::StepContext{});
    // Bit for bit on host backends; on a GPU the damped and the undamped elements are two kernels,
    // which nvcc contracts differently (seen on the H200: 3.5e-16 of the value).
    double peak1 = 0.0;
    for (std::size_t i = 0; i < n; ++i) peak1 = std::max(peak1, std::fabs(u1[i]));
    for (std::size_t i = 0; i < n; ++i) {
      if (femorax::simd_width() > 1) ASSERT_NEAR(u1[i], d1[i], 1e-14 * peak1) << "static, equation " << i;
      else ASSERT_EQ(u1[i], d1[i]) << "static, equation " << i;
    }
    fu.commit_state();
    fd.commit_state();
    const femorax::StepContext step{dt, dt, 1};
    const auto u2 = eval(fu, -1.7e-6, step), d2 = eval(fd, -1.7e-6, step);
    const auto fl = femorax::registry::uniform_damping_filters(r);
    const double eta = femorax::uniform_damping_eta(r.ratio);
    femorax::UniformDampingStep us;
    us.dynamic = true;
    us.t = dt;
    us.dT = dt;
    const double factor = femorax::uniform_damping_stiffness_multiplier(fl, eta, us) - 1.0 - fl.kcorr;
    double peak = 0.0, err = 0.0, damping = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      peak = std::max(peak, std::abs(u2[i]));
      damping = std::max(damping, std::abs(d2[i] - u2[i]));
      err = std::max(err, std::abs(d2[i] - (u2[i] + factor * (u2[i] - u1[i]))));
    }
    double km = 1.0 - fl.kcorr;
    for (int i = 0; i < fl.nFilter; ++i) km += 2.0 * eta * fl.alpha[i];
    const double dtu = fu.min_critical_dt(femorax::ExplicitScheme::CentralDifference);
    const double dtd = fd.min_critical_dt(femorax::ExplicitScheme::CentralDifference);
    std::printf("[ Uniform damping on %s: one filter step against its closed form %.2e of the peak force (the "
                "damping force %.2e of it; factor %.4f); stable step %.6e, undamped %.6e, ratio %.6f (1 / sqrt(km) "
                "%.6f) ]\n",
                kind == 0 ? "displacement beams and a brace" : kind == 1 ? "force beams and a brace"
                                                                         : "force beams and a yielding fiber brace",
                err / peak, damping / peak, factor, dtd, dtu, dtd / dtu, 1.0 / std::sqrt(km));
    EXPECT_GT(damping, 0.01 * peak);
    if (kind < 2) {
      EXPECT_LE(err, 1e-11 * peak);
      EXPECT_NEAR(dtd / dtu, 1.0 / std::sqrt(km), 1e-9);
    } else {
      EXPECT_LT(dtd, dtu);
    }
  }
}

// Beam output for recorders (schema 1.10: VTKHDF force3D and localForce3D) through the output
// kernel: the braced cantilever (beams and a yielding fiber brace) after two committed force
// evaluations; every element's 12 values equal the element's own recorded_force /
// recorded_local_force on the host (bit for bit on CPUs), the brace's local force is -P, P, and
// the stress response of these elements (which they do not have) is zeros.
template <class Beam>
void member_output(bool force_beams) {
  using Bar = femorax::TrussSection3d<femorax::FiberSection3d<32>, 6>;
  Model m = braced_cantilever(true);
  if (force_beams)
    for (auto& g : m.elements)
      if (g.type == femorax::io::ElementType::DispBeamColumn) {
        g.type = femorax::io::ElementType::ForceBeamColumn;
        g.beam.points = 5;
      }
  const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
  const auto n = static_cast<std::size_t>(c.dofs.num_equations);
  femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
  femorax::exec::ForceSettings s;
  ASSERT_TRUE(femorax::exec::parse_settings("flat_gather", s));
  std::vector<femorax::io::Tag> tags;
  for (const auto& g : m.elements) tags.insert(tags.end(), g.tags.begin(), g.tags.end());
  const int sel = force.select_elements(tags);
  std::vector<double> u(n);
  for (const double amp : {0.02, -0.035}) {  // the brace yields
    auto hu = Kokkos::create_mirror_view(force.u);
    for (std::size_t i = 0; i < n; ++i) hu(i) = u[i] = amp * std::sin(0.37 * static_cast<double>(i) + 0.1);
    Kokkos::deep_copy(force.u, hu);
    Kokkos::deep_copy(force.v, 0.0);
    force.compute(s);
    force.commit_state();
  }
  const femorax::exec::Vec out("out", tags.size() * 12), out6("out6", tags.size() * 6);
  Kokkos::deep_copy(out6, 1.0);
  force.element_output(sel, 0, out6, 0);
  for (const double v : host(out6)) ASSERT_EQ(v, 0.0);
  // The same on the host, element by element, from the batches' committed states: the elements'
  // own compute through the same two steps.
  double peak = 0.0, worst = 0.0;
  for (const int which : {2, 3}) {
    force.element_output(sel, which, out, 0);
    const auto got = host(out);
    for (const auto& b : c.batches) {
      const bool truss = b.element == femorax::io::ElementType::TrussSection;
      for (std::int32_t e = 0; e < b.count; ++e) {
        double xe[2][3], ue[12], want[12], fe[12];
        for (int a = 0; a < 2; ++a) {
          const std::int32_t node = b.node[static_cast<std::size_t>(a) * b.padded + static_cast<std::size_t>(e)];
          for (int d = 0; d < 3; ++d) xe[a][d] = c.coords[static_cast<std::size_t>(d * c.dofs.num_nodes() + node)];
        }
        auto run = [&]<class El>(El*) {
          const auto p = std::make_unique<typename El::Params>(
              b.params[static_cast<std::size_t>(b.param[static_cast<std::size_t>(e)])].template params<El>());
          std::vector<double> sc(El::NSTATE + 1, 0.0), st(El::NSTATE + 1, 0.0);
          const int ps = femorax::point_state_size<El>();
          for (const double amp : {0.02, -0.035}) {
            for (int k = 0; k < 12; ++k) {
              const std::int32_t q = b.eq[static_cast<std::size_t>(k) * b.padded + static_cast<std::size_t>(e)];
              ue[k] = q >= 0 ? amp * std::sin(0.37 * static_cast<double>(q) + 0.1) : 0.0;
            }
            El::template compute<false>(*p, xe, ue, femorax::PointArray<const double>{sc.data(), 1, ps},
                                        femorax::PointArray<double>{st.data(), 1, ps}, fe, nullptr);
            std::swap(sc, st);
          }
          const femorax::PointArray<const double> com{sc.data(), 1, ps};
          if (which == 2) El::recorded_force(*p, xe, ue, com, want);
          else El::recorded_local_force(*p, xe, ue, com, want);
        };
        if (truss) run(static_cast<Bar*>(nullptr));
        else run(static_cast<Beam*>(nullptr));
        const auto row = static_cast<std::size_t>(
            std::find(tags.begin(), tags.end(), b.tag[static_cast<std::size_t>(e)]) - tags.begin());
        ASSERT_LT(row, tags.size());
        for (int k = 0; k < 12; ++k) {
          peak = std::max(peak, std::abs(want[k]));
          worst = std::max(worst, std::abs(got[row * 12 + static_cast<std::size_t>(k)] - want[k]));
        }
        if (truss && which == 3) {
          EXPECT_NE(want[6], 0.0);
          EXPECT_EQ(want[0], -want[6]);
        }
      }
    }
  }
  std::printf("[ member output (%s beams and a yielding brace) through the kernel against the elements' own "
              "recorded forces: %.2e of the peak %.3e ]\n",
              force_beams ? "force" : "displacement", worst / peak, peak);
  EXPECT_GT(peak, 0.0);
  EXPECT_LE(worst, 1e-12 * peak);
}

TEST(BeamKernels, MemberForcesThroughTheOutputKernel) {
  member_output<femorax::DispBeam3d<femorax::ElasticSection3d, 3>>(false);
  member_output<femorax::ForceBeam3d<femorax::ElasticSection3d, 5>>(true);
}

// Nodal loads (schema 1.8: the Plain pattern with a Linear series): the elastic cantilever under
// a tip force in x and a tip moment about x (torsion), applied in four LoadControl steps, has the
// Euler-Bernoulli tip deflection P L^3 / (3 E Iy), the rotation P L^2 / (2 E Iy) and the twist
// T L / (G J) at every load level (the displacement beam is exact for end loads); a load on a
// fixed DOF changes nothing; after loadConst and setTime 0 the load is held, so a Newmark stage
// without excitation stays at the static solution (released, the Linear series would give no
// load at t = 0 and the beam would swing through zero).
TEST(BeamKernels, NodalLoadsOnACantilever) {
  Model m = cantilever(0);
  const double P = 1000.0, T = 300.0;
  m.simple_series.push_back({5, true, 2.0, {}});  // Linear, factor 2
  femorax::io::PlainPattern pl;
  pl.tag = 9;
  pl.series = 5;
  pl.factor = 0.5;  // times the series' 2: the load factor is the time
  pl.node = {1 + kElems, 1 + kElems, 1};
  pl.dof = {1, 6, 2};  // the tip's x force and twist; a load on the fixed base
  pl.value = {P, T, 5.0e6};
  m.plain_patterns.push_back(pl);
  femorax::io::NodeRecorder nr;
  nr.file = temp_file("nodal_loads.txt");
  nr.response = femorax::io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  nr.nodes = {1 + kElems};
  nr.dofs = {1, 2, 3, 4, 5, 6};
  m.recorders.push_back({"d", nr, {}});
  m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
  m.process.push_back({"1", "", femorax::io::PatternStep{9}});
  femorax::io::AnalysisStep st;
  st.name = "push";
  st.type = femorax::io::AnalysisType::Static;
  st.num_steps = 4;
  st.integrator = femorax::io::Integrator::LoadControl;
  st.load_increment = 0.25;
  st.algorithm = femorax::io::Algorithm::Newton;
  st.numberer = "Plain";
  st.system = "BandGeneral";
  st.test_type = femorax::io::TestType::NormDispIncr;
  st.test_tol = 1e-14;
  st.test_max_iter = 10;
  m.process.push_back({"2", "", st});
  m.process.push_back({"3", "", femorax::io::LoadConstStep{}});
  m.process.push_back({"4", "", femorax::io::SetTimeStep{0.0}});
  femorax::io::AnalysisStep dyn;
  dyn.name = "hold";
  dyn.type = femorax::io::AnalysisType::Transient;
  dyn.dt = 1e-3;
  dyn.num_steps = 20;
  dyn.integrator = femorax::io::Integrator::Newmark;
  dyn.gamma = 0.5;
  dyn.beta = 0.25;
  dyn.algorithm = femorax::io::Algorithm::Newton;
  dyn.numberer = "Plain";
  dyn.system = "BandGeneral";
  dyn.test_type = femorax::io::TestType::NormDispIncr;
  dyn.test_tol = 1e-14;
  dyn.test_max_iter = 10;
  m.process.push_back({"5", "", dyn});
  femorax::exec::RunOptions o;
  o.verbose = false;
  femorax::exec::run_model(m, o);
  const auto rows = read_rows(nr.file);
  ASSERT_EQ(rows.size(), 24u);
  const double ux = P * kH * kH * kH / (3.0 * E * Iy), ry = P * kH * kH / (2.0 * E * Iy), rz = T * kH / (G * J);
  double worst = 0.0, hold = 0.0;
  for (std::size_t k = 0; k < rows.size(); ++k) {
    const double lambda = k < 4 ? 0.25 * static_cast<double>(k + 1) : 1.0;
    const auto& r = rows[k];
    const double d = std::max({std::abs(r[1] - lambda * ux) / ux, std::abs(std::abs(r[5]) - lambda * ry) / ry,
                               std::abs(r[6] - lambda * rz) / rz, std::abs(r[2]) / ux, std::abs(r[3]) / ux});
    (k < 4 ? worst : hold) = std::max(k < 4 ? worst : hold, d);
  }
  std::printf("[ nodal loads on the cantilever: the tip within %.2e of Euler-Bernoulli over four load levels; held "
              "by loadConst through 20 Newmark steps within %.2e ]\n", worst, hold);
  EXPECT_LE(worst, 1e-9);
  EXPECT_LE(hold, 1e-9);
}

// Element loads on beams (schema 1.11) through run_model: the cantilever (six elements) under a
// uniform load in its local z (global x here) from a Plain pattern with a Linear series, in four
// LoadControl steps: the tip deflection w H^4 / (8 E Iy) and rotation w H^3 / (6 E Iy) at every
// load level (the displacement beam's nodal values are exact with the fixed-end forces; the
// force beam is exact); then held by loadConst through a Newmark stage and through an explicit
// CentralDifference stage (the load factor reaches the kernels in the step context there too).
TEST(BeamKernels, ElementLoadsOnACantilever) {
  for (const bool force_beams : {false, true})
    for (const bool explicit_hold : {false, true}) {
      Model m = cantilever(0);
      if (force_beams)
        for (auto& g : m.elements) {
          g.type = femorax::io::ElementType::ForceBeamColumn;
          g.beam.points = 5;
        }
      const double w = 800.0;
      m.simple_series.push_back({5, true, 2.0, {}});  // Linear, factor 2
      femorax::io::PlainPattern pl;
      pl.tag = 9;
      pl.series = 5;
      pl.factor = 0.5;
      femorax::io::ElementLoad a, b;  // two loads of the pattern on every element: summed
      for (const auto& g : m.elements) a.elements.insert(a.elements.end(), g.tags.begin(), g.tags.end());
      b = a;
      a.id = "000000";
      a.z = 0.75 * w;
      b.id = "000001";
      b.z = 0.25 * w;
      pl.element_loads = {a, b};
      m.plain_patterns.push_back(pl);
      femorax::io::NodeRecorder nr;
      nr.file = temp_file("element_loads.txt");
      nr.response = femorax::io::NodeResponse::Disp;
      nr.time = true;
      nr.precision = 17;
      nr.nodes = {1 + kElems};
      nr.dofs = {1, 2, 3, 4, 5, 6};
      m.recorders.push_back({"d", nr, {}});
      m.process.push_back({"0", "", femorax::io::RecorderStep{"d"}});
      m.process.push_back({"1", "", femorax::io::PatternStep{9}});
      femorax::io::AnalysisStep st;
      st.name = "load";
      st.type = femorax::io::AnalysisType::Static;
      st.num_steps = 4;
      st.integrator = femorax::io::Integrator::LoadControl;
      st.load_increment = 0.25;
      st.algorithm = femorax::io::Algorithm::Newton;
      st.numberer = "Plain";
      st.system = "BandGeneral";
      st.test_type = femorax::io::TestType::NormDispIncr;
      st.test_tol = 1e-14;
      st.test_max_iter = 10;
      m.process.push_back({"2", "", st});
      m.process.push_back({"3", "", femorax::io::LoadConstStep{}});
      m.process.push_back({"4", "", femorax::io::SetTimeStep{0.0}});
      femorax::io::AnalysisStep dyn;
      dyn.name = "hold";
      dyn.type = femorax::io::AnalysisType::Transient;
      dyn.num_steps = 20;
      if (explicit_hold) {
        dyn.dt = 1e-4;
        dyn.integrator = femorax::io::Integrator::CentralDifference;
      } else {
        dyn.dt = 1e-3;
        dyn.integrator = femorax::io::Integrator::Newmark;
        dyn.gamma = 0.5;
        dyn.beta = 0.25;
        dyn.algorithm = femorax::io::Algorithm::Newton;
        dyn.numberer = "Plain";
        dyn.system = "BandGeneral";
        dyn.test_type = femorax::io::TestType::NormDispIncr;
        dyn.test_tol = 1e-14;
        dyn.test_max_iter = 10;
      }
      m.process.push_back({"5", "", dyn});
      femorax::exec::RunOptions o;
      o.verbose = false;
      femorax::exec::run_model(m, o);
      const auto rows = read_rows(nr.file);
      ASSERT_EQ(rows.size(), 24u);
      const double ux = w * kH * kH * kH * kH / (8.0 * E * Iy), ry = w * kH * kH * kH / (6.0 * E * Iy);
      double worst = 0.0, hold = 0.0;
      for (std::size_t k = 0; k < rows.size(); ++k) {
        const double lambda = k < 4 ? 0.25 * static_cast<double>(k + 1) : 1.0;
        const auto& r = rows[k];
        const double d = std::max({std::abs(std::abs(r[1]) - lambda * ux) / ux, std::abs(std::abs(r[5]) - lambda * ry) / ry,
                                   std::abs(r[2]) / ux, std::abs(r[3]) / ux});
        (k < 4 ? worst : hold) = std::max(k < 4 ? worst : hold, d);
      }
      std::printf("[ a uniform element load on the cantilever of %s beams: the tip within %.2e of w H^4 / (8 E I) and "
                  "w H^3 / (6 E I) over four load levels; held by loadConst through 20 %s steps within %.2e ]\n",
                  force_beams ? "force" : "displacement", worst, explicit_hold ? "CentralDifference" : "Newmark", hold);
      EXPECT_LE(worst, 1e-9);
      EXPECT_LE(hold, 1e-8);
    }
}

// The nodes of a Rayleigh region (schema 1.9): a mass on a node that no element touches (a floor
// mass on a diaphragm's master node; here a node on a rigid link off the cantilever's tip) takes the
// region's alphaM only when the region names the node, as OpenSees' `region -node` and its global
// `rayleigh` command do. Without it the mass is undamped.
TEST(BeamKernels, RayleighRegionNodesDampMassesOffTheElements) {
  for (const bool named : {false, true}) {
    Model m = cantilever(0);
    m.nodes.tags.push_back(300);
    m.nodes.ndf.push_back(6);
    m.nodes.coords.insert(m.nodes.coords.end(), {1.5, 2.0, kH});
    m.rigid_links.push_back({"beam", 1 + kElems, 300});
    const double mass = 250.0, alphaM = 0.4545;
    for (int d = 1; d <= 3; ++d) {
      m.mass.node.push_back(300);
      m.mass.dof.push_back(d);
      m.mass.value.push_back(mass);
    }
    femorax::io::RayleighRegion r;
    r.alphaM = alphaM;
    r.elements = m.elements[0].tags;
    if (named) r.nodes = {300};
    m.rayleigh.push_back(r);
    femorax::compile::CompileOptions co;
    co.renumbering = femorax::compile::Renumbering::Off;
    const auto c = femorax::compile::compile_model(m, co);
    const std::int32_t node = c.dofs.num_nodes() - 1;  // node 300, the last one
    for (int d = 0; d < 3; ++d) {
      const auto q = static_cast<std::size_t>(c.dofs.equation(node, d));
      ASSERT_GE(c.dofs.equation(node, d), c.dofs.num_equations);  // constrained: on its slot
      EXPECT_DOUBLE_EQ(c.nodal_mass[q], mass);
      EXPECT_DOUBLE_EQ(c.nodal_alpha_mass[q], named ? alphaM * mass : 0.0) << named;
    }
  }
}

// A fiber section beyond the largest size class, or with more uniaxial materials than a section
// holds, is refused with a message (docs/design.md, "Fiber sections and uniaxial materials").
TEST(BeamKernels, FiberSectionLimitsAreRefused) {
  auto with = [](int fibers, int materials) {
    Model m = cantilever(0);
    femorax::io::FiberSection3dData fs;
    fs.GJ = 1.0;
    for (int k = 0; k < materials; ++k) fs.materials.push_back({0, {E, E, 0, 0, 0, 0, 0}});
    for (int k = 0; k < fibers; ++k) {
      fs.fibers.insert(fs.fibers.end(), {0.01 * k, 0.0, 0.01});
      fs.material.push_back(0);
    }
    m.materials[0].data = fs;
    return m;
  };
  EXPECT_NO_THROW(femorax::io::check_supported(with(femorax::io::kMaxFibers, 4), femorax::io::Capabilities{}));
  EXPECT_THROW(femorax::io::check_supported(with(femorax::io::kMaxFibers + 1, 1), femorax::io::Capabilities{}),
               femorax::io::UnsupportedComponent);
  EXPECT_THROW(femorax::io::check_supported(with(8, 5), femorax::io::Capabilities{}),
               femorax::io::UnsupportedComponent);
  EXPECT_THROW(femorax::io::check_supported(with(0, 1), femorax::io::Capabilities{}),
               femorax::io::UnsupportedComponent);
}

// A force-based beam whose element iteration does not converge fails the step (decided with the
// user; OpenSees' update() returns -1): an impossible tolerance makes every iteration fail. The
// explicit stage stops naming the element; the implicit attempt fails with the same message (the
// step then fails: no retries here).
TEST(BeamKernels, ForceBeamFailedIterationFailsTheStep) {
  using FB = femorax::ForceBeam3d<femorax::ElasticSection3d, 5>;
  {
    FB::Params p{};
    p.mat = {E, A, Iz, Iy, G, J};
    p.transf.vecxz[0] = 1.0;
    p.tol = -1.0;
    const double xe[2][3] = {{0, 0, 0}, {0, 0, 3}};
    double u[12] = {}, f[12];
    u[6] = 1e-3;
    std::vector<double> sc(FB::NSTATE, 0.0), st(FB::NSTATE, 0.0);
    FB::compute<false>(p, xe, u, {sc.data(), 1, FB::POINT_STATE}, {st.data(), 1, FB::POINT_STATE}, f, nullptr);
    EXPECT_FALSE(FB::converged({st.data(), 1, FB::POINT_STATE}));
    p.tol = 1e-12;
    FB::compute<false>(p, xe, u, {sc.data(), 1, FB::POINT_STATE}, {st.data(), 1, FB::POINT_STATE}, f, nullptr);
    EXPECT_TRUE(FB::converged({st.data(), 1, FB::POINT_STATE}));
  }
  for (const bool implicit : {false, true}) {
    Model m = cantilever(0);
    for (auto& g : m.elements) {
      g.type = femorax::io::ElementType::ForceBeamColumn;
      g.beam.points = 5;
      g.beam.tolerance = -1.0;
    }
    femorax::io::PathSeries ps;
    ps.tag = 1;
    ps.dt = 1e-4;
    for (int k = 0; k <= 30; ++k) ps.values.push_back(1.0);
    m.time_series.push_back(ps);
    m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
    m.process.push_back({"1", "", femorax::io::PatternStep{2}});
    femorax::io::AnalysisStep a;
    a.name = "shake";
    a.dt = 1e-5;
    a.num_steps = 20;
    a.integrator = femorax::io::Integrator::CentralDifference;
    if (implicit) {
      a.type = femorax::io::AnalysisType::Transient;
      a.integrator = femorax::io::Integrator::Newmark;
      a.gamma = 0.5;
      a.beta = 0.25;
      a.algorithm = femorax::io::Algorithm::Newton;
      a.numberer = "Plain";
      a.system = "BandGeneral";
      a.test_type = femorax::io::TestType::NormDispIncr;
      a.test_tol = 1e-12;
      a.test_max_iter = 10;
    }
    m.process.push_back({"2", "", a});
    femorax::exec::RunOptions o;
    o.verbose = false;
    o.nan_check_interval = 5;
    try {
      femorax::exec::run_model(m, o);
      ADD_FAILURE() << "expected the run to stop (" << (implicit ? "Newmark" : "CentralDifference") << ")";
    } catch (const femorax::io::ModelError& e) {
      const std::string w = e.what();
      std::printf("[ %s: %s ]\n", implicit ? "Newmark" : "CentralDifference", w.c_str());
      EXPECT_NE(w.find("element iteration of element"), std::string::npos) << w;
    }
  }
}

}  // namespace
