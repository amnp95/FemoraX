// FourNodeShell and ThreeNodeShell through the real kernels and whole runs (docs/design.md, "Shells"): a curved, distorted
// panel of two thicknesses against the host reference assembly (the force in every kernel variant, the implicit operator, its
// diagonal, the ground motion's mass) and against host recurrences (explicit and Newmark); the shapes kept once; the rotary
// inertia of explicit stages; a simply supported plate under a load put on at once against Mindlin's plate, static, explicit
// and implicit; the stable step; the recorder's cells; what is refused.

#include "../common/shell_models.hpp"
#include "compile/batches.hpp"
#include "exec/force_settings.hpp"
#include "exec/explicit_analysis.hpp"
#include "exec/recorders.hpp"
#include "exec/internal_force.hpp"
#include "exec/runtime.hpp"
#include "io/support.hpp"
#include "physics/elements/four_node_shell.hpp"
#include "physics/elements/three_node_shell.hpp"
#include "physics/sections/elastic_shell_section.hpp"

#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <Kokkos_Core.hpp>
#include <gtest/gtest.h>
#include <hdf5.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace femorax;
using io::ElementType;
using io::Model;

const ElementType kShells[] = {ElementType::FourNodeShell, ElementType::ThreeNodeShell};
constexpr double kPi = 3.14159265358979323846;

// A curved panel, its lower edge fixed: warped and distorted elements, two thicknesses.
Model panel(ElementType type, int n = 5, int m = 6, double distort = 0.15) {
  Model out = femorax::testing::shell_surface(
      type, n, m,
      [](double s, double t) {
        return std::array<double, 3>{3.0 * s, 0.6 * std::sin(1.7 * s) + 0.2 * t * t, 4.0 * t + 0.1 * s * t};
      },
      distort, {3.0e7, 0.2, 0.25, 2.5, 1.0}, {2.0e7, 0.25, 0.12, 2.4, 0.7});
  femorax::testing::fix_nodes(out, 1, n + 1);
  return out;
}

void damp(Model& m, double alphaM, double betaK, double betaKinit, double betaKcomm) {
  io::RayleighRegion r;
  r.alphaM = alphaM, r.betaK = betaK, r.betaKinit = betaKinit, r.betaKcomm = betaKcomm;
  for (const auto& g : m.elements) r.elements.insert(r.elements.end(), g.tags.begin(), g.tags.end());
  m.rayleigh.push_back(r);
}

exec::Vec device(const std::vector<double>& v) {
  exec::Vec d("v", v.size());
  auto h = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < v.size(); ++i) h(i) = v[i];
  Kokkos::deep_copy(d, h);
  return d;
}
std::vector<double> host(const exec::Vec& v) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), v);
  return std::vector<double>(h.data(), h.data() + h.extent(0));
}
double largest(const std::vector<double>& v) {
  double m = 0.0;
  for (const double x : v) m = std::max(m, std::abs(x));
  return m;
}
double difference(const std::vector<double>& a, const std::vector<double>& b) {  // over the largest value of b
  EXPECT_EQ(a.size(), b.size());
  double d = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) d = std::max(d, std::abs(a[i] - b[i]));
  return d / largest(b);
}
std::vector<double> wave(std::size_t n, double amplitude, double k) {
  std::vector<double> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = amplitude * std::sin(k * static_cast<double>(i) + 0.3);
  return v;
}

// K, M and the Rayleigh C from the elements' own functions on the host, M r of a ground motion along each axis. (The common
// reference assembly compiles every element and material: minutes.)
struct Reference {
  Eigen::SparseMatrix<double> K, M, C;
  std::vector<double> Mr[3];

  explicit Reference(const compile::Compiled& c) {
    const auto n = static_cast<std::size_t>(c.dofs.num_equations);
    for (auto& v : Mr) v.assign(n, 0.0);
    std::vector<Eigen::Triplet<double>> t[3];
    for (const auto& b : c.batches) {
      if (b.element == ElementType::FourNodeShell) add<FourNodeShell<ElasticShellSection>>(c, b, t);
      else add<ThreeNodeShell<ElasticShellSection>>(c, b, t);
    }
    int k = 0;
    for (auto* A : {&K, &M, &C}) {
      A->resize(c.dofs.num_equations, c.dofs.num_equations);
      A->setFromTriplets(t[k].begin(), t[k].end());
      ++k;
    }
  }
  static std::vector<double> multiply(const Eigen::SparseMatrix<double>& A, const std::vector<double>& x) {
    const Eigen::VectorXd y = A * Eigen::Map<const Eigen::VectorXd>(x.data(), static_cast<Eigen::Index>(x.size()));
    return std::vector<double>(y.data(), y.data() + y.size());
  }

 private:
  template <class E>
  void add(const compile::Compiled& c, const compile::Batch& b, std::vector<Eigen::Triplet<double>> (&t)[3]) {
    const auto P = static_cast<std::size_t>(b.padded), N = static_cast<std::size_t>(c.dofs.num_nodes());
    std::vector<double> ke(E::NDOF * E::NDOF), zero(E::NDOF, 0.0), fe(E::NDOF), me(E::NDOF);
    for (std::size_t e = 0; e < static_cast<std::size_t>(b.count); ++e) {
      const auto& set = b.params[static_cast<std::size_t>(b.param[e])];
      const auto p = set.template params<E>();
      double xe[E::NNODE][3];
      for (std::size_t a = 0; a < E::NNODE; ++a)
        for (std::size_t d = 0; d < 3; ++d) xe[a][d] = c.coords[d * N + static_cast<std::size_t>(b.node[a * P + e])];
      E::template compute<true>(p, Rayleigh{}, xe, zero.data(), zero.data(), {}, {}, fe.data(),
                                reinterpret_cast<double(*)[E::NDOF]>(ke.data()));
      E::lumped_mass_dof(p, xe, me.data());
      const Rayleigh& r = set.damping;
      for (std::size_t i = 0; i < E::NDOF; ++i) {
        const std::int32_t q = b.eq[i * P + e];
        if (q < 0) continue;
        t[1].emplace_back(q, q, me[i]);
        t[2].emplace_back(q, q, r.alphaM * me[i]);
        if (i % 6 < 3) Mr[i % 6][static_cast<std::size_t>(q)] += me[i];
        for (std::size_t j = 0; j < E::NDOF; ++j) {
          const std::int32_t s = b.eq[j * P + e];
          if (s < 0) continue;
          t[0].emplace_back(q, s, ke[i * E::NDOF + j]);
          t[2].emplace_back(q, s, (r.betaK + r.betaKinit + r.betaKcomm) * ke[i * E::NDOF + j]);
        }
      }
    }
  }
};

TEST(ShellKernels, ForceEqualsTheReferenceAssemblyInEveryVariant) {
  for (const auto type : kShells) {
    SCOPED_TRACE(io::to_string(type));
    Model m = panel(type);
    damp(m, 0.4, 1e-3, 5e-4, 2e-4);
    compile::CompileOptions co;
    co.simd_width = simd_width();
    co.build_coloring = true;
    const auto c = compile::compile_model(m, co);
    const auto n = static_cast<std::size_t>(c.dofs.num_equations);
    const Reference ref(c);
    const auto u = wave(n, 1e-4, 0.37), v = wave(n, 1e-2, 0.59);
    auto want = ref.multiply(ref.K, u);
    const auto Cv = ref.multiply(ref.C, v);
    for (std::size_t i = 0; i < n; ++i) want[i] += Cv[i];
    for (const auto cache : {exec::GeometryCache::On, exec::GeometryCache::Off}) {
      exec::InternalForce force(c, cache);
      EXPECT_EQ(force.has_geometry_cache(), cache == exec::GeometryCache::On);
      Kokkos::deep_copy(force.u, device(u));
      Kokkos::deep_copy(force.v, device(v));
      std::vector<double> base[2];  // gather and colored add the same terms in different (fixed) orders
      for (const auto& s : exec::all_variants(force)) {
        force.compute(s);
        const auto f = host(force.f);
        EXPECT_LE(difference(f, want), 1e-12) << exec::to_string(s);
        if (!s.deterministic()) continue;
        auto& first = base[s.scatter == exec::Scatter::Colored];
        if (first.empty()) first = f;
        else EXPECT_EQ(f, first) << exec::to_string(s);
      }
    }
  }
}

TEST(ShellKernels, OperatorEqualsTheReferenceAssembly) {
  for (const auto type : kShells) {
    SCOPED_TRACE(io::to_string(type));
    Model m = panel(type);
    damp(m, 0.3, 1e-3, 5e-4, 2e-4);
    compile::CompileOptions co;
    co.simd_width = simd_width();
    const auto c = compile::compile_model(m, co);
    const auto n = static_cast<std::size_t>(c.dofs.num_equations);
    const Reference ref(c);
    const auto x = wave(n, 1.0, 0.53);
    const exec::Vec du = device(wave(n, 1e-4, 0.31)), dx = device(x), dy("y", n);
    for (const auto cache : {exec::GeometryCache::On, exec::GeometryCache::Off}) {
      exec::InternalForce force(c, cache);
      for (const bool initial : {false, true}) {
        OperatorCoefficients k;
        k.stiffness = 1.3, k.damping = 0.7, k.mass = 2.1e4, k.initial = initial;
        const Eigen::SparseMatrix<double> A = k.stiffness * ref.K + k.damping * ref.C + k.mass * ref.M;
        const exec::OperatorSettings s = force.resolve(exec::OperatorSettings{});
        force.apply_operator(k, s, du, dx, dy);
        EXPECT_LE(difference(host(dy), ref.multiply(A, x)), 1e-12);
        force.operator_diagonal(k, s, du, dy);
        std::vector<double> diagonal(n);
        for (std::size_t i = 0; i < n; ++i) diagonal[i] = A.coeff(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i));
        EXPECT_LE(difference(host(dy), diagonal), 1e-12);
      }
      for (int dir = 0; dir < 3; ++dir) {
        force.mass_times_ground(dir, exec::OperatorSettings{}, du, dy);
        EXPECT_LE(difference(host(dy), ref.Mr[dir]), 1e-12) << "direction " << dir;
      }
    }
  }
}

// Elements of one shape and section keep one stiffness. The two thicknesses never share, nor do the distorted elements.
TEST(ShellKernels, EqualShapesKeepOneStiffness) {
  for (const auto type : kShells) {
    SCOPED_TRACE(io::to_string(type));
    Model m = femorax::testing::shell_surface(type, 12, 16, [](double s, double t) { return std::array<double, 3>{6.0 * s, 8.0 * t, 0.0}; }, 0.0,
                      {3.0e7, 0.2, 0.25, 2.5, 1.0}, {3.0e7, 0.2, 0.12, 2.5, 1.0});
    femorax::testing::fix_nodes(m, 1, 13);
    const std::size_t apart = 7 * 13 + 5;  // one inner node moved: the elements around it have shapes of their own
    m.nodes.coords[3 * apart] += 0.11, m.nodes.coords[3 * apart + 2] += 0.07;
    compile::CompileOptions co;
    co.simd_width = std::max(8, simd_width());  // hosts share too, here
    const auto shared = compile::compile_model(m, co);
    co.share_shapes = false;
    const auto own = compile::compile_model(m, co);
    ASSERT_EQ(shared.batches.size(), 1u);
    const auto& b = shared.batches[0];
    ASSERT_FALSE(b.shape.empty());
    // Every element's shape and parameters are its row's.
    for (std::int32_t e = 0; e < b.count; ++e)
      EXPECT_EQ(b.param[static_cast<std::size_t>(e)],
                b.param[static_cast<std::size_t>(b.shape_element[static_cast<std::size_t>(b.shape[static_cast<std::size_t>(e)])])]);
    const std::size_t shapes = std::set<std::int32_t>(b.shape.begin(), b.shape.begin() + b.count).size();
    EXPECT_LT(shapes, type == ElementType::FourNodeShell ? 17u : 33u);
    EXPECT_EQ(b.geometry_rows(), static_cast<int>((shapes + co.simd_width - 1) / co.simd_width * co.simd_width));
    exec::InternalForce ks(shared, exec::GeometryCache::On), ko(own, exec::GeometryCache::On);
    EXPECT_LT(ks.geometry_cache_bytes(), ko.geometry_cache_bytes() / 4);
    const auto n = static_cast<std::size_t>(ks.num_equations());
    const exec::Vec x = device(wave(n, 1.0, 0.41)), ys("ys", n), yo("yo", n);
    for (exec::InternalForce* k : {&ks, &ko}) Kokkos::deep_copy(k->u, device(wave(n, 1e-4, 0.37)));
    double worst = 0.0;
    for (const auto& s : exec::all_variants(ks)) {
      if (!s.deterministic()) continue;
      ks.compute(s), ko.compute(s);
      worst = std::max(worst, difference(host(ks.f), host(ko.f)));
    }
    const OperatorCoefficients coef{1.0, 30.0, 1e4};
    const auto s = ks.resolve(exec::OperatorSettings{});
    ks.apply_operator(coef, s, ks.u, x, ys), ko.apply_operator(coef, s, ko.u, x, yo);
    worst = std::max(worst, difference(host(ys), host(yo)));
    std::printf("[ %s: %zu shapes for %d shells; within %.1e of each shell's own stiffness ]\n", io::to_string(type),
                shapes, b.count, worst);
    EXPECT_LE(worst, 1e-12);
  }
}

// Explicit stages: the host's masses and the kernels' mass-proportional damping use the same rotary inertia, at least the
// section's; the translations and the implicit operator keep the section's own mass.
TEST(ShellKernels, ExplicitStagesRaiseTheRotaryInertiaOnly) {
  for (const auto type : kShells) {
    SCOPED_TRACE(io::to_string(type));
    const double alpha = 0.8;
    Model m = panel(type);
    damp(m, alpha, 0.0, 0.0, 0.0);
    const auto c = compile::compile_model(m, compile::CompileOptions{});
    const auto n = static_cast<std::size_t>(c.dofs.num_equations);
    const Reference ref(c);
    exec::InternalForce force(c, exec::GeometryCache::On);
    const auto v = wave(n, 1.0, 0.59);
    const exec::Vec x = device(v), y("y", n), zero("zero", n);
    Kokkos::deep_copy(force.v, x);
    const auto own = ref.multiply(ref.M, v);
    double raised = 0.0;
    for (const bool lumped : {false, true, false}) {
      EXPECT_EQ(force.set_explicit_mass(lumped), 0) << "no shell asks for a consistent mass";
      force.compute(exec::default_force_settings());
      std::vector<double> want(n);
      for (std::size_t i = 0; i < n; ++i) want[i] = alpha * (lumped ? c.lumped_mass[i] * v[i] : own[i]);
      EXPECT_LE(difference(host(force.f), want), 1e-13);
    }
    OperatorCoefficients k;
    k.stiffness = 0.0, k.mass = 1.0;
    force.apply_operator(k, force.resolve(exec::OperatorSettings{}), zero, x, y);
    EXPECT_LE(difference(host(y), own), 1e-13);
    for (std::size_t i = 0; i < n; ++i) {
      const double mass = ref.M.coeff(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i));
      if (c.eq_dof[i] < 3) EXPECT_NEAR(c.lumped_mass[i], mass, 1e-13 * mass);
      else EXPECT_GE(c.lumped_mass[i], mass * (1.0 - 1e-13));
      raised = std::max(raised, c.lumped_mass[i] / mass);
    }
    EXPECT_GT(raised, 1.5);
  }
}

// ---- Whole runs ----

std::string temp_file(const std::string& name) {
  const auto d = std::filesystem::temp_directory_path() / ("femorax_test_shells_" + std::to_string(::getpid()));
  std::filesystem::create_directories(d);
  return (d / name).string();
}

// The six displacements of the listed nodes in every recorded row, after the time.
std::vector<std::vector<double>> run(Model m, const std::vector<io::Tag>& nodes) {
  io::NodeRecorder nr;
  nr.file = temp_file("disp.txt");
  nr.response = io::NodeResponse::Disp;
  nr.time = true;
  nr.precision = 17;
  nr.nodes = nodes;
  nr.dofs = {1, 2, 3, 4, 5, 6};
  m.recorders.push_back({"disp", nr, {}});
  m.process.insert(m.process.begin(), {"recorder", "", io::RecorderStep{"disp"}});
  exec::RunOptions o;
  o.verbose = false;
  o.renumbering = compile::Renumbering::Off;
  exec::run_model(m, o);
  std::vector<std::vector<double>> rows;
  std::ifstream in(nr.file);
  for (std::string line; std::getline(in, line);) {
    std::istringstream s(line);
    std::vector<double> r;
    for (double x; s >> x;) r.push_back(x);
    if (!r.empty()) rows.push_back(r);
  }
  return rows;
}

enum class Kind { Static, Explicit, Newmark };
io::AnalysisStep stage(Kind kind, double dt, int steps) {
  io::AnalysisStep a;
  a.name = "stage";
  a.type = kind == Kind::Static ? io::AnalysisType::Static : io::AnalysisType::Transient;
  a.dt = dt;
  a.num_steps = steps;
  a.integrator = kind == Kind::Static ? io::Integrator::LoadControl
                                      : kind == Kind::Newmark ? io::Integrator::Newmark : io::Integrator::CentralDifference;
  a.load_increment = 1.0;
  a.gamma = 0.5;
  a.beta = 0.25;
  a.algorithm = kind == Kind::Explicit ? io::Algorithm::Linear : io::Algorithm::Newton;
  a.numberer = "Plain";
  a.system = "BandGeneral";
  a.test_type = io::TestType::NormDispIncr;
  a.test_tol = 1e-14;
  a.test_max_iter = 10;
  return a;
}

// The panel's base shaken along y (out of its plane, mostly), mass-proportional damping: the run against the recurrence with
// the reference assembly's matrices, explicit with the host's lumped mass.
TEST(ShellKernels, RunsFollowTheHostRecurrences) {
  for (const auto type : kShells)
    for (const auto kind : {Kind::Explicit, Kind::Newmark}) {
      const bool ex = kind == Kind::Explicit;
      SCOPED_TRACE(std::string(io::to_string(type)) + (ex ? ", CentralDifference" : ", Newmark"));
      Model m = panel(type);
      const double alpha = 3.0, beta = ex ? 0.0 : 2e-4;
      damp(m, alpha, beta, 0.0, 0.0);
      compile::CompileOptions co;
      co.renumbering = compile::Renumbering::Off;
      const auto c = compile::compile_model(m, co);
      const Reference ref(c);
      double dt = 1e-3;
      if (ex) {
        exec::InternalForce k(c, exec::GeometryCache::On);
        k.set_explicit_mass(true);
        dt = 0.5 * k.min_critical_dt(ExplicitScheme::CentralDifference);
      }
      const int steps = ex ? 600 : 150;
      io::PathSeries ps;
      ps.tag = 1;
      ps.dt = dt;
      for (int k = 0; k <= steps + 2; ++k) {
        const double s = std::sin(kPi * k / (0.4 * steps));
        ps.values.push_back(k < 0.4 * steps ? s * s : 0.0);
      }
      m.time_series.push_back(ps);
      m.patterns.push_back({2, 2, 1, 0.0, 1.0, {}});  // along y
      m.process.push_back({"1", "", io::PatternStep{2}});
      m.process.push_back({"2", "", stage(kind, dt, steps)});
      const auto rows = run(m, m.nodes.tags);
      ASSERT_EQ(rows.size(), static_cast<std::size_t>(steps));

      const auto n = static_cast<std::size_t>(c.dofs.num_equations);
      const double g = 0.5, b = 0.25;
      const double a0 = 1.0 / (b * dt * dt), a1 = g / (b * dt), a2 = 1.0 / (b * dt), a3 = 1.0 / (2 * b) - 1.0, a4 = g / b - 1.0,
                   a5 = dt / 2.0 * (g / b - 2.0);
      Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt;
      if (!ex) ldlt.compute(Eigen::SparseMatrix<double>(ref.K + a1 * ref.C + a0 * ref.M));
      std::vector<double> u(n, 0.0), before(n, 0.0), v(n, 0.0), acc(n, 0.0);
      double peak = 0.0, err = 0.0;
      for (int k = 0; k < steps; ++k) {
        const double ag = ps.values[static_cast<std::size_t>(ex ? k : k + 1)];
        if (ex) {
          const auto ku = ref.multiply(ref.K, u);
          for (std::size_t q = 0; q < n; ++q) {
            const double mq = c.lumped_mass[q], half = 0.5 * alpha * dt;
            const double load = -ku[q] - (c.eq_dof[q] == 1 ? mq * ag : 0.0);
            const double next = (2.0 * u[q] - (1.0 - half) * before[q] + dt * dt * load / mq) / (1.0 + half);
            before[q] = u[q], u[q] = next;
          }
        } else {
          std::vector<double> wm(n), wc(n);
          for (std::size_t q = 0; q < n; ++q)
            wm[q] = a0 * u[q] + a2 * v[q] + a3 * acc[q], wc[q] = a1 * u[q] + a4 * v[q] + a5 * acc[q];
          const auto Mw = ref.multiply(ref.M, wm), Cw = ref.multiply(ref.C, wc);
          Eigen::VectorXd rhs(static_cast<Eigen::Index>(n));
          for (std::size_t q = 0; q < n; ++q) rhs[static_cast<Eigen::Index>(q)] = -ag * ref.Mr[1][q] + Mw[q] + Cw[q];
          const Eigen::VectorXd next = ldlt.solve(rhs);
          for (std::size_t q = 0; q < n; ++q) {
            const double un = next[static_cast<Eigen::Index>(q)], an = a0 * (un - u[q]) - a2 * v[q] - a3 * acc[q];
            v[q] += dt * ((1.0 - g) * acc[q] + g * an);
            acc[q] = an, u[q] = un;
          }
        }
        for (std::int32_t node = 0; node < c.dofs.num_nodes(); ++node)
          for (int d = 0; d < 6; ++d) {
            const std::int32_t q = c.dofs.equation(node, d);
            if (q < 0) continue;
            const double want = u[static_cast<std::size_t>(q)];
            peak = std::max(peak, std::abs(want));
            err = std::max(err, std::abs(rows[static_cast<std::size_t>(k)][static_cast<std::size_t>(1 + 6 * node + d)] - want));
          }
      }
      std::printf("[ %s, %s: within %.1e of the host recurrence's peak %.2e ]\n", io::to_string(type),
                  ex ? "CentralDifference" : "Newmark", err / peak, peak);
      EXPECT_GT(peak, 0.0);
      EXPECT_LE(err, 1e-9 * peak);
    }
}

// A square plate (side 1) on hard simple supports under q sin(pi x) sin(pi y), put on at once: Mindlin's plate moves in that
// shape only, w(t) = w0 (1 - cos(omega t)) at its centre.
struct Mindlin {
  double w0, omega;  // for q = 1, shear factor 5/6, the section's own rotary inertia
  explicit Mindlin(const io::ElasticShellSectionData& s) {
    const double D = s.E * s.h * s.h * s.h / 12.0 / (1.0 - s.nu * s.nu), S = 5.0 / 6.0 * s.E * s.h / 2.0 / (1.0 + s.nu);
    const double k2 = 2.0 * kPi * kPi, rh = s.rho * s.h, ri = rh * s.h * s.h / 12.0;
    w0 = (D * k2 + S) / (S * k2 * D * k2);
    const double B = S * k2 * ri + rh * (D * k2 + S), C = S * k2 * D * k2;
    omega = std::sqrt(2.0 * C / (B + std::sqrt(B * B - 4.0 * rh * ri * C)));
  }
};

TEST(ShellKernels, ALoadPutOnASimplySupportedPlateAtOnce) {
  const int n = 16;
  for (const auto type : kShells)
    for (const double h : {0.02, 0.1}) {
      const io::ElasticShellSectionData section{3.0e7, 0.3, h, 2.4, 1.0};
      const Mindlin exact(section);
      Model m = femorax::testing::shell_surface(type, n, n, [](double s, double t) { return std::array<double, 3>{s, t, 0.0}; }, 0.0, section, section);
      io::PlainPattern load;
      load.tag = 9, load.series = 5;
      for (int j = 0; j <= n; ++j)
        for (int i = 0; i <= n; ++i) {
          const io::Tag node = j * (n + 1) + i + 1;
          const bool x = i == 0 || i == n, y = j == 0 || j == n;
          auto fix = [&](int d) { m.fix.node.push_back(node), m.fix.dof.push_back(d); };
          if (x || y) fix(1), fix(2), fix(3), fix(6);
          if (x) fix(4);  // no rotation along the edge
          if (y) fix(5);
          load.node.push_back(node), load.dof.push_back(3);
          load.value.push_back(std::sin(kPi * i / n) * std::sin(kPi * j / n) / n / n);
        }
      m.simple_series.push_back({5, false, 1.0, {}});
      m.plain_patterns.push_back(load);
      m.process.push_back({"1", "", io::PatternStep{9}});
      const io::Tag centre = (n / 2) * (n + 1) + n / 2 + 1;
      double period[2] = {}, still = 0.0;
      for (const auto kind : {Kind::Static, Kind::Explicit, Kind::Newmark}) {
        Model r = m;
        const double T = 2.0 * kPi / exact.omega;
        auto a = stage(kind, T / 200.0, 220);
        if (kind == Kind::Explicit) {
          const auto c = compile::compile_model(m, compile::CompileOptions{});
          exec::InternalForce k(c, exec::GeometryCache::On);
          k.set_explicit_mass(true);
          a.dt = 0.9 * k.min_critical_dt(ExplicitScheme::CentralDifference);
          a.num_steps = static_cast<int>(1.1 * T / a.dt);
        }
        if (kind == Kind::Static) a.num_steps = 1, a.solver_max_iterations = 20000, a.test_tol = 1e-12;
        r.process.push_back({"2", "", a});
        const auto rows = run(r, {centre});
        if (kind == Kind::Static) {
          still = rows.at(0).at(3);
          EXPECT_NEAR(still / exact.w0, 1.0, 0.012);
          continue;
        }
        // The time and size of the largest deflection (half a period), from the parabola through the three highest values.
        std::size_t at = 1;
        for (std::size_t k = 1; k + 1 < rows.size(); ++k)
          if (rows[k][3] > rows[at][3]) at = k;
        const double y0 = rows[at - 1][3], y1 = rows[at][3], y2 = rows[at + 1][3], bend = y0 - 2.0 * y1 + y2;
        const double top = rows[at][0] + 0.5 * a.dt * (y0 - y2) / bend, high = y1 - 0.125 * (y0 - y2) * (y0 - y2) / bend;
        period[kind == Kind::Newmark] = 2.0 * top / T;
        EXPECT_NEAR(2.0 * top / T, 1.0, 0.012);
        EXPECT_NEAR(high / (2.0 * still), 1.0, 0.005);
      }
      std::printf("[ %s, h / a = %.2f: deflection %.4f, period %.4f (explicit) and %.4f (Newmark) of Mindlin's plate ]\n",
                  io::to_string(type), h, still / exact.w0, period[0], period[1]);
    }
}

TEST(ShellKernels, StableBelowTheElementBoundAndNotFarAboveIt) {
  for (const auto type : kShells) {
    SCOPED_TRACE(io::to_string(type));
    Model m0 = panel(type);
    io::PlainPattern load;
    load.tag = 9, load.series = 5;
    load.node = {static_cast<io::Tag>(m0.nodes.tags.size()), 23}, load.dof = {2, 6}, load.value = {1.0, 0.1};
    m0.simple_series.push_back({5, false, 1.0, {}});
    m0.plain_patterns.push_back(load);
    m0.process.push_back({"1", "", io::PatternStep{9}});
    double dt;
    {
      const auto c = compile::compile_model(m0, compile::CompileOptions{});
      exec::InternalForce k(c, exec::GeometryCache::On);
      k.set_explicit_mass(true);
      dt = k.min_critical_dt(ExplicitScheme::CentralDifference);
    }
    auto peak = [&](double factor) {
      Model m = m0;
      auto a = stage(Kind::Explicit, factor * dt, 20000);
      a.allow_unstable_dt = factor > 1.0;
      m.process.push_back({"2", "", a});
      double p = 0.0;
      try {
        for (const auto& r : run(m, {static_cast<io::Tag>(m.nodes.tags.size())}))
          for (std::size_t i = 1; i < r.size(); ++i) p = std::max(p, std::isfinite(r[i]) ? std::abs(r[i]) : 1e300);
      } catch (const io::ModelError&) {
        return 1e300;  // the run stopped at values that are not finite
      }
      return p;
    };
    const double half = peak(0.5), below = peak(0.999), above = peak(2.0);
    std::printf("[ %s: element bound %.3e s; largest motion %.3f times that at half the step at 0.999 of it, %.1e at 2 ]\n",
                io::to_string(type), dt, below / half, above / half);
    EXPECT_NEAR(below / half, 1.0, 0.05);
    EXPECT_GT(above, 1e6 * half);
  }
}

template <class T>
std::vector<T> read_all(hid_t f, const char* name, hid_t type) {
  const hid_t d = H5Dopen2(f, name, H5P_DEFAULT), s = H5Dget_space(d);
  std::vector<T> v(static_cast<std::size_t>(H5Sget_simple_extent_npoints(s)));
  EXPECT_GE(H5Dread(d, type, H5S_ALL, H5S_ALL, H5P_DEFAULT, v.data()), 0);
  H5Sclose(s);
  H5Dclose(d);
  return v;
}

TEST(ShellKernels, TheRecordersCells) {
  for (const auto type : kShells) {
    SCOPED_TRACE(io::to_string(type));
    Model m = panel(type);
    io::VtkhdfRecorder r;
    r.file = temp_file("mesh.vtkhdf");
    std::filesystem::remove(r.file);
    r.dT = 0.0;
    r.responses = {"disp"};
    m.recorders.push_back({"mesh", r, {}});
    m.process.push_back({"1", "", io::RecorderStep{"mesh"}});
    m.process.push_back({"2", "", stage(Kind::Newmark, 1e-3, 1)});
    exec::RunOptions o;
    o.verbose = false;
    exec::run_model(m, o);
    const hid_t f = H5Fopen(r.file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
    ASSERT_GE(f, 0);
    const auto conn = read_all<long long>(f, "/VTKHDF/Connectivity", H5T_NATIVE_LLONG);
    const auto types = read_all<unsigned char>(f, "/VTKHDF/Types", H5T_NATIVE_UCHAR);
    H5Fclose(f);
    std::vector<long long> want;
    for (const auto& g : m.elements)
      for (const auto t : g.connectivity) want.push_back(t - 1);
    EXPECT_EQ(conn, want);
    EXPECT_EQ(types.size(), m.elements[0].size() + m.elements[1].size());
    for (const auto t : types) EXPECT_EQ(t, type == ElementType::FourNodeShell ? 9 : 5);  // VTK_QUAD, VTK_TRIANGLE
  }
}

// The VTKHDF response shellForce8 through the output kernel: each shell's section forces averaged over its points, as the
// element's own functions on the host give them, in the rows of the list; solid and member responses of a shell are zeros.
TEST(ShellKernels, ShellForcesForTheRecorders) {
  const auto check = [](auto element, ElementType type) {
    using E = typename decltype(element)::type;
    const Model m = panel(type);
    const auto c = compile::compile_model(m, compile::CompileOptions{});
    exec::InternalForce force(c, exec::GeometryCache::Auto);
    const auto u = wave(static_cast<std::size_t>(c.dofs.num_equations), 1e-4, 0.37);
    Kokkos::deep_copy(force.u, device(u));
    std::vector<io::Tag> tags;
    for (const auto& g : m.elements) tags.insert(tags.end(), g.tags.rbegin(), g.tags.rend());
    const int sel = force.select_elements(tags);
    const exec::Vec out("out", tags.size() * 8 + 3), other("other", tags.size() * 12);
    force.element_output(sel, 4, out, 3);
    for (const int which : {0, 1, 2, 3}) {
      Kokkos::deep_copy(other, 1.0);
      force.element_output(sel, which, other, 0);
      const auto v = host(other);
      for (std::size_t i = 0; i < tags.size() * static_cast<std::size_t>(exec::cell_response_width(which)); ++i) ASSERT_EQ(v[i], 0.0);
    }
    const auto got = host(out);
    std::vector<double> want(got.size(), 0.0);
    for (const auto& b : c.batches)
      for (std::size_t e = 0; e < static_cast<std::size_t>(b.count); ++e) {
        const auto P = static_cast<std::size_t>(b.padded), N = static_cast<std::size_t>(c.dofs.num_nodes());
        double xe[E::NNODE][3], ue[E::NDOF], s[E::NGP][8];
        for (std::size_t a = 0; a < E::NNODE; ++a)
          for (std::size_t d = 0; d < 3; ++d) xe[a][d] = c.coords[d * N + static_cast<std::size_t>(b.node[a * P + e])];
        for (std::size_t k = 0; k < E::NDOF; ++k) {
          const auto q = b.eq[k * P + e];
          ue[k] = q >= 0 ? u[static_cast<std::size_t>(q)] : 0.0;
        }
        E::section_forces(b.params[static_cast<std::size_t>(b.param[e])].template params<E>(), xe, ue, {}, s);
        const auto row = static_cast<std::size_t>(std::find(tags.begin(), tags.end(), b.tag[e]) - tags.begin());
        for (std::size_t i = 0; i < 8; ++i)
          for (int g = 0; g < E::NGP; ++g) want[3 + 8 * row + i] += s[g][i] / E::NGP;
      }
    EXPECT_LE(difference(got, want), 1e-13);
  };
  check(std::type_identity<FourNodeShell<ElasticShellSection>>{}, ElementType::FourNodeShell);
  check(std::type_identity<ThreeNodeShell<ElasticShellSection>>{}, ElementType::ThreeNodeShell);
}

std::string refusal(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::exception& e) {
    return e.what();
  }
  return "";
}

TEST(ShellKernels, Refusals) {
  exec::RunOptions o;
  o.verbose = false;
  {
    Model m = panel(ElementType::FourNodeShell);
    damp(m, 0.0, 1e-3, 0.0, 0.0);
    auto a = stage(Kind::Explicit, 1e-6, 1);
    a.integrator = io::Integrator::ExplicitDifference;
    m.process.push_back({"1", "", a});
    EXPECT_NE(refusal([&] { exec::run_model(m, o); }).find("which FemoraX refuses on beams, braces and shells"), std::string::npos);
  }
  {
    Model m = panel(ElementType::ThreeNodeShell);
    io::UniformDampingRegion r;
    r.id = "0", r.ratio = 0.05, r.freq1 = 0.1, r.freq2 = 10.0;
    r.elements = {m.elements[0].tags[0]};
    m.uniform.push_back(r);
    EXPECT_NE(refusal([&] { io::check_supported(m, {}); }).find("on a shell (element 1) is not available yet"), std::string::npos);
  }
  {
    Model m = panel(ElementType::FourNodeShell);
    m.materials[1].data = io::ElasticSection3dData{};
    EXPECT_NE(refusal([&] { io::check_supported(m, {}); }).find("FourNodeShell with section 2 (ElasticSection3d, element group upper)"),
              std::string::npos);
  }
}

}  // namespace
