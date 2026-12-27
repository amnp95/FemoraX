// Uniform damping of shells through the real kernels and whole runs (docs/design.md, "Shells", step 7): panels with elastic
// sections and with cracking concrete and yielding bars, two thirds of the elements damped: the force in every kernel variant and
// the recorded section forces, the implicit operator, explicit and Newmark runs against the elements' own functions on the host;
// a plate whose free vibration dies out at the ratio asked for; the stable step.

#include "compile/uniform_damping_fit.hpp"
#include "exec/force_settings.hpp"
#include "io/support.hpp"
#include "shell_host.hpp"

#include <Kokkos_Core.hpp>

#include <cstdio>

namespace {

using namespace femorax;
using namespace femorax::testing;

io::UniformDampingRegion region(double ratio, double f1, double f2) {
  io::UniformDampingRegion r;
  r.id = "0", r.ratio = ratio, r.freq1 = f1, r.freq2 = f2;
  return r;
}
// Two of every three elements.
Model damped(Model m) {
  auto r = region(0.05, 0.5, 20.0);
  for (const auto& g : m.elements)
    for (const auto t : g.tags)
      if (t % 3 != 0) r.elements.push_back(t);
  m.uniform.push_back(r);
  io::check_supported(m, {});
  return m;
}

struct Case {
  ElementType type;
  bool layered;
  std::string name() const { return std::string(io::to_string(type)) + (layered ? ", layered" : ", elastic"); }
  Model model(int n = 3, int m = 4) const { return layered ? layered_panel(type, n, m) : panel(type, n, m); }
};
std::vector<Case> cases() {
  std::vector<Case> v;
  for (const auto type : kShells)
    for (const bool layered : {false, true}) v.push_back({type, layered});
  return v;
}

// Two static steps, then dynamic ones.
StepContext step(std::size_t i) { return i < 2 ? StepContext{} : StepContext{4e-3 * static_cast<double>(i - 1), 4e-3, 1}; }

Vector section_forces(exec::InternalForce& force, const Model& m) {
  std::vector<io::Tag> tags;
  for (const auto& g : m.elements) tags.insert(tags.end(), g.tags.begin(), g.tags.end());
  const exec::Vec out("out", tags.size() * 8);
  force.element_output(force.select_elements(tags), 4, out, 0);
  return host(out);
}

TEST(DampedShellKernels, ForceFollowsTheElementsInEveryVariant) {
  const bool gpu = simd_width() > 1;
  // Layered shells with stiffness damping run a kernel of their own (test_layered_shell_kernels).
  for (int k = 0; k < 2 * static_cast<int>(cases().size()); ++k) {
    const Case which = cases()[static_cast<std::size_t>(k / 2)];
    const bool stiffness_damping = k % 2 == 1;
    const std::string name = which.name() + (stiffness_damping ? ", stiffness damping" : "");
    SCOPED_TRACE(name);
    Model bare = which.model(), m = damped(bare);
    const auto plain = compiled(bare);
    if (stiffness_damping) damp(m, 0.4, 1e-3, 5e-4, 2e-4);
    else damp(m, 0.4, 0.0, 0.0, 0.0);
    const auto c = compiled(m, true);
    ASSERT_EQ(c.batches.size(), which.layered ? 4u : 2u);
    double worst = 0.0, layouts = 0.0, damping = 0.0, still = 0.0;
    for (const auto cache : {exec::GeometryCache::On, exec::GeometryCache::Off}) {
      exec::InternalForce force(c, cache), undamped(plain, cache);
      Host host_model(c);
      const auto n = host_model.equations();
      const auto v = wave(n, 1e-2, 0.59);
      for (std::size_t i = 0; i < std::size(kPath); ++i) {
        const auto u = displacement(n, kPath[i]);
        host_model.step = force.step = step(i);
        for (exec::InternalForce* f : {&force, &undamped}) Kokkos::deep_copy(f->u, device(u));
        // Without Rayleigh damping: the undamped model in a static step, not in a dynamic one.
        const auto alone = host_model.force(u, v, false);
        undamped.compute(exec::default_force_settings());
        const auto without = host(undamped.f);
        (i < 2 ? still : damping) = std::max(i < 2 ? still : damping, difference(alone, without));
        const auto want = host_model.force(u, v);
        Kokkos::deep_copy(force.v, device(v));
        Vector base[2];  // gather and colored add the same terms in different (fixed) orders
        for (auto s : exec::all_variants(force))
          for (const auto fibers : {exec::FiberLayout::Flat, exec::FiberLayout::Lanes}) {
            s.fibers = fibers;
            force.compute(s);
            const auto f = host(force.f);
            worst = std::max(worst, difference(f, want));
            if (!s.deterministic()) continue;
            auto& first = base[s.scatter == exec::Scatter::Colored];
            if (first.empty()) first = f;
            layouts = std::max(layouts, difference(f, first));
          }
        force.commit_state();
        undamped.commit_state();
        host_model.commit();
      }
      // Recorders get the sections' own resultants, as OpenSees' do.
      EXPECT_LE(difference(section_forces(force, m), section_forces(undamped, bare)), gpu ? 1e-8 : 0.0);
    }
    std::printf("[ %s: the kernels within %.1e of the elements' own forces, the layouts within %.1e of each other; static steps "
                "within %.1e of the undamped model, the damping up to %.2f of the force ]\n", name.c_str(), worst, layouts, still,
                damping);
    EXPECT_LE(worst, gpu ? 1e-8 : 1e-12);
    EXPECT_LE(layouts, gpu ? 1e-8 : 0.0);
    EXPECT_LE(still, gpu ? 1e-8 : 1e-15);  // damped and undamped elements lie in other batches: their forces add up in another order
    EXPECT_GT(damping, 0.02);
  }
}

TEST(DampedShellKernels, OperatorEqualsTheElementsOwn) {
  for (const Case& which : cases()) {
    SCOPED_TRACE(which.name());
    Model m = damped(which.model(2, 2));
    damp(m, 0.3, 1e-3, 5e-4, 2e-4);
    const auto c = compiled(m);
    Host host_model(c);
    const auto n = host_model.equations();
    const auto x = wave(n, 1.0, 0.53);
    const Eigen::Map<const Eigen::VectorXd> ex(x.data(), static_cast<Eigen::Index>(n));
    double worst = 0.0;
    exec::InternalForce kept(c, exec::GeometryCache::On), recomputed(c, exec::GeometryCache::Off);
    for (std::size_t i = 0; i < std::size(kPath); ++i) {
      const auto u = displacement(n, kPath[i]);
      host_model.step = step(i);
      const auto A = host_model.matrices(u);
      const Eigen::MatrixXd current = host_model.tangent(u);
      const exec::Vec du = device(u), dx = device(x), dy("y", n);
      for (exec::InternalForce* f : {&kept, &recomputed}) {
        exec::InternalForce& force = *f;
        force.step = step(i);
        const exec::OperatorSettings s = force.resolve(exec::OperatorSettings{});
        EXPECT_EQ(s.tangent, exec::TangentSource::Stored);
        EXPECT_EQ(force.state_is_linear(), !which.layered);
        if (!force.has_stored_tangents()) force.enable_stored_tangents();
        force.store_tangents(du, s);
        for (const bool initial : {false, true}) {
          OperatorCoefficients k;
          k.stiffness = 1.3, k.damping = 0.7, k.mass = 2.1e4, k.initial = initial;
          Eigen::MatrixXd want = k.stiffness * (initial ? A.initial : current) + k.damping * A.damping;
          for (std::size_t q = 0; q < n; ++q) want(static_cast<Eigen::Index>(q), static_cast<Eigen::Index>(q)) += k.mass * A.mass[q];
          const Eigen::VectorXd y = want * ex, diagonal = want.diagonal();
          force.apply_operator(k, s, du, dx, dy);
          worst = std::max(worst, difference(host(dy), Vector(y.data(), y.data() + n)));
          force.operator_diagonal(k, s, du, dy);
          worst = std::max(worst, difference(host(dy), Vector(diagonal.data(), diagonal.data() + n)));
        }
        Kokkos::deep_copy(force.u, du);
        force.compute(exec::default_force_settings());
        force.commit_state();
      }
      host_model.force(u, x, false);
      host_model.commit();
    }
    std::printf("[ %s: the operator and its diagonal within %.1e ]\n", which.name().c_str(), worst);
    EXPECT_LE(worst, simd_width() > 1 ? 1e-7 : 1e-9);  // the reference takes the damping matrices as differences of forces
  }
}

TEST(DampedShellKernels, RunsFollowTheHostRecurrences) {
  for (const Case& which : cases())
    for (const auto kind : {Kind::Explicit, Kind::Newmark}) {
      const bool ex = kind == Kind::Explicit;
      SCOPED_TRACE(which.name() + (ex ? ", CentralDifference" : ", Newmark"));
      const auto r = run_against_host(damped(which.model(2, 2)), kind, 3.0, ex ? 150.0 : 80.0, ex ? 400 : 20);
      std::printf("[ %s, %s: within %.1e of the host recurrence's peak %.2e ]\n", which.name().c_str(),
                  ex ? "CentralDifference" : "Newmark", r.error / r.peak, r.peak);
      EXPECT_LE(r.error, 1e-7 * r.peak);
    }
}

// A simply supported square plate of side 1 under a load in the shape of its first mode; layered: sixteen equal layers of the
// plate's material, a section with a state.
constexpr int kCells = 8;
constexpr double kThick = 0.03, kE = 3.0e7, kNu = 0.2, kRho = 2.4;
Model loaded_plate(ElementType type, bool layered) {
  const io::ElasticShellSectionData elastic{kE, kNu, kThick, kRho, 1.0};
  Model m = shell_surface(type, kCells, kCells, [](double s, double t) { return std::array<double, 3>{s, t, 0.0}; }, 0.0, elastic, elastic);
  if (layered) {
    io::LayeredShellSectionData section;
    section.materials.push_back(io::ElasticIsotropicData{kE, kNu, kRho});
    section.thickness.assign(16, kThick / 16), section.material.assign(16, 0);
    for (auto& mat : m.materials) mat.data = section;
  }
  io::PlainPattern load;
  load.tag = 9, load.series = 5;
  for (int j = 0; j <= kCells; ++j)
    for (int i = 0; i <= kCells; ++i) {
      const io::Tag node = j * (kCells + 1) + i + 1;
      const bool x = i == 0 || i == kCells, y = j == 0 || j == kCells;
      const auto fix = [&](int d) { m.fix.node.push_back(node), m.fix.dof.push_back(d); };
      if (x || y)
        for (const int d : {1, 2, 3, 6}) fix(d);
      if (x) fix(4);
      if (y) fix(5);
      load.node.push_back(node), load.dof.push_back(3);
      load.value.push_back(1e-3 * std::sin(kPi * i / kCells) * std::sin(kPi * j / kCells) / kCells / kCells);
    }
  m.plain_patterns.push_back(load);
  return m;
}

// The load's half sine of `push` steps, then the plate swings freely: the deflection of its centre at every step.
std::vector<std::vector<double>> swing_freely(Model m, double dt, int steps, int push) {
  io::PathSeries ps;
  ps.tag = 5, ps.dt = dt;
  for (int k = 0; k <= steps + 2; ++k) ps.values.push_back(k < push ? std::sin(kPi * k / push) : 0.0);
  m.time_series.push_back(ps);
  io::ProcessStep pattern, shake;
  pattern.id = "1", pattern.step = io::PatternStep{9};
  shake.id = "2", shake.step = stage(Kind::Explicit, dt, steps);
  m.process.push_back(pattern), m.process.push_back(shake);
  return run(m, {(kCells / 2) * (kCells + 1) + kCells / 2 + 1});
}

struct Swing {
  double frequency = 0.0, ratio = 0.0;
};
// From the turning points after the push: half the sum of two neighbouring swings is free of the filters' slow part.
Swing measure(const std::vector<std::vector<double>>& rows, double dt, int push) {
  std::vector<double> when, value;
  for (std::size_t k = static_cast<std::size_t>(push) + 2; k + 1 < rows.size(); ++k) {
    const double y0 = rows[k - 1][3], y1 = rows[k][3], y2 = rows[k + 1][3];
    if ((y1 - y0) * (y2 - y1) > 0.0) continue;
    const double bend = y0 - 2.0 * y1 + y2;
    when.push_back(rows[k][0] + 0.5 * dt * (y0 - y2) / bend), value.push_back(y1 - 0.125 * (y0 - y2) * (y0 - y2) / bend);
  }
  if (value.size() < 11) return {};
  const auto size = [&](std::size_t k) { return std::abs(0.25 * value[k] - 0.5 * value[k + 1] + 0.25 * value[k + 2]); };
  const double decrement = std::log(size(1) / size(8)) / (7.0 * kPi);
  return {4.5 / (when[10] - when[1]), decrement / std::sqrt(1.0 + decrement * decrement)};
}

// The plate swings at the frequency and dies out at the ratio that the filters give a mass on a spring (uniform_damping_mode), 5 %
// within the fit's 5 %.
TEST(DampedShellKernels, APlatesVibrationDiesOutAtTheRatioAsked) {
  const double D = kE * kThick * kThick * kThick / 12.0 / (1.0 - kNu * kNu), f0 = kPi * std::sqrt(D / (kRho * kThick));
  for (const auto type : kShells)
    for (const bool layered : {false, true}) {
      const Model bare = loaded_plate(type, layered);
      Model m = bare;
      auto r = region(0.05, f0 / 8.0, f0 * 8.0);
      for (const auto& g : m.elements) r.elements.insert(r.elements.end(), g.tags.begin(), g.tags.end());
      m.uniform.push_back(r);
      exec::InternalForce force(compiled(bare), exec::GeometryCache::On);
      force.set_explicit_mass(true);
      const double dt = 0.7 * force.min_critical_dt(ExplicitScheme::CentralDifference);
      const int steps = static_cast<int>(8.0 / f0 / dt), push = static_cast<int>(0.5 / f0 / dt);
      const Swing plain = measure(swing_freely(bare, dt, steps, push), dt, push), damped = measure(swing_freely(m, dt, steps, push), dt, push);
      ASSERT_GT(plain.frequency * damped.frequency, 0.0);
      const auto want = uniform_damping_mode(registry::uniform_damping_filters(r), uniform_damping_eta(0.05), 2.0 * kPi * plain.frequency);
      std::printf("[ %s, %s: damping %.4f (a mass on a spring with these filters: %.4f), frequency %.4f of the undamped (%.4f) ]\n",
                  io::to_string(type), layered ? "layered" : "elastic", damped.ratio, want.zeta, damped.frequency / plain.frequency,
                  want.frequency_ratio);
      EXPECT_LE(std::abs(plain.ratio), 1e-3);
      EXPECT_NEAR(damped.ratio, want.zeta, 0.02 * want.zeta);
      EXPECT_NEAR(damped.ratio, 0.05, 0.06 * 0.05);
      EXPECT_NEAR(damped.frequency / plain.frequency, want.frequency_ratio, 5e-3);
    }
}

TEST(DampedShellKernels, StableStep) {
  for (const Case& which : cases()) {
    SCOPED_TRACE(which.name());
    Model m = which.model();
    const auto c0 = compiled(m);
    auto r = region(0.05, 0.5, 20.0);
    for (const auto& g : m.elements) r.elements.insert(r.elements.end(), g.tags.begin(), g.tags.end());
    m.uniform.push_back(r);
    const auto c1 = compiled(m);
    exec::InternalForce plain(c0, exec::GeometryCache::On), with(c1, exec::GeometryCache::On);
    const auto fl = registry::uniform_damping_filters(r);
    double km = 1.0 - fl.kcorr;
    for (int i = 0; i < fl.nFilter; ++i) km += 2.0 * uniform_damping_eta(r.ratio) * fl.alpha[i];
    const auto scheme = ExplicitScheme::CentralDifference;
    EXPECT_NEAR(with.min_critical_dt(scheme) * std::sqrt(km), plain.min_critical_dt(scheme), 1e-12 * plain.min_critical_dt(scheme));
    EXPECT_FALSE(with.stability_may_change());
  }
}

}  // namespace
