// Compile step (batches, maps, lumped mass, coloring, padding, memory estimate) and the
// explicit force kernels in every layout and scatter mode, against a host reference that
// runs the same physics element by element.

#include "compile/batches.hpp"
#include "compile/registry.hpp"
#include "exec/internal_force.hpp"
#include "exec/force_settings.hpp"
#include "exec/runtime.hpp"
#include "physics/elements/std_brick.hpp"
#include "physics/materials/elastic_isotropic.hpp"
#include "../common/synthetic_models.hpp"
#include "../reference/drivers/driver_common.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <type_traits>

namespace {

using femorax::compile::Compiled;
using femorax::compile::CompileOptions;
using femorax::compile::compile_model;
using femorax::compile::Renumbering;
using femorax::exec::InternalForce;
using femorax::exec::Layout;
using femorax::exec::Scatter;
using Brick = femorax::StdBrick<femorax::ElasticIsotropic>;

std::vector<double> random_vector(std::size_t n, double amp, std::uint64_t seed) {
  std::vector<double> v(n);
  refdrv::Lcg rng(seed);
  for (auto& x : v) x = amp * rng.symmetric();
  return v;
}

// Element e of batch b: its force fe at (u, v), through the registered element type.
void element_force(const Compiled& c, const femorax::compile::Batch& b, std::int32_t e, const std::vector<double>& u,
                   const std::vector<double>& v, double* fe) {
  const std::int32_t N = c.dofs.num_nodes();
  const auto P = static_cast<std::size_t>(b.padded);
  femorax::registry::for_each_pair([&]<class E, class M>(int index) {
    if (index != b.pair) return;
    using Elem = typename E::template Element<typename M::Material>;
    double xe[Elem::NNODE][3], ue[Elem::NDOF], ve[Elem::NDOF];
    for (int a = 0; a < Elem::NNODE; ++a)
      for (int d = 0; d < 3; ++d) xe[a][d] = c.coords[d * N + b.node[a * P + e]];
    for (int k = 0; k < Elem::NDOF; ++k) {
      const auto q = b.eq[k * P + e];
      ue[k] = q >= 0 ? u[q] : 0.0;
      ve[k] = q >= 0 ? v[q] : 0.0;
    }
    const auto& ps = b.params[b.param[e]];
    // The initial state (these tests run elastic models; a material with state starts fresh).
    using Mat = typename Elem::Material;
    std::vector<double> sc(Elem::NSTATE > 0 ? Elem::NSTATE : 1, 0.0), st = sc;
    const auto p = ps.params<Elem>();
    if constexpr (Mat::NSTATE > 0)
      for (int gp = 0; gp < Elem::NGP; ++gp) Mat::initial_state(p.mat, {sc.data() + gp * Mat::NSTATE, 1});
    const femorax::PointArray<const double> co{sc.data(), 1, Mat::NSTATE};
    const femorax::PointArray<double> tr{st.data(), 1, Mat::NSTATE};
    Elem::template compute<false>(p, ps.damping, xe, ue, ve, co, tr, fe, nullptr);
  });
}

// Host reference: same physics per element, scattered in color order (the colored
// kernels' order), or element order when by_color is false.
std::vector<double> reference_force(const Compiled& c, const std::vector<double>& u,
                                    const std::vector<double>& v) {
  std::vector<double> f(static_cast<std::size_t>(c.dofs.num_equations), 0.0);
  for (const auto& b : c.batches) {
    const auto P = static_cast<std::size_t>(b.padded);
    for (std::int32_t col = 0; col < b.num_colors(); ++col)
      for (std::int32_t i = b.color_start[col]; i < b.color_start[col + 1]; ++i) {
        const std::int32_t e = b.color_elements[i];
        std::vector<double> fe(static_cast<std::size_t>(b.ndof));
        element_force(c, b, e, u, v, fe.data());
        for (int k = 0; k < b.ndof; ++k) {
          const auto q = b.eq[k * P + e];
          if (q >= 0) f[q] += fe[k];
        }
      }
  }
  return f;
}

// Host reference for the gather scatter: each equation adds its contributions in
// (batch, element, DOF) order, the order InternalForce builds its gather lists in.
std::vector<double> reference_force_gather(const Compiled& c, const std::vector<double>& u,
                                           const std::vector<double>& v) {
  std::vector<std::vector<double>> parts(static_cast<std::size_t>(c.dofs.num_equations));
  for (const auto& b : c.batches) {
    const auto P = static_cast<std::size_t>(b.padded);
    for (std::int32_t e = 0; e < b.count; ++e) {
      std::vector<double> fe(static_cast<std::size_t>(b.ndof));
      element_force(c, b, e, u, v, fe.data());
      for (int k = 0; k < b.ndof; ++k) {
        const auto q = b.eq[k * P + e];
        if (q >= 0) parts[q].push_back(fe[k]);
      }
    }
  }
  std::vector<double> f(parts.size(), 0.0);
  for (std::size_t q = 0; q < parts.size(); ++q) {
    double sum = 0.0;
    for (double x : parts[q]) sum += x;
    f[q] = sum;
  }
  return f;
}

// Host backends compute like the host reference, bit for bit. A GPU compiler fuses
// multiply-adds (nvcc --fmad=true), so there the reference holds to rounding only.
constexpr bool kHostBackend =
    std::is_same_v<Kokkos::DefaultExecutionSpace::memory_space, Kokkos::HostSpace>;

std::vector<double> run(InternalForce& k, const std::vector<double>& u, const std::vector<double>& v,
                        Layout l, Scatter s, int ept = 0,
                        femorax::exec::Geometry g = femorax::exec::Geometry::Recompute) {
  auto hu = Kokkos::create_mirror_view(k.u);
  auto hv = Kokkos::create_mirror_view(k.v);
  for (std::size_t i = 0; i < u.size(); ++i) {
    hu(i) = u[i];
    hv(i) = v[i];
  }
  Kokkos::deep_copy(k.u, hu);
  Kokkos::deep_copy(k.v, hv);
  k.compute(femorax::exec::ForceSettings{l, s, ept, g});
  auto hf = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), k.f);
  return std::vector<double>(hf.data(), hf.data() + hf.extent(0));
}

femorax::io::Model column(femorax::io::ElementType type = femorax::io::ElementType::StdBrick) {
  femorax::testing::ColumnSpec s;
  s.nx = 3;
  s.ny = 2;
  s.nz = 10;
  s.element = type;
  return femorax::testing::soil_column(s);
}

const femorax::io::ElementType kElementTypes[] = {
    femorax::io::ElementType::StdBrick, femorax::io::ElementType::SSPbrick, femorax::io::ElementType::FourNodeTetrahedron,
    femorax::io::ElementType::TenNodeTetrahedron};

TEST(Compile, BatchesMapsAndColors) {
  const auto m = column();
  CompileOptions with_colors;
  with_colors.build_coloring = true;
  const Compiled c = compile_model(m, with_colors);
  ASSERT_EQ(c.batches.size(), 1u);  // one (stdBrick, ElasticIsotropic) batch
  const auto& b = c.batches[0];
  EXPECT_EQ(b.count, 3 * 2 * 10);
  // Param sets: (lower group, region 0), (upper group, region 0), (upper group, region 1).
  EXPECT_EQ(b.params.size(), 3u);
  // Each element in exactly one color; no two elements of a color share an equation.
  std::set<std::int32_t> seen;
  for (std::int32_t col = 0; col < b.num_colors(); ++col) {
    std::set<std::int32_t> eqs;  // equations used by earlier elements of this color
    for (std::int32_t i = b.color_start[col]; i < b.color_start[col + 1]; ++i) {
      const auto e = b.color_elements[i];
      EXPECT_TRUE(seen.insert(e).second);
      // Tied nodes of one element may share an equation; elements of a color may not.
      std::set<std::int32_t> mine;
      for (int k = 0; k < 24; ++k) {
        const auto q = b.eq[k * b.padded + e];
        if (q >= 0) mine.insert(q);
      }
      for (const auto q : mine) EXPECT_TRUE(eqs.insert(q).second) << "color " << col << " shares eq " << q;
    }
  }
  EXPECT_EQ(seen.size(), static_cast<std::size_t>(b.count));
  // A brick grid with laminar ties needs few colors (8 for the grid, more for the ties).
  EXPECT_LE(b.num_colors(), 16);
}

TEST(Compile, LumpedMassCollectsTiedAndDropsFixedDofs) {
  const auto m = column();
  const Compiled c = compile_model(m, CompileOptions{});
  // Total element mass, and the part on the fixed base nodes.
  double total = 0, base = 0;
  const auto& b = c.batches[0];
  const std::int32_t N = c.dofs.num_nodes();
  for (std::int32_t e = 0; e < b.count; ++e) {
    double xe[8][3], mj[8];
    for (int a = 0; a < 8; ++a)
      for (int d = 0; d < 3; ++d) xe[a][d] = c.coords[d * N + b.node[a * b.padded + e]];
    const auto& ps = b.params[b.param[e]];
    Brick::lumped_mass(ps.params<Brick>(), xe, mj);
    for (int a = 0; a < 8; ++a) {
      total += mj[a];
      if (b.eq[(3 * a) * b.padded + e] < 0) base += mj[a];
    }
  }
  double sum = 0;
  for (double x : c.lumped_mass) sum += x;
  EXPECT_NEAR(sum, 3.0 * (total - base), 1e-12 * sum);
  for (double x : c.lumped_mass) EXPECT_GT(x, 0.0);
}

TEST(InternalForce, EveryLayoutAndScatterMatchesTheHostReference) {
 for (const auto type : kElementTypes) {
  SCOPED_TRACE(femorax::io::to_string(type));
  const auto m = column(type);
  for (Renumbering r : {Renumbering::Off, Renumbering::RCM}) {
    SCOPED_TRACE(r == Renumbering::Off ? "renumbering off" : "renumbering on");
    const Compiled c = compile_model(m, CompileOptions{r, 1, true});
    InternalForce k(c, femorax::exec::GeometryCache::On);
    const auto u = random_vector(static_cast<std::size_t>(k.num_equations()), 1e-3, 1);
    const auto v = random_vector(static_cast<std::size_t>(k.num_equations()), 1e-2, 2);
    const auto ref = reference_force(c, u, v);
    double scale = 0;
    for (double x : ref) scale = std::max(scale, std::abs(x));
    ASSERT_GT(scale, 0.0);

    // The deterministic results on this backend: flat, recomputed geometry, colored and
    // gather scatter. Each against its host reference: bitwise on host backends, to
    // rounding where the device compiler fuses multiply-adds.
    const auto base = run(k, u, v, Layout::Flat, Scatter::Colored);
    const auto gbase = run(k, u, v, Layout::Flat, Scatter::Gather);
    const auto gref = reference_force_gather(c, u, v);
    if (kHostBackend) {
      EXPECT_EQ(std::memcmp(base.data(), ref.data(), ref.size() * sizeof(double)), 0);
      EXPECT_EQ(std::memcmp(gbase.data(), gref.data(), gref.size() * sizeof(double)), 0);
    } else {
      for (std::size_t q = 0; q < ref.size(); ++q) EXPECT_NEAR(base[q], ref[q], 1e-13 * scale);
      for (std::size_t q = 0; q < ref.size(); ++q) EXPECT_NEAR(gbase[q], gref[q], 1e-13 * scale);
    }
    // Gather and colored are the same sums in different (fixed) orders.
    for (std::size_t q = 0; q < ref.size(); ++q) EXPECT_NEAR(gbase[q], base[q], 1e-13 * scale);
    for (auto g : {femorax::exec::Geometry::Recompute, femorax::exec::Geometry::Cached}) {
      for (Layout l : {Layout::Flat, Layout::Team}) {
        for (int ept : {1, 3, 4}) {
          if (l == Layout::Flat && ept != 1) continue;
          SCOPED_TRACE(std::string(femorax::exec::to_string(l)) + " ept " + std::to_string(ept) +
                       " " + femorax::exec::to_string(g));
          // Colored: bit-identical to the base result, run after run and in every layout
          // of the base's arithmetic family (every layout on host backends; on GPU the
          // compiler fuses multiply-adds differently per layout: rounding only).
          const bool same_family = femorax::exec::layouts_share_arithmetic() || l == Layout::Flat;
          auto expect_same = [&](const std::vector<double>& a, const std::vector<double>& b) {
            if (same_family) {
              EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(double)), 0);
            } else {
              for (std::size_t q = 0; q < a.size(); ++q) EXPECT_NEAR(a[q], b[q], 1e-14 * scale);
            }
          };
          const auto fc = run(k, u, v, l, Scatter::Colored, ept, g);
          expect_same(fc, base);
          const auto again = run(k, u, v, l, Scatter::Colored, ept, g);
          EXPECT_EQ(std::memcmp(again.data(), fc.data(), fc.size() * sizeof(double)), 0);
          // Gather: bit-identical to its base, run after run and in every layout.
          const auto fg = run(k, u, v, l, Scatter::Gather, ept, g);
          expect_same(fg, gbase);
          const auto gagain = run(k, u, v, l, Scatter::Gather, ept, g);
          EXPECT_EQ(std::memcmp(gagain.data(), fg.data(), fg.size() * sizeof(double)), 0);
          // Atomic: the same sums in another order.
          const auto fa = run(k, u, v, l, Scatter::Atomic, ept, g);
          for (std::size_t q = 0; q < ref.size(); ++q) EXPECT_NEAR(fa[q], base[q], 1e-13 * scale);
        }
      }
    }
  }
 }
}

TEST(InternalForce, PaddingIsInert) {
 for (const auto type : kElementTypes) {
  SCOPED_TRACE(femorax::io::to_string(type));
  const auto m = column(type);
  const Compiled c1 = compile_model(m, CompileOptions{Renumbering::RCM, 1, true});
  const Compiled c32 = compile_model(m, CompileOptions{Renumbering::RCM, 32, true});
  EXPECT_EQ(c32.batches[0].padded % 32, 0);
  EXPECT_GT(c32.batches[0].padded, c32.batches[0].count);
  InternalForce k1(c1, femorax::exec::GeometryCache::On), k32(c32, femorax::exec::GeometryCache::On);
  const auto u = random_vector(static_cast<std::size_t>(k1.num_equations()), 1e-3, 3);
  const auto v = random_vector(static_cast<std::size_t>(k1.num_equations()), 1e-2, 4);
  for (Layout l : {Layout::Flat, Layout::Team}) {
    for (Scatter sc : {Scatter::Colored, Scatter::Gather}) {
      const auto a = run(k1, u, v, l, sc, 2), b = run(k32, u, v, l, sc, 2);
      EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size() * sizeof(double)), 0);
    }
  }
 }
}

// Explicit stages lump the mass of bricks that ask for a consistent one (docs/design.md, "Structures: mass and damping
// standard"): with the switch on, a consistent-mass column's force (its alphaM damping reads the mass) is the lumped
// column's, bit for bit; switched off, the consistent column's own again. Every kernel variant.
TEST(InternalForce, ExplicitStagesLumpAConsistentMass) {
 for (const auto type : kElementTypes) {
  if (type == femorax::io::ElementType::SSPbrick) continue;  // always lumped
  SCOPED_TRACE(femorax::io::to_string(type));
  const int count = 3 * 2 * 10 * (femorax::io::is_tetrahedron(type) ? 6 : 1);
  femorax::testing::ColumnSpec s;
  s.element = type;
  s.nx = 3;
  s.ny = 2;
  s.nz = 10;
  s.lumped = false;
  const auto mc = femorax::testing::soil_column(s);
  s.lumped = true;
  const auto ml = femorax::testing::soil_column(s);
  CompileOptions co;
  co.build_coloring = true;
  const Compiled cc = compile_model(mc, co), cl = compile_model(ml, co);
  InternalForce kc(cc, femorax::exec::GeometryCache::Off), kl(cl, femorax::exec::GeometryCache::Off);
  const auto u = random_vector(static_cast<std::size_t>(kc.num_equations()), 1e-3, 5);
  const auto v = random_vector(static_cast<std::size_t>(kc.num_equations()), 1e-2, 6);
  EXPECT_EQ(kl.set_explicit_mass(true), 0);  // nothing to lump
  for (Layout l : {Layout::Flat, Layout::Team}) {
    for (Scatter sc : {Scatter::Colored, Scatter::Gather}) {
      SCOPED_TRACE(static_cast<int>(l) * 10 + static_cast<int>(sc));
      const auto consistent = run(kc, u, v, l, sc, 2);
      EXPECT_EQ(kc.set_explicit_mass(true), count);
      const auto lumped = run(kc, u, v, l, sc, 2), reference = run(kl, u, v, l, sc, 2);
      EXPECT_EQ(std::memcmp(lumped.data(), reference.data(), lumped.size() * sizeof(double)), 0);
      EXPECT_NE(std::memcmp(lumped.data(), consistent.data(), lumped.size() * sizeof(double)), 0);
      EXPECT_EQ(kc.set_explicit_mass(false), count);
      const auto back = run(kc, u, v, l, sc, 2);
      EXPECT_EQ(std::memcmp(back.data(), consistent.data(), back.size() * sizeof(double)), 0);
    }
  }
 }
}

TEST(InternalForce, RenumberingChangesOnlyTheRounding) {
  const auto m = column();
  const Compiled off = compile_model(m, CompileOptions{Renumbering::Off, 1});
  const Compiled on = compile_model(m, CompileOptions{Renumbering::RCM, 1, true});
  ASSERT_EQ(off.dofs.num_equations, on.dofs.num_equations);
  // The same field per (node tag, dof) in both numberings.
  std::map<std::pair<int, int>, double> field_u, field_v;
  refdrv::Lcg rng(8);
  for (std::int32_t i = 0; i < off.dofs.num_nodes(); ++i)
    for (int d = 0; d < 3; ++d) {
      field_u[{off.dofs.node_tag[i], d}] = 1e-3 * rng.symmetric();
      field_v[{off.dofs.node_tag[i], d}] = 1e-2 * rng.symmetric();
    }
  // A tied group takes the value of its smallest node tag, so both numberings agree.
  auto canonical = [&](const Compiled& c, const std::map<std::pair<int, int>, double>& fld) {
    std::vector<double> x(static_cast<std::size_t>(c.dofs.num_equations), 0.0);
    std::vector<int> best(x.size(), INT32_MAX);
    for (std::int32_t i = 0; i < c.dofs.num_nodes(); ++i)
      for (int d = 0; d < 3; ++d) {
        const auto q = c.dofs.equation(i, d);
        if (q >= 0 && c.dofs.node_tag[i] < best[q]) {
          best[q] = c.dofs.node_tag[i];
          x[q] = fld.at({c.dofs.node_tag[i], d});
        }
      }
    return x;
  };
  InternalForce koff(off), kon(on);
  const auto foff = run(koff, canonical(off, field_u), canonical(off, field_v), Layout::Flat, Scatter::Gather);
  const auto fon = run(kon, canonical(on, field_u), canonical(on, field_v), Layout::Flat, Scatter::Gather);
  double scale = 0;
  for (double x : foff) scale = std::max(scale, std::abs(x));
  for (std::int32_t i = 0; i < off.dofs.num_nodes(); ++i) {
    const int t = off.dofs.node_tag[i];
    std::int32_t j = -1;
    for (std::int32_t k = 0; k < on.dofs.num_nodes(); ++k)
      if (on.dofs.node_tag[k] == t) j = k;
    for (int d = 0; d < 3; ++d) {
      const auto a = off.dofs.equation(i, d), b = on.dofs.equation(j, d);
      ASSERT_EQ(a < 0, b < 0);
      if (a >= 0) {
        EXPECT_NEAR(foff[a], fon[b], 1e-13 * scale);
      }
    }
  }
}

TEST(ForceSettings, EveryTunableVariantGivesIdenticalResults) {
  // The auto-tune may pick any of these, so none may change an answer: bit for bit.
 for (const auto type : kElementTypes) {
  SCOPED_TRACE(femorax::io::to_string(type));
  const Compiled c = compile_model(column(type), CompileOptions{});
  InternalForce k(c, femorax::exec::GeometryCache::On);
  const auto u = random_vector(static_cast<std::size_t>(k.num_equations()), 1e-3, 5);
  const auto v = random_vector(static_cast<std::size_t>(k.num_equations()), 1e-2, 6);
  const auto variants = femorax::exec::tunable_variants(k);
  // Host backends: every layout and geometry mode; GPUs: the default (force_settings.cpp).
  if (femorax::exec::layouts_share_arithmetic()) ASSERT_GE(variants.size(), 4u);
  else ASSERT_EQ(variants.size(), 1u);
  const auto first = run(k, u, v, variants[0].layout, variants[0].scatter,
                         variants[0].elements_per_team, variants[0].geometry);
  for (const auto& s : variants) {
    SCOPED_TRACE(femorax::exec::to_string(s));
    EXPECT_TRUE(s.deterministic());
    const auto f = run(k, u, v, s.layout, s.scatter, s.elements_per_team, s.geometry);
    int ndiff = 0;
    double maxrel = 0, scale = 0;
    for (double x : first) scale = std::max(scale, std::abs(x));
    for (std::size_t q = 0; q < f.size(); ++q)
      if (f[q] != first[q]) {
        ++ndiff;
        maxrel = std::max(maxrel, std::abs(f[q] - first[q]) / scale);
      }
    EXPECT_EQ(ndiff, 0) << ndiff << " of " << f.size() << " differ, max " << maxrel << " of the largest";
  }
  // The elements per team are a run-time value of one kernel: the same bits on GPUs too.
  for (const auto g : {femorax::exec::Geometry::Recompute, femorax::exec::Geometry::Cached}) {
    const auto one = run(k, u, v, femorax::exec::Layout::Team, Scatter::Gather, 1, g);
    for (int ept = 2; ept <= k.max_elements_per_team() && ept <= 8; ept *= 2)
      EXPECT_EQ(run(k, u, v, femorax::exec::Layout::Team, Scatter::Gather, ept, g), one) << ept << " elements per team";
  }
  // The default is one of them, and so is a cached choice on a force object without a
  // cache (it falls back to recomputing, with the same bits).
  InternalForce none(c, femorax::exec::GeometryCache::Off);
  const auto d = none.resolve(femorax::exec::default_force_settings());
  EXPECT_EQ(d.scatter, Scatter::Gather);
  EXPECT_EQ(d.geometry, femorax::exec::Geometry::Recompute);
  const auto fd = run(none, u, v, d.layout, d.scatter, d.elements_per_team, d.geometry);
  EXPECT_EQ(std::memcmp(fd.data(), first.data(), fd.size() * sizeof(double)), 0);
 }
}

TEST(ForceSettings, AutotuneTimesEveryVariantAndPicksTheFastest) {
  const Compiled c = compile_model(column(), CompileOptions{});
  InternalForce k(c, femorax::exec::GeometryCache::On);
  k.fill(1e-4, 1e-3);
  const auto variants = femorax::exec::tunable_variants(k);
  const auto r = femorax::exec::autotune(k, variants, 1);
  ASSERT_EQ(r.seconds.size(), variants.size());
  double best = 1e300;
  for (const auto& [s, t] : r.seconds) {
    EXPECT_GT(t, 0.0);
    best = std::min(best, t);
  }
  for (const auto& [s, t] : r.seconds) {
    if (t == best) {
      EXPECT_EQ(femorax::exec::to_string(s), femorax::exec::to_string(r.best));
    }
  }
}

TEST(ForceSettings, ChoiceOrderOverrideThenSavedThenTuned) {
  const Compiled c = compile_model(column(), CompileOptions{});
  InternalForce k(c, femorax::exec::GeometryCache::On);
  const auto cache = std::filesystem::temp_directory_path() / "femorax_test_autotune.txt";
  std::filesystem::remove(cache);
  setenv("FEMORAX_TUNE_CACHE", cache.string().c_str(), 1);
  unsetenv("FEMORAX_FORCE_SETTINGS");
  const auto first = femorax::exec::choose_force_settings(k, c);
  // GPUs take the default without timing anything (tunable_variants).
  const bool tunes = femorax::exec::layouts_share_arithmetic();
  EXPECT_EQ(first.source, tunes ? "tuned" : "default");
  EXPECT_EQ(first.settings.scatter, Scatter::Gather);
  const auto again = femorax::exec::choose_force_settings(k, c);
  EXPECT_EQ(again.source, tunes ? "saved" : "default");
  EXPECT_EQ(femorax::exec::to_string(again.settings), femorax::exec::to_string(first.settings));
  setenv("FEMORAX_FORCE_SETTINGS", "flat_atomic", 1);
  const auto over = femorax::exec::choose_force_settings(k, c);
  EXPECT_EQ(over.source, "override");
  EXPECT_EQ(over.settings.scatter, Scatter::Atomic);
  unsetenv("FEMORAX_FORCE_SETTINGS");
  unsetenv("FEMORAX_TUNE_CACHE");
  std::filesystem::remove(cache);
}

TEST(ForceSettings, SSPbrickDefaultsToTheCachedGeometry) {
  // SSPbrick's recompute path rebuilds the stabilization in every call (4-6x slower on the
  // laptop), so the default force and operator settings must resolve to the cache whenever
  // it exists; GeometryCache::Auto builds it on a model this small.
  const Compiled c = compile_model(column(femorax::io::ElementType::SSPbrick), CompileOptions{});
  InternalForce k(c, femorax::exec::GeometryCache::Auto);
  ASSERT_TRUE(k.has_geometry_cache());
  EXPECT_EQ(k.resolve(femorax::exec::default_force_settings()).geometry, femorax::exec::Geometry::Cached);
  EXPECT_EQ(k.resolve(femorax::exec::OperatorSettings{}).geometry, femorax::exec::Geometry::Cached);
  EXPECT_GT(k.geometry_cache_bytes(), 0);
}

TEST(ForceSettings, AutoTakesTheLayoutThatFitsTheBatch) {
  // Hosts: one thread per element and the cache. Devices: a team per stdBrick in a batch too small to fill the device,
  // one thread per element in a large one; stdBrick recomputes its geometry (no history here), the others read it.
  using femorax::exec::Geometry;
  using femorax::exec::Layout;
  const bool device = !femorax::exec::layouts_share_arithmetic();
  for (const auto type : kElementTypes)
    for (const bool large : {false, true}) {
      femorax::testing::ColumnSpec spec;
      spec.element = type;
      spec.nx = spec.ny = 4;
      const int threads = femorax::default_concurrency();
      spec.nz = large ? threads / femorax::exec::team_share(8, false) / 16 + 1 : 4;
      if (large && !device) continue;
      const Compiled c = compile_model(femorax::testing::soil_column(spec), CompileOptions{});
      InternalForce k(c, femorax::exec::GeometryCache::On);
      const auto s = k.resolve(femorax::exec::default_force_settings());
      const bool std_brick = type == femorax::io::ElementType::StdBrick;
      const bool small = 64 * femorax::exec::team_share(8, false) <= threads;
      EXPECT_EQ(s.layout, device && std_brick && !large && small ? Layout::Team : Layout::Flat);
      EXPECT_EQ(s.geometry, device && std_brick ? Geometry::Recompute : Geometry::Cached);
    }
}

TEST(ForceSettings, SettingsStringsRoundTrip) {
  for (const auto* t : {"flat_gather", "flat_gather_cached", "team_gather_ept4_cached", "team_atomic_ept2",
                        "flat_colored", "auto_gather_ept4_auto", "flat_gather_auto"}) {
    femorax::exec::ForceSettings s;
    ASSERT_TRUE(femorax::exec::parse_settings(t, s)) << t;
    EXPECT_EQ(femorax::exec::to_string(s), t);
  }
  femorax::exec::ForceSettings s;
  EXPECT_FALSE(femorax::exec::parse_settings("diagonal_magic", s));
}

TEST(SlotGather, TheWideListGivesTheNarrowOnesSums) {
  // A batch of more slots than 32 bits count takes the 64-bit list, too large for a test: the limit is lowered instead.
  // Target 3 has 400 slots, which a device splits into chunks; target 5 none.
  using femorax::exec::SlotGather;
  constexpr int targets = 40, slots = 1000;
  std::vector<std::pair<std::int32_t, std::int64_t>> pairs;
  for (int s = 0; s < slots; ++s) {
    const int t = s % 5 < 2 ? 3 : (7 * s) % targets;
    if (t != 5) pairs.push_back({t, (s * 37LL) % slots});
  }
  std::vector<double> want(targets, 0.0), value(slots);
  for (int s = 0; s < slots; ++s) value[s] = std::ldexp(1.0 + s, -10);  // sums of these are exact in any order
  for (const auto& [t, s] : pairs) want[t] += value[s];
  for (const std::int64_t limit : {SlotGather::kNarrowSlots, std::int64_t{10}}) {
    const SlotGather g(slots, targets, pairs, limit);
    const auto h = Kokkos::create_mirror_view(g.slots());
    for (int s = 0; s < slots; ++s) h(s) = value[s];
    Kokkos::deep_copy(g.slots(), h);
    const femorax::exec::Vec y("y", targets);
    Kokkos::deep_copy(y, -1.0);
    g.gather(y);
    const auto got = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, y);
    for (int t = 0; t < targets; ++t) EXPECT_EQ(got(t), want[t]) << "target " << t << ", limit " << limit;
    if (limit == SlotGather::kNarrowSlots) {
      EXPECT_GE(g.bytes(), SlotGather::bytes_for(slots, static_cast<std::int64_t>(pairs.size()), targets));
    }
  }
}

TEST(Compile, ColoringOnlyWhenRequested) {
  const Compiled plain = compile_model(column(), CompileOptions{});
  EXPECT_FALSE(plain.batches[0].has_coloring());
  InternalForce k(plain, femorax::exec::GeometryCache::Off);
  EXPECT_FALSE(k.has_coloring());
  for (const auto& s : femorax::exec::all_variants(k)) EXPECT_NE(s.scatter, Scatter::Colored);
}

TEST(Compile, MemoryEstimateCoversTheArrays) {
  const auto small = compile_model(column(), CompileOptions{});
  femorax::testing::ColumnSpec s;
  s.nx = 10;
  s.ny = 10;
  s.nz = 20;
  const auto big = compile_model(femorax::testing::soil_column(s), CompileOptions{});
  const auto a = femorax::compile::memory_estimate_bytes(small);
  const auto b = femorax::compile::memory_estimate_bytes(big);
  EXPECT_GT(a, 0);
  // At least the maps: 24 equations + 8 nodes per element, 4 bytes each.
  EXPECT_GE(b, static_cast<std::int64_t>(big.batches[0].count) * 32 * 4);
  EXPECT_GT(b, 20 * a);
}

}  // namespace
