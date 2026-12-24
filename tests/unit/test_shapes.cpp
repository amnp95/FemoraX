// The geometry stored once per distinct element shape (compile/shapes.hpp; docs/design.md, "Geometry cache"): which
// elements share, and that every kernel gives the force and the operator of each element's own geometry.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "../common/synthetic_models.hpp"
#include "compile/batches.hpp"
#include "compile/shapes.hpp"
#include "exec/force_settings.hpp"
#include "exec/internal_force.hpp"
#include "exec/layout.hpp"
#include "exec/runtime.hpp"

namespace {

using femorax::compile::Batch;
using femorax::compile::Compiled;
using femorax::compile::CompileOptions;
using femorax::compile::compile_model;
using femorax::compile::distinct_shapes;
using femorax::compile::Shapes;
using femorax::exec::InternalForce;
namespace exec = femorax::exec;
namespace io = femorax::io;

struct Mesh {
  std::int32_t count = 0, nodes = 0;
  std::vector<std::int32_t> node;
  std::vector<double> coords;
};
// A box of bricks whose node planes stand at the given positions, far from the origin.
Mesh box(const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z, double far = 0.0) {
  const auto nx = static_cast<std::int32_t>(x.size()), ny = static_cast<std::int32_t>(y.size()), nz = static_cast<std::int32_t>(z.size());
  Mesh m;
  m.count = (nx - 1) * (ny - 1) * (nz - 1);
  m.nodes = nx * ny * nz;
  m.coords.resize(3 * static_cast<std::size_t>(m.nodes));
  auto n = [&](std::int32_t i, std::int32_t j, std::int32_t k) { return i + nx * (j + ny * k); };
  for (std::int32_t k = 0; k < nz; ++k)
    for (std::int32_t j = 0; j < ny; ++j)
      for (std::int32_t i = 0; i < nx; ++i) {
        const auto at = static_cast<std::size_t>(n(i, j, k)), N = static_cast<std::size_t>(m.nodes);
        m.coords[at] = far + x[static_cast<std::size_t>(i)];
        m.coords[N + at] = far + y[static_cast<std::size_t>(j)];
        m.coords[2 * N + at] = z[static_cast<std::size_t>(k)];
      }
  m.node.resize(8 * static_cast<std::size_t>(m.count));
  std::int32_t e = 0;
  for (std::int32_t k = 0; k + 1 < nz; ++k)
    for (std::int32_t j = 0; j + 1 < ny; ++j)
      for (std::int32_t i = 0; i + 1 < nx; ++i, ++e) {
        const std::int32_t c[8] = {n(i, j, k), n(i + 1, j, k), n(i + 1, j + 1, k), n(i, j + 1, k),
                                   n(i, j, k + 1), n(i + 1, j, k + 1), n(i + 1, j + 1, k + 1), n(i, j + 1, k + 1)};
        for (int a = 0; a < 8; ++a) m.node[static_cast<std::size_t>(a) * static_cast<std::size_t>(m.count) + static_cast<std::size_t>(e)] = c[a];
      }
  return m;
}
std::vector<double> planes(int n, double h) {  // summed step by step, as mesh generators do: h to rounding only
  std::vector<double> p(1, 0.0);
  for (int i = 0; i < n; ++i) p.push_back(p.back() + h);
  return p;
}
Shapes shapes_of(const Mesh& m, const std::vector<std::int32_t>& kind = {}) {
  return distinct_shapes(8, m.count, m.count, m.node, m.coords, m.nodes, kind);
}
// The largest distance between a node of an element and where its shape puts it, both from the element's first node.
double misfit(const Mesh& m, const Shapes& s) {
  double worst = 0.0;
  auto at = [&](std::int32_t e, int a, int d) {
    return m.coords[static_cast<std::size_t>(d) * static_cast<std::size_t>(m.nodes) +
                    static_cast<std::size_t>(m.node[static_cast<std::size_t>(a) * static_cast<std::size_t>(m.count) + static_cast<std::size_t>(e)])];
  };
  for (std::int32_t e = 0; e < m.count; ++e) {
    const std::int32_t first = s.element[static_cast<std::size_t>(s.of[static_cast<std::size_t>(e)])];
    for (int a = 1; a < 8; ++a)
      for (int d = 0; d < 3; ++d) worst = std::max(worst, std::abs((at(e, a, d) - at(e, 0, d)) - (at(first, a, d) - at(first, 0, d))));
  }
  return worst;
}

TEST(Shapes, ARegularMeshHasOneShapeForEveryBrickSize) {
  // One size, in steps of 0.3 that no binary number holds exactly, near the origin and 100 km from it.
  for (const double far : {0.0, 1.0e5}) {
    const Mesh m = box(planes(20, 0.3), planes(17, 0.3), planes(11, 0.7), far);
    const Shapes s = shapes_of(m);
    ASSERT_EQ(s.of.size(), static_cast<std::size_t>(m.count));
    EXPECT_EQ(s.element.size(), 1u) << "far " << far;
    EXPECT_LE(misfit(m, s), 2.0 * femorax::compile::kShapeUlps * 2.3e-16 * std::max(far + 6.0, 7.7));
  }
  // Graded planes: every combination of the three widths along x with the two along z, and no more.
  std::vector<double> x = planes(8, 0.5), z = planes(6, 1.0);
  for (const double h : {0.25, 0.25, 0.75}) x.push_back(x.back() + h);
  for (int i = 0; i < 4; ++i) z.push_back(z.back() + 2.0);
  const Mesh graded = box(x, planes(9, 1.0), z);
  const Shapes s = shapes_of(graded);
  ASSERT_FALSE(s.of.empty());
  EXPECT_EQ(s.element.size(), 6u);
  EXPECT_LE(misfit(graded, s), 1e-13);
}

TEST(Shapes, WhatElseTheValuesDependOnSplitsAShape) {
  const Mesh m = box(planes(6, 1.0), planes(6, 1.0), planes(6, 1.0));
  std::vector<std::int32_t> kind(static_cast<std::size_t>(m.count));
  for (std::size_t e = 0; e < kind.size(); ++e) kind[e] = static_cast<std::int32_t>(e % 3);
  const Shapes s = shapes_of(m, kind);
  ASSERT_EQ(s.element.size(), 3u);
  for (std::size_t e = 0; e < kind.size(); ++e) EXPECT_EQ(kind[static_cast<std::size_t>(s.element[static_cast<std::size_t>(s.of[e])])], kind[e]);
}

TEST(Shapes, DistortedBricksKeepTheirOwn) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<double> move(-0.05, 0.05);
  // Every node moved: nothing repeats, and the mesh is given up.
  Mesh m = box(planes(12, 1.0), planes(12, 1.0), planes(12, 1.0));
  for (double& c : m.coords) c += move(rng);
  EXPECT_TRUE(shapes_of(m).of.empty());
  // The lower third moved: its bricks (and those next to it) have shapes of their own, the others one.
  Mesh part = box(planes(12, 1.0), planes(12, 1.0), planes(12, 1.0));
  const auto N = static_cast<std::size_t>(part.nodes);
  for (std::size_t n = 0; n < N; ++n)
    if (part.coords[2 * N + n] < 3.5)
      for (std::size_t d = 0; d < 3; ++d) part.coords[d * N + n] += move(rng);
  const Shapes s = shapes_of(part);
  ASSERT_FALSE(s.of.empty());
  EXPECT_EQ(s.element.size(), 4u * 144u + 1u);
  EXPECT_LE(misfit(part, s), 1e-13);
}

double largest(const std::vector<double>& a) {
  double m = 0.0;
  for (const double x : a) m = std::max(m, std::abs(x));
  return m;
}
double difference(const std::vector<double>& a, const std::vector<double>& b) {
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
  return m / largest(b);
}
exec::Vec device(const std::vector<double>& h) {
  exec::Vec d("x", h.size());
  auto m = Kokkos::create_mirror_view(d);
  for (std::size_t i = 0; i < h.size(); ++i) m(i) = h[i];
  Kokkos::deep_copy(d, m);
  return d;
}
std::vector<double> host(const exec::Vec& d) {
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), d);
  return std::vector<double>(h.data(), h.data() + h.extent(0));
}

// Elastic soil below, PressureIndependMultiYield clay (with a history) above, both Rayleigh regions of the column; the
// bricks of the top layer distorted, so shared and own shapes meet in one batch.
TEST(Shapes, EveryKernelGivesTheForceOfEachBricksOwnGeometry) {
  for (const auto type : {io::ElementType::StdBrick, io::ElementType::SSPbrick, io::ElementType::FourNodeTetrahedron,
                          io::ElementType::TenNodeTetrahedron}) {
    SCOPED_TRACE(io::to_string(type));
    femorax::testing::ColumnSpec spec;
    spec.nx = 5, spec.ny = 4, spec.nz = 12;
    spec.dx = 0.3, spec.dy = 0.7;
    spec.element = type;
    io::Model m = femorax::testing::soil_column(spec);
    io::PressureIndependMultiYieldData clay;
    clay.rho = 1.9, clay.refShearModul = 1.5e4, clay.refBulkModul = 7.5e4, clay.cohesi = 18.0, clay.peakShearStra = 0.1;
    clay.frictionAng = 0.0, clay.refPress = 100.0, clay.pressDependCoe = 0.0, clay.noYieldSurf = 20;
    m.materials[1].data = clay;
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> move(-0.02, 0.02), value(-1e-3, 1e-3);
    for (std::size_t n = 0; n < m.nodes.tags.size(); ++n)
      if (m.nodes.coords[3 * n + 2] > -0.6)
        for (std::size_t d = 0; d < 3; ++d) m.nodes.coords[3 * n + d] += move(rng);

    CompileOptions co;
    co.simd_width = std::max(8, femorax::simd_width());  // hosts share too, here
    const Compiled shared = compile_model(m, co);
    co.share_shapes = false;
    const Compiled own = compile_model(m, co);
    ASSERT_EQ(shared.batches.size(), 2u);
    for (const Batch& b : shared.batches) {
      ASSERT_FALSE(b.shape.empty());
      EXPECT_LT(b.geometry_rows(), b.padded);
    }
    for (const Batch& b : own.batches) EXPECT_TRUE(b.shape.empty());
    InternalForce ks(shared, exec::GeometryCache::On), ko(own, exec::GeometryCache::On);
    EXPECT_LT(ks.geometry_cache_bytes(), ko.geometry_cache_bytes());
    EXPECT_LT(ks.device_bytes(), ko.device_bytes());

    double force = 0.0, op = 0.0;
    const auto n = static_cast<std::size_t>(ks.num_equations());
    std::vector<double> u(n), v(n), x(n);
    for (int step = 0; step < 3; ++step) {
      if (step == 1)
        for (InternalForce* k : {&ks, &ko}) k->set_material_stage(1, 1);
      for (std::size_t i = 0; i < n; ++i) u[i] += value(rng), v[i] = 10.0 * value(rng), x[i] = value(rng);
      for (InternalForce* k : {&ks, &ko}) Kokkos::deep_copy(k->u, device(u)), Kokkos::deep_copy(k->v, device(v));
      for (const exec::ForceSettings& s : exec::all_variants(ks)) {
        if (!s.deterministic()) continue;
        ks.compute(s), ko.compute(s);
        const std::vector<double> want = host(ko.f);
        ASSERT_GT(largest(want), 0.0);
        const double d = difference(host(ks.f), want);
        EXPECT_LT(d, 1e-12) << exec::to_string(s) << " step " << step;
        force = std::max(force, d);
      }
      for (InternalForce* k : {&ks, &ko}) k->compute(exec::default_force_settings());
      // The operator with the stored tangents of this state, and its diagonal.
      const femorax::OperatorCoefficients c{1.0, 30.0, 1e4};
      const exec::Vec dx = device(x);
      for (const auto g : {exec::Geometry::Auto, exec::Geometry::Cached, exec::Geometry::Recompute}) {
        exec::OperatorSettings s;
        s.geometry = g;
        std::vector<double> y[2], diagonal[2];
        int i = 0;
        for (InternalForce* k : {&ks, &ko}) {
          if (!k->has_stored_tangents()) k->enable_stored_tangents();
          const exec::OperatorSettings r = k->resolve(s);
          k->store_tangents(k->u, r);
          const exec::Vec dy("y", n), dd("d", n);
          k->apply_operator(c, r, k->u, dx, dy);
          k->operator_diagonal(c, r, k->u, dd);
          y[i] = host(dy), diagonal[i++] = host(dd);
        }
        for (const double d : {difference(y[0], y[1]), difference(diagonal[0], diagonal[1])}) {
          EXPECT_LT(d, 1e-12) << exec::to_string(ks.resolve(s)) << " step " << step;
          op = std::max(op, d);
        }
      }
      for (InternalForce* k : {&ks, &ko}) k->commit_state();
    }
    std::printf("[ %s: %d and %d shapes for %d and %d bricks; force %.1e, operator %.1e of the largest value from each brick's own geometry ]\n",
                io::to_string(type), shared.batches[0].geometry_rows(), shared.batches[1].geometry_rows(), shared.batches[0].count,
                shared.batches[1].count, force, op);
  }
}

// Hosts: every element keeps the bits of its own geometry, on a mesh of half metres, whose bricks then share, and on one
// of 0.3 x 0.7 m, whose computed values can differ in the last bit.
TEST(Shapes, AHostKeepsEveryBit) {
  if (exec::kernels::kDeviceSpace) GTEST_SKIP() << "a device's shapes take their first element's values";
  for (const auto type : {io::ElementType::StdBrick, io::ElementType::SSPbrick, io::ElementType::FourNodeTetrahedron,
                          io::ElementType::TenNodeTetrahedron})
    for (const bool exact : {true, false}) {
      SCOPED_TRACE(std::string(io::to_string(type)) + (exact ? ", half metres" : ", 0.3 x 0.7 m"));
      femorax::testing::ColumnSpec spec;
      spec.nx = 5, spec.ny = 5, spec.nz = 12;
      if (!exact) spec.dx = 0.3, spec.dy = 0.7;
      spec.element = type;
      const io::Model m = femorax::testing::soil_column(spec);
      CompileOptions co;
      const Compiled shared = compile_model(m, co);
      co.share_shapes = false;
      const Compiled own = compile_model(m, co);
      InternalForce ks(shared, exec::GeometryCache::On), ko(own, exec::GeometryCache::On);
      if (exact && type == io::ElementType::SSPbrick) {
        EXPECT_LT(ks.device_bytes(), ko.device_bytes());
      }
      for (InternalForce* k : {&ks, &ko}) k->fill(1e-4, 1e-3);
      for (const exec::ForceSettings& s : exec::all_variants(ks)) {
        if (!s.deterministic()) continue;
        ks.compute(s), ko.compute(s);
        EXPECT_EQ(host(ks.f), host(ko.f)) << exec::to_string(s);
      }
    }
}

}  // namespace
