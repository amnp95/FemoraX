// Matrix-free operator y = K_eff x (exec/matrix_free_operator.hpp) on the n x n x n soil
// column with Rayleigh damping and consistent mass, in every scatter x geometry x tangent
// source variant: the per-iteration cost of the implicit solvers. Compare with
// solvers/spmv/<n>^3, the assembled-matrix reference on the same model.
//
// Compulsory traffic: x read and y written once per equation, the element equation maps
// and parameter indices, the geometry (cache, or the node coordinates), the stored tangent
// when used, u when the tangent is recomputed, and the gather's slots (written and read)
// and pair lists.

#include <array>
#include <memory>
#include <utility>
#include <string>

#include "../tests/common/beam_models.hpp"
#include "../tests/common/shell_models.hpp"
#include "../tests/common/synthetic_models.hpp"
#include "compile/batches.hpp"
#include "exec/internal_force.hpp"
#include "exec/matrix_free_operator.hpp"
#include "solvers/cg.hpp"
#include "solvers/chebyshev.hpp"
#include "solvers/gmres.hpp"
#include "solvers/jacobi.hpp"
#include "exec/runtime.hpp"
#include "harness.hpp"

namespace femorax::bench {

namespace {

// The same variants with a lumped mass and the elastic material's constant tangent:
//   operator_ssp/<n>^3/<variant>     SSPbrick (one point, the hourglass term from the element constants or recomputed)
//   operator_tet4/<n>^3/<variant>    each brick cut into six 4-node tetrahedra,
//   operator_tet10/<n>^3/<variant>   or 10-node ones (6 n^3 elements), with stored tangents too
//   operator_quad/<n>^3/<variant>    the wall of FourNodeShells of explicit_force_shells (n^3 elements),
//   operator_tri/<n>^3/<variant>     or of ThreeNodeShells (2 n^3)
//   operator_disp_beam/<n>^3/<variant>, operator_force_beam/...   n^3 beams with an elastic section, alone
void register_other(Registry& registry, const Options& options, io::ElementType type, const char* prefix) {
  const std::string group = std::string(prefix) + options.column() + "/";
  if (!may_match(group, options.filter, true)) return;  // the model is large
  io::Model model;
  if (io::is_shell(type)) {
    const int n = options.side();
    const io::ElasticShellSectionData section{3.0e7, 0.2, 0.25, 2.5, 1.0};
    model = testing::shell_surface(
        type, n, n * n, [&](double s, double t) { return std::array<double, 3>{0.3 * n * s, 0.0, 0.3 * n * n * t}; }, options.distortion(),
        section, section);
    testing::fix_nodes(model, 1, n + 1);
  } else if (io::is_beam(type)) {
    model = testing::beam_columns(type, options.side(), {1, io::ElasticSection3dData{2.0e8, 0.05, 4.0e-4, 4.0e-4, 7.7e7, 8.0e-4}, {}});
  } else {
    testing::ColumnSpec s;
    s.nx = s.ny = s.nz = options.side();
    s.distortion = options.distortion();
    s.element = type;
    model = testing::soil_column(s);
  }
  compile::CompileOptions co;
  co.simd_width = simd_width();
  co.build_coloring = true;
  const auto compiled = std::make_shared<compile::Compiled>(compile::compile_model(model, co));
  auto k = std::make_shared<exec::InternalForce>(*compiled, exec::GeometryCache::On);
  if (!io::is_shell(type)) k->enable_stored_tangents();  // a shell keeps its stiffness instead
  const std::int64_t neq = k->num_equations(), nel = k->num_elements(), N = compiled->dofs.num_nodes();
  const std::int64_t nnode = compiled->batches.at(0).nnode, ndof = compiled->batches.at(0).ndof;
  auto x = std::make_shared<exec::Vec>("x", static_cast<std::size_t>(neq));
  auto y = std::make_shared<exec::Vec>("y", static_cast<std::size_t>(neq));
  auto u = std::make_shared<exec::Vec>("u", static_cast<std::size_t>(neq));
  Kokkos::deep_copy(*x, 1e-3);
  if (!io::is_shell(type)) k->store_tangents(*u, {});
  const OperatorCoefficients coef{1.0, 2e3, 1.6e7};
  const std::string def = exec::to_string(k->resolve(exec::OperatorSettings{}));
  for (auto sc : {exec::Scatter::Gather, exec::Scatter::Atomic})
    for (auto g : {exec::Geometry::Recompute, exec::Geometry::Cached})
      for (auto t : {exec::TangentSource::Auto, exec::TangentSource::Stored}) {
        if ((type == io::ElementType::SSPbrick || io::is_shell(type)) && t == exec::TangentSource::Stored) continue;
        const exec::OperatorSettings v = k->resolve({sc, g, t});
        const std::string name = exec::to_string(v);
        std::int64_t bytes = 2 * neq * 8 + nel * (ndof + 1) * 4;
        bytes += g == exec::Geometry::Cached ? k->geometry_cache_bytes() : 3 * N * 8 + nel * nnode * 4;
        if (t == exec::TangentSource::Stored) bytes += k->stored_tangent_bytes();
        if (sc == exec::Scatter::Gather) bytes += 2 * nel * ndof * 8 + nel * ndof * 4 + neq * 8;
        registry.add({.name = group + name,
                      .unit = "call",
                      .bytes = bytes,
                      .flops = 0.0,
                      .items = nel,
                      .run = [k, v, coef, x, y, u] { k->apply_operator(coef, v, *u, *x, *y); },
                      .gated = name == def,
                      .bound = "compute"});
      }
}

}  // namespace

void register_operator(Registry& registry, const Options& options) {
  register_other(registry, options, io::ElementType::SSPbrick, "operator_ssp/");
  register_other(registry, options, io::ElementType::FourNodeTetrahedron, "operator_tet4/");
  register_other(registry, options, io::ElementType::TenNodeTetrahedron, "operator_tet10/");
  register_other(registry, options, io::ElementType::FourNodeShell, "operator_quad/");
  register_other(registry, options, io::ElementType::ThreeNodeShell, "operator_tri/");
  register_other(registry, options, io::ElementType::DispBeamColumn, "operator_disp_beam/");
  register_other(registry, options, io::ElementType::ForceBeamColumn, "operator_force_beam/");
  testing::ColumnSpec s;
  s.nx = s.ny = s.nz = options.side();
  s.distortion = options.distortion();
  s.lumped = false;
  const auto model = testing::soil_column(s);
  compile::CompileOptions co;
  co.simd_width = simd_width();
  co.build_coloring = true;
  const auto compiled = std::make_shared<compile::Compiled>(compile::compile_model(model, co));
  auto k = std::make_shared<exec::InternalForce>(*compiled, exec::GeometryCache::On);
  k->enable_stored_tangents();
  const std::int64_t neq = k->num_equations(), nel = k->num_elements(), N = compiled->dofs.num_nodes();
  auto x = std::make_shared<exec::Vec>("x", static_cast<std::size_t>(neq));
  auto y = std::make_shared<exec::Vec>("y", static_cast<std::size_t>(neq));
  auto u = std::make_shared<exec::Vec>("u", static_cast<std::size_t>(neq));
  Kokkos::deep_copy(*x, 1e-3);
  k->store_tangents(*u, {});
  const OperatorCoefficients coef{1.0, 2e3, 1.6e7};

  const std::string def = exec::to_string(k->resolve(exec::OperatorSettings{}));
  for (auto sc : {exec::Scatter::Gather, exec::Scatter::Colored, exec::Scatter::Atomic})
    for (auto g : {exec::Geometry::Recompute, exec::Geometry::Cached})
      for (auto t : {exec::TangentSource::Constant, exec::TangentSource::Stored, exec::TangentSource::Recomputed}) {
        const exec::OperatorSettings v = k->resolve({sc, g, t});
        const std::string name = exec::to_string(v);
        std::int64_t bytes = 2 * neq * 8 + nel * 25 * 4;
        bytes += g == exec::Geometry::Cached ? k->geometry_cache_bytes() : 3 * N * 8;
        if (t == exec::TangentSource::Stored) bytes += k->stored_tangent_bytes();
        if (t == exec::TangentSource::Recomputed) bytes += neq * 8;
        if (sc == exec::Scatter::Gather) bytes += 2 * nel * 24 * 8 + nel * 24 * 4 + neq * 8;
        registry.add({.name = "operator/" + options.column() + "/" + name,
                      .unit = "call",
                      .bytes = bytes,
                      .flops = 0.0,
                      .items = nel,
                      .run = [k, v, coef, x, y, u] { k->apply_operator(coef, v, *u, *x, *y); },
                      // The default (what the solvers run) is gated; the variants decide it.
                      .gated = name == def,
                      .bound = "compute"});
      }

  // 20 iterations of CG with Jacobi on a Newmark step (dt = 1e-3) with the default operator:
  // the implicit solver's cost per solve. One iteration is one operator apply, three dot
  // products and three axpy-like updates.
  struct Cg {
    exec::MatrixFreeOperator a;
    solvers::Jacobi jacobi;
    std::unique_ptr<solvers::ConjugateGradient> cg;
    exec::Vec b, xs;
  };
  const double dt = 1e-3;
  auto cg = std::make_shared<Cg>(Cg{exec::MatrixFreeOperator(*k, *u, {1.0, 0.5 / (0.25 * dt), 1.0 / (0.25 * dt * dt)}),
                                    {}, nullptr, exec::Vec("b", static_cast<std::size_t>(neq)),
                                    exec::Vec("xs", static_cast<std::size_t>(neq))});
  cg->jacobi.setup(cg->a);
  solvers::SolveOptions o;
  o.relative_tolerance = 0.0;  // run exactly max_iterations
  o.max_iterations = 20;
  cg->cg = std::make_unique<solvers::ConjugateGradient>(o, simd_width());
  cg->cg->setup(cg->a, &cg->jacobi);
  Kokkos::deep_copy(cg->b, 1.0);
  registry.add({.name = "solvers/cg20/" + std::to_string(s.nx) + "^3",
                .unit = "call",
                .bytes = 0,
                .flops = 0.0,
                .items = 20,
                .run = [k, cg] {
                  Kokkos::deep_copy(cg->xs, 0.0);
                  cg->cg->solve(cg->b, cg->xs);
                },
                .bound = "compute"});

  // 20 CG iterations with Chebyshev-Jacobi of degree 4 (3 operator applications per
  // preconditioner apply, no extra reductions).
  struct Ch {
    std::unique_ptr<solvers::Chebyshev> pc;
    std::unique_ptr<solvers::ConjugateGradient> cg;
  };
  auto ch = std::make_shared<Ch>();
  ch->pc = std::make_unique<solvers::Chebyshev>(solvers::ChebyshevOptions{}, simd_width());
  ch->pc->setup(cg->a);
  ch->cg = std::make_unique<solvers::ConjugateGradient>(o, simd_width());
  ch->cg->setup(cg->a, ch->pc.get());
  registry.add({.name = "solvers/cg20_chebyshev4/" + std::to_string(s.nx) + "^3",
                .unit = "call",
                .bytes = 0,
                .flops = 0.0,
                .items = 20,
                .run = [k, cg, ch] {
                  Kokkos::deep_copy(cg->xs, 0.0);
                  ch->cg->solve(cg->b, cg->xs);
                },
                .bound = "compute"});

  // The same 20 iterations with GMRES(30) (CGS2: two fused block dot products, two block
  // updates and a norm per iteration besides the apply): the price of a non-symmetric stage.
  struct Gm {
    std::unique_ptr<solvers::Gmres> gmres;
  };
  auto gm = std::make_shared<Gm>();
  gm->gmres = std::make_unique<solvers::Gmres>(o, simd_width(), 30);
  gm->gmres->setup(cg->a, &cg->jacobi);
  registry.add({.name = "solvers/gmres20/" + std::to_string(s.nx) + "^3",
                .unit = "call",
                .bytes = 0,
                .flops = 0.0,
                .items = 20,
                .run = [k, cg, gm] {
                  Kokkos::deep_copy(cg->xs, 0.0);
                  gm->gmres->solve(cg->b, cg->xs);
                },
                .bound = "compute"});
}

}  // namespace femorax::bench
