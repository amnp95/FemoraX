// Explicit internal-force kernels (stdBrick + ElasticIsotropic) on a Femora-style soil column,
// renumbering on.
//   explicit_force/<n>^3/<variant>         Rayleigh damping (the soil column's two regions),
//                                          every layout x scatter x geometry variant
//   explicit_force_tet4/<n>^3/<variant>    the same with each brick cut into six 4-node tetrahedra,
//   explicit_force_tet10/<n>^3/<variant>   or 10-node ones (6 n^3 elements)
//   explicit_force[_ssp|_tet4|_tet10]/<n>^3/stable_step   the exact stable step of every element
//   explicit_force_ssp/<n>^3/<variant>     the same with SSPbrick (one point and the
//                                          hourglass term; the geometry cache adds its
//                                          element constants); FLOPs not counted yet
//   explicit_force_nodamp/<n>^3/<variant>  no damping, flat atomic only: the work of
//                                          OpenSees' update() + getResistingForce(), for the
//                                          comparison with tests/reference/drivers/brick_bench
//   explicit_force_pdmy[_ssp]/<n>^3/<mix>/<variant>
//                                          PressureDependMultiYield (dense below, loose above,
//                                          plastic stage) under a simple shear field of two
//                                          sizes: "elastic" (1e-7, every point stays elastic),
//                                          "mixed" (growing as h^8 to 2e-3 at the top: only
//                                          the upper part yields) and "plastic" (2e-3, every
//                                          point needs the corrector), each reached in one call,
//                                          and "step": one explicit step (2e-6 of shear) of a
//                                          soil compressed and sheared to 1e-3 in 140 committed
//                                          steps, what a step of a run costs ("reverse": the
//                                          step back; "unload": the third step back,
//                                          elastic); the gather
//                                          variants, fused and with the compacted corrector
//                                          (exec/compacted_kernels.hpp).
//                                          The column's Rayleigh damping has betaK, so every
//                                          point forms its tangent; <mix>_alphaM: the same
//                                          with alphaM only (a model damped by Uniform or mass
//                                          damping alone), where no force reads the
//                                          tangent.
//                                          The fraction of plastic points is in the name's
//                                          report line. Traffic adds the material state
//                                          (committed read, trial written: NSTATE doubles per
//                                          point each) and, compacted, the per-point results
//                                          (48 doubles written and read) and flag and
//                                          list.
//   explicit_force_<mat>[_ssp]/<n>^3/<mix>/<variant>
//                                          the same for the soil materials of schema 1.22 (pdmy02, ...),
//                                          each with its own dense and loose sand
//   constraints/<n>^3/{expand,contract}    exact constraints (docs/design.md, "Exact
//                                          constraints u = T q"): embedded piles in the
//                                          undamped column (a pile line every 4 bricks in x
//                                          and y, a node at each brick centre embedded in its
//                                          brick, elastic dispBeamColumn between them). expand:
//                                          the rows (start, equation, weight) read, the
//                                          equations' values gathered, the slots written;
//                                          contract: the targets' rows read, the slots'
//                                          values gathered, the targets read-modify-written.
//   explicit_force_pile_springs/<n>^3/{soil,springs} the default force evaluation of the column
//                                          without and with piles joined by the pile-soil spring
//                                          (docs/design.md, "Embedded piles"): a 0.6 m pile every 4
//                                          bricks, nodes every brick height down half the column; the
//                                          setup's time is printed at registration (reuse: one patch
//                                          problem per distinct position); traffic: the soil's alone.
//   explicit_force_piles/<n>^3/{soil,piles} the default force evaluation of the column without
//                                          and with the piles (expand, kernels, contract);
//                                          traffic: the soil's alone (bound memory), so the
//                                          piles' cost shows as a lower bandwidth.
//   explicit_force_beams/<n>^3/{disp,force} beams alone: n x n vertical cantilevers of n
//                                          elements each, elastic section, PDelta, their own
//                                          lumped mass, no damping; "disp": dispBeamColumn
//                                          with 3 Gauss-Legendre points, "force":
//                                          forceBeamColumn with 5 Lobatto points (one element
//                                          iteration for the elastic section). The default
//                                          force evaluation. Traffic: u, v, f, the maps
//                                          (2 nodes + 12 equations + 1 parameter index), the
//                                          coordinates (beams recompute their geometry), the
//                                          gather's slots, and the force beam's point state
//                                          (committed read, trial written).
//   explicit_force_fiber_beams/<m>^3/{disp,force}_<nf>_{flat,team}
//                                          the same cantilevers with a reinforced-concrete fiber
//                                          section of nf fibers (Concrete02 and Steel01; nf = 32:
//                                          the size class 32, nf = 100: the class 128), m = n / 2
//                                          and n / 4 (m^3 beams: the fiber state is large; few
//                                          beams are the team layout's case), in both layouts:
//                                          flat (one thread per element) and team (a team per
//                                          element, its vector lanes over the fibers). Traffic adds the
//                                          fiber state: 10 doubles per fiber and point, committed
//                                          read and trial written.
//   explicit_force_shells/<n>^3/{quad,tri}[_uniform]
//                                          a wall of shells alone (elastic section, no damping, its base
//                                          fixed): n x n^2 cells of 0.3 m, each a FourNodeShell or two
//                                          ThreeNodeShells (n^3 or 2 n^3 elements), equal shapes or, with
//                                          --distorted, each its own. The default force settings. Traffic:
//                                          u, v, f, the maps (nodes, equations, 1 parameter index), the
//                                          coordinates, the kept stiffnesses and the gather's slots.
//                                          _uniform: with Uniform damping (5 % over 0.5-20 Hz) in a dynamic
//                                          step; its filters' state read and written
//   explicit_force_layered_shells/<m>^3/{quad,tri}_{uncracked,cracked,unloading}[_uniform]_{flat,team}
//                                          the same wall of reinforced concrete (eight layers of concrete, four
//                                          of bars), m = n / 2 and n / 4: a small step from a committed state
//                                          before cracking, on along it after cracking, and back; flat: one
//                                          thread per shell, team: a team per shell, its vector lanes over the
//                                          layers. Traffic adds the state: 10 doubles per layer and point, the
//                                          quads' internal modes, committed read and trial written
//                                          steel_{elastic,yielding,unloading}: a 40 mm steel plate in eight
//                                          layers of PlasticSteel instead
//   explicit_force_cables/<n>^3/{3dof,6dof}, explicit_force_links/<n>^3/{3dof,6dof}
//                                          n x n chains of n cables under tension, or of n links between
//                                          nodes at one place (a spring that slides, one that yields, elastic
//                                          ones in the other directions), nodal masses, no damping. The
//                                          default force settings. Traffic: u, v, f, the maps, the coordinates,
//                                          the gather's slots, the links' state (10 doubles a spring)
//   explicit_force_pml/<m>^3/{phase1,phase2}
//                                          OpenSees' PML element (PML3DVISCOUS, docs/design.md, "PML")
//                                          alone: an m^3 block (m = n / 2) of 1 m elements beside a
//                                          side face (General, normal +x, the layer m thick), 9-DOF
//                                          nodes, Femora's 10 % frequency Rayleigh damping, the base
//                                          fixed, in the explicit scheme's two evaluations: phase 2 (the
//                                          stress rows) and phase 1 (the displacement rows). The default
//                                          force settings. Traffic: u, v, f, the maps (8 nodes + 72
//                                          equations + 1 parameter index), the coordinates, the gather's
//                                          slots, the element state the phase reads (144 doubles in phase
//                                          2, 288 in phase 1) and writes (phase 1: 360), and the
//                                          precomputed operators a phase reads (608 doubles: A and the
//                                          lumped weights) when the batch keeps them.
// Compulsory traffic per call: u, v, the element maps (8 nodes + 24 equations + 1 parameter
// index, int32), f (zeroed, then read-modify-written once per equation), and either the
// coordinates (recompute) or the geometry cache (cached); the gather scatter adds its slots
// (written once, read once) and lists. FLOPs are exact, from the physics source
// (flop_count.cpp).

#include "compile/batches.hpp"
#include "compile/pile_setup.hpp"
#include "exec/internal_force.hpp"
#include "exec/force_settings.hpp"
#include "exec/runtime.hpp"
#include "flop_count.hpp"
#include "harness.hpp"
#include "physics/elements/std_brick.hpp"
#include "physics/materials/elastic_isotropic.hpp"
#include "physics/materials/pressure_depend_multi_yield.hpp"
#include "../tests/common/beam_models.hpp"
#include "../tests/common/shell_models.hpp"
#include "../tests/common/synthetic_models.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <unordered_map>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

namespace femorax::bench {

namespace {

// The element's part of a benchmark's name (stdBrick has none).
const char* suffix(io::ElementType t) {
  switch (t) {
    case io::ElementType::SSPbrick: return "_ssp";
    case io::ElementType::FourNodeTetrahedron: return "_tet4";
    case io::ElementType::TenNodeTetrahedron: return "_tet10";
    default: return "";
  }
}

int integration_points(io::ElementType t) {
  return t == io::ElementType::StdBrick ? 8 : t == io::ElementType::TenNodeTetrahedron ? 4 : 1;
}

void register_model(Registry& registry, const Options& options, bool damped,
                    io::ElementType type = io::ElementType::StdBrick) {
  const bool brick = type == io::ElementType::StdBrick;
  testing::ColumnSpec s;
  s.nx = s.ny = s.nz = options.side();
  s.damping = damped;
  s.element = type;
  s.distortion = options.distortion();
  const auto model = testing::soil_column(s);
  compile::CompileOptions co;
  co.renumbering = compile::Renumbering::RCM;
  co.simd_width = simd_width();
  co.build_coloring = damped;  // colored variants are measured on the damped model
  const auto compiled = std::make_shared<compile::Compiled>(compile::compile_model(model, co));
  auto k = std::make_shared<exec::InternalForce>(*compiled, exec::GeometryCache::On);
  k->fill(1e-4, 1e-3);

  const std::int64_t neq = k->num_equations(), nel = k->num_elements();
  const std::int64_t N = compiled->dofs.num_nodes();
  const std::int64_t nnode = compiled->batches.at(0).nnode, ndof = compiled->batches.at(0).ndof;
  const std::int64_t common = 2 * neq * 8 + 3 * neq * 8 + nel * (nnode + ndof + 1) * 4;
  auto bytes_of = [&](const exec::ForceSettings& v) {
    std::int64_t b = common + (v.geometry == exec::Geometry::Cached ? k->geometry_cache_bytes() : 3 * N * 8);
    if (v.scatter == exec::Scatter::Gather) b += 2 * nel * ndof * 8 + nel * ndof * 4 + neq * 8;
    return b;
  };
  auto flops_of = [&](bool team, bool cached) {
    double total = 0;
    if (!brick) return total;
    for (const auto& b : compiled->batches)
      for (std::int32_t e = 0; e < b.count; ++e) {
        const auto& ps = b.params[b.param[e]];
        const int massType = ps.params<StdBrick<ElasticIsotropic>>().massType;
        total += brick_flops_per_element({massType, ps.damping.alphaM, ps.damping.betaK,
                                          ps.damping.betaKinit, ps.damping.betaKcomm},
                                         team, cached);
      }
    return total;
  };
  const double flops[2][2] = {{flops_of(false, false), flops_of(false, true)},
                              {flops_of(true, false), flops_of(true, true)}};

  std::vector<exec::ForceSettings> variants;
  if (damped) {
    variants = exec::all_variants(*k);
  } else {
    variants = {{exec::Layout::Flat, exec::Scatter::Atomic, 0, exec::Geometry::Recompute},
                {exec::Layout::Flat, exec::Scatter::Atomic, 0, exec::Geometry::Cached}};
  }
  const std::string def = exec::to_string(k->resolve(exec::default_force_settings()));
  const std::string group = std::string("explicit_force") + suffix(type) + (damped ? "/" : "_nodamp/") + options.column() + "/";
  for (const auto& v0 : variants) {
    const auto v = k->resolve(v0);
    const std::string name = exec::to_string(v);
    registry.add({.name = group + name,
                  .unit = "call",
                  .bytes = bytes_of(v),
                  .flops = flops[v.layout == exec::Layout::Team][v.geometry == exec::Geometry::Cached],
                  .items = nel,
                  .run = [k, v] { k->compute(v); },
                  // Gate this device's default (and the undamped comparison runs); the other
                  // variants inform the defaults and the auto-tune.
                  .gated = !damped || name == def,
                  .bound = brick ? "" : "compute"});
  }
  // Every element's own stable step (its stiffness formed and its largest eigenvalue found): once an explicit stage, and
  // at the periodic checks of materials without a cheap bound.
  if (damped)
    registry.add({.name = group + "stable_step",
                  .unit = "call",
                  .bytes = 3 * N * 8 + nel * nnode * 4,
                  .flops = 0.0,
                  .items = nel,
                  .run = [k] { k->min_critical_dt(ExplicitScheme::ExplicitDifference); },
                  .gated = false,
                  .bound = "compute"});
}

io::PressureDependMultiYieldData soil(bool loose) {  // Femora's dense and loose Ottawa sand
  io::PressureDependMultiYieldData d;
  d.rho = loose ? 19.1 / 9.81 : 19.9 / 9.81;
  d.refShearModul = loose ? 75.0e3 : 145.0e3;
  d.refBulkModul = 2.0 * d.refShearModul * 1.3 / 1.2;
  d.frictionAng = loose ? 29.0 : 40.0;
  d.peakShearStra = 0.1;
  d.refPress = 80.0;
  d.pressDependCoe = 0.5;
  d.PTAng = loose ? 29.0 : 27.0;
  d.contrac = loose ? 0.21 : 0.03;
  d.dilat1 = loose ? 0.0 : 0.8;
  d.dilat2 = loose ? 0.0 : 5.0;
  d.liquefac1 = loose ? 10.0 : 0.0;
  d.liquefac2 = loose ? 0.02 : 0.0;
  d.liquefac3 = loose ? 1.0 : 0.0;
  d.noYieldSurf = 20;
  d.e = loose ? 0.85 : 0.45;
  return d;
}

// PressureDependMultiYield02 (schema 1.22): a medium-dense sand below and a loose one above.
io::PressureDependMultiYield02Data soil02(bool loose) {
  io::PressureDependMultiYield02Data d;
  d.rho = loose ? 1.9 : 2.0;
  d.refShearModul = loose ? 6.0e4 : 1.0e5;
  d.refBulkModul = loose ? 1.6e5 : 2.7e5;
  d.frictionAng = loose ? 31.0 : 36.0;
  d.peakShearStra = 0.1;
  d.refPress = 101.0;
  d.pressDependCoe = 0.5;
  d.PTAng = 26.0;
  d.contrac1 = loose ? 0.087 : 0.045;
  d.contrac3 = loose ? 0.18 : 0.15;
  d.dilat1 = loose ? 0.0 : 0.06;
  d.dilat3 = loose ? 0.0 : 0.15;
  d.liquefac2 = loose ? 0.05 : 0.0;
  d.e = loose ? 0.85 : 0.6;
  return d;
}

// PressureDependMultiYield03 (schema 1.22): the same sands with the contraction factor's parameters.
io::PressureDependMultiYield03Data soil03(bool loose) {
  io::PressureDependMultiYield03Data d;
  d.rho = loose ? 1.9 : 2.0;
  d.refShearModul = loose ? 6.0e4 : 1.0e5;
  d.refBulkModul = loose ? 1.6e5 : 2.7e5;
  d.frictionAng = loose ? 31.0 : 36.0;
  d.peakShearStra = 0.1;
  d.refPress = 101.0;
  d.pressDependCoe = 0.5;
  d.PTAng = 26.0;
  d.mType = 0;
  d.ca = loose ? 0.087 : 0.045;
  d.cb = 5.0;
  d.cc = loose ? 0.18 : 0.15;
  d.cd = 16.0;
  d.ce = 2.0;
  d.da = loose ? 0.0 : 0.06;
  d.db = 3.0;
  d.dc = loose ? 0.0 : -0.2;
  return d;
}

// PressureIndependMultiYield: a clay below (the basin's, cohesion 30 kPa), a frictional soil above.
io::PressureIndependMultiYieldData pimy(bool upper) {
  io::PressureIndependMultiYieldData d;
  d.rho = upper ? 2.0 : 1.8;
  d.refShearModul = upper ? 60.0e3 : 1.8 * 150.0 * 150.0;
  d.refBulkModul = upper ? 150.0e3 : 1.8 * (300.0 * 300.0 - 4.0 * 150.0 * 150.0 / 3.0);
  d.cohesi = upper ? 5.0 : 30.0;
  d.peakShearStra = 0.1;
  d.frictionAng = upper ? 30.0 : 0.0;
  d.refPress = upper ? 80.0 : 100.0;
  d.pressDependCoe = upper ? 0.5 : 0.0;
  d.noYieldSurf = 20;
  return d;
}

// DruckerPrager (schema 1.22): a cohesive sand with mixed hardening below, a frictional one above.
io::DruckerPragerData drucker_prager(bool upper) {
  io::DruckerPragerData d;
  d.k = upper ? 6.0e4 : 1.0e5;
  d.G = upper ? 3.0e4 : 6.0e4;
  d.sigmaY = upper ? 5.0 : 10.0;
  d.rho = upper ? 0.3 : 0.4;
  d.rhoBar = upper ? 0.1 : 0.2;
  d.Kinf = upper ? 30.0 : 0.0;
  d.Ko = upper ? 10.0 : 0.0;
  d.delta1 = upper ? 50.0 : 0.0;
  d.H = upper ? 0.0 : 1.0e3;
  d.theta = upper ? 1.0 : 0.5;
  d.density = upper ? 1.9 : 2.0;
  return d;
}

// J2CyclicBoundingSurface (schema 1.22): a stiff clay below, a soft one above.
io::J2CyclicBoundingSurfaceData j2_cyclic(bool upper) {
  io::J2CyclicBoundingSurfaceData d;
  d.G = upper ? 2.5e4 : 4.0e4;
  d.K = upper ? 7.0e4 : 1.0e5;
  d.Su = upper ? 40.0 : 60.0;
  d.Den = upper ? 1.7 : 1.8;
  d.h = upper ? 0.8 : 1.2;
  d.m = upper ? 1.0 : 1.5;
  d.beta = 0.5;
  return d;
}

// ManzariDafalias (schema 1.22): Toyoura sand (Dafalias and Manzari 2004), dense below, loose above.
io::ManzariDafaliasData manzari_dafalias(bool upper) {
  io::ManzariDafaliasData d;
  d.G0 = 125.0;
  d.nu = 0.05;
  d.e_init = upper ? 0.85 : 0.75;
  d.Mc = 1.25;
  d.c = 0.712;
  d.lambda_c = 0.019;
  d.e0 = 0.934;
  d.ksi = 0.7;
  d.P_atm = 100.0;
  d.m = 0.01;
  d.h0 = 7.05;
  d.Ch = 0.968;
  d.nb = 1.1;
  d.A0 = 0.704;
  d.nd = 3.5;
  d.z_max = 4.0;
  d.cz = 600.0;
  d.Rho = upper ? 1.9 : 2.0;
  return d;
}

template <class Data>
void register_soil(Registry& registry, const Options& options, io::ElementType type, const std::string& name,
                   Data (*data)(bool loose)) {
  testing::ColumnSpec s;
  s.nx = s.ny = s.nz = options.side();
  s.element = type;
  s.distortion = options.distortion();
  const std::vector<std::string> fields = {"elastic", "mixed", "plastic", "step", "reverse", "unload"};
  const auto group_of = [&](const std::string& field, bool stiff) {
    return "explicit_force_" + name + suffix(type) + "/" + options.column() + "/" + field +
           (stiff ? "" : "_alphaM") + "/";
  };
  for (const bool stiff : {true, false}) {
    if (std::none_of(fields.begin(), fields.end(),
                     [&](const std::string& f) { return may_match(group_of(f, stiff), options.filter, true); }))
      continue;
    auto model = testing::soil_column(s);
    model.materials[0].data = data(false);
    model.materials[1].data = data(true);
    if (!stiff)
      for (auto& r : model.rayleigh) r.betaK = r.betaKinit = r.betaKcomm = 0.0;
    compile::CompileOptions co;
    co.renumbering = compile::Renumbering::RCM;
    co.simd_width = simd_width();
    const auto compiled = std::make_shared<compile::Compiled>(compile::compile_model(model, co));
    for (const auto& field : fields) {
      const std::string group = group_of(field, stiff);
      if (!may_match(group, options.filter, true)) continue;
      registry.add_group([compiled, field, group, name, type, mix = field + (stiff ? "" : "_alphaM")](Registry& cases,
                                                                                                    const Options&) {
        const std::int64_t neq = compiled->dofs.num_equations;
        auto k = std::make_shared<exec::InternalForce>(*compiled, exec::GeometryCache::On);
        k->set_material_stage(0, 1);
        k->set_material_stage(1, 1);
        // Shear u_x with strain gamma(h) (and a small compression), from the committed initial
        // state; no commit, so every call does the same work. elastic and plastic: uniform
        // strain; mixed: strain growing as h^8 to 2e-3 at the top, so only the upper part yields.
        const double gamma = field == "elastic" ? 1e-7 : 2e-3;
        const int power = field == "mixed" ? 8 : 0;
        auto hu = Kokkos::create_mirror_view(k->u);
        const std::int32_t N = compiled->dofs.num_nodes();
        double zmin = 1e300, zmax = -1e300;
        for (std::int32_t i = 0; i < N; ++i) {
          zmin = std::min(zmin, compiled->coords[2 * N + i]);
          zmax = std::max(zmax, compiled->coords[2 * N + i]);
        }
        const double H = zmax - zmin;
        for (std::int32_t i = 0; i < N; ++i)
          for (int d = 0; d < 3; ++d) {
            const auto q = compiled->dofs.equation(i, d);
            if (q < 0) continue;
            const double h = compiled->coords[2 * N + i] - zmin;
            // u = integral of gamma (h/H)^power: gamma H (h/H)^(power+1) / (power+1)
            const double ux = gamma * H * std::pow(h / H, power + 1) / (power + 1);
            hu(q) = d == 0 ? ux : d == 2 ? -0.1 * ux : 0.0;
          }
        if (field == "step" || field == "reverse" || field == "unload") {
          // One explicit step of a yielding soil: in the material's own law, 1D compression growing with
          // depth (vertical strain 1e-4 at the top to 2e-3 at the base) in 40 committed steps, shear to
          // 1e-3 in 100 more, then the timed step, 2e-6 of shear further (a 2 Hz wave of 1e-3 strain at
          // steps of 1.6e-4 s). The other fields reach their strain in one call, which
          // PressureDependMultiYield02 and 03 split into about 160 sub-increments; a run's step takes one.
          // reverse: the timed step goes back instead (a load reversal: the inner surfaces move). unload: the third
          // step back, after two committed ones, an elastic step of a soil that has yielded (elastic starts from the
          // initial state, so each of its calls repeats the one switch to the material's own law).
          const auto place = [&](double compression, double shear) {
            for (std::int32_t i = 0; i < N; ++i)
              for (int d = 0; d < 3; ++d) {
                const auto q = compiled->dofs.equation(i, d);
                if (q < 0) continue;
                const double h = compiled->coords[2 * N + i] - zmin;
                hu(q) = d == 0 ? shear * h : d == 2 ? -compression * (2e-3 * h - 1.9e-3 * h * h / (2.0 * H)) : 0.0;
              }
            Kokkos::deep_copy(k->u, hu);
          };
          for (int n = 1; n <= 140; ++n) {
            place(std::min(n, 40) / 40.0, std::max(n - 40, 0) * 1e-5);
            k->compute(exec::default_force_settings());
            k->commit_state();
          }
          for (int n = 1; n <= 2 && field == "unload"; ++n) {
            place(1.0, 1e-3 - n * 2e-6);
            k->compute(exec::default_force_settings());
            k->commit_state();
          }
          place(1.0, 1e-3 + (field == "step" ? 2e-6 : field == "reverse" ? -2e-6 : -6e-6));
        } else {
          Kokkos::deep_copy(k->u, hu);
        }
        Kokkos::deep_copy(k->v, 1e-3);
        exec::ForceSettings probe = exec::default_force_settings();
        probe.material = exec::MaterialPath::Compacted;
        k->compute(probe);
        const std::int64_t points = k->num_elements() * integration_points(type);
        if (!k->has_split_material())
          std::printf("[ explicit_force_%s%s %s: no predictor / corrector split (every point runs the full update) ]\n",
                      name.c_str(), suffix(type), mix.c_str());
        else
          std::printf("[ explicit_force_%s%s %s: %lld of %lld points need the corrector ]\n", name.c_str(),
                      suffix(type), mix.c_str(), static_cast<long long>(k->last_plastic_points()),
                      static_cast<long long>(points));
        const std::int64_t nnode = compiled->batches.at(0).nnode, ndof = compiled->batches.at(0).ndof;
        std::int64_t nstate = 0;
        for (const auto& b : compiled->batches) nstate += static_cast<std::int64_t>(b.nstate) * b.count;
        const std::int64_t common = 2 * neq * 8 + 3 * neq * 8 + k->num_elements() * (nnode + ndof + 1) * 4 +
                                    k->geometry_cache_bytes() + 2 * nstate * 8 + 2 * k->num_elements() * ndof * 8 +
                                    k->num_elements() * ndof * 4;
        for (const auto& v0 : exec::all_variants(*k)) {
          if (v0.scatter != exec::Scatter::Gather) continue;
          if (v0.geometry != exec::Geometry::Cached && v0.material == exec::MaterialPath::Compacted) continue;
          const auto v = k->resolve(v0);
          const bool compacted = v.material == exec::MaterialPath::Compacted;
          constexpr std::int64_t results = 48;  // stress, strain and tangent
          cases.add({.name = group + exec::to_string(v),
                        .unit = "call",
                        .bytes = common + (compacted ? points * (2 * results * 8 + 3 * 4) : 0),
                        .flops = 0,
                        .items = k->num_elements(),
                        .run = [k, v] { k->compute(v); },
                        .gated = false,
                        .bound = "compute"});
        }
      });
    }
  }
}

}  // namespace

// The undamped soil column with embedded piles (see the header).
io::Model with_piles(int n) {
  testing::ColumnSpec s;
  s.nx = s.ny = s.nz = n;
  s.damping = false;
  io::Model m = testing::soil_column(s);
  for (auto& g : m.elements) g.body_force = {0.0, 0.0, 0.0};
  // The brick whose lowest corner is node (i, j, k): soil_column numbers nodes x fastest.
  const int NX = n + 1;
  auto node_tag = [&](int i, int j, int k) { return 1 + i + NX * (j + NX * k); };
  std::unordered_map<std::int32_t, std::int32_t> brick_at;  // lowest corner -> element tag
  std::unordered_map<std::int32_t, std::array<double, 3>> xyz;
  for (std::size_t i = 0; i < m.nodes.tags.size(); ++i)
    xyz[m.nodes.tags[i]] = {m.nodes.coords[3 * i], m.nodes.coords[3 * i + 1], m.nodes.coords[3 * i + 2]};
  for (const auto& g : m.elements)
    for (std::size_t e = 0; e < g.size(); ++e) brick_at[g.connectivity[8 * e]] = g.tags[e];
  m.materials.push_back({900, io::ElasticSection3dData{2.0e8, 0.05, 4.0e-4, 4.0e-4, 7.7e7, 8.0e-4}, {}});
  io::ElementGroup pile;
  pile.id = "piles";
  pile.type = io::ElementType::DispBeamColumn;
  pile.material = 900;
  pile.beam.vecxz = {1.0, 0.0, 0.0};
  pile.beam.points = 3;
  pile.beam.density = 7.8;
  std::int32_t next_node = 10000000, next_elem = 10000000;
  for (int i = 2; i < n; i += 4)
    for (int j = 2; j < n; j += 4)
      for (int k = 0; k < n; ++k) {
        const auto lo = node_tag(i, j, k), hi = node_tag(i + 1, j + 1, k + 1);
        const auto a = xyz.at(lo), b = xyz.at(hi);
        const std::int32_t t = next_node++;
        m.nodes.tags.push_back(t);
        m.nodes.ndf.push_back(6);
        m.nodes.coords.insert(m.nodes.coords.end(), {0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2])});
        m.embedded_nodes.push_back({t, brick_at.at(lo), false});
        if (k > 0) {
          pile.tags.push_back(next_elem++);
          pile.connectivity.insert(pile.connectivity.end(), {t - 1, t});
        }
      }
  m.elements.push_back(pile);
  return m;
}

void register_constraints(Registry& registry, const Options& options) {
  if (!may_match("explicit_force_piles/", options.filter) && !may_match("constraints/", options.filter)) return;
  const int n = options.side();
  compile::CompileOptions co;
  co.renumbering = compile::Renumbering::RCM;
  co.simd_width = simd_width();
  const std::string size = std::to_string(n) + "^3/";
  for (const bool piles : {false, true}) {
    testing::ColumnSpec s;
    s.nx = s.ny = s.nz = n;
    s.damping = false;
    io::Model model = piles ? with_piles(n) : testing::soil_column(s);
    if (!piles)
      for (auto& g : model.elements) g.body_force = {0.0, 0.0, 0.0};
    const auto compiled = std::make_shared<compile::Compiled>(compile::compile_model(model, co));
    auto k = std::make_shared<exec::InternalForce>(*compiled, exec::GeometryCache::On);
    k->fill(1e-4, 1e-3);
    const auto& d = compiled->dofs;
    const std::int64_t neq = d.num_equations, nel = k->num_elements(), N = d.num_nodes();
    const auto v = k->resolve(exec::default_force_settings());
    // The soil's compulsory traffic (as register_model, without damping's colouring).
    std::int64_t bytes = 2 * neq * 8 + 3 * neq * 8 + nel * 33 * 4 +
                         (v.geometry == exec::Geometry::Cached ? k->geometry_cache_bytes() : 3 * N * 8);
    if (v.scatter == exec::Scatter::Gather) bytes += 2 * nel * 24 * 8 + nel * 24 * 8 + neq * 8;
    registry.add({.name = "explicit_force_piles/" + size + (piles ? "piles" : "soil"),
                  .unit = "call",
                  .bytes = bytes,
                  .items = nel,
                  .run = [k, v] { k->compute(v); },
                  .gated = true,
                  .bound = "memory"});
    if (!piles) continue;
    const std::int64_t ns = d.num_constrained(), nt = static_cast<std::int64_t>(d.con_eq.size());
    std::int64_t targets = 0;
    {
      std::vector<char> hit(static_cast<std::size_t>(neq), 0);
      for (const auto q : d.con_eq) targets += !hit[static_cast<std::size_t>(q)]++;
    }
    registry.add({.name = "constraints/" + size + "expand",
                  .unit = "call",
                  .bytes = (ns + 1) * 8 + nt * (4 + 8) + nt * 8 + ns * 8,
                  .flops = 2.0 * static_cast<double>(nt),
                  .items = ns,
                  .run = [k] { k->expand_slots(k->u); },
                  .gated = true,
                  .bound = "memory"});
    registry.add({.name = "constraints/" + size + "contract",
                  .unit = "call",
                  .bytes = (targets + 1) * 8 + targets * 4 + nt * (4 + 8) + nt * 8 + targets * 16,
                  .flops = 2.0 * static_cast<double>(nt),
                  .items = targets,
                  .run = [k] { k->contract_slots(k->f); },
                  .gated = true,
                  .bound = "memory"});
  }
}

// n x n vertical cantilevers of n beams each (see the header).
void register_beams(Registry& registry, const Options& options) {
  if (!may_match("explicit_force_beams/", options.filter) && !may_match("explicit_force_fiber_beams/", options.filter))
    return;
  int n = options.side();
  compile::CompileOptions co;
  co.renumbering = compile::Renumbering::RCM;
  co.simd_width = simd_width();
  // elastic section at n^3; then 32 and 100 fibers at (n / 2)^3 and (n / 4)^3 beams
  for (const int variant : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
    const bool force = variant % 2 == 1;
    const int fibers = variant < 2 ? 0 : (variant / 2) % 2 == 1 ? 32 : 100;
    n = variant < 2 ? options.side() : variant < 6 ? options.side() / 2 : options.side() / 4;
    io::NDMaterial section;
    if (fibers == 0) {
      section = {1, io::ElasticSection3dData{2.0e8, 0.05, 4.0e-4, 4.0e-4, 7.7e7, 8.0e-4}, {}};
    } else {
      // A 0.5 x 0.4 section: a grid of concrete fibers and, in the last eight, steel bars.
      io::FiberSection3dData fs;
      fs.GJ = 2.0e5;
      fs.materials.push_back({2, {-28000.0, -0.002, -5600.0, -0.006, 0.1, 2800.0, 1.4e6}});
      fs.materials.push_back({1, {4.2e5, 2.0e8, 0.01, 0.0, 55.0, 0.0, 55.0}});
      const int nc = fibers - 8, ny = nc / 4, nz = 4;
      for (int k = 0; k < nc; ++k) {
        fs.fibers.insert(fs.fibers.end(), {-0.25 + (k / nz % ny + 0.5) * 0.5 / ny, -0.2 + (k % nz + 0.5) * 0.4 / nz,
                                           0.2 / (ny * nz)});
        fs.material.push_back(0);
      }
      for (int k = 0; k < 8; ++k) {
        fs.fibers.insert(fs.fibers.end(), {(k < 4 ? -0.21 : 0.21), -0.16 + 0.32 * (k % 4) / 3.0, 5.0e-4});
        fs.material.push_back(1);
      }
      section = {1, fs, {}};
    }
    const io::Model m = testing::beam_columns(force ? io::ElementType::ForceBeamColumn : io::ElementType::DispBeamColumn, n, section);
    const auto compiled = std::make_shared<compile::Compiled>(compile::compile_model(m, co));
    auto k = std::make_shared<exec::InternalForce>(*compiled, exec::GeometryCache::Off);
    k->fill(1e-4, 1e-3);
    // A committed state first, then another displacement: every timed call is an ordinary step
    // from a committed state (a fresh state costs the force beam its initial stiffness, formed
    // once in a run, and the same displacement again would take the materials' no-change exits).
    k->compute(k->resolve(exec::default_force_settings()));
    k->commit_state();
    k->fill(1.3e-4, 1e-3);
    const std::int64_t neq = compiled->dofs.num_equations, nel = k->num_elements(), N = compiled->dofs.num_nodes();
    const auto v = k->resolve(exec::default_force_settings());
    std::int64_t nstate = 0;
    for (const auto& b : compiled->batches) nstate += static_cast<std::int64_t>(b.nstate) * b.count;
    std::int64_t bytes = 2 * neq * 8 + 3 * neq * 8 + nel * 15 * 4 + 3 * N * 8 + 2 * nstate * 8;
    if (v.scatter == exec::Scatter::Gather) bytes += 2 * nel * 12 * 8 + nel * 12 * 8 + neq * 8;
    // Fiber sections: both layouts (flat: one thread per element; team: a team per element, its
    // vector lanes over the fibers), whatever the default is.
    for (const int layout : {0, 1}) {
      if (fibers == 0 && layout == 1) break;
      exec::ForceSettings vv = v;
      if (fibers > 0) vv.fibers = layout == 0 ? exec::FiberLayout::Flat : exec::FiberLayout::Lanes;
      registry.add({.name = (fibers ? "explicit_force_fiber_beams/" : "explicit_force_beams/") + std::to_string(n) +
                            "^3/" + (force ? "force" : "disp") + (fibers ? "_" + std::to_string(fibers) : "") +
                            (fibers ? (layout == 0 ? "_flat" : "_team") : ""),
                    .unit = "call",
                    .bytes = bytes,
                    .items = nel,
                    .run = [k, vv] { k->compute(vv); },
                    .gated = true,
                    .bound = "compute"});
    }
  }
}

// The soil column with piles joined by the pile-soil spring (see the header).
void register_pile_springs(Registry& registry, const Options& options) {
  const int n = options.side();
  compile::CompileOptions co;
  co.renumbering = compile::Renumbering::RCM;
  co.simd_width = simd_width();
  const std::string size = std::to_string(n) + "^3/";
  // The setup takes seconds: only when these benchmarks are asked for.
  const auto wanted = [&](const std::string& name) { return options.filter.empty() || name.find(options.filter) != std::string::npos; };
  for (const bool springs : {false, true}) {
    if (!wanted("explicit_force_pile_springs/" + size + (springs ? "springs" : "soil"))) continue;
    testing::ColumnSpec s;
    s.nx = s.ny = s.nz = n;
    s.damping = false;
    io::Model m = testing::soil_column(s);
    for (auto& g : m.elements) g.body_force = {0.0, 0.0, 0.0};
    std::size_t npiles = 0;
    if (springs) {
      const double R = 0.3, A = M_PI * R * R, I = M_PI * R * R * R * R / 4.0, Ep = 3.0e7;
      m.materials.push_back({900, io::ElasticSection3dData{Ep, A, I, I, Ep / 2.4, 2.0 * I}, {}});
      io::ElementGroup pile;
      pile.id = "piles";
      pile.type = io::ElementType::DispBeamColumn;
      pile.material = 900;
      pile.beam.vecxz = {1.0, 0.0, 0.0};
      pile.beam.points = 3;
      pile.beam.density = 2.5;
      io::PileInterface face;
      face.radius = R;
      const int segments = std::min(n / 2, 60);
      std::int32_t next_node = 10000000, next_elem = 10000000;
      for (int i = 2; i < n; i += 4)
        for (int j = 2; j < n; j += 4) {
          ++npiles;
          for (int k = 0; k <= segments; ++k) {
            const std::int32_t t = next_node++;
            m.nodes.tags.push_back(t);
            m.nodes.ndf.push_back(6);
            m.nodes.coords.insert(m.nodes.coords.end(), {(i + 0.5) * s.dx, (j + 0.5) * s.dy, -k * s.dz});
            if (k > 0) {
              pile.tags.push_back(next_elem);
              face.elements.push_back(next_elem++);
              pile.connectivity.insert(pile.connectivity.end(), {t - 1, t});
            }
          }
        }
      m.elements.push_back(pile);
      m.pile_interfaces.push_back(face);
      compile::PileSetupOptions po;
      po.neighbours = false;  // elastic soil: no sliders
      const auto t0 = std::chrono::steady_clock::now();
      const auto piles = compile::add_pile_springs(m, po);
      const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::size_t solved = 0;
      for (const auto& p : piles) solved += p.table_reused ? 0 : 1;
      std::fprintf(stderr, "explicit_force_pile_springs/%s: %zu piles of %d nodes, %zu patch problems solved, setup %.1f s\n", size.c_str(),
                   npiles, segments + 1, solved, secs);
    }
    const auto compiled = std::make_shared<compile::Compiled>(compile::compile_model(m, co));
    auto k = std::make_shared<exec::InternalForce>(*compiled, exec::GeometryCache::On);
    k->fill(1e-4, 1e-3);
    const auto& d = compiled->dofs;
    const std::int64_t neq = d.num_equations, nel = k->num_elements(), N = d.num_nodes();
    const auto v = k->resolve(exec::default_force_settings());
    std::int64_t bytes = 2 * neq * 8 + 3 * neq * 8 + nel * 33 * 4 +
                         (v.geometry == exec::Geometry::Cached ? k->geometry_cache_bytes() : 3 * N * 8);
    if (v.scatter == exec::Scatter::Gather) bytes += 2 * nel * 24 * 8 + nel * 24 * 8 + neq * 8;
    registry.add({.name = "explicit_force_pile_springs/" + size + (springs ? "springs" : "soil"),
                  .unit = "call",
                  .bytes = bytes,
                  .items = nel,
                  .run = [k, v] { k->compute(v); },
                  .gated = true,
                  .bound = "memory"});
  }
}

// Uniform damping on every element, 5 % over 0.5-20 Hz.
void damp_uniformly(io::Model& m) {
  io::UniformDampingRegion r;
  r.id = "0", r.ratio = 0.05, r.freq1 = 0.5, r.freq2 = 20.0;
  for (const auto& g : m.elements) r.elements.insert(r.elements.end(), g.tags.begin(), g.tags.end());
  m.uniform.push_back(r);
}

void register_shells(Registry& registry, const Options& options) {
  if (!may_match("explicit_force_shells/", options.filter)) return;
  const int n = options.side();
  for (const auto type : {io::ElementType::FourNodeShell, io::ElementType::ThreeNodeShell}) {
    const io::ElasticShellSectionData section{3.0e7, 0.2, 0.25, 2.5, 1.0};
    io::Model m = testing::shell_surface(
        type, n, n * n, [&](double s, double t) { return std::array<double, 3>{0.3 * n * s, 0.0, 0.3 * n * n * t}; }, options.distortion(),
        section, section);
    testing::fix_nodes(m, 1, n + 1);
    compile::CompileOptions co;
    co.renumbering = compile::Renumbering::RCM;
    co.simd_width = simd_width();
    for (const bool uniform : {false, true}) {
      if (uniform) damp_uniformly(m);
      const auto compiled = std::make_shared<compile::Compiled>(compile::compile_model(m, co));
      auto k = std::make_shared<exec::InternalForce>(*compiled, exec::GeometryCache::On);
      if (uniform) k->step = StepContext{1.0, 1e-5, 1};
      k->fill(1e-4, 1e-3);
      const std::int64_t neq = compiled->dofs.num_equations, nel = k->num_elements(), N = compiled->dofs.num_nodes();
      const std::int64_t nn = io::node_count(type), ndof = 6 * nn;
      const auto v = k->resolve(exec::default_force_settings());
      std::int64_t bytes = 2 * neq * 8 + 3 * neq * 8 + nel * (nn + ndof + 1) * 4 + 3 * N * 8 + k->geometry_cache_bytes();
      if (v.scatter == exec::Scatter::Gather) bytes += 2 * nel * ndof * 8 + nel * ndof * 8 + neq * 8;
      if (uniform)
        bytes += 2 * nel * 6 * (nn - 1) * (femorax::registry::uniform_damping_filters(m.uniform.back()).nFilter + 2) * 8;
      registry.add({.name = "explicit_force_shells/" + options.column() + (nn == 4 ? "/quad" : "/tri") + (uniform ? "_uniform" : ""),
                    .unit = "call",
                    .bytes = bytes,
                    .items = nel,
                    .run = [k, v] { k->compute(v); },
                    .gated = true,
                    .bound = "memory"});
    }
  }
}

void register_layered_shells(Registry& registry, const Options& options) {
  if (!may_match("explicit_force_layered_shells/", options.filter)) return;
  for (const int n : {options.side() / 2, options.side() / 4})
    for (const auto& [type, steel] : {std::pair{io::ElementType::FourNodeShell, false}, std::pair{io::ElementType::ThreeNodeShell, false},
                                      std::pair{io::ElementType::FourNodeShell, true}, std::pair{io::ElementType::ThreeNodeShell, true}}) {
      const std::string shape = "explicit_force_layered_shells/" + std::to_string(n) + "^3/" +
                                (type == io::ElementType::FourNodeShell ? "quad_" : "tri_");
      struct Case {
        const char* name;
        double committed, step;
      };
      const std::vector<Case> cases =
          steel ? std::vector<Case>{{"steel_elastic", 5e-5, 5.05e-5}, {"steel_yielding", 1e-3, 1.01e-3}, {"steel_unloading", 1e-3, 0.95e-3}}
                : std::vector<Case>{{"uncracked", 1e-5, 1.01e-5}, {"cracked", 1e-4, 1.01e-4}, {"unloading", 1e-4, 0.99e-4}};
      const auto wanted = [&](const Case& c, bool uniform) {
        return may_match(shape + c.name + (uniform ? "_uniform" : "") + "_", options.filter);
      };
      io::Model m = testing::shell_surface(
          type, n, n * n, [&](double s, double t) { return std::array<double, 3>{0.3 * n * s, 0.0, 0.3 * n * n * t}; },
          options.distortion(), {}, {});
      for (auto& section : m.materials) section.data = steel ? testing::steel_plate() : testing::reinforced_concrete();
      testing::fix_nodes(m, 1, n + 1);
      compile::CompileOptions co;
      co.renumbering = compile::Renumbering::RCM;
      co.simd_width = simd_width();
      for (const bool uniform : {false, true}) {
        if ((steel && uniform) || std::none_of(cases.begin(), cases.end(), [&](const Case& c) { return wanted(c, uniform); })) continue;
        if (uniform) damp_uniformly(m);
        const auto compiled = std::make_shared<compile::Compiled>(compile::compile_model(m, co));
        const std::int64_t neq = compiled->dofs.num_equations, nn = io::node_count(type), ndof = 6 * nn;
        std::int64_t nstate = 0;
        for (const auto& b : compiled->batches) nstate += static_cast<std::int64_t>(b.nstate) * b.count;
        const auto displace = [](exec::InternalForce& k, double amplitude) {
          const auto h = Kokkos::create_mirror_view(k.u);
          for (std::size_t q = 0; q < h.extent(0); ++q) h(q) = amplitude * std::sin(0.37 * static_cast<double>(q));
          Kokkos::deep_copy(k.u, h);
        };
        for (const Case& state : cases) {
          if (!wanted(state, uniform)) continue;
          auto k = std::make_shared<exec::InternalForce>(*compiled, exec::GeometryCache::On);
          const auto v = k->resolve(exec::default_force_settings());
          // The last step before the timed one is as long and goes the same way, as in a run.
          const double before = 2.0 * state.committed - state.step;
          for (int i = 1; i <= 10; ++i) {
            if (uniform) k->step = StepContext{1e-5 * i, 1e-5, 1};
            displace(*k, i < 10 ? before * i / 9.0 : state.committed);
            k->compute(v);
            k->commit_state();
          }
          displace(*k, state.step);
          const std::int64_t nel = k->num_elements(), N = compiled->dofs.num_nodes();
          std::int64_t bytes = 2 * neq * 8 + 3 * neq * 8 + nel * (nn + ndof + 1) * 4 + 3 * N * 8 + k->geometry_cache_bytes() + 2 * nstate * 8;
          if (v.scatter == exec::Scatter::Gather) bytes += 2 * nel * ndof * 8 + nel * ndof * 8 + neq * 8;
          for (const auto fibers : {exec::FiberLayout::Flat, exec::FiberLayout::Lanes}) {
            exec::ForceSettings s = v;
            s.fibers = fibers;
            registry.add({.name = shape + state.name + (uniform ? "_uniform" : "") + (fibers == exec::FiberLayout::Flat ? "_flat" : "_team"),
                          .unit = "call",
                          .bytes = bytes,
                          .items = nel,
                          .run = [k, s] { k->compute(s); },
                          .gated = true,
                          .bound = "compute"});
          }
        }
      }
    }
}

// Cables or links alone (docs/design.md, "Cables, links and yielding steel"): n x n chains of n elements hanging from fixed nodes,
// with masses on their nodes; cables under tension, links of three springs (friction, yielding and elastic; six on 6-DOF nodes)
// between nodes at one place.
void register_cables_and_links(Registry& registry, const Options& options) {
  if (!may_match("explicit_force_cables/", options.filter) && !may_match("explicit_force_links/", options.filter)) return;
  const int n = options.side();
  for (const bool link : {false, true})
    for (const int ndf : {3, 6}) {
      io::Model m;
      m.materials.push_back({1, io::NoMaterialData{}, {}});
      io::ElementGroup g;
      g.id = "chains", g.type = link ? io::ElementType::Link : io::ElementType::Cable, g.material = 1;
      g.cable.node_ndf = g.link.node_ndf = ndf;
      g.cable.EA = 1.0e6, g.cable.rho = 0.05, g.cable.tension = {500.0};
      const io::UniaxialData slides{5, {3.0e4, 20.0, -20.0, 0.0}}, yields{1, {30.0, 2.0e4, 0.02, 0.0, 55.0, 0.0, 55.0}},
          elastic{0, {5.0e4, 5.0e4}};
      g.link.directions = {0, 1, 2}, g.link.laws = {elastic, slides, yields};
      if (ndf == 6) g.link.directions = {0, 1, 2, 3, 4, 5}, g.link.laws = {elastic, slides, yields, elastic, elastic, elastic};
      io::Tag node = 0;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          for (int k = 0; k <= n; ++k) {
            m.nodes.tags.push_back(++node), m.nodes.ndf.push_back(ndf);
            m.nodes.coords.insert(m.nodes.coords.end(), {5.0 * i, 5.0 * j, link ? 0.0 : -2.0 * k});
            for (int d = 1; d <= ndf; ++d) {
              if (k == 0) m.fix.node.push_back(node), m.fix.dof.push_back(d);
              else m.mass.node.push_back(node), m.mass.dof.push_back(d), m.mass.value.push_back(d <= 3 ? 1.0 : 0.1);
            }
            if (k > 0) g.tags.push_back(static_cast<io::Tag>(g.tags.size()) + 1), g.connectivity.insert(g.connectivity.end(), {node - 1, node});
          }
      m.elements.push_back(g);
      compile::CompileOptions co;
      co.renumbering = compile::Renumbering::RCM;
      co.simd_width = simd_width();
      const auto compiled = std::make_shared<compile::Compiled>(compile::compile_model(m, co));
      auto k = std::make_shared<exec::InternalForce>(*compiled, exec::GeometryCache::On);
      const auto v = k->resolve(exec::default_force_settings());
      const auto displace = [&](double amplitude) {
        const auto h = Kokkos::create_mirror_view(k->u);
        for (std::size_t q = 0; q < h.extent(0); ++q) h(q) = amplitude * std::sin(0.37 * static_cast<double>(q));
        Kokkos::deep_copy(k->u, h);
      };
      displace(2e-3);
      k->compute(v);
      k->commit_state();
      displace(2.02e-3);
      const std::int64_t neq = compiled->dofs.num_equations, nel = k->num_elements(), N = compiled->dofs.num_nodes();
      std::int64_t nstate = 0;
      for (const auto& b : compiled->batches) nstate += static_cast<std::int64_t>(b.nstate) * b.count;
      std::int64_t bytes = 5 * neq * 8 + nel * (3 + 2 * ndf) * 4 + 3 * N * 8 + 2 * nstate * 8;
      if (v.scatter == exec::Scatter::Gather) bytes += 3 * nel * 2 * ndf * 8 + neq * 8;
      registry.add({.name = std::string(link ? "explicit_force_links/" : "explicit_force_cables/") + std::to_string(n) + "^3/" +
                            std::to_string(ndf) + "dof",
                    .unit = "call",
                    .bytes = bytes,
                    .items = nel,
                    .run = [k, v] { k->compute(v); },
                    .gated = true,
                    .bound = "memory"});
    }
}

void register_pml(Registry& registry, const Options& options) {
  if (!may_match("explicit_force_pml/", options.filter)) return;
  const int n = std::max(2, options.side() / 2);
  const int NX = n + 1;
  auto tag = [&](int i, int j, int k) { return 1 + i + NX * (j + NX * k); };
  io::Model m;
  for (int k = 0; k < NX; ++k)
    for (int j = 0; j < NX; ++j)
      for (int i = 0; i < NX; ++i) {
        m.nodes.tags.push_back(tag(i, j, k));
        m.nodes.ndf.push_back(9);
        m.nodes.coords.insert(m.nodes.coords.end(), {double(i), double(j), double(k - n)});
      }
  m.materials.push_back({1, io::ElasticIsotropicData{2.0e8, 0.25, 2000.0}, {}});
  io::ElementGroup g;
  g.id = "pml";
  g.type = io::ElementType::PML;
  g.material = 1;
  g.pml.thickness = n;
  g.pml.mesh_type = 0;  // General: the reference point on the face x = 0, the normal +x
  g.pml.mesh_parameters = {0.0, 0.0, 0.0, 1.0, 0.0, 0.0};
  io::RayleighRegion damping;
  damping.id = "000000";
  damping.alphaM = 0.248839;  // Femora's frequency Rayleigh, 10 % at 0.2 and 20 Hz
  damping.betaK = 1.57579e-3;
  int etag = 1;
  for (int k = 0; k < n; ++k)
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < n; ++i) {
        g.tags.push_back(etag);
        damping.elements.push_back(etag++);
        for (int c : {tag(i, j, k), tag(i + 1, j, k), tag(i + 1, j + 1, k), tag(i, j + 1, k), tag(i, j, k + 1),
                      tag(i + 1, j, k + 1), tag(i + 1, j + 1, k + 1), tag(i, j + 1, k + 1)})
          g.connectivity.push_back(c);
      }
  m.elements.push_back(g);
  m.rayleigh = {damping};
  for (int j = 0; j < NX; ++j)
    for (int i = 0; i < NX; ++i)
      for (int d = 1; d <= 9; ++d) {
        m.fix.node.push_back(tag(i, j, 0));
        m.fix.dof.push_back(d);
      }
  compile::CompileOptions co;
  co.renumbering = compile::Renumbering::RCM;
  co.simd_width = simd_width();
  const auto compiled = std::make_shared<compile::Compiled>(compile::compile_model(m, co));
  auto k = std::make_shared<exec::InternalForce>(*compiled, exec::GeometryCache::On);
  k->fill(1e-4, 1e-3);
  const std::int64_t neq = compiled->dofs.num_equations, nel = k->num_elements(), N = compiled->dofs.num_nodes();
  const auto v = k->resolve(exec::default_force_settings());
  for (const int phase : {2, 1}) {
    std::int64_t bytes = 2 * neq * 8 + 3 * neq * 8 + nel * 81 * 4 + 3 * N * 8 + nel * 8 * (phase == 1 ? 288 + 360 : 144);
    if (k->geometry_cache_bytes() > 0) bytes += nel * 608 * 8;  // the precomputed operators kept
    if (v.scatter == exec::Scatter::Gather) bytes += 2 * nel * 72 * 8 + nel * 72 * 8 + neq * 8;
    registry.add({.name = "explicit_force_pml/" + std::to_string(n) + "^3/phase" + std::to_string(phase),
                  .unit = "call",
                  .bytes = bytes,
                  .items = nel,
                  .run =
                      [k, v, phase] {
                        k->step.dT = 7.0e-5;
                        k->step.dynamic = 1;
                        k->step.pml_phase = phase;
                        k->compute(v);
                      },
                  .gated = true,
                  .bound = "compute"});
  }
}

void register_explicit(Registry& registry, const Options&) {
  registry.add_group(register_pml);
  registry.add_group(register_shells);
  registry.add_group(register_layered_shells);
  registry.add_group(register_cables_and_links);
  registry.add_group(register_constraints);
  registry.add_group(register_pile_springs);
  registry.add_group(register_beams);
  registry.add_group([](Registry& r, const Options& o) { register_model(r, o, true); });
  registry.add_group([](Registry& r, const Options& o) { register_model(r, o, false); });
  for (const auto type : {io::ElementType::SSPbrick, io::ElementType::FourNodeTetrahedron, io::ElementType::TenNodeTetrahedron})
    registry.add_group([type](Registry& r, const Options& o) { register_model(r, o, true, type); });
  const auto soil_on_every_solid = [&registry](const char* name, auto data) {
    for (const auto type : {io::ElementType::StdBrick, io::ElementType::SSPbrick, io::ElementType::FourNodeTetrahedron,
                            io::ElementType::TenNodeTetrahedron})
      registry.add_group([=](Registry& r, const Options& o) { register_soil(r, o, type, name, data); });
  };
  soil_on_every_solid("pdmy", soil);
  soil_on_every_solid("pimy", pimy);
  soil_on_every_solid("pdmy02", soil02);
  soil_on_every_solid("pdmy03", soil03);
  soil_on_every_solid("dp", drucker_prager);
  soil_on_every_solid("j2cyclic", j2_cyclic);
  soil_on_every_solid("manzari", manzari_dafalias);
}

}  // namespace femorax::bench
