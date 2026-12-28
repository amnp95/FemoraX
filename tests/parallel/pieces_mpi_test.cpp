// Models cut into pieces (docs/design.md, "Multi-node: the plan"), run by ctest with several MPI processes
// (parallel.pieces_mpi_*): a model cut into one piece per process gives the node and element responses of the same model
// run whole on one process, to rounding (to the solvers' tolerances for relaxation and the Krylov solves): explicit
// stages, gravity by relaxation and by Newton, Newmark (CG; GMRES in a static stage), staged construction, H5DRM, a pile
// tied to soil by exact constraint rows with a mass block. Exits 1 on a failure, naming it. Argument: a directory for the
// recorder files.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <hdf5.h>

#include "common/drm_writer.hpp"
#include "common/shell_models.hpp"
#include "common/synthetic_models.hpp"
#include "compile/batches.hpp"
#include "exec/explicit_analysis.hpp"
#include "exec/internal_force.hpp"
#include "exec/runtime.hpp"
#include "parallel/comm.hpp"

namespace {

namespace io = femorax::io;

// A layered soil column (laminar boundary, two Rayleigh regions) under a base pulse in x, with nodal masses and a
// constant load in y on its top nodes, two stages of one scheme. CentralDifference takes mass-proportional damping only
// (docs/todo.md item 24). `implicit` (with relax_first): gravity by Newton with the Krylov solve, then Newmark with
// Newton and ModifiedNewton; `pimy`: the upper layer PressureIndependMultiYield in its elastic stage, whose
// semi-definite tangent makes the static solve GMRES. `purpose` (docs/design.md, "Stages by purpose"): 1 or 2, the
// stages as purpose steps instead: gravity (its plastic switch), then a dynamic step to the same final time, explicit
// (1: its step from the stable step) or implicit (2: Newmark with Newton at dt).
io::Model column(const std::string& dir, double dt, int steps, io::Integrator integ, bool relax_first = false,
                 bool staged = false, bool implicit = false, bool pimy = false, int purpose = 0) {
  femorax::testing::ColumnSpec s;
  s.nx = 4, s.ny = 3, s.nz = 16;
  io::Model m = femorax::testing::soil_column(s);
  if (pimy) {
    io::PressureIndependMultiYieldData d;
    d.rho = 2.0183;
    d.refShearModul = 42000.0, d.refBulkModul = 91000.0, d.cohesi = 30.0, d.peakShearStra = 0.1;
    m.materials[1].data = d;
  }
  if (integ == io::Integrator::CentralDifference)
    for (auto& r : m.rayleigh) r.betaK = r.betaKinit = r.betaKcomm = 0.0;
  const int NX = s.nx + 1, NY = s.ny + 1;
  io::PathSeries ps;
  ps.tag = 1;
  ps.dt = dt;
  for (int k = 0; k <= 2 * steps + 4; ++k) {
    const double t = k * dt, T = 80 * dt;
    ps.values.push_back(t < T ? 3.0 * std::sin(M_PI * t / T) : 0.0);
  }
  m.time_series.push_back(ps);
  m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
  io::SimpleSeries ss;
  ss.tag = 5;
  m.simple_series.push_back(ss);
  io::PlainPattern pl;
  pl.tag = 3;
  pl.series = 5;
  for (int j = 0; j < NY; ++j)
    for (int i = 0; i < NX; ++i) {
      const int tag = 1 + i + NX * (j + NY * s.nz);
      pl.node.push_back(tag), pl.dof.push_back(2), pl.value.push_back(0.5 + 0.1 * i);
      m.mass.node.push_back(tag), m.mass.dof.push_back(1), m.mass.value.push_back(0.3 + 0.05 * j);
    }
  m.plain_patterns.push_back(pl);
  // A named array, not a braced list in the range-for: nvcc cannot deduce the latter's type.
  const std::array<std::pair<const char*, io::NodeResponse>, 2> node_responses{
      {{"d", io::NodeResponse::Disp}, {"a", io::NodeResponse::Accel}}};
  for (const auto& [name, response] : node_responses) {
    io::NodeRecorder nr;
    nr.file = dir + "/" + name + ".txt";
    nr.response = response;
    nr.time = true;
    nr.precision = 17;
    nr.nodes = m.nodes.tags;
    nr.dofs = {1, 2, 3};
    m.recorders.push_back({name, nr, {}});
    m.process.push_back({std::string("r") + name, "", io::RecorderStep{name}});
  }
  {  // the whole mesh's displacements and the elements' stresses (VTKHDF, element output across pieces)
    io::VtkhdfRecorder vr;
    vr.file = dir + "/v.vtkhdf";
    vr.responses = {"disp", "stress3D6"};
    m.recorders.push_back({"v", vr, {}});
    m.process.push_back({"rv", "", io::RecorderStep{"v"}});
  }
  {  // stations (schema 1.18), not in tag order: the top, a fixed base node (reported by no equation), mid-height, a base
     // corner
    io::VtkhdfRecorder sr;
    sr.file = dir + "/s.vtkhdf";
    sr.responses = {"disp", "accel"};
    const auto tag = [&](int i, int j, int k) { return io::Tag{1 + i + NX * (j + NY * k)}; };
    sr.nodes = {tag(2, 1, s.nz), tag(0, 0, 0), tag(1, 2, s.nz / 2), tag(s.nx, s.ny, 0)};
    m.recorders.push_back({"s", sr, {}});
    m.process.push_back({"rs", "", io::RecorderStep{"s"}});
  }
  m.process.push_back({"p3", "", io::PatternStep{3}});
  if (purpose > 0) {
    io::GravityStep g;
    g.tolerance = 1e-12;
    m.process.push_back({"gravity", "", g});
    m.process.push_back({"p2", "", io::PatternStep{2}});
    io::DynamicStep d;
    d.final_time = 2.0 * steps * dt;
    if (purpose == 2) {
      d.scheme = io::DynamicScheme::Implicit;
      d.dt = dt;
    }
    m.process.push_back({"shake", "", d});
    return m;
  }
  if (relax_first) {  // the weight and the loads by dynamic relaxation first (a static stage)
    io::AnalysisStep st;
    st.name = "gravity";
    st.type = io::AnalysisType::Static;
    st.num_steps = 3;
    st.integrator = io::Integrator::LoadControl;
    st.load_increment = 1.0 / 3.0;
    st.algorithm = io::Algorithm::Newton;
    st.test_type = io::TestType::NormDispIncr;
    st.test_tol = 1e-12;
    st.test_max_iter = 10;
    st.solution = implicit ? io::StaticSolution::Krylov : io::StaticSolution::Relaxation;
    st.relaxation_tolerance = 1e-12;
    st.solver_tolerance = 1e-13;
    m.process.push_back({st.name, "", st});
    if (staged) {  // the upper layer built after the lower one's gravity, then gravity again
      io::ActivationStep act;
      act.elements = m.elements[1].tags;
      m.process.push_back({"build", "", act});
      st.name = "gravity2";
      m.process.push_back({st.name, "", st});
    }
    io::LoadConstStep lc;
    lc.time = 0.0;
    m.process.push_back({"hold", "", lc});
  }
  m.process.push_back({"p2", "", io::PatternStep{2}});
  for (const char* name : {"first", "second"}) {
    io::AnalysisStep a;
    a.name = name;
    a.dt = dt;
    a.num_steps = steps;
    a.integrator = integ;
    if (implicit) {
      a.integrator = io::Integrator::Newmark;
      a.gamma = 0.5, a.beta = 0.25;
      a.algorithm = std::string(name) == "first" ? io::Algorithm::Newton : io::Algorithm::ModifiedNewton;
      a.test_type = io::TestType::NormDispIncr;
      a.test_tol = 1e-12;
      a.test_max_iter = 20;
      a.solver_tolerance = 1e-13;
    }
    m.process.push_back({a.name, "", a});
  }
  return m;
}

// A pile of six displacement beams with a mass of their own, tied to a block of elastic soil (sides and base fixed) by
// OpenSees' interface in exact form (constraint rows, one exact mass block), alphaM damping, a sudden force and moment at
// its head; CentralDifference, or Newmark with Newton (`implicit`). The cutter keeps the pile, the bricks around it and
// its mass block in one piece.
io::Model pile_block(const std::string& dir, double dt, int steps, bool implicit, bool gravity = false) {
  constexpr int nx = 6, ny = 6, nz = 8;
  io::Model m;
  auto sid = [&](int i, int j, int k) { return 1 + (i * (ny + 1) + j) * (nz + 1) + k; };
  for (int i = 0; i <= nx; ++i)
    for (int j = 0; j <= ny; ++j)
      for (int k = 0; k <= nz; ++k) {
        m.nodes.tags.push_back(sid(i, j, k));
        m.nodes.ndf.push_back(3);
        m.nodes.coords.insert(m.nodes.coords.end(), {1.0 * i, 1.0 * j, 1.0 * k});
        if (i == 0 || i == nx || j == 0 || j == ny || k == 0)
          for (int d = 1; d <= 3; ++d) m.fix.node.push_back(sid(i, j, k)), m.fix.dof.push_back(d);
      }
  constexpr double R = 0.3, Ep = 30.0e6;
  const double A = M_PI * R * R, I = M_PI * R * R * R * R / 4.0;
  m.materials.push_back({1, io::ElasticIsotropicData{30.0e3, 0.3, 2.0}, {}});
  m.materials.push_back({2, io::ElasticSection3dData{Ep, A, I, I, Ep / 2.4, 2.0 * I}, {}});
  io::ElementGroup soil;
  soil.id = "soil";
  soil.type = io::ElementType::StdBrick;
  soil.material = 1;
  soil.lumped = true;
  if (gravity) soil.body_force = {0.0, 0.0, -9.81 * 2.0};
  int tag = 1;
  for (int i = 0; i < nx; ++i)
    for (int j = 0; j < ny; ++j)
      for (int k = 0; k < nz; ++k) {
        soil.tags.push_back(tag++);
        soil.connectivity.insert(soil.connectivity.end(),
                                 {sid(i, j, k), sid(i + 1, j, k), sid(i + 1, j + 1, k), sid(i, j + 1, k), sid(i, j, k + 1),
                                  sid(i + 1, j, k + 1), sid(i + 1, j + 1, k + 1), sid(i, j + 1, k + 1)});
      }
  m.elements.push_back(soil);
  constexpr int segments = 6;
  for (int a = 0; a <= segments; ++a) {
    m.nodes.tags.push_back(1000 + a);
    m.nodes.ndf.push_back(6);
    m.nodes.coords.insert(m.nodes.coords.end(), {3.45, 3.55, 8.0 - 3.0 * a / segments});
  }
  io::ElementGroup beam;
  beam.id = "pile";
  beam.type = io::ElementType::DispBeamColumn;
  beam.material = 2;
  beam.beam.vecxz = {1.0, 0.0, 0.0};
  beam.beam.points = 3;
  beam.beam.density = 2.5;
  io::PileInterface face;
  face.radius = R;
  for (int sg = 0; sg < segments; ++sg) {
    beam.tags.push_back(5000 + sg);
    beam.connectivity.insert(beam.connectivity.end(), {1000 + sg, 1001 + sg});
    face.elements.push_back(5000 + sg);
  }
  m.elements.push_back(beam);
  m.pile_interfaces.push_back(face);
  io::RayleighRegion r;
  r.id = "all";
  r.alphaM = 20.0;
  r.elements = soil.tags;
  r.elements.insert(r.elements.end(), beam.tags.begin(), beam.tags.end());
  m.rayleigh.push_back(r);
  io::SimpleSeries ss;
  ss.tag = 5;
  m.simple_series.push_back(ss);
  io::PlainPattern pl;
  pl.tag = 3;
  pl.series = 5;
  pl.node = {1000, 1000, 1000}, pl.dof = {1, 2, 6}, pl.value = {100.0, 40.0, 10.0};
  m.plain_patterns.push_back(pl);
  // A named array, not a braced list in the range-for: nvcc cannot deduce the latter's type.
  const std::array<std::pair<const char*, io::NodeResponse>, 2> node_responses{
      {{"d", io::NodeResponse::Disp}, {"a", io::NodeResponse::Accel}}};
  for (const auto& [name, response] : node_responses) {
    io::NodeRecorder nr;
    nr.file = dir + "/" + name + ".txt";
    nr.response = response;
    nr.time = true;
    nr.precision = 17;
    nr.nodes = m.nodes.tags;
    nr.dofs = {1, 2, 3};
    m.recorders.push_back({name, nr, {}});
    m.process.push_back({std::string("r") + name, "", io::RecorderStep{name}});
  }
  if (gravity) {  // the soil's weight balanced by relaxation, the pile's tie group a block of its mass
    // 1e-6: the exact tie (its condition 4.7e4, weights near 1e2) with this soft soil stops relaxation near 1e-7 of the
    // reference on one process as on pieces.
    io::GravityStep g;
    g.tolerance = 1e-6;
    m.process.push_back({"gravity", "", g});
  }
  m.process.push_back({"p3", "", io::PatternStep{3}});
  io::AnalysisStep a;
  a.name = "push";
  a.dt = dt;
  a.num_steps = steps;
  a.integrator = io::Integrator::CentralDifference;
  if (implicit) {
    a.integrator = io::Integrator::Newmark;
    a.gamma = 0.5, a.beta = 0.25;
    a.algorithm = io::Algorithm::Newton;
    a.test_type = io::TestType::NormDispIncr;
    a.test_tol = 1e-12;
    a.test_max_iter = 20;
    a.solver_tolerance = 1e-13;
  }
  m.process.push_back({a.name, "", a});
  return m;
}

// A curved wall of shells, quadrilaterals below and triangles above, its base fixed and shaken along y; mass-proportional
// damping; ExplicitDifference, or Newmark with Newton. The cutter cuts it as it cuts soil.
io::Model shell_wall(const std::string& dir, double dt, int steps, bool implicit) {
  constexpr int n = 5, rows = 12;
  const auto part = [&](io::ElementType type) {
    return femorax::testing::shell_surface(
        type, n, 2 * rows,
        [](double s, double t) { return std::array<double, 3>{3.0 * s, 0.6 * std::sin(1.7 * s) + 0.4 * t * t, 12.0 * t}; }, 0.1,
        {3.0e7, 0.2, 0.25, 2.5, 1.0}, {2.0e7, 0.25, 0.12, 2.4, 0.7});
  };
  io::Model m = part(io::ElementType::FourNodeShell);
  auto upper = part(io::ElementType::ThreeNodeShell).elements.at(1);  // on the same nodes
  for (auto& t : upper.tags) t += 10000;
  m.elements.at(1) = upper;
  femorax::testing::fix_nodes(m, 1, n + 1);
  io::RayleighRegion r;
  r.id = "all";
  r.alphaM = 3.0;
  for (const auto& g : m.elements) r.elements.insert(r.elements.end(), g.tags.begin(), g.tags.end());
  m.rayleigh.push_back(r);
  io::PathSeries ps;
  ps.tag = 1, ps.dt = 10.0 * dt;
  for (int k = 0; k <= steps / 10 + 2; ++k) ps.values.push_back(10.0 * k < 0.5 * steps ? std::sin(M_PI * 10.0 * k / (0.5 * steps)) : 0.0);
  m.time_series.push_back(ps);
  m.patterns.push_back({2, 2, 1, 0.0, 1.0, {}});
  const std::array<std::pair<const char*, io::NodeResponse>, 2> node_responses{
      {{"d", io::NodeResponse::Disp}, {"a", io::NodeResponse::Accel}}};
  for (const auto& [name, response] : node_responses) {
    io::NodeRecorder nr;
    nr.file = dir + "/" + name + ".txt";
    nr.response = response;
    nr.time = true;
    nr.precision = 17;
    nr.nodes = m.nodes.tags;
    nr.dofs = {1, 2, 3};
    m.recorders.push_back({name, nr, {}});
    m.process.push_back({std::string("r") + name, "", io::RecorderStep{name}});
  }
  m.process.push_back({"p2", "", io::PatternStep{2}});
  io::AnalysisStep a;
  a.name = "shake";
  a.dt = dt;
  a.num_steps = steps;
  a.integrator = io::Integrator::ExplicitDifference;
  if (implicit) {
    a.integrator = io::Integrator::Newmark;
    a.gamma = 0.5, a.beta = 0.25;
    a.algorithm = io::Algorithm::Newton;
    a.test_type = io::TestType::NormDispIncr;
    a.test_tol = 1e-12;
    a.test_max_iter = 20;
    a.solver_tolerance = 1e-13;
  }
  m.process.push_back({a.name, "", a});
  return m;
}

// The recorders d and a of every node's displacement and acceleration, DOFs 1 to 3, and their process steps.
void record_nodes(io::Model& m, const std::string& dir) {
  const std::array<std::pair<const char*, io::NodeResponse>, 2> node_responses{
      {{"d", io::NodeResponse::Disp}, {"a", io::NodeResponse::Accel}}};
  for (const auto& [name, response] : node_responses) {
    io::NodeRecorder nr;
    nr.file = dir + "/" + name + ".txt";
    nr.response = response;
    nr.time = true;
    nr.precision = 17;
    nr.nodes = m.nodes.tags;
    nr.dofs = {1, 2, 3};
    m.recorders.push_back({name, nr, {}});
    m.process.push_back({std::string("r") + name, "", io::RecorderStep{name}});
  }
}

// A box of elastic soil in an absorbing layer of two PML elements on its sides and below it (their 9-DOF nodes tied to the
// soil's by equalDOF, the outer faces fixed, Rayleigh damping in the layer), a Ricker force on its top, off the centre:
// ExplicitDifference, or Newmark with Newton (`implicit`). `gravity`: the weight of the soil and of the layer (nodal
// loads there: a PML element has no body force) balanced by relaxation first. The cuts go through soil and layer alike.
io::Model pml_box(const std::string& dir, double dt, int steps, bool implicit, bool gravity) {
  constexpr int half = 2, depth = 3, layers = 2;
  constexpr double g = 9.81, rho = 2000.0;
  constexpr int I = half + layers, K = depth + layers, N = 2 * I + 1;
  io::Model m;
  const auto grid = [&](int i, int j, int k) { return (i + I) + N * ((j + I) + N * (k + K)); };
  const auto soil_node = [&](int i, int j, int k) { return std::abs(i) <= half && std::abs(j) <= half && k >= -depth; };
  const auto layer_node = [&](int i, int j, int k) { return !(std::abs(i) < half && std::abs(j) < half && k > -depth); };
  for (int k = -K; k <= 0; ++k)
    for (int j = -I; j <= I; ++j)
      for (int i = -I; i <= I; ++i) {
        if (soil_node(i, j, k)) {
          m.nodes.tags.push_back(1 + grid(i, j, k));
          m.nodes.ndf.push_back(3);
          m.nodes.coords.insert(m.nodes.coords.end(), {1.0 * i, 1.0 * j, 1.0 * k});
        }
        if (!layer_node(i, j, k)) continue;
        const int tag = 10001 + grid(i, j, k);
        m.nodes.tags.push_back(tag);
        m.nodes.ndf.push_back(9);
        m.nodes.coords.insert(m.nodes.coords.end(), {1.0 * i, 1.0 * j, 1.0 * k});
        if (soil_node(i, j, k))
          for (int d = 1; d <= 3; ++d)
            m.equal_dof.retained.push_back(1 + grid(i, j, k)), m.equal_dof.constrained.push_back(tag), m.equal_dof.dof.push_back(d);
        if (std::abs(i) == I || std::abs(j) == I || k == -K)
          for (int d = 1; d <= 9; ++d) m.fix.node.push_back(tag), m.fix.dof.push_back(d);
      }
  m.materials.push_back({1, io::ElasticIsotropicData{2.0e8, 0.25, rho}, {}});
  io::ElementGroup soil, layer;
  soil.id = "soil", soil.type = io::ElementType::StdBrick, soil.material = 1, soil.lumped = true;
  if (gravity) soil.body_force = {0.0, 0.0, -g * rho};
  layer.id = "layer", layer.type = io::ElementType::PML, layer.material = 1;
  layer.pml.thickness = layers;
  layer.pml.mesh_parameters = {0.0, 0.0, 0.0, 2.0 * half, 2.0 * half, 1.0 * depth};
  std::map<io::Tag, double> weight;
  int tag = 1;
  for (int k = -K; k < 0; ++k)
    for (int j = -I; j < I; ++j)
      for (int i = -I; i < I; ++i) {
        const bool in = i >= -half && i < half && j >= -half && j < half && k >= -depth;
        auto& e = in ? soil : layer;
        const int first = in ? 1 : 10001;
        e.tags.push_back(tag++);
        for (const auto n : {grid(i, j, k), grid(i + 1, j, k), grid(i + 1, j + 1, k), grid(i, j + 1, k), grid(i, j, k + 1),
                             grid(i + 1, j, k + 1), grid(i + 1, j + 1, k + 1), grid(i, j + 1, k + 1)}) {
          e.connectivity.push_back(first + n);
          if (!in) weight[first + n] -= g * rho / 8.0;
        }
      }
  io::RayleighRegion r;
  r.id = "layer";
  r.alphaM = 0.25, r.betaK = 1.6e-3;
  r.elements = layer.tags;
  m.rayleigh.push_back(r);
  m.elements.push_back(soil);
  m.elements.push_back(layer);
  record_nodes(m, dir);
  if (gravity) {
    io::SimpleSeries ss;
    ss.tag = 5;
    ss.linear = true;
    m.simple_series.push_back(ss);
    io::PlainPattern pl;
    pl.tag = 4, pl.series = 5;
    for (const auto& [node, w] : weight) pl.node.push_back(node), pl.dof.push_back(3), pl.value.push_back(w);
    m.plain_patterns.push_back(pl);
    m.process.push_back({"p4", "", io::PatternStep{4}});
    io::GravityStep gs;
    gs.tolerance = 1e-12;
    m.process.push_back({"gravity", "", gs});
  }
  io::PathSeries ps;
  ps.tag = 1, ps.dt = dt;
  const double f0 = 25.0, t0 = 1.2 / f0;
  for (int n = 0; n <= steps + 2; ++n) {
    const double x = M_PI * f0 * (n * dt - t0);
    ps.values.push_back((1.0 - 2.0 * x * x) * std::exp(-x * x));
  }
  m.time_series.push_back(ps);
  io::PlainPattern pl;
  pl.tag = 3, pl.series = 1;
  pl.node = {1 + grid(1, 0, 0), 1 + grid(1, 0, 0)}, pl.dof = {3, 1}, pl.value = {1.0e6, 3.0e5};
  m.plain_patterns.push_back(pl);
  m.process.push_back({"p3", "", io::PatternStep{3}});
  io::AnalysisStep a;
  a.name = "shake";
  a.dt = dt;
  a.num_steps = steps;
  a.integrator = io::Integrator::ExplicitDifference;
  if (implicit) {
    a.integrator = io::Integrator::Newmark;
    a.gamma = 0.5, a.beta = 0.25;
    a.algorithm = io::Algorithm::Newton;
    a.test_type = io::TestType::NormDispIncr;
    a.test_tol = 1e-9;  // of the layer's stresses too (their time integrals reach 1e3)
    a.test_max_iter = 20;
    a.solver_tolerance = 1e-13;
  }
  m.process.push_back({a.name, "", a});
  return m;
}

// Two blocks of concrete on a strip of elastic soil, held by contacts solved in the step alone (docs/design.md, "Contacts
// solved in the step"): the first one's nodes against the soil's below them (NodeContact), the second one's, which lie
// between the soil's, against the ground they lie in (EmbeddedNodeContact). Their weight balanced by relaxation, then a base
// pulse strong enough that both slide. The cutter keeps each block with the soil it stands on.
io::Model contact_blocks(const std::string& dir, double dt, int steps) {
  constexpr int nx = 12, ny = 4, nz = 3;
  io::Model m;
  const auto sid = [&](int i, int j, int k) { return 1 + i + (nx + 1) * (j + (ny + 1) * k); };
  for (int k = 0; k <= nz; ++k)
    for (int j = 0; j <= ny; ++j)
      for (int i = 0; i <= nx; ++i) {
        m.nodes.tags.push_back(sid(i, j, k));
        m.nodes.ndf.push_back(3);
        m.nodes.coords.insert(m.nodes.coords.end(), {1.0 * i, 1.0 * j, 1.0 * k});
        if (k == 0)
          for (int d = 1; d <= 3; ++d) m.fix.node.push_back(sid(i, j, k)), m.fix.dof.push_back(d);
      }
  m.materials.push_back({1, io::ElasticIsotropicData{6.0e4, 0.3, 2.0}, {}});
  m.materials.push_back({2, io::ElasticIsotropicData{3.0e6, 0.2, 2.4}, {}});
  m.materials.push_back({3, io::NoMaterialData{}, {}});
  const auto bricks = [&](const char* id, int material, double rho) {
    io::ElementGroup g;
    g.id = id, g.type = io::ElementType::StdBrick, g.material = material, g.lumped = true;
    g.body_force = {0.0, 0.0, -9.81 * rho};
    return g;
  };
  int tag = 1;
  const auto brick = [&](io::ElementGroup& g, const std::array<int, 8>& n) {
    g.tags.push_back(tag++);
    g.connectivity.insert(g.connectivity.end(), n.begin(), n.end());
  };
  auto soil = bricks("soil", 1, 2.0), concrete = bricks("blocks", 2, 2.4);
  for (int k = 0; k < nz; ++k)
    for (int j = 0; j < ny; ++j)
      for (int i = 0; i < nx; ++i)
        brick(soil, {sid(i, j, k), sid(i + 1, j, k), sid(i + 1, j + 1, k), sid(i, j + 1, k), sid(i, j, k + 1), sid(i + 1, j, k + 1),
                     sid(i + 1, j + 1, k + 1), sid(i, j + 1, k + 1)});
  io::ElementGroup pairs, embedded;
  pairs.id = "pairs", pairs.type = io::ElementType::NodeContact, pairs.contact.mu = 0.3;
  embedded.id = "embedded", embedded.type = io::ElementType::EmbeddedNodeContact, embedded.contact.mu = 0.25;
  embedded.contact.solved = true;
  for (auto* g : {&pairs, &embedded}) g->material = 3, g->contact.orients = {{0.0, 0.0, 1.0}};
  constexpr int n = 2;  // bricks along a block's sides
  for (int b = 0; b < 2; ++b) {
    const double x0 = b == 0 ? 2.0 : 7.3, y0 = b == 0 ? 1.0 : 0.6;
    const auto bid = [&](int i, int j, int k) { return 1001 + 100 * b + i + (n + 1) * (j + (n + 1) * k); };
    for (int k = 0; k <= n; ++k)
      for (int j = 0; j <= n; ++j)
        for (int i = 0; i <= n; ++i) {
          const double x = x0 + i, y = y0 + j;
          m.nodes.tags.push_back(bid(i, j, k));
          m.nodes.ndf.push_back(3);
          m.nodes.coords.insert(m.nodes.coords.end(), {x, y, 1.0 * nz + k});
          if (k > 0) continue;
          const int si = static_cast<int>(x), sj = static_cast<int>(y);
          if (b == 0) {
            pairs.tags.push_back(tag++);
            pairs.connectivity.insert(pairs.connectivity.end(), {sid(si, sj, nz), bid(i, j, 0)});
            pairs.contact.orient_of.push_back(0);
            continue;
          }
          // The tetrahedron below the triangle of the brick's top that holds the node.
          const bool right = x - si >= y - sj;
          embedded.tags.push_back(tag++);
          embedded.connectivity.insert(embedded.connectivity.end(),
                                       {bid(i, j, 0), sid(si, sj, nz), right ? sid(si + 1, sj, nz) : sid(si + 1, sj + 1, nz),
                                        right ? sid(si + 1, sj + 1, nz) : sid(si, sj + 1, nz), sid(si, sj, nz - 1)});
          embedded.contact.orient_of.push_back(0);
        }
    for (int k = 0; k < n; ++k)
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
          brick(concrete, {bid(i, j, k), bid(i + 1, j, k), bid(i + 1, j + 1, k), bid(i, j + 1, k), bid(i, j, k + 1),
                           bid(i + 1, j, k + 1), bid(i + 1, j + 1, k + 1), bid(i, j + 1, k + 1)});
  }
  for (const auto& g : {soil, concrete, pairs, embedded}) m.elements.push_back(g);
  io::RayleighRegion r;
  r.id = "all";
  r.alphaM = 2.0;
  r.elements = soil.tags;
  r.elements.insert(r.elements.end(), concrete.tags.begin(), concrete.tags.end());
  m.rayleigh.push_back(r);
  io::PathSeries ps;
  ps.tag = 1, ps.dt = dt;
  for (int k = 0; k <= steps + 2; ++k) ps.values.push_back(k < steps / 2 ? 8.0 * std::sin(4.0 * M_PI * k / steps) : 0.0);
  m.time_series.push_back(ps);
  m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
  record_nodes(m, dir);
  io::GravityStep g;
  g.tolerance = 1e-12;
  m.process.push_back({"gravity", "", g});
  m.process.push_back({"p2", "", io::PatternStep{2}});
  io::AnalysisStep a;
  a.name = "shake";
  a.dt = dt;
  a.num_steps = steps;
  a.integrator = io::Integrator::ExplicitDifference;
  m.process.push_back({a.name, "", a});
  return m;
}

// Fine soil on coarse soil: the nodes of the fine bricks' lower face embedded in the coarse bricks below (constraint rows
// that a cut may separate from their hosts), nodal masses on them, a base pulse and forces on two of them.
// ExplicitDifference after gravity by relaxation and the fine soil activated on the coarse one (`scheme` 0),
// CentralDifference with mass-proportional damping (1), Newmark with Newton (2).
io::Model transition(const std::string& dir, double dt, int steps, int scheme) {
  io::Model m;
  m.materials.push_back({1, io::ElasticIsotropicData{2.0e5, 0.3, 2.1}, {}});
  m.materials.push_back({2, io::ElasticIsotropicData{0.8e5, 0.3, 1.9}, {}});
  int element = 1;
  // nx x ny x nz bricks of side h from (x0, y0, z0); node tags from `first`.
  const auto block = [&](const char* id, int material, int first, int nx, int ny, int nz, double h, double x0, double y0, double z0) {
    const auto at = [=](int i, int j, int k) { return first + i + (nx + 1) * (j + (ny + 1) * k); };
    for (int k = 0; k <= nz; ++k)
      for (int j = 0; j <= ny; ++j)
        for (int i = 0; i <= nx; ++i) {
          m.nodes.tags.push_back(at(i, j, k));
          m.nodes.ndf.push_back(3);
          m.nodes.coords.insert(m.nodes.coords.end(), {x0 + i * h, y0 + j * h, z0 + k * h});
        }
    io::ElementGroup g;
    g.id = id, g.type = io::ElementType::StdBrick, g.material = material, g.lumped = true;
    if (scheme == 0) g.body_force = {0.0, 0.0, -9.81 * (material == 1 ? 2.1 : 1.9)};
    for (int k = 0; k < nz; ++k)
      for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i) {
          g.tags.push_back(element++);
          for (const auto n : {at(i, j, k), at(i + 1, j, k), at(i + 1, j + 1, k), at(i, j + 1, k), at(i, j, k + 1), at(i + 1, j, k + 1),
                               at(i + 1, j + 1, k + 1), at(i, j + 1, k + 1)})
            g.connectivity.push_back(n);
        }
    m.elements.push_back(g);
  };
  constexpr int N = 5, nf = 9;  // coarse bricks of 2 m, fine ones of 1 m
  block("coarse", 1, 1, N, N, 2, 2.0, 0.0, 0.0, 0.0);
  block("fine", 2, 1001, nf, nf, 3, 1.0, 0.5, 0.5, 4.0);
  for (int n = 1; n <= (N + 1) * (N + 1); ++n)
    for (int d = 1; d <= 3; ++d) m.fix.node.push_back(n), m.fix.dof.push_back(d);
  for (int j = 0; j <= nf; ++j)
    for (int i = 0; i <= nf; ++i) {
      const int node = 1001 + i + (nf + 1) * j;
      const int hi = std::min(N - 1, static_cast<int>((0.5 + i) / 2.0)), hj = std::min(N - 1, static_cast<int>((0.5 + j) / 2.0));
      io::EmbeddedNode e;
      e.node = node, e.host = m.elements[0].tags[static_cast<std::size_t>(N * N + hj * N + hi)];
      m.embedded_nodes.push_back(e);
      for (int d = 1; d <= 3; ++d) m.mass.node.push_back(node), m.mass.dof.push_back(d), m.mass.value.push_back(0.2 + 0.01 * i);
    }
  io::RayleighRegion r;
  r.id = "all";
  r.alphaM = 3.0;
  for (const auto& g : m.elements) r.elements.insert(r.elements.end(), g.tags.begin(), g.tags.end());
  m.rayleigh.push_back(r);
  io::PathSeries ps;
  ps.tag = 1, ps.dt = dt;
  for (int k = 0; k <= steps + 2; ++k) ps.values.push_back(k < steps / 2 ? 5.0 * std::sin(2.0 * M_PI * k / steps) : 0.0);
  m.time_series.push_back(ps);
  m.patterns.push_back({2, 1, 1, 0.0, 1.0, {}});
  io::PlainPattern pl;
  pl.tag = 3, pl.series = 1;
  pl.node = {1001, 1001 + nf * (nf + 2) / 2}, pl.dof = {2, 3}, pl.value = {4.0, -9.0};
  m.plain_patterns.push_back(pl);
  record_nodes(m, dir);
  if (scheme == 0) {
    io::GravityStep g;
    g.tolerance = 1e-12;
    io::ActivationStep build;
    build.elements = m.elements[1].tags;
    m.process.push_back({"gravity", "", g});
    m.process.push_back({"build", "", build});
    m.process.push_back({"gravity2", "", g});
  }
  m.process.push_back({"p2", "", io::PatternStep{2}});
  m.process.push_back({"p3", "", io::PatternStep{3}});
  io::AnalysisStep a;
  a.name = "shake";
  a.dt = dt;
  a.num_steps = steps;
  a.integrator = scheme == 1 ? io::Integrator::CentralDifference : io::Integrator::ExplicitDifference;
  if (scheme == 2) {
    a.integrator = io::Integrator::Newmark;
    a.gamma = 0.5, a.beta = 0.25;
    a.algorithm = io::Algorithm::Newton;
    a.test_type = io::TestType::NormDispIncr;
    a.test_tol = 1e-13;
    a.test_max_iter = 20;
    a.solver_tolerance = 1e-13;
  }
  m.process.push_back({a.name, "", a});
  return m;
}

// A dataset of an HDF5 file as doubles (empty when the file or the dataset is missing).
std::vector<double> dataset(const std::string& file, const char* name) {
  std::vector<double> out;
  if (!std::filesystem::exists(file)) return out;
  const hid_t f = H5Fopen(file.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  if (f < 0) return out;
  if (H5Lexists(f, name, H5P_DEFAULT) > 0) {
    const hid_t d = H5Dopen2(f, name, H5P_DEFAULT);
    const hid_t sp = H5Dget_space(d);
    const auto n = H5Sget_simple_extent_npoints(sp);
    out.resize(static_cast<std::size_t>(n));
    H5Dread(d, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    H5Sclose(sp);
    H5Dclose(d);
  }
  H5Fclose(f);
  return out;
}

std::vector<std::vector<double>> rows(const std::string& file) {
  std::vector<std::vector<double>> out;
  std::ifstream in(file);
  for (std::string line; std::getline(in, line);) {
    std::istringstream ss(line);
    std::vector<double> r;
    for (double x; ss >> x;) r.push_back(x);
    if (!r.empty()) out.push_back(r);
  }
  return out;
}

// The column driven by an H5DRM pattern whose layer is its bottom row of elements (stations: the nodes at the two lowest
// levels; boundary: the upper one), a synthetic incident motion, ExplicitDifference with Rayleigh damping. On several
// pieces the upper ones hold no DRM node. The file is written once (`write`).
io::Model drm_column(const std::string& dir, const std::string& drm, double dt, int steps, bool write) {
  femorax::testing::ColumnSpec s;
  s.nx = 3, s.ny = 3, s.nz = 24;
  io::Model m = femorax::testing::soil_column(s);
  if (write) {
    femorax::testing::DrmData d;
    for (int k = 0; k <= 1; ++k)
      for (int j = 0; j <= s.ny; ++j)
        for (int i = 0; i <= s.nx; ++i) {
          d.xyz.insert(d.xyz.end(), {i * s.dx, j * s.dy, -s.nz * s.dz + k * s.dz});
          d.internal.push_back(k == 1 ? 1 : 0);
        }
    const auto S = d.internal.size();
    d.samples = steps + 3;
    d.dt = dt;
    d.tend = (d.samples - 1) * dt;
    d.disp.assign(3 * S * static_cast<std::size_t>(d.samples), 0.0);
    d.acc = d.disp;
    const double w = 2.0 * M_PI * 25.0, A = 1e-3, c = 200.0;
    for (std::size_t st = 0; st < S; ++st)
      for (std::int64_t n = 0; n < d.samples; ++n) {
        const double t = n * dt - (d.xyz[3 * st + 2] + s.nz * s.dz) / c;
        const double env = t > 0.0 ? 1.0 : 0.0;
        for (int comp = 0; comp < 2; ++comp) {
          const std::size_t r = (3 * st + static_cast<std::size_t>(comp)) * static_cast<std::size_t>(d.samples) + static_cast<std::size_t>(n);
          const double a = comp == 0 ? A : 0.4 * A;
          d.disp[r] = env * a * (1.0 - std::cos(w * t));
          d.acc[r] = env * a * w * w * std::cos(w * t);
        }
      }
    femorax::testing::write_drm_file(drm, d);
  }
  io::H5DrmPattern hp;
  hp.tag = 4;
  hp.file = hp.path = drm;
  m.drm_patterns.push_back(hp);
  // A named array, not a braced list in the range-for: nvcc cannot deduce the latter's type.
  const std::array<std::pair<const char*, io::NodeResponse>, 2> node_responses{
      {{"d", io::NodeResponse::Disp}, {"a", io::NodeResponse::Accel}}};
  for (const auto& [name, response] : node_responses) {
    io::NodeRecorder nr;
    nr.file = dir + "/" + name + ".txt";
    nr.response = response;
    nr.time = true;
    nr.precision = 17;
    nr.nodes = m.nodes.tags;
    nr.dofs = {1, 2, 3};
    m.recorders.push_back({name, nr, {}});
    m.process.push_back({std::string("r") + name, "", io::RecorderStep{name}});
  }
  m.process.push_back({"p4", "", io::PatternStep{4}});
  io::AnalysisStep a;
  a.name = "drm";
  a.dt = dt;
  a.num_steps = steps;
  a.integrator = io::Integrator::ExplicitDifference;
  m.process.push_back({a.name, "", a});
  return m;
}

// Runs `make(dir)` cut into pieces and whole, and compares the recorders d and a (at least `records` rows).
std::string g_only;  // the second argument: run only the cases whose name starts with it

// tol: the largest difference allowed, relative to each record's peak (the Krylov cases: their solves' tolerance).
// elastic: every material is elastic, so relaxation's divergence watch must find each trip a transient: no stage may
// end with more mass than it started with.
int compare(const femorax::parallel::Comm& comm, const std::string& base, const std::string& name, std::size_t records,
            const std::function<io::Model(const std::string&)>& make, double tol = 1e-10, bool elastic = false) {
  if (!g_only.empty() && name.rfind(g_only, 0) != 0) return 0;
  int failures = 0;
  const std::string pieces = base + "/" + name + "_pieces", whole = base + "/" + name + "_whole";
  if (comm.rank() == 0) {
    std::filesystem::create_directories(pieces);
    std::filesystem::create_directories(whole);
  }
  comm.barrier();
  try {
    femorax::exec::RunOptions o;
    o.verbose = true;
    o.contact_tolerance = 1e-13, o.contact_sweeps = 5000;
    const auto cut = femorax::exec::run_model(make(pieces), o);
    o.verbose = false;
    o.pieces_from_processes = false;
    const auto one = femorax::exec::run_model(make(whole), o);
    if (elastic)
      for (const auto* rep : {&cut, &one})
        for (const auto& st : rep->stages)
          if (st.relaxation_unstable > 0 || st.relaxation_mass_factor > 1.0) {
            std::fprintf(stderr, "%s, stage %s on %s: %lld of %lld stability checks unstable, %g of the mass\n",
                         name.c_str(), st.name.c_str(), rep == &cut ? "pieces" : "one process",
                         static_cast<long long>(st.relaxation_unstable), static_cast<long long>(st.relaxation_probes),
                         st.relaxation_mass_factor);
            ++failures;
          }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "rank %d: %s: %s\n", comm.rank(), name.c_str(), e.what());
    std::fflush(stderr);
    comm.abort(1);  // the other processes may be waiting in a collective call
  }
  comm.barrier();
  if (comm.rank() == 0 && failures == 0) {
    for (const char* rec : {"d", "a"}) {
      const auto A = rows(pieces + "/" + rec + ".txt"), B = rows(whole + "/" + rec + ".txt");
      if (A.size() != B.size() || A.size() < records) {
        std::fprintf(stderr, "%s %s: %zu rows on %d pieces, %zu whole\n", name.c_str(), rec, A.size(), comm.size(), B.size());
        ++failures;
        continue;
      }
      double peak = 0.0, diff = 0.0;
      for (std::size_t r = 0; r < A.size(); ++r) {
        if (A[r].size() != B[r].size()) {
          ++failures;
          break;
        }
        for (std::size_t k = 1; k < A[r].size(); ++k) {
          peak = std::max(peak, std::abs(B[r][k]));
          diff = std::max(diff, std::abs(A[r][k] - B[r][k]));
        }
        if (A[r][0] != B[r][0]) ++failures;  // the same times
      }
      std::printf("%s %s on %d pieces: %zu records, the largest difference %.3e of the peak %.4e\n", name.c_str(), rec,
                  comm.size(), A.size(), diff / peak, peak);
      if (!(peak > 0.0) || diff > tol * peak) ++failures;
    }
    // The VTKHDF recorders' node and element output and their points' and cells' tags, when the model has them: the
    // whole mesh (v) and the stations (s).
    const std::array<std::pair<const char*, const char*>, 7> datasets{
        {{"v", "/VTKHDF/PointData/displacement"}, {"v", "/VTKHDF/CellData/stress3D6"}, {"s", "/VTKHDF/PointData/displacement"},
         {"s", "/VTKHDF/PointData/acceleration"}, {"s", "/VTKHDF/PointData/nodeTags"}, {"s", "/VTKHDF/CellData/eleTags"},
         {"s", "/VTKHDF/NumberOfPoints"}}};
    for (const auto& [file, ds] : datasets) {
      const std::string f = std::string("/") + file + ".vtkhdf";
      const auto A = dataset(pieces + f, ds), B = dataset(whole + f, ds);
      if (A.empty() && B.empty()) continue;
      if (A.size() != B.size() || A.empty()) {
        std::fprintf(stderr, "%s %s%s: %zu values on %d pieces, %zu whole\n", name.c_str(), file, ds, A.size(), comm.size(),
                     B.size());
        ++failures;
        continue;
      }
      double peak = 0.0, diff = 0.0;
      for (std::size_t k = 0; k < A.size(); ++k) {
        peak = std::max(peak, std::abs(B[k]));
        diff = std::max(diff, std::abs(A[k] - B[k]));
      }
      std::printf("%s %s%s on %d pieces: %zu values, the largest difference %.3e of the peak %.4e\n", name.c_str(), file,
                  ds, comm.size(), A.size(), diff / peak, peak);
      if (!(peak > 0.0) || diff > tol * peak) ++failures;
    }
  }
  return failures;
}

}  // namespace

int main(int argc, char** argv) {
  femorax::Runtime runtime(argc, argv);
  const auto& comm = femorax::parallel::Comm::world();
  const std::string base = argc > 1 ? argv[1] : "pieces_mpi_out";
  if (argc > 2) g_only = argv[2];
  int failures = 0;
  // The stable step of the column (both schemes), from its compiled model on every process.
  double dt = 0.0;
  {
    const io::Model m = column(base, 1e-3, 10, io::Integrator::ExplicitDifference);
    const auto c = femorax::compile::compile_model(m, femorax::compile::CompileOptions{});
    femorax::exec::InternalForce force(c, femorax::exec::GeometryCache::Auto);
    dt = 0.5 * std::min(force.min_critical_dt(femorax::ExplicitScheme::CentralDifference),
                        force.min_critical_dt(femorax::ExplicitScheme::ExplicitDifference));
  }
  const int steps = 300;
  for (const auto integ : {io::Integrator::CentralDifference, io::Integrator::ExplicitDifference})
    failures += compare(comm, base, integ == io::Integrator::CentralDifference ? "cd" : "ed", 2 * steps,
                        [&](const std::string& dir) { return column(dir, dt, steps, integ); });
  // Gravity by dynamic relaxation, then shaking.
  failures += compare(comm, base, "relax", 2 * steps + 3, [&](const std::string& dir) {
    return column(dir, dt, steps, io::Integrator::ExplicitDifference, true);
  });
  // Staged construction: the upper layer activated after the lower one's gravity.
  failures += compare(comm, base, "staged", 2 * steps + 6, [&](const std::string& dir) {
    return column(dir, dt, steps, io::Integrator::ExplicitDifference, true, true);
  });
  // Implicit stages (step 6): gravity by Newton with the Krylov solve (CG; GMRES with the PIMY layer), then Newmark with
  // Newton and ModifiedNewton at four times the explicit step.
  for (const bool pimy : {false, true})
    failures += compare(comm, base, pimy ? "newmark_gmres" : "newmark", steps / 2 + 3, [&](const std::string& dir) {
      return column(dir, 4.0 * dt, steps / 4, io::Integrator::Newmark, true, false, true, pimy);
    });
  // The purpose stages (docs/design.md, "Stages by purpose"): gravity with the PIMY layer's switch to plastic, then a
  // dynamic step, explicit (its step from the stable step, the same on every process) and implicit.
  // Its gravity is two balances by relaxation (elastic, then with the PIMY layer plastic), each agreeing across cuts to
  // relaxation's tolerance (1e-12, as "relax"), which the shaking of the plastic layer amplifies: 1.7e-10 of the peak
  // acceleration on 3 pieces.
  failures += compare(
      comm, base, "purpose_explicit", 2 * steps / 2,
      [&](const std::string& dir) { return column(dir, dt, steps, io::Integrator::ExplicitDifference, false, false, false, true, 1); },
      1e-9);
  // Its Newton test stops at an unbalanced force of 1e-8 of the largest one so far (gravity's): the pieces' Krylov
  // solves sum in another order, so they agree to that tolerance, which Newmark's accelerations amplify (on 2 and 4
  // pieces: 1.7e-8 of the peak displacement, 3.6e-6 of the peak acceleration), not to rounding.
  failures += compare(
      comm, base, "purpose_implicit", steps / 2, [&](const std::string& dir) {
        return column(dir, 4.0 * dt, steps / 4, io::Integrator::Newmark, false, false, false, true, 2);
      },
      2e-5);
  // Constraints and beams (step 7): the pile tied to the soil, explicit and implicit.
  // OpenSees' exact tie (the tie's condition 4.7e4, rows of weights near 1e2 that cancel) amplifies rounding: on one
  // process the same run moves by 2e-6 of the peak acceleration (1e-8 of the displacement) between the H200's kernel
  // layouts for the rows and the mass block, and between the CPU and the H200. Pieces sum in another order, so they
  // agree to that sensitivity, not to the last bits (CPUs: 1.4e-12; the H200 on 3 and 4 pieces: 1.5e-6).
  failures += compare(
      comm, base, "pile_cd", 400, [&](const std::string& dir) { return pile_block(dir, 2e-5, 400, false); }, 1e-5);
  // Gravity by relaxation with the pile's tie group as a block of its mass (docs/design.md, "General gravity: tie
  // groups on several processes"), then the push. Relaxation agrees across cuts to its tolerance (1e-6 of the weight):
  // on 2-4 pieces the displacements within 2.5e-7 of the peak, the accelerations within 1.9e-4 (the force relaxation
  // leaves, over this soft soil's mass, starts the push). On 3 pieces its pseudo motion swings past the divergence
  // watch's threshold in a piece: a transient, which a stability check whose finite difference was rounding took for
  // an instability (the elastic pile read 600 times too stiff; docs/design.md, "General gravity").
  failures += compare(
      comm, base, "pile_gravity", 201, [&](const std::string& dir) { return pile_block(dir, 2e-5, 200, false, true); },
      1e-3, true);
  // The tie squares the condition of the Krylov solve (about 210 CG iterations a Newton iteration here): the dot
  // products' order differs on pieces, so their accelerations agree to the solve's tolerance, not to rounding.
  failures += compare(
      comm, base, "pile_newmark", 60, [&](const std::string& dir) { return pile_block(dir, 2e-4, 60, true); }, 1e-8);
  // Shells, cut across the wall.
  failures += compare(comm, base, "shells_ed", 400, [&](const std::string& dir) { return shell_wall(dir, 4e-5, 400, false); });
  failures += compare(
      comm, base, "shells_newmark", 40, [&](const std::string& dir) { return shell_wall(dir, 4e-4, 40, true); }, 1e-8);
  // Absorbing layers cut anywhere (docs/design.md, "PML on several processes").
  failures += compare(comm, base, "pml_ed", 400, [&](const std::string& dir) { return pml_box(dir, 2.5e-4, 400, false, false); });
  failures += compare(comm, base, "pml_gravity", 401, [&](const std::string& dir) { return pml_box(dir, 2.5e-4, 400, false, true); });
  failures += compare(
      comm, base, "pml_newmark", 60, [&](const std::string& dir) { return pml_box(dir, 1e-3, 60, true, false); }, 1e-8);
  // Embedded nodes whose hosts may lie in another piece.
  failures += compare(comm, base, "transition_ed", 302, [&](const std::string& dir) { return transition(dir, 5e-4, 300, 0); });
  failures += compare(comm, base, "transition_cd", 300, [&](const std::string& dir) { return transition(dir, 5e-4, 300, 1); });
  failures += compare(
      comm, base, "transition_newmark", 60, [&](const std::string& dir) { return transition(dir, 2e-3, 60, 2); }, 1e-8);
  // Contacts solved in the step: the sweeps of a step end at the test's tolerance, where every process looks at its own.
  failures += compare(comm, base, "contacts", 401, [&](const std::string& dir) { return contact_blocks(dir, 2e-4, 400); }, 1e-8);
  // H5DRM: the file written once by the first process.
  const std::string drm = base + "/input.h5drm";
  if (comm.rank() == 0) {
    std::filesystem::create_directories(base);
    drm_column(base, drm, dt, steps, true);
  }
  comm.barrier();
  failures += compare(comm, base, "drm", steps, [&](const std::string& dir) { return drm_column(dir, drm, dt, steps, false); });
  const double total = comm.sum(static_cast<double>(failures));
  if (comm.rank() == 0) std::printf("%s\n", total == 0.0 ? "every check passed" : "FAILED");
  return total == 0.0 ? 0 : 1;
}
