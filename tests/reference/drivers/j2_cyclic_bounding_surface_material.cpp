// Reference driver for J2CyclicBoundingSurface (3D): runs the OpenSees class
// (SRC/material/nD/UWmaterials/J2CyclicBoundingSurface{,3D}.cpp) along strain paths at the
// Gauss-point level (no domain) and records stress, tangent, kappa and psi at every step.
//
//   j2_cyclic_bounding_surface_material <out_dir>
//
// writes <out_dir>/J2CyclicBoundingSurface_<set>_<path>.txt (format: driver_common.hpp) and
// prints a demonstration of the uninitialized m_psi_np1 to standard output.
//
// Each step sets the global ops_Dt (what Domain::update sets: the step's time increment),
// calls setTrialStrain, getStress and getTangent, then commitState. Every 7th step first tries
// another trial strain (three times the increment), records the stress it returns, and
// discards it (revertToLastCommit), as Newton iterations do. The stage (m_ElastFlag, a static
// member: one value for every J2CyclicBoundingSurface of the program) is set at the start of
// every path and wherever it changes, through updateParameter(1, ...), what OpenSees'
// updateMaterialStage command calls.
//
// The material is a subclass of J2CyclicBoundingSurface3D that sets m_psi_np1 = m_psi_n after
// the constructor: OpenSees leaves m_psi_np1 uninitialized (the demonstration printed at the
// end shows what that does in a run that starts in the elastic stage), so without it the
// reference would depend on the heap's contents. The constructor is the one getCopy calls.

#include "driver_common.hpp"

#include <Information.h>
#include <J2CyclicBoundingSurface3D.h>
#include <Matrix.h>
#include <Vector.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <vector>

extern double ops_Dt;

namespace {

using Strain = std::array<double, 6>;  // OpenSees order 11 22 33 12 23 31 (engineering)

struct Step {
  int stage;
  double dt;  // ops_Dt
  Strain eps;
};
using Path = std::vector<Step>;

const double pi = 3.14159265358979323846;

struct Set {
  std::string name;
  double G, K, su, rho, h, m, h0, chi, beta;
  double gr() const { return 2.0 * su / (std::sqrt(3.0) * G); }  // simple-shear strength over G
};

// The material an element gets (getCopy's constructor), with m_psi_np1 set.
class Probe : public J2CyclicBoundingSurface3D {
 public:
  explicit Probe(const Set& s)
      : J2CyclicBoundingSurface3D(1, s.G, s.K, s.su, s.rho, s.h, s.m, s.h0, s.chi, s.beta) {
    m_psi_np1 = m_psi_n;
  }
  double kappa() const { return m_kappa_np1; }
  double psi() const { return m_psi_np1; }
};

void set_stage(NDMaterial& mat, int stage) {
  Information info(stage);
  mat.updateParameter(1, info);
}

// ---- strain paths (g: the set's strength strain, 2 su / (sqrt(3) G)) ----------------------

Path monotonic_shear(double g, double dt) {  // simple shear gamma31 to 8 g
  Path p;
  for (int k = 1; k <= 40; ++k) p.push_back({1, dt, {0, 0, 0, 0, 0, 8.0 * g * k / 40.0}});
  return p;
}

Path cyclic_shear(double g, double dt) {  // growing amplitude 0.5, 1, 2 g, then 4 g
  Path p;
  const double amp[4] = {0.5, 1.0, 2.0, 4.0};
  for (int c = 0; c < 4; ++c)
    for (int k = 1; k <= 16; ++k) p.push_back({1, dt, {0, 0, 0, amp[c] * g * std::sin(2 * pi * k / 16.0), 0, 0}});
  return p;
}

Path oedometric(double g, double dt) {  // elastic consolidation, then plastic load, unload, reload
  Path p;
  for (int k = 1; k <= 8; ++k) p.push_back({0, dt, {0, 0, -1.0 * g * k / 8.0, 0, 0, 0}});
  for (int k = 1; k <= 20; ++k) p.push_back({1, dt, {0, 0, -g - 3.0 * g * k / 20.0, 0, 0, 0}});
  for (int k = 1; k <= 12; ++k) p.push_back({1, dt, {0, 0, -4.0 * g + 2.0 * g * k / 12.0, 0, 0, 0}});
  for (int k = 1; k <= 12; ++k) p.push_back({1, dt, {0, 0, -2.0 * g - 3.0 * g * k / 12.0, 0, 0, 0}});
  return p;
}

Path triaxial(double g, double dt) {  // isochoric compression to 5 g, then extension to -5 g
  Path p;
  auto at = [&](double e) { return Strain{0.5 * e, 0.5 * e, -e, 0, 0, 0}; };
  for (int k = 1; k <= 25; ++k) p.push_back({1, dt, at(5.0 * g * k / 25.0)});
  for (int k = 1; k <= 30; ++k) p.push_back({1, dt, at(5.0 * g - 10.0 * g * k / 30.0)});
  return p;
}

Path random_walk(double g, double dt, std::uint64_t seed) {  // multiaxial, volume included
  Path p;
  refdrv::Lcg rng(seed);
  Strain eps{}, dir{};
  for (int k = 0; k < 60; ++k) {
    if (k % 12 == 0)
      for (auto& d : dir) d = 0.35 * g * rng.symmetric();
    if (k % 12 == 6)
      for (auto& d : dir) d = -d;
    for (int i = 0; i < 6; ++i) eps[i] += dir[i] * (1.0 + 0.2 * rng.symmetric());
    p.push_back({1, dt, eps});
  }
  return p;
}

Path stage_switch(double g, double dt) {  // elastic beyond the strength, switch at rest, back and forth
  Path p;
  for (int k = 1; k <= 4; ++k) p.push_back({0, dt, {0, 0, -0.5 * g * k / 4.0, 0, 0, 0}});
  for (int k = 1; k <= 4; ++k) p.push_back({0, dt, {0, 0, -0.5 * g, 0, 0, 1.5 * g * k / 4.0}});
  for (int k = 1; k <= 3; ++k) p.push_back({1, dt, {0, 0, -0.5 * g, 0, 0, 1.5 * g}});  // no increment
  for (int k = 1; k <= 24; ++k)
    p.push_back({1, dt, {0, 0, -0.5 * g, 0, 0, 1.5 * g + 1.5 * g * std::sin(2 * pi * k / 24.0)}});
  for (int k = 1; k <= 8; ++k)
    p.push_back({0, dt, {0.1 * g * k / 8.0, 0, -0.5 * g, 0, 0, 1.5 * g - 0.5 * g * k / 8.0}});
  for (int k = 1; k <= 16; ++k)
    p.push_back({1, dt, {0.1 * g, 0, -0.5 * g, 0, 0, g + 2.0 * g * std::sin(2 * pi * k / 16.0)}});
  return p;
}

Path isotropic(double g, double dt) {  // isotropic compression from rest, shear, isotropic again
  Path p;
  for (int k = 1; k <= 8; ++k) p.push_back({1, dt, {-0.2 * g * k, -0.2 * g * k, -0.2 * g * k, 0, 0, 0}});
  const double e = -1.6 * g;
  for (int k = 1; k <= 8; ++k) p.push_back({1, dt, {e, e, e, 0, 0, 0.25 * g * k}});
  for (int k = 1; k <= 8; ++k) {
    const double ek = e - 0.2 * g * k;
    p.push_back({1, dt, {ek, ek, ek, 0, 0, 2.0 * g}});
  }
  return p;
}

// Steps whose deviatoric strain increment is below OpenSees' `small` (1e-10) while the volume
// changes; every 7th step's discarded trial (three times the increment) is above it.
Path tiny_increments(double g, double dt) {
  Path p;
  for (int k = 1; k <= 8; ++k) p.push_back({1, dt, {0, 0, 0, 0, 0, 1.5 * g * k / 8.0}});
  Strain eps = p.back().eps;
  for (int k = 1; k <= 14; ++k) {
    for (int i = 0; i < 3; ++i) eps[i] -= 0.05 * g;
    eps[5] += 6e-11;  // strain-like norm 4.2e-11; three times it: 1.27e-10
    p.push_back({1, dt, eps});
  }
  return p;
}

Path viscous(double g, double dt) {  // visco-elastic stage, then the elastoplastic one, some static steps
  Path p;
  for (int k = 1; k <= 8; ++k) p.push_back({2, dt, {0, 0, -0.5 * g * k / 8.0, 0, 0, 0.5 * g * k / 8.0}});
  for (int k = 1; k <= 32; ++k) {
    const double d = (k % 11 == 5) ? 0.0 : dt;  // a few steps with ops_Dt = 0
    p.push_back({1, d, {0, 0, -0.5 * g, 0, 0, 0.5 * g + 2.0 * g * std::sin(2 * pi * k / 16.0)}});
  }
  return p;
}

Path large_steps(double g, double dt) {  // reversals in few large steps
  Path p;
  const double gam[10] = {20, -20, 20, 0, -40, 40, 5, -5, 60, 0};
  for (int k = 0; k < 10; ++k) p.push_back({1, dt, {0.3 * gam[k] * g, 0, -0.3 * gam[k] * g, gam[k] * g, 0, 0}});
  return p;
}

std::vector<std::string> columns() {
  std::vector<std::string> cols = {"step", "stage", "dt", "pre"};
  for (int i = 0; i < 6; ++i) cols.push_back("psig" + std::to_string(i));
  for (int i = 0; i < 6; ++i) cols.push_back("eps" + std::to_string(i));
  for (int i = 0; i < 6; ++i) cols.push_back("sig" + std::to_string(i));
  cols.push_back("kappa");
  cols.push_back("psi");
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) cols.push_back("D" + std::to_string(i) + std::to_string(j));
  return cols;
}

void drive(const Set& s, const Path& path, const std::string& file, const std::string& pname) {
  char params[512];
  std::snprintf(params, sizeof(params),
                "params G %.17g K %.17g su %.17g rho %.17g h %.17g m %.17g h0 %.17g chi %.17g beta %.17g", s.G,
                s.K, s.su, s.rho, s.h, s.m, s.h0, s.chi, s.beta);
  refdrv::Writer out(file,
                     {"material J2CyclicBoundingSurface ThreeDimensional", params, "case " + s.name, "path " + pname,
                      "discarded every 7th step: the trial prev + 3 (eps - prev), then revertToLastCommit"},
                     columns());
  Probe mat(s);
  Vector strain(6);
  Strain prev{};
  int stage = path.front().stage;
  set_stage(mat, stage);
  for (std::size_t k = 0; k < path.size(); ++k) {
    const Step& st = path[k];
    if (st.stage != stage) {
      set_stage(mat, st.stage);
      stage = st.stage;
    }
    ops_Dt = st.dt;
    const bool pre = k % 7 == 6;
    std::array<double, 6> psig{};
    if (pre) {  // a trial that is thrown away
      for (int i = 0; i < 6; ++i) strain(i) = prev[i] + 3.0 * (st.eps[i] - prev[i]);
      mat.setTrialStrain(strain);
      const Vector& ps = mat.getStress();
      for (int i = 0; i < 6; ++i) psig[i] = ps(i);
      mat.getTangent();
      mat.revertToLastCommit();
    }
    for (int i = 0; i < 6; ++i) strain(i) = st.eps[i];
    mat.setTrialStrain(strain);
    const Vector& sig = mat.getStress();
    std::vector<double> row = {static_cast<double>(k), static_cast<double>(stage), st.dt, pre ? 1.0 : 0.0};
    for (double v : psig) row.push_back(v);
    for (double v : st.eps) row.push_back(v);
    for (int i = 0; i < 6; ++i) row.push_back(sig(i));
    row.push_back(mat.kappa());
    row.push_back(mat.psi());
    const Matrix& D = mat.getTangent();
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) row.push_back(D(i, j));
    out.row(row);
    mat.commitState();
    prev = st.eps;
  }
  ops_Dt = 0.0;
}

// The uninitialized m_psi_np1: the material an element gets is built in heap memory that
// held something else. A material in the elastic stage commits m_psi_np1 as it found it,
// and the first elastoplastic step starts from it. Here the same object is built in two
// buffers filled with different bytes; everything else is the same.
void psi_demonstration(const Set& s) {
  std::printf("# m_psi_np1 left uninitialized by J2CyclicBoundingSurface's constructor (set %s)\n",
              s.name.c_str());
  for (int fill : {-1, 0x00, 0x41, 0xC1}) {  // -1: m_psi_np1 = m_psi_n (Probe), as the reference data
    alignas(Probe) unsigned char buf[sizeof(Probe)];
    std::memset(buf, fill < 0 ? 0 : fill, sizeof(buf));
    J2CyclicBoundingSurface3D* mat =
        fill < 0 ? new (buf) Probe(s)
                 : new (buf) J2CyclicBoundingSurface3D(1, s.G, s.K, s.su, s.rho, s.h, s.m, s.h0, s.chi, s.beta);
    ops_Dt = 0.0;
    const double g = s.gr();
    Vector strain(6);
    set_stage(*mat, 0);
    for (int k = 1; k <= 4; ++k) {  // elastic consolidation
      strain(2) = -0.5 * g * k / 4.0;
      mat->setTrialStrain(strain);
      mat->commitState();
    }
    set_stage(*mat, 1);
    mat->setTrialStrain(strain);  // the switch, at rest
    const double D00 = mat->getTangent()(0, 0);
    mat->commitState();
    strain(5) = 0.5 * g;  // shear
    mat->setTrialStrain(strain);
    const double tau = mat->getStress()(5);
    mat->commitState();
    if (fill < 0)
      std::printf("psi initialized: ");
    else
      std::printf("fill 0x%02X:      ", fill);
    std::printf("tangent D00 at the switch %.17g, shear stress after the first plastic step %.17g\n", D00, tau);
    mat->~J2CyclicBoundingSurface3D();
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: j2_cyclic_bounding_surface_material <out_dir>\n");
    return 1;
  }
  const std::string out = argv[1];
  auto bulk = [](double G, double nu) { return 2.0 * G * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu)); };
  // G K su rho h m h0 chi beta
  const double Gdoc = 20000.0 / (2.0 * 1.499);
  const std::vector<Set> sets = {
      // OpenSees' documentation example (kPa): E 20000, nu 0.499, R 100, h = G, m 1, h0 0.2, beta 0.5.
      {"opensees_doc", Gdoc, 20000.0 / (3.0 * (1.0 - 2.0 * 0.499)), std::sqrt(3.0 / 8.0) * 100.0, 1.7, Gdoc, 1.0,
       0.2, 0.0, 0.5},
      // Borja et al. (1999), Lotung (kPa): h = 1.2 G, m 0.7, H0 = 0.1 G, chi = 2 xi / omega with xi 1 %, omega 4.
      {"lotung", 40000.0, bulk(40000.0, 0.45), 40.0, 1.8, 48000.0, 0.7, 4000.0, 0.005, 0.5},
      // The Hercules/SCEC parameters (kPa): Gmax 80 MPa, nu 0.3, h = 0.25 Gmax, m 1.5, Su 150, implicit.
      {"hercules", 80000.0, bulk(80000.0, 0.3), 150.0, 2.0, 20000.0, 1.5, 0.0, 0.0, 1.0},
      // Femora's docstring example (kPa).
      {"femora", 12000.0, 30000.0, 15.0, 1.82, 20.0, 0.2, 0.5, 0.02, 0.5},
      // The Hercules set in Pa: the 2 x 2 solve's determinant test (1e-10, absolute) picks
      // the other branch more often.
      {"hercules_pa", 8.0e7, bulk(8.0e7, 0.3), 1.5e5, 2000.0, 2.0e7, 1.5, 0.0, 0.0, 1.0},
  };
  int files = 0;
  for (const auto& s : sets) {
    const double g = s.gr();
    std::vector<std::pair<std::string, Path>> paths = {
        {"monotonic_shear", monotonic_shear(g, 0.0)},
        {"cyclic_shear", cyclic_shear(g, 0.0)},
        {"random_walk", random_walk(g, 0.0, 20261223)},
    };
    if (s.name != "hercules_pa") {
      paths.push_back({"oedometric", oedometric(g, 0.0)});
      paths.push_back({"triaxial", triaxial(g, 0.0)});
      paths.push_back({"stage_switch", stage_switch(g, 0.0)});
      paths.push_back({"isotropic", isotropic(g, 0.0)});
      paths.push_back({"tiny_increments", tiny_increments(g, 0.0)});
      paths.push_back({"large_steps", large_steps(g, 0.0)});
    }
    if (s.chi > 0.0) paths.push_back({"viscous", viscous(g, 0.01)});
    for (const auto& [pname, path] : paths) {
      drive(s, path, out + "/J2CyclicBoundingSurface_" + s.name + "_" + pname + ".txt", pname);
      ++files;
    }
  }
  std::fprintf(stderr, "wrote %d files to %s\n", files, out.c_str());
  for (const auto& s : sets)
    if (s.name == "hercules" || s.name == "lotung") psi_demonstration(s);
  return 0;
}
