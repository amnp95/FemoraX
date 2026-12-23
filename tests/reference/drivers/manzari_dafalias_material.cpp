// Reference driver for ManzariDafalias (3D): runs the OpenSees class along strain paths at the
// Gauss-point level (no domain) and records strain, stress, tangent, back-stress ratio and fabric
// at every step.
//
//   manzari_dafalias_material <out_dir>
//
// writes <out_dir>/ManzariDafalias_<case>_<path>.txt (format: driver_common.hpp).
//
// The material is made as OpenSees' nDMaterial command makes it (the base class ManzariDafalias
// with the class tag ND_TAG_ManzariDafalias and the Tcl defaults IntScheme 1, TanType 0,
// JacoType 1, TolF = TolR = 1e-7), and each path runs on the copy an element asks for
// (getCopy("ThreeDimensional"): a ManzariDafalias3D).
//
// The stage: OpenSees keeps it in one static member (mElastFlag) for every ManzariDafalias
// material, 1 (elastoplastic) by default. Before each path the driver sets it to the path's
// first stage through a separate dummy material (updateParameter on the dummy sets the static
// flag without touching the path's material, and so without running Elastic2Plastic on it:
// the state a new material has in a model whose materials start in that stage). Stage changes
// inside a path go through the path's own material (updateParameter "updateMaterialStage", what
// OpenSees' updateMaterialStage command calls; stage 1 runs Elastic2Plastic on it).
//
// Every step calls setTrialStrain, getStress, getTangent, then commitState; every 7th step
// first tries another trial strain (three times the increment) and discards it
// (revertToLastCommit), as Newton iterations do. TanType 0 returns the elastic stiffness
// GetStiffness(K, G); the driver checks that structure exactly (a = K + 4G/3 on the normal
// diagonal, b = K - 2G/3 off it, G on the shear diagonal, zeros elsewhere) and records a, b, G.

#include "driver_common.hpp"

#include <Information.h>
#include <ManzariDafalias.h>
#include <ManzariDafalias3D.h>
#include <Matrix.h>
#include <NDMaterial.h>
#include <Vector.h>
#include <classTags.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

using Strain = std::array<double, 6>;  // OpenSees order 11 22 33 12 23 31 (engineering)

struct Step {
  int stage;
  Strain eps;
};
struct Path {
  int first_stage;  // the static flag before the material is made
  std::vector<Step> steps;
};

const double pi = 3.14159265358979323846;

struct Sand {
  std::string name;
  double G0, nu, e_init, Mc, c, lambda_c, e0, ksi, P_atm, m, h0, ch, nb, A0, nd, z_max, cz, rho;
  int scheme = 1, tan = 0, jaco = 1;
  double TolF = 1.0e-7, TolR = 1.0e-7;
  // The elastic stage's moduli (GetElasticModuli with mElastFlag 0).
  double G_el() const { return G0 * P_atm * std::pow(2.97 - e_init, 2) / (1 + e_init); }
  double K_el() const { return 2.0 / 3.0 * (1 + nu) / (1 - 2 * nu) * G_el(); }
};

// Isotropic consolidation in stage `stage` to the volumetric strain ev (< 0), in n steps.
void iso(std::vector<Step>& s, int stage, double ev, int n = 10) {
  for (int k = 1; k <= n; ++k) {
    const double e = ev / 3.0 * k / n;
    s.push_back({stage, {e, e, e, 0, 0, 0}});
  }
}
Strain at(const std::vector<Step>& s) { return s.empty() ? Strain{} : s.back().eps; }

// Strain of the elastic stage for an isotropic pressure p0.
double ev_of(const Sand& m, double p0) { return -p0 / m.K_el(); }

Path undrained_triaxial(const Sand& m, double p0, double eaxial, int n) {  // isochoric, ezz to eaxial
  Path P{0, {}};
  iso(P.steps, 0, ev_of(m, p0));
  const Strain e0 = at(P.steps);
  for (int k = 1; k <= n; ++k) {
    const double a = eaxial * k / n;
    Strain e = e0;
    e[0] += -0.5 * a;
    e[1] += -0.5 * a;
    e[2] += a;
    P.steps.push_back({1, e});
  }
  return P;
}

Path cyclic_shear(const Sand& m, double p0, const std::vector<double>& amps, int per_cycle) {  // isochoric gamma31
  Path P{0, {}};
  iso(P.steps, 0, ev_of(m, p0));
  const Strain e0 = at(P.steps);
  int k = 0;
  for (double amp : amps)
    for (int j = 1; j <= per_cycle; ++j) {
      Strain e = e0;
      e[5] = amp * std::sin(2 * pi * j / per_cycle);
      e[3] = 0.25 * amp * std::sin(2 * pi * j / per_cycle + 0.7);  // a second shear component
      ++k;
      P.steps.push_back({1, e});
    }
  return P;
}

Path random_walk(const Sand& m, double p0, int n, unsigned seed) {  // all six components, reversals
  Path P{0, {}};
  iso(P.steps, 0, ev_of(m, p0));
  refdrv::Lcg rng(seed);
  Strain eps = at(P.steps), dir{};
  for (int k = 0; k < n; ++k) {
    if (k % 12 == 0)
      for (auto& d : dir) d = 1.5e-4 * rng.symmetric();
    if (k % 24 == 12)
      for (auto& d : dir) d = -d;
    const double tr = (dir[0] + dir[1] + dir[2]) / 3.0;
    for (int i = 0; i < 3; ++i) eps[i] += (dir[i] - 0.8 * tr) * (1.0 + 0.1 * rng.symmetric());
    for (int i = 3; i < 6; ++i) eps[i] += dir[i] * (1.0 + 0.1 * rng.symmetric());
    P.steps.push_back({1, eps});
  }
  return P;
}

// The random walk of test_manzari_dafalias.cpp (its 64-bit generator, no jitter), consolidated
// to p0 in 10 elastic steps as there.
Path walk_of_the_unit_test(const Sand& m, double p0, int n, unsigned long long seed, double size) {
  Path P{0, {}};
  const double ev = ev_of(m, p0);
  Strain eps{}, dir{};
  for (int k = 1; k <= 10; ++k) {
    for (int i = 0; i < 3; ++i) eps[i] = ev / 3 * k / 10;
    P.steps.push_back({0, eps});
  }
  unsigned long long st = seed;
  auto rnd = [&] {
    st = st * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<double>(st >> 11) * (2.0 / 9007199254740992.0) - 1.0;
  };
  for (int k = 0; k < n; ++k) {
    if (k % 12 == 0)
      for (auto& d : dir) d = size * rnd();
    if (k % 24 == 12)
      for (auto& d : dir) d = -d;
    const double tr = (dir[0] + dir[1] + dir[2]) / 3;
    for (int i = 0; i < 3; ++i) eps[i] += dir[i] - 0.8 * tr;
    for (int i = 3; i < 6; ++i) eps[i] += dir[i];
    P.steps.push_back({1, eps});
  }
  return P;
}

Path stage_switch_sheared(const Sand& m, double p0, double gamma) {  // elastic shear, then plastic
  Path P{0, {}};
  iso(P.steps, 0, ev_of(m, p0));
  const Strain e0 = at(P.steps);
  for (int k = 1; k <= 8; ++k) {
    Strain e = e0;
    e[5] = gamma * k / 8;
    P.steps.push_back({0, e});
  }
  for (int k = 1; k <= 60; ++k) {
    Strain e = e0;
    e[5] = gamma + 0.6 * gamma * std::sin(2 * pi * k / 30.0);
    P.steps.push_back({1, e});
  }
  return P;
}

Path drained_like(const Sand& m, double p0, double eaxial, double lateral, int n) {  // volume changes
  Path P{0, {}};
  iso(P.steps, 0, ev_of(m, p0));
  const Strain e0 = at(P.steps);
  for (int k = 1; k <= n; ++k) {
    const double t = static_cast<double>(k) / n;
    const double a = eaxial * (t < 0.8 ? t / 0.8 : 1.0 - 1.5 * (t - 0.8));  // load, then unload
    Strain e = e0;
    e[0] += -lateral * a;
    e[1] += -lateral * a;
    e[2] += a;
    P.steps.push_back({1, e});
  }
  return P;
}

Path oedometer(const Sand& m, double p0) {  // plastic-stage oedometric loading, unloading, reloading
  Path P{0, {}};
  iso(P.steps, 0, ev_of(m, p0));
  const Strain e0 = at(P.steps);
  const double amax = -8e-3;
  for (int k = 1; k <= 70; ++k) {
    const double t = k / 70.0;
    const double a = t < 0.4   ? amax * t / 0.4
                     : t < 0.7 ? amax * (1.0 - 2.5 * (t - 0.4))
                               : amax * (0.25 + 2.5 * (t - 0.7));
    Strain e = e0;
    e[2] += a;
    P.steps.push_back({1, e});
  }
  return P;
}

Path plastic_from_zero(const Sand& m, double p0) {  // stage 1 from the start: no Elastic2Plastic
  Path P{1, {}};
  iso(P.steps, 1, 1.4 * ev_of(m, p0), 20);
  const Strain e0 = at(P.steps);
  for (int k = 1; k <= 60; ++k) {
    Strain e = e0;
    e[5] = 4e-3 * std::sin(2 * pi * k / 30.0) * k / 60.0;
    e[2] += -1e-3 * k / 60.0;
    P.steps.push_back({1, e});
  }
  return P;
}

Path e2p_low_p(const Sand& m) {  // the switch at a pressure below Pmin: stress reset to Pmin
  Path P{0, {}};
  for (int k = 1; k <= 3; ++k) P.steps.push_back({0, {1e-7 * k, 0, 0, 0, 0, 2e-7 * k}});
  const Strain e0 = at(P.steps);
  const double ev = ev_of(m, 80.0);
  for (int k = 1; k <= 40; ++k) {
    Strain e = e0;
    const double t = std::min(1.0, k / 20.0);
    for (int i = 0; i < 3; ++i) e[i] += ev / 3.0 * t;
    e[5] += k > 20 ? 2e-3 * std::sin(2 * pi * (k - 20) / 20.0) : 0.0;
    P.steps.push_back({1, e});
  }
  return P;
}

Path stage_back_and_forth(const Sand& m, double p0) {  // plastic, elastic again, plastic again
  Path P{0, {}};
  iso(P.steps, 0, ev_of(m, p0));
  const Strain e0 = at(P.steps);
  auto add = [&](int stage, double base, double amp, int n) {
    for (int k = 1; k <= n; ++k) {
      Strain e = e0;
      e[5] = base + amp * std::sin(2 * pi * k / n);
      P.steps.push_back({stage, e});
    }
  };
  add(1, 0.0, 2e-3, 30);
  add(0, 0.0, 1e-3, 15);
  add(1, 0.0, 3e-3, 30);
  return P;
}

std::vector<std::string> columns() {
  std::vector<std::string> cols = {"step", "stage", "pre"};
  for (int i = 0; i < 6; ++i) cols.push_back("pre" + std::to_string(i));
  for (int i = 0; i < 6; ++i) cols.push_back("eps" + std::to_string(i));
  for (int i = 0; i < 6; ++i) cols.push_back("sig" + std::to_string(i));
  cols.push_back("Da");  // D(i,i), i < 3
  cols.push_back("Db");  // D(i,j), i != j < 3
  cols.push_back("Dg");  // D(i,i), i >= 3
  for (int i = 0; i < 6; ++i) cols.push_back("alpha" + std::to_string(i));
  for (int i = 0; i < 6; ++i) cols.push_back("fabric" + std::to_string(i));
  return cols;
}

ManzariDafalias* make(const Sand& s) {
  return new ManzariDafalias(1, ND_TAG_ManzariDafalias, s.G0, s.nu, s.e_init, s.Mc, s.c, s.lambda_c, s.e0, s.ksi,
                             s.P_atm, s.m, s.h0, s.ch, s.nb, s.A0, s.nd, s.z_max, s.cz, s.rho, s.scheme, s.tan, s.jaco,
                             s.TolF, s.TolR);
}

// Sets OpenSees' static stage flag (mElastFlag) through a dummy material.
void set_static_stage(const Sand& s, int stage) {
  std::unique_ptr<ManzariDafalias> dummy(make(s));
  Information info(stage);
  dummy->updateParameter(1, info);
}

// TanType 0: the tangent must be GetStiffness(K, G) exactly.
void check_elastic_tangent(const Matrix& D, double& a, double& b, double& g) {
  a = D(0, 0);
  b = D(0, 1);
  g = D(3, 3);
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) {
      const double want = i < 3 && j < 3 ? (i == j ? a : b) : (i == j ? g : 0.0);
      if (D(i, j) != want) {
        std::fprintf(stderr, "tangent is not GetStiffness(K, G) at (%d, %d)\n", i, j);
        std::exit(2);
      }
    }
}

void run(const Sand& s, const Path& path, const std::string& file, const std::string& pname) {
  set_static_stage(s, path.first_stage);
  std::unique_ptr<ManzariDafalias> proto(make(s));
  std::unique_ptr<NDMaterial> copy(proto->getCopy("ThreeDimensional"));
  auto* mat = dynamic_cast<ManzariDafalias*>(copy.get());
  if (mat == nullptr || std::string(copy->getType()) != "ThreeDimensional") {
    std::fprintf(stderr, "getCopy did not give a ManzariDafalias3D\n");
    std::exit(2);
  }

  char params[1024];
  std::snprintf(params, sizeof(params),
                "params G0 %.17g nu %.17g e_init %.17g Mc %.17g c %.17g lambda_c %.17g e0 %.17g ksi %.17g "
                "P_atm %.17g m %.17g h0 %.17g Ch %.17g nb %.17g A0 %.17g nd %.17g z_max %.17g cz %.17g Rho %.17g "
                "IntScheme %d TanType %d JacoType %d TolF %.17g TolR %.17g first_stage %d",
                s.G0, s.nu, s.e_init, s.Mc, s.c, s.lambda_c, s.e0, s.ksi, s.P_atm, s.m, s.h0, s.ch, s.nb, s.A0, s.nd,
                s.z_max, s.cz, s.rho, s.scheme, s.tan, s.jaco, s.TolF, s.TolR, path.first_stage);
  refdrv::Writer out(file, {"material ManzariDafalias ThreeDimensional", params, "case " + s.name, "path " + pname},
                     columns());

  Vector strain(6);
  Strain prev{};
  int stage = path.first_stage;
  for (std::size_t k = 0; k < path.steps.size(); ++k) {
    const Step& st = path.steps[k];
    if (st.stage != stage) {
      Information info(st.stage);
      mat->updateParameter(1, info);
      stage = st.stage;
    }
    const bool pre = k % 7 == 6;
    Strain pre_eps{};
    if (pre) {  // a trial that is thrown away
      for (int i = 0; i < 6; ++i) {
        pre_eps[i] = prev[i] + 3.0 * (st.eps[i] - prev[i]);
        strain(i) = pre_eps[i];
      }
      mat->setTrialStrain(strain);
      mat->getStress();
      mat->getTangent();
      mat->revertToLastCommit();
    }
    for (int i = 0; i < 6; ++i) strain(i) = st.eps[i];
    mat->setTrialStrain(strain);
    const Vector& sig = mat->getStress();
    std::vector<double> row = {static_cast<double>(k), static_cast<double>(stage), pre ? 1.0 : 0.0};
    for (double v : pre_eps) row.push_back(v);
    for (double v : st.eps) row.push_back(v);
    for (int i = 0; i < 6; ++i) row.push_back(sig(i));
    double a, b, g;
    check_elastic_tangent(mat->getTangent(), a, b, g);
    row.push_back(a);
    row.push_back(b);
    row.push_back(g);
    const Vector alpha = mat->getAlpha(), fabric = mat->getFabric();
    for (int i = 0; i < 6; ++i) row.push_back(alpha(i));
    for (int i = 0; i < 6; ++i) row.push_back(fabric(i));
    out.row(row);
    mat->commitState();
    prev = st.eps;
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: manzari_dafalias_material <out_dir>\n");
    return 1;
  }
  const std::string out = argv[1];
  // Toyoura sand, Dafalias & Manzari (2004), Table 1 (kPa, Mg/m^3): dense (e 0.735) and loose
  // (e 0.93: above the critical state line at 100 kPa, contractive) states.
  Sand toyoura{"toyoura_dense", 125.0, 0.05, 0.735, 1.25, 0.712, 0.019, 0.934, 0.7, 100.0, 0.01, 7.05, 0.968, 1.1,
               0.704, 3.5, 4.0, 600.0, 1.95};
  Sand loose = toyoura;
  loose.name = "toyoura_loose";
  loose.e_init = 0.93;
  loose.rho = 1.85;
  // OpenSees' example (e_init 0.8, rho 1.42) in Pa: P_atm 101325 (the same sand; OpenSees' absolute
  // constants act otherwise, see docs/deviations.md).
  Sand pascal = toyoura;
  pascal.name = "toyoura_medium_Pa";
  pascal.e_init = 0.8;
  pascal.P_atm = 101325.0;
  pascal.rho = 1420.0;
  // The same sand in MPa (P_atm 0.1): stresses below 0.5 in norm (ModifiedEuler's absolute
  // error measure) and OpenSees' kPa constants of the low-p dilatancy limit.
  Sand mpa = toyoura;
  mpa.name = "toyoura_medium_MPa";
  mpa.e_init = 0.8;
  mpa.P_atm = 0.1;
  // Another sand: weaker bounding and dilatancy surfaces' dependence on psi, stronger fabric.
  Sand variant{"variant_sand", 110.0, 0.1, 0.75, 1.3, 0.75, 0.05, 0.86, 0.6, 101.3, 0.02, 5.0, 1.0, 2.0,
               0.6, 1.5, 6.0, 1000.0, 2.0};

  int files = 0;
  auto emit = [&](const Sand& s, const std::string& pname, const Path& p) {
    run(s, p, out + "/ManzariDafalias_" + s.name + "_" + pname + ".txt", pname);
    ++files;
  };
  for (const Sand* s : {&toyoura, &loose, &pascal, &mpa, &variant}) {
    const double p0 = 100.0 * s->P_atm / 100.0;  // 100 kPa
    emit(*s, "undrained_tc", undrained_triaxial(*s, p0, -0.05, 100));
    emit(*s, "cyclic_shear", cyclic_shear(*s, p0, {5e-4, 1e-3, 2e-3, 4e-3}, 24));
    emit(*s, "random_walk", random_walk(*s, p0, 100, 20261223u));
    emit(*s, "stage_switch_sheared", stage_switch_sheared(*s, p0, 1.5e-3));
  }
  const double p0 = 100.0;
  emit(toyoura, "undrained_te", undrained_triaxial(toyoura, p0, 0.03, 80));
  emit(toyoura, "drained_like", drained_like(toyoura, p0, -0.04, 0.35, 100));
  emit(loose, "drained_like", drained_like(loose, p0, -0.04, 0.35, 100));
  emit(toyoura, "oedometer", oedometer(toyoura, p0));
  emit(toyoura, "plastic_from_zero", plastic_from_zero(toyoura, p0));
  emit(toyoura, "e2p_above_Mc", stage_switch_sheared(toyoura, 50.0, 1.2e-2));
  emit(toyoura, "e2p_low_p", e2p_low_p(toyoura));
  emit(toyoura, "stage_back_and_forth", stage_back_and_forth(toyoura, p0));
  emit(loose, "cyclic_large_steps", cyclic_shear(loose, p0, {3e-3, 6e-3}, 8));
  emit(variant, "undrained_te", undrained_triaxial(variant, p0, 0.03, 80));
  // Cyclic liquefaction: the loose sand sheared until p' is nearly zero.
  emit(loose, "liquefaction", cyclic_shear(loose, p0, {2e-3, 4e-3, 8e-3, 8e-3, 8e-3, 1.2e-2}, 24));
  emit(mpa, "liquefaction", cyclic_shear(mpa, 0.1, {2e-3, 4e-3, 8e-3, 8e-3, 8e-3, 1.2e-2}, 24));
  // Loose sand driven to p' near 1 kPa by a walk with reversals: at step 106 a sub-step with a
  // negative plastic multiplier moves alpha by a stress ratio without Presidual (|alpha| from
  // 1.1 to 19.5) and the stress leaves the yield surface for good (docs/deviations.md draft).
  emit(loose, "walk_to_zero_p", walk_of_the_unit_test(loose, p0, 200, 2ull, 3e-4));
  std::printf("wrote %d files to %s\n", files, out.c_str());
  return 0;
}
