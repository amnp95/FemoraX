// Reference driver for DruckerPrager (3D): runs the OpenSees class along strain paths at the
// Gauss-point level (no domain) and records strain, stress and tangent at every step.
//
//   drucker_prager_material <out_dir>
//
// writes <out_dir>/DruckerPrager_<set>_<path>.txt (format: driver_common.hpp).
//
// The material is the copy an element gets: DruckerPrager3D with the prototype's arguments
// (DruckerPrager::getCopy("ThreeDimensional")), built here as a subclass so the driver can also
// record the committed hardening variables and the current moduli. Its stage is set as the
// `setParameter -val v ... materialState` command does: updateParameter(5, v), mElastFlag = v
// (0 elastic, 1 elastic with the moduli set from the mean stress, 2 elastoplastic, the
// constructor's). OpenSees' updateMaterialStage command has no effect on this material.
//
// Every step calls setTrialStrain, getStress and getTangent, then commitState; marked steps
// first try another trial strain (three times the increment) and discard it
// (revertToLastCommit), as Newton iterations do. The columns record the stage, the discarded
// trial (if any), the strain, the stress, the full tangent and, after the commit, the hardening
// variables alpha1, alpha2 and the moduli K, G, so a test can replay the same calls.
//
// Parameter sets (kN, m: stresses in kPa), the friction parameters from a Mohr-Coulomb fit in
// triaxial compression (rho = 2 sqrt(2) sin(phi) / (sqrt(3) (3 - sin(phi))), sigma_y =
// 6 c cos(phi) / (3 - sin(phi))):
//   sand:   phi 32, c 2, rho_bar 0.1 (non-associative), no hardening; the cutoff at the apex
//   clay:   rho 0 (von Mises, no cutoff), exponential and linear hardening, theta 0.5 (kinematic)
//   rock:   phi 40, c 50, associative, isotropic hardening (theta 1), cutoff softening delta2 500
//   mixed:  phi 35, c 5, rho_bar rho / 2, every hardening term, theta 0.3, delta2 100

#include "driver_common.hpp"

#include <DruckerPrager.h>
#include <DruckerPrager3D.h>
#include <Information.h>
#include <Matrix.h>
#include <Vector.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using Strain = std::array<double, 6>;  // OpenSees order 11 22 33 12 23 31 (engineering)

struct Step {
  int stage;
  Strain eps;
  int pre;  // -1: the default rule (every 7th step), 0: no discarded trial, 1: a discarded trial
};
using Path = std::vector<Step>;

const double pi = 3.14159265358979323846;

struct Set {
  std::string name;
  double K, G, sigma_y, rho, rho_bar, Kinf, Ko, delta1, delta2, H, theta, massDen, atm;
};

// The copy an element gets, with its protected state readable.
class Probe : public DruckerPrager3D {
 public:
  Probe(const Set& s)
      : DruckerPrager3D(1, s.K, s.G, s.sigma_y, s.rho, s.rho_bar, s.Kinf, s.Ko, s.delta1, s.delta2, s.H, s.theta,
                        s.massDen, s.atm) {}
  double alpha1() const { return mAlpha1_n; }
  double alpha2() const { return mAlpha2_n; }
  double K() const { return mK; }
  double G() const { return mG; }
};

// The strain scales of a set: the oedometric vertical strain for a vertical stress sv and the
// shear strain at which simple shear reaches the cone at that confinement.
struct Scales {
  double ev, gf, p0;
};
Scales scales(const Set& s, double sv) {
  const double ev = -sv / (s.K + 4.0 * s.G / 3.0);
  const double K0 = (s.K - 2.0 * s.G / 3.0) / (s.K + 4.0 * s.G / 3.0);
  const double p0 = sv * (1.0 + 2.0 * K0) / 3.0;
  // ||s|| at yield: root23 sigma_y + 3 rho p; simple shear: ||s|| = sqrt(2) tau
  const double tau = (std::sqrt(2.0 / 3.0) * s.sigma_y + 3.0 * s.rho * p0) / std::sqrt(2.0);
  return {ev, tau / s.G, p0};
}

void oedometric(Path& p, int stage, double ev, int n) {
  for (int k = 1; k <= n; ++k) p.push_back({stage, {0, 0, ev * k / n, 0, 0, 0}, -1});
}

Path triaxial(const Set& s) {  // isotropic consolidation, compression, unloading, extension
  const Scales c = scales(s, 100.0);
  const double eiso = -c.p0 / (3.0 * s.K);
  Path p;
  for (int k = 1; k <= 6; ++k) {
    const double e = eiso * k / 6.0;
    p.push_back({2, {e, e, e, 0, 0, 0}, -1});
  }
  const double ea = 3.0 * c.gf;
  auto at = [&](double t) {
    return Strain{eiso + 0.3 * t * ea, eiso + 0.3 * t * ea, eiso - t * ea, 0, 0, 0};
  };
  for (int k = 1; k <= 24; ++k) p.push_back({2, at(2.0 * k / 24.0), -1});        // compression
  for (int k = 1; k <= 12; ++k) p.push_back({2, at(2.0 - 3.0 * k / 12.0), -1});  // unload, extension
  for (int k = 1; k <= 12; ++k) p.push_back({2, at(-1.0 + 2.5 * k / 12.0), -1});  // reload
  return p;
}

Path monotonic_shear(const Set& s) {  // oedometric consolidation, then simple shear gamma31
  const Scales c = scales(s, 100.0);
  Path p;
  oedometric(p, 2, c.ev, 6);
  for (int k = 1; k <= 40; ++k) p.push_back({2, {0, 0, c.ev, 0, 0, 8.0 * c.gf * k / 40.0}, -1});
  return p;
}

Path cyclic_shear(const Set& s) {  // simple shear cycles of growing amplitude
  const Scales c = scales(s, 100.0);
  Path p;
  oedometric(p, 2, c.ev, 4);
  const int per = 16;
  const double amps[] = {0.5, 1.5, 4.0};
  for (double a : amps)
    for (int k = 1; k <= per; ++k)
      p.push_back({2, {0, 0, c.ev, 0, 0, a * c.gf * std::sin(2 * pi * k / per)}, -1});
  return p;
}

Path tension(const Set& s) {  // shear to yield, then extension through the apex and back
  const Scales c = scales(s, 30.0);
  Path p;
  oedometric(p, 2, c.ev, 4);
  const double g = 2.0 * c.gf;
  for (int k = 1; k <= 8; ++k) p.push_back({2, {0, 0, c.ev, 0, g * k / 8.0, 0}, -1});
  // volumetric extension (each normal strain) to a few times the consolidation strain
  const double et = -4.0 * c.ev;
  for (int k = 1; k <= 24; ++k) {
    const double e = et * k / 24.0;
    p.push_back({2, {e, e, c.ev + e, 0, g, 0}, -1});
  }
  for (int k = 1; k <= 12; ++k) {  // back into compression
    const double e = et * (1.0 - 1.5 * k / 12.0);
    p.push_back({2, {e, e, c.ev + e, 0, g * (1.0 - k / 12.0), 0}, -1});
  }
  return p;
}

Path random_walk(const Set& s) {  // every component, reversals, some volume change
  const Scales c = scales(s, 100.0);
  Path p;
  oedometric(p, 2, c.ev, 4);
  refdrv::Lcg rng(20261223);
  Strain eps = {0, 0, c.ev, 0, 0, 0}, dir{};
  for (int k = 0; k < 48; ++k) {
    if (k % 8 == 0)
      for (auto& d : dir) d = 0.4 * c.gf * rng.symmetric();
    if (k % 16 == 8)
      for (auto& d : dir) d = -d;
    for (int i = 0; i < 6; ++i) eps[i] += dir[i] * (1.0 + 0.2 * rng.symmetric()) * (i < 3 ? 0.5 : 1.0);
    p.push_back({2, eps, -1});
  }
  return p;
}

// Elastic consolidation (stage 0), the moduli set from the stress (stage 1: a step of further
// loading, two steps at rest, then elastic shear), then plastic cycles (stage 2). `pre_at_switch`
// puts a discarded trial on the first stage-1 step: OpenSees then takes the moduli from that
// trial's stress.
Path stage_switch(const Set& s, bool pre_at_switch) {
  const Scales c = scales(s, 100.0);
  Path p;
  oedometric(p, 0, c.ev, 6);
  const double ev1 = 1.2 * c.ev;  // the first stage-1 step loads a little further, then two steps at rest
  p.push_back({1, {0, 0, ev1, 0, 0, 0}, pre_at_switch ? 1 : 0});
  p.push_back({1, {0, 0, ev1, 0, 0, 0}, 0});
  p.push_back({1, {0, 0, ev1, 0, 0, 0}, 0});
  for (int k = 1; k <= 4; ++k) p.push_back({1, {0, 0, ev1, 0, 0, 0.5 * c.gf * k / 4.0}, -1});
  for (int k = 1; k <= 32; ++k)
    p.push_back({2, {0, 0, ev1, 0, 0, 0.5 * c.gf + 3.0 * c.gf * std::sin(2 * pi * k / 16.0)}, -1});
  return p;
}

// Plastic shear, then the moduli set again from the yielded state (stage 1), elastic (stage 0),
// plastic again.
Path stage_back_and_forth(const Set& s) {
  const Scales c = scales(s, 100.0);
  Path p;
  oedometric(p, 2, c.ev, 4);
  for (int k = 1; k <= 16; ++k) p.push_back({2, {0, 0, c.ev, 0, 0, 3.0 * c.gf * std::sin(2 * pi * k / 32.0)}, -1});
  for (int k = 1; k <= 8; ++k) p.push_back({1, {0, 0, c.ev, 0, 0, 3.0 * c.gf - 0.2 * c.gf * k}, k == 1 ? 0 : -1});
  for (int k = 1; k <= 6; ++k) p.push_back({0, {0, 0, c.ev, 0, 0, 1.4 * c.gf + 0.1 * c.gf * k}, -1});
  for (int k = 1; k <= 16; ++k)
    p.push_back({2, {0, 0, c.ev, 0, 0, 2.0 * c.gf + 3.0 * c.gf * std::sin(2 * pi * k / 16.0)}, -1});
  return p;
}

std::vector<std::string> columns() {
  std::vector<std::string> cols = {"step", "stage", "pre"};
  for (int i = 0; i < 6; ++i) cols.push_back("pre" + std::to_string(i));
  for (int i = 0; i < 6; ++i) cols.push_back("eps" + std::to_string(i));
  for (int i = 0; i < 6; ++i) cols.push_back("sig" + std::to_string(i));
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) cols.push_back("D" + std::to_string(i) + std::to_string(j));
  for (const char* c : {"alpha1", "alpha2", "K", "G"}) cols.push_back(c);
  return cols;
}

void run(const Set& s, const Path& path, const std::string& file, const std::string& pname) {
  Probe mat(s);
  char params[512];
  std::snprintf(params, sizeof(params),
                "params K %.17g G %.17g sigma_y %.17g rho %.17g rho_bar %.17g Kinf %.17g Ko %.17g delta1 %.17g "
                "delta2 %.17g H %.17g theta %.17g massDensity %.17g atm %.17g",
                s.K, s.G, s.sigma_y, s.rho, s.rho_bar, s.Kinf, s.Ko, s.delta1, s.delta2, s.H, s.theta, s.massDen,
                s.atm);
  refdrv::Writer out(file, {"material DruckerPrager ThreeDimensional", params, "set " + s.name, "path " + pname},
                     columns());
  Vector strain(6);
  Strain prev{};
  int stage = 2;  // the constructor's mElastFlag
  for (std::size_t k = 0; k < path.size(); ++k) {
    const Step& st = path[k];
    if (st.stage != stage) {
      Information info(static_cast<double>(st.stage));
      mat.updateParameter(5, info);
      stage = st.stage;
    }
    const bool pre = st.pre < 0 ? k % 7 == 6 : st.pre == 1;
    Strain pre_eps{};
    if (pre) {  // a trial that is thrown away
      for (int i = 0; i < 6; ++i) {
        pre_eps[i] = prev[i] + 3.0 * (st.eps[i] - prev[i]);
        strain(i) = pre_eps[i];
      }
      mat.setTrialStrain(strain);
      mat.getStress();
      mat.getTangent();
      mat.revertToLastCommit();
    }
    for (int i = 0; i < 6; ++i) strain(i) = st.eps[i];
    mat.setTrialStrain(strain);
    const Vector& sig = mat.getStress();
    std::vector<double> row = {static_cast<double>(k), static_cast<double>(stage), pre ? 1.0 : 0.0};
    for (double v : pre_eps) row.push_back(v);
    for (double v : st.eps) row.push_back(v);
    for (int i = 0; i < 6; ++i) row.push_back(sig(i));
    const Matrix& D = mat.getTangent();
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) row.push_back(D(i, j));
    mat.commitState();
    row.push_back(mat.alpha1());
    row.push_back(mat.alpha2());
    row.push_back(mat.K());
    row.push_back(mat.G());
    out.row(row);
    prev = st.eps;
  }
}

Set mohr_coulomb(const std::string& name, double K, double G, double phi_deg, double c, double rho_bar_factor,
                 double Kinf, double Ko, double delta1, double delta2, double H, double theta, double massDen) {
  const double sphi = std::sin(phi_deg * pi / 180.0), cphi = std::cos(phi_deg * pi / 180.0);
  const double rho = 2.0 * std::sqrt(2.0) * sphi / (std::sqrt(3.0) * (3.0 - sphi));
  const double sigma_y = 6.0 * c * cphi / (3.0 - sphi);
  return {name, K, G, sigma_y, rho, rho_bar_factor * rho, Kinf, Ko, delta1, delta2, H, theta, massDen, 101.0};
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: drucker_prager_material <out_dir>\n");
    return 1;
  }
  const std::string out = argv[1];
  Set sand = mohr_coulomb("sand", 1.0e5, 4.6e4, 32.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.9);
  sand.rho_bar = 0.1;
  const Set clay = {"clay", 2.0e5, 1.0e4, 60.0, 0.0, 0.0, 90.0, 60.0, 200.0, 0.0, 3000.0, 0.5, 1.8, 101.0};
  const Set rock = mohr_coulomb("rock", 5.0e5, 3.0e5, 40.0, 50.0, 1.0, 150.0, 100.0, 100.0, 500.0, 2.0e4, 1.0, 2.5);
  const Set mixed = mohr_coulomb("mixed", 1.5e5, 7.0e4, 35.0, 5.0, 0.5, 20.0, 10.0, 50.0, 100.0, 5000.0, 0.3, 2.0);
  int files = 0;
  for (const Set& s : {sand, clay, rock, mixed}) {
    std::vector<std::pair<std::string, Path>> paths = {
        {"triaxial", triaxial(s)},           {"monotonic_shear", monotonic_shear(s)},
        {"cyclic_shear", cyclic_shear(s)},   {"tension", tension(s)},
        {"random_walk", random_walk(s)},     {"stage_switch", stage_switch(s, false)},
        {"stage_back_and_forth", stage_back_and_forth(s)},
    };
    if (s.name == "sand" || s.name == "mixed") paths.push_back({"stage_switch_pre", stage_switch(s, true)});
    for (const auto& [pname, path] : paths) {
      run(s, path, out + "/DruckerPrager_" + s.name + "_" + pname + ".txt", pname);
      ++files;
    }
  }
  std::printf("wrote %d files to %s\n", files, out.c_str());
  return 0;
}
