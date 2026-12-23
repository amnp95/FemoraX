// Reference driver for PressureDependMultiYield03 (3D): runs the OpenSees class along strain
// paths at the Gauss-point level (no domain) and records strain, stress and tangent at every
// step, as soil_material.cpp does for PressureDependMultiYield.
//
//   pdmy03_material <out_dir>
//
// writes <out_dir>/PressureDependMultiYield03_<case>_<path>.txt (format: driver_common.hpp).
//
// Each path starts in the elastic stage (stage 0) with an oedometric consolidation to a
// vertical stress (isotropic in isotropic_switch), optionally an elastic static shear, then
// switches to the plastic stage (updateParameter 1, what OpenSees' updateMaterialStage
// command calls) and follows its strain history. Every step calls setTrialStrain, getStress
// and getTangent, then commitState. With "pre_every k" (k > 0) every k-th step first tries
// another trial strain (the increment times "pre_factor": 3, an overshoot, or -2, a
// reversal), calls getStress and getTangent and discards it (revertToLastCommit), as Newton
// iterations do; k = 0 has no discarded trials.
// The columns record the stage, the discarded trial (if any), the strain, the stress and the
// full tangent, so a test can replay the same calls.
//
// Parameter sets: four sands in kPa, t/m^3 (loose, medium, dense, and a user G/Gmax
// backbone), one per mType (0 triaxial compression, 1 triaxial extension, 2 direct shear),
// with the liquefaction parameters on (liquefac1 = 1, with and without the PPZ translation
// liquefac2) and off (liquefac1 = 0). Their magnitudes follow the ranges of Khosravifar,
// Elgamal, Lu and Li (2018) for the contraction (ca..ce) and dilation (da..dc) parameters;
// they are chosen to exercise every term, not as a calibration.
//
// OpenSees keeps one static pAtm, the last constructed PressureDependMultiYield03's: each run
// constructs its material right before it, so every run uses its own pa.

#include "driver_common.hpp"

#include <Information.h>
#include <Matrix.h>
#include <NDMaterial.h>
#include <PressureDependMultiYield03.h>
#include <Vector.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

using Strain = std::array<double, 6>;  // OpenSees order 11 22 33 12 23 31 (engineering)

struct Step {
  int stage;
  Strain eps;
};
using Path = std::vector<Step>;

const double pi = 3.14159265358979323846;

// Oedometric consolidation (eps33 only) to eps_v in n steps, stage 0.
void consolidate(Path& p, double eps_v, int n = 5) {
  for (int k = 1; k <= n; ++k) p.push_back({0, {0, 0, eps_v * k / n, 0, 0, 0}});
}

// Constant-volume simple shear gamma31 to 3 %.
Path monotonic_shear(double ev) {
  Path p;
  consolidate(p, ev);
  for (int k = 1; k <= 50; ++k) p.push_back({1, {0, 0, ev, 0, 0, 0.03 * k / 50.0}});
  return p;
}

// Constant-volume cyclic simple shear, the amplitude doubling every cycle (0.05 % to 0.4 %).
Path cyclic_growing(double ev) {
  Path p;
  consolidate(p, ev);
  const int per_cycle = 16;
  for (int c = 0; c < 4; ++c) {
    const double amp = 5e-4 * std::pow(2.0, c);
    for (int k = 1; k <= per_cycle; ++k)
      p.push_back({1, {0, 0, ev, 0, 0, amp * std::sin(2 * pi * k / per_cycle)}});
  }
  return p;
}

// Drained-like triaxial compression (the lateral strains expand by a quarter of the axial
// shortening), unloading to half the axial strain, then oedometric reloading past it.
Path triaxial(double ev) {
  Path p;
  consolidate(p, ev);
  const double ea = -0.02;  // total axial strain increment of the compression
  for (int k = 1; k <= 30; ++k) {
    const double d = ea * k / 30.0;
    p.push_back({1, {-0.25 * d, -0.25 * d, ev + d, 0, 0, 0}});
  }
  for (int k = 1; k <= 15; ++k) {
    const double d = ea * (1.0 - 0.5 * k / 15.0);
    p.push_back({1, {-0.25 * d, -0.25 * d, ev + d, 0, 0, 0}});
  }
  const double d0 = 0.5 * ea;
  for (int k = 1; k <= 15; ++k) {
    const double d = d0 + 1.5 * ea * k / 15.0;
    p.push_back({1, {-0.25 * d0, -0.25 * d0, ev + d, 0, 0, 0}});
  }
  return p;
}

// Multiaxial random walk with volume changes and reversals, 50 steps.
Path random_walk(double ev, std::uint64_t seed) {
  Path p;
  consolidate(p, ev);
  refdrv::Lcg rng(seed);
  Strain eps = {0, 0, ev, 0, 0, 0}, dir{};
  for (int k = 0; k < 50; ++k) {
    if (k % 10 == 0)
      for (auto& d : dir) d = 4e-4 * rng.symmetric();
    if (k % 20 == 10)
      for (auto& d : dir) d = -d;
    for (int i = 0; i < 6; ++i) eps[i] += dir[i] * (1.0 + 0.2 * rng.symmetric());
    if (eps[0] + eps[1] + eps[2] > 0.5 * ev) eps[2] += 2e-4;  // keep it compressed
    p.push_back({1, eps});
  }
  return p;
}

// Isotropic consolidation (stage 0), the switch, then shear that starts inside the first
// yield surface (the elastic path of the plastic stage) and goes on into yielding and back.
Path isotropic_switch(double evol) {
  Path p;
  for (int k = 1; k <= 5; ++k) {
    const double e = evol / 3.0 * k / 5.0;
    p.push_back({0, {e, e, e, 0, 0, 0}});
  }
  const double e = evol / 3.0;
  for (int k = 1; k <= 10; ++k) p.push_back({1, {e, e, e, 0, 0, 3e-6 * k}});
  for (int k = 1; k <= 20; ++k) p.push_back({1, {e, e, e, 0, 0, 3e-5 + 2e-3 * k / 20.0}});
  for (int k = 1; k <= 10; ++k) p.push_back({1, {e, e, e, 0, 0, 2.03e-3 - 1e-3 * k / 10.0}});
  return p;
}

// An elastic static shear (stage 0) before the switch, so the stress at the switch carries a
// static shear ratio CSR0; then constant-volume cycles about it.
Path static_shear_cycles(double ev, double g0) {
  Path p;
  consolidate(p, ev);
  for (int k = 1; k <= 5; ++k) p.push_back({0, {0, 0, ev, 0, 0, g0 * k / 5.0}});
  for (int k = 1; k <= 48; ++k)
    p.push_back({1, {0, 0, ev, 0, 0, g0 + 1.5e-3 * std::sin(2 * pi * k / 16.0)}});
  return p;
}

struct Sand {
  std::string name;
  double rho, G, B, phi, gmax, pref, n, pt;
  int mType;
  double ca, cb, cc, cd, ce, da, db, dc;
  int surfaces;  // negative: user surfaces, -surfaces (gamma, G/Gmax) pairs
  std::vector<double> pairs;
  double liq1, liq2, pa, c;
};

std::vector<std::string> columns() {
  std::vector<std::string> cols = {"step", "stage", "pre"};
  for (int i = 0; i < 6; ++i) cols.push_back("pre" + std::to_string(i));
  for (int i = 0; i < 6; ++i) cols.push_back("eps" + std::to_string(i));
  for (int i = 0; i < 6; ++i) cols.push_back("sig" + std::to_string(i));
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) cols.push_back("D" + std::to_string(i) + std::to_string(j));
  return cols;
}

std::string pairs_line(const std::vector<double>& pairs) {
  std::string line = "pairs";
  for (double v : pairs) {
    char b[40];
    std::snprintf(b, sizeof(b), " %.17g", v);
    line += b;
  }
  return line;
}

void drive(NDMaterial& m, const Path& path, int pre_every, double pre_factor, refdrv::Writer& out) {
  NDMaterial* mat = &m;
  Vector strain(6);
  Strain prev{};
  int stage = 0;
  for (std::size_t k = 0; k < path.size(); ++k) {
    const Step& st = path[k];
    if (st.stage != stage) {
      Information info(st.stage);
      mat->updateParameter(1, info);
      stage = st.stage;
    }
    const bool pre = pre_every > 0 && static_cast<int>(k % pre_every) == pre_every - 1;
    Strain pre_eps{};
    if (pre) {  // a trial that is thrown away
      for (int i = 0; i < 6; ++i) {
        pre_eps[i] = prev[i] + pre_factor * (st.eps[i] - prev[i]);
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
    const Matrix& D = mat->getTangent();
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) row.push_back(D(i, j));
    out.row(row);
    mat->commitState();
    prev = st.eps;
  }
}

void run(const Sand& s, const Path& path, int pre_every, double pre_factor, const std::string& file,
         const std::string& pname) {
  // The prototype (nDMaterial command: a negative noYieldSurf is the Tcl parser's form of
  // user surfaces, passed to the constructor as its absolute value with the pairs) and the
  // copy an element asks for.
  const int N = s.surfaces < 0 ? -s.surfaces : s.surfaces;
  PressureDependMultiYield03 proto(1, 3, s.rho, s.G, s.B, s.phi, s.gmax, s.pref, s.n, s.pt, s.mType, s.ca, s.cb,
                                   s.cc, s.cd, s.ce, s.da, s.db, s.dc, N,
                                   s.pairs.empty() ? nullptr : const_cast<double*>(s.pairs.data()), s.liq1, s.liq2,
                                   s.pa, s.c);
  std::unique_ptr<NDMaterial> mat(proto.getCopy("ThreeDimensional"));

  char params[1024];
  std::snprintf(params, sizeof(params),
                "params rho %.17g refShearModul %.17g refBulkModul %.17g frictionAng %.17g peakShearStra %.17g "
                "refPress %.17g pressDependCoe %.17g PTAng %.17g mType %d ca %.17g cb %.17g cc %.17g cd %.17g "
                "ce %.17g da %.17g db %.17g dc %.17g noYieldSurf %d liquefac1 %.17g liquefac2 %.17g pa %.17g "
                "c %.17g",
                s.rho, s.G, s.B, s.phi, s.gmax, s.pref, s.n, s.pt, s.mType, s.ca, s.cb, s.cc, s.cd, s.ce, s.da, s.db,
                s.dc, s.surfaces, s.liq1, s.liq2, s.pa, s.c);
  refdrv::Writer out(file,
                     {"material PressureDependMultiYield03 ThreeDimensional", params, pairs_line(s.pairs),
                      "case " + s.name, "path " + pname, "pre_every " + std::to_string(pre_every),
                      "pre_factor " + std::to_string(static_cast<int>(pre_factor))},
                     columns());
  drive(*mat, path, pre_every, pre_factor, out);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: pdmy03_material <out_dir>\n");
    return 1;
  }
  const std::string out = argv[1];
  auto bulk = [](double G, double nu) { return 2.0 * G * (1.0 + nu) / (3.0 * (1.0 - 2.0 * nu)); };
  const std::vector<Sand> sands = {
      {"loose_tc", 1.9, 7.0e4, bulk(7.0e4, 0.33), 30.0, 0.1, 101.0, 0.5, 26.0, 0, 0.087, 3.0, 0.2, 16.0, 2.0,
       0.18, 3.0, -0.2, 20, {}, 1.0, 0.0, 101.0, 1.73},
      {"medium_te", 2.0, 9.0e4, bulk(9.0e4, 0.33), 33.0, 0.1, 101.0, 0.5, 26.0, 1, 0.067, 5.0, 0.23, 16.0, 2.0,
       0.3, 3.0, -0.3, 20, {}, 1.0, 0.5, 101.0, 1.73},
      {"dense_ds", 2.1, 1.3e5, bulk(1.3e5, 0.3), 37.0, 0.1, 101.0, 0.5, 27.0, 2, 0.03, 5.0, 0.25, 10.0, 1.0, 0.6,
       3.0, -0.4, 20, {}, 0.0, 0.0, 101.0, 0.3},
      {"backbone", 1.9, 7.0e4, bulk(7.0e4, 0.33), 30.0, 0.1, 101.0, 0.5, 26.0, 0, 0.087, 3.0, 0.2, 16.0, 2.0,
       0.18, 3.0, -0.2, -8,
       {1e-5, 0.98, 3e-5, 0.95, 1e-4, 0.85, 3e-4, 0.65, 1e-3, 0.35, 3e-3, 0.15, 1e-2, 0.05, 3e-2, 0.018}, 1.0, 0.3,
       101.0, 0.3},
  };
  int files = 0;
  for (std::size_t si = 0; si < sands.size(); ++si) {
    const Sand& s = sands[si];
    // Oedometric vertical strain for a vertical stress of 100 kPa (elastic, stage 0).
    const double ev = -100.0 / (s.B + 4.0 * s.G / 3.0);
    struct Run {
      std::string name;
      Path path;
      int pre_every;
      double pre_factor;
    };
    std::vector<Run> runs = {
        {"monotonic_shear", monotonic_shear(ev), 7, 3.0},
        {"cyclic_growing", cyclic_growing(ev), 7, 3.0},
        {"triaxial", triaxial(ev), 7, 3.0},
        {"random_walk", random_walk(ev, 20261223 + si), 7, 3.0},
    };
    if (s.name == "loose_tc" || s.name == "medium_te") {
      runs.push_back({"static_shear_cycles", static_shear_cycles(ev, 2.0e-3 * 7.0e4 / s.G), 7, 3.0});
      // Discarded trials that reverse the increment (the dilating point's damage).
      runs.push_back({"cyclic_reversed_trials", cyclic_growing(ev), 3, -2.0});
    }
    if (s.name == "loose_tc") {  // without discarded trials
      runs.push_back({"monotonic_shear_clean", monotonic_shear(ev), 0, 3.0});
      runs.push_back({"cyclic_growing_clean", cyclic_growing(ev), 0, 3.0});
      runs.push_back({"isotropic_switch_clean", isotropic_switch(-100.0 / s.B), 0, 3.0});
    }
    for (const auto& r : runs) {
      run(s, r.path, r.pre_every, r.pre_factor,
          out + "/PressureDependMultiYield03_" + s.name + "_" + r.name + ".txt", r.name);
      ++files;
    }
  }
  std::printf("wrote %d files to %s\n", files, out.c_str());
  return 0;
}
