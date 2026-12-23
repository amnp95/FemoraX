// Reference driver for PressureDependMultiYield02 (3D): runs the OpenSees class along strain
// paths at the Gauss-point level (no domain) and records strain, stress and tangent at every
// step.
//
//   pdmy02_material <out_dir>
//
// writes <out_dir>/PressureDependMultiYield02_<case>_<path>.txt (format: driver_common.hpp).
//
// Each path starts in the elastic stage (stage 0) with an oedometric (one path: isotropic)
// consolidation, switches to the plastic stage (updateParameter 1, what OpenSees'
// updateMaterialStage command calls), then follows its strain history; one path switches back
// and forth. Every step calls setTrialStrain, getStress and getTangent, then commitState.
//
// Each path runs twice, on two new materials:
// - once with one trial per commit: the columns sig and D, the reference;
// - once where every 7th step (k % 7 == 6) first tries another trial strain, three times the
//   increment (pre = prev + 3 (eps - prev)), and discards it (revertToLastCommit), as Newton
//   iterations do: the columns dsig and dD33. PressureDependMultiYield02 keeps values between
//   calls that it neither commits nor reverts (trialStress, read by the Hv terms;
//   updatedTrialStress, read by the tangent; damage), so the two runs differ
//   (docs/deviations.md, "PressureDependMultiYield02").
// The column pre is 1 at the steps with a discarded trial in the second run.
//
// Materials (kPa, t/m^3): the parameters OpenSees' documentation recommends for sands of
// relative density 30 %, 50 % and 75 % (with liquefac2 = 0.05 and Hv, Pv set on the second,
// liquefac1 = 0, 30 surfaces and cs3 = 0 on the third, to reach those branches), and a sand
// of about 60 % with a user G/Gmax backbone (12 hyperbolic pairs).

#include "driver_common.hpp"

#include <Information.h>
#include <Matrix.h>
#include <NDMaterial.h>
#include <PressureDependMultiYield02.h>
#include <Vector.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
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

// Constant-volume (undrained) simple shear gamma12 to 4 % in 40 steps.
Path monotonic_cv(double ev) {
  Path p;
  consolidate(p, ev);
  for (int k = 1; k <= 40; ++k) p.push_back({1, {0, 0, ev, 0.04 * k / 40.0, 0, 0}});
  return p;
}

// Constant-volume cyclic simple shear, five cycles of 14 steps, the amplitude doubling from
// 2.5e-4 to 4e-3 (liquefaction of the loose sand).
Path cyclic_cv(double ev) {
  Path p;
  consolidate(p, ev);
  double amp = 2.5e-4;
  for (int c = 0; c < 5; ++c, amp *= 2.0)
    for (int k = 1; k <= 14; ++k) p.push_back({1, {0, 0, ev, amp * std::sin(2 * pi * k / 14.0), 0, 0}});
  return p;
}

// Oedometric loading, unloading and reloading in the plastic stage, then triaxial compression
// (axial shortening with lateral expansion, the volume decreasing) and unloading.
Path oedometer_triaxial(double ev30, double ev100, double ev400, double ev600) {
  Path p;
  consolidate(p, ev30);
  Strain e = {0, 0, ev30, 0, 0, 0};
  for (int k = 1; k <= 15; ++k) p.push_back({1, {0, 0, ev30 + (ev400 - ev30) * k / 15.0, 0, 0, 0}});
  for (int k = 1; k <= 8; ++k) p.push_back({1, {0, 0, ev400 + (ev100 - ev400) * k / 8.0, 0, 0, 0}});
  for (int k = 1; k <= 10; ++k) p.push_back({1, {0, 0, ev100 + (ev600 - ev100) * k / 10.0, 0, 0, 0}});
  e[2] = ev600;
  for (int k = 1; k <= 15; ++k) {
    e[0] += 0.4e-4;
    e[1] += 0.4e-4;
    e[2] -= 2.0e-4;
    p.push_back({1, e});
  }
  for (int k = 1; k <= 8; ++k) {
    e[0] -= 0.4e-4;
    e[1] -= 0.4e-4;
    e[2] += 2.0e-4;
    p.push_back({1, e});
  }
  return p;
}

// A random walk in all six strain components (direction changed every 10 steps, reversed
// halfway), the volumetric part a fifth of the deviatoric.
Path random_walk(double ev) {
  Path p;
  consolidate(p, ev);
  refdrv::Lcg rng(20261223);
  Strain eps = {0, 0, ev, 0, 0, 0}, dir{};
  for (int k = 0; k < 50; ++k) {
    if (k % 10 == 0)
      for (auto& d : dir) d = 3e-4 * rng.symmetric();
    if (k % 10 == 5)
      for (auto& d : dir) d = -d;
    const double tr = (dir[0] + dir[1] + dir[2]) / 3.0;
    for (int i = 0; i < 3; ++i) eps[i] += (dir[i] - 0.8 * tr) * (1.0 + 0.1 * rng.symmetric());
    for (int i = 3; i < 6; ++i) eps[i] += dir[i] * (1.0 + 0.1 * rng.symmetric());
    p.push_back({1, eps});
  }
  return p;
}

// Elastic shear far beyond the failure surface, the switch at rest (elast2Plast scales the
// stress back), cyclic shear, elastic again, plastic again.
Path stage_switch(double ev) {
  Path p;
  consolidate(p, ev);
  for (int k = 1; k <= 10; ++k) p.push_back({0, {0, 0, ev, 0, 0, 3e-3 * k / 10.0}});
  for (int k = 1; k <= 2; ++k) p.push_back({1, {0, 0, ev, 0, 0, 3e-3}});
  for (int k = 1; k <= 24; ++k) p.push_back({1, {0, 0, ev, 0, 0, 3e-3 + 1.5e-3 * std::sin(2 * pi * k / 12.0)}});
  for (int k = 1; k <= 6; ++k) p.push_back({0, {0, 0, ev, 0, 0, 3e-3 - 2e-3 * k / 6.0}});
  for (int k = 1; k <= 15; ++k) p.push_back({1, {0, 0, ev, 0, 0, 1e-3 + 2e-3 * std::sin(2 * pi * k / 10.0)}});
  return p;
}

// Isotropic consolidation in stage 0, the switch, isotropic compression in stage 1 (no
// deviator: the steps stay elastic, and OpenSees' tangent reads a zero updatedTrialStress,
// docs/deviations.md), then shear, partial unloading and reloading.
Path isotropic_switch(double e) {
  Path p;
  for (int k = 1; k <= 5; ++k) p.push_back({0, {e * k / 5, e * k / 5, e * k / 5, 0, 0, 0}});
  for (int k = 1; k <= 4; ++k) {
    const double v = e * (1.0 + 0.05 * k);
    p.push_back({1, {v, v, v, 0, 0, 0}});
  }
  const double v = e * 1.2;
  for (int k = 1; k <= 10; ++k) p.push_back({1, {v, v, v, 2e-3 * k / 10.0, 0, 0}});
  for (int k = 1; k <= 6; ++k) p.push_back({1, {v, v, v, 2e-3 - 1e-3 * k / 6.0, 0, 0}});
  for (int k = 1; k <= 5; ++k) p.push_back({1, {v, v, v, 1e-3 + 2e-3 * k / 5.0, 0, 0}});
  return p;
}

struct Sand {
  std::string name;
  double rho, G, B, phi, gmax, pref, n, pt, contrac1, contrac3, dilat1, dilat3;
  int surfaces;
  std::vector<double> pairs;
  double contrac2, dilat2, liq1, liq2, e, cs1, cs2, cs3, pa, c, hv, pv;
};

std::unique_ptr<NDMaterial> make(const Sand& s) {
  // The prototype (nDMaterial command) and the copy an element asks for.
  PressureDependMultiYield02 proto(1, 3, s.rho, s.G, s.B, s.phi, s.gmax, s.pref, s.n, s.pt, s.contrac1, s.contrac3,
                                   s.dilat1, s.dilat3, s.surfaces,
                                   s.pairs.empty() ? nullptr : const_cast<double*>(s.pairs.data()), s.contrac2,
                                   s.dilat2, s.liq1, s.liq2, s.e, s.cs1, s.cs2, s.cs3, s.pa, s.c, s.hv, s.pv);
  return std::unique_ptr<NDMaterial>(proto.getCopy("ThreeDimensional"));
}

std::vector<std::string> columns() {
  std::vector<std::string> cols = {"step", "stage", "pre"};
  for (int i = 0; i < 6; ++i) cols.push_back("eps" + std::to_string(i));
  for (int i = 0; i < 6; ++i) cols.push_back("sig" + std::to_string(i));
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 6; ++j) cols.push_back("D" + std::to_string(i) + std::to_string(j));
  for (int i = 0; i < 6; ++i) cols.push_back("dsig" + std::to_string(i));
  cols.push_back("dD33");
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

// One run along the path; with `discard`, every 7th step first tries pre and reverts.
// Returns, per step, the stress followed by the 36 tangent entries.
std::vector<std::vector<double>> drive(NDMaterial& mat, const Path& path, bool discard) {
  std::vector<std::vector<double>> out;
  Vector strain(6);
  Strain prev{};
  int stage = 0;
  for (std::size_t k = 0; k < path.size(); ++k) {
    const Step& st = path[k];
    if (st.stage != stage) {
      Information info(st.stage);
      mat.updateParameter(1, info);
      stage = st.stage;
    }
    if (discard && k % 7 == 6) {  // a trial that is thrown away
      for (int i = 0; i < 6; ++i) strain(i) = prev[i] + 3.0 * (st.eps[i] - prev[i]);
      mat.setTrialStrain(strain);
      mat.getStress();
      mat.getTangent();
      mat.revertToLastCommit();
    }
    for (int i = 0; i < 6; ++i) strain(i) = st.eps[i];
    mat.setTrialStrain(strain);
    const Vector& sig = mat.getStress();
    std::vector<double> row;
    for (int i = 0; i < 6; ++i) row.push_back(sig(i));
    const Matrix& D = mat.getTangent();
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 6; ++j) row.push_back(D(i, j));
    out.push_back(row);
    mat.commitState();
    prev = st.eps;
  }
  return out;
}

void run(const Sand& s, const Path& path, const std::string& file, const std::string& pname) {
  // Each material is constructed just before its run: OpenSees' pAtm is static, the last
  // constructed material's (every set here has pa = 101).
  auto clean = drive(*make(s), path, false);
  auto discarded = drive(*make(s), path, true);

  char params[1024];
  std::snprintf(params, sizeof(params),
                "params rho %.17g refShearModul %.17g refBulkModul %.17g frictionAng %.17g peakShearStra %.17g "
                "refPress %.17g pressDependCoe %.17g PTAng %.17g contrac1 %.17g contrac3 %.17g dilat1 %.17g "
                "dilat3 %.17g noYieldSurf %d contrac2 %.17g dilat2 %.17g liquefac1 %.17g liquefac2 %.17g e %.17g "
                "cs1 %.17g cs2 %.17g cs3 %.17g pa %.17g c %.17g hv %.17g pv %.17g",
                s.rho, s.G, s.B, s.phi, s.gmax, s.pref, s.n, s.pt, s.contrac1, s.contrac3, s.dilat1, s.dilat3,
                s.surfaces, s.contrac2, s.dilat2, s.liq1, s.liq2, s.e, s.cs1, s.cs2, s.cs3, s.pa, s.c, s.hv, s.pv);
  refdrv::Writer out(file, {"material PressureDependMultiYield02 ThreeDimensional", params, pairs_line(s.pairs),
                            "case " + s.name, "path " + pname},
                     columns());
  for (std::size_t k = 0; k < path.size(); ++k) {
    std::vector<double> row = {static_cast<double>(k), static_cast<double>(path[k].stage), k % 7 == 6 ? 1.0 : 0.0};
    for (double v : path[k].eps) row.push_back(v);
    for (double v : clean[k]) row.push_back(v);
    for (int i = 0; i < 6; ++i) row.push_back(discarded[k][i]);
    row.push_back(discarded[k][6 + 3 * 6 + 3]);
    out.row(row);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: pdmy02_material <out_dir>\n");
    return 1;
  }
  const std::string out = argv[1];
  // Hyperbolic G/Gmax with a reference strain of 5.5e-4 (tau_max about 60 kPa at 80 kPa).
  const std::vector<double> backbone = {1e-6, 0.99818, 3e-6, 0.99458, 1e-5, 0.98214, 3e-5, 0.94828,
                                        1e-4, 0.84615, 3e-4, 0.64706, 1e-3, 0.35484, 3e-3, 0.15493,
                                        1e-2, 0.05213, 2e-2, 0.02676, 3e-2, 0.01800, 5e-2, 0.01088};
  const std::vector<Sand> sands = {
      // name, rho, G, B, phi, gmax, pref, n, PTAng, contrac1, contrac3, dilat1, dilat3, surfaces, pairs,
      // contrac2, dilat2, liquefac1, liquefac2, e, cs1, cs2, cs3, pa, c, hv, pv
      {"dr30", 1.7, 6.0e4, 16.0e4, 31.0, 0.1, 101.0, 0.5, 31.0, 0.087, 0.18, 0.0, 0.0, 20, {},
       5.0, 3.0, 1.0, 0.0, 0.85, 0.9, 0.02, 0.7, 101.0, 0.1, 0.0, 1.0},
      {"dr50_hv", 1.9, 10.0e4, 23.3e4, 33.5, 0.1, 101.0, 0.5, 25.5, 0.045, 0.15, 0.06, 0.15, 20, {},
       5.0, 3.0, 1.0, 0.05, 0.7, 0.9, 0.02, 0.7, 101.0, 0.1, 2.0e4, 0.5},
      {"dr75_noppz", 2.1, 13.0e4, 26.0e4, 36.5, 0.1, 101.0, 0.5, 26.0, 0.013, 0.0, 0.3, 0.0, 30, {},
       5.0, 3.0, 0.0, 0.0, 0.55, 0.9, 0.02, 0.0, 101.0, 0.3, 0.0, 1.0},
      {"backbone", 2.0, 11.0e4, 24.0e4, 35.0, 0.1, 80.0, 0.5, 26.0, 0.028, 0.05, 0.1, 0.05, 12, backbone,
       5.0, 3.0, 1.0, 0.0, 0.65, 0.9, 0.02, 0.7, 101.0, 0.1, 0.0, 1.0},
  };
  int files = 0;
  for (const auto& s : sands) {
    // Oedometric vertical strain for a vertical stress sv (elastic).
    auto ev = [&](double sv) { return -sv / (s.B + 4.0 * s.G / 3.0); };
    const std::vector<std::pair<std::string, Path>> paths = {
        {"monotonic_cv_100", monotonic_cv(ev(100))},
        {"cyclic_cv_100", cyclic_cv(ev(100))},
        {"oedometer_triaxial", oedometer_triaxial(ev(30), ev(100), ev(400), ev(600))},
        {"random_walk_100", random_walk(ev(100))},
        {"stage_switch_100", stage_switch(ev(100))},
        {"isotropic_switch_100", isotropic_switch(-100.0 / (3.0 * s.B))},
    };
    for (const auto& [pname, path] : paths) {
      run(s, path, out + "/PressureDependMultiYield02_" + s.name + "_" + pname + ".txt", pname);
      ++files;
    }
  }
  std::printf("wrote %d files to %s\n", files, out.c_str());
  return 0;
}
