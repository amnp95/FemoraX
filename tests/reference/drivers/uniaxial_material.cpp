// Reference driver for uniaxial materials: runs the OpenSees class along strain paths and
// records strain, stress and tangent at every step.
//
//   uniaxial_material <out_dir>
//
// writes <out_dir>/<Material>_<case>_<path>.txt (format: driver_common.hpp). Every step calls
// setTrialStrain, getStress and getTangent, then commitState; every 7th step first tries a
// different trial strain and calls revertToLastCommit, and every 11th step evaluates the same
// trial strain twice before the commit (a Newton iterate repeated), so the commit / revert
// semantics are exercised. The header's params line holds the constructor's arguments, in the
// order of FemoraX's packed parameters after the adapter's rules (Concrete02: signs made
// negative, the short form's rat, ft and Ets filled in).
//
// Materials: Elastic (ElasticMaterial), Steel01, Concrete02, Steel02, Concrete01, ElasticPP, ENT.
// The material is called as a fiber section calls it: setTrial(strain, stress, tangent).

#include "driver_common.hpp"

#include <Concrete01.h>
#include <Concrete02.h>
#include <ENTMaterial.h>
#include <HardeningMaterial.h>
#include <ElasticMaterial.h>
#include <ElasticPPMaterial.h>
#include <Steel01.h>
#include <Steel02.h>
#include <UniaxialMaterial.h>

#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace {

using Path = std::vector<double>;
const double pi = 3.14159265358979323846;

// --- strain paths (scaled by the case's reference strain) ---------------------------
Path monotonic_tension() {  // 0 to 8 in 80 steps
  Path p;
  for (int k = 1; k <= 80; ++k) p.push_back(8.0 * k / 80.0);
  return p;
}
Path monotonic_compression() {  // 0 to -8 in 80 steps
  Path p;
  for (int k = 1; k <= 80; ++k) p.push_back(-8.0 * k / 80.0);
  return p;
}
Path growing_cycles() {  // sine cycles of amplitude 0.5, 1.5, 3, 5, 40 steps per cycle
  Path p;
  for (const double a : {0.5, 1.5, 3.0, 5.0})
    for (int k = 1; k <= 40; ++k) p.push_back(a * std::sin(2 * pi * k / 40.0));
  return p;
}
Path compression_cycles() {  // compression with partial unloadings and excursions into tension
  Path p;
  double lo = 0.0;
  for (const double a : {0.6, 1.2, 2.5, 4.0, 7.0}) {
    for (int k = 1; k <= 20; ++k) p.push_back(lo + (-a - lo) * k / 20.0);
    const double up = -a + 0.9 * a + 0.3;  // past zero stress into tension
    for (int k = 1; k <= 20; ++k) p.push_back(-a + (up + a) * k / 20.0);
    lo = up;
  }
  return p;
}
Path random_reversals() {  // random walk with reversals, 300 steps
  Path p;
  refdrv::Lcg rng(20261121);
  double eps = 0.0, dir = 0.0;
  for (int k = 0; k < 300; ++k) {
    if (k % 12 == 0) dir = 0.35 * rng.symmetric();
    if (k % 24 == 12) dir = -dir;
    eps += dir * (1.0 + 0.2 * rng.symmetric());
    p.push_back(eps);
  }
  return p;
}
Path tiny_steps() {  // increments around DBL_EPSILON, between ordinary steps
  Path p;
  double eps = 0.0;
  for (int k = 0; k < 60; ++k) {
    eps += (k % 3 == 0) ? 0.2 * ((k / 15) % 2 ? -1.0 : 1.0) : ((k % 3 == 1) ? 1e-13 : -5e-14);
    p.push_back(eps);
  }
  return p;
}

const std::vector<std::pair<std::string, std::function<Path()>>> paths = {
    {"monotonic_tension", monotonic_tension},   {"monotonic_compression", monotonic_compression},
    {"growing_cycles", growing_cycles},         {"compression_cycles", compression_cycles},
    {"random_reversals", random_reversals},     {"tiny_steps", tiny_steps},
};

// --- runner -------------------------------------------------------------------------
// single: one trial per commit (no thrown-away trial, no repeated iterate).
void run(UniaxialMaterial& mat, const Path& path, double scale, const std::string& file,
         const std::vector<std::string>& header, bool single = false) {
  refdrv::Writer out(file, header, {"step", "eps", "sig", "E"});
  for (std::size_t k = 0; k < path.size(); ++k) {
    const double strain = scale * path[k];
    if (!single && k % 7 == 6) {  // a trial that is thrown away
      mat.setTrialStrain(-2.5 * strain + scale);
      mat.getStress();
      mat.revertToLastCommit();
    }
    if (!single && k % 11 == 10) mat.setTrialStrain(strain);  // the same iterate twice
    double stress = 0.0, tangent = 0.0;
    if (mat.setTrial(strain, stress, tangent) != 0) {
      std::fprintf(stderr, "setTrial failed at step %zu\n", k);
      std::exit(1);
    }
    out.row({static_cast<double>(k), strain, stress, tangent});
    mat.commitState();
  }
}

std::string params(const std::vector<std::pair<std::string, double>>& v) {
  std::string s = "params";
  char buf[64];
  for (const auto& [k, x] : v) {
    std::snprintf(buf, sizeof(buf), " %s %.17g", k.c_str(), x);
    s += buf;
  }
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: uniaxial_material <out_dir>\n");
    return 1;
  }
  const std::string out = argv[1];
  int files = 0;
  auto all_paths = [&](const std::string& material, const std::string& name, double scale,
                       const std::string& par, const std::function<UniaxialMaterial*()>& make, bool single = false) {
    for (const auto& [pname, path] : paths) {
      std::unique_ptr<UniaxialMaterial> proto(make());
      std::unique_ptr<UniaxialMaterial> mat(proto->getCopy());  // as a fiber section copies it
      char sc[64];
      std::snprintf(sc, sizeof(sc), "scale %.17g", scale);
      run(*mat, path(), scale, out + "/" + material + "_" + name + "_" + pname + ".txt",
          {"material " + material, par, "case " + name, "path " + pname, sc,
           std::string("protocol ") + (single ? "single" : "iterates")},
          single);
      ++files;
    }
  };

  // Elastic: E (Eneg = E), and different moduli in tension and compression.
  all_paths("Elastic", "steel", 1e-3, params({{"Epos", 2.0e8}, {"Eneg", 2.0e8}}),
            [] { return new ElasticMaterial(1, 2.0e8); });
  all_paths("Elastic", "bimodular", 1e-3, params({{"Epos", 3.0e6}, {"Eneg", 2.5e7}}),
            [] { return new ElasticMaterial(1, 3.0e6, 0.0, 2.5e7); });

  // Steel01: kinematic hardening only (the defaults), and with isotropic hardening.
  struct S {
    std::string name;
    double fy, E0, b, a1, a2, a3, a4;
  };
  for (const S& c : {S{"kinematic", 4.2e5, 2.0e8, 0.01, 0.0, 55.0, 0.0, 55.0},
                     S{"perfectly_plastic", 2.5e5, 2.1e8, 0.0, 0.0, 55.0, 0.0, 55.0},
                     S{"isotropic", 3.45e5, 2.0e8, 0.02, 0.05, 30.0, 0.08, 20.0}})
    all_paths("Steel01", c.name, c.fy / c.E0,
              params({{"fy", c.fy}, {"E0", c.E0}, {"b", c.b}, {"a1", c.a1}, {"a2", c.a2}, {"a3", c.a3}, {"a4", c.a4}}),
              [c] { return new Steel01(1, c.fy, c.E0, c.b, c.a1, c.a2, c.a3, c.a4); });

  // Concrete02: the short form (given with positive signs, as users write it) and the full form.
  {
    const double fc = 28000.0, epsc0 = 0.002, fcu = 5600.0, epscu = 0.006;  // unconfined
    all_paths("Concrete02", "short_form", 1e-3,
              params({{"fc", -fc}, {"epsc0", -epsc0}, {"fcu", -fcu}, {"epscu", -epscu}, {"rat", 0.1},
                      {"ft", 0.1 * fc}, {"Ets", 0.1 * fc / epsc0}}),
              [=] { return new Concrete02(1, fc, epsc0, fcu, epscu); });
  }
  {
    const double fc = -35000.0, epsc0 = -0.004, fcu = -28000.0, epscu = -0.014, rat = 0.25, ft = 2800.0,
                 Ets = 1.4e6;  // confined core
    all_paths("Concrete02", "confined", 2e-3,
              params({{"fc", fc}, {"epsc0", epsc0}, {"fcu", fcu}, {"epscu", epscu}, {"rat", rat}, {"ft", ft},
                      {"Ets", Ets}}),
              [=] { return new Concrete02(1, fc, epsc0, fcu, epscu, rat, ft, Ets); });
    all_paths("Concrete02", "no_tension", 1e-3,
              params({{"fc", -30000.0}, {"epsc0", -0.002}, {"fcu", 0.0}, {"epscu", -0.008}, {"rat", 0.1},
                      {"ft", 0.0}, {"Ets", 1.0e6}}),
              [] { return new Concrete02(1, -30000.0, -0.002, 0.0, -0.008, 0.1, 0.0, 1.0e6); });
  }
  // Steel02: the three constructors (defaults; R0, cR1, cR2; isotropic hardening).
  all_paths("Steel02", "defaults", 4.2e5 / 2.0e8,
            params({{"Fy", 4.2e5}, {"E0", 2.0e8}, {"b", 0.01}, {"R0", 15.0}, {"cR1", 0.925}, {"cR2", 0.15},
                    {"a1", 0.0}, {"a2", 1.0}, {"a3", 0.0}, {"a4", 1.0}}),
            [] { return new Steel02(1, 4.2e5, 2.0e8, 0.01); });
  all_paths("Steel02", "transition", 3.45e5 / 2.0e8,
            params({{"Fy", 3.45e5}, {"E0", 2.0e8}, {"b", 0.02}, {"R0", 18.0}, {"cR1", 0.9}, {"cR2", 0.1},
                    {"a1", 0.0}, {"a2", 1.0}, {"a3", 0.0}, {"a4", 1.0}}),
            [] { return new Steel02(1, 3.45e5, 2.0e8, 0.02, 18.0, 0.9, 0.1); });
  all_paths("Steel02", "isotropic", 4.0e5 / 2.1e8,
            params({{"Fy", 4.0e5}, {"E0", 2.1e8}, {"b", 0.015}, {"R0", 20.0}, {"cR1", 0.925}, {"cR2", 0.15},
                    {"a1", 0.04}, {"a2", 1.0}, {"a3", 0.06}, {"a4", 1.0}}),
            [] { return new Steel02(1, 4.0e5, 2.1e8, 0.015, 20.0, 0.925, 0.15, 0.04, 1.0, 0.06, 1.0); });

  // Concrete01: unconfined (given with positive signs) and confined.
  all_paths("Concrete01", "unconfined", 1e-3,
            params({{"fpc", -28000.0}, {"epsc0", -0.002}, {"fpcu", -5600.0}, {"epscu", -0.006}}),
            [] { return new Concrete01(1, 28000.0, 0.002, 5600.0, 0.006); });
  all_paths("Concrete01", "confined", 2e-3,
            params({{"fpc", -35000.0}, {"epsc0", -0.004}, {"fpcu", -28000.0}, {"epscu", -0.014}}),
            [] { return new Concrete01(1, -35000.0, -0.004, -28000.0, -0.014); });
  all_paths("Concrete01", "no_residual", 1e-3,
            params({{"fpc", -30000.0}, {"epsc0", -0.002}, {"fpcu", 0.0}, {"epscu", -0.005}}),
            [] { return new Concrete01(1, -30000.0, -0.002, 0.0, -0.005); });

  // ElasticPP: symmetric, and different yield strains with an initial strain.
  all_paths("ElasticPP", "symmetric", 2e-3, params({{"E", 2.0e8}, {"fyp", 2.0e8 * 2e-3}, {"fyn", -(2.0e8 * 2e-3)}, {"ezero", 0.0}}),
            [] { return new ElasticPPMaterial(1, 2.0e8, 2e-3); });
  all_paths("ElasticPP", "asymmetric", 1e-3,
            params({{"E", 3.0e7}, {"fyp", 3.0e7 * 1.5e-3}, {"fyn", 3.0e7 * -4e-3}, {"ezero", 2e-4}}),
            [] { return new ElasticPPMaterial(1, 3.0e7, 1.5e-3, -4e-3, 2e-4); });

  // ENT: no tension, and the smooth tension branch.
  all_paths("ENT", "no_tension", 1e-3, params({{"E", 2.5e7}, {"a", 0.0}, {"b", 1.0}}),
            [] { return new ENTMaterial(1, 2.5e7); });
  all_paths("ENT", "smooth", 1e-3, params({{"E", 2.5e7}, {"a", 0.05}, {"b", 400.0}}),
            [] { return new ENTMaterial(1, 2.5e7, 0.05, 400.0); });
  // Hardening: kinematic, isotropic and mixed hardening. Twice: with one trial per commit
  // ("HardeningSingle"), and with the thrown-away trials and repeated iterates of every other
  // material here ("Hardening"): OpenSees' HardeningMaterial keeps the plastic strain of an
  // earlier trial when a later one is elastic, so the two differ (docs/deviations.md).
  struct H {
    std::string name;
    double E, sigmaY, Hiso, Hkin;
  };
  for (const H& c : {H{"kinematic", 2.0e8, 4.0e5, 0.0, 4.0e6}, H{"isotropic", 2.0e8, 3.0e5, 6.0e6, 0.0},
                     H{"mixed", 3.0e7, 3.0e4, 1.0e6, 2.0e6}})
    for (const bool single : {true, false})
      all_paths(single ? "HardeningSingle" : "Hardening", c.name, c.sigmaY / c.E,
                params({{"E", c.E}, {"sigmaY", c.sigmaY}, {"Hiso", c.Hiso}, {"Hkin", c.Hkin}}),
                [c] { return new HardeningMaterial(1, c.E, c.sigmaY, c.Hiso, c.Hkin); }, single);
  std::printf("wrote %d files to %s\n", files, out.c_str());
  return 0;
}
