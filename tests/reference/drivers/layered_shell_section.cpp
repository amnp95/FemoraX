// Reference driver for OpenSees' LayeredShellFiberSection with elastic layers (ElasticIsotropicMaterial's "PlateFiber" form)
// and bar layers (PlateRebarMaterial with a Steel01 or Steel02).
//
//   layered_shell_section <out_dir>
//
// Sections: "elastic" (five layers of two materials), "wall" (a 0.2 m wall: covers, two meshes of bars at 0 and 90 degrees with
// more steel on one face, a core of six layers), "skew" (bars at 30 and -52.5 degrees).
// Paths of the eight section deformations (OpenSees' order FXX FYY FXY MXX MYY MXY VXZ VYZ): in-plane shear cycles under
// compression, bending about both axes, a random walk of all eight. Every step: setTrialSectionDeformation,
// getStressResultant, getSectionTangent, commitState; every 7th step first a thrown-away trial with revertToLastCommit. The
// first row (step -1) is the tangent of the untouched section (e and s zero).
// Output: <out_dir>/LayeredShell_<section>_<path>.txt (format: driver_common.hpp). The header has the materials, 16 values each:
// the type (0 elastic, 1 bars), E, nu, rho or 0, the bars' angle, then the bars' uniaxial type and parameters as FemoraX packs
// them; the layers (material index, thickness) from the bottom face to the top; and getRho().
//
// Built at a later OpenSees commit than most drivers (docs/dependencies.md): the file headers name it.

#include "driver_common.hpp"

#include <ElasticIsotropicThreeDimensional.h>
#include <LayeredShellFiberSection.h>
#include <Matrix.h>
#include <NDMaterial.h>
#include <PlateRebarMaterial.h>
#include <Steel01.h>
#include <Steel02.h>
#include <Vector.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

const double pi = 3.14159265358979323846;

struct Mat {
  bool bars;
  double E, nu, rho;  // elastic
  double angle;       // bars: degrees
  int uni;            // 1 Steel01, 3 Steel02 (FemoraX's UniaxialType)
  std::array<double, 10> v;
  NDMaterial* make(int tag) const {
    if (!bars) return new ElasticIsotropicThreeDimensional(tag, E, nu, rho);
    std::unique_ptr<UniaxialMaterial> steel;
    if (uni == 1) steel.reset(new Steel01(tag, v[0], v[1], v[2], v[3], v[4], v[5], v[6]));
    else steel.reset(new Steel02(tag, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]));
    return new PlateRebarMaterial(tag, *steel, angle);
  }
};
struct Layer {
  int mat;
  double t;
};
struct Sec {
  std::string name;
  std::vector<Mat> mats;
  std::vector<Layer> layers;
};
Mat elastic(double E, double nu, double rho) { return {false, E, nu, rho, 0.0, 0, {}}; }
Mat steel02(double angle) { return {true, 0, 0, 0, angle, 3, {4.2e5, 2.0e8, 0.01, 18.0, 0.925, 0.15, 0.03, 1.0, 0.03, 1.0}}; }
Mat steel01(double angle) { return {true, 0, 0, 0, angle, 1, {3.5e5, 2.0e8, 0.02, 0.0, 55.0, 0.0, 55.0}}; }

std::vector<Sec> sections() {
  return {
      {"elastic", {elastic(3.0e7, 0.2, 2.5), elastic(2.1e8, 0.3, 7.85)}, {{1, 0.01}, {0, 0.05}, {0, 0.09}, {0, 0.05}, {1, 0.02}}},
      {"wall",
       {elastic(2.8e7, 0.2, 2.4), elastic(3.2e7, 0.18, 2.5), steel02(0.0), steel02(90.0)},
       {{0, 0.025},
        {2, 0.0006},
        {3, 0.0009},
        {1, 0.024},
        {1, 0.024},
        {1, 0.026},
        {1, 0.026},
        {1, 0.024},
        {1, 0.024},
        {3, 0.0004},
        {2, 0.0003},
        {0, 0.025}}},
      {"skew", {elastic(3.0e7, 0.2, 2.5), steel01(30.0), steel02(-52.5)}, {{0, 0.03}, {1, 0.001}, {0, 0.06}, {2, 0.0008}, {0, 0.03}}}};
}

using E8 = std::array<double, 8>;
using Path = std::vector<E8>;  // in units of the scales: strains 4e-3, curvatures 0.05 per metre
const E8 scale = {4e-3, 4e-3, 4e-3, 0.05, 0.05, 0.05, 1e-3, 1e-3};

Path in_plane() {
  Path p;
  for (int k = 1; k <= 10; ++k) p.push_back({0, -0.1 * k / 10.0, 0, 0, 0, 0, 0, 0});
  for (const double a : {0.3, 0.8, 1.6})
    for (int k = 1; k <= 40; ++k) {
      const double x = a * std::sin(2 * pi * k / 40.0);
      p.push_back({0.2 * std::fabs(x), -0.1 + 0.3 * std::fabs(x), x, 0, 0, 0, 0, 0});
    }
  return p;
}
Path bending() {
  Path p;
  for (const double a : {0.4, 1.0})
    for (int k = 1; k <= 60; ++k) {
      const double t = 2 * pi * k / 60.0;
      p.push_back({0, 0, 0, a * std::sin(t), 0.6 * a * std::sin(t + 0.8), 0.3 * a * std::cos(t), a * std::cos(t), -0.5 * a});
    }
  return p;
}
Path random_walk() {
  Path p;
  refdrv::Lcg rng(2026122401);
  E8 e{}, d{};
  for (int k = 0; k < 200; ++k) {
    if (k % 10 == 0)
      for (auto& x : d) x = 0.12 * rng.symmetric();
    if (k % 20 == 10)
      for (auto& x : d) x = -1.5 * x;
    for (std::size_t i = 0; i < 8; ++i) e[i] += d[i] * (1.0 + 0.2 * rng.symmetric());
    p.push_back(e);
  }
  return p;
}
const std::vector<std::pair<std::string, std::function<Path()>>> paths = {
    {"in_plane", in_plane}, {"bending", bending}, {"random_walk", random_walk}};

std::string line(const std::string& key, const std::vector<double>& v) {
  std::string s = key;
  char buf[40];
  for (const double x : v) {
    std::snprintf(buf, sizeof(buf), " %.17g", x);
    s += buf;
  }
  return s;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: layered_shell_section <out_dir>\n");
    return 1;
  }
  const std::string out = argv[1];
  int files = 0;
  for (const Sec& sec : sections()) {
    std::vector<double> mv, lv;
    for (const Mat& m : sec.mats) {
      mv.insert(mv.end(), {m.bars ? 1.0 : 0.0, m.E, m.nu, m.rho, m.angle, static_cast<double>(m.uni)});
      mv.insert(mv.end(), m.v.begin(), m.v.end());
    }
    for (const Layer& l : sec.layers) lv.insert(lv.end(), {static_cast<double>(l.mat), l.t});
    for (const auto& [pname, make] : paths) {
      std::vector<std::unique_ptr<NDMaterial>> mats;
      for (std::size_t i = 0; i < sec.mats.size(); ++i) mats.emplace_back(sec.mats[i].make(static_cast<int>(i) + 1));
      std::vector<NDMaterial*> of_layer;
      std::vector<double> thickness;
      for (const Layer& l : sec.layers) {
        of_layer.push_back(mats[static_cast<std::size_t>(l.mat)].get());
        thickness.push_back(l.t);
      }
      LayeredShellFiberSection section(1, static_cast<int>(sec.layers.size()), thickness.data(), of_layer.data());
      std::vector<std::string> cols = {"step"};
      for (int i = 0; i < 8; ++i) cols.push_back("e" + std::to_string(i));
      for (int i = 0; i < 8; ++i) cols.push_back("s" + std::to_string(i));
      for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) cols.push_back("ks" + std::to_string(i) + std::to_string(j));
      refdrv::Writer w(out + "/LayeredShell_" + sec.name + "_" + pname + ".txt",
                       {"section LayeredShellFiberSection", "case " + sec.name, "path " + pname, line("materials", mv),
                        line("layers", lv), line("rho", {section.getRho()})},
                       cols);
      auto record = [&](double step, const Vector& e, const Vector& s, const Matrix& ks) {
        std::vector<double> row = {step};
        for (int i = 0; i < 8; ++i) row.push_back(e(i));
        for (int i = 0; i < 8; ++i) row.push_back(s(i));
        for (int i = 0; i < 8; ++i)
          for (int j = 0; j < 8; ++j) row.push_back(ks(i, j));
        w.row(row);
      };
      Vector e(8);
      section.setTrialSectionDeformation(e);
      section.commitState();
      record(-1.0, e, e, section.getSectionTangent());
      const Path path = make();
      for (std::size_t k = 0; k < path.size(); ++k) {
        if (k % 7 == 6) {  // a trial that is thrown away
          for (std::size_t i = 0; i < 8; ++i) e(static_cast<int>(i)) = scale[i] * (-1.7 * path[k][i] + 0.3);
          section.setTrialSectionDeformation(e);
          section.getStressResultant();
          section.revertToLastCommit();
        }
        for (std::size_t i = 0; i < 8; ++i) e(static_cast<int>(i)) = scale[i] * path[k][i];
        if (section.setTrialSectionDeformation(e) != 0) {
          std::fprintf(stderr, "setTrialSectionDeformation failed at step %zu\n", k);
          return 1;
        }
        record(static_cast<double>(k), e, section.getStressResultant(), section.getSectionTangent());
        section.commitState();
      }
      ++files;
    }
  }
  std::printf("layered_shell_section: %d files in %s\n", files, out.c_str());
  return 0;
}
