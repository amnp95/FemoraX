// Reference driver for OpenSees' LayeredShellFiberSection with elastic layers (ElasticIsotropicMaterial's "PlateFiber" form)
// and bar layers (PlateRebarMaterial with a Steel01 or Steel02), and with concrete that cracks and crushes.
//
//   layered_shell_section <out_dir>
//
// Sections: layered_sections.hpp.
// Paths of the eight section deformations (OpenSees' order FXX FYY FXY MXX MYY MXY VXZ VYZ): in-plane shear cycles under
// compression, bending about both axes, a random walk of all eight. Every step: setTrialSectionDeformation,
// getStressResultant, getSectionTangent, commitState; every 7th step first a thrown-away trial with revertToLastCommit. The
// first row (step -1) is the tangent of the untouched section (e and s zero).
// Output: <out_dir>/LayeredShell_<section>_<path>.txt (format: driver_common.hpp). The header has the lines of
// layered_sections.hpp (the concrete is fitted to an element of 0.3 m) and getRho().
// With concrete setTrialSectionDeformation is called 300 times a step: PlateFiberMaterial stops looking for the strain through the
// thickness after 21 passes, before it is found, and goes on from there in the next call (docs/deviations.md, "Layered shell
// section"). LayeredShell_concrete_once_<path>.txt has the results of one call a step.
//
// Built at a later OpenSees commit than most drivers (docs/dependencies.md): the file headers name it.

#include "driver_common.hpp"
#include "layered_sections.hpp"

#include <LayeredShellFiberSection.h>
#include <Matrix.h>
#include <Vector.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

extern Element* ops_TheActiveElement;

namespace {

const double pi = 3.14159265358979323846;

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
const double size = 0.3;
const std::vector<std::pair<std::string, std::function<Path()>>> paths = {
    {"in_plane", in_plane}, {"bending", bending}, {"random_walk", random_walk}};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: layered_shell_section <out_dir>\n");
    return 1;
  }
  const std::string out = argv[1];
  int files = 0;
  Sized element;
  element.size = size;
  ops_TheActiveElement = &element;
  std::vector<std::pair<Sec, int>> cases;  // with the calls a step
  for (const Sec& sec : sections()) cases.emplace_back(sec, has_concrete(sec) ? 300 : 1);
  cases.emplace_back(sections().back(), 1);
  cases.back().first.name += "_once";
  for (const auto& [sec, calls] : cases) {
    for (const auto& [pname, make] : paths) {
      if (sec.name == "steel_both" && pname != "bending") continue;
      Stack stack(sec);
      LayeredShellFiberSection section(1, stack.size(), stack.thickness.data(), stack.of_layer.data());
      std::vector<std::string> cols = {"step"};
      for (int i = 0; i < 8; ++i) cols.push_back("e" + std::to_string(i));
      for (int i = 0; i < 8; ++i) cols.push_back("s" + std::to_string(i));
      for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) cols.push_back("ks" + std::to_string(i) + std::to_string(j));
      std::vector<std::string> header = {"section LayeredShellFiberSection", "case " + sec.name, "path " + pname};
      for (const auto& l : section_lines(sec, size)) header.push_back(l);
      header.push_back(line("rho", {section.getRho()}));
      refdrv::Writer w(out + "/LayeredShell_" + sec.name + "_" + pname + ".txt", header, cols);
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
      Path path = make();
      for (E8& one : path)
        for (std::size_t i = 3; i < 6; ++i) one[i] *= sec.curvature;
      for (std::size_t k = 0; k < path.size(); ++k) {
        if (k % 7 == 6) {  // a trial that is thrown away
          for (std::size_t i = 0; i < 8; ++i) e(static_cast<int>(i)) = scale[i] * (-1.7 * path[k][i] + 0.3);
          section.setTrialSectionDeformation(e);
          section.getStressResultant();
          section.revertToLastCommit();
        }
        for (std::size_t i = 0; i < 8; ++i) e(static_cast<int>(i)) = scale[i] * path[k][i];
        for (int call = 0; call < calls; ++call)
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
