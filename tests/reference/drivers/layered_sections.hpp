#pragma once

// The layered shell sections of the drivers layered_shell_section and layered_shell_element: "elastic" (five layers of two
// materials), "wall" (a 0.2 m wall: covers, two meshes of bars at 0 and 90 degrees with more steel on one face, a core of six
// layers), "skew" (bars at 30 and -52.5 degrees), "concrete" (the wall with covers and core of the concrete "wall",
// concretes.hpp, whose stress through the thickness a PlateFiberMaterial brings to zero); and their lines in the file headers.

#include <ElasticIsotropicThreeDimensional.h>
#include <NDMaterial.h>
#include <PlateFiberMaterial.h>
#include <PlateRebarMaterial.h>
#include <Steel01.h>
#include <Steel02.h>

#include <array>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "concretes.hpp"

namespace {

struct Mat {
  bool bars;
  double E, nu, rho;  // elastic
  double angle;       // bars: degrees
  int uni;            // 1 Steel01, 3 Steel02 (FemoraX's UniaxialType)
  std::array<double, 10> v;
  const Concrete* concrete = nullptr;
  NDMaterial* make(int tag) const {
    if (concrete != nullptr) {
      const std::unique_ptr<NDMaterial> solid(concrete->make(1000));
      return new PlateFiberMaterial(tag, *solid);
    }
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

Mat of_concrete(const Concrete& c) { return {false, c.E, c.nu, c.rho, 0.0, 0, {}, &c}; }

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
      {"skew", {elastic(3.0e7, 0.2, 2.5), steel01(30.0), steel02(-52.5)}, {{0, 0.03}, {1, 0.001}, {0, 0.06}, {2, 0.0008}, {0, 0.03}}},
      {"concrete",
       {of_concrete(wall_concrete()), steel02(0.0), steel02(90.0)},
       {{0, 0.025}, {1, 0.0006}, {2, 0.0009}, {0, 0.05}, {0, 0.05}, {0, 0.05}, {2, 0.0004}, {1, 0.0003}, {0, 0.025}}}};
}
bool has_concrete(const Sec& sec) {
  for (const Mat& m : sec.mats)
    if (m.concrete != nullptr) return true;
  return false;
}

// A section's materials and layers as LayeredShellFiberSection takes them.
struct Stack {
  std::vector<std::unique_ptr<NDMaterial>> mats;
  std::vector<NDMaterial*> of_layer;
  std::vector<double> thickness;
  explicit Stack(const Sec& sec) {
    for (std::size_t i = 0; i < sec.mats.size(); ++i) mats.emplace_back(sec.mats[i].make(static_cast<int>(i) + 1));
    for (const Layer& l : sec.layers) {
      of_layer.push_back(mats[static_cast<std::size_t>(l.mat)].get());
      thickness.push_back(l.t);
    }
  }
  int size() const { return static_cast<int>(thickness.size()); }
};

std::string line(const std::string& key, const std::vector<double>& v) {
  std::string s = key;
  char buf[40];
  for (const double x : v) {
    std::snprintf(buf, sizeof(buf), " %.17g", x);
    s += buf;
  }
  return s;
}

// The materials, 16 values each: the type (0 elastic, 1 bars, 2 the concrete of the line "concrete"), E, nu, rho or 0, the bars'
// angle, then the bars' uniaxial type and parameters as FemoraX packs them; and the layers (material index, thickness) from the
// bottom face to the top.
std::string materials_line(const Sec& sec) {
  std::vector<double> v;
  for (const Mat& m : sec.mats) {
    v.insert(v.end(), {m.concrete != nullptr ? 2.0 : m.bars ? 1.0 : 0.0, m.E, m.nu, m.rho, m.angle, static_cast<double>(m.uni)});
    v.insert(v.end(), m.v.begin(), m.v.end());
  }
  return line("materials", v);
}
std::string layers_line(const Sec& sec) {
  std::vector<double> v;
  for (const Layer& l : sec.layers) v.insert(v.end(), {static_cast<double>(l.mat), l.t});
  return line("layers", v);
}

// The header lines of a section; size: the element's.
std::vector<std::string> section_lines(const Sec& sec, double size) {
  std::vector<std::string> v = {materials_line(sec), layers_line(sec)};
  if (has_concrete(sec)) v.insert(v.end(), {wall_concrete().line(), line("size", {size})});
  return v;
}

}  // namespace
