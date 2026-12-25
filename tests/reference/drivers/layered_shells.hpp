#pragma once

// What the drivers layered_shell_element and damped_shell_element share: a layered section whose initial tangent is the untouched
// section's, elements turned in space, and smooth fields of membrane strain and curvature.

#include "layered_sections.hpp"

#include <LayeredShellFiberSection.h>
#include <Matrix.h>
#include <Vector.h>

#include <array>
#include <cmath>
#include <string>
#include <vector>

extern Element* ops_TheActiveElement;

namespace {

// True while an element without drilling stiffness joins its domain: ASDShellQ4 takes that stiffness from the sections' initial
// shear stiffness, component (2, 2), at that moment and never again.
bool without_drilling = false;
const Matrix& initial_tangent(const Matrix& K0) {
  static Matrix K(8, 8);
  K = K0;
  if (without_drilling) K(2, 2) = 0.0;
  return K;
}

struct Layered : LayeredShellFiberSection {
  const Sec& sec;
  Matrix K0;
  explicit Layered(const Sec& s) : Layered(s, Stack(s)) {}
  Layered(const Sec& s, Stack&& st) : LayeredShellFiberSection(1, st.size(), st.thickness.data(), st.of_layer.data()), sec(s) {
    Stack fresh(s);  // another section: a concrete takes the size of the element that is active when it is first called
    LayeredShellFiberSection other(1, fresh.size(), fresh.thickness.data(), fresh.of_layer.data());
    Element* active = ops_TheActiveElement;  // the element that is being made, still without nodes
    ops_TheActiveElement = nullptr;
    other.setTrialSectionDeformation(Vector(8));
    ops_TheActiveElement = active;
    K0 = other.getSectionTangent();
  }
  SectionForceDeformation* getCopy() override { return new Layered(sec); }
  const Matrix& getInitialTangent() override { return initial_tangent(K0); }
};

using Vec3 = std::array<double, 3>;
using Field = std::vector<double>;

// v turned about the axis (1, 2, 3) by 40 degrees.
Vec3 turned(const Vec3& p) {
  const double n = std::sqrt(14.0), a[3] = {1 / n, 2 / n, 3 / n}, c = std::cos(0.7), s = std::sin(0.7);
  const double d = a[0] * p[0] + a[1] * p[1] + a[2] * p[2];
  const Vec3 cross = {a[1] * p[2] - a[2] * p[1], a[2] * p[0] - a[0] * p[2], a[0] * p[1] - a[1] * p[0]};
  Vec3 q;
  for (int i = 0; i < 3; ++i) q[i] = c * p[i] + s * cross[i] + (1 - c) * d * a[i];
  return q;
}

struct Geometry {
  std::string name;
  std::vector<Vec3> x;  // before turning
  Vec3 axis;            // -local, zero: none
};

// The nodal values in space of membrane strains e (xx, yy, xy) and curvatures k (w = -(k0 x^2 + k1 y^2)/2 - k2 x y) in the
// element's plane, without transverse shears.
Field smooth(const Geometry& g, const Vec3& e, const Vec3& k) {
  Field u;
  for (const Vec3& x : g.x) {
    const double wx = -k[0] * x[0] - k[2] * x[1], wy = -k[1] * x[1] - k[2] * x[0];
    const Vec3 t = {e[0] * x[0] + 0.5 * e[2] * x[1], e[1] * x[1] + 0.5 * e[2] * x[0],
                    -0.5 * (k[0] * x[0] * x[0] + k[1] * x[1] * x[1]) - k[2] * x[0] * x[1]};
    const Vec3 r = {wy, -wx, 0.0};
    for (const Vec3& v : {turned(t), turned(r)}) u.insert(u.end(), v.begin(), v.end());
  }
  return u;
}

const std::vector<Geometry> kQuads = {{"skew", {{0, 0, 0}, {1.3, 0.2, 0}, {1.1, 1.4, 0}, {-0.2, 0.9, 0}}, {0, 0, 0}},
                                      {"warped", {{0, 0, 0}, {1.3, 0.2, 0.1}, {1.1, 1.4, -0.05}, {-0.2, 0.9, 0.15}}, {0.3, 1, 0.2}}};
const Geometry kTriangle = {"skew", {{0, 0, 0}, {1.3, 0.2, 0}, {0.4, 1.4, 0}}, {0.3, 1, 0.2}};

}  // namespace
