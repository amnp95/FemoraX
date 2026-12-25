// Reference driver for OpenSees' ASDShellQ4 and ASDShellT3 with a LayeredShellFiberSection whose bars yield (FemoraX's
// FourNodeShell and ThreeNodeShell with a LayeredShellSection): single elements in a real Domain.
//
//   layered_shell_element <out_dir>
//
// Each element (a skew quad, a warped quad with -local, a skew triangle with -local: without it OpenSees' angle between the
// element's and the section's axes, the arc cosine of 1 less a rounding, is about 1e-8; sections "wall", "skew" and "concrete"
// of layered_sections.hpp) is
// taken through 60 steps of growing membrane and bending cycles plus an irregular field, one commit a step (with concrete ten,
// the displacements u' + (u - u') j / 10 between those of two rows: in larger steps a softening layer can be without stress
// through its thickness at several strains).
//   <element>_<geometry>_<section>_path.txt      every step: the displacements u, the force f, and the force g of a second
//                                                element whose functions are called in the order of Newton's method
//   <element>_<geometry>_<section>_tangent.txt   every 10th step: a velocity v, the tangent K before the commit, the damping
//                                                force d for betaK and betaK0, the section resultants s
//
// f: update, getTangentStiff, getResistingForce repeated 12 times (200 with concrete, whose stiffness is the secant one), so
// ASDShellQ4's four internal modes are balanced. g: update, getResistingForce, getTangentStiff, 6 times: getTangentStiff clears the modes' residual (AGQIbeginGaussLoop) before the next
// update could use it, so they stay out of balance (docs/deviations.md, "Shells").
//
// The section is OpenSees' own but for getInitialTangent, which here returns the untouched section's tangent (its own returns
// the current one).
//
// Built at a later OpenSees commit than most drivers (docs/dependencies.md): the file headers name it.

#include "driver_common.hpp"
#include "layered_sections.hpp"

#include <ASDShellQ4.h>
#include <ASDShellT3.h>
#include <Domain.h>
#include <DummyStream.h>
#include <Information.h>
#include <LayeredShellFiberSection.h>
#include <Matrix.h>
#include <Node.h>
#include <Response.h>
#include <Vector.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

extern Element* ops_TheActiveElement;

namespace {

const double pi = 3.14159265358979323846;

struct Q4Probe : ASDShellQ4 {
  using ASDShellQ4::ASDShellQ4;
  using Element::getRayleighDampingForces;
};
struct T3Probe : ASDShellT3 {
  using ASDShellT3::ASDShellT3;
  using Element::getRayleighDampingForces;
};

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
  const Matrix& getInitialTangent() override { return K0; }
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

std::vector<std::string> names(const std::string& prefix, int n) {
  std::vector<std::string> v;
  for (int i = 0; i < n; ++i) v.push_back(prefix + std::to_string(i));
  return v;
}
void append(std::vector<double>& row, const Vector& v) {
  for (int i = 0; i < v.Size(); ++i) row.push_back(v(i));
}

const double betaK = 2e-3, betaK0 = 5e-4;

template <class Probe, class Make>
int write_element(const std::string& out, const std::string& element, int ngp, const Geometry& g, const Sec& sec,
                  const Make& make) {
  const int nn = static_cast<int>(g.x.size()), nd = 6 * nn;
  std::vector<double> coords;
  for (const Vec3& x : g.x)
    for (const double v : turned(x)) coords.push_back(v);
  // Two elements on nodes of their own: the first gives f, the second g.
  Domain domain;
  Layered section(sec);
  Vector axis(3);
  const Vec3 a = turned(g.axis);
  for (int i = 0; i < 3; ++i) axis(i) = a[i];
  Probe* e[2];
  for (int k = 0; k < 2; ++k) {
    for (int n = 0; n < nn; ++n)
      domain.addNode(new Node(10 * k + n + 1, 6, coords[3 * n], coords[3 * n + 1], coords[3 * n + 2]));
    e[k] = make(k + 1, 10 * k, section, axis);
    domain.addElement(e[k]);
  }
  e[0]->setRayleighDampingFactors(0.0, betaK, betaK0, 0.0);

  std::vector<std::string> header = {"element " + element, "geometry " + g.name, "section " + sec.name,
                                     line("coords", coords), line("axis", {a[0], a[1], a[2]})};
  for (const auto& l : section_lines(sec, e[0]->getCharacteristicLength())) header.push_back(l);
  header.push_back(line("rayleigh", {0.0, betaK, betaK0, 0.0}));
  const std::string base = out + "/" + element + "_" + g.name + "_" + sec.name;
  std::vector<std::string> cols = {"step"};
  for (const char* p : {"u", "f", "g"})
    for (const auto& c : names(p, nd)) cols.push_back(c);
  refdrv::Writer path(base + "_path.txt", header, cols);
  cols = {"step"};
  for (const auto& c : names("v", nd)) cols.push_back(c);
  for (const auto& c : names("K", nd * nd)) cols.push_back(c);
  for (const auto& c : names("d", nd)) cols.push_back(c);
  for (const auto& c : names("s", 8 * ngp)) cols.push_back(c);
  refdrv::Writer tangent(base + "_tangent.txt", header, cols);
  DummyStream stream;
  const char* argv[1] = {"stresses"};
  std::unique_ptr<Response> stresses(e[0]->setResponse(argv, 1, stream));

  refdrv::Lcg rng(20261225);
  const Field membrane = smooth(g, {3e-3, -4e-3, 8e-3}, {0, 0, 0}), bending = smooth(g, {0, 0, 0}, {0.06, -0.04, 0.05});
  Field irregular(static_cast<std::size_t>(nd));
  for (int i = 0; i < nd; ++i) irregular[static_cast<std::size_t>(i)] = (i % 6 < 3 ? 1.5e-3 : 5e-3) * rng.symmetric();
  const int parts = has_concrete(sec) ? 10 : 1, repeats = has_concrete(sec) ? 200 : 12;
  std::vector<double> last(static_cast<std::size_t>(nd), 0.0);
  for (int k = 1; k <= 60; ++k) {
    const double grow = k / 60.0, t = 2.0 * pi * k;
    const double m = grow * std::sin(t / 20.0), b = grow * std::sin(t / 15.0 + 0.4), r = grow * std::cos(t / 12.0);
    std::vector<double> row = {static_cast<double>(k)};
    for (int i = 0; i < nd; ++i) {
      const auto j = static_cast<std::size_t>(i);
      row.push_back(m * membrane[j] + b * bending[j] + r * irregular[j]);
    }
    std::vector<double> v;
    for (int i = 0; i < nd; ++i) v.push_back((i % 6 < 3 ? 0.1 : 0.3) * rng.symmetric());
    for (int part = 1; part <= parts; ++part) {
      if (part > 1)
        for (Element* one : e) one->commitState();
      for (int q = 0; q < 2; ++q)
        for (int n = 0; n < nn; ++n) {
          Vector du(6), dv(6);
          for (int i = 0; i < 6; ++i) {
            const auto j = static_cast<std::size_t>(6 * n + i);
            du(i) = part == parts ? row[1 + j] : last[j] + (row[1 + j] - last[j]) * part / parts;
            dv(i) = v[j];
          }
          domain.getNode(10 * q + n + 1)->setTrialDisp(du);
          domain.getNode(10 * q + n + 1)->setTrialVel(dv);
        }
      ops_TheActiveElement = e[0];
      for (int it = 0; it < repeats; ++it) {
        e[0]->update();
        e[0]->getTangentStiff();
        e[0]->getResistingForce();
      }
      ops_TheActiveElement = e[1];
      for (int it = 0; it < 6; ++it) {
        e[1]->update();
        e[1]->getResistingForce();
        e[1]->getTangentStiff();
      }
    }
    std::copy(row.begin() + 1, row.end(), last.begin());
    append(row, e[0]->getResistingForce());
    append(row, e[1]->getResistingForce());
    path.row(row);
    if (k % 10 == 0) {
      row = {static_cast<double>(k)};
      row.insert(row.end(), v.begin(), v.end());
      const Matrix K = e[0]->getTangentStiff();
      for (int i = 0; i < nd; ++i)
        for (int j = 0; j < nd; ++j) row.push_back(K(i, j));
      append(row, e[0]->getRayleighDampingForces());
      stresses->getResponse();
      append(row, stresses->getInformation().getData());
      tangent.row(row);
    }
    e[0]->commitState();
    e[1]->commitState();
  }
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: layered_shell_element <out_dir>\n");
    return 1;
  }
  const std::string out = argv[1];
  const std::vector<Geometry> quads = {{"skew", {{0, 0, 0}, {1.3, 0.2, 0}, {1.1, 1.4, 0}, {-0.2, 0.9, 0}}, {0, 0, 0}},
                                       {"warped", {{0, 0, 0}, {1.3, 0.2, 0.1}, {1.1, 1.4, -0.05}, {-0.2, 0.9, 0.15}}, {0.3, 1, 0.2}}};
  const Geometry triangle = {"skew", {{0, 0, 0}, {1.3, 0.2, 0}, {0.4, 1.4, 0}}, {0.3, 1, 0.2}};
  int files = 0;
  const std::vector<Sec> all = sections();
  for (const Sec& s : all) {
    if (s.name == "elastic") continue;
    for (const Geometry& g : quads)
      files += write_element<Q4Probe>(out, "LayeredShellQ4", 4, g, s, [](int tag, int n, SectionForceDeformation& sec, const Vector& a) {
        return new Q4Probe(tag, n + 1, n + 2, n + 3, n + 4, &sec, a);
      });
    files += write_element<T3Probe>(out, "LayeredShellT3", 3, triangle, s, [](int tag, int n, SectionForceDeformation& sec, const Vector& a) {
      return new T3Probe(tag, n + 1, n + 2, n + 3, &sec, a);
    });
  }
  std::printf("layered_shell_element: %d files in %s\n", files, out.c_str());
  return 0;
}
