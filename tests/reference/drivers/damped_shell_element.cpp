// Reference driver for Uniform damping in OpenSees' ASDShellQ4 and ASDShellT3 (FemoraX's FourNodeShell and ThreeNodeShell with a
// UniformDampedShellSection): single elements in a real Domain with an elastic section and with layered ones whose bars yield
// and whose concrete cracks.
//
//   damped_shell_element <out_dir>
//
// Each element is taken through 60 steps of 0.01 s of growing membrane and bending cycles plus an irregular field with
// `damping Uniform` 5 % over 0.5-20 Hz from 0.1 s to 0.5 s: ten steps that the filters only follow, forty damped ones, ten after
// it stopped. One commit a step; with concrete ten, as in layered_shell_element (the time step then 0.001 s).
//   Damped<element>_<geometry>_<section>_path.txt      every step: the time, the displacements u, the force f, and r, the part of f
//                                                      that comes from the quad's drilling stiffness, which OpenSees does not
//                                                      damp (f less the force of a twin without it; zero for T3)
//   Damped<element>_<geometry>_<section>_tangent.txt   every 10th step: a velocity v, the tangent K, its drilling part Kr, the
//                                                      Rayleigh damping force d for betaK and betaK0, its drilling part dr
//
// Built at a later OpenSees commit than most drivers (docs/dependencies.md): the file headers name it.

#include "driver_common.hpp"
#include "layered_shells.hpp"

#include <ASDShellQ4.h>
#include <ASDShellT3.h>
#include <Domain.h>
#include <ElasticMembranePlateSection.h>
#include <Matrix.h>
#include <Node.h>
#include <UniformDamping.h>
#include <Vector.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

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

std::vector<std::string> names(const std::string& prefix, int n) {
  std::vector<std::string> v;
  for (int i = 0; i < n; ++i) v.push_back(prefix + std::to_string(i));
  return v;
}

const double betaK = 2e-3, betaK0 = 5e-4;
const double ratio = 0.05, f1 = 0.5, f2 = 20.0, ta = 0.1, td = 0.5, step_size = 0.01;

struct Slab : ElasticMembranePlateSection {
  Slab() : ElasticMembranePlateSection(1, 3.0e7, 0.2, 0.2, 2.4, 0.7) {}
  SectionForceDeformation* getCopy() override { return new Slab; }
  const Matrix& getInitialTangent() override { return initial_tangent(ElasticMembranePlateSection::getInitialTangent()); }
};

// make(tag, first node). twins 2: the second one without drilling stiffness. params: the header's lines of the section for an
// element of a size.
using Params = std::function<std::vector<std::string>(double)>;
template <class Probe, class Make>
int write_element(const std::string& out, const std::string& element, const Geometry& g, const std::string& section,
                  const Params& params, bool concrete, int twins, const Make& make) {
  const int nn = static_cast<int>(g.x.size()), nd = 6 * nn;
  std::vector<double> coords;
  for (const Vec3& x : g.x)
    for (const double v : turned(x)) coords.push_back(v);
  Domain domain;
  Vector axis(3);
  const Vec3 a = turned(g.axis);
  for (int i = 0; i < 3; ++i) axis(i) = a[i];
  UniformDamping damping(1, 2.0 * ratio, f1, f2, ta, td, nullptr);  // the command passes 2 x ratio
  Probe* e[2] = {nullptr, nullptr};
  for (int k = 0; k < twins; ++k) {
    for (int n = 0; n < nn; ++n)
      domain.addNode(new Node(10 * k + n + 1, 6, coords[3 * n], coords[3 * n + 1], coords[3 * n + 2]));
    e[k] = make(k + 1, 10 * k, axis);
    without_drilling = k == 1;
    domain.addElement(e[k]);
    without_drilling = false;
    e[k]->setDamping(&domain, &damping);
    e[k]->setRayleighDampingFactors(0.0, betaK, betaK0, 0.0);
  }
  std::vector<std::string> header = {"element " + element, "geometry " + g.name, "section " + section, line("coords", coords),
                                     line("axis", {a[0], a[1], a[2]})};
  for (const auto& l : params(e[0]->getCharacteristicLength())) header.push_back(l);
  header.push_back(line("rayleigh", {0.0, betaK, betaK0, 0.0}));
  header.push_back(line("uniform", {ratio, f1, f2, ta, td}));
  const std::string base = out + "/Damped" + element + "_" + g.name + "_" + section;
  std::vector<std::string> cols = {"step", "time"};
  for (const char* p : {"u", "f", "r"})
    for (const auto& c : names(p, nd)) cols.push_back(c);
  refdrv::Writer path(base + "_path.txt", header, cols);
  cols = {"step"};
  for (const auto& c : names("v", nd)) cols.push_back(c);
  for (const char* p : {"K", "Kr"})
    for (const auto& c : names(p, nd * nd)) cols.push_back(c);
  for (const char* p : {"d", "dr"})
    for (const auto& c : names(p, nd)) cols.push_back(c);
  refdrv::Writer tangent(base + "_tangent.txt", header, cols);

  refdrv::Lcg rng(20261226);
  const Field membrane = smooth(g, {3e-3, -4e-3, 8e-3}, {0, 0, 0}), bending = smooth(g, {0, 0, 0}, {0.06, -0.04, 0.05});
  Field irregular(static_cast<std::size_t>(nd));
  for (int i = 0; i < nd; ++i) irregular[static_cast<std::size_t>(i)] = (i % 6 < 3 ? 1.5e-3 : 5e-3) * rng.symmetric();
  const int parts = concrete ? 10 : 1;
  std::vector<double> last(static_cast<std::size_t>(nd), 0.0);
  // The vector of the first element and its difference from the twin's.
  const auto with_twin = [&](std::vector<double>& row, const std::function<Vector(Probe*)>& of) {
    const Vector whole = of(e[0]), rest = twins == 2 ? of(e[1]) : whole;
    for (int i = 0; i < nd; ++i) row.push_back(whole(i));
    for (int i = 0; i < nd; ++i) row.push_back(whole(i) - rest(i));
  };
  for (int k = 1; k <= 60; ++k) {
    const double grow = k / 60.0, t = 2.0 * pi * k;
    const double m = grow * std::sin(t / 20.0), b = grow * std::sin(t / 15.0 + 0.4), r = grow * std::cos(t / 12.0);
    std::vector<double> row = {static_cast<double>(k), 0.0};
    for (int i = 0; i < nd; ++i) {
      const auto j = static_cast<std::size_t>(i);
      row.push_back(m * membrane[j] + b * bending[j] + r * irregular[j]);
    }
    std::vector<double> v;
    for (int i = 0; i < nd; ++i) v.push_back((i % 6 < 3 ? 0.1 : 0.3) * rng.symmetric());
    for (int part = 1; part <= parts; ++part) {
      const double dt = step_size / parts, before = ((k - 1) * parts + part - 1) * dt, now = ((k - 1) * parts + part) * dt;
      domain.setCommittedTime(before);
      domain.setCurrentTime(now);
      row[1] = now;
      for (int q = 0; q < twins; ++q) {
        if (part > 1) e[q]->commitState();
        for (int n = 0; n < nn; ++n) {
          Vector du(6), dv(6);
          for (int i = 0; i < 6; ++i) {
            const auto j = static_cast<std::size_t>(6 * n + i);
            du(i) = part == parts ? row[2 + j] : last[j] + (row[2 + j] - last[j]) * part / parts;
            dv(i) = v[j];
          }
          domain.getNode(10 * q + n + 1)->setTrialDisp(du);
          domain.getNode(10 * q + n + 1)->setTrialVel(dv);
        }
        ops_TheActiveElement = e[q];
        for (int it = 0; it < (concrete ? 200 : 12); ++it) {  // the quad's internal modes (layered_shell_element)
          e[q]->update();
          e[q]->getTangentStiff();
          e[q]->getResistingForce();
        }
      }
    }
    std::copy(row.begin() + 2, row.end(), last.begin());
    with_twin(row, [](Probe* one) { return Vector(one->getResistingForce()); });
    path.row(row);
    if (k % 10 == 5) {
      row = {static_cast<double>(k)};
      row.insert(row.end(), v.begin(), v.end());
      const Matrix K = e[0]->getTangentStiff();
      Matrix rest(K);
      if (twins == 2) rest = e[1]->getTangentStiff();
      for (int i = 0; i < nd * nd; ++i) row.push_back(K(i / nd, i % nd));
      for (int i = 0; i < nd * nd; ++i) row.push_back(K(i / nd, i % nd) - rest(i / nd, i % nd));
      with_twin(row, [](Probe* one) { return Vector(one->getRayleighDampingForces()); });
      tangent.row(row);
    }
    for (int q = 0; q < twins; ++q) e[q]->commitState();
  }
  return 2;
}

int write_shapes(const std::string& out, const std::string& name, const Params& params, bool concrete, SectionForceDeformation& section) {
  int files = 0;
  if (!concrete)  // the quad's modes take OpenSees hundreds of passes a step there, and FemoraX's own tests cover them
    files += write_element<Q4Probe>(out, "ShellQ4", kQuads[1], name, params, concrete, 2, [&](int tag, int n, const Vector& a) {
      return new Q4Probe(tag, n + 1, n + 2, n + 3, n + 4, &section, a);
    });
  files += write_element<T3Probe>(out, "ShellT3", kTriangle, name, params, concrete, 1, [&](int tag, int n, const Vector& a) {
    return new T3Probe(tag, n + 1, n + 2, n + 3, &section, a);
  });
  return files;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: damped_shell_element <out_dir>\n");
    return 1;
  }
  const std::string out = argv[1];
  Slab slab;
  int files = write_shapes(out, "slab", [](double) { return std::vector<std::string>{line("params", {3.0e7, 0.2, 0.2, 2.4, 0.7})}; },
                           false, slab);
  for (const Sec& s : sections()) {
    if (s.name != "wall" && s.name != "concrete") continue;
    Layered section(s);
    files += write_shapes(out, s.name, [&](double size) { return section_lines(s, size); }, has_concrete(s), section);
  }
  std::printf("damped_shell_element: %d files in %s\n", files, out.c_str());
  return 0;
}
