// Reference driver for OpenSees' ASDConcrete3DMaterial (FemoraX's PlasticDamageConcrete), made by its own command
// `nDMaterial ASDConcrete3D` (concretes.hpp).
//
//   concrete_material <out_dir>
//
// PlasticDamageConcrete_<concrete>_laws.txt: the points of the hardening laws (total strain, stress, effective stress) in an
// element of each size (columns size, law 0 tension / 1 compression, x, y, q; size 0: no element, the laws as made).
// PlasticDamageConcrete_<concrete>_<path>.txt: the material alone along strain paths (cracking and closing, crushing, shear
// under compression with cracks in both directions, a random walk): the strain, the stress and the tangent, one commit a step,
// every 7th step first a thrown-away trial.
//
// Built at a later OpenSees commit than most drivers (docs/dependencies.md): the file headers name it.

#include "concretes.hpp"
#include "driver_common.hpp"

#include <DummyStream.h>
#include <Information.h>
#include <Matrix.h>
#include <Response.h>
#include <Vector.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <utility>

extern Element* ops_TheActiveElement;

namespace {

const double pi = 3.14159265358979323846;

using E6 = std::array<double, 6>;
using Path = std::vector<E6>;  // 11 22 33 12 23 31, in 1e-4

Path crack() {  // tension mostly along one axis, back into compression, again further
  Path p;
  for (const double a : {2.0, 6.0, 15.0})
    for (int k = 1; k <= 30; ++k) {
      const double x = a * std::sin(2 * pi * k / 30.0);
      p.push_back({x, -0.15 * x, -0.1 * x, 0, 0, 0});
    }
  return p;
}
Path crush() {
  Path p;
  for (const double a : {8.0, 20.0, 50.0})
    for (int k = 1; k <= 30; ++k) {
      const double x = -a * std::sin(pi * k / 30.0);
      p.push_back({-0.25 * x, x, -0.3 * x, 0.1 * x, 0, 0});
    }
  return p;
}
Path shear() {
  Path p;
  for (int k = 1; k <= 5; ++k) p.push_back({0, -0.6 * k, 0, 0, 0, 0});
  for (const double a : {4.0, 12.0, 30.0})
    for (int k = 1; k <= 30; ++k) {
      const double x = a * std::sin(2 * pi * k / 30.0);
      p.push_back({0.1 * std::fabs(x), -3.0 + 0.1 * std::fabs(x), 0, x, 0.05 * x, 0.1 * a});
    }
  return p;
}
Path walk() {
  Path p;
  refdrv::Lcg rng(20261226);
  E6 e{}, d{};
  for (int k = 0; k < 90; ++k) {
    if (k % 6 == 0)
      for (auto& x : d) x = 0.8 * rng.symmetric();
    if (k % 18 == 12)
      for (auto& x : d) x = -2.0 * x;
    for (std::size_t i = 0; i < 6; ++i) e[i] += d[i] * (1.0 + 0.2 * rng.symmetric());
    p.push_back(e);
  }
  return p;
}

void write_laws(const std::string& out, const Concrete& c, int tag) {
  refdrv::Writer w(out + "/PlasticDamageConcrete_" + c.name + "_laws.txt", {"concrete_case " + c.name, c.line()},
                   {"size", "law", "x", "y", "q"});
  std::vector<double> sizes = {0.0};
  if (c.lch_ref > 0.0)
    for (const double f : {0.25, 1.0, 2.5, 40.0}) sizes.push_back(f * c.lch_ref);
  for (const double size : sizes) {
    std::unique_ptr<NDMaterial> m(c.make(tag));
    Sized element;
    element.size = size > 0.0 ? size : c.lch_ref;
    ops_TheActiveElement = &element;
    m->setTrialStrain(Vector(6));
    DummyStream stream;
    for (int law = 0; law < 2; ++law) {
      std::vector<Vector> v;
      for (const char* what : {law == 0 ? "Te" : "Ce", law == 0 ? "Ts" : "Cs", law == 0 ? "Tq" : "Cq"}) {
        const char* argv[1] = {what};
        std::unique_ptr<Response> r(m->setResponse(argv, 1, stream));
        r->getResponse();
        v.push_back(r->getInformation().getData());
      }
      for (int i = 0; i < v[0].Size(); ++i) w.row({size, static_cast<double>(law), v[0](i), v[1](i), v[2](i)});
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: concrete_material <out_dir>\n");
    return 1;
  }
  const std::string out = argv[1];
  const std::vector<std::pair<std::string, std::function<Path()>>> paths = {
      {"crack", crack}, {"crush", crush}, {"shear", shear}, {"walk", walk}};
  int tag = 0;
  for (const Concrete& c : concretes()) {
    write_laws(out, c, ++tag);
    for (const auto& [name, make] : paths) {
      std::unique_ptr<NDMaterial> m(c.make(tag));
      Sized element;
      element.size = 2.0 * c.lch_ref;
      ops_TheActiveElement = &element;
      std::vector<std::string> cols = {"step"};
      for (int i = 0; i < 6; ++i) cols.push_back("e" + std::to_string(i));
      for (int i = 0; i < 6; ++i) cols.push_back("s" + std::to_string(i));
      for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) cols.push_back("C" + std::to_string(i) + std::to_string(j));
      refdrv::Writer w(out + "/PlasticDamageConcrete_" + c.name + "_" + name + ".txt",
                       {"concrete_case " + c.name, "path " + name, c.line(), "size " + Concrete::text(element.size)}, cols);
      Vector e(6);
      const Path path = make();
      for (std::size_t k = 0; k < path.size(); ++k) {
        if (k % 7 == 6) {
          for (std::size_t i = 0; i < 6; ++i) e(static_cast<int>(i)) = 1e-4 * (-1.7 * path[k][i] + 0.3);
          m->setTrialStrain(e);
          m->getStress();
          m->revertToLastCommit();
        }
        for (std::size_t i = 0; i < 6; ++i) e(static_cast<int>(i)) = 1e-4 * path[k][i];
        if (m->setTrialStrain(e) != 0) {
          std::fprintf(stderr, "setTrialStrain failed at step %zu\n", k);
          return 1;
        }
        std::vector<double> row = {static_cast<double>(k)};
        for (int i = 0; i < 6; ++i) row.push_back(e(i));
        const Vector& s = m->getStress();
        for (int i = 0; i < 6; ++i) row.push_back(s(i));
        const Matrix& C = m->getTangent();
        for (int i = 0; i < 6; ++i)
          for (int j = 0; j < 6; ++j) row.push_back(C(i, j));
        w.row(row);
        m->commitState();
      }
    }
  }
  std::printf("concrete_material: %zu concretes in %s\n", concretes().size(), out.c_str());
  return 0;
}
