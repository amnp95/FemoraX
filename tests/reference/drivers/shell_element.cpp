// Reference driver for OpenSees ASDShellQ4 and ASDShellT3 (FemoraX's FourNodeShell and ThreeNodeShell): single elements in a
// real Domain with an ElasticMembranePlateSection, default options (small displacements, Q4's internal modes, T3's three
// points).
//
//   shell_element <out_dir>
//
// For each geometry x section x displacement/velocity field it records
//   f   getResistingForce()
//   K   getTangentStiff()
//   K0  getInitialStiff()
//   d   getRayleighDampingForces()
//   s   the "stresses" response: 8 section resultants per point (FXX FYY FXY MXX MYY MXY VXZ VYZ), in the section's axes
// and, once per geometry x section, the diagonal of the mass matrix (getMass()).
//
// Output: <out_dir>/<element>_<geometry>_<section>_state.txt and ..._mass.txt, element ASDShellQ4 or ASDShellT3 (format:
// driver_common.hpp; vectors and matrices flattened row-major).
//
// Built at a later OpenSees commit than the other drivers (docs/dependencies.md): the file headers name it.

#include "driver_common.hpp"

#include <ASDShellQ4.h>
#include <ASDShellT3.h>
#include <Domain.h>
#include <DummyStream.h>
#include <ElasticMembranePlateSection.h>
#include <Information.h>
#include <Matrix.h>
#include <Node.h>
#include <Response.h>
#include <Vector.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

// Element::getRayleighDampingForces (protected in OpenSees) made callable. Nothing else changes.
struct Q4Probe : ASDShellQ4 {
  using ASDShellQ4::ASDShellQ4;
  using Element::getRayleighDampingForces;
};
struct T3Probe : ASDShellT3 {
  using ASDShellT3::ASDShellT3;
  using Element::getRayleighDampingForces;
};

using Coords = std::vector<std::array<double, 3>>;
using Field = std::vector<double>;

struct Geometry {
  std::string name;
  Coords x;
};
struct Sec {
  std::string name;
  double E, nu, h, rho, Ep_mod;
};

// x turned about the axis (1, 2, 3) by 40 degrees and moved.
Coords turned(Coords x) {
  const double n = std::sqrt(14.0), a[3] = {1 / n, 2 / n, 3 / n}, c = std::cos(0.7), s = std::sin(0.7);
  for (auto& p : x) {
    const double d = a[0] * p[0] + a[1] * p[1] + a[2] * p[2];
    const std::array<double, 3> cross = {a[1] * p[2] - a[2] * p[1], a[2] * p[0] - a[0] * p[2], a[0] * p[1] - a[1] * p[0]};
    std::array<double, 3> q;
    for (int i = 0; i < 3; ++i) q[i] = c * p[i] + s * cross[i] + (1 - c) * d * a[i];
    p = {q[0] + 3.2, q[1] - 1.1, q[2] + 12.0};
  }
  return x;
}

std::vector<std::pair<Field, Field>> fields(const Coords& x) {
  refdrv::Lcg rng(505);
  const std::size_t n = 6 * x.size();
  auto random = [&](double amp) {
    Field f(n);
    for (auto& v : f) v = amp * rng.symmetric();
    return f;
  };
  std::vector<std::pair<Field, Field>> out;
  auto add = [&](const Field& u, double amp) { out.emplace_back(u, random(amp)); };
  // A small rigid motion: u = t + theta x r at every node, its rotations theta.
  const double t[3] = {1e-3, -2e-3, 5e-4}, w[3] = {3e-4, -1e-4, 2e-4};
  Field rigid(n);
  for (std::size_t a = 0; a < x.size(); ++a) {
    const auto& r = x[a];
    rigid[6 * a] = t[0] + w[1] * r[2] - w[2] * r[1];
    rigid[6 * a + 1] = t[1] + w[2] * r[0] - w[0] * r[2];
    rigid[6 * a + 2] = t[2] + w[0] * r[1] - w[1] * r[0];
    for (int i = 0; i < 3; ++i) rigid[6 * a + 3 + i] = w[i];
  }
  add(rigid, 1e-2);
  add(random(1e-4), 1e-3);
  add(random(1e-2), 1e-1);
  return out;
}

void append(std::vector<double>& row, const Vector& v) {
  for (int i = 0; i < v.Size(); ++i) row.push_back(v(i));
}
void append(std::vector<double>& row, const Matrix& m) {
  for (int i = 0; i < m.noRows(); ++i)
    for (int j = 0; j < m.noCols(); ++j) row.push_back(m(i, j));
}

std::vector<std::string> names(const std::string& prefix, int n) {
  std::vector<std::string> v;
  for (int i = 0; i < n; ++i) v.push_back(prefix + std::to_string(i));
  return v;
}

const double damping[4] = {0.7, 2e-3, 5e-4, 1e-4};  // alphaM betaK betaK0 betaKc

template <class Probe, class Make>
int write_element(const std::string& out, const std::string& element, int ngp, const Geometry& g, const Sec& s,
                  const Make& make) {
  const int nn = static_cast<int>(g.x.size()), nd = 6 * nn;
  Domain domain;
  for (int n = 0; n < nn; ++n) domain.addNode(new Node(n + 1, 6, g.x[n][0], g.x[n][1], g.x[n][2]));
  ElasticMembranePlateSection section(1, s.E, s.nu, s.h, s.rho, s.Ep_mod);
  Probe* e = make(section);
  domain.addElement(e);
  e->setRayleighDampingFactors(damping[0], damping[1], damping[2], damping[3]);

  std::string coords = "coords";
  char buf[256];
  for (const auto& p : g.x)
    for (double v : p) {
      std::snprintf(buf, sizeof(buf), " %.17g", v);
      coords += buf;
    }
  std::snprintf(buf, sizeof(buf), "params E %.17g nu %.17g h %.17g rho %.17g Ep_mod %.17g", s.E, s.nu, s.h, s.rho, s.Ep_mod);
  std::string params = buf;
  std::snprintf(buf, sizeof(buf), "rayleigh %.17g %.17g %.17g %.17g", damping[0], damping[1], damping[2], damping[3]);
  const std::vector<std::string> header = {"element " + element, params, coords, buf, "geometry " + g.name,
                                           "section " + s.name};
  const std::string base = out + "/" + element + "_" + g.name + "_" + s.name;
  {
    refdrv::Writer w(base + "_mass.txt", header, names("m", nd));
    std::vector<double> row;
    const Matrix& M = e->getMass();
    for (int i = 0; i < nd; ++i) {
      row.push_back(M(i, i));
      for (int j = 0; j < nd; ++j)
        if (i != j && M(i, j) != 0.0) std::fprintf(stderr, "%s: the mass is not diagonal\n", base.c_str());
    }
    w.row(row);
  }
  std::vector<std::string> cols = {"field"};
  for (const char* p : {"u", "v", "f"})
    for (const auto& c : names(p, nd)) cols.push_back(c);
  for (const auto& c : names("K", nd * nd)) cols.push_back(c);
  for (const auto& c : names("K0_", nd * nd)) cols.push_back(c);
  for (const auto& c : names("d", nd)) cols.push_back(c);
  for (const auto& c : names("s", 8 * ngp)) cols.push_back(c);
  refdrv::Writer w(base + "_state.txt", header, cols);
  DummyStream stream;
  const char* argv[1] = {"stresses"};
  std::unique_ptr<Response> stresses(e->setResponse(argv, 1, stream));
  int k = 0;
  for (const auto& [uf, vf] : fields(g.x)) {
    for (int n = 0; n < nn; ++n) {
      Vector u(6), v(6);
      for (int i = 0; i < 6; ++i) {
        u(i) = uf[6 * n + i];
        v(i) = vf[6 * n + i];
      }
      domain.getNode(n + 1)->setTrialDisp(u);
      domain.getNode(n + 1)->setTrialVel(v);
    }
    // Twice: Q4's internal modes follow the displacements of the call before (their matrices come from it).
    e->update();
    e->getResistingForce();
    e->update();
    std::vector<double> row = {static_cast<double>(k++)};
    row.insert(row.end(), uf.begin(), uf.end());
    row.insert(row.end(), vf.begin(), vf.end());
    append(row, e->getResistingForce());
    append(row, e->getTangentStiff());
    append(row, e->getInitialStiff());
    append(row, e->getRayleighDampingForces());
    stresses->getResponse();
    append(row, stresses->getInformation().getData());
    w.row(row);
  }
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: shell_element <out_dir>\n");
    return 1;
  }
  const std::string out = argv[1];
  const std::vector<Geometry> quads = {
      {"square", {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}},
      {"skew", turned({{0, 0, 0}, {1.3, 0.2, 0}, {1.1, 1.4, 0}, {-0.2, 0.9, 0}})},
      {"warped", turned({{0, 0, 0}, {1.3, 0.2, 0.1}, {1.1, 1.4, -0.05}, {-0.2, 0.9, 0.15}})}};
  const std::vector<Geometry> triangles = {{"right", {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}},
                                           {"skew", turned({{0, 0, 0}, {1.3, 0.2, 0}, {0.4, 1.4, 0}})}};
  const std::vector<Sec> sections = {{"slab", 3.0e7, 0.2, 0.2, 2.4, 1.0}, {"thin_cracked", 2.1e8, 0.3, 0.01, 7.85, 0.35}};
  const Vector no_axis(3);
  int files = 0;
  for (const auto& s : sections) {
    for (const auto& g : quads)
      files += write_element<Q4Probe>(out, "ASDShellQ4", 4, g, s, [&](SectionForceDeformation& sec) {
        return new Q4Probe(1, 1, 2, 3, 4, &sec, no_axis);
      });
    for (const auto& g : triangles)
      files += write_element<T3Probe>(out, "ASDShellT3", 3, g, s, [&](SectionForceDeformation& sec) {
        return new T3Probe(1, 1, 2, 3, &sec, no_axis);
      });
  }
  std::printf("wrote %d files to %s\n", files, out.c_str());
  return 0;
}
