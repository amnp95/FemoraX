// Reference driver for OpenSees FourNodeTetrahedron and TenNodeTetrahedron (and its Std node order): single elements in
// a real Domain.
//
//   tetrahedron_element <out_dir>
//
// For each geometry x material x displacement/velocity field it records
//   f   getResistingForce()          (internal force with the body force)
//   K   getTangentStiff()
//   K0  getInitialStiff()
//   d   getRayleighDampingForces()
// and, once per geometry x material, the mass matrix (getMass()).
//
// Output: <out_dir>/<element>_<geometry>_<material>_state.txt and ..._mass.txt, element FourNodeTetrahedron,
// TenNodeTetrahedron or TenNodeTetrahedronStd (format: driver_common.hpp; vectors and matrices flattened row-major).
//
// Built at a later OpenSees commit than the other drivers (docs/dependencies.md): the file headers name it.

#include "driver_common.hpp"

#include <Domain.h>
#include <ElasticIsotropicMaterial.h>
#include <FourNodeTetrahedron.h>
#include <Matrix.h>
#include <Node.h>
#include <TenNodeTetrahedron.h>
#include <Vector.h>

#include <array>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

// Element::getRayleighDampingForces (protected in OpenSees) made callable. Nothing else changes.
struct Tet4Probe : FourNodeTetrahedron {
  using FourNodeTetrahedron::FourNodeTetrahedron;
  using Element::getRayleighDampingForces;
};
struct Tet10Probe : TenNodeTetrahedron {
  using TenNodeTetrahedron::TenNodeTetrahedron;
  using Element::getRayleighDampingForces;
};

using Coords = std::vector<std::array<double, 3>>;
using Field = std::vector<double>;

struct Geometry {
  std::string name;
  Coords x;  // the four corners, then the edge nodes 1-2, 2-3, 3-1, 1-4, 3-4, 2-4
};

struct Mat {
  std::string name;
  double E, nu, rho;
};

Coords with_edges(Coords x, double curve) {
  const int edges[6][2] = {{0, 1}, {1, 2}, {2, 0}, {0, 3}, {2, 3}, {1, 3}};
  refdrv::Lcg rng(303);
  for (const auto& e : edges) {
    std::array<double, 3> m;
    for (int i = 0; i < 3; ++i) m[i] = 0.5 * (x[e[0]][i] + x[e[1]][i]) + (curve > 0 ? curve * rng.symmetric() : 0.0);
    x.push_back(m);
  }
  return x;
}

std::vector<std::pair<Field, Field>> fields(const Coords& x) {
  refdrv::Lcg rng(404);
  auto random = [&](double amp) {
    Field f(3 * x.size());
    for (auto& v : f) v = amp * rng.symmetric();
    return f;
  };
  std::vector<std::pair<Field, Field>> out;
  auto add = [&](const Field& u, double amp) { out.emplace_back(u, random(amp)); };
  add(Field(3 * x.size(), 0.0), 1e-2);
  // Constant strain: u = A x.
  const double A[3][3] = {{1e-3, 2e-4, -3e-4}, {5e-4, -7e-4, 1e-4}, {-2e-4, 3e-4, 4e-4}};
  Field lin(3 * x.size());
  for (std::size_t n = 0; n < x.size(); ++n)
    for (int i = 0; i < 3; ++i) lin[3 * n + i] = A[i][0] * x[n][0] + A[i][1] * x[n][1] + A[i][2] * x[n][2];
  add(lin, 1e-2);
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

std::string fmt(const char* key, const double* v, int n) {
  std::string s = key;
  char buf[40];
  for (int i = 0; i < n; ++i) {
    std::snprintf(buf, sizeof(buf), " %.17g", v[i]);
    s += buf;
  }
  return s;
}

const double b[3] = {0.5, -1.0, -19.9};
const double damping[4] = {0.7, 2e-3, 5e-4, 1e-4};  // alphaM betaK betaK0 betaKc

template <class Probe, class Make>
int write_element(const std::string& out, const std::string& element, const Geometry& g, const Mat& m, const Make& make) {
  const int nn = static_cast<int>(g.x.size()), nd = 3 * nn;
  Domain domain;
  for (int n = 0; n < nn; ++n) domain.addNode(new Node(n + 1, 3, g.x[n][0], g.x[n][1], g.x[n][2]));
  ElasticIsotropicMaterial mat(1, m.E, m.nu, m.rho);
  Probe* e = make(mat);
  domain.addElement(e);
  e->setRayleighDampingFactors(damping[0], damping[1], damping[2], damping[3]);

  std::vector<double> coords;
  for (const auto& p : g.x) coords.insert(coords.end(), p.begin(), p.end());
  char params[256];
  std::snprintf(params, sizeof(params), "params E %.17g nu %.17g rho %.17g", m.E, m.nu, m.rho);
  const std::vector<std::string> header = {
      "element " + element, params, fmt("coords", coords.data(), nd), fmt("body_force", b, 3),
      fmt("rayleigh", damping, 4), "geometry " + g.name, "material " + m.name};
  const std::string base = out + "/" + element + "_" + g.name + "_" + m.name;
  {
    refdrv::Writer w(base + "_mass.txt", header, names("M", nd * nd));
    std::vector<double> row;
    append(row, e->getMass());
    w.row(row);
  }
  std::vector<std::string> cols = {"field"};
  for (const char* p : {"u", "v", "f"})
    for (const auto& c : names(p, nd)) cols.push_back(c);
  for (const auto& c : names("K", nd * nd)) cols.push_back(c);
  for (const auto& c : names("K0_", nd * nd)) cols.push_back(c);
  for (const auto& c : names("d", nd)) cols.push_back(c);
  refdrv::Writer w(base + "_state.txt", header, cols);
  int k = 0;
  for (const auto& [uf, vf] : fields(g.x)) {
    for (int n = 0; n < nn; ++n) {
      Vector u(3), v(3);
      for (int i = 0; i < 3; ++i) {
        u(i) = uf[3 * n + i];
        v(i) = vf[3 * n + i];
      }
      domain.getNode(n + 1)->setTrialDisp(u);
      domain.getNode(n + 1)->setTrialVel(v);
    }
    e->update();
    std::vector<double> row = {static_cast<double>(k++)};
    row.insert(row.end(), uf.begin(), uf.end());
    row.insert(row.end(), vf.begin(), vf.end());
    append(row, e->getResistingForce());
    append(row, e->getTangentStiff());
    append(row, e->getInitialStiff());
    append(row, e->getRayleighDampingForces());
    w.row(row);
  }
  return 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: tetrahedron_element <out_dir>\n");
    return 1;
  }
  const std::string out = argv[1];
  const Coords unit = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
  const Coords skew = {{3.2, -1.1, -4.0}, {4.9, -0.6, -3.7}, {3.0, 0.9, -4.3}, {3.9, 0.2, -2.6}};
  const std::vector<Geometry> straight = {{"unit", with_edges(unit, 0)}, {"skew", with_edges(skew, 0)}};
  std::vector<Geometry> tens = straight;
  tens.push_back({"curved", with_edges(skew, 0.08)});
  const std::vector<Mat> materials = {{"dense_ottawa", 377000.0, 0.3, 2.0285},
                                      {"nearly_incompressible", 3.0e4, 0.499, 2.4}};
  int files = 0;
  for (const auto& m : materials) {
    for (const auto& g : straight) {
      const Geometry corners = {g.name, Coords(g.x.begin(), g.x.begin() + 4)};
      files += write_element<Tet4Probe>(out, "FourNodeTetrahedron", corners, m, [](NDMaterial& mat) {
        return new Tet4Probe(1, 1, 2, 3, 4, mat, b[0], b[1], b[2]);
      });
    }
    for (const auto& g : tens)
      files += write_element<Tet10Probe>(out, "TenNodeTetrahedron", g, m, [](NDMaterial& mat) {
        return new Tet10Probe(1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, mat, b[0], b[1], b[2]);
      });
  }
  // The Std order: the last two nodes swapped.
  Geometry std_order = tens.back();
  std::swap(std_order.x[8], std_order.x[9]);
  files += write_element<Tet10Probe>(out, "TenNodeTetrahedronStd", std_order, materials[0], [](NDMaterial& mat) {
    return new Tet10Probe(1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, mat, b[0], b[1], b[2], false, true);
  });
  std::printf("wrote %d files to %s\n", files, out.c_str());
  return 0;
}
