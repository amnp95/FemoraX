// Reference driver for OpenSees' TwoNodeLink (FemoraX's Link3d): single links in a real Domain.
//
//   two_node_link <out_dir>
//
// Cases: a link of 1.7 m along a skew direction with every direction sprung (elastic, elastic-perfectly plastic, Steel01, Steel02
// laws) and shear distances of 0.3 on both transverse directions; the same with nodes at one place (length zero, axes given);
// a link of three springs on 3-DOF nodes at one place. Each goes through 120 steps of growing cycles in every direction at its
// own rhythm, one update and one commit a step. Every step records
//   u   the displacements (6-DOF layout),  f  getResistingForce(),  and every 10th step K  getTangentStiff() (else zeros).
// Output: <out_dir>/TwoNodeLink_<case>.txt (format: driver_common.hpp); the header has the nodes, the axes x and yp, the shear
// distance and, per spring, the direction, FemoraX's law number and its parameters as FemoraX packs them (10 values).
//
// Built at a later OpenSees commit than most drivers (docs/dependencies.md): the file headers name it.

#include "driver_common.hpp"

#include <Domain.h>
#include <ElasticMaterial.h>
#include <ElasticPPMaterial.h>
#include <ID.h>
#include <Matrix.h>
#include <Node.h>
#include <Steel01.h>
#include <Steel02.h>
#include <TwoNodeLink.h>
#include <Vector.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

const double pi = 3.14159265358979323846;

struct Spring {
  int direction, law;
  std::array<double, 10> v;
  std::unique_ptr<UniaxialMaterial> make(int tag) const {
    if (law == 1) return std::make_unique<Steel01>(tag, v[0], v[1], v[2], v[3], v[4], v[5], v[6]);
    if (law == 3) return std::make_unique<Steel02>(tag, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9]);
    if (law == 5) return std::make_unique<ElasticPPMaterial>(tag, v[0], v[1] / v[0]);
    return std::make_unique<ElasticMaterial>(tag, v[0]);
  }
};
struct Case {
  std::string name;
  int ndf;
  std::array<double, 3> xi, xj, x, yp;
  double shear;
  std::vector<Spring> springs;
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

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: two_node_link <out_dir>\n");
    return 2;
  }
  const std::string out = argv[1];
  const Spring slip{0, 5, {4.0e5, 900.0, -900.0, 0.0}}, shear{1, 1, {350.0, 1.5e5, 0.03, 0.0, 55.0, 0.0, 55.0}},
      yield{2, 3, {420.0, 2.0e5, 0.01, 18.0, 0.925, 0.15, 0.0, 1.0, 0.0, 1.0}}, twist{3, 0, {7.0e3, 7.0e3}},
      bend{4, 5, {9.0e3, 25.0, -25.0, 0.0}}, rock{5, 0, {2.0e4, 2.0e4}};
  const std::array<double, 3> xi = {1.0, 2.0, 0.5}, xj = {2.2, 2.9, 1.3};
  const std::array<double, 3> along = {xj[0] - xi[0], xj[1] - xi[1], xj[2] - xi[2]};
  const std::vector<Case> cases = {{"long", 6, xi, xj, along, {-0.3, 1.0, 0.2}, 0.3, {slip, shear, yield, twist, bend, rock}},
                                   {"zero", 6, xi, xi, {1.0, 0.4, -0.2}, {-0.3, 1.0, 0.2}, 0.5, {slip, shear, yield, twist, bend, rock}},
                                   {"solid", 3, xi, xi, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, 0.5, {slip, shear, yield}}};
  for (const Case& c : cases) {
    Domain domain;
    auto* ni = new Node(1, c.ndf, c.xi[0], c.xi[1], c.xi[2]);
    auto* nj = new Node(2, c.ndf, c.xj[0], c.xj[1], c.xj[2]);
    domain.addNode(ni);
    domain.addNode(nj);
    const int n = static_cast<int>(c.springs.size());
    ID dir(n);
    std::vector<std::unique_ptr<UniaxialMaterial>> own;
    std::vector<UniaxialMaterial*> laws;
    std::vector<std::string> header = {"element TwoNodeLink", "case " + c.name, "ndf " + std::to_string(c.ndf)};
    std::vector<double> springs;
    for (int i = 0; i < n; ++i) {
      const Spring& s = c.springs[static_cast<std::size_t>(i)];
      dir(i) = s.direction;
      own.push_back(s.make(i + 1));
      laws.push_back(own.back().get());
      springs.push_back(s.direction);
      springs.push_back(s.law);
      springs.insert(springs.end(), s.v.begin(), s.v.end());
    }
    Vector x(3), y(3), sd(2);
    for (int i = 0; i < 3; ++i) x(i) = c.x[static_cast<std::size_t>(i)], y(i) = c.yp[static_cast<std::size_t>(i)];
    sd(0) = sd(1) = c.shear;
    auto* ele = new TwoNodeLink(1, 3, 1, 2, dir, laws.data(), y, x, Vector(0), sd);
    domain.addElement(ele);
    std::vector<double> nodes(c.xi.begin(), c.xi.end());
    nodes.insert(nodes.end(), c.xj.begin(), c.xj.end());
    std::vector<double> axes(c.x.begin(), c.x.end());
    axes.insert(axes.end(), c.yp.begin(), c.yp.end());
    header.push_back(line("nodes", nodes));
    header.push_back(line("axes", axes));
    header.push_back(line("shear", {c.shear}));
    header.push_back(line("springs", springs));
    std::vector<std::string> cols = {"step"};
    const auto add = [&](const std::string& name, int k) {
      for (int i = 0; i < k; ++i) cols.push_back(name + std::to_string(i));
    };
    add("u", 12);
    add("f", 12);
    add("K", 144);
    refdrv::Writer w(out + "/TwoNodeLink_" + c.name + ".txt", header, cols);
    refdrv::Lcg rng(20261227);
    for (int k = 0; k < 120; ++k) {
      Vector di(c.ndf), dj(c.ndf);
      const double t = (k + 1) / 120.0;
      for (int a = 0; a < c.ndf; ++a) {
        di(a) = 1e-3 * rng.symmetric();
        dj(a) = di(a) + (a < 3 ? 0.015 : 0.01) * t * std::sin(2 * pi * t * (2.0 + 0.7 * a) + 0.4 * a);
      }
      ni->setTrialDisp(di);
      nj->setTrialDisp(dj);
      ele->update();
      std::vector<double> row = {static_cast<double>(k)};
      for (const Vector* d : {&di, &dj})
        for (int a = 0; a < 6; ++a) row.push_back(a < c.ndf ? (*d)(a) : 0.0);
      const Vector f = ele->getResistingForce();
      for (int a = 0; a < 12; ++a) row.push_back(a % 6 < c.ndf ? f(a / 6 * c.ndf + a % 6) : 0.0);
      const Matrix K = ele->getTangentStiff();
      for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 12; ++j)
          row.push_back(k % 10 == 0 && i % 6 < c.ndf && j % 6 < c.ndf ? K(i / 6 * c.ndf + i % 6, j / 6 * c.ndf + j % 6) : 0.0);
      w.row(row);
      ele->commitState();
    }
  }
  std::printf("two_node_link: %zu files in %s\n", cases.size(), out.c_str());
  return 0;
}
