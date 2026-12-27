// Reference driver for OpenSees' CorotTruss with an initial stress (FemoraX's Cable3d): single bars in a real Domain.
//
//   corot_truss <out_dir>
//
// Each bar (three geometries, 3 and 6 DOFs per node; "cable": a tension-only material, "bar": an elastic one, both with the
// initial stress sigInit in an InitStressMaterial) is moved through 40 states: small motions, a turn by more than a right angle,
// large stretches, and slack or compressed states. Every state records
//   u   the displacements (6-DOF layout)
//   f   getResistingForce()
//   K   getTangentStiff()   (12 x 12, row-major)
// The cable's material is TensionOnly below: E eps for a total strain eps > 0, else zero (OpenSees' ElasticMaterial with a
// compression modulus of zero does the same once its strain has an initial part).
// The material's modulus is that of the stressed length, E + sigInit (docs/deviations.md, "Cable").
// Output: <out_dir>/CorotTruss_<kind>.txt (format: driver_common.hpp).
//
// Built at a later OpenSees commit than most drivers (docs/dependencies.md): the file headers name it.

#include "driver_common.hpp"

#include <CorotTruss.h>
#include <Domain.h>
#include <ElasticMaterial.h>
#include <InitStressMaterial.h>
#include <Matrix.h>
#include <Node.h>
#include <Vector.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

struct TensionOnly : ElasticMaterial {
  double modulus, eps = 0.0;
  TensionOnly(int tag, double E) : ElasticMaterial(tag, E), modulus(E) {}
  int setTrialStrain(double strain, double) override {
    eps = strain;
    return 0;
  }
  double getStrain() override { return eps; }
  double getStress() override { return eps > 0.0 ? modulus * eps : 0.0; }
  double getTangent() override { return eps >= 0.0 ? modulus : 0.0; }
  UniaxialMaterial* getCopy() override {
    auto* c = new TensionOnly(this->getTag(), modulus);
    c->eps = eps;
    return c;
  }
};

struct Geometry {
  std::array<double, 3> xi, xj;
};

constexpr double E = 1.95e8, A = 0.515, sig = 5.2e5, rho = 4.1;

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: corot_truss <out_dir>\n");
    return 2;
  }
  const std::string out = argv[1];
  const std::vector<Geometry> geometries = {{{0, 0, 0}, {15.24, 0, 0}}, {{3.0, 2.0, 146.0}, {3.0, 2.0, 81.5}}, {{1.0, 2.0, 0.5}, {14.0, 6.0, 5.5}}};
  for (const std::string kind : {"cable", "bar"}) {
    std::vector<std::string> cols = {"ndf"};
    const auto add = [&](const std::string& n, int k) {
      for (int i = 0; i < k; ++i) cols.push_back(n + std::to_string(i));
    };
    add("xi", 3);
    add("xj", 3);
    add("u", 12);
    add("f", 12);
    add("K", 144);
    char buf[200];
    std::snprintf(buf, sizeof(buf), "bar %.17g %.17g %.17g %.17g", E, A, sig, rho);  // E, A, sigInit, rho
    refdrv::Writer w(out + "/CorotTruss_" + kind + ".txt", {"element CorotTruss", buf}, cols);
    int tag = 1;
    for (const auto& g : geometries)
      for (const int ndf : {3, 6}) {
        Domain domain;
        auto* ni = new Node(tag, ndf, g.xi[0], g.xi[1], g.xi[2]);
        auto* nj = new Node(tag + 1, ndf, g.xj[0], g.xj[1], g.xj[2]);
        domain.addNode(ni);
        domain.addNode(nj);
        std::unique_ptr<UniaxialMaterial> law;
        if (kind == "cable") law = std::make_unique<TensionOnly>(1, E + sig);
        else law = std::make_unique<ElasticMaterial>(1, E + sig);
        InitStressMaterial stressed(2, *law, sig);
        auto* ele = new CorotTruss(tag, 3, tag, tag + 1, stressed, A, rho);
        domain.addElement(ele);
        double L = 0.0, c[3];
        for (int i = 0; i < 3; ++i) L += (g.xj[i] - g.xi[i]) * (g.xj[i] - g.xi[i]);
        L = std::sqrt(L);
        for (int i = 0; i < 3; ++i) c[i] = (g.xj[i] - g.xi[i]) / L;
        refdrv::Lcg rng(static_cast<std::uint64_t>(20261227 + tag));
        for (int s = 0; s < 40; ++s) {
          // The size of the motion over the length: 1e-6, 1e-3, 0.05, 1.5 in turn; every fifth state shortens the bar.
          const double size[4] = {1e-6, 1e-3, 0.05, 1.5};
          const double a = size[s % 4] * L;
          Vector di(ndf), dj(ndf);
          for (int k = 0; k < ndf; ++k) di(k) = a * rng.symmetric();
          for (int k = 0; k < ndf; ++k) dj(k) = di(k) + a * rng.symmetric();
          if (s % 5 == 4)
            for (int i = 0; i < 3; ++i) dj(i) = di(i) - 0.02 * L * c[i];
          ni->setTrialDisp(di);
          nj->setTrialDisp(dj);
          ele->update();
          std::vector<double> row = {static_cast<double>(ndf)};
          for (const auto& x : {g.xi, g.xj}) row.insert(row.end(), x.begin(), x.end());
          const auto push = [&](const Vector& v, int node) {
            for (int k = 0; k < 6; ++k) row.push_back(k < ndf ? v(node * ndf + k) : 0.0);
          };
          for (const Vector* d : {&di, &dj})
            for (int k = 0; k < 6; ++k) row.push_back(k < ndf ? (*d)(k) : 0.0);
          const Vector f = ele->getResistingForce();
          push(f, 0);
          push(f, 1);
          const Matrix K = ele->getTangentStiff();
          for (int i = 0; i < 12; ++i)
            for (int j = 0; j < 12; ++j) {
              const int ki = i % 6, kj = j % 6;
              row.push_back(ki < ndf && kj < ndf ? K(i / 6 * ndf + ki, j / 6 * ndf + kj) : 0.0);
            }
          w.row(row);
          ele->commitState();
        }
        tag += 2;
      }
  }
  std::printf("corot_truss: 2 files in %s\n", out.c_str());
  return 0;
}
