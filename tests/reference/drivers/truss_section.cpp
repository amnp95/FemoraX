// Reference driver for OpenSees TrussSection (`element trussSection tag i j secTag [-rho rho]
// [-cMass flag] [-doRayleigh flag]`, what Femora writes for braces), three dimensions, one
// element in a real Domain.
//
//   truss_section <out_dir>
//
// For each section (an ElasticSection3d; a FiberSection3d of four Steel01 fibers), each geometry
// and each number of DOFs per node (3, 6) it drives node j through three states, committing after
// each: elastic, beyond yield (the fiber section), and an unloading. Every state records
//   f    getResistingForce()   (after update())
//   K    getTangentStiff()
//   K0   getInitialStiff()
//   M    getMass() (lumped)   and   Mc   getMass() of a second element with -cMass
//   dA, dK, dK0, dKc  getRayleighDampingForces() of an element with -doRayleigh 1, trial nodal
//        velocities vg and one factor at a time (Kc: the tangent at the last commitState(), the
//        initial one before the first)
//   dOff the damping part of getResistingForceIncInertia() of the element without -doRayleigh,
//        all four factors set: zero (OpenSees adds no Rayleigh force to a truss by default)
// before the state's commit. Output: <out_dir>/TrussSection3d_<section>.txt (format:
// driver_common.hpp; matrices row-major, ndf * 2 square).

#include "driver_common.hpp"

#include <Domain.h>
#include <ElasticMaterial.h>
#include <ElasticSection3d.h>
#include <FiberSection3d.h>
#include <Matrix.h>
#include <Node.h>
#include <SectionForceDeformation.h>
#include <Steel01.h>
#include <TrussSection.h>
#include <UniaxialFiber3d.h>
#include <Vector.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

// getRayleighDampingForces is protected in OpenSees; nothing else changes.
class TrussProbe : public TrussSection {
 public:
  using TrussSection::TrussSection;
  using Element::getRayleighDampingForces;
};

struct Geometry {
  std::string name;
  std::array<double, 3> xi, xj;
};

constexpr double E = 2.0e8, A = 4.0e-3, Iz = 1.0e-5, Iy = 2.0e-5, G = 7.7e7, J = 3.0e-5, rho = 0.0314;
constexpr double fy = 3.45e5, b = 0.02;

std::unique_ptr<SectionForceDeformation> section(const std::string& kind) {
  if (kind == "elastic") return std::make_unique<ElasticSection3d>(1, E, A, Iz, Iy, G, J);
  ElasticMaterial torsion(0, G * J);
  auto sec = std::make_unique<FiberSection3d>(1, 4, torsion, true);
  Steel01 steel(1, fy, E, b);
  int id = 1;
  for (const double y : {-0.05, 0.05})
    for (const double z : {-0.03, 0.03}) {
      Vector pos(2);
      pos(0) = y;
      pos(1) = z;
      UniaxialFiber3d fiber(id++, steel, A / 4, pos);
      sec->addFiber(fiber);
    }
  return sec;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: truss_section <out_dir>\n");
    return 2;
  }
  const std::string out = argv[1];
  const std::vector<Geometry> geometries = {{"bar_x", {0, 0, 0}, {3, 0, 0}},
                                            {"brace", {1.0, 2.0, 0.5}, {4.0, 6.0, 12.5}},
                                            {"skew", {0.3, -1.2, 0.7}, {2.9, 0.4, -2.2}}};
  for (const std::string kind : {"elastic", "fiber"}) {
    std::vector<std::string> cols = {"ndf", "state"};
    auto add = [&](const std::string& n, int k) {
      for (int i = 0; i < k; ++i) cols.push_back(n + std::to_string(i));
    };
    add("xi", 3);
    add("xj", 3);
    // Every vector and matrix in the 6-DOF layout (12 values, 144 entries); with ndf = 3 the
    // rotations' entries are zero.
    add("ug", 12);
    add("f", 12);
    add("K", 144);
    add("K0", 144);
    add("M", 144);
    add("Mc", 144);
    add("vg", 12);
    add("dA", 12);
    add("dK", 12);
    add("dK0", 12);
    add("dKc", 12);
    add("dOff", 12);
    char buf[200];
    std::snprintf(buf, sizeof(buf), "section %s E %.17g A %.17g Iz %.17g Iy %.17g G %.17g J %.17g fy %.17g b %.17g rho %.17g",
                  kind.c_str(), E, A, Iz, Iy, G, J, fy, b, rho);
    refdrv::Writer w(out + "/TrussSection3d_" + kind + ".txt",
                     {"component TrussSection " + std::string(kind == "elastic" ? "ElasticSection3d" : "FiberSection3d(Steel01)"),
                      buf, "states 3 per geometry and ndf, a commit after each"},
                     cols);
    int tag = 1;
    for (const auto& g : geometries)
      for (const int ndf : {3, 6}) {
        Domain domain;
        auto* ni = new Node(tag, ndf, g.xi[0], g.xi[1], g.xi[2]);
        auto* nj = new Node(tag + 1, ndf, g.xj[0], g.xj[1], g.xj[2]);
        domain.addNode(ni);
        domain.addNode(nj);
        const auto sec = section(kind);
        auto* ele = new TrussSection(tag, 3, tag, tag + 1, *sec, rho, 0, 0);
        auto* ele_c = new TrussSection(tag + 1, 3, tag, tag + 1, *sec, rho, 0, 1);
        auto* ele_d = new TrussProbe(tag + 2, 3, tag, tag + 1, *sec, rho, 1, 0);
        domain.addElement(ele);
        domain.addElement(ele_c);
        domain.addElement(ele_d);
        // betaKc: its own element, the factor set once before any state (OpenSees allocates Kc
        // with the tangent of that moment, the initial one here, and stores the tangent at every
        // commitState() while betaKc is not zero; setting betaKc to zero deletes Kc).
        auto* ele_k = new TrussProbe(tag + 3, 3, tag, tag + 1, *sec, rho, 1, 0);
        domain.addElement(ele_k);
        ele_k->setRayleighDampingFactors(0, 0, 0, 1.3e-3);
        double L = 0.0, c[3];
        for (int i = 0; i < 3; ++i) L += (g.xj[i] - g.xi[i]) * (g.xj[i] - g.xi[i]);
        L = std::sqrt(L);
        for (int i = 0; i < 3; ++i) c[i] = (g.xj[i] - g.xi[i]) / L;
        refdrv::Lcg rng(static_cast<std::uint64_t>(900 + tag));
        // Axial strains of the three states (the yield strain is fy / E = 1.725e-3).
        const double strains[3] = {0.6e-3, 5.0e-3, 4.2e-3};
        for (int s = 0; s < 3; ++s) {
          Vector di(ndf), dj(ndf), vi(ndf), vj(ndf);
          for (int k = 0; k < ndf; ++k) di(k) = 1e-3 * rng.symmetric();
          for (int k = 0; k < ndf; ++k) dj(k) = di(k) + 1e-3 * rng.symmetric();
          // Set the elongation along the bar to strains[s] * L (the transverse part stays random).
          double along = 0.0;
          for (int i = 0; i < 3; ++i) along += (dj(i) - di(i)) * c[i];
          for (int i = 0; i < 3; ++i) dj(i) += (strains[s] * L - along) * c[i];
          for (int k = 0; k < ndf; ++k) vi(k) = 0.3 * rng.symmetric();
          for (int k = 0; k < ndf; ++k) vj(k) = 0.3 * rng.symmetric();
          ni->setTrialDisp(di);
          nj->setTrialDisp(dj);
          ni->setTrialVel(vi);
          nj->setTrialVel(vj);
          ele->update();
          ele_c->update();
          ele_d->update();
          ele_k->update();
          std::vector<double> row = {static_cast<double>(ndf), static_cast<double>(s)};
          for (const auto& a : {g.xi, g.xj})
            for (const double x : a) row.push_back(x);
          auto push_vec = [&](const Vector& v, int n) {  // n = ndf per node -> the 6-DOF layout
            for (int node = 0; node < 2; ++node)
              for (int k = 0; k < 6; ++k) row.push_back(k < n ? v(node * n + k) : 0.0);
          };
          auto push_mat = [&](const Matrix& m) {
            for (int na = 0; na < 2; ++na)
              for (int ka = 0; ka < 6; ++ka)
                for (int nb = 0; nb < 2; ++nb)
                  for (int kb = 0; kb < 6; ++kb)
                    row.push_back(ka < ndf && kb < ndf ? m(na * ndf + ka, nb * ndf + kb) : 0.0);
          };
          Vector ug(2 * ndf), vg(2 * ndf);
          for (int k = 0; k < ndf; ++k) ug(k) = di(k), ug(ndf + k) = dj(k), vg(k) = vi(k), vg(ndf + k) = vj(k);
          push_vec(ug, ndf);
          const Vector f = ele->getResistingForce();
          push_vec(f, ndf);
          for (int which = 0; which < 4; ++which) {
            const Matrix copy = which == 0   ? ele->getTangentStiff()
                                : which == 1 ? ele->getInitialStiff()
                                : which == 2 ? ele->getMass()
                                             : ele_c->getMass();
            push_mat(copy);
          }
          push_vec(vg, ndf);
          // One Rayleigh factor at a time on the element with -doRayleigh 1 (Kc: the tangent of
          // the last commit, set by setRayleighDampingFactors / commitState in Element).
          for (int k = 0; k < 3; ++k) {
            double fct[3] = {0.0, 0.0, 0.0};
            fct[k] = k == 0 ? 0.7 : 1.3e-3;
            ele_d->setRayleighDampingFactors(fct[0], fct[1], fct[2], 0.0);
            const Vector d = ele_d->getRayleighDampingForces();
            push_vec(d, ndf);
          }
          ele_d->setRayleighDampingFactors(0, 0, 0, 0);
          {
            const Vector d = ele_k->getRayleighDampingForces();
            push_vec(d, ndf);
          }
          // The element without -doRayleigh, all factors set: no damping force (accelerations zero).
          ele->setRayleighDampingFactors(0.7, 1.3e-3, 1.1e-3, 0.9e-3);
          Vector off = ele->getResistingForceIncInertia();
          off -= f;
          push_vec(off, ndf);
          ele->setRayleighDampingFactors(0, 0, 0, 0);
          w.row(row);
          ni->commitState();
          nj->commitState();
          ele->commitState();
          ele_c->commitState();
          ele_d->commitState();
          ele_k->commitState();
        }
        tag += 4;
      }
  }
  return 0;
}
