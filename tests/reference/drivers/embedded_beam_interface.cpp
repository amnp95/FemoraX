// Reference driver for OpenSees EmbeddedBeamInterfaceP, made by OpenSees' own point generator
// (`generateInterfacePoints -beamEle ... -solidEle ... -gPenalty -shape circle -nP 8 -nL 10 -crdTransf t
// -radius R -penaltyParam p -startTag s`, what Femora writes), in OpenSees' global domain (commands.cpp).
//
//   embedded_beam_interface <out_dir>
//
// Cases: a vertical pile standing 0.5 m out of a 3 x 3 x 4 grid of 1 m Bricks (its top element only
// partly in the soil); a skew straight pile in the same grid with its interior nodes moved by up to 2 cm; two vertical
// piles in one command. Piles of DispBeamColumn3d with an elastic section and a LinearCrdTransf3d. The
// penalty is 1, so the tangent is the interface's matrix itself: K = [A A^T, -A B^T; -B A^T, B B^T].
// Each case writes
//   EBIP_<case>_K.txt   the tangent (getTangentStiff), one row per DOF in the element's order (the solid
//                       nodes by tag, then the beam nodes by tag; header: the nodes)
//   EBIP_<case>_uf.txt  a pseudo-random nodal displacement field (trial displacements of every node) and
//                       the element's force after update() (getResistingForce), one row per DOF:
//                       node dof u f
// (format: driver_common.hpp).

#include "driver_common.hpp"

#include <Brick.h>
#include <CrdTransf.h>
#include <DispBeamColumn3d.h>
#include <Domain.h>
#include <ElasticIsotropicMaterial.h>
#include <ElasticSection3d.h>
#include <Element.h>
#include <ID.h>
#include <LegendreBeamIntegration.h>
#include <LinearCrdTransf3d.h>
#include <Matrix.h>
#include <Node.h>
#include <Vector.h>
#include <tcl.h>

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

extern Domain theDomain;
int TclCommand_GenerateInterfacePoints(ClientData clientData, Tcl_Interp* interp, int argc, TCL_Char** argv);
// Sets the element API's domain (OPS_GetDomain), as the Tcl interpreter does before each command.
extern "C" int OPS_ResetInputNoBuilder(ClientData clientData, Tcl_Interp* interp, int cArg, int mArg, TCL_Char** argv,
                                       Domain* domain);

namespace {

constexpr int NX = 3, NY = 3, NZ = 4;
int soil_tag(int i, int j, int k) { return 1 + i + (NX + 1) * (j + (NY + 1) * k); }

struct Pile {
  std::array<double, 3> top, bottom;
  int elements;
};

struct Case {
  std::string name;
  double distortion;  // interior soil nodes moved by up to this much (m)
  std::vector<Pile> piles;
};

Vector vec3(double a, double b, double c) {
  Vector v(3);
  v(0) = a;
  v(1) = b;
  v(2) = c;
  return v;
}

void run(const Case& c, const std::string& out) {
  theDomain.clearAll();
  refdrv::Lcg rng(20261128);
  // Soil nodes: x, y in [0, 3], z in [-4, 0]; interior nodes moved by up to c.distortion.
  for (int k = 0; k <= NZ; ++k)
    for (int j = 0; j <= NY; ++j)
      for (int i = 0; i <= NX; ++i) {
        double x = i, y = j, z = -NZ + k;
        const bool interior = i > 0 && i < NX && j > 0 && j < NY && k > 0 && k < NZ;
        if (c.distortion > 0.0 && interior) {
          x += c.distortion * rng.symmetric();
          y += c.distortion * rng.symmetric();
          z += c.distortion * rng.symmetric();
        }
        theDomain.addNode(new Node(soil_tag(i, j, k), 3, x, y, z));
      }
  ElasticIsotropicMaterial soil(1, 3.0e4, 0.3, 2.0);
  std::vector<int> solids;
  int etag = 1;
  for (int k = 0; k < NZ; ++k)
    for (int j = 0; j < NY; ++j)
      for (int i = 0; i < NX; ++i) {
        theDomain.addElement(new Brick(etag, soil_tag(i, j, k), soil_tag(i + 1, j, k), soil_tag(i + 1, j + 1, k),
                                       soil_tag(i, j + 1, k), soil_tag(i, j, k + 1), soil_tag(i + 1, j, k + 1),
                                       soil_tag(i + 1, j + 1, k + 1), soil_tag(i, j + 1, k + 1), soil));
        solids.push_back(etag++);
      }

  // The piles: 6-DOF nodes from tag 1000, beam elements from tag 1000; one transformation for all.
  static CrdTransf* transf = [] {
    auto* t = new LinearCrdTransf3d(7, vec3(1.0, 0.0, 0.0));
    OPS_addCrdTransf(t);  // the registry keeps it (the generator and the element look it up by tag)
    return t;
  }();
  ElasticSection3d section(1, 3.0e7, 0.2827, 6.36e-3, 6.36e-3, 1.25e7, 1.27e-2);
  LegendreBeamIntegration integration;
  int ntag = 1000;
  std::vector<int> beams;
  for (const auto& p : c.piles) {
    for (int n = 0; n <= p.elements; ++n) {
      const double s = static_cast<double>(n) / p.elements;
      theDomain.addNode(new Node(ntag + n, 6, p.top[0] + s * (p.bottom[0] - p.top[0]),
                                 p.top[1] + s * (p.bottom[1] - p.top[1]), p.top[2] + s * (p.bottom[2] - p.top[2])));
    }
    for (int e = 0; e < p.elements; ++e) {
      SectionForceDeformation* secs[3] = {&section, &section, &section};
      theDomain.addElement(new DispBeamColumn3d(ntag + e, ntag + e, ntag + e + 1, 3, secs, integration, *transf));
      beams.push_back(ntag + e);
    }
    ntag += 100;
  }

  // OpenSees' own generator, as Femora calls it.
  std::vector<std::string> args = {"generateInterfacePoints"};
  for (int b : beams) args.insert(args.end(), {"-beamEle", std::to_string(b)});
  for (int s : solids) args.insert(args.end(), {"-solidEle", std::to_string(s)});
  for (const char* a : {"-gPenalty", "-shape", "circle", "-nP", "8", "-nL", "10", "-crdTransf", "7", "-radius", "0.3",
                        "-penaltyParam", "1.0", "-startTag", "5000"})
    args.emplace_back(a);
  std::vector<const char*> argv;
  for (const auto& a : args) argv.push_back(a.c_str());
  Tcl_Interp* interp = Tcl_CreateInterp();
  OPS_ResetInputNoBuilder(nullptr, interp, 0, 0, nullptr, &theDomain);
  if (TclCommand_GenerateInterfacePoints(nullptr, interp, static_cast<int>(argv.size()), argv.data()) != TCL_OK) {
    std::fprintf(stderr, "%s: generateInterfacePoints failed\n", c.name.c_str());
    return;
  }
  // The command returns the interface element's tag (the start tag plus the number of points).
  const int ebip_tag = std::atoi(Tcl_GetStringResult(interp));
  Tcl_DeleteInterp(interp);
  Element* ebip = theDomain.getElement(ebip_tag);
  if (ebip == nullptr) {
    std::fprintf(stderr, "%s: no interface element\n", c.name.c_str());
    return;
  }

  const ID& nodes = ebip->getExternalNodes();
  std::string node_list = "nodes";
  std::vector<int> ndf;
  for (int i = 0; i < nodes.Size(); ++i) {
    node_list += " " + std::to_string(nodes(i));
    ndf.push_back(theDomain.getNode(nodes(i))->getNumberDOF());
  }
  const int n = ebip->getNumDOF();

  // A displacement field on every node, then the element's force.
  for (int i = 0; i < nodes.Size(); ++i) {
    Node* nd = theDomain.getNode(nodes(i));
    Vector u(nd->getNumberDOF());
    for (int d = 0; d < u.Size(); ++d) u(d) = (d < 3 ? 1e-3 : 1e-4) * rng.symmetric();
    nd->setTrialDisp(u);
  }
  ebip->update();
  const Vector& f = ebip->getResistingForce();
  const Matrix& K = ebip->getTangentStiff();

  const std::vector<std::string> header = {"component EmbeddedBeamInterfaceP (generateInterfacePoints -gPenalty -nP 8 -nL 10 -radius 0.3 -penaltyParam 1)",
                                           "case " + c.name, node_list};
  std::vector<std::string> kcols;
  for (int j = 0; j < n; ++j) kcols.push_back("K" + std::to_string(j));
  {
    refdrv::Writer w(out + "/EBIP_" + c.name + "_K.txt", header, kcols);
    for (int i = 0; i < n; ++i) {
      std::vector<double> row(static_cast<std::size_t>(n));
      for (int j = 0; j < n; ++j) row[static_cast<std::size_t>(j)] = K(i, j);
      w.row(row);
    }
  }
  refdrv::Writer w(out + "/EBIP_" + c.name + "_uf.txt", header, {"node", "dof", "u", "f"});
  int k = 0;
  for (int i = 0; i < nodes.Size(); ++i) {
    const Vector& u = theDomain.getNode(nodes(i))->getTrialDisp();
    for (int d = 0; d < ndf[static_cast<std::size_t>(i)]; ++d, ++k)
      w.row({static_cast<double>(nodes(i)), static_cast<double>(d + 1), u(d), f(k)});
  }
  std::printf("%s: %d nodes, %d DOFs\n", c.name.c_str(), nodes.Size(), n);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: embedded_beam_interface <out_dir>\n");
    return 2;
  }
  const std::string out = argv[1];
  const std::vector<Case> cases = {
      {"vertical", 0.0, {{{1.3, 1.6, 0.5}, {1.3, 1.6, -3.1}, 6}}},
      // 2 cm only: with more, OpenSees' point search keeps points whose Newton search did not converge, in bricks
      // that do not hold them (0.05 m: 25 of 400 points; 0.15 m: 220; docs/design.md, "The pile interface").
      {"skew_distorted", 0.02, {{{1.2, 1.4, 0.0}, {1.7, 1.5, -3.6}, 5}}},
      {"two_piles", 0.0, {{{0.8, 0.8, 0.0}, {0.8, 0.8, -3.0}, 4}, {{2.2, 2.1, 0.0}, {2.2, 2.1, -3.0}, 4}}},
  };
  for (const auto& c : cases) run(c, out);
  return 0;
}
