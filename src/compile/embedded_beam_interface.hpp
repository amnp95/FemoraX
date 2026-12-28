#pragma once

// OpenSees' embedded beam interface (EmbeddedBeamInterfaceP), host part: the points that
// `generateInterfacePoints -gPenalty -shape circle -nP nP -nL nL -crdTransf t -radius R` places on the piles'
// surfaces and the interface's two matrices, A (soil DOFs x multipliers) and B (beam DOFs x multipliers), as
// EmbeddedBeamInterfaceP::setDomain forms them. The tie is G = A^T u_soil - B^T u_beam = 0 (docs/design.md,
// "The pile interface: OpenSees' EmbeddedBeamInterfaceP").
//
// Ported from OpenSees 955ceb0: SRC/element/UWelements/Tcl_generateInterfacePoints.cpp (the points,
// invIsoMapping) and EmbeddedBeamInterfaceP.cpp (updateShapeFuncs, ComputeBphiAndBu, ComputeHf, setDomain);
// names kept close to the originals. One deliberate difference: a point whose search for natural coordinates
// does not converge in a brick is not in that brick (OpenSees keeps it as inside, with coordinates outside the
// brick, and then uses the previous point's shape functions; docs/deviations.md). Every point search that
// converges is OpenSees' own, with its tolerance.
//
// Host code (compile step): no Kokkos.

#include <array>
#include <cstdint>
#include <vector>

#include <string>

#include "io/model.hpp"
#include "physics/transformations/crd_transf_3d.hpp"

namespace femorax::compile {

// A beam element of a pile: its two 6-DOF nodes and its transformation (the one named by -crdTransf).
struct EbipBeam {
  io::Tag tag = 0;
  io::Tag node_i = 0, node_j = 0;
  std::array<double, 3> xi{}, xj{};
  CrdTransf3dParams transf{};
};

// A solid element (an 8-node brick, OpenSees' node order) the points may lie in.
struct EbipBrick {
  io::Tag tag = 0;
  std::array<io::Tag, 8> nodes{};
  std::array<std::array<double, 3>, 8> x{};
};

struct EbipOptions {
  double radius = 1.0;
  int nP = 20, nL = 20;  // OpenSees' defaults; Femora writes 8 and 10
};

// One point on a pile's surface (contactPt_* in the generator).
struct EbipPoint {
  int beam = 0;   // index into the beams
  int brick = 0;  // index into the bricks
  double xi = 0, eta = 0, zeta = 0;  // in the brick
  double rho = 0, theta = 0;         // along (-1 .. 1) and around the beam element
  double area = 0, length = 0;
};

struct EmbeddedBeamInterface {
  double radius = 0.0;
  std::vector<EbipPoint> points;
  int points_not_converged = 0;  // point searches that did not converge in a brick (OpenSees keeps them)
  // The element's nodes: the solid nodes of the points' bricks, then the beam nodes of the points' beams, each
  // sorted by tag (OpenSees' std::set order); DOFs 3 per solid node, then 6 per beam node.
  std::vector<io::Tag> solid_nodes, beam_nodes;  // tags
  double R[3][3] = {};  // mQa: the local axes (rows) of the first point's beam element, used for every point
  // A: (3 solid_nodes) x (6 beam_nodes), B: (6 beam_nodes) x (6 beam_nodes); row-major.
  std::vector<double> A, B;
  int num_solid_dofs() const { return 3 * static_cast<int>(solid_nodes.size()); }
  int num_beam_dofs() const { return 6 * static_cast<int>(beam_nodes.size()); }
};

// The generator and setDomain. The beams and bricks in the order the command lists them (a point goes to the
// first brick that holds it). Throws std::invalid_argument for a zero radius, nP or nL below 1, or a beam whose
// transformation cannot be formed.
EmbeddedBeamInterface embedded_beam_interface(const std::vector<EbipBeam>& beams,
                                              const std::vector<EbipBrick>& bricks, const EbipOptions& options);

// OpenSees' penalty stiffness eps [A A^T, -A B^T; -B A^T, B B^T] in the element's DOF order (dense; tests and
// small models).
std::vector<double> embedded_beam_interface_stiffness(const EmbeddedBeamInterface& ebi, double penalty);

// The exact form of the tie (docs/design.md, "The pile interface"): G = 0 solved for the beam's DOFs,
// u_beam = W u_soil with W = B^-T A^T, (6 beam_nodes) x (3 solid_nodes), row-major. Every beam DOF of the interface
// is a weighted sum of every soil DOF along the pile (B^-T is dense). `condition`: B's condition number (1-norm
// estimate of the LU factorization). Throws std::invalid_argument when B is singular (no points).
struct EbipRows {
  std::vector<double> W;
  // With held DOFs: WH[r * nb + h], the weight of held beam DOF h in the row of beam DOF r (empty without held DOFs).
  std::vector<double> WH;
  double condition = 0.0;
};
EbipRows embedded_beam_interface_rows(const EmbeddedBeamInterface& ebi);
// The same with some beam DOFs held by another tie of the model (`held[r]` for beam DOF r = 6 * beam node + dof): a fix,
// an equalDOF, an embedded node, a rigid link or diaphragm slave, another interface's row. A held DOF keeps that tie
// and its own condition (the same node and DOF) is dropped; the other beam DOFs are solved from the remaining
// conditions with the held DOFs' motion as known: B(E, E)^T u_E = A(:, E)^T u_soil - B(H, E)^T u_H, so the row of a
// beam DOF r in E is W(r, :) u_soil + WH(r, H) u_H; the rows of held DOFs are empty. (OpenSees keeps every condition
// as a penalty against the other tie: docs/deviations.md.)
EbipRows embedded_beam_interface_rows(const EmbeddedBeamInterface& ebi, const std::vector<char>& held);

// The setup of a model's pile interfaces in OpenSees' formulation, exact form (docs/design.md, "The pile
// interface", step c'): for each io::PileInterface, OpenSees' points on its beam elements (n_peri x n_long per
// element, the interface's own counts: Femora's 8 x 10 unless the file gives others, schema 1.15) in its bricks (the interface's, else every stdBrick and SSPbrick of the model, by
// tag), A, B and W, and an exact io::WeightedDof for each of the 6 DOFs of every beam node of the interface: the
// beam's motion is the soil's through OpenSees' tie, the pile's mass an exact block with the soil it follows. The
// interfaces are consumed (cleared). Throws io::UnsupportedComponent for a pile in no brick or a beam element of
// another type, io::ModelError for an element that does not exist.
struct EbipSetup {
  std::string name;
  int piles = 0;  // connected chains of the interface's beams, each tied on its own
  int points = 0, beam_nodes = 0, solid_nodes = 0, searches_not_converged = 0;  // summed over the piles
  double condition = 0.0;  // the largest of the piles' B condition numbers
  // For the warnings: the interface's beam DOFs that are fixed, or tied by another constraint; the widest brick that holds a
  // point, the most pile nodes that one touches; whether a beam has no mass.
  double radius = 0.0;
  int fixed_dofs = 0, tied_dofs = 0;
  double widest = 0.0;
  int most_nodes = 0;
  bool massless = false;
  std::vector<std::string> warnings;
};
std::vector<EbipSetup> add_embedded_beam_interfaces(io::Model& model);
// The two parts of it, for the distributed setup (compile/distributed.cpp), where each process ties some of the piles: the
// ties, without warnings (an interface without elements gives an empty entry), and an interface's warnings from its numbers.
std::vector<EbipSetup> tie_embedded_beam_interfaces(io::Model& model);
void add_warnings(EbipSetup& interface);

// OpenSees' invIsoMapping: natural coordinates of point p in a trilinear brick. Returns whether the Newton
// search converged (residual below 1e-10 within 20 iterations); `inside` whether the coordinates are within
// [-1, 1]. OpenSees treats a search that did not converge as inside.
bool ebip_inv_iso_mapping(const std::array<std::array<double, 3>, 8>& x, const std::array<double, 3>& p,
                          double& xi, double& eta, double& zeta, bool& inside);

}  // namespace femorax::compile
