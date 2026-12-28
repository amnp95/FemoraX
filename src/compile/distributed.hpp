#pragma once
// The distributed setup of a multi-node run (docs/design.md, "Scale-out: each process its part"; host code, no Kokkos).
//
// No process holds the whole model. Each reads a block of the file's nodes and solid elements (io::read_model_block),
// and together they cut the model and number its equations:
// 1. A node directory: node tag -> process (tag mod processes), holding each node's coordinates, DOFs and file row; a
//    process asks it for the nodes its elements use.
// 2. The cut: the weighted recursive coordinate bisection of compile/partition.hpp, done by every process at once on
//    its own elements (each cut found by bisection on the coordinate, then on the element number, one sum of the
//    weights per trial, every part of a level together), with the same rule for where a cut falls (a unit goes to the
//    first side when the weight before it plus half its own is below that side's share). Members (beams, trusses, cables,
//    links) and contacts are read whole by every process. What partition.hpp keeps in one piece is a unit here too:
//    connected members; every element at the nodes of exact constraint rows (rigid links, diaphragms, the piles' ties)
//    and of contacts. The piles are tied by the processes in turn, each from the bricks near its own.
// 3. Each piece's own io::Model: its elements (moved to it), the nodes they use, the retained nodes of their equalDOF
//    ties and the host's nodes of their embedded nodes (the whole chain), and the constraints, masses, loads, damping
//    regions and steps that concern them; nodes no element uses go to piece 0.
// 4. Numbering: each piece numbers its own model (compute_ordering, number_dofs); a local equation is known across
//    pieces by its root DOF (the DOF of its equalDOF group that no tie constrains); the holders of each equation are
//    found through the directory, its owner is the lowest holder, owners number their equations in their local order
//    after the lower pieces' (global numbers 64-bit), and the shared lists follow.

#include <cstdint>
#include <string>

#include "compile/batches.hpp"
#include "compile/embedded_beam_interface.hpp"
#include "compile/renumber.hpp"
#include "io/model.hpp"
#include "parallel/comm.hpp"

namespace femorax::compile {

struct DistributedPiece {
  io::Model model;      // this piece's own model
  Ordering ordering;    // its node and element order
  DofNumbering dofs;    // its numbering (local equations)
  Subdomain subdomain;  // the whole model's equation numbers, the owners, the lists shared with each neighbour
  std::int64_t nodes = 0, elements = 0;  // the whole model's
  std::string report;   // the pieces' weights, elements and border nodes
  std::vector<EbipSetup> pile_interfaces;  // the whole model's, set up here
};

// gpu: element_cost's.
DistributedPiece distributed_setup(const std::string& path, const parallel::Comm& comm, Renumbering renumbering, bool gpu = false);

}  // namespace femorax::compile
