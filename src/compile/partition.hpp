#pragma once
// Cutting a model into pieces for a multi-node run (docs/design.md, "Multi-node: the plan"; host code, no Kokkos).
//
// A weighted recursive coordinate bisection over the element centroids: the pieces get equal shares of the elements'
// cost, cut along the longest extent of what remains, deterministic (the same pieces for the same model and number of
// pieces). Elements that must stay together are joined first and cut as one unit:
// - everything an exact constraint row couples: the element(s) at the constrained node and the elements at the nodes of
//   its retained equations (a rigid diaphragm's floor, a pile tied by OpenSees' interface with the soil it follows);
// - what a contact pushes on: every element at its nodes and at the nodes tied to them, so that contacts which share a
//   node are solved together;
// - the elements at an embedded node with those of its host's nodes that belong to one of these; otherwise the node and its
//   host may lie in different pieces (a mesh transition can be cut anywhere);
// - connected structural members (beams and trusses sharing a node: a building, a pile), so a structure sits in one
//   piece.
// Element order: the model's (its groups in order, each group's elements in order).

#include <cstdint>
#include <string>
#include <vector>

#include "compile/dof_numbering.hpp"
#include "io/model.hpp"

namespace femorax::compile {

// The relative cost of one element's evaluation in an explicit step (provisional, from the benchmarks; to be measured
// at start-up): an elastic brick 1. gpu: on a GPU, where it differs much.
double element_cost(const io::Model& model, const io::ElementGroup& group, bool gpu = false);

struct Partition {
  int pieces = 1;
  std::vector<std::int32_t> piece_of_element;  // [elements], model order
  std::vector<double> weight;                  // [pieces]: the sum of their elements' cost
  std::vector<std::int64_t> elements;          // [pieces]
  std::vector<std::int64_t> border_nodes;      // [pieces]: nodes of the piece that another piece's elements touch
  std::int64_t units = 0;                      // the units cut (elements and joined groups)
  double imbalance() const;                    // the heaviest piece over the mean
  std::string report() const;
};

// Cuts the model into `pieces` pieces. `numbering` gives the constraint rows (number_dofs of the same model).
Partition cut_into_pieces(const io::Model& model, const DofNumbering& numbering, int pieces, bool gpu = false);

}  // namespace femorax::compile
