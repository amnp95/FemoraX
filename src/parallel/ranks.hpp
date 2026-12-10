#pragma once

// Ranks of values held by several processes (docs/design.md, "Scale-out: each process its part"): the row of a node or
// an element in a file written by every process (a VTKHDF recorder's points in ascending node tag, its cells in
// ascending element tag), found without any process holding all of them.

#include <cstdint>
#include <vector>

#include "parallel/comm.hpp"

namespace femorax::parallel {

// For each of this process's values (repeats allowed, here and across processes): its rank among the distinct values
// of every process (0 for the smallest), and whether this process is the lowest one holding it. Returns the number of
// distinct values. A parallel bucket sort: each value goes to the process of its range (the ranges split
// [smallest, largest] evenly, so dense tags spread evenly), which sorts and counts them; an exclusive scan of the counts
// gives the ranks. Deterministic; collective.
std::int64_t distinct_ranks(const Comm& comm, const std::vector<std::int64_t>& values, std::vector<std::int64_t>& rank,
                            std::vector<char>& first);

}  // namespace femorax::parallel
