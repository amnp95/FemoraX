#pragma once
// Files written by every process at once (parallel HDF5; docs/design.md, "Scale-out: each process its part"): the two
// settings HDF5 needs, here because they name MPI types. A build with MPI and a parallel HDF5 (FEMORAX_ENABLE_MPI with
// TACC's phdf5 module) has them; any other build reports that it has not, and recorders then gather their rows to the
// first process, which writes.

#include <cstdint>

#include "parallel/comm.hpp"

namespace femorax::parallel {

// Whether this build writes an HDF5 file from every process at once.
bool parallel_hdf5();
// A file access property list (an HDF5 identifier) set to MPI-IO over every process of `comm`.
void hdf5_access(const Comm& comm, std::int64_t fapl);
// A dataset transfer property list set to collective transfers.
void hdf5_collective(std::int64_t dxpl);

}  // namespace femorax::parallel
