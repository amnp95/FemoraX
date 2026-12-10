#include "parallel/hdf5.hpp"

#include <stdexcept>

#if defined(FEMORAX_HAVE_MPI) && defined(FEMORAX_HAVE_PARALLEL_HDF5)
#include <hdf5.h>
#include <mpi.h>
#endif

namespace femorax::parallel {

#if defined(FEMORAX_HAVE_MPI) && defined(FEMORAX_HAVE_PARALLEL_HDF5)

bool parallel_hdf5() { return true; }

void hdf5_access(const Comm& comm, std::int64_t fapl) {
  (void)comm;  // every process of the run: Comm's communicator is MPI_COMM_WORLD
  if (H5Pset_fapl_mpio(static_cast<hid_t>(fapl), MPI_COMM_WORLD, MPI_INFO_NULL) < 0)
    throw std::runtime_error("parallel HDF5: cannot set MPI-IO file access");
  // Metadata read and written collectively: every process takes part in each create, extend and attribute write.
  H5Pset_all_coll_metadata_ops(static_cast<hid_t>(fapl), true);
  H5Pset_coll_metadata_write(static_cast<hid_t>(fapl), true);
}

void hdf5_collective(std::int64_t dxpl) {
  if (H5Pset_dxpl_mpio(static_cast<hid_t>(dxpl), H5FD_MPIO_COLLECTIVE) < 0)
    throw std::runtime_error("parallel HDF5: cannot set collective transfers");
}

#else

bool parallel_hdf5() { return false; }
void hdf5_access(const Comm&, std::int64_t) { throw std::logic_error("parallel HDF5 is not in this build"); }
void hdf5_collective(std::int64_t) { throw std::logic_error("parallel HDF5 is not in this build"); }

#endif

}  // namespace femorax::parallel
