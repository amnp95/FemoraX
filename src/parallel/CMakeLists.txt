# The processes of a multi-node run (docs/design.md, "Multi-node: the plan"): MPI only here; a one-process stub
# without FEMORAX_ENABLE_MPI.
add_library(femorax_parallel comm.cpp ranks.cpp hdf5.cpp)
add_library(femorax::parallel ALIAS femorax_parallel)
target_include_directories(femorax_parallel PUBLIC "${PROJECT_SOURCE_DIR}/src")
if(FEMORAX_ENABLE_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  target_link_libraries(femorax_parallel PRIVATE MPI::MPI_CXX)
  target_compile_definitions(femorax_parallel PRIVATE FEMORAX_HAVE_MPI)
  # A parallel HDF5 (TACC's phdf5 module in place of hdf5): recorders' files written by every process at once
  # (parallel/hdf5.hpp); otherwise the first process writes them.
  if(HDF5_IS_PARALLEL)
    target_link_libraries(femorax_parallel PRIVATE HDF5::HDF5)
    target_compile_definitions(femorax_parallel PRIVATE FEMORAX_HAVE_PARALLEL_HDF5)
  endif()
endif()
femorax_set_warnings(femorax_parallel)
