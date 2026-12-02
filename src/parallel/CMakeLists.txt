# The processes of a multi-node run (docs/design.md, "Multi-node: the plan"): MPI only here; a one-process stub
# without FEMORAX_ENABLE_MPI.
add_library(femorax_parallel comm.cpp)
add_library(femorax::parallel ALIAS femorax_parallel)
target_include_directories(femorax_parallel PUBLIC "${PROJECT_SOURCE_DIR}/src")
if(FEMORAX_ENABLE_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  target_link_libraries(femorax_parallel PRIVATE MPI::MPI_CXX)
  target_compile_definitions(femorax_parallel PRIVATE FEMORAX_HAVE_MPI)
endif()
femorax_set_warnings(femorax_parallel)
