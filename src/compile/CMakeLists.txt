# Compile step: host code run once per analysis stage (DOF numbering, renumbering,
# batches, assembly maps, memory estimate). Plain C++, no Kokkos.
add_library(femorax_compile
  dof_numbering.cpp
  renumber.cpp
  batches.cpp
  shapes.cpp
  concrete_laws.cpp
  contacts.cpp
  lts_levels.cpp
  linear_constraints.cpp
  pile_interface.cpp
  pile_patch.cpp
  pile_table.cpp
  pile_slice.cpp
  pile_setup.cpp
  embedded_beam_interface.cpp
  sparsity.cpp
  drm.cpp
  partition.cpp
  distributed.cpp)
add_library(femorax::compile ALIAS femorax_compile)
target_include_directories(femorax_compile PUBLIC "${PROJECT_SOURCE_DIR}/src")
target_link_libraries(femorax_compile PUBLIC femorax::io femorax::physics femorax::parallel)
find_package(Threads REQUIRED)  # the pile interface's setup solves its patch problems in parallel
target_link_libraries(femorax_compile PRIVATE Threads::Threads)
# Eigen: only for the setup of the pile-soil interface (pile_table.cpp: small patch problems on the host;
# embedded_beam_interface.cpp: the exact tie's rows,
# before the run; CLAUDE.md, "Conventions"). Private: no Eigen type in any header.
find_package(Eigen3 3.4 REQUIRED NO_MODULE)
target_link_libraries(femorax_compile PRIVATE Eigen3::Eigen)
femorax_set_warnings(femorax_compile)
