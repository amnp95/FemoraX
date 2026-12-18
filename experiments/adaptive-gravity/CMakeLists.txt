# Standalone host experiment, deliberately outside the production solver.
if(Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP OR FEMORAX_ENABLE_MPI OR BUILD_SHARED_LIBS)
  message(FATAL_ERROR "Use a static single-process CPU build for the bent pilot")
endif()
find_package(Python3 REQUIRED COMPONENTS Interpreter)
find_package(Eigen3 REQUIRED)
add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/dynamic.cpp"
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/generate.py" "${CMAKE_CURRENT_BINARY_DIR}/dynamic.cpp"
  DEPENDS generate.py trial.cpp "${PROJECT_SOURCE_DIR}/src/exec/explicit_analysis.cpp"
  VERBATIM)
add_executable(bent_gravity trial.cpp)
add_executable(bent_dynamic "${CMAKE_CURRENT_BINARY_DIR}/dynamic.cpp")
add_executable(bent_limits limits.cpp)
foreach(target bent_gravity bent_dynamic bent_limits)
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(${target} PRIVATE Eigen3::Eigen femorax::exec femorax::io)
endforeach()
