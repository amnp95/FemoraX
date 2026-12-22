cmake_minimum_required(VERSION 3.25)

project(FemoraX
  VERSION 0.2.1
  DESCRIPTION "GPU-native finite element solver for dynamic soil-structure interaction analysis"
  LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(FEMORAX_BUILD_TESTS "Build the FemoraX test suite" ON)
option(FEMORAX_WERROR "Treat compiler warnings as errors in FemoraX targets" OFF)
option(FEMORAX_BUILD_BENCHMARKS "Build the benchmark suite" ON)
option(FEMORAX_USE_SYSTEM_KOKKOS "Use an installed Kokkos (must be the pinned version)" OFF)
option(FEMORAX_ENABLE_MPI "Several processes (multi-GPU, multi-node) through MPI; off: one process" OFF)

if(MSVC)
  # M_PI and friends from <cmath>; UTF-8 sources; no min/max macros from <windows.h>; /bigobj for
  # the translation units that instantiate many kernels (internal_force.cpp passes the default
  # limit of 2^16 sections).
  add_compile_definitions(_USE_MATH_DEFINES NOMINMAX)
  add_compile_options(/utf-8 /bigobj)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(FemoraXWarnings)
include(FemoraXDeps)

configure_file(src/femorax_version.hpp.in
               "${CMAKE_CURRENT_BINARY_DIR}/generated/femorax_version.hpp" @ONLY)

if(FEMORAX_BUILD_TESTS)
  enable_testing()
endif()

add_subdirectory(src/physics)
add_subdirectory(src/io)
add_subdirectory(src/parallel)
add_subdirectory(src/compile)
add_subdirectory(src/native)
add_subdirectory(src/solvers)
add_subdirectory(src/exec)
add_subdirectory(src/app)
if(FEMORAX_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

if(FEMORAX_BUILD_TESTS)
  add_subdirectory(tests)
endif()

option(FEMORAX_BENT_PILOT "Build the standalone adaptive gravity CPU experiment" OFF)
if(FEMORAX_BENT_PILOT)
  add_subdirectory(experiments/adaptive-gravity)
endif()
