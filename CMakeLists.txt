cmake_minimum_required(VERSION 3.25)

project(FemoraX
  VERSION 0.2.0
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

# CUDA on Windows: nvcc_wrapper (a bash script) cannot be the C++ compiler there, so Kokkos
# compiles its CUDA code as CMake's CUDA language (Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE),
# with MSVC as nvcc's host compiler, and FemoraX's Kokkos sources are compiled as CUDA too
# (the loop over the targets at the end of this file). Preset: windows-cuda.
set(FEMORAX_CUDA_LANGUAGE OFF)
if(Kokkos_ENABLE_CUDA AND Kokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE)
  set(FEMORAX_CUDA_LANGUAGE ON)
  set(CMAKE_CUDA_STANDARD 20)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)
  enable_language(CUDA)
endif()

if(MSVC)
  # M_PI and friends from <cmath>; UTF-8 sources; no min/max macros from <windows.h>; /bigobj for
  # the translation units that instantiate many kernels (internal_force.cpp passes the default
  # limit of 2^16 sections). nvcc hands the options to MSVC through -Xcompiler.
  add_compile_definitions(_USE_MATH_DEFINES NOMINMAX)
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/utf-8;/bigobj>"
                      "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8,/bigobj>")
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(FemoraXWarnings)
include(FemoraXDeps)
if(FEMORAX_CUDA_LANGUAGE)
  # Kokkos sets CMAKE_CUDA_ARCHITECTURES from its Kokkos_ARCH_* option in its own directory
  # only; FemoraX's CUDA sources take the same architecture (otherwise CMake's default).
  get_target_property(FEMORAX_CUDA_ARCHITECTURES kokkoscore CUDA_ARCHITECTURES)
  if(NOT FEMORAX_CUDA_ARCHITECTURES)
    message(FATAL_ERROR "Kokkos' CUDA architecture not found: set a Kokkos_ARCH_* option")
  endif()
  set(CMAKE_CUDA_ARCHITECTURES ${FEMORAX_CUDA_ARCHITECTURES})
  message(STATUS "FemoraX CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES} (Kokkos')")
endif()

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

if(FEMORAX_CUDA_LANGUAGE)
  # Every C++ source of the targets that use Kokkos, compiled by nvcc (what nvcc_wrapper does on
  # Linux). The host-only libraries (io, compile, parallel) and the physics purity check stay C++.
  foreach(_target femorax_exec femorax_solvers femorax_native femorax femorax_bench_kernels
                  femorax_bench femorax_bench_pieces femorax_unit_tests femorax_test_modes
                  femorax_pieces_mpi_test)
    if(NOT TARGET ${_target})
      continue()
    endif()
    get_target_property(_dir ${_target} SOURCE_DIR)
    get_target_property(_sources ${_target} SOURCES)
    set(_cpp)
    foreach(_s IN LISTS _sources)
      if(_s MATCHES "\\.cpp$")
        cmake_path(ABSOLUTE_PATH _s BASE_DIRECTORY "${_dir}")
        list(APPEND _cpp "${_s}")
      endif()
    endforeach()
    set_source_files_properties(${_cpp} TARGET_DIRECTORY ${_target} PROPERTIES LANGUAGE CUDA)
    # Eigen is host code only in FemoraX (the compile step, `femorax modes`, the tests' references). Eigen 3.4.0's
    # own GPU support does not compile under nvcc with MSVC ("the global scope has no arg"), so it is turned off.
    get_target_property(_libs ${_target} LINK_LIBRARIES)
    if("Eigen3::Eigen" IN_LIST _libs)
      target_compile_definitions(${_target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:EIGEN_NO_CUDA>")
    endif()
  endforeach()
endif()

option(FEMORAX_BENT_PILOT "Build the standalone adaptive gravity CPU experiment" OFF)
if(FEMORAX_BENT_PILOT)
  add_subdirectory(experiments/adaptive-gravity)
endif()
