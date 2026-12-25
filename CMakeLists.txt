cmake_minimum_required(VERSION 3.25)

project(FemoraX
  VERSION 0.4.0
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
# CUDA builds hold each kernel twice by default: machine code for the build's GPU generation and
# PTX, which the driver compiles for newer GPUs when the program starts. Off: the machine code
# alone, about half the GPU code (the GPU wheels keep PTX in one program only: docs/design.md,
# "GPU wheels").
option(FEMORAX_CUDA_PTX "CUDA builds: keep the kernels' PTX beside their machine code" ON)
# The install rules of the wheels (src/app/CMakeLists.txt): scikit-build-core sets SKBUILD for the
# CPU wheel; scripts/build_cuda_program.sh sets this for each program of the GPU wheels.
option(FEMORAX_WHEEL "Install the femorax program as the wheels hold it" OFF)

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
# The architecture of the PTX that the machine code is made from. With PTX of 10.0 or newer (Blackwell) nvcc 13.1 did not
# finish a file of the largest kernels (the concrete shells) in an hour; with PTX of 9.0 it takes 104 s. So Blackwell's
# machine code is made from the PTX of 9.0, the same that the H200's is made from (docs/design.md, "GPU wheels").
set(_femorax_max_ptx 90)
if(Kokkos_ENABLE_CUDA AND NOT FEMORAX_CUDA_LANGUAGE)
  # nvcc_wrapper, the C++ compiler of CUDA builds on Linux, compiles every source with nvcc and
  # gives those without an architecture flag its default, sm_80: FemoraX's host-only libraries
  # (io, compile, parallel), which have no kernels but would carry empty 8.0 device code into a
  # program for another generation. They take the build's architecture, as Kokkos' targets do.
  get_target_property(_femorax_kokkos_options Kokkos::kokkoscore INTERFACE_COMPILE_OPTIONS)
  if(_femorax_kokkos_options MATCHES "-arch=sm_([0-9]+)")
    set(_femorax_sm ${CMAKE_MATCH_1})
  endif()
elseif(FEMORAX_CUDA_LANGUAGE)
  set(_femorax_sm ${CMAKE_CUDA_ARCHITECTURES})
endif()
if(_femorax_sm)
  set(_femorax_ptx ${_femorax_sm})
  if(_femorax_sm GREATER _femorax_max_ptx)
    set(_femorax_ptx ${_femorax_max_ptx})
  endif()
  if(FEMORAX_CUDA_PTX AND _femorax_ptx EQUAL _femorax_sm)
    set(_femorax_arch_flags)  # Kokkos' own: machine code and PTX of the same architecture
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:-arch=sm_${_femorax_sm}>")
  else()
    set(_femorax_code "sm_${_femorax_sm}")
    if(FEMORAX_CUDA_PTX)
      string(APPEND _femorax_code ",compute_${_femorax_ptx}")
    endif()
    set(_femorax_arch_flags "-arch=compute_${_femorax_ptx};-code=${_femorax_code}")
  endif()
endif()
if(_femorax_arch_flags)
  if(FEMORAX_USE_SYSTEM_KOKKOS)
    message(FATAL_ERROR "FEMORAX_CUDA_PTX=OFF and Blackwell need the fetched Kokkos (FEMORAX_USE_SYSTEM_KOKKOS=OFF)")
  endif()
  set(_femorax_kokkos_targets kokkoscore kokkoscontainers kokkosalgorithms kokkossimd)
  if(FEMORAX_CUDA_LANGUAGE)
    # CMake's CUDA language names one architecture for both; OFF leaves the flags to these.
    set(CMAKE_CUDA_ARCHITECTURES OFF)
    add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:${_femorax_arch_flags}>")
    foreach(_t IN LISTS _femorax_kokkos_targets)
      if(TARGET ${_t})
        get_target_property(_type ${_t} TYPE)
        if(NOT _type STREQUAL "INTERFACE_LIBRARY")
          set_target_properties(${_t} PROPERTIES CUDA_ARCHITECTURES OFF)
          target_compile_options(${_t} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:${_femorax_arch_flags}>")
        endif()
      endif()
    endforeach()
  else()
    # nvcc_wrapper: Kokkos passes -arch=sm_XY to every compile and link, which nvcc reads as the
    # machine code and the PTX of XY.
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:${_femorax_arch_flags}>")
    foreach(_t IN LISTS _femorax_kokkos_targets)
      if(NOT TARGET ${_t})
        continue()
      endif()
      foreach(_p COMPILE_OPTIONS INTERFACE_COMPILE_OPTIONS LINK_OPTIONS INTERFACE_LINK_OPTIONS)
        get_target_property(_v ${_t} ${_p})
        if(_v)
          string(REGEX REPLACE "-arch=sm_[0-9]+" "${_femorax_arch_flags}" _v "${_v}")
          set_target_properties(${_t} PROPERTIES ${_p} "${_v}")
        endif()
      endforeach()
    endforeach()
  endif()
  message(STATUS "FemoraX CUDA: ${_femorax_arch_flags} (FEMORAX_CUDA_PTX=${FEMORAX_CUDA_PTX})")
endif()
if(FEMORAX_WHEEL AND Kokkos_ENABLE_CUDA AND NOT FEMORAX_CUDA_LANGUAGE)
  # The GPU wheels' programs carry the CUDA runtime, linked statically as nvcc links it by default
  # (and as the Windows build does), so a machine with the NVIDIA driver alone runs them. Kokkos
  # names the shared runtime for nvcc_wrapper builds (its FindTPLCUDA.cmake): CUDA::cudart_static
  # takes its place. The driver library (libcuda) stays a dependency: the driver provides it.
  find_package(CUDAToolkit REQUIRED)
  if(NOT TARGET CUDA)
    message(FATAL_ERROR "FEMORAX_WHEEL: Kokkos' CUDA target not found (FEMORAX_USE_SYSTEM_KOKKOS must be OFF)")
  endif()
  get_target_property(_femorax_cuda_libs CUDA INTERFACE_LINK_LIBRARIES)
  list(TRANSFORM _femorax_cuda_libs REPLACE "^CUDA::cudart$" "CUDA::cudart_static")
  set_target_properties(CUDA PROPERTIES INTERFACE_LINK_LIBRARIES "${_femorax_cuda_libs}")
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
  foreach(_target femorax_exec femorax_exec_units_0 femorax_exec_units_1 femorax_exec_units_2 femorax_exec_units_3
                  femorax_solvers femorax_native femorax femorax_bench_kernels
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
