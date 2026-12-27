# MSVC: the few POSIX functions the tests and benchmarks use (getpid, gethostname, setenv).
if(MSVC)
  include_directories(SYSTEM "${PROJECT_SOURCE_DIR}/cmake/msvc_compat")
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/FI${PROJECT_SOURCE_DIR}/cmake/msvc_compat/unistd.h>"
                      "$<$<COMPILE_LANGUAGE:CUDA>:--pre-include=${PROJECT_SOURCE_DIR}/cmake/msvc_compat/unistd.h>")
endif()

# Benchmark suite. Build it in a Release tree (cpu-release); timings from Debug trees are
# meaningless, and benchmarks/check.py refuses them.
# Benchmark-only Kokkos kernels (bandwidth and FP64 references, timing): not solver code.
add_library(femorax_bench_kernels
  kernels/stream.cpp
  kernels/peak.cpp
  kernels/timing.cpp)
target_include_directories(femorax_bench_kernels PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(femorax_bench_kernels PUBLIC Kokkos::kokkos)
femorax_set_warnings(femorax_bench_kernels)

add_executable(femorax_bench
  bench_main.cpp
  harness.cpp
  bench_stream.cpp
  bench_explicit.cpp
  bench_contacts.cpp
  bench_solvers.cpp
  bench_operator.cpp
  flop_count.cpp)
target_link_libraries(femorax_bench PRIVATE femorax::exec femorax::solvers femorax::compile femorax_bench_kernels)
target_compile_definitions(femorax_bench PRIVATE FEMORAX_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
femorax_set_warnings(femorax_bench)
# flop_count.cpp redefines the keyword double on purpose (it counts the floating-point
# operations of the physics headers through a counting type); Clang-based compilers
# (Intel icpx) warn about a keyword macro.
set_source_files_properties(flop_count.cpp PROPERTIES COMPILE_OPTIONS
  "$<$<CXX_COMPILER_ID:Clang,AppleClang,IntelLLVM>:-Wno-keyword-macro>")

# The pieces of a multi-node run, timed with one or several MPI processes (bench_pieces.cpp; docs/design.md,
# "Multi-node: the plan"). Its model comes from the tests' synthetic models.
add_executable(femorax_bench_pieces bench_pieces.cpp)
target_include_directories(femorax_bench_pieces PRIVATE "${PROJECT_SOURCE_DIR}/tests")
target_link_libraries(femorax_bench_pieces PRIVATE femorax::exec femorax::compile femorax::parallel)
femorax_set_warnings(femorax_bench_pieces)

if(FEMORAX_BUILD_TESTS)
  # Smoke run: every benchmark runs and writes valid JSON. Not a timing check.
  add_test(NAME bench.smoke
           COMMAND femorax_bench --quick --reps 2 --warmup 1
                   --json ${CMAKE_CURRENT_BINARY_DIR}/smoke.json)
endif()
