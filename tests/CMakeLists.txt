# MSVC: the few POSIX functions the tests and benchmarks use (getpid, gethostname, setenv).
if(MSVC)
  include_directories(SYSTEM "${PROJECT_SOURCE_DIR}/cmake/msvc_compat")
  add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/FI${PROJECT_SOURCE_DIR}/cmake/msvc_compat/unistd.h>"
                      "$<$<COMPILE_LANGUAGE:CUDA>:--pre-include=${PROJECT_SOURCE_DIR}/cmake/msvc_compat/unistd.h>")
endif()

include(GoogleTest)

# Eigen: test-only reference solver (docs/design.md, "Linear solvers"; docs/dependencies.md).
find_package(Eigen3 3.4 REQUIRED NO_MODULE)

# ---------------------------------------------------------------------------
# Unit tests: one executable, run by CTest per test case and, in addition, as a whole
# with 1 and 8 OpenMP threads so thread-count dependence shows up.
# ---------------------------------------------------------------------------
add_executable(femorax_unit_tests
  unit/main.cpp
  unit/test_contracts.cpp
  unit/test_elastic_isotropic.cpp
  unit/test_elastic_isotropic_reference.cpp
  unit/test_std_brick.cpp
  unit/test_std_brick_reference.cpp
  unit/test_shells.cpp
  unit/test_layered_shell_kernels.cpp
  unit/test_damped_shell_kernels.cpp
  unit/test_shell_kernels.cpp
  unit/test_cable_link_kernels.cpp
  unit/test_solved_contacts.cpp
  unit/test_tetrahedra.cpp
  unit/test_tetrahedra_run.cpp
  unit/test_ssp_brick.cpp
  unit/test_ssp_brick_reference.cpp
  unit/test_pdmy.cpp
  unit/test_pdmy_reference.cpp
  unit/test_pdmy02.cpp
  unit/test_pdmy02_reference.cpp
  unit/test_pdmy03.cpp
  unit/test_pdmy03_reference.cpp
  unit/test_multi_yield_state.cpp
  unit/test_drucker_prager.cpp
  unit/test_drucker_prager_reference.cpp
  unit/test_uniform_damping.cpp
  unit/test_memory_estimate.cpp
  unit/test_pimy.cpp
  unit/test_pimy_reference.cpp
  unit/test_j2cyclic.cpp
  unit/test_j2cyclic_reference.cpp
  unit/test_manzari_dafalias.cpp
  unit/test_manzari_dafalias_reference.cpp
  unit/test_material_state.cpp
  unit/test_memory_contract.cpp
  unit/test_dof_numbering.cpp
  unit/test_renumber.cpp
  unit/test_slot_gather.cpp
  unit/test_sym_eigen.cpp
  unit/test_internal_force.cpp
  unit/test_ground_motion.cpp
  unit/test_layout.cpp
  unit/test_shapes.cpp
  unit/test_vector_ops.cpp
  unit/test_sparsity.cpp
  unit/test_reference_assembly.cpp
  unit/test_matrix_free_operator.cpp
  unit/test_cg.cpp
  unit/test_gmres.cpp
  unit/test_implicit.cpp
  unit/test_runtime.cpp
  unit/test_drm_setup.cpp
  unit/test_drm_free_field.cpp
  unit/test_local_time_stepping.cpp
  unit/test_lts_damped.cpp
  unit/test_lts_levels.cpp
  unit/test_lts_3d.cpp
  unit/test_elastic_section_3d.cpp
  unit/test_crd_transf_3d.cpp
  unit/test_disp_beam_3d.cpp
  unit/test_force_beam_3d.cpp
  unit/test_uniaxial.cpp
  unit/test_fiber_section_3d.cpp
  unit/test_plastic_damage_concrete.cpp
  unit/test_layered_shell_section.cpp
  unit/test_inelastic_shells.cpp
  unit/test_damped_shells.cpp
  unit/test_fiber_beam_3d.cpp
  unit/test_section_aggregator.cpp
  unit/test_parallel_section.cpp
  unit/test_truss_section_3d.cpp
  unit/test_cable_3d.cpp
  unit/test_link_3d.cpp
  unit/test_plastic_steel.cpp
  unit/test_pml_3d.cpp
  unit/test_embedded_node_contact.cpp
  unit/test_beam_output.cpp
  unit/test_beam_loads.cpp
  unit/test_beam_kernels.cpp
  unit/test_linear_constraints.cpp
  unit/test_pile_interface.cpp
  unit/test_pile_patch.cpp
  unit/test_pile_table.cpp
  unit/test_pile_slice.cpp
  unit/test_pile_spring.cpp
  unit/test_pile_yield.cpp
  unit/test_pile_setup.cpp
  unit/test_pile_run.cpp
  unit/test_activation.cpp
  unit/test_purpose_stages.cpp
  unit/test_partition.cpp
  unit/test_pile_shake.cpp
  unit/test_pile_profiles.cpp
  unit/test_pile_femora.cpp
  unit/test_embedded_beam_interface.cpp)
target_link_libraries(femorax_unit_tests PRIVATE femorax::exec femorax::solvers femorax::compile GTest::gtest
                      Eigen3::Eigen HDF5::HDF5)
# test_contracts.cpp declares mock elements and materials whose traits only the concepts
# read; Clang-based compilers (Intel icpx) report them as unused constants.
set_source_files_properties(unit/test_contracts.cpp PROPERTIES COMPILE_OPTIONS
  "$<$<CXX_COMPILER_ID:Clang,AppleClang,IntelLLVM>:-Wno-unused-const-variable;-Wno-unneeded-internal-declaration>")
target_compile_definitions(femorax_unit_tests PRIVATE
  FEMORAX_REFERENCE_DATA="${PROJECT_SOURCE_DIR}/tests/reference/data")
femorax_set_warnings(femorax_unit_tests)

# A test tool, not part of FemoraX: the lowest modes of a small model from the matrix-free
# operator's K and M with Eigen, for the comparison with OpenSees' `eigen`
# (tests/system/femora_frame/modes_check.sh).
add_executable(femorax_test_modes tools/modes.cpp)
target_link_libraries(femorax_test_modes PRIVATE femorax::exec femorax::solvers femorax::compile Eigen3::Eigen
                      HDF5::HDF5)
femorax_set_warnings(femorax_test_modes)

# ctest runs these cases in parallel (-j); with every case on all hardware threads the
# OpenMP threads oversubscribe the machine and spin-wait each other to a crawl (the implicit
# tests launch many small kernels). Each case gets 2 threads; thread-count dependence is
# covered by the whole-binary runs below.
gtest_discover_tests(femorax_unit_tests
  TEST_PREFIX "unit."
  DISCOVERY_MODE PRE_TEST
  TEST_FILTER "-MemoryEstimate.*"
  PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
# The memory estimate compares with the device's free memory: alone on the machine, because
# other tests on the same GPU change what it reports (Intel's runtime then reported 0 bytes).
add_test(NAME unit.MemoryEstimate.WithinTenPercentOfTheAllocatedPeak
         COMMAND femorax_unit_tests --gtest_filter=MemoryEstimate.*)
set_tests_properties(unit.MemoryEstimate.WithinTenPercentOfTheAllocatedPeak PROPERTIES
  RUN_SERIAL TRUE ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")

# Threaded release builds (OpenMP; Kokkos' Threads backend on Windows): the whole binary again
# with 1 and 8 threads (thread-count dependence). Not in Debug builds (debug, UBSan, ASan): there
# every case already ran on its own, and the repeats cost most of their test time
# (single-threaded UBSan: 23 minutes). The Threads backend gets its count through
# OMP_NUM_THREADS, as users set it (src/exec/runtime.cpp).
if((Kokkos_ENABLE_OPENMP OR Kokkos_ENABLE_THREADS) AND NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
  foreach(nthreads 1 8)
    if(Kokkos_ENABLE_OPENMP)
      add_test(NAME unit_all.threads${nthreads}
               COMMAND femorax_unit_tests --kokkos-num-threads=${nthreads})
    else()
      add_test(NAME unit_all.threads${nthreads} COMMAND femorax_unit_tests)
      set_tests_properties(unit_all.threads${nthreads} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=${nthreads}")
    endif()
    # The 8-thread run alone on the machine, for the same reason.
    if(nthreads GREATER 1)
      set_tests_properties(unit_all.threads${nthreads} PROPERTIES RUN_SERIAL TRUE)
    endif()
  endforeach()
endif()

# ---------------------------------------------------------------------------
# Physics purity (CLAUDE.md rule 2)
# 1. Source scan for forbidden constructs and includes.
# 2. Each physics header compiles on its own, without exceptions or RTTI and without
#    Kokkos on the include path (part of the default build, so a violation breaks it).
# ---------------------------------------------------------------------------
add_test(NAME physics_purity.scan
         COMMAND ${CMAKE_COMMAND} -DPHYSICS_DIR=${PROJECT_SOURCE_DIR}/src/physics
                 -P ${PROJECT_SOURCE_DIR}/cmake/CheckPhysicsPurity.cmake)

# The scanner must find every planted violation in the fixture (and nothing else:
# the fixture also holds allowed constructs).
add_test(NAME physics_purity.scan_rejects_violations
         COMMAND ${CMAKE_COMMAND}
                 -DPHYSICS_DIR=${CMAKE_CURRENT_SOURCE_DIR}/purity/bad_physics
                 -P ${PROJECT_SOURCE_DIR}/cmake/CheckPhysicsPurity.cmake)
set_tests_properties(physics_purity.scan_rejects_violations PROPERTIES
  PASS_REGULAR_EXPRESSION "physics purity check: 14 violation\\(s\\)")

file(GLOB_RECURSE FEMORAX_PHYSICS_HEADERS CONFIGURE_DEPENDS
     "${PROJECT_SOURCE_DIR}/src/physics/*.hpp")
set(purity_sources "")
foreach(header IN LISTS FEMORAX_PHYSICS_HEADERS)
  file(RELATIVE_PATH rel "${PROJECT_SOURCE_DIR}/src" "${header}")
  string(MAKE_C_IDENTIFIER "${rel}" ident)
  set(tu "${CMAKE_CURRENT_BINARY_DIR}/purity/${ident}.cpp")
  file(CONFIGURE OUTPUT "${tu}" CONTENT "#include \"${rel}\"\n" @ONLY)
  list(APPEND purity_sources "${tu}")
endforeach()
add_library(femorax_physics_standalone OBJECT ${purity_sources})
target_link_libraries(femorax_physics_standalone PRIVATE femorax::physics)  # no Kokkos
if(MSVC)
  target_compile_options(femorax_physics_standalone PRIVATE /EHs-c- /GR-)
  target_compile_definitions(femorax_physics_standalone PRIVATE _HAS_EXCEPTIONS=0)
else()
  target_compile_options(femorax_physics_standalone PRIVATE -fno-exceptions -fno-rtti)
endif()
femorax_set_warnings(femorax_physics_standalone)

# ---------------------------------------------------------------------------
# Command-line program
# ---------------------------------------------------------------------------
add_test(NAME app.version COMMAND femorax --version)
set_tests_properties(app.version PROPERTIES
  PASS_REGULAR_EXPRESSION "^femorax ${PROJECT_VERSION}")
add_test(NAME app.info COMMAND femorax info)
set(expected_spaces "Serial")
if(Kokkos_ENABLE_OPENMP)
  string(APPEND expected_spaces ".*OpenMP")
endif()
if(Kokkos_ENABLE_THREADS)
  string(APPEND expected_spaces ".*Threads")
endif()
if(Kokkos_ENABLE_CUDA)
  string(APPEND expected_spaces ".*Cuda")
endif()
if(Kokkos_ENABLE_SYCL)
  string(APPEND expected_spaces ".*SYCL")
endif()
set_tests_properties(app.info PROPERTIES
  PASS_REGULAR_EXPRESSION "Kokkos ${FEMORAX_KOKKOS_VERSION}.*execution spaces:.*${expected_spaces}")
# Kokkos' Threads backend as the default (Windows): the count from OMP_NUM_THREADS, named by `femorax info`.
if(Kokkos_ENABLE_THREADS AND NOT (Kokkos_ENABLE_OPENMP OR Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP OR Kokkos_ENABLE_SYCL))
  add_test(NAME app.info_threads COMMAND femorax info)
  set_tests_properties(app.info_threads PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=3"
    PASS_REGULAR_EXPRESSION "default space: Threads \\(concurrency 3,.*threads: 3 \\(OMP_NUM_THREADS\\)")
  # Without OMP_NUM_THREADS (or Kokkos' own settings), Windows takes every physical core.
  if(WIN32)
    add_test(NAME app.info_threads_default COMMAND femorax info)
    set_tests_properties(app.info_threads_default PROPERTIES
      ENVIRONMENT_MODIFICATION "OMP_NUM_THREADS=unset:;KOKKOS_NUM_THREADS=unset:"
      PASS_REGULAR_EXPRESSION "threads: [1-9][0-9]* \\(every physical core")
  endif()
endif()
add_test(NAME app.unknown_command COMMAND femorax frobnicate)
set_tests_properties(app.unknown_command PROPERTIES WILL_FAIL TRUE)

# ---------------------------------------------------------------------------
# Model reader: fixtures written by Python (h5py, from .venv), read by C++.
# ---------------------------------------------------------------------------
set(FEMORAX_IO_FIXTURES "${CMAKE_CURRENT_BINARY_DIR}/io_fixtures")
add_test(NAME io.make_fixtures
         COMMAND ${FEMORAX_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/io/make_fixtures.py
                 ${FEMORAX_IO_FIXTURES})
set_tests_properties(io.make_fixtures PROPERTIES FIXTURES_SETUP io_fixtures)
# The model-file comparison tool (schema/v0/compare_models.py: Femora's direct export against the converted Tcl).
add_test(NAME io.compare_models
         COMMAND ${FEMORAX_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/io/test_compare_models.py
                 ${CMAKE_CURRENT_BINARY_DIR}/io_compare_models)
# The GPU wheels' choice of a program for the card (python/femorax_cuda; docs/design.md, "GPU wheels").
add_test(NAME python.femorax_cuda
         COMMAND ${FEMORAX_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/python/test_femorax_cuda.py)

add_executable(femorax_io_tests
  io/test_model_reader.cpp)
target_link_libraries(femorax_io_tests PRIVATE femorax::io GTest::gtest_main)
femorax_set_warnings(femorax_io_tests)
gtest_discover_tests(femorax_io_tests
  TEST_PREFIX "io."
  DISCOVERY_MODE PRE_TEST
  PROPERTIES FIXTURES_REQUIRED io_fixtures
             ENVIRONMENT "FEMORAX_IO_FIXTURES=${FEMORAX_IO_FIXTURES}")

# The command-line check: exit 0 for a valid model, 3 unsupported, 4 invalid.
foreach(case IN ITEMS "explicit;0" "implicit_newmark;0" "element_type;3" "duplicate_node;4")
  list(GET case 0 name)
  list(GET case 1 code)
  add_test(NAME app.check.${name}
           COMMAND ${CMAKE_COMMAND} -DCMD=$<TARGET_FILE:femorax>
                   -DARGS=check\;${FEMORAX_IO_FIXTURES}/${name}.femorax.h5
                   -DEXPECTED=${code}
                   -P ${PROJECT_SOURCE_DIR}/cmake/RunExpectExit.cmake)
  set_tests_properties(app.check.${name} PROPERTIES FIXTURES_REQUIRED io_fixtures)
endforeach()

# Femora's progress records (`femorax run --progress`, src/exec/progress.hpp): a stage's start with its process step,
# its end; seconds for a dynamic stage, percent for one solved by dynamic relaxation. Without --progress, none. Two
# threads: the models are small, and every core makes their many small kernels slow.
# Each test in its own folder: tests run at once, and two runs of a model would write the same recorder files.
set(_progress_dir "${CMAKE_CURRENT_BINARY_DIR}/app_run_progress")
file(MAKE_DIRECTORY "${_progress_dir}/explicit" "${_progress_dir}/relaxation" "${_progress_dir}/off")
add_test(NAME app.run_progress.explicit
         COMMAND femorax run ${FEMORAX_IO_FIXTURES}/explicit.femorax.h5 --progress
         WORKING_DIRECTORY "${_progress_dir}/explicit")
set_tests_properties(app.run_progress.explicit PROPERTIES FIXTURES_REQUIRED io_fixtures
  ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false"
  PASS_REGULAR_EXPRESSION "FEMORA_PROGRESS\\|MODEL\\|elements=[0-9]+\\|equations=[0-9]+\\|memory=[0-9]+\\|free=[0-9]+\\|device=[A-Za-z]+\\|threads=[0-9]+\nFEMORA_PROGRESS\\|LOG\\|femorax: [0-9]+ elements.*FEMORA_PROGRESS\\|START\\|frequency_sweep\\|10\\|s\\|0\\|000004\n.*FEMORA_PROGRESS\\|END\\|frequency_sweep\\|10\\|10\\|s\\|method=explicit\\|scheme=[A-Za-z]+\\|steps=[0-9]+\\|dt=[^|]+\\|stable=[^|]+\\|smallest=[^|]+\\|shortened=0\\|min_dt=[^|]+\\|seconds=[^|]+\nFEMORA_PROGRESS\\|LOG\\|femorax: stage frequency_sweep: .*FEMORA_PROGRESS\\|DONE\\|seconds=[^|]+\\|records=[0-9]+\n"
  FAIL_REGULAR_EXPRESSION "(^|\n)femorax: (stage|done)")
add_test(NAME app.run_progress.relaxation
         COMMAND femorax run ${FEMORAX_IO_FIXTURES}/relaxation_static.femorax.h5 --progress
         WORKING_DIRECTORY "${_progress_dir}/relaxation")
set_tests_properties(app.run_progress.relaxation PROPERTIES FIXTURES_REQUIRED io_fixtures
  ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false"
  PASS_REGULAR_EXPRESSION "FEMORA_PROGRESS\\|START\\|gravity\\|100\\|%\\|0\\|000000\n.*FEMORA_PROGRESS\\|END\\|gravity\\|100\\|100\\|%\\|method=relaxation\\|steps=10\\|pseudo_steps=[0-9]+\\|pieces=[0-9]+\\|ratio=[^|]+\\|tolerance=1e-05\\|seconds=[^|]+\n.*FEMORA_PROGRESS\\|END\\|frequency_sweep\\|10\\|10\\|s\\|method=implicit\\|scheme=Newmark\\|algorithm=Linear\\|steps=10000\\|newton=1\\|krylov=[^|]+\\|solver=cg\\|retries=0\\|substepped=0\\|seconds=[^|]+\n"
  FAIL_REGULAR_EXPRESSION "(^|\n)femorax: (stage|done)")
add_test(NAME app.run_progress.off
         COMMAND femorax run ${FEMORAX_IO_FIXTURES}/relaxation_static.femorax.h5
         WORKING_DIRECTORY "${_progress_dir}/off")
set_tests_properties(app.run_progress.off PROPERTIES FIXTURES_REQUIRED io_fixtures
  ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false"
  FAIL_REGULAR_EXPRESSION "FEMORA_PROGRESS")

# The system tests are shell scripts. Windows cannot run them directly: there they run with Git
# for Windows' bash, found next to git (the bash on a plain Windows PATH is WSL's, which cannot
# run this build's programs). Elsewhere FEMORAX_SH is empty and the scripts run themselves.
set(FEMORAX_SH "")
if(WIN32)
  find_package(Git QUIET)
  if(GIT_FOUND)
    get_filename_component(_git_dir "${GIT_EXECUTABLE}" DIRECTORY)
    find_program(FEMORAX_BASH bash NO_DEFAULT_PATH
                 PATHS "${_git_dir}/../bin" "${_git_dir}/../usr/bin" "${_git_dir}")
  endif()
  if(FEMORAX_BASH)
    set(FEMORAX_SH "${FEMORAX_BASH}" -o igncr)  # igncr: a CRLF checkout of the scripts runs too
  else()
    message(STATUS "FemoraX tests: no Git for Windows bash found; the shell-script system tests will fail")
  endif()
endif()

# System test: VTKHDF output read by femora.results, against OpenSees. Needs the reference
# build with HDF5 >= 1.12 (tests/reference/README.md) and Femora in .venv
# (docs/dependencies.md); skipped otherwise.
set(FEMORAX_OPENSEES "${PROJECT_SOURCE_DIR}/build/reference/opensees/OpenSees" CACHE FILEPATH
    "OpenSees executable of the reference build")
set(FEMORAX_VENV_PYTHON "${PROJECT_SOURCE_DIR}/.venv/bin/python")
# Machines whose presets name another interpreter (Vista: .venv-vista; /work is shared with
# Stampede3, whose .venv does not resolve there): the stored-reference system tests use it. Before
# 2026-11-21 they were silently not registered on Vista.
# Lonestar6 shares /work too, and there Stampede3's .venv resolves (the same module Python) but
# has none of its packages: a .venv that cannot import numpy and h5py is not used either.
set(_venv_ok FALSE)
if(EXISTS "${FEMORAX_VENV_PYTHON}")
  execute_process(COMMAND ${FEMORAX_VENV_PYTHON} -c "import numpy, h5py" RESULT_VARIABLE _venv_rc
                  OUTPUT_QUIET ERROR_QUIET)
  if(_venv_rc EQUAL 0)
    set(_venv_ok TRUE)
  endif()
endif()
if(NOT _venv_ok AND EXISTS "${FEMORAX_PYTHON}")
  set(FEMORAX_VENV_PYTHON "${FEMORAX_PYTHON}")
endif()
# The tests that read results with femora.results or export with Femora need Femora in that
# interpreter (docs/dependencies.md); the others need numpy and h5py only.
set(FEMORAX_HAVE_FEMORA FALSE)
if(EXISTS "${FEMORAX_VENV_PYTHON}")
  execute_process(COMMAND ${FEMORAX_VENV_PYTHON} -c "import femora" RESULT_VARIABLE _femora_rc
                  OUTPUT_QUIET ERROR_QUIET)
  if(_femora_rc EQUAL 0)
    set(FEMORAX_HAVE_FEMORA TRUE)
    if(NOT EXISTS "${PROJECT_SOURCE_DIR}/../Femora/examples")
      message(WARNING "FemoraX tests: no Femora clone beside the source folder (${PROJECT_SOURCE_DIR}/../Femora): the tests "
                      "that run its examples are not registered (system.femora_direct_export, "
                      "system.femora_braced_frame_matrix_vs_opensees, system.femora_verification.*). In a git worktree, link it there.")
    endif()
  else()
    message(STATUS "FemoraX tests: no femora in ${FEMORAX_VENV_PYTHON}: the system tests that need "
                   "it are not registered (vtkhdf_single_precision, nonlinear, wide_column, femora_example)")
  endif()
endif()
if(EXISTS "${FEMORAX_OPENSEES}" AND EXISTS "${FEMORAX_VENV_PYTHON}")
  add_test(NAME system.vtkhdf_vs_opensees
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/soil_column/vtkhdf_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_OPENSEES} ${FEMORAX_VENV_PYTHON}
                   ${CMAKE_CURRENT_BINARY_DIR}/system_vtkhdf)
  set_tests_properties(system.vtkhdf_vs_opensees PROPERTIES TIMEOUT 300)
  # Implicit stages (consistent mass; dynamic and static gravity; Linear and Newton).
  add_test(NAME system.implicit_vs_opensees
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/soil_column/implicit_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_OPENSEES} ${FEMORAX_VENV_PYTHON}
                   ${CMAKE_CURRENT_BINARY_DIR}/system_implicit)
  set_tests_properties(system.implicit_vs_opensees PROPERTIES TIMEOUT 600)
endif()
# The validation matrix of the structural elements on Femora's braced-frame example: each case
# exported by Femora, run by OpenSees and FemoraX (tests/system/femora_frame/matrix_check.sh).
# Live: needs the OpenSees reference build, the femora package and the Femora clone.
if(EXISTS "${FEMORAX_OPENSEES}" AND FEMORAX_HAVE_FEMORA
   AND EXISTS "${PROJECT_SOURCE_DIR}/../Femora/examples/buildings/steel_concentrically_braced_frame_3d.py")
  if(Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP OR Kokkos_ENABLE_SYCL)
    # On a GPU the cases share the device, and each step of these small models is thousands of small
    # launches: three cases at a time (an A100, 2026-12-10: all twelve at once took past 900 s, three at a time 24 min).
    set(matrix_jobs 3)
    set(matrix_timeout 3600)
  else()
    set(matrix_jobs 0)  # every case at once, two threads each
    set(matrix_timeout 900)
  endif()
  add_test(NAME system.femora_braced_frame_matrix_vs_opensees
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/femora_frame/matrix_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_OPENSEES} ${FEMORAX_VENV_PYTHON}
                   ${PROJECT_SOURCE_DIR}/../Femora ${CMAKE_CURRENT_BINARY_DIR}/system_femora_frame_matrix ${matrix_jobs})
  set_tests_properties(system.femora_braced_frame_matrix_vs_opensees PROPERTIES TIMEOUT ${matrix_timeout}
                       PROCESSORS 24)
endif()
# Femora's direct export (model.export) against its Tcl export, converted: Femora's soil column and
# braced frame run the same in FemoraX, the pile example writes the same pile interface, the
# elastic cantilever bends as Euler-Bernoulli says (tests/system/femora_export/export_check.sh). Skipped (exit 77)
# while the femora package has no Model.export.
if(FEMORAX_HAVE_FEMORA AND EXISTS "${PROJECT_SOURCE_DIR}/../Femora/examples/buildings/steel_concentrically_braced_frame_3d.py")
  add_test(NAME system.femora_direct_export
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/femora_export/export_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${PROJECT_SOURCE_DIR}/../Femora
                   ${CMAKE_CURRENT_BINARY_DIR}/system_femora_direct_export)
  # On a GPU the frame's thousands of small launches share the card with other tests (as the frame matrix's below).
  if(Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP OR Kokkos_ENABLE_SYCL)
    set(export_timeout 1800)
  else()
    set(export_timeout 600)
  endif()
  set_tests_properties(system.femora_direct_export PROPERTIES TIMEOUT ${export_timeout} SKIP_RETURN_CODE 77)
endif()
if(FEMORAX_HAVE_FEMORA)
  # Femora's shells and tetrahedra: a small house of reinforced concrete walls and a slab, written by Femora and converted from its
  # Tcl, and columns and slabs against theory (tests/system/femora_export/shell_house.py). Skipped while femora has no shells.
  add_test(NAME system.femora_shells_and_tetrahedra
           COMMAND ${FEMORAX_VENV_PYTHON} ${PROJECT_SOURCE_DIR}/tests/system/femora_export/shell_house.py
                   $<TARGET_FILE:femorax> ${CMAKE_CURRENT_BINARY_DIR}/system_femora_shells)
  set_tests_properties(system.femora_shells_and_tetrahedra PROPERTIES TIMEOUT 600 SKIP_RETURN_CODE 77
                       ENVIRONMENT "OMP_NUM_THREADS=4")
endif()
# Femora's verification gallery (examples/verification in the Femora clone): each case writes one model
# for OpenSees and FemoraX, runs both and checks them against each other and a closed form
# (tests/system/femora_verification/verification_check.sh). Skipped (exit 77) while the Femora clone
# has no purpose stages or no such case. Release host builds only: the cases' tolerances are a host build's, and
# device builds are checked against host results by the other system tests; the cases run thousands of
# steps in both programs, past their timeouts in Debug and sanitizer builds (2026-12-10: the pile, the
# braced frame and the nonlinear column), whose code paths the unit tests cover.
if(EXISTS "${FEMORAX_OPENSEES}" AND FEMORAX_HAVE_FEMORA AND EXISTS "${PROJECT_SOURCE_DIR}/../Femora/examples"
   AND NOT (Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP OR Kokkos_ENABLE_SYCL) AND CMAKE_BUILD_TYPE STREQUAL "Release")
  foreach(case_timeout IN ITEMS "elastic_cantilever:120" "layered_elastic_soil_column:900"
                                "nonlinear_layered_soil_column:1200" "braced_frame:1500" "rc_fiber_column:600"
                                "staged_construction:300" "uniform_damping:300" "laterally_loaded_pile:600"
                                "drm_box:1200")
    string(REPLACE ":" ";" case_timeout "${case_timeout}")
    list(GET case_timeout 0 verification_case)
    list(GET case_timeout 1 verification_timeout)
    add_test(NAME system.femora_verification.${verification_case}
             COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/femora_verification/verification_check.sh
                     $<TARGET_FILE:femorax> ${FEMORAX_OPENSEES} ${FEMORAX_VENV_PYTHON} ${PROJECT_SOURCE_DIR}/../Femora
                     ${CMAKE_CURRENT_BINARY_DIR}/system_femora_verification_${verification_case} ${verification_case})
    set_tests_properties(system.femora_verification.${verification_case}
                         PROPERTIES TIMEOUT ${verification_timeout} SKIP_RETURN_CODE 77)
  endforeach()
endif()
# The rotated two-pile bent's gravity (Femora's experimental bent example, purpose stages): OpenSees' exact pile tie as
# relaxation's mass blocks, the sand's plastic balance in pieces; the pile heads within 0.1 % of an independent damped
# implicit gravity (tests/system/bent_gravity/bent_gravity_check.sh; docs/design.md, "General gravity"). Release host
# builds only, as the gallery: 4.4 min on 16 Grace threads.
if(FEMORAX_HAVE_FEMORA AND EXISTS "${PROJECT_SOURCE_DIR}/../Femora/examples"
   AND NOT (Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP OR Kokkos_ENABLE_SYCL) AND CMAKE_BUILD_TYPE STREQUAL "Release")
  add_test(NAME system.bent_gravity
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/bent_gravity/bent_gravity_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${PROJECT_SOURCE_DIR}/../Femora
                   ${CMAKE_CURRENT_BINARY_DIR}/system_bent_gravity)
  set_tests_properties(system.bent_gravity PROPERTIES TIMEOUT 1500 PROCESSORS 16 SKIP_RETURN_CODE 77
                       ENVIRONMENT "OMP_NUM_THREADS=16;OMP_PROC_BIND=false")
endif()
# Single-precision VTKHDF output against the double output of the same run (no OpenSees).
if(FEMORAX_HAVE_FEMORA)
  add_test(NAME system.vtkhdf_single_precision
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/soil_column/single_precision_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_single_precision)
  set_tests_properties(system.vtkhdf_single_precision PROPERTIES TIMEOUT 300)
endif()
# Nonlinear (PressureDependMultiYield) cases against stored OpenSees output: OpenSees does
# not run (tests/system/soil_column/nonlinear_references.sh stores it).
if(EXISTS "${FEMORAX_VENV_PYTHON}")
  # A device build (CUDA, HIP or SYCL) compares at the GPU tolerances.
  if(Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP OR Kokkos_ENABLE_SYCL)
    set(femorax_device_build TRUE)
  else()
    set(femorax_device_build FALSE)
  endif()
  if(femorax_device_build)
    set(femorax_backend gpu)
  else()
    set(femorax_backend host)
  endif()
  if(FEMORAX_HAVE_FEMORA)
  add_test(NAME system.nonlinear_vs_stored_opensees
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/soil_column/nonlinear_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_nonlinear
                   ${femorax_backend})
  set_tests_properties(system.nonlinear_vs_stored_opensees PROPERTIES TIMEOUT 900)
  # A wide column (n x n x 25, laminar sides) against the stored 1 x 1 x 25 OpenSees output:
  # every vertical line must move as the single column does (docs/deviations.md, "Wide
  # columns"). 30 x 30 on GPUs (about 2 minutes on the laptop); 6 x 6 in host Release builds
  # (about 2 minutes; the 30 x 30 run takes 15). Not in Debug builds (cpu-debug, cpu-asan),
  # where it would take far longer than the rest of the suite.
  if(femorax_device_build)
    set(femorax_wide_n 30)
  else()
    set(femorax_wide_n 6)
  endif()
  if(femorax_device_build OR NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
  add_test(NAME system.wide_column_vs_stored_opensees
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/soil_column/wide_column_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_wide_column
                   ${femorax_wide_n} 2e-5)
  set_tests_properties(system.wide_column_vs_stored_opensees PROPERTIES TIMEOUT 900)
  endif()
  # Femora's own nonlinear layered soil column (its example, exported by Femora, on a 2 s
  # window of its motion) against stored OpenSees output (femora_example_reference.sh).
  add_test(NAME system.femora_example_vs_stored_opensees
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/femora_example/femora_example_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_femora_example
                   ${femorax_backend})
  set_tests_properties(system.femora_example_vs_stored_opensees PROPERTIES TIMEOUT 900)
  endif()  # FEMORAX_HAVE_FEMORA
  # The converter's beam commands (schema 1.1) end to end: a Tcl cantilever converted, checked
  # and run implicit and explicit (tests/system/beam_cantilever/beam_check.sh).
  add_test(NAME system.beam_cantilever_conversion
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/beam_cantilever/beam_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_beam_cantilever)
  # The converter's force-beam command (schema 1.3) end to end: the same cantilever as
  # nonlinearBeamColumn elements, against its displacement-beam run (an elastic prismatic member:
  # the same stiffness and mass; tests/system/beam_cantilever/force_beam_check.sh). GPUs: rounding
  # of the solves.
  if(femorax_device_build)
    set(femorax_force_beam_tol 1e-7)
  else()
    set(femorax_force_beam_tol 1e-9)
  endif()
  add_test(NAME system.force_beam_cantilever_conversion
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/beam_cantilever/force_beam_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_force_beam_cantilever
                   ${femorax_force_beam_tol})
  # A pile tied into a soil column against stored OpenSees output (beams, bricks, equalDOF,
  # Newmark; tests/system/pile_in_soil/pile_check.sh). GPUs: rounding of the solves.
  if(femorax_device_build)
    set(femorax_pile_tol 1e-8)
  else()
    set(femorax_pile_tol 1e-12)
  endif()
  add_test(NAME system.pile_in_soil_vs_stored_opensees
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/pile_in_soil/pile_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_pile_in_soil
                   ${femorax_pile_tol})
  # The same pile as force-based beams (schema 1.3) against OpenSees' own nonlinearBeamColumn run
  # of it (stored; pile_check.sh, "force").
  add_test(NAME system.force_beam_pile_in_soil_vs_stored_opensees
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/pile_in_soil/pile_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON}
                   ${CMAKE_CURRENT_BINARY_DIR}/system_force_beam_pile_in_soil ${femorax_pile_tol} force)
  # Rigid links, a rigid diaphragm and embedded nodes against stored OpenSees output: the frame
  # to rounding, the embedded pile converging to FemoraX's exact tie as 1 / K
  # (tests/system/constraints/constraints_check.sh).
  add_test(NAME system.constraints_vs_stored_opensees
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/constraints/constraints_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_constraints
                   ${femorax_pile_tol})
  # A two-storey 3D frame, one force-based beam per member (PDelta columns, joint offsets, 3 to 7
  # Lobatto points), against OpenSees' stored nonlinearBeamColumn run
  # (tests/system/force_beam_frame/frame_check.sh).
  add_test(NAME system.force_beam_frame_vs_stored_opensees
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/force_beam_frame/frame_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_force_beam_frame
                   ${femorax_pile_tol})
  # The same frame with trussSection braces (schema 1.7; elastic braces, and Steel01 fiber braces
  # that yield) against stored OpenSees output (tests/system/braced_frame/braced_check.sh).
  add_test(NAME system.braced_frame_vs_stored_opensees
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/braced_frame/braced_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_braced_frame
                   ${femorax_pile_tol})
  # Tetrahedra (schema 1.23): a shaken layer against its exact solution, with bricks and both tetrahedra, and boxes of
  # tetrahedra against stored runs of OpenSees 7c26b36 (tests/system/tetrahedra/tets_check.sh). GPUs: nvcc's merged
  # multiply-adds move the elastic boxes by rounding (2.4e-13 on the H200), and boxes that yield as another equation solver
  # moves OpenSees' (3.7e-10).
  if(femorax_device_build)
    set(femorax_tets_tol 1e-11 5e-9)
  else()
    set(femorax_tets_tol 1e-12 5e-9)
  endif()
  add_test(NAME system.tetrahedra
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/tetrahedra/tets_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_tetrahedra
                   ${femorax_tets_tol})
  # Shells (schema 1.24): a wall-and-slab building on soil, static then shaken, against stored runs of OpenSees 7c26b36
  # (tests/system/shells/shells_check.sh): 1.6e-12 of the peak on CPUs.
  add_test(NAME system.shells
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/shells/shells_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_shells 1e-10)
  # The same building with Uniform damping on its triangles and on every shell (tests/system/shells/uniform_check.sh): 4.3e-12 of
  # the peak on CPUs with the triangles; the quads' drilling part differs by design (docs/deviations.md, "Shells").
  add_test(NAME system.damped_shells
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/shells/uniform_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_damped_shells 1e-10)
  # Cables, links and yielding steel plates (schema 1.26), static then shaken, against stored runs of OpenSees 7c26b36, and
  # explicit against implicit (tests/system/cable_link/cable_link_check.sh): 3.6e-10 of the peak. On GPUs its first 0.41 s.
  if(femorax_device_build)
    set(femorax_cable_args 1e-9 0.41)
  else()
    set(femorax_cable_args 1e-9)
  endif()
  add_test(NAME system.cable_link
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/cable_link/cable_link_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_cable_link
                   ${femorax_cable_args})
  set_tests_properties(system.cable_link PROPERTIES PROCESSORS 8)
  # Contacts solved in the step (schema 1.27) through a model file, against closed forms: blocks that slide, stop and stand.
  add_test(NAME system.contacts
           COMMAND ${FEMORAX_VENV_PYTHON} ${PROJECT_SOURCE_DIR}/tests/system/contacts/contacts_check.py
                   $<TARGET_FILE:femorax> ${CMAKE_CURRENT_BINARY_DIR}/system_contacts)
  # Their layered section of concrete and bars (schema 1.25): two walls under a cyclic push, implicit and explicit, against a
  # stored run of OpenSees 7c26b36 (tests/system/shells/wall_check.sh): 4.7e-7 of the peak on CPUs. The implicit run has 75,000
  # small linear solves: on GPUs only the first push, 0.1 s of 0.4. Not in Debug builds, where it would take half an hour; the
  # unit tests cover the element there.
  if(femorax_device_build OR NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    if(femorax_device_build)
      set(femorax_wall_args 1e-6 0.1)
    else()
      set(femorax_wall_args 1e-6)
    endif()
    add_test(NAME system.shell_walls
             COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/shells/wall_check.sh
                     $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_shell_walls
                     ${femorax_wall_args})
    set_tests_properties(system.shell_walls PROPERTIES TIMEOUT 900 PROCESSORS 8)
  endif()
  # PML (schema 1.20): OpenSees' element PML around a soil box, implicit against stored OpenSees runs
  # (and OpenSees' Box mesh type, which stretches nothing), explicit against a wide box without a layer,
  # and a long undamped explicit run (tests/system/pml/pml_check.sh). Not in Debug builds (debug, UBSan,
  # ASan), where its 12,000 explicit steps pass the timeout (2026-12-19); the unit tests cover the element.
  if(femorax_device_build OR NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    if(femorax_device_build)
      set(femorax_pml_tol 1e-6)
    else()
      set(femorax_pml_tol 1e-7)
    endif()
    add_test(NAME system.pml_vs_stored_opensees
             COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/pml/pml_check.sh
                     $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_pml
                     ${femorax_pml_tol})
    set_tests_properties(system.pml_vs_stored_opensees PROPERTIES TIMEOUT 900)
    # Gravity in a box with a PML layer, then the shaking (tests/system/pml/gravity_check.sh).
    add_test(NAME system.pml_gravity
             COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/pml/gravity_check.sh
                     $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_pml_gravity)
    set_tests_properties(system.pml_gravity PROPERTIES TIMEOUT 600 PROCESSORS 8)
  endif()
  # Femora's SteelConcentricallyBracedFrame3D example (fiber force beams, truss braces, diaphragms
  # with floor masses, gravity by nodal loads, the global rayleigh command), its first 10 s,
  # against stored OpenSees node histories (tests/system/femora_frame/frame_check.sh).
  if(femorax_device_build)
    set(femorax_frame_tol 1e-5)
  else()
    set(femorax_frame_tol 1e-6)
  endif()
  add_test(NAME system.femora_braced_frame_vs_stored_opensees
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/femora_frame/frame_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_femora_frame
                   ${femorax_frame_tol})
  # The same frame's 12 lowest modes against OpenSees' `eigen` (tests/system/femora_frame/modes_check.sh).
  add_test(NAME system.femora_braced_frame_modes_vs_stored_opensees
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/femora_frame/modes_check.sh
                   $<TARGET_FILE:femorax_test_modes> ${FEMORAX_VENV_PYTHON}
                   ${CMAKE_CURRENT_BINARY_DIR}/system_femora_frame_modes 1e-9 $<TARGET_FILE:femorax>)
  set_tests_properties(system.femora_braced_frame_modes_vs_stored_opensees PROPERTIES TIMEOUT 900 PROCESSORS 8)
  # Yielding members with fiber sections (schema 1.4) against stored OpenSees output: an RC
  # column of displacement beams to rounding; an RC pier and a two-storey frame of force beams
  # within the element iteration's tolerance (tests/system/fiber_beams/fiber_check.sh).
  if(femorax_device_build)
    set(femorax_fiber_force_tol 1e-6)
  else()
    set(femorax_fiber_force_tol 1e-9)
  endif()
  add_test(NAME system.fiber_beams_vs_stored_opensees
           COMMAND ${FEMORAX_SH} ${PROJECT_SOURCE_DIR}/tests/system/fiber_beams/fiber_check.sh
                   $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_BINARY_DIR}/system_fiber_beams
                   ${femorax_pile_tol} ${femorax_fiber_force_tol})
endif()

# VTKHDF recorders of a region, an element list and stations (schema 1.18) against the whole-box recorder of the same
# run, one process (tests/parallel/distributed_box.sh with np = 1; the MPI builds run it on 2-4 processes too); "big":
# node and element tags past int32.
if(EXISTS "${FEMORAX_VENV_PYTHON}")
  foreach(soil elastic big)
    add_test(NAME system.vtkhdf_recorders_of_a_selection_${soil}
             COMMAND ${FEMORAX_SH} ${CMAKE_CURRENT_SOURCE_DIR}/parallel/distributed_box.sh $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON}
                     none 1 ${CMAKE_CURRENT_BINARY_DIR}/vtkhdf_selection_${soil} ${soil} 0)
    set_tests_properties(system.vtkhdf_recorders_of_a_selection_${soil} PROPERTIES PROCESSORS 2)
  endforeach()
endif()

# The processes of a multi-node run (src/parallel/), with several MPI processes when built with FEMORAX_ENABLE_MPI.
if(FEMORAX_ENABLE_MPI)
  find_package(MPI REQUIRED COMPONENTS CXX)
  add_executable(femorax_comm_mpi_test parallel/comm_mpi_test.cpp)
  target_link_libraries(femorax_comm_mpi_test PRIVATE femorax::parallel)
  femorax_set_warnings(femorax_comm_mpi_test)
  foreach(np 2 4)
    add_test(NAME parallel.comm_mpi_${np}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:femorax_comm_mpi_test>)
    set_tests_properties(parallel.comm_mpi_${np} PROPERTIES PROCESSORS ${np})
  endforeach()
  # Models cut into pieces against the whole model on one process (docs/design.md, "Multi-node: the plan"): explicit,
  # relaxation, implicit (Newton with CG and GMRES, Newmark), staged construction, H5DRM, constraints and beams.
  add_executable(femorax_pieces_mpi_test parallel/pieces_mpi_test.cpp)
  target_link_libraries(femorax_pieces_mpi_test PRIVATE femorax::exec HDF5::HDF5)
  target_include_directories(femorax_pieces_mpi_test PRIVATE "${PROJECT_SOURCE_DIR}/tests")
  femorax_set_warnings(femorax_pieces_mpi_test)
  foreach(np 2 3 4)
    add_test(NAME parallel.pieces_mpi_${np}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:femorax_pieces_mpi_test> ${CMAKE_CURRENT_BINARY_DIR}/parallel_pieces_${np})
    # One at a time: run together (ctest -j) they slowed each other 30-100 times (650-3,800 ms a step against 7 ms alone,
    # 2026-12-11, Vista gh) and timed out.
    set_tests_properties(parallel.pieces_mpi_${np} PROPERTIES PROCESSORS ${np} ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false;FEMORAX_ONE_WRITER_MB=0"
                         RESOURCE_LOCK femorax_pieces_mpi)
  endforeach()
  # The distributed setup (each process reads its block of the file; docs/design.md, "Scale-out: each process its
  # part") against the whole model on one process: a layered box, elastic and of sand, gravity then shaking. Elastic: to
  # rounding (1.5e-12 of the peak). The sand yields in the shaking, and its yield surfaces amplify rounding: on one
  # process a run with another node order (--renumbering off) differs by 3.2e-5 of the peak displacement and 4.2e-4 of
  # the peak acceleration; the distributed runs (and the whole model cut into pieces) by as much.
  # "ties": the elastic box with what the setup must resolve across pieces (tests/parallel/add_ties.py: nodes that no
  # element uses tied to nodes of other pieces, nodal masses on the borders of two Rayleigh regions); "big": the elastic
  # box with node and element tags past int32 (schema 1.18). Every variant checks the VTKHDF recorders of a region, an
  # element list and stations (tests/parallel/add_recorders.py) against the whole box's.
  if(EXISTS "${FEMORAX_VENV_PYTHON}")
    foreach(np 2 3 4)
      foreach(soil elastic pdmy ties big)
        if(soil STREQUAL "pdmy")
          set(_tol 1e-3)
        else()
          set(_tol 1e-9)
        endif()
        add_test(NAME parallel.distributed_box_${soil}_${np}
                 COMMAND ${FEMORAX_SH} ${CMAKE_CURRENT_SOURCE_DIR}/parallel/distributed_box.sh $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON}
                         ${MPIEXEC_EXECUTABLE} ${np} ${CMAKE_CURRENT_BINARY_DIR}/parallel_distributed_${soil}_${np} ${soil} ${_tol})
        # Written by every process together (what large records do), and with the sand by the first one.
        set(one_writer "")
        if(NOT soil STREQUAL "pdmy")
          set(one_writer ";FEMORAX_ONE_WRITER_MB=0")
        endif()
        set_tests_properties(parallel.distributed_box_${soil}_${np} PROPERTIES PROCESSORS ${np} ENVIRONMENT "OMP_PROC_BIND=false${one_writer}")
      endforeach()
    endforeach()
  endif()
  # Tetrahedra (schema 1.23) read in blocks and cut into pieces: a shaken layer (tests/system/tetrahedra/wave.py).
  if(EXISTS "${FEMORAX_VENV_PYTHON}")
    foreach(np 2 3)
      add_test(NAME parallel.distributed_tetrahedra_${np}
               COMMAND ${FEMORAX_VENV_PYTHON} ${PROJECT_SOURCE_DIR}/tests/system/tetrahedra/wave.py $<TARGET_FILE:femorax>
                       ${CMAKE_CURRENT_BINARY_DIR}/parallel_distributed_tetrahedra_${np} --cells 20
                       --elements FourNodeTetrahedron TenNodeTetrahedron --mpiexec ${MPIEXEC_EXECUTABLE} --processes ${np})
      set_tests_properties(parallel.distributed_tetrahedra_${np} PROPERTIES PROCESSORS ${np}
                           ENVIRONMENT "OMP_NUM_THREADS=2;OMP_PROC_BIND=false")
    endforeach()
  endif()
  # Shells (schema 1.24): the wall-and-slab building cut into pieces, the file read whole and in blocks, against one process;
  # with Uniform damping too, explicit.
  if(EXISTS "${FEMORAX_VENV_PYTHON}")
    foreach(np 2 3)
      add_test(NAME parallel.shells_${np}
               COMMAND ${FEMORAX_VENV_PYTHON} ${PROJECT_SOURCE_DIR}/tests/system/shells/pieces.py $<TARGET_FILE:femorax>
                       ${CMAKE_CURRENT_BINARY_DIR}/parallel_shells_${np} --mpiexec ${MPIEXEC_EXECUTABLE} --processes ${np})
      set_tests_properties(parallel.shells_${np} PROPERTIES PROCESSORS ${np} ENVIRONMENT "OMP_PROC_BIND=false")
      add_test(NAME parallel.damped_shells_${np}
               COMMAND ${FEMORAX_VENV_PYTHON} ${PROJECT_SOURCE_DIR}/tests/system/shells/pieces.py $<TARGET_FILE:femorax>
                       ${CMAKE_CURRENT_BINARY_DIR}/parallel_damped_shells_${np} --mpiexec ${MPIEXEC_EXECUTABLE}
                       --processes ${np} --explicit 2.0e-5 --uniform)
      set_tests_properties(parallel.damped_shells_${np} PROPERTIES PROCESSORS ${np} ENVIRONMENT "OMP_PROC_BIND=false")
      add_test(NAME parallel.shell_walls_${np}
               COMMAND ${FEMORAX_VENV_PYTHON} ${PROJECT_SOURCE_DIR}/tests/system/shells/pieces.py $<TARGET_FILE:femorax>
                       ${CMAKE_CURRENT_BINARY_DIR}/parallel_shell_walls_${np} --mpiexec ${MPIEXEC_EXECUTABLE}
                       --processes ${np} --explicit 2.0e-5 --walls)
      set_tests_properties(parallel.shell_walls_${np} PROPERTIES PROCESSORS ${np} ENVIRONMENT "OMP_PROC_BIND=false")
      add_test(NAME parallel.cable_link_${np}
               COMMAND ${FEMORAX_VENV_PYTHON} ${PROJECT_SOURCE_DIR}/tests/system/shells/pieces.py $<TARGET_FILE:femorax>
                       ${CMAKE_CURRENT_BINARY_DIR}/parallel_cable_link_${np} --mpiexec ${MPIEXEC_EXECUTABLE}
                       --processes ${np} --explicit 2.0e-5 --cables)
      set_tests_properties(parallel.cable_link_${np} PROPERTIES PROCESSORS ${np} TIMEOUT 300 ENVIRONMENT "OMP_PROC_BIND=false")
    endforeach()
  endif()
  # A soil-structure model with what a cut must put together again (an absorbing layer, a mesh transition of embedded nodes,
  # piles, contacts solved in the step, rigid links, a diaphragm, an activate step), the file read whole and in blocks, against one
  # process: within 1e-8 of the peaks. Then the block on contact springs in place of contacts solved in the step (2: IMPL-EX).
  if(EXISTS "${FEMORAX_VENV_PYTHON}")
    foreach(np 2 3 4)
      add_test(NAME parallel.soil_structure_${np}
               COMMAND ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/parallel/soil_structure.py $<TARGET_FILE:femorax>
                       ${CMAKE_CURRENT_BINARY_DIR}/parallel_soil_structure_${np} --mpiexec ${MPIEXEC_EXECUTABLE} --processes ${np})
      set_tests_properties(parallel.soil_structure_${np} PROPERTIES PROCESSORS ${np} ENVIRONMENT "OMP_PROC_BIND=false")
    endforeach()
    foreach(springs 1 2)
      add_test(NAME parallel.soil_structure_springs_${springs}
               COMMAND ${FEMORAX_VENV_PYTHON} ${CMAKE_CURRENT_SOURCE_DIR}/parallel/soil_structure.py $<TARGET_FILE:femorax>
                       ${CMAKE_CURRENT_BINARY_DIR}/parallel_soil_structure_springs_${springs} --mpiexec ${MPIEXEC_EXECUTABLE} --processes 3
                       --springs ${springs})
      set_tests_properties(parallel.soil_structure_springs_${springs} PROPERTIES PROCESSORS 3 ENVIRONMENT "OMP_PROC_BIND=false")
    endforeach()
  endif()
  # The references the reader checks in a whole model (nodes, elements, DOFs), checked by the distributed setup.
  if(EXISTS "${FEMORAX_VENV_PYTHON}")
    add_test(NAME parallel.distributed_refused_2
             COMMAND ${FEMORAX_SH} ${CMAKE_CURRENT_SOURCE_DIR}/parallel/distributed_refused.sh $<TARGET_FILE:femorax> ${FEMORAX_VENV_PYTHON}
                     ${MPIEXEC_EXECUTABLE} 2 ${CMAKE_CURRENT_BINARY_DIR}/parallel_distributed_refused)
    set_tests_properties(parallel.distributed_refused_2 PROPERTIES PROCESSORS 2 ENVIRONMENT "OMP_PROC_BIND=false")
  endif()
endif()
