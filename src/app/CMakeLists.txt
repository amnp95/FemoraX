# The femorax command-line program.
find_package(Eigen3 3.4 REQUIRED NO_MODULE)
add_executable(femorax main.cpp modes.cpp)
target_link_libraries(femorax PRIVATE Eigen3::Eigen femorax::exec femorax::io)
femorax_set_warnings(femorax)

# pip wheels (pyproject.toml, scikit-build-core; the GPU wheels' scripts/build_cuda_program.sh with
# FEMORAX_WHEEL): the program goes into the femorax Python package.
if(SKBUILD OR FEMORAX_WHEEL)
  install(TARGETS femorax RUNTIME DESTINATION femorax/bin COMPONENT femorax)
  # Windows: HDF5 builds thread-safe only as a DLL (its CMake refuses a thread-safe static library
  # there), so the wheel carries hdf5.dll next to femorax.exe, where Windows looks first.
  if(WIN32)
    install(FILES $<TARGET_RUNTIME_DLLS:femorax> DESTINATION femorax/bin COMPONENT femorax)
    # HDF5's license asks that its notice go with every binary distribution: its COPYING, from the
    # HDF5 installation (scripts/wheel_deps.sh: <prefix>/COPYING, HDF5_DIR being <prefix>/cmake).
    find_file(FEMORAX_HDF5_COPYING COPYING NO_DEFAULT_PATH
              PATHS "${HDF5_DIR}/.." "${HDF5_ROOT}" "${HDF5_DIR}/../../..")
    if(NOT FEMORAX_HDF5_COPYING)
      message(FATAL_ERROR "HDF5's COPYING not found next to HDF5_DIR (${HDF5_DIR}): the wheel must carry it with hdf5.dll")
    endif()
    install(FILES "${FEMORAX_HDF5_COPYING}" DESTINATION femorax/bin RENAME HDF5_COPYING.txt COMPONENT femorax)
  endif()
endif()
