# The femorax command-line program.
find_package(Eigen3 3.4 REQUIRED NO_MODULE)
add_executable(femorax main.cpp modes.cpp)
target_link_libraries(femorax PRIVATE Eigen3::Eigen femorax::exec femorax::io)
femorax_set_warnings(femorax)

# pip wheels (pyproject.toml, scikit-build-core): the program goes into the femorax Python package.
if(SKBUILD)
  install(TARGETS femorax RUNTIME DESTINATION femorax/bin COMPONENT femorax)
  # Windows: HDF5 builds thread-safe only as a DLL (its CMake refuses a thread-safe static library
  # there), so the wheel carries hdf5.dll next to femorax.exe, where Windows looks first.
  if(WIN32)
    install(FILES $<TARGET_RUNTIME_DLLS:femorax> DESTINATION femorax/bin COMPONENT femorax)
  endif()
endif()
