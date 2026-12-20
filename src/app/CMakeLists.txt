# The femorax command-line program.
find_package(Eigen3 3.4 REQUIRED NO_MODULE)
add_executable(femorax main.cpp modes.cpp)
target_link_libraries(femorax PRIVATE Eigen3::Eigen femorax::exec femorax::io)
femorax_set_warnings(femorax)

# pip wheels (pyproject.toml, scikit-build-core): the program goes into the femorax Python package.
if(SKBUILD)
  install(TARGETS femorax RUNTIME DESTINATION femorax/bin COMPONENT femorax)
endif()
