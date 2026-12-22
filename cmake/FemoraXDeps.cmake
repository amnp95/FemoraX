# Third-party dependencies, pinned by version and hash.
# Bump a version only together with its hash, and record the change in docs/dependencies.md.

include(FetchContent)

# ---------------------------------------------------------------------------
# Kokkos 5.1.0
# Host backends for the CPU build: Serial and OpenMP. A device backend (CUDA, later HIP)
# goes in its own build tree, configured with -DKokkos_ENABLE_CUDA=ON.
# ---------------------------------------------------------------------------
set(FEMORAX_KOKKOS_VERSION 5.1.0)

if(FEMORAX_USE_SYSTEM_KOKKOS)
  find_package(Kokkos ${FEMORAX_KOKKOS_VERSION} EXACT REQUIRED)
else()
  # Defaults for the CPU build; a preset or -D on the command line overrides them.
  set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "Kokkos Serial backend")
  set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "Kokkos OpenMP backend")
  set(Kokkos_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
  set(Kokkos_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(Kokkos_ENABLE_BENCHMARKS OFF CACHE BOOL "" FORCE)

  # MSVC: no __int128, so desul's 16-byte device atomics are turned off (cmake/PatchKokkosMsvc.cmake).
  set(_femorax_kokkos_patch)
  if(MSVC)
    set(_femorax_kokkos_patch PATCH_COMMAND "${CMAKE_COMMAND}" -P "${CMAKE_CURRENT_LIST_DIR}/PatchKokkosMsvc.cmake")
  endif()
  FetchContent_Declare(kokkos
    URL https://github.com/kokkos/kokkos/releases/download/5.1.0/kokkos-5.1.0.tar.gz
    URL_HASH SHA256=7bdbdfc88033ed7d940c7940ed8919e1f2b78a9656c69276beb76ad45c41ec4e
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    ${_femorax_kokkos_patch}
    SYSTEM)
  FetchContent_MakeAvailable(kokkos)
endif()

# ---------------------------------------------------------------------------
# GoogleTest 1.17.0 (tests only)
# ---------------------------------------------------------------------------
if(FEMORAX_BUILD_TESTS)
  set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
  set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(googletest
    URL https://github.com/google/googletest/releases/download/v1.17.0/googletest-1.17.0.tar.gz
    URL_HASH SHA256=65fab701d9829d38cb77c14acdc431d2108bfdbf8979e40eb8ae567edf10b27c
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SYSTEM)
  FetchContent_MakeAvailable(googletest)
endif()

# ---------------------------------------------------------------------------
# HDF5 (C library, system package libhdf5-dev): model reader and recorders.
# ---------------------------------------------------------------------------
if(HDF5_USE_STATIC_LIBRARIES)
  find_package(ZLIB REQUIRED)  # a static HDF5 (the pip wheels) names ZLIB::ZLIB in its link interface
endif()
find_package(HDF5 REQUIRED COMPONENTS C)
# FemoraX calls HDF5 from several threads (the H5DRM prefetch and the recorders' writer), which needs a
# thread-safe HDF5: without it the first pip wheel failed to create a recorder file in an H5DRM run.
foreach(_femorax_dir IN LISTS HDF5_INCLUDE_DIRS)
  if(EXISTS "${_femorax_dir}/H5pubconf.h")
    file(STRINGS "${_femorax_dir}/H5pubconf.h" _femorax_threadsafe REGEX "^#[ \t]*define[ \t]+H5_HAVE_THREADSAFE[ \t]+1")
    if(NOT _femorax_threadsafe)
      message(WARNING "The HDF5 in ${_femorax_dir} is not thread-safe; runs with H5DRM loads and recorders "
                      "can fail. Use an HDF5 built with thread safety (HDF5_ENABLE_THREADSAFE, --enable-threadsafe).")
    endif()
    break()
  endif()
endforeach()

# ---------------------------------------------------------------------------
# Python for tools and tests: the project's virtual environment (.venv, with numpy and
# h5py) when it exists. Override with -DFEMORAX_PYTHON=<interpreter>.
# ---------------------------------------------------------------------------
if(EXISTS "${PROJECT_SOURCE_DIR}/.venv/bin/python")
  set(_femorax_default_python "${PROJECT_SOURCE_DIR}/.venv/bin/python")
elseif(EXISTS "${PROJECT_SOURCE_DIR}/.venv/Scripts/python.exe")  # a Windows virtual environment
  set(_femorax_default_python "${PROJECT_SOURCE_DIR}/.venv/Scripts/python.exe")
else()
  set(_femorax_default_python "")
endif()
set(FEMORAX_PYTHON "${_femorax_default_python}" CACHE FILEPATH
    "Python interpreter with numpy and h5py, for tools and tests")
if(FEMORAX_BUILD_TESTS AND NOT FEMORAX_PYTHON)
  message(FATAL_ERROR
    "No Python for the tests. Create the virtual environment:\n"
    "  python3 -m venv .venv && .venv/bin/pip install numpy h5py\n"
    "or pass -DFEMORAX_PYTHON=<python with numpy and h5py>.")
endif()
