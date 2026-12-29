# Third-party code, pinned by version and hash.
include(FetchContent)
if(FW_SYSTEM_KOKKOS)
  find_package(Kokkos 5 REQUIRED)
else()
  set(Kokkos_ENABLE_SERIAL ON CACHE BOOL "")
  if(NOT Kokkos_ENABLE_CUDA AND NOT Kokkos_ENABLE_HIP AND NOT Kokkos_ENABLE_SYCL)
    set(Kokkos_ENABLE_OPENMP ON CACHE BOOL "")
  endif()
  set(Kokkos_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
  set(Kokkos_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(kokkos
    URL https://github.com/kokkos/kokkos/releases/download/5.1.0/kokkos-5.1.0.tar.gz
    URL_HASH SHA256=7bdbdfc88033ed7d940c7940ed8919e1f2b78a9656c69276beb76ad45c41ec4e
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SYSTEM)
  FetchContent_MakeAvailable(kokkos)
endif()
find_package(HDF5 REQUIRED COMPONENTS C)
