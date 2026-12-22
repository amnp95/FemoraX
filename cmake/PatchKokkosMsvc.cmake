# Patch the Kokkos 5.1.0 source for MSVC builds, run by FetchContent in the source directory
# (cmake/FemoraXDeps.cmake; docs/dependencies.md, "Windows CUDA development").
#
# core/src/impl/Kokkos_DesulAtomicsConfig.hpp turns on desul's 16-byte lock-free device atomics for
# compute capability 9.0 and newer with CUDA 12.8 and newer. Their code (cuda_cc9_asm_*.inc) uses
# __int128, which MSVC and nvcc's front end in MSVC mode do not have, so every Kokkos and FemoraX
# file failed to compile for 9.0 and newer on Windows ("identifier __int128 is undefined"). With the
# atomics off, desul takes its lock-based path for 16-byte types; FemoraX uses none. Idempotent.
set(file "${CMAKE_CURRENT_SOURCE_DIR}/core/src/impl/Kokkos_DesulAtomicsConfig.hpp")
set(old "#if KOKKOS_IMPL_ARCH_NVIDIA_GPU >= 90 && CUDA_VERSION >= 12080\n")
set(new "#if KOKKOS_IMPL_ARCH_NVIDIA_GPU >= 90 && CUDA_VERSION >= 12080 && !defined(_MSC_VER)\n")
file(READ "${file}" text)
string(FIND "${text}" "${new}" patched)
if(patched EQUAL -1)
  string(FIND "${text}" "${old}" at)
  if(at EQUAL -1)
    message(FATAL_ERROR "PatchKokkosMsvc.cmake: the 16-byte atomics condition is not in ${file}")
  endif()
  string(REPLACE "${old}" "${new}" text "${text}")
  file(WRITE "${file}" "${text}")
endif()
