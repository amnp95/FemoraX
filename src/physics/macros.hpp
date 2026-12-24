#pragma once

// FEMORAX_HD marks a physics function as callable from host and device code.
// It expands to the compiler's host/device attributes directly, so the physics layer
// never includes Kokkos (CLAUDE.md rule 2).
// A translation unit may define FEMORAX_HD itself first (benchmarks/flop_count.cpp builds
// the physics host-only, with a FLOP-counting scalar type).
#ifndef FEMORAX_HD
#if defined(__CUDACC__) || defined(__HIPCC__)
#define FEMORAX_HD __host__ __device__
#else
#define FEMORAX_HD
#endif
#endif

// 1 in the compiler's pass for a GPU, 0 in the host's: for a choice that changes how values are kept (read again or held
// in registers), never what is computed.
#if defined(__CUDA_ARCH__) || defined(__SYCL_DEVICE_ONLY__) || (defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__)
#define FEMORAX_DEVICE_CODE 1
#else
#define FEMORAX_DEVICE_CODE 0
#endif

// 1 in a build for GPUs (src/physics/CMakeLists.txt), its host code included: for a type that a GPU wants laid out in
// another way than a host (FEMORAX_DEVICE_CODE differs between the two passes of one source, so no type may depend on it).
#ifndef FEMORAX_GPU_BUILD
#define FEMORAX_GPU_BUILD 0
#endif
