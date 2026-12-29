# FemoraX

GPU-native finite element solver for dynamic soil-structure interaction (SSI) analysis.
FemoraX is the solver backend for Femora (separate repo: GeotechUW/Femora). Femora builds
the model; FemoraX runs it on GPU or CPU through Kokkos.

Goal: correct physics at GPU speed. FemoraX takes its ideas and its first element and
material formulations from OpenSees, matches OpenSees where OpenSees is correct, and grows
into its own solver.

The full architecture is in the design document, imported here:
@docs/design.md

## What Femora is

Femora (github.com/GeotechUW/Femora) is a Python library from the same team that builds
OpenSees models. A Femora model goes: materials, sections and element templates → mesh parts
(volume, line, surface) → an assembler that merges the parts into one mesh (optionally
partitioned with METIS) → constraints, damping, loads and interfaces → recorders → an ordered
`process` timeline of analysis stages and actions (for example gravity, switch material stage
to plastic, then transient). Today Femora exports a Tcl file and runs OpenSees, and reads
results back from VTKHDF with `femora.results`.

FemoraX becomes Femora's second backend: Femora writes a FemoraX model file instead of Tcl,
and FemoraX writes VTKHDF that `femora.results` reads unchanged.

## Reference code (read-only)

Two clones sit next to this repository. Read them freely; never edit them, never import from
them, and never copy them into this repository.

- `../Femora/`: how each component is described, and how it maps to OpenSees commands.
  Start with its Tcl export code and the generated API knowledge files
  (built by `agent/build_knowledge.py`).
- `../OpenSees/`: the source of every element and material to port. Record the commit hash
  used for each port.

Sessions start with: `claude --add-dir ../Femora --add-dir ../OpenSees`

## Non-negotiable rules

1. **Correct physics, verified.**
   - Correct physics first: verify against analytical solutions, manufactured solutions
     and published benchmarks, not only against OpenSees.
   - Match OpenSees where OpenSees is correct, for every element and material we port
     (material strain-path tests, element tests, system tests on Femora examples).
     Comparisons against OpenSees remain a main bug-finding tool.
   - Deviate deliberately where we know better (bug fixes, better algorithms, new elements
     and materials), and record every difference in `docs/deviations.md` with the reason
     and the evidence.
   - A component is not done until its verification tests pass.
2. **The physics layer is framework-free.** Code in `src/physics/` is plain C++20 functions
   marked `FEMORAX_HD` (host + device). No Kokkos types, no heap allocation, no virtual
   functions, no static or global mutable state, no exceptions, fixed-size arrays only.
3. **Kokkos lives only in the launch layer** (`src/exec/`) **and the solvers** (`src/solvers/`);
   `src/physics/` never sees it. Native CUDA or HIP code is allowed
   only in `src/native/`: kernels only when a profile shows a portable kernel is too slow,
   always with the portable version kept as a fallback; and small vendor-runtime device
   queries that Kokkos does not expose (free device memory), with no kernels.
4. **FP64 everywhere** in physics, state and assembly. Mixed precision only inside solver
   preconditioners, behind an explicit option, and inside machine-learned materials, which
   convert their inputs and outputs to and from FP64 (docs/design.md).
5. **FemoraX never imports Femora.** Femora is a test-only dependency used for cross-validation.
6. **Solvers sit behind `femorax::LinearSolver`.** No solver-library types outside `src/solvers/`.
7. **Every assembly path has a deterministic mode** (graph coloring). Validation tests use it.
   The atomic path is allowed for speed.
8. **When porting from OpenSees:** name the source file and OpenSees version or commit in a
   comment at the top, keep variable names close to the original so the two can be reviewed
   side by side, and record any deliberate difference in `docs/deviations.md`.
9. **Ask before changing the model file schema** (`schema/`). Bump `schema_version` on every
   change: the minor version for a backward-compatible addition (a new optional field), the
   major version for a breaking change. The reader accepts every older minor version of its
   own major version.

## Layout

```
FemoraX/
  CLAUDE.md
  cmake/       dependency pins, warnings, physics purity check
  docs/        design.md, deviations.md, support-table.md, dependencies.md
  schema/      versioned model-file specification (HDF5)
  src/
    physics/   elements/, materials/, sections/   (framework-free)
    compile/   host compile step: DOF numbering, renumbering, batches, maps (no Kokkos)
    exec/      Kokkos launch layer: element kernels, assembly, force settings, time loop
    solvers/   LinearSolver interface and backends
    io/        model reader, recorders (VTKHDF writer)
    native/    optional CUDA/HIP specializations
    app/       the `femorax` command-line program
  python/      bindings -> the `femorax` Python package
  tests/
    unit/      per-material and per-element tests against reference data
    reference/ OpenSees driver programs and generated reference data
    system/    Femora example comparisons (OpenSees vs FemoraX)
  benchmarks/  harness, per-kernel benchmarks, check.py, per-machine baselines;
               kernels/ (STREAM, FP64 peak, timing): benchmark-only Kokkos code
  waves/       FemoraWaves: a program of its own (own CMake project, tests, license) that writes H5DRM files from an
               earthquake on a fault; shares nothing with src/ but the pinned Kokkos
```

## Build and test

CPU build (Kokkos Serial + OpenMP). Kokkos 5.1.0 and GoogleTest 1.17.0 are fetched and
pinned by `cmake/FemoraXDeps.cmake`; versions and hashes are in `docs/dependencies.md`.

```
cmake --preset cpu-debug            # or cpu-release, cpu-asan (ASan + UBSan)
cmake --build --preset cpu-debug -j8
ctest --preset cpu-debug
```

- Build trees go to `build/<preset>/`. Presets build with `-Werror`.
- In release presets the unit-test binary also runs as a whole with 1 and 8 OpenMP threads
  (`unit_all.threads1`, `unit_all.threads8`); Debug presets (debug, UBSan, ASan) run each
  case on its own only. `scripts/check.sh` builds the presets in turn, then runs their test
  suites at the same time (logs: `build/<preset>.test.log`).
- `physics_purity.*` tests enforce rule 2: a source scan (`cmake/CheckPhysicsPurity.cmake`)
  and a standalone compile of every physics header with `-fno-exceptions -fno-rtti` and no
  Kokkos on the include path.
- Benchmarks: on TACC only, `benchmarks/run_all.sh` (see "Performance" and
  `benchmarks/README.md`); never part of the commit check.
- Validate a model file: `build/cpu-debug/src/app/femorax check model.femorax.h5`
  (exit 0 valid, 3 unsupported component, 4 invalid). Example models:
  `.venv/bin/python schema/v0/make_example.py <dir>`.
- pip wheels (`femorax`, installed by `pip install femora`): `pyproject.toml`, `python/femorax/`,
  `scripts/wheel_deps.sh`, `scripts/build_wheel.sh` (Linux, in the manylinux_2_28 image with
  `apptainer exec --cleanenv`), `scripts/build_wheel_macos.sh`; the procedure in docs/release.md.
- GPU wheels (`femorax-cuda`, one CUDA 13.1 program per GPU generation; `pip install "femora[cuda]"
  --extra-index-url https://femora.io/whl/`): docs/design.md "GPU wheels", `.github/workflows/gpu-wheels.yml`
  (attached to FemoraX's GitHub release of the tag), `scripts/build_cuda_program.sh`, `scripts/cuda_wheel_index.py`
  (the index pages, written into Femora's `website/public/whl/` before Femora's tag).
- Reader tests use fixtures written by `tests/io/make_fixtures.py` (one file per rule,
  listed in its manifest); add a fixture for every new reader rule.
- CUDA build (laptop RTX 3050 Ti, Ampere 8.6; CUDA 13.1 in `/usr/local/cuda-13.1`):
  ```
  cmake -P cmake/FetchKokkosSource.cmake   # once: pinned Kokkos source with nvcc_wrapper
  cmake --preset cuda-ampere86
  cmake --build --preset cuda-ampere86 -j8
  ctest --preset cuda-ampere86
  ```
  `scripts/check.sh` adds this preset when `nvidia-smi` sees a GPU. The card's FP64 rate is
  1/64 of FP32: its FP64 timings do not represent data-center GPUs; its memory behaviour
  does. HIP: not set up yet.
- Stampede3 (TACC; development moved there 2026-11-10): `source scripts/stampede3_env.sh`
  (TACC modules: GCC 13.2, HDF5 1.14.6, Eigen 3.4.0, Python 3.12; unloads TACC's XALT
  preload), then on a compute node (`idev -p spr` or `skx-dev`) the presets `s3-cpu-debug`,
  `s3-cpu-release`, `s3-cpu-ubsan` (generic x86-64; Kokkos and GoogleTest from
  `build/_kokkos`, `build/_gtest`, fetched once on a login node). `scripts/check.sh` picks
  them on Stampede3. AddressSanitizer cannot run on its compute nodes (strict memory
  accounting), so ASan stays on the laptop's `cpu-asan`. The OpenSees reference build there:
  `scripts/stampede3_opensees.sh` (Intel compilers, `tests/reference/README.md`).
- Vista (TACC; NVIDIA Grace, aarch64; `idev -p gg`): `source scripts/vista_env.sh` (GCC 13.2,
  HDF5 1.14.6, Eigen 3.4.0, Python 3.11 through `.venv-vista`, separate from Stampede3's
  `.venv` because `/work` is shared), then the presets `vista-cpu-debug`, `vista-cpu-release`,
  `vista-cpu-ubsan`; `scripts/check.sh` picks them on Vista. They build with
  `-ffp-contract=off`: GCC fuses multiply-adds on aarch64 by default, which breaks the
  bit-identical tests made on x86. The OpenSees reference build there: `scripts/vista_opensees.sh`
  (GCC, NVPL, the system's Tcl 8.6; `build/reference-vista`, launcher `OpenSees.sh`; equal to the
  Stampede3 build within 9e-16 on the pile test), so reference runs and drivers no longer need
  Stampede3; the Vista presets point FEMORAX_OPENSEES at it, so the live OpenSees comparisons run
  there too (skipped when `build/reference-vista` is missing). The stored-reference system tests that need numpy and h5py only (beams, piles,
  constraints) run with `.venv-vista` (since 2026-11-21: before, the tests' hardcoded `.venv` made
  CMake skip every system test on Vista without a message); the four that need the `femora`
  package (single-precision VTKHDF, nonlinear, wide column, Femora's example) are registered only
  when the interpreter has Femora, and CMake says so when it has not. `.venv-vista` has it since
  2026-11-21, as `.venv` does: `femora_readonly.pth` points at `../Femora/src` (nothing is written
  into the clone) and Femora's dependencies are pip-installed (docs/dependencies.md). On `gh` nodes
  `scripts/check.sh` adds `vista-cuda-hopper90` (H200): a kernel change is not done until it has
  passed there, because nvcc rejects or silently breaks code that host compilers accept
  (docs/design.md, "First GPU build of the beams"). The session may set `OMP_NUM_THREADS=1`, which
  `nproc` honours; `benchmarks/run_all.sh` ignores it (every core, or `FEMORAX_BENCH_THREADS`).
  Its default modules pick GCC 15, which nvcc refuses: on gh nodes pass
  `FEMORAX_MODULES='gcc/13.2.0 cuda/12.6 cmake/4.1.1 hdf5/1.14.6 eigen/3.4.0 ninja/1.12.1'`.
- Lonestar6 (TACC; AMD EPYC 7763, x86-64; set up 2026-11-22): `source scripts/ls6_env.sh` (GCC
  13.2, HDF5 1.14.6, Eigen 3.4.0, Python 3.12 through `.venv-ls6`, with Femora's dependencies and
  `femora_readonly.pth` as the other machines' environments), then the presets `ls6-cpu-debug`,
  `ls6-cpu-release`, `ls6-cpu-ubsan` (generic x86-64, as Stampede3's); `scripts/check.sh` picks
  them there. The OpenSees reference build: `scripts/ls6_opensees.sh` (GCC, MKL, the system's Tcl
  8.6; `build/reference-ls6`, launcher `OpenSees.sh`), which the presets' FEMORAX_OPENSEES points
  at. On its `gpu-a100` nodes (A100 40 GB) `scripts/check.sh` adds `ls6-cuda-ampere80` (CUDA 12.8,
  loaded by `ls6_env.sh` when a GPU is present; first suite run 2026-12-10: 432 of 434, the two frame models with
  thousands of tiny launches past their timeouts on a GPU shared by 10-12 processes, the first passing alone in 50 s,
  the frame matrix passing alone with three of its cases at a time in 24 min, which GPU presets now do);
  `scripts/check.sh` runs a GPU preset's suite as one ctest per GPU (Kokkos put every test on one of the three cards);
  a kernel change checked only on its CPU nodes still owes its GPU check. MPI builds there: Intel MPI 21.19
  (`-DFEMORAX_ENABLE_MPI=ON -DMPI_CXX_COMPILER=$(which mpicxx)`); with `module load phdf5/1.14.6` (it replaces hdf5)
  and `-DHDF5_ROOT=$TACC_HDF5_DIR`, VTKHDF files are written by every process. Two traps: a pipe after `module load` runs it in
  a subshell and loses it; Stampede3's `.venv` resolves there (the same module Python) but has no
  packages, so the tests take the preset's interpreter when `.venv` cannot import numpy and h5py.
- Intel GPUs (Stampede3 `pvc` nodes, Data Center GPU Max 1550): `source
  scripts/stampede3_sycl_env.sh` (oneAPI 2026.0), then the preset `s3-sycl-pvc` (Kokkos'
  SYCL backend). Intel's compilers default to fast floating-point math: every Intel build
  (FemoraX or OpenSees) uses `-fp-model=precise`. Tolerances that differ from the GCC builds
  are in `docs/deviations.md` ("Tolerances of other compilers and GPUs"). The Intel GPU shares
  badly between processes: with 8 tests at once some ran 80-200x slower than alone, and its
  free-memory report fell to 0 (the memory check then stops a run). The preset's tests run
  one at a time (`"jobs": 1`); all 268 pass that way (2026-11-20).
- Determinism is per backend: every layout, scatter and geometry mode gives the same bits
  run after run on one backend. CPU and GPU results agree to rounding only, because nvcc
  fuses multiply-adds (`--fmad=true`); GPU tests compare with host references at a
  tolerance.

## Performance

Performance is the top priority after correctness. These rules apply to every kernel:

1. **Compile-time sizes in every element template.** `NNODE`, `NODE_NDF`, `NDOF`, `NGP`,
   `NSTATE` and the material's `NSTRAIN` are `static constexpr`; every local array in a
   kernel has a compile-time size. No runtime-sized loops over nodes, DOFs or points.
2. **One fused gather-compute-scatter kernel per batch.** Each element is gathered,
   computed and scattered in the same kernel; no separate gather or scatter passes, and no
   global per-element temporaries for `fe` or `Ke`.
3. **Thread layout chosen per element type, by benchmark.** Each element offers its work
   per Gauss point as pointwise physics functions (docs/design.md, "Element kernels"), and
   the launch layer offers several layouts built from them (one thread per element, a team
   per element with one thread per Gauss point, team-computed 3x3 tangent blocks). The
   benchmark picks the default per element-material pair and backend. Physics code never
   knows about threads.
3a. **Never hold a full element tangent in one thread** in implicit assembly; compute and
   scatter it as node-pair blocks.
4. **32-bit indices** for nodes, elements, DOFs, equations and assembly maps. 64-bit only
   for counts that can pass 2^31 (such as nonzero offsets of a large matrix), checked in the
   compile step.
5. **Node and element renumbering** (RCM or a space-filling curve) in the compile step,
   before batches and maps are built, so neighbouring threads touch neighbouring memory.
6. **Optimize only what the benchmarks show is slow.** Tests must pass before and after an
   optimization, and the commit message gives the before and after numbers (TACC runs).
7. **Every new kernel comes with a benchmark** that states its compulsory memory traffic
   (`benchmarks/README.md`).
8. **Memory and parallelism contract** (docs/design.md):
   - Physics reads state through `Strided`/`PointArray` views, never a raw per-point
     pointer. On hosts per-element data is `value[k * nElements + e]` and per-point data
     `value[k * nPoints + e * NGP + gp]`; on devices both lie in blocks of a warp's elements
     (`src/exec/layout.hpp`, the only place that knows the order).
   - Inner loops inside an element or point use `inner_for` / `inner_reduce`, never raw
     Kokkos. Their outputs go to caller-provided (scratch) memory, and a lane reads only what
     the same index wrote.
   - Team sizes come from `exec::simd_width()` at run time; never assume 32.
   - Allocate everything in the compile step; nothing in the time loop. Data stays on the
     device; host copies only for I/O. Work arrays in team scratch. Pad batches to the SIMD
     width. Check the memory estimate against the device before running.
   - Every physics change keeps `test_memory_contract` passing: bit-identical results for
     every state layout and every lane split.

Correctness before every commit; performance on TACC:
- `scripts/check.sh` before every commit that touches kernels, the reader or the registry, and
  once at the end of every node ("Workflow"): builds every preset and runs the correctness
  tests (unit tests, OpenSees comparisons, small models such as the 10x10x40 column). It
  runs no benchmarks; benchmarks never block a commit.
- Performance is measured on TACC only (Vista, Stampede3), with `benchmarks/run_all.sh` in
  an idev session or a job, on big models (40x40x40 and larger). Baselines are recorded
  there only (`benchmarks/baselines/`); `benchmarks/check.py` compares a TACC run with
  them. Never update a baseline to hide a regression.
- Laptop timings are for orientation only (thermal throttling; weak FP64 on the laptop
  GPU) and are never a baseline.

## Development hardware

- Laptop (development, correctness tests, small models): Intel i7-11370H (4 cores,
  8 threads); NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB, Ampere 8.6) through WSL, FP64 at
  1/64 of FP32. Every kernel must pass its tests on CPU before it is run on GPU.
- TACC (performance): Vista (Grace-Hopper H200 nodes `gh`, Grace-Grace `gg`) and Stampede3
  (H100 nodes `h100`, Sapphire Rapids `spr`, ...).

## Conventions

- C++20, CMake, namespace `femorax`, clang-format.
- Structure-of-arrays storage: arrays indexed `[component * n + i]` so neighbouring threads
  read neighbouring memory.
- FemoraX is unit-agnostic, like OpenSees.
- Tests: GoogleTest. Python bindings: nanobind, added after the CLI runs models.
- Python tools and tests use the virtual environment in `.venv/` (numpy, h5py; later
  `../Femora` installed editable for the system tests). Create it with
  `python3 -m venv .venv && .venv/bin/pip install numpy h5py`.
- Solvers (milestone 1b, docs/design.md "Linear solvers"): the implicit path is matrix-free
  (element-by-element operator, our own CG with matrix-free preconditioners). Assembled
  matrices and Eigen `SimplicialLDLT` only in tests. No Trilinos, no GPL solver libraries.
  Two exceptions, both host code outside the time loop. (1) Approved by the user, 2026-11-26: the setup
  of a pile-soil interface (the compile step) uses Eigen on each pile's own small matrices: the spring's
  patch matrices and their factorizations (docs/design.md, "Embedded piles") and the LU of each pile's
  tie matrix B in OpenSees' embedded beam interface ("The pile interface"); per pile, never the model's.
  (2) Decided with the user, 2026-12-15: `femorax modes` (src/app/modes.cpp) forms T^T K T and T^T M T
  densely and solves them with Eigen, for models of at most 2,000 equations ("Modes against OpenSees"),
  until a scalable eigen solver replaces it.

## Workflow

- For a new module or any architectural change: propose a plan first and wait for approval.
- One element or material per change, together with its tests and benchmarks.
- One commit per finished step. The check before a commit depends on what changed (decided with
  the user, 2026-11-22: the full check takes about 20 minutes on a gh node):
  - docs only: none;
  - a new physics header, unit tests, reference drivers, the Tcl converter or fixtures that no
    kernel uses yet: build one CPU preset and run the affected tests and `physics_purity.*`;
  - the reader, the schema, the registry, anything in `src/exec` or `src/solvers`, or a physics
    file that kernels already include: `scripts/check.sh` (every preset, stopping at the first
    failed build so stale test binaries cannot hide it; each correctness suite; the H200 on gh
    nodes; no benchmarks);
  - at the end of every node: one full `scripts/check.sh`, whatever was committed. The commit
    message says which check ran.
- Never mark a port finished with skipped or loosened tests. If a tolerance must change,
  explain why in `docs/deviations.md`.
- When a component becomes supported, update `docs/support-table.md`.

## Current milestone

Stages by purpose and scale (set by the user 2026-12-04; docs/design.md, "Stages by purpose: the plan", with its
extensions A, E, F1, B, C, F2, D): **done 2026-12-15.** A (`gravity` / `static` / `dynamic`, schema 1.17) on CPUs, 2-4
processes and the H200; E (scale-out: each process its part, 64-bit tags, schema 1.18, VTKHDF recorders written by every
process, of a region or of stations); F1 (17 jobs on Vista, 143 node-hours: weak scaling to 32 gh and 16 gg nodes,
efficiency 0.93 / 0.97; 500 million fully plastic SSPbrick on 50 and 64 gh and 20 and 32 gg nodes, 11.9 min on 64 gh;
stdBrick 128 million on 64 gh and 160 million on 32 gg; OpenSees and OpenSeesMP on one node); B and C on Femora's branch
`feat/femorax-export` (the user's fork); F2 (Femora's performance page, 3e7882d4); D (the full check on 3abe0d0, Femora's suite,
the milestone review). The user's Mac branches are merged into master (FemoraX `macos` 2026-12-15, dc668ee;
`experimental/adaptive-gravity` 2026-12-17, 3595f59). The next milestone: to be decided with the user (docs/handoff.md,
"Next"). Before it, the
multi-node goal (set 2026-12-01): activation and deactivation done
(schema 1.16, 2026-12-02); explicit, implicit and relaxation stages across processes built and
checked on one node (CPU and H200) and on two gh nodes (2026-12-02, `scripts/vista_two_node_check.sbatch`); Femora's
direct export is Femora's (decided 2026-12-02; FemoraX keeps the spec, `femorax check` and the comparison tool); its first three steps (site response, structures, soil-structure) are written on Femora's local branch `feat/femorax-export` at the user's request, not pushed (`system.femora_direct_export` checks them). Milestone 4 (DRM basin, dynamic pile-soil interaction) closed 2026-12-02 with the
full check on a2285bb; its review's findings wait for the user's choice (docs/review-milestone4.md). Milestone 2
(nonlinear layered soil column) is done. Update this line when the milestone changes.
