# Releasing Femora and FemoraX on PyPI

Decided with the user (2026-12-20): `pip install femora` installs Femora and the tested CPU
solver, like PyTorch and JAX. Two packages, one version number:

- `femora`: Python only, one wheel for every platform, Apache 2.0. It depends on
  `femorax==<the same version>` on the platforms the solver is built for (Linux x86-64 and
  aarch64, Apple Silicon); elsewhere it installs without it and still writes OpenSees models.
  Femora finds the program through `femorax.executable()` (`src/femora/io/run_model.py`), after
  `FEMORA_FEMORAX`.
- `femorax`: the `femorax` program in a small Python package (`python/femorax/`,
  `pyproject.toml`), under OpenSees' terms (`COPYRIGHT`). One wheel per platform, tagged
  `py3-none-<platform>`: the program does not depend on the Python version. No source
  distribution: users never compile. CPU only, OpenMP inside, no MPI (multi-node runs are built
  from source on the cluster).
- Later: `femora[cuda]` adds `femorax-cuda12` (one program per GPU generation, chosen at run
  time; each about 160 MB compressed, above PyPI's default 100 MB limit); ROCm when it is
  tested on AMD hardware.

## What is in a wheel

`site-packages/femorax/bin/femorax` (the program), `femorax/__init__.py` (`executable()`),
`femorax/_launcher.py` (the `femorax` command that pip puts on the PATH). The dependencies are
linked into the program, built from pinned sources by `scripts/wheel_deps.sh`:

- HDF5 1.14.6, static and **thread-safe**: FemoraX reads H5DRM files and writes recorders from
  different threads. The first wheel (non-thread-safe HDF5) failed to create the recorder file
  of Femora's DRM box; CMake now warns about a non-thread-safe HDF5 in any build.
- Eigen 3.4.0 (headers).
- OpenMP linked statically: on Linux GCC 14's `libgomp.a` (the shared libgomp of the
  manylinux_2_28 image is GCC 8's, and with it Femora's braced frame ran 1.7 times slower:
  30 s against 17 s on 16 Grace cores); on macOS LLVM 19.1.7's `libomp.a` (Apple's compiler
  has none).
- Linux: the program needs only libraries the manylinux_2_28 rules allow (glibc 2.28 or newer,
  libstdc++, libgcc_s, zlib): Ubuntu 20.04+, Debian 10+, RHEL/Rocky/Alma 8+; `auditwheel` checks
  it. macOS: 11 or newer, only the system's libraries.

The wheels are built for the base instruction set (no AVX2/AVX-512/SVE), as the TACC presets
behind every published timing are.

### Thread pinning

Kokkos prints a four-line reminder on every start when `OMP_PROC_BIND` is not set. With neither
`OMP_PROC_BIND` nor `OMP_PLACES` set, FemoraX sets `OMP_PROC_BIND=false` before Kokkos starts
(`exec/runtime.cpp`): OpenMP's own default, threads not pinned, so the run is unchanged and the
reminder is left out, as PyTorch and NumPy leave pinning to the user without a message. The state
is reported instead: `femorax info` (`thread pinning: off (...)`, the setting, or `not available on
macOS`, which has no pinning), the run summary (`device OpenMP (8 threads, pinning off)`) and
Femora's `fm.info()`. Femora's installation page says when to pin: `OMP_PROC_BIND=spread
OMP_PLACES=threads` on a large server running one analysis (the published TACC timings pin). Not
pinning is the safe default: two pinned runs on one computer can share cores and each run at half
speed. A user's own settings are kept as they are.

## Building the wheels

Linux (each processor type on its own machine), in the manylinux_2_28 image with Apptainer:

```bash
module load tacc-apptainer
apptainer pull manylinux_2_28_$(uname -m).sif docker://quay.io/pypa/manylinux_2_28_$(uname -m)
apptainer exec --cleanenv manylinux_2_28_$(uname -m).sif scripts/build_wheel.sh <work dir>
```

`--cleanenv` matters: without it TACC's `CC=nvc` reaches the container. Vista builds the
aarch64 wheel, Lonestar6 or Stampede3 the x86-64 wheel. About 10 minutes on 64 cores; set
`--env JOBS=64` (the session's `OMP_NUM_THREADS=1` makes `nproc` say 1, and 120 compiles at once
ran a 256 GB node out of memory).

On Lonestar6 put the work dir on the node's local disk (`/tmp`), not on `/scratch`: there `ar`
fails on some object files with "error reading ...: Cannot allocate memory" (2026-12-20,
`internal_force_pairs_2.cpp.o`, twice, also in a fresh build folder), while the same file
archives from `/tmp`. The first x86-64 wheel (0.0.1) was built on `/scratch` before it showed.
Lonestar6's `/scratch` is also slow at many small files: HDF5's build took 12 minutes there.

macOS (Apple Silicon), with only Xcode's command-line tools and python3:

```bash
scripts/build_wheel_macos.sh ~/femorax-wheel
```

It builds the dependencies (about 10 minutes the first time), the wheel, then installs it in a
fresh environment and runs the example models (`ALL CHECKS PASSED` at the end).

Windows x86-64, from Git for Windows' bash, with Visual Studio 2022 (the C++ workload), CMake
and a Python 3.9+ (`PYTHON`, default `python`):

```bash
bash -o igncr scripts/build_wheel_windows.sh <work dir>
```

The Windows wheel differs from the others in three ways: Kokkos' Threads backend in place of
OpenMP (MSVC's OpenMP is version 2.0, too old for Kokkos; Threads runs on `std::thread`, takes
its count from `OMP_NUM_THREADS` and every physical core without it, and pins no threads);
HDF5 is a DLL in the wheel's `bin` folder next to `femorax.exe`, with its license notice
(`HDF5_COPYING.txt`), because HDF5's CMake refuses a thread-safe static library on Windows
(`hdf5.dll`, with a static zlib 1.3.1 inside); and everything is built with the static MSVC runtime (`/MT`), so `femorax.exe`
and `hdf5.dll` need only Windows' own libraries (the script runs the program with `PATH` cut down
to `System32` to check it). The `femorax` command runs the program as a child process (Windows
cannot replace a process as `os.execv` does on POSIX) and passes its exit code on.

Femora's dependency on `femorax` names the platforms it is built for: add Windows
(`sys_platform == 'win32' and platform_machine == 'AMD64'`) to that marker in Femora's
`pyproject.toml` only once a Windows `femorax` wheel of the same version is on PyPI.

## Checking a wheel

1. A fresh environment on every Python from 3.9 to 3.14: `femorax --version`,
   `python -m femorax info`, `femorax.executable()`.
2. Femora's examples run with the wheel's program (`FEMORA_FEMORAX=$(python -c "import
   femorax; print(femorax.executable())")`) and with a TACC build; every recorded value
   compared, and the run times.

First Linux aarch64 wheel (2026-12-20, Vista gh, 16 threads): installs and runs on Python 3.9
to 3.14; seven Femora examples (layered and nonlinear soil columns, the braced frame, the
cantilever, the DRM box, staged construction, the embedded block with contact) give every
recorded value **bit for bit** as the TACC build (`vista-cpu-release`, GCC 13; 16 result files),
in the same solver time (braced frame 16.8 s against 17.6 s, block contact 29.9 s against
31.5 s). The two fixes it took: the thread-safe HDF5 and the static OpenMP (above).

## Releasing (GitHub Actions and Trusted Publishing)

Every release is built and uploaded by GitHub, with no tokens:

1. Set the version in both repositories: `project(FemoraX VERSION ...)` in `CMakeLists.txt`, and
   `version` plus the `femorax==` pin in Femora's `pyproject.toml`. In Femora's `CHANGELOG.md`,
   the one record of what changed for both (users see one product), rename `## Unreleased` to
   `## X.Y.Z (YYYY-MM-DD)` and check that it names every change a user would notice since the last
   release, FemoraX's included (`python scripts/changelog.py commits --solver ../FemoraX` lists
   both repositories' commits). Femora's `release.yml` refuses a tag whose version has no section,
   and after the upload makes the section the text of Femora's GitHub release; the documentation's
   Release Notes page includes the file.
2. FemoraX: push the tag `vX.Y.Z`. `.github/workflows/wheels.yml` builds the wheels with
   cibuildwheel (the same scripts as by hand) on GitHub's Linux x86-64, Linux ARM, Apple
   Silicon and Windows x86-64 machines, tests each one, and uploads them to PyPI.
3. When `femorax X.Y.Z` is on PyPI: Femora, push the tag `vX.Y.Z` to GeotechUW/Femora; its
   `.github/workflows/release.yml` builds the wheel and the source distribution and uploads them.

PyPI trusts these uploads through its Trusted Publishers (set once by the PyPI account's owner):
`femorax` from `amnp95/FemoraX`, workflow `wheels.yml`; `femora` from `GeotechUW/Femora`, workflow
`release.yml`; no environment. PyPI never accepts a file twice: a broken release is fixed with the
next version. Started by hand (Run workflow), `wheels.yml` builds and tests without uploading.
FemoraX's and Femora's repositories are public: their GitHub runs are not counted against the
account's minutes.

**GPU wheels** (docs/design.md, "GPU wheels"): the same FemoraX tag also starts
`.github/workflows/gpu-wheels.yml`, which builds one GPU program per job (about 5 to 30 minutes on
Linux, longer on Windows), packs the `femorax-cuda` wheels of Linux x86-64, Linux aarch64 and Windows
x86-64, starts every program on its platform, and attaches the wheels and `SHA256SUMS` to the GitHub
release of the tag (not PyPI: each wheel is above its 100 MB limit). A push to the branch `gpu-wheels`
runs the same build and checks without a release; the tag then reuses that run's programs when their
sources are the same. Before Femora's tag: write the index pages from the release and commit them in
Femora,

```
python scripts/cuda_wheel_index.py --out ../Femora/website/public/whl vX.Y.Z [earlier tags]
```

(every release still offered is listed), and set Femora's `cuda` extra to `femorax-cuda==X.Y.Z`.
Femora's release deploys the pages to https://femora.io/whl/, from which
`pip install "femora[cuda]" --extra-index-url https://femora.io/whl/` installs. GitHub's machines have
no GPU: run the GPU tests on cards before announcing a release.

By hand, if GitHub is not available: the build commands above, then `twine upload` of the wheels
(`femorax` first) with an "Entire account" PyPI token, entered at twine's prompt.
