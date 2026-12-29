"""Runs the program and reads what it writes."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import h5py
import numpy as np

from .crust import Crust
from .earthquake import Earthquake
from .place import Place
from .receivers import Block, Receivers
from .rupture import Rupture


_TILED_ABOVE = 2**30  # bytes of one field of the file


def find_program(device: str = "auto") -> Path:
    """Return the program that does the computing.

    Args:
        device: `"gpu"`, `"cpu"`, or `"auto"` for the GPU when there is one.

    Returns:
        The path of the program.

    Raises:
        FileNotFoundError: If there is no program for the device.
        ValueError: If the device is not known.
    """
    if device not in ("auto", "gpu", "cpu"):
        raise ValueError("The device must be 'auto', 'gpu' or 'cpu'.")
    if os.environ.get("FEMORA_WAVES_PROGRAM"):
        return Path(os.environ["FEMORA_WAVES_PROGRAM"])
    here = Path(__file__).resolve().parent
    root = here.parent.parent
    gpu = [here / "bin" / "femora-waves-cuda", *sorted(root.glob("build/*cuda/femora-waves"))]
    cpu = [here / "bin" / "femora-waves", *sorted(root.glob("build/*cpu/femora-waves"))]
    has_gpu = device == "gpu" or (device == "auto" and shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0)
    for p in (gpu if device == "gpu" else gpu + cpu if has_gpu else cpu):
        if p.exists():
            return p
    raise FileNotFoundError(f"No femora-waves program for device '{device}' was found.")


class Motions:
    """The motion that a run wrote: a file, read piece by piece.

    For a [Block][femora_waves.Block] the file is an H5DRM file, ready for Femora's DRM pattern.

    Example:
        ```python
        from femora_waves import Motions

        motions = Motions("site.h5drm")
        print(motions.time[-1], motions.points.shape)
        acceleration = motions.read("acceleration", 0)
        ```
    """

    def __init__(self, path: str | Path):
        """Open a result file.

        Args:
            path: File written by `simulate`.
        """
        self.path = Path(path)
        with h5py.File(self.path) as f:
            self.is_block = "DRM_Data" in f
            self._group = "DRM_Data" if self.is_block else "Stations"
            meta = f["DRM_Metadata" if self.is_block else "Metadata"]
            self.step, start = float(meta["dt"][()]), float(meta["tstart"][()])
            self.points = f[self._group]["xyz"][:]
            self.time = start + np.arange(f[self._group]["displacement"].shape[1]) * self.step
            self.after_rupture = float(meta["start_after_rupture"][()])
            self.inner = f[self._group]["internal"][:].astype(bool) if self.is_block else None

    def read(self, name: str, points: int | slice | Sequence[int] | None = None) -> np.ndarray:
        """Read the motion of some points.

        Args:
            name: `"displacement"`, `"velocity"` or `"acceleration"`.
            points: Number of a point, several numbers, a slice, or all points when left out.

        Returns:
            Values in m, m/s or m/s²: points, then x, y, z, then time; without the first part for a single point.
        """
        with h5py.File(self.path) as f:
            data = f[self._group][name]
            n = len(self.points)
            if points is None or isinstance(points, slice):
                a, b, c = (points or slice(None)).indices(n)
                return data[3 * a : 3 * b].reshape(-1, 3, data.shape[1])[:: c or 1]
            if np.ndim(points) == 0:
                i = int(points) % n
                return data[3 * i : 3 * i + 3]
            return np.stack([data[3 * int(i) : 3 * int(i) + 3] for i in points])

    def center(self, name: str) -> np.ndarray:
        """Read the motion at the middle of a block's surface, where there is no point of the block itself.

        Args:
            name: `"displacement"`, `"velocity"` or `"acceleration"`.

        Returns:
            Rows x, y, z over time.

        Raises:
            ValueError: If the run was not made for a block.
        """
        if not self.is_block:
            raise ValueError("Only the results of a block have a middle.")
        with h5py.File(self.path) as f:
            return f["DRM_QA_Data"][name][:]

    def pattern(self) -> dict:
        """Return the arguments of Femora's `model.pattern.h5drm` for a local model in the block's own frame.

        Returns:
            The keyword arguments.
        """
        return dict(filepath=str(self.path.resolve()), factor=1.0, crd_scale=1.0, distance_tolerance=0.01, do_coordinate_transformation=0, transform_matrix=[1, 0, 0, 0, 1, 0, 0, 0, 1], origin=[0, 0, 0])


def simulate(
    crust: Crust,
    quake: Earthquake | Rupture,
    receivers: Receivers | Sequence[Receivers],
    fmax: float,
    duration: float,
    output: str | Path,
    step: float | None = None,
    start: float | None = None,
    velocity: bool = True,
    opensees: bool = False,
    device: str = "auto",
    devices: int = 1,
    launcher: Sequence[str] = (),
    threads: int | None = None,
    accuracy: float = 1e-5,
    verbose: bool = True,
) -> Motions | list[Motions]:
    """Compute the motion of the ground at stations or around a block.

    Args:
        crust: The layers between the earthquake and the points.
        quake: The earthquake. It is cut into points as small as `fmax` needs; give a
            [Rupture][femora_waves.Rupture] to choose the points yourself.
        receivers: [Stations][femora_waves.Stations] or a [Block][femora_waves.Block], or a list of them.
        fmax: Highest frequency in Hz. Above it the motion fades out and ends at 1.25 times this frequency.
        duration: Length of the result in s.
        output: File to write. For a block it is an H5DRM file. For a list of receivers the name gets their number:
            `site.h5` becomes `site_1.h5`, `site_2.h5` and so on.
        step: Time between two values in s; when left out, a fortieth of the shortest period for a block and a tenth
            for stations. A local model joins the values by straight lines, whose corners make single elements
            buzz when the step is long: halving the step makes that four times smaller.
        start: First time of the result in s after the rupture began; just before the first wave when left out.
        velocity: Whether to write the velocity too. Femora does not need it.
        opensees: Whether to turn the vertical motion around, as OpenSees expects it in an H5DRM file.
        device: `"gpu"`, `"cpu"`, or `"auto"` for the GPU when there is one.
        devices: Number of programs that share the points. On one machine each takes a graphics card of its own.
        launcher: Command that starts one of the programs on another machine, for example
            `("srun", "-n", "1", "-N", "1", "--exact")` inside a Slurm job; the folder of `output` must be shared.
        threads: Number of processor cores of each program; all when left out.
        accuracy: Error to aim at, relative to the motion.
        verbose: Whether to print the progress.

    Returns:
        The motion, or a list with one motion for each of the receivers.

    Raises:
        ValueError: If the time is too short for the slowest shear wave.
        RuntimeError: If the program fails.
    """
    if not isinstance(receivers, Receivers):
        output, options = Path(output), dict(fmax=fmax, duration=duration, step=step, start=start, velocity=velocity, opensees=opensees, device=device, devices=devices, launcher=launcher, threads=threads, accuracy=accuracy, verbose=verbose)
        return [simulate(crust, quake, x, output=output.with_stem(f"{output.stem}_{i + 1}"), **options) for i, x in enumerate(receivers)]
    if isinstance(quake, Earthquake):
        place = receivers.place
        if quake.on_map != (place is not None):
            receivers.zero(Place(0, 0) if quake.on_map else None)  # says what is wrong
        rupture = quake.points(crust, fmax, near=_corners(receivers.from_place(place)), place=place)
    else:
        rupture, place = quake, quake.place
    where = receivers.from_place(place)
    fstop = 1.25 * fmax
    is_block = isinstance(receivers, Block)
    step = (0.025 if is_block else 0.1) / fmax if step is None else float(step)
    first, last = _arrivals(crust, rupture, where)
    if start is None:
        start = max(0.0, np.floor((first - 2 / (fstop - fmax) - 0.2) / step) * step)
    if start + duration < last:
        raise ValueError(f"The last shear wave arrives {last:.1f} s after the rupture begins; {start:.1f} s + {duration:g} s is too short.")
    points = where
    if is_block:
        points = np.vstack([where, receivers.zero(place)])
    axes = receivers.axes.copy()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        job = Path(folder) / "job.h5"
        with h5py.File(job, "w") as f:
            f["crust/layers"] = crust.table
            f["crust"].attrs["reference_frequency"] = crust.reference_frequency
            f["sources/xyz"], f["sources/moment"], f["sources/time"] = rupture.positions, rupture.moments, rupture.times
            f["sources/rate"], f["sources/rate_row"] = rupture.rates, rupture.rate_rows
            f["sources"].attrs["rate_dt"] = rupture.rate_step
            f["receivers/xyz"], f["receivers/axes"], f["receivers/origin"] = points, axes, receivers.zero(place)
            if is_block:
                f["receivers/internal"], f["receivers/spacing"] = receivers.inner.astype(np.int32), receivers.spacing
            run = f.create_group("run").attrs
            run["fmax"], run["fstop"], run["dt"], run["tstart"], run["duration"], run["accuracy"] = fmax, fstop, step, start, duration, accuracy
            run["velocity"], run["opensees"] = int(velocity), int(opensees)
            run["tile"] = _tile(len(points), int(duration / step) + 1) if is_block else 0
        _start(find_program(device), job, output, devices, launcher, threads or len(os.sched_getaffinity(0)), verbose)
    return Motions(output)


def _tile(points: int, times: int) -> int:
    """Return how many time steps of all points should lie together in the file of a block.

    Femora reads the motion of all points for a short time after the other. For a large block that is slow when every
    record lies in one piece, because each short time is then spread over the whole file.

    Args:
        points: Number of points.
        times: Number of time steps.

    Returns:
        The number, or 0 for a file with every record in one piece.
    """
    if 12 * points * times < _TILED_ABOVE:
        return 0
    window = 2**28 / (48 * points)  # what Femora reads at a time
    return int(2 ** np.clip(np.floor(np.log2(window)), 3, 7))


def _start(program: Path, job: Path, output: Path, devices: int, launcher: Sequence[str], threads: int, verbose: bool) -> None:
    """Run the program, or several that share the points, and wait for them.

    Args:
        program: The program.
        job: Its input.
        output: File to write.
        devices: Number of programs.
        launcher: Words in front of the program's name.
        threads: Processor cores of each.
        verbose: Whether to print what the first one says.

    Raises:
        RuntimeError: If one of them fails.
    """

    def command(*words: str) -> list[str]:
        return [str(program), *words[:1], str(job), str(output), *words[1:]]

    env = dict(os.environ, OMP_NUM_THREADS=str(threads), OMP_PROC_BIND="spread", OMP_PLACES="cores")
    if devices > 1:
        made = subprocess.run(command("create"), env=env, capture_output=True, text=True)
        if made.returncode:
            raise RuntimeError(made.stderr.strip() or "femora-waves could not make the file.")
    running = []
    for i in range(devices):
        own = dict(env)
        if devices > 1 and not launcher:
            cards = [x for x in env.get("CUDA_VISIBLE_DEVICES", "").split(",") if x]
            own["CUDA_VISIBLE_DEVICES"] = cards[i % len(cards)] if cards else str(i)
        words = command("run", *(("--part", f"{i}/{devices}") if devices > 1 else ()))
        running.append(subprocess.Popen([*launcher, *words], env=own, stdout=subprocess.PIPE if i == 0 else subprocess.DEVNULL, stderr=subprocess.PIPE, text=True))
    first = running[0].stdout
    assert first is not None
    for line in first:
        if verbose:
            print(line, end="", flush=True)
    messages = [x.communicate()[1] for x in running]
    for x, message in zip(running, messages):
        if x.returncode:
            raise RuntimeError(message.strip() or f"femora-waves stopped with code {x.returncode}.")


def _corners(points: np.ndarray) -> np.ndarray:
    """Return the points, or the corners of the box around them when there are more than 40."""
    if len(points) <= 40:
        return points
    lo, hi = points.min(0), points.max(0)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def _arrivals(crust: Crust, rupture: Rupture, points: np.ndarray) -> tuple[float, float]:
    """Return when the first P wave and the last S wave reach the points, in s after the rupture began.

    A few hundred pieces of the fault stand for all: the nearest, the farthest, the first and the last ones. Many points
    are replaced by the corners of the box around them.
    """
    points = _corners(points)
    p, t = rupture.positions, rupture.times
    away = np.hypot(*(p[:, :2] - points[:, :2].mean(0)).T)
    some = np.linspace(0, len(p) - 1, 100).astype(int)
    pick = np.unique(np.concatenate([np.argsort(v)[k] for v in (away, t, away + 3000 * t) for k in (slice(10), slice(-10, None))] + [some]))
    first = min(t[i] + crust.arrival(np.hypot(*(p[i, :2] - x[:2])), p[i, 2], "p", x[2]) for i in pick for x in points)
    last = max(t[i] + crust.arrival(np.hypot(*(p[i, :2] - x[:2])), p[i, 2], "s", x[2]) for i in pick for x in points)
    return first, last
