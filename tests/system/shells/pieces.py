#!/usr/bin/env python3
"""The wall-and-slab building of make_building.py on several processes against one (schema 1.24's shells), or with --walls the
reinforced concrete walls of make_wall.py (schema 1.25) through their first push, until they have cracked. --uniform: every shell of
the building with Uniform damping, whose filters are state that a cut must not touch. --cables: the cables, links and steel plates
of ../cable_link/make_model.py (schema 1.26), each cable with a tension of its own.

    pieces.py <femorax with MPI> <work dir> --mpiexec <path> --processes N [--explicit DT] [--walls | --uniform | --cables]

Two ways to cut it: every process reads the whole file, and each reads its block (`--distributed`). The displacements,
rotations and accelerations of the recorded nodes and the VTKHDF file (mesh, displacements, shellForce8 or force3D) must be those of one
process within 1e-9 of their peaks (the implicit solves' tolerance; explicit stages: rounding).
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("femorax")
ap.add_argument("work")
ap.add_argument("--mpiexec", required=True)
ap.add_argument("--processes", type=int, required=True)
ap.add_argument("--explicit")
ap.add_argument("--walls", action="store_true")
ap.add_argument("--uniform", action="store_true")
ap.add_argument("--cables", action="store_true")
o = ap.parse_args()
work = Path(o.work)
shutil.rmtree(work, ignore_errors=True)
work.mkdir(parents=True)
py = [sys.executable]
source, forces = ("wall.tcl", "shellForce8") if o.walls else ("model.tcl", "force3D") if o.cables else ("building.tcl", "shellForce8")
if o.cables:
    subprocess.run(py + [str(HERE.parent / "cable_link/make_model.py"), str(work), "--t-end", "0.4"], check=True, stdout=subprocess.DEVNULL)
elif o.walls:
    subprocess.run(py + [str(HERE / "make_wall.py"), str(work)], check=True, stdout=subprocess.DEVNULL)
    tcl = (work / "wall.tcl").read_text()
    assert tcl.count("[getTime] < 0.399500") == 1
    (work / "wall.tcl").write_text(tcl.replace("[getTime] < 0.399500", "[getTime] < 0.119500"))
else:
    subprocess.run(py + [str(HERE / "make_building.py"), str(work), "--t-end", "0.2"] + (["--uniform", "all"] if o.uniform else []), check=True, stdout=subprocess.DEVNULL)
options = ["--explicit", o.explicit] if o.explicit else []
if o.walls or o.cables:  # small stiff models; explicit stages of 6,000 and 20,000 steps
    options += ["--recorder-dt", "1e-3", "--solver-max-iterations", "20000"]
subprocess.run(py + [str(HERE.parent / "femora_example/tcl_to_femorax.py"), source,
                     "m.femorax.h5", "--responses", "disp " + forces] + options, check=True, cwd=work, stdout=subprocess.DEVNULL)


def run(name, launcher, options):
    d = work / name
    d.mkdir()
    shutil.copy(work / "m.femorax.h5", d)
    r = subprocess.run(launcher + [o.femorax, "run", "m.femorax.h5"] + options, cwd=d, text=True, capture_output=True,
                       env={**os.environ, "OMP_NUM_THREADS": "2", "OMP_PROC_BIND": "false"})
    if r.returncode:
        sys.exit(f"{name}: exit {r.returncode}\n{r.stdout}\n{r.stderr}")
    with h5py.File(d / "femorax.vtkhdf") as f:
        f = f["VTKHDF"]
        mesh = {k: f[k][()] for k in ("Connectivity", "Offsets", "Types", "Points", "CellData/eleTags", "PointData/nodeTags")}
        fields = {k: f[k][()] for k in ("PointData/displacement", "CellData/" + forces)}
    if o.cables:  # two nodes of the panel and the block; the bridge
        disp, bridge = (np.loadtxt(d / f"{part}.txt")[:, 1:] for part in ("solid", "bridge"))
        disp = disp.reshape(-1, 3, 6)
        return mesh, fields | {"displacements": disp[..., :3], "rotations": disp[..., 3:], "bridge": bridge}
    disp = np.loadtxt(d / "disp.txt")[:, 1:]
    if o.walls:  # three nodes of each wall, x, z and the rotation about y
        disp = disp.reshape(len(disp), -1, 3)
        fields |= {"displacements": disp[..., :2], "rotations": disp[..., 2:]}
    else:
        disp = disp.reshape(-1, 6, 6)
        fields |= {"displacements": disp[..., :3], "rotations": disp[..., 3:], "accelerations": np.loadtxt(d / "accel.txt")[:, 1:]}
    return mesh, fields


mpi = [o.mpiexec, "-n", str(o.processes), "--bind-to", "none", "--oversubscribe"]
mesh, one = run("one", [], [])
ok = True
for name, options in (("whole", []), ("blocks", ["--distributed"])):
    other, many = run(name, mpi, options)
    same = all(np.array_equal(mesh[k], other[k]) for k in mesh)
    worst = max((np.abs(many[k] - one[k]).max() / np.abs(one[k]).max(), k) for k in one)
    good = same and worst[0] <= 1e-9
    print(f"== {'cables, links, steel' if o.cables else 'shells'} on {o.processes} processes ({name}): mesh {'the same' if same else 'DIFFERENT'}, "
          f"{worst[0]:.1e} of the peak ({worst[1]}){'' if good else ' FAILED'}")
    ok &= good
sys.exit(0 if ok else 1)
