#!/usr/bin/env bash
# The distributed setup against the whole model on one process (docs/design.md, "Scale-out: each process its part"): a
# small layered box from benchmarks/scaling/make_box.py, gravity then shaking (schema 1.17's purpose steps), run by one
# process reading the whole model and by NP processes each reading its own block (femorax run --distributed); the
# centre line's displacements and accelerations agree to the tolerance given (relaxation's gravity and the explicit
# shaking: rounding, amplified by the sand's plasticity).
# The variant "ties" is the elastic box with tests/parallel/add_ties.py's additions; "big" the elastic box with node and
# element tags past int32 (schema 1.18: int64 datasets). Every variant also has tests/parallel/add_recorders.py's VTKHDF
# recorders of a region, of an element list and of stations, checked against the whole-box recorder of the same run.
# With np = 1 (builds without MPI; mpiexec unused) only the one-process run and its recorders are checked.
#   distributed_box.sh <femorax> <python> <mpiexec> <np> <dir> <soil: elastic|pdmy|ties|big> <tolerance>
set -euo pipefail
femorax=$1 python=$2 mpiexec=$3 np=$4 dir=$5 soil=$6 tol=$7
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
rm -rf "${dir:?}"
mkdir -p "$dir/one" "$dir/many"
offset=0
[ "$soil" = big ] && offset=3000000000
material=$soil
case $soil in ties|big) material=elastic ;; esac
"$python" "$root/benchmarks/scaling/make_box.py" "$dir/box.femorax.h5" --n 6 5 8 --h 2.0 --soil "$material" \
  --layers 3 --duration 0.3 --frequency 5 --cycles 1 --gravity-tolerance 1e-12 --vtkhdf-dt 0.05 --tag-offset $offset \
  > /dev/null
if [ "$soil" = ties ]; then "$python" "$here/add_ties.py" "$dir/box.femorax.h5" 6 5 8; fi
"$python" "$here/add_recorders.py" "$dir/box.femorax.h5" 6 5 8
(cd "$dir/one" && OMP_NUM_THREADS=2 "$femorax" run ../box.femorax.h5 --quiet)
if [ "$np" -gt 1 ]; then
  (cd "$dir/many" && OMP_NUM_THREADS=2 "$mpiexec" -n "$np" "$femorax" run ../box.femorax.h5 --quiet --distributed)
fi
"$python" - "$dir" "$tol" "$soil" "$np" <<'EOF'
import sys
import numpy as np
d, tol, soil, np_ = sys.argv[1], float(sys.argv[2]), sys.argv[3], int(sys.argv[4])
runs = ("one", "many") if np_ > 1 else ("one",)
worst = 0.0
for name in ("line_disp", "line_accel") if np_ > 1 else ():
    a = np.loadtxt(f"{d}/one/results/{name}.txt", ndmin=2)
    b = np.loadtxt(f"{d}/many/results/{name}.txt", ndmin=2)
    assert a.shape == b.shape, (name, a.shape, b.shape)
    peak = np.abs(a[:, 1:]).max()
    assert peak > 0.0, name
    rel = np.abs(a - b).max() / peak
    print(f"{name}: {a.shape[0]} records, peak {peak:.4g}, largest difference {rel:.2e} of the peak")
    worst = max(worst, rel)
# Each VTKHDF recorder: one file whatever the number of processes, its mesh equal (points in tag order; cells in tag
# order, in the list's order for an element list or stations) and its values within the tolerance.
import h5py
MESH = ("Points", "Connectivity", "Offsets", "Types", "PointData/nodeTags", "CellData/eleTags",
        "NumberOfPoints", "NumberOfCells", "NumberOfConnectivityIds", "Steps/Values")
VALUES = {"box": ("PointData/displacement", "PointData/acceleration", "CellData/stress3D6", "CellData/strain3D6"),
          "upper": ("PointData/displacement", "PointData/acceleration", "CellData/stress3D6"),
          "listed": ("PointData/displacement", "CellData/stress3D6"),
          "stations": ("PointData/displacement", "PointData/acceleration")}
files = {"box": "box0.vtkhdf", "upper": "upper.vtkhdf", "listed": "listed.vtkhdf", "stations": "stations.vtkhdf"}
for rec, file in files.items() if np_ > 1 else ():
    with h5py.File(f"{d}/one/results/{file}") as f1, h5py.File(f"{d}/many/results/{file}") as f2:
        a, b = f1["VTKHDF"], f2["VTKHDF"]
        for name in MESH:
            x, y = a[name][()], b[name][()]
            assert x.shape == y.shape and np.array_equal(x, y), f"VTKHDF {rec} {name} differs"
        assert a["Steps"].attrs["NSteps"] == b["Steps"].attrs["NSteps"]
        for name in VALUES[rec]:
            x, y = a[name][()], b[name][()]
            assert x.shape == y.shape, (rec, name, x.shape, y.shape)
            rel = np.abs(x - y).max() / np.abs(x).max()
            print(f"VTKHDF {rec} {name}: {x.shape[0]} rows, largest difference {rel:.2e} of the peak")
            worst = max(worst, rel)
        if soil == "big":  # tags past int32 are written as int64
            assert a["PointData/nodeTags"].dtype == np.int64 and a["CellData/eleTags"].dtype == np.int64, rec

# What the region, list and station recorders hold, against the whole-box recorder of the same run (same steps, same
# state: the same values bit for bit).
with h5py.File(f"{d}/box.femorax.h5") as m:
    region = set(m["regions/upper/elements"][()].tolist())
    upper_list = m["recorders/upper/elements"][()].tolist()
    listed = m["recorders/listed/elements"][()].tolist()
    stations = m["recorders/stations/nodes"][()].tolist()
for run in runs:
    def load(file):
        f = h5py.File(f"{d}/{run}/results/{file}")
        return f, f["VTKHDF"]
    fb, box = load(files["box"])
    steps = int(np.ravel(box["Steps"].attrs["NSteps"])[0])
    nb, cb = int(box["NumberOfPoints"][0]), int(box["NumberOfCells"][0])
    row_of = {t: i for i, t in enumerate(box["PointData/nodeTags"][()].tolist())}
    cell_of = {t: i for i, t in enumerate(box["CellData/eleTags"][()].tolist())}
    conn_b, off_b = box["Connectivity"][()], box["Offsets"][()]
    node_tags_b = box["PointData/nodeTags"][()]

    def cell_nodes(c):
        return set(node_tags_b[conn_b[off_b[c]:off_b[c + 1]]].tolist())

    def check(rec, cells, points, vertex=False):
        f, v = load(files[rec])
        assert int(np.ravel(v["Steps"].attrs["NSteps"])[0]) == steps and np.array_equal(v["Steps/Values"][()], box["Steps/Values"][()]), rec
        assert v["CellData/eleTags"][()].tolist() == cells, (rec, "cells")
        assert v["PointData/nodeTags"][()].tolist() == points, (rec, "points")
        n, c = len(points), len(cells)
        tags = v["PointData/nodeTags"][()]
        conn, off = v["Connectivity"][()], v["Offsets"][()]
        if vertex:
            assert (v["Types"][()] == 1).all() and np.array_equal(off, np.arange(c + 1)), rec
            assert tags[conn].tolist() == cells, (rec, "vertex connectivity")
        else:
            for k, t in enumerate(cells):
                assert set(tags[conn[off[k]:off[k + 1]]].tolist()) == cell_nodes(cell_of[t]), (rec, "connectivity", t)
        rows = [row_of[t] for t in points]
        cols = [cell_of[t] for t in cells] if not vertex else None
        for name in VALUES[rec]:
            x = v[name][()]
            if name.startswith("PointData"):
                ref = box[name][()].reshape(steps, nb, -1)[:, rows]
                x = x.reshape(steps, n, -1)
            else:
                ref = box[name][()].reshape(steps, cb, -1)[:, cols]
                x = x.reshape(steps, c, -1)
            assert np.array_equal(x, ref), (run, rec, name, np.abs(x - ref).max())
        f.close()

    union = sorted(region | set(upper_list))
    check("upper", union, sorted(set().union(*(cell_nodes(cell_of[t]) for t in union))))
    check("listed", listed, sorted(set().union(*(cell_nodes(cell_of[t]) for t in listed))))
    check("stations", stations, sorted(stations), vertex=True)
    fb.close()
    print(f"{run}: the region, list and station recorders hold the whole box's values at their nodes and cells")
assert worst <= tol, f"the distributed run differs by {worst:.2e} of the peak (tolerance {tol})"
EOF
