#!/usr/bin/env bash
# The distributed setup against the whole model on one process (docs/design.md, "Scale-out: each process its part"): a
# small layered box from benchmarks/scaling/make_box.py, gravity then shaking (schema 1.17's purpose steps), run by one
# process reading the whole model and by NP processes each reading its own block (femorax run --distributed); the
# centre line's displacements and accelerations agree to the tolerance given (relaxation's gravity and the explicit
# shaking: rounding, amplified by the sand's plasticity).
# The variant "ties" is the elastic box with tests/parallel/add_ties.py's additions.
#   distributed_box.sh <femorax> <python> <mpiexec> <np> <dir> <soil: elastic|pdmy|ties> <tolerance>
set -euo pipefail
femorax=$1 python=$2 mpiexec=$3 np=$4 dir=$5 soil=$6 tol=$7
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
rm -rf "${dir:?}"
mkdir -p "$dir/one" "$dir/many"
"$python" "$root/benchmarks/scaling/make_box.py" "$dir/box.femorax.h5" --n 6 5 8 --h 2.0 --soil "${soil/ties/elastic}" \
  --layers 3 --duration 0.3 --frequency 5 --cycles 1 --gravity-tolerance 1e-12 --vtkhdf-dt 0.05 > /dev/null
[ "$soil" = ties ] && "$python" "$here/add_ties.py" "$dir/box.femorax.h5" 6 5 8
(cd "$dir/one" && OMP_NUM_THREADS=2 "$femorax" run ../box.femorax.h5 --quiet)
(cd "$dir/many" && OMP_NUM_THREADS=2 "$mpiexec" -n "$np" "$femorax" run ../box.femorax.h5 --quiet --distributed)
"$python" - "$dir" "$tol" <<'EOF'
import sys
import numpy as np
d, tol = sys.argv[1], float(sys.argv[2])
worst = 0.0
for name in ("line_disp", "line_accel"):
    a = np.loadtxt(f"{d}/one/results/{name}.txt", ndmin=2)
    b = np.loadtxt(f"{d}/many/results/{name}.txt", ndmin=2)
    assert a.shape == b.shape, (name, a.shape, b.shape)
    peak = np.abs(a[:, 1:]).max()
    assert peak > 0.0, name
    rel = np.abs(a - b).max() / peak
    print(f"{name}: {a.shape[0]} records, peak {peak:.4g}, largest difference {rel:.2e} of the peak")
    worst = max(worst, rel)
# The VTKHDF recorder of the whole box: one file whatever the number of processes, its mesh equal (points in tag order,
# cells in tag order) and its values within the tolerance.
import h5py
with h5py.File(f"{d}/one/results/box0.vtkhdf") as f1, h5py.File(f"{d}/many/results/box0.vtkhdf") as f2:
    a, b = f1["VTKHDF"], f2["VTKHDF"]
    for name in ("Points", "Connectivity", "Offsets", "Types", "PointData/nodeTags", "CellData/eleTags",
                 "NumberOfPoints", "NumberOfCells", "NumberOfConnectivityIds", "Steps/Values"):
        x, y = a[name][()], b[name][()]
        assert x.shape == y.shape and np.array_equal(x, y), f"VTKHDF {name} differs"
    assert a["Steps"].attrs["NSteps"] == b["Steps"].attrs["NSteps"]
    for name in ("PointData/displacement", "PointData/acceleration", "CellData/stress3D6", "CellData/strain3D6"):
        x, y = a[name][()], b[name][()]
        assert x.shape == y.shape, (name, x.shape, y.shape)
        rel = np.abs(x - y).max() / np.abs(x).max()
        print(f"VTKHDF {name}: {x.shape[0]} rows, largest difference {rel:.2e} of the peak")
        worst = max(worst, rel)
assert worst <= tol, f"the distributed run differs by {worst:.2e} of the peak (tolerance {tol})"
EOF
