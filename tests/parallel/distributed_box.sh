#!/usr/bin/env bash
# The distributed setup against the whole model on one process (docs/design.md, "Scale-out: each process its part"): a
# small layered box from benchmarks/scaling/make_box.py, gravity then shaking (schema 1.17's purpose steps), run by one
# process reading the whole model and by NP processes each reading its own block (femorax run --distributed); the
# centre line's displacements and accelerations agree to the tolerance given (relaxation's gravity and the explicit
# shaking: rounding, amplified by the sand's plasticity).
#   distributed_box.sh <femorax> <python> <mpiexec> <np> <dir> <soil: elastic|pdmy> <tolerance>
set -euo pipefail
femorax=$1 python=$2 mpiexec=$3 np=$4 dir=$5 soil=$6 tol=$7
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
rm -rf "${dir:?}"
mkdir -p "$dir/one" "$dir/many"
"$python" "$root/benchmarks/scaling/make_box.py" "$dir/box.femorax.h5" --n 6 5 8 --h 2.0 --soil "$soil" --layers 3 \
  --duration 0.3 --frequency 5 --cycles 1 --gravity-tolerance 1e-12 > /dev/null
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
assert worst <= tol, f"the distributed run differs by {worst:.2e} of the peak (tolerance {tol})"
EOF
