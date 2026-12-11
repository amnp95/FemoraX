#!/usr/bin/env bash
# A distributed run checks the references the reader checks in a whole model (docs/design.md, "Scale-out: each process
# its part"): a box of benchmarks/scaling/make_box.py with one bad reference at a time, a nodal mass on a node that does
# not exist, a damping region naming an element that does not exist, a uniform excitation in a DOF no node has; run by
# NP processes each reading its own block (femorax run --distributed), each must stop as invalid (exit 4) naming it.
#   distributed_refused.sh <femorax> <python> <mpiexec> <np> <dir>
set -uo pipefail
femorax=$1 python=$2 mpiexec=$3 np=$4 dir=$5
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
rm -rf "${dir:?}"
mkdir -p "$dir"
"$python" "$root/benchmarks/scaling/make_box.py" "$dir/box.femorax.h5" --n 4 4 4 --soil elastic --layers 2 \
  --duration 0.05 --alpha-m 0.5 > /dev/null || exit 1
status=0
for case in mass region dof; do
  cp "$dir/box.femorax.h5" "$dir/$case.femorax.h5"
  "$python" - "$dir/$case.femorax.h5" "$case" <<'EOF' || exit 1
import sys
import h5py
import numpy as np
path, case = sys.argv[1], sys.argv[2]
with h5py.File(path, "r+") as f:
    if case == "mass":
        m = f.create_group("mass")
        m.create_dataset("node", data=np.array([1, 99999], np.int32))
        m.create_dataset("dof", data=np.array([1, 1], np.int32))
        m.create_dataset("value", data=np.array([1.0, 1.0]))
    elif case == "region":
        g = f["damping/rayleigh/000000"]
        e = g["elements"][()]
        del g["elements"]
        g.create_dataset("elements", data=np.concatenate([e, np.array([88888], np.int32)]))
    else:
        for name in f["patterns"]:
            if "dof" in f["patterns"][name].attrs:
                f["patterns"][name].attrs["dof"] = np.int32(5)
EOF
  out=$(cd "$dir" && OMP_NUM_THREADS=1 "$mpiexec" -n "$np" "$femorax" run "$case.femorax.h5" --quiet --distributed 2>&1)
  code=$?
  case $case in
    mass) want="node 99999 does not exist" ;;
    region) want="element 88888 does not exist" ;;
    dof) want="dof 5 is out of range" ;;
  esac
  if [ "$code" -ne 4 ] || ! grep -q "$want" <<< "$out"; then
    echo "$case: exit $code, expected 4 and \"$want\":"
    echo "$out" | grep -vE "OpenMP|OMP_|For best|For unit" | head -8
    status=1
  else
    echo "$case: refused (exit 4): $(grep -m1 "$want" <<< "$out")"
  fi
done
exit $status
