#!/usr/bin/env bash
# A distributed run checks the references the reader checks in a whole model (docs/design.md, "Scale-out: each process
# its part"): a box of benchmarks/scaling/make_box.py with one bad reference at a time, a nodal mass on a node that does
# not exist, a damping region naming an element that does not exist, a uniform excitation in a DOF no node has, a beam
# whose transformation's vecxz lies along it (read_model's check of the beams, made on each piece), an embedded node whose host
# does not exist, a pile interface that lists a beam among its bricks; run by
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
for case in mass region dof beam host bricks; do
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
    elif case == "host":
        g = f.require_group("constraints/mp").create_group("embedded_node")
        for k, v in (("node", [7]), ("host", [77777]), ("rot", [0])):
            g.create_dataset(k, data=np.array(v, np.int32))
    elif case in ("beam", "bricks"):
        n = f["nodes"]
        top = float(n["coords"][()][:, 2].max())
        tags = np.concatenate([n["tags"][()], np.array([90001, 90002], n["tags"].dtype)])
        coords = np.concatenate([n["coords"][()], np.array([[1.0, 1.0, top + 1.0], [1.0, 1.0, top + 2.0]])])
        ndf = np.concatenate([n["ndf"][()], np.array([6, 6], n["ndf"].dtype)])
        for k, v in (("tags", tags), ("coords", coords), ("ndf", ndf)):
            del n[k]
            n.create_dataset(k, data=v)
        sg = f.require_group("sections").create_group("1")
        sg.attrs["type"] = "Elastic"
        for k, v in {"E": 2.0e8, "A": 0.01, "Iz": 1e-4, "Iy": 1e-4, "G": 8e7, "J": 2e-4}.items():
            sg.attrs[k] = np.float64(v)
        tg = f.require_group("transformations").create_group("1")
        tg.attrs["type"] = "Linear"
        tg.attrs["vecxz"] = np.array([0.0, 0.0, 1.0] if case == "beam" else [1.0, 0.0, 0.0])
        if case == "bricks":  # brick 1 and the beam itself
            p = f.require_group("interfaces/piles").create_group("000000")
            p.attrs["radius"] = np.float64(0.3)
            p.create_dataset("elements", data=np.array([90001], np.int32))
            p.create_dataset("bricks", data=np.array([1, 90001], np.int32))
        g = f["elements"].create_group("beam")
        g.attrs["type"] = "dispBeamColumn"
        g.attrs["section"] = np.int32(1)
        g.attrs["transformation"] = np.int32(1)
        g.attrs["integration_points"] = np.int32(3)
        g.attrs["density"] = np.float64(7.8)
        g.create_dataset("tags", data=np.array([90001], np.int32))
        g.create_dataset("connectivity", data=np.array([[90001, 90002]], np.int32))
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
    host) want="element 77777 does not exist" ;;
    bricks) want="element 90001 is not a stdBrick or SSPbrick element" ;;
    beam) want="element 90001 runs along (0, 0, 1) and the vecxz (0, 0, 1) of transformation 1 is parallel to it" ;;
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
