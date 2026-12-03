#!/usr/bin/env python3
"""Compare the VTKHDF output of two FemoraX runs of the same model.

    compare_runs.py <model A.femorax.h5> <model B.femorax.h5> [--tol T]

Each model's first VTKHDF recorder gives its output file (``$pid`` is 0; a relative path is
relative to the model file's folder). Node data are matched by node tag, so a run that records
fewer nodes (a recorder restricted to a region) is compared on its own nodes; cell data must
have the same shape. Every field must agree within T times its largest magnitude.
Exit 0 when the runs agree, 1 otherwise.
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np


def output(model: Path) -> Path:
    with h5py.File(model, "r") as f:
        for name in f.get("recorders", {}):
            rec = f["recorders"][name]
            if rec.attrs["type"] == "VTKHDF":
                path = Path(rec.attrs["file"].replace("$pid", "0"))
                return path if path.is_absolute() else model.parent / path
    raise SystemExit(f"compare_runs: {model} has no VTKHDF recorder")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--tol", type=float, default=0.0)
    args = ap.parse_args()
    a = h5py.File(output(args.a), "r")["VTKHDF"]
    b = h5py.File(output(args.b), "r")["VTKHDF"]
    status = 0
    ta, tb = a["PointData/nodeTags"][()], b["PointData/nodeTags"][()]
    missing = sorted(set(ta) - set(tb))
    if missing:
        print(f"nodes recorded only in the first run: {missing[:10]}")
        return 1
    columns = np.array([int(np.flatnonzero(tb == t)[0]) for t in ta])
    for field in sorted(a["PointData"]):
        if field == "nodeTags":
            continue
        x = a["PointData"][field][()].reshape(-1, len(ta), 3)
        y = b["PointData"][field][()].reshape(-1, len(tb), 3)[:, columns, :]
        status |= report(f"PointData/{field}", x, y, args.tol)
    for field in sorted(a.get("CellData", {})):
        x, y = a["CellData"][field][()], b["CellData"][field][()]
        if x.shape != y.shape:
            print(f"CellData/{field}: shapes {x.shape} and {y.shape}")
            status = 1
            continue
        status |= report(f"CellData/{field}", x, y, args.tol)
    print("the runs agree" if status == 0 else "the runs differ")
    return status


def report(name: str, x: np.ndarray, y: np.ndarray, tol: float) -> int:
    if x.shape != y.shape:
        print(f"{name}: shapes {x.shape} and {y.shape}")
        return 1
    peak = float(np.abs(y).max()) if y.size else 0.0
    diff = float(np.abs(x - y).max()) if y.size else 0.0
    bad = diff > tol * peak
    print(f"{name}: {x.shape[0]} records, largest difference {diff / peak if peak else diff:.2e} of the peak"
          f" {peak:.4e}{'  FAIL' if bad else ''}")
    return int(bad)


if __name__ == "__main__":
    sys.exit(main())
