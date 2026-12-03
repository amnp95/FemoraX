#!/usr/bin/env python3
"""Compare two FemoraX model files (schema v0) entry by entry.

    .venv/bin/python schema/v0/compare_models.py A.femorax.h5 B.femorax.h5 [--rtol 1e-12] [--atol 0]
        [--ignore generator --ignore model_name ...] [--group interfaces ...] [--max 50]

For Femora's direct export (docs/design.md, "Stages, Femora's export and multi-GPU"): the file
Femora writes itself and the file the Tcl converter makes from Femora's Tcl must describe the
same model. Every group, attribute and dataset of one file must be in the other with the same
type class (integer, float, string) and shape, strings equal, integers equal, floats within
rtol x the dataset's largest magnitude + atol. Attributes named by --ignore are skipped
anywhere (by default `generator`, which names the writer). With --group only the named groups
are compared (each must exist in both files), the rest of the files ignored.

Groups are compared by name, so the two writers must name element groups, materials and process
steps alike (the schema's indices are `%06d`). Exit 0 when the files agree, 1 when they differ
(each difference printed, the first --max of them), 2 on bad input.
"""

from __future__ import annotations

import argparse
import sys

import h5py
import numpy as np


def kind(x) -> str:
    """The type class of a value: str, int, float or other."""
    if isinstance(x, (str, bytes)):
        return "str"
    dt = getattr(x, "dtype", None)
    if dt is None:
        return type(x).__name__
    if dt.kind in ("S", "U", "O"):
        return "str"
    if dt.kind in ("i", "u", "b"):
        return "int"
    if dt.kind == "f":
        return "float"
    return dt.kind


def text(x):
    if isinstance(x, bytes):
        return x.decode()
    if isinstance(x, np.ndarray) and x.dtype.kind in ("S", "O"):
        return [v.decode() if isinstance(v, bytes) else str(v) for v in x.ravel()]
    return x if isinstance(x, str) else str(x)


class Comparison:
    def __init__(self, rtol: float, atol: float, ignore: set[str], limit: int):
        self.rtol, self.atol, self.ignore, self.limit = rtol, atol, ignore, limit
        self.differences = 0

    def report(self, where: str, what: str) -> None:
        self.differences += 1
        if self.differences <= self.limit:
            print(f"{where}: {what}")

    def values(self, where: str, a, b) -> None:
        ka, kb = kind(a), kind(b)
        if ka != kb:
            self.report(where, f"type {ka} against {kb}")
            return
        if ka == "str":
            if text(a) != text(b):
                self.report(where, f"{text(a)!r} against {text(b)!r}")
            return
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape:
            self.report(where, f"shape {a.shape} against {b.shape}")
            return
        if a.size == 0:
            return
        if ka == "int":
            bad = np.flatnonzero(a.ravel() != b.ravel())
            if bad.size:
                i = bad[0]
                self.report(where, f"{bad.size} of {a.size} integers differ (first at {i}: {a.ravel()[i]} "
                                   f"against {b.ravel()[i]})")
            return
        scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
        diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
        bound = self.rtol * scale + self.atol
        if not np.all(np.isfinite(a) == np.isfinite(b)) or float(np.nanmax(diff)) > bound:
            i = int(np.nanargmax(diff))
            self.report(where, f"largest difference {float(diff.ravel()[i]):.3e} at {i} ({a.ravel()[i]!r} "
                               f"against {b.ravel()[i]!r}), allowed {bound:.3e}")

    def groups(self, path: str, a: h5py.Group, b: h5py.Group) -> None:
        for name in sorted(set(a.attrs) | set(b.attrs)):
            if name in self.ignore:
                continue
            where = f"{path or '/'} attribute {name}"
            if name not in a.attrs or name not in b.attrs:
                self.report(where, "only in " + ("the first" if name in a.attrs else "the second") + " file")
                continue
            self.values(where, a.attrs[name], b.attrs[name])
        for name in sorted(set(a) | set(b)):
            where = f"{path}/{name}"
            if name not in a or name not in b:
                self.report(where, "only in " + ("the first" if name in a else "the second") + " file")
                continue
            x, y = a[name], b[name]
            if isinstance(x, h5py.Group) != isinstance(y, h5py.Group):
                self.report(where, "a group in one file, a dataset in the other")
            elif isinstance(x, h5py.Group):
                self.groups(where, x, y)
            else:
                self.values(where, x[()], y[()])


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--rtol", type=float, default=1e-12)
    p.add_argument("--atol", type=float, default=0.0)
    p.add_argument("--ignore", action="append", default=None, help="an attribute name to skip (repeatable)")
    p.add_argument("--group", action="append", default=None,
                   help="compare only this group, a path such as interfaces/piles (repeatable)")
    p.add_argument("--max", type=int, default=50, help="the differences printed")
    args = p.parse_args(argv)
    ignore = set(args.ignore) if args.ignore is not None else {"generator"}
    try:
        fa, fb = h5py.File(args.a, "r"), h5py.File(args.b, "r")
    except OSError as e:
        print(f"compare_models: {e}", file=sys.stderr)
        return 2
    c = Comparison(args.rtol, args.atol, ignore, args.max)
    with fa, fb:
        if args.group is None:
            c.groups("", fa, fb)
        for path in args.group or []:
            path = "/" + path.strip("/")
            if path not in fa or path not in fb:
                c.report(path, "missing in " + ("the second" if path in fa else "the first") + " file")
            else:
                c.groups(path, fa[path], fb[path])
    if c.differences:
        print(f"{c.differences} differences")
        return 1
    print("the files agree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
