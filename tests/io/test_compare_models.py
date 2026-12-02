#!/usr/bin/env python3
"""The model-file comparison tool (schema/v0/compare_models.py) on the schema's examples.

    python tests/io/test_compare_models.py <work dir>

Each example agrees with itself; a float changed by more than the tolerance, an integer changed, a
string changed, an attribute or a group missing, each is a difference; a float changed within the
tolerance and the ignored `generator` attribute are not.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "schema/v0"))
import compare_models  # noqa: E402


def check(name: str, got: int, want: int) -> int:
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {name}: exit {got}, expected {want}")
    return 0 if ok else 1


def main() -> int:
    work = Path(sys.argv[1])
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    subprocess.run([sys.executable, str(ROOT / "schema/v0/make_example.py"), str(work)], check=True,
                   stdout=subprocess.DEVNULL)
    examples = sorted(work.glob("*.h5"))
    if not examples:
        print("FAIL no examples written")
        return 1
    failures = 0
    for f in examples:
        failures += check(f"{f.name} against itself", compare_models.main([str(f), str(f)]), 0)
    base = examples[0]

    def variant(tag: str, change) -> Path:
        out = work / f"variant_{tag}.h5"
        shutil.copy2(base, out)
        with h5py.File(out, "r+") as h:
            change(h)
        return out

    def first_dataset(h, kind_char):
        found = []

        def visit(name, obj):
            if not found and isinstance(obj, h5py.Dataset) and obj.dtype.kind == kind_char and obj.size > 0:
                found.append(name)

        h.visititems(visit)
        return found[0]

    def nudge(h, factor):
        d = h[first_dataset(h, "f")]
        x = d[()].copy()
        x.ravel()[0] = x.ravel()[0] * factor if x.ravel()[0] != 0 else factor - 1.0
        d[...] = x

    def bump_int(h):
        d = h[first_dataset(h, "i")]
        x = d[()].copy()
        x.ravel()[0] += 1
        d[...] = x

    failures += check("a float within the tolerance",
                      compare_models.main([str(base), str(variant("float_small", lambda h: nudge(h, 1 + 1e-15)))]), 0)
    failures += check("a float beyond the tolerance",
                      compare_models.main([str(base), str(variant("float_big", lambda h: nudge(h, 1 + 1e-6)))]), 1)
    failures += check("an integer", compare_models.main([str(base), str(variant("int", bump_int))]), 1)

    def set_generator(h):
        h.attrs["generator"] = "another writer"

    failures += check("the generator (ignored)", compare_models.main([str(base), str(variant("gen", set_generator))]), 0)

    def set_name(h):
        h.attrs["model_name"] = "another model"

    failures += check("a string attribute", compare_models.main([str(base), str(variant("name", set_name))]), 1)

    def drop_group(h):
        del h[sorted(k for k in h.keys() if isinstance(h[k], h5py.Group))[0]]

    failures += check("a missing group", compare_models.main([str(base), str(variant("group", drop_group))]), 1)
    failures += check("a missing file", compare_models.main([str(base), str(work / "none.h5")]), 2)
    print("every check passed" if failures == 0 else f"{failures} checks failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
