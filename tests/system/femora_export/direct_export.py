#!/usr/bin/env python3
"""Run a Femora example in a work folder and export its model both ways.

    direct_export.py <example.py> <work dir> [old=>new ...]

The example runs with the replacements applied (each must match its text exactly once) and
with the work folder as the current directory, so everything it writes goes there; it
exports its Tcl model itself. Then Femora's direct export (``model.export``) writes
``direct.femorax.h5`` beside that Tcl file. Prints the Tcl file's path.

Exit 77 (skipped) when the femora package has no direct export (``Model.export``).
"""
import os
import subprocess
import sys
from pathlib import Path


def example_text(example: Path) -> str:
    """The example's text: at Femora's commit FEMORA_EXAMPLES_COMMIT when it is set (read with git show from
    the clone, so nothing is copied), else as it is on disk."""
    commit = os.environ.get("FEMORA_EXAMPLES_COMMIT")
    if not commit:
        return example.read_text(encoding="utf-8")
    root = subprocess.run(["git", "-C", str(example.parent), "rev-parse", "--show-toplevel"], check=True,
                          capture_output=True, text=True).stdout.strip()
    rel = example.relative_to(Path(root).resolve()).as_posix()
    return subprocess.run(["git", "-C", root, "show", f"{commit}:{rel}"], check=True, capture_output=True,
                          text=True).stdout


def main() -> int:
    from femora.core.model import Model

    if not hasattr(Model, "export"):
        print("femora has no Model.export: the direct export is not tested", file=sys.stderr)
        return 77
    example = Path(sys.argv[1]).resolve()
    work = Path(sys.argv[2]).resolve()
    text = example_text(example)
    for arg in sys.argv[3:]:
        old, new = arg.replace("\\n", "\n").split("=>", 1)
        if text.count(old) != 1:
            raise SystemExit(f"direct_export: {old!r} appears {text.count(old)} times in {example.name}")
        text = text.replace(old, new)
    work.mkdir(parents=True, exist_ok=True)
    os.chdir(work)
    namespace = {"__file__": str(example), "__name__": "__main__"}
    # The examples print summaries and progress bars; an error still shows its traceback.
    streams = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = open(os.devnull, "w")
    try:
        exec(compile(text, str(example), "exec"), namespace)
    finally:
        sys.stdout.close()
        sys.stdout, sys.stderr = streams
    tcl = sorted(work.rglob("*.tcl"))
    if len(tcl) != 1:
        raise SystemExit(f"direct_export: expected one Tcl file below {work}, found {len(tcl)}")
    namespace["model"].export(str(tcl[0].parent / "direct.femorax.h5"))
    print(tcl[0])
    return 0


if __name__ == "__main__":
    sys.exit(main())
