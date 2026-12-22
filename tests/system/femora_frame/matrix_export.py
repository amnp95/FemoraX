#!/usr/bin/env python3
"""Export one case of the validation matrix: Femora's own example script
(../Femora/examples/buildings/steel_concentrically_braced_frame_3d.py) with a few settings
replaced, run from the current directory (the example writes below it; nothing is written into
the Femora clone).

    matrix_export.py <example.py> <final time> [old=>new ...]

Every replacement must match the example's text exactly once: a case that no longer changes the
script as intended stops here, not with a comparison of two equal default models.
Prints the path of the exported model.tcl.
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


def main() -> None:
    example = Path(sys.argv[1]).resolve()
    text = example_text(example)
    edits = [("final_time = 42.01", f"final_time = {sys.argv[2]}")]
    # "\n" in a replacement is a line break (a case may add a few lines of Python).
    edits += [tuple(a.replace("\\n", "\n").split("=>", 1)) for a in sys.argv[3:]]
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f"matrix_export: {old!r} appears {text.count(old)} times in {example.name}")
        text = text.replace(old, new)
    exec(compile(text, str(example), "exec"), {"__file__": str(example), "__name__": "__main__"})


if __name__ == "__main__":
    main()
