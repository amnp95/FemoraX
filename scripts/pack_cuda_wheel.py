#!/usr/bin/env python3
"""Pack GPU programs into the femorax-cuda wheel of one platform (docs/design.md, "GPU wheels").

    python scripts/pack_cuda_wheel.py --version 0.3.0 --platform linux-x86_64 --out dist \\
        work-sm75/program work-sm80/program ...

Each program directory is what scripts/build_cuda_program.sh leaves: the program, the files it
needs beside it, and program.json (its compute capability and whether it holds PTX). The wheel
holds the ``femorax_cuda`` package (python/femorax_cuda), each program in ``bin/sm_<XY>/``, and
``programs.json``, which the package reads to choose a program for the card. The wheel is
``py3-none-<platform>``: the programs do not depend on Python's version. Only the standard
library is used, so it runs anywhere.
"""

import argparse
import base64
import hashlib
import json
from pathlib import Path
import stat
import sys
import zipfile

ROOT = Path(__file__).resolve().parent.parent
TAGS = {"linux-x86_64": "manylinux_2_28_x86_64", "linux-aarch64": "manylinux_2_28_aarch64",
        "windows-x86_64": "win_amd64"}
CUDA = "13.1.2"
MINIMUM_DRIVER = 580  # CUDA 13's: programs built with 13.x run on drivers 580 and newer
DATE = (1980, 1, 1, 0, 0, 0)  # fixed, so the same programs give the same wheel


def digest(data: bytes) -> str:
    """The RECORD form of a SHA-256 sum."""
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


def main() -> int:
    """Pack the wheel; return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True)
    parser.add_argument("--platform", required=True, choices=sorted(TAGS))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("programs", nargs="+", type=Path)
    args = parser.parse_args()

    windows = args.platform.startswith("windows")
    exe = "femorax.exe" if windows else "femorax"
    programs = []
    for d in args.programs:
        info = json.loads((d / "program.json").read_text())
        if not (d / exe).is_file():
            sys.exit(f"pack_cuda_wheel.py: no {exe} in {d}")
        major, minor = info["capability"].split(".")
        programs.append({"capability": info["capability"], "directory": f"sm_{major}{minor}",
                         "ptx": bool(info["ptx"]), "path": d})
    programs.sort(key=lambda p: tuple(int(x) for x in p["capability"].split(".")))
    if len({p["capability"] for p in programs}) != len(programs):
        sys.exit("pack_cuda_wheel.py: two programs for the same compute capability")

    name = "femorax_cuda"
    dist = f"{name}-{args.version}.dist-info"
    tag = f"py3-none-{TAGS[args.platform]}"
    args.out.mkdir(parents=True, exist_ok=True)
    wheel = args.out / f"{name}-{args.version}-{tag}.whl"
    record = []

    with zipfile.ZipFile(wheel, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        def add(arcname: str, data: bytes, executable: bool = False) -> None:
            entry = zipfile.ZipInfo(arcname, DATE)
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = (stat.S_IFREG | (0o755 if executable else 0o644)) << 16
            z.writestr(entry, data)
            record.append(f"{arcname},{digest(data)},{len(data)}")

        for f in sorted((ROOT / "python" / name).glob("*.py")):
            add(f"{name}/{f.name}", f.read_bytes())
        manifest = {"version": args.version, "cuda": CUDA, "minimum_driver": MINIMUM_DRIVER,
                    "programs": [{k: p[k] for k in ("capability", "directory", "ptx")} for p in programs]}
        add(f"{name}/programs.json", (json.dumps(manifest, indent=2) + "\n").encode())
        for p in programs:
            for f in sorted(p["path"].iterdir()):
                if f.name == "program.json" or not f.is_file():
                    continue
                add(f"{name}/bin/{p['directory']}/{f.name}", f.read_bytes(), executable=f.name == exe)

        readme = (ROOT / "python" / "README-cuda.md").read_text()
        built = ", ".join(p["capability"] + (" (+ PTX)" if p["ptx"] else "") for p in programs)
        metadata = (
            "Metadata-Version: 2.4\n"
            "Name: femorax-cuda\n"
            f"Version: {args.version}\n"
            "Summary: FemoraX's GPU programs for NVIDIA cards (compute capability "
            f"{built}; CUDA {CUDA}, NVIDIA driver {MINIMUM_DRIVER} or newer)\n"
            "Author: The FemoraX Authors\n"
            "License-Expression: LicenseRef-FemoraX\n"
            "License-File: COPYRIGHT\n"
            "Project-URL: Femora, https://github.com/GeotechUW/Femora\n"
            "Requires-Python: >=3.9\n"
            "Classifier: Environment :: GPU :: NVIDIA CUDA :: 13\n"
            "Classifier: Programming Language :: C++\n"
            "Classifier: Topic :: Scientific/Engineering\n"
            "Description-Content-Type: text/markdown\n\n" + readme)
        add(f"{dist}/METADATA", metadata.encode())
        add(f"{dist}/WHEEL", (f"Wheel-Version: 1.0\nGenerator: FemoraX scripts/pack_cuda_wheel.py\n"
                              f"Root-Is-Purelib: false\nTag: {tag}\n").encode())
        add(f"{dist}/entry_points.txt", b"[console_scripts]\nfemorax-cuda = femorax_cuda._launcher:main\n")
        add(f"{dist}/licenses/COPYRIGHT", (ROOT / "COPYRIGHT").read_bytes())
        entry = zipfile.ZipInfo(f"{dist}/RECORD", DATE)
        entry.compress_type = zipfile.ZIP_DEFLATED
        entry.external_attr = (stat.S_IFREG | 0o644) << 16
        z.writestr(entry, "\n".join(record + [f"{dist}/RECORD,,"]) + "\n")

    print(f"{wheel.name}: {wheel.stat().st_size / 1e6:.1f} MB, programs {built}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
