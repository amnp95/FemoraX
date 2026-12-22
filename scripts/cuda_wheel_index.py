#!/usr/bin/env python3
"""Write the pip index of the GPU wheels (docs/design.md, "GPU wheels"), served at https://femora.io/whl/.

    python scripts/cuda_wheel_index.py --out ../Femora/website/public/whl v0.3.0 [v0.4.0 ...]

pip and uv find femorax-cuda there with ``--extra-index-url https://femora.io/whl/``. The pages
follow the simple repository API (PEP 503): ``<out>/index.html`` names the project and
``<out>/femorax-cuda/index.html`` links every wheel of the given releases, with its SHA-256 sum (read
from the release's SHA256SUMS, which .github/workflows/gpu-wheels.yml attaches), so pip checks each
download. The wheels stay on FemoraX's GitHub releases; the pages only point at them. Standard library
only.
"""

import argparse
import html
from pathlib import Path
import sys
import urllib.request

REPOSITORY = "https://github.com/amnp95/FemoraX"


def sums(tag: str) -> list[tuple[str, str]]:
    """The (file, SHA-256) pairs of a release's GPU wheels."""
    url = f"{REPOSITORY}/releases/download/{tag}/SHA256SUMS"
    with urllib.request.urlopen(url, timeout=60) as response:
        text = response.read().decode()
    out = []
    for line in text.splitlines():
        if line.strip():
            digest, name = line.split()
            if not name.endswith(".whl") or len(digest) != 64:
                sys.exit(f"cuda_wheel_index.py: unexpected line in {url}: {line}")
            out.append((name.lstrip("*"), digest))
    if not out:
        sys.exit(f"cuda_wheel_index.py: no wheels in {url}")
    return out


def main() -> int:
    """Write the pages; return the exit status."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("tags", nargs="+", help="release tags whose wheels the index lists")
    args = parser.parse_args()

    links = []
    for tag in args.tags:
        for name, digest in sums(tag):
            url = f"{REPOSITORY}/releases/download/{tag}/{name}#sha256={digest}"
            links.append(f'    <a href="{html.escape(url)}" data-requires-python="&gt;=3.9">'
                         f"{html.escape(name)}</a><br>")
    head = '<!DOCTYPE html>\n<html>\n  <head>\n    <meta name="pypi:repository-version" content="1.0">\n'
    project = args.out / "femorax-cuda"
    project.mkdir(parents=True, exist_ok=True)
    (args.out / "index.html").write_text(
        head + "    <title>Femora's GPU wheels</title>\n  </head>\n  <body>\n"
        '    <a href="femorax-cuda/">femorax-cuda</a>\n  </body>\n</html>\n')
    (project / "index.html").write_text(
        head + "    <title>Links for femorax-cuda</title>\n  </head>\n  <body>\n"
        "    <h1>Links for femorax-cuda</h1>\n" + "\n".join(links) + "\n  </body>\n</html>\n")
    print(f"{len(links)} wheels in {project / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
