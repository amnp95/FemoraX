#!/usr/bin/env bash
# The CUDA compiler for the GPU wheels (docs/design.md, "GPU wheels"), from NVIDIA's
# redistributable archives (no installer, no root):
#
#   scripts/cuda_toolkit.sh <prefix>
#
# Linux x86-64 and aarch64 (NVIDIA's "sbsa"): nvcc, its front end and NVVM, the CUDA runtime
# (static), the C++ headers (CCCL) and cuobjdump, checked against the SHA-256 sums NVIDIA
# publishes, merged into <prefix> (bin/, include/, lib64/, nvvm/). Done when <prefix>/bin/nvcc
# exists. Windows uses NVIDIA's installer instead (.github/workflows/gpu-wheels.yml), as the
# windows-cuda preset was tested with (docs/dependencies.md).
set -euo pipefail
VERSION=13.1.2
P=$(mkdir -p "${1:?usage: cuda_toolkit.sh <prefix>}" && cd "$1" && pwd)
[ -x "$P/bin/nvcc" ] && { echo "CUDA $VERSION present: $P"; exit 0; }
case "$(uname -m)" in
  x86_64) PLAT=linux-x86_64 ;;
  aarch64) PLAT=linux-sbsa ;;
  *) echo "cuda_toolkit.sh: no CUDA for $(uname -m)" >&2; exit 1 ;;
esac
URL=https://developer.download.nvidia.com/compute/cuda/redist
PY=python3
[ -x /opt/python/cp312-cp312/bin/python ] && PY=/opt/python/cp312-cp312/bin/python
mkdir -p "$P/src"
curl -sSLf -o "$P/src/redistrib.json" "$URL/redistrib_$VERSION.json"
for c in cuda_nvcc cuda_crt libnvvm cuda_cudart cuda_cccl cuda_cuobjdump; do
  read -r rel sha < <("$PY" -I -c 'import json,sys; d=json.load(open(sys.argv[1]))[sys.argv[2]][sys.argv[3]]; print(d["relative_path"], d["sha256"])' \
    "$P/src/redistrib.json" "$c" "$PLAT")
  f="$P/src/$(basename "$rel")"
  [ -f "$f" ] || curl -sSLf -o "$f" "$URL/$rel"
  [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sha" ] || { echo "checksum mismatch: $f" >&2; exit 1; }
  tar xJf "$f" -C "$P/src"
  d="$P/src/$(basename "$rel" .tar.xz)"
  cp -a "$d"/. "$P"/
  rm -rf "$d"
done
# The static runtime's archives are in lib/ in the archives; CMake and nvcc look in lib64/ too.
[ -d "$P/lib64" ] || ln -s lib "$P/lib64"
"$P/bin/nvcc" --version | tail -2
