"""Every test of the waves runs with each program that is built: CPU, and GPU where there is one."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests" / "reference")]


def devices():
    import femora_waves

    found = []
    for d in ("cpu", "gpu"):
        try:
            femora_waves.find_program(d)
        except FileNotFoundError:
            continue
        if d == "gpu" and not (shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0):
            continue
        found.append(d)
    return found


@pytest.fixture(params=devices())
def simulate(request, tmp_path):
    """femora_waves.simulate on one device, quietly, writing into the test's folder."""
    import femora_waves

    count = [0]

    def run(*args, **options):
        count[0] += 1
        threads = int(os.environ.get("FW_TEST_THREADS", 16))
        return femora_waves.simulate(*args, output=tmp_path / f"{count[0]}.h5", device=request.param, threads=threads, verbose=False, **options)

    run.device = request.param
    return run
