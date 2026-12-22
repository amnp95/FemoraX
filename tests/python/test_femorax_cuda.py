"""The femorax_cuda package's choice of a GPU program (python/femorax_cuda; docs/design.md, "GPU wheels").

    python tests/python/test_femorax_cuda.py

The package is copied into a temporary directory with fake programs and a programs.json like the
wheels' (scripts/pack_cuda_wheel.py), and the driver is a fake nvidia-smi on the PATH (POSIX only;
the rules themselves are tested everywhere). Standard library only.
"""

import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[2] / "python" / "femorax_cuda"
LINUX_X86 = [("7.5", False), ("8.0", False), ("9.0", False), ("10.0", True), ("12.0", False)]
WINDOWS = [("7.5", False), ("8.0", False), ("12.0", True)]


def install(root: Path, programs: list) -> object:
    """Copy the package to root with fake programs; import it fresh."""
    pkg = root / "femorax_cuda"
    shutil.copytree(SOURCE, pkg, ignore=shutil.ignore_patterns("__pycache__"))
    name = "femorax.exe" if sys.platform == "win32" else "femorax"
    entries = []
    for cap, ptx in programs:
        d = f"sm_{cap.replace('.', '')}"
        (pkg / "bin" / d).mkdir(parents=True)
        (pkg / "bin" / d / name).write_text("fake")
        entries.append({"capability": cap, "directory": d, "ptx": ptx})
    (pkg / "programs.json").write_text(json.dumps(
        {"version": "0.0.0", "cuda": "13.1.2", "minimum_driver": 580, "programs": entries}))
    sys.path.insert(0, str(root))
    for m in [m for m in sys.modules if m == "femorax_cuda" or m.startswith("femorax_cuda.")]:
        del sys.modules[m]
    module = importlib.import_module("femorax_cuda")
    sys.path.remove(str(root))
    return module


class Rules(unittest.TestCase):
    def choose(self, programs, capability, driver="580.82.07"):
        with tempfile.TemporaryDirectory() as tmp:
            fc = install(Path(tmp), programs)
            choice = fc.select(fc.Card("card", capability, driver))
            built = choice.built_for
            return (f"{built[0]}.{built[1]}" if built else None), choice.ptx, choice.reason

    def test_same_generation(self):
        self.assertEqual(self.choose(LINUX_X86, (7, 5))[:2], ("7.5", False))
        self.assertEqual(self.choose(LINUX_X86, (8, 0))[:2], ("8.0", False))
        self.assertEqual(self.choose(LINUX_X86, (8, 6))[:2], ("8.0", False))  # RTX 30
        self.assertEqual(self.choose(LINUX_X86, (8, 9))[:2], ("8.0", False))  # L4, RTX 40
        self.assertEqual(self.choose(LINUX_X86, (9, 0))[:2], ("9.0", False))
        self.assertEqual(self.choose(LINUX_X86, (10, 3))[:2], ("10.0", False))  # B300
        self.assertEqual(self.choose(LINUX_X86, (12, 1))[:2], ("12.0", False))  # DGX Spark

    def test_newer_cards_take_the_ptx(self):
        self.assertEqual(self.choose(LINUX_X86, (11, 0))[:2], ("10.0", True))  # Jetson Thor
        self.assertEqual(self.choose(LINUX_X86, (13, 0))[:2], ("10.0", True))  # a later generation
        self.assertEqual(self.choose(WINDOWS, (13, 0))[:2], ("12.0", True))

    def test_no_program(self):
        built, _, reason = self.choose(LINUX_X86, (7, 0))  # V100: dropped by CUDA 13
        self.assertIsNone(built)
        self.assertIn("compute capability 7.0", reason)
        self.assertIn("7.5, 8.0, 9.0, 10.0, 12.0", reason)
        built, _, _ = self.choose(WINDOWS, (9, 0))  # no 9.0 program, and the PTX is 12.0
        self.assertIsNone(built)

    def test_old_driver(self):
        built, _, reason = self.choose(LINUX_X86, (8, 0), driver="575.57.08")
        self.assertIsNone(built)
        self.assertIn("575.57.08", reason)
        self.assertIn("580", reason)

    def test_program_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            fc = install(Path(tmp), LINUX_X86)
            choice = fc.select(fc.Card("NVIDIA L4", (8, 9), "580.82.07"))
            self.assertTrue(Path(choice.program).is_file())
            self.assertEqual(Path(choice.program).parent.name, "sm_80")
            self.assertEqual(choice.describe(), "NVIDIA L4 (compute capability 8.9): the program for 8.0")
            ptx = fc.select(fc.Card("future", (13, 0), "600.1"))
            self.assertIn("first start", ptx.describe())


@unittest.skipIf(sys.platform == "win32", "the fake nvidia-smi is a shell script")
class Driver(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fc = install(self.root / "pkg", LINUX_X86)
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.env = {k: os.environ.get(k) for k in ("PATH", "CUDA_VISIBLE_DEVICES")}
        os.environ["PATH"] = str(self.bin)
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)

    def tearDown(self):
        for k, v in self.env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def smi(self, text, status=0):
        f = self.bin / "nvidia-smi"
        f.write_text(f"#!/bin/sh\n/bin/cat <<'END'\n{text}\nEND\nexit {status}\n")
        f.chmod(0o755)

    def test_no_driver(self):
        card, reason = self.fc.card()
        self.assertIsNone(card)
        self.assertIn("nvidia-smi", reason)
        self.assertIsNone(self.fc.select().program)

    def test_first_card_and_visible_devices(self):
        self.smi("0, GPU-aaaa, NVIDIA A100-SXM4-40GB, 8.0, 580.82.07\n"
                 "1, GPU-bbbb, NVIDIA H100 80GB HBM3, 9.0, 580.82.07")
        self.assertEqual(self.fc.card()[0].capability, (8, 0))
        os.environ["CUDA_VISIBLE_DEVICES"] = "1"
        self.assertEqual(self.fc.card()[0].name, "NVIDIA H100 80GB HBM3")
        self.assertEqual(Path(self.fc.select().program).parent.name, "sm_90")
        os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-bb"
        self.assertEqual(self.fc.card()[0].capability, (9, 0))
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        card, reason = self.fc.card()
        self.assertIsNone(card)
        self.assertIn("CUDA_VISIBLE_DEVICES", reason)

    def test_driver_failure(self):
        self.smi("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.", status=9)
        card, reason = self.fc.card()
        self.assertIsNone(card)
        self.assertIn("couldn't communicate", reason)


if __name__ == "__main__":
    unittest.main()
