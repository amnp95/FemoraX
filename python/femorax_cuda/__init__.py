"""FemoraX's GPU programs for NVIDIA cards, and the choice of the one that runs.

A GPU program runs on the generation it was built for and on newer cards of the same
generation (a program for compute capability 8.0 runs on 8.6 and 8.9). The wheel holds one
program per generation (docs/design.md, "GPU wheels"); one of them also holds the kernels' PTX,
which the NVIDIA driver compiles for cards newer than every program, on their first start.
:func:`select` asks the driver (``nvidia-smi``) for the card and its compute capability and
returns the program that runs there, or why none does; Femora calls it when a model runs.

Example:
    >>> import femorax_cuda
    >>> choice = femorax_cuda.select()  # doctest: +SKIP
    >>> choice.program  # doctest: +SKIP
    '.../site-packages/femorax_cuda/bin/sm_80/femorax'
    >>> choice.describe()  # doctest: +SKIP
    'NVIDIA L4 (compute capability 8.9): the program for 8.0'
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _distribution_version
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Optional

try:
    __version__ = _distribution_version("femorax-cuda")
except PackageNotFoundError:  # imported from a source tree
    __version__ = "unknown"

__all__ = ["Card", "Selection", "card", "executable", "programs", "select", "__version__"]

_HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Card:
    """An NVIDIA card as the driver reports it.

    Attributes:
        name: The card's name (for example ``"NVIDIA L4"``).
        capability: Its compute capability as (major, minor), for example (8, 9).
        driver: The driver's version (for example ``"580.82.07"``).
    """

    name: str
    capability: tuple[int, int]
    driver: str


@dataclass(frozen=True)
class Selection:
    """The program chosen for a card, or why there is none.

    Attributes:
        program: The absolute path of the program to run, or None when no program runs here.
        card: The card, or None when no NVIDIA card was found.
        built_for: The compute capability the chosen program was built for, or None.
        ptx: True when the program reaches the card through its PTX (compiled by the driver on
            the first start, which can take several minutes) rather than its machine code.
        reason: Why no program runs here, or None when one does.
    """

    program: Optional[str]
    card: Optional[Card]
    built_for: Optional[tuple[int, int]] = None
    ptx: bool = False
    reason: Optional[str] = None

    def describe(self) -> str:
        """Return one line on the choice, for a run's output.

        Returns:
            The card and the program chosen for it, or the reason no program runs.
        """
        if self.program is None:
            return str(self.reason)
        assert self.card is not None and self.built_for is not None
        text = (f"{self.card.name} (compute capability {_text(self.card.capability)}): "
                f"the program for {_text(self.built_for)}")
        if self.ptx:
            text += ", compiled for this card by the driver on its first start"
        return text


def _text(capability: tuple[int, int]) -> str:
    return f"{capability[0]}.{capability[1]}"


def _manifest() -> dict:
    path = _HERE / "programs.json"
    if not path.is_file():
        raise FileNotFoundError(f"the list of GPU programs is not installed at {path}")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def programs() -> list[dict]:
    """Return the GPU programs this installation holds.

    Returns:
        One entry per program: ``capability`` (as (major, minor)), ``ptx`` (whether it holds
        PTX for newer cards) and ``path`` (the program's absolute path).
    """
    name = "femorax.exe" if sys.platform == "win32" else "femorax"
    out = []
    for p in _manifest()["programs"]:
        major, minor = (int(x) for x in p["capability"].split("."))
        out.append({"capability": (major, minor), "ptx": bool(p["ptx"]),
                    "path": str(_HERE / "bin" / p["directory"] / name)})
    return out


def minimum_driver() -> int:
    """Return the oldest NVIDIA driver (its major version) the programs run with.

    Returns:
        The major version, for example 580 for programs built with CUDA 13.
    """
    return int(_manifest()["minimum_driver"])


def _visible_index(cards: list[tuple[str, str, Card]]) -> tuple[Optional[int], Optional[str]]:
    """The card CUDA programs see first, following ``CUDA_VISIBLE_DEVICES``."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        return 0, None
    first = visible.split(",")[0].strip()
    if first in ("", "-1", "NoDevFiles"):
        return None, f"no NVIDIA card is visible (CUDA_VISIBLE_DEVICES={visible!r})"
    for i, (index, uuid, _) in enumerate(cards):
        if first == index or (first.startswith("GPU-") and uuid.startswith(first)):
            return i, None
    # A MIG instance or another form: its parent card's capability is the same on every card of
    # a node with one kind of card.
    if len({c.capability for _, _, c in cards}) == 1:
        return 0, None
    return None, f"the card named by CUDA_VISIBLE_DEVICES={visible!r} was not found"


def card() -> tuple[Optional[Card], Optional[str]]:
    """Ask the NVIDIA driver for the card CUDA programs use first.

    Returns:
        The card and None, or None and why no card was found.
    """
    smi = shutil.which("nvidia-smi")
    if smi is None:
        return None, "no NVIDIA driver found (nvidia-smi is not on the PATH)"
    try:
        result = subprocess.run(
            [smi, "--query-gpu=index,uuid,name,compute_cap,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"nvidia-smi did not answer ({exc})"
    if result.returncode != 0:
        detail = (result.stdout + result.stderr).strip().splitlines()
        return None, "nvidia-smi found no usable NVIDIA card" + (f" ({detail[0]})" if detail else "")
    cards = []
    for line in result.stdout.strip().splitlines():
        fields = [f.strip() for f in line.split(",")]
        if len(fields) != 5:
            continue
        index, uuid, name, cap, driver = fields
        try:
            major, minor = (int(x) for x in cap.split("."))
        except ValueError:
            continue  # a driver too old to report the compute capability
        cards.append((index, uuid, Card(name, (major, minor), driver)))
    if not cards:
        return None, "nvidia-smi reported no card with a compute capability"
    i, reason = _visible_index(cards)
    if i is None:
        return None, reason
    return cards[i][2], None


def select(card_: Optional[Card] = None) -> Selection:
    """Choose the program for a card.

    The rules: the program built for the card's generation (the same major version) with the
    highest minor version not above the card's; otherwise, for a card newer than every program,
    the program that holds PTX, if it is not newer than the card; otherwise none. A driver older
    than the programs need runs none either.

    Args:
        card_: The card to choose for; by default the one the driver reports (:func:`card`).

    Returns:
        The choice, with the reason when no program runs on the card.
    """
    if card_ is None:
        card_, reason = card()
        if card_ is None:
            return Selection(None, None, reason=reason)
    try:
        driver_major = int(card_.driver.split(".")[0])
    except ValueError:
        driver_major = 0
    need = minimum_driver()
    if driver_major < need:
        return Selection(None, card_, reason=(
            f"the NVIDIA driver {card_.driver} is older than the {need} the GPU programs need: "
            "update the driver"))
    have = programs()
    same = [p for p in have
            if p["capability"][0] == card_.capability[0] and p["capability"][1] <= card_.capability[1]]
    if same:
        best = max(same, key=lambda p: p["capability"])
        return Selection(best["path"], card_, best["capability"])
    newer = [p for p in have if p["ptx"] and p["capability"] <= card_.capability]
    if newer:
        best = max(newer, key=lambda p: p["capability"])
        return Selection(best["path"], card_, best["capability"], ptx=True)
    built = ", ".join(_text(p["capability"]) for p in have)
    return Selection(None, card_, reason=(
        f"no GPU program for {card_.name} (compute capability {_text(card_.capability)}); "
        f"this release has programs for {built}"))


def executable() -> str:
    """Return the GPU program for this machine's card.

    Returns:
        The absolute path of the program.

    Raises:
        RuntimeError: If no program runs here; the message says why.
    """
    choice = select()
    if choice.program is None:
        raise RuntimeError(choice.reason)
    return choice.program
