"""The ``femorax`` command: runs the installed program with the given arguments."""

import os
import sys

from . import executable


def main() -> None:
    """Replace this process with the ``femorax`` program, passing the arguments on."""
    program = executable()
    os.execv(program, [program, *sys.argv[1:]])
