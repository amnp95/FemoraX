"""The ``femorax-cuda`` command: runs the GPU program for this machine's card."""

import os
import subprocess
import sys

from . import select


def main() -> None:
    """Run the GPU program chosen for the card, passing the arguments on.

    Without a program for the card it prints why and exits with status 3. On POSIX systems
    this process is replaced by the program; on Windows the program runs as a child and its
    exit code is passed on (as the ``femorax`` command does).
    """
    choice = select()
    if choice.program is None:
        print(f"femorax-cuda: {choice.reason}", file=sys.stderr)
        sys.exit(3)
    if sys.platform == "win32":
        sys.exit(subprocess.call([choice.program, *sys.argv[1:]]))
    os.execv(choice.program, [choice.program, *sys.argv[1:]])
