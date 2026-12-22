"""The ``femorax`` command: runs the installed program with the given arguments."""

import os
import subprocess
import sys

from . import executable


def main() -> None:
    """Run the ``femorax`` program, passing the arguments on.

    On POSIX systems this process is replaced by the program. Windows has no such replacement
    (its ``os.execv`` starts a new process and returns at once, so a console would get its prompt
    back while the program still runs): there the program runs as a child and its exit code is
    passed on.
    """
    program = executable()
    if sys.platform == "win32":
        sys.exit(subprocess.call([program, *sys.argv[1:]]))
    os.execv(program, [program, *sys.argv[1:]])
