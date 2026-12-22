"""FemoraX: the finite element solver that runs Femora models.

The package holds the ``femorax`` program. Femora finds it through
:func:`executable`; from a shell it runs as ``femorax``.

Example:
    >>> import femorax
    >>> femorax.executable()  # doctest: +SKIP
    '.../site-packages/femorax/bin/femorax'
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _distribution_version
from pathlib import Path
import sys

try:
    __version__ = _distribution_version("femorax")
except PackageNotFoundError:  # imported from a source tree
    __version__ = "unknown"

__all__ = ["executable", "__version__"]


def executable() -> str:
    """Return the absolute path of the installed ``femorax`` program.

    Returns:
        The path of the program inside this package.

    Raises:
        FileNotFoundError: If the program is not in the installation.
    """
    name = "femorax.exe" if sys.platform == "win32" else "femorax"
    path = Path(__file__).resolve().parent / "bin" / name
    if not path.is_file():
        raise FileNotFoundError(f"the femorax program is not installed at {path}")
    return str(path)
