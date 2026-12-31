"""An Ultralytics environment made of the suite's interpreter and a stand-in package.

:func:`write_stub_environment` writes a directory that ``MOSAIC_ULTRALYTICS_BIN``
and ``MOSAIC_POLO_BIN`` can name. Its ``python`` runs the suite's interpreter
with a stand-in ``ultralytics`` package on the path, so mosaic starts the runner
program as its own process, with its own exit status, without Ultralytics.

The stand-in package is the source of :mod:`tests.helpers.stub_yolo`.
"""

from __future__ import annotations

import inspect
import shlex
import sys
from pathlib import Path
from typing import Final

from tests.helpers import stub_yolo

_UTILS: Final = 'DEFAULT_CFG_DICT = {"quantize": None}\n'


def write_stub_environment(directory: Path) -> Path:
    """Write the environment under *directory* and return its ``yolo`` script.

    The return value is what ``MOSAIC_ULTRALYTICS_BIN``, ``MOSAIC_POLO_BIN`` and
    a runner call's ``bin_path`` take.
    """
    packages = directory / "packages"
    utils = packages / "ultralytics" / "utils"
    utils.mkdir(parents=True)
    _ = (packages / "ultralytics" / "__init__.py").write_text(
        inspect.getsource(stub_yolo)
    )
    _ = (utils / "__init__.py").write_text(_UTILS)

    scripts = directory / "bin"
    scripts.mkdir()
    python = scripts / "python"
    _ = python.write_text(
        f"#!/bin/sh\nPYTHONPATH={shlex.quote(str(packages))} "
        f'exec {shlex.quote(sys.executable)} "$@"\n'
    )
    python.chmod(0o755)
    yolo = scripts / "yolo"
    _ = yolo.write_text("#!/bin/sh\nexit 1\n")
    yolo.chmod(0o755)
    return yolo
