"""A directory that the filesystem refuses to examine, as an offline share does."""

from __future__ import annotations

import os
import sys
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

import pytest

needs_refusal: Final = pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs a directory that its owner cannot read",
)
"""Skips a test where mode 0 refuses nothing."""


@contextmanager
def refused_directory(directory: Path) -> Generator[None]:
    """Refuse every examination of a path below *directory* for the block.

    A stat below it raises ``PermissionError``. The mode is restored at the end.
    """
    mode = directory.stat().st_mode
    directory.chmod(0)
    try:
        yield
    finally:
        directory.chmod(mode)
