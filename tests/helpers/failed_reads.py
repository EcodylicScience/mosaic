"""A file whose content stops coming partway, as on a share that goes offline."""

from __future__ import annotations

import errno
import io
from collections.abc import Buffer
from pathlib import Path
from typing import IO, override

import pytest

__all__ = ["fail_read"]


class _FailingFile(io.RawIOBase):
    """The bytes of a file whose *nth* read fails, counted from 1."""

    def __init__(self, content: bytes, nth: int) -> None:
        super().__init__()
        self._content = io.BytesIO(content)
        self._left = nth

    @override
    def readable(self) -> bool:
        return True

    @override
    def seekable(self) -> bool:
        return True

    @override
    def seek(self, offset: int, whence: int = io.SEEK_SET, /) -> int:
        return self._content.seek(offset, whence)

    @override
    def tell(self) -> int:
        return self._content.tell()

    @override
    def readinto(self, buffer: Buffer, /) -> int:
        self._left -= 1
        if self._left == 0:
            raise OSError(errno.ESTALE, "Stale file handle")
        return self._content.readinto(buffer)


def fail_read(monkeypatch: pytest.MonkeyPatch, path: Path, nth: int) -> None:
    """Open the file at *path* as one whose *nth* read, from 1, raises ``OSError``."""
    content = path.read_bytes()
    opened = Path.open

    def failing(
        self: Path, mode: str = "r", buffering: int = -1
    ) -> IO[str] | IO[bytes] | io.RawIOBase:
        if self == path:
            return _FailingFile(content, nth)
        return opened(self, mode, buffering)

    monkeypatch.setattr(Path, "open", failing)
