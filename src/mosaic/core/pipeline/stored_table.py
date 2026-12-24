"""A reference to a parquet table stored at a path.

A reader of a table asks its reference for the footer, the column names or a path
to open, and does not take the path of a file for granted. The reference is frozen
and holds a path, so it pickles to a worker process.

This module imports the standard library and
:mod:`mosaic.core.pipeline.parquet_reader` alone at runtime.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .parquet_reader import ParquetFooter, read_footer, read_parquet_column_names

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path

__all__ = ["StoredTable"]


@dataclass(frozen=True, slots=True)
class StoredTable:
    """A parquet table that a file at *path* holds.

    Attributes:
        path: The file, as the reader spells it. A footer memo keys on this
            spelling.
    """

    path: Path

    def exists(self) -> bool:
        """Is there anything at the path, a directory included?"""
        return self.path.exists()

    def is_file(self) -> bool:
        """Is there a file at the path?"""
        return self.path.is_file()

    def footer(self) -> ParquetFooter:
        """The schema and the row count that the table's footer records.

        Inside :func:`~mosaic.core.pipeline.parquet_reader.memoized_footers` the
        footer is parsed only when the file moved since the memo last read it.

        Raises:
            ParquetUnreadable: If the footer cannot be read. Its cause is a
                :class:`FileNotFoundError` for an absent file.
        """
        return read_footer(self.path)

    def column_names(self) -> tuple[str, ...] | None:
        """The column names, or ``None`` for an absent file or an unparsable one.

        Raises:
            OSError: If the path cannot be examined, such as under a directory
                that denies search.
        """
        return read_parquet_column_names(self.path)

    @contextmanager
    def opened(self) -> Generator[Path]:
        """Yield the path of a parquet file holding the table, for the block.

        No file is tested, so a read of an absent table fails where it opens.
        """
        yield self.path
