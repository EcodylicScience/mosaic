"""The reference to a tracks table, stored or converted when it is read.

A closed union, so that a ``match`` over it is checked for exhaustiveness.
"""

from __future__ import annotations

from .converted_table import ConvertedOnRead
from .stored_table import StoredTable

__all__ = ["TableReference"]

type TableReference = StoredTable | ConvertedOnRead
"""A tracks table that a file holds, or that is converted when it is read."""
