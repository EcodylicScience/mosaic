"""The tables of the runs that a definition's params name, as its rows record them.

A referred run can be computed again under its own run id, which moves no id of
the run that reads it. Each row of that run therefore records in
``consumed_param_runs`` what the referred row of its entry held, and a run that
would serve the row compares it with what the referred row holds now.
``params.json`` names the referred runs under ``_run_references``. This module
imports neither pandas nor the index, so each reader of the cell can import it.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Final

from .cache_disposition import cached_entry_disposition

__all__ = [
    "RunReference",
    "decode_param_runs",
    "encode_param_runs",
    "param_runs_moved",
    "referred_value",
]

_NO_ROW: Final = "none"
_NO_DIGEST: Final = "undigested"


@dataclass(frozen=True, slots=True)
class RunReference:
    """A params field of a definition that names a run whose tables it reads.

    Attributes:
        field: The top-level params field holding the reference.
        feature: The referred run's feature storage.
        run_id: The referred run.
    """

    field: str
    feature: str
    run_id: str


def referred_value(output_digest: str | None) -> str:
    """What a cell records of one referred row.

    Args:
        output_digest: The row's ``output_digest``, or ``None`` when the referred
            run has no row of the entry.

    Returns:
        The digest, ``undigested`` for a row without one, and ``none`` without
        a row.
    """
    if output_digest is None:
        return _NO_ROW
    return output_digest or _NO_DIGEST


def encode_param_runs(values: Mapping[str, str]) -> str:
    """The cell of *values*, each keyed by its params field.

    Returns:
        Sorted ``field=value`` pairs joined with ``,``, the field named for one
        pair too, and ``""`` for no field.
    """
    return ",".join(f"{field}={value}" for field, value in sorted(values.items()))


def decode_param_runs(cell: str) -> dict[str, str]:
    """The value of each field that the cell *cell* names."""
    pairs = (part.partition("=") for part in cell.split(",") if part)
    return {field: value for field, _, value in pairs}


def param_runs_moved(recorded: str, now: str) -> bool:
    """Whether a row that recorded *recorded* must be computed again.

    Each field of *now* is compared by :func:`~.cache_disposition.cached_entry_disposition`,
    and a field that *recorded* does not name is blank there. A field that *now*
    leaves out is not compared.
    """
    was = decode_param_runs(recorded)
    return any(
        cached_entry_disposition(was.get(field, ""), value) == "recompute"
        for field, value in decode_param_runs(now).items()
    )
