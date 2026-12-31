"""The hook through which a feature says how much memory a step needs.

A feature that can work out this figure before it runs defines ``memory_need``
(:class:`NeedsMemory`). The hook answers the figure that the feature's own check
counts at run time, or why it is not known.

The hook is internal. It is in no public ``__all__``, and neither the docstring
of ``Feature`` nor the documentation lists it, because a documented hook is a
public name.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from mosaic.core.pipeline.parquet_reader import FooterColumn

__all__ = [
    "EntryTable",
    "MemoryBound",
    "MemoryNeed",
    "NeedsMemory",
    "StepInput",
    "UnknownMemoryNeed",
]

type MemoryBound = Literal["about", "at_least"]
"""Whether a figure estimates the need or is the least that it can be."""


@dataclass(frozen=True, slots=True)
class MemoryNeed:
    """The memory that a step needs at its peak.

    Attributes:
        n_bytes: The bytes that the work adds to what the process holds.
        what: What the figure is of, such as ``"fitting 6 models on 143,000
            rows"``.
        advice: What the user can change, in a sentence.
        bound: How ``n_bytes`` relates to the need.
    """

    n_bytes: int
    what: str
    advice: str
    bound: MemoryBound


@dataclass(frozen=True, slots=True)
class UnknownMemoryNeed:
    """A need that cannot be worked out before the step runs.

    Attributes:
        because: Why, without the step's name: a fragment that starts in lowercase,
            unless with a name in its own spelling, and has no final period.
    """

    because: str


@dataclass(frozen=True, slots=True)
class EntryTable:
    """The rows and columns of one entry's input."""

    rows: int
    columns: tuple[FooterColumn, ...]


@dataclass(frozen=True, slots=True)
class StepInput:
    """What a plan knows of a step before it runs.

    The two functions open files, so a hook calls only those that it needs.

    Attributes:
        fit_due: Whether a run of the step would fit.
        several_inputs: Whether the step merges more than one input.
        filtered: Whether a frame or time filter narrows the step's rows.
        neighbor_rows: Whether each entry is loaded with rows of its neighbors.
        artifacts: The file of each params field that names a pinned fit.
        input_table: Returns the columns of one input file.
        largest_entry: Returns the largest entry that is still to compute.
    """

    fit_due: bool
    several_inputs: bool
    filtered: bool
    neighbor_rows: bool
    artifacts: Mapping[str, Path]
    input_table: Callable[[], tuple[FooterColumn, ...] | UnknownMemoryNeed]
    largest_entry: Callable[[], EntryTable | UnknownMemoryNeed]


@runtime_checkable
class NeedsMemory(Protocol):
    """Declares the ``memory_need`` hook of a feature that can say what a step needs.

    A hook whose figure is that of a fit answers an :class:`UnknownMemoryNeed`
    where ``step.fit_due`` is false, before it opens a file.
    """

    def memory_need(self, step: StepInput) -> MemoryNeed | UnknownMemoryNeed: ...
