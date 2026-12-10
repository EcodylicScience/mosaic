"""The declaration of how a step's later inputs merge onto the rows of input 0.

Imports pydantic and the standard library only. The recipe graph, the loader and
the run parameters read it, and a status read must not load pandas for it.
"""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict

__all__ = ["InputJoin"]


class InputJoin(BaseModel):
    """What a declared merge does with rows that match no row on the other side.

    A step that declares it keeps every row of input 0 and takes, from each
    later input, the one row that matches. Each later input must be unique on
    the merge keys (or hold one row where it joins by the entry).

    Attributes:
        missing: What happens to a row of the merged side (input 0 and the inputs
            merged onto it) that a later input does not cover. ``"keep"`` keeps
            the row with the later input's columns null, ``"refuse"`` refuses
            the entry.
        extra: What happens to a row of a later input that matches no merged
            row. ``"refuse"`` refuses the entry, ``"drop"`` drops the row and
            records it.
    """

    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid", frozen=True)

    LATER_FIELDS: ClassVar[frozenset[str]] = frozenset()
    """Fields added after the first release. A run's identity leaves one out
    while it holds its default, so the identifier of an earlier run holds."""

    missing: Literal["keep", "refuse"] = "keep"
    extra: Literal["refuse", "drop"] = "refuse"

    def identity_dump(self) -> dict[str, object]:
        """The fields that name a run, each in its JSON form.

        A field of :attr:`LATER_FIELDS` that holds its default is left out.
        """
        dump = self.model_dump(mode="json")
        for name in self.LATER_FIELDS:
            if getattr(self, name) == type(self).model_fields[name].default:
                del dump[name]
        return dump
