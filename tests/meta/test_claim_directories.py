"""Every row family with an output says where its producer claims an entry.

A takeover token lies in the directory a producer claimed. The commit looks for one
there to fence an entry whose output a resumed holder may have renamed over. A family
whose producer claims a directory other than its output declares it
(:attr:`~mosaic.core.pipeline.row_families.RowFamily.claim_directory`), and a family
whose producer claims its output directory or claims no entry declares none. A family
that is new to the toolkit is in none of the three lists below until its author says
which it is.
"""

from __future__ import annotations

from importlib import import_module
from typing import Final

from mosaic.core.pipeline.row_families import (
    CORE_ROW_MODULES,
    RowFamily,
    registered_families,
)
from mosaic.tracking import register_ops
from mosaic.tracking.common.index import TrackerRunRowBase

CLAIMED_ELSEWHERE: Final = frozenset(
    {
        "FrameSelectionRow",
        "FramesIndexRow",
        "FramePredictionsRow",
        "MediaVariantRow",
        "TracksIndexRow",
    }
)
"""The families whose producer claims a directory that is not the row's output."""

CLAIMED_AT_THE_OUTPUT: Final = frozenset({"LmtRebuildIndexRow"})
"""The families whose producer claims the directory the row's output names.

A tracker's index row is one too, which :func:`_classified` reads from the row class.
"""

CLAIMS_NO_ENTRY: Final = {
    "FeatureIndexRow": "a feature run claims the run's directory, and no entry of it",
    "LabelsIndexRow": "a label converter claims no directory for an entry",
}
"""The families whose producer takes no claim on an entry."""


def _families_with_an_output() -> list[RowFamily[object]]:
    for module in CORE_ROW_MODULES:
        _ = import_module(module)
    register_ops()
    return [
        family
        for family in registered_families()
        if family.row_cls.__module__.startswith("mosaic.")
        and family.output_column is not None
    ]


def _classified(family: RowFamily[object]) -> str | None:
    if family.name in CLAIMED_ELSEWHERE:
        return "elsewhere"
    if family.name in CLAIMED_AT_THE_OUTPUT or issubclass(
        family.row_cls, TrackerRunRowBase
    ):
        return "at the output"
    if family.name in CLAIMS_NO_ENTRY:
        return "no entry"
    return None


def test_every_family_with_an_output_says_where_its_producer_claims_an_entry() -> None:
    families = _families_with_an_output()

    assert {family.name for family in families} >= CLAIMED_ELSEWHERE
    assert [family.name for family in families if _classified(family) is None] == []


def test_a_family_whose_producer_claims_elsewhere_declares_that_directory() -> None:
    declared = {
        family.name: family.claim_directory is not None
        for family in _families_with_an_output()
        if _classified(family) == "elsewhere"
    }

    assert declared == {name: True for name in CLAIMED_ELSEWHERE}


def test_a_family_whose_producer_claims_its_output_or_no_entry_declares_none() -> None:
    declared = [
        family.name
        for family in _families_with_an_output()
        if _classified(family) in {"at the output", "no entry"}
        and family.claim_directory is not None
    ]

    assert declared == []
