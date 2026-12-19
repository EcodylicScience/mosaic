"""Every row family of the toolkit says how a commit judges the rows of its index.

A commit owes an expected entry one row in each index whose family writes one row per
entry, and one row per camera where the family keys on a camera. A family keyed by run,
group and sequence that declares neither is one a commit would never judge, so the
entries it loses would go unreported.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Final

from mosaic.core.pipeline.index_csv import RunIndexRowBase
from mosaic.core.pipeline.row_families import (
    CORE_ROW_MODULES,
    RowFamily,
    registered_families,
)
from mosaic.tracking import register_ops

ENTRY_KEY: Final = ("run_id", "group", "sequence")

NOT_KEYED_BY_ENTRY: Final = {
    "ConversionIndexRow": (
        "its sequence column holds a source uid and its group is empty, so a "
        "row names a conversion slot and no entry"
    ),
}
"""The families keyed by run, group and sequence whose rows are not entries' rows."""

NOT_JUDGED_BY_CAMERA: Final = {
    "MediaVariantRow": (
        "preprocess writes one row per entry, from the first camera a tracker reads. "
        "The camera column names that camera, and no camera owes a row of its own"
    ),
}
"""The families keyed by camera that owe a row per entry and not one per camera."""


@dataclass(frozen=True, slots=True)
class _KeyedRow(RunIndexRowBase):
    group: str = ""
    sequence: str = ""
    camera: str = ""


def _family(
    keys: tuple[str, ...],
    *,
    per_entry: bool,
    per_camera: bool,
    name: str = "_KeyedRow",
) -> RowFamily[_KeyedRow]:
    return RowFamily(
        name=name,
        row_cls=_KeyedRow,
        dedup_keys=keys,
        per_entry=per_entry,
        per_camera=per_camera,
    )


def judging_problems(family: RowFamily[object]) -> list[str]:
    """What a family's declaration says that its keys contradict."""
    keys = family.dedup_keys or ()
    problems: list[str] = []
    entry_keyed = all(column in keys for column in ENTRY_KEY)
    if family.per_camera and not family.per_entry:
        problems.append("declares per_camera and not per_entry")
    if family.per_entry and not entry_keyed:
        problems.append(
            "declares per_entry and does not key on run, group and sequence"
        )
    if family.per_camera and "camera" not in keys:
        problems.append("declares per_camera and does not key on camera")
    if entry_keyed and family.name not in NOT_KEYED_BY_ENTRY:
        if not family.per_entry:
            problems.append("keys on run, group and sequence and declares neither")
        elif (
            "camera" in keys
            and not family.per_camera
            and family.name not in NOT_JUDGED_BY_CAMERA
        ):
            problems.append("keys on camera and does not declare per_camera")
    return problems


def _toolkit_families() -> list[RowFamily[object]]:
    for module in CORE_ROW_MODULES:
        _ = import_module(module)
    register_ops()
    return [
        family
        for family in registered_families()
        if family.row_cls.__module__.startswith("mosaic.")
    ]


def test_every_family_of_the_toolkit_declares_a_judging_that_its_keys_allow() -> None:
    families = _toolkit_families()

    assert {family.name for family in families} >= {
        "FeatureIndexRow",
        "MediaVariantRow",
        "TrainedModelIndexRow",
        "SleapIndexRow",
    }
    assert {family.name: judging_problems(family) for family in families} == {
        family.name: [] for family in families
    }


def test_a_family_keyed_by_entry_that_declares_neither_is_a_problem() -> None:
    family = _family(ENTRY_KEY, per_entry=False, per_camera=False)

    assert judging_problems(family) == [
        "keys on run, group and sequence and declares neither"
    ]


def test_a_family_exempt_from_camera_judging_may_key_on_camera_without_it() -> None:
    family = _family(
        (*ENTRY_KEY, "camera"),
        per_entry=True,
        per_camera=False,
        name="MediaVariantRow",
    )

    assert judging_problems(family) == []


def test_a_family_keyed_by_camera_that_declares_only_per_entry_is_a_problem() -> None:
    family = _family((*ENTRY_KEY, "camera"), per_entry=True, per_camera=False)

    assert judging_problems(family) == [
        "keys on camera and does not declare per_camera"
    ]


def test_a_per_entry_family_not_keyed_by_entry_is_a_problem() -> None:
    family = _family(("run_id",), per_entry=True, per_camera=False)

    assert judging_problems(family) == [
        "declares per_entry and does not key on run, group and sequence"
    ]


def test_a_per_camera_family_without_a_camera_key_is_a_problem() -> None:
    family = _family(ENTRY_KEY, per_entry=True, per_camera=True)

    assert judging_problems(family) == [
        "declares per_camera and does not key on camera"
    ]


def test_a_per_camera_family_that_is_not_per_entry_is_a_problem() -> None:
    family = _family(("run_id",), per_entry=False, per_camera=True)

    assert "declares per_camera and not per_entry" in judging_problems(family)


def test_a_one_row_per_run_family_that_declares_neither_is_sound() -> None:
    family = _family(("run_id",), per_entry=False, per_camera=False)

    assert judging_problems(family) == []
