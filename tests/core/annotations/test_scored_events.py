"""The scored-event reader resolves the partner of a listed behavior."""

from __future__ import annotations

import pandas as pd
import pytest

from mosaic.core.annotations.readers.scored_events import (
    BorisColumns,
    ScoredEventRecord,
    boris_event_records,
)


def _records(
    rows: list[dict[str, object]], partner_behaviors: tuple[str, ...] = ()
) -> list[ScoredEventRecord]:
    return boris_event_records(
        pd.DataFrame(rows),
        BorisColumns(),
        partner_behaviors=partner_behaviors,
        no_focal_subject="no_focal_subject",
    )


def _row(subject: str | None, behavior: str, modifiers: object) -> dict[str, object]:
    return {
        "Observation id": "obs",
        "Subject": subject,
        "Behavior": behavior,
        "Behavior type": "STATE",
        "Start (s)": 1.0,
        "Stop (s)": 2.0,
        "Modifiers (empty if none)": modifiers,
    }


def test_a_listed_behavior_takes_the_modifier_naming_another_subject() -> None:
    [record, _] = _records(
        [
            _row("a", "groom", "slow | b |"),
            _row("b", "walk", float("nan")),
        ],
        partner_behaviors=("groom",),
    )

    assert record.partner == "b"
    assert record.modifiers == ("slow", "b")
    assert record.point is False
    assert (record.start, record.stop) == (1.0, 2.0)


def test_an_unlisted_behavior_has_no_partner_whatever_its_modifiers_name() -> None:
    [record, _] = _records(
        [_row("a", "walk", "b"), _row("b", "walk", "a")], partner_behaviors=("groom",)
    )

    assert record.partner is None


def test_the_no_focal_subject_is_not_a_partner() -> None:
    rows = [_row("a", "groom", "no_focal_subject"), _row(None, "walk", "")]

    with pytest.raises(ValueError, match="no partner"):
        _ = _records(rows, partner_behaviors=("groom",))


def test_an_event_names_its_place_in_the_file() -> None:
    [record] = _records([_row("a", "walk", "")])

    assert record.where() == "observation 'obs', subject 'a', behavior 'walk' at 1.0 s"
