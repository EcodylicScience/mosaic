"""The scored-event reader resolves the partner of a listed behavior."""

from __future__ import annotations

import pandas as pd
import pytest

from mosaic.core.annotations.readers.scored_events import (
    NO_FOCAL_SUBJECT,
    BorisColumns,
    ScoredEventRecord,
    boris_event_records,
    read_boris_events,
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


# ------------------------------------------------------- media file and rate


def test_a_record_reads_its_media_file_and_frame_rate() -> None:
    [record] = _records([{**_row("a", "walk", ""), "Media file": "a.mp4", "FPS": 25}])

    assert record.media_file == "a.mp4"
    assert record.file_fps == 25.0


def test_a_record_without_the_columns_or_the_values_has_neither() -> None:
    [bare, empty] = _records(
        [
            _row("a", "walk", ""),
            {**_row("a", "walk", ""), "Media file": None, "FPS": float("nan")},
        ]
    )

    assert (bare.media_file, bare.file_fps) == (None, None)
    assert (empty.media_file, empty.file_fps) == (None, None)


# ------------------------------------------------------------ read_boris_events

HEADER = [
    "Observation id",
    "Subject",
    "Behavior",
    "Behavior type",
    "Modifiers (empty if none)",
    "Start (s)",
    "Stop (s)",
]
MEDIA_HEADER = [*HEADER, "Media file", "FPS"]


def _table(
    rows: list[list[str]], *, header: list[str] = HEADER, delimiter: str = ","
) -> str:
    return "\n".join(delimiter.join(line) for line in [header, *rows]) + "\n"


PAIR_ROWS = [
    ["obs", "a", "groom", "STATE", "slow|b", "1.0", "2.0"],
    ["obs", "b", "walk", "POINT", "", "0.5", "0.5"],
]


@pytest.mark.parametrize("delimiter", [",", "\t"])
@pytest.mark.parametrize("bom", ["", "\ufeff"])
def test_a_table_is_read_with_the_delimiter_its_header_line_shows(
    delimiter: str, bom: str
) -> None:
    text = bom + _table(PAIR_ROWS, delimiter=delimiter)

    [first, second] = read_boris_events(text)

    assert (first.observation, first.subject, first.behavior) == ("obs", "a", "groom")
    assert first.modifiers == ("slow", "b")
    assert (first.start, first.stop, first.point) == (1.0, 2.0, False)
    assert (second.subject, second.point) == ("b", True)


def test_a_given_delimiter_wins_over_the_header_line() -> None:
    text = _table(PAIR_ROWS, delimiter=";")

    [first, _] = read_boris_events(text, delimiter=";")

    assert first.subject == "a"


def test_media_file_and_rate_are_read_when_the_columns_exist() -> None:
    rows = [[*row, "hive.mp4", "30"] for row in PAIR_ROWS]

    [first, _] = read_boris_events(_table(rows, header=MEDIA_HEADER))

    assert (first.media_file, first.file_fps) == ("hive.mp4", 30.0)


def test_media_file_and_rate_are_none_without_the_columns() -> None:
    [first, _] = read_boris_events(_table(PAIR_ROWS))

    assert (first.media_file, first.file_fps) == (None, None)


def test_an_observation_id_is_kept_as_its_text() -> None:
    rows = [["007", "a", "walk", "STATE", "", "0", "1"]]

    [record] = read_boris_events(_table(rows))

    assert record.observation == "007"


# ----------------------------------------------------------- no focal subject


@pytest.mark.parametrize(
    "spelling", ["", "no_focal_subject", "No focal subject", "NO FOCAL SUBJECT"]
)
def test_the_spellings_of_no_subject_read_as_one_name(spelling: str) -> None:
    rows = [
        ["obs", spelling, "fan", "STATE", "", "0", "1"],
        ["obs", "a", "walk", "STATE", "", "0", "1"],
    ]

    [record, _] = read_boris_events(_table(rows))

    assert record.subject == NO_FOCAL_SUBJECT == "no_focal_subject"


@pytest.mark.parametrize("cell", ["No focal subject", "No focal subject|slow"])
def test_a_modifier_value_of_the_text_is_not_rewritten(cell: str) -> None:
    rows = [["obs", "a", "walk", "STATE", cell, "0", "1"]]

    [record] = read_boris_events(_table(rows))

    assert record.modifiers == tuple(cell.split("|"))


@pytest.mark.parametrize("spelling", ["", "no_focal_subject", "No focal subject"])
def test_no_spelling_of_no_subject_is_a_partner_candidate(spelling: str) -> None:
    rows = [
        ["obs", "a", "groom", "STATE", f"{spelling}|b", "0", "1"],
        ["obs", spelling, "fan", "STATE", "", "0", "1"],
        ["obs", "b", "walk", "STATE", "", "0", "1"],
    ]

    [record, _, _] = read_boris_events(_table(rows))

    assert record.partner_candidates == ("b",)


# ---------------------------------------------------------- partner candidates


def test_candidates_are_the_other_subjects_of_the_observation_for_any_behavior() -> (
    None
):
    rows = [
        ["obs", "a", "groom", "STATE", "slow|b|c|a|z", "0", "1"],
        ["obs", "a", "walk", "STATE", "c", "2", "3"],
        ["obs", "b", "walk", "STATE", "", "0", "1"],
        ["obs", "c", "walk", "STATE", "", "0", "1"],
        ["other", "z", "walk", "STATE", "", "0", "1"],
    ]

    [pair, individual, bare, _, _] = read_boris_events(_table(rows))

    assert pair.partner_candidates == ("b", "c")
    assert individual.partner_candidates == ("c",)
    assert bare.partner_candidates == ()
    assert pair.partner is None
    assert pair.modifiers == ("slow", "b", "c", "a", "z")


def test_the_candidates_of_a_listed_behavior_are_what_its_partner_is_taken_from() -> (
    None
):
    [record, _] = _records(
        [_row("a", "groom", "b|slow"), _row("b", "walk", "")],
        partner_behaviors=("groom",),
    )

    assert record.partner_candidates == ("b",)
    assert record.partner == "b"


# ------------------------------------------------------------- unreadable files


def test_a_table_missing_columns_is_refused_naming_each() -> None:
    header = [name for name in HEADER if name not in ("Subject", "Start (s)")]

    with pytest.raises(
        ValueError, match="Subject.*Start \\(s\\)|Start \\(s\\).*Subject"
    ):
        _ = read_boris_events(_table([], header=header))


def test_a_start_that_is_not_a_number_is_refused_naming_its_row_and_column() -> None:
    rows = [
        ["obs", "a", "walk", "STATE", "", "0", "1"],
        ["obs", "a", "walk", "STATE", "", "soon", "2"],
    ]

    with pytest.raises(ValueError, match=r"Row 3 .*has 'soon' in 'Start \(s\)'"):
        _ = read_boris_events(_table(rows))


def test_a_stop_that_is_empty_is_refused_naming_its_row_and_column() -> None:
    rows = [["obs", "a", "walk", "STATE", "", "0", ""]]

    with pytest.raises(ValueError, match=r"Row 2 .*has no value in 'Stop \(s\)'"):
        _ = read_boris_events(_table(rows))


@pytest.mark.parametrize("stop", ["", "NA"])
def test_a_point_needs_no_stop_and_stops_where_it_starts(stop: str) -> None:
    rows = [["obs", "a", "sting", "point", "", "2.5", stop]]

    [record] = read_boris_events(_table(rows))

    assert record.point is True
    assert (record.start, record.stop) == (2.5, 2.5)


def test_a_point_without_a_start_is_refused() -> None:
    rows = [["obs", "a", "sting", "POINT", "", "", ""]]

    with pytest.raises(ValueError, match=r"Row 2 .*has no value in 'Start \(s\)'"):
        _ = read_boris_events(_table(rows))


def test_a_state_with_no_stop_is_still_refused() -> None:
    rows = [["obs", "a", "fan", "STATE", "", "2.5", "NA"]]

    with pytest.raises(ValueError, match=r"Row 2 .*has no value in 'Stop \(s\)'"):
        _ = read_boris_events(_table(rows))


def test_a_row_without_a_behavior_needs_no_times() -> None:
    rows = [["obs", "a", "", "STATE", "", "", ""]]

    assert read_boris_events(_table(rows)) == []


@pytest.mark.parametrize("text", ["", "\ufeff", "  \n"])
def test_an_empty_file_is_refused_with_a_readable_message(text: str) -> None:
    with pytest.raises(ValueError, match="no table"):
        _ = read_boris_events(text)
