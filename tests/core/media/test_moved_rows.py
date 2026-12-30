"""Which kept rows of a media index a scan's new rows replace, on rows alone."""

from __future__ import annotations

from pathlib import Path

from mosaic.core.media.camera_findings import media_findings
from mosaic.core.media.moved_rows import (
    content_key,
    hand_over,
    moved_notes,
    moved_rows,
)
from mosaic.core.media.scan_arrangement import MediaNote


def row(
    path: str,
    *,
    uuid: str = "u",
    sequence: str = "a",
    camera: str = "",
    scale: str = "",
    source: str = "scan-stem",
) -> dict[str, object]:
    return {
        "group": "",
        "sequence": sequence,
        "camera": camera,
        "abs_path": path,
        "video_uuid": uuid,
        "cm_per_pixel": scale,
        "assignment_source": source,
    }


def paired(
    kept: list[dict[str, object]], new: list[dict[str, object]]
) -> list[tuple[object, object]]:
    moves = moved_rows(kept, new, assigned=True)
    return [(move.old["abs_path"], move.new["abs_path"]) for move in moves]


def test_a_row_of_the_same_entry_camera_and_content_moves() -> None:
    assert paired([row("/o")], [row("/n")]) == [("/o", "/n")]


def test_nothing_moves_across_cameras_entries_or_contents() -> None:
    kept = [row("/o")]
    for other in (row("/n", camera="B"), row("/n", sequence="b"), row("/n", uuid="v")):
        assert paired(kept, [other]) == []


def test_a_blank_uuid_names_no_content() -> None:
    assert paired([row("/o", uuid="")], [row("/n", uuid="")]) == []


def test_one_new_row_replaces_one_old_row_in_the_order_of_their_paths() -> None:
    assert paired([row("/p"), row("/o")], [row("/n")]) == [("/o", "/n")]


def test_an_assigned_and_a_derived_old_row_are_not_chosen_between() -> None:
    kept = [row("/o"), row("/p", source="assigned")]
    assert paired(kept, [row("/n")]) == []


def test_a_new_row_keeps_its_own_scale_and_the_old_one_is_named() -> None:
    new = row("/n", scale="0.7")
    assert hand_over(row("/o", scale="0.5"), new, assigned=True) == ("0.7", "0.5")
    assert new["cm_per_pixel"] == "0.7"


def test_a_new_row_without_a_scale_takes_the_old_one() -> None:
    new = row("/n")
    assert hand_over(row("/o", scale="0.5"), new, assigned=True) is None
    assert new["cm_per_pixel"] == "0.5"


def test_the_finding_of_two_scales_names_both_files_and_both_values() -> None:
    note = MediaNote(
        "file_moved", "/n", "/n", ("", "a"), former="/o", scales=("0.7", "0.5")
    )

    (finding,) = media_findings([note], {"/n": "new"}, Path)

    assert finding.source == "new"
    assert "/n replaces /o" in finding.message
    assert "cm_per_pixel 0.7 where the old row had 0.5" in finding.message


def test_a_blank_uuid_has_no_content_key() -> None:
    assert content_key(row("/o")) == (("", "a"), "", "u")
    assert content_key(row("/o", uuid="")) is None


def test_an_unreported_move_is_noted_only_for_two_scales() -> None:
    quiet = moved_rows([row("/o", scale="0.5")], [row("/n")], assigned=True)
    assert moved_notes(quiet, assigned=True, reported=()) == []
    assert quiet[0].new["cm_per_pixel"] == "0.5"
    two = moved_rows([row("/o", scale="0.5")], [row("/n", scale="0.7")], assigned=True)
    (note,) = moved_notes(two, assigned=True, reported=())
    assert (note.former, note.scales) == ("/o", ("0.7", "0.5"))
