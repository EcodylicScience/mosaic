"""A revision of the ``behavior`` series reads as the per-frame arrays of a label file.

One entry of the payload answers the arrays every reader of an ``individual_pair_v1``
file indexes: one label per ids pair and frame, 0 where the scorer saw the individual
without the behavior, and nothing where the entry says nothing or contradicts itself.
Each test names the arrays it expects as ``(frame, id1, id2, label)`` rows.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from mosaic.core.annotations.behavior_events import (
    BehaviorEvent,
    BehaviorIndividual,
)
from mosaic.core.label_intervals import segments_from_npz
from mosaic.core.multi_label import MultiLabelFile
from mosaic.core.pipeline import label_series_index
from mosaic.core.pipeline.label_series_index import LabelSeriesTamperedError
from mosaic.core.revision_labels import (
    CategoriesRead,
    EntryLosses,
    RevisionLabels,
    categories_read,
    entry_losses,
    open_label_arrays,
    selected_categories,
)
from tests.helpers import (
    BEHAVIOR_ETHOGRAM,
    CHASE,
    FLINCH,
    FOLLOW,
    GROOM,
    HUDDLE,
    NUDGE,
    REST,
    REVISION_ETHOGRAM,
    SECOND_VARIANT,
    SNIFF,
    event_set,
    linked_individual,
    make_dataset,
    revision_source,
    scored_event,
    write_revision,
)

type Row = tuple[int, int, int, int]


def _table(arrays: Mapping[str, NDArray[np.generic]]) -> list[Row]:
    """The entries as ``(frame, id1, id2, label)`` rows, in the order they are stored."""
    frames: list[int] = arrays["frames"].tolist()
    labels: list[int] = arrays["labels"].tolist()
    ids: list[list[int]] = arrays["individual_ids"].tolist()
    return [
        (frame, pair[0], pair[1], label)
        for frame, pair, label in zip(frames, ids, labels, strict=True)
    ]


def _expected(*groups: Sequence[Row]) -> list[Row]:
    """*groups* joined and ordered by frame and ids, as the opener stores them."""
    return sorted(row for group in groups for row in group)


def _rows(
    frames: range | Sequence[int], first: int, second: int, label: int
) -> list[Row]:
    return [(frame, first, second, label) for frame in frames]


def _segments(arrays: Mapping[str, NDArray[np.generic]]) -> list[tuple[int, ...]]:
    """``(start, end, label, individual, partner)`` of each segment, in stored order."""
    columns: list[list[int]] = [
        arrays[key].tolist()
        for key in (
            "seg_start_frame",
            "seg_end_frame",
            "seg_label",
            "seg_individual",
            "seg_partner",
        )
    ]
    return list(zip(*columns, strict=True))


def _read_of(
    source: RevisionLabels,
    *,
    mask: Sequence[int] | None = None,
    behavior: str | None = None,
) -> CategoriesRead:
    """The categories a run reads of *source*, as its resolution would answer."""
    return categories_read(
        REVISION_ETHOGRAM,
        source.categories,
        label_format=source.label_format,
        remap=source.remap,
        mask=mask,
        behavior=behavior,
    )


# --- Classes: none inside a span, the category on its frames, -1 elsewhere --------


def test_the_arrays_of_an_entry_hold_what_a_converted_file_holds(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(3, 9))],
        [scored_event(1, GROOM, 5, 6), scored_event(1, FLINCH, 4, 4)],
    )

    arrays = open_label_arrays(source)

    assert _table(arrays) == _expected(
        _rows([3, 4], 10, -1, 0),
        _rows([5, 6], 10, -1, GROOM),
        _rows([7, 8, 9], 10, -1, 0),
    ), "the point event leaves frame 4 as none, and 2 and 10 are not scored"
    assert str(arrays["label_format"]) == "individual_pair_v1"
    assert arrays["label_ids"].tolist() == [
        0,
        CHASE,
        FOLLOW,
        NUDGE,
        GROOM,
        REST,
        HUDDLE,
        SNIFF,
    ]
    assert arrays["label_names"].tolist() == [
        "none",
        "chase",
        "follow",
        "nudge",
        "groom",
        "rest",
        "huddle",
        "sniff",
    ]
    assert int(arrays["background_id"]) == -1
    assert float(arrays["fps"]) == 25.0
    assert arrays["frames"].dtype == np.int64
    assert arrays["labels"].dtype == np.int32
    assert arrays["individual_ids"].dtype == np.int64
    assert arrays["individual_ids"].shape == (7, 2)


def test_an_unselected_category_inside_a_span_reads_as_none(tmp_path: Path) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(3, 6))],
        [scored_event(1, GROOM, 4, 5), scored_event(1, REST, 6, 6)],
        categories=(REST,),
    )

    arrays = open_label_arrays(source)

    assert _table(arrays) == _expected(
        _rows([3, 4, 5], 10, -1, 0), _rows([6], 10, -1, REST)
    )
    assert arrays["label_ids"].tolist() == [0, REST]
    assert arrays["label_names"].tolist() == ["none", "rest"]
    assert _segments(arrays) == [(6, 7, REST, 10, -1)], "an unselected event has none"


def test_the_scored_span_is_an_individual_s_alone_and_a_pair_needs_a_linked_partner(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [
            linked_individual(1, 10, 11, scored=(0, 1)),
            linked_individual(2, 20),
            linked_individual(3, 30, variant=SECOND_VARIANT),
        ],
        [
            scored_event(1, GROOM, 0, 0),
            scored_event(1, CHASE, 50, 50, partner=2),
            scored_event(1, CHASE, 51, 51, partner=3),
        ],
    )

    arrays = open_label_arrays(source)

    assert _table(arrays) == _expected(
        _rows([0], 10, -1, GROOM),
        _rows([0], 11, -1, GROOM),
        _rows([1], 10, -1, 0),
        _rows([1], 11, -1, 0),
        _rows([0, 1], 10, 20, 0),
        _rows([0, 1], 11, 20, 0),
        _rows([50], 10, 20, CHASE),
        _rows([50], 11, 20, CHASE),
    ), "no row names object 30, whose individual has no link in this variant"
    assert entry_losses(source, read=_read_of(source)) == EntryLosses(
        unlinked_events=1, self_partner_events=0, overlap_frames=0, mapped_events=2
    )


# --- Overlaps ---------------------------------------------------------------------


def test_two_selected_categories_on_one_frame_write_nothing_and_count_once(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 12)), linked_individual(2, 20)],
        [
            scored_event(1, CHASE, 0, 9, partner=2),
            scored_event(1, FOLLOW, 5, 12, partner=2),
        ],
    )

    arrays = open_label_arrays(source)

    assert _table(arrays) == _expected(
        _rows(range(13), 10, -1, 0),
        _rows(range(0, 5), 10, 20, CHASE),
        _rows(range(10, 13), 10, 20, FOLLOW),
    ), "frames 5 to 9 hold two categories, so they have no entry and read -1"
    assert entry_losses(source, read=_read_of(source)).overlap_frames == 5


def test_an_overlap_of_a_symmetrical_pair_counts_once_for_both_directions(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [
            linked_individual(1, 10, scored=(0, 6)),
            linked_individual(2, 20, scored=(0, 6)),
        ],
        [
            scored_event(1, HUDDLE, 0, 4, partner=2),
            scored_event(2, SNIFF, 2, 6, partner=1),
        ],
    )

    arrays = open_label_arrays(source)

    assert _table(arrays) == _expected(
        _rows(range(7), 10, -1, 0),
        _rows(range(7), 20, -1, 0),
        _rows([0, 1], 10, 20, HUDDLE),
        _rows([0, 1], 20, 10, HUDDLE),
        _rows([5, 6], 10, 20, SNIFF),
        _rows([5, 6], 20, 10, SNIFF),
    )
    assert entry_losses(source, read=_read_of(source)).overlap_frames == 3, (
        "(10, 20) and (20, 10) are one pair"
    )


def test_an_overlap_across_two_fragments_of_one_individual_counts_once(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, 11, scored=(0, 5))],
        [scored_event(1, GROOM, 0, 3), scored_event(1, REST, 2, 5)],
    )

    arrays = open_label_arrays(source)

    assert _table(arrays) == _expected(
        _rows([0, 1], 10, -1, GROOM),
        _rows([0, 1], 11, -1, GROOM),
        _rows([4, 5], 10, -1, REST),
        _rows([4, 5], 11, -1, REST),
    )
    assert entry_losses(source, read=_read_of(source)).overlap_frames == 2, (
        "frames 2 and 3, not objects"
    )


def test_a_mirrored_entry_takes_part_in_the_overlap(tmp_path: Path) -> None:
    source = revision_source(
        tmp_path,
        [
            linked_individual(1, 10, scored=(0, 6)),
            linked_individual(2, 20, scored=(0, 6)),
        ],
        [
            scored_event(1, HUDDLE, 0, 4, partner=2),
            scored_event(2, CHASE, 2, 6, partner=1),
        ],
    )

    arrays = open_label_arrays(source)

    assert _table(arrays) == _expected(
        _rows(range(7), 10, -1, 0),
        _rows(range(7), 20, -1, 0),
        _rows(range(5), 10, 20, HUDDLE),
        _rows([5, 6], 10, 20, 0),
        _rows([0, 1], 20, 10, HUDDLE),
        _rows([5, 6], 20, 10, CHASE),
    ), "frames 2 to 4 of (20, 10) hold the mirror of the huddle and the chase"
    assert entry_losses(source, read=_read_of(source)).overlap_frames == 3


def test_categories_that_remap_joins_do_not_overlap_and_the_key_is_written(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 7)), linked_individual(2, 20)],
        [
            scored_event(1, CHASE, 0, 4, partner=2),
            scored_event(1, FOLLOW, 3, 7, partner=2),
        ],
        remap={CHASE: FOLLOW},
    )

    arrays = open_label_arrays(source)

    assert _table(arrays) == _expected(
        _rows(range(8), 10, -1, 0),
        _rows(range(0, 5), 10, 20, CHASE),
        _rows(range(5, 8), 10, 20, FOLLOW),
    ), "frames 3 and 4 hold 11 and 12, which remap sends to 12; the key 11 is written"
    assert entry_losses(source, read=_read_of(source)).overlap_frames == 0
    assert arrays["label_ids"].tolist()[1:3] == [CHASE, FOLLOW]
    assert [row[2] for row in _segments(arrays)] == [CHASE, FOLLOW], (
        "a segment keeps the event's own category"
    )


def test_a_merge_writes_the_key_and_not_the_lower_id(tmp_path: Path) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 4)), linked_individual(2, 20)],
        [
            scored_event(1, FOLLOW, 0, 4, partner=2),
            scored_event(1, NUDGE, 2, 4, partner=2),
        ],
        remap={NUDGE: FOLLOW},
    )

    arrays = open_label_arrays(source)

    assert _table(arrays) == _expected(
        _rows(range(5), 10, -1, 0),
        _rows([0, 1], 10, 20, FOLLOW),
        _rows([2, 3, 4], 10, 20, NUDGE),
    )
    assert entry_losses(source, read=_read_of(source)).overlap_frames == 0


def test_a_merge_of_two_keys_writes_the_lowest(tmp_path: Path) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 3)), linked_individual(2, 20)],
        [
            scored_event(1, CHASE, 0, 3, partner=2),
            scored_event(1, FOLLOW, 2, 3, partner=2),
        ],
        remap={CHASE: NUDGE, FOLLOW: NUDGE},
    )

    arrays = open_label_arrays(source)

    assert _table(arrays) == _expected(
        _rows(range(4), 10, -1, 0), _rows(range(4), 10, 20, CHASE)
    ), "frames 2 and 3 hold 11 and 12, both keys of 13"


def test_a_remap_onto_none_beside_another_category_is_an_overlap(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 5)), linked_individual(2, 20)],
        [
            scored_event(1, CHASE, 0, 3, partner=2),
            scored_event(1, FOLLOW, 2, 5, partner=2),
        ],
        remap={CHASE: 0},
    )

    arrays = open_label_arrays(source)

    assert _table(arrays) == _expected(
        _rows(range(6), 10, -1, 0),
        _rows([0, 1], 10, 20, CHASE),
        _rows([4, 5], 10, 20, FOLLOW),
    ), "frames 2 and 3 hold the ids 0 and 12 after remap"
    assert entry_losses(source, read=_read_of(source)).overlap_frames == 2


def test_an_unselected_category_does_not_overlap_and_its_events_are_not_counted(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 5)), linked_individual(2, 20)],
        [
            scored_event(1, CHASE, 0, 3, partner=2),
            scored_event(1, FOLLOW, 2, 5, partner=1),
            scored_event(1, NUDGE, 4, 4, partner=2),
        ],
        categories=(CHASE,),
    )

    arrays = open_label_arrays(source)

    assert _table(arrays) == _expected(
        _rows(range(6), 10, -1, 0),
        _rows(range(4), 10, 20, CHASE),
        _rows([4, 5], 10, 20, 0),
    )
    assert entry_losses(source, read=_read_of(source)) == EntryLosses(
        unlinked_events=0, self_partner_events=0, overlap_frames=0, mapped_events=1
    ), "the self-partner event of an unselected category is not one the run reads"


# --- Individuals: events left out -------------------------------------------------


def test_unlinked_and_self_partner_events_are_left_out_and_counted(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [
            linked_individual(1, 10, scored=(0, 3)),
            linked_individual(2, 20),
            linked_individual(3, 30, variant=SECOND_VARIANT),
        ],
        [
            scored_event(1, CHASE, 0, 1, partner=1),
            scored_event(1, CHASE, 2, 2, partner=2),
            scored_event(1, FOLLOW, 3, 3, partner=3),
            scored_event(3, GROOM, 0, 0),
        ],
    )

    arrays = open_label_arrays(source)

    assert _table(arrays) == _expected(
        _rows(range(4), 10, -1, 0),
        _rows([0, 1, 3], 10, 20, 0),
        _rows([2], 10, 20, CHASE),
    )
    assert _segments(arrays) == [(2, 3, CHASE, 10, 20)]
    assert entry_losses(source, read=_read_of(source)) == EntryLosses(
        unlinked_events=2, self_partner_events=1, overlap_frames=0, mapped_events=1
    )


def test_a_link_in_another_tracks_variant_is_not_read(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "52", name="project")
    saved = write_revision(ds, "7", event_set())
    source = RevisionLabels(
        payload=saved.path,
        key="7",
        revision=saved.revision,
        digest=saved.digest,
        entry=("", "day1-cage3"),
        tracks_run_id=SECOND_VARIANT,
        categories=selected_categories(BEHAVIOR_ETHOGRAM, None),
        remap=None,
        label_format="individual_pair_v1",
    )

    arrays = open_label_arrays(source)

    assert _table(arrays) == _rows(range(100, 161), 3, -1, 0), (
        "only individual 21 is linked in this variant, and only by object 3"
    )
    assert arrays["seg_start_frame"].size == 0
    assert entry_losses(source, read=_read_of(source)) == EntryLosses(
        unlinked_events=3, self_partner_events=0, overlap_frames=0, mapped_events=0
    ), "the point event is not one the run reads"


# --- Segments ---------------------------------------------------------------------


def test_a_symmetrical_event_has_a_segment_in_each_direction(tmp_path: Path) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10), linked_individual(2, 20)],
        [scored_event(1, HUDDLE, 2, 4, partner=2)],
    )

    arrays = open_label_arrays(source)

    assert _segments(arrays) == [(2, 5, HUDDLE, 10, 20), (2, 5, HUDDLE, 20, 10)]
    assert _table(arrays) == _expected(
        _rows(range(2, 5), 10, 20, HUDDLE), _rows(range(2, 5), 20, 10, HUDDLE)
    )


def test_an_overlapping_event_keeps_a_segment_for_each_linked_object(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, 11, scored=(0, 6)), linked_individual(2, 20)],
        [
            scored_event(1, CHASE, 0, 4, partner=2),
            scored_event(1, FOLLOW, 3, 6, partner=2),
        ],
    )

    arrays = open_label_arrays(source)

    assert _segments(arrays) == [
        (0, 5, CHASE, 10, 20),
        (0, 5, CHASE, 11, 20),
        (3, 7, FOLLOW, 10, 20),
        (3, 7, FOLLOW, 11, 20),
    ]
    segments = segments_from_npz(arrays)
    assert segments is not None and len(segments) == 4


def test_bouts_that_touch_stay_apart_in_the_segments_and_merge_in_the_frames(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10)],
        [scored_event(1, GROOM, 0, 3), scored_event(1, GROOM, 4, 8)],
    )

    arrays = open_label_arrays(source)

    assert _segments(arrays) == [(0, 4, GROOM, 10, -1), (4, 9, GROOM, 10, -1)]
    assert _table(arrays) == _rows(range(9), 10, -1, GROOM)


# --- One seam: files, the digest, the selection -----------------------------------


def test_a_path_and_a_string_answer_the_arrays_of_the_file(tmp_path: Path) -> None:
    path = tmp_path / "labels.npz"
    np.savez(
        path,
        frames=np.array([0, 1, 2], dtype=np.int64),
        labels=np.array([1, 1, 0], dtype=np.int32),
        individual_ids=np.array([[1, -1]] * 3, dtype=np.int64),
        label_names=np.array(["rest", "run"]),
        fps=np.float64(30.0),
    )

    from_path = open_label_arrays(path)
    from_string = open_label_arrays(str(path))

    assert (
        set(from_path)
        == set(from_string)
        == {
            "frames",
            "labels",
            "individual_ids",
            "label_names",
            "fps",
        }
    )
    for key, value in from_path.items():
        assert np.array_equal(value, from_string[key])
    assert from_path["frames"].tolist() == [0, 1, 2]
    assert from_path["label_names"].tolist() == ["rest", "run"]


def test_a_file_with_an_object_array_reads_only_when_pickles_are_allowed(
    tmp_path: Path,
) -> None:
    path = tmp_path / "labels.npz"
    np.savez(
        path,
        frames=np.array([0], dtype=np.int64),
        label_names=np.array(["rest", "run"], dtype=object),
    )

    with pytest.raises(ValueError, match="allow_pickle"):
        _ = open_label_arrays(path)["label_names"]
    with pytest.raises(ValueError, match="allow_pickle"):
        _ = open_label_arrays(str(path), allow_pickle=False)["label_names"]
    allowed = open_label_arrays(path, allow_pickle=True)

    assert allowed["label_names"].tolist() == ["rest", "run"]


def test_an_object_array_that_no_reader_indexes_is_never_loaded(
    tmp_path: Path,
) -> None:
    path = tmp_path / "labels.npz"
    np.savez(
        path,
        frames=np.array([0, 1], dtype=np.int64),
        label_names=np.array(["rest", "run"], dtype=object),
    )

    arrays = open_label_arrays(path)

    assert sorted(arrays) == ["frames", "label_names"]
    assert "label_names" in arrays
    assert len(arrays) == 2
    assert arrays["frames"].tolist() == [0, 1]
    with pytest.raises(KeyError):
        _ = arrays["labels"]


def test_a_revision_reads_whatever_the_pickle_flag_says(tmp_path: Path) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 2))],
        [scored_event(1, GROOM, 1, 1)],
    )

    assert _table(open_label_arrays(source, allow_pickle=True)) == _table(
        open_label_arrays(source)
    )


def test_a_changed_payload_is_refused_with_its_place_in_the_series(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 2))],
        [scored_event(1, GROOM, 1, 1)],
    )
    open_label_arrays(source)

    source.payload.write_bytes(source.payload.read_bytes() + b"\n")

    with pytest.raises(LabelSeriesTamperedError) as raised:
        open_label_arrays(source)
    assert raised.value.path == "labels_raw/behavior/7/rev1/events.mosaic.json"


def test_the_payload_is_hashed_once_across_opens_of_an_unchanged_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 2))],
        [scored_event(1, GROOM, 1, 1)],
    )
    hashed: list[Path] = []
    measure = label_series_index.file_digest

    def counting(path: Path, **keywords: int) -> str:
        hashed.append(path)
        return measure(path, **keywords)

    monkeypatch.setattr(label_series_index, "file_digest", counting)

    for _ in range(3):
        _ = open_label_arrays(source)
    assert hashed == [source.payload]

    source.payload.write_bytes(source.payload.read_bytes() + b"\n")
    with pytest.raises(LabelSeriesTamperedError):
        _ = open_label_arrays(source)
    assert hashed == [source.payload, source.payload]


def test_a_refused_payload_is_hashed_again_on_every_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 2))],
        [scored_event(1, GROOM, 1, 1)],
    )
    source.payload.write_bytes(source.payload.read_bytes() + b"\n")
    hashed: list[Path] = []
    measure = label_series_index.file_digest

    def counting(path: Path, **keywords: int) -> str:
        hashed.append(path)
        return measure(path, **keywords)

    monkeypatch.setattr(label_series_index, "file_digest", counting)

    for _ in range(2):
        with pytest.raises(LabelSeriesTamperedError):
            _ = open_label_arrays(source)

    assert len(hashed) == 2


def test_an_entry_the_payload_lacks_is_refused(tmp_path: Path) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 2))],
        [scored_event(1, GROOM, 1, 1)],
    )
    other = RevisionLabels(
        payload=source.payload,
        key=source.key,
        revision=source.revision,
        digest=source.digest,
        entry=("g", "elsewhere"),
        tracks_run_id=source.tracks_run_id,
        categories=source.categories,
        remap=None,
        label_format="individual_pair_v1",
    )

    with pytest.raises(ValueError, match="elsewhere"):
        open_label_arrays(other)


def test_the_selection_defaults_to_every_interval_category_ascending() -> None:
    assert selected_categories(REVISION_ETHOGRAM, None) == (
        CHASE,
        FOLLOW,
        NUDGE,
        GROOM,
        REST,
        HUDDLE,
        SNIFF,
    )
    assert selected_categories(REVISION_ETHOGRAM, (REST, CHASE)) == (CHASE, REST)


@pytest.mark.parametrize(
    ("selection", "reason"),
    [
        pytest.param((FLINCH,), "point", id="a point category"),
        pytest.param((CHASE, 99), "99", id="an id the ethogram never held"),
    ],
)
def test_a_selection_outside_the_interval_categories_is_refused(
    selection: tuple[int, ...], reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        selected_categories(REVISION_ETHOGRAM, selection)


def test_the_opener_refuses_a_selection_the_ethogram_does_not_hold(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 2))],
        [scored_event(1, GROOM, 1, 1)],
    )
    point = RevisionLabels(
        payload=source.payload,
        key=source.key,
        revision=source.revision,
        digest=source.digest,
        entry=source.entry,
        tracks_run_id=source.tracks_run_id,
        categories=(FLINCH,),
        remap=None,
        label_format="individual_pair_v1",
    )

    with pytest.raises(ValueError, match="point"):
        open_label_arrays(point)
    with pytest.raises(ValueError, match="point"):
        entry_losses(point, read=CategoriesRead(events=(), names_only=()))


# --- The multi-label reading: bouts and scored ranges -----------------------------

type Interval = tuple[int, int, int, int, int]
"""``(label, individual, target, start, end)`` of a bout or a scored range."""


def _multi(
    tmp_path: Path,
    individuals: Sequence[BehaviorIndividual],
    events: Sequence[BehaviorEvent],
    *,
    categories: tuple[int, ...] | None = None,
    remap: Mapping[int, int] | None = None,
) -> RevisionLabels:
    return revision_source(
        tmp_path,
        individuals,
        events,
        categories=categories,
        remap=remap,
        label_format="multi_label_v1",
    )


def _bouts(arrays: Mapping[str, NDArray[np.generic]]) -> list[Interval]:
    return _intervals(arrays, "seg_label", "seg_individual", "seg_target", "seg_")


def _scored(arrays: Mapping[str, NDArray[np.generic]]) -> list[Interval]:
    return _intervals(
        arrays, "scored_label", "scored_individual", "scored_target", "scored_"
    )


def _intervals(
    arrays: Mapping[str, NDArray[np.generic]],
    label: str,
    individual: str,
    target: str,
    prefix: str,
) -> list[Interval]:
    columns: list[list[int]] = [
        arrays[key].tolist()
        for key in (
            label,
            individual,
            target,
            f"{prefix}start_frame",
            f"{prefix}end_frame",
        )
    ]
    return sorted(zip(*columns, strict=True))


def _file(arrays: Mapping[str, NDArray[np.generic]]) -> MultiLabelFile:
    """The ``multi_label_v1`` file an answer of the opener constructs."""
    return MultiLabelFile(
        group=str(arrays["group"]),
        sequence=str(arrays["sequence"]),
        label_ids=arrays["label_ids"].astype(np.int32),
        label_names=arrays["label_names"].astype(np.str_),
        seg_start_frame=arrays["seg_start_frame"].astype(np.int64),
        seg_end_frame=arrays["seg_end_frame"].astype(np.int64),
        seg_label=arrays["seg_label"].astype(np.int32),
        seg_individual=arrays["seg_individual"].astype(np.int64),
        seg_target=arrays["seg_target"].astype(np.int64),
        scored_individual=arrays["scored_individual"].astype(np.int64),
        scored_target=arrays["scored_target"].astype(np.int64),
        scored_label=arrays["scored_label"].astype(np.int32),
        scored_start_frame=arrays["scored_start_frame"].astype(np.int64),
        scored_end_frame=arrays["scored_end_frame"].astype(np.int64),
        source=None,
    )


def test_the_answer_names_the_entry_and_the_selection_and_constructs_a_file(
    tmp_path: Path,
) -> None:
    source = _multi(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 9)), linked_individual(2, 20)],
        [scored_event(1, CHASE, 2, 4, partner=2), scored_event(1, FLINCH, 3, 3)],
        categories=(GROOM, CHASE),
    )

    arrays = open_label_arrays(source)

    assert set(arrays) == {
        "label_format",
        "group",
        "sequence",
        "label_ids",
        "label_names",
        "seg_start_frame",
        "seg_end_frame",
        "seg_label",
        "seg_individual",
        "seg_target",
        "scored_individual",
        "scored_target",
        "scored_label",
        "scored_start_frame",
        "scored_end_frame",
    }
    assert str(arrays["label_format"]) == "multi_label_v1"
    assert str(arrays["group"]) == "g"
    assert str(arrays["sequence"]) == "s"
    assert arrays["label_ids"].tolist() == [CHASE, GROOM], "ascending, and no 0"
    assert arrays["label_names"].tolist() == ["chase", "groom"]
    assert arrays["label_ids"].dtype == np.int32
    assert arrays["seg_start_frame"].dtype == np.int64
    assert _bouts(arrays) == [(CHASE, 10, 20, 2, 5)], "the end is one past the event"
    file = _file(arrays)
    assert file.n_frames == 10


def test_overlapping_bouts_both_stay_and_nothing_is_left_unlabeled(
    tmp_path: Path,
) -> None:
    source = _multi(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 9)), linked_individual(2, 20)],
        [
            scored_event(1, CHASE, 0, 5, partner=2),
            scored_event(1, FOLLOW, 3, 8, partner=2),
        ],
        categories=(CHASE, FOLLOW),
    )

    arrays = open_label_arrays(source)

    assert _bouts(arrays) == [(CHASE, 10, 20, 0, 6), (FOLLOW, 10, 20, 3, 9)]
    assert _scored(arrays) == [(CHASE, 10, 20, 0, 10), (FOLLOW, 10, 20, 0, 10)]
    _ = _file(arrays)
    assert entry_losses(source, read=_read_of(source)) == EntryLosses(
        unlinked_events=0, self_partner_events=0, overlap_frames=0, mapped_events=2
    )


def test_a_mirrored_bout_is_scored_for_its_own_triple(tmp_path: Path) -> None:
    source = _multi(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 9)), linked_individual(2, 20)],
        [scored_event(1, HUDDLE, 2, 4, partner=2)],
        categories=(HUDDLE,),
    )

    arrays = open_label_arrays(source)

    assert _bouts(arrays) == [(HUDDLE, 10, 20, 2, 5), (HUDDLE, 20, 10, 2, 5)]
    assert _scored(arrays) == [(HUDDLE, 10, 20, 0, 10), (HUDDLE, 20, 10, 2, 5)], (
        "individual 2 has no span, so only its mirrored bout is scored"
    )
    _ = _file(arrays)


def test_a_bout_outside_its_individual_s_span_is_scored_for_its_triple(
    tmp_path: Path,
) -> None:
    source = _multi(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 9)), linked_individual(2, 20)],
        [scored_event(1, CHASE, 30, 32, partner=2), scored_event(1, GROOM, 40, 41)],
        categories=(CHASE, GROOM),
    )

    arrays = open_label_arrays(source)

    assert _scored(arrays) == [
        (CHASE, 10, 20, 0, 10),
        (CHASE, 10, 20, 30, 33),
        (GROOM, 10, -1, 0, 10),
        (GROOM, 10, -1, 40, 42),
    ]
    _ = _file(arrays)


def test_the_ranges_of_one_triple_merge_where_they_overlap_or_touch(
    tmp_path: Path,
) -> None:
    source = _multi(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 9)), linked_individual(2, 20)],
        [
            scored_event(1, CHASE, 5, 14, partner=2),
            scored_event(1, CHASE, 15, 20, partner=2),
            scored_event(1, CHASE, 40, 41, partner=2),
        ],
        categories=(CHASE,),
    )

    arrays = open_label_arrays(source)

    assert _bouts(arrays) == [
        (CHASE, 10, 20, 5, 15),
        (CHASE, 10, 20, 15, 21),
        (CHASE, 10, 20, 40, 42),
    ], "bouts that touch stay apart"
    assert _scored(arrays) == [(CHASE, 10, 20, 0, 21), (CHASE, 10, 20, 40, 42)]
    _ = _file(arrays)


def test_an_individual_scope_category_is_scored_without_a_partner(
    tmp_path: Path,
) -> None:
    source = _multi(
        tmp_path,
        [
            linked_individual(1, 10, 11, scored=(0, 4)),
            linked_individual(2, 20, scored=(2, 3)),
        ],
        [scored_event(1, GROOM, 1, 2), scored_event(2, CHASE, 2, 2, partner=1)],
        categories=(CHASE, GROOM),
    )

    arrays = open_label_arrays(source)

    assert _bouts(arrays) == [
        (CHASE, 20, 10, 2, 3),
        (CHASE, 20, 11, 2, 3),
        (GROOM, 10, -1, 1, 3),
        (GROOM, 11, -1, 1, 3),
    ]
    assert _scored(arrays) == [
        (CHASE, 10, 20, 0, 5),
        (CHASE, 11, 20, 0, 5),
        (CHASE, 20, 10, 2, 4),
        (CHASE, 20, 11, 2, 4),
        (GROOM, 10, -1, 0, 5),
        (GROOM, 11, -1, 0, 5),
        (GROOM, 20, -1, 2, 4),
    ]
    _ = _file(arrays)


def test_unlinked_and_self_partner_events_write_no_bout_and_are_counted(
    tmp_path: Path,
) -> None:
    source = _multi(
        tmp_path,
        [
            linked_individual(1, 10, scored=(0, 3)),
            linked_individual(2, 20),
            linked_individual(3, 30, variant=SECOND_VARIANT),
        ],
        [
            scored_event(1, CHASE, 0, 1, partner=1),
            scored_event(1, CHASE, 2, 2, partner=2),
            scored_event(1, FOLLOW, 3, 3, partner=3),
            scored_event(3, GROOM, 0, 0),
            scored_event(1, GROOM, 0, 3),
            scored_event(1, REST, 1, 2),
        ],
        categories=(CHASE, FOLLOW, GROOM),
    )

    arrays = open_label_arrays(source)

    assert _bouts(arrays) == [(CHASE, 10, 20, 2, 3), (GROOM, 10, -1, 0, 4)]
    assert entry_losses(source, read=_read_of(source)) == EntryLosses(
        unlinked_events=2, self_partner_events=1, overlap_frames=0, mapped_events=2
    )


def test_a_changed_payload_is_refused_in_the_multi_label_reading_too(
    tmp_path: Path,
) -> None:
    source = _multi(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 2))],
        [scored_event(1, GROOM, 1, 1)],
    )
    source.payload.write_bytes(source.payload.read_bytes() + b"\n")

    with pytest.raises(LabelSeriesTamperedError):
        open_label_arrays(source)


# --- The categories a run reads ---------------------------------------------------

INTERVALS = (CHASE, FOLLOW, NUDGE, GROOM, REST, HUDDLE, SNIFF)


def _read(
    *,
    selection: tuple[int, ...] | None = None,
    remap: Mapping[int, int] | None = None,
    mask: Sequence[int] | None = None,
    behavior: str | None = None,
    label_format: Literal["individual_pair_v1", "multi_label_v1"] = "multi_label_v1",
) -> CategoriesRead:
    return categories_read(
        REVISION_ETHOGRAM,
        selection,
        label_format=label_format,
        remap=remap,
        mask=mask,
        behavior=behavior,
    )


def test_an_unset_selection_and_the_full_selection_read_the_same_categories() -> None:
    assert _read() == _read(selection=INTERVALS[::-1])
    assert _read().events == INTERVALS
    assert _read().names_only == ()


def test_the_per_frame_reading_reads_every_selected_category() -> None:
    read = _read(
        selection=(CHASE, FOLLOW, GROOM),
        remap={CHASE: FOLLOW},
        mask=[FOLLOW],
        behavior="groom",
        label_format="individual_pair_v1",
    )

    assert read == CategoriesRead(events=(CHASE, FOLLOW, GROOM), names_only=())


def test_a_masked_category_is_not_read() -> None:
    read = _read(mask=[GROOM, SNIFF])

    assert read.events == (CHASE, FOLLOW, NUDGE, REST, HUDDLE)
    assert read.names_only == ()


def test_a_behavior_narrows_the_reading_to_the_categories_of_its_column() -> None:
    assert _read(behavior="chase") == CategoriesRead(events=(CHASE,), names_only=())
    assert _read(behavior="chase", remap={FOLLOW: CHASE}) == CategoriesRead(
        events=(CHASE, FOLLOW), names_only=()
    )
    assert _read(behavior="follow", remap={FOLLOW: CHASE}) == CategoriesRead(
        events=(), names_only=()
    ), "a remapped id keeps no column of its own"
    assert _read(behavior="chase", mask=[CHASE]) == CategoriesRead(
        events=(), names_only=()
    ), "a masked category with no key sent to it has no column"


def test_a_masked_remap_target_is_read_for_its_name_alone() -> None:
    read = _read(selection=(CHASE, FOLLOW, GROOM), remap={CHASE: FOLLOW}, mask=[FOLLOW])

    assert read == CategoriesRead(events=(CHASE, GROOM), names_only=(FOLLOW,))
    assert _read(
        selection=(CHASE, FOLLOW, GROOM),
        remap={CHASE: FOLLOW},
        mask=[FOLLOW],
        behavior="follow",
    ) == CategoriesRead(events=(CHASE,), names_only=(FOLLOW,))
    assert _read(
        selection=(CHASE, FOLLOW, GROOM),
        remap={CHASE: FOLLOW},
        mask=[FOLLOW],
        behavior="groom",
    ) == CategoriesRead(events=(GROOM,), names_only=())


def test_a_remap_target_outside_the_selection_is_not_read() -> None:
    read = _read(selection=(CHASE, GROOM), remap={CHASE: FOLLOW}, mask=[FOLLOW])

    assert read == CategoriesRead(events=(CHASE, GROOM), names_only=())


def test_the_counts_leave_out_a_category_read_for_its_name_alone(
    tmp_path: Path,
) -> None:
    selection = (CHASE, FOLLOW)
    remap = {CHASE: FOLLOW}
    source = _multi(
        tmp_path,
        [
            linked_individual(1, 10, scored=(0, 3)),
            linked_individual(2, 20),
            linked_individual(3, 30, variant=SECOND_VARIANT),
        ],
        [
            scored_event(1, CHASE, 0, 0, partner=3),
            scored_event(1, FOLLOW, 1, 1, partner=3),
            scored_event(1, FOLLOW, 2, 2, partner=1),
            scored_event(1, FOLLOW, 3, 3, partner=2),
        ],
        categories=selection,
        remap=remap,
    )
    read = categories_read(
        REVISION_ETHOGRAM,
        selection,
        label_format="multi_label_v1",
        remap=remap,
        mask=[FOLLOW],
        behavior=None,
    )

    assert read.events == (CHASE,)
    assert read.names_only == (FOLLOW,)
    assert entry_losses(source, read=read) == EntryLosses(
        unlinked_events=1, self_partner_events=0, overlap_frames=0, mapped_events=0
    )
    nothing = CategoriesRead(events=(), names_only=())
    assert entry_losses(source, read=nothing) == EntryLosses(
        unlinked_events=0, self_partner_events=0, overlap_frames=0, mapped_events=0
    )
    everything = CategoriesRead(events=selection, names_only=())
    assert entry_losses(source, read=everything) == EntryLosses(
        unlinked_events=2, self_partner_events=1, overlap_frames=0, mapped_events=1
    ), "the reading decides what is counted"
    assert len(open_label_arrays(source)["seg_label"]) == 1, (
        "the file still holds the bout of the category read for its name alone"
    )


def test_the_per_frame_reading_counts_every_selected_category_whatever_is_read(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 3))],
        [
            scored_event(1, CHASE, 0, 0, partner=1),
            scored_event(1, FOLLOW, 1, 1, partner=1),
        ],
        categories=(CHASE, FOLLOW),
    )

    nothing = CategoriesRead(events=(), names_only=())

    assert entry_losses(source, read=nothing) == entry_losses(
        source, read=_read_of(source)
    )
    assert entry_losses(source, read=nothing).self_partner_events == 2


def test_an_entry_loses_something_when_any_count_is_above_zero() -> None:
    kept = EntryLosses(
        unlinked_events=0, self_partner_events=0, overlap_frames=0, mapped_events=3
    )

    assert not kept.any_lost
    assert replace(kept, unlinked_events=1).any_lost
    assert replace(kept, self_partner_events=1).any_lost
    assert replace(kept, overlap_frames=1).any_lost
