"""The labeled rows of a label file that no prediction row covers.

``unpredicted_label_rows`` enumerates the keys a label file labels, in the row
space of a prediction table, and keeps those that no row of the table matches by
the rule ``labels_for_rows`` aligns by. A scorer counts them as misses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from mosaic.core.evaluation import select_scored_rows
from mosaic.core.helpers import UNLABELED
from mosaic.core.multi_label import MultiLabelRefused
from mosaic.core.pipeline.loading import (
    RowLayout,
    events_for_rows,
    labels_for_rows,
    unpredicted_label_rows,
)
from mosaic.core.pipeline.types import GroundTruthLabelsSource
from tests.helpers import (
    CHASE,
    GROOM,
    linked_individual,
    revision_source,
    scored_event,
    write_converted,
    write_multi_label_labels,
    write_sparse_labels,
)

Event = tuple[int, int, int, int]

PAIR_ROWS = pd.DataFrame(
    {
        "frame": [0, 0, 1, 1],
        "id1": [0, 1, 0, 1],
        "id2": [1, 0, 1, 0],
        "perspective": [0, 1, 0, 1],
    }
)


def _write(tmp_path: Path, events: list[Event], background_id: int = -1) -> Path:
    return write_sparse_labels(tmp_path / "a.npz", events, background_id=background_id)


def _found(
    path: Path,
    df: pd.DataFrame | None,
    layout: RowLayout,
    labels: GroundTruthLabelsSource | None = None,
) -> list[tuple[int, int]]:
    """The ``(frame, label)`` of each uncovered row, in frame order."""
    rows = unpredicted_label_rows(path, labels or GroundTruthLabelsSource(), layout, df)
    return sorted(zip(rows.frames.tolist(), rows.labels.tolist(), strict=True))


def test_a_labeled_pair_frame_with_no_row_is_unpredicted(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        [(0, 0, 1, 1), (0, 1, 0, 1), (1, 0, 1, 0), (1, 1, 0, 0), (2, 0, 1, 1)],
    )

    found = _found(path, PAIR_ROWS, RowLayout.of(PAIR_ROWS))

    assert found == [(2, 1)]


def test_each_labeled_direction_is_its_own_row(tmp_path: Path) -> None:
    path = _write(tmp_path, [(0, 0, 1, 1), (0, 1, 0, 2)])
    one_direction = PAIR_ROWS.iloc[[0]]

    assert _found(path, one_direction, RowLayout.of(one_direction)) == [(0, 2)]


def test_an_int_direction_enumerates_the_labeled_rows_of_that_direction(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, [(0, 0, 1, 1), (0, 1, 0, 2), (3, 0, 1, 1), (3, 1, 0, 2)])
    covered = PAIR_ROWS.iloc[[0, 1]]

    toward_second = RowLayout.of(covered, direction=0)
    toward_first = RowLayout.of(covered, direction=1)

    assert _found(path, covered, toward_second) == [(3, 1)]
    assert _found(path, covered, toward_first) == [(3, 2)]


def test_a_direction_judges_coverage_by_the_rows_of_that_direction(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, [(0, 0, 1, 1)])
    other_direction_only = PAIR_ROWS.iloc[[1]]

    layout = RowLayout.of(other_direction_only, direction=0)

    assert _found(path, other_direction_only, layout) == [(0, 1)]


def test_an_undirected_pair_is_one_row_covered_by_either_direction(
    tmp_path: Path,
) -> None:
    path = _write(
        tmp_path,
        [(0, 0, 1, 1), (0, 1, 0, 1), (2, 0, 1, 2), (2, 1, 0, 2), (4, 0, 1, 1)],
    )
    one_direction = PAIR_ROWS.iloc[[1]]

    rows = unpredicted_label_rows(
        path,
        GroundTruthLabelsSource(),
        RowLayout.of(one_direction, undirected=True),
        one_direction,
    )

    assert sorted(zip(rows.frames.tolist(), rows.labels.tolist())) == [(2, 2), (4, 1)]
    assert rows.n_conflicting == 0


def test_an_undirected_pair_whose_directions_disagree_is_a_conflict(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, [(5, 0, 1, 1), (5, 1, 0, 2), (6, 0, 1, 1), (6, 1, 0, -1)])

    rows = unpredicted_label_rows(
        path,
        GroundTruthLabelsSource(),
        RowLayout.of(PAIR_ROWS, undirected=True),
        PAIR_ROWS,
    )

    assert rows.n_conflicting == 1
    assert list(zip(rows.frames.tolist(), rows.labels.tolist())) == [(6, 1)]


def test_a_pair_labeled_in_one_direction_conflicts_with_the_background_of_the_other(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, [(0, 0, 1, 1), (1, 0, 1, 1)], background_id=0)
    present = PAIR_ROWS.loc[PAIR_ROWS["frame"] == 0]

    covered = unpredicted_label_rows(
        path,
        GroundTruthLabelsSource(),
        RowLayout.of(PAIR_ROWS, undirected=True),
        present,
    )
    scored = labels_for_rows(path, present, GroundTruthLabelsSource())
    scoring = select_scored_rows(
        present.assign(
            group="g",
            sequence="s",
            _label=scored,
            predicted_label=1,
            prob_0=0.5,
            prob_1=0.5,
        ),
        perspective="mean_probabilities",
        prediction_column="predicted_label",
        label_column="_label",
        probability_prefix="prob_",
    )

    assert scoring.n_conflicting == 1
    assert covered.n_conflicting == 1
    assert covered.frames.tolist() == []


def test_a_one_direction_pair_is_no_conflict_when_the_background_is_masked(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, [(1, 0, 1, 1)], background_id=0)
    source = GroundTruthLabelsSource(mask=[0])

    rows = unpredicted_label_rows(
        path, source, RowLayout.of(PAIR_ROWS, undirected=True), None
    )

    assert rows.n_conflicting == 0
    assert list(zip(rows.frames.tolist(), rows.labels.tolist())) == [(1, 1)]


def test_a_one_direction_pair_matching_the_background_is_one_row(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, [(1, 0, 1, 0)], background_id=0)

    rows = unpredicted_label_rows(
        path, GroundTruthLabelsSource(), RowLayout.of(PAIR_ROWS, undirected=True), None
    )

    assert rows.n_conflicting == 0
    assert list(zip(rows.frames.tolist(), rows.labels.tolist())) == [(1, 0)]


def _scored_when_present(
    path: Path, source: GroundTruthLabelsSource
) -> tuple[list[int], int]:
    """The labels and conflicts of the undirected pairs of frame 0 as the scorer meets them."""
    present = PAIR_ROWS.loc[PAIR_ROWS["frame"] == 0]
    scoring = select_scored_rows(
        present.assign(
            group="g",
            sequence="s",
            _label=labels_for_rows(path, present, source),
            predicted_label=1,
            prob_0=0.5,
            prob_1=0.5,
        ),
        perspective="mean_probabilities",
        prediction_column="predicted_label",
        label_column="_label",
        probability_prefix="prob_",
    )
    labeled = scoring.frame["_label"]
    return labeled[labeled != UNLABELED].tolist(), scoring.n_conflicting


def _missed_when_absent(
    path: Path, source: GroundTruthLabelsSource
) -> tuple[list[int], int]:
    """The labels and conflicts of the undirected pairs of frame 1, whose rows are missing."""
    present = PAIR_ROWS.loc[PAIR_ROWS["frame"] == 0]
    rows = unpredicted_label_rows(
        path, source, RowLayout.of(PAIR_ROWS, undirected=True), present
    )
    return rows.labels.tolist(), rows.n_conflicting


LABEL_CASES = [
    pytest.param([(0, 1, 1)], [], id="one-direction"),
    pytest.param([(0, 1, 1), (1, 0, 1)], [], id="agreeing-directions"),
    pytest.param([(0, 1, 1), (1, 0, 2)], [], id="disagreeing-directions"),
    pytest.param([(0, 1, 1), (1, 0, 0)], [], id="explicit-background"),
    pytest.param([(0, 1, 1), (1, 0, 2)], [2], id="masked-reverse"),
    pytest.param([(0, 1, 1), (1, -1, 1)], [], id="individual-reverse"),
    pytest.param([(0, 1, 1), (1, -1, 2)], [], id="individual-reverse-differs"),
    pytest.param([(-1, -1, 1)], [], id="scene"),
    pytest.param([(0, 1, 1), (-1, -1, 2)], [], id="scene-after-pair"),
    pytest.param([(-1, -1, 2), (0, 1, 1)], [], id="pair-after-scene"),
    pytest.param([(0, 1, 2)], [2], id="masked-only-direction"),
    pytest.param([(0, 1, 1), (0, -1, 2)], [], id="individual-after-pair"),
    pytest.param([(0, -1, 2), (0, 1, 1)], [], id="pair-after-individual"),
    pytest.param([(0, 1, 1), (0, -1, 2)], [2], id="masked-individual-after-pair"),
    pytest.param([(0, -1, 1), (1, -1, 1)], [], id="individuals-only"),
]


UNDIRECTED_CASES = [case for case in LABEL_CASES if case.id != "individuals-only"]


@pytest.mark.parametrize(("events", "mask"), UNDIRECTED_CASES)
def test_a_missing_undirected_pair_is_labeled_as_a_present_one(
    tmp_path: Path, events: list[tuple[int, int, int]], mask: list[int]
) -> None:
    both_frames = [(frame, *event) for frame in (0, 1) for event in events]
    path = _write(tmp_path, both_frames, background_id=0)
    source = GroundTruthLabelsSource(mask=mask)

    assert _missed_when_absent(path, source) == _scored_when_present(path, source)


Layout = Literal["pooled", "perspective-0", "perspective-1", "self"]

SELF_ROWS = pd.DataFrame({"frame": [0, 0, 1, 1], "id": [0, 1, 0, 1]})


def _rows_and_layout(kind: Layout) -> tuple[pd.DataFrame, RowLayout]:
    """The table of frame 0 and the layout of the whole prediction table."""
    if kind == "self":
        return SELF_ROWS.loc[SELF_ROWS["frame"] == 0], RowLayout.of(SELF_ROWS)
    direction = {"pooled": None, "perspective-0": 0, "perspective-1": 1}[kind]
    rows = PAIR_ROWS.loc[PAIR_ROWS["frame"] == 0]
    if direction is not None:
        rows = rows.loc[rows["perspective"] == direction]
    return rows, RowLayout.of(PAIR_ROWS, direction=direction)


NAMED_CASES = [
    case for case in LABEL_CASES if case.id not in ("scene", "individuals-only")
]


@pytest.mark.parametrize("kind", ["pooled", "perspective-0", "perspective-1", "self"])
@pytest.mark.parametrize(("events", "mask"), NAMED_CASES)
def test_a_missing_row_is_labeled_as_a_present_one(
    tmp_path: Path, events: list[tuple[int, int, int]], mask: list[int], kind: Layout
) -> None:
    both_frames = [(frame, *event) for frame in (0, 1) for event in events]
    path = _write(tmp_path, both_frames, background_id=0)
    source = GroundTruthLabelsSource(mask=mask)
    present, layout = _rows_and_layout(kind)

    labeled = labels_for_rows(path, present, source)
    named = events_for_rows(path, present).matches > 0
    expected = labeled[named & (labeled != UNLABELED)].tolist()
    missed = unpredicted_label_rows(path, source, layout, present)

    assert sorted(missed.labels.tolist()) == sorted(expected)
    assert missed.frames.tolist() == [1] * len(expected)


ALL_LAYOUTS = ["pooled", "perspective-0", "perspective-1", "mean", "self"]


def _complete_table(kind: str) -> tuple[pd.DataFrame, RowLayout]:
    """The whole prediction table of two animals over frames 0 and 1, and its layout."""
    if kind == "self":
        return SELF_ROWS, RowLayout.of(SELF_ROWS)
    if kind == "mean":
        return PAIR_ROWS, RowLayout.of(PAIR_ROWS, undirected=True)
    direction = {"pooled": None, "perspective-0": 0, "perspective-1": 1}[kind]
    table = PAIR_ROWS
    if direction is not None:
        table = table.loc[table["perspective"] == direction]
    return table, RowLayout.of(PAIR_ROWS, direction=direction)


@pytest.mark.parametrize("kind", ALL_LAYOUTS)
@pytest.mark.parametrize(("events", "mask"), LABEL_CASES)
def test_a_complete_table_leaves_no_row_unpredicted(
    tmp_path: Path, events: list[tuple[int, int, int]], mask: list[int], kind: str
) -> None:
    both_frames = [(frame, *event) for frame in (0, 1) for event in events]
    path = _write(tmp_path, both_frames, background_id=0)
    table, layout = _complete_table(kind)

    rows = unpredicted_label_rows(
        path, GroundTruthLabelsSource(mask=mask), layout, table
    )

    assert rows.frames.tolist() == []


TRIPLE_ROWS = pd.DataFrame(
    [
        {"frame": 0, "id1": first, "id2": second, "perspective": int(first > second)}
        for first in range(3)
        for second in range(3)
        if first != second
    ]
)


@pytest.mark.parametrize("direction", [None, 0, 1, "mean"])
def test_an_individual_event_is_covered_by_any_row_of_that_animal(
    tmp_path: Path, direction: int | str | None
) -> None:
    events = [(0, animal, -1, 1) for animal in range(3)]
    path = _write(tmp_path, events)
    undirected = direction == "mean"
    layout = RowLayout.of(
        TRIPLE_ROWS,
        direction=direction if isinstance(direction, int) else None,
        undirected=undirected,
    )
    table = TRIPLE_ROWS
    if isinstance(direction, int):
        table = table.loc[table["perspective"] == direction]

    complete = unpredicted_label_rows(path, GroundTruthLabelsSource(), layout, table)
    without_last = table.loc[(table["id1"] != 2) & (table["id2"] != 2)]
    missing = unpredicted_label_rows(
        path, GroundTruthLabelsSource(), layout, without_last
    )

    assert complete.frames.tolist() == []
    assert missing.labels.tolist() == [1]


@pytest.mark.parametrize("kind", ["pooled", "self"])
def test_a_scene_event_with_no_pair_is_counted_once(
    tmp_path: Path, kind: Layout
) -> None:
    path = _write(tmp_path, [(1, -1, -1, 2)], background_id=0)
    _, layout = _rows_and_layout(kind)

    rows = unpredicted_label_rows(path, GroundTruthLabelsSource(), layout, None)

    assert rows.labels.tolist() == [2]


def test_an_individual_row_is_one_per_frame_and_animal(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        [(0, 0, -1, 1), (1, 0, 1, 2), (1, 0, 2, 3), (1, 1, -1, 0), (2, 0, -1, 1)],
    )
    rows = pd.DataFrame({"frame": [0, 1], "id": [0, 0]})

    found = _found(path, rows, RowLayout.of(rows))

    assert found == [(1, 0), (2, 1)]


def test_an_individual_row_takes_the_last_event_of_its_animal_at_a_frame(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, [(4, 0, 1, 1), (4, 0, 2, 3), (4, 0, -1, 2)])
    rows = pd.DataFrame({"frame": [0], "id": [0]})

    assert _found(path, rows, RowLayout.of(rows)) == [(4, 2)]


def test_a_row_without_ids_is_one_per_frame(tmp_path: Path) -> None:
    path = _write(tmp_path, [(0, 0, 1, 1), (0, 1, 0, 1), (1, 0, 1, 0), (2, 0, 1, 2)])
    rows = pd.DataFrame({"frame": [0, 1]})

    found = _found(path, rows, RowLayout.of(rows))

    assert found == [(2, 2)]


def test_a_file_with_a_background_class_gives_only_its_explicit_events(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, [(0, 0, 1, 0), (1, 0, 1, 1)], background_id=0)

    found = _found(path, None, RowLayout("pair"))

    assert found == [(0, 0), (1, 1)]


def test_events_labeled_unlabeled_are_not_rows(tmp_path: Path) -> None:
    path = _write(tmp_path, [(0, 0, 1, UNLABELED), (1, 0, 1, 1)])

    assert _found(path, None, RowLayout("pair")) == [(1, 1)]


def test_mask_and_remap_apply_to_the_labeled_rows(tmp_path: Path) -> None:
    path = _write(tmp_path, [(0, 0, 1, 1), (1, 0, 1, 2), (2, 0, 1, 3)])
    labels = GroundTruthLabelsSource(mask=[1], remap={3: 0})

    assert _found(path, None, RowLayout("pair"), labels) == [(1, 2), (2, 0)]


def test_a_later_event_of_a_key_overrides_the_earlier_one(tmp_path: Path) -> None:
    path = _write(tmp_path, [(0, 0, 1, 1), (0, 0, 1, 2)])

    assert _found(path, None, RowLayout("pair")) == [(0, 2)]


def test_an_entry_with_no_rows_is_all_unpredicted(tmp_path: Path) -> None:
    path = _write(tmp_path, [(0, 0, 1, 1), (1, 1, 0, 2)])

    assert _found(path, PAIR_ROWS.iloc[0:0], RowLayout("pair")) == [(0, 1), (1, 2)]


def test_a_dense_file_labels_every_frame_it_holds(tmp_path: Path) -> None:
    path = tmp_path / "dense.npz"
    np.savez(path, labels=np.array([1, UNLABELED, 0, 2], dtype=np.int64))
    rows = pd.DataFrame({"frame": [0, 2]})

    assert _found(path, rows, RowLayout.of(rows)) == [(3, 2)]


# --- one behavior of a multi_label_v1 file ---

BEHAVIORS = ("attack", "chase")
ATTACK = GroundTruthLabelsSource(behavior="attack")

SCORED = [
    (0, 1, 0, 0, 3),
    (1, 0, 0, 0, 2),
    (0, 2, 0, 0, 1),
    (0, -1, 0, 5, 7),
    (2, -1, 0, 5, 6),
    (-1, -1, 0, 9, 10),
    (0, 1, 1, 0, 4),
]
"""Attack scored on a pair, on its reverse, on a third mouse, on self and on the scene,
and chase scored on frame 3, where attack is not."""

BOUTS = [(0, 1, 0, 1, 2)]


def _behaviors(
    tmp_path: Path,
    bouts: list[tuple[int, int, int, int, int]],
    scored: list[tuple[int, int, int, int, int]],
) -> Path:
    return write_multi_label_labels(
        tmp_path / "behaviors.npz",
        bouts,
        scored,
        names=BEHAVIORS,
        group="g",
        sequence="s",
    )


def _self_rows(*rows: tuple[int, int]) -> pd.DataFrame:
    """One self row per ``(frame, mouse)``, scored under the perspective ``-1``."""
    return pd.DataFrame(
        {
            "frame": [frame for frame, _ in rows],
            "id1": [mouse for _, mouse in rows],
            "id2": -1,
            "perspective": -1,
        }
    )


def test_every_scored_frame_of_the_behavior_is_a_pair_key(tmp_path: Path) -> None:
    path = _behaviors(tmp_path, BOUTS, SCORED)

    found = _found(path, None, RowLayout("pair"), ATTACK)

    assert found == [
        (0, 0),
        (0, 0),
        (0, 0),
        (1, 0),
        (1, 1),
        (2, 0),
        (5, 0),
        (5, 0),
        (6, 0),
        (9, 0),
    ]


def test_an_individual_layout_has_one_key_per_frame_and_mouse(tmp_path: Path) -> None:
    path = _behaviors(tmp_path, BOUTS, SCORED)

    found = _found(path, None, RowLayout("individual"), ATTACK)

    assert found == [
        (0, 0),
        (0, 0),
        (1, 0),
        (1, 1),
        (2, 0),
        (5, 0),
        (5, 0),
        (6, 0),
        (9, 0),
    ]


def test_a_layout_without_ids_has_one_key_per_scored_frame(tmp_path: Path) -> None:
    path = _behaviors(tmp_path, BOUTS, SCORED)

    found = _found(path, None, RowLayout("frame"), ATTACK)

    assert found == [(0, 0), (1, 1), (2, 0), (5, 0), (6, 0), (9, 0)]


def test_a_self_key_is_counted_once_however_many_intervals_name_the_mouse(
    tmp_path: Path,
) -> None:
    scored = [(0, 1, 0, 3, 4), (0, 2, 0, 3, 4), (0, -1, 0, 3, 4)]
    path = _behaviors(tmp_path, [], scored)

    assert _found(path, None, RowLayout("individual"), ATTACK) == [(3, 0)]
    assert _found(path, None, RowLayout("pair"), ATTACK) == [(3, 0), (3, 0), (3, 0)]


def test_a_direction_keeps_the_pairs_of_its_order_and_every_wildcard_key(
    tmp_path: Path,
) -> None:
    path = _behaviors(tmp_path, BOUTS, SCORED)
    wildcard = [(5, 0), (5, 0), (6, 0), (9, 0)]

    toward_second = _found(path, None, RowLayout("pair", direction=0), ATTACK)
    toward_first = _found(path, None, RowLayout("pair", direction=1), ATTACK)

    assert toward_second == [(0, 0), (0, 0), (1, 1), (2, 0), *wildcard]
    assert toward_first == [(0, 0), (1, 0), *wildcard]


UNDIRECTED_SCORED = [(0, 1, 0, 0, 4), (1, 0, 0, 0, 1), (1, 0, 0, 2, 4)]
UNDIRECTED_BOUTS = [(0, 1, 0, 0, 1), (0, 1, 0, 3, 4), (1, 0, 0, 3, 4)]


def test_an_undirected_pair_is_one_key_and_differing_directions_conflict(
    tmp_path: Path,
) -> None:
    path = _behaviors(tmp_path, UNDIRECTED_BOUTS, UNDIRECTED_SCORED)
    layout = RowLayout("pair", undirected=True)

    rows = unpredicted_label_rows(path, ATTACK, layout, None)

    assert sorted(zip(rows.frames.tolist(), rows.labels.tolist(), strict=True)) == [
        (1, 0),
        (2, 0),
        (3, 1),
    ]
    assert rows.n_conflicting == 1


def test_a_conflicting_undirected_pair_that_a_row_covers_is_not_counted(
    tmp_path: Path,
) -> None:
    path = _behaviors(tmp_path, UNDIRECTED_BOUTS, UNDIRECTED_SCORED)
    layout = RowLayout("pair", undirected=True)
    covering = PAIR_ROWS.iloc[[0]]

    rows = unpredicted_label_rows(path, ATTACK, layout, covering)

    assert rows.n_conflicting == 0


def test_a_behavior_remapped_onto_the_selected_one_adds_its_scored_frames(
    tmp_path: Path,
) -> None:
    scored = [(0, 1, 0, 0, 2), (0, 1, 1, 2, 4)]
    path = _behaviors(tmp_path, [(0, 1, 1, 3, 4)], scored)

    remapped = GroundTruthLabelsSource(behavior="attack", remap={1: 0})
    alone = GroundTruthLabelsSource(behavior="attack")

    assert _found(path, None, RowLayout("pair"), remapped) == [
        (0, 0),
        (1, 0),
        (2, 0),
        (3, 1),
    ]
    assert _found(path, None, RowLayout("pair"), alone) == [(0, 0), (1, 0)]


def test_a_masked_behavior_adds_no_scored_frame(tmp_path: Path) -> None:
    scored = [(0, 1, 0, 0, 2), (0, 1, 1, 2, 4)]
    path = _behaviors(tmp_path, [], scored)
    source = GroundTruthLabelsSource(behavior="attack", mask=[1])

    assert _found(path, None, RowLayout("pair"), source) == [(0, 0), (1, 0)]


def test_a_behavior_the_controls_removed_is_refused(tmp_path: Path) -> None:
    path = _behaviors(tmp_path, [], SCORED)
    source = GroundTruthLabelsSource(behavior="attack", mask=[0])

    with pytest.raises(ValueError, match=r"'attack'.*\['chase'\]"):
        _ = unpredicted_label_rows(path, source, RowLayout("pair"), None)


def test_a_multi_label_file_is_refused_without_a_behavior(tmp_path: Path) -> None:
    path = _behaviors(tmp_path, BOUTS, SCORED)

    with pytest.raises(
        MultiLabelRefused,
        match=r"multi_label_v1.*unpredicted_label_rows.*Set `behavior` on the labels",
    ):
        _ = unpredicted_label_rows(
            path, GroundTruthLabelsSource(), RowLayout("pair"), None
        )


def test_a_scored_pair_a_pair_row_covers_is_not_unpredicted(tmp_path: Path) -> None:
    path = _behaviors(tmp_path, [], [(0, 1, 0, 0, 2)])
    rows = PAIR_ROWS.iloc[[0]]

    found = _found(path, rows, RowLayout.of(PAIR_ROWS), ATTACK)

    assert found == [(1, 0)]


def test_an_entry_with_no_rows_counts_every_scored_key_with_its_label(
    tmp_path: Path,
) -> None:
    path = _behaviors(tmp_path, [(0, 1, 0, 1, 2)], [(0, 1, 0, 0, 3)])

    assert _found(path, None, RowLayout("pair"), ATTACK) == [(0, 0), (1, 1), (2, 0)]
    assert _found(path, PAIR_ROWS.iloc[0:0], RowLayout("pair"), ATTACK) == [
        (0, 0),
        (1, 1),
        (2, 0),
    ]


def test_a_dropped_self_row_leaves_only_that_mouse_s_self_key_unpredicted(
    tmp_path: Path,
) -> None:
    path = _behaviors(tmp_path, [], [(0, -1, 0, 0, 2), (1, -1, 0, 0, 2)])
    rows = _self_rows((0, 0), (0, 1), (1, 0))

    found = _found(path, rows, RowLayout.of(rows), ATTACK)

    assert found == [(1, 0)]


def test_a_self_row_covers_no_pair_key(tmp_path: Path) -> None:
    path = _behaviors(tmp_path, [], [(0, 1, 0, 0, 1)])
    rows = _self_rows((0, 0))

    assert _found(path, rows, RowLayout.of(rows), ATTACK) == [(0, 0)]


SELF_AND_PAIR = [
    (0, -1, 0, 0, 2),
    (1, -1, 0, 0, 2),
    (0, 1, 0, 0, 2),
    (1, 0, 0, 0, 2),
]


def test_under_direction_minus_one_only_the_self_keys_are_enumerated(
    tmp_path: Path,
) -> None:
    path = _behaviors(tmp_path, [], SELF_AND_PAIR)
    layout = RowLayout("pair", direction=-1)

    assert _found(path, None, layout, ATTACK) == [(0, 0), (0, 0), (1, 0), (1, 0)]


def test_under_direction_minus_one_only_the_self_rows_cover(tmp_path: Path) -> None:
    path = _behaviors(tmp_path, [], SELF_AND_PAIR)
    rows = pd.concat([_self_rows((0, 0), (0, 1), (1, 0)), PAIR_ROWS])
    direction = RowLayout.of(rows, direction=-1)
    pooled = RowLayout.of(rows)

    assert _found(path, rows, direction, ATTACK) == [(1, 0)]
    assert _found(path, rows, pooled, ATTACK) == []


def test_a_self_row_covers_no_key_that_names_a_second_track(tmp_path: Path) -> None:
    path = _write(tmp_path, [(0, -1, 1, 1)])
    rows = _self_rows((0, 0))

    assert _found(path, rows, RowLayout.of(rows)) == [(0, 1)]


# --- one entry of a behavior revision ---


def test_an_individual_event_gives_a_revision_no_pair_row(tmp_path: Path) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10), linked_individual(2, 20)],
        [
            scored_event(1, CHASE, 0, 3, partner=2),
            scored_event(2, GROOM, 0, 3),
        ],
    )
    converted = write_converted(source, tmp_path / "converted.npz")
    layout = RowLayout("pair")

    on_revision = unpredicted_label_rows(source, GroundTruthLabelsSource(), layout)
    on_file = unpredicted_label_rows(converted, GroundTruthLabelsSource(), layout)

    assert sorted(zip(on_revision.frames.tolist(), on_revision.labels.tolist())) == [
        (frame, CHASE) for frame in range(4)
    ]
    assert len(on_file.frames) == 8


def test_an_individual_event_is_no_pair_row_in_the_undirected_layout_either(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10), linked_individual(2, 20)],
        [
            scored_event(1, CHASE, 0, 3, partner=2),
            scored_event(2, GROOM, 0, 3),
        ],
    )

    found = unpredicted_label_rows(
        source, GroundTruthLabelsSource(), RowLayout("pair", undirected=True)
    )

    assert found.labels.tolist() == [CHASE] * 4
    assert found.n_conflicting == 0
