"""The readers of a label file take one entry of a behavior revision in its place.

A revision labels individuals and pairs, so a row reads the entries of its own level
alone: an individual row of ``o`` reads ``[o, -1]`` and a pair row ``(o, q)`` reads
``[o, q]``. The same arrays written into a ``.npz`` and read as a ``Path`` keep the
wildcard of a converted file, in which ``-1`` on either side matches any id.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.core.helpers import (
    UNLABELED,
    LegacyLabelFileWarning,
    label_events,
    label_file_background,
    load_labels_auto,
    load_labels_for_feature_frames,
)
from mosaic.core.multi_label import MultiLabelRefused, multi_label_rows
from mosaic.core.pipeline.loading import (
    RowLayout,
    events_for_rows,
    label_class_names,
    labels_for_rows,
    unpredicted_label_rows,
)
from mosaic.core.pipeline.types import GroundTruthLabelsSource
from mosaic.core.revision_labels import RevisionLabels
from tests.helpers import (
    CHASE,
    GROOM,
    linked_individual,
    revision_source,
    scored_event,
    write_converted,
    write_sparse_labels,
)

FRAMES = range(6)
ROW_IDS = ((10, -1), (10, 20), (20, 10), (-1, -1), (-1, 20))
"""An individual row, both pair rows, a row of no one and a row with a partner only."""


def _rows(ids: tuple[tuple[int, int], ...] = ROW_IDS) -> pd.DataFrame:
    """One row of each ids pair at each frame, frame first."""
    return pd.DataFrame(
        [
            {"frame": frame, "id1": first, "id2": second}
            for frame in FRAMES
            for first, second in ids
        ]
    )


def _per_frame(tmp_path: Path, *, mixed: bool = True) -> RevisionLabels:
    """Individual 1 grooms over frames 0-3 and, when *mixed*, chases 2 over 2-5."""
    others = [linked_individual(2, 20)] if mixed else []
    chase = [scored_event(1, CHASE, 2, 5, partner=2)] if mixed else []
    return revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 5)), *others],
        [scored_event(1, GROOM, 0, 3), *chase],
        categories=(CHASE, GROOM),
    )


def _multi_label(tmp_path: Path) -> RevisionLabels:
    """Individual 1 grooms over frames 0-3 and is scored over frames 0-5."""
    return revision_source(
        tmp_path,
        [linked_individual(1, 10, scored=(0, 5))],
        [scored_event(1, GROOM, 0, 3)],
        categories=(GROOM,),
        label_format="multi_label_v1",
    )


def _converted(source: RevisionLabels, directory: Path) -> Path:
    return write_converted(source, directory / "converted.npz")


def _by_ids(df: pd.DataFrame, labels: np.ndarray) -> dict[tuple[int, int], list[int]]:
    """Each ids pair's labels over the frames, in the order of the rows."""
    ids: list[list[int]] = df[["id1", "id2"]].to_numpy(dtype=np.int64).tolist()
    by_ids: dict[tuple[int, int], list[int]] = {}
    for (first, second), label in zip(ids, labels.tolist(), strict=True):
        by_ids.setdefault((first, second), []).append(label)
    return by_ids


# --- Own-level rows ---------------------------------------------------------------


def test_a_row_reads_the_entries_of_its_own_level_alone(tmp_path: Path) -> None:
    source = _per_frame(tmp_path)
    rows = _rows()

    labels = labels_for_rows(source, rows, GroundTruthLabelsSource())

    assert _by_ids(rows, labels) == {
        (10, -1): [GROOM, GROOM, GROOM, GROOM, 0, 0],
        (10, 20): [0, 0, CHASE, CHASE, CHASE, CHASE],
        (20, 10): [UNLABELED] * 6,
        (-1, -1): [UNLABELED] * 6,
        (-1, 20): [UNLABELED] * 6,
    }


def test_a_converted_file_read_as_a_path_keeps_the_wildcard(tmp_path: Path) -> None:
    source = _per_frame(tmp_path)
    rows = _rows()

    labels = labels_for_rows(
        _converted(source, tmp_path), rows, GroundTruthLabelsSource()
    )

    by_ids = _by_ids(rows, labels)
    assert by_ids[(10, -1)] == [0, 0, CHASE, CHASE, CHASE, CHASE]
    assert by_ids[(-1, -1)] == [0, 0, CHASE, CHASE, CHASE, CHASE]
    assert by_ids[(20, 10)] == [UNLABELED] * 6


def test_a_default_label_beside_a_revision_is_refused(tmp_path: Path) -> None:
    source = _per_frame(tmp_path)

    with pytest.raises(ValueError, match="default_label"):
        labels_for_rows(source, _rows(), GroundTruthLabelsSource(), default_label=0)


def test_a_converted_file_still_takes_a_default_label(tmp_path: Path) -> None:
    path = _converted(_per_frame(tmp_path), tmp_path)

    labels = labels_for_rows(path, _rows(), GroundTruthLabelsSource(), default_label=7)

    assert _by_ids(_rows(), labels)[(20, 10)] == [7] * 6


def test_rows_without_ids_are_refused_beside_a_revision(tmp_path: Path) -> None:
    source = _per_frame(tmp_path)
    frames_only = pd.DataFrame({"frame": list(FRAMES)})

    with pytest.raises(ValueError, match="ids"):
        labels_for_rows(source, frames_only, GroundTruthLabelsSource())
    with pytest.raises(ValueError, match="ids"):
        events_for_rows(source, frames_only)
    assert (
        len(
            labels_for_rows(
                _converted(source, tmp_path), frames_only, GroundTruthLabelsSource()
            )
        )
        == 6
    )


# --- The multi-label reading ------------------------------------------------------


def test_a_row_without_an_individual_reads_unlabeled_in_every_column(
    tmp_path: Path,
) -> None:
    source = _multi_label(tmp_path)
    rows = _rows()
    groom = GroundTruthLabelsSource(behavior="groom")

    labels = labels_for_rows(source, rows, groom)

    by_ids = _by_ids(rows, labels)
    assert by_ids[(10, -1)] == [1, 1, 1, 1, 0, 0]
    assert by_ids[(-1, -1)] == [UNLABELED] * 6
    assert by_ids[(-1, 20)] == [UNLABELED] * 6
    matrix = multi_label_rows(
        source, rows["frame"].to_numpy(), rows[["id1", "id2"]].to_numpy()
    )
    assert (matrix.values[rows["id1"].to_numpy() == -1] == -1).all()


def test_rows_without_ids_are_refused_in_the_multi_label_reading_too(
    tmp_path: Path,
) -> None:
    source = _multi_label(tmp_path)
    frames_only = pd.DataFrame({"frame": list(FRAMES)})

    with pytest.raises(ValueError, match="ids"):
        labels_for_rows(source, frames_only, GroundTruthLabelsSource(behavior="groom"))


def test_a_self_behavior_labels_the_pair_rows_of_its_animal(tmp_path: Path) -> None:
    source = _multi_label(tmp_path)
    rows = _rows()

    labels = labels_for_rows(source, rows, GroundTruthLabelsSource(behavior="groom"))

    by_ids = _by_ids(rows, labels)
    assert by_ids[(10, 20)] == [1, 1, 1, 1, 0, 0]
    assert by_ids[(20, 10)] == [UNLABELED] * 6


def test_a_converted_multi_label_file_keeps_the_wildcard_for_a_row_of_no_one(
    tmp_path: Path,
) -> None:
    path = _converted(_multi_label(tmp_path), tmp_path)
    rows = _rows()

    labels = labels_for_rows(path, rows, GroundTruthLabelsSource(behavior="groom"))

    assert _by_ids(rows, labels)[(-1, -1)] == [1, 1, 1, 1, 0, 0]


def test_a_revision_without_ids_in_the_multi_label_reading_reads_unlabeled(
    tmp_path: Path,
) -> None:
    source = _multi_label(tmp_path)

    matrix = multi_label_rows(source, np.arange(6))

    assert (matrix.values == -1).all()


# --- One seam ---------------------------------------------------------------------


def test_each_widened_reader_still_reads_a_converted_file_given_as_a_string(
    tmp_path: Path,
) -> None:
    per_frame = str(_converted(_per_frame(tmp_path / "a"), tmp_path))
    multi = _converted(_multi_label(tmp_path / "b"), tmp_path / "b")
    frames = np.arange(6)
    ids = np.tile(np.array([[10, -1]]), (6, 1))

    assert label_file_background(per_frame) == UNLABELED
    assert load_labels_auto(per_frame, return_format="sparse")[0].size > 0
    assert label_events(per_frame).frames.size > 0
    assert load_labels_for_feature_frames(
        per_frame, frames, individual_filter=ids
    ).tolist() == [0, 0, CHASE, CHASE, CHASE, CHASE]
    assert multi_label_rows(str(multi), frames, ids).values[:, 0].tolist() == [
        1,
        1,
        1,
        1,
        0,
        0,
    ]


def test_each_widened_reader_reads_a_revision(tmp_path: Path) -> None:
    source = _per_frame(tmp_path)
    frames = np.arange(6)
    ids = np.tile(np.array([[10, -1]]), (6, 1))

    assert label_file_background(source) == UNLABELED
    assert load_labels_auto(source, return_format="sparse")[0].size > 0
    assert label_events(source).frames.size > 0
    assert load_labels_for_feature_frames(
        source, frames, individual_filter=ids
    ).tolist() == [GROOM, GROOM, GROOM, GROOM, 0, 0]


def test_a_multi_label_revision_is_refused_by_a_reader_of_frames(
    tmp_path: Path,
) -> None:
    source = _multi_label(tmp_path)

    with pytest.raises(MultiLabelRefused):
        load_labels_auto(source)
    with pytest.raises(MultiLabelRefused):
        label_events(source)
    assert label_file_background(source) == UNLABELED


def test_the_class_names_of_a_revision_are_its_categories(tmp_path: Path) -> None:
    source = _per_frame(tmp_path)

    assert label_class_names(source, GroundTruthLabelsSource()) == {
        0: "none",
        CHASE: "chase",
        GROOM: "groom",
    }
    assert label_class_names(
        _multi_label(tmp_path / "m"), GroundTruthLabelsSource(behavior="groom")
    ) == {0: "none", 1: "groom"}


def test_the_events_of_a_revision_label_its_rows_by_their_own_ids(
    tmp_path: Path,
) -> None:
    source = _per_frame(tmp_path)
    rows = _rows()

    events = events_for_rows(source, rows)

    assert _by_ids(rows, events.labels)[(10, -1)] == [GROOM] * 4 + [0, 0]
    assert _by_ids(rows, events.labels)[(-1, -1)] == [UNLABELED] * 6
    matched = _by_ids(rows, events.matches)
    assert matched[(10, -1)] == [1] * 6
    assert matched[(-1, -1)] == [0] * 6


# --- Unpredicted rows -------------------------------------------------------------


def test_a_pair_event_gives_a_revision_no_individual_row(tmp_path: Path) -> None:
    source = revision_source(
        tmp_path,
        [linked_individual(1, 10), linked_individual(2, 20)],
        [scored_event(1, CHASE, 0, 3, partner=2)],
    )

    kept = unpredicted_label_rows(
        source, GroundTruthLabelsSource(), RowLayout("individual")
    )
    file_rows = unpredicted_label_rows(
        _converted(source, tmp_path), GroundTruthLabelsSource(), RowLayout("individual")
    )

    assert kept.frames.size == 0
    assert file_rows.frames.size == 4


def test_a_revision_reads_the_rows_of_an_individual_layout(tmp_path: Path) -> None:
    source = _per_frame(tmp_path, mixed=False)
    covering = pd.DataFrame({"frame": [0, 1], "id": [10, 10]})

    found = unpredicted_label_rows(
        source, GroundTruthLabelsSource(), RowLayout.of(covering), covering
    )

    assert found.frames.tolist() == [2, 3, 4, 5]
    assert found.labels.tolist() == [GROOM, GROOM, 0, 0]


def test_a_row_of_no_one_covers_no_key_of_a_revision(tmp_path: Path) -> None:
    source = _per_frame(tmp_path, mixed=False)
    nobody = pd.DataFrame({"frame": list(FRAMES), "id": [-1] * 6})
    layout = RowLayout.of(nobody)

    on_revision = unpredicted_label_rows(
        source, GroundTruthLabelsSource(), layout, nobody
    )
    on_file = unpredicted_label_rows(
        _converted(source, tmp_path), GroundTruthLabelsSource(), layout, nobody
    )

    assert on_revision.frames.tolist() == list(FRAMES)
    assert on_file.frames.size == 0


def test_a_row_of_no_one_covers_no_key_of_a_multi_label_revision(
    tmp_path: Path,
) -> None:
    source = _multi_label(tmp_path)
    nobody = pd.DataFrame({"frame": list(FRAMES), "id": [-1] * 6})
    layout = RowLayout.of(nobody)
    groom = GroundTruthLabelsSource(behavior="groom")

    on_revision = unpredicted_label_rows(source, groom, layout, nobody)
    on_file = unpredicted_label_rows(
        _converted(source, tmp_path), groom, layout, nobody
    )

    assert on_revision.frames.tolist() == list(FRAMES)
    assert on_file.frames.size == 0


def test_the_legacy_background_warning_names_the_caller_of_the_reader(
    tmp_path: Path,
) -> None:
    path = write_sparse_labels(
        tmp_path / "legacy.npz", [(0, 10, -1, 1)], background_id=None
    )

    with pytest.warns(LegacyLabelFileWarning) as caught:
        _ = label_file_background(path)

    assert Path(caught[0].filename).name == "test_revision_label_rows.py"


def test_a_revision_in_a_layout_without_ids_is_refused(tmp_path: Path) -> None:
    source = _per_frame(tmp_path)

    with pytest.raises(ValueError, match="ids"):
        unpredicted_label_rows(source, GroundTruthLabelsSource(), RowLayout("frame"))


def test_a_multi_label_revision_lists_the_scored_rows_of_its_behavior(
    tmp_path: Path,
) -> None:
    source = _multi_label(tmp_path)

    found = unpredicted_label_rows(
        source,
        GroundTruthLabelsSource(behavior="groom"),
        RowLayout("individual"),
    )

    assert found.frames.tolist() == [0, 1, 2, 3, 4, 5]
    assert found.labels.tolist() == [1, 1, 1, 1, 0, 0]
