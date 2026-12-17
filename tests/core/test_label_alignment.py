"""A label file aligned to rows: what a frame with no event means, and whose row an event labels.

A frame no event covered used to read as class 0, which in CalMS21 is ``attack``,
and a pair event labelled both directions of the pair. These pin the rules that
replaced both: a file states its background class, and an event labels the rows
whose individuals it names.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from mosaic.core.helpers import (
    UNLABELED,
    LegacyLabelFileWarning,
    label_events,
    load_labels_auto,
    load_labels_for_feature_frames,
)
from mosaic.core.label_intervals import LabelSegments, SegmentsOnlyLabels
from mosaic.core.multi_label import MultiLabelRefused
from tests.helpers import (
    write_multi_label_labels,
    write_segments_only_labels,
    write_sparse_labels,
)


def _sparse(
    path: Path,
    events: list[tuple[int, int, int, int]],
    *,
    names: list[str] | None = None,
    background_id: int | None = None,
) -> Path:
    """A label file of ``(frame, id1, id2, label)`` events, legacy unless told."""
    if names is None:
        return write_sparse_labels(path, events, background_id=background_id)
    return write_sparse_labels(path, events, names=names, background_id=background_id)


def _rows(*pairs: tuple[int, int]) -> np.ndarray:
    return np.array(pairs, dtype=np.int64).reshape(-1, 2)


def test_a_frame_without_an_event_is_unlabeled_not_class_zero(tmp_path: Path) -> None:
    path = _sparse(
        tmp_path / "a.npz", [(0, 0, 1, 1), (1, 0, 1, 1)], background_id=UNLABELED
    )

    labels = load_labels_for_feature_frames(path, np.array([0, 1, 5]))

    assert labels.tolist() == [1, 1, UNLABELED]


def test_background_id_in_the_file_is_honoured(tmp_path: Path) -> None:
    path = _sparse(tmp_path / "a.npz", [(0, 0, 1, 1)], background_id=3)

    assert load_labels_for_feature_frames(path, np.array([0, 5])).tolist() == [1, 3]
    assert load_labels_auto(path, n_frames=3).tolist() == [1, 3, 3]


def test_a_legacy_boris_file_takes_its_background_from_the_variant_record(
    tmp_path: Path,
) -> None:
    """BORIS sorted its background alphabetically, so it was not always id 0.

    The variant's ``params.json`` records which name was the background, which
    is exact for a file written before ``background_id`` existed.
    """
    variant = tmp_path / "labels" / "behavior" / "boris.0.1-abc"
    path = _sparse(
        variant / "obs.npz", [(0, 0, -1, 0)], names=["approach", "none", "zigzag"]
    )
    _ = (variant / "params.json").write_text(
        json.dumps({"params": {"background_label": "none"}})
    )

    assert load_labels_for_feature_frames(path, np.array([0, 4])).tolist() == [0, 1]


def test_a_legacy_file_without_a_background_reads_unlabeled_and_warns(
    tmp_path: Path,
) -> None:
    path = _sparse(tmp_path / "a.npz", [(0, 0, 1, 2)])

    with pytest.warns(LegacyLabelFileWarning, match="convert-labels"):
        labels = load_labels_for_feature_frames(path, np.array([0, 1]))

    assert labels.tolist() == [2, UNLABELED]


def test_a_fully_covered_legacy_file_does_not_warn(tmp_path: Path) -> None:
    """The background is read only when a row needs it. Warnings are errors here."""
    path = _sparse(tmp_path / "a.npz", [(0, 0, 1, 2), (1, 0, 1, 3)])

    assert load_labels_for_feature_frames(path, np.array([0, 1])).tolist() == [2, 3]


def test_a_dense_frame_out_of_range_is_unlabeled_without_a_warning(
    tmp_path: Path,
) -> None:
    """A dense file labels every frame it holds, so a frame past it is unannotated."""
    path = tmp_path / "dense.npz"
    np.savez(path, labels=np.array([2, 2, 2]))

    labels = load_labels_for_feature_frames(path, np.array([0, 2, 7]))

    assert labels.tolist() == [2, 2, UNLABELED]


def test_pair_rows_take_their_own_directions_label(tmp_path: Path) -> None:
    """A CalMS21 event is resident -> intruder, so the intruder-focal row is unlabeled."""
    path = _sparse(tmp_path / "a.npz", [(0, 0, 1, 0)], background_id=UNLABELED)

    labels = load_labels_for_feature_frames(
        path, np.array([0, 0]), individual_filter=_rows((0, 1), (1, 0))
    )

    assert labels.tolist() == [0, UNLABELED]


def test_symmetric_labels_stored_both_ways_label_both_rows(tmp_path: Path) -> None:
    path = _sparse(
        tmp_path / "a.npz", [(0, 0, 1, 2), (0, 1, 0, 2)], background_id=UNLABELED
    )

    labels = load_labels_for_feature_frames(
        path, np.array([0, 0]), individual_filter=_rows((0, 1), (1, 0))
    )

    assert labels.tolist() == [2, 2]


def test_a_scene_label_applies_to_every_row(tmp_path: Path) -> None:
    path = _sparse(tmp_path / "a.npz", [(0, -1, -1, 3)], background_id=UNLABELED)

    labels = load_labels_for_feature_frames(
        path, np.array([0, 0, 0]), individual_filter=_rows((0, 1), (1, 0), (2, -1))
    )

    assert labels.tolist() == [3, 3, 3]


def test_an_individual_label_applies_to_its_pairs(tmp_path: Path) -> None:
    path = _sparse(tmp_path / "a.npz", [(0, 0, -1, 1)], background_id=UNLABELED)

    labels = load_labels_for_feature_frames(
        path, np.array([0, 0, 0]), individual_filter=_rows((0, 1), (1, 0), (0, -1))
    )

    assert labels.tolist() == [1, UNLABELED, 1]


def test_a_single_pair_filter_is_directed(tmp_path: Path) -> None:
    """The tuple form used to match both orderings of the pair."""
    path = _sparse(tmp_path / "a.npz", [(0, 1, 0, 2)], background_id=UNLABELED)

    labels = load_labels_for_feature_frames(
        path, np.array([0]), individual_filter=(0, 1)
    )

    assert labels.tolist() == [UNLABELED]


def test_a_single_pair_held_in_a_list_is_broadcast(tmp_path: Path) -> None:
    """The unpacking it replaced took any two ids, not only a tuple."""
    path = _sparse(tmp_path / "a.npz", [(0, 0, 1, 2)], background_id=UNLABELED)

    labels = load_labels_for_feature_frames(
        path, np.array([0, 0]), individual_filter=np.array([0, 1])
    )

    assert labels.tolist() == [2, 2]


def test_a_filter_of_the_wrong_shape_is_refused(tmp_path: Path) -> None:
    path = _sparse(tmp_path / "a.npz", [(0, 0, 1, 2)], background_id=UNLABELED)

    with pytest.raises(ValueError, match="one \\(id1, id2\\) per feature frame"):
        _ = load_labels_for_feature_frames(
            path, np.array([0, 1]), individual_filter=_rows((0, 1))
        )


def _two_column_dense(path: Path) -> Path:
    """A dense file with one ``labels`` column per individual.

    No converter writes this shape.
    """
    np.savez(path, labels=np.array([[1, 2], [1, 2], [1, 2]]))
    return path


def _two_dimensional_events(path: Path) -> Path:
    """An event file whose ``labels`` hold two columns."""
    np.savez(
        path,
        label_format=np.array("individual_pair_v1"),
        frames=np.array([0, 1]),
        individual_ids=np.array([[0, 1], [0, 1]]),
        labels=np.array([[1, 2], [1, 2]]),
        background_id=np.array(-1),
    )
    return path


@pytest.mark.parametrize("write", [_two_column_dense, _two_dimensional_events])
def test_a_multi_dimensional_labels_array_is_refused_by_the_frame_reader(
    tmp_path: Path, write: Callable[[Path], Path]
) -> None:
    path = write(tmp_path / "a.npz")

    with pytest.raises(
        ValueError, match=r"labels.*2 dimensions.*shape \(\d, 2\)"
    ) as raised:
        _ = load_labels_for_feature_frames(path, np.arange(3))

    assert str(path) in str(raised.value)


@pytest.mark.parametrize("write", [_two_column_dense, _two_dimensional_events])
def test_a_multi_dimensional_labels_array_is_refused_by_load_labels_auto(
    tmp_path: Path, write: Callable[[Path], Path]
) -> None:
    path = write(tmp_path / "a.npz")

    with pytest.raises(
        ValueError, match=r"labels.*2 dimensions.*shape \(\d, 2\)"
    ) as raised:
        _ = load_labels_auto(path)

    assert str(path) in str(raised.value)


@pytest.mark.parametrize("write", [_two_column_dense, _two_dimensional_events])
def test_a_multi_dimensional_labels_array_is_refused_by_label_events(
    tmp_path: Path, write: Callable[[Path], Path]
) -> None:
    path = write(tmp_path / "a.npz")

    with pytest.raises(
        ValueError, match=r"labels.*2 dimensions.*shape \(\d, 2\)"
    ) as raised:
        _ = label_events(path)

    assert str(path) in str(raised.value)


def test_a_one_column_labels_array_of_a_dense_file_is_read(tmp_path: Path) -> None:
    path = tmp_path / "dense.npz"
    np.savez(path, labels=np.array([1, 2, 3]))

    assert load_labels_auto(path).tolist() == [1, 2, 3]
    assert load_labels_for_feature_frames(path, np.array([2, 0])).tolist() == [3, 1]


def test_a_directed_pair_over_rows_without_ids_is_refused_naming_it(
    tmp_path: Path,
) -> None:
    """A CalMS21-style ``[1, 0]`` event is dropped as the second direction of a pair."""
    path = _sparse(tmp_path / "a.npz", [(3, 1, 0, 2)], background_id=UNLABELED)

    with pytest.raises(ValueError, match=r"frame 3.*\(1, 0\)") as raised:
        _ = load_labels_for_feature_frames(path, np.array([3]))

    message = str(raised.value)
    assert str(path) in message
    assert "deduplicate_symmetric" in message


def test_the_refusal_of_a_directed_pair_lists_each_entry_once(tmp_path: Path) -> None:
    events = [(0, 1, 0, 2), (0, 1, 0, 3), (4, 2, 1, 2)]
    path = _sparse(tmp_path / "a.npz", events, background_id=UNLABELED)

    with pytest.raises(ValueError, match=r"2 entries") as raised:
        _ = load_labels_for_feature_frames(path, np.array([0, 4]))

    assert "frame 0" in str(raised.value)
    assert "frame 4" in str(raised.value)


def test_a_directed_pair_over_rows_without_ids_reads_when_not_deduplicated(
    tmp_path: Path,
) -> None:
    path = _sparse(tmp_path / "a.npz", [(3, 1, 0, 2)], background_id=UNLABELED)

    labels = load_labels_for_feature_frames(
        path, np.array([2, 3]), deduplicate_symmetric=False
    )

    assert labels.tolist() == [UNLABELED, 2]


def test_a_directed_pair_with_its_mirror_is_not_refused_over_rows_without_ids(
    tmp_path: Path,
) -> None:
    path = _sparse(
        tmp_path / "a.npz", [(0, 0, 1, 2), (0, 1, 0, 2)], background_id=UNLABELED
    )

    assert load_labels_for_feature_frames(path, np.array([0])).tolist() == [2]


def test_a_directed_pair_is_not_refused_over_rows_with_ids(tmp_path: Path) -> None:
    path = _sparse(tmp_path / "a.npz", [(3, 1, 0, 2)], background_id=UNLABELED)

    labels = load_labels_for_feature_frames(
        path, np.array([3, 3]), individual_filter=_rows((1, 0), (0, 1))
    )

    assert labels.tolist() == [2, UNLABELED]


@pytest.mark.parametrize("events", [[(0, 0, -1, 2)], [(0, -1, -1, 2)], [(0, 0, 1, 2)]])
def test_an_event_the_deduplication_keeps_is_not_refused(
    tmp_path: Path, events: list[tuple[int, int, int, int]]
) -> None:
    path = _sparse(tmp_path / "a.npz", events, background_id=UNLABELED)

    assert load_labels_for_feature_frames(path, np.array([0])).tolist() == [2]


def _segments_only(path: Path) -> Path:
    segments = LabelSegments(
        start_frame=np.array([0]), end_frame=np.array([5]), label=np.array([1])
    )
    return write_segments_only_labels(path, segments, names=["rest", "chase"])


def test_a_segments_only_file_is_refused_by_the_frame_reader(tmp_path: Path) -> None:
    path = _segments_only(tmp_path / "a.npz")

    with pytest.raises(
        SegmentsOnlyLabels, match=r"segments_v1.*load_labels_for_feature_frames"
    ):
        _ = load_labels_for_feature_frames(path, np.arange(5))


def test_a_segments_only_file_is_refused_by_load_labels_auto(tmp_path: Path) -> None:
    path = _segments_only(tmp_path / "a.npz")

    with pytest.raises(SegmentsOnlyLabels, match=r"segments_v1.*load_labels_auto"):
        _ = load_labels_auto(path)


_REMEDY = r"Read it through a labels source with `behavior`\."


def _multi_label(path: Path) -> Path:
    return write_multi_label_labels(
        path,
        [(0, -1, 1, 0, 5)],
        [(0, -1, 1, 0, 10)],
        names=["rest", "chase"],
        group="g",
        sequence="s",
    )


def _multi_label_with_a_labels_array(path: Path) -> Path:
    """A ``multi_label_v1`` file that also holds a dense ``labels`` key."""
    source = _multi_label(path.with_name("source.npz"))
    with np.load(source, allow_pickle=False) as npz:
        payload = dict(npz)
    payload["labels"] = np.zeros(10, dtype=np.int64)
    np.savez(path, allow_pickle=False, **payload)
    return path


def test_a_multi_label_file_is_refused_by_the_frame_reader(tmp_path: Path) -> None:
    path = _multi_label(tmp_path / "a.npz")

    with pytest.raises(
        MultiLabelRefused,
        match=rf"multi_label_v1.*load_labels_for_feature_frames.*{_REMEDY}",
    ) as raised:
        _ = load_labels_for_feature_frames(path, np.arange(5))

    assert str(path) in str(raised.value)


def test_a_multi_label_file_is_refused_by_load_labels_auto(tmp_path: Path) -> None:
    path = _multi_label(tmp_path / "a.npz")

    with pytest.raises(
        MultiLabelRefused, match=rf"multi_label_v1.*load_labels_auto.*{_REMEDY}"
    ) as raised:
        _ = load_labels_auto(path)

    assert str(path) in str(raised.value)


def test_a_multi_label_file_is_refused_by_label_events(tmp_path: Path) -> None:
    path = _multi_label(tmp_path / "a.npz")

    with pytest.raises(
        MultiLabelRefused, match=rf"multi_label_v1.*label_events.*{_REMEDY}"
    ) as raised:
        _ = label_events(path)

    assert str(path) in str(raised.value)


def test_a_labels_key_does_not_make_a_multi_label_file_readable(
    tmp_path: Path,
) -> None:
    path = _multi_label_with_a_labels_array(tmp_path / "a.npz")

    with pytest.raises(MultiLabelRefused, match=r"multi_label_v1.*load_labels_auto"):
        _ = load_labels_auto(path)
    with pytest.raises(MultiLabelRefused, match=r"multi_label_v1.*label_events"):
        _ = label_events(path)
