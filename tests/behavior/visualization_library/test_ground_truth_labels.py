"""Playback reads the ground-truth labels of an entry as every label reader does."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mosaic.behavior.visualization_library.data_loading import load_ground_truth_labels
from mosaic.core.dataset import Dataset
from mosaic.core.label_intervals import LabelSegments, SegmentsOnlyLabels
from mosaic.core.multi_label import MultiLabelRefused
from mosaic.core.pipeline.labels_source import resolve_labels_source
from mosaic.core.pipeline.types import DependencyLookup, GroundTruthLabelsSource
from mosaic.core.revision_labels import LabelInput
from tests.helpers import (
    GROOM,
    SOURCE_ENTRIES,
    add_labels,
    add_multi_label_labels,
    add_segments_only_labels,
    copy_of,
    labelled_source,
    linked_individual,
    make_dataset,
    revision_source,
    scored_event,
    write_sparse_labels,
)

OWN_VARIANT = "convert-labels-calms21_npy.0.3-bbbbbbbbbb"
"""A variant the copy converts one entry into."""


def _lookup_of(ds: Dataset) -> DependencyLookup:
    """The labels lookup of the default source, as the overlay run reads it."""
    return resolve_labels_source(ds, None, "labels", GroundTruthLabelsSource()).lookup


def _entry_file(ds: Dataset, group: str, sequence: str) -> LabelInput:
    """The file the labels lookup answers for the entry."""
    return _lookup_of(ds)[(group, sequence)]


def test_a_copy_plays_back_its_sources_labels(tmp_path: Path) -> None:
    source = labelled_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy")
    group, sequence = SOURCE_ENTRIES[0]

    labels = load_ground_truth_labels(_entry_file(copy, group, sequence))

    assert labels["label_id"].tolist() == [0]
    assert labels["label_name"].tolist() == ["attack"]


def test_an_own_variant_of_an_entry_is_played_back_over_the_linked_one(
    tmp_path: Path,
) -> None:
    source = labelled_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy")
    group, sequence = SOURCE_ENTRIES[0]
    _ = add_labels(copy, group, sequence, [(0, 0, 1, 2)], run_id=OWN_VARIANT)

    labels = load_ground_truth_labels(_entry_file(copy, group, sequence))

    assert labels["label_name"].tolist() == ["mount"]


def test_two_own_variants_of_an_entry_raise(tmp_path: Path) -> None:
    source = labelled_source(tmp_path / "source")
    group, sequence = SOURCE_ENTRIES[0]
    _ = add_labels(source, group, sequence, [(0, 0, 1, 2)], run_id=OWN_VARIANT)

    with pytest.raises(ValueError, match="labels_run_id"):
        _ = _entry_file(source, group, sequence)


def test_a_file_gives_its_frames_labels_names_and_ids(tmp_path: Path) -> None:
    path = write_sparse_labels(
        tmp_path / "labels.npz", [(0, 1, 2, 1), (4, -1, -1, 3), (5, 2, -1, 0)]
    )

    labels = load_ground_truth_labels(path)

    assert labels["frame"].tolist() == [0, 4, 5]
    assert labels["label_id"].tolist() == [1, 3, 0]
    assert labels["label_name"].tolist() == ["investigation", "other", "attack"]
    assert labels["id1"].tolist() == [1, -1, 2]
    assert labels["id2"].tolist() == [2, -1, -1]


def test_an_entry_of_a_revision_gives_its_events_by_the_objects_of_its_tracks(
    tmp_path: Path,
) -> None:
    source = revision_source(
        tmp_path,
        [
            linked_individual(21, 0, scored=(0, 9)),
            linked_individual(22, 1, scored=(0, 9)),
        ],
        [scored_event(21, GROOM, 2, 4), scored_event(22, GROOM, 6, 7)],
    )

    labels = load_ground_truth_labels(source)

    grooming = labels[labels["label_name"] == "groom"]
    first = grooming[grooming["id1"] == 0]
    assert first["frame"].tolist() == [2, 3, 4]
    assert first["id2"].tolist() == [-1, -1, -1]
    assert grooming[grooming["id1"] == 1]["frame"].tolist() == [6, 7]


def test_a_dense_file_is_indexed_from_frame_zero(tmp_path: Path) -> None:
    path = tmp_path / "dense.npz"
    np.savez(path, labels=np.array([0, 0, 2, 1]))

    labels = load_ground_truth_labels(path)

    assert labels["frame"].tolist() == [0, 1, 2, 3]
    assert labels["label_id"].tolist() == [0, 0, 2, 1]
    assert "id1" not in labels.columns


def test_a_labels_array_of_two_dimensions_is_refused_naming_the_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "wide.npz"
    np.savez(path, labels=np.zeros((5, 2), dtype=np.int64))

    with pytest.raises(ValueError, match=r"wide\.npz.*2 dimensions.*\(5, 2\)"):
        _ = load_ground_truth_labels(path)


def test_absent_labels_have_no_entry_in_the_lookup(tmp_path: Path) -> None:
    empty = make_dataset(tmp_path / "empty")
    source = labelled_source(tmp_path / "source")

    assert _lookup_of(empty) == {}
    assert ("g", "other") not in _lookup_of(source)


def test_a_segments_only_file_is_refused_by_playback(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    segments = LabelSegments(
        start_frame=np.array([0]), end_frame=np.array([5]), label=np.array([1])
    )
    path = add_segments_only_labels(ds, "g", "s1", segments, names=["rest", "chase"])

    with pytest.raises(
        SegmentsOnlyLabels, match=r"segments_v1.*load_ground_truth_labels"
    ):
        _ = load_ground_truth_labels(path)


def test_a_multi_label_file_is_refused_by_playback(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = add_multi_label_labels(
        ds,
        "g",
        "s1",
        [(0, -1, 1, 0, 5)],
        [(0, -1, 1, 0, 10)],
        names=["rest", "chase"],
    )

    with pytest.raises(
        MultiLabelRefused,
        match=r"multi_label_v1.*load_ground_truth_labels.*"
        r"The overlay draws one class per frame\.",
    ) as raised:
        _ = load_ground_truth_labels(path)

    assert str(path) in str(raised.value)
