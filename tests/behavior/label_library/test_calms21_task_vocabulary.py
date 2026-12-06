"""A CalMS21 sequence is named by the vocabulary its own file records.

A Task 3 sequence holds one behavior and a background, ``{"approach": 1, "other": 0}``,
and converts under a label kind named by that behavior. Task 1 sequences keep the
``behavior`` kind and their names.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mosaic.behavior.label_library.calms21_behavior import (
    CalMS21BehaviorConverter,
    CalMS21BehaviorParams,
)
from mosaic.core.dataset import Dataset
from mosaic.core.label_converter import LabelEntry, get_label_converter
from mosaic.core.pipeline.labels_identity import (
    labels_variant_root,
    read_empty_label_sources,
)
from mosaic.core.pipeline.labels_index import (
    encode_label_ids,
    encode_label_names,
    read_labels_index,
)
from tests.helpers import make_dataset, write_calms21_npy

_TASK1 = {"attack": 0, "investigation": 1, "mount": 2, "other": 3}
_APPROACH = {"approach": 1, "other": 0}
_GROOM = {"grooming": 1, "other": 0}

_MIXED_SEQUENCES = {
    "annotator-id_0": {
        "task1/train/m1": 3,
        "task3/approach/train/m2": 4,
        "task3/approach/train/m3": 4,
        "task3/grooming/train/m4": 5,
    }
}
_MIXED_VOCABULARIES = {
    "task1/train/m1": _TASK1,
    "task3/approach/train/m2": _APPROACH,
    "task3/approach/train/m3": _APPROACH,
    "task3/grooming/train/m4": _GROOM,
}


def _names(entry: LabelEntry) -> list[str]:
    return [str(name) for name in np.asarray(entry.payload["label_names"])]


def _convert(path: Path, kind: str) -> list[LabelEntry]:
    converter = get_label_converter("calms21_npy", kind)
    return converter.convert(path, CalMS21BehaviorParams(), {"group": ""})


@pytest.fixture
def mixed(tmp_path: Path) -> Path:
    path = tmp_path / "calms21.npy"
    write_calms21_npy(path, _MIXED_SEQUENCES, vocabularies=_MIXED_VOCABULARIES)
    return path


def test_a_task3_behavior_converts_under_its_own_kind_with_the_files_names(
    mixed: Path,
) -> None:
    entries = _convert(mixed, "approach")

    assert [entry.sequence for entry in entries] == [
        "task3__approach__train__m2",
        "task3__approach__train__m3",
    ]
    for entry in entries:
        assert _names(entry) == ["other", "approach"]
        assert entry.label_names == ("other", "approach")
        assert entry.label_ids == (0, 1)


def test_another_behavior_of_the_file_converts_under_its_kind(mixed: Path) -> None:
    [entry] = _convert(mixed, "grooming")

    assert entry.sequence == "task3__grooming__train__m4"
    assert _names(entry) == ["other", "grooming"]


def test_the_behavior_kind_keeps_the_task1_names_and_leaves_task3_to_its_kinds(
    mixed: Path,
) -> None:
    [entry] = _convert(mixed, "behavior")

    assert entry.sequence == "task1__train__m1"
    assert _names(entry) == [
        "attack",
        "investigation",
        "mount",
        "other_interaction",
    ]
    assert entry.label_ids == (0, 1, 2, 3)


def test_a_sequence_without_a_vocabulary_keeps_the_task1_names(tmp_path: Path) -> None:
    path = tmp_path / "plain.npy"
    write_calms21_npy(path, {"annotator-id_0": {"task1/train/m1": 3}})

    [entry] = _convert(path, "behavior")

    assert _names(entry)[-1] == "other_interaction"


@pytest.mark.parametrize(
    "vocabulary",
    [
        {"approach": 0, "other": 1},
        {"approach": 1, "grooming": 2, "other": 0},
        {"attack": 0, "investigation": 1, "mount": 2, "other": 4},
    ],
)
def test_a_vocabulary_that_is_neither_one_behavior_nor_task1_is_refused(
    tmp_path: Path, vocabulary: dict[str, int]
) -> None:
    path = tmp_path / "odd.npy"
    write_calms21_npy(
        path,
        {"annotator-id_0": {"task3/approach/train/odd": 3}},
        vocabularies={"task3/approach/train/odd": vocabulary},
    )

    with pytest.raises(ValueError, match=r"task3/approach/train/odd.*vocabulary"):
        _ = _convert(path, "approach")


def test_the_converter_version_records_the_change_of_names() -> None:
    assert CalMS21BehaviorConverter.version == "0.4"


def _task3_dataset(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    uploads = tmp_path / "uploads"
    write_calms21_npy(
        uploads / "calms21.npy", _MIXED_SEQUENCES, vocabularies=_MIXED_VOCABULARIES
    )
    ds.index_labels_raw([uploads], patterns=["*.npy"], src_format="calms21_npy")
    return ds


def test_a_dataset_converts_each_behavior_into_a_kind_of_its_own(
    tmp_path: Path,
) -> None:
    ds = _task3_dataset(tmp_path)

    approach = ds.convert_all_labels(kind="approach", source_format="calms21_npy")
    grooming = ds.convert_all_labels(kind="grooming", source_format="calms21_npy")
    behavior = ds.convert_all_labels(kind="behavior", source_format="calms21_npy")

    assert (approach.written, grooming.written, behavior.written) == (2, 1, 1)
    index = read_labels_index(ds, "approach")
    assert sorted(index["sequence"]) == [
        "task3__approach__train__m2",
        "task3__approach__train__m3",
    ]
    assert set(index["label_names"]) == {encode_label_names(("other", "approach"))}
    assert set(index["label_ids"]) == {encode_label_ids((0, 1))}
    assert set(read_labels_index(ds, "grooming")["label_names"]) == {
        encode_label_names(("other", "grooming"))
    }
    assert set(read_labels_index(ds, "behavior")["label_names"]) == {
        encode_label_names(("attack", "investigation", "mount", "other_interaction"))
    }
    assert approach.variant != behavior.variant


def test_the_manifest_names_the_ids_of_each_kind(tmp_path: Path) -> None:
    ds = _task3_dataset(tmp_path)
    _ = ds.convert_all_labels(kind="approach", source_format="calms21_npy")

    labels = ds.manifest.meta["labels"]

    assert isinstance(labels, dict)
    section = labels["approach"]
    assert isinstance(section, dict)
    assert section["label_names"] == ["other", "approach"]
    assert section["label_ids"] == [0, 1]


def test_a_kind_that_no_sequence_holds_is_refused_not_left_empty(
    tmp_path: Path,
) -> None:
    ds = _task3_dataset(tmp_path)

    with pytest.raises(
        ValueError,
        match=r"No sequence.*'sniffing'.*kinds: approach, behavior, grooming",
    ):
        _ = ds.convert_all_labels(kind="sniffing", source_format="calms21_npy")

    assert not (ds.get_root("labels") / "sniffing").exists()


def test_a_file_of_other_kinds_added_to_a_converted_kind_is_recorded_not_refused(
    tmp_path: Path,
) -> None:
    ds = _task3_dataset(tmp_path)
    first = ds.convert_all_labels(kind="approach", source_format="calms21_npy")
    write_calms21_npy(
        tmp_path / "uploads" / "grooming_only.npy",
        {"annotator-id_0": {"task3/grooming/train/m9": 5}},
        vocabularies={"task3/grooming/train/m9": _GROOM},
    )
    ds.index_labels_raw(
        [tmp_path / "uploads"], patterns=["*.npy"], src_format="calms21_npy"
    )

    again = ds.convert_all_labels(kind="approach", source_format="calms21_npy")

    assert again.variant == first.variant
    assert again.written == 0
    variant_root = labels_variant_root(
        ds.get_root("labels") / "approach", first.variant
    )
    assert list(read_empty_label_sources(variant_root)) == [
        ds.relative_to_root(tmp_path / "uploads" / "grooming_only.npy")
    ]


def test_a_file_without_sequences_converts_to_nothing_under_any_kind(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    uploads = tmp_path / "uploads"
    write_calms21_npy(uploads / "empty.npy", {"annotator-id_0": {}})
    ds.index_labels_raw([uploads], patterns=["*.npy"], src_format="calms21_npy")

    outcome = ds.convert_all_labels(kind="approach", source_format="calms21_npy")

    assert outcome.written == 0


def test_a_vocabulary_of_non_integer_ids_is_refused_naming_the_sequence(
    tmp_path: Path,
) -> None:
    path = tmp_path / "words.npy"
    write_calms21_npy(
        path,
        {"annotator-id_0": {"task3/approach/train/words": 3}},
        vocabularies={"task3/approach/train/words": {"approach": "yes", "other": 0}},
    )

    with pytest.raises(ValueError, match=r"task3/approach/train/words.*integer ids"):
        _ = _convert(path, "approach")
