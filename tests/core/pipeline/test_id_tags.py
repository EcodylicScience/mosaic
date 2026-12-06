"""The reader of the per-id label format ``id_tags_v1``, shared by its two consumers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.id_tags import IdTagsUnreadable, read_id_tags

from tests.helpers import make_dataset


def _saved(
    ds: Dataset,
    per_id: dict[object, dict[str, object]],
    metadata: dict[str, object] | None = None,
) -> Path:
    return ds.save_id_labels("id_tags", "g", "s", per_id, metadata=metadata)


def test_metadata_is_set_aside_and_every_id_keeps_its_tag(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = _saved(
        ds,
        {0: {"focal": True}, 1: {"focal": False}, 2: {"focal": False}},
        metadata={"source": "csv"},
    )

    read = read_id_tags(path)

    assert read.tags == {
        0: {"focal": True},
        1: {"focal": False},
        2: {"focal": False},
    }
    assert read.metadata == {"source": "csv"}


def test_a_single_id_file_with_metadata_has_no_metadata_field(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = _saved(ds, {0: {"focal": True}}, metadata={"source": "csv"})

    read = read_id_tags(path)

    assert read.tags == {0: {"focal": True}}


def test_numpy_values_keep_their_kind(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = _saved(
        ds,
        {
            0: {"weight": np.float64(0.5), "focal": np.bool_(True)},
            1: {"weight": np.float64(1.5), "focal": np.bool_(False)},
        },
    )

    read = read_id_tags(path)

    assert read.tags[0]["weight"] == 0.5
    assert type(read.tags[0]["weight"]) is float
    assert read.tags[0]["focal"] is True
    assert read.tags[1]["focal"] is False


def test_numpy_ids_key_the_tags_as_python_integers(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = _saved(ds, {np.int64(0): {"a": 1}, np.int64(1): {"a": 2}})

    read = read_id_tags(path)

    assert [type(key) for key in read.tags] == [int, int]


def test_the_dataset_reader_returns_what_the_shared_reader_does(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = _saved(
        ds,
        {0: {"focal": True}, 1: {"focal": False}},
        metadata={"source": "csv"},
    )

    loaded = ds.load_id_labels("id_tags")[("g", "s")]
    read = read_id_tags(path)

    assert loaded["labels"] == read.tags
    assert loaded["metadata"] == read.metadata


def test_a_truncated_file_raises_naming_the_file(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = _saved(ds, {0: {"focal": True}, 1: {"focal": False}})
    path.write_bytes(path.read_bytes()[:40])

    with pytest.raises(IdTagsUnreadable, match=path.name):
        _ = read_id_tags(path)


def test_a_file_without_ids_raises_naming_the_file(tmp_path: Path) -> None:
    path = tmp_path / "g__s.npz"
    np.savez(path, focal=np.asarray([True]))

    with pytest.raises(IdTagsUnreadable, match="g__s.npz"):
        _ = read_id_tags(path)
