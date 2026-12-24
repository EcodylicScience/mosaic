"""``id-tag-columns`` attaches an id file's values as they are stored.

A file written by a direct ``save_id_labels`` call can hold NumPy scalars; each
attaches as the Python value it stores. The run's identifier follows the content of
the files it reads, and an entry without a file carries the same columns as the rest.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.helpers import identity_columns
from mosaic.behavior.feature_library.id_tag_columns import IdTagColumns
from mosaic.cli._features import build_feature
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.loading import load_parquet_dataframe
from mosaic.core.pipeline.stored_table import StoredTable
from mosaic.core.pipeline.types import ParquetLoadSpec, Result

from tests.helpers import add_track_sequences, make_dataset


def _attached(
    ds: Dataset, per_id_labels: dict[object, dict[str, object]]
) -> pd.DataFrame:
    """The columns ``id-tag-columns`` attaches to one entry whose ids are 0 and 1."""
    path = ds.save_id_labels("id_tags", "g", "s", per_id_labels)
    feature = IdTagColumns()
    feature.load_state(Path("."), {}, {"labels": {("g", "s"): path}})
    rows = pd.DataFrame({"group": "g", "sequence": "s", "frame": [0, 1], "id": [0, 1]})
    return feature.apply(rows)


def test_a_numpy_string_field_stays_text_and_attaches(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    out = _attached(
        ds,
        {0: {"genotype": np.str_("WT")}, 1: {"genotype": np.str_("KO")}},
    )

    assert out["genotype"].tolist() == ["WT", "KO"]
    assert all(type(value) is str for value in out["genotype"])


def test_a_numeric_looking_string_keeps_its_zeros(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    out = _attached(
        ds,
        {
            0: {"rfid": np.str_("000004395862")},
            1: {"rfid": np.str_("000004395863")},
        },
    )

    assert out["rfid"].tolist() == ["000004395862", "000004395863"]


def test_a_numpy_float_stays_a_float(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    out = _attached(
        ds, {0: {"weight": np.float64(2.5)}, 1: {"weight": np.float64(3.75)}}
    )

    assert out["weight"].tolist() == [2.5, 3.75]


def test_a_numpy_bool_stays_a_bool(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    out = _attached(ds, {0: {"focal": np.bool_(True)}, 1: {"focal": np.bool_(False)}})

    assert out["focal"].tolist() == [True, False]
    assert out["focal"].dtype == bool


def test_a_numpy_integer_becomes_an_int(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    out = _attached(ds, {0: {"cohort": np.int64(7)}, 1: {"cohort": np.int64(8)}})

    assert out["cohort"].tolist() == [7, 8]


def test_numpy_ids_key_the_tags(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    out = _attached(
        ds,
        {np.int64(0): {"genotype": "WT"}, np.int64(1): {"genotype": "KO"}},
    )

    assert out["genotype"].tolist() == ["WT", "KO"]


def test_a_csv_authored_file_attaches_as_before(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    csv = tmp_path / "meta.csv"
    csv.write_text(
        "group,sequence,id,genotype,weight,cohort\ng,s,0,WT,2.5,7\ng,s,1,KO,3.75,8\n"
    )
    (path,) = ds.convert_id_tags_from_csv(csv_path=csv, csv_type="multi")

    feature = IdTagColumns()
    feature.load_state(Path("."), {}, {"labels": {("g", "s"): path}})
    rows = pd.DataFrame({"group": "g", "sequence": "s", "frame": [0, 1], "id": [0, 1]})
    out = feature.apply(rows)

    assert out["cohort"].tolist() == [7, 8]
    assert out["genotype"].tolist() == ["WT", "KO"]
    assert out["weight"].tolist() == [2.5, 3.75]


def _tracks() -> pd.DataFrame:
    """Two frames of each of three ids, with a column the feature does not carry."""
    rows = [
        {
            "frame": frame,
            "time": frame / 30.0,
            "id": identity,
            "group": "g",
            "sequence": "s",
            "X": float(frame + identity),
        }
        for frame in range(2)
        for identity in (0, 1, 2)
    ]
    return pd.DataFrame(rows)


def test_the_identity_columns_copy_what_the_input_has_and_fill_the_rest() -> None:
    tracks = _tracks()

    kept = identity_columns(tracks)
    filled = identity_columns(tracks[["frame", "X"]])

    assert list(kept.columns) == ["frame", "time", "group", "sequence", "id"]
    pd.testing.assert_frame_equal(kept, tracks[list(kept.columns)])
    assert list(filled.columns) == ["frame", "group", "sequence", "id"]
    assert filled["group"].tolist() == [""] * 6
    assert filled["id"].isna().all()


def test_a_file_with_metadata_and_three_ids_tags_every_id(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = ds.save_id_labels(
        "id_tags",
        "g",
        "s",
        {0: {"genotype": "WT"}, 1: {"genotype": "KO"}, 2: {"genotype": "WT"}},
        metadata={"source": "csv"},
    )
    feature = IdTagColumns()
    feature.load_state(Path("."), {}, {"labels": {("g", "s"): path}})
    rows = pd.DataFrame(
        {"group": "g", "sequence": "s", "frame": [0, 0, 0], "id": [0, 1, 2]}
    )

    out = feature.apply(rows)

    assert out["genotype"].tolist() == ["WT", "KO", "WT"]
    assert "meta__source" not in out.columns


def _tagged_dataset(tmp_path: Path) -> Dataset:
    """Two entries of two ids each, the first of them tagged with its focal id."""
    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"), n_rows=4, n_ids=2)
    return ds


def _convert_focal(ds: Dataset, csv: Path, focal_id: int, *, overwrite: bool) -> None:
    _ = csv.write_text(f"group,sequence,focal_id\ng,s1,{focal_id}\n")
    _ = ds.convert_id_tags_from_csv(
        csv_path=csv, csv_type="focal", all_ids=[0, 1], overwrite=overwrite
    )


def _tags_run(ds: Dataset) -> Result[str]:
    return ds.run_feature(build_feature("id-tag-columns", None, None))


def _focal_ids(ds: Dataset, run: Result[str], sequence: str) -> list[int]:
    assert run.run_id is not None
    path = ds.get_root("features") / run.feature / run.run_id / f"g__{sequence}.parquet"
    frame = pd.read_parquet(path)
    return sorted(set(frame.loc[frame["focal"].astype(bool), "id"].astype(int)))


def _consumer(ds: Dataset, tags: Result[str]) -> Result[str]:
    assert tags.run_id is not None
    consumer = build_feature(
        "frame-aggregate",
        [{"feature": tags.feature, "run_id": tags.run_id}],
        {"columns": ["focal"]},
    )
    return ds.run_feature(consumer)


def test_a_different_focal_fish_gives_new_identifiers_and_new_values(
    tmp_path: Path,
) -> None:
    ds = _tagged_dataset(tmp_path)
    csv = tmp_path / "focal.csv"
    _convert_focal(ds, csv, 0, overwrite=False)
    first = _tags_run(ds)
    first_consumer = _consumer(ds, first)

    _convert_focal(ds, csv, 1, overwrite=True)
    second = _tags_run(ds)
    second_consumer = _consumer(ds, second)

    assert second.run_id != first.run_id
    assert second_consumer.run_id != first_consumer.run_id
    assert _focal_ids(ds, first, "s1") == [0]
    assert _focal_ids(ds, second, "s1") == [1]


def test_converting_the_same_csv_again_keeps_both_identifiers(tmp_path: Path) -> None:
    ds = _tagged_dataset(tmp_path)
    csv = tmp_path / "focal.csv"
    _convert_focal(ds, csv, 0, overwrite=False)
    first = _tags_run(ds)
    first_consumer = _consumer(ds, first)

    _convert_focal(ds, csv, 0, overwrite=True)
    second = _tags_run(ds)
    second_consumer = _consumer(ds, second)

    assert second.run_id == first.run_id
    assert second_consumer.run_id == first_consumer.run_id


def test_tags_added_for_a_sequence_without_any_give_a_new_identifier(
    tmp_path: Path,
) -> None:
    ds = _tagged_dataset(tmp_path)
    csv = tmp_path / "focal.csv"
    _convert_focal(ds, csv, 0, overwrite=False)
    first = _tags_run(ds)

    _ = csv.write_text("group,sequence,focal_id\ng,s2,1\n")
    _ = ds.convert_id_tags_from_csv(csv_path=csv, csv_type="focal", all_ids=[0, 1])
    second = _tags_run(ds)

    assert second.run_id != first.run_id
    assert _focal_ids(ds, second, "s2") == [1]


def test_a_sequence_without_a_labels_file_yields_null_field_columns(
    tmp_path: Path,
) -> None:
    ds = _tagged_dataset(tmp_path)
    _convert_focal(ds, tmp_path / "focal.csv", 0, overwrite=False)

    run = _tags_run(ds)

    assert run.run_id is not None
    root = ds.get_root("features") / run.feature / run.run_id
    untagged = pd.read_parquet(root / "g__s2.parquet")
    assert len(untagged) == 8
    assert "focal" in untagged.columns
    assert untagged["focal"].isna().all()
    assert sorted(untagged["id"].unique()) == [0, 1]


def test_a_consumer_merges_the_columns_of_a_sequence_without_labels(
    tmp_path: Path,
) -> None:
    ds = _tagged_dataset(tmp_path)
    _convert_focal(ds, tmp_path / "focal.csv", 0, overwrite=False)
    run = _tags_run(ds)
    assert run.run_id is not None
    root = ds.get_root("features") / run.feature / run.run_id

    merged = load_parquet_dataframe(
        StoredTable(root / "g__s2.parquet"), ParquetLoadSpec()
    )

    assert merged is not None
    assert "focal" in merged.columns


def test_every_entry_carries_the_union_of_the_fields_of_the_files_read(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    path_a = ds.save_id_labels("id_tags", "g", "a", {0: {"strain": "x"}})
    path_b = ds.save_id_labels("id_tags", "g", "b", {0: {"weight": 1.5}})
    feature = IdTagColumns()
    feature.load_state(
        Path("."), {}, {"labels": {("g", "a"): path_a, ("g", "b"): path_b}}
    )

    for sequence in ("a", "b", "c"):
        rows = pd.DataFrame(
            {"group": "g", "sequence": sequence, "frame": [0], "id": [0]}
        )
        out = feature.apply(rows)
        assert list(out.columns)[-2:] == ["strain", "weight"], sequence

    labeled = feature.apply(
        pd.DataFrame({"group": "g", "sequence": "a", "frame": [0], "id": [0]})
    )
    assert labeled["strain"].tolist() == ["x"]
    assert labeled["weight"].isna().all()


def test_an_unreadable_labels_file_fails_the_run_naming_the_file(
    tmp_path: Path,
) -> None:
    ds = _tagged_dataset(tmp_path)
    csv = tmp_path / "focal.csv"
    _convert_focal(ds, csv, 0, overwrite=False)
    path = ds.get_root("labels") / "id_tags" / "g__s1.npz"
    path.write_bytes(path.read_bytes()[:40])

    with pytest.raises(Exception, match="g__s1.npz"):
        _ = _tags_run(ds)


def test_an_unreadable_file_raises_from_load_state(tmp_path: Path) -> None:
    broken = tmp_path / "g__s1.npz"
    _ = broken.write_bytes(b"not an archive")
    feature = IdTagColumns()

    with pytest.raises(ValueError, match="g__s1.npz"):
        _ = feature.load_state(Path("."), {}, {"labels": {("g", "s1"): broken}})
