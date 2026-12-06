"""A label name with a comma keeps its id in the labels index.

The index stores a file's vocabulary in two text cells. A name such as the BORIS
behavior ``approach, fast`` used to split into two cells on read, which moved every
later name one id along.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.labels_index import (
    decode_label_cell,
    encode_label_ids,
    encode_label_names,
    index_labels_variant,
    label_map_from_cells,
    read_labels_index,
    recode_label_ids,
    write_labels_row,
)
from mosaic.core.pipeline.preview import (
    ArtifactPreview,
    LabelsVariantRef,
    preview_artifact,
)
from tests.helpers import make_dataset

COMMA_NAME = "approach, fast"
VOCABULARY = {0: "none", 1: "approach", 2: COMMA_NAME, 3: "groom", 4: "zigzag"}


def _boris_table() -> pd.DataFrame:
    behaviors = ["approach", COMMA_NAME, "zigzag", "groom"]
    return pd.DataFrame(
        {
            "Observation id": ["obs"] * 4,
            "Subject": ["ant"] * 4,
            "Behavior": behaviors,
            "Start (s)": [0.0, 1.0, 2.0, 3.0],
            "Stop (s)": [0.5, 1.5, 2.5, 3.5],
            "FPS": [2.0] * 4,
        }
    )


def _convert_boris(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "ds")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    _boris_table().to_csv(uploads / "boris.tsv", sep="\t", index=False)
    ds.index_labels_raw(
        [uploads], patterns=["*.tsv"], src_format="boris_aggregated_csv"
    )
    ds.convert_all_labels(kind="behavior", source_format="boris_aggregated_csv")
    return ds


def _file_map(ds: Dataset) -> dict[int, str]:
    row = read_labels_index(ds, "behavior").iloc[0]
    with np.load(ds.resolve_path(str(row["abs_path"])), allow_pickle=True) as npz:
        ids = np.asarray(npz["label_ids"]).ravel().tolist()
        names = np.asarray(npz["label_names"]).ravel().tolist()
    return {int(i): str(name) for i, name in zip(ids, names, strict=True)}


def test_a_converted_comma_name_keeps_the_ids_of_every_later_name(
    tmp_path: Path,
) -> None:
    ds = _convert_boris(tmp_path)

    label_map = ds.get_label_map("behavior")

    assert label_map == _file_map(ds) == VOCABULARY


def test_an_indexed_label_file_with_a_comma_name_keeps_every_id(
    tmp_path: Path,
) -> None:
    ds = _convert_boris(tmp_path)
    variant = str(read_labels_index(ds, "behavior").iloc[0]["run_id"])
    expected = ds.get_label_map("behavior")
    labels_index = ds.get_root("labels") / "behavior" / "index.csv"
    labels_index.unlink()

    _ = index_labels_variant(ds, "behavior", variant)

    assert ds.get_label_map("behavior") == expected


def test_the_preview_names_the_classes_after_a_comma_name_by_id(
    tmp_path: Path,
) -> None:
    ds = _convert_boris(tmp_path)
    row = read_labels_index(ds, "behavior").iloc[0]

    preview = preview_artifact(
        ds,
        LabelsVariantRef("behavior", str(row["run_id"])),
        (str(row["group"]), str(row["sequence"])),
    )

    assert preview.labels is not None
    assert {c.id: c.name for c in preview.labels.classes} == VOCABULARY


def test_a_cell_written_before_the_json_form_still_reads(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = ds.get_root("labels") / "behavior" / "v" / "g__s.npz"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    write_labels_row(
        ds,
        run_id="v",
        group="g",
        sequence="s",
        out_path=path,
        producer="p",
        label_kind="behavior",
        n_frames=0,
        label_ids="0,1,2",
        label_names="none,rest,groom",
    )

    assert ds.get_label_map("behavior") == {0: "none", 1: "rest", 2: "groom"}


def test_cells_decode_to_what_was_encoded() -> None:
    names = ("none", COMMA_NAME, 'say "hi"', "[bracketed]", " padded ")

    assert decode_label_cell(encode_label_names(names)) == list(names)
    assert decode_label_cell(encode_label_ids((0, 1, 2))) == ["0", "1", "2"]
    assert decode_label_cell(encode_label_names(())) == []
    assert decode_label_cell("") == []


@pytest.mark.parametrize(
    ("cell", "expected"),
    [("a,b", ["a", "b"]), ("[unclosed,b", ["[unclosed", "b"]), ("solo", ["solo"])],
)
def test_a_cell_that_is_not_a_json_list_reads_as_comma_separated(
    cell: str, expected: list[str]
) -> None:
    assert decode_label_cell(cell) == expected


def test_a_comma_split_cell_of_an_older_index_is_refused_not_misread(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = ds.get_root("labels") / "behavior" / "v" / "g__s.npz"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    write_labels_row(
        ds,
        run_id="v",
        group="g",
        sequence="s",
        out_path=path,
        producer="p",
        label_kind="behavior",
        n_frames=0,
        label_ids="0,1,2",
        label_names=f"none,{COMMA_NAME},groom",
    )

    with pytest.raises(ValueError, match="3 label_ids and 4 label_names") as raised:
        _ = ds.get_label_map("behavior")

    assert "convert-labels --overwrite" in str(raised.value)


def _preview_of_a_row_with(
    tmp_path: Path, label_ids: str, label_names: str
) -> ArtifactPreview:
    ds = make_dataset(tmp_path / "ds")
    path = ds.get_root("labels") / "behavior" / "v" / "g__s.npz"
    path.parent.mkdir(parents=True)
    np.savez(
        path,
        label_format=np.array("framewise_v1"),
        labels=np.array([0, 1, 2, 3]),
    )
    write_labels_row(
        ds,
        run_id="v",
        group="g",
        sequence="s",
        out_path=path,
        producer="p",
        label_kind="behavior",
        n_frames=4,
        label_ids=label_ids,
        label_names=label_names,
    )
    return preview_artifact(ds, LabelsVariantRef("behavior", "v"), ("g", "s"))


def test_the_preview_names_no_class_of_a_comma_split_cell(tmp_path: Path) -> None:
    preview = _preview_of_a_row_with(
        tmp_path, "0,1,2,3", f"none,approach,{COMMA_NAME},groom,zigzag"
    )

    assert preview.labels is not None
    assert {c.name for c in preview.labels.classes} <= {""}


def test_the_preview_keeps_a_padded_name_as_the_map_does(tmp_path: Path) -> None:
    ids = encode_label_ids((0, 1))
    names = encode_label_names(("none", " padded "))
    preview = _preview_of_a_row_with(tmp_path, ids, names)

    assert preview.labels is not None
    named = {c.id: c.name for c in preview.labels.classes}
    assert {i: named[i] for i in (0, 1)} == label_map_from_cells(ids, names)
    assert named[1] == " padded "


def test_a_vocabulary_whose_ids_and_names_differ_in_length_is_refused() -> None:
    with pytest.raises(ValueError, match="3 label_ids and 4 label_names") as raised:
        _ = label_map_from_cells("0,1,2", f"none,{COMMA_NAME},groom")

    assert "convert-labels --overwrite" in str(raised.value)


def test_cells_pair_each_id_with_the_name_at_its_position() -> None:
    ids = encode_label_ids((0, 1, 2))
    names = encode_label_names(("none", COMMA_NAME, "groom"))

    assert label_map_from_cells(ids, names) == {0: "none", 1: COMMA_NAME, 2: "groom"}


def test_a_custom_converter_row_writes_integer_ids_as_numbers(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    def converter(
        dataset: Dataset,
        labels_root: Path,
        existing_pairs: set[tuple[str, str]],
        overwrite: bool,
    ) -> list[dict[str, object]]:
        path = labels_root / "g__s.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        return [
            {
                "group": "g",
                "sequence": "s",
                "abs_path": str(path),
                "n_frames": 3,
                "label_ids": "0,1,2",
                "label_names": f"none,{COMMA_NAME},groom",
            }
        ]

    assert ds.convert_labels_custom(converter, kind="behavior") == 1

    row = read_labels_index(ds, "behavior").iloc[0]
    assert row["label_ids"] == encode_label_ids((0, 1, 2))
    assert row["label_ids"] == "[0, 1, 2]"


def test_ids_that_read_as_integers_are_written_as_numbers() -> None:
    assert recode_label_ids("0,1,2") == "[0, 1, 2]"
    assert recode_label_ids('["0", "1"]') == "[0, 1]"
    assert recode_label_ids("") == ""
    assert recode_label_ids('["a", "2"]') == '["a", 2]'
