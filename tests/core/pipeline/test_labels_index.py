"""The typed per-kind labels index, its resolver, and the conversion flow."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from operator import methodcaller
from pathlib import Path
from typing import Annotated, ClassVar, override

import numpy as np
import pandas as pd
import pytest
from pydantic import TypeAdapter, ValidationError

from mosaic.core.dataset import Dataset, LabelConversionOutcome
from mosaic.core.entry import EntryKeyCollisionError
from mosaic.core.helpers import place_label_payload
from mosaic.core.label_intervals import LabelSegments, SegmentsOnlyLabels
from mosaic.core.multi_label import MULTI_LABEL_FORMAT, MultiLabelRefused
from mosaic.core.label_converter import (
    LABEL_CONVERTERS,
    LabelConverter,
    LabelConvertParams,
    LabelEntry,
)
from mosaic.core.params import Declared
from mosaic.core.pipeline.composition import SourceMember, labels_raw_composition
from mosaic.core.pipeline.labels_index import (
    LABELS_INDEX_COLUMNS,
    LabelsRowDraft,
    LABELS_ROWS_PATH_COLUMNS,
    encode_label_ids,
    encode_label_names,
    empty_labels_frame,
    index_labels_variant,
    labels_index_path,
    labels_rows,
    read_labels_index,
    readable_label_kinds,
    select_label_variant_rows,
    write_labels_row,
    write_labels_rows,
)
from mosaic.core.pipeline.sequence_index import write_sequence_compositions
from mosaic.core.pipeline.types import (
    GroundTruthLabelsSource,
    LabelsSourceSpec,
    NpzLoadSpec,
    ResultColumn,
)
from mosaic.core.root_lookup import RootLookup
from tests.helpers import (
    LABELS_VARIANT,
    SOURCE_ENTRIES,
    ListedEntries,
    ListedEntriesParams,
    SecondsEntries,
    SharedKeyRefusingEntries,
    add_labels,
    add_multi_label_labels,
    add_segments_only_labels,
    add_track_sequences,
    add_tracks_table,
    assert_tree_unchanged,
    calms21_dataset,
    copy_of,
    dropped_frame_tracks,
    labelled_source,
    make_dataset,
    multi_label_payload,
    portable_columns,
    run_child,
    track_table,
    tree_snapshot,
    write_listed_entries,
    write_painted_recording,
    write_segments_only_labels,
)


def _frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=pd.Index(["group", "sequence", "run_id"]))


def _merged(*rows: tuple[str, str, str]) -> pd.DataFrame:
    """Merged rows of ``(sequence, run_id, link_id)`` in group ``g``, nearest first."""
    return pd.DataFrame(
        [
            {"group": "g", "sequence": sequence, "run_id": run_id, "link_id": link}
            for sequence, run_id, link in rows
        ],
        columns=pd.Index(["group", "sequence", "run_id", "link_id"]),
    )


def _resolved(frame: pd.DataFrame) -> list[tuple[str, str]]:
    """Each resolved row's ``(sequence, run_id)``."""
    return list(zip(frame["sequence"], frame["run_id"], strict=True))


# --- select_label_variant_rows -------------------------------------------------


def test_absent_index_reads_as_empty_full_schema(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    frame = read_labels_index(ds, "behavior")
    assert frame.empty
    assert list(frame.columns) == LABELS_INDEX_COLUMNS


def test_select_single_variant(tmp_path: Path) -> None:
    df = _frame([{"group": "", "sequence": "s", "run_id": "v1"}])
    out = select_label_variant_rows(df)
    assert list(out["run_id"]) == ["v1"]


def test_labelled_supersedes_unlabelled(tmp_path: Path) -> None:
    # A migrated dataset holds an empty-run_id row; the first re-conversion writes
    # a labelled one beside it. Resolving with None must take the labelled one,
    # not raise on the pair.
    df = _frame(
        [
            {"group": "", "sequence": "s", "run_id": ""},
            {"group": "", "sequence": "s", "run_id": "v1"},
        ]
    )
    out = select_label_variant_rows(df)
    assert list(out["run_id"]) == ["v1"]


def test_two_genuine_recipes_raise(tmp_path: Path) -> None:
    df = _frame(
        [
            {"group": "", "sequence": "s", "run_id": "v1"},
            {"group": "", "sequence": "s", "run_id": "v2"},
        ]
    )
    with pytest.raises(ValueError, match="labels_run_id"):
        select_label_variant_rows(df)


def test_explicit_run_id_selects_exactly(tmp_path: Path) -> None:
    df = _frame(
        [
            {"group": "", "sequence": "s", "run_id": "v1"},
            {"group": "", "sequence": "s", "run_id": "v2"},
        ]
    )
    out = select_label_variant_rows(df, "v2")
    assert list(out["run_id"]) == ["v2"]


def test_empty_run_id_selects_unlabelled(tmp_path: Path) -> None:
    df = _frame(
        [
            {"group": "", "sequence": "s", "run_id": ""},
            {"group": "", "sequence": "s", "run_id": "v1"},
        ]
    )
    out = select_label_variant_rows(df, "")
    assert list(out["run_id"]) == [""]


def test_empty_frame_stays_empty() -> None:
    out = select_label_variant_rows(empty_labels_frame())
    assert out.empty


def test_an_own_variant_of_an_entry_wins_and_the_linked_one_serves_the_rest() -> None:
    rows = _merged(("a", "own", ""), ("a", "linked", "L"), ("b", "linked", "L"))

    assert _resolved(select_label_variant_rows(rows)) == [
        ("a", "own"),
        ("b", "linked"),
    ]


def test_two_variants_of_an_entry_within_one_dataset_still_raise() -> None:
    own = _merged(("a", "v1", ""), ("a", "v2", ""), ("a", "linked", "L"))
    linked = _merged(("a", "v1", "L"), ("a", "v2", "L"))

    for rows in (own, linked):
        with pytest.raises(ValueError, match="labels_run_id"):
            _ = select_label_variant_rows(rows)


def test_an_own_unlabelled_row_wins_over_a_linked_labelled_row() -> None:
    rows = _merged(("a", "", ""), ("a", "linked", "L"))

    assert _resolved(select_label_variant_rows(rows)) == [("a", "")]


def test_a_frame_without_a_link_column_resolves_within_one_dataset() -> None:
    rows = _merged(("a", "", ""), ("a", "v1", ""), ("b", "v1", "")).drop(
        columns="link_id"
    )

    assert _resolved(select_label_variant_rows(rows)) == [("a", "v1"), ("b", "v1")]


def test_a_named_variant_is_selected_from_either_dataset() -> None:
    rows = _merged(("a", "own", ""), ("a", "linked", "L"), ("b", "linked", "L"))

    assert _resolved(select_label_variant_rows(rows, "linked")) == [
        ("a", "linked"),
        ("b", "linked"),
    ]
    assert _resolved(select_label_variant_rows(rows, "own")) == [("a", "own")]


# --- labels_rows: converted labels through a link ------------------------------

OWN_VARIANT = "convert-labels-calms21_npy.0.3-bbbbbbbbbb"
"""A variant the copy converts for itself."""


def test_a_copy_reads_its_sources_labels_rows_named_by_the_link(
    tmp_path: Path,
) -> None:
    source = labelled_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy")
    held = read_labels_index(source, "behavior")

    rows = labels_rows(copy, "behavior")

    assert _resolved(rows) == _resolved(held)
    assert set(rows["link_id"]) == {f"source-{source.uuid}"}
    for column in ("abs_path", "source_abs_path"):
        paths = [Path(str(cell)) for cell in rows[column]]
        assert all(path.is_absolute() for path in paths), column
        assert [path.resolve() for path in paths] == [
            source.resolve_path(str(cell)).resolve() for cell in held[column]
        ], column


def test_labels_rows_of_a_dataset_without_links_are_its_own_index(
    tmp_path: Path,
) -> None:
    source = labelled_source(tmp_path / "source")

    rows = labels_rows(source, "behavior")

    pd.testing.assert_frame_equal(
        rows, read_labels_index(source, "behavior").assign(link_id="")
    )


def test_a_models_only_link_adds_no_labels_row(tmp_path: Path) -> None:
    source = labelled_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy", provides=("models",))

    assert labels_rows(copy, "behavior").empty


def test_the_linked_labels_path_columns_are_the_portability_passes_columns(
    tmp_path: Path,
) -> None:
    probe = labelled_source(tmp_path / "probe")

    columns = portable_columns(
        probe, probe.get_root("labels") / "behavior" / "index.csv"
    )

    assert columns == set(LABELS_ROWS_PATH_COLUMNS)


def test_the_readable_label_kinds_list_the_own_kinds_first_each_once(
    tmp_path: Path,
) -> None:
    source = labelled_source(tmp_path / "source")
    group, sequence = SOURCE_ENTRIES[0]
    _ = add_labels(source, group, sequence, [(0, 0, 1, 0)], label_kind="alpha")
    copy = copy_of(source, tmp_path / "copy")
    _ = add_labels(copy, group, sequence, [(0, 0, 1, 1)], run_id=OWN_VARIANT)

    assert readable_label_kinds(copy) == ["behavior", "alpha"]


def test_an_own_conversion_of_an_entry_wins_over_its_linked_variant(
    tmp_path: Path,
) -> None:
    source = labelled_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy")
    (group, first), (_, second) = SOURCE_ENTRIES
    _ = add_labels(copy, group, first, [(0, 0, 1, 1)], run_id=OWN_VARIANT)

    resolved = select_label_variant_rows(labels_rows(copy, "behavior"))

    assert _resolved(resolved) == [(first, OWN_VARIANT), (second, LABELS_VARIANT)]
    assert list(resolved["link_id"]) == ["", f"source-{source.uuid}"]


def test_the_dataset_label_readers_of_a_copy_read_its_sources_labels(
    tmp_path: Path,
) -> None:
    source = labelled_source(tmp_path / "source")
    group, sequence = SOURCE_ENTRIES[0]
    ids_path = source.get_root("labels") / "id_tags" / "v" / "g__s1.npz"
    ids_path.parent.mkdir(parents=True)
    np.savez(ids_path, ids=np.array([0, 1]), name=np.array(["left", "right"]))
    write_labels_row(
        source,
        run_id="v",
        group=group,
        sequence=sequence,
        out_path=ids_path,
        producer="author-id-tags",
        label_kind="id_tags",
        n_frames=0,
    )
    copy = copy_of(source, tmp_path / "copy")

    labels = copy.load_labels(group, sequence, "behavior")
    id_labels = copy.load_id_labels("id_tags")

    assert (
        labels["labels"].tolist()
        == source.load_labels(group, sequence)["labels"].tolist()
    )
    assert copy.get_label_map("behavior") == source.get_label_map("behavior")
    assert id_labels[(group, sequence)]["labels"] == {
        0: {"name": "left"},
        1: {"name": "right"},
    }


# --- write_labels_row: consumed_composition wiring ----------------------------


def test_write_labels_row_records_labels_raw_composition(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    # A labels_raw composition for the entry, as index_labels_raw would project.
    members = [SourceMember(name="s.csv", digest="deadbeef", algo="md5")]
    comp = labels_raw_composition(members)
    _ = write_sequence_compositions(ds, "labels_raw", compositions={("", "s"): comp})
    # A label table for the same entry, converted from labels_raw.
    out_path = ds.get_root("labels") / "behavior" / "v1" / "s.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, labels=np.array([0, 1]))
    write_labels_row(
        ds,
        run_id="v1",
        group="",
        sequence="s",
        out_path=out_path,
        producer="convert-labels-boris_aggregated_csv",
        label_kind="behavior",
        label_format="individual_pair_v1",
        n_frames=2,
        source="s.csv",
        source_md5="deadbeef",
        consumed_source_roots=("labels_raw",),
    )
    row = read_labels_index(ds, "behavior").iloc[0]
    assert row["consumed_source_roots"] == "labels_raw"
    assert row["consumed_composition"] == comp.digest
    assert row["producer"] == "convert-labels-boris_aggregated_csv"


def test_authored_row_records_no_source_root(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    out_path = ds.get_root("labels") / "id_tags" / "s.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, ids=np.array([0]))
    write_labels_row(
        ds,
        run_id="",
        group="",
        sequence="s",
        out_path=out_path,
        producer="authored",
        label_kind="id_tags",
        label_format="id_tags_v1",
        n_frames=1,
    )
    row = read_labels_index(ds, "id_tags").iloc[0]
    assert row["consumed_source_roots"] == ""
    assert row["consumed_composition"] == ""
    assert row["run_id"] == ""


def test_an_absent_group_is_recorded_as_empty(tmp_path: Path) -> None:
    """The labels writer takes ``object`` for the same reason the tracks one does.

    A caller reading a cell off a pandas ``Series`` gets a float NaN for a blank,
    and ``str()`` of that is the word -- which passes ``validate_entry_name`` and
    then names an entry nothing else knows about.
    """
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    out_path = ds.get_root("labels") / "behavior" / "v1" / "s.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, labels=np.array([0]))

    write_labels_row(
        ds,
        run_id="v1",
        group=float("nan"),
        sequence="s",
        out_path=out_path,
        producer="convert-labels-x",
        label_kind="behavior",
        label_format="individual_pair_v1",
        n_frames=1,
    )

    row = read_labels_index(ds, "behavior").iloc[0]
    assert str(row["group"]) == ""
    assert str(row["sequence"]) == "s"


# --- write_labels_rows: one write of many rows -------------------------------

_BATCH_RUN = "convert-labels-x.0.1-aaaaaaaaaa"


def _labels_draft(
    ds: Dataset, sequence: str, *, group: str = "", source_md5: str = ""
) -> LabelsRowDraft:
    out_path = ds.get_root("labels") / "behavior" / _BATCH_RUN / f"{sequence}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, labels=np.array([0, 1]))
    return LabelsRowDraft(
        run_id=_BATCH_RUN,
        group=group,
        sequence=sequence,
        out_path=out_path,
        producer="convert-labels-x",
        label_kind="behavior",
        label_format="individual_pair_v1",
        n_frames=2,
        label_ids="0,1",
        label_names="none,other",
        source_md5=source_md5,
    )


def test_a_batch_of_label_drafts_gives_the_index_of_the_same_rows_written_one_by_one(
    tmp_path: Path,
) -> None:
    batched = make_dataset(tmp_path / "a", save=False, ensure_roots=False)
    single = make_dataset(tmp_path / "b", save=False, ensure_roots=False)
    names = [f"s{i}" for i in range(5)]

    write_labels_rows(batched, [_labels_draft(batched, name) for name in names])
    for name in names:
        draft = _labels_draft(single, name)
        write_labels_row(
            single,
            run_id=draft.run_id,
            group=draft.group,
            sequence=draft.sequence,
            out_path=draft.out_path,
            producer=draft.producer,
            label_kind=draft.label_kind,
            label_format=draft.label_format,
            n_frames=draft.n_frames,
            label_ids=draft.label_ids,
            label_names=draft.label_names,
        )

    def cells(ds: Dataset) -> list[list[object]]:
        frame = read_labels_index(ds, "behavior").drop(columns=["started_at"])
        return frame.to_numpy().tolist()

    assert cells(batched) == cells(single)
    assert len(cells(batched)) == len(names)


def test_a_batch_of_label_drafts_keeps_the_last_draft_of_an_entry_it_names_twice(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)

    write_labels_rows(
        ds,
        [
            _labels_draft(ds, "a", source_md5="1"),
            _labels_draft(ds, "b"),
            _labels_draft(ds, "a", source_md5="2"),
        ],
    )

    index = read_labels_index(ds, "behavior")
    assert list(index["sequence"]) == ["b", "a"]
    assert list(index["source_md5"]) == ["", "2"]


def test_a_batch_of_label_drafts_with_a_colliding_entry_writes_none_of_it(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    write_labels_rows(ds, [_labels_draft(ds, "a__x")])

    with pytest.raises(EntryKeyCollisionError):
        write_labels_rows(
            ds, [_labels_draft(ds, "fresh"), _labels_draft(ds, "x", group="a")]
        )

    assert list(read_labels_index(ds, "behavior")["sequence"]) == ["a__x"]


def test_a_batch_of_label_drafts_of_two_kinds_is_refused_and_writes_none_of_it(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    other = replace(_labels_draft(ds, "b"), label_kind="other")

    with pytest.raises(ValueError, match="kind"):
        write_labels_rows(ds, [_labels_draft(ds, "a"), other])

    assert read_labels_index(ds, "behavior").empty
    assert read_labels_index(ds, "other").empty


def test_an_empty_batch_of_label_drafts_creates_no_index(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)

    write_labels_rows(ds, [])

    assert not (ds.get_root("labels") / "behavior" / "index.csv").exists()


# --- convert_all_labels end to end --------------------------------------------


def test_convert_all_labels_hash_dir_and_reconvert(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    src = tmp_path / "uploads"
    src.mkdir()
    np.save(
        src / "f1.npy",
        {"g": {"s1": {"annotations": [0, 1, 2, 3]}}},
        allow_pickle=True,
    )
    ds.index_labels_raw([src], patterns=["*.npy"], src_format="calms21_npy")
    ds.convert_all_labels(kind="behavior", source_format="calms21_npy")

    idx = read_labels_index(ds, "behavior")
    variant_a = next(str(r) for r in idx["run_id"] if str(r))
    assert set(idx["consumed_source_roots"]) == {"labels_raw"}
    vdir = ds.get_root("labels") / "behavior" / variant_a
    assert (vdir / "g__s1.npz").exists()
    assert (vdir / "params.json").exists()
    original = (vdir / "g__s1.npz").read_bytes()

    # Re-convert with different params: a new variant beside the old, old untouched.
    ds.convert_all_labels(
        kind="behavior",
        source_format="calms21_npy",
        params={"resident_id": 7, "intruder_id": 8},
    )
    idx2 = read_labels_index(ds, "behavior")
    variants = sorted(set(idx2["run_id"]))
    assert len(variants) == 2
    assert (vdir / "g__s1.npz").read_bytes() == original

    # Two labelled variants for one entry -> resolving without a selector raises.
    with pytest.raises(ValueError, match="labels_run_id"):
        select_label_variant_rows(idx2)
    picked = select_label_variant_rows(idx2, variant_a)
    assert set(picked["run_id"]) == {variant_a}


def test_load_labels_resolves_and_reads(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    src = tmp_path / "uploads"
    src.mkdir()
    np.save(
        src / "f1.npy",
        {"g": {"s1": {"annotations": [0, 1, 2, 3, 0]}}},
        allow_pickle=True,
    )
    ds.index_labels_raw([src], patterns=["*.npy"], src_format="calms21_npy")
    ds.convert_all_labels(kind="behavior", source_format="calms21_npy")
    data = ds.load_labels("g", "s1", "behavior")
    assert data["labels"].tolist() == [0, 1, 2, 3, 0]
    assert ds.get_label_map("behavior")[0] == "attack"


# --- segments-only files ------------------------------------------------------

_SEGMENTS = LabelSegments(
    start_frame=np.array([0, 4]), end_frame=np.array([6, 9]), label=np.array([1, 0])
)
_SEGMENT_NAMES = ("rest", "chase")


def test_load_labels_returns_the_arrays_of_a_segments_only_file(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    _ = add_segments_only_labels(ds, "g", "s1", _SEGMENTS, names=_SEGMENT_NAMES)

    data = ds.load_labels("g", "s1", "behavior")

    assert str(data["label_format"]) == "segments_v1"
    assert data["seg_start_frame"].tolist() == [0, 4]
    assert data["label_names"].tolist() == ["rest", "chase"]
    assert "labels" not in data


@pytest.mark.parametrize(
    ("reader", "arguments"),
    [
        ("get_labels_for_individual", ("g", "s1", 0)),
        ("get_labels_at_frame", ("g", "s1", 0)),
    ],
)
def test_the_individual_and_frame_readers_refuse_a_segments_only_file(
    tmp_path: Path, reader: str, arguments: tuple[str, str, int]
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    path = add_segments_only_labels(ds, "g", "s1", _SEGMENTS, names=_SEGMENT_NAMES)

    with pytest.raises(
        SegmentsOnlyLabels, match=rf"segments_v1.*Dataset\.{reader}"
    ) as raised:
        _ = methodcaller(reader, *arguments)(ds)

    assert str(path) in str(raised.value)


@pytest.mark.parametrize(
    ("reader", "arguments"),
    [
        ("get_labels_for_individual", ("g", "s1", 0)),
        ("get_labels_at_frame", ("g", "s1", 0)),
    ],
)
def test_the_individual_and_frame_readers_refuse_a_multi_label_file(
    tmp_path: Path, reader: str, arguments: tuple[str, str, int]
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    path = add_multi_label_labels(
        ds,
        "g",
        "s1",
        [(0, -1, 1, 0, 5)],
        [(0, -1, 1, 0, 10)],
        names=_SEGMENT_NAMES,
    )

    with pytest.raises(
        MultiLabelRefused,
        match=rf"multi_label_v1.*Dataset\.{reader}.*"
        r"Read it through a labels source with `behavior`\.",
    ) as raised:
        _ = methodcaller(reader, *arguments)(ds)

    assert str(path) in str(raised.value)


def test_an_unlabelled_entry_still_raises_value_error_from_get_labels_at_frame(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)

    with pytest.raises(ValueError, match="No labels found"):
        _ = methodcaller("get_labels_at_frame", "g", "s1", 0)(ds)


def test_indexing_a_variant_holding_a_segments_only_file_is_refused(
    tmp_path: Path,
) -> None:
    source = calms21_dataset(tmp_path / "source", {"train": {"ann": {"s1": 4}}})
    _ = source.convert_all_labels(kind="behavior", source_format="calms21_npy")
    rows = read_labels_index(source, "behavior")
    variant = str(rows["run_id"].iloc[0])
    origin = source.get_root("labels") / "behavior" / variant
    target = make_dataset(tmp_path / "target", name="target")
    placed = target.get_root("labels") / "behavior" / variant
    placed.mkdir(parents=True)
    for path in origin.iterdir():
        if path.suffix == ".json":
            _ = shutil.copy2(path, placed / path.name)
    _ = write_segments_only_labels(
        placed / "train__s1.npz", _SEGMENTS, names=_SEGMENT_NAMES
    )
    before = tree_snapshot(target.base_dir)

    with pytest.raises(SegmentsOnlyLabels, match=r"segments_v1.*index_labels_variant"):
        _ = index_labels_variant(target, "behavior", variant)

    assert_tree_unchanged(target.base_dir, before)


# --- the rows a converter selects, and one entry key from two sources --------


def _listed_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    converter: type[ListedEntries],
    files: Mapping[str, list[tuple[str, str]]],
) -> Dataset:
    """A dataset whose ``uploads`` directory holds *files*, indexed for *converter*."""
    monkeypatch.setitem(LABEL_CONVERTERS, (converter.src_format, "behavior"), converter)
    ds = make_dataset(tmp_path / "ds")
    uploads = write_listed_entries(tmp_path / "uploads", files)
    ds.index_labels_raw([uploads], patterns=["*.npy"], src_format=converter.src_format)
    return ds


def _written_labels(ds: Dataset) -> dict[str, bytes]:
    root = ds.get_root("labels") / "behavior"
    return {path.name: path.read_bytes() for path in sorted(root.rglob("*.npz"))}


def test_a_converter_s_selection_names_the_rows_it_converts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _listed_dataset(
        tmp_path,
        monkeypatch,
        ListedEntries,
        {"f1": [("g", "s1")], "f2": [("g", "s2")]},
    )
    before = tree_snapshot(ds.base_dir)

    rows = ds.label_rows_to_convert(
        "behavior", ListedEntries.src_format, {"name": "f2.npy"}
    )

    assert [Path(str(path)).name for path in rows["abs_path"]] == ["f2.npy"]
    assert tree_snapshot(ds.base_dir) == before


def test_a_selection_of_no_row_is_refused_naming_its_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _listed_dataset(tmp_path, monkeypatch, ListedEntries, {"f1": [("g", "s1")]})

    with pytest.raises(
        ValueError,
        match=r"No rows in labels_raw/index\.csv with src_format='listed_entries_test_npy'.*'name': 'none\*'",
    ):
        _ = ds.convert_all_labels(
            kind="behavior",
            source_format=ListedEntries.src_format,
            params={"name": "none*"},
        )

    assert _written_labels(ds) == {}


def test_a_selection_converts_only_the_rows_it_selects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _listed_dataset(
        tmp_path,
        monkeypatch,
        ListedEntries,
        {"f1": [("g", "s1")], "f2": [("g", "s2")]},
    )

    outcome = ds.convert_all_labels(
        kind="behavior", source_format=ListedEntries.src_format, params={"name": "f1*"}
    )

    assert outcome.written == 1
    assert list(_written_labels(ds)) == ["g__s1.npz"]


def test_one_entry_key_from_two_files_is_refused_naming_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _listed_dataset(
        tmp_path,
        monkeypatch,
        SharedKeyRefusingEntries,
        {"f1": [("g", "s1")], "f2": [("g", "s1")]},
    )

    with pytest.raises(ValueError, match=r"'g:s1'.*f1\.npy.*f2\.npy"):
        _ = ds.convert_all_labels(
            kind="behavior", source_format=SharedKeyRefusingEntries.src_format
        )

    assert _written_labels(ds) == {}
    assert read_labels_index(ds, "behavior").empty


def test_one_entry_key_twice_in_one_file_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _listed_dataset(
        tmp_path,
        monkeypatch,
        SharedKeyRefusingEntries,
        {"f1": [("g", "s2"), ("g", "s1"), ("g", "s1")]},
    )

    with pytest.raises(ValueError, match=r"'g:s1'.*f1\.npy.*f1\.npy"):
        _ = ds.convert_all_labels(
            kind="behavior", source_format=SharedKeyRefusingEntries.src_format
        )

    assert _written_labels(ds) == {}


def test_one_entry_key_is_refused_when_its_first_entry_is_already_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _listed_dataset(
        tmp_path, monkeypatch, SharedKeyRefusingEntries, {"f1": [("g", "s1")]}
    )
    _ = ds.convert_all_labels(
        kind="behavior", source_format=SharedKeyRefusingEntries.src_format
    )
    written = _written_labels(ds)
    uploads = write_listed_entries(tmp_path / "uploads", {"f2": [("g", "s1")]})
    ds.index_labels_raw(
        [uploads], patterns=["*.npy"], src_format=SharedKeyRefusingEntries.src_format
    )

    with pytest.raises(ValueError, match=r"'g:s1'.*f1\.npy.*f2\.npy"):
        _ = ds.convert_all_labels(
            kind="behavior", source_format=SharedKeyRefusingEntries.src_format
        )

    assert list(written) == ["g__s1.npz"]
    assert _written_labels(ds) == written


def test_a_converter_left_at_the_default_refuses_one_entry_key_from_two_files(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    for name, sequence_labels in (("f1", [0, 0]), ("f2", [1, 2, 3])):
        np.save(
            uploads / f"{name}.npy",
            np.array({"g": {"s1": {"annotations": sequence_labels}}}, dtype=object),
            allow_pickle=True,
        )
    ds.index_labels_raw([uploads], patterns=["*.npy"], src_format="calms21_npy")

    with pytest.raises(ValueError, match=r"'g:s1'.*f1\.npy.*f2\.npy"):
        _ = ds.convert_all_labels(kind="behavior", source_format="calms21_npy")

    assert _written_labels(ds) == {}
    assert read_labels_index(ds, "behavior").empty


def test_a_converter_left_at_the_default_writes_one_entry_key_twice_in_one_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _listed_dataset(
        tmp_path, monkeypatch, ListedEntries, {"f1": [("g", "s1"), ("g", "s1")]}
    )

    outcome = ds.convert_all_labels(
        kind="behavior", source_format=ListedEntries.src_format
    )

    assert outcome.written == 2
    assert list(_written_labels(ds)) == ["g__s1.npz"]


@pytest.mark.parametrize("group_from", ["filename", "both"])
def test_calms21_labels_take_the_raw_row_s_group_under_group_from(
    tmp_path: Path, group_from: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    np.save(
        uploads / "f1.npy",
        np.array({"infile": {"s1": {"annotations": [0, 1]}}}, dtype=object),
        allow_pickle=True,
    )
    ds.index_labels_raw(
        [uploads],
        patterns=["*.npy"],
        src_format="calms21_npy",
        group_from_path=lambda _path: "scanned",
    )

    _ = ds.convert_all_labels(
        kind="behavior", source_format="calms21_npy", params={"group_from": group_from}
    )

    index = read_labels_index(ds, "behavior")
    assert index[["group", "sequence"]].values.tolist() == [["scanned", "s1"]]
    with np.load(
        ds.resolve_path(str(index["abs_path"].iloc[0])), allow_pickle=True
    ) as npz:
        assert str(npz["source_group"]) == "infile"


# --- the registry a caller has no reason to know they must fill ---------------


def test_an_unregistered_label_format_names_the_ones_that_exist(
    tmp_path: Path,
) -> None:
    """Refused at indexing, where the format is chosen.

    Allowed through, the row lands in the index and ``convert_all_labels``'
    ``src_format`` filter skips it -- forever, and without a report naming the
    rows no converter can reach.
    """
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    src = tmp_path / "uploads"
    src.mkdir()
    (src / "f1.csv").write_text("a,b\n1,2\n")

    with pytest.raises(ValueError, match="boris_aggregated_csv"):
        _ = ds.index_labels_raw([src], patterns=["*.csv"], src_format="typo_format")

    assert not (ds.get_root("labels_raw") / "index.csv").exists()


def test_a_track_only_format_is_not_a_label_format(tmp_path: Path) -> None:
    """The registries are separate, and the check reads the right one.

    ``deeplabcut`` is a registered *track* converter and no label converter at
    all, so it is exactly the case a track-registry lookup would wave through.
    """
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    src = tmp_path / "uploads"
    src.mkdir()
    (src / "f1.csv").write_text("a,b\n1,2\n")

    with pytest.raises(ValueError, match="deeplabcut"):
        _ = ds.index_labels_raw([src], patterns=["*.csv"], src_format="deeplabcut")


def test_a_slp_package_is_indexed_as_the_sequence_of_its_labels_file(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    src = tmp_path / "raw"
    src.mkdir()
    (src / "clip.pkg.slp").write_bytes(b"package")

    out = ds.index_labels_raw([src], patterns=["*.slp"], src_format="sleap_slp_events")

    assert list(pd.read_csv(out, keep_default_na=False)["sequence"]) == ["clip"]


def test_a_labels_file_beside_its_package_is_indexed_under_one_sequence(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    src = tmp_path / "raw"
    src.mkdir()
    (src / "clip.slp").write_bytes(b"labels")
    (src / "clip.pkg.slp").write_bytes(b"package")

    out = ds.index_labels_raw([src], patterns=["*.slp"], src_format="sleap_slp_events")

    assert list(pd.read_csv(out, keep_default_na=False)["sequence"]) == ["clip", "clip"]


def test_excluding_the_package_indexes_its_labels_file_alone(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    src = tmp_path / "raw"
    src.mkdir()
    (src / "clip.slp").write_bytes(b"labels")
    (src / "clip.pkg.slp").write_bytes(b"package")

    out = ds.index_labels_raw(
        [src],
        patterns=["*.slp"],
        exclude_patterns=["*.pkg.slp"],
        src_format="sleap_slp_events",
    )

    frame = pd.read_csv(out, keep_default_na=False)
    assert [Path(path).name for path in frame["abs_path"]] == ["clip.slp"]


def test_a_registered_label_format_still_indexes(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
    src = tmp_path / "uploads"
    src.mkdir()
    np.save(src / "f1.npy", {"g": {"s1": {"annotations": [0]}}}, allow_pickle=True)

    out = ds.index_labels_raw([src], patterns=["*.npy"], src_format="calms21_npy")

    assert out.exists()
    assert list(pd.read_csv(out)["src_format"]) == ["calms21_npy"]


_FILL_FROM_CORE_ALONE = """
import sys
from mosaic.core.label_converter import registered_label_formats

assert "mosaic.behavior" not in sys.modules, "the label library was already imported"
formats = registered_label_formats()
assert "calms21_npy" in formats, formats
assert "boris_aggregated_csv" in formats, formats
assert "predictions_table" in formats, formats
print("OK")
"""


def test_the_label_registry_fills_without_an_explicit_import() -> None:
    """A subprocess, because in this one the registry is already full.

    Every other test here reaches a converter through a Dataset, and any sibling
    module importing ``mosaic.behavior`` fills the registry for the whole
    session -- so an in-process assertion would pass without the loading it
    claims to test. The property is about a *fresh* interpreter that has only
    ever imported ``mosaic.core``, which is what the control plane does.
    """
    proc = run_child([sys.executable, "-c", _FILL_FROM_CORE_ALONE])

    assert proc.returncode == 0, f"stdout: {proc.stdout}\nstderr: {proc.stderr}"
    assert "OK" in proc.stdout


def test_a_label_converter_refuses_strict_schema() -> None:
    with pytest.raises(ValidationError, match="strict_schema"):
        _ = LabelConvertParams.model_validate({"strict_schema": True})


@pytest.mark.parametrize(
    "withdrawn",
    [
        {"source": "other"},
        {"load": {"kind": "parquet"}},
        {"pattern": "*.npz"},
    ],
    ids=["source", "load", "pattern"],
)
def test_a_ground_truth_labels_source_refuses_a_withdrawn_key_at_another_value(
    withdrawn: dict[str, object],
) -> None:
    [key] = withdrawn
    with pytest.raises(ValidationError, match=f"{key}.*withdrawn"):
        _ = GroundTruthLabelsSource.model_validate({"kind": "behavior", **withdrawn})


def test_a_ground_truth_labels_source_drops_the_withdrawn_keys_at_their_old_values() -> (
    None
):
    recorded = {
        "kind": "behavior",
        "source": "labels",
        "load": {"kind": "npz", "key": "labels", "transpose": False},
        "pattern": None,
    }

    assert GroundTruthLabelsSource.model_validate(recorded) == GroundTruthLabelsSource(
        kind="behavior"
    )


@pytest.mark.parametrize(
    "load",
    [{"key": "labels"}, NpzLoadSpec(key="labels")],
    ids=["defaults-omitted", "model"],
)
def test_a_recorded_load_counts_as_the_old_value_however_it_is_spelled(
    load: object,
) -> None:
    validated = GroundTruthLabelsSource.model_validate(
        {"kind": "behavior", "load": load}
    )

    assert validated == GroundTruthLabelsSource(kind="behavior")


def test_a_labels_source_spec_tells_its_members_apart() -> None:
    adapter: TypeAdapter[LabelsSourceSpec] = TypeAdapter(LabelsSourceSpec)

    assert isinstance(
        adapter.validate_python({"kind": "behavior"}), GroundTruthLabelsSource
    )
    assert isinstance(adapter.validate_python({}), GroundTruthLabelsSource)
    assert isinstance(
        adapter.validate_python({"feature": "f", "column": "c"}), ResultColumn
    )


def test_convert_all_labels_reports_written_and_skipped(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 3}}})

    first = ds.convert_all_labels(kind="behavior", source_format="calms21_npy")
    again = ds.convert_all_labels(kind="behavior", source_format="calms21_npy")

    assert (first.written, first.skipped) == (2, 0)
    assert (again.written, again.skipped) == (0, 2)
    assert first.variant == again.variant


BORIS_HEADER = "Observation id\tSubject\tBehavior\tFPS\tStart (s)\tStop (s)\n"


def _write_boris(
    path: Path, rows: Sequence[tuple[str, str, str, float, float]]
) -> None:
    """Write a BORIS aggregated TSV of ``(observation, subject, behavior, start, stop)`` rows at 10 fps."""
    lines = [
        f"{observation}\t{subject}\t{behavior}\t10\t{start}\t{stop}\n"
        for observation, subject, behavior, start, stop in rows
    ]
    _ = path.write_text(BORIS_HEADER + "".join(lines))
    stamp = path.stat().st_mtime + 60 * len(lines)
    os.utime(path, (stamp, stamp))


def _boris_dataset(
    tmp_path: Path,
    files: Mapping[str, Sequence[tuple[str, str, str, float, float]]],
    *,
    compute_md5: bool = True,
) -> tuple[Dataset, Path]:
    """A dataset that scanned the BORIS files of *files*, and the directory they lie in."""
    ds = make_dataset(tmp_path / "ds")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    for name, rows in files.items():
        _write_boris(uploads / f"{name}.tsv", rows)
    _scan_boris(ds, uploads, compute_md5=compute_md5)
    return ds, uploads


def _scan_boris(ds: Dataset, uploads: Path, *, compute_md5: bool = True) -> None:
    _ = ds.index_labels_raw(
        [uploads],
        patterns=["*.tsv"],
        src_format="boris_aggregated_csv",
        compute_md5=compute_md5,
    )


def _convert_boris(ds: Dataset) -> LabelConversionOutcome:
    return ds.convert_all_labels(kind="behavior", source_format="boris_aggregated_csv")


def _frames_of(ds: Dataset, row: pd.Series) -> list[int]:
    with np.load(ds.resolve_path(str(row["abs_path"])), allow_pickle=True) as npz:
        return np.asarray(npz["frames"]).tolist()


def test_a_label_file_edited_in_place_is_converted_again_without_overwrite(
    tmp_path: Path,
) -> None:
    ds, uploads = _boris_dataset(tmp_path, {"export": [("o1", "s", "groom", 0.0, 0.5)]})
    first = _convert_boris(ds)
    old = read_labels_index(ds, "behavior").iloc[0]
    before = _frames_of(ds, old)

    _write_boris(uploads / "export.tsv", [("o1", "s", "groom", 0.0, 1.0)])
    _scan_boris(ds, uploads)
    again = _convert_boris(ds)

    row = read_labels_index(ds, "behavior").iloc[0]
    after = _frames_of(ds, row)
    assert again.variant == first.variant
    assert (again.written, again.reconverted, again.skipped) == (1, 1, 0)
    assert len(after) > len(before)
    assert row["source_md5"] != old["source_md5"]
    assert (
        row["source_md5"]
        == hashlib.md5((uploads / "export.tsv").read_bytes()).hexdigest()
    )
    assert len(read_labels_index(ds, "behavior")) == 1


def test_an_unchanged_label_file_rescanned_converts_nothing(tmp_path: Path) -> None:
    ds, uploads = _boris_dataset(tmp_path, {"export": [("o1", "s", "groom", 0.0, 0.5)]})
    first = _convert_boris(ds)
    written = _written_labels(ds)
    index = read_labels_index(ds, "behavior")

    _scan_boris(ds, uploads)
    again = _convert_boris(ds)

    assert again.variant == first.variant
    assert (again.written, again.reconverted, again.skipped, again.unchecked) == (
        0,
        0,
        1,
        0,
    )
    assert _written_labels(ds) == written
    pd.testing.assert_frame_equal(read_labels_index(ds, "behavior"), index)


def test_only_the_entries_of_a_changed_file_are_converted_again(
    tmp_path: Path,
) -> None:
    ds, uploads = _boris_dataset(
        tmp_path,
        {
            "a": [("o1", "s", "groom", 0.0, 0.5)],
            "b": [("o2", "s", "groom", 0.0, 0.5)],
        },
    )
    _ = _convert_boris(ds)

    _write_boris(uploads / "b.tsv", [("o2", "s", "groom", 0.0, 1.0)])
    _scan_boris(ds, uploads)
    again = _convert_boris(ds)

    assert (again.written, again.reconverted, again.skipped) == (1, 1, 1)


def test_a_source_without_a_checksum_keeps_its_file_and_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds, uploads = _boris_dataset(
        tmp_path, {"export": [("o1", "s", "groom", 0.0, 0.5)]}, compute_md5=False
    )
    first = _convert_boris(ds)
    written = _written_labels(ds)

    _write_boris(uploads / "export.tsv", [("o1", "s", "groom", 0.0, 1.0)])
    _scan_boris(ds, uploads, compute_md5=False)
    _ = capsys.readouterr()
    again = _convert_boris(ds)

    assert again.variant == first.variant
    assert (again.written, again.skipped, again.unchecked) == (0, 1, 1)
    assert _written_labels(ds) == written
    printed = capsys.readouterr().out
    assert "1 entry could not be checked" in printed
    assert "--overwrite" in printed


def test_a_file_that_names_another_source_than_the_row_does_is_converted_again(
    tmp_path: Path,
) -> None:
    ds, uploads = _boris_dataset(tmp_path, {"export": [("o1", "s", "groom", 0.0, 0.5)]})
    _ = _convert_boris(ds)
    (uploads / "export.tsv").rename(uploads / "moved.tsv")
    _scan_boris(ds, uploads)

    again = _convert_boris(ds)

    assert (again.written, again.reconverted) == (1, 1)
    row = read_labels_index(ds, "behavior").iloc[0]
    assert Path(ds.resolve_path(row["source_abs_path"])).name == "moved.tsv"


def test_two_label_files_producing_one_observation_and_subject_are_refused(
    tmp_path: Path,
) -> None:
    ds, _ = _boris_dataset(
        tmp_path,
        {
            "a": [("o1", "s", "groom", 0.0, 0.5)],
            "b": [("o1", "s", "groom", 0.0, 1.0)],
        },
    )

    with pytest.raises(ValueError, match=r"a\.tsv.*b\.tsv"):
        _ = _convert_boris(ds)

    assert _written_labels(ds) == {}


def test_convert_all_labels_converts_a_file_whose_index_row_is_missing(
    tmp_path: Path,
) -> None:
    """A label file with no row of its entry is converted again, and the rest are kept."""
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4, "s2": 3}}})
    first = ds.convert_all_labels(kind="behavior", source_format="calms21_npy")
    index_path = labels_index_path(ds, "behavior")
    rows = pd.read_csv(index_path, keep_default_na=False, dtype=str)
    lost = rows.iloc[0]
    rows.iloc[1:].to_csv(index_path, index=False)
    assert ds.resolve_path(lost["abs_path"]).exists()

    again = ds.convert_all_labels(kind="behavior", source_format="calms21_npy")

    assert again.variant == first.variant
    assert (again.written, again.skipped) == (1, 1)
    restored = read_labels_index(ds, "behavior")
    assert sorted(zip(restored["group"], restored["sequence"])) == sorted(
        zip(rows["group"], rows["sequence"])
    )


def test_convert_all_labels_keeps_its_files_under_a_symlinked_labels_root(
    tmp_path: Path,
) -> None:
    """A labels root reached through a symlink still finds its files indexed."""
    real = tmp_path.resolve()
    ds = calms21_dataset(real / "ds", {"train": {"a": {"s1": 4, "s2": 3}}})
    link = real / "link"
    link.symlink_to(real / "ds")
    ds.roots["labels"] = str(link / "labels")
    ds.save()

    first = ds.convert_all_labels(kind="behavior", source_format="calms21_npy")
    again = ds.convert_all_labels(kind="behavior", source_format="calms21_npy")

    assert (first.written, first.skipped) == (2, 0)
    assert (again.written, again.skipped) == (0, 2)


def test_convert_all_labels_registers_through_mutate_manifest(
    tmp_path: Path,
) -> None:
    """Another writer's manifest change survives the registration."""
    from mosaic.core.dataset import Dataset

    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4}}})
    other = Dataset(manifest_path=ds.manifest_path).load()
    other.meta["note"] = "written by another process"
    other.save()

    outcome = ds.convert_all_labels(kind="behavior", source_format="calms21_npy")

    reread = Dataset(manifest_path=ds.manifest_path).load()
    assert reread.meta["note"] == "written by another process"
    labels = reread.meta["labels"]
    assert isinstance(labels, dict)
    behavior = labels["behavior"]
    assert isinstance(behavior, dict)
    assert behavior["run_id"] == outcome.variant


# --- labels on the recording frame axis -------------------------------------


def _pair_payload() -> dict[str, object]:
    return {
        "label_format": "individual_pair_v1",
        "frames": np.array([0, 5]),
        "labels": np.array([1, 2]),
        "individual_ids": np.array([[0, 1], [0, 1]]),
    }


def test_event_labels_move_by_the_sequence_s_first_frame() -> None:
    placed = place_label_payload(
        _pair_payload(), first_frame=100, sequence_start=100, entry="rec:s2"
    )

    assert np.asarray(placed["frames"]).tolist() == [100, 105]
    assert np.asarray(placed["labels"]).tolist() == [1, 2]


def test_labels_at_frame_zero_are_kept_as_converted() -> None:
    payload = _pair_payload()

    placed = place_label_payload(
        payload, first_frame=0, sequence_start=100, entry="rec:s2"
    )

    assert placed is payload


def test_dense_labels_are_kept_for_a_sequence_at_frame_zero() -> None:
    dense = {"labels": np.array([0, 1, 1, 0])}

    assert (
        place_label_payload(dense, first_frame=0, sequence_start=0, entry="rec:s1")
        is dense
    )


def test_dense_labels_are_refused_for_a_sequence_past_frame_zero() -> None:
    dense = {"labels": np.array([0, 1, 1, 0])}

    with pytest.raises(ValueError, match="'rec:s2'.*dense.*starts at frame 5"):
        _ = place_label_payload(dense, first_frame=0, sequence_start=5, entry="rec:s2")


def test_dense_labels_are_refused_for_a_sequence_of_unknown_start() -> None:
    dense = {"labels": np.array([0, 1, 1, 0])}

    with pytest.raises(
        ValueError, match="'rec:s2'.*lacks a known first frame.*no media"
    ):
        _ = place_label_payload(
            dense, first_frame=0, sequence_start="no media", entry="rec:s2"
        )


def _multi_label_payload() -> dict[str, object]:
    return dict(
        multi_label_payload(
            [(0, 1, 0, 2, 4)],
            [(0, 1, 0, 0, 10), (0, -1, 1, 3, 8)],
            names=("attack", "avoid"),
            group="g",
            sequence="s",
        )
    )


def test_multi_label_frames_move_by_the_sequence_s_first_frame() -> None:
    payload = _multi_label_payload()

    placed = place_label_payload(
        payload, first_frame=100, sequence_start=100, entry="rec:s2"
    )

    assert np.asarray(placed["seg_start_frame"]).tolist() == [102]
    assert np.asarray(placed["seg_end_frame"]).tolist() == [104]
    assert np.asarray(placed["scored_start_frame"]).tolist() == [100, 103]
    assert np.asarray(placed["scored_end_frame"]).tolist() == [110, 108]
    assert np.asarray(payload["seg_start_frame"]).tolist() == [2]
    for key in ("seg_label", "seg_individual", "seg_target", "scored_individual"):
        assert np.asarray(placed[key]).tolist() == np.asarray(payload[key]).tolist()
    assert placed["label_format"] == payload["label_format"]


def test_multi_label_labels_at_frame_zero_are_kept_as_converted() -> None:
    payload = _multi_label_payload()

    placed = place_label_payload(
        payload, first_frame=0, sequence_start=100, entry="rec:s2"
    )

    assert placed is payload


@pytest.mark.parametrize(
    "payload",
    [
        {"label_format": "segments_v1"},
        {"label_format": "predictions"},
        {"labels": np.array([0, 1, 1, 0])},
    ],
    ids=["segments", "unknown-format", "dense"],
)
def test_a_format_that_cannot_move_is_refused_at_a_nonzero_first_frame(
    payload: dict[str, object],
) -> None:
    with pytest.raises(
        ValueError, match=r"'rec:s2'.*individual_pair_v1.*multi_label_v1"
    ):
        _ = place_label_payload(
            payload, first_frame=5, sequence_start=0, entry="rec:s2"
        )


def test_labels_of_a_continuous_group_convert_at_frame_zero(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    src = tmp_path / "uploads"
    src.mkdir()
    annotations = {"g": {"s1": {"annotations": [0, 1, 2, 3, 0]}}}
    np.save(src / "f1.npy", np.array(annotations, dtype=object), allow_pickle=True)
    ds.index_labels_raw([src], patterns=["*.npy"], src_format="calms21_npy")
    add_track_sequences(ds, ("g", "s1"))
    ds.set_continuous_groups(["g"])

    ds.convert_all_labels(kind="behavior", source_format="calms21_npy")

    (path,) = read_labels_index(ds, "behavior")["abs_path"].tolist()
    with np.load(ds.resolve_path(str(path)), allow_pickle=True) as npz:
        frames = np.asarray(npz["frames"], dtype=np.int64)
    assert frames.tolist() == [0, 1, 2, 3, 4]


class _DenseLabels(LabelConverter):
    """Dense labels from one file for ``a`` of the empty group and each of ``members``."""

    src_format: ClassVar[str] = "dense_test_npy"
    label_kind: ClassVar[str] = "behavior"
    label_format: ClassVar[str] = "dense"
    members: ClassVar[tuple[str, ...]] = ("s1", "s2")

    @override
    def convert(
        self,
        src_path: Path,
        params: LabelConvertParams,
        raw_row: Mapping[str, object],
    ) -> list[LabelEntry]:
        labels = np.array([0, 1, 1, 0])
        return [
            LabelEntry(group="", sequence="a", payload={"labels": labels}, n_frames=4),
            *(
                LabelEntry(
                    group="g", sequence=member, payload={"labels": labels}, n_frames=4
                )
                for member in self.members
            ),
        ]


class _DenseFirstMember(_DenseLabels):
    """The dense labels of ``a`` and of ``g``'s first sequence alone."""

    src_format: ClassVar[str] = "dense_first_test_npy"
    members: ClassVar[tuple[str, ...]] = ("s1",)


def _dense_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    converter: type[_DenseLabels],
    *,
    media: bool,
) -> Dataset:
    """A dataset declaring ``g``, with *converter*'s upload indexed.

    With *media*, ``g`` records ``s1`` in 5 frames and ``s2`` in 4, so ``s2``
    starts at frame 5. Without it, ``g`` has tracks and no media.
    """
    monkeypatch.setitem(LABEL_CONVERTERS, (converter.src_format, "behavior"), converter)
    ds = make_dataset(tmp_path / "ds")
    src = tmp_path / "uploads"
    src.mkdir()
    np.save(src / "f1.npy", np.zeros(1))
    ds.index_labels_raw([src], patterns=["*.npy"], src_format=converter.src_format)
    if media:
        _ = write_painted_recording(ds, "g", [("s1", [(5, 30.0)]), ("s2", [(4, 30.0)])])
    else:
        add_track_sequences(ds, ("g", "s1"), ("g", "s2"))
    ds.set_continuous_groups(["g"])
    return ds


def _assert_no_label_written(ds: Dataset) -> None:
    assert read_labels_index(ds, "behavior").empty
    assert not list((ds.get_root("labels") / "behavior").rglob("*.npz"))


@pytest.mark.media
def test_dense_labels_of_a_continuous_group_s_first_sequence_convert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requires_ffmpeg: None
) -> None:
    """The first sequence starts at frame 0, where each position is its frame."""
    ds = _dense_dataset(tmp_path, monkeypatch, _DenseFirstMember, media=True)

    outcome = ds.convert_all_labels(
        kind="behavior", source_format=_DenseFirstMember.src_format
    )

    assert outcome.written == 2
    entries = read_labels_index(ds, "behavior")[["group", "sequence"]]
    assert sorted(map(tuple, entries.to_numpy().tolist())) == [("", "a"), ("g", "s1")]


@pytest.mark.media
def test_a_refused_dense_entry_leaves_no_label_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requires_ffmpeg: None
) -> None:
    """``g:s2`` starts at frame 5, and the refusal comes before the first file."""
    ds = _dense_dataset(tmp_path, monkeypatch, _DenseLabels, media=True)

    with pytest.raises(ValueError, match="'g:s2'.*dense.*starts at frame 5"):
        _ = ds.convert_all_labels(
            kind="behavior", source_format=_DenseLabels.src_format
        )

    _assert_no_label_written(ds)


def test_dense_labels_of_a_first_sequence_without_media_convert(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``s1`` sorts first in ``g`` and starts at frame 0 without media."""
    ds = _dense_dataset(tmp_path, monkeypatch, _DenseFirstMember, media=False)

    outcome = ds.convert_all_labels(
        kind="behavior", source_format=_DenseFirstMember.src_format
    )

    assert outcome.written == 2
    entries = read_labels_index(ds, "behavior")[["group", "sequence"]]
    assert sorted(map(tuple, entries.to_numpy().tolist())) == [("", "a"), ("g", "s1")]


def test_dense_labels_of_a_later_sequence_without_media_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without media, the first frame of ``s2``, after ``s1``, is unknown."""
    ds = _dense_dataset(tmp_path, monkeypatch, _DenseLabels, media=False)

    with pytest.raises(
        ValueError, match="'g:s2'.*lacks a known first frame.*media is not indexed"
    ):
        _ = ds.convert_all_labels(
            kind="behavior", source_format=_DenseLabels.src_format
        )

    _assert_no_label_written(ds)


def test_dense_labels_of_a_first_sequence_that_tracks_number_later_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tracks variant numbers ``s2`` before ``s1``, so ``s1`` may not start at 0."""
    monkeypatch.setitem(
        LABEL_CONVERTERS, (_DenseFirstMember.src_format, "behavior"), _DenseFirstMember
    )
    ds = make_dataset(tmp_path / "ds")
    src = tmp_path / "uploads"
    src.mkdir()
    np.save(src / "f1.npy", np.zeros(1))
    ds.index_labels_raw(
        [src], patterns=["*.npy"], src_format=_DenseFirstMember.src_format
    )
    add_tracks_table(ds, "convert.a", track_table("g", "s1", n_rows=5, start_frame=4))
    add_tracks_table(ds, "convert.a", track_table("g", "s2", n_rows=4))
    ds.set_continuous_groups(["g"])

    with pytest.raises(ValueError, match="'g:s1'.*dense.*Rename the sequences"):
        _ = ds.convert_all_labels(
            kind="behavior", source_format=_DenseFirstMember.src_format
        )

    _assert_no_label_written(ds)


# --- the file a converter reads ----------------------------------------------


@dataclass(frozen=True, slots=True)
class _InputFileCall:
    """The arguments of one ``input_file`` call."""

    path: Path
    params: ListedEntriesParams
    source_md5: str
    root_of: RootLookup


_input_file_calls: list[_InputFileCall] = []


@pytest.fixture(autouse=True)
def _forget_recorded_calls() -> None:
    _input_file_calls.clear()


class _Redirecting(LabelConverter[ListedEntriesParams]):
    """Read the file of the same name under ``replacement/``, and record each call."""

    @override
    def input_file(
        self,
        path: Path,
        params: ListedEntriesParams,
        source_md5: str,
        root_of: RootLookup,
    ) -> Path:
        _input_file_calls.append(_InputFileCall(path, params, source_md5, root_of))
        return path.parent.parent / "replacement" / path.name


class _Refusing(LabelConverter[ListedEntriesParams]):
    """Refuse every file."""

    @override
    def input_file(
        self,
        path: Path,
        params: ListedEntriesParams,
        source_md5: str,
        root_of: RootLookup,
    ) -> Path:
        _ = params, source_md5, root_of
        raise ValueError(f"{path} cannot be read")


class _RedirectedListed(_Redirecting, ListedEntries):
    src_format = "redirected_listed_test_npy"


class _RedirectedSeconds(_Redirecting, SecondsEntries):
    src_format = "redirected_seconds_test_npy"


class _RefusingListed(_Refusing, ListedEntries):
    src_format = "refusing_listed_test_npy"


class _RefusingSeconds(_Refusing, SecondsEntries):
    src_format = "refusing_seconds_test_npy"


STUBS = (_RedirectedListed, _RedirectedSeconds, _RefusingListed, _RefusingSeconds)


@pytest.fixture
def stub_label_converters(monkeypatch: pytest.MonkeyPatch) -> None:
    for stub in STUBS:
        monkeypatch.setitem(LABEL_CONVERTERS, (stub.src_format, "behavior"), stub)


def _redirected_dataset(tmp_path: Path, src_format: str) -> Dataset:
    """A dataset whose one raw file lists ``raw`` and whose counterpart lists ``swapped``."""
    ds = make_dataset(tmp_path / "ds")
    uploads = write_listed_entries(tmp_path / "uploads", {"f": [("", "raw")]})
    _ = write_listed_entries(tmp_path / "replacement", {"f": [("", "swapped")]})
    ds.index_labels_raw([uploads], patterns=["*.npy"], src_format=src_format)
    return ds


@pytest.mark.usefixtures("stub_label_converters")
@pytest.mark.parametrize(
    "stub", [_RedirectedListed, _RedirectedSeconds], ids=["plain", "clocked"]
)
def test_a_label_conversion_reads_the_file_the_hook_returns(
    tmp_path: Path, stub: type[ListedEntries]
) -> None:
    ds = _redirected_dataset(tmp_path, stub.src_format)
    raw = tmp_path / "uploads" / "f.npy"

    _ = ds.convert_all_labels(kind="behavior", source_format=stub.src_format)

    assert list(read_labels_index(ds, "behavior")["sequence"]) == ["swapped"]
    (call,) = _input_file_calls
    assert call.path.resolve() == raw.resolve()
    assert call.source_md5 == hashlib.md5(raw.read_bytes()).hexdigest()
    assert call.root_of("labels") == ds.get_root("labels")
    assert call.root_of("no-such-root") is None


@pytest.mark.usefixtures("stub_label_converters")
def test_the_entries_named_to_find_a_tracks_variant_come_from_the_file_the_hook_returns(
    tmp_path: Path,
) -> None:
    """Of two tracks variants, the one holding the entry that the returned file names."""
    ds = _redirected_dataset(tmp_path, _RedirectedSeconds.src_format)
    chosen = "convert-tracktor_corrected_tsv.0.1-aaaaaaaaaa"
    other = "convert-tracktor_raw_csv.0.1-bbbbbbbbbb"
    add_tracks_table(
        ds,
        chosen,
        dropped_frame_tracks(ids=(0,), sequence="swapped"),
        std_format="mosaic_v1",
    )
    add_tracks_table(
        ds,
        other,
        dropped_frame_tracks(ids=(0,), sequence="elsewhere"),
        std_format="mosaic_v1",
    )

    outcome = ds.convert_all_labels(
        kind="behavior", source_format=_RedirectedSeconds.src_format
    )

    assert outcome.written == 1
    assert list(read_labels_index(ds, "behavior")["sequence"]) == ["swapped"]
    assert len(_input_file_calls) == 2


@pytest.mark.usefixtures("stub_label_converters")
@pytest.mark.parametrize(
    "stub", [_RefusingListed, _RefusingSeconds], ids=["plain", "clocked"]
)
def test_a_hook_that_raises_refuses_the_conversion_and_writes_nothing(
    tmp_path: Path, stub: type[ListedEntries]
) -> None:
    ds = _redirected_dataset(tmp_path, stub.src_format)

    with pytest.raises(ValueError, match=r"f\.npy cannot be read"):
        _ = ds.convert_all_labels(kind="behavior", source_format=stub.src_format)

    assert _written_labels(ds) == {}
    assert read_labels_index(ds, "behavior").empty


# --- the format a converter writes, and the multi_label_v1 index row ----------


class _MultiLabelParams(LabelConvertParams):
    scored_end: Annotated[
        int, Declared("The frame after the last scored frame; 0 scores nothing.")
    ] = 30


class _MultiLabelEntries(LabelConverter[_MultiLabelParams]):
    """One ``multi_label_v1`` file per entry that a ``.npy`` lists.

    The class declares ``individual_pair_v1`` and writes ``multi_label_v1`` through
    ``payload_format``, as a converter does whose format depends on its params.
    """

    src_format: ClassVar[str] = "multi_label_entries_test_npy"
    label_kind: ClassVar[str] = "behavior"
    label_format: ClassVar[str] = "individual_pair_v1"
    Params: ClassVar[type[LabelConvertParams]] = _MultiLabelParams

    @override
    def payload_format(self, params: _MultiLabelParams) -> str:
        return MULTI_LABEL_FORMAT

    @override
    def convert(
        self,
        src_path: Path,
        params: _MultiLabelParams,
        raw_row: Mapping[str, object],
    ) -> list[LabelEntry]:
        scored = (
            [(0, 1, 0, 0, params.scored_end), (0, 1, 1, 0, 20)]
            if params.scored_end
            else []
        )
        bouts = [(0, 1, 0, 2, 4)] if params.scored_end else []
        return [
            LabelEntry(
                group=str(group),
                sequence=str(sequence),
                payload=multi_label_payload(
                    bouts,
                    scored,
                    names=("attack", "avoid"),
                    group=str(group),
                    sequence=str(sequence),
                ),
                n_frames=params.scored_end,
                label_ids=(0, 1),
                label_names=("attack", "avoid"),
            )
            for group, sequence in np.load(src_path).reshape(-1, 2).tolist()
        ]


def _registration(ds: Dataset) -> dict[str, object]:
    """The ``label_format`` and ``run_id`` that the manifest registers for ``behavior``."""
    labels = Dataset(manifest_path=ds.manifest_path).load().meta["labels"]
    assert isinstance(labels, dict)
    behavior = labels["behavior"]
    assert isinstance(behavior, dict)
    return {key: behavior[key] for key in ("label_format", "run_id")}


def _multi_label_dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    """A dataset whose upload lists two entries, indexed for ``_MultiLabelEntries``."""
    monkeypatch.setitem(
        LABEL_CONVERTERS,
        (_MultiLabelEntries.src_format, "behavior"),
        _MultiLabelEntries,
    )
    ds = make_dataset(tmp_path / "ds")
    uploads = write_listed_entries(
        tmp_path / "uploads", {"f1": [("g", "s1"), ("g", "s2")]}
    )
    ds.index_labels_raw(
        [uploads], patterns=["*.npy"], src_format=_MultiLabelEntries.src_format
    )
    return ds


def test_a_converter_writes_the_format_of_its_label_format_by_default() -> None:
    params = ListedEntriesParams()

    assert ListedEntries().payload_format(params) == ListedEntries.label_format
    assert ListedEntries().payload_format(params) == "individual_pair_v1"


def test_a_conversion_records_the_payload_format_of_its_params(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _multi_label_dataset(tmp_path, monkeypatch)

    outcome = ds.convert_all_labels(
        kind="behavior", source_format=_MultiLabelEntries.src_format
    )

    rows = read_labels_index(ds, "behavior")
    assert rows["label_format"].tolist() == [MULTI_LABEL_FORMAT] * 2
    assert _registration(ds) == {
        "label_format": MULTI_LABEL_FORMAT,
        "run_id": outcome.variant,
    }


def test_a_conversion_of_a_converter_without_payload_format_records_label_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _listed_dataset(tmp_path, monkeypatch, ListedEntries, {"f1": [("g", "s1")]})

    _ = ds.convert_all_labels(kind="behavior", source_format=ListedEntries.src_format)

    assert read_labels_index(ds, "behavior")["label_format"].tolist() == [
        "individual_pair_v1"
    ]
    assert _registration(ds)["label_format"] == "individual_pair_v1"


_ROW_COLUMNS = [
    "run_id",
    "group",
    "sequence",
    "abs_path",
    "label_kind",
    "label_format",
    "label_ids",
    "label_names",
    "n_frames",
]


@pytest.mark.parametrize(
    ("scored_end", "n_frames"), [(30, 30), (0, 0)], ids=["scored", "unscored"]
)
def test_a_reindexed_multi_label_row_equals_the_row_of_its_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scored_end: int, n_frames: int
) -> None:
    ds = _multi_label_dataset(tmp_path, monkeypatch)
    _ = ds.convert_all_labels(
        kind="behavior",
        source_format=_MultiLabelEntries.src_format,
        params={"scored_end": scored_end},
    )
    converted = read_labels_index(ds, "behavior")
    variant = str(converted["run_id"].iloc[0])
    labels_index_path(ds, "behavior").unlink()

    written = index_labels_variant(ds, "behavior", variant)

    assert written == 2
    reindexed = read_labels_index(ds, "behavior")
    assert reindexed["n_frames"].tolist() == [str(n_frames)] * 2
    assert reindexed["label_format"].tolist() == [MULTI_LABEL_FORMAT] * 2
    assert reindexed["label_ids"].tolist() == [encode_label_ids((0, 1))] * 2
    assert (
        reindexed["label_names"].tolist()
        == [encode_label_names(("attack", "avoid"))] * 2
    )
    pd.testing.assert_frame_equal(
        reindexed[_ROW_COLUMNS].reset_index(drop=True),
        converted[_ROW_COLUMNS].reset_index(drop=True),
    )
