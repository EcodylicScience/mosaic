"""The built-in schema and the space that each tracks row records.

``std_format_base`` and ``std_format_space`` let a machine without the package that
declares a schema read its tables. The row builder fills them for every writer, from
the registry, or from the record of the source row for a schema that is not
registered. They are outside every key, composition and identifier.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Generator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.tracks_index import (
    TRACKS_INDEX_COLUMNS,
    TRACKS_INDEX_PATH_COLUMNS,
    TracksRowDraft,
    backfill_table_digests,
    index_tracks_variant,
    read_tracks_index,
    recorded_schema,
    tracks_compositions,
    tracks_index_path,
    write_tracks_row,
)
from mosaic.core.pipeline.upgrade_tracks import upgrade_trex_tables
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.schema import (
    TRACK_SCHEMAS,
    TableSchema,
    TrackSchema,
    register_track_schema,
)
from mosaic.core.scope import Scope
from tests.helpers import (
    TRACKER_RUNS,
    MediaClip,
    converted_source,
    install_fake_pose_inference,
    make_dataset,
    record_variant_camera,
    track_table,
    tracker_run_dataset,
    write_media_index,
)

_VARIANT = "convert-x.0.1-aaaaaaaaaa"
_CELLS = ["std_format_base", "std_format_space"]
_CLIPS = [MediaClip(sequence="solo", filename="solo.mp4", video_uuid="us")]


@pytest.fixture(autouse=True)
def no_held_records() -> Generator[None]:
    """Start and end each test with no record held by this process."""
    forget_pending()
    yield
    forget_pending()


@pytest.fixture
def schemas() -> Generator[None]:
    """The invented schemas of this module, registered for one test."""
    declared = [
        TrackSchema(name="acme__on_trex", extends="trex_v2"),
        TrackSchema(name="acme__fish", extends="mosaic_v1"),
        TrackSchema(name="acme__on_fish", extends="acme__fish"),
        TrackSchema(name="acme__alone", required={"frame"}, space="world_m"),
        TrackSchema(name="acme__spaceless", required={"frame"}),
    ]
    for schema in declared:
        register_track_schema(schema)
    yield
    for schema in declared:
        _ = TRACK_SCHEMAS.pop(schema.name, None)


def _table(ds: Dataset, sequence: str, variant: str = _VARIANT) -> Path:
    path = tracks_variant_root(ds.get_root("tracks"), variant) / f"{sequence}.parquet"
    _ = write_parquet_atomic(track_table("", sequence), path)
    return path


def _write(
    ds: Dataset,
    sequence: str,
    std_format: str,
    table_schema: TableSchema | None = None,
    variant: str = _VARIANT,
) -> None:
    write_tracks_row(
        ds,
        run_id=variant,
        group="",
        sequence=sequence,
        out_path=_table(ds, sequence, variant),
        producer="convert-x",
        std_format=std_format,
        n_rows=40,
        carries_tracklets=None,
        camera="",
        table_schema=table_schema,
    )


def _records(ds: Dataset) -> dict[tuple[str, str], tuple[str, str, str]]:
    """Each row's ``(run_id, sequence)`` with its schema, base and space."""
    found: dict[tuple[str, str], tuple[str, str, str]] = {}
    for _, row in read_tracks_index(ds).iterrows():
        record = recorded_schema(row)
        found[(str(row["run_id"]), str(row["sequence"]))] = (
            record.name,
            record.base,
            record.space,
        )
    return found


def test_the_record_follows_the_schema_name() -> None:
    at = TRACKS_INDEX_COLUMNS.index("std_format")

    assert TRACKS_INDEX_COLUMNS[at + 1 : at + 3] == _CELLS
    assert not set(_CELLS) & set(TRACKS_INDEX_PATH_COLUMNS)
    defaults = {
        each.name: each.default
        for each in dataclasses.fields(TracksRowDraft)
        if each.name == "table_schema"
    }
    assert defaults == {"table_schema": None}


@pytest.mark.parametrize(
    ("std_format", "base", "space"),
    [
        ("mosaic_v1", "mosaic_v1", "image_px"),
        ("trex_v2", "trex_v2", "image_px"),
        ("trex_v1", "trex_v1", "plane_cm"),
        ("acme__on_trex", "trex_v2", "image_px"),
        ("acme__on_fish", "mosaic_v1", "image_px"),
        ("acme__alone", "", "world_m"),
        ("acme__spaceless", "", ""),
        ("acme__absent", "", ""),
    ],
)
def test_a_row_records_the_nearest_built_in_schema_and_the_space(
    tmp_path: Path, schemas: None, std_format: str, base: str, space: str
) -> None:
    ds = make_dataset(tmp_path / "ds")

    _write(ds, "s", std_format)

    assert _records(ds) == {(_VARIANT, "s"): (std_format, base, space)}


def test_an_unregistered_name_takes_the_given_record(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    _write(
        ds,
        "given",
        "acme__absent",
        TableSchema("acme__absent", "mosaic_v1", "image_px"),
    )
    _write(ds, "held", "trex_v1", TableSchema("trex_v1", "mosaic_v1", "image_px"))

    assert _records(ds) == {
        (_VARIANT, "given"): ("acme__absent", "mosaic_v1", "image_px"),
        (_VARIANT, "held"): ("trex_v1", "trex_v1", "plane_cm"),
    }


def test_an_index_without_the_columns_reads_blank_and_keeps_its_bytes(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _write(ds, "old", "mosaic_v1")
    path = tracks_index_path(ds)
    older = pd.read_csv(path, dtype=str, keep_default_na=False).drop(columns=_CELLS)
    older.to_csv(path, index=False)
    before = path.read_bytes()

    assert _records(ds) == {(_VARIANT, "old"): ("mosaic_v1", "", "")}
    assert path.read_bytes() == before

    _write(ds, "new", "mosaic_v1")

    assert path.read_text().splitlines()[0].split(",") == TRACKS_INDEX_COLUMNS
    assert _records(ds) == {
        (_VARIANT, "old"): ("mosaic_v1", "", ""),
        (_VARIANT, "new"): ("mosaic_v1", "mosaic_v1", "image_px"),
    }


def test_the_record_is_outside_the_key_and_the_composition(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _write(ds, "s", "acme__absent")
    blank = tracks_compositions(ds, [_VARIANT])

    _write(
        ds, "s", "acme__absent", TableSchema("acme__absent", "mosaic_v1", "image_px")
    )

    assert len(read_tracks_index(ds)) == 1
    assert tracks_compositions(ds, [_VARIANT]) == blank


def test_a_backfill_pass_keeps_the_record(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _write(
        ds, "s", "acme__absent", TableSchema("acme__absent", "mosaic_v1", "image_px")
    )
    path = tracks_index_path(ds)
    index = pd.read_csv(path, dtype=str, keep_default_na=False)
    index["table_digest"] = ""
    index.to_csv(path, index=False)

    _ = backfill_table_digests(ds)
    _ = ds.reindex(dry_run=False)

    assert str(read_tracks_index(ds).iloc[0]["table_digest"])
    assert _records(ds) == {(_VARIANT, "s"): ("acme__absent", "mosaic_v1", "image_px")}


def _assert_built_in_record(ds: Dataset, producer: str, std_format: str) -> None:
    index = read_tracks_index(ds)
    rows = index[index["producer"] == producer]
    assert not rows.empty
    for _, row in rows.iterrows():
        assert recorded_schema(row) == TableSchema(std_format, std_format, "image_px")


def test_a_conversion_writes_the_record_and_no_param(tmp_path: Path) -> None:
    ds = converted_source(tmp_path / "source")

    _assert_built_in_record(ds, "convert-trex_npz", "trex_v2")
    sidecars = list(ds.get_root("tracks").glob("*/params.json"))
    assert sidecars
    for sidecar in sidecars:
        assert "std_format_" not in sidecar.read_text()


@pytest.mark.parametrize("tracker", sorted(TRACKER_RUNS))
def test_a_tracker_writes_the_record(
    tmp_path: Path, tracker: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = TRACKER_RUNS[tracker][0](monkeypatch)
    ds = tracker_run_dataset(tmp_path, _CLIPS)

    _ = run_op(ds, tracker, TRACKER_RUNS[tracker][1](tmp_path))

    index = read_tracks_index(ds)
    for _, row in index.iterrows():
        record = recorded_schema(row)
        assert record.base == record.name != ""
        assert record.space == "image_px"


def test_an_inference_run_writes_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = install_fake_pose_inference(monkeypatch)
    model = tmp_path / "m.pt"
    _ = model.write_bytes(b"weights")
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, _CLIPS)

    _ = run_op(
        ds, "infer-pose", {"model": str(model)}, scope=Scope(entries=[("", "solo")])
    )

    _assert_built_in_record(ds, "infer-pose", "mosaic_v1")


def test_indexing_a_variant_writes_the_record(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _table(ds, "s")
    record_variant_camera(ds, _VARIANT, "")

    _ = index_tracks_variant(
        ds, _VARIANT, std_format="mosaic_v1", carries_tracklets=None
    )

    _assert_built_in_record(ds, "convert-x", "mosaic_v1")


def test_an_upgrade_writes_the_record(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    variant = "convert-trex_npz.0.1-aaaaaaaaaa"
    table = track_table("", "s").drop(columns=["feat_a"])
    table["poseX0"] = table["X"]
    table["poseY0"] = table["Y"]
    table["X#wcentroid"] = table["X"]
    table["Y#wcentroid"] = table["Y"]
    table["cm_per_pixel"] = np.full(len(table), 0.25)
    path = tracks_variant_root(ds.get_root("tracks"), variant) / "s.parquet"
    _ = write_parquet_atomic(table, path)
    write_tracks_row(
        ds,
        run_id=variant,
        group="",
        sequence="s",
        out_path=path,
        producer="convert-trex_npz",
        std_format="trex_v1",
        n_rows=len(table),
        carries_tracklets=None,
        camera="",
    )

    assert len(upgrade_trex_tables(ds, apply=True).upgraded) == 1

    upgraded = read_tracks_index(ds)
    upgraded = upgraded[upgraded["run_id"] != variant]
    assert recorded_schema(upgraded.iloc[0]) == TableSchema(
        "trex_v2", "trex_v2", "image_px"
    )
