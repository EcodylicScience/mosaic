"""The ``clocks`` root and its index: one row per clocked camera or stream."""

from __future__ import annotations

import csv
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.clock_index import (
    CLOCKS_ROOT,
    ClockRow,
    clock_index,
    clock_index_path,
    read_clock_rows,
)
from tests.helpers import make_dataset

_COLUMNS = [
    "group",
    "sequence",
    "camera",
    "stream",
    "kind",
    "provenance",
    "clock_id",
    "offset_s",
    "rate_hz",
    "frame_number_offset",
    "anchors",
    "period_s",
    "n_frames",
    "n_gaps",
    "max_gap_s",
    "residual_s",
    "abs_path",
    "digest",
    "source",
    "builder_version",
]

_RATE = ClockRow(
    group="g",
    sequence="s",
    camera="a",
    stream="",
    kind="rate_offset",
    provenance="declared",
    clock_id="rate",
    offset_s="0.0",
    rate_hz="25.0",
    frame_number_offset="",
    anchors="",
    period_s="0.04",
    n_frames=10,
    n_gaps=0,
    max_gap_s=0.0,
    residual_s="",
    abs_path="",
    digest="",
    source="{}",
    builder_version="1",
)
"""A closed-form row, which has no payload."""

_TIMES = replace(
    _RATE,
    camera="b",
    kind="timestamps",
    provenance="measured",
    clock_id="motif:timestamp:relative",
    offset_s="",
    rate_hz="",
    frame_number_offset="79",
    period_s="0.1",
    n_gaps=1,
    max_gap_s=0.3,
    abs_path="clocks/g__s/b.parquet",
    digest="d",
)


def _append(ds: Dataset, *rows: ClockRow) -> None:
    clock_index(clock_index_path(ds)).append(list(rows))


def _line(ds: Dataset, camera: str) -> str:
    lines = clock_index_path(ds).read_text().splitlines()
    return next(line for line in lines if line.startswith(f"g,s,{camera},"))


def _payload(ds: Dataset, name: str) -> Path:
    path = ds.get_root(CLOCKS_ROOT) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(b"payload")
    return path


def test_a_new_dataset_declares_clocks(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    assert ds.get_root(CLOCKS_ROOT) == ds.base_dir / "clocks"


def test_a_manifest_without_clocks_reads_with_it_at_the_same_version(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    ds.save()
    written = yaml.safe_load(ds.manifest_path.read_text(encoding="utf-8"))
    del written["roots"]["clocks"]
    _ = ds.manifest_path.write_text(yaml.safe_dump(written), encoding="utf-8")

    loaded = Dataset(manifest_path=ds.manifest_path).load()

    assert loaded.get_root(CLOCKS_ROOT) == loaded.base_dir / "clocks"
    assert loaded.manifest.manifest_version == written["manifest_version"]


def test_a_clocks_root_outside_the_dataset_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    with pytest.raises(ValueError, match="would resolve outside the dataset"):
        ds.set_root(CLOCKS_ROOT, tmp_path / "elsewhere")


def test_the_columns_are_in_order(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    _append(ds, _RATE)

    header = clock_index_path(ds).read_text().splitlines()[0]
    assert header.split(",") == _COLUMNS


def test_a_dataset_without_an_index_reads_no_rows(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    assert read_clock_rows(ds) == []
    assert not clock_index_path(ds).exists()


def test_rows_with_blank_cells_are_read_back_as_written(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    zero = replace(_RATE, camera="c", offset_s="0", frame_number_offset="0")

    _append(ds, _RATE, _TIMES, zero)

    assert read_clock_rows(ds) == [_RATE, _TIMES, zero]


@pytest.mark.parametrize(
    "column",
    ["offset_s", "rate_hz", "frame_number_offset", "period_s", "residual_s"],
)
def test_a_cell_that_is_not_a_number_is_refused(column: str) -> None:
    with pytest.raises(ValueError, match="fast"):
        _ = replace(_RATE, **{column: "fast"})


def _damage_second_row(ds: Dataset, column: str, cell: str) -> None:
    with clock_index_path(ds).open(newline="") as file:
        rows = list(csv.DictReader(file))
    rows[1][column] = cell
    with clock_index_path(ds).open("w", newline="") as file:
        writer = csv.DictWriter(file, _COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.parametrize(
    ("column", "cell", "stream"),
    [("period_s", "fast", ""), ("n_frames", "", "lfp"), ("n_frames", "10.5", "")],
)
def test_a_damaged_number_cell_is_named_with_its_row(
    tmp_path: Path, column: str, cell: str, stream: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _append(ds, _RATE, replace(_TIMES, stream=stream))
    _damage_second_row(ds, column, cell)

    with pytest.raises(ValueError) as refused:
        _ = read_clock_rows(ds)

    message = str(refused.value)
    assert str(clock_index_path(ds)) in message
    assert "group 'g', sequence 's', camera 'b'" in message
    assert ("stream 'lfp'" in message) == bool(stream)
    assert f"{column} holds {cell!r}" in message
    assert "Remove the index and run `mosaic clocks build`" in message


@pytest.mark.parametrize("order", [(_RATE, _TIMES), (_TIMES, _RATE)])
def test_a_later_row_leaves_the_text_of_an_earlier_one(
    tmp_path: Path, order: tuple[ClockRow, ClockRow]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    first, second = order
    _append(ds, first)
    before = _line(ds, first.camera)

    _append(ds, second)

    assert _line(ds, first.camera) == before
    assert ",79," in _line(ds, _TIMES.camera)
    assert "79.0" not in clock_index_path(ds).read_text()


def test_a_stream_stands_beside_its_camera_and_a_key_replaces_itself(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    stream = replace(_RATE, stream="lfp")
    _append(ds, _RATE, stream)
    again = replace(_RATE, n_frames=11)

    _append(ds, again)

    assert read_clock_rows(ds) == [stream, again]


def test_numeric_names_read_as_text_and_a_blank_camera_stands_beside_another(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    numeric = replace(_RATE, group="1", sequence="2", camera="3")
    blank = replace(_RATE, camera="")
    named = replace(_RATE, camera="B")

    _append(ds, numeric)
    _append(ds, blank, named)

    assert read_clock_rows(ds) == [numeric, blank, named]


def _absolute_row(ds: Dataset) -> ClockRow:
    """A row whose payload and anchor table are absolute paths inside *ds*."""
    return replace(
        _TIMES,
        kind="affine",
        abs_path=str(_payload(ds, "g__s/b.parquet")),
        anchors=str(_payload(ds, "g__s/b.anchors.csv")),
    )


def test_make_portable_relativizes_the_payload_and_the_anchors(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _append(ds, _absolute_row(ds), _RATE)

    _ = ds.make_portable()

    moved, closed_form = read_clock_rows(ds)
    assert moved.abs_path == "clocks/g__s/b.parquet"
    assert moved.anchors == "clocks/g__s/b.anchors.csv"
    assert closed_form == _RATE


def test_rewrite_index_paths_maps_the_payload_and_the_anchors(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    row = _absolute_row(ds)
    _append(ds, row, _RATE)
    elsewhere = tmp_path / "moved"

    _ = ds.rewrite_index_paths({str(ds.base_dir): str(elsewhere)})

    moved, closed_form = read_clock_rows(ds)
    assert Path(moved.abs_path) == elsewhere / "clocks/g__s/b.parquet"
    assert Path(moved.anchors) == elsewhere / "clocks/g__s/b.anchors.csv"
    assert closed_form == _RATE


def test_reindex_and_reconcile_keep_a_row_without_a_payload(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _append(ds, _RATE)

    _ = ds.reindex(dry_run=False)
    _ = ds.reconcile(apply=True)

    assert read_clock_rows(ds) == [_RATE]


def test_a_copy_of_the_dataset_reads_the_same_rows(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    ds.save()
    _ = _payload(ds, "g__s/b.parquet")
    _append(ds, _TIMES, _RATE)

    _ = shutil.copytree(ds.base_dir, tmp_path / "copy")
    shutil.rmtree(ds.base_dir)
    copy = Dataset(manifest_path=tmp_path / "copy" / ds.manifest_path.name).load()

    rows = read_clock_rows(copy)
    assert rows == [_TIMES, _RATE]
    assert copy.resolve_path(rows[0].abs_path).read_bytes() == b"payload"
