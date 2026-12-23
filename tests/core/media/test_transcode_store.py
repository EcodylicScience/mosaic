"""Tests for the playback transcode of an image store and of one of its divisions.

A browser streams one file, and a store is a directory of chunk files. The playback
target decodes the store and writes that file. The analysis target keeps refusing a
store, because mosaic reads a store natively and ``export-store`` writes the plain
video that a tool opens.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import av
import numpy as np
import pandas as pd
import pytest

from mosaic_media import CHROME_149
from mosaic_media.transcode import PLAYBACK_ENCODING, TranscodeError

from mosaic.core.dataset import Dataset
from mosaic.core.media.facts_columns import row_mapping, transcode_required
from mosaic.core.media.video_io import open_frame_reader
from mosaic.core.pipeline import store_encode
from mosaic.core.pipeline.inventory import MediaDerivativeRef, inventory
from mosaic.core.pipeline.inventory.model import AnyRecord
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.transcode import TranscodeParams, transcode_recipe_hash
from mosaic.core.scope import Scope
from mosaic.media_probe_config import media_thresholds

from tests.helpers import (
    DIVISION_CREATED_UTC,
    MakeStore,
    observed,
    read_frame_code,
    store_dataset,
    video_store_maker,
    write_division_rows,
    write_h264_mp4,
)


def _originals(ds: Dataset) -> pd.DataFrame:
    return pd.read_csv(ds.get_root("media_raw") / "index.csv", dtype=str).fillna("")


def _derivatives(ds: Dataset) -> pd.DataFrame:
    return pd.read_csv(ds.get_root("media") / "index.csv", dtype=str).fillna("")


def _written(ds: Dataset) -> list[Path]:
    """Every file under the transcode kind directory, hidden ones included."""
    root = ds.get_root("media") / "transcode"
    return sorted(root.iterdir()) if root.is_dir() else []


def _live_recipe() -> str:
    return transcode_recipe_hash(
        TranscodeParams(target="playback"),
        PLAYBACK_ENCODING,
        CHROME_149,
        media_thresholds(),
    )


def _transcode(ds: Dataset, *entries: tuple[str, str]) -> None:
    _ = run_op(
        ds,
        "transcode",
        TranscodeParams(target="playback"),
        scope=Scope(entries=list(entries)),
    )


def _entry(ds: Dataset, position: int = 0) -> tuple[str, str]:
    row = _originals(ds).iloc[position]
    return str(row["group"]), str(row["sequence"])


def _keyframes(path: Path) -> list[int]:
    with av.open(str(path)) as container:
        packets = [p for p in container.demux(video=0) if p.size]
    return [index for index, packet in enumerate(packets) if packet.is_keyframe]


def _store(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> Dataset:
    return store_dataset(
        tmp_path, make_media_dataset, make_imgstore, nframes=12, fill=True
    )


def test_a_store_gets_a_playback_file_linked_from_its_row(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    ds = _store(tmp_path, make_media_dataset, make_imgstore)
    source = _originals(ds).iloc[0]

    _transcode(ds, _entry(ds))

    name = f"{source['video_uuid']}.{_live_recipe()}.playback.mp4"
    assert [path.name for path in _written(ds)] == [name]
    row = _originals(ds).iloc[0]
    assert row["playback_derivative_path"] == f"transcode/{name}"
    assert row["analysis_derivative_path"] == ""

    derivative = _derivatives(ds).iloc[0]
    assert derivative["source_video_uuid"] == source["video_uuid"]
    assert derivative["frame_count"] == "12"
    assert float(derivative["fps"]) == pytest.approx(float(source["fps"]))
    assert derivative["stream_transcode"] == ""
    assert derivative["stream_transcode_reasons"] == ""
    assert derivative["encoder"] == "libsvtav1"


def test_a_stores_playback_file_keeps_the_playback_keyframe_interval(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    ds = store_dataset(tmp_path, make_media_dataset, video_store_maker([60, 60]))

    _transcode(ds, _entry(ds))

    (written,) = _written(ds)
    keyframes = _keyframes(written)
    gaps = np.diff([*keyframes, 120])
    assert PLAYBACK_ENCODING.keyframe_interval is not None
    assert max(gaps) <= PLAYBACK_ENCODING.keyframe_interval


def test_each_division_gets_a_playback_file_of_its_own_frames(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    ds = store_dataset(
        tmp_path,
        make_media_dataset,
        video_store_maker(
            [5, 5, 5, 5, 2],
            fps=4.0,
            container_fps=25.0,
            created_utc=DIVISION_CREATED_UTC,
        ),
    )
    store = ds.get_root("media_raw") / "recordings" / "rec"
    rows = write_division_rows(ds, store, 10)
    first, second = rows[0], rows[1]

    _transcode(ds, ("rec", str(first["sequence"])), ("rec", str(second["sequence"])))

    written = {path.name.split(".")[0]: path for path in _written(ds)}
    assert sorted(written) == sorted(str(r["video_uuid"]) for r in (first, second))
    for row, start in ((first, 0), (second, 10)):
        path = written[str(row["video_uuid"])]
        with open_frame_reader(path, target="raw") as reader:
            assert reader.fps == pytest.approx(4.0)
            codes = [read_frame_code(frame) for _, frame in reader]
        assert codes == list(range(start, start + 10))


def test_a_repeated_run_does_not_encode_again(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds = _store(tmp_path, make_media_dataset, make_imgstore)
    _transcode(ds, _entry(ds))
    reads: list[str] = []

    def note(*_args: object, **_kwargs: object) -> None:
        reads.append("read")

    monkeypatch.setattr(
        store_encode,
        "open_frame_reader",
        observed(store_encode.open_frame_reader, note),
    )

    _transcode(ds, _entry(ds))

    assert reads == []


def test_a_failed_store_encode_leaves_no_file(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds = _store(tmp_path, make_media_dataset, make_imgstore)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("the chunk does not read")

    monkeypatch.setattr(
        store_encode,
        "open_frame_reader",
        observed(store_encode.open_frame_reader, fail),
    )

    with pytest.raises(Exception, match="every one of 1 entries failed"):
        _transcode(ds, _entry(ds))

    assert _written(ds) == []
    assert _originals(ds).iloc[0]["playback_derivative_path"] == ""


def test_the_analysis_target_refuses_a_store_and_names_export_store(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    ds = _store(tmp_path, make_media_dataset, make_imgstore)

    with pytest.raises(TranscodeError, match="export-store"):
        _ = run_op(
            ds,
            "transcode",
            TranscodeParams(target="analysis"),
            scope=Scope(entries=[_entry(ds)]),
        )

    assert _written(ds) == []


def test_a_scope_of_a_video_and_a_store_transcodes_both_under_one_recipe(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """A store in the scope does not refuse the run or change what a video gets.

    The video's ``moov`` box is at its end, so it gets a remuxed derivative.
    """
    ds = _store(tmp_path, make_media_dataset, make_imgstore)
    search = ds.get_root("media_raw") / "recordings"
    write_h264_mp4(search / "clip.mp4", frames=6)
    ds.index_media([search])
    originals = _originals(ds)
    entries = [(str(r["group"]), str(r["sequence"])) for _, r in originals.iterrows()]

    _transcode(ds, *entries)

    after = _originals(ds)
    assert len(after) == 2
    assert [str(link) for link in after["playback_derivative_path"]] == [
        f"transcode/{uuid}.{_live_recipe()}.playback.mp4"
        for uuid in after["video_uuid"]
    ]


def test_a_store_needs_a_playback_file_and_no_analysis_file(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    ds = _store(tmp_path, make_media_dataset, make_imgstore)
    row = row_mapping(_originals(ds).iloc[0])

    assert transcode_required(row, "playback")
    assert not transcode_required(row, "analysis")


def test_the_inventory_counts_a_store_without_a_playback_file(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    ds = _store(tmp_path, make_media_dataset, make_imgstore)
    uuid = _originals(ds).iloc[0]["video_uuid"]

    def records() -> tuple[AnyRecord | None, AnyRecord | None]:
        found = inventory(ds, kinds=["media-derivative"])
        return (
            found.record(MediaDerivativeRef(target="playback")),
            found.record(MediaDerivativeRef(target="analysis")),
        )

    playback, analysis = records()
    assert playback is not None and analysis is not None
    assert playback.extra["needs_transcode"] == {uuid}
    assert playback.extra["needs_transcode:image_store"] == {uuid}
    assert "needs_transcode:unrecorded" not in playback.extra
    assert analysis.coverage.target == frozenset()

    _transcode(ds, _entry(ds))

    playback, analysis = records()
    assert playback is not None and analysis is not None
    assert playback.status == "complete"
    assert playback.extra["needs_transcode"] == frozenset()
    assert analysis.coverage.target == frozenset()


def test_a_re_probe_keeps_a_stores_playback_link(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    ds = _store(tmp_path, make_media_dataset, make_imgstore)
    _transcode(ds, _entry(ds))
    linked = _originals(ds).iloc[0]["playback_derivative_path"]

    ds.index_media([ds.get_root("media_raw") / "recordings"])

    assert linked
    assert _originals(ds).iloc[0]["playback_derivative_path"] == linked


def test_prune_media_keeps_the_current_playback_file_and_deletes_a_superseded_one(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    ds = _store(tmp_path, make_media_dataset, make_imgstore)
    _transcode(ds, _entry(ds))
    (current,) = _written(ds)
    uuid = _originals(ds).iloc[0]["video_uuid"]
    superseded = current.with_name(f"{uuid}.deadbeef01.playback.mp4")
    _ = superseded.write_bytes(b"stub-old")

    exports = ds.prune_exports(apply=True, min_age_hours=0.0)
    assert not exports.changed
    assert exports.other_recipe == []
    assert exports.playback_linked == []

    report = ds.prune_media(apply=True, min_age_hours=0.0)

    assert current.exists()
    assert not superseded.exists()
    assert report.files_deleted == [superseded.resolve()]
    assert _originals(ds).iloc[0]["playback_derivative_path"]
