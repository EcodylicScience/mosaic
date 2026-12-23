"""The passes of ``mosaic measure-tracks``: one pass's rule, and what all share.

``mosaic measure-tracks`` rewrites every row of the tracks index to what its rule
gives. The ``media_frames`` pass fills the cell for a table published before it
existed. It rebuilds what the row's run read from the variant's record
(:func:`~mosaic.core.pipeline.tracks_axis.recorded_media_frames`) and asks the
axis the bridge asks, so a run under a frame window and a converted or resampled
table get a blank cell. It clears a cell that the rule leaves blank, such as one an
earlier backfill filled from the entry's media, and keeps the value of a row whose
run cannot be established. Each case runs a producer, sets the cell, backfills it,
and expects the value the bridge recorded.

Every pass reads the media index and the sequence projection, where its rule
needs them, once for all its rows. It asks the rules outside the index lock,
because over a large index they take long enough that a tracker publishing
meanwhile would time out waiting for the lock. A row whose producer this process
has not registered is reported apart from one whose run cannot be established.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import mosaic.core.pipeline.tracks_index as tracks_index
import mosaic.tracking.litpose.dataset_runs as litpose_runs
import mosaic.tracking.sleap.dataset_runs as sleap_runs
import mosaic.tracking.trex.dataset_runs as trex_runs
import mosaic.tracking.ultralytics_track.dataset_runs as ultralytics_runs
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.index_commit import IndexBuild, write_index_file
from mosaic.core.pipeline.index_lock import index_lock
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.tracks_index import (
    backfill_frame_extents,
    backfill_frames_read,
    backfill_known_tail_loss,
    backfill_media_frames,
    backfill_pair_frames,
    read_frames_read,
    read_media_frames,
    read_pair_frames,
    read_tracks_index,
    tracks_index_path,
    write_tracks_row,
)
from mosaic.core.scope import Scope
from mosaic.core.track_library.sleap import SleapAnalysisH5Converter
from mosaic.tracking.litpose.params import LitposeParams
from mosaic.tracking.sleap.params import SleapParams
from mosaic.tracking.trex.params import TrexParams
from mosaic.tracking.trex.pv import PvHeader
from mosaic.tracking.ultralytics_track.params import UltralyticsParams
from tests.helpers import (
    MediaClip,
    add_counted_row,
    add_track_sequences,
    converted_sleap_dataset,
    count_index_reads,
    install_fake_litpose,
    install_fake_pose_inference,
    install_fake_sleap,
    install_fake_trex,
    install_fake_ultralytics,
    make_dataset,
    run_fresh,
    set_tracks_cell,
    stub_join,
    write_litpose_model,
    write_media_index,
    write_sleap_analysis_h5,
    write_sleap_model,
)


_FRAMES = 30
"""How many frames each clip holds."""

type Producer = Callable[[Dataset, Path, pytest.MonkeyPatch], None]
"""Run one producer over the dataset's entry, with a fake for its tool."""


def _dataset(tmp_path: Path, clips: int = 1) -> Dataset:
    """One entry, ``vid1``, of *clips* clips, with the join that several need."""
    ds = make_dataset(tmp_path / "ds")
    uids = [f"uid-{order}" for order in range(clips)]
    write_media_index(
        ds,
        [
            MediaClip(
                sequence="vid1",
                filename=f"c{order}.mp4",
                video_order=order,
                video_uuid=uid,
                frame_count=_FRAMES,
            )
            for order, uid in enumerate(uids)
        ],
    )
    if clips > 1:
        _ = stub_join(ds, uids)
    return ds


def _trex(**params: object) -> Producer:
    def run(ds: Dataset, _tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _ = install_fake_trex(monkeypatch)
        _ = trex_runs.run_trex(
            ds,
            TrexParams.model_validate(
                {"detect_type": "background_subtraction", **params}
            ),
        )

    return run


def _ultralytics(**params: object) -> Producer:
    def run(ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _ = install_fake_ultralytics(monkeypatch)
        model = tmp_path / "yolo" / "best.pt"
        model.parent.mkdir(parents=True)
        _ = model.write_bytes(b"weights")
        stated = {"model_path": str(model), **params}
        _ = ultralytics_runs.run_ultralytics(
            ds, UltralyticsParams.model_validate(stated)
        )

    return run


def _sleap(**params: object) -> Producer:
    def run(ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _ = install_fake_sleap(monkeypatch)
        model = write_sleap_model(tmp_path / "sleap_model")
        stated = {"model_paths": [str(model)], **params}
        _ = sleap_runs.run_sleap(ds, SleapParams.model_validate(stated))

    return run


def _litpose(ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _ = install_fake_litpose(monkeypatch)
    model = write_litpose_model(tmp_path / "litpose_model")
    _ = litpose_runs.run_litpose(ds, LitposeParams(model_path=str(model)))


def _infer_pose(**params: object) -> Producer:
    def run(ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _ = install_fake_pose_inference(monkeypatch)
        model = tmp_path / "weights" / "best.pt"
        model.parent.mkdir(parents=True)
        _ = model.write_bytes(b"weights")
        stated = {"model": str(model), **params}
        _ = run_op(ds, "infer-pose", stated, scope=Scope(entries=[("", "vid1")]))

    return run


def _blank_media_frames(ds: Dataset) -> None:
    set_tracks_cell(ds, "media_frames", "")


def _recorded(ds: Dataset) -> int | None:
    rows = read_tracks_index(ds)
    assert len(rows) == 1
    return read_media_frames(rows.iloc[0])


# --- the media_frames pass ----------------------------------------------------


@pytest.mark.parametrize(
    ("clips", "produce", "expected"),
    [
        (1, _trex(), _FRAMES),
        (2, _trex(), 2 * _FRAMES),
        (2, _trex(analysis_range=(0, 9)), None),
        (1, _trex(track_extra_settings={"analysis_range": [0, 9]}), None),
        (1, _trex(convert_extra_settings={"video_conversion_range": [0, 9]}), None),
        (1, _ultralytics(), _FRAMES),
        (1, _ultralytics(start_frame=5), None),
        (1, _sleap(), _FRAMES),
        (1, _sleap(analysis_range=(0, 9)), None),
        (1, _litpose, _FRAMES),
        (1, _infer_pose(), _FRAMES),
        (1, _infer_pose(start_frame=5), None),
    ],
    ids=[
        "trex-one-clip",
        "trex-two-clips",
        "trex-window-field",
        "trex-track-setting",
        "trex-convert-setting",
        "ultralytics",
        "ultralytics-window",
        "sleap",
        "sleap-window",
        "litpose",
        "infer-pose",
        "infer-pose-window",
    ],
)
def test_a_backfilled_row_holds_what_the_bridge_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    clips: int,
    produce: Producer,
    expected: int | None,
) -> None:
    ds = _dataset(tmp_path, clips)
    produce(ds, tmp_path, monkeypatch)
    assert _recorded(ds) == expected, "the bridge"

    _blank_media_frames(ds)
    _ = backfill_media_frames(ds)

    assert _recorded(ds) == expected, "the backfill"

    # A stale count, as the backfill that filled every row from the media left it.
    set_tracks_cell(ds, "media_frames", "999")
    done = backfill_media_frames(ds)

    assert _recorded(ds) == expected, "the rewrite"
    assert (len(done.written), len(done.cleared)) == (
        (1, 0) if expected is not None else (0, 1)
    )
    assert len(done.not_established) == 0


@pytest.mark.parametrize("producer", ["convert-trex_npz", "resample-tracks", ""])
def test_a_table_made_from_another_table_is_cleared(
    tmp_path: Path, producer: str
) -> None:
    """No tool read media to make it, so nothing is compared with the media.

    An earlier backfill filled such rows from the entry's media. A blank producer
    is no tool's either: every bridge records the tracking root that published.
    """
    ds = _dataset(tmp_path)
    _ = add_counted_row(ds, producer, media_frames=_FRAMES)

    would = backfill_media_frames(ds, dry_run=True)
    assert len(would.cleared) == 1
    assert _recorded(ds) == _FRAMES, "a dry run must not write"

    done = backfill_media_frames(ds)
    assert len(done.cleared) == 1
    assert done.cleared.iloc[0]["media_frames"] == str(_FRAMES), (
        "the report names the value cleared"
    )
    assert len(done.written) == 0
    assert _recorded(ds) is None
    assert len(backfill_media_frames(ds).cleared) == 0, "not idempotent"


def _frames_read(ds: Dataset) -> int | None:
    rows = read_tracks_index(ds)
    assert len(rows) == 1
    return read_frames_read(rows.iloc[0])


def test_a_converter_that_keeps_the_base_hook_has_its_count_cleared(
    tmp_path: Path,
) -> None:
    """It records no count, so a filled cell is not one its source can confirm."""
    ds = _dataset(tmp_path)
    _ = add_counted_row(ds, "convert-trex_npz", frames_read=18)

    would = backfill_frames_read(ds, dry_run=True)
    assert len(would.cleared) == 1
    assert _frames_read(ds) == 18, "a dry run must not write"

    done = backfill_frames_read(ds)
    assert len(done.cleared) == 1
    assert (len(done.written), len(done.not_established)) == (0, 0)
    assert _frames_read(ds) is None
    assert len(backfill_frames_read(ds).cleared) == 0, "not idempotent"


# --- the frames_read pass over a conversion ------------------------------------


def test_a_conversion_s_filled_count_is_kept_while_its_source_holds_it(
    tmp_path: Path,
) -> None:
    ds, _raw = converted_sleap_dataset(tmp_path / "ds", frames=4)
    before = tracks_index_path(ds).read_bytes()

    done = backfill_frames_read(ds)

    assert _frames_read(ds) == 4
    assert [len(f) for f in (done.written, done.cleared, done.not_established)] == [
        0,
        0,
        0,
    ]
    assert tracks_index_path(ds).read_bytes() == before, "the pass wrote nothing"


def test_a_conversion_s_blank_count_is_filled_from_its_source(tmp_path: Path) -> None:
    ds, _raw = converted_sleap_dataset(tmp_path / "ds", frames=4)
    set_tracks_cell(ds, "frames_read", "")

    would = backfill_frames_read(ds, dry_run=True)
    assert len(would.written) == 1
    assert _frames_read(ds) is None, "a dry run must not write"

    assert len(backfill_frames_read(ds).written) == 1
    assert _frames_read(ds) == 4
    assert len(backfill_frames_read(ds).written) == 0, "not idempotent"


def test_a_conversion_s_count_that_its_source_no_longer_holds_is_rewritten(
    tmp_path: Path,
) -> None:
    ds, raw = converted_sleap_dataset(tmp_path / "ds", frames=4)
    set_tracks_cell(ds, "frames_read", "9")

    done = backfill_frames_read(ds)

    assert len(done.written) == 1
    assert _frames_read(ds) == 4

    write_sleap_analysis_h5(raw, np.zeros((6, 1, 2, 2)))
    assert len(backfill_frames_read(ds).written) == 1
    assert _frames_read(ds) == 6


def test_a_conversion_whose_source_is_missing_keeps_its_count(tmp_path: Path) -> None:
    ds, raw = converted_sleap_dataset(tmp_path / "ds", frames=4)
    raw.unlink()

    done = backfill_frames_read(ds)

    assert _frames_read(ds) == 4
    assert (len(done.written), len(done.cleared)) == (0, 0)
    assert len(done.not_established) == 1
    assert done.not_established.iloc[0]["frames_read"] == "4"


def test_a_conversion_whose_source_the_hook_rejects_keeps_its_count(
    tmp_path: Path,
) -> None:
    """A file that is no HDF5 raises ``OSError`` from the hook."""
    ds, raw = converted_sleap_dataset(tmp_path / "ds", frames=4)
    _ = raw.write_bytes(b"not an hdf5 file")

    done = backfill_frames_read(ds)

    assert _frames_read(ds) == 4
    assert (len(done.written), len(done.cleared)) == (0, 0)
    assert len(done.not_established) == 1


def test_a_conversion_whose_hook_raises_a_value_error_keeps_its_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, _raw = converted_sleap_dataset(tmp_path / "ds", frames=4)

    def rejected(self: SleapAnalysisH5Converter, path: Path) -> int | None:
        raise ValueError(f"no frame axis in {path.name}")

    monkeypatch.setattr(SleapAnalysisH5Converter, "frames_read", rejected)

    done = backfill_frames_read(ds)

    assert _frames_read(ds) == 4
    assert len(done.not_established) == 1


def test_a_conversion_no_converter_holds_is_reported_apart_and_kept(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    source = tmp_path / "ds" / "raw" / "vid1.rows"
    source.parent.mkdir(parents=True)
    _ = source.write_text("rows")
    _ = add_counted_row(ds, "convert-acme__rows", frames_read=18, source=source)

    done = backfill_frames_read(ds)

    assert _frames_read(ds) == 18
    assert (len(done.written), len(done.cleared), len(done.not_established)) == (
        0,
        0,
        0,
    )
    assert list(done.unregistered["producer"]) == ["convert-acme__rows"]


def _trex_one_clip(
    ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _trex()(ds, tmp_path, monkeypatch)
    assert _recorded(ds) == _FRAMES


def _without_variant_record(ds: Dataset) -> None:
    for record in ds.get_root("tracks").rglob("params.json"):
        record.unlink()


def _without_media_index(ds: Dataset) -> None:
    (ds.get_root(ds.resolve_media_root()) / "index.csv").unlink()


@pytest.mark.parametrize(
    "unestablish",
    [_without_variant_record, _without_media_index],
    ids=["no-variant-record", "no-media-index"],
)
def test_a_row_whose_run_cannot_be_established_keeps_its_value(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    unestablish: Callable[[Dataset], None],
) -> None:
    """An unmounted media root or a lost record must not wipe a cell."""
    ds = _dataset(tmp_path)
    _trex_one_clip(ds, tmp_path, monkeypatch)
    set_tracks_cell(ds, "media_frames", "999")
    unestablish(ds)

    done = backfill_media_frames(ds)

    assert _recorded(ds) == 999
    assert (len(done.written), len(done.cleared)) == (0, 0)
    assert len(done.not_established) == 1
    assert done.not_established.iloc[0]["media_frames"] == "999"


def test_a_row_whose_media_has_changed_since_its_run_keeps_its_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Today's media is not what the run read, so its length is no rule's value."""
    import mosaic.core.pipeline.tracks_axis as tracks_axis

    ds = _dataset(tmp_path)
    _trex_one_clip(ds, tmp_path, monkeypatch)
    set_tracks_cell(ds, "consumed_media_composition", "then")

    def now(_ds: Dataset, entries: object) -> dict[tuple[str, str], str]:
        return {("", "vid1"): "now"}

    monkeypatch.setattr(tracks_axis, "media_compositions_for", now)

    done = backfill_media_frames(ds)

    assert _recorded(ds) == _FRAMES
    assert len(done.not_established) == 1
    assert (len(done.written), len(done.cleared)) == (0, 0)


def _two_cameras(tmp_path: Path) -> Dataset:
    """One entry whose ``right`` camera holds more frames than its ``left``."""
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds,
        [
            MediaClip(
                sequence="vid1",
                camera=camera,
                filename=f"{camera}.mp4",
                video_uuid=f"uid-{camera}",
                frame_count=frames,
            )
            for camera, frames in (("left", _FRAMES), ("right", 2 * _FRAMES))
        ],
    )
    return ds


def test_a_row_of_a_named_camera_is_filled_with_that_cameras_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _two_cameras(tmp_path)
    _trex(camera="right")(ds, tmp_path, monkeypatch)
    _blank_media_frames(ds)

    done = backfill_media_frames(ds)

    assert _recorded(ds) == 2 * _FRAMES
    assert len(done.not_established) == 0


def test_a_row_that_names_no_camera_of_a_two_camera_entry_is_not_established(
    tmp_path: Path,
) -> None:
    ds = _two_cameras(tmp_path)
    _ = add_counted_row(ds, "trex", media_frames=999)

    done = backfill_media_frames(ds)

    assert _recorded(ds) == 999
    assert (len(done.written), len(done.cleared)) == (0, 0)
    assert len(done.not_established) == 1


def test_a_row_of_a_camera_that_the_media_no_longer_lists_is_not_established(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One camera is left, and it is not the one that the run read."""
    ds = _two_cameras(tmp_path)
    _trex(camera="right")(ds, tmp_path, monkeypatch)
    set_tracks_cell(ds, "media_frames", "999")
    # A blank media cell is unknown, so the changed media is not what answers.
    set_tracks_cell(ds, "consumed_media_composition", "")
    write_media_index(
        ds,
        [MediaClip(sequence="vid1", camera="left", filename="left.mp4")],
    )

    done = backfill_media_frames(ds)

    assert _recorded(ds) == 999
    assert len(done.not_established) == 1


def test_a_row_is_reported_not_established_only_when_it_holds_a_value(
    tmp_path: Path,
) -> None:
    """A blank cell left blank loses nothing, so it is not reported as kept.

    Both rows name a variant that has no record, so neither run can be
    established.
    """
    ds = _dataset(tmp_path)
    for sequence, media_frames in (("held", _FRAMES), ("blank", None)):
        out = ds.get_root("tracks") / "trex.0.2-0123456789" / f"{sequence}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"frame": [0, 1], "id": [0, 0]}).to_parquet(out)
        write_tracks_row(
            ds,
            run_id="trex.0.2-0123456789",
            group="",
            sequence=sequence,
            out_path=out,
            producer="trex",
            std_format="trex_v2",
            n_rows=2,
            media_frames=media_frames,
            carries_tracklets=None,
            camera="",
        )

    done = backfill_media_frames(ds)

    assert done.not_established["sequence"].tolist() == ["held"]
    assert (len(done.written), len(done.cleared)) == (0, 0)


def test_a_row_whose_media_was_re_indexed_since_its_run_keeps_its_value(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The entry now holds another clip of another length, which its run never read.

    Its media composition is projected as a scan projects it, so the one the row
    recorded at its run and the one the media holds now are both known.
    """
    ds = _dataset(tmp_path)
    _ = ds.rebuild_sequence_index("media_raw")
    _trex_one_clip(ds, tmp_path, monkeypatch)
    write_media_index(
        ds,
        [
            MediaClip(
                sequence="vid1",
                filename="c0.mp4",
                video_uuid="uid-replaced",
                frame_count=2 * _FRAMES,
            )
        ],
    )
    _ = ds.rebuild_sequence_index("media_raw")

    done = backfill_media_frames(ds)

    assert _recorded(ds) == _FRAMES
    assert len(done.not_established) == 1
    assert (len(done.written), len(done.cleared)) == (0, 0)


def test_a_row_whose_variant_has_no_record_stays_blank(tmp_path: Path) -> None:
    """Whether its run read the whole entry cannot be established."""
    ds = _dataset(tmp_path)
    out = ds.get_root("tracks") / "trex.0.2-0123456789" / "vid1.parquet"
    out.parent.mkdir(parents=True)
    pd.DataFrame({"frame": [0, 1], "id": [0, 0]}).to_parquet(out)
    write_tracks_row(
        ds,
        run_id="trex.0.2-0123456789",
        group="",
        sequence="vid1",
        out_path=out,
        producer="trex",
        std_format="trex_v2",
        n_rows=2,
        carries_tracklets=None,
        camera="",
    )

    assert len(backfill_media_frames(ds).written) == 0
    assert _recorded(ds) is None


# --- what every pass shares ---------------------------------------------------


_SEQUENCES = ("a", "b", "c")


def _tracked(
    tmp_path: Path, sequences: Sequence[str], monkeypatch: pytest.MonkeyPatch
) -> Dataset:
    """Run the fake TREx over one clip for each of *sequences*."""
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds,
        [
            MediaClip(sequence=sequence, filename=f"{sequence}.mp4")
            for sequence in sequences
        ],
    )
    _ = ds.rebuild_sequence_index("media_raw")
    _ = install_fake_trex(monkeypatch)
    _ = trex_runs.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    return ds


def test_a_pass_reads_the_media_records_once_for_all_its_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _tracked(tmp_path, _SEQUENCES, monkeypatch)
    set_tracks_cell(ds, "media_frames", "")
    reads = count_index_reads(monkeypatch)

    media = backfill_media_frames(ds)
    tail = backfill_known_tail_loss(ds)

    assert sorted(media.written["sequence"]) == list(_SEQUENCES)
    assert tail.unregistered.empty
    assert reads.media_scopes == 1, "the media pass resolves every entry at once"
    assert reads.compositions == 2, "each pass reads the compositions once"


def _another_thread_takes_the_lock(path: Path) -> bool:
    """Whether another thread takes the lock on *path* within a second."""
    taken: list[bool] = []

    def take() -> None:
        with index_lock(path, timeout=1.0):
            taken.append(True)

    worker = threading.Thread(target=take, daemon=True)
    worker.start()
    worker.join(timeout=1.0)
    return taken == [True]


def test_a_writer_does_not_wait_while_a_pass_judges_its_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rules read media and the runs' files, the slow part of a pass."""
    ds = _tracked(tmp_path, _SEQUENCES, monkeypatch)
    read_header = trex_runs.read_pv_header
    taken: list[bool] = []

    def judged(path: Path) -> PvHeader | None:
        taken.append(_another_thread_takes_the_lock(tracks_index_path(ds)))
        return read_header(path)

    monkeypatch.setattr(trex_runs, "read_pv_header", judged)

    _ = backfill_frames_read(ds)

    assert taken == [True] * len(_SEQUENCES)


def test_a_row_published_while_a_pass_judges_keeps_what_it_was_published_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row republished and a row added after the pass read the index.

    Each holds what its producer wrote after the rule was asked, so the pass
    leaves it, and writes only the row it judged as it still is.
    """
    ds = _tracked(tmp_path, ("a", "b"), monkeypatch)
    set_tracks_cell(ds, "frames_read", "")
    (republished,) = [
        row for _, row in read_tracks_index(ds).iterrows() if row["sequence"] == "a"
    ]
    table = ds.resolve_path(str(republished["abs_path"]))
    added = table.with_name("c.parquet")
    pd.DataFrame({"frame": [0, 1], "id": [0, 0]}).to_parquet(added)
    read_header = trex_runs.read_pv_header
    published: list[str] = []

    def publish(sequence: str, out_path: Path, frames_read: int) -> None:
        write_tracks_row(
            ds,
            run_id=str(republished["run_id"]),
            group="",
            sequence=sequence,
            out_path=out_path,
            producer="trex",
            std_format=str(republished["std_format"]),
            n_rows=2,
            frames_read=frames_read,
            carries_tracklets=None,
            camera="",
        )
        published.append(sequence)

    def judged(path: Path) -> PvHeader | None:
        if not published:
            publish("a", table, 77)
            publish("c", added, 88)
        return read_header(path)

    monkeypatch.setattr(trex_runs, "read_pv_header", judged)

    done = backfill_frames_read(ds)

    assert done.written["sequence"].tolist() == ["b"]
    held = {
        str(row["sequence"]): read_frames_read(row)
        for _, row in read_tracks_index(ds).iterrows()
    }
    assert held == {"a": 77, "b": 4, "c": 88}


_CORE_ONLY_BACKFILL = """
import json
import sys

from mosaic.core.dataset import open_dataset

ds = open_dataset(sys.argv[1])
media = ds.measure_media_frames(dry_run=True)
read = ds.measure_frames_read(dry_run=True)
tail = ds.measure_known_tail_loss(dry_run=True)
print(json.dumps({
    "tracking": "mosaic.tracking" in sys.modules,
    "media": [len(media.written), len(media.not_established)],
    "read": [len(read.written), len(read.not_established)],
    "tail": [len(tail.written), len(tail.not_established)],
    "unregistered": [
        sorted(media.unregistered["producer"]),
        sorted(read.unregistered["producer"]),
        sorted(tail.unregistered["producer"]),
    ],
}))
"""


def test_a_row_whose_producer_is_not_registered_is_reported_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process that never imported the producers cannot read their rows.

    Filling nothing there would read as "nothing to fill" when the answer is
    "this process cannot tell", so those rows are reported apart from the ones
    whose run cannot be established.

    Run in a subprocess, because registration is a process-global import side
    effect that this test module has already paid.
    """
    ds = _dataset(tmp_path)
    _trex_one_clip(ds, tmp_path, monkeypatch)
    set_tracks_cell(ds, "media_frames", "")
    set_tracks_cell(ds, "frames_read", "")

    output = run_fresh(_CORE_ONLY_BACKFILL, args=[str(ds.manifest_path)])
    reported = json.loads(output.splitlines()[-1])

    assert reported["tracking"] is False, "the probe imported mosaic.tracking"
    assert reported["media"] == [0, 0]
    assert reported["read"] == [0, 0]
    assert reported["tail"] == [0, 0]
    assert reported["unregistered"] == [["trex"], ["trex"], ["trex"]]

    # The same passes in this process, where the producers are registered. The
    # fake TREx read a stub clip, whose header tells no loss.
    media = backfill_media_frames(ds, dry_run=True)
    read = backfill_frames_read(ds, dry_run=True)
    tail = backfill_known_tail_loss(ds, dry_run=True)
    assert (len(media.written), len(media.unregistered)) == (1, 0)
    assert (len(read.written), len(read.unregistered)) == (1, 0)
    assert (len(tail.written), len(tail.unregistered)) == (0, 0)


def _cells(ds: Dataset) -> list[tuple[str, str]]:
    """The ``(pair_frames, ids_per_frame)`` cells of each row, in index order."""
    frame = read_tracks_index(ds)
    return list(zip(frame["pair_frames"], frame["ids_per_frame"], strict=True))


def test_pair_frames_fills_a_blank_row_and_leaves_a_filled_one(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"), n_rows=4, n_ids=3)
    set_tracks_cell(ds, "pair_frames", "99", entry=("g", "s2"))

    filled = backfill_pair_frames(ds)

    assert list(filled["sequence"]) == ["s1"]
    assert _cells(ds) == [("24", "3.0000"), ("99", "")]
    (second,) = (
        row for _, row in read_tracks_index(ds).iterrows() if row["sequence"] == "s2"
    )
    assert read_pair_frames(second) == 99
    assert len(backfill_pair_frames(ds)) == 0, "not idempotent"


def test_pair_frames_does_not_reopen_a_row_without_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    out = ds.get_root("tracks") / "g__s1.parquet"
    pd.DataFrame({"frame": [0, 1, 2]}).to_parquet(out)
    write_tracks_row(
        ds,
        run_id="v1",
        group="g",
        sequence="s1",
        out_path=out,
        producer="convert-x",
        std_format="mosaic_v1",
        n_rows=3,
        carries_tracklets=None,
        camera="",
    )
    assert _cells(ds) == [("none", "none")]

    def refuse(path: Path) -> None:
        raise AssertionError(f"reopened {path}")

    monkeypatch.setattr("mosaic.core.pipeline.tracks_index.frame_measures", refuse)

    assert len(backfill_pair_frames(ds)) == 0
    assert _cells(ds) == [("none", "none")]


def test_a_dry_run_of_pair_frames_writes_nothing_and_leaves_no_sidecar(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), n_rows=4, n_ids=2)
    index = tracks_index_path(ds)
    before = index.read_bytes()
    sidecar = index.with_name(index.name + ".lock")
    assert not sidecar.exists()

    would = backfill_pair_frames(ds, dry_run=True)

    assert len(would) == 1
    assert read_pair_frames(would.iloc[0]) == 8
    assert index.read_bytes() == before
    assert not sidecar.exists()


def _another_row_lands_before_the_write(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Add a row to the tracks index just before the next write begins."""
    real = write_index_file
    landed: list[str] = []

    def write(
        path: Path,
        build: Callable[[pd.DataFrame], IndexBuild[pd.DataFrame]],
        *,
        dry_run: bool = False,
    ) -> pd.DataFrame:
        if not landed:
            landed.append("late")
            add_track_sequences(ds, ("g", "late"), n_rows=4, n_ids=2)
        return real(path, build, dry_run=dry_run)

    monkeypatch.setattr(tracks_index, "write_index_file", write)


@pytest.mark.parametrize("backfill", [backfill_frame_extents, backfill_pair_frames])
def test_a_backfill_measures_the_rows_the_write_is_handed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    backfill: Callable[[Dataset], pd.DataFrame],
) -> None:
    """A row added after the pass began is neither erased nor left unmeasured."""
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), n_rows=4, n_ids=2)
    _another_row_lands_before_the_write(ds, monkeypatch)

    filled = backfill(ds)

    assert sorted(filled["sequence"]) == ["late", "s1"]
    assert sorted(read_tracks_index(ds)["sequence"]) == ["late", "s1"]
