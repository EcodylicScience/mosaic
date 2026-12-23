"""What each tracker leaves on disk, pinned as a shape rather than as behavior.

The three integrations write the same kind of tree -- a run root holding
``run_params.json`` and one working directory per entry, each carrying a phase
marker and the tool's outputs -- and the run index and tracks table beside it.
The marker suites assert what a run *decides* (reuse, recompute, refuse); nothing
asserted what it *leaves*, so a change to the layout was invisible until a real
dataset stopped resolving.

That is the gap a consolidation has to be measured against: shared machinery may
change how the loop is written, and must not change a single path, marker field,
or index column. So the snapshot is normalized rather than hashed -- volatile
values (timestamps, execution ids, host, pid) are masked and the run identifier
is replaced with ``<run>``, because identity is the golden corpus's subject and
this file's subject is structure. A diff here is a layout change, and a layout
change is either intended and re-pinned in the same commit, or a defect.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.tracking.litpose.params import LitposeParams
from mosaic.tracking.sleap.params import SleapParams
from mosaic.tracking.trex.params import TrexParams
from mosaic.tracking.trex.run import TRexTrackResult

from tests.helpers import (
    FakeLitpose,
    FakeSleap,
    FakeTrex,
    install_fake_litpose,
    install_fake_sleap,
    install_fake_trex,
    make_dataset,
    write_litpose_model,
    write_media_index,
    write_sleap_model,
    write_trex_npz,
)

# Marker fields this file does not own. Masked rather than dropped, so a field
# that stops being written is still a visible diff. The first group differs
# between two identical runs; ``params_hash`` is stable but is identity, and
# identity is pinned by ``tests/data/op_identity_golden.json`` -- pinning a
# digest here too would mean two files to update for one intended change, and
# the weaker one would be updated by reflex.
_MASKED: frozenset[str] = frozenset(
    {
        "completed_at",
        "execution_id",
        "expires_at",
        "host",
        "params_hash",
        "pid",
        "started_at",
    }
)


# --- dataset fixture (shared shape with the three marker suites) ------------

_UIDS: dict[str, str] = {"vid1": "uid-vid1", "vid2": "uid-vid2"}
"""The content identity of each sequence's video."""


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    dataset = make_dataset(tmp_path, name="layout")
    write_media_index(dataset, ["vid1"], uids=_UIDS)
    return dataset


# --- the snapshot ----------------------------------------------------------


def _normalize(value: object, run_id: str) -> object:
    if isinstance(value, str):
        return value.replace(run_id, "<run>")
    return value


def snapshot(ds: Dataset, kind: str, run_id: str) -> dict[str, object]:
    """The normalized on-disk shape one tracker run left, as comparable data."""
    root = ds.get_root(kind)
    paths = sorted(
        str(p.relative_to(root)).replace(run_id, "<run>")
        for p in root.rglob("*")
        if p.is_file()
    )

    markers: dict[str, dict[str, object]] = {}
    for marker_path in sorted(root.rglob(".mosaic-*.json")):
        payload: dict[str, object] = json.loads(marker_path.read_text())
        markers[marker_path.name] = {
            key: ("<masked>" if key in _MASKED else _normalize(value, run_id))
            for key, value in sorted(payload.items())
        }

    index = pd.read_csv(root / "index.csv")
    params_path = root / run_id / "run_params.json"
    tracks_parquet = sorted(ds.get_root("tracks").rglob("*.parquet"))

    return {
        "files": paths,
        "markers": markers,
        "index_columns": list(index.columns),
        "index_rows": int(len(index)),
        "run_params_keys": sorted(json.loads(params_path.read_text())),
        "tracks_files": [
            str(p.relative_to(ds.get_root("tracks"))).replace(run_id, "<run>")
            for p in tracks_parquet
        ],
        "tracks_columns": (
            sorted(pd.read_parquet(tracks_parquet[0]).columns) if tracks_parquet else []
        ),
    }


# --- Lightning Pose --------------------------------------------------------


@pytest.fixture
def litpose_model(tmp_path: Path) -> Path:
    return write_litpose_model(tmp_path / "lp_model")


@pytest.fixture
def fake_litpose(monkeypatch: pytest.MonkeyPatch) -> FakeLitpose:
    return install_fake_litpose(monkeypatch)


def test_litpose_leaves_this_shape(
    ds: Dataset, litpose_model: Path, fake_litpose: FakeLitpose
) -> None:
    import mosaic.tracking.litpose.dataset_runs as litpose_runs

    run_id = litpose_runs.run_litpose(ds, LitposeParams(model_path=str(litpose_model)))
    got = snapshot(ds, "litpose", run_id)

    assert got["files"] == [
        "<run>/.identity_scheme",
        "<run>/run_params.json",
        "<run>/vid1/.mosaic-track.json",
        "<run>/vid1/vid1.predictions.csv",
        "index.csv",
        # index_lock's sidecar: one zero-byte file per index, created on the
        # first locked write and never removed. Pinned rather than filtered out
        # of ``snapshot`` -- what a run leaves on disk is this file's whole
        # subject, and a layout change is either intended and re-pinned in the
        # same commit, or a defect.
        "index.csv.lock",
    ]
    assert got["markers"] == {
        ".mosaic-track.json": {
            "backfilled": False,
            "completed_at": "<masked>",
            "execution_id": "<masked>",
            "params_hash": "<masked>",
            "phase": "track",
            "recorded_output": "_tracking/litpose/<run>/vid1/vid1.predictions.csv",
            "run_id": "<run>",
            "schema_version": 1,
            "source": "media_raw/vid1.mp4",
            "source_uid": "uid-vid1",
        }
    }
    assert got["index_columns"] == [
        "abs_path",
        "run_id",
        "started_at",
        "finished_at",
        "group",
        "sequence",
        "video_abs_path",
        "params_hash",
        "n_ids",
        "consumed_media_composition",
        "media",
        "camera",
        "output_digest",
        "model_id",
        "model_type",
        "csv_path",
    ]
    assert got["index_rows"] == 1
    assert got["run_params_keys"] == ["litpose_overrides", "model"]
    assert got["tracks_files"] == ["<run>/vid1.parquet"]
    # What Lightning Pose actually measured, and nothing else. ANGLE, SPEED and
    # VX/VY used to be here, computed by the converter and indistinguishable in
    # the table from something the tracker had reported; the duplicated
    # `#wcentroid` pair was a verbatim copy of X/Y. Heading is now the `heading`
    # feature's, velocity `speed-angvel`'s, and both record which method ran.
    assert got["tracks_columns"] == [
        "X",
        "Y",
        "frame",
        "group",
        "id",
        "poseP0",
        "poseP1",
        "poseX0",
        "poseX1",
        "poseY0",
        "poseY1",
        "sequence",
        "time",
    ]


# --- SLEAP -----------------------------------------------------------------


@pytest.fixture
def sleap_model(tmp_path: Path) -> Path:
    return write_sleap_model(tmp_path / "sleap_model", head="single_instance")


@pytest.fixture
def fake_sleap(monkeypatch: pytest.MonkeyPatch) -> FakeSleap:
    return install_fake_sleap(monkeypatch)


def test_sleap_leaves_this_shape(
    ds: Dataset, sleap_model: Path, fake_sleap: FakeSleap
) -> None:
    import mosaic.tracking.sleap.dataset_runs as sleap_runs

    run_id = sleap_runs.run_sleap(ds, SleapParams(model_paths=[str(sleap_model)]))
    got = snapshot(ds, "sleap", run_id)

    # The .h5 sits beside the .slp with no marker of its own: it is the ungated,
    # atomically published export, re-run only when missing or when the inference
    # it derives from was recomputed.
    assert got["files"] == [
        "<run>/.identity_scheme",
        "<run>/run_params.json",
        "<run>/vid1/.mosaic-track.json",
        "<run>/vid1/vid1.analysis.h5",
        "<run>/vid1/vid1.predictions.slp",
        "index.csv",
        "index.csv.lock",
    ]
    assert got["markers"] == {
        ".mosaic-track.json": {
            "backfilled": False,
            "completed_at": "<masked>",
            "execution_id": "<masked>",
            "params_hash": "<masked>",
            "phase": "track",
            "recorded_output": "_tracking/sleap/<run>/vid1/vid1.predictions.slp",
            "run_id": "<run>",
            "schema_version": 1,
            "source": "media_raw/vid1.mp4",
            "source_uid": "uid-vid1",
        }
    }
    assert got["index_columns"] == [
        "abs_path",
        "run_id",
        "started_at",
        "finished_at",
        "group",
        "sequence",
        "video_abs_path",
        "params_hash",
        "n_ids",
        "consumed_media_composition",
        "media",
        "camera",
        "output_digest",
        "model_id",
        "model_type",
        "slp_path",
        "analysis_h5_path",
        "n_vectors_unmatched",
        "engine_key",
        "tensorrt_version",
        "gpu_name",
    ]
    assert got["index_rows"] == 1
    assert got["run_params_keys"] == [
        "analysis_range",
        "candidates_method",
        "features",
        "input_scale",
        "max_instances",
        "max_tracks",
        "model",
        "peak_threshold",
        "precision",
        "runtime",
        "scoring_method",
        "sleap_extra_settings",
        "track_matching_method",
        "tracking",
        "tracking_window_size",
        "use_flow",
    ]
    assert got["tracks_files"] == ["<run>/vid1.parquet"]


# --- TREx ------------------------------------------------------------------


@pytest.fixture
def fake_trex(monkeypatch: pytest.MonkeyPatch) -> FakeTrex:
    return install_fake_trex(monkeypatch)


def test_trex_leaves_this_shape(ds: Dataset, fake_trex: FakeTrex) -> None:
    import mosaic.tracking.trex.dataset_runs as trex_runs

    run_id = trex_runs.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    got = snapshot(ds, "trex", run_id)

    # The conversion is no longer in here. It is shared between every run over
    # the same pixels under the same detection settings, so it lives in its own
    # root and this directory holds only what tracking produced -- plus the
    # convert marker, which names where the conversion went and is what pins it
    # against the sweeper.
    assert got["files"] == [
        "<run>/.identity_scheme",
        "<run>/run_params.json",
        "<run>/vid1/.mosaic-convert.json",
        "<run>/vid1/.mosaic-track.json",
        "<run>/vid1/conversion.results",
        "<run>/vid1/data/conversion_fish0.npz",
        "index.csv",
        "index.csv.lock",
    ]
    assert got["markers"] == {
        ".mosaic-convert.json": {
            "backfilled": False,
            "completed_at": "<masked>",
            "execution_id": "<masked>",
            "params_hash": "<masked>",
            "phase": "convert",
            "recorded_output": (
                "_tracking/trex-convert/trex-convert.0.2-a61cd00fa2/uid-vid1/"
                "conversion.pv"
            ),
            "run_id": "<run>",
            "schema_version": 1,
            "source": "media_raw/vid1.mp4",
            "source_uid": "uid-vid1",
        },
        ".mosaic-track.json": {
            "backfilled": False,
            "completed_at": "<masked>",
            "execution_id": "<masked>",
            "params_hash": "<masked>",
            "phase": "track",
            "recorded_output": "_tracking/trex/<run>/vid1/conversion.results",
            "run_id": "<run>",
            "schema_version": 1,
            "source": "media_raw/vid1.mp4",
            "source_uid": "uid-vid1",
        },
    }
    assert got["index_columns"] == [
        "abs_path",
        "run_id",
        "started_at",
        "finished_at",
        "group",
        "sequence",
        "video_abs_path",
        "params_hash",
        "n_ids",
        "consumed_media_composition",
        "media",
        "camera",
        "output_digest",
        "pv_path",
        # What the run consumed, which video_abs_path cannot say for a session
        # of several clips -- it holds the first, as every tracker's does.
        "video_sources",
        "video_uuids",
        "media_composition",
        "n_source_videos",
    ]
    assert got["index_rows"] == 1
    assert got["tracks_files"] == ["<run>/vid1.parquet"]


def test_trex_gates_its_two_phases_on_different_parameter_subsets(
    ds: Dataset, fake_trex: FakeTrex
) -> None:
    """The property a shared driver must not collapse into one hash.

    ``phase_settings`` projects the settings onto what each phase consumes,
    reading the phase each field declares, so retuning a track-only knob reuses
    the conversion. A driver that hashed the whole settings dict per phase would
    agree with itself and mismatch every marker already on disk, re-converting
    every sequence once. Asserted from the markers rather than from the
    projection, because the markers are what a later run compares against.
    """
    import mosaic.tracking.trex.dataset_runs as trex_runs

    run_id = trex_runs.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    seq_dir = trex_runs.trex_run_root(ds, run_id) / "vid1"

    convert = json.loads((seq_dir / ".mosaic-convert.json").read_text())
    track = json.loads((seq_dir / ".mosaic-track.json").read_text())

    assert convert["params_hash"] != ""
    assert track["params_hash"] != ""
    assert convert["params_hash"] != track["params_hash"]


def test_an_extra_trex_column_survives_into_the_tracks_table(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever TREx exports reaches the parquet, including fields mosaic never names.

    TREx's ``output_fields`` decides what its NPZ holds, and mosaic does not set
    it -- so which columns exist is the user's choice, made through
    ``track_extra_settings``. What this pins is that the choice is honoured all
    the way through: the converter flattens every NPZ key rather than a known
    list, ``ensure_track_schema`` accepts unknown columns, and the bridge
    concatenates per-individual frames on the *union* of their columns.

    ``tracklet_id`` is the case this exists for: it is absent from TREx's
    default ``output_fields``, and a user adds it. The converter drops it only
    where the export also carries ``tracklets``, whose exact bounds become
    ``tracklet_start``; this export carries none, so ``tracklet_id`` is the only
    record of which tracklet a frame belongs to, and it must come through.
    """
    import mosaic.tracking.trex.dataset_runs as trex_runs

    _ = install_fake_trex(
        monkeypatch,
        FakeTrex(
            npz_frames=6,
            # The two fields a user adds to output_fields beyond TREx's
            # defaults, and the reason this test exists.
            extra_fields={
                "tracklet_id": np.array([0, 0, 0, 1, 1, 1]),
                "blobid": np.arange(6),
            },
        ),
    )

    run_id = trex_runs.run_trex(ds, TrexParams(detect_type="background_subtraction"))

    table = pd.read_parquet(next(ds.get_root("tracks").rglob("*.parquet")))
    assert "tracklet_id" in table.columns, "an extra TREx field was dropped"
    assert "blobid" in table.columns
    assert sorted(table["tracklet_id"]) == [0, 0, 0, 1, 1, 1]
    assert run_id.startswith("trex.")


# --- a run that publishes nothing must not report success --------------------
#
# A real TREx run tracked a 3.5-hour session to completion -- .pv, .results, four
# per-individual NPZ, all durable -- and published no tracks table at all. Every
# tracker used to answer a conversion failure by printing to stderr and returning
# None, which its caller discarded; the run then reported `finished` and exited 0.
# Under mosaic-queue, which gives the child's stderr to DEVNULL, the message did
# not exist either. These pin the three halves of the answer: the failure is
# recorded on the attempt, the tool output is kept so a re-run can adopt it, and
# losing *every* entry raises rather than reporting a clean success.


def _add_second_entry(dataset: Dataset) -> None:
    """Give the single-entry fixture a second sequence.

    Needed because with one entry, one failure is *all* of them -- which is the
    raise, not the partial. Partial only exists where something else succeeded.
    """
    write_media_index(dataset, ["vid1", "vid2"], uids=_UIDS)


def _unconvertible_npz(path: Path) -> None:
    """An export the converter refuses, in the way the real one did.

    A calibrated file (``cm_per_pixel != 1``) carrying a column no classification
    covers raises ``UnknownTrexUnitsError`` -- the guard against scaling a column
    whose units nobody wrote down. This is the exact shape that lost the real
    session.
    """
    write_trex_npz(
        path,
        n=6,
        cm_per_pixel=0.03,
        columns={"a_field_mosaic_has_never_seen": np.arange(6, dtype=float)},
    )


def _trex_failing_for(monkeypatch: pytest.MonkeyPatch, doomed: set[str]) -> FakeTrex:
    """A fake TREx that tracks everything but exports garbage for *doomed*."""
    import mosaic.tracking.trex.dataset_runs as trex_runs

    fake = FakeTrex()

    def track(pv_path: Path, output_dir: Path, **kwargs: object) -> TRexTrackResult:
        result = fake.track(pv_path, output_dir, **kwargs)
        # Keyed on the working directory rather than on the `.pv`'s name: a
        # conversion is shared between every run over the same pixels, so its
        # file names cannot identify an entry and every slot spells the stem the
        # same way. The working directory is still one per entry.
        if Path(output_dir).name in doomed:
            _unconvertible_npz(result.npz_paths[0])
        return result

    monkeypatch.setattr(trex_runs, "run_trex_convert", fake.convert)
    monkeypatch.setattr(trex_runs, "run_trex_track", track)
    return fake


def _snapshot_for(dataset: Dataset, execution_id: str) -> dict[str, object]:
    from mosaic.core.pipeline.run_log import read_run, run_log_dir

    snap = read_run(run_log_dir(dataset.base_dir), execution_id)
    assert snap is not None, "the attempt wrote no run-log"
    return dict(snap)


def test_a_lost_entry_is_recorded_and_the_others_still_publish(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One entry's conversion fails; the run says so and keeps the rest."""
    import mosaic.tracking.trex.dataset_runs as trex_runs

    _add_second_entry(ds)
    _ = _trex_failing_for(monkeypatch, {"vid1"})

    _ = trex_runs.run_trex(
        ds,
        TrexParams(detect_type="background_subtraction"),
        execution_id="exec-partial",
    )

    snapshot = _snapshot_for(ds, "exec-partial")
    assert snapshot["entries_failed"] == 1
    # Both halves on the record, and the pin for *what* is counted. A failed
    # bridge still writes an index row -- the tool output is durable and
    # adoptable -- so the run's own closing line says "2/2 sequences" while only
    # one tracks table exists. ``entries_written`` must be the published count,
    # so it is attempted-minus-lost and not ``len(rows)``; the two agree on every
    # clean run and differ on exactly this one.
    assert snapshot["entries_written"] == 1
    # Also the pin for *where* it is emitted: in the driver's ``finally``, inside
    # the job context. Once that context exits it has written its terminal event
    # and closed the log, and ``JsonlRunLog._emit`` returns silently on a closed
    # file, so a count written beside the closing ``print`` would vanish here.
    # `finished` in the log on purpose: `partial` is absent from
    # TERMINAL_STATUSES because mosaic-api's sweeper reaps that set, so the
    # word is computed for display and never written as a terminal status.
    assert snapshot["status"] == "finished"

    published = {p.stem for p in ds.get_root("tracks").rglob("*.parquet")}
    assert published == {"vid2"}, "the healthy entry must still be published"


def test_the_lost_entry_keeps_its_row_so_a_rerun_can_adopt_it(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed bridge loses the publication, not the tracking.

    The tool output is real and expensive -- hours of GPU for a long session --
    so its index row is still written. That row is what lets a re-run adopt the
    finished directory and redo only the conversion.
    """
    import mosaic.tracking.trex.dataset_runs as trex_runs

    _add_second_entry(ds)
    _ = _trex_failing_for(monkeypatch, {"vid1"})

    _ = trex_runs.run_trex(
        ds,
        TrexParams(detect_type="background_subtraction"),
        execution_id="exec-keeps-row",
    )

    listed = trex_runs.list_trex_runs(ds)
    assert set(listed["sequence"]) == {"vid1", "vid2"}


def test_the_run_log_names_the_entry_and_the_error(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """stderr is not the record: mosaic-queue sends the child's to DEVNULL."""
    import mosaic.tracking.trex.dataset_runs as trex_runs
    from mosaic.core.pipeline.run_log import run_log_dir

    _add_second_entry(ds)
    _ = _trex_failing_for(monkeypatch, {"vid1"})

    _ = trex_runs.run_trex(
        ds, TrexParams(detect_type="background_subtraction"), execution_id="exec-named"
    )

    log_path = run_log_dir(ds.base_dir) / "exec-named.jsonl"
    events = [json.loads(line) for line in log_path.read_text().splitlines() if line]
    errors = [e for e in events if e.get("ev") == "entry_error"]
    assert len(errors) == 1
    assert errors[0]["key"] == "vid1"
    assert "UnknownTrexUnitsError" in errors[0].get("error", "")


def test_losing_every_entry_raises_instead_of_reporting_success(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The case that actually happened: one systematic converter fault.

    Nine sessions would have tracked for days and published nothing while every
    run reported finished. Raising makes one bug stop the batch at the first
    session instead of the last.
    """
    from mosaic.core.pipeline.run import AllEntriesFailed
    import mosaic.tracking.trex.dataset_runs as trex_runs

    _add_second_entry(ds)
    _ = _trex_failing_for(monkeypatch, {"vid1", "vid2"})

    with pytest.raises(AllEntriesFailed, match="produced no tracks"):
        _ = trex_runs.run_trex(
            ds,
            TrexParams(detect_type="background_subtraction"),
            execution_id="exec-all-lost",
        )


def test_the_tracking_rows_survive_the_all_lost_raise(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Raising must not throw away the expensive half of the work."""
    from mosaic.core.pipeline.run import AllEntriesFailed
    import mosaic.tracking.trex.dataset_runs as trex_runs

    _add_second_entry(ds)
    _ = _trex_failing_for(monkeypatch, {"vid1", "vid2"})

    with pytest.raises(AllEntriesFailed):
        _ = trex_runs.run_trex(
            ds,
            TrexParams(detect_type="background_subtraction"),
            execution_id="exec-rows-survive",
        )

    listed = trex_runs.list_trex_runs(ds)
    assert set(listed["sequence"]) == {"vid1", "vid2"}


def test_not_converting_to_tracks_is_not_a_failure(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Publishing nothing is the *point* when bridging is off.

    No bridge runs, so no bridge can fail -- the all-lost guard cannot fire, and
    needs no special case to avoid firing.
    """
    import mosaic.tracking.trex.dataset_runs as trex_runs

    _add_second_entry(ds)
    _ = _trex_failing_for(monkeypatch, {"vid1", "vid2"})

    _ = trex_runs.run_trex(
        ds,
        TrexParams(detect_type="background_subtraction", convert_to_tracks=False),
        execution_id="exec-no-bridge",
    )

    assert _snapshot_for(ds, "exec-no-bridge")["entries_failed"] == 0


def test_an_entry_with_no_detections_is_a_success_not_a_loss(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``BridgeCounts(0, 0)`` is a video in which the tracker found nobody.

    A legitimate result the marker rules declare reusable, and it must not be
    swept into the failure count by a guard aimed at output that could not be
    read at all. Asserted against the bridge's return value rather than a
    hand-built empty export, because the two are different claims: what this
    pins is that a *successful* publish of zero rows is not a loss.
    """
    import mosaic.tracking.trex.dataset_runs as trex_runs
    from mosaic.tracking.common.bridge import BridgeCounts

    _ = install_fake_trex(monkeypatch)
    monkeypatch.setattr(
        trex_runs,
        "bridge_npz_to_tracks",
        lambda *_args, **_kwargs: BridgeCounts(n_rows=0, n_ids=0),
    )

    _ = trex_runs.run_trex(
        ds, TrexParams(detect_type="background_subtraction"), execution_id="exec-empty"
    )

    assert _snapshot_for(ds, "exec-empty")["entries_failed"] == 0
    # A published table of zero rows is still a published entry: the count is of
    # entries that hold output, not of individuals found in them.
    assert _snapshot_for(ds, "exec-empty")["entries_written"] == 1


def test_a_tracker_records_how_many_entries_it_published(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A clean run over two entries reports both.

    ``len(rows)`` is the tracker's equivalent of a feature's index-append count,
    and until now it reached only the closing ``print`` -- destroyed under the
    queue, which gives the child's stdout and stderr to DEVNULL.
    """
    import mosaic.tracking.trex.dataset_runs as trex_runs

    _add_second_entry(ds)
    _ = install_fake_trex(monkeypatch)

    _ = trex_runs.run_trex(
        ds, TrexParams(detect_type="background_subtraction"), execution_id="exec-two"
    )

    snapshot = _snapshot_for(ds, "exec-two")
    assert snapshot["entries_written"] == 2
    assert snapshot["entries_failed"] == 0


# --- republishing without tracking --------------------------------------------
#
# A converter fix has to reach sessions already tracked, and re-tracking one costs
# hours. A republish rebuilds the tracks table from the export TREx already wrote,
# and must never fall through to running TREx -- a missed phase gate clears the
# very export it reads.


def _trex_that_must_not_run(monkeypatch: pytest.MonkeyPatch) -> None:
    import mosaic.tracking.trex.dataset_runs as trex_runs

    def refuse(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("a republish ran TREx")

    monkeypatch.setattr(trex_runs, "run_trex_convert", refuse)
    monkeypatch.setattr(trex_runs, "run_trex_track", refuse)


def _entry_dir(dataset: Dataset, run_id: str, key: str = "vid1") -> Path:
    import mosaic.tracking.trex.dataset_runs as trex_runs

    return trex_runs.trex_run_root(dataset, run_id) / key


def _add_tracklet_bounds(export: Path) -> None:
    """Rewrite *export* as a current TREx writes it: with ``tracklets``.

    Two tracklets over the fake's four frames, frames 0-1 and 3, around one
    undetected frame.
    """
    from mosaic.core.pipeline._utils import atomic_savez

    arrays = dict(np.load(export))
    arrays["tracklets"] = np.array([[0, 1], [3, 3]], dtype=np.uint32)
    atomic_savez(export, **arrays)


def test_a_republish_rebuilds_the_table_without_running_trex(
    ds: Dataset, fake_trex: FakeTrex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the op, as ``mosaic run --kind trex --republish`` reaches it."""
    import mosaic.tracking.trex.dataset_runs as trex_runs
    from mosaic.core.pipeline.ops import run_op
    from mosaic.core.pipeline.tracks_index import read_tracks_index
    from mosaic.tracking import register_ops

    run_id = trex_runs.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    table_path = next(ds.get_root("tracks").rglob("*.parquet"))
    assert "tracklet_start" not in pd.read_parquet(table_path).columns
    _add_tracklet_bounds(_entry_dir(ds, run_id) / "data" / "conversion_fish0.npz")
    _trex_that_must_not_run(monkeypatch)
    register_ops()

    republished = run_op(
        ds,
        "trex",
        TrexParams(detect_type="background_subtraction"),
        republish=True,
        execution_id="exec-republish",
    )

    assert republished == run_id
    table = pd.read_parquet(table_path)
    assert table["tracklet_start"].tolist() == [0, 0, pd.NA, 3]
    assert len(read_tracks_index(ds)) == 1, "the row is replaced, not added"
    assert len(trex_runs.list_trex_runs(ds)) == 1, "no tracking row is written"
    snapshot = _snapshot_for(ds, "exec-republish")
    assert snapshot["target"] == "trex-republish"
    assert snapshot["entries_written"] == 1
    assert snapshot["entries_failed"] == 0


def test_a_republish_over_a_swept_entry_refuses_and_leaves_nothing(
    ds: Dataset, fake_trex: FakeTrex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No tracking to publish from is a recorded refusal, never a re-track.

    And the directory the claim needed is removed again: left empty, it carries
    no marker, and the sweeper refuses such a directory permanently.
    """
    import shutil

    import mosaic.tracking.trex.dataset_runs as trex_runs
    from mosaic.core.pipeline.run import AllEntriesFailed
    from mosaic.core.pipeline.run_log import run_log_dir

    run_id = trex_runs.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    shutil.rmtree(_entry_dir(ds, run_id))
    _trex_that_must_not_run(monkeypatch)

    with pytest.raises(AllEntriesFailed):
        _ = trex_runs.run_trex(
            ds,
            TrexParams(detect_type="background_subtraction"),
            republish=True,
            execution_id="exec-swept",
        )

    assert not _entry_dir(ds, run_id).exists()
    log_path = run_log_dir(ds.base_dir) / "exec-swept.jsonl"
    events = [json.loads(line) for line in log_path.read_text().splitlines() if line]
    errors = [e for e in events if e.get("ev") == "entry_error"]
    assert "NothingToRepublishError" in errors[0].get("error", "")


def test_a_republish_whose_export_is_gone_refuses(
    ds: Dataset, fake_trex: FakeTrex, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Markers without the NPZ prove tracking finished and nothing is left of it."""
    import shutil

    import mosaic.tracking.trex.dataset_runs as trex_runs
    from mosaic.core.pipeline.run import AllEntriesFailed

    run_id = trex_runs.run_trex(ds, TrexParams(detect_type="background_subtraction"))
    shutil.rmtree(_entry_dir(ds, run_id) / "data")
    _trex_that_must_not_run(monkeypatch)

    with pytest.raises(AllEntriesFailed):
        _ = trex_runs.run_trex(
            ds, TrexParams(detect_type="background_subtraction"), republish=True
        )

    assert (_entry_dir(ds, run_id) / ".mosaic-track.json").exists()


@pytest.mark.parametrize(
    ("params", "overwrite"),
    [
        (TrexParams(detect_type="background_subtraction"), True),
        (
            TrexParams(detect_type="background_subtraction", convert_to_tracks=False),
            False,
        ),
    ],
    ids=["with-overwrite", "without-tracks"],
)
def test_a_republish_refuses_what_contradicts_it(
    ds: Dataset, params: TrexParams, overwrite: bool
) -> None:
    import mosaic.tracking.trex.dataset_runs as trex_runs

    with pytest.raises(ValueError, match="republish"):
        _ = trex_runs.run_trex(ds, params, republish=True, overwrite=overwrite)
