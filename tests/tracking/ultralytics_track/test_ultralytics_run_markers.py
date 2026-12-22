"""End-to-end ``run_ultralytics`` reuse and provenance, without Ultralytics.

The two module-level seams in ``run.py`` are replaced with a recording fake: a
probe reporting what an environment holds, and a track call writing a small,
converter-readable predictions parquet. That exercises the whole run protocol --
content ``run_id``, phase-marker reuse, the bridge, both index writers -- with no
Ultralytics environment, no weights and no GPU, so this file runs in the default
CI environment.

Everything between the two seams is the real thing: the refusals are decided
from the reported probe, the merged tracker table is written as YAML, and each
entry's request is captured, which is what lets the facts the tool would open its
file with be asserted.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from mosaic_media import MediaFacts, probe_media

import mosaic.tracking.ultralytics_track.dataset_runs as dr
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.markers import read_phase_marker
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS
from mosaic.core.pipeline.tracks_index import read_tracks_index, tracks_index_path
from mosaic.tracking.common.tool_input import StoreExportMissingError
from mosaic.tracking.external.runner.ultralytics_protocol import (
    ProbeResponse,
    TrackRequest,
)
from mosaic.tracking.model_refs import ModelReferenceRefusedError
from mosaic.tracking.ops.ultralytics import UltralyticsOp
from mosaic.tracking.ultralytics_track.dataset_runs import (
    ultralytics_index_path,
    ultralytics_run_root,
)
from mosaic.tracking.ultralytics_track.run import (
    TRACK_REQUEST_NAME,
    TRACK_RESPONSE_NAME,
    UltralyticsTrackResult,
)
from mosaic.tracking.ultralytics_track.params import UltralyticsParams

from tests.helpers import (
    FakeUltralytics,
    MediaClip,
    ULTRALYTICS_KEYPOINTS,
    add_transcode_derivative,
    install_fake_ultralytics,
    point_at_a_store,
    register_trained_model,
    scope_over,
    set_tracks_cell,
    stub_media_dataset,
    ultralytics_probe_response,
    write_media_index,
    write_ultralytics_predictions,
)

# Selected by CI's `tracking` job with `-m tracker` rather than by a filename
# list in the workflow, so a new file here is covered the day it lands.
pytestmark = pytest.mark.tracker

# --- fixtures --------------------------------------------------------------


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return stub_media_dataset(tmp_path, ["vid1"])


def _make_model(path: Path, *, weights: bytes = b"weights") -> Path:
    """A YOLO model is one weights file, which is the default artifact shape."""
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(weights)
    return path


@pytest.fixture
def model(tmp_path: Path) -> Path:
    return _make_model(tmp_path / "yolo" / "best.pt")


def _params(model: Path, **stated: object) -> UltralyticsParams:
    """The run's parameters for *model*, with the rest stated by name.

    Validated from a mapping rather than constructed, so a test states one
    parameter without the call having to satisfy every field's type.
    """
    return UltralyticsParams.model_validate({"model_path": str(model), **stated})


@pytest.fixture
def ultralytics(monkeypatch: pytest.MonkeyPatch) -> FakeUltralytics:
    return install_fake_ultralytics(monkeypatch)


def _index(ds: Dataset) -> pd.DataFrame:
    return pd.read_csv(ultralytics_index_path(ds))


# --- a fresh run produces tracks and both index rows ------------------------


def test_a_fresh_run_tracks_and_bridges(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    run_id = dr.run_ultralytics(ds, _params(model))

    assert run_id.startswith("ultralytics.8.4-")
    assert len(ultralytics.tracked) == 1

    work_dir = ultralytics_run_root(ds, run_id) / "vid1"
    assert (work_dir / "vid1.predictions.parquet").exists()
    # The tracker configuration is run-wide, so it sits at the run root.
    assert (ultralytics_run_root(ds, run_id) / "tracker.yaml").exists()
    assert "_tracking/ultralytics" in str(ds.relative_to_root(work_dir))

    tracks = read_tracks_index(ds)
    assert len(tracks) == 1
    row = tracks.iloc[0]
    assert str(row["producer"]) == "ultralytics"
    assert str(row["producer_run_id"]) == run_id
    assert int(row["n_rows"]) == 8  # 4 frames x 2 tracks

    # The facts travel with the request, describing the file the tool opens --
    # here the source itself, so they are the ones the index row measured.
    request = ultralytics.requests[0]
    (source,) = request.sources
    assert Path(source.path) == ds.get_root("media_raw") / "vid1.mp4"
    assert source.media_facts["width"] == 640

    index = _index(ds)
    assert str(index.iloc[0]["tracker"]) == "bytetrack"
    assert str(index.iloc[0]["model_task"]) == "pose"
    assert int(index.iloc[0]["n_keypoints"]) == ULTRALYTICS_KEYPOINTS
    # What the runner reported reading: every frame of the one-hundred-frame
    # clip, of which the predictions hold four.
    assert int(index.iloc[0]["n_frames"]) == 100
    assert str(index.iloc[0]["model_id"]) != ""


# --- reuse ------------------------------------------------------------------


def test_a_completed_run_reuses_the_tracking(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    first = dr.run_ultralytics(ds, _params(model))
    second = dr.run_ultralytics(ds, _params(model))

    assert second == first
    assert len(ultralytics.tracked) == 1  # the marker proves the phase done

    # Everything the phase would have reported is re-derived from disk, so the
    # reuse run does not overwrite a good row with zeros. The frames read come
    # from the runner's response, as they do on the run that tracked.
    index = _index(ds)
    assert len(index) == 1
    assert int(index.iloc[0]["n_ids"]) == 2
    assert int(index.iloc[0]["n_frames"]) == 100
    assert int(index.iloc[0]["n_keypoints"]) == ULTRALYTICS_KEYPOINTS
    assert str(index.iloc[0]["model_task"]) == "pose"


def test_a_rerun_after_a_kill_before_the_tracks_row_records_the_row(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    """A table published before the kill is published again, and its row follows."""
    run_id = dr.run_ultralytics(ds, _params(model))
    tracks_index_path(ds).unlink()
    assert read_tracks_index(ds).empty

    again = dr.run_ultralytics(ds, _params(model))

    assert again == run_id
    assert len(ultralytics.tracked) == 1
    (row,) = read_tracks_index(ds).to_dict("records")
    assert str(row["producer_run_id"]) == run_id
    assert int(row["n_rows"]) == 8


def test_a_reuse_whose_response_is_gone_keeps_the_frames_read(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    """Only the runner's response says how many frames it read.

    Without it the reuse knows nothing, and the row keeps the count the run that
    tracked recorded rather than overwriting it with the zero that means unknown.
    """
    run_id = dr.run_ultralytics(ds, _params(model))
    work_dir = dr.ultralytics_run_root(ds, run_id) / "vid1"
    (work_dir / TRACK_RESPONSE_NAME).unlink()

    _ = dr.run_ultralytics(ds, _params(model))

    assert len(ultralytics.tracked) == 1
    assert int(_index(ds).iloc[0]["n_frames"]) == 100


def _track_ids_of_the_entry(ds: Dataset, run_id: str) -> int:
    """The ``n_ids`` of *run_id*'s latest row for its one entry."""
    rows = _index(ds)
    return int(rows[rows["run_id"] == run_id].iloc[-1]["n_ids"])


def test_a_reuse_without_a_bridge_keeps_the_identities_the_runner_found(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    ultralytics.n_ids = 3
    params = _params(model, convert_to_tracks=False)
    run_id = dr.run_ultralytics(ds, params)
    assert _track_ids_of_the_entry(ds, run_id) == 3

    assert dr.run_ultralytics(ds, params) == run_id

    assert len(ultralytics.tracked) == 1
    assert len(_index(ds)) == 1
    assert _track_ids_of_the_entry(ds, run_id) == 3


def test_an_unbridged_reuse_keeps_the_identities_a_bridged_run_recorded(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    """The flag is not part of the run id, so both runs write the same row."""
    ultralytics.n_ids = 3
    run_id = dr.run_ultralytics(ds, _params(model))

    assert dr.run_ultralytics(ds, _params(model, convert_to_tracks=False)) == run_id

    assert len(ultralytics.tracked) == 1
    assert _track_ids_of_the_entry(ds, run_id) == 3


def test_a_reuse_after_a_failed_bridge_keeps_the_identities_the_runner_found(
    ds: Dataset,
    model: Path,
    ultralytics: FakeUltralytics,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ultralytics.n_ids = 3
    run_id = dr.run_ultralytics(ds, _params(model))

    def failing_bridge(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("the conversion failed")

    monkeypatch.setattr(dr, "bridge_predictions_to_tracks", failing_bridge)
    with pytest.raises(AllEntriesFailed):
        _ = dr.run_ultralytics(ds, _params(model))

    assert len(ultralytics.tracked) == 1
    assert _track_ids_of_the_entry(ds, run_id) == 3


def test_a_reuse_reads_no_table_when_the_runner_response_is_there(
    ds: Dataset,
    model: Path,
    ultralytics: FakeUltralytics,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The identities and the keypoints come from the response and the probe."""
    params = _params(model, convert_to_tracks=False)
    run_id = dr.run_ultralytics(ds, params)

    def no_read(*_args: object, **_kwargs: object) -> pd.DataFrame:
        raise AssertionError("the reuse read the predictions table")

    monkeypatch.setattr(pd, "read_parquet", no_read)
    assert dr.run_ultralytics(ds, params) == run_id

    index = _index(ds)
    assert int(index.iloc[0]["n_ids"]) == 2
    assert int(index.iloc[0]["n_keypoints"]) == ULTRALYTICS_KEYPOINTS


def test_a_reuse_without_the_response_counts_the_distinct_track_ids(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    ultralytics.n_ids = 3
    params = _params(model, convert_to_tracks=False)
    run_id = dr.run_ultralytics(ds, params)
    (ultralytics_run_root(ds, run_id) / "vid1" / TRACK_RESPONSE_NAME).unlink()
    # The row records another count than the table holds, so the count is the table's.
    rows = _index(ds)
    rows["n_ids"] = 9
    rows.to_csv(ultralytics_index_path(ds), index=False)

    _ = dr.run_ultralytics(ds, params)

    assert len(ultralytics.tracked) == 1
    assert _track_ids_of_the_entry(ds, run_id) == 3


def test_a_reuse_of_a_table_without_rows_records_no_identities(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    ultralytics.n_ids = 3
    params = _params(model, convert_to_tracks=False)
    run_id = dr.run_ultralytics(ds, params)
    work_dir = ultralytics_run_root(ds, run_id) / "vid1"
    (work_dir / TRACK_RESPONSE_NAME).unlink()
    predictions = work_dir / "vid1.predictions.parquet"
    pd.read_parquet(predictions).iloc[:0].to_parquet(predictions, index=False)

    _ = dr.run_ultralytics(ds, params)

    assert len(ultralytics.tracked) == 1  # the empty table stays reusable
    assert _track_ids_of_the_entry(ds, run_id) == 0


def test_a_reuse_that_can_read_neither_response_nor_table_keeps_the_recorded_count(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    ultralytics.n_ids = 3
    params = _params(model, convert_to_tracks=False)
    run_id = dr.run_ultralytics(ds, params)
    work_dir = ultralytics_run_root(ds, run_id) / "vid1"
    (work_dir / TRACK_RESPONSE_NAME).unlink()
    _ = (work_dir / "vid1.predictions.parquet").write_bytes(b"not a parquet file")

    _ = dr.run_ultralytics(ds, params)

    assert len(ultralytics.tracked) == 1
    assert _track_ids_of_the_entry(ds, run_id) == 3


def test_a_reuse_keeps_the_frames_read_of_its_own_run_and_entry(
    ds: Dataset, tmp_path: Path, ultralytics: FakeUltralytics
) -> None:
    """Each entry of the reused run keeps its own count, not another's.

    Two entries of different lengths, and another run over both that read
    another number of frames, whose rows the index holds after the first run's.
    """
    write_media_index(ds, ["vid1", MediaClip(sequence="vid2", frame_count=50)])
    first = _make_model(tmp_path / "a" / "best.pt", weights=b"weights-A")
    other = _make_model(tmp_path / "b" / "best.pt", weights=b"weights-B")
    run_id = dr.run_ultralytics(ds, _params(first))
    ultralytics.frames_read = 7
    other_run_id = dr.run_ultralytics(ds, _params(other))
    for sequence in ("vid1", "vid2"):
        work_dir = dr.ultralytics_run_root(ds, run_id) / sequence
        (work_dir / TRACK_RESPONSE_NAME).unlink()

    _ = dr.run_ultralytics(ds, _params(first))

    assert len(ultralytics.tracked) == 4
    assert _frames_read_by_entry(ds, run_id) == {"vid1": 100, "vid2": 50}
    assert _frames_read_by_entry(ds, other_run_id) == {"vid1": 7, "vid2": 7}


def _frames_read_by_entry(ds: Dataset, run_id: str) -> dict[str, int]:
    """The ``n_frames`` of *run_id*'s latest row for each entry."""
    rows = _index(ds)
    latest = rows[rows["run_id"] == run_id].groupby("sequence").last()
    return {str(sequence): int(n) for sequence, n in latest["n_frames"].items()}


def test_overwrite_forces_a_recompute(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    _ = dr.run_ultralytics(ds, _params(model))
    _ = dr.run_ultralytics(ds, _params(model), overwrite=True)
    assert len(ultralytics.tracked) == 2


# --- what makes a different run --------------------------------------------


def test_different_weights_are_a_different_run(
    ds: Dataset, tmp_path: Path, ultralytics: FakeUltralytics
) -> None:
    a = _make_model(tmp_path / "a" / "best.pt", weights=b"weights-A")
    b = _make_model(tmp_path / "b" / "best.pt", weights=b"weights-B")
    assert dr.run_ultralytics(ds, _params(a)) != dr.run_ultralytics(ds, _params(b))


def test_a_different_backend_is_a_different_run(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    assert dr.run_ultralytics(
        ds, _params(model, tracker="bytetrack")
    ) != dr.run_ultralytics(ds, _params(model, tracker="ocsort"))


def test_an_override_restating_a_default_is_the_same_run(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    """The payoff of declaring the defaults rather than reading them."""
    plain = dr.run_ultralytics(ds, _params(model, tracker="bytetrack"))
    restated = dr.run_ultralytics(
        ds,
        _params(model, tracker="bytetrack", tracker_overrides={"track_buffer": 30}),
    )
    assert restated == plain


def test_a_changed_override_is_a_different_run(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    plain = dr.run_ultralytics(ds, _params(model, tracker="bytetrack"))
    tuned = dr.run_ultralytics(
        ds,
        _params(model, tracker="bytetrack", tracker_overrides={"track_buffer": 90}),
    )
    assert tuned != plain


def test_execution_knobs_do_not_move_the_run(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    """Where and how it ran must not name what it produced."""
    base = dr.run_ultralytics(ds, _params(model))
    for stated in (
        {"device": "cpu"},
        {"precision": "fp16"},
        {"batch_size": 1},
        {"prefetch": False},
    ):
        assert dr.run_ultralytics(ds, _params(model, **stated)) == base


# --- a killed run leaves nothing trusted ------------------------------------


def test_an_interrupted_track_is_not_trusted(
    ds: Dataset, model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def steady_probe(_model_path: Path | str, **_kwargs: object) -> ProbeResponse:
        return ultralytics_probe_response()

    monkeypatch.setattr(dr, "probe_ultralytics", steady_probe)

    def dying_track(
        request: TrackRequest, *, work_dir: Path, **_kwargs: object
    ) -> UltralyticsTrackResult:
        # A partial file, as a killed runner would leave behind.
        write_ultralytics_predictions(Path(request.output_parquet), n_frames=1, n_ids=1)
        raise RuntimeError("killed mid-video")

    monkeypatch.setattr(dr, "run_ultralytics_tool", dying_track)
    with pytest.raises(RuntimeError):
        _ = dr.run_ultralytics(ds, _params(model))

    root = ds.get_root("ultralytics")
    for parquet in root.rglob("*.predictions.parquet"):
        assert read_phase_marker(parquet.parent, "track") is None
    assert len(read_tracks_index(ds)) == 0

    # A working run then does the work: the partial file is not reused.
    fake = FakeUltralytics()
    monkeypatch.setattr(dr, "run_ultralytics_tool", fake.track)
    _ = dr.run_ultralytics(ds, _params(model))
    assert len(fake.tracked) == 1
    assert len(read_tracks_index(ds)) == 1


# --- the video, by content rather than by location --------------------------


def test_a_video_replaced_in_place_forces_a_recompute(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    write_media_index(ds, ["vid1"], uids={"vid1": "uid-aaa"})
    first = dr.run_ultralytics(ds, _params(model))
    write_media_index(ds, ["vid1"], uids={"vid1": "uid-bbb"})
    second = dr.run_ultralytics(ds, _params(model))

    assert second == first  # the recipe did not change
    assert len(ultralytics.tracked) == 2  # but the bytes did


def test_the_same_video_under_a_new_name_is_not_a_recompute(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    write_media_index(ds, ["vid1"], uids={"vid1": "uid-aaa"})
    _ = dr.run_ultralytics(ds, _params(model))
    write_media_index(
        ds, ["vid1"], filenames={"vid1": "renamed.mp4"}, uids={"vid1": "uid-aaa"}
    )
    _ = dr.run_ultralytics(ds, _params(model))
    assert len(ultralytics.tracked) == 1


# --- one entry, one process, one working directory --------------------------


def test_every_entry_is_tracked_once_into_its_own_directory(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    """Ordering and addressing, which is what a fake can prove.

    Each entry is tracked exactly once, in scope order, into the working
    directory it was claimed under. Track identity restarting per entry needs no
    assertion here and no reset call: the runner tracks one video per process, so
    the counter every backend numbers from starts at zero by construction.
    """
    write_media_index(ds, ["vid1", "vid2"])
    run_id = dr.run_ultralytics(ds, _params(model))

    run_root = ultralytics_run_root(ds, run_id)
    assert ultralytics.work_dirs == [run_root / "vid1", run_root / "vid2"]
    assert [Path(request.output_parquet) for request in ultralytics.requests] == [
        run_root / "vid1" / "vid1.predictions.parquet",
        run_root / "vid2" / "vid2.predictions.parquet",
    ]
    assert [kind for _name, kind in ultralytics.events] == ["probe", "track", "track"]
    assert len(read_tracks_index(ds)) == 2


def test_an_empty_scope_still_returns_the_run_it_minted(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    """And spawns no tracking process -- a matched-nothing run tracks nothing.

    It does probe. The probe is what validates the weights and the backend, and
    that has to happen before the run is named, whatever the scope turns out to
    hold.
    """
    run_id = dr.run_ultralytics(ds, _params(model), scope_over(("", "absent")))
    assert run_id.startswith("ultralytics.8.4-")
    assert ultralytics.tracked == []
    assert [kind for _name, kind in ultralytics.events] == ["probe"]


def test_a_point_model_is_refused_before_anything_runs(
    ds: Dataset, ultralytics: FakeUltralytics
) -> None:
    """A ``train-points`` model is a POLO point model, and its run id says so.

    Registered, so it would resolve. Refused from the reference alone anyway,
    before the probe loads the weights and before a run root or a tracks variant
    names a run that cannot happen. The planner refuses it in the same words.
    """
    run_id = "train-points.0.2-abcdef0123"
    weights = _make_model(
        ds.get_root("models") / "train-points" / run_id / "weights" / "best.pt"
    )
    register_trained_model(ds, "train-points", run_id, weights)
    params = UltralyticsParams.model_validate({"model_path": run_id})

    with pytest.raises(ModelReferenceRefusedError) as caught:
        _ = dr.run_ultralytics(ds, params)
    with pytest.raises(ModelReferenceRefusedError) as planned:
        _ = UltralyticsOp().plan_identity(ds, params, ds.resolve_scope(None))

    assert str(planned.value) == str(caught.value)
    assert caught.value.accepted_kinds == ("train-pose",)
    assert ultralytics.events == []
    assert list(ds.base_dir.rglob("ultralytics.*")) == []


def test_a_re_run_clears_the_previous_attempts_request_and_response(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    """The two JSON names are spelled twice, and this is what ties them.

    ``core`` cannot import ``tracking``, so the phase's clear globs in
    ``TRACKING_ROOTS`` restate the strings ``run.py`` declares. Rename one side
    and nothing else notices: the glob stops matching, and a re-run runs beside
    the previous attempt's request rather than replacing it.
    """
    globs = TRACKING_ROOTS["ultralytics"].clear_globs("track")
    assert TRACK_REQUEST_NAME in globs
    assert TRACK_RESPONSE_NAME in globs

    write_media_index(ds, ["vid1"], uids={"vid1": "uid-aaa"})
    run_id = dr.run_ultralytics(ds, _params(model))
    work_dir = ultralytics_run_root(ds, run_id) / "vid1"
    stale = [work_dir / TRACK_REQUEST_NAME, work_dir / TRACK_RESPONSE_NAME]
    for path in stale:
        _ = path.write_text("{}")

    # Replaced bytes under the same path, which is what invalidates the marker
    # and sends the entry back through the phase.
    write_media_index(ds, ["vid1"], uids={"vid1": "uid-bbb"})
    _ = dr.run_ultralytics(ds, _params(model))

    # The re-run's runner writes a response of its own, as the real one does.
    left = [path for path in stale if path.exists() and path.read_text() == "{}"]
    assert left == []


# --- what path the tool is given, and what facts describe it ----------------


def test_a_store_with_no_export_refuses_and_names_the_command(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    """A store whose chunks are not video is read through its export, or refused."""
    _ = point_at_a_store(ds, "vid1", ds.get_root("media_raw") / "vid1.store")

    with pytest.raises(StoreExportMissingError, match="export-store"):
        _ = dr.run_ultralytics(ds, _params(model))
    assert ultralytics.tracked == []


def test_the_facts_describe_the_file_the_tool_will_open(
    ds: Dataset,
    model: Path,
    ultralytics: FakeUltralytics,
    write_cfr_mp4: Callable[..., None],
) -> None:
    """An export is a different file from the one the index measured.

    A store whose chunks are not video is read through its export, so passing the
    row's facts across would describe the store. The indexed row says 640x480;
    the export here is 64x48, which is what tells the two apart.
    """
    _ = point_at_a_store(ds, "vid1", ds.get_root("media_raw") / "vid1.store")

    def encode(_store: Path, destination: Path) -> MediaFacts:
        write_cfr_mp4(destination, frames=6, size=(64, 48))
        return probe_media(destination)

    export = add_transcode_derivative(ds, "vid1", target="analysis", encode=encode)

    _ = dr.run_ultralytics(ds, _params(model))

    (source,) = ultralytics.requests[0].sources
    assert Path(source.path) == export
    assert source.media_facts["width"] == 64
    assert source.media_facts["height"] == 48


# --- a republish rebuilds the table and starts no tracking -------------------


def test_a_republish_starts_no_tracking_and_keeps_the_observed_version(
    ds: Dataset,
    model: Path,
    ultralytics: FakeUltralytics,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The probe loads the weights and records the version it saw, so it is skipped.

    A rewrite of the variant record replaces what was observed. A republish on a
    machine whose Ultralytics differs must not claim that release made the table.
    """
    from mosaic.core.pipeline.tracks_identity import read_tracks_variant

    run_id = dr.run_ultralytics(ds, _params(model))
    tracks_root = ds.get_root("tracks")
    before = read_tracks_variant(tracks_root, run_id)
    assert before is not None
    assert before.observed["ultralytics_version"] == "8.4.63"
    tracked_before = len(ultralytics.tracked)

    def refuse(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("a republish started tracking")

    monkeypatch.setattr(dr, "probe_ultralytics", refuse)
    monkeypatch.setattr(dr, "run_ultralytics_tool", refuse)

    assert dr.run_ultralytics(ds, _params(model), republish=True) == run_id

    after = read_tracks_variant(tracks_root, run_id)
    assert after is not None
    assert after.observed == before.observed
    assert len(ultralytics.tracked) == tracked_before
    assert len(_index(ds)) == 1, "a republish writes no tracker row"


def test_a_republish_records_the_frames_the_runner_read(
    ds: Dataset, model: Path, ultralytics: FakeUltralytics
) -> None:
    """The runner's response beside the predictions gives the count, as on a reuse."""
    _ = dr.run_ultralytics(ds, _params(model))
    set_tracks_cell(ds, "frames_read", "")

    _ = dr.run_ultralytics(ds, _params(model), republish=True)

    row = read_tracks_index(ds).iloc[0]
    assert int(row["frames_read"]) == 100
