"""The ``extract-frames`` op under the job contract, with the frame decode faked.

Its run-log lifecycle, its run id and the knobs kept out of it, reuse of a
finished run, cancel, the report of a camera whose extraction failed, and the
excluded frames that each camera receives.
"""

from __future__ import annotations

import inspect
import json
import multiprocessing
import shutil
import sys
import threading
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pytest
from mosaic_media import MediaFacts
from typer.testing import CliRunner

import mosaic.tracking.frame_extraction.dataset_runs as dataset_runs
from mosaic.cli import app
from mosaic.core.helpers import entry_camera_path
from mosaic.core.pipeline.cancel import cancel_attempt
from mosaic.core.pipeline.expected_entries import read_expected_entries
from mosaic.core.pipeline.index_commit import index_from_root
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.inventory import FrameRunRef
from mosaic.core.pipeline.inventory.cache import InventoryCache
from mosaic.core.pipeline.job import CancelToken, Cancelled
from mosaic.core.pipeline.ops import ScopeRefused, run_op
from mosaic.core.pipeline.markers import InflightMarker
from mosaic.core.pipeline.rows_file import Append, Finish
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.run_log import (
    read_run_progress,
    read_runs,
    run_log_dir,
    run_log_path,
)
from mosaic.core.dataset import Dataset
from mosaic.core.entry import make_entry_key
from mosaic.core.manifest import DatasetLink
from mosaic.core.scope import Scope
from mosaic.runlog import (
    TERMINAL_STATUSES,
    DroppedEntry,
    batch_commit_state,
    commit_execution_id,
    read_entry_errors,
    read_run,
)
from mosaic.tracking.frame_extraction.dataset_runs import (
    ExtractFramesParams,
    ListedFramesRefused,
    entry_frames_from_mapping,
    extract_frames,
    frames_run_id,
    get_frame_manifests,
    get_frame_paths,
)
from mosaic.tracking.frame_extraction.frame_runs import (
    FramesIndexRow,
    frame_rows,
    frame_run_file,
    frames_index,
    frames_index_path,
    frames_run_root,
    linked_frames_row_files,
)
from mosaic.tracking.frame_extraction.sampling import Exclusion
from mosaic.tracking.inventory import register_inventory_contributors

from tests.helpers import (
    CHILD_TIMEOUT_SECONDS,
    Killed,
    MediaClip,
    add_transcode_derivative,
    clip_facts,
    commit,
    declared_entries,
    declared_families,
    declared_pairs,
    end_as_killed,
    ended_entries_of,
    ended_held,
    enter_attempt_mode,
    execution_id,
    expect_entries,
    expected_record_path,
    extract_entry_camera,
    holder_on_disk,
    in_a_batch,
    logged_events,
    renewed_while_silent,
    make_dataset,
    recorded_mutations,
    rowed_entries,
    run_child_to_files,
    stub_media_dataset,
    taken_by_another_process,
    terminal_of,
    tree_snapshot,
    write_h264_mp4,
    write_media_index,
)


# --- run_id determinism ----------------------------------------------------


def test_hash_exclude_does_not_change_run_id():
    from mosaic.core.pipeline._utils import hash_params

    a = ExtractFramesParams(
        n_frames=10,
        method="uniform",
        parallel_workers=1,
        parallel_mode="thread",
    )
    b = ExtractFramesParams(
        n_frames=10,
        method="uniform",
        parallel_workers=8,
        parallel_mode="process",
    )
    assert hash_params(a.identity_dump()) == hash_params(b.identity_dump())
    # a real param DOES change it
    c = ExtractFramesParams(n_frames=11, method="uniform")
    assert hash_params(c.identity_dump()) != hash_params(a.identity_dump())


def test_the_fields_that_name_a_run_are_identity_terms_and_throughput_knobs_are_not():
    from mosaic.core.params import HashExclude, IdentityTerm

    def marked(marker: type) -> set[str]:
        return {
            name
            for name, info in ExtractFramesParams.model_fields.items()
            if any(isinstance(entry, marker) for entry in info.metadata)
        }

    assert marked(IdentityTerm) == {"revision", "frames", "exclude", "exclude_spacing"}
    assert marked(HashExclude) == {"parallel_workers", "parallel_mode"}


# --- extract-frames op (mocked decode) -------------------------------------


def _install_fake_extract(monkeypatch):
    """Fake the low-level frame extractor: write a PNG + run_info.json."""
    import mosaic.tracking.frame_extraction.dataset_runs as dr

    class _Res:
        def __init__(self, n):
            self.n_extracted = n
            self.n_requested = n

    def fake(video_path, n_frames, method, output_dir, run_id, **kw):
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "frame_0.png").write_bytes(b"x")
        (out / "run_info.json").write_text(
            json.dumps({"output_dir": str(out), "video_path": str(video_path)})
        )
        listed = kw.get("frame_indices")
        return _Res(len(listed) if listed is not None else n_frames)

    monkeypatch.setattr(dr, "_extract_frames", fake)
    return dr


def test_extract_frames_lifecycle(tmp_path, monkeypatch):
    ds = stub_media_dataset(tmp_path, ["vid1", "vid2"])
    _install_fake_extract(monkeypatch)

    from mosaic.tracking import extract_frames

    run_id = extract_frames(ds, ExtractFramesParams(n_frames=3, method="uniform"))
    assert run_id.startswith("uniform-")

    runs = read_runs(run_log_dir(ds.base_dir), kind="extract-frames")
    assert len(runs) == 1 and runs[0]["status"] == "finished"
    assert runs[0]["run_id"] == run_id
    assert int(runs[0]["progress_total"]) == 2

    # FramesIndexRow per sequence
    from mosaic.tracking.frame_extraction.frame_runs import (
        frames_index,
        frames_index_path,
    )

    idx = frames_index(frames_index_path(ds, "uniform"))
    df = idx.read(run_id=run_id)
    assert set(df["sequence"]) == {"vid1", "vid2"}

    # per-entry progress recorded
    prog = read_run_progress(run_log_dir(ds.base_dir), runs[0]["execution_id"])
    assert len([p for p in prog if p["step_type"] == "entry"]) == 2

    # cache hit: same params -> same run_id, new attempt
    run_id2 = extract_frames(ds, ExtractFramesParams(n_frames=3, method="uniform"))
    assert run_id2 == run_id
    assert len(read_runs(run_log_dir(ds.base_dir), kind="extract-frames")) == 2


def test_extract_frames_list_lifecycle(tmp_path, monkeypatch):
    """A list run is named by its frames, covers the listed entries, and reuses."""
    ds = stub_media_dataset(tmp_path, ["vid1", "vid2"])
    _install_fake_extract(monkeypatch)

    from mosaic.tracking import extract_frames
    from mosaic.tracking.frame_extraction.frame_runs import (
        frames_index,
        frames_index_path,
    )

    run_id = extract_frames(
        ds,
        ExtractFramesParams(
            method="list", frames=entry_frames_from_mapping({("", "vid1"): [3, 1, 3]})
        ),
    )
    assert run_id.startswith("list-")

    runs = read_runs(run_log_dir(ds.base_dir), kind="extract-frames")
    assert len(runs) == 1 and runs[0]["status"] == "finished"
    assert int(runs[0]["progress_total"]) == 1

    df = frames_index(frames_index_path(ds, "list")).read(run_id=run_id)
    assert list(df["sequence"]) == ["vid1"]
    assert list(df["n_frames_requested"]) == [2]

    # The same frames, listed another way: the same run, a new attempt.
    assert (
        extract_frames(
            ds,
            ExtractFramesParams(
                method="list", frames=entry_frames_from_mapping({("", "vid1"): [1, 3]})
            ),
        )
        == run_id
    )
    assert len(read_runs(run_log_dir(ds.base_dir), kind="extract-frames")) == 2


def test_extract_frames_refuses_a_scope_that_names_a_camera(tmp_path: Path) -> None:
    """It writes every camera of an entry, so one camera cannot be asked for."""
    ds = _rig_dataset(tmp_path / "rig")

    with pytest.raises(ScopeRefused, match="does not read the camera of a scope"):
        _ = run_op(
            ds,
            "extract-frames",
            ExtractFramesParams(n_frames=3, method="uniform"),
            scope=Scope(entries=[("", "rig", "left")]),
        )

    assert read_runs(run_log_dir(ds.base_dir), kind="extract-frames") == []


def test_extract_frames_takes_the_params_model_and_no_field_of_it() -> None:
    """A field added to the model reaches the front door without a signature edit."""
    from mosaic.tracking.frame_extraction import (
        ExtractFramesParams as exported_params,
    )

    signature = inspect.signature(extract_frames)
    parameters = list(signature.parameters.values())

    assert exported_params is ExtractFramesParams
    assert [p.name for p in parameters[:3]] == ["ds", "params", "scope"]
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters[3:]), (
        "only the attempt's own arguments follow scope"
    )
    assert not {p.name for p in parameters} & set(ExtractFramesParams.model_fields)


def test_extract_frames_cancel(tmp_path, monkeypatch):
    ds = stub_media_dataset(tmp_path, ["a", "b", "c"])
    from mosaic.tracking import extract_frames

    token = CancelToken()
    writer = _FailingExtractor(failing=())

    calls = {"n": 0}

    def fake_cancelling(
        *, video_path: Path, n_frames: int | None, output_dir: Path, **_: object
    ) -> _Written:
        calls["n"] += 1
        if calls["n"] == 1:
            token.cancel()  # request cancel after the first sequence
        return writer(video_path=video_path, n_frames=n_frames, output_dir=output_dir)

    monkeypatch.setattr(dataset_runs, "_extract_frames", fake_cancelling)

    with pytest.raises(Cancelled):
        extract_frames(
            ds,
            ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=1),
            cancel_token=token,
        )

    runs = read_runs(run_log_dir(ds.base_dir), kind="extract-frames")
    assert len(runs) == 1 and runs[0]["status"] == "cancelled"


# --- a camera whose extraction failed ----------------------------------------


@dataclass(frozen=True, slots=True)
class _Written:
    """The counts the extractor returns for one camera."""

    n_extracted: int
    n_requested: int


@dataclass(frozen=True, slots=True)
class _FailingExtractor:
    """Writes one placeholder frame per camera, and raises for the *failing* files.

    A file is named by its stem. Failing by name keeps the outcome independent of
    the order the workers finish in. With *partway*, a failing file writes its
    frame before it raises.
    """

    failing: Collection[str]
    partway: bool = False

    def __call__(
        self,
        *,
        video_path: Path,
        n_frames: int | None,
        output_dir: Path,
        **_settings: object,
    ) -> _Written:
        fails = video_path.stem in self.failing
        if self.partway or not fails:
            output_dir.mkdir(parents=True, exist_ok=True)
            _ = (output_dir / "frame_0.png").write_bytes(b"x")
        if fails:
            message = f"cannot decode {video_path.name}"
            raise OSError(message)
        count = n_frames or 0
        return _Written(n_extracted=count, n_requested=count)


def _fail_extracting(
    monkeypatch: pytest.MonkeyPatch, *failing: str, partway: bool = False
) -> None:
    """Fake the frame decode so that the files with the stems *failing* raise.

    With *partway*, each failing file writes a frame before it raises.
    """
    extractor = _FailingExtractor(failing, partway=partway)
    monkeypatch.setattr(dataset_runs, "_extract_frames", extractor)


def _rig_dataset(base: Path) -> Dataset:
    """Return a dataset of a two-camera entry ``rig`` and a one-camera entry ``solo``.

    Each camera's file is ``<sequence>_<camera>.mp4``, and ``solo.mp4`` for the
    camera of ``solo``.
    """
    dataset = make_dataset(base)
    write_media_index(
        dataset,
        [
            MediaClip(sequence="rig", camera="left", filename="rig_left.mp4"),
            MediaClip(sequence="rig", camera="right", filename="rig_right.mp4"),
            MediaClip(sequence="solo", filename="solo.mp4"),
        ],
    )
    return dataset


def _indexed_cameras(dataset: Dataset, run_id: str) -> list[tuple[str, str]]:
    """Return the (sequence, camera) of every frames-index row of *run_id*, sorted."""
    table = frames_index(frames_index_path(dataset, "uniform")).read(run_id=run_id)
    return sorted(zip(table["sequence"].astype(str), table["camera"].astype(str)))


@pytest.mark.parametrize("parallel_workers", [1, 2], ids=["inline", "parallel"])
def test_a_failed_camera_loses_its_entry_and_keeps_the_other_cameras_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parallel_workers: int
) -> None:
    dataset = _rig_dataset(tmp_path)
    _fail_extracting(monkeypatch, "rig_right")

    run_id = extract_frames(
        dataset,
        ExtractFramesParams(
            n_frames=2, method="uniform", parallel_workers=parallel_workers
        ),
        execution_id="RIGRIGHT",
    )

    snapshot = read_run(run_log_dir(dataset.base_dir), "RIGRIGHT")
    assert snapshot is not None
    assert snapshot["status"] == "finished"
    assert snapshot["entries_failed"] == 1
    assert snapshot["entries_written"] == 1
    errors = read_entry_errors(run_log_dir(dataset.base_dir), "RIGRIGHT")["items"]
    assert [error["key"] for error in errors] == ["rig"]
    assert errors[0]["error_type"] == "FrameExtractionFailed"
    assert "rig/right" in errors[0]["message"]
    assert "OSError: cannot decode rig_right.mp4" in errors[0]["message"]
    assert "rig/left" not in errors[0]["message"]
    # The run-log record is captured inside an except block, with a traceback.
    assert "Traceback" in json.loads(errors[0]["error_json"])["traceback"]
    # Rig's other camera is indexed, and so is solo.
    assert _indexed_cameras(dataset, run_id) == [("rig", "left"), ("solo", "")]


def test_an_entry_is_recorded_once_naming_every_failed_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _rig_dataset(tmp_path)
    _fail_extracting(monkeypatch, "rig_left", "rig_right")

    run_id = extract_frames(
        dataset,
        ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=2),
        execution_id="RIG",
    )

    errors = read_entry_errors(run_log_dir(dataset.base_dir), "RIG")["items"]
    assert [error["key"] for error in errors] == ["rig"]
    message = errors[0]["message"]
    assert "rig/left" in message and "rig_left.mp4" in message
    assert "rig/right" in message and "rig_right.mp4" in message
    snapshot = read_run(run_log_dir(dataset.base_dir), "RIG")
    assert snapshot is not None
    assert (snapshot["entries_failed"], snapshot["entries_written"]) == (1, 1)
    assert _indexed_cameras(dataset, run_id) == [("solo", "")]


def test_a_clean_run_records_every_entry_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _rig_dataset(tmp_path)
    _fail_extracting(monkeypatch)

    _ = extract_frames(
        dataset,
        ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=1),
        execution_id="CLEAN",
    )

    snapshot = read_run(run_log_dir(dataset.base_dir), "CLEAN")
    assert snapshot is not None
    assert (snapshot["entries_failed"], snapshot["entries_written"]) == (0, 2)


def test_an_existing_frame_directory_is_skipped_and_not_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A camera whose directory exists is neither attempted nor lost."""
    dataset = _rig_dataset(tmp_path)
    _fail_extracting(monkeypatch, "solo")
    run_id = extract_frames(
        dataset,
        ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=1),
        execution_id="FIRST",
    )

    # Again with the decode repaired: rig's cameras exist and are skipped.
    _fail_extracting(monkeypatch)
    again = extract_frames(
        dataset,
        ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=1),
        execution_id="SECOND",
    )

    assert again == run_id
    snapshot = read_run(run_log_dir(dataset.base_dir), "SECOND")
    assert snapshot is not None
    assert snapshot["status"] == "finished"
    assert (snapshot["entries_failed"], snapshot["entries_written"]) == (0, 1)
    assert read_entry_errors(run_log_dir(dataset.base_dir), "SECOND")["total"] == 0
    # Every camera is skipped now. The run finishes with zero entries written.
    _ = extract_frames(
        dataset,
        ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=1),
        execution_id="THIRD",
    )
    snapshot = read_run(run_log_dir(dataset.base_dir), "THIRD")
    assert snapshot is not None
    assert snapshot["status"] == "finished"
    assert (snapshot["entries_failed"], snapshot["entries_written"]) == (0, 0)


def test_a_camera_that_failed_partway_is_extracted_on_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed camera leaves no directory, so the next run attempts it again."""
    dataset = _rig_dataset(tmp_path)
    _fail_extracting(monkeypatch, "rig_right", partway=True)
    run_id = extract_frames(
        dataset, ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=1)
    )

    run_root = frames_run_root(dataset, "uniform", run_id)
    assert not entry_camera_path(run_root, "", "rig", "right").exists()
    assert entry_camera_path(run_root, "", "rig", "left").is_dir()

    _fail_extracting(monkeypatch)
    _ = extract_frames(
        dataset,
        ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=1),
        execution_id="RETRY",
    )

    snapshot = read_run(run_log_dir(dataset.base_dir), "RETRY")
    assert snapshot is not None
    assert (snapshot["entries_failed"], snapshot["entries_written"]) == (0, 1)
    assert _indexed_cameras(dataset, run_id) == [
        ("rig", "left"),
        ("rig", "right"),
        ("solo", ""),
    ]


@pytest.mark.parametrize(
    "failing",
    [("rig_right", "solo"), ("rig_left", "rig_right", "solo")],
    ids=["a-camera-of-each", "every-camera"],
)
def test_losing_every_attempted_entry_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: Sequence[str]
) -> None:
    dataset = _rig_dataset(tmp_path)
    _fail_extracting(monkeypatch, *failing)

    with pytest.raises(AllEntriesFailed, match="2 attempted entries"):
        _ = extract_frames(
            dataset,
            ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=1),
            execution_id="ALL",
        )

    snapshot = read_run(run_log_dir(dataset.base_dir), "ALL")
    assert snapshot is not None
    assert snapshot["status"] == "failed"
    assert snapshot["entries_failed"] == 2
    assert snapshot["entries_written"] == 0
    errors = read_entry_errors(run_log_dir(dataset.base_dir), "ALL")["items"]
    assert sorted(error["key"] for error in errors) == ["rig", "solo"]


def test_an_entry_lost_after_a_skip_still_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A skipped entry is not attempted. A run that loses every other entry fails."""
    dataset = _rig_dataset(tmp_path)
    _fail_extracting(monkeypatch, "solo")
    _ = extract_frames(
        dataset, ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=1)
    )

    with pytest.raises(AllEntriesFailed, match="1 attempted entries"):
        _ = extract_frames(
            dataset,
            ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=1),
        )


def test_the_cli_reports_a_run_that_lost_an_entry_as_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _rig_dataset(tmp_path)
    _fail_extracting(monkeypatch, "solo")
    params = {"n_frames": 2, "method": "uniform", "parallel_workers": 1}

    result = CliRunner().invoke(
        app,
        [
            "run",
            "--kind",
            "extract-frames",
            "-m",
            str(dataset.manifest_path),
            "--params",
            json.dumps(params),
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["status"] == "partial"
    assert payload["entries_failed"] == 1
    assert payload["entries_written"] == 1


# --- a video replaced after its frames were extracted --------------------------


def _index_rig(dataset: Dataset, *, frame_count: int = 100, **uids: str) -> None:
    """Index the two cameras of ``rig`` and the entry ``solo``, by content identity.

    A keyword is a camera's file stem. The files keep their names whatever their
    identities, so a changed one is a video replaced in place. *frame_count* is the
    length of ``solo``.
    """
    known = {"rig_left": "left-1", "rig_right": "right-1", "solo": "solo-1"} | uids
    write_media_index(
        dataset,
        [
            MediaClip(
                sequence="rig",
                camera="left",
                filename="rig_left.mp4",
                video_uuid=known["rig_left"],
            ),
            MediaClip(
                sequence="rig",
                camera="right",
                filename="rig_right.mp4",
                video_uuid=known["rig_right"],
            ),
            MediaClip(
                sequence="solo",
                filename="solo.mp4",
                video_uuid=known["solo"],
                frame_count=frame_count,
            ),
        ],
    )


def _uniform(parallel_workers: int = 1, revision: int = 0) -> ExtractFramesParams:
    return ExtractFramesParams(
        n_frames=2,
        method="uniform",
        parallel_workers=parallel_workers,
        revision=revision,
    )


def _entry_errors(dataset: Dataset, execution_id: str) -> dict[str, str]:
    """The message of each entry the attempt lost, by entry key."""
    errors = read_entry_errors(run_log_dir(dataset.base_dir), execution_id)["items"]
    return {str(error["key"]): str(error["message"]) for error in errors}


@pytest.mark.parametrize("parallel_workers", [1, 2], ids=["inline", "parallel"])
def test_a_replaced_video_loses_its_entry_and_keeps_its_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parallel_workers: int
) -> None:
    """Only the replaced camera is named, and every other camera is still extracted."""
    dataset = make_dataset(tmp_path)
    _index_rig(dataset)
    _fail_extracting(monkeypatch, "solo")
    run_id = extract_frames(dataset, _uniform(parallel_workers))
    run_root = frames_run_root(dataset, "uniform", run_id)
    before = tree_snapshot(entry_camera_path(run_root, "", "rig", "right"))
    rows = frames_index(frames_index_path(dataset, "uniform")).read(run_id=run_id)

    _index_rig(dataset, rig_right="right-2")
    _fail_extracting(monkeypatch)
    again = extract_frames(dataset, _uniform(parallel_workers), execution_id="REPLACED")

    assert again == run_id
    snapshot = read_run(run_log_dir(dataset.base_dir), "REPLACED")
    assert snapshot is not None
    assert (snapshot["entries_failed"], snapshot["entries_written"]) == (1, 1)
    errors = _entry_errors(dataset, "REPLACED")
    assert list(errors) == ["rig"]
    assert "rig/right" in errors["rig"] and "rig/left" not in errors["rig"]
    assert "`revision`" in errors["rig"]
    assert tree_snapshot(entry_camera_path(run_root, "", "rig", "right")) == before
    after = frames_index(frames_index_path(dataset, "uniform")).read(run_id=run_id)
    kept = after[after["sequence"] == "rig"].reset_index(drop=True)
    assert kept["video_uuids"].tolist() == rows["video_uuids"].tolist()
    assert _indexed_cameras(dataset, run_id) == [
        ("rig", "left"),
        ("rig", "right"),
        ("solo", ""),
    ]


def test_a_run_left_with_only_a_replaced_video_fails_and_names_the_remedy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An entry extracted before is not attempted, so the one attempted was lost."""
    dataset = make_dataset(tmp_path)
    _index_rig(dataset)
    _fail_extracting(monkeypatch)
    run_id = extract_frames(dataset, _uniform())
    cameras = _indexed_cameras(dataset, run_id)

    _index_rig(dataset, solo="solo-2")
    with pytest.raises(AllEntriesFailed, match="1 attempted entries"):
        _ = extract_frames(dataset, _uniform())

    assert "`revision`" in capsys.readouterr().err
    assert _indexed_cameras(dataset, run_id) == cameras


def test_a_replaced_video_with_a_transcode_of_the_old_one_is_transcoded_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new revision alone would extract the old video again."""
    dataset = make_dataset(tmp_path)

    def index(uid: str) -> None:
        path = dataset.get_root("media_raw") / "index.csv"
        rows = pd.read_csv(path, dtype=str, keep_default_na=False)
        rows["video_uuid"] = uid
        rows["analysis_transcode"] = "required"
        rows.to_csv(path, index=False)

    def encode(_source: Path, output: Path) -> MediaFacts:
        _ = output.write_bytes(b"clean")
        return clip_facts(video_uuid="transcode-1")

    write_media_index(dataset, ["solo"])
    index("solo-1")
    _ = add_transcode_derivative(dataset, "solo", target="analysis", encode=encode)
    _fail_extracting(monkeypatch)
    _ = extract_frames(dataset, _uniform())

    index("solo-2")
    with pytest.raises(AllEntriesFailed):
        _ = extract_frames(dataset, _uniform(), execution_id="STALE")

    message = _entry_errors(dataset, "STALE")["solo"]
    assert message.index("transcode it again") < message.index("`revision`")


def test_a_new_revision_extracts_the_replaced_video_beside_the_old_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = make_dataset(tmp_path)
    _index_rig(dataset)
    _fail_extracting(monkeypatch)
    first = extract_frames(dataset, _uniform())
    before = tree_snapshot(frames_run_root(dataset, "uniform", first))

    _index_rig(dataset, solo="solo-2")
    second = extract_frames(dataset, _uniform(revision=1), execution_id="REVISED")

    assert second != first
    assert _entry_errors(dataset, "REVISED") == {}
    assert ("solo", "") in _indexed_cameras(dataset, second)
    assert tree_snapshot(frames_run_root(dataset, "uniform", first)) == before


@pytest.mark.parametrize(
    ("recorded", "current"), [("", "solo-2"), ("solo-1", "")], ids=["then", "now"]
)
def test_a_video_of_unknown_identity_is_not_read_as_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: str, current: str
) -> None:
    dataset = make_dataset(tmp_path)
    _index_rig(dataset, solo=recorded)
    _fail_extracting(monkeypatch)
    _ = extract_frames(dataset, _uniform())

    _index_rig(dataset, solo=current)
    _ = extract_frames(dataset, _uniform(), execution_id="AGAIN")

    assert _entry_errors(dataset, "AGAIN") == {}


def test_a_shorter_replacement_does_not_stop_the_other_listed_entries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The listed frames past its end are not checked, because none is extracted."""
    dataset = make_dataset(tmp_path)
    _index_rig(dataset)
    listed = ExtractFramesParams(
        method="list",
        parallel_workers=1,
        frames=entry_frames_from_mapping({("", "solo"): [90], ("", "rig"): [3]}),
    )
    _fail_extracting(monkeypatch, "rig_left", "rig_right")
    run_id = extract_frames(dataset, listed)

    _index_rig(dataset, solo="solo-2", frame_count=10)
    _fail_extracting(monkeypatch)
    _ = extract_frames(dataset, listed, execution_id="SHORTER")

    assert list(_entry_errors(dataset, "SHORTER")) == ["solo"]
    table = frames_index(frames_index_path(dataset, "list")).read(run_id=run_id)
    assert set(table["sequence"]) == {"rig", "solo"}


def test_the_inventory_names_the_entries_whose_video_was_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A held inventory notices it too, though no frames index moved."""
    register_inventory_contributors()
    dataset = make_dataset(tmp_path)
    _index_rig(dataset)
    _fail_extracting(monkeypatch)
    ref = FrameRunRef(method="uniform", run_id=extract_frames(dataset, _uniform()))
    held = InventoryCache(dataset)
    current = held.get().record(ref)
    assert current is not None
    assert (current.status, current.drift) == ("complete", ())

    _index_rig(dataset, rig_right="right-2")
    _ = held.revalidate()

    replaced = held.get().record(ref)
    assert replaced is not None
    assert replaced.status == "complete-but-drifted"
    assert replaced.drift == (("", "rig"),)


# --- the frames each camera excludes ------------------------------------------


@dataclass(frozen=True, slots=True)
class _RecordingExtractor:
    """Writes one placeholder frame per camera, and records its exclusion by stem."""

    received: dict[str, Exclusion | None] = field(default_factory=dict)

    def __call__(
        self,
        *,
        video_path: Path,
        n_frames: int | None,
        output_dir: Path,
        excluded: Exclusion | None,
        **_settings: object,
    ) -> _Written:
        self.received[video_path.stem] = excluded
        output_dir.mkdir(parents=True, exist_ok=True)
        _ = (output_dir / "frame_0.png").write_bytes(b"x")
        count = n_frames or 0
        return _Written(n_extracted=count, n_requested=count)


def _record_exclusions(monkeypatch: pytest.MonkeyPatch) -> _RecordingExtractor:
    """Fake the frame decode, and return the record of each camera's exclusion."""
    extractor = _RecordingExtractor()
    monkeypatch.setattr(dataset_runs, "_extract_frames", extractor)
    return extractor


@pytest.mark.parametrize("parallel_workers", [1, 2], ids=["inline", "parallel"])
def test_every_camera_receives_the_exclusion_of_its_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    parallel_workers: int,
) -> None:
    """``ghost`` names no entry of the run. Every camera records it as ignored."""
    dataset = _rig_dataset(tmp_path)
    extractor = _record_exclusions(monkeypatch)

    _ = extract_frames(
        dataset,
        ExtractFramesParams(
            n_frames=2,
            method="uniform",
            parallel_workers=parallel_workers,
            exclude=entry_frames_from_mapping(
                {("", "rig"): [5, 2, 5], ("", "ghost"): [1]}
            ),
            exclude_spacing=3,
        ),
    )

    assert extractor.received == {
        "rig_left": Exclusion((2, 5), 3, 1),
        "rig_right": Exclusion((2, 5), 3, 1),
        "solo": Exclusion((), 3, 1),
    }
    assert "1 of 2 exclude entries" in capsys.readouterr().out


def test_a_run_without_exclude_excludes_nothing_from_any_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _rig_dataset(tmp_path)
    extractor = _record_exclusions(monkeypatch)

    _ = extract_frames(
        dataset, ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=1)
    )

    assert extractor.received == {"rig_left": None, "rig_right": None, "solo": None}


def test_an_excluded_frame_past_the_end_is_refused_before_any_camera_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each camera holds 100 frames. An index past the end names other media."""
    dataset = _rig_dataset(tmp_path)
    extractor = _record_exclusions(monkeypatch)

    with pytest.raises(ListedFramesRefused) as excinfo:
        _ = extract_frames(
            dataset,
            ExtractFramesParams(
                n_frames=2,
                method="uniform",
                parallel_workers=1,
                exclude=entry_frames_from_mapping({("", "solo"): [0, 100, 140]}),
            ),
        )

    message = str(excinfo.value)
    assert "1 camera(s) have exclude indices" in message
    assert "solo has 100 frames" in message
    assert "exclude 100, 140 fall past its end" in message
    assert "listed" not in message
    assert extractor.received == {}
    assert not (dataset.get_root("frames") / "uniform").exists()


def test_each_camera_of_an_entry_is_checked_against_its_own_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``rig``'s cameras hold 100 and 50 frames. Index 60 is past the second only."""
    dataset = make_dataset(tmp_path)
    write_media_index(
        dataset,
        [
            MediaClip(sequence="rig", camera="left", filename="rig_left.mp4"),
            MediaClip(
                sequence="rig",
                camera="right",
                filename="rig_right.mp4",
                frame_count=50,
            ),
        ],
    )
    extractor = _record_exclusions(monkeypatch)

    with pytest.raises(ListedFramesRefused) as excinfo:
        _ = extract_frames(
            dataset,
            ExtractFramesParams(
                method="list",
                frames=entry_frames_from_mapping({("", "rig"): [60]}),
                parallel_workers=1,
            ),
        )

    message = str(excinfo.value)
    assert "1 camera(s) have frames indices" in message
    assert "has 50 frames" in message
    assert "right" in message
    assert "left" not in message
    assert extractor.received == {}


@pytest.mark.media
def test_every_outcome_returns_from_a_process_worker(tmp_path: Path) -> None:
    """A process worker returns each camera's outcome to the run by pickle.

    One entry decodes, one has bytes that do not, and one is already indexed
    with its directory. Each outcome is recorded as the run reports it.
    """
    dataset = make_dataset(tmp_path)
    media_root = dataset.get_root(dataset.resolve_media_root())
    write_h264_mp4(media_root / "decodable.mp4", frames=6, size=(64, 48))
    write_media_index(
        dataset,
        [
            MediaClip(sequence="decodable", width=64, height=48, frame_count=6),
            MediaClip(sequence="undecodable"),
            MediaClip(sequence="existing"),
        ],
    )
    params = ExtractFramesParams(
        n_frames=2, method="uniform", parallel_workers=2, parallel_mode="process"
    )
    run_id = frames_run_id("uniform", params)
    existing = entry_camera_path(
        frames_run_root(dataset, "uniform", run_id), "", "existing", ""
    )
    existing.mkdir(parents=True)
    frames_index(frames_index_path(dataset, "uniform")).append(
        [
            FramesIndexRow(
                run_id=run_id,
                method="uniform",
                group="",
                sequence="existing",
                camera="",
                abs_path=existing,
                video_abs_path="",
                params_hash="",
            )
        ]
    )

    assert (
        extract_frames(
            dataset,
            ExtractFramesParams(
                n_frames=2,
                method="uniform",
                parallel_workers=2,
                parallel_mode="process",
            ),
            execution_id="PROCESS",
        )
        == run_id
    )

    snapshot = read_run(run_log_dir(dataset.base_dir), "PROCESS")
    assert snapshot is not None
    assert (snapshot["entries_failed"], snapshot["entries_written"]) == (1, 1)
    errors = read_entry_errors(run_log_dir(dataset.base_dir), "PROCESS")["items"]
    assert [error["key"] for error in errors] == ["undecodable"]
    assert _indexed_cameras(dataset, run_id) == [("decodable", ""), ("existing", "")]


# --- a stopped, interrupted or killed run -----------------------------------


_FRAMES_PER_CAMERA = 3
_RIG_CAMERAS = [("rig", "left"), ("rig", "right"), ("solo", "")]


def _write_frames(output_dir: Path, count: int = _FRAMES_PER_CAMERA) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for frame in range(count):
        _ = (output_dir / f"frame_{frame:06d}.png").write_bytes(b"x")


def _write_every_frame(
    monkeypatch: pytest.MonkeyPatch,
    *,
    on_call: Callable[[Path, Path], None] | None = None,
) -> None:
    """Fake the frame decode: each camera gets its frames, after *on_call* runs.

    *on_call* receives the video path and the directory the frames go to, and may
    raise to end the camera.
    """

    def write(
        *, video_path: Path, n_frames: int | None, output_dir: Path, **_: object
    ) -> _Written:
        if on_call is not None:
            on_call(video_path, output_dir)
        _write_frames(output_dir, n_frames or 0)
        return _Written(n_extracted=n_frames or 0, n_requested=n_frames or 0)

    monkeypatch.setattr(dataset_runs, "_extract_frames", write)


def _indexed_cameras_if_any(dataset: Dataset, run_id: str) -> list[tuple[str, str]]:
    """The indexed cameras of *run_id*, none when the run has no row yet."""
    try:
        return _indexed_cameras(dataset, run_id)
    except FileNotFoundError:
        return []


def _camera_directory(run_root: Path, sequence: str, camera: str) -> Path:
    return entry_camera_path(run_root, "", sequence, camera)


def _frames_in(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.glob("*.png"))


def _assert_run_is_whole(dataset: Dataset, run_id: str) -> None:
    """Every camera is indexed with all its frames, and nothing else is on disk."""
    assert _indexed_cameras(dataset, run_id) == _RIG_CAMERAS
    run_root = frames_run_root(dataset, "uniform", run_id)
    expected = [f"frame_{frame:06d}.png" for frame in range(_FRAMES_PER_CAMERA)]
    for sequence, camera in _RIG_CAMERAS:
        assert _frames_in(_camera_directory(run_root, sequence, camera)) == expected
    table = frames_index(frames_index_path(dataset, "uniform")).read(run_id=run_id)
    assert set(table["n_frames_extracted"].astype(int)) == {_FRAMES_PER_CAMERA}
    holding_frames = {path.parent for path in run_root.rglob("*.png")}
    assert holding_frames == {
        _camera_directory(run_root, sequence, camera)
        for sequence, camera in _RIG_CAMERAS
    }
    assert not list(run_root.rglob("*.partial"))


def _run_uniform(
    dataset: Dataset,
    *,
    parallel_workers: int,
    overwrite: bool = False,
    cancel_token: CancelToken | None = None,
    execution_id: str | None = None,
    scope: Scope | None = None,
) -> str:
    return extract_frames(
        dataset,
        ExtractFramesParams(
            n_frames=_FRAMES_PER_CAMERA,
            method="uniform",
            parallel_workers=parallel_workers,
        ),
        overwrite=overwrite,
        scope=scope,
        cancel_token=cancel_token,
        execution_id=execution_id,
    )


def test_a_stopped_pool_leaves_no_directory_the_index_does_not_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cameras that finish after the stop are removed, and the next run writes them."""
    dataset = _rig_dataset(tmp_path)
    token = CancelToken()
    together = threading.Barrier(3, timeout=30)

    def stop_while_all_run(_video: Path, _output: Path) -> None:
        _ = together.wait()
        token.cancel()

    _write_every_frame(monkeypatch, on_call=stop_while_all_run)
    with pytest.raises(Cancelled):
        _ = _run_uniform(dataset, parallel_workers=3, cancel_token=token)

    run_root = frames_run_root(
        dataset,
        "uniform",
        frames_run_id(
            "uniform",
            ExtractFramesParams(method="uniform", n_frames=_FRAMES_PER_CAMERA),
        ),
    )
    on_disk = {path.parent for path in run_root.rglob("*.png")}
    run_id = frames_run_id(
        "uniform", ExtractFramesParams(method="uniform", n_frames=_FRAMES_PER_CAMERA)
    )
    named = set(_indexed_cameras_if_any(dataset, run_id))
    assert {
        _camera_directory(run_root, sequence, camera) for sequence, camera in named
    } == on_disk
    assert not list(run_root.rglob("*.partial"))

    _write_every_frame(monkeypatch)
    assert _run_uniform(dataset, parallel_workers=3) == run_id
    _assert_run_is_whole(dataset, run_id)


def test_an_interrupted_inline_run_removes_the_camera_in_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A KeyboardInterrupt is not an Exception, and still leaves no partial camera."""
    dataset = _rig_dataset(tmp_path)

    def interrupt_the_right_camera(video: Path, output: Path) -> None:
        if video.stem == "rig_right":
            _write_frames(output, 1)
            raise KeyboardInterrupt

    _write_every_frame(monkeypatch, on_call=interrupt_the_right_camera)
    with pytest.raises(KeyboardInterrupt):
        _ = _run_uniform(dataset, parallel_workers=1)

    run_id = frames_run_id(
        "uniform", ExtractFramesParams(method="uniform", n_frames=_FRAMES_PER_CAMERA)
    )
    run_root = frames_run_root(dataset, "uniform", run_id)
    assert not _camera_directory(run_root, "rig", "right").exists()
    assert not list(run_root.rglob("*.partial"))
    named = set(_indexed_cameras_if_any(dataset, run_id))
    on_disk = {path.parent for path in run_root.rglob("*.png")}
    assert on_disk == {
        _camera_directory(run_root, sequence, camera) for sequence, camera in named
    }

    _write_every_frame(monkeypatch)
    assert _run_uniform(dataset, parallel_workers=1) == run_id
    _assert_run_is_whole(dataset, run_id)


def test_each_camera_is_indexed_as_it_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that stops after a camera has already recorded that camera."""
    dataset = _rig_dataset(tmp_path)
    run_id = frames_run_id(
        "uniform", ExtractFramesParams(method="uniform", n_frames=_FRAMES_PER_CAMERA)
    )
    seen: list[int] = []

    def count_indexed_rows(_video: Path, _output: Path) -> None:
        seen.append(len(_indexed_cameras_if_any(dataset, run_id)))

    _write_every_frame(monkeypatch, on_call=count_indexed_rows)
    _ = _run_uniform(dataset, parallel_workers=1)

    assert seen == [0, 1, 2]


@pytest.mark.parametrize("overwrite", [False, True], ids=["keep", "overwrite"])
def test_directories_a_killed_run_left_without_a_row_are_extracted_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, overwrite: bool
) -> None:
    """A complete directory, a partly written one and a staging one, none indexed."""
    dataset = _rig_dataset(tmp_path)
    run_id = frames_run_id(
        "uniform", ExtractFramesParams(method="uniform", n_frames=_FRAMES_PER_CAMERA)
    )
    run_root = frames_run_root(dataset, "uniform", run_id)
    _write_frames(_camera_directory(run_root, "rig", "left"))
    _write_frames(_camera_directory(run_root, "rig", "right"), 1)
    staged = _camera_directory(run_root, "solo", "").with_name("solo.partial")
    _write_frames(staged, 2)

    _write_every_frame(monkeypatch)
    assert _run_uniform(dataset, parallel_workers=2, overwrite=overwrite) == run_id

    _assert_run_is_whole(dataset, run_id)


def test_a_manifest_names_the_camera_directory_and_not_its_staging_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _rig_dataset(tmp_path)

    def write_manifest(
        *, n_frames: int | None, output_dir: Path, **_settings: object
    ) -> _Written:
        _write_frames(output_dir, n_frames or 0)
        manifest = {
            "output_dir": str(output_dir),
            "manifest_path": str(output_dir / "run_info.json"),
        }
        _ = (output_dir / "run_info.json").write_text(json.dumps(manifest))
        return _Written(n_extracted=n_frames or 0, n_requested=n_frames or 0)

    monkeypatch.setattr(dataset_runs, "_extract_frames", write_manifest)
    run_id = _run_uniform(dataset, parallel_workers=1)

    run_root = frames_run_root(dataset, "uniform", run_id)
    for manifest in get_frame_manifests(dataset, "uniform", run_id, "", "solo"):
        assert manifest["output_dir"] == str(_camera_directory(run_root, "solo", ""))
        stored = json.loads(
            (_camera_directory(run_root, "solo", "") / "run_info.json").read_text()
        )
        assert dataset.resolve_path(stored["manifest_path"]) == (
            _camera_directory(run_root, "solo", "") / "run_info.json"
        )


def test_an_indexed_camera_is_kept_and_an_unindexed_one_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _rig_dataset(tmp_path)
    _write_every_frame(monkeypatch)
    run_id = _run_uniform(dataset, parallel_workers=1)
    run_root = frames_run_root(dataset, "uniform", run_id)
    kept = _camera_directory(run_root, "rig", "left") / "frame_000000.png"
    _ = kept.write_bytes(b"first run")
    _ = frames_index(frames_index_path(dataset, "uniform")).drop_entries(
        scope=Scope(entries=[("", "solo")]), run_id=run_id
    )
    shutil.rmtree(_camera_directory(run_root, "solo", ""))

    _ = _run_uniform(dataset, parallel_workers=1, execution_id="REPAIR")

    snapshot = read_run(run_log_dir(dataset.base_dir), "REPAIR")
    assert snapshot is not None
    assert snapshot["entries_written"] == 1
    assert kept.read_bytes() == b"first run"
    assert _indexed_cameras(dataset, run_id) == _RIG_CAMERAS


def _run_uniform_while_another_holds_the_right_camera(
    dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    *,
    second_scope: Scope | None,
    check_while_held: Callable[[list[Path]], None],
) -> None:
    """Run FIRST over the rig, hold it in the right camera, run SECOND, then free FIRST.

    *check_while_held* receives the staging directories FIRST is writing, after
    SECOND has returned.
    """
    first_is_writing = threading.Event()
    second_has_returned = threading.Event()
    staged: list[Path] = []

    def hold_the_right_camera(video: Path, output: Path) -> None:
        if video.stem == "rig_right":
            _write_frames(output, 1)
            staged.append(output)
            first_is_writing.set()
            assert second_has_returned.wait(timeout=60)

    _write_every_frame(monkeypatch, on_call=hold_the_right_camera)
    first = threading.Thread(
        target=lambda: _run_uniform(
            dataset,
            parallel_workers=1,
            execution_id="FIRST",
            scope=Scope(entries=[("", "rig")]),
        )
    )
    first.start()
    try:
        assert first_is_writing.wait(timeout=60)
        _ = _run_uniform(
            dataset,
            parallel_workers=1,
            execution_id="SECOND",
            scope=second_scope,
        )
        check_while_held(staged)
    finally:
        second_has_returned.set()
        first.join(timeout=60)


def test_a_second_execution_over_a_camera_a_running_one_holds_removes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A resubmission neither refuses nor deletes the frames a running execution writes."""
    dataset = _rig_dataset(tmp_path)
    run_id = frames_run_id(
        "uniform", ExtractFramesParams(method="uniform", n_frames=_FRAMES_PER_CAMERA)
    )
    run_root = frames_run_root(dataset, "uniform", run_id)

    def check(staged: list[Path]) -> None:
        assert _camera_directory(run_root, "rig", "left").is_dir()
        assert _frames_in(staged[0]) == ["frame_000000.png"]
        snapshot = read_run(run_log_dir(dataset.base_dir), "SECOND")
        assert snapshot is not None
        assert snapshot["entries_written"] == 0

    _run_uniform_while_another_holds_the_right_camera(
        dataset,
        monkeypatch,
        second_scope=Scope(entries=[("", "rig")]),
        check_while_held=check,
    )

    assert _indexed_cameras(dataset, run_id) == [("rig", "left"), ("rig", "right")]
    assert not list(run_root.rglob("*.claim"))
    assert not list(run_root.rglob("*.partial"))


def test_a_camera_left_to_the_execution_that_holds_it_ends_held_by_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each camera the second execution skips at its claim ends, naming the first."""
    dataset = _rig_dataset(tmp_path)
    ended: dict[str, object] = {}

    def check(_staged: list[Path]) -> None:
        for event in logged_events(dataset.base_dir, "SECOND", "entry_end"):
            ended[str(event["key"])] = event.get("held_by")

    _run_uniform_while_another_holds_the_right_camera(
        dataset,
        monkeypatch,
        second_scope=Scope(entries=[("", "rig")]),
        check_while_held=check,
    )

    assert ended == {"rig/left": "FIRST", "rig/right": "FIRST"}


def test_two_executions_over_separate_entries_of_one_run_both_index_their_cameras(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Executions that share a run and no camera run side by side, as a split run does."""
    dataset = _rig_dataset(tmp_path)
    run_id = frames_run_id(
        "uniform", ExtractFramesParams(method="uniform", n_frames=_FRAMES_PER_CAMERA)
    )
    run_root = frames_run_root(dataset, "uniform", run_id)

    def check(staged: list[Path]) -> None:
        assert _frames_in(staged[0]) == ["frame_000000.png"]
        assert _indexed_cameras(dataset, run_id) == [("rig", "left"), ("solo", "")]

    _run_uniform_while_another_holds_the_right_camera(
        dataset,
        monkeypatch,
        second_scope=Scope(entries=[("", "solo")]),
        check_while_held=check,
    )

    _assert_run_is_whole(dataset, run_id)
    assert not list(run_root.rglob("*.claim"))


_KILLED_RUN = """
import multiprocessing
import os
import signal
import sys
from dataclasses import dataclass
from pathlib import Path

import mosaic.tracking.frame_extraction.dataset_runs as dataset_runs
from mosaic.core.dataset import open_dataset
from mosaic.tracking import extract_frames
from mosaic.tracking.frame_extraction import ExtractFramesParams

manifest, mode, victim = sys.argv[1:4]


@dataclass
class Written:
    n_extracted: int
    n_requested: int


def write(*, video_path, n_frames, output_dir, **_):
    output_dir.mkdir(parents=True, exist_ok=True)
    for frame in range(n_frames):
        (output_dir / f"frame_{frame:06d}.png").write_bytes(b"x")
        if frame == 0 and video_path.stem == victim:
            os.kill(os.getpid(), signal.SIGKILL)
    return Written(n_frames, n_frames)


dataset_runs._extract_frames = write
if mode == "process":
    multiprocessing.set_start_method("fork", force=True)
extract_frames(
    open_dataset(Path(manifest)),
    ExtractFramesParams(
        n_frames=3, method="uniform", parallel_workers=3, parallel_mode=mode
    ),
)
"""


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_a_camera_killed_mid_write_is_extracted_by_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """SIGKILL ends the whole run in thread mode and one worker in process mode."""
    if mode == "process" and "fork" not in multiprocessing.get_all_start_methods():
        pytest.skip("the child patches the extractor, which a worker inherits by fork")
    dataset = _rig_dataset(tmp_path)
    script = tmp_path / "killed_run.py"
    _ = script.write_text(_KILLED_RUN)
    errors = tmp_path / "killed_run.err"
    status = run_child_to_files(
        [sys.executable, str(script), str(dataset.manifest_path), mode, "rig_right"],
        errors=errors,
        timeout=CHILD_TIMEOUT_SECONDS,
    )
    assert status != 0, errors.read_text()
    run_id = frames_run_id(
        "uniform", ExtractFramesParams(method="uniform", n_frames=_FRAMES_PER_CAMERA)
    )
    # A killed run holds its claim on each camera until its run-log ends, which
    # cancelling the exited attempt records.
    run_dir = run_log_dir(dataset.base_dir)
    for run in read_runs(run_dir, kind="extract-frames"):
        if run["status"] not in TERMINAL_STATUSES:
            _ = cancel_attempt(run_dir, run["execution_id"])

    _write_every_frame(monkeypatch)
    assert _run_uniform(dataset, parallel_workers=3) == run_id

    _assert_run_is_whole(dataset, run_id)


# --- frame runs read through a link -----------------------------------------


_LINKED_RUN = "uniform-linked"


def _source_with_frames(base: Path) -> Dataset:
    """A dataset at *base* with one frames run over two entries of group ``g``."""
    source = make_dataset(base, name="source")
    for sequence in ("s1", "s2"):
        _ = extract_entry_camera(
            source,
            run_id=_LINKED_RUN,
            group="g",
            sequence=sequence,
            camera="",
            sizes={1: (4, 4)},
        )
    return source


def _linking_copy(base: Path, source: Dataset) -> Dataset:
    copy = make_dataset(base, name="copy")
    _ = copy.add_link(DatasetLink(id=f"source-{source.uuid}", path="../source"))
    return copy


def _entry_directory(ds: Dataset, run_id: str, sequence: str) -> Path:
    return frames_run_root(ds, "uniform", run_id) / make_entry_key("g", sequence)


def test_a_copy_reads_the_sources_frames_rows_and_run_files(tmp_path: Path) -> None:
    source = _source_with_frames(tmp_path / "source")
    copy = _linking_copy(tmp_path / "copy", source)
    manifest = f"{make_entry_key('g', 's1')}/run_info.json"
    frames_run_root(copy, "uniform", _LINKED_RUN).mkdir(parents=True)

    rows = frame_rows(copy, "uniform")
    found = frame_run_file(copy, "uniform", _LINKED_RUN, manifest)

    assert list(rows["sequence"]) == ["s1", "s2"]
    assert set(rows["link_id"]) == {f"source-{source.uuid}"}
    assert [Path(cell) for cell in rows["abs_path"]] == [
        _entry_directory(source, _LINKED_RUN, sequence) for sequence in ("s1", "s2")
    ]
    assert found == frames_run_root(source, "uniform", _LINKED_RUN) / manifest
    assert frame_run_file(copy, "uniform", _LINKED_RUN, "absent.json") is None
    assert list(frame_rows(source)["link_id"]) == ["", ""]


def test_a_linked_rows_single_video_path_is_made_absolute(tmp_path: Path) -> None:
    """A multi-clip camera's array of paths is kept as stored."""
    source = make_dataset(tmp_path / "source", name="source")
    clips = json.dumps(["media/a.mp4", "media/b.mp4"])
    index = frames_index(frames_index_path(source, "uniform"))
    index.ensure()
    index.append(
        [
            FramesIndexRow(
                run_id=_LINKED_RUN,
                method="uniform",
                group="g",
                sequence=sequence,
                camera="",
                abs_path=Path("frames") / "uniform" / _LINKED_RUN / sequence,
                video_abs_path=video,
                params_hash="h",
            )
            for sequence, video in (("s1", "media/s1.mp4"), ("s2", clips))
        ]
    )
    copy = _linking_copy(tmp_path / "copy", source)

    rows = frame_rows(copy)

    assert list(rows["video_abs_path"]) == [
        str(source.base_dir / "media" / "s1.mp4"),
        clips,
    ]


def test_the_frames_of_the_latest_run_are_the_sources_until_the_copy_has_one(
    tmp_path: Path,
) -> None:
    source = _source_with_frames(tmp_path / "source")
    copy = _linking_copy(tmp_path / "copy", source)
    source_manifests = [
        _entry_directory(source, _LINKED_RUN, sequence) / "run_info.json"
        for sequence in ("s1", "s2")
    ]

    linked_paths = get_frame_paths(copy, "uniform")
    linked_manifests = get_frame_manifests(copy, "uniform", group="g", sequence="s2")
    own = extract_entry_camera(
        copy,
        run_id="uniform-own",
        group="g",
        sequence="s1",
        camera="",
        sizes={2: (4, 4)},
    )

    assert linked_paths == [
        manifest.parent / "frame_000001.png" for manifest in source_manifests
    ]
    assert [manifest["files"] for manifest in linked_manifests] == [
        [
            {
                "frame_index": 1,
                "path": str(source_manifests[1].parent / "frame_000001.png"),
                "width": 4,
                "height": 4,
            }
        ]
    ]
    assert get_frame_paths(copy, "uniform") == [copy.base_dir / own[2]]
    assert get_frame_paths(copy, "uniform", run_id=_LINKED_RUN) == linked_paths


def test_an_entry_the_copy_holds_shadows_the_linked_entry_of_one_run(
    tmp_path: Path,
) -> None:
    source = _source_with_frames(tmp_path / "source")
    copy = _linking_copy(tmp_path / "copy", source)
    own = extract_entry_camera(
        copy, run_id=_LINKED_RUN, group="g", sequence="s1", camera="", sizes={2: (4, 4)}
    )

    paths = get_frame_paths(copy, "uniform", run_id=_LINKED_RUN)

    assert sorted(paths) == sorted(
        [
            copy.base_dir / own[2],
            _entry_directory(source, _LINKED_RUN, "s2") / "frame_000001.png",
        ]
    )


def test_a_linked_rows_images_are_named_from_the_copy(tmp_path: Path) -> None:
    source = _source_with_frames(tmp_path / "source")
    copy = _linking_copy(tmp_path / "copy", source)
    own = extract_entry_camera(
        copy, run_id=_LINKED_RUN, group="g", sequence="s1", camera="", sizes={2: (4, 4)}
    )

    files = {
        row["sequence"]: linked_frames_row_files(copy, row)
        for row in index_records(frame_rows(copy))
    }

    assert [file.image for file in files["s1"]] == [own[2].as_posix()]
    assert [file.image for file in files["s2"]] == [
        (_entry_directory(source, _LINKED_RUN, "s2") / "frame_000001.png").as_posix()
    ]


def test_an_attempt_records_the_cameras_it_extracted_and_a_finish_naming_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _rig_dataset(tmp_path)
    _fail_extracting(monkeypatch, "rig_right")
    _ = enter_attempt_mode(monkeypatch, "array-31")

    run_id = extract_frames(
        dataset,
        ExtractFramesParams(n_frames=2, method="uniform", parallel_workers=1),
        execution_id="ATTEMPT",
    )

    records = recorded_mutations(dataset.base_dir, "array-31")
    appended = [
        (row["sequence"], row["camera"])
        for record in records
        if isinstance(record, Append)
        for row in record.cells
    ]
    finishes = [record for record in records if isinstance(record, Finish)]
    assert appended == [("rig", "left"), ("solo", "")]
    assert [(finish.run_id, finish.entries) for finish in finishes] == [
        (run_id, (("", "rig", "left"), ("", "solo", "")))
    ]
    events = [
        json.loads(line)
        for line in run_log_path(dataset.base_dir, "ATTEMPT").read_text().splitlines()
    ]
    ends = [event for event in events if event["ev"] == "entry_end"]
    assert [bool(event.get("rowed")) for event in ends] == [True, False, True]


# --- a claim another process took --------------------------------------------


def _right_camera_claim(dataset: Dataset) -> Path:
    """Where an execution claims the right camera of ``rig``, beside its directory."""
    run_id = frames_run_id(
        "uniform", ExtractFramesParams(method="uniform", n_frames=_FRAMES_PER_CAMERA)
    )
    return frames_run_root(dataset, "uniform", run_id) / "rig" / "right.claim"


@pytest.mark.parametrize("parallel_workers", [1, 2], ids=["inline", "parallel"])
def test_a_camera_taken_while_it_was_extracted_publishes_nothing_and_ends_held_by(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parallel_workers: int
) -> None:
    dataset = _rig_dataset(tmp_path)
    claim = _right_camera_claim(dataset)
    taken: list[InflightMarker] = []

    def take_the_right_camera(video: Path, _output: Path) -> None:
        if video.stem == "rig_right":
            taken.append(taken_by_another_process(claim, holder_on_disk(claim)))

    _write_every_frame(monkeypatch, on_call=take_the_right_camera)

    run_id = _run_uniform(
        dataset, parallel_workers=parallel_workers, execution_id="FIRST"
    )

    run_root = frames_run_root(dataset, "uniform", run_id)
    assert _indexed_cameras(dataset, run_id) == [("rig", "left"), ("solo", "")]
    assert not _camera_directory(run_root, "rig", "right").exists()
    assert holder_on_disk(claim) == taken[0]
    assert ended_held(dataset) == {"rig/right": "FIRST"}
    snapshot = read_run(run_log_dir(dataset.base_dir), "FIRST")
    assert snapshot is not None
    assert snapshot["status"] == "finished"
    assert snapshot["entries_written"] == 2


def test_a_silent_extractions_claims_are_refreshed_by_the_timer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast_claim_timer: None
) -> None:
    dataset = _rig_dataset(tmp_path)
    claim = _right_camera_claim(dataset)
    renewed: list[bool] = []

    def stay_silent(video: Path, _output: Path) -> None:
        if video.stem == "rig_right":
            renewed.append(renewed_while_silent(claim))

    _write_every_frame(monkeypatch, on_call=stay_silent)

    run_id = _run_uniform(dataset, parallel_workers=1)

    assert renewed == [True]
    _assert_run_is_whole(dataset, run_id)


def _solo_claim(dataset: Dataset) -> Path:
    """Where an execution claims the camera of ``solo``, beside its directory."""
    run_id = frames_run_id(
        "uniform", ExtractFramesParams(method="uniform", n_frames=_FRAMES_PER_CAMERA)
    )
    return frames_run_root(dataset, "uniform", run_id) / "solo.claim"


_TAKERS_FRAMES = 7
"""How many frames another process published for the camera it took."""


def _take_solo_and_publish(dataset: Dataset) -> Path:
    """Let another process take ``solo`` and publish its frames, as a taker does.

    Returns:
        The camera's directory, which holds the taker's frames now.
    """
    claim = _solo_claim(dataset)
    _ = taken_by_another_process(claim, holder_on_disk(claim))
    run_root = claim.parent
    directory = _camera_directory(run_root, "solo", "")
    _write_frames(directory, _TAKERS_FRAMES)
    return directory


@pytest.mark.parametrize("parallel_workers", [1, 2], ids=["inline", "parallel"])
def test_a_camera_taken_before_it_starts_keeps_what_its_taker_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parallel_workers: int
) -> None:
    """A resumed worker that reaches a taken camera removes none of its taker's frames."""
    dataset = _rig_dataset(tmp_path)
    taken = threading.Event()
    published: list[Path] = []

    def take_solo_while_the_rig_runs(video: Path, _output: Path) -> None:
        if video.stem == "rig_left":
            published.append(_take_solo_and_publish(dataset))
            taken.set()
        if video.stem == "rig_right":
            assert taken.wait(timeout=60)

    _write_every_frame(monkeypatch, on_call=take_solo_while_the_rig_runs)

    _ = _run_uniform(dataset, parallel_workers=parallel_workers, execution_id="FIRST")

    assert _frames_in(published[0]) == [
        f"frame_{frame:06d}.png" for frame in range(_TAKERS_FRAMES)
    ]
    assert ended_held(dataset) == {"solo": "FIRST"}


def test_a_camera_taken_before_its_extraction_failed_keeps_what_its_taker_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The failure path removes a camera's directories only while the camera is held."""
    dataset = _rig_dataset(tmp_path)
    published: list[Path] = []

    def take_solo_then_fail(video: Path, _output: Path) -> None:
        if video.stem == "solo":
            published.append(_take_solo_and_publish(dataset))
            raise RuntimeError("the tool died")

    _write_every_frame(monkeypatch, on_call=take_solo_then_fail)

    _ = _run_uniform(dataset, parallel_workers=1, execution_id="FIRST")

    assert len(_frames_in(published[0])) == _TAKERS_FRAMES
    assert ended_held(dataset) == {"solo": "FIRST"}


def test_a_stopped_run_leaves_the_frames_of_a_camera_it_never_reached_and_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The cleanup of a stopped run removes only the output of cameras it still holds."""
    dataset = _rig_dataset(tmp_path)
    token = CancelToken()
    published: list[Path] = []

    def stop_after_taking_solo(video: Path, _output: Path) -> None:
        if video.stem == "rig_right":
            published.append(_take_solo_and_publish(dataset))
            token.cancel()

    _write_every_frame(monkeypatch, on_call=stop_after_taking_solo)

    with pytest.raises(Cancelled):
        _ = _run_uniform(dataset, parallel_workers=1, cancel_token=token)

    assert len(_frames_in(published[0])) == _TAKERS_FRAMES


# --- the cameras a run owes ---------------------------------------------------

ATTEMPT = execution_id(92)
SPLIT = f"{ATTEMPT}.s"
"""The batch of a split plan, which no attempt carries as its own name."""
COMMIT = commit_execution_id(ATTEMPT)
LEFT = ("", "rig", "left")
RIGHT = ("", "rig", "right")
SOLO = ("", "solo")


def _frames_pair(dataset: Dataset, run_id: str) -> tuple[str, str]:
    """The index and run in which a batch judges the cameras of a uniform run."""
    return (
        index_from_root(dataset.base_dir, frames_index_path(dataset, "uniform")),
        run_id,
    )


def test_a_run_in_a_batch_of_one_states_its_cameras_and_its_frames_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _rig_dataset(tmp_path)
    _write_every_frame(monkeypatch)
    in_a_batch(monkeypatch, ATTEMPT)

    run_id = _run_uniform(dataset, parallel_workers=1, execution_id=ATTEMPT)

    found = read_expected_entries(dataset.base_dir, ATTEMPT)
    assert found is not None
    assert found.tasks == {"": (LEFT, RIGHT, SOLO)}
    pair = _frames_pair(dataset, run_id)
    assert declared_pairs(dataset.base_dir, ATTEMPT) == [[pair]]
    assert declared_entries(dataset.base_dir, ATTEMPT) == {pair: None}
    assert declared_families(dataset.base_dir, ATTEMPT) == {pair: "FramesIndexRow"}
    ended = ended_entries_of(dataset.base_dir, ATTEMPT)
    assert [event.get("rowed") for event in ended.values()] == [True, True, True]
    assert all("no_row" not in event for event in ended.values())
    assert terminal_of(dataset.base_dir, ATTEMPT)["commit"] == "finished"
    state = batch_commit_state(dataset.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    assert terminal_of(dataset.base_dir, COMMIT)["expected"] == {
        "count": 3,
        "in": [{"index": pair[0], "run_id": pair[1]}],
    }


def test_a_camera_another_batch_holds_reads_held_in_the_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _rig_dataset(tmp_path)
    claim = _right_camera_claim(dataset)

    def take_the_right_camera(video: Path, _output: Path) -> None:
        if video.stem == "rig_right":
            _ = taken_by_another_process(claim, holder_on_disk(claim))

    _write_every_frame(monkeypatch, on_call=take_the_right_camera)
    in_a_batch(monkeypatch, ATTEMPT)

    run_id = _run_uniform(dataset, parallel_workers=1, execution_id=ATTEMPT)

    ended = ended_entries_of(dataset.base_dir, ATTEMPT)
    assert ended["rig/right"]["held_by"] == ATTEMPT
    index, _ = _frames_pair(dataset, run_id)
    state = batch_commit_state(dataset.base_dir, ATTEMPT)
    assert state.entries_dropped == (DroppedEntry(index, run_id, RIGHT, "held"),)


@pytest.mark.parametrize("workers", [1, 3], ids=["in-line", "pooled"])
def test_a_camera_that_extracts_no_frame_still_owes_the_row_it_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    dataset = _rig_dataset(tmp_path)

    def extract_nothing(*, output_dir: Path, **_: object) -> _Written:
        output_dir.mkdir(parents=True)
        return _Written(n_extracted=0, n_requested=0)

    monkeypatch.setattr(dataset_runs, "_extract_frames", extract_nothing)
    in_a_batch(monkeypatch, ATTEMPT)

    run_id = _run_uniform(dataset, parallel_workers=workers, execution_id=ATTEMPT)

    ended = ended_entries_of(dataset.base_dir, ATTEMPT)
    assert [event.get("rowed") for event in ended.values()] == [True] * 3
    assert all("no_row" not in event for event in ended.values())
    assert _indexed_cameras(dataset, run_id) == _RIG_CAMERAS
    state = batch_commit_state(dataset.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())


def test_a_kill_after_an_empty_extraction_is_written_and_before_its_row_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _rig_dataset(tmp_path)

    def extract_nothing(*, output_dir: Path, **_: object) -> _Written:
        output_dir.mkdir(parents=True)
        return _Written(n_extracted=0, n_requested=0)

    def killed(*_: object) -> None:
        raise Killed

    monkeypatch.setattr(dataset_runs, "_extract_frames", extract_nothing)
    monkeypatch.setattr(dataset_runs, "_rewrite_manifest", killed)
    _ = expect_entries(dataset, [("", "rig"), SOLO], batch=SPLIT)
    in_a_batch(monkeypatch, SPLIT)

    with pytest.raises(Killed):
        _ = _run_uniform(dataset, parallel_workers=1, execution_id=ATTEMPT)

    end_as_killed(dataset.base_dir, ATTEMPT)
    (pair,) = declared_pairs(dataset.base_dir, ATTEMPT)[0]
    ran = commit(dataset, [ATTEMPT], batch=SPLIT)
    assert ran.outcome.status == "finished"
    assert set(ran.outcome.entries_dropped) == {
        DroppedEntry(*pair, LEFT, "interrupted"),
        DroppedEntry(*pair, RIGHT, "not_reached"),
        DroppedEntry(*pair, SOLO, "not_reached"),
    }


def test_an_attempt_of_a_split_batch_adopts_the_record_and_declares_its_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _rig_dataset(tmp_path)
    _write_every_frame(monkeypatch)
    _ = expect_entries(dataset, [("", "rig"), SOLO], batch=SPLIT)
    held = expected_record_path(dataset.base_dir, SPLIT).read_bytes()
    in_a_batch(monkeypatch, SPLIT)

    run_id = _run_uniform(dataset, parallel_workers=1, execution_id=ATTEMPT)

    assert expected_record_path(dataset.base_dir, SPLIT).read_bytes() == held
    assert read_expected_entries(dataset.base_dir, ATTEMPT) is None
    assert declared_pairs(dataset.base_dir, ATTEMPT) == [
        [_frames_pair(dataset, run_id)]
    ]
    assert "commit" not in terminal_of(dataset.base_dir, ATTEMPT)
    ran = commit(dataset, [ATTEMPT], batch=SPLIT)
    assert (ran.outcome.status, ran.outcome.entries_dropped) == ("finished", ())


def test_a_camera_the_record_lacks_is_still_extracted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _rig_dataset(tmp_path)
    _write_every_frame(monkeypatch)
    _ = expect_entries(dataset, [SOLO], batch=SPLIT)
    in_a_batch(monkeypatch, SPLIT)

    _ = _run_uniform(dataset, parallel_workers=1, execution_id=ATTEMPT)

    assert rowed_entries(dataset.base_dir, ATTEMPT) == {
        "rig/left": True,
        "rig/right": True,
        "solo": True,
    }


def test_an_extraction_killed_before_any_row_is_judged_camera_by_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _rig_dataset(tmp_path)

    def killed(video: Path, _output: Path) -> None:
        raise Killed

    _write_every_frame(monkeypatch, on_call=killed)
    _ = expect_entries(dataset, [("", "rig"), SOLO], batch=SPLIT)
    in_a_batch(monkeypatch, SPLIT)

    with pytest.raises(Killed):
        _ = _run_uniform(dataset, parallel_workers=1, execution_id=ATTEMPT)

    end_as_killed(dataset.base_dir, ATTEMPT)
    (pair,) = declared_pairs(dataset.base_dir, ATTEMPT)[0]
    ran = commit(dataset, [ATTEMPT], batch=SPLIT)
    assert ran.outcome.status == "finished"
    assert set(ran.outcome.entries_dropped) == {
        DroppedEntry(*pair, LEFT, "interrupted"),
        DroppedEntry(*pair, RIGHT, "not_reached"),
        DroppedEntry(*pair, SOLO, "not_reached"),
    }


def test_a_run_outside_a_batch_states_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _rig_dataset(tmp_path)
    _write_every_frame(monkeypatch)

    _ = _run_uniform(dataset, parallel_workers=1, execution_id=ATTEMPT)

    assert read_expected_entries(dataset.base_dir, ATTEMPT) is None
    assert declared_pairs(dataset.base_dir, ATTEMPT) == []


# --- two entries with one entry key -------------------------------------------

_SHARED_KEY: dict[
    str, tuple[list[MediaClip], tuple[str, str], tuple[str, str], str]
] = {
    "separator": (
        [
            MediaClip(group="a", sequence="b__c", filename="first.mp4"),
            MediaClip(group="a__b", sequence="c", filename="later.mp4"),
        ],
        ("a", "b__c"),
        ("a__b", "c"),
        "a__b__c",
    ),
    "stem": (
        [
            MediaClip(sequence="", filename="b.mp4"),
            MediaClip(sequence="b", filename="other.mp4"),
        ],
        ("", ""),
        ("", "b"),
        "b",
    ),
}
"""The clips, the owner of the key, the later entry and the key."""


@pytest.mark.parametrize("case", sorted(_SHARED_KEY))
def test_the_later_entry_of_a_key_is_lost_and_the_owners_frames_stay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    clips, owner, later, key = _SHARED_KEY[case]
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, clips)
    _install_fake_extract(monkeypatch)
    params = ExtractFramesParams(n_frames=2, method="uniform")

    run_id = extract_frames(ds, params, execution_id="BOTH")

    both = read_run(run_log_dir(ds.base_dir), "BOTH")
    assert both is not None
    assert both["status"] == "finished"
    assert (both["entries_failed"], both["entries_written"]) == (1, 1)
    (error,) = read_entry_errors(run_log_dir(ds.base_dir), "BOTH")["items"]
    assert error["key"] == key
    assert f"{later!r} shares the output name {key} with {owner!r}" in error["message"]
    frames = frames_run_root(ds, "uniform", run_id) / key
    before = (tree_snapshot(frames), _frames_rows(ds, run_id))

    with pytest.raises(AllEntriesFailed):
        _ = extract_frames(
            ds, params, scope=Scope(entries=[later]), overwrite=True, execution_id="ONE"
        )

    (error,) = read_entry_errors(run_log_dir(ds.base_dir), "ONE")["items"]
    assert f"{later!r} shares the output name {key} with {owner!r}" in error["message"]
    assert (tree_snapshot(frames), _frames_rows(ds, run_id)) == before


def _frames_rows(ds: Dataset, run_id: str) -> str:
    return frames_index(frames_index_path(ds, "uniform")).read(run_id=run_id).to_csv()
