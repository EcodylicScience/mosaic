"""The tracks pass moves a variant to the camera that it was read from.

A variant made before a run named its camera has rows on entries of several cameras
under an id with no camera term. ``mosaic reconcile`` moves such a variant, its
working root and its run rows to the id that a run naming the camera mints, and the
feature runs over it follow. A variant that no single camera explains stays at its id
and is reported for another tracking run per camera.
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.behavior.feature_library.temporal_stacking import TemporalStackingFeature
from mosaic.behavior.visualization_library.egocentric_crop import EgocentricCrop
from mosaic.core.annotations.behavior_events import (
    BehaviorEventSet,
    BehaviorIndividual,
    BehaviorSequence,
)
from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline import (
    reconcile,
    reconcile_features,
    reconcile_moves,
    reconcile_renames,
    reconcile_variants,
    run_log_renames,
)
from mosaic.core.pipeline._utils import hash_params
from mosaic.core.pipeline.graph import (
    FileFailureStore,
    Recipe,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.identity_scheme import (
    read_identity_scheme,
    write_identity_scheme,
)
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.index_csv import IndexCSV
from mosaic.core.pipeline.inventory import params as inventory_params
from mosaic.core.pipeline.inventory.params import RunParamsRead
from mosaic.core.pipeline.iteration import yield_sequences
from mosaic.core.pipeline.label_series import LabelRevisionRef
from mosaic.core.pipeline.markers import read_phase_marker, write_phase_marker
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.reconcile import (
    ReconcileFinding,
    ReconcileReport,
    ReconcileState,
    ReconcileStopped,
)
from mosaic.core.pipeline.reconcile_moves import (
    MoveRecord,
    RunReading,
    VariantEntries,
    delete_move_record,
    move_record_path,
    pending_moves,
    reading_of_move,
    write_move_record,
)
from mosaic.core.pipeline.rename_history import (
    RenameHistory,
    read_rename_history,
    rename_history_path,
)
from mosaic.core.pipeline.run import AllEntriesFailed, load_values, run_feature
from mosaic.core.pipeline.run_commands import camera_run_clause
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS
from mosaic.core.pipeline.tracks_identity import (
    read_tracks_variant,
    tracks_run_id,
    write_tracks_variant,
)
from mosaic.core.pipeline.tracks_index import AmbiguousTracksVariant
from mosaic.core.pipeline.types import GroundTruthLabelsSource, Result, TracksColumn
from mosaic.core.pipeline.variant_sidecar import TRACKS_IDENTITY_SCHEME
from mosaic.core.scope import Scope
from mosaic.runlog import (
    JsonlRunLog,
    RunLogSnapshot,
    append_to_ended_log,
    read_run,
    read_runs_by_run_id,
    run_log_dir,
    run_log_path,
)
from mosaic.tracking import reconcile_runs, register_ops
from mosaic.tracking.reconcile_runs import TrackingReconciler
from tests.helpers import (
    BROKEN_LINKS,
    GROOM,
    JOIN_STEPS,
    REVISION_ETHOGRAM,
    TRACKER_RUNS,
    FakeLitpose,
    FakeSleap,
    FakeTrex,
    FakeUltralytics,
    JoinAlpha,
    JoinBeta,
    JoinConsumer,
    MediaClip,
    PreCameraEntry,
    add_tracks_table,
    assert_no_run_names_a_gone_directory,
    assert_tree_unchanged,
    broken_link,
    install_fake_localizer,
    install_fake_point_inference,
    install_fake_pose_inference,
    invoke_ok,
    latest_events,
    make_dataset,
    make_logs_unwritable,
    old_merged_run,
    registered_features,
    result_run_root,
    scored_event,
    set_tracks_cell,
    shift_feature_run,
    shift_tracks_variant,
    summary_cells,
    take_link_offline,
    track_table,
    tree_snapshot,
    write_media_index,
    write_pre_camera_variant,
    write_revision,
    write_two_camera_entry,
)

register_ops()

_SETTINGS: Mapping[str, object] = {"confidence": 0.5}
_CAMERAS = ("left", "right")
_VERSIONS = {"infer-pose": "0.5"}
"""The version of each producer whose first versions tell no camera."""


@dataclass(frozen=True)
class _Variant:
    """A variant that names no camera, and the id that a camera of it mints."""

    ds: Dataset
    kind: str
    old: str
    version: str

    def settings(self, camera: str) -> dict[str, object]:
        return {**_SETTINGS, "camera": camera}

    def named(self, camera: str) -> str:
        return tracks_run_id(self.kind, self.version, self.settings(camera))

    def tracks(self, run_id: str) -> Path:
        return self.ds.get_root("tracks") / run_id

    def work(self, run_id: str) -> Path:
        return self.ds.get_root(self.kind) / run_id

    def track(self, camera: str, *sequences: str) -> str:
        """Write what a run naming *camera* records of *sequences*."""
        run_id = self.named(camera)
        _ = write_tracks_variant(
            self.ds.get_root("tracks"),
            run_id,
            self.kind,
            self.version,
            self.settings(camera),
        )
        for sequence in sequences:
            add_tracks_table(
                self.ds,
                run_id,
                track_table("", sequence, n_rows=4),
                producer_run_id=run_id,
                camera=camera,
            )
        # The table helper records a converter as the producer.
        path = self.ds.get_root("tracks") / "index.csv"
        frame = _csv(path)
        frame.loc[frame["run_id"] == run_id, "producer"] = self.kind
        frame.to_csv(path, index=False)
        return run_id


def _dataset(
    base: Path, multiple: Sequence[str] = ("seq_a", "seq_b"), single: str = ""
) -> Dataset:
    """Entries of the cameras ``left`` and ``right``, and one of a lone camera."""
    ds = make_dataset(base)
    _index_media(ds, multiple, single)
    return ds


def _index_media(
    ds: Dataset,
    multiple: Sequence[str],
    single: str = "",
    cameras: Sequence[str] = _CAMERAS,
) -> None:
    clips = [
        MediaClip(
            sequence=sequence,
            camera=camera,
            filename=f"{sequence}-{camera}.mp4",
            video_uuid=f"{sequence}-{camera}",
            frame_count=4,
        )
        for sequence in multiple
        for camera in cameras
    ]
    if single:
        clips.append(
            MediaClip(
                sequence=single,
                camera="left",
                filename=f"{single}-left.mp4",
                video_uuid=f"{single}-left",
                frame_count=4,
            )
        )
    write_media_index(ds, clips)


def _variant(
    ds: Dataset,
    read: Mapping[str, str | None],
    kind: str = "trex",
    **entry: str | bool,
) -> _Variant:
    """A variant of the entries of *read*, each read from the camera it maps to.

    ``None`` records an export in the working directory, which names no camera.
    """
    version = _VERSIONS.get(kind, "0.1")
    media = ds.get_root("media_raw")
    entries = [
        PreCameraEntry(
            sequence=sequence,
            video=None if camera is None else media / f"{sequence}-{camera}.mp4",
            video_uid="" if camera is None else f"{sequence}-{camera}",
            swept=bool(entry.get("swept", False)),
            composition=str(entry["composition"]) if "composition" in entry else None,
        )
        for sequence, camera in read.items()
    ]
    old = write_pre_camera_variant(
        ds, kind, entries, settings=_SETTINGS, version=version
    )
    return _Variant(ds, kind, old, version)


def _csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _tracks_rows(ds: Dataset, run_id: str) -> pd.DataFrame:
    frame = _csv(ds.get_root("tracks") / "index.csv")
    return frame[frame["run_id"] == run_id]


def _found(report: ReconcileReport, key: str) -> list[ReconcileFinding]:
    return [finding for finding in report.findings if finding.key == key]


def _the(report: ReconcileReport, old: str) -> ReconcileFinding:
    """The tracks finding of the variant *old*."""
    (finding,) = [f for f in _found(report, "tracks") if f.old_address == old]
    return finding


def _speed(ds: Dataset, tracks_run_id: str | None = None) -> str:
    run_id = run_feature(ds, SpeedAngvel(), tracks_run_id=tracks_run_id).run_id
    assert run_id is not None
    return run_id


def _speed_ids(ds: Dataset) -> set[str]:
    path = feature_index_path(ds, "speed-angvel__from__tracks")
    return {str(run_id) for run_id in feature_index(path).read()["run_id"]}


# --- a move ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "read", "camera", "route"),
    [
        ("trex", "right", "right", "tracker_rows"),
        ("ultralytics", "right", "right", "tracker_rows"),
        ("infer-pose", "right", "right", "infer_marker"),
        ("trex", None, "left", "first_camera"),
        ("ultralytics", None, "left", "first_camera"),
        ("infer-pose", None, "left", "first_camera"),
    ],
)
def test_a_variant_moves_with_its_run_to_the_camera_that_it_read(
    tmp_path: Path, kind: str, read: str | None, camera: str, route: str
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": read, "seq_b": read}, kind)
    old, new = variant.old, variant.named(camera)
    tables = {path.name for path in variant.tracks(old).glob("*.parquet")}

    dry = ds.reconcile()
    report = ds.reconcile(apply=True)

    assert dry.errors == report.errors == ()
    for found, action in ((dry, "none"), (report, "relocated")):
        finding = _the(found, old)
        assert finding.verdict == "identity_shift_relocatable"
        assert (finding.new_address, finding.action) == (new, action)
        assert f"{route}: 2" in finding.reason
        assert [f.new_address for f in _found(found, "tracking")] == [new]
    assert not variant.tracks(old).exists()
    assert not variant.work(old).exists()
    assert {path.name for path in variant.tracks(new).glob("*.parquet")} == tables
    sidecar = read_tracks_variant(ds.get_root("tracks"), new)
    assert sidecar is not None
    assert sidecar.params == variant.settings(camera)

    rows = _tracks_rows(ds, new)
    assert list(rows["sequence"]) == ["seq_a", "seq_b"]
    assert _tracks_rows(ds, old).empty
    for _, row in rows.iterrows():
        assert (row["camera"], row["producer_run_id"]) == (camera, new)
        assert ds.resolve_path(row["abs_path"]).is_file()
        assert ds.resolve_path(row["source_abs_path"]) == (
            variant.work(new).resolve() / row["sequence"] / "output.bin"
        )
        assert ds.resolve_path(row["source_abs_path"]).is_file()
    for sequence in ("seq_a", "seq_b"):
        for phase in TRACKING_ROOTS[kind].phases:
            marker = read_phase_marker(variant.work(new) / sequence, phase)
            assert marker is not None and marker.run_id == new
    if TRACKING_ROOTS[kind].retention == "tracker":
        runs = _csv(ds.get_root(kind) / "index.csv")
        assert set(runs["run_id"]) == {new}
        assert set(runs["camera"]) == {camera}
    assert pending_moves(ds.base_dir) == []


def test_a_camera_move_records_the_tracks_rename_alone(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert [
        (entry.kind, entry.storage, entry.old_run_id, entry.new_run_id)
        for entry in read_rename_history(ds.base_dir).entries
    ] == [("tracks", "", variant.old, variant.named("right"))]


def test_a_feature_follows_the_moved_variant_and_a_rerun_reuses_it(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path / "ds")
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    old_run = _speed(ds, variant.old)

    report = ds.reconcile(apply=True)

    (finding,) = _found(report, "features")
    assert (finding.old_address, finding.verdict, finding.action) == (
        old_run,
        "identity_shift_relocatable",
        "relocated",
    )
    assert _speed_ids(ds) == {finding.new_address}
    assert _speed(ds) == finding.new_address != old_run

    fresh = _dataset(tmp_path / "fresh")
    made = _Variant(fresh, variant.kind, variant.old, variant.version)
    _ = made.track("right", "seq_a", "seq_b")
    assert _speed(fresh) == finding.new_address


def test_a_second_pass_reports_every_artifact_current_and_writes_nothing(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    _ = _speed(ds, variant.old)
    _ = ds.reconcile(apply=True)
    artifacts = [ds.get_root(name) for name in ("tracks", "trex", "features")]
    before = [tree_snapshot(root) for root in artifacts]

    report = ds.reconcile(apply=True)

    assert report.errors == () and not report.changed
    assert {finding.key for finding in report.findings} == {"tracks", "features"}
    for root, snapshot in zip(artifacts, before, strict=True):
        assert_tree_unchanged(root, snapshot)


def test_a_moved_variant_takes_the_current_scheme(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    path = variant.tracks(variant.old) / "params.json"
    data = json.loads(path.read_text())
    _ = path.write_text(json.dumps({**data, "identity_scheme": "1"}))

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    sidecar = read_tracks_variant(ds.get_root("tracks"), variant.named("right"))
    assert sidecar is not None
    assert sidecar.identity_scheme == TRACKS_IDENTITY_SCHEME


@pytest.mark.parametrize(
    ("before", "separator"), [("/elsewhere/ds", "/"), ("D:\\ds", "\\")]
)
def test_a_cell_written_on_another_host_follows_what_it_names(
    tmp_path: Path, before: str, separator: str
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    index_path = ds.get_root("tracks") / "index.csv"

    def foreign(*parts: str) -> str:
        return separator.join((before, *parts))

    frame = _csv(index_path)
    frame["source_abs_path"] = [
        foreign("_tracking", "trex", variant.old, "seq_a", "output.bin"),
        foreign("tracks", variant.old, "seq_b.parquet"),
    ]
    frame.to_csv(index_path, index=False)

    _ = ds.reconcile(apply=True, only=("tracks",))

    new = variant.named("right")
    work, table = _tracks_rows(ds, new)["source_abs_path"]
    assert ds.resolve_path(work) == variant.work(new).resolve() / "seq_a/output.bin"
    assert ds.resolve_path(table) == variant.tracks(new).resolve() / "seq_b.parquet"


# --- a variant that stays ---------------------------------------------------------


@pytest.mark.parametrize("case", ["two-cameras", "changed-media"])
def test_a_variant_of_no_one_camera_is_to_be_tracked_again(
    tmp_path: Path, case: str
) -> None:
    ds = _dataset(tmp_path)
    if case == "two-cameras":
        variant = _variant(ds, {"seq_a": "left", "seq_b": "right"})
    else:
        variant = _variant(
            ds, {"seq_a": None, "seq_b": None}, swept=True, composition="other-media"
        )
    run_id = _speed(ds, variant.old)
    artifacts = [ds.get_root(name) for name in ("tracks", "trex", "features")]
    before = [tree_snapshot(root) for root in artifacts]

    # A pass over every kind also prunes the run rows of a swept working root.
    report = ds.reconcile(apply=True, only=("tracks", "features"))

    assert report.errors == ()
    finding = _the(report, variant.old)
    assert (finding.verdict, finding.action) == ("identity_shift_recompute", "reported")
    assert finding.new_address == variant.old
    assert camera_run_clause("trex") in finding.reason
    (feature,) = _found(report, "features")
    assert (feature.old_address, feature.verdict) == (run_id, "ok")
    assert _found(report, "tracking") == []
    for root, snapshot in zip(artifacts, before, strict=True):
        assert_tree_unchanged(root, snapshot)


def test_a_mixed_variant_is_current_once_its_entries_are_tracked_per_camera(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, ["seq_a"], "solo")
    variant = _variant(ds, {"seq_a": "left", "solo": "left"})
    kept = [variant.tracks(variant.old), variant.work(variant.old)]
    before = [tree_snapshot(root) for root in kept]

    first = _the(ds.reconcile(apply=True), variant.old)
    assert (first.verdict, first.new_address) == (
        "identity_shift_recompute",
        variant.old,
    )
    _ = variant.track("left", "seq_a")
    half = _the(ds.reconcile(apply=True), variant.old)
    assert half.verdict == "identity_shift_recompute"
    _ = variant.track("right", "seq_a")
    report = ds.reconcile(apply=True)

    assert report.errors == ()
    finding = _the(report, variant.old)
    assert finding.verdict == "ok"
    assert finding.reason == (
        "every multi-camera entry is tracked per camera by the same recipe"
    )
    assert list(_tracks_rows(ds, variant.old)["camera"]) == ["", ""]
    for root, snapshot in zip(kept, before, strict=True):
        assert_tree_unchanged(root, snapshot)


def test_a_variant_whose_camera_is_known_moves_beside_runs_of_a_later_version(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"}, swept=True)
    for camera in _CAMERAS:
        _ = replace(variant, version="0.2").track(camera, "seq_a", "seq_b")

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    finding = _the(report, variant.old)
    assert (finding.verdict, finding.new_address, finding.action) == (
        "identity_shift_relocatable",
        variant.named("right"),
        "relocated",
    )


def test_a_variant_of_no_one_camera_is_current_once_a_later_version_tracked_it(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "left", "seq_b": "right"})
    for camera in _CAMERAS:
        _ = replace(variant, version="0.2").track(camera, "seq_a", "seq_b")

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert _the(report, variant.old).verdict == "ok"
    assert variant.tracks(variant.old).is_dir()


def test_a_record_that_does_not_reproduce_its_id_moves_no_variant(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    path = variant.tracks(variant.old) / "params.json"
    data = json.loads(path.read_text())
    data["params"]["confidence"] = 0.9
    _ = path.write_text(json.dumps(data))

    report = ds.reconcile(apply=True)

    assert _the(report, variant.old).verdict == "unresolvable_pre_provenance"
    assert variant.tracks(variant.old).is_dir()
    assert variant.work(variant.old).is_dir()
    assert _found(report, "tracking") == []


# --- a target that is taken -----------------------------------------------------------


@pytest.mark.parametrize("others", [False, True], ids=["one-camera", "all-cameras"])
def test_a_run_of_the_same_recipe_supersedes_the_variant(
    tmp_path: Path, others: bool
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    run_id = _speed(ds, variant.old)
    new = variant.track("right", "seq_a", "seq_b")
    if others:
        _ = variant.track("left", "seq_a", "seq_b")

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    finding = _the(report, variant.old)
    assert finding.verdict == ("ok" if others else "identity_shift_recompute")
    assert finding.new_address == variant.old
    assert new in finding.reason and "'right'" in finding.reason
    assert (camera_run_clause("trex") in finding.reason) is not others
    assert [(f.old_address, f.verdict) for f in _found(report, "features")] == [
        (run_id, "ok")
    ]
    assert variant.tracks(variant.old).is_dir()
    assert variant.work(variant.old).is_dir()
    assert pending_moves(ds.base_dir) == []


@pytest.mark.parametrize("apply", [False, True])
def test_a_target_of_another_recipe_is_an_error(tmp_path: Path, apply: bool) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    _ = _speed(ds, variant.old)
    new = variant.named("right")
    _ = write_tracks_variant(
        ds.get_root("tracks"), new, variant.kind, variant.version, {"confidence": 0.1}
    )

    report = ds.reconcile(apply=apply)

    (error,) = report.errors
    assert str(variant.tracks(new)) in error
    assert _the(report, variant.old).verdict == "identity_shift_recompute"
    (feature,) = _found(report, "features")
    assert feature.verdict == "identity_shift_recompute"
    assert variant.tracks(variant.old).is_dir()
    assert variant.work(variant.old).is_dir()
    assert pending_moves(ds.base_dir) == []


@pytest.mark.parametrize("kind", ["trex", "infer-pose"])
def test_a_half_written_run_is_an_error_until_its_variant_is_written(
    tmp_path: Path, kind: str
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"}, kind)
    new = variant.named("right")
    variant.work(new).mkdir()

    report = ds.reconcile(apply=True)

    (error,) = report.errors
    assert str(variant.work(new)) in error
    assert camera_run_clause(kind, "right") in error
    assert _the(report, variant.old).verdict == "identity_shift_recompute"
    assert variant.tracks(variant.old).is_dir()
    with pytest.raises(
        ReconcileStopped, match=re.escape(camera_run_clause(kind, "right"))
    ):
        _ = ds.reconcile(apply=True, stop_on_error=True)

    _ = variant.track("right")
    later = ds.reconcile(apply=True)

    assert later.errors == ()
    assert new in _the(later, variant.old).reason


# --- without the pass over the working roots ---------------------------------------


def test_no_variant_moves_while_the_tracking_pass_is_not_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    factories: dict[str, object] = vars(reconcile)["_FACTORIES"]
    monkeypatch.delitem(factories, "tracking")
    before = tree_snapshot(ds.get_root("tracks"))

    for apply in (False, True):
        report = ds.reconcile(apply=apply)
        (error,) = report.errors
        assert variant.old in error
        assert "mosaic.tracking.register_ops()" in error
        assert _found(report, "tracks") == []
    with pytest.raises(ReconcileStopped, match="register_ops"):
        _ = ds.reconcile(apply=True, stop_on_error=True)

    assert_tree_unchanged(ds.get_root("tracks"), before)
    assert pending_moves(ds.base_dir) == []


# --- a pass that stops ------------------------------------------------------------


def test_the_working_root_is_recorded_before_the_variant_moves(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    recorded: list[list[str]] = []

    def denied(source: str, destination: str) -> str:
        del source, destination
        recorded.append([record.key for record in pending_moves(ds.base_dir)])
        raise OSError("No space left")

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_variants.shutil, "move", denied)
        failed = ds.reconcile(apply=True, only=("tracks",))

    assert recorded == [["tracking", "tracks"]]
    assert len(failed.errors) == 1
    assert variant.tracks(variant.old).is_dir()
    assert variant.work(variant.old).is_dir()

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert variant.work(variant.named("right")).is_dir()
    assert pending_moves(ds.base_dir) == []


def test_a_stop_before_the_tracking_pass_is_finished_by_the_next_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    old_run = _speed(ds, variant.old)

    def killed(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(TrackingReconciler, "reconcile", killed)
        with pytest.raises(KeyboardInterrupt):
            _ = ds.reconcile(apply=True)
    (record,) = pending_moves(ds.base_dir)
    assert record.key == "tracking" and record.tracks_moved
    assert variant.work(variant.old).is_dir()

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert not variant.work(variant.old).exists()
    (feature,) = _found(report, "features")
    assert (feature.old_address, feature.action) == (old_run, "relocated")
    assert pending_moves(ds.base_dir) == []


def test_a_move_cut_off_before_the_remap_is_resumed_with_its_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    new = variant.named("right")

    def killed(*args: object, **kwargs: object) -> int:
        del args, kwargs
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(IndexCSV, "remap_run_id", killed)
        with pytest.raises(KeyboardInterrupt):
            _ = ds.reconcile(apply=True)
    assert variant.tracks(new).is_dir()
    assert len(_tracks_rows(ds, variant.old)) == 2
    assert [
        (record.key, record.tracks_moved) for record in pending_moves(ds.base_dir)
    ] == [("tracking", False), ("tracks", False)]

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    rows = _tracks_rows(ds, new)
    assert len(rows) == 2
    assert set(rows["camera"]) == {"right"}
    assert set(rows["producer_run_id"]) == {new}
    assert all(ds.resolve_path(cell).is_file() for cell in rows["source_abs_path"])
    sidecar = read_tracks_variant(ds.get_root("tracks"), new)
    assert sidecar is not None and sidecar.params == variant.settings("right")
    assert not variant.work(variant.old).exists()
    assert pending_moves(ds.base_dir) == []


def test_the_move_is_marked_before_its_own_record_is_deleted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})

    def killed(*args: object) -> None:
        del args
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_moves, "delete_move_record", killed)
        with pytest.raises(KeyboardInterrupt):
            _ = ds.reconcile(apply=True)

    records = {record.key: record for record in pending_moves(ds.base_dir)}
    assert sorted(records) == ["tracking", "tracks"]
    assert records["tracking"].tracks_moved
    assert len(_tracks_rows(ds, variant.named("right"))) == 2


def test_a_recorded_move_that_cannot_be_resumed_is_reported_once(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    new = variant.named("right")
    _ = shutil.copytree(variant.tracks(variant.old), variant.tracks(new))
    write_move_record(
        ds,
        MoveRecord(
            key="tracks",
            old_address=variant.old,
            new_address=new,
            index_path=str(ds.get_root("tracks") / "index.csv"),
            old_root=str(variant.tracks(variant.old)),
            new_root=str(variant.tracks(new)),
            params_payload=variant.settings("right"),
        ),
    )

    report = ds.reconcile(apply=True)

    (error,) = report.errors
    assert str(variant.tracks(variant.old)) in error
    assert _found(report, "tracks") == []
    assert len(_tracks_rows(ds, variant.old)) == 2


# --- the command --------------------------------------------------------------------


def test_the_command_moves_the_working_root_with_the_tracks(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    command = ["reconcile", "-m", str(ds.manifest_path), "--only", "tracks", "--json"]

    listed = json.loads(invoke_ok(command).stdout)
    applied = json.loads(invoke_ok([*command, "--apply"]).stdout)

    for report in (listed, applied):
        assert report["errors"] == []
        assert [(f["key"], f["old_address"]) for f in report["findings"]] == [
            ("tracks", variant.old),
            ("tracking", variant.old),
        ]
    assert not variant.work(variant.old).exists()
    assert variant.work(variant.named("right")).is_dir()


# --- the tools --------------------------------------------------------------------


def _tracker_calls(fake: object) -> int:
    """How many entries the fake tool has tracked."""
    if isinstance(fake, FakeLitpose):
        return len(fake.predicted)
    assert isinstance(fake, (FakeSleap, FakeTrex, FakeUltralytics))
    return len(fake.tracked)


_SEQUENCES = ("seq_a", "seq_b")


def _run_before_the_second_camera(
    tmp_path: Path, kind: str, params: dict[str, JsonValue]
) -> tuple[Dataset, str]:
    """Run *kind* with no camera, then index the second camera of each entry."""
    ds = make_dataset(tmp_path / "ds")
    _index_media(ds, _SEQUENCES, cameras=["left"])
    old = run_op(ds, kind, params)
    _index_media(ds, _SEQUENCES)
    return ds, old


@pytest.mark.tracker
@pytest.mark.parametrize("kind", sorted(TRACKER_RUNS))
def test_a_tracker_run_naming_the_camera_reuses_every_moved_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    install, write_params = TRACKER_RUNS[kind]
    fake = install(monkeypatch)
    params = write_params(tmp_path)
    ds, old = _run_before_the_second_camera(tmp_path, kind, params)
    calls = _tracker_calls(fake)
    assert calls == len(_SEQUENCES)
    logs = run_log_dir(ds.base_dir)
    (tracked,) = read_runs_by_run_id(logs, old)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    new = _the(report, old).new_address
    renamed = read_run(logs, tracked["execution_id"])
    assert renamed is not None and renamed["run_id"] == new
    before = tree_snapshot(ds.get_root(kind) / new)
    assert run_op(ds, kind, {**params, "camera": "left"}) == new != old
    assert _tracker_calls(fake) == calls
    outputs = [
        name
        for name, state in tree_snapshot(ds.get_root(kind) / new).items()
        if not state.is_dir and name not in before
    ]
    assert outputs == []
    rows = _tracks_rows(ds, new)
    assert list(rows["sequence"]) == list(_SEQUENCES)
    assert set(rows["camera"]) == {"left"}


_INFER: dict[str, Callable[[pytest.MonkeyPatch], object]] = {
    "infer-localizer": install_fake_localizer,
    "infer-points": install_fake_point_inference,
    "infer-pose": install_fake_pose_inference,
}


@pytest.mark.parametrize("kind", sorted(_INFER))
def test_an_inference_run_naming_the_camera_writes_into_the_moved_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    _ = _INFER[kind](monkeypatch)
    model = tmp_path / "best.pt"
    _ = model.write_bytes(b"weights")
    params: dict[str, JsonValue] = {"model": str(model)}
    ds, old = _run_before_the_second_camera(tmp_path, kind, params)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    new = _the(report, old).new_address
    assert run_op(ds, kind, {**params, "camera": "left"}) == new != old
    assert {path.name for path in ds.get_root(kind).iterdir() if path.is_dir()} == {new}
    rows = _tracks_rows(ds, new)
    assert list(rows["sequence"]) == list(_SEQUENCES)
    assert set(rows["camera"]) == {"left"}
    assert len(_csv(ds.get_root("tracks") / "index.csv")) == len(_SEQUENCES)
    assert not ds.reconcile(apply=True).changed


@pytest.mark.media
def test_a_crop_refused_over_a_blank_row_runs_over_the_moved_one(
    tmp_path: Path, requires_ffmpeg: None
) -> None:
    ds = make_dataset(tmp_path)
    write_two_camera_entry(ds)
    video = ds.get_root("media_raw") / "s" / "left" / "clip0.mp4"
    old = write_pre_camera_variant(
        ds, "trex", [PreCameraEntry("s", video=video)], settings=_SETTINGS
    )
    table = next((ds.get_root("tracks") / old).glob("*.parquet"))
    pd.read_parquet(table).assign(X=30.0, Y=24.0, ANGLE=0.0).to_parquet(table)
    set_tracks_cell(ds, "std_format", "mosaic_v1")

    def crop(run_id: str) -> tuple[str, ...]:
        feature = EgocentricCrop(
            params={
                "crop_size": (64, 48),
                "margin_factor": 1.0,
                "rotate_to_heading": False,
                "center_mode": "xy",
                "target_id": 0,
                "output_mode": "frames",
            }
        )
        return run_feature(ds, feature, tracks_run_id=run_id).failed_entries

    with pytest.raises(AllEntriesFailed):
        _ = crop(old)
    (event,) = latest_events(ds, "entry_error")
    assert "mosaic reconcile" in str(event["error"])

    report = ds.reconcile(apply=True)

    assert crop(_the(report, old).new_address) == ()


def test_a_variant_whose_working_root_was_swept_is_still_moved(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    shutil.rmtree(variant.work(variant.old))

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    rows = _tracks_rows(ds, variant.named("right"))
    assert set(rows["camera"]) == {"right"}
    assert not np.any(
        [ds.resolve_path(cell).exists() for cell in rows["source_abs_path"]]
    )


# --- a move that fails --------------------------------------------------------------


def test_a_move_that_fails_leaves_the_runs_over_the_variant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    before = _speed(ds, variant.old)
    move = shutil.move

    def denied(source: str, destination: str) -> str:
        if Path(source).parent == ds.get_root("tracks").resolve():
            raise PermissionError("the directory is read-only")
        return str(move(source, destination))

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_variants.shutil, "move", denied)
        failed = ds.reconcile(apply=True)

    (error,) = failed.errors
    assert "the directory is read-only" in error
    assert _found(failed, "tracking") == []
    (feature,) = _found(failed, "features")
    assert (feature.verdict, feature.action) == ("identity_shift_recompute", "reported")
    assert variant.old in feature.reason
    assert feature.new_address == before
    assert _speed_ids(ds) == {before}
    assert _speed(ds, variant.old) == before
    assert variant.work(variant.old).is_dir()

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    (feature,) = _found(report, "features")
    assert (feature.old_address, feature.action) == (before, "relocated")
    assert _speed_ids(ds) == {feature.new_address}
    assert pending_moves(ds.base_dir) == []


@pytest.mark.parametrize("passes", [1, 2], ids=["the-move", "and-its-resume"])
def test_a_move_that_fails_after_its_directory_moved_is_finished_with_its_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passes: int
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    before = _speed(ds, variant.old)
    new = variant.named("right")

    def denied(*args: object, **kwargs: object) -> int:
        del args, kwargs
        raise OSError("the index cannot be written")

    with monkeypatch.context() as patch:
        patch.setattr(IndexCSV, "remap_run_id", denied)
        for _ in range(passes):
            failed = ds.reconcile(apply=True)
            (error,) = failed.errors
            assert "the index cannot be written" in error
            assert _found(failed, "tracking") == []
            (feature,) = _found(failed, "features")
            assert feature.verdict == "identity_shift_recompute"

    assert variant.tracks(new).is_dir() and not variant.tracks(variant.old).exists()
    assert _speed_ids(ds) == {before}
    assert variant.work(variant.old).is_dir()
    assert [
        (record.key, record.tracks_moved) for record in pending_moves(ds.base_dir)
    ] == [("tracking", False), ("tracks", False)]

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert len(_tracks_rows(ds, new)) == 2
    assert variant.work(new).is_dir() and not variant.work(variant.old).exists()
    (feature,) = _found(report, "features")
    assert (feature.old_address, feature.action) == (before, "relocated")
    assert _speed_ids(ds) == {feature.new_address}
    assert pending_moves(ds.base_dir) == []


def test_a_move_to_the_current_scheme_that_fails_leaves_the_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path)
    old = f"{tracks_run_id('trex', '0.1', _SETTINGS).rsplit('-', 1)[0]}-0123456789"
    add_tracks_table(ds, old, track_table("", "seq_a", n_rows=4))
    _ = write_tracks_variant(ds.get_root("tracks"), old, "trex", "0.1", _SETTINGS)
    params = ds.get_root("tracks") / old / "params.json"
    record = json.loads(params.read_text())
    record["identity_scheme"] = "an earlier scheme"
    _ = params.write_text(json.dumps(record))
    before = _speed(ds, old)

    def denied(source: str, destination: str) -> str:
        del source, destination
        raise PermissionError("the directory is read-only")

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_variants.shutil, "move", denied)
        failed = ds.reconcile(apply=True)

    assert len(failed.errors) == 1
    assert _speed_ids(ds) == {before}

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert _the(report, old).action == "relocated"
    (feature,) = _found(report, "features")
    assert (feature.old_address, feature.action) == (before, "relocated")


# --- runs over the rows of a linked dataset ------------------------------------------


@dataclass(frozen=True)
class _Linking:
    """A dataset with ``seq_a`` that reads ``seq_c`` of the same variant id by a link."""

    variant: _Variant
    source: _Variant

    @property
    def ds(self) -> Dataset:
        return self.variant.ds

    def speed(self, *sequences: str) -> str:
        """Run over *sequences* of the variant's old id."""
        result = run_feature(
            self.ds,
            SpeedAngvel(),
            scope=Scope(entries=[("", sequence) for sequence in sequences]),
            tracks_run_id=self.variant.old,
        )
        assert result.run_id is not None
        return result.run_id


def _remove_run(ds: Dataset, run_id: str) -> None:
    storage = feature_index_path(ds, "speed-angvel__from__tracks")
    shutil.rmtree(storage.parent / run_id)
    _ = ds.reindex(dry_run=False)


def _linking(tmp_path: Path) -> _Linking:
    source = _dataset(tmp_path / "source", ("seq_c",))
    ds = _dataset(tmp_path / "ds", ("seq_a",))
    linked = _variant(source, {"seq_c": "left"})
    variant = _variant(ds, {"seq_a": "right"})
    assert variant.old == linked.old
    source.save()
    link = DatasetLink(
        id=f"source-{source.uuid}", path=str(source.base_dir), provides=("tracks",)
    )
    _ = ds.add_link(link, save=False)
    ds.save()
    return _Linking(variant, linked)


@pytest.mark.parametrize("source_first", [False, True])
def test_a_run_over_linked_rows_does_not_follow_the_own_variant(
    tmp_path: Path, source_first: bool
) -> None:
    both = _linking(tmp_path)
    linked = both.speed("seq_c")
    if source_first:
        assert both.source.ds.reconcile(apply=True).errors == ()

    dry = both.ds.reconcile()
    report = both.ds.reconcile(apply=True)

    for found in (dry, report):
        assert found.errors == ()
        (feature,) = _found(found, "features")
        assert (feature.old_address, feature.verdict) == (linked, "ok")
    assert _the(report, both.variant.old).action == "relocated"
    assert _speed_ids(both.ds) == {linked}
    assert pending_moves(both.ds.base_dir) == []


@pytest.mark.parametrize("source_first", [False, True])
@pytest.mark.parametrize("calls", [1, 2], ids=["one-call", "two-calls"])
def test_a_run_over_own_and_linked_rows_is_to_be_computed_again(
    tmp_path: Path, source_first: bool, calls: int
) -> None:
    both = _linking(tmp_path)
    if calls == 1:
        mixed = both.speed("seq_a", "seq_c")
    else:
        mixed = both.speed("seq_a")
        assert both.speed("seq_c") == mixed
    if source_first:
        assert both.source.ds.reconcile(apply=True).errors == ()

    dry = both.ds.reconcile()
    report = both.ds.reconcile(apply=True)

    for found in (dry, report):
        assert found.errors == ()
        (feature,) = _found(found, "features")
        assert (feature.old_address, feature.verdict) == (
            mixed,
            "identity_shift_recompute",
        )
        assert "through a link" in feature.reason
        assert both.variant.old in feature.reason
    assert _speed_ids(both.ds) == {mixed}

    fresh = _speed(both.ds)
    again = both.ds.reconcile(apply=True)

    # The run that reads the moved rows under their new id is current.
    verdicts = {f.old_address: f.verdict for f in _found(again, "features")}
    assert verdicts == {mixed: "identity_shift_recompute", fresh: "ok"}
    assert [record.key for record in pending_moves(both.ds.base_dir)] == ["tracking"]

    _remove_run(both.ds, mixed)
    assert both.ds.reconcile(apply=True).errors == ()
    assert pending_moves(both.ds.base_dir) == []


_OLD, _NEW, _OTHER = "trex.0.1-00000000aa", "trex.0.1-00000000bb", "trex.0.1-00000000cc"
_ELSEWHERE = "trex.0.1-00000000dd"


@dataclass(frozen=True)
class _Reads:
    """A run that names ``_OLD``, and the rows of its entries.

    ``again`` are the own rows of ``_OLD`` written after the move, and ``own`` the
    own rows of ``_NEW``.
    """

    entries: str
    own: str = ""
    again: str = ""
    linked: Mapping[str, str] = field(default_factory=dict[str, str])
    other: str = ""
    names: str = ""
    links_read: bool = True
    earlier: bool = False


def _entries(sequences: str) -> set[tuple[str, str]]:
    return {("", sequence) for sequence in sequences}


@pytest.mark.parametrize(
    ("reads", "expected"),
    [
        (_Reads("a", again="a", own="b"), "later"),
        (_Reads("ac", again="a", own="b", linked={"c": _OLD}), "later"),
        (_Reads("ab", again="a", own="b", names=_NEW), "later"),
        (_Reads("ab", again="a", own="b"), "shared"),
        (_Reads("a", again="a", own="a"), "shared"),
        (_Reads("a", own="a", linked={"a": _OLD}, earlier=True), "shared"),
        (_Reads("a", own="a", linked={"a": _OLD}), "before"),
        (_Reads("a", own="a"), "before"),
        (_Reads("a", own="a", links_read=False), "before"),
        (_Reads("ac", own="a"), "before"),
        (_Reads("a", own="a", again="b"), "before"),
        (_Reads("ac", own="a", links_read=False), "undecided"),
        (_Reads("ac", own="a", linked={"c": _OLD}), "mixed"),
        (_Reads("ac", own="a", again="b", linked={"c": _OLD}), "mixed"),
        (_Reads("ac", own="a", linked={"c": _ELSEWHERE}), "mixed"),
        (_Reads("ac", own="a", linked={"c": "trex.0.2-00000000dd"}), "before"),
        (_Reads("ac", own="a", linked={"c": "sleap.0.1-00000000dd"}), "before"),
        (_Reads("c", own="a", linked={"c": _OLD}), "linked"),
        (_Reads("c", own="a", again="b", linked={"c": _OLD}), "linked"),
        (_Reads("ac", own="a", linked={"c": _OLD}, names=_NEW), "linked"),
        (_Reads("a", own="a", linked={"a": _OLD}, names=_NEW), "linked"),
        (_Reads("c", own="a"), "unplaced"),
        (_Reads("c", own="a", again="b"), "unplaced"),
        (_Reads("ac", own="a", names=_NEW), "unplaced"),
        (_Reads("", own="a"), "unplaced"),
        (_Reads("c", own="a", links_read=False), "undecided"),
        (_Reads("ac", own="a", names=_NEW, links_read=False), "undecided"),
        (_Reads("ab", own="a", other="b", names=_OTHER, links_read=False), "before"),
        (
            _Reads("ab", own="a", other="b", linked={"b": _OLD}, names=_OTHER),
            "mixed",
        ),
        (
            _Reads("ab", own="a", other="b", linked={"b": _ELSEWHERE}, names=_OTHER),
            "before",
        ),
        (_Reads("ac", own="a", linked={"c": _OTHER}, names=_OTHER), "before"),
    ],
)
def test_which_rows_a_run_over_a_moved_variant_read(
    tmp_path: Path, reads: _Reads, expected: RunReading
) -> None:
    ds = make_dataset(tmp_path)
    own = {_NEW: _entries(reads.own), _OTHER: _entries(reads.other)}
    (ds.get_root("tracks") / _NEW).mkdir(parents=True)
    if reads.again:
        own[_OLD] = _entries(reads.again)
        (ds.get_root("tracks") / _OLD).mkdir()
        (ds.get_root("tracks") / _OLD / "table.parquet").touch()
    variants = VariantEntries(
        own=own,
        linked={("", sequence): {run} for sequence, run in reads.linked.items()},
        links_read=reads.links_read,
    )
    named = [_OLD, *([reads.names] if reads.names else [])]

    reading = reading_of_move(
        ds,
        variants,
        _OLD,
        _NEW,
        named,
        _entries(reads.entries),
        earlier=reads.earlier,
    )

    assert reading == expected


@pytest.mark.parametrize("mid_move", [False, True])
def test_the_rows_of_the_old_id_are_the_ones_that_move(
    tmp_path: Path, mid_move: bool
) -> None:
    ds = make_dataset(tmp_path)
    (ds.get_root("tracks") / (_NEW if mid_move else _OLD)).mkdir(parents=True)
    variants = VariantEntries(own={_OLD: _entries("a")})

    reading = reading_of_move(ds, variants, _OLD, _NEW, [_OLD], _entries("a"))

    assert reading == "before"


def test_a_failed_move_leaves_a_run_over_linked_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    both = _linking(tmp_path)
    linked = both.speed("seq_c")

    def denied(source: str, destination: str) -> str:
        del source, destination
        raise PermissionError("the directory is read-only")

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_variants.shutil, "move", denied)
        failed = both.ds.reconcile(apply=True)

    assert len(failed.errors) == 1
    assert _speed_ids(both.ds) == {linked}

    (feature,) = _found(both.ds.reconcile(apply=True), "features")
    assert (feature.old_address, feature.verdict) == (linked, "ok")


def test_an_own_row_that_hides_a_linked_one_is_the_row_that_a_run_read(
    tmp_path: Path,
) -> None:
    both = _linking(tmp_path)
    source = both.source.ds
    _index_media(source, ("seq_a",))
    add_tracks_table(source, both.source.old, track_table("", "seq_a", n_rows=4))
    before = both.speed("seq_a")

    report = both.ds.reconcile(apply=True)

    (feature,) = _found(report, "features")
    assert (feature.old_address, feature.action) == (before, "relocated")


@pytest.mark.parametrize("sequences", [("seq_c",), ("seq_a", "seq_c")])
def test_a_run_over_rows_of_an_unreachable_link_waits_for_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], sequences: tuple[str, ...]
) -> None:
    both = _linking(tmp_path)
    before = both.speed(*sequences)
    away = take_link_offline(both.ds)

    report = away.reconcile(apply=True)

    (feature,) = _found(report, "features")
    assert (feature.old_address, feature.verdict) == (before, "ok")
    assert _speed_ids(away) == {before}
    waiting = [line for line in capsys.readouterr().err.splitlines() if before in line]
    assert len(waiting) == 1 and "link" in waiting[0]
    # The move stays recorded for a pass that reads the link.
    assert [record.key for record in pending_moves(away.base_dir)] == ["tracking"]


def test_a_run_over_own_rows_alone_does_not_wait_for_a_link(tmp_path: Path) -> None:
    both = _linking(tmp_path)
    before = both.speed("seq_a")
    away = take_link_offline(both.ds)

    report = away.reconcile(apply=True)

    (feature,) = _found(report, "features")
    assert (feature.old_address, feature.action) == (before, "relocated")
    assert pending_moves(away.base_dir) == []


# --- the run rows that tell a variant's camera -----------------------------------------


@pytest.mark.parametrize("fails", [False, True], ids=["mixed", "failed-move"])
def test_a_full_pass_keeps_the_run_rows_that_tell_an_undecided_camera(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fails: bool,
) -> None:
    ds = _dataset(tmp_path)
    read = {"seq_a": "right", "seq_b": "right" if fails else "left"}
    variant = _variant(ds, read, swept=True)
    index = ds.get_root("trex") / "index.csv"

    def denied(source: str, destination: str) -> str:
        del source, destination
        raise PermissionError("the directory is read-only")

    with monkeypatch.context() as patch:
        if fails:
            patch.setattr(reconcile_variants.shutil, "move", denied)
        first = ds.reconcile(apply=True)

    assert first.pruned == {}
    assert len(_csv(index)) == 2
    printed = capsys.readouterr().err
    assert str(index) in printed and variant.old in printed

    second = ds.reconcile(apply=True)

    finding = _the(second, variant.old)
    if fails:
        assert finding.new_address == variant.named("right")
        assert "tracker_rows: 2" in finding.reason
        # The camera is in the rows of the moved variant, so its run rows may go.
        assert list(second.pruned.values()) == [2]
    else:
        assert finding == _the(first, variant.old)
        assert second.pruned == {}


def test_a_mixed_variant_that_a_later_version_resolves_keeps_its_run_rows(
    tmp_path: Path,
) -> None:
    """Without the rows, each entry would read as made from its first camera."""
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "left"}, swept=True)
    for camera in _CAMERAS:
        _ = replace(variant, version="0.2").track(camera, "seq_a", "seq_b")
    index = ds.get_root("trex") / "index.csv"

    for _ in range(2):
        report = ds.reconcile(apply=True)

        assert report.errors == ()
        assert report.pruned == {}
        assert len(_csv(index)) == 2
        finding = _the(report, variant.old)
        assert (finding.verdict, finding.action) == ("ok", "reported")
        assert variant.tracks(variant.old).is_dir()


def test_a_dry_run_counts_the_run_rows_that_apply_would_drop(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = _variant(ds, {"seq_a": "right", "seq_b": "right"}, swept=True)

    dry = ds.reconcile()
    report = ds.reconcile(apply=True)

    assert list(dry.pruned.values()) == list(report.pruned.values()) == [2]


@pytest.mark.parametrize("later", [False, True], ids=["alone", "tracked-later"])
@pytest.mark.parametrize("apply", [False, True])
def test_a_reindex_names_the_variants_whose_camera_record_it_drops(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], apply: bool, later: bool
) -> None:
    """Runs of a later version leave the camera of the variant to its records."""
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "left"}, swept=True)
    if later:
        for camera in _CAMERAS:
            _ = replace(variant, version="0.2").track(camera, "seq_a", "seq_b")
    index = ds.get_root("trex") / "index.csv"

    dropped = ds.reindex(dry_run=not apply)

    assert dropped == {str(index): 2}
    (line,) = capsys.readouterr().err.splitlines()
    assert variant.old in line
    assert "mosaic reconcile --apply" in line
    assert "only while the records exist" in line


@pytest.mark.parametrize("apply", [False, True])
def test_a_sweep_names_the_variants_whose_camera_record_it_deletes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], apply: bool
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "left"})
    for sequence in ("seq_a", "seq_b"):
        work = variant.work(variant.old) / sequence
        for phase in TRACKING_ROOTS["trex"].phases:
            marker = read_phase_marker(work, phase)
            assert marker is not None
            write_phase_marker(
                work,
                marker.model_copy(update={"completed_at": "2020-01-01T00:00:00+00:00"}),
            )

    report = ds.sweep_tracking(
        apply=apply, roots=["trex"], retention_overrides={"tracker": 0}
    )

    assert len(report.of("complete_aged")) == 2
    (line,) = capsys.readouterr().err.splitlines()
    assert variant.old in line
    assert "mosaic reconcile --apply" in line


def test_a_reindex_of_a_variant_that_names_its_camera_is_silent(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    assert ds.reconcile(apply=True).errors == ()
    shutil.rmtree(variant.work(variant.named("right")))
    _ = capsys.readouterr()

    dropped = ds.reindex(dry_run=False)

    assert list(dropped.values()) == [2]
    assert capsys.readouterr().err == ""


# --- a target with no tracks -------------------------------------------------------------


@pytest.mark.parametrize("later", [False, True], ids=["alone", "tracked-later"])
@pytest.mark.parametrize("working_root", [False, True])
@pytest.mark.parametrize("kind", ["trex", "infer-pose"])
def test_a_target_without_tracks_is_to_be_filled_or_removed(
    tmp_path: Path, working_root: bool, later: bool, kind: str
) -> None:
    """Runs of a later version put no tracks in the target."""
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"}, kind)
    new = variant.track("right")
    if later:
        for camera in _CAMERAS:
            _ = replace(variant, version="0.9").track(camera, "seq_a", "seq_b")
    if working_root:
        variant.work(new).mkdir()

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    finding = _the(report, variant.old)
    assert (finding.verdict, finding.new_address) == (
        "identity_shift_recompute",
        variant.old,
    )
    assert "superseded" not in finding.reason
    assert "has no tracks" in finding.reason
    assert camera_run_clause(kind, "right") in finding.reason
    assert str(variant.tracks(new)) in finding.reason
    assert (str(variant.work(new)) in finding.reason) is working_root

    shutil.rmtree(variant.tracks(new))
    if working_root:
        shutil.rmtree(variant.work(new))
    assert _the(ds.reconcile(apply=True), variant.old).action == "relocated"


def _leave_rows(variant: _Variant, *, copies: bool = False) -> None:
    """Leave the index rows of a deleted run of the camera ``right``.

    Under *copies* the tracks files of that run were copied out of its directory
    first, and its rows name the copies.
    """
    ds = variant.ds
    new = variant.track("right", "seq_a", "seq_b")
    if variant.kind == "trex":
        index = ds.get_root("trex") / "index.csv"
        rows = _csv(index)
        left = rows[rows["run_id"] == variant.old].copy()
        for column in left.columns:
            left[column] = left[column].str.replace(variant.old, new)
        left["params_hash"] = "of-the-deleted-run"
        pd.concat([rows, left]).to_csv(index, index=False)
    if copies:
        kept = ds.base_dir / "kept"
        _ = shutil.copytree(variant.tracks(new), kept)
        path = ds.get_root("tracks") / "index.csv"
        rows = _csv(path)
        rows["abs_path"] = rows["abs_path"].str.replace(f"tracks/{new}", "kept")
        rows.to_csv(path, index=False)
    shutil.rmtree(variant.tracks(new))


def _assert_moved_once(variant: _Variant) -> None:
    """Each entry has one row under the new id, and it is the moved one."""
    ds, new = variant.ds, variant.named("right")
    rows = _tracks_rows(ds, new)
    assert sorted(rows["sequence"]) == ["seq_a", "seq_b"]
    assert all(ds.resolve_path(cell).is_file() for cell in rows["abs_path"])
    # The rows of the deleted run name no source.
    assert all(rows["source_abs_path"])
    assert set(rows["camera"]) == {"right"}
    named = [sequence for _, sequence, _ in yield_sequences(ds, run_id=new)]
    assert sorted(named) == ["seq_a", "seq_b"]
    if variant.kind == "trex":
        runs = _csv(ds.get_root("trex") / "index.csv")
        assert sorted(runs["sequence"]) == ["seq_a", "seq_b"]
        assert set(runs["run_id"]) == {new}
        assert set(runs["params_hash"]) == {hash_params(variant.settings("right"))}
        assert set(runs["camera"]) == {"right"}


@pytest.mark.parametrize("kind", ["trex", "infer-pose"])
def test_a_move_drops_the_rows_that_a_deleted_run_left_under_the_new_id(
    tmp_path: Path, kind: str
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"}, kind)
    _leave_rows(variant)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert _the(report, variant.old).action == "relocated"
    _assert_moved_once(variant)
    later = ds.reconcile(apply=True)
    assert (later.errors, later.pruned) == ((), {})
    assert {finding.verdict for finding in later.findings} == {"ok"}
    _assert_moved_once(variant)


def test_a_swept_run_keeps_its_own_rows_and_no_row_of_a_deleted_one(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"}, swept=True)
    shutil.rmtree(variant.work(variant.old))
    _leave_rows(variant)

    report = ds.reconcile(apply=True, only=("tracks", "tracking"))

    assert report.errors == ()
    runs = _csv(ds.get_root("trex") / "index.csv")
    assert sorted(runs["sequence"]) == ["seq_a", "seq_b"]
    assert set(runs["params_hash"]) == {hash_params(variant.settings("right"))}


def test_a_swept_run_keeps_its_moved_rows_when_the_pass_is_repeated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The files of the moved rows are gone, as those of a deleted run are."""
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"}, swept=True)
    shutil.rmtree(variant.work(variant.old))
    write = reconcile_runs.write_move_record

    def killed(ds: Dataset, record: MoveRecord) -> None:
        if record.finished:
            raise _Killed
        write(ds, record)

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_runs, "write_move_record", killed)
        with pytest.raises(_Killed):
            _ = ds.reconcile(apply=True, only=("tracks", "tracking"))
    index = ds.get_root("trex") / "index.csv"
    assert set(_csv(index)["run_id"]) == {variant.named("right")}

    report = ds.reconcile(apply=True, only=("tracks", "tracking"))

    assert report.errors == ()
    assert sorted(_csv(index)["sequence"]) == ["seq_a", "seq_b"]


@pytest.mark.parametrize("apply", [False, True])
def test_rows_under_the_new_id_whose_files_exist_keep_the_variant_in_place(
    tmp_path: Path, apply: bool
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    _leave_rows(variant, copies=True)
    before = tree_snapshot(ds.get_root("tracks"))

    report = ds.reconcile(apply=apply, only=("tracks", "tracking"))

    (error,) = report.errors
    assert variant.named("right") in error
    assert str(ds.base_dir / "kept") in error
    assert _the(report, variant.old).verdict == "identity_shift_recompute"
    assert_tree_unchanged(ds.get_root("tracks"), before)
    assert pending_moves(ds.base_dir) == []


def test_run_rows_under_the_new_id_whose_files_exist_keep_the_variant_in_place(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    _leave_rows(variant)
    kept = ds.base_dir / "kept"
    kept.mkdir()
    index = ds.get_root("trex") / "index.csv"
    runs = _csv(index)
    runs.loc[runs["run_id"] == variant.named("right"), "abs_path"] = "kept"
    runs.to_csv(index, index=False)

    report = ds.reconcile(apply=True)

    (error,) = report.errors
    assert str(index) in error and str(kept) in error
    assert variant.tracks(variant.old).is_dir()


class _Killed(BaseException):
    """A stop that no handler of the pass catches."""


@pytest.mark.parametrize("after", [False, True], ids=["before", "after"])
@pytest.mark.parametrize("stop", [1, 2, 3, 4])
def test_a_pass_cut_off_at_an_index_write_leaves_each_entry_one_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: int, after: bool
) -> None:
    """The writes drop the rows of the deleted run and restamp, in each index."""
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    _leave_rows(variant)
    writes: list[str] = []

    def cut_off[**P, R](name: str, write: Callable[P, R]) -> Callable[P, R]:
        def cut(*args: P.args, **kwargs: P.kwargs) -> R:
            writes.append(name)
            if len(writes) == stop and not after:
                raise _Killed
            result = write(*args, **kwargs)
            if len(writes) == stop:
                raise _Killed
            return result

        return cut

    with monkeypatch.context() as patch:
        for name in ("prune_missing", "remap_run_id"):
            patch.setattr(IndexCSV, name, cut_off(name, getattr(IndexCSV, name)))
        with pytest.raises(_Killed):
            _ = ds.reconcile(apply=True)
    assert writes == ["prune_missing", "remap_run_id"] * (stop // 2) + (
        ["prune_missing"] if stop % 2 else []
    )

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert pending_moves(ds.base_dir) == []
    _assert_moved_once(variant)


def test_a_run_made_between_the_move_and_its_rows_keeps_the_entry_it_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    new = variant.named("right")

    def killed(*args: object, **kwargs: object) -> int:
        del args, kwargs
        raise _Killed

    with monkeypatch.context() as patch:
        patch.setattr(IndexCSV, "remap_run_id", killed)
        with pytest.raises(_Killed):
            _ = ds.reconcile(apply=True)
    _ = variant.track("right", "seq_a")

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    rows = _tracks_rows(ds, new).set_index("sequence")
    assert sorted(rows.index) == ["seq_a", "seq_b"]
    # The table of the entry is the later run's, which names no source.
    assert rows.loc["seq_a", "source_abs_path"] == ""
    assert rows.loc["seq_b", "source_abs_path"] != ""


# --- the summary keys of a run over several variants ------------------------------------


def _merged_over_a_kept_variant(ds: Dataset, source: Dataset) -> tuple[Result, str]:
    """A run of several inputs before summary keys joined, over two variants.

    One variant was read from both cameras and stays at its id. The other holds the
    entry of a lone camera, in *source*, which is *ds* or a dataset that it links.
    The second camera is indexed after the run.

    Returns:
        The run, and the id of the other variant.
    """
    _index_media(ds, ("seq_a", "seq_d"), "seq_c", cameras=["left"])
    _ = _variant(ds, {"seq_a": "right", "seq_d": "left"})
    if source is not ds:
        _index_media(source, (), "seq_c")
    other = _variant(source, {"seq_c": "left"}, "ultralytics").old
    if source is not ds:
        source.save()
        link = DatasetLink(
            id=f"source-{source.uuid}", path=str(source.base_dir), provides=("tracks",)
        )
        _ = ds.add_link(link, save=False)
        ds.save()
    alpha, beta = run_feature(ds, JoinAlpha()), run_feature(ds, JoinBeta())
    result = run_feature(ds, JoinConsumer(JoinConsumer.Inputs(("tracks", alpha, beta))))
    assert result.run_id is not None
    write_identity_scheme(result_run_root(ds, result), "6")
    _ = feature_index(feature_index_path(ds, result.feature)).update_cells(
        result.run_id, {"consumed_summary_join": ""}
    )
    _index_media(ds, ("seq_a", "seq_d"), "seq_c")
    return result, other


def _the_run(report: ReconcileReport, result: Result) -> ReconcileFinding:
    (finding,) = [
        f for f in _found(report, "features") if f.old_address == result.run_id
    ]
    return finding


@pytest.mark.parametrize("case", ["own", "linked", "replaced"])
def test_a_run_over_a_variant_of_unknown_camera_has_every_entry_marked(
    tmp_path: Path, case: str
) -> None:
    """The other variant is this dataset's or a linked one's.

    In the case ``replaced`` it has tracks of known camera of one entry of the first.
    """
    with registered_features(*JOIN_STEPS):
        ds = make_dataset(tmp_path / "ds")
        source = make_dataset(tmp_path / "source") if case == "linked" else ds
        result, other = _merged_over_a_kept_variant(ds, source)
        if case == "replaced":
            add_tracks_table(
                ds, other, track_table("", "seq_a", n_rows=4), camera="left"
            )

        report = ds.reconcile(apply=True)

        assert report.errors == ()
        assert _the_run(report, result).action == "marker_refreshed"
        assert summary_cells(ds, result) == dict.fromkeys(
            ("seq_a", "seq_c", "seq_d"), "legacy:arena"
        )
        assert read_identity_scheme(result_run_root(ds, result)) == "7"


@pytest.mark.parametrize("gone", ["row", "file", "footer"])
@pytest.mark.parametrize("variants", [1, 2])
def test_a_run_with_an_entry_that_cannot_be_read_keeps_its_marker(
    tmp_path: Path, gone: str, variants: int
) -> None:
    with registered_features(*JOIN_STEPS):
        ds = make_dataset(tmp_path)
        if variants == 1:
            _ = _variant(ds, {"seq_a": None, "seq_c": None, "seq_d": None})
            result, _ = old_merged_run(ds, unjoined="seq_c")
            path = feature_index_path(ds, "test-join-alpha__from__tracks")
            left = {"seq_c": "", "seq_d": "legacy:arena"}
        else:
            result, _ = _merged_over_a_kept_variant(ds, ds)
            path = ds.get_root("tracks") / "index.csv"
            left = {"seq_c": "legacy:arena", "seq_d": "legacy:arena"}
        rows = _csv(path)
        lost = rows["sequence"] == "seq_a"
        table = ds.resolve_path(str(rows.loc[lost, "abs_path"].iloc[0]))
        if gone == "file":
            table.unlink()
        elif gone == "footer":
            _ = table.write_bytes(table.read_bytes()[:-8])
        else:
            rows[~lost].to_csv(path, index=False)

        for _ in range(2):
            report = ds.reconcile(apply=True, only=("features",))

            finding = _the_run(report, result)
            assert finding.verdict == "identity_shift_recompute"
            assert "seq_a" in finding.reason
            assert "compute it again" in finding.reason
            assert summary_cells(ds, result) == {"seq_a": "", **left}
            assert read_identity_scheme(result_run_root(ds, result)) == "6"


def test_a_target_with_tracks_supersedes_the_variant(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    new = variant.track("right", "seq_a")

    finding = _the(ds.reconcile(apply=True), variant.old)

    assert finding.verdict == "identity_shift_recompute"
    assert finding.reason.startswith(f"superseded by {new}")


@pytest.mark.parametrize("unreachable_first", [False, True])
def test_a_run_over_rows_of_a_removed_link_is_to_be_computed_again(
    tmp_path: Path, unreachable_first: bool
) -> None:
    both = _linking(tmp_path)
    before = both.speed("seq_c")
    ds = both.ds
    if unreachable_first:
        ds = take_link_offline(ds)
        _ = ds.reconcile(apply=True)
    (link,) = ds.manifest.links
    _ = ds.remove_link(link.id)

    for _ in range(2):
        report = ds.reconcile(apply=True)

        assert report.errors == ()
        (feature,) = _found(report, "features")
        assert (feature.old_address, feature.verdict) == (
            before,
            "identity_shift_recompute",
        )
        assert both.variant.old in feature.reason
        assert feature.reason.endswith("compute it again or remove it")
        assert _speed_ids(ds) == {before}
        assert [record.key for record in pending_moves(ds.base_dir)] == ["tracking"]


def test_a_later_run_over_a_linked_row_that_an_own_one_would_hide_stays(
    tmp_path: Path,
) -> None:
    both = _linking(tmp_path)
    add_tracks_table(
        both.source.ds, both.source.old, track_table("", "seq_a", n_rows=4)
    )
    mixed = both.speed("seq_a", "seq_c")
    _ = both.ds.reconcile(apply=True)
    _remove_run(both.ds, mixed)
    # Only the linked row has the old id now.
    later = both.speed("seq_a")
    assert [record.key for record in pending_moves(both.ds.base_dir)] == ["tracking"]

    _assert_shared(both.ds, later)


def _assert_shared(ds: Dataset, run_id: str) -> None:
    """Every pass reports *run_id* until the record of the move is deleted."""
    (record,) = [r for r in pending_moves(ds.base_dir) if r.key == "tracking"]
    for _ in range(2):
        report = ds.reconcile(apply=True)

        assert report.errors == ()
        (feature,) = _found(report, "features")
        assert (feature.old_address, feature.verdict) == (
            run_id,
            "identity_shift_recompute",
        )
        assert pending_moves(ds.base_dir) == [record]
        assert record.key == "tracking"
        assert (
            f"{move_record_path(ds, record)}, which gives up relocating the other "
            "runs that wait for it"
        ) in feature.reason
        assert "remove the run" in feature.reason
        assert _speed_ids(ds) == {run_id}

    delete_move_record(ds, record)
    (feature,) = _found(ds.reconcile(apply=True), "features")
    assert (feature.old_address, feature.verdict) == (run_id, "ok")


def test_a_run_over_a_row_that_hides_a_linked_one_follows_in_the_pass_of_the_move(
    tmp_path: Path,
) -> None:
    both = _linking(tmp_path)
    add_tracks_table(
        both.source.ds, both.source.old, track_table("", "seq_a", n_rows=4)
    )
    before = both.speed("seq_a")

    report = both.ds.reconcile(apply=True)

    assert report.errors == ()
    assert [f.action for f in _found(report, "features")] == ["relocated"]
    assert before not in _speed_ids(both.ds)
    assert pending_moves(both.ds.base_dir) == []


@pytest.mark.parametrize("again", ["linked", "own"])
def test_a_run_that_did_not_follow_is_reported_once_the_old_id_has_rows_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, again: str
) -> None:
    both = _linking(tmp_path)
    ds, variant = both.ds, both.variant
    if again == "linked":
        source = both.source
        add_tracks_table(source.ds, source.old, track_table("", "seq_a", n_rows=4))
    before = both.speed("seq_a")

    def denied(source: str, destination: str) -> str:
        if Path(source).is_relative_to(ds.get_root("features")):
            raise PermissionError("the features are read-only")
        return str(move(source, destination))

    move = shutil.move
    with monkeypatch.context() as patch:
        patch.setattr(reconcile_variants.shutil, "move", denied)
        assert len(ds.reconcile(apply=True).errors) == 1
    if again == "own":
        _ = write_tracks_variant(
            ds.get_root("tracks"), variant.old, "trex", variant.version, _SETTINGS
        )
        add_tracks_table(ds, variant.old, track_table("", "seq_a", n_rows=4))

    _assert_shared(ds, before)


def test_a_record_kept_for_a_run_holds_no_index_back(tmp_path: Path) -> None:
    both = _linking(tmp_path)
    _ = both.speed("seq_a", "seq_c")
    _ = both.ds.reconcile(apply=True)
    assert [record.key for record in pending_moves(both.ds.base_dir)] == ["tracking"]
    new = both.variant.named("right")
    shutil.rmtree(both.variant.work(new))
    for table in both.variant.tracks(new).glob("*.parquet"):
        table.unlink()

    dropped = both.ds.reindex(dry_run=False)

    assert sorted(dropped.values()) == [1, 1]


# --- a feature run that fails to move ------------------------------------------------


@pytest.mark.parametrize("stage", ["directory", "marker"])
def test_a_feature_run_that_fails_to_move_is_reported_and_finished_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    upstream = _speed(ds, variant.old)
    speed = run_feature(ds, SpeedAngvel(), tracks_run_id=variant.old)
    stacked = TemporalStackingFeature(TemporalStackingFeature.Inputs((speed,)))
    downstream = run_feature(ds, stacked).run_id
    features = ds.get_root("features")
    move = shutil.move

    def denied(source: str, destination: str) -> str:
        if Path(source).is_relative_to(features):
            raise PermissionError("the features are read-only")
        return str(move(source, destination))

    with monkeypatch.context() as patch:
        if stage == "directory":
            patch.setattr(reconcile_variants.shutil, "move", denied)
        else:

            def refused(run_root: Path, scheme: str) -> None:
                del run_root, scheme
                raise PermissionError("the features are read-only")

            patch.setattr(reconcile_features, "write_identity_scheme", refused)
        failed = ds.reconcile(apply=True)

    (error,) = failed.errors
    assert upstream in error and "read-only" in error
    assert _the(failed, variant.old).action == "relocated"
    assert [f.action for f in _found(failed, "tracking")] == ["relocated"]
    assert upstream in _speed_ids(ds)
    (reader,) = [f for f in _found(failed, "features") if f.old_address == downstream]
    assert (reader.verdict, reader.action) == ("identity_shift_recompute", "reported")
    assert upstream in reader.reason
    assert "tracking" in [record.key for record in pending_moves(ds.base_dir)]

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert upstream not in _speed_ids(ds)
    assert _speed(ds) in _speed_ids(ds)
    assert len(_speed_ids(ds)) == 1
    (reader,) = [f for f in _found(report, "features") if f.old_address == downstream]
    assert reader.action == "relocated"
    assert pending_moves(ds.base_dir) == []


def test_the_command_lists_the_moves_beside_a_feature_run_that_fails_to_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    ds.save()
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    before = _speed(ds, variant.old)
    move = shutil.move

    def denied(source: str, destination: str) -> str:
        if Path(source).is_relative_to(ds.get_root("features")):
            raise PermissionError("the features are read-only")
        return str(move(source, destination))

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_variants.shutil, "move", denied)
        output = invoke_ok(
            ["reconcile", "--manifest", str(ds.manifest_path), "--apply", "--json"]
        ).stdout

    payload = json.loads(output)
    (error,) = payload["errors"]
    assert before in error
    assert (variant.old, variant.named("right"), "relocated") in [
        (f["old_address"], f["new_address"], f["action"]) for f in payload["findings"]
    ]


def test_a_delete_that_fails_leaves_a_marked_record_and_the_runs_follow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    before = _speed(ds, variant.old)
    delete = reconcile_moves.delete_move_record

    def late(dataset: Dataset, record: MoveRecord) -> None:
        delete(dataset, record)
        if record.key == "tracks":
            raise OSError("the share went away")

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_moves, "delete_move_record", late)
        failed = ds.reconcile(apply=True)

    assert len(failed.errors) == 1
    (feature,) = _found(failed, "features")
    assert (feature.old_address, feature.action) == (before, "relocated")
    assert [(record.key, record.finished) for record in pending_moves(ds.base_dir)] == [
        ("tracks", True)
    ]

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert pending_moves(ds.base_dir) == []


def test_a_delete_that_fails_without_runs_leaves_only_the_tracks_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    delete = reconcile_moves.delete_move_record

    def late(dataset: Dataset, record: MoveRecord) -> None:
        delete(dataset, record)
        if record.key == "tracks":
            raise OSError("the share went away")

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_moves, "delete_move_record", late)
        _ = ds.reconcile(apply=True)

    # The move stands, so the working root has followed it in the same pass.
    assert [(record.key, record.finished) for record in pending_moves(ds.base_dir)] == [
        ("tracks", True)
    ]
    assert ds.reconcile(apply=True).errors == ()
    assert pending_moves(ds.base_dir) == []


# --- scoring revisions that link a variant -----------------------------------------


def _score(ds: Dataset, *variants: str, key: str = "7") -> Path:
    """Save the next revision of scoring *key*, which links *variants*."""
    individual = BehaviorIndividual(
        id=21, links={variant: (0,) for variant in variants}, scored=(0, 3)
    )
    sequence = BehaviorSequence(
        group="",
        sequence="seq_a",
        fps=30.0,
        individuals=(individual,),
        events=(scored_event(21, GROOM, 0, 2),),
    )
    events = BehaviorEventSet(ethogram=REVISION_ETHOGRAM, sequences=(sequence,))
    return write_revision(ds, key, events).path


def _notes(capsys: pytest.CaptureFixture[str]) -> list[str]:
    """The lines of standard error about scoring revisions."""
    lines = capsys.readouterr().err.splitlines()
    return [line for line in lines if " of scoring " in line]


@pytest.mark.parametrize("only", [(), ("tracks",)])
def test_a_pass_names_each_scoring_revision_that_links_a_moving_variant(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], only: tuple[str, ...]
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    new = variant.named("right")
    saved = [_score(ds, variant.old), _score(ds, variant.old, new)]
    _ = _score(ds, "trex.0.1-aaaaaaaaaa", key="8")
    before = [path.read_bytes() for path in saved]
    _ = capsys.readouterr()

    planned = ds.reconcile(only=only)
    (dry,) = _notes(capsys)
    made = ds.reconcile(apply=True, only=only)
    (applied,) = _notes(capsys)
    _ = ds.reconcile(only=only)

    assert dry == (
        f"[reconcile] revisions 1, 2 of scoring '7' link the tracks variant "
        f"{variant.old}, which --apply moves to {new}. A revision is never changed, "
        "and one that links only the old id labels no tracks after the move. Before "
        f"--apply, save a new revision of the scoring that links {new} beside "
        f"{variant.old}, unless its latest revision does."
    )
    assert f"{variant.old}, which moved to {new}." in applied
    assert f"Save a new revision of the scoring that links {new}" in applied
    assert _notes(capsys) == []
    assert planned.errors == made.errors == ()
    assert [path.read_bytes() for path in saved] == before


def test_a_pass_that_moves_no_variant_reads_no_scoring_revision(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "left"})
    _ = _score(ds, variant.old).write_text("not json")

    _ = ds.reconcile(apply=True)

    assert _notes(capsys) == []


def test_a_scoring_revision_that_cannot_be_read_does_not_stop_the_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    _ = _score(ds, variant.old).write_text("not json")

    report = ds.reconcile(apply=True)

    (note,) = _notes(capsys)
    assert "revision 1 of scoring '7' cannot be read" in note
    assert report.errors == ()
    assert _the(report, variant.old).action == "relocated"


@pytest.mark.parametrize("broken", BROKEN_LINKS)
def test_a_scoring_link_that_does_not_open_leaves_the_own_revisions_named(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], broken: str
) -> None:
    ds = _dataset(tmp_path / "ds")
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    _ = _score(ds, variant.old)
    above = _speed(ds, variant.old)
    source = make_dataset(tmp_path / "source")
    ds = broken_link(ds, source, "label-series", broken)
    _ = capsys.readouterr()

    report = ds.reconcile(apply=True)

    (note,) = _notes(capsys)
    assert f"{variant.old}, which moved to {variant.named('right')}." in note
    (error,) = report.errors
    assert f"source-{source.uuid}" in error
    assert above not in _speed_ids(ds)


def test_a_pass_that_stops_at_an_error_names_the_revisions_of_the_moves_made(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    _ = _score(ds, variant.old)

    def stopped(self: TrackingReconciler, *args: object, **kwargs: object) -> None:
        raise ReconcileStopped("the working root cannot be moved")

    monkeypatch.setattr(TrackingReconciler, "reconcile", stopped)
    with pytest.raises(ReconcileStopped):
        _ = ds.reconcile(apply=True, stop_on_error=True)

    (note,) = _notes(capsys)
    assert f"{variant.old}, which moved to {variant.named('right')}." in note


def test_the_command_keeps_the_notes_out_of_its_json(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    _ = _score(ds, variant.old)

    result = invoke_ok(["reconcile", "-m", str(ds.manifest_path), "--json"])

    assert "links the tracks variant" in result.stderr
    assert "of scoring" not in result.stdout


def test_labels_read_after_a_move_once_a_revision_links_both_ids(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    new = variant.named("right")
    _ = _score(ds, variant.old, new)
    source = GroundTruthLabelsSource(revisions=(LabelRevisionRef(key="7"),))
    columns = [TracksColumn(column="X"), source]

    before = load_values(ds, columns, tracks_run_id=variant.old)["labels-behavior"]
    _ = ds.reconcile(apply=True)
    after = load_values(ds, columns, tracks_run_id=new)["labels-behavior"]

    assert GROOM in before.tolist()
    assert after.tolist() == before.tolist()


@pytest.mark.parametrize("apply", [False, True])
def test_a_move_names_the_tables_made_from_the_variant_that_moves(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], apply: bool
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    params: dict[str, object] = {
        "target_fps": 10.0,
        "source_tracks_run_id": variant.old,
    }
    derived = run_op(ds, "resample-tracks", params)
    _ = capsys.readouterr()

    _ = ds.reconcile(apply=apply)

    printed = capsys.readouterr().err.splitlines()
    (line,) = [each for each in printed if str(derived) in each]
    assert line.startswith("[reconcile] ")
    assert variant.old in line and variant.named("right") in line
    assert "run resample-tracks again" in line


def test_an_unpinned_run_after_a_move_does_not_choose_past_a_derived_table(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    params: dict[str, object] = {
        "target_fps": 10.0,
        "source_tracks_run_id": variant.old,
    }
    derived = run_op(ds, "resample-tracks", params)
    _ = ds.reconcile(apply=True)

    with pytest.raises(AmbiguousTracksVariant) as refusal:
        _ = run_feature(ds, SpeedAngvel())

    assert set(refusal.value.variants) == {derived, variant.named("right")}


@pytest.mark.parametrize("apply", [False, True])
def test_a_move_names_no_table_of_a_linked_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], apply: bool
) -> None:
    """A linked variant of the moved id stays where it is, and so do its tables."""
    source = _dataset(tmp_path / "source", ("seq_c",))
    ds = _dataset(tmp_path / "ds", ("seq_a",))
    linked = _variant(source, {"seq_c": "right"})
    variant = _variant(ds, {"seq_a": "right"})
    assert variant.old == linked.old
    params: dict[str, object] = {"target_fps": 10.0, "source_tracks_run_id": linked.old}
    derived = run_op(source, "resample-tracks", params)
    source.save()
    link = DatasetLink(
        id=f"source-{source.uuid}", path=str(source.base_dir), provides=("tracks",)
    )
    _ = ds.add_link(link, save=False)
    ds.save()
    _ = capsys.readouterr()

    report = ds.reconcile(apply=apply)

    assert _the(report, variant.old).new_address == variant.named("right")
    assert derived not in capsys.readouterr().err


# --- the run logs that follow ---------------------------------------------------------


def _relocated_feature(report: ReconcileReport) -> ReconcileFinding:
    """The one move of a feature run that *report* made."""
    (finding,) = [f for f in _found(report, "features") if f.action == "relocated"]
    return finding


def _feature_log(ds: Dataset, run_id: str) -> RunLogSnapshot:
    (log,) = read_runs_by_run_id(run_log_dir(ds.base_dir), run_id)
    return log


def _feature_over_a_camera_variant(tmp_path: Path) -> tuple[_Variant, str]:
    """A variant that a camera explains, and a feature run over it with its log."""
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    old_run = _speed(ds, variant.old)
    assert _feature_log(ds, old_run)["tracks_variant"] == variant.old
    return variant, old_run


def test_a_feature_that_follows_a_tracks_move_lists_the_new_variant(
    tmp_path: Path,
) -> None:
    variant, _ = _feature_over_a_camera_variant(tmp_path)
    ds = variant.ds

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    (finding,) = _found(report, "features")
    log = _feature_log(ds, finding.new_address)
    assert log["tracks_variant"] == variant.named("right")


def test_a_resumed_move_renamed_again_in_one_pass_leaves_the_last_id_in_its_log(
    tmp_path: Path,
) -> None:
    """A move cut off earlier is finished, and the run then follows its tracks."""
    variant, old_run = _feature_over_a_camera_variant(tmp_path)
    ds = variant.ds
    index = feature_index_path(ds, "speed-angvel__from__tracks")
    earlier = "0.1-0123456789"
    (path,) = run_log_dir(ds.base_dir).glob("*.jsonl")
    append_to_ended_log(path, {"ev": "run_id", "run_id": earlier})
    write_move_record(
        ds,
        MoveRecord(
            key="features",
            old_address=earlier,
            new_address=old_run,
            index_path=str(index),
            old_root=str(index.parent / earlier),
            new_root=str(index.parent / old_run),
        ),
    )

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    (last,) = _speed_ids(ds)
    renamed = [
        (entry.old_run_id, entry.new_run_id)
        for entry in read_rename_history(ds.base_dir).entries
        if entry.kind == "features"
    ]
    assert renamed == [(earlier, old_run), (old_run, last)]
    log = _feature_log(ds, last)
    assert log["tracks_variant"] == variant.named("right")


def test_a_stop_between_the_two_lines_of_a_log_is_finished_by_the_next_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variant, old_run = _feature_over_a_camera_variant(tmp_path)
    ds = variant.ds
    append = run_log_renames.append_to_ended_log

    def stopped_at_the_run_id(path: Path, record: Mapping[str, object]) -> None:
        if record["ev"] == "run_id":
            raise OSError("stopped here")
        append(path, record)

    with monkeypatch.context() as patch:
        patch.setattr(run_log_renames, "append_to_ended_log", stopped_at_the_run_id)
        stopped = ds.reconcile(apply=True)

    assert any("stopped here" in error for error in stopped.errors)
    between = _feature_log(ds, old_run)
    assert between["tracks_variant"] == variant.named("right")
    finding = _relocated_feature(stopped)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    log = _feature_log(ds, finding.new_address)
    assert log["tracks_variant"] == variant.named("right")
    assert (
        read_rename_history(ds.base_dir).current(
            "features", "speed-angvel__from__tracks", old_run
        )
        == finding.new_address
    )


def test_a_run_that_did_not_follow_keeps_its_variants_when_renamed_later(
    tmp_path: Path,
) -> None:
    both = _linking(tmp_path)
    mixed = both.speed("seq_a", "seq_c")
    ds = both.ds
    assert ds.reconcile(apply=True).errors == ()
    assert _feature_log(ds, mixed)["tracks_variant"] == both.variant.old
    index = feature_index_path(ds, "speed-angvel__from__tracks")
    later = "0.1-1234567890"

    reconcile_renames.follow_rename(
        ds,
        MoveRecord(
            key="features",
            old_address=mixed,
            new_address=later,
            index_path=str(index),
            old_root=str(index.parent / mixed),
            new_root=str(index.parent / mixed),
        ),
        ReconcileState(),
    )

    assert _feature_log(ds, later)["tracks_variant"] == both.variant.old


def test_a_run_without_params_keeps_its_tracks_list_and_takes_the_new_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variant, _ = _feature_over_a_camera_variant(tmp_path)
    ds = variant.ds

    def absent(run_root: Path) -> RunParamsRead:
        del run_root
        return RunParamsRead("absent", None)

    monkeypatch.setattr(inventory_params, "read_run_params", absent)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    (finding,) = _found(report, "features")
    assert _feature_log(ds, finding.new_address)["tracks_variant"] == variant.old


def test_a_run_whose_params_do_not_read_keeps_the_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variant, old_run = _feature_over_a_camera_variant(tmp_path)
    ds = variant.ds

    def unreadable(run_root: Path) -> RunParamsRead:
        del run_root
        return RunParamsRead("unreadable", None, "not a mapping")

    with monkeypatch.context() as patch:
        patch.setattr(inventory_params, "read_run_params", unreadable)
        refused = ds.reconcile(apply=True)

    (error,) = refused.errors
    assert "not a mapping" in error
    assert "features" in [record.key for record in pending_moves(ds.base_dir)]
    assert _feature_log(ds, old_run)["tracks_variant"] == variant.old
    finding = _relocated_feature(refused)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    log = _feature_log(ds, finding.new_address)
    assert log["tracks_variant"] == variant.named("right")


@pytest.mark.tracker
def test_the_logs_of_a_tracker_follow_a_rename_that_is_no_camera_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install, write_params = TRACKER_RUNS["trex"]
    _ = install(monkeypatch)
    ds = make_dataset(tmp_path / "ds")
    _index_media(ds, _SEQUENCES, cameras=["left"])
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "track",
            "steps": [
                {
                    "id": "track",
                    "type": "op",
                    "kind": "trex",
                    "params": {**write_params(tmp_path), "camera": "left"},
                }
            ],
        }
    )
    first = run_pipeline(ds, recipe)
    second = run_pipeline(ds, recipe, request=submit_request(ds, recipe).request)
    (outcome,) = second.outcomes
    assert outcome.state == "cached"
    new_id = outcome.run_id
    old_id = shift_tracks_variant(ds, new_id).old_id
    # The run index of the tracker names the id too, and stays as it is.
    runs = ds.get_root("trex") / "index.csv"
    frame = _csv(runs)
    frame.loc[frame["run_id"] == new_id, "run_id"] = old_id
    frame.to_csv(runs, index=False)
    logs = run_log_dir(ds.base_dir)
    executions = [log["execution_id"] for log in read_runs_by_run_id(logs, old_id)]
    assert len(executions) == 2
    before = [read_run(logs, execution) for execution in executions]

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert _the(report, old_id).new_address == new_id
    assert set(_csv(runs)["run_id"]) == {old_id}
    for execution, earlier in zip(executions, before, strict=True):
        after = read_run(logs, execution)
        assert after is not None and earlier is not None
        assert after["run_id"] == new_id
        for field_name in ("heartbeat_at", "status", "finished_at"):
            assert after[field_name] == earlier[field_name]
    assert first.request_id != second.request_id


# --- a second rename while the first is not finished --------------------------

_SPEED_STORAGE = "speed-angvel__from__tracks"
_STACKED_STORAGE = f"temporal-stack__from__{_SPEED_STORAGE}"
_MOVED_KINDS = ("features", "tracks")


def _stacked(ds: Dataset, speed_run_id: str) -> str:
    """Run temporal stacking over the speed run *speed_run_id*."""
    upstream = Result(feature=_SPEED_STORAGE, run_id=speed_run_id)
    feature = TemporalStackingFeature(TemporalStackingFeature.Inputs((upstream,)))
    run_id = run_feature(ds, feature).run_id
    assert run_id is not None
    return run_id


def _stacked_ids(ds: Dataset) -> set[str]:
    frame = feature_index(feature_index_path(ds, _STACKED_STORAGE)).read()
    return {str(run_id) for run_id in frame["run_id"]}


@dataclass(frozen=True)
class _TwoMoves:
    """A run or variant at *first* that moves to *second* and then on."""

    variant: _Variant
    kind: str
    first: str
    second: str

    @property
    def ds(self) -> Dataset:
        return self.variant.ds

    @property
    def camera(self) -> str:
        return self.variant.named("right")

    def move_once(self, *, stop_on_error: bool = False) -> ReconcileReport:
        """Apply the pass that renames *first* to *second*."""
        only = ("features",) if self.kind == "features" else ()
        return self.ds.reconcile(apply=True, only=only, stop_on_error=stop_on_error)

    def last(self) -> str:
        """The id that a new run of the moved artifact mints."""
        if self.kind == "tracks":
            return self.camera
        return _speed(self.ds, self.camera)

    def log(self, storage: str = _SPEED_STORAGE) -> Path:
        """The log that names *first*, or the run of *storage* above it."""
        if self.kind == "tracks" and storage == _SPEED_STORAGE:
            return run_log_path(self.ds.base_dir, "tracked")
        run_id = self.first
        if storage == _STACKED_STORAGE:
            (run_id,) = _stacked_ids(self.ds)
        logs = run_log_dir(self.ds.base_dir)
        (found,) = [
            log for log in read_runs_by_run_id(logs, run_id) if log["target"] == storage
        ]
        return run_log_path(self.ds.base_dir, found["execution_id"])

    def renames(self) -> list[tuple[str, str]]:
        """The renames of the artifact in the history, each once, in order."""
        storage = _SPEED_STORAGE if self.kind == "features" else ""
        found = [
            (entry.old_run_id, entry.new_run_id)
            for entry in read_rename_history(self.ds.base_dir).entries
            if (entry.kind, entry.storage) == (self.kind, storage)
        ]
        return list(dict.fromkeys(found))

    def stays_at_second(self) -> bool:
        """Whether the second rename has not been made."""
        if self.kind == "features":
            return _speed_ids(self.ds) == {self.second}
        return (
            self.variant.tracks(self.second).is_dir()
            and not self.variant.tracks(self.camera).exists()
        )

    def assert_finished(self) -> None:
        """Assert that both renames were made and nothing is left of them."""
        ds = self.ds
        assert pending_moves(ds.base_dir) == []
        assert_no_run_names_a_gone_directory(ds)
        last = self.last()
        assert self.renames() == [(self.first, self.second), (self.second, last)]
        (speed,) = _speed_ids(ds)
        assert _stacked_ids(ds) == {_stacked(ds, speed)}


def _two_moves(tmp_path: Path, kind: str) -> _TwoMoves:
    """A speed run and a stacked run over a variant that names no camera."""
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    if kind == "features":
        second = _speed(ds, variant.old)
        first = shift_feature_run(ds, _SPEED_STORAGE, second).old_id
        _ = _stacked(ds, first)
        return _TwoMoves(variant, kind, first, second)
    first = shift_tracks_variant(ds, variant.old).old_id
    _ = _stacked(ds, _speed(ds, first))
    with JsonlRunLog(run_log_path(ds.base_dir, "tracked"), "tracked") as log:
        log.started(kind="trex", target="")
        log.set_run_id(first)
        log.finished()
    return _TwoMoves(variant, kind, first, variant.old)


def _logged_id(path: Path) -> str:
    snapshot = read_run(path.parent, path.stem)
    assert snapshot is not None
    return snapshot["run_id"]


def _history_fails(patch: pytest.MonkeyPatch, *storages: str) -> None:
    """Refuse the history entry of a rename in *storages*, or of each rename."""
    record = reconcile_renames.record_rename

    def refuse(
        base_dir: Path, *, kind: str, storage: str, old_run_id: str, new_run_id: str
    ) -> RenameHistory:
        if not storages or storage in storages:
            raise OSError("the history cannot be written")
        return record(
            base_dir,
            kind=kind,
            storage=storage,
            old_run_id=old_run_id,
            new_run_id=new_run_id,
        )

    patch.setattr(reconcile_renames, "record_rename", refuse)


@pytest.mark.parametrize("kind", _MOVED_KINDS)
def test_a_log_that_stays_unwritable_takes_the_last_id_once_it_can(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    two = _two_moves(tmp_path, kind)
    ds = two.ds
    path = two.log()

    with monkeypatch.context() as patch:
        make_logs_unwritable(patch, path)
        for report in (two.move_once(), ds.reconcile(apply=True)):
            assert report.errors
            assert_no_run_names_a_gone_directory(ds)
    assert ds.reconcile(apply=True).errors == ()

    assert _logged_id(path) == two.last()
    two.assert_finished()


@pytest.mark.parametrize("kind", _MOVED_KINDS)
def test_the_log_of_a_run_above_takes_the_id_a_new_run_mints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    two = _two_moves(tmp_path, kind)
    ds = two.ds
    path = two.log(_STACKED_STORAGE)

    with monkeypatch.context() as patch:
        make_logs_unwritable(patch, path)
        for report in (two.move_once(), ds.reconcile(apply=True)):
            assert report.errors
    assert ds.reconcile(apply=True).errors == ()

    (speed,) = _speed_ids(ds)
    assert _logged_id(path) == _stacked(ds, speed)
    two.assert_finished()


@pytest.mark.parametrize("kind", _MOVED_KINDS)
def test_a_second_rename_waits_while_the_history_cannot_be_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    two = _two_moves(tmp_path, kind)
    ds = two.ds

    with monkeypatch.context() as patch:
        _history_fails(patch)
        _ = two.move_once()
        refused = ds.reconcile(apply=True)
    assert any("not finished" in error for error in refused.errors)
    assert two.stays_at_second()

    for _ in range(2):
        _ = ds.reconcile(apply=True)

    two.assert_finished()


@pytest.mark.parametrize("kind", _MOVED_KINDS)
def test_a_run_above_refused_while_its_input_moves_looks_it_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    two = _two_moves(tmp_path, kind)
    ds = two.ds

    with monkeypatch.context() as patch:
        _history_fails(patch, _STACKED_STORAGE)
        _ = two.move_once()
        refused = ds.reconcile(apply=True)
    assert any("not finished" in error for error in refused.errors)

    for _ in range(2):
        _ = ds.reconcile(apply=True)

    two.assert_finished()


@pytest.mark.parametrize("cause", ["outcome", "both", "backup", "finish"])
@pytest.mark.parametrize("kind", _MOVED_KINDS)
def test_a_record_that_stays_keeps_the_second_id_where_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str, cause: str
) -> None:
    two = _two_moves(tmp_path, kind)
    ds = two.ds
    with monkeypatch.context() as patch:
        _history_fails(patch)
        _ = two.move_once()
    root = (
        ds.get_root("features") / _SPEED_STORAGE
        if kind == "features"
        else ds.get_root("tracks")
    )
    exists = Path.exists
    write = reconcile_features.write_identity_scheme
    mark = reconcile_variants.mark_tracks_moved

    # Each fault hits the record of the first rename and nothing else.
    def unreadable(path: Path) -> bool:
        if path == root / two.first:
            raise OSError("the directory cannot be read")
        return exists(path)

    def refused_marker(run_root: Path, scheme: str) -> None:
        if run_root == root / two.second:
            raise PermissionError("read-only")
        write(run_root, scheme)

    def refused_mark(dataset: Dataset, old: str, new: str) -> None:
        if old == two.first:
            raise PermissionError("read-only")
        mark(dataset, old, new)

    def no_backup(path: Path) -> Path:
        raise OSError(f"no space for a backup of {path}")

    with monkeypatch.context() as patch:
        if cause == "outcome":
            patch.setattr(Path, "exists", unreadable)
        elif cause == "backup":
            patch.setattr(reconcile_moves, "backup_index", no_backup)
        elif cause == "finish" and kind == "features":
            patch.setattr(reconcile_features, "write_identity_scheme", refused_marker)
        elif cause == "finish":
            patch.setattr(reconcile_variants, "mark_tracks_moved", refused_mark)
        else:
            (root / two.first).mkdir()
            if kind == "tracks":
                table = next((root / two.second).glob("*.parquet"))
                _ = shutil.copy(table, root / two.first)
        refused = ds.reconcile(apply=True)
    assert refused.errors
    assert two.stays_at_second()
    if cause == "both":
        shutil.rmtree(root / two.first)

    for _ in range(2):
        _ = ds.reconcile(apply=True)

    two.assert_finished()


def test_a_run_above_follows_after_the_second_move_of_its_input_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    two = _two_moves(tmp_path, "features")
    ds = two.ds
    above = _stacked_ids(ds)
    with monkeypatch.context() as patch:
        _history_fails(patch)
        # Stopped, so that the run above still names the first id.
        with pytest.raises(ReconcileStopped):
            _ = two.move_once(stop_on_error=True)
    assert _stacked_ids(ds) == above
    write = reconcile_features.write_identity_scheme

    def refuse_the_next(run_root: Path, scheme: str) -> None:
        if run_root.parent.name == _SPEED_STORAGE and run_root.name != two.second:
            raise PermissionError("read-only")
        write(run_root, scheme)

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_features, "write_identity_scheme", refuse_the_next)
        failed = ds.reconcile(apply=True)
    assert failed.errors
    # The run above took the finished move in the pass that refused the next one.
    assert _stacked_ids(ds) != above

    for _ in range(2):
        _ = ds.reconcile(apply=True)

    two.assert_finished()


@pytest.mark.parametrize("kind", _MOVED_KINDS)
def test_a_stopped_pass_over_two_moves_is_finished_by_the_next_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    two = _two_moves(tmp_path, kind)
    ds = two.ds
    path = two.log()

    with monkeypatch.context() as patch:
        make_logs_unwritable(patch, path)
        with pytest.raises(ReconcileStopped) as stopped:
            _ = two.move_once(stop_on_error=True)
    assert (two.first, two.second) in [
        (f.old_address, f.new_address) for f in stopped.value.applied
    ]

    for _ in range(3):
        assert ds.reconcile(apply=True).errors == ()

    assert _logged_id(path) == two.last()
    two.assert_finished()


def test_a_stopped_tracks_move_is_marked_by_the_next_pass_that_cannot_log(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    two = _two_moves(tmp_path, "tracks")
    ds = two.ds
    path = two.log()

    with monkeypatch.context() as patch:
        make_logs_unwritable(patch, path)
        with pytest.raises(ReconcileStopped):
            _ = two.move_once(stop_on_error=True)
        failed = ds.reconcile(apply=True)
        assert failed.errors
        assert two.stays_at_second()
        assert [record.finished for record in pending_moves(ds.base_dir)] == [True]
        assert_no_run_names_a_gone_directory(ds)

    for _ in range(2):
        assert ds.reconcile(apply=True).errors == ()

    assert _logged_id(path) == two.last()
    two.assert_finished()


@pytest.mark.parametrize("kind", _MOVED_KINDS)
def test_an_id_written_again_keeps_its_later_log_and_failure_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    two = _two_moves(tmp_path, kind)
    ds = two.ds
    path = two.log()
    store = FileFailureStore(ds.base_dir)

    def note(run_id: str, execution_id: str) -> None:
        _ = store.note_entry_failure(
            (_SPEED_STORAGE, run_id, "", "seq_a"),
            error="boom",
            execution_id=execution_id,
        )

    def attempts(run_id: str) -> int:
        return store.entry_record((_SPEED_STORAGE, run_id, "", "seq_a")).attempts

    if kind == "features":
        note(two.first, "E1")
        note(two.first, "E2")
    with monkeypatch.context() as patch:
        make_logs_unwritable(patch, path)
        _ = two.move_once()
        _ = ds.reconcile(apply=True)
    last = two.last()
    later = run_log_path(ds.base_dir, "LATER")
    with JsonlRunLog(later, "LATER") as log:
        if kind == "features":
            log.started(kind="feature", target=_SPEED_STORAGE)
        else:
            log.started(kind="trex", target="")
        log.set_run_id(two.first)
        log.finished()
    if kind == "features":
        root = ds.get_root("features") / _SPEED_STORAGE
        _ = shutil.copytree(root / last, root / two.first)
        note(two.first, "E3")
    else:
        two.variant.tracks(two.first).mkdir()
    before = later.read_bytes()

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert _logged_id(path) == last
    assert later.read_bytes() == before
    (finding,) = [
        f for f in report.findings if f.old_address == two.first and f.verdict == "ok"
    ]
    assert "written again" in finding.reason
    if kind == "features":
        assert (attempts(two.first), attempts(last)) == (1, 2)


def test_a_camera_move_over_a_marked_record_keeps_the_tracking_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    old, elsewhere = variant.old, "trex.0.1-000000000a"
    history = rename_history_path(ds.base_dir)
    history.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "kind": "tracks",
        "storage": "",
        "old_run_id": old,
        "new_run_id": elsewhere,
        # After the log started, so that the repeat takes the log as its own.
        "renamed_at": "2999-01-01T00:00:00+00:00",
        "mosaic_version": "0.1.0",
    }
    _ = history.write_text(json.dumps({"format": 1, "renames": [entry]}))
    variant.tracks(elsewhere).mkdir()
    record = MoveRecord(
        key="tracks",
        old_address=old,
        new_address=elsewhere,
        index_path=str(ds.get_root("tracks") / "index.csv"),
        old_root=str(variant.tracks(old)),
        new_root=str(variant.tracks(elsewhere)),
        finished=True,
    )
    write_move_record(ds, record)
    tracking = replace(
        record,
        key="tracking",
        index_path=str(variant.work(old).parent / "index.csv"),
        old_root=str(variant.work(old)),
        new_root=str(variant.work(elsewhere)),
        variant_kind="trex",
        params_payload=variant.settings("right"),
    )
    write_move_record(ds, tracking)
    stored = move_record_path(ds, tracking).read_bytes()
    path = run_log_path(ds.base_dir, "tracked")
    with JsonlRunLog(path, "tracked") as log:
        log.started(kind="trex", target="")
        log.set_run_id(old)
        log.finished()

    with monkeypatch.context() as patch:
        make_logs_unwritable(patch, path)
        refused = ds.reconcile(apply=True)

    assert any(old in e and "not finished" in e for e in refused.errors)
    assert variant.tracks(old).is_dir()
    assert not variant.tracks(variant.named("right")).exists()
    assert move_record_path(ds, tracking).read_bytes() == stored


@pytest.mark.parametrize("cause", ["history", "mark"])
def test_a_resumed_camera_move_leaves_a_run_over_linked_rows_where_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    both = _linking(tmp_path)
    ds = both.ds
    linked = both.speed("seq_c")
    log = run_log_path(ds.base_dir, "tracked")
    with JsonlRunLog(log, "tracked") as writer:
        writer.started(kind="trex", target="")
        writer.set_run_id(both.variant.old)
        writer.finished()
    write = reconcile_moves.write_move_record

    def unmarked(dataset: Dataset, record: MoveRecord) -> None:
        if record.key == "tracks" and record.finished:
            raise OSError("the record cannot be marked")
        write(dataset, record)

    with monkeypatch.context() as patch:
        if cause == "history":
            _history_fails(patch)
        else:
            make_logs_unwritable(patch, log)
            patch.setattr(reconcile_moves, "write_move_record", unmarked)
        assert ds.reconcile(apply=True).errors
    dry = ds.reconcile()
    report = ds.reconcile(apply=True)

    for found in (dry, report):
        (feature,) = _found(found, "features")
        assert (feature.old_address, feature.verdict) == (linked, "ok")
    assert report.errors == ()
    assert _speed_ids(ds) == {linked}
    assert pending_moves(ds.base_dir) == []


def test_a_run_whose_own_move_stays_keeps_the_record_of_its_tracks_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    second = _speed(ds, variant.old)
    _ = shift_feature_run(ds, _SPEED_STORAGE, second)
    write = reconcile_features.write_identity_scheme

    def refused(run_root: Path, scheme: str) -> None:
        if run_root.parent.name == _SPEED_STORAGE:
            raise PermissionError("read-only")
        write(run_root, scheme)

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_features, "write_identity_scheme", refused)
        # The run directory moves and its marker fails, so its record stays.
        assert ds.reconcile(apply=True, only=("features",)).errors
        assert ds.reconcile(apply=True).errors

    assert "tracking" in [record.key for record in pending_moves(ds.base_dir)]

    for _ in range(2):
        assert ds.reconcile(apply=True).errors == ()

    assert_no_run_names_a_gone_directory(ds)
    assert _speed_ids(ds) == {_speed(ds, variant.named("right"))}
    assert pending_moves(ds.base_dir) == []


def test_a_tracking_record_that_cannot_be_deleted_is_listed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    variant = _variant(ds, {"seq_a": "right", "seq_b": "right"})
    before = _speed(ds, variant.old)

    def refused(dataset: Dataset, record: MoveRecord) -> None:
        raise PermissionError(f"read-only: {record.old_address}")

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_features, "delete_move_record", refused)
        report = ds.reconcile(apply=True)

    (record,) = pending_moves(ds.base_dir)
    (error,) = report.errors
    assert str(move_record_path(ds, record)) in error
    assert _speed_ids(ds) != {before}

    assert ds.reconcile(apply=True).errors == ()
    assert pending_moves(ds.base_dir) == []
