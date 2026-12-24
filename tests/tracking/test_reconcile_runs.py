"""The pass that moves a tracker's working root with its re-addressed variant.

The tracks pass records each camera move before it makes it. Each test here makes the
tracks move and writes that record by hand, over a variant made without a camera term.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import ClassVar

import pandas as pd
import pytest

from mosaic.behavior.feature_library import FEATURES
from mosaic.core.dataset import Dataset
from mosaic.core.params import Params
from mosaic.core.pipeline._utils import hash_params
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline import reconcile_features
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.index_csv import IndexCSV
from mosaic.core.pipeline.markers import phase_marker_path, read_phase_marker
from mosaic.core.pipeline.reconcile import (
    ReconcileReport,
    ReconcileState,
    identity_reconcilers,
)
from mosaic.core.pipeline.reconcile_features import FeatureReconciler
from mosaic.core.pipeline.reconcile_moves import (
    MoveRecord,
    mark_tracks_moved,
    move_record_path,
    pending_moves,
    write_move_record,
)
from mosaic.core.pipeline.reconcile_variants import relocated_cell
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS
from mosaic.core.pipeline.tracks_identity import (
    read_tracks_variant,
    tracks_run_id,
    write_tracks_variant,
)
from mosaic.core.pipeline.tracks_index import (
    TRACKS_INDEX_PATH_COLUMNS,
    tracks_index,
    tracks_index_path,
)
from mosaic.core.scope import Scope
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    InputStream,
    TrackInput,
)
from mosaic.tracking import reconcile_runs, register_ops
from mosaic.tracking.common.entry import reusable_marker
from mosaic.tracking.common.scope import TrackerWorkItem
from mosaic.tracking.reconcile_runs import TrackingReconciler
from tests.helpers import (
    MediaClip,
    PreCameraEntry,
    add_tracks_table,
    install_fake_litpose,
    make_dataset,
    registered_features,
    run_fresh,
    scope_over,
    stub_media_dataset,
    track_table,
    tree_snapshot,
    write_litpose_model,
    write_media_index,
    write_pre_camera_variant,
)

register_ops()

_SETTINGS: Mapping[str, object] = {"confidence": 0.5}
_CAMERA = "left"


class _Reader:
    """A per-frame feature over tracks, with an optional camera parameter."""

    name = "camera-move-reader"
    version = "0.1"
    parallelizable = True
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "as-input"
    consumed_roots: tuple[str, ...] = ()
    broken: ClassVar[bool] = False
    """Whether building the feature raises, as a user feature's constructor may."""

    class Inputs(Inputs[TrackInput]):
        pass

    class Params(Params):
        camera: str | None = None

    def __init__(
        self,
        inputs: _Reader.Inputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        if type(self).broken:
            raise RuntimeError("the feature cannot be built")
        self.inputs: _Reader.Inputs = (
            inputs if inputs is not None else self.Inputs(("tracks",))
        )
        self.params: _Reader.Params = self.Params.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        del run_root, artifact_paths, dependency_lookups
        return True

    def fit(self, inputs: InputStream) -> None:
        del inputs

    def save_state(self, run_root: Path) -> None:
        del run_root

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"frame": df["frame"], "value": df["feat_a"] * 2})


@pytest.fixture(autouse=True)
def reader() -> Iterator[None]:
    try:
        with registered_features(_Reader):
            yield
    finally:
        _Reader.broken = False


@dataclass(frozen=True)
class _Variant:
    """A variant made without a camera term, and the id that its camera mints."""

    ds: Dataset
    kind: str
    old: str
    new: str
    settings: dict[str, object]
    version: str = "0.1"

    @property
    def old_root(self) -> Path:
        return self.ds.get_root(self.kind) / self.old

    @property
    def new_root(self) -> Path:
        return self.ds.get_root(self.kind) / self.new

    @property
    def index_path(self) -> str:
        if TRACKING_ROOTS[self.kind].retention != "tracker":
            return ""
        return str(self.ds.get_root(self.kind) / "index.csv")

    def record(self) -> MoveRecord:
        return MoveRecord(
            key="tracking",
            old_address=self.old,
            new_address=self.new,
            index_path=self.index_path,
            old_root=str(self.old_root),
            new_root=str(self.new_root),
            variant_kind=self.kind,
            params_payload=self.settings,
        )


def _variant(
    base: Path, kind: str = "sleap", *, video: str | None = "left", swept: bool = False
) -> _Variant:
    """A variant of two entries of the cameras ``left`` and ``right``.

    *video* names the camera whose file the run read, ``None`` an export in the
    working directory.
    """
    ds = make_dataset(base)
    write_media_index(
        ds,
        [
            MediaClip(
                sequence=sequence,
                camera=camera,
                filename=f"{sequence}-{camera}.mp4",
                video_uuid=f"{sequence}-{camera}",
            )
            for sequence in ("seq_a", "seq_b")
            for camera in ("left", "right")
        ],
    )
    entries = [
        PreCameraEntry(
            sequence=sequence,
            video=None
            if video is None
            else ds.get_root("media_raw") / f"{sequence}-{video}.mp4",
            swept=swept,
        )
        for sequence in ("seq_a", "seq_b")
    ]
    old = write_pre_camera_variant(ds, kind, entries, settings=_SETTINGS)
    settings = {**_SETTINGS, "camera": _CAMERA}
    return _Variant(ds, kind, old, tracks_run_id(kind, "0.1", settings), settings)


def _move_tracks(variant: _Variant) -> None:
    """Move the tracks variant to its camera's id, as the tracks pass does."""
    ds = variant.ds
    root = ds.get_root("tracks")
    old_root, new_root = root / variant.old, root / variant.new
    old_work, new_work = variant.old_root, variant.new_root
    _ = shutil.move(str(old_root), str(new_root))
    _ = write_tracks_variant(
        root, variant.new, variant.kind, variant.version, variant.settings
    )

    def rewrite(cell: str) -> str:
        # The working root and the variant directory share a name, so only a cell
        # inside the working root follows it.
        if cell and ds.resolve_path(cell).resolve().is_relative_to(old_work.resolve()):
            return relocated_cell(ds, cell, old_work, new_work)
        return relocated_cell(ds, cell, old_root, new_root)

    _ = tracks_index(tracks_index_path(ds)).remap_run_id(
        variant.old,
        variant.new,
        path_rewrite=rewrite,
        path_columns=("abs_path", *TRACKS_INDEX_PATH_COLUMNS),
        cells={"camera": _CAMERA, "producer_run_id": variant.new},
    )


def _record_and_move(variant: _Variant, *, mark: bool = True) -> None:
    write_move_record(variant.ds, variant.record())
    _move_tracks(variant)
    if mark:
        mark_tracks_moved(variant.ds, variant.old, variant.new)


def _recreate_old(variant: _Variant) -> None:
    """Write what a run that names no camera leaves when every entry is refused."""
    _ = write_tracks_variant(
        variant.ds.get_root("tracks"),
        variant.old,
        variant.kind,
        variant.version,
        {k: v for k, v in variant.settings.items() if k != "camera"},
    )
    variant.old_root.mkdir(exist_ok=True)
    _ = (variant.old_root / "run_params.json").write_text("{}")


def _rows(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def _findings(report: ReconcileReport, key: str) -> list[tuple[str, str, str]]:
    return [
        (finding.old_address, finding.verdict, finding.action)
        for finding in report.findings
        if finding.key == key
    ]


def _no_entries(_ds: Dataset) -> frozenset[tuple[str, str]]:
    return frozenset()


def _run_reader(ds: Dataset, **params: object) -> str:
    """Run the reader over every table, those of unknown camera included."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "mosaic.core.pipeline.tracks_index._cached_multi_camera_entries",
            _no_entries,
        )
        run_id = run_feature(ds, _Reader(params=dict(params))).run_id
    assert run_id is not None
    return run_id


def _feature_ids(ds: Dataset) -> set[str]:
    storage = f"{_Reader.name}__from__tracks"
    frame = feature_index(feature_index_path(ds, storage)).read()
    return {str(run_id) for run_id in frame["run_id"]}


@pytest.mark.parametrize("video", ["left", None], ids=["media-file", "export"])
def test_a_record_moves_a_sleap_run_and_restamps_it(
    tmp_path: Path, video: str | None
) -> None:
    variant = _variant(tmp_path, video=video)
    ds = variant.ds
    index_path = Path(variant.index_path)
    frame = _rows(index_path)
    frame["slp_path"] = [
        ds.relative_to_root(variant.old_root / name / "out.predictions.slp")
        for name in frame["sequence"]
    ]
    frame.to_csv(index_path, index=False)
    _record_and_move(variant)

    report = ds.reconcile(apply=True, only=("tracking",))

    assert report.errors == ()
    assert _findings(report, "tracking") == [
        (variant.old, "identity_shift_relocatable", "relocated")
    ]
    assert report.findings[0].new_address == variant.new
    assert report.findings[0].run_root == str(variant.old_root)
    assert not variant.old_root.exists()
    params_hash = hash_params(variant.settings)
    assert json.loads((variant.new_root / "run_params.json").read_text()) == (
        variant.settings
    )

    rows = _rows(index_path)
    assert set(rows["run_id"]) == {variant.new}
    assert set(rows["camera"]) == {_CAMERA}
    assert set(rows["params_hash"]) == {params_hash}
    for _, row in rows.iterrows():
        work = variant.new_root / row["sequence"]
        assert ds.resolve_path(row["abs_path"]) == work.resolve()
        assert ds.resolve_path(row["slp_path"]) == (
            work.resolve() / "out.predictions.slp"
        )
    assert len(report.backups) == 1
    assert variant.old in report.backups[0].read_text()

    for sequence in ("seq_a", "seq_b"):
        work = variant.new_root / sequence
        export = work / f"export.{variant.old}.analysis.mp4"
        source = (
            export
            if video is None
            else ds.get_root("media_raw") / f"{sequence}-{video}.mp4"
        )
        item = TrackerWorkItem(
            group="",
            sequence=sequence,
            key=sequence,
            video_paths=(source,),
            camera=_CAMERA,
        )
        for phase in TRACKING_ROOTS["sleap"].phases:
            marker = reusable_marker(
                ds, work, phase, params_hash=params_hash, item=item
            )
            assert marker is not None, phase
            assert marker.run_id == variant.new
            assert marker.params_hash == params_hash
            assert ds.resolve_path(marker.recorded_output) == (
                work.resolve() / "output.bin"
            )

    (record,) = pending_moves(ds.base_dir)
    assert record.finished


def test_a_trex_record_keeps_the_phase_digests(tmp_path: Path) -> None:
    variant = _variant(tmp_path, "trex")
    _record_and_move(variant)

    report = variant.ds.reconcile(apply=True, only=("tracking",))

    assert report.errors == ()
    for phase in TRACKING_ROOTS["trex"].phases:
        marker = read_phase_marker(variant.new_root / "seq_a", phase)
        assert marker is not None
        assert marker.run_id == variant.new
        assert marker.params_hash == f"{phase}-digest"
    rows = _rows(Path(variant.index_path))
    assert set(rows["params_hash"]) == {hash_params(variant.settings)}


def test_an_inference_record_moves_the_root_without_an_index(tmp_path: Path) -> None:
    variant = _variant(tmp_path, "infer-pose")
    _record_and_move(variant)

    report = variant.ds.reconcile(apply=True, only=("tracking",))

    assert report.errors == ()
    assert report.backups == ()
    assert not variant.old_root.exists()
    for phase in TRACKING_ROOTS["infer-pose"].phases:
        marker = read_phase_marker(variant.new_root / "seq_b", phase)
        assert marker is not None
        assert (marker.run_id, marker.params_hash) == (variant.new, "")
        assert variant.ds.resolve_path(marker.recorded_output) == (
            variant.new_root.resolve() / "seq_b" / "output.bin"
        )


def test_a_swept_working_root_still_remaps_the_rows(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    shutil.rmtree(variant.old_root)
    _record_and_move(variant)

    report = variant.ds.reconcile(apply=True, only=("tracking",))

    assert report.errors == ()
    assert not variant.new_root.exists()
    rows = _rows(Path(variant.index_path))
    assert set(rows["run_id"]) == {variant.new}
    assert set(rows["camera"]) == {_CAMERA}


@pytest.mark.parametrize("state", ["new-absent", "old-present", "both-absent"])
def test_a_record_of_a_move_not_made_is_discarded(tmp_path: Path, state: str) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    write_move_record(ds, variant.record())
    if state == "both-absent":
        shutil.rmtree(ds.get_root("tracks") / variant.old)
    if state == "old-present":
        _ = shutil.copytree(
            ds.get_root("tracks") / variant.old,
            ds.get_root("tracks") / variant.new,
        )
    before = tree_snapshot(tmp_path)

    dry = ds.reconcile(only=("tracking",))

    assert tree_snapshot(tmp_path) == before
    assert _findings(dry, "tracking") == [
        (variant.old, "identity_shift_relocatable", "none")
    ]
    assert "discard" in dry.findings[0].reason

    applied = ds.reconcile(apply=True, only=("tracking",))

    assert applied.errors == ()
    assert applied.findings == ()
    assert pending_moves(ds.base_dir) == []
    assert variant.old_root.is_dir()
    assert not variant.new_root.exists()
    assert set(_rows(Path(variant.index_path))["run_id"]) == {variant.old}


def test_two_working_roots_keep_the_record(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    _record_and_move(variant, mark=False)
    variant.new_root.mkdir()

    report = variant.ds.reconcile(apply=True, only=("tracking",))

    (error,) = report.errors
    assert str(variant.old_root) in error and str(variant.new_root) in error
    assert variant.old_root.is_dir()
    (record,) = pending_moves(variant.ds.base_dir)
    assert record.tracks_moved and not record.finished


def test_a_stop_after_the_directory_move_is_finished_by_the_next_pass(
    tmp_path: Path,
) -> None:
    variant = _variant(tmp_path)
    _record_and_move(variant)
    _ = shutil.move(str(variant.old_root), str(variant.new_root))

    report = variant.ds.reconcile(apply=True)

    assert report.errors == ()
    assert set(_rows(Path(variant.index_path))["run_id"]) == {variant.new}
    marker = read_phase_marker(
        variant.new_root / "seq_a", TRACKING_ROOTS["sleap"].phases[0]
    )
    assert marker is not None and marker.run_id == variant.new
    assert pending_moves(variant.ds.base_dir) == []


def test_a_move_that_fails_keeps_the_record_for_the_next_pass(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    index_path = Path(variant.index_path)
    _record_and_move(variant)

    def unwritable(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise OSError("the run index cannot be written")

    with monkeypatch.context() as patch:
        patch.setattr(IndexCSV, "remap_run_id", unwritable)
        failed = ds.reconcile(apply=True)

    (error,) = failed.errors
    assert "cannot finish the recorded move" in error
    assert str(move_record_path(ds, variant.record())) in error
    assert list(_rows(index_path)["run_id"]) == [variant.old] * 2
    assert str(index_path) not in failed.pruned
    assert str(index_path) in capsys.readouterr().err
    (record,) = pending_moves(ds.base_dir)
    assert not record.finished

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert list(_rows(index_path)["run_id"]) == [variant.new] * 2
    assert pending_moves(ds.base_dir) == []


def test_a_reindex_before_the_resume_keeps_the_run_rows(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    _record_and_move(variant)
    _ = shutil.move(str(variant.old_root), str(variant.new_root))

    assert ds.reindex(dry_run=False) == {}

    _ = ds.reconcile(apply=True)
    assert list(_rows(Path(variant.index_path))["run_id"]) == [variant.new] * 2


def test_a_reindex_before_the_resume_keeps_the_tracks_rows(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    root, index_path = ds.get_root("tracks"), tracks_index_path(ds)
    write_move_record(
        ds,
        MoveRecord(
            key="tracks",
            old_address=variant.old,
            new_address=variant.new,
            index_path=str(index_path),
            old_root=str(root / variant.old),
            new_root=str(root / variant.new),
        ),
    )
    _ = shutil.move(str(root / variant.old), str(root / variant.new))

    assert ds.reindex(dry_run=False) == {}

    report = ds.reconcile(apply=True, only=("tracks",))
    assert report.errors == ()
    assert list(_rows(index_path)["run_id"]) == [variant.new] * 2


def test_a_reindex_before_the_resume_keeps_the_feature_rows(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    run_id = _run_reader(ds)
    index_path = feature_index_path(ds, f"{_Reader.name}__from__tracks")
    old_root = index_path.parent / run_id
    moved = "0.1-0000000000"
    write_move_record(
        ds,
        MoveRecord(
            key="features",
            old_address=run_id,
            new_address=moved,
            index_path=str(index_path),
            old_root=str(old_root),
            new_root=str(old_root.parent / moved),
        ),
    )
    _ = shutil.move(str(old_root), str(old_root.parent / moved))

    assert ds.reindex(dry_run=False) == {}
    assert ds.reindex_features(dry_run=False) == {}
    assert len(_rows(index_path)) == 2


def test_a_finished_record_does_not_hold_the_reindex_back(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    _record_and_move(variant)
    _ = ds.reconcile(apply=True, only=("tracking",))
    shutil.rmtree(variant.new_root)

    assert ds.reindex(dry_run=False) == {variant.index_path: 2}


@pytest.mark.parametrize("stage", ["root-unmoved", "root-moved", "finished"])
def test_a_refused_run_over_the_old_id_does_not_strand_the_move(
    tmp_path: Path, stage: str
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    old_run = _run_reader(ds)
    _record_and_move(variant)
    if stage == "root-moved":
        _ = shutil.move(str(variant.old_root), str(variant.new_root))
    if stage == "finished":
        _ = ds.reconcile(apply=True, only=("tracking",))
    _recreate_old(variant)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert list(_rows(Path(variant.index_path))["run_id"]) == [variant.new] * 2
    assert (variant.new_root / "seq_a" / "output.bin").is_file()
    # A working directory is never removed, so the one that the refused run made
    # stays where the root had already moved.
    assert variant.old_root.exists() == (stage != "root-unmoved")
    assert old_run not in _feature_ids(ds)
    assert pending_moves(ds.base_dir) == []


def test_a_refused_tracker_run_after_a_failed_move_is_resumed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mosaic.tracking.litpose.dataset_runs import run_litpose
    from mosaic.tracking.litpose.params import LitposeParams

    ds = stub_media_dataset(tmp_path, ["vid1"])

    def media(*cameras: str) -> None:
        write_media_index(
            ds,
            [
                MediaClip(
                    sequence="vid1",
                    filename=f"vid1-{camera}.mp4",
                    camera=camera,
                    video_uuid=f"vid1-{camera}",
                )
                for camera in cameras
            ],
        )

    media("left")
    fake = install_fake_litpose(monkeypatch)
    model = write_litpose_model(tmp_path / "model")

    def track(camera: str = "") -> str:
        params = LitposeParams(model_path=str(model), camera=camera)
        return run_litpose(ds, params, scope_over(("", "vid1")))

    old = track()
    media("left", "right")
    sidecar = read_tracks_variant(ds.get_root("tracks"), old)
    assert sidecar is not None
    settings: dict[str, object] = {**sidecar.params, "camera": _CAMERA}
    new = tracks_run_id(sidecar.op, sidecar.version, settings)
    variant = _Variant(ds, "litpose", old, new, settings, sidecar.version)
    _record_and_move(variant)

    def denied(*args: object) -> None:
        del args
        raise PermissionError("denied")

    with monkeypatch.context() as patch:
        patch.setattr(reconcile_runs.shutil, "move", denied)
        failed = ds.reconcile(apply=True, only=("tracks",))
    assert len(failed.errors) == 1
    with pytest.raises(Exception, match="did not produce tracks"):
        _ = track()

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert variant.new_root.is_dir()
    assert pending_moves(ds.base_dir) == []
    predicted = len(fake.predicted)
    assert track(_CAMERA) == new
    assert len(fake.predicted) == predicted


def test_rows_under_the_old_id_again_keep_the_record(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    _record_and_move(variant)
    _recreate_old(variant)
    add_tracks_table(ds, variant.old, track_table("", "seq_a", n_rows=4))

    report = ds.reconcile(apply=True, only=("tracking", "features"))

    (error,) = report.errors
    assert str(ds.get_root("tracks") / variant.old) in error
    assert "mosaic reindex" in error
    assert not variant.new_root.exists()
    (record,) = pending_moves(ds.base_dir)
    assert record.tracks_moved and not record.finished


def test_a_marked_record_whose_variant_is_gone_is_kept(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    _record_and_move(variant)
    shutil.rmtree(ds.get_root("tracks") / variant.new)

    report = ds.reconcile(apply=True, only=("tracking",))

    (error,) = report.errors
    assert variant.new in error
    assert f"remove the feature runs over {variant.old}" in error
    assert variant.old_root.is_dir()
    assert len(pending_moves(ds.base_dir)) == 1


def test_output_under_both_working_roots_keeps_the_record(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    _record_and_move(variant)
    _ = shutil.copytree(variant.old_root, variant.new_root)

    report = variant.ds.reconcile(apply=True, only=("tracking",))

    (error,) = report.errors
    assert str(variant.old_root) in error
    assert len(pending_moves(variant.ds.base_dir)) == 1


def test_an_unmarked_record_stays_while_the_tracks_move_is_unfinished(
    tmp_path: Path,
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    root = ds.get_root("tracks")
    write_move_record(ds, variant.record())
    write_move_record(
        ds,
        MoveRecord(
            key="tracks",
            old_address=variant.old,
            new_address=variant.new,
            index_path=str(tracks_index_path(ds)),
            old_root=str(root / variant.old),
            new_root=str(root / variant.new),
        ),
    )
    _ = shutil.copytree(root / variant.old, root / variant.new)

    report = ds.reconcile(apply=True, only=("tracking",))

    assert report.findings == ()
    assert sorted(record.key for record in pending_moves(ds.base_dir)) == [
        "tracking",
        "tracks",
    ]


@pytest.mark.parametrize("failing", ["unregistered", "recompute", "params"])
def test_a_run_that_cannot_be_recomputed_keeps_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    old_run = _run_reader(ds)
    storage = f"{_Reader.name}__from__tracks"
    params = feature_index_path(ds, storage).parent / old_run / "params.json"
    recorded = params.read_text()
    _record_and_move(variant)

    with monkeypatch.context() as patch:
        if failing == "unregistered":
            patch.delitem(FEATURES, _Reader.__name__)
        elif failing == "recompute":

            def raising(*args: object, **kwargs: object) -> tuple[str, str]:
                del args, kwargs
                raise RuntimeError("an identity term raises")

            patch.setattr(reconcile_features, "compute_run_id", raising)
        else:
            _ = params.write_text("{")
        first = ds.reconcile(apply=True)

    assert [verdict for _, verdict, _ in _findings(first, "features")] == [
        "unresolvable_pre_provenance"
    ]
    assert len(pending_moves(ds.base_dir)) == 1
    _ = params.write_text(recorded)

    report = ds.reconcile(apply=True)

    assert _findings(report, "features") == [
        (old_run, "identity_shift_relocatable", "relocated")
    ]
    assert pending_moves(ds.base_dir) == []


def test_a_run_with_no_record_of_its_inputs_holds_no_move(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    run_id = _run_reader(ds)
    storage = f"{_Reader.name}__from__tracks"
    (feature_index_path(ds, storage).parent / run_id / "params.json").unlink()
    _record_and_move(variant)

    _ = ds.reconcile(apply=True)

    assert pending_moves(ds.base_dir) == []


def test_a_marker_that_cannot_be_read_keeps_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    phase = TRACKING_ROOTS["sleap"].phases[0]
    _record_and_move(variant)
    read_text = Path.read_text

    def flaky(path: Path, encoding: str | None = None) -> str:
        if path == phase_marker_path(variant.new_root / "seq_a", phase):
            raise OSError("input/output error")
        return read_text(path, encoding=encoding)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_text", flaky)
        failed = ds.reconcile(apply=True)

    (error,) = failed.errors
    assert "input/output error" in error
    (record,) = pending_moves(ds.base_dir)
    assert not record.finished

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    marker = read_phase_marker(variant.new_root / "seq_a", phase)
    assert marker is not None and marker.run_id == variant.new
    assert list(_rows(Path(variant.index_path))["run_id"]) == [variant.new] * 2


@pytest.mark.parametrize("content", ['{"phase": "tr', "newer-schema"])
def test_a_marker_that_does_not_parse_is_reported_and_left(
    tmp_path: Path, content: str
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    phase = TRACKING_ROOTS["sleap"].phases[0]
    path = phase_marker_path(variant.old_root / "seq_a", phase)
    if content == "newer-schema":
        data = json.loads(path.read_text())
        content = json.dumps({**data, "schema_version": 999})
    _ = path.write_text(content)
    _record_and_move(variant)

    report = ds.reconcile(apply=True, only=("tracking",))

    (error,) = report.errors
    left = phase_marker_path(variant.new_root / "seq_a", phase)
    assert str(left) in error
    assert left.read_text() == content
    assert _findings(report, "tracking")[0][2] == "relocated"
    other = read_phase_marker(variant.new_root / "seq_b", phase)
    assert other is not None and other.run_id == variant.new
    (record,) = pending_moves(ds.base_dir)
    assert record.finished


def test_a_pass_without_the_features_keeps_the_finished_record(
    tmp_path: Path,
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    old_run = _run_reader(ds)
    _record_and_move(variant)

    first = ds.reconcile(apply=True, only=("tracking",))
    assert _findings(first, "tracking")
    (record,) = pending_moves(ds.base_dir)
    assert record.finished

    other = ds.reconcile(apply=True, only=("labels", "features"))
    assert pending_moves(ds.base_dir) == [record]
    assert _feature_ids(ds) == {old_run}
    assert other.errors == ()

    later = ds.reconcile(apply=True)

    assert later.errors == ()
    assert _findings(later, "tracking") == []
    assert _findings(later, "features") == [
        (old_run, "identity_shift_relocatable", "relocated")
    ]
    assert pending_moves(ds.base_dir) == []
    (moved,) = _feature_ids(ds)
    assert moved != old_run
    assert _run_reader(ds) == moved


@pytest.mark.parametrize("failing", ["build", "inputs"])
def test_a_run_that_cannot_be_read_keeps_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    old_run = _run_reader(ds)
    _record_and_move(variant)

    with monkeypatch.context() as patch:
        if failing == "build":
            patch.setattr(_Reader, "broken", True)
        else:

            def unreadable(*args: object, **kwargs: object) -> dict[object, str]:
                del args, kwargs
                raise OSError("an input is gone")

            patch.setattr(FeatureReconciler, "_summary_marks", unreadable)
        blocked = ds.reconcile(apply=True)

    assert len(blocked.errors) == 1
    (record,) = pending_moves(ds.base_dir)
    assert record.finished

    report = ds.reconcile(apply=True)

    assert _findings(report, "features") == [
        (old_run, "identity_shift_relocatable", "relocated")
    ]
    assert pending_moves(ds.base_dir) == []


def test_a_dry_run_reports_the_moves_and_writes_nothing(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    old_run = _run_reader(ds)
    _record_and_move(variant)
    before = tree_snapshot(tmp_path)

    report = ds.reconcile()

    assert tree_snapshot(tmp_path) == before
    assert _findings(report, "tracking") == [
        (variant.old, "identity_shift_relocatable", "none")
    ]
    assert _findings(report, "features") == [
        (old_run, "identity_shift_relocatable", "none")
    ]


def test_a_dry_run_reports_a_move_that_the_tracks_pass_would_make(
    tmp_path: Path,
) -> None:
    variant = _variant(tmp_path)
    state = ReconcileState()
    state.record_move("tracking", variant.old, variant.new)
    before = tree_snapshot(tmp_path)

    result = TrackingReconciler(variant.ds).reconcile(state, apply=False)

    assert tree_snapshot(tmp_path) == before
    assert result.errors == ()
    (finding,) = result.findings
    assert (finding.key, finding.old_address, finding.new_address) == (
        "tracking",
        variant.old,
        variant.new,
    )
    assert finding.run_root == str(variant.old_root)
    assert finding.index_path == Path(variant.index_path)


@pytest.mark.parametrize("camera", ["left", "right"])
def test_a_run_naming_a_camera_moves_only_with_that_camera(
    tmp_path: Path, camera: str
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    old_run = _run_reader(ds, camera=camera)
    state = ReconcileState()
    state.record_move("tracks", variant.old, variant.new)
    state.record_move("tracking", variant.old, variant.new)

    before_move = FeatureReconciler(ds).reconcile(state, apply=False)

    _record_and_move(variant)
    report = ds.reconcile(apply=True)

    expected = (
        "identity_shift_relocatable"
        if camera == _CAMERA
        else "identity_shift_recompute"
    )
    assert [finding.verdict for finding in before_move.findings] == [expected]
    assert [verdict for _, verdict, _ in _findings(report, "features")] == [expected]
    if camera != _CAMERA:
        assert _feature_ids(ds) == {old_run}
        (finding,) = [f for f in report.findings if f.key == "features"]
        assert "'right'" in finding.reason
        later = ds.reconcile(apply=True)
        assert [verdict for _, verdict, _ in _findings(later, "features")] == [expected]
        assert [record.key for record in pending_moves(ds.base_dir)] == ["tracking"]
    else:
        assert old_run not in _feature_ids(ds)
        assert pending_moves(ds.base_dir) == []


def _tracks_record(variant: _Variant) -> MoveRecord:
    ds = variant.ds
    root = ds.get_root("tracks")
    return MoveRecord(
        key="tracks",
        old_address=variant.old,
        new_address=variant.new,
        index_path=str(tracks_index_path(ds)),
        old_root=str(root / variant.old),
        new_root=str(root / variant.new),
    )


def _reopened(base: Path, moved: Path) -> Dataset:
    """The dataset of *base*, moved to *moved* and opened there."""
    _ = shutil.move(str(base), str(moved))
    return Dataset(manifest_path=moved / "dataset.yaml").load()


def test_a_record_stores_its_paths_relative_to_the_dataset(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    record = _tracks_record(variant)
    write_move_record(variant.ds, record)

    (path,) = (tmp_path / ".mosaic" / "reconcile" / "moves").glob("*.json")
    data = json.loads(path.read_text())
    assert data["index_path"] == "tracks/index.csv"
    assert data["old_root"] == f"tracks/{variant.old}"
    assert data["new_root"] == f"tracks/{variant.new}"
    (read,) = pending_moves(variant.ds.base_dir)
    assert Path(read.old_root) == tmp_path / "tracks" / variant.old


def test_a_dataset_moved_with_a_pending_record_is_finished(tmp_path: Path) -> None:
    variant = _variant(tmp_path / "before")
    variant.ds.save()
    _record_and_move(variant)
    ds = _reopened(tmp_path / "before", tmp_path / "after")

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    moved = replace(variant, ds=ds)
    assert (moved.new_root / "seq_a" / "output.bin").is_file()
    assert not moved.old_root.exists()
    assert list(_rows(Path(moved.index_path))["run_id"]) == [variant.new] * 2
    assert pending_moves(ds.base_dir) == []


def test_a_moved_dataset_keeps_its_rows_from_a_reindex(tmp_path: Path) -> None:
    variant = _variant(tmp_path / "before")
    ds = variant.ds
    ds.save()
    write_move_record(ds, _tracks_record(variant))
    root = ds.get_root("tracks")
    _ = shutil.move(str(root / variant.old), str(root / variant.new))
    reopened = _reopened(tmp_path / "before", tmp_path / "after")

    assert reopened.reindex(dry_run=False) == {}

    report = reopened.reconcile(apply=True, only=("tracks",))
    assert report.errors == ()
    index = tracks_index_path(reopened)
    assert list(_rows(index)["run_id"]) == [variant.new] * 2


def test_a_record_written_with_absolute_paths_is_finished(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    record = _tracks_record(variant)
    records = tmp_path / ".mosaic" / "reconcile" / "moves"
    records.mkdir(parents=True)
    data = asdict(record)
    del data["source"]
    _ = (records / f"tracks-{variant.old}-00000000.json").write_text(json.dumps(data))
    root = ds.get_root("tracks")
    _ = shutil.move(str(root / variant.old), str(root / variant.new))

    report = ds.reconcile(apply=True, only=("tracks",))

    assert report.errors == ()
    assert list(_rows(tracks_index_path(ds))["run_id"]) == [variant.new] * 2
    assert pending_moves(ds.base_dir) == []


@pytest.mark.parametrize("key", ["tracks", "tracking"])
def test_a_record_naming_a_missing_index_is_an_error(tmp_path: Path, key: str) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    if key == "tracks":
        record = _tracks_record(variant)
        write_move_record(ds, record)
        root = ds.get_root("tracks")
        _ = shutil.move(str(root / variant.old), str(root / variant.new))
        index = tracks_index_path(ds)
    else:
        _record_and_move(variant)
        record = variant.record()
        index = Path(variant.index_path)
    index.unlink()

    report = ds.reconcile(apply=True, only=(key,))

    (error,) = report.errors
    assert str(index) in error
    assert str(move_record_path(ds, record)) in error
    assert list(index.parent.glob("*.backup")) == []
    assert key in [pending.key for pending in pending_moves(ds.base_dir)]
    assert variant.old_root.is_dir()


def test_a_refused_run_after_a_cut_tracks_move_needs_no_action(
    tmp_path: Path,
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    root = ds.get_root("tracks")
    write_move_record(ds, variant.record())
    write_move_record(ds, _tracks_record(variant))
    _ = shutil.move(str(root / variant.old), str(root / variant.new))
    _recreate_old(variant)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert list(_rows(tracks_index_path(ds))["run_id"]) == [variant.new] * 2
    assert list(_rows(Path(variant.index_path))["run_id"]) == [variant.new] * 2
    assert (root / variant.old / "params.json").is_file()
    assert pending_moves(ds.base_dir) == []


def test_two_tracks_directories_with_tables_advise_keeping_the_record(
    tmp_path: Path,
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    root = ds.get_root("tracks")
    write_move_record(ds, _tracks_record(variant))
    _ = shutil.copytree(root / variant.old, root / variant.new)

    report = ds.reconcile(apply=True, only=("tracks",))

    (error,) = [text for text in report.errors if "left both" in text]
    assert "delete the record" not in error
    assert "out of the way" in error
    assert [record.key for record in pending_moves(ds.base_dir)] == ["tracks"]


def test_a_held_record_over_a_reused_id_reports_the_choice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    storage = f"{_Reader.name}__from__tracks"
    before = _run_reader(ds)
    _record_and_move(variant)

    with monkeypatch.context() as patch:
        patch.delitem(FEATURES, _Reader.__name__)
        _ = ds.reconcile(apply=True)
    # A later recording of one camera is tracked under the old id again.
    _recreate_old(variant)
    add_tracks_table(ds, variant.old, track_table("", "single", n_rows=4))
    later = run_feature(ds, _Reader(), scope=Scope(entries=[("", "single")])).run_id

    with monkeypatch.context() as patch:
        patch.delitem(FEATURES, _Reader.__name__)
        snapshot = tree_snapshot(ds.get_root("features"))
        held = ds.reconcile(apply=True)
        assert tree_snapshot(ds.get_root("features")) == snapshot

    assert held.errors == ()
    (finding,) = [f for f in held.findings if f.key == "tracking"]
    (record,) = pending_moves(ds.base_dir)
    assert f"{storage}/{before}" in finding.reason
    assert f"{storage}/{later}" not in finding.reason
    assert str(move_record_path(ds, record)) in finding.reason

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert (before, "identity_shift_relocatable", "relocated") in _findings(
        report, "features"
    )
    assert (later, "ok", "reported") in _findings(report, "features")
    assert later in _feature_ids(ds)
    assert before not in _feature_ids(ds)
    assert pending_moves(ds.base_dir) == []


class _LaterReader(_Reader):
    name = "camera-later-reader"


def test_an_unread_later_run_does_not_hold_a_finished_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    _ = _run_reader(ds)
    _record_and_move(variant)
    with monkeypatch.context() as patch:
        patch.delitem(FEATURES, _Reader.__name__)
        _ = ds.reconcile(apply=True)
    _recreate_old(variant)
    add_tracks_table(ds, variant.old, track_table("", "single", n_rows=4))
    # A feature that this process cannot see reads the new rows.
    _ = run_feature(ds, _LaterReader(), scope=Scope(entries=[("", "single")]))

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert pending_moves(ds.base_dir) == []


def test_an_unfinished_record_over_a_reused_id_is_an_error(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    _record_and_move(variant)
    _recreate_old(variant)
    add_tracks_table(ds, variant.old, track_table("", "single", n_rows=4))

    report = ds.reconcile(apply=True)

    (error,) = [text for text in report.errors if text.startswith("tracking/")]
    assert "was written again" in error
    assert variant.old_root.is_dir()
    assert [record.key for record in pending_moves(ds.base_dir)] == ["tracking"]


def test_a_moved_dataset_finishes_a_record_that_holds_absolute_paths(
    tmp_path: Path,
) -> None:
    variant = _variant(tmp_path / "before")
    variant.ds.save()
    record = variant.record()
    data = asdict(replace(record, tracks_moved=True))
    del data["source"]
    records = tmp_path / "before" / ".mosaic" / "reconcile" / "moves"
    records.mkdir(parents=True)
    _ = (records / f"tracking-{variant.old}-00000000.json").write_text(json.dumps(data))
    _move_tracks(variant)
    ds = _reopened(tmp_path / "before", tmp_path / "after")

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    moved = replace(variant, ds=ds)
    assert (moved.new_root / "seq_a" / "output.bin").is_file()
    assert not moved.old_root.exists()
    assert list(_rows(Path(moved.index_path))["run_id"]) == [variant.new] * 2
    assert pending_moves(ds.base_dir) == []


@pytest.mark.parametrize("what", ["root", "kind"])
def test_a_record_over_removed_working_roots_finishes(
    tmp_path: Path, what: str
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    kind_root = ds.get_root(variant.kind)
    shutil.rmtree(kind_root.parent if what == "root" else kind_root)
    _record_and_move(variant)

    report = ds.reconcile(apply=True)

    assert report.errors == ()
    assert not kind_root.exists()
    assert pending_moves(ds.base_dir) == []


def _write_again(variant: _Variant, sequence: str) -> None:
    """Track *sequence* under the old id of *variant* after its move."""
    _recreate_old(variant)
    add_tracks_table(variant.ds, variant.old, track_table("", sequence, n_rows=4))


def test_a_run_over_a_second_variant_is_from_before_the_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    other = tracks_run_id("sleap", "0.1", {"confidence": 0.9})
    _ = write_tracks_variant(
        ds.get_root("tracks"), other, "sleap", "0.1", {"confidence": 0.9}
    )
    add_tracks_table(ds, other, track_table("", "third", n_rows=4))
    before = _run_reader(ds)
    _record_and_move(variant)
    with monkeypatch.context() as patch:
        patch.delitem(FEATURES, _Reader.__name__)
        _ = ds.reconcile(apply=True)
        _write_again(variant, "single")
        held = ds.reconcile(apply=True)

    (finding,) = [f for f in held.findings if f.key == "tracking"]
    assert finding.action == "reported"
    assert f"{_Reader.name}__from__tracks/{before}" in finding.reason
    assert [record.key for record in pending_moves(ds.base_dir)] == ["tracking"]

    report = ds.reconcile(apply=True)

    assert (before, "identity_shift_relocatable", "relocated") in _findings(
        report, "features"
    )
    assert pending_moves(ds.base_dir) == []


def test_a_run_sharing_an_entry_with_the_new_rows_is_named_and_left(
    tmp_path: Path,
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    before = _run_reader(ds)
    _record_and_move(variant)
    _ = ds.reconcile(apply=True, only=("tracking",))
    _write_again(variant, "seq_a")

    report = ds.reconcile(apply=True)

    (finding,) = [f for f in report.findings if f.key == "tracking"]
    assert (
        "Cannot be told apart, to compute again: "
        f"{_Reader.name}__from__tracks/{before}" in finding.reason
    )
    assert before in _feature_ids(ds)
    assert (before, "identity_shift_recompute", "reported") in _findings(
        report, "features"
    )
    assert [record.key for record in pending_moves(ds.base_dir)] == ["tracking"]


def test_a_run_over_a_moved_variant_without_rows_keeps_the_record(
    tmp_path: Path,
) -> None:
    variant = _variant(tmp_path)
    ds = variant.ds
    before = _run_reader(ds)
    _record_and_move(variant)
    _ = ds.reconcile(apply=True, only=("tracking",))
    for table in (ds.get_root("tracks") / variant.new).glob("*.parquet"):
        table.unlink()
    _ = ds.reindex(dry_run=False)
    _write_again(variant, "single")

    report = ds.reconcile(apply=True)

    (finding,) = [f for f in report.findings if f.key == "tracking"]
    assert (
        "No row tells what they read, to compute again: "
        f"{_Reader.name}__from__tracks/{before}" in finding.reason
    )
    assert (before, "identity_shift_recompute", "reported") in _findings(
        report, "features"
    )
    assert before in _feature_ids(ds)
    assert [record.key for record in pending_moves(ds.base_dir)] == ["tracking"]


def test_naming_tracks_brings_the_tracking_pass(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)

    keys = [rec.key for rec in identity_reconcilers(ds, ("tracks",))]

    assert sorted(keys) == ["tracking", "tracks"]


def test_known_keys_list_the_tracking_pass_once_ops_are_registered() -> None:
    code = (
        "from mosaic.core.pipeline.reconcile import known_keys\n"
        "from mosaic.tracking import register_ops\n"
        "register_ops()\n"
        "print('tracking' in known_keys())"
    )

    assert run_fresh(code) == "True"


def test_a_record_written_without_finished_reads_unfinished(tmp_path: Path) -> None:
    variant = _variant(tmp_path)
    write_move_record(variant.ds, variant.record())
    (path,) = (tmp_path / ".mosaic" / "reconcile" / "moves").glob("*.json")
    data = json.loads(path.read_text())
    del data["finished"], data["tracks_moved"]
    _ = path.write_text(json.dumps(data))

    assert pending_moves(variant.ds.base_dir) == [
        replace(variant.record(), finished=False)
    ]
