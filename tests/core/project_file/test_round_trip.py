"""Exporting a dataset that holds all its files, and importing it."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import tracemalloc
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import BinaryIO, NamedTuple

import pandas as pd
import pytest
import yaml

from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.file_names import one_file
from mosaic.core.manifest import MANAGED_BY_KEY, DatasetLink, TracksScanSource
from mosaic.core.pipeline import index_commit
from mosaic.core.pipeline.commit import UncommittedRows
from mosaic.core.pipeline.dataset_indexes import iter_dataset_indexes
from mosaic.core.pipeline.dataset_lock import DatasetLockHeld, shared_dataset_lock
from mosaic.core.pipeline.file_digest import output_digest
from mosaic.core.pipeline.generations import is_tracked
from mosaic.core.annotations.projection import (
    COCO_EXPORT_FILENAME,
)
from mosaic.core.pipeline.label_series_index import write_series_revision
from mosaic.core.pipeline.models import DATA_YAML_KINDS
from mosaic.core.pipeline.graph import (
    run_pipeline,
    save_recipe,
    submit_request,
)
from mosaic.core.pipeline.graph.store import request_path
from mosaic.core.pipeline.rows_file import index_frame_from_bytes
from mosaic.core.pipeline.visibility import OS_VIEW
from mosaic.core.project_file import export_dataset, import_dataset, plan_export
from mosaic.core.project_file import plan as planning
from mosaic.core.project_file import write
from mosaic.core.project_file.documents import (
    ExportRefusedError,
    ImportRefusedError,
    PlannedMember,
    ProjectHeader,
    Report,
)
from mosaic.core.scope import Scope
from mosaic.tracking.ops.convert import ConvertPointsOp
from mosaic.tracking.ops.prepare import PrepareTrainingDataOp
from tests.helpers import (
    SPEED_OF_CONVERTED_STEP,
    add_media_sequence,
    assert_tree_unchanged,
    calms21_dataset,
    converting_recipe,
    entry_predictions,
    event_set,
    key_append,
    make_dataset,
    planned_text,
    record_entry_predictions,
    record_entry_selection,
    register_trained_model,
    register_training_run,
    round_recipe,
    tag_table,
    track_index,
    training_record,
    tree_snapshot,
    write_driver_lease,
    write_revision,
    write_rows_file,
    write_tags,
)

_UNIQUE = "qzx-origin-7141"


class Original(NamedTuple):
    """A dataset with every kind of file, and the folder it lies below."""

    ds: Dataset
    home: Path


def _rows(index: Path) -> list[dict[str, str]]:
    frame = index_frame_from_bytes(index.read_bytes())
    return [
        {str(column): str(value) for column, value in zip(frame.columns, row)}
        for row in frame.to_numpy().tolist()
    ]


def _set_cells(index: Path, column: str, values: list[str]) -> None:
    frame = index_frame_from_bytes(index.read_bytes())
    frame[column] = values
    _ = index.write_text(frame.to_csv(index=False))


def _frames_runs(ds: Dataset) -> None:
    """A frames run over two clips, and one whose manifest names absolute paths."""
    from mosaic.tracking import extract_frames
    from mosaic.tracking.frame_extraction import ExtractFramesParams

    add_media_sequence(ds, "seq_a")
    add_media_sequence(ds, "seq_b", videos=("c.mp4",))
    add_media_sequence(ds, "seq_c", videos=("d.mp4",))
    for name in ("seq_a", "seq_b", "seq_c"):
        _ = extract_frames(
            ds,
            ExtractFramesParams(n_frames=2, method="uniform"),
            scope=Scope(entries=[("", name)]),
        )
    index = ds.get_root("frames") / "uniform" / "index.csv"
    rows = _rows(index)
    digests = [row["output_digest"] for row in rows]
    for position, row in enumerate(rows):
        folder = ds.resolve_path(row["abs_path"])
        run_info = folder / "run_info.json"
        document = json.loads(run_info.read_text())
        if row["sequence"] == "seq_b":
            document["output_dir"] = str(folder)
            document["video_path"] = str(ds.resolve_path(document["video_path"]))
            document["manifest_path"] = str(run_info)
            _ = run_info.write_text(json.dumps(document))
            digests[position] = output_digest(folder)
        if row["sequence"] == "seq_c":
            digests[position] = "0" * 32
    _set_cells(index, "output_digest", digests)


def _other_kinds(ds: Dataset) -> None:
    """A trained model, a selection, predictions, tags and a keypoint revision."""
    run_root = register_training_run(
        ds, "train-pose", "trained", record=training_record(640)
    )
    register_trained_model(
        ds, "train-point", "point", run_root / "best.pt", data_path=ds.base_dir / "raw"
    )
    _ = record_entry_selection(
        ds, run_id="select", group="", sequence="seq_a", frames=[1, 2]
    )
    predictions = entry_predictions(
        frames_run_id="uniform-0", group="", sequence="seq_a"
    )
    _ = record_entry_predictions(ds, predictions, run_id="predict")
    table = tag_table({("train", "first"): {"cohort": "a"}}, {"cohort": "text"})
    _ = write_tags(ds, table)
    _ = write_series_revision(
        ds,
        series="keypoints",
        key="17-mice",
        payload=json.dumps({"images": ["images/a.png"]}).encode(),
        exports={COCO_EXPORT_FILENAME: b"{}"},
        origin={},
        n_records=1,
    )


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Original:
    """A dataset built once: conversion, features, a fit, frames and a revision."""
    home = tmp_path_factory.mktemp("built") / _UNIQUE
    ds = calms21_dataset(
        home / "dataset",
        {"train": {"mouse": {"first": 40, "second": 40}}},
        seed=3,
        n_classes=2,
    )
    _ = run_pipeline(ds, round_recipe())
    _ = save_recipe(ds.base_dir, round_recipe())
    _ = submit_request(ds, round_recipe())
    _frames_runs(ds)
    _ = write_revision(ds, "scoring", event_set())
    _other_kinds(ds)
    model = ds.get_root("models") / "convert-points" / "run"
    model.mkdir(parents=True)
    _ = (model / "data.yaml").write_text(
        yaml.safe_dump({"path": str(model), "train": "images", "names": ["a"]})
    )
    index = model.parent / "index.csv"
    _ = index.write_text(
        pd.DataFrame(
            [
                {
                    "run_id": "run",
                    "abs_path": str(model),
                    "data_yaml": str(model / "data.yaml"),
                    "data_path": "/elsewhere/training",
                    "base_model": "/elsewhere/base.pt",
                }
            ]
        ).to_csv(index=False)
    )
    return Original(ds, home)


def _export(ds: Dataset, tmp_path: Path, name: str = "out.mosaic") -> Path:
    out = tmp_path / name
    _ = export_dataset(ds, out)
    return out


def _state(root: Path) -> dict[str, tuple[bytes, int]]:
    """The bytes and time of every file under *root* but the dataset lock's."""
    return {
        path.relative_to(root).as_posix(): (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file() and "dataset.lock" not in path.relative_to(root).as_posix()
    }


def test_a_dataset_with_everything_inside_round_trips(tmp_path: Path) -> None:
    ds = calms21_dataset(
        tmp_path / "home" / "dataset",
        {"train": {"mouse": {"first": 40, "second": 40}}},
        seed=3,
        n_classes=2,
    )
    _ = run_pipeline(ds, round_recipe())
    before = planned_text(ds, round_recipe())
    assert {step["status"] for step in json.loads(before)["steps"]} == {"complete"}
    out = _export(ds, tmp_path)
    _ = (tmp_path / "home").rename(tmp_path / "gone")

    result = import_dataset(out, tmp_path / "imported")

    folder = tmp_path / "imported"
    assert result.manifest == folder / "dataset.yaml"
    with tarfile.open(out) as tar:
        members = {
            name.removeprefix("dataset/")
            for name in tar.getnames()
            if name.startswith("dataset/")
        }
    files = {
        path.relative_to(folder).as_posix()
        for path in folder.rglob("*")
        if path.is_file()
    }
    assert files == members
    for name in members:
        if name != "dataset.yaml" and not name.endswith(".csv"):
            copied = (folder / name).stat().st_mtime_ns
            assert copied == (tmp_path / "gone" / "dataset" / name).stat().st_mtime_ns
    assert planned_text(open_dataset(result.manifest), round_recipe()) == before


def test_the_original_is_unchanged(built: Original, tmp_path: Path) -> None:
    before = _state(built.ds.base_dir)

    out = _export(built.ds, tmp_path)
    _ = plan_export(built.ds)
    _ = import_dataset(out, tmp_path / "imported")

    assert _state(built.ds.base_dir) == before


def test_no_document_names_the_original(built: Original, tmp_path: Path) -> None:
    out = _export(built.ds, tmp_path)
    unpacked = tmp_path / "unpacked"
    with tarfile.open(out) as tar:
        tar.extractall(unpacked, filter="data")

    hits: list[str] = []
    for path in sorted((unpacked / "dataset").rglob("*")):
        suffix = path.suffix.lower()
        if not path.is_file() or suffix not in (
            ".csv",
            ".json",
            ".jsonl",
            ".yaml",
            ".yml",
        ):
            continue
        name = path.relative_to(unpacked / "dataset").as_posix()
        if _is_provenance(name):
            continue
        text = path.read_text(encoding="utf-8")
        if _UNIQUE not in text:
            continue
        hits.append(f"{name}: {text[max(text.find(_UNIQUE) - 160, 0) :][:240]}")
    assert not hits, "\n".join(hits)


def _is_provenance(name: str) -> bool:
    """Whether the file of *name* keeps paths as provenance or identity.

    Run params, recipes and requests record what ran, as it ran.
    """
    return name.startswith(".mosaic/pipelines/") or Path(name).name in (
        "params.json",
        "run_params.json",
    )


def test_every_recorded_output_digest_matches(built: Original, tmp_path: Path) -> None:
    out = _export(built.ds, tmp_path)

    result = import_dataset(out, tmp_path / "imported")

    imported = open_dataset(result.manifest)
    checked = 0
    differed: list[str] = []
    for index in iter_dataset_indexes(imported):
        if not index.path.is_file():
            continue
        for row in _rows(index.path):
            recorded = row.get("output_digest", "")
            if not recorded:
                continue
            path = imported.resolve_path(row["abs_path"])
            if recorded == "0" * 32:
                differed.append(row["sequence"])
                assert output_digest(path) != recorded
                continue
            checked += 1
            assert output_digest(path) == recorded, row
    assert checked > 3
    assert differed == ["seq_c"]


def test_the_manifest_and_the_frames_runs_are_relative(
    built: Original, tmp_path: Path
) -> None:
    out = _export(built.ds, tmp_path)
    result = import_dataset(out, tmp_path / "imported")
    imported = open_dataset(result.manifest)

    assert str(built.home) not in result.manifest.read_text()
    index = imported.get_root("frames") / "uniform" / "index.csv"
    for row in _rows(index):
        run_info = imported.resolve_path(row["abs_path"]) / "run_info.json"
        assert str(built.home) not in run_info.read_text()
    data = imported.get_root("models") / "convert-points" / "run" / "data.yaml"
    assert "path" not in yaml.safe_load(data.read_text())


def test_provenance_outside_the_dataset_is_listed(built: Original) -> None:
    plan = plan_export(built.ds)

    listed = {
        (kept.file, kept.field, kept.path, kept.reason)
        for kept in plan.report.kept_paths
    }
    index = "models/convert-points/index.csv"
    assert plan.refusals == ()
    assert (index, "data_path", "/elsewhere/training", "outside_provenance") in listed
    assert (index, "base_model", "/elsewhere/base.pt", "outside_provenance") in listed
    assert any("users and hosts" in note for note in plan.report.notes)


def test_managed_by_is_removed(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    text = ds.manifest_path.read_text()
    _ = ds.manifest_path.write_text(f"{text}{MANAGED_BY_KEY}: a-service\n")
    ds = open_dataset(ds.manifest_path)
    assert ds.manifest.is_managed

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert not open_dataset(result.manifest).manifest.is_managed
    assert MANAGED_BY_KEY not in result.manifest.read_text()
    assert ds.manifest_path.read_text().endswith("a-service\n")


def test_the_uuid_is_kept(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds", uuid="1234-abcd")

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert open_dataset(result.manifest).uuid == "1234-abcd"
    assert result.project.dataset.uuid == "1234-abcd"


def test_a_json_manifest_stays_json(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    manifest = ds.manifest_path.with_name("dataset.json")
    _ = manifest.write_text(json.dumps(yaml.safe_load(ds.manifest_path.read_text())))
    ds.manifest_path.unlink()

    result = import_dataset(
        _export(open_dataset(manifest), tmp_path), tmp_path / "imported"
    )

    assert result.manifest.name == "dataset.json"
    assert json.loads(result.manifest.read_text())["name"] == "t"


def test_an_error_in_the_report_leaves_no_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from mosaic.core.project_file import read

    ds = make_dataset(tmp_path / "ds")
    out = _export(ds, tmp_path)
    target = tmp_path / "work"
    target.mkdir()

    def fail(base_dir: Path) -> tuple[str, ...]:
        msg = "no report"
        raise RuntimeError(msg)

    monkeypatch.setattr(read, "requests_to_report", fail)

    with pytest.raises(RuntimeError, match="no report"):
        _ = import_dataset(out, target / "imported")

    assert list(target.iterdir()) == []


def test_the_report_names_definitions_and_models(
    built: Original, tmp_path: Path
) -> None:
    folder = built.ds.get_root("feature_definitions")
    folder.mkdir(parents=True, exist_ok=True)
    helper = folder / "helper.py"
    _ = helper.write_text("VALUE = 1\n")
    try:
        result = import_dataset(_export(built.ds, tmp_path), tmp_path / "imported")
    finally:
        helper.unlink()

    assert "helper.py" in result.definitions
    assert sorted((model.kind, model.run_id) for model in result.models) == [
        ("convert-points", "run"),
        ("train-point", "point"),
        ("train-pose", "trained"),
    ]


def test_a_missing_parent_folder_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    with pytest.raises(ExportRefusedError) as export:
        _ = export_dataset(ds, tmp_path / "none" / "out.mosaic")
    out = _export(ds, tmp_path)
    with pytest.raises(ImportRefusedError) as imported:
        _ = import_dataset(out, tmp_path / "none" / "imported")

    assert export.value.reason == "no_folder"
    assert imported.value.reason == "no_folder"
    assert not (tmp_path / "none").exists()


def test_a_file_inside_the_dataset_is_not_written(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")

    with pytest.raises(ExportRefusedError) as refused:
        _ = export_dataset(ds, ds.base_dir / "features" / "out.mosaic")

    assert refused.value.reason == "out_inside_dataset"
    assert list((ds.base_dir / "features").iterdir()) == []


def _write_outside(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "one.csv"
    _ = path.write_text("a,b\n1,2\n")
    return path


def _outside_source(ds: Dataset, tmp_path: Path) -> str:
    folder = _write_outside(tmp_path / "elsewhere").parent
    ds.add_scan_source(
        TracksScanSource(
            id="far", path=str(folder), patterns=("*.csv",), src_format="trex_npz"
        )
    )
    return str(folder)


def _outside_relative_row(ds: Dataset, tmp_path: Path) -> str:
    index = ds.get_root("features") / "index.csv"
    _ = index.write_text(pd.DataFrame([{"abs_path": "../x.csv"}]).to_csv(index=False))
    return "../x.csv"


def _outside_images(ds: Dataset, tmp_path: Path) -> str:
    folder = ds.get_root("labels_raw") / "keypoints" / "17" / "rev1"
    folder.mkdir(parents=True)
    _ = (folder / "manifest.json").write_text(json.dumps({"image_root": "/images"}))
    _ = (folder / "annotations.mosaic.json").write_text("{}")
    return "labels_raw/keypoints/17/rev1/manifest.json"


def _declared_link(ds: Dataset, tmp_path: Path) -> str:
    other = make_dataset(tmp_path / "other", name="other")
    ds.add_link(DatasetLink(id="lib", path=str(other.base_dir)))
    return "lib"


@pytest.mark.parametrize(
    ("make", "reason"),
    [
        (_outside_relative_row, "outside_files"),
        (_outside_images, "outside_revision"),
        (_declared_link, "links"),
    ],
)
def test_what_a_later_version_copies_is_refused(
    make: Callable[[Dataset, Path], str], reason: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    named = make(ds, tmp_path)
    out = tmp_path / "out.mosaic"

    planned = plan_export(ds)
    with pytest.raises(ExportRefusedError) as refused:
        _ = export_dataset(ds, out)

    assert [refusal.reason for refusal in planned.refusals] == [reason]
    assert refused.value.reason == reason
    assert any(named in path for path in refused.value.paths)
    assert not out.exists()


@pytest.mark.parametrize(
    "where",
    [
        "tracks_raw/linked.csv",
        "labels_raw/folder",
        "raw/linked.csv",
        "media_raw/broken.mp4",
    ],
)
def test_a_link_in_a_raw_folder_is_refused(where: str, tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    (ds.base_dir / "raw").mkdir()
    ds.add_scan_source(
        TracksScanSource(
            id="raw", path="raw", patterns=("*.csv",), src_format="trex_npz"
        )
    )
    link = ds.base_dir / where
    link.parent.mkdir(parents=True, exist_ok=True)
    target = ds.base_dir / "features" / "nothing"
    if "broken" not in where:
        _ = target.write_text("x")
    link.symlink_to(target)

    plan = plan_export(ds)

    assert [(refusal.reason, refusal.paths) for refusal in plan.refusals] == [
        ("raw_link", (where,))
    ]


def _link_above_a_source(ds: Dataset, tmp_path: Path) -> str:
    (tmp_path / "elsewhere" / "raw").mkdir(parents=True)
    (ds.base_dir / "deep").symlink_to(tmp_path / "elsewhere")
    ds.add_scan_source(
        TracksScanSource(
            id="deep", path="deep/raw", patterns=("*.csv",), src_format="trex_npz"
        )
    )
    return "deep"


def test_a_link_above_a_source_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    where = _link_above_a_source(ds, tmp_path)

    plan = plan_export(ds)

    raw = [r.paths for r in plan.refusals if r.reason == "raw_link"]
    assert raw == [(where,)]


def test_a_declared_root_outside_the_dataset_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    document = yaml.safe_load(ds.manifest_path.read_text())
    document["roots"]["extra"] = str(outside)
    _ = ds.manifest_path.write_text(yaml.safe_dump(document))

    plan = plan_export(ds)

    assert [(refusal.reason, refusal.paths) for refusal in plan.refusals] == [
        ("outside_files", (str(outside.resolve()),))
    ]


def test_an_out_of_date_dataset_exports_what_is_on_disk(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    held = open_dataset(ds.manifest_path)
    folder = _outside_source(ds, tmp_path)
    _ = _declared_link(ds, tmp_path)

    planned = plan_export(held)
    with pytest.raises(ExportRefusedError) as refused:
        _ = export_dataset(held, tmp_path / "out.mosaic")

    assert [refusal.reason for refusal in planned.refusals] == ["links"]
    assert refused.value.reason == "links"
    assert [line.source for line in planned.report.copied_in] == [
        str(Path(folder).resolve() / "one.csv")
    ]


def test_a_manifest_edited_during_the_export_refuses_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    real = planning.reopen_dataset

    def read_then_edit(held: Dataset) -> Dataset:
        opened = real(held)
        _ = _outside_source(open_dataset(held.manifest_path), tmp_path)
        return opened

    monkeypatch.setattr(planning, "reopen_dataset", read_then_edit)

    with pytest.raises(ExportRefusedError) as refused:
        _ = export_dataset(ds, tmp_path / "out.mosaic")

    assert refused.value.reason == "changed"
    assert not (tmp_path / "out.mosaic").exists()


def test_a_request_that_does_not_read_is_named(tmp_path: Path) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"mouse": {"first": 40}}}, seed=3)
    readable = submit_request(ds, converting_recipe(SPEED_OF_CONVERTED_STEP))
    broken = "0" * 25 + "1"
    _ = request_path(ds.base_dir, broken).write_text('{"request_id": ')

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert result.running_requests == (readable.request.request_id,)
    assert result.unreadable_requests == (broken,)


def _link_out(folder: Path, target: Path) -> None:
    """Replace the empty folder by a link to the new folder *target*."""
    folder.rmdir()
    target.mkdir(parents=True)
    folder.symlink_to(target)


def test_folders_that_are_links_are_replaced_by_their_content(tmp_path: Path) -> None:
    ds = calms21_dataset(
        tmp_path / "home" / "dataset",
        {"train": {"mouse": {"first": 40, "second": 40}}},
        seed=3,
        n_classes=2,
    )
    big = tmp_path / "home" / "big"
    for name in ("features", "media", "models"):
        folder = ds.base_dir / name
        folder.mkdir(exist_ok=True)
        if name == "media":
            (folder / "frames").mkdir(exist_ok=True)
            _link_out(folder / "frames", big / "frames")
        else:
            _link_out(folder, big / name)
    (ds.base_dir / "zz-features").symlink_to(big / "features")
    _ = run_pipeline(ds, round_recipe())
    _frames_runs(ds)
    weights = ds.get_root("models") / "train-point" / "point" / "best.pt"
    weights.parent.mkdir(parents=True)
    _ = weights.write_bytes(b"weights")
    register_trained_model(
        ds, "train-point", "point", weights, data_path=ds.get_root("models")
    )
    before = planned_text(ds, round_recipe())
    index = next(ds.get_root("features").glob("speed-angvel*/index.csv"))
    assert all(row["abs_path"].startswith(str(big.resolve())) for row in _rows(index))
    relative = Path("features") / index.relative_to(ds.get_root("features"))

    planned = plan_export(ds)
    out = _export(ds, tmp_path)
    _ = (tmp_path / "home").rename(tmp_path / "gone")
    result = import_dataset(out, tmp_path / "imported")

    imported = open_dataset(result.manifest)
    copied = {(c.member, c.source, c.kind, c.link) for c in planned.report.copied_in}
    assert copied == {
        (f"dataset/{member}", str((big / target).resolve()), "link_target", "")
        for member, target in (
            ("features", "features"),
            ("media/frames", "frames"),
            ("models", "models"),
            ("zz-features", "features"),
        )
    }
    assert result.report.copied_in == planned.report.copied_in
    assert not any(path.is_symlink() for path in imported.base_dir.rglob("*"))
    for found in iter_dataset_indexes(imported):
        if found.path.is_file():
            assert str(big) not in found.path.read_text(), found.path
    copy = imported.base_dir / relative
    assert all(row["abs_path"].startswith("features/") for row in _rows(copy))
    for info in imported.base_dir.rglob("run_info.json"):
        assert str(big) not in info.read_text()
    for row in _rows(imported.get_root("frames") / "uniform" / "index.csv"):
        if row["sequence"] != "seq_c":
            folder = imported.resolve_path(row["abs_path"])
            assert output_digest(folder) == row["output_digest"]
    assert planned_text(imported, round_recipe()) == before


def test_an_index_is_digested_after_the_indexes_below_its_folder(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    models = ds.get_root("models")
    (models / "pose").mkdir(parents=True)
    _ = (models / "pose" / "index.csv").write_text(
        pd.DataFrame([{"abs_path": str(models / "pose")}]).to_csv(index=False)
    )
    outer = ds.get_root("labels") / "index.csv"
    outer.parent.mkdir(parents=True, exist_ok=True)
    row = {"abs_path": "models", "output_digest": output_digest(models)}
    _ = outer.write_text(pd.DataFrame([row]).to_csv(index=False))

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    folder = result.manifest.parent
    [written] = _rows(folder / "labels" / "index.csv")
    assert written["output_digest"] != row["output_digest"]
    assert written["output_digest"] == output_digest(folder / "models")


_USERS_FOLDERS = [
    "yolo",
    "models",
    "models/my-model",
    "models/train-pose/run",
    "models/convert-points",
    "models/convert-points/run/export",
    "features/convert-points/run",
]


def _file_of(ds: Dataset, name: str, content: str) -> Path:
    path = ds.base_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(content)
    return path


def _data_yaml(ds: Dataset, folder: str, content: str) -> Path:
    return _file_of(ds, f"{folder}/data.yaml", content)


def _yaml_notes(report: Report, name: str) -> list[str]:
    """The notes of *report* that name *name*."""
    return [note for note in report.notes if name in note.split(" ")[0]]


def _yaml_report(report: Report) -> tuple[set[tuple[str, str, str]], list[str]]:
    """The kept paths of the ``data.yaml`` files and the notes that name one."""
    kept = {
        (line.field, line.path, line.reason)
        for line in report.kept_paths
        if line.file.endswith("data.yaml")
    }
    return kept, [note for note in report.notes if "data.yaml" in note]


def _removed_note(relative: str) -> str:
    return (
        f"`{relative}`: the `path:` line is removed, because it named the folder of "
        "the file in the exported dataset"
    )


def _leading_note(relative: str, *spellings: str) -> str:
    named = ", ".join(f"`{spelling}`" for spelling in spellings)
    return (
        f"`{relative}` keeps {named}, which leads into the exported dataset. A "
        "training on it in the copy reads the images there and deletes their label "
        "caches, for as long as that dataset is there"
    )


@pytest.mark.parametrize("folder", _USERS_FOLDERS)
def test_a_users_data_yaml_loses_a_path_of_its_own_folder(
    folder: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = _data_yaml(ds, folder, f"# mine\npath: {ds.base_dir / folder}\nnc: 1\n")

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    relative = path.relative_to(ds.base_dir).as_posix()
    assert (result.manifest.parent / relative).read_text() == "# mine\nnc: 1\n"
    assert _yaml_report(result.report) == (set(), [_removed_note(relative)])


def test_a_path_through_a_link_to_the_dataset_is_removed(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    (tmp_path / "link").symlink_to(ds.base_dir)
    _ = _data_yaml(ds, "yolo", f"path: {tmp_path / 'link' / 'yolo'}\nnc: 1\n")

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    copied = result.manifest.parent / "yolo" / "data.yaml"
    assert copied.read_text() == "nc: 1\n"


@pytest.mark.parametrize(
    "content",
    [
        "# mine\ntrain: images\n",
        "path: .\ntrain: images\n",
        "path: ../yolo\ntrain: ../yolo/images\n",
    ],
    ids=["no_path", "relative", "relative_through_the_parent"],
)
def test_a_data_yaml_that_stays_in_its_dataset_is_copied_as_it_is(
    content: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _data_yaml(ds, "yolo", content)

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert (result.manifest.parent / "yolo" / "data.yaml").read_text() == content
    assert _yaml_report(result.report) == (set(), [])


def test_absolute_paths_outside_the_dataset_are_listed(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    away = tmp_path / "away"
    content = (
        f"path: {away}\ntrain: {away / 't'}\nval: [{away / 'v'}, images]\n"
        f"test: {away / 'e'}\n"
    )
    _ = _data_yaml(ds, "yolo", content)

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert (result.manifest.parent / "yolo" / "data.yaml").read_text() == content
    kept, notes = _yaml_report(result.report)
    assert kept == {
        ("path", str(away), "outside_provenance"),
        ("train", str(away / "t"), "outside_provenance"),
        ("val", str(away / "v"), "outside_provenance"),
        ("test", str(away / "e"), "outside_provenance"),
    }
    assert notes == []


@pytest.mark.parametrize("key", ["path", "train", "val", "test"])
def test_an_absolute_path_into_the_dataset_is_listed_and_noted(
    key: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    value = str(ds.base_dir / "other")
    content = f"{key}: {value}\n"
    _ = _data_yaml(ds, "yolo", content)

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert (result.manifest.parent / "yolo" / "data.yaml").read_text() == content
    assert _yaml_report(result.report) == (
        {(key, value, "outside_provenance")},
        [_leading_note("yolo/data.yaml", f"{key}: {value}")],
    )


def test_a_split_beside_a_removed_path_is_listed_and_noted(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    folder = ds.base_dir / "yolo"
    value = str(folder / "images")
    _ = _data_yaml(ds, "yolo", f"path: {folder}\ntrain: {value}\n")

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert _yaml_report(result.report) == (
        {("train", value, "outside_provenance")},
        [
            _removed_note("yolo/data.yaml"),
            _leading_note("yolo/data.yaml", f"train: {value}"),
        ],
    )


@pytest.mark.parametrize(
    ("content", "spellings"),
    [
        pytest.param(
            "path: ../../ds/yolo\n", ["path: ../../ds/yolo"], id="relative_path"
        ),
        pytest.param(
            "train: ../../ds/images\n",
            ["train: ../../ds/images"],
            id="relative_split",
        ),
        pytest.param(
            "path: {home}\ntrain: ds/images\n",
            ["path: {home}"],
            id="split_below_an_outer_path",
        ),
    ],
)
def test_a_spelling_that_leaves_the_dataset_and_returns_is_noted(
    content: str, spellings: list[str], tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _data_yaml(ds, "yolo", content.format(home=tmp_path))

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    _kept, notes = _yaml_report(result.report)
    named = [spelling.format(home=tmp_path) for spelling in spellings]
    assert notes == [_leading_note("yolo/data.yaml", *named)]


@pytest.mark.parametrize("folder", ["tracks_raw", "raw"])
def test_a_data_yaml_among_raw_files_is_copied_as_it_is(
    folder: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    (ds.base_dir / folder).mkdir(exist_ok=True)
    ds.add_scan_source(
        TracksScanSource(
            id="raw", path="raw", patterns=("*.csv",), src_format="trex_npz"
        )
    )
    value = str(ds.base_dir / folder)
    content = f"path: {value}\ntrain: images\n"
    _ = _data_yaml(ds, folder, content)

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    copied = result.manifest.parent / folder / "data.yaml"
    assert copied.read_text() == content
    assert _yaml_report(result.report) == (
        {("path", value, "outside_provenance")},
        [_leading_note(f"{folder}/data.yaml", f"path: {value}")],
    )


@pytest.mark.parametrize("kind", ["convert-points", "prepare-training-data"])
def test_a_preparation_data_yaml_loses_its_path(kind: str, tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = ds.get_root("models") / kind / "run" / "data.yaml"
    path.parent.mkdir(parents=True)
    _ = path.write_text(f"path: {path.parent}\ntrain: images\n")

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    copied = result.manifest.parent / path.relative_to(ds.base_dir)
    assert copied.read_text() == "train: images\n"
    assert _yaml_report(result.report) == (set(), [])


def test_a_preparation_among_raw_files_loses_its_path(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    ds.add_scan_source(
        TracksScanSource(
            id="raw", path="models", patterns=("*.npz",), src_format="trex_npz"
        )
    )
    path = ds.get_root("models") / "convert-points" / "run" / "data.yaml"
    path.parent.mkdir(parents=True)
    _ = path.write_text(f"path: {path.parent}\nnc: 1\n")

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    copied = result.manifest.parent / path.relative_to(ds.base_dir)
    assert copied.read_text() == "nc: 1\n"


def test_a_data_yaml_in_a_linked_folder_is_judged_by_its_target(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    target = tmp_path / "elsewhere"
    target.mkdir()
    (ds.base_dir / "yolo").symlink_to(target)
    value = str(target / "images")
    _ = (target / "data.yaml").write_text(f"path: {target}\ntrain: {value}\n")

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert _yaml_report(result.report) == (
        {("train", value, "outside_provenance")},
        [
            _removed_note("yolo/data.yaml"),
            _leading_note("yolo/data.yaml", f"train: {value}"),
        ],
    )


_TRAINING_SET = "# mine\npath: {folder}\ntrain: images\nnc: 1\n"


@pytest.mark.parametrize(
    "name",
    [
        "yolo/bees.yaml",
        "yolo/bees.yml",
        "yolo/BEES.YAML",
        "models/my-model/bees.yaml",
        "models/convert-points/run/bees.yaml",
    ],
)
def test_a_training_set_of_any_name_loses_a_path_of_its_own_folder(
    name: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = _file_of(ds, name, _TRAINING_SET.format(folder=(ds.base_dir / name).parent))

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    copied = result.manifest.parent / path.relative_to(ds.base_dir)
    assert copied.read_text() == "# mine\ntrain: images\nnc: 1\n"
    assert _yaml_notes(result.report, name) == [_removed_note(name)]


@pytest.mark.parametrize("keys", ["names: [a]\nval: images", "nc: 1\nval: images"])
def test_a_training_set_is_one_with_classes_and_a_split(
    keys: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    folder = ds.base_dir / "yolo"
    _ = _file_of(ds, "yolo/bees.yaml", f"path: {folder}\n{keys}\n")

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    copied = result.manifest.parent / "yolo" / "bees.yaml"
    assert copied.read_text() == f"{keys}\n"


@pytest.mark.parametrize(
    "rest",
    [
        "names: [a]\nnc: 1\n",
        "train: images\nval: images\n",
        "names: [a\ntrain: images\n",
        "nc: 2020-13-45\ntrain: images\n",
        "- names\n- train\n",
        "x: " + "[" * 3000,
        "x: !!bool maybe\nnc: 1\ntrain: images\n",
        "nc: 1\ntrain: " + "1:" * 300 + "1.5\n",
    ],
    ids=[
        "no_split",
        "no_classes",
        "broken",
        "bad_date",
        "not_a_mapping",
        "deep",
        "tag",
        "overflow",
    ],
)
def test_another_yaml_file_is_copied_as_it_is(rest: str, tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    content = f"path: {ds.base_dir / 'yolo'}\n{rest}"
    _ = _file_of(ds, "yolo/bees.yaml", content)

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert (result.manifest.parent / "yolo" / "bees.yaml").read_text() == content
    assert _yaml_notes(result.report, "bees.yaml") == []
    assert not [line for line in result.report.kept_paths if "bees" in line.file]


@pytest.mark.parametrize("value", ['"/a\\0/b"', "/" + "a" * 5000])
def test_a_training_set_with_a_path_that_names_no_place_is_exported(
    value: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    content = f"path: {value}\ntrain: {value}\nval: .\nnc: 1\n"
    _ = _file_of(ds, "yolo/bees.yaml", content)

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert (result.manifest.parent / "yolo" / "bees.yaml").read_text() == content


@pytest.mark.parametrize(
    "template",
    [
        "nc: 1\ntrain: {v}\n",
        "names: [a]\nval: {v}\n",
        "\"nc\": 1\n'train': {v}\n",
        "{{nc: 1, train: {v}}}\n",
        '{{"names":["a"],"val":"{v}"}}\n',
        "  nc: 1\n  train: {v}\n",
        "\ufeffnc: 1\ntrain: {v}\n",
        "nc: 1\r\ntrain: {v}\r\n",
        "nc : 1\ntrain : {v}\n",
        "? nc\n: 1\ntrain: {v}\n",
        '"n\\x63": 1\ntrain: {v}\n',
        '? "na\\\nmes"\n: [a]\ntrain: {v}\n',
        "!!str nc: 1\n&k train: {v}\n",
    ],
    ids=[
        "plain",
        "names_and_val",
        "quoted",
        "flow",
        "json",
        "indented",
        "bom",
        "crlf",
        "space_before_colon",
        "explicit_key",
        "escaped_key",
        "folded_key",
        "tagged_key",
    ],
)
def test_a_training_set_is_found_in_each_spelling(
    template: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    images = ds.base_dir / "yolo" / "images"
    path = _file_of(ds, "yolo/bees.yaml", "")
    _ = path.write_bytes(template.format(v=images).encode("utf-8"))

    report = plan_export(ds).report

    kept = [line.path for line in report.kept_paths if "bees" in line.file]
    assert kept == [str(images)]


def _parsed_texts(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The texts that are parsed as YAML from now on."""
    texts: list[str] = []
    load = yaml.safe_load

    def spy(text: str) -> object:
        texts.append(text)
        return load(text)

    monkeypatch.setattr(yaml, "safe_load", spy)
    return texts


@pytest.mark.parametrize(
    "rest",
    [
        "",
        "nc: 1\n",
        "train: images\n",
        "func: 1\ntrain: images\n",
        "nc: 1\nxval: 2\n",
    ],
    ids=["neither", "no_split", "no_classes", "nc_in_a_word", "val_in_a_word"],
)
def test_a_file_without_the_keys_of_a_training_set_is_not_parsed(
    rest: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    content = "points:\n" + "- {x: 1.25, frame: 10}\n" * 20000 + rest
    _ = _file_of(ds, "cfg/big.yaml", content)
    texts = _parsed_texts(monkeypatch)

    report = plan_export(ds).report

    assert content not in texts
    assert _yaml_notes(report, "big.yaml") == []


def test_a_utf16_file_goes_to_the_parser(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = _file_of(ds, "cfg/wide.yaml", "")
    _ = path.write_bytes("nc: 1\ntrain: images\n".encode("utf-16"))
    texts = _parsed_texts(monkeypatch)

    _ = plan_export(ds)

    assert [text for text in texts if "\0" in text]


@pytest.mark.parametrize(
    "template",
    [
        "path: &p {d}\nroot: *p\nnc: 1\ntrain: images\n",
        "path: &p {d}\ntrain: *p\nnc: 1\n",
        "path: /elsewhere\npath: {d}\nnc: 1\ntrain: images\n",
    ],
    ids=["alias", "alias_in_a_split", "two_paths"],
)
def test_a_path_whose_cut_would_change_the_file_stays_and_is_noted(
    template: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    folder = ds.base_dir / "yolo"
    content = template.format(d=folder)
    _ = _file_of(ds, "yolo/bees.yaml", content)

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert (result.manifest.parent / "yolo" / "bees.yaml").read_text() == content
    assert ("yolo/bees.yaml", "path") in [
        (line.file, line.field) for line in result.report.kept_paths
    ]
    [note] = _yaml_notes(result.report, "bees.yaml")
    assert f"`path: {folder}`" in note
    assert "leads into the exported dataset" in note


def test_a_split_file_of_any_name_is_read_as_a_list(tmp_path: Path) -> None:
    ds = _list_dataset(tmp_path, "", split="train.list")
    line = f"{ds.base_dir}/yolo/images/a.png"
    _ = _file_of(ds, "yolo/train.list", f"{line}\n")

    report = plan_export(ds).report

    assert _yaml_notes(report, "train.list") == [_leading_note("yolo/train.list", line)]


def test_many_comment_lines_are_searched_once(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _file_of(ds, "cfg/notes.yaml", "# nc\n" * 100_000)

    start = time.monotonic()
    _ = plan_export(ds)

    # A search that reads the comments again from each of them takes far longer.
    assert time.monotonic() - start < 20


def _peak_of_a_plan(ds: Dataset) -> int:
    """The most bytes that Python holds while the export of *ds* is planned."""
    tracemalloc.start()
    try:
        _ = plan_export(ds)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_a_binary_split_file_is_not_read_beyond_its_start(tmp_path: Path) -> None:
    ds = _list_dataset(tmp_path, "", split="shard.h5")
    with (ds.base_dir / "yolo" / "shard.h5").open("wb") as shard:
        _ = shard.write(b"\x89HDF\r\n\x1a\n\0")
        _ = shard.truncate(100_000_000)

    assert _peak_of_a_plan(ds) < 50_000_000


def test_a_split_list_is_read_line_by_line(tmp_path: Path) -> None:
    ds = _list_dataset(tmp_path, "./images/a.png\n" * 300_000)

    assert _peak_of_a_plan(ds) < 20_000_000


def test_the_first_line_of_a_list_is_read_without_its_indent(tmp_path: Path) -> None:
    ds = _list_dataset(tmp_path, "\n\n  {base}/yolo/images/a.png\n")

    report = plan_export(ds).report

    line = f"{ds.base_dir}/yolo/images/a.png"
    assert _yaml_notes(report, "train.txt") == [_leading_note("yolo/train.txt", line)]


def test_a_training_set_of_another_name_among_raw_files_is_copied_as_it_is(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    (ds.base_dir / "raw").mkdir()
    ds.add_scan_source(
        TracksScanSource(
            id="raw", path="raw", patterns=("*.csv",), src_format="trex_npz"
        )
    )
    content = _TRAINING_SET.format(folder=ds.base_dir / "raw")
    _ = _file_of(ds, "raw/bees.yaml", content)

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert (result.manifest.parent / "raw" / "bees.yaml").read_text() == content
    assert _yaml_notes(result.report, "bees.yaml") == []


def _list_dataset(tmp_path: Path, content: str, split: str = "train.txt") -> Dataset:
    """A dataset with a training set whose split is the list *split*."""
    ds = make_dataset(tmp_path / "ds")
    _ = _file_of(ds, "yolo/bees.yaml", f"train: {split}\nnc: 1\n")
    _ = _file_of(ds, "yolo/train.txt", content.format(base=ds.base_dir))
    return ds


@pytest.mark.parametrize(
    "line",
    ["{base}/yolo/images/a.png", "./../../ds/yolo/images/a.png"],
    ids=["absolute", "leaving_and_returning"],
)
def test_a_list_that_leads_back_is_noted_once(line: str, tmp_path: Path) -> None:
    more = "{base}/yolo/more/a.png"
    content = f"./images/b.png\n{line}\n{more}\n"
    ds = _list_dataset(tmp_path, content)

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    copied = result.manifest.parent / "yolo" / "train.txt"
    assert copied.read_text() == content.format(base=ds.base_dir)
    named = line.format(base=ds.base_dir)
    assert _yaml_notes(result.report, "train.txt") == [
        _leading_note("yolo/train.txt", named)
    ]


def test_a_list_that_two_training_sets_name_is_noted_once(tmp_path: Path) -> None:
    ds = _list_dataset(tmp_path, "{base}/yolo/images/a.png\n")
    _ = _file_of(ds, "yolo/more.yaml", "val: [train.txt]\nnc: 1\n")

    report = plan_export(ds).report

    assert len(_yaml_notes(report, "train.txt")) == 1


@pytest.mark.parametrize(
    "content",
    [
        "./images/a.png\n./../yolo/images/b.png\nimages/c.png\n",
        "{base}/../away/a.png\n",
        "",
        "./\x00\n" + "/" + "a" * 5000 + "\n",
    ],
    ids=["within", "outside", "empty", "unreadable_lines"],
)
def test_a_list_that_stays_is_not_noted(content: str, tmp_path: Path) -> None:
    ds = _list_dataset(tmp_path, content)

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert _yaml_notes(result.report, "train.txt") == []


@pytest.mark.parametrize("line", ["{base}/yolo/images/a.png", "./ds/yolo/a.png"])
def test_a_list_outside_the_dataset_that_leads_into_it_is_noted(
    line: str, tmp_path: Path
) -> None:
    away = tmp_path / "away.txt"
    ds = _list_dataset(tmp_path, "", split=str(away))
    line = line.format(base=ds.base_dir)
    _ = away.write_text(f"{line}\n")

    report = plan_export(ds).report

    assert _yaml_notes(report, "away.txt") == [_leading_note(str(away), line)]


def test_a_list_in_a_linked_folder_is_named_below_the_link(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    target = tmp_path / "elsewhere"
    target.mkdir()
    (ds.base_dir / "yolo").symlink_to(target)
    _ = (target / "bees.yaml").write_text("train: train.txt\nnc: 1\n")
    line = f"{target}/images/a.png"
    _ = (target / "train.txt").write_text(f"./images/b.png\n{line}\n")

    report = plan_export(ds).report

    assert _yaml_notes(report, "train.txt") == [_leading_note("yolo/train.txt", line)]


@pytest.mark.parametrize("kind", ["missing", "folder", "fifo", "no_permission"])
def test_a_list_that_cannot_be_read_does_not_stop_the_export(
    kind: str, tmp_path: Path
) -> None:
    away = tmp_path / "away.txt"
    ds = _list_dataset(tmp_path, "", split=str(away))
    if kind == "folder":
        away.mkdir()
    elif kind == "fifo":
        os.mkfifo(away)
    elif kind == "no_permission":
        _ = away.write_text(f"{ds.base_dir}/a.png\n")
        away.chmod(0)

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert _yaml_notes(result.report, "away.txt") == []


def _other_case(folder: Path) -> Path:
    """*folder* with its last two names in capitals, where the disk reads them so."""
    other = folder.parent.parent / folder.parent.name.upper() / folder.name.upper()
    if not one_file(folder, other):
        pytest.skip("this disk tells the spellings apart")
    return other


def test_a_path_of_its_own_folder_in_another_case_is_removed(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    (ds.base_dir / "yolo").mkdir()
    other = _other_case(ds.base_dir / "yolo")
    _ = _file_of(ds, "yolo/data.yaml", f"path: {other}\nnc: 1\n")

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    assert (result.manifest.parent / "yolo" / "data.yaml").read_text() == "nc: 1\n"


@pytest.mark.parametrize("relative", [False, True])
def test_a_path_into_the_dataset_in_another_case_is_noted(
    relative: bool, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    (ds.base_dir / "yolo").mkdir()
    other = _other_case(ds.base_dir / "yolo")
    value = f"{other}/images"
    if relative:
        value = f"../../{other.parent.name}/{other.name}/images"
    _ = _file_of(ds, "yolo/data.yaml", f"train: {value}\n")

    report = plan_export(ds).report

    assert _yaml_notes(report, "data.yaml") == [
        _leading_note("yolo/data.yaml", f"train: {value}")
    ]


def test_the_preparations_that_write_a_data_yaml_are_the_listed_kinds() -> None:
    assert DATA_YAML_KINDS == {ConvertPointsOp.kind, PrepareTrainingDataOp.kind}


def test_every_name_that_cannot_be_a_member_is_listed(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    names = ["features/a\\b.csv", "features/c\\d.csv"]
    for name in names:
        _ = (ds.base_dir / name).write_text("x")

    plan = plan_export(ds)

    assert [(refusal.reason, refusal.paths) for refusal in plan.refusals] == [
        ("unusable_name", tuple(names))
    ]


def test_a_name_that_is_not_utf8_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    name = os.fsencode(ds.base_dir / "features") + b"/a\xff.csv"
    try:
        with open(name, "wb"):
            pass
    except OSError:
        pytest.skip("this file system takes only UTF-8 names")

    plan = plan_export(ds)

    assert [refusal.reason for refusal in plan.refusals] == ["not_utf8"]


def test_a_live_lease_refuses_the_export(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    lease = write_driver_lease(ds.base_dir, "01REQUEST", stale=False)

    with pytest.raises(ExportRefusedError) as refused:
        _ = export_dataset(ds, tmp_path / "out.mosaic")

    assert refused.value.reason == "job_running"
    assert refused.value.paths == ("01REQUEST",)
    assert lease.host in str(refused.value)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows takes no dataset lock")
def test_a_job_started_during_an_export_names_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    refusals: list[str] = []
    real = write.write_archive

    def job() -> None:
        try:
            with shared_dataset_lock(ds.base_dir, purpose="run"):
                pass
        except DatasetLockHeld as error:
            refusals.append(str(error))

    def during(
        out: Path,
        project: ProjectHeader,
        members: Sequence[PlannedMember],
        records: Mapping[str, BinaryIO],
        report: Report,
    ) -> ProjectHeader:
        thread = threading.Thread(target=job)
        thread.start()
        thread.join()
        return real(out, project, members, records, report)

    monkeypatch.setattr(write, "write_archive", during)

    _ = export_dataset(ds, tmp_path / "out.mosaic")

    assert len(refusals) == 1
    assert "export" in refusals[0]


def test_uncommitted_rows_refuse_the_export(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = write_rows_file(ds.base_dir, "1", [key_append("features/index.csv", "a")])

    before = tree_snapshot(ds.base_dir)
    planned = plan_export(ds)
    assert_tree_unchanged(ds.base_dir, before)
    with pytest.raises(UncommittedRows) as refused:
        _ = export_dataset(ds, tmp_path / "out.mosaic")
    assert str(refused.value) == planned.refusals[0].message
    assert "export again" in str(refused.value)
    assert "reconcile" not in str(refused.value)

    assert [(r.reason, r.paths) for r in planned.refusals] == [
        ("uncommitted_rows", ("batch",))
    ]
    assert "--batch batch" in planned.refusals[0].message
    assert not (tmp_path / "out.mosaic").exists()


def _index(ds: Dataset, root: str, *paths: Path, folder: str = "") -> Path:
    """An index of *root* with one row for each of *paths*."""
    index = ds.get_root(root) / folder / "index.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"abs_path": str(path)} for path in paths]
    _ = index.write_text(pd.DataFrame(rows).to_csv(index=False))
    return index


def _file(path: Path, content: str = "a\n1\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(content)
    return path


def _file_link_in_features(ds: Dataset, tmp_path: Path, raw: Path) -> None:
    (ds.base_dir / "features" / "run").mkdir()
    (ds.base_dir / "features" / "run" / "000.csv").symlink_to(raw)


def _folder_link_in_features(ds: Dataset, tmp_path: Path, raw: Path) -> None:
    (ds.base_dir / "features" / "l").symlink_to(raw.parent)


def _tracking_link_above(ds: Dataset, tmp_path: Path, raw: Path) -> None:
    shutil.rmtree(ds.base_dir / "_tracking")
    (ds.base_dir / "_tracking").symlink_to(tmp_path)


@pytest.mark.parametrize(
    "link", [_file_link_in_features, _folder_link_in_features, _tracking_link_above]
)
def test_a_raw_file_outside_is_not_named_through_a_link(
    link: Callable[[Dataset, Path, Path], None], tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    raw = _file(tmp_path / "rawdata" / "mouse.csv")
    link(ds, tmp_path, raw)
    _ = _index(ds, "tracks_raw", raw)

    plan = plan_export(ds)

    assert plan.refusals == ()
    [copied] = [line for line in plan.report.copied_in if line.kind == "tracks"]
    assert copied.source == str(raw.resolve())
    [member] = [m for m in plan.members if m.name == "dataset/tracks_raw/index.csv"]
    assert member.content is not None
    cell = str(index_frame_from_bytes(member.content)["abs_path"][0])
    assert f"dataset/{cell}" == copied.member


def test_a_video_outside_is_named_at_its_place_in_a_frames_run(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    video = _file(tmp_path / "videos" / "a.mp4")
    (ds.base_dir / "features" / "l").symlink_to(video.parent)
    run = ds.get_root("frames") / "uniform" / "run"
    document = {"video_path": str(video), "video_meta": {"video_paths": [str(video)]}}
    _ = _file(run / "run_info.json", json.dumps(document))

    plan = plan_export(ds)

    [copied] = [line for line in plan.report.copied_in if line.kind == "media"]
    [member] = [m for m in plan.members if m.name.endswith("run_info.json")]
    assert member.content is not None
    placed = copied.member.removeprefix("dataset/")
    assert json.loads(member.content) == {
        "video_path": placed,
        "video_meta": {"video_paths": [placed]},
    }
    assert plan.report.kept_paths == ()


def _imported_cells(ds: Dataset, index: Path, tmp_path: Path) -> list[str]:
    """The cells of *index* after an export and an import, each of which exists."""
    relative = index.relative_to(ds.base_dir)
    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")
    folder = result.manifest.parent
    cells = [row["abs_path"] for row in _rows(folder / relative)]
    assert all((folder / cell).exists() for cell in cells), cells
    return cells


def test_a_copied_link_is_taken_before_a_left_out_one(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    scratch = tmp_path / "scratch"
    table = _file(scratch / "trex" / "run" / "a.csv")
    _scratch_tracking(ds, scratch)
    (ds.base_dir / "features").rmdir()
    (ds.base_dir / "features").symlink_to(scratch / "trex")
    index = ds.base_dir / "labels" / "index.csv"
    _ = _index(ds, "labels", table)

    assert _imported_cells(ds, index, tmp_path) == ["features/run/a.csv"]


def test_a_folder_link_is_taken_before_a_link_to_one_file(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    frame = _file(tmp_path / "big" / "frames" / "run" / "seq" / "frame.png")
    frames = ds.get_root("frames")
    if frames.exists():
        frames.rmdir()
    frames.parent.mkdir(parents=True, exist_ok=True)
    frames.symlink_to(tmp_path / "big" / "frames")
    # A preparation of image links, which a walk finds before the frames folder.
    (ds.base_dir / "features" / "prep").mkdir()
    (ds.base_dir / "features" / "prep" / "frame.png").symlink_to(frame)
    index = _index(ds, "labels", frame)

    cells = _imported_cells(ds, index, tmp_path)

    assert cells == ["media/frames/run/seq/frame.png"]


def _source_row(ds: Dataset, column: str, path: Path | str) -> None:
    """A labels index of one row that names *path* in *column*."""
    index = ds.base_dir / "labels" / "index.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_text(pd.DataFrame([{column: str(path)}]).to_csv(index=False))


def _scratch_tracking(ds: Dataset, scratch: Path) -> None:
    """Replace ``_tracking`` by a link to *scratch*."""
    scratch.mkdir(exist_ok=True)
    shutil.rmtree(ds.base_dir / "_tracking")
    (ds.base_dir / "_tracking").symlink_to(scratch)


def test_a_path_below_a_left_out_link_is_kept_inside(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    table = _file(tmp_path / "scratch" / "trex" / "a.npz")
    _scratch_tracking(ds, tmp_path / "scratch")
    _source_row(ds, "source_abs_path", table)

    plan = plan_export(ds)

    [member] = [m for m in plan.members if m.name == "dataset/labels/index.csv"]
    assert member.content == b"source_abs_path\n_tracking/trex/a.npz\n"
    assert plan.refusals == ()


def test_a_path_below_a_left_out_link_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    # The column names the data of a row, which no export leaves behind.
    table = _file(tmp_path / "scratch" / "trex" / "a.npz")
    _scratch_tracking(ds, tmp_path / "scratch")
    _source_row(ds, "abs_path", table)

    plan = plan_export(ds)

    assert [(r.reason, r.paths) for r in plan.refusals] == [
        ("outside_files", (str(table),))
    ]


def test_training_data_behind_a_left_out_link_is_listed(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    data = _file(tmp_path / "scratch" / "training" / "data.yaml")
    _scratch_tracking(ds, tmp_path / "scratch")
    index = ds.get_root("models") / "train-pose" / "index.csv"
    index.parent.mkdir(parents=True)
    _ = index.write_text(pd.DataFrame([{"data_yaml": str(data)}]).to_csv(index=False))

    plan = plan_export(ds)

    assert plan.refusals == ()
    assert [(k.field, k.path) for k in plan.report.kept_paths] == [
        ("data_yaml", str(data))
    ]


@pytest.mark.parametrize(
    ("column", "root"), [("source_abs_path", "labels"), ("data_path", "models")]
)
def test_what_a_tracker_wrote_may_be_left_behind(
    column: str, root: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _file(ds.base_dir / "_tracking" / "trex" / "run" / "a.npz")
    index = ds.get_root(root) / "kind" / "index.csv"
    index.parent.mkdir(parents=True)
    row = {column: "_tracking/trex/run/a.npz"}
    _ = index.write_text(pd.DataFrame([row]).to_csv(index=False))

    assert plan_export(ds).refusals == ()


def test_a_path_to_an_empty_folder_is_kept(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    (ds.base_dir / "features" / "run").mkdir()
    _ = _index(ds, "labels", ds.base_dir / "features" / "run")

    assert plan_export(ds).refusals == ()


def test_a_path_through_a_link_to_a_file_that_is_left_out_is_refused(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    held = _file(tmp_path / "big" / "run" / ".data.tmp")
    (ds.base_dir / "features" / "run").symlink_to(held.parent)
    _ = _index(ds, "labels", held)

    plan = plan_export(ds)

    assert [(r.reason, r.paths) for r in plan.refusals] == [
        ("outside_files", (str(held),))
    ]


def test_a_path_through_a_link_to_a_missing_file_is_kept_inside(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    (tmp_path / "big").mkdir()
    (ds.base_dir / "features" / "run").symlink_to(tmp_path / "big")
    _ = _index(ds, "labels", tmp_path / "big" / "gone.csv")

    plan = plan_export(ds)

    [member] = [m for m in plan.members if m.name == "dataset/labels/index.csv"]
    assert member.content == b"abs_path\nfeatures/run/gone.csv\n"
    assert plan.refusals == ()


def test_pairs_added_with_remap_roots_are_kept(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _file(ds.base_dir / "features" / "run" / "a.csv")
    _ = _index(ds, "labels", Path("/old/ds/features/run/a.csv"))
    held = open_dataset(ds.manifest_path)
    held.remap_roots({"/old/ds": str(ds.base_dir)})

    plan = plan_export(held)

    assert plan.refusals == ()
    [member] = [m for m in plan.members if m.name == "dataset/labels/index.csv"]
    assert member.content == b"abs_path\nfeatures/run/a.csv\n"


def _shared_mount(directory: Path) -> bool:
    """Answer for every directory that another host may write its mount."""
    return True


@pytest.mark.parametrize("shared", [False, True], ids=["local", "shared_mount"])
def test_a_run_writes_its_index_after_an_import(
    shared: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"mouse": {"first": 40}}}, seed=3)
    recipe = converting_recipe(SPEED_OF_CONVERTED_STEP)
    _ = run_pipeline(ds, recipe)
    index = next(ds.get_root("features").glob("speed-angvel*/index.csv"))
    track_index(ds.base_dir, index)
    assert is_tracked(OS_VIEW, ds.base_dir, index)

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    imported = open_dataset(result.manifest)
    copy = imported.base_dir / index.relative_to(ds.base_dir)
    assert not is_tracked(OS_VIEW, imported.base_dir, copy)
    before = {row["run_id"] for row in _rows(copy)}
    if shared:
        monkeypatch.setattr(index_commit, "_mount_is_shared", _shared_mount)
    second = converting_recipe(
        {**SPEED_OF_CONVERTED_STEP, "params": {"step_size": 2}}, name="second"
    )
    _ = run_pipeline(imported, second)
    after = {row["run_id"] for row in _rows(copy)}
    assert before < after
    assert len(after) == len(before) + 1
    assert is_tracked(OS_VIEW, imported.base_dir, copy) == shared


def _dead_pid() -> int:
    process = subprocess.Popen([sys.executable, "-c", ""])
    _ = process.wait()
    return process.pid


@pytest.mark.parametrize("leased", [True, False], ids=["lease", "no_lease"])
def test_a_request_whose_driver_died_does_not_block(
    leased: bool, tmp_path: Path
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"mouse": {"first": 40}}}, seed=3)
    older = submit_request(ds, converting_recipe(SPEED_OF_CONVERTED_STEP))
    request_id = older.request.request_id
    if leased:
        _ = write_driver_lease(ds.base_dir, request_id, stale=False, pid=_dead_pid())

    result = import_dataset(_export(ds, tmp_path), tmp_path / "imported")

    imported = open_dataset(result.manifest)
    if not leased:
        # A request without a lease reads as running, and the report names it.
        assert result.running_requests == (request_id,)
        return
    assert result.running_requests == ()
    again = submit_request(
        imported,
        converting_recipe(SPEED_OF_CONVERTED_STEP),
        refuse_duplicates=True,
    )
    assert again.request.request_id != request_id


def test_the_plan_of_an_export_counts_its_members(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = (ds.base_dir / "features" / "notes.txt").write_text("hello")

    plan = plan_export(ds)
    result = export_dataset(ds, tmp_path / "out.mosaic")

    assert (plan.files, plan.bytes) == (result.files, result.bytes)
    assert plan.files == len(plan.members)
    assert "dataset/features/notes.txt" in [member.name for member in plan.members]


def test_paths_that_a_tool_wrote_are_listed(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    run = ds.get_root("models") / "train-litpose" / "run"
    run.mkdir(parents=True)
    _ = (run / "config.yaml").write_text("data:\n  data_dir: /old/data\n")
    _ = (run / "training.json").write_text('{"params": {"weights": "/old/w.pt"}}')
    _ = (run / "labels.cache").write_bytes(b"\x80")
    index = ds.get_root("tracks") / "index.csv"
    _ = index.write_text(
        pd.DataFrame(
            [{"abs_path": "", "converter_params": '{"params": {"map": "/old/m"}}'}]
        ).to_csv(index=False)
    )

    plan = plan_export(ds)

    listed = {(kept.file, kept.field, kept.path) for kept in plan.report.kept_paths}
    assert listed == {
        ("models/train-litpose/run/config.yaml", "data.data_dir", "/old/data"),
        ("models/train-litpose/run/training.json", "params.weights", "/old/w.pt"),
        ("models/train-litpose/run/labels.cache", "", str(ds.base_dir)),
        ("tracks/index.csv", "converter_params.params.map", "/old/m"),
    }
    assert {member.content for member in plan.members if "litpose" in member.name} == {
        None
    }


def test_a_cell_that_does_not_read_is_reported(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    frames = ds.get_root("frames") / "uniform"
    frames.mkdir(parents=True)
    _ = (frames / "index.csv").write_text(
        pd.DataFrame([{"abs_path": "", "video_abs_path": '["a.mp4", '}]).to_csv(
            index=False
        )
    )
    clocks = ds.get_root("clocks")
    _ = (clocks / "index.csv").write_text("abs_path,other\n/far/a,1\n")

    plan = plan_export(ds)

    listed = {(kept.file, kept.reason) for kept in plan.report.kept_paths}
    assert listed == {
        ("media/frames/uniform/index.csv", "unparsed"),
        ("clocks/index.csv", "foreign_index"),
    }
    assert plan.refusals == ()


def test_a_manifest_of_another_name_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    manifest = ds.manifest_path.rename(ds.manifest_path.with_name("project.yaml"))

    plan = plan_export(open_dataset(manifest))

    assert [(refusal.reason, refusal.paths) for refusal in plan.refusals] == [
        ("manifest_name", ("project.yaml",))
    ]


@pytest.mark.parametrize(
    "spelling",
    ["absolute", "through_the_dataset", "the_dataset", "a_link_out", "via_a_link"],
)
def test_a_root_that_an_export_takes_is_taken_by_the_import(
    spelling: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    (tmp_path / "alias").symlink_to(ds.base_dir)
    (tmp_path / "big").mkdir()
    _ = _file(tmp_path / "big" / "a.parquet")
    (ds.base_dir / "disk").symlink_to(tmp_path / "big")
    roots = {
        "absolute": str(ds.base_dir / "features"),
        "through_the_dataset": "../ds/features",
        "the_dataset": ".",
        "a_link_out": "disk",
        "via_a_link": str(tmp_path / "alias" / "features"),
    }
    ds.manifest.roots["extra"] = roots[spelling]
    ds.save()
    out = tmp_path / "ds.mosaic"

    assert plan_export(ds).refusals == ()
    _ = export_dataset(ds, out)
    copy = import_dataset(out, tmp_path / "copy")

    taken = open_dataset(copy.manifest).get_root("extra")
    assert taken.is_relative_to((tmp_path / "copy").resolve())
