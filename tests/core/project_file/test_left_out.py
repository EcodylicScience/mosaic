"""What an export leaves out of a dataset, and how it treats links."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph.store import submission_lock
from mosaic.core.pipeline.index_lock import index_lock
from mosaic.core.project_file import export_dataset, import_dataset, plan_export
from mosaic.core.selections import GUARD_NAME, selections_directory
from tests.helpers import make_dataset

LEFT_OUT = [
    ("_tracking/trex/run/a.npz", "_tracking_backup/a.npz", "_tracking"),
    (
        ".mosaic/index-generations/features/1.json",
        ".mosaic/index-generations.json",
        ".mosaic/index-generations",
    ),
    (".mosaic/rows/batch/a.jsonl", ".mosaic/rows.jsonl", ".mosaic/rows"),
    (
        ".mosaic/drivers/01.log",
        ".mosaic/drivers/01.lease.json",
        ".mosaic/drivers/*.log",
    ),
    (".mosaic/dataset.lock", ".mosaic/dataset.lock.csv", ".mosaic/dataset.lock"),
    (
        ".mosaic/dataset.lock.holders/a.json",
        ".mosaic/dataset.lock.holders.json",
        ".mosaic/dataset.lock.holders",
    ),
    ("models/pose/.copy-01/a.pt", "models/pose/copy-01/a.pt", "models/<kind>/.copy-*"),
    ("features/x/index.csv.lock", "features/x/x.lock.csv", "*.lock"),
    (
        "features/x/.mosaic-train/e/a",
        "features/x/mosaic-train/a",
        "features/x/.mosaic-train",
    ),
    (
        "features/x/.mosaic-inflight.json",
        "features/x/mosaic-inflight.json",
        "features/x/.mosaic-inflight.json",
    ),
    (
        "features/x/.mosaic-inflight.taken-a.1",
        "features/x/inflight.taken-a.1",
        "features/x/.mosaic-inflight.taken-a.1",
    ),
    (".mosaic/runs/01.process", ".mosaic/runs/01.jsonl", "process claims"),
    (
        ".mosaic/runs/02.process.taken-abc",
        ".mosaic/runs/02.processing",
        "process claims",
    ),
    (
        "features/x/.a.parquet.0f.tmp",
        "features/x/a.parquet.tmp",
        "features/x/.a.parquet.0f.tmp",
    ),
]


def _write(ds: Dataset, name: str, content: bytes = b"x") -> Path:
    path = ds.base_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(content)
    return path


def _members(ds: Dataset) -> list[str]:
    return [member.name for member in plan_export(ds).members]


@pytest.mark.parametrize(("left", "kept", "pattern"), LEFT_OUT)
def test_each_left_out_file_is_left_out(
    left: str, kept: str, pattern: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    # A lock of mosaic is empty.
    _ = _write(ds, left, b"" if left.endswith(".lock") else b"x")
    _ = _write(ds, kept)

    plan = plan_export(ds)
    names = [member.name for member in plan.members]

    assert f"dataset/{left}" not in names
    assert f"dataset/{kept}" in names
    assert [(line.path, line.reason, line.count) for line in plan.report.left_out] == [
        (pattern, "process_state", 1)
    ]
    assert plan.refusals == ()


_OWN_LOCKS = [
    "index.csv.lock",
    "features/x/index.csv.lock",
    "tracks_raw/sequences.csv.lock",
    "dataset.yaml.lock",
    "nested/dataset.yml.lock",
    "frames/extract-frames/run/extract-frames.params.json.lock",
    "media/.mosaic-lock-probe.lock",
    "cameras/g__s.calibration.json.lock",
    "arenas/g__s.json.lock",
    "feature_definitions/speed-of/current.lock",
    ".mosaic/selections/.guard.lock",
    ".mosaic/pipelines/requests/.submit.lock",
    ".mosaic/drivers/.takeover.lock",
]


@pytest.mark.parametrize("name", _OWN_LOCKS)
def test_an_empty_lock_that_mosaic_makes_is_left_out(name: str, tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _write(ds, name, b"")

    plan = plan_export(ds)

    assert f"dataset/{name}" not in [member.name for member in plan.members]
    assert [(line.path, line.count) for line in plan.report.left_out] == [("*.lock", 1)]


@pytest.mark.parametrize("name", _OWN_LOCKS)
def test_a_lock_with_something_in_it_is_exported(name: str, tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _write(ds, name)

    assert f"dataset/{name}" in _members(ds)


@pytest.mark.parametrize(
    "name",
    [
        "analysis/uv.lock",
        "uv.lock",
        "cameras/uv.lock",
        "cameras/notes/a.json.lock",
        "arenas/uv.lock",
        "features/x/a.json.lock",
        "feature_definitions/current.lock",
        "features/current.lock",
        ".mosaic/selections/other.lock",
        "notes/.guard.lock",
        "notes/.submit.lock",
        "analysis/x.lock/a.txt",
    ],
)
def test_an_empty_lock_where_mosaic_makes_none_is_exported(
    name: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _write(ds, name, b"")

    assert f"dataset/{name}" in _members(ds)


def test_the_locks_that_mosaic_takes_are_left_out(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    with index_lock(ds.get_root("features") / "index.csv"):
        pass
    with index_lock(ds.manifest_path):
        pass
    with index_lock(selections_directory(ds) / GUARD_NAME):
        pass
    with submission_lock(ds.base_dir):
        pass
    ds.save()
    locks = sorted(
        path.relative_to(ds.base_dir).as_posix() for path in ds.base_dir.rglob("*.lock")
    )

    names = _members(ds)

    assert len(locks) >= 4
    assert [name for name in locks if f"dataset/{name}" in names] == []


@pytest.mark.parametrize(
    "name",
    ["tracks_raw/a.process", "features/x/b.process", ".mosaic/c.process.taken-1"],
)
def test_a_process_name_outside_the_run_logs_is_kept(name: str, tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _write(ds, name)

    assert f"dataset/{name}" in _members(ds)


def test_the_tracking_root_is_left_out_wherever_it_is(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    ds.set_root("_tracking", "scratch")
    ds.save()
    _ = _write(ds, "scratch/trex/a.npz")

    assert "dataset/scratch/trex/a.npz" not in _members(ds)


def test_links_are_replaced(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    outside = tmp_path / "outside"
    (outside / "folder").mkdir(parents=True)
    _ = (outside / "file").write_bytes(b"file")
    _ = (outside / "folder" / "inner").write_bytes(b"inner")
    features = ds.base_dir / "features"
    (features / "a").symlink_to(outside / "file")
    (features / "b").symlink_to(outside / "folder")
    (features / "c").symlink_to(outside / "folder")
    (features / "dangling").symlink_to(outside / "nothing")
    (features / "loop").symlink_to(features)
    (features / "parent").symlink_to(ds.base_dir.parent)
    (features / "self").symlink_to("self")

    plan = plan_export(ds)
    _ = export_dataset(ds, tmp_path / "out.mosaic")
    result = import_dataset(tmp_path / "out.mosaic", tmp_path / "imported")

    imported = result.manifest.parent / "features"
    assert (imported / "a").read_bytes() == b"file"
    assert (imported / "b" / "inner").read_bytes() == b"inner"
    assert (imported / "c" / "inner").read_bytes() == b"inner"
    assert not any(path.is_symlink() for path in imported.rglob("*"))
    assert [(c.member, c.source, c.kind) for c in plan.report.copied_in] == [
        (f"dataset/features/{name}", str((outside / target).resolve()), "link_target")
        for name, target in (("a", "file"), ("b", "folder"), ("c", "folder"))
    ]
    assert sorted((line.path, line.reason) for line in plan.report.left_out) == [
        ("features/dangling", "dangling_link"),
        ("features/loop", "looping_link"),
        ("features/parent", "looping_link"),
        ("features/self", "looping_link"),
    ]


def test_a_hard_link_is_a_file_of_its_own(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    first = _write(ds, "features/first")
    os.link(first, ds.base_dir / "features" / "second")
    _ = export_dataset(ds, tmp_path / "out.mosaic")
    shutil.rmtree(ds.base_dir)

    result = import_dataset(tmp_path / "out.mosaic", tmp_path / "imported")

    features = result.manifest.parent / "features"
    assert (features / "second").read_bytes() == b"x"
    assert not (features / "first").samefile(features / "second")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs FIFOs")
def test_a_fifo_is_left_out(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    os.mkfifo(ds.base_dir / "features" / "pipe")

    plan = plan_export(ds)

    assert [(line.path, line.reason) for line in plan.report.left_out] == [
        ("features/pipe", "special_file")
    ]
