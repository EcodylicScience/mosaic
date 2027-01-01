"""Files whose name, or whose folder's name, is one that no export copies."""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import MediaScanSource, TracksScanSource
from mosaic.core.project_file import (
    ExportPlan,
    plan_export,
)
from tests.helpers import make_dataset

_LEFT_FOLDERS = [".mosaic-inflight.taken-a", ".mosaic-train", ".a.parquet.0f.tmp"]


def _file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(f"{path.name}\n")
    return path


def _lock(path: Path) -> Path:
    """An empty lock, as mosaic leaves one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def _refused(plan: ExportPlan) -> list[tuple[str, tuple[str, ...]]]:
    return [(refusal.reason, refusal.paths) for refusal in plan.refusals]


def _lines(plan: ExportPlan) -> list[tuple[str, str, int]]:
    return [(line.path, line.reason, line.count) for line in plan.report.left_out]


def _tracks(ds: Dataset, folder: Path, *patterns: str) -> None:
    source = TracksScanSource(
        id="t", path=str(folder), src_format="trex_npz", patterns=patterns
    )
    ds.add_scan_source(source)


@pytest.mark.parametrize("folder", _LEFT_FOLDERS)
def test_an_outside_file_below_a_left_out_folder_refuses(
    folder: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    held = _file(tmp_path / "far" / folder / "a.csv")
    _tracks(ds, tmp_path / "far", "*.csv")

    plan = plan_export(ds)

    assert _refused(plan) == [("outside_files", (str(held.resolve()),))]
    assert f"(`{held.parent.resolve()}`)" in plan.refusals[0].message
    assert "Move them out of it" in plan.refusals[0].message


@pytest.mark.parametrize("name", ["index.csv.lock", ".a.parquet.0f.tmp"])
def test_an_outside_file_with_a_left_out_name_refuses(
    name: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    make = _lock if name.endswith(".lock") else _file
    held = make(tmp_path / "far" / name)
    _tracks(ds, tmp_path / "far", "*.lock", "*.tmp")

    plan = plan_export(ds)

    assert _refused(plan) == [("outside_files", (str(held.resolve()),))]
    assert "Rename" in plan.refusals[0].message


def test_an_unscanned_outside_video_below_a_left_out_folder_refuses(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    held = _file(tmp_path / "far" / ".mosaic-train" / "a.mp4")
    ds.add_scan_source(
        MediaScanSource(id="m", path=str(tmp_path / "far"), extensions=(".mp4",))
    )

    plan = plan_export(ds)

    assert _refused(plan) == [("outside_files", (str(held.resolve()),))]


def test_each_folder_of_the_dataset_that_a_name_leaves_out_is_named(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _file(ds.base_dir / "media" / "raw" / ".x.tmp" / "a.mp4")
    _ = _file(ds.base_dir / "media" / "raw" / ".x.tmp" / "b.mp4")
    _ = _file(ds.base_dir / "shots" / ".mosaic-train" / "a.png")
    _ = _lock(ds.base_dir / "features" / "index.csv.lock")

    plan = plan_export(ds)

    assert plan.refusals == ()
    assert _lines(plan) == [
        ("*.lock", "process_state", 1),
        ("media/raw/.x.tmp", "process_state", 2),
        ("shots/.mosaic-train", "process_state", 1),
    ]


def test_a_file_that_a_source_takes_and_a_name_leaves_out_is_named(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _lock(ds.base_dir / "incoming" / "index.csv.lock")
    _ = _lock(ds.base_dir / "features" / "index.csv.lock")
    _tracks(ds, ds.base_dir / "incoming", "*.lock")

    plan = plan_export(ds)

    assert plan.refusals == ()
    assert _lines(plan) == [
        ("*.lock", "process_state", 1),
        ("incoming/index.csv.lock", "process_state", 1),
    ]


def test_a_listed_file_with_a_left_out_name_refuses_once(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    held = _lock(tmp_path / "far" / "index.csv.lock")
    ds.add_scan_source(
        TracksScanSource(
            id="t",
            path=str(held.parent),
            src_format="trex_npz",
            files=(held.name,),
        )
    )

    plan = plan_export(ds)

    assert _refused(plan) == [("outside_files", (str(held.resolve()),))]


def test_a_taken_file_below_a_named_folder_is_reported_with_its_folder(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _file(ds.base_dir / "incoming" / ".x.tmp" / "a.csv")
    _ = _lock(ds.base_dir / "features" / "index.csv.lock")
    _tracks(ds, ds.base_dir / "incoming", "*.csv")

    plan = plan_export(ds)

    # The file has no line of its own, which would take the lock file's count.
    assert _lines(plan) == [
        ("*.lock", "process_state", 1),
        ("incoming/.x.tmp", "process_state", 1),
    ]


def test_a_row_that_names_a_file_with_a_left_out_name_says_rename(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _lock(ds.base_dir / "incoming" / "index.csv.lock")
    index = ds.get_root("features") / "index.csv"
    _ = index.write_text("abs_path\nincoming/index.csv.lock\n")

    plan = plan_export(ds)

    assert _refused(plan) == [("outside_files", ("incoming/index.csv.lock",))]
    assert "Rename" in plan.refusals[0].message


def test_two_names_of_one_file_of_the_dataset_are_both_exported(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    first = _file(ds.base_dir / "shots" / "a.png")
    second = first.with_name("A.PNG")
    if second.exists():
        pytest.skip("this file system ignores case")
    second.hardlink_to(first)

    plan = plan_export(ds)

    assert plan.refusals == ()
    names = [member.name for member in plan.members]
    assert {"dataset/shots/a.png", "dataset/shots/A.PNG"} <= {*names}


def test_training_runs_below_the_models_are_counted_in_one_line(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    for run in ("a", "b"):
        _ = _file(ds.get_root("models") / "kind" / run / ".mosaic-train" / "e" / "f")
    _ = _file(ds.base_dir / "shots" / ".mosaic-train" / "f")

    lines = _lines(plan_export(ds))

    assert (".mosaic-train", "process_state", 2) in lines
    assert ("shots/.mosaic-train", "process_state", 1) in lines
    assert not [path for path, _, _ in lines if path.startswith("models/")]


@pytest.mark.parametrize(
    "name",
    [".mosaic-train", ".mosaic-inflight.json", ".notes.tmp", ".mosaic-example.lock"],
)
def test_each_file_that_a_name_leaves_out_is_named(name: str, tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _file(ds.base_dir / "shots" / name)
    _ = _file(ds.base_dir / "other" / name)

    assert _lines(plan_export(ds)) == [
        (f"other/{name}", "process_state", 1),
        (f"shots/{name}", "process_state", 1),
    ]


def test_a_file_that_a_name_leaves_out_of_an_image_store_is_named(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    store = tmp_path / "far" / "store"
    _ = _file(store / "metadata.yaml")
    _ = (store / "metadata.yaml").write_text("__store: {}\n")
    _ = _file(store / "000000.npz")
    held = _file(store / ".notes.tmp")
    ds.add_scan_source(
        MediaScanSource(id="m", path=str(store.parent), extensions=(".mp4",))
    )

    plan = plan_export(ds)

    assert (str(held.resolve()), "process_state", 1) in _lines(plan)
