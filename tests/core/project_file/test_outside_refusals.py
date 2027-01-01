"""The raw files outside a dataset that an export cannot copy as they are.

Each layout is refused, or it is copied so that no file is lost without a line in the
report.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.manifest import (
    LabelsScanSource,
    MediaScanSource,
    TracksScanSource,
)
from mosaic.core.project_file import (
    export_dataset,
    import_dataset,
    outside,
    plan,
    plan_export,
)
from mosaic.core.project_file.documents import ExportRefusal, ExportRefusedError
from mosaic.core.project_file.plan import ExportPlan
from mosaic.core.project_file.raw_files import (
    DeclaredSource,
    RealPaths,
    SourceWalk,
)
from tests.helpers import MakeStore, make_dataset


def _file(path: Path, content: str = "a\n1\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(content)
    return path


def _tracks(
    ds: Dataset,
    folder: Path,
    *,
    source_id: str = "poses",
    pattern: str = "*.csv",
    src_format: str = "trex_npz",
    files: tuple[str, ...] = (),
) -> None:
    fields: dict[str, object] = {"files": files} if files else {}
    fields.update({} if files else {"patterns": (pattern,)})
    fields.update({"id": source_id, "path": str(folder), "src_format": src_format})
    ds.add_scan_source(TracksScanSource.model_validate(fields))


def _media(
    ds: Dataset,
    folder: Path,
    *,
    source_id: str = "videos",
    files: tuple[str, ...] = (),
) -> None:
    ds.add_scan_source(MediaScanSource(id=source_id, path=str(folder), files=files))


def _rows(ds: Dataset, root: str, *paths: Path) -> None:
    index = ds.get_root(root) / "index.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_text("".join(f"{line}\n" for line in ("abs_path", *paths)))


def _refused(found: ExportPlan) -> dict[ExportRefusal, Sequence[str]]:
    return {refusal.reason: refusal.paths for refusal in found.refusals}


def _copied(found: ExportPlan) -> list[str]:
    assert found.refusals == ()
    return sorted(
        line.member.removeprefix("dataset/") for line in found.report.copied_in
    )


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "ds")


@pytest.fixture
def far(tmp_path: Path) -> Path:
    folder = (tmp_path / "far").resolve()
    folder.mkdir()
    return folder


# -- image stores --------------------------------------------------------------


@pytest.mark.parametrize("declared", [True, False])
def test_a_link_in_a_store_is_refused(
    declared: bool, ds: Dataset, far: Path, make_imgstore: MakeStore
) -> None:
    store, _ = make_imgstore(name="session", parent=far / "rec")
    link = store / "extra.npz"
    link.symlink_to(_file(far / "elsewhere" / "extra.npz"))
    if declared:
        _media(ds, far / "rec")
    else:
        _rows(ds, "media_raw", store)

    assert _refused(plan_export(ds)) == {"raw_link": (str(link),)}


@pytest.mark.parametrize("declared", [True, False])
def test_an_unreadable_folder_in_a_store_is_missing(
    declared: bool, ds: Dataset, far: Path, make_imgstore: MakeStore
) -> None:
    store, _ = make_imgstore(name="session", parent=far / "rec")
    closed = store / "000009"
    closed.mkdir()
    _ = _file(closed / "notes.txt")
    if declared:
        _media(ds, far / "rec")
    else:
        _rows(ds, "media_raw", store)

    closed.chmod(0)
    try:
        found = plan_export(ds)
    finally:
        closed.chmod(0o755)

    assert _refused(found) == {"missing": (str(closed),)}


# -- listed files that a scan skips --------------------------------------------


def _chunk_file(store: Path) -> Path:
    """The first file of the first chunk of *store*."""
    return min(path for path in store.rglob("*.npy") if path.parent != store)


def test_a_listed_chunk_of_a_store_is_refused(
    ds: Dataset, far: Path, make_imgstore: MakeStore
) -> None:
    store, _ = make_imgstore(name="session", parent=far / "rec")
    chunk = _chunk_file(store)
    _media(ds, far / "rec", files=(chunk.relative_to(far / "rec").as_posix(),))

    assert _refused(plan_export(ds)) == {"outside_files": (str(chunk),)}


def test_a_listed_chunk_of_a_copied_store_is_not_refused(
    ds: Dataset, far: Path, make_imgstore: MakeStore
) -> None:
    store, _ = make_imgstore(name="session", parent=far / "rec")
    chunk = _chunk_file(store).relative_to(far / "rec").as_posix()
    _media(ds, far / "rec", files=(chunk,))
    _rows(ds, "media_raw", store)

    assert plan_export(ds).refusals == ()


@pytest.mark.parametrize("name", ["_tracking/a.csv", "._a.csv"])
def test_a_listed_table_that_a_scan_skips_is_refused(
    name: str, ds: Dataset, far: Path
) -> None:
    table = _file(far / name)
    _tracks(ds, far, files=(name,))

    assert _refused(plan_export(ds)) == {"outside_files": (str(table),)}


# -- one file, spelled twice ---------------------------------------------------


def _spelled(path: Path, name: str) -> Path:
    """The file *path* under *name*, which differs by case alone.

    A file system that ignores case finds it already. Another gets a second name.
    """
    other = path.with_name(name)
    if not other.exists():
        os.link(path, other)
    return other


@pytest.mark.parametrize("declared", [True, False])
def test_a_row_that_spells_a_file_otherwise_shares_its_copy(
    declared: bool, ds: Dataset, far: Path
) -> None:
    video = _file(far / "rec" / "a.mp4", "video")
    other = _spelled(video, "A.mp4")
    if declared:
        _media(ds, far / "rec", files=("a.mp4",))
        _rows(ds, "media_raw", other)
    else:
        _rows(ds, "media_raw", video, other)

    [member] = _copied(plan_export(ds))

    assert member.endswith("/a.mp4")


def _index_rows(ds: Dataset) -> list[list[str]]:
    return [
        (ds.get_root(root) / "index.csv").read_text().splitlines()
        for root in ("tracks_raw", "labels_raw")
    ]


def test_a_row_keeps_the_spelling_that_a_walk_gave_it(
    ds: Dataset, far: Path, tmp_path: Path
) -> None:
    table = _file(far / "rec" / "a.csv")
    upper = far / "Rec" / "a.csv"
    # A file system that ignores case finds it already. Another gets a second name.
    if not upper.exists():
        upper.parent.mkdir()
        os.link(table, upper)
    _tracks(ds, far / "Rec")
    ds.add_scan_source(
        LabelsScanSource(
            id="marks",
            path=str(far / "rec"),
            src_format="boris_aggregated_csv",
            patterns=("*.csv",),
        )
    )
    _ = ds.scan_tracks()
    _ = ds.scan_labels()
    out = tmp_path / "out.mosaic"
    _ = export_dataset(ds, out)
    imported = open_dataset(import_dataset(out, tmp_path / "imported").manifest)
    rows = _index_rows(imported)

    _ = imported.scan_tracks()
    _ = imported.scan_labels()

    assert _index_rows(imported) == rows


def test_two_files_whose_names_differ_by_case_are_both_exported(
    ds: Dataset, far: Path
) -> None:
    _ = _file(far / "rec" / "Big.csv")
    if (far / "rec" / "big.csv").exists():
        pytest.skip("this file system ignores case")
    _ = _file(far / "rec" / "big.csv", "a\n2\n")
    _tracks(ds, far / "rec")

    names = [member.rsplit("/", 1)[1] for member in _copied(plan_export(ds))]

    assert sorted(names) == ["Big.csv", "big.csv"]


def test_two_members_that_one_computer_cannot_hold_are_refused(
    ds: Dataset, far: Path
) -> None:
    table = _file(far / "rec" / "trajectories.csv")
    beside = _file(far / "rec" / "attributes.json", "{}")
    other = _spelled(beside, "Attributes.json")
    _tracks(ds, far / "rec", pattern="trajectories.csv", src_format="idtrackerai_csv")
    cell = f'"[{{""name"":""{other.name}"",""size_bytes"":2,""mtime_iso"":"""",'
    index = ds.get_root("tracks_raw") / "index.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_text(
        f"abs_path,src_format,companions\n{table},idtrackerai_csv,"
        f'{cell}""md5"":""""}}]"\n'
    )

    assert list(_refused(plan_export(ds))) == ["outside_files"]


# -- links that no plan copies through ----------------------------------------


@pytest.mark.parametrize("folder", ["other", "tracks_raw"])
def test_an_outside_folder_that_links_into_the_dataset_is_refused(
    folder: str, ds: Dataset, far: Path
) -> None:
    table = _file(ds.base_dir / folder / "a.csv")
    (far / "a.csv").symlink_to(table)
    _tracks(ds, far)
    _rows(ds, "tracks_raw", table)

    found = plan_export(ds)

    assert found.refusals
    assert set(_refused(found)) <= {"raw_link", "outside_files"}


def test_a_link_beside_a_companion_of_both_names_is_refused(
    ds: Dataset, far: Path
) -> None:
    table = _file(far / "new" / "trajectories.csv")
    _ = _file(far / "new" / "attributes.json", "{}")
    (far / "old").mkdir()
    (far / "old" / "trajectories.csv").symlink_to(table)
    _ = _file(far / "old" / "attributes.json", "{ }")
    _tracks(ds, far / "old", pattern="trajectories.csv", src_format="idtrackerai_csv")
    _ = ds.scan_tracks()

    found = plan_export(ds)

    assert _refused(found) == {"raw_link": (str(far / "old" / "trajectories.csv"),)}


# -- files that cannot be read -------------------------------------------------


def _left_out(ds: Dataset, tmp_path: Path, closed: Path) -> list[str]:
    """Export without *closed*, which cannot be read, and import what was written."""
    closed.chmod(0)
    try:
        report = export_dataset(
            ds, tmp_path / "out.mosaic", leave_out_missing=True
        ).report
    finally:
        closed.chmod(0o644)
    _ = import_dataset(tmp_path / "out.mosaic", tmp_path / "imported")
    return [line.path for line in report.left_out if line.reason == "missing"]


def test_an_unreadable_file_that_a_source_walks_is_left_out(
    ds: Dataset, far: Path, tmp_path: Path
) -> None:
    table = _file(far / "a.csv")
    _tracks(ds, far)
    _rows(ds, "tracks_raw", table)

    assert _left_out(ds, tmp_path, table) == [str(table)]

    index = tmp_path / "imported" / "tracks_raw" / "index.csv"
    assert index.read_text() == f"abs_path\n{table}\n"


@pytest.mark.parametrize("declared", [True, False])
def test_an_unreadable_companion_is_missing(
    declared: bool, ds: Dataset, far: Path, tmp_path: Path
) -> None:
    table = _file(far / "trajectories.csv")
    beside = _file(far / "attributes.json", "{}")
    if declared:
        _tracks(ds, far, pattern="trajectories.csv", src_format="idtrackerai_csv")
    index = ds.get_root("tracks_raw") / "index.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_text(f"abs_path,src_format\n{table},idtrackerai_csv\n")

    beside.chmod(0)
    try:
        found = plan_export(ds)
    finally:
        beside.chmod(0o644)

    assert _refused(found) == {"missing": (str(beside),)}
    assert _left_out(ds, tmp_path, beside) == [str(beside)]


def test_a_file_that_goes_after_the_walk_is_missing(
    ds: Dataset, far: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = _file(far / "a.csv")
    _tracks(ds, far)
    walk_source = outside.walk_source

    def walk_then_remove(
        dataset: Dataset, declared: DeclaredSource, location: Path, real: RealPaths
    ) -> SourceWalk:
        walk = walk_source(dataset, declared, location, real)
        table.unlink()
        return walk

    monkeypatch.setattr(outside, "walk_source", walk_then_remove)

    assert _refused(plan_export(ds)) == {"missing": (str(table),)}


def test_a_file_that_goes_after_the_plan_refuses_the_export(
    ds: Dataset, far: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = _file(far / "a.csv")
    _tracks(ds, far)
    gather = plan.gather

    def gather_then_remove(
        dataset: Dataset,
        declared: Sequence[DeclaredSource],
        files: outside.DatasetFiles,
        cells: Sequence[outside.Cell],
    ) -> outside.Outside:
        found = gather(dataset, declared, files, cells)
        table.unlink()
        return found

    monkeypatch.setattr(plan, "gather", gather_then_remove)

    with pytest.raises(ExportRefusedError) as refused:
        _ = export_dataset(ds, tmp_path / "out.mosaic")

    assert refused.value.reason == "changed"


# -- a linked raw folder -------------------------------------------------------


def test_a_linked_raw_folder_that_an_unscanned_source_names_is_refused(
    ds: Dataset, far: Path
) -> None:
    _ = _file(far / "tracks_raw" / "a.csv")
    root = ds.get_root("tracks_raw")
    root.rmdir()
    root.symlink_to(far / "tracks_raw")
    _tracks(ds, far / "tracks_raw")

    assert _refused(plan_export(ds)) == {"raw_link": ("tracks_raw",)}
