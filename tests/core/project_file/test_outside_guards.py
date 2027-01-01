"""Layouts of raw files outside a dataset, and what an export says about each."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.manifest import LabelsScanSource, MediaScanSource, TracksScanSource
from mosaic.core.pipeline.graph import Recipe, save_recipe
from mosaic.core.pipeline.markers import INFLIGHT_MARKER_NAME
from mosaic.core.project_file import export_dataset, import_dataset, plan_export
from mosaic.core.project_file.documents import ExportRefusal
from mosaic.core.project_file.plan import ExportPlan
from tests.helpers import MakeStore, make_dataset


def _file(path: Path, content: str = "a\n1\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(content)
    return path


def _link(at: Path, target: Path) -> Path:
    at.parent.mkdir(parents=True, exist_ok=True)
    at.symlink_to(target)
    return at


def _tracks(
    ds: Dataset,
    folder: Path | str,
    *patterns: str,
    source_id: str = "poses",
    src_format: str = "trex_npz",
    files: tuple[str, ...] = (),
) -> None:
    fields: dict[str, object] = {"files": files} if files else {}
    fields.update({} if files else {"patterns": patterns or ("*.csv",)})
    fields.update({"id": source_id, "path": str(folder), "src_format": src_format})
    ds.add_scan_source(TracksScanSource.model_validate(fields))


def _media(ds: Dataset, folder: Path | str, source_id: str = "videos") -> None:
    ds.add_scan_source(MediaScanSource(id=source_id, path=str(folder)))


def _rows(ds: Dataset, root: str, *paths: Path | str) -> None:
    index = ds.get_root(root) / "index.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_text("".join(f"{line}\n" for line in ("abs_path", *paths)))


def _companion_row(ds: Dataset, table: Path | str, *names: str) -> None:
    records = [
        {"name": name, "size_bytes": 1, "mtime_iso": "", "md5": ""} for name in names
    ]
    cell = json.dumps(records).replace('"', '""')
    index = ds.get_root("tracks_raw") / "index.csv"
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_text(f'abs_path,src_format,companions\n{table},trex_npz,"{cell}"\n')


def _refused(found: ExportPlan) -> dict[ExportRefusal, Sequence[str]]:
    return {refusal.reason: refusal.paths for refusal in found.refusals}


def _message(found: ExportPlan) -> str:
    [refusal] = found.refusals
    return refusal.message


def _members(found: ExportPlan) -> set[str]:
    return {member.name.removeprefix("dataset/") for member in found.members}


def _copied(found: ExportPlan) -> dict[str, str]:
    assert found.refusals == ()
    return {
        line.member.removeprefix("dataset/"): line.source
        for line in found.report.copied_in
    }


def _imported(ds: Dataset, tmp_path: Path) -> Dataset:
    out = tmp_path / "out.mosaic"
    _ = export_dataset(ds, out)
    return open_dataset(import_dataset(out, tmp_path / "imported").manifest)


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "ds")


@pytest.fixture
def far(tmp_path: Path) -> Path:
    folder = (tmp_path / "far").resolve()
    folder.mkdir()
    return folder


# -- links ---------------------------------------------------------------------


def test_a_link_in_a_store_of_the_dataset_is_refused(
    ds: Dataset, far: Path, make_imgstore: MakeStore
) -> None:
    store, _ = make_imgstore(name="session", parent=ds.get_root("media_raw"))
    _ = _link(store / "extra.npz", _file(far / "extra.npz"))
    _media(ds, "media_raw")

    found = plan_export(ds)

    assert _refused(found) == {"raw_link": ("media_raw/session/extra.npz",)}
    assert "it lies inside an image store" in _message(found)


def test_a_source_folder_that_leads_to_a_file_is_refused(
    ds: Dataset, far: Path
) -> None:
    folder = ds.base_dir / "raw" / "in"
    folder.mkdir(parents=True)
    _tracks(ds, "raw/in")
    folder.rmdir()
    _ = _link(folder, _file(far / "in"))

    assert "it leads to a file" in _message(plan_export(ds))


def test_a_linked_file_that_a_series_source_lists_is_refused(
    ds: Dataset, far: Path
) -> None:
    link = _link(ds.base_dir / "marks" / "x.json", _file(far / "x.json", "{}"))
    ds.add_scan_source(
        LabelsScanSource(
            id="points", path="marks", series="keypoints", files=(link.name,)
        )
    )

    found = plan_export(ds)

    assert _refused(found) == {"raw_link": ("marks/x.json",)}
    assert "a file of a label revision" in _message(found)


def test_a_link_below_a_source_that_does_not_take_it_is_refused(
    ds: Dataset, far: Path
) -> None:
    root = ds.get_root("tracks_raw")
    _ = _link(root / "a.csv", _file(far / "a.csv"))
    _tracks(ds, "tracks_raw", "*.txt")
    _rows(ds, "tracks_raw", "tracks_raw/a.csv")

    found = plan_export(ds)

    assert _refused(found) == {"raw_link": ("tracks_raw/a.csv",)}
    assert "a scan takes no file there" in _message(found)


def test_a_linked_video_with_frame_times_is_refused(ds: Dataset, far: Path) -> None:
    video = _file(far / "a.mp4", "video")
    _ = _file(far / "frametimes.npy", "")
    _ = _link(ds.get_root("media_raw") / "a.mp4", video)
    _media(ds, "media_raw")

    assert "a companion file" in _message(plan_export(ds))


def test_two_raw_folders_that_lead_to_one_folder_are_refused(
    ds: Dataset, far: Path
) -> None:
    _ = _file(far / "a.csv")
    for key in ("media_raw", "tracks_raw"):
        root = ds.get_root(key)
        root.rmdir()
        _ = _link(root, far)
    _rows(ds, "labels_raw", "tracks_raw/a.csv")

    found = plan_export(ds)

    assert "a file below it is also at" in _message(found)


def test_a_linked_companion_of_an_outside_file_is_refused(
    ds: Dataset, far: Path
) -> None:
    _ = _file(far / "rec" / "trajectories.csv")
    link = _link(
        far / "rec" / "attributes.json", _file(far / "other" / "attributes.json", "{}")
    )
    _tracks(ds, far / "rec", "trajectories.csv", src_format="idtrackerai_csv")

    assert _refused(plan_export(ds)) == {"raw_link": (str(link),)}


def test_a_row_that_names_a_file_by_a_link_of_another_name_is_refused(
    ds: Dataset, far: Path
) -> None:
    table = _file(far / "src" / "a.csv")
    other = _link(far / "b.csv", table)
    _tracks(ds, far / "src")
    _rows(ds, "tracks_raw", other)

    found = plan_export(ds)

    assert _refused(found) == {"raw_link": (str(other),)}
    assert "a row names its file by another name" in _message(found)


def test_a_source_folder_under_another_name_says_to_declare_its_target(
    ds: Dataset, far: Path
) -> None:
    _ = _file(far / "share" / "a.csv")
    alias = _link(far / "nas", far / "share")
    _tracks(ds, alias)

    message = _message(plan_export(ds))

    assert "its target has another name" in message
    assert f"declare the source at {far / 'share'}" in message


# -- places --------------------------------------------------------------------


def test_two_files_that_need_one_place_are_refused(ds: Dataset, far: Path) -> None:
    table = _file(far / "real" / "a.csv")
    beside = _file(far / "real" / "extra.txt", "one")
    _ = _link(far / "seen" / "a.csv", table)
    walked = _file(far / "seen" / "extra.txt", "two")
    _tracks(ds, far / "seen", "*.csv", "*.txt")
    _companion_row(ds, table, "extra.txt")

    assert _refused(plan_export(ds)) == {
        "outside_files": tuple(sorted((str(beside), str(walked))))
    }


def test_a_dataset_file_that_an_outside_source_takes_is_refused(
    ds: Dataset, far: Path
) -> None:
    table = _file(ds.base_dir / "other" / "a.csv")
    _ = _link(far / "a.csv", table)
    _tracks(ds, far)

    assert _refused(plan_export(ds)) == {"outside_files": (str(table),)}


def test_a_row_that_names_a_dataset_file_of_an_outside_source_is_not_renamed(
    ds: Dataset, far: Path
) -> None:
    table = _file(ds.base_dir / "other" / "a.csv")
    link = _link(far / "b.csv", table)
    _rows(ds, "tracks_raw", table)
    _tracks(ds, far)

    assert _refused(plan_export(ds))["raw_link"] == (str(link),)


def test_a_folder_that_a_row_names_and_that_is_no_store_is_refused(
    ds: Dataset, far: Path
) -> None:
    _ = _file(far / "folder" / "a.csv")
    _rows(ds, "tracks_raw", far / "folder")

    assert _refused(plan_export(ds)) == {"outside_files": (str(far / "folder"),)}


def test_a_store_below_a_linked_raw_folder_keeps_its_path(
    ds: Dataset, far: Path, make_imgstore: MakeStore, tmp_path: Path
) -> None:
    store, _ = make_imgstore(name="session", parent=far / "videos")
    root = ds.get_root("media_raw")
    root.rmdir()
    _ = _link(root, far / "videos")
    _rows(ds, "media_raw", store)

    found = plan_export(ds)

    assert found.refusals == ()
    assert not any(name.startswith("imported/") for name in _members(found))
    index = _imported(ds, tmp_path).get_root("media_raw") / "index.csv"
    assert index.read_text() == "abs_path\nmedia_raw/session\n"


def test_a_claim_in_a_store_stays_behind(
    ds: Dataset, far: Path, make_imgstore: MakeStore
) -> None:
    store, _ = make_imgstore(name="session", parent=far / "rec")
    claim = _file(store / INFLIGHT_MARKER_NAME, "{}")
    _media(ds, far / "rec")

    found = plan_export(ds)

    assert str(claim) not in _copied(found).values()
    assert [
        line.count for line in found.report.left_out if line.reason == "process_state"
    ] == [1]


# -- files that cannot be read -------------------------------------------------


@pytest.mark.parametrize("what", ["a file of a store", "a walked file", "a folder"])
def test_what_cannot_be_read_is_missing(
    what: str, ds: Dataset, far: Path, make_imgstore: MakeStore
) -> None:
    if what == "a file of a store":
        store, _ = make_imgstore(name="session", parent=far / "rec")
        closed = store / "metadata.yaml"
        closed = min(store.rglob("*.npy"))
        _rows(ds, "media_raw", store)
    elif what == "a walked file":
        closed = _file(far / "rec" / "a.csv")
        _tracks(ds, far / "rec")
    else:
        closed = _file(far / "rec" / "sub" / "a.csv").parent
        _tracks(ds, far / "rec")

    mode = closed.stat().st_mode
    closed.chmod(0)
    try:
        found = plan_export(ds)
    finally:
        closed.chmod(mode)

    assert _refused(found) == {"missing": (str(closed),)}


def test_a_source_folder_with_a_store_that_cannot_be_read_is_missing(
    ds: Dataset, far: Path
) -> None:
    closed = _file(far / "rec" / "sub" / "metadata.yaml").parent
    _media(ds, far / "rec")

    closed.chmod(0)
    try:
        found = plan_export(ds)
    finally:
        closed.chmod(0o755)

    assert _refused(found) == {"missing": (str(closed),)}


# -- companions that a row records ---------------------------------------------


def test_a_recorded_companion_is_copied(ds: Dataset, far: Path) -> None:
    table = _file(far / "a.csv")
    beside = _file(far / "notes.txt")
    _companion_row(ds, table, "notes.txt")

    assert str(beside) in _copied(plan_export(ds)).values()


def test_a_recorded_companion_that_is_gone_is_missing(ds: Dataset, far: Path) -> None:
    table = _file(far / "a.csv")
    _companion_row(ds, table, "notes.txt")

    assert _refused(plan_export(ds)) == {"missing": (str(far / "notes.txt"),)}


# -- the path map --------------------------------------------------------------


def test_cells_and_sources_are_read_through_the_path_map(
    tmp_path: Path, far: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = _file(far / "rec" / "a.csv")
    _rows(ds, "tracks_raw", "/nowhere/rec/a.csv")
    monkeypatch.setenv("MOSAIC_PATH_MAP", json.dumps({"/nowhere": str(far)}))
    mapped = open_dataset(ds.manifest_path)
    _tracks(mapped, "/nowhere/rec")

    assert sorted(_copied(plan_export(mapped))) == ["imported/tracks/poses/rec/a.csv"]


# -- what a scan of the import finds -------------------------------------------


def test_an_empty_outside_source_folder_is_there_after_the_import(
    ds: Dataset, far: Path, tmp_path: Path
) -> None:
    _ = _file(far / "rec" / "notes.md")
    _ = _file(far / "videos" / "a.mp4", "video")
    _tracks(ds, far / "rec")
    _media(ds, far / "videos")

    imported = _imported(ds, tmp_path)

    [source] = imported.scan_sources("tracks")
    assert imported.resolve_source_path(source).is_dir()
    assert imported.scan_tracks().findings == ()


def test_an_empty_source_folder_of_the_dataset_is_there_after_the_import(
    ds: Dataset, tmp_path: Path
) -> None:
    (ds.base_dir / "raw").mkdir()
    _tracks(ds, "raw")

    imported = _imported(ds, tmp_path)

    assert (imported.base_dir / "raw").is_dir()
    assert imported.scan_tracks().findings == ()


@pytest.mark.parametrize("name", ["linked", "imported"])
def test_an_empty_folder_with_a_reserved_name_hides_nothing(
    name: str, ds: Dataset, tmp_path: Path
) -> None:
    _ = _file(ds.base_dir / "raw" / "a.csv")
    (ds.base_dir / "raw" / name).mkdir()
    _tracks(ds, "raw")
    _media(ds, f"raw/{name}")
    _ = ds.scan_tracks()
    imported = _imported(ds, tmp_path)
    _ = _file(imported.base_dir / "raw" / name / "new.csv")

    _ = imported.scan_tracks()

    index = imported.get_root("tracks_raw") / "index.csv"
    assert len(index.read_text().splitlines()) == 3


def test_a_source_of_a_marked_folder_takes_no_marker(ds: Dataset) -> None:
    folder = ds.base_dir / "imported"
    _ = _file(folder / ".mosaic-project-file", "{}")
    _ = _file(folder / "a.csv")
    _tracks(ds, "imported", "*")

    _ = ds.scan_tracks()

    index = ds.get_root("tracks_raw") / "index.csv"
    assert len(index.read_text().splitlines()) == 2


def test_the_marked_empty_folder_exports_again(
    ds: Dataset, far: Path, tmp_path: Path
) -> None:
    (far / "rec").mkdir()
    _tracks(ds, far / "rec")
    imported = _imported(ds, tmp_path)

    again = plan_export(imported)

    assert again.refusals == ()
    names = [member.name for member in again.members]
    assert len(names) == len(set(names))


def test_sources_that_take_the_same_files_are_named_in_the_notes(
    ds: Dataset, far: Path
) -> None:
    _ = _file(far / "a.csv")
    _tracks(ds, far, source_id="absolute")
    _tracks(ds, os.path.relpath(far, ds.base_dir), source_id="relative")

    notes = plan_export(ds).report.notes

    assert (
        "tracks sources `absolute` and `relative` take the same files, so a scan "
        "after an import can refuse them. Remove one of them"
    ) in notes


def test_a_note_names_what_a_preparing_step_reads_outside(
    ds: Dataset, far: Path
) -> None:
    points = _file(far / "points.xml", "<a/>")
    images = _file(far / "images" / "1.png", "x").parent
    recipe = {
        "schema_version": 1,
        "name": "prepare",
        "steps": [
            {
                "id": "points",
                "type": "op",
                "kind": "convert-points",
                "params": {"cvat_xml": str(points), "images_dir": str(images)},
            }
        ],
    }
    _ = save_recipe(ds.base_dir, Recipe.model_validate(recipe))

    notes = "\n".join(plan_export(ds).report.notes)

    assert f"step `points` of `prepare` reads `{points}`" in notes


# -- the cost ------------------------------------------------------------------


def test_the_cost_of_a_raw_file_does_not_grow_with_its_depth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One more file below 20 folders asks the file system a few times, not 20."""
    calls: list[None] = []
    lstat = os.lstat

    def counted(path: str | Path, *, dir_fd: int | None = None) -> os.stat_result:
        calls.append(None)
        return lstat(path, dir_fd=dir_fd)

    found: list[int] = []
    for files in (10, 60):
        home = tmp_path.resolve() / f"with{files}"
        ds = make_dataset(home / "ds")
        folder = home.joinpath("far", *(f"level{depth}" for depth in range(20)))
        tables = [_file(folder / f"{number}.csv") for number in range(files)]
        _tracks(ds, folder)
        _rows(ds, "tracks_raw", *tables)
        calls.clear()
        with monkeypatch.context() as patch:
            patch.setattr(os, "lstat", counted)
            assert plan_export(ds).refusals == ()
        found.append(len(calls))

    assert (found[1] - found[0]) / 50 < 8


# -- what a refused link does not bring with it --------------------------------


def test_a_store_that_cannot_be_read_and_a_row_names_is_missing(
    ds: Dataset, far: Path
) -> None:
    store = _file(far / "rec" / "metadata.yaml").parent
    _rows(ds, "media_raw", store)

    store.chmod(0)
    try:
        found = plan_export(ds)
    finally:
        store.chmod(0o755)

    assert _refused(found) == {"missing": (str(store),)}


def test_a_refused_companion_link_is_not_read(ds: Dataset, far: Path) -> None:
    _ = _file(far / "rec" / "trajectories.csv")
    target = _file(far / "other" / "attributes.json", "{}")
    link = _link(far / "rec" / "attributes.json", target)
    _tracks(ds, far / "rec", "trajectories.csv", src_format="idtrackerai_csv")

    target.chmod(0)
    try:
        found = plan_export(ds)
    finally:
        target.chmod(0o644)

    assert _refused(found) == {"raw_link": (str(link),)}


@pytest.mark.parametrize("scanned", [False, True])
def test_a_refused_link_of_the_dataset_gives_its_target_no_place(
    scanned: bool, ds: Dataset, far: Path
) -> None:
    listed = _file(far / "a.csv")
    link = _link(ds.get_root("tracks_raw") / "b.csv", listed)
    if scanned:
        _tracks(ds, ds.get_root("tracks_raw"), "b.csv", source_id="inside")
    _rows(ds, "tracks_raw", link)
    _tracks(ds, far, files=("a.csv",))

    found = plan_export(ds)

    # The target keeps its place outside, so the refusal names the row as renamed.
    assert _refused(found) == {"raw_link": ("tracks_raw/b.csv", str(link))}


def test_a_refused_link_to_a_left_out_file_that_a_row_names_is_refused(
    ds: Dataset,
) -> None:
    state = _file(ds.base_dir / "_tracking" / "a.csv")
    link = _link(ds.get_root("tracks_raw") / "b.csv", state)
    _rows(ds, "tracks_raw", link)

    found = plan_export(ds)

    assert _refused(found)["raw_link"] == ("tracks_raw/b.csv",)


def test_a_store_of_nothing_but_links_is_refused_for_them(
    ds: Dataset, far: Path, make_imgstore: MakeStore
) -> None:
    store, _ = make_imgstore(name="session", parent=far / "rec")
    links: list[str] = []
    for number, path in enumerate(sorted(store.rglob("*"))):
        if path.is_file():
            target = path.rename(far / f"{number}{path.suffix}")
            links.append(str(_link(path, target)))
    _rows(ds, "media_raw", store)

    found = plan_export(ds)

    assert list(_refused(found)) == ["raw_link"]
    assert sorted(_refused(found)["raw_link"])[: len(links)] == sorted(links)


def test_a_scan_takes_no_file_that_only_holds_a_folder(
    ds: Dataset, far: Path, tmp_path: Path
) -> None:
    (far / "rec").mkdir()
    _tracks(ds, far / "rec", "*")

    imported = _imported(ds, tmp_path)

    assert imported.scan_tracks().findings == ()
    index = imported.get_root("tracks_raw") / "index.csv"
    assert not index.exists() or len(index.read_text().splitlines()) <= 1
