"""What an export says about the files of an outside folder that no scan takes."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.manifest import (
    LabelsScanSource,
    MediaScanSource,
    TracksScanSource,
)
from mosaic.core.pipeline.graph import Recipe, save_recipe
from mosaic.core.project_file import export_dataset, import_dataset, plan_export
from tests.helpers import MakeStore, make_dataset


def _file(path: Path, content: str = "a\n1\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(content)
    return path


def _tracks(
    ds: Dataset,
    folder: Path,
    pattern: str = "*.csv",
    source_id: str = "poses",
    files: tuple[str, ...] = (),
) -> None:
    fields: dict[str, object] = {"files": files} if files else {}
    fields.update({} if files else {"patterns": (pattern,)})
    fields.update({"id": source_id, "path": str(folder), "src_format": "trex_npz"})
    ds.add_scan_source(TracksScanSource.model_validate(fields))


def _left(ds: Dataset) -> list[str]:
    """The notes about what stays in outside folders."""
    found = plan_export(ds)
    assert found.refusals == ()
    return [
        note for note in found.report.notes if note.startswith("The export does not")
    ]


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "ds")


@pytest.fixture
def far(tmp_path: Path) -> Path:
    folder = (tmp_path / "far").resolve()
    folder.mkdir()
    return folder


def test_a_note_names_the_untaken_files_and_the_linked_folders(
    ds: Dataset, far: Path, tmp_path: Path
) -> None:
    _ = _file(far / "rec" / "taken.csv")
    for name in ("a.txt", "b.txt", "c.txt", "sub/d.txt", "y.txt", "z.txt"):
        _ = _file(far / "rec" / name)
    elsewhere = _file(tmp_path / "elsewhere" / "inside.csv").parent
    (far / "rec" / "linked").symlink_to(elsewhere)
    _tracks(ds, far / "rec")

    [note] = _left(ds)

    assert note == (
        "The export does not copy 6 files that no scan takes and does not enter 1 "
        f"linked subfolder of the folder `{far / 'rec'}`: a.txt, b.txt, c.txt, "
        "linked/, sub/d.txt and 2 more"
    )
    copied = [line.source for line in plan_export(ds).report.copied_in]
    assert copied == [str(far / "rec" / "taken.csv")]


def test_files_of_mosaic_and_of_the_system_do_not_count(ds: Dataset, far: Path) -> None:
    _ = _file(far / "taken.csv")
    for name in (".DS_Store", "._taken.csv", "sub/.DS_Store", ".mosaic-empty-folder"):
        _ = _file(far / name)
    _tracks(ds, far)

    assert _left(ds) == []


def test_a_list_of_files_gets_no_note(ds: Dataset, far: Path) -> None:
    _ = _file(far / "taken.csv")
    _ = _file(far / "other.txt")
    _tracks(ds, far, files=("taken.csv",))

    assert _left(ds) == []


def test_sources_of_one_folder_get_one_note(ds: Dataset, far: Path) -> None:
    for name in ("one.csv", "two.npz", "neither.txt"):
        _ = _file(far / name)
    _tracks(ds, far, "*.csv", "tables")
    _tracks(ds, far, "*.npz", "arrays")

    [note] = _left(ds)

    assert note == (
        "The export does not copy 1 file that no scan takes of the folder "
        f"`{far}`: neither.txt"
    )


def test_a_linked_folder_that_is_a_source_is_not_left(
    ds: Dataset, far: Path, tmp_path: Path
) -> None:
    _ = _file(far / "taken.csv")
    elsewhere = _file(tmp_path / "elsewhere" / "inside.csv").parent
    (far / "linked").symlink_to(elsewhere)
    _tracks(ds, far, source_id="near")
    _tracks(ds, elsewhere, source_id="declared")

    assert _left(ds) == []


def test_the_files_of_an_image_store_are_taken(
    ds: Dataset, far: Path, make_imgstore: MakeStore
) -> None:
    _ = make_imgstore(name="session", parent=far)
    ds.add_scan_source(MediaScanSource(id="videos", path=str(far)))

    assert _left(ds) == []


def test_an_imported_dataset_exports_without_the_note(
    ds: Dataset, far: Path, tmp_path: Path
) -> None:
    _ = _file(far / "taken.csv")
    _ = _file(far / "other.txt")
    _tracks(ds, far)
    first = _left(ds)
    out = tmp_path / "out.mosaic"
    _ = export_dataset(ds, out)
    imported = open_dataset(import_dataset(out, tmp_path / "imported").manifest)

    assert len(first) == 1
    assert _left(ds) == first
    assert _left(imported) == []


def test_20_000_untaken_files_ask_the_file_system_twice_each(
    ds: Dataset, far: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _file(far / "taken.csv")
    for number in range(20_000):
        os.close(os.open(far / f"{number:05}.txt", os.O_CREAT | os.O_WRONLY))
    _tracks(ds, far)
    calls: list[None] = []
    lstat = os.lstat

    def counted(path: str | Path, *, dir_fd: int | None = None) -> os.stat_result:
        calls.append(None)
        return lstat(path, dir_fd=dir_fd)

    with monkeypatch.context() as patch:
        patch.setattr(os, "lstat", counted)
        [note] = _left(ds)

    assert "20000 files that no scan takes" in note
    assert note.endswith(
        "00000.txt, 00001.txt, 00002.txt, 00003.txt, 00004.txt and 19995 more"
    )
    assert len(calls) < 21_000 * 3


@pytest.mark.parametrize("target", ["sibling", "other_source", "dataset"])
def test_a_linked_folder_whose_target_is_held_elsewhere_is_not_named(
    ds: Dataset, far: Path, tmp_path: Path, target: str
) -> None:
    _ = _file(far / "rec" / "taken.csv")
    folders = {
        "sibling": far / "rec" / "sibling",
        "other_source": tmp_path.resolve() / "more" / "below",
        "dataset": ds.base_dir / "kept",
    }
    _ = _file(folders[target] / "inside.csv")
    (far / "rec" / "linked").symlink_to(folders[target])
    _tracks(ds, far / "rec", "taken.csv")
    if target == "other_source":
        _tracks(ds, tmp_path.resolve() / "more", source_id="more")

    assert [note for note in _left(ds) if "linked/" in note] == []


def test_a_linked_folder_that_leads_elsewhere_is_not_entered(
    ds: Dataset, far: Path, tmp_path: Path
) -> None:
    _ = _file(far / "taken.csv")
    elsewhere = _file(tmp_path / "elsewhere" / "inside.csv").parent
    (far / "linked").symlink_to(elsewhere)
    _tracks(ds, far)

    assert _left(ds) == [
        f"The export does not enter 1 linked subfolder of the folder `{far}`: linked/"
    ]


def test_a_file_of_nested_sources_is_counted_once_under_the_inner_one(
    ds: Dataset, far: Path
) -> None:
    for name in ("outer.txt", "inner/inner.txt", "inner/taken.csv"):
        _ = _file(far / name)
    _tracks(ds, far, "none.*", "outer")
    _tracks(ds, far / "inner", "*.csv", "inner")

    assert set(_left(ds)) == {
        "The export does not copy 1 file that no scan takes of the folder "
        f"`{far}`: outer.txt",
        "The export does not copy 1 file that no scan takes of the folder "
        f"`{far / 'inner'}`: inner.txt",
    }


def test_two_spellings_of_a_folder_count_its_files_once(ds: Dataset, far: Path) -> None:
    _ = _file(far / "Data" / "other.txt")
    if not (far / "data").is_dir():
        pytest.skip("the file system tells names apart by case")
    _tracks(ds, far / "Data", "*.csv", "first")
    _tracks(ds, far / "data", "*.npz", "second")

    notes = [n for n in plan_export(ds).report.notes if "does not copy" in n]

    assert len(notes) == 1


def test_links_to_nothing_and_looping_links_are_named_as_such(
    ds: Dataset, far: Path
) -> None:
    _ = _file(far / "taken.csv")
    (far / "gone.txt").symlink_to(far / "not_there")
    (far / "loop").symlink_to(far / "loop")
    _tracks(ds, far)

    assert _left(ds) == [
        "The export does not copy 1 link to nothing and 1 looping link of the "
        f"folder `{far}`: gone.txt (link to nothing), loop (looping link)"
    ]


def test_a_link_to_nothing_that_a_row_names_is_reported_as_missing_alone(
    ds: Dataset, far: Path
) -> None:
    _ = _file(far / "taken.csv")
    (far / "gone.csv").symlink_to(far / "not_there")
    _tracks(ds, far, "taken.csv")
    index = ds.get_root("tracks_raw") / "index.csv"
    _ = _file(index, f"abs_path\n{far / 'gone.csv'}\n")

    found = plan_export(ds)

    assert found.refusals != ()
    assert [n for n in found.report.notes if "gone.csv" in n] == []


def test_the_index_of_a_claimed_label_series_is_not_left_behind(
    ds: Dataset, far: Path
) -> None:
    series = far / "keypoints"
    for name in (".mosaic-series", "index.csv", "index.csv.lock"):
        _ = _file(series / name, "")
    _ = _file(series / "17-mice" / "rev1" / "annotations.mosaic.json", "{}")
    ds.add_scan_source(
        LabelsScanSource(id="points", path=str(series), series="keypoints")
    )

    assert [n for n in plan_export(ds).report.notes if "index.csv" in n] == []


def test_the_notes_of_outside_folders_come_last(ds: Dataset, far: Path) -> None:
    _ = _file(far / "taken.csv")
    _ = _file(far / "other.txt")
    _tracks(ds, far)
    points = _file(far.parent / "points" / "points.xml", "<a/>")
    recipe = {
        "schema_version": 1,
        "name": "prepare",
        "steps": [
            {
                "id": "points",
                "type": "op",
                "kind": "convert-points",
                "params": {"cvat_xml": str(points), "images_dir": str(points.parent)},
            }
        ],
    }
    _ = save_recipe(ds.base_dir, Recipe.model_validate(recipe))

    notes = plan_export(ds).report.notes

    assert "step `points`" in "".join(notes[:-1])
    assert notes[-1].endswith("other.txt")
