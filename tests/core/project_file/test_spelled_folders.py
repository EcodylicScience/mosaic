"""Outside folders that a disk reads as one and that are spelled in two ways.

An export gives each folder one spelling, so that the computer it was made on can
import it. A disk that tells the spellings apart holds two folders, and both are
exported.
"""

from __future__ import annotations

import tempfile
import unicodedata
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.annotations.projection import write_keypoint_set_revision
from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.manifest import LabelsScanSource, MediaScanSource, TracksScanSource
from mosaic.core.project_file import (
    ExportPlan,
    export_dataset,
    import_dataset,
    plan_export,
)
from mosaic.core.project_file.places import Places
from tests.helpers import (
    make_dataset,
    pose_frame,
    pose_object,
    pose_set,
    write_clocked_store,
)


def _ignores_case() -> bool:
    with tempfile.NamedTemporaryFile(prefix="case") as handle:
        return (
            Path(handle.name.upper()).exists() or Path(handle.name.swapcase()).exists()
        )


pytestmark = pytest.mark.skipif(
    not _ignores_case(), reason="needs a disk that ignores case"
)


def _file(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(f"{path.name}\n")
    return path


def _rows(ds: Dataset, root: str) -> list[tuple[str, str]]:
    index = ds.get_root(root) / "index.csv"
    table = pd.read_csv(index, dtype=str, keep_default_na=False)
    return [
        (ds.resolve_path(str(cell)).read_text(), str(cell).rsplit("/", 1)[1])
        for cell in table["abs_path"]
    ]


def _imported(ds: Dataset, tmp_path: Path) -> Dataset:
    plan = plan_export(ds)
    assert plan.refusals == ()
    _ = export_dataset(ds, tmp_path / "out.mosaic")
    _ = (tmp_path / "home").rename(tmp_path / "gone")
    result = import_dataset(tmp_path / "out.mosaic", tmp_path / "imported")
    return open_dataset(result.manifest)


def _tracks(
    ds: Dataset, source_id: str, folder: Path, *patterns: str, **fields: object
) -> None:
    source = TracksScanSource.model_validate(
        {
            "id": source_id,
            "path": str(folder),
            "src_format": "idtrackerai_csv",
            **({"patterns": patterns} if patterns else {}),
            **fields,
        }
    )
    ds.add_scan_source(source)


def _paths(ds: Dataset) -> list[str]:
    return [source.path for source in ds.scan_sources("tracks")]


def test_rows_that_spell_a_folder_in_two_ways_follow_one(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ds = make_dataset(home / "ds")
    far = home / "far"
    video = _file(far / "A" / "v.mp4")
    table = _file(far / "A" / "y_b.csv")
    index = ds.get_root("media_raw") / "index.csv"
    _ = index.write_text(f"abs_path\n{far / 'a' / video.name}\n")
    _tracks(ds, "t", far, "*_b.csv")
    _ = ds.scan_tracks()
    before = _rows(ds, "media_raw"), _rows(ds, "tracks_raw")

    imported = _imported(ds, tmp_path)

    assert (_rows(imported, "media_raw"), _rows(imported, "tracks_raw")) == before
    held = (imported.base_dir / "imported").rglob(table.name)
    assert [path.parent.name for path in held] == ["A"]
    cell = (imported.get_root("media_raw") / "index.csv").read_text()
    assert "/far/A/" in cell
    assert plan_export(imported).refusals == ()


def test_an_inside_source_spelled_otherwise_gets_no_second_folder(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "home" / "ds")
    _ = _file(ds.base_dir / "Raw" / "x.csv")
    _tracks(ds, "t", ds.base_dir / "raw", "*.csv")

    plan = plan_export(ds)
    _ = export_dataset(ds, tmp_path / "out.mosaic")
    _ = import_dataset(tmp_path / "out.mosaic", tmp_path / "imported")

    assert plan.refusals == ()


def test_the_last_check_refuses_two_names_that_are_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    ds = make_dataset(home / "ds")
    far = home / "far"
    _ = _file(far / "A" / "x.csv")
    _ = _file(far / "A" / "y_b.csv")
    _tracks(ds, "outer", far, "x.csv")
    _tracks(ds, "inner", far / "a", "*_b.csv")

    # As if a folder had kept two spellings.
    def unify(_places: Places) -> set[str]:
        return set()

    def spell(_places: Places, parts: tuple[str, ...], _path: Path) -> tuple[str, ...]:
        return parts

    monkeypatch.setattr(Places, "unify", unify)
    monkeypatch.setattr(Places, "spell", spell)

    plan: ExportPlan = plan_export(ds)

    [refusal] = [r for r in plan.refusals if "Two spellings are one name" in r.message]
    assert refusal.reason == "outside_files"


def _media_rows(ds: Dataset, *paths: Path) -> None:
    index = ds.get_root("media_raw") / "index.csv"
    cells = "".join(f"{path}\n" for path in paths)
    _ = index.write_text(f"abs_path\n{cells}")


def _rescans_alike(ds: Dataset) -> None:
    index = ds.get_root("tracks_raw") / "index.csv"
    kept = index.read_bytes()
    _ = ds.scan_tracks()
    assert index.read_bytes() == kept


def test_one_file_that_two_rows_spell_in_two_ways(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ds = make_dataset(home / "ds")
    far = home / "far"
    video = _file(far / "A" / "v.mp4")
    _ = _file(far / "A" / "sub" / "x.csv")
    _ = _file(far / "A" / "y.txt")
    _media_rows(ds, far / "a" / video.name, far / "A" / video.name)
    _tracks(ds, "t", far, "sub/*.csv", "*.txt")
    _ = ds.scan_tracks()
    before = _rows(ds, "media_raw"), _rows(ds, "tracks_raw")

    imported = _imported(ds, tmp_path)

    assert (_rows(imported, "media_raw"), _rows(imported, "tracks_raw")) == before
    _rescans_alike(imported)


def test_images_in_two_spellings_of_a_folder_get_one(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ds = make_dataset(home / "ds")
    other = make_dataset(home / "other", name="other")
    first = _file(other.base_dir / "Cam" / "1.png")
    _ = _file(other.base_dir / "Cam" / "2.png")
    images = (first, other.base_dir / "cam" / "2.png")
    frames = [
        pose_frame(image, pose_object((1.0, 2.0), (5.0, 6.0)), frame_index=index)
        for index, image in enumerate(images)
    ]
    _ = write_keypoint_set_revision(
        other,
        set_key="points",
        annotations=pose_set(frames, image_root=other.base_dir),
        origin={},
    )
    claimed = other.get_root("labels_raw") / "keypoints"
    ds.add_scan_source(
        LabelsScanSource(id="points", path=str(claimed), series="keypoints")
    )

    imported = _imported(ds, tmp_path)

    held = (imported.base_dir / "imported").rglob("*.png")
    assert sorted(path.parent.name for path in held) == ["Cam", "Cam"]


def test_an_image_that_only_an_import_finds_by_another_spelling_is_named(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    ds = make_dataset(home / "ds")
    _ = _file(ds.base_dir / "b.png")
    named = ds.base_dir / "B.PNG"
    _ = write_keypoint_set_revision(
        ds,
        set_key="points",
        annotations=pose_set(
            [pose_frame(named, pose_object((1.0, 2.0), (5.0, 6.0)), frame_index=0)],
            image_root=ds.base_dir,
        ),
        origin={},
    )

    # The labels folder is a link, so the revision's root leads elsewhere here
    # and to the dataset in an import.
    held = home / "big" / "x" / "labels_raw"
    held.parent.mkdir(parents=True)
    _ = ds.get_root("labels_raw").rename(held)
    ds.get_root("labels_raw").symlink_to(held)
    plan = plan_export(ds)

    assert plan.refusals == ()
    assert any("`B.PNG`" in note for note in plan.report.notes), plan.report.notes


def _walk_refusal(ds: Dataset, first: Path, second: Path) -> str:
    """The message of the one refusal, which names both spellings."""
    [refusal] = plan_export(ds).refusals
    assert refusal.reason == "outside_files"
    assert {str(first), str(second)} <= set(refusal.paths), refusal.paths
    assert "Write the source path the same way" in refusal.message
    return refusal.message


@pytest.mark.parametrize("pattern", ["sub/*.csv", "*/x.csv", "ca*/x.csv"])
def test_two_walks_that_spell_a_folder_in_two_ways_refuse(
    pattern: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    far = (tmp_path / "far").resolve()
    folder = far / "cage1"
    _ = _file(folder / "sub" / "x.csv")
    _ = _file(folder / "x.csv")
    _ = _file(folder / "y_b.csv")
    _tracks(ds, "outer", far, pattern)
    _tracks(ds, "inner", far / "Cage1", "*_b.csv")

    message = _walk_refusal(ds, folder, far / "Cage1")

    assert "Unicode" not in message


def test_a_listed_file_spells_its_folders_as_a_walk(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    far = (tmp_path / "far").resolve()
    _ = _file(far / "A" / "x.csv")
    _ = _file(far / "A" / "y_b.csv")
    _tracks(ds, "outer", far, "*/x.csv")
    ds.add_scan_source(
        LabelsScanSource(
            id="inner",
            path=str(far),
            src_format="boris_aggregated_csv",
            files=("a/y_b.csv",),
        )
    )

    _ = _walk_refusal(ds, far / "A", far / "a")


def test_the_folder_of_an_image_store_is_not_respelled(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    far = (tmp_path / "far").resolve()
    _ = write_clocked_store(far, "", [0.0, 0.1], recording="cage1")
    _ = _file(far / "cage1" / "y_b.csv")
    ds.add_scan_source(MediaScanSource(id="videos", path=str(far)))
    _tracks(ds, "inner", far / "Cage1", "*_b.csv")

    _ = _walk_refusal(ds, far / "cage1", far / "Cage1")


def test_spellings_that_differ_only_in_form_are_said_to(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    far = (tmp_path / "far").resolve()
    composed = unicodedata.normalize("NFC", "\u00e9")
    parted = unicodedata.normalize("NFD", composed)
    _ = _file(far / composed / "x.csv")
    _ = _file(far / composed / "y_b.csv")
    _tracks(ds, "outer", far, "*/x.csv")
    _tracks(ds, "inner", far / parted, "*_b.csv")

    message = _walk_refusal(ds, far / composed, far / parted)

    assert "differ only in Unicode form" in message


def test_a_source_without_files_follows_the_walk(tmp_path: Path) -> None:
    home = tmp_path / "home"
    ds = make_dataset(home / "ds")
    far = home / "far"
    _ = _file(far / "A" / "sub" / "x.csv")
    _tracks(ds, "outer", far, "sub/*.csv")
    _tracks(ds, "inner", far / "a", "*.npy")
    _ = ds.scan_tracks()
    before = _rows(ds, "tracks_raw")

    imported = _imported(ds, tmp_path)

    assert _paths(imported)[1].endswith("/far/A")
    assert _rows(imported, "tracks_raw") == before
    _rescans_alike(imported)


def test_walks_with_places_of_their_own_keep_their_spellings(
    tmp_path: Path,
) -> None:
    home = tmp_path / "home"
    ds = make_dataset(home / "ds")
    far = home / "far"
    _ = _file(far / "Rec" / "x.csv")
    _ = _file(far / "Rec" / "y_b.csv")
    _tracks(ds, "t", far / "Rec", "x.csv")
    ds.add_scan_source(
        LabelsScanSource(
            id="l",
            path=str(far / "rec"),
            src_format="boris_aggregated_csv",
            patterns=("*_b.csv",),
        )
    )

    plan = plan_export(ds)

    assert plan.refusals == ()
    folders = {m.name.rsplit("/", 1)[0] for m in plan.members if "x.csv" in m.name}
    assert folders == {"dataset/imported/tracks/t/Rec"}
    assert any("imported/labels/l/rec/" in member.name for member in plan.members)
