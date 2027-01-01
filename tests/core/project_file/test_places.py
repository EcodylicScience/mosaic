"""Where an export puts each file that it takes from outside the dataset."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import (
    LabelsScanSource,
    MediaScanSource,
    SourceKind,
    TracksScanSource,
)
from mosaic.core.project_file import plan_export
from mosaic.core.project_file.plan import ExportPlan
from mosaic.core.project_file.places import OutsideSource, Places
from tests.helpers import MakeStore, make_dataset


def _file(path: Path, content: str = "a\n1\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(content)
    return path


def _digest(folder: Path) -> str:
    return hashlib.sha256(folder.as_posix().encode()).hexdigest()[:16]


def _sources(*given: tuple[SourceKind, str, Path]) -> Places:
    return Places([OutsideSource(kind, name, folder) for kind, name, folder in given])


def test_one_source_keeps_its_folder_name() -> None:
    places = _sources(("tracks", "far", Path("/data/rec")))

    places.named(Path("/data/rec/day1/a.csv"), "tracks")
    places.allocate()

    assert places.source_parts("tracks", "far") == ("imported", "tracks", "far", "rec")
    assert places.member(Path("/data/rec/day1/a.csv")) == (
        *("imported", "tracks", "far", "rec"),
        *("day1", "a.csv"),
    )


def test_sources_over_one_folder_share_a_place() -> None:
    places = _sources(
        ("tracks", "first", Path("/data/rec")),
        ("tracks", "second", Path("/data/rec")),
    )

    shared = ("imported", "tracks", "first", "rec")
    assert places.source_parts("tracks", "first") == shared
    assert places.source_parts("tracks", "second") == shared


@pytest.mark.parametrize("inner_first", [False, True])
def test_nested_sources_share_the_outermost_folder(inner_first: bool) -> None:
    outer = ("tracks", "outer", Path("/data/rec"))
    inner = ("tracks", "inner", Path("/data/rec/day1"))
    given = (inner, outer) if inner_first else (outer, inner)

    places = _sources(*given)

    held = ("imported", "tracks", given[0][1], "rec")
    assert places.source_parts("tracks", "outer") == held
    assert places.source_parts("tracks", "inner") == (*held, "day1")


@pytest.mark.parametrize("tracks", [Path("/data/rec"), Path("/data/rec/poses")])
def test_sources_of_two_kinds_share_a_place_named_by_media(tracks: Path) -> None:
    places = _sources(
        ("tracks", "poses", tracks), ("media", "videos", Path("/data/rec"))
    )

    shared = ("imported", "shared", "videos", "rec")
    assert places.source_parts("media", "videos") == shared
    assert places.source_parts("tracks", "poses") == (
        *shared,
        *tracks.relative_to("/data/rec").parts,
    )


def test_a_file_that_two_kinds_name_is_shared() -> None:
    places = _sources()

    places.named(Path("/data/x/a.npy"), "tracks")
    places.named(Path("/data/x/a.npy"), "labels")
    places.named(Path("/data/x/b.npy"), "tracks")
    places.allocate()

    digest = _digest(Path("/data/x"))
    assert places.member(Path("/data/x/a.npy")) == (
        *("imported", "shared", "_files"),
        *(digest, "a.npy"),
    )
    assert places.member(Path("/data/x/b.npy")) == (
        *("imported", "tracks", "_files"),
        *(digest, "b.npy"),
    )


def test_two_folders_with_files_of_one_name_stay_apart() -> None:
    places = _sources()

    for folder in ("/data/x", "/data/y"):
        places.named(Path(folder, "a.csv"), "tracks")
    places.allocate()

    assert places.member(Path("/data/x/a.csv")) != places.member(Path("/data/y/a.csv"))


def test_ids_that_differ_only_by_case_get_a_suffix() -> None:
    places = _sources(
        ("tracks", "Cam", Path("/data/one")), ("tracks", "cam", Path("/data/two"))
    )

    assert places.source_parts("tracks", "Cam") == ("imported", "tracks", "Cam", "one")
    assert places.source_parts("tracks", "cam") == (
        "imported",
        "tracks",
        "cam-2",
        "two",
    )


def test_a_name_that_the_dataset_holds_is_not_taken() -> None:
    digest = _digest(Path("/data/x"))
    places = Places(
        [OutsideSource("tracks", "far", Path("/data/rec"))],
        [
            ("imported", "tracks", "FAR", "old", "a.csv"),
            ("imported", "tracks", "_files", digest, "a.csv"),
        ],
    )

    places.named(Path("/data/x/a.csv"), "tracks")
    places.allocate()

    assert places.source_parts("tracks", "far") == (
        "imported",
        "tracks",
        "far-2",
        "rec",
    )
    assert places.member(Path("/data/x/a.csv")) == (
        *("imported", "tracks", "_files"),
        *(f"{digest}-2", "a.csv"),
    )


# -- on a dataset --------------------------------------------------------------


def _tracks(
    ds: Dataset,
    source_id: str,
    folder: Path | str,
    patterns: Sequence[str] = ("*.csv",),
    *,
    src_format: str = "trex_npz",
    recursive: bool = True,
) -> None:
    ds.add_scan_source(
        TracksScanSource(
            id=source_id,
            path=str(folder),
            patterns=tuple(patterns),
            src_format=src_format,
            recursive=recursive,
        )
    )


def _media(ds: Dataset, source_id: str, folder: Path | str) -> None:
    ds.add_scan_source(MediaScanSource(id=source_id, path=str(folder)))


def _copies(plan: ExportPlan) -> dict[str, str]:
    """Each member that *plan* adds, mapped to the file that it is copied from."""
    assert plan.refusals == ()
    return {
        line.member.removeprefix("dataset/"): line.source
        for line in plan.report.copied_in
    }


def test_two_outside_sources_over_one_folder_copy_each_file_once(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    rec = (tmp_path / "rec").resolve()
    video = _file(rec / "a.mp4", "video")
    table = _file(rec / "poses" / "a.csv")
    _tracks(ds, "poses", rec / "poses")
    _media(ds, "videos", rec)

    assert _copies(plan_export(ds)) == {
        "imported/shared/videos/rec/a.mp4": str(video),
        "imported/shared/videos/rec/poses/a.csv": str(table),
    }


def test_a_tracks_source_declared_before_media_takes_the_media_name(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    rec = (tmp_path / "rec").resolve()
    _ = _file(rec / "a.mp4", "video")
    _ = _file(rec / "a.csv")
    _tracks(ds, "poses", rec)
    _media(ds, "videos", rec)

    assert sorted(_copies(plan_export(ds))) == [
        "imported/shared/videos/rec/a.csv",
        "imported/shared/videos/rec/a.mp4",
    ]


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize("kind", ["media", "tracks"])
def test_a_link_under_the_targets_name_is_one_copy_at_its_place(
    kind: SourceKind, declared: bool, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    name = "a.mp4" if kind == "media" else "a.csv"
    target = _file(tmp_path / "far" / name).resolve()
    root = "media_raw" if kind == "media" else "tracks_raw"
    folder = "raw" if declared else root
    link = ds.base_dir / folder / name
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)
    if declared:
        if kind == "media":
            _media(ds, "raw", "raw")
        else:
            _tracks(ds, "raw", "raw")
    else:
        index = ds.get_root(root) / "index.csv"
        _ = index.write_text(f"abs_path\n{target}\n")

    plan = plan_export(ds)

    assert _copies(plan) == {f"{folder}/{name}": str(target)}
    if not declared:
        [member] = [m for m in plan.members if m.name == f"dataset/{root}/index.csv"]
        assert member.content == f"abs_path\n{folder}/{name}\n".encode()


def test_a_source_folder_that_is_a_link_keeps_its_path(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    table = _file(tmp_path / "far" / "raw" / "a.csv").resolve()
    (ds.base_dir / "raw").symlink_to(table.parent)
    _tracks(ds, "raw", "raw")

    plan = plan_export(ds)

    assert plan.refusals == ()
    names = {member.name for member in plan.members}
    assert "dataset/raw/a.csv" in names
    assert not any(name.startswith("dataset/imported/") for name in names)
    assert [line.source for line in plan.report.copied_in] == [str(table.parent)]


def test_a_companion_is_copied_beside_its_file(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    rec = (tmp_path / "rec").resolve()
    table = _file(rec / "trajectories.csv")
    beside = _file(rec / "attributes.json", "{}")
    times = _file(rec / "videos" / "frametimes.npy", "")
    video = _file(rec / "videos" / "a.mp4", "video")
    _tracks(ds, "poses", rec, ["trajectories.csv"], src_format="idtrackerai_csv")
    _media(ds, "videos", rec / "videos")

    assert _copies(plan_export(ds)) == {
        "imported/shared/videos/rec/trajectories.csv": str(table),
        "imported/shared/videos/rec/attributes.json": str(beside),
        "imported/shared/videos/rec/videos/a.mp4": str(video),
        "imported/shared/videos/rec/videos/frametimes.npy": str(times),
    }


@pytest.mark.parametrize("declared", [True, False])
def test_an_image_store_is_copied_whole(
    declared: bool, make_imgstore: MakeStore, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    rec = (tmp_path / "rec").resolve()
    rec.mkdir()
    store = rec / "session"
    _ = make_imgstore(name=store.name, parent=rec)
    files = sorted(path for path in store.rglob("*") if path.is_file())
    if declared:
        _media(ds, "videos", rec)
        held = "imported/media/videos/rec/session"
    else:
        index = ds.get_root("media_raw") / "index.csv"
        index.parent.mkdir(parents=True, exist_ok=True)
        _ = index.write_text(f"abs_path\n{store}\n")
        held = f"imported/media/_files/{_digest(rec)}/session"

    assert _copies(plan_export(ds)) == {
        f"{held}/{path.relative_to(store).as_posix()}": str(path) for path in files
    }


def test_labels_and_tracks_rows_that_name_one_file_share_it(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    table = _file(tmp_path / "rec" / "a.npy").resolve()
    for root in ("tracks_raw", "labels_raw"):
        index = ds.get_root(root) / "index.csv"
        index.parent.mkdir(parents=True, exist_ok=True)
        _ = index.write_text(f"abs_path\n{table}\n")

    plan = plan_export(ds)

    member = f"imported/shared/_files/{_digest(table.parent)}/a.npy"
    assert _copies(plan) == {member: str(table)}
    for root in ("tracks_raw", "labels_raw"):
        [index_member] = [
            m for m in plan.members if m.name == f"dataset/{root}/index.csv"
        ]
        assert index_member.content == f"abs_path\n{member}\n".encode()


def test_a_labels_source_outside_is_copied(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    table = _file(tmp_path / "rec" / "a.csv").resolve()
    ds.add_scan_source(
        LabelsScanSource(
            id="marks",
            path=str(table.parent),
            patterns=("*.csv",),
            src_format="calms21_npy",
        )
    )

    assert _copies(plan_export(ds)) == {"imported/labels/marks/rec/a.csv": str(table)}


def test_a_variant_below_a_followed_link_has_one_copy(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    far = (tmp_path / "far").resolve()
    variant = _file(far / "run" / "a.mp4", "video")
    folder = ds.get_root("media") / "preprocess"
    folder.parent.mkdir(parents=True, exist_ok=True)
    folder.symlink_to(far)
    index = folder / "index.csv"
    _ = index.write_text(f"abs_path\n{variant}\n")

    plan = plan_export(ds)

    assert plan.refusals == ()
    assert not any(m.name.startswith("dataset/imported/") for m in plan.members)
    [member] = [m for m in plan.members if m.name.endswith("preprocess/index.csv")]
    assert member.content is not None
    cell = member.content.decode().splitlines()[1]
    assert cell.endswith("preprocess/run/a.mp4")
    assert "dataset/media/preprocess/run/a.mp4" in {m.name for m in plan.members}


def test_a_folder_above_two_groups_joins_them() -> None:
    places = _sources(
        ("tracks", "one", Path("/data/far/a")),
        ("tracks", "two", Path("/data/far/b")),
        ("tracks", "all", Path("/data/far")),
    )

    assert places.source_parts("tracks", "one") == (
        *("imported", "tracks", "one", "far"),
        "a",
    )
    assert places.source_parts("tracks", "two") == (
        *("imported", "tracks", "one", "far"),
        "b",
    )
