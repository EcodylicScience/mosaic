"""The folders ``imported/`` and ``linked/`` that an export adds to a dataset.

A folder of either name that holds the marker file is left alone by a scan and a
removal of a source declared above it. A folder without the marker is a user's own.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Literal

import pytest

from mosaic.core.annotations.projection import COCO_EXPORT_FILENAME
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import (
    AnyScanSource,
    LabelsScanSource,
    MediaScanSource,
    TracksScanSource,
)
from mosaic.core.pipeline.label_series_index import (
    read_label_series,
    write_series_revision,
)
from mosaic.core.pipeline.media_index import MediaIndexScope
from mosaic.core.pipeline.reserved_folders import (
    MARKER_NAME,
    RESERVED_FOLDERS,
    ReservedFolders,
)
from mosaic.core.pipeline.tracks_raw_index import (
    TracksRawIndexScope,
    read_tracks_raw_index,
)
from mosaic.core.project_file import export_dataset, plan_export
from mosaic.core.project_file.documents import ExportRefusedError
from mosaic.core.project_file.places import marker_member
from tests.helpers import make_dataset

VideoWriter = Callable[..., None]
Kind = Literal["media", "tracks", "labels"]
Above = Literal["root", "above"]

_SUFFIX: dict[Kind, str] = {"media": ".mp4", "tracks": ".npy", "labels": ".npy"}


class Files:
    """Writes and scans the raw files of one kind."""

    def __init__(self, ds: Dataset, kind: Kind, write_mp4: VideoWriter) -> None:
        self.ds: Dataset = ds
        self.kind: Kind = kind
        self._write_mp4: VideoWriter = write_mp4

    def write(self, folder: Path, stem: str) -> Path:
        path = folder / f"{stem}{_SUFFIX[self.kind]}"
        if self.kind == "media":
            self._write_mp4(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            _ = path.write_bytes(stem.encode())
        return path

    def declare(
        self, path: Path, *, source_id: str = "s", files: tuple[str, ...] = ()
    ) -> None:
        fields: dict[str, object] = {"id": source_id, "path": str(path)}
        fields["src_format"] = "calms21_npy"
        # A source of listed files takes them whatever a glob says, so it has none.
        fields.update({"files": files} if files else {"patterns": ("*.npy",)})
        match self.kind:
            case "media":
                source = MediaScanSource(id=source_id, path=str(path), files=files)
            case "tracks":
                source = TracksScanSource.model_validate(fields)
            case "labels":
                source = LabelsScanSource.model_validate(fields)
        self.ds.add_scan_source(source)

    def scan(self, *, only: tuple[str, ...] = ()) -> None:
        match self.kind:
            case "media":
                _ = self.ds.scan_media(only=only)
            case "tracks":
                _ = self.ds.scan_tracks(only=only)
            case "labels":
                _ = self.ds.scan_labels(only=only)

    def indexed(self) -> set[str]:
        """The stems of the files that the rows of the raw index name."""
        if self.kind == "media":
            rows = self.ds.read_media_index()
        else:
            index = self.ds.get_root(f"{self.kind}_raw") / "index.csv"
            rows = read_tracks_raw_index(index)
        return {Path(str(row["abs_path"])).stem for row in rows}

    def abs_paths(self) -> list[str]:
        """The path that each row of the raw index records."""
        if self.kind == "media":
            rows = self.ds.read_media_index()
        else:
            index = self.ds.get_root(f"{self.kind}_raw") / "index.csv"
            rows = read_tracks_raw_index(index)
        return sorted(str(row["abs_path"]) for row in rows)

    def remove(self) -> int:
        removal = self.ds.source_removal(self.kind, "s")
        _ = self.ds.remove_scan_source(self.kind, "s", removal=removal)
        return self.ds.drop_claimed_rows(
            self.kind, removal.claim, spared=removal.spared
        )


@pytest.fixture(params=["media", "tracks", "labels"])
def files(
    request: pytest.FixtureRequest, tmp_path: Path, write_cfr_mp4: VideoWriter
) -> Files:
    kind: Kind = request.param
    return Files(make_dataset(tmp_path / "ds"), kind, write_cfr_mp4)


def mark(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    _ = (folder / MARKER_NAME).write_text("{}")


@pytest.mark.parametrize("reserved", RESERVED_FOLDERS)
@pytest.mark.parametrize("above", ["root", "above"])
def test_a_source_above_a_marked_folder_keeps_its_rows_and_adds_none(
    files: Files, above: Above, reserved: str
) -> None:
    base = files.ds.base_dir
    marked = base / reserved
    _ = files.write(base / "own", "own")
    _ = files.write(marked / "a", "kept")
    doomed = files.write(marked / "a", "doomed")
    files.declare(base if above == "root" else base.parent)
    files.scan()
    assert files.indexed() == {"own", "kept", "doomed"}

    mark(marked)
    _ = files.write(marked / "a", "added")
    doomed.unlink()
    files.scan()

    assert files.indexed() == {"own", "kept", "doomed"}
    assert files.remove() == 1
    assert files.indexed() == {"kept", "doomed"}


def test_an_unmarked_folder_is_scanned_and_removed_as_before(files: Files) -> None:
    base = files.ds.base_dir
    files.declare(base)
    _ = files.write(base / "imported", "first")
    files.scan()
    doomed = files.write(base / "linked", "second")
    files.scan()
    assert files.indexed() == {"first", "second"}

    doomed.unlink()
    files.scan()

    assert files.indexed() == {"first"}
    assert files.remove() == 1
    assert files.indexed() == set()


@pytest.mark.parametrize("depth", ["folder", "below"])
def test_a_source_inside_a_marked_folder_is_scanned(files: Files, depth: str) -> None:
    marked = files.ds.base_dir / "imported"
    mark(marked)
    source = marked if depth == "folder" else marked / "kind" / "id"
    _ = files.write(source / "sub", "inside")
    files.declare(source)

    files.scan()

    assert files.indexed() == {"inside"}
    assert files.remove() == 1
    assert files.indexed() == set()


def test_a_listed_file_is_taken_in_a_marked_folder(files: Files) -> None:
    base = files.ds.base_dir
    mark(base / "imported")
    listed = files.write(base / "imported", "listed")
    files.declare(base, files=(listed.relative_to(base).as_posix(),))

    files.scan()

    assert files.indexed() == {"listed"}
    assert files.remove() == 1


@pytest.mark.parametrize("kind", ["tracks", "labels"])
def test_a_source_inside_a_marked_folder_shares_no_file_with_one_above(
    tmp_path: Path, write_cfr_mp4: VideoWriter, kind: Kind
) -> None:
    files = Files(make_dataset(tmp_path / "ds"), kind, write_cfr_mp4)
    base = files.ds.base_dir
    mark(base / "imported")
    _ = files.write(base / "own", "own")
    _ = files.write(base / "imported" / "x", "inside")
    files.declare(base)

    files.declare(base / "imported" / "x", source_id="inner")
    files.scan()

    assert files.indexed() == {"own", "inside"}


def test_a_scan_of_another_source_keeps_a_row_in_a_marked_folder(
    tmp_path: Path, write_cfr_mp4: VideoWriter
) -> None:
    """A source that a scan leaves out covers its folder without the marked one."""
    files = Files(make_dataset(tmp_path / "ds"), "media", write_cfr_mp4)
    base = files.ds.base_dir
    other = tmp_path / "other"
    other.mkdir()
    old = files.write(base / "imported", "clip")
    files.declare(base)
    files.scan()
    mark(base / "imported")
    files.declare(other, source_id="other")

    _ = old.rename(other / old.name)
    files.scan(only=("other",))

    assert len(files.ds.read_media_index()) == 2


def test_a_marked_folder_is_left_to_an_index_of_the_folder_above(
    files: Files,
) -> None:
    """``index_media``, ``index_tracks_raw`` and ``index_labels_raw``."""
    base = files.ds.base_dir

    def index() -> None:
        match files.kind:
            case "media":
                _ = files.ds.index_media([base])
            case "tracks":
                _ = files.ds.index_tracks_raw(
                    [base], patterns=("*.npy",), src_format="calms21_npy"
                )
            case "labels":
                _ = files.ds.index_labels_raw(
                    [base], patterns=("*.npy",), src_format="calms21_npy"
                )

    _ = files.write(base / "own", "own")
    doomed = files.write(base / "imported", "doomed")
    index()
    mark(base / "imported")
    _ = files.write(base / "imported", "added")
    doomed.unlink()

    index()

    assert files.indexed() == {"own", "doomed"}


@pytest.mark.parametrize("kind", ["media", "tracks"])
def test_a_scoped_write_leaves_a_marked_folder(
    tmp_path: Path, write_cfr_mp4: VideoWriter, kind: Kind
) -> None:
    files = Files(make_dataset(tmp_path / "ds"), kind, write_cfr_mp4)
    base = files.ds.base_dir

    def write_scope() -> None:
        if kind == "media":
            scope = MediaIndexScope(directory=base, sequence="s", group="")
            _ = files.ds.write_media_index([scope])
        else:
            raw = TracksRawIndexScope(
                directory=base, group="", sequence="s", src_format="trex_npz"
            )
            _ = files.ds.write_tracks_raw_index([raw], patterns=("*.npy",))

    _ = files.write(base / "own", "own")
    doomed = files.write(base / "imported", "doomed")
    write_scope()
    mark(base / "imported")
    _ = files.write(base / "imported", "added")
    doomed.unlink()

    write_scope()

    assert files.indexed() == {"own", "doomed"}


def test_an_imgstore_in_a_marked_folder_is_left_alone(
    tmp_path: Path, make_imgstore: Callable[..., tuple[Path, object]]
) -> None:
    ds = make_dataset(tmp_path / "ds")
    mark(ds.base_dir / "imported")
    _ = make_imgstore(name="own", parent=ds.base_dir / "raw")
    _ = make_imgstore(name="inside", parent=ds.base_dir / "imported")
    ds.add_scan_source(MediaScanSource(id="s", path=str(ds.base_dir)))

    _ = ds.scan_media()

    assert [Path(str(r["abs_path"])).name for r in ds.read_media_index()] == ["own"]
    claim = ds.source_claim(ds.scan_sources("media")[0])
    assert not claim.claims((ds.base_dir / "imported" / "inside").resolve())


@pytest.mark.parametrize("above", ["root", "above"])
def test_a_series_source_above_a_marked_folder_leaves_its_revisions(
    tmp_path: Path, above: Above
) -> None:
    ds = make_dataset(tmp_path / "ds")
    base = ds.base_dir

    def save(key: str, folder: Path) -> Path:
        """A revision of *key*, written elsewhere and moved below *folder*."""
        other = make_dataset(tmp_path / f"other-{key}")
        _ = write_series_revision(
            other,
            series="keypoints",
            key=key,
            payload=key.encode(),
            exports={COCO_EXPORT_FILENAME: b"{}"},
            origin={},
            n_records=1,
        )
        [payload] = other.base_dir.rglob("annotations.mosaic.json")
        target = folder / key / payload.parent.name
        target.parent.mkdir(parents=True)
        _ = payload.parent.rename(target)
        return target

    def keys() -> set[str]:
        return {str(key) for key in read_label_series(ds, "keypoints")["key"]}

    _ = save("own", base / "own")
    _ = save("kept", base / "imported")
    path = base if above == "root" else base.parent
    ds.add_scan_source(LabelsScanSource(id="s", path=str(path), series="keypoints"))
    mark(base / "imported")
    # The other datasets lie beside this one, and a source above it finds them.
    _ = ds.scan_labels()
    assert "own" in keys()
    assert "kept" not in keys()

    removal = ds.source_removal("labels", "s")

    assert removal.claim.claims((base / "own" / "x").resolve())
    assert not removal.claim.claims((base / "imported" / "x").resolve())


Shape = Literal["media", "series", "files"]


def _pair(shape: Shape, base: Path) -> tuple[AnyScanSource, AnyScanSource]:
    """A source of the dataset folder and one inside its ``imported/``."""
    inner = base / "imported" / "x"
    match shape:
        case "media":
            return (
                MediaScanSource(id="own", path="."),
                MediaScanSource(id="inner", path=str(inner)),
            )
        case "series":
            return (
                LabelsScanSource(id="own", path=".", series="keypoints"),
                LabelsScanSource(id="inner", path=str(inner), series="keypoints"),
            )
        case "files":
            _ = (inner / "a.npy").write_bytes(b"a")
            return (
                TracksScanSource(
                    id="own", path=".", patterns=("*.npy",), src_format="calms21_npy"
                ),
                TracksScanSource(
                    id="inner",
                    path=str(inner),
                    files=("a.npy",),
                    src_format="calms21_npy",
                ),
            )


def _unrelated(shape: Shape, folder: Path) -> AnyScanSource:
    match shape:
        case "media":
            return MediaScanSource(id="far", path=str(folder))
        case "series":
            return LabelsScanSource(id="far", path=str(folder), series="keypoints")
        case "files":
            return TracksScanSource(
                id="far",
                path=str(folder),
                patterns=("*.npy",),
                src_format="calms21_npy",
            )


@pytest.mark.parametrize("inner_first", [False, True])
@pytest.mark.parametrize("shape", ["media", "series", "files"])
def test_a_source_in_a_marked_folder_does_not_overlap_one_above(
    tmp_path: Path, shape: Shape, inner_first: bool
) -> None:
    ds = make_dataset(tmp_path / "ds")
    mark(ds.base_dir / "imported")
    (ds.base_dir / "imported" / "x").mkdir()
    own, inner = _pair(shape, ds.base_dir)
    for source in (inner, own) if inner_first else (own, inner):
        ds.add_scan_source(source)

    ds.add_scan_source(_unrelated(shape, tmp_path / "far"))
    _ = ds.remove_scan_source(inner.kind, "inner")
    ds.add_scan_source(inner)

    assert {source.id for source in ds.scan_sources(inner.kind)} == {
        "own",
        "inner",
        "far",
    }


@pytest.mark.parametrize("shape", ["media", "series", "files"])
def test_a_source_in_an_unmarked_folder_overlaps_one_above(
    tmp_path: Path, shape: Shape
) -> None:
    ds = make_dataset(tmp_path / "ds")
    (ds.base_dir / "imported" / "x").mkdir(parents=True)
    own, inner = _pair(shape, ds.base_dir)
    ds.add_scan_source(own)

    with pytest.raises(ValueError, match="overlap|claim"):
        ds.add_scan_source(inner)


@pytest.mark.parametrize("name", RESERVED_FOLDERS)
@pytest.mark.parametrize("content", ["folder", "file"])
def test_an_export_refuses_a_reserved_name_without_the_marker(
    tmp_path: Path, name: str, content: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    if content == "folder":
        (ds.base_dir / name).mkdir()
    else:
        _ = (ds.base_dir / name).write_text("x")

    [refusal] = plan_export(ds).refusals

    assert refusal.reason == "reserved_folder"
    assert refusal.paths == (name,)
    message = f"`{name}` is a name that an export uses. Rename it and scan again"
    assert refusal.message == message
    with pytest.raises(ExportRefusedError) as raised:
        _ = export_dataset(ds, tmp_path / "out.mosaic")
    assert raised.value.reason == "reserved_folder"
    assert not (tmp_path / "out.mosaic").exists()


def test_an_export_names_the_sources_in_a_reserved_name(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    (ds.base_dir / "imported" / "deep").mkdir(parents=True)
    ds.add_scan_source(
        TracksScanSource(
            id="at", path="imported", patterns=("*.npy",), src_format="calms21_npy"
        )
    )
    ds.add_scan_source(MediaScanSource(id="videos", path="imported/deep"))

    [refusal] = plan_export(ds).refusals

    assert refusal.reason == "reserved_folder"
    assert refusal.paths == ("imported",)
    manifest = ds.manifest_path
    assert refusal.message == (
        "`imported` is a name that an export uses, and sources lie in it. Rename it, "
        "remove each of them with its rows, add it again with its new paths, then "
        "scan:\n"
        f"  mosaic sources remove -m {manifest} --kind media --id videos "
        "--drop-rows\n"
        f"  mosaic sources remove -m {manifest} --kind tracks --id at --drop-rows"
    )


@pytest.mark.parametrize("path", [".", "imported"])
def test_an_export_names_a_source_that_lists_files_in_a_reserved_name(
    path: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    (ds.base_dir / "imported").mkdir()
    _ = (ds.base_dir / "imported" / "a.npy").write_bytes(b"a")
    listed = "imported/a.npy" if path == "." else "a.npy"
    ds.add_scan_source(
        TracksScanSource(
            id="listed", path=path, files=(listed,), src_format="calms21_npy"
        )
    )

    [refusal] = plan_export(ds).refusals

    assert "--kind tracks --id listed --drop-rows" in refusal.message
    assert "add it again with its new paths" in refusal.message


def test_the_rows_of_a_renamed_folder_go_with_their_source(files: Files) -> None:
    base = files.ds.base_dir
    _ = files.write(base / "imported", "kept")
    files.declare(base / "imported")
    files.scan()

    _ = (base / "imported").rename(base / "mine")
    removal = files.ds.source_removal(files.kind, "s")
    _ = files.ds.remove_scan_source(files.kind, "s", removal=removal)
    _ = files.ds.drop_claimed_rows(files.kind, removal.claim, spared=removal.spared)
    files.declare(base / "mine")
    files.scan()

    assert files.abs_paths() == [f"mine/kept{_SUFFIX[files.kind]}"]


def test_a_marked_folder_does_not_refuse_an_export(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    for name in RESERVED_FOLDERS:
        mark(ds.base_dir / name)

    assert plan_export(ds).refusals == ()


def test_a_marker_member_marks_its_folder() -> None:
    member = marker_member("linked")

    assert member.name == f"dataset/linked/{MARKER_NAME}"
    assert member.source is None
    assert member.content == b'{"format": "mosaic-project-file", "version": 1}'
    assert member.size == len(member.content)


def test_a_path_without_a_reserved_name_is_answered_without_file_access(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(_path: Path) -> bool:
        raise AssertionError("the file system was asked")

    monkeypatch.setattr(Path, "is_file", refuse)
    # A source that lies inside a reserved folder, too.
    for base in (tmp_path, tmp_path / "imported" / "media"):
        folders = ReservedFolders(base)
        assert not folders.contains(base / "a" / "importedx" / "b.mp4")
        assert not folders.contains(base)


def test_the_answer_for_a_folder_is_remembered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mark(tmp_path / "imported")
    folders = ReservedFolders(tmp_path)
    assert folders.contains(tmp_path / "imported" / "a")

    def unmarked(_path: Path) -> bool:
        return False

    monkeypatch.setattr(Path, "is_file", unmarked)

    assert folders.contains(tmp_path / "imported" / "b")
