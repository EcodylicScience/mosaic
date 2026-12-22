"""Tests for a ``MediaIndexScope`` that lists files in place of a directory.

A file-list scope assigns exactly the files it names, so one folder may hold the
files of several sequences. Its rows replace those of the listed files alone.
"""

from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import MediaDivision
from mosaic.core.pipeline.media_index import MediaIndexScope

from tests.helpers import make_dataset, write_mpeg4_mp4


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path.resolve() / "ds")


def _videos(folder: Path, *names: str) -> tuple[Path, ...]:
    """Write one clip per name under *folder*, each with content of its own."""
    paths = tuple(folder / name for name in names)
    for path in paths:
        write_mpeg4_mp4(path, shade="from-name")
    return paths


def _scope(
    sequence: str,
    *files: Path,
    order: dict[str, int] | None = None,
    camera: str = "",
) -> MediaIndexScope:
    return MediaIndexScope(
        files=files,
        group="",
        sequence=sequence,
        order_by_name=order or {},
        camera=camera,
    )


def _rows(ds: Dataset) -> dict[Path, dict[str, str]]:
    return {
        ds.resolve_path(row["abs_path"]).resolve(): row for row in ds.read_media_index()
    }


def _ordered(ds: Dataset, sequence: str) -> list[Path]:
    rows = [
        (int(float(row["video_order"])), path)
        for path, row in _rows(ds).items()
        if row["sequence"] == sequence
    ]
    return [path for _, path in sorted(rows)]


@pytest.mark.parametrize("spelled", ["neither", "both"])
def test_a_scope_names_a_directory_or_files(tmp_path: Path, spelled: str) -> None:
    directory = tmp_path if spelled == "both" else None
    files = (tmp_path / "a.mp4",) if spelled == "both" else ()

    with pytest.raises(ValueError, match="exactly one of directory and files"):
        _ = MediaIndexScope(directory=directory, files=files, group="", sequence="s")


def test_a_division_scope_names_no_files(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="division"):
        _ = MediaIndexScope(
            files=(tmp_path / "a.mp4",),
            group="",
            sequence="",
            division=MediaDivision(frames=100),
        )


@pytest.mark.usefixtures("requires_ffmpeg")
@pytest.mark.parametrize("inside", [True, False], ids=["inside", "outside"])
def test_two_file_scopes_divide_one_folder(
    dataset: Dataset, tmp_path: Path, inside: bool
) -> None:
    root = dataset.get_root("media_raw") if inside else tmp_path.resolve() / "share"
    folder = root / "flat"
    a1, a2, b1, other = _videos(folder, "a1.mp4", "a2.mp4", "b1.mp4", "other.mp4")
    _ = dataset.write_media_index([_scope("kept", other)])
    before = _rows(dataset)[other]

    _ = dataset.write_media_index(
        [
            _scope("seqA", a1, a2, order={"a2.mp4": 0, "a1.mp4": 1}),
            _scope("seqB", b1),
        ]
    )

    rows = _rows(dataset)
    assert {path: row["sequence"] for path, row in rows.items()} == {
        a1: "seqA",
        a2: "seqA",
        b1: "seqB",
        other: "kept",
    }
    assert len(dataset.read_media_index()) == 4
    assert {row["assignment_source"] for row in rows.values()} == {"assigned"}
    assert _ordered(dataset, "seqA") == [a2, a1]
    assert rows[other] == before
    stored = rows[a1]["abs_path"]
    assert stored == ("media_raw/flat/a1.mp4" if inside else str(a1))


@pytest.mark.usefixtures("requires_ffmpeg")
def test_a_listed_file_is_taken_from_the_sequence_that_named_it(
    dataset: Dataset,
) -> None:
    folder = dataset.get_root("media_raw") / "flat"
    a, b = _videos(folder, "a.mp4", "b.mp4")
    _ = dataset.write_media_index([_scope("old", a, b)])

    _ = dataset.write_media_index([_scope("new", b)])

    assert {p: r["sequence"] for p, r in _rows(dataset).items()} == {a: "old", b: "new"}


@pytest.mark.usefixtures("requires_ffmpeg")
@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("two_scopes", "listed twice"),
        ("directory_scope", "listed twice"),
        ("missing", "does not exist"),
        ("basename", "share the basename"),
        ("folder", "not a media file"),
        ("file_as_directory", "is a file"),
    ],
)
def test_a_refused_scope_probes_and_writes_nothing(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch, case: str, match: str
) -> None:
    folder = dataset.get_root("media_raw") / "flat"
    a, b = _videos(folder, "a.mp4", "b.mp4")
    (nested,) = _videos(folder / "day2", "a.mp4")
    scopes = {
        "two_scopes": [_scope("x", a), _scope("y", a, b)],
        "directory_scope": [
            MediaIndexScope(directory=folder, group="", sequence="x"),
            _scope("y", a),
        ],
        "missing": [_scope("x", a, folder / "gone.mp4")],
        "basename": [_scope("x", a, nested)],
        "folder": [_scope("x", folder)],
        "file_as_directory": [MediaIndexScope(directory=a, group="", sequence="x")],
    }[case]

    def no_probe(*args: object, **kwargs: object) -> None:
        raise AssertionError("probed before refusing")

    monkeypatch.setattr(dataset, "_probe_dir_rows", no_probe)

    with pytest.raises(ValueError, match=match):
        _ = dataset.write_media_index(scopes)
    assert not (dataset.get_root("media_raw") / "index.csv").exists()


@pytest.mark.usefixtures("requires_ffmpeg")
def test_a_listed_file_that_does_not_decode_is_skipped(
    dataset: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = dataset.get_root("media_raw") / "flat"
    (good,) = _videos(folder, "good.mp4")
    broken = folder / "broken.mp4"
    _ = broken.write_bytes(b"not a video")

    _ = dataset.write_media_index([_scope("x", good, broken)])

    assert list(_rows(dataset)) == [good]
    assert f"skip {broken}" in capsys.readouterr().err


@pytest.mark.usefixtures("requires_ffmpeg")
def test_a_listed_file_is_indexed_whatever_its_extension(dataset: Dataset) -> None:
    (clip,) = _videos(dataset.get_root("media_raw") / "flat", "clip.mov")

    _ = dataset.write_media_index([_scope("x", clip)])

    assert list(_rows(dataset)) == [clip]


@pytest.mark.usefixtures("requires_ffmpeg")
def test_two_cameras_of_one_folder(dataset: Dataset) -> None:
    folder = dataset.get_root("media_raw") / "flat"
    left, right = _videos(folder, "left.mp4", "right.mp4")

    _ = dataset.write_media_index(
        [_scope("x", left, camera="L"), _scope("x", right, camera="R")]
    )

    rows = _rows(dataset)
    assert {path: row["camera"] for path, row in rows.items()} == {
        left: "L",
        right: "R",
    }


@pytest.mark.usefixtures("requires_ffmpeg")
def test_a_later_scan_keeps_the_identity_a_file_list_gave(dataset: Dataset) -> None:
    folder = dataset.get_root("media_raw") / "flat"
    a, b = _videos(folder, "a.mp4", "b.mp4")
    _ = dataset.write_media_index([_scope("seqA", a), _scope("seqB", b)])

    _ = dataset.index_media([folder], extensions=(".mp4",))

    assert {p: r["sequence"] for p, r in _rows(dataset).items()} == {
        a: "seqA",
        b: "seqB",
    }


@pytest.mark.usefixtures("requires_ffmpeg")
def test_same_named_files_of_one_sequence_keep_their_own_positions(
    dataset: Dataset,
) -> None:
    root = dataset.get_root("media_raw")
    dir_first, dir_second = _videos(root / "upload", "1.mp4", "2.mp4")
    day1_first, day1_second = _videos(root / "day1", "1.mp4", "2.mp4")
    day2_first, day2_second = _videos(root / "day2", "1.mp4", "2.mp4")

    _ = dataset.write_media_index(
        [
            MediaIndexScope(
                directory=root / "upload",
                group="",
                sequence="x",
                order_by_name={"1.mp4": 4, "2.mp4": 1},
            ),
            _scope("x", day1_first, day1_second, order={"1.mp4": 0, "2.mp4": 5}),
            _scope("x", day2_first, day2_second, order={"1.mp4": 3, "2.mp4": 2}),
        ]
    )

    arranged = [day1_first, dir_second, day2_second, day2_first, dir_first, day1_second]
    assert _ordered(dataset, "x") == arranged

    (appended,) = _videos(root / "day3", "1.mp4")
    _ = dataset.write_media_index([_scope("x", appended, order={"1.mp4": 0})])

    assert _ordered(dataset, "x") == [*arranged, appended]


def _directory_scope(directory: Path, order: dict[str, int]) -> MediaIndexScope:
    return MediaIndexScope(
        directory=directory, group="", sequence="x", order_by_name=order
    )


@pytest.mark.usefixtures("requires_ffmpeg")
def test_a_name_outside_its_scope_orders_the_kept_file_of_that_name(
    dataset: Dataset,
) -> None:
    """A clip restored to a folder of its own takes its place before the kept clip."""
    root = dataset.get_root("media_raw")
    (first,) = _videos(root / "rec", "v0.mp4")
    (second,) = _videos(root / "rec_2", "v1.mp4")
    order = {"v0.mp4": 0, "v1.mp4": 1}
    _ = dataset.write_media_index([_directory_scope(second.parent, order)])

    _ = dataset.write_media_index([_directory_scope(first.parent, order)])

    assert _ordered(dataset, "x") == [first, second]


@pytest.mark.usefixtures("requires_ffmpeg")
def test_a_name_of_two_kept_files_moves_neither(dataset: Dataset) -> None:
    root = dataset.get_root("media_raw")
    (day1,) = _videos(root / "day1", "a.mp4")
    (day2,) = _videos(root / "day2", "a.mp4")
    (added,) = _videos(root / "day3", "b.mp4")
    _ = dataset.write_media_index([_scope("x", day1, order={"a.mp4": 0})])
    _ = dataset.write_media_index([_scope("x", day2, order={"a.mp4": 1})])

    _ = dataset.write_media_index([_scope("x", added, order={"a.mp4": 9, "b.mp4": 0})])

    assert _ordered(dataset, "x") == [day1, day2, added]


@pytest.mark.usefixtures("requires_ffmpeg")
def test_a_linked_file_takes_the_position_of_its_target_name(
    dataset: Dataset, tmp_path: Path
) -> None:
    x, y = _videos(tmp_path.resolve() / "share", "x.mp4", "y.mp4")
    folder = dataset.get_root("media_raw") / "linked"
    folder.mkdir(parents=True)
    (folder / "1.mp4").symlink_to(x)
    (folder / "2.mp4").symlink_to(y)

    _ = dataset.write_media_index([_directory_scope(folder, {"y.mp4": 0, "x.mp4": 1})])

    assert _ordered(dataset, "x") == [y, x]


@pytest.mark.usefixtures("requires_ffmpeg")
@pytest.mark.parametrize("form", ["files", "directory"])
def test_the_name_of_a_file_that_does_not_decode_moves_no_kept_file(
    dataset: Dataset, form: str
) -> None:
    root = dataset.get_root("media_raw")
    first, second = _videos(root / "day1", "1.mp4", "2.mp4")
    _ = dataset.write_media_index(
        [_scope("x", first, second, order={"1.mp4": 0, "2.mp4": 1})]
    )
    broken = root / "day2" / "1.mp4"
    broken.parent.mkdir()
    _ = broken.write_bytes(b"not a video")
    scope = (
        _scope("x", broken, order={"1.mp4": 0})
        if form == "files"
        else _directory_scope(broken.parent, {"1.mp4": 0})
    )

    _ = dataset.write_media_index([scope])

    assert _ordered(dataset, "x") == [first, second]
