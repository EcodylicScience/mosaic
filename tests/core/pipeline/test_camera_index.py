"""The ``cameras/`` root: one row and one file per camera, for any kind of file."""

from __future__ import annotations

import errno
import hashlib
import os
import threading
import unicodedata
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

import pandas as pd
import pytest
import yaml

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import default_roots, read_manifest
from mosaic.core.pipeline import camera_index as camera_index_module
from mosaic.core.pipeline.camera_index import (
    CameraFile,
    CameraFileRow,
    CameraFilesWrite,
    CameraIndexError,
    CameraKey,
    camera_file_name,
    camera_index,
    camera_index_path,
    camera_row,
    cameras_served,
    read_camera_rows,
    rounded_digest,
    sequences_with_own_rows,
    unmatched_camera_rows,
    write_camera_files,
)
from mosaic.core.pipeline.delete_set import delete_set
from mosaic.core.pipeline.index_commit import IndexBuild
from mosaic.core.pipeline.publish_temp import move_into_place
from mosaic.core.recording import RecordingKey
from mosaic.core.scope import Scope
from tests.helpers import (
    SWEEP_NOW,
    add_feature_run,
    add_raw_track_files,
    add_track_sequences,
    copy_dataset,
    files_under,
    make_dataset,
    move_raw_composition,
    record_consumption,
    tracking_entry,
)

COLUMNS = [
    "abs_path",
    "group",
    "sequence",
    "camera",
    "kind",
    "digest",
    "width",
    "height",
    "provenance",
    "n_points",
    "residual_cm",
    "cm_per_pixel",
    "rig",
    "error_px",
    "file_digest",
]

SOLO_LEFT = CameraKey("", "solo", "left")
SOLO_RIGHT = CameraKey("", "solo", "right")
REC_A = CameraKey("rec", "", "a")
REC_B = CameraKey("rec", "", "b")
REC_C = CameraKey("rec", "", "c")


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    """The divided recording ``rec``, the undivided ``solo`` and the group ``ns``."""
    ds = make_dataset(tmp_path / "ds")
    add_track_sequences(ds, ("rec", "s1"), ("rec", "s2"), ("", "solo"), ("ns", "a"))
    ds.set_continuous_groups(["rec"])
    return ds


def _file(
    key: CameraKey,
    text: str = "content",
    *,
    digest: str = "d1",
    rig: str = "r1",
    n_points: str = "",
) -> CameraFile:
    return CameraFile(
        key=key,
        digest=digest,
        width=640,
        height=480,
        provenance="declared",
        rig=rig,
        text=text,
        n_points=n_points,
    )


def _write(
    ds: Dataset,
    *files: CameraFile,
    replace: bool = True,
    dry_run: bool = False,
) -> CameraFilesWrite:
    return write_camera_files(
        ds, "calibration", files, replace_recordings=replace, dry_run=dry_run
    )


def _root(ds: Dataset) -> Path:
    return ds.get_root("cameras")


def _cells(ds: Dataset) -> list[dict[str, str]]:
    frame = pd.read_csv(camera_index_path(ds), dtype=str, keep_default_na=False)
    return [
        {str(k): str(v) for k, v in row.items()} for row in frame.to_dict("records")
    ]


def _names(directory: Path) -> set[str]:
    """The entries of *directory* that are camera files or temporary files."""
    return {
        entry.name for entry in directory.iterdir() if entry.suffix in (".json", ".tmp")
    }


def _temporaries(ds: Dataset) -> list[str]:
    return [name for name in _names(_root(ds)) if name.endswith(".tmp")]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _text_of(ds: Dataset, key: CameraKey) -> str:
    row = read_camera_rows(ds, "calibration")[key]
    return ds.resolve_path(row.stored_path).read_text("utf-8")


def _assert_files_match_rows(ds: Dataset) -> None:
    for row in read_camera_rows(ds, "calibration").values():
        assert _sha(ds.resolve_path(row.stored_path)) == row.file_digest, row.key


def _add_row(ds: Dataset, key: CameraKey, relative: str, kind: str) -> None:
    """Record a row beside the writer, as another version of the toolkit would."""
    camera_index(camera_index_path(ds)).append(
        [
            CameraFileRow(
                abs_path=Path(relative),
                group=key.group,
                sequence=key.sequence,
                camera=key.camera,
                kind=kind,
                digest="o",
                width="1",
                height="1",
                provenance="declared",
                n_points="",
                residual_cm="",
                cm_per_pixel="",
                rig="",
                error_px="",
                file_digest="o",
            )
        ]
    )


def _on_a_disk_that_ignores_case(directory: Path) -> bool:
    directory.mkdir(parents=True, exist_ok=True)
    probe = directory / "CaseProbe"
    probe.touch()
    try:
        return (directory / "caseprobe").exists()
    finally:
        probe.unlink()


def _refusing_rename(message: str) -> Callable[[Path, Path], object]:
    def rename(temporary: Path, final: Path) -> object:
        raise OSError(errno.EIO, message)

    return rename


def _fail_renames(monkeypatch: pytest.MonkeyPatch, *numbers: int) -> None:
    """Make the publishing renames of *numbers*, counted from 1, fail."""
    count = [0]

    def move(temporary: Path, final: Path) -> None:
        count[0] += 1
        if count[0] in numbers:
            move_into_place(
                temporary, final, rename=_refusing_rename(f"rename {count[0]}")
            )
        else:
            move_into_place(temporary, final)

    monkeypatch.setattr(camera_index_module, "move_into_place", move)


def _report_present_spelling(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Make each target read as listed under *name*, on any disk."""

    def spelled(target: Path) -> str:
        return name

    monkeypatch.setattr(camera_index_module, "present_spelling", spelled)


# --- the root ------------------------------------------------------------------


def test_a_new_dataset_declares_the_cameras_root_before_the_arenas(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")

    keys = list(default_roots)

    assert keys.index("cameras") == keys.index("arenas") - 1
    assert keys.index("feature_definitions") == keys.index("arenas") + 1
    assert _root(ds) == (ds.base_dir / "cameras").resolve()


def test_a_manifest_without_the_cameras_root_reads_with_it(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    path = ds.manifest_path
    document = yaml.safe_load(path.read_text())
    del document["roots"]["cameras"]
    _ = path.write_text(yaml.safe_dump(document))
    before = path.read_bytes()

    manifest = read_manifest(path)

    assert manifest.roots["cameras"] == "cameras"
    assert manifest.manifest_version == document["manifest_version"]
    assert path.read_bytes() == before


# --- the index -----------------------------------------------------------------


def test_the_first_index_has_the_columns_and_keeps_text_cells(
    dataset: Dataset,
) -> None:
    _ = _write(dataset, _file(SOLO_LEFT, n_points="12"), _file(SOLO_RIGHT))

    header = camera_index_path(dataset).read_text().splitlines()[0]
    rows = read_camera_rows(dataset, "calibration")

    assert header.split(",") == COLUMNS
    assert rows[SOLO_LEFT].n_points == "12"
    assert (rows[SOLO_RIGHT].n_points, rows[SOLO_RIGHT].residual_cm) == ("", "")
    assert (rows[SOLO_RIGHT].cm_per_pixel, rows[SOLO_RIGHT].error_px) == ("", "")
    assert (rows[SOLO_LEFT].width, rows[SOLO_LEFT].height) == (640, 480)
    assert rows[SOLO_LEFT].kind == "calibration"
    assert _cells(dataset)[0]["n_points"] == "12"


def test_the_file_digest_is_that_of_the_files_bytes(dataset: Dataset) -> None:
    written = _write(dataset, _file(SOLO_LEFT, "one\ntwo"))

    row = read_camera_rows(dataset, "calibration")[SOLO_LEFT]

    assert written.files[SOLO_LEFT].read_bytes() == b"one\ntwo"
    assert row.file_digest == hashlib.sha256(b"one\ntwo").hexdigest()


def test_a_batch_of_three_keys_gives_three_rows_and_files(dataset: Dataset) -> None:
    written = _write(dataset, _file(SOLO_LEFT), _file(REC_A), _file(REC_B))

    assert set(written.files) == {SOLO_LEFT, REC_A, REC_B}
    assert all(path.is_file() for path in written.files.values())
    assert set(read_camera_rows(dataset, "calibration")) == set(written.files)
    assert (written.replaced, written.removed) == ((), ())


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(CameraKey("", "a.left", ""), id="one-name"),
        pytest.param(CameraKey("", "x", "a/b"), id="path-in-camera"),
        pytest.param(SOLO_LEFT, id="named-twice"),
    ],
)
def test_a_bad_key_in_a_batch_writes_no_row_and_no_file(
    dataset: Dataset, bad: CameraKey
) -> None:
    with pytest.raises(ValueError):
        _ = _write(
            dataset,
            _file(SOLO_LEFT),
            _file(CameraKey("", "a", "left")),
            _file(bad),
        )

    assert not camera_index_path(dataset).exists()
    assert _names(_root(dataset)) == set()


# --- file names ----------------------------------------------------------------


def test_a_file_name_has_the_recording_the_camera_and_the_kind() -> None:
    assert camera_file_name(REC_A, "calibration") == "rec.a.calibration.json"
    assert (
        camera_file_name(CameraKey("ns", "a", ""), "calibration")
        == "ns__a.calibration.json"
    )


DOT_PAIR = (CameraKey("", "a.b", ""), CameraKey("", "a", "b"))
CASE_PAIR = (CameraKey("", "solo", "left"), CameraKey("", "solo", "Left"))
NORMALIZATION_PAIR = (
    CameraKey("", "solo", unicodedata.normalize("NFC", "é")),
    CameraKey("", "solo", unicodedata.normalize("NFD", "é")),
)


@pytest.mark.parametrize(
    ("first", "second", "said"),
    [
        pytest.param(*DOT_PAIR, "without the dot", id="dot"),
        pytest.param(*CASE_PAIR, "one file on macOS and Windows", id="case"),
        pytest.param(
            *NORMALIZATION_PAIR,
            "one file on macOS and Windows",
            id="normalization",
        ),
    ],
)
def test_two_keys_of_one_file_are_refused(
    dataset: Dataset, first: CameraKey, second: CameraKey, said: str
) -> None:
    with pytest.raises(CameraIndexError, match=said):
        _ = _write(dataset, _file(first), _file(second))
    assert _names(_root(dataset)) == set()

    _ = _write(dataset, _file(first), replace=False)
    before = files_under(_root(dataset))
    with pytest.raises(CameraIndexError, match=said):
        _ = _write(dataset, _file(second), replace=False)

    assert files_under(_root(dataset)) == before


def test_a_colliding_name_committed_after_the_checks_is_found_by_the_commit(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = camera_index_module.write_index_file
    first, second = DOT_PAIR

    def another_commits_first[V](
        path: Path, build: Callable[[pd.DataFrame], IndexBuild[V]]
    ) -> V:
        monkeypatch.setattr(camera_index_module, "write_index_file", real)
        _ = _write(dataset, _file(second, "second"))
        return real(path, build)

    monkeypatch.setattr(camera_index_module, "write_index_file", another_commits_first)

    with pytest.raises(CameraIndexError):
        _ = _write(dataset, _file(first, "first"))

    assert set(read_camera_rows(dataset, "calibration")) == {second}
    assert _temporaries(dataset) == []
    assert _text_of(dataset, second) == "second"


# --- lookup --------------------------------------------------------------------


def test_the_lookup_takes_the_entrys_row_then_its_continuous_recordings(
    dataset: Dataset,
) -> None:
    own = CameraKey("rec", "s1", "a")
    _ = _write(dataset, _file(REC_A), _file(own), _file(REC_B), replace=False)
    rows = read_camera_rows(dataset, "calibration")

    def key_of(entry: tuple[str, str], camera: str) -> CameraKey | None:
        row = camera_row(dataset, entry, camera, rows)
        return None if row is None else row.key

    assert key_of(("rec", "s1"), "a") == own
    assert key_of(("rec", "s2"), "a") == REC_A
    assert key_of(("rec", "s1"), "b") == REC_B
    assert key_of(("rec", "s1"), "c") is None


def test_a_camera_never_gets_another_cameras_row(dataset: Dataset) -> None:
    _ = _write(dataset, _file(CameraKey("", "solo", "")), _file(SOLO_RIGHT))
    rows = read_camera_rows(dataset, "calibration")

    assert camera_row(dataset, ("", "solo"), "b", rows) is None
    assert camera_row(dataset, ("", "solo"), "", rows) is not None


def test_a_sequence_less_row_of_a_group_that_is_not_continuous_serves_no_entry(
    dataset: Dataset,
) -> None:
    _ = _write(dataset, _file(CameraKey("ns", "", "a")))
    rows = read_camera_rows(dataset, "calibration")

    assert camera_row(dataset, ("ns", "a"), "a", rows) is None


def test_the_cameras_that_a_key_serves(dataset: Dataset) -> None:
    cameras = {
        ("rec", "s1"): {"a"},
        ("rec", "s2"): {"b"},
        ("", "solo"): {""},
    }

    assert cameras_served(dataset, RecordingKey("rec", "s1"), cameras) == {"a"}
    assert cameras_served(dataset, RecordingKey("", "solo"), cameras) == {""}
    assert cameras_served(dataset, RecordingKey("rec", ""), cameras) == {"a", "b"}
    assert cameras_served(dataset, RecordingKey("ns", ""), cameras) == set()

    dataset.set_continuous_groups([])

    assert cameras_served(dataset, RecordingKey("rec", ""), cameras) == set()


# --- replacing the rows of a recording -----------------------------------------


def test_replacing_a_recording_removes_the_cameras_outside_the_batch(
    dataset: Dataset,
) -> None:
    other_kind = "cameras/rec.b.other.json"
    _ = _write(dataset, _file(REC_A), _file(REC_B), _file(SOLO_LEFT), replace=False)
    _add_row(dataset, REC_B, other_kind, "other")
    _ = (dataset.base_dir / other_kind).write_text("other")
    removed_file = _root(dataset) / camera_file_name(REC_B, "calibration")

    written = _write(dataset, _file(REC_A, "new"), _file(REC_C))

    assert written.removed == (REC_B,)
    assert written.replaced == (REC_A,)
    assert set(read_camera_rows(dataset, "calibration")) == {REC_A, REC_C, SOLO_LEFT}
    assert not removed_file.exists()
    assert (dataset.base_dir / other_kind).read_text() == "other"
    assert [row["kind"] for row in _cells(dataset)].count("other") == 1


def test_without_replacing_the_other_cameras_stay(dataset: Dataset) -> None:
    _ = _write(dataset, _file(REC_A), _file(REC_B))

    written = _write(dataset, _file(REC_C), replace=False)

    assert written.removed == ()
    assert set(read_camera_rows(dataset, "calibration")) == {REC_A, REC_B, REC_C}


def _replace_left_with_lower_case(dataset: Dataset) -> Path:
    upper = CameraKey("", "solo", "Left")
    _ = _write(dataset, _file(upper, "old"))
    _ = _write(dataset, _file(SOLO_LEFT, "new"))
    return _root(dataset) / camera_file_name(upper, "calibration")


def _assert_only_the_lower_case_name(dataset: Dataset) -> None:
    rows = read_camera_rows(dataset, "calibration")
    assert set(rows) == {SOLO_LEFT}
    assert _text_of(dataset, SOLO_LEFT) == "new"
    assert _names(_root(dataset)) == {Path(rows[SOLO_LEFT].stored_path).name}


def test_a_rig_with_left_replaced_by_left_in_lower_case_ends_with_one_file(
    dataset: Dataset,
) -> None:
    _ = _replace_left_with_lower_case(dataset)

    _assert_only_the_lower_case_name(dataset)


def test_on_a_disk_that_ignores_case_the_file_is_respelled(dataset: Dataset) -> None:
    if not _on_a_disk_that_ignores_case(_root(dataset)):
        pytest.skip("the disk distinguishes letter case")

    upper = _replace_left_with_lower_case(dataset)

    assert upper.exists()
    _assert_only_the_lower_case_name(dataset)


@pytest.mark.parametrize("rename_fails", [False, True])
def test_a_file_present_under_another_spelling_is_renamed_first(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch, rename_fails: bool
) -> None:
    upper = CameraKey("", "solo", "Left")
    _ = _write(dataset, _file(upper, "old"))
    old_name = camera_file_name(upper, "calibration")
    new_name = camera_file_name(SOLO_LEFT, "calibration")
    _report_present_spelling(monkeypatch, old_name)
    if rename_fails:
        _fail_renames(monkeypatch, 1)

        with pytest.raises(OSError, match="rename 1"):
            _ = _write(dataset, _file(SOLO_LEFT, "new"))

        assert _names(_root(dataset)) == {new_name}
        assert (_root(dataset) / new_name).read_text() == "old"
    else:
        _ = _write(dataset, _file(SOLO_LEFT, "new"))

        _assert_only_the_lower_case_name(dataset)


def test_a_file_system_that_keeps_the_old_spelling_gives_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _report_present_spelling(monkeypatch, "rec.Left.json")

    def keep(source: Path, target: Path) -> None:
        return None

    monkeypatch.setattr(os, "rename", keep)

    with pytest.raises(CameraIndexError, match="keeps the old spelling"):
        camera_index_module.respell(tmp_path / "rec.left.json")


def test_a_listed_name_has_no_other_spelling(tmp_path: Path) -> None:
    listed = tmp_path / "rec.Left.json"
    _ = listed.write_text("old")
    os.link(listed, tmp_path / "linked.json")

    assert camera_index_module.present_spelling(tmp_path / "linked.json") is None
    assert camera_index_module.present_spelling(listed) is None
    assert camera_index_module.present_spelling(tmp_path / "absent.json") is None


def test_the_present_spelling_is_that_of_the_same_file(tmp_path: Path) -> None:
    if not _on_a_disk_that_ignores_case(tmp_path):
        pytest.skip("the disk distinguishes letter case")
    _ = (tmp_path / "rec.Left.json").write_text("old")

    found = camera_index_module.present_spelling(tmp_path / "rec.left.json")

    assert found == "rec.Left.json"


def test_a_row_of_another_kind_survives_each_write_and_is_not_read(
    dataset: Dataset,
) -> None:
    relative = "cameras/rec.a.other.json"
    _ = _write(dataset, _file(REC_A))
    _add_row(dataset, REC_A, relative, "other")
    _ = (dataset.base_dir / relative).write_text("kept")

    _ = _write(dataset, _file(REC_A, "new"))
    _ = _write(dataset, _file(REC_B))
    _ = _write(dataset, _file(REC_C), replace=False)

    rows = read_camera_rows(dataset, "calibration")
    assert set(rows) == {REC_B, REC_C}
    assert {row.kind for row in rows.values()} == {"calibration"}
    assert [row["kind"] for row in _cells(dataset)].count("other") == 1
    assert (dataset.base_dir / relative).read_text() == "kept"


# --- two writers ---------------------------------------------------------------


@pytest.mark.parametrize("later_renames_first", [True, False])
@pytest.mark.parametrize("same_coordinates", [True, False])
def test_the_file_of_the_later_commit_remains(
    dataset: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    later_renames_first: bool,
    same_coordinates: bool,
) -> None:
    real_write = camera_index_module.write_index_file
    real_lock = camera_index_module.index_lock
    later = (
        _file(SOLO_LEFT, "second")
        if same_coordinates
        else _file(SOLO_LEFT, "second", digest="d2", rig="r2")
    )
    committed = threading.Event()
    released = threading.Event()
    errors: list[BaseException] = []

    def write_later() -> None:
        try:
            _ = _write(dataset, later)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=write_later, name="later")

    def lock_after_release(path: Path) -> AbstractContextManager[None]:
        if threading.current_thread() is thread:
            committed.set()
            assert released.wait(60)
        return real_lock(path)

    def commit_then_later[V](
        path: Path, build: Callable[[pd.DataFrame], IndexBuild[V]]
    ) -> V:
        value = real_write(path, build)
        monkeypatch.setattr(camera_index_module, "write_index_file", real_write)
        if later_renames_first:
            _ = _write(dataset, later)
        else:
            thread.start()
            assert committed.wait(60)
        return value

    monkeypatch.setattr(camera_index_module, "write_index_file", commit_then_later)
    monkeypatch.setattr(camera_index_module, "index_lock", lock_after_release)

    try:
        _ = _write(dataset, _file(SOLO_LEFT, "first"))
    finally:
        released.set()
    if not later_renames_first:
        thread.join(60)

    assert errors == []
    assert _text_of(dataset, SOLO_LEFT) == "second"
    _assert_files_match_rows(dataset)
    assert _temporaries(dataset) == []


@pytest.mark.parametrize("new_key", [SOLO_RIGHT, REC_A], ids=["camera", "recording"])
def test_a_key_replaced_before_its_rename_leaves_no_empty_file(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch, new_key: CameraKey
) -> None:
    dropped = CameraKey(new_key.group, new_key.sequence, "d")
    real_write = camera_index_module.write_index_file

    def commit_then_later[V](
        path: Path, build: Callable[[pd.DataFrame], IndexBuild[V]]
    ) -> V:
        value = real_write(path, build)
        monkeypatch.setattr(camera_index_module, "write_index_file", real_write)
        _ = _write(dataset, _file(new_key, "later"))
        return value

    monkeypatch.setattr(camera_index_module, "write_index_file", commit_then_later)

    _ = _write(dataset, _file(new_key, "first"), _file(dropped, "first"))

    assert _names(_root(dataset)) == {camera_file_name(new_key, "calibration")}
    assert _text_of(dataset, new_key) == "later"


def _publish_without_a_row(ds: Dataset, target: Path) -> None:
    """Publish for :data:`SOLO_LEFT`, for which the index records no file."""
    temporary = target.parent / "staged.tmp"
    _ = temporary.write_text("staged")
    index = camera_index(camera_index_path(ds))
    camera_index_module.publish_camera_file(
        ds, index, SOLO_LEFT, "calibration", target, "digest", temporary
    )
    assert not temporary.exists()


@pytest.mark.parametrize("content", ["kept", ""], ids=["content", "empty-and-named"])
def test_a_file_that_is_not_an_unnamed_empty_one_is_kept(
    dataset: Dataset, content: str
) -> None:
    target = _root(dataset) / camera_file_name(SOLO_LEFT, "calibration")
    _ = target.write_text(content)
    if not content:
        _add_row(dataset, SOLO_LEFT, f"cameras/{target.name}", "other")

    _publish_without_a_row(dataset, target)

    assert target.read_text() == content


def test_a_target_deleted_while_the_lock_was_waited_for_is_passed_over(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = _root(dataset) / camera_file_name(SOLO_LEFT, "calibration")
    real_lock = camera_index_module.index_lock

    @contextmanager
    def lock_then_delete(path: Path) -> Generator[None]:
        with real_lock(path):
            path.unlink()
            yield

    monkeypatch.setattr(camera_index_module, "index_lock", lock_then_delete)

    _publish_without_a_row(dataset, target)

    assert not target.exists()


# --- failures ------------------------------------------------------------------


def _two_cameras_written(dataset: Dataset) -> dict[str, bytes | None]:
    _ = _write(dataset, _file(REC_A, "old a"), _file(REC_B, "old b"))
    return files_under(_root(dataset))


def test_a_failure_while_staging_leaves_rows_and_files(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _two_cameras_written(dataset)
    real = camera_index_module.fill_temporary
    calls: list[Path] = []

    def second_fails(final_path: Path, write_fn: Callable[[Path], object]) -> Path:
        calls.append(final_path)
        if len(calls) == 2:
            raise OSError(errno.ENOSPC, "no space")
        return real(final_path, write_fn)

    monkeypatch.setattr(camera_index_module, "fill_temporary", second_fails)

    with pytest.raises(OSError, match="no space"):
        _ = _write(dataset, _file(REC_A, "new a"), _file(REC_C, "new c"))

    assert files_under(_root(dataset)) == before


def test_a_failed_commit_leaves_rows_and_files(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _two_cameras_written(dataset)

    def refuse[V](path: Path, build: Callable[[pd.DataFrame], IndexBuild[V]]) -> V:
        raise OSError(errno.EIO, "no commit")

    monkeypatch.setattr(camera_index_module, "write_index_file", refuse)

    with pytest.raises(OSError, match="no commit"):
        _ = _write(dataset, _file(REC_A, "new a"), _file(REC_C, "new c"))

    assert files_under(_root(dataset)) == before


@pytest.mark.parametrize("failing", [1, 2])
def test_a_failed_rename_is_completed_by_the_same_write(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch, failing: int
) -> None:
    _ = _two_cameras_written(dataset)
    new = (_file(REC_A, "new a"), _file(REC_B, "new b"))
    _fail_renames(monkeypatch, failing)

    with pytest.raises(OSError, match=f"rename {failing}"):
        _ = _write(dataset, *new)

    rows = read_camera_rows(dataset, "calibration")
    mismatched = [
        key
        for key, row in rows.items()
        if _sha(dataset.resolve_path(row.stored_path)) != row.file_digest
    ]
    assert mismatched == [(REC_A, REC_B)[failing - 1]]
    assert _temporaries(dataset) == []

    _ = _write(dataset, *new)

    _assert_files_match_rows(dataset)


def test_a_failed_rename_leaves_the_rest_of_the_write_to_be_done(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _write(dataset, _file(REC_A, "old a"), _file(REC_B, "old b"), _file(REC_C))
    gone = _root(dataset) / camera_file_name(REC_C, "calibration")
    other = CameraKey("rec", "", "d")
    _fail_renames(monkeypatch, 2)

    with pytest.raises(OSError, match="rename 2"):
        _ = _write(
            dataset,
            _file(REC_A, "new a"),
            _file(REC_B, "new b"),
            _file(other, "new d"),
        )

    assert _text_of(dataset, REC_A) == "new a"
    assert _text_of(dataset, REC_B) == "old b"
    assert _text_of(dataset, other) == "new d"
    assert _temporaries(dataset) == []
    assert not gone.exists()


def test_the_first_error_of_the_renames_and_the_deletions_is_raised(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _write(dataset, _file(REC_A), _file(REC_B))
    _fail_renames(monkeypatch, 1)

    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError(errno.EIO, "no deletion")

    monkeypatch.setattr(camera_index_module, "delete_camera_file", refuse)

    with pytest.raises(OSError, match="rename 1"):
        _ = _write(dataset, _file(REC_A, "new"))


def test_a_failed_deletion_is_raised(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _write(dataset, _file(REC_A), _file(REC_B))

    def refuse(*args: object, **kwargs: object) -> None:
        raise OSError(errno.EIO, "no deletion")

    monkeypatch.setattr(camera_index_module, "delete_camera_file", refuse)

    with pytest.raises(OSError, match="no deletion"):
        _ = _write(dataset, _file(REC_A, "new"))


@pytest.mark.parametrize("rename_fails", [False, True])
def test_a_committed_row_without_a_file_does_not_stop_a_deletion(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch, rename_fails: bool
) -> None:
    _ = _write(dataset, _file(SOLO_LEFT), _file(REC_A), _file(REC_B))
    (_root(dataset) / camera_file_name(SOLO_LEFT, "calibration")).unlink()
    removed = _root(dataset) / camera_file_name(REC_B, "calibration")

    if rename_fails:
        _fail_renames(monkeypatch, 1)
        with pytest.raises(OSError, match="rename 1"):
            _ = _write(dataset, _file(REC_A, "new"))
    else:
        _ = _write(dataset, _file(REC_A, "new"))

    assert not removed.exists()


def test_a_temporary_file_of_a_killed_process_is_not_read(dataset: Dataset) -> None:
    before = _two_cameras_written(dataset)
    left = _root(dataset) / ".rec.a.calibration-p~1.x.y-abcdefgh.tmp"
    _ = left.write_text("half")

    assert set(read_camera_rows(dataset, "calibration")) == {REC_A, REC_B}
    assert dataset.reindex("cameras", dry_run=False) == {}
    assert len(_cells(dataset)) == 2
    assert files_under(_root(dataset)).items() >= before.items()


# --- the deletion --------------------------------------------------------------


def test_a_removed_rows_file_that_another_row_names_is_kept(dataset: Dataset) -> None:
    _ = _write(dataset, _file(REC_A), _file(REC_B))
    shared = _root(dataset) / camera_file_name(REC_B, "calibration")
    _add_row(dataset, SOLO_LEFT, f"cameras/{shared.name}", "other")

    _ = _write(dataset, _file(REC_A))

    assert shared.exists()


def test_a_removed_rows_file_outside_the_root_is_kept(dataset: Dataset) -> None:
    _ = _write(dataset, _file(REC_A))
    outside = dataset.base_dir / "elsewhere.json"
    _ = outside.write_text("kept")
    _add_row(dataset, REC_B, "elsewhere.json", "calibration")

    written = _write(dataset, _file(REC_A))

    assert written.removed == (REC_B,)
    assert outside.read_text() == "kept"
    assert not (dataset.base_dir / "elsewhere.json.lock").exists()


# --- a dry run -----------------------------------------------------------------


def test_a_dry_run_reports_and_writes_nothing(dataset: Dataset) -> None:
    _ = _write(dataset, _file(REC_A, "old"), _file(REC_B))
    before = files_under(dataset.base_dir)

    written = _write(dataset, _file(REC_A, "new"), dry_run=True)

    assert (written.replaced, written.removed) == ((REC_A,), (REC_B,))
    assert written.files[REC_A].name == camera_file_name(REC_A, "calibration")
    assert files_under(dataset.base_dir) == before


def test_a_dry_run_creates_no_directory(dataset: Dataset) -> None:
    _root(dataset).rmdir()
    before = files_under(dataset.base_dir)

    written = _write(dataset, _file(REC_A), dry_run=True)

    assert set(written.files) == {REC_A}
    assert files_under(dataset.base_dir) == before


def test_a_dry_run_refuses_what_a_write_refuses(dataset: Dataset) -> None:
    _ = _write(dataset, _file(DOT_PAIR[0]), replace=False)

    with pytest.raises(CameraIndexError):
        _ = _write(dataset, _file(DOT_PAIR[1]), replace=False, dry_run=True)


# --- portability ---------------------------------------------------------------


def _assert_each_file_resolves(ds: Dataset) -> None:
    rows = read_camera_rows(ds, "calibration")
    assert set(rows) == {REC_A, SOLO_LEFT}
    for row in rows.values():
        assert ds.resolve_path(row.stored_path).is_file()
    _assert_files_match_rows(ds)


def test_the_files_resolve_after_the_dataset_moves(
    dataset: Dataset, tmp_path: Path
) -> None:
    _ = _write(dataset, _file(REC_A), _file(SOLO_LEFT))
    _ = dataset.make_portable()
    _assert_each_file_resolves(dataset)
    assert not any(Path(row["abs_path"]).is_absolute() for row in _cells(dataset))

    _assert_each_file_resolves(copy_dataset(dataset, tmp_path / "copy"))


def test_rewriting_index_paths_reaches_the_cameras_index(dataset: Dataset) -> None:
    _ = _write(dataset, _file(REC_A), _file(SOLO_LEFT))
    path = camera_index_path(dataset)
    _ = path.write_text(path.read_text().replace("cameras/", "/gone/cameras/"))

    _ = dataset.rewrite_index_paths({"/gone": str(dataset.base_dir)})

    _assert_each_file_resolves(dataset)


# --- cleanup -------------------------------------------------------------------


def test_cleanup_keeps_the_rows_and_files_that_exist(dataset: Dataset) -> None:
    solo = ("", "solo")
    add_raw_track_files(dataset, trex=["solo"])
    run_root = add_feature_run(dataset, "demo", "0.1-0123456789", entries=[solo])
    record_consumption(dataset, "demo")
    move_raw_composition(dataset, "tracks_raw", [solo])
    tracker_output = tracking_entry(dataset, sequence="solo", finished_days_ago=90.0)
    _ = _write(dataset, _file(REC_A), _file(SOLO_LEFT))
    before = files_under(_root(dataset))
    cells = _cells(dataset)

    _ = dataset.reconcile(apply=True)
    swept = dataset.sweep_tracking(apply=True, now=SWEEP_NOW)
    assert dataset.reindex(dry_run=False) == {}
    deleted = delete_set(dataset, "tracks_raw", scope=Scope(entries=[solo]), apply=True)

    assert swept.removed == [tracker_output]
    assert deleted.applied
    assert not (run_root / "solo.parquet").exists()
    assert files_under(_root(dataset)).items() >= before.items()
    assert _cells(dataset) == cells
    _assert_each_file_resolves(dataset)


def test_reindex_drops_only_the_rows_whose_file_is_gone(dataset: Dataset) -> None:
    _ = _write(dataset, _file(REC_A), _file(REC_B), _file(SOLO_LEFT))
    (_root(dataset) / camera_file_name(SOLO_LEFT, "calibration")).unlink()
    index = str(camera_index_path(dataset))

    assert dataset.reindex("cameras") == {index: 1}
    assert len(_cells(dataset)) == 3
    assert dataset.reindex("cameras", dry_run=False) == {index: 1}

    assert set(read_camera_rows(dataset, "calibration")) == {REC_A, REC_B}


def test_reconcile_drops_the_row_of_a_missing_file_and_counts_it(
    dataset: Dataset,
) -> None:
    _ = _write(dataset, _file(REC_A), _file(SOLO_LEFT))
    (_root(dataset) / camera_file_name(SOLO_LEFT, "calibration")).unlink()

    report = dataset.reconcile(apply=True)

    assert report.pruned[str(camera_index_path(dataset))] == 1
    assert set(read_camera_rows(dataset, "calibration")) == {REC_A}


# --- reading -------------------------------------------------------------------


def test_an_absent_index_declares_no_row(dataset: Dataset) -> None:
    assert read_camera_rows(dataset, "calibration") == {}


def test_an_unreadable_or_repeated_index_is_refused(dataset: Dataset) -> None:
    _ = _write(dataset, _file(REC_A))
    path = camera_index_path(dataset)
    text = path.read_text()

    _ = path.write_text(text + text.splitlines()[1] + "\n")
    with pytest.raises(CameraIndexError, match="two"):
        _ = read_camera_rows(dataset, "calibration")

    _ = path.write_text(text.replace(",640,", ",wide,"))
    with pytest.raises(CameraIndexError, match="cannot be read"):
        _ = read_camera_rows(dataset, "calibration")


def test_the_rounded_digest_has_twelve_significant_digits() -> None:
    value = 612.5
    base = rounded_digest({"K": [[value, 0.0]]})

    assert rounded_digest({"K": [[value * (1 + 1e-13), -0.0]]}) == base
    assert rounded_digest({"K": [[value * (1 + 1e-9), 0.0]]}) != base
    assert (
        rounded_digest({"b": "x", "a": [612.5]})
        == hashlib.sha256(b'{"a":["6.12500000000e+02"],"b":"x"}').hexdigest()
    )


# --- the indexed cameras -------------------------------------------------------


def test_unmatched_rows_are_those_of_the_kind_asked_for(dataset: Dataset) -> None:
    _ = _write(dataset, _file(REC_A), _file(REC_B), _file(SOLO_LEFT), replace=False)
    _add_row(dataset, REC_C, "cameras/rec.c.other.json", "other")
    cameras: Mapping[tuple[str, str], Sequence[str]] = {("rec", "s1"): ["a"]}

    unmatched = unmatched_camera_rows(dataset, "calibration", cameras)

    assert {
        recording: [row.key for row in rows] for recording, rows in unmatched.items()
    } == {
        RecordingKey("rec", ""): [REC_B],
        RecordingKey("", "solo"): [SOLO_LEFT],
    }


def test_the_sequences_with_rows_of_their_own(dataset: Dataset) -> None:
    _ = _write(
        dataset,
        _file(REC_A),
        _file(CameraKey("rec", "s2", "a")),
        _file(CameraKey("rec", "s1", "a")),
        _file(CameraKey("rec", "s1", "b")),
        _file(CameraKey("ns", "a", "a")),
        replace=False,
    )
    rows = read_camera_rows(dataset, "calibration")

    assert sequences_with_own_rows(dataset, RecordingKey("rec", ""), rows) == (
        "s1",
        "s2",
    )
    assert sequences_with_own_rows(dataset, RecordingKey("ns", ""), rows) == ()
    assert sequences_with_own_rows(dataset, RecordingKey("rec", "s1"), rows) == ()
