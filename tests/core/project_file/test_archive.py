"""Writing a project file and unpacking it."""

from __future__ import annotations

import errno
import hashlib
import io
import os
import random
import shutil
import tarfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import BinaryIO, NamedTuple

import pytest

from mosaic.core.manifest import MANIFEST_VERSION
from mosaic.core.project_file import import_dataset, read, write
from mosaic.core.project_file.documents import (
    CONTENTS_DIGEST_HEADER,
    DatasetIdentity,
    ExportRefusedError,
    ImportRefusedError,
    MemberRecord,
    PlannedMember,
    ProjectContents,
    ProjectHeader,
    Report,
)

_PAYLOAD = b"the bytes of one video " * 200
_INDEX = b"group,sequence\nfirst,one\n"


class Case(NamedTuple):
    """A folder of sources, and a folder that a test writes into."""

    source: Path
    output: Path


@pytest.fixture
def case(tmp_path: Path) -> Case:
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    output.mkdir()
    _ = (output / "bystander").write_bytes(b"kept")
    return Case(source, output)


def _listing(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir())


def _header(*, files: int = 0, size: int = 0) -> ProjectHeader:
    return ProjectHeader(
        dataset=DatasetIdentity(name="bees", uuid="0000"),
        mosaic_version="9.9.9",
        manifest_version=MANIFEST_VERSION,
        exported_at="2000-01-01T00:00:00+00:00",
        files=files,
        bytes=size,
    )


def _copied(name: str, source: Path) -> PlannedMember:
    status = source.stat()
    return PlannedMember(
        name=name,
        size=status.st_size,
        source=source,
        source_size=status.st_size,
        source_mtime_ns=status.st_mtime_ns,
    )


def _rewritten(name: str, source: Path, content: bytes) -> PlannedMember:
    status = source.stat()
    return PlannedMember(
        name=name,
        size=len(content),
        source=source,
        source_size=status.st_size,
        source_mtime_ns=status.st_mtime_ns,
        content=content,
    )


def _file(case: Case, name: str, data: bytes, mtime_ns: int | None = None) -> Path:
    path = case.source / name
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(data)
    if mtime_ns is not None:
        os.utime(path, ns=(mtime_ns, mtime_ns))
    return path


def _members(case: Case) -> list[PlannedMember]:
    video = _file(case, "video.mp4", _PAYLOAD, 1_600_000_000_123_456_789)
    index = _file(case, "index.csv", _INDEX, -1_500_000_001)
    return [
        _copied("dataset/media/video.mp4", video),
        _rewritten("dataset/media/index.csv", index, _INDEX + b"second,two\n"),
        PlannedMember(
            name="dataset/imported/.mosaic-project-file",
            size=2,
            source=None,
            content=b"{}",
        ),
    ]


def _write(
    out: Path,
    members: Sequence[PlannedMember],
    records: dict[str, BinaryIO] | None = None,
) -> ProjectHeader:
    size = sum(member.size for member in members)
    return write.write_archive(
        out,
        _header(files=len(members), size=size),
        members,
        records or {},
        Report(notes=("a note",)),
    )


def _project_file(case: Case) -> Path:
    out = case.source / "project.tar"
    _ = _write(out, _members(case))
    return out


def _import(file: Path, out: Path, records_to: Path | None = None) -> None:
    with read.staged_import(file, out, records_to=records_to):
        pass


def _assert_refused(case: Case, file: Path, reason: str) -> ImportRefusedError:
    before = _listing(case.output)
    with pytest.raises(ImportRefusedError) as refused:
        _import(file, case.output / "bees", case.output / "records")
    assert refused.value.reason == reason
    assert _listing(case.output) == before
    return refused.value


def test_a_project_file_round_trips(case: Case) -> None:
    out = case.output / "bees.tar"
    header = _write(
        out, _members(case), {"api/state.json": io.BytesIO(b'{"state": 1}')}
    )

    with read.staged_import(
        out, case.output / "bees", records_to=case.output / "records"
    ) as staged:
        assert (staged.dataset / "media" / "video.mp4").read_bytes() == _PAYLOAD
        assert not (case.output / "bees").exists()

    assert (header.files, header.bytes) == (
        4,
        len(_PAYLOAD) + len(_INDEX) + 11 + 2 + 12,
    )
    assert staged.project == header
    assert staged.report.notes == ("a note",)
    assert staged.records == ("api/state.json",)
    assert (case.output / "records" / "api" / "state.json").read_bytes() == (
        b'{"state": 1}'
    )
    assert (case.output / "bees" / "media" / "index.csv").read_bytes() == (
        _INDEX + b"second,two\n"
    )
    assert _listing(case.output) == ["bees", "bees.tar", "bystander", "records"]


def test_records_are_read_from_their_start_and_left_in_the_file(case: Case) -> None:
    out = case.output / "bees.tar"
    stream = io.BytesIO(b"abc")
    _ = stream.seek(2)
    _ = _write(out, _members(case), {"state": stream})

    with read.staged_import(out, case.output / "bees") as staged:
        pass

    assert staged.records == ("state",)
    assert _listing(case.output) == ["bees", "bees.tar", "bystander"]
    with tarfile.open(out) as tar:
        state = tar.extractfile("records/state")
        assert state is not None
        assert state.read() == b"abc"


def test_times_round_trip_to_the_nanosecond(case: Case) -> None:
    _import(_project_file(case), case.output / "bees")

    media = case.output / "bees" / "media"
    assert (media / "video.mp4").stat().st_mtime_ns == 1_600_000_000_123_456_789
    assert (media / "index.csv").stat().st_mtime_ns == -1_500_000_001


def test_members_have_one_mode_and_no_owner(case: Case) -> None:
    with tarfile.open(_project_file(case)) as tar:
        members = tar.getmembers()

    assert [members[0].name, members[-1].name] == ["PROJECT.json", "CONTENTS.json"]
    assert {(m.mode, m.uid, m.gid, m.uname, m.gname) for m in members} == {
        (0o644, 0, 0, "", "")
    }


# -- truncated and changed files ----------------------------------------------


def _offsets(file: Path, name: str) -> tuple[int, int]:
    with tarfile.open(file) as tar:
        member = tar.getmember(name)
        return member.offset, member.offset_data


@pytest.mark.parametrize("place", ["in_a_header", "in_a_member", "before_contents"])
def test_a_truncated_file_is_refused(case: Case, place: str) -> None:
    file = _project_file(case)
    header, data = _offsets(file, "dataset/media/index.csv")
    cuts = {
        "in_a_header": header + 100,
        "in_a_member": data + 10,
        "before_contents": _offsets(file, "CONTENTS.json")[0],
    }
    os.truncate(file, cuts[place])

    refused = _assert_refused(case, file, "incomplete")

    assert "cut off" in str(refused)


def _flip(file: Path, position: int) -> None:
    data = bytearray(file.read_bytes())
    data[position] = ord("0") if data[position] != ord("0") else ord("1")
    _ = file.write_bytes(data)


def test_a_changed_byte_is_refused_in_a_member(case: Case) -> None:
    file = _project_file(case)
    _flip(file, _offsets(file, "dataset/media/video.mp4")[1] + 7)

    refused = _assert_refused(case, file, "damaged")

    assert refused.paths == ("dataset/media/video.mp4",)


def test_a_changed_byte_is_refused_in_a_digest(case: Case) -> None:
    file = _project_file(case)
    digest = hashlib.sha256(_PAYLOAD).hexdigest().encode()
    _flip(file, file.read_bytes().index(digest) + 3)

    refused = _assert_refused(case, file, "damaged")

    assert refused.paths == ("CONTENTS.json",)


@pytest.mark.parametrize("name", ["video.mp4", "index.csv"])
def test_a_changed_time_is_refused(case: Case, name: str) -> None:
    file = _project_file(case)
    header = _offsets(file, f"dataset/media/{name}")[0]
    _flip(file, file.read_bytes().index(b"mtime=", header) + len(b"mtime=") + 1)

    refused = _assert_refused(case, file, "damaged")

    assert refused.paths == (f"dataset/media/{name}",)


@pytest.mark.parametrize("text", [b"a note", CONTENTS_DIGEST_HEADER.encode()])
def test_a_changed_report_or_its_digest_is_refused(case: Case, text: bytes) -> None:
    file = _project_file(case)
    _flip(file, file.read_bytes().index(text) + 2)

    refused = _assert_refused(case, file, "damaged")

    assert refused.paths == ("CONTENTS.json",)


def test_a_changed_byte_is_refused_in_the_project_document(case: Case) -> None:
    file = _project_file(case)
    _flip(file, file.read_bytes().index(b'"bees"') + 2)

    refused = _assert_refused(case, file, "damaged")

    assert refused.paths == ("PROJECT.json",)


@pytest.mark.parametrize("place", ["appended", "in_the_padding"])
def test_data_after_the_end_of_the_archive_is_refused(case: Case, place: str) -> None:
    file = _project_file(case)
    data = file.read_bytes()
    changed = data + b"x" if place == "appended" else data[:-1] + b"x"
    _ = file.write_bytes(changed)

    refused = _assert_refused(case, file, "incomplete")

    assert "after the end" in str(refused)


def test_zeros_after_the_end_of_the_archive_are_padding(case: Case) -> None:
    file = _project_file(case)
    os.truncate(file, file.stat().st_size + 2 * write.BLOCK_SIZE)

    _import(file, case.output / "bees")

    assert (case.output / "bees" / "media" / "video.mp4").read_bytes() == _PAYLOAD


# -- crafted files -------------------------------------------------------------


def _craft(
    file: Path,
    members: Sequence[tuple[str, bytes]],
    *,
    project: bytes | None = None,
    listed: Sequence[tuple[str, bytes]] | None = None,
    after: Sequence[tuple[str, bytes]] = (),
    extra_info: Callable[[tarfile.TarInfo], None] | None = None,
    contents: Callable[[bytes], bytes] | None = None,
) -> Path:
    """A project file of *members*, which ``CONTENTS.json`` lists as *listed*.

    *contents* rewrites the bytes of ``CONTENTS.json`` before their digest is taken.
    """
    if project is None:
        size = sum(len(data) for _, data in members)
        project = _header(files=len(members), size=size).model_dump_json().encode()
    first = ("PROJECT.json", project)
    records = tuple(
        MemberRecord(
            name=name,
            size=len(data),
            sha256=hashlib.sha256(data).hexdigest(),
            mtime_ns=0,
        )
        for name, data in (first, *(members if listed is None else listed))
    )
    document = ProjectContents(members=records, report=Report())
    last = document.model_dump_json().encode()
    if contents is not None:
        last = contents(last)
    with tarfile.open(file, "w", format=tarfile.PAX_FORMAT) as tar:
        for name, data in (first, *members, ("CONTENTS.json", last), *after):
            info = write.member_info(name, len(data), 0)
            if name == "CONTENTS.json":
                digest = hashlib.sha256(data).hexdigest()
                info.pax_headers = {
                    **info.pax_headers,
                    CONTENTS_DIGEST_HEADER: digest,
                }
            if extra_info is not None and name.startswith("dataset/"):
                extra_info(info)
            tar.addfile(info, io.BytesIO(data))
    return file


_ONE = ("dataset/one", b"1")


@pytest.mark.parametrize(
    "name",
    [
        "dataset/../escaped",
        "dataset/a/../../escaped",
        "/escaped",
        "escaped",
        "dataset",
        "dataset\\..\\escaped",
    ],
)
def test_a_name_that_leaves_the_folder_is_refused(case: Case, name: str) -> None:
    file = _craft(case.source / "bad.tar", [_ONE, (name, b"x")])

    refused = _assert_refused(case, file, "unsafe_member")

    assert refused.paths == (name,)
    assert _listing(case.output.parent) == ["output", "source"]


def test_a_link_is_refused(case: Case) -> None:
    def symlink(info: tarfile.TarInfo) -> None:
        info.type = tarfile.SYMTYPE
        info.linkname = "one"

    file = _craft(case.source / "bad.tar", [("dataset/link", b"")], extra_info=symlink)

    _ = _assert_refused(case, file, "unsafe_member")


@pytest.mark.parametrize("key", ["version", "manifest_version"])
def test_a_newer_version_is_refused(case: Case, key: str) -> None:
    newer = _header().model_copy(
        update={"version": 2}
        if key == "version"
        else {"manifest_version": MANIFEST_VERSION + 1}
    )
    project = newer.model_dump_json()[:-1] + ', "a_newer_key": 1}'
    file = _craft(case.source / "new.tar", [_ONE], project=project.encode())

    refused = _assert_refused(case, file, "newer")

    assert "written by mosaic 9.9.9. Update mosaic" in str(refused)


def test_a_newer_project_document_is_not_judged_further(case: Case) -> None:
    project = (
        b'{"format": "mosaic-project-file", "version": 2,'
        b' "manifest_version": "next", "mosaic_version": ["9"]}'
    )
    file = _craft(case.source / "new.tar", [_ONE], project=project)

    _ = _assert_refused(case, file, "newer")


def _newer_contents(data: bytes) -> bytes:
    """A document of a later version, whose members this one cannot read."""
    changed = data.replace(b'"version":1', b'"version":2')
    return changed.replace(b'"members":[', b'"members":7,"was":[')


@pytest.mark.parametrize("after", [(), (("dataset/two", b"2"),)])
def test_newer_contents_are_not_judged_further(
    case: Case, after: tuple[tuple[str, bytes], ...]
) -> None:
    file = _craft(
        case.source / "new.tar", [_ONE], contents=_newer_contents, after=after
    )

    refused = _assert_refused(case, file, "newer")

    assert "written by mosaic 9.9.9. Update mosaic" in str(refused)


def test_unknown_reason_codes_are_read(case: Case) -> None:
    report = (
        b'"report":{"left_out":[{"path":"a","reason":"left_by_a_new_rule"}],'
        b'"kept_paths":[{"file":"f","field":"g","path":"p",'
        b'"reason":"kept_by_a_new_rule"}]}'
    )

    def with_codes(data: bytes) -> bytes:
        start = data.index(b'"report":')
        return data[:start] + report + b"}"

    file = _craft(case.source / "new.tar", [_ONE], contents=with_codes)

    with read.staged_import(file, case.output / "bees") as staged:
        pass

    assert [item.reason for item in staged.report.left_out] == ["left_by_a_new_rule"]
    assert [item.reason for item in staged.report.kept_paths] == ["kept_by_a_new_rule"]


def _manifest(version: int) -> tuple[str, bytes]:
    text = f"manifest_version: {version}\nname: bees\nuuid: '0000'\n"
    return "dataset/dataset.yaml", text.encode()


def test_a_manifest_newer_than_the_project_document_is_refused(case: Case) -> None:
    file = _craft(case.source / "new.tar", [_manifest(MANIFEST_VERSION + 1)])

    refused = _assert_refused(case, file, "newer")

    assert "Update mosaic" in str(refused)
    with pytest.raises(ImportRefusedError) as imported:
        _ = import_dataset(file, case.output / "bees")
    assert imported.value.reason == "newer"
    assert not (case.output / "bees").exists()


def _rooted(root: str) -> tuple[str, bytes]:
    text = (
        f"manifest_version: {MANIFEST_VERSION}\nname: bees\nuuid: '0000'\n"
        f"roots:\n  features: '{root}'\n"
    )
    return "dataset/dataset.yaml", text.encode()


@pytest.mark.parametrize(
    "root",
    [
        "/elsewhere/features",
        "../features",
        "features/../../features",
        "~/features",
        "..",
    ],
)
def test_a_root_outside_the_new_dataset_is_refused(case: Case, root: str) -> None:
    file = _craft(case.source / "bad.tar", [_rooted(root)])

    refused = _assert_refused(case, file, "root_outside")

    assert refused.paths == (f"features: {root}",)
    assert "`features`" in str(refused) or "features:" in str(refused)


def test_a_root_that_is_an_absolute_path_of_the_new_dataset_is_refused(
    case: Case,
) -> None:
    root = (case.output / "bees" / "features").as_posix()
    file = _craft(case.source / "bad.tar", [_rooted(root)])

    _ = _assert_refused(case, file, "root_outside")


@pytest.mark.parametrize(
    "root", ["../dataset/features", "../dataset", "x/../../dataset/f"]
)
def test_a_root_that_comes_back_by_the_staging_name_is_refused(
    case: Case, root: str
) -> None:
    file = _craft(case.source / "bad.tar", [_rooted(root)])

    with pytest.raises(ImportRefusedError) as refused:
        _ = import_dataset(file, case.output / "bees")

    assert (refused.value.reason, refused.value.paths) == (
        "root_outside",
        (f"features: {root}",),
    )
    assert _listing(case.output) == ["bystander"]


@pytest.mark.parametrize("root", ["features", "a/../features", "..x", ".", ""])
def test_a_root_inside_the_new_dataset_is_imported(case: Case, root: str) -> None:
    file = _craft(case.source / "good.tar", [_rooted(root)])

    _ = import_dataset(file, case.output / "bees")

    assert (case.output / "bees" / "dataset.yaml").is_file()


def test_a_root_that_leaves_through_a_link_is_outside(tmp_path: Path) -> None:
    folder, outside = tmp_path / "dataset", tmp_path / "outside"
    folder.mkdir()
    outside.mkdir()
    (folder / "features").symlink_to(outside)
    (folder / "tracks").symlink_to(folder)

    found = read.roots_outside(
        folder, {"features": "features/run", "tracks": "tracks", "frames": "frames"}
    )

    assert found == ["features: features/run"]


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"not a tar" * 100,
    ],
)
def test_bytes_that_are_no_tar_are_refused(case: Case, data: bytes) -> None:
    file = case.source / "other.tar"
    _ = file.write_bytes(data)

    _ = _assert_refused(case, file, "not_a_project_file")


@pytest.mark.parametrize(
    "project",
    [b"{", b'{"format": "something-else", "version": 1}'],
)
def test_another_format_is_refused(case: Case, project: bytes) -> None:
    file = _craft(case.source / "other.tar", [_ONE], project=project)

    _ = _assert_refused(case, file, "not_a_project_file")


def test_a_first_member_above_the_limit_is_refused(case: Case) -> None:
    padded = _header().model_dump_json().encode() + b" " * (1 << 20)
    file = _craft(case.source / "other.tar", [], project=padded)

    _ = _assert_refused(case, file, "not_a_project_file")


@pytest.mark.parametrize("data", [b"", b"x" * 5000])
def test_an_extra_member_is_refused(case: Case, data: bytes) -> None:
    file = _craft(
        case.source / "extra.tar",
        [_ONE, ("dataset/extra", data)],
        listed=[_ONE],
        project=_header(files=1, size=1).model_dump_json().encode(),
    )

    refused = _assert_refused(case, file, "incomplete")

    assert refused.paths == ("dataset/extra",)


def test_more_bytes_than_the_project_declares_are_refused(case: Case) -> None:
    project = _header(files=2, size=1).model_dump_json().encode()
    file = _craft(
        case.source / "much.tar", [_ONE, ("dataset/two", b"2")], project=project
    )

    refused = _assert_refused(case, file, "incomplete")

    assert refused.paths == ("dataset/two",)


def test_a_missing_member_is_refused(case: Case) -> None:
    file = _craft(
        case.source / "short.tar", [_ONE], listed=[_ONE, ("dataset/two", b"")]
    )

    refused = _assert_refused(case, file, "incomplete")

    assert refused.paths == ("dataset/two",)


@pytest.mark.parametrize("name", ["dataset/one", "records/state", "PROJECT.json"])
def test_a_duplicate_member_is_refused(case: Case, name: str) -> None:
    members = [("dataset/one", b"1"), ("records/state", b"1")]
    file = _craft(
        case.source / "twice.tar",
        [*members, (name, b"2")],
        project=_header(files=3, size=100_000).model_dump_json().encode(),
    )

    before = _listing(case.output)
    with pytest.raises(ImportRefusedError) as refused:
        _import(file, case.output / "bees")

    assert refused.value.reason == "name_collision"
    assert refused.value.paths == (name,)
    assert _listing(case.output) == before


def test_a_name_that_is_a_file_and_a_folder_is_refused(case: Case) -> None:
    file = _craft(case.source / "both.tar", [_ONE, ("dataset/one/two", b"2")])

    refused = _assert_refused(case, file, "name_collision")

    assert refused.paths == ("dataset/one/two",)


def test_folders_that_are_one_folder_here_are_refused(case: Case) -> None:
    probe = case.source / "Probe"
    probe.mkdir()
    if not (case.source / "probe").exists():
        pytest.skip("this file system tells names apart by case")
    file = _craft(
        case.source / "case.tar", [("dataset/A/x", b"1"), ("dataset/a/y", b"2")]
    )

    _ = _assert_refused(case, file, "name_collision")


def test_a_member_after_the_contents_is_refused(case: Case) -> None:
    file = _craft(case.source / "after.tar", [_ONE], after=[("dataset/late", b"")])

    refused = _assert_refused(case, file, "incomplete")

    assert refused.paths == ("dataset/late",)


def test_a_name_that_windows_cannot_hold_is_refused_there(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = _craft(case.source / "win.tar", [("dataset/aux.txt", b"1")])
    monkeypatch.setattr(read, "WINDOWS", True)

    refused = _assert_refused(case, file, "unusable_name")

    assert refused.paths == ("dataset/aux.txt",)


# -- sources that change -------------------------------------------------------


def _on_open(
    monkeypatch: pytest.MonkeyPatch,
    target: Path,
    act: Callable[[BinaryIO], BinaryIO],
) -> None:
    """Pass the open *target* through *act* when the writer opens it."""
    opened = write.open_source

    def open_source(path: Path) -> BinaryIO:
        handle = opened(path)
        return act(handle) if path == target else handle

    monkeypatch.setattr(write, "open_source", open_source)


def _before_first_read(
    monkeypatch: pytest.MonkeyPatch, target: Path, act: Callable[[], None]
) -> None:
    def wrap(handle: BinaryIO) -> BinaryIO:
        read_ = handle.read
        pending = [act]

        def reading(size: int = -1) -> bytes:
            data = read_(size)
            while pending:
                pending.pop()()
            return data

        monkeypatch.setattr(handle, "read", reading)
        return handle

    _on_open(monkeypatch, target, wrap)


def _assert_changed(case: Case, members: list[PlannedMember], source: Path) -> None:
    before = _listing(case.output)
    with pytest.raises(ExportRefusedError) as refused:
        _ = _write(case.output / "bees.tar", members)
    assert refused.value.reason == "changed"
    assert str(refused.value) == f"{source} changed during the export"
    assert _listing(case.output) == before


def _append(path: Path) -> None:
    with path.open("ab") as handle:
        _ = handle.write(b"more")


def _shorten(path: Path) -> None:
    os.truncate(path, 3)


def _touch(path: Path) -> None:
    os.utime(path, ns=(1, 1))


@pytest.mark.parametrize("change", [_append, _shorten, _touch, Path.unlink])
def test_a_file_that_changes_during_its_copy_stops_the_export(
    case: Case,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[Path], None],
) -> None:
    members = _members(case)
    video = case.source / "video.mp4"
    _before_first_read(monkeypatch, video, lambda: change(video))

    _assert_changed(case, members, video)


def test_a_file_that_changes_after_its_copy_stops_the_export(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    members = _members(case)
    video = case.source / "video.mp4"
    last = _file(case, "last", b"last")
    members.append(_copied("dataset/last", last))
    _before_first_read(monkeypatch, last, lambda: _append(video))

    _assert_changed(case, members, video)


def test_an_index_that_changes_before_its_copy_stops_the_export(case: Case) -> None:
    members = _members(case)
    index = case.source / "index.csv"
    _append(index)

    _assert_changed(case, members, index)


def test_an_index_that_changes_after_its_copy_stops_the_export(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    members = _members(case)
    index = case.source / "index.csv"
    last = _file(case, "last", b"last")
    members.append(_copied("dataset/last", last))
    _before_first_read(monkeypatch, last, lambda: _append(index))

    _assert_changed(case, members, index)


class _Shrinking(io.BytesIO):
    """Records that yield fewer bytes than they measured."""

    def read(self, size: int | None = -1, /) -> bytes:
        return b""


def test_records_that_change_during_the_export_stop_it(case: Case) -> None:
    before = _listing(case.output)
    with pytest.raises(ExportRefusedError) as refused:
        _ = _write(
            case.output / "bees.tar", _members(case), {"state": _Shrinking(b"abc")}
        )

    assert refused.value.reason == "changed"
    assert _listing(case.output) == before


# -- interrupts ----------------------------------------------------------------


def _interrupt() -> None:
    raise KeyboardInterrupt


def test_an_interrupted_export_leaves_no_file(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    members = _members(case)
    _before_first_read(monkeypatch, case.source / "video.mp4", _interrupt)
    before = _listing(case.output)

    with pytest.raises(KeyboardInterrupt):
        _ = _write(case.output / "bees.tar", members)

    assert _listing(case.output) == before


def test_an_interrupted_import_leaves_no_file(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = _project_file(case)
    reading = tarfile.ExFileObject.read

    def interrupted(handle: tarfile.ExFileObject, size: int | None = -1) -> bytes:
        data = reading(handle, size)
        if data.startswith(_INDEX):
            raise KeyboardInterrupt
        return data

    monkeypatch.setattr(tarfile.ExFileObject, "read", interrupted)
    before = _listing(case.output)

    with pytest.raises(KeyboardInterrupt):
        _import(file, case.output / "bees", case.output / "records")

    assert _listing(case.output) == before


def test_an_error_after_unpacking_leaves_no_file(case: Case) -> None:
    file = _project_file(case)
    before = _listing(case.output)

    with (
        pytest.raises(RuntimeError, match="no report"),
        read.staged_import(
            file, case.output / "bees", records_to=case.output / "records"
        ),
    ):
        msg = "no report"
        raise RuntimeError(msg)

    assert _listing(case.output) == before


def test_an_interrupt_during_the_last_rename_keeps_the_records(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = case.output / "bees.tar"
    _ = _write(out, _members(case), {"state": io.BytesIO(b"kept")})
    replacing = os.replace
    dataset = case.output / "bees"

    def interrupted(source: Path, target: Path) -> None:
        replacing(source, target)
        if target == dataset:
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", interrupted)

    with pytest.raises(KeyboardInterrupt):
        _import(out, dataset, case.output / "records")

    assert _listing(case.output) == ["bees", "bees.tar", "bystander", "records"]
    assert (case.output / "records" / "state").read_bytes() == b"kept"


def test_an_interrupt_during_the_records_rename_removes_the_records(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = case.output / "bees.tar"
    _ = _write(out, _members(case), {"state": io.BytesIO(b"kept")})
    before = _listing(case.output)
    replacing = os.replace
    records = case.output / "records"

    def interrupted(source: Path, target: Path) -> None:
        replacing(source, target)
        if target == records:
            raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", interrupted)

    with pytest.raises(KeyboardInterrupt):
        _import(out, case.output / "bees", records)

    assert _listing(case.output) == before


def test_records_that_another_made_during_an_import_are_kept(case: Case) -> None:
    file = _project_file(case)
    records = case.output / "records"

    with (
        pytest.raises(ImportRefusedError) as refused,
        read.staged_import(file, case.output / "bees", records_to=records),
    ):
        records.mkdir()
        _ = (records / "mine").write_bytes(b"mine")

    assert refused.value.reason == "out_exists"
    assert (records / "mine").read_bytes() == b"mine"
    assert not (case.output / "bees").exists()


# -- size ----------------------------------------------------------------------


def test_a_large_file_is_never_read_whole(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    large = _file(case, "large", os.urandom(3 * write.BLOCK_SIZE + 5))
    sizes: list[int | None] = []

    def recording(handle: BinaryIO) -> BinaryIO:
        read_ = handle.read

        def reading(size: int = -1) -> bytes:
            sizes.append(size)
            return read_(size)

        monkeypatch.setattr(handle, "read", reading)
        return handle

    _on_open(monkeypatch, large, recording)
    out = case.output / "bees.tar"
    _ = _write(out, [_copied("dataset/large", large)])
    written = list(sizes)

    sizes.clear()
    unpacking = tarfile.ExFileObject.read

    def reading_member(handle: tarfile.ExFileObject, size: int | None = -1) -> bytes:
        sizes.append(size)
        return unpacking(handle, size)

    monkeypatch.setattr(tarfile.ExFileObject, "read", reading_member)
    _import(out, case.output / "bees")

    for recorded in (written, sizes):
        assert recorded
        assert all(
            size is not None and 0 < size <= write.BLOCK_SIZE for size in recorded
        )
    assert written.count(write.BLOCK_SIZE) == 3
    assert (case.output / "bees" / "large").read_bytes() == large.read_bytes()


def test_a_sparse_file_above_8_gib_has_a_valid_header() -> None:
    size = 9 * 1024**3
    header = write.member_info("dataset/sparse", size, 1_000_000_001).tobuf(
        format=tarfile.PAX_FORMAT
    )

    with tarfile.open(fileobj=io.BytesIO(header), mode="r:") as tar:
        member = tar.next()

    assert member is not None
    assert (member.name, member.size) == ("dataset/sparse", size)
    assert member.pax_headers["mtime"] == "1.000000001"


def _full_disk(monkeypatch: pytest.MonkeyPatch, free: int) -> None:
    usage = shutil.disk_usage(".")

    def disk_usage(path: Path) -> object:
        return usage._replace(free=free)

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)


def test_no_space_is_refused_before_writing(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    members = _members(case)

    def open_source(path: Path) -> BinaryIO:
        pytest.fail(f"{path} was opened")

    monkeypatch.setattr(write, "open_source", open_source)
    _full_disk(monkeypatch, 1_000_000)
    before = _listing(case.output)

    with pytest.raises(ExportRefusedError) as refused:
        _ = _write(case.output / "bees.tar", members)

    assert refused.value.reason == "no_space"
    assert "1.1 MB" in str(refused.value)
    assert "1.0 MB" in str(refused.value)
    assert _listing(case.output) == before


def test_no_space_is_refused_before_unpacking(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = _project_file(case)
    _full_disk(monkeypatch, 1_000_000)

    refused = _assert_refused(case, file, "no_space")

    assert "1.0 MB" in str(refused)


# -- targets that exist --------------------------------------------------------


def _assert_out_exists(out: Path, members: list[PlannedMember]) -> None:
    with pytest.raises(ExportRefusedError) as refused:
        _ = _write(out, members)
    assert refused.value.reason == "out_exists"
    assert str(refused.value) == f"{out} exists. Choose another name"


def test_an_existing_out_is_refused(case: Case) -> None:
    out = case.output / "bees.tar"
    _ = out.write_bytes(b"mine")
    members = _members(case)
    before = _listing(case.output)

    _assert_out_exists(out, members)

    assert out.read_bytes() == b"mine"
    assert _listing(case.output) == before


@pytest.mark.parametrize("links", [True, False])
def test_a_file_that_appears_at_out_is_not_overwritten(
    case: Case, monkeypatch: pytest.MonkeyPatch, links: bool
) -> None:
    out = case.output / "bees.tar"
    members = _members(case)

    def take() -> None:
        _ = out.write_bytes(b"mine")

    _before_first_read(monkeypatch, case.source / "video.mp4", take)
    if not links:
        _without_hard_links(monkeypatch)

    _assert_out_exists(out, members)

    assert out.read_bytes() == b"mine"
    assert _listing(case.output) == ["bees.tar", "bystander"]


def _without_hard_links(monkeypatch: pytest.MonkeyPatch) -> None:
    def link(source: Path, target: Path) -> None:
        raise OSError(errno.EPERM, "no hard links here")

    monkeypatch.setattr(os, "link", link)


def test_a_file_system_without_hard_links_gets_the_file(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    _without_hard_links(monkeypatch)
    out = case.output / "bees.tar"

    _ = _write(out, _members(case))

    assert _listing(case.output) == ["bees.tar", "bystander"]
    _import(out, case.output / "bees")


def _failing_replace(
    monkeypatch: pytest.MonkeyPatch, first: Callable[[Path], None]
) -> None:
    """Make ``os.replace`` fail after *first* has had the target."""

    def replace(source: Path, target: Path) -> None:
        first(target)
        raise OSError(errno.EIO, "the move failed")

    monkeypatch.setattr(os, "replace", replace)


def _leave(target: Path) -> None:
    pass


@pytest.mark.parametrize("first", [_leave, Path.unlink], ids=["there", "gone"])
def test_a_failed_move_without_hard_links_leaves_no_file(
    case: Case, monkeypatch: pytest.MonkeyPatch, first: Callable[[Path], None]
) -> None:
    members = _members(case)
    _without_hard_links(monkeypatch)
    _failing_replace(monkeypatch, first)
    before = _listing(case.output)

    with pytest.raises(OSError, match="the move failed"):
        _ = _write(case.output / "bees.tar", members)

    assert _listing(case.output) == before


def test_a_failed_move_leaves_the_empty_file_of_another_program(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = case.output / "bees.tar"
    other = _file(case, "other", b"")
    replacing = os.replace
    members = _members(case)
    _without_hard_links(monkeypatch)
    _failing_replace(monkeypatch, lambda target: replacing(other, target))

    with pytest.raises(OSError, match="the move failed"):
        _ = _write(out, members)

    assert _listing(case.output) == ["bees.tar", "bystander"]


def test_a_link_whose_reply_was_lost_is_a_success(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    linking = os.link

    def link(source: Path, target: Path) -> None:
        linking(source, target)
        raise FileExistsError(errno.EEXIST, "File exists")

    monkeypatch.setattr(os, "link", link)
    out = case.output / "bees.tar"

    _ = _write(out, _members(case))

    assert _listing(case.output) == ["bees.tar", "bystander"]
    _import(out, case.output / "bees")


def test_another_file_at_out_is_not_taken_for_a_lost_reply(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = case.output / "bees.tar"
    linking = os.link

    def link(source: Path, target: Path) -> None:
        # The temporary file has two links, and neither of them is the target.
        linking(source, case.output / "second-name")
        _ = target.write_bytes(b"mine")
        raise FileExistsError(errno.EEXIST, "File exists")

    monkeypatch.setattr(os, "link", link)

    _assert_out_exists(out, _members(case))

    assert out.read_bytes() == b"mine"


@pytest.mark.parametrize("taken", ["bees", "records"])
def test_an_import_refuses_a_target_that_exists(case: Case, taken: str) -> None:
    file = _project_file(case)
    (case.output / taken).mkdir()

    refused = _assert_refused(case, file, "out_exists")

    assert refused.paths == (str(case.output / taken),)


@pytest.mark.parametrize("taken", ["bees", "records"])
@pytest.mark.parametrize("kind", ["file", "folder"])
def test_a_target_that_appears_during_an_import_is_not_overwritten(
    case: Case, taken: str, kind: str
) -> None:
    file = _project_file(case)
    target = case.output / taken

    with (
        pytest.raises(ImportRefusedError) as refused,
        read.staged_import(
            file, case.output / "bees", records_to=case.output / "records"
        ),
    ):
        if kind == "file":
            _ = target.write_bytes(b"mine")
        else:
            target.mkdir()

    assert refused.value.reason == "out_exists"
    assert _listing(case.output) == sorted(["bystander", taken])
    assert target.read_bytes() == b"mine" if kind == "file" else not _listing(target)


@pytest.mark.parametrize("records_to", ["bees", "bees/records", "."])
def test_records_cannot_share_a_folder_with_the_dataset(
    case: Case, records_to: str
) -> None:
    file = _project_file(case)
    before = _listing(case.output)

    with pytest.raises(ValueError, match="records_to"):
        _import(file, case.output / "bees", case.output / records_to)

    assert _listing(case.output) == before


# -- names the writer refuses --------------------------------------------------


@pytest.mark.parametrize(
    "names",
    [
        ["dataset/a\\b"],
        ["dataset/../b"],
        ["elsewhere/b"],
        ["dataset/b", "dataset/b"],
        ["dataset/b", "dataset/b/c"],
        ["dataset/\udcff"],
    ],
)
def test_a_name_that_an_import_would_refuse_is_not_written(
    case: Case, names: list[str]
) -> None:
    source = _file(case, "one", b"1")
    members = [_copied(name, source) for name in names]
    before = _listing(case.output)

    with pytest.raises(ExportRefusedError) as refused:
        _ = _write(case.output / "bees.tar", members)

    assert refused.value.reason == "unusable_name"
    assert refused.value.paths == (names[-1],)
    assert _listing(case.output) == before


@pytest.mark.parametrize("name", ["", "../state", "/state", "a\\b"])
def test_a_records_name_that_an_import_would_refuse_is_not_written(
    case: Case, name: str
) -> None:
    before = _listing(case.output)

    with pytest.raises(ExportRefusedError) as refused:
        _ = _write(case.output / "bees.tar", _members(case), {name: io.BytesIO(b"1")})

    assert refused.value.reason == "unusable_name"
    assert _listing(case.output) == before


def test_a_colon_below_the_top_folder_is_written(case: Case) -> None:
    source = _file(case, "one", b"1")
    out = case.output / "bees.tar"

    _ = _write(out, [_copied("dataset/s:1.csv", source)])
    _import(out, case.output / "bees")

    assert (case.output / "bees" / "s:1.csv").read_bytes() == b"1"


def test_a_name_too_long_for_this_file_system_is_refused(case: Case) -> None:
    name = "dataset/" + "a" * 300
    file = _craft(case.source / "long.tar", [(name, b"1")])

    refused = _assert_refused(case, file, "unusable_name")

    assert refused.paths == (name,)


# -- damaged headers and documents ---------------------------------------------

_PETABYTE = 10**15


def _member_offsets(file: Path, name: str) -> tuple[int, int]:
    """Where the headers of *name* start, and where the last of them is."""
    start, data = _offsets(file, name)
    return start, data - tarfile.BLOCKSIZE


def _replace_header(file: Path, position: int, header: tarfile.TarInfo) -> None:
    content = bytearray(file.read_bytes())
    block = header.tobuf(tarfile.GNU_FORMAT)
    content[position : position + tarfile.BLOCKSIZE] = block
    _ = file.write_bytes(content)


def _extended_header(size: int) -> tarfile.TarInfo:
    header = tarfile.TarInfo("././@PaxHeader")
    header.type = tarfile.XHDTYPE
    header.size = size
    return header


@pytest.mark.parametrize("name", ["CONTENTS.json", "dataset/one"])
def test_a_chain_of_extended_headers_is_refused(case: Case, name: str) -> None:
    file = _craft(case.source / "bad.tar", [_ONE])
    position, _own = _member_offsets(file, name)
    content = file.read_bytes()
    chain = _extended_header(0).tobuf(tarfile.USTAR_FORMAT) * 5000
    _ = file.write_bytes(content[:position] + chain + content[position:])

    _ = _assert_refused(case, file, "damaged")


def test_a_chain_of_extended_headers_at_the_start_is_refused(case: Case) -> None:
    file = case.source / "bad.tar"
    _ = file.write_bytes(_extended_header(0).tobuf(tarfile.USTAR_FORMAT) * 5000)

    _ = _assert_refused(case, file, "damaged")


@pytest.mark.parametrize("name", ["PROJECT.json", "dataset/one"])
def test_an_extended_header_larger_than_the_file_is_refused(
    case: Case, name: str
) -> None:
    file = _craft(case.source / "bad.tar", [_ONE])
    position, _own = _member_offsets(file, name)
    _replace_header(file, position, _extended_header(_PETABYTE))

    _ = _assert_refused(case, file, "damaged")


@pytest.mark.parametrize("size", [7 * 10**9, _PETABYTE])
def test_contents_larger_than_the_file_are_refused(case: Case, size: int) -> None:
    file = _craft(case.source / "bad.tar", [_ONE])
    _start, position = _member_offsets(file, "CONTENTS.json")
    header = tarfile.TarInfo("CONTENTS.json")
    header.size = size
    _replace_header(file, position, header)

    refused = _assert_refused(case, file, "damaged")

    assert refused.paths == ("CONTENTS.json",)


def test_contents_that_end_before_their_data_are_not_read(case: Case) -> None:
    file = _craft(case.source / "bad.tar", [_ONE])
    _start, position = _member_offsets(file, "CONTENTS.json")
    header = tarfile.TarInfo("CONTENTS.json")
    header.size = file.stat().st_size - 1
    _replace_header(file, position, header)

    refused = _assert_refused(case, file, "incomplete")

    assert "ends before its data" in str(refused)


@pytest.mark.parametrize(
    "records",
    [
        {"GNU.sparse.major": "1", "GNU.sparse.minor": "0", "GNU.sparse.realsize": "z"},
        {"GNU.sparse.map": "z"},
        {"GNU.sparse.size": "z"},
        {"GNU.sparse.size": str(_PETABYTE), "GNU.sparse.map": "0,1"},
    ],
    ids=["version_1_0", "version_0_1", "version_0_0", "large"],
)
def test_a_sparse_record_is_refused(case: Case, records: dict[str, str]) -> None:
    def sparse(info: tarfile.TarInfo) -> None:
        info.pax_headers = {**info.pax_headers, **records}

    file = _craft(case.source / "bad.tar", [_ONE], extra_info=sparse)

    _ = _assert_refused(case, file, "damaged")


def test_a_sparse_header_is_refused(case: Case) -> None:
    """One that promises more sparse records than the file has."""
    file = _craft(case.source / "bad.tar", [_ONE])
    position, _own = _member_offsets(file, "dataset/one")
    header = tarfile.TarInfo("dataset/one")
    header.type = tarfile.GNUTYPE_SPARSE
    block = bytearray(header.tobuf(tarfile.GNU_FORMAT))
    block[482] = 1
    _ = file.write_bytes(file.read_bytes()[:position] + _with_checksum(block))

    _ = _assert_refused(case, file, "damaged")


@pytest.mark.parametrize("mtime", ["9" * 5000, "-" + "9" * 5000, "9" * 40])
def test_a_time_out_of_range_is_refused(case: Case, mtime: str) -> None:
    def time(info: tarfile.TarInfo) -> None:
        info.pax_headers = {**info.pax_headers, "mtime": mtime}

    file = _craft(case.source / "bad.tar", [_ONE], extra_info=time)

    refused = _assert_refused(case, file, "damaged")

    assert refused.paths == ("dataset/one",)


_MODELS_INDEX = "dataset/models/train-pose/index.csv"


def _dataset_file(file: Path, index: bytes) -> Path:
    """A project file of a dataset with one models index and a few files."""
    manifest = (
        f"manifest_version: {MANIFEST_VERSION}\nname: bees\nuuid: '0000'\n"
        "roots:\n  models: models\n"
    )
    members = [
        ("dataset/dataset.yaml", manifest.encode()),
        (_MODELS_INDEX, index),
        ("dataset/media/video.mp4", _PAYLOAD),
        ("dataset/notes.txt", b"a note"),
    ]
    return _craft(file, members)


def _assert_import_raises[E: BaseException](
    case: Case, file: Path, error: type[E]
) -> E:
    before = _listing(case.output)
    with pytest.raises(error) as raised:
        _ = import_dataset(file, case.output / "bees")
    assert _listing(case.output) == before
    return raised.value


@pytest.mark.parametrize(
    "index",
    [b'run_id,abs_path\n"unterminated', b"run_id\none\ntwo,three\n", b"a\n\xff\xfe\n"],
    ids=["open_quote", "extra_field", "not_utf8"],
)
def test_a_broken_models_index_is_refused(case: Case, index: bytes) -> None:
    file = _dataset_file(case.source / "bad.tar", index)

    refused = _assert_import_raises(case, file, ImportRefusedError)

    assert (refused.reason, refused.paths) == ("damaged", (_MODELS_INDEX,))


@pytest.mark.parametrize(
    "error",
    [
        PermissionError(errno.EACCES, "denied"),
        OSError(errno.ENOSPC, "full"),
        TypeError("a bug"),
        ValueError("a bug"),
    ],
    ids=["permission", "full_disk", "type", "value"],
)
def test_an_error_of_the_disk_or_the_code_is_not_damage(
    case: Case, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    file = _dataset_file(case.source / "good.tar", b"run_id\n")

    def fail(path: Path) -> object:
        raise error

    monkeypatch.setattr(read, "read_index_frame", fail)

    assert _assert_import_raises(case, file, type(error)) is error


@pytest.mark.parametrize("code", [errno.EACCES, errno.ENOSPC])
def test_an_error_of_the_disk_while_unpacking_is_not_damage(
    case: Case, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    file = _dataset_file(case.source / "good.tar", b"run_id\n")
    error = OSError(code, os.strerror(code))

    def fail(path: Path, *, ns: tuple[int, int]) -> None:
        raise error

    monkeypatch.setattr(os, "utime", fail)

    assert _assert_import_raises(case, file, OSError) is error


def _with_checksum(block: bytearray) -> bytearray:
    """*block*, a ustar header, with the checksum of its other bytes."""
    block[148:156] = b" " * 8
    block[148:156] = b"%06o\0 " % sum(block)
    return block


def _changed(content: bytes, generator: random.Random) -> bytes:
    """*content* truncated, or changed in a header so that it still reads as one."""
    changed = bytearray(content)
    kind = generator.choice(["truncate", "byte", "field", "size", "type"])
    if kind == "truncate":
        return bytes(changed[: generator.randrange(len(changed))])
    if kind == "byte":
        changed[generator.randrange(len(changed))] ^= 1 << generator.randrange(8)
        return bytes(changed)
    block = tarfile.BLOCKSIZE
    headers = [
        position
        for position in range(0, len(changed), block)
        if changed.startswith(b"ustar", position + 257)
    ]
    position = generator.choice(headers)
    header = changed[position : position + block]
    if kind == "field":
        header[generator.randrange(block)] = generator.randrange(256)
    elif kind == "size":
        header[124:136] = b"%011o\0" % generator.randrange(8**11)
    else:
        header[156] = generator.choice(b"01234567xgXLKS")
    changed[position : position + block] = _with_checksum(header)
    return bytes(changed)


def test_truncated_and_changed_files_are_imported_or_refused(case: Case) -> None:
    good = _dataset_file(case.source / "good.tar", b"run_id\none\n").read_bytes()
    file = case.source / "changed.tar"
    generator = random.Random(20)
    before = _listing(case.output)
    refusals = 0
    for _trial in range(80):
        _ = file.write_bytes(_changed(good, generator))
        try:
            _ = import_dataset(file, case.output / "bees")
        except ImportRefusedError:
            refusals += 1
        else:
            shutil.rmtree(case.output / "bees")
        assert _listing(case.output) == before
    assert refusals > 20
