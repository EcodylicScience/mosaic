"""A file that moved from the folder of one source to the folder of another.

A source whose folder is empty or gone is absent, and a scan keeps its rows. A
media scan drops one of those rows when its file is gone and the scan finds the
same content, in the same entry and camera, at a path new to the index. A labels
scan drops nothing and reports the entry that now has two files.
"""

from __future__ import annotations

import functools
import os
import shutil
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset, new_dataset_manifest
from mosaic.core.manifest import (
    LabelsScanSource,
    MediaDivision,
    MediaScanSource,
    ScanSource,
    TracksScanSource,
)
from mosaic.core.media.rearrange import Arrangement, rearrange_media
from mosaic.core.media.store_division import DivisionRefused
from mosaic.core.pipeline.media_index import MediaIndexScope
from mosaic.core.pipeline.scan_claim import ScanClaim
from mosaic.core.pipeline.sequence_index import media_compositions_for
from mosaic.core.scan_findings import ScanFinding
from mosaic.core.pipeline.tracks_raw_index import RawEntryNamedTwice
from tests.helpers import (
    DIVISION_CREATED_UTC,
    frame_times,
    originals_index_path,
    originals_rows,
    video_store_maker,
    write_clocked_store,
    write_h264_mp4,
    write_trex_npz,
)

pytestmark = pytest.mark.usefixtures("requires_ffmpeg")


def moved_dataset(tmp_path: Path) -> Dataset:
    manifest = new_dataset_manifest(name="moved", base_dir=tmp_path / "ds")
    return Dataset(manifest_path=manifest).load()


def folder(tmp_path: Path, name: str) -> Path:
    path = (tmp_path / name).resolve()
    path.mkdir(exist_ok=True)
    return path


def declare(ds: Dataset, *folders: Path, entry_pattern: str | None = None) -> None:
    for path in folders:
        ds.add_scan_source(
            MediaScanSource(id=path.name, path=str(path), entry_pattern=entry_pattern)
        )


def scanned_clip(tmp_path: Path, *, scale: float | None = 0.5) -> tuple[Dataset, Path]:
    """One clip of the source ``old``, scanned and calibrated, beside an empty ``new``."""
    ds = moved_dataset(tmp_path)
    old, new = folder(tmp_path, "old"), folder(tmp_path, "new")
    declare(ds, old, new)
    write_h264_mp4(old / "a.mp4", shade=40)
    _ = ds.scan_media()
    if scale is not None:
        _ = ds.set_media_calibration(scale)
    return ds, old / "a.mp4"


def move(clip: Path, to: str) -> Path:
    target = clip.parent.parent / to / clip.name
    target.parent.mkdir(exist_ok=True)
    _ = shutil.move(clip, target)
    return target


def cells(ds: Dataset, column: str) -> dict[str, str]:
    """The *column* of each media row, by the folder and name of its file."""
    rows = originals_rows(ds)
    return {
        f"{Path(path).parent.name}/{Path(path).name}": value
        for path, value in zip(rows["abs_path"], rows[column], strict=True)
    }


def of(findings: tuple[ScanFinding, ...], problem: str) -> list[ScanFinding]:
    return [finding for finding in findings if finding.problem == problem]


@pytest.mark.parametrize("removed", [False, True], ids=["emptied", "removed"])
def test_the_only_file_of_a_folder_moved(tmp_path: Path, removed: bool) -> None:
    ds, clip = scanned_clip(tmp_path)
    target = move(clip, "new")
    if removed:
        clip.parent.rmdir()

    result = ds.scan_media()

    assert cells(ds, "cm_per_pixel") == {"new/a.mp4": "0.5"}
    assert cells(ds, "video_order") == {"new/a.mp4": "0"}
    (finding,) = of(result.findings, "file_moved")
    assert finding.source == "new"
    assert str(clip) in finding.message and str(target) in finding.message


def test_the_absence_finding_excepts_the_row_of_a_moved_file(tmp_path: Path) -> None:
    ds, clip = scanned_clip(tmp_path)
    _ = move(clip, "new")

    result = ds.scan_media()

    (finding,) = of(result.findings, "path_missing")
    assert (
        "kept until the files return, except the row of a file that a media scan "
        "finds at a new path (`file_moved`)"
    ) in finding.message
    assert "drops the kept ones" in finding.message


def test_a_second_scan_after_a_move_writes_nothing(tmp_path: Path) -> None:
    ds, clip = scanned_clip(tmp_path)
    _ = move(clip, "new")
    _ = ds.scan_media()
    written = originals_index_path(ds).read_bytes()

    result = ds.scan_media()

    assert originals_index_path(ds).read_bytes() == written
    assert of(result.findings, "file_moved") == []


def test_an_assigned_identity_moves_with_the_file(tmp_path: Path) -> None:
    ds, clip = scanned_clip(tmp_path)
    _ = ds.write_media_index(
        [MediaIndexScope(group="", sequence="a", directory=clip.parent)]
    )
    assert cells(ds, "assignment_source") == {"old/a.mp4": "assigned"}
    _ = move(clip, "new")

    _ = ds.scan_media()

    assert cells(ds, "assignment_source") == {"new/a.mp4": "assigned"}


def test_a_reassigning_scan_derives_the_moved_file(tmp_path: Path) -> None:
    ds, clip = scanned_clip(tmp_path)
    _ = ds.write_media_index(
        [MediaIndexScope(group="", sequence="a", directory=clip.parent)]
    )
    _ = move(clip, "new")

    _ = ds.scan_media(reassign=True)

    assert cells(ds, "assignment_source") == {"new/a.mp4": "scan-stem"}
    assert cells(ds, "cm_per_pixel") == {"new/a.mp4": "0.5"}


def test_a_prune_hands_the_scale_of_a_moved_file_over(tmp_path: Path) -> None:
    ds, clip = scanned_clip(tmp_path)
    _ = move(clip, "new")

    result = ds.scan_media(prune_unsourced=True)

    assert cells(ds, "cm_per_pixel") == {"new/a.mp4": "0.5"}
    assert len(of(result.findings, "file_moved")) == 1


def test_a_move_out_of_a_present_source_keeps_the_scale_without_a_finding(
    tmp_path: Path,
) -> None:
    ds, clip = scanned_clip(tmp_path)
    write_h264_mp4(clip.parent / "b.mp4", shade=80)
    _ = ds.scan_media()
    _ = move(clip, "new")

    result = ds.scan_media()

    assert cells(ds, "cm_per_pixel") == {"old/b.mp4": "", "new/a.mp4": "0.5"}
    assert of(result.findings, "file_moved") == []
    written = originals_index_path(ds).read_bytes()
    _ = ds.scan_media()
    assert originals_index_path(ds).read_bytes() == written


@pytest.mark.parametrize(
    "scan",
    [{}, {"reassign": True}, {"prune_unsourced": True}, {"only": ("old",)}],
    ids=["plain", "reassign", "prune", "only"],
)
def test_a_move_within_a_source_keeps_the_scale(
    tmp_path: Path, scan: dict[str, bool | tuple[str]]
) -> None:
    ds, clip = scanned_clip(tmp_path)
    (clip.parent / "sub").mkdir()
    _ = shutil.move(clip, clip.parent / "sub" / "a.mp4")

    only = scan.get("only")
    result = ds.scan_media(
        only=only if isinstance(only, tuple) else (),
        reassign="reassign" in scan,
        prune_unsourced="prune_unsourced" in scan,
    )

    assert cells(ds, "cm_per_pixel") == {"sub/a.mp4": "0.5"}
    assert of(result.findings, "file_moved") == []


def test_a_move_in_a_one_off_pass_keeps_the_scale(tmp_path: Path) -> None:
    ds = moved_dataset(tmp_path)
    loose = folder(tmp_path, "loose")
    write_h264_mp4(loose / "a.mp4", shade=40)
    _ = ds.index_media([loose])
    _ = ds.set_media_calibration(0.5)
    (loose / "sub").mkdir()
    _ = shutil.move(loose / "a.mp4", loose / "sub" / "a.mp4")

    _ = ds.index_media([loose])

    assert cells(ds, "cm_per_pixel") == {"sub/a.mp4": "0.5"}


def test_a_prune_hands_over_the_cells_of_a_row_of_no_source(tmp_path: Path) -> None:
    ds = moved_dataset(tmp_path)
    loose, new = folder(tmp_path, "loose"), folder(tmp_path, "new")
    write_h264_mp4(loose / "a.mp4", shade=40)
    _ = ds.index_media([loose])
    _ = ds.write_media_index([MediaIndexScope(group="", sequence="a", directory=loose)])
    _ = ds.set_media_calibration(0.5)
    declare(ds, new)
    _ = move(loose / "a.mp4", "new")

    result = ds.scan_media(prune_unsourced=True)

    assert cells(ds, "cm_per_pixel") == {"new/a.mp4": "0.5"}
    assert cells(ds, "assignment_source") == {"new/a.mp4": "assigned"}
    assert of(result.findings, "file_moved") == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists every folder")
def test_a_copy_of_a_file_that_is_still_there_keeps_its_row(tmp_path: Path) -> None:
    ds, clip = scanned_clip(tmp_path)
    _ = shutil.copy2(clip, clip.parent.parent / "new" / "a.mp4")
    # Listing is refused and reading is not: the source is absent, its file is not.
    clip.parent.chmod(0o111)
    try:
        result = ds.scan_media()
    finally:
        clip.parent.chmod(0o755)

    assert set(cells(ds, "cm_per_pixel")) == {"old/a.mp4", "new/a.mp4"}
    assert of(result.findings, "file_moved") == []


@pytest.mark.parametrize(
    ("name", "shade"),
    [("a.mp4", 200), ("z.mp4", 40)],
    ids=["other-content", "other-entry"],
)
def test_a_row_without_the_same_content_in_its_entry_stays(
    tmp_path: Path, name: str, shade: int
) -> None:
    ds, clip = scanned_clip(tmp_path)
    write_h264_mp4(clip.parent.parent / "new" / name, shade=shade)
    clip.unlink()

    result = ds.scan_media()

    assert set(cells(ds, "cm_per_pixel")) == {"old/a.mp4", f"new/{name}"}
    assert of(result.findings, "file_moved") == []


def test_a_row_that_no_absent_source_claims_stays(tmp_path: Path) -> None:
    ds = moved_dataset(tmp_path)
    loose, new = folder(tmp_path, "loose"), folder(tmp_path, "new")
    write_h264_mp4(loose / "a.mp4", shade=40)
    _ = ds.index_media([loose])
    declare(ds, new)
    _ = move(loose / "a.mp4", "new")

    result = ds.scan_media()

    assert set(cells(ds, "video_order")) == {"loose/a.mp4", "new/a.mp4"}
    assert of(result.findings, "file_moved") == []


def test_a_copy_takes_the_scale_and_no_order(tmp_path: Path) -> None:
    ds, old, new = clip_sources(tmp_path)
    write_h264_mp4(old / "s_1.mp4", shade=40)
    write_h264_mp4(old / "s_2.mp4", shade=90)
    _ = ds.scan_media()
    _ = ds.set_media_calibration(0.5)
    _ = shutil.copy2(old / "s_1.mp4", new / "s_1.mp4")

    _ = ds.scan_media()

    assert cells(ds, "video_order") == {
        "old/s_1.mp4": "0",
        "old/s_2.mp4": "1",
        "new/s_1.mp4": "2",
    }
    assert cells(ds, "cm_per_pixel")["new/s_1.mp4"] == "0.5"


def test_two_scales_of_one_content_give_a_copy_none(tmp_path: Path) -> None:
    ds = two_old_clips(tmp_path, scales=(0.5, 0.7))
    _ = shutil.copy2(tmp_path / "one" / "a.mp4", tmp_path / "new" / "a.mp4")

    _ = ds.scan_media()

    assert cells(ds, "cm_per_pixel")["new/a.mp4"] == ""


def test_a_moved_file_keeps_its_scale_beside_a_copy_of_another(
    tmp_path: Path,
) -> None:
    ds = two_old_clips(tmp_path, scales=(0.5, 0.7))
    _ = move(tmp_path.resolve() / "one" / "a.mp4", "new")
    write_h264_mp4(tmp_path / "one" / "b.mp4", shade=80)

    result = ds.scan_media()

    assert cells(ds, "cm_per_pixel") == {
        "two/a.mp4": "0.7",
        "one/b.mp4": "",
        "new/a.mp4": "0.5",
    }
    assert of(result.findings, "file_moved") == []


@pytest.mark.parametrize("change", ["entry", "camera", "content"])
def test_a_scale_is_not_taken_from_another_file(tmp_path: Path, change: str) -> None:
    ds = moved_dataset(tmp_path)
    old, new = folder(tmp_path, "old"), folder(tmp_path, "new")
    declare(ds, old, new, entry_pattern=r"(?P<sequence>[^_]+)_(?P<camera>\w+)\.mp4")
    write_h264_mp4(old / "s_top.mp4", shade=40)
    _ = ds.scan_media()
    _ = ds.set_media_calibration(0.5)
    name = {"entry": "t_top.mp4", "camera": "s_side.mp4", "content": "s_top.mp4"}
    if change == "content":
        write_h264_mp4(new / name[change], shade=200)
    else:
        _ = shutil.copy2(old / "s_top.mp4", new / name[change])

    _ = ds.scan_media()

    assert cells(ds, "cm_per_pixel")[f"new/{name[change]}"] == ""


def test_an_assignment_at_a_new_path_takes_the_scale(tmp_path: Path) -> None:
    ds, clip = scanned_clip(tmp_path, scale=None)
    scope = functools.partial(MediaIndexScope, group="", sequence="s")
    _ = ds.write_media_index([scope(directory=clip.parent)])
    _ = ds.set_media_calibration(0.5)
    target = move(clip, "new")
    write_h264_mp4(clip.parent / "b.mp4", shade=80)
    _ = ds.scan_media(only=("new",))

    _ = ds.write_media_index([scope(directory=target.parent)])

    assert cells(ds, "cm_per_pixel")["new/a.mp4"] == "0.5"


def test_a_file_that_the_index_already_has_replaces_no_row(tmp_path: Path) -> None:
    ds, clip = scanned_clip(tmp_path)
    _ = shutil.copy2(clip, clip.parent.parent / "new" / "a.mp4")
    _ = ds.scan_media()
    clip.unlink()

    result = ds.scan_media()

    assert set(cells(ds, "video_order")) == {"old/a.mp4", "new/a.mp4"}
    assert of(result.findings, "file_moved") == []


def two_old_clips(tmp_path: Path, *, scales: tuple[float, float]) -> Dataset:
    """Two sources holding one content under one name, each with its own scale."""
    ds = moved_dataset(tmp_path)
    one, two, new = (folder(tmp_path, name) for name in ("one", "two", "new"))
    declare(ds, one, two, new)
    write_h264_mp4(one / "a.mp4", shade=40)
    _ = shutil.copy2(one / "a.mp4", two / "a.mp4")
    _ = ds.scan_media()
    for path, scale in zip((one, two), scales, strict=True):
        rows = originals_rows(ds)
        rows.loc[rows["abs_path"] == str(path / "a.mp4"), "cm_per_pixel"] = str(scale)
        rows.to_csv(originals_index_path(ds), index=False)
    return ds


@pytest.mark.parametrize(
    ("scales", "left"),
    [
        ((0.5, 0.5), {"two/a.mp4": "0.5", "new/a.mp4": "0.5"}),
        ((0.5, 0.7), {"one/a.mp4": "0.5", "two/a.mp4": "0.7", "new/a.mp4": ""}),
    ],
    ids=["alike", "unlike"],
)
def test_two_old_rows_and_one_new_file(
    tmp_path: Path, scales: tuple[float, float], left: dict[str, str]
) -> None:
    ds = two_old_clips(tmp_path, scales=scales)
    _ = move(tmp_path.resolve() / "one" / "a.mp4", "new")
    (tmp_path / "two" / "a.mp4").unlink()

    _ = ds.scan_media()

    assert cells(ds, "cm_per_pixel") == left


@pytest.mark.parametrize(
    ("scale", "left"),
    [
        (None, {"new/a.mp4": "", "more/a.mp4": ""}),
        (0.5, {"old/a.mp4": "0.5", "new/a.mp4": "0.5", "more/a.mp4": "0.5"}),
    ],
    ids=["nothing-to-hand", "scale-to-hand"],
)
def test_two_new_files_for_one_old_row(
    tmp_path: Path, scale: float | None, left: dict[str, str]
) -> None:
    ds, clip = scanned_clip(tmp_path, scale=scale)
    declare(ds, folder(tmp_path, "more"))
    target = move(clip, "new")
    _ = shutil.copy2(target, tmp_path / "more" / "a.mp4")

    _ = ds.scan_media()

    assert cells(ds, "cm_per_pixel") == left


def test_a_scan_of_the_new_source_drops_the_moved_row(tmp_path: Path) -> None:
    ds, clip = scanned_clip(tmp_path)
    _ = move(clip, "new")

    result = ds.scan_media(only=("new",))

    assert cells(ds, "cm_per_pixel") == {"new/a.mp4": "0.5"}
    assert len(of(result.findings, "file_moved")) == 1


def test_a_scan_of_an_unrelated_source_asks_no_other_and_keeps_the_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, clip = scanned_clip(tmp_path)
    other = folder(tmp_path, "other")
    declare(ds, other)
    write_h264_mp4(other / "b.mp4", shade=80)
    _ = move(clip, "new")
    claimed: list[str] = []
    source_claim = Dataset.source_claim

    def recorded(self: Dataset, source: ScanSource) -> ScanClaim:
        claimed.append(source.id)
        return source_claim(self, source)

    monkeypatch.setattr(Dataset, "source_claim", recorded)

    _ = ds.scan_media(only=("other",))

    assert cells(ds, "cm_per_pixel") == {"old/a.mp4": "0.5", "other/b.mp4": ""}
    assert "old" not in claimed


def test_an_unselected_source_that_cannot_be_checked_keeps_its_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, clip = scanned_clip(tmp_path)
    _ = move(clip, "new")
    source_claim = Dataset.source_claim

    def unreadable(self: Dataset, source: ScanSource) -> ScanClaim:
        if source.id == "old":
            raise OSError(5, "input/output error")
        return source_claim(self, source)

    monkeypatch.setattr(Dataset, "source_claim", unreadable)

    _ = ds.scan_media(only=("new",))

    assert set(cells(ds, "cm_per_pixel")) == {"old/a.mp4", "new/a.mp4"}


def test_a_share_that_was_offline_is_listed_again(tmp_path: Path) -> None:
    ds, clip = scanned_clip(tmp_path)
    _ = shutil.copy2(clip, clip.parent.parent / "new" / "a.mp4")
    away = clip.parent.rename(tmp_path / "unmounted")
    _ = ds.scan_media()
    assert set(cells(ds, "video_order")) == {"new/a.mp4"}
    _ = away.rename(clip.parent)

    _ = ds.scan_media()

    assert cells(ds, "cm_per_pixel") == {"old/a.mp4": "0.5", "new/a.mp4": "0.5"}
    (clip.parent.parent / "new" / "a.mp4").unlink()
    write_h264_mp4(clip.parent.parent / "new" / "b.mp4", shade=80)
    _ = ds.scan_media()
    assert cells(ds, "cm_per_pixel") == {"old/a.mp4": "0.5", "new/b.mp4": ""}


def test_a_moved_video_of_an_entry_pattern(tmp_path: Path) -> None:
    ds = moved_dataset(tmp_path)
    old, new = folder(tmp_path, "old"), folder(tmp_path, "new")
    declare(ds, old, new, entry_pattern=r"(?P<sequence>[^_]+)_(?P<camera>\w+)\.mp4")
    write_h264_mp4(old / "t1_top.mp4", shade=40)
    _ = ds.scan_media()
    _ = ds.set_media_calibration(0.5)
    _ = move(old / "t1_top.mp4", "new")

    _ = ds.scan_media()

    assert cells(ds, "cm_per_pixel") == {"new/t1_top.mp4": "0.5"}
    assert cells(ds, "camera") == {"new/t1_top.mp4": "top"}


CLIPS_OF_AN_ENTRY = r"(?P<sequence>[^_]+)_\d\.mp4"
PRESENT_OR_ABSENT = pytest.mark.parametrize(
    "kept", [False, True], ids=["absent-source", "present-source"]
)


def keep_a_file(source: Path, kept: bool) -> None:
    """Leave a file of another entry in *source*, so that it stays present."""
    if kept:
        write_h264_mp4(source / "k_1.mp4", shade=140)


def orders_of_s(ds: Dataset) -> dict[str, str]:
    """The ``video_order`` of each clip of the entry ``s``."""
    return {
        name: order for name, order in cells(ds, "video_order").items() if "/s_" in name
    }


def clip_sources(tmp_path: Path) -> tuple[Dataset, Path, Path]:
    """The sources ``old`` and ``new``, whose files ``s_<n>.mp4`` form entry ``s``."""
    ds = moved_dataset(tmp_path)
    old, new = folder(tmp_path, "old"), folder(tmp_path, "new")
    declare(ds, old, new, entry_pattern=CLIPS_OF_AN_ENTRY)
    return ds, old, new


def composition(ds: Dataset) -> str:
    return media_compositions_for(ds, [("", "s")])[("", "s")]


def test_the_first_clip_moved_beside_the_second_stays_first(tmp_path: Path) -> None:
    ds, old, new = clip_sources(tmp_path)
    write_h264_mp4(old / "s_1.mp4", shade=40)
    write_h264_mp4(new / "s_2.mp4", shade=90)
    _ = ds.scan_media()
    before = composition(ds)
    _ = move(old / "s_1.mp4", "new")

    _ = ds.scan_media()

    assert cells(ds, "video_order") == {"new/s_1.mp4": "0", "new/s_2.mp4": "1"}
    assert composition(ds) == before


@PRESENT_OR_ABSENT
def test_a_moved_entry_keeps_an_order_unlike_that_of_its_names(
    tmp_path: Path, kept: bool
) -> None:
    ds, old, _new = clip_sources(tmp_path)
    keep_a_file(old, kept)
    write_h264_mp4(old / "s_2.mp4", shade=40)
    _ = ds.scan_media()
    write_h264_mp4(old / "s_1.mp4", shade=90)
    _ = ds.scan_media()
    before = composition(ds)
    for name in ("s_1.mp4", "s_2.mp4"):
        _ = move(old / name, "new")

    _ = ds.scan_media()

    assert orders_of_s(ds) == {"new/s_1.mp4": "1", "new/s_2.mp4": "0"}
    assert composition(ds) == before


@PRESENT_OR_ABSENT
def test_a_moved_entry_keeps_its_arranged_order(tmp_path: Path, kept: bool) -> None:
    ds, old, _new = clip_sources(tmp_path)
    keep_a_file(old, kept)
    write_h264_mp4(old / "s_1.mp4", shade=40)
    write_h264_mp4(old / "s_2.mp4", shade=90)
    _ = ds.scan_media()
    reverse = Arrangement(
        group="", sequence="s", order_by_name={"s_2.mp4": 0, "s_1.mp4": 1}
    )
    assert rearrange_media(ds, [reverse], apply=True).applied
    before = composition(ds)
    for name in ("s_1.mp4", "s_2.mp4"):
        _ = move(old / name, "new")

    _ = ds.scan_media()

    assert orders_of_s(ds) == {"new/s_1.mp4": "1", "new/s_2.mp4": "0"}
    assert composition(ds) == before


def test_clips_that_move_out_of_a_present_and_an_absent_source_keep_their_order(
    tmp_path: Path,
) -> None:
    ds, old, new = clip_sources(tmp_path)
    gone = folder(tmp_path, "gone")
    declare(ds, gone, entry_pattern=CLIPS_OF_AN_ENTRY)
    keep_a_file(old, True)
    write_h264_mp4(old / "s_2.mp4", shade=40)
    write_h264_mp4(gone / "s_3.mp4", shade=60)
    _ = ds.scan_media()
    write_h264_mp4(new / "s_1.mp4", shade=90)
    _ = ds.scan_media()
    _ = ds.set_media_calibration(0.5)
    before = composition(ds)
    _ = move(old / "s_2.mp4", "new")
    _ = move(gone / "s_3.mp4", "new")

    result = ds.scan_media()

    assert orders_of_s(ds) == {
        "new/s_2.mp4": "0",
        "new/s_3.mp4": "1",
        "new/s_1.mp4": "2",
    }
    assert composition(ds) == before
    (finding,) = of(result.findings, "file_moved")
    assert str(gone / "s_3.mp4") in finding.message
    assert str(old / "s_2.mp4") not in finding.message


def recorded_claims(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The id of each source whose full claim is built from here on."""
    claimed: list[str] = []
    source_claim = Dataset.source_claim

    def recorded(self: Dataset, source: ScanSource) -> ScanClaim:
        claimed.append(source.id)
        return source_claim(self, source)

    monkeypatch.setattr(Dataset, "source_claim", recorded)
    return claimed


def test_a_scan_of_the_new_source_alone_hands_over_from_a_present_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, old, _new = clip_sources(tmp_path)
    keep_a_file(old, True)
    write_h264_mp4(old / "s_1.mp4", shade=40)
    write_h264_mp4(old / "s_2.mp4", shade=90)
    _ = ds.scan_media()
    _ = ds.write_media_index(
        [MediaIndexScope(group="", sequence="s", files=(old / "s_1.mp4",))]
    )
    _ = ds.set_media_calibration(0.5)
    before = composition(ds)
    _ = move(old / "s_1.mp4", "new")
    claimed = recorded_claims(monkeypatch)

    result = ds.scan_media(only=("new",))

    assert orders_of_s(ds) == {"new/s_1.mp4": "0", "old/s_2.mp4": "1"}
    assert cells(ds, "assignment_source")["new/s_1.mp4"] == "assigned"
    assert cells(ds, "cm_per_pixel")["new/s_1.mp4"] == "0.5"
    assert composition(ds) == before
    (finding,) = of(result.findings, "file_moved")
    assert str(old / "s_1.mp4") in finding.message
    assert "old" not in claimed
    written = originals_index_path(ds).read_bytes()
    _ = ds.scan_media()
    assert originals_index_path(ds).read_bytes() == written


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists every folder")
def test_a_copy_builds_no_claim_of_a_source_that_is_left_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, clip = scanned_clip(tmp_path)
    _ = shutil.copy2(clip, clip.parent.parent / "new" / "a.mp4")
    claimed = recorded_claims(monkeypatch)
    # Listing is refused and reading is not: the source is absent, its file is not.
    clip.parent.chmod(0o111)
    try:
        _ = ds.scan_media(only=("new",))
    finally:
        clip.parent.chmod(0o755)

    assert set(cells(ds, "video_order")) == {"old/a.mp4", "new/a.mp4"}
    assert "old" not in claimed


def test_a_reassigning_scan_counts_a_moved_clip_as_one_the_entry_had(
    tmp_path: Path,
) -> None:
    ds, old, new = clip_sources(tmp_path)
    write_h264_mp4(old / "s_1.mp4", shade=40)
    write_h264_mp4(new / "s_2.mp4", shade=90)
    _ = ds.scan_media()
    _ = move(old / "s_1.mp4", "new")

    result = ds.scan_media(reassign=True)

    assert not of(result.findings, "identity_kept")


def test_a_reassigning_scan_reports_a_new_clip_behind_moved_ones(
    tmp_path: Path,
) -> None:
    ds, old, new = clip_sources(tmp_path)
    write_h264_mp4(old / "s_1.mp4", shade=40)
    write_h264_mp4(old / "s_2.mp4", shade=90)
    _ = ds.scan_media()
    for name in ("s_1.mp4", "s_2.mp4"):
        _ = move(old / name, "new")
    write_h264_mp4(new / "s_0.mp4", shade=140)

    result = ds.scan_media(reassign=True)

    assert cells(ds, "video_order")["new/s_0.mp4"] == "2"
    (finding,) = of(result.findings, "identity_kept")
    assert str(new / "s_0.mp4") in finding.message
    assert str(new / "s_1.mp4") not in finding.message
    assert str(new / "s_2.mp4") not in finding.message


def moved_store(tmp_path: Path, division: MediaDivision | None) -> Dataset:
    """A dataset whose sources ``old`` and ``new`` divide as *division* says."""
    ds = moved_dataset(tmp_path)
    old, new = folder(tmp_path, "old"), folder(tmp_path, "new")
    for path in (old, new):
        ds.add_scan_source(
            MediaScanSource(id=path.name, path=str(path), division=division)
        )
    if division is None:
        _ = write_clocked_store(old, "A", frame_times(10))
    else:
        make = video_store_maker((10, 10), fps=5.0, created_utc=DIVISION_CREATED_UTC)
        _ = make(name="rec", parent=old)
    _ = ds.scan_media()
    _ = ds.set_media_calibration(0.5)
    ((store),) = list(old.iterdir())
    _ = shutil.move(store, new / store.name)
    return ds


def test_a_moved_store(tmp_path: Path) -> None:
    ds = moved_store(tmp_path, None)
    before = originals_rows(ds)

    _ = ds.scan_media()

    after = originals_rows(ds)
    assert list(after["sequence"]) == list(before["sequence"])
    assert list(after["video_order"]) == list(before["video_order"])
    assert list(after["cm_per_pixel"]) == ["0.5"]
    assert [Path(path).parent.name for path in after["abs_path"]] == ["new"]


def test_a_moved_divided_store_is_refused(tmp_path: Path) -> None:
    ds = moved_store(tmp_path, MediaDivision(frames=10))
    written = originals_index_path(ds).read_bytes()

    with pytest.raises(DivisionRefused, match="is the recording of the stores"):
        _ = ds.scan_media()

    assert originals_index_path(ds).read_bytes() == written


def raw_folders(tmp_path: Path, suffix: str) -> tuple[Path, Path]:
    old, new = folder(tmp_path, "old"), folder(tmp_path, "new")
    _ = (old / f"a{suffix}").write_bytes(b"\x00")
    return old, new


def labels_dataset(tmp_path: Path) -> tuple[Dataset, Path, Path]:
    """The scanned labels sources ``old``, holding ``a.csv``, and ``new``."""
    ds = moved_dataset(tmp_path)
    old, new = raw_folders(tmp_path, ".csv")
    for path in (old, new):
        ds.add_scan_source(
            LabelsScanSource(
                id=path.name,
                path=str(path),
                patterns=("*.csv",),
                src_format="boris_aggregated_csv",
            )
        )
    _ = ds.scan_labels()
    return ds, old, new


def test_a_file_of_a_present_source_that_is_not_scanned_is_not_reported(
    tmp_path: Path,
) -> None:
    ds, old, new = labels_dataset(tmp_path)
    _ = shutil.copy2(old / "a.csv", new / "a.csv")

    result = ds.scan_labels(only=("new",))

    assert of(result.findings, "entry_also_kept") == []


def test_a_moved_labels_file_is_reported_and_keeps_both_rows(tmp_path: Path) -> None:
    ds, old, _new = labels_dataset(tmp_path)
    target = move(old / "a.csv", "new")

    result = ds.scan_labels()

    (finding,) = of(result.findings, "entry_also_kept")
    assert finding.source == "new"
    assert str(old / "a.csv") in finding.message
    assert str(target) in finding.message
    assert "mosaic scan --kind labels --prune-unsourced" in finding.message
    # Only a media scan drops a moved row, so no other kind excepts one.
    (absent,) = of(result.findings, "path_missing")
    assert "drops them" in absent.message and "file_moved" not in absent.message
    assert of(ds.scan_labels().findings, "entry_also_kept") == []


def test_a_moved_tracks_file_is_refused(tmp_path: Path) -> None:
    ds = moved_dataset(tmp_path)
    old, new = raw_folders(tmp_path, ".npy")
    for path in (old, new):
        ds.add_scan_source(
            TracksScanSource(
                id=path.name,
                path=str(path),
                patterns=("*.npy",),
                src_format="calms21_npy",
            )
        )
    _ = ds.scan_tracks()
    _ = move(old / "a.npy", "new")

    with pytest.raises(RawEntryNamedTwice):
        _ = ds.scan_tracks()


def trex_sources(tmp_path: Path) -> tuple[Dataset, Path, Path]:
    """The scanned TRex sources ``old``, holding two files of entry ``a``, and ``new``."""
    ds = moved_dataset(tmp_path)
    old, new = folder(tmp_path, "old"), folder(tmp_path, "new")
    for name in ("a_fish0.npz", "a_fish1.npz"):
        write_trex_npz(old / name)
    for path in (old, new):
        ds.add_scan_source(
            TracksScanSource(
                id=path.name,
                path=str(path),
                patterns=("*.npz",),
                src_format="trex_npz",
            )
        )
    _ = ds.scan_tracks()
    return ds, old, new


def tracks_files(ds: Dataset) -> list[str]:
    paths = (Path(str(row["abs_path"])) for row in ds.read_tracks_raw_index())
    return sorted(f"{path.parent.name}/{path.name}" for path in paths)


def test_moved_files_of_a_merging_tracks_format_are_reported(tmp_path: Path) -> None:
    ds, old, new = trex_sources(tmp_path)
    for name in ("a_fish0.npz", "a_fish1.npz"):
        _ = move(old / name, "new")

    result = ds.scan_tracks()

    (finding,) = of(result.findings, "entry_also_kept")
    assert finding.source == "new"
    assert finding.count == 2
    assert str(old / "a_fish0.npz") in finding.message
    assert str(new / "a_fish0.npz") in finding.message
    assert "mosaic scan --kind tracks --prune-unsourced" in finding.message
    assert len(tracks_files(ds)) == 4
    assert of(ds.scan_tracks().findings, "entry_also_kept") == []

    _ = ds.scan_tracks(prune_unsourced=True)

    assert tracks_files(ds) == ["new/a_fish0.npz", "new/a_fish1.npz"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists every folder")
def test_a_new_file_beside_unlisted_tracks_is_not_reported(tmp_path: Path) -> None:
    ds, old, new = trex_sources(tmp_path)
    write_trex_npz(new / "a_fish2.npz")
    # Listing is refused and reading is not: the source is absent, its files are not.
    old.chmod(0o111)
    try:
        result = ds.scan_tracks()
    finally:
        old.chmod(0o755)

    assert of(result.findings, "entry_also_kept") == []
    assert len(tracks_files(ds)) == 3
