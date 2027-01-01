"""Which links among raw files an export replaces by what they point to."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.manifest import LabelsScanSource, MediaScanSource, TracksScanSource
from mosaic.core.pipeline.label_series import series_spec
from mosaic.core.project_file import export_dataset, import_dataset, plan_export
from mosaic.core.project_file.documents import ExportRefusedError
from tests.helpers import MakeStore, make_dataset, require_ffmpeg, write_h264_mp4

type Make = Callable[[Dataset, Path], Sequence[str]]
"""Puts links into a dataset and returns the names that the refusal lists."""

_PAYLOAD = series_spec("keypoints").payload_filename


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
    path: Path | str,
    pattern: str = "*.csv",
    *,
    source_id: str = "poses",
    src_format: str = "trex_npz",
    recursive: bool = True,
) -> None:
    ds.add_scan_source(
        TracksScanSource(
            id=source_id,
            path=str(path),
            patterns=(pattern,),
            src_format=src_format,
            recursive=recursive,
        )
    )


def _media(ds: Dataset, path: Path | str, source_id: str = "videos") -> None:
    ds.add_scan_source(MediaScanSource(id=source_id, path=str(path)))


def _labels(
    ds: Dataset,
    path: Path | str,
    pattern: str = "*.csv",
    *,
    source_id: str = "marks",
) -> None:
    ds.add_scan_source(
        LabelsScanSource(
            id=source_id,
            path=str(path),
            patterns=(pattern,),
            src_format="boris_aggregated_csv",
        )
    )


def _renamed_track(ds: Dataset, far: Path) -> list[str]:
    _tracks(ds, "raw")
    _ = _link(ds.base_dir / "raw" / "b.csv", _file(far / "a.csv"))
    return ["raw/b.csv"]


def _renamed_label(ds: Dataset, far: Path) -> list[str]:
    _labels(ds, "raw")
    _ = _link(ds.base_dir / "raw" / "b.csv", _file(far / "a.csv"))
    return ["raw/b.csv"]


def _two_links_to_one_file(ds: Dataset, far: Path) -> list[str]:
    _tracks(ds, "raw")
    target = _file(far / "a.csv")
    for folder in ("one", "two"):
        _ = _link(ds.base_dir / "raw" / folder / "a.csv", target)
    return ["raw/one/a.csv", "raw/two/a.csv"]


def _a_link_beside_its_file(ds: Dataset, far: Path) -> list[str]:
    _tracks(ds, "raw")
    target = _file(ds.base_dir / "raw" / "a.csv")
    _ = _link(ds.base_dir / "raw" / "sub" / "a.csv", target)
    return ["raw/sub/a.csv"]


def _an_outside_source_and_a_link(ds: Dataset, far: Path) -> list[str]:
    target = _file(far / "a.csv")
    _tracks(ds, far, source_id="far")
    _tracks(ds, "raw")
    _ = _link(ds.base_dir / "raw" / "a.csv", target)
    return ["raw/a.csv"]


def _linked_media_folder(ds: Dataset, far: Path) -> list[str]:
    _ = _file(far / "sub" / "a.mp4")
    _media(ds, "raw")
    _ = _link(ds.base_dir / "raw" / "sub", far / "sub")
    return ["raw/sub"]


def _linked_tracks_folder(ds: Dataset, far: Path) -> list[str]:
    _ = _file(far / "sub" / "a.csv")
    _tracks(ds, "raw")
    _ = _link(ds.base_dir / "raw" / "sub", far / "sub")
    return ["raw/sub"]


def _linked_folder_of_a_pattern(ds: Dataset, far: Path) -> list[str]:
    _ = _file(far / "a" / "deep" / "a.csv")
    _tracks(ds, "raw", "a/**/*.csv")
    _ = _link(ds.base_dir / "raw" / "a", far / "a")
    return ["raw/a"]


def _linked_folder_without_recursion(ds: Dataset, far: Path) -> list[str]:
    _ = _file(far / "sub" / "a.csv")
    _tracks(ds, "raw", "**/*.csv", recursive=False)
    _ = _link(ds.base_dir / "raw" / "sub", far / "sub")
    return ["raw/sub"]


def _linked_series_folder(ds: Dataset, far: Path) -> list[str]:
    _ = _file(far / "17" / "rev1" / _PAYLOAD, "{}")
    ds.add_scan_source(LabelsScanSource(id="points", path="raw", series="keypoints"))
    _ = _link(ds.base_dir / "raw" / "17", far / "17")
    return ["raw/17"]


def _a_link_to_a_variant(ds: Dataset, far: Path) -> list[str]:
    target = _file(ds.get_root("media") / "preprocess" / "run" / "a.mp4")
    _media(ds, "raw")
    _ = _link(ds.base_dir / "raw" / "a.mp4", target)
    return ["raw/a.mp4"]


def _a_link_without_its_companion(ds: Dataset, far: Path) -> list[str]:
    target = _file(far / "trajectories.csv")
    _tracks(ds, "raw", "trajectories.csv", src_format="idtrackerai_csv")
    _ = _link(ds.base_dir / "raw" / "trajectories.csv", target)
    _ = _file(ds.base_dir / "raw" / "attributes.json", "{}")
    return ["raw/trajectories.csv"]


def _a_link_whose_target_has_a_companion(ds: Dataset, far: Path) -> list[str]:
    target = _file(far / "trajectories.csv")
    _ = _file(far / "attributes.json", "{}")
    _tracks(ds, "raw", "trajectories.csv", src_format="idtrackerai_csv")
    _ = _link(ds.base_dir / "raw" / "trajectories.csv", target)
    return ["raw/trajectories.csv"]


def _a_broken_link(ds: Dataset, far: Path) -> list[str]:
    _ = _link(ds.base_dir / "tracks_raw" / "a.csv", far / "gone.csv")
    return ["tracks_raw/a.csv"]


def _a_link_that_no_scan_takes(ds: Dataset, far: Path) -> list[str]:
    _tracks(ds, "raw")
    _ = _link(ds.base_dir / "raw" / "a.txt", _file(far / "a.txt"))
    return ["raw/a.txt"]


def _a_source_folder_below_one_of_its_kind(ds: Dataset, far: Path) -> list[str]:
    _ = _file(far / "inner" / "a.csv")
    _tracks(ds, "raw", recursive=False)
    _ = _link(ds.base_dir / "raw" / "inner", far / "inner")
    _tracks(ds, "raw/inner", source_id="inner")
    return ["raw/inner"]


def _a_source_folder_below_another_kind(ds: Dataset, far: Path) -> list[str]:
    _ = _file(far / "inner" / "a.csv")
    _media(ds, "raw")
    _ = _link(ds.base_dir / "raw" / "inner", far / "inner")
    _tracks(ds, "raw/inner")
    return ["raw/inner"]


def _a_source_folder_that_an_outside_source_takes(ds: Dataset, far: Path) -> list[str]:
    _ = _file(far / "raw" / "a.csv")
    _ = _link(ds.base_dir / "raw", far / "raw")
    _tracks(ds, "raw")
    _labels(ds, far / "raw")
    return ["raw"]


def _an_outside_folder_under_another_name(ds: Dataset, far: Path) -> list[str]:
    _ = _file(far / "name" / "a.csv")
    alias = _link(far / "alias", far / "name")
    _tracks(ds, alias)
    return [str(far / "alias")]


def _a_payload_of_a_revision(ds: Dataset, far: Path) -> list[str]:
    target = _file(far / "17" / "rev1" / _PAYLOAD, "{}")
    _labels(ds, "raw", _PAYLOAD)
    _ = _link(ds.base_dir / "raw" / _PAYLOAD, target)
    return [f"raw/{_PAYLOAD}"]


def _refused_on_both(ds: Dataset, tmp_path: Path, named: Sequence[str]) -> str:
    """Check the plan and the export refuse *named*, and return the message."""
    out = tmp_path / "out.mosaic"

    plan = plan_export(ds)
    with pytest.raises(ExportRefusedError) as refused:
        _ = export_dataset(ds, out)

    assert [(r.reason, list(r.paths)) for r in plan.refusals] == [
        ("raw_link", sorted(named))
    ]
    assert refused.value.reason == "raw_link"
    assert list(refused.value.paths) == sorted(named)
    assert not out.exists()
    return str(refused.value)


@pytest.mark.parametrize(
    ("make", "condition"),
    [
        (_renamed_track, "its target has another name"),
        (_renamed_label, "its target has another name"),
        (_two_links_to_one_file, "the same file is also at"),
        (_a_link_beside_its_file, "the same file is also at"),
        (_an_outside_source_and_a_link, "the same file is also at"),
        (_linked_media_folder, "it leads to a folder"),
        (_linked_tracks_folder, "it leads to a folder"),
        (_linked_folder_of_a_pattern, "it leads to a folder"),
        (_linked_folder_without_recursion, "it leads to a folder"),
        (_linked_series_folder, "it leads to a folder"),
        (_a_link_to_a_variant, "it leads to a media variant"),
        (_a_link_without_its_companion, "a companion file"),
        (_a_link_whose_target_has_a_companion, "a companion file"),
        (_a_broken_link, "it leads to nothing"),
        (_a_link_that_no_scan_takes, "a scan takes no file there"),
        (_a_source_folder_below_one_of_its_kind, "below the folder of another"),
        (_a_source_folder_below_another_kind, "below the folder of another"),
        (_a_source_folder_that_an_outside_source_takes, "is also at"),
        (_an_outside_folder_under_another_name, "its target has another name"),
        (_a_payload_of_a_revision, "a file of a label revision"),
    ],
)
def test_a_link_that_cannot_be_replaced_is_refused(
    make: Make, condition: str, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    named = make(ds, (tmp_path / "far").resolve())

    message = _refused_on_both(ds, tmp_path, named)

    for name in named:
        assert f"  {name} -> " in message
    assert condition in message
    assert "then scan" in message


@pytest.mark.parametrize("make", [_renamed_track, _renamed_label])
def test_a_renamed_entry_is_named_as_such(make: Make, tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    named = make(ds, tmp_path / "far")

    assert "computed again" in _refused_on_both(ds, tmp_path, named)


def test_a_renamed_link_to_an_image_store_is_refused(
    make_imgstore: MakeStore, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    (tmp_path / "far").mkdir()
    _ = make_imgstore(name="session", parent=tmp_path / "far")
    _media(ds, "raw")
    _ = _link(ds.base_dir / "raw" / "other", tmp_path / "far" / "session")

    message = _refused_on_both(ds, tmp_path, ["raw/other"])

    assert "its target has another name" in message


def test_a_link_into_an_image_store_is_refused(
    make_imgstore: MakeStore, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    (tmp_path / "far").mkdir()
    store, _ = make_imgstore(name="session", parent=tmp_path / "far")
    held = (path for path in store.rglob("*") if path.is_file())
    chunk = sorted(path for path in held if path.name != "metadata.yaml")[0]
    _tracks(ds, "raw", f"*{chunk.suffix}")
    _ = _link(ds.base_dir / "raw" / chunk.name, chunk)

    message = _refused_on_both(ds, tmp_path, [f"raw/{chunk.name}"])

    assert "into an image store" in message


def test_a_source_folder_that_is_an_image_store_is_refused(
    make_imgstore: MakeStore, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    (tmp_path / "far").mkdir()
    _ = make_imgstore(name="session", parent=tmp_path / "far")
    _ = _link(ds.base_dir / "session", tmp_path / "far" / "session")
    _media(ds, "session")

    message = _refused_on_both(ds, tmp_path, ["session"])

    assert "it leads to an image store" in message


def test_a_linked_image_store_below_a_tracks_source_is_refused(
    make_imgstore: MakeStore, tmp_path: Path
) -> None:
    ds = make_dataset(tmp_path / "ds")
    (tmp_path / "far").mkdir()
    _ = make_imgstore(name="session", parent=tmp_path / "far")
    _media(ds, "raw")
    _tracks(ds, "raw")
    _ = _link(ds.base_dir / "raw" / "session", tmp_path / "far" / "session")

    message = _refused_on_both(ds, tmp_path, ["raw/session"])

    assert "below the folder of a tracks or labels source" in message


# -- accepted ------------------------------------------------------------------


def _raw_rows(ds: Dataset) -> list[list[dict[str, str]]]:
    found: list[list[dict[str, str]]] = []
    for root in ("media_raw", "tracks_raw"):
        index = ds.get_root(root) / "index.csv"
        if not index.is_file():
            found.append([])
            continue
        frame = pd.read_csv(index, dtype=str, keep_default_na=False)
        found.append(
            [{str(k): str(v) for k, v in row.items()} for _, row in frame.iterrows()]
        )
    return found


def _scan(ds: Dataset) -> None:
    if ds.scan_sources("media"):
        _ = ds.scan_media()
    if ds.scan_sources("tracks"):
        _ = ds.scan_tracks()


def _scanned_again(ds: Dataset, tmp_path: Path) -> Dataset:
    """Scan *ds*, export it, import it, and scan the import, which changes no row."""
    _scan(ds)
    out = tmp_path / "out.mosaic"
    _ = export_dataset(ds, out)
    imported = open_dataset(import_dataset(out, tmp_path / "imported").manifest)
    before = _raw_rows(imported)

    _scan(imported)

    assert _raw_rows(imported) == before
    assert any(before)
    return imported


def test_links_under_the_targets_names_are_replaced(
    make_imgstore: MakeStore, tmp_path: Path
) -> None:
    require_ffmpeg()
    ds = make_dataset(tmp_path / "ds")
    far = tmp_path / "far"
    far.mkdir()
    write_h264_mp4(far / "a.mp4", frames=6)
    _ = make_imgstore(name="session", parent=far)
    _ = _file(far / "b.csv")
    _media(ds, "videos")
    _tracks(ds, "poses")
    _ = _link(ds.base_dir / "videos" / "a.mp4", far / "a.mp4")
    _ = _link(ds.base_dir / "videos" / "session", far / "session")
    _ = _link(ds.base_dir / "poses" / "b.csv", far / "b.csv")

    imported = _scanned_again(ds, tmp_path)

    assert (imported.base_dir / "videos" / "session" / "metadata.yaml").is_file()
    assert not any(path.is_symlink() for path in imported.base_dir.rglob("*"))


def test_a_renamed_link_to_a_plain_video_is_replaced(tmp_path: Path) -> None:
    require_ffmpeg()
    ds = make_dataset(tmp_path / "ds")
    far = tmp_path / "far"
    far.mkdir()
    write_h264_mp4(far / "a.mp4", frames=6)
    _media(ds, "videos")
    _ = _link(ds.base_dir / "videos" / "b.mp4", far / "a.mp4")

    imported = _scanned_again(ds, tmp_path)

    assert (imported.base_dir / "videos" / "b.mp4").is_file()


def test_raw_and_source_folders_that_are_links_are_followed(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    far = tmp_path / "far"
    _ = _file(far / "tracks_raw" / "a.csv")
    _ = _file(far / "poses" / "b.csv")
    (ds.base_dir / "tracks_raw").rmdir()
    _ = _link(ds.base_dir / "tracks_raw", far / "tracks_raw")
    _ = _link(ds.base_dir / "poses", far / "poses")
    _tracks(ds, "poses")

    imported = _scanned_again(ds, tmp_path)

    assert (imported.base_dir / "tracks_raw" / "a.csv").is_file()
    assert (imported.base_dir / "poses" / "b.csv").is_file()


def test_a_link_in_a_run_output_is_replaced(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    far = tmp_path / "far"
    _ = _file(ds.base_dir / "poses" / "a.csv")
    _tracks(ds, "poses")
    _ = _link(ds.base_dir / "features" / "prep" / "frame.png", _file(far / "f.png"))

    imported = _scanned_again(ds, tmp_path)

    assert (imported.base_dir / "features" / "prep" / "frame.png").is_file()
