"""The table of the places in a dataset that hold a path, and the rewriting of one."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
import yaml

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.file_digest import listing_digest, output_digest
from mosaic.core.pipeline.rows_file import index_frame_from_bytes
from mosaic.core.project_file.path_table import (
    FILE_PATHS,
    INDEX_PATHS,
    Anchor,
    KeptCell,
    PathField,
    anchor_directory,
    placed_in_dataset,
    rewritten,
    with_output_digests,
)
from mosaic.core.scope import Scope
from mosaic.tracking.ops._common import fingerprint_yolo_dataset
from tests.helpers import make_dataset

Placed = Callable[[str, PathField], str]


def dataset(base: Path, *, media_raw: bool) -> Dataset:
    """A dataset whose media root is ``media_raw``, or ``media`` without one."""
    roots = ["media", "tracks", "features", "labels", "models", "frames"]
    if media_raw:
        roots.append("media_raw")
    return make_dataset(base, roots=roots)


def csv_bytes(rows: list[dict[str, str]]) -> bytes:
    return pd.DataFrame(rows).to_csv(index=False).encode()


def cells(content: bytes) -> list[dict[str, str]]:
    frame = index_frame_from_bytes(content)
    return [
        {str(column): str(value) for column, value in zip(frame.columns, row)}
        for row in frame.to_numpy().tolist()
    ]


def upper(cell: str, field: PathField) -> str:
    """A place that marks each cell it is given."""
    return f"<{field.anchor}>{cell}"


def rewrite(
    file: Path, content: bytes, fields: tuple[PathField, ...], place: Placed
) -> bytes:
    result = rewritten(file, content, fields, place)
    assert result is not None
    return result


@pytest.mark.parametrize("media_raw", [True, False], ids=["media_raw", "media"])
def test_each_anchor_is_its_folder(media_raw: bool, tmp_path: Path) -> None:
    ds = dataset(tmp_path / "ds", media_raw=media_raw)
    file = ds.base_dir / "frames" / "run_info.json"

    assert anchor_directory(ds, "dataset", file) == ds.base_dir
    assert anchor_directory(ds, "media", file) == ds.get_root("media")
    assert anchor_directory(ds, "source", file) == ds.get_root(
        "media_raw" if media_raw else "media"
    )
    assert anchor_directory(ds, "folder", file) == file.parent


@pytest.mark.parametrize("media_raw", [True, False], ids=["media_raw", "media"])
def test_each_media_column_is_relative_to_its_anchor(
    media_raw: bool, tmp_path: Path
) -> None:
    ds = dataset(tmp_path / "ds", media_raw=media_raw)
    base = ds.base_dir
    source = ds.get_root(ds.resolve_media_root())
    media = ds.get_root("media")
    content = csv_bytes(
        [
            {
                "abs_path": str(source / "a.mp4"),
                "analysis_derivative_path": str(media / "analysis" / "a.mp4"),
                "playback_derivative_path": str(media / "playback" / "a.mp4"),
                "source_path": str(source / "a.mp4"),
                "video_uuid": "007",
            }
        ]
    )
    file = media / "index.csv"

    (row,) = cells(
        rewrite(file, content, INDEX_PATHS["media"], placed_in_dataset(ds, file))
    )

    assert row == {
        "abs_path": (source / "a.mp4").relative_to(base).as_posix(),
        "analysis_derivative_path": "analysis/a.mp4",
        "playback_derivative_path": "playback/a.mp4",
        "source_path": "a.mp4",
        "video_uuid": "007",
    }


@pytest.mark.parametrize("root", sorted(INDEX_PATHS))
def test_every_declared_column_reaches_place(root: str, tmp_path: Path) -> None:
    fields = INDEX_PATHS[root]
    row = {field.name: "x" for field in fields}
    for field in fields:
        for column in field.index_columns:
            row.setdefault(column, "1")
        if field.form == "paths":
            row[field.name] = json.dumps(["x", "y"])
        if field.form == "clock_source":
            row[field.name] = json.dumps({"media": [{"abs_path": "x"}]})
    row["count"] = "1.50"
    content = csv_bytes([row])

    (result,) = cells(rewrite(tmp_path / "index.csv", content, fields, upper))

    assert result["count"] == "1.50"
    for field in fields:
        marked = f"<{field.anchor}>x"
        if field.form == "paths":
            assert json.loads(result[field.name]) == [marked, f"<{field.anchor}>y"]
        elif field.form == "clock_source":
            assert json.loads(result[field.name]) == {"media": [{"abs_path": marked}]}
        else:
            assert result[field.name] == marked


def test_the_table_names_the_arrays_and_the_clock_source() -> None:
    forms = {
        (root, field.name): field.form
        for root, fields in INDEX_PATHS.items()
        for field in fields
        if field.form != "path"
    }

    assert forms == {
        ("clocks", "source"): "clock_source",
        ("frames", "video_abs_path"): "paths",
        ("trex", "video_sources"): "paths",
    }


def test_a_single_path_in_an_array_column_is_one_path(tmp_path: Path) -> None:
    content = csv_bytes([{"abs_path": "", "video_abs_path": "a.mp4"}])

    (row,) = cells(
        rewrite(tmp_path / "index.csv", content, INDEX_PATHS["frames"], upper)
    )

    assert row == {"abs_path": "", "video_abs_path": "<dataset>a.mp4"}


def test_a_file_without_a_changed_cell_is_none(tmp_path: Path) -> None:
    ds = dataset(tmp_path / "ds", media_raw=True)
    file = ds.get_root("frames") / "index.csv"
    content = csv_bytes(
        [
            {
                "abs_path": "frames/a",
                "video_abs_path": '["media_raw/a.mp4","/outside/b.mp4"]',
            }
        ]
    )

    assert (
        rewritten(file, content, INDEX_PATHS["frames"], placed_in_dataset(ds, file))
        is None
    )


def test_a_path_outside_the_dataset_is_kept(tmp_path: Path) -> None:
    ds = dataset(tmp_path / "ds", media_raw=True)
    place = placed_in_dataset(ds, ds.base_dir / "index.csv")

    assert place("/outside/a.mp4", PathField("abs_path", raw=False)) == "/outside/a.mp4"
    assert (
        place("tracks/a.parquet", PathField("abs_path", raw=False))
        == "tracks/a.parquet"
    )


@pytest.mark.parametrize(
    ("root", "column", "cell"),
    [
        ("frames", "video_abs_path", '["a.mp4", '),
        ("trex", "video_sources", "[1, 2]"),
        ("clocks", "source", "{not json"),
    ],
)
def test_a_cell_that_does_not_parse_is_kept_and_reported(
    root: str, column: str, cell: str, tmp_path: Path
) -> None:
    row = {
        name: ""
        for field in INDEX_PATHS[root]
        for name in (field.name, *field.index_columns)
    }
    row[column] = cell
    kept: list[tuple[str, str, KeptCell]] = []

    result = rewritten(
        tmp_path / "index.csv",
        csv_bytes([row]),
        INDEX_PATHS[root],
        upper,
        kept=lambda field, value, why: kept.append((field.name, value, why)),
    )

    assert result is None
    assert kept == [(column, cell, "unparsed")]


@pytest.mark.parametrize("root", ["clocks", "cameras"])
def test_an_index_mosaic_did_not_write_is_copied_as_it_is(
    root: str, tmp_path: Path
) -> None:
    content = csv_bytes([{"abs_path": "x", "source": "{}", "anchors": "x"}])
    kept: list[tuple[str, str, KeptCell]] = []

    result = rewritten(
        tmp_path / "index.csv",
        content,
        INDEX_PATHS[root],
        upper,
        kept=lambda field, value, why: kept.append((field.name, value, why)),
    )

    assert result is None
    assert kept == [("abs_path", "", "foreign_index")]


def test_an_empty_index_is_not_reported_as_foreign(tmp_path: Path) -> None:
    kept: list[tuple[str, str, KeptCell]] = []

    result = rewritten(
        tmp_path / "index.csv",
        b"",
        INDEX_PATHS["cameras"],
        upper,
        kept=lambda field, value, why: kept.append((field.name, value, why)),
    )

    assert (result, kept) == (None, [])


@pytest.mark.parametrize(
    ("recorded", "placed"),
    [
        ("frame.png", "frame.png"),
        ("sub/frame.png", "sub/frame.png"),
        ("/other/machine/frames/r/a/frame.png", "frame.png"),
    ],
)
def test_a_frame_file_is_named_from_its_folder(
    recorded: str, placed: str, tmp_path: Path
) -> None:
    ds = dataset(tmp_path / "ds", media_raw=True)
    file = ds.get_root("frames") / "uniform" / "r" / "a" / "run_info.json"
    content = json.dumps({"files": [{"path": recorded}]}, indent=2).encode()

    result = rewritten(
        file, content, FILE_PATHS["run_info.json"], placed_in_dataset(ds, file)
    )

    document = json.loads(result or content)
    assert document == {"files": [{"path": placed}]}


def test_a_media_root_that_is_a_link_gives_its_own_relative_path(
    tmp_path: Path,
) -> None:
    ds = dataset(tmp_path / "ds", media_raw=True)
    media = ds.base_dir / "media"
    media.rmdir()
    storage = tmp_path / "storage"
    storage.mkdir()
    media.symlink_to(storage)
    place = placed_in_dataset(ds, ds.base_dir / "media_raw" / "index.csv")
    derivative = PathField("analysis_derivative_path", anchor="media", raw=False)

    assert place(str(media / "analysis" / "a.mp4"), derivative) == "analysis/a.mp4"
    assert (
        place(str(media / "analysis" / "a.mp4"), PathField("abs_path", raw=False))
        == "media/analysis/a.mp4"
    )


def test_a_dataset_reached_through_a_link_places_its_paths(tmp_path: Path) -> None:
    ds = dataset(tmp_path / "ds", media_raw=True)
    link = tmp_path / "link"
    link.symlink_to(ds.base_dir)
    place = placed_in_dataset(ds, ds.base_dir / "media" / "index.csv")
    derivative = PathField("analysis_derivative_path", anchor="media", raw=False)

    assert place(str(link / "media" / "a.mp4"), derivative) == "a.mp4"


@pytest.mark.parametrize("anchor", ["media", "source"])
@pytest.mark.parametrize("spelling", ["through_a_link", "remapped"])
def test_an_absolute_root_spelled_from_outside_places_a_path_inside(
    spelling: str, anchor: Anchor, tmp_path: Path
) -> None:
    ds = dataset(tmp_path / "real" / "ds", media_raw=True)
    if spelling == "through_a_link":
        (tmp_path / "alias").symlink_to(tmp_path / "real")
        elsewhere = tmp_path / "alias" / "ds"
    else:
        elsewhere = tmp_path / "old" / "ds"
        ds.remap_roots({str(elsewhere): str(ds.base_dir)})
    for root in ("media", "media_raw"):
        ds.roots[root] = str(elsewhere / root)
    folder = ds.base_dir / ("media" if anchor == "media" else "media_raw")
    place = placed_in_dataset(ds, ds.base_dir / "media" / "index.csv")

    assert (
        place(str(folder / "a.mp4"), PathField("path", anchor=anchor, raw=False))
        == "a.mp4"
    )


@pytest.mark.parametrize("name", ["manifest.json", "data.yaml"])
def test_a_file_that_is_not_utf8_is_kept_and_reported(
    name: str, tmp_path: Path
) -> None:
    kept: list[KeptCell] = []

    result = rewritten(
        tmp_path / name,
        b"path: \xff\xfe\n",
        FILE_PATHS[name],
        upper,
        kept=lambda field, value, why: kept.append(why),
    )

    assert (result, kept) == (None, ["unparsed"])


def test_every_field_of_a_run_info_is_rewritten(tmp_path: Path) -> None:
    ds = dataset(tmp_path / "ds", media_raw=True)
    run = ds.get_root("frames") / "uniform" / "r" / "a"
    file = run / "run_info.json"
    clips = [str(ds.base_dir / "media_raw" / name) for name in ("a.mp4", "b.mp4")]
    document = {
        "output_dir": str(run),
        "manifest_path": str(file),
        "video_path": f"{tmp_path}/{json.dumps(clips)}",
        "video_meta": {"video_paths": clips, "width": 64},
        "files": [{"frame_index": 0, "path": str(run / "frame_000000.png")}],
    }
    content = json.dumps(document, indent=2).encode()

    result = rewrite(
        file, content, FILE_PATHS["run_info.json"], placed_in_dataset(ds, file)
    )

    relative = ["media_raw/a.mp4", "media_raw/b.mp4"]
    assert result.decode() == json.dumps(
        {
            "output_dir": "frames/uniform/r/a",
            "manifest_path": "frames/uniform/r/a/run_info.json",
            "video_path": json.dumps(relative),
            "video_meta": {"video_paths": relative, "width": 64},
            "files": [{"frame_index": 0, "path": "frame_000000.png"}],
        },
        indent=2,
    )


@pytest.mark.parametrize(
    ("stored", "placed"),
    [
        ("a.mp4", "<dataset>a.mp4"),
        ('["a.mp4"]', '["<dataset>a.mp4"]'),
        (["a.mp4"], ["<dataset>a.mp4"]),
    ],
    ids=["path", "array-in-a-string", "list"],
)
def test_each_form_of_a_video_path(
    stored: str | list[str], placed: str | list[str], tmp_path: Path
) -> None:
    content = json.dumps({"video_path": stored}).encode()

    result = rewrite(
        tmp_path / "run_info.json", content, FILE_PATHS["run_info.json"], upper
    )

    assert json.loads(result) == {"video_path": placed}


def test_a_revision_manifest_keeps_its_key_order(tmp_path: Path) -> None:
    content = b'{\n  "z": 1,\n  "image_root": "../..",\n  "a": 2\n}\n'

    result = rewrite(
        tmp_path / "manifest.json", content, FILE_PATHS["manifest.json"], upper
    )

    assert result == b'{\n  "z": 1,\n  "image_root": "<folder>../..",\n  "a": 2\n}\n'


def test_the_keys_of_the_empty_sources_are_paths(tmp_path: Path) -> None:
    content = json.dumps({"/b.csv": "2", "/a.csv": "1"}, indent=2).encode()

    result = rewrite(
        tmp_path / "empty_sources.json",
        content,
        FILE_PATHS["empty_sources.json"],
        upper,
    )

    assert (
        result
        == json.dumps(
            {"<dataset>/b.csv": "2", "<dataset>/a.csv": "1"}, indent=2
        ).encode()
    )


def yolo_dataset(folder: Path, path: str) -> Path:
    """A one-image YOLO dataset in *folder* whose ``data.yaml`` names *path*."""
    for part in ("images", "labels"):
        (folder / "train" / part).mkdir(parents=True)
    _ = (folder / "train" / "images" / "a.png").write_bytes(b"image")
    _ = (folder / "train" / "labels" / "a.txt").write_text("0 0.5 0.5 1 1\n")
    data_yaml = folder / "data.yaml"
    _ = data_yaml.write_text(
        yaml.safe_dump(
            {"path": path, "train": "train/images", "nc": 1, "names": ["a"]},
            sort_keys=False,
        )
    )
    return data_yaml


@pytest.mark.parametrize("folder_name", ["prepared", "a long name " * 12 + "end"])
def test_a_training_fingerprint_survives(folder_name: str, tmp_path: Path) -> None:
    folder = tmp_path / folder_name
    data_yaml = yolo_dataset(folder, str(folder))
    before = fingerprint_yolo_dataset(data_yaml)
    content = data_yaml.read_bytes()

    result = rewrite(data_yaml, content, FILE_PATHS["data.yaml"], upper)

    _ = data_yaml.write_bytes(result)
    assert result == content[content.index(b"train:") :]
    assert fingerprint_yolo_dataset(data_yaml) == before


@pytest.mark.parametrize("path", ["/elsewhere/prepared", "."])
def test_a_data_yaml_path_that_names_another_folder_is_kept(
    path: str, tmp_path: Path
) -> None:
    data_yaml = yolo_dataset(tmp_path / "prepared", path)
    kept: list[tuple[str, str, KeptCell]] = []

    result = rewritten(
        data_yaml,
        data_yaml.read_bytes(),
        FILE_PATHS["data.yaml"],
        upper,
        kept=lambda field, value, why: kept.append((field.name, value, why)),
    )

    assert result is None
    assert kept == [("path", path, "other_folder")]


def test_a_frames_run_over_two_clips_keeps_a_matching_digest(
    scenario_dataset_with_media: Dataset, tmp_path: Path
) -> None:
    from mosaic.tracking import extract_frames
    from mosaic.tracking.frame_extraction import ExtractFramesParams

    ds = scenario_dataset_with_media
    _ = extract_frames(
        ds,
        ExtractFramesParams(n_frames=2, method="uniform"),
        scope=Scope(entries=[("", "seq_a")]),
    )
    index = ds.get_root("frames") / "uniform" / "index.csv"
    (row,) = cells(index.read_bytes())
    folder = ds.resolve_path(row["abs_path"])
    run_info = folder / "run_info.json"
    assert json.loads(run_info.read_text())["video_path"].count(".mp4") == 2

    content = rewrite(
        run_info,
        run_info.read_bytes(),
        FILE_PATHS["run_info.json"],
        placed_in_dataset(ds, run_info),
    )

    document = json.loads(content)
    clips = json.loads(document["video_path"])
    assert clips == document["video_meta"]["video_paths"]
    assert [Path(clip).is_absolute() for clip in clips] == [False, False]
    assert all(ds.resolve_path(clip).is_file() for clip in clips)

    exported = tmp_path / "exported"
    _ = shutil.copytree(folder, exported)
    _ = (exported / "run_info.json").write_bytes(content)
    digest = listing_digest(
        (member.relative_to(exported).as_posix(), member.stat().st_size)
        for member in exported.rglob("*")
    )
    assert digest == output_digest(exported) != row["output_digest"]
    updated = with_output_digests(index.read_bytes(), {row["abs_path"]: digest})
    assert updated is not None
    assert cells(updated) == [row | {"output_digest": digest}]
    assert with_output_digests(updated, {row["abs_path"]: digest}) is None


def test_a_listing_digest_leaves_hidden_files_out(tmp_path: Path) -> None:
    listed = [("a.png", 1), ("sub/b.png", 2)]

    assert listing_digest(
        [*listed, (".claim", 3), (".tmp/c.png", 4)]
    ) == listing_digest(reversed(listed))


@pytest.mark.parametrize("hidden", [".claim", ".tmp/table.parquet"])
def test_a_hidden_file_that_vanishes_during_the_walk_raises_nothing(
    hidden: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A claim or a temporary file of a running writer can go at any moment."""
    folder = tmp_path / "out"
    (folder / hidden).parent.mkdir(parents=True)
    _ = (folder / "kept.png").write_bytes(b"kept")
    expected = output_digest(folder)
    _ = (folder / hidden).write_bytes(b"going")
    is_file = Path.is_file

    def vanishing(path: Path) -> bool:
        found = is_file(path)
        if path == folder / hidden:
            path.unlink()
        return found

    monkeypatch.setattr(Path, "is_file", vanishing)

    assert output_digest(folder) == expected
