"""Random layouts of raw files inside and outside a dataset.

Each layout is refused, or every file that a row names and every file that a source
walks is there after an import, with the original moved away.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import shutil
from pathlib import Path
from typing import Literal

import pandas as pd
import pytest
from pydantic import JsonValue, TypeAdapter

from mosaic.core.pipeline.markers import is_atomic_temp
from mosaic.core.annotations.projection import write_keypoint_set_revision
from mosaic.core.dataset import Dataset, open_dataset, walk_media_source
from mosaic.core.manifest import (
    AnyScanSource,
    LabelsScanSource,
    MediaScanSource,
    SourceKind,
    TracksScanSource,
)
from mosaic.core.pipeline.label_series_index import (
    payload_digest,
    read_revision_manifest,
    series_index_path,
)
from mosaic.core.pipeline.tracks_raw_index import walked_paths
from mosaic.core.project_file import (
    ExportPlan,
    export_dataset,
    import_dataset,
    plan_export,
)
from mosaic.core.project_file.outside import image_paths
from tests.helpers import (
    make_dataset,
    pose_frame,
    pose_object,
    pose_set,
    write_clocked_store,
)

Row = tuple[str, dict[str, str]]
"""The digest of the file that a row names, and the other cells of the row."""

_DOCUMENT = TypeAdapter(dict[str, JsonValue])

_KINDS: tuple[SourceKind, ...] = ("media", "tracks", "labels")

_TABLES = ("trajectories.csv", "x.csv", "y.txt", "attributes.json", "v.mp4")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(content)


def _layout(rnd: random.Random, home: Path, ds: Dataset) -> list[Path]:
    """Folders with files and a few links, inside the dataset and beside it."""
    far = home / "far"
    folders = [
        *(far, far / "A", far / "a", far / "A" / "sub", home / "other"),
        *(ds.base_dir / "raw", ds.base_dir / "raw" / "in"),
        ds.get_root("tracks_raw"),
    ]
    written = 0
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        for name in _TABLES:
            if rnd.random() < 0.45:
                written += 1
                _write(folder / name, f"content {written}\n")
    for _ in range(rnd.choice([0, 0, 1, 2])):
        name = rnd.choice(["x.csv", "trajectories.csv", "l.csv", "v.mp4", "sub2"])
        at = rnd.choice(folders) / name
        entries = [path for folder in folders for path in sorted(folder.iterdir())]
        if not at.exists() and not at.is_symlink():
            at.symlink_to(rnd.choice([*entries, *folders]))
    return folders


def _lock_names(locks: random.Random, folders: list[Path]) -> None:
    """Add a file under a name that no export copies, as a user can give one.

    It is drawn apart from the layout, which stays as it is without it.
    """
    if locks.random() < 0.3:
        name = locks.choice((".z.tmp/x.csv", ".x.csv.tmp", ".z.tmp/v.mp4"))
        _write(locks.choice(folders) / name, "locked\n")


def _stores(stores: random.Random, folders: list[Path]) -> None:
    """Add an image store, drawn apart from the layout as the lock names are."""
    if stores.random() < 0.15:
        recording = stores.choice(("cage1", "Cage1", "sub"))
        folder = stores.choice(folders)
        if not (folder / recording).is_symlink():
            with contextlib.suppress(OSError):
                _ = write_clocked_store(folder, "", [0.0, 0.1], recording=recording)


def _source(
    rnd: random.Random, ds: Dataset, number: int, folder: Path
) -> AnyScanSource | None:
    """A random source over *folder*."""
    kind = rnd.choice(["tracks", "tracks", "labels", "media"])
    source_id = rnd.choice([f"s{number}", f"S{number % 2}"])
    path = rnd.choice([str(folder), os.path.relpath(folder, ds.base_dir)])
    present = sorted(item.name for item in folder.iterdir() if item.is_file())
    listed = (rnd.choice(present),) if present and rnd.random() < 0.25 else ()
    if kind == "media":
        return MediaScanSource(id=source_id, path=path, files=listed)
    fields: dict[str, object] = {"id": source_id, "path": path}
    fields["src_format"] = "boris_aggregated_csv"
    if kind == "tracks":
        fields["src_format"] = rnd.choice(["trex_npz", "idtrackerai_csv"])
    if listed:
        fields["files"] = listed
    else:
        patterns = [("*.csv",), ("*.txt",), ("*.csv", "*.txt"), ("sub/*.csv",)]
        patterns += [("*/x.csv",), ("s*/*.csv",), ("[aA]*/*.csv",)]
        fields["patterns"] = rnd.choice(patterns)
        fields["recursive"] = rnd.random() < 0.7
    if rnd.random() < 0.15:
        fields["multi_sequences_per_file"] = True
        fields["group_from"] = "parent"
    model = TracksScanSource if kind == "tracks" else LabelsScanSource
    return model.model_validate(fields)


def _scanned_layout(
    rnd: random.Random, home: Path, locks: random.Random
) -> Dataset | None:
    """A dataset over a random layout, or ``None`` when a scan refuses it."""
    ds = make_dataset(home / "ds")
    folders = _layout(rnd, home, ds)
    _lock_names(locks, folders[:-1])
    _stores(locks, folders[:-1])
    for number in range(rnd.randint(1, 4)):
        try:
            # A raw root holds its index, which a source over it would walk.
            source = _source(rnd, ds, number, rnd.choice(folders[:-1]))
            if source is not None:
                ds.add_scan_source(source)
        except ValueError:
            pass
    try:
        if ds.scan_sources("tracks"):
            _ = ds.scan_tracks()
        if ds.scan_sources("labels"):
            _ = ds.scan_labels()
    except (OSError, RuntimeError, ValueError):
        return None
    # Media rows, which no probe is needed for.
    videos = [
        path.resolve()
        for folder in folders
        for path in sorted(folder.glob("*.mp4"))
        if path.is_file()
    ]
    if videos and rnd.random() < 0.6:
        named = rnd.sample(videos, rnd.randint(1, len(videos)))
        index = ds.get_root("media_raw") / "index.csv"
        _write(index, "".join(f"{line}\n" for line in ("abs_path", *named)))
    # Rows that no source covers any more.
    for kind in _KINDS:
        declared = ds.scan_sources(kind)
        if declared and rnd.random() < 0.2:
            _ = ds.remove_scan_source(kind, rnd.choice(declared).id)
    return ds


def _rows(ds: Dataset) -> dict[str, list[Row]]:
    found: dict[str, list[Row]] = {}
    for root in ("media_raw", "tracks_raw", "labels_raw"):
        index = ds.get_root(root) / "index.csv"
        if not index.is_file() or not index.read_text().strip():
            continue
        frame = pd.read_csv(index, dtype=str, keep_default_na=False)
        rows: list[Row] = []
        for record in frame.to_dict(orient="records"):
            cells = {str(key): str(value) for key, value in record.items()}
            path = ds.resolve_path(cells.pop("abs_path"))
            rows.append((_digest(path), cells))
        found[root] = rows
    return found


def _walks(ds: Dataset) -> dict[tuple[SourceKind, str], list[tuple[str, str]] | None]:
    """The files that each source walks, by name below its folder and digest."""
    found: dict[tuple[SourceKind, str], list[tuple[str, str]] | None] = {}
    for kind in _KINDS:
        for source in ds.scan_sources(kind):
            folder = ds.resolve_source_path(source)
            if not folder.exists():
                found[kind, source.id] = None
                continue
            if isinstance(source, MediaScanSource):
                media = walk_media_source(ds, source)
                paths = [path for path, _ in media.candidates]
                paths += [store / "metadata.yaml" for store in media.store_paths]
            else:
                search = [folder / entry for entry in source.files] or [folder]
                paths = walked_paths(
                    search,
                    source.patterns,
                    recursive=source.recursive,
                    exclude_patterns=source.exclude_patterns,
                )
            found[kind, source.id] = sorted(
                (path.relative_to(folder).as_posix(), _digest(path)) for path in paths
            )
    return found


def _rescanned(ds: Dataset) -> dict[str, list[str]] | None:
    """The rows after a scan, in any order, or ``None`` when the scan refuses."""
    try:
        if ds.scan_sources("tracks"):
            _ = ds.scan_tracks()
        if ds.scan_sources("labels"):
            _ = ds.scan_labels()
    except (OSError, RuntimeError, ValueError):
        return None
    return {root: sorted(map(repr, rows)) for root, rows in _rows(ds).items()}


Outcome = Literal["unscannable", "refused", "imported"]


def _check(seed: int, tmp_path: Path) -> Outcome:
    rnd = random.Random(seed)
    home = tmp_path.resolve() / "home"
    ds = _scanned_layout(rnd, home, random.Random(f"locks {seed}"))
    if ds is None:
        return "unscannable"
    rows, walks = _rows(ds), _walks(ds)
    folders = {
        (kind, source.id): ds.resolve_source_path(source)
        for kind in _KINDS
        for source in ds.scan_sources(kind)
    }
    base = ds.base_dir
    plan = plan_export(ds)
    if plan.refusals:
        reasons = {refusal.reason for refusal in plan.refusals}
        assert reasons <= {"raw_link", "outside_files"}
        return "refused"
    out = tmp_path / "out.mosaic"
    _ = export_dataset(ds, out)
    scanned = _rescanned(ds)
    _ = home.rename(tmp_path / "gone")
    imported = open_dataset(import_dataset(out, tmp_path / "imported").manifest)

    assert _rows(imported) == rows
    # A scan of the import finds what a scan of the original finds.
    rescanned = _rescanned(imported)
    # Unless the report says that a scan of the import can refuse two sources.
    shared = any("take the same files" in note for note in plan.report.notes)
    assert shared or (rescanned is None) == (scanned is None)
    if scanned is not None and rescanned is not None:
        if any(line.reason != "process_state" for line in plan.report.left_out):
            pass
        elif not plan.report.left_out:
            assert rescanned == scanned
        else:
            for root, found in rescanned.items():
                assert set(found) <= set(scanned[root]), root
    found = _walks(imported)
    assert found.keys() == walks.keys()
    left = [line.path for line in plan.report.left_out]
    for key, files in walks.items():
        kept = found[key]
        if files is None or kept is None:
            assert kept == files, key
            continue
        assert set(kept) <= set(files), key
        # A file of the dataset that a name leaves out is reported.
        for name, _ in set(files) - set(kept):
            lost = Path(os.path.normpath(folders[key] / name)).relative_to(base)
            named = lost.as_posix()
            assert any(named == x or named.startswith(f"{x}/") for x in left), named
    _exports_again(plan, imported)
    return "imported"


def _exports_again(first: ExportPlan, imported: Dataset) -> None:
    """The import of *first* exports again, with every file that it holds."""
    again = plan_export(imported)
    assert again.refusals == ()
    held = {member.name for member in first.members}
    assert held <= {member.name for member in again.members}


_IMAGE_NAMES = ("a.png", "b.png", "shots/a.png", "shots/b.png", "in/c.png")


_Labels = Literal["claimed", "own", "moved", "nested"]
"""Whose revisions they are, and where the labels folder of the dataset is."""

Seen = dict[tuple[str, str], str]
"""The digest of each image that is there, by revision and recorded path."""


def _save_over(ds: Dataset, images: list[Path]) -> None:
    frames = [pose_frame(path, pose_object((1.0, 2.0), (5.0, 6.0))) for path in images]
    _ = write_keypoint_set_revision(
        ds,
        set_key="17",
        annotations=pose_set(frames, image_root=ds.base_dir),
        origin={},
    )


def _payloads(ds: Dataset) -> dict[str, Path]:
    table = pd.read_csv(
        series_index_path(ds, "keypoints"), dtype=str, keep_default_na=False
    )
    return {
        str(revision): ds.resolve_path(str(cell))
        for revision, cell in zip(table["revision"], table["abs_path"], strict=True)
    }


def _respell(payload: Path, image_root: Path) -> None:
    """Spell each file name of *payload* in capitals, and record its digest."""
    document = _DOCUMENT.validate_json(payload.read_bytes())
    frames = document["frames"]
    assert isinstance(frames, list)
    for frame in frames:
        assert isinstance(frame, dict)
        recorded = Path(str(frame["image"]))
        if recorded.is_absolute():
            continue
        respelled = recorded.with_name(recorded.name.upper())
        image, other = image_root / recorded, image_root / respelled
        # A file system that ignores case finds it. Another gets a second name.
        if image.is_file() and not other.exists():
            os.link(image, other)
        frame["image"] = respelled.as_posix()
    _ = payload.write_text(json.dumps(document))
    manifest = payload.parent / "manifest.json"
    held = _DOCUMENT.validate_json(manifest.read_bytes())
    held["digest"] = payload_digest(payload.read_bytes())
    _ = manifest.write_text(json.dumps(held))


def _image_layout(rnd: random.Random, home: Path, ds: Dataset) -> None:
    """Keypoint revisions over random images, which *ds* reads in a random way."""
    labels: _Labels = rnd.choice(("claimed", "own", "moved", "nested"))
    match labels:
        case "claimed":
            saver = make_dataset(home / "other", name="other")
        case "nested":
            saver = make_dataset(ds.base_dir / "nested" / "other", name="other")
        case "own" | "moved":
            saver = ds
    frames: list[Path] = []
    names: list[str] = [*rnd.sample(_IMAGE_NAMES, rnd.randint(1, len(_IMAGE_NAMES)))]
    if rnd.random() < 0.2:
        names.append(rnd.choice((".x.tmp/a.png", "shots/.b.png.tmp")))
    for name in names:
        path = saver.base_dir / name
        _write(path, f"{name}\n")
        frames.append(path)
    if rnd.random() < 0.3:
        outside = home / "elsewhere.png"
        _write(outside, "elsewhere\n")
        frames.append(outside)
    _save_over(saver, frames)
    if rnd.random() < 0.4:
        _save_over(saver, frames[: rnd.randint(1, len(frames))])
        later = _payloads(saver)
        _respell(later[max(later, key=int)], saver.base_dir)
    if rnd.random() < 0.3:
        frames[0].unlink(missing_ok=True)
    if rnd.random() < 0.2:
        shots = saver.base_dir / "shots"
        if shots.is_dir():
            _ = shots.rename(home / "moved")
            shots.symlink_to(home / "moved")
    series = saver.get_root("labels_raw") / "keypoints"
    decoys: Path | None = None
    if labels == "moved":
        held = home / "big" / "x" / "labels_raw"
        held.parent.mkdir(parents=True)
        _ = ds.get_root("labels_raw").rename(held)
        ds.get_root("labels_raw").symlink_to(held)
        decoys = held.parent
    elif labels == "nested" and rnd.random() < 0.6:
        shutil.rmtree(ds.get_root("labels_raw"), ignore_errors=True)
        ds.get_root("labels_raw").symlink_to(saver.get_root("labels_raw"))
        decoys = ds.base_dir
    elif labels != "own":
        source = LabelsScanSource(id="points", path=str(series), series="keypoints")
        ds.add_scan_source(source)
        _ = ds.scan_labels()
    if decoys is not None:
        for name in _IMAGE_NAMES:
            if rnd.random() < 0.3 and not (decoys / name).exists():
                _write(decoys / name, f"decoy {name}\n")


def _images(ds: Dataset) -> Seen:
    """The images that a reader of each revision of *ds* finds."""
    seen: Seen = {}
    for revision, payload in _payloads(ds).items():
        recorded = read_revision_manifest(payload).image_root
        root = (payload.parent / recorded).resolve()
        for path in image_paths(payload) or []:
            if not Path(path).is_absolute() and (root / path).is_file():
                seen[revision, path] = _digest(root / path)
    return seen


def _listed(root: Path, path: str) -> list[str]:
    """The names of *path* below *root*, as the disk lists the ones it finds."""
    names: list[str] = []
    for part in Path(path).parts:
        entries = os.listdir(root) if root.is_dir() else []
        if part not in entries:
            part = next((e for e in entries if e.casefold() == part.casefold()), part)
        names.append(part)
        root /= part
    return names


def _held_in_capitals(image: Path) -> bool:
    """Whether a second name of *image*, in capitals, is one that an export copies.

    A note then says under which name the file is held.
    """
    return image.suffix == ".tmp" and image.name.upper() in os.listdir(image.parent)


def _differing(ds: Dataset) -> dict[str, set[str]]:
    """The images that an export of *ds* cannot give an import, by reason."""
    moved: set[str] = set()
    missing: set[str] = set()
    named: set[str] = set()
    table = pd.read_csv(
        series_index_path(ds, "keypoints"), dtype=str, keep_default_na=False
    )
    # As the index spells them, with the links of the dataset kept, and each
    # payload that the dataset folder holds, whether a row names it or not.
    payloads = {ds.base_dir / str(cell) for cell in table["abs_path"]}
    payloads.update(ds.base_dir.rglob("*.mosaic.json"))
    for payload in sorted(payloads):
        recorded = read_revision_manifest(payload).image_root
        root = (payload.parent / recorded).resolve()
        inside = payload.is_relative_to(ds.base_dir)
        # What an import reads, where a link of the dataset is a folder.
        plain = Path(os.path.normpath(payload.parent / recorded)) if inside else root
        for path in image_paths(payload) or []:
            if Path(path).is_absolute():
                continue
            image, read = root / path, plain / path
            left = any(is_atomic_temp(part) for part in _listed(root, path))
            if not image.exists():
                if not inside:
                    missing.add(str(image))
            elif inside:
                if not (read.exists() and os.path.samefile(image, read)):
                    moved.add(str(image))
                elif left and not _held_in_capitals(read):
                    moved.add(path)
            elif left and image.resolve().is_relative_to(root):
                named.add(str(image))
    return {"outside_revision": moved, "missing": missing, "outside_files": named}


_IMAGE_SEEDS = range(40)


def _images_of_seed(seed: int, home: Path) -> Dataset:
    ds = make_dataset(home / "ds")
    _image_layout(random.Random(seed), home, ds)
    return ds


def test_most_random_image_layouts_export(tmp_path: Path) -> None:
    refused = [
        seed
        for seed in _IMAGE_SEEDS
        if plan_export(_images_of_seed(seed, tmp_path.resolve() / str(seed))).refusals
    ]

    assert len(refused) <= len(_IMAGE_SEEDS) // 2


@pytest.mark.parametrize("seed", _IMAGE_SEEDS)
def test_a_random_image_layout_loses_no_image_silently(
    seed: int, tmp_path: Path
) -> None:
    home = tmp_path.resolve() / "home"
    ds = _images_of_seed(seed, home)
    seen = _images(ds)
    plan = plan_export(ds)
    if plan.refusals:
        refused: dict[str, set[str]] = {reason: set() for reason in _differing(ds)}
        for refusal in plan.refusals:
            assert refusal.reason in refused, refusal
            refused[refusal.reason].update(refusal.paths)
        expected = _differing(ds)
        # A path that leaves its image root is listed, and not copied.
        expected["missing"] -= {line.path for line in plan.report.left_out}
        assert refused == expected
        return
    assert not any(
        _differing(ds)[reason] for reason in ("outside_revision", "outside_files")
    )
    out = tmp_path / "out.mosaic"
    _ = export_dataset(ds, out)
    _ = home.rename(tmp_path / "gone")
    imported = open_dataset(import_dataset(out, tmp_path / "imported").manifest)

    lines = [line.path for line in plan.report.left_out]
    lines += [line.path for line in plan.report.kept_paths]
    notes = " ".join(plan.report.notes)

    def reported(path: str) -> bool:
        # A path that leaves its image root is reported with the root.
        return f"`{path}`" in notes or any(
            line == path or line.endswith(f"/{path}") for line in lines
        )

    kept = _images(imported)
    for key, digest in seen.items():
        # The same file, or a line that names what is not there.
        assert kept[key] == digest if key in kept else reported(key[1]), key
    for key in kept.keys() - seen.keys():
        # One that only an import finds is named.
        assert reported(key[1]), key
    _exports_again(plan, imported)


# A fixed set, which runs in a few seconds. Most layouts are imported, some are
# refused and some are refused by a scan before any export.
_SEEDS = range(100)


@pytest.mark.parametrize("seed", _SEEDS)
def test_a_random_layout_is_refused_or_kept(seed: int, tmp_path: Path) -> None:
    _ = _check(seed, tmp_path)
