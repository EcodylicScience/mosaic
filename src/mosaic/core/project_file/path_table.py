"""Every place in a dataset that holds a path, and the rewriting of one file.

:data:`INDEX_PATHS` lists the path columns of each index, and :data:`FILE_PATHS` the
fields of the files that are not indexes. :func:`rewritten` changes the paths of one
file's bytes through a function that the caller gives, and leaves every other cell as
it is spelled. :func:`placed_in_dataset` is the function that makes a path inside the
dataset relative.

Paths in run params, recipes, requests, ``base_model`` and files that a tool wrote are
in neither table, because they are identity or provenance.
:data:`GIVEN_PATH_COLUMNS` lists the index columns among them. Nor is
``dataset.yaml``, whose manifest model reads and writes it.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from dataclasses import field as dataclass_field
from functools import cache
from pathlib import Path
from typing import Final, Literal

import yaml
from pydantic import JsonValue, TypeAdapter

from mosaic.core.file_names import one_file
from mosaic.core.dataset import INDEX_PATH_COLUMNS, Dataset
from mosaic.core.pipeline.camera_index import CameraFileRow
from mosaic.core.pipeline.clock_index import ClockRow
from mosaic.core.pipeline.dataset_indexes import ROOT_SHAPES
from mosaic.core.pipeline.rows_file import csv_text, index_frame_from_bytes
from mosaic.core.stored_paths import manifest_file_path
from mosaic.user_paths import user_path

__all__ = [
    "FILE_PATHS",
    "GIVEN_PATH_COLUMNS",
    "INDEX_PATHS",
    "Anchor",
    "KeptCell",
    "PathField",
    "PathForm",
    "anchor_directory",
    "placed_in_dataset",
    "rewritten",
    "with_output_digests",
]

Anchor = Literal["dataset", "media", "source", "folder"]
"""The folder that a relative path is read against.

``dataset`` is the dataset's directory, ``media`` the ``media`` root, ``source`` the
root that holds the original videos, and ``folder`` the folder of the file that holds
the path.
"""

PathForm = Literal[
    "path",
    "paths",
    "prefixed_paths",
    "clock_source",
    "manifest_file",
    "keys",
    "removed",
]
"""How a cell or a field holds its paths.

* ``path``: one path.
* ``paths``: one path, or a JSON array of paths, as a string or as a JSON list.
* ``prefixed_paths``: as ``paths``, where text may stand before the array of a
  string. The array is written without it.
* ``clock_source``: the JSON of a clocks ``source`` cell, whose ``media`` records
  hold an ``abs_path`` each.
* ``manifest_file``: a ``files`` record of a frames run, which names a file
  beside its manifest.
* ``keys``: the keys of the whole document.
* ``removed``: a key that is removed when it names the file's own folder.
"""

KeptCell = Literal["unparsed", "other_folder", "foreign_index"]
"""Why :func:`rewritten` left a path as it was: it did not parse, it is a
``removed`` key that names another folder, or its index is another program's."""


@dataclass(frozen=True, slots=True)
class PathField:
    """A column of an index, or a field of another file, that holds a path.

    Attributes:
        name: The column, or the field's keys joined by ``.``, where ``[]`` after a
            key stands for each item of its list. ``""`` for the keys of a document.
        form: How the paths are held.
        anchor: The folder that a relative path is read against.
        raw: Whether the paths name raw files, which a user gave. Such a path is
            never named through a link of the dataset, so that no raw file ends
            up only in a derived folder.
        index_columns: The columns that an index mosaic wrote holds. An index
            without one of them is another program's, and is not rewritten.
    """

    name: str
    form: PathForm = "path"
    anchor: Anchor = "dataset"
    index_columns: tuple[str, ...] = ()
    raw: bool = dataclass_field(kw_only=True)


_ABS_PATH_IS_RAW: Final[Mapping[str, bool]] = {
    "media_raw": True,
    "tracks_raw": True,
    "labels_raw": True,
    # The raw videos of a dataset that declares no media_raw.
    "media": True,
    "preprocess": False,
    "tracks": False,
    "models": False,
    "features": False,
    "labels": False,
    "frames": False,
    "frame_predictions": False,
    "selections": False,
    "cameras": False,
    "arenas": False,
    "clocks": False,
    "trex": False,
    "trex-convert": False,
    "sleap": False,
    "litpose": False,
    "ultralytics": False,
    "infer-pose": False,
    "infer-points": False,
    "infer-localizer": False,
    "rebuild-lmt-events": False,
}
"""Whether the ``abs_path`` of each index names a raw file, by root key."""

_IS_RAW: Final[Mapping[str, bool]] = {
    "analysis_derivative_path": False,
    "analysis_h5_path": False,
    "anchors": True,
    "appearance_abs_path": False,
    "artifact_path": False,
    "best_model_path": False,
    "csv_path": False,
    "data_path": False,
    "data_yaml": False,
    "metrics_path": False,
    "playback_derivative_path": False,
    "predictions_path": False,
    "pv_path": False,
    "settings_path": False,
    "slp_path": False,
    "source": True,
    # The file that a row was converted from. A raw file has a row of its own too.
    "source_abs_path": False,
    "source_path": True,
    "video_abs_path": True,
    "video_sources": True,
}
"""Whether each other path column names a raw file, by its name."""

_DERIVATIVES: Final = (
    PathField(
        "analysis_derivative_path",
        anchor="media",
        raw=_IS_RAW["analysis_derivative_path"],
    ),
    PathField(
        "playback_derivative_path",
        anchor="media",
        raw=_IS_RAW["playback_derivative_path"],
    ),
    PathField("source_path", anchor="source", raw=_IS_RAW["source_path"]),
)

_ADDED: Final[Mapping[str, tuple[PathField, ...]]] = {
    "media_raw": _DERIVATIVES,
    "media": _DERIVATIVES,
    "preprocess": _DERIVATIVES,
    "frames": (PathField("video_abs_path", "paths", raw=_IS_RAW["video_abs_path"]),),
    "clocks": (PathField("source", "clock_source", raw=_IS_RAW["source"]),),
    # The clips of a TRex run. The portability passes rewrite a cell as one path,
    # and this one is an array.
    "trex": (PathField("video_sources", "paths", raw=_IS_RAW["video_sources"]),),
}
"""The path columns that :data:`~mosaic.core.dataset.INDEX_PATH_COLUMNS` does not
list, and those that hold more than one plain path."""

_INDEX_COLUMNS: Final[Mapping[str, tuple[str, ...]]] = {
    "cameras": tuple(field.name for field in fields(CameraFileRow)),
    "clocks": tuple(field.name for field in fields(ClockRow)),
}


def _index_fields(root: str) -> tuple[PathField, ...]:
    """The path columns of the index of *root*."""
    named = ("abs_path", *INDEX_PATH_COLUMNS.get(root, ()))
    by_name = {
        name: PathField(
            name, raw=_ABS_PATH_IS_RAW[root] if name == "abs_path" else _IS_RAW[name]
        )
        for name in named
    }
    by_name.update({added.name: added for added in _ADDED.get(root, ())})
    required = _INDEX_COLUMNS.get(root, ())
    return tuple(replace(found, index_columns=required) for found in by_name.values())


INDEX_PATHS: Final[Mapping[str, tuple[PathField, ...]]] = {
    root: _index_fields(root) for root, _ in ROOT_SHAPES
}
"""The path columns of each index, by the root key that
:func:`~mosaic.core.pipeline.dataset_indexes.iter_dataset_indexes` gives it."""

FILE_PATHS: Final[Mapping[str, tuple[PathField, ...]]] = {
    # The manifest of a frames run. The ``output_digest`` of its frames row covers
    # the size of this file.
    "run_info.json": (
        PathField("output_dir", raw=False),
        PathField("manifest_path", raw=False),
        PathField("video_path", "prefixed_paths", raw=True),
        PathField("video_meta.video_paths", "paths", raw=True),
        PathField("files[].path", "manifest_file", "folder", raw=False),
    ),
    # The manifest of a label revision, whose images a user gave. No digest covers
    # it.
    "manifest.json": (PathField("image_root", anchor="folder", raw=True),),
    # The raw label files that a conversion parsed to no entry.
    "empty_sources.json": (PathField("", "keys", raw=True),),
    # A training set that mosaic prepared. ``fingerprint_yolo_dataset`` leaves
    # ``path`` out.
    "data.yaml": (PathField("path", "removed", "folder", raw=False),),
}
"""The path fields of each file that is not an index, by file name."""

GIVEN_PATH_COLUMNS: Final[Mapping[str, tuple[str, ...]]] = {
    "models": ("base_model",),
    "frame_predictions": ("model",),
    "tracks": ("converter_params",),
}
"""The columns that can hold an absolute path that the user gave, by root key.

They record a reference as it was given, so no cell of them is rewritten. An export
lists an absolute path in one of them as ``outside_provenance``.
"""

type Place = Callable[[str, PathField], str]
"""Returns the text that replaces a path, from the path as it is and its field."""

type Kept = Callable[[PathField, str, KeptCell], None]
"""Told of a path that :func:`rewritten` left as it was, and why."""

_PATH_LIST: Final = TypeAdapter(list[str])
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_JSON: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_MAPPING: Final = TypeAdapter(dict[object, object])


def anchor_directory(ds: Dataset, anchor: Anchor, file: Path) -> Path:
    """The folder of *ds* that a relative path of *anchor* in *file* is read against."""
    match anchor:
        case "dataset":
            return ds.base_dir
        case "media":
            return ds.get_root("media")
        case "source":
            return ds.get_root(ds.resolve_media_root())
        case "folder":
            return file.parent


def placed_in_dataset(
    ds: Dataset,
    file: Path,
    linked: Sequence[tuple[Path, Path]] = (),
) -> Place:
    """A place for :func:`rewritten` that makes the paths inside *ds* relative.

    An absolute path inside the dataset becomes relative to its field's anchor.
    A path that is inside as it is spelled stays spelled, so that a root which is
    a link keeps its name. A relative path and a path outside the dataset stay as
    they are. A path below the target of a link that *linked* lists is inside: it
    is named below the link, unless its field names raw files. A frame file is named
    as :func:`~mosaic.core.stored_paths.manifest_file_path` names it, wherever it
    was extracted.

    Args:
        ds: The dataset.
        file: The file whose paths are placed.
        linked: The links of the dataset that lead outside it and are replaced by
            their targets, each as the real path of its target and its own path
            below ``ds.base_dir.resolve()``. The first that holds a path names it.
    """
    base = ds.base_dir.resolve()

    @cache
    def anchors(anchor: Anchor) -> tuple[Path, Path]:
        """The folder of *anchor* for a path spelled inside, and as it resolves."""
        match anchor:
            case "media":
                spelled = base / user_path(ds.roots["media"])
            case "source":
                spelled = base / user_path(ds.roots[ds.resolve_media_root()])
            case "dataset" | "folder":
                spelled = anchor_directory(ds, anchor, file)
        resolved = anchor_directory(ds, anchor, file).resolve()
        lexical = Path(os.path.normpath(spelled))
        # A root that is spelled from outside the dataset, through a link or for
        # another machine, gives no relative path to a path inside it.
        return (lexical if lexical.is_relative_to(base) else resolved, resolved)

    def place(cell: str, field: PathField) -> str:
        if field.form == "manifest_file":
            return manifest_file_path(cell)
        path = user_path(cell)
        if not path.is_absolute():
            return cell
        spelled, resolved = anchors(field.anchor)
        found = Path(os.path.normpath(path))
        anchor = spelled
        if not found.is_relative_to(base):
            found = ds.resolve_path(cell).resolve()
            if found.is_relative_to(base):
                anchor = resolved
            else:
                member = None if field.raw else _below_link(found, linked)
                if member is None:
                    return cell
                found = member
        return Path(os.path.relpath(found, anchor)).as_posix()

    return place


def _below_link(path: Path, linked: Sequence[tuple[Path, Path]]) -> Path | None:
    """*path* as it is named below the first link of *linked* whose target holds it."""
    for target, link in linked:
        if path.is_relative_to(target):
            return link / path.relative_to(target)
    return None


def yaml_mapping(text: str) -> dict[object, object] | None:
    """The mapping that *text* holds as YAML, ``None`` when it holds none.

    A user's file can raise more than a YAML error: a value of a tag that does not
    construct, or a nesting too deep.
    """
    try:
        return _MAPPING.validate_python(yaml.safe_load(text))
    except (
        yaml.YAMLError,
        ValueError,
        OverflowError,
        LookupError,
        AttributeError,
        RecursionError,
    ):
        return None


def _is_without(text: str, data: Mapping[object, object], key: str) -> bool:
    """Whether *text* parses to a mapping with every key of *data* but *key*."""
    after = yaml_mapping(text)
    return after is not None and after.keys() == data.keys() - {key}


def rewritten(
    file: Path,
    content: bytes,
    fields: Sequence[PathField],
    place: Place,
    *,
    kept: Kept | None = None,
) -> bytes | None:
    """The bytes of *file* with each path of *fields* replaced by *place*.

    The suffix of *file* says how *content* is read: ``.csv`` is an index,
    ``.json`` a document, and any other a training set's YAML file. A cell that
    holds no path to change keeps its spelling, and a document keeps its key order.

    Args:
        file: The file that *content* is of.
        content: The file's bytes.
        fields: The path columns or fields of the file.
        place: Called with each path and its field. Returns the path to write.
        kept: Told of each path that stays because it does not parse, or because it
            is a ``removed`` key that names another folder. Told once, with no
            path, of an index that lacks a column which mosaic writes.

    Returns:
        The new bytes, or ``None`` when no path changed. The file is then copied
        byte for byte.
    """
    rewrite = _Rewrite(place, kept)
    if file.suffix == ".csv":
        return rewrite.index(content, fields)
    if file.suffix == ".json":
        return rewrite.document(content, fields)
    return rewrite.yaml_file(file, content, fields)


def with_output_digests(content: bytes, digests: Mapping[str, str]) -> bytes | None:
    """The bytes of an index with the ``output_digest`` of some rows replaced.

    Args:
        content: The index's bytes.
        digests: The new digest of a row, by the row's ``abs_path`` cell.

    Returns:
        The new bytes, or ``None`` when no digest changed.
    """
    frame = index_frame_from_bytes(content)
    if "abs_path" not in frame.columns or "output_digest" not in frame.columns:
        return None
    recorded = [str(cell) for cell in frame["output_digest"]]
    updated = [
        digests.get(str(path), digest)
        for path, digest in zip(frame["abs_path"], recorded, strict=True)
    ]
    if updated == recorded:
        return None
    frame["output_digest"] = updated
    return csv_text(frame).encode("utf-8")


@dataclass(frozen=True, slots=True)
class _Rewrite:
    """One call of :func:`rewritten`: the caller's place and report."""

    place: Place
    kept: Kept | None

    def keep(self, field: PathField, cell: str, why: KeptCell) -> None:
        if self.kept is not None:
            self.kept(field, cell, why)

    def index(self, content: bytes, fields: Sequence[PathField]) -> bytes | None:
        frame = index_frame_from_bytes(content)
        columns = set(frame.columns)
        for field in fields:
            if not columns.issuperset(field.index_columns):
                if columns:
                    self.keep(field, "", "foreign_index")
                return None
        changed = False
        for field in fields:
            if field.name not in columns:
                continue
            cells = [str(cell) for cell in frame[field.name]]
            placed = [self.text(cell, field) for cell in cells]
            if placed != cells:
                frame[field.name] = placed
                changed = True
        return csv_text(frame).encode("utf-8") if changed else None

    def text(self, cell: str, field: PathField) -> str:
        """The text that replaces the string *cell* of *field*."""
        if not cell:
            return cell
        match field.form:
            case "paths":
                return self.array(cell, field, start=0 if cell.startswith("[") else -1)
            case "prefixed_paths":
                return self.array(cell, field, start=cell.find('["'))
            case "clock_source":
                return self.clock_source(cell, field)
            case "path" | "manifest_file" | "keys" | "removed":
                return self.place(cell, field)

    def array(self, cell: str, field: PathField, *, start: int) -> str:
        """*cell* with the JSON array that begins at *start*, or as one path at -1."""
        if start < 0:
            return self.place(cell, field)
        try:
            paths = _PATH_LIST.validate_json(cell[start:])
        except ValueError:
            self.keep(field, cell, "unparsed")
            return cell
        placed = [self.place(path, field) if path else path for path in paths]
        return cell if start == 0 and placed == paths else json.dumps(placed)

    def clock_source(self, cell: str, field: PathField) -> str:
        try:
            source = _JSON_OBJECT.validate_json(cell)
        except ValueError:
            self.keep(field, cell, "unparsed")
            return cell
        media = source.get("media")
        changed = False
        for record in media if isinstance(media, list) else []:
            if not isinstance(record, dict):
                continue
            path = record.get("abs_path")
            if isinstance(path, str) and path:
                placed = self.place(path, field)
                changed = changed or placed != path
                record["abs_path"] = placed
        return json.dumps(source) if changed else cell

    def document(self, content: bytes, fields: Sequence[PathField]) -> bytes | None:
        try:
            document = _JSON.validate_json(content)
        except ValueError:
            for field in fields:
                self.keep(field, "", "unparsed")
            return None
        changed = False
        for field in fields:
            if field.form != "keys":
                changed |= self.member(document, field.name.split("."), field)
            elif isinstance(document, dict):
                placed = {self.place(k, field): v for k, v in document.items()}
                changed |= list(placed) != list(document)
                document = placed
        if not changed:
            return None
        end = "\n" if content.endswith(b"\n") else ""
        return (json.dumps(document, indent=2) + end).encode("utf-8")

    def member(self, node: JsonValue, keys: list[str], field: PathField) -> bool:
        """Replace the paths that *keys* lead to below *node*, and say if one changed."""
        if not isinstance(node, dict):
            return False
        key, rest = keys[0], keys[1:]
        if key.endswith("[]"):
            items = node.get(key.removesuffix("[]"))
            listed = items if isinstance(items, list) else []
            return any([self.member(item, rest, field) for item in listed])
        if rest:
            return self.member(node.get(key), rest, field)
        value = node.get(key)
        if isinstance(value, str):
            node[key] = self.text(value, field)
        elif isinstance(value, list):
            node[key] = [
                self.place(item, field) if isinstance(item, str) and item else item
                for item in value
            ]
        return node.get(key) != value

    def yaml_file(
        self, file: Path, content: bytes, fields: Sequence[PathField]
    ) -> bytes | None:
        """*content* without the key that names *file*'s own folder.

        The key's lines are cut from the text, so that every other line keeps its
        spelling.
        """
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            for field in fields:
                self.keep(field, "", "unparsed")
            return None
        for field in fields:
            data = yaml_mapping(text)
            if data is None:
                self.keep(field, "", "unparsed")
                continue
            value = data.get(field.name)
            if not isinstance(value, str) or not value:
                continue
            path = user_path(value)
            if not path.is_absolute() or not one_file(path, file.parent):
                self.keep(field, value, "other_folder")
                continue
            # The key's line, and the indented lines that continue its value.
            line = re.compile(rf"^{re.escape(field.name)}:.*\n?(?:[ \t]+.*\n?)*", re.M)
            cut, found = line.subn("", text, count=1)
            # A cut by lines can break an anchor or take the wrong one of two keys.
            if not found or not _is_without(cut, data, field.name):
                self.keep(field, value, "unparsed")
                continue
            return cut.encode("utf-8")
        return None
