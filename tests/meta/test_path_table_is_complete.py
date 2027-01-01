"""Every index column that holds a path is in the path table.

An export rewrites the paths that the table names. A column that no one added to it
keeps the original's path in an exported dataset, so each text column of each index
is either in the table or in :data:`NOT_A_PATH` with its reason. A new column fails
here until someone decides which.
"""

from __future__ import annotations

import dataclasses
import typing
from collections.abc import Iterator, Mapping
from importlib import import_module
from typing import Final

from mosaic.core.media.facts_columns import MEDIA_INDEX_COLUMNS
from mosaic.core.pipeline.dataset_indexes import ROOT_SHAPES
from mosaic.core.pipeline.index_csv import SchemaRowBase
from mosaic.core.pipeline.media_frame import MEDIA_NUMERIC_COLUMNS
from mosaic.core.pipeline.row_families import CORE_ROW_MODULES, registered_families
from mosaic.core.pipeline.tracks_raw_index import (
    TRACKS_RAW_INDEX_COLUMNS,
    TRACKS_RAW_NUMERIC_COLUMNS,
)
from mosaic.core.project_file.path_table import (
    FILE_PATHS,
    GIVEN_PATH_COLUMNS,
    INDEX_PATHS,
)
from mosaic.tracking import register_ops

_COUNT: Final = "a count or a measure, stored as text so that it can be blank"
_DIGEST: Final = "a digest or a composition of content, which names no file"
_NAME: Final = "the name of an entry, a camera or a thing, not of a file"
_NUMBER: Final = "a number, stored as text so that it can be blank"
_TIME: Final = "a time"
_WORD: Final = "a value from a fixed set, or a version"
_REFERENCE: Final = (
    "a reference as it was given, which is identity and never rewritten. It may hold "
    "an absolute path that the user gave, which an export lists as outside_provenance"
)
_RUN: Final = "a run id, or a list of them"
_REVISION: Final = "a record of what was read, by digest and not by path"

NOT_A_PATH: Final[Mapping[str, str]] = {
    "analysis_transcode": _WORD,
    "analysis_transcode_reasons": _WORD,
    "artifact_shape": _WORD,
    "assignment_source": _WORD,
    "base_digest": _DIGEST,
    "base_model": _REFERENCE,
    "base_origin": _WORD,
    "base_run_id": _RUN,
    "body_length_px": _NUMBER,
    "builder_version": _WORD,
    "camera": _NAME,
    "camera_serial": _NAME,
    "carries_tracklets": _WORD,
    "chunk_first": _COUNT,
    "chunk_last": _COUNT,
    "class_names": _NAME,
    "clock_id": _NAME,
    "cm_per_pixel": _NUMBER,
    "codec": _WORD,
    "companions": "the names and digests of the files beside a raw file",
    "composition": _DIGEST,
    "computed_at": _TIME,
    "consumed_composition": _DIGEST,
    "consumed_frames_composition": _DIGEST,
    "consumed_input_composition": _DIGEST,
    "consumed_media_composition": _DIGEST,
    "consumed_media_scale": _DIGEST,
    "consumed_model_state": _DIGEST,
    "consumed_neighbors": _DIGEST,
    "consumed_param_runs": _RUN,
    "consumed_predictions": _REVISION,
    "consumed_roots": _NAME,
    "consumed_sets": _REVISION,
    "consumed_source_roots": _NAME,
    "consumed_summary_join": _DIGEST,
    "consumed_tracks_composition": _DIGEST,
    "content_digest": _DIGEST,
    "converter_distribution": _WORD,
    "converter_params": _REFERENCE,
    "data_fingerprint": _DIGEST,
    "derived_from": _RUN,
    "digest": _DIGEST,
    "display_group": _NAME,
    "display_name": _NAME,
    "division_rule": _WORD,
    "encoder": _WORD,
    "engine_key": _DIGEST,
    "error_px": _NUMBER,
    "exported_at": _TIME,
    "feature": _NAME,
    "feature_distribution": _WORD,
    "file_digest": _DIGEST,
    "finished_at": _TIME,
    "first_frame": _COUNT,
    "follows_gap": _WORD,
    "frame_max": _COUNT,
    "frame_min": _COUNT,
    "frame_number_offset": _NUMBER,
    "frames_method": _WORD,
    "frames_read": _COUNT,
    "frames_run_id": _RUN,
    "gpu_name": _NAME,
    "group": _NAME,
    "group_safe": _NAME,
    "height": _NUMBER,
    "held_out_sets": _REVISION,
    "identity_scheme": _WORD,
    "ids_per_frame": _COUNT,
    "key": _NAME,
    "keypoint_schema": "the keypoint names and edges, as JSON",
    "kind": _WORD,
    "known_tail_loss": _COUNT,
    "label_format": _WORD,
    "label_ids": _NAME,
    "label_kind": _WORD,
    "label_names": _NAME,
    "md5": _DIGEST,
    "media": _NAME,
    "media_composition": _DIGEST,
    "media_facts": "the measurements of a video, which hold no path",
    "media_frames": _COUNT,
    "media_type": _WORD,
    "method": _WORD,
    "model": _REFERENCE,
    "model_id": _DIGEST,
    "model_kind": _WORD,
    "model_task": _WORD,
    "model_type": _WORD,
    "mtime_iso": _TIME,
    "n_points": _COUNT,
    "n_vectors_unmatched": _COUNT,
    "name": _NAME,
    "offset_s": _NUMBER,
    "origin_ref": "a pointer into the store that wrote a revision",
    "origin_uuid": _NAME,
    "output_digest": _DIGEST,
    "pair_frames": _COUNT,
    "params_hash": _DIGEST,
    "period_s": _NUMBER,
    "placement": _WORD,
    "point_labels": _WORD,
    "pose_id": _DIGEST,
    "pose_name": _NAME,
    "prediction_runs": _RUN,
    "producer": _NAME,
    "producer_run_id": _RUN,
    "provenance": _WORD,
    "rate_hz": _NUMBER,
    "recipe_hash": _DIGEST,
    "residual_cm": _NUMBER,
    "residual_s": _NUMBER,
    "rig": _DIGEST,
    "run_id": _RUN,
    "sequence": _NAME,
    "sequence_safe": _NAME,
    "series": _NAME,
    "skipped_criteria": _WORD,
    "sleap_run_id": _RUN,
    "source_companions": "the names and digests of the files beside a source",
    "source_format": _WORD,
    "source_id": _NAME,
    "source_md5": _DIGEST,
    "source_tracks_run_id": _RUN,
    "source_video_uuid": _DIGEST,
    "src_format": _WORD,
    "start_source": _WORD,
    "start_utc": _TIME,
    "started_at": _TIME,
    "status": _WORD,
    "std_format": _WORD,
    "std_format_base": _WORD,
    "std_format_space": _WORD,
    "storage": _WORD,
    "stream": _NAME,
    "stream_transcode": _WORD,
    "stream_transcode_reasons": _WORD,
    "sync_uuid": _NAME,
    "table_columns": _NAME,
    "table_digest": _DIGEST,
    "target": _WORD,
    "tensorrt_version": _WORD,
    "tool_version": _WORD,
    "track_by": _WORD,
    "tracker": _NAME,
    "upstream": _NAME,
    "upstream_video_uuid": _DIGEST,
    "version": _WORD,
    "video_uuid": _DIGEST,
    "video_uuids": _DIGEST,
    "width": _NUMBER,
}
"""Each text column that holds no path, with what it holds."""


ROOTS_OF_A_ROW: Final[Mapping[str, tuple[str, ...]]] = {
    "ArenaLayoutRow": ("arenas",),
    "CameraFileRow": ("cameras",),
    "ClockRow": ("clocks",),
    "ConversionIndexRow": ("trex-convert",),
    "ConvertedDatasetIndexRow": ("models",),
    "EmbeddingDataIndexRow": ("models",),
    "FeatureIndexRow": ("features",),
    "FramePredictionsRow": ("frame_predictions",),
    "FrameSelectionRow": ("selections",),
    "FramesIndexRow": ("frames",),
    "LabelSeriesIndexRow": ("labels_raw",),
    "LabelsIndexRow": ("labels",),
    "LitposeIndexRow": ("litpose",),
    "LmtRebuildIndexRow": ("rebuild-lmt-events",),
    "MediaVariantRow": ("preprocess",),
    "PreparedDatasetIndexRow": ("models",),
    "ScoreRunRow": ("frame_predictions",),
    # Rows of a ``sequences.csv``, which is no index and holds no path.
    "SequenceIndexRow": (),
    "SequenceLabelRow": (),
    "SleapIndexRow": ("sleap",),
    "TRexIndexRow": ("trex",),
    "TracksIndexRow": ("tracks",),
    "TracksRawRow": ("tracks_raw", "labels_raw"),
    "TrainedModelIndexRow": ("models",),
    "UltralyticsIndexRow": ("ultralytics",),
}
"""The root keys of the indexes that each row class is written to."""

ROW_BASES: Final = frozenset({"IndexRowBase", "RunIndexRowBase", "TrackerRunRowBase"})
"""The row classes that others extend and that no index is made of."""

ROOTS_OF_A_COLUMN_LIST: Final[Mapping[str, tuple[str, ...]]] = {
    "MEDIA_INDEX_COLUMNS": ("media", "media_raw"),
    "TRACKS_RAW_INDEX_COLUMNS": ("tracks_raw", "labels_raw"),
}
"""The indexes that have no row class of their own, by their list of columns."""


def _subclasses(row_cls: type[SchemaRowBase]) -> Iterator[type[SchemaRowBase]]:
    for subclass in row_cls.__subclasses__():
        yield subclass
        yield from _subclasses(subclass)


def _row_classes() -> set[type[object]]:
    """Every row class of mosaic: the registered families and the row base's own."""
    register_ops()
    for module in CORE_ROW_MODULES:
        _ = import_module(module)
    classes: set[type[object]] = {family.row_cls for family in registered_families()}
    classes.update(_subclasses(SchemaRowBase))
    return {row_cls for row_cls in classes if row_cls.__module__.startswith("mosaic.")}


def _fields_of(row_cls: type[object]) -> list[str]:
    """The fields of the dataclass *row_cls* that can hold text."""
    assert dataclasses.is_dataclass(row_cls)
    hints = typing.get_type_hints(row_cls)
    return [
        field.name
        for field in dataclasses.fields(row_cls)
        if hints[field.name] not in (int, float, bool)
    ]


def _column_lists() -> dict[str, list[str]]:
    """The text columns of each index that has a column list."""
    return {
        "MEDIA_INDEX_COLUMNS": [
            name for name in MEDIA_INDEX_COLUMNS if name not in MEDIA_NUMERIC_COLUMNS
        ],
        "TRACKS_RAW_INDEX_COLUMNS": [
            name
            for name in TRACKS_RAW_INDEX_COLUMNS
            if name not in TRACKS_RAW_NUMERIC_COLUMNS
        ],
    }


def _text_columns() -> set[str]:
    """Each column of any index that can hold text."""
    listed = [name for names in _column_lists().values() for name in names]
    return {name for row_cls in _row_classes() for name in _fields_of(row_cls)} | set(
        listed
    )


def _declared(root: str) -> set[str]:
    return {field.name for field in INDEX_PATHS[root]}


def _unclassified_names(
    names: list[str], roots: tuple[str, ...]
) -> set[tuple[str, str]]:
    """The ``(root, name)`` pairs that neither table of *root* nor the list holds.

    A file that is no index has no roots and no table, and reads as root ``""``.
    """
    tables = {root: _declared(root) for root in roots} or {"": set[str]()}
    return {
        (root, name)
        for root, declared in tables.items()
        for name in names
        if name not in declared and name not in NOT_A_PATH
    }


def _unclassified(
    row_cls: type[object], roots: tuple[str, ...]
) -> set[tuple[str, str]]:
    return _unclassified_names(_fields_of(row_cls), roots)


def test_a_name_declared_for_another_root_fails() -> None:
    @dataclasses.dataclass
    class ReusingRow:
        data_yaml: str
        n_rows: int

    assert _unclassified(ReusingRow, ("models",)) == set()
    assert _unclassified(ReusingRow, ("tracks",)) == {("tracks", "data_yaml")}
    assert _unclassified(ReusingRow, ()) == {("", "data_yaml")}


def test_every_index_root_is_declared() -> None:
    assert set(INDEX_PATHS) == {key for key, _ in ROOT_SHAPES}
    assert all(
        "abs_path" in {field.name for field in fields}
        for fields in INDEX_PATHS.values()
    )


def test_the_scan_finds_the_row_classes_and_column_lists() -> None:
    columns = _text_columns()

    assert {"video_sources", "data_yaml", "anchors", "companions"} <= columns
    assert {"analysis_derivative_path", "sync_uuid", "table_digest"} <= columns


def test_every_row_class_names_its_indexes() -> None:
    found = {row_cls.__name__ for row_cls in _row_classes()} - ROW_BASES
    mapped = set(ROOTS_OF_A_ROW)

    assert sorted(found - mapped) == [], "add each to ROOTS_OF_A_ROW"
    assert sorted(mapped - found) == [], "no such row class"
    assert ROW_BASES <= {row_cls.__name__ for row_cls in _row_classes()}
    named = {root for roots in ROOTS_OF_A_ROW.values() for root in roots}
    assert sorted(named - set(INDEX_PATHS)) == [], "no index has these roots"


def test_every_text_column_is_declared_or_listed() -> None:
    unclassified = {
        row_cls.__name__: sorted(pairs)
        for row_cls in _row_classes()
        if row_cls.__name__ not in ROW_BASES
        if (pairs := _unclassified(row_cls, ROOTS_OF_A_ROW[row_cls.__name__]))
    }
    for listed, names in _column_lists().items():
        if pairs := _unclassified_names(names, ROOTS_OF_A_COLUMN_LIST[listed]):
            unclassified[listed] = sorted(pairs)

    assert unclassified == {}, (
        "add each column to the path table of its root in "
        "mosaic.core.project_file.path_table, or to NOT_A_PATH with what it holds"
    )


def test_each_column_of_a_given_path_is_a_reference_of_its_index() -> None:
    for root, names in GIVEN_PATH_COLUMNS.items():
        written = {
            name
            for row_cls in _row_classes()
            if root in ROOTS_OF_A_ROW.get(row_cls.__name__, ())
            for name in _fields_of(row_cls)
        }
        assert set(names) <= written
        assert [NOT_A_PATH[name] for name in names] == [_REFERENCE] * len(names)


def test_no_listed_column_is_stale() -> None:
    columns = _text_columns()
    declared = {name for root in INDEX_PATHS for name in _declared(root)}

    assert sorted(set(NOT_A_PATH) - columns) == [], "no index has these columns"
    assert sorted(set(NOT_A_PATH) & declared) == [], "these are in the path table"
    assert sorted(declared - columns) == [], "no index has these path columns"


def test_the_columns_that_name_raw_files_are_these() -> None:
    """A raw file is never named through a link, so each path says which it is."""
    raw = {
        (root, field.name)
        for root, declared in [*INDEX_PATHS.items(), *FILE_PATHS.items()]
        for field in declared
        if field.raw
    }
    by_name: dict[str, set[str]] = {}
    for root, name in raw:
        by_name.setdefault(name, set()).add(root)

    tracked = {"trex", "trex-convert", "sleap", "litpose", "ultralytics"}
    media = {"media_raw", "media", "preprocess"}
    assert by_name == {
        "abs_path": {"media_raw", "media", "tracks_raw", "labels_raw"},
        "source_path": media,
        "video_abs_path": {"frames", *tracked},
        "video_sources": {"trex"},
        "source": {"clocks"},
        "anchors": {"clocks"},
        "video_path": {"run_info.json"},
        "video_meta.video_paths": {"run_info.json"},
        "image_root": {"manifest.json"},
        "": {"empty_sources.json"},
    }
