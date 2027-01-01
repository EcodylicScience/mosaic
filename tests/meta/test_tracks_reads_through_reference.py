"""A tracks table is read and tested through its ``TableReference`` alone.

A surface that opens or tests the path of a tracks table itself answers from the
stored file, whatever its reference would answer. The check reads the syntax tree
of every module but ``core/pipeline/stored_table.py`` and
``core/pipeline/parquet_reader.py``, and each of these is a hit:

- a parquet reader that is called, unless its first argument is the name that an
  enclosing ``with <expr>.opened() as <name>`` binds;
- a parquet reader used as a value, such as an argument or an entry of a mapping;
- a file test in a function that also uses a path resolver;
- a file test on the ``path`` of a reference, directly or through a name assigned
  from it, in a function that calls one that gives a reference.

A syntax tree cannot say what a path names, so most hits read or test another
file. Each hit is listed by module, function and callee, grouped under the reason
it takes no reference. A hit that no group lists fails, and so does an entry
without a hit.

The check cannot see:

- a path that one function resolves or builds and another tests, as in
  ``resample_one_entry``, which receives the variant root;
- a file test on the ``path`` of a reference that a function receives, when it
  calls none that gives one;
- a cell tested without a resolver, such as in ``Dataset._foreign_path_indexes``;
- a reader under an alias;
- a new read in a function that is already listed for the same callee;
- a file that is opened for its bytes, as ``open_table`` and ``table_digest`` of
  ``tracking/ops/chained_tracks.py`` and ``output_digest`` do;
- the path of a reference handed to a helper that is listed;
- a name that ``opened()`` binds and the block then assigns again.

The stand-in test, ``tests/core/pipeline/test_stored_table_reads.py``, covers the
first two of these for the surfaces it names.
"""

from __future__ import annotations

import ast
import inspect
from collections.abc import Iterator, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from functools import cache
from typing import Final

import pytest

from mosaic.core.pipeline import parquet_reader
from mosaic.core.pipeline.graph.resolve import op_class_for_kind
from mosaic.core.pipeline.ops import OPS
from tests.helpers import (
    REFUSING_OPENERS,
    SOURCE_ROOT,
    is_third_party_source,
    name_of,
    root_name,
    source_tree,
)

EXEMPT_MODULES: Final = frozenset(
    {"core/pipeline/stored_table.py", "core/pipeline/parquet_reader.py"}
)
"""The reference and the readers it wraps."""

READERS: Final = frozenset(
    {
        "read_parquet",
        "read_table",
        "scan_parquet",
        "read_schema",
        "read_metadata",
        "ParquetFile",
        "ParquetDataset",
        "read_parquet_table",
        "read_parquet_table_columns",
        "parse_footer",
        "read_footer",
        "read_parquet_column_names",
        "read_planned_columns",
        "read_head",
        "read_distinct",
        "summarize_numeric_columns",
        "iter_column_batches",
        "decoded_bytes",
        "output_n_rows",
        "parquet_is_readable",
        "values_digest",
        "buffer_column_names",
        "read_buffer_columns",
    }
)
RESOLVERS: Final = frozenset(
    {
        "resolve_path",
        "resolve_paths",
        "resolved_stored_path",
        "tracks_table_path",
        "tracks_variant_root",
    }
)
"""The functions that give the path of a stored file."""
FILE_TESTS: Final = frozenset({"exists", "is_file", "isfile", "lexists", "stat"})
REFERENCE_SOURCES: Final = frozenset(
    {
        "row_tables",
        "row_table",
        "located_row_table",
        "_located_table",
        "located_table",
        "_scoped_tables",
    }
)
"""The functions that give the reference to a tracks table."""


@dataclass(frozen=True, slots=True, order=True)
class Site:
    """A hit, as the allow-list names it.

    Attributes:
        module: The module, relative to the package root.
        function: The function or ``Class.method``, with everything nested in it,
            or the name that a module-level assignment binds.
        callee: The reader or the file test. ``value of <reader>`` for a reader
            that is not called, and ``path.<test>`` for a file test on the
            ``path`` of a reference.
    """

    module: str
    function: str
    callee: str

    def __str__(self) -> str:
        return f"{self.module}: {self.function}: {self.callee}"


@dataclass(frozen=True, slots=True)
class Group:
    """The hits that take no reference for one reason."""

    reason: str
    sites: tuple[Site, ...]


def _scopes(
    body: Sequence[ast.stmt], prefix: str = ""
) -> Iterator[tuple[str, ast.stmt]]:
    """Each statement of a module or a class body, under the name of its hits."""
    for statement in body:
        match statement:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                yield prefix + name, statement
            case ast.ClassDef(name=name, body=members):
                yield from _scopes(members, f"{prefix}{name}.")
            case (
                ast.Assign(targets=[ast.Name(id=name)])
                | ast.AnnAssign(target=ast.Name(id=name))
            ):
                yield prefix + name, statement
            case _:
                yield prefix.removesuffix(".") or "<module>", statement


def _annotation(node: ast.AST) -> ast.expr | None:
    match node:
        case ast.arg(annotation=annotation) | ast.AnnAssign(annotation=annotation):
            return annotation
        case ast.FunctionDef(returns=returns) | ast.AsyncFunctionDef(returns=returns):
            return returns
        case _:
            return None


def _nodes(
    node: ast.AST, opened: frozenset[str]
) -> Iterator[tuple[ast.AST, frozenset[str]]]:
    """*node* and every node under it, annotations excepted.

    Each comes with the names that an enclosing ``with <expr>.opened() as <name>``
    binds. A nested function starts with none, as it can run after the block.
    """
    yield node, opened
    if isinstance(node, (ast.With, ast.AsyncWith)):
        for item in node.items:
            yield from _nodes(item.context_expr, opened)
            if isinstance(item.optional_vars, ast.Name):
                match item.context_expr:
                    case ast.Call(func=ast.Attribute(attr="opened")):
                        opened = opened | {item.optional_vars.id}
                    case _:
                        opened = opened - {item.optional_vars.id}
        for statement in node.body:
            yield from _nodes(statement, opened)
        return
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
        opened = frozenset()
    annotation = _annotation(node)
    for child in ast.iter_child_nodes(node):
        if child is not annotation:
            yield from _nodes(child, opened)


def _reads_an_opened_path(call: ast.Call, opened: frozenset[str]) -> bool:
    match call.args:
        case [ast.Name(id=name), *_]:
            return name in opened
        case _:
            return False


def _subjects(test: ast.Call) -> list[ast.expr]:
    """What a file test asks about: its receiver, or its arguments under ``os``."""
    match test.func:
        case ast.Attribute(value=receiver) if root_name(receiver) != "os":
            return [receiver]
        case _:
            return [*test.args, *(keyword.value for keyword in test.keywords)]


def _holds_a_path(node: ast.expr, named: frozenset[str]) -> bool:
    """Whether *node* reads a ``path`` attribute, or a name assigned from one."""
    return any(
        (
            isinstance(part, ast.Attribute)
            and part.attr == "path"
            and root_name(part) != "os"
        )
        or (isinstance(part, ast.Name) and part.id in named)
        for part in ast.walk(node)
    )


def _names_from_a_path(nodes: Sequence[ast.AST]) -> frozenset[str]:
    """The names that *nodes* assign from the ``path`` of something."""
    bindings: list[tuple[ast.expr, ast.expr]] = []
    for node in nodes:
        match node:
            case ast.Assign(targets=targets, value=value):
                bindings.extend((target, value) for target in targets)
            case ast.AnnAssign(target=target, value=ast.expr() as value):
                bindings.append((target, value))
            case ast.NamedExpr(target=target, value=value):
                bindings.append((target, value))
            case (
                ast.For(target=target, iter=value)
                | ast.comprehension(target=target, iter=value)
            ):
                bindings.append((target, value))
            case _:
                pass
    named: frozenset[str] = frozenset()
    while True:
        found = named | {
            part.id
            for target, value in bindings
            if _holds_a_path(value, named)
            for part in ast.walk(target)
            if isinstance(part, ast.Name)
        }
        if found == named:
            return named
        named = found


def _callees_in(statement: ast.stmt) -> Iterator[str]:
    """The callee of each hit in *statement*, by the rules in the module docstring."""
    walked = list(_nodes(statement, frozenset()))
    nodes = [node for node, _ in walked]
    calls = [node for node in nodes if isinstance(node, ast.Call)]
    called = {id(call.func) for call in calls}
    for node, opened in walked:
        if isinstance(node, ast.Call):
            name = name_of(node.func)
            if name in READERS and not _reads_an_opened_path(node, opened):
                yield name
    loaded = [
        (node, name_of(node))
        for node in nodes
        if isinstance(node, (ast.Name, ast.Attribute))
        and isinstance(node.ctx, ast.Load)
    ]
    for node, name in loaded:
        if name in READERS and id(node) not in called:
            yield f"value of {name}"
    tests = [
        (call, name) for call in calls if (name := name_of(call.func)) in FILE_TESTS
    ]
    if any(name in RESOLVERS for _, name in loaded):
        yield from (name for _, name in tests)
    if any(name_of(call.func) in REFERENCE_SOURCES for call in calls):
        named = _names_from_a_path(nodes)
        for call, name in tests:
            if any(_holds_a_path(subject, named) for subject in _subjects(call)):
                yield f"path.{name}"


def sites_of(module: str, tree: ast.Module) -> set[Site]:
    """The hits of the module *tree*, listed or not."""
    return {
        Site(module, function, callee)
        for function, statement in _scopes(tree.body)
        for callee in _callees_in(statement)
    }


@cache
def sites_in_tree() -> frozenset[Site]:
    """The hits of every module of the package but the exempt ones."""
    found: set[Site] = set()
    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        module = path.relative_to(SOURCE_ROOT).as_posix()
        if module in EXEMPT_MODULES or is_third_party_source(path, SOURCE_ROOT):
            continue
        found |= sites_of(module, source_tree(path))
    return frozenset(found)


def compare(found: AbstractSet[Site], allowed: Sequence[Group]) -> list[str]:
    """A line for each hit that no group lists, and for each entry without a hit."""
    listed = {site for group in allowed for site in group.sites}
    return [
        *(f"reads or tests a path: {site}" for site in sorted(found - listed)),
        *(f"listed, and no longer a hit: {site}" for site in sorted(listed - found)),
    ]


def _in(module: str, *hits: str) -> tuple[Site, ...]:
    """The sites of *module*, each given as ``<function>: <callee>``."""
    return tuple(Site(module, *hit.split(": ")) for hit in hits)


ALLOWED: Final[tuple[Group, ...]] = (
    Group(
        "A labels or label-series row names an npz file or a series payload, never "
        "a tracks table.",
        (
            *_in(
                "core/dataset.py",
                "Dataset._label_file: exists",
                "Dataset.load_id_labels: exists",
            ),
            *_in(
                "core/pipeline/inventory/label_series.py",
                "label_series_records: is_file",
            ),
            *_in("core/pipeline/inventory/scan.py", "_label_files_on_disk: exists"),
            *_in(
                "core/pipeline/label_series_index.py",
                "carried_series_digests: stat",
                "resolve_series_refs: is_file",
                "write_series_revision: is_file",
                "write_series_revision: stat",
            ),
            *_in("core/pipeline/labels_content.py", "authored_labels_digest: exists"),
            *_in("core/pipeline/labels_migration.py", "revert_labels: exists"),
            *_in(
                "core/pipeline/labels_source.py", "ResolvedLabelsSource.lookup: exists"
            ),
            *_in("tracking/training_provenance.py", "_consumed: is_file"),
        ),
    ),
    Group(
        "A rule over every index, tracks included, about the files that rows name.",
        (
            *_in(
                "core/dataset.py",
                "Dataset._reindex: exists",
                "Dataset.reindex_features: exists",
            ),
        ),
    ),
    Group(
        "A check of a row's file that serves selections and predictions.",
        _in(
            "core/pipeline/index_csv.py",
            "finished_row_file: is_file",
            "row_file_exists: is_file",
        ),
    ),
    Group(
        "Judges a feature result, which is always a stored file.",
        _in("core/pipeline/index.py", "DriftReads._input_holds_no_rows: exists")
        + _in("core/pipeline/index.py", "DriftReads.output_footer: read_footer")
        + _in(
            "core/pipeline/track_universe.py",
            "carries_z: read_parquet_column_names",
            "is_track_shaped: read_parquet_column_names",
        ),
    ),
    Group(
        "Refuses a row that is converted when it is read.",
        tuple(Site(*opener) for opener in REFUSING_OPENERS),
    ),
    Group(
        "A writer or a repair that measures, publishes, moves or deletes a stored file.",
        (
            *_in("core/dataset.py", "Dataset._unlink_tracks_tables: stat"),
            *_in("core/pipeline/delete_set.py", "_apply: exists"),
            *_in(
                "core/pipeline/reconcile_features.py",
                "FeatureReconciler._finish_move: exists",
            ),
            *_in(
                "core/pipeline/reconcile_moves.py",
                "drop_rows_of_deleted_target: exists",
                "target_rows: exists",
            ),
            *_in(
                "core/pipeline/reconcile_variants.py",
                "_VariantReconciler._finish_move: exists",
            ),
            *_in(
                "core/pipeline/staged_tables.py", "staged_table_digest: values_digest"
            ),
            *_in(
                "core/pipeline/tracks_index.py",
                "_digest_or_blank: values_digest",
                "backfill_table_digests: values_digest",
                "count_keypoints: read_parquet_column_names",
                "frame_extent: read_parquet_table_columns",
                "frame_measures: read_parquet_column_names",
                "frame_measures: read_parquet_table_columns",
                "index_tracks_variant: is_file",
                "measure_table: read_footer",
                "index_tracks_variant: read_footer",
                "index_tracks_variant: read_parquet",
                "index_tracks_variant: values_digest",
            ),
            *_in("tracking/common/bridge.py", "readable_tracks_table: read_parquet"),
            *_in(
                "tracking/litpose/dataset_runs.py",
                "_frames_read_of_table: read_parquet",
                "bridge_csv_to_tracks: exists",
            ),
            *_in("tracking/ops/assign_arenas.py", "AssignArenasOp.run: exists"),
            *_in(
                "tracking/ops/assign_identities.py",
                "AssignIdentitiesOp.run: exists",
            ),
            *_in("tracking/reconcile_runs.py", "TrackingReconciler._finish: exists"),
            *_in("tracking/sleap/dataset_runs.py", "_reusable_table: exists"),
            *_in("tracking/trex/dataset_runs.py", "bridge_npz_to_tracks: exists"),
            *_in(
                "tracking/ultralytics_track/dataset_runs.py",
                "_distinct_track_ids_of: read_parquet",
                "bridge_predictions_to_tracks: exists",
            ),
        ),
    ),
    Group(
        "A clock payload, which is parsed from the bytes that were digested.",
        _in("core/pipeline/clock_index.py", "_payload_table: read_buffer_columns"),
    ),
    Group(
        "A file of the clocks root, read for its columns to tell a payload from a "
        "file that mosaic did not write.",
        _in("core/pipeline/clock_index.py", "is_clock_payload: buffer_column_names"),
    ),
    Group(
        "A feature's result or state read outside a manifest, never a tracks row.",
        (
            *_in(
                "behavior/feature_library/classifier_common.py",
                "fold_table_categories: read_parquet",
                "member_column_sets: read_footer",
                "read_fold_table: read_parquet",
                "read_thresholds: read_parquet",
            ),
            *_in(
                "behavior/feature_library/extract_labeled_templates.py",
                "ExtractLabeledTemplates.load_state: read_parquet",
            ),
            *_in(
                "behavior/feature_library/extract_templates.py",
                "ExtractTemplates.load_state: read_parquet",
            ),
            *_in(
                "behavior/feature_library/feral_feature.py",
                "FeralFeature.load_state: exists",
                "entries_with_empty_crop_table: output_n_rows",
            ),
            *_in(
                "behavior/feature_library/fit_label_map.py",
                "read_label_map: read_parquet",
            ),
            *_in(
                "behavior/feature_library/global_scaler.py",
                "GlobalScaler.load_state: read_parquet",
            ),
            *_in(
                "behavior/feature_library/helpers.py", "_provenance_rows: read_parquet"
            ),
            *_in(
                "behavior/feature_library/hidra_feature.py",
                "HidraFeature.apply: read_parquet",
            ),
            *_in(
                "behavior/feature_library/label_statistics.py",
                "LabelStatistics._column_values: read_parquet_column_names",
                "LabelStatistics._column_values: read_parquet_table_columns",
            ),
            *_in(
                "behavior/feature_library/local_order_metrics.py",
                "LocalOrderMetrics._resolve_radius: read_parquet",
            ),
            *_in(
                "behavior/feature_library/orientation_relative.py",
                "OrientationRelativeFeature._scale_for: read_parquet",
            ),
            *_in(
                "behavior/feature_library/probability_ensemble.py",
                "ProbabilityEnsembleFeature._with_categories: read_footer",
            ),
            *_in(
                "behavior/feature_library/scale_to_bl.py",
                "ScaleToBodyLength._length_for: read_parquet",
            ),
            *_in(
                "behavior/feature_library/smooth_probabilities.py",
                "SmoothProbabilitiesFeature.load_state: read_parquet",
            ),
            *_in(
                "behavior/visualization_library/data_loading.py",
                "drawn_label_values: read_distinct",
                "drawn_label_values: read_footer",
                "load_tracks_and_labels: read_parquet",
            ),
            *_in(
                "behavior/visualization_library/helpers.py",
                "named_files_exist: read_distinct",
                "named_files_exist: read_footer",
            ),
            *_in(
                "core/pipeline/definitions/fit_run.py",
                "read_run_references: exists",
            ),
            *_in("core/pipeline/graph/score.py", "run_group_scores: read_parquet"),
            *_in("core/pipeline/graph/step.py", "_holds_rows: output_n_rows"),
            *_in(
                "core/pipeline/loading.py",
                "build_nn_lookup: read_parquet",
                "build_nn_lookup: read_parquet_column_names",
            ),
            *_in(
                "core/pipeline/run.py",
                "_build_result_lookup: exists",
                "_run_feature_impl: output_n_rows",
                "_serve_linked_entries: is_file",
            ),
            *_in(
                "core/pipeline/run_matrix.py",
                "_plan: read_footer",
                "_read: iter_column_batches",
                "_rows_returned: iter_column_batches",
                "_run_outputs: exists",
                "run_key_columns: read_footer",
            ),
            *_in(
                "core/pipeline/run_tables.py",
                "load_run_table: decoded_bytes",
                "load_run_table: read_footer",
                "load_run_table: read_parquet",
            ),
            *_in(
                "core/pipeline/verify.py",
                "_FRAME_READERS: value of read_parquet",
                "_stored_outputs: exists",
                "_verify_fit: read_parquet",
                "_verify_scores: read_parquet",
            ),
        ),
    ),
    Group(
        "Another file: an artifact, an appearance table, a predictions table, a "
        "frame selection or a media variant.",
        (
            *_in(
                "behavior/feature_library/xgboost_feature.py",
                "XgboostFeature.memory_need: iter_column_batches",
                "XgboostFeature.memory_need: read_footer",
            ),
            *_in("behavior/label_library/predictions_table.py", "_read: read_parquet"),
            *_in(
                "core/pipeline/_loaders.py",
                "load_from_spec: read_parquet",
                "load_from_spec: read_parquet_column_names",
            ),
            *_in(
                "core/pipeline/appearance.py",
                "read_appearance_dim: read_parquet_column_names",
                "read_appearance_file: read_parquet_table",
            ),
            *_in("core/pipeline/models.py", "finished_artifact: exists"),
            *_in("core/pipeline/transcode.py", "_names_recipe_output: is_file"),
            *_in("core/pipeline/variant_source.py", "VariantLookup.resolve: is_file"),
            *_in(
                "tracking/frame_extraction/selection_index.py",
                "run_selected_frames: read_parquet",
            ),
            *_in(
                "tracking/frame_predictions/read.py", "read_score_frames: read_parquet"
            ),
            *_in(
                "tracking/ops/assign_identities.py",
                "_read_appearance: read_parquet_table",
            ),
        ),
    ),
    Group(
        "A run directory or a tool's own output, named by a run index or by the "
        "tool and not by a tracks row.",
        (
            *_in("core/dataset.py", "Dataset._pinned_conversions: exists"),
            *_in("core/pipeline/inventory/_runs.py", "keyed_run_records: exists"),
            *_in("tracking/common/entry.py", "reusable_output: exists"),
            *_in("tracking/common/index.py", "tracker_run_records: exists"),
            *_in(
                "tracking/frame_predictions/index.py",
                "score_run_is_complete: is_file",
            ),
            *_in("tracking/ops/_common.py", "resolve_training_data: exists"),
            *_in(
                "tracking/ops/infer.py",
                "InferPointsOp.run: read_parquet",
                "InferPoseOp.run: read_parquet",
            ),
            *_in(
                "tracking/ops/prepare_embedding.py",
                "_changed_predictions: stat",
                "_source_entries: is_file",
            ),
            *_in(
                "tracking/pose_training/ultralytics_infer.py",
                "_predict_frames: read_parquet",
            ),
            *_in("tracking/trex/dataset_runs.py", "_listed_clips: exists"),
        ),
    ),
    Group(
        "The raw input of a converter, or the index that lists it.",
        (
            *_in("core/track_library/ultralytics_tracks.py", "_read_raw: read_parquet"),
            *_in("tracking/ops/convert.py", "ConvertPointsOp.plan_identity: exists"),
        ),
    ),
    Group(
        "A reader wrapper, or the check of a staged file.",
        _in(
            "core/pipeline/writers.py",
            "default_check_output: read_table",
            "read_parquet_table: read_parquet",
            "read_parquet_table_columns: read_parquet",
        ),
    ),
    Group(
        "Resolves the path that mosaic-api hands it, with no row to make a "
        "reference from.",
        _in("core/pipeline/tracks_index.py", "tracks_row_table: is_file"),
    ),
)


def _planted(source: str) -> set[str]:
    """The callees that the scan finds in the planted *source*."""
    return {
        f"{site.function}: {site.callee}"
        for site in sites_of("planted.py", ast.parse(source))
    }


def _function(body: str) -> str:
    indented = "".join(f"    {line}\n" for line in body.splitlines())
    return f"def surface(ds, row, opened, table):\n{indented}"


_PLANTED_CALLS: Final = (
    "read_parquet",
    "read_table",
    "scan_parquet",
    "read_schema",
    "read_metadata",
    "ParquetFile",
    "ParquetDataset",
    "read_parquet_table",
    "read_parquet_table_columns",
)
"""The readers of the libraries and of ``writers.py``, each planted as a call."""

_PLANTED_SOURCES: Final = (
    "row_tables",
    "row_table",
    "located_row_table",
    "_located_table",
    "located_table",
)
"""Each function that gives a reference, spelled out so that dropping one fails."""

PLANTED_HITS: Final[dict[str, tuple[str, set[str]]]] = {
    "a direct read": (
        "pd.read_parquet(table.path)",
        {"surface: read_parquet"},
    ),
    "a read of a path that another context manager binds": (
        "with held(table) as path:\n    pd.read_parquet(path)",
        {"surface: read_parquet"},
    ),
    "a read of another name under opened": (
        "with table.opened() as path:\n    read_footer(other)",
        {"surface: read_footer"},
    ),
    "a read after the block of opened": (
        "with table.opened() as path:\n    pass\nread_footer(path)",
        {"surface: read_footer"},
    ),
    **{
        f"a call of {reader}": (f"{reader}(table.path)", {f"surface: {reader}"})
        for reader in _PLANTED_CALLS
    },
    "a reader handed to a method": (
        "opened.read(read_parquet_table)",
        {"surface: value of read_parquet_table"},
    ),
    "a mapping whose value is a reader": (
        "readers = {'parquet': pd.read_parquet}",
        {"surface: value of read_parquet"},
    ),
    "a read in a nested function": (
        "def later():\n    return pq.read_table(table.path)\nreturn later",
        {"surface: read_table"},
    ),
    **{
        f"a resolved path and {test}": (
            f"path = ds.resolve_path(row['abs_path'])\npath.{test}()",
            {f"surface: {test}"},
        )
        for test in ("exists", "is_file", "stat")
    },
    "a resolved path and os.path.isfile": (
        "path = ds.resolve_paths([row])\nos.path.isfile(path)",
        {"surface: isfile"},
    ),
    "a resolved path and os.path.lexists": (
        "path = resolved_stored_path(row)\nos.path.lexists(path)",
        {"surface: lexists"},
    ),
    **{
        f"the path that {builder} gives and {test}": (
            f"path = {builder}(ds, 'variant')\npath.{test}()",
            {f"surface: {test}"},
        )
        for builder, test in (
            ("tracks_table_path", "exists"),
            ("tracks_variant_root", "is_file"),
        )
    },
    **{
        f"the path of {source}, tested": (
            f"found = {source}(ds, row)\nfound.path.exists()",
            {"surface: path.exists"},
        )
        for source in _PLANTED_SOURCES
    },
    **{
        f"the path of {source}, tested through a name": (
            f"found = {source}(ds, row)\npath = found.path\nos.path.isfile(path)",
            {"surface: path.isfile"},
        )
        for source in _PLANTED_SOURCES
    },
}

PLANTED_PASSES: Final[dict[str, str]] = {
    "a read under opened": (
        "with table.opened() as path:\n    pd.read_parquet(path, columns=['id'])"
    ),
    "a file test of the reference": "found = row_table(ds, row)\nfound.exists()",
    "a file test without a resolver": "row.exists()",
    "a resolver without a file test": "ds.resolve_path(row['abs_path'])",
    "a reader named in an annotation": "handle: pq.ParquetFile",
}


@pytest.mark.parametrize(
    ("body", "expected"), PLANTED_HITS.values(), ids=PLANTED_HITS.keys()
)
def test_a_planted_violation_is_a_hit(body: str, expected: set[str]) -> None:
    assert _planted(_function(body)) == expected


@pytest.mark.parametrize("body", PLANTED_PASSES.values(), ids=PLANTED_PASSES.keys())
def test_a_planted_use_of_the_reference_passes(body: str) -> None:
    assert _planted(_function(body)) == set()


@pytest.mark.parametrize(
    "name",
    [
        name
        for name in parquet_reader.__all__
        if inspect.isfunction(getattr(parquet_reader, name))
        and name not in {"empty_frame", "memoized_footers", "release_arrow_memory"}
    ],
)
def test_every_function_of_the_parquet_reader_counts_as_a_reader(name: str) -> None:
    assert name in READERS


def test_a_hit_is_named_after_its_method_or_its_module_level_name() -> None:
    source = (
        "class Op:\n    def run(self):\n        read_footer(self.path)\n"
        "READERS = {'x': pd.read_parquet}\n"
    )

    assert _planted(source) == {"Op.run: read_footer", "READERS: value of read_parquet"}


def test_an_unlisted_hit_and_a_stale_entry_both_fail() -> None:
    listed = Site("core/gone.py", "surface", "read_parquet")
    found = Site("core/new.py", "surface", "exists")

    complaints = compare({found}, [Group("a reason", (listed,))])

    assert [line for line in complaints if str(found) in line]
    assert [line for line in complaints if str(listed) in line]
    assert len(complaints) == 2


def test_no_group_lists_a_site_twice() -> None:
    listed = [site for group in ALLOWED for site in group.sites]

    assert len(listed) == len(set(listed))


def test_every_hit_is_listed_and_every_entry_is_a_hit() -> None:
    assert compare(sites_in_tree(), ALLOWED) == []


def test_every_op_that_refuses_a_source_row_tells_a_plan_that_it_opens_files() -> None:
    """A plan asks ``Op.opens_tracks_files`` and runs no op to learn it."""
    _ = op_class_for_kind("convert-tracks")
    modules = {
        module
        for module, _, _ in REFUSING_OPENERS
        if module.startswith("tracking/ops/")
    }
    found = {
        cls.__module__: "opens_tracks_files" in vars(cls)
        for cls in OPS.values()
        if cls.__module__.removeprefix("mosaic.").replace(".", "/") + ".py" in modules
    }

    assert len(found) == len(modules)
    assert all(found.values()), found


def test_the_columns_of_a_reference_are_named_in_the_tracks_index_alone() -> None:
    """A caller narrows a frame with ``rows_with_tables`` and never lists them."""
    naming = {
        path.relative_to(SOURCE_ROOT).as_posix()
        for path in sorted(SOURCE_ROOT.rglob("*.py"))
        if not is_third_party_source(path, SOURCE_ROOT)
        and any(
            (isinstance(node, ast.alias) and node.name == "ROW_TABLE_COLUMNS")
            or (
                isinstance(node, (ast.Name, ast.Attribute))
                and name_of(node) == "ROW_TABLE_COLUMNS"
            )
            for node in ast.walk(source_tree(path))
        )
    }

    assert naming == {"core/pipeline/tracks_index.py"}
