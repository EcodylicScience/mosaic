"""Every write of an index file goes through ``write_index_file``.

``write_index_file`` (``core/pipeline/index_commit.py``) is the one function that
replaces an index file. It takes the index's lock, hands the current rows to its
caller's ``build`` callback and writes the result atomically. A second place that
renames, copies or ``to_csv``-es onto an index path would write without the lock
or without the atomic rename, and would be invisible to anything that later
records what a write changed.

The check reads each module's syntax tree and matches the calls that can write or
replace a file, and the calls that take an index lock. The tracks-table check of
``tests/core/pipeline/test_tracks_table_atomicity.py`` is its model. A two-argument
``rename`` or ``link`` on any receiver, such as the shared-file view's, counts too,
with its second argument as the target, as does a call of ``move_into_place``. A matched call outside ``index_commit.py``
and ``generations.py`` is allowed only when it is listed here, by module, enclosing
function, callee and the text of its target, with the number of such calls and the
kind of non-index file it writes. An index path is never listed as a write target. A
new unlisted call fails, and so does a listed call that is gone or that occurs a
different number of times.

A syntax tree cannot say what a target holds. The listing is the review: whoever
adds a call lists it and names what it writes.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

import mosaic
from tests.helpers import is_third_party_source, name_of

ROOT: Final = Path(mosaic.__file__).parent

EXEMPT_MODULES: Final = frozenset(
    {"core/pipeline/index_commit.py", "core/pipeline/generations.py"}
)

ATOMIC_CALLEES: Final = frozenset({"atomic_write", "atomic_write_digested"})
ATOMIC_WRITERS: Final = frozenset(
    {*ATOMIC_CALLEES, "write_parquet_atomic", "write_parquet_digested"}
)
LOCK_CALLEES: Final = frozenset(
    {"index_lock", "index_lock_unless_dry_run", "_index_write_lock"}
)
MOVE_CALLEES: Final = frozenset({"os.replace", "os.rename", "shutil.move"})
PUBLISH_CALLEE: Final = "move_into_place"
MODE_TEXT: Final = re.compile(r"[rwxabt+]+")
WRITE_MODE_LETTERS: Final = frozenset("wax+")


@dataclass(frozen=True, slots=True)
class Site:
    """A matched call, as the allow-list keys it."""

    module: str
    function: str
    callee: str
    target: str

    def __str__(self) -> str:
        return f"{self.module}: {self.function}: {self.callee}({self.target})"


@dataclass(frozen=True, slots=True)
class Allowed:
    """How many calls a site holds, and what they write."""

    count: int
    kind: str


def _is_address(node: ast.expr) -> bool:
    """Whether *node* is a string constant that is no mode, such as a URL."""
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and MODE_TEXT.fullmatch(node.value) is None
    )


def _writes_through_mode(mode: ast.expr | None) -> bool:
    """Whether *mode* opens for writing: a mode with ``w``, ``a``, ``x`` or ``+``.

    A mode that is not a constant counts as a write.
    """
    if mode is None:
        return False
    if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
        return bool(WRITE_MODE_LETTERS & set(mode.value))
    return True


def _keyword(node: ast.Call, name: str) -> ast.expr | None:
    for keyword in node.keywords:
        if keyword.arg == name:
            return keyword.value
    return None


def _first(node: ast.Call) -> ast.expr | None:
    return node.args[0] if node.args else None


def _match(node: ast.Call) -> tuple[str, ast.expr | None] | None:
    """The callee name and target expression of *node*, or ``None`` when it is no match."""
    function = node.func
    if isinstance(function, ast.Name):
        name = function.id
        if name in ATOMIC_CALLEES or name in LOCK_CALLEES:
            return name, _first(node)
        if name == PUBLISH_CALLEE:
            return name, node.args[1] if len(node.args) > 1 else None
        if name == "open":
            mode = _keyword(node, "mode")
            if mode is None and len(node.args) > 1:
                mode = node.args[1]
            if _writes_through_mode(mode):
                return "open", _first(node)
        return None
    if not isinstance(function, ast.Attribute):
        return None
    attribute, receiver = function.attr, function.value
    if isinstance(receiver, ast.Name) and f"{receiver.id}.{attribute}" in MOVE_CALLEES:
        second = node.args[1] if len(node.args) > 1 else None
        return f"{receiver.id}.{attribute}", second
    if attribute in ATOMIC_CALLEES or attribute in LOCK_CALLEES:
        return attribute, _first(node)
    if attribute == "to_csv":
        return ".to_csv", _first(node)
    if attribute in ("write_text", "write_bytes"):
        return f".{attribute}", receiver
    if attribute in ("replace", "rename") and len(node.args) == 1 and not node.keywords:
        return f".{attribute}", receiver
    if attribute in ("rename", "link") and len(node.args) == 2 and not node.keywords:
        return f".{attribute}", node.args[1]
    if attribute == "open" and not (
        isinstance(receiver, ast.Name) and receiver.id == "os"
    ):
        mode = _keyword(node, "mode")
        first = _first(node)
        if mode is None and first is not None:
            if _is_address(first):
                mode = node.args[1] if len(node.args) > 1 else None
            else:
                mode = first
        if _writes_through_mode(mode):
            return ".open", receiver
    return None


def _walk(
    node: ast.AST, scope: tuple[str, ...], covered: bool, module: str
) -> Iterable[Site]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        scope = (*scope, node.name)
    if isinstance(node, ast.Call):
        matched = None if covered else _match(node)
        if matched is not None:
            callee, target = matched
            text = "" if target is None else ast.unparse(target)
            yield Site(module, ".".join(scope) or "<module>", callee, text)
        inside = covered or name_of(node.func) in ATOMIC_WRITERS
        yield from _walk(node.func, scope, covered, module)
        for argument in [*node.args, *(keyword.value for keyword in node.keywords)]:
            yield from _walk(argument, scope, inside, module)
        return
    for child in ast.iter_child_nodes(node):
        yield from _walk(child, scope, covered, module)


def sites_in(source: str, module: str) -> list[Site]:
    """The matched calls of *source*, in source order, as *module*'s sites.

    A call lexically inside the arguments of an ``atomic_write``,
    ``atomic_write_digested``, ``write_parquet_atomic`` or ``write_parquet_digested``
    call writes that call's temporary file, and is not matched on its own.
    """
    return list(_walk(ast.parse(source), (), False, module))


def violations(found: Counter[Site], allowed: Mapping[Site, Allowed]) -> list[str]:
    """What differs between the calls *found* and the allow-list."""
    problems: list[str] = []
    for site, number in sorted(found.items(), key=lambda item: str(item[0])):
        entry = allowed.get(site)
        if entry is None:
            problems.append(f"not listed: {site} x{number}")
        elif entry.count != number:
            problems.append(f"listed {entry.count}, found {number}: {site}")
    for site in sorted(set(allowed) - set(found), key=str):
        problems.append(f"listed and gone: {site}")
    return problems


def tree_sites() -> tuple[Counter[Site], set[str]]:
    """The matched calls of ``src/mosaic`` outside the exempt modules, and the modules read."""
    found: Counter[Site] = Counter()
    read: set[str] = set()
    for source in sorted(ROOT.rglob("*.py")):
        if is_third_party_source(source, ROOT):
            continue
        module = source.relative_to(ROOT).as_posix()
        read.add(module)
        if module in EXEMPT_MODULES:
            continue
        found.update(sites_in(source.read_text(encoding="utf-8"), module))
    return found, read


def _listing(table: str, kind: str | None = None) -> dict[Site, Allowed]:
    """Parse *table*: a line per site, fields separated by ``" | "``.

    A line gives the module, the enclosing function, the callee, the target text,
    the kind of file written (unless *kind* is given for the whole table) and,
    when more than one call has the same key, their number.
    """
    listing: dict[Site, Allowed] = {}
    for line in table.strip().splitlines():
        fields = [field.strip() for field in line.split(" | ")]
        module, function, callee, target = fields[:4]
        rest = fields[4:]
        what = kind if kind is not None else rest.pop(0)
        count = int(rest.pop(0)) if rest else 1
        assert not rest, line
        site = Site(module, function, callee, target)
        assert site not in listing, f"listed twice: {line}"
        listing[site] = Allowed(count, what)
    return listing


# The files that mosaic writes outside an index, and the locks it takes on files
# that are not indexes, by what each is. A write of an index file is never listed:
# it goes through ``write_index_file``.
_FILE_SITES: Final = _listing(
    """
    agent/__init__.py | _write | .write_text | path | an installed server entry or a dataset manifest of the agent adapter | 2
    agent/desktop.py | install_desktop_server | atomic_write | target | an installed server entry or a dataset manifest of the agent adapter
    agent/desktop.py | install_desktop_server.fill | .write_text | temporary | an installed server entry or a dataset manifest of the agent adapter
    agent/mcp/local.py | LocalBackend._create_dataset | .open | manifest | an installed server entry or a dataset manifest of the agent adapter
    behavior/feature_library/calibrate_probabilities.py | CalibrateProbabilitiesFeature.save_state | atomic_write | run_root / CALIBRATION_REPORT_FILE | a feature's saved state, report or staged table
    behavior/feature_library/calibrate_probabilities.py | CalibrateProbabilitiesFeature.save_state | atomic_write | run_root / _STATE_FILE | a feature's saved state, report or staged table
    behavior/feature_library/classifier_common.py | write_feature_csv | .open | path | a feature's saved state, report or staged table
    behavior/feature_library/evaluate_labels.py | EvaluateLabels.save_state | atomic_write | run_root / METRICS_FILE | a feature's saved state, report or staged table
    behavior/feature_library/external/vame_runner.py | VameRunner._embed | .write_bytes | state_dict | a runner's model weights, metadata or latents
    behavior/feature_library/external/vame_runner.py | VameRunner._embed | .write_text | metadata | a runner's model weights, metadata or latents
    behavior/feature_library/external/vame_runner.py | write_latents | .open | Path(path) | a runner's model weights, metadata or latents
    behavior/feature_library/feral_feature.py | FeralFeature.save_state | atomic_write | run_root / 'reports.json' | a feature's saved state, report or staged table
    behavior/feature_library/feral_feature.py | FeralFeature.save_state | atomic_write | run_root / 'summary.csv' | a feature's saved state, report or staged table
    behavior/feature_library/feral_feature.py | _keep_checkpoint_for | atomic_write | named | a feature's saved state, report or staged table
    behavior/feature_library/feral_feature.py | _write_json | atomic_write | path | a feature's saved state, report or staged table
    behavior/feature_library/feral_feature.py | train_feral | atomic_write | checkpoint_path | a feature's saved state, report or staged table
    behavior/feature_library/feral_feature.py | train_feral.save_model | atomic_write | path | a feature's saved state, report or staged table
    behavior/feature_library/helpers.py | write_bundle | atomic_write | path | a model bundle or a kept log
    behavior/feature_library/hidra_feature.py | HidraFeature._record_provenance | atomic_write | entry | a feature's saved state, report or staged table
    behavior/feature_library/hidra_feature.py | HidraFeature._record_provenance | atomic_write | record | a feature's saved state, report or staged table
    behavior/feature_library/hidra_feature.py | HidraFeature.apply | .to_csv | staged / 'metadata.csv' | a feature's saved state, report or staged table
    behavior/feature_library/kpms.py | KpmsFeature.save_state | atomic_write | model_path | a feature's saved state, report or staged table
    behavior/feature_library/label_statistics.py | LabelStatistics.save_state | atomic_write | run_root / _STATES_FILE | a feature's saved state, report or staged table
    behavior/feature_library/lightning_action_feature.py | LightningActionFeature._write_training_csvs | .to_csv | labels_dir / f'{stem}.csv' | a feature's saved state, report or staged table
    behavior/feature_library/nn_delta_bins.py | _maybe_make_category | .rename | series | a pandas series renamed, which writes no file
    behavior/feature_library/pairposedistancepca.py | PairPoseDistancePCA.save_state | atomic_write | run_root / VARIANCE_FILE | a feature's saved state, report or staged table
    behavior/feature_library/probability_ensemble.py | ProbabilityEnsembleFeature.save_state | atomic_write | run_root / 'ensemble.json' | a feature's saved state, report or staged table
    behavior/feature_library/probability_ensemble.py | ProbabilityEnsembleFeature.save_state | atomic_write | run_root / 'ensemble_report.json' | a feature's saved state, report or staged table
    behavior/feature_library/runner_client.py | RunnerProcess._append_kept_log | atomic_write | path | a model bundle or a kept log
    behavior/feature_library/tune_threshold.py | TuneThresholdFeature.save_state | atomic_write | run_root / REPORT_FILE | a feature's saved state, report or staged table
    behavior/feature_library/vame_feature.py | VameFeature.save_state | atomic_write | path | a feature's saved state, report or staged table
    behavior/feature_library/xgboost_feature.py | XgboostFeature.save_state | atomic_write | run_root / 'reports.json' | a feature's saved state, report or staged table
    behavior/feature_library/xgboost_feature.py | XgboostFeature.save_state | atomic_write | run_root / 'summary.csv' | a feature's saved state, report or staged table
    behavior/model_library/dinov2_temporal_identity.py | DinoV2TemporalNetwork.export_checkpoint | atomic_write | path | a model checkpoint
    behavior/model_library/identity_classifier.py | ClassifierIdentityNetwork.export_checkpoint | atomic_write | path | a model checkpoint
    behavior/model_library/identity_embedding.py | EmbeddingIdentityNetwork.export_checkpoint | atomic_write | path | a model checkpoint
    core/annotations/writers/coco.py | write_coco_keypoints | .write_text | json_path | a COCO annotations file
    core/dataset.py | Dataset.make_portable | .write_text | ri_path | a frames run's run_info.json
    core/dataset.py | Dataset.mutate_manifest | index_lock | self.manifest_path | a lock on the dataset manifest
    core/index_backup.py | backup_index_text | .write_text | backup | a backup copy of an index under a .backup name
    core/manifest.py | write_manifest | atomic_write | path | the dataset manifest
    core/pipeline/_utils.py | _savez_writer.write | .open | temp | the temporary archive that atomic_savez and atomic_savez_digested fill
    core/pipeline/_utils.py | atomic_savez | atomic_write | final_path | the archive that atomic_savez publishes
    core/pipeline/_utils.py | atomic_savez_digested | atomic_write_digested | final_path | the archive that atomic_savez_digested publishes
    core/pipeline/_utils.py | atomic_write_digested | atomic_write | final_path | the file that atomic_write_digested publishes
    core/pipeline/_utils.py | atomic_write | move_into_place | final_path | the file that atomic_write publishes
    core/pipeline/arena_index.py | write_layout_file | atomic_write | target | an arena layout file
    core/pipeline/arena_index.py | write_layout_file | index_lock | target | a lock on an arena layout file
    core/pipeline/camera_index.py | _stage | .write_bytes | temporary | the temporary file of a camera file
    core/pipeline/camera_index.py | delete_camera_file | index_lock | file | a lock on a removed camera file
    core/pipeline/camera_index.py | publish_camera_file | index_lock | target | a lock on a camera file
    core/pipeline/camera_index.py | publish_camera_file | move_into_place | target | a camera file
    core/pipeline/camera_index.py | respell | os.rename | target | the present spelling of a camera file
    core/pipeline/dataset_lock.py | _holder_record | os.replace | record | the dataset lock's holder record
    core/pipeline/definitions/declare.py | declare_source | .write_bytes | files.helper_path(helper) | a definition's helper file
    core/pipeline/definitions/declare.py | declare_source | .write_bytes | path | a definition's source file
    core/pipeline/definitions/define.py | _declare_in_child | .write_bytes | helper_path | a definition's helper file
    core/pipeline/definitions/define.py | _declare_in_child | .write_bytes | path | a definition's source file
    core/pipeline/definitions/store.py | write_definition | atomic_write | directory / CURRENT_NAME | a definition's pointer, record, source or helper file
    core/pipeline/definitions/store.py | write_definition | atomic_write | helper_path | a definition's pointer, record, source or helper file
    core/pipeline/definitions/store.py | write_definition | atomic_write | sidecar_path | a definition's pointer, record, source or helper file
    core/pipeline/definitions/store.py | write_definition | atomic_write | source_path | a definition's pointer, record, source or helper file
    core/pipeline/definitions/store.py | write_definition | index_lock | directory / CURRENT_NAME | a lock on a definition's current pointer
    core/pipeline/fit_scope.py | write_fit_scope | atomic_write | run_root / FIT_SCOPE_NAME | a run marker
    core/pipeline/graph/claims.py | _move_facts | .rename | source / name | a moved failure file
    core/pipeline/graph/claims.py | _move_single_file | .replace | source | a moved failure record
    core/pipeline/graph/driver_lease.py | LeaseKeeper._rewrite | atomic_write | path | a driver lease record
    core/pipeline/graph/driver_lease.py | _takeover_lock | index_lock | drivers_root(base_dir) / TAKEOVER_GUARD_NAME | a lock on the driver takeover
    core/pipeline/graph/run.py | _end_on_invalid_recipe | .open | log_path | a driver's log
    core/pipeline/graph/run.py | run_request | .open | log_path | a driver's log
    core/pipeline/graph/run.py | start_detached_driver | .open | log_path | a driver's log
    core/pipeline/graph/score.py | _copy_study | .write_text | marker | a scoring study's state, marker, recipe or scores
    core/pipeline/graph/score.py | _write_state | .write_text | work / _STATE_FILE | a scoring study's state, marker, recipe or scores
    core/pipeline/graph/score.py | score_heldout | .write_text | ds.base_dir / SCORES_JSON | a scoring study's state, marker, recipe or scores
    core/pipeline/graph/score.py | score_heldout | .write_text | ds.base_dir / SCORES_TXT | a scoring study's state, marker, recipe or scores
    core/pipeline/graph/score.py | score_heldout | .write_text | work / 'scoring-recipe.json' | a scoring study's state, marker, recipe or scores
    core/pipeline/graph/store.py | _write_json | atomic_write | path | a request or driver record
    core/pipeline/graph/store.py | submission_lock | index_lock | root / SUBMISSION_GUARD_NAME | a lock on the submission directory
    core/pipeline/identity_scheme.py | write_identity_scheme | atomic_write | run_root / MARKER_NAME | a run marker
    core/annotations/readers/image_size.py | image_size | .open | Image | a read of an image's header, which opens no file for writing
    core/track_library/safe_load.py | _declared_bytes | .open | archive | a read of an archive member, which opens no file for writing
    core/track_library/safe_load.py | read_pandas_hdf_frame | .open | _PandasGroupReader | a read of an HDF5 group, which opens no file for writing
    examples/fetch.py | _Transfer.attempt | .open | self._part | a fetched example's partial download
    examples/fetch.py | _extract | .open | tarfile | a read of a fetched archive, which opens no file for writing
    examples/fetch.py | _open | .open | opener | a read of an HTTP response, which opens no file for writing
    core/project_file/read.py | _Unpacker._unpack | .open | target | a member or folder of an import, staged or renamed into place
    core/project_file/read.py | _rename_folder | os.rename | target | a member or folder of an import, staged or renamed into place
    core/project_file/read.py | _rename_folder | os.replace | target | a member or folder of an import, staged or renamed into place
    core/project_file/write.py | _move_without_links | os.replace | out | a project file, under its temporary name or published
    core/project_file/write.py | _publish | .link | out | a project file, under its temporary name or published
    core/project_file/write.py | write_archive | .open | temporary | a project file, under its temporary name or published
    core/pipeline/rows_file.py | csv_text | .to_csv |  | a CSV text held in memory
    core/pipeline/job.py | _keep_tool_output | .write_text | path | a tool's kept output
    core/pipeline/joined_export.py | write_joined_export | .replace | partial | an export published from its partial name
    core/pipeline/label_series_index.py | _write_bytes | atomic_write | path | a label series revision's payload
    core/pipeline/label_series_index.py | ensure_series_root | atomic_write | marker | a label series root's marker
    core/pipeline/label_series_index.py | _write_revision_files | atomic_write | revision_root / MANIFEST_FILENAME | a label series revision's manifest
    core/pipeline/labels_identity.py | write_empty_label_sources | atomic_write | path | a variant's params.json or its empty-sources record
    core/pipeline/labels_identity.py | write_labels_variant | atomic_write | path | a variant's params.json or its empty-sources record
    core/pipeline/labels_migration.py | revert_labels | shutil.move | str(flat) | a label file moved out of its variant directory
    core/pipeline/markers.py | _store | atomic_write | path | a run marker
    core/pipeline/markers.py | create_exclusive | .link | path | a run marker, a driver lease, or a failure or exclusion file created exclusively
    core/pipeline/preprocess.py | _record_recipe | atomic_write | path | a variant's recipe record
    core/pipeline/preprocess.py | _write_variant | .replace | partial | a media variant published from its partial name
    core/pipeline/pretrained.py | _link_one | os.replace | link | a pretrained weights link
    core/pipeline/publish_temp.py | move_into_place | os.replace | final | the path its caller publishes, which the check matches at the call of move_into_place
    core/pipeline/progress.py | CSVProgressCallback.on_epoch_end | open | self.path | a training progress log
    core/pipeline/reconcile_features.py | FeatureReconciler._finish_move | shutil.move | str(new_root) | a run directory moved to its new address
    core/pipeline/reconcile_moves.py | write_move_record | atomic_write | _record_path(ds.base_dir, record) | a move record
    core/pipeline/reconcile_variants.py | _VariantReconciler._finish_move | shutil.move | str(new_root) | a run directory moved to its new address
    core/pipeline/rename_history.py | record_rename | atomic_write | path | the history of renamed run ids
    core/pipeline/sequence_index.py | write_sequence_compositions | .replace | sequence_index(path) | a call of IndexCSV.replace, which writes through the one index writer
    core/pipeline/staged_tables.py | TableCommitter._publish | os.replace | table.row.out_path | a staged table published at its output path
    core/pipeline/store_export.py | copy_export | .replace | partial | an export published from its partial name
    core/pipeline/store_export.py | write_export | .replace | partial | an export published from its partial name
    core/pipeline/stream_copy.py | write_concat_listing | .write_text | listing | a concat listing for ffmpeg
    core/pipeline/subprocess_util.py | LineChild.__init__ | .open | log_path | a child process's log
    core/pipeline/transcode.py | _encode_store_playback | .replace | partial | a store's playback file published from its partial name
    core/pipeline/verified_view.py | _shipped | atomic_write | copy | a private copy of a verified frame, which a pool's worker process reads in place of the index
    core/pipeline/verify.py | _scratch_directory | .write_text | root / SCRATCH_MARKER | a verification scratch directory's marker
    core/pipeline/visibility.py | OsView.rename | .replace | source | the shared-file view's rename, which publishes an index when index_commit.py or generations.py calls it under the index lock; an exception to rw-safe-concurrency, because the view cannot take that lock, and a view call from any other module fails the check
    core/pipeline/writers.py | write_parquet_atomic | atomic_write | path | the table that write_parquet_atomic publishes
    core/pipeline/writers.py | write_parquet_digested | atomic_write_digested | path | the table that write_parquet_digested publishes
    core/selections.py | delete_selection | index_lock | directory / GUARD_NAME | a lock on a selections directory
    core/selections.py | save_selection | atomic_write | directory / f'{name}{_SUFFIX}' | a saved selection
    core/selections.py | save_selection | index_lock | directory / GUARD_NAME | a lock on a selections directory
    core/track_library/lmt.py | write_lmt_sequence_tags | .open | csv_path | a sequence tags CSV
    core/track_library/lmt_rebuild.py | RebuildManifest.write | atomic_write | entry_dir / REBUILD_MANIFEST_NAME | a rebuild manifest
    examples/fetch.py | _unpack | os.rename | directory / archive.unpacks_to | a fetched example's unpacked directory or record
    examples/fetch.py | _write_record | os.replace | directory / RECORD_FILE | a fetched example's unpacked directory or record
    runlog.py | JsonlRunLog.__init__ | open | self.path | a run-log
    runlog.py | append_to_ended_log | .open | path | a run-log
    tracking/common/lmt_env.py | run_lmt_rebuild | .open | log_path | an LMT rebuild's log
    tracking/common/mint.py | mint_tracker_run | .write_text | params_path | a tracker run's params file
    tracking/common/ultralytics_env.py | probe_environment | .write_text | request_path | a runner request
    tracking/external/runner/lmt_rebuild_runner.py | _write_report | os.replace | path | an LMT rebuild report
    tracking/external/runner/ultralytics_runner.py | _publish_parquet | os.replace | final_path | a runner's output table or response
    tracking/external/runner/ultralytics_runner.py | main | .write_text | output_path | a runner's output table or response
    tracking/frame_extraction/dataset_runs.py | _extract_one | .rename | staged | a frames run's manifest, params file or staged frame
    tracking/frame_extraction/dataset_runs.py | _rewrite_manifest | .write_text | manifest_path | a frames run's manifest, params file or staged frame
    tracking/frame_extraction/dataset_runs.py | _run_extract_frames | .write_text | run_root / 'run_params.json' | a frames run's manifest, params file or staged frame
    tracking/frame_extraction/extraction.py | extract_frames | .write_text | out_dir / 'run_info.json' | a frames run's run_info.json
    tracking/frame_extraction/extraction.py | extract_frames_multi | .write_text | out_dir / 'run_info.json' | a frames run's run_info.json
    tracking/frame_extraction/selection.py | rebuild_extract_params | atomic_write | path | a run's extract-frames params file
    tracking/frame_extraction/selection.py | rebuild_extract_params | index_lock | path | a lock on a run's extract-frames params file
    tracking/frame_predictions/index.py | write_run_params | atomic_write | run_root / RUN_PARAMS_NAME | a run's params file
    tracking/litpose/frames.py | predict_litpose_frames | .write_text | request | a LitPose request
    tracking/litpose/labels.py | write_litpose_dataset | .write_text | out_dir / 'config.yaml' | a LitPose dataset file
    tracking/litpose/labels.py | write_litpose_dataset | .write_text | out_dir / _COLLECTED | a LitPose dataset file
    tracking/ops/copy_run_root.py | _publish | atomic_write | staging / ORIGIN_MARKER_NAME | a copied run root and its origin marker
    tracking/ops/copy_run_root.py | _publish | os.rename | run_root | a copied run root and its origin marker
    tracking/ops/predict_frames.py | _write_entry | atomic_write_digested | path | a predictions file
    tracking/ops/prepare.py | _write_split_record | atomic_write | out / SPLIT_RECORD_FILENAME | a prepared dataset's split record
    tracking/ops/prepare.py | _write_split_record.write | .open | path | a prepared dataset's split record
    tracking/ops/prepare_embedding.py | _run_source | atomic_write | request | an embedding dataset's request or labels file
    tracking/ops/prepare_embedding.py | write_embedding_labels | os.replace | labels | an embedding dataset's request or labels file
    tracking/ops/rebuild_lmt_events.py | RebuildLmtEventsOp._rebuild_entry | os.replace | published | a rebuilt events file
    tracking/ops/rebuild_lmt_events.py | _copy_and_hash | .open | target | a rebuilt events file
    tracking/ops/score_predictions.py | ScorePredictionsOp.run | atomic_write | run_root / _SUMMARY | a scoring summary
    tracking/ops/train.py | write_training_provenance | .write_text | run_root / TRAINING_PROVENANCE_FILENAME | a training provenance record
    tracking/pose_training/converters/base.py | write_yolo_label | .write_text | p | a pose training label file
    tracking/pose_training/converters/coco_localizer.py | convert_coco_localizer | open | output_dir / 'manifest.json' | a pose training manifest
    tracking/pose_training/converters/cvat_localizer.py | convert_cvat_localizer | open | output_dir / 'manifest.json' | a pose training manifest
    tracking/pose_training/localizer_train.py | train_localizer | open | csv_path | a training log or config
    tracking/pose_training/localizer_train.py | train_localizer | open | run_dir / 'config.json' | a training log or config
    tracking/pose_training/prep.py | filter_labels | .write_text | lp | a pose training dataset file or label | 2
    tracking/pose_training/prep.py | make_data_yaml | .open | out_path | a pose training dataset file or label
    tracking/pose_training/prep.py | make_polo_data_yaml | .open | out_path | a pose training dataset file or label
    tracking/pose_training/prep.py | prepare_yolo_dataset | shutil.move | os.path.join(merged_images, f) | a pose training dataset file or label
    tracking/pose_training/prep.py | prepare_yolo_dataset | shutil.move | os.path.join(merged_labels, f) | a pose training dataset file or label
    tracking/pose_training/prep.py | prepare_yolo_dataset._filter_labels | open | lp | a pose training dataset file or label
    tracking/pose_training/prep.py | prepare_yolo_dataset._simplify_labels | open | lp | a pose training dataset file or label
    tracking/pose_training/prep.py | simplify_labels | .write_text | path | a pose training dataset file or label
    tracking/pose_training/prep.py | tracks_to_yolo_pose | .write_text | lbl_dest | a pose training dataset file or label
    tracking/pose_training/ultralytics_infer.py | _run_runner_exchange | .write_text | request_path | a runner request
    tracking/pose_training/ultralytics_train.py | _run_training | .write_text | request_path | a runner request
    tracking/reconcile_runs.py | TrackingReconciler._finish | atomic_write | params_path | a tracker run's params file
    tracking/reconcile_runs.py | TrackingReconciler._finish | shutil.move | str(new_root) | a run directory moved to its new address
    tracking/sleap/dataset_runs.py | _write_no_detections | atomic_write | path | a no-detections table
    tracking/sleap/engines.py | ensure_engine | os.replace | discarded | an engine environment directory
    tracking/sleap/engines.py | ensure_engine | os.replace | final | an engine environment directory
    tracking/sleap/exports.py | write_export_sidecar | .write_text | path | an export sidecar
    tracking/sleap/run.py | publish_from_snippet | os.replace | out | a published SLEAP output
    tracking/sleap/training.py | train_sleap | .write_text | config_path | a training config
    tracking/trex/conversion_cache.py | adopt_by_link | .link | staging / f'{CONVERSION_STEM}.pv' | a converted .pv or its settings, linked into the cache's staging directory
    tracking/trex/conversion_cache.py | adopt_by_link | .link | staging / f'{CONVERSION_STEM}.settings' | a converted .pv or its settings, linked into the cache's staging directory
    tracking/trex/conversion_cache.py | mint_conversion_run | .write_text | run_root / 'run_params.json' | a conversion run's params file or published slot
    tracking/trex/conversion_cache.py | publish_conversion | os.replace | slot / name | a conversion run's params file or published slot
    tracking/trex/dataset_runs.py | _keep_unshareable_conversion | os.replace | job.work_dir / name | a kept conversion output
    tracking/trex/dataset_runs.py | _keep_unshareable_conversion | os.replace | kept | a kept conversion output
    tracking/trex/settings.py | generate_settings_file | .write_text | output_path | a TRex settings file
    tracking/ultralytics_track/run.py | probe_ultralytics | .write_text | request_path | a runner request or tracker defaults file
    tracking/ultralytics_track/run.py | run_ultralytics_tool | .write_text | request_path | a runner request or tracker defaults file
    tracking/ultralytics_track/run.py | ultralytics_tracker_defaults | .write_text | request_path | a runner request or tracker defaults file
    tracking/ultralytics_track/run.py | write_tracker_yaml | atomic_write | path | a runner request or tracker defaults file
    tracking/ultralytics_track/run.py | write_tracker_yaml.write | .write_text | temp | a runner request or tracker defaults file
"""
)

ALLOWED: Final[dict[Site, Allowed]] = _FILE_SITES


def test_every_listed_site_names_what_it_writes() -> None:
    assert [site for site, entry in ALLOWED.items() if not entry.kind.strip()] == []
    assert [site for site, entry in ALLOWED.items() if entry.count < 1] == []


def test_every_call_that_writes_a_file_or_takes_an_index_lock_is_listed() -> None:
    found, read = tree_sites()

    # A walk that read nothing would pass. Prove it reached the sanctioned module
    # it skips and the modules that write indexes.
    assert "core/pipeline/index_commit.py" in read, (
        "the walk never reached index_commit.py"
    )
    assert {"core/dataset.py", "core/pipeline/index_csv.py"} <= read
    assert len(read) > 300, f"the walk read {len(read)} files"

    assert violations(found, ALLOWED) == []


def test_the_exempt_module_writes_an_index_and_its_sidecars() -> None:
    source = (ROOT / "core/pipeline/index_commit.py").read_text(encoding="utf-8")
    callees = [site.callee for site in sites_in(source, "x.py")]
    assert callees.count("atomic_write") == 2


# --- The check refuses what it must --------------------------------------------

_SNIPPET = "def f():\n    {body}\n"


def _found(body: str) -> list[tuple[str, str]]:
    return [
        (site.callee, site.target)
        for site in sites_in(_SNIPPET.format(body=body), "m.py")
    ]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("atomic_write(path, writer)", [("atomic_write", "path")]),
        ("utils.atomic_write(path, writer)", [("atomic_write", "path")]),
        (
            "atomic_write_digested(path, writer)",
            [("atomic_write_digested", "path")],
        ),
        ("os.replace(temporary, path)", [("os.replace", "path")]),
        ("os.rename(temporary, path)", [("os.rename", "path")]),
        ("move_into_place(temporary, path)", [("move_into_place", "path")]),
        ("shutil.move(source, path)", [("shutil.move", "path")]),
        ("frame.to_csv(path, index=False)", [(".to_csv", "path")]),
        ("temporary.replace(path)", [(".replace", "temporary")]),
        ("temporary.rename(path)", [(".rename", "temporary")]),
        ("view.rename(staged, index_path)", [(".rename", "index_path")]),
        ("self._view.link(staged, record)", [(".link", "record")]),
        ("path.write_text('x')", [(".write_text", "path")]),
        ("path.write_bytes(b'x')", [(".write_bytes", "path")]),
        ("open(path, 'w')", [("open", "path")]),
        ("open(path, mode='a')", [("open", "path")]),
        ("open(path, 'r+')", [("open", "path")]),
        ("open(path, mode)", [("open", "path")]),
        ("path.open('x')", [(".open", "path")]),
        ("path.open(mode='w')", [(".open", "path")]),
        ("path.open(mode=chosen)", [(".open", "path")]),
        ("path.open(mode)", [(".open", "path")]),
        ("archive.open('member.csv', 'w')", [(".open", "archive")]),
        ("archive.open('member.csv', mode)", [(".open", "archive")]),
        ("index_lock(path)", [("index_lock", "path")]),
        ("dataset._index_write_lock(path)", [("_index_write_lock", "path")]),
        (
            "index_lock_unless_dry_run(path, dry_run)",
            [("index_lock_unless_dry_run", "path")],
        ),
    ],
)
def test_the_check_matches_each_way_to_write_or_lock(
    body: str, expected: list[tuple[str, str]]
) -> None:
    assert _found(body) == expected


@pytest.mark.parametrize(
    "body",
    [
        "text.replace('a', 'b')",
        "frame.rename(columns={'a': 'b'})",
        "frame.rename(index=mapping)",
        "open(path)",
        "open(path, 'rb')",
        "path.open('rb')",
        "path.open(newline='')",
        "path.open(encoding='utf-8')",
        "archive.open('member.csv')",
        "archive.open('member.csv', 'r')",
        "os.open(path, flags)",
        "node.link(other)",
        "frame.rename(mapper, axis=1)",
        "path.read_text()",
        "webbrowser.open('https://example.org/watch')",
    ],
)
def test_the_check_leaves_a_read_alone(body: str) -> None:
    assert _found(body) == []


@pytest.mark.parametrize(
    ("call", "callee"),
    [
        ("view.rename(staged, index_path)", ".rename"),
        ("view.link(a, index_path)", ".link"),
    ],
)
def test_a_view_call_onto_a_path_outside_the_exempt_modules_is_not_listed(
    call: str, callee: str
) -> None:
    found = Counter(sites_in(_SNIPPET.format(body=call), "core/pipeline/other.py"))

    unlisted = [
        problem
        for problem in violations(found, ALLOWED)
        if problem.startswith("not listed")
    ]
    assert unlisted == [
        f"not listed: core/pipeline/other.py: f: {callee}(index_path) x1"
    ]


def test_a_call_in_the_arguments_of_an_atomic_write_is_covered_by_it() -> None:
    body = "atomic_write(path, lambda temporary: frame.to_csv(temporary, index=False))"
    assert _found(body) == [("atomic_write", "path")]
    nested = "atomic_write(path, lambda t: (t.write_text('x'), os.replace(a, b)))"
    assert _found(nested) == [("atomic_write", "path")]
    parquet = "write_parquet_atomic(frame, path, hook=lambda t: t.write_text('x'))"
    assert _found(parquet) == []
    digested = "atomic_write_digested(path, lambda t: t.write_bytes(payload))"
    assert _found(digested) == [("atomic_write_digested", "path")]
    digested_parquet = (
        "write_parquet_digested(frame, path, hook=lambda t: t.write_text('x'))"
    )
    assert _found(digested_parquet) == []


def test_a_call_in_a_nested_function_is_a_site_of_that_function() -> None:
    source = (
        "class Writer:\n"
        "    def save(self):\n"
        "        def write(temporary):\n"
        "            frame.to_csv(temporary)\n"
        "        atomic_write(self.path, write)\n"
    )
    assert sites_in(source, "m.py") == [
        Site("m.py", "Writer.save.write", ".to_csv", "temporary"),
        Site("m.py", "Writer.save", "atomic_write", "self.path"),
    ]


def test_a_call_at_module_level_has_no_function() -> None:
    assert sites_in("path.write_text('x')\n", "m.py") == [
        Site("m.py", "<module>", ".write_text", "path")
    ]


_LISTED = Site("m.py", "f", ".write_text", "path")


def test_the_check_refuses_a_call_that_is_not_listed() -> None:
    found = Counter({_LISTED: 1})
    assert violations(found, {}) == [f"not listed: {_LISTED} x1"]


def test_the_check_refuses_a_second_call_under_one_key() -> None:
    found = Counter({_LISTED: 2})
    allowed = {_LISTED: Allowed(1, "a manifest")}
    assert violations(found, allowed) == [f"listed 1, found 2: {_LISTED}"]


def test_the_check_refuses_fewer_calls_than_listed() -> None:
    found = Counter({_LISTED: 1})
    allowed = {_LISTED: Allowed(2, "a manifest")}
    assert violations(found, allowed) == [f"listed 2, found 1: {_LISTED}"]


def test_the_check_refuses_a_listed_call_that_is_gone() -> None:
    allowed = {_LISTED: Allowed(1, "a manifest")}
    assert violations(Counter(), allowed) == [f"listed and gone: {_LISTED}"]


def test_the_check_accepts_the_listed_count() -> None:
    allowed = {_LISTED: Allowed(2, "a manifest")}
    assert violations(Counter({_LISTED: 2}), allowed) == []


def test_the_check_finds_a_write_text_beside_an_index_write() -> None:
    source = "def save(index_path, text):\n    index_path.write_text(text)\n"
    assert [site.callee for site in sites_in(source, "m.py")] == [".write_text"]


@pytest.mark.parametrize(
    "callee", ["index_lock", "index_lock_unless_dry_run", "_index_write_lock"]
)
def test_a_new_lock_of_an_index_beside_the_dataset_writers_is_refused(
    callee: str,
) -> None:
    source = (
        "class Dataset:\n"
        "    def rewrite(self, index_path):\n"
        f"        with {callee}(index_path):\n"
        "            pass\n"
    )
    found = Counter(sites_in(source, "core/dataset.py"))

    refused = [
        problem
        for problem in violations(found, ALLOWED)
        if problem.startswith("not listed")
    ]
    assert refused == [
        f"not listed: core/dataset.py: Dataset.rewrite: {callee}(index_path) x1"
    ]


def test_the_manifest_lock_is_the_one_lock_the_dataset_module_takes() -> None:
    source = (ROOT / "core/dataset.py").read_text(encoding="utf-8")

    locks = [
        (site.function, site.callee, site.target)
        for site in sites_in(source, "core/dataset.py")
        if site.callee in LOCK_CALLEES
    ]

    assert locks == [("Dataset.mutate_manifest", "index_lock", "self.manifest_path")]
