"""Read paths leave the dataset as they found it.

Each case runs one read and compares a snapshot of the dataset tree taken before
it with one taken after. The datasets hold no ``.lock`` sidecar and no empty
directory, so a read that creates a root or takes ``index_lock`` adds a path, and
a read that rewrites an index changes one. The assertion names each.

A new read joins ``CLI_READS`` or ``LIBRARY_READS``, and also
``CLI_READS_OF_NOTHING`` when it succeeds on a dataset that holds nothing yet. A
read that needs a finished fitting request joins ``CLI_READS_OF_A_FIT``. A read
that needs a finished fit and apply of a definition joins
``CLI_READS_OF_A_DEFINITION_FIT``. A read over a dataset whose fit drifted joins
``CLI_READS_OF_A_DRIFTED_FIT`` or ``LIBRARY_READS_OF_A_DRIFTED_FIT``, and
``READS_OF_A_DRIFTED_BUILT_IN_FIT`` when it needs a built-in feature. A read that
names entries from the media index also joins ``MEDIA_READS``. A read of a declared
run table joins ``RUN_TABLE_READS``.
``reprobe-media`` needs indexed videos and ``media probe`` a store, and each has a
test of its own. ``pipeline catalog``, ``catalog_index``, ``describe_step_type`` and
``step_type_detail`` take no dataset and are not listed.

The ``populated`` dataset holds a definition whose top level writes a canary file, as
does the top level of its helper file.
A read runs nothing except ``pipeline verify``, which imports the pinned definition of
a step it refits. Each other case therefore also asserts that the canary was not
written. The reads of ``CLI_READS_OF_A_DEFINITION_FIT`` and of a drifted fit also
assert that no definition module was imported.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.arenas import ArenaLayout
from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.dataset_discovery import discover_datasets
from mosaic.core.dataset_summary import dataset_summary
from mosaic.core.entry import make_entry_key
from mosaic.agent.mcp.local import LocalBackend
from mosaic.agent.mcp.spec import call_tool
from mosaic.core.pipeline.definitions.define import define_feature
from mosaic.core.pipeline.definitions.scope import clear_definition_caches
from mosaic.core.pipeline.definitions.store import definition_module_name
from mosaic.core.pipeline.clock_report import clock_report
from mosaic.core.pipeline.appearance import (
    appearance_columns,
    appearance_path,
    read_appearance,
    write_appearance,
)
from mosaic.core.pipeline.graph import (
    CleanupPolicy,
    FileFailureStore,
    Recipe,
    entry_errors_wire,
    list_requests,
    load_request,
    plan_pipeline,
    plan_retirement,
    plan_with_cleanup,
    request_rollup,
    request_status_wire,
    run_pipeline,
    run_status_wire,
)
from mosaic.core.pipeline.generations import (
    content_digest,
    generation_directory,
)
from mosaic.core.pipeline.index import (
    DriftReads,
    drifted_entries,
    feature_index_path,
    fit_drift,
)
from mosaic.core.pipeline.inventory import FeatureRunRef, inventory
from mosaic.core.pipeline.inventory.params import read_linked_run_params
from mosaic.core.pipeline.models import model_run_root
from mosaic.core.pipeline.preview import preview_artifact, preview_run_table
from mosaic.core.pipeline.run_log import read_runs, run_log_dir
from mosaic.core.pipeline.run_summary import summarize_run
from mosaic.core.pipeline.run_tables import load_run_table
from mosaic.core.pipeline.types import Result
from mosaic.core.project_file import plan_export
from mosaic.runlog import JsonlRunLog, list_runs, run_log_path
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.tracks_index import (
    read_tracks_index,
    tracks_index_path,
    write_tracks_row,
)
from mosaic.core.pipeline.parent_commits import AFTER_BATCHES_VARIABLE
from mosaic.core.pipeline import reconcile
from mosaic.core.pipeline.reconcile import IdentityReconciler, ReconcileReport
from mosaic.core.pipeline.refusal import REFUSED_EXIT_CODE
from mosaic.core.pipeline.visibility import (
    VISIBILITY_LIMIT_VARIABLE,
    OsView,
    change_directories,
)
from mosaic.core.pipeline.tracks_raw_index import (
    load_tracks_raw_index_frame,
)
from mosaic.core.track_converter import TRACK_CONVERTER_GROUP
from mosaic.core.recording import RecordingKey
from mosaic.core.scope import Scope
from mosaic.core.selections import save_selection
from mosaic.tracking import PrerequisitePlan, plan_prerequisites
from mosaic.tracking.frame_extraction.selection_index import selected_frames
from mosaic.tracking.frame_predictions.read import (
    list_prediction_runs,
    list_score_runs,
    read_entry_predictions,
    read_score_frames,
    read_score_summary,
)
from tests.helpers import (
    APPLYING_NAME,
    APPLYING_SOURCE,
    APPLYING_STORAGE,
    CANARY_NAME,
    CANARY_PREFIX,
    CANARY_SOURCE,
    CANARY_VARIABLE,
    CONVERT_LABELS_STEP,
    CONVERT_TRACKS_STEP,
    GLOBAL_NAME,
    GLOBAL_SOURCE,
    NOTED_HELPER_NAME,
    NOTED_HELPER_SOURCE,
    SPEED_OF_CONVERTED_STEP,
    SPEED_RECIPE,
    TABLED_NAME,
    TABLED_SOURCE,
    TABLED_STORAGE,
    TABLED_TABLE,
    TEMPLATES_RECIPE,
    AcmeEntryPoint,
    Appending,
    Killed,
    MediaClip,
    PreCameraEntry,
    RecordingStarter,
    RecordingView,
    SteppedClock,
    add_media_sequence,
    add_tracks_variant,
    age_records,
    as_source_rows,
    assert_tree_unchanged,
    calms21_dataset,
    classifier_recipe,
    commit_over,
    converted_read_dataset,
    defined_dataset,
    drifted_templates,
    entry_predictions,
    forget_imported_definitions,
    imported_definitions,
    installed_track_converters,
    invoke_ok,
    key_append,
    make_dataset,
    plugin_module,
    read_raw_file,
    reconvert_entry,
    record_entry_predictions,
    record_entry_selection,
    record_score_run,
    records_of,
    register_trained_model,
    registered_read_converters,
    replace_file,
    ring_of_cameras,
    ring_system,
    rows_build,
    scored_study,
    speed_recipe,
    speed_recipe_stepping,
    tag_table,
    templates_pipeline,
    track_table,
    tree_snapshot,
    video_store_maker,
    write_calms21_npy,
    write_media_index,
    write_rig_file,
    write_pre_camera_variant,
    write_rows_file,
    write_tags,
    write_tracks_raw_rows,
    write_trex_npz,
    scanned_pair,
)

pytestmark = pytest.mark.usefixtures("fresh_definitions")

VARIANT = "convert-trex.0.2-1111111111"
MODEL_KIND = "train-pose"
MODEL_RUN_ID = "train-pose.0.1-0123456789"
MODEL_REF = f"trained-model/{MODEL_KIND}/{MODEL_RUN_ID}"
LOSSY_EXECUTION_ID = "01H00000000000000000000000"
SPEED_STORAGE = "speed-angvel__from__tracks"
AGGREGATE_STORAGE = "sequence-aggregate__from__speed-angvel__from__tracks+tracks"
LOSSY_TARGET = SPEED_STORAGE
LOSSY_RUN_ID = "0.2-abcdef0123"
PREDICTION_RUN_ID = "predict-frames.0.1-0123456789"
SCORE_RUN_ID = "score-predictions.0.1-0123456789"
SELECTION_RUN_ID = "select-frames.0.1-0123456789"


@dataclass(frozen=True)
class ReadDataset:
    """A dataset under test, and the identifiers its reads name."""

    dataset: Dataset
    recipe_path: Path
    request_id: str = ""
    execution_id: str = ""
    lossy_execution_id: str = ""
    feature_run_id: str = ""
    aggregate_run_id: str = ""
    definition_recipe_path: Path | None = None
    canary: Path | None = None
    """The file the dataset's definition writes when it is imported."""
    tags_csv: Path | None = None
    """A CSV of sequence tags, beside the dataset directory."""
    rig_file: Path | None = None
    """A calibration file of one camera, beside the dataset directory."""

    @property
    def root(self) -> Path:
        return self.dataset.base_dir

    def reopened(self) -> Dataset:
        """The dataset opened the way a reader opens it."""
        return open_dataset(self.dataset.manifest_path, ensure_roots=False)


def _strip_to_content(root: Path) -> None:
    """Remove the lock sidecars and empty directories that a read could recreate."""
    for sidecar in root.rglob("*.lock"):
        sidecar.unlink()
    for path in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def _only_run(dataset: Dataset, storage_prefix: str) -> FeatureRunRef:
    """The first run of a storage whose name starts with *storage_prefix*, then strips *dataset*."""
    record = next(
        record
        for record in inventory(dataset).records
        if record.name.startswith(storage_prefix)
    )
    _strip_to_content(dataset.base_dir)
    return FeatureRunRef(record.name, record.run_id)


def _aggregate_recipe() -> Recipe:
    """``speed-angvel`` and, from it, one row of its mean speed per entry."""
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "speed aggregate",
            "steps": [
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": ["tracks"],
                },
                {
                    "id": "aggregate",
                    "type": "feature",
                    "feature": "sequence-aggregate",
                    "inputs": [{"step": "speed"}, "tracks"],
                    "params": {"columns": ["speed"], "aggs": ["mean"]},
                },
            ],
        }
    )


def _recipe_file(tmp_path: Path) -> Path:
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(SPEED_RECIPE), encoding="utf-8")
    return path


def _definition_recipe_file(tmp_path: Path) -> Path:
    """A recipe of one step that runs the canary definition."""
    document = {
        **SPEED_RECIPE,
        "steps": [
            {
                "id": "canary",
                "type": "feature",
                "feature": f"def:{CANARY_NAME}",
                "inputs": ["tracks"],
            }
        ],
    }
    path = tmp_path / "definition.recipe.json"
    _ = path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _record_appearance(dataset: Dataset, sequence: str) -> None:
    """Writes *sequence*'s appearance table in ``VARIANT`` and records it in the index."""
    tracks = track_table("", sequence, n_rows=40, n_ids=2)
    table = tracks[["group", "sequence", "frame", "id"]].copy()
    for column in appearance_columns(2):
        table[column] = np.float32(0.0)
    table["emb_0"] = np.float32(1.0)
    root = tracks_variant_root(dataset.get_root("tracks"), VARIANT)
    key = make_entry_key("", sequence)
    path = appearance_path(root, key)
    write_appearance(path, table)
    write_tracks_row(
        dataset,
        run_id=VARIANT,
        group="",
        sequence=sequence,
        out_path=root / f"{key}.parquet",
        producer="convert-trex",
        std_format="mosaic_v1",
        n_rows=len(tracks),
        appearance_path=path,
        carries_tracklets=None,
        camera="",
    )


@pytest.fixture
def populated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ReadDataset:
    """Tracks and an appearance table, a feature run, its request, a model, predictions, a selection and a definition."""
    dataset = make_dataset(tmp_path / "populated")
    add_tracks_variant(dataset, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    _record_appearance(dataset, "seq_a")
    done = run_pipeline(dataset, speed_recipe())
    aggregated = run_pipeline(dataset, _aggregate_recipe())
    run_root = model_run_root(dataset, MODEL_KIND, MODEL_RUN_ID)
    run_root.mkdir(parents=True)
    weights = run_root / "best.pt"
    weights.write_bytes(b"weights")
    register_trained_model(dataset, MODEL_KIND, MODEL_RUN_ID, weights)
    predictions = entry_predictions(
        frames_run_id="uniform-0123456789", group="", sequence="seq_a"
    )
    _ = record_entry_predictions(dataset, predictions, run_id=PREDICTION_RUN_ID)
    _ = record_score_run(dataset, SCORE_RUN_ID)
    _ = record_entry_selection(
        dataset, run_id=SELECTION_RUN_ID, group="", sequence="seq_a", frames=[4]
    )
    _ = dataset.set_arena_layout(
        ArenaLayout.grid(xs=(0, 50, 100), ys=(0, 100)), group="", sequence="seq_a"
    )
    write_media_index(dataset, [MediaClip(sequence="seq_a")])
    _ = dataset.set_calibration(ring_system(""), [RecordingKey("", "seq_a")])
    rig_file = write_rig_file(
        tmp_path, "anipose", ring_of_cameras(1, image_size=(640, 480))
    )
    _lose_an_entity(dataset.base_dir)
    _ = define_feature(
        dataset,
        CANARY_NAME,
        f"{CANARY_SOURCE}\nfrom . import {NOTED_HELPER_NAME}\n",
        {NOTED_HELPER_NAME: NOTED_HELPER_SOURCE},
    )
    _ = save_selection(dataset, "day1", [("", "seq_a"), ("", "seq_b")])
    canary = tmp_path / "canary.jsonl"
    monkeypatch.setenv(CANARY_VARIABLE, str(canary))
    _ = write_tags(
        dataset, tag_table({("", "seq_a"): {"site": "a"}}, {"site": "categorical"})
    )
    tags_csv = tmp_path / "sequence_tags.csv"
    _ = tags_csv.write_text("entry,site,age\n:seq_a,b,3\n", encoding="utf-8")
    _strip_to_content(dataset.base_dir)
    return ReadDataset(
        dataset=dataset,
        recipe_path=_recipe_file(tmp_path),
        definition_recipe_path=_definition_recipe_file(tmp_path),
        canary=canary,
        tags_csv=tags_csv,
        rig_file=rig_file,
        request_id=done.request_id,
        execution_id=done.outcomes[0].execution_id,
        lossy_execution_id=LOSSY_EXECUTION_ID,
        feature_run_id=done.outcomes[0].run_id or "",
        aggregate_run_id=aggregated.outcomes[1].run_id or "",
    )


def _lose_an_entity(root: Path) -> None:
    """Write an attempt that lost ``seq_b``, and the failure record that counts it."""
    path = run_log_path(root, LOSSY_EXECUTION_ID)
    with JsonlRunLog(path, LOSSY_EXECUTION_ID) as log:
        log.started(kind="feature", target=LOSSY_TARGET)
        log.set_run_id(LOSSY_RUN_ID)
        log.entry_failed("seq_b", '{"type": "ValueError", "message": "bad"}')
        log.finished()
    _ = FileFailureStore(root).note_entry_failure(
        (LOSSY_TARGET, LOSSY_RUN_ID, "", "seq_b"),
        error="bad",
        execution_id=LOSSY_EXECUTION_ID,
    )


@pytest.fixture
def with_media(tmp_path: Path) -> ReadDataset:
    """One sequence of indexed videos."""
    dataset = make_dataset(tmp_path / "with_media")
    add_media_sequence(dataset, "seq_a")
    _strip_to_content(dataset.base_dir)
    return ReadDataset(dataset=dataset, recipe_path=_recipe_file(tmp_path))


@pytest.fixture
def unpopulated(tmp_path: Path) -> ReadDataset:
    """A manifest with no root directory and no index."""
    dataset = make_dataset(tmp_path / "unpopulated")
    _strip_to_content(dataset.base_dir)
    return ReadDataset(dataset=dataset, recipe_path=_recipe_file(tmp_path))


FIT_STEPS: list[dict[str, object]] = [
    {"id": "speed", "type": "feature", "feature": "speed-angvel", "inputs": ["tracks"]},
    {
        "id": "templates",
        "type": "feature",
        "feature": "extract-templates",
        "inputs": [{"step": "speed"}],
        "params": {"n_templates": 4},
    },
]
"""A recipe whose second step fits, so a later request can pin or apply it."""


@dataclass(frozen=True)
class FitDataset:
    """A dataset holding the finished request that fit ``FIT_STEPS`` over its train group."""

    dataset: Dataset
    recipe_path: Path
    request_id: str
    templates_run_id: str


@pytest.fixture
def fitted(tmp_path: Path) -> FitDataset:
    """Converted tracks of a train and a test group, and the fit over the train group."""
    dataset = calms21_dataset(
        tmp_path / "fitted",
        {"train": {"a": {"s1": 40, "s2": 30}}, "test": {"a": {"s3": 30}}},
        seed=5,
    )
    _ = dataset.convert_all_tracks()
    recipe = Recipe.model_validate(
        {"schema_version": 1, "name": "fit", "steps": FIT_STEPS}
    )
    done = run_pipeline(dataset, recipe, scope=Scope(groups=["train"]))
    templates = next(o.run_id for o in done.outcomes if o.step_id == "templates")
    assert templates
    path = tmp_path / "fit.recipe.json"
    _ = path.write_text(recipe.model_dump_json(), encoding="utf-8")
    _strip_to_content(dataset.base_dir)
    return FitDataset(
        dataset=dataset,
        recipe_path=path,
        request_id=done.request_id,
        templates_run_id=templates,
    )


def _definition_fit_step(
    step_id: str, params: dict[str, object], *, name: str = APPLYING_NAME
) -> dict[str, object]:
    step: dict[str, object] = {
        "id": step_id,
        "type": "feature",
        "feature": f"def:{name}",
        "inputs": ["tracks"],
    }
    if params:
        step["params"] = params
    return step


def _recipe_file_of(path: Path, steps: list[dict[str, object]]) -> Path:
    recipe = Recipe.model_validate({"schema_version": 1, "steps": steps})
    _ = path.write_text(recipe.model_dump_json(), encoding="utf-8")
    return path


@dataclass(frozen=True)
class DefinitionFitDataset:
    """A dataset holding the finished request of a fit and an apply of a definition."""

    dataset: Dataset
    recipe_path: Path
    apply_recipe_path: Path
    request_id: str
    fit_run_id: str
    canary: Path
    """The file the definition writes when it is imported."""


@pytest.fixture
def definition_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> DefinitionFitDataset:
    """The fit of a definition that applies a model, and an apply of that fit, run."""
    dataset = defined_dataset(tmp_path, {})
    _ = define_feature(dataset, APPLYING_NAME, CANARY_PREFIX + APPLYING_SOURCE)
    canary = tmp_path / "canary.jsonl"
    monkeypatch.setenv(CANARY_VARIABLE, str(canary))
    recipe_path = _recipe_file_of(
        tmp_path / "fit-and-apply.recipe.json",
        [
            _definition_fit_step("fit", {}),
            _definition_fit_step("apply", {"model": {"step": "fit"}}),
        ],
    )
    done = run_pipeline(
        dataset, Recipe.model_validate_json(recipe_path.read_text(encoding="utf-8"))
    )
    fit_run_id = next(o.run_id for o in done.outcomes if o.step_id == "fit")
    assert fit_run_id
    assert canary.exists()
    canary.unlink()
    apply_recipe_path = _recipe_file_of(
        tmp_path / "apply.recipe.json",
        [
            _definition_fit_step(
                "apply",
                {"model": {"feature": APPLYING_STORAGE, "run_id": fit_run_id}},
            )
        ],
    )
    _strip_to_content(dataset.base_dir)
    return DefinitionFitDataset(
        dataset=dataset,
        recipe_path=recipe_path,
        apply_recipe_path=apply_recipe_path,
        request_id=done.request_id,
        fit_run_id=fit_run_id,
        canary=canary,
    )


@dataclass(frozen=True)
class TabledRun:
    """A dataset holding a finished run that declares a run table."""

    dataset: Dataset
    storage: str
    run_id: str
    table: str
    canary: Path | None = None
    """The file the run's definition writes when it is imported."""

    @property
    def ref(self) -> str:
        """The run's artifact reference."""
        return f"feature/{self.storage}/{self.run_id}"


def _tabled_run(
    dataset: Dataset, storage_prefix: str, table: str, canary: Path | None = None
) -> TabledRun:
    """The run of the storage that starts with *storage_prefix*, in *dataset*."""
    run = _only_run(dataset, storage_prefix)
    return TabledRun(
        dataset=dataset,
        storage=run.name,
        run_id=run.run_id,
        table=table,
        canary=canary,
    )


@pytest.fixture
def evaluated(tmp_path: Path) -> TabledRun:
    """The ``evaluate-labels`` run of a scored classifier, which declares ``confusion.parquet``."""
    dataset, ref = scored_study(tmp_path / "evaluated")
    return _tabled_run(dataset, ref.name, "confusion.parquet")


@pytest.fixture
def tabled_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TabledRun:
    """The fit of a definition that declares and writes a run table, run."""
    dataset = defined_dataset(tmp_path, {})
    _ = define_feature(dataset, TABLED_NAME, TABLED_SOURCE)
    canary = tmp_path / "canary.jsonl"
    monkeypatch.setenv(CANARY_VARIABLE, str(canary))
    recipe_path = _recipe_file_of(
        tmp_path / "tabled.recipe.json",
        [_definition_fit_step("fit", {}, name=TABLED_NAME)],
    )
    _ = run_pipeline(
        dataset, Recipe.model_validate_json(recipe_path.read_text(encoding="utf-8"))
    )
    assert canary.exists()
    canary.unlink()
    return _tabled_run(dataset, TABLED_STORAGE, TABLED_TABLE, canary)


@dataclass(frozen=True)
class DriftedFit:
    """A dataset holding a fit whose inputs changed since it was fitted."""

    dataset: Dataset
    recipe_path: Path
    request_id: str
    fit_step: str
    """The id of the recipe step that holds the fit."""
    storage: str
    run_id: str
    canary: Path | None = None
    """The file the fit's definition writes when it is imported."""

    @property
    def root(self) -> Path:
        return self.dataset.base_dir

    @property
    def ref(self) -> str:
        """The fit's artifact reference."""
        return f"feature/{self.storage}/{self.run_id}"

    def reopened(self) -> Dataset:
        """The dataset opened the way a reader opens it."""
        return open_dataset(self.dataset.manifest_path, ensure_roots=False)


def _drifted_fit(
    dataset: Dataset,
    recipe_path: Path,
    fit_step: str,
    *,
    storage_prefix: str,
    canary: Path | None = None,
) -> DriftedFit:
    """The fit of *fit_step* of the recipe at *recipe_path*, which *dataset* ran."""
    recipe = Recipe.model_validate_json(recipe_path.read_text(encoding="utf-8"))
    ran = [
        listed
        for listed in list_requests(dataset.base_dir).items
        if listed.step_count == len(recipe.steps)
    ]
    assert len(ran) == 1
    fit = _only_run(dataset, storage_prefix)
    return DriftedFit(
        dataset=dataset,
        recipe_path=recipe_path,
        request_id=ran[0].request_id,
        fit_step=fit_step,
        storage=fit.name,
        run_id=fit.run_id,
        canary=canary,
    )


def _drifted_built_in_fit(tmp_path: Path) -> DriftedFit:
    """The templates fit of ``extract-templates``, fitted before ``seq_a`` changed."""
    dataset = drifted_templates(tmp_path / "drifted", variant=VARIANT)
    path = tmp_path / "templates.recipe.json"
    _ = path.write_text(json.dumps(TEMPLATES_RECIPE), encoding="utf-8")
    return _drifted_fit(dataset, path, "templates", storage_prefix="extract-templates")


def _drifted_definition_fit(tmp_path: Path, canary: Path) -> DriftedFit:
    """The fit of a definition, fitted before ``seq_a`` changed."""
    dataset = make_dataset(tmp_path / "drifted")
    add_tracks_variant(dataset, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    _ = define_feature(dataset, APPLYING_NAME, CANARY_PREFIX + APPLYING_SOURCE)
    path = _recipe_file_of(
        tmp_path / "fit.recipe.json", [_definition_fit_step("fit", {})]
    )
    _ = run_pipeline(dataset, Recipe.model_validate_json(path.read_text("utf-8")))
    reconvert_entry(dataset, ("", "seq_a"), composition="converted-again")
    canary.unlink()
    return _drifted_fit(dataset, path, "fit", storage_prefix="def.", canary=canary)


@pytest.fixture(params=["built-in", "definition"])
def drifted(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> DriftedFit:
    """A fit of a built-in feature and a fit of a definition, each due a refit."""
    if request.param == "built-in":
        return _drifted_built_in_fit(tmp_path)
    canary = tmp_path / "canary.jsonl"
    monkeypatch.setenv(CANARY_VARIABLE, str(canary))
    return _drifted_definition_fit(tmp_path, canary)


def _other_recipe_file(fixture: ReadDataset) -> Path:
    """A recipe other than the one the fixture ran, which can retire it."""
    path = fixture.recipe_path.parent / "other.recipe.json"
    _ = path.write_text(speed_recipe_stepping(9).model_dump_json(), encoding="utf-8")
    return path


type CliArguments = Callable[[ReadDataset], list[str]]

UNSAVED_DIGEST = "f" * 16
"""A well-formed recipe digest that names no saved recipe."""

CLI_READS: dict[str, CliArguments] = {
    "arenas show": lambda _: ["arenas", "show"],
    "arenas show --recording": lambda _: ["arenas", "show", "--recording", "seq_a"],
    "calibration set --dry-run": lambda f: [
        "calibration",
        "set",
        str(f.rig_file),
        "--format",
        "anipose",
        "-r",
        "seq_a",
        "--camera",
        "cam0=",
        "--axes",
        "x,z,-y",
        "--meters-per-unit",
        "1",
        "--dry-run",
    ],
    "calibration show": lambda _: ["calibration", "show"],
    "calibration show --recording": lambda _: [
        "calibration",
        "show",
        "--recording",
        "seq_a",
    ],
    "clocks report": lambda _: ["clocks", "report"],
    "describe": lambda _: ["describe"],
    "describe --raw": lambda _: ["describe", "--raw"],
    "export --dry-run": lambda f: [
        "export",
        "--dry-run",
        "--out",
        str(f.root.parent / "out.mosaic"),
    ],
    "features describe": lambda _: ["features", "describe", f"def:{CANARY_NAME}"],
    "features helpers": lambda _: ["features", "helpers"],
    "features list": lambda _: ["features", "list"],
    "inventory": lambda _: ["inventory"],
    "inventory --limit": lambda _: ["inventory", "--limit", "1", "--entry", ":seq_a"],
    "inventory show": lambda _: ["inventory", "show", MODEL_REF],
    "links list": lambda _: ["links", "list"],
    "measure-tracks --dry-run": lambda _: ["measure-tracks"],
    "models provenance": lambda _: ["models", "provenance", MODEL_RUN_ID],
    "notes show": lambda _: ["notes", "show"],
    "pipeline list": lambda _: ["pipeline", "list", "--limit", "1"],
    "pipeline plan": lambda f: ["pipeline", "plan", "--recipe", f"@{f.recipe_path}"],
    "pipeline plan --estimate": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.recipe_path}",
        "--estimate",
    ],
    "pipeline plan of a definition": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.definition_recipe_path}",
    ],
    "pipeline plan --step-scope": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.recipe_path}",
        "--step-scope",
        'speed={"entries": [["", "seq_a"]]}',
    ],
    "pipeline plan --tag": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.recipe_path}",
        "--tag",
        "site=a",
    ],
    "pipeline plan --assume-added": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.recipe_path}",
        "--assume-added",
        "elsewhere",
    ],
    "pipeline plan --tracks-run-id": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.recipe_path}",
        "--tracks-run-id",
        VARIANT,
    ],
    "pipeline plan --cleanup superseded": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.recipe_path}",
        "--cleanup",
        "superseded",
        "--min-age-hours",
        "0",
        "--keep-newest",
        "0",
    ],
    "pipeline plan --retire": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{_other_recipe_file(f)}",
        "--cleanup",
        "superseded",
        "--min-age-hours",
        "0",
        "--keep-newest",
        "0",
        "--retire",
        load_request(f.root, f.request_id).recipe_digest,
    ],
    "pipeline retire --dry-run": lambda f: [
        "pipeline",
        "retire",
        "--retire",
        load_request(f.root, f.request_id).recipe_digest,
        "--dry-run",
    ],
    "pipeline retire --dry-run with a keeper of a definition": lambda f: [
        "pipeline",
        "retire",
        "--retire",
        load_request(f.root, f.request_id).recipe_digest,
        "--keeper",
        f"@{f.definition_recipe_path}",
        "--dry-run",
    ],
    "pipeline retire --dry-run of no saved recipe": lambda _: [
        "pipeline",
        "retire",
        "--retire",
        UNSAVED_DIGEST,
        "--dry-run",
    ],
    "pipeline input-size": lambda f: [
        "pipeline",
        "input-size",
        "--request",
        f.request_id,
        "--step",
        "speed",
    ],
    "pipeline status": lambda f: ["pipeline", "status", "--request", f.request_id],
    "prerequisites": lambda _: ["prerequisites", "--kind", "trex"],
    "prerequisites --scope": lambda _: [
        "prerequisites",
        "--kind",
        "trex",
        "--scope",
        '{"sequence_tags": {"site": ["a"]}}',
    ],
    "pipeline validate": lambda f: [
        "pipeline",
        "validate",
        "--recipe",
        f"@{f.recipe_path}",
    ],
    "pipeline validate of a definition": lambda f: [
        "pipeline",
        "validate",
        "--recipe",
        f"@{f.definition_recipe_path}",
    ],
    "pipeline verify": lambda f: [
        "pipeline",
        "verify",
        "--recipe",
        f"@{f.recipe_path}",
    ],
    "pipeline verify --tag": lambda f: [
        "pipeline",
        "verify",
        "--recipe",
        f"@{f.recipe_path}",
        "--tag",
        "site=a",
    ],
    "preview": lambda _: ["preview", f"tracks-variant/{VARIANT}", "--entry", "seq_a"],
    "prune-exports --dry-run": lambda _: ["prune-exports"],
    "prune-joined --dry-run": lambda _: ["prune-joined"],
    "prune-media --dry-run": lambda _: ["prune-media"],
    "reconcile --dry-run": lambda _: ["reconcile"],
    "reindex --dry-run": lambda _: ["reindex"],
    "runs": lambda _: ["runs"],
    "runs --limit": lambda _: ["runs", "--limit", "1"],
    "runs errors": lambda f: ["runs", "errors", f.lossy_execution_id],
    "selection list": lambda _: ["selection", "list"],
    "selection show": lambda _: ["selection", "show", "day1"],
    "sequence-tags import --dry-run": lambda f: [
        "sequence-tags",
        "import",
        str(f.tags_csv),
        "--dry-run",
    ],
    "sequence-tags list": lambda _: ["sequence-tags", "list"],
    "sequences": lambda _: ["sequences"],
    "sources list": lambda _: ["sources", "list"],
    "splits list": lambda _: ["splits", "list"],
    "status": lambda f: ["status", "--execution-id", f.execution_id, "--progress"],
    "summarize": lambda f: [
        "summarize",
        f"feature/{AGGREGATE_STORAGE}/{f.aggregate_run_id}",
        "--by",
        "group",
        "--test",
        "kruskal",
    ],
    "summarize --by a tag": lambda f: [
        "summarize",
        f"feature/{AGGREGATE_STORAGE}/{f.aggregate_run_id}",
        "--by",
        "site",
    ],
    "summarize --tag": lambda f: [
        "summarize",
        f"feature/{AGGREGATE_STORAGE}/{f.aggregate_run_id}",
        "--tag",
        "site=a",
        "--by",
        "group",
    ],
    "sweep-tracking --dry-run": lambda _: ["sweep-tracking"],
    "tags list": lambda _: ["tags", "list"],
    "upgrade-tracks --dry-run": lambda _: ["upgrade-tracks"],
    "wait": lambda f: ["wait", f.request_id, "--timeout", "0"],
}
"""Each read verb's arguments, without ``--manifest`` and ``--json``."""

CLI_READS_OF_NOTHING = (
    "arenas show",
    "calibration show",
    "clocks report",
    "describe",
    "describe --raw",
    "export --dry-run",
    "features helpers",
    "features list",
    "inventory",
    "inventory --limit",
    "links list",
    "measure-tracks --dry-run",
    "notes show",
    "pipeline list",
    "pipeline retire --dry-run of no saved recipe",
    "pipeline validate",
    "prerequisites",
    "prune-exports --dry-run",
    "prune-joined --dry-run",
    "prune-media --dry-run",
    "reconcile --dry-run",
    "reindex --dry-run",
    "runs",
    "runs --limit",
    "selection list",
    "sequence-tags list",
    "sources list",
    "splits list",
    "sweep-tracking --dry-run",
    "tags list",
    "upgrade-tracks --dry-run",
)
"""The verbs of ``CLI_READS`` that succeed on a dataset holding nothing."""

type FitArguments = Callable[[FitDataset], list[str]]

CLI_READS_OF_A_FIT: dict[str, FitArguments] = {
    "pipeline plan --pin": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.recipe_path}",
        "--group",
        "test",
        "--pin",
        f"templates={f.templates_run_id}",
    ],
    "pipeline plan --applies-request": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.recipe_path}",
        "--group",
        "test",
        "--applies-request",
        f.request_id,
    ],
}
"""Each read's arguments over a finished fit, without ``--manifest`` and ``--json``."""


type DefinitionFitArguments = Callable[[DefinitionFitDataset], list[str]]

CLI_READS_OF_A_DEFINITION_FIT: dict[str, DefinitionFitArguments] = {
    "pipeline plan": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.recipe_path}",
    ],
    "pipeline plan --estimate": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.recipe_path}",
        "--estimate",
    ],
    "pipeline plan --pin": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.recipe_path}",
        "--pin",
        f"fit={f.fit_run_id}",
    ],
    "pipeline plan of an apply naming its fit by run id": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.apply_recipe_path}",
    ],
    "pipeline status": lambda f: ["pipeline", "status", "--request", f.request_id],
}
"""Each read's arguments over a finished fit and apply, without ``--manifest`` and ``--json``."""


type DriftedArguments = Callable[[DriftedFit], list[str]]

CLI_READS_OF_A_DRIFTED_FIT: dict[str, DriftedArguments] = {
    "inventory": lambda _: ["inventory"],
    "inventory show": lambda f: ["inventory", "show", f.ref],
    "pipeline plan": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.recipe_path}",
    ],
    "pipeline plan --refit": lambda f: [
        "pipeline",
        "plan",
        "--recipe",
        f"@{f.recipe_path}",
        "--refit",
        f.fit_step,
    ],
    "pipeline status": lambda f: ["pipeline", "status", "--request", f.request_id],
}
"""Each read's arguments over a dataset whose fit drifted, without ``--manifest`` and ``--json``."""

type DriftedRead = Callable[[DriftedFit], object]


def _drift_of(fit: DriftedFit) -> object:
    """What ``fit_drift`` reports for the fit, which has drifted."""
    dataset = fit.reopened()
    params = read_linked_run_params(dataset, fit.storage, fit.run_id).params
    drift = fit_drift(dataset, fit.storage, fit.run_id, params, DriftReads(dataset))
    assert drift is not None
    assert drift.drifted
    return drift


def _drifted_entries_of(fit: DriftedFit) -> object:
    """The entries ``drifted_entries`` reports for the fit's run."""
    dataset = fit.reopened()
    params = read_linked_run_params(dataset, fit.storage, fit.run_id).params
    return drifted_entries(dataset, fit.storage, fit.run_id, params)


def _plan_of(fit: DriftedFit, *, refit: list[str]) -> object:
    """The plan of the fit's recipe, with the steps asked to fit again."""
    recipe = Recipe.model_validate_json(fit.recipe_path.read_text(encoding="utf-8"))
    return plan_pipeline(fit.reopened(), recipe, refit=refit)


def _inventory_wire_of(fit: DriftedFit) -> object:
    """The listing of every artifact, and the fit in depth."""
    from mosaic.core.pipeline.inventory import inventory, inventory_wire

    dataset = fit.reopened()
    found = inventory(dataset)
    listed = inventory_wire(dataset, found)
    _ = inventory_wire(dataset, found, ref=fit.ref)
    return listed


LIBRARY_READS_OF_A_DRIFTED_FIT: dict[str, DriftedRead] = {
    "drifted_entries": _drifted_entries_of,
    "fit_drift": _drift_of,
    "inventory_wire": _inventory_wire_of,
    "plan_export": lambda f: plan_export(f.reopened()),
    "plan_pipeline": lambda f: _plan_of(f, refit=[]),
    "plan_pipeline of a refit": lambda f: _plan_of(f, refit=[f.fit_step]),
}
"""Each library read over a drifted fit."""


def _verify_drifted(fit: DriftedFit) -> object:
    """``pipeline verify`` of the fit's recipe, which skips the fit due a refit."""
    command = [
        "pipeline",
        "verify",
        "--recipe",
        f"@{fit.recipe_path}",
        "--manifest",
        str(fit.dataset.manifest_path),
        "--json",
    ]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 1, result.stderr
    steps = {step["step"]: step for step in json.loads(result.stdout)["steps"]}
    assert steps[fit.fit_step]["status"] == "skipped"
    assert "inputs that have changed" in steps[fit.fit_step]["reason"]
    return steps


def _plan_recipe_of(fit: DriftedFit) -> object:
    """The ``plan_recipe`` tool over the templates recipe."""
    uuid = fit.dataset.manifest.uuid
    assert uuid is not None
    backend = LocalBackend(
        [fit.dataset.manifest_path], warm=False, start_driver=RecordingStarter()
    )
    return call_tool(
        backend, "plan_recipe", {"dataset": uuid, "recipe": TEMPLATES_RECIPE}
    )


READS_OF_A_DRIFTED_BUILT_IN_FIT: dict[str, DriftedRead] = {
    "Pipeline.load": lambda f: templates_pipeline().load(f.reopened()),
    "Pipeline.status": lambda f: templates_pipeline().status(f.reopened()),
    "plan_recipe": _plan_recipe_of,
}
"""The reads of a drifted ``extract-templates`` fit that need the built-in features."""


CLI_READS_THAT_EXIT_ONE_WHEN_THERE_IS_NOTHING = frozenset(
    {"pipeline verify", "pipeline verify --tag"}
)
"""Verbs whose fixture recipe holds nothing to compare, so they report it with exit 1."""


def _process_claims(root: Path) -> list[Path]:
    """The process claims and takeover tokens of execution ids under *root*."""
    return sorted((run_log_dir(root)).glob("*.process*"))


def _invoke_read(fixture: ReadDataset, verb: str) -> None:
    arguments = CLI_READS[verb](fixture)
    manifest = str(fixture.dataset.manifest_path)
    command = [*arguments, "--manifest", manifest, "--json"]
    claims = _process_claims(fixture.root)
    if verb in CLI_READS_THAT_EXIT_ONE_WHEN_THERE_IS_NOTHING:
        result = CliRunner().invoke(app, command)
        assert result.exit_code == 1, result.stderr
    else:
        result = invoke_ok(command)
    json.loads(result.stdout)
    assert _process_claims(fixture.root) == claims, "a read verb took a process claim"
    if fixture.canary is not None:
        assert not fixture.canary.exists()


@pytest.mark.parametrize("verb", sorted(CLI_READS))
def test_a_read_verb_writes_nothing(populated: ReadDataset, verb: str) -> None:
    before = tree_snapshot(populated.root)

    _invoke_read(populated, verb)

    assert_tree_unchanged(populated.root, before)


def test_a_clock_report_over_clocks_writes_nothing(tmp_path: Path) -> None:
    """The reads of the rows, the payloads and the media that the report checks."""
    dataset = scanned_pair(tmp_path)
    _strip_to_content(dataset.base_dir)
    before = tree_snapshot(dataset.base_dir)

    command = ["clocks", "report", "--manifest", str(dataset.manifest_path), "--json"]
    entries = json.loads(invoke_ok(command).stdout)["entries"]
    reported = clock_report(
        open_dataset(dataset.manifest_path, ensure_roots=False), [("", "rec")]
    )

    assert [entry["refusal"] for entry in entries] == [None]
    assert [len(entry.pairs) for entry in reported.entries] == [1]
    assert_tree_unchanged(dataset.base_dir, before)


@pytest.mark.parametrize("verb", sorted(CLI_READS_OF_A_FIT))
def test_a_read_of_a_fit_writes_nothing(fitted: FitDataset, verb: str) -> None:
    root = fitted.dataset.base_dir
    before = tree_snapshot(root)

    manifest = str(fitted.dataset.manifest_path)
    result = invoke_ok(
        [*CLI_READS_OF_A_FIT[verb](fitted), "--manifest", manifest, "--json"]
    )
    json.loads(result.stdout)

    assert_tree_unchanged(root, before)


@pytest.mark.parametrize("verb", sorted(CLI_READS_OF_A_DEFINITION_FIT))
def test_a_read_of_a_fit_and_apply_imports_no_definition_and_writes_nothing(
    definition_fit: DefinitionFitDataset, verb: str
) -> None:
    command = [
        *CLI_READS_OF_A_DEFINITION_FIT[verb](definition_fit),
        "--manifest",
        str(definition_fit.dataset.manifest_path),
        "--json",
    ]
    outputs: list[str] = []

    _read_without_importing_a_definition(
        definition_fit, lambda: outputs.append(invoke_ok(command).stdout)
    )

    json.loads(outputs[0])


def _read_without_importing_a_definition(
    fit: DriftedFit | DefinitionFitDataset | TabledRun, read: Callable[[], object]
) -> None:
    """Run *read*, which left the dataset as it found it and imported no definition."""
    root = fit.dataset.base_dir
    forget_imported_definitions()
    clear_definition_caches()
    before = tree_snapshot(root)

    _ = read()

    assert_tree_unchanged(root, before)
    assert imported_definitions() == []
    if fit.canary is not None:
        assert not fit.canary.exists()


@pytest.mark.parametrize("verb", sorted(CLI_READS_OF_A_DRIFTED_FIT))
def test_a_cli_read_of_a_drifted_fit_imports_no_definition_and_writes_nothing(
    drifted: DriftedFit, verb: str
) -> None:
    command = [
        *CLI_READS_OF_A_DRIFTED_FIT[verb](drifted),
        "--manifest",
        str(drifted.dataset.manifest_path),
        "--json",
    ]
    outputs: list[str] = []

    _read_without_importing_a_definition(
        drifted, lambda: outputs.append(invoke_ok(command).stdout)
    )

    json.loads(outputs[0])


@pytest.mark.parametrize("read", sorted(LIBRARY_READS_OF_A_DRIFTED_FIT))
def test_a_library_read_of_a_drifted_fit_imports_no_definition_and_writes_nothing(
    drifted: DriftedFit, read: str
) -> None:
    _read_without_importing_a_definition(
        drifted, lambda: LIBRARY_READS_OF_A_DRIFTED_FIT[read](drifted)
    )


def test_verifying_a_drifted_fit_skips_it_and_imports_no_definition(
    drifted: DriftedFit,
) -> None:
    _read_without_importing_a_definition(drifted, lambda: _verify_drifted(drifted))


@pytest.mark.parametrize("read", sorted(READS_OF_A_DRIFTED_BUILT_IN_FIT))
def test_a_read_of_a_drifted_built_in_fit_writes_nothing(
    tmp_path: Path, read: str
) -> None:
    fit = _drifted_built_in_fit(tmp_path)

    _read_without_importing_a_definition(
        fit, lambda: READS_OF_A_DRIFTED_BUILT_IN_FIT[read](fit)
    )


RUN_TABLE_READS: dict[str, Callable[[TabledRun], object]] = {
    "preview --table": lambda run: invoke_ok(
        [
            "preview",
            run.ref,
            "--table",
            run.table,
            "--manifest",
            str(run.dataset.manifest_path),
            "--json",
        ]
    ),
    "load_run_table": lambda run: load_run_table(
        run.dataset,
        Result(feature=run.storage, run_id=run.run_id),
        run.table,
    ),
    "preview_run_table": lambda run: preview_run_table(
        run.dataset, FeatureRunRef(run.storage, run.run_id), run.table
    ),
}
"""The reads of a declared run table."""


@pytest.mark.parametrize("read", sorted(RUN_TABLE_READS))
def test_a_read_of_a_built_in_run_table_writes_nothing(
    evaluated: TabledRun, read: str
) -> None:
    before = tree_snapshot(evaluated.dataset.base_dir)

    _ = RUN_TABLE_READS[read](evaluated)

    assert_tree_unchanged(evaluated.dataset.base_dir, before)


@pytest.mark.parametrize("read", sorted(RUN_TABLE_READS))
def test_a_read_of_a_definition_run_table_imports_no_definition_and_writes_nothing(
    tabled_fit: TabledRun, read: str
) -> None:
    _read_without_importing_a_definition(
        tabled_fit, lambda: RUN_TABLE_READS[read](tabled_fit)
    )


MEDIA_READS: dict[str, Callable[[ReadDataset], object]] = {
    "describe": lambda f: invoke_ok(
        ["describe", "--manifest", str(f.dataset.manifest_path), "--json"]
    ),
    "recordings": lambda f: f.reopened().recordings(),
}
"""The reads that name entries from the media index."""


@pytest.mark.media
@pytest.mark.parametrize("read", sorted(MEDIA_READS))
def test_a_read_of_indexed_media_writes_nothing(
    with_media: ReadDataset, read: str
) -> None:
    before = tree_snapshot(with_media.root)

    MEDIA_READS[read](with_media)

    assert_tree_unchanged(with_media.root, before)


@pytest.mark.media
def test_a_media_dry_run_writes_nothing(with_media: ReadDataset) -> None:
    before = tree_snapshot(with_media.root)

    manifest = str(with_media.dataset.manifest_path)
    result = invoke_ok(["reprobe-media", "--manifest", manifest, "--json"])
    json.loads(result.stdout)

    assert_tree_unchanged(with_media.root, before)


@pytest.mark.media
def test_probing_a_store_writes_nothing(tmp_path: Path) -> None:
    """``media probe`` opens every chunk index of a store and writes beside none."""
    store, _ = video_store_maker([3, 2])(name="rec", parent=tmp_path)
    before = tree_snapshot(store)

    result = invoke_ok(["media", "probe", str(store)])
    json.loads(result.stdout)

    assert_tree_unchanged(store, before)


@pytest.mark.media
def test_planning_the_prerequisites_of_media_writes_nothing(
    with_media: ReadDataset,
) -> None:
    """The plan of a join reads the media index and the joins on disk."""
    before = tree_snapshot(with_media.root)

    plan = _plan_prerequisites(with_media)

    assert [run.kind for run in plan.runs] == ["export-joined"]
    assert_tree_unchanged(with_media.root, before)


def test_a_reconcile_dry_run_of_a_camera_move_writes_nothing(tmp_path: Path) -> None:
    """A variant to move to its camera is listed, and nothing records the move."""
    dataset = make_dataset(tmp_path / "ds")
    write_media_index(
        dataset,
        [
            MediaClip(
                sequence="s",
                camera=camera,
                filename=f"{camera}.mp4",
                video_uuid=camera,
            )
            for camera in ("left", "right")
        ],
    )
    video = dataset.get_root("media_raw") / "left.mp4"
    _ = write_pre_camera_variant(dataset, "trex", [PreCameraEntry("s", video=video)])
    _strip_to_content(dataset.base_dir)
    before = tree_snapshot(dataset.base_dir)

    result = invoke_ok(
        ["reconcile", "--manifest", str(dataset.manifest_path), "--json"]
    )

    report = json.loads(result.stdout)
    assert report["errors"] == []
    assert [
        (finding["key"], finding["verdict"], finding["action"])
        for finding in report["findings"]
    ] == [
        ("tracks", "identity_shift_relocatable", "none"),
        ("tracking", "identity_shift_relocatable", "none"),
    ]
    assert_tree_unchanged(dataset.base_dir, before)


@pytest.mark.parametrize("verb", CLI_READS_OF_NOTHING)
def test_a_read_verb_creates_no_root_or_index(
    unpopulated: ReadDataset, verb: str
) -> None:
    before = tree_snapshot(unpopulated.root)

    _invoke_read(unpopulated, verb)

    assert_tree_unchanged(unpopulated.root, before)


SPEED_OF_CONVERTED_RECIPE = {
    "steps": [{"id": "speed", "type": "feature", "feature": "speed-angvel"}]
}


def test_planning_a_converting_recipe_writes_no_variant(tmp_path: Path) -> None:
    """The plan names the variants it would convert into and writes neither."""
    dataset = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4}}})
    _strip_to_content(dataset.base_dir)
    recipe = tmp_path / "converting.json"
    document = {
        "schema_version": 1,
        "name": "converting",
        "steps": [CONVERT_TRACKS_STEP, CONVERT_LABELS_STEP, SPEED_OF_CONVERTED_STEP],
    }
    recipe.write_text(json.dumps(document), encoding="utf-8")
    before = tree_snapshot(dataset.base_dir)

    result = invoke_ok(
        [
            "pipeline",
            "plan",
            "--recipe",
            f"@{recipe}",
            "--manifest",
            str(dataset.manifest_path),
            "--json",
        ]
    )

    assert_tree_unchanged(dataset.base_dir, before)
    steps = json.loads(result.stdout)["steps"]
    assert [step["run_id"] is not None for step in steps] == [True, True, True]


def test_planning_over_tracks_that_are_not_stored_writes_nothing(
    tmp_path: Path,
) -> None:
    """The plan looks for each raw file, and reads and writes none."""
    with registered_read_converters():
        dataset = converted_read_dataset(tmp_path / "ds", ("s1", "s2"))
        as_source_rows(dataset)
        read_raw_file(dataset, "s2").write_text("not a track file", encoding="utf-8")
        recipe = tmp_path / "speed.json"
        recipe.write_text(json.dumps(SPEED_OF_CONVERTED_RECIPE), encoding="utf-8")
        before = tree_snapshot(dataset.base_dir)

        result = invoke_ok(
            [
                "pipeline",
                "plan",
                "--recipe",
                f"@{recipe}",
                "--manifest",
                str(dataset.manifest_path),
                "--json",
            ]
        )

    assert_tree_unchanged(dataset.base_dir, before)
    (step,) = json.loads(result.stdout)["steps"]
    assert (step["tracks_reads"], step["unreachable"]) == (1, 0)


INSTALLED_FORMAT = "acme__rows"
INSTALLED_CONVERTER_SOURCE = """
from mosaic.core.track_converter import TrackConverter

class AcmeConverter(TrackConverter):
    src_format = "acme__rows"
    version = "1.0"
    output_schema = "mosaic_v1"
    carries_tracklets = True

    def convert(self, path, params, hints):
        raise NotImplementedError
"""


def test_planning_a_recipe_of_an_installed_format_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The plan loads the installed converter and writes nothing to the dataset."""
    module = plugin_module(tmp_path, monkeypatch, INSTALLED_CONVERTER_SOURCE)
    found = AcmeEntryPoint(
        name=INSTALLED_FORMAT,
        value=f"{module}:AcmeConverter",
        group=TRACK_CONVERTER_GROUP,
    )
    dataset = make_dataset(tmp_path / "ds")
    raw = dataset.get_root("tracks_raw")
    write_trex_npz(raw / "vid_id0.npz", individual=0)
    _ = dataset.index_tracks_raw([raw], patterns="*.npz", src_format="trex_npz")
    index_path = raw / "index.csv"
    frame = load_tracks_raw_index_frame(index_path)
    frame["src_format"] = INSTALLED_FORMAT
    write_tracks_raw_rows(index_path, frame)
    recipe = tmp_path / "installed.json"
    recipe.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "installed",
                "steps": [
                    {
                        "id": "tracks",
                        "type": "op",
                        "kind": "convert-tracks",
                        "params": {"source_format": INSTALLED_FORMAT},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    _strip_to_content(dataset.base_dir)
    before = tree_snapshot(dataset.base_dir)

    with installed_track_converters(monkeypatch, found):
        result = invoke_ok(
            [
                "pipeline",
                "plan",
                "--recipe",
                f"@{recipe}",
                "--manifest",
                str(dataset.manifest_path),
                "--json",
            ]
        )

    assert_tree_unchanged(dataset.base_dir, before)
    (step,) = json.loads(result.stdout)["steps"]
    assert step["run_id"] is not None


def _inventory(fixture: ReadDataset) -> object:
    from mosaic.core.pipeline.inventory import inventory

    return inventory(fixture.reopened())


def _dataset_inventory(fixture: ReadDataset) -> object:
    from mosaic.tracking import dataset_inventory

    return dataset_inventory(fixture.reopened())


def _inventory_wire(fixture: ReadDataset) -> object:
    """A narrowed, paged listing, and one artifact in depth when the dataset has it."""
    from mosaic.core.pipeline.inventory import inventory_wire
    from mosaic.tracking import dataset_inventory

    dataset = fixture.reopened()
    found = dataset_inventory(dataset)
    listed = inventory_wire(
        dataset,
        found,
        scope=Scope(entries=[("", "seq_a")]),
        tracks_run_id=VARIANT,
        status_not=["absent"],
        limit=1,
    )
    if any(record.run_id == MODEL_RUN_ID for record in found.records):
        _ = inventory_wire(dataset, found, ref=MODEL_REF)
    return listed


def _plan_prerequisites(fixture: ReadDataset) -> PrerequisitePlan:
    return plan_prerequisites(fixture.reopened(), "trex", entries=[("", "seq_a")])


def _lossy_entry_errors(fixture: ReadDataset) -> object:
    report = entry_errors_wire(fixture.root, fixture.lossy_execution_id)
    assert report is not None
    assert [entry.attempts for entry in report.entries] == [1]
    return report


def _rollup(fixture: ReadDataset) -> object:
    request = load_request(fixture.root, fixture.request_id)
    return request_rollup(fixture.root, request)


def _request_status(fixture: ReadDataset) -> object:
    request = load_request(fixture.root, fixture.request_id)
    return request_status_wire(fixture.root, request)


type LibraryRead = Callable[[ReadDataset], object]

LIBRARY_READS: dict[str, LibraryRead] = {
    "arena_layout": lambda f: f.reopened().arena_layout("", "seq_a"),
    "arena_layouts": lambda f: f.reopened().arena_layouts(),
    "calibration": lambda f: f.reopened().calibration("", "seq_a"),
    "calibrations": lambda f: f.reopened().calibrations(),
    "clock_report": lambda f: clock_report(f.reopened(), [("", "seq_a")]),
    "dataset_inventory": _dataset_inventory,
    "dataset_summary": lambda f: dataset_summary(f.reopened()),
    "discover_datasets": lambda f: discover_datasets(f.root),
    "entry_errors_wire": _lossy_entry_errors,
    "inventory": _inventory,
    "inventory_wire": _inventory_wire,
    "list_prediction_runs": lambda f: list_prediction_runs(f.reopened()),
    "list_score_runs": lambda f: list_score_runs(f.reopened()),
    "list_requests": lambda f: list_requests(f.root, limit=1),
    "list_entries": lambda f: f.reopened().list_entries(),
    "list_runs": lambda f: list_runs(run_log_dir(f.root), limit=1),
    "load_tracks": lambda f: f.reopened().load_tracks("", "seq_a", auto_convert=False),
    "open_dataset": ReadDataset.reopened,
    "plan_export": lambda f: plan_export(f.reopened()),
    "plan_pipeline": lambda f: plan_pipeline(f.reopened(), speed_recipe()),
    "plan_prerequisites": _plan_prerequisites,
    "plan_retirement": lambda f: plan_retirement(
        f.reopened(),
        [load_request(f.root, f.request_id).recipe_digest],
        [],
        CleanupPolicy(min_age_hours=0),
        "",
    ),
    "plan_with_cleanup": lambda f: plan_with_cleanup(
        f.reopened(), speed_recipe(), cleanup=CleanupPolicy(min_age_hours=0)
    ),
    "preview_artifact": lambda f: preview_artifact(
        f.reopened(), FeatureRunRef(SPEED_STORAGE, f.feature_run_id), ("", "seq_a")
    ),
    "read_appearance": lambda f: read_appearance(f.reopened(), VARIANT, ("", "seq_a")),
    "read_entry_predictions": lambda f: read_entry_predictions(
        f.reopened(), PREDICTION_RUN_ID, "", "seq_a"
    ),
    "read_runs": lambda f: read_runs(run_log_dir(f.root)),
    "read_score_frames": lambda f: read_score_frames(f.reopened(), SCORE_RUN_ID),
    "read_score_summary": lambda f: read_score_summary(f.reopened(), SCORE_RUN_ID),
    "read_tracks_index": lambda f: read_tracks_index(f.reopened()),
    "recordings": lambda f: f.reopened().recordings(),
    "recording_members": lambda f: f.reopened().recording_members(
        RecordingKey("", "seq_a")
    ),
    "request_rollup": _rollup,
    "request_status_wire": _request_status,
    "run_status_wire": lambda f: run_status_wire(f.root, f.execution_id, progress=True),
    "selected_frames": lambda f: selected_frames(f.reopened(), SELECTION_RUN_ID),
    "summarize_run": lambda f: summarize_run(
        f.reopened(),
        Result[str](feature=AGGREGATE_STORAGE, run_id=f.aggregate_run_id),
        by=["group"],
        tests=["kruskal"],
    ),
    "summarize_run of a tag": lambda f: summarize_run(
        f.reopened(),
        Result[str](feature=AGGREGATE_STORAGE, run_id=f.aggregate_run_id),
        by=["site"],
    ),
}


@pytest.mark.parametrize("read", sorted(LIBRARY_READS))
def test_a_library_read_writes_nothing(populated: ReadDataset, read: str) -> None:
    before = tree_snapshot(populated.root)

    LIBRARY_READS[read](populated)

    assert_tree_unchanged(populated.root, before)


@pytest.mark.parametrize(
    "read",
    [
        "clock_report",
        "dataset_inventory",
        "dataset_summary",
        "discover_datasets",
        "inventory",
        "inventory_wire",
        "list_prediction_runs",
        "list_entries",
        "list_requests",
        "list_runs",
        "list_score_runs",
        "open_dataset",
        "plan_export",
        "plan_prerequisites",
        "read_appearance",
        "read_entry_predictions",
        "read_runs",
        "read_score_frames",
        "read_score_summary",
        "read_tracks_index",
        "selected_frames",
        "recordings",
    ],
)
def test_a_library_read_of_an_absent_index_creates_nothing(
    unpopulated: ReadDataset, read: str
) -> None:
    before = tree_snapshot(unpopulated.root)

    LIBRARY_READS[read](unpopulated)

    assert_tree_unchanged(unpopulated.root, before)


def _scoring_arguments(tmp_path: Path, manifest: Path, *flags: str) -> list[str]:
    """``pipeline score --dry-run`` of the classifier recipe, with the training scope."""
    recipe = tmp_path / "scoring.recipe.json"
    recipe.write_text(classifier_recipe("clf").model_dump_json(), encoding="utf-8")
    answers = tmp_path / "answers.json"
    answers.write_text(json.dumps({"models": {"final": ["clf"]}}), encoding="utf-8")
    return [
        "pipeline",
        "score",
        "--manifest",
        str(manifest),
        "--recipe",
        f"@{recipe}",
        "--answers",
        str(answers),
        "--step-scope",
        'labeled={"groups": ["train"]}',
        "--perspective",
        "0",
        "--dry-run",
        "--json",
        *flags,
    ]


def test_a_scoring_dry_run_of_a_group_in_the_dataset_writes_nothing(
    tmp_path: Path,
) -> None:
    """Nothing is added to score a group that is there, so the study is planned in place."""
    dataset = calms21_dataset(
        tmp_path / "ds",
        {"train": {"a": {"s1": 30}}, "test": {"a": {"t1": 30}}},
        seed=3,
    )
    _ = dataset.convert_all_tracks()
    dataset.set_splits("train", ["train"])
    dataset.set_splits("test", ["test"])
    _strip_to_content(dataset.base_dir)
    out = tmp_path / "scored"
    before = tree_snapshot(dataset.base_dir)

    result = invoke_ok(
        _scoring_arguments(
            tmp_path, dataset.manifest_path, "--heldout", "test", "--out", str(out)
        )
    )

    assert_tree_unchanged(dataset.base_dir, before)
    assert not out.exists()
    assert json.loads(result.stdout)["moved"] == []


def test_a_scoring_dry_run_of_a_file_leaves_the_study_as_it_found_it(
    tmp_path: Path,
) -> None:
    """The held-out file joins the copy in --out, which the comparison needs."""
    dataset = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 30}}}, seed=3)
    _ = dataset.convert_all_tracks()
    heldout = tmp_path / "heldout" / "test.npy"
    write_calms21_npy(heldout, {"a": {"t1": 30}}, seed=4)
    _strip_to_content(dataset.base_dir)
    out = tmp_path / "scored"
    before = tree_snapshot(dataset.base_dir)

    result = invoke_ok(
        _scoring_arguments(
            tmp_path,
            dataset.manifest_path,
            "--heldout",
            str(heldout),
            "--multi-sequences-per-file",
            "--group-from",
            "filename",
            "--out",
            str(out),
        )
    )

    assert_tree_unchanged(dataset.base_dir, before)
    assert (out / "scoring" / "state.json").exists()
    assert json.loads(result.stdout)["heldout_scope"] == {"groups": ["test"]}


def test_verifying_a_fitted_recipe_writes_nothing_under_the_dataset(
    tmp_path: Path,
) -> None:
    """The fit is repeated in a scratch directory, and the stored run is only read."""
    dataset = calms21_dataset(
        tmp_path / "ds", {"train": {"a": {"s1": 90, "s2": 90}}}, seed=3, n_classes=2
    )
    recipe = classifier_recipe("clf")
    _ = run_pipeline(dataset, recipe)
    recipe_file = tmp_path / "verifying.recipe.json"
    recipe_file.write_text(recipe.model_dump_json(), encoding="utf-8")
    _strip_to_content(dataset.base_dir)
    before = tree_snapshot(dataset.base_dir)

    result = invoke_ok(
        [
            "pipeline",
            "verify",
            "--manifest",
            str(dataset.manifest_path),
            "--recipe",
            f"@{recipe_file}",
            "--json",
        ]
    )

    assert_tree_unchanged(dataset.base_dir, before)
    report = json.loads(result.stdout)
    assert report["ok"] is True
    assert report["verified"] == 2


def test_verifying_a_definition_imports_only_its_pinned_version_and_writes_nothing(
    tmp_path: Path,
) -> None:
    """``pipeline verify`` imports the version its recipe pins, and no other."""
    dataset = defined_dataset(tmp_path, {GLOBAL_NAME: GLOBAL_SOURCE})
    digest = hashlib.sha256(GLOBAL_SOURCE.encode("utf-8")).hexdigest()
    recipe = {
        "schema_version": 1,
        "steps": [
            {
                "id": "d",
                "type": "feature",
                "feature": f"def:{GLOBAL_NAME}@{digest}",
                "inputs": ["tracks"],
            }
        ],
    }
    _ = run_pipeline(dataset, Recipe.model_validate(recipe))
    _ = define_feature(dataset, GLOBAL_NAME, GLOBAL_SOURCE.replace('"1"', '"2"'))
    recipe_file = tmp_path / "pinned.recipe.json"
    _ = recipe_file.write_text(json.dumps(recipe), encoding="utf-8")
    forget_imported_definitions()
    clear_definition_caches()
    _strip_to_content(dataset.base_dir)
    before = tree_snapshot(dataset.base_dir)

    result = invoke_ok(
        [
            "pipeline",
            "verify",
            "--manifest",
            str(dataset.manifest_path),
            "--recipe",
            f"@{recipe_file}",
            "--json",
        ]
    )

    assert_tree_unchanged(dataset.base_dir, before)
    assert json.loads(result.stdout)["ok"] is True
    assert imported_definitions() == [definition_module_name(GLOBAL_NAME, digest)]


def _leave_incomplete(root: Path, index: Path) -> None:
    """Kill a writer after it linked a generation record and before it renamed *index*."""
    view = RecordingView(OsView())

    def hook(operation: str, path: Path) -> None:
        if operation == "rename" and path == index:
            raise Killed

    view.hook = hook
    with pytest.raises(Killed):
        _ = commit_over(view, root, index, Appending("late"), SteppedClock())
    newest = records_of(root, index)[-1]
    assert newest["base"] == content_digest(index.read_bytes())
    assert newest["digest"] != newest["base"]
    assert generation_directory(root, index).is_dir()


@pytest.fixture
def incomplete(populated: ReadDataset) -> ReadDataset:
    """``populated``, with a feature index and the tracks index in an incomplete generation."""
    dataset = populated.dataset
    _leave_incomplete(populated.root, feature_index_path(dataset, SPEED_STORAGE))
    _leave_incomplete(populated.root, tracks_index_path(dataset))
    return populated


@pytest.mark.parametrize("verb", sorted(CLI_READS))
def test_a_cli_read_over_an_incomplete_generation_writes_nothing(
    incomplete: ReadDataset, verb: str
) -> None:
    before = tree_snapshot(incomplete.root)

    _invoke_read(incomplete, verb)

    assert_tree_unchanged(incomplete.root, before)


@pytest.mark.parametrize("read", sorted(LIBRARY_READS))
def test_a_library_read_over_an_incomplete_generation_writes_nothing(
    incomplete: ReadDataset, read: str
) -> None:
    before = tree_snapshot(incomplete.root)

    LIBRARY_READS[read](incomplete)

    assert_tree_unchanged(incomplete.root, before)


def _leave_regressed(root: Path, index: Path, name: str) -> None:
    """Commit a generation of *index* from rows file *name*, then restore its bytes.

    The newest generation replays from a rows file and its record is aged, so its
    writer is not live and nothing but the read's own refusal to repair keeps the
    file as it is.
    """
    earlier = index.read_bytes()
    relative = index.relative_to(root).as_posix()
    rows = write_rows_file(root, name, [key_append(relative, "late")])
    build = rows_build(root, rows, 1, 1, relative)
    _ = commit_over(OsView(), root, index, build, SteppedClock())
    newest = records_of(root, index)[-1]
    age_records(root, index, int(str(newest["generation"])))
    replace_file(index, earlier)
    assert content_digest(index.read_bytes()) != newest["digest"]


@pytest.fixture
def regressed(populated: ReadDataset, monkeypatch: pytest.MonkeyPatch) -> ReadDataset:
    """``populated``, with a feature index and the tracks index regressed a generation.

    A visibility limit of zero ends every wait at its first look.
    """
    dataset = populated.dataset
    _leave_regressed(populated.root, feature_index_path(dataset, SPEED_STORAGE), "1")
    _leave_regressed(populated.root, tracks_index_path(dataset), "2")
    _strip_to_content(populated.root)
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0")
    return populated


@pytest.mark.parametrize("verb", sorted(CLI_READS))
def test_a_cli_read_over_a_regressed_index_leaves_it_as_it_is(
    regressed: ReadDataset, verb: str
) -> None:
    before = tree_snapshot(regressed.root)

    _invoke_read(regressed, verb)

    assert_tree_unchanged(regressed.root, before)


def test_sizing_a_step_after_a_batch_that_is_not_visible_writes_nothing(
    populated: ReadDataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(AFTER_BATCHES_VARIABLE, "array-404")
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.5")
    before = tree_snapshot(populated.root)
    command = CLI_READS["pipeline input-size"](populated)

    result = CliRunner().invoke(
        app, [*command, "--manifest", str(populated.dataset.manifest_path), "--json"]
    )

    assert result.exit_code == REFUSED_EXIT_CODE, result.output
    assert_tree_unchanged(populated.root, before)


@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("through", ["verb", "method"])
def test_reconcile_changes_directories_only_when_it_applies(
    populated: ReadDataset,
    monkeypatch: pytest.MonkeyPatch,
    through: str,
    apply: bool,
) -> None:
    """The permission is observed inside the pass, which the method runs."""
    permitted: list[bool] = []
    run = reconcile.run_reconcile

    def noted(
        reconcilers: list[IdentityReconciler],
        *,
        apply: bool,
        stop_on_error: bool = False,
    ) -> ReconcileReport:
        permitted.append(change_directories([populated.dataset.base_dir]))
        return run(reconcilers, apply=apply, stop_on_error=stop_on_error)

    monkeypatch.setattr(reconcile, "run_reconcile", noted)

    if through == "method":
        _ = populated.dataset.reconcile(apply=apply)
    else:
        flags = ["--apply"] if apply else []
        manifest = str(populated.dataset.manifest_path)
        _ = invoke_ok(["reconcile", *flags, "--manifest", manifest])

    assert permitted == [apply]
