"""Running a plan in this process, and the four ``mosaic pipeline`` verbs.

The no-queue path, which is what a notebook and a bare compute node have. Two
properties carry the suite: a run does what the plan said it would and records
the identifiers it resolved, and a second run of the same recipe does nothing at
all. The third is the refusal -- a step whose identity covers its scope must not
quietly run over less of it.
"""

from __future__ import annotations

import datetime
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner, Result

from mosaic.behavior.feature_library.extract_templates import ExtractTemplates
from mosaic.behavior.feature_library.global_kmeans import GlobalKMeansClustering
from mosaic.behavior.feature_library.label_statistics import LabelStatistics
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.cancel import RequestCancel, cancel_request
from mosaic.core.pipeline.error_kind import ClassifiedError, ErrorKind
from mosaic.core.pipeline.graph import run as run_module
from mosaic.core.pipeline.graph import validate as validate_module
from mosaic.core.pipeline.graph import (
    PARENT_FAILED_TYPE,
    CoverageShortfall,
    DriverLease,
    DriverRunning,
    Recipe,
    Request,
    StepOutcome,
    StepRefused,
    build_step_feature,
    check_recipe,
    driver_lease_path,
    execute_step,
    plan_pipeline,
    plan_wire,
    read_driver_lease,
    recipe_digest,
    record_step_ended,
    request_rollup,
    request_verdict_of,
    run_pipeline,
    submit_request,
    take_driver_lease,
)
from mosaic.core.pipeline.graph.recipe_store import recipe_path
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.job import Cancelled, CancelToken
from mosaic.core.pipeline.refusal import REFUSED_EXIT_CODE
from mosaic.core.pipeline.run import InputWritesNoColumns, run_feature
from mosaic.core.pipeline.types import Result as FeatureResult
from mosaic.core.pipeline.run_log import (
    JsonlRunLog,
    read_run,
    run_log_dir,
    run_log_path,
)
from mosaic.core.scope import Scope
from tests.helpers import (
    PAIR_STATISTICS_RECIPE,
    add_tracks_table,
    add_raw_track_files,
    add_tracks_variant,
    catalog_without_contract,
    chain_recipe,
    chain_with_sibling_recipe,
    convert_tracks_from_raw,
    in_pid_namespace,
    make_dataset,
    run_id_of,
    track_table,
    write_driver_lease,
)

runner = CliRunner()

type Document = dict[str, object]

VARIANT = "convert-trex.0.2-1111111111"

CHAIN: Document = {
    "schema_version": 1,
    "name": "speed then templates",
    "steps": [
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
        },
        {
            "id": "templates",
            "type": "feature",
            "feature": "extract-templates",
            "inputs": [{"step": "speed"}],
            "params": {"n_templates": 4},
        },
        {
            "id": "scaler",
            "type": "feature",
            "feature": "global-scaler",
            "inputs": [{"step": "speed"}],
            "params": {
                "templates": {"step": "templates", "pattern": "templates.parquet"}
            },
        },
    ],
}


@pytest.fixture
def tracked(tmp_path: Path) -> Dataset:
    """Two schema-valid track tables, and nothing computed."""
    dataset = make_dataset(tmp_path / "tracked")
    add_tracks_variant(dataset, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    return dataset


def _recipe_file(tmp_path: Path, document: Document) -> Path:
    path = tmp_path / "recipe.json"
    _ = path.write_text(json.dumps(document))
    return path


def _recorded_params(dataset: Dataset, run_id: str) -> str:
    """The provenance one run wrote, as text, whichever storage it landed under.

    Read off disk rather than from the plan, because what is being asked is what
    the *run* pinned -- the plan's answer is the prediction under test.
    """
    found = list(Path(dataset.get_root("features")).glob(f"*/{run_id}/params.json"))
    assert found, f"no params.json for run {run_id}"
    return found[0].read_text()


UNPINNED_CHAIN: Document = json.loads(
    json.dumps(CHAIN).replace(', "pattern": "templates.parquet"', "")
)
"""``CHAIN`` with the scaler's artifact reference naming no file.

This shape once validated, planned and ran while the scaler fitted on
``seq_a.parquet`` -- one sequence's pass-through table -- because the derived
``*.parquet`` glob matched the per-entry outputs beside the templates matrix and
they sort first.
"""


# --- the runner ------------------------------------------------------------------


def test_an_unpinned_artifact_reference_reads_the_declared_artifact(
    tracked: Dataset,
) -> None:
    """The consumer's declared type names the file, so the recipe need not.

    Two sequences, so the producer's run root holds ``seq_a.parquet`` and
    ``seq_b.parquet`` beside ``templates.parquet`` and
    ``template_provenance.parquet`` -- every arrangement in which taking the
    first sorted match is wrong. What closes it is that the scaler fits on the
    template matrix, which its own column list is read from.
    """
    recipe = Recipe.model_validate(UNPINNED_CHAIN)

    done = run_pipeline(tracked, recipe)

    assert [outcome.state for outcome in done.outcomes] == ["ran", "ran", "ran"]
    scaler = done.outcomes[-1]
    assert scaler.run_id is not None
    assert '"pattern": "templates.parquet"' in _recorded_params(tracked, scaler.run_id)

    templates_run = done.outcomes[1].run_id
    assert templates_run is not None
    produced = _table(tracked, templates_run, "templates.parquet")
    fitted = _table(tracked, scaler.run_id, "scaled_templates.parquet")
    assert list(fitted.columns) == list(produced.columns)
    assert len(fitted) == len(produced)


def _table(dataset: Dataset, run_id: str, name: str) -> pd.DataFrame:
    """One named artifact out of whichever storage *run_id* landed under."""
    found = list(Path(dataset.get_root("features")).glob(f"*/{run_id}/{name}"))
    assert found, f"no {name} for run {run_id}"
    return pd.read_parquet(found[0])


CLUSTERING: Document = {
    "schema_version": 1,
    "name": "simple clustering",
    "steps": [
        {
            "id": "smooth",
            "type": "feature",
            "feature": "trajectory-smooth",
            "inputs": ["tracks"],
        },
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": [{"step": "smooth"}],
            "params": {"step_size": 4},
        },
        {
            "id": "groups",
            "type": "feature",
            "feature": "ffgroups-metrics",
            "inputs": [{"step": "speed"}, {"step": "smooth"}],
        },
        {
            "id": "templates",
            "type": "feature",
            "feature": "extract-templates",
            "inputs": [{"step": "groups"}, {"step": "speed"}],
            "params": {"n_templates": 500},
        },
        {
            "id": "kmeans",
            "type": "feature",
            "feature": "global-kmeans",
            "inputs": [{"step": "groups"}, {"step": "speed"}],
            "params": {"templates": {"step": "templates"}, "k": 1, "n_init": 1},
        },
    ],
}
"""A k-means fit over a windowed feature, which leaves NaN at each sequence's edges.

``speed-angvel`` with ``step_size: 4`` writes NaN ``speed_step`` on the first
and last rows of every sequence. The pool holds more rows than the fixture, and
every row is a candidate template. The fixture's individuals move at a constant
speed: the finite templates are one point and ``k`` is 1.
"""


def test_a_global_fit_runs_over_a_feature_with_nan_edges(tracked: Dataset) -> None:
    """Templates are sampled from the finite rows, and k-means fits on them.

    The fit once raised scikit-learn's "Input X contains NaN", because the
    templates included the edge rows.
    """
    done = run_pipeline(tracked, Recipe.model_validate(CLUSTERING))

    assert [outcome.state for outcome in done.outcomes] == ["ran"] * 5
    templates_run = done.outcomes[3].run_id
    assert templates_run is not None
    provenance = _table(tracked, templates_run, "template_provenance.parquet")
    assert (provenance["dropped"] > 0).all()
    templates = _table(tracked, templates_run, "templates.parquet")
    assert templates.notna().all().all()


def test_a_template_step_writes_only_its_sample(tracked: Dataset) -> None:
    """Each entry's table is empty, its index row counts 0 rows, and a rerun is cached.

    The k-means step reads the template step's inputs and fits on its sample.
    """
    recipe = Recipe.model_validate(CLUSTERING)
    done = run_pipeline(tracked, recipe)

    templates_run = done.outcomes[3].run_id
    kmeans_run = done.outcomes[4].run_id
    assert templates_run is not None
    assert kmeans_run is not None
    (run_root,) = Path(tracked.get_root("features")).glob(f"*/{templates_run}")
    entries = sorted(run_root.glob("seq_*.parquet"))
    assert [path.name for path in entries] == ["seq_a.parquet", "seq_b.parquet"]
    assert all(pd.read_parquet(path).empty for path in entries)
    rows = feature_index(feature_index_path(tracked, run_root.parent.name)).read(
        run_id=templates_run
    )
    assert sorted(rows["sequence"]) == ["seq_a", "seq_b"]
    assert (rows["n_rows"] == 0).all()
    (model,) = Path(tracked.get_root("features")).glob(f"*/{kmeans_run}/model.joblib")
    fitted = GlobalKMeansClustering.ModelArtifact().from_path(model)
    assert fitted["feature_columns"] == list(
        _table(tracked, templates_run, "templates.parquet").columns
    )
    assert not _table(tracked, kmeans_run, "seq_a.parquet").empty

    again = run_pipeline(tracked, recipe)

    assert [outcome.state for outcome in again.outcomes] == ["cached"] * 5


def test_run_feature_refuses_a_template_run_as_an_input(tracked: Dataset) -> None:
    """The loader drops each entry's empty table, and the run is refused first.

    The refusal comes before the run writes its run root.
    """
    done = run_pipeline(tracked, Recipe.model_validate(CHAIN))
    templates_run = done.outcomes[1].run_id
    assert templates_run is not None
    (run_root,) = Path(tracked.get_root("features")).glob(f"*/{templates_run}")
    storage = run_root.parent.name
    kmeans = GlobalKMeansClustering(
        inputs=GlobalKMeansClustering.Inputs(
            (FeatureResult(feature=storage, run_id=templates_run),)
        ),
        params={
            "templates": {"feature": storage, "run_id": templates_run},
            "k": 1,
            "n_init": 1,
        },
    )

    with pytest.raises(
        InputWritesNoColumns, match="extract-templates writes only its sample"
    ):
        _ = run_feature(tracked, kmeans)

    assert not list(Path(tracked.get_root("features")).glob("global-kmeans*"))


def _mapping_chain(*, map_rows: bool) -> Recipe:
    """Templates of the tracks, and a ``global-tsne`` step over both.

    A ``derive-columns`` step passes the tracks' columns on to them, because
    they read no tracks themselves.
    """
    derived: Document = {
        "id": "derived",
        "type": "feature",
        "feature": "derive-columns",
        "inputs": ["tracks"],
        "params": {"columns": [{"name": "doubled", "expr": "X * 2"}]},
    }
    templates: Document = {
        "id": "templates",
        "type": "feature",
        "feature": "extract-templates",
        "inputs": [{"step": "derived"}],
        "params": {"n_templates": 40},
    }
    tsne: Document = {
        "id": "tsne",
        "type": "feature",
        "feature": "global-tsne",
        "inputs": [{"step": "derived"}],
        "params": {
            "templates": {"step": "templates"},
            "perplexity": 5,
            "map_rows": map_rows,
        },
    }
    return Recipe.model_validate(
        {"schema_version": 1, "name": "maps", "steps": [derived, templates, tsne]}
    )


@dataclass(frozen=True, slots=True)
class _Mapped:
    """The runs of one ``_mapping_chain``."""

    derived: FeatureResult[str]
    templates: FeatureResult[str]
    tsne: FeatureResult[str]
    tsne_root: Path


def _run_mapping_chain(dataset: Dataset, *, map_rows: bool) -> _Mapped:
    done = run_pipeline(dataset, _mapping_chain(map_rows=map_rows))
    results: list[FeatureResult[str]] = []
    roots: list[Path] = []
    for outcome in done.outcomes:
        assert outcome.run_id is not None
        (root,) = Path(dataset.get_root("features")).glob(f"*/{outcome.run_id}")
        roots.append(root)
        results.append(FeatureResult(feature=root.parent.name, run_id=outcome.run_id))
    derived, templates, tsne = results
    return _Mapped(derived, templates, tsne, roots[2])


def _clusters(mapped: _Mapped, **params: object) -> GlobalKMeansClustering:
    return GlobalKMeansClustering(
        inputs=GlobalKMeansClustering.Inputs((mapped.derived,)),
        params={
            "templates": mapped.templates.model_dump(),
            "k": 1,
            "n_init": 1,
            **params,
        },
    )


def test_run_feature_refuses_an_unmapped_run_as_an_input(tracked: Dataset) -> None:
    """Refused before the run root is written, and a mapped run is accepted.

    Both runs of ``global-tsne`` share one storage name.
    """
    unmapped = _run_mapping_chain(tracked, map_rows=False)
    mapped = _run_mapping_chain(tracked, map_rows=True)
    assert unmapped.tsne.feature == mapped.tsne.feature
    reader = ExtractTemplates(
        inputs=ExtractTemplates.Inputs((unmapped.tsne,)),
        params={"n_templates": 4},
    )
    features = Path(tracked.get_root("features"))
    before = sorted(features.glob("extract-templates*/*"))

    with pytest.raises(InputWritesNoColumns, match="map_rows false") as refused:
        _ = run_feature(tracked, reader)

    assert unmapped.tsne.run_id is not None
    assert (
        f"the perplexity of run {unmapped.tsne.run_id} and the mapping settings "
        "meant for the new run"
    ) in str(refused.value)
    assert "takes neither perplexity nor mapping from the fit" in str(refused.value)
    assert sorted(features.glob("extract-templates*/*")) == before
    accepted = ExtractTemplates(
        inputs=ExtractTemplates.Inputs((mapped.tsne,)),
        params={"n_templates": 4},
    )
    assert run_feature(tracked, accepted).run_id is not None


@pytest.mark.parametrize("source", ["tsne", "templates"])
def test_run_feature_refuses_a_params_reference_to_unwritten_rows(
    tracked: Dataset, source: str
) -> None:
    unmapped = _run_mapping_chain(tracked, map_rows=False)
    named = unmapped.tsne if source == "tsne" else unmapped.templates
    clusters = _clusters(unmapped, pair_filter=named.model_dump())

    with pytest.raises(InputWritesNoColumns, match="through pair_filter"):
        _ = run_feature(tracked, clusters)

    assert not list(Path(tracked.get_root("features")).glob("global-kmeans*"))


@pytest.mark.parametrize("states", [[0, 1], None], ids=["named", "collected"])
def test_run_feature_refuses_a_column_of_an_unmapped_run(
    tracked: Dataset, states: list[int] | None
) -> None:
    """A labels field that holds a ``ResultColumn`` reads that run per entry."""
    unmapped = _run_mapping_chain(tracked, map_rows=False)
    statistics = LabelStatistics(
        inputs=LabelStatistics.Inputs((unmapped.derived,)),
        params={
            "labels": {**unmapped.tsne.model_dump(), "column": "tsne_x"},
            "states": states,
        },
    )

    with pytest.raises(InputWritesNoColumns, match="through labels"):
        _ = run_feature(tracked, statistics)


def test_run_feature_accepts_a_run_without_params(tracked: Dataset) -> None:
    unmapped = _run_mapping_chain(tracked, map_rows=False)
    (unmapped.tsne_root / "params.json").unlink()
    clusters = _clusters(unmapped, pair_filter=unmapped.tsne.model_dump())

    assert run_feature(tracked, clusters).run_id is not None


def test_a_later_recipe_maps_an_unmapped_fit_through_model(tracked: Dataset) -> None:
    """The clustering runs beside the unmapped fit, and a step added later maps it.

    The added step names the fit through ``model`` and repeats its perplexity,
    so the fit is not run again.
    """
    fit_recipe = _mapping_chain(map_rows=False).model_dump(mode="json")
    steps = fit_recipe["steps"]
    perplexity = steps[-1]["params"]["perplexity"]
    steps.append(
        {
            "id": "clusters",
            "type": "feature",
            "feature": "global-kmeans",
            "inputs": [{"step": "derived"}],
            "params": {"templates": {"step": "templates"}, "k": 2, "n_init": 1},
        }
    )
    first = run_pipeline(tracked, Recipe.model_validate(fit_recipe))
    steps.append(
        {
            "id": "mapped",
            "type": "feature",
            "feature": "global-tsne",
            "inputs": [{"step": "derived"}],
            "params": {"model": {"step": "tsne"}, "perplexity": perplexity},
        }
    )

    second = run_pipeline(tracked, Recipe.model_validate(fit_recipe))

    assert [outcome.state for outcome in first.outcomes] == ["ran"] * 4
    assert [outcome.state for outcome in second.outcomes] == ["cached"] * 4 + ["ran"]
    fit_run, mapped_run = second.outcomes[2].run_id, second.outcomes[4].run_id
    assert fit_run is not None
    assert mapped_run is not None
    for sequence in ("seq_a", "seq_b"):
        assert _table(tracked, fit_run, f"{sequence}.parquet").empty
        coords = _table(tracked, mapped_run, f"{sequence}.parquet")
        assert len(coords) > 0
        assert coords[["tsne_x", "tsne_y"]].notna().all().all()
    recorded = json.loads(_recorded_params(tracked, mapped_run))
    assert recorded["_params"]["perplexity"] == perplexity


NAMED_MEASUREMENTS: Document = {
    "schema_version": 1,
    "name": "clustering on named measurements",
    "steps": [
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
            "params": {"step_size": 2},
        },
        {
            "id": "templates",
            "type": "feature",
            "feature": "extract-templates",
            "inputs": [{"step": "speed"}],
            "params": {"n_templates": 100, "columns": ["speed_step", "speed"]},
        },
        {
            "id": "scaler",
            "type": "feature",
            "feature": "global-scaler",
            "inputs": [{"step": "speed"}],
            "params": {"templates": {"step": "templates"}},
        },
        {
            "id": "scaled_templates",
            "type": "feature",
            "feature": "extract-templates",
            "inputs": [{"step": "scaler"}],
            "params": {
                "n_templates": 10,
                "strategy": "farthest_first",
                "pool": {"size": 40},
            },
        },
        {
            "id": "kmeans",
            "type": "feature",
            "feature": "global-kmeans",
            "inputs": [{"step": "scaler"}],
            "params": {"templates": {"step": "scaled_templates"}, "k": 1, "n_init": 1},
        },
    ],
}
"""A clustering on two of the four measurements of ``speed-angvel``.

The first templates name ``speed`` and ``speed_step``, and leave out ``vx`` and
``vy``. The resampled templates read the scaler's output and leave ``columns``
unset.
"""


def test_a_clustering_fits_only_the_named_measurements(tracked: Dataset) -> None:
    """The scaler writes the fitted columns alone, and every later fit reads them.

    The scaler once kept every column of its input and scaled only the fitted
    ones, and the resampled templates sampled ``vx`` and ``vy`` unscaled beside
    the two named columns.
    """
    done = run_pipeline(tracked, Recipe.model_validate(NAMED_MEASUREMENTS))

    assert [outcome.state for outcome in done.outcomes] == ["ran"] * 5
    run_ids = {outcome.step_id: outcome.run_id for outcome in done.outcomes}
    named = ["speed", "speed_step"]
    for step in ("templates", "scaled_templates"):
        run_id = run_ids[step]
        assert run_id is not None
        assert list(_table(tracked, run_id, "templates.parquet").columns) == named
    kmeans_run = run_ids["kmeans"]
    assert kmeans_run is not None
    found = list(
        Path(tracked.get_root("features")).glob(f"*/{kmeans_run}/model.joblib")
    )
    assert len(found) == 1
    model = GlobalKMeansClustering.ModelArtifact().from_path(found[0])
    assert model["feature_columns"] == named


def test_pair_clusters_are_summarized_with_one_set_of_columns(
    tmp_path: Path,
) -> None:
    """A plan and a run of a recipe that collects the states of pair clusters.

    Every entry has one row per ``id1``, ``id2`` and ``perspective``, and the
    same columns. A second run computes nothing.
    """
    dataset = make_dataset(tmp_path / "pairs")
    for sequence in ("seq_a", "seq_b"):
        # Each individual turns and changes speed, so the pair features vary.
        table = track_table("", sequence, n_rows=60, n_ids=2)
        frame = table["frame"].to_numpy(dtype=np.float64)
        identity = table["id"].to_numpy(dtype=np.float64)
        table["X"] += 3.0 * np.sin(frame / 7.0 + identity)
        table["Y"] += 3.0 * np.cos(frame / 11.0 - identity)
        table["ANGLE"] = frame / 9.0 + identity
        add_tracks_table(dataset, VARIANT, table, n_rows=60, std_format="mosaic_v1")
    recipe = Recipe.model_validate(PAIR_STATISTICS_RECIPE)

    assert check_recipe(recipe) == ()
    planned = plan_pipeline(dataset, recipe)
    assert planned.problems == ()
    done = run_pipeline(dataset, recipe)

    assert [outcome.state for outcome in done.outcomes] == ["ran"] * 5
    statistics_run = run_id_of(done, "statistics")
    assert statistics_run == planned.run_ids["statistics"]
    first = _table(dataset, statistics_run, "seq_a.parquet")
    second = _table(dataset, statistics_run, "seq_b.parquet")
    for table in (first, second):
        keys = table[["id1", "id2", "perspective"]]
        assert keys.to_numpy().tolist() == [[0, 1, 0], [1, 0, 1]]
        assert "id" not in table.columns
    assert list(first.columns) == list(second.columns)
    kmeans_run = run_id_of(done, "kmeans")
    clusters = sorted(
        {
            int(value)
            for sequence in ("seq_a", "seq_b")
            for value in _table(dataset, kmeans_run, f"{sequence}.parquet")["cluster"]
        }
    )
    usages = [name for name in first.columns if name.startswith("usage__")]
    assert usages == [f"usage__{cluster}" for cluster in clusters]

    again = run_pipeline(dataset, recipe)

    assert [outcome.state for outcome in again.outcomes] == ["cached"] * 5


def test_a_run_records_the_identifiers_the_plan_resolved(tracked: Dataset) -> None:
    """The plan is a preview, and here the preview turns out to have been right."""
    recipe = Recipe.model_validate(CHAIN)
    planned = plan_pipeline(tracked, recipe).run_ids

    done = run_pipeline(tracked, recipe)

    assert [outcome.state for outcome in done.outcomes] == ["ran", "ran", "ran"]
    assert {outcome.step_id: outcome.run_id for outcome in done.outcomes} == planned
    assert not any(outcome.diverged for outcome in done.outcomes)


def test_a_second_run_does_nothing(tracked: Dataset) -> None:
    """Every step is served from its own directory, which is what caching means."""
    recipe = Recipe.model_validate(CHAIN)
    first = run_pipeline(tracked, recipe)

    again = run_pipeline(tracked, recipe)

    assert [outcome.state for outcome in again.outcomes] == ["cached"] * 3
    assert again.ran == ()
    assert {outcome.run_id for outcome in again.outcomes} == {
        outcome.run_id for outcome in first.outcomes
    }


def test_a_step_already_computed_is_not_recomputed(tracked: Dataset) -> None:
    """A partly built graph resumes rather than starting again."""
    recipe = Recipe.model_validate(CHAIN)
    plan = plan_pipeline(tracked, recipe)
    _ = run_feature(tracked, build_step_feature(plan.step("speed").spec), track=False)

    done = run_pipeline(tracked, recipe)

    assert done.outcomes[0].state == "cached"
    assert [outcome.state for outcome in done.outcomes[1:]] == ["ran", "ran"]


SMOOTH_THEN_SPEED: Document = {
    "schema_version": 1,
    "name": "smooth then speed",
    "steps": [
        {
            "id": "smooth",
            "type": "feature",
            "feature": "trajectory-smooth",
            "inputs": ["tracks"],
        },
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": [{"step": "smooth"}],
        },
    ],
}
"""Two per-entry steps, the second reading the first's output."""


@pytest.fixture
def converted(tmp_path: Path) -> Dataset:
    """Two tables converted from raw files, each recording its source composition."""
    dataset = make_dataset(tmp_path / "converted")
    convert_tracks_from_raw(dataset, VARIANT, "seq_a", "seq_b", std_format="mosaic_v1")
    return dataset


def _output_mtimes(dataset: Dataset, run_id: str) -> dict[str, int]:
    """Each output parquet of *run_id* by file name, with its modification time."""
    root = Path(dataset.get_root("features"))
    return {
        path.name: path.stat().st_mtime_ns
        for path in root.glob(f"*/{run_id}/*.parquet")
    }


def test_a_rerun_after_a_reconversion_recomputes_only_the_moved_entries(
    converted: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    """A drifted feature step is planned as work and asked for its drifted entries."""
    recipe = Recipe.model_validate(SMOOTH_THEN_SPEED)
    _ = run_pipeline(converted, recipe)
    run_id = plan_pipeline(converted, recipe).step("smooth").run_id
    assert run_id is not None
    before = _output_mtimes(converted, run_id)

    convert_tracks_from_raw(converted, VARIANT, "seq_a", n=9, std_format="mosaic_v1")
    plan = plan_pipeline(converted, recipe)
    smooth = plan.step("smooth")

    assert smooth.status == "complete-but-drifted"
    assert smooth.drift_work == (("", "seq_a"),)
    assert smooth.spec.entries.entry_pairs == {("", "seq_a")}
    assert smooth.reason is None
    assert not smooth.is_complete
    assert not plan.is_complete

    _ = capsys.readouterr()
    done = run_pipeline(converted, recipe)
    err = capsys.readouterr().err

    assert done.outcomes[0].state == "ran"
    assert done.outcomes[0].run_id == run_id
    assert "cannot serve cached output for (,seq_a)" in err
    after = _output_mtimes(converted, run_id)
    assert after["seq_b.parquet"] == before["seq_b.parquet"]
    assert after["seq_a.parquet"] != before["seq_a.parquet"]
    assert plan_pipeline(converted, recipe).step("smooth").status == "complete"


def test_an_unchanged_rerun_serves_every_step(converted: Dataset) -> None:
    recipe = Recipe.model_validate(SMOOTH_THEN_SPEED)
    _ = run_pipeline(converted, recipe)
    plan = plan_pipeline(converted, recipe)

    again = run_pipeline(converted, recipe)

    assert plan.is_complete
    assert all(planned.spec.entries.is_unset for planned in plan.steps)
    assert [outcome.state for outcome in again.outcomes] == ["cached", "cached"]


def test_a_step_below_a_drifted_step_is_recomputed_in_the_same_run(
    converted: Dataset,
) -> None:
    """The reader drifts once its upstream records new cells."""
    recipe = Recipe.model_validate(SMOOTH_THEN_SPEED)
    _ = run_pipeline(converted, recipe)
    convert_tracks_from_raw(converted, VARIANT, "seq_a", n=9, std_format="mosaic_v1")
    plan = plan_pipeline(converted, recipe)
    assert plan.step("speed").status == "complete"

    done = run_pipeline(converted, recipe)

    assert [outcome.state for outcome in done.outcomes] == ["ran", "ran"]
    assert plan_pipeline(converted, recipe).is_complete


UNCOMPUTABLE = Scope(entries=[("", "seq_a"), ("", "seq_b"), ("", "seq_gone")])
"""A submission naming one entry more than the dataset can process.

An explicit narrowing is not widened or narrowed by what is on disk -- it is the
submission saying what it wants -- so this is a scope the graph cannot fill, which
is the state a shortfall describes. A partly-computed upstream is *not*: the
runner completes it first, which is what it is for.
"""


def test_a_scope_dependent_step_refuses_a_short_upstream(tracked: Dataset) -> None:
    """The refusal that makes a shortfall a decision rather than a default.

    ``speed`` computes what it can and is correct in doing so: its outputs are
    per entry, and the missing one arrives later under the same identifier. The
    fit below it is not like that -- over two of three entries it is a different
    artifact from the one that was asked for, under a name saying it is the same.
    """
    with pytest.raises(CoverageShortfall) as raised:
        _ = run_pipeline(tracked, Recipe.model_validate(CHAIN), scope=UNCOMPUTABLE)

    assert raised.value.step_id == "templates"
    assert raised.value.covered == 2
    assert raised.value.target == 3
    assert "seq_gone" in str(raised.value)


def test_allow_partial_is_the_gesture_that_answers_the_refusal(
    tracked: Dataset,
) -> None:
    """Recorded as a choice, and the run then proceeds over what there is.

    The fit lands somewhere other than where it was planned to -- it covers the
    entries it was actually given, and those are its name -- and the step below
    it still resolves, because what governs is what the run recorded rather than
    what the plan predicted.
    """
    done = run_pipeline(
        tracked,
        Recipe.model_validate(CHAIN),
        scope=UNCOMPUTABLE,
        allow_partial=True,
    )

    assert [outcome.state for outcome in done.outcomes] == ["ran", "ran", "ran"]
    templates = next(o for o in done.outcomes if o.step_id == "templates")
    assert templates.diverged, "its identity covers the set it was fitted on"
    scaler = next(o for o in done.outcomes if o.step_id == "scaler")
    assert templates.run_id in _recorded_params(tracked, scaler.run_id)


def test_a_partly_computed_upstream_is_completed_rather_than_refused(
    tracked: Dataset,
) -> None:
    """The case a shortfall is *not*, kept apart because the two look alike.

    Half a scope already computed is a resumable run, and the runner asks the
    step for the remainder. Only a scope nothing can fill is a shortfall.
    """
    recipe = Recipe.model_validate(CHAIN)
    plan = plan_pipeline(tracked, recipe)
    _ = run_feature(
        tracked,
        build_step_feature(plan.step("speed").spec),
        scope=Scope(entries=[("", "seq_a")]),
        track=False,
    )

    done = run_pipeline(tracked, recipe)

    assert [outcome.state for outcome in done.outcomes] == ["ran", "ran", "ran"]


def test_a_narrowed_run_covers_only_what_was_asked_for(tracked: Dataset) -> None:
    """The narrowing is the submission speaking, and the run honours it."""
    recipe = Recipe.model_validate(CHAIN)

    done = run_pipeline(tracked, recipe, scope=Scope(entries=[("", "seq_a")]))

    assert done.scope == frozenset({("", "seq_a")})
    assert all(outcome.state == "ran" for outcome in done.outcomes)


# --- the CLI ---------------------------------------------------------------------


def test_validate_says_a_good_recipe_is_good(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["pipeline", "validate", "--recipe", f"@{_recipe_file(tmp_path, CHAIN)}"]
    )

    assert result.exit_code == 0, result.output
    assert "valid" in result.stdout


def test_validate_exits_non_zero_and_names_the_fault(tmp_path: Path) -> None:
    """A recipe checked in CI has to fail the shell, not only print."""
    broken: Document = {
        "steps": [{"id": "a", "type": "feature", "feature": "no-such-feature"}]
    }
    result = runner.invoke(
        app, ["pipeline", "validate", "--recipe", f"@{_recipe_file(tmp_path, broken)}"]
    )

    assert result.exit_code == 1
    assert "no-such-feature" in result.output


@pytest.fixture
def undeclared_below_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Validation reads a catalog in which the features below ``speed`` declare no columns."""
    catalog = catalog_without_contract("extract-templates", "global-scaler")
    monkeypatch.setattr(validate_module, "declaration_catalog", lambda: catalog)


@pytest.mark.usefixtures("undeclared_below_speed")
def test_validate_opens_no_dataset(tmp_path: Path) -> None:
    """It takes no manifest at all, which is the property rather than a default."""
    result = runner.invoke(
        app,
        [
            "pipeline",
            "validate",
            "--recipe",
            f"@{_recipe_file(tmp_path, CHAIN)}",
            "--json",
        ],
    )

    payload = json.loads(result.stdout)
    assert payload["valid"] is True
    assert payload["digest"] == recipe_digest(Recipe.model_validate(CHAIN))
    assert payload["problems"] == []
    # Neither feature below speed-angvel declares the columns it reads. Both
    # are listed as unchecked, which is not a caution and leaves the recipe valid.
    assert payload["unchecked"] == ["templates", "scaler"]
    assert payload["cautions"] == []


@pytest.mark.usefixtures("undeclared_below_speed")
def test_validate_names_the_unchecked_steps_in_one_line(tmp_path: Path) -> None:
    result = runner.invoke(
        app, ["pipeline", "validate", "--recipe", f"@{_recipe_file(tmp_path, CHAIN)}"]
    )

    assert result.exit_code == 0, result.output
    assert result.stderr.splitlines() == ["Columns not checked for templates, scaler"]
    assert "caution" not in result.output


def test_show_reads_the_graph_without_a_dataset(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["pipeline", "show", "--recipe", f"@{_recipe_file(tmp_path, CHAIN)}", "--json"],
    )

    payload = json.loads(result.stdout)
    assert [step["id"] for step in payload["steps"]] == ["speed", "templates", "scaler"]
    assert {
        (edge["producer"], edge["consumer"], edge["site"]) for edge in payload["edges"]
    } == {
        ("speed", "templates", "inputs"),
        ("speed", "scaler", "inputs"),
        ("templates", "scaler", "params"),
    }


def test_show_draws_a_recipe_to_a_png_without_a_dataset(tmp_path: Path) -> None:
    target = tmp_path / "diagram.png"

    result = runner.invoke(
        app,
        [
            "pipeline",
            "show",
            "--recipe",
            f"@{_recipe_file(tmp_path, CHAIN)}",
            "--diagram",
            str(target),
        ],
    )

    assert result.exit_code == 0, result.output
    assert target.read_bytes().startswith(b"\x89PNG")
    assert "speed" in result.stdout
    assert str(target) in result.stderr


def test_show_json_names_the_diagram_it_wrote(tmp_path: Path) -> None:
    target = tmp_path / "diagram.png"

    result = runner.invoke(
        app,
        [
            "pipeline",
            "show",
            "--recipe",
            f"@{_recipe_file(tmp_path, CHAIN)}",
            "--diagram",
            str(target),
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["diagram"] == str(target)
    assert target.exists()


def test_show_refuses_a_diagram_in_a_missing_directory(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "pipeline",
            "show",
            "--recipe",
            f"@{_recipe_file(tmp_path, CHAIN)}",
            "--diagram",
            str(tmp_path / "missing" / "diagram.png"),
        ],
    )

    assert result.exit_code == 2
    assert "missing" in result.stderr


def test_show_reports_a_malformed_recipe_as_an_invalid_envelope() -> None:
    recipe = {"schema_version": 1, "steps": [{"id": "a", "type": "bogus"}]}

    result = runner.invoke(
        app, ["pipeline", "show", "--recipe", json.dumps(recipe), "--json"]
    )

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["kind"] == "invalid"
    assert payload["message"] in result.stderr
    assert [(p["step"], p["where"]) for p in payload["detail"]["problems"]] == [
        ("a", "type")
    ]


def test_plan_reports_a_malformed_recipe_as_an_invalid_envelope_on_stdout(
    tracked: Dataset,
) -> None:
    recipe = {"schema_version": 1, "steps": [{"id": "a", "type": "bogus"}]}

    result = runner.invoke(
        app,
        [
            "pipeline",
            "plan",
            "--manifest",
            str(tracked.manifest_path),
            "--recipe",
            json.dumps(recipe),
            "--json",
        ],
    )

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["kind"] == "invalid"
    assert payload["message"] in result.stderr


def test_plan_reports_identities_and_what_is_left(
    tracked: Dataset, tmp_path: Path
) -> None:
    result = runner.invoke(
        app,
        [
            "pipeline",
            "plan",
            "--recipe",
            f"@{_recipe_file(tmp_path, CHAIN)}",
            "--manifest",
            str(tracked.manifest_path),
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["complete"] is False
    assert [step["step"] for step in payload["steps"]] == [
        "speed",
        "templates",
        "scaler",
    ]
    assert all(step["run_id"] is not None for step in payload["steps"])
    assert payload["steps"][1]["reason"] == {
        "kind": "deps_incomplete",
        "blocking": ["speed"],
    }
    in_process = plan_pipeline(tracked, Recipe.model_validate(CHAIN))
    assert payload == plan_wire(in_process).model_dump(mode="json")


def test_run_executes_the_graph_and_then_finds_it_complete(
    tracked: Dataset, tmp_path: Path
) -> None:
    """The end-to-end path a person actually takes: run, then plan again."""
    recipe_path = _recipe_file(tmp_path, CHAIN)
    manifest = str(tracked.manifest_path)

    ran = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--recipe",
            f"@{recipe_path}",
            "--manifest",
            manifest,
            "--json",
        ],
    )
    assert ran.exit_code == 0, ran.output
    assert [step["state"] for step in json.loads(ran.stdout)["steps"]] == ["ran"] * 3

    again = runner.invoke(
        app,
        [
            "pipeline",
            "plan",
            "--recipe",
            f"@{recipe_path}",
            "--manifest",
            manifest,
            "--json",
        ],
    )
    assert json.loads(again.stdout)["complete"] is True


def _run_short(
    tracked: Dataset,
    tmp_path: Path,
    *flags: str,
    entries: Scope = UNCOMPUTABLE,
) -> Result:
    """``mosaic pipeline run`` over a scope a step of CHAIN cannot fully cover."""
    return runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--recipe",
            f"@{_recipe_file(tmp_path, CHAIN)}",
            "--manifest",
            str(tracked.manifest_path),
            *[
                f"--entry={group}:{sequence}"
                for group, sequence in sorted(entries.entry_pairs or ())
            ],
            *flags,
        ],
    )


def test_run_refuses_a_shortfall_with_the_refusal_exit_code(
    tracked: Dataset, tmp_path: Path
) -> None:
    # A scanned file names the third entry, so the command accepts it.
    add_raw_track_files(tracked, trex=["seq_gone"])

    result = _run_short(tracked, tmp_path)

    assert result.exit_code == REFUSED_EXIT_CODE
    assert isinstance(result.exception, SystemExit), result.exception
    assert "[mosaic] refused (coverage_shortfall)" in result.stderr
    assert "allow_partial" in result.stderr


def test_a_shortfall_is_a_json_refusal_under_json(
    tracked: Dataset, tmp_path: Path
) -> None:
    """The shape a codec refusal has, naming the step and its attempt.

    The step here stalls: its attempt finishes, and the run refuses to go on
    because coverage did not move.
    """
    # A scanned file names the entry, so the command accepts it, and no step can
    # compute it.
    add_raw_track_files(tracked, trex=["seq_gone"])

    result = _run_short(
        tracked, tmp_path, "--json", entries=Scope(entries=[("", "seq_gone")])
    )

    assert result.exit_code == REFUSED_EXIT_CODE
    payload = json.loads(result.stdout)
    assert payload["status"] == "refused"
    assert payload["reason"] == "coverage_shortfall"
    assert payload["step"] == json.loads(payload["error_json"])["step"] == "speed"
    attempt = read_run(run_log_dir(tracked.base_dir), payload["execution_id"])
    assert attempt is not None, "the attempt of the step that was refused"


POINT_MODEL_TRACKED: Document = {
    "schema_version": 1,
    "name": "track with a point model",
    "steps": [
        {
            "id": "track",
            "type": "op",
            "kind": "ultralytics",
            "params": {"model_path": "train-points.0.2-abcdef0123"},
        },
    ],
}
"""A tracker step handed a model its op does not run, which planning refuses."""


@pytest.mark.parametrize("verb", ["plan", "run", "submit"])
def test_a_model_the_op_does_not_run_is_refused_as_a_message(
    verb: str, tracked: Dataset, tmp_path: Path
) -> None:
    result = runner.invoke(
        app,
        [
            "pipeline",
            verb,
            "--recipe",
            f"@{_recipe_file(tmp_path, POINT_MODEL_TRACKED)}",
            "--manifest",
            str(tracked.manifest_path),
        ],
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit), result.exception
    assert "runs models trained by train-pose" in result.stderr


# --- the in-process driver lease ---------------------------------------------


def _finish_step(
    ds: Dataset, request: Request, step_id: str, *, state: str = "ran"
) -> StepOutcome:
    """Record *step_id*'s attempt finished, as a step that ran does."""
    execution_id = request.execution_of(step_id)
    with JsonlRunLog(run_log_path(ds.base_dir, execution_id), execution_id) as log:
        log.started(kind="feature", target=step_id, pid=os.getpid())
        log.finished()
    return StepOutcome(
        step_id=step_id,
        kind="feature",
        run_id="0.1-0000000000",
        state="stalled" if state == "stalled" else "ran",
        execution_id=execution_id,
        covered=1,
        target=2,
    )


def test_an_in_process_run_holds_the_lease_while_a_step_runs(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[DriverLease | None] = []

    def observed(ds: Dataset, request: Request, step_id: str, **kwargs: object):
        seen.append(read_driver_lease(ds.base_dir, request.request_id))
        return execute_step(ds, request, step_id, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(run_module, "execute_step", observed)

    _ = run_pipeline(tracked, chain_recipe())

    assert [
        (lease.in_process, lease.step_id, lease.step_pid)
        for lease in seen
        if lease is not None
    ] == [(True, "speed", os.getpid()), (True, "templates", os.getpid())]


def test_an_in_process_run_releases_its_lease_when_the_request_ends(
    tracked: Dataset,
) -> None:
    done = run_pipeline(tracked, chain_recipe())

    assert not driver_lease_path(tracked.base_dir, done.request_id).exists()


def test_an_in_process_run_that_stalls_keeps_its_lease_and_reads_orphaned(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The process outlives the run, as a notebook kernel does, and stops refreshing."""

    def stalls(ds: Dataset, request: Request, step_id: str, **_: object):
        return _finish_step(ds, request, step_id, state="stalled")

    monkeypatch.setattr(run_module, "execute_step", stalls)
    submitted = submit_request(tracked, chain_recipe()).request

    with pytest.raises(CoverageShortfall):
        _ = run_pipeline(tracked, chain_recipe(), request=submitted)

    lease = read_driver_lease(tracked.base_dir, submitted.request_id)
    assert lease is not None and lease.in_process
    rollup = request_rollup(tracked.base_dir, submitted)
    later = datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=1)
    assert request_verdict_of(tracked.base_dir, rollup) == "running"
    assert request_verdict_of(tracked.base_dir, rollup, now=later) == "orphaned"


def test_an_in_process_run_refuses_a_request_another_driver_holds(
    tracked: Dataset,
) -> None:
    submitted = submit_request(tracked, chain_recipe()).request
    held = write_driver_lease(tracked.base_dir, submitted.request_id, stale=False)

    with pytest.raises(DriverRunning):
        _ = run_pipeline(tracked, chain_recipe(), request=submitted)

    assert read_driver_lease(tracked.base_dir, submitted.request_id) == held
    assert request_rollup(tracked.base_dir, submitted).steps[0].status == ""


def test_an_in_process_run_refuses_the_lease_of_another_pid_namespace_with_its_pid(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A container that shares this host's name and pid names no process of ours."""
    in_pid_namespace(monkeypatch, "pid:[4026531836]")
    submitted = submit_request(tracked, chain_recipe()).request
    other = take_driver_lease(
        tracked.base_dir, submitted.request_id, in_process=True
    ).model_copy(update={"pid_ns": "pid:[4026532999]"})
    _ = driver_lease_path(tracked.base_dir, submitted.request_id).write_text(
        other.model_dump_json(indent=2), encoding="utf-8"
    )

    with pytest.raises(DriverRunning):
        _ = run_pipeline(tracked, chain_recipe(), request=submitted)

    assert read_driver_lease(tracked.base_dir, submitted.request_id) == other


def test_an_in_process_run_releases_the_lease_that_an_earlier_run_here_kept(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_pid_namespace(monkeypatch, "pid:[4026531836]")
    submitted = submit_request(tracked, chain_recipe()).request
    _ = take_driver_lease(tracked.base_dir, submitted.request_id, in_process=True)

    run = run_pipeline(tracked, chain_recipe(), request=submitted)

    assert [outcome.state for outcome in run.outcomes] == ["ran", "ran"]
    assert read_driver_lease(tracked.base_dir, submitted.request_id) is None


def test_a_cancelled_in_process_run_records_its_unended_steps_cancelled(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    def cancelled(
        ds: Dataset,
        request: Request,
        step_id: str,
        *,
        cancel_token: CancelToken,
        **_: object,
    ):
        cancel_token.cancel()
        raise Cancelled()

    monkeypatch.setattr(run_module, "execute_step", cancelled)
    submitted = submit_request(tracked, chain_recipe()).request

    with pytest.raises(Cancelled):
        _ = run_pipeline(tracked, chain_recipe(), request=submitted)

    rollup = request_rollup(tracked.base_dir, submitted)
    assert [attempt.status for attempt in rollup.steps] == ["cancelled", "cancelled"]
    assert not driver_lease_path(tracked.base_dir, submitted.request_id).exists()


def test_an_in_process_run_stops_before_a_step_a_cancel_recorded(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``mosaic cancel --request`` records the steps of an in-process run."""
    ran: list[str] = []
    cancels: list[RequestCancel] = []

    def then_cancelled(ds: Dataset, request: Request, step_id: str, **_: object):
        ran.append(step_id)
        outcome = _finish_step(ds, request, step_id)
        cancels.append(cancel_request(ds, request.request_id))
        return outcome

    monkeypatch.setattr(run_module, "execute_step", then_cancelled)
    submitted = submit_request(tracked, chain_recipe()).request

    with pytest.raises(Cancelled):
        _ = run_pipeline(tracked, chain_recipe(), request=submitted)

    assert ran == ["speed"]
    assert [(cancel.outcome, cancel.driver_pid) for cancel in cancels] == [
        ("recorded", 0)
    ]
    rollup = request_rollup(tracked.base_dir, submitted)
    assert [attempt.status for attempt in rollup.steps] == ["finished", "cancelled"]


def test_an_in_process_step_that_raises_unrecorded_leaves_no_step_named(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step that raises before its run-log exists is not this process's to wait on.

    The process outlives the run, as a notebook kernel does. A lease left naming
    the step with this pid would read it as running for as long as the kernel
    lives, and the request would never read ``orphaned``.
    """

    def raises(ds: Dataset, request: Request, step_id: str, **_: object):
        raise RuntimeError("raised before the step's attempt began")

    monkeypatch.setattr(run_module, "execute_step", raises)
    submitted = submit_request(tracked, chain_recipe()).request

    with pytest.raises(RuntimeError, match="before the step's attempt began"):
        _ = run_pipeline(tracked, chain_recipe(), request=submitted)

    lease = read_driver_lease(tracked.base_dir, submitted.request_id)
    assert lease is not None
    assert (lease.step_id, lease.step_pid) == ("", 0)
    rollup = request_rollup(tracked.base_dir, submitted)
    later = datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=1)
    assert request_verdict_of(tracked.base_dir, rollup, now=later) == "orphaned"


def _speed_raising(
    ran: list[str], error: Exception, *, error_json: str = ""
) -> Callable[..., StepOutcome]:
    """Return an ``execute_step`` under which ``speed`` raises *error*.

    With *error_json*, ``speed`` first records its attempt failed with it, and
    without one it raises before its run-log exists. Every other step finishes.
    Each step that runs is appended to *ran*.
    """

    def execute(
        ds: Dataset, request: Request, step_id: str, **_: object
    ) -> StepOutcome:
        ran.append(step_id)
        if step_id != "speed":
            return _finish_step(ds, request, step_id)
        if error_json:
            record_step_ended(
                ds,
                request.execution_of(step_id),
                step_id=step_id,
                owner="",
                status="failed",
                error_json=error_json,
            )
        raise error

    return execute


_SPEED_BROKE: Final = json.dumps({"type": "RuntimeError", "message": "broke"})
"""The ``error_json`` of a ``speed`` attempt that failed."""


def test_an_in_process_failure_ends_its_branch_and_raises_after_the_sibling(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    execute = _speed_raising(ran, RuntimeError("speed broke"), error_json=_SPEED_BROKE)
    monkeypatch.setattr(run_module, "execute_step", execute)
    submitted = submit_request(tracked, chain_with_sibling_recipe()).request

    with pytest.raises(RuntimeError, match="speed broke"):
        _ = run_pipeline(tracked, chain_with_sibling_recipe(), request=submitted)

    assert ran == ["speed", "sibling"]
    steps = {
        attempt.step_id: attempt
        for attempt in request_rollup(tracked.base_dir, submitted).steps
    }
    assert steps["sibling"].status == "finished"
    assert steps["templates"].status == "failed"
    error = json.loads(steps["templates"].error_json)
    assert (error["type"], error["parent"]) == (PARENT_FAILED_TYPE, "speed")
    assert not driver_lease_path(tracked.base_dir, submitted.request_id).exists()


def test_an_in_process_run_again_skips_the_steps_below_a_step_that_fails_again(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``templates`` is already recorded ``ParentFailed``, and is not run."""
    ran: list[str] = []
    execute = _speed_raising(ran, RuntimeError("speed broke"), error_json=_SPEED_BROKE)
    monkeypatch.setattr(run_module, "execute_step", execute)
    submitted = submit_request(tracked, chain_with_sibling_recipe()).request
    with pytest.raises(RuntimeError, match="speed broke"):
        _ = run_pipeline(tracked, chain_with_sibling_recipe(), request=submitted)
    ran.clear()

    with pytest.raises(RuntimeError, match="speed broke"):
        _ = run_pipeline(tracked, chain_with_sibling_recipe(), request=submitted)

    assert ran == ["speed", "sibling"]
    templates = read_run(
        run_log_dir(tracked.base_dir), submitted.execution_of("templates")
    )
    assert templates is not None
    assert json.loads(templates["error_json"])["type"] == PARENT_FAILED_TYPE


def test_a_refusal_that_every_step_meets_ends_an_in_process_run(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []
    refusal = StepRefused("version_moved", "speed", "a pinned version moved")
    execute = _speed_raising(ran, refusal, error_json=refusal.error_json())
    monkeypatch.setattr(run_module, "execute_step", execute)
    submitted = submit_request(tracked, chain_with_sibling_recipe()).request

    with pytest.raises(StepRefused, match="a pinned version moved"):
        _ = run_pipeline(tracked, chain_with_sibling_recipe(), request=submitted)

    assert ran == ["speed"]
    statuses = {
        attempt.step_id: attempt.status
        for attempt in request_rollup(tracked.base_dir, submitted).steps
    }
    assert statuses == {"speed": "failed", "sibling": "", "templates": ""}
    assert not driver_lease_path(tracked.base_dir, submitted.request_id).exists()


def _run_with_sibling(tracked: Dataset, tmp_path: Path) -> Result:
    """``mosaic pipeline run --json`` of the chain recipe and its sibling step."""
    recipe = _recipe_file(tmp_path, chain_with_sibling_recipe().model_dump(mode="json"))
    manifest = str(tracked.manifest_path)
    command = ["pipeline", "run", "--recipe", f"@{recipe}", "--manifest", manifest]
    return runner.invoke(app, [*command, "--json"])


def _delete(recipe: Path) -> None:
    recipe.unlink()


def _edit(recipe: Path) -> None:
    text = recipe.read_text(encoding="utf-8")
    edited = text.replace('"n_templates": 4', '"n_templates": 5')
    assert edited != text
    _ = recipe.write_text(edited, encoding="utf-8")


@pytest.mark.parametrize(
    ("spoil", "reason"),
    [
        pytest.param(_delete, "recipe_missing", id="missing"),
        pytest.param(_edit, "digest_mismatch", id="edited"),
    ],
)
def test_a_refusal_after_a_failed_step_names_the_step_that_met_it(
    tracked: Dataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spoil: Callable[[Path], None],
    reason: str,
) -> None:
    """``speed`` fails, and ``sibling`` then finds the saved recipe spoiled."""
    recipe = chain_with_sibling_recipe()
    unspoiled = [recipe_path(tracked.base_dir, recipe_digest(recipe))]

    def breaks(self: SpeedAngvel, df: pd.DataFrame) -> pd.DataFrame:
        if unspoiled:
            spoil(unspoiled.pop())
        raise RuntimeError("speed broke")

    monkeypatch.setattr(SpeedAngvel, "apply", breaks)
    result = _run_with_sibling(tracked, tmp_path)

    assert result.exit_code == REFUSED_EXIT_CODE
    payload = json.loads(result.stdout)
    assert payload["reason"] == reason
    assert payload["step"] == json.loads(payload["error_json"])["step"] == "sibling"
    attempt = read_run(run_log_dir(tracked.base_dir), payload["execution_id"])
    assert attempt is not None
    assert json.loads(attempt["error_json"])["reason"] == reason


@pytest.mark.parametrize("message", ["speed broke", ""])
def test_a_refusal_that_no_attempt_recorded_names_no_step(
    tracked: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, message: str
) -> None:
    refusal = StepRefused("recipe_missing", "", "the saved recipe is gone")
    recorded = json.dumps({"type": "RuntimeError", "message": message})
    execute = _speed_raising([], refusal, error_json=recorded)
    monkeypatch.setattr(run_module, "execute_step", execute)

    result = _run_with_sibling(tracked, tmp_path)

    assert result.exit_code == REFUSED_EXIT_CODE
    payload = json.loads(result.stdout)
    assert (payload["step"], payload["execution_id"]) == ("", "")
    assert json.loads(payload["error_json"])["step"] == ""


class _LongError(ClassifiedError):
    error_kind: ClassVar[ErrorKind] = "invalid"


def test_an_error_whose_record_is_cut_names_its_step(
    tracked: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run-log keeps the start of a long message."""
    error = _LongError("speed broke " * 400)
    recorded = json.dumps({"type": "_LongError", "message": str(error)[:2000]})
    execute = _speed_raising([], error, error_json=recorded)
    monkeypatch.setattr(run_module, "execute_step", execute)

    result = _run_with_sibling(tracked, tmp_path)

    assert result.exit_code == 1
    assert json.loads(result.stdout)["step"] == "speed"


def test_an_in_process_raise_unrecorded_runs_the_sibling_and_keeps_the_lease(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``templates`` stays unrecorded. A resume runs ``speed`` and then it."""
    ran: list[str] = []
    execute = _speed_raising(ran, RuntimeError("raised before the attempt began"))
    monkeypatch.setattr(run_module, "execute_step", execute)
    submitted = submit_request(tracked, chain_with_sibling_recipe()).request

    with pytest.raises(RuntimeError, match="before the attempt began"):
        _ = run_pipeline(tracked, chain_with_sibling_recipe(), request=submitted)

    assert ran == ["speed", "sibling"]
    statuses = {
        attempt.step_id: attempt.status
        for attempt in request_rollup(tracked.base_dir, submitted).steps
    }
    assert statuses == {"speed": "", "sibling": "finished", "templates": ""}
    assert read_driver_lease(tracked.base_dir, submitted.request_id) is not None


def test_a_failure_recorded_by_an_earlier_attempt_is_not_this_runs_record(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``speed`` raises unrecorded over its earlier failure.

    ``templates`` stays unrecorded. The earlier failure keeps it from ever
    starting. The request has failed and the lease is released.
    """
    submitted = submit_request(tracked, chain_with_sibling_recipe()).request
    record_step_ended(
        tracked,
        submitted.execution_of("speed"),
        step_id="speed",
        owner="",
        status="failed",
        error_json=_SPEED_BROKE,
    )
    ran: list[str] = []
    execute = _speed_raising(ran, RuntimeError("raised before the attempt began"))
    monkeypatch.setattr(run_module, "execute_step", execute)

    with pytest.raises(RuntimeError, match="before the attempt began"):
        _ = run_pipeline(tracked, chain_with_sibling_recipe(), request=submitted)

    assert ran == ["speed", "sibling"]
    assert (
        read_run(run_log_dir(tracked.base_dir), submitted.execution_of("templates"))
        is None
    )
    assert read_driver_lease(tracked.base_dir, submitted.request_id) is None
    assert request_rollup(tracked.base_dir, submitted).status == "failed"


def test_an_in_process_stall_leaves_its_branch_unrecorded_and_runs_the_sibling(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The request stays open, and a run with ``allow_partial`` resumes the branch."""
    ran: list[str] = []

    def speed_stalls(ds: Dataset, request: Request, step_id: str, **_: object):
        ran.append(step_id)
        state = "stalled" if step_id == "speed" else "ran"
        return _finish_step(ds, request, step_id, state=state)

    monkeypatch.setattr(run_module, "execute_step", speed_stalls)
    submitted = submit_request(tracked, chain_with_sibling_recipe()).request

    reported: dict[str, Exception] = {}

    with pytest.raises(CoverageShortfall) as raised:
        _ = run_pipeline(
            tracked,
            chain_with_sibling_recipe(),
            request=submitted,
            on_step_error=reported.__setitem__,
        )

    assert raised.value.step_id == "speed"
    assert reported == {"speed": raised.value}
    assert ran == ["speed", "sibling"]
    statuses = {
        attempt.step_id: attempt.status
        for attempt in request_rollup(tracked.base_dir, submitted).steps
    }
    assert statuses == {"speed": "finished", "sibling": "finished", "templates": ""}
    rollup = request_rollup(tracked.base_dir, submitted)
    later = datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=1)
    assert request_verdict_of(tracked.base_dir, rollup, now=later) == "orphaned"


def test_a_request_stopped_in_this_process_runs_again_at_once(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kept lease of an earlier call here does not refuse the next one.

    A notebook that meets a shortfall runs the same request again with
    ``allow_partial`` within the lease's grace.
    """
    states = iter(["stalled", "ran", "ran"])

    def steps(ds: Dataset, request: Request, step_id: str, **_: object):
        return _finish_step(ds, request, step_id, state=next(states))

    monkeypatch.setattr(run_module, "execute_step", steps)
    submitted = submit_request(tracked, chain_recipe()).request
    with pytest.raises(CoverageShortfall):
        _ = run_pipeline(tracked, chain_recipe(), request=submitted)
    assert read_driver_lease(tracked.base_dir, submitted.request_id) is not None

    done = run_pipeline(tracked, chain_recipe(), request=submitted, allow_partial=True)

    assert [outcome.step_id for outcome in done.outcomes] == ["speed", "templates"]
    assert not driver_lease_path(tracked.base_dir, submitted.request_id).exists()


# --- the supervised chain, as one request -----------------------------------------


def test_the_supervised_chain_runs_as_one_request(tmp_path: Path) -> None:
    """Convert, fit on the training groups and score on the test group, at once.

    One recipe and one request: the conversions, the features, templates and a
    scaler fitted on the training groups, labeled templates drawn from them, a
    classifier applied to the test group and its evaluation there. Step scopes
    make the split, and the labels reference pins the converted labels.
    """
    from mosaic.core.evaluation import EvaluationReport
    from mosaic.core.pipeline.fit_scope import read_fit_scope
    from mosaic.core.scope import Scope
    from tests.helpers import CONVERT_LABELS_STEP, CONVERT_TRACKS_STEP, calms21_dataset

    ds = calms21_dataset(
        tmp_path / "ds",
        {
            "train": {"a": {"s1": 300, "s2": 300, "s4": 300}},
            "test": {"a": {"s3": 300}},
        },
        seed=11,
        n_classes=3,
    )
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "supervised",
            "steps": [
                CONVERT_TRACKS_STEP,
                CONVERT_LABELS_STEP,
                {
                    "id": "speed",
                    "type": "feature",
                    "feature": "speed-angvel",
                    "inputs": ["tracks"],
                    "tracks": {"step": "tracks"},
                },
                {
                    "id": "templates",
                    "type": "feature",
                    "feature": "extract-templates",
                    "inputs": [{"step": "speed"}],
                    "params": {"n_templates": 50},
                },
                {
                    "id": "scaler",
                    "type": "feature",
                    "feature": "global-scaler",
                    "inputs": [{"step": "speed"}],
                    "params": {"templates": {"step": "templates"}},
                },
                {
                    "id": "labeled",
                    "type": "feature",
                    "feature": "extract-labeled-templates",
                    "inputs": [{"step": "scaler"}],
                    "params": {"labels": {"step": "labels"}, "n_total": 120},
                },
                {
                    "id": "classifier",
                    "type": "feature",
                    "feature": "xgboost",
                    "inputs": [{"step": "scaler"}],
                    "params": {
                        "templates": {"step": "labeled"},
                        "default_class": 0,
                        "n_estimators": 5,
                    },
                },
                {
                    "id": "evaluate",
                    "type": "feature",
                    "feature": "evaluate-labels",
                    "inputs": [{"step": "classifier"}],
                    "params": {"labels": {"step": "labels"}},
                },
            ],
        }
    )
    train, test = Scope(groups=["train"]), Scope(groups=["test"])
    scopes = {
        "templates": train,
        "labeled": train,
        "classifier": test,
        "evaluate": test,
    }

    planned = plan_pipeline(ds, recipe, step_scopes=scopes)
    run = run_pipeline(ds, recipe, step_scopes=scopes)

    assert planned.step("evaluate").run_id is None
    outcomes = {outcome.step_id: outcome for outcome in run.outcomes}
    assert [outcome.state for outcome in run.outcomes] == ["ran"] * 8
    assert (outcomes["evaluate"].covered, outcomes["evaluate"].target) == (1, 1)
    after = plan_pipeline(ds, recipe, step_scopes=scopes)
    assert after.is_complete
    for step_id in ("tracks", "labels", "speed"):
        assert outcomes[step_id].run_id == planned.step(step_id).run_id
    features = ds.get_root("features")
    classifier = after.step("classifier")
    fitted = read_fit_scope(features / classifier.storage_name / str(classifier.run_id))
    assert fitted is not None
    assert fitted.entries == (("train", "s1"), ("train", "s2"), ("train", "s4"))
    evaluate = after.step("evaluate")
    report = EvaluationReport.model_validate_json(
        (
            features / evaluate.storage_name / str(evaluate.run_id) / "metrics.json"
        ).read_text()
    )
    assert report.n_entries == 1
    assert report.n_scored > 0
