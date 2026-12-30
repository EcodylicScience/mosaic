"""A feature and an op that read several camera variants of one sequence.

No registered feature has a ``CameraViews`` field, so the tests of a recipe, a
plan and a run over views register these. :class:`ViewsFeature` hands
``apply_views`` the table of each camera and returns them one below the other,
each with its camera in ``camera``. :class:`ViewsReader` is the same feature
without ``apply_views``, and :class:`ParallelViewsFeature` one that a worker
process can run. :class:`ViewsBelow` is a step that a recipe can put below one.
:class:`ViewsOp` writes tracks, so a step can read it through ``tracks``.
:class:`StackedViewsBelow` is a :class:`ViewsBelow` over runs of disjoint entries.
:func:`lose_feature_row`, :func:`lose_feature_output` and :func:`record_no_rows`
take rows and outputs from under a stored run.
"""

from __future__ import annotations

import json
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar

import pandas as pd
import pytest

from mosaic.core import params as params_module
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.json_value import JsonValue
from mosaic.core.params import Params
from mosaic.core.pipeline._utils import ResolvedScope, hash_params
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.graph import Recipe
from mosaic.core.pipeline.index import feature_index_path, feature_run_root
from mosaic.core.pipeline.job import JobContext
from mosaic.core.pipeline.ops import OPS, Op, OpIdentity
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.types import (
    CameraViews,
    DependencyLookup,
    InputRequire,
    Inputs,
    InputStream,
    Result,
    TrackInput,
)
from mosaic.runlog import read_run, run_log_dir
from tests.helpers.camera_plans import recipe_of
from tests.helpers.catalogs import registered_features
from tests.helpers.stand_in_features import FeatureInputReader
from tests.helpers.tracks import add_tracks_table, track_table

VIEWS_FEATURE = "views-probe"
VIEWS_OP = "views-probe-op"


class ViewsParams(Params):
    views: CameraViews


class ViewsInputs(Inputs[TrackInput]):
    _require: ClassVar[InputRequire] = "any"


class ViewsReader:
    """A per-entry feature with a ``CameraViews`` field and no ``apply_views``."""

    name = VIEWS_FEATURE
    version = "0.1"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = ()
    Inputs = ViewsInputs
    Params: type[params_module.Params] = ViewsParams

    def __init__(
        self,
        inputs: ViewsInputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs if inputs is not None else ViewsInputs(())
        self.params = self.Params.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df


class ViewsFeature(ViewsReader):
    """A per-entry feature over several cameras."""

    def apply_views(self, views: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        return pd.concat(
            [views[camera].assign(camera=camera) for camera in sorted(views)]
        )


class ScopeViewsFeature(ViewsFeature):
    """A :class:`ViewsFeature` whose run identity depends on its scope."""

    name = "views-probe-scope"
    scope_dependent = True


class ParallelViewsFeature(ViewsFeature):
    """A :class:`ViewsFeature` whose entries a worker pool can compute."""

    parallelizable = True


class ViewsBelow(FeatureInputReader):
    """A :class:`FeatureInputReader` that a recipe can name as a step.

    It reads feature runs, the tracks, or both.
    """

    name = "views-probe-below"

    class Inputs(Inputs[TrackInput | Result]):
        _require: ClassVar[InputRequire] = "any"


class StackedViewsBelow(ViewsBelow):
    """A :class:`ViewsBelow` that reads each entry from the one input holding it."""

    name = "views-probe-stacked"
    stacks_inputs: ClassVar[bool] = True


class ViewsOp(Op[ViewsParams]):
    """An op over several cameras that writes a tracks variant."""

    kind = VIEWS_OP
    category = "convert"
    domain = "tracking"
    writes_tracks = True
    scope_takes = "at-least-one"
    scope_dependent = False
    scope_camera = "refuses"
    Params = ViewsParams

    def plan_identity(
        self,
        ds: Dataset,
        params: ViewsParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        variant = _views_run_id(params)
        return OpIdentity(run_id=variant, tracks_variant=variant)

    def run(
        self,
        ds: Dataset,
        params: ViewsParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        return _views_run_id(params)


def _views_run_id(params: ViewsParams) -> str:
    return f"{VIEWS_OP}.0.1-{hash_params(params.identity_dump())}"


@contextmanager
def registered_views_steps() -> Generator[None]:
    """Register :class:`ViewsFeature` and :class:`ViewsOp` for the block."""
    with registered_features(ViewsFeature):
        OPS[VIEWS_OP] = ViewsOp
        try:
            yield
        finally:
            del OPS[VIEWS_OP]


def camera_variant(
    ds: Dataset,
    camera: str,
    *entries: Entry,
    composition: str = "",
    std_format: str = "trex_v1",
    moved: float = 0.0,
) -> str:
    """Write a variant of *camera* over *entries* and return its run id.

    Args:
        ds: The dataset to write into.
        camera: The camera of each row.
        entries: The ``(group, sequence)`` entries to write.
        composition: The composition each row records, by default one of the
            camera.
        std_format: The schema of each row.
        moved: What is added to each ``X``.
    """
    run_id = f"trex.0.1-{camera * 10}"
    for group, sequence in entries:
        table = track_table(group, sequence)
        table["X"] += moved
        add_tracks_table(
            ds,
            run_id,
            table,
            camera=camera,
            std_format=std_format,
            consumed_composition=composition or f"raw-{camera}",
        )
    return run_id


def camera_variants(ds: Dataset, *entries: Entry) -> dict[str, str]:
    """A variant of each of the cameras ``a`` and ``b`` over *entries*."""
    return {camera: camera_variant(ds, camera, *entries) for camera in ("a", "b")}


def speed_reference(ds: Dataset, variant: str) -> dict[str, str]:
    """Run ``speed-angvel`` over *variant* and return the reference to the run."""
    from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel

    result = run_feature(ds, SpeedAngvel(), tracks_run_id=variant)
    assert result.run_id is not None
    return {"feature": result.feature, "run_id": result.run_id}


def lose_feature_row(ds: Dataset, run: Mapping[str, str], entry: Entry) -> None:
    """Take *entry* out of the index of *run*."""
    path = feature_index_path(ds, run["feature"])
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    lost = (rows["run_id"] == run["run_id"]) & (rows["sequence"] == entry[1])
    assert lost.any()
    rows[~lost].to_csv(path, index=False)


def lose_feature_output(ds: Dataset, run: Mapping[str, str], entry: Entry) -> None:
    """Delete the output of *entry* of *run*."""
    root = feature_run_root(ds, run["feature"], run["run_id"])
    (root / f"{make_entry_key(*entry)}.parquet").unlink()


def record_no_rows(ds: Dataset, variant: str, entry: Entry) -> None:
    """Record zero rows in the tracks row of *variant* and *entry*."""
    path = tracks_index_path(ds)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    held = (rows["run_id"] == variant) & (rows["sequence"] == entry[1])
    assert held.any()
    rows.loc[held, "n_rows"] = "0"
    rows.to_csv(path, index=False)


def speed_references(
    ds: Dataset, variants: Mapping[str, str]
) -> dict[str, dict[str, str]]:
    """The :func:`speed_reference` of each camera's variant in *variants*."""
    return {camera: speed_reference(ds, run_id) for camera, run_id in variants.items()}


def views_recipe(
    views: Mapping[str, str | Mapping[str, str]], step_id: str = "lined"
) -> Recipe:
    """A recipe whose one step reads *views*, named as a literal mapping."""
    named: dict[str, JsonValue] = {
        camera: view if isinstance(view, str) else dict[str, JsonValue](view)
        for camera, view in views.items()
    }
    return recipe_of(
        {
            "id": step_id,
            "type": "feature",
            "feature": VIEWS_FEATURE,
            "inputs": [],
            "params": {"views": named},
        }
    )


def assert_run_refused(
    ds: Dataset,
    feature: ViewsReader,
    message: str,
    *,
    tracks_run_id: str | None = None,
    overlap_frames: int = 0,
    filter_start_frame: int | None = None,
    filter_end_frame: int | None = None,
    filter_start_time: float | None = None,
    filter_end_time: float | None = None,
) -> str:
    """Refuse the run of *feature*, and leave one failed attempt that names no run.

    Returns:
        The message of the refusal.
    """
    logs, tree = run_log_names(ds), features_tree(ds)

    with pytest.raises((ValueError, Refusal), match=message) as refused:
        _ = run_feature(
            ds,
            feature,
            tracks_run_id=tracks_run_id,
            overlap_frames=overlap_frames,
            filter_start_frame=filter_start_frame,
            filter_end_frame=filter_end_frame,
            filter_start_time=filter_start_time,
            filter_end_time=filter_end_time,
            execution_id="REFUSED",
        )

    assert run_log_names(ds) - logs == {"REFUSED.jsonl"}
    snapshot = read_run(run_log_dir(ds.base_dir), "REFUSED")
    assert snapshot is not None
    assert snapshot["status"] == "failed"
    assert snapshot["run_id"] == ""
    assert str(refused.value) in json.loads(snapshot["error_json"])["message"]
    assert features_tree(ds) == tree
    return str(refused.value)


def run_log_names(ds: Dataset) -> set[str]:
    """The names of the run logs of *ds*."""
    return {path.name for path in run_log_dir(ds.base_dir).glob("*.jsonl")}


def features_tree(ds: Dataset) -> set[Path]:
    """Every path under the features root of *ds*."""
    return set(ds.get_root("features").rglob("*"))
