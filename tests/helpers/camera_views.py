"""A feature and an op that read several camera variants of one sequence.

The tests of a recipe, a plan and a run over views register these small probes,
which need none of the clocks that ``align-views`` reads.
:class:`ViewsFeature` hands
``apply_views`` the table of each camera and returns them one below the other,
each with its camera in ``camera``. :class:`ViewsReader` is the same feature
without ``apply_views``, and :class:`ParallelViewsFeature` one that a worker
process can run. :class:`FramedViewsFeature`
writes the rows of one camera and names it.
:class:`ViewsBelow` is a step that a recipe can put below one.
:class:`ViewsOp` writes tracks, so a step can read it through ``tracks``.
:class:`ViewsColumns` declares ``view_columns`` and writes the columns of every
camera into one row. :class:`PairGaps` reads tracks and writes a symmetric pair
column.
:class:`StackedViewsBelow` is a :class:`ViewsBelow` over runs of disjoint entries,
and :class:`ScopeViewsBelow` one whose run identity depends on its scope.
:class:`ViewsPassThrough` leaves a run over tracks that is track-shaped, and
:class:`ViewsHeightOnly` one that carries ``Z`` and is not.
:func:`two_source_cameras` converts two cameras from raw files.
:func:`lose_feature_row`, :func:`lose_feature_output` and :func:`record_no_rows`
take rows and outputs from under a stored run. :func:`named_changed` gives the
entries of a step that status, inventory and plan name as changed.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Final, Literal

import numpy as np
import pandas as pd
import pytest

from mosaic.core import params as params_module
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.json_value import JsonValue
from mosaic.core.params import Params
from mosaic.core.pipeline._utils import ResolvedScope, hash_params
from mosaic.core.pipeline.column_contract import Column, Provides, kept
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.graph import (
    BoundRef,
    PlannedStep,
    Recipe,
    Request,
    save_recipe,
    save_request,
)
from mosaic.core.pipeline.graph.digest import recipe_digest
from mosaic.core.pipeline.index import (
    drifted_entries,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.inventory import FeatureRunRef, inventory
from mosaic.core.pipeline.inventory.model import AnyRecord
from mosaic.core.pipeline.inventory.params import read_run_params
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
    TrackInputs,
)
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.pipeline.types.data_config import (
    BOOKKEEPING_COLS,
    COLUMNS,
    META_COLS,
)
from mosaic.runlog import new_execution_id, now_iso, read_run, run_log_dir
from tests.helpers.camera_plans import recipe_of
from tests.helpers.catalogs import registered_features
from tests.helpers.converters import scanned_read_dataset
from tests.helpers.results import run_reference
from tests.helpers.source_rows import as_source_rows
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


class FramedViewsParams(ViewsParams):
    reference_camera: str
    note: str = ""
    """Read by nothing: it tells two runs of the same views apart."""


class FramedViewsFeature(ViewsFeature):
    """A :class:`ViewsFeature` whose rows are on the frames of one camera.

    It returns the table of its ``reference_camera``.
    """

    name = "views-probe-framed"
    Params: type[params_module.Params] = FramedViewsParams
    _frame_camera_param: ClassVar[str] = "reference_camera"

    def apply_views(self, views: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        assert isinstance(self.params, FramedViewsParams)
        return views[self.params.reference_camera]


class ScopeViewsFeature(ViewsFeature):
    """A :class:`ViewsFeature` whose run identity depends on its scope."""

    name = "views-probe-scope"
    scope_dependent = True


class RefusingViewsFeature(ViewsFeature):
    """A :class:`ViewsFeature` that refuses at its run what no plan reads."""

    name = "views-probe-refusing"

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        msg = "no camera of these views can be loaded"
        raise ValueError(msg)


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


class ViewsPixels(ViewsFeature):
    """A :class:`ViewsFeature` that computes in image pixels alone."""

    name = "views-probe-px"
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset({"image_px"})


class ViewsOfRuns(ViewsFeature):
    """A :class:`ViewsFeature` whose ``Inputs`` take no tracks."""

    name = "views-probe-of-runs"

    class Inputs(Inputs[Result]):
        _require: ClassVar[InputRequire] = "any"


class ScopeViewsBelow(ViewsBelow):
    """A :class:`ViewsBelow` whose run identity depends on its scope."""

    name = "views-probe-below-scope"
    scope_dependent = True


class _NoViewsParams(Params):
    pass


class ViewsPassThrough(ViewsReader):
    """A run over tracks that is track-shaped: it returns the table it was handed."""

    name = "test-views-pass"
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    Params = _NoViewsParams

    def __init__(self) -> None:
        super().__init__(ViewsInputs(("tracks",)))


class ViewsToCm(ViewsPassThrough):
    """A :class:`ViewsPassThrough` that records its output as planar centimeters."""

    name = "test-views-to-cm"

    def output_track_space(self) -> TrackSpace:
        return "plane_cm"


class ViewsHeightOnly(ViewsPassThrough):
    """A run over tracks that keeps ``Z`` and drops ``X`` and ``Y``."""

    name = "test-views-height"

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.drop(columns=["X", "Y"])


class ViewsColumns(ViewsReader):
    """A feature that writes one row per key with the columns of every camera.

    The rows of the cameras are joined on their identity columns, and each other
    column of a camera, bookkeeping and ``camera`` left out, is written as
    ``<column>__<camera>``.
    """

    name = "views-probe-columns"
    emits: EmitsLevel = "as-input"
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column(COLUMNS.frame_col),
            Column(COLUMNS.time_col),
            Column(COLUMNS.group_col),
            Column(COLUMNS.seq_col),
        ),
        view_columns=True,
    )

    def apply_views(self, views: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        tables = [views[camera] for camera in sorted(views)]
        keys = sorted(
            name for name in META_COLS if all(name in table for table in tables)
        )
        left_out = META_COLS | BOOKKEEPING_COLS | {"camera"}
        joined: pd.DataFrame | None = None
        for camera in sorted(views):
            table = views[camera]
            own = [str(name) for name in table.columns if name not in left_out]
            renamed = table[[*keys, *own]].rename(
                columns={name: f"{name}__{camera}" for name in own}
            )
            joined = (
                renamed
                if joined is None
                else joined.merge(renamed, how="outer", on=keys)
            )
        assert joined is not None
        return joined


class PairGaps:
    """A per-entry pair feature over tracks, with one symmetric column, ``gap``.

    ``gap`` is the distance between the two animals of a pair, on both rows of
    the pair.
    """

    name = "views-probe-pair-gaps"
    version = "0.1"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "pair"
    consumed_roots: tuple[str, ...] = ()
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column(COLUMNS.frame_col),
            Column("id1"),
            Column("id2"),
            Column("perspective"),
            Column("gap"),
        ),
        conditional=kept(COLUMNS.time_col, COLUMNS.group_col, COLUMNS.seq_col),
        symmetric=(Column("gap"),),
    )

    class Inputs(TrackInputs):
        pass

    class Params(Params):
        pass

    def __init__(
        self,
        inputs: PairGaps.Inputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs if inputs is not None else self.Inputs(("tracks",))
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
        keys = ["frame", "time", "group", "sequence"]
        one = df[[*keys, "id", "X", "Y"]]
        pairs = one.merge(one, on=keys, suffixes=("1", "2"))
        pairs = pairs[pairs["id1"] != pairs["id2"]]
        gap = np.hypot(pairs["X1"] - pairs["X2"], pairs["Y1"] - pairs["Y2"])
        perspective = (pairs["id1"] > pairs["id2"]).astype(int)
        out = pairs[[*keys, "id1", "id2"]].assign(perspective=perspective, gap=gap)
        return out.reset_index(drop=True)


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
    n_ids: int = 1,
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
        n_ids: The animals of each frame.
    """
    run_id = f"trex.0.1-{camera * 10}"
    for group, sequence in entries:
        table = track_table(group, sequence, n_ids=n_ids)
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


def two_source_cameras(
    root: Path, *, source: bool | Literal["b"]
) -> tuple[Dataset, dict[str, str]]:
    """Two cameras converted from raw files, those of camera ``b`` in ``raw_b``.

    The entries are ``x`` and ``y`` of the group ``g``. Camera ``b`` is a second
    conversion, which adds 100 to each ``X``. Under *source* no row keeps a
    table, and each is converted when it is read. The converter
    ``read__side_file`` must be registered.

    Returns:
        The dataset, and the variant of each camera.
    """
    ds = scanned_read_dataset(root, ("x", "y"), src_format="read__side_file")
    side = ds.base_dir / "side.txt"
    _ = side.write_text("100", encoding="utf-8")
    assert ds.convert_all_tracks().ok
    first = str(pd.read_csv(tracks_index_path(ds), dtype=str)["run_id"].iloc[0])
    assert ds.convert_all_tracks({"side": str(side)}).ok
    path = tracks_index_path(ds)
    held = pd.read_csv(path, dtype=str, keep_default_na=False)["run_id"]
    second = next(run for run in held if run != first)
    if source:
        as_source_rows(ds, variants=None if source is True else (second,))
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    of_second = rows["run_id"] == second
    rows["camera"] = of_second.map({True: "b", False: "a"})
    for label in rows.index[of_second]:
        raw = ds.resolve_path(str(rows.loc[label, "source_abs_path"]))
        copy = ds.base_dir / "raw_b" / raw.name
        copy.parent.mkdir(exist_ok=True)
        _ = shutil.copy(raw, copy)
        rows.loc[label, "source_abs_path"] = str(copy)
    rows.to_csv(path, index=False)
    return ds, {"a": first, "b": second}


def camera_variants(ds: Dataset, *entries: Entry) -> dict[str, str]:
    """A variant of each of the cameras ``a`` and ``b`` over *entries*."""
    return {camera: camera_variant(ds, camera, *entries) for camera in ("a", "b")}


def speed_reference(ds: Dataset, variant: str) -> dict[str, str]:
    """Run ``speed-angvel`` over *variant* and return the reference to the run."""
    from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel

    return run_reference(run_feature(ds, SpeedAngvel(), tracks_run_id=variant))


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


def feature_record(ds: Dataset, result: Result) -> AnyRecord:
    """The inventory record of the run *result*."""
    assert result.run_id is not None
    ref = FeatureRunRef(name=result.feature, run_id=result.run_id)
    found = inventory(ds, kinds=["feature"]).record(ref)
    assert found is not None
    return found


def named_changed(ds: Dataset, planned: PlannedStep) -> list[tuple[Entry, ...]]:
    """The entries of the run of *planned* that status, inventory and plan name.

    *planned* is the step in a plan made now.
    """
    result = Result(feature=planned.storage_name, run_id=planned.run_id)
    assert result.run_id is not None
    root = feature_run_root(ds, result.feature, result.run_id)
    params = read_run_params(root).params
    return [
        drifted_entries(ds, result.feature, result.run_id, params),
        feature_record(ds, result).drift,
        planned.drift,
    ]


def speed_references(
    ds: Dataset, variants: Mapping[str, str]
) -> dict[str, dict[str, str]]:
    """The :func:`speed_reference` of each camera's variant in *variants*."""
    return {camera: speed_reference(ds, run_id) for camera, run_id in variants.items()}


ViewsForm = Literal[
    "reference", "literal-runs", "literal-variants", "bound-runs", "bound-variants"
]
VIEWS_FORMS: Final[tuple[ViewsForm, ...]] = (
    "reference",
    "literal-runs",
    "literal-variants",
    "bound-runs",
    "bound-variants",
)


@dataclass(frozen=True)
class SpeedViews:
    """Two-camera entries with tracks and a speed run for each camera."""

    ds: Dataset
    variants: Mapping[str, str]
    runs: Mapping[str, Mapping[str, str]]

    def mapping(self, form: ViewsForm) -> dict[str, JsonValue]:
        """The views of *form*, a camera mapping for every form but a reference."""
        if form == "reference":
            return {"step": "speed-angvel", "cameras": "all"}
        if form.endswith("variants"):
            return dict[str, JsonValue](self.variants)
        return {camera: dict(run) for camera, run in self.runs.items()}


def bound_ref(result: Result) -> BoundRef:
    """The bind of a step to *result*'s run."""
    assert result.run_id is not None
    return BoundRef(feature=result.feature, run_id=result.run_id)


def views_reader(step_id: str, *inputs: str) -> dict[str, JsonValue]:
    """A step over the outputs of the steps *inputs*, ``"tracks"`` for the tracks."""
    return {
        "id": step_id,
        "type": "feature",
        "feature": ViewsBelow.name,
        "inputs": [name if name == "tracks" else {"step": name} for name in inputs],
    }


def views_recipe(
    views: Mapping[str, str | Mapping[str, str]],
    step_id: str = "lined",
    feature: str = VIEWS_FEATURE,
) -> Recipe:
    """A recipe whose one step reads *views*, named as a literal mapping."""
    named: dict[str, JsonValue] = {
        camera: view if isinstance(view, str) else dict[str, JsonValue](view)
        for camera, view in views.items()
    }
    return recipe_of(views_step(named, step_id=step_id, feature=feature))


def views_step(
    views: JsonValue,
    *,
    step_id: str = "lined",
    feature: str = VIEWS_FEATURE,
    reference_camera: str | None = None,
    op: bool = False,
) -> dict[str, JsonValue]:
    """A step that reads *views*, a mapping or a reference, and no inputs.

    It runs *feature*, or the views op under *op*, and names *reference_camera* when
    one is given.
    """
    params: dict[str, JsonValue] = {"views": views}
    if reference_camera is not None:
        params["reference_camera"] = reference_camera
    if op:
        return {"id": step_id, "type": "op", "kind": VIEWS_OP, "params": params}
    return {
        "id": step_id,
        "type": "feature",
        "feature": feature,
        "inputs": [],
        "params": params,
    }


def lined_step(
    step: str = "speed",
    cameras: str | list[str] = "all",
    *,
    op: bool = False,
    feature: str = VIEWS_FEATURE,
) -> Mapping[str, JsonValue]:
    """The step ``lined``, which reads the *cameras* of *step*, as an op under *op*."""
    listed: JsonValue = cameras if isinstance(cameras, str) else list(cameras)
    views: JsonValue = {"step": step, "cameras": listed}
    return views_step(views, feature=feature, op=op)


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


def save_unplanned_request(ds: Dataset, recipe: Recipe) -> Request:
    """Save a request of *recipe* that no plan judged.

    :func:`submit_request` refuses a recipe whose views name another camera than
    their keys. A request that was accepted before is left in a dataset all the
    same, and its readers still have to answer for it.
    """
    _ = save_recipe(ds.base_dir, recipe)
    request = Request(
        request_id=new_execution_id(),
        recipe_digest=recipe_digest(recipe),
        step_executions={step.id: new_execution_id() for step in recipe.steps},
        created_at=now_iso(),
    )
    _ = save_request(ds.base_dir, request)
    return request
