"""What status, inventory and plan say of a run over several cameras."""

from __future__ import annotations

import dataclasses
import shutil
from collections.abc import Generator, Mapping
from pathlib import Path
from typing import ClassVar, Final, Literal

import pandas as pd
import pytest

from mosaic.behavior.feature_library.helpers import entry_identity
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry, entry_token
from mosaic.core.helpers import make_entry_key
from mosaic.core.params import Params
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.graph import (
    PlannedStep,
    Recipe,
    plan_pipeline,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.input_size import step_input_size
from mosaic.core.pipeline.graph.step_preflight import EarlierResultKept
from mosaic.core.pipeline.index import (
    drifted_entries,
    feature_index,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.input_size import NO_COVARIATES
from mosaic.core.pipeline.inventory import inventory
from mosaic.core.pipeline.inventory.model import AnyRecord
from mosaic.core.pipeline.inventory.params import read_run_params
from mosaic.core.pipeline.provenance import reached_by
from mosaic.core.pipeline.run import AllEntriesFailed, run_feature
from mosaic.core.pipeline.track_space import (
    upstream_track_spaces,
    variant_track_spaces,
)
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.types import InputRequire, Inputs, Result
from mosaic.core.pipeline.verify import verify_plan
from tests.helpers import (
    MediaDeclarer,
    ViewsBelow,
    ViewsFeature,
    ViewsReader,
    add_tracks_table,
    camera_variant,
    camera_variants,
    entry_error_reasons,
    lose_feature_row,
    make_dataset,
    record_no_rows,
    output_mtimes,
    recipe_of,
    registered_features,
    result_outputs,
    speed_references,
    track_table,
    views_recipe,
    write_cameras,
)

X: Final = ("g", "x")
Y: Final = ("g", "y")
Z: Final = ("g", "z")
W: Final = ("g", "w")
STEP: Final = "lined"

Over = Literal["runs", "variants"]
OVER: Final[tuple[Over, ...]] = ("runs", "variants")


@pytest.fixture(autouse=True)
def views_feature() -> Generator[None]:
    with registered_features(ViewsFeature):
        yield


class _Lined:
    """A run of the views feature over two cameras, made by a recipe."""

    def __init__(self, ds: Dataset, over: Over, *entries: Entry) -> None:
        self.ds = ds
        self.variants = camera_variants(ds, *entries)
        self.runs: dict[str, dict[str, str]] = (
            speed_references(ds, self.variants) if over == "runs" else {}
        )
        self.views: Mapping[str, str] | Mapping[str, dict[str, str]] = (
            self.runs or self.variants
        )
        self.recipe: Recipe = views_recipe(self.views)

    def run(self) -> None:
        _ = run_pipeline(self.ds, self.recipe)

    def step(self) -> PlannedStep:
        return plan_pipeline(self.ds, self.recipe, refuse=False).step(STEP)

    def result(self) -> Result:
        planned = self.step()
        return Result(feature=planned.storage_name, run_id=planned.run_id)


def _record(ds: Dataset, result: Result) -> AnyRecord:
    [found] = [
        record
        for record in inventory(ds, kinds=["feature"]).records
        if (record.name, record.run_id) == (result.feature, result.run_id)
    ]
    return found


def _named_changed(lined: _Lined) -> list[tuple[Entry, ...]]:
    """The entries that status, inventory and plan name as changed."""
    result = lined.result()
    assert result.run_id is not None
    root = feature_run_root(lined.ds, result.feature, result.run_id)
    params = read_run_params(root).params
    return [
        drifted_entries(lined.ds, result.feature, result.run_id, params),
        _record(lined.ds, result).drift,
        lined.step().drift,
    ]


def _recompute_camera_b(lined: _Lined, entry: Entry) -> None:
    """Publish other values of *entry* for camera ``b``, and its upstream over them."""
    _ = camera_variant(lined.ds, "b", entry, composition="raw-b-again", moved=50.0)
    if lined.runs:
        _ = speed_references(lined.ds, {"b": lined.variants["b"]})


def _remove_row_of_camera_b(lined: _Lined, entry: Entry) -> None:
    """Remove the row of *entry* that the view of camera ``b`` reads."""
    if lined.runs:
        reference = lined.runs["b"]
        path = feature_index_path(lined.ds, reference["feature"])
        run_id = reference["run_id"]
    else:
        path = tracks_index_path(lined.ds)
        run_id = lined.variants["b"]
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    lost = (rows["run_id"] == run_id) & (rows["sequence"] == entry[1])
    rows[~lost].to_csv(path, index=False)


def _add_tables(ds: Dataset, scales: Mapping[str, float], composition: str) -> None:
    """Write the table of :data:`X` of each camera in *scales*, ``X`` scaled by it.

    Every row records the source composition *composition*, ``""`` for none.
    """
    for camera, scale in scales.items():
        table = track_table(*X)
        table["X"] *= scale
        add_tracks_table(
            ds,
            f"trex.0.1-{camera * 10}",
            table,
            camera=camera,
            consumed_composition=composition,
        )


def _means_by_camera(ds: Dataset, result: Result, column: str) -> dict[str, float]:
    """The mean of *column* of each camera in the output of :data:`X`."""
    assert result.run_id is not None
    root = feature_run_root(ds, result.feature, result.run_id)
    table = pd.read_parquet(root / f"{make_entry_key(*X)}.parquet")
    means = table.groupby("camera")[column].mean()
    return {str(camera): float(mean) for camera, mean in means.items()}


@pytest.mark.parametrize("composition", ["raw", ""], ids=["equal", "blank"])
@pytest.mark.parametrize("over", OVER)
def test_exchanged_camera_tables_are_named_and_computed_again(
    tmp_path: Path, over: Over, composition: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _add_tables(ds, {"a": 1.0, "b": 3.0}, composition)
    variants = {camera: f"trex.0.1-{camera * 10}" for camera in ("a", "b")}
    runs = speed_references(ds, variants) if over == "runs" else {}
    recipe = views_recipe(runs or variants)
    column = "speed" if over == "runs" else "X"
    _ = run_pipeline(ds, recipe)
    planned = plan_pipeline(ds, recipe).step(STEP)
    result = Result(feature=planned.storage_name, run_id=planned.run_id)
    before = _means_by_camera(ds, result, column)
    assert before["a"] != before["b"]

    _add_tables(ds, {"a": 3.0, "b": 1.0}, composition)
    if runs:
        assert speed_references(ds, variants) == runs

    assert result.run_id is not None
    params = read_run_params(feature_run_root(ds, result.feature, result.run_id)).params
    assert drifted_entries(ds, result.feature, result.run_id, params) == (X,)
    assert _record(ds, result).drift == (X,)
    step = plan_pipeline(ds, recipe).step(STEP)
    assert (step.run_id, step.drift) == (result.run_id, (X,))
    _ = run_pipeline(ds, recipe)
    assert _means_by_camera(ds, result, column) == {
        "a": before["b"],
        "b": before["a"],
    }
    assert drifted_entries(ds, result.feature, result.run_id, params) == ()


@pytest.mark.parametrize("over", OVER)
def test_an_entry_that_camera_b_computed_again_is_named(
    tmp_path: Path, over: Over
) -> None:
    lined = _Lined(make_dataset(tmp_path / "ds"), over, X, Y)
    lined.run()

    _recompute_camera_b(lined, X)

    assert _named_changed(lined) == [(X,), (X,), (X,)]
    lined.run()
    assert _named_changed(lined) == [(), (), ()]


@pytest.mark.parametrize("over", OVER)
def test_an_entry_that_camera_b_lost_is_named_and_then_refused(
    tmp_path: Path, over: Over
) -> None:
    lined = _Lined(make_dataset(tmp_path / "ds"), over, X, Y)
    lined.run()

    _remove_row_of_camera_b(lined, X)

    assert _named_changed(lined) == [(X,), (X,), (X,)]
    # The one entry that is computed again fails, so the attempt produces nothing.
    with pytest.raises(AllEntriesFailed):
        _ = run_feature(
            lined.ds,
            ViewsFeature(params={"views": dict(lined.views)}),
            execution_id="GONE",
        )
    assert entry_error_reasons(lined.ds.base_dir, "GONE") == {
        make_entry_key(*X): "view_missing"
    }


@pytest.mark.parametrize("allow_partial", [False, True])
@pytest.mark.parametrize("over", OVER)
def test_a_recipe_keeps_the_result_of_an_entry_that_camera_b_lost(
    tmp_path: Path, over: Over, allow_partial: bool
) -> None:
    lined = _Lined(make_dataset(tmp_path / "ds"), over, X, Y)
    lined.run()

    _remove_row_of_camera_b(lined, X)

    if not allow_partial:
        with pytest.raises(EarlierResultKept, match="g:x"):
            lined.run()
        return
    with pytest.warns(UserWarning, match="g:x"):
        _ = run_pipeline(lined.ds, lined.recipe, allow_partial=True)


@pytest.mark.parametrize("over", OVER)
def test_the_input_size_of_a_views_step_sums_its_cameras(
    tmp_path: Path, over: Over
) -> None:
    ds = make_dataset(tmp_path / "ds")
    # One entry that camera ``a`` alone holds, whose one table would give its
    # covariates to a step that does not read views.
    _ = camera_variant(ds, "a", W)
    lined = _Lined(ds, over, X, Y)
    request = submit_request(ds, lined.recipe).request

    report = step_input_size(ds, request, STEP)

    each = len(track_table(*X))
    assert report.reason == ""
    assert report.rows == 5 * each
    assert report.largest_entry_rows == 2 * each
    assert [(row.token, row.rows) for row in report.entries_to_compute_by_rows] == [
        (entry_token(*X), 2 * each),
        (entry_token(*Y), 2 * each),
        (entry_token(*W), each),
    ]
    none = dataclasses.asdict(NO_COVARIATES)
    for row in report.entries_to_compute_by_rows:
        assert row.model_dump(include=set(none)) == none


class _NoParams(Params):
    pass


class _NoInputs(Inputs[Result]):
    _require: ClassVar[InputRequire] = "empty"


class _ReadsNothing(ViewsReader):
    """A feature with neither inputs nor views."""

    name = "views-probe-nothing"
    Inputs = _NoInputs
    Params = _NoParams

    def __init__(
        self,
        inputs: _NoInputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs if inputs is not None else _NoInputs(())
        self.params = self.Params.from_overrides(params)


def test_the_input_size_of_a_step_that_reads_nothing_is_unmeasured(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = camera_variant(ds, "a", X)
    with registered_features(_ReadsNothing):
        recipe = recipe_of(
            {
                "id": "nothing",
                "type": "feature",
                "feature": _ReadsNothing.name,
                "inputs": [],
            }
        )
        request = submit_request(ds, recipe).request

        report = step_input_size(ds, request, "nothing")

    assert report.reason == "step 'nothing' reads no inputs"


@pytest.mark.parametrize("over", OVER)
def test_the_input_size_of_swapped_views_gives_the_reason_of_the_run(
    tmp_path: Path, over: Over
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X)
    views: Mapping[str, str | dict[str, str]] = (
        speed_references(ds, variants) if over == "runs" else variants
    )
    swapped = {"a": views["b"], "b": views["a"]}
    with pytest.raises(ValueError, match="camera") as refused:
        _ = run_feature(ds, ViewsFeature(params={"views": swapped}))
    recipe = views_recipe(swapped)
    request = submit_request(ds, recipe).request

    report = step_input_size(ds, request, STEP)

    assert report.inputs_ready is False
    assert report.reason == str(refused.value)


class _ViewsEvaluation(ViewsFeature):
    name = "views-probe-evaluation"
    report_file: ClassVar[str] = "report.json"


def test_an_evaluation_over_views_is_not_verified(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X)
    with registered_features(_ViewsEvaluation):
        recipe = recipe_of(
            {
                "id": STEP,
                "type": "feature",
                "feature": _ViewsEvaluation.name,
                "inputs": [],
                "params": {"views": dict(variants)},
            }
        )
        _ = run_pipeline(ds, recipe)

        report = verify_plan(ds, plan_pipeline(ds, recipe))

    [verdict] = report.steps
    assert (verdict.status, verdict.reason) == ("skipped", "it reads several cameras")


@pytest.mark.parametrize("over", OVER)
def test_an_unchanged_dataset_names_no_entry_and_serves_the_run(
    tmp_path: Path, over: Over
) -> None:
    lined = _Lined(make_dataset(tmp_path / "ds"), over, X, Y)
    lined.run()
    written = output_mtimes(lined.ds, lined.result())

    assert _named_changed(lined) == [(), (), ()]
    assert lined.step().status == "complete"
    lined.run()
    assert output_mtimes(lined.ds, lined.result()) == written


@pytest.mark.parametrize("camera", ["a", "b"])
def test_provenance_reaches_a_views_run_through_each_view(
    tmp_path: Path, camera: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X)
    runs = speed_references(ds, variants)
    declared = run_feature(ds, MediaDeclarer(), tracks_run_id=variants[camera])
    runs[camera] = {"feature": declared.feature, "run_id": str(declared.run_id)}
    result = run_feature(ds, ViewsFeature(params={"views": runs}))

    reached = reached_by(ds, [X], "media_raw")

    assert sorted(zip(reached["name"], reached["via"], strict=True)) == sorted(
        [(declared.feature, "direct"), (result.feature, "inputs")]
    )


@pytest.mark.parametrize("over", OVER)
def test_a_views_run_is_in_the_track_space_of_its_views(
    tmp_path: Path, over: Over
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X)
    entries = frozenset({X})
    views: Mapping[str, object] = variants
    if over == "runs":
        views = {camera: _passed(ds, run_id) for camera, run_id in variants.items()}
    result = run_feature(ds, ViewsFeature(params={"views": views}))
    assert result.run_id is not None

    spaces = upstream_track_spaces(ds, result.feature, result.run_id, entries, {})

    expected = variant_track_spaces(ds, variants["a"], entries, {})
    assert expected
    assert spaces == expected


def _passed(ds: Dataset, variant: str) -> dict[str, str]:
    """The reference to a run over *variant* whose output is track-shaped."""
    result = run_feature(ds, MediaDeclarer(), tracks_run_id=variant)
    return {"feature": result.feature, "run_id": str(result.run_id)}


def _empty_entry(ds: Dataset, run_id: str, entry: Entry) -> None:
    """Leave the table of *entry* in the variant *run_id* without a row."""
    key = make_entry_key(*entry)
    table = tracks_variant_root(ds.get_root("tracks"), run_id) / f"{key}.parquet"
    pd.read_parquet(table).iloc[0:0].to_parquet(table)
    record_no_rows(ds, run_id, entry)


def test_an_entry_that_no_camera_holds_rows_of_is_settled_over_runs(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X, Z)
    for run_id in variants.values():
        _empty_entry(ds, run_id, Z)
    runs = speed_references(ds, variants)
    recipe = views_recipe(runs)

    _ = run_pipeline(ds, recipe)

    step = plan_pipeline(ds, recipe, refuse=False).step(STEP)
    record = _record(ds, Result(feature=step.storage_name, run_id=step.run_id))
    assert (step.status, step.finished) == ("complete", True)
    assert (record.status, record.drift) == ("complete", ())


def test_an_entry_that_one_camera_holds_rows_of_stays_missing_over_runs(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    variants = camera_variants(ds, X, W)
    _empty_entry(ds, variants["b"], W)
    lined_views = speed_references(ds, variants)

    result = run_feature(
        ds, ViewsFeature(params={"views": lined_views}), execution_id="ONE"
    )

    assert entry_error_reasons(ds.base_dir, "ONE") == {
        make_entry_key(*W): "view_missing"
    }
    step = plan_pipeline(ds, views_recipe(lined_views), refuse=False).step(STEP)
    assert step.status != "complete"
    assert W in _record(ds, result).coverage.missing


def test_an_entry_without_a_row_of_one_camera_stays_missing_over_variants(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = {
        "a": camera_variant(ds, "a", X, Z),
        "b": camera_variant(ds, "b", X),
    }
    _empty_entry(ds, views["a"], Z)

    result = run_feature(ds, ViewsFeature(params={"views": views}), execution_id="ONE")

    assert entry_error_reasons(ds.base_dir, "ONE") == {
        make_entry_key(*Z): "view_missing"
    }
    step = plan_pipeline(ds, views_recipe(views), refuse=False).step(STEP)
    assert step.status != "complete"
    assert Z in _record(ds, result).coverage.missing


def test_an_entry_of_tables_without_rows_is_asked_for_over_variants(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    views = camera_variants(ds, X, Z)
    for run_id in views.values():
        _empty_entry(ds, run_id, Z)
    recipe = views_recipe(views)

    step = plan_pipeline(ds, recipe, refuse=False).step(STEP)
    result = run_feature(ds, ViewsFeature(params={"views": views}), execution_id="Z")

    assert step.status != "complete"
    after = plan_pipeline(ds, recipe, refuse=False).step(STEP)
    assert after.status != "complete"
    assert Z in _record(ds, result).coverage.missing


class _Scaled(ViewsFeature):
    """A views feature that reads the media scale of camera ``a``'s entry."""

    name = "views-probe-scaled"
    _ds: Dataset | None = None
    _cameras: Mapping[Entry, str] = {}

    def bind_dataset(self, ds: Dataset) -> None:
        self._ds = ds

    def set_tracks_cameras(self, by_entry: Mapping[Entry, str]) -> None:
        self._cameras = by_entry

    def reads_media_scale(self, scope: ResolvedScope) -> bool:
        return True

    def apply_views(self, views: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
        assert self._ds is not None
        entry = entry_identity(views["a"])
        scale = self._ds.media_calibration(*entry, camera=self._cameras.get(entry))
        if scale is None:
            message = f"camera {self._cameras.get(entry)!r} records no media scale"
            raise ValueError(message)
        return super().apply_views(views)


def test_the_media_scale_of_every_view_is_read(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_cameras(ds, {X: ("a",), Y: ("a", "b")})
    _ = ds.set_media_calibration(0.1)
    views = camera_variants(ds, X, Y)
    with registered_features(_Scaled):
        recipe = recipe_of(
            {
                "id": STEP,
                "type": "feature",
                "feature": _Scaled.name,
                "inputs": [],
                "params": {"views": dict(views)},
            }
        )

        result = run_feature(ds, _Scaled(params={"views": views}), execution_id="CM")
        step = plan_pipeline(ds, recipe, refuse=False).step(STEP)
        record = _record(ds, result)

    assert sorted(result_outputs(ds, result)) == [make_entry_key(*Y)]
    assert list(entry_error_reasons(ds.base_dir, "CM")) == [make_entry_key(*X)]
    rows = feature_index(feature_index_path(ds, result.feature)).read()
    assert list(rows["sequence"]) == [Y[1]]
    assert (step.drift, record.drift) == ((), ())


class _ScaledBelow(ViewsBelow):
    """A step below views whose rows record the media scale they were made with."""

    name = "views-probe-scaled-below"

    def reads_media_scale(self, scope: ResolvedScope) -> bool:
        return True


@pytest.mark.parametrize("lost", [False, True], ids=["whole", "camera-b-run-gone"])
def test_a_media_scale_below_views_of_runs_is_not_changed_by_a_lost_run(
    tmp_path: Path, lost: bool
) -> None:
    """A step below a views run reads the scale of every camera that its views name."""
    ds = make_dataset(tmp_path / "ds")
    write_cameras(ds, {X: ("a", "b")})
    _ = ds.set_media_calibration(0.1)
    runs = speed_references(ds, camera_variants(ds, X))
    views = run_feature(ds, ViewsFeature(params={"views": runs}))
    with registered_features(_ScaledBelow):
        source = Result(feature=views.feature, run_id=views.run_id)
        below = run_feature(ds, _ScaledBelow(_ScaledBelow.Inputs((source,))))
        assert below.run_id is not None
        if lost:
            lose_feature_row(ds, runs["b"], X)
            shutil.rmtree(
                feature_run_root(ds, runs["b"]["feature"], runs["b"]["run_id"])
            )
        params = read_run_params(
            feature_run_root(ds, below.feature, below.run_id)
        ).params

        changed = drifted_entries(ds, below.feature, below.run_id, params)

    rows = feature_index(feature_index_path(ds, below.feature)).read()
    assert all(rows["consumed_media_scale"])
    assert changed == ()
