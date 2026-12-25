"""An entry whose inputs change so that a step has nothing to compute for it.

The step writes no new output, so the earlier result stays in place and indexed.
The step stops the request, and a step below it refuses to read the earlier
result, unless the request allows partial input.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Final, override

import pandas as pd
import pytest
from typer.testing import CliRunner

from mosaic.behavior.feature_library.xgboost_feature import XgboostFeature
from mosaic.cli import app

from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    CoverageShortfall,
    PipelineRun,
    Recipe,
    ScoreAnswers,
    ScoreProtocol,
    ScoreResult,
    execute_step,
    plan_pipeline,
    request_rollup,
    run_pipeline,
    score_heldout,
    submit_request,
)
from mosaic.core.pipeline import run as run_module
from mosaic.core.pipeline.graph import step as step_module
from mosaic.core.pipeline.graph.claims import FileFailureStore
from mosaic.core.pipeline.graph.score import SCORES_JSON
from mosaic.core.pipeline.graph.step import EarlierResultWarning
from mosaic.core.pipeline.graph.subset import NamedSubset
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.tracks_index import tracks_rows
from mosaic.core.pipeline.graph.resolve import StepSpec
from mosaic.core.pipeline.types import (
    Inputs,
    Result,
    TrackInput,
)
from mosaic.core.pipeline.types.feature import Feature
from mosaic.core.scope import Scope
from mosaic.runlog import new_execution_id, read_run, run_log_dir
from mosaic.tracking import register_ops
from tests.helpers import (
    AsInputFeature,
    add_tracks_table,
    add_tracks_variant,
    all_logged_events,
    calms21_dataset,
    classifier_recipe,
    copy_of,
    dataset_of_cameras,
    invoke_ok,
    make_dataset,
    recipe_of,
    registered_features,
    trex_step_variant,
)

register_ops()

VARIANT: Final = "convert-trex.0.2-1111111111"
STORAGE: Final = "test-keeps-forward__from__tracks"
EMPTIED: Final = ("", "seq_a")
KEPT: Final = ("", "seq_b")


class KeepsForward(AsInputFeature):
    """Keeps the rows of its input whose ``X`` is not negative.

    A table of negative ``X`` gives an output of no rows, and a step that reads
    that output finds no rows to compute.
    """

    name = "test-keeps-forward"
    parallelizable = True
    failing: str = ""

    class Inputs(Inputs[TrackInput | Result]):
        pass

    @override
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if str(df["sequence"].iloc[0]) == type(self).failing:
            msg = "apply failed on purpose"
            raise RuntimeError(msg)
        kept = df[df["X"] >= 0]
        return kept[["frame", "id", "sequence", "X"]].reset_index(drop=True)


class KeepsNothing(KeepsForward):
    """Writes an output of no rows for every entry, as a filter that finds no event."""

    name = "test-keeps-nothing"

    @override
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return super().apply(df).iloc[0:0]


@pytest.fixture(autouse=True)
def registered(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(KeepsForward, "failing", "")
    with registered_features(KeepsForward, KeepsNothing):
        yield


def _step(step_id: str, source: str = "") -> dict[str, JsonValue]:
    read: JsonValue = {"step": source} if source else "tracks"
    return {
        "id": step_id,
        "type": "feature",
        "feature": "test-keeps-forward",
        "inputs": [read],
    }


CHAIN: Final = Recipe.model_validate(
    {"steps": [_step("first"), _step("second", "first"), _step("third", "second")]}
)
"""``first`` writes an output of no rows for an emptied entry, ``second`` finds
nothing to compute, and ``third`` reads ``second``."""


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    dataset = make_dataset(tmp_path / "ds")
    add_tracks_variant(dataset, VARIANT, EMPTIED[1], KEPT[1], std_format="mosaic_v1")
    return dataset


def _rewrite(
    ds: Dataset,
    entry: Entry,
    change: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    variant: str = VARIANT,
    camera: str = "",
) -> None:
    """Write the tracks table of *entry* again, as *change* of what it holds."""
    rows = tracks_rows(ds)
    [std_format] = set(rows[rows["run_id"] == variant]["std_format"])
    table = ds.load_tracks(*entry, run_id=variant)
    add_tracks_table(
        ds,
        variant,
        change(table),
        std_format=str(std_format),
        camera=camera,
    )


def _emptying(table: pd.DataFrame) -> pd.DataFrame:
    return table.assign(X=-1.0)


def _moving(table: pd.DataFrame) -> pd.DataFrame:
    return table.assign(X=table["X"] + 1.0)


def _output(ds: Dataset, run: PipelineRun, step_id: str, entry: Entry) -> pd.DataFrame:
    [outcome] = [each for each in run.outcomes if each.step_id == step_id]
    root = feature_run_root(ds, _storage(ds, step_id), outcome.run_id)
    return pd.read_parquet(root / f"{entry[1]}.parquet")


def _storage(ds: Dataset, step_id: str) -> str:
    return plan_pipeline(ds, CHAIN, refuse=False).step(step_id).storage_name


def _states(run: PipelineRun) -> dict[str, str]:
    return {outcome.step_id: outcome.state for outcome in run.outcomes}


def _statuses(ds: Dataset) -> dict[str, str]:
    plan = plan_pipeline(ds, CHAIN, refuse=False)
    return {step.step_id: step.status for step in plan.steps}


def _ran(ds: Dataset) -> PipelineRun:
    return run_pipeline(ds, CHAIN)


# --- In one process ---------------------------------------------------------------


def test_a_step_that_writes_nothing_for_a_changed_entry_stops(ds: Dataset) -> None:
    before = _ran(ds)
    held = _output(ds, before, "second", EMPTIED)
    _rewrite(ds, EMPTIED, _emptying)
    errors: dict[str, Exception] = {}
    request = submit_request(ds, CHAIN).request

    with pytest.raises(CoverageShortfall) as stopped:
        _ = run_pipeline(ds, CHAIN, request=request, on_step_error=errors.__setitem__)

    assert stopped.value.step_id == "second"
    assert (stopped.value.covered, stopped.value.target) == (1, 2)
    message = str(stopped.value)
    assert EMPTIED[1] in message
    assert KEPT[1] not in message
    assert "earlier result is still in place" in message
    assert "allow_partial" in message
    assert list(errors) == ["second"]
    rollup = request_rollup(ds.base_dir, request)
    assert {each.step_id: each.status for each in rollup.steps} == {
        "first": "finished",
        "second": "failed",
        "third": "failed",
    }
    pd.testing.assert_frame_equal(_output(ds, before, "second", EMPTIED), held)


def test_the_same_request_stops_again(ds: Dataset) -> None:
    _ = _ran(ds)
    _rewrite(ds, EMPTIED, _emptying)

    for _attempt in range(2):
        with pytest.raises(CoverageShortfall, match="'second'"):
            _ = run_pipeline(ds, CHAIN)


def test_the_message_lists_a_bounded_number_of_entries(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "many")
    names = [f"seq_{number:02d}" for number in range(30)]
    add_tracks_variant(ds, VARIANT, *names, n_rows=4, std_format="mosaic_v1")
    _ = run_pipeline(ds, CHAIN)
    for name in names:
        _rewrite(ds, ("", name), _emptying)

    with pytest.raises(CoverageShortfall) as stopped:
        _ = run_pipeline(ds, CHAIN)

    message = str(stopped.value)
    assert "30 entries" in message
    assert "seq_00" in message
    assert "seq_29" not in message


def test_allow_partial_goes_on_with_the_earlier_result(ds: Dataset) -> None:
    before = _ran(ds)
    held = _output(ds, before, "second", EMPTIED)
    _rewrite(ds, EMPTIED, _emptying)

    with pytest.warns(EarlierResultWarning, match=EMPTIED[1]) as warned:
        done = run_pipeline(ds, CHAIN, allow_partial=True)

    [warning] = warned
    message = str(warning.message)
    assert "'second'" in message
    assert KEPT[1] not in message
    assert "still in place" in message
    assert "later steps read" in message
    assert _states(done) == {"first": "ran", "second": "stalled", "third": "cached"}
    [second] = [each for each in done.outcomes if each.step_id == "second"]
    assert second.stale_entries == (EMPTIED,)
    pd.testing.assert_frame_equal(_output(ds, done, "second", EMPTIED), held)
    assert _statuses(ds) == {
        "first": "complete",
        "second": "complete-but-drifted",
        "third": "complete",
    }


def test_the_step_completes_once_the_rows_are_back(ds: Dataset) -> None:
    _ = _ran(ds)
    _rewrite(ds, EMPTIED, _emptying)
    with pytest.raises(CoverageShortfall):
        _ = run_pipeline(ds, CHAIN)

    _rewrite(ds, EMPTIED, lambda table: table.assign(X=table["frame"] * 1.0))
    done = run_pipeline(ds, CHAIN)

    assert _states(done) == {"first": "ran", "second": "ran", "third": "ran"}
    assert set(_statuses(ds).values()) == {"complete"}


def test_a_scope_without_the_entry_goes_on(ds: Dataset) -> None:
    _ = _ran(ds)
    _rewrite(ds, EMPTIED, _emptying)

    done = run_pipeline(ds, CHAIN, scope=Scope(entries=[KEPT]))

    assert not done.stalled
    assert {each.state for each in done.outcomes} <= {"ran", "cached"}


# --- A step with two inputs -------------------------------------------------------

TWO_INPUTS: Final = Recipe.model_validate(
    {
        "steps": [
            _step("first"),
            {**_step("second"), "inputs": [{"step": "first"}, "tracks"]},
        ]
    }
)
"""``second`` refuses an emptied entry, since its other input still has rows."""


@pytest.mark.parametrize("cross_join", [False, True], ids=["manifest", "cross-join"])
def test_an_entry_refused_for_an_empty_input_stops(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, cross_join: bool
) -> None:
    if cross_join:
        monkeypatch.setattr(
            run_module, "CROSS_JOIN_FEATURES", frozenset({KeepsForward.name})
        )
    _ = run_pipeline(ds, TWO_INPUTS)
    _rewrite(ds, EMPTIED, _emptying)
    _rewrite(ds, KEPT, _moving)

    with pytest.raises(CoverageShortfall) as stopped:
        _ = run_pipeline(ds, TWO_INPUTS)

    assert stopped.value.step_id == "second"
    assert EMPTIED[1] in str(stopped.value)
    assert KEPT[1] not in str(stopped.value)


def test_an_entry_refused_for_an_empty_input_is_still_a_failed_entry(
    ds: Dataset,
) -> None:
    _ = run_pipeline(ds, TWO_INPUTS)
    _rewrite(ds, EMPTIED, _emptying)
    _rewrite(ds, KEPT, _moving)

    with pytest.warns(EarlierResultWarning, match=EMPTIED[1]):
        done = run_pipeline(ds, TWO_INPUTS, allow_partial=True)

    [_, second] = done.outcomes
    assert (second.state, second.stale_entries) == ("stalled", (EMPTIED,))
    assert second.failed_entries == (EMPTIED[1],)


def test_a_refused_entry_that_is_the_only_one_to_compute_stops(ds: Dataset) -> None:
    _ = run_pipeline(ds, TWO_INPUTS)
    _rewrite(ds, EMPTIED, _emptying)

    with pytest.raises(CoverageShortfall, match=EMPTIED[1]) as stopped:
        _ = run_pipeline(ds, TWO_INPUTS)

    assert stopped.value.step_id == "second"


def test_a_refused_entry_alone_goes_on_under_allow_partial(ds: Dataset) -> None:
    _ = run_pipeline(ds, TWO_INPUTS)
    _rewrite(ds, EMPTIED, _emptying)

    with pytest.warns(EarlierResultWarning, match=EMPTIED[1]):
        done = run_pipeline(ds, TWO_INPUTS, allow_partial=True)

    [_, second] = done.outcomes
    assert (second.state, second.stale_entries) == ("stalled", (EMPTIED,))
    assert second.failed_entries == (EMPTIED[1],)


@pytest.mark.parametrize("allow_partial", [False, True], ids=["stopped", "partial"])
def test_a_refused_entry_without_an_earlier_result_fails_the_run(
    ds: Dataset, allow_partial: bool
) -> None:
    _rewrite(ds, EMPTIED, _emptying)

    with pytest.raises(AllEntriesFailed):
        _ = run_pipeline(
            ds,
            TWO_INPUTS,
            scope=Scope(entries=[EMPTIED]),
            allow_partial=allow_partial,
        )


@pytest.mark.parametrize("allow_partial", [False, True], ids=["stopped", "partial"])
def test_a_refused_entry_beside_a_failed_one_fails_the_run(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, allow_partial: bool
) -> None:
    """Nothing was computed, and not every failure keeps an earlier result."""
    _ = run_pipeline(ds, TWO_INPUTS)
    _rewrite(ds, EMPTIED, _emptying)
    _rewrite(ds, KEPT, _moving)
    request = submit_request(ds, TWO_INPUTS, allow_partial=allow_partial).request
    _ = execute_step(ds, request, "first")
    monkeypatch.setattr(KeepsForward, "failing", KEPT[1])

    with pytest.raises(AllEntriesFailed):
        _ = execute_step(ds, request, "second")


@pytest.mark.parametrize("allow_partial", [False, True], ids=["stopped", "partial"])
def test_the_entry_is_computed_at_once_when_its_rows_are_back(
    ds: Dataset, allow_partial: bool
) -> None:
    """A kept entry is not a failure that backoff or quarantine count."""
    _ = run_pipeline(ds, TWO_INPUTS)
    table = ds.load_tracks(*EMPTIED, run_id=VARIANT)
    _rewrite(ds, EMPTIED, _emptying)
    _rewrite(ds, KEPT, _moving)
    if allow_partial:
        with pytest.warns(EarlierResultWarning):
            _ = run_pipeline(ds, TWO_INPUTS, allow_partial=True)
    else:
        with pytest.raises(CoverageShortfall):
            _ = run_pipeline(ds, TWO_INPUTS)

    _rewrite(ds, EMPTIED, lambda _: _moving(table))
    done = run_pipeline(ds, TWO_INPUTS)

    assert _states(done) == {"first": "ran", "second": "ran"}
    planned = plan_pipeline(ds, TWO_INPUTS, refuse=False)
    assert {each.status for each in planned.steps} == {"complete"}


def test_an_empty_load_of_a_cross_join_entry_stops(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        run_module, "CROSS_JOIN_FEATURES", frozenset({KeepsForward.name})
    )
    _ = _ran(ds)
    _rewrite(ds, EMPTIED, _emptying)

    with pytest.raises(CoverageShortfall, match=EMPTIED[1]):
        _ = run_pipeline(ds, CHAIN)


# --- A kept output of no rows -----------------------------------------------------


def test_a_kept_output_of_no_rows_does_not_stop(ds: Dataset) -> None:
    """A filter that found no event holds nothing that could be read for a result."""
    recipe = Recipe.model_validate(
        {
            "steps": [
                _step("first"),
                {**_step("second", "first"), "feature": KeepsNothing.name},
            ]
        }
    )
    _ = run_pipeline(ds, recipe)
    _rewrite(ds, EMPTIED, _emptying)

    for _attempt in range(2):
        done = run_pipeline(ds, recipe)

        assert not done.stalled
        assert not any(each.stale_entries for each in done.outcomes)


# --- A linked dataset -------------------------------------------------------------


def test_an_earlier_result_behind_a_link_stops(tmp_path: Path) -> None:
    source = make_dataset(tmp_path / "source")
    add_tracks_variant(source, VARIANT, EMPTIED[1], KEPT[1], std_format="mosaic_v1")
    _ = run_pipeline(source, CHAIN)
    copy = copy_of(source, tmp_path / "copy")
    table = source.load_tracks(*EMPTIED, run_id=VARIANT)
    add_tracks_table(copy, VARIANT, _emptying(table), std_format="mosaic_v1")

    with pytest.raises(CoverageShortfall, match=EMPTIED[1]) as stopped:
        _ = run_pipeline(copy, CHAIN)

    assert stopped.value.step_id == "second"


# --- Several cameras --------------------------------------------------------------

S1: Final = ("g", "s1")


def test_the_step_of_the_emptied_camera_alone_stops(tmp_path: Path) -> None:
    ds = dataset_of_cameras(tmp_path / "cameras", {S1: ["a", "b"]})
    variants = {name: trex_step_variant(ds, S1, camera=name) for name in "ab"}
    recipe = recipe_of(
        _step("first"), _step("second", "first"), _step("third", "second")
    )
    _ = run_pipeline(ds, recipe)
    _rewrite(ds, S1, _emptying, variant=variants["a"], camera="a")
    errors: dict[str, Exception] = {}

    with pytest.raises(CoverageShortfall) as stopped:
        _ = run_pipeline(ds, recipe, on_step_error=errors.__setitem__)

    assert stopped.value.step_id == "second@a"
    assert "g:s1" in str(stopped.value)
    assert list(errors) == ["second@a"]
    plan = plan_pipeline(ds, recipe, refuse=False)
    assert plan.step("third@b").status == "complete"
    assert plan.step("second@a").status == "complete-but-drifted"


# --- One process per step ---------------------------------------------------------


def _run_step_command(
    ds: Dataset, request_id: str, step_id: str, execution_id: str
) -> list[str]:
    return [
        "run",
        "--json",
        "-m",
        str(ds.manifest_path),
        "--graph-request",
        request_id,
        "--step",
        step_id,
        "--execution-id",
        execution_id,
    ]


def test_a_step_run_alone_fails(ds: Dataset) -> None:
    """The path of an executor that starts ``mosaic run`` for each step.

    The step records its failure, so the executor does not start the step below.
    """
    _ = _ran(ds)
    _rewrite(ds, EMPTIED, _emptying)
    request = submit_request(ds, CHAIN).request

    _ = invoke_ok(
        _run_step_command(
            ds, request.request_id, "first", request.execution_of("first")
        )
    )
    second = CliRunner().invoke(
        app,
        _run_step_command(
            ds, request.request_id, "second", request.execution_of("second")
        ),
    )

    assert second.exit_code != 0, second.stdout
    recorded = read_run(run_log_dir(ds.base_dir), request.execution_of("second"))
    assert recorded is not None
    assert recorded["status"] == "failed"
    assert "coverage_shortfall" in recorded["error_json"]
    assert EMPTIED[1] in recorded["error_json"]
    events = all_logged_events(ds.base_dir, request.execution_of("second"))
    assert [event["ev"] for event in events].count("started") == 1


def test_a_step_run_alone_goes_on_under_allow_partial(ds: Dataset) -> None:
    _ = _ran(ds)
    _rewrite(ds, EMPTIED, _emptying)
    request = submit_request(ds, CHAIN, allow_partial=True).request

    with pytest.warns(EarlierResultWarning, match=EMPTIED[1]):
        outcomes = [
            execute_step(ds, request, step).state
            for step in ("first", "second", "third")
        ]

    assert outcomes == ["ran", "stalled", "cached"]


# --- What does not stop -----------------------------------------------------------


def test_a_changed_entry_that_is_computed_again_goes_on(ds: Dataset) -> None:
    _ = _ran(ds)
    _rewrite(ds, EMPTIED, _moving)

    done = run_pipeline(ds, CHAIN)

    assert _states(done) == {"first": "ran", "second": "ran", "third": "ran"}
    assert not any(each.stale_entries for each in done.outcomes)


def test_a_failed_entry_is_reported_as_a_failure(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = Recipe.model_validate({"steps": [_step("first")]})
    _ = run_pipeline(ds, recipe)
    _rewrite(ds, EMPTIED, _moving)
    _rewrite(ds, KEPT, _moving)
    monkeypatch.setattr(KeepsForward, "failing", EMPTIED[1])

    done = run_pipeline(ds, recipe)

    [outcome] = done.outcomes
    assert (outcome.state, outcome.failed_entries) == ("ran", (EMPTIED[1],))
    assert outcome.stale_entries == ()


def test_a_subset_leaves_the_refusal_to_the_step_s_own_attempt(ds: Dataset) -> None:
    _ = _ran(ds)
    _rewrite(ds, EMPTIED, _emptying)
    request = submit_request(ds, CHAIN).request
    _ = execute_step(ds, request, "first")

    outcome = execute_step(
        ds,
        request,
        "second",
        execution_id=new_execution_id(),
        subset=NamedSubset(entries=(EMPTIED,)),
    )

    assert (outcome.subset, outcome.stale_entries) == ("named", (EMPTIED,))
    with pytest.raises(CoverageShortfall):
        _ = execute_step(ds, request, "second")


def test_the_refused_attempt_counts_only_the_entries_that_failed(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop for kept results is not a failure that backoff or quarantine count."""
    _ = _ran(ds)
    _rewrite(ds, EMPTIED, _emptying)
    _rewrite(ds, KEPT, _moving)
    request = submit_request(ds, CHAIN).request
    first = execute_step(ds, request, "first")
    monkeypatch.setattr(KeepsForward, "failing", KEPT[1])

    with pytest.raises(CoverageShortfall):
        _ = execute_step(ds, request, "second")

    store = FileFailureStore(ds.base_dir)
    plan = plan_pipeline(ds, CHAIN, refuse=False)
    second = plan.step("second")
    assert first.state == "ran"
    assert second.run_id is not None
    assert store.entry_record((second.storage_name, second.run_id, *KEPT)).attempts == 1
    assert store.step_record((second.storage_name, second.run_id)).attempts == 0


def test_an_entry_that_never_held_a_result_stalls_as_before(ds: Dataset) -> None:
    _rewrite(ds, EMPTIED, _emptying)

    with pytest.raises(CoverageShortfall, match="coverage did not move") as stopped:
        for _attempt in range(2):
            _ = run_pipeline(ds, CHAIN)

    assert stopped.value.step_id == "second"


def test_an_entry_another_request_computed_meanwhile_is_not_stale(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The other request computes it between this attempt's plan and its run."""
    _ = _ran(ds)
    _rewrite(ds, EMPTIED, _moving)
    other = submit_request(ds, CHAIN).request
    mine = submit_request(ds, CHAIN).request
    _ = execute_step(ds, mine, "first")
    build = step_module.build_step_feature

    def after_the_other(spec: StepSpec) -> Feature:
        monkeypatch.setattr(step_module, "build_step_feature", build)
        _ = execute_step(ds, other, "second")
        return build(spec)

    monkeypatch.setattr(step_module, "build_step_feature", after_the_other)

    outcome = execute_step(ds, mine, "second")

    assert outcome.state == "ran"
    assert outcome.stale_entries == ()


def test_an_entry_that_changes_while_it_is_computed_is_not_reported_stale(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The output is written, from the inputs as they were, and a later run repeats it."""
    recipe = Recipe.model_validate({"steps": [_step("first")]})
    _ = run_pipeline(ds, recipe)
    _rewrite(ds, EMPTIED, _moving)
    apply = KeepsForward.apply

    def changing(self: KeepsForward, df: pd.DataFrame) -> pd.DataFrame:
        monkeypatch.setattr(KeepsForward, "apply", apply)
        _rewrite(ds, EMPTIED, _moving)
        return apply(self, df)

    monkeypatch.setattr(KeepsForward, "apply", changing)

    done = run_pipeline(ds, recipe)

    [outcome] = done.outcomes
    assert (outcome.state, outcome.stale_entries) == ("ran", ())


# --- A scored study ---------------------------------------------------------------


class _Study:
    """A scored copy of a study whose test group holds ``t1`` and ``t2``."""

    def __init__(self, base: Path, *, inputs: Sequence[str] = ("pairs",)) -> None:
        self.study = calms21_dataset(
            base / "study",
            {"train": {"a": {"s1": 60}}, "test": {"a": {"t1": 60, "t2": 60}}},
            seed=11,
            n_classes=2,
        )
        _ = self.study.convert_all_tracks()
        self.study.set_splits("test", ["test"])
        document = classifier_recipe("clf").model_dump(mode="json")
        steps = [step for step in document["steps"] if step["id"] != "tracks"]
        for step in steps:
            _ = step.pop("tracks", None)
            if step["id"] in ("labeled", "clf"):
                step["inputs"] = [{"step": read} for read in inputs]
        self.recipe = Recipe.model_validate({**document, "steps": steps})
        self.out = base / "scored"

    def score(self, *, out: Path | None = None, reuse: bool = False) -> ScoreResult:
        return score_heldout(
            self.study,
            self.recipe,
            answers=ScoreAnswers(models={"clf": ["clf"]}),
            heldout="test",
            out=out or self.out,
            protocol=ScoreProtocol(perspective=0, average_over=[0, 1]),
            step_scopes={"labeled": Scope(groups=["train"])},
            reuse=reuse,
        )

    def copied(self) -> Dataset:
        return open_dataset(self.out / self.study.manifest_path.name)

    def change(
        self,
        ds: Dataset,
        sequence: str,
        change: Callable[[pd.DataFrame], pd.DataFrame],
    ) -> None:
        rows = tracks_rows(ds).query("group == 'test'")
        _rewrite(ds, ("test", sequence), change, variant=str(rows["run_id"].iloc[0]))


def _one_individual(table: pd.DataFrame) -> pd.DataFrame:
    return table.drop_duplicates("frame")


def _shifted(table: pd.DataFrame) -> pd.DataFrame:
    return table.assign(poseX0=table["poseX0"] + 5.0)


@pytest.mark.parametrize(
    "inputs", [("pairs",), ("pairs", "heading")], ids=["one-input", "two-inputs"]
)
@pytest.mark.parametrize("others_moved", [False, True], ids=["alone", "with-t2"])
def test_a_scoring_after_the_entry_emptied_stops(
    tmp_path: Path, inputs: tuple[str, ...], others_moved: bool
) -> None:
    study = _Study(tmp_path, inputs=inputs)
    _ = study.score()
    copied = study.copied()
    study.change(copied, "t1", _one_individual)
    if others_moved:
        study.change(copied, "t2", _shifted)
    scores = (study.out / SCORES_JSON).read_bytes()

    with pytest.raises(CoverageShortfall, match="test:t1") as stopped:
        _ = study.score(reuse=True)

    message = str(stopped.value)
    assert "--reuse" in message
    assert "--out" in message
    assert "allow_partial" not in message
    assert (study.out / SCORES_JSON).read_bytes() == scores


def test_a_stopped_scoring_goes_on_once_the_rows_are_back(tmp_path: Path) -> None:
    study = _Study(tmp_path)
    _ = study.score()
    copied = study.copied()
    table = copied.load_tracks(
        "test",
        "t1",
        run_id=str(tracks_rows(copied).query("group == 'test'")["run_id"].iloc[0]),
    )
    study.change(copied, "t1", _one_individual)
    with pytest.raises(CoverageShortfall):
        _ = study.score(reuse=True)

    study.change(copied, "t1", lambda _: table)
    result = study.score(reuse=True)

    [model] = result.models
    assert model.members


def test_a_stopped_scoring_goes_on_in_a_new_folder(tmp_path: Path) -> None:
    """The study still holds the rows that the copy lost."""
    study = _Study(tmp_path)
    _ = study.score()
    study.change(study.copied(), "t1", _one_individual)
    with pytest.raises(CoverageShortfall):
        _ = study.score(reuse=True)

    result = study.score(out=tmp_path / "again")

    [model] = result.models
    assert model.members


def test_a_scoring_names_the_entries_that_a_step_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The entry is scored from its earlier result, so the result says which."""
    study = _Study(tmp_path)
    first = study.score()
    assert not any("lost" in warning for warning in first.warnings)
    copied = study.copied()
    study.change(copied, "t1", _shifted)
    study.change(copied, "t2", _shifted)
    apply = XgboostFeature.apply

    def failing(self: XgboostFeature, df: pd.DataFrame) -> pd.DataFrame:
        if str(df["sequence"].iloc[0]) == "t1":
            raise RuntimeError("apply failed on purpose")
        return apply(self, df)

    monkeypatch.setattr(XgboostFeature, "apply", failing)

    result = study.score(reuse=True)

    [lost] = [warning for warning in result.warnings if "lost" in warning]
    assert lost.startswith("clf lost 1 entry: test__t1.")
    assert result.models
