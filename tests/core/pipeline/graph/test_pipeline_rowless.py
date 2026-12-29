"""An entry whose inputs hold no rows for a step.

The step calls nothing for it and writes no index row and no output. When every
input holds zero rows for the entry, the entry owes the step nothing, so the step
is complete without it. An entry that a filter empties shows that only when it is
loaded, so the step stays partial and the run goes on.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import ClassVar, Final, override

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.column_contract import ParamIs
from mosaic.core.pipeline.commit import commit_batch
from mosaic.core.pipeline.definitions.define import define_feature
from mosaic.core.pipeline.expected_entries import write_expected_entries
from mosaic.core.pipeline.graph import (
    CoverageShortfall,
    PipelineRun,
    Recipe,
    StepRefused,
    execute_step,
    plan_pipeline,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.index import (
    DriftReads,
    feature_run_root,
    feature_run_rows,
)
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.inventory.scan import run_coverage
from mosaic.core.pipeline.run import (
    AllEntriesFailed,
    InputWritesNoColumns,
    run_feature,
)
from mosaic.core.pipeline.run_matrix import load_run_matrix
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.tracks_index import write_tracks_row
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    Result,
    TrackInput,
)
from mosaic.core.scope import Scope
from tests.helpers import (
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    AsInputFeature,
    FilteredEcho,
    PairRowsFeature,
    TracksFeature,
    add_pair_tracks,
    add_tracks_variant,
    all_logged_events,
    copy_of,
    ended_entries_of,
    execution_id,
    in_a_batch,
    make_dataset,
    registered_features,
)

VARIANT: Final = "convert-trex.0.2-1111111111"
ATTEMPT: Final = execution_id(61)
NAMES: Final = tuple(f"seq_{n}" for n in range(6))
DROPPED: Final = "seq_5"
"""The entry that ``DropsOne`` writes an output of no rows for."""


class Echo(AsInputFeature):
    """Writes the rows it reads."""

    name = "test-rowless-echo"

    class Inputs(Inputs[TrackInput | Result]):
        pass

    failing: str = ""

    @override
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if str(df["sequence"].iloc[0]) == type(self).failing:
            msg = "apply failed on purpose"
            raise RuntimeError(msg)
        return df[["frame", "id", "sequence", "X"]].reset_index(drop=True)


class DropsOne(Echo):
    """Writes an output of no rows for ``DROPPED``, as a filter that finds nothing."""

    name = "test-rowless-drops-one"

    @override
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        kept = super().apply(df)
        return kept.iloc[0:0] if str(df["sequence"].iloc[0]) == DROPPED else kept


class Fits(Echo):
    """A global fit over every entry."""

    name = "test-rowless-fit"
    category = "global"
    scope_dependent = True
    fits = True

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return (run_root / "state.json").exists()

    def fit(self, inputs: Callable[[], Iterator[tuple[str, pd.DataFrame]]]) -> None:
        self.fitted: int = sum(len(df) for _, df in inputs())

    def save_state(self, run_root: Path) -> None:
        _ = (run_root / "state.json").write_text(json.dumps({"n": self.fitted}))


class NeedsRows(Fits):
    """A global fit that fails over no rows, as a clustering does."""

    name = "test-rowless-fit-needs-rows"

    interrupted: ClassVar[bool] = False

    @override
    def fit(self, inputs: Callable[[], Iterator[tuple[str, pd.DataFrame]]]) -> None:
        if type(self).interrupted:
            raise KeyboardInterrupt
        super().fit(inputs)
        if not self.fitted:
            msg = "no rows to fit"
            raise RuntimeError(msg)


class Raises(Echo):
    """Fails every entry that it loads rows of."""

    name = "test-rowless-raises"

    @override
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        msg = "apply failed on purpose"
        raise RuntimeError(msg)


class Renames(Echo):
    """Writes the rows it reads, ``X`` named ``Y``, to merge beside ``Echo``'s."""

    name = "test-rowless-renames"

    @override
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return super().apply(df).rename(columns={"X": "Y"})


class Passes(Echo):
    """Writes the table it reads, whatever its columns."""

    name = "test-rowless-passes"

    @override
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.reset_index(drop=True)


class FitsPasses(Fits):
    """A global fit that writes the rows it reads, whatever their columns."""

    name = "test-rowless-fit-passes"

    @override
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.reset_index(drop=True)


class Stacks(Fits):
    """A global step that reads its inputs as runs over disjoint entries."""

    name = "test-rowless-stacks"
    stacks_inputs: ClassVar[bool] = True

    @override
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df.reset_index(drop=True)


class Unmapped(TracksFeature):
    """Writes the rows it reads, and an empty table per entry with ``map_rows`` off."""

    name = "test-rowless-unmapped"
    empty_output_when: ClassVar[ParamIs] = ParamIs("map_rows", negated=True)

    class Params(TracksFeature.Params):
        map_rows: bool = True

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        kept = df[["frame", "id", "sequence", "X"]].reset_index(drop=True)
        mapped = self.params.model_dump()["map_rows"]
        return kept if mapped else kept.iloc[0:0]


@pytest.fixture(autouse=True)
def registered(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(Echo, "failing", "")
    with registered_features(
        Echo,
        DropsOne,
        Fits,
        Raises,
        Renames,
        Passes,
        FitsPasses,
        Stacks,
        NeedsRows,
        PairRowsFeature,
        FilteredEcho,
        Unmapped,
    ):
        yield


def _dataset(tmp_path: Path, *, empty_tables: tuple[str, ...] = ()) -> Dataset:
    """A dataset over ``NAMES``, with a table of no rows for each of *empty_tables*."""
    ds = make_dataset(tmp_path / "ds")
    add_tracks_variant(ds, VARIANT, *NAMES, std_format="mosaic_v1")
    for name in empty_tables:
        _empty_table(ds, name)
    return ds


def _empty_table(ds: Dataset, name: str) -> None:
    """Write the tracks table of *name* again, with no rows."""
    path = tracks_variant_root(ds.get_root("tracks"), VARIANT) / f"{name}.parquet"
    pd.read_parquet(path).iloc[0:0].to_parquet(path)
    write_tracks_row(
        ds,
        run_id=VARIANT,
        group="",
        sequence=name,
        out_path=path,
        producer=VARIANT.split(".")[0],
        std_format="mosaic_v1",
        n_rows=0,
        consumed_source_roots=("tracks_raw",),
        carries_tracklets=None,
        camera="",
    )


def _step(step_id: str, feature: str, *sources: str) -> dict[str, JsonValue]:
    """A step that reads *sources*, each a step id or ``"tracks"``."""
    read: list[JsonValue] = [
        "tracks" if source == "tracks" else {"step": source}
        for source in sources or ("tracks",)
    ]
    return {"id": step_id, "type": "feature", "feature": feature, "inputs": read}


def _recipe(*steps: dict[str, JsonValue]) -> Recipe:
    return Recipe.model_validate({"steps": list(steps)})


DROPS: Final = _step("a", "test-rowless-drops-one")
IDS_WITHOUT_EMPTY_ENTRIES: Final = {
    "a": "0.1-1faca0837e",
    "b": "0.1-1faca0837e",
    "free": "0.1-13cf08df4b",
    "fit": "0.1-c0f7f1c3e3",
    "stacked": "0.1-c0f7f1c3e3",
    "j": "0.1-208826b8f9",
}
"""The ids these runs had before an entry of no rows was ever settled."""


def _states(run: PipelineRun) -> dict[str, str]:
    return {outcome.step_id: outcome.state for outcome in run.outcomes}


def _statuses(ds: Dataset, recipe: Recipe) -> dict[str, str]:
    plan = plan_pipeline(ds, recipe, refuse=False)
    return {step.step_id: step.status for step in plan.steps}


def _indexed(ds: Dataset, recipe: Recipe, step_id: str) -> set[str]:
    """The sequences the index holds a row for in the run of *step_id*."""
    step = plan_pipeline(ds, recipe, refuse=False).step(step_id)
    rows = feature_run_rows(ds, step.storage_name, step.run_id or "")
    return {str(sequence) for sequence in rows["sequence"]}


def _outputs(ds: Dataset, recipe: Recipe, step_id: str) -> set[str]:
    step = plan_pipeline(ds, recipe, refuse=False).step(step_id)
    root = feature_run_root(ds, step.storage_name, step.run_id or "")
    return {path.stem for path in root.glob("*.parquet")}


def _assert_settles(ds: Dataset, recipe: Recipe, rowless: tuple[str, ...]) -> None:
    """Run *recipe* three times: every step completes once and is then cached.

    The steps *rowless* hold neither a row nor an output of ``DROPPED``.
    """
    every = {step.id for step in recipe.steps}
    first = run_pipeline(ds, recipe)
    assert _states(first) == {step_id: "ran" for step_id in every}
    for _attempt in range(2):
        assert _states(run_pipeline(ds, recipe)) == {
            step_id: "cached" for step_id in every
        }
    assert _statuses(ds, recipe) == {step_id: "complete" for step_id in every}
    for step_id in rowless:
        assert _indexed(ds, recipe, step_id) == set(NAMES) - {DROPPED}
        assert _outputs(ds, recipe, step_id) == set(NAMES) - {DROPPED}


# --- An entry whose inputs hold no rows ----------------------------------------


def test_a_step_below_an_output_of_no_rows_is_complete(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    recipe = _recipe(DROPS, _step("b", "test-rowless-echo", "a"))
    _assert_settles(ds, recipe, ("b",))
    # The entry whose output is empty keeps its row and its file.
    assert _indexed(ds, recipe, "a") == set(NAMES)


def test_a_step_over_a_table_of_no_rows_is_complete(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, empty_tables=(DROPPED,))
    recipe = _recipe(
        _step("a", "test-rowless-echo"), _step("b", "test-rowless-fit", "a")
    )
    _assert_settles(ds, recipe, ("a", "b"))


@pytest.mark.parametrize("last", ["test-rowless-echo", "test-rowless-fit"])
def test_the_rule_follows_a_chain(tmp_path: Path, last: str) -> None:
    ds = _dataset(tmp_path)
    recipe = _recipe(DROPS, _step("b", "test-rowless-echo", "a"), _step("c", last, "b"))
    _assert_settles(ds, recipe, ("b", "c"))


def test_a_global_fit_over_a_rowless_input_completes(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    recipe = _recipe(DROPS, _step("b", "test-rowless-fit", "a"))
    _assert_settles(ds, recipe, ("b",))


def test_a_settled_run_reads_as_finished(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    recipe = _recipe(DROPS, _step("b", "test-rowless-echo", "a"))
    _ = run_pipeline(ds, recipe)
    step = plan_pipeline(ds, recipe, refuse=False).step("b")
    assert step.finished
    matrix = load_run_matrix(
        ds,
        Result(
            feature="test-rowless-echo__from__test-rowless-drops-one__from__tracks",
            run_id=step.run_id,
        ),
    )
    assert {sequence for _group, sequence in matrix.entries} == set(NAMES) - {DROPPED}


def test_a_run_coverage_counts_a_settled_entry(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    recipe = _recipe(DROPS, _step("b", "test-rowless-echo", "a"))
    _ = run_pipeline(ds, recipe)
    step = plan_pipeline(ds, recipe, refuse=False).step("b")
    target = frozenset(("", name) for name in NAMES)
    coverage = run_coverage(ds, step.storage_name, step.run_id or "", target)
    assert coverage.is_satisfied


def test_a_run_of_only_rowless_entries_is_complete(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, empty_tables=NAMES)
    recipe = _recipe(_step("a", "test-rowless-echo"))
    assert _states(run_pipeline(ds, recipe)) == {"a": "ran"}
    assert _states(run_pipeline(ds, recipe)) == {"a": "cached"}


def test_an_entry_that_gains_rows_is_computed(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, empty_tables=(DROPPED,))
    recipe = _recipe(
        _step("a", "test-rowless-echo"), _step("b", "test-rowless-fit", "a")
    )
    _ = run_pipeline(ds, recipe)

    add_tracks_variant(ds, VARIANT, DROPPED, std_format="mosaic_v1")

    assert _statuses(ds, recipe)["a"] == "partial"
    _ = run_pipeline(ds, recipe)
    assert _statuses(ds, recipe) == {"a": "complete", "b": "complete"}
    assert _outputs(ds, recipe, "a") == set(NAMES)
    assert _outputs(ds, recipe, "b") == set(NAMES)


def _blank_tracks_row_count(ds: Dataset) -> None:
    path = ds.get_root("tracks") / "index.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.loc[frame["sequence"] == DROPPED, "n_rows"] = ""
    frame.to_csv(path, index=False)


def test_an_unknown_row_count_settles_nothing(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, empty_tables=(DROPPED,))
    recipe = _recipe(_step("a", "test-rowless-echo"))
    _ = run_pipeline(ds, recipe)
    assert _statuses(ds, recipe) == {"a": "complete"}

    _blank_tracks_row_count(ds)

    assert _statuses(ds, recipe) == {"a": "partial"}


def test_a_missing_upstream_output_settles_nothing(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    recipe = _recipe(DROPS, _step("b", "test-rowless-echo", "a"))
    _ = run_pipeline(ds, recipe)
    upstream = plan_pipeline(ds, recipe, refuse=False).step("a")
    root = feature_run_root(ds, upstream.storage_name, upstream.run_id or "")

    (root / f"{DROPPED}.parquet").unlink()

    assert _statuses(ds, recipe)["b"] == "partial"


@pytest.mark.parametrize("last", ["test-rowless-echo", "test-rowless-fit"])
def test_a_chain_over_only_rowless_entries_is_complete(
    tmp_path: Path, last: str
) -> None:
    ds = _dataset(tmp_path, empty_tables=NAMES)
    recipe = _recipe(
        _step("a", "test-rowless-echo"),
        _step("b", "test-rowless-echo", "a"),
        _step("c", last, "b"),
    )
    every = ("a", "b", "c")
    assert _states(run_pipeline(ds, recipe)) == dict.fromkeys(every, "ran")
    for _attempt in range(2):
        assert _states(run_pipeline(ds, recipe)) == dict.fromkeys(every, "cached")
    assert _statuses(ds, recipe) == dict.fromkeys(every, "complete")


def test_a_repeated_run_over_a_settled_entry_is_a_cache_hit(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    reader = _upstream(ds)

    assert not run_feature(ds, reader).cache_hit
    assert run_feature(ds, reader).cache_hit


def test_a_run_that_loses_every_entry_with_rows_raises(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, empty_tables=(DROPPED,))
    first = run_feature(ds, Echo())
    reader = Raises(
        inputs=Raises.Inputs((Result(feature=first.feature, run_id=first.run_id),))
    )

    with pytest.raises(AllEntriesFailed, match="every one of 5 attempted"):
        _ = run_feature(ds, reader)


def test_an_entry_of_an_empty_load_is_no_computed_entry(tmp_path: Path) -> None:
    ds = _windowed(tmp_path, "seq_long")

    with pytest.raises(AllEntriesFailed, match="every one of 1 attempted"):
        _ = run_feature(ds, Raises(), filter_start_frame=400)


# --- A linked dataset ----------------------------------------------------------


def _linked_recipe() -> Recipe:
    return _recipe(
        _step("a", "test-rowless-echo"), _step("b", "test-rowless-echo", "a")
    )


def test_a_reader_computes_an_entry_that_only_a_link_settled(tmp_path: Path) -> None:
    source = _dataset(tmp_path, empty_tables=(DROPPED,))
    recipe = _linked_recipe()
    _ = run_pipeline(source, recipe)
    reading = copy_of(source, tmp_path / "copy")

    add_tracks_variant(reading, VARIANT, DROPPED, std_format="mosaic_v1")

    assert _statuses(reading, recipe) == {"a": "partial", "b": "partial"}
    _ = run_pipeline(reading, recipe)
    assert _statuses(reading, recipe) == {"a": "complete", "b": "complete"}
    assert _outputs(reading, recipe, "a") == {DROPPED}
    assert _outputs(reading, recipe, "b") == {DROPPED}


def test_a_reader_of_a_linked_run_counts_its_settled_entry(tmp_path: Path) -> None:
    source = _dataset(tmp_path, empty_tables=(DROPPED,))
    recipe = _linked_recipe()
    _ = run_pipeline(source, recipe)
    reading = copy_of(source, tmp_path / "copy")

    assert _statuses(reading, recipe) == {"a": "complete", "b": "complete"}
    assert _states(run_pipeline(reading, recipe)) == {"a": "cached", "b": "cached"}


# --- Entries that are not settled ----------------------------------------------


def test_one_of_two_inputs_without_rows_is_still_refused(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    recipe = _recipe(DROPS, _step("b", "test-rowless-echo", "a", "tracks"))
    _ = run_pipeline(ds, recipe)
    assert _statuses(ds, recipe)["b"] == "partial"

    with pytest.raises(CoverageShortfall, match="coverage did not move"):
        _ = run_pipeline(ds, recipe)


def _reader_of_an_unmapped_run(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> tuple[Result, Result]:
    """An unmapped run, and a run that read it before such a read was refused."""
    unmapped = run_feature(ds, Unmapped(params={"map_rows": False}))
    with monkeypatch.context() as before:
        before.setattr(Unmapped, "empty_output_when", None)
        reader = _direct(ds, Echo, unmapped)
    return unmapped, reader


def _settled(ds: Dataset, result: Result) -> set[str]:
    reads = DriftReads(ds)
    return {
        name
        for name in NAMES
        if reads.owes_nothing(result.feature, str(result.run_id), ("", name))
    }


@pytest.mark.parametrize("recorded", [True, False])
def test_the_empty_tables_of_an_unmapped_run_settle_no_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recorded: bool
) -> None:
    """Its tables are empty by its params, whatever rows its inputs hold.

    Without a ``params.json`` it cannot be told from a mapped run, and an unknown
    settles nothing.
    """
    ds = _dataset(tmp_path)
    unmapped, reader = _reader_of_an_unmapped_run(ds, monkeypatch)
    if not recorded:
        root = feature_run_root(ds, unmapped.feature, str(unmapped.run_id))
        (root / "params.json").unlink()

    assert _settled(ds, reader) == set()
    target = frozenset(("", name) for name in NAMES)
    coverage = run_coverage(ds, reader.feature, str(reader.run_id), target)
    assert not coverage.is_satisfied


def test_an_empty_table_of_a_mapped_run_settles_its_reader(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, empty_tables=(DROPPED,))
    reader = _direct(ds, Echo, run_feature(ds, Unmapped()))
    assert _settled(ds, reader) == {DROPPED}


@pytest.mark.parametrize("empty", [(DROPPED,), NAMES], ids=["one entry", "every entry"])
def test_an_unmapped_run_settles_its_own_entries_and_refuses_a_reader(
    tmp_path: Path, empty: tuple[str, ...]
) -> None:
    ds = _dataset(tmp_path, empty_tables=empty)
    step = _step("u", "test-rowless-unmapped")
    step["params"] = {"map_rows": False}
    recipe = _recipe(step)

    assert _states(run_pipeline(ds, recipe)) == {"u": "ran"}
    assert _states(run_pipeline(ds, recipe)) == {"u": "cached"}
    assert _outputs(ds, recipe, "u") == set(NAMES) - set(empty)
    planned = plan_pipeline(ds, recipe, refuse=False).step("u")
    unmapped = Result(feature=planned.storage_name, run_id=planned.run_id)
    with pytest.raises(InputWritesNoColumns, match="map_rows false"):
        _ = _direct(ds, Echo, unmapped)


def test_an_empty_output_of_a_definition_settles_its_reader(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = define_feature(ds, MINIMAL_NAME, MINIMAL_SOURCE)
    recipe = _recipe(
        _step("d", f"def:{MINIMAL_NAME}"), _step("b", "test-rowless-passes", "d")
    )
    _ = run_pipeline(ds, recipe)
    plan = plan_pipeline(ds, recipe, refuse=False)
    source, reader = plan.step("d"), plan.step("b")
    index = Path(ds.get_root("features")) / source.storage_name / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows.loc[rows["sequence"] == DROPPED, "n_rows"] = "0"
    rows.to_csv(index, index=False)
    lost = feature_run_root(ds, reader.storage_name, reader.run_id or "")
    (lost / f"{DROPPED}.parquet").unlink()
    index = Path(ds.get_root("features")) / reader.storage_name / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    rows[rows["sequence"] != DROPPED].to_csv(index, index=False)

    read = Result(feature=reader.storage_name, run_id=reader.run_id)
    assert _settled(ds, read) == {DROPPED}


WINDOW: Final[dict[str, JsonValue]] = {"filter_start_frame": 400}
"""A window that leaves no frame of a table of forty."""


def _windowed(tmp_path: Path, *long: str) -> Dataset:
    ds = _dataset(tmp_path)
    add_tracks_variant(ds, VARIANT, *long, n_rows=500, std_format="mosaic_v1")
    return ds


def test_a_frame_window_that_empties_an_entry_is_not_refused(tmp_path: Path) -> None:
    ds = _windowed(tmp_path, "seq_long")
    recipe = _recipe({**_step("w", "test-rowless-echo"), "run": WINDOW})
    for _attempt in range(3):
        [outcome] = run_pipeline(ds, recipe).outcomes
        assert (outcome.state, outcome.covered, outcome.target) == ("ran", 1, 7)
    assert _statuses(ds, recipe) == {"w": "partial"}


def test_an_entry_missing_for_another_reason_is_still_refused(tmp_path: Path) -> None:
    ds = _windowed(tmp_path, "seq_long", "seq_more")
    Echo.failing = "seq_more"
    recipe = _recipe({**_step("w", "test-rowless-echo"), "run": WINDOW})
    _ = run_pipeline(ds, recipe)

    with pytest.raises(CoverageShortfall, match="coverage did not move"):
        _ = run_pipeline(ds, recipe)


PAIRS: Final = (_step("pairs", "test-pair-rows"), _step("nn", "nearest-neighbor"))


def _pair_recipe() -> Recipe:
    filtered = _step("f", "test-filtered-echo", "pairs")
    filtered["params"] = {"pair_filter": {"step": "nn"}}
    return _recipe(*PAIRS, filtered)


def test_a_pair_filter_that_empties_an_entry_is_not_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_pair_tracks(ds, ("s1", "s2"))
    recipe = _pair_recipe()
    _ = run_pipeline(ds, _recipe(*PAIRS))
    # Nobody in ``s2`` has a neighbor among its individuals.
    neighbors = plan_pipeline(ds, recipe, refuse=False).step("nn")
    table = (
        feature_run_root(ds, neighbors.storage_name, neighbors.run_id or "")
        / "g__s2.parquet"
    )
    frame = pd.read_parquet(table)
    frame["nn_id"] = 99
    frame.to_parquet(table)

    for _attempt in range(3):
        outcomes = {o.step_id: o for o in run_pipeline(ds, recipe).outcomes}
        assert (outcomes["f"].state, outcomes["f"].covered) == ("ran", 1)
    assert _statuses(ds, recipe)["f"] == "partial"


def test_a_definition_over_a_table_of_no_rows_is_complete(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, empty_tables=(DROPPED,))
    _ = define_feature(ds, MINIMAL_NAME, MINIMAL_SOURCE)
    recipe = _recipe(_step("a", f"def:{MINIMAL_NAME}"))
    assert _states(run_pipeline(ds, recipe)) == {"a": "ran"}
    for _attempt in range(2):
        assert _states(run_pipeline(ds, recipe)) == {"a": "cached"}
    assert _statuses(ds, recipe) == {"a": "complete"}
    # A reader that enters no definition scope reads the same coverage.
    step = plan_pipeline(ds, recipe, refuse=False).step("a")
    target = frozenset(("", name) for name in NAMES)
    assert run_coverage(ds, step.storage_name, step.run_id or "", target).is_satisfied


# --- A fit over entries without rows -------------------------------------------


def _failure(ds: Dataset, recipe: Recipe, scope: Scope | None = None) -> str:
    """What a run of *recipe* raises."""
    with pytest.raises(RuntimeError) as raised:
        _ = run_pipeline(ds, recipe, scope=scope)
    return str(raised.value)


def _fit_recipe() -> Recipe:
    return _recipe(
        _step("a", "test-rowless-echo"),
        _step("b", "test-rowless-fit-needs-rows", "a"),
        _step("c", "test-rowless-echo", "b"),
    )


@pytest.mark.parametrize(
    ("empty", "scope"),
    [(NAMES, None), ((DROPPED,), Scope(entries=[("", DROPPED)]))],
    ids=["every table", "the scope's tables"],
)
def test_a_failed_fit_over_rowless_entries_fails_every_run(
    tmp_path: Path, empty: tuple[str, ...], scope: Scope | None
) -> None:
    ds = _dataset(tmp_path, empty_tables=empty)
    recipe = _fit_recipe()

    failures = {_failure(ds, recipe, scope) for _attempt in range(3)}

    assert len(failures) == 1
    assert "no rows to fit" in failures.pop()
    plan = plan_pipeline(ds, recipe, scope=scope, refuse=False)
    assert plan.step("b").status != "complete"


def test_an_interrupted_fit_over_rowless_entries_is_not_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path, empty_tables=(DROPPED,))
    recipe = _fit_recipe()
    scope = Scope(entries=[("", DROPPED)])
    monkeypatch.setattr(NeedsRows, "interrupted", True)
    with pytest.raises(KeyboardInterrupt):
        _ = run_pipeline(ds, recipe, scope=scope)

    assert plan_pipeline(ds, recipe, scope=scope, refuse=False).step("b").status != (
        "complete"
    )
    monkeypatch.setattr(NeedsRows, "interrupted", False)
    assert "no rows to fit" in _failure(ds, recipe, scope)


@pytest.mark.parametrize(
    ("empty", "scope"),
    [(NAMES, None), ((DROPPED,), Scope(entries=[("", DROPPED)]))],
    ids=["every table", "the scope's tables"],
)
def test_states_collected_over_rowless_entries_fail_every_run(
    tmp_path: Path, empty: tuple[str, ...], scope: Scope | None
) -> None:
    """``label-statistics`` declares no fit, and its run still needs its states."""
    ds = _dataset(tmp_path, empty_tables=empty)
    statistics = _step("b", "label-statistics", "a")
    statistics["params"] = {"labels": {"column": "X"}}
    recipe = _recipe(_step("a", "test-rowless-echo"), statistics)

    for _attempt in range(3):
        with pytest.raises(ValueError, match="no value of column 'X' in the scope"):
            _ = run_pipeline(ds, recipe, scope=scope)

    plan = plan_pipeline(ds, recipe, scope=scope, refuse=False)
    assert plan.step("b").status != "complete"


@pytest.mark.parametrize("empty", [(DROPPED,), NAMES], ids=["one table", "every table"])
@pytest.mark.parametrize("below", ["test-rowless-passes", "test-rowless-fit-passes"])
def test_a_scope_dependent_definition_that_saves_nothing_settles(
    tmp_path: Path, empty: tuple[str, ...], below: str
) -> None:
    """Its run never records a fit, and the step below it is not refused."""
    source = MINIMAL_SOURCE.replace("scope_dependent = False", "scope_dependent = True")
    assert source != MINIMAL_SOURCE
    ds = _dataset(tmp_path, empty_tables=empty)
    _ = define_feature(ds, MINIMAL_NAME, source)
    recipe = _recipe(_step("a", f"def:{MINIMAL_NAME}"), _step("b", below, "a"))

    assert _states(run_pipeline(ds, recipe)) == {"a": "ran", "b": "ran"}
    assert _states(run_pipeline(ds, recipe)) == {"a": "cached", "b": "cached"}
    assert _statuses(ds, recipe) == {"a": "complete", "b": "complete"}


def test_a_fit_runs_once_its_inputs_gain_rows(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, empty_tables=NAMES)
    recipe = _fit_recipe()
    _ = _failure(ds, recipe)
    add_tracks_variant(ds, VARIANT, *NAMES, std_format="mosaic_v1")

    every = ("a", "b", "c")
    assert _states(run_pipeline(ds, recipe)) == dict.fromkeys(every, "ran")
    assert _statuses(ds, recipe) == dict.fromkeys(every, "complete")


def test_a_clustering_of_templates_over_no_rows_fails_every_run(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, empty_tables=NAMES)
    templates = _step("t", "extract-templates", "s")
    templates["params"] = {"n_templates": 10}
    clusters = _step("k", "global-kmeans", "s")
    clusters["params"] = {"templates": {"step": "t"}, "k": 2}
    recipe = _recipe(_step("s", "speed-angvel"), templates, clusters)

    failures = {_failure(ds, recipe) for _attempt in range(3)}

    assert failures == {"[extract-templates] No data in inputs."}
    statuses = _statuses(ds, recipe)
    assert "complete" not in (statuses["t"], statuses["k"])


# --- Run ids -------------------------------------------------------------------


def test_the_rule_leaves_run_ids_as_they_were(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    recipe = _recipe(
        DROPS,
        _step("b", "test-rowless-echo", "a"),
        _step("c", "test-rowless-fit", "b"),
    )
    recorded = {"a": "0.1-1faca0837e", "b": "0.1-30ed6d46e8", "c": "0.1-8eaefcb6bd"}

    before = plan_pipeline(ds, recipe, refuse=False)
    assert {step.step_id: step.run_id for step in before.steps} == recorded

    done = run_pipeline(ds, recipe)
    assert {each.step_id: each.run_id for each in done.outcomes} == recorded


def _read_of(result: Result) -> Result:
    return Result(feature=result.feature, run_id=result.run_id)


def _direct(ds: Dataset, feature: type[Echo], *upstream: Result) -> Result:
    """Run *feature* over *upstream*, or over the tracks, as ``run_feature`` does."""
    if not upstream:
        return run_feature(ds, feature())
    read = tuple(_read_of(each) for each in upstream)
    return run_feature(ds, feature(inputs=feature.Inputs(read)))


@pytest.mark.parametrize("first", [Echo, DropsOne])
def test_a_direct_run_mints_the_planned_id(tmp_path: Path, first: type[Echo]) -> None:
    empty = (DROPPED,) if first is Echo else ()
    ds = _dataset(tmp_path, empty_tables=empty)
    recipe = _recipe(
        _step("a", first.name),
        _step("b", "test-rowless-echo", "a"),
        _step("c", "test-rowless-fit", "b"),
    )
    planned = {
        step.step_id: step.run_id
        for step in plan_pipeline(ds, recipe, refuse=False).steps
    }

    a = _direct(ds, first)
    b = _direct(ds, Echo, a)
    c = _direct(ds, Fits, b)

    assert {"a": a.run_id, "b": b.run_id, "c": c.run_id} == planned
    assert _states(run_pipeline(ds, recipe)) == {
        "a": "cached",
        "b": "cached",
        "c": "cached",
    }


HALVES: Final = {
    "a": Scope(entries=[("", name) for name in NAMES[:3]]),
    "b": Scope(entries=[("", name) for name in NAMES[3:]]),
}


def _stacked_recipe(*sources: str) -> Recipe:
    return _recipe(
        _step("a", "test-rowless-echo"),
        _step("b", "test-rowless-renames"),
        _step("c", "test-rowless-stacks", *sources),
    )


@pytest.mark.parametrize("sources", [("b",), ("a", "b")])
def test_a_step_that_stacks_its_inputs_is_cached(
    tmp_path: Path, sources: tuple[str, ...]
) -> None:
    ds = _dataset(tmp_path, empty_tables=(DROPPED,))
    recipe = _stacked_recipe(*sources)
    scopes = HALVES if len(sources) > 1 else None
    first = run_pipeline(ds, recipe, step_scopes=scopes)
    assert _states(first) == {"a": "ran", "b": "ran", "c": "ran"}
    [minted] = [each.run_id for each in first.outcomes if each.step_id == "c"]

    for _attempt in range(2):
        again = run_pipeline(ds, recipe, step_scopes=scopes)
        assert _states(again) == {"a": "cached", "b": "cached", "c": "cached"}
        [planned] = [each.run_id for each in again.outcomes if each.step_id == "c"]
        assert planned == minted


def test_an_entry_that_no_stacked_input_holds_is_not_settled(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, empty_tables=("seq_0", DROPPED))
    run = run_feature(ds, Echo(), scope=Scope(entries=[("", DROPPED)]))
    reads = DriftReads(ds)
    sources = [(run.feature, str(run.run_id))]

    assert reads.inputs_hold_no_rows(sources, set(), ("", DROPPED), stacked=True)
    assert not reads.inputs_hold_no_rows(sources, set(), ("", "seq_0"), stacked=True)


def _ids_over(ds: Dataset) -> dict[str, str | None]:
    """The ids of runs of each reading, planned over *ds*."""
    joined = _step("j", "test-rowless-echo", "a", "b")
    joined["run"] = {"join": {"missing": "keep", "extra": "refuse"}}
    recipe = _recipe(
        _step("a", "test-rowless-echo"),
        _step("b", "test-rowless-renames"),
        _step("free", "test-rowless-echo", "a"),
        _step("fit", "test-rowless-fit", "a"),
        _step("stacked", "test-rowless-stacks", "a"),
        joined,
    )
    done = run_pipeline(ds, recipe)
    return {each.step_id: each.run_id for each in done.outcomes}


def test_a_run_over_no_empty_entry_keeps_its_id(tmp_path: Path) -> None:
    assert _ids_over(_dataset(tmp_path)) == IDS_WITHOUT_EMPTY_ENTRIES


# --- A step below a filtered step ----------------------------------------------


def _below_a_window(last: str, *sources: str) -> Recipe:
    return _recipe(
        {**_step("w", "test-rowless-echo"), "run": WINDOW},
        {**_step("x", "test-rowless-renames"), "run": WINDOW},
        _step("g", last, *(sources or ("w",))),
        _step("h", "test-rowless-echo", "g"),
    )


@pytest.mark.parametrize("sources", [("w",), ("w", "x")])
def test_a_per_entry_step_below_a_filtered_step_goes_on(
    tmp_path: Path, sources: tuple[str, ...]
) -> None:
    ds = _windowed(tmp_path, "seq_long")
    recipe = _below_a_window("test-rowless-passes", *sources)
    for _attempt in range(3):
        outcomes = {o.step_id: o for o in run_pipeline(ds, recipe).outcomes}
        assert {(outcomes[s].state, outcomes[s].covered) for s in "gh"} == {("ran", 1)}
    statuses = _statuses(ds, recipe)
    assert (statuses["g"], statuses["h"]) == ("partial", "partial")


def test_a_step_below_a_pair_filter_goes_on(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_pair_tracks(ds, ("s1", "s2"))
    _ = run_pipeline(ds, _recipe(*PAIRS))
    neighbors = plan_pipeline(ds, _pair_recipe(), refuse=False).step("nn")
    table = (
        feature_run_root(ds, neighbors.storage_name, neighbors.run_id or "")
        / "g__s2.parquet"
    )
    frame = pd.read_parquet(table)
    frame["nn_id"] = 99
    frame.to_parquet(table)
    filtered = _step("f", "test-filtered-echo", "pairs")
    filtered["params"] = {"pair_filter": {"step": "nn"}}
    recipe = _recipe(*PAIRS, filtered, _step("g", "test-rowless-passes", "f"))

    for _attempt in range(3):
        outcomes = {o.step_id: o for o in run_pipeline(ds, recipe).outcomes}
        assert (outcomes["g"].state, outcomes["g"].covered) == ("ran", 1)


def test_one_input_with_rows_keeps_the_refusal(tmp_path: Path) -> None:
    ds = _windowed(tmp_path, "seq_long")
    recipe = _below_a_window("test-rowless-passes", "w", "tracks")
    with pytest.raises(CoverageShortfall, match="coverage did not move"):
        for _attempt in range(2):
            _ = run_pipeline(ds, recipe)


def test_a_scope_dependent_step_below_a_filtered_step_is_refused(
    tmp_path: Path,
) -> None:
    ds = _windowed(tmp_path, "seq_long")
    recipe = _below_a_window("test-rowless-fit")
    for _attempt in range(3):
        with pytest.raises(CoverageShortfall):
            _ = run_pipeline(ds, recipe)


# --- A filter that leaves no entry ---------------------------------------------


@pytest.mark.parametrize("sources", [("w",), ("w", "x")])
def test_a_per_entry_step_below_an_emptied_step_goes_on(
    tmp_path: Path, sources: tuple[str, ...]
) -> None:
    ds = _dataset(tmp_path)
    recipe = _below_a_window("test-rowless-passes", *sources)
    for _attempt in range(2):
        outcomes = {o.step_id: o for o in run_pipeline(ds, recipe).outcomes}
        assert {(outcomes[s].state, outcomes[s].covered) for s in "gh"} == {("ran", 0)}
    assert "complete" not in _statuses(ds, recipe).values()


def test_a_scope_dependent_step_below_an_emptied_step_is_refused(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    recipe = _below_a_window("test-rowless-fit")
    for _attempt in range(2):
        with pytest.raises(CoverageShortfall, match="'g' would run over 0 of 6"):
            _ = run_pipeline(ds, recipe)


def _emptied_pairs(tmp_path: Path) -> tuple[Dataset, Recipe]:
    """A pair filter that leaves no entry, with a step below it."""
    ds = make_dataset(tmp_path / "ds")
    add_pair_tracks(ds, ("s1", "s2"))
    _ = run_pipeline(ds, _recipe(*PAIRS))
    neighbors = plan_pipeline(ds, _pair_recipe(), refuse=False).step("nn")
    root = feature_run_root(ds, neighbors.storage_name, neighbors.run_id or "")
    for table in root.glob("*.parquet"):
        frame = pd.read_parquet(table)
        frame["nn_id"] = 99
        frame.to_parquet(table)
    filtered = _step("f", "test-filtered-echo", "pairs")
    filtered["params"] = {"pair_filter": {"step": "nn"}}
    return ds, _recipe(*PAIRS, filtered, _step("g", "test-rowless-passes", "f"))


def test_a_step_below_a_pair_filter_that_leaves_no_entry_goes_on(
    tmp_path: Path,
) -> None:
    ds, recipe = _emptied_pairs(tmp_path)
    for _attempt in range(2):
        outcomes = {o.step_id: o for o in run_pipeline(ds, recipe).outcomes}
        assert (outcomes["g"].state, outcomes["g"].covered) == ("ran", 0)


def test_a_queued_step_below_an_emptied_step_is_refused_as_reading_nothing(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    request = submit_request(ds, _below_a_window("test-rowless-passes")).request
    _ = execute_step(ds, request, "w")
    for _attempt in range(2):
        with pytest.raises(StepRefused, match="step 'w'.*seq_0") as raised:
            _ = execute_step(ds, request, "g")
        assert raised.value.reason == "upstream_empty"
        assert "allow_partial" not in str(raised.value)


def test_a_queued_scope_dependent_step_below_an_emptied_step_is_refused_for_coverage(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    request = submit_request(ds, _below_a_window("test-rowless-fit")).request
    _ = execute_step(ds, request, "w")
    for _attempt in range(2):
        with pytest.raises(CoverageShortfall, match="seq_0"):
            _ = execute_step(ds, request, "g")


def _applies_an_emptied_fit() -> Recipe:
    """A step that applies the model of a fit whose apply a window emptied."""
    templates = _step("t", "extract-templates", "s")
    templates["params"] = {"n_templates": 10}
    fit = _step("k", "global-kmeans", "s")
    fit["params"] = {"templates": {"step": "t"}, "k": 1}
    fit["run"] = WINDOW
    applies = _step("m", "global-kmeans", "s")
    applies["params"] = {"model": {"step": "k"}}
    return _recipe(_step("s", "speed-angvel"), templates, fit, applies)


@pytest.mark.parametrize("allow_partial", [False, True])
def test_a_step_that_takes_only_the_model_of_an_emptied_step_runs(
    tmp_path: Path, allow_partial: bool
) -> None:
    ds = _dataset(tmp_path)
    recipe = _applies_an_emptied_fit()
    request = submit_request(ds, recipe, allow_partial=allow_partial).request

    queued = {each: execute_step(ds, request, each) for each in ("s", "t", "k", "m")}

    assert (queued["k"].covered, queued["m"].state, queued["m"].covered) == (
        0,
        "ran",
        6,
    )
    outcomes = run_pipeline(ds, recipe, allow_partial=allow_partial).outcomes
    assert {o.step_id: o.covered for o in outcomes} == {"s": 6, "t": 6, "k": 0, "m": 6}


@pytest.mark.parametrize("queued", [True, False])
def test_a_step_whose_pair_filter_reads_an_emptied_step_is_refused(
    tmp_path: Path, queued: bool
) -> None:
    ds = make_dataset(tmp_path / "ds")
    add_pair_tracks(ds, ("s1", "s2"))
    neighbors = _step("nn", "nearest-neighbor")
    neighbors["run"] = {"filter_start_frame": 100_000}
    filtered = _step("f", "test-filtered-echo", "pairs")
    filtered["params"] = {"pair_filter": {"step": "nn"}}
    recipe = _recipe(_step("pairs", "test-pair-rows"), neighbors, filtered)

    with pytest.raises(StepRefused, match="step 'nn'") as raised:
        if queued:
            request = submit_request(ds, recipe).request
            for each in ("pairs", "nn", "f"):
                _ = execute_step(ds, request, each)
        else:
            _ = run_pipeline(ds, recipe)

    assert raised.value.reason == "upstream_empty"


def test_a_direct_run_below_an_emptied_run_names_the_entries(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    emptied = run_feature(ds, Echo(), filter_start_frame=400)
    for _attempt in range(2):
        with pytest.raises(FileNotFoundError, match="no row.*seq_0"):
            _ = _direct(ds, Echo, emptied)


def test_a_deleted_run_still_reads_as_not_found(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    emptied = run_feature(ds, Echo(), filter_start_frame=400)
    shutil.rmtree(feature_run_root(ds, emptied.feature, str(emptied.run_id)))

    with pytest.raises(FileNotFoundError) as raised:
        _ = _direct(ds, Echo, emptied)
    assert "no row" not in str(raised.value)


# --- In a batch ----------------------------------------------------------------


def _upstream(ds: Dataset) -> Echo:
    first = run_feature(ds, DropsOne())
    return Echo(
        inputs=Echo.Inputs((Result(feature=first.feature, run_id=first.run_id),))
    )


def _ends(ds: Dataset, attempt: str) -> list[tuple[str, object]]:
    """Each ending of an entry in *attempt*'s run-log, as its key and ``no_row``."""
    return sorted(
        (str(event["key"]), event.get("no_row"))
        for event in all_logged_events(ds.base_dir, attempt)
        if event["ev"] in ("entry_end", "entry_error")
    )


def _finishes(ds: Dataset, storage: str, run_id: str | None) -> list[bool]:
    """Whether each row of the run records a finish."""
    assert run_id is not None
    rows = feature_run_rows(ds, storage, run_id)
    return [bool(value) for value in rows["finished_at"].fillna("")]


def _expected_ends(names: tuple[str, ...]) -> list[tuple[str, object]]:
    return [(name, "no_input" if name == DROPPED else None) for name in names]


def test_a_batch_of_one_drops_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    reader = _upstream(ds)
    # The run of the attempt that names its batch is its own batch.
    in_a_batch(monkeypatch, ATTEMPT)

    result = run_feature(ds, reader, execution_id=ATTEMPT)

    assert result.failed_entries == ()
    assert _ends(ds, ATTEMPT) == _expected_ends(NAMES)
    events = all_logged_events(ds.base_dir, ATTEMPT)
    assert not [event for event in events if event.get("entries_dropped")]
    assert ended_entries_of(ds.base_dir, ATTEMPT)[DROPPED]["no_row"] == "no_input"
    assert _finishes(ds, result.feature, result.run_id) == [True] * 5


def test_a_split_batch_drops_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    reader = _upstream(ds)
    in_a_batch(monkeypatch, "batch-1")
    entries: list[Entry] = [("", name) for name in NAMES]
    _ = write_expected_entries(
        ds.base_dir, "batch-1", {"": [list(e) for e in entries]}, written_by="test"
    )
    shards = {execution_id(71): entries[:3], execution_id(72): entries[3:]}
    results = [
        run_feature(ds, reader, scope=Scope(entries=shard), execution_id=attempt)
        for attempt, shard in shards.items()
    ]

    outcome = commit_batch(ds, "batch-1", list(shards))

    assert outcome.status == "finished"
    assert outcome.entries_dropped == ()
    [(storage, run_id)] = {(each.feature, each.run_id) for each in results}
    assert _finishes(ds, storage, run_id) == [True] * 5
    for attempt, shard in shards.items():
        names = tuple(sequence for _group, sequence in shard)
        assert _ends(ds, attempt) == _expected_ends(names)


@pytest.mark.parametrize("empty", [(DROPPED,), NAMES])
def test_a_step_below_an_uncommitted_batch_has_nothing_to_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty: tuple[str, ...]
) -> None:
    ds = _dataset(tmp_path, empty_tables=empty)
    in_a_batch(monkeypatch, "batch-1")
    first = run_feature(ds, Echo(), execution_id=execution_id(71))
    # A step in another process holds none of the records that this one does.
    forget_pending()
    reader = Echo(
        inputs=Echo.Inputs((Result(feature=first.feature, run_id=first.run_id),))
    )

    with pytest.raises(FileNotFoundError):
        _ = run_feature(ds, reader, execution_id=execution_id(72))


def test_a_batch_chain_over_only_rowless_entries_finishes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path, empty_tables=NAMES)
    entries = [["", name] for name in NAMES]
    reader = Echo()
    for batch, number in (("batch-1", 71), ("batch-2", 72)):
        in_a_batch(monkeypatch, batch)
        _ = write_expected_entries(ds.base_dir, batch, {"": entries}, written_by="test")
        result = run_feature(ds, reader, execution_id=execution_id(number))
        assert commit_batch(ds, batch, [execution_id(number)]).status == "finished"
        assert _ends(ds, execution_id(number)) == [(name, "no_input") for name in NAMES]
        reader = Echo(
            inputs=Echo.Inputs((Result(feature=result.feature, run_id=result.run_id),))
        )
