"""What a plan shows of the tracks that are converted again at each read.

A step that reads ``source`` rows carries three figures: the entries whose raw
file cannot be reached, the conversions that one entry costs in the step at
least, and the size in memory of the tables of the largest entry. A caution
states them. The conversions are compared with those that real runs make.
"""

from __future__ import annotations

import json
import os
import threading
from collections import Counter
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Final, override

import pandas as pd
import pytest
from typer.testing import CliRunner

from mosaic.behavior.feature_library import FEATURES
from mosaic.behavior.feature_library.arhmm import ArHmmFeature
from mosaic.behavior.feature_library.individual_wavelet import IndividualWavelet
from mosaic.byte_sizes import format_size
from mosaic.cli import app
from mosaic.core.dataset import ConversionFacts, Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline import plan_reads
from mosaic.core.pipeline.graph import (
    Plan,
    PlannedStep,
    Recipe,
    plan_fingerprint,
    plan_pipeline,
    plan_wire,
    read_recipe,
    run_pipeline,
)
from mosaic.core.pipeline.plan_reads import PlanReads
from mosaic.core.pipeline.tracks_index import (
    read_tracks_index,
    tracks_index_path,
)
from mosaic.core.pipeline.types import Inputs, Result, TrackInput
from mosaic.core.pipeline.types.feature import ReadsSeriesContext
from mosaic.core.scope import Scope
from mosaic.core.track_converter import TRACK_CONVERTERS
from tests.helpers import (
    needs_refusal,
    refused_directory,
    ReceivedRowsFeature,
    StubFeature,
    TracksFit,
    UntilBreakReader,
    WidthReader,
    as_source_rows,
    conversion_count,
    converted_read_dataset,
    copy_of,
    make_dataset,
    map_prefix,
    read_raw_file,
    registered_features,
    registered_read_converters,
    registered_views_steps,
    scanned_read_dataset,
    tree_snapshot,
    two_source_cameras,
    views_recipe,
    write_read_file,
)

SEQUENCES: Final = ("s1", "s2", "s3")
COMPANION: Final = "read__companion"
ROWS: Final = 12
"""The rows of each table of the datasets here."""
ROW_BYTES: Final = 8 * 5 + 16 * 2
"""``frame``, ``time``, ``id``, ``X`` and ``Y``, and the two name columns."""


@pytest.fixture(autouse=True)
def read_converters() -> Generator[None]:
    with registered_read_converters():
        yield


@pytest.fixture(autouse=True)
def stubs() -> Generator[None]:
    with registered_features(
        TracksFit, ReceivedRowsFeature, UntilBreakReader, WidthReader
    ):
        yield


def _step(
    step_id: str, feature: str = ReceivedRowsFeature.name, **fields: JsonValue
) -> dict[str, JsonValue]:
    return {
        "id": step_id,
        "type": "feature",
        "feature": feature,
        "inputs": ["tracks"],
        **fields,
    }


def _convert(store: str | None = "source") -> dict[str, JsonValue]:
    params: dict[str, JsonValue] = {"source_format": COMPANION}
    if store is not None:
        params["store"] = store
    return {"id": "convert", "type": "op", "kind": "convert-tracks", "params": params}


def _recipe(*steps: dict[str, JsonValue]) -> Recipe:
    return read_recipe({"steps": list(steps)})


def _plan(ds: Dataset, recipe: Recipe) -> Plan:
    return plan_pipeline(ds, recipe, refuse=False)


def _figures(step: PlannedStep) -> tuple[int, int, int]:
    return step.unreachable, step.tracks_reads, step.converted_bytes


def _messages(plan: Plan, step: str) -> list[str]:
    return [
        caution.message
        for caution in plan_wire(plan).cautions
        if caution.step == step and caution.where == "tracks"
    ]


def _dataset(root: Path, *, continuous: bool = False) -> Dataset:
    ds = converted_read_dataset(root, SEQUENCES)
    if continuous:
        ds.set_continuous_groups(["g"])
    return ds


def _source(root: Path, *, continuous: bool = False) -> Dataset:
    ds = _dataset(root, continuous=continuous)
    as_source_rows(ds)
    return ds


# --- stored and source rows ---


@pytest.mark.parametrize("case", ["features", "converted", "to-convert"])
def test_a_plan_over_stored_tables_shows_nothing_and_looks_at_no_raw_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    if case == "to-convert":
        ds = scanned_read_dataset(tmp_path / "ds", SEQUENCES)
    else:
        ds = _dataset(tmp_path / "ds")
    steps = [_step("speed")]
    if case != "features":
        steps = [_convert(None), _step("speed", after=["convert"])]

    def refused(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("a plan over stored tables looked for raw files")

    for name in (
        "reachable",
        "raw_rows",
        "conversion_facts",
        "converter_installed",
        "variant_record",
    ):
        monkeypatch.setattr(PlanReads, name, refused)

    plan = _plan(ds, _recipe(*steps))

    assert [_figures(step) for step in plan.steps] == [(0, 0, 0)] * len(steps)
    assert not [c for c in plan_wire(plan).cautions if c.where == "tracks"]


def test_a_plan_shows_the_figures_of_source_rows(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")

    plan = _plan(ds, _recipe(_step("speed")))

    assert _figures(plan.step("speed")) == (0, 1, ROWS * ROW_BYTES)
    (message,) = _messages(plan, "speed")
    assert "at least once per entry" in message
    assert f"takes about {format_size(ROWS * ROW_BYTES)} in memory" in message
    assert "cannot be read" not in message
    general = _messages(plan, "")
    assert len(general) == 1
    assert "mosaic convert-tracks --store table" in general[0]


def test_the_size_is_that_of_the_largest_table(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")
    index = read_tracks_index(ds)
    index.loc[index["sequence"] == "s2", "n_rows"] = "100"
    index.to_csv(tracks_index_path(ds), index=False)

    plan = _plan(ds, _recipe(_step("speed")))

    assert plan.step("speed").converted_bytes == 100 * ROW_BYTES


def test_one_source_row_among_stored_ones_is_shown(tmp_path: Path) -> None:
    ds = _dataset(tmp_path / "ds")
    as_source_rows(ds, [("g", "s2")])
    read_raw_file(ds, "s2").unlink()
    read_raw_file(ds, "s1").unlink()

    plan = _plan(ds, _recipe(_step("speed")))

    assert _figures(plan.step("speed")) == (1, 1, ROWS * ROW_BYTES)


def test_every_raw_file_gone_counts_each_entry(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")
    for sequence in SEQUENCES:
        read_raw_file(ds, sequence).unlink()
    before = tree_snapshot(ds.base_dir)

    plan = plan_pipeline(ds, _recipe(_step("speed"), _step("fit", TracksFit.name)))

    assert [step.unreachable for step in plan.steps] == [3, 3]
    (message,) = _messages(plan, "speed")
    assert "3 entries cannot be read now" in message
    assert tree_snapshot(ds.base_dir) == before


def test_a_plan_without_the_converter_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _source(tmp_path / "ds")
    (variant,) = set(read_tracks_index(ds)["run_id"])
    monkeypatch.delitem(TRACK_CONVERTERS, COMPANION)

    plan = _plan(ds, _recipe(_step("speed"), _step("other", TracksFit.name)))

    assert [step.unreachable for step in plan.steps] == [0, 0]
    (general, missing) = _messages(plan, "")
    assert f"'{COMPANION}'" in missing
    assert str(variant) in missing
    assert "not installed" in missing
    assert "not installed" not in general


def test_a_type_without_a_fixed_width_counts_sixteen_bytes(tmp_path: Path) -> None:
    ds = converted_read_dataset(tmp_path / "ds", ("s1",), columns={"arena": "a"})
    as_source_rows(ds)

    plan = _plan(ds, _recipe(_step("speed")))

    assert plan.step("speed").converted_bytes == ROWS * (ROW_BYTES + 16)


def test_a_linked_source_row_is_a_problem_and_no_read(tmp_path: Path) -> None:
    library = _source(tmp_path / "library")
    ds = copy_of(library, tmp_path / "copy")

    plan = _plan(ds, _recipe(_step("speed")))

    assert [(found.step, found.where) for found in plan.problems] == [
        ("speed", "inputs")
    ]
    assert _figures(plan.step("speed")) == (0, 0, 0)
    assert not [c for c in plan_wire(plan).cautions if c.where == "tracks"]


def test_the_figures_of_views_are_those_of_every_camera(tmp_path: Path) -> None:
    ds, views = two_source_cameras(tmp_path / "ds", source=True)
    of_camera = [
        plan_pipeline(ds, _recipe(_step("speed")), tracks_run_id=variant, refuse=False)
        .step("speed")
        .converted_bytes
        for variant in views.values()
    ]
    assert all(of_camera)

    with registered_views_steps():
        plan = _plan(ds, views_recipe(views))
        (ds.base_dir / "raw_b" / "x.rt").unlink()
        lost = _plan(ds, views_recipe(views))

    assert _figures(plan.step("lined")) == (0, 2, sum(of_camera))
    (message,) = _messages(plan, "lined")
    sentence = (
        "The largest entry, with one table per camera that the step reads, takes "
        f"about {format_size(sum(of_camera))} in memory, and converting it needs more"
    )
    assert sentence in message
    assert _figures(lost.step("lined")) == (1, 2, sum(of_camera))


def test_a_plan_over_source_rows_keeps_the_fingerprint(tmp_path: Path) -> None:
    ds = _dataset(tmp_path / "ds")
    recipe = _recipe(_step("speed"), _step("fit", TracksFit.name))
    stored = _plan(ds, recipe)
    as_source_rows(ds)

    source = _plan(ds, recipe)

    assert plan_fingerprint(source) == plan_fingerprint(stored)
    dumped = plan_wire(source).model_dump(mode="json")
    for step in dumped["steps"]:
        for name in ("unreachable", "tracks_reads", "converted_bytes"):
            step[name] = 0
    dumped["cautions"] = [c for c in dumped["cautions"] if c["where"] != "tracks"]
    assert dumped == plan_wire(stored).model_dump(mode="json")


# --- which steps and which entries ---


def test_a_complete_step_shows_nothing(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")
    recipe = _recipe(_step("speed"))
    _ = run_pipeline(ds, recipe)
    read_raw_file(ds, "s1").unlink()

    plan = _plan(ds, recipe)

    assert plan.step("speed").is_complete
    assert _figures(plan.step("speed")) == (0, 0, 0)
    assert not _messages(plan, "speed")


def test_a_partly_done_step_counts_what_it_still_reads(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")
    recipe = _recipe(_step("speed"))
    _ = run_pipeline(
        ds, recipe, step_scopes={"speed": Scope(entries=[("g", "s1"), ("g", "s2")])}
    )
    for sequence in ("s1", "s3"):
        read_raw_file(ds, sequence).unlink()

    plan = _plan(ds, recipe)

    assert plan.step("speed").unreachable == 1


def test_the_memory_of_an_entry_leaves_out_the_tables_of_its_neighbors(
    tmp_path: Path,
) -> None:
    ds = _source(tmp_path / "ds", continuous=True)
    overlap = _step("overlap", run={"overlap_frames": 3})

    plan = _plan(ds, _recipe(_step("speed"), overlap))

    neighbors = "The tables of its neighbors can come on top"
    (alone,), (beside,) = _messages(plan, "speed"), _messages(plan, "overlap")
    assert plan.step("overlap").converted_bytes == plan.step("speed").converted_bytes
    assert neighbors not in alone
    assert neighbors in beside


def test_a_group_that_is_not_continuous_has_no_neighbor_reads(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")

    plan = _plan(ds, _recipe(_step("speed", run={"overlap_frames": 3})))

    assert plan.step("speed").tracks_reads == 1


def test_a_step_below_a_conversion_that_has_not_run_shows_no_size(
    tmp_path: Path,
) -> None:
    ds = scanned_read_dataset(tmp_path / "ds", SEQUENCES)
    read_raw_file(ds, "s2").unlink()

    plan = _plan(ds, _recipe(_convert(), _step("speed", after=["convert"])))

    assert _figures(plan.step("speed")) == (1, 1, 0)
    (message,) = _messages(plan, "speed")
    assert "not known" in message
    assert "0 B" not in message
    (general,) = _messages(plan, "")
    assert "store: \"table\" on step 'convert'" in general
    assert plan.source_notes.measuring == ("convert",)


def test_a_conversion_that_stores_tables_shows_nothing_below(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")

    plan = _plan(ds, _recipe(_convert("table"), _step("speed", after=["convert"])))

    assert _figures(plan.step("speed")) == (0, 0, 0)
    assert plan.source_notes.measuring == ()


def test_a_conversion_to_source_keeps_current_stored_tables(tmp_path: Path) -> None:
    ds = _dataset(tmp_path / "ds")

    plan = _plan(ds, _recipe(_convert(), _step("speed", after=["convert"])))

    assert _figures(plan.step("speed")) == (0, 0, 0)
    assert plan.source_notes.measuring == ()


def test_each_raw_file_is_looked_for_once_in_a_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _source(tmp_path / "ds")
    looked: Counter[str] = Counter()
    look = plan_reads.raw_file_reachable

    def counted(ds: Dataset, base: Path, cell: str) -> bool:
        looked[cell] += 1
        return look(ds, base, cell)

    monkeypatch.setattr(plan_reads, "raw_file_reachable", counted)

    _ = _plan(ds, _recipe(_step("a"), _step("b"), _step("c", TracksFit.name)))

    assert sorted(looked.values()) == [1, 1, 1]


def test_a_variant_is_asked_about_once_in_a_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _source(tmp_path / "ds")
    (variant,) = {str(run_id) for run_id in read_tracks_index(ds)["run_id"]}
    reads = PlanReads(ds)
    asked: Counter[str] = Counter()
    rows, facts = ds.track_conversion_rows, ds.conversion_facts

    def counted_rows(source_format: str) -> list[pd.Series]:
        asked["rows"] += 1
        return rows(source_format)

    def counted_facts(
        variants: set[str], *, bounded_listed: bool = True
    ) -> ConversionFacts:
        asked["facts"] += 1
        return facts(variants, bounded_listed=bounded_listed)

    monkeypatch.setattr(ds, "track_conversion_rows", counted_rows)
    monkeypatch.setattr(ds, "conversion_facts", counted_facts)

    for _ in range(3):
        _ = reads.raw_rows(COMPANION)
        _ = reads.conversion_facts(variant)

    assert asked == {"rows": 1, "facts": 1}


def test_the_raw_files_are_looked_for_without_waiting_for_each_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _source(tmp_path / "ds")
    together = threading.Barrier(len(SEQUENCES), timeout=30)

    def waiting(_ds: Dataset, _base: Path, _cell: str) -> bool:
        _ = together.wait()
        return True

    monkeypatch.setattr(plan_reads, "raw_file_reachable", waiting)

    plan = _plan(ds, _recipe(_step("speed")))

    assert plan.step("speed").unreachable == 0


# --- files that name no sequence ---

LISTED: Final = "read__listed"


class TwoInputs(StubFeature):
    """A stub that reads the tracks beside another step's output."""

    name = "test-two-inputs"

    class Inputs(Inputs[Result | TrackInput]):
        pass

    def __init__(
        self, inputs: TwoInputs.Inputs, params: dict[str, object] | None = None
    ) -> None:
        super().__init__(params)
        self.inputs: TwoInputs.Inputs = inputs


def _with_a_new_unnamed_file(root: Path) -> Dataset:
    """Two converted entries, and a new raw file ``s9`` that names no sequence.

    The raw rows name no sequence, as a scan records a file whose converter
    lists its sequences only when it reads it.
    """
    ds = converted_read_dataset(root, ("s1", "s2"), src_format=LISTED)
    _add_an_unnamed_file(ds)
    return ds


def _add_an_unnamed_file(ds: Dataset) -> None:
    """Add the raw file ``s9`` to *ds*, and blank the sequence of every raw row."""
    _ = write_read_file(read_raw_file(ds, "s9"), value=9.0, frames=ROWS, start=24)
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format=LISTED,
        group_from_path=lambda _path: "g",
    )
    path = ds.get_root("tracks_raw") / "index.csv"
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw["sequence"] = ""
    raw.to_csv(path, index=False)


def _listed_recipe(*steps: dict[str, JsonValue]) -> Recipe:
    convert = _convert()
    convert["params"] = {"source_format": LISTED, "store": "source"}
    return _recipe(convert, *steps)


@pytest.mark.parametrize("gone", [False, True], ids=["there", "gone"])
def test_a_new_unnamed_file_counts_for_a_step_that_nothing_narrows(
    tmp_path: Path, gone: bool
) -> None:
    ds = _with_a_new_unnamed_file(tmp_path / "ds")
    if gone:
        read_raw_file(ds, "s9").unlink()

    plan = _plan(ds, _listed_recipe(_step("speed", after=["convert"])))

    assert _figures(plan.step("speed"))[:2] == (int(gone), 1)


@pytest.mark.parametrize("by", ["request", "step", "input", "conversion"])
def test_a_new_unnamed_file_does_not_count_for_a_narrowed_step(
    tmp_path: Path, by: str
) -> None:
    ds = _with_a_new_unnamed_file(tmp_path / "ds")
    read_raw_file(ds, "s9").unlink()
    one = Scope(entries=[("g", "s1")])
    steps = [_step("speed", after=["convert"])]
    narrowed = "speed"
    if by == "input":
        down = _step("down", TwoInputs.name, after=["convert"])
        down["inputs"] = [{"step": "speed"}, "tracks"]
        steps.append(down)
        narrowed = "down"

    with registered_features(TwoInputs):
        recipe = _listed_recipe(*steps)
        if by == "request":
            plan = plan_pipeline(ds, recipe, refuse=False, scope=one)
        else:
            scoped = "convert" if by == "conversion" else "speed"
            plan = plan_pipeline(ds, recipe, refuse=False, step_scopes={scoped: one})

    assert _figures(plan.step(narrowed)) == (0, 0, 0)


def test_the_scope_of_a_pinned_step_does_not_count_as_narrowing_its_reader(
    tmp_path: Path,
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", ("s1", "s2"), src_format=LISTED)
    fit = _step("fit", TracksFit.name, after=["convert"])
    down = _step("down", TwoInputs.name, after=["convert"])
    down["inputs"] = [{"step": "fit"}, "tracks"]

    with registered_features(TwoInputs):
        done = run_pipeline(ds, _listed_recipe(fit))
        pin = next(
            outcome.run_id for outcome in done.outcomes if outcome.step_id == "fit"
        )
        assert pin
        _add_an_unnamed_file(ds)
        read_raw_file(ds, "s9").unlink()
        recipe = _listed_recipe(fit, down)

        def figures(step_scopes: dict[str, Scope]) -> tuple[int, int, int]:
            plan = plan_pipeline(
                ds,
                recipe,
                refuse=False,
                pins={"fit": pin},
                step_scopes=step_scopes,
            )
            return _figures(plan.step("down"))

        unscoped = figures({})
        assert unscoped[0] == 1
        assert figures({"fit": Scope(entries=[("g", "s1")])}) == unscoped


# --- a fit that the run holds ---


class FailingFit(TracksFit):
    """A fit that saves its state and then loses every entry."""

    name = "test-failing-fit"

    @override
    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        msg = "apply fails"
        raise RuntimeError(msg)


def test_a_held_fit_without_output_is_not_counted_again(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")
    recipe = _recipe(_step("fit", FailingFit.name))

    with registered_features(FailingFit):
        before = _plan(ds, recipe).step("fit").tracks_reads
        with pytest.raises(RuntimeError):
            _ = run_pipeline(ds, recipe)
        held = _plan(ds, recipe).step("fit")
        asked = plan_pipeline(ds, recipe, refuse=False, refit=["fit"]).step("fit")

    assert not held.coverage.present
    assert (before, held.tracks_reads, asked.tracks_reads) == (2, 1, 2)


# --- whether a raw file can be read ---


def test_a_raw_file_without_read_permission_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _source(tmp_path / "ds")
    refused = read_raw_file(ds, "s1")
    access = os.access

    def refusing(path: str | os.PathLike[str], mode: int) -> bool:
        asks_to_read = bool(mode & os.R_OK)
        return not (asks_to_read and Path(path) == refused) and access(path, mode)

    # The call is replaced, since a user who reads everything, as root does,
    # is refused by no file mode.
    monkeypatch.setattr(os, "access", refusing)

    plan = _plan(ds, _recipe(_step("speed")))

    assert plan.step("speed").unreachable == 1
    # A row records a file outside the dataset by its absolute path.
    assert not plan_reads.raw_file_reachable(ds, ds.base_dir, str(refused))


def _mapped(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, pairs: dict[str, str]
) -> Dataset:
    monkeypatch.setenv("MOSAIC_PATH_MAP", json.dumps(pairs))
    return Dataset(ds.manifest_path).load()


def test_a_relative_raw_file_is_not_looked_for_under_the_path_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _source(tmp_path / "ds")
    other = tmp_path.resolve() / "other"
    (other / "raw").mkdir(parents=True)
    _ = read_raw_file(ds, "s1").rename(other / "raw" / "s1.rt")

    loaded = _mapped(ds, monkeypatch, {str(ds.base_dir): str(other)})

    assert _plan(loaded, _recipe(_step("speed"))).step("speed").unreachable == 1


def test_an_absolute_raw_file_is_looked_for_under_the_path_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _source(tmp_path / "ds")
    recorded = tmp_path.resolve() / "recorded"

    loaded = _mapped(ds, monkeypatch, {str(recorded): str(ds.base_dir)})

    there = str(recorded / "raw" / "s1.rt")
    absent = str(recorded / "raw" / "s9.rt")
    assert plan_reads.raw_file_reachable(loaded, loaded.base_dir, there)
    assert not plan_reads.raw_file_reachable(loaded, loaded.base_dir, absent)


# --- the conversions against real runs ---


@dataclass(frozen=True)
class _Case:
    feature: str
    reads: int
    continuous: bool = False
    fields: tuple[tuple[str, JsonValue], ...] = ()


RECORDING: Final[tuple[tuple[str, JsonValue], ...]] = (
    ("params", {"series": "recording"}),
)
OVERLAP: Final[tuple[tuple[str, JsonValue], ...]] = (("run", {"overlap_frames": 3}),)
CASES: Final = {
    "per-entry": _Case(ReceivedRowsFeature.name, 1),
    "fit": _Case(TracksFit.name, 2),
    "overlap": _Case(ReceivedRowsFeature.name, 3, continuous=True, fields=OVERLAP),
    "recording-series": _Case(WidthReader.name, 3, continuous=True, fields=RECORDING),
    "until-break": _Case(UntilBreakReader.name, 1, continuous=True, fields=RECORDING),
}


@pytest.mark.parametrize(
    "case", [pytest.param(case, id=name) for name, case in CASES.items()]
)
def test_the_reads_of_a_plan_are_the_conversions_of_the_run(
    tmp_path: Path, case: _Case
) -> None:
    ds = _source(tmp_path / "ds", continuous=case.continuous)
    recipe = _recipe(_step("step", case.feature, **dict(case.fields)))
    before = [conversion_count(read_raw_file(ds, name)) for name in SEQUENCES]

    shown = _plan(ds, recipe).step("step").tracks_reads
    run = run_pipeline(ds, recipe)

    assert not [outcome for outcome in run.outcomes if outcome.failed_entries]
    made = [
        conversion_count(read_raw_file(ds, name)) - count
        for name, count in zip(SEQUENCES, before, strict=True)
    ]
    assert shown == case.reads
    assert max(made) == shown, made


def test_every_built_in_series_feature_declares_how_it_reads() -> None:
    core = pd.DataFrame(
        {"frame": range(64), "time": [i / 30 for i in range(64)], "id": 0, "X": 1.0}
    )
    readers = {
        cls.name: cls
        for cls in FEATURES.values()
        if cls.__module__.startswith("mosaic.") and hasattr(cls, "series_context")
    }
    declared = {
        name: str(getattr(cls, "series_walk", "")) for name, cls in readers.items()
    }
    assert declared == {"arhmm": "until_break", "individual-wavelet": "width"}
    inputs = (Result(feature="speed-angvel"),)
    params: dict[str, object] = {"series": "recording"}
    features: dict[str, ReadsSeriesContext] = {
        "arhmm": ArHmmFeature(ArHmmFeature.Inputs(inputs), params),
        "individual-wavelet": IndividualWavelet(
            IndividualWavelet.Inputs(inputs), params
        ),
    }
    for name, feature in features.items():
        context = feature.series_context(core)
        assert context is not None
        assert context.until_break == (declared[name] == "until_break")


# --- what the command prints ---


def _printed(ds: Dataset, recipe: Recipe, tmp_path: Path) -> str:
    path = tmp_path / "recipe.json"
    _ = path.write_text(recipe.model_dump_json(), encoding="utf-8")
    result = CliRunner().invoke(
        app, ["pipeline", "plan", "-m", str(ds.manifest_path), "-r", str(path)]
    )
    assert result.exit_code == 0, result.output
    return result.output


def test_the_command_sums_the_conversions_per_entry(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")
    recipe = _recipe(_step("speed"), _step("fit", TracksFit.name))

    printed = _printed(ds, recipe, tmp_path)

    assert (
        "tracks conversions per entry: at least 3, summed over 2 steps that read "
        "tracks which are not stored, for an entry that each of them reads\n"
    ) in printed
    assert "measure" not in printed


def test_the_command_adds_the_measuring_pass(tmp_path: Path) -> None:
    ds = scanned_read_dataset(tmp_path / "ds", SEQUENCES)
    recipe = _recipe(_convert(), _step("speed", after=["convert"]))

    printed = _printed(ds, recipe, tmp_path)

    assert (
        "tracks conversions per entry: at least 1, summed over 1 step that reads "
        "tracks which are not stored, for an entry that it reads, and 1 more for "
        "an entry that the conversion measures first\n"
    ) in printed


def test_the_command_prints_no_sum_over_stored_tables(tmp_path: Path) -> None:
    ds = _dataset(tmp_path / "ds")

    printed = _printed(ds, _recipe(_step("speed")), tmp_path)

    assert "conversions per entry" not in printed


@needs_refusal
def test_a_plan_over_a_share_that_refuses_examination_counts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset((tmp_path / "ds").resolve())
    share = (tmp_path / "share").resolve()

    def add(name: str) -> None:
        _ = write_read_file(share / f"{name}.rt", sequences=(name,), frames=ROWS)
        _ = ds.index_tracks_raw(
            [share],
            patterns=["*.rt"],
            src_format=LISTED,
            group_from_path=lambda _path: "g",
            multi_sequences_per_file=True,
        )

    add("s1")
    assert ds.convert_all_tracks(store="source").ok
    add("s2")
    map_prefix(monkeypatch, tmp_path / "elsewhere", tmp_path / "mount")
    ds = Dataset(manifest_path=ds.manifest_path).load()
    with refused_directory(share):
        plan = _plan(ds, _recipe(_convert_listed(), _step("speed", after=["convert"])))

    assert not plan.problems, plan.problems
    assert plan.step("speed").unreachable == 2


def _convert_listed() -> dict[str, JsonValue]:
    params: dict[str, JsonValue] = {"source_format": LISTED, "store": "source"}
    return {"id": "convert", "type": "op", "kind": "convert-tracks", "params": params}


# --- reads that a plan can know will be refused ---


def _cautions_of(plan: Plan, step: str, words: str) -> list[str]:
    return [message for message in _messages(plan, step) if words in message]


def test_a_plan_names_both_versions_of_a_converter_that_was_upgraded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _source(tmp_path / "ds")
    (variant,) = set(read_tracks_index(ds)["run_id"])
    measured = TRACK_CONVERTERS[COMPANION].version
    monkeypatch.setattr(TRACK_CONVERTERS[COMPANION], "version", "9.9")

    plan = _plan(ds, _recipe(_step("speed"), _step("other", TracksFit.name)))

    (message,) = _cautions_of(plan, "", "9.9")
    assert f"variant {variant} was measured with version {measured}" in message
    assert "mosaic convert-tracks -m " in message
    assert "--entries g:s1 --entries g:s2 --entries g:s3" in message
    assert f"writes a variant of version 9.9, or install version {measured}" in message
    assert not plan.problems


def _changed_raw_file(ds: Dataset) -> None:
    """Write the raw file of ``s2`` again and scan it."""
    _ = write_read_file(read_raw_file(ds, "s2"), value=7.0, frames=ROWS, start=ROWS)
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format=COMPANION,
        group_from_path=lambda _path: "g",
    )


@pytest.mark.parametrize("change", ["raw file", "media"])
def test_a_plan_counts_the_entries_whose_conversion_is_out_of_date(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    ds = _source(tmp_path / "ds")
    if change == "raw file":
        _changed_raw_file(ds)
    else:
        index = read_tracks_index(ds)
        index.loc[index["sequence"] == "s2", "consumed_media_composition"] = "measured"
        index.to_csv(tracks_index_path(ds), index=False)

        def probed(
            _ds: Dataset, entries: list[tuple[str, str]]
        ) -> dict[tuple[str, str], str]:
            return dict.fromkeys(entries, "probed anew")

        monkeypatch.setattr(
            "mosaic.core.pipeline.sequence_index.media_compositions_for", probed
        )

    plan = _plan(ds, _recipe(_step("speed")))

    (message,) = _cautions_of(plan, "speed", "changed since")
    assert message.startswith("1 entry of this step ")
    assert "--entries g:s2 " in message and "--entries g:s1" not in message
    assert not plan.problems


def test_a_conversion_above_makes_a_changed_entry_current_first(tmp_path: Path) -> None:
    ds = _source(tmp_path / "ds")
    _changed_raw_file(ds)

    plan = _plan(ds, _recipe(_convert(None), _step("speed", after=["convert"])))

    assert not _cautions_of(plan, "speed", "changed since")


def test_a_step_served_from_the_cache_is_not_warned_of_a_changed_entry(
    tmp_path: Path,
) -> None:
    ds = _source(tmp_path / "ds")
    recipe = _recipe(_step("speed"))
    _ = run_pipeline(ds, recipe)
    _changed_raw_file(ds)

    plan = _plan(ds, recipe)

    assert plan.step("speed").is_complete
    assert not _cautions_of(plan, "speed", "changed since")
