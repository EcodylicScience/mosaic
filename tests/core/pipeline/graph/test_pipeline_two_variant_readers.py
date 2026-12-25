"""An entry that a conversion and a tracker both give tracks has two variants.

A step reading the tracks with no ``tracks`` reference cannot choose one. Where a
conversion has yet to convert such an entry, the variant is not there when the recipe
is planned, so the plan refuses the step from the entries that the conversion will
give it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import permutations
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    Recipe,
    RecipeRefused,
    load_request,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.rollup import request_rollup
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    CONVERT_TREX_STEP,
    SPEED_OF_TRACKS_STEP,
    SPEED_OF_TREX_STEP,
    TREX_STEP,
    FakeTrex,
    add_trex_groups,
    as_source_rows,
    dataset_of_cameras,
    install_fake_trex,
    recipe_of,
)

register_ops()

S1: Final = ("g", "s1")
S2: Final = ("g", "s2")
READS_EITHER: Final = recipe_of(CONVERT_TREX_STEP, TREX_STEP, SPEED_OF_TRACKS_STEP)
READS_TREX: Final = recipe_of(CONVERT_TREX_STEP, TREX_STEP, SPEED_OF_TREX_STEP)
READS_CONVERTED: Final = recipe_of(
    CONVERT_TREX_STEP,
    TREX_STEP,
    {**SPEED_OF_TRACKS_STEP, "tracks": {"step": "convert"}},
)


def _dataset(
    base: Path,
    cameras: Mapping[Entry, Sequence[str]],
    *,
    tracked: Sequence[Entry],
    pending: Sequence[str],
) -> Dataset:
    """Videos of *cameras*, the entries of *tracked* tracked by the tracker already.

    *pending* are the sequences whose exports are indexed and not converted.
    """
    ds = dataset_of_cameras(base / "ds", cameras)
    if tracked:
        _finishes(ds, recipe_of(TREX_STEP), scope=Scope(entries=list(tracked)))
    add_trex_groups(ds, {"g": list(pending)})
    return ds


# Each case: the cameras of the two entries, and those tracked already.
CASES: Final[dict[str, tuple[dict[Entry, list[str]], list[Entry]]]] = {
    "several-cameras": ({S1: ["a", "b"], S2: ["a", "b"]}, [S1]),
    "one-camera": ({S1: ["x"], S2: ["x"]}, [S1]),
    "untracked": ({S1: ["x"], S2: ["x"]}, []),
}


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeTrex:
    return install_fake_trex(monkeypatch)


def _case(base: Path, case: str) -> Dataset:
    cameras, tracked = CASES[case]
    pending = [entry[1] for entry in cameras if entry not in tracked]
    return _dataset(base, cameras, tracked=tracked, pending=pending)


def _finishes(
    ds: Dataset,
    recipe: Recipe,
    step_scopes: Mapping[str, Scope] | None = None,
    *,
    scope: Scope | None = None,
) -> None:
    submitted = submit_request(ds, recipe, scope=scope, step_scopes=step_scopes)

    _ = run_pipeline(ds, recipe, request=submitted.request)

    request = load_request(ds.base_dir, submitted.request.request_id)
    assert request_rollup(ds.base_dir, request).status == "finished"


@pytest.mark.parametrize("case", CASES)
def test_a_reader_of_either_variant_is_refused_before_anything_runs(
    tmp_path: Path, fake: FakeTrex, case: str
) -> None:
    ds = _case(tmp_path, case)
    fake.converted.clear()

    with pytest.raises(RecipeRefused) as refused:
        _ = submit_request(ds, READS_EITHER)

    [problem] = refused.value.problems
    assert problem.step.partition("@")[0] == "speed-angvel"
    assert problem.where == "tracks"
    assert "g:s2" in problem.message
    assert "`tracks` reference to 'trex'" in problem.message
    # Beside a converted table, the cameras of an entry cannot be read apart.
    offers_scope = "a step scope on 'convert'" in problem.message
    assert offers_scope == (case != "several-cameras")
    assert fake.converted == []


@pytest.mark.parametrize("case", CASES)
def test_a_reference_to_the_tracker_lets_the_recipe_finish(
    tmp_path: Path, fake: FakeTrex, case: str
) -> None:
    _finishes(_case(tmp_path, case), READS_TREX)


def test_a_reference_to_the_conversion_lets_the_recipe_finish(
    tmp_path: Path, fake: FakeTrex
) -> None:
    _finishes(_case(tmp_path, "one-camera"), READS_CONVERTED)


def test_a_step_scope_on_the_conversion_lets_the_recipe_finish(
    tmp_path: Path, fake: FakeTrex
) -> None:
    """The scope keeps the conversion to an entry that has no video to track."""
    ds = _dataset(tmp_path, {S1: ["x"]}, tracked=[], pending=["s1", "s2"])
    step_scopes = {"convert": Scope(entries=[S2]), "trex": Scope(entries=[S1])}

    with pytest.raises(RecipeRefused):
        _ = submit_request(ds, READS_EITHER)
    _finishes(ds, READS_EITHER, step_scopes)


@pytest.mark.parametrize("case", CASES)
def test_the_recipe_without_the_conversion_finishes(
    tmp_path: Path, fake: FakeTrex, case: str
) -> None:
    _finishes(_case(tmp_path, case), recipe_of(TREX_STEP, SPEED_OF_TRACKS_STEP))


# Every order in which the conversion, the tracker and the reader can be declared.
ORDERS: Final = tuple(
    "-".join(names) for names in permutations(("convert", "trex", "speed"))
)


def _ordered(order: str, reader: Mapping[str, JsonValue]) -> Recipe:
    """The conversion, the tracker and *reader*, declared in *order*."""
    steps = {"convert": CONVERT_TREX_STEP, "trex": TREX_STEP, "speed": reader}
    return recipe_of(*(steps[name] for name in order.split("-")))


def _reads(step_id: str) -> Mapping[str, JsonValue]:
    return {**SPEED_OF_TRACKS_STEP, "tracks": {"step": step_id}}


# The step scopes of the reader: none, and one that keeps the converted entry out.
READER_SCOPES: Final[dict[str, dict[str, Scope]]] = {
    "whole-reader": {},
    "scoped-reader": {"speed-angvel": Scope(entries=[S1])},
}


@pytest.mark.parametrize("reader_scope", READER_SCOPES)
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("order", ORDERS)
def test_a_reader_of_either_variant_is_refused_in_every_order(
    tmp_path: Path, fake: FakeTrex, order: str, case: str, reader_scope: str
) -> None:
    ds = _case(tmp_path, case)
    fake.converted.clear()
    recipe = _ordered(order, SPEED_OF_TRACKS_STEP)

    with pytest.raises(RecipeRefused) as refused:
        _ = submit_request(ds, recipe, step_scopes=READER_SCOPES[reader_scope])

    [problem] = refused.value.problems
    assert problem.step.partition("@")[0] == "speed-angvel"
    assert problem.where == "tracks"
    assert "g:s2" in problem.message
    assert fake.converted == []


def _runs_in(order: str, case: str) -> bool:
    """Whether *order* runs on the dataset of *case* in one go.

    A dataset with no tracks leaves the entries of a step unknown until the conversion
    has run, so a tracker or a reader declared ahead of it stalls there.
    """
    return bool(CASES[case][1]) or order.startswith("convert")


# The orders and cases that run in one go, whatever the reader reads.
RUNNABLE: Final = tuple(
    (order, case) for order in ORDERS for case in CASES if _runs_in(order, case)
)


@pytest.mark.parametrize("reader_scope", READER_SCOPES)
@pytest.mark.parametrize(("order", "case"), RUNNABLE)
def test_a_reference_to_the_tracker_finishes_in_every_order(
    tmp_path: Path, fake: FakeTrex, order: str, case: str, reader_scope: str
) -> None:
    recipe = _ordered(order, _reads("trex"))

    _finishes(_case(tmp_path, case), recipe, READER_SCOPES[reader_scope])


@pytest.mark.parametrize(
    ("order", "case"),
    [(order, case) for order, case in RUNNABLE if case != "several-cameras"],
)
def test_a_reference_to_the_conversion_finishes_in_every_order(
    tmp_path: Path, fake: FakeTrex, order: str, case: str
) -> None:
    _finishes(_case(tmp_path, case), _ordered(order, _reads("convert")))


@pytest.mark.parametrize("reader_scope", READER_SCOPES)
@pytest.mark.parametrize("order", ORDERS)
def test_disjoint_entries_of_conversion_and_tracker_finish_in_every_order(
    tmp_path: Path, fake: FakeTrex, order: str, reader_scope: str
) -> None:
    """The converted entry has no video, and a step scope keeps the tracker off it."""
    ds = _dataset(tmp_path, {S1: ["x"]}, tracked=[S1], pending=["s2"])
    step_scopes = {"trex": Scope(entries=[S1]), **READER_SCOPES[reader_scope]}

    _finishes(ds, _ordered(order, SPEED_OF_TRACKS_STEP), step_scopes)


@pytest.mark.parametrize("order", ORDERS)
def test_an_entry_converted_before_is_refused_before_the_tracker_runs(
    tmp_path: Path, fake: FakeTrex, order: str
) -> None:
    ds = _case(tmp_path, "one-camera")
    _finishes(ds, recipe_of(CONVERT_TREX_STEP))
    fake.converted.clear()

    with pytest.raises(RecipeRefused) as refused:
        _ = submit_request(ds, _ordered(order, SPEED_OF_TRACKS_STEP))

    [problem] = refused.value.problems
    assert "g:s2" in problem.message
    assert fake.converted == []


def test_a_tracker_that_writes_no_table_leaves_the_reader_one_variant(
    tmp_path: Path, fake: FakeTrex
) -> None:
    params: dict[str, JsonValue] = {
        "detect_type": "background_subtraction",
        "convert_to_tracks": False,
    }
    silent = {**TREX_STEP, "params": params}
    ds = _case(tmp_path, "one-camera")

    recipe = recipe_of(CONVERT_TREX_STEP, silent, SPEED_OF_TRACKS_STEP)

    # Named, so that the tracker covers the pending entry, which has no table.
    _ = submit_request(ds, recipe, scope=Scope(entries=[S1, S2]))


def test_a_pending_entry_that_no_video_shows_is_not_refused(
    tmp_path: Path, fake: FakeTrex
) -> None:
    ds = _dataset(tmp_path, {S1: ["x"]}, tracked=[], pending=["s2"])

    _finishes(ds, READS_EITHER, {"trex": Scope(entries=[S1])})


def test_a_converted_entry_that_no_video_shows_is_not_refused(
    tmp_path: Path, fake: FakeTrex
) -> None:
    """The tracker cannot give it a second variant."""
    ds = _dataset(tmp_path, {S1: ["x"]}, tracked=[S1], pending=["s2"])
    _finishes(ds, recipe_of(CONVERT_TREX_STEP))

    # Submitting is what refuses a plan problem.
    _ = submit_request(ds, READS_EITHER)


def test_a_complete_reader_of_an_entry_to_be_converted_is_refused(
    tmp_path: Path, fake: FakeTrex
) -> None:
    ds = dataset_of_cameras(tmp_path / "ds", {S1: ["x"]})
    _finishes(ds, recipe_of(TREX_STEP, SPEED_OF_TRACKS_STEP))
    add_trex_groups(ds, {"g": ["s1"]})

    with pytest.raises(RecipeRefused):
        _ = submit_request(ds, READS_EITHER)


# Entries converted by an earlier request, in a recipe without a conversion.
TRACKS_AND_READS: Final = recipe_of(TREX_STEP, SPEED_OF_TRACKS_STEP)


def _converted_before(
    base: Path, cameras: Mapping[Entry, Sequence[str]], pending: Sequence[str]
) -> Dataset:
    """A dataset of *cameras* whose sequences of *pending* are converted already."""
    ds = _dataset(base, cameras, tracked=[], pending=pending)
    _finishes(ds, recipe_of(CONVERT_TREX_STEP))
    return ds


@pytest.mark.parametrize("stored", ["table", "source"])
@pytest.mark.parametrize("cameras", [["x"], ["a", "b"]], ids=["one", "several"])
def test_a_tracker_over_a_converted_entry_is_refused_before_it_runs(
    tmp_path: Path, fake: FakeTrex, cameras: list[str], stored: str
) -> None:
    ds = _converted_before(tmp_path, {S1: cameras, S2: cameras}, ["s2"])
    if stored == "source":
        as_source_rows(ds)
    fake.converted.clear()

    with pytest.raises(RecipeRefused) as refused:
        _ = submit_request(ds, TRACKS_AND_READS)

    [problem] = refused.value.problems
    assert problem.where == "tracks"
    assert "an earlier conversion" in problem.message
    assert "g:s2" in problem.message
    assert "`tracks` reference to 'trex'" in problem.message
    assert "a step scope on 'trex'" in problem.message
    assert fake.converted == []


@pytest.mark.parametrize(
    ("recipe", "step_scopes"),
    [
        (recipe_of(TREX_STEP, SPEED_OF_TREX_STEP), {}),
        (TRACKS_AND_READS, {"trex": Scope(entries=[S1])}),
    ],
    ids=["a-reference-to-the-tracker", "a-step-scope-on-the-tracker"],
)
def test_the_remedies_over_a_converted_entry_finish(
    tmp_path: Path,
    fake: FakeTrex,
    recipe: Recipe,
    step_scopes: dict[str, Scope],
) -> None:
    ds = _converted_before(tmp_path, {S1: ["x"], S2: ["x"]}, ["s2"])

    _finishes(ds, recipe, step_scopes)


def test_a_converted_entry_without_a_video_is_read_beside_tracked_ones(
    tmp_path: Path, fake: FakeTrex
) -> None:
    ds = _converted_before(tmp_path, {S1: ["x"]}, ["s2"])

    submitted = submit_request(ds, TRACKS_AND_READS, allow_partial=True)

    _ = run_pipeline(ds, TRACKS_AND_READS, request=submitted.request)
    request = load_request(ds.base_dir, submitted.request.request_id)
    assert request_rollup(ds.base_dir, request).status == "finished"


def test_a_tracker_without_tables_reads_a_converted_entry(
    tmp_path: Path, fake: FakeTrex
) -> None:
    params: dict[str, JsonValue] = {
        "detect_type": "background_subtraction",
        "convert_to_tracks": False,
    }
    recipe = recipe_of({**TREX_STEP, "params": params}, SPEED_OF_TRACKS_STEP)
    ds = _converted_before(tmp_path, {S1: ["x"], S2: ["x"]}, ["s1", "s2"])

    # Submitting is what refuses a plan problem.
    _ = submit_request(ds, recipe)
