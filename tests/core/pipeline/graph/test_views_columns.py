"""The columns and the entity level of a step that reads one table per camera.

A feature that declares ``Provides(view_columns=True)`` writes the identity
columns of its views and each other column of a view as ``<column>__<camera>``,
so a recipe and a plan know the names of its output.
"""

from __future__ import annotations

from collections.abc import Collection, Generator, Iterable, Mapping
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline._views import entries_without_rows
from mosaic.core.pipeline.column_contract import (
    Column,
    Provides,
    canonical_provides,
    provides_json,
)
from mosaic.core.pipeline.graph import plan as graph_plan
from mosaic.core.pipeline.graph import (
    Plan,
    declaration_catalog,
    Recipe,
    editor_catalog,
    input_candidates,
    insert_candidates,
    plan_pipeline,
    resolved_levels,
    run_pipeline,
    step_type_detail,
    validation_report,
)
from mosaic.core.pipeline.graph.columns import ColumnSet, output_columns
from mosaic.core.pipeline.graph.validate import pair_rules
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import Result
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import (
    TREX_STEP,
    PairGaps,
    ViewsColumns,
    add_tracks_table,
    camera_variant,
    camera_variants,
    dataset_of_cameras,
    empty_entry,
    problem_places,
    recipe_of,
    registered_features,
    registered_views_steps,
    track_table,
    trex_step_variant,
)

ENTRY: Final[Entry] = ("g", "s")

_SPEED: Final[Mapping[str, JsonValue]] = {
    "id": "speed",
    "type": "feature",
    "feature": "speed-angvel",
    "inputs": ["tracks"],
    "tracks": {"step": "trex"},
}


@pytest.fixture(autouse=True)
def views_steps() -> Generator[None]:
    register_ops()
    with registered_views_steps(), registered_features(ViewsColumns, PairGaps):
        yield


def _views(views: JsonValue, step_id: str = "lined") -> dict[str, JsonValue]:
    return {
        "id": step_id,
        "type": "feature",
        "feature": ViewsColumns.name,
        "inputs": [],
        "params": {"views": views},
    }


def _of_step(step: str, cameras: JsonValue) -> dict[str, JsonValue]:
    return _views({"step": step, "cameras": cameras})


def _aggregate(
    columns: list[str],
    *inputs: str,
    step_id: str = "below",
    **params: JsonValue,
) -> dict[str, JsonValue]:
    read: list[JsonValue] = [
        "tracks" if name == "tracks" else {"step": name} for name in inputs
    ]
    named: list[JsonValue] = list(columns)
    return {
        "id": step_id,
        "type": "feature",
        "feature": "frame-aggregate",
        "inputs": read,
        "params": {"columns": named, **params},
    }


def _dataset(base: Path, *cameras: str) -> Dataset:
    """A dataset of *cameras* with a variant of the trex step per camera."""
    ds = dataset_of_cameras(base, {ENTRY: list(cameras)})
    for camera in cameras:
        _ = trex_step_variant(ds, ENTRY, camera=camera)
    return ds


def _places(found: Collection[tuple[str, str]]) -> list[str]:
    return sorted({step for step, _ in found})


def _checked(*steps: Mapping[str, JsonValue]) -> tuple[list[str], list[str]]:
    """The steps with a problem, and those with a caution, without a dataset."""
    report = validation_report({"steps": [dict(step) for step in steps]})
    problems = [(one.step, one.where) for one in report.problems]
    cautions = [(one.step, one.where) for one in report.cautions]
    return _places(problems), _places(cautions)


def _planned(ds: Dataset, *steps: Mapping[str, JsonValue]) -> Plan:
    return plan_pipeline(ds, recipe_of(*steps), refuse=False)


def _refused_in_plan(ds: Dataset, *steps: Mapping[str, JsonValue]) -> list[str]:
    return _places(problem_places(_planned(ds, *steps)))


@pytest.mark.parametrize(
    ("column", "problems", "cautions"),
    [
        ("speed__a", [], []),
        ("speed__b", [], []),
        ("angvel__a", [], ["below"]),
        ("nn_id__a", ["below"], []),
        ("speed", ["below"], []),
        ("speed__c", ["below"], []),
    ],
)
def test_the_columns_of_each_camera_are_known_by_name(
    column: str, problems: list[str], cautions: list[str]
) -> None:
    """The speed of each camera is certain, its angular speed only possible."""
    steps = (
        TREX_STEP,
        _SPEED,
        _of_step("speed", ["a", "b"]),
        _aggregate([column], "lined"),
    )

    assert _checked(*steps) == (problems, cautions)


def test_every_camera_is_a_caution_without_a_dataset() -> None:
    steps = (
        TREX_STEP,
        _SPEED,
        _of_step("speed", "all"),
        _aggregate(["speed__c"], "lined"),
    )

    assert _checked(*steps) == ([], ["below"])


@pytest.mark.parametrize("tables", [True, False])
def test_every_camera_is_known_in_a_plan(tmp_path: Path, tables: bool) -> None:
    """A plan knows the cameras, with or without a tracks table to read."""
    ds = (
        _dataset(tmp_path, "a", "b")
        if tables
        else dataset_of_cameras(tmp_path, {ENTRY: ["a", "b"]})
    )
    steps = (TREX_STEP, _SPEED, _of_step("speed", "all"))

    known = _refused_in_plan(ds, *steps, _aggregate(["speed__b"], "lined"))
    unknown = _refused_in_plan(ds, *steps, _aggregate(["speed__c"], "lined"))

    assert "below" not in known
    assert "below" in unknown


@pytest.mark.parametrize(
    ("upstream", "level"),
    [("speed", "individual"), ("agg", "global"), ("trex", "individual")],
)
def test_the_level_is_that_of_the_views(upstream: str, level: str) -> None:
    recipe = recipe_of(
        TREX_STEP,
        _SPEED,
        _aggregate(["speed"], "speed", step_id="agg"),
        _of_step(upstream, ["a", "b"]),
    )

    assert resolved_levels(recipe, declaration_catalog())["lined"] == level


def test_stored_runs_give_the_level_their_feature_declares() -> None:
    views: dict[str, JsonValue] = {
        camera: {"feature": "frame-aggregate", "run_id": f"0.1-{camera * 10}"}
        for camera in ("a", "b")
    }
    recipe = recipe_of(_views(views))

    assert resolved_levels(recipe, declaration_catalog())["lined"] == "global"


def _derived(ds: Dataset, upstream: str) -> dict[str, JsonValue]:
    """Per camera, a ``derive-columns`` run over a run of *upstream*."""
    from mosaic.behavior.feature_library.derive_columns import DeriveColumns
    from mosaic.behavior.feature_library.frame_aggregate import FrameAggregate
    from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel

    views: dict[str, JsonValue] = {}
    for camera, variant in camera_variants(ds, ENTRY).items():
        source = (
            FrameAggregate(params={"columns": ["X"]})
            if upstream == "frame-aggregate"
            else SpeedAngvel()
        )
        read = run_feature(ds, source, tracks_run_id=variant)
        assert read.run_id is not None
        column = "X_mean" if upstream == "frame-aggregate" else "speed"
        of_read = Result(feature=read.feature, run_id=read.run_id)
        derived = run_feature(
            ds,
            DeriveColumns(
                DeriveColumns.Inputs((of_read,)),
                params={"columns": [{"name": "twice", "expr": f"{column} * 2"}]},
            ),
        )
        assert derived.run_id is not None
        views[camera] = {"feature": derived.feature, "run_id": derived.run_id}
    return views


@pytest.mark.parametrize(
    ("upstream", "refused"),
    [("frame-aggregate", False), ("speed-angvel", True)],
)
def test_a_run_that_keeps_its_input_level_is_followed_in_a_plan(
    tmp_path: Path, upstream: str, refused: bool
) -> None:
    """Over runs of ``derive-columns``, the level is that of what they read.

    Without a dataset the runs are not followed, and no level is refused below.
    A plan finds the runs behind them: a global step joins a pair input, and an
    individual one does not.
    """
    ds = dataset_of_cameras(tmp_path, {ENTRY: ["a", "b"]})
    views = _derived(ds, upstream)
    pair_runs: dict[str, JsonValue] = {
        camera: {"feature": PairGaps.name, "run_id": f"0.1-{camera * 10}"}
        for camera in ("a", "b")
    }
    steps = (
        _views(views),
        _views(pair_runs, step_id="pairs"),
        _aggregate(["twice"], "lined", "pairs", step_id="joining"),
    )

    without_dataset, _ = _checked(*steps)
    in_plan = _refused_in_plan(ds, *steps)

    assert "joining" not in without_dataset
    assert ("joining" in in_plan) is refused


@pytest.mark.parametrize(
    ("column", "problems", "cautions"),
    [
        ("X__a", [], []),
        ("made_up__a", [], ["below"]),
        ("nn_id__a", ["below"], []),
        ("X", ["below"], []),
    ],
)
@pytest.mark.parametrize(
    "views",
    [
        (_views({"a": "trex.0.1-aaaaaaaaaa", "b": "trex.0.1-bbbbbbbbbb"}),),
        (TREX_STEP, _of_step("trex", ["a", "b"])),
    ],
    ids=["variants", "step that writes tracks"],
)
def test_views_of_tracks_hold_the_columns_of_tracks(
    views: tuple[Mapping[str, JsonValue], ...],
    column: str,
    problems: list[str],
    cautions: list[str],
) -> None:
    """Without a dataset, a column that no schema lists is possible."""
    steps = (*views, _aggregate([column], "lined"))

    assert _checked(*steps) == (problems, cautions)


def test_views_of_a_conversion_hold_the_columns_of_its_converter() -> None:
    """``rearing`` is certain from this converter, and possible of other tracks."""
    converted: Mapping[str, JsonValue] = {
        "id": "converted",
        "type": "op",
        "kind": "convert-tracks",
        "params": {"source_format": "lmt_sqlite"},
    }
    steps = (
        converted,
        _of_step("converted", ["a", "b"]),
        _aggregate(["rearing__a"], "lined"),
    )

    assert _checked(*steps) == ([], [])


@pytest.mark.parametrize(
    ("column", "refused"),
    [("X__a", []), ("feat_a__b", []), ("made_up__a", ["below"]), ("X__c", ["below"])],
)
def test_a_plan_reads_the_tables_of_each_variant(
    tmp_path: Path, column: str, refused: list[str]
) -> None:
    ds = dataset_of_cameras(tmp_path, {ENTRY: ["a", "b"]})
    variants: dict[str, JsonValue] = {**camera_variants(ds, ENTRY)}

    steps = (_views(variants), _aggregate([column], "lined"))

    assert _refused_in_plan(ds, *steps) == refused


@pytest.mark.parametrize(
    ("column", "refused"),
    [("only_b__b", []), ("only_b__a", ["below"])],
)
def test_each_camera_is_read_from_its_own_step(
    tmp_path: Path, column: str, refused: list[str]
) -> None:
    """A column that only the tracks of one camera hold is that camera's alone."""
    ds = _dataset(tmp_path, "a", "b")
    variant = trex_step_variant(ds, ENTRY, camera="b")
    table = track_table(*ENTRY).assign(only_b=1.0)
    add_tracks_table(ds, variant, table, camera="b")
    copied: Mapping[str, JsonValue] = {
        "id": "copied",
        "type": "feature",
        "feature": "derive-columns",
        "inputs": ["tracks"],
        "tracks": {"step": "trex"},
        "params": {"columns": [{"name": "twice", "expr": "X * 2"}]},
    }
    steps = (TREX_STEP, copied, _of_step("copied", ["a", "b"]))

    assert _refused_in_plan(ds, *steps, _aggregate([column], "lined")) == refused


def test_a_plan_reads_the_tracks_index_once_for_all_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each camera of each views step is answered from the plan's one read."""
    ds = dataset_of_cameras(tmp_path, {ENTRY: ["a", "b"]})
    variants: dict[str, JsonValue] = {**camera_variants(ds, ENTRY)}
    given: list[pd.DataFrame] = []

    def recorded(
        ds: Dataset, rows: pd.DataFrame, variant: str, entries: Iterable[Entry]
    ) -> set[Entry]:
        given.append(rows)
        return entries_without_rows(ds, rows, variant, entries)

    monkeypatch.setattr(graph_plan, "entries_without_rows", recorded)
    steps = (_views(variants), _views(variants, "again"))

    assert _planned(ds, *steps).problems == ()
    assert len(given) == 4
    assert all(rows is given[0] for rows in given)


_LATER: Final[Entry] = ("g", "t")


def _with_an_empty_table(
    base: Path, *, rows_elsewhere: bool
) -> tuple[Dataset, dict[str, JsonValue]]:
    """Cameras ``a`` and ``b``, where ``b`` saw no animal in the later entry.

    The empty table holds no ``X``, and holds ``only_empty``, which no table of
    ``b`` with rows holds. Without *rows_elsewhere* no table of ``b`` has rows.
    """
    ds = dataset_of_cameras(base, {ENTRY: ["a", "b"], _LATER: ["a", "b"]})
    variants = {
        "a": camera_variant(ds, "a", ENTRY, _LATER),
        "b": camera_variant(ds, "b", ENTRY),
    }
    columns = ["frame", "time", "id", "group", "sequence"]
    for entry in (_LATER,) if rows_elsewhere else (_LATER, ENTRY):
        table = track_table(*entry)[columns].assign(only_empty=1.0)
        add_tracks_table(ds, variants["b"], table, camera="b")
        empty_entry(ds, variants["b"], entry)
    return ds, {**variants}


@pytest.mark.parametrize(
    ("column", "rows_elsewhere", "refused"),
    [
        ("X__b", True, []),
        ("made_up__b", True, ["below"]),
        ("only_empty__b", True, ["below"]),
        # The run fails the entry for the missing view, and no column problem
        # takes its place.
        ("X__b", False, []),
    ],
)
def test_a_table_without_rows_has_the_columns_of_its_variant_in_a_plan(
    tmp_path: Path, column: str, rows_elsewhere: bool, refused: list[str]
) -> None:
    ds, variants = _with_an_empty_table(tmp_path, rows_elsewhere=rows_elsewhere)
    recipe = recipe_of(_views(variants), _aggregate([column], "lined"))

    plan = plan_pipeline(ds, recipe, scope=Scope(entries=[_LATER]), refuse=False)

    assert _places(problem_places(plan)) == refused


def test_the_run_computes_an_entry_whose_table_has_no_rows(tmp_path: Path) -> None:
    ds, variants = _with_an_empty_table(tmp_path, rows_elsewhere=True)
    recipe = recipe_of(_views(variants), _aggregate(["X__b"], "lined"))
    scope = Scope(entries=[_LATER])

    _ = run_pipeline(ds, recipe, scope=scope)

    plan = plan_pipeline(ds, recipe, scope=scope, refuse=False)
    assert "X__b_mean" in _output(ds, plan, "below", _LATER).columns


def _stored(feature: str, digit: str) -> dict[str, JsonValue]:
    """Per camera, a reference to a run of *feature* that no dataset holds."""
    return {
        camera: {"feature": feature, "run_id": f"0.1-{digit}{camera * 9}"}
        for camera in ("a", "b")
    }


def _joining(step_id: str, *inputs: str) -> dict[str, JsonValue]:
    return _aggregate(["twice"], *inputs, step_id=step_id)


def _of_unknown_level(*steps: Mapping[str, JsonValue]) -> Recipe:
    """*steps* below a step of unknown level, a pair step and an individual one."""
    return recipe_of(
        _views(_stored("derive-columns", "1")),
        _views(_stored(PairGaps.name, "2"), step_id="pairs"),
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
        },
        *steps,
    )


@pytest.mark.parametrize(
    ("wired", "offered", "allowed"),
    [
        ("pairs", "lined", True),
        ("lined", "pairs", True),
        ("pairs", "speed", False),
    ],
)
def test_an_editor_offers_a_wire_of_unknown_level(
    wired: str, offered: str, allowed: bool
) -> None:
    recipe = _of_unknown_level(_joining("joining", wired))

    found = input_candidates(recipe, "joining")

    assert found.candidates[offered].allowed is allowed


@pytest.mark.parametrize(
    ("inputs", "after", "inserted", "allowed"),
    [
        # The inserted step keeps the unknown level of the step above it.
        (("lined", "pairs"), "lined", "derive-columns", True),
        # Another input of the reading step has the unknown level.
        (("pairs", "lined"), "pairs", "derive-columns", True),
        # The inserted step states its own level, which is not the pair's.
        (("lined", "pairs"), "lined", "local-order-metrics", False),
    ],
)
def test_an_editor_offers_an_insertion_of_unknown_level(
    inputs: tuple[str, ...], after: str, inserted: str, allowed: bool
) -> None:
    recipe = _of_unknown_level(_joining("joining", *inputs))

    found = insert_candidates(recipe, after)

    assert found.candidates[inserted].allowed is allowed, found.candidates[inserted]


@pytest.mark.parametrize(
    ("consumer", "inputs", "problems"),
    [
        ("frame-aggregate", ("pairs", "speed", "lined"), ["joining"]),
        ("frame-aggregate", ("pairs", "lined"), []),
        # A step that takes individual rows after pair rows, whose first input
        # may be either.
        ("temporal-stack", ("lined", "speed", "pairs"), []),
        ("temporal-stack", ("speed", "pairs", "lined"), ["joining"]),
    ],
)
def test_the_inputs_of_known_level_are_still_compared(
    consumer: str, inputs: tuple[str, ...], problems: list[str]
) -> None:
    joining: dict[str, JsonValue] = {
        "id": "joining",
        "type": "feature",
        "feature": consumer,
        "inputs": [{"step": name} for name in inputs],
    }
    if consumer == "frame-aggregate":
        joining["params"] = {"columns": ["twice"]}
    recipe = _of_unknown_level(joining)

    report = validation_report(recipe.model_dump(mode="json"))

    assert sorted({one.step for one in report.problems}) == problems


def test_an_unset_declaration_is_written_nowhere() -> None:
    """A stored definition keeps the bytes it had before the flag."""
    unset = Provides(adds=(Column("x"),))
    declared = Provides(adds=(Column("x"),), view_columns=True)

    assert "view_columns" not in provides_json(unset)
    assert canonical_provides(provides_json(unset)) == provides_json(unset)
    assert provides_json(declared)["view_columns"] is True


def test_a_step_type_detail_lists_the_flag_where_it_is_set() -> None:
    listed = {
        entry.name
        for entry in editor_catalog().entries
        if entry.provides is not None
        and "view_columns" in entry.provides.model_dump(mode="json")
    }
    detail = step_type_detail(ViewsColumns.name)
    other = step_type_detail("speed-angvel")

    assert detail.model_dump()["view_columns"] is True
    assert "view_columns" not in other.model_dump()
    assert listed == {ViewsColumns.name}


def test_an_at_sign_in_a_camera_is_part_of_the_column(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, "a", "x@y")
    recipe = recipe_of(
        TREX_STEP,
        _SPEED,
        _of_step("speed", "all"),
        _aggregate(["speed__x@y"], "lined"),
    )

    plan = plan_pipeline(ds, recipe, refuse=False)
    assert plan.problems == ()
    _ = run_pipeline(ds, recipe)

    table = _output(ds, plan_pipeline(ds, recipe, refuse=False), "lined")
    assert "speed__x@y" in table.columns


def _output(
    ds: Dataset, plan: Plan, step_id: str, entry: Entry = ENTRY
) -> pd.DataFrame:
    step = plan.step(step_id)
    assert step.run_id is not None
    root = feature_run_root(ds, step.storage_name, step.run_id)
    return pd.read_parquet(root / f"{make_entry_key(*entry)}.parquet")


def test_a_symmetric_column_of_every_view_is_counted_once(tmp_path: Path) -> None:
    """The sum over the lined-up gap is the gap, as over one camera's table."""
    ds = dataset_of_cameras(tmp_path, {ENTRY: ["a", "b"]})
    for camera in ("a", "b"):
        variant = trex_step_variant(ds, ENTRY, camera=camera)
        table = track_table(*ENTRY, n_ids=2)
        add_tracks_table(ds, variant, table, camera=camera)
    pairs: Mapping[str, JsonValue] = {
        "id": "pairs",
        "type": "feature",
        "feature": PairGaps.name,
        "inputs": ["tracks"],
        "tracks": {"step": "trex"},
    }
    recipe = recipe_of(
        TREX_STEP,
        pairs,
        _of_step("pairs", ["a", "b"]),
        _aggregate(["gap__a"], "lined", aggs=["sum"]),
    )

    plan = plan_pipeline(ds, recipe, refuse=False)
    assert plan.problems == ()
    assert plan.step("below").spec.params["pairs"] == "once"
    _ = run_pipeline(ds, recipe)

    summed = _output(ds, plan_pipeline(ds, recipe, refuse=False), "below")
    np.testing.assert_allclose(summed["gap__a_sum"], np.sqrt(2.0))


def _pair_view(*, symmetric: bool, plain: str = "") -> ColumnSet:
    """A view of pair rows that may hold the family ``gap__``."""
    sure = frozenset({"frame", "id1", "id2", "perspective"})
    return ColumnSet(
        guaranteed=sure,
        possible=sure | ({plain} if plain else set[str]()),
        possible_prefixes=frozenset({"gap__"}),
        symmetric_prefixes=frozenset({"gap__"} if symmetric else ()),
        mirrored=True,
    )


@pytest.mark.parametrize(
    ("first", "second", "symmetric"),
    [
        (_pair_view(symmetric=True), _pair_view(symmetric=True), True),
        (_pair_view(symmetric=True), _pair_view(symmetric=False), False),
        # The second view's plain ``gap`` is written ``gap__b``, inside the family.
        (
            _pair_view(symmetric=True),
            _pair_view(symmetric=True, plain="gap"),
            False,
        ),
    ],
)
def test_a_family_is_symmetric_when_every_view_holds_it_so(
    first: ColumnSet, second: ColumnSet, symmetric: bool
) -> None:
    columns = output_columns(
        Provides(view_columns=True),
        ColumnSet(),
        {},
        {"a": first, "b": second},
    )

    assert columns.mirrored
    assert columns.is_symmetric("gap__mean__a") is symmetric


@pytest.mark.parametrize("mirrored", [True, False])
def test_the_rows_are_mirrored_when_those_of_every_view_are(mirrored: bool) -> None:
    view = ColumnSet(
        guaranteed=frozenset({"frame", "gap"}),
        possible=frozenset({"frame", "gap"}),
        symmetric=frozenset({"gap"}),
        mirrored=True,
    )
    other = ColumnSet(
        guaranteed=frozenset({"frame"}),
        possible=frozenset({"frame"}),
        mirrored=mirrored,
    )

    columns = output_columns(
        Provides(view_columns=True), ColumnSet(), {}, {"a": view, "b": other}
    )

    assert columns.is_symmetric("gap__a")
    assert not columns.is_symmetric("gap__b")
    assert columns.mirrored is mirrored
    assert columns.guaranteed == {"frame", "gap__a"}


def test_two_stored_runs_leave_every_row_of_a_pair_read() -> None:
    """The columns of a stored run are unknown, so no column of it is symmetric."""
    views: dict[str, JsonValue] = {
        camera: {"feature": PairGaps.name, "run_id": f"0.1-{camera * 10}"}
        for camera in ("a", "b")
    }
    recipe = recipe_of(_views(views), _aggregate(["gap__a"], "lined", aggs=["sum"]))

    assert pair_rules(recipe)["below"] == "each_perspective"
