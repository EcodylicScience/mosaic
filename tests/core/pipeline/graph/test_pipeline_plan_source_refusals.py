"""What a plan refuses for a tracks table that is not stored.

A plan reads no raw tracks file and writes nothing, and it names what a run would
refuse: a conversion that no read could repeat, a step that opens the stored table
file of an entry that keeps none, and a linked entry that keeps none. A run of
such a step refuses the same way before it computes anything.
"""

from __future__ import annotations

import os
import shutil
import sys
from collections.abc import Collection, Generator, Mapping
from pathlib import Path
from typing import ClassVar, Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.label_converter import TracksPlacementRefused
from mosaic.core.pipeline.graph import (
    Plan,
    PlannedStep,
    Recipe,
    RecipeRefused,
    plan_pipeline,
    read_recipe,
    run_pipeline,
)
from mosaic.core.pipeline.graph import plan as plan_module
from mosaic.core.pipeline.graph.wire import Problem
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.plan_reads import PlanReads
from mosaic.core.pipeline.tracks_index import read_tracks_index, tracks_rows
from mosaic.core.pipeline.tracks_raw_index import TracksRawIndexScope
from mosaic.core.scope import Scope
from mosaic.core.track_converter import TRACK_CONVERTERS, register_track_converter
from tests.helpers import (
    ASSIGN_SOURCE,
    CompanionReadConverter,
    WidthReader,
    as_source_rows,
    conversion_count,
    convert_as_source,
    converted_read_dataset,
    copy_of,
    count_index_reads_by_path,
    index_boris_labels,
    listing_count,
    make_dataset,
    mark_as_source,
    read_raw_file,
    registered_features,
    registered_read_converters,
    registered_views_steps,
    scanned_read_dataset,
    seed_standard,
    tree_snapshot,
    two_source_cameras,
    views_recipe,
    write_read_file,
)

SEQUENCES: Final = ("s1", "s2")
COMPANION: Final = "read__companion"
LISTED: Final = "read__listed"


class _MergingConverter(CompanionReadConverter):
    """A :class:`CompanionReadConverter` whose files merge per sequence."""

    src_format: ClassVar[str] = "read__merging"
    merges_per_sequence: ClassVar[bool] = True


@pytest.fixture(autouse=True)
def read_converters() -> Generator[None]:
    with registered_read_converters():
        _ = register_track_converter(_MergingConverter)
        try:
            yield
        finally:
            _ = TRACK_CONVERTERS.pop(_MergingConverter.src_format)


def _convert(src_format: str = COMPANION, **params: JsonValue) -> dict[str, JsonValue]:
    return {
        "id": "convert",
        "type": "op",
        "kind": "convert-tracks",
        "params": {"source_format": src_format, **params},
    }


def _resample(source: JsonValue) -> dict[str, JsonValue]:
    params: dict[str, JsonValue] = {"target_fps": 5.0, "source_tracks_run_id": source}
    return {"id": "resample", "type": "op", "kind": "resample-tracks", "params": params}


def _recipe(*steps: dict[str, JsonValue]) -> Recipe:
    return read_recipe({"steps": list(steps)})


def _planned(
    ds: Dataset,
    recipe: Recipe,
    scope: Scope | None = None,
    *,
    step_scopes: Mapping[str, Scope] | None = None,
) -> Plan:
    return plan_pipeline(ds, recipe, scope=scope, step_scopes=step_scopes, refuse=False)


def _ran(
    ds: Dataset,
    recipe: Recipe,
    *,
    step_scopes: Mapping[str, Scope] | None = None,
) -> dict[str, str]:
    """Run *recipe*, which the plan refuses nothing of, and each step's state."""
    assert not _refusals(_planned(ds, recipe, step_scopes=step_scopes))
    run = run_pipeline(ds, recipe, step_scopes=step_scopes)
    for outcome in run.outcomes:
        assert not outcome.failed_entries, outcome
    return {outcome.step_id: outcome.state for outcome in run.outcomes}


def _messages(plan: Plan, step: str, where: str) -> list[str]:
    return [
        found.message
        for found in plan.problems
        if found.step == step and found.where == where
    ]


def _refusals(plan: Plan) -> list[str]:
    """The messages of the problems that ask for a stored table."""
    return [
        found.message
        for found in plan.problems
        if 'store: "table"' in found.message or "--store table" in found.message
    ]


def _variant(ds: Dataset) -> str:
    (variant,) = set(read_tracks_index(ds)["run_id"])
    return str(variant)


def _after_convert(step: dict[str, JsonValue]) -> dict[str, JsonValue]:
    above: list[JsonValue] = ["convert"]
    return {**step, "after": above}


def _scanned(
    root: Path, sequences: tuple[str, ...] = SEQUENCES, src_format: str = COMPANION
) -> Dataset:
    return scanned_read_dataset(root, sequences, src_format=src_format)


# --- a conversion that merges -----------------------------------------------------


@pytest.mark.parametrize(
    ("src_format", "params"),
    [(COMPANION, {"merge_per_sequence": True}), ("read__merging", {})],
    ids=["asked", "by default"],
)
def test_a_merge_asked_for_no_table_is_a_problem_of_the_step(
    tmp_path: Path, src_format: str, params: dict[str, JsonValue]
) -> None:
    ds = _scanned(tmp_path / "ds", src_format=src_format)
    recipe = _recipe(_convert(src_format, store="source", **params))
    before = tree_snapshot(ds.base_dir)

    plan = _planned(ds, recipe)

    (message,) = _messages(plan, "convert", "params.store")
    assert "merge" in message
    assert 'store: "table"' in message
    assert "'g:s1'" in message
    assert "'g:s2'" in message
    assert tree_snapshot(ds.base_dir) == before
    assert conversion_count(read_raw_file(ds, "s1")) == 0
    with pytest.raises(RecipeRefused):
        _ = plan_pipeline(ds, recipe)


def test_a_merge_of_files_that_name_no_sequence_is_refused_when_asked(
    tmp_path: Path,
) -> None:
    ds = _listed(tmp_path / "ds", "s1")

    plan = _planned(
        ds, _recipe(_convert(LISTED, store="source", merge_per_sequence=True))
    )

    (message,) = _messages(plan, "convert", "params.store")
    assert "merge" in message


def test_a_merge_that_asks_for_stored_tables_replaces_a_source_row(
    tmp_path: Path,
) -> None:
    ds = _scanned(tmp_path / "ds", ("s1",))
    assert convert_as_source(ds).ok
    _ = write_read_file(read_raw_file(ds, "s1"), value=9.0)
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format=COMPANION,
        group_from_path=lambda _path: "g",
    )
    recipe = _recipe(_convert(store="table", merge_per_sequence=True))

    assert not _refusals(_planned(ds, recipe))


def test_a_merge_of_stored_tables_is_no_problem(tmp_path: Path) -> None:
    ds = _scanned(tmp_path / "ds")
    recipe = _recipe(_convert(merge_per_sequence=True))

    assert not _planned(ds, recipe).problems
    assert ds.convert_all_tracks(merge_per_sequence=True).ok
    assert not _planned(ds, recipe).problems


def test_a_scope_that_selects_no_entry_refuses_nothing(tmp_path: Path) -> None:
    ds = _scanned(tmp_path / "ds")
    recipe = _recipe(_convert(store="source", merge_per_sequence=True))

    plan = _planned(ds, recipe, Scope(sequences=["absent"]))

    assert not _refusals(plan)


@pytest.mark.parametrize("state", ["stale", "current", "stored", "absent"])
def test_an_unset_storage_refuses_a_merge_only_over_a_stale_source_row(
    tmp_path: Path, state: str
) -> None:
    ds = _scanned(tmp_path / "ds", ("s1",))
    if state == "stored":
        assert ds.convert_all_tracks().ok
    elif state != "absent":
        assert convert_as_source(ds).ok
    if state in ("stale", "stored"):
        _ = write_read_file(read_raw_file(ds, "s1"), value=9.0)
        _ = ds.index_tracks_raw(
            [ds.base_dir / "raw"],
            patterns=["*.rt"],
            src_format=COMPANION,
            group_from_path=lambda _path: "g",
        )
    recipe = _recipe(_convert(merge_per_sequence=True))

    plan = _planned(ds, recipe)

    messages = _messages(plan, "convert", "params.store")
    assert len(messages) == (1 if state == "stale" else 0)
    if messages:
        assert "'g:s1'" in messages[0]
        assert 'store: "table"' in messages[0]


# --- a raw file of several sequences ----------------------------------------------


def _listed(
    root: Path, *sequences: str, src_format: str = LISTED, named: bool = False
) -> Dataset:
    """One raw file ``s1.rt`` that lists *sequences*, scanned."""
    ds = make_dataset(root.resolve())
    _ = write_read_file(read_raw_file(ds, "s1"), sequences=sequences)
    _scan_listed(ds, src_format=src_format, named=named)
    return ds


def _scan_listed(
    ds: Dataset, *, src_format: str = LISTED, named: bool = False, group: str = "g"
) -> None:
    _ = ds.index_tracks_raw(
        [ds.base_dir / "raw"],
        patterns=["*.rt"],
        src_format=src_format,
        group_from_path=lambda _path: group,
        multi_sequences_per_file=not named,
    )


def test_an_unconverted_file_of_several_sequences_is_not_read_by_the_plan(
    tmp_path: Path,
) -> None:
    ds = _listed(tmp_path / "ds", "s1", "s2")
    recipe = _recipe(_convert(LISTED, store="source"))

    plan = _planned(ds, recipe)

    assert not plan.problems
    assert listing_count(read_raw_file(ds, "s1")) == 0


def test_the_stored_rows_of_a_file_of_several_sequences_refuse_no_table(
    tmp_path: Path,
) -> None:
    ds = _listed(tmp_path / "ds", "s1", "s2")
    assert ds.convert_all_tracks().ok
    recipe = _recipe(_convert(LISTED, store="source"))

    plan = _planned(ds, recipe)

    (message,) = _messages(plan, "convert", "params.store")
    assert "several sequences" in message
    assert str(read_raw_file(ds, "s1")) in message
    assert "s1'" in message and "s2'" in message
    assert not _refusals(_planned(ds, _recipe(_convert(LISTED))))
    assert not _refusals(_planned(ds, recipe, Scope(sequences=["absent"])))


def test_raw_rows_that_name_one_file_with_two_sequences_refuse_no_table(
    tmp_path: Path,
) -> None:
    ds = _listed(tmp_path / "ds", "s1", "s2", named=True)
    index = ds.get_root("tracks_raw") / "index.csv"
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    pd.concat([rows, rows.assign(sequence="s2")]).to_csv(index, index=False)

    plan = _planned(ds, _recipe(_convert(LISTED, store="source")))

    (message,) = _messages(plan, "convert", "params.store")
    assert "several sequences" in message


@pytest.mark.parametrize("named", [True, False], ids=["named", "unnamed"])
def test_a_renamed_entry_refuses_nothing(tmp_path: Path, named: bool) -> None:
    """The old row of a renamed entry stays beside the new one of the same file."""
    ds = _listed(tmp_path / "ds", "s1", named=named)
    assert ds.convert_all_tracks().ok
    if named:
        _ = ds.write_tracks_raw_index(
            [TracksRawIndexScope(ds.base_dir / "raw", "g", "t1", LISTED)],
            patterns=["*.rt"],
        )
    else:
        # The same bytes under another group policy of the scan.
        _scan_listed(ds, group="h")
    assert ds.convert_all_tracks().ok
    recipe = _recipe(_convert(LISTED, store="source"))

    assert not _refusals(_planned(ds, recipe))
    assert convert_as_source(ds).ok


def test_a_file_that_held_two_sequences_and_holds_one_is_accepted(
    tmp_path: Path,
) -> None:
    ds = _listed(tmp_path / "ds", "s1", "s2")
    assert ds.convert_all_tracks().ok
    _ = write_read_file(read_raw_file(ds, "s1"), sequences=("s1",), value=5.0)
    _scan_listed(ds)
    recipe = _recipe(_convert(LISTED, store="source"))

    assert not _refusals(_planned(ds, recipe))
    assert convert_as_source(ds).ok


# --- a step that opens the stored table file --------------------------------------


def test_a_refusal_over_stored_tables_does_not_say_that_none_is_kept(
    tmp_path: Path,
) -> None:
    ds = _scanned(tmp_path / "ds")
    assert ds.convert_all_tracks().ok
    recipe = _recipe(_convert(store="source"), _resample({"step": "convert"}))

    plan = _planned(ds, recipe)

    (message,) = _messages(plan, "resample", "params.source_tracks_run_id")
    assert message == (
        "step 'resample' opens the stored tracks table of entries 'g:s1', 'g:s2', "
        "and step 'convert' asks for store: \"source\", which does not make sure "
        "that a table is stored. Set store: \"table\" on step 'convert'. Tables "
        "that are already stored and current are kept."
    )


def test_a_step_that_opens_the_tables_of_source_rows_is_a_problem(
    tmp_path: Path,
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", SEQUENCES)
    variant = _variant(ds)
    as_source_rows(ds, [("g", "s1")])
    recipe = _recipe(_resample(variant))
    before = tree_snapshot(ds.base_dir)

    plan = _planned(ds, recipe)

    (message,) = _messages(plan, "resample", "params.source_tracks_run_id")
    assert [found.message for found in plan.problems] == [message]
    assert plan.step("resample").run_id
    assert "resample" in message
    assert "'g:s1'" in message
    assert "'g:s2'" not in message
    assert "--store table" in message
    assert tree_snapshot(ds.base_dir) == before
    assert not _refusals(_planned(ds, recipe, Scope(sequences=["s2"])))
    with pytest.raises(RecipeRefused):
        _ = plan_pipeline(ds, recipe)


def test_a_complete_resampling_over_source_rows_keeps_its_id_and_is_a_problem(
    tmp_path: Path,
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", SEQUENCES)
    recipe = _recipe(_resample(_variant(ds)))
    _ = _ran(ds, recipe)
    run_id = plan_pipeline(ds, recipe).step("resample").run_id
    as_source_rows(ds, [("g", "s1")])

    plan = _planned(ds, recipe)

    assert plan.step("resample").run_id == run_id
    (message,) = _messages(plan, "resample", "params.source_tracks_run_id")
    assert [found.message for found in plan.problems] == [message]
    assert "'g:s1'" in message


def test_an_arena_assignment_over_source_rows_is_a_problem(tmp_path: Path) -> None:
    ds = converted_read_dataset(tmp_path / "ds", SEQUENCES)
    variant = _variant(ds)
    as_source_rows(ds)
    recipe = _recipe(
        {
            "id": "arenas",
            "type": "op",
            "kind": "assign-arenas",
            "params": {"source_tracks_run_id": variant},
        }
    )

    (message,) = _messages(
        _planned(ds, recipe), "arenas", "params.source_tracks_run_id"
    )

    assert "'g:s1'" in message and "'g:s2'" in message
    assert "--store table" in message


def _identities_recipe() -> Recipe:
    references: list[JsonValue] = [
        {"identity": name, "entry": {"group": "", "sequence": "s1"}, "id": position}
        for position, name in enumerate(("a", "b"))
    ]
    return _recipe(
        {
            "id": "identities",
            "type": "op",
            "kind": "assign-identities",
            "params": {
                "source_tracks_run_id": ASSIGN_SOURCE,
                "references": references,
            },
        }
    )


@pytest.mark.parametrize("ran", [True, False], ids=["complete", "not run"])
def test_identities_over_source_rows_are_a_problem(tmp_path: Path, ran: bool) -> None:
    ds = make_dataset(tmp_path / "ds")
    seed_standard(ds)
    recipe = _identities_recipe()
    if ran:
        step = recipe.step("identities")
        assert step.type == "op"
        _ = run_op(ds, "assign-identities", step.params)
    mark_as_source(ds, [("", "s2")])

    plan = _planned(ds, recipe)

    (message,) = _messages(plan, "identities", "params.source_tracks_run_id")
    assert "s2" in message
    assert "--store table" in message


def test_identities_read_the_entries_of_their_references(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    seed_standard(ds)
    mark_as_source(ds, [("", "s1")])

    plan = _planned(ds, _identities_recipe(), Scope(sequences=["s2"]))

    (message,) = _messages(plan, "identities", "params.source_tracks_run_id")
    assert "s1" in message


@pytest.mark.parametrize("state", ["fresh", "stored"])
def test_a_step_reading_a_conversion_without_tables_is_refused_whatever_the_rows_say(
    tmp_path: Path, state: str
) -> None:
    ds = _scanned(tmp_path / "ds")
    if state == "stored":
        assert ds.convert_all_tracks().ok
    recipe = _recipe(_convert(store="source"), _resample({"step": "convert"}))

    plan = _planned(ds, recipe)

    (message,) = _messages(plan, "resample", "params.source_tracks_run_id")
    assert 'store: "table"' in message
    assert "'convert'" in message
    assert "'g:s1'" in message
    assert not _messages(plan, "convert", "params.store")


def test_a_step_after_a_conversion_that_stores_the_tables_is_no_problem(
    tmp_path: Path,
) -> None:
    ds = _scanned(tmp_path / "ds")
    assert convert_as_source(ds).ok
    recipe = _recipe(_convert(store="table"), _resample({"step": "convert"}))

    plan = plan_pipeline(ds, recipe)

    assert not plan.problems


def test_a_step_that_reads_stored_rows_is_no_problem(tmp_path: Path) -> None:
    ds = converted_read_dataset(tmp_path / "ds", SEQUENCES)

    plan = plan_pipeline(ds, _recipe(_resample(_variant(ds))))

    assert not plan.problems


def test_a_running_step_refuses_a_source_row_before_it_computes(
    tmp_path: Path,
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", SEQUENCES)
    variant = _variant(ds)
    recipe = _recipe(_resample(variant))
    as_source_rows(ds)

    with pytest.raises(RecipeRefused, match="--store table"):
        _ = run_pipeline(ds, recipe)

    assert [path.name for path in ds.get_root("tracks").iterdir()] != []
    assert set(read_tracks_index(ds)["run_id"]) == {variant}


# --- labels placed on the tracks' clock -------------------------------------------


def _labels_dataset(root: Path, marked: tuple[str, str]) -> tuple[Dataset, str]:
    """Two entries with tracks, one of them labeled, *marked* a ``source`` row."""
    ds = converted_read_dataset(root / "ds", ("obs__ant", "other"), group="")
    variant = _variant(ds)
    as_source_rows(ds, [marked])
    index_boris_labels(ds, root / "uploads")
    return ds, variant


def _labels(params: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return {
        "id": "labels",
        "type": "op",
        "kind": "convert-labels",
        "params": {
            "kind": "behavior",
            "source_format": "boris_pandas_pickle",
            **params,
        },
    }


def _two_formats(root: Path) -> Dataset:
    """Entry ``other`` of one format and ``obs__ant`` of a merging one, converted,
    with a raw label file of ``obs__ant``."""
    ds = make_dataset(root.resolve() / "ds")
    for sequence, src_format in (
        ("other", COMPANION),
        ("obs__ant", _MergingConverter.src_format),
    ):
        folder = ds.base_dir / sequence
        _ = write_read_file(folder / f"{sequence}.rt")
        _ = ds.index_tracks_raw(
            [folder],
            patterns=["*.rt"],
            src_format=src_format,
            group_from_path=lambda _path: "",
        )
    assert ds.convert_all_tracks(merge_per_sequence=False).ok
    index_boris_labels(ds, root / "uploads")
    return ds


@pytest.mark.parametrize("second", ["source", "table"])
def test_every_conversion_that_a_step_may_read_is_judged(
    tmp_path: Path, second: str
) -> None:
    ds = _two_formats(tmp_path)
    recipe = _recipe(
        {**_convert(store="source"), "id": "first"},
        {
            **_convert(
                _MergingConverter.src_format, store=second, merge_per_sequence=False
            ),
            "id": "second",
        },
        _labels({}),
    )
    plan = _planned(ds, recipe)

    messages = _messages(plan, "labels", "params.tracks_run_id")
    if second == "table":
        assert not messages
        return
    (message,) = messages
    assert "step 'second'" in message and "'obs__ant'" in message
    assert "'other'" not in message


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "unset"])
def test_labels_placed_on_a_source_entry_are_a_problem(
    tmp_path: Path, pinned: bool
) -> None:
    ds, variant = _labels_dataset(tmp_path, ("", "obs__ant"))
    params: dict[str, JsonValue] = {"tracks_run_id": variant} if pinned else {}

    plan = _planned(ds, _recipe(_labels(params)))

    (message,) = _messages(plan, "labels", "params.tracks_run_id")
    assert "obs__ant" in message
    assert "--store table" in message


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "unset"])
def test_labels_placed_beside_a_source_row_are_no_problem(
    tmp_path: Path, pinned: bool
) -> None:
    ds, variant = _labels_dataset(tmp_path, ("", "other"))
    params: dict[str, JsonValue] = {"tracks_run_id": variant} if pinned else {}

    assert not _refusals(_planned(ds, _recipe(_labels(params))))


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs a file that refuses to be read",
)
def test_an_unreadable_label_file_does_not_hide_the_judgment_of_the_others(
    tmp_path: Path,
) -> None:
    ds, variant = _labels_dataset(tmp_path, ("", "obs__ant"))
    uploads = tmp_path / "uploads"
    locked = uploads / "locked.pkl"
    _ = shutil.copy(uploads / "boris.pkl", locked)
    ds.index_labels_raw([uploads], patterns=["*.pkl"], src_format="boris_pandas_pickle")

    locked.chmod(0)
    try:
        plan = _planned(ds, _recipe(_labels({"tracks_run_id": variant})))
    finally:
        locked.chmod(0o644)

    (message,) = _messages(plan, "labels", "params.tracks_run_id")
    assert "obs__ant" in message


def test_a_label_file_whose_reader_raises_its_own_error_does_not_end_the_plan(
    tmp_path: Path,
) -> None:
    ds, variant = _labels_dataset(tmp_path, ("", "obs__ant"))
    (tmp_path / "uploads" / "cut.sqlite").write_bytes(b"not a database" * 100)
    ds.index_labels_raw(
        [tmp_path / "uploads"], patterns=["*.sqlite"], src_format="lmt_sqlite"
    )
    step = _labels(
        {
            "kind": "lmt_events",
            "source_format": "lmt_sqlite",
            "tracks_run_id": variant,
        }
    )

    assert not _refusals(_planned(ds, _recipe(step)))


def test_labels_after_a_conversion_without_tables_are_a_problem(
    tmp_path: Path,
) -> None:
    ds, _ = _labels_dataset(tmp_path, ("", "other"))
    recipe = _recipe(_convert(store="source"), _labels({}))

    (message,) = _messages(_planned(ds, recipe), "labels", "params.tracks_run_id")

    assert 'store: "table"' in message


# --- a linked source row ----------------------------------------------------------


def _speed() -> dict[str, JsonValue]:
    return {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "params": {"step_size": 1},
    }


def test_a_step_reading_a_linked_source_row_is_a_problem(tmp_path: Path) -> None:
    library = converted_read_dataset(tmp_path / "library", SEQUENCES)
    stored_library = converted_read_dataset(tmp_path / "stored library", SEQUENCES)
    stored = copy_of(stored_library, tmp_path / "stored copy")
    as_source_rows(library, [("g", "s1")])
    copy = copy_of(library, tmp_path / "copy")

    plan = _planned(copy, _recipe(_speed()))

    (message,) = _messages(plan, "speed", "inputs")
    assert "linked dataset" in message
    assert "'g:s1'" in message and "'g:s2'" not in message
    assert not _refusals(_planned(stored, _recipe(_speed())))
    assert not _refusals(_planned(library, _recipe(_speed())))
    after = _after_convert(_speed())
    assert not _refusals(_planned(copy, _recipe(_convert(store="table"), after)))
    (beside,) = _messages(
        _planned(copy, _recipe(_convert(store="table"), _speed())), "speed", "inputs"
    )
    assert '"after"' in beside
    unasked = _planned(copy, _recipe(_convert(), after))
    assert _messages(unasked, "speed", "inputs")


def test_a_linked_source_row_of_one_view_is_a_problem_of_the_views(
    tmp_path: Path,
) -> None:
    library, views = two_source_cameras(tmp_path / "library", source="b")
    copy = copy_of(library, tmp_path / "copy")

    with registered_views_steps():
        plan = _planned(copy, views_recipe(views))
        own = _planned(library, views_recipe(views))

    (message,) = _messages(plan, "lined", "params.views")
    assert "linked dataset" in message
    assert not _refusals(own)


def test_a_step_that_converts_at_the_read_refuses_only_a_linked_source_row(
    tmp_path: Path,
) -> None:
    library = converted_read_dataset(tmp_path / "library", SEQUENCES)
    as_source_rows(library, [("g", "s1")])
    copy = copy_of(library, tmp_path / "copy")
    (variant,) = set(tracks_rows(library)["run_id"])
    frames: dict[str, JsonValue] = {
        "id": "frames",
        "type": "op",
        "kind": "select-frames",
        "params": {"source_tracks_run_id": str(variant), "n_frames": 2},
    }

    (message,) = _messages(
        _planned(copy, _recipe(frames)), "frames", "params.source_tracks_run_id"
    )

    assert "linked dataset" in message
    assert not _refusals(_planned(library, _recipe(frames)))


def test_a_step_reading_an_abandoned_source_row_names_the_command_that_drops_it(
    tmp_path: Path,
) -> None:
    ds = _listed(tmp_path / "ds", "s1")
    assert convert_as_source(ds).ok
    _ = write_read_file(read_raw_file(ds, "s1"), sequences=("t1",), value=5.0)
    _scan_listed(ds)
    assert convert_as_source(ds).ok

    plan = _planned(ds, _recipe(_resample(_variant(ds))))

    (message,) = _messages(plan, "resample", "params.source_tracks_run_id")
    assert "drop_entries" in message
    assert "no longer holds" in message


# --- a step that is done, or that reads other entries -------------------------------


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "unset"])
def test_a_labels_step_that_is_done_reads_no_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pinned: bool
) -> None:
    monkeypatch.setenv("MOSAIC_TRUST_PICKLED_FILES", "1")
    ds, variant = _labels_dataset(tmp_path, ("", "other"))
    params: dict[str, JsonValue] = {"tracks_run_id": variant} if pinned else {}
    recipe = _recipe(_labels(params))
    assert _ran(ds, recipe) == {"labels": "ran"}
    as_source_rows(ds, [("", "obs__ant")])

    assert _ran(ds, recipe) == {"labels": "cached"}
    asked = _recipe(_convert(store="source"), _labels({}))
    assert _messages(_planned(ds, asked), "labels", "params.tracks_run_id")


def _write_bouts(directory: Path, subject: str) -> None:
    directory.mkdir()
    pd.DataFrame(
        {
            "Observation id": ["obs"],
            "Subject": [subject],
            "Behavior": ["approach"],
            "Behavior type": ["STATE"],
            "Start (s)": [0.2],
            "Stop (s)": [0.5],
            "FPS": [10.0],
        }
    ).to_pickle(directory / f"{subject}.pkl")


def test_a_partly_done_labels_step_reads_only_the_entries_without_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSAIC_TRUST_PICKLED_FILES", "1")
    ds = converted_read_dataset(tmp_path / "ds", ("obs__ant", "obs__bee"), group="")
    recipe = _recipe(_labels({}))

    def scan(subject: str) -> None:
        _write_bouts(tmp_path / subject, subject)
        ds.index_labels_raw(
            [tmp_path / subject],
            patterns=["*.pkl"],
            src_format="boris_pandas_pickle",
        )

    scan("ant")
    assert _ran(ds, recipe) == {"labels": "ran"}
    scan("bee")
    as_source_rows(ds, [("", "obs__ant")])

    assert _ran(ds, recipe) == {"labels": "ran"}


def _no_problems(*_args: object, **_kwargs: object) -> list[Problem]:
    return []


def _scan_bouts(ds: Dataset, directory: Path) -> None:
    ds.index_labels_raw(
        [directory], patterns=["*.pkl"], src_format="boris_pandas_pickle"
    )


@pytest.mark.parametrize(
    ("change", "pinned"),
    [
        ("edited", True),
        ("edited", False),
        ("renamed", False),
        ("output missing", False),
    ],
)
def test_a_labels_step_that_converts_a_held_entry_again_is_judged_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: str, pinned: bool
) -> None:
    monkeypatch.setenv("MOSAIC_TRUST_PICKLED_FILES", "1")
    ds = converted_read_dataset(tmp_path / "ds", ("obs__ant", "obs__bee"), group="")
    params: dict[str, JsonValue] = {}
    if pinned:
        params["tracks_run_id"] = _variant(ds)
    recipe = _recipe(_labels(params))
    ant = tmp_path / "ant"
    _write_bouts(ant, "ant")
    _scan_bouts(ds, ant)
    assert _ran(ds, recipe) == {"labels": "ran"}
    if change == "edited":
        bouts = pd.read_pickle(ant / "ant.pkl")
        bouts.assign(**{"Start (s)": [0.3]}).to_pickle(ant / "ant.pkl")
        _scan_bouts(ds, ant)
    elif change == "renamed":
        _ = (ant / "ant.pkl").rename(ant / "renamed.pkl")
        _scan_bouts(ds, ant)
    else:
        (output,) = ds.get_root("labels").rglob("obs__ant.npz")
        output.unlink()
        _write_bouts(tmp_path / "bee", "bee")
        _scan_bouts(ds, tmp_path / "bee")
    as_source_rows(ds, [("", "obs__ant")])

    (message,) = _messages(_planned(ds, recipe), "labels", "params.tracks_run_id")

    assert "'obs__ant'" in message and "obs__bee" not in message
    monkeypatch.setattr(plan_module, "source_table_problems", _no_problems)
    with pytest.raises(TracksPlacementRefused):
        _ = run_pipeline(ds, recipe)


def test_a_labels_step_converts_again_what_only_a_linked_dataset_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSAIC_TRUST_PICKLED_FILES", "1")
    library = converted_read_dataset(
        tmp_path / "library", ("obs__ant", "obs__bee"), group=""
    )
    recipe = _recipe(_labels({}))
    _write_bouts(tmp_path / "ant", "ant")
    _scan_bouts(library, tmp_path / "ant")
    assert _ran(library, recipe) == {"labels": "ran"}
    copy = copy_of(library, tmp_path / "copy")
    _scan_bouts(copy, tmp_path / "ant")
    _write_bouts(tmp_path / "bee", "bee")
    _scan_bouts(copy, tmp_path / "bee")
    as_source_rows(library, [("", "obs__ant")])

    (message,) = _messages(_planned(copy, recipe), "labels", "params.tracks_run_id")

    assert "'obs__ant'" in message
    monkeypatch.setattr(plan_module, "source_table_problems", _no_problems)
    with pytest.raises(TracksPlacementRefused):
        _ = run_pipeline(copy, recipe)


@pytest.mark.parametrize("source", ["literal", "reference"])
def test_a_conversion_without_tables_refuses_no_step_that_reads_other_entries(
    tmp_path: Path, source: str
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", SEQUENCES)
    named: dict[str, JsonValue] = {
        "literal": _variant(ds),
        "reference": {"step": "convert"},
    }
    recipe = _recipe(_convert(store="source"), _resample(named[source]))
    apart = {
        "convert": Scope(sequences=["s1"]),
        "resample": Scope(sequences=["s2"]),
    }

    assert _ran(ds, recipe, step_scopes=apart)["resample"] == "ran"
    narrowed = _planned(ds, recipe, step_scopes={"convert": apart["convert"]})
    (message,) = _messages(narrowed, "resample", "params.source_tracks_run_id")
    assert "'g:s1'" in message and "'g:s2'" not in message


def test_a_raw_file_that_names_no_sequence_keeps_the_refusal_of_every_reader(
    tmp_path: Path,
) -> None:
    ds = _listed(tmp_path / "ds", "s1", "s2")
    assert ds.convert_all_tracks().ok
    recipe = _recipe(_convert(LISTED, store="source"), _resample({"step": "convert"}))

    plan = _planned(ds, recipe, step_scopes={"resample": Scope(sequences=["s2"])})

    (message,) = _messages(plan, "resample", "params.source_tracks_run_id")
    assert "the entries that step 'convert' converts" in message


def test_labels_read_none_of_the_entries_a_conversion_converts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOSAIC_TRUST_PICKLED_FILES", "1")
    ds, _ = _labels_dataset(tmp_path, ("", "other"))
    recipe = _recipe(_convert(store="source"), _labels({}))

    states = _ran(ds, recipe, step_scopes={"convert": Scope(sequences=["other"])})

    assert states["labels"] == "ran"


@pytest.mark.parametrize("done", ["s1", "s2"], ids=["done", "missing"])
def test_a_partly_done_feature_is_judged_by_what_it_still_computes(
    tmp_path: Path, done: str
) -> None:
    library = converted_read_dataset(tmp_path / "library", SEQUENCES)
    copy = copy_of(library, tmp_path / "copy")
    recipe = _recipe(_speed())
    _ = _ran(copy, recipe, step_scopes={"speed": Scope(sequences=["s1"])})
    as_source_rows(library, [("g", done)])

    plan = _planned(copy, recipe)

    if done == "s2":
        assert _messages(plan, "speed", "inputs")
    else:
        assert _ran(copy, recipe) == {"speed": "ran"}


def _continuous_copy(root: Path, sequences: tuple[str, ...]) -> tuple[Dataset, Dataset]:
    """A library of one continuous group and a dataset that links it."""
    library = converted_read_dataset(root / "library", sequences)
    library.set_continuous_groups(["g"])
    copy = copy_of(library, root / "copy")
    copy.set_continuous_groups(["g"])
    return library, copy


@pytest.mark.parametrize("overlap", [0, 2], ids=["alone", "overlap"])
def test_a_neighbor_that_a_step_still_reads_is_judged(
    tmp_path: Path, overlap: int
) -> None:
    library, copy = _continuous_copy(tmp_path, ("s1", "s2", "s3"))
    recipe = _recipe({**_speed(), "run": {"overlap_frames": overlap}})
    _ = _ran(copy, recipe, step_scopes={"speed": Scope(sequences=["s1"])})
    as_source_rows(library, [("g", "s1")])

    messages = _messages(_planned(copy, recipe), "speed", "inputs")

    if overlap:
        (message,) = messages
        assert "'g:s1'" in message
    else:
        assert not messages


@pytest.mark.parametrize("series", ["entry", "recording"])
def test_a_member_that_a_series_still_reads_is_judged(
    tmp_path: Path, series: str
) -> None:
    library, copy = _continuous_copy(tmp_path, ("s1", "s2", "s3"))
    step: dict[str, JsonValue] = {
        "id": "wide",
        "type": "feature",
        "feature": WidthReader.name,
        "params": {"series": series, "width": 2},
    }
    with registered_features(WidthReader):
        recipe = _recipe(step)
        _ = _ran(copy, recipe, step_scopes={"wide": Scope(sequences=["s1"])})
        as_source_rows(library, [("g", "s1")])

        messages = _messages(_planned(copy, recipe), "wide", "inputs")

    assert bool(messages) == (series == "recording")


# --- which conversions promise a stored table ---------------------------------------


def test_only_a_conversion_above_a_step_promises_it_stored_tables(
    tmp_path: Path,
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", ("s1",))
    variant = _variant(ds)
    as_source_rows(ds)
    convert = _convert(store="table")
    after = _after_convert(_resample(variant))
    referenced = _resample({"step": "convert"})

    beside = _planned(ds, _recipe(_resample(variant), convert))

    (message,) = _messages(beside, "resample", "params.source_tracks_run_id")
    assert "name it in \"after\" of step 'resample'" in message
    assert not _refusals(_planned(ds, _recipe(convert, after)))
    assert not _refusals(_planned(ds, _recipe(convert, referenced)))


# --- the cost of the check ----------------------------------------------------------


def test_the_check_reads_no_index_again_where_every_table_is_stored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", SEQUENCES)
    counts = count_index_reads_by_path(monkeypatch, ds)
    held: list[pd.DataFrame] = []
    handed: list[pd.DataFrame] = []
    reads_inside: list[int] = []
    tracks_index = PlanReads.tracks_index
    check = plan_module.source_table_problems

    def kept(reads: PlanReads) -> pd.DataFrame:
        held.append(tracks_index(reads))
        return held[-1]

    def counted(
        dataset: Dataset,
        recipe: Recipe,
        planned: Mapping[str, PlannedStep],
        *,
        index: pd.DataFrame,
        targets: Mapping[str, frozenset[Entry]],
        exempt: Collection[str],
    ) -> list[Problem]:
        handed.append(index)
        before = counts["tracks/index.csv"]
        found = check(
            dataset, recipe, planned, index=index, targets=targets, exempt=exempt
        )
        reads_inside.append(counts["tracks/index.csv"] - before)
        return found

    monkeypatch.setattr(PlanReads, "tracks_index", kept)
    monkeypatch.setattr(plan_module, "source_table_problems", counted)

    _ = plan_pipeline(ds, _recipe(_speed()))

    assert reads_inside == [0]
    assert handed[0] is held[0]
