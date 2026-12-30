"""``resample-tracks`` and ``assign-arenas`` require the tracks variant they read.

A variant with no row in scope is refused. Entries that the scope names and that
hold no table of the variant are reported.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core._scope_names import refuse_unknown_names
from mosaic.core.dataset import Dataset
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.graph import (
    Recipe,
    RecipeInvalid,
    check_recipe,
    execute_step,
    plan_pipeline,
    reject_unless_valid,
    submit_request,
)
from mosaic.core.pipeline.inventory.model import TracksVariantRef
from mosaic.core.pipeline.inventory.scan import inventory
from mosaic.core.pipeline.ops import OPS, run_op
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from mosaic.tracking.ops.chained_tracks import SourceVariantNotFound

from tests.helpers import (
    CHAINED_KINDS,
    ChainedKind,
    PlainFeature,
    add_tracks_table,
    assert_tree_unchanged,
    chain_dataset,
    chained_test_params,
    logged_events,
    make_dataset,
    mark_as_source,
    minimal_op_params,
    narrowed_params,
    track_table,
    tree_snapshot,
    write_media_index,
    write_unsourced_variant,
)

register_ops()

SOURCING_KINDS: tuple[ChainedKind, ...] = ("assign-arenas", "resample-tracks")
"""The chained ops that accept ``""`` as the source."""

ABSENT_VARIANT = "convert-testfmt.0.1-0000000000"

NO_ROW = [
    pytest.param(
        ABSENT_VARIANT,
        f"the tracks variant {ABSENT_VARIANT} has no row in this scope.",
        id="named",
    ),
    pytest.param(
        "", "this scope has no tracks table without a variant id.", id="unlabeled"
    ),
]

LEFT_OUT = [
    pytest.param(True, "hold no table of the tracks variant {source}", id="named"),
    pytest.param(False, "hold no tracks table without a variant id", id="unlabeled"),
]

OTHERS = tuple(f"seq_{letter}" for letter in "cdefghi")
"""Entries that hold tracks of another variant than the source of a run."""

MESSAGE = (
    "this op needs source_tracks_run_id, the tracks variant to read. "
    "'mosaic inventory -m dataset.yaml --kind tracks-variant' lists the variants, "
    'a recipe can name the step that writes one with {"step": "<id>"}, and "" '
    "names the tables without a variant id."
)

UNNAMED = [
    pytest.param({}, id="omitted"),
    pytest.param({"source_tracks_run_id": None}, id="null"),
]


def _errors(kind: str, payload: dict[str, object]) -> list[tuple[object, str]]:
    with pytest.raises(ValidationError) as refused:
        _ = OPS[kind].Params.model_validate(payload)
    return [(error["loc"], error["msg"]) for error in refused.value.errors()]


@pytest.mark.parametrize("source", UNNAMED)
@pytest.mark.parametrize("kind", CHAINED_KINDS)
def test_the_params_refuse_a_source_that_is_not_named(
    kind: ChainedKind, source: dict[str, object]
) -> None:
    errors = _errors(kind, {**chained_test_params(kind), **source})

    assert errors == [(("source_tracks_run_id",), MESSAGE)]


@pytest.mark.parametrize("source", UNNAMED)
def test_a_missing_rate_is_reported_beside_the_missing_source(
    source: dict[str, object],
) -> None:
    errors = _errors("resample-tracks", source)

    assert len(errors) == 2
    assert {loc for loc, _ in errors} == {("source_tracks_run_id",), ("target_fps",)}


@pytest.mark.parametrize("kind", CHAINED_KINDS)
def test_the_schema_requires_the_source(kind: ChainedKind) -> None:
    schema = OPS[kind].Params.model_json_schema()

    assert "source_tracks_run_id" in schema["required"]
    assert schema["properties"]["source_tracks_run_id"]["type"] == "string"


@pytest.mark.parametrize("kind", CHAINED_KINDS)
def test_a_model_narrowed_of_the_source_asks_for_none(kind: ChainedKind) -> None:
    narrowed = narrowed_params(OPS[kind].Params, {"source_tracks_run_id"})

    _ = narrowed.model_validate(chained_test_params(kind))


def test_assign_identities_still_refuses_the_empty_name() -> None:
    payload = {**minimal_op_params("assign-identities"), "source_tracks_run_id": ""}

    assert [loc for loc, _ in _errors("assign-identities", payload)] == [
        ("source_tracks_run_id",)
    ]


@pytest.mark.parametrize("source", UNNAMED)
@pytest.mark.parametrize("kind", CHAINED_KINDS)
def test_a_run_without_a_source_is_refused_and_writes_nothing(
    tmp_path: Path, kind: ChainedKind, source: dict[str, object]
) -> None:
    ds, _ = chain_dataset(tmp_path / "ds", labeled=True)
    before = tree_snapshot(tmp_path)

    with pytest.raises(ValidationError) as refused:
        _ = run_op(ds, kind, {**chained_test_params(kind), **source})

    assert MESSAGE in str(refused.value)
    assert_tree_unchanged(tmp_path, before)


@pytest.mark.parametrize("source", UNNAMED)
@pytest.mark.parametrize("kind", CHAINED_KINDS)
def test_a_command_without_a_source_is_refused_and_writes_nothing(
    tmp_path: Path, kind: ChainedKind, source: dict[str, object]
) -> None:
    ds, _ = chain_dataset(tmp_path / "ds", labeled=True)
    before = tree_snapshot(tmp_path)
    params = json.dumps({**chained_test_params(kind), **source})

    result = CliRunner().invoke(
        app,
        [
            "run",
            "--manifest",
            str(ds.manifest_path),
            "--kind",
            kind,
            "--params",
            params,
        ],
    )

    assert result.exit_code == 1
    assert MESSAGE in result.stderr
    assert_tree_unchanged(tmp_path, before)


def _recipe(kind: ChainedKind, source: dict[str, object]) -> Recipe:
    params = {**chained_test_params(kind), **source}
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "steps": [{"id": "chain", "type": "op", "kind": kind, "params": params}],
        }
    )


@pytest.mark.parametrize("source", UNNAMED)
@pytest.mark.parametrize("kind", CHAINED_KINDS)
def test_a_recipe_without_a_source_does_not_validate(
    kind: ChainedKind, source: dict[str, object]
) -> None:
    recipe = _recipe(kind, source)

    [problem] = check_recipe(recipe)

    assert (problem.step, problem.where) == ("chain", "params.source_tracks_run_id")
    assert MESSAGE in problem.message
    with pytest.raises(RecipeInvalid):
        reject_unless_valid(recipe)


def _unlabeled_beside_a_source_row(base: Path) -> Dataset:
    """A dataset whose entry has a labeled row without a table and an unlabeled one."""
    ds, labeled = chain_dataset(base, labeled=True)
    mark_as_source(ds, {("", "seq_a"), ("", "seq_b")})
    for sequence in ("seq_a", "seq_b"):
        table = track_table("", sequence, n_rows=10, n_ids=2)
        add_tracks_table(ds, "", table, std_format="mosaic_v1")
    assert set(read_tracks_index(ds)["run_id"]) == {labeled, ""}
    return ds


def _chained_rows_by_producer(ds: Dataset, kind: ChainedKind) -> list[int]:
    index = read_tracks_index(ds)
    return [int(rows) for rows in index[index["producer"] == kind]["n_rows"]]


@pytest.mark.parametrize("kind", CHAINED_KINDS)
def test_a_run_over_the_empty_name_reads_the_unlabeled_tables(
    tmp_path: Path, kind: ChainedKind
) -> None:
    ds = _unlabeled_beside_a_source_row(tmp_path / "ds")
    params = {**chained_test_params(kind), "source_tracks_run_id": ""}

    _ = run_op(ds, kind, params, track=False)

    produced = _chained_rows_by_producer(ds, kind)
    assert len(produced) == 2
    assert all(rows <= 20 for rows in produced)


@pytest.mark.parametrize("kind", CHAINED_KINDS)
def test_a_plan_over_the_empty_name_reads_the_unlabeled_tables(
    tmp_path: Path, kind: ChainedKind
) -> None:
    """``""`` names a variant, so the labeled rows without a table are not read."""
    ds = _unlabeled_beside_a_source_row(tmp_path / "ds")
    recipe = _recipe(kind, {"source_tracks_run_id": ""})

    plan = plan_pipeline(ds, recipe, refuse=False)

    assert plan.problems == ()
    submitted = submit_request(ds, recipe)
    assert execute_step(ds, submitted.request, "chain").state == "ran"
    assert len(_chained_rows_by_producer(ds, kind)) == 2


@pytest.mark.parametrize("labeled", [True, False], ids=["labeled", "unlabeled"])
@pytest.mark.parametrize("kind", CHAINED_KINDS)
def test_a_variant_made_without_a_source_stays_readable_beside_a_named_one(
    tmp_path: Path, kind: ChainedKind, labeled: bool
) -> None:
    ds, source = chain_dataset(tmp_path / "ds", labeled=labeled)
    old = write_unsourced_variant(ds, kind, source, chained_test_params(kind))

    _ = ds.run_feature(PlainFeature(), tracks_run_id=old)
    assert inventory(ds, kinds=["tracks-variant"]).record(TracksVariantRef(old))

    params = {**chained_test_params(kind), "source_tracks_run_id": source}
    _ = run_op(ds, kind, params, track=False)

    variants = set(read_tracks_index(ds)["run_id"])
    assert len(variants - {source, old}) == 1
    assert old in variants


@pytest.mark.parametrize(("source", "reason"), NO_ROW)
@pytest.mark.parametrize("kind", SOURCING_KINDS)
def test_a_source_without_a_row_in_scope_is_refused_and_writes_nothing(
    tmp_path: Path, kind: ChainedKind, source: str, reason: str
) -> None:
    ds, _ = chain_dataset(tmp_path / "ds", labeled=True)
    params = {**chained_test_params(kind), "source_tracks_run_id": source}
    tracks = ds.get_root("tracks")
    before = tree_snapshot(tracks)

    with pytest.raises(SourceVariantNotFound) as refused:
        _ = run_op(ds, kind, params, track=False)

    assert str(refused.value) == (
        f"{kind}: {reason} 'mosaic inventory -m dataset.yaml --kind tracks-variant' "
        "lists the variants of the dataset."
    )
    assert refused.value.error_kind == "not_found"
    assert_tree_unchanged(tracks, before)


def _partly_sourced(base: Path, *, labeled: bool) -> tuple[Dataset, str]:
    """A source over ``seq_a`` and ``seq_b``, and :data:`OTHERS` without it."""
    ds, source = chain_dataset(base, labeled=labeled)
    other = "convert-testfmt.0.1-1111111111"
    for sequence in OTHERS:
        table = track_table("", sequence, n_rows=10, n_ids=2)
        add_tracks_table(ds, other, table, std_format="mosaic_v1")
    return ds, source


def _unmatched(
    ds: Dataset, kind: ChainedKind, source: str, scope: Scope | None
) -> tuple[list[dict[str, object]], list[str]]:
    """Run *kind*, and return what it reports unmatched and the sequences it wrote."""
    params = {**chained_test_params(kind), "source_tracks_run_id": source}
    run_id = run_op(ds, kind, params, scope=scope, execution_id="left-out")
    index = read_tracks_index(ds)
    written = index[index["producer_run_id"] == run_id]
    events = logged_events(ds.base_dir, "left-out", "entries_unmatched")
    return events, sorted(str(sequence) for sequence in written["sequence"])


@pytest.mark.parametrize("by", ["entries", "sequences"])
@pytest.mark.parametrize(("labeled", "reason"), LEFT_OUT)
@pytest.mark.parametrize("kind", SOURCING_KINDS)
def test_named_entries_without_a_table_of_the_source_are_reported(
    tmp_path: Path, kind: ChainedKind, labeled: bool, reason: str, by: str
) -> None:
    ds, source = _partly_sourced(tmp_path / "ds", labeled=labeled)
    named = ("seq_a", *OTHERS)
    if by == "entries":
        scope = Scope(entries=[("", sequence) for sequence in named])
    else:
        write_media_index(ds, ["seq_a", "seq_b", *OTHERS])
        scope = Scope(sequences=list(named))

    events, written = _unmatched(ds, kind, source, scope)

    (event,) = events
    assert event["count"] == len(OTHERS)
    assert event["entries"] == [
        {"key": sequence, "inputs": []} for sequence in OTHERS[:5]
    ]
    assert event["message"] == (
        f"{kind}: some entries of this scope {reason.format(source=source)}. "
        "This run writes none for them."
    )
    assert written == ["seq_a"]


@pytest.mark.parametrize("kind", SOURCING_KINDS)
def test_a_recipe_step_without_a_scope_reports_the_entries_without_the_source(
    tmp_path: Path, kind: ChainedKind
) -> None:
    """The plan gives the step its entries, which the run then reports against."""
    ds, source = _partly_sourced(tmp_path / "ds", labeled=True)
    recipe = _recipe(kind, {"source_tracks_run_id": source})
    submitted = submit_request(ds, recipe)

    outcome = execute_step(ds, submitted.request, "chain", execution_id="left-out")

    assert outcome.state == "ran"
    (event,) = logged_events(ds.base_dir, "left-out", "entries_unmatched")
    assert event["count"] == len(OTHERS)
    assert event["entries"] == [
        {"key": sequence, "inputs": []} for sequence in OTHERS[:5]
    ]


@pytest.mark.parametrize(
    "scope",
    [
        pytest.param(Scope(entries=[("", "seq_a"), ("", "seq_b")]), id="all-held"),
        pytest.param(None, id="whole-dataset"),
    ],
)
@pytest.mark.parametrize("kind", SOURCING_KINDS)
def test_a_run_reports_nothing_when_no_named_entry_lacks_the_source(
    tmp_path: Path, kind: ChainedKind, scope: Scope | None
) -> None:
    ds, source = _partly_sourced(tmp_path / "ds", labeled=True)

    events, written = _unmatched(ds, kind, source, scope)

    assert events == []
    assert "seq_a" in written


def _link_media(ds: Dataset, base: Path, sequence: str) -> None:
    """Link a dataset that holds a video of *sequence* and no tracks."""
    other = make_dataset(base)
    write_media_index(other, [sequence])
    link = DatasetLink(id="videos", path=str(other.base_dir))
    _ = ds.add_link(link)


@pytest.mark.parametrize(
    ("sequence", "linked"),
    [
        pytest.param("nowhere", False, id="unknown"),
        pytest.param("seq_linked", True, id="linked-media"),
    ],
)
@pytest.mark.parametrize("kind", SOURCING_KINDS)
def test_a_named_entry_without_local_tracks_or_media_is_reported(
    tmp_path: Path, kind: ChainedKind, sequence: str, linked: bool
) -> None:
    ds, source = _partly_sourced(tmp_path / "ds", labeled=True)
    if linked:
        _link_media(ds, tmp_path / "videos", sequence)
    scope = Scope(entries=[("", "seq_a"), ("", sequence)])
    if linked:
        refuse_unknown_names(ds, scope)

    events, written = _unmatched(ds, kind, source, scope)

    (event,) = events
    assert event["count"] == 1
    assert event["entries"] == [{"key": sequence, "inputs": []}]
    assert written == ["seq_a"]
