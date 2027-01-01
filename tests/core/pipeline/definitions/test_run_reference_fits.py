"""A fit of a definition that reads the tables of a run that its params name."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset, LinkUnreachableError
from mosaic.core.pipeline.definitions.define import define_feature
from mosaic.core.pipeline.definitions.scope import definition_scope
from mosaic.core.pipeline.fit_scope import (
    FIT_SCOPE_NAME,
    FitScope,
    LinkedFitDrifted,
    read_fit_scope,
)
from mosaic.core.pipeline.graph import Recipe, plan_pipeline, run_pipeline
from mosaic.core.pipeline.graph.resolve import build_feature
from mosaic.core.pipeline.index import (
    FitDrift,
    feature_index,
    feature_index_path,
    feature_run_root,
    fit_drift,
)
from mosaic.core.pipeline.inventory.params import read_linked_run_params
from mosaic.core.pipeline.markers import MARKER_PREFIX
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.types import Feature, Result
from mosaic.core.pipeline.verify import verify_plan
from mosaic.core.scope import Scope
from tests.helpers import (
    BOUT_TOTAL_NAME,
    BOUT_TOTAL_SOURCE,
    IN_BOUT_NAME,
    IN_BOUT_SOURCE,
    PINNED_BOUT_TOTAL_SOURCE,
    SCOPE_FREE_BOUT_TOTAL_SOURCE,
    UNDECLARED_BOUT_TOTAL_SOURCE,
    Bout,
    add_track_sequences,
    add_tracks_variant,
    copy_of,
    defined_dataset,
    empty_tracks_table,
    fits_noted,
    make_dataset,
    move_tracks,
    noting_loaded_entries,
    referring_unmoved,
    take_link_offline,
    tree_snapshot,
    write_events,
)

SLUG: Final = f"def:{BOUT_TOTAL_NAME}"
STORAGE: Final = f"def.{BOUT_TOTAL_NAME}__from__tracks"
VARIANT: Final = "convert-trex.0.2-1111111111"
VALUES: Final = {"s1": [Bout(0, 2, 5)], "s2": [Bout(0, 10, 12)]}
CHANGED: Final = {"s1": [Bout(0, 2, 9)], "s2": [Bout(0, 10, 12)]}
BOTH: Final = [("g", "s1"), ("g", "s2")]

KINDS: Final = {
    "scope-dependent": BOUT_TOTAL_SOURCE,
    "scope-free": SCOPE_FREE_BOUT_TOTAL_SOURCE,
    "pinned": PINNED_BOUT_TOTAL_SOURCE,
}


def _digests_handed(canary: Path) -> list[str]:
    return [line for line in canary.read_text().splitlines() if line != "fit"]


def _dataset(tmp_path: Path, source: str) -> Dataset:
    return defined_dataset(tmp_path, {BOUT_TOTAL_NAME: source})


def _variant_dataset(tmp_path: Path, source: str) -> Dataset:
    """The two sequences as a tracks variant, which a test can convert again."""
    ds = make_dataset(tmp_path / "dataset")
    add_tracks_variant(ds, VARIANT, "s1", "s2", std_format="mosaic_v1")
    _ = define_feature(ds, BOUT_TOTAL_NAME, source)
    return ds


def _naming(result: Result) -> dict[str, object]:
    return {"feature": result.feature, "run_id": result.run_id}


def _feature(ds: Dataset, **params: object) -> Feature:
    with definition_scope(ds, load=True):
        return build_feature(SLUG, None, params)


def _run(
    ds: Dataset, events: Result, sequences: list[tuple[str, str]] | None = None
) -> Result:
    scope = None if sequences is None else Scope(entries=sequences)
    feature = _feature(ds, bouts=_naming(events))
    return run_feature(ds, feature, scope=scope, track=False)


def _recipe(events: Result) -> Recipe:
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "steps": [
                {
                    "id": "d",
                    "type": "feature",
                    "feature": SLUG,
                    "inputs": ["tracks"],
                    "params": {"bouts": _naming(events)},
                }
            ],
        }
    )


def _root(ds: Dataset, result: Result) -> Path:
    return feature_run_root(ds, result.feature, str(result.run_id))


def _record(ds: Dataset, result: Result) -> FitScope:
    record = read_fit_scope(_root(ds, result), strict=True)
    assert record is not None
    return record


def _recorded_cells(ds: Dataset, result: Result) -> dict[str, str]:
    items = _record(ds, result).reference_inputs
    assert items is not None
    return {item.sequence: item.consumed_param_runs for item in items}


def _referred_cells(ds: Dataset, events: Result) -> dict[str, str]:
    """The cell that names each entry's row of *events*."""
    index = feature_index(feature_index_path(ds, events.feature)).read()
    rows = index[index["run_id"] == events.run_id]
    return {
        str(row["sequence"]): f"bouts={row['output_digest']}"
        for _, row in rows.iterrows()
    }


def _drift(ds: Dataset, result: Result) -> FitDrift:
    params = read_linked_run_params(ds, result.feature, str(result.run_id)).params
    drift = fit_drift(ds, result.feature, str(result.run_id), params)
    assert drift is not None
    return drift


def _totals(ds: Dataset, result: Result) -> set[int]:
    return {
        int(total)
        for path in _root(ds, result).glob("*.parquet")
        for total in pd.read_parquet(path)["total"]
    }


@pytest.mark.parametrize("source", KINDS.values(), ids=KINDS.keys())
def test_a_changed_referred_table_fits_the_run_again_under_its_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, canary: Path, source: str
) -> None:
    ds = _dataset(tmp_path, source)
    events = write_events(ds, VALUES)
    recipe = _recipe(events)
    _ = run_pipeline(ds, recipe)
    fitted = _run(ds, events)
    assert (fits_noted(canary), _totals(ds, fitted)) == (1, {5})
    loaded = noting_loaded_entries(monkeypatch)

    with referring_unmoved(ds, fitted):
        _ = write_events(ds, CHANGED)
        (step,) = plan_pipeline(ds, recipe).steps
        assert step.refit
        assert list(step.drift) == BOTH
        loaded.clear()

        again = _run(ds, events)

        assert (again.run_id, fits_noted(canary), _totals(ds, again)) == (
            fitted.run_id,
            2,
            {9},
        )
        assert sorted(loaded) == ["g__s1", "g__s2"]
        loaded.clear()
        _ = _run(ds, events)
        assert (fits_noted(canary), loaded) == (2, [])


@pytest.mark.parametrize("source", KINDS.values(), ids=KINDS.keys())
def test_a_referred_run_computed_again_to_the_same_values_fits_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, canary: Path, source: str
) -> None:
    ds = _dataset(tmp_path, source)
    events = write_events(ds, VALUES)
    fitted = _run(ds, events)
    loaded = noting_loaded_entries(monkeypatch)

    with referring_unmoved(ds, fitted):
        _ = write_events(ds, VALUES)
        assert not _drift(ds, fitted).drifted
        loaded.clear()
        _ = _run(ds, events)

    assert (fits_noted(canary), loaded) == (1, [])


@pytest.mark.parametrize("source", KINDS.values(), ids=KINDS.keys())
def test_a_fit_records_the_referred_row_of_each_of_its_entries(
    tmp_path: Path, canary: Path, source: str
) -> None:
    ds = _dataset(tmp_path, source)
    events = write_events(ds, VALUES)
    # A pinned fit reports both entries, whatever the invocation asks for.
    scope = [("g", "s1")] if source == PINNED_BOUT_TOTAL_SOURCE else None

    fitted = _run(ds, events, scope)

    assert _recorded_cells(ds, fitted) == _referred_cells(ds, events)
    stored = json.loads((_root(ds, fitted) / FIT_SCOPE_NAME).read_text())
    assert [sorted(item) for item in stored["reference_inputs"]] == [
        ["consumed_param_runs", "group", "sequence"]
    ] * 2
    inputs = [(item.group, item.sequence) for item in _record(ds, fitted).inputs or ()]
    assert inputs == ([] if source == SCOPE_FREE_BOUT_TOTAL_SOURCE else BOTH)


def test_a_scope_free_fit_without_a_reference_records_no_referred_row(
    tmp_path: Path, canary: Path
) -> None:
    ds = _dataset(tmp_path, SCOPE_FREE_BOUT_TOTAL_SOURCE)

    fitted = run_feature(ds, _feature(ds), track=False)

    record = _record(ds, fitted)
    assert (record.reference_inputs, record.inputs) == (None, ())
    stored = json.loads((_root(ds, fitted) / FIT_SCOPE_NAME).read_text())
    assert "reference_inputs" not in stored


@pytest.mark.parametrize(
    "source",
    [SCOPE_FREE_BOUT_TOTAL_SOURCE, UNDECLARED_BOUT_TOTAL_SOURCE],
    ids=["declared", "undeclared"],
)
def test_converted_tracks_and_a_lost_entry_fit_no_scope_free_run_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, canary: Path, source: str
) -> None:
    ds = _variant_dataset(tmp_path, source)
    events = write_events(ds, VALUES)
    fitted = _run(ds, events)
    loaded = noting_loaded_entries(monkeypatch)

    move_tracks(ds, VARIANT, ["s1"])
    assert not _drift(ds, fitted).drifted
    _ = _run(ds, events)
    assert (fits_noted(canary), loaded) == (1, ["s1"])

    assert ds.drop_entries(scope=Scope(entries=[("", "s1")])) > 0
    assert not _drift(ds, fitted).drifted
    _ = _run(ds, events)
    assert fits_noted(canary) == 1


def test_a_changed_referred_table_of_an_entry_that_left_the_inputs_is_moved(
    tmp_path: Path, canary: Path
) -> None:
    ds = _variant_dataset(tmp_path, SCOPE_FREE_BOUT_TOTAL_SOURCE)
    events = write_events(ds, VALUES)
    fitted = _run(ds, events)

    with referring_unmoved(ds, fitted):
        _ = write_events(ds, CHANGED)
        assert ds.drop_entries(scope=Scope(entries=[("", "s1")])) > 0
        drift = _drift(ds, fitted)
        assert (drift.moved, drift.dropped) == ((("", "s1"),), ())

        _ = _run(ds, events)

    assert fits_noted(canary) == 2
    assert list(_recorded_cells(ds, fitted)) == ["s2"]
    assert not _drift(ds, fitted).drifted


def test_an_entry_added_after_a_scope_free_fit_fits_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, canary: Path
) -> None:
    ds = _dataset(tmp_path, SCOPE_FREE_BOUT_TOTAL_SOURCE)
    events = write_events(ds, VALUES)
    fitted = _run(ds, events)
    add_track_sequences(ds, ("g", "s3"))
    _ = write_events(ds, {**VALUES, "s3": [Bout(0, 1, 2)]})
    loaded = noting_loaded_entries(monkeypatch)

    _ = _run(ds, events)

    assert (fits_noted(canary), loaded) == (1, ["g__s3"])
    assert list(_recorded_cells(ds, fitted)) == ["s1", "s2"]


def test_an_apply_of_the_fit_records_nothing_and_follows_its_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, canary: Path
) -> None:
    ds = _dataset(tmp_path, BOUT_TOTAL_SOURCE)
    events = write_events(ds, VALUES)
    other = write_events(ds, VALUES, table=1)
    fitted = _run(ds, events)
    model = {"feature": fitted.feature, "run_id": fitted.run_id}
    applying = _feature(ds, model=model, bouts=_naming(other))
    applied = run_feature(ds, applying, track=False)
    assert applied.run_id != fitted.run_id
    assert not (_root(ds, applied) / FIT_SCOPE_NAME).exists()
    loaded = noting_loaded_entries(monkeypatch)

    _ = write_events(ds, CHANGED)
    _ = _run(ds, events)
    loaded.clear()
    _ = run_feature(ds, _feature(ds, model=model, bouts=_naming(other)), track=False)

    assert sorted(loaded) == ["g__s1", "g__s2"]
    assert _totals(ds, applied) == {9}


def _claims(ds: Dataset) -> list[str]:
    return [
        path.name
        for path in (ds.get_root("features") / STORAGE).glob(f"*/{MARKER_PREFIX}*")
    ]


def _event_file(ds: Dataset, events: Result, sequence: str) -> Path:
    return _root(ds, events) / f"g__{sequence}.parquet"


def test_a_missing_referred_file_stops_a_fit_and_not_a_saved_one(
    tmp_path: Path, canary: Path
) -> None:
    ds = _dataset(tmp_path, BOUT_TOTAL_SOURCE)
    events = write_events(ds, VALUES)
    recipe = _recipe(events)
    table = _event_file(ds, events, "s1")
    content = table.read_bytes()
    table.unlink()

    with pytest.raises(FileNotFoundError, match=r"1 of 2 output file\(s\) are miss"):
        _ = _run(ds, events)

    assert fits_noted(canary) == 0
    assert not list(ds.get_root("features").rglob(FIT_SCOPE_NAME))
    assert _claims(ds) == []
    _ = table.write_bytes(content)
    _ = run_pipeline(ds, recipe)
    plan = plan_pipeline(ds, recipe)
    table.unlink()
    fitted = _run(ds, events)
    assert (fits_noted(canary), _totals(ds, fitted)) == (1, {5})
    (verdict,) = verify_plan(ds, plan).steps
    assert verdict.status == "error"
    assert "1 of 2 output file(s) are missing" in str(verdict.reason)


def test_a_refit_over_its_training_entries_needs_their_referred_files(
    tmp_path: Path, canary: Path
) -> None:
    ds = _dataset(tmp_path, PINNED_BOUT_TOTAL_SOURCE)
    events = write_events(ds, VALUES)
    fitted = _run(ds, events)
    before = (_root(ds, fitted) / FIT_SCOPE_NAME).read_bytes()
    _ = write_events(ds, {"s2": [Bout(0, 1, 9)]}, entries=[("g", "s2")])
    _event_file(ds, events, "s1").unlink()

    with pytest.raises(FileNotFoundError, match=r"1 of 2 output file\(s\) are miss"):
        _ = _run(ds, events, [("g", "s2")])

    assert fits_noted(canary) == 1
    assert (_root(ds, fitted) / FIT_SCOPE_NAME).read_bytes() == before


def _assert_nothing_fitted(ds: Dataset, canary: Path) -> None:
    """No fit ran, was handed a digest or saved anything, and no claim is left."""
    assert canary.read_text() == ""
    features = ds.get_root("features")
    assert not list(features.rglob(FIT_SCOPE_NAME))
    assert not list(features.rglob("total.pkl"))
    assert _claims(ds) == []


def test_a_first_fit_needs_the_referred_file_of_a_training_entry_outside_its_stream(
    tmp_path: Path, canary: Path
) -> None:
    ds = _dataset(tmp_path, PINNED_BOUT_TOTAL_SOURCE)
    events = write_events(ds, VALUES)
    _event_file(ds, events, "s1").unlink()

    with pytest.raises(FileNotFoundError, match=r"1 of 2 output file\(s\) are miss"):
        _ = _run(ds, events, [("g", "s2")])

    _assert_nothing_fitted(ds, canary)


def test_a_fit_needs_no_referred_file_of_an_entry_that_owes_no_row(
    tmp_path: Path, canary: Path
) -> None:
    ds = _variant_dataset(tmp_path, BOUT_TOTAL_SOURCE)
    events = write_events(ds, VALUES)
    empty_tracks_table(ds, VARIANT, ("", "s1"))
    (_root(ds, events) / "s1.parquet").unlink()

    fitted = _run(ds, events)

    assert (fits_noted(canary), _totals(ds, fitted)) == (1, {2})


def test_a_fit_is_handed_another_digest_after_a_referred_table_changed(
    tmp_path: Path, canary: Path
) -> None:
    ds = _dataset(tmp_path, SCOPE_FREE_BOUT_TOTAL_SOURCE)
    events = write_events(ds, VALUES)
    _ = _run(ds, events)

    _ = write_events(ds, CHANGED)
    _ = _run(ds, events)

    first, second = _digests_handed(canary)
    assert first != second


def test_an_undeclared_fit_follows_the_referred_table_and_not_the_tracks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, canary: Path
) -> None:
    ds = _variant_dataset(tmp_path, UNDECLARED_BOUT_TOTAL_SOURCE)
    events = write_events(ds, VALUES)
    recipe = _recipe(events)
    _ = run_pipeline(ds, recipe)
    fitted = _run(ds, events)
    assert list(_recorded_cells(ds, fitted)) == ["s1", "s2"]
    loaded = noting_loaded_entries(monkeypatch)

    with referring_unmoved(ds, fitted):
        _ = write_events(ds, {**VALUES, "s1": CHANGED["s1"]})
        (step,) = plan_pipeline(ds, recipe).steps
        assert step.refit
        assert list(step.drift) == [("", "s1"), ("", "s2")]
        loaded.clear()

        again = _run(ds, events)

        assert (again.run_id, fits_noted(canary), _totals(ds, again)) == (
            fitted.run_id,
            2,
            {9},
        )
        assert sorted(loaded) == ["s1", "s2"]
        loaded.clear()
        _ = _run(ds, events)
        assert (fits_noted(canary), loaded) == (2, [])

    move_tracks(ds, VARIANT, ["s1"])
    _ = _run(ds, events)
    assert (fits_noted(canary), loaded) == (2, ["s1"])


def test_a_definition_without_a_fit_records_no_fit(tmp_path: Path) -> None:
    ds = defined_dataset(tmp_path, {IN_BOUT_NAME: IN_BOUT_SOURCE})
    events = write_events(ds, VALUES)
    with definition_scope(ds, load=True):
        first = build_feature(f"def:{IN_BOUT_NAME}", None, {"bouts": _naming(events)})
    marked = run_feature(ds, first, track=False)
    _ = write_events(ds, CHANGED)
    with definition_scope(ds, load=True):
        again = build_feature(f"def:{IN_BOUT_NAME}", None, {"bouts": _naming(events)})

    _ = run_feature(ds, again, track=False)

    assert not (_root(ds, marked) / FIT_SCOPE_NAME).exists()


def test_a_fit_without_readable_params_compares_no_referred_row(
    tmp_path: Path, canary: Path
) -> None:
    ds = _dataset(tmp_path, BOUT_TOTAL_SOURCE)
    events = write_events(ds, VALUES)
    fitted = _run(ds, events)
    _ = write_events(ds, CHANGED)

    drift = fit_drift(ds, fitted.feature, str(fitted.run_id), None)

    assert drift is not None
    assert (drift.recorded, drift.moved) == (True, ())


# --- links ---------------------------------------------------------------------------


def _linked_fit(tmp_path: Path, source_text: str) -> tuple[Dataset, Result]:
    """A copy whose referred run has ``s1`` in a linked source and ``s2`` of its own."""
    source = make_dataset(tmp_path / "source", name="source")
    add_track_sequences(source, ("g", "s1"), ("g", "s2"))
    _ = write_events(source, VALUES, entries=[("g", "s1")])
    source.save()
    copy = copy_of(source, tmp_path / "copy", provides=("features",))
    add_track_sequences(copy, ("g", "s1"), ("g", "s2"))
    _ = define_feature(copy, BOUT_TOTAL_NAME, source_text)
    return copy, write_events(copy, VALUES, entries=[("g", "s2")])


def _bytes(ds: Dataset, result: Result) -> Mapping[str, bytes]:
    root = _root(ds, result)
    return {
        path.name: path.read_bytes()
        for path in root.iterdir()
        if path.suffix in {".parquet", ".pkl"} or path.name == FIT_SCOPE_NAME
    }


def test_an_offline_link_that_may_hold_a_row_fits_nothing_again(
    tmp_path: Path, canary: Path
) -> None:
    copy, events = _linked_fit(tmp_path, BOUT_TOTAL_SOURCE)
    fitted = _run(copy, events)
    before = _bytes(copy, fitted)
    offline = take_link_offline(copy)

    assert not _drift(offline, fitted).drifted
    with pytest.raises(LinkUnreachableError, match="without a row"):
        _ = _run(offline, events)

    assert (fits_noted(canary), _bytes(offline, fitted)) == (1, before)


def test_a_link_that_goes_away_after_a_drift_read_fits_nothing_again(
    tmp_path: Path, canary: Path
) -> None:
    copy, events = _linked_fit(tmp_path, BOUT_TOTAL_SOURCE)
    fitted = _run(copy, events)
    before = _bytes(copy, fitted)
    assert not _drift(copy, fitted).drifted
    (link,) = copy.manifest.links
    source = copy.resolve_link_path(link)

    _ = source.rename(source.with_name("source.away"))

    assert not _drift(copy, fitted).drifted
    with pytest.raises(LinkUnreachableError):
        _ = _run(copy, events)
    assert (fits_noted(canary), _bytes(copy, fitted)) == (1, before)


def test_a_recorded_entry_outside_the_manifest_is_not_read_as_absent_while_offline(
    tmp_path: Path, canary: Path
) -> None:
    copy, events = _linked_fit(tmp_path, SCOPE_FREE_BOUT_TOTAL_SOURCE)
    fitted = _run(copy, events)
    before = _bytes(copy, fitted)
    offline = take_link_offline(copy)

    _ = _run(offline, events, [("g", "s2")])

    assert (fits_noted(canary), _bytes(offline, fitted)) == (1, before)


def test_a_refit_over_training_entries_outside_the_manifest_is_refused_while_offline(
    tmp_path: Path, canary: Path
) -> None:
    copy, events = _linked_fit(tmp_path, PINNED_BOUT_TOTAL_SOURCE)
    fitted = _run(copy, events)
    before = _bytes(copy, fitted)
    offline = take_link_offline(copy)
    _ = write_events(offline, {"s2": [Bout(0, 1, 9)]}, entries=[("g", "s2")])
    assert _drift(offline, fitted).moved == (("g", "s2"),)

    with pytest.raises(LinkUnreachableError, match="g__s1"):
        _ = _run(offline, events, [("g", "s2")])

    assert (fits_noted(canary), _bytes(offline, fitted)) == (1, before)


def test_a_first_fit_over_a_training_entry_outside_its_stream_is_refused_while_offline(
    tmp_path: Path, canary: Path
) -> None:
    copy, events = _linked_fit(tmp_path, PINNED_BOUT_TOTAL_SOURCE)
    offline = take_link_offline(copy)

    with pytest.raises(LinkUnreachableError, match="g__s1"):
        _ = _run(offline, events, [("g", "s2")])

    _assert_nothing_fitted(offline, canary)


@pytest.mark.parametrize(
    ("source_text", "remedy", "absent"),
    [
        (UNDECLARED_BOUT_TOTAL_SOURCE, "fits = True", "--refit"),
        (SCOPE_FREE_BOUT_TOTAL_SOURCE, "run the step with --refit", "fits = True"),
    ],
    ids=["undeclared", "declared"],
)
def test_a_drifted_fit_of_a_linked_dataset_names_the_remedy_that_works(
    tmp_path: Path, canary: Path, source_text: str, remedy: str, absent: str
) -> None:
    source = make_dataset(tmp_path / "source", name="source")
    add_track_sequences(source, ("g", "s1"), ("g", "s2"))
    _ = define_feature(source, BOUT_TOTAL_NAME, source_text)
    events = write_events(source, VALUES)
    fitted = _run(source, events)
    source.save()
    copy = copy_of(source, tmp_path / "copy", provides=("features",))
    add_track_sequences(copy, ("g", "s1"), ("g", "s2"))
    _ = define_feature(copy, BOUT_TOTAL_NAME, source_text)
    assert write_events(copy, CHANGED).run_id == events.run_id
    before = tree_snapshot(source.base_dir)

    with pytest.raises(LinkedFitDrifted) as caught:
        _ = _run(copy, events)

    assert remedy in str(caught.value)
    assert absent not in str(caught.value)
    assert tree_snapshot(source.base_dir) == before
    if source_text == UNDECLARED_BOUT_TOTAL_SOURCE:
        _ = define_feature(copy, BOUT_TOTAL_NAME, SCOPE_FREE_BOUT_TOTAL_SOURCE)
        declared = _run(copy, events)
        assert declared.run_id != fitted.run_id
        assert _totals(copy, declared) == {9}


# --- a refit that a request asks for -----------------------------------------


@pytest.mark.parametrize("ran", [False, True], ids=["never-run", "run"])
def test_a_refit_of_a_definition_that_declares_no_fit_names_the_remedy(
    tmp_path: Path, canary: Path, ran: bool
) -> None:
    ds = _dataset(tmp_path, UNDECLARED_BOUT_TOTAL_SOURCE)
    recipe = _recipe(write_events(ds, VALUES))
    if ran:
        _ = run_pipeline(ds, recipe)

    (problem,) = plan_pipeline(ds, recipe, refit=["d"], refuse=False).problems

    assert (problem.step, problem.where) == ("d", "refit")
    assert problem.message == (
        f"{SLUG} declares neither fits = True nor scope_dependent = True, so it "
        "cannot be fitted again. If it fits, declare fits = True in the definition "
        "and define it again"
    )


def test_a_refit_of_a_definition_that_applies_a_model_says_that_it_applies_it(
    tmp_path: Path, canary: Path
) -> None:
    ds = _dataset(tmp_path, BOUT_TOTAL_SOURCE)
    events = write_events(ds, VALUES)
    fitted = _run(ds, events)
    recipe = _recipe(events).model_dump(mode="json", exclude_unset=True)
    recipe["steps"][0]["params"]["model"] = _naming(fitted)

    (problem,) = plan_pipeline(
        ds, Recipe.model_validate(recipe), refit=["d"], refuse=False
    ).problems

    assert problem.message == (
        f"{SLUG} fits nothing here, as a step given a model applies it, and cannot "
        "be fitted again"
    )
