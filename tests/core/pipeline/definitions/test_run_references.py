"""Which run a definition's reference may name, and the refusals where a run starts."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import pandas as pd
import pyarrow.parquet as pq
import pytest

from mosaic.behavior.feature_library.nearestneighbor import NearestNeighbor
from mosaic.core.dataset import Dataset, LinkUnreachableError
from mosaic.core.helpers import make_entry_key
from mosaic.core.manifest import DatasetLink
from mosaic.core.params import Params
from mosaic.core.pipeline.column_contract import ParamIs
from mosaic.core.pipeline.definitions.define import (
    define_feature,
    load_feature_definition,
)
from mosaic.core.pipeline.definitions.fit_run import refuse_unusable_reference_run
from mosaic.core.pipeline.definitions.loader import definition_run_references
from mosaic.core.pipeline.definitions.scope import definition_scope
from mosaic.core.pipeline.definitions.store import (
    DefinitionInvalid,
    DefinitionReferenceMissing,
    DefinitionReferenceMissingReason,
)
from mosaic.core.pipeline.graph import Recipe, plan_pipeline, run_pipeline
from mosaic.core.pipeline.graph.resolve import build_feature
from mosaic.core.pipeline.index_commit import ROWS_BATCH_VARIABLE, forget_pending
from mosaic.core.pipeline.index import (
    drifted_entries,
    feature_index,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.inventory import (
    DatasetInventory,
    FeatureRunRef,
    InventoryCache,
    inventory,
)
from mosaic.core.pipeline.inventory.params import RunParams, read_linked_run_params
from mosaic.core.pipeline.manifest import (
    reads_as_holding_no_entry,
    runs_without_rows,
)
from mosaic.core.pipeline.param_runs import RunReference
from mosaic.core.pipeline.pipeline import FeatureStep, Pipeline
from mosaic.core.pipeline.resolve import resolve_references
from mosaic.core.pipeline.run import (
    AllEntriesFailed,
    InputWritesNoColumns,
    run_feature,
)
from mosaic.core.pipeline.types import Feature, Result
from mosaic.core.scope import Scope
from mosaic.core.pipeline.verify import verify_plan
from tests.helpers import (
    APPLYING_NAME,
    APPLYING_SOURCE,
    APPLYING_STORAGE,
    BOUTS_NAME,
    BOUTS_SOURCE,
    BOUTS_STORAGE,
    GLOBAL_NAME,
    GLOBAL_SOURCE,
    IN_BOUT_NAME,
    NO_INPUT_BOUTS_SOURCE,
    NO_INPUT_FIT_NAME,
    NO_INPUT_FIT_SOURCE,
    OPTIONAL_IN_BOUT_SOURCE,
    IN_BOUT_SOURCE,
    IN_BOUT_STORAGE,
    Bout,
    EventTable,
    RunMode,
    add_track_sequences,
    add_tracks_variant,
    applying_instance,
    assert_ran_in_mode,
    child_environment,
    copy_of,
    defined_dataset,
    divided_recording,
    empty_tracks_table,
    execution_id,
    expect_entries,
    fit_over,
    imported_definitions,
    forget_imported_definitions,
    latest_events,
    make_dataset,
    noting_loaded_entries,
    referring_unmoved,
    replace_with_impostor,
    registered_features,
    run_modes,
    settled_bouts_dataset,
    take_link_offline,
    tree_snapshot,
    write_events,
)

SLUG: Final = f"def:{IN_BOUT_NAME}"
EVENTS: Final = "event-table__from__tracks"
"""The storage of the runs of ``EventTable``."""
VALUES: Final = {"s1": [Bout(0, 2, 5)], "s2": [Bout(0, 10, 12)]}
NO_RUN: Final = "0.1-0000000000"

ZONED_SOURCE: Final = IN_BOUT_SOURCE.replace(
    "        bouts: Annotated[",
    "        zones: Annotated[Result | None, Declared('The zones.')] = None\n"
    "        bouts: Annotated[",
    1,
)
"""``IN_BOUT_SOURCE`` with a second reference, declared before ``bouts``."""

FITTING_SOURCE: Final = (
    GLOBAL_SOURCE.replace(
        "from pathlib import Path\n",
        "from pathlib import Path\nfrom typing import Annotated\n",
        1,
    )
    .replace(
        "from mosaic.core.params import Params as ParamsBase\n",
        "from mosaic.core.params import Declared\n"
        "from mosaic.core.params import Params as ParamsBase\n"
        "from mosaic.core.pipeline.types import Result\n",
        1,
    )
    .replace(
        "    class Params(ParamsBase):\n        pass\n",
        "    class Params(ParamsBase):\n"
        "        bouts: Annotated[Result | None, Declared('The bouts.')] = None\n",
        1,
    )
)
"""``GLOBAL_SOURCE``, a fitting feature, with the reference ``bouts``."""

SILENT_SOURCE: Final = BOUTS_SOURCE.replace(
    "from mosaic.core.params import Params as ParamsBase\n",
    "from mosaic.core.params import Params as ParamsBase\n"
    "from mosaic.core.pipeline.column_contract import ParamIs\n",
    1,
).replace(
    "    consumed_roots = ()\n",
    '    consumed_roots = ()\n    empty_output_when = ParamIs("threshold", 1000.0)\n',
    1,
)
"""``BOUTS_SOURCE`` declaring that it writes no rows at the threshold 1000."""


class SilentEvents(EventTable):
    """An ``EventTable`` that declares that it writes no rows under ``table=1``."""

    name = "test-silent-events"
    empty_output_when = ParamIs("table", 1)


class _SourceParams(Params):
    source: Result | None = None


class SourceReader(EventTable):
    """A feature that is no definition, with a ``Result`` params field."""

    name = "test-source-reader"

    def __init__(self, source: Mapping[str, object]) -> None:
        super().__init__({})
        self.params = _SourceParams.from_overrides({"source": dict(source)})


def _dataset(tmp_path: Path, source: str = IN_BOUT_SOURCE) -> Dataset:
    return defined_dataset(tmp_path, {IN_BOUT_NAME: source})


def _in_bout(ds: Dataset, **params: object) -> Feature:
    with definition_scope(ds, load=True):
        return build_feature(SLUG, None, params)


def _naming(result: Result) -> dict[str, object]:
    return {"feature": result.feature, "run_id": result.run_id}


def _features(ds: Dataset) -> object:
    return tree_snapshot(ds.get_root("features"))


def _refused(
    call: Callable[[], object], reason: DefinitionReferenceMissingReason
) -> DefinitionReferenceMissing:
    with pytest.raises(DefinitionReferenceMissing) as caught:
        _ = call()
    assert caught.value.reason == reason
    assert caught.value.error_reason() == "definition_reference_missing"
    return caught.value


def _run_refused(
    ds: Dataset,
    reference: Mapping[str, object],
    reason: DefinitionReferenceMissingReason,
) -> DefinitionReferenceMissing:
    """Refuse a run of ``in-bout`` naming *reference*, leaving the features alone."""
    feature = _in_bout(ds, bouts=dict(reference))
    before = _features(ds)
    refused = _refused(lambda: run_feature(ds, feature, track=False), reason)
    assert _features(ds) == before
    return refused


def _pipeline(ds: Dataset, reference: Mapping[str, object]) -> Pipeline:
    with definition_scope(ds, load=True):
        declared = load_feature_definition(ds, SLUG)
    return Pipeline().add(FeatureStep("d", declared, params={"bouts": dict(reference)}))


# --- the fields that name a run ------------------------------------------------------


def test_the_set_references_of_a_definition_come_in_the_order_of_its_class(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, ZONED_SOURCE)
    both = _in_bout(ds, bouts={"feature": "b"}, zones={"feature": "", "run_id": NO_RUN})

    assert list(definition_run_references(both)) == ["zones", "bouts"]
    assert list(definition_run_references(_in_bout(ds, bouts={"feature": "b"}))) == [
        "bouts"
    ]
    assert definition_run_references(_in_bout(ds)) == {}


def test_a_model_and_a_built_in_have_no_run_reference(tmp_path: Path) -> None:
    ds = defined_dataset(tmp_path, {APPLYING_NAME: APPLYING_SOURCE})
    run_id = fit_over(ds, f"def:{APPLYING_NAME}", ("g", "s1"))
    applying = applying_instance(ds, {"feature": APPLYING_STORAGE, "run_id": run_id})

    assert definition_run_references(applying) == {}
    assert definition_run_references(SourceReader({"feature": "b"})) == {}


# --- a definition that takes no inputs ------------------------------------------------


NO_INPUT_REFUSAL: Final = (
    f"def:{IN_BOUT_NAME}'s 'bouts' names a run, and this step has no inputs, so a "
    "change to that run would go unnoticed. Give the step an input, such as the "
    "referred run where the definition accepts it, or leave 'bouts' unset"
)


def _optional_in_bout(ds: Dataset, inputs: list[str], **params: object) -> Feature:
    with definition_scope(ds, load=True):
        return build_feature(SLUG, inputs, params)


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "unpinned"])
def test_a_reference_is_refused_where_a_run_of_no_inputs_starts(
    tmp_path: Path, pinned: bool
) -> None:
    ds = _dataset(tmp_path, OPTIONAL_IN_BOUT_SOURCE)
    events = write_events(ds, VALUES)
    reference = _naming(events) if pinned else {"feature": EVENTS}
    feature = _optional_in_bout(ds, [], bouts=reference)
    before = _features(ds)

    for start in (
        lambda: run_feature(ds, feature, track=False),
        lambda: resolve_references(ds, feature),
    ):
        with pytest.raises(DefinitionInvalid) as caught:
            _ = start()
        (finding,) = caught.value.findings
        assert (finding.check, finding.field) == ("params_reference", "bouts")
        # The definition is valid, and the step is what lacks an input.
        assert str(caught.value) == finding.message == NO_INPUT_REFUSAL
    assert caught.value.error_reason() == "definition_invalid"
    assert _features(ds) == before


def test_no_inputs_and_an_unset_reference_are_accepted(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, OPTIONAL_IN_BOUT_SOURCE)

    result = run_feature(ds, _optional_in_bout(ds, []), track=False)

    assert result.run_id is not None


def test_a_reference_beside_an_optional_input_is_accepted(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, OPTIONAL_IN_BOUT_SOURCE)
    events = write_events(ds, VALUES)

    feature = _optional_in_bout(ds, ["tracks"], bouts=_naming(events))
    result = run_feature(ds, feature, track=False)

    assert not result.failed_entries


# --- a run whose one row is the run's own ---------------------------------------------


def _global_only_run(ds: Dataset) -> Result:
    with definition_scope(ds, load=True):
        bouts = build_feature(f"def:{BOUTS_NAME}", [], None)
    result = run_feature(ds, bouts, track=False)
    rows = pd.read_csv(feature_index_path(ds, result.feature), keep_default_na=False)
    assert list(rows["sequence"]) == ["__global__"]
    return result


def test_a_run_with_a_global_row_alone_has_no_output(tmp_path: Path) -> None:
    ds = defined_dataset(
        tmp_path,
        {BOUTS_NAME: NO_INPUT_BOUTS_SOURCE, IN_BOUT_NAME: IN_BOUT_SOURCE},
    )
    run = _global_only_run(ds)

    refused = _run_refused(ds, _naming(run), "no_output")
    assert "wrote no output" in str(refused)

    unpinned = _run_refused(ds, {"feature": run.feature}, "unpinned")
    assert unpinned.candidates == ()


def test_a_fit_with_a_global_row_alone_can_still_be_applied(tmp_path: Path) -> None:
    ds = defined_dataset(tmp_path, {NO_INPUT_FIT_NAME: NO_INPUT_FIT_SOURCE})
    slug = f"def:{NO_INPUT_FIT_NAME}"
    with definition_scope(ds, load=True):
        fit = run_feature(ds, build_feature(slug, [], None), track=False)
    rows = pd.read_csv(feature_index_path(ds, fit.feature), keep_default_na=False)
    assert list(rows["sequence"]) == ["__global__"]

    with definition_scope(ds, load=True):
        applying = build_feature(slug, [], {"model": _naming(fit)})
    applied = run_feature(ds, applying, track=False)

    assert applied.run_id not in (None, fit.run_id)


# --- an unpinned reference -----------------------------------------------------------


@pytest.mark.parametrize("call", ["run_feature", "status", "run"])
def test_an_unpinned_reference_is_refused_with_the_runs_it_could_name(
    tmp_path: Path, call: str
) -> None:
    ds = _dataset(tmp_path)
    runs = sorted(str(write_events(ds, VALUES, table=table).run_id) for table in (0, 1))
    reference = {"feature": EVENTS}
    feature = _in_bout(ds, bouts=reference)
    pipeline = _pipeline(ds, reference)
    calls: dict[str, Callable[[], object]] = {
        "run_feature": lambda: run_feature(ds, feature, track=False),
        "status": lambda: pipeline.status(ds),
        "run": lambda: pipeline.run(ds),
    }
    before = _features(ds)

    refused = _refused(calls[call], "unpinned")

    assert refused.error_detail() == {
        "name": IN_BOUT_NAME,
        "field": "bouts",
        "feature": EVENTS,
        "run_id": None,
        "reason": "unpinned",
        "candidates": runs,
    }
    assert all(run_id in str(refused) for run_id in runs)
    assert _features(ds) == before


def test_the_first_unpinned_reference_is_the_one_refused(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, ZONED_SOURCE)
    events = write_events(ds, VALUES)
    feature = _in_bout(ds, zones=_naming(events), bouts={"feature": EVENTS})

    refused = _refused(lambda: resolve_references(ds, feature), "unpinned")

    assert refused.field == "bouts"


@pytest.mark.parametrize("feature_name", ["", "never-run__from__tracks"])
def test_an_unpinned_reference_without_runs_has_no_candidates(
    tmp_path: Path, feature_name: str
) -> None:
    ds = _dataset(tmp_path)
    _ = write_events(ds, VALUES)

    refused = _run_refused(ds, {"feature": feature_name}, "unpinned")

    assert refused.candidates == ()


# --- a run that is not there or has no output ----------------------------------------


@pytest.mark.parametrize("feature_name", [EVENTS, "nearest-neighbor", ""])
def test_a_run_id_without_a_run_is_missing(tmp_path: Path, feature_name: str) -> None:
    ds = _dataset(tmp_path)
    _ = write_events(ds, VALUES)

    refused = _run_refused(ds, {"feature": feature_name, "run_id": NO_RUN}, "missing")

    assert refused.error_detail() == {
        "name": IN_BOUT_NAME,
        "field": "bouts",
        "feature": feature_name,
        "run_id": NO_RUN,
        "reason": "missing",
    }


def test_a_run_whose_every_entry_failed_has_no_output(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, EventTable({}), track=False)
    (run_root,) = [
        path for path in (ds.get_root("features") / EVENTS).iterdir() if path.is_dir()
    ]
    reference = {"feature": EVENTS, "run_id": run_root.name}

    _ = _run_refused(ds, reference, "no_output")
    with runs_without_rows([(EVENTS, run_root.name)]):
        assert reads_as_holding_no_entry(ds, EVENTS, run_root.name)
        _ = _run_refused(ds, reference, "no_output")
    assert _run_refused(ds, {"feature": EVENTS}, "unpinned").candidates == ()


def test_a_run_that_settled_with_no_rows_can_be_named(tmp_path: Path) -> None:
    ds, events = settled_bouts_dataset(tmp_path)
    index = feature_index(feature_index_path(ds, events.feature)).read()
    assert index[index["run_id"] == events.run_id].empty
    unpinned = _in_bout(ds, bouts={"feature": BOUTS_STORAGE})

    refuse_unusable_reference_run(ds, events, name=IN_BOUT_NAME, field="bouts")
    refused = _refused(lambda: resolve_references(ds, unpinned), "unpinned")

    assert events.feature == BOUTS_STORAGE
    assert refused.candidates == (events.run_id,)


def test_a_run_of_empty_tables_is_read(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, {"s1": [], "s2": []})

    marked = run_feature(ds, _in_bout(ds, bouts=_naming(events)), track=False)

    assert not marked.failed_entries


def test_a_run_of_empty_tables_of_a_definition_is_read(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = define_feature(ds, BOUTS_NAME, SILENT_SOURCE)
    with definition_scope(ds, load=True):
        silent = build_feature(f"def:{BOUTS_NAME}", None, {"threshold": 1000.0})
    events = run_feature(ds, silent, track=False)

    marked = run_feature(ds, _in_bout(ds, bouts=_naming(events)), track=False)

    assert not marked.failed_entries


def test_a_built_in_that_writes_no_rows_is_refused(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    with registered_features(SilentEvents):
        silent = run_feature(
            ds, SilentEvents({"s1": [], "s2": []}, table=1), track=False
        )

        with pytest.raises(InputWritesNoColumns):
            _ = run_feature(ds, _in_bout(ds, bouts=_naming(silent)), track=False)


# --- verify ---------------------------------------------------------------------------


def test_verify_refuses_a_plan_whose_referred_run_was_removed(tmp_path: Path) -> None:
    ds = defined_dataset(tmp_path, {GLOBAL_NAME: FITTING_SOURCE})
    events = write_events(ds, VALUES)
    recipe = Recipe.model_validate(
        {
            "schema_version": 1,
            "steps": [
                {
                    "id": "d",
                    "type": "feature",
                    "feature": f"def:{GLOBAL_NAME}",
                    "inputs": ["tracks"],
                    "params": {"bouts": _naming(events)},
                }
            ],
        }
    )
    _ = run_pipeline(ds, recipe)
    plan = plan_pipeline(ds, recipe)
    index_path = feature_index_path(ds, EVENTS)
    rows = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    rows[rows["run_id"] != events.run_id].to_csv(index_path, index=False)
    shutil.rmtree(index_path.parent / str(events.run_id))
    before = tree_snapshot(ds.base_dir)

    report = verify_plan(ds, plan)

    (verdict,) = report.steps
    assert (verdict.status, verdict.role) == ("error", "fit"), verdict.reason
    assert "which does not exist" in str(verdict.reason)
    assert tree_snapshot(ds.base_dir) == before


# --- identity ------------------------------------------------------------------------


def test_another_referred_run_names_another_run(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    first, second = (write_events(ds, VALUES, table=table) for table in (0, 1))

    def marked(bouts: object) -> str:
        result = run_feature(ds, _in_bout(ds, bouts=bouts), track=False)
        assert result.feature == IN_BOUT_STORAGE
        return str(result.run_id)

    assert marked(_naming(first)) != marked(_naming(second))
    assert marked(first) == marked(_naming(first))


def test_an_unpinned_result_of_another_feature_takes_the_newest_run(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _, newest = (write_events(ds, VALUES, table=table) for table in (0, 1))

    (resolution,) = resolve_references(ds, SourceReader({"feature": EVENTS}))

    assert (resolution.where, resolution.run_id) == ("params.source", newest.run_id)


# --- the tables a definition is handed ------------------------------------------------


def _marked(ds: Dataset, result: Result, sequence: str) -> pd.DataFrame:
    """The output of *result*, a run of ``in-bout``, for the entry *sequence*."""
    run_root = feature_run_root(ds, result.feature, str(result.run_id))
    return pd.read_parquet(run_root / f"g__{sequence}.parquet")


def _frames_marked(table: pd.DataFrame, animal: int = 0) -> list[int]:
    rows = table[table["in_bout"] & (table["id"] == animal)]
    return sorted(int(frame) for frame in rows["frame"])


def _event_file(ds: Dataset, events: Result, sequence: str) -> Path:
    run_root = feature_run_root(ds, events.feature, str(events.run_id))
    return run_root / f"g__{sequence}.parquet"


def _indexed_sequences(ds: Dataset, result: Result) -> list[str]:
    index = feature_index(feature_index_path(ds, result.feature)).read()
    rows = index[index["run_id"] == result.run_id]
    return sorted(str(sequence) for sequence in rows["sequence"])


def test_the_frames_of_each_animals_bout_are_marked_without_the_stop_frame(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"), n_ids=2)
    events = write_events(
        ds,
        {
            "s1": [Bout(0, 2, 5), Bout(1, 7, 9)],
            "s2": [Bout(0, 10, 12), Bout(1, 3, 4)],
        },
    )

    marked = run_feature(ds, _in_bout(ds, bouts=_naming(events)), track=False)

    first, second = _marked(ds, marked, "s1"), _marked(ds, marked, "s2")
    assert _frames_marked(first, 0) == [2, 3, 4]
    assert _frames_marked(first, 1) == [7, 8]
    assert _frames_marked(second, 0) == [10, 11]
    assert _frames_marked(second, 1) == [3]


def test_an_unset_reference_gives_no_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _dataset(tmp_path)

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, _in_bout(ds), track=False)

    assert f"{IN_BOUT_NAME} needs the params field bouts" in capsys.readouterr().err


def test_an_entry_without_a_referred_row_has_no_path(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES, entries=[("g", "s1")])

    marked = run_feature(ds, _in_bout(ds, bouts=_naming(events)), track=False)

    assert not marked.failed_entries
    assert _frames_marked(_marked(ds, marked, "s1")) == [2, 3, 4]
    assert _frames_marked(_marked(ds, marked, "s2")) == []


def test_a_referred_run_that_settled_with_no_rows_gives_an_empty_map(
    tmp_path: Path,
) -> None:
    ds, events = settled_bouts_dataset(tmp_path)
    variant = "convert-trex.0.2-2222222222"
    add_tracks_variant(ds, variant, "s1", "s2", std_format="mosaic_v1")

    marked = run_feature(
        ds,
        _in_bout(ds, bouts=_naming(events)),
        tracks_run_id=variant,
        track=False,
    )

    assert not marked.failed_entries
    for sequence in ("s1", "s2"):
        run_root = feature_run_root(ds, marked.feature, str(marked.run_id))
        table = pd.read_parquet(run_root / f"{sequence}.parquet")
        assert len(table) and not table["in_bout"].any()


def test_a_referred_nearest_neighbor_run_arrives_as_a_table(tmp_path: Path) -> None:
    counting = IN_BOUT_SOURCE.replace(
        "        for bout in pd.read_parquet(path).itertuples():",
        '        out["referred_rows"] = len(pd.read_parquet(path))\n'
        "        for bout in ():",
        1,
    )
    ds = _dataset(tmp_path, counting)
    add_track_sequences(ds, ("g", "s1"), ("g", "s2"), n_ids=2)
    neighbors = run_feature(ds, NearestNeighbor(), track=False)

    marked = run_feature(ds, _in_bout(ds, bouts=_naming(neighbors)), track=False)

    referred = pd.read_parquet(_event_file(ds, neighbors, "s1"))
    assert list(_marked(ds, marked, "s1")["referred_rows"].unique()) == [len(referred)]


# --- a referred file that is gone -----------------------------------------------------


@pytest.mark.parametrize("mode", run_modes(2), ids=lambda mode: mode.name)
def test_an_entry_without_its_referred_file_fails_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: RunMode
) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES)
    gone = _event_file(ds, events, "s1")
    gone.unlink()
    feature = _in_bout(ds, bouts=_naming(events))
    loaded = noting_loaded_entries(monkeypatch)

    marked = run_feature(ds, feature, **mode.run_kwargs())

    assert_ran_in_mode(ds, mode)
    assert marked.failed_entries == ("g__s1",)
    (event,) = latest_events(ds, "entry_error")
    error = str(event["error"])
    assert "FileNotFoundError" in error
    assert str(gone) in error and "'bouts'" in error and str(events.run_id) in error
    assert _indexed_sequences(ds, marked) == ["s2"]
    assert _frames_marked(_marked(ds, marked, "s2")) == [10, 11]
    assert loaded == ["g__s2"]


def test_a_restored_referred_file_computes_its_entry_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES)
    gone = _event_file(ds, events, "s1")
    content = gone.read_bytes()
    gone.unlink()
    feature = _in_bout(ds, bouts=_naming(events))
    _ = run_feature(ds, feature, track=False)

    with pytest.raises(AllEntriesFailed):
        _ = run_feature(ds, feature, scope=Scope(entries=[("g", "s1")]), track=False)
    _ = gone.write_bytes(content)
    loaded = noting_loaded_entries(monkeypatch)
    marked = run_feature(ds, feature, track=False)

    assert loaded == ["g__s1"]
    assert not marked.failed_entries
    assert _indexed_sequences(ds, marked) == ["s1", "s2"]


def test_every_referred_file_gone_stops_the_run(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES)
    for sequence in ("s1", "s2"):
        _event_file(ds, events, sequence).unlink()
    feature = _in_bout(ds, bouts=_naming(events))
    before = _features(ds)

    with pytest.raises(FileNotFoundError, match="all 2 of 2 output file"):
        _ = run_feature(ds, feature, track=False)

    assert _features(ds) == before


def test_a_referred_row_without_a_path_fails_its_entry(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES)
    index_path = feature_index_path(ds, EVENTS)
    rows = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    rows.loc[rows["sequence"] == "s1", "abs_path"] = ""
    rows.to_csv(index_path, index=False)

    marked = run_feature(ds, _in_bout(ds, bouts=_naming(events)))

    assert marked.failed_entries == ("g__s1",)
    (event,) = latest_events(ds, "entry_error")
    assert str(_event_file(ds, events, "s1")) in str(event["error"])


def _emptied_entry(
    tmp_path: Path, sources: Mapping[str, str]
) -> tuple[Dataset, Result]:
    """A referred run over two entries, then ``s1`` without tracks rows or file."""
    ds = make_dataset(tmp_path / "dataset")
    variant = "convert-trex.0.2-1111111111"
    add_tracks_variant(ds, variant, "s1", "s2", std_format="mosaic_v1")
    for name, source in sources.items():
        _ = define_feature(ds, name, source)
    events = write_events(ds, VALUES)
    empty_tracks_table(ds, variant, ("", "s1"))
    run_root = feature_run_root(ds, events.feature, str(events.run_id))
    (run_root / "s1.parquet").unlink()
    return ds, events


def test_an_entry_that_owes_no_row_needs_no_referred_file(tmp_path: Path) -> None:
    ds, events = _emptied_entry(tmp_path, {IN_BOUT_NAME: IN_BOUT_SOURCE})

    marked = run_feature(ds, _in_bout(ds, bouts=_naming(events)), track=False)

    assert not marked.failed_entries


def _fitting_recipe(events: Result) -> Recipe:
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "steps": [
                {
                    "id": "d",
                    "type": "feature",
                    "feature": f"def:{GLOBAL_NAME}",
                    "inputs": ["tracks"],
                    "params": {"bouts": _naming(events)},
                }
            ],
        }
    )


def test_verify_needs_no_referred_file_of_an_entry_that_owes_no_row(
    tmp_path: Path,
) -> None:
    ds, events = _emptied_entry(tmp_path, {GLOBAL_NAME: FITTING_SOURCE})
    recipe = _fitting_recipe(events)
    _ = run_pipeline(ds, recipe)

    (verdict,) = verify_plan(ds, plan_pipeline(ds, recipe)).steps

    assert verdict.status == "ok", verdict.reason


def test_verify_refuses_a_fit_whose_referred_file_is_gone(tmp_path: Path) -> None:
    ds = defined_dataset(tmp_path, {GLOBAL_NAME: FITTING_SOURCE})
    events = write_events(ds, VALUES)
    recipe = _fitting_recipe(events)
    _ = run_pipeline(ds, recipe)
    plan = plan_pipeline(ds, recipe)
    _event_file(ds, events, "s1").unlink()
    before = tree_snapshot(ds.base_dir)

    (verdict,) = verify_plan(ds, plan).steps

    assert verdict.status == "error"
    assert "1 of 2 output file(s) are missing" in str(verdict.reason)
    assert tree_snapshot(ds.base_dir) == before


class _BuiltInReader(SourceReader):
    name = "test-built-in-reader"

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[["frame", "id", "group", "sequence"]].copy()


def test_a_built_in_prints_a_missing_referred_file_and_computes_the_entry(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES)
    _event_file(ds, events, "s1").unlink()

    result = run_feature(ds, _BuiltInReader(_naming(events)), track=False)

    assert not result.failed_entries
    assert "1 of 2 output(s) missing; skipping." in capsys.readouterr().err


# --- a row that an offline link may hold ----------------------------------------------

NEVER_NAME: Final = "never-bout"
NEVER_SOURCE: Final = IN_BOUT_SOURCE.replace(
    f'name = "{IN_BOUT_NAME}"', f'name = "{NEVER_NAME}"', 1
)


def _linked_copy(
    tmp_path: Path, *, source_entries: list[tuple[str, str]]
) -> tuple[Dataset, Result]:
    """A copy that links a source providing features, with its own tracks.

    The referred run has *source_entries* in the source and ``s2`` in the copy.
    """
    source = make_dataset(tmp_path / "source", name="source")
    add_track_sequences(source, ("g", "s1"), ("g", "s2"))
    if source_entries:
        _ = write_events(source, VALUES, entries=source_entries)
    source.save()
    copy = copy_of(source, tmp_path / "copy", provides=("features",))
    add_track_sequences(copy, ("g", "s1"), ("g", "s2"))
    for name, text in (
        (IN_BOUT_NAME, IN_BOUT_SOURCE),
        (NEVER_NAME, NEVER_SOURCE),
        (GLOBAL_NAME, FITTING_SOURCE),
    ):
        _ = define_feature(copy, name, text)
    return copy, write_events(copy, VALUES, entries=[("g", "s2")])


def test_an_offline_link_that_may_hold_a_row_refuses_the_run(tmp_path: Path) -> None:
    copy, events = _linked_copy(tmp_path, source_entries=[("g", "s1")])
    feature = _in_bout(copy, bouts=_naming(events))
    marked = run_feature(copy, feature, track=False)
    assert _frames_marked(_marked(copy, marked, "s1")) == [2, 3, 4]
    recipe = _fitting_recipe(events)
    _ = run_pipeline(copy, recipe)
    plan = plan_pipeline(copy, recipe)
    offline = take_link_offline(copy)
    with definition_scope(offline, load=True):
        never = build_feature(f"def:{NEVER_NAME}", None, {"bouts": _naming(events)})
    before = _feature_bytes(offline)
    refusals: list[str] = []

    for overwrite in (False, True):
        with pytest.raises(LinkUnreachableError) as caught:
            _ = run_feature(
                offline,
                _in_bout(offline, bouts=_naming(events)),
                overwrite=overwrite,
                track=False,
            )
        refusals.append(str(caught.value))
    with pytest.raises(LinkUnreachableError):
        _ = run_feature(offline, never, track=False)
    (verdict,) = verify_plan(offline, plan).steps

    for message in refusals:
        assert "'bouts'" in message and str(events.run_id) in message
        assert "g__s1" in message
        assert "would treat it as an entry without a row" in message
    assert verdict.status == "error"
    assert "would treat it as an entry without a row" in str(verdict.reason)
    assert _feature_bytes(offline) == before
    assert not (
        offline.get_root("features") / f"def.{NEVER_NAME}__from__tracks"
    ).exists()


def _feature_bytes(ds: Dataset) -> dict[str, bytes]:
    root = ds.get_root("features")
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def test_an_entry_no_dataset_has_a_row_of_is_computed_while_the_links_open(
    tmp_path: Path,
) -> None:
    copy, events = _linked_copy(tmp_path, source_entries=[])

    marked = run_feature(copy, _in_bout(copy, bouts=_naming(events)), track=False)

    assert not marked.failed_entries
    assert _frames_marked(_marked(copy, marked, "s1")) == []
    assert _frames_marked(_marked(copy, marked, "s2")) == [10, 11]


def test_a_computed_step_is_refused_by_a_run_and_served_by_a_request(
    tmp_path: Path,
) -> None:
    copy, events = _linked_copy(tmp_path, source_entries=[])
    recipe = _in_bout_request(events)
    _ = run_pipeline(copy, recipe)
    offline = take_link_offline(copy)
    before = _parquet_bytes(offline)

    with pytest.raises(LinkUnreachableError):
        _ = run_feature(offline, _in_bout(offline, bouts=_naming(events)), track=False)
    _ = run_pipeline(offline, recipe)

    assert _parquet_bytes(offline) == before


def _in_bout_request(events: Result) -> Recipe:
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


def _parquet_bytes(ds: Dataset) -> dict[str, bytes]:
    return {
        name: content
        for name, content in _feature_bytes(ds).items()
        if name.endswith(".parquet")
    }


def _with_offline_link(ds: Dataset, tmp_path: Path) -> Dataset:
    """*ds* with a link that provides features and cannot be opened."""
    source = make_dataset(tmp_path / "source", name="source")
    source.save()
    link = DatasetLink(
        id=f"source-{source.uuid}",
        path=str(source.base_dir),
        uuid=source.uuid or "",
        provides=("features",),
    )
    _ = ds.add_link(link, save=False)
    ds.save()
    return take_link_offline(ds)


def test_a_settled_referred_run_is_refused_while_a_link_is_offline(
    tmp_path: Path,
) -> None:
    ds, events = settled_bouts_dataset(tmp_path)
    variant = "convert-trex.0.2-2222222222"
    add_tracks_variant(ds, variant, "s1", "s2", std_format="mosaic_v1")
    offline = _with_offline_link(ds, tmp_path)

    with pytest.raises(LinkUnreachableError, match="without a row"):
        _ = run_feature(
            offline,
            _in_bout(offline, bouts=_naming(events)),
            tracks_run_id=variant,
            track=False,
        )


def _empty_entry_without_a_row(
    tmp_path: Path, sources: Mapping[str, str]
) -> tuple[Dataset, Result]:
    """A referred run over ``s2`` alone, and ``s1`` without tracks rows."""
    ds = make_dataset(tmp_path / "dataset")
    variant = "convert-trex.0.2-1111111111"
    add_tracks_variant(ds, variant, "s1", "s2", std_format="mosaic_v1")
    for name, source in sources.items():
        _ = define_feature(ds, name, source)
    events = write_events(ds, VALUES, entries=[("", "s2")])
    empty_tracks_table(ds, variant, ("", "s1"))
    return ds, events


def test_an_entry_that_owes_no_row_is_no_cause_to_refuse_a_run(
    tmp_path: Path,
) -> None:
    ds, events = _empty_entry_without_a_row(tmp_path, {IN_BOUT_NAME: IN_BOUT_SOURCE})
    offline = _with_offline_link(ds, tmp_path)

    marked = run_feature(offline, _in_bout(offline, bouts=_naming(events)), track=False)

    assert not marked.failed_entries


def test_an_entry_that_owes_no_row_is_no_cause_to_refuse_a_verification(
    tmp_path: Path,
) -> None:
    ds, events = _empty_entry_without_a_row(tmp_path, {GLOBAL_NAME: FITTING_SOURCE})
    recipe = _fitting_recipe(events)
    _ = run_pipeline(ds, recipe)
    plan = plan_pipeline(ds, recipe)

    (verdict,) = verify_plan(_with_offline_link(ds, tmp_path), plan).steps

    assert verdict.status == "ok", verdict.reason


def test_a_settled_referred_run_over_empty_entries_is_read_while_a_link_is_offline(
    tmp_path: Path,
) -> None:
    ds, events = settled_bouts_dataset(tmp_path)
    offline = _with_offline_link(ds, tmp_path)

    marked = run_feature(offline, _in_bout(offline, bouts=_naming(events)), track=False)

    assert not marked.failed_entries


def test_a_linked_row_without_a_path_names_the_file_in_its_dataset(
    tmp_path: Path,
) -> None:
    copy, events = _linked_copy(tmp_path, source_entries=[("g", "s1")])
    (link,) = copy.manifest.links
    source = Dataset(manifest_path=copy.resolve_link_path(link) / "dataset.yaml").load()
    index_path = feature_index_path(source, EVENTS)
    rows = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    rows["abs_path"] = ""
    rows.to_csv(index_path, index=False)

    marked = run_feature(copy, _in_bout(copy, bouts=_naming(events)))

    assert marked.failed_entries == ("g__s1",)
    (event,) = latest_events(copy, "entry_error")
    assert str(_event_file(source, events, "s1")) in str(event["error"])


# --- the cell that records the referred tables ----------------------------------------

COMPUTED_AGAIN: Final = "a run named in its params was computed again"
NO_RECORD: Final = "nothing records which table of a run named in its params it read"
CHANGED: Final = {"s1": [Bout(0, 3, 6)], "s2": VALUES["s2"]}
"""``VALUES`` with another bout in ``s1``."""

UNSET_SOURCE: Final = IN_BOUT_SOURCE.replace(
    f'raise ValueError("{IN_BOUT_NAME} needs the params field bouts")',
    "return out",
    1,
)
"""``IN_BOUT_SOURCE`` marking no frame when ``bouts`` is unset."""


def _index_rows(ds: Dataset, result: Result) -> pd.DataFrame:
    index = feature_index(feature_index_path(ds, result.feature)).read()
    return index[index["run_id"] == result.run_id]


def _column(ds: Dataset, result: Result, column: str) -> dict[str, str]:
    """The cell of *column* in each row of *result*'s run, by sequence."""
    rows = _index_rows(ds, result)
    return {str(row["sequence"]): str(row[column]) for _, row in rows.iterrows()}


def _cells(ds: Dataset, result: Result) -> dict[str, str]:
    return _column(ds, result, "consumed_param_runs")


def _digests(ds: Dataset, result: Result) -> dict[str, str]:
    return _column(ds, result, "output_digest")


def _edit_index(
    ds: Dataset, storage: str, sequence: str, column: str, value: str
) -> None:
    """Set *column* of the row of *sequence* in the index of *storage*."""
    path = feature_index_path(ds, storage)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows.loc[rows["sequence"] == sequence, column] = value
    rows.to_csv(path, index=False)


def test_a_computed_row_records_the_digest_of_the_referred_row(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES)

    marked = run_feature(ds, _in_bout(ds, bouts=_naming(events)), track=False)

    digests = _digests(ds, events)
    assert all(digests.values())
    assert _cells(ds, marked) == {
        sequence: f"bouts={digest}" for sequence, digest in digests.items()
    }


def test_an_entry_without_a_referred_row_records_none(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES, entries=[("g", "s1")])

    marked = run_feature(ds, _in_bout(ds, bouts=_naming(events)), track=False)

    assert _cells(ds, marked)["s2"] == "bouts=none"


def test_every_entry_of_a_settled_referred_run_records_none(tmp_path: Path) -> None:
    ds, events = settled_bouts_dataset(tmp_path)
    variant = "convert-trex.0.2-2222222222"
    add_tracks_variant(ds, variant, "s1", "s2", std_format="mosaic_v1")

    marked = run_feature(
        ds, _in_bout(ds, bouts=_naming(events)), tracks_run_id=variant, track=False
    )

    assert _cells(ds, marked) == {"s1": "bouts=none", "s2": "bouts=none"}


def test_a_referred_row_of_another_file_type_is_not_read_as_none(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES)
    _edit_index(ds, EVENTS, "s1", "abs_path", "s1.npz")

    marked = run_feature(ds, _in_bout(ds, bouts=_naming(events)), track=False)

    assert _cells(ds, marked)["s1"] == f"bouts={_digests(ds, events)['s1']}"


def test_an_entry_whose_referred_table_changed_is_computed_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES)
    feature = _in_bout(ds, bouts=_naming(events))
    marked = run_feature(ds, feature, track=False)
    loaded = noting_loaded_entries(monkeypatch)

    with referring_unmoved(ds, marked):
        assert write_events(ds, CHANGED).run_id == events.run_id
        loaded.clear()
        _ = capsys.readouterr()
        _ = run_feature(ds, feature, track=False)
        err = capsys.readouterr().err
        assert loaded == ["g__s1"]
        assert COMPUTED_AGAIN in err and "source moved" not in err
        assert _frames_marked(_marked(ds, marked, "s1")) == [3, 4, 5]

        _ = write_events(ds, CHANGED)
        loaded.clear()
        _ = run_feature(ds, feature, track=False)
        assert loaded == []


def test_an_entry_the_referred_run_gains_is_computed_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES, entries=[("g", "s1")])
    feature = _in_bout(ds, bouts=_naming(events))
    marked = run_feature(ds, feature, track=False)
    loaded = noting_loaded_entries(monkeypatch)

    with referring_unmoved(ds, marked):
        _ = write_events(ds, VALUES, entries=[("g", "s2")])
        loaded.clear()
        _ = run_feature(ds, feature, track=False)

    assert loaded == ["g__s2"]
    assert _cells(ds, marked)["s2"] == f"bouts={_digests(ds, events)['s2']}"
    assert _frames_marked(_marked(ds, marked, "s2")) == [10, 11]


def test_a_referred_file_deleted_after_its_entry_was_computed_changes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES)
    feature = _in_bout(ds, bouts=_naming(events))
    marked = run_feature(ds, feature, track=False)
    before = _cells(ds, marked)
    _event_file(ds, events, "s1").unlink()
    loaded = noting_loaded_entries(monkeypatch)

    again = run_feature(ds, feature, track=False)

    assert loaded == []
    assert not again.failed_entries
    assert _cells(ds, marked) == before and all(before.values())


def test_a_change_in_either_of_two_referred_runs_computes_the_entry_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path, ZONED_SOURCE)
    zones = write_events(ds, VALUES, table=0)
    bouts = write_events(ds, VALUES, table=1)
    feature = _in_bout(ds, zones=_naming(zones), bouts=_naming(bouts))
    marked = run_feature(ds, feature, track=False)
    assert _cells(ds, marked)["s1"] == (
        f"bouts={_digests(ds, bouts)['s1']},zones={_digests(ds, zones)['s1']}"
    )
    loaded = noting_loaded_entries(monkeypatch)

    with referring_unmoved(ds, marked):
        _ = write_events(ds, CHANGED, table=0)
        loaded.clear()
        _ = run_feature(ds, feature, track=False)
        assert loaded == ["g__s1"]

        _ = write_events(ds, {**VALUES, "s2": [Bout(0, 1, 2)]}, table=1)
        loaded.clear()
        _ = run_feature(ds, feature, track=False)
        assert loaded == ["g__s2"]


@pytest.mark.parametrize("lost", ["cell", "row"])
def test_an_output_without_a_recorded_cell_is_computed_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    lost: str,
) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES)
    feature = _in_bout(ds, bouts=_naming(events))
    marked = run_feature(ds, feature, track=False)
    if lost == "cell":
        _edit_index(ds, marked.feature, "s1", "consumed_param_runs", "")
    else:
        path = feature_index_path(ds, marked.feature)
        rows = pd.read_csv(path, dtype=str, keep_default_na=False)
        rows[rows["sequence"] != "s1"].to_csv(path, index=False)
    loaded = noting_loaded_entries(monkeypatch)
    _ = capsys.readouterr()

    _ = run_feature(ds, feature, track=False)

    assert loaded == ["g__s1"]
    assert NO_RECORD in capsys.readouterr().err
    assert _cells(ds, marked)["s1"] == f"bouts={_digests(ds, events)['s1']}"
    loaded.clear()
    _ = run_feature(ds, feature, track=False)
    assert loaded == []


def test_a_referred_digest_that_is_filled_later_computes_the_entry_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES)
    _edit_index(ds, EVENTS, "s1", "output_digest", "")
    feature = _in_bout(ds, bouts=_naming(events))
    marked = run_feature(ds, feature, track=False)
    assert _cells(ds, marked)["s1"] == "bouts=undigested"
    loaded = noting_loaded_entries(monkeypatch)

    with referring_unmoved(ds, marked):
        _ = run_feature(ds, EventTable(VALUES), track=False)
        assert loaded == [] and _digests(ds, events)["s1"]
        _ = run_feature(ds, feature, track=False)
        assert loaded == ["g__s1"]
        loaded.clear()
        _ = run_feature(ds, feature, track=False)
        assert loaded == []


def test_a_definition_whose_reference_is_unset_records_nothing_and_is_served(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path, UNSET_SOURCE)
    feature = _in_bout(ds)
    marked = run_feature(ds, feature, track=False)
    loaded = noting_loaded_entries(monkeypatch)

    _ = run_feature(ds, feature, track=False)

    assert loaded == []
    assert _cells(ds, marked) == {"s1": "", "s2": ""}
    run_root = feature_run_root(ds, marked.feature, str(marked.run_id))
    document = json.loads((run_root / "params.json").read_text())
    assert "_run_references" not in document


def test_params_json_names_the_set_references_by_field(tmp_path: Path) -> None:
    ds = _dataset(tmp_path, ZONED_SOURCE)
    zones = write_events(ds, VALUES, table=0)
    bouts = write_events(ds, VALUES, table=1)

    marked = run_feature(
        ds, _in_bout(ds, zones=_naming(zones), bouts=_naming(bouts)), track=False
    )

    run_id = str(marked.run_id)
    run_root = feature_run_root(ds, marked.feature, run_id)
    document = json.loads((run_root / "params.json").read_text())
    assert document["_run_references"] == [
        {"field": "bouts", "feature": EVENTS, "run_id": bouts.run_id},
        {"field": "zones", "feature": EVENTS, "run_id": zones.run_id},
    ]
    params = read_linked_run_params(ds, marked.feature, run_id).params
    assert params is not None
    assert params.run_references() == (
        RunReference("bouts", EVENTS, str(bouts.run_id)),
        RunReference("zones", EVENTS, str(zones.run_id)),
    )
    assert RunParams.model_validate({}).run_references() == ()


def test_a_linked_row_is_compared_with_the_referred_table_read_now(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = make_dataset(tmp_path / "source", name="source")
    add_track_sequences(source, ("g", "s1"), ("g", "s2"))
    _ = define_feature(source, IN_BOUT_NAME, IN_BOUT_SOURCE)
    events = write_events(source, VALUES)
    _ = run_feature(source, _in_bout(source, bouts=_naming(events)), track=False)
    source.save()
    copy = copy_of(source, tmp_path / "copy", provides=("features",))
    add_track_sequences(copy, ("g", "s1"), ("g", "s2"))
    _ = define_feature(copy, IN_BOUT_NAME, IN_BOUT_SOURCE)
    feature = _in_bout(copy, bouts=_naming(events))
    loaded = noting_loaded_entries(monkeypatch)
    _ = run_feature(copy, feature, track=False)
    assert loaded == []

    _ = write_events(copy, CHANGED, entries=[("g", "s1")])
    loaded.clear()
    _ = run_feature(copy, feature, track=False)

    assert loaded == ["g__s1"]


# --- a series read across a recording -------------------------------------------------

SERIES_SOURCE: Final = (
    IN_BOUT_SOURCE.replace(
        "from mosaic.core.pipeline.types import Result\n",
        "from typing import Literal\n"
        "from mosaic.core.pipeline.types import Result, SeriesContext, SeriesWindow\n",
        1,
    ).replace(
        "        bouts: Annotated[",
        "        series: Annotated[Literal['entry', 'recording'], "
        "Declared('Series.')] = 'entry'\n"
        "        until: Annotated[bool, Declared('Until a break.')] = False\n"
        "        bouts: Annotated[",
        1,
    )
    + """
    def series_context(self, core):
        if self.params.series == "entry":
            return None
        if self.params.until:
            return SeriesContext(until_break=True, breaks_on=("X",))
        return SeriesContext(width=2)

    def apply_window(self, df, window):
        own = df[df["frame"].between(window.entry_first, window.entry_last)]
        return pd.concat(
            [
                self.apply(part.reset_index(drop=True))
                for _, part in own.groupby("sequence")
            ],
            ignore_index=True,
        )
"""
)
"""``IN_BOUT_SOURCE`` reading its series across a recording."""


@pytest.mark.parametrize("until", [False, True], ids=["width", "until-break"])
@pytest.mark.parametrize("gone", [0, 1])
def test_a_refused_entry_leaves_the_other_outputs_of_a_series_as_in_a_full_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, until: bool, gone: int
) -> None:
    recording = divided_recording(tmp_path / "d", monkeypatch, members=3, total_rows=30)
    ds = recording.ds
    _ = define_feature(ds, IN_BOUT_NAME, SERIES_SOURCE)
    events = write_events(
        ds, {sequence: [Bout(0, 0, 100)] for sequence in recording.sequences}
    )
    feature = _in_bout(ds, bouts=_naming(events), series="recording", until=until)
    key = make_entry_key(*recording.entry(gone))
    referred = feature_run_root(ds, events.feature, str(events.run_id))
    path = referred / f"{key}.parquet"
    content = path.read_bytes()
    path.unlink()

    marked = run_feature(ds, feature, track=False)

    assert marked.failed_entries == (key,)
    out = feature_run_root(ds, marked.feature, str(marked.run_id))
    partial = {each.name: pd.read_parquet(each) for each in out.glob("*.parquet")}
    assert len(partial) == 2
    _ = path.write_bytes(content)
    again = run_feature(ds, feature, overwrite=True, track=False)
    assert not again.failed_entries
    for name, table in partial.items():
        pd.testing.assert_frame_equal(table, pd.read_parquet(out / name))


# --- a status read, and the step below ------------------------------------------------

BELOW_NAME: Final = "below-marks"
BELOW_SOURCE: Final = f'''"""The marks of a run of {IN_BOUT_NAME}, read as an input."""

import pandas as pd

from mosaic.behavior.feature_library.feature_template__per_sequence import (
    MyPerSequenceFeature,
)
from mosaic.core.pipeline.types import Inputs, Result


class BelowMarks(MyPerSequenceFeature):
    """Copies the marks."""

    name = "{BELOW_NAME}"
    version = "1"

    class Inputs(Inputs[Result]):
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df[["frame", "time", "id", "group", "sequence", "in_bout"]].copy()
'''


def _with_step_below(events: Result) -> Recipe:
    recipe = _in_bout_request(events).model_dump(mode="json", exclude_unset=True)
    recipe["steps"].append(
        {
            "id": "below",
            "type": "feature",
            "feature": f"def:{BELOW_NAME}",
            "inputs": [{"step": "d"}],
        }
    )
    return Recipe.model_validate(recipe)


def _planned_drift(ds: Dataset, recipe: Recipe) -> dict[str, list[str]]:
    """The entries that a plan of *recipe* names as drifted, by step and sequence."""
    return {
        step.step_id: [sequence for _, sequence in step.drift]
        for step in plan_pipeline(ds, recipe).steps
    }


def _recorded_drift(found: DatasetInventory, result: Result) -> list[str]:
    """The sequences of *result*'s run that the inventory *found* names as drifted."""
    record = found.record(FeatureRunRef(result.feature, str(result.run_id)))
    assert record is not None
    return [sequence for _, sequence in record.drift]


def _inventory_drift(ds: Dataset, result: Result) -> list[str]:
    return _recorded_drift(inventory(ds, kinds=["feature"]), result)


def _status_drift(ds: Dataset, result: Result) -> list[str]:
    """The sequences that :func:`drifted_entries` names for *result*'s run."""
    run_id = str(result.run_id)
    params = read_linked_run_params(ds, result.feature, run_id).params
    drifted = drifted_entries(ds, result.feature, run_id, params)
    return [sequence for _, sequence in drifted]


def test_a_plan_and_the_inventory_name_the_entry_whose_referred_table_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES)
    recipe = _in_bout_request(events)
    marked = run_feature(ds, _in_bout(ds, bouts=_naming(events)), track=False)
    loaded = noting_loaded_entries(monkeypatch)

    with referring_unmoved(ds, marked):
        _ = write_events(ds, CHANGED)
        assert _planned_drift(ds, recipe) == {"d": ["s1"]}
        assert _inventory_drift(ds, marked) == ["s1"]

        loaded.clear()
        _ = run_pipeline(ds, recipe)

        assert loaded == ["g__s1"]
        assert _planned_drift(ds, recipe) == {"d": []}
        assert _inventory_drift(ds, marked) == []


def test_a_step_below_is_drifted_once_its_input_is_computed_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = defined_dataset(
        tmp_path, {IN_BOUT_NAME: IN_BOUT_SOURCE, BELOW_NAME: BELOW_SOURCE}
    )
    events = write_events(ds, VALUES)
    recipe = _with_step_below(events)
    _ = run_pipeline(ds, recipe)
    marked = run_feature(ds, _in_bout(ds, bouts=_naming(events)), track=False)
    below_id = plan_pipeline(ds, recipe).step("below").run_id
    below = Result(feature=f"def.{BELOW_NAME}__from__{marked.feature}", run_id=below_id)
    loaded = noting_loaded_entries(monkeypatch)

    with referring_unmoved(ds, marked), referring_unmoved(ds, below):
        _ = write_events(ds, CHANGED)
        _ = run_feature(ds, _in_bout(ds, bouts=_naming(events)), track=False)
        assert _planned_drift(ds, recipe) == {"d": [], "below": ["s1"]}
        assert _inventory_drift(ds, below) == ["s1"]

        loaded.clear()
        _ = run_pipeline(ds, recipe)

        assert loaded == ["g__s1"]
        assert _planned_drift(ds, recipe) == {"d": [], "below": []}


def test_a_status_read_shows_an_entry_with_a_deleted_referred_file_as_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES)
    recipe = _in_bout_request(events)
    _ = run_pipeline(ds, recipe)
    _event_file(ds, events, "s1").unlink()
    loaded = noting_loaded_entries(monkeypatch)

    assert _planned_drift(ds, recipe) == {"d": []}
    _ = run_pipeline(ds, recipe)
    assert loaded == []


def test_a_referred_run_without_rows_leaves_the_other_reference_compared(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path, ZONED_SOURCE)
    zones = write_events(ds, VALUES, table=0)
    bouts = write_events(ds, VALUES, table=1)
    marked = run_feature(
        ds, _in_bout(ds, zones=_naming(zones), bouts=_naming(bouts)), track=False
    )
    path = feature_index_path(ds, EVENTS)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows[rows["run_id"] != zones.run_id].to_csv(path, index=False)

    with referring_unmoved(ds, marked):
        assert _status_drift(ds, marked) == []
        assert _inventory_drift(ds, marked) == []

        _ = write_events(ds, CHANGED, table=1)

        assert _status_drift(ds, marked) == ["s1"]
        assert _inventory_drift(ds, marked) == ["s1"]


def test_a_settled_referred_run_reads_as_no_row_of_any_entry(tmp_path: Path) -> None:
    ds, events = settled_bouts_dataset(tmp_path)
    variant = "convert-trex.0.2-2222222222"
    add_tracks_variant(ds, variant, "s1", "s2", std_format="mosaic_v1")
    marked = run_feature(
        ds, _in_bout(ds, bouts=_naming(events)), tracks_run_id=variant, track=False
    )
    assert _status_drift(ds, marked) == []
    assert _inventory_drift(ds, marked) == []

    _edit_index(ds, marked.feature, "s1", "consumed_param_runs", "bouts=0000000000")

    assert _status_drift(ds, marked) == ["s1"]


def test_a_settled_referred_run_shows_no_drift_while_a_link_is_offline(
    tmp_path: Path,
) -> None:
    ds, events = settled_bouts_dataset(tmp_path)
    variant = "convert-trex.0.2-2222222222"
    add_tracks_variant(ds, variant, "s1", "s2", std_format="mosaic_v1")
    marked = run_feature(
        ds, _in_bout(ds, bouts=_naming(events)), tracks_run_id=variant, track=False
    )
    _edit_index(ds, marked.feature, "s1", "consumed_param_runs", "bouts=0000000000")
    offline = _with_offline_link(ds, tmp_path)

    assert _status_drift(offline, marked) == []
    assert _inventory_drift(offline, marked) == []


def test_a_status_read_opens_no_table_and_imports_no_definition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    events = write_events(ds, VALUES)
    marked = run_feature(ds, _in_bout(ds, bouts=_naming(events)), track=False)
    _ = write_events(ds, CHANGED)
    forget_imported_definitions()

    def no_table(*args: object, **kwargs: object) -> None:
        raise AssertionError("a status read opened a table")

    monkeypatch.setattr(pd, "read_parquet", no_table)
    monkeypatch.setattr(pq, "read_table", no_table)

    assert _status_drift(ds, marked) == ["s1"]
    assert _inventory_drift(ds, marked) == ["s1"]
    assert imported_definitions() == []


def test_a_status_read_shows_no_drift_while_an_offline_link_may_hold_a_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy, events = _linked_copy(tmp_path, source_entries=[("g", "s1")])
    feature = _in_bout(copy, bouts=_naming(events))
    marked = run_feature(copy, feature, track=False)
    (link,) = copy.manifest.links
    manifest = copy.resolve_link_path(link) / "dataset.yaml"
    offline = take_link_offline(copy)

    assert _status_drift(offline, marked) == []
    assert _inventory_drift(offline, marked) == []

    _ = manifest.with_name("dataset.yaml.away").rename(manifest)
    back = Dataset(manifest_path=copy.manifest_path).load()
    assert _status_drift(back, marked) == []
    loaded = noting_loaded_entries(monkeypatch)
    _ = run_feature(back, _in_bout(back, bouts=_naming(events)), track=False)
    assert loaded == []


def test_a_status_read_compares_the_rows_it_has_while_a_link_is_offline(
    tmp_path: Path,
) -> None:
    copy, events = _linked_copy(tmp_path, source_entries=[("g", "s1")])
    marked = run_feature(copy, _in_bout(copy, bouts=_naming(events)), track=False)
    offline = take_link_offline(copy)

    with referring_unmoved(offline, marked):
        _ = write_events(
            offline, {**VALUES, "s2": [Bout(0, 1, 2)]}, entries=[("g", "s2")]
        )

        assert _status_drift(offline, marked) == ["s2"]
        assert _inventory_drift(offline, marked) == ["s2"]


def test_a_link_that_goes_away_after_it_was_opened_shows_no_drift(
    tmp_path: Path,
) -> None:
    copy, events = _linked_copy(tmp_path, source_entries=[("g", "s1")])
    marked = run_feature(copy, _in_bout(copy, bouts=_naming(events)), track=False)
    cache = InventoryCache(copy)
    assert _status_drift(copy, marked) == []
    assert _recorded_drift(cache.get(kinds=["feature"]), marked) == []
    (link,) = copy.manifest.links
    source = copy.resolve_link_path(link)

    _ = source.rename(source.with_name("source.away"))

    assert _status_drift(copy, marked) == []
    _ = cache.revalidate()
    assert _recorded_drift(cache.get(kinds=["feature"]), marked) == []


def test_a_link_that_holds_another_dataset_shows_no_drift(tmp_path: Path) -> None:
    copy, events = _linked_copy(tmp_path, source_entries=[("g", "s1")])
    marked = run_feature(copy, _in_bout(copy, bouts=_naming(events)), track=False)
    assert _status_drift(copy, marked) == []
    (link,) = copy.manifest.links
    source = Dataset(manifest_path=copy.resolve_link_path(link) / "dataset.yaml").load()
    shutil.rmtree(source.get_root("features"))
    replace_with_impostor(source)

    assert _status_drift(copy, marked) == []

    opened = Dataset(manifest_path=copy.manifest_path).load()
    found = inventory(opened, kinds=["feature"])
    assert _recorded_drift(found, marked) == []
    assert any(link.id in error for error in found.errors), found.errors


def test_a_status_read_reports_a_row_the_reachable_link_no_longer_holds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy, events = _linked_copy(tmp_path, source_entries=[("g", "s1")])
    feature = _in_bout(copy, bouts=_naming(events))
    marked = run_feature(copy, feature, track=False)
    (link,) = copy.manifest.links
    source = Dataset(manifest_path=copy.resolve_link_path(link) / "dataset.yaml").load()
    path = feature_index_path(source, EVENTS)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows[rows["sequence"] != "s1"].to_csv(path, index=False)

    with referring_unmoved(copy, marked):
        assert _status_drift(copy, marked) == ["s1"]
        assert _inventory_drift(copy, marked) == ["s1"]

        loaded = noting_loaded_entries(monkeypatch)
        _ = run_feature(copy, feature, track=False)

        assert loaded == ["g__s1"]
        assert _status_drift(copy, marked) == []


# --- rows that workers leave for another process to commit ----------------------------


def test_rows_that_two_attempts_leave_for_a_commit_keep_their_cell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    add_track_sequences(ds, ("g", "s3"), ("g", "s4"))
    events = write_events(ds, {**VALUES, "s3": VALUES["s1"], "s4": VALUES["s2"]})
    feature = _in_bout(ds, bouts=_naming(events))
    batch = "array-7"
    attempts = [execution_id(1), execution_id(2)]
    mode = run_modes(2)[2]
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, batch)
    forget_pending()
    ran: list[Result] = []
    for attempt, sequences in zip(attempts, (("s1", "s2"), ("s3", "s4")), strict=True):
        scope = Scope(entries=[("g", sequence) for sequence in sequences])
        ran.append(
            run_feature(
                ds, feature, scope=scope, execution_id=attempt, **mode.run_kwargs()
            )
        )
        assert_ran_in_mode(ds, mode, entries=2)
        forget_pending()
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    digests = _digests(ds, events)
    expected = {sequence: f"bouts={digest}" for sequence, digest in digests.items()}
    rows_files = (ds.base_dir / ".mosaic" / "rows" / batch).glob("*.jsonl")
    recorded = "".join(path.read_text(encoding="utf-8") for path in rows_files)
    assert all(cell in recorded for cell in expected.values())
    assert not (ds.get_root("features") / IN_BOUT_STORAGE / "index.csv").exists()
    _ = expect_entries(ds, [("g", sequence) for sequence in expected], batch=batch)

    options = [word for attempt in attempts for word in ("--attempt", attempt)]
    command = [
        sys.executable,
        "-c",
        "from mosaic.cli import app; app()",
        *("runs", "commit", "-m", str(ds.manifest_path), "--batch", batch),
        *options,
    ]
    committed = subprocess.run(
        command, env=child_environment({}), capture_output=True, text=True, check=False
    )

    assert committed.returncode == 0, committed.stderr
    first, second = ran
    assert first.run_id == second.run_id
    assert _cells(ds, first) == expected
    loaded = noting_loaded_entries(monkeypatch)
    again = run_feature(ds, feature, track=False)
    assert again.cache_hit
    assert loaded == []
