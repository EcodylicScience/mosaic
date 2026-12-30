"""Which run a definition's reference may name, and the refusals where a run starts."""

from __future__ import annotations

import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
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
    DefinitionReferenceMissing,
    DefinitionReferenceMissingReason,
)
from mosaic.core.pipeline.graph import Recipe, plan_pipeline, run_pipeline
from mosaic.core.pipeline.graph.resolve import build_feature
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.manifest import (
    reads_as_holding_no_entry,
    runs_without_rows,
)
from mosaic.core.pipeline.pipeline import FeatureStep, Pipeline
from mosaic.core.pipeline.resolve import resolve_references
from mosaic.core.pipeline.run import (
    AllEntriesFailed,
    InputWritesNoColumns,
    run_feature,
)
from mosaic.core.pipeline.types import Feature, Result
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
    IN_BOUT_SOURCE,
    IN_BOUT_STORAGE,
    Bout,
    EventTable,
    add_tracks_variant,
    applying_instance,
    defined_dataset,
    empty_tracks_table,
    fit_over,
    make_dataset,
    registered_features,
    tree_snapshot,
    write_events,
)

SLUG: Final = f"def:{IN_BOUT_NAME}"
EVENTS: Final = "event-table__from__tracks"
"""The storage of the runs of ``EventTable``."""
VALUES: Final = {"s1": [Bout(0, 2, 5)], "s2": [Bout(0, 10, 12)]}
NO_RUN: Final = "0.1-0000000000"
VARIANT: Final = "convert-trex.0.2-1111111111"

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
    ds = make_dataset(tmp_path / "dataset")
    add_tracks_variant(ds, VARIANT, "s1", "s2", std_format="mosaic_v1")
    for sequence in ("s1", "s2"):
        empty_tracks_table(ds, VARIANT, sequence)
    _ = define_feature(ds, IN_BOUT_NAME, IN_BOUT_SOURCE)
    _ = define_feature(ds, BOUTS_NAME, BOUTS_SOURCE)
    with definition_scope(ds, load=True):
        bouts = build_feature(f"def:{BOUTS_NAME}", None, None)
    events = run_feature(ds, bouts, track=False)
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
