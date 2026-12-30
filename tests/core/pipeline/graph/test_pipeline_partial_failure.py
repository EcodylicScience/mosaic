"""One entity fails, and the graph above and below it behaves differently.

The case the whole partial-failure model exists for, driven end to end through a
request. A feature that raises on one sequence and succeeds on the others gives
the two shapes at once:

* a **scope-free** consumer proceeds over what there is, because its outputs are
  per entry and the missing one arrives later under the same identifier;
* a **scope-dependent** consumer refuses, because over less it produces *one*
  artifact that is not the artifact anyone asked for, under a name saying it is.

``allow_partial`` is the only way past the second, and it is a scientific
decision rather than a maintenance one -- which is why it is recorded on the
request and scoped to it.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from mosaic.core._scope_names import UnknownScopeNames
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph import (
    QUARANTINE_AFTER,
    CoverageShortfall,
    FileFailureStore,
    Plan,
    ProbeSubset,
    Recipe,
    RequestStatusWire,
    entry_errors_wire,
    execute_step,
    load_request,
    plan_pipeline,
    request_status_wire,
    run_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph import step as step_module
from mosaic.core.pipeline.graph.input_size import step_input_size
from mosaic.core.pipeline.graph.settle import settle_step
from mosaic.core.pipeline.graph.step_preflight import refuse_shortfall
from mosaic.core.pipeline.index import feature_run_root
from mosaic.core.pipeline.inventory.cache import InventoryCache
from mosaic.core.pipeline.ops import ScopeRefused
from mosaic.core.pipeline.refusal import StepRefused
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    InputStream,
    TrackInput,
)
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.params import Params
from mosaic.core.scope import Scope
from mosaic.runlog import new_execution_id, read_run, run_log_dir
from tests.helpers import (
    SPEED_OF_CONVERTED_STEP,
    SidecarFeature,
    add_tracks_table,
    add_tracks_variant,
    all_logged_events,
    CONVERT_TRACKS_STEP,
    calms21_dataset,
    convert_tracks_from_raw,
    fail_calms21_sequence,
    make_dataset,
    registered_features,
    sidecar_recipe,
    track_table,
    write_trex_npz,
)

DOOMED = "seq_b"
VARIANT = "convert-trex.0.2-1111111111"
STORAGE = "test-partial-one__from__tracks"

type Document = dict[str, object]


class FailsOnOneSequence:
    """Raises for one sequence and succeeds for every other.

    Registered by name so a recipe can wire it, because the point is to drive the
    real graph rather than to call ``run_feature`` directly: what is under test
    is what the step below does about the shortfall.
    """

    name = "test-partial-one"
    version = "0.1"
    category = "per-frame"
    emits = "as-input"
    parallelizable = True
    scope_dependent = False
    consumed_roots: tuple[str, ...] = ()

    class Inputs(Inputs[TrackInput]):
        pass

    class Params(Params):
        doomed: str = DOOMED

    def __init__(
        self,
        inputs: FailsOnOneSequence.Inputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs: FailsOnOneSequence.Inputs = inputs or self.Inputs(("tracks",))
        self.params: FailsOnOneSequence.Params = self.Params.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        return None

    def save_state(self, run_root: Path) -> None:
        return None

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if str(df["sequence"].iloc[0]) == self.params.doomed:
            msg = "apply failed on purpose"
            raise RuntimeError(msg)
        # ``sequence`` is carried through because a consumer reads it: a template
        # extractor has to know which entry a row came from, and a fixture that
        # dropped it would be testing a table no feature produces.
        return pd.DataFrame(
            {
                "frame": df["frame"],
                "id": df["id"],
                "sequence": df["sequence"],
                "value": df["X"] * 2,
            }
        )


@pytest.fixture(autouse=True)
def registered() -> Iterator[None]:
    """Put the fixture feature in the registry for the length of one test."""
    with registered_features(FailsOnOneSequence):
        yield


@pytest.fixture
def tracked(tmp_path: Path) -> Dataset:
    """Three schema-valid track tables, one of which the feature refuses."""
    dataset = make_dataset(tmp_path / "tracked")
    add_tracks_variant(
        dataset, VARIANT, "seq_a", DOOMED, "seq_c", std_format="mosaic_v1"
    )
    return dataset


CONSUMER_PARAMS: dict[str, Document] = {
    "frame-aggregate": {"columns": ["value"], "aggs": ["mean"]},
    "extract-templates": {"n_templates": 4},
}
"""The two consumers, and the one thing that separates them.

``frame-aggregate`` is scope-free and ``extract-templates`` is scope-dependent,
which is the whole reason both appear here: they meet the same shortfall and are
right to answer it differently.
"""


def _chain(consumer: str) -> Document:
    return {
        "schema_version": 1,
        "name": "one entity fails",
        "steps": [
            {
                "id": "flaky",
                "type": "feature",
                "feature": "test-partial-one",
                "inputs": ["tracks"],
            },
            {
                "id": "consumer",
                "type": "feature",
                "feature": consumer,
                "inputs": [{"step": "flaky"}],
                "params": CONSUMER_PARAMS[consumer],
            },
        ],
    }


def _run_flaky(dataset: Dataset, consumer: str):
    """Submit the chain and run its first step, which loses one entity."""
    request = submit_request(dataset, Recipe.model_validate(_chain(consumer))).request
    return request, execute_step(dataset, request, "flaky")


def test_the_lost_entity_is_named_in_the_run_log_and_the_outcome(
    tracked: Dataset,
) -> None:
    """Under a queue the child's stderr is discarded, so the log is the record."""
    request, flaky = _run_flaky(tracked, "frame-aggregate")

    assert flaky.failed_entries == (DOOMED,)
    logged = read_run(run_log_dir(tracked.base_dir), request.execution_of("flaky"))
    assert logged is not None
    assert logged["entries_failed"] == 1
    assert logged["status"] == "finished", "the attempt did what it could"


def test_coverage_is_short_by_exactly_the_lost_entity(tracked: Dataset) -> None:
    """A partial run keeps its work: the entities that succeeded are on disk."""
    _, flaky = _run_flaky(tracked, "frame-aggregate")

    assert flaky.covered == 2
    assert flaky.target == 3
    run_root = next(Path(tracked.get_root("features")).glob(f"*/{flaky.run_id}"))
    assert not (run_root / f"{DOOMED}.parquet").exists()
    assert (run_root / "seq_a.parquet").exists()


def test_the_failure_record_counts_the_lost_entity(tracked: Dataset) -> None:
    """The one thing derived status cannot answer, and the only bound on retrying."""
    _, flaky = _run_flaky(tracked, "frame-aggregate")

    store = FileFailureStore(tracked.base_dir)
    assert store.entry_record((STORAGE, flaky.run_id, "", DOOMED)).attempts == 1
    assert store.entry_record((STORAGE, flaky.run_id, "", "seq_a")).attempts == 0


def test_the_lost_entity_is_reported_with_its_failure_record(
    tracked: Dataset,
) -> None:
    """The run-log's reason and the record's retry state, joined by the run's target."""
    request, flaky = _run_flaky(tracked, "extract-templates")
    execution_id = request.execution_of("flaky")

    waiting = entry_errors_wire(tracked.base_dir, execution_id)
    _quarantine_the_doomed_entity(tracked, flaky.run_id)
    quarantined = entry_errors_wire(tracked.base_dir, execution_id)

    assert waiting is not None
    assert quarantined is not None
    assert (waiting.target, waiting.run_id) == (STORAGE, flaky.run_id)
    assert (waiting.total, waiting.has_more, waiting.outcome) == (1, False, "partial")
    (entry,) = waiting.entries
    assert (entry.key, entry.group, entry.sequence) == (DOOMED, "", DOOMED)
    assert entry.error is not None
    assert (entry.error.type, entry.error.message) == (
        "RuntimeError",
        "apply failed on purpose",
    )
    assert (entry.attempts, entry.retry) == (1, "waiting")
    assert entry.last_execution_id == execution_id
    assert entry.not_before
    assert not waiting.held_back_by_quarantine
    assert quarantined.entries[0].retry == "quarantined"
    assert quarantined.held_back_by_quarantine


def test_a_rapid_retry_waits_rather_than_attempting_again(
    tracked: Dataset,
) -> None:
    """A backoff is a wait, and the step has nothing else left to do.

    Reported as a stall rather than as a failure: nothing has gone wrong, and an
    attempt counter that grew here would render a correct pipeline red.
    """
    _, first = _run_flaky(tracked, "frame-aggregate")
    request, again = _run_flaky(tracked, "frame-aggregate")
    _ = request

    assert again.state == "stalled"
    store = FileFailureStore(tracked.base_dir)
    assert store.entry_record((STORAGE, first.run_id, "", DOOMED)).attempts == 1


def test_a_wait_is_never_turned_into_an_exclusion(tracked: Dataset) -> None:
    """The expensive mistake: an exclusion changes what a fit is, permanently.

    An entry that needed a few more seconds must not be dropped from the request
    because a gesture meant for a hopeless one was in force.
    """
    _, _ = _run_flaky(tracked, "frame-aggregate")
    request = submit_request(
        tracked, Recipe.model_validate(_chain("frame-aggregate")), allow_partial=True
    ).request

    outcome = execute_step(tracked, request, "flaky")

    assert outcome.state == "stalled"
    store = FileFailureStore(tracked.base_dir)
    assert store.exclusions(request.request_id).entries == frozenset()


def test_a_scope_free_consumer_proceeds_over_what_there_is(
    tracked: Dataset,
) -> None:
    """Its outputs are per entry, and the missing one arrives under the same name."""
    request, _ = _run_flaky(tracked, "frame-aggregate")

    consumer = execute_step(tracked, request, "consumer")

    assert consumer.state == "ran"
    assert consumer.covered == 2


def test_a_scope_dependent_consumer_refuses(tracked: Dataset) -> None:
    """Over less it is a different artifact, under a name saying it is the same."""
    request, _ = _run_flaky(tracked, "extract-templates")

    with pytest.raises(CoverageShortfall) as raised:
        _ = execute_step(tracked, request, "consumer")

    assert raised.value.reason == "coverage_shortfall"
    assert raised.value.covered == 2
    assert raised.value.target == 3
    assert "allow_partial" in str(raised.value)


def test_the_shortfall_counts_only_the_entries_of_the_steps_own_target(
    tracked: Dataset,
) -> None:
    """The parent holds two entries, one inside the consumer's target and one not.

    The consumer is planned over ``seq_a`` and the entry the parent lost, so the
    count in the refusal and its detail must agree with the one entry it names
    as missing rather than reading the parent's whole coverage.
    """
    scopes = {"consumer": Scope(sequences=["seq_a", DOOMED])}
    request = submit_request(
        tracked,
        Recipe.model_validate(_chain("extract-templates")),
        step_scopes=scopes,
    ).request
    _ = execute_step(tracked, request, "flaky")

    with pytest.raises(CoverageShortfall) as raised:
        _ = execute_step(tracked, request, "consumer")

    assert raised.value.covered == 1
    assert raised.value.target == 2
    assert raised.value.detail["covered"] == 1
    assert raised.value.detail["target"] == 2
    assert f"missing ('', '{DOOMED}')" in str(raised.value)
    assert "1 of 2 entries" in str(raised.value)


def test_the_refusal_is_a_failed_attempt_with_a_reason_and_no_new_status(
    tracked: Dataset,
) -> None:
    """``partial`` is deliberately not terminal, and neither is a refusal."""
    from mosaic.runlog import TERMINAL_STATUSES

    request, _ = _run_flaky(tracked, "extract-templates")
    with pytest.raises(CoverageShortfall):
        _ = execute_step(tracked, request, "consumer")

    logged = read_run(run_log_dir(tracked.base_dir), request.execution_of("consumer"))
    assert logged is not None
    assert logged["status"] == "failed"
    assert json.loads(logged["error_json"])["reason"] == "coverage_shortfall"
    assert TERMINAL_STATUSES == frozenset({"finished", "failed", "cancelled"})


def test_allow_partial_is_the_only_way_forward(tracked: Dataset) -> None:
    """The gesture that records the decision, and it is recorded on the request."""
    request, _ = _run_flaky(tracked, "extract-templates")
    proceeding = request.model_copy(update={"allow_partial": True})

    consumer = execute_step(tracked, proceeding, "consumer")

    assert consumer.state == "ran"
    assert consumer.run_id


def _quarantine_the_doomed_entity(dataset: Dataset, run_id: str) -> None:
    """Drive the entity past the attempt bound, without waiting out a backoff.

    Written through the store rather than by re-running, because what is under
    test is what a step does about a quarantine -- and reaching one by execution
    would mean waiting out the backoff between attempts, which is a property of
    the clock rather than of the step.
    """
    store = FileFailureStore(dataset.base_dir)
    for _ in range(QUARANTINE_AFTER):
        _ = store.note_entry_failure(
            (STORAGE, run_id, "", DOOMED), error="apply failed on purpose"
        )


def test_a_quarantined_entity_holds_a_step_back_until_it_is_answered(
    tracked: Dataset,
) -> None:
    """Past the attempt bound the entity stops being attempted at all.

    The step is then short by it, and the same explicit gesture is what proceeds
    -- so a bad sequence bounds itself rather than blocking a branch forever.
    """
    request, flaky = _run_flaky(tracked, "extract-templates")
    _quarantine_the_doomed_entity(tracked, flaky.run_id)

    with pytest.raises(CoverageShortfall) as raised:
        _ = execute_step(tracked, request, "flaky")

    assert "held back after repeated failures" in str(raised.value)
    assert raised.value.reason == "coverage_shortfall"


def test_allow_partial_records_the_excluded_entity_against_the_request(
    tracked: Dataset,
) -> None:
    """The decision is durable, per request, and narrows the whole graph.

    Narrowing the graph is the honest reading: a request run without a sequence
    is run without it everywhere, and a step below the one that excluded it must
    not silently see it again.
    """
    request, flaky = _run_flaky(tracked, "extract-templates")
    _quarantine_the_doomed_entity(tracked, flaky.run_id)
    proceeding = request.model_copy(update={"allow_partial": True})

    _ = execute_step(tracked, proceeding, "flaky")

    store = FileFailureStore(tracked.base_dir)
    assert store.exclusions(request.request_id).entries == frozenset({("", DOOMED)})
    assert store.exclusions("some-other-request").entries == frozenset()


# --- a conversion step that loses an entry -------------------------------------------


@pytest.fixture
def converting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    """Three TRex exports of which the file of ``s2`` cannot be read.

    One file holds one sequence, so the raw index names the lost entry. The
    fixture feature reads as scope-dependent here, for the readers that name
    it, and refuses no entry of these sequences.
    """
    monkeypatch.setattr(FailsOnOneSequence, "scope_dependent", True)
    dataset = make_dataset(tmp_path / "converting")
    raw = dataset.base_dir / "raw"
    for sequence in ("s1", "s2", "s3"):
        write_trex_npz(raw / f"{sequence}_fish0.npz")
    _ = (raw / "s2_fish0.npz").write_bytes(b"not an npz")
    _ = dataset.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")
    return dataset


def _converting_chain() -> Recipe:
    reader: Document = {
        "id": "consumer",
        "type": "feature",
        "feature": "frame-aggregate",
        "inputs": [{"step": "speed"}],
        "params": {"columns": ["speed"], "aggs": ["mean"]},
    }
    convert: Document = {
        **CONVERT_TRACKS_STEP,
        "params": {"source_format": "trex_npz"},
    }
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "converting",
            "steps": [convert, SPEED_OF_CONVERTED_STEP, reader],
        }
    )


READERS: dict[str, Document] = {
    "through a scope-free feature": {
        "id": "whole",
        "type": "feature",
        "feature": "extract-templates",
        "inputs": [{"step": "speed"}],
        "params": {"n_templates": 4},
    },
    "directly": {
        "id": "whole",
        "type": "feature",
        "feature": "test-partial-one",
        "inputs": ["tracks"],
        "tracks": {"step": "tracks"},
    },
}
"""A scope-dependent step reading the conversion's tracks, in two ways.

Through the scope-free ``speed`` step, whose output holds the entries that
converted, or straight from the tracks the conversion wrote.
"""


def _whole_chain(reader: str) -> Recipe:
    """The conversion, ``speed`` and the scope-dependent reader ``whole``."""
    convert: Document = {
        **CONVERT_TRACKS_STEP,
        "params": {"source_format": "trex_npz"},
    }
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "converting whole",
            "steps": [convert, SPEED_OF_CONVERTED_STEP, READERS[reader]],
        }
    )


def _run_conversion(dataset: Dataset):
    """Submit the chain and run its conversion step, which loses one entry."""
    request = submit_request(dataset, _converting_chain()).request
    return request, execute_step(dataset, request, "tracks")


def test_a_conversion_step_that_loses_an_entry_reads_partial(
    converting: Dataset,
) -> None:
    request, conversion = _run_conversion(converting)

    assert (conversion.covered, conversion.target) == (2, 3)
    logged = read_run(run_log_dir(converting.base_dir), request.execution_of("tracks"))
    assert logged is not None
    assert logged["status"] == "finished"
    assert logged["entries_failed"] == 1
    wire = entry_errors_wire(converting.base_dir, request.execution_of("tracks"))
    assert wire is not None
    assert (wire.total, wire.outcome) == (1, "partial")


def test_a_scope_free_reader_of_a_partial_conversion_computes_the_other_entries(
    converting: Dataset,
) -> None:
    request, _ = _run_conversion(converting)

    speed = execute_step(converting, request, "speed")

    assert speed.state == "ran"
    assert speed.covered == 2


@pytest.mark.parametrize("reader", list(READERS))
def test_a_scope_dependent_reader_of_a_partial_conversion_is_refused(
    converting: Dataset, reader: str
) -> None:
    request = submit_request(converting, _whole_chain(reader)).request
    _ = execute_step(converting, request, "tracks")
    _ = execute_step(converting, request, "speed")

    with pytest.raises(CoverageShortfall) as raised:
        _ = execute_step(converting, request, "whole")

    assert (raised.value.covered, raised.value.target) == (2, 3)
    assert "missing ('', 's2')" in str(raised.value)
    assert "allow_partial" in str(raised.value)


@pytest.mark.parametrize("reader", list(READERS))
def test_allow_partial_lets_a_scope_dependent_reader_of_a_partial_conversion_run(
    converting: Dataset, reader: str
) -> None:
    request = submit_request(
        converting, _whole_chain(reader), allow_partial=True
    ).request
    _ = execute_step(converting, request, "tracks")
    _ = execute_step(converting, request, "speed")

    outcome = execute_step(converting, request, "whole")

    assert outcome.state == "ran"
    assert outcome.covered == 2


def _repaired(dataset: Dataset) -> None:
    """Make the file of ``s2`` readable and scan it again."""
    raw = dataset.base_dir / "raw"
    write_trex_npz(raw / "s2_fish0.npz")
    _ = dataset.index_tracks_raw([raw], patterns=["*.npz"], src_format="trex_npz")


def test_a_lost_entrys_output_arrives_under_the_same_identifier_once_converted(
    converting: Dataset,
) -> None:
    request, _ = _run_conversion(converting)
    partial = execute_step(converting, request, "speed")
    assert (partial.state, partial.covered, partial.target) == ("ran", 2, 2)

    _repaired(converting)
    later = submit_request(converting, _converting_chain()).request
    converted = execute_step(converting, later, "tracks")
    assert (converted.covered, converted.target) == (3, 3)
    complete = execute_step(converting, later, "speed")

    assert complete.run_id == partial.run_id
    assert (complete.covered, complete.target) == (3, 3)
    run_root = next(Path(converting.get_root("features")).glob(f"*/{partial.run_id}"))
    assert {path.stem for path in run_root.glob("s*.parquet")} == {"s1", "s2", "s3"}


@pytest.mark.parametrize("reader", list(READERS))
def test_a_scope_dependent_reader_runs_once_the_lost_entry_is_converted(
    converting: Dataset, reader: str
) -> None:
    request = submit_request(converting, _whole_chain(reader)).request
    _ = execute_step(converting, request, "tracks")
    _repaired(converting)
    later = submit_request(converting, _whole_chain(reader)).request
    _ = execute_step(converting, later, "tracks")
    _ = execute_step(converting, later, "speed")

    outcome = execute_step(converting, later, "whole")

    assert (outcome.state, outcome.covered, outcome.target) == ("ran", 3, 3)


def test_a_reader_outside_the_lost_entry_through_its_step_scope_is_not_refused(
    converting: Dataset,
) -> None:
    scopes = {
        "speed": Scope(sequences=["s1", "s3"]),
        "whole": Scope(sequences=["s1", "s3"]),
    }
    request = submit_request(
        converting, _whole_chain("directly"), step_scopes=scopes
    ).request
    _ = execute_step(converting, request, "tracks")

    outcome = execute_step(converting, request, "whole")

    assert (outcome.state, outcome.covered, outcome.target) == ("ran", 2, 2)


def test_a_reader_whose_step_scope_holds_the_lost_entry_is_refused_within_it(
    converting: Dataset,
) -> None:
    scopes = {"whole": Scope(sequences=["s2", "s3"])}
    request = submit_request(
        converting, _whole_chain("directly"), step_scopes=scopes
    ).request
    _ = execute_step(converting, request, "tracks")

    with pytest.raises(CoverageShortfall) as raised:
        _ = execute_step(converting, request, "whole")

    assert (raised.value.covered, raised.value.target) == (1, 2)
    assert "missing ('', 's2')" in str(raised.value)


def test_a_request_scope_selecting_the_lost_entry_refuses_a_scope_dependent_reader(
    converting: Dataset,
) -> None:
    scope = Scope(sequences=["s1", "s2"])
    request = submit_request(converting, _whole_chain("directly"), scope=scope).request
    conversion = execute_step(converting, request, "tracks")
    assert (conversion.covered, conversion.target) == (1, 2)

    with pytest.raises(CoverageShortfall) as raised:
        _ = execute_step(converting, request, "whole")

    assert (raised.value.covered, raised.value.target) == (1, 2)
    assert "missing ('', 's2')" in str(raised.value)


def test_a_request_scope_leaving_the_lost_entry_out_does_not_refuse_the_reader(
    converting: Dataset,
) -> None:
    scope = Scope(sequences=["s1", "s3"])
    request = submit_request(converting, _whole_chain("directly"), scope=scope).request
    conversion = execute_step(converting, request, "tracks")
    assert (conversion.covered, conversion.target) == (2, 2)

    outcome = execute_step(converting, request, "whole")

    assert (outcome.state, outcome.covered, outcome.target) == ("ran", 2, 2)


def test_a_conversion_step_scope_leaving_the_lost_entry_out_does_not_refuse_the_reader(
    converting: Dataset,
) -> None:
    scopes = {
        "tracks": Scope(sequences=["s1", "s3"]),
        "speed": Scope(sequences=["s1", "s3"]),
        "whole": Scope(sequences=["s1", "s3"]),
    }
    request = submit_request(
        converting, _whole_chain("directly"), step_scopes=scopes
    ).request
    conversion = execute_step(converting, request, "tracks")
    assert (conversion.covered, conversion.target) == (2, 2)

    outcome = execute_step(converting, request, "whole")

    assert (outcome.state, outcome.covered, outcome.target) == ("ran", 2, 2)


def test_a_conversion_step_scope_holding_the_lost_entry_refuses_a_scoped_reader(
    converting: Dataset,
) -> None:
    scopes = {
        "tracks": Scope(sequences=["s2", "s3"]),
        "speed": Scope(sequences=["s2", "s3"]),
        "whole": Scope(sequences=["s2", "s3"]),
    }
    request = submit_request(
        converting, _whole_chain("directly"), step_scopes=scopes
    ).request
    conversion = execute_step(converting, request, "tracks")
    assert (conversion.covered, conversion.target) == (1, 2)

    with pytest.raises(CoverageShortfall) as raised:
        _ = execute_step(converting, request, "whole")

    assert (raised.value.covered, raised.value.target) == (1, 2)


def _lost_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Dataset:
    """Two CalMS21 files, of which every sequence of the ``train`` file fails.

    The ``train`` file names no sequence, so the conversion holds it as a
    stand-in until a table records it, and the ``test`` file converts.
    """
    dataset = calms21_dataset(
        tmp_path / "calms21",
        {"train": {"a": {"s1": 4, "s2": 3}}, "test": {"a": {"s3": 5}}},
    )
    monkeypatch.setattr(FailsOnOneSequence, "scope_dependent", True)
    fail_calms21_sequence(monkeypatch, "s1")
    fail_calms21_sequence(monkeypatch, "s2")
    return dataset


LOST_FILE_CHAIN = Recipe.model_validate(
    {
        "schema_version": 1,
        "name": "converting calms21",
        "steps": [CONVERT_TRACKS_STEP, READERS["directly"]],
    }
)


def test_a_lost_file_that_names_no_sequence_refuses_a_scope_dependent_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _lost_file(tmp_path, monkeypatch)
    request = submit_request(dataset, LOST_FILE_CHAIN).request
    conversion = execute_step(dataset, request, "tracks")
    assert conversion.covered < conversion.target

    with pytest.raises(CoverageShortfall) as raised:
        _ = execute_step(dataset, request, "whole")

    assert (raised.value.covered, raised.value.target) == (1, 2)
    assert "raw/train.npy" in str(raised.value)
    assert "allow_partial" in str(raised.value)


def test_allow_partial_lets_a_reader_run_over_a_lost_file_that_names_no_sequence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = _lost_file(tmp_path, monkeypatch)
    request = submit_request(dataset, LOST_FILE_CHAIN, allow_partial=True).request
    _ = execute_step(dataset, request, "tracks")

    outcome = execute_step(dataset, request, "whole")

    assert (outcome.state, outcome.covered, outcome.target) == ("ran", 1, 1)


def test_a_reader_whose_step_scope_cannot_select_the_lost_file_is_not_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file is in the ``train`` group, which the reader leaves out."""
    dataset = _lost_file(tmp_path, monkeypatch)
    scopes = {"whole": Scope(groups=["test"])}
    request = submit_request(dataset, LOST_FILE_CHAIN, step_scopes=scopes).request
    _ = execute_step(dataset, request, "tracks")

    outcome = execute_step(dataset, request, "whole")

    assert (outcome.state, outcome.covered, outcome.target) == ("ran", 1, 1)


def test_a_reader_scoped_by_sequences_alone_is_refused_over_the_lost_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scope of sequences cannot bound the group of the file it may read."""
    dataset = _lost_file(tmp_path, monkeypatch)
    scopes = {"whole": Scope(sequences=["s3"])}
    request = submit_request(dataset, LOST_FILE_CHAIN, step_scopes=scopes).request
    _ = execute_step(dataset, request, "tracks")

    with pytest.raises(CoverageShortfall) as raised:
        _ = execute_step(dataset, request, "whole")

    assert "raw/train.npy" in str(raised.value)


def test_a_reader_through_a_params_reference_is_not_measured_over_the_lost_entry(
    converting: Dataset,
) -> None:
    """Only a parent read entry by entry carries the conversion's loss.

    ``whole`` reads ``other`` entry by entry and ``speed`` through a params
    reference, as ``global-kmeans`` reads its templates. ``other`` is not
    planned above the conversion, so the entry the conversion lost does not
    enter the target of ``whole`` through ``speed``.
    """
    request = submit_request(converting, _whole_chain("through a scope-free feature"))
    _ = execute_step(converting, request.request, "tracks")
    _ = execute_step(converting, request.request, "speed")
    plan = plan_pipeline(converting, _whole_chain("through a scope-free feature"))
    assert plan.conversion_lost == {"tracks": frozenset({("", "s2")})}
    other = replace(plan.step("speed"), step_id="other", parents=(), status_parents=())
    reader = replace(
        plan.step("whole"), parents=("other", "speed"), status_parents=("speed",)
    )
    plan = replace(plan, steps=(*plan.steps, other))

    refuse_shortfall(plan, reader)

    entry_by_entry = replace(reader, status_parents=())
    with pytest.raises(CoverageShortfall):
        refuse_shortfall(plan, entry_by_entry)


# --- a step with every entry left out ------------------------------------------------

QUARANTINED = [("", "seq_a"), ("", "seq_c")]
"""The entries of a request whose first step holds every one of them back."""

SECOND_STEPS: dict[str, Document] = {
    "frame-aggregate": {
        "id": "second",
        "type": "feature",
        "feature": "frame-aggregate",
        "inputs": [{"step": "first"}],
        "params": CONSUMER_PARAMS["frame-aggregate"],
    },
    "extract-templates": {
        "id": "second",
        "type": "feature",
        "feature": "extract-templates",
        "inputs": [{"step": "first"}],
        "params": CONSUMER_PARAMS["extract-templates"],
    },
    "resample-tracks": {
        "id": "second",
        "type": "op",
        "kind": "resample-tracks",
        "params": {"target_fps": 10.0, "source_tracks_run_id": VARIANT},
        "after": ["first"],
    },
}
"""A per-entry feature, a feature fitted on its scope, and an op."""


def _left_out_recipe(second: str) -> Recipe:
    """A first step, *second* below it, and a feature reading what *second* made."""
    third: Document = {"id": "third", "type": "feature", "feature": "speed-angvel"}
    if second == "resample-tracks":
        third |= {"inputs": ["tracks"], "tracks": {"step": "second"}}
    else:
        third |= {"inputs": ["tracks"], "after": ["second"]}
    return Recipe.model_validate(
        {
            "schema_version": 1,
            "name": "every entry left out",
            "steps": [
                {
                    "id": "first",
                    "type": "feature",
                    "feature": "test-partial-one",
                    "inputs": ["tracks"],
                    "params": {"doomed": ""},
                },
                SECOND_STEPS[second],
                third,
            ],
        }
    )


def _quarantine(
    dataset: Dataset,
    recipe: Recipe,
    entries: list[tuple[str, str]],
    *,
    step: str = "first",
    tracks_run_id: str | None = None,
) -> None:
    """Hold *entries* back from *step* of *recipe*."""
    planned = plan_pipeline(dataset, recipe, tracks_run_id=tracks_run_id).step(step)
    assert planned.run_id is not None
    store = FileFailureStore(dataset.base_dir)
    for group, sequence in entries:
        for _ in range(QUARANTINE_AFTER):
            _ = store.note_entry_failure(
                (planned.storage_name, planned.run_id, group, sequence),
                error="apply failed on purpose",
            )


def _outputs(dataset: Dataset) -> dict[str, bytes]:
    """Every file under the feature and tracks roots, indexes included."""
    return {
        str(path): path.read_bytes()
        for root in ("features", "tracks")
        for path in (dataset.base_dir / root).rglob("*")
        if path.is_file()
    }


@pytest.mark.parametrize("second", list(SECOND_STEPS))
def test_a_step_with_every_entry_left_out_computes_nothing(
    tracked: Dataset, second: str
) -> None:
    recipe = _left_out_recipe(second)
    _quarantine(tracked, recipe, QUARANTINED)
    before = _outputs(tracked)

    done = run_pipeline(
        tracked, recipe, scope=Scope(entries=QUARANTINED), allow_partial=True
    )

    assert _outputs(tracked) == before
    assert [
        (outcome.step_id, outcome.state, outcome.covered, outcome.target)
        for outcome in done.outcomes
    ] == [(step_id, "cached", 0, 0) for step_id in ("first", "second", "third")]
    store = FileFailureStore(tracked.base_dir)
    assert store.exclusions(done.request_id).entries == frozenset(QUARANTINED)
    request = load_request(tracked.base_dir, done.request_id)
    report = request_status_wire(tracked.base_dir, request)
    assert report.status == "finished"


@pytest.mark.parametrize("second", list(SECOND_STEPS))
def test_overwrite_computes_nothing_for_a_step_with_every_entry_left_out(
    tracked: Dataset, second: str
) -> None:
    recipe = _left_out_recipe(second)
    _quarantine(tracked, recipe, QUARANTINED)
    request = submit_request(
        tracked, recipe, scope=Scope(entries=QUARANTINED), allow_partial=True
    ).request
    before = _outputs(tracked)

    outcomes = [
        execute_step(tracked, request, step_id, overwrite=True)
        for step_id in ("first", "second", "third")
    ]

    assert _outputs(tracked) == before
    assert [outcome.state for outcome in outcomes] == ["cached"] * 3


def test_a_refit_computes_nothing_for_a_step_with_every_entry_left_out(
    tracked: Dataset,
) -> None:
    recipe = _left_out_recipe("extract-templates")
    _quarantine(tracked, recipe, QUARANTINED)
    request = submit_request(
        tracked,
        recipe,
        scope=Scope(entries=QUARANTINED),
        allow_partial=True,
        refit=["second"],
    ).request
    before = _outputs(tracked)

    _ = execute_step(tracked, request, "first")
    second = execute_step(tracked, request, "second")

    assert _outputs(tracked) == before
    assert second.state == "cached"


def test_a_step_scope_holding_only_left_out_entries_computes_nothing(
    tracked: Dataset,
) -> None:
    recipe = _left_out_recipe("frame-aggregate")
    _quarantine(tracked, recipe, [("", "seq_a")])

    done = run_pipeline(
        tracked,
        recipe,
        allow_partial=True,
        step_scopes={
            "second": Scope(entries=[("", "seq_a")]),
            "third": Scope(entries=[("", "seq_a")]),
        },
    )

    assert [outcome.state for outcome in done.outcomes] == ["ran", "cached", "cached"]
    assert not list((tracked.base_dir / "features").glob("frame-aggregate*"))


def test_an_emptied_step_is_sized_and_settled_without_a_run(tracked: Dataset) -> None:
    recipe = _left_out_recipe("frame-aggregate")
    _quarantine(tracked, recipe, QUARANTINED)
    request = submit_request(
        tracked, recipe, scope=Scope(entries=QUARANTINED), allow_partial=True
    ).request
    _ = execute_step(tracked, request, "first")

    sized = step_input_size(tracked, request, "second")
    settled = settle_step(tracked, request, "second", owner="")

    assert (sized.inputs_ready, sized.entries, sized.entries_to_compute) == (True, 0, 0)
    assert (settled.settle.outcome, settled.settle.state) == ("settled", "cached")


def test_an_op_that_takes_no_entries_runs_when_every_entry_is_left_out(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    document: Document = {
        "schema_version": 1,
        "steps": [
            {
                "id": "first",
                "type": "feature",
                "feature": "test-partial-one",
                "inputs": ["tracks"],
                "params": {"doomed": ""},
            },
            {
                "id": "train",
                "type": "op",
                "kind": "train-pose",
                "params": {"data": "datasets/pose/data.yaml", "epochs": 1},
                "after": ["first"],
            },
        ],
    }
    recipe = Recipe.model_validate(document)
    _quarantine(tracked, recipe, QUARANTINED)
    request = submit_request(
        tracked, recipe, scope=Scope(entries=QUARANTINED), allow_partial=True
    ).request
    _ = execute_step(tracked, request, "first")
    seen: list[Scope | None] = []

    def _capture(*args: object, scope: Scope | None = None, **kwargs: object) -> str:
        seen.append(scope)
        return "train-pose.0.2-0000000000"

    monkeypatch.setattr(step_module, "run_op", _capture)
    _ = execute_step(tracked, request, "train")

    assert seen == [Scope()]


@pytest.mark.parametrize(
    "scope",
    [Scope(entries=[]), Scope(groups=[]), Scope(sequences=[])],
    ids=["entries", "groups", "sequences"],
)
def test_an_empty_request_scope_is_refused_before_anything_is_recorded(
    tracked: Dataset, scope: Scope
) -> None:
    before = _outputs(tracked)

    with pytest.raises(ValueError, match="selects nothing"):
        _ = run_pipeline(tracked, _left_out_recipe("frame-aggregate"), scope=scope)

    assert _outputs(tracked) == before
    assert not (tracked.base_dir / ".mosaic" / "pipelines").exists()
    assert not (tracked.base_dir / ".mosaic" / "runs").exists()


@pytest.mark.parametrize("second", ["frame-aggregate", "resample-tracks"])
@pytest.mark.parametrize(
    "scope",
    [Scope(entries=[]), Scope(groups=["absent"])],
    ids=["recorded empty", "absent group"],
)
def test_a_step_is_refused_an_unset_scope_in_place_of_no_entry(
    tracked: Dataset, second: str, scope: Scope
) -> None:
    """A request file can hold a scope that a submission refuses or selects nothing."""
    request = submit_request(tracked, _left_out_recipe(second)).request
    recorded = request.model_copy(update={"scope": scope})
    before = _outputs(tracked)
    step_id = "first" if second == "frame-aggregate" else "second"

    with pytest.raises(ScopeRefused, match="selects no entry"):
        _ = execute_step(tracked, recorded, step_id)

    assert _outputs(tracked) == before


# --- a step that reads an emptied step through a params reference ---------------------


def _fit_recipe(
    templates: int = 4, reader: Document | None = None, doomed: str = ""
) -> Recipe:
    """A first step, *templates* fitted below it, and *reader*, which names them."""
    first: Document = {
        "id": "first",
        "type": "feature",
        "feature": "test-partial-one",
        "inputs": ["tracks"],
        "params": {"doomed": doomed},
    }
    fit: Document = {
        "id": "fit",
        "type": "feature",
        "feature": "extract-templates",
        "inputs": [{"step": "first"}],
        "params": {"n_templates": templates},
    }
    kmeans: Document = {
        "id": "reader",
        "type": "feature",
        "feature": "global-kmeans",
        "inputs": [{"step": "first"}],
        "params": {"templates": {"step": "fit"}, "k": 2, "n_init": 1},
    }
    return Recipe.model_validate(
        {"schema_version": 1, "name": "fit", "steps": [first, fit, reader or kmeans]}
    )


FIT_ON_SEQ_A: dict[str, Scope] = {"fit": Scope(entries=[("", "seq_a")])}


@pytest.mark.parametrize("earlier_fit", [False, True], ids=["none", "another"])
def test_a_reader_of_an_emptied_fit_is_refused(
    tracked: Dataset, earlier_fit: bool
) -> None:
    recipe = _fit_recipe()
    if earlier_fit:
        # Another first step, so that the one under test is not already complete.
        _ = run_pipeline(tracked, _fit_recipe(templates=3, doomed="none"))
    _quarantine(tracked, recipe, [("", "seq_a")])
    before = _outputs(tracked)

    with pytest.raises(StepRefused, match="'fit'.*left out") as raised:
        _ = run_pipeline(tracked, recipe, allow_partial=True, step_scopes=FIT_ON_SEQ_A)

    assert (raised.value.reason, raised.value.step_id) == ("upstream_empty", "reader")
    written = set(_outputs(tracked)) - set(before)
    assert not [path for path in written if "global-kmeans" in path]


def test_a_step_ordered_after_an_emptied_step_runs(tracked: Dataset) -> None:
    after: Document = {
        "id": "reader",
        "type": "feature",
        "feature": "frame-aggregate",
        "inputs": [{"step": "first"}],
        "params": CONSUMER_PARAMS["frame-aggregate"],
        "after": ["fit"],
    }
    recipe = _fit_recipe(reader=after)
    _quarantine(tracked, recipe, [("", "seq_a")])

    done = run_pipeline(tracked, recipe, allow_partial=True, step_scopes=FIT_ON_SEQ_A)

    assert [outcome.state for outcome in done.outcomes] == ["ran", "cached", "ran"]


def test_a_reader_of_an_emptied_fit_is_not_sized_or_settled(tracked: Dataset) -> None:
    recipe = _fit_recipe()
    _quarantine(tracked, recipe, [("", "seq_a")])
    request = submit_request(
        tracked, recipe, allow_partial=True, step_scopes=FIT_ON_SEQ_A
    ).request
    _ = execute_step(tracked, request, "first")
    _ = execute_step(tracked, request, "fit")

    sized = step_input_size(tracked, request, "reader")
    settled = settle_step(tracked, request, "reader", owner="")

    assert not sized.inputs_ready
    assert "'fit'" in sized.reason
    assert "left out" in sized.reason
    assert (settled.settle.outcome, settled.settle.reason) == (
        "not_attempted",
        "inputs_not_ready",
    )


def test_a_reader_whose_own_quarantine_empties_the_fit_is_refused(
    tracked: Dataset,
) -> None:
    """The exclusion that the reader records narrows every step of the request."""
    recipe = _fit_recipe()
    reader = run_pipeline(tracked, recipe, step_scopes=FIT_ON_SEQ_A).outcomes[-1]
    store = FileFailureStore(tracked.base_dir)
    storage = "global-kmeans__from__test-partial-one__from__tracks"
    for _ in range(QUARANTINE_AFTER):
        _ = store.note_entry_failure((storage, reader.run_id, "", "seq_a"), error="x")
    request = submit_request(
        tracked, recipe, allow_partial=True, step_scopes=FIT_ON_SEQ_A
    ).request
    _ = execute_step(tracked, request, "first")
    _ = execute_step(tracked, request, "fit")

    with pytest.raises(StepRefused, match="left out"):
        _ = execute_step(tracked, request, "reader", overwrite=True)


def test_a_step_is_refused_a_parent_that_has_no_run(tracked: Dataset) -> None:
    """A reference to no run would be read as the latest run of its storage."""
    from mosaic.core.pipeline.graph.step_preflight import refuse_unresolved_parents

    resolved = plan_pipeline(tracked, _fit_recipe())
    fit = replace(resolved.step("fit"), run_id=None)
    plan = replace(
        resolved,
        steps=tuple(fit if step.step_id == "fit" else step for step in resolved.steps),
    )

    with pytest.raises(StepRefused, match="'fit' has no run") as raised:
        refuse_unresolved_parents(plan, plan.step("reader"))

    assert raised.value.reason == "parent_unrecorded"


def test_a_step_is_not_run_while_a_step_it_reads_has_no_run(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    request = submit_request(tracked, _fit_recipe()).request
    _ = execute_step(tracked, request, "first")
    _ = execute_step(tracked, request, "fit")
    planned = step_module.plan_pipeline

    def without_the_fit(*args: Any, **kwargs: Any) -> Plan:
        plan = planned(*args, **kwargs)
        steps = tuple(
            replace(step, run_id=None) if step.step_id == "fit" else step
            for step in plan.steps
        )
        return replace(plan, steps=steps)

    monkeypatch.setattr(step_module, "plan_pipeline", without_the_fit)
    before = _outputs(tracked)

    with pytest.raises(StepRefused, match="'fit' has no run"):
        _ = execute_step(tracked, request, "reader")

    assert _outputs(tracked) == before


def test_a_pinned_step_below_an_emptied_step_serves_its_run(tracked: Dataset) -> None:
    recipe = _fit_recipe()
    # Fitted below another first step, so that the one under test is not complete.
    pinned = run_pipeline(tracked, _fit_recipe(doomed="none")).outcomes[1].run_id
    _quarantine(tracked, recipe, [("", "seq_a"), ("", DOOMED), ("", "seq_c")])

    done = run_pipeline(tracked, recipe, allow_partial=True, pins={"fit": pinned})

    first, fit = done.outcomes[:2]
    assert (first.run_id, fit.state, fit.run_id) == ("", "cached", pinned)


# --- a request scope that selects no entry of the dataset -----------------------------


@pytest.mark.parametrize(
    "scope",
    [Scope(groups=["absent"]), Scope(sequences=["absent"])],
    ids=["groups", "sequences"],
)
def test_a_scope_selecting_no_entry_of_the_dataset_is_refused_at_submit(
    tracked: Dataset, scope: Scope
) -> None:
    recipe = _left_out_recipe("frame-aggregate")

    with pytest.raises(UnknownScopeNames, match="not in the dataset"):
        _ = submit_request(tracked, recipe, scope=scope)
    with pytest.raises(UnknownScopeNames, match="not in the dataset"):
        _ = run_pipeline(tracked, recipe, scope=scope)

    assert not (tracked.base_dir / ".mosaic" / "pipelines").exists()
    assert not (tracked.base_dir / ".mosaic" / "runs").exists()


def test_a_scope_selecting_some_entry_is_not_refused_for_a_name_it_lacks(
    tracked: Dataset,
) -> None:
    submitted = submit_request(
        tracked,
        _left_out_recipe("frame-aggregate"),
        scope=Scope(sequences=["seq_a", "later"]),
    )

    assert submitted.plan.scope == frozenset({("", "seq_a")})


def test_a_plan_does_not_check_the_names_of_a_scope(tracked: Dataset) -> None:
    """A plan can be asked about a group that has yet to be added."""
    plan = plan_pipeline(
        tracked,
        _left_out_recipe("frame-aggregate"),
        scope=Scope(groups=["later"]),
    )

    assert plan.problems == ()


def test_a_plan_refuses_an_empty_scope_as_a_submission_does(tracked: Dataset) -> None:
    with pytest.raises(ScopeRefused, match="selects nothing"):
        _ = plan_pipeline(
            tracked, _left_out_recipe("frame-aggregate"), scope=Scope(entries=[])
        )


# --- the entries that a request leaves out ------------------------------------------

SEQ_A, SEQ_C = QUARANTINED
BOTH = Scope(entries=QUARANTINED)


def _tracking(step: str = "track", *, doomed: str = "") -> Document:
    """A per-entry step over the tracks, whose *doomed* names its run."""
    return {
        "id": step,
        "type": "feature",
        "feature": "test-partial-one",
        "inputs": ["tracks"],
        "params": {"doomed": doomed},
    }


def _speed(*after: str) -> Document:
    return {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "after": list(after),
    }


def _steps(*steps: Document) -> Recipe:
    return Recipe.model_validate({"schema_version": 1, "steps": list(steps)})


def _report(dataset: Dataset, request_id: str) -> RequestStatusWire:
    return request_status_wire(
        dataset.base_dir, load_request(dataset.base_dir, request_id)
    )


def _excluded(report: RequestStatusWire) -> dict[str, list[tuple[str, str]]]:
    """The entries that each step lists as left out, with the step that lost them."""
    return {
        step.step: [(entry.key, entry.step) for entry in step.excluded_entries]
        for step in report.steps
    }


TRACK_THEN_SPEED = _steps(_tracking(), _speed("track"))


def test_an_entry_left_out_is_listed_at_every_step_computed_without_it(
    tracked: Dataset,
) -> None:
    _quarantine(tracked, TRACK_THEN_SPEED, [SEQ_A], step="track")

    done = run_pipeline(tracked, TRACK_THEN_SPEED, scope=BOTH, allow_partial=True)

    report = _report(tracked, done.request_id)
    assert [outcome.state for outcome in done.outcomes] == ["ran", "ran"]
    assert (report.status, report.verdict) == ("finished", "partial")
    assert _excluded(report) == {
        "track": [("seq_a", "track")],
        "speed": [("seq_a", "track")],
    }
    assert [
        (step.status, step.outcome, step.entries_failed, step.entries_excluded)
        for step in report.steps
    ] == [("finished", "partial", 0, 1)] * 2
    assert all(step.excluded_entries[0].recorded_at for step in report.steps)


def test_a_step_with_every_entry_left_out_lists_them_all(tracked: Dataset) -> None:
    _quarantine(tracked, TRACK_THEN_SPEED, QUARANTINED, step="track")

    done = run_pipeline(tracked, TRACK_THEN_SPEED, scope=BOTH, allow_partial=True)

    report = _report(tracked, done.request_id)
    both = [("seq_a", "track"), ("seq_c", "track")]
    assert report.verdict == "partial"
    assert _excluded(report) == {"track": both, "speed": both}
    assert [
        (step.status, step.run_id, step.cache_hit, step.entries_written)
        for step in report.steps
    ] == [("finished", "", True, 0)] * 2


@pytest.mark.parametrize("held", [True, False], ids=["held", "not held"])
@pytest.mark.parametrize("before", [True, False], ids=["before", "after"])
def test_a_sibling_lists_only_an_entry_that_its_run_lacks(
    tracked: Dataset, held: bool, before: bool
) -> None:
    """A step planned before the exclusion computes the entry, and one after does not."""
    if held:
        _ = run_pipeline(tracked, _steps(_speed()), scope=BOTH)
    recipe = _steps(_speed(), _tracking()) if before else _steps(_tracking(), _speed())
    _quarantine(tracked, recipe, [SEQ_A], step="track")

    done = run_pipeline(tracked, recipe, scope=BOTH, allow_partial=True)

    listed = _excluded(_report(tracked, done.request_id))
    assert listed["track"] == [("seq_a", "track")]
    assert listed["speed"] == ([] if held or before else [("seq_a", "track")])


def test_a_step_lists_an_entry_it_left_out_whose_output_fails_its_check(
    tracked: Dataset,
) -> None:
    with registered_features(SidecarFeature):
        recipe = sidecar_recipe()
        first = run_pipeline(tracked, recipe, scope=BOTH).outcomes[0]
        storage = plan_pipeline(tracked, recipe).step("sidecar").storage_name
        (feature_run_root(tracked, storage, first.run_id) / "seq_a.flag").unlink()
        _quarantine(tracked, recipe, [SEQ_A], step="sidecar")

        done = run_pipeline(tracked, recipe, scope=BOTH, allow_partial=True)

    assert done.outcomes[0].state == "cached"
    report = _report(tracked, done.request_id)
    assert _excluded(report) == {"sidecar": [("seq_a", "sidecar")]}


def test_a_feature_step_lists_a_drifted_entry_that_another_step_left_out(
    tmp_path: Path,
) -> None:
    dataset = make_dataset(tmp_path / "converted")
    convert_tracks_from_raw(dataset, VARIANT, "seq_a", "seq_c", std_format="mosaic_v1")
    _ = run_pipeline(dataset, _steps(_speed()))
    convert_tracks_from_raw(dataset, VARIANT, "seq_a", n=9, std_format="mosaic_v1")
    _quarantine(dataset, TRACK_THEN_SPEED, [SEQ_A], step="track")

    done = run_pipeline(dataset, TRACK_THEN_SPEED, allow_partial=True)

    assert _excluded(_report(dataset, done.request_id)) == {
        "track": [("seq_a", "track")],
        "speed": [("seq_a", "track")],
    }


def test_a_step_complete_without_the_entry_left_out_lists_it(tracked: Dataset) -> None:
    _ = run_pipeline(tracked, TRACK_THEN_SPEED, scope=Scope(entries=[SEQ_C]))
    _quarantine(tracked, TRACK_THEN_SPEED, [SEQ_A], step="track")

    done = run_pipeline(tracked, TRACK_THEN_SPEED, scope=BOTH, allow_partial=True)

    report = _report(tracked, done.request_id)
    assert [outcome.state for outcome in done.outcomes] == ["cached", "cached"]
    assert report.verdict == "partial"
    assert _excluded(report) == {
        "track": [("seq_a", "track")],
        "speed": [("seq_a", "track")],
    }


def test_a_stalled_step_lists_the_entry_left_out(tracked: Dataset) -> None:
    """The entry that is left failed once and is not due yet."""
    _quarantine(tracked, TRACK_THEN_SPEED, [SEQ_A], step="track")
    planned = plan_pipeline(tracked, TRACK_THEN_SPEED).step("track")
    _ = FileFailureStore(tracked.base_dir).note_entry_failure(
        (planned.storage_name, planned.run_id or "", *SEQ_C), error="x"
    )
    request = submit_request(
        tracked, TRACK_THEN_SPEED, scope=BOTH, allow_partial=True
    ).request

    outcome = execute_step(tracked, request, "track")

    assert outcome.state == "stalled"
    report = request_status_wire(tracked.base_dir, request)
    assert _excluded(report)["track"] == [("seq_a", "track")]


def test_a_second_attempt_counts_the_entries_left_out_once(tracked: Dataset) -> None:
    _quarantine(tracked, TRACK_THEN_SPEED, [SEQ_A], step="track")
    request = submit_request(
        tracked, TRACK_THEN_SPEED, scope=BOTH, allow_partial=True
    ).request

    states = [execute_step(tracked, request, "track").state for _ in range(2)]

    track = request_status_wire(tracked.base_dir, request).steps[0]
    assert states == ["ran", "cached"]
    assert (track.entries_excluded, len(track.excluded_entries)) == (1, 1)


def test_a_resubmit_leaves_the_entry_out_until_its_record_is_removed(
    tracked: Dataset,
) -> None:
    _quarantine(tracked, TRACK_THEN_SPEED, [SEQ_A], step="track")
    _ = run_pipeline(tracked, TRACK_THEN_SPEED, scope=BOTH, allow_partial=True)

    again = run_pipeline(tracked, TRACK_THEN_SPEED, scope=BOTH, allow_partial=True)
    with pytest.raises(CoverageShortfall) as refused:
        _ = run_pipeline(tracked, TRACK_THEN_SPEED, scope=BOTH)
    planned = plan_pipeline(tracked, TRACK_THEN_SPEED).step("track")
    FileFailureStore(tracked.base_dir).clear_entry(
        (planned.storage_name, planned.run_id or "", *SEQ_A)
    )
    last = run_pipeline(tracked, TRACK_THEN_SPEED, scope=BOTH, allow_partial=True)

    assert _report(tracked, again.request_id).verdict == "partial"
    assert refused.value.reason == "coverage_shortfall"
    whole = _report(tracked, last.request_id)
    assert whole.verdict == "finished"
    assert [step.entries_excluded for step in whole.steps] == [0, 0]


@pytest.mark.parametrize("left_out", [[SEQ_A], QUARANTINED], ids=["some", "all"])
def test_a_probe_records_no_entry_left_out(
    tracked: Dataset, left_out: list[tuple[str, str]]
) -> None:
    _quarantine(tracked, TRACK_THEN_SPEED, left_out, step="track")
    request = submit_request(
        tracked, TRACK_THEN_SPEED, scope=BOTH, allow_partial=True
    ).request

    probe = execute_step(
        tracked,
        request,
        "track",
        subset=ProbeSubset(count=1),
        execution_id=new_execution_id(),
    )

    recorded = [
        event["ev"] for event in all_logged_events(tracked.base_dir, probe.execution_id)
    ]
    assert "finished" in recorded
    assert "entries_excluded" not in recorded


def test_a_step_lists_no_entry_outside_its_scope(tracked: Dataset) -> None:
    _quarantine(tracked, TRACK_THEN_SPEED, [SEQ_A], step="track")

    done = run_pipeline(
        tracked,
        TRACK_THEN_SPEED,
        scope=BOTH,
        step_scopes={"speed": Scope(entries=[SEQ_C])},
        allow_partial=True,
    )

    report = _report(tracked, done.request_id)
    assert _excluded(report) == {"track": [("seq_a", "track")], "speed": []}
    assert report.steps[1].outcome == "finished"


def test_an_entry_two_steps_left_out_names_the_first_in_plan_order(
    tracked: Dataset,
) -> None:
    """The later step recorded its exclusion first, as two workers can."""
    recipe = _steps(
        _tracking("left"),
        _tracking("right", doomed="absent"),
        _speed("left", "right"),
    )
    _quarantine(tracked, recipe, [SEQ_A], step="right")
    request = submit_request(tracked, recipe, scope=BOTH, allow_partial=True).request
    store = FileFailureStore(tracked.base_dir)

    _ = execute_step(tracked, request, "right")
    store.exclude(request.request_id, "left", [SEQ_A], execution_id="")
    for step_id in ("left", "speed"):
        _ = execute_step(tracked, request, step_id)

    assert _excluded(request_status_wire(tracked.base_dir, request)) == {
        "left": [("seq_a", "left")],
        "right": [("seq_a", "right")],
        "speed": [("seq_a", "left")],
    }


def test_an_output_without_its_row_leaves_a_step_complete_and_its_entry_listed(
    tracked: Dataset,
) -> None:
    """A run killed between a file and its row does not hold the entry.

    Nor does it in an inventory that the caller first read over every entry.
    """
    first = run_pipeline(tracked, TRACK_THEN_SPEED, scope=Scope(entries=[SEQ_C]))
    _quarantine(tracked, TRACK_THEN_SPEED, [SEQ_A], step="track")
    storage = plan_pipeline(tracked, TRACK_THEN_SPEED).step("speed").storage_name
    run_root = feature_run_root(tracked, storage, first.outcomes[1].run_id)
    _ = shutil.copyfile(run_root / "seq_c.parquet", run_root / "seq_a.parquet")

    planned = plan_pipeline(
        tracked, TRACK_THEN_SPEED, scope=BOTH, quarantined=[SEQ_A]
    ).step("speed")
    whole = InventoryCache(tracked)
    _ = whole.get(scope=BOTH)
    over_whole = plan_pipeline(
        tracked, TRACK_THEN_SPEED, scope=BOTH, quarantined=[SEQ_A], inventory=whole
    ).step("speed")
    done = run_pipeline(tracked, TRACK_THEN_SPEED, scope=BOTH, allow_partial=True)

    assert (planned.status, planned.held_exclusions) == ("complete", ())
    assert over_whole.held_exclusions == ()
    assert [outcome.state for outcome in done.outcomes] == ["cached", "cached"]
    assert _excluded(_report(tracked, done.request_id))["speed"] == [("seq_a", "track")]


def _resample(*after: str) -> Document:
    return {**SECOND_STEPS["resample-tracks"], "after": list(after)}


RESAMPLE_ALONE = _steps(_resample())
TRACK_THEN_RESAMPLE = _steps(_tracking(), _resample("track"))


@pytest.fixture
def plain(tmp_path: Path) -> Dataset:
    """Two track tables without a derived column, which a resampled table forbids."""
    dataset = make_dataset(tmp_path / "plain")
    for _, sequence in QUARANTINED:
        table = track_table("", sequence, n_ids=2)
        add_tracks_table(dataset, VARIANT, table, std_format="mosaic_v1")
    return dataset


def _rewrite_source(dataset: Dataset, sequence: str) -> None:
    """Write other positions into one source table, leaving its row as it is."""
    root = tracks_variant_root(dataset.get_root("tracks"), VARIANT)
    path = root / f"{sequence}.parquet"
    table = pd.read_parquet(path)
    table["X"] = table["X"] + 1.0
    _ = write_parquet_atomic(table, path)


def test_an_op_lists_the_entry_it_ran_without(plain: Dataset) -> None:
    _quarantine(
        plain, TRACK_THEN_RESAMPLE, [SEQ_A], step="track", tracks_run_id=VARIANT
    )

    done = run_pipeline(
        plain,
        TRACK_THEN_RESAMPLE,
        scope=BOTH,
        tracks_run_id=VARIANT,
        allow_partial=True,
    )

    report = _report(plain, done.request_id)
    assert [
        (outcome.state, outcome.covered, outcome.target) for outcome in done.outcomes
    ] == [("ran", 1, 1)] * 2
    assert _excluded(report)["second"] == [("seq_a", "track")]
    assert report.steps[1].outcome == "partial"


@pytest.mark.parametrize("stale", [True, False], ids=["stale", "current"])
def test_an_op_lists_an_entry_left_out_whose_table_is_stale(
    plain: Dataset, stale: bool
) -> None:
    """The stale table of an entry left out is no work of the step."""
    _ = run_pipeline(plain, RESAMPLE_ALONE, scope=BOTH)
    if stale:
        _rewrite_source(plain, "seq_a")
    _quarantine(
        plain, TRACK_THEN_RESAMPLE, [SEQ_A], step="track", tracks_run_id=VARIANT
    )

    planned = plan_pipeline(
        plain,
        TRACK_THEN_RESAMPLE,
        scope=BOTH,
        tracks_run_id=VARIANT,
        quarantined=[SEQ_A],
    ).step("second")
    done = run_pipeline(
        plain,
        TRACK_THEN_RESAMPLE,
        scope=BOTH,
        tracks_run_id=VARIANT,
        allow_partial=True,
    )

    assert (planned.status, planned.drift_work) == ("complete", ())
    assert planned.held_exclusions == (() if stale else (SEQ_A,))
    assert done.outcomes[1].state == "cached"
    second = _report(plain, done.request_id).steps[1]
    assert second.outcome == ("partial" if stale else "finished")
    assert [entry.key for entry in second.excluded_entries] == (
        ["seq_a"] if stale else []
    )


def test_an_op_short_of_an_entry_lists_a_stale_table_left_out(plain: Dataset) -> None:
    _ = run_pipeline(plain, RESAMPLE_ALONE, scope=Scope(entries=[SEQ_A]))
    _rewrite_source(plain, "seq_a")
    _quarantine(
        plain, TRACK_THEN_RESAMPLE, [SEQ_A], step="track", tracks_run_id=VARIANT
    )

    done = run_pipeline(
        plain,
        TRACK_THEN_RESAMPLE,
        scope=BOTH,
        tracks_run_id=VARIANT,
        allow_partial=True,
    )

    assert done.outcomes[1].state == "ran"
    assert _excluded(_report(plain, done.request_id))["second"] == [("seq_a", "track")]


@pytest.mark.parametrize("table", ["current", "stale", "absent"])
def test_an_op_lists_its_own_exclusion_unless_it_holds_a_current_table(
    plain: Dataset, table: str
) -> None:
    """An op is asked for its whole target, so a held entry can use up its attempts."""
    if table != "absent":
        _ = run_pipeline(plain, RESAMPLE_ALONE, scope=Scope(entries=[SEQ_A]))
    if table == "stale":
        _rewrite_source(plain, "seq_a")
    _quarantine(plain, RESAMPLE_ALONE, [SEQ_A], step="second")

    done = run_pipeline(plain, RESAMPLE_ALONE, scope=BOTH, allow_partial=True)

    report = _report(plain, done.request_id)
    listed = [] if table == "current" else [("seq_a", "second")]
    assert _excluded(report) == {"second": listed}
    assert report.verdict == ("partial" if listed else "finished")
