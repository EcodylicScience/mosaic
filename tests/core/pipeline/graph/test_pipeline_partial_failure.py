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
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.graph import (
    QUARANTINE_AFTER,
    CoverageShortfall,
    FileFailureStore,
    Recipe,
    entry_errors_wire,
    execute_step,
    plan_pipeline,
    submit_request,
)
from mosaic.core.pipeline.graph.step_preflight import refuse_shortfall
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    InputStream,
    TrackInput,
)
from mosaic.core.params import Params
from mosaic.core.scope import Scope
from mosaic.runlog import read_run, run_log_dir
from tests.helpers import (
    SPEED_OF_CONVERTED_STEP,
    add_tracks_variant,
    CONVERT_TRACKS_STEP,
    calms21_dataset,
    fail_calms21_sequence,
    make_dataset,
    registered_features,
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
