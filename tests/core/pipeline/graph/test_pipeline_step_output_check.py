"""A pipeline step is not answered from the cache while an entry fails its feature's check.

The feature here writes a flag beside each entry and accepts a cached entry only
while its flag exists. A complete step with a lost flag runs, renders the lost
entry and serves the rest, under the same run id.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.pipeline.graph import (
    CoverageShortfall,
    NamedSubset,
    ProbeSubset,
    StepOutcome,
    execute_step,
    submit_request,
)
from mosaic.core.pipeline.graph import output_check as output_check_module
from mosaic.core.pipeline.graph.step import SettleDeclined
from mosaic.core.pipeline.graph.subset import StepSubset
from mosaic.core.pipeline.index import feature_run_root
from mosaic.runlog import read_run, run_log_dir
from tests.helpers import (
    SidecarFeature,
    add_tracks_variant,
    chain_recipe,
    make_dataset,
    quarantine_entry,
    registered_features,
    sidecar_recipe,
)

VARIANT = "convert-trex.0.2-1111111111"
STORAGE = "test-sidecar-output__from__tracks"
SEQUENCES = ("seq_a", "seq_b", "seq_c")

RECIPE = sidecar_recipe()


@pytest.fixture(autouse=True)
def registered() -> Iterator[None]:
    """Put the side-car feature in the registry for one test."""
    SidecarFeature.computed.clear()
    with registered_features(SidecarFeature):
        yield


@pytest.fixture
def tracked(tmp_path: Path) -> Dataset:
    """Three tables of tracks, and nothing computed."""
    dataset = make_dataset(tmp_path / "tracked")
    add_tracks_variant(dataset, VARIANT, *SEQUENCES, std_format="mosaic_v1")
    return dataset


def _complete(dataset: Dataset) -> Path:
    """Run the step over every entry, and return its run root."""
    request = submit_request(dataset, RECIPE).request
    outcome = execute_step(dataset, request, "sidecar")
    assert outcome.state == "ran"
    SidecarFeature.computed.clear()
    return feature_run_root(dataset, STORAGE, outcome.run_id)


def _again(
    dataset: Dataset,
    *,
    overwrite: bool = False,
    subset: StepSubset | None = None,
    execution_id: str = "",
) -> StepOutcome:
    """The step's attempt under a new request over the same recipe."""
    request = submit_request(dataset, RECIPE).request
    return execute_step(
        dataset,
        request,
        "sidecar",
        overwrite=overwrite,
        subset=subset,
        execution_id=execution_id,
    )


def _modified(root: Path, *sequences: str) -> dict[str, float]:
    return {
        sequence: os.path.getmtime(root / f"{sequence}.parquet")
        for sequence in sequences
    }


def _cache_hit(dataset: Dataset, outcome: StepOutcome) -> bool:
    snapshot = read_run(run_log_dir(dataset.base_dir), outcome.execution_id)
    assert snapshot is not None
    return bool(snapshot["cache_hit"])


def test_a_complete_step_with_a_lost_flag_runs_and_restores_it(
    tracked: Dataset,
) -> None:
    root = _complete(tracked)
    before = _modified(root, "seq_a", "seq_c")
    (root / "seq_b.flag").unlink()

    outcome = _again(tracked)

    assert outcome.state == "ran"
    assert SidecarFeature.computed == ["seq_b"]
    assert (root / "seq_b.flag").exists()
    assert _modified(root, "seq_a", "seq_c") == before
    assert not _cache_hit(tracked, outcome)
    assert outcome.entries_asked == (("", "seq_b"),)
    assert _again(tracked).state == "cached"


def test_a_second_lost_parquet_is_computed_beside_the_lost_flag(
    tracked: Dataset,
) -> None:
    root = _complete(tracked)
    before = _modified(root, "seq_a")
    (root / "seq_b.flag").unlink()
    (root / "seq_c.parquet").unlink()

    outcome = _again(tracked)

    assert outcome.state == "ran"
    assert sorted(SidecarFeature.computed) == ["seq_b", "seq_c"]
    assert (root / "seq_c.parquet").exists()
    assert _modified(root, "seq_a") == before
    assert not _cache_hit(tracked, outcome)


def test_a_whole_step_stays_cached(tracked: Dataset) -> None:
    root = _complete(tracked)
    before = _modified(root, *SEQUENCES)

    outcome = _again(tracked)

    assert outcome.state == "cached"
    assert SidecarFeature.computed == []
    assert _modified(root, *SEQUENCES) == before


def test_overwrite_computes_every_entry(tracked: Dataset) -> None:
    root = _complete(tracked)
    (root / "seq_b.flag").unlink()

    outcome = _again(tracked, overwrite=True)

    assert outcome.state == "ran"
    assert sorted(SidecarFeature.computed) == list(SEQUENCES)


def test_a_feature_without_a_validator_is_never_built_for_the_check(
    tracked: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    recipe = chain_recipe()
    request = submit_request(tracked, recipe).request
    assert execute_step(tracked, request, "speed").state == "ran"

    def refuse(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("a feature without check_output was built")

    monkeypatch.setattr(output_check_module, "build_step_feature", refuse)

    again = submit_request(tracked, recipe).request
    assert execute_step(tracked, again, "speed").state == "cached"


def test_a_probe_on_a_complete_step_computes_the_failing_entry_only(
    tracked: Dataset,
) -> None:
    root = _complete(tracked)
    (root / "seq_c.flag").unlink()

    outcome = _again(tracked, subset=ProbeSubset(count=3), execution_id="probe")

    assert outcome.subset == "probe"
    assert outcome.entries_asked == (("", "seq_c"),)
    assert SidecarFeature.computed == ["seq_c"]


def test_a_named_subset_renders_its_failing_entry_and_serves_its_whole_one(
    tracked: Dataset,
) -> None:
    root = _complete(tracked)
    (root / "seq_a.flag").unlink()
    before = _modified(root, "seq_b")

    outcome = _again(
        tracked,
        subset=NamedSubset(entries=(("", "seq_a"), ("", "seq_b"))),
        execution_id="named",
    )

    assert outcome.state == "ran"
    assert SidecarFeature.computed == ["seq_a"]
    assert _modified(root, "seq_b") == before


def test_a_named_subset_of_whole_entries_is_answered_from_the_cache(
    tracked: Dataset,
) -> None:
    root = _complete(tracked)
    (root / "seq_a.flag").unlink()

    outcome = _again(
        tracked, subset=NamedSubset(entries=(("", "seq_b"),)), execution_id="named"
    )

    assert outcome.state == "cached"
    assert SidecarFeature.computed == []


def test_a_settle_only_attempt_on_a_failing_step_declines_and_writes_nothing(
    tracked: Dataset,
) -> None:
    root = _complete(tracked)
    (root / "seq_b.flag").unlink()
    request = submit_request(tracked, RECIPE).request

    with pytest.raises(SettleDeclined) as declined:
        _ = execute_step(tracked, request, "sidecar", settle_only=True)

    assert declined.value.reason == "would_compute"
    assert not (root / "seq_b.flag").exists()
    assert SidecarFeature.computed == []


def _quarantined(dataset: Dataset, sequence: str) -> Entry:
    quarantine_entry(dataset, RECIPE, "sidecar", sequence)
    return "", sequence


def test_a_quarantined_failing_entry_is_not_asked_for_again(
    tracked: Dataset,
) -> None:
    root = _complete(tracked)
    (root / "seq_b.flag").unlink()
    (root / "seq_c.flag").unlink()
    _ = _quarantined(tracked, "seq_b")
    request = submit_request(tracked, RECIPE).request.model_copy(
        update={"allow_partial": True}
    )

    outcome = execute_step(tracked, request, "sidecar")

    assert outcome.state == "ran"
    assert SidecarFeature.computed == ["seq_c"]
    assert not (root / "seq_b.flag").exists()


def test_a_step_whose_only_failing_entry_is_quarantined_is_served_with_allow_partial(
    tracked: Dataset,
) -> None:
    root = _complete(tracked)
    (root / "seq_b.flag").unlink()
    _ = _quarantined(tracked, "seq_b")
    request = submit_request(tracked, RECIPE).request.model_copy(
        update={"allow_partial": True}
    )

    outcome = execute_step(tracked, request, "sidecar")

    assert outcome.state == "cached"
    assert SidecarFeature.computed == []


def test_a_step_whose_only_failing_entry_is_quarantined_refuses_without_allow_partial(
    tracked: Dataset,
) -> None:
    root = _complete(tracked)
    (root / "seq_b.flag").unlink()
    _ = _quarantined(tracked, "seq_b")
    request = submit_request(tracked, RECIPE).request

    with pytest.raises(CoverageShortfall):
        _ = execute_step(tracked, request, "sidecar")
