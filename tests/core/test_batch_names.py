"""The batches of a sized step's own work: its work rounds and its probes.

mosaic-queue places a step's work in rounds, each recording into the batch
``<step>.w<round>``, and measures it with a probe and a re-probe, each recording into
the batch of its own execution id. The step's own attempt tells those batches from its
parents' by the names here.
"""

from __future__ import annotations

import pytest

from mosaic.runlog import (
    derived_execution_id,
    is_probe_batch_of,
    is_work_round_of,
    probe_batch,
    work_round_batch,
)

STEP = "01K8STEP000000000000000001"
OTHER = "01K8STEP000000000000000002"


def test_a_work_round_batch_is_the_step_and_the_round() -> None:
    assert work_round_batch(STEP, 3) == f"{STEP}.w3"


@pytest.mark.parametrize("round_number", [1, 2, 10, 123])
def test_a_work_round_is_recognized_for_its_own_step(round_number: int) -> None:
    assert is_work_round_of(work_round_batch(STEP, round_number), STEP)


@pytest.mark.parametrize(
    "batch",
    [
        STEP,
        f"{STEP}.w",
        f"{STEP}.w1a",
        f"{STEP}.w-1",
        f"{STEP}.w01",
        f"{STEP}.w1.w1",
        f"{STEP}.p1",
        f"{STEP}x.w1",
        "array-7001",
        "",
    ],
)
def test_a_name_that_is_not_a_round_of_the_step_is_not_recognized(batch: str) -> None:
    assert not is_work_round_of(batch, STEP)


def test_the_round_of_another_step_is_not_recognized() -> None:
    assert not is_work_round_of(work_round_batch(OTHER, 1), STEP)


def test_a_probe_batch_is_the_derived_id_of_the_probe() -> None:
    assert probe_batch(STEP, 1) == derived_execution_id(STEP, "probe", 1)


def test_the_probe_and_the_reprobe_are_recognized_for_their_own_step() -> None:
    assert is_probe_batch_of(probe_batch(STEP, 1), STEP)
    assert is_probe_batch_of(probe_batch(STEP, 2), STEP)


def test_other_batches_are_not_probes_of_the_step() -> None:
    assert not is_probe_batch_of(probe_batch(OTHER, 1), STEP)
    assert not is_probe_batch_of(probe_batch(STEP, 3), STEP)
    assert not is_probe_batch_of(work_round_batch(STEP, 1), STEP)
    assert not is_probe_batch_of(derived_execution_id(STEP, "commit", 1), STEP)
