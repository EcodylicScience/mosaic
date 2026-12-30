"""A step reference in the params field that names an op's tracks.

The field takes the tracks variant that the named step writes. It is a different
identifier from the step's run id wherever the step is not a tracker.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Final

import pytest
from pydantic import TypeAdapter

from mosaic.core.arenas import ArenaLayout
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.graph import (
    IdentityUnresolved,
    Recipe,
    ResolvedStep,
    plan_pipeline,
    resolve_step_spec,
    run_pipeline,
    validation_report,
)
from mosaic.core.pipeline.graph.step_preflight import CoverageShortfall
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.tracking import register_ops
from tests.helpers import (
    TREX_STEP,
    install_fake_trex,
    make_dataset,
    minimal_op_params,
    recipe_of,
    write_media_index,
)

register_ops()

TRACKS_FIELDS: Final = {
    "assign-arenas": "source_tracks_run_id",
    "assign-identities": "source_tracks_run_id",
    "convert-labels": "tracks_run_id",
    "resample-tracks": "source_tracks_run_id",
    "select-frames": "source_tracks_run_id",
}
"""The field of each op that names the tracks it reads."""

_PARAMS: Final = TypeAdapter(dict[str, JsonValue])

UPSTREAM_KINDS: Final = ("assign-arenas", "trex", "resample-tracks")


def _op(
    step_id: str, kind: str, params: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    return {"id": step_id, "type": "op", "kind": kind, "params": dict(params)}


def _minimal(kind: str) -> dict[str, JsonValue]:
    return _PARAMS.validate_python(minimal_op_params(kind))


def _reading(kind: str, upstream: str) -> dict[str, JsonValue]:
    """A step of *kind* that reads the tracks of the step *upstream*."""
    params = _minimal(kind)
    params[TRACKS_FIELDS[kind]] = {"step": upstream}
    return _op("reader", kind, params)


def _resolved_params(kind: str, upstream: ResolvedStep) -> Mapping[str, JsonValue]:
    recipe = recipe_of(TREX_STEP, _reading(kind, "trex"))
    spec = resolve_step_spec(recipe, "reader", {"trex": upstream})
    return spec.params


@pytest.mark.parametrize("producer", UPSTREAM_KINDS)
@pytest.mark.parametrize("kind", sorted(TRACKS_FIELDS))
def test_a_reference_to_tracks_gives_the_variant_and_not_the_run(
    kind: str, producer: str
) -> None:
    upstream = ResolvedStep(
        step_id="trex",
        run_id=f"{producer}.0.1-1111111111",
        tracks_variant=f"{producer}.0.1-2222222222",
    )

    params = _resolved_params(kind, upstream)

    assert params[TRACKS_FIELDS[kind]] == upstream.tracks_variant


@pytest.mark.parametrize("kind", sorted(TRACKS_FIELDS))
def test_a_reference_to_a_step_without_an_identity_stays_as_written(
    kind: str,
) -> None:
    upstream = ResolvedStep(step_id="trex", run_id=None)

    params = _resolved_params(kind, upstream)

    assert params[TRACKS_FIELDS[kind]] == {"step": "trex"}


def test_a_step_below_one_without_an_identity_waits(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path / "media")
    write_media_index(dataset, ["vid1"], uids={"vid1": "uuid-1"})
    recipe = recipe_of(
        TREX_STEP,
        _op("arenas", "assign-arenas", {"source_tracks_run_id": {"step": "trex"}}),
        _op(
            "resample",
            "resample-tracks",
            {"target_fps": 15, "source_tracks_run_id": {"step": "arenas"}},
        ),
    )

    plan = plan_pipeline(dataset, recipe)

    assert plan.step("arenas").run_id is None
    resample = plan.step("resample")
    assert resample.run_id is None
    assert isinstance(resample.reason, IdentityUnresolved)
    assert resample.spec.params["source_tracks_run_id"] == {"step": "arenas"}


@pytest.mark.parametrize("producer", ["speed", "train"])
@pytest.mark.parametrize("kind", sorted(TRACKS_FIELDS))
def test_a_reference_to_a_step_without_tracks_is_refused_once(
    kind: str, producer: str
) -> None:
    steps: dict[str, Mapping[str, JsonValue]] = {
        "speed": {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
        },
        "train": _op("train", "train-pose", _minimal("train-pose")),
    }

    report = validation_report({"steps": [steps[producer], _reading(kind, producer)]})

    found = [(problem.step, problem.where) for problem in report.problems]
    assert found == [("reader", f"params.{TRACKS_FIELDS[kind]}")]
    assert "writes no tracks variant" in report.problems[0].message
    assert "--tracks-run-id" not in report.problems[0].message


@pytest.mark.parametrize("kind", ["trex", "infer-pose"])
def test_a_reference_to_a_step_with_conversion_off_is_no_problem(
    tmp_path: Path, kind: str
) -> None:
    """The step plans a variant, whose tables an earlier run may have written."""
    dataset = make_dataset(tmp_path / "media")
    write_media_index(dataset, ["vid1"], uids={"vid1": "uuid-1"})
    params = _minimal(kind)
    if kind == "infer-pose":
        model = tmp_path / "best.pt"
        _ = model.write_bytes(b"weights")
        params["model"] = str(model)
    params["convert_to_tracks"] = False
    recipe = recipe_of(
        _op("producer", kind, params),
        _op(
            "resample",
            "resample-tracks",
            {"target_fps": 15, "source_tracks_run_id": {"step": "producer"}},
        ),
    )

    plan = plan_pipeline(dataset, recipe)

    assert plan.problems == ()
    variant = plan.step("producer").tracks_variant
    assert variant
    assert plan.step("resample").spec.params["source_tracks_run_id"] == variant


ARENA_CHAIN: Final[tuple[Mapping[str, JsonValue], ...]] = (
    TREX_STEP,
    _op("arenas", "assign-arenas", {"source_tracks_run_id": {"step": "trex"}}),
    _op(
        "resample",
        "resample-tracks",
        {"target_fps": 15, "source_tracks_run_id": {"step": "arenas"}},
    ),
    {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "tracks": {"step": "resample"},
    },
)


@pytest.mark.tracker
def test_a_recipe_through_arenas_and_a_resampling_runs_to_its_feature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each step's plan before it runs gives the ids that the run gives."""
    _ = install_fake_trex(monkeypatch)
    dataset = make_dataset(tmp_path / "media")
    write_media_index(dataset, ["vid1"], uids={"vid1": "uuid-1"})
    _ = dataset.set_arena_layout(
        ArenaLayout.grid(xs=(0, 50), ys=(0, 50), capacity=None),
        group="",
        sequence="vid1",
    )
    ids = [str(step["id"]) for step in ARENA_CHAIN]
    planned: dict[str, tuple[str | None, str]] = {}

    for count, step_id in enumerate(ids, start=1):
        before = plan_pipeline(dataset, recipe_of(*ARENA_CHAIN)).step(step_id)
        planned[step_id] = (before.run_id, before.tracks_variant)
        done = run_pipeline(dataset, recipe_of(*ARENA_CHAIN[:count]))
        assert done.outcomes[-1].state == "ran"
        assert done.outcomes[-1].run_id == before.run_id

    after = plan_pipeline(dataset, Recipe.model_validate({"steps": ARENA_CHAIN}))
    assert planned == {
        step_id: (after.step(step_id).run_id, after.step(step_id).tracks_variant)
        for step_id in ids
    }
    assert all(run_id for run_id, _ in planned.values())
    assert after.step("resample").spec.params["source_tracks_run_id"] == (
        after.step("arenas").tracks_variant
    )


@pytest.mark.tracker
def test_a_plan_gives_a_resampling_and_the_step_below_it_their_ids_before_tracks_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first plan of the whole chain gives the ids that the run gives."""
    _ = install_fake_trex(monkeypatch)
    dataset = make_dataset(tmp_path / "media")
    write_media_index(dataset, ["vid1"], uids={"vid1": "uuid-1"})
    chain = recipe_of(
        TREX_STEP,
        _op(
            "resample",
            "resample-tracks",
            {"target_fps": 15, "source_tracks_run_id": {"step": "trex"}},
        ),
        {
            "id": "speed",
            "type": "feature",
            "feature": "speed-angvel",
            "inputs": ["tracks"],
            "tracks": {"step": "resample"},
        },
    )
    before = plan_pipeline(dataset, chain)

    done = run_pipeline(dataset, chain)

    assert [outcome.state for outcome in done.outcomes] == ["ran", "ran", "ran"]
    planned = [step.run_id for step in before.steps]
    assert all(planned)
    assert [outcome.run_id for outcome in done.outcomes] == planned


@pytest.mark.tracker
def test_a_resampling_below_a_tracker_with_conversion_off_does_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = install_fake_trex(monkeypatch)
    dataset = make_dataset(tmp_path / "media")
    write_media_index(dataset, ["vid1"], uids={"vid1": "uuid-1"})
    params = {**_minimal("trex"), "convert_to_tracks": False}
    recipe = recipe_of(
        _op("producer", "trex", params),
        _op(
            "resample",
            "resample-tracks",
            {"target_fps": 15, "source_tracks_run_id": {"step": "producer"}},
        ),
    )

    with pytest.raises(CoverageShortfall, match="step 'producer'"):
        _ = run_pipeline(dataset, recipe)

    index = read_tracks_index(dataset)
    assert index.empty or "resample-tracks" not in set(index["producer"])
