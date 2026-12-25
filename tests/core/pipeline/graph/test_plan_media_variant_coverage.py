"""A ``preprocess`` step covers an entry when every camera of it is written.

The cameras an entry owes are the ones that the media index lists for it. An entry
with some of them written is short, and the step reads ``partial``: a run of the step
adds the others. A step below it runs on what is there once one entry of the scope is
whole. With no whole entry it runs only under ``allow_partial``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pytest
from mosaic_media.transcode import TranscodeError

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import preprocess
from mosaic.core.pipeline.graph import (
    CoverageShort,
    DepsIncomplete,
    PipelineRun,
    Plan,
    Recipe,
    StepRefused,
    plan_pipeline,
    preflight,
    run_pipeline,
)
from mosaic.core.pipeline.preprocess import PreprocessParams, VariantWriter
from mosaic.core.pipeline.preprocess_index import media_variant_rows
from mosaic.core.pipeline.preprocess_layout import media_variant_path
from mosaic.core.scope import Scope
from tests.helpers import (
    MediaClip,
    add_media_variant,
    camera_variant_file,
    finish_media_variant,
    keep_first_camera_of_variant,
    make_dataset,
    write_media_index,
    write_two_camera_entry,
)

type Step = dict[str, object]

_GRAYSCALE: Final[Step] = {"step": "grayscale"}
_WIDE_CROP: Final[Step] = {"step": "crop", "x": 16, "y": 8, "width": 48, "height": 32}
"""A crop that the clip of ``left`` holds and a 32 pixel wide clip of ``right`` does not."""

_S: Final = Scope(entries=[("", "s")])


def _recipe(step: Step = _GRAYSCALE) -> Recipe:
    """A variant ``pre`` of *step*, and a variant ``below`` that reads it."""
    return Recipe.model_validate(
        {
            "steps": [
                {
                    "id": "pre",
                    "type": "op",
                    "kind": "preprocess",
                    "params": {"steps": [step]},
                },
                {
                    "id": "below",
                    "type": "op",
                    "kind": "preprocess",
                    "params": {
                        "steps": [{"step": "decimate", "every": 2}],
                        "media": {"step": "pre"},
                    },
                },
            ]
        }
    )


def _variant_of(plan: Plan, step_id: str) -> str:
    run_id = plan.step(step_id).run_id
    assert run_id is not None
    return run_id


# --- the plan ------------------------------------------------------------------


@pytest.fixture
def indexed(tmp_path: Path) -> Dataset:
    """A dataset whose media index lists ``left`` and ``right`` for ``s`` and ``t``."""
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds,
        [
            MediaClip(
                sequence=sequence, camera=camera, filename=f"{sequence}-{camera}.mp4"
            )
            for sequence in ("s", "t")
            for camera in ("left", "right")
        ],
    )
    return ds


def _write(ds: Dataset, run_id: str, *written: tuple[str, str]) -> None:
    """Record a finished variant that holds each ``(sequence, camera)`` of *written*."""
    for sequence, camera in written:
        _ = add_media_variant(ds, run_id, sequence, camera=camera)
    finish_media_variant(ds, run_id)


def test_an_entry_is_covered_once_each_of_its_cameras_is_written(
    indexed: Dataset,
) -> None:
    variant = _variant_of(plan_pipeline(indexed, _recipe(), scope=_S), "pre")
    _write(indexed, variant, ("s", "left"))

    short = plan_pipeline(indexed, _recipe(), scope=_S)
    _write(indexed, variant, ("s", "right"))
    whole = plan_pipeline(indexed, _recipe(), scope=_S)

    assert short.step("pre").status == "partial"
    assert short.step("pre").coverage.covered == frozenset()
    assert short.step("pre").reason == CoverageShort(
        covered=0, target=1, missing=(("", "s"),)
    )
    assert short.step("below").reason == DepsIncomplete(blocking=("pre",))
    assert whole.step("pre").status == "complete"
    assert whole.step("pre").coverage.covered == frozenset({("", "s")})
    assert whole.step("below").reason is None


def test_a_partly_written_entry_outside_the_scope_leaves_the_step_complete(
    indexed: Dataset,
) -> None:
    both = Scope(entries=[("", "s"), ("", "t")])
    variant = _variant_of(plan_pipeline(indexed, _recipe(), scope=both), "pre")
    _write(indexed, variant, ("s", "left"), ("s", "right"), ("t", "left"))

    narrowed = plan_pipeline(indexed, _recipe(), scope=_S).step("pre")
    whole = plan_pipeline(indexed, _recipe(), scope=both).step("pre")

    assert narrowed.status == "complete"
    assert whole.status == "partial"
    assert whole.coverage.missing == frozenset({("", "t")})


@pytest.mark.parametrize(
    ("rows", "files", "held"),
    [
        (("left", "right"), (), True),
        (("left",), (), False),
        (("left",), ("right",), False),
        ((), ("left", "right"), False),
    ],
    ids=["whole", "one-camera", "one-camera-without-its-row", "files-without-rows"],
)
def test_a_variant_holds_a_quarantined_entry_once_each_camera_has_its_row(
    indexed: Dataset, rows: tuple[str, ...], files: tuple[str, ...], held: bool
) -> None:
    """Whatever the variant has of the entry, the step's status is that of the others."""
    both = Scope(entries=[("", "s"), ("", "t")])
    variant = _variant_of(plan_pipeline(indexed, _recipe(), scope=both), "pre")
    written = [("t", camera) for camera in rows]
    _write(indexed, variant, ("s", "left"), ("s", "right"), *written)
    for camera in files:
        path = media_variant_path(indexed, variant, "", "t", camera)
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_bytes(b"variant")

    plan = plan_pipeline(indexed, _recipe(), scope=both, quarantined=[("", "t")])

    left_out = (("", "t"),)
    pre, below = plan.step("pre"), plan.step("below")
    assert (pre.status, pre.coverage.target) == ("complete", {("", "s")})
    assert pre.excluded_entries == left_out
    assert pre.held_exclusions == (left_out if held else ())
    assert (below.excluded_entries, below.held_exclusions) == (left_out, ())


def test_a_chained_variant_owes_each_camera_too(indexed: Dataset) -> None:
    plan = plan_pipeline(indexed, _recipe(), scope=_S)
    _write(indexed, _variant_of(plan, "pre"), ("s", "left"), ("s", "right"))
    _write(indexed, _variant_of(plan, "below"), ("s", "left"))

    again = plan_pipeline(indexed, _recipe(), scope=_S)

    assert again.step("pre").status == "complete"
    assert again.step("below").status == "partial"


def test_a_step_below_a_partly_written_entry_needs_allow_partial(
    indexed: Dataset,
) -> None:
    variant = _variant_of(plan_pipeline(indexed, _recipe(), scope=_S), "pre")
    _write(indexed, variant, ("s", "left"))
    plan = plan_pipeline(indexed, _recipe(), scope=_S)

    with pytest.raises(StepRefused) as refused:
        preflight(indexed, plan, "below")
    preflight(indexed, plan, "below", allow_partial=True)

    assert refused.value.reason == "coverage_shortfall"


def test_a_variant_that_holds_no_camera_of_the_scope_is_an_empty_upstream(
    indexed: Dataset,
) -> None:
    """``allow_partial`` does not answer a parent with nothing to read."""
    variant = _variant_of(plan_pipeline(indexed, _recipe(), scope=_S), "pre")
    _write(indexed, variant, ("t", "left"))
    plan = plan_pipeline(indexed, _recipe(), scope=_S)

    with pytest.raises(StepRefused) as refused:
        preflight(indexed, plan, "below", allow_partial=True)

    assert plan.step("pre").status == "absent"
    assert refused.value.reason == "upstream_empty"


# --- the run -------------------------------------------------------------------


def _fail_right(monkeypatch: pytest.MonkeyPatch, *, of: str = "") -> None:
    """Fail the encode of each variant file of ``right``, of the entry *of* if given."""
    real = preprocess.open_variant_writer

    def fail(
        params: PreprocessParams, path: Path, width: int, height: int, fps: float
    ) -> VariantWriter:
        if ".right." in path.name and of in ("", path.parent.name):
            raise TranscodeError("the encoder failed")
        return real(params, path, width, height, fps)

    monkeypatch.setattr(preprocess, "open_variant_writer", fail)


def _states(run: PipelineRun) -> dict[str, str]:
    return {outcome.step_id: outcome.state for outcome in run.outcomes}


def _cameras(ds: Dataset, run_id: str) -> set[str]:
    return {camera for _, _, camera in media_variant_rows(ds, run_id)}


@pytest.mark.media
def test_a_run_adds_the_camera_that_an_existing_variant_lacks(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds)
    variant = _variant_of(plan_pipeline(ds, _recipe(), scope=_S), "pre")
    _ = run_pipeline(ds, _recipe(), scope=_S)
    keep_first_camera_of_variant(ds, variant)
    left = camera_variant_file(ds, variant, "left")
    before = (left.read_bytes(), left.stat().st_mtime_ns, left.stat().st_ino)
    row = media_variant_rows(ds, variant)[("", "s", "left")]

    short = plan_pipeline(ds, _recipe(), scope=_S)
    adding = run_pipeline(ds, _recipe(), scope=_S)
    again = run_pipeline(ds, _recipe(), scope=_S)

    assert short.step("pre").status == "partial"
    assert _states(adding)["pre"] == "ran"
    assert _cameras(ds, variant) == {"left", "right"}
    assert (left.read_bytes(), left.stat().st_mtime_ns, left.stat().st_ino) == before
    assert media_variant_rows(ds, variant)[("", "s", "left")] == row
    assert _states(again) == {"pre": "cached", "below": "cached"}


@pytest.mark.media
def test_a_camera_whose_encode_failed_is_encoded_by_the_next_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds)
    with monkeypatch.context() as failing:
        _fail_right(failing)
        with pytest.raises(StepRefused) as blocked:
            _ = run_pipeline(ds, _recipe(), scope=_S)
    variant = _variant_of(short := plan_pipeline(ds, _recipe(), scope=_S), "pre")
    held = _cameras(ds, variant)

    resubmitted = run_pipeline(ds, _recipe(), scope=_S)

    assert blocked.value.reason == "coverage_shortfall"
    assert short.step("pre").status == "partial"
    assert held == {"left"}
    assert _states(resubmitted) == {"pre": "ran", "below": "ran"}
    assert _cameras(ds, variant) == {"left", "right"}


@pytest.mark.media
@pytest.mark.parametrize("cause", ["failed encode", "unfit recipe"])
def test_a_step_below_a_lost_camera_runs_only_under_allow_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    """The first attempt wrote one camera of two, which is progress and no stall.

    The attempt after it writes nothing new, so it is a stall.
    """
    ds = make_dataset(tmp_path / "ds")
    unfit = cause == "unfit recipe"
    write_two_camera_entry(ds, right_width=32 if unfit else 64)
    recipe = _recipe(_WIDE_CROP if unfit else _GRAYSCALE)
    if not unfit:
        _fail_right(monkeypatch)

    with pytest.raises(StepRefused) as blocked:
        _ = run_pipeline(ds, recipe, scope=_S)
    below = _variant_of(plan_pipeline(ds, recipe, scope=_S), "below")
    held = _cameras(ds, below)
    allowed = run_pipeline(ds, recipe, scope=_S, allow_partial=True)

    assert (blocked.value.reason, blocked.value.step_id) == (
        "coverage_shortfall",
        "below",
    )
    assert held == set()
    assert _states(allowed) == {"pre": "stalled", "below": "ran"}
    assert _cameras(ds, below) == {"left"}


@pytest.mark.media
def test_one_whole_entry_lets_a_step_below_run_without_allow_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``s`` is written whole and ``t`` in part. The first submission runs ``below``."""
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds, sequences=("s", "t"))
    _fail_right(monkeypatch, of="t")
    both = Scope(entries=[("", "s"), ("", "t")])

    run = run_pipeline(ds, _recipe(), scope=both)

    assert _states(run) == {"pre": "ran", "below": "ran"}
    below = _variant_of(plan_pipeline(ds, _recipe(), scope=both), "below")
    assert set(media_variant_rows(ds, below)) == {
        ("", "s", "left"),
        ("", "s", "right"),
        ("", "t", "left"),
    }


@pytest.mark.media
def test_an_attempt_that_writes_one_camera_of_two_did_not_stall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds)
    _fail_right(monkeypatch)

    run = run_pipeline(ds, _recipe(), scope=_S, allow_partial=True)

    assert _states(run) == {"pre": "ran", "below": "ran"}
    (pre, _) = run.outcomes
    assert (pre.covered, pre.target) == (0, 1)
