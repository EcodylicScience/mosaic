"""A reader of one camera fails only on the media of the camera that it reads.

A camera that needs an analysis transcode cannot be routed. A tracker or an
``infer-*`` run chooses its camera first, so the other cameras of an entry never
block or fail it. The run, the prerequisites plan and the pipeline plan answer
alike for every entry. ``preprocess`` and ``extract-frames`` read every camera.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.media.facts_columns import AnalysisDerivativeMissingError
from mosaic.core.pipeline.graph.plan import plan_pipeline
from mosaic.core.pipeline.graph.model import Recipe
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.media_input import MediaInputParams
from mosaic.core.pipeline.ops import OPS, run_op
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from mosaic.tracking.common.scope import resolve_work_items
from mosaic.tracking.prerequisites import plan_prerequisites
from tests.helpers import (
    TRACKER_RUNS,
    MediaClip,
    entry_error_reasons,
    install_fake_pose_inference,
    logged_events,
    make_dataset,
    set_tracks_cell,
    write_media_index,
)

_ATTEMPT = "exec-camera-routing"

_UNREADABLE = 90
"""A rotation, which requires an analysis transcode."""


def _clip(
    sequence: str, camera: str = "", *, rotation: int = 0, group: str = "g"
) -> MediaClip:
    name = f"{group}-{sequence}-{camera}.mp4"
    return MediaClip(
        group=group,
        sequence=sequence,
        camera=camera,
        filename=name,
        video_uuid=name,
        rotation=rotation,
    )


_CLIPS = [
    _clip("both", "cam0"),
    _clip("both", "cam1"),
    _clip("half", "cam0"),
    _clip("half", "cam1", rotation=_UNREADABLE),
    _clip("lone", "cam1", rotation=_UNREADABLE),
    _clip("raw", rotation=_UNREADABLE),
    _clip("solo"),
    # Both write by the key ``a__b__c``, which ("a", "b__c") owns.
    _clip("b__c", group="a"),
    _clip("c", group="a__b"),
]

_BOTH: Entry = ("g", "both")
_HALF: Entry = ("g", "half")
_LONE: Entry = ("g", "lone")
_RAW: Entry = ("g", "raw")
_SOLO: Entry = ("g", "solo")
_OWNER: Entry = ("a", "b__c")
_SHARED: Entry = ("a__b", "c")
_ENTRIES: list[Entry] = sorted([_BOTH, _HALF, _LONE, _RAW, _SOLO, _OWNER, _SHARED])

_REQUIRED = "camera_required"
_ABSENT = "camera_absent"
_TRANSCODE = "needs_analysis_transcode"
_NO_MEDIA = "no_media"


@dataclass(frozen=True)
class _Case:
    """What each entry of the dataset comes to for one camera and scope.

    An entry in neither field is one that the run leaves out.
    """

    camera: str
    scoped: bool
    written: tuple[Entry, ...]
    refused: dict[Entry, str]


_UNSET: dict[Entry, str] = {
    _BOTH: _REQUIRED,
    _HALF: _REQUIRED,
    _LONE: _TRANSCODE,
    _RAW: _TRANSCODE,
    _SHARED: _NO_MEDIA,
}
_CAM1_BROKEN: dict[Entry, str] = {
    _HALF: _TRANSCODE,
    _LONE: _TRANSCODE,
    _SHARED: _NO_MEDIA,
}

_CASES = [
    _Case("", True, (_OWNER, _SOLO), _UNSET),
    _Case("", False, (_OWNER, _SOLO), _UNSET),
    _Case(
        "cam0",
        True,
        (_BOTH, _HALF),
        {
            _LONE: _ABSENT,
            _RAW: _ABSENT,
            _SOLO: _ABSENT,
            _OWNER: _ABSENT,
            _SHARED: _NO_MEDIA,
        },
    ),
    _Case("cam0", False, (_BOTH, _HALF), {_SHARED: _NO_MEDIA}),
    _Case(
        "cam1",
        True,
        (_BOTH,),
        {**_CAM1_BROKEN, _RAW: _ABSENT, _SOLO: _ABSENT, _OWNER: _ABSENT},
    ),
    _Case("cam1", False, (_BOTH,), _CAM1_BROKEN),
]


def _case_id(case: _Case) -> str:
    return f"{case.camera or 'unset'}-{'scoped' if case.scoped else 'unscoped'}"


@pytest.fixture(autouse=True)
def no_held_records() -> None:
    """Start each test with no record held by this process."""
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    dataset = make_dataset(tmp_path / "ds")
    write_media_index(dataset, _CLIPS)
    return dataset


@pytest.fixture(params=["trex", "infer-pose"])
def op(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> tuple[str, dict[str, JsonValue]]:
    """A tracker and an inference op, with the params that run each."""
    kind: str = request.param
    if kind == "infer-pose":
        _ = install_fake_pose_inference(monkeypatch)
        model = tmp_path / "m.pt"
        _ = model.write_bytes(b"weights")
        return kind, {"model": str(model)}
    install, params = TRACKER_RUNS[kind]
    _ = install(monkeypatch)
    return kind, params(tmp_path)


def _with_camera(params: dict[str, JsonValue], camera: str) -> dict[str, JsonValue]:
    return {**params, "camera": camera} if camera else dict(params)


def _named(reasons: dict[str, str]) -> dict[str, str]:
    """Return *reasons* without the key that two entries write by."""
    return {key: reason for key, reason in reasons.items() if key != "a__b__c"}


@pytest.mark.parametrize("case", _CASES, ids=_case_id)
def test_a_run_reads_and_refuses_each_entry_by_the_camera_it_reads(
    ds: Dataset, op: tuple[str, dict[str, JsonValue]], case: _Case
) -> None:
    kind, params = op
    scope = Scope(entries=_ENTRIES) if case.scoped else None

    _ = run_op(
        ds,
        kind,
        _with_camera(params, case.camera),
        scope=scope,
        execution_id=_ATTEMPT,
    )

    table = read_tracks_index(ds)
    written = sorted(zip(table["group"], table["sequence"], strict=True))
    assert written == sorted(case.written)
    # A run-log records no reason for a routing error or a shared key.
    reasons = {_REQUIRED: _REQUIRED, _ABSENT: _ABSENT}
    assert _named(entry_error_reasons(ds.base_dir, _ATTEMPT)) == _named(
        {
            f"{group}__{sequence}": reasons.get(cause, "")
            for (group, sequence), cause in case.refused.items()
        }
    )


@pytest.mark.parametrize("case", _CASES, ids=_case_id)
def test_a_prerequisites_plan_answers_as_the_run_does(
    ds: Dataset, op: tuple[str, dict[str, JsonValue]], case: _Case
) -> None:
    kind, params = op

    plan = plan_prerequisites(
        ds,
        kind,
        _with_camera(params, case.camera),
        entries=_ENTRIES if case.scoped else None,
    )

    assert plan.entries == case.written
    cameras = {_REQUIRED: "", _ABSENT: case.camera, _NO_MEDIA: ""}
    assert [
        ((refusal.group, refusal.sequence), refusal.cause, refusal.camera)
        for refusal in plan.refusals
    ] == [
        (
            entry,
            cause,
            cameras.get(cause, "" if entry == _RAW else "cam1"),
        )
        for entry, cause in sorted(case.refused.items())
    ]


@pytest.mark.parametrize("case", [case for case in _CASES if case.scoped], ids=_case_id)
def test_a_pipeline_plan_names_the_cameras_that_the_run_cannot_route(
    ds: Dataset, op: tuple[str, dict[str, JsonValue]], case: _Case
) -> None:
    """An op step is always scoped to named entries.

    A step with no camera set is planned per camera, and the entry of two cameras
    is named at the step of the camera that awaits its transcode.
    """
    kind, params = op
    step: dict[str, JsonValue] = {
        "id": "op",
        "type": "op",
        "kind": kind,
        "params": _with_camera(params, case.camera),
    }
    recipe = Recipe.model_validate({"steps": [step]})

    plan = plan_pipeline(ds, recipe, scope=Scope(entries=_ENTRIES), refuse=False)

    awaiting = [
        entry for entry, cause in sorted(case.refused.items()) if cause == _TRANSCODE
    ]
    of_step = {"op": awaiting} if awaiting else {}
    if not case.camera:
        of_step["op@cam1"] = [_HALF]
    assert sorted((found.step, found.where) for found in plan.problems) == sorted(
        (step_id, "after") for step_id in of_step
    )
    for problem in plan.problems:
        entries = of_step[problem.step]
        # ``raw`` holds one camera, which the message does not name.
        named = ", ".join(
            str(entry) if entry != _HALF else f"{entry} camera cam1"
            for entry in entries
        )
        assert f": {named}. " in problem.message
        assert problem.message.startswith(f"{len(entries)} entr")


def test_an_entry_that_loses_its_key_asks_for_no_transcode(tmp_path: Path) -> None:
    """The run fails it for its key, which a transcode does not change."""
    dataset = make_dataset(tmp_path / "ds")
    write_media_index(
        dataset,
        [_clip("b__c", group="a"), _clip("c", group="a__b", rotation=_UNREADABLE)],
    )
    step: dict[str, JsonValue] = {"id": "op", "type": "op", "kind": "trex"}
    step["params"] = {
        "detect_type": "background_subtraction",
        "track_max_individuals": 2,
    }
    recipe = Recipe.model_validate({"steps": [step]})

    plan = plan_pipeline(dataset, recipe, refuse=False)

    assert plan.problems == ()


def test_measuring_media_frames_routes_only_the_camera_tracked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = make_dataset(tmp_path / "ds")
    write_media_index(dataset, _HALF_ONLY)
    install, params = TRACKER_RUNS["trex"]
    _ = install(monkeypatch)
    _ = run_op(dataset, "trex", _with_camera(params(tmp_path), "cam0"))
    set_tracks_cell(dataset, "media_frames", "")

    measured = dataset.measure_media_frames()

    assert list(measured.written["sequence"]) == ["half"]


def test_a_camera_that_an_entry_holds_but_cannot_route_is_not_called_unheld(
    tmp_path: Path,
) -> None:
    dataset = make_dataset(tmp_path / "ds")
    write_media_index(dataset, [_clip("lone", "cam1", rotation=90), _clip("solo")])

    work = resolve_work_items(dataset, None, kind="trex", camera="cam1")

    assert [failure.key for failure in work.failures] == ["g__lone"]
    assert work.unheld_camera == ""


def test_the_run_names_the_camera_that_it_cannot_route(
    ds: Dataset, op: tuple[str, dict[str, JsonValue]]
) -> None:
    kind, params = op

    _ = run_op(ds, kind, _with_camera(params, "cam1"), execution_id=_ATTEMPT)

    messages = {
        str(event["key"]): str(event["error"])
        for event in logged_events(ds.base_dir, _ATTEMPT, "entry_error")
    }
    assert "camera cam1: entry g/half requires" in messages["g__half"]
    # ``lone`` holds one camera, which the message does not name.
    assert "camera cam1:" not in messages["g__lone"]
    reason = {
        refusal.sequence: refusal.reason
        for refusal in plan_prerequisites(
            ds, kind, _with_camera(params, "cam1")
        ).refusals
    }
    assert reason["half"].startswith("camera cam1: entry g/half requires")


@pytest.mark.parametrize("kind", ["trex", "infer-pose"])
def test_a_camera_that_is_not_read_blocks_no_entry(tmp_path: Path, kind: str) -> None:
    dataset = make_dataset(tmp_path / "ds")
    write_media_index(
        dataset,
        [_clip("half", "cam0"), _clip("half", "cam1", rotation=_UNREADABLE)],
    )

    plan = plan_prerequisites(dataset, kind, {"camera": "cam0"}, entries=[_HALF])

    assert (plan.entries, plan.refusals, plan.runs) == ((_HALF,), (), ())


def test_every_op_that_reads_the_media_of_a_tracking_root_reads_one_camera() -> None:
    """The pipeline plan chooses the camera of each such op step."""
    register_ops()
    reading = [kind for kind, root in TRACKING_ROOTS.items() if root.reads != "none"]
    assert reading
    for kind in reading:
        if kind in OPS:
            assert issubclass(OPS[kind].Params, MediaInputParams), kind


_HALF_ONLY = [_clip("half", "cam0"), _clip("half", "cam1", rotation=_UNREADABLE)]


def test_preprocess_fails_the_whole_entry_of_a_camera_it_cannot_route(
    tmp_path: Path,
) -> None:
    dataset = make_dataset(tmp_path / "ds")
    write_media_index(dataset, _HALF_ONLY)

    with pytest.raises(AllEntriesFailed):
        _ = run_op(
            dataset,
            "preprocess",
            {"steps": [{"step": "grayscale"}]},
            scope=Scope(entries=[_HALF]),
            execution_id=_ATTEMPT,
        )

    events = logged_events(dataset.base_dir, _ATTEMPT, "entry_error")
    assert [str(event["key"]) for event in events] == ["g__half"]
    assert "camera cam1: entry g/half requires" in str(events[0]["error"])
    plan = plan_prerequisites(dataset, "preprocess", {"steps": [{"step": "grayscale"}]})
    assert [(refusal.camera, refusal.cause) for refusal in plan.refusals] == [
        ("", _TRANSCODE)
    ]


def test_extract_frames_is_refused_whole_by_a_camera_it_cannot_route(
    tmp_path: Path,
) -> None:
    dataset = make_dataset(tmp_path / "ds")
    write_media_index(dataset, [*_HALF_ONLY, _clip("solo")])

    with pytest.raises(AnalysisDerivativeMissingError, match="g/half"):
        _ = run_op(dataset, "extract-frames", {}, execution_id=_ATTEMPT)


def test_a_tracker_that_needs_a_variant_is_refused_where_preprocess_would_fail(
    tmp_path: Path,
) -> None:
    """``preprocess`` writes every camera, so one that it cannot route fails the entry.

    ``litpose`` reads the AV1 camera through an H.264 variant that no run of
    ``preprocess`` can write for this entry.
    """
    dataset = make_dataset(tmp_path / "ds")
    write_media_index(
        dataset,
        [
            MediaClip(
                sequence="half",
                camera="cam0",
                filename="cam0.mp4",
                video_uuid="u0",
                codec="av1",
            ),
            MediaClip(
                sequence="half",
                camera="cam1",
                filename="cam1.mp4",
                video_uuid="u1",
                rotation=_UNREADABLE,
            ),
        ],
    )

    plan = plan_prerequisites(dataset, "litpose", {"camera": "cam0"})

    assert (plan.runs, plan.entries) == ((), ())
    (refusal,) = plan.refusals
    assert (refusal.camera, refusal.cause) == ("cam0", _TRANSCODE)
    assert "camera cam1: entry /half requires" in refusal.reason
