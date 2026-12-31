"""A classified error survives a trip through a process worker with its detail.

A process pool pickles the exception a worker raised and rebuilds it in the parent.
Default exception pickling calls the class with its ``args``, which no classified
error with its own ``__init__`` signature accepts, so the parent would see a broken
pool where the worker raised a refusal.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import get_args

import pytest

from mosaic.core.dataset import LinkUnreachableError, ResolvedMedia, ResolvedScopeEntry
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.calibration_index import CalibrationMismatch
from mosaic.core.pipeline.clock_index import ClockMissing
from mosaic.core.pipeline.entry_claim import RunRootHeld
from mosaic.core.pipeline.entry_cameras import (
    CameraAbsent,
    CameraRequired,
    CameraUnknown,
    camera_read,
)
from mosaic.core.pipeline.definitions.store import (
    DefinitionFinding,
    DefinitionInvalid,
    DefinitionReferenceMissing,
)
from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.fit_scope import LinkedFitDrifted
from mosaic.core.pipeline.graph.step_preflight import CoverageShortfall
from mosaic.core.pipeline.refusal import StepRefused
from mosaic.core.pipeline.markers import InflightMarker
from mosaic.core.pipeline.preview import PreviewInvalid, PreviewNotFound
from mosaic.core.pipeline.pretrained import PretrainedWeightsMissing
from mosaic.core.pipeline.index import FitDrift
from mosaic.core.pipeline.refusal import Refusal, RefusalReason, ToolUnavailable
from mosaic.core.pipeline.toolenv import (
    ToolReplyError,
    failed_tool_streams,
    missing_output_error,
)
from mosaic.core.pipeline.run_matrix import (
    AmbiguousRunLeaf,
    RunColumnsConflict,
    RunNotFound,
    RunTooLarge,
)
from mosaic.core.pipeline.track_universe import AmbiguousTrackLeaf


def _round_trip[E: BaseException](error: E) -> E:
    return pickle.loads(pickle.dumps(error))  # noqa: S301


def test_a_tool_unavailable_survives_pickle_with_its_tool_cause_and_reason() -> None:
    error = ToolUnavailable("vame", "environment", "no interpreter was found")

    restored = _round_trip(error)

    assert type(restored) is ToolUnavailable
    assert (restored.reason, restored.detail) == (
        "tool_unavailable",
        {"tool": "vame", "cause": "environment"},
    )
    assert str(restored) == "no interpreter was found"
    assert restored.error_json("fit") == error.error_json("fit")


def test_a_missing_reference_survives_pickle_with_its_field_and_candidates() -> None:
    error = DefinitionReferenceMissing(
        "in-bout",
        "bouts",
        "def.bouts__from__tracks",
        None,
        "unpinned",
        "name a run",
        candidates=("r1", "r2"),
    )

    restored = _round_trip(error)

    assert type(restored) is DefinitionReferenceMissing
    assert (restored.field, restored.reason, restored.candidates) == (
        "bouts",
        "unpinned",
        ("r1", "r2"),
    )
    assert str(restored) == "name a run"
    assert restored.error_detail() == error.error_detail()


def test_a_refused_use_of_a_definition_survives_pickle_with_its_message() -> None:
    finding = DefinitionFinding("params_reference", "bouts", "give the step an input")
    error = DefinitionInvalid.of_use("in-bout", [finding])

    restored = _round_trip(error)

    assert type(restored) is DefinitionInvalid
    assert str(restored) == "give the step an input"
    assert restored.findings == (finding,)
    assert restored.error_detail() == error.error_detail()
    assert restored.error_reason() == "definition_invalid"


def test_a_link_unreachable_refusal_survives_pickle_with_its_links() -> None:
    links = [
        DatasetLink(id="group", path="../libraries/7", provides=("models", "tracks"))
    ]
    error = LinkUnreachableError("the group link is offline", links=links)

    restored = _round_trip(error)

    assert type(restored) is LinkUnreachableError
    assert (restored.reason, restored.detail) == (
        "link_unreachable",
        {"links": [{"id": "group", "provides": ["models", "tracks"]}]},
    )
    assert str(restored) == "the group link is offline"
    assert restored.error_json("train") == error.error_json("train")


def test_a_linked_fit_drift_is_a_refusal_that_survives_pickle() -> None:
    drift = FitDrift(
        link_id="library",
        recorded=True,
        moved=(("g", "a"),),
        dropped=(("g", "b"),),
        refitted=("templates",),
    )
    error = LinkedFitDrifted(feature="global-kmeans", run_id="0.1-abc", drift=drift)

    restored = _round_trip(error)

    assert "linked_fit_drifted" in get_args(RefusalReason.__value__)
    assert type(restored) is LinkedFitDrifted
    assert (restored.reason, restored.detail) == (
        "linked_fit_drifted",
        {
            "feature": "global-kmeans",
            "run_id": "0.1-abc",
            "link_id": "library",
            "moved": 1,
            "dropped": 1,
            "refitted": ["templates"],
        },
    )
    assert str(restored) == str(error)
    assert restored.error_json("fit") == error.error_json("fit")


def test_the_linked_fit_refusal_of_an_undeclared_fit_survives_pickle() -> None:
    drift = FitDrift(
        link_id="library",
        recorded=True,
        moved=(("g", "a"),),
        dropped=(),
        refitted=(),
    )
    error = LinkedFitDrifted(
        feature="def:bout-total", run_id="0.1-abc", drift=drift, declare_fits=True
    )

    restored = _round_trip(error)

    assert type(restored) is LinkedFitDrifted
    assert "fits = True" in str(restored) and "--refit" not in str(restored)
    assert (str(restored), restored.reason, restored.detail) == (
        str(error),
        "linked_fit_drifted",
        error.detail,
    )


def test_a_calibration_mismatch_survives_pickle_with_its_detail() -> None:
    error = CalibrationMismatch("sizes differ", {"camera": "left"})

    restored = _round_trip(error)

    assert type(restored) is CalibrationMismatch
    assert (restored.reason, restored.detail) == (
        "calibration_mismatch",
        {"camera": "left"},
    )
    assert str(restored) == "sizes differ"
    assert restored.error_json("draw") == error.error_json("draw")


def test_a_step_refusal_survives_pickle_with_its_step_and_detail() -> None:
    error = StepRefused("version_moved", "fit", "moved", {"runs": "kpms"})

    restored = _round_trip(error)

    assert type(restored) is StepRefused
    assert (restored.reason, restored.step_id, restored.detail) == (
        "version_moved",
        "fit",
        {"runs": "kpms"},
    )
    assert str(restored) == "moved"


def test_a_coverage_shortfall_survives_pickle_with_its_counts() -> None:
    error = CoverageShortfall("fit", covered=2, target=3, detail="one entry failed")

    restored = _round_trip(error)

    assert type(restored) is CoverageShortfall
    assert (restored.covered, restored.target) == (2, 3)
    assert restored.step_id == "fit"
    assert restored.detail == error.detail
    assert str(restored) == str(error)


@pytest.mark.parametrize(
    ("asked", "refusal_type"),
    [("", CameraRequired), ("c", CameraAbsent)],
    ids=["camera-required", "camera-absent"],
)
def test_a_camera_refusal_survives_pickle_with_its_entry_and_cameras(
    asked: str, refusal_type: type[Refusal]
) -> None:
    cameras = [
        ResolvedScopeEntry(
            group="A",
            sequence="one",
            camera=name,
            resolved=ResolvedMedia(paths=[], facts=[], windows=[]),
        )
        for name in ("b", "a")
    ]
    error = camera_read(cameras, asked)
    assert isinstance(error, refusal_type)

    restored = _round_trip(error)

    assert type(restored) is refusal_type
    assert (restored.group, restored.sequence) == ("A", "one")
    assert restored.cameras == ["a", "b"]
    assert restored.camera == asked
    assert restored.reason == error.reason
    assert str(restored) == str(error)
    assert restored.error_json("track") == error.error_json("track")


def test_an_unknown_camera_survives_pickle_with_its_reason() -> None:
    error = CameraUnknown("A", "one", ["b", "a"], reader="overlay")

    restored = _round_trip(error)

    assert type(restored) is CameraUnknown
    assert restored.reason == "camera_unknown"
    assert (restored.cameras, restored.camera) == (["a", "b"], "")
    assert restored.error_json("draw") == error.error_json("draw")


def test_a_clock_missing_survives_pickle_with_its_entry_and_camera() -> None:
    error = ClockMissing(("g", "rec"), "A", "g__rec has no clock")

    restored = _round_trip(error)

    assert type(restored) is ClockMissing
    assert (restored.entry, restored.camera) == (("g", "rec"), "A")
    assert str(restored) == "g__rec has no clock"
    assert json.loads(restored.error_json("pool")) == {
        "reason": "clock_missing",
        "step": "pool",
        "message": "g__rec has no clock",
        "group": "g",
        "sequence": "rec",
        "camera": "A",
    }


def test_a_plain_refusal_survives_pickle() -> None:
    error = Refusal("clip0.mp4 is av1", reason="undecodable_codec")

    restored = _round_trip(error)

    assert (type(restored), restored.reason, restored.step_id) == (
        Refusal,
        "undecodable_codec",
        "",
    )


def test_a_run_root_refusal_survives_pickle_with_its_holder() -> None:
    held = InflightMarker(
        execution_id="01HOLDER", host="otherhost", pid=4242, expires_at="2026-11-06"
    )
    error = RunRootHeld("held by 01HOLDER", held=held)

    restored = _round_trip(error)

    assert type(restored) is RunRootHeld
    assert restored.held == held
    assert (restored.reason, restored.detail) == (
        "run_root_held",
        {
            "holder_execution_id": "01HOLDER",
            "holder_host": "otherhost",
            "holder_expires_at": "2026-11-06",
            "holder_pid": 4242,
        },
    )
    assert str(restored) == "held by 01HOLDER"
    assert restored.error_json("train") == error.error_json("train")


def test_an_unreadable_holder_names_no_one() -> None:
    error = RunRootHeld("held by another host", held=None)

    restored = _round_trip(error)

    assert restored.held is None
    assert restored.detail == {
        "holder_execution_id": "",
        "holder_host": "",
        "holder_expires_at": "",
        "holder_pid": None,
    }


@pytest.mark.parametrize(
    ("error", "base"),
    [
        pytest.param(
            RunNotFound("no runs", feature="speed", run_id=None),
            FileNotFoundError,
            id="run-not-found",
        ),
        pytest.param(
            RunTooLarge("too big", feature="speed", run_id="0.1-abc"),
            MemoryError,
            id="run-too-large",
        ),
        pytest.param(
            AmbiguousRunLeaf("two leaves", feature="speed", run_id=None),
            AmbiguousTrackLeaf,
            id="ambiguous-run-leaf",
        ),
        pytest.param(
            RunColumnsConflict(
                "columns differ",
                feature="speed",
                run_id="0.1-abc",
                entries=[("g", "a"), ("g", "b")],
                columns=["w5"],
            ),
            ValueError,
            id="run-columns-conflict",
        ),
        pytest.param(
            PreviewInvalid("bad column", field="columns", extra={"unknown": ["x"]}),
            ValueError,
            id="preview-invalid",
        ),
        pytest.param(
            PreviewNotFound("no table", ref="speed", entry=("g", "a")),
            LookupError,
            id="preview-not-found",
        ),
        pytest.param(
            PretrainedWeightsMissing(
                "yolo11l-pose.pt is absent",
                directory=Path("/opt/mosaic/pretrained"),
                expected=Path("/opt/mosaic/pretrained/ultralytics/yolo11l-pose.pt"),
            ),
            FileNotFoundError,
            id="pretrained-weights-missing",
        ),
    ],
)
def test_a_classified_error_survives_pickle_with_its_kind_and_detail(
    error: ClassifiedError, base: type[BaseException]
) -> None:
    restored = _round_trip(error)

    assert type(restored) is type(error)
    assert isinstance(restored, base)
    assert str(restored) == str(error)
    assert restored.error_kind == error.error_kind
    assert restored.error_detail() == error.error_detail()


def test_a_tool_failure_survives_a_trip_through_a_process_worker() -> None:
    """A process pool rebuilds the error its worker raised from a pickle."""
    for error in (
        missing_output_error("SLEAP", Path("/w/v.slp"), "out", "err"),
        ToolReplyError("no reply", tool="SLEAP", stdout="out", stderr="err"),
    ):
        restored = _round_trip(error)

        assert type(restored) is type(error)
        assert str(restored) == str(error)
        assert failed_tool_streams(restored) == failed_tool_streams(error)


def test_a_view_missing_refusal_survives_pickle_with_its_reason() -> None:
    error = Refusal("entry g__s has no table for camera b", reason="view_missing")

    restored = _round_trip(error)

    assert "view_missing" in get_args(RefusalReason.__value__)
    assert (type(restored), restored.reason) == (Refusal, "view_missing")
    assert str(restored) == str(error)
