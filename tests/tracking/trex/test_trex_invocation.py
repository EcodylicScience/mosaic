"""Unit tests for the env-aware TRex CLI invocation resolution.

Covers :func:`mosaic.tracking.trex.run._trex_invocation` (how ``trex`` is
launched: in a conda env, via an explicit binary, or from ``$PATH``) and the
``DISPLAY`` overlay, without invoking the real ``trex`` binary.

Placement is one :class:`~mosaic.core.pipeline.toolenv.ToolEnv`. A test of a
differently placed install states it as ``TREX_ENV.placed(...)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.toolenv import ToolEnv, display_overlay

from mosaic.tracking.trex import run as trex_run
from mosaic.tracking.trex.params import TrexParams
from mosaic.tracking.trex.run import (
    TREX_ENV,
    TRexNotFoundError,
    _trex_invocation,
)
from tests.helpers import FAKE_CONDA, fake_path_lookup, isolate_tool_location


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch):
    """Unset the TREx variables and put a fake trex and conda on ``$PATH``."""
    isolate_tool_location(
        monkeypatch, TREX_ENV, found={"trex": "/p/trex", "conda": FAKE_CONDA}
    )


# --- precedence: param conda env > param bin > env conda > env bin > which ---


def test_param_conda_env_wins():
    assert _trex_invocation(TREX_ENV.placed(conda_env="track")) == [
        "/p/bin/conda",
        "run",
        "--no-capture-output",
        "-n",
        "track",
        "trex",
    ]


def test_param_bin():
    assert _trex_invocation(TREX_ENV.placed(bin_path="/x/trex")) == ["/x/trex"]


def test_param_conda_beats_param_bin():
    placed = TREX_ENV.placed(conda_env="track", bin_path="/x/trex")
    assert _trex_invocation(placed)[0] == "/p/bin/conda"


def test_env_conda(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOSAIC_TREX_CONDA_ENV", "envc")
    assert _trex_invocation() == [
        "/p/bin/conda",
        "run",
        "--no-capture-output",
        "-n",
        "envc",
        "trex",
    ]


def test_param_beats_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOSAIC_TREX_CONDA_ENV", "envc")
    assert _trex_invocation(TREX_ENV.placed(bin_path="/x/trex")) == ["/x/trex"]


def test_env_bin(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MOSAIC_TREX_BIN", "/y/trex")
    assert _trex_invocation() == ["/y/trex"]


def test_default_path_lookup():
    assert _trex_invocation() == ["/p/trex"]


# --- error paths ---


def test_default_missing_raises(monkeypatch: pytest.MonkeyPatch):
    fake_path_lookup(monkeypatch, {})
    with pytest.raises(TRexNotFoundError):
        _trex_invocation()


def test_conda_missing_raises(monkeypatch: pytest.MonkeyPatch):
    fake_path_lookup(monkeypatch, {})
    with pytest.raises(TRexNotFoundError):
        _trex_invocation(TREX_ENV.placed(conda_env="track"))


def test_conda_uses_conda_exe_fallback(monkeypatch: pytest.MonkeyPatch):
    fake_path_lookup(monkeypatch, {"trex": "/p/trex"})
    monkeypatch.setenv("CONDA_EXE", "/opt/conda/bin/conda")
    placed = TREX_ENV.placed(conda_env="track")
    assert _trex_invocation(placed)[0] == "/opt/conda/bin/conda"


# --- DISPLAY overlay ---


def test_a_placed_display_is_what_the_subprocess_gets():
    assert display_overlay(TREX_ENV.placed(display=":99")) == {"DISPLAY": ":99"}


def test_no_display_anywhere_leaves_the_inherited_one():
    assert display_overlay(TREX_ENV) is None


def test_the_display_variable_this_tool_declares_is_read(
    monkeypatch: pytest.MonkeyPatch,
):
    """``MOSAIC_TREX_DISPLAY`` is named on TREX_ENV, not hardcoded in a reader."""
    monkeypatch.setenv("MOSAIC_TREX_DISPLAY", ":7")
    assert display_overlay(TREX_ENV) == {"DISPLAY": ":7"}


# --- _run_trex wires invocation + env into the supervised subprocess call ---


def test_run_trex_passes_invocation_and_env(monkeypatch: pytest.MonkeyPatch):
    """_run_trex now runs via the killable ``run_supervised`` helper; verify it
    still threads the resolved invocation prefix, args, and env overlay through."""
    captured: dict = {}

    def fake_supervised(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["env"] = kwargs.get("env")
        captured["cancel_check"] = kwargs.get("cancel_check")
        return ("ok", "", 0)  # (stdout, stderr, returncode)

    monkeypatch.setattr(trex_run, "run_supervised", fake_supervised)
    out, err = trex_run._run_trex(
        ["-task", "convert"],
        idle_timeout=5,
        invocation=["/p/bin/conda", "run", "-n", "track", "trex"],
        env_overlay={"DISPLAY": ":99"},
    )
    assert captured["cmd"][:5] == ["/p/bin/conda", "run", "-n", "track", "trex"]
    assert captured["cmd"][-2:] == ["-task", "convert"]
    assert captured["env"]["DISPLAY"] == ":99"
    assert out == "ok"


# --- argv for TREx's array parameters ---------------------------------------


def test_a_flat_array_keeps_the_form_it_has_always_had():
    """analysis_range and its kind must not move."""
    from mosaic.tracking.trex.run import _build_args

    assert _build_args({"analysis_range": [0, 1000]}) == [
        "-analysis_range",
        "[0,1000]",
    ]


def test_a_nested_array_is_json_because_a_python_repr_is_not_accepted():
    """What made output_fields unreachable.

    TREx's output_fields is a list of ``[name, [sources]]`` pairs and is how a
    user asks for tracklet_id or blobid, neither of which is in TREx's default
    export. Written with str() it came out as a Python repr -- single quotes and
    spaces -- which TREx's parameter parser rejects, so passing it through
    track_extra_settings could not work.
    """
    from mosaic.tracking.trex.run import _build_args

    fields = [["X", ["RAW", "WCENTROID"]], ["tracklet_id", []]]

    assert _build_args({"output_fields": fields}) == [
        "-output_fields",
        '[["X",["RAW","WCENTROID"]],["tracklet_id",[]]]',
    ]


def test_a_mapping_is_json_too():
    from mosaic.tracking.trex.run import _build_args

    assert _build_args({"opts": {"a": 1}}) == ["-opts", '{"a":1}']


# --- mosaic sends no default of its own -------------------------------------

# The nine parameters that used to carry a mosaic default. Each is named with
# the phase that sends it, because they are split across two argv builds and a
# parameter that quietly moved phase would otherwise still pass.
UNSENT_WHEN_UNSET: dict[str, tuple[str, ...]] = {
    "convert": (
        "detect_type",
        "detect_conf_threshold",
        "detect_iou_threshold",
        "cm_per_pixel",
        "meta_encoding",
        "track_max_individuals",
    ),
    "track": (
        "track_max_individuals",
        "track_max_speed",
        "track_max_reassign_time",
        "track_trusted_probability",
    ),
}


class _Captured(Exception):
    """Stops a phase the moment its argv exists, so nothing after it matters."""


def _captured_argv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, phase: str, **values: object
) -> list[str]:
    """Run one phase against a stubbed subprocess and return the argv it built.

    The stub raises rather than returning, so neither phase reaches its
    output-location step. Returning a success would make the two phases differ
    in whether they then raise -- convert refuses a missing ``.pv``, track
    tolerates missing results -- and a test whose control flow depends on that
    is a test that can pass because it went down the wrong branch.
    """
    captured: list[str] = []

    def fake_supervised(cmd, **_kwargs):
        captured.extend(cmd)
        raise _Captured

    monkeypatch.setattr(trex_run, "run_supervised", fake_supervised)
    params = TrexParams.model_validate({"detect_model": "weights.pt", **values})
    out = tmp_path / phase
    with pytest.raises(_Captured):
        if phase == "convert":
            _ = trex_run.run_trex_convert(tmp_path / "v.mp4", out, params=params)
        else:
            _ = trex_run.run_trex_track(tmp_path / "v.pv", out, params=params)
    # Without this the argv-absence assertions below pass on an empty list, which
    # is exactly how the first version of this helper was silently vacuous.
    assert captured, "the phase never reached the subprocess, so no argv was built"
    return captured


@pytest.mark.parametrize("phase", sorted(UNSENT_WHEN_UNSET))
def test_an_unset_parameter_is_not_on_the_argv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, phase: str
):
    """mosaic declares no default, so an unset parameter reaches TREx as absent.

    Every one of these used to carry a mosaic default, and not one of them
    matched TREx's -- ``detect_conf_threshold`` was five times stricter,
    ``meta_encoding`` forced a grayscale ``.pv`` where TREx writes ``rgb8``,
    ``track_max_individuals`` tracked one animal against TREx's 1024. Since the
    wrappers put every parameter on the argv unconditionally, a caller who set
    nothing still got mosaic's opinion and had no way to decline it.

    This is the test that fails if a default creeps back in, which is easy to do
    by writing ``= 0.5`` in a signature and easy to miss in review, because
    nothing else in the suite reads the argv of an all-defaults call.
    """
    argv = _captured_argv(monkeypatch, tmp_path, phase)
    sent = {token[1:] for token in argv if token.startswith("-")}
    assert not sent & set(UNSENT_WHEN_UNSET[phase]), (
        f"the {phase} phase put an unset parameter on the argv: "
        f"{sorted(sent & set(UNSENT_WHEN_UNSET[phase]))}"
    )


def test_a_set_parameter_is_still_sent(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """The other half: unset means absent, it does not mean unreachable."""
    argv = _captured_argv(
        monkeypatch,
        tmp_path,
        "track",
        track_max_individuals=4,
        track_trusted_probability=0.25,
    )
    assert "-track_max_individuals" in argv
    assert argv[argv.index("-track_max_individuals") + 1] == "4"
    assert "-track_trusted_probability" in argv
    assert argv[argv.index("-track_trusted_probability") + 1] == "0.25"
    # Its neighbours stay unset -- setting one parameter must not resurrect the
    # rest, which is what a "fill in the defaults when any is given" fix would do.
    assert "-track_max_speed" not in argv


def test_extra_settings_can_unset_a_parameter(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A ``None`` in the pass-through dict removes a parameter the caller set.

    The escape hatch for the case where the two layers disagree, and the
    mechanism the whole change rests on: ``_build_args`` skips a ``None``, and
    the phase's extra settings are merged over the assembled ones, so this is
    the last word on any single flag.
    """
    argv = _captured_argv(
        monkeypatch,
        tmp_path,
        "convert",
        detect_conf_threshold=0.5,
        convert_extra_settings={"detect_conf_threshold": None},
    )
    assert "-detect_conf_threshold" not in argv


# --- a session's clips reach TREx as one PathArray ---------------------------

# TREx takes `source` as a file::PathArray whose string form accepts a JSON-like
# array, and its VideoSource sums the frame counts of every file it names into a
# single length. So the clips a recorder split one session into convert to one
# `.pv` with one continuous frame index -- provided the argv says so, which is
# what these pin.


def _bare_name_invocation(_env: ToolEnv) -> list[str]:
    """Stand in for the placement ladder, which these argv tests do not read."""
    return ["trex"]


def _convert_argv(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    video_path: Path | Sequence[Path],
    output_name: str | None = None,
) -> list[str]:
    """The argv one ``run_trex_convert`` call would hand the binary."""
    captured: dict[str, list[str]] = {}
    first = video_path if isinstance(video_path, Path) else video_path[0]
    stem = output_name or first.stem

    def fake_supervised(cmd: Sequence[str], **_kwargs: object) -> tuple[str, str, int]:
        captured["cmd"] = list(cmd)
        # Satisfy the output lookup so the call returns rather than raising.
        _ = (tmp_path / f"{stem}.pv").write_bytes(b"pv")
        return ("", "", 0)

    monkeypatch.setattr(trex_run, "run_supervised", fake_supervised)
    monkeypatch.setattr(trex_run, "_trex_invocation", _bare_name_invocation)
    _ = trex_run.run_trex_convert(
        video_path,
        tmp_path,
        params=TrexParams(detect_type="background_subtraction"),
        output_name=output_name,
    )
    return captured["cmd"]


def test_one_video_is_still_a_bare_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """The single-source argv must not move: every existing run depends on it."""
    argv = _convert_argv(monkeypatch, tmp_path, tmp_path / "vid1.mp4")
    assert argv[argv.index("-i") + 1] == str(tmp_path / "vid1.mp4")
    assert "-filename" not in argv


def test_several_videos_become_one_bracketed_array(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    clips = [tmp_path / "c0.mp4", tmp_path / "c1.mp4", tmp_path / "c2.mp4"]
    argv = _convert_argv(monkeypatch, tmp_path, clips, output_name="sess")
    assert argv[argv.index("-i") + 1] == (f"[{clips[0]},{clips[1]},{clips[2]}]")


def test_the_clip_order_given_is_the_order_sent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """It is video_order, it is semantic, and nothing here may sort it."""
    clips = [tmp_path / "c2.mp4", tmp_path / "c0.mp4", tmp_path / "c1.mp4"]
    argv = _convert_argv(monkeypatch, tmp_path, clips, output_name="sess")
    assert argv[argv.index("-i") + 1] == (f"[{clips[0]},{clips[1]},{clips[2]}]")


def test_output_name_pins_the_pv_that_would_otherwise_be_the_parent_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """TREx's find_basename names a multi-source .pv after the shared parent.

    Without ``filename`` the output would land as ``<parent>.pv`` -- a name
    mosaic did not choose and does not look for.
    """
    clips = [tmp_path / "c0.mp4", tmp_path / "c1.mp4"]
    argv = _convert_argv(monkeypatch, tmp_path, clips, output_name="grp__sess")
    assert argv[argv.index("-filename") + 1] == str(tmp_path / "grp__sess.pv")


def test_the_located_pv_follows_output_name(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    def fake_supervised(cmd: Sequence[str], **_kwargs: object) -> tuple[str, str, int]:
        _ = (tmp_path / "grp__sess.pv").write_bytes(b"pv")
        return ("", "", 0)

    monkeypatch.setattr(trex_run, "run_supervised", fake_supervised)
    monkeypatch.setattr(trex_run, "_trex_invocation", _bare_name_invocation)
    result = trex_run.run_trex_convert(
        [tmp_path / "c0.mp4", tmp_path / "c1.mp4"],
        tmp_path,
        params=TrexParams(detect_type="background_subtraction"),
        output_name="grp__sess",
    )
    assert result.pv_path == tmp_path / "grp__sess.pv"


def test_no_sources_is_refused():
    with pytest.raises(ValueError, match="at least one source"):
        _ = trex_run._as_sources([])


# --- pose columns reach the track argv, because TREx will not add them ---


def _track_argv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **fields: object):
    """Run ``run_trex_track`` against a stubbed binary and return its argv."""
    seen: dict[str, list[str]] = {}

    def fake_run_trex(args, **_: object):
        seen["args"] = list(args)
        return "", ""

    def fake_invocation(*args: object, **kwargs: object) -> list[str]:
        return ["trex"]

    monkeypatch.setattr(trex_run, "_run_trex", fake_run_trex)
    monkeypatch.setattr(trex_run, "_trex_invocation", fake_invocation)
    pv = tmp_path / "conversion.pv"
    _ = pv.write_bytes(b"pv")
    _ = trex_run.run_trex_track(
        pv,
        tmp_path / "out",
        params=TrexParams.model_validate({"detect_model": "weights.pt", **fields}),
    )
    return seen["args"]


def _output_fields(argv: list[str]) -> list[list[object]] | None:
    """The ``-output_fields`` payload in *argv*, parsed, or None if absent."""
    import json

    if "-output_fields" not in argv:
        return None
    return json.loads(argv[argv.index("-output_fields") + 1])


def test_a_keypoint_count_names_the_pose_columns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """TREx exports the columns it is given, and adds pose ones only from a model.

    ``detect_keypoint_format`` is set when TREx loads a model, is not written
    into the ``.pv``, and is refused from both the command line and a settings
    file -- so the tracking invocation, which loads no model, cannot name them
    itself. This is where they come from instead.
    """
    fields = _output_fields(_track_argv(monkeypatch, tmp_path, detect_keypoint_count=7))
    assert fields is not None
    assert fields[-14:] == [
        [f"pose{axis}{i}", []] for i in range(7) for axis in ("X", "Y")
    ]


def test_the_default_fields_survive_being_added_to(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``output_fields`` is a value, not a delta.

    Assigning it replaces TREx's default rather than extending it, so sending
    the keypoints alone would drop ``frame``, ``time`` and ``X``/``Y`` -- the
    columns the NPZ converter reads -- and the entry would not survive the
    bridge. Measured on TREx 2.0.0: 38 exported keys become 22.
    """
    fields = _output_fields(_track_argv(monkeypatch, tmp_path, detect_keypoint_count=7))
    assert fields is not None
    for required in (["frame", []], ["time", []], ["X", ["RAW", "WCENTROID"]]):
        assert required in fields, required
    assert fields[: len(trex_run.TREX_DEFAULT_OUTPUT_FIELDS)] == list(
        trex_run.TREX_DEFAULT_OUTPUT_FIELDS
    )


def test_no_keypoint_count_leaves_the_fields_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A detection model has no keypoints to export, so TREx's default stands."""
    assert _output_fields(_track_argv(monkeypatch, tmp_path)) is None
    assert (
        _output_fields(_track_argv(monkeypatch, tmp_path, detect_keypoint_count=0))
        is None
    )


def test_an_explicit_output_fields_wins(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The composed value is a default, not a decision taken away from the caller."""
    mine: list[JsonValue] = [["frame", []], ["poseX0", []]]
    fields = _output_fields(
        _track_argv(
            monkeypatch,
            tmp_path,
            detect_keypoint_count=7,
            track_extra_settings={"output_fields": mine},
        )
    )
    assert fields == mine


def test_pose_fields_are_named_the_way_trex_names_them() -> None:
    """X before Y within a keypoint, zero-based -- matching ``list_auto_pose_fields``."""
    assert trex_run.pose_output_fields(2) == [
        ["poseX0", []],
        ["poseY0", []],
        ["poseX1", []],
        ["poseY1", []],
    ]
    assert trex_run.pose_output_fields(0) == []
    assert trex_run.pose_output_fields(-1) == []


# --- the batch wrapper drives both phases of every video from one params ------


def test_the_batch_wrapper_sends_each_phase_the_fields_it_declares(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """One params, two phases per video, and the extras do not cross over.

    The convert phase sends ``convert_extra_settings`` and the detection knobs,
    the track phase sends ``track_extra_settings`` and the tracking knobs, and
    ``track_max_individuals`` reaches both. Nothing else here reads the model, so
    a phase that started reading the wrong half would be invisible.
    """
    argvs: list[list[str]] = []

    def fake_supervised(cmd: Sequence[str], **_kwargs: object) -> tuple[str, str, int]:
        argvs.append(list(cmd))
        for video in ("v0", "v1"):
            pv = tmp_path / "out" / video / f"{video}.pv"
            pv.parent.mkdir(parents=True, exist_ok=True)
            _ = pv.write_bytes(b"pv")
        return ("", "", 0)

    monkeypatch.setattr(trex_run, "run_supervised", fake_supervised)
    monkeypatch.setattr(trex_run, "_trex_invocation", _bare_name_invocation)

    results = trex_run.run_trex_batch(
        [tmp_path / "v0.mp4", tmp_path / "v1.mp4"],
        tmp_path / "out",
        params=TrexParams(
            detect_type="background_subtraction",
            track_max_individuals=4,
            detect_conf_threshold=0.3,
            track_max_speed=50.0,
            convert_extra_settings={"only_on_convert": 1},
            track_extra_settings={"only_on_track": 2},
        ),
        detect_model_path=tmp_path / "weights.pt",
        vi_model_path=tmp_path / "identity.pth",
    )

    assert len(results) == 2, "one result per video, in the order given"
    converts = [argv for argv in argvs if "convert" in argv]
    tracks = [argv for argv in argvs if "track" in argv]
    assert len(converts) == 2, "each video is converted"
    assert len(tracks) == 2, "each video is then tracked"

    assert "-only_on_convert" in converts[0]
    assert "-only_on_track" not in converts[0]
    assert "-detect_conf_threshold" in converts[0]
    assert converts[0][converts[0].index("-m") + 1] == str(tmp_path / "weights.pt")

    assert "-only_on_track" in tracks[0]
    assert "-only_on_convert" not in tracks[0]
    assert "-track_max_speed" in tracks[0]
    identity = tracks[0].index("-visual_identification_model_path") + 1
    assert tracks[0][identity] == str(tmp_path / "identity.pth")

    for argv in (converts[0], tracks[0]):
        assert argv[argv.index("-track_max_individuals") + 1] == "4", (
            "the cap is a convert input as well as a track one"
        )


# --- keys that name what mosaic sets or what TREx reads as a file -------------

_REFUSED_CONVERT_KEYS = (
    "i",
    "source",
    "task",
    "nowindow",
    "auto_quit",
    "d",
    "output_dir",
    "filename",
    "o",
    "m",
    "detect_model",
    "region_model",
    "bm",
    "s",
    "settings_file",
)

_REFUSED_TRACK_KEYS = (
    "i",
    "source",
    "task",
    "nowindow",
    "auto_quit",
    "d",
    "output_dir",
    "s",
    "settings_file",
    "visual_identification_model_path",
    "region_model",
    "bm",
)


@pytest.mark.parametrize("key", _REFUSED_CONVERT_KEYS)
def test_convert_extra_settings_refuse_a_key_mosaic_sets(key: str) -> None:
    with pytest.raises(ValueError, match=rf"convert_extra_settings may not set {key}:"):
        _ = TrexParams(convert_extra_settings={key: "x"})


@pytest.mark.parametrize("key", _REFUSED_TRACK_KEYS)
def test_track_extra_settings_refuse_a_key_mosaic_sets(key: str) -> None:
    with pytest.raises(ValueError, match=rf"track_extra_settings may not set {key}:"):
        _ = TrexParams(track_extra_settings={key: "x"})


def test_a_refusal_names_every_offending_key_in_sorted_order() -> None:
    with pytest.raises(ValueError) as caught:
        _ = TrexParams(
            convert_extra_settings={
                "m": "a.pt",
                "detect_conf_threshold": 0.2,
                "d": "/x",
            }
        )
    message = str(caught.value)
    assert message.index("may not set d:") < message.index("may not set m:")
    assert "detect_conf_threshold" not in message


def test_a_key_of_the_other_phase_is_not_refused() -> None:
    """``m`` belongs to the convert phase's list only."""
    assert TrexParams(
        detect_type="background_subtraction", track_extra_settings={"m": "x"}
    ).track_extra_settings


def test_an_allowed_convert_key_reaches_the_argv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    argv = _captured_argv(
        monkeypatch,
        tmp_path,
        "convert",
        convert_extra_settings={"detect_batch_size": 4},
    )
    assert argv[argv.index("-detect_batch_size") + 1] == "4"


def test_an_allowed_track_key_reaches_the_argv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    argv = _captured_argv(
        monkeypatch,
        tmp_path,
        "track",
        track_extra_settings={"track_posture_threshold": 15},
    )
    assert argv[argv.index("-track_posture_threshold") + 1] == "15"
