"""SLEAP inference runs ``sleap-nn predict``, and nothing about it is left implicit.

The ``sleap`` distribution ships two inference scripts, ``sleap-track`` and
``sleap-nn-track``, and on sleap-nn 0.3.3 both fail: each imports
``sleap_nn.predict``, which sleap-nn removed, and reports the ``ImportError`` as
"sleap-nn is not installed" while exiting 0. ``sleap-nn`` itself ships with the
modules it imports. ``sleap-nn-track`` is the near-miss worth a test of its own:
it is present, it runs, and it fails with a message about a missing package.

Every inference, pose or embedding, tracked or not, runs ``predict``. sleap-nn's
``track`` verb is the legacy pipeline and no mosaic path reaches it. What the two
verbs do not share -- the subcommand, the video named by ``-i``, the device
spelling, the tracking options and the pinned refinement -- is what these tests pin
hardest. ``sleap_invocation`` and ``run_sleap_script`` are stubbed, which asserts
*which script is asked for* without a SLEAP install to locate.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from pydantic import ValidationError

from mosaic.tracking.sleap import run as sleap_run
from mosaic.tracking.sleap.dataset_runs import sleap_run_id, sleap_settings
from mosaic.tracking.sleap.params import SleapParams
from mosaic.tracking.sleap.run import (
    SleapCandidatesMethod,
    SleapError,
    SleapFeatures,
    SleapScoringMethod,
    SleapTrackerArgs,
    run_sleap_predict,
    sleap_device_args,
    sleap_predict_argv,
)
from tests.helpers import narrowed_params

_TRACKING_OPTIONS = (
    "-t",
    "--use_flow",
    "--candidates_method",
    "--features",
    "--scoring_method",
    "--track_matching_method",
    "--tracking_window_size",
    "--max_tracks",
)


@dataclass
class Launched:
    """What the stubbed launcher was asked to run."""

    script: str = ""
    args: list[str] = field(default_factory=list)
    stdout: str = ""
    writes_output: bool = True
    exit_code: int = 0
    stderr: str = ""
    env_overlay: Mapping[str, str] | None = None


@pytest.fixture
def launched(monkeypatch: pytest.MonkeyPatch) -> Launched:
    """Record the script and argv of each SLEAP launch, and write its ``-o``."""
    seen = Launched()

    def fake_invocation(script: str, **_kwargs: object) -> list[str]:
        seen.script = script
        return [f"/fake/bin/{script}"]

    def fake_run(
        _invocation: list[str],
        args: list[str],
        *,
        env_overlay: Mapping[str, str] | None = None,
        **_kwargs: object,
    ) -> tuple[str, str]:
        seen.args = list(args)
        seen.env_overlay = env_overlay
        if seen.exit_code:
            raise SleapError(
                ["sleap-nn", *args], seen.exit_code, seen.stdout, seen.stderr
            )
        if seen.writes_output:
            Path(args[args.index("-o") + 1]).write_bytes(b"")
        return (seen.stdout, seen.stderr)

    monkeypatch.setattr(sleap_run, "sleap_invocation", fake_invocation)
    monkeypatch.setattr(sleap_run, "run_sleap_script", fake_run)
    return seen


def _value_of(args: list[str], option: str) -> str:
    """The token following *option*, which must appear exactly once."""
    assert args.count(option) == 1, f"{option} appears {args.count(option)} times"
    return args[args.index(option) + 1]


def _assert_no_legacy_namespace(args: list[str]) -> None:
    assert not [a for a in args if a.startswith("--tracking.")], args


_APPEARANCE_TRACKER = SleapTrackerArgs(
    features="embeddings",
    scoring_method="cosine_sim",
    candidates_method="local_queues",
    max_tracks=4,
)


def _pose(
    tmp_path: Path,
    *,
    tracker: SleapTrackerArgs | None = None,
    peak_threshold: float = 0.2,
    batch_size: int = 4,
    max_instances: int | None = None,
    frames: str | None = None,
    input_scale: float | None = None,
    device: str | None = None,
    extra_settings: Mapping[str, object] | None = None,
) -> list[str]:
    """The argv of a pose run over ``v.mp4`` and one model ``m``."""
    return sleap_predict_argv(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        [Path("m")],
        tracker=tracker,
        save_embeddings=False,
        peak_threshold=peak_threshold,
        batch_size=batch_size,
        max_instances=max_instances,
        frames=frames,
        input_scale=input_scale,
        runtime="checkpoint",
        device=device,
        extra_settings=extra_settings,
    )


def _run_pose(
    tmp_path: Path,
    *,
    tracker: SleapTrackerArgs | None = None,
    peak_threshold: float = 0.2,
    batch_size: int = 4,
    max_instances: int | None = None,
    frames: str | None = None,
    input_scale: float | None = None,
    device: str | None = None,
    extra_settings: Mapping[str, object] | None = None,
) -> None:
    _ = run_sleap_predict(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        model_paths=["m"],
        tracker=tracker,
        peak_threshold=peak_threshold,
        batch_size=batch_size,
        max_instances=max_instances,
        frames=frames,
        input_scale=input_scale,
        device=device,
        extra_settings=extra_settings,
    )


def _embedding(tmp_path: Path) -> list[str]:
    """The argv of an embedding run over ``v.mp4``, with the default settings."""
    return sleap_predict_argv(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        [Path("detect"), Path("embed")],
        tracker=_APPEARANCE_TRACKER,
        save_embeddings=True,
        peak_threshold=0.2,
        batch_size=4,
        max_instances=None,
        frames=None,
        input_scale=None,
        runtime="checkpoint",
        device=None,
        extra_settings=None,
    )


# --- which script ------------------------------------------------------------


def test_inference_asks_for_sleap_nns_own_cli(
    tmp_path: Path, launched: Launched
) -> None:
    _run_pose(tmp_path, tracker=SleapTrackerArgs())

    assert launched.script == "sleap-nn", (
        "not sleap-nn-track, the sleap wrapper that imports a module sleap-nn "
        "removed, and not the legacy sleap-track, which imports it too"
    )
    assert launched.args[0] == "predict", "sleap-nn dispatches on a subcommand"


@pytest.mark.parametrize(
    "tracker", [None, SleapTrackerArgs()], ids=["untracked", "tracked"]
)
def test_every_pose_run_is_a_predict_run(
    tmp_path: Path, launched: Launched, tracker: SleapTrackerArgs | None
) -> None:
    _run_pose(tmp_path, tracker=tracker)

    assert launched.args[0] == "predict"
    assert "track" not in launched.args


def test_no_inference_argv_names_the_legacy_track_verb(tmp_path: Path) -> None:
    for argv in (
        _pose(tmp_path),
        _pose(tmp_path, tracker=SleapTrackerArgs()),
        _embedding(tmp_path),
    ):
        assert argv[0] == "predict"
        assert "track" not in argv


# --- the pinned defaults -----------------------------------------------------


def test_integral_refinement_is_pinned_in_every_argv(tmp_path: Path) -> None:
    """sleap-nn 0.4 changes this default to ``auto``, which is DARK refinement."""
    for argv in (
        _pose(tmp_path),
        _pose(tmp_path, tracker=SleapTrackerArgs()),
        _embedding(tmp_path),
    ):
        assert _value_of(argv, "--integral_refinement") == "integral"


def test_a_checkpoint_run_sends_no_runtime(tmp_path: Path) -> None:
    """``--runtime auto`` is the default of ``predict``, and mosaic sends no value."""
    for argv in (
        _pose(tmp_path),
        _pose(tmp_path, tracker=SleapTrackerArgs()),
        _embedding(tmp_path),
    ):
        assert "--runtime" not in argv
        assert "auto" not in argv


def test_an_onnx_run_sends_the_runtime_and_the_export_directory_as_its_one_model(
    tmp_path: Path,
) -> None:
    export = tmp_path / "export"

    argv = sleap_predict_argv(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        [export],
        tracker=SleapTrackerArgs(),
        save_embeddings=False,
        peak_threshold=0.2,
        batch_size=4,
        max_instances=None,
        frames=None,
        input_scale=None,
        runtime="onnx",
        device=None,
        extra_settings=None,
    )

    assert _value_of(argv, "--runtime") == "onnx"
    assert _value_of(argv, "-m") == str(export)
    assert "auto" not in argv
    assert _value_of(argv, "--integral_refinement") == "integral"


def test_an_onnx_run_hands_its_runtime_to_the_launcher(
    tmp_path: Path, launched: Launched
) -> None:
    _ = run_sleap_predict(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        model_paths=[tmp_path / "export"],
        tracker=None,
        runtime="onnx",
    )

    assert _value_of(launched.args, "--runtime") == "onnx"


def test_a_checkpoint_run_hands_no_runtime_to_the_launcher(
    tmp_path: Path, launched: Launched
) -> None:
    _run_pose(tmp_path)

    assert "--runtime" not in launched.args


def _tensorrt(tmp_path: Path, device: str | None = None) -> list[str]:
    """The argv of a ``tensorrt`` run, whose one model is a cached engine."""
    return sleap_predict_argv(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        [tmp_path / "engines" / "0123456789"],
        tracker=SleapTrackerArgs(),
        save_embeddings=False,
        peak_threshold=0.2,
        batch_size=4,
        max_instances=None,
        frames=None,
        input_scale=None,
        runtime="tensorrt",
        device=device,
        extra_settings=None,
    )


def test_a_tensorrt_run_sends_the_runtime_and_the_engine_directory_as_its_one_model(
    tmp_path: Path,
) -> None:
    argv = _tensorrt(tmp_path)

    assert _value_of(argv, "--runtime") == "tensorrt"
    assert _value_of(argv, "-m") == str(tmp_path / "engines" / "0123456789")
    assert "auto" not in argv
    assert _value_of(argv, "--integral_refinement") == "integral"


@pytest.mark.parametrize("device", [None, "auto", "cuda", "0", "cuda:1"])
def test_a_tensorrt_run_always_sends_the_cuda_flag_and_never_an_index(
    tmp_path: Path, device: str | None
) -> None:
    """The card is chosen by ``CUDA_VISIBLE_DEVICES``, because sleap-nn's TensorRT
    backend takes ``cuda`` or ``auto`` and runs on the current device."""
    argv = _tensorrt(tmp_path, device)

    assert _value_of(argv, "-d") == "cuda"
    assert not [token for token in argv if token.startswith("cuda:")]


def test_a_tensorrt_run_hands_its_overlay_to_the_launcher(
    tmp_path: Path, launched: Launched
) -> None:
    _ = run_sleap_predict(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        model_paths=[tmp_path / "engines" / "0123456789"],
        tracker=None,
        runtime="tensorrt",
        env_overlay={"CUDA_VISIBLE_DEVICES": "3"},
    )

    assert _value_of(launched.args, "--runtime") == "tensorrt"
    assert launched.env_overlay == {"CUDA_VISIBLE_DEVICES": "3"}


# --- the argv that carries over -------------------------------------------------


def test_the_video_is_named_by_flag_and_never_positionally(
    tmp_path: Path, launched: Launched
) -> None:
    """A positional path reaches ``sleap-nn predict`` as an unexpected argument."""
    video, out = tmp_path / "v.mp4", tmp_path / "out.slp"

    _run_pose(tmp_path)

    assert launched.args[1:5] == ["-i", str(video), "-o", str(out)]
    assert launched.args.count(str(video)) == 1


def test_an_ordered_model_pair_survives_in_order(
    tmp_path: Path, launched: Launched
) -> None:
    """Top-down reads the centroid model first; reversed, it scores nothing."""
    centroid, instance = tmp_path / "centroid", tmp_path / "centered"

    _ = run_sleap_predict(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        model_paths=[centroid, instance],
        tracker=None,
    )

    models = [launched.args[i + 1] for i, a in enumerate(launched.args) if a == "-m"]
    assert models == [str(centroid), str(instance)]


def test_peak_threshold_and_batch_size_always_reach_the_tool(
    tmp_path: Path, launched: Launched
) -> None:
    _run_pose(tmp_path, peak_threshold=0.3, batch_size=8)

    assert _value_of(launched.args, "--peak_threshold") == "0.3"
    assert _value_of(launched.args, "--batch_size") == "8"
    assert "-b" not in launched.args


def test_a_pose_run_sends_the_default_batch_size_too(tmp_path: Path) -> None:
    assert _value_of(_pose(tmp_path), "--batch_size") == "4"


def test_max_instances_and_frames_reach_the_tool_when_given(
    tmp_path: Path, launched: Launched
) -> None:
    _run_pose(tmp_path, max_instances=3, frames="0-99")

    assert _value_of(launched.args, "-n") == "3"
    assert _value_of(launched.args, "--frames") == "0-99"


def test_max_instances_and_frames_are_absent_when_not_given(
    tmp_path: Path, launched: Launched
) -> None:
    _run_pose(tmp_path)

    assert "-n" not in launched.args
    assert "--frames" not in launched.args


def test_input_scale_reaches_the_tool_when_given(
    tmp_path: Path, launched: Launched
) -> None:
    _run_pose(tmp_path, input_scale=0.5)

    assert _value_of(launched.args, "--input_scale") == "0.5"
    assert _value_of(_pose(tmp_path, input_scale=0.5), "--input_scale") == "0.5"


def test_input_scale_is_absent_when_not_given(
    tmp_path: Path, launched: Launched
) -> None:
    _run_pose(tmp_path)

    assert "--input_scale" not in launched.args
    assert "--input_scale" not in _pose(tmp_path)
    assert "--input_scale" not in _embedding(tmp_path)


# --- tracking ----------------------------------------------------------------


def test_an_untracked_run_sends_no_tracking_option(
    tmp_path: Path, launched: Launched
) -> None:
    _run_pose(tmp_path, tracker=None)

    assert not [a for a in launched.args if a in _TRACKING_OPTIONS], launched.args
    assert "--save_embeddings" not in launched.args
    _assert_no_legacy_namespace(launched.args)


def test_the_default_tracker_is_spelled_out_in_full(
    tmp_path: Path, launched: Launched
) -> None:
    """Every option is sent, so no sleap-nn default can move under a run_id.

    sleap-nn's ``track`` and ``predict`` disagree on the default
    ``--candidates_method``, ``--features`` and ``--scoring_method``, which
    ``predict`` resolves from the model when they are unset. All three are sent.
    The other defaults are sleap-nn's own: no optical flow, hungarian, five frames.
    """
    _run_pose(tmp_path, tracker=SleapTrackerArgs())

    tracking = launched.args[launched.args.index("-t") :]
    assert tracking == [
        "-t",
        "--candidates_method",
        "fixed_window",
        "--features",
        "keypoints",
        "--scoring_method",
        "oks",
        "--track_matching_method",
        "hungarian",
        "--tracking_window_size",
        "5",
    ]


@pytest.mark.parametrize(
    ("features", "scoring_method"),
    [
        ("keypoints", "oks"),
        ("centroids", "euclidean_dist"),
        ("bboxes", "iou"),
        ("image", "cosine_sim"),
    ],
)
def test_each_tracking_option_reaches_the_tool_as_given(
    tmp_path: Path,
    launched: Launched,
    features: SleapFeatures,
    scoring_method: SleapScoringMethod,
) -> None:
    _run_pose(
        tmp_path,
        tracker=SleapTrackerArgs(
            use_flow=False,
            features=features,
            scoring_method=scoring_method,
            track_matching_method="greedy",
            tracking_window_size=12,
        ),
    )

    args = launched.args
    assert "-t" in args
    assert "--use_flow" not in args
    assert _value_of(args, "--features") == features
    assert _value_of(args, "--scoring_method") == scoring_method
    assert _value_of(args, "--track_matching_method") == "greedy"
    assert _value_of(args, "--tracking_window_size") == "12"
    assert "--max_tracks" not in args
    _assert_no_legacy_namespace(args)


def test_optical_flow_is_a_bare_flag(tmp_path: Path) -> None:
    assert "--use_flow" in _pose(tmp_path, tracker=SleapTrackerArgs(use_flow=True))
    assert "--use_flow" not in _pose(tmp_path, tracker=SleapTrackerArgs())


@pytest.mark.parametrize("candidates", ["fixed_window", "local_queues"])
def test_the_candidates_method_is_always_sent_with_the_tracker(
    tmp_path: Path, candidates: SleapCandidatesMethod
) -> None:
    """``predict`` would resolve an unset one itself, and from the model."""
    argv = _pose(tmp_path, tracker=SleapTrackerArgs(candidates_method=candidates))

    assert _value_of(argv, "--candidates_method") == candidates


def test_a_track_cap_is_sent_with_local_queues(
    tmp_path: Path, launched: Launched
) -> None:
    _run_pose(
        tmp_path,
        tracker=SleapTrackerArgs(candidates_method="local_queues", max_tracks=4),
    )

    assert _value_of(launched.args, "--candidates_method") == "local_queues"
    assert _value_of(launched.args, "--max_tracks") == "4"


def test_extra_settings_are_sleap_nn_predict_options_appended_last(
    tmp_path: Path, launched: Launched
) -> None:
    _run_pose(
        tmp_path,
        tracker=SleapTrackerArgs(),
        extra_settings={"of_img_scale": 0.5, "use_kalman": True, "gui": False},
    )

    assert launched.args[-3:] == ["--of_img_scale", "0.5", "--use_kalman"]


# --- the device ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("device", "expected"),
    [
        ("0", ["-d", "cuda:0"]),
        ("1", ["-d", "cuda:1"]),
        ("cuda:1", ["-d", "cuda:1"]),
        ("cuda", ["-d", "cuda"]),
        ("cpu", ["-d", "cpu"]),
        ("mps", ["-d", "mps"]),
        ("auto", []),
        ("", []),
        (None, []),
    ],
)
def test_the_device_is_respelled_not_dropped(
    device: str | None, expected: list[str]
) -> None:
    """mosaic spells a device as a family or a CUDA index; sleap-nn wants a torch
    device. Sent through bare, ``"0"`` selects nothing, and a run asked for GPU 1
    would land wherever torch chose. ``"cuda"`` is a request for CUDA, not a
    preference: it fails where CUDA is absent rather than falling back."""
    assert sleap_device_args(device) == expected


def test_the_device_reaches_the_tool(tmp_path: Path, launched: Launched) -> None:
    _run_pose(tmp_path, device="0")

    assert _value_of(launched.args, "-d") == "cuda:0"


@pytest.mark.parametrize("device", ["0,1", "gpu0", "cuda:", "gpu"])
def test_an_unusable_device_is_refused_at_validation(device: str) -> None:
    """Refused at submit, not on a GPU node once the job is scheduled."""
    with pytest.raises(ValidationError, match="unusable device"):
        SleapParams(model_paths=["m"], device=device)


# --- params the tool would not honor as stated ------------------------------------


def test_a_track_cap_beside_fixed_window_is_refused() -> None:
    """sleap-nn enforces a cap only through local_queues; under fixed_window one
    release drops it and another switches candidates itself."""
    with pytest.raises(ValidationError, match="local_queues"):
        SleapParams(model_paths=["m"], max_tracks=4, candidates_method="fixed_window")


def test_unset_candidates_resolve_to_fixed_window_without_a_track_cap() -> None:
    assert SleapParams(model_paths=["m"]).candidates_method == "fixed_window"


def test_a_track_cap_alone_resolves_the_candidates_to_local_queues() -> None:
    assert (
        SleapParams(model_paths=["m"], max_tracks=4).candidates_method == "local_queues"
    )


def test_a_track_cap_alone_names_the_run_of_the_cap_with_local_queues() -> None:
    alone = SleapParams(model_paths=["m"], max_tracks=4)
    explicit = SleapParams(
        model_paths=["m"], max_tracks=4, candidates_method="local_queues"
    )

    def named(params: SleapParams) -> str:
        return sleap_run_id(sleap_settings(params, model_id="0123456789abcdef"))

    assert named(alone) == named(explicit)


def test_a_narrowed_model_without_a_track_cap_resolves_to_fixed_window() -> None:
    narrowed = narrowed_params(SleapParams, {"max_tracks"})
    assert narrowed(model_paths=["m"]).candidates_method == "fixed_window"


def test_a_narrowed_model_without_candidates_gives_no_verdict() -> None:
    narrowed = narrowed_params(SleapParams, {"candidates_method"})
    assert narrowed(model_paths=["m"], max_tracks=4).max_tracks == 4


@pytest.mark.parametrize(
    "legacy",
    [
        {"tracker": "flow"},
        {"similarity": "instance"},
        {"match": "hungarian"},
        {"track_window": 5},
        {"max_tracking": 4},
    ],
)
def test_a_legacy_tracking_field_is_refused_rather_than_ignored(
    legacy: dict[str, object],
) -> None:
    """The legacy names had no faithful one-to-one modern meaning; accepting one
    and dropping it would run a tracker other than the one asked for."""
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        SleapParams.model_validate({"model_paths": ["m"], **legacy})


def test_centroid_is_not_a_feature() -> None:
    """SLEAP 1.6 recognized ``centroids`` and silently scored ``centroid`` by
    keypoint OKS. The closed set has no ``centroid`` to mis-map."""
    with pytest.raises(ValidationError, match="centroids"):
        SleapParams.model_validate({"model_paths": ["m"], "features": "centroid"})


# --- the embedding run -----------------------------------------------------------


def test_an_embedding_run_sends_the_whole_appearance_tracker(
    tmp_path: Path, launched: Launched
) -> None:
    """Every tracking option is sent, and the vectors are saved into the file."""
    video, out = tmp_path / "v.mp4", tmp_path / "e1.predictions.slp"

    empty = run_sleap_predict(
        video,
        out,
        model_paths=["detect", "embed"],
        tracker=_APPEARANCE_TRACKER,
        save_embeddings=True,
        device="0",
    )

    assert empty is None
    assert launched.script == "sleap-nn"
    assert launched.args == [
        "predict",
        "-i",
        str(video),
        "-o",
        str(out),
        "-m",
        "detect",
        "-m",
        "embed",
        "--peak_threshold",
        "0.2",
        "--integral_refinement",
        "integral",
        "-d",
        "cuda:0",
        "-t",
        "--candidates_method",
        "local_queues",
        "--features",
        "embeddings",
        "--scoring_method",
        "cosine_sim",
        "--track_matching_method",
        "hungarian",
        "--tracking_window_size",
        "5",
        "--max_tracks",
        "4",
        "--save_embeddings",
        "slp",
    ]


def test_an_embedding_run_sends_the_models_in_order(
    tmp_path: Path, launched: Launched
) -> None:
    """The embedding model is last, after the detection models."""
    models = [tmp_path / "centroid", tmp_path / "centered", tmp_path / "embed"]

    _ = run_sleap_predict(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        model_paths=models,
        tracker=_APPEARANCE_TRACKER,
        save_embeddings=True,
    )

    sent = [launched.args[i + 1] for i, a in enumerate(launched.args) if a == "-m"]
    assert sent == [str(m) for m in models]


def test_an_embedding_run_sends_the_batch_size_only_when_it_is_not_the_default(
    tmp_path: Path, launched: Launched
) -> None:
    """The default batch size sends no ``-b``, which sets the embedder's batch too."""
    _ = run_sleap_predict(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        model_paths=["m"],
        tracker=_APPEARANCE_TRACKER,
        save_embeddings=True,
    )
    assert "-b" not in launched.args
    assert "--batch_size" not in launched.args

    _ = run_sleap_predict(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        model_paths=["m"],
        tracker=_APPEARANCE_TRACKER,
        save_embeddings=True,
        batch_size=16,
    )
    assert _value_of(launched.args, "-b") == "16"
    assert "--batch_size" not in launched.args


def test_an_embedding_run_translates_the_shared_options_as_a_pose_run_does(
    tmp_path: Path, launched: Launched
) -> None:
    _run_pose(
        tmp_path,
        tracker=SleapTrackerArgs(candidates_method="local_queues", max_tracks=5),
        max_instances=3,
        frames="0-99",
        peak_threshold=0.3,
        device="cpu",
    )
    tracked = launched.args

    _ = run_sleap_predict(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        model_paths=["m"],
        tracker=SleapTrackerArgs(
            features="embeddings",
            scoring_method="cosine_sim",
            candidates_method="local_queues",
            tracking_window_size=9,
            track_matching_method="greedy",
            max_tracks=5,
        ),
        save_embeddings=True,
        max_instances=3,
        frames="0-99",
        peak_threshold=0.3,
        device="cpu",
    )
    predicted = launched.args

    for option in ("-n", "--frames", "--peak_threshold", "-d", "--max_tracks"):
        assert _value_of(predicted, option) == _value_of(tracked, option)
    assert _value_of(predicted, "--tracking_window_size") == "9"
    assert _value_of(predicted, "--track_matching_method") == "greedy"


def test_an_embedding_run_omits_the_optional_options_when_not_given(
    tmp_path: Path, launched: Launched
) -> None:
    _ = run_sleap_predict(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        model_paths=["m"],
        tracker=SleapTrackerArgs(
            features="embeddings",
            scoring_method="cosine_sim",
            candidates_method="local_queues",
        ),
        save_embeddings=True,
    )

    for option in ("-n", "--max_tracks", "--frames", "-d", "--use_flow"):
        assert option not in launched.args


def test_an_embedding_run_appends_the_extra_settings_last(
    tmp_path: Path, launched: Launched
) -> None:
    """A flag such as ``--link_tracklets`` follows every option mosaic sends."""
    _ = run_sleap_predict(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        model_paths=["m"],
        tracker=_APPEARANCE_TRACKER,
        save_embeddings=True,
        extra_settings={"link_tracklets": True, "of_img_scale": 0.5, "gui": False},
    )

    assert launched.args[-3:] == ["--link_tracklets", "--of_img_scale", "0.5"]
    assert launched.args.index("--max_tracks") < launched.args.index("--link_tracklets")
    assert launched.args.index("--save_embeddings") < launched.args.index(
        "--link_tracklets"
    )


@pytest.mark.parametrize(
    "message",
    [
        "No detections to embed: the labels contain no instances.",
        "No detections found in v.mp4 to embed.",
    ],
)
def test_an_embedding_run_reports_an_empty_entry(
    tmp_path: Path, launched: Launched, message: str
) -> None:
    """Either usage error sleap-nn 0.3.5 exits with is an entry with no instance."""
    launched.exit_code = 2
    launched.stderr = f"loading\nError: {message}\n"

    empty = run_sleap_predict(
        tmp_path / "v.mp4",
        tmp_path / "out.slp",
        model_paths=["m"],
        tracker=_APPEARANCE_TRACKER,
        save_embeddings=True,
    )

    assert empty is not None
    assert message.startswith(empty.message)
    assert empty.argv == ("sleap-nn", *launched.args)
    assert not (tmp_path / "out.slp").exists()


def test_a_pose_run_raises_on_that_exit_rather_than_reporting_an_empty_entry(
    tmp_path: Path, launched: Launched
) -> None:
    """Only an embedding run maps the usage error, as a pose run did under ``track``."""
    launched.exit_code = 2
    launched.stderr = (
        "Error: No detections to embed: the labels contain no instances.\n"
    )

    with pytest.raises(SleapError):
        _run_pose(tmp_path, tracker=SleapTrackerArgs())


def test_a_run_fails_on_another_non_zero_exit(
    tmp_path: Path, launched: Launched
) -> None:
    launched.exit_code = 2
    launched.stderr = "Error: no such option: --features\n"

    with pytest.raises(SleapError):
        _ = run_sleap_predict(
            tmp_path / "v.mp4",
            tmp_path / "out.slp",
            model_paths=["m"],
            tracker=_APPEARANCE_TRACKER,
            save_embeddings=True,
        )


def test_the_phrase_on_a_clean_exit_is_not_an_empty_entry(
    tmp_path: Path, launched: Launched
) -> None:
    """Only a failed run is an empty entry: a clean one without output is lost."""
    launched.stdout = "No detections to embed\n"
    launched.writes_output = False

    with pytest.raises(FileNotFoundError):
        _ = run_sleap_predict(
            tmp_path / "v.mp4",
            tmp_path / "out.slp",
            model_paths=["m"],
            tracker=_APPEARANCE_TRACKER,
            save_embeddings=True,
        )


def test_a_run_without_output_or_notice_fails(
    tmp_path: Path, launched: Launched
) -> None:
    launched.writes_output = False

    with pytest.raises(FileNotFoundError):
        _run_pose(tmp_path)


def test_a_run_refuses_an_empty_model_list(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="model directory"):
        _ = run_sleap_predict(
            tmp_path / "v.mp4", tmp_path / "out.slp", model_paths=[], tracker=None
        )
