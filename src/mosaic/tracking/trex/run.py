"""Run T-Rex from the command line for video conversion and tracking.

This module provides Python wrappers around the ``trex`` CLI binary,
enabling headless (``-nowindow``) batch conversion and tracking of
animal videos.

Requires:
    The ``trex`` binary. Because the TRex conda package pins ``python=3.11`` and
    ``numpy=1.26``, it usually lives in its **own** conda env (e.g. ``track``)
    rather than the mosaic env. Every wrapper takes a
    :class:`~mosaic.core.pipeline.toolenv.ToolEnv` naming where it is, and
    :data:`TREX_ENV` reads that from the machine. In precedence order:

    * ``ToolEnv.conda_env`` / ``MOSAIC_TREX_CONDA_ENV`` -- run via
      ``conda run -n <env> trex`` (recommended for the two-env setup);
    * ``ToolEnv.bin_path`` / ``MOSAIC_TREX_BIN`` -- an explicit path to the
      binary;
    * otherwise ``trex`` is looked up on ``$PATH`` (single-env install).

    A POLO point model needs the POLO fork of Ultralytics in TRex's environment,
    which upstream Ultralytics cannot share. :data:`TREX_POLO_ENV` places a second
    TRex environment with the fork through ``MOSAIC_TREX_POLO_CONDA_ENV`` /
    ``MOSAIC_TREX_POLO_BIN``, and a run with such a model uses it when it is named.

    TRex initialises an OpenGL/GLFW context even headless, so on a server you
    need a display: run a virtual framebuffer (``Xvfb :99 -screen 0 ...``) and
    set ``ToolEnv.display`` to ``":99"`` (or set ``DISPLAY`` /
    ``MOSAIC_TREX_DISPLAY``). Do **not** wrap ``trex`` in ``xvfb-run`` on
    ``$PATH`` -- TRex relaunches itself, so a per-call ``xvfb-run`` wrapper
    fork-bombs; one persistent ``Xvfb`` is correct.

    Two TRex processes on one display contend for its OpenGL context, and the
    second one stalls without an error. Parallel TRex processes therefore each need
    their own display: :func:`run_trex_batch` takes one per worker.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
from dataclasses import dataclass, field, replace
from pathlib import Path
from multiprocessing.queues import SimpleQueue
from typing import Callable, Final, Sequence

from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.process_pool import caller_guarded_process_pool
from mosaic.core.pipeline.subprocess_util import command_summary, run_supervised
from mosaic.core.pipeline.toolenv import (
    ToolEnv,
    ToolExitError,
    ToolNotFoundError,
    display_overlay,
    missing_output_error,
    subprocess_env,
    tool_invocation,
)
from mosaic.tracking.trex.params import TrexParams

logger = logging.getLogger(__name__)

TREX_EXECUTABLE: Final = "trex"
"""Name of the executable that runs TRex in its environment."""


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class TRexNotFoundError(ToolNotFoundError):
    """Raised when the ``trex`` binary (or ``conda``) cannot be located."""

    default_message = (
        "The 'trex' binary was not found on $PATH.  "
        "Install T-Rex and ensure it is accessible.  "
        "See https://trex.run for installation instructions."
    )


class TRexError(ToolExitError):
    """Raised when a T-Rex subprocess exits with a non-zero return code."""

    tool_name = "T-Rex"


# TRex is a single binary, so an explicit MOSAIC_TREX_BIN names it directly.
TREX_ENV: Final = ToolEnv(
    tool="T-Rex",
    conda_env_var="MOSAIC_TREX_CONDA_ENV",
    bin_var="MOSAIC_TREX_BIN",
    bin_mode="direct",
    not_found=TRexNotFoundError,
    display_var="MOSAIC_TREX_DISPLAY",
)
"""Where TREx is launched from, as the machine's variables describe it.

A caller reaching a differently placed install states it once with
``TREX_ENV.placed(conda_env="track", display=":99")`` and passes the result to
whichever wrapper it calls.
"""

# The same TREx in an environment whose Ultralytics is the POLO fork. The fork
# installs under the distribution name ``ultralytics``, so it and upstream cannot
# share an environment, and only the fork loads a POLO point model. Placement
# only, like every value here: it names where TREx runs, never what a run is.
TREX_POLO_ENV: Final = ToolEnv(
    tool="T-Rex",
    conda_env_var="MOSAIC_TREX_POLO_CONDA_ENV",
    bin_var="MOSAIC_TREX_POLO_BIN",
    bin_mode="direct",
    not_found=TRexNotFoundError,
    display_var="MOSAIC_TREX_DISPLAY",
)
"""Where TREx is launched from for a POLO point model.

:func:`~mosaic.tracking.trex.model_env.trex_env_for_detect_model` chooses it, and
only when the machine names it: ``MOSAIC_TREX_POLO_CONDA_ENV`` or
``MOSAIC_TREX_POLO_BIN``. It shares :data:`TREX_ENV`'s display.
"""


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TRexConvertResult:
    """Result of a T-Rex video conversion."""

    pv_path: Path
    settings_path: Path
    background_path: Path | None
    stdout: str
    stderr: str


@dataclass
class TRexTrackResult:
    """Result of a T-Rex tracking run."""

    npz_paths: list[Path] = field(default_factory=list)
    results_path: Path | None = None
    settings_path: Path = field(default_factory=Path)
    stdout: str = ""
    stderr: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _trex_invocation(env: ToolEnv = TREX_ENV) -> list[str]:
    """Resolve how to launch ``trex``, returned as an argv prefix.

    The shared five-step ladder (:func:`tool_invocation`) applied to *env*.
    ``conda run`` puts the target environment's ``bin`` first on ``PATH``, which
    matters more here than for the other tools: TRex relaunches itself, and a
    self-relaunch has to find the real binary rather than a wrapper.
    """
    return tool_invocation(env, executable=TREX_EXECUTABLE)


def _is_nested(value: Sequence[JsonValue]) -> bool:
    """Does this sequence contain a sequence or a mapping?"""
    return any(isinstance(item, (list, tuple, dict)) for item in value)


def _build_args(params: dict[str, JsonValue]) -> list[str]:
    """Flatten a param dict into CLI ``-key value`` pairs.

    Booleans become bare flags (``-key``) when True and are omitted when
    False. ``None`` values are skipped.

    A flat sequence is written ``[a,b]``, which is what TREx's simple array
    parameters take and what mosaic has always sent for ``analysis_range``.

    A **nested** one is written as compact JSON instead, because Python's
    ``str`` of a nested list is its repr -- single quotes and spaces --
    which TREx's parameter parser does not accept. That made every nested
    parameter unreachable: ``output_fields``, which is how a user asks TREx
    to export a field such as ``blobid``, is a list of ``[name, [sources]]``
    pairs, so passing it through ``track_extra_settings`` produced argv TREx
    would reject. Scoping the change to nested values leaves every flat one
    byte-identical to what it was.
    """
    args: list[str] = []
    for key, value in params.items():
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                args.append(f"-{key}")
            continue
        if isinstance(value, (list, tuple)):
            if _is_nested(value):
                args.extend([f"-{key}", json.dumps(value, separators=(",", ":"))])
            else:
                args.extend([f"-{key}", f"[{','.join(str(item) for item in value)}]"])
            continue
        if isinstance(value, dict):
            args.extend([f"-{key}", json.dumps(value, separators=(",", ":"))])
            continue
        args.extend([f"-{key}", str(value)])
    return args


def _run_trex(
    args: list[str],
    *,
    idle_timeout: float,
    max_runtime: float | None = None,
    invocation: list[str] | None = None,
    env_overlay: dict[str, str] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    on_output: Callable[[str], None] | None = None,
    on_activity: Callable[[str], None] | None = None,
) -> tuple[str, str]:
    """Execute ``trex`` with *args* and return (stdout, stderr).

    *invocation* is the argv prefix from :func:`_trex_invocation` (defaults to
    the ``$PATH`` lookup). *env_overlay* is merged onto ``os.environ`` for the
    subprocess (e.g. ``{"DISPLAY": ":99"}``). *cancel_check*, when supplied,
    is polled while TRex runs; if it fires, TRex's whole process group is
    killed (it relaunches itself, so a group kill is required) and
    :class:`mosaic.core.pipeline.subprocess_util.ProcessCancelled` propagates.

    *idle_timeout* is an inactivity watchdog rather than a runtime ceiling:
    TRex prints progress while it is healthy, so a live long run keeps resetting
    it and a hung one does not. *max_runtime* is the absolute ceiling, and
    ``None`` leaves that to the caller or the queue.

    The subprocess always runs in its own process group (killable, orphan-safe)
    via :func:`run_supervised`.

    Raises :class:`TRexError` on non-zero exit.
    """
    cmd = [*(invocation or _trex_invocation()), *args]
    logger.info("Running: %s", command_summary(cmd))

    stdout, stderr, returncode = run_supervised(
        cmd,
        env=subprocess_env(env_overlay),
        cancel_check=cancel_check,
        timeout=max_runtime,
        idle_timeout=idle_timeout,
        on_output=on_output,
        on_activity=on_activity,
    )

    if returncode != 0:
        raise TRexError(cmd, returncode, stdout, stderr)

    return stdout, stderr


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _as_sources(video_path: Path | str | Sequence[Path | str]) -> list[Path]:
    """*video_path* as a non-empty list, whether one source was given or many.

    A bare ``str`` is a ``Sequence`` of characters, so the scalar case is tested
    for rather than fallen through to -- iterating it would turn one path into a
    list of one-character paths.
    """
    if isinstance(video_path, (str, Path)):
        return [Path(video_path)]
    sources = [Path(entry) for entry in video_path]
    if not sources:
        raise ValueError("a conversion needs at least one source video")
    return sources


def run_trex_convert(
    video_path: Path | str | Sequence[Path | str],
    output_dir: Path | str,
    *,
    params: TrexParams,
    detect_model_path: Path | None = None,
    output_name: str | None = None,
    env: ToolEnv = TREX_ENV,
    cancel_check: Callable[[], bool] | None = None,
    on_output: Callable[[str], None] | None = None,
    on_activity: Callable[[str], None] | None = None,
) -> TRexConvertResult:
    """Convert a raw video to T-Rex ``.pv`` format.

    Runs T-Rex in headless mode (``-nowindow -auto_quit``) to convert a
    video file, applying the specified detection model and parameters.

    Args:
        video_path: Input video file (e.g. ``.mp4``, ``.avi``), or **several** of them.
            T-Rex takes its ``source`` as a ``PathArray`` and sums the frame counts of
            every file it names into one length, so a sequence of clips converts into a
            *single* ``.pv`` with one continuous frame index: identities never break at
            a clip boundary, and ``analysis_range`` addresses the joined timeline rather
            than any one file.

            Two properties of that join are the caller's to manage, because T-Rex
            will not. It refuses clips of differing resolution, but it takes the
            frame rate from the **first file alone** without checking the others --
            so a session whose clips were recorded at different rates converts into a
            ``.pv`` that labels all of them with the first clip's rate. Every
            per-second quantity T-Rex then reports, and its own ``time`` array, is
            wrong for the rest. See
            :func:`mosaic.core.media.timeline.concatenated_timeline` for the
            reconstruction, and
            :func:`mosaic.core.pipeline.placement.retime_joined_frame` for what
            mosaic does with it.
        output_dir: Directory for output files (``.pv``, ``.settings``, background).
        params: The run's parameters. Every field the ``convert`` phase declares is read
            from here, along with the phase's inactivity and runtime bounds; the
            fields the ``track`` phase declares are ignored.
            :class:`~mosaic.tracking.trex.params.TrexParams` describes each one.
        detect_model_path: The detection weights file to hand T-Rex. A **resolved
            path**, not the reference ``params.detect_model`` holds: identity records
            what a model *is* and the executor needs where it is, and the two are
            different values. Unset sends no model.
        output_name: Stem for the ``.pv`` T-Rex writes, passed as its ``filename``
            setting. Left unset, T-Rex names the output itself -- after the single
            source's stem, or, for several sources sharing a parent, **after that parent
            directory**. So a joined conversion without this lands somewhere the caller
            did not choose and may not find. Not a T-Rex *setting* in mosaic's sense: it
            is a path, and paths never enter a run identifier.
        env: Where T-Rex is launched from -- conda environment, binary, ``DISPLAY``.
            Defaults to :data:`TREX_ENV`, which reads the machine's
            ``MOSAIC_TREX_*`` variables. Placement never enters a run identifier.
        cancel_check: Polled while T-Rex runs; if it fires, T-Rex's whole process group
            is killed and ``ProcessCancelled`` propagates.
        on_output: Called with each line T-Rex prints to standard output, for a caller
            parsing progress out of them.
        on_activity: Called with each line on either stream, for a caller refreshing an
            in-flight claim: what proves the tool alive is that it spoke at all.

    Returns:
        Paths to the generated ``.pv``, ``.settings``, and background files.

    Raises:
        TRexNotFoundError: If the ``trex`` binary is not on ``$PATH``.
        TRexError: If T-Rex exits with a non-zero return code.
        FileNotFoundError: If the expected ``.pv`` output file is not found after
            conversion.
    """
    sources = _as_sources(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # One path stays a bare string, several become T-Rex's `[a,b,c]` PathArray
    # literal -- which is what `_build_args` renders a flat list as already.
    settings: dict[str, JsonValue] = {
        "i": str(sources[0]) if len(sources) == 1 else [str(p) for p in sources],
        "task": "convert",
        "nowindow": True,
        "auto_quit": True,
        "d": str(output_dir),
        "detect_type": params.detect_type,
        "detect_conf_threshold": params.detect_conf_threshold,
        "detect_iou_threshold": params.detect_iou_threshold,
        "track_max_individuals": params.track_max_individuals,
        "cm_per_pixel": params.cm_per_pixel,
        "meta_encoding": params.meta_encoding,
    }
    if output_name is not None:
        settings["filename"] = str(output_dir / f"{output_name}.pv")
    if detect_model_path is not None:
        settings["m"] = str(detect_model_path)
    if params.convert_extra_settings:
        settings.update(params.convert_extra_settings)

    stdout, stderr = _run_trex(
        _build_args(settings),
        idle_timeout=params.idle_timeout,
        max_runtime=params.max_runtime,
        invocation=_trex_invocation(env),
        env_overlay=display_overlay(env),
        cancel_check=cancel_check,
        on_output=on_output,
        on_activity=on_activity,
    )

    # Locate output files. `output_name` pins the stem when it was given;
    # otherwise T-Rex named the output after the single source.
    stem = output_name if output_name is not None else sources[0].stem
    pv_path = output_dir / f"{stem}.pv"
    if not pv_path.exists():
        # T-Rex may place the .pv next to the source video
        pv_alt = sources[0].parent / f"{stem}.pv"
        if pv_alt.exists():
            pv_path = pv_alt
        else:
            raise missing_output_error("T-Rex", pv_path, stdout, stderr)

    settings_path = output_dir / f"{stem}.settings"
    if not settings_path.exists():
        settings_path = sources[0].parent / f"{stem}.settings"

    bg_path = output_dir / f"average_{stem}.png"
    if not bg_path.exists():
        bg_path = None

    return TRexConvertResult(
        pv_path=pv_path,
        settings_path=settings_path,
        background_path=bg_path,
        stdout=stdout,
        stderr=stderr,
    )


# Each entry is the column's name beside the list of modifiers it is exported
# under. Typed as the JSON values they are, because that is what they reach the
# settings dictionary as; a list of lists is invariant and would not assign.
TREX_DEFAULT_OUTPUT_FIELDS: Final[list[JsonValue]] = [
    ["X", ["RAW", "WCENTROID"]],
    ["Y", ["RAW", "WCENTROID"]],
    ["X", ["RAW", "HEAD"]],
    ["Y", ["RAW", "HEAD"]],
    ["VX", ["RAW", "HEAD"]],
    ["VY", ["RAW", "HEAD"]],
    ["AX", ["RAW", "HEAD"]],
    ["AY", ["RAW", "HEAD"]],
    ["ANGLE", ["RAW"]],
    ["ANGULAR_V", ["RAW"]],
    ["ANGULAR_A", ["RAW"]],
    ["MIDLINE_OFFSET", ["RAW"]],
    ["normalized_midline", ["RAW"]],
    ["midline_length", ["RAW"]],
    ["midline_x", ["RAW"]],
    ["midline_y", ["RAW"]],
    ["midline_segment_length", ["RAW"]],
    ["SPEED", ["RAW", "WCENTROID"]],
    ["SPEED", ["RAW", "PCENTROID"]],
    ["SPEED", ["RAW", "HEAD"]],
    ["BORDER_DISTANCE", ["PCENTROID"]],
    ["time", []],
    ["timestamp", []],
    ["frame", []],
    ["missing", []],
    ["num_pixels", []],
    ["ACCELERATION", ["RAW", "PCENTROID"]],
    ["ACCELERATION", ["RAW", "WCENTROID"]],
]
"""TREx's own default for ``output_fields``, restated.

Restated because ``output_fields`` is a **value, not a delta**: assigning it
replaces this list rather than extending it, and TREx offers no spelling that
appends. Sending the keypoint columns alone therefore drops ``frame``, ``time``
and ``X``/``Y`` -- the columns the NPZ converter reads -- and the entry does not
survive the bridge. Measured on TREx 2.0.0: 38 exported keys become 22.

Kept in mosaic rather than read back from TREx because there is nowhere to read
it from: the value only appears in TREx's parameter reference and in a settings
file it writes after a run, neither of which is available when the argv is
built. It changes about as often as the integration version does, and a drift
shows up as a column vanishing from ``tracks/``, which
``test_trex_output_fields`` pins.
"""


def pose_output_fields(n_keypoints: int) -> list[JsonValue]:
    """The ``poseX<i>``/``poseY<i>`` entries for a model with *n_keypoints*.

    The naming is TREx's own: :func:`list_auto_pose_fields` builds exactly these
    when it can, so a table produced this way is indistinguishable from one TREx
    named itself.

    Args:
        n_keypoints: How many keypoints the detection model reports. Zero or
            fewer yields no fields.

    Returns:
        One ``[name, []]`` pair per coordinate, X before Y within a keypoint.
    """
    return [
        [f"pose{axis}{index}", []]
        for index in range(max(0, n_keypoints))
        for axis in ("X", "Y")
    ]


def run_trex_track(
    pv_path: Path | str,
    output_dir: Path | str,
    *,
    params: TrexParams,
    vi_model_path: Path | None = None,
    settings_path: Path | str | None = None,
    env: ToolEnv = TREX_ENV,
    cancel_check: Callable[[], bool] | None = None,
    on_output: Callable[[str], None] | None = None,
    on_activity: Callable[[str], None] | None = None,
) -> TRexTrackResult:
    """Track individuals in a converted ``.pv`` video.

    Runs T-Rex in headless mode to perform tracking and (optionally)
    visual-identification training.

    Args:
        pv_path: Converted T-Rex ``.pv`` file.
        output_dir: Directory for output NPZ and results files.
        params: The run's parameters. Every field the ``track`` phase declares is read
            from here, along with the phase's inactivity and runtime bounds; the
            fields the ``convert`` phase declares are ignored.
            :class:`~mosaic.tracking.trex.params.TrexParams` describes each one.
        vi_model_path: The identity weights file to hand T-Rex. A **resolved path**, not
            the reference ``params.visual_identification_model_path`` holds, for the
            reason :func:`run_trex_convert` gives for its detection model. Unset sends
            no model.
        settings_path: The conversion's ``.settings`` file, passed to T-Rex as ``-s``.

            **Naming it is what carries the detection parameters into tracking.**
            Re-opening a ``.pv`` from the command line always takes T-Rex's
            restricted read-back path, which recovers only ``meta_encoding``,
            ``meta_source_path``, ``meta_video_size``, ``meta_real_width``,
            ``frame_rate``, ``cm_per_pixel`` and ``detect_type`` from the file
            itself; everything else comes from compiled defaults, from the defaults
            that ``detect_type`` implies, and from this file. T-Rex looks for one
            implicitly at ``<output_dir>/<pv stem>.settings`` and **not** beside the
            ``.pv``, so once a conversion is shared the implicit lookup finds
            nothing and says nothing. Passed as an absolute path it is honoured
            verbatim, and a named-but-missing file is an error rather than silence.
        env, cancel_check, on_output, on_activity: As :func:`run_trex_convert` takes
            them.

    Returns:
        Paths to per-individual NPZ files and the results file.

    Raises:
        TRexNotFoundError: If the ``trex`` binary is not on ``$PATH``.
        TRexError: If T-Rex exits with a non-zero return code.
    """
    pv_path = Path(pv_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    settings: dict[str, JsonValue] = {
        "i": str(pv_path),
        "task": "track",
        "nowindow": True,
        "auto_quit": True,
        "d": str(output_dir),
        "track_max_individuals": params.track_max_individuals,
        "track_max_speed": params.track_max_speed,
        "track_max_reassign_time": params.track_max_reassign_time,
        "track_trusted_probability": params.track_trusted_probability,
    }
    if params.analysis_range is not None:
        settings["analysis_range"] = list(params.analysis_range)
    if vi_model_path is not None:
        settings["visual_identification_model_path"] = str(vi_model_path)
    if params.auto_train:
        settings["auto_train"] = True
    if params.detect_keypoint_count:
        # Before the track_extra_settings update below, so an explicit
        # output_fields from the caller replaces this rather than the reverse.
        settings["output_fields"] = TREX_DEFAULT_OUTPUT_FIELDS + pose_output_fields(
            params.detect_keypoint_count
        )
    if settings_path is not None:
        # Absolute, because a relative one is resolved under `output_dir` and
        # the conversion this names generally does not live there.
        settings["s"] = str(Path(settings_path).resolve())
    if params.track_extra_settings:
        settings.update(params.track_extra_settings)

    stdout, stderr = _run_trex(
        _build_args(settings),
        idle_timeout=params.idle_timeout,
        max_runtime=params.max_runtime,
        invocation=_trex_invocation(env),
        env_overlay=display_overlay(env),
        cancel_check=cancel_check,
        on_output=on_output,
        on_activity=on_activity,
    )

    # Locate output files
    data_dir = output_dir / "data"
    npz_paths: list[Path] = []
    if data_dir.is_dir():
        npz_paths = sorted(data_dir.glob("*.npz"))

    stem = pv_path.stem
    results_path = output_dir / f"{stem}.results"
    if not results_path.exists():
        results_path = None

    settings_path = output_dir / f"{stem}.settings"
    if not settings_path.exists():
        settings_path = pv_path.with_suffix(".settings")

    return TRexTrackResult(
        npz_paths=npz_paths,
        results_path=results_path,
        settings_path=settings_path,
        stdout=stdout,
        stderr=stderr,
    )


def _convert_and_track_single(
    video_path: Path,
    output_dir: Path,
    params: TrexParams,
    detect_model_path: Path | None,
    vi_model_path: Path | None,
    env: ToolEnv,
) -> TRexTrackResult:
    """Convert and track a single video (for use with ProcessPoolExecutor)."""
    vid_output = output_dir / video_path.stem
    convert_result = run_trex_convert(
        video_path,
        vid_output,
        params=params,
        detect_model_path=detect_model_path,
        env=env,
    )
    return run_trex_track(
        convert_result.pv_path,
        vid_output,
        params=params,
        vi_model_path=vi_model_path,
        env=env,
    )


_worker_display: str = ""
"""The display this pool worker owns, set once by :func:`_claim_worker_display`."""


def _claim_worker_display(free_displays: SimpleQueue[str]) -> None:
    """Take one display from *free_displays* for the life of this pool worker."""
    global _worker_display
    _worker_display = free_displays.get()


def _convert_and_track_on_worker_display(
    video_path: Path,
    output_dir: Path,
    params: TrexParams,
    detect_model_path: Path | None,
    vi_model_path: Path | None,
    env: ToolEnv,
) -> TRexTrackResult:
    """Convert and track one video on the display this pool worker owns."""
    return _convert_and_track_single(
        video_path,
        output_dir,
        params,
        detect_model_path,
        vi_model_path,
        replace(env, display=_worker_display),
    )


def _check_worker_displays(
    parallel_workers: int, displays: Sequence[str] | None
) -> list[str]:
    """Return the first *parallel_workers* displays, or raise when there are fewer."""
    if displays is None or len(displays) < parallel_workers:
        given = 0 if displays is None else len(displays)
        raise ValueError(
            f"parallel_workers={parallel_workers} needs one display per worker, but "
            f"displays names {given}. TRex processes that share an X display stall "
            "without an error. Start one Xvfb per worker and pass their names, for "
            'example displays=[":98", ":99"].'
        )
    chosen = list(displays[:parallel_workers])
    if any(not name.strip() for name in chosen):
        raise ValueError(
            f"displays holds a blank name {chosen!r}; a blank display defers to the "
            "caller's own DISPLAY, which every worker would share."
        )
    return chosen


def run_trex_batch(
    video_paths: Sequence[Path | str],
    output_dir: Path | str,
    *,
    params: TrexParams,
    detect_model_path: Path | None = None,
    vi_model_path: Path | None = None,
    parallel_workers: int = 1,
    displays: Sequence[str] | None = None,
    env: ToolEnv = TREX_ENV,
) -> list[TRexTrackResult]:
    """Convert and track multiple videos.

    Each video is converted to ``.pv`` format and then tracked, with
    output placed in a per-video subdirectory under *output_dir*.

    One *params* drives both phases of every video, so each phase reads the
    fields it declares: the conversion sends ``convert_extra_settings`` and the
    detection knobs, the tracking sends ``track_extra_settings`` and the
    tracking knobs, and ``track_max_individuals`` reaches both. Nothing about a
    run is per video except the video, and in a parallel run the display of its
    worker.

    TRex opens an OpenGL context on its X display, and two TRex processes on one
    display stall: the second runs without end, uses almost no GPU, writes nothing
    and reports no error. A parallel run therefore needs one display per worker
    (*displays*) and refuses to start without them.

    This wrapper writes no run index, no markers and no tracks tables. It is the
    plain loop for a notebook; :func:`mosaic.tracking.trex.run_trex` is the
    tracked, resumable, dataset-addressed form.

    Args:
        video_paths: Input video files to process.
        output_dir: Root output directory.
        params: The parameters both phases read, applied to every video.
        detect_model_path: Resolved detection weights, as :func:`run_trex_convert` takes
            them.
        vi_model_path: Resolved identity weights, as :func:`run_trex_track` takes them.
        parallel_workers: Number of parallel workers (default 1 = sequential).
            Above 1, every worker needs its own X display, so *displays* must name
            at least this many.
        displays: One X display name per worker, such as ``[":98", ":99"]``, each
            served by its own running ``Xvfb``. Read only when *parallel_workers*
            is above 1, where each worker takes one display and keeps it for every
            video it runs, in place of ``env.display``. Names beyond
            *parallel_workers* are not used. Repeating a name puts two workers on
            one display, which stalls on a virtual framebuffer.
        env: Where T-Rex is launched from, as :func:`run_trex_convert` takes it.

    Returns:
        One result per video, in the same order as *video_paths*.

    Raises:
        ValueError: *parallel_workers* is above 1 and *displays* names fewer
            displays than workers, or one of the first *parallel_workers* names is
            blank. Nothing is created or started.
    """
    worker_displays = (
        _check_worker_displays(parallel_workers, displays)
        if parallel_workers > 1
        else []
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = [Path(p) for p in video_paths]

    if parallel_workers <= 1:
        results: list[TRexTrackResult] = []
        for video in paths:
            logger.info("Processing %s ...", video.name)
            results.append(
                _convert_and_track_single(
                    video, output_dir, params, detect_model_path, vi_model_path, env
                )
            )
        return results

    free_displays = multiprocessing.get_context().SimpleQueue()
    for name in worker_displays:
        free_displays.put(name)
    with caller_guarded_process_pool(
        parallel_workers, initializer=_claim_worker_display, initargs=(free_displays,)
    ) as pool:
        futures = [
            pool.submit(
                _convert_and_track_on_worker_display,
                video,
                output_dir,
                params,
                detect_model_path,
                vi_model_path,
                env,
            )
            for video in paths
        ]
        return [future.result() for future in futures]
