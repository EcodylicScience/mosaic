"""Define the pre-processing op, its parameters, and the run identifier they mint.

A media variant is named ``preprocess.<version>-<digest>``, where the digest is
taken over :func:`preprocess_identity_payload`: each step with its version, in
order, the upstream variant, the labeled rate when one is set, the codec and the
quality the encode resolves to. The identifier is a function of the parameters
alone, and a variant chained after another names it through ``media``.

:class:`PreprocessOp` writes one variant file for each camera of each scoped entry.
It reads the camera's media, one clip at a time, or the upstream variant's file of
that camera when ``media`` names one. It applies the steps to every selected frame
and encodes the frames to a partial file, which is counted before it is renamed
into place. The row written beside the variants records the file's placement in
its camera's source, the file's probed facts and the composition of the entry's
media. A consumer reads the row instead of probing the file.
"""

from __future__ import annotations

import dataclasses
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal, Protocol, Self

import cv2
import numpy as np
from mosaic_media import MediaFacts, MediaProbeError, probe_media
from mosaic_media.ffmpeg import (
    failed_message,
    not_found_message,
    timed_out_message,
)
from mosaic_media.transcode import TranscodeError
from pydantic import Field, model_validator

from mosaic.core.entry import CameraEntry, Entry, entry_label
from mosaic.core.json_object import JSON_OBJECT
from mosaic.core.helpers import make_entry_key
from mosaic.core.json_value import JsonValue
from mosaic.core.media.preprocess.crop import MIN_CROP_SIDE
from mosaic.core.media.preprocess.geometry import FrameMap, Placement
from mosaic.core.media.preprocess.registry import Frame, FrameFn, MediaStep
from mosaic.core.media.preprocess.specs import MediaStepSpec
from mosaic.core.media.store_division import StoreWindow
from mosaic.core.media.timeline import ConcatenatedTimeline, concatenated_timeline
from mosaic.core.media.video_io import FFmpegVideoWriter, open_frame_reader
from mosaic.core.params import HASH_EXCLUDE, Declared, Params, has_fields
from mosaic.core.pipeline._utils import ResolvedScope, atomic_write, staging_path
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.composition import compositions_disagree
from mosaic.core.pipeline.encoder_requirement import require_encoder
from mosaic.core.pipeline.entry_cameras import (
    ResolvedEntryMedia,
    resolve_entry_media,
)
from mosaic.core.pipeline.entry_claim import (
    ClaimLost,
    EntryHold,
    holding_entry,
    release_entry,
    take_entry,
    throttled_refresh,
    wait_for_entry,
)
from mosaic.core.pipeline.identity_scheme import write_identity_scheme
from mosaic.core.pipeline.job import Cancelled
from mosaic.core.pipeline.markers import InflightMarker
from mosaic.core.pipeline.op_identity import OP_IDENTITY_SCHEME, op_run_id
from mosaic.core.pipeline.ops import Op, OpIdentity, register_op
from mosaic.core.pipeline.preprocess_index import (
    MediaVariantDriftedError,
    MediaVariantRow,
    media_variant_index,
    build_media_variant_row,
    media_variant_rows,
    write_media_variant_row,
)
from mosaic.core.pipeline.preprocess_layout import (
    PREPROCESS_KIND,
    media_variant_index_path,
    media_variant_path,
    media_variant_recipe_path,
    media_variant_run_root,
    media_variant_work_root,
)
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.sequence_index import media_compositions_for
from mosaic.core.pipeline.stream_copy import coded_frame_count
from mosaic.core.pipeline.variant_source import VariantLookup, VariantSource

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset, ResolvedScopeEntry
    from mosaic.core.pipeline.job import JobContext

__all__ = [
    "AV1_DEFAULT_QUALITY",
    "H264_DEFAULT_CRF",
    "PREPROCESS_VERSION",
    "H264PipeWriter",
    "PreprocessOp",
    "PreprocessParams",
    "PreprocessRefused",
    "VariantCodec",
    "VariantWriter",
    "open_variant_writer",
    "preprocess_entry_failures",
    "preprocess_identity",
    "preprocess_identity_payload",
    "resolved_quality",
]

PREPROCESS_VERSION: Final = "0.1"
"""The op version, the visible segment of every variant's run identifier."""

# Equal to mosaic-media's ANALYSIS_ENCODING.quality, the rate that an analysis
# transcode encodes at. It is copied here rather than read from there, because
# the resolved quality enters the run identifier, which must stay fixed when the
# installed mosaic-media changes its default.
AV1_DEFAULT_QUALITY: Final = 14
"""The SVT-AV1 CRF that an ``av1`` variant is encoded at when ``quality`` is unset."""

# Provisional, until the rate at which Lightning Pose's detections on an H.264
# variant match its detections on the source is measured.
H264_DEFAULT_CRF: Final = 16
"""The x264 CRF that an ``h264`` variant is encoded at when ``quality`` is unset."""

type VariantCodec = Literal["av1", "h264"]
"""The codecs that a variant can be encoded in."""


@dataclass(frozen=True, slots=True)
class _QualityScale:
    """One codec's constant-rate-factor scale and the default taken on it."""

    name: str
    maximum: int
    default: int


_QUALITY_SCALES: Final[dict[VariantCodec, _QualityScale]] = {
    "av1": _QualityScale("SVT-AV1 CRF", 63, AV1_DEFAULT_QUALITY),
    "h264": _QualityScale("x264 CRF", 51, H264_DEFAULT_CRF),
}
"""Each codec's quality scale, which starts at 0 on both."""

_STEPS_DESCRIPTION = (
    "The steps applied to each frame, in order. Every position and frame number "
    "that a step names is in the entry media's pixels and frames, whatever the "
    "step's position in the list. Empty only with codec 'h264', which copies "
    "every frame of the source into H.264."
)

_MEDIA_DESCRIPTION = (
    "The run identifier of a variant to read in place of the entry media. These "
    "steps then apply after that variant's. Empty reads the entry media."
)

_FPS_DESCRIPTION = (
    "The frame rate that the output file is labeled at, which sets its frames' "
    "timestamps and therefore the time base of a tool's per-second thresholds. "
    "Unset, it is the rate that the kept frames were recorded at: the first clip's "
    "rate divided by the decimation. Under any other label the tracker's "
    "per-second columns are scaled by the label instead of the recording rate, and "
    "they are dropped when its table is mapped back."
)

_CODEC_DESCRIPTION = (
    "The output codec. 'h264' is a fallback for a decoder without AV1 support, "
    "such as the DALI 2.3 video reader in Lightning Pose. It needs an ffmpeg built "
    "with libx264."
)

_QUALITY_DESCRIPTION = (
    "The encoder's constant rate factor, on the chosen codec's scale, where "
    f"lower is better: SVT-AV1 CRF from 0 to {_QUALITY_SCALES['av1'].maximum} for "
    f"'av1', x264 CRF from 0 to {_QUALITY_SCALES['h264'].maximum} for 'h264'. "
    f"Unset uses mosaic's default, {AV1_DEFAULT_QUALITY} for AV1 and "
    f"{H264_DEFAULT_CRF} for H.264."
)

_ALLOW_HARDWARE_DESCRIPTION = (
    "Permit the av1_nvenc hardware encoder where the machine offers a usable one. "
    "The encode falls back to the CPU encoder where it does not, and an 'h264' "
    "variant always encodes on the CPU. As a permission, it leaves the variant's "
    "run identifier unchanged."
)


class PreprocessParams(Params):
    """Declare the settings that make one media variant from its source.

    The source is the entry media or another variant. A run's entries are an
    argument to the run and are not part of these settings. The run identifier is
    minted from these settings alone, and covering more entries writes more files
    under the same identifier.
    """

    steps: Annotated[list[MediaStepSpec], Declared(_STEPS_DESCRIPTION)]
    # The shape of a run identifier is not checked here, because a recipe validates
    # its steps with a placeholder that stands for a reference to another step.
    media: Annotated[str, Declared(_MEDIA_DESCRIPTION)] = ""
    fps: Annotated[
        float | None,
        Field(gt=0.0, allow_inf_nan=False),
        Declared(_FPS_DESCRIPTION, unit="fps"),
    ] = None
    codec: Annotated[VariantCodec, Declared(_CODEC_DESCRIPTION)] = "av1"
    quality: Annotated[int | None, Field(ge=0), Declared(_QUALITY_DESCRIPTION)] = None
    allow_hardware: Annotated[
        bool, HASH_EXCLUDE, Declared(_ALLOW_HARDWARE_DESCRIPTION)
    ] = False

    @model_validator(mode="after")
    def _refuse_no_steps_in_av1(self) -> Self:
        """Refuse an AV1 variant without steps.

        A subclass without ``steps`` or ``codec`` returns without a verdict.
        """
        if not has_fields(self, "steps", "codec"):
            return self
        # A step-less H.264 variant is the source re-encoded for a decoder without
        # AV1. A step-less AV1 variant changes nothing a consumer reads.
        if not self.steps and self.codec == "av1":
            message = (
                "an AV1 variant needs at least one step. The step-less AV1 variant "
                "is the entry media itself. Leave `media` empty on the consumer "
                "instead"
            )
            raise ValueError(message)
        return self

    @model_validator(mode="after")
    def _refuse_a_quality_off_the_scale(self) -> Self:
        """Refuse a quality above the maximum of the codec's scale.

        A subclass without ``codec`` or ``quality`` returns without a verdict.
        """
        if not has_fields(self, "codec", "quality"):
            return self
        # The field declares the lower bound, which is 0 on every scale.
        scale = _QUALITY_SCALES[self.codec]
        if self.quality is not None and self.quality > scale.maximum:
            message = (
                f"quality {self.quality} is off the {self.codec} scale. "
                f"{scale.name} runs from 0 to {scale.maximum}"
            )
            raise ValueError(message)
        return self


def resolved_quality(params: PreprocessParams) -> int:
    """Return the quality of *params* when set, or else its codec's default."""
    if params.quality is not None:
        return params.quality
    return _QUALITY_SCALES[params.codec].default


def _step_terms(step: MediaStep) -> dict[str, JsonValue]:
    """Return *step* as identity terms: its parameters, name and version."""
    # The dump already contains the ``step`` discriminator, which equals the name.
    terms = JSON_OBJECT.validate_python(step.identity_dump())
    return {**terms, "step": step.name, "version": step.version}


def preprocess_identity_payload(params: PreprocessParams) -> dict[str, JsonValue]:
    """Return the payload that a variant's run identifier digests.

    The steps keep their order, since a crop then a mask and a mask then a crop
    are different recipes. ``quality`` is the resolved value, and leaving it unset
    or naming the default gives one variant. ``fps`` enters only when it is set,
    and ``allow_hardware`` never does.
    """
    payload: dict[str, JsonValue] = {
        "steps": [_step_terms(step) for step in params.steps],
        "media": params.media,
        "codec": params.codec,
        "quality": resolved_quality(params),
    }
    if params.fps is not None:
        payload["fps"] = params.fps
    return payload


def preprocess_identity(params: PreprocessParams) -> OpIdentity:
    """Return the run identifier of the variant that *params* describes."""
    payload = preprocess_identity_payload(params)
    return OpIdentity(run_id=op_run_id(PREPROCESS_KIND, PREPROCESS_VERSION, payload))


# --- the op ------------------------------------------------------------------


_ENCODE_IDLE_SECONDS: Final = 600.0
"""How long a claim on an entry lasts without a refresh, before the grace.

A timer re-stamps the claim through the whole encode, including the encoder's
close and the count and probe of its file, and every decoded frame refreshes it
too. The value bounds the gap between those refreshes, and what a killed process
leaves standing.
"""

_H264_FINISH_TIMEOUT_SECONDS: Final = 3600.0
"""The time that ffmpeg may take to finish an H.264 variant after its input closes."""


class PreprocessRefused(ValueError):
    """The op cannot apply the recipe to one camera of its entries.

    The recipe has a crop or mask outside the camera's frame, steps that do not
    select a frame, or a frame size that the encoder cannot encode. The message names
    the entry and the camera. It is raised for the whole run, before any entry is
    decoded, when the recipe is refused for every camera of an entry. Otherwise the
    camera fails alone.
    """


class VariantWriter(Protocol):
    """Define the writer that the op encodes a variant's frames through.

    ``FFmpegVideoWriter`` writes AV1 in this process, and :class:`H264PipeWriter`
    writes H.264 through an ffmpeg subprocess.
    """

    def write(self, frame: Frame) -> None:
        """Encode one ``H x W x 3`` BGR frame."""
        ...

    def close(self) -> None:
        """Finish the file."""
        ...

    @property
    def frames_written(self) -> int:
        """The number of frames that :meth:`write` has taken."""
        ...

    @property
    def encoder_name(self) -> str:
        """The encoder that the file is written with, recorded on the variant's row."""
        ...


class H264PipeWriter:
    """Write BGR frames to an H.264 mp4 by piping them to an ffmpeg subprocess.

    libx264 runs in a separate process to keep a GPL encoder out of this one. The
    file is yuv420p, the pixel format that an AV1 variant has too. ffmpeg converts
    the BGR frames with swscale's ``accurate_rnd`` rounding. Its default rounding
    darkens each channel by up to 3 gray levels per encode. ffmpeg writes its error
    output to a temporary file instead of a pipe. A verbose encoder cannot block on
    an undrained pipe, and the output is quoted in the error when ffmpeg fails.
    """

    def __init__(
        self, path: Path, width: int, height: int, fps: float, *, crf: int
    ) -> None:
        self._path = path
        self._shape = (height, width, 3)
        self._frames_written = 0
        self._closed = False
        self._action = f"encoding {path.name} as H.264"
        rate = Fraction(fps).limit_denominator(1_000_000)
        command = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{rate.numerator}/{rate.denominator}",
            "-i",
            "-",
            "-sws_flags",
            "accurate_rnd",
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ]
        self._stderr = tempfile.TemporaryFile()
        try:
            self._process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self._stderr,
            )
        except FileNotFoundError as exc:
            self._stderr.close()
            raise TranscodeError(not_found_message("ffmpeg", exc)) from exc

    @property
    def frames_written(self) -> int:
        """The number of frames that :meth:`write` has passed to ffmpeg."""
        return self._frames_written

    @property
    def encoder_name(self) -> str:
        """Always ``libx264``."""
        return "libx264"

    def write(self, frame: Frame) -> None:
        """Hand one ``H x W x 3`` BGR frame to ffmpeg.

        Raises:
            ValueError: If *frame* is not a uint8 image of the writer's size.
            TranscodeError: If the writer is closed, or ffmpeg has exited.
        """
        if self._closed:
            message = f"the H.264 writer for {self._path.name} is closed"
            raise TranscodeError(message)
        if frame.shape != self._shape or frame.dtype != np.uint8:
            message = (
                f"a frame of shape {tuple(frame.shape)} and type {frame.dtype} does "
                f"not fit the writer's {self._shape} uint8 frames"
            )
            raise ValueError(message)
        stdin = self._process.stdin
        if stdin is None:
            message = f"ffmpeg was started without an input pipe for {self._path.name}"
            raise TranscodeError(message)
        try:
            _ = stdin.write(np.ascontiguousarray(frame).tobytes())
        except BrokenPipeError as exc:
            self._closed = True
            _ = self._process.wait()
            raise TranscodeError(self._failure()) from exc
        self._frames_written += 1

    def close(self) -> None:
        """Close ffmpeg's input and wait for it to finish the file.

        Raises:
            TranscodeError: If ffmpeg exits with an error or does not finish in
                time. The message contains ffmpeg's error output.
        """
        if self._closed:
            return
        self._closed = True
        stdin = self._process.stdin
        try:
            if stdin is not None:
                stdin.close()
        except BrokenPipeError:
            pass
        try:
            returncode = self._process.wait(timeout=_H264_FINISH_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired as exc:
            self._process.kill()
            _ = self._process.wait()
            self._stderr.close()
            message = timed_out_message(
                "ffmpeg", self._action, timeout=_H264_FINISH_TIMEOUT_SECONDS
            )
            raise TranscodeError(message) from exc
        if returncode != 0:
            raise TranscodeError(self._failure())
        self._stderr.close()

    def _failure(self) -> str:
        """Return the failure message, with ffmpeg's error output."""
        _ = self._stderr.seek(0)
        detail = self._stderr.read().decode(errors="replace")
        self._stderr.close()
        return failed_message("ffmpeg", self._action, detail)


def open_variant_writer(
    params: PreprocessParams, path: Path, width: int, height: int, fps: float
) -> VariantWriter:
    """Return the writer that encodes a *width* x *height* variant to *path* at *fps*.

    *params* sets the codec and quality. ``allow_hardware`` applies only to the AV1
    writer, which falls back to the CPU encoder where the hardware one is not
    usable.
    """
    quality = resolved_quality(params)
    if params.codec == "h264":
        return H264PipeWriter(path, width, height, fps, crf=quality)
    return FFmpegVideoWriter(
        path, width, height, fps, av1_crf=quality, hwaccel=params.allow_hardware
    )


@dataclass(frozen=True, slots=True)
class _CameraMedia:
    """A camera's clips, read one at a time and placed on one frame axis.

    ``windows`` are the chunks of each store that a division reads, parallel
    to ``paths``.
    """

    paths: tuple[Path, ...]
    facts: tuple[MediaFacts, ...]
    windows: tuple[StoreWindow | None, ...]
    timeline: ConcatenatedTimeline


@dataclass(frozen=True, slots=True)
class _CameraPlan:
    """The run's plan for one camera of an entry, fixed before any is decoded."""

    group: str
    sequence: str
    camera: str
    source: _CameraMedia | VariantSource
    start: Placement
    final: Placement
    composition: str

    @property
    def key(self) -> str:
        """The key of the entry, whose cameras share one claim."""
        return make_entry_key(self.group, self.sequence)

    @property
    def camera_entry(self) -> CameraEntry:
        return (self.group, self.sequence, self.camera)

    @property
    def label(self) -> str:
        """The camera's label in the run-log, the entry's key where it has no name."""
        return entry_label(self.camera_entry)


type _EntryCamera = tuple[Entry, str]
"""An entry of the scope and one of its cameras, ``""`` for the entry as a whole."""


@dataclass(frozen=True, slots=True)
class _CameraFailure:
    """Why a camera is not encoded, and the label that the run-log gives it."""

    label: str
    error: Exception


@dataclass(frozen=True, slots=True)
class _ScopePlan:
    """What a run does for each camera of its scope.

    Attributes:
        plans: The cameras that the recipe fits, in the order of the entries.
        failures: The failure of each other camera. An entry whose media does not
            resolve fails once, under the camera ``""``.
        refusal: The refusal of the first entry whose every camera the recipe does
            not fit, which the whole run is refused with.
    """

    plans: list[_CameraPlan]
    failures: dict[_EntryCamera, _CameraFailure]
    refusal: PreprocessRefused | None


@dataclass(frozen=True, slots=True)
class _ScopeReads:
    """The reads that a scope's entries are checked against, each made once.

    Attributes:
        cameras: Each entry's cameras, or the error that explains why it has none.
        compositions: The current media composition of each entry whose media
            resolves.
        upstream: The variant that ``media`` names, read for every entry, or
            ``None`` when the recipe reads the entry media.
    """

    cameras: Mapping[Entry, ResolvedEntryMedia]
    compositions: Mapping[Entry, str]
    upstream: VariantLookup | None


def _read_scope(
    ds: Dataset, params: PreprocessParams, entries: Sequence[Entry]
) -> _ScopeReads:
    """Read the media index, the compositions and the upstream variant's rows once.

    Args:
        ds: The dataset.
        params: The recipe, whose ``media`` names the upstream variant.
        entries: The entries in scope.
    """
    cameras = resolve_entry_media(ds, entries)
    resolved = dict.fromkeys(
        (camera.group, camera.sequence)
        for media in cameras.values()
        if isinstance(media, list)
        for camera in media
    )
    compositions = media_compositions_for(ds, list(resolved))
    upstream = (
        VariantLookup(
            run_id=params.media,
            rows=media_variant_rows(ds, params.media),
            compositions=compositions,
        )
        if params.media
        else None
    )
    return _ScopeReads(cameras, compositions, upstream)


def _camera_media(
    label: str, media: ResolvedScopeEntry
) -> tuple[_CameraMedia, Placement]:
    """Return *media*'s clips on one frame axis, and the identity placement.

    Raises:
        MediaProbeError: If the clips differ in frame size, or one lacks a frame
            rate. Either prevents reading the camera as one source.
    """
    # Local: `uniformity` imports this package through `media_index`, and this
    # module is imported by the package's `__init__`.
    from mosaic.core.media.uniformity import geometry_mismatch

    paths = tuple(media.resolved.paths)
    facts = tuple(media.resolved.facts)
    mismatch = geometry_mismatch(facts)
    if mismatch is not None:
        message = (
            f"{label}: {paths[mismatch.index].name} has {mismatch.field} "
            f"{mismatch.other} where {paths[0].name} has {mismatch.first}. The "
            f"clips of one entry must decode to one frame size."
        )
        raise MediaProbeError(message)
    try:
        timeline = concatenated_timeline(facts)
        first = facts[0]
        start = Placement.identity(
            first.width, first.height, timeline.total_frames, first.fps
        )
    except ValueError as exc:
        raise MediaProbeError(f"{label}: {exc}") from exc
    return _CameraMedia(paths, facts, tuple(media.resolved.windows), timeline), start


def _place(
    label: str, params: PreprocessParams, start: Placement, first_clip_fps: float
) -> Placement:
    """Return the placement after every step, labeled at the variant's rate.

    The rate is *params*'s ``fps`` when set, and otherwise the rate that the kept
    frames were recorded at: the first clip's rate divided by the frame map's
    step.

    Raises:
        PreprocessRefused: If a step does not fit the camera, the steps do not
            select a frame, or the final frame size cannot be encoded.
    """
    placement = start
    try:
        for step in params.steps:
            placement = step.place(placement)
    except ValueError as exc:
        message = f"preprocess cannot make a variant of {label}, because {exc}"
        raise PreprocessRefused(message) from exc
    if placement.frames.count == 0:
        message = (
            f"preprocess cannot make a variant of {label}, because the steps do not "
            f"select a frame of its {start.source_frame_count}-frame media"
        )
        raise PreprocessRefused(message)
    width, height = placement.width, placement.height
    if width % 2 or height % 2 or min(width, height) < MIN_CROP_SIDE:
        message = (
            f"preprocess cannot make a variant of {label}. Its frames are "
            f"{width}x{height}, and a variant is encoded as yuv420p, which needs "
            f"both sides even and at least {MIN_CROP_SIDE}. Add a crop step that "
            f"keeps an even rectangle."
        )
        raise PreprocessRefused(message)
    labeled = (
        params.fps if params.fps is not None else first_clip_fps / placement.frames.step
    )
    return dataclasses.replace(placement, fps=labeled)


def _plan_camera(
    ds: Dataset, params: PreprocessParams, media: ResolvedScopeEntry, reads: _ScopeReads
) -> _CameraPlan:
    """Check one camera against the recipe without reading a frame.

    Args:
        ds: The dataset.
        params: The recipe.
        media: The camera, one of those that *reads* resolved.
        reads: The scope's cameras, compositions and upstream variant.

    Raises:
        PreprocessRefused: If the recipe does not fit the camera.
        FileNotFoundError: If the upstream variant lacks a file for it.
        MediaProbeError: If the camera's media cannot be read as one source.
        MediaVariantDriftedError: If the upstream variant is out of date.
    """
    label = entry_label((media.group, media.sequence, media.camera))
    composition = reads.compositions.get((media.group, media.sequence), "")
    source: _CameraMedia | VariantSource
    if reads.upstream is not None:
        source = reads.upstream.resolve(ds, media)
        start = source.placement
    else:
        source, start = _camera_media(label, media)
    final = _place(label, params, start, media.resolved.facts[0].fps)
    if isinstance(source, VariantSource):
        try:
            _ = final.frames.file_indices(source.placement.frames)
        except ValueError as exc:
            message = f"preprocess cannot make a variant of {label}, because {exc}"
            raise PreprocessRefused(message) from exc
    return _CameraPlan(
        group=media.group,
        sequence=media.sequence,
        camera=media.camera,
        source=source,
        start=start,
        final=final,
        composition=composition,
    )


def _key_owners(cameras: Mapping[Entry, ResolvedEntryMedia]) -> dict[str, Entry]:
    """Return the entry that writes each entry key's files, the one indexed first.

    Two entries with one entry key share an output path. The entries in sorted order
    are in the order of the media index. A camera of a nameless entry has the key of
    its first file's stem, which can equal the key of another entry.
    """
    owners: dict[str, Entry] = {}
    for entry in sorted(cameras):
        media = cameras[entry]
        if isinstance(media, list):
            for camera in media:
                _ = owners.setdefault(
                    make_entry_key(camera.group, camera.sequence), entry
                )
    return owners


def _plan_scope(
    ds: Dataset, params: PreprocessParams, entries: Sequence[Entry], reads: _ScopeReads
) -> _ScopePlan:
    """Check every camera of *entries* against the recipe without reading a frame.

    Each error is returned as its camera's failure. A camera of an entry whose key an
    entry indexed before it has fails with a ``FileNotFoundError`` naming that entry.

    Args:
        ds: The dataset.
        params: The recipe.
        entries: The entries, those that *reads* were made for.
        reads: The scope's cameras, compositions and upstream variant.
    """
    owners = _key_owners(reads.cameras)
    plans: list[_CameraPlan] = []
    failures: dict[_EntryCamera, _CameraFailure] = {}
    refusal: PreprocessRefused | None = None
    for entry in entries:
        cameras = reads.cameras[entry]
        if not isinstance(cameras, list):
            failures[(entry, "")] = _CameraFailure(make_entry_key(*entry), cameras)
            continue
        refused: list[PreprocessRefused] = []
        for media in cameras:
            key = make_entry_key(media.group, media.sequence)
            try:
                if owners[key] != entry:
                    message = (
                        f"{entry!r} shares the output name {key} with "
                        f"{owners[key]!r}, which is indexed first"
                    )
                    raise FileNotFoundError(message)
                plans.append(_plan_camera(ds, params, media, reads))
            except (
                FileNotFoundError,
                MediaProbeError,
                PreprocessRefused,
                MediaVariantDriftedError,
            ) as exc:
                label = entry_label((media.group, media.sequence, media.camera))
                failures[(entry, media.camera)] = _CameraFailure(label, exc)
                if isinstance(exc, PreprocessRefused):
                    refused.append(exc)
        if refusal is None and len(refused) == len(cameras):
            refusal = refused[0]
    return _ScopePlan(plans, failures, refusal)


def preprocess_entry_failures(
    ds: Dataset, params: PreprocessParams, entries: Sequence[Entry]
) -> dict[tuple[Entry, str], Exception]:
    """Return the error that a run of *params* meets for each camera it cannot write.

    Each camera of each entry is checked as a run checks it before decoding any, from
    one read of each index for the scope. The check does not read a frame or write
    anything, and it returns each error without raising it. A run raises the
    ``PreprocessRefused`` of an entry that the recipe fits no camera of for the whole
    run, and fails the camera alone on any other error.

    Args:
        ds: The dataset.
        params: The recipe.
        entries: The entries to check.

    Returns:
        Per failing ``(entry, camera)``, in the order of the entries given and then
        of their cameras, a ``FileNotFoundError`` when a camera of an entry indexed
        before it has the same entry key, a ``MediaProbeError`` when its media cannot
        be read as one source, a ``PreprocessRefused`` when the recipe does not fit
        it, or a ``MediaVariantMissingError`` or ``MediaVariantDriftedError`` when the
        upstream variant lacks its file or is out of date. An entry whose media does
        not resolve is keyed once with the camera ``""``, with a ``FileNotFoundError``
        or a ``MediaProbeError``. A camera that passes is absent.
    """
    reads = _read_scope(ds, params, entries)
    scope = _plan_scope(ds, params, entries, reads)
    return {camera: failure.error for camera, failure in scope.failures.items()}


def _clip_frames(
    path: Path,
    facts: MediaFacts,
    window: StoreWindow | None,
    first: int,
    last: int,
    step: int,
) -> Iterator[Frame]:
    """Yield frames ``first, first + step, ..., last`` of one clip, in order.

    The reader seeks to *first* through the clip's packet index. A raw elementary
    stream has neither timestamps nor the packet index built from them.
    ``VideoReader`` refuses to seek one, because a seek without an index decodes
    from an unverified position. Such a clip is read from its start, and the frames
    before *first* are discarded. Its analysis verdict requires a transcode, and an
    entry resolves to the derivative instead. This path is currently not reached.
    A *window* reads those chunks of a store.
    """
    seekable = facts.timing_source != "absent"
    start, stride = (first, step) if seekable else (0, 1)
    with open_frame_reader(
        path,
        start_frame=start,
        end_frame=last + 1,
        frame_step=stride,
        facts=facts,
        target="analysis",
        window=window,
    ) as reader:
        for index, frame in reader:
            if index >= first and (index - first) % step == 0:
                yield np.asarray(frame, dtype=np.uint8)


def _camera_frames(source: _CameraMedia, frames: FrameMap) -> Iterator[Frame]:
    """Yield the frames that *frames* selects from a camera's clips, clip by clip.

    A clip without a selected frame is not opened.
    """
    for segment, path, facts, chunks in zip(
        source.timeline.segments,
        source.paths,
        source.facts,
        source.windows,
        strict=True,
    ):
        window = frames.within_segment(segment.start_frame, segment.end_frame)
        if window is not None:
            first, last = window
            yield from _clip_frames(
                path,
                facts,
                chunks,
                first - segment.start_frame,
                last - segment.start_frame,
                frames.step,
            )


def _upstream_frames(source: VariantSource, frames: FrameMap) -> Iterator[Frame]:
    """Yield the frames that *frames* selects from the upstream variant's file."""
    first, stride, count = frames.file_indices(source.placement.frames)
    with open_frame_reader(
        source.path,
        start_frame=first,
        end_frame=first + stride * (count - 1) + 1,
        frame_step=stride,
        facts=source.facts,
        target="analysis",
    ) as reader:
        for _, frame in reader:
            yield np.asarray(frame, dtype=np.uint8)


def _source_frames(plan: _CameraPlan) -> Iterator[Frame]:
    """Return the frames that *plan*'s final frame map selects, before any step."""
    if isinstance(plan.source, VariantSource):
        return _upstream_frames(plan.source, plan.final.frames)
    return _camera_frames(plan.source, plan.final.frames)


def _bind(steps: Sequence[MediaStep], start: Placement) -> list[FrameFn]:
    """Return each step's per-frame function, bound at the placement before it."""
    functions: list[FrameFn] = []
    placement = start
    for step in steps:
        functions.append(step.bind(placement))
        placement = step.place(placement)
    return functions


def _render(frame: Frame, functions: Sequence[FrameFn]) -> Frame:
    """Pass *frame* through every step, into the contiguous BGR image for an encoder."""
    for function in functions:
        frame = function(frame)
    if frame.ndim == 2:
        frame = np.asarray(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), dtype=np.uint8)
    return np.ascontiguousarray(frame)


def _reusable(row: Mapping[str, str] | None, plan: _CameraPlan) -> bool:
    """Return whether *row* records the camera's file as current.

    A current file is not encoded again. A blank composition on either side is
    unknown, and unknown is not drift. The recorded placement is therefore compared
    as well. A camera whose media now has other frames or another frame size places
    the steps elsewhere, and its file is written again. A chained variant is
    current only while its upstream file is the one that it read.
    """
    if row is None:
        return False
    if compositions_disagree(row["consumed_media_composition"], plan.composition):
        return False
    if row["placement"] != plan.final.to_json():
        return False
    if isinstance(plan.source, VariantSource):
        return row["upstream_video_uuid"] == plan.source.facts.video_uuid
    return True


def _partial_path(work_dir: Path, plan: _CameraPlan) -> Path:
    """Return the path that a camera's variant is encoded at before it is published.

    The name holds the entry's key and the camera, so no two cameras of an entry
    share one. A kept partial of one camera is not overwritten by another's encode.
    """
    named = f"{plan.key}.{plan.camera}" if plan.camera else plan.key
    return staging_path(work_dir / f"{named}.mp4")


def _write_variant(
    ds: Dataset,
    ctx: JobContext,
    params: PreprocessParams,
    run_id: str,
    plan: _CameraPlan,
    work_dir: Path,
    hold: EntryHold,
) -> None:
    """Encode one camera's variant, count it, publish it and record its row.

    The frames are written to a partial file in the entry's claimed working
    directory *work_dir* and not beside the destination, where the partial's name
    can collide with another entry's variant file. A partial whose coded frame
    count, or probed frame count, is not the placement's count is kept for
    inspection and refused. Otherwise it is renamed into place, and then its row
    is written, because a row asserts that the file exists. *hold* is checked
    before the rename and before the row, and the partial of an entry whose claim
    another process took is left to that process.

    Raises:
        TranscodeError: If the encoded file has a different number of frames from
            the number that the steps select.
        ClaimLost: Another process holds the entry.
    """
    dest = media_variant_path(ds, run_id, plan.group, plan.sequence, plan.camera)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = _partial_path(work_dir, plan)
    refresh_claim = throttled_refresh(work_dir, hold.marker, _ENCODE_IDLE_SECONDS)
    final = plan.final
    expected = final.frames.count
    keep_partial = False
    # The hold's timer keeps the claim fresh through the whole encode. No frame
    # arrives while the encoder finishes its file, which can take minutes, nor
    # while the file is counted and probed, and a claim left to its last frame
    # could expire there, so that a peer would encode into the partial.
    try:
        writer = open_variant_writer(
            params, partial, final.width, final.height, final.fps
        )
        try:
            functions = _bind(params.steps, plan.start)
            for frame in _source_frames(plan):
                writer.write(_render(frame, functions))
                if refresh_claim():
                    ctx.heartbeat()
                    ctx.check_cancel()
        finally:
            writer.close()
        coded = coded_frame_count(partial)
        if coded != expected:
            keep_partial = True
            message = (
                f"{plan.label}: the encode has {coded} frames where the steps "
                f"select {expected}. It is not published, and it is kept at "
                f"{partial} for inspection."
            )
            raise TranscodeError(message)
        facts = probe_media(partial)
        if facts.frame_count != expected:
            keep_partial = True
            message = (
                f"{plan.label}: the encode has {expected} frames but its timestamps "
                f"place only {facts.frame_count}, and a reader that seeks by time "
                f"misses frames. It is kept at {partial} for inspection."
            )
            raise TranscodeError(message)
        hold.require()
        # Digested before the rename, so the row records the bytes this process
        # published and not those of a writer that renames over the path after it.
        staged_digest = file_digest(partial)
        _ = partial.replace(dest)
    finally:
        if not keep_partial and not hold.lost:
            partial.unlink(missing_ok=True)
    upstream_video_uuid = (
        plan.source.facts.video_uuid if isinstance(plan.source, VariantSource) else ""
    )
    row = build_media_variant_row(
        ds,
        path=dest,
        run_id=run_id,
        group=plan.group,
        sequence=plan.sequence,
        camera=plan.camera,
        upstream=params.media,
        upstream_video_uuid=upstream_video_uuid,
        placement=final,
        facts=facts,
        encoder=writer.encoder_name,
        consumed_media_composition=plan.composition,
        output_digest=staged_digest,
    )
    hold.require()
    write_media_variant_row(ds, row)
    ctx.progress.on_phase(
        PREPROCESS_KIND,
        f"{plan.label}: {writer.frames_written} frames -> {dest.name} "
        f"({writer.encoder_name})",
    )


def _no_camera_entries() -> list[CameraEntry]:
    return []


@dataclass
class _Tally:
    """What a run has settled so far: the variant rows it read, and its cameras.

    Every count is of cameras. ``written`` includes the ones ``reused``. ``covered``
    lists each camera entry that is settled without failure, whether its row was
    written by this run or was already there. ``failed`` counts an entry whose media
    does not resolve once. ``settled`` is the run's progress, the cameras that are
    written, reused, failed or left to another process.
    """

    rows: dict[CameraEntry, dict[str, str]]
    settled: int = 0
    written: int = 0
    reused: int = 0
    failed: int = 0
    covered: list[CameraEntry] = field(default_factory=_no_camera_entries)


def _settle_camera(
    ds: Dataset,
    ctx: JobContext,
    params: PreprocessParams,
    run_id: str,
    plan: _CameraPlan,
    hold: EntryHold,
    overwrite: bool,
    tally: _Tally,
) -> bool:
    """Reuse or encode one camera of the entry that *hold* holds.

    Returns:
        Whether this call wrote the camera's row, which a reused camera's does not.

    Raises:
        TranscodeError: If the encoded file has a different number of frames from
            the number that the steps select.
        ClaimLost: Another process holds the entry.
    """
    dest = media_variant_path(ds, run_id, plan.group, plan.sequence, plan.camera)
    reusable = False
    if not overwrite and dest.is_file():
        reusable = _reusable(tally.rows.get(plan.camera_entry), plan)
        if not reusable:
            # Read again, since another execution may have written the camera after
            # the rows were read. Only a camera about to be encoded reads them again.
            tally.rows = media_variant_rows(ds, run_id)
            reusable = _reusable(tally.rows.get(plan.camera_entry), plan)
    if reusable:
        tally.reused += 1
        ctx.progress.on_phase(PREPROCESS_KIND, f"{plan.label}: reused")
    else:
        _write_variant(ds, ctx, params, run_id, plan, hold.work_dir, hold)
    tally.written += 1
    tally.covered.append(plan.camera_entry)
    return not reusable


def _settle_entry(
    ds: Dataset,
    ctx: JobContext,
    params: PreprocessParams,
    run_id: str,
    plans: Sequence[_CameraPlan],
    opened: tuple[Path, InflightMarker],
    overwrite: bool,
    tally: _Tally,
) -> tuple[bool, str]:
    """Reuse or encode each camera of one entry whose claim is held, then release it.

    A camera that fails is recorded under its own label, and the entry's other
    cameras go on. When another process takes the claim, the cameras finished before
    it keep their files and rows, and the rest are left to that process.

    Args:
        ds: The dataset.
        ctx: The run's context.
        params: The recipe.
        run_id: The variant's run identifier.
        plans: The entry's cameras.
        opened: The entry's working directory and this execution's claim on it.
        overwrite: Whether to encode a camera even when its file is current.
        tally: The run's counts, which this updates.

    Returns:
        Whether this call wrote a row for a camera of the entry, and the execution
        that took the entry when another process took its claim, who owns the rest of
        the entry (empty otherwise).

    Raises:
        Cancelled: A cancel was requested.
    """
    work_dir, marker = opened
    rowed = False
    try:
        with holding_entry(
            work_dir, marker, _ENCODE_IDLE_SECONDS, ctx.cancel_token
        ) as hold:
            for plan in plans:
                ctx.check_cancel()
                try:
                    if _settle_camera(
                        ds, ctx, params, run_id, plan, hold, overwrite, tally
                    ):
                        rowed = True
                except (Cancelled, ClaimLost):
                    raise
                except Exception as exc:
                    if hold.lost:
                        # The encode the hold stopped failed as a stopped one does.
                        raise
                    ctx.entry_failed_unless_cancelled(plan.label, exc)
                    tally.failed += 1
                # The count includes cache hits. A resumed run and a fresh one
                # report the same coverage.
                ctx.entries_written(tally.written)
                tally.settled += 1
                ctx.heartbeat(done=tally.settled)
        if hold.lost:
            return False, hold.holder
    finally:
        release_entry(work_dir, ctx.execution_id)
    return rowed, ""


def _record_recipe(ds: Dataset, params: PreprocessParams, run_id: str) -> None:
    """Mark variant *run_id*'s directory with its identity scheme and save its recipe.

    The recipe is *params* in the form that ``mosaic run --params`` reads. The
    command that rewrites an entry's variant names this file. The save is
    best-effort. The run identifier already fixes the recipe, and a failure to
    write the readable copy does not fail an otherwise successful run.
    """
    run_root = media_variant_run_root(ds, run_id)
    run_root.mkdir(parents=True, exist_ok=True)
    write_identity_scheme(run_root, OP_IDENTITY_SCHEME)
    path = media_variant_recipe_path(ds, run_id)
    recipe = params.model_dump_json(indent=2) + "\n"
    try:
        atomic_write(path, lambda target: target.write_text(recipe))
    except OSError as exc:
        print(f"[{PREPROCESS_KIND}] failed to save {path}: {exc}", file=sys.stderr)


@register_op
class PreprocessOp(Op[PreprocessParams]):
    """Write one media variant file for each camera of each scoped entry.

    A recipe that fits no camera of an entry is refused before any entry is decoded.
    A camera that the recipe does not fit beside one that it fits, and a camera whose
    media or upstream file cannot be read, fails alone, and the rest continue. A
    camera is reused while its file and row exist, its entry's media is the media that
    the file was written from, the steps place it where its row records, and, for a
    chained variant, the upstream file is the one that it read. A rerun of a variant
    that lacks some cameras writes those alone. ``overwrite`` encodes every camera in
    scope again. The run saves its parameters in the variant's directory, as the
    recipe that a remedy names. One claim covers an entry's cameras, and the run's
    counts are of cameras.
    """

    kind = PREPROCESS_KIND
    domain = "media"
    category = "preprocess"
    version = PREPROCESS_VERSION
    # ffmpeg-bound, like a transcode: one encode uses a machine's cores well, and
    # several side by side contend for them.
    resource_class = "heavy"
    scope_takes = "at-least-one"
    scope_dependent = False
    Params = PreprocessParams

    def target(self, params: PreprocessParams, scope: ResolvedScope) -> str:
        """Return the entry when there is one, and otherwise the entry count."""
        entries = sorted(scope.entries)
        if len(entries) == 1:
            group, sequence = entries[0]
            return f"{group}/{sequence}"
        return f"{len(entries)} entries"

    def plan_identity(
        self,
        ds: Dataset,
        params: PreprocessParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        """Return the variant's run identifier, after checking the recipe if possible.

        The identifier is :func:`preprocess_identity`, a function of the
        parameters alone. When ``media`` is empty, the recipe is checked against
        each camera of each scoped entry whose media resolves, without reading a
        frame. A recipe that fits no camera of an entry is refused here, as ``run``
        refuses it. An entry whose media needs a transcode not yet run, and a
        chained variant whose upstream is not yet written, are not checked, because
        a graph that runs that transcode or that upstream first must still plan.

        Raises:
            PreprocessRefused: If the recipe fits no camera of a checked entry.
        """
        if not params.media:
            entries = sorted(scope.entries)
            reads = _ScopeReads(resolve_entry_media(ds, entries), {}, None)
            refusal = _plan_scope(ds, params, entries, reads).refusal
            if refusal is not None:
                raise refusal
        return preprocess_identity(params)

    def run(
        self,
        ds: Dataset,
        params: PreprocessParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        run_id = self.plan_identity(ds, params, scope).run_id
        ctx.set_run_id(run_id)
        entries = sorted(scope.entries)
        pair = (media_variant_index_path(ds), run_id)
        ctx.state_entries(entries, [pair], families={pair: MediaVariantRow})
        if params.codec == "h264":
            require_encoder(
                "libx264",
                reason="an 'h264' variant is written with libx264",
                advice=(
                    "H.264 is only needed for a decoder that cannot read AV1, so "
                    "use the default 'av1' codec where the decoder reads it."
                ),
            )

        # Every camera is resolved and checked before any is decoded. A recipe that
        # fits no camera of an entry is refused before a file is written.
        planned = _plan_scope(ds, params, entries, _read_scope(ds, params, entries))
        if planned.refusal is not None:
            raise planned.refusal
        # An entry whose media does not resolve has no camera to count, and is one.
        total = len(planned.plans) + len(planned.failures)
        ctx.set_total(total)
        for failure in planned.failures.values():
            try:
                raise failure.error
            except Exception as exc:
                ctx.entry_failed_unless_cancelled(failure.label, exc)

        _record_recipe(ds, params, run_id)
        work_root = media_variant_work_root(ds, run_id)
        refused = len(planned.failures)
        tally = _Tally(
            rows=media_variant_rows(ds, run_id), failed=refused, settled=refused
        )
        by_entry: dict[str, list[_CameraPlan]] = {}
        for plan in planned.plans:
            by_entry.setdefault(plan.key, []).append(plan)

        def settle(
            key: str, plans: list[_CameraPlan], opened: tuple[Path, InflightMarker]
        ) -> None:
            after = tally.settled + len(plans)
            rowed, held_by = _settle_entry(
                ds, ctx, params, run_id, plans, opened, overwrite, tally
            )
            # The cameras left to a process that took the entry are settled too.
            tally.settled = after
            ctx.entry_ended(after, total, key, None, rowed=rowed, held_by=held_by)
            ctx.heartbeat(done=after)

        # An entry another execution holds is taken up after the others, so this
        # run never waits for a peer while holding a claim the peer may need.
        deferred: list[tuple[str, list[_CameraPlan]]] = []
        for key, plans in by_entry.items():
            ctx.check_cancel()
            opened = take_entry(
                ds,
                ctx,
                work_root,
                key,
                overwrite=overwrite,
                idle_seconds=_ENCODE_IDLE_SECONDS,
            )
            if opened is None:
                deferred.append((key, plans))
                continue
            ctx.progress.on_entry_start(tally.settled, total, key)
            settle(key, plans, opened)
        for key, plans in deferred:
            ctx.progress.on_entry_start(tally.settled, total, key)
            opened = wait_for_entry(
                ds,
                ctx,
                work_root,
                key,
                kind=PREPROCESS_KIND,
                overwrite=overwrite,
                idle_seconds=_ENCODE_IDLE_SECONDS,
            )
            settle(key, plans, opened)

        media_variant_index(media_variant_index_path(ds)).mark_finished(
            run_id, entries=tally.covered
        )
        ctx.entries_written(tally.written)
        if total and tally.reused == total:
            ctx.cache_hit()
        if total and tally.failed == total:
            message = (
                f"[{PREPROCESS_KIND}] every camera of {len(entries)} entries failed, "
                f"and {run_id} did not write a variant file. The per-camera "
                f"errors are in this attempt's run-log."
            )
            raise AllEntriesFailed(message)
        run_root = media_variant_run_root(ds, run_id)
        print(
            f"[{PREPROCESS_KIND}] completed run_id={run_id} "
            f"({tally.written}/{total} files) -> {run_root}"
        )
        return run_id
