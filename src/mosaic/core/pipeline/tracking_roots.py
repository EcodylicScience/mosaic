"""Where tracker intermediates live, and what may be done with them.

One root for every tracking-stage intermediate, and one place that says so. The
root literal is a single constant, so a relocation is a single edit, and no
tool in ``default_roots`` or in a runner's self-creating ``set_root`` repeats
it.

**A table rather than a constant, because the sweeper needs more than a path.**
Retention is *per artifact class, not per root*: a ``.pv`` and its settings are
expensive and reusable, inference output is audit-only. Written as a branch per
tool that is three branches and then four; written as a column here it is data,
and a fifth tracker joins by adding a row.

**Naming: ``_tracking``, not ``tmp``.** The contents are generated and safe to
delete, but nothing evicts them automatically and no code may assume they are
ephemeral. The leading underscore marks the root as machine-generated without
hiding it, so a user browsing the dataset can see what is safe to remove.

**This module deliberately holds no index-row classes.** ``core`` does not
import ``tracking`` -- the constraint ``provenance.py`` states and the reason
its walk leaves extracted frames out -- so a table naming ``TRexIndexRow``
would invert the layering for the sake of a type annotation. What the sweeper
and the reconciler need from a row is ``prune_missing`` and ``drop_entries``,
which every ``IndexCSV`` has whatever it holds; the row classes stay where they
are written and reach this table through registration, not import.
"""

from __future__ import annotations

import textwrap
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Final, Literal, Protocol

from mosaic_media.transcode import TranscodeError

from mosaic.core.pipeline.markers import PhaseName
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.pipeline.toolenv import FailedToolStreams

__all__ = [
    "EXTRACT_PARAMS_FILE_NAME",
    "DECODE_PROBE_IMPORT_FAILED",
    "TRACKING_ROOT",
    "TRACKING_ROOTS",
    "RetentionClass",
    "StreamHeader",
    "TailLoss",
    "ToolCodecError",
    "ToolReads",
    "TrackingPhase",
    "TrackingRoot",
    "is_under_tracking_root",
    "reads_media",
    "tracking_output_schema",
    "tracking_root",
    "tracking_root_default",
]

EXTRACT_PARAMS_FILE_NAME: Final = "extract-frames.params.json"
"""The params of the ``list`` extraction of a run's frames, in the run's directory."""

TRACKING_ROOT: Final = "_tracking"
"""The parent root, and the one string this programme wants written once.

Also the name a user-content scan must never descend into, which is why it is a
bare component name rather than a path: the check is against ``Path.parts``,
since a directory exclusion cannot be expressed as a basename pattern.
"""

ToolReads = Literal["one-file", "entry-files", "in-process", "none"]
"""How a producer's tool reads an entry's media.

``one-file``: the tool opens one path that mosaic hands it -- the entry's one
clip, the join of its clips, the export of a store, or a media variant's file. A
tool of this kind decodes the file itself, so an entry of several clips needs
``export-joined`` and a store needs ``export-store`` first.

``entry-files``: the tool runs in mosaic's runner program, which reads the
entry's files in order on one frame axis -- its clips, or the chunk files of a
store whose chunks hold the frames mosaic reads -- and needs neither a join nor
an export. A store whose chunks are not those frames still needs its export.

``in-process``: the tool reads in mosaic's own process, through mosaic's reader,
which reads clips and stores natively. It needs a join only for clips that differ
in frame rate.

``none``: the producer opens no media. It makes a file that is not a recording of
pixels, so nothing has to be built before it and no decoder is declared for it.
"""

RetentionClass = Literal["tracker", "inference", "conversion", "rebuild"]
"""Which retention window an intermediate falls under.

``tracker`` is the expensive, reusable, correctable output -- a ``.pv`` and its
settings, a ``.slp``, a predictions CSV. Its window is long and is ended by
promotion rather than by age. ``inference`` is audit-only: neither reused nor
edited, kept so someone can see what a detector emitted before schema coercion,
and evicted on a shorter clock.

``conversion`` is the *input* to a tracker run rather than its output: a
detection pass shared by every run that tracks the same pixels under the same
detection settings. It is the most expensive artifact in the tree and the one
several runs read at once, so age alone must not reclaim it -- a slot still
named by a surviving tracker directory is refused whatever its age, and the
window only decides how long it lingers after its last reader is itself gone.

``rebuild`` is a recomputable copy of an input that an external program rebuilt.
It costs hours to make and is reclaimed by age, and a table converted from it
keeps its identity when the copy is gone, so no reader pins it. Running the
producer again under the same run id makes the copy again.

A closed alias rather than a bare ``str``, because the window a class maps to
is a policy decision and an unrecognized value must not silently fall through
to the longer one.
"""


@dataclass(frozen=True, slots=True)
class TrackingPhase:
    """One gated phase a producer completes, and what a re-run of it must remove.

    ``clear_globs`` is deliberately not ``TrackingRoot.outputs``. ``outputs`` is
    the sweeper's evidence that a directory holds real tracker output; these are
    the files a re-run of *this phase* must delete before it starts, which
    includes byproducts that are evidence of nothing (TREx's ``average_*.png``)
    and splits by phase what ``outputs`` lists in one flat tuple. A killed phase
    leaves partial files behind, and they must not be mistaken for -- or merged
    with -- the new run's.

    A glob matching a directory removes it as a tree, so a tool whose phase
    output is a session directory rather than a file is expressible.
    """

    name: PhaseName
    clear_globs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ToolDecoder:
    """Declare the decoder that a tool reads video with, and the codecs that it reads.

    mosaic chooses the codec of every file that it hands to an external tool, and
    does not control the decoder that opens the file. Some of those decoders
    include a software AV1 decoder and some do not. libavcodec's native ``av1``
    decoder wraps a hardware accelerator, and the software decoders
    (``libdav1d``, ``libaom-av1``) are external libraries that a build may omit.

    Each tool declares here the codecs that it reads, beside the other facts
    about each producer. TREx and Ultralytics declare AV1. SLEAP reads AV1 when
    the OpenCV in its environment links dav1d, so it declares a probe, which tests
    the environment that a run uses. Lightning Pose reads through DALI's
    ``fn.readers.video``, whose list of codecs omits AV1 in DALI 1.50 and 2.3. It
    reads AV1 on no GPU, so it declares AV1 in ``never_reads`` and is not tested
    for it.

    Attributes:
        stack: The component that decodes, named in a refusal.
        also_reads: Codecs that this tool reads beyond the baseline in
            ``SOFTWARE_DECODABLE_CODECS``. Empty is the conservative answer and
            the default.
        probe: A Python program that the interpreter of the tool's environment
            runs with a file's path as its only argument. It decodes one frame
            with the reader that the tool uses and exits 0. When it cannot, it
            prints the reader's error and exits non-zero. When the reader does
            not import, it exits :data:`DECODE_PROBE_IMPORT_FAILED`. A file in a
            codec outside the declared set is handed to the tool only after the
            probe decodes it. Empty means the tool is not tested, and the
            declared set decides.
        remedy: What an operator can do about a refusal. Empty when the refusal
            cannot be remedied.
        never_reads: Codecs that this tool's reader decodes in no environment. A
            file in one is refused at once, without the probe, and a caller
            building the tool's input makes it in another codec.
            ``MOSAIC_ALLOW_TOOL_CODECS`` still hands such a file over, for a
            reader that has since gained the codec.
        pixel_formats: For a codec, the only pixel formats that this tool's
            decoder reads, by their ffmpeg names. A file in that codec and any
            other pixel format is refused at once, without the probe. A codec
            that is not a key has no limit. A decoder that opens a file and then
            fails on its first frame reads zero frames and exits 0, which a
            codec check cannot see. TREx decodes on the GPU, and NVDEC reads
            H.264 only as 8-bit 4:2:0. ``MOSAIC_ALLOW_TOOL_PIXEL_FORMATS`` still
            hands such a file over, for an environment that decodes in software.
            TRex decodes AV1 in software through libdav1d, as measured on a GPU
            older than Ampere, so the missing hardware AV1 decoder needs no
            declaration here.
    """

    stack: str
    also_reads: frozenset[str] = frozenset()
    probe: str = ""
    remedy: str = ""
    never_reads: frozenset[str] = frozenset()
    pixel_formats: Mapping[str, frozenset[str]] = field(
        default_factory=dict[str, frozenset[str]]
    )

    def __post_init__(self) -> None:
        """Refuse an inconsistent declaration.

        Raises:
            ValueError: If ``also_reads`` and ``never_reads`` share a codec, or a
                codec in ``pixel_formats`` lists no pixel format.
        """
        empty = sorted(
            codec for codec, formats in self.pixel_formats.items() if not formats
        )
        if empty:
            message = f"{self.stack} declares no pixel format that it reads for {empty}"
            raise ValueError(message)
        both = self.also_reads & self.never_reads
        if both:
            message = f"{self.stack} declares {sorted(both)} both read and never read"
            raise ValueError(message)


CONSERVATIVE_DECODER: Final = ToolDecoder(
    stack="a decoder mosaic neither installs nor configures",
    remedy=(
        "re-make the file in a codec every libavcodec build decodes, or set "
        "MOSAIC_ALLOW_TOOL_CODECS if this environment does handle it"
    ),
)
"""What a producer that has not declared a decoder is assumed to hold.

Assumes nothing beyond the baseline, so a tracker added without a declaration
refuses AV1 rather than being trusted with it.
`tests/tracking/common/test_tracker_conformance.py` turns that silence into a
named failure.
"""


class ToolCodecError(Refusal, TranscodeError):
    """A tool is being handed a file its decoder stack may not open.

    Its own class rather than a reuse of ``StoreExportMissingError`` or
    ``JoinedExportMissingError``, because the remedy differs: those say build the
    file, and this one says the file exists and is in the wrong codec.

    A refusal, ``undecodable_codec``. A tracker raises it when it reaches the
    entry, and the attempt ends there, so entries before it in the same run may
    already be published. An inference op raises it before any entry runs.

    Attributes:
        tool_streams: The whole output of the decode probe whose excerpt the
            message quotes, or ``None`` when no probe produced output.
    """

    def __init__(
        self, message: str, *, streams: FailedToolStreams | None = None
    ) -> None:
        super().__init__(message, reason="undecodable_codec")
        self.tool_streams: FailedToolStreams | None = streams


DECODE_PROBE_IMPORT_FAILED: Final = 3
"""The exit status of a decode probe whose interpreter does not import the reader.

That interpreter is not an environment of the tool, or the reader's installation
in it is broken, and the probe did not reach the file. It is told apart from a
reader that fails on the file, whose remedy is a decoder rather than a placement
or a repair.
"""


def _importing(reader: str, statements: str) -> str:
    """The head of a decode probe, which imports *reader* with *statements*.

    The import is outside the read, and an import that raises exits
    :data:`DECODE_PROBE_IMPORT_FAILED` with the error.
    """
    return (
        "import sys\n\n"
        "try:\n"
        f"{textwrap.indent(statements, '    ')}"
        "except Exception as exc:\n"
        f'    print(f"{reader} did not import: {{type(exc).__name__}}: {{exc}}", '
        "file=sys.stderr)\n"
        f"    sys.exit({DECODE_PROBE_IMPORT_FAILED})\n\n"
    )


_SLEAP_DECODE_PROBE: Final = _importing(
    "sleap_io", "import numpy as np\nimport sleap_io as sio\n"
) + (
    """\
try:
    frame = sio.load_video(sys.argv[1])[0]
except Exception as exc:
    sys.exit(f"sleap_io could not read frame 0: {type(exc).__name__}: {exc}")
if not isinstance(frame, np.ndarray) or frame.size == 0:
    sys.exit(f"sleap_io read frame 0 as {frame!r:.200}")
print(f"sleap_io read frame 0 with shape {frame.shape}")
"""
)
"""SLEAP's decode probe, which reads frame 0 with ``sleap_io.load_video``.

``sleap-nn predict`` reads video through sleap-io, which reads
through OpenCV whenever OpenCV is importable. When OpenCV cannot decode the
codec, sleap-io raises, and the probe exits 1 with its message.
"""

_LITPOSE_DECODE_PROBE: Final = _importing(
    "nvidia.dali", "from nvidia.dali import fn, pipeline_def, types\n"
) + (
    """\
try:
    @pipeline_def(batch_size=1, num_threads=1, device_id=0)
    def read_one_frame():
        return fn.readers.video(
            device="gpu",
            filenames=[sys.argv[1]],
            sequence_length=1,
            normalized=False,
            dtype=types.DALIDataType.FLOAT,
            file_list_include_preceding_frame=True,
            skip_vfr_check=True,
        )

    pipe = read_one_frame()
    pipe.build()
    pipe.run()
except Exception as exc:
    reason = str(exc).split("Stacktrace (", 1)[0].rstrip()
    sys.exit(f"DALI could not read a frame: {type(exc).__name__}: {reason}")
print("DALI read one frame")
"""
)
"""Lightning Pose's decode probe, which reads one frame through a DALI pipeline.

The pipeline runs on the GPU. Its reader takes the arguments of Lightning Pose's
prediction reader (``fn.readers.video`` in ``lightning_pose/data/dali.py``) that
affect decoding: ``device="gpu"``, ``normalized=False``, a float ``dtype``,
``file_list_include_preceding_frame=True`` and ``skip_vfr_check=True``. It reads
a sequence of one frame, and leaves out the batching, shuffling and padding
arguments. The reader accepts H.264, HEVC, MPEG-4, VP8, VP9 and MJPEG. For an AV1
file it raises "Unhandled codec 225" before it uses the GPU, and the GPU does
not change the answer.

DALI appends a native stacktrace to its error. The probe prints the error without
it, and its output ends with the reason.
"""


class StreamHeader(Protocol):
    """The two facts of a video file's header that decide how far a decoder reads it.

    A probe's :class:`~mosaic_media.MediaFacts` has both, and so does the
    header that ``ffprobe`` reads without scanning a packet.
    """

    @property
    def coded_reordering_depth(self) -> int:
        """How many pictures the bitstream may hold back before presenting one."""
        ...

    @property
    def declared_frame_count(self) -> int:
        """The container's own frame count, or 0 when it records none."""
        ...


@dataclass(frozen=True, slots=True)
class TailLoss:
    """How many frames short of the end of one file a producer's tool stops reading.

    Attributes:
        of_file: The loss on one file, from its header.
        most: The largest loss on any file. A table whose file's header was never
            read is allowed this much, and its report says so.
    """

    of_file: Callable[[StreamHeader], int]
    most: int


def _trex_tail_loss(header: StreamHeader) -> int:
    """How many frames short of the end of a file TREx stops reading it.

    TREx counts a file's frames from the container's count less its decoder's
    reorder delay, and never drains the decoder at the end of the file, so it
    reads the file short by that delay. When the container records no count,
    TREx reads one frame fewer again.
    """
    missing_count = 1 if header.declared_frame_count == 0 else 0
    return header.coded_reordering_depth + missing_count


@dataclass(frozen=True, slots=True)
class TrackingRoot:
    """One tool's intermediate root, and what the sweeper needs to know about it.

    ``outputs`` are the globs that identify *real* output inside an entry
    working directory. A completion marker is the completeness test, not these.
    They distinguish a directory a tracker wrote from a directory something
    else left behind.

    ``path_columns`` are this root's path-bearing index columns *beyond*
    ``abs_path``. They live here rather than in a table beside
    ``default_roots`` because that table is what a new tracker forgets: a
    column missing from it silently stops being portable, and the add-a-tracker
    recipe had to carry a checklist item asking people to remember. One row per
    tracker, and the portability passes read it.

    ``phase_outputs`` is every gated phase this producer completes, in order,
    with what each one owns. The sweeper needs *all* of them before it will
    call a directory finished: without that, a TREx run whose conversion
    completed and whose tracking was killed reads as complete on the convert
    marker alone, and gets reclaimed at its age, taking a conversion someone is
    still using. The per-phase globs are here for the same reason the phase
    names are -- "what does this tool leave, and when" is producer knowledge,
    and this is where the machinery is allowed to have it without importing the
    producer.

    ``output_schema`` is the track schema this producer's bridged tables answer
    to -- the tracker-side counterpart of ``TrackConverter.output_schema``, and
    for the same reason. The bridge used to spell one module-level constant for
    every tracker, so ``meta.tracks.standard_format`` had no effect on any
    tracked table and a tracker whose columns genuinely differed had nowhere to
    say so. One row per producer, and the bridge reads it. It has no default,
    because a default would record a producer that forgot it under the legacy
    ``trex_v1``, whose spatial columns are centimeters.

    ``model_sets`` is whether this producer runs several models as one set,
    named by a digest over all of them that equals no member's. SLEAP's
    top-down pair is the one such set. A variant of any other producer is named
    by each model's own identity, so a record of one that predates the recorded
    models is still decided by comparing a model's digest with the one it
    names.

    ``tail_loss`` is how many frames short of the end of a file this producer's
    tool is known to stop reading, as a rule of the file, or ``None`` for a
    tool that reads every file to its end. A tracks row records what the rule
    gives the file its tool read, and a shortfall within that is reported as a
    known tail loss rather than as a frame-axis mismatch
    (:func:`~mosaic.core.pipeline.tracks_index.frame_axis_verdict`). A count
    cannot show where the missing frames were, so the report says so.

    ``reads`` is how this producer's tool reads an entry's media
    (:data:`ToolReads`), which decides what has to be built before it can: a
    join, a store's export, or neither.
    """

    key: str
    retention: RetentionClass
    outputs: tuple[str, ...]
    phase_outputs: tuple[TrackingPhase, ...]
    output_schema: str
    path_columns: tuple[str, ...] = ()
    decoder: ToolDecoder = CONSERVATIVE_DECODER
    model_sets: bool = False
    tail_loss: TailLoss | None = None
    reads: ToolReads = "one-file"

    @property
    def phases(self) -> tuple[PhaseName, ...]:
        """Every gated phase this producer completes, in order."""
        return tuple(phase.name for phase in self.phase_outputs)

    @property
    def default_path(self) -> str:
        """This root's location, relative to the dataset base directory."""
        return f"{TRACKING_ROOT}/{self.key}"

    def clear_globs(self, phase: PhaseName) -> tuple[str, ...]:
        """What a re-run of *phase* must delete first, empty if it declares none."""
        for declared in self.phase_outputs:
            if declared.name == phase:
                return declared.clear_globs
        return ()


_TREX_DECODER: Final = ToolDecoder(
    stack=(
        "its own environment's libavcodec, which it links directly, and which "
        "opens video with hardware acceleration"
    ),
    also_reads=frozenset({"av1"}),
    remedy=(
        "measured against a conda TREx environment, whose libavcodec "
        "links libdav1d; if yours does not, "
        "`ffmpeg -decoders | grep dav1d` in that environment says so"
    ),
    pixel_formats={"h264": frozenset({"yuv420p", "yuvj420p"})},
)
"""What TREx decodes, shared by the root that tracks and the root that converts.

TREx 2.0.1 retries another device only when a codec fails to open. NVDEC opens
H.264 in any pixel format and fails on the first frame of anything but 8-bit
4:2:0, after which TREx reads zero frames and stops with an error about
segmentation. The pixel formats are those of NVIDIA's decoder support matrix.
"""


TRACKING_ROOTS: Final[dict[str, TrackingRoot]] = {
    root.key: root
    for root in (
        # `.pv` + settings from the convert phase, `.results` + per-individual
        # `data/*.npz` from the track phase. The background image is a convert
        # byproduct: cleared with the phase that writes it, and evidence of
        # nothing, so it is not in `outputs`.
        TrackingRoot(
            key="trex",
            decoder=_TREX_DECODER,
            retention="tracker",
            output_schema="trex_v2",
            outputs=("*.pv", "*.settings", "*.results", "data/*.npz"),
            phase_outputs=(
                TrackingPhase("convert", ("*.pv", "*.settings", "average_*.png")),
                TrackingPhase("track", ("*.results", "data/*.npz")),
            ),
            path_columns=("video_abs_path", "pv_path"),
            # Measured with TREx 4b4860187e on 26 H.264, HEVC and AV1 files of
            # 60 to 6,000 frames and on joins of three clips: 2 frames for
            # H.264 or HEVC with B-frames, 1 for one B-frame, none for AV1 or
            # without B-frames, and 1 more in Matroska. No encoder measured
            # reorders by more than 2, so no file loses more than 3.
            tail_loss=TailLoss(of_file=_trex_tail_loss, most=3),
        ),
        # The shared conversion cache: one `.pv` per (detection settings, source
        # content), read by every tracker run whose convert-phase parameters and
        # media agree. A slot is addressed by both terms, so it is published
        # once and never rewritten -- which is what lets several runs read one
        # while a sixth is tracking off it.
        #
        # `*.results` is in the clear globs and in nothing else. TRex's
        # conversion writes one unconditionally, mosaic deletes it at publish,
        # and it must never sit beside a shared `.pv`: a results load with no
        # explicit path falls back to the *input* folder, so leaving one here
        # would put a stale tracking state where a later run could reach it.
        TrackingRoot(
            key="trex-convert",
            decoder=_TREX_DECODER,
            retention="conversion",
            # Inert: nothing bridges from this root, and it is spelled rather
            # than defaulted because the default is the legacy centimetre schema.
            output_schema="trex_v2",
            outputs=("*.pv", "*.settings"),
            phase_outputs=(
                TrackingPhase(
                    "convert",
                    (
                        "*.pv",
                        "*.settings",
                        "average_*.png",
                        "*.results",
                        "*.results.meta",
                        ".incoming-*",
                    ),
                ),
            ),
            path_columns=("video_abs_path", "pv_path", "settings_path"),
        ),
        # The analysis export has no phase of its own -- it is ensured rather
        # than gated -- so the `.h5` is cleared with the inference it derives
        # from. Leaving it would strand a stale export from a superseded `.slp`
        # that the existence-gated export then declines to regenerate. The
        # no-detections marker stands in for the `.slp` of an entry without a
        # detection, and a new prediction clears it too. The readback `.npz` of
        # an embedding run is ensured like the export and owned by no phase.
        TrackingRoot(
            key="sleap",
            decoder=ToolDecoder(
                stack="sleap-io, which reads video through OpenCV",
                probe=_SLEAP_DECODE_PROBE,
                remedy=(
                    "In the SLEAP environment, run `pip uninstall -y "
                    "opencv-python opencv-python-headless`, then `conda install "
                    '-c conda-forge "py-opencv=*=headless*" '
                    '"libopencv=*=headless*"`, and add `--update-all` when the '
                    "solve fails on packages that the environment pins. The "
                    "Linux OpenCV wheel from PyPI does not decode AV1, and "
                    "sleap-io reads video through OpenCV whenever OpenCV is "
                    "importable. The default build loads conda's Qt, which "
                    "conflicts with SLEAP's PySide6"
                ),
            ),
            retention="tracker",
            output_schema="mosaic_v1",
            outputs=(
                "*.predictions.slp",
                "*.analysis.h5",
                "*.no-detections.json",
                "*.embeddings.npz",
                "*.analysis.partial.h5",
                "*.embeddings.partial.npz",
            ),
            phase_outputs=(
                TrackingPhase(
                    "track",
                    ("*.predictions.slp", "*.analysis.h5", "*.no-detections.json"),
                ),
            ),
            path_columns=("video_abs_path", "slp_path", "analysis_h5_path"),
            # A top-down pair: the centroid model, then the centered-instance one.
            model_sets=True,
        ),
        TrackingRoot(
            key="litpose",
            decoder=ToolDecoder(
                stack="NVIDIA DALI's fn.readers.video, which decodes on the GPU",
                never_reads=frozenset({"av1"}),
                probe=_LITPOSE_DECODE_PROBE,
                remedy=(
                    "Hand Lightning Pose an H.264 file, such as a media variant "
                    'made with "codec": "h264". The fn.readers.video of DALI '
                    'does not accept AV1 on any GPU, and fails with "Unhandled '
                    'codec 225"'
                ),
            ),
            retention="tracker",
            output_schema="mosaic_v1",
            outputs=("*.predictions.csv",),
            phase_outputs=(TrackingPhase("track", ("*.predictions.csv",)),),
            path_columns=("video_abs_path", "csv_path"),
        ),
        # The tracker configuration this run used lives at the *run* root, beside
        # run_params.json, rather than in an entry directory -- it is one value
        # for the whole run -- so it is neither evidence of a tracked entry nor
        # something re-running one must clear. The request and response the tool
        # exchanged are the opposite: byproducts of one attempt, cleared when the
        # phase re-runs so a stale request cannot sit beside fresh output, and
        # kept out of `outputs`, which is the sweeper's evidence of real output.
        TrackingRoot(
            key="ultralytics",
            decoder=ToolDecoder(
                stack="mosaic-media's own PyAV reader, inside the tool's environment",
                also_reads=frozenset({"av1"}),
            ),
            reads="entry-files",
            retention="tracker",
            output_schema="mosaic_v1",
            outputs=("*.predictions.parquet",),
            phase_outputs=(
                TrackingPhase(
                    "track",
                    (
                        "*.predictions.parquet",
                        "track-request.json",
                        "track-response.json",
                    ),
                ),
            ),
            path_columns=("video_abs_path", "predictions_path"),
        ),
        # Model inference. Audit-only: the parquet is what a detector emitted
        # *before* schema coercion, which is what you want when debugging a bad
        # model -- and nothing reads it back, so it is a byproduct on a shorter
        # clock rather than a cache. One root per inference kind, because each
        # is a separate op with its own identifiers.
        #
        # The two Ultralytics ops additionally exchange a JSON request and
        # response with the environment their model runs in, and those are
        # byproducts of one attempt: cleared when the phase re-runs so a stale
        # request cannot sit beside fresh output, and kept out of `outputs`,
        # which is the sweeper's evidence of real output. `infer-localizer`
        # runs in mosaic's own process and exchanges nothing.
        TrackingRoot(
            key="infer-pose",
            decoder=ToolDecoder(
                stack="mosaic-media's own PyAV reader, inside the tool's environment",
                also_reads=frozenset({"av1"}),
            ),
            reads="entry-files",
            retention="inference",
            output_schema="mosaic_v1",
            outputs=("predictions.parquet",),
            phase_outputs=(
                TrackingPhase(
                    "infer",
                    (
                        "predictions.parquet",
                        "infer-request.json",
                        "infer-response.json",
                    ),
                ),
            ),
        ),
        TrackingRoot(
            key="infer-points",
            decoder=ToolDecoder(
                stack="mosaic-media's own PyAV reader, inside the tool's environment",
                also_reads=frozenset({"av1"}),
            ),
            reads="entry-files",
            retention="inference",
            output_schema="mosaic_v1",
            outputs=("predictions.parquet",),
            phase_outputs=(
                TrackingPhase(
                    "infer",
                    (
                        "predictions.parquet",
                        "infer-request.json",
                        "infer-response.json",
                    ),
                ),
            ),
        ),
        TrackingRoot(
            key="infer-localizer",
            decoder=ToolDecoder(
                stack="mosaic-media's own PyAV reader, inside the tool's environment",
                also_reads=frozenset({"av1"}),
            ),
            reads="in-process",
            retention="inference",
            output_schema="mosaic_v1",
            outputs=("predictions.parquet",),
            phase_outputs=(TrackingPhase("infer", ("predictions.parquet",)),),
        ),
        # A rebuilt copy of a Live Mouse Tracker database, read by the LMT
        # converters. The root keeps `CONSERVATIVE_DECODER` because nothing
        # decodes media from it, and its schema is the one of the tracks that
        # those converters read from the copy.
        TrackingRoot(
            key="rebuild-lmt-events",
            retention="rebuild",
            reads="none",
            outputs=("*.sqlite", "rebuild.json"),
            output_schema="lmt_v1",
            phase_outputs=(
                TrackingPhase(
                    "rebuild",
                    (
                        ".incoming-*",
                        "*.sqlite",
                        "*.sqlite-journal",
                        "*.sqlite-wal",
                        "rebuild.json",
                        "rebuild.log",
                        "rebuild-report.json",
                    ),
                ),
            ),
        ),
    )
}
"""Every root under ``_tracking``, keyed by root key.

The keys are the op kinds, so ``ds.get_root(kind)`` answers for a tracker and an
inference op alike and no caller has to know which it is holding.
"""


def tracking_root(key: str) -> TrackingRoot:
    """The registered root of producer *key*.

    Raises:
        KeyError: If *key* is not registered, naming the keys that are. A
            producer that never joined the table has declared nothing, and a
            guess at its root, schema or table shape would be recorded as its
            declaration.
    """
    if key not in TRACKING_ROOTS:
        known = ", ".join(sorted(TRACKING_ROOTS))
        raise KeyError(f"unknown tracking root {key!r}; registered roots are {known}")
    return TRACKING_ROOTS[key]


def tracking_root_default(key: str) -> str:
    """The default location of tracker root *key*, relative to ``base_dir``.

    Raises on an unregistered key rather than composing a path for it. A tracker
    that has not joined the table is one the sweeper cannot see, and minting its
    root here would put output somewhere nothing reclaims.
    """
    return tracking_root(key).default_path


def tracking_output_schema(key: str) -> str:
    """The track schema producer *key* writes, for the caller that validates it.

    Raises on an unregistered key for the same reason
    :func:`tracking_root_default` does: guessing a schema for a producer that
    never joined the table would validate its tables against a contract nobody
    declared for them, and record that guess on every row.
    """
    return tracking_root(key).output_schema


def reads_media(producer: str) -> bool:
    """Whether *producer* is a tracker or an ``infer-*`` op, which reads media.

    A conversion reads media too, but its root holds a tool's intermediate and
    produces no tracks, so it does not count. Neither does a producer without a
    root, such as a track converter.
    """
    root = TRACKING_ROOTS.get(producer)
    return (
        root is not None
        and root.reads != "none"
        and root.retention in ("tracker", "inference")
    )


def is_under_tracking_root(parts: tuple[str, ...]) -> bool:
    """Does a path with these components pass through ``_tracking``?

    Component-wise, never by prefix string: a scan is handed arbitrary search
    directories, and ``str.startswith`` would both miss a match below the search
    root and fire on a sibling named ``_tracking_backup``.
    """
    return TRACKING_ROOT in parts
