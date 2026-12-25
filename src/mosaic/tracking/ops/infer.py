"""Model-inference tracking ops: pose, points (POLO), localizer.

Each op runs a trained model over the scoped videos, writes raw per-video
predictions under ``_tracking/<infer-kind>/<run_id>/``, and (by default) bridges
the resulting DataFrame into standardized ``tracks/<group>__<seq>.parquet`` -- the
extract -> train -> infer -> tracks loop. The ``model`` param is a weights path
OR a prior training ``run_id`` (resolved via the model index). Heavy backends
import lazily inside ``run()``.

**The parquet is an audit artifact, not a cache.** Inference re-runs
unconditionally: what the file is for is showing what a detector emitted *before*
schema coercion, which is what you want when debugging a bad model. It has no
index of its own -- it used to, and that index was written, never read, and
reached by no portability pass, so its one unique column was silently wrong on
any moved dataset. The edge from a tracks table back to the run that produced it
is ``producer`` / ``producer_run_id`` on the tracks row, with this directory as
its ``source_abs_path``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Callable, Final, TypeAlias

import pandas as pd
from mosaic_media import MediaFacts, MediaProbeError

from mosaic.core.helpers import make_entry_key
from mosaic.core.individuals import refuse_repeated_rows
from mosaic.core.media.read_target import verified_read_facts
from mosaic.core.media.store_division import StoreWindow
from mosaic.core.media.timeline import concatenated_timeline
from mosaic.core.pipeline.job import JobContext
from mosaic.core.pose_columns import (
    frame_keypoint_centroid,
    pose_column_pairs,
)
from mosaic.core.pipeline.identity_scheme import write_identity_scheme
from mosaic.core.pipeline.joined_export import (
    JoinedExportMissingError,
    entry_source_uid,
    join_to_read,
)
from mosaic.core.pipeline.markers import (
    PhaseMarker,
    write_phase_marker,
)
from mosaic.core.pipeline.op_identity import OP_IDENTITY_SCHEME, op_run_id
from mosaic.core.pipeline.placement import EntryAxis
from mosaic.core.pipeline.tracking_roots import tracking_root, tracking_root_default
from mosaic.core.pipeline.tracks_axis import register_frames_read_reader
from mosaic.core.pipeline.tracks_index import tracks_index_path
from mosaic.core.pipeline.tracks_identity import (
    infer_variant_payload,
    tracks_run_id,
    write_tracks_variant,
)
from mosaic.core.params import (
    HASH_EXCLUDE,
    Declared,
)
from mosaic.core.pipeline.media_input import MediaInputParams
from mosaic.core.pipeline.entry_cameras import route_cameras_read, unheld_camera_clause
from mosaic.core.pipeline.entry_claim import (
    holding_entry,
    open_entry,
    phase_activity,
    release_entry,
)
from mosaic.core.pipeline.ops import (
    FROM_TRAINING,
    ModelReference,
    Op,
    OpIdentity,
    register_op,
)
from mosaic.core.pipeline.preprocess_index import (
    MediaVariantDriftedError,
    MediaVariantMissingError,
)
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.track_library.helpers import column_array
from mosaic.core.pipeline.variant_source import (
    VariantLookup,
    unreadable_variant_refusal,
)
from mosaic.runlog import now_iso
from mosaic.tracking.common.bridge import (
    BridgeCounts,
    publish_or_record,
    publish_tracks_table,
)
from mosaic.tracking.common.detection_params import (
    IMAGE_SIZE_AUTO_NOTE,
    AgnosticNms,
    DistanceOverRadiusThreshold,
    ImageSize,
    InferencePrecision,
    IouThreshold,
    MaxDetections,
)
from mosaic.tracking.common.params import DEVICE_INDEX_NOTE
from mosaic.tracking.common.scope import (
    camera_failures,
    shadowed_keys,
    shared_key_failures,
    never_handed_refusal,
    record_unresolved,
    refuse_unjoinable,
    run_entries,
    unrouted_failures,
)
from mosaic.tracking.common.tool_input import (
    StoreExportMissingError,
    entry_runner_sources,
)
from mosaic.tracking.common.ultralytics_env import (
    PREDICT_IDLE_SECONDS,
    progress_activity,
    reported_frames_read,
    request_sources,
)
from mosaic.tracking.image_size import DEFAULT_IMAGE_SIZE, resolve_image_size
from mosaic.tracking.model_refs import (
    model_kind_for,
    observed_model_source,
    resolve_model,
)
from mosaic.core.pipeline.writers import write_parquet_atomic

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset, ResolvedScopeEntry
    from mosaic.core.entry import Entry
    from mosaic.core.pipeline._utils import ResolvedScope


# --- Where inference output lands ----------------------------------------


def infer_run_root(ds: Dataset, kind: str, run_id: str) -> Path:
    """``_tracking/<infer-kind>/<run_id>/``, the root of one inference run.

    Formerly ``predictions/<kind>/<run_id>/`` under a root of its own. That root
    was written and never read: no resolver, no CLI command, no reindex, prune or
    portability pass, and no reference in any sibling repository. Its index was
    not merely unread but unmaintainable -- ``video_abs_path`` was stored
    absolute and reached by no portability pass, so it was silently wrong on
    every moved or synced dataset.

    Nothing of value went with it. Every column of the deleted row survives
    elsewhere: the run identifier and the entry as ``producer_run_id`` and
    ``group``/``sequence`` on the tracks row, the model as ``params.model`` in
    ``tracks/<variant>/params.json`` (a superset -- it carries a weights digest
    where the old column carried ``""`` for bare-path weights), the frame range
    in the same params blob, ``n_rows`` on the tracks row, and this directory as
    its ``source_abs_path``. Only ``video_abs_path`` had no survivor, and it was
    the wrong one.

    The parquet stays as an audit artifact under a shorter retention window: it
    is what shows what a detector emitted before schema coercion,
    which is exactly what a bad model needs to be diagnosed against.
    """
    return ds.get_root(kind) / run_id


_PREDICTIONS_NAME: Final = "predictions.parquet"
"""What one entry's raw predictions are called, inside its working directory.

Spelled here and again in ``TRACKING_ROOTS``, which is in ``core`` and cannot
import this module."""


# --- The per-video seam ---------------------------------------------------


@dataclass(frozen=True, slots=True)
class VideoInput:
    """One entry's video, and what running a model over it is given.

    *video_paths* are the files that the model reads, in order on one frame axis.
    For an op whose runner reads them, they are a media variant's file, or the
    entry's clips, with a store as its chunk files or, when those are not the
    frames mosaic reads, its export. For the localizer, which reads in this
    process, they are a media variant's file, the entry's clips, or their join
    when their frame rates differ. Read from the entry media, frame ``i`` of what
    is read is frame ``i`` of the entry.

    *facts* are parallel to *video_paths* and **gated**: the caller has already
    derived the read-target verdict and refused a file that needs an analysis
    transcode first. The caller makes the check rather than ``open_frame_reader``,
    because every op passes through the caller and two of the three never open the
    video in this process.
    """

    video_paths: tuple[Path, ...]
    work_dir: Path
    facts: tuple[MediaFacts, ...]
    on_output: Callable[[str], None]
    cancel_check: Callable[[], bool] | None
    windows: tuple[StoreWindow | None, ...]
    """The chunks of each store in *video_paths* that the model reads, ``None`` for
    a file read whole. A store is handed to the localizer alone, and a runner is
    handed its chunk files or its export."""


@dataclass(frozen=True, slots=True)
class VideoPredictions:
    """One video's raw predictions, and where they were published.

    ``published_path`` is ``None`` when the caller computed the frame in this
    process and the scaffold must still write it -- which is what the heatmap
    localizer does. The two Ultralytics ops run out of process and the runner
    writes the parquet itself, atomically, so re-writing it here would copy a
    whole table to the path it already occupies.

    ``frame`` without a row is a result, from a video in which the model did not
    detect anything, and its empty table is published.

    ``frames_read`` is how many frames the model read, which the table cannot say:
    a frame without a detection has no row. ``None`` when the runner does not
    report it.
    """

    frame: pd.DataFrame
    frames_read: int | None
    published_path: Path | None = None


PerVideo: TypeAlias = Callable[[VideoInput], VideoPredictions]
"""What an op does with one entry's video."""


@dataclass(frozen=True, slots=True)
class PreparedModel:
    """An op's model, checked by its preflight and ready for each entry's video.

    ``observed`` is what the preflight learned about the machine that runs the
    model: for the two Ultralytics ops, which release the environment holds. It
    is recorded beside the tracks variant as provenance and enters no
    identifier.
    """

    per_video: PerVideo
    observed: Mapping[str, str]


# --- Params --------------------------------------------------------------


_MODEL_DESCRIPTION = (
    "The weights to predict with, as a path or as the run identifier of the "
    "training run that produced them."
)

_CONF_THRESHOLD_DESCRIPTION = (
    "Minimum detection confidence a prediction must reach to be written."
)

_IMGSZ_DESCRIPTION = (
    "Longest side a frame is resized to before the model reads it. "
    f"{IMAGE_SIZE_AUTO_NOTE}"
)

_FRAME_STEP_DESCRIPTION = (
    "Stride between the frames predicted on. A wider stride covers a long "
    "recording without predicting on every frame of it."
)

_START_FRAME_DESCRIPTION = "First frame to predict on, inclusive."

_END_FRAME_DESCRIPTION = (
    "The frame that prediction stops before. Unset runs to the end of the video."
)

_MAX_FRAMES_DESCRIPTION = (
    "Ceiling on how many frames are predicted on per entry. Unset predicts on "
    "the whole range."
)

_CONVERT_TO_TRACKS_DESCRIPTION = (
    "Bridge the predictions into a standardized tracks table once inference "
    "finishes, instead of leaving them in the run directory alone."
)

_DEVICE_DESCRIPTION = (
    "Which accelerator the model runs on, in the tool's own spelling: a GPU "
    "index, or 'cpu'."
) + DEVICE_INDEX_NOTE

_BATCH_SIZE_DESCRIPTION = "How many frames the model reads in one forward pass."

_SAVE_IMAGES_DESCRIPTION = (
    "Write an annotated image per predicted frame beside the predictions, which "
    "is for inspecting a model rather than for any consumer downstream."
)


_WINDOW_FIELDS: tuple[str, ...] = (
    "start_frame",
    "end_frame",
    "frame_step",
    "max_frames",
)


class _InferParamsBase(MediaInputParams):
    """What every inference op predicts with.

    The settings alone. Which entries a run covers and whether it recomputes
    are arguments to the run. Each subclass names its op kind for a refusal.

    ``convert_to_tracks`` reaches ``identity_dump()`` where the same knob on
    :class:`~mosaic.tracking.common.params.TrackerOpParams` is ``HASH_EXCLUDE``.
    Whether the two should agree is open: bridging writes a second artifact from
    predictions that are already on disk, which argues for excluding it, and the
    exclusion would move every ``infer-*`` run identifier and every tracks
    variant minted from one.
    """

    model: Annotated[
        str, Declared(_MODEL_DESCRIPTION, descriptive_name="Trained model to use")
    ]
    conf_threshold: Annotated[
        float,
        Declared(
            _CONF_THRESHOLD_DESCRIPTION, descriptive_name="Minimum detection confidence"
        ),
    ] = 0.25
    frame_step: Annotated[
        int,
        Declared(
            _FRAME_STEP_DESCRIPTION, descriptive_name="Step between processed frames"
        ),
    ] = 1
    start_frame: Annotated[
        int, Declared(_START_FRAME_DESCRIPTION, descriptive_name="Start frame")
    ] = 0
    end_frame: Annotated[
        int | None, Declared(_END_FRAME_DESCRIPTION, descriptive_name="End frame")
    ] = None
    max_frames: Annotated[
        int | None,
        Declared(_MAX_FRAMES_DESCRIPTION, descriptive_name="Maximum number of frames"),
    ] = None
    convert_to_tracks: Annotated[
        bool,
        Declared(
            _CONVERT_TO_TRACKS_DESCRIPTION, descriptive_name="Convert output to tracks"
        ),
    ] = True
    device: Annotated[
        str,
        HASH_EXCLUDE,
        Declared(_DEVICE_DESCRIPTION, descriptive_name="Compute device"),
    ] = "0"
    batch_size: Annotated[
        int,
        HASH_EXCLUDE,
        Declared(_BATCH_SIZE_DESCRIPTION, descriptive_name="Batch size"),
    ] = 8
    save_images: Annotated[
        bool,
        HASH_EXCLUDE,
        Declared(_SAVE_IMAGES_DESCRIPTION, descriptive_name="Write annotated images"),
    ] = False

    window_fields = _WINDOW_FIELDS


class _UltralyticsInferParams(_InferParamsBase):
    """What both Ultralytics inference ops predict with besides the base settings.

    Every detection argument the predictor reads is a field and is passed
    explicitly, so an upstream retune of a default cannot re-mean an identifier
    already minted. The defaults are the ones the pinned Ultralytics and POLO
    releases apply, except ``imgsz``. ``imgsz`` defaults to ``"auto"``, the size
    recorded with the model's mosaic training, and 640 without that record.
    ``infer-localizer`` runs mosaic's own network, which reads none of them, so
    they are declared here rather than on the base.
    """

    imgsz: Annotated[
        ImageSize,
        Declared(_IMGSZ_DESCRIPTION, unit="px", descriptive_name="Model input size"),
    ] = FROM_TRAINING
    max_det: MaxDetections = 300
    agnostic_nms: AgnosticNms = False
    precision: InferencePrecision = "fp32"


class PoseInferParams(_UltralyticsInferParams):
    op_kind = "infer-pose"

    iou: IouThreshold = 0.7


# No `iou`: POLO's locate NMS suppresses by distance over radius and never reads
# one, so the field would key a run and change nothing.
class PointInferParams(_UltralyticsInferParams):
    op_kind = "infer-points"

    dor: DistanceOverRadiusThreshold = None


_NUM_CLASSES_DESCRIPTION = (
    "How many output heatmap channels the localizer network has. Must "
    "match the architecture the referenced model was trained with."
)

_INITIAL_CHANNELS_DESCRIPTION = (
    "Base channel width of the localizer network. Must match the "
    "architecture the referenced model was trained with."
)

_THRESHOLDS_DESCRIPTION = (
    "Minimum confidence a detected peak must reach, applied to every class."
)

_LOCALIZER_IMGSZ_DESCRIPTION = (
    "An image size that the run identifier records, kept because the identifiers "
    "of existing runs contain it. The localizer reads each frame at its decoded "
    "size."
)

_LOCALIZER_IMGSZ_UNWIRED = "The localizer hands its network no image size"

_LOCALIZER_CONF_THRESHOLD_DESCRIPTION = (
    "A detection confidence that the run identifier records. The localizer keeps "
    "a peak by thresholds and does not read this value."
)

_LOCALIZER_CONF_THRESHOLD_UNWIRED = "The localizer keeps its peaks by thresholds"

_LOCALIZER_BATCH_SIZE_DESCRIPTION = (
    "A batch size that the localizer does not read. It runs its network on one "
    "frame at a time."
)

_LOCALIZER_BATCH_SIZE_UNWIRED = "The localizer reads one frame at a time"


class LocalizerInferParams(_InferParamsBase):
    op_kind = "infer-localizer"

    conf_threshold: Annotated[
        float,
        Declared(
            _LOCALIZER_CONF_THRESHOLD_DESCRIPTION,
            unwired=_LOCALIZER_CONF_THRESHOLD_UNWIRED,
            descriptive_name="Minimum detection confidence",
        ),
    ] = 0.25
    batch_size: Annotated[
        int,
        HASH_EXCLUDE,
        Declared(
            _LOCALIZER_BATCH_SIZE_DESCRIPTION,
            unwired=_LOCALIZER_BATCH_SIZE_UNWIRED,
            descriptive_name="Batch size",
        ),
    ] = 8
    num_classes: Annotated[
        int, Declared(_NUM_CLASSES_DESCRIPTION, descriptive_name="Number of classes")
    ] = 4
    initial_channels: Annotated[
        int,
        Declared(_INITIAL_CHANNELS_DESCRIPTION, descriptive_name="Base network width"),
    ] = 32
    thresholds: Annotated[
        float,
        Declared(_THRESHOLDS_DESCRIPTION, descriptive_name="Minimum peak confidence"),
    ] = 0.5
    imgsz: Annotated[
        int,
        Declared(
            _LOCALIZER_IMGSZ_DESCRIPTION,
            unit="px",
            unwired=_LOCALIZER_IMGSZ_UNWIRED,
            descriptive_name="Recorded image size (unused)",
        ),
    ] = DEFAULT_IMAGE_SIZE


# --- Shared machinery ----------------------------------------------------


def infer_payload(
    params: MediaInputParams, model_id: str, imgsz: int
) -> dict[str, object]:
    """Return what names an inference run, its tracks variant and the variant's sidecar.

    Args:
        params: Op params. ``identity_dump()``, ``media`` and ``camera`` enter the
            payload.
        model_id: The training run that produced the weights, or a digest of
            the weights when they were given as a bare path. The model is what
            determined the predictions, so leaving it out would let two
            detectors share one identifier.
        imgsz: The image size the run predicts at, in pixels. It replaces the
            ``imgsz`` of ``identity_dump()``, which is ``"auto"`` when the size
            is read from the model's training record.
    """
    return infer_variant_payload(
        {**params.identity_dump(), "imgsz": imgsz},
        model_id,
        media=params.media,
        camera=params.camera,
    )


def infer_run_id(
    kind: str, version: str, params: MediaInputParams, model_id: str, imgsz: int
) -> str:
    """Mint an inference run identifier.

    It is the run id of :func:`infer_identity`, which mints it from the payload
    that the run's tracks variant is minted from, and the two identifiers
    coincide.

    Args:
        kind: The op kind, e.g. ``"infer-points"``.
        version: The op's declared version -- a visible segment, not hashed.
        params: Op params, as :func:`infer_payload` reads them.
        model_id: The model's identity, as :func:`infer_payload` reads it.
        imgsz: The image size the run predicts at, in pixels.
    """
    return infer_identity(kind, version, params, model_id, imgsz).run_id


def _name_the_body_centre(df: pd.DataFrame) -> None:
    """Give *df* the ``X``/``Y`` that ``mosaic_v1`` means by the body centre.

    Modifies *df* in place; it is already the bridge's private copy.

    Every inference producer reports a position and none of them reports it
    under the schema's name, so all three wrote ``mosaic_v1`` tables that no
    consumer reading a body centre could use -- the overlay drew nothing,
    ``nearest-neighbor`` and the social-force chain found no column, and the two
    crop features fell back to a centre that was not there.

    Two shapes, because two things are being named rather than computed:

    * A **pose** model localizes landmarks and no centre, so the centre is the
      mean of its keypoints -- the same rule every tracker bridge already
      applies, and what a midline skeleton's centre is by construction.
    * A **point** model (POLO) and the **localizer** each report one position per
      detection already, under the lowercase ``x``/``y`` their raw tables use.
      That is the point the model was trained on, which is the body centre only
      when the annotated point was; only its name was wrong. A pose with one
      keypoint is the same case, and its mean is that keypoint.

    The renaming lives here rather than in the producers deliberately. The
    predictions parquet beside each entry is an audit artifact showing what a
    detector emitted *before* schema coercion, and ``POINT_COLUMNS`` is a wire
    contract crossing a subprocess boundary -- so coercing at the bridge keeps
    both honest and needs no protocol change.

    Does nothing when ``X``/``Y`` are already present, and leaves them absent
    when the table carries neither keypoints nor a lowercase pair, so validation
    reports the real shortfall rather than a fabricated column.
    """
    if {"X", "Y"} <= set(df.columns.astype(str)):
        return
    if pose_column_pairs(df.columns.astype(str)):
        df["X"], df["Y"] = frame_keypoint_centroid(df)
        return
    if {"x", "y"} <= set(df.columns.astype(str)):
        # Renamed, not copied: one position under two names in one table is an
        # invitation to read the one the schema does not define.
        df["X"] = df.pop("x").astype(float)
        df["Y"] = df.pop("y").astype(float)


def _name_the_detection(df: pd.DataFrame) -> None:
    """Give *df* the ``id`` that numbers the detections of each frame.

    Modifies *df* in place; it is already the bridge's private copy.

    A point model (POLO) and the localizer number each frame's detections from 0
    under ``detection_id``, the name that ``POINT_COLUMNS`` gives that number on
    the wire and in the predictions parquet. ``mosaic_v1`` calls it ``id``, and a
    pose model's runner already writes it under that name. In every inference
    table the number tells the detections of one frame apart and names no animal
    across frames.

    Renamed rather than copied, for the reason :func:`_name_the_body_centre`
    gives for ``x``/``y``. Does nothing when ``id`` is already present.
    """
    if "id" not in df.columns and "detection_id" in df.columns:
        df["id"] = df.pop("detection_id")


def standard_inference_columns(
    df: pd.DataFrame, group: str, sequence: str, timing: MediaFacts
) -> pd.DataFrame:
    """Return a copy of *df* with the columns that ``mosaic_v1`` names.

    Adds the entry's ``group`` and ``sequence`` and each frame's ``time`` at the
    rate of *timing*, and names ``id`` and ``X``/``Y`` from the columns that the
    producer reported. A table whose producer reported no ``id`` keeps none, and
    the strict validation of :func:`_bridge_df_to_tracks` refuses it.

    Raises:
        ValueError: If *timing* reports a frame rate that is not positive.
    """
    named = df.copy()
    named["group"] = group
    named["sequence"] = sequence
    _name_the_detection(named)
    named["time"] = concatenated_timeline((timing,)).times(column_array(named, "frame"))
    _name_the_body_centre(named)
    return named


def _bridge_df_to_tracks(
    ds: Dataset,
    df: pd.DataFrame,
    group: str,
    sequence: str,
    *,
    tracks_variant: str,
    producer_run_id: str,
    kind: str,
    seq_dir: Path,
    consumed_media: Sequence[Path],
    model_pt: Path,
    timing: MediaFacts,
    axis: EntryAxis,
    frames_read: int | None,
    camera: str,
) -> BridgeCounts:
    """Publish an inference DataFrame as a standardized ``tracks/`` parquet.

    Names the columns that the schema requires (:func:`standard_inference_columns`),
    then publishes through the bridge that every tracker shares. ``tracks_variant``
    names the directory as well as the row, and two models (or two parameter sets)
    never write to one path.

    No runner reports a time, so ``time`` is each frame's time in seconds on a
    single clip at the rate of *timing*. The shared bridge then retimes the table
    as it retimes a tracker's: by the clips' rates for several clips, and on the
    source timeline for a variant, unless the variant contains every frame of a
    single clip at its true rate.

    The table replaces the one that the variant already has for the entry, and
    always comes from the predictions just made. An inference run predicts on every
    entry, and the file that the model reads can change under one run id, as when a
    media variant is written again or the entry is transcoded again.

    Predictions without a row are the result for a video in which the model did not
    detect anything. They are published as an empty table, which replaces an earlier one
    as any other table does. The Ultralytics runner writes such predictions with its
    full column set, and the localizer's builder returns its columns without a row. The
    bridge then names the same columns that it names for predictions with rows, and the
    empty table satisfies the schema.

    Args:
        ds: The dataset.
        df: The predictions, as the model's runner reported them, possibly
            without a row.
        group: The entry's group, which may be empty.
        sequence: The entry's sequence.
        tracks_variant: The tracks variant that the table belongs to.
        producer_run_id: The inference run that produced the predictions.
        kind: The inference op, recorded as the row's ``producer``.
        seq_dir: The entry's working directory, which contains the predictions.
        consumed_media: The media files that the table derives from: the video
            that the model read and, for a media variant, the entry media that it
            was made from.
        model_pt: The weights that the model loaded.
        timing: The facts of the file that the model read, or of the first of
            the clips that the localizer read. Its frame rate times the table.
        axis: What the model read of the entry's media, which places the table
            on the entry's axes.
        frames_read: How many frames the model read, or ``None`` when its runner
            does not report it.
        camera: The camera that the run's params name, or ``""``, which the row
            records.

    Returns:
        Counts of the published table, which are ``(0, 0)`` for an empty one.

    Raises:
        ValueError: If *timing* reports a frame rate that is not positive, or a
            ``frame`` and ``id`` pair repeats, as when a producer reports two
            detections of one frame under one number. Nothing is published.
        TrackSchemaError: If the table lacks a column that its schema requires,
            such as an ``id`` that its producer did not report. Nothing is
            published.
    """
    df = standard_inference_columns(df, group, sequence, timing)
    if "id" in df.columns:
        # One `id` twice in a frame is one individual in two places. Refused
        # here, because a producer that loses its detection number publishes
        # every detection as one animal, and the table still satisfies the
        # schema. A table without `id` is refused by the validation below.
        refuse_repeated_rows(df, f"{kind} table of {make_entry_key(group, sequence)}")
    return publish_tracks_table(
        ds,
        df,
        kind=kind,
        group=group,
        sequence=sequence,
        tracks_variant=tracks_variant,
        producer_run_id=producer_run_id,
        # The prediction directory this run wrote: the row-level pointer from a
        # tracks table back to the predictions that produced it.
        source=seq_dir,
        consumed=[*consumed_media, model_pt],
        axis=axis,
        frames_read=frames_read,
        # A detection's `id` numbers it within its frame, so it follows no animal.
        carries_tracklets=False,
        camera=camera,
        # Strict here alone. Every *tracker* write path validates leniently,
        # because a missing required column is merely an incomplete table, and
        # whether that should still be true is a separate question with a wider
        # blast radius. This bridge derives the columns that its producers do not
        # write, so it can assert its own work: a report printed under a
        # "completed" line is how the absence survived in the first place.
        strict=True,
    )


def infer_identity(
    kind: str, version: str, params: MediaInputParams, model_id: str, imgsz: int
) -> OpIdentity:
    """What an inference run with these params will be called. Reads nothing.

    The identity half of :func:`_run_inference_op`, of
    :func:`planned_infer_identity` and of :func:`infer_run_id`, which call this
    rather than computing the same two identifiers a second way. Both are
    minted from one :func:`infer_payload`.

    Args:
        kind: The op kind.
        version: The op's declared version.
        params: Op params, as :func:`infer_payload` reads them.
        model_id: The model's identity, as :func:`infer_payload` reads it.
        imgsz: The image size the run predicts at, in pixels.
    """
    payload = infer_payload(params, model_id, imgsz)
    return OpIdentity(
        run_id=op_run_id(kind, version, payload),
        tracks_variant=tracks_run_id(kind, version, payload),
    )


def planned_infer_identity(
    ds: Dataset,
    kind: str,
    version: str,
    params: _InferParamsBase,
    declared: ModelReference,
    stated: ImageSize,
) -> OpIdentity:
    """What an inference run with these params will be called. Writes nothing.

    A planner needs the identity before the run happens, because a feature step
    reading the produced tables hashes the *variant*, so the whole chain
    resolves in one walk or not at all.

    The kind of the model is checked first, then its identity is resolved, then
    its image size, as :func:`_run_inference_op` resolves them. The model
    reference resolves through ``planned_model_id``, so an inference step whose
    weights are a training step's output in the same graph is resolvable before
    that training has run: a reference that is a run identifier is its own
    identity, which is exactly what ``resolve_model`` returns for it. Its image
    size is read from the model's training record, and such a step stays unnamed
    until its training is registered, unless *stated* gives the size.

    Args:
        ds: The dataset the run belongs to.
        kind: The op kind.
        version: The op's declared version.
        params: Op params.
        declared: The model reference that the op declares.
        stated: The ``imgsz`` of *params*, a number or ``"auto"``.

    Raises:
        ModelReferenceRefusedError: ``params.model`` is a run id of a training
            kind *declared* does not accept.
        IdentityDeferred: The model is not on disk yet, and its identity is
            read from it, or, under ``"auto"``, its training is not
            registered.
    """
    from mosaic.tracking.common.mint import planned_image_size, planned_model_id

    train_kind = model_kind_for(kind, declared, [params.model])
    model_id = planned_model_id(ds, kind, [params.model], train_kind)
    imgsz = planned_image_size(ds, kind, params.model, train_kind, stated)
    return infer_identity(kind, version, params, model_id, imgsz)


@dataclass(frozen=True, slots=True)
class _InferenceEntry:
    """One entry to predict on, with the files that the model reads and their axis.

    Attributes:
        group: The entry's group.
        sequence: The entry's sequence.
        video_paths: The files that the model reads, as :class:`VideoInput`
            describes them.
        facts: The facts of *video_paths*, parallel to them and gated for
            analysis.
        windows: The chunks of each store in *video_paths* that the model
            reads, parallel to them, ``None`` for a file read whole.
        consumed_media: The media files that a table from this entry derives
            from.
        axis: How a table from this entry is placed on the entry's axes.
        source_uid: The identity of the entry's media, or of the variant's
            file, as a tracker's work item records it
            (:func:`~mosaic.core.pipeline.joined_export.entry_source_uid`). It
            is the clips' identity, not the identity of the join or the export
            that the model may read instead.
    """

    group: str
    sequence: str
    video_paths: tuple[Path, ...]
    facts: tuple[MediaFacts, ...]
    windows: tuple[StoreWindow | None, ...]
    consumed_media: tuple[Path, ...]
    axis: EntryAxis
    source_uid: str

    @property
    def key(self) -> str:
        return make_entry_key(self.group, self.sequence)


def _inference_entry(
    ds: Dataset,
    entry: ResolvedScopeEntry,
    *,
    kind: str,
    variants: VariantLookup | None,
    windowed: bool,
) -> _InferenceEntry:
    """Return the files that the model reads for *entry*: its media, or a variant's.

    A variant is a plain video that mosaic wrote. It is never an imgstore to
    export, and its index row's stored facts describe it without a probe.
    *variants* is ``None`` when the run reads the entry media.

    Every clip of the entry media is read, as *kind*'s root declares
    (``TrackingRoot.reads``). An op whose runner reads the files is handed the
    entry's files in order, as the Ultralytics tracker is
    (:func:`~mosaic.tracking.common.tool_input.entry_runner_sources`): its clips,
    and a store's chunk files or its export, with no join. The localizer reads
    the clips in this process on the entry's frame axis, and reads their join
    only when their frame rates differ, by the rule that mosaic's reader follows
    everywhere (:func:`~mosaic.core.pipeline.joined_export.join_to_read`). Either
    way, clips that cannot be read as one video are refused first, as a tracker
    refuses them (:func:`~mosaic.tracking.common.scope.refuse_unjoinable`).

    *windowed* says whether the run's frame window narrows what the model reads,
    which the entry's :class:`EntryAxis` needs to know.

    Raises:
        MediaProbeError: If the entry's sequence cannot be placed on its
            recording's frame axis.
        MediaVariantMissingError: If the variant lacks a file for the entry.
        MediaVariantDriftedError: If the entry's media changed after the
            variant's file was written.
        JoinedSourceMismatchError: If the entry's clips differ in frame
            geometry or one reports no frame rate; if they include a store and
            the op's runner reads them; or if they are stores whose frame rates
            differ.
        StoreExportMissingError: If the op's runner reads a store whose chunks
            are not the frames mosaic reads, and the store has no export.
        JoinedExportMissingError: If the localizer must read the entry's clips
            through a join and there is no single current one.
        ToolCodecError: If the op hands its model's runner a file whose codec
            that runner's decoder cannot be expected to open.
    """
    in_process = tracking_root(kind).reads == "in-process"
    group, sequence, resolved = entry.group, entry.sequence, entry.resolved
    first_frame = resolved.first_frame
    variant = variants.resolve(ds, entry) if variants is not None else None
    if variant is not None:
        paths, stored = (variant.path,), (variant.facts,)
        clip_windows: tuple[StoreWindow | None, ...] = (None,)
        consumed_media = variant.consumed_media
        axis = EntryAxis.of_variant(
            variant.mapping(),
            first_frame=first_frame,
            time_offset=resolved.time_offset,
        )
    else:
        # Before a join is looked up, so that clips no join can hold are named
        # for what is wrong with them rather than reported as unjoined.
        refuse_unjoinable(
            ds,
            kind,
            group,
            sequence,
            resolved.paths,
            resolved.facts,
            windows=resolved.windows,
            hands_over_path=not in_process,
        )
        paths, stored = tuple(resolved.paths), tuple(resolved.facts)
        clip_windows = tuple(resolved.windows)
        consumed_media = paths
        axis = EntryAxis.of_entry_media(
            resolved.facts,
            windowed=windowed,
            first_frame=first_frame,
            time_offset=resolved.time_offset,
        )
    source_uid = entry_source_uid(stored)
    targets: tuple[Path, ...]
    facts: tuple[MediaFacts, ...]
    windows: tuple[StoreWindow | None, ...]
    if in_process:
        joined = join_to_read(ds, entry, asker=kind) if variant is None else None
        targets = (joined,) if joined is not None else paths
        windows = (None,) if joined is not None else clip_windows
        # The gate, run here rather than inside the reader, as it is for the ops
        # whose runner reads the files. A join is not the file the index
        # measured, so it is probed.
        facts = tuple(
            verified_read_facts(
                list(targets), None if joined is not None else stored, "analysis"
            )
        )
    else:
        # The runner reads the files itself, gated here because it cannot call
        # the gate. Routing left a required-but-unlinked entry out of the
        # entries read, and recorded it as failed, before any defective original
        # was opened.
        files = entry_runner_sources(
            ds,
            group,
            sequence,
            paths,
            stored,
            windows=clip_windows,
            kind=kind,
            variant=variant,
        )
        targets = tuple(file.path for file in files)
        facts = tuple(file.facts for file in files)
        windows = (None,) * len(targets)
    return _InferenceEntry(
        group=group,
        sequence=sequence,
        video_paths=targets,
        facts=facts,
        windows=windows,
        consumed_media=consumed_media,
        axis=axis,
        source_uid=source_uid,
    )


def _refuse_unbuilt(
    kind: str, unbuilt: Sequence[JoinedExportMissingError | StoreExportMissingError]
) -> None:
    """Raise one error naming every entry whose join or store export cannot be read.

    Such an entry lacks its store export or its join, has two current joins of
    its clips, or has a clip without the content identity that names a join. Each
    has its own remedy, an op run once per entry or a choice only the user can
    make, so the error names each entry with what to do, before any model is
    loaded. A single entry's error is raised as it is. Several of one kind are
    raised as that kind, and a mix as ``FileNotFoundError``, the base that both
    share.

    Raises:
        JoinedExportMissingError: If every entry lacks a join.
        StoreExportMissingError: If every entry lacks a store export.
        FileNotFoundError: If some entries lack a join and others a store export.
    """
    if not unbuilt:
        return
    if len(unbuilt) == 1:
        raise unbuilt[0]
    reasons = "\n".join(str(error) for error in unbuilt)
    message = (
        f"[{kind}] {len(unbuilt)} entries cannot be read yet, and no model was "
        f"run. Each is named below with what to do:\n{reasons}"
    )
    if all(isinstance(error, JoinedExportMissingError) for error in unbuilt):
        raise JoinedExportMissingError(message)
    if all(isinstance(error, StoreExportMissingError) for error in unbuilt):
        raise StoreExportMissingError(message)
    raise FileNotFoundError(message)


def _run_inference_op(
    ds: Dataset,
    params: _InferParamsBase,
    ctx: JobContext,
    *,
    scope: ResolvedScope | None = None,
    kind: str,
    version: str,
    declared: ModelReference,
    prepare_model: Callable[[str, int], PreparedModel],
    stated: ImageSize,
) -> str:
    """Shared scaffold: resolve model, preflight, loop scoped videos, predict, bridge.

    The run resolves its model first, then the image size, then names itself
    with :func:`infer_identity`, and only then writes. A missing model therefore
    raises its own error before an error about the size. *stated* is the
    ``imgsz`` of the op's params, a number or ``"auto"``.
    :func:`~mosaic.tracking.image_size.resolve_image_size` resolves ``"auto"`` to
    the size in the model's training record, and to
    :data:`~mosaic.tracking.image_size.DEFAULT_IMAGE_SIZE` without one.
    *prepare_model* receives the weights path and the resolved size.

    How the op's model reads an entry's media is declared on its tracking root
    (``TrackingRoot.reads``): through mosaic's runner, which is handed the
    entry's files, or in this process. That decides whether a store's chunks or
    its export are read, and which files' verdicts gate the read.

    When ``media`` names a variant, each entry's model reads the variant's file
    and its table is mapped back into the entry's source space. An entry whose
    variant is missing or out of date fails alone and counts as lost.

    An entry of several cameras is read at the camera that ``camera`` names. An
    entry that the run cannot read at one camera fails alone and counts as lost:
    one of several cameras with ``camera`` unset, and, when the run's scope names
    its entries, one that lacks the named camera. An unscoped run leaves out
    an entry that lacks it, and states none of those entries.

    An inference op predicts on every entry on every run, and publishes each
    entry's table when ``convert_to_tracks`` is set. The ``overwrite`` argument
    that each op's ``run`` receives does not affect an inference op.
    """
    if not ds.has_root(kind):
        ds.set_root(kind, tracking_root_default(kind))

    # The weights this run loads, and the identity that names them. The run's
    # two identifiers are minted by ``infer_identity`` below, the one place
    # that mints them.
    model_kind = model_kind_for(kind, declared, [params.model])
    model = resolve_model(ds, params.model, model_kind)
    model_id = model.model_id
    # After the model, so a model that is missing raises its own error.
    imgsz = resolve_image_size(ds, params.model, model_kind, stated)

    identity = infer_identity(kind, version, params, model_id, imgsz)
    run_id = identity.run_id
    ctx.set_run_id(run_id)

    scope_entries = scope.op_entries if scope is not None else None
    shared: dict[Entry, FileNotFoundError] = {}
    media_scope = ds.media_scope(scope_entries, shared=shared)
    cameras = route_cameras_read(
        media_scope,
        params.camera,
        scoped=scope_entries is not None,
    )
    unrouted_entries = unrouted_failures(cameras)
    refused_entries = (*camera_failures(cameras), *shared_key_failures(shared))
    # What a batch's commit judges, stated before any entry runs: every entry the
    # run reads or refuses, those whose media could not be routed among them. An
    # entry that an unscoped run leaves out for lacking the camera is not one. It
    # states the entries only. Every entry read is still handed to the model.
    # A run that publishes no tracks still records its tracks variant. It declares
    # the tracks pair, which no entry owes a row in.
    entries = sorted(
        {
            *((entry.group, entry.sequence) for entry in cameras.read.values()),
            *((failure.group, failure.sequence) for failure in refused_entries),
            *((failure.group, failure.sequence) for failure in unrouted_entries),
        }
    )
    tracks_pair = (tracks_index_path(ds), identity.tracks_variant)
    ctx.state_entries(
        entries,
        [tracks_pair],
        owed=None if params.convert_to_tracks else {tracks_pair: ()},
    )
    if not (cameras.read or refused_entries or unrouted_entries):
        unheld = unheld_camera_clause(media_scope.cameras, params.camera, cameras)
        print(f"[{kind}] No media entries match the given scope{unheld}.")
        return run_id

    work: list[_InferenceEntry] = []
    # Entries whose variant could not be read, by key, and those whose media
    # could not be routed, whose sequence could not be placed on its recording's
    # frame axis, or that the run cannot read at one camera. Each is recorded as
    # failed here, and counts as attempted and lost below.
    unread: dict[str, ResolvedScopeEntry] = {}
    record_unresolved(ctx, (*unrouted_entries, *refused_entries))
    lost_before = (*unrouted_entries, *refused_entries)
    shadowed = shadowed_keys(
        lost_before,
        (make_entry_key(e.group, e.sequence) for e in cameras.read.values()),
    )
    unplaced = {
        failure.key
        for failure in lost_before
        if not (failure.shares_key and failure.key in shadowed)
    }
    # Entries whose join or store export cannot be read. They fail the run
    # together, before any model runs.
    unbuilt: list[JoinedExportMissingError | StoreExportMissingError] = []
    kept = list(cameras.read.values())
    variants = (
        VariantLookup.read(
            ds, params.media, [(entry.group, entry.sequence) for entry in kept]
        )
        if params.media
        else None
    )
    for entry in kept:
        try:
            work.append(
                _inference_entry(
                    ds,
                    entry,
                    kind=kind,
                    variants=variants,
                    windowed=bool(params.frame_window),
                )
            )
        except (MediaVariantMissingError, MediaVariantDriftedError) as exc:
            key = make_entry_key(entry.group, entry.sequence)
            ctx.entry_failed(key, exc)
            unread[key] = entry
        except MediaProbeError as exc:
            key = make_entry_key(entry.group, entry.sequence)
            ctx.entry_failed(key, exc)
            unplaced.add(key)
        except (JoinedExportMissingError, StoreExportMissingError) as exc:
            unbuilt.append(exc)
    _refuse_unbuilt(kind, unbuilt)
    # A refusal's command names each unread entry by its indexed key.
    named = run_entries(
        ds, [((entry.group, entry.sequence), entry) for entry in unread.values()]
    )
    unresolved = dict(zip(unread, named, strict=True))

    # When every entry is lost before a model runs, the run raises before it
    # probes a file or records a variant.
    never_handed = set(unresolved) | unplaced
    if not work and never_handed:
        unreadable = unreadable_variant_refusal(
            ds, kind, params.media, run_id, lost=never_handed, unresolved=unresolved
        )
        raise AllEntriesFailed(
            unreadable or never_handed_refusal(kind, run_id, never_handed)
        )

    # Preflight after the scope and before anything is written. Two orderings
    # matter here. It follows the scope because resolving media is local and
    # cheap while a probe spawns an interpreter and loads a checkpoint, so a run
    # whose media is unreadable -- or whose scope is empty, which returned
    # above -- should not pay for one. It precedes every write because what a
    # preflight refuses -- an environment that is not there, an upstream build
    # asked for point detection, a checkpoint the running build cannot load, a
    # model whose task is not this op's -- describes a run that never happened,
    # and that must not leave a tracks variant behind naming it.
    #
    # Nothing it reports reaches an identifier. Which environment ran, and what
    # version it holds, are properties of the machine, recorded beside the
    # variant as provenance.
    prepared = prepare_model(str(model.path), imgsz)
    per_video = prepared.per_video

    # The tracks variant these predictions will be bridged into, recorded beside
    # the tables. Same payload as the op run above, so the two identifiers
    # coincide -- which is what makes the predictions directory and the tracks
    # variant obviously the same run at a glance, while the index still keeps
    # them in separate columns.
    tracks_variant = identity.tracks_variant
    _ = write_tracks_variant(
        ds.get_root("tracks"),
        tracks_variant,
        kind,
        version,
        infer_payload(params, model_id, imgsz),
        observed={**observed_model_source(model), **prepared.observed},
    )

    ctx.set_total(len(work))
    run_root = infer_run_root(ds, kind, run_id)
    run_root.mkdir(parents=True, exist_ok=True)
    write_identity_scheme(run_root, OP_IDENTITY_SCHEME)

    done = 0
    # Entries that this run opened or could not hand to the model, and those whose
    # predictions it could not publish. An entry held by another execution was
    # never this run's to lose.
    attempted: set[str] = set(never_handed)
    lost: set[str] = set(never_handed)
    try:
        for i, item in enumerate(work):
            ctx.check_cancel()
            key = item.key
            ctx.progress.on_entry_start(i, len(work), key)
            ctx.progress.on_phase("infer", key)

            # The claim keeps two executions from writing one ``predictions.parquet``
            # at once. It is not a cache. Inference predicts on every entry and
            # publishes its table again on every run. The completion marker below
            # records that output is whole, and a run does not read it to skip an
            # entry, because a cache would be a behavior change with its own failure
            # mode (a skipped re-run over a corrected video). ``open_entry`` takes
            # the claim with the exclusive create and the ownership-checked release
            # that every tracker gets.
            opened = open_entry(
                ds,
                ctx,
                run_root,
                key,
                kind=kind,
                overwrite=False,
                idle_seconds=PREDICT_IDLE_SECONDS,
            )
            if opened is None:
                ctx.entry_ended(i + 1, len(work), key, None)
                ctx.heartbeat(i + 1)
                continue
            seq_dir, held = opened
            attempted.add(key)
            try:
                with holding_entry(
                    seq_dir, held, PREDICT_IDLE_SECONDS, ctx.cancel_token
                ) as hold:
                    outcome = per_video(
                        VideoInput(
                            video_paths=item.video_paths,
                            work_dir=seq_dir,
                            facts=item.facts,
                            windows=item.windows,
                            # Every line the model's runner writes refreshes the claim
                            # and reports position, and a timer keeps the claim fresh
                            # through a silent stretch. Without them a video longer
                            # than ``PREDICT_IDLE_SECONDS`` expires its own claim
                            # mid-run and a concurrent execution reads the directory
                            # as abandoned.
                            on_output=progress_activity(
                                ctx,
                                key,
                                "infer",
                                phase_activity(
                                    ctx, seq_dir, held, PREDICT_IDLE_SECONDS
                                ),
                            ),
                            cancel_check=ctx.cancel_token.is_cancelled,
                        )
                    )
                    # A runner that does not write a predictions file raises, and the
                    # run fails.
                    df = outcome.frame
                    pred_path = outcome.published_path or seq_dir / _PREDICTIONS_NAME
                    # Written here only when the caller did not publish it. An op that
                    # ran out of process wrote the table itself, atomically, at this
                    # same path; copying it back over itself would double the write
                    # for nothing. Checked before it is written: a holder whose claim
                    # was taken publishes nothing.
                    hold.require()
                    if outcome.published_path is None:
                        _ = write_parquet_atomic(df, pred_path)

                    if params.convert_to_tracks:
                        ctx.progress.on_phase("bridge", key)
                        # A table that cannot be published fails this entry on the
                        # attempt's run-log, and the next entry still runs.
                        failures = len(ctx.failed_keys)
                        _ = publish_or_record(
                            ctx,
                            key,
                            lambda: _bridge_df_to_tracks(
                                ds,
                                df,
                                item.group,
                                item.sequence,
                                tracks_variant=tracks_variant,
                                producer_run_id=run_id,
                                kind=kind,
                                seq_dir=seq_dir,
                                consumed_media=item.consumed_media,
                                model_pt=model.path,
                                timing=item.facts[0],
                                axis=item.axis,
                                frames_read=outcome.frames_read,
                                camera=params.camera,
                            ),
                            kind=kind,
                            hold=hold,
                        )
                        if len(ctx.failed_keys) > failures:
                            lost.add(key)

                    # Written after the bridge, not after the parquet. A directory
                    # whose output has not reached ``tracks/`` is not finished, and
                    # the sweeper reads this marker to decide what may be reclaimed
                    # -- so marking it complete a moment early is how an unbridged
                    # run gets deleted. An entry whose bridge failed gets none, and
                    # keeps its predictions.
                    if key not in lost:
                        hold.require()
                        write_phase_marker(
                            seq_dir,
                            PhaseMarker(
                                phase="infer",
                                run_id=run_id,
                                execution_id=ctx.execution_id,
                                completed_at=now_iso(),
                                source=str(ds.relative_to_root(item.video_paths[0])),
                                source_uid=item.source_uid,
                                recorded_output=str(ds.relative_to_root(pred_path))
                                if pred_path.exists()
                                else "",
                            ),
                        )
                        done += 1
            finally:
                # Released whatever happened, including a cancel, and only if this
                # process still holds it: a claim outliving its process is what makes
                # the next run read a dead directory as busy, and only its expiry
                # would ever free it.
                release_entry(seq_dir, ctx.execution_id)

            if hold.lost:
                # Another process holds the entry: it is that process's, and this
                # one published nothing for it.
                attempted.discard(key)
                lost.discard(key)
                ctx.entry_ended(i + 1, len(work), key, None, held_by=hold.holder)
                ctx.heartbeat(i + 1)
                continue

            ctx.entry_ended(
                i + 1,
                len(work),
                key,
                None,
                rowed=params.convert_to_tracks and key not in lost,
            )
            ctx.heartbeat(i + 1)

    finally:
        # Report attempted-minus-lost, the count that the tracker driver reports,
        # from a `finally` for the driver's reason. A run stopped partway has
        # still published the entries that it finished, and a count written after
        # the context closes is dropped.
        if params.convert_to_tracks:
            ctx.entries_written(len(attempted) - len(lost))

    # A run that loses every entry did not publish a table, and it is a failed
    # run instead of a finished one. When the model did not run for any lost
    # entry, because the rest were held by another execution, the refusal cannot
    # point at predictions.
    if attempted and lost == attempted:
        unreadable = unreadable_variant_refusal(
            ds, kind, params.media, run_id, lost=lost, unresolved=unresolved
        )
        if not unreadable and lost <= never_handed:
            unreadable = never_handed_refusal(kind, run_id, lost)
        message = unreadable or (
            f"[{kind}] every one of {len(attempted)} attempted entries failed to "
            f"publish: {', '.join(sorted(lost))}. The run run_id={run_id} did not "
            f"produce tracks. Its predictions are kept under {run_root}. The "
            f"per-entry errors are in this attempt's run-log."
        )
        raise AllEntriesFailed(message)
    print(f"[{kind}] completed run_id={run_id} ({done}/{len(work)}) -> {run_root}")
    return run_id


# --- Ops -----------------------------------------------------------------

# The model each op runs. Its identity and its run read the same declaration.
_POSE_MODEL: Final = ModelReference(
    field="model", kinds=("train-pose",), trained_fields=("imgsz",)
)
_POINTS_MODEL: Final = ModelReference(
    field="model", kinds=("train-points",), trained_fields=("imgsz",)
)
_LOCALIZER_MODEL: Final = ModelReference(field="model", kinds=("train-localizer",))


@register_op
class InferPoseOp(Op[PoseInferParams]):
    """Run a trained YOLO pose model over scoped videos, bridging into ``tracks/``."""

    kind = "infer-pose"
    category = "infer"
    domain = "tracking"
    # 0.2 because this op's output moved. It used to resize each frame at decode
    # time to fit ``imgsz`` and return coordinates in that smaller space, which
    # reached ``tracks/`` under a schema whose every spatial column is video
    # pixels. Frames are now fed at their native size, as the tracker's have
    # always been, so the numbers mean what the schema says they mean. The
    # version is a visible segment and not a hash term, so nothing is re-derived
    # -- but tables written under 0.1 hold the smaller coordinates and should be
    # re-run.
    # 0.3 because this op's output gained a column the schema always required:
    # tables written before it carry no `X`/`Y`, so nothing that reads a body
    # centre can use them and they should be re-run. The version is a visible
    # segment and not a hash term, so a variant directory now holds one table
    # shape rather than a mix of the two.
    # 0.4 because two columns changed meaning. `time` was a frame number on a
    # table from one clip and is now seconds, and under `start_frame` or
    # `frame_step` a row's `frame` is now the frame that the model read, not its
    # place among the frames read. New runs mint new identifiers, and tables
    # written before keep theirs.
    # 0.5 because `iou`, `max_det`, `agnostic_nms`, `augment` and precision are
    # now passed to the predictor rather than left to the installed release, and
    # the first three enter the identifier. The defaults are what the pinned
    # releases applied, so a run in a locked environment predicts what it did
    # under 0.4, and an upstream retune can no longer re-mean an identifier.
    version = "0.5"
    scope_takes = "any"
    scope_camera = "refuses"
    scope_dependent = False
    per_entry = True
    model_reference = _POSE_MODEL
    Params = PoseInferParams

    def plan_identity(
        self,
        ds: Dataset,
        params: PoseInferParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        """What this run and the tracks variant it bridges into are called."""
        return planned_infer_identity(
            ds, self.kind, self.version, params, _POSE_MODEL, params.imgsz
        )

    def run(
        self,
        ds: Dataset,
        params: PoseInferParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        from mosaic.tracking.common.ultralytics_env import (
            ULTRALYTICS_ENV,
            UltralyticsError,
        )
        from mosaic.tracking.external.runner.ultralytics_protocol import (
            InferPoseRequest,
            pose_columns,
        )
        from mosaic.tracking.common.ultralytics_env import probe_environment
        from mosaic.tracking.pose_training.ultralytics_infer import (
            require_pose_model,
            run_pose_inference_tool,
        )

        def prepare_model(model_path: str, imgsz: int) -> PreparedModel:
            probe = probe_environment(
                model_path,
                env=ULTRALYTICS_ENV,
                failure=UltralyticsError,
                cancel_check=ctx.cancel_token.is_cancelled,
            )
            require_pose_model(probe, model_path)
            n_keypoints = probe.n_keypoints

            def per_video(item: VideoInput) -> VideoPredictions:
                published = item.work_dir / _PREDICTIONS_NAME
                request = InferPoseRequest(
                    model_path=model_path,
                    sources=request_sources(item.video_paths, item.facts),
                    output_parquet=str(published),
                    annotated_dir=str(item.work_dir) if params.save_images else "",
                    columns=pose_columns(n_keypoints),
                    task="pose",
                    conf=params.conf_threshold,
                    iou=params.iou,
                    imgsz=imgsz,
                    max_det=params.max_det,
                    agnostic_nms=params.agnostic_nms,
                    device=params.device,
                    precision=params.precision,
                    start_frame=params.start_frame,
                    end_frame=params.end_frame,
                    frame_step=params.frame_step,
                    max_frames=params.max_frames,
                    batch_size=params.batch_size,
                    prefetch=True,
                    n_keypoints=n_keypoints,
                )
                outcome = run_pose_inference_tool(
                    request,
                    work_dir=item.work_dir,
                    idle_timeout=PREDICT_IDLE_SECONDS,
                    cancel_check=item.cancel_check,
                    on_output=item.on_output,
                )
                return VideoPredictions(
                    pd.read_parquet(outcome.predictions_path),
                    outcome.n_frames,
                    outcome.predictions_path,
                )

            return PreparedModel(
                per_video,
                observed={"ultralytics_version": probe.ultralytics_version},
            )

        return _run_inference_op(
            ds,
            params,
            ctx,
            scope=scope,
            kind=self.kind,
            version=self.version,
            declared=_POSE_MODEL,
            prepare_model=prepare_model,
            stated=params.imgsz,
        )


@register_op
class InferPointsOp(Op[PointInferParams]):
    """Run a trained POLO point model over scoped videos, bridging into ``tracks/``."""

    kind = "infer-points"
    category = "infer"
    domain = "tracking"
    # 0.2 for the reason `infer-pose` gives above: the coordinates moved.
    # 0.3 because this op's output gained a column the schema always required:
    # tables written before it carry no `X`/`Y`, so nothing that reads a body
    # centre can use them and they should be re-run. The version is a visible
    # segment and not a hash term, so a variant directory now holds one table
    # shape rather than a mix of the two.
    # 0.4 for the reason `infer-pose` gives above: `time` and `frame` changed.
    # 0.5 because `id` changed meaning. It was 0 on every row, which made every
    # detection one individual, and it now numbers the detections of each frame
    # from 0, as `infer-pose`'s does. The tables no longer carry `detection_id`.
    # New runs mint new identifiers, and tables written before carry `id` 0 and
    # should be re-run.
    # The same 0.5 covers `dor` and the checkpoint's radii, which now reach POLO's
    # suppression. Runs before it suppressed at POLO's own 0.3 whatever `dor`
    # their identifier records, and at a radius of one pixel for a checkpoint
    # whose training dataset config was not on the machine.
    # The same 0.5 covers the detection arguments, which are passed rather than
    # left to the installed release, for the reason `infer-pose` gives above,
    # without `iou`.
    version = "0.5"
    scope_takes = "any"
    scope_camera = "refuses"
    scope_dependent = False
    per_entry = True
    model_reference = _POINTS_MODEL
    Params = PointInferParams

    def plan_identity(
        self,
        ds: Dataset,
        params: PointInferParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        """What this run and the tracks variant it bridges into are called."""
        return planned_infer_identity(
            ds, self.kind, self.version, params, _POINTS_MODEL, params.imgsz
        )

    def run(
        self,
        ds: Dataset,
        params: PointInferParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        from mosaic.tracking.common.ultralytics_env import POLO_ENV, PoloError
        from mosaic.tracking.external.runner.ultralytics_protocol import (
            POINT_COLUMNS,
            InferPointsRequest,
        )
        from mosaic.tracking.common.ultralytics_env import probe_environment
        from mosaic.tracking.pose_training.ultralytics_infer import (
            require_points_model,
            run_point_inference_tool,
        )

        def prepare_model(model_path: str, imgsz: int) -> PreparedModel:
            probe = probe_environment(
                model_path,
                env=POLO_ENV,
                failure=PoloError,
                cancel_check=ctx.cancel_token.is_cancelled,
            )
            require_points_model(probe, model_path)

            def per_video(item: VideoInput) -> VideoPredictions:
                published = item.work_dir / _PREDICTIONS_NAME
                request = InferPointsRequest(
                    model_path=model_path,
                    sources=request_sources(item.video_paths, item.facts),
                    output_parquet=str(published),
                    annotated_dir=str(item.work_dir) if params.save_images else "",
                    columns=list(POINT_COLUMNS),
                    task="locate",
                    conf=params.conf_threshold,
                    imgsz=imgsz,
                    max_det=params.max_det,
                    agnostic_nms=params.agnostic_nms,
                    device=params.device,
                    precision=params.precision,
                    start_frame=params.start_frame,
                    end_frame=params.end_frame,
                    frame_step=params.frame_step,
                    max_frames=params.max_frames,
                    batch_size=params.batch_size,
                    prefetch=True,
                    dor=params.dor,
                    # The runner sends the radii the checkpoint was trained with.
                    radii=None,
                )
                outcome = run_point_inference_tool(
                    request,
                    work_dir=item.work_dir,
                    idle_timeout=PREDICT_IDLE_SECONDS,
                    cancel_check=item.cancel_check,
                    on_output=item.on_output,
                )
                return VideoPredictions(
                    pd.read_parquet(outcome.predictions_path),
                    outcome.n_frames,
                    outcome.predictions_path,
                )

            return PreparedModel(
                per_video,
                observed={"ultralytics_version": probe.ultralytics_version},
            )

        return _run_inference_op(
            ds,
            params,
            ctx,
            scope=scope,
            kind=self.kind,
            version=self.version,
            declared=_POINTS_MODEL,
            prepare_model=prepare_model,
            stated=params.imgsz,
        )


@register_op
class InferLocalizerOp(Op[LocalizerInferParams]):
    """Run a trained heatmap localizer over scoped videos, bridging into ``tracks/``."""

    kind = "infer-localizer"
    category = "infer"
    domain = "tracking"
    # Held at 0.1 through its siblings' coordinate move: the localizer is
    # mosaic's own PyTorch, it never resized at decode time, and its coordinates
    # were already in source pixels. 0.2 is the body-centre column, which it was
    # missing exactly as they were.
    # 0.3 for the reason `infer-pose` gives above: `time` and `frame` changed.
    # 0.4 for the reason `infer-points` gives above: `id` changed.
    version = "0.4"
    scope_takes = "any"
    scope_camera = "refuses"
    scope_dependent = False
    per_entry = True
    model_reference = _LOCALIZER_MODEL
    Params = LocalizerInferParams

    def plan_identity(
        self,
        ds: Dataset,
        params: LocalizerInferParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        """What this run and the tracks variant it bridges into are called."""
        return planned_infer_identity(
            ds, self.kind, self.version, params, _LOCALIZER_MODEL, params.imgsz
        )

    def run(
        self,
        ds: Dataset,
        params: LocalizerInferParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        from mosaic.tracking.pose_training.localizer_inference import (
            localizer_detections_to_dataframe,
            run_localizer_inference,
        )

        # The network reads each frame at its decoded size, and the image size
        # is not handed to it.
        def prepare_model(model_path: str, _imgsz: int) -> PreparedModel:
            def per_video(item: VideoInput) -> VideoPredictions:
                detections = run_localizer_inference(
                    model_path,
                    item.video_paths,
                    output_dir=item.work_dir if params.save_images else None,
                    num_classes=params.num_classes,
                    initial_channels=params.initial_channels,
                    thresholds=params.thresholds,
                    start_frame=params.start_frame,
                    end_frame=params.end_frame,
                    frame_step=params.frame_step,
                    max_frames=params.max_frames,
                    device=params.device,
                    save_images=params.save_images,
                    facts=item.facts,
                    windows=item.windows,
                )
                # No published path: this one ran here, so the scaffold writes it.
                # One element per frame read, detections or none.
                return VideoPredictions(
                    localizer_detections_to_dataframe(detections), len(detections)
                )

            # Mosaic's own network, in this process: no tool release to record.
            return PreparedModel(per_video, observed={})

        return _run_inference_op(
            ds,
            params,
            ctx,
            scope=scope,
            kind=self.kind,
            version=self.version,
            declared=_LOCALIZER_MODEL,
            # Reads a store natively, through mosaic's own reader.
            prepare_model=prepare_model,
            stated=params.imgsz,
        )


def _frames_read_of_table(
    _ds: Dataset, _table: Path, source: Path | None
) -> int | None:
    """Return how many frames the runner read for a table, from its response.

    *source* is the entry's prediction directory, where the runner of
    ``infer-pose`` and ``infer-points`` wrote its predictions and its response.
    The localizer runs in this process and writes no response.
    """
    from mosaic.tracking.external.runner.ultralytics_protocol import InferResponse
    from mosaic.tracking.pose_training.ultralytics_infer import INFER_RESPONSE_NAME

    if source is None:
        return None
    return reported_frames_read(source / INFER_RESPONSE_NAME, InferResponse)


register_frames_read_reader(InferPoseOp.kind, _frames_read_of_table)
register_frames_read_reader(InferPointsOp.kind, _frames_read_of_table)
