"""Running Ultralytics tracking across a dataset's scoped media.

The dataset-level half of the integration: resolve the model to a content
identity, probe the Ultralytics environment, mint a run, and drive one gated
``track`` phase per entry through the shared runner, bridging each entry's raw
predictions into ``tracks/<variant>/``.

One expensive gated phase, like Lightning Pose, and like every other tracker the
tool runs in an environment of its own. Mosaic's runner program reads the entry's
files there, in order on one frame axis, so each entry resolves through
:func:`entry_runner_sources` and needs neither a join nor a store export. Every
identifier, marker, reuse decision and index write is the shared machinery,
unchanged.

**What precedes minting, and what does not.** Resolving the model reads its bytes
for a digest, resolving the image size ``"auto"`` reads the model's training
record, and the probe loads its weights where they will run; all three come before
the mint, because a variant naming weights that cannot be loaded -- or a backend
this environment does not know -- describes a run that never happened.
The cost is one probe for a run whose scope matches nothing. Tracking itself is
per entry and after the scope, so such a run spawns nothing else.
"""

from __future__ import annotations

import dataclasses
import functools
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import pandas as pd

from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.dataset_indexes import register_reconcilable_index
from mosaic.core.pipeline.entry_claim import claim, phase_activity
from mosaic.core.pipeline.index_csv import IndexCSV, index_records
from mosaic.core.pipeline.job import Cancelled, CancelToken, JobContext, cancel_check
from mosaic.core.pipeline.markers import clear_phase_marker
from mosaic.core.pipeline.media_input import media_identity_terms
from mosaic.core.pipeline.op_identity import op_run_id
from mosaic.core.pipeline.placement import EntryAxis
from mosaic.core.pipeline.tracks_axis import register_frames_read_reader
from mosaic.core.pipeline.tracks_index import RecordedRow, media_composition_for
from mosaic.core.pipeline.subprocess_util import ProcessCancelled
from mosaic.core.scope import Scope
from mosaic.core.track_library.ultralytics_tracks import RAW_TRACK_ID, raw_columns
from mosaic.tracking.common.bridge import (
    BridgeCounts,
    publish_or_record,
    publish_tracks_table,
    record_entry_failure,
    reusable_tracks_table,
    tracks_table_path,
)
from mosaic.tracking.common.driver import EntryJob, run_tracker
from mosaic.tracking.common.entry import (
    NothingToRepublishError,
    clear_outputs,
    record_phase,
    refuse_contradicted_republish,
    republishable_output,
    reusable_output,
)
from mosaic.tracking.common.index import (
    TrackerRunRowBase,
    list_tracker_runs,
    register_tracker_family,
    tracker_index,
    tracker_index_path,
)
from mosaic.tracking.common.mint import mint_tracker_run, tracker_run_root
from mosaic.tracking.common.scope import resolve_work_items
from mosaic.tracking.common.tool_input import entry_runner_sources
from mosaic.tracking.common.ultralytics_env import (
    progress_activity,
    reported_frames_read,
    reported_track_ids,
    request_sources,
)
from mosaic.tracking.external.runner.ultralytics_protocol import (
    ProbeResponse,
    TrackRequest,
    TrackResponse,
)
from mosaic.tracking.image_size import resolve_image_size
from mosaic.tracking.model_refs import (
    model_kind_for,
    observed_model_source,
    resolve_model,
)
from mosaic.tracking.ultralytics_track.params import (
    ULTRALYTICS_MODEL,
    UltralyticsParams,
)
from mosaic.tracking.ultralytics_track.tracker_defaults import (
    TrackerSetting,
    resolve_tracker_config,
)
from mosaic.tracking.ultralytics_track.version import (
    ULTRALYTICS_KIND,
    ULTRALYTICS_VERSION,
)

from .run import (
    TRACK_RESPONSE_NAME,
    UnsupportedTaskError,
    effective_tracker_table,
    probe_ultralytics,
    require_supported_task,
    require_ultralytics,
    run_ultralytics_tool,
    write_tracker_yaml,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline._utils import ResolvedScope
    from mosaic.core.pipeline.progress import ProgressCallback

__all__ = [
    "UltralyticsIndexRow",
    "bridge_predictions_to_tracks",
    "list_ultralytics_runs",
    "run_ultralytics",
    "ultralytics_index",
    "ultralytics_index_path",
    "ultralytics_run_id",
    "ultralytics_run_root",
    "ultralytics_settings",
]

PREDICTIONS_SUFFIX = ".predictions.parquet"
TRACKER_CONFIG_NAME = "tracker.yaml"


# --- the run index ---------------------------------------------------------


def ultralytics_run_root(ds: Dataset, run_id: str) -> Path:
    return tracker_run_root(ds, ULTRALYTICS_KIND, run_id)


def ultralytics_index_path(ds: Dataset) -> Path:
    return tracker_index_path(ds, ULTRALYTICS_KIND)


@dataclass(frozen=True, slots=True)
class UltralyticsIndexRow(TrackerRunRowBase):
    """One tracked entry.

    ``model_task`` is the declared task rather than anything read off the
    weights, so a reuse run -- which never loads a model -- fills it correctly.
    ``n_frames`` is how many frames the runner read, from its result on a run
    that tracks and from the response it left beside the predictions on reuse.
    A reuse whose response is gone keeps what the row already records, and ``0``
    means not known. ``n_ids`` is the runner's count on a run that tracks. On
    reuse it is the response's count, else the distinct ``track_id`` values of the
    predictions, else what the row already records, so a reuse run does not
    overwrite a good row with zeros. ``n_keypoints`` is the keypoint count of the
    probed model on every run.
    """

    model_id: str = ""
    model_task: str = ""
    tracker: str = ""
    n_frames: int = 0
    n_keypoints: int = 0
    predictions_path: str = ""


_ = register_tracker_family(UltralyticsIndexRow, per_entry=True)


def ultralytics_index(path: Path) -> IndexCSV[UltralyticsIndexRow]:
    return tracker_index(path, UltralyticsIndexRow)


# --- identity --------------------------------------------------------------


def ultralytics_run_id(settings: Mapping[str, object]) -> str:
    return op_run_id(ULTRALYTICS_KIND, ULTRALYTICS_VERSION, dict(settings))


def ultralytics_settings(
    params: UltralyticsParams,
    *,
    model_id: str,
    imgsz: int,
    tracker_config: Mapping[str, TrackerSetting],
) -> dict[str, object]:
    """Everything that determines what this run produces, and nothing else.

    Scope-free: no dataset, no video, no entry, no output location -- and no
    device, precision or batch size, which change how a run happens rather than
    what it produces. So one value names one variant across every sequence the
    run covered. ``media`` enters the payload only when it names a variant, which
    is a run identifier rather than a video.

    Args:
        params: The run's parameters.
            :class:`~mosaic.tracking.ultralytics_track.params.UltralyticsParams`
            describes every field. The execution knobs are excluded from
            identity and stay out of the payload.
        model_id: The weights' identity -- a training ``run_id`` or a content
            digest, never a path. The caller resolves it, because a bare
            weights path is a mutable key: swapping ``best.pt`` in place would
            let two different runs share one identifier.
        imgsz: The image size the run tracks at, in pixels: the number in
            ``params.imgsz``, or under ``"auto"`` the size in the model's
            training record, and
            :data:`~mosaic.tracking.image_size.DEFAULT_IMAGE_SIZE` without one
            (:func:`~mosaic.tracking.image_size.resolve_image_size`). The
            caller resolves it, because the size ``"auto"`` is read from the
            training record.
        tracker_config: The fully resolved backend table.
            ``resolve_tracker_config`` expands the chosen backend's
            configuration into it, so a caller who restates a default and one
            who passes nothing mint the same identifier.

    Returns:
        The ``run_id`` payload. The tracker is named twice on purpose: by
        backend, which is what a reader wants, and as the resolved table, which
        is what ran.
    """
    return {
        "model": model_id,
        "task": params.task,
        "tracker": params.tracker,
        "tracker_config": dict(tracker_config),
        "conf": params.conf,
        "iou": params.iou,
        "imgsz": imgsz,
        "max_det": params.max_det,
        # Sorted and de-duplicated here rather than on the field: the identity
        # payload must not depend on the order a user typed a filter in, while
        # `run_params.json` should keep what they wrote.
        "classes": (
            sorted(set(params.classes)) if params.classes is not None else None
        ),
        "agnostic_nms": params.agnostic_nms,
        "start_frame": params.start_frame,
        "end_frame": params.end_frame,
        "frame_step": params.frame_step,
        **media_identity_terms(params),
    }


# --- the bridge ------------------------------------------------------------


def bridge_predictions_to_tracks(
    ds: Dataset,
    group: str,
    sequence: str,
    predictions_path: Path,
    *,
    tracks_variant: str,
    producer_run_id: str,
    consumed_media: Sequence[Path],
    model_files: Sequence[Path],
    measured_fps: float | None,
    fallback_fps: float | None,
    overwrite: bool,
    axis: EntryAxis,
    frames_read: int | None,
    recorded_row: RecordedRow | None,
    camera: str,
) -> BridgeCounts | None:
    """Convert one entry's raw predictions into its standardized table.

    *consumed_media* are the media files that the table derives from, and *axis*
    places the table on the entry's axes. *camera* is the camera that the run's
    params name, or ``""``, which the row records. *frames_read* is how many frames the
    runner reported reading, or ``None`` when it did not run in this attempt.
    *recorded_row* decides whether a published table is reused
    (:func:`~mosaic.tracking.common.bridge.reusable_tracks_table`).
    """
    from mosaic.core.track_converter import EntryHints, get_track_converter
    from mosaic.core.track_library.ultralytics_tracks import UltralyticsTracksParams

    out_path = tracks_table_path(ds, tracks_variant, make_entry_key(group, sequence))
    if out_path.exists() and not overwrite:
        # Reuse only what reads. An unreadable table -- torn by a kill before the
        # writes here became atomic, or by an external tool -- falls through and is
        # republished, rather than being adopted as a valid empty result.
        reusable = reusable_tracks_table(out_path, recorded_row=recorded_row, axis=axis)
        if reusable is not None:
            return reusable

    converter = get_track_converter("ultralytics_tracks")
    # A table one entry cannot convert must not end a batch whose other entries
    # converted fine -- but it must not vanish either. The exception now
    # propagates to `publish_or_record`, which keeps the batch going *and*
    # records the entry as failed on the attempt. Tracking failures still
    # propagate past that and end the run.
    df = converter.convert(
        predictions_path,
        UltralyticsTracksParams(fallback_fps=fallback_fps),
        EntryHints(group=group, sequence=sequence, fps=measured_fps),
    )

    return publish_tracks_table(
        ds,
        df,
        kind=ULTRALYTICS_KIND,
        group=group,
        sequence=sequence,
        tracks_variant=tracks_variant,
        producer_run_id=producer_run_id,
        source=predictions_path.parent,
        consumed=[predictions_path, *consumed_media, *model_files],
        axis=axis,
        frames_read=frames_read,
        carries_tracklets=True,
        camera=camera,
    )


def _context_token(ctx: JobContext | None) -> CancelToken | None:
    """The cancel token an already-open job carries, if a run was handed one.

    The op path passes its ``ctx`` and no token; a library caller passes a token
    and no ``ctx``. Reading both is what lets work done before ``run_tracker``
    opens -- the probe -- be cancellable on either.
    """
    return ctx.cancel_token if ctx is not None else None


def _probe_environment(
    model_path: Path,
    params: UltralyticsParams,
    *,
    cancel: CancelToken | None,
    conda_env: str | None,
    bin_path: Path | str | None,
) -> ProbeResponse:
    """Probe the Ultralytics environment for *model_path*, and refuse what cannot run.

    A cancel raised while the weights load is answered by killing the probe, the
    same way it is answered during tracking. The translation is local because
    this call happens before ``run_tracker`` opens, so a caller outside an op is
    told ``Cancelled`` whether the cancel comes during the probe or during
    tracking.

    Raises:
        Cancelled: The run was cancelled while the weights loaded.
        UnsupportedTaskError: The weights are a model of another task than the
            run declares. The declared task is part of the run identifier, so it
            has to match what the weights are.
    """
    try:
        probe = probe_ultralytics(
            model_path,
            tracker=params.tracker,
            idle_timeout=params.idle_timeout,
            max_runtime=params.max_runtime,
            conda_env=conda_env,
            bin_path=bin_path,
            cancel_check=cancel_check(cancel),
        )
    except ProcessCancelled as exc:
        raise Cancelled() from exc
    require_ultralytics(probe, params.tracker, str(model_path))
    weights_task = require_supported_task(probe.model_task)
    if weights_task != params.task:
        raise UnsupportedTaskError(
            f"{model_path} is a {weights_task!r} model but the run "
            f"declares task={params.task!r}. The declared task is part of the run "
            "identifier, so it has to match what the weights actually are."
        )
    return probe


@dataclass(frozen=True, slots=True)
class _TrackingTool:
    """What a run that tracks takes from its probe, fixed for the run.

    ``tracker_yaml`` is written once beside ``run_params.json``: the configuration
    is run-wide, and Ultralytics reads it exactly once, on the first tracking
    call. ``columns`` is the raw-parquet column contract, which mosaic owns --
    the converter that reads the table is mosaic's -- so the runner is told the
    columns rather than deriving them. It is one list for the run, because the
    keypoint count belongs to the model.
    """

    n_keypoints: int
    tracker_yaml: Path
    columns: Sequence[str]


# --- the run ---------------------------------------------------------------


def run_ultralytics(
    ds: Dataset,
    params: UltralyticsParams,
    scope: "ResolvedScope | None" = None,
    *,
    overwrite: bool = False,
    republish: bool = False,
    ultralytics_conda_env: str | None = None,
    ultralytics_bin: Path | str | None = None,
    # Job Contract
    execution_id: str | None = None,
    owner: str = "",
    track: bool = True,
    progress_callback: ProgressCallback | None = None,
    cancel_token: CancelToken | None = None,
    # When set, run inside this already-open JobContext instead of opening one --
    # the ``mosaic run --kind ultralytics`` path (``UltralyticsOp``) hands its ctx
    # here so the tracker rides the standard tracking-op runner without
    # double-wrapping the Job Contract. The standalone path leaves it None;
    # execution_id/owner/track/callbacks then open one.
    ctx: JobContext | None = None,
) -> str:
    """Track every scoped sequence with *params*, and return the run id.

    *params* states what to run, *scope* which entries to run it over, and
    *overwrite* whether a finished entry is redone;
    :class:`~mosaic.tracking.ultralytics_track.params.UltralyticsParams`
    describes every field. The Job-Contract knobs beside it (``execution_id`` /
    ``owner`` / ``track`` / ``progress_callback`` / ``cancel_token``) open the
    run's context, and *ctx* runs inside one that is already open instead.

    *republish* starts no tracking at all. It rebuilds each entry's tracks table
    from the predictions that an earlier run under the same *params* left in its
    working directory, which is how a converter fix reaches data already tracked.
    It needs no Ultralytics environment and no video: the environment is not
    probed, the weights are not loaded, and the variant keeps the
    ``ultralytics_version`` it recorded when it was tracked. An entry with no
    finished tracking to publish from is recorded as failed, never tracked. The
    tracks variant is unchanged, so the table is replaced in place, and no row is
    written.

    An ``imgsz`` of ``"auto"`` is the size in the model's training record, or
    :data:`~mosaic.tracking.image_size.DEFAULT_IMAGE_SIZE` without one
    (:func:`~mosaic.tracking.image_size.resolve_image_size`), resolved after the
    model and before the probe. A republish resolves it the same way, so it
    names the run that tracked at that size.

    ``idle_timeout`` bounds silence and sizes the in-flight claim on each entry's
    working directory: the runner prints a progress line per decoded batch, so a
    process that has printed nothing for that long is hung and is killed. **It
    must still exceed a cold model load**, which is the one silent stretch a
    healthy run contains -- the runner announces itself as soon as Ultralytics is
    imported, and loads the weights between that line and the first batch.
    ``max_runtime`` is the absolute ceiling. Cancellation kills the process
    group, so its latency is a poll interval rather than a video.

    ``ultralytics_conda_env`` and ``ultralytics_bin`` are the top two rungs of
    the location ladder, for a caller holding more than one Ultralytics
    environment. They name a machine rather than a result, so they reach no
    identifier and the op deliberately does not carry them: a queued job would
    ship a path that means something else on the host that runs it.

    Raises:
        ValueError: If *republish* is combined with *overwrite*, which deletes
            the predictions a republish reads, or with ``convert_to_tracks=False``,
            which asks for no table.
    """
    refuse_contradicted_republish(
        "Ultralytics",
        republish=republish,
        overwrite=overwrite,
        convert_to_tracks=params.convert_to_tracks,
    )
    tracker_config = resolve_tracker_config(params.tracker, params.tracker_overrides)
    task = params.task
    start_frame, end_frame = params.start_frame, params.end_frame
    frame_step, idle_timeout = params.frame_step, params.idle_timeout
    max_runtime = params.max_runtime

    # Content, never a path. A run id of a kind this tracker does not run is
    # refused here, before the probe loads its weights to find the same thing.
    model_kind = model_kind_for(
        ULTRALYTICS_KIND, ULTRALYTICS_MODEL, [params.model_path]
    )
    resolved_model = resolve_model(ds, params.model_path, model_kind)
    # After the model, so a model that is missing raises its own error.
    imgsz = resolve_image_size(ds, params.model_path, model_kind, params.imgsz)

    # Once per run, before anything is minted: what the environment holds, what
    # the backend ships, what the weights declare and how many keypoints they
    # carry. Every refusal below is decided from what it reported, rather than
    # from an import mosaic must not make. A republish tracks nothing and asks
    # none of it.
    probe: ProbeResponse | None = None
    if not republish:
        probe = _probe_environment(
            resolved_model.path,
            params,
            cancel=cancel_token if cancel_token is not None else _context_token(ctx),
            conda_env=ultralytics_conda_env,
            bin_path=ultralytics_bin,
        )

    settings = ultralytics_settings(
        params,
        model_id=resolved_model.model_id,
        imgsz=imgsz,
        tracker_config=tracker_config,
    )
    scope_entries = scope.op_entries if scope is not None else None
    # Before the mint, so a run refused for its media records no variant.
    work_items = resolve_work_items(
        ds,
        scope_entries,
        kind=ULTRALYTICS_KIND,
        media=params.media,
        camera=params.camera,
        scoped=scope_entries is not None,
    )
    minted = mint_tracker_run(
        ds,
        kind=ULTRALYTICS_KIND,
        version=ULTRALYTICS_VERSION,
        settings=settings,
        observed={
            "model_id": resolved_model.model_id,
            "task": task,
            "tracker": params.tracker,
            # Which Ultralytics ran is a property of the machine, so it is
            # recorded beside the variant as provenance and enters no digest. A
            # republish saw none, and the variant keeps the release it recorded.
            **(
                {"ultralytics_version": probe.ultralytics_version}
                if probe is not None
                else {}
            ),
            **observed_model_source(resolved_model),
        },
        republish=republish,
    )
    if not (work_items.items or work_items.failures):
        print(
            "[run_ultralytics] No media entries match the given scope"
            f"{work_items.unheld_camera}.",
            file=sys.stderr,
        )
        return minted.run_id

    # Only a run that probed tracks, and only that run needs what the probe gave.
    tool = (
        None
        if probe is None
        else _TrackingTool(
            n_keypoints=probe.n_keypoints,
            tracker_yaml=write_tracker_yaml(
                minted.run_root / TRACKER_CONFIG_NAME,
                effective_tracker_table(probe.installed_tracker_table, tracker_config),
            ),
            columns=list(raw_columns(probe.n_keypoints)),
        )
    )

    def bridge_entry(
        job: EntryJob, out_path: Path, frames_read: int | None, *, rebuild: bool
    ) -> BridgeCounts | None:
        """Publish *job*'s table from *out_path*, over the one that stands when *rebuild*."""
        return bridge_predictions_to_tracks(
            job.ds,
            job.item.group,
            job.item.sequence,
            out_path,
            tracks_variant=minted.tracks_variant,
            producer_run_id=minted.run_id,
            consumed_media=job.item.consumed_media,
            model_files=list(resolved_model.significant_files),
            measured_fps=job.item.measured_fps,
            fallback_fps=job.ds.meta_float("fps_default"),
            overwrite=rebuild,
            axis=job.item.entry_axis(windowed=bool(params.frame_window)),
            frames_read=frames_read,
            recorded_row=job.recorded_row,
            camera=params.camera,
        )

    def republish_one(job: EntryJob) -> UltralyticsIndexRow | None:
        """One entry: its table again from the predictions its tracking left."""
        item, work_dir = job.item, job.work_dir
        try:
            _, out_path = republishable_output(
                job.ds,
                work_dir,
                "track",
                params_hash=minted.params_hash,
                item=item,
                run_id=minted.run_id,
                tool="Ultralytics",
            )
        except NothingToRepublishError as refusal:
            record_entry_failure(
                job.ctx, item.key, refusal, kind=ULTRALYTICS_KIND, republish=True
            )
            return None
        # Only the runner knows how many frames it read, and its response is
        # beside the predictions, as it is for a reuse.
        frames_read = _frames_read_of_table(job.ds, out_path, work_dir)
        _ = publish_or_record(
            job.ctx,
            item.key,
            lambda: bridge_entry(job, out_path, frames_read, rebuild=True),
            kind=ULTRALYTICS_KIND,
            republish=True,
            hold=job.hold,
        )
        return None

    def track_one(job: EntryJob, tool: _TrackingTool) -> UltralyticsIndexRow | None:
        item, work_dir, seq_ctx = job.item, job.work_dir, job.ctx
        predictions_path = work_dir / f"{item.key}{PREDICTIONS_SUFFIX}"

        reusable = reusable_output(
            job.ds,
            work_dir,
            "track",
            params_hash=minted.params_hash,
            item=item,
        )
        if reusable is None:
            phase_claim = claim(work_dir, job.hold.marker, "track", idle_timeout)
            clear_phase_marker(work_dir, "track")
            clear_outputs(work_dir, ULTRALYTICS_KIND, "track")
            seq_ctx.progress.on_phase("track", item.key)
            # The runner reads the entry's files itself: its clips, or a store's
            # chunks. Resolved here rather than before the reuse gate, because
            # resolving probes a store's chunks, which an entry already tracked
            # does not need. The facts travel gated, because the gate is mosaic's
            # alone and the runner cannot call it.
            sources = entry_runner_sources(
                job.ds,
                item.group,
                item.sequence,
                item.video_paths,
                item.source_facts,
                windows=item.video_windows,
                kind=ULTRALYTICS_KIND,
                variant=item.variant,
            )
            result = run_ultralytics_tool(
                TrackRequest(
                    model_path=str(resolved_model.path),
                    sources=request_sources(
                        [source.path for source in sources],
                        [source.facts for source in sources],
                    ),
                    output_parquet=str(predictions_path),
                    tracker_yaml=str(tool.tracker_yaml),
                    # Ultralytics computes its own run directory eagerly even
                    # with nothing saved, so it is pinned at the run root rather
                    # than left to walk the shared `runs/` tree.
                    project_dir=str(minted.run_root),
                    columns=list(tool.columns),
                    n_keypoints=tool.n_keypoints,
                    task=task,
                    conf=params.conf,
                    iou=params.iou,
                    imgsz=imgsz,
                    max_det=params.max_det,
                    classes=params.classes,
                    agnostic_nms=params.agnostic_nms,
                    device=params.device,
                    precision=params.precision,
                    start_frame=start_frame,
                    end_frame=end_frame,
                    frame_step=frame_step,
                    batch_size=params.batch_size,
                    prefetch=params.prefetch,
                ),
                work_dir=work_dir,
                idle_timeout=idle_timeout,
                max_runtime=max_runtime,
                conda_env=ultralytics_conda_env,
                bin_path=ultralytics_bin,
                cancel_check=seq_ctx.cancel_token.is_cancelled,
                on_output=progress_activity(
                    seq_ctx,
                    item.key,
                    "track",
                    phase_activity(seq_ctx, work_dir, phase_claim, idle_timeout),
                ),
            )
            marker = record_phase(
                job.ds,
                work_dir,
                "track",
                ctx=seq_ctx,
                run_id=minted.run_id,
                params_hash=minted.params_hash,
                item=item,
                output=result.predictions_path,
            )
            out_path = result.predictions_path
            n_ids = result.n_ids
            frames_read: int | None = result.n_frames
            n_frames = result.n_frames
            recomputed = True
        else:
            marker, out_path = reusable
            # The phase that knew the identities did not run: read them from
            # its response, the predictions or the prior row.
            n_ids = _reused_track_ids(
                job.ds, out_path, work_dir, minted.run_id, item.group, item.sequence
            )
            # Only the runner knows how many frames it read, and its response is
            # beside the predictions until the phase runs again. The predictions
            # hold the frames with a detection, which is not that count.
            frames_read = _frames_read_of_table(job.ds, out_path, work_dir)
            n_frames = (
                frames_read
                if frames_read is not None
                else _recorded_n_frames(
                    job.ds, minted.run_id, item.group, item.sequence
                )
            )
            recomputed = False

        row = UltralyticsIndexRow(
            run_id=minted.run_id,
            group=item.group,
            sequence=item.sequence,
            # What this entry's media was when the run read it. The
            # tracker identity carries no media term, so without this a
            # re-transcode leaves the run reading as current over
            # different pixels.
            consumed_media_composition=media_composition_for(
                job.ds, item.group, item.sequence
            ),
            abs_path=Path(job.ds.relative_to_root(work_dir)),
            video_abs_path=(
                marker.source
                if marker.source
                else job.ds.relative_to_root(item.video_path)
            ),
            params_hash=minted.params_hash,
            model_id=resolved_model.model_id,
            model_task=task,
            tracker=params.tracker,
            n_ids=n_ids,
            n_frames=n_frames,
            n_keypoints=tool.n_keypoints,
            predictions_path=job.ds.relative_to_root(out_path),
            media=item.media,
            camera=params.camera,
        )

        if not params.convert_to_tracks:
            return row
        bridged = publish_or_record(
            job.ctx,
            item.key,
            lambda: bridge_entry(
                job, out_path, frames_read, rebuild=job.overwrite or recomputed
            ),
            kind=ULTRALYTICS_KIND,
            hold=job.hold,
        )
        return row if bridged is None else dataclasses.replace(row, n_ids=bridged.n_ids)

    # No probe, no tool: that is a republish, which runs the entry that rebuilds.
    run_entry: Callable[[EntryJob], UltralyticsIndexRow | None] = (
        republish_one if tool is None else functools.partial(track_one, tool=tool)
    )
    return run_tracker(
        ds,
        kind=ULTRALYTICS_KIND,
        target="ultralytics-track",
        minted=minted,
        work_items=work_items,
        index=ultralytics_index(ultralytics_index_path(ds)),
        run_entry=run_entry,
        overwrite=overwrite,
        republish=republish,
        execution_id=execution_id,
        owner=owner,
        track=track,
        convert_to_tracks=params.convert_to_tracks,
        progress_callback=progress_callback,
        cancel_token=cancel_token,
        ctx=ctx,
    )


def list_ultralytics_runs(ds: Dataset) -> pd.DataFrame:
    """Every recorded Ultralytics tracking run, as a dataframe."""
    return list_tracker_runs(ds, ULTRALYTICS_KIND, UltralyticsIndexRow)


def _recorded_count(
    ds: Dataset,
    run_id: str,
    group: str,
    sequence: str,
    column: Literal["n_frames", "n_ids"],
) -> int | None:
    """Return the *column* count that *run_id*'s row for the entry records, or ``None``.

    A reuse keeps this count when the runner's response is gone. The run that
    tracked recorded it, and the reuse reads no file that can replace it.
    """
    path = ultralytics_index_path(ds)
    if not path.exists():
        return None
    try:
        rows = ultralytics_index(path).read(
            run_id=run_id, scope=Scope(entries=[(group, sequence)])
        )
    except FileNotFoundError:
        return None
    recorded = index_records(rows)
    if not recorded:
        return None
    try:
        return int(float(recorded[-1][column]))
    except ValueError:
        return None


def _recorded_n_frames(ds: Dataset, run_id: str, group: str, sequence: str) -> int:
    """Return the frames read that *run_id*'s row for the entry records, or ``0``."""
    return _recorded_count(ds, run_id, group, sequence, "n_frames") or 0


def _distinct_track_ids_of(predictions: Path) -> int | None:
    """Return how many distinct ``track_id`` values a predictions table holds.

    ``None`` when the table does not read. A table that reads and holds no rows
    holds no identities, which is a result.
    """
    try:
        column = pd.read_parquet(predictions, columns=[RAW_TRACK_ID])[RAW_TRACK_ID]
    except (OSError, ValueError, KeyError):
        return None
    return int(column.nunique())


def _reused_track_ids(
    ds: Dataset,
    predictions: Path,
    work_dir: Path,
    run_id: str,
    group: str,
    sequence: str,
) -> int:
    """Return the track identities of an entry whose tracking phase is reused.

    What the runner reported beside the predictions, else the distinct
    ``track_id`` values of the predictions, else what the run's row for the entry
    already records, which is ``0`` for an entry the index never saw.
    """
    reported = reported_track_ids(work_dir / TRACK_RESPONSE_NAME)
    if reported is not None:
        return reported
    counted = _distinct_track_ids_of(predictions)
    if counted is not None:
        return counted
    return _recorded_count(ds, run_id, group, sequence, "n_ids") or 0


def _frames_read_of_table(
    _ds: Dataset, _table: Path, source: Path | None
) -> int | None:
    """Return how many frames the runner read for a table, from its response.

    *source* is the entry's working directory, where the runner wrote its
    predictions and its response.
    """
    if source is None:
        return None
    return reported_frames_read(source / TRACK_RESPONSE_NAME, TrackResponse)


register_reconcilable_index(ULTRALYTICS_KIND, ultralytics_index)
register_frames_read_reader(ULTRALYTICS_KIND, _frames_read_of_table)
