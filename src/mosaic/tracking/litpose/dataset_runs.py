"""Dataset-level Lightning Pose runs: content-addressed, tracked, tracks-integrated.

``run_litpose(ds, ...)`` is the first-class entry point that turns the standalone
Lightning Pose CLI wrapper (:mod:`mosaic.tracking.litpose.run`) into a
Job-Contract stage, mirroring :func:`mosaic.tracking.sleap.run_sleap`:

* it resolves input videos through ``Dataset.resolve_media_scope``, routing each
  entry by its transcode verdict (an analysis-required entry tracks its
  constant-rate analysis derivative, not the defective original, and an entry
  that requires one and has none fails alone);
* resolves the trained Lightning Pose model directory to a content digest -- what
  *names* the weights + config, never the path they sit at -- and computes a
  content-addressed ``run_id`` over the resolved settings, writing run-addressed
  artifacts under ``<litpose_root>/<run_id>/<group>__<seq>/``;
* records the attempt in its JSONL run-log (``kind="litpose"``), reports coarse
  progress, and is cancellable (the subprocess runs in a killable process group);
* bridges the DeepLabCut-style predictions CSV into standardized
  ``tracks/<variant>/<group>__<seq>.parquet`` via the registered ``deeplabcut``
  converter.

Lightning Pose is single-animal, per-frame: each video yields one ``id=0`` track
and the op carries no tracker knobs. There is one expensive, gated phase --
``track`` (``predict_on_video_file`` inference, producing the CSV). Its completion
marker lets a killed run resume without re-running inference; a killed run leaves
no marker, so its partial CSV is discarded and cleared on the next attempt.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.index_csv import IndexCSV
from mosaic.core.pipeline.job import CancelToken, JobContext
from mosaic.core.pipeline.media_input import media_identity_terms
from mosaic.core.pipeline.markers import (
    clear_phase_marker,
)
from mosaic.core.pipeline.dataset_indexes import register_reconcilable_index
from mosaic.core.pipeline.entry_claim import claim, phase_activity
from mosaic.core.pipeline.op_identity import op_run_id
from mosaic.core.pipeline.placement import EntryAxis
from mosaic.core.pipeline.tracks_axis import register_frames_read_reader
from mosaic.core.pipeline.tracks_index import RecordedRow, media_composition_for
from mosaic.core.pipeline.types.data_config import COLUMNS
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
    entry_output,
    record_phase,
    refuse_contradicted_republish,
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
from mosaic.tracking.common.tool_input import DecodeProbe, resolve_tool_input
from mosaic.tracking.litpose.params import LITPOSE_MODEL, LitposeParams
from mosaic.tracking.litpose.version import LITPOSE_KIND, LITPOSE_VERSION
from mosaic.tracking.model_refs import (
    model_kind_for,
    observed_model_source,
    resolve_model_set,
)

from .run import LITPOSE_ENV, run_litpose_predict

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline._utils import ResolvedScope
    from mosaic.core.pipeline.progress import ProgressCallback


# --- Lightning Pose run index --------------------------------------------


def litpose_run_root(ds: Dataset, run_id: str) -> Path:
    """Where one litpose run keeps its per-entry working directories."""
    return tracker_run_root(ds, LITPOSE_KIND, run_id)


def litpose_index_path(ds: Dataset) -> Path:
    """Where the litpose run index lives."""
    return tracker_index_path(ds, LITPOSE_KIND)


@dataclass(frozen=True, slots=True)
class LitposeIndexRow(TrackerRunRowBase):
    """Typed row for the litpose run index CSV.

    ``video_abs_path`` and ``csv_path`` are the tool-specific path columns; see
    :class:`TrackerRunRowBase` for how they are stored and where they must be
    declared.
    """

    model_id: str = ""
    model_type: str = ""
    csv_path: str = ""


_ = register_tracker_family(LitposeIndexRow, per_entry=True)


def litpose_index(path: Path) -> IndexCSV[LitposeIndexRow]:
    """The litpose run index, one row per (run, entry)."""
    return tracker_index(path, LitposeIndexRow)


# --- Settings -------------------------------------------------------------


def litpose_run_id(settings: Mapping[str, object]) -> str:
    """Mint a tracker run identifier from the resolved Lightning Pose settings."""
    return op_run_id(LITPOSE_KIND, LITPOSE_VERSION, dict(settings))


def litpose_settings(params: LitposeParams, *, model_id: str) -> dict[str, object]:
    """Build the settings that define a Lightning Pose result -- the ``run_id`` payload.

    The model is carried as its content digest (``model_id``), never a path.
    Lightning Pose is pose-only, so there are no tracker knobs; the Hydra
    ``litpose_overrides`` are identity because they change the produced keypoints.
    ``media`` enters the payload only when it names a variant.

    Args:
        params: The run's parameters.
            :class:`~mosaic.tracking.litpose.params.LitposeParams` describes
            every field. The execution knobs are excluded from identity and
            stay out of the payload.
        model_id: The model's identity -- a training ``run_id`` or a content
            digest, never a path. The caller resolves it, because a bare model
            path is a mutable key: swapping the checkpoint in place would let two
            different runs share one identifier.
    """
    overrides = params.litpose_overrides
    return {
        "model": model_id,
        "litpose_overrides": dict(overrides) if overrides else None,
        **media_identity_terms(params),
    }


# --- Per-entry reuse ------------------------------------------------------


# Unlike SLEAP/TREx, Lightning Pose is a new integration with no pre-marker run
# directories to adopt, and its single output cannot distinguish a complete CSV
# from a partial one a killed predict left behind. So there is deliberately no
# "adopt a marker-less directory" step: a run is reusable only on the strength of
# a completion marker its own predict wrote.


# --- predictions-CSV -> standardized tracks bridge ------------------------


def bridge_csv_to_tracks(
    ds: Dataset,
    group: str,
    sequence: str,
    csv_path: Path,
    *,
    tracks_variant: str,
    producer_run_id: str,
    consumed_media: Sequence[Path],
    model_files: Sequence[Path],
    measured_fps: float | None,
    fallback_fps: float | None,
    overwrite: bool,
    axis: EntryAxis,
    recorded_row: RecordedRow | None,
    camera: str,
) -> BridgeCounts | None:
    """Bridge a Lightning Pose CSV into ``tracks/<variant>/<group>__<seq>.parquet``.

    Reuses the registered ``deeplabcut`` converter -- Lightning Pose exports the
    same ``(scorer, bodypart, coord)`` layout -- with the authoritative (group,
    sequence) known from the media index, so no name is guessed from a filename.
    *consumed_media* are the media files that the table derives from, and *axis*
    places the table on the entry's axes. *recorded_row* decides whether
    a published table is reused
    (:func:`~mosaic.tracking.common.bridge.reusable_tracks_table`). *camera* is the
    camera that the run's params name, or ``""``, which the row records. Returns
    ``None`` when the conversion failed and did not publish a table.
    """
    from mosaic.core.track_converter import EntryHints, get_track_converter
    from mosaic.core.track_library.deeplabcut import DlcParams

    out_path = tracks_table_path(ds, tracks_variant, make_entry_key(group, sequence))
    if out_path.exists() and not overwrite:
        # Reuse only what reads. An unreadable table -- torn by a kill before the
        # writes here became atomic, or by an external tool -- falls through and is
        # republished, rather than being adopted as a valid empty result.
        reusable = reusable_tracks_table(out_path, recorded_row=recorded_row, axis=axis)
        if reusable is not None:
            return reusable

    converter = get_track_converter("deeplabcut")
    # Propagates to `publish_or_record` -- see the note in the sleap bridge.
    df = converter.convert(
        csv_path,
        DlcParams(fallback_fps=fallback_fps),
        EntryHints(group=group, sequence=sequence, fps=measured_fps),
    )

    return publish_tracks_table(
        ds,
        df,
        kind=LITPOSE_KIND,
        group=group,
        sequence=sequence,
        tracks_variant=tracks_variant,
        producer_run_id=producer_run_id,
        source=csv_path.parent,
        consumed=[csv_path, *consumed_media, *model_files],
        axis=axis,
        frames_read=_frames_predicted(df),
        carries_tracklets=True,
        camera=camera,
    )


def _frames_predicted(table: pd.DataFrame) -> int | None:
    """Return how many frames Lightning Pose read to make *table*, or ``None``.

    Lightning Pose predicts every frame it reads, animal in view or not, so the
    distinct frames of its table are the frames it read. A frame mapped from a
    media variant is still one frame. ``None`` for a table without frames.
    """
    if COLUMNS.frame_col not in table.columns or table.empty:
        return None
    return int(table[COLUMNS.frame_col].nunique())


def _frames_read_of_table(
    _ds: Dataset, table: Path, _source: Path | None
) -> int | None:
    """Return how many frames Lightning Pose read for a published *table*.

    Its frames are one per frame read (:func:`_frames_predicted`). ``None`` when
    the table cannot be read.
    """
    try:
        frames = pd.read_parquet(table, columns=[COLUMNS.frame_col])
    except (OSError, ValueError, KeyError):
        return None
    return _frames_predicted(frames)


# --- Public entry point ---------------------------------------------------


def run_litpose(
    ds: Dataset,
    params: LitposeParams,
    scope: "ResolvedScope | None" = None,
    *,
    overwrite: bool = False,
    republish: bool = False,
    litpose_conda_env: str | None = None,
    litpose_bin: Path | str | None = None,
    # Job Contract
    execution_id: str | None = None,
    owner: str = "",
    track: bool = True,
    progress_callback: ProgressCallback | None = None,
    cancel_token: CancelToken | None = None,
    # When set, run inside this already-open JobContext instead of opening one --
    # the ``mosaic run --kind litpose`` path (``LitposeOp``) hands its ctx here so
    # Lightning Pose rides the standard runner without double-wrapping the Job
    # Contract.
    ctx: JobContext | None = None,
) -> str:
    """Run Lightning Pose inference over scoped videos as a tracked job.

    *params* states what to run, *scope* which entries to run it over, and
    *overwrite* whether a finished entry is redone;
    :class:`~mosaic.tracking.litpose.params.LitposeParams` describes every field.
    The Job-Contract knobs beside it (``execution_id`` / ``owner`` / ``track`` /
    ``progress_callback`` / ``cancel_token``) open the run's context, and *ctx*
    runs inside one that is already open instead.

    *republish* runs no Lightning Pose at all. It rebuilds each entry's tracks
    table from the predictions CSV that an earlier run under the same *params*
    left in its working directory, which is how a converter fix reaches data
    already tracked. It needs no Lightning Pose environment and no video, and an
    entry with no finished prediction to publish from is recorded as failed,
    never predicted. The tracks variant is unchanged, so the table is replaced in
    place, and no row is written.

    ``litpose_conda_env`` and ``litpose_bin`` are the top two rungs of the
    location ladder, for a caller holding more than one Lightning Pose
    environment; below them the entry point is found through
    ``MOSAIC_LITPOSE_CONDA_ENV`` / ``MOSAIC_LITPOSE_BIN`` and then ``$PATH``.
    They name a machine rather than a result, so they reach no identifier and the
    op does not carry them: a queued job would ship a path that means something
    else on the host that runs it.

    Returns the content-addressed ``run_id``.

    Raises:
        ValueError: If *republish* is combined with *overwrite*, which deletes
            the CSV a republish reads, or with ``convert_to_tracks=False``, which
            asks for no table.
    """
    refuse_contradicted_republish(
        "Lightning Pose",
        republish=republish,
        overwrite=overwrite,
        convert_to_tracks=params.convert_to_tracks,
    )
    # Resolve the model *before* the settings that name it, because what the
    # settings carry is the weights' identity, not the path that pointed at them.
    # An unresolvable reference aborts here, before any run root or tracks variant
    # is recorded.
    #
    # Resolved under the *training* kind the declaration accepts, not this
    # tracker's. A reference may be a path or a registered training ``run_id``,
    # and a run_id resolves against ``models/<kind>/index.csv``, the index the
    # row was written into, which ``train-litpose`` owns. No op writes a
    # ``models/litpose/`` index, so under ``LITPOSE_KIND`` only a path would
    # resolve and a model trained here could not be named by its run id. The
    # artifact shape is unaffected: ``MODEL_KINDS`` declares ``train-litpose`` as
    # Lightning Pose's own spec for this.
    refs = [str(params.model_path)]
    resolved_model = resolve_model_set(
        ds, refs, model_kind_for(LITPOSE_KIND, LITPOSE_MODEL, refs)
    )

    settings = litpose_settings(params, model_id=resolved_model.model_id)
    scope_entries = scope.op_entries if scope is not None else None
    # Before the mint, so a run refused for its media records no variant.
    work_items = resolve_work_items(
        ds,
        scope_entries,
        kind=LITPOSE_KIND,
        media=params.media,
        camera=params.camera,
        scoped=scope_entries is not None,
    )
    minted = mint_tracker_run(
        ds,
        kind=LITPOSE_KIND,
        version=LITPOSE_VERSION,
        settings=settings,
        # Provenance, never identity: the model digest (already the identity term)
        # and the model type, recorded so a variant is explicable from disk.
        observed={
            "model_id": resolved_model.model_id,
            "model_type": resolved_model.model_type,
            **observed_model_source(resolved_model),
        },
        republish=republish,
    )
    if not (work_items.items or work_items.failures):
        print(
            f"[run_litpose] No media entries match the given scope"
            f"{work_items.unheld_camera}.",
            file=sys.stderr,
        )
        return minted.run_id
    # One probe for the run, in the environment that the run places Lightning Pose
    # in. A codec outside the declaration that decodes is tested once per run.
    decode_probe = DecodeProbe(
        LITPOSE_ENV.placed(conda_env=litpose_conda_env, bin_path=litpose_bin)
    )

    def predict_one(job: EntryJob) -> LitposeIndexRow | None:
        """One entry: the gated inference phase, then the bridge."""
        item, work_dir, seq_ctx = job.item, job.work_dir, job.ctx
        csv_path = work_dir / f"{item.key}.predictions.csv"

        # Lightning Pose deliberately does not adopt a marker-less directory.
        # Its single output cannot distinguish a complete CSV from a partial one
        # a killed predict left behind, so a run is reusable only on the strength
        # of a marker its own predict wrote.
        #
        # A republish asks for the same marker and CSV and refuses without them,
        # so the miss below -- which clears the CSV and predicts -- is never
        # reached by one.
        try:
            reusable = entry_output(
                job.ds,
                work_dir,
                "track",
                params_hash=minted.params_hash,
                item=item,
                run_id=minted.run_id,
                tool="Lightning Pose",
                republish=republish,
            )
        except NothingToRepublishError as refusal:
            record_entry_failure(
                job.ctx, item.key, refusal, kind=LITPOSE_KIND, republish=True
            )
            return None
        if reusable is None:
            track_claim = claim(work_dir, job.hold.marker, "track", params.idle_timeout)
            clear_phase_marker(work_dir, "track")
            clear_outputs(work_dir, LITPOSE_KIND, "track")
            seq_ctx.progress.on_phase("track", item.key)
            # Lightning Pose opens the path itself, so an imgstore recording
            # resolves to the plain video export-store wrote for it. Resolved
            # here rather than before the reuse gate: an entry already predicted
            # needs no export, and demanding one would fail a re-run over
            # finished work.
            predict_result = run_litpose_predict(
                resolve_tool_input(
                    job.ds,
                    item,
                    kind=LITPOSE_KIND,
                    decode_probe=decode_probe,
                    cancel_check=seq_ctx.cancel_token.is_cancelled,
                ),
                csv_path,
                model_dir=resolved_model.path,
                precision=params.precision,
                overrides=params.litpose_overrides,
                idle_timeout=params.idle_timeout,
                max_runtime=params.max_runtime,
                litpose_conda_env=litpose_conda_env,
                litpose_bin=litpose_bin,
                cancel_check=seq_ctx.cancel_token.is_cancelled,
                on_activity=phase_activity(
                    seq_ctx, work_dir, track_claim, params.idle_timeout
                ),
            )
            csv_out = predict_result.csv_path
            track_marker = record_phase(
                job.ds,
                work_dir,
                "track",
                ctx=seq_ctx,
                run_id=minted.run_id,
                params_hash=minted.params_hash,
                item=item,
                output=csv_out,
            )
            recomputed = True
        else:
            track_marker, csv_out = reusable
            recomputed = False

        def bridge() -> BridgeCounts | None:
            """Publish the entry's table, over the one that stands when a rebuild is due."""
            return bridge_csv_to_tracks(
                job.ds,
                item.group,
                item.sequence,
                csv_out,
                tracks_variant=minted.tracks_variant,
                producer_run_id=minted.run_id,
                consumed_media=item.consumed_media,
                model_files=list(resolved_model.significant_files),
                measured_fps=item.measured_fps,
                fallback_fps=job.ds.meta_float("fps_default"),
                # A recomputed entry must replace its parquet: the bridge
                # otherwise declines to overwrite, and the table would keep the
                # results of the run just invalidated. A republish exists to
                # replace it.
                overwrite=job.overwrite or recomputed or republish,
                axis=item.entry_axis(windowed=bool(params.frame_window)),
                recorded_row=job.recorded_row,
                camera=params.camera,
            )

        if republish:
            # The prediction that the row records stands, and so does its row.
            _ = publish_or_record(
                job.ctx,
                item.key,
                bridge,
                kind=LITPOSE_KIND,
                republish=True,
                hold=job.hold,
            )
            return None

        row = LitposeIndexRow(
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
            # From the marker, so the row names what produced the data rather
            # than what the scope resolves to now. The two can only differ when
            # the marker does not know.
            video_abs_path=(
                track_marker.source
                if track_marker.source
                else job.ds.relative_to_root(item.video_path)
            ),
            params_hash=minted.params_hash,
            model_id=resolved_model.model_id,
            model_type=resolved_model.model_type,
            n_ids=1,
            csv_path=job.ds.relative_to_root(csv_out),
            media=item.media,
            camera=params.camera,
        )

        if not params.convert_to_tracks:
            return row
        bridged = publish_or_record(
            job.ctx, item.key, bridge, kind=LITPOSE_KIND, hold=job.hold
        )
        return row if bridged is None else dataclasses.replace(row, n_ids=bridged.n_ids)

    return run_tracker(
        ds,
        kind=LITPOSE_KIND,
        target="litpose-predict",
        minted=minted,
        work_items=work_items,
        index=litpose_index(litpose_index_path(ds)),
        run_entry=predict_one,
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


def list_litpose_runs(ds: Dataset) -> pd.DataFrame:
    """List litpose runs tracked in the litpose index."""
    return list_tracker_runs(ds, LITPOSE_KIND, LitposeIndexRow)


# The reconciler opens this root's index through the registry, so
# ``core`` never imports ``tracking`` to reach a row class.
register_reconcilable_index(LITPOSE_KIND, litpose_index)
register_frames_read_reader(LITPOSE_KIND, _frames_read_of_table)
