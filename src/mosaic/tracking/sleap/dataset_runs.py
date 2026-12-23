"""Dataset-level SLEAP runs: content-addressed, tracked, tracks-integrated.

``run_sleap(ds, ...)`` is the first-class entry point that turns the standalone
SLEAP CLI wrappers (:mod:`mosaic.tracking.sleap.run`) into a Job-Contract stage,
mirroring :func:`mosaic.tracking.trex.run_trex`:

* it resolves input videos through ``Dataset.resolve_media_scope``, routing each
  entry by its transcode verdict (an analysis-required entry tracks its
  constant-rate analysis derivative, not the defective original, and an entry
  that requires one and has none fails alone);
* resolves the trained SLEAP model directory(ies) to a content digest -- what
  *names* the weights, never the path they sit at -- and computes a
  content-addressed ``run_id`` over the resolved settings, writing run-addressed
  artifacts under ``<sleap_root>/<run_id>/<group>__<seq>/``;
* records the attempt in its JSONL run-log (``kind="sleap"``), reports coarse
  progress, and is cancellable (the subprocess runs in a killable process group);
* bridges the analysis-HDF5 export into standardized
  ``tracks/<variant>/<group>__<seq>.parquet`` via the registered
  ``sleap_analysis_h5`` converter.

There is one expensive, gated phase -- ``track`` (``sleap-nn predict`` inference
+ identity tracking, producing a ``.slp``). Its completion marker lets a killed
run resume without re-running inference. The cheap, deterministic analysis
export (sleap-io's, producing the ``.h5`` the converter reads) is not
marker-gated: it is re-run only when its output is missing or the inference was
recomputed.

A model list whose last model is an embedding model makes an embedding run. Its
``track`` phase tracks by appearance and saves each detection's vector in the
``.slp``. After the export, the vectors are read
back into ``<entry_key>.embeddings.npz``, which is ensured like the export, and
the bridge publishes them as an appearance table beside the tracks table.

An entry in which sleap-nn finds nothing to embed is an empty entry. Its
``track`` phase records ``<entry_key>.no-detections.json`` in place of a
``.slp``, nothing is exported or read back, and an empty tracks table and an
empty appearance table are published. sleap-nn prints nothing while it predicts
or embeds, so each entry waits for silence in proportion to its frames
(:func:`_entry_idle_budget`).
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import pandas as pd

from mosaic.core.helpers import make_entry_key, text_cell
from mosaic.core.pipeline._utils import atomic_write, new_execution_id
from mosaic.core.pipeline.appearance import read_appearance
from mosaic.core.pipeline.index_csv import IndexCSV
from mosaic.core.pipeline.job import CancelToken, JobContext
from mosaic.core.pipeline.media_input import media_identity_terms
from mosaic.core.pipeline.markers import (
    clear_phase_marker,
)
from mosaic.core.pipeline.dataset_indexes import register_reconcilable_index
from mosaic.core.pipeline.entry_claim import claim, phase_activity
from mosaic.core.pipeline.op_identity import op_run_id, parse_op_run_id
from mosaic.core.pipeline.placement import EntryAxis
from mosaic.core.pipeline.tracks_index import RecordedRow, media_composition_for
from mosaic.core.track_library.sleap import (
    AppearanceReadback,
    appearance_rows,
    empty_sleap_tracks,
    read_analysis_track_names,
    read_appearance_readback,
)
from mosaic.tracking.common.bridge import (
    BridgeCounts,
    publish_or_record,
    publish_tracks_table,
    record_entry_failure,
    reusable_tracks_table,
    tracks_table_path,
)
from mosaic.tracking.common.cuda_devices import CUDA_VISIBLE_DEVICES
from mosaic.tracking.common.driver import EntryJob, run_tracker
from mosaic.tracking.common.entry import (
    AdoptEvidence,
    NothingToRepublishError,
    adopt_completed_directory,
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
from mosaic.tracking.model_refs import (
    SLEAP_EMBEDDING_HEAD,
    embedding_dim,
    ModelReferenceRefusedError,
    holds_model_weights,
    model_kind_for,
    observed_model_source,
    resolve_model_set,
)
from mosaic.tracking.sleap.engines import (
    EngineTerms,
    SleapEngine,
    engine_terms,
    ensure_engine,
)
from mosaic.tracking.sleap.exports import (
    read_export_sidecar,
    require_export_frame_size,
    require_export_settings,
    require_export_stride_alignment,
)
from mosaic.tracking.sleap.params import (
    SLEAP_MODEL,
    SleapParams,
    runtime_model_kind,
    runtimes_of_kind,
)
from mosaic.tracking.sleap import probe as sleap_probe
from mosaic.tracking.sleap.heads import CENTROID_HEAD, INSTANCE_HEADS, head_named
from mosaic.tracking.sleap.idle_budget import IdleBudget, entry_idle_budget
from mosaic.tracking.sleap.version import (
    EXPORT_SLEAP_KIND,
    SLEAP_KIND,
    SLEAP_NN_EMBEDDING_MIN,
    SLEAP_VERSION,
    TRAIN_SLEAP_KIND,
    require_sleap_nn_at_least,
)

from .run import (
    SLEAP_ENV,
    SleapNoDetections,
    SleapPrecision,
    SleapRuntime,
    SleapTrackerArgs,
    read_back_embeddings,
    run_sleap_analysis_export,
    run_sleap_predict,
    sleap_tensorrt_placement,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline._utils import ResolvedScope
    from mosaic.core.pipeline.progress import ProgressCallback


# --- SLEAP run index ------------------------------------------------------


def sleap_run_root(ds: Dataset, run_id: str) -> Path:
    """Where one sleap run keeps its per-entry working directories."""
    return tracker_run_root(ds, SLEAP_KIND, run_id)


def sleap_index_path(ds: Dataset) -> Path:
    """Where the sleap run index lives."""
    return tracker_index_path(ds, SLEAP_KIND)


@dataclass(frozen=True, slots=True)
class SleapIndexRow(TrackerRunRowBase):
    """Typed row for the sleap run index CSV.

    ``slp_path`` and ``analysis_h5_path`` are the tool-specific path columns; see
    :class:`TrackerRunRowBase` for how they are stored and where they must be
    declared. Both are blank for an entry without a detection, which has
    neither file.

    ``n_vectors_unmatched`` is the count of appearance vectors dropped because
    their detection has no tracks row
    (:attr:`~mosaic.tracking.common.bridge.BridgeCounts.n_vectors_unmatched`).
    It is a string so that it reads blank where nothing was measured: a row
    written before the column and a run without an embedding model. A reused
    tracks table is not measured again, and its row keeps the recorded count.

    ``engine_key``, ``tensorrt_version`` and ``gpu_name`` name the TensorRT
    engine a ``tensorrt`` run used and the card it ran on, and are blank for
    every other run. They are provenance and enter no identifier: two builds of
    one engine key can differ, and the row says which engine produced the entry.
    """

    model_id: str = ""
    model_type: str = ""
    slp_path: str = ""
    analysis_h5_path: str = ""
    n_vectors_unmatched: str = ""
    engine_key: str = ""
    tensorrt_version: str = ""
    gpu_name: str = ""


_ = register_tracker_family(SleapIndexRow, per_entry=True)


def sleap_index(path: Path) -> IndexCSV[SleapIndexRow]:
    """The sleap run index, one row per (run, entry)."""
    return tracker_index(path, SleapIndexRow)


_RECORDED_CELLS: Final = (
    "n_vectors_unmatched",
    "engine_key",
    "tensorrt_version",
    "gpu_name",
)
"""The cells of a row that a reused entry keeps as they were recorded.

None of them is measured when an entry is reused. The unmatched count belongs to
the table that was bridged, and the engine columns to the engine and the card
that predicted, which a later run on another card did not use."""


def _recorded_cells(ds: Dataset, run_id: str) -> dict[tuple[str, str], dict[str, str]]:
    """Return :data:`_RECORDED_CELLS` of *run_id*'s row of each entry."""
    path = sleap_index_path(ds)
    if not path.exists():
        return {}
    index = sleap_index(path).read()
    return {
        (text_cell(row.get("group")), text_cell(row.get("sequence"))): {
            name: text_cell(row.get(name)) for name in _RECORDED_CELLS
        }
        for _, row in index[index["run_id"] == run_id].iterrows()
    }


def _entry_cells(
    recorded: Mapping[str, str],
    *,
    recomputed: bool,
    engine: SleapEngine | None,
    probe: sleap_probe.SleapProbeResponse,
) -> dict[str, str]:
    """The cells of an entry's row that the run does not measure itself.

    The unmatched count and, for a reused entry, the engine columns stand as
    recorded. An entry predicted by this run names this run's engine, the
    TensorRT version and the card, and a run without an engine leaves them blank.
    """
    cells = {name: recorded.get(name, "") for name in _RECORDED_CELLS}
    if recomputed:
        cells.update(
            engine_key=engine.key if engine is not None else "",
            tensorrt_version=probe.tensorrt_version if engine is not None else "",
            gpu_name=probe.cuda_device if engine is not None else "",
        )
    return cells


# --- Settings -------------------------------------------------------------


def sleap_run_id(settings: Mapping[str, object]) -> str:
    """Mint a tracker run identifier from the resolved SLEAP settings."""
    return op_run_id(SLEAP_KIND, SLEAP_VERSION, dict(settings))


def sleap_settings(params: SleapParams, *, model_id: str) -> dict[str, object]:
    """Build the settings that define a SLEAP tracking result -- the ``run_id`` payload.

    The model is carried as its content digest (``model_id``), never a path. When
    tracking is off, the tracker knobs are dropped from identity so retuning them
    cannot bust a cache they never fed. ``media`` enters the payload only when it
    names a variant.

    Args:
        params: The run's parameters.
            :class:`~mosaic.tracking.sleap.params.SleapParams` describes every
            field. The execution knobs are excluded from identity and stay out
            of the payload.
        model_id: The weights' identity -- a training ``run_id`` or a content
            digest, never a path. The caller resolves it, because a bare weights
            path is a mutable key: swapping the checkpoint in place would let two
            different runs share one identifier.
    """
    tracking = params.tracking
    return {
        "model": model_id,
        "tracking": tracking,
        "use_flow": params.use_flow if tracking else None,
        "candidates_method": params.candidates_method if tracking else None,
        "features": params.features if tracking else None,
        "scoring_method": params.scoring_method if tracking else None,
        "track_matching_method": params.track_matching_method if tracking else None,
        "tracking_window_size": params.tracking_window_size if tracking else None,
        "max_tracks": params.max_tracks if tracking else None,
        "max_instances": params.max_instances,
        "peak_threshold": params.peak_threshold,
        "input_scale": params.input_scale,
        "runtime": params.runtime,
        "precision": params.precision,
        "analysis_range": (
            list(params.analysis_range) if params.analysis_range else None
        ),
        "sleap_extra_settings": params.sleap_extra_settings,
        **media_identity_terms(params),
    }


# --- Per-entry reuse ------------------------------------------------------


# --- analysis-HDF5 -> standardized tracks bridge --------------------------


def bridge_analysis_h5_to_tracks(
    ds: Dataset,
    group: str,
    sequence: str,
    h5_path: Path,
    *,
    tracks_variant: str,
    producer_run_id: str,
    consumed_media: Sequence[Path],
    model_checkpoints: Sequence[Path],
    measured_fps: float | None,
    fallback_fps: float | None,
    overwrite: bool,
    axis: EntryAxis,
    recorded_row: RecordedRow | None,
    carries_tracklets: bool,
    camera: str,
    readback: Path | None = None,
) -> BridgeCounts:
    """Bridge a SLEAP analysis HDF5 into ``tracks/<variant>/<group>__<seq>.parquet``.

    Uses the registered ``sleap_analysis_h5`` converter with the authoritative
    (group, sequence) known from the media index, so no name is guessed from a
    filename. *consumed_media* are the media files that the table derives from,
    and *axis* places the table on the entry's axes. *readback* is the
    ``.npz`` of an embedding run's tracked instances, whose vectors are
    published as the entry's appearance table (:func:`_appearance_for`). An
    existing table is reused as :func:`_reusable_table` decides, against
    *recorded_row*, and otherwise both tables are republished.
    *carries_tracklets* is whether the run tracked, and *camera* the camera that
    the run's params name or ``""``, which the row records.

    Returns:
        The counts of the published or reused table.

    Raises:
        ValueError: A tracks row has no appearance vector in *readback*.
        AppearanceTableError: The appearance table breaks the appearance
            contract against the placed tracks table. Nothing is written.
    """
    from mosaic.core.track_converter import EntryHints, get_track_converter
    from mosaic.core.track_library.sleap import SleapConvertParams

    reusable = _reusable_table(
        ds,
        tracks_variant,
        group,
        sequence,
        overwrite=overwrite,
        axis=axis,
        recorded_row=recorded_row,
        with_appearance=readback is not None,
    )
    if reusable is not None:
        return reusable

    converter = get_track_converter("sleap_analysis_h5")
    # A conversion failure propagates to `publish_or_record`, which records it on
    # the attempt as a failed entry. Caught and printed here, it was discarded by
    # the caller and the run reported success having published nothing.
    df = converter.convert(
        h5_path,
        SleapConvertParams(fallback_fps=fallback_fps),
        EntryHints(group=group, sequence=sequence, fps=measured_fps),
    )
    appearance: pd.DataFrame | None = None
    unmatched: int | None = None
    if readback is not None:
        appearance, unmatched = _appearance_for(
            df, readback, h5_path, group=group, sequence=sequence
        )

    counts = publish_tracks_table(
        ds,
        df,
        kind=SLEAP_KIND,
        group=group,
        sequence=sequence,
        tracks_variant=tracks_variant,
        producer_run_id=producer_run_id,
        source=h5_path.parent,
        consumed=[h5_path, *consumed_media, *model_checkpoints],
        axis=axis,
        # Unknown. The analysis export's frame axis runs to the video's length
        # when sleap-io can measure the video, and otherwise to the last frame
        # with an instance, and the file does not say which.
        frames_read=None,
        carries_tracklets=carries_tracklets,
        camera=camera,
        appearance=appearance,
    )
    return dataclasses.replace(counts, n_vectors_unmatched=unmatched)


def _bridge_no_detections(
    ds: Dataset,
    group: str,
    sequence: str,
    marker: Path,
    *,
    tracks_variant: str,
    producer_run_id: str,
    consumed_media: Sequence[Path],
    model_checkpoints: Sequence[Path],
    overwrite: bool,
    axis: EntryAxis,
    recorded_row: RecordedRow | None,
    carries_tracklets: bool,
    camera: str,
    dim: int,
) -> BridgeCounts:
    """Publish the empty tracks and appearance tables of an entry without a detection.

    *marker* is the entry's ``<entry_key>.no-detections.json``, and *dim* the
    vector length of the run's embedding model. The existing tables are reused
    as :func:`bridge_analysis_h5_to_tracks` reuses them.

    Returns:
        The counts of the published or reused table.
    """
    reusable = _reusable_table(
        ds,
        tracks_variant,
        group,
        sequence,
        overwrite=overwrite,
        axis=axis,
        recorded_row=recorded_row,
        with_appearance=True,
    )
    if reusable is not None:
        return reusable
    appearance = appearance_rows(
        AppearanceReadback.empty(dim), (), group=group, sequence=sequence
    ).drop(columns="has_vector")
    counts = publish_tracks_table(
        ds,
        empty_sleap_tracks(),
        kind=SLEAP_KIND,
        group=group,
        sequence=sequence,
        tracks_variant=tracks_variant,
        producer_run_id=producer_run_id,
        source=marker.parent,
        consumed=[marker, *consumed_media, *model_checkpoints],
        axis=axis,
        frames_read=None,
        carries_tracklets=carries_tracklets,
        camera=camera,
        appearance=appearance,
    )
    return dataclasses.replace(counts, n_vectors_unmatched=0)


def _reusable_table(
    ds: Dataset,
    variant: str,
    group: str,
    sequence: str,
    *,
    overwrite: bool,
    axis: EntryAxis,
    recorded_row: RecordedRow | None,
    with_appearance: bool,
) -> BridgeCounts | None:
    """Return the counts of the entry's published table when a re-run may keep it.

    A table is kept when *overwrite* is false, the variant's tracks index holds
    a row for the entry, the table reads and was numbered from the first frame
    that *axis* places the entry at
    (:func:`~mosaic.tracking.common.bridge.reusable_tracks_table`), and, when
    *with_appearance* is set, its row records an appearance table that reads.
    """
    out_path = tracks_table_path(ds, variant, make_entry_key(group, sequence))
    if overwrite or not out_path.exists():
        return None
    # Reuse only what reads. A table torn by a kill during a non-atomic write,
    # or by an external tool, is republished instead of adopted as an empty
    # result.
    reusable = reusable_tracks_table(out_path, recorded_row=recorded_row, axis=axis)
    if reusable is None:
        return None
    if with_appearance and not _appearance_reads(ds, variant, group, sequence):
        return None
    return reusable


def _appearance_reads(ds: Dataset, variant: str, group: str, sequence: str) -> bool:
    """Return whether the tracks row of the entry records an appearance table that reads."""
    try:
        return read_appearance(ds, variant, (group, sequence)) is not None
    except (OSError, ValueError):
        return False


def _appearance_for(
    tracks: pd.DataFrame,
    readback: Path,
    h5_path: Path,
    *,
    group: str,
    sequence: str,
) -> tuple[pd.DataFrame, int]:
    """Join the vectors of *readback* to the converted *tracks* of one entry.

    The vectors are keyed by the analysis HDF5's slots. The converter drops a
    slot whose keypoints are all NaN, and the vector of such a slot is dropped
    here and counted.

    Args:
        tracks: The converted tracks table, before placement.
        readback: The ``.npz`` of the entry's tracked instances.
        h5_path: The analysis HDF5 that *tracks* was converted from.
        group: The entry's group.
        sequence: The entry's sequence.

    Returns:
        The appearance table, one row per row of *tracks*, and the number of
        vectors dropped because their slot has no tracks row.

    Raises:
        ValueError: A row of *tracks* has no vector. The message gives the
            count.
    """
    rows = appearance_rows(
        read_appearance_readback(readback),
        read_analysis_track_names(h5_path),
        group=group,
        sequence=sequence,
    )
    keys = ["frame", "id"]
    tracked = pd.MultiIndex.from_frame(tracks[keys].astype("int64"))
    matched = pd.MultiIndex.from_frame(rows[keys]).isin(tracked)
    has_vector = rows["has_vector"].to_numpy(dtype=bool)
    unmatched = int((~matched & has_vector).sum())
    if unmatched:
        print(
            f"[run_sleap] {group}/{sequence}: dropped {unmatched} appearance "
            "vectors of detections without keypoints, which have no tracks row.",
            file=sys.stderr,
        )
    kept = rows.iloc[np.flatnonzero(matched & has_vector)].drop(columns="has_vector")
    missing = len(tracks) - len(kept)
    if missing:
        msg = (
            f"{missing} tracks rows of {group}/{sequence} have no appearance "
            f"vector in {readback}, and every row of an embedding run needs one."
        )
        raise ValueError(msg)
    return kept.reset_index(drop=True), unmatched


# --- Model checks ---------------------------------------------------------


_EMBEDDING_TRACKER: Final = SleapTrackerArgs(
    features="embeddings",
    scoring_method="cosine_sim",
    candidates_method="local_queues",
)
"""The tracker settings of an embedding run, the configuration that appearance
tracking was validated with. Its matching method, window and cap come from the
params."""

_EMBEDDING_TRACKER_FIELDS: Final = ("features", "scoring_method", "candidates_method")
"""The fields of :data:`_EMBEDDING_TRACKER` that the params must state."""

_IDENTITY_CLASS_HEADS: Final = frozenset(
    {"multi_class_bottomup", "multi_class_topdown"}
)
"""The model types that predict an identity class for each detection."""

_EMBEDDING_DETECTION_HEADS: Final = frozenset(
    {("single_instance",), ("bottomup",), ("centroid", "centered_instance")}
)
"""The model types, in run order, that an embedding model may follow."""


def sleap_nn_command() -> str:
    """Name the sleap-nn command a run runs, as its attempt records it.

    Provenance, never identity. Every inference, pose or embedding, runs
    ``sleap-nn predict``.
    """
    return "sleap-nn predict"


def _runtime_names(kind: str) -> str:
    """The runtimes that run the models of *kind*, spelled as a param value."""
    return " or ".join(f"runtime={runtime!r}" for runtime in runtimes_of_kind(kind))


def sleap_model_kind(ds: Dataset, params: SleapParams) -> str:
    """The op kind that *params*' model references resolve under, or refuse them.

    The runtime gives a path its kind (:func:`~mosaic.tracking.sleap.params.runtime_model_kind`),
    and a run id names its own. Everything that cannot run is refused here, before
    the references resolve: a run of the kind another runtime runs, references
    of both kinds, a directory that holds the files of the other kind, and more
    than one reference under an exported runtime.

    Args:
        ds: The dataset, which maps a path that another machine recorded.
        params: The run's parameters.

    Returns:
        ``train-sleap`` for a checkpoint run and ``export-sleap`` for an
        exported one.

    Raises:
        ModelReferenceRefusedError: A reference is a run of a kind that ``sleap``
            does not run, or of the wrong kind for the runtime, or the
            references name both kinds.
        ValueError: An exported runtime names more than one reference, or a path
            holds the files of the other kind.
    """
    refs = [str(ref) for ref in params.model_paths]
    expected = runtime_model_kind(params.runtime)
    # Refuses a run of a kind that no runtime runs, and gives the kind of the
    # first run id.
    _ = model_kind_for(SLEAP_KIND, SLEAP_MODEL, refs, path_kind=expected)
    if params.runtime != "checkpoint" and len(refs) != 1:
        msg = (
            f"runtime={params.runtime!r} takes one {expected} export, and "
            f"model_paths names {len(refs)}. export-sleap stores a top-down pair "
            "as one export, and an embedding run, which needs a detection model "
            "beside its embedding model, is not run from an export."
        )
        raise ValueError(msg)
    named = {parsed.kind for ref in refs if (parsed := parse_op_run_id(ref))}
    if len(named) > 1:
        raise ModelReferenceRefusedError(
            f"model_paths names runs of both {' and '.join(sorted(named))}, and "
            f"one run reads models of one kind: runtime={params.runtime!r} runs "
            f"{expected} models.",
            reason="kind_not_accepted",
            op_kind=SLEAP_KIND,
            reference=refs[0],
            accepted_kinds=(expected,),
        )
    for ref in refs:
        parsed = parse_op_run_id(ref)
        if parsed is None:
            _refuse_other_directory(ds, ref, expected, params)
        elif parsed.kind != expected:
            raise ModelReferenceRefusedError(
                f"{ref!r} is a run of {parsed.kind}, which {_runtime_names(parsed.kind)} "
                f"runs, and this run has runtime={params.runtime!r}, which runs "
                f"{expected} models.",
                reason="kind_not_accepted",
                op_kind=SLEAP_KIND,
                reference=ref,
                accepted_kinds=(expected,),
            )
    return expected


def _refuse_other_directory(
    ds: Dataset, ref: str, expected: str, params: SleapParams
) -> None:
    """Refuse a path that holds the weights of a kind other than *expected*.

    Raises:
        ValueError: *ref* holds no weights of the *expected* kind and holds those
            of the other. The message names the runtime that runs it.
    """
    if holds_model_weights(ds, ref, expected):
        return
    for other in (EXPORT_SLEAP_KIND, TRAIN_SLEAP_KIND):
        if other != expected and holds_model_weights(ds, ref, other):
            msg = (
                f"{ref!r} holds {other} files, which {_runtime_names(other)} "
                f"runs, and this run has runtime={params.runtime!r}, which runs "
                f"{expected} models."
            )
            raise ValueError(msg)


def _tracker_args(
    params: SleapParams, *, embedding_run: bool
) -> SleapTrackerArgs | None:
    """Build the tracker options a run hands ``sleap-nn predict``.

    A pose run tracks as its params say, and sends no tracker when
    ``tracking`` is off. An embedding run tracks by appearance with
    :data:`_EMBEDDING_TRACKER`, whose settings :func:`_embedding_run_shape` has
    checked the params hold, and the params' matching method, window and cap.

    Returns:
        The tracker, or ``None`` for a run that assigns no identity.
    """
    if embedding_run:
        return dataclasses.replace(
            _EMBEDDING_TRACKER,
            track_matching_method=params.track_matching_method,
            tracking_window_size=params.tracking_window_size,
            max_tracks=params.max_tracks,
        )
    if not params.tracking:
        return None
    if params.candidates_method is None:
        msg = "candidates_method is unresolved on validated SleapParams."
        raise ValueError(msg)
    return SleapTrackerArgs(
        use_flow=params.use_flow,
        candidates_method=params.candidates_method,
        features=params.features,
        scoring_method=params.scoring_method,
        track_matching_method=params.track_matching_method,
        tracking_window_size=params.tracking_window_size,
        max_tracks=params.max_tracks,
    )


def _embedding_run_shape(
    refs: Sequence[str], model_types: Sequence[str], params: SleapParams
) -> bool:
    """Return whether *refs* is an embedding model set, and refuse a wrong shape.

    An embedding model set ends in one embedding model after its detection
    models. Its run tracks by appearance and writes an appearance table beside
    each tracks table it publishes. The run is refused before it is named when
    its models or its settings cannot do that.

    Args:
        refs: The model references, in run order.
        model_types: The model type of each reference, in the same order.
        params: The run's parameters.

    Returns:
        ``True`` for an embedding model set, ``False`` for any other model set.

    Raises:
        ValueError: The models or the settings cannot make an embedding run, or
            ``features="embeddings"`` is set without an embedding model. The
            message names the models or the settings to change.
    """
    positions = [
        index
        for index, model_type in enumerate(model_types)
        if model_type == SLEAP_EMBEDDING_HEAD
    ]
    if not positions:
        if params.features == "embeddings":
            msg = (
                "features='embeddings' compares appearance vectors, which only an "
                "embedding model predicts. Add an embedding model as the last "
                "model, or choose other features."
            )
            raise ValueError(msg)
        return False
    if len(positions) > 1:
        named = " and ".join(repr(refs[index]) for index in positions)
        msg = (
            f"The models name more than one embedding model: {named}. A run "
            "takes one, as its last model."
        )
        raise ValueError(msg)
    position = positions[0]
    reference = refs[position]
    if position != len(refs) - 1:
        msg = (
            f"{reference!r} is at position {position + 1} of {len(refs)}, and an "
            "embedding model goes last, after the detection models."
        )
        raise ValueError(msg)
    for ref, model_type in zip(refs, model_types, strict=True):
        if model_type in _IDENTITY_CLASS_HEADS:
            msg = (
                f"{ref!r} is a {model_type} model, and sleap-nn predict -t "
                "retracks the identity classes that it predicts. Track by "
                "appearance after a single_instance, bottomup or "
                "centered_instance model."
            )
            raise ValueError(msg)
    if tuple(model_types[:position]) not in _EMBEDDING_DETECTION_HEADS:
        msg = (
            f"The embedding model {reference!r} needs a detection model before it: "
            "a single_instance or bottomup model, or a centroid model and its "
            "centered_instance model."
        )
        raise ValueError(msg)
    if not params.tracking:
        msg = (
            "An embedding run needs tracking=True: the appearance vectors are "
            "written only for tracked detections."
        )
        raise ValueError(msg)
    if params.use_flow:
        msg = (
            "An embedding run needs use_flow=False: the appearance tracker does "
            "not take optical flow."
        )
        raise ValueError(msg)
    if not params.convert_to_tracks:
        msg = (
            "An embedding run needs convert_to_tracks=True: the appearance tables "
            "are written only beside a published tracks table."
        )
        raise ValueError(msg)
    settings = params.model_dump(include=set(_EMBEDDING_TRACKER_FIELDS))
    required_values = {
        key: getattr(_EMBEDDING_TRACKER, key) for key in _EMBEDDING_TRACKER_FIELDS
    }
    if any(settings[key] != value for key, value in required_values.items()):
        stated = [f"{key}={value!r}" for key, value in required_values.items()]
        required = f"{', '.join(stated[:-1])} and {stated[-1]}"
        msg = (
            f"An embedding run needs {required}, the tracker configuration that "
            "appearance tracking was validated with. Set the three explicitly."
        )
        raise ValueError(msg)
    return True


def _refuse_instance_half_without_centroid(
    refs: Sequence[str], model_types: Sequence[str]
) -> None:
    """Refuse a model set that holds the second half of a top-down model alone.

    A centered_instance or multi_class_topdown model classifies the crop around
    a detection that a centroid model supplies, so ``sleap-nn predict`` fails on
    the first video when no centroid model runs before it. A head that a model's
    config does not name passes.

    Args:
        refs: The model references, in run order.
        model_types: The model type of each reference, in the same order.

    Raises:
        ValueError: A model is a centered_instance or multi_class_topdown model
            and no model of the set is a centroid model. The message names the
            heads read, in order.
    """
    if CENTROID_HEAD in model_types:
        return
    halves = [
        f"{ref!r} is {head_named(model_type)}"
        for ref, model_type in zip(refs, model_types, strict=True)
        if model_type in INSTANCE_HEADS
    ]
    if not halves:
        return
    msg = (
        f"{' and '.join(halves)}, the second half of a SLEAP top-down model, "
        f"and the run has no centroid model. The heads read, in order: "
        f"{', '.join(model_type or '(none)' for model_type in model_types)}. "
        "Give the centroid model before it, or a single_instance or bottomup "
        "model alone."
    )
    raise ValueError(msg)


def _probe_sleap_environment(
    *,
    runtime: SleapRuntime,
    precision: SleapPrecision,
    env_overlay: Mapping[str, str],
    sleap_conda_env: str | None,
    sleap_bin: Path | str | None,
    cancel_token: CancelToken | None,
) -> sleap_probe.SleapProbeResponse:
    """Probe the SLEAP environment and refuse one that cannot run *runtime*.

    The environment must write the analysis export. For ``onnx`` it must run ONNX
    Runtime, and for ``tensorrt`` it must import TensorRT and see a CUDA device
    under *env_overlay*, with fast fp16 when *precision* is ``fp16``. The probe
    imports the export libraries only for an exported runtime.

    Returns:
        What the probe found.

    Raises:
        SleapNotFoundError: sleap-io lacks the analysis export in the SLEAP
            environment, or *runtime* needs a library or a device that is not
            there.
    """
    probe = sleap_probe.probe_sleap(
        sleap_conda_env=sleap_conda_env,
        sleap_bin=sleap_bin,
        exported=runtime != "checkpoint",
        env_overlay=env_overlay,
        cancel_check=cancel_token.is_cancelled if cancel_token is not None else None,
    )
    sleap_probe.require_analysis_export(probe)
    if runtime == "onnx":
        sleap_probe.require_onnx_runtime(probe)
    if runtime == "tensorrt":
        sleap_probe.require_tensorrt(probe)
        sleap_probe.require_engine_builder(probe)
        if precision == "fp16":
            sleap_probe.require_fast_fp16(probe)
    return probe


def _require_embedding_release(probe: sleap_probe.SleapProbeResponse) -> None:
    """Refuse a SLEAP environment whose sleap-nn cannot predict with an embedding model.

    Raises:
        SleapNotFoundError: sleap_nn does not import in the SLEAP environment.
        ValueError: The installed sleap-nn is older than
            :data:`~mosaic.tracking.sleap.version.SLEAP_NN_EMBEDDING_MIN`.
    """
    sleap_probe.require_sleap_nn(probe)
    require_sleap_nn_at_least(probe, SLEAP_NN_EMBEDDING_MIN)


@dataclass(frozen=True, slots=True)
class _EmbeddingRun:
    """What an embedding run knows of its embedding model."""

    dim: int


def _entry_idle_budget(
    params: SleapParams, axis: EntryAxis, probe: sleap_probe.SleapProbeResponse
) -> IdleBudget:
    """Return how long one entry's SLEAP calls may run without output.

    sleap-nn prints nothing while it predicts or embeds when its output is a
    pipe. A run therefore allows each frame the time that its device needs when
    that exceeds ``params.idle_timeout`` (:mod:`~mosaic.tracking.sleap.idle_budget`).
    The frames are the analyzed range under ``analysis_range``, and otherwise the
    entry's :attr:`~mosaic.core.pipeline.placement.EntryAxis.media_frames`. The
    probe says whether a device left to sleap-nn is a CUDA device.
    """
    if params.analysis_range is not None:
        first, last = params.analysis_range
        frames: int | None = last - first + 1
    else:
        frames = axis.media_frames
    return entry_idle_budget(
        idle_timeout=params.idle_timeout,
        frames=frames,
        device=params.device,
        cuda_visible=bool(probe.cuda_device),
    )


def _write_no_detections(
    path: Path, report: SleapNoDetections, *, sleap_nn_version: str
) -> None:
    """Write *report* to *path*, the ``track`` output of an entry without a detection."""
    document = {
        "sleap_nn_version": sleap_nn_version,
        "argv": list(report.argv),
        "message": report.message,
    }
    text = json.dumps(document, indent=2) + "\n"
    atomic_write(path, lambda temp: temp.write_text(text, encoding="utf-8"))


# --- Public entry point ---------------------------------------------------


def run_sleap(
    ds: Dataset,
    params: SleapParams,
    scope: "ResolvedScope | None" = None,
    *,
    overwrite: bool = False,
    republish: bool = False,
    sleap_conda_env: str | None = None,
    sleap_bin: Path | str | None = None,
    # Job Contract
    execution_id: str | None = None,
    owner: str = "",
    track: bool = True,
    progress_callback: ProgressCallback | None = None,
    cancel_token: CancelToken | None = None,
    # When set, run inside this already-open JobContext instead of opening one --
    # the ``mosaic run --kind sleap`` path (``SleapOp``) hands its ctx here so
    # SLEAP rides the standard runner without double-wrapping the Job Contract.
    ctx: JobContext | None = None,
) -> str:
    """Run SLEAP (infer + track) over scoped videos as a tracked job.

    *params* states what to run, *scope* which entries to run it over, and
    *overwrite* whether a finished entry is redone;
    :class:`~mosaic.tracking.sleap.params.SleapParams` describes every field.
    The Job-Contract knobs beside it (``execution_id`` / ``owner`` / ``track`` /
    ``progress_callback`` / ``cancel_token``) open the run's context, and *ctx*
    runs inside one that is already open instead.

    *republish* runs no inference at all. It rebuilds each entry's tracks table
    from the analysis export that an earlier run under the same *params* left in
    its working directory, which is how a converter fix reaches data already
    tracked. An entry whose export is gone but whose ``.slp`` is not has the
    export made again, as a run makes it. An entry with no finished inference to
    publish from is recorded as failed, never predicted. The SLEAP environment
    is still probed, for the export, and the variant keeps what it observed when
    it was tracked. The tracks variant is unchanged, so the table is replaced in
    place, and no row is written.

    ``sleap_conda_env`` and ``sleap_bin`` are the top two rungs of the location
    ladder, for a caller holding more than one SLEAP environment; below them the
    console scripts are found through ``MOSAIC_SLEAP_CONDA_ENV`` /
    ``MOSAIC_SLEAP_BIN`` and then ``$PATH``. They name a machine rather than a
    result, so they reach no identifier and the op does not carry them: a queued
    job would ship a path that means something else on the host that runs it.

    The run probes the SLEAP environment before it mints, so even a run over
    finished entries needs a resolvable SLEAP environment that can export.

    Returns the content-addressed ``run_id``.

    Raises:
        ValueError: If *republish* is combined with *overwrite*, which deletes
            the output a republish reads, or with ``convert_to_tracks=False``,
            which asks for no table, or if a model is a centered_instance or
            multi_class_topdown model and no model of the set is a centroid
            model.
    """
    refuse_contradicted_republish(
        "SLEAP",
        republish=republish,
        overwrite=overwrite,
        convert_to_tracks=params.convert_to_tracks,
    )
    # Resolve the model *before* the settings that name it, because what the
    # settings carry is the weights' identity, not the paths that pointed at
    # them. An unresolvable reference aborts here, before any run root or tracks
    # variant is recorded -- a recorded variant naming weights that could not be
    # found describes a run that never happened.
    #
    # Resolved under the kind the runtime picks, ``train-sleap`` for a checkpoint
    # and ``export-sleap`` for an export, not this tracker's. A reference may be
    # a path or a registered ``run_id``, and a run_id resolves against
    # ``models/<kind>/index.csv``, the index of the op that wrote the row. No op
    # writes a ``models/sleap/`` index, so under ``SLEAP_KIND`` only a path would
    # resolve and a model made by another op could not be named by its run id.
    # The artifact shape is unaffected: ``MODEL_KINDS`` declares each of those
    # kinds as SLEAP's spec for its runtime.
    refs = [str(m) for m in params.model_paths]
    resolved_models = resolve_model_set(ds, refs, sleap_model_kind(ds, params))
    # Under tensorrt the card is chosen by CUDA_VISIBLE_DEVICES, which the probe,
    # the engine build and the run all see. An index beyond the inherited list is
    # refused here, before the probe.
    #
    # A republish predicts nothing, so it neither places a card nor needs the
    # runtime's libraries: only the analysis export runs, and it runs as it does
    # for a checkpoint.
    runtime: SleapRuntime = "checkpoint" if republish else params.runtime
    env_overlay: Mapping[str, str] = (
        sleap_tensorrt_placement(
            params.device, os.environ.get(CUDA_VISIBLE_DEVICES)
        ).env_overlay
        if runtime == "tensorrt"
        else {}
    )
    # A run of the wrong shape is refused before the mint, as an unresolvable
    # reference is. So is a model without a vector length, a SLEAP environment
    # that cannot write the analysis export, and a sleap-nn release that cannot
    # run the embedding model.
    embedding_run = _embedding_run_shape(refs, resolved_models.model_types, params)
    _refuse_instance_half_without_centroid(refs, resolved_models.model_types)
    dim = embedding_dim(resolved_models) if embedding_run else 0
    probe = _probe_sleap_environment(
        runtime=runtime,
        precision=params.precision,
        env_overlay=env_overlay,
        sleap_conda_env=sleap_conda_env,
        sleap_bin=sleap_bin,
        cancel_token=ctx.cancel_token if ctx is not None else cancel_token,
    )
    embedding: _EmbeddingRun | None = None
    embedding_observed: dict[str, str] = {}
    if embedding_run:
        _require_embedding_release(probe)
        embedding_observed = {
            # The shape check puts the embedding model last.
            "embedding_model_id": resolved_models.members[-1],
            "embedding_dim": str(dim),
        }
        embedding = _EmbeddingRun(dim=dim)

    settings = sleap_settings(params, model_id=resolved_models.model_id)
    scope_entries = scope.op_entries if scope is not None else None
    # Before the mint, so a run refused for its media records no variant.
    work_items = resolve_work_items(
        ds,
        scope_entries,
        kind=SLEAP_KIND,
        media=params.media,
        camera=params.camera,
        scoped=scope_entries is not None,
    )
    exported: dict[str, str] = {}
    terms: EngineTerms | None = None
    if runtime != "checkpoint":
        # The graph's baked settings and traced size, refused before the mint.
        sidecar = read_export_sidecar(resolved_models.path)
        require_export_settings(
            sidecar,
            peak_threshold=params.peak_threshold,
            max_instances=params.max_instances,
        )
        require_export_frame_size(work_items.items, sidecar)
        require_export_stride_alignment(resolved_models.path, sidecar)
        onnx_digest = resolved_models.artifacts[0].digest
        exported = {"export_onnx_digest": onnx_digest}
        if params.runtime == "tensorrt":
            terms = engine_terms(
                sidecar,
                onnx_digest=onnx_digest,
                precision=params.precision,
                batch_size=params.batch_size,
                probe=probe,
            )
    minted = mint_tracker_run(
        ds,
        kind=SLEAP_KIND,
        version=SLEAP_VERSION,
        settings=settings,
        # Provenance, never identity: the weights digest (already the identity
        # term) and every model type of the set in the order the run applies
        # them, as the index row records them, so a variant is explicable from
        # disk.
        observed={
            "model_id": resolved_models.model_id,
            "model_type": "+".join(resolved_models.model_types),
            **observed_model_source(resolved_models),
            # The release that predicted, on every run. sleap-nn 0.4 differs
            # from 0.3.5 without a switch (GPU crop cutting, SLP format 3.0).
            "sleap_nn_version": probe.sleap_nn_version,
            **exported,
            **embedding_observed,
        },
        republish=republish,
    )
    if not (work_items.items or work_items.failures):
        print(
            f"[run_sleap] No media entries match the given scope"
            f"{work_items.unheld_camera}.",
            file=sys.stderr,
        )
        return minted.run_id

    run_token = ctx.cancel_token if ctx is not None else cancel_token

    engine_slot: list[SleapEngine] = []

    def engine_for_run(on_activity: Callable[[str], None]) -> SleapEngine | None:
        """Build the engine of the run, or find it in the cache, on the first call.

        Nothing for a run that predicts with the checkpoints or the ONNX graph.
        An entry whose output is reused never calls this, so a run that
        predicts nothing builds nothing. Later calls return the first engine.
        *on_activity* is the first caller's liveness callback: the build can
        run for more than the claim of the entry lasts. A failed build is not
        remembered: it raises through the entry, which ends the run after the
        mint.
        """
        if terms is None:
            return None
        if not engine_slot:
            engine_slot.append(
                ensure_engine(
                    resolved_models.path,
                    terms,
                    attempt=ctx.execution_id if ctx is not None else new_execution_id(),
                    idle_timeout=params.idle_timeout,
                    max_runtime=params.max_runtime,
                    env_overlay=env_overlay,
                    sleap_conda_env=sleap_conda_env,
                    sleap_bin=sleap_bin,
                    cancel_check=run_token.is_cancelled
                    if run_token is not None
                    else None,
                    on_activity=on_activity,
                )
            )
        return engine_slot[0]

    # sleap-nn predict takes a frame selection as one "start-end" token.
    analysis_range = params.analysis_range
    frames_arg = f"{analysis_range[0]}-{analysis_range[1]}" if analysis_range else None
    # One probe for the run, in the environment that the run places SLEAP in. A
    # codec outside SLEAP's declaration that decodes is tested once per run.
    decode_probe = DecodeProbe(
        SLEAP_ENV.placed(conda_env=sleap_conda_env, bin_path=sleap_bin)
    )
    recorded_cells = _recorded_cells(ds, minted.run_id)
    tracker = _tracker_args(params, embedding_run=embedding is not None)

    def track_one(job: EntryJob) -> SleapIndexRow | None:
        """One entry: the gated inference phase, the ensured export and readback, the bridge."""
        item, work_dir, seq_ctx = job.item, job.work_dir, job.ctx
        slp_path = work_dir / f"{item.key}.predictions.slp"
        h5_path = work_dir / f"{item.key}.analysis.h5"
        readback_path = work_dir / f"{item.key}.embeddings.npz"
        no_detections_path = work_dir / f"{item.key}.no-detections.json"
        axis = item.entry_axis(windowed=bool(params.frame_window))
        budget = _entry_idle_budget(params, axis, probe)
        idle = budget.limit

        # A .slp alone appears as inference proceeds; the .h5 only after the
        # export finished, so requiring both is what distinguishes a finished
        # pre-marker directory from one killed partway.
        adopt_completed_directory(
            job.ds,
            work_dir,
            minted.run_id,
            item=item,
            required=("*.predictions.slp", "*.analysis.h5"),
            record=(AdoptEvidence("track", "*.predictions.slp"),),
        )

        # A republish asks for the same marker and output and refuses without
        # them, so the miss below -- which clears the output and predicts -- is
        # never reached by one.
        try:
            reusable = entry_output(
                job.ds,
                work_dir,
                "track",
                params_hash=minted.params_hash,
                item=item,
                run_id=minted.run_id,
                tool="SLEAP",
                republish=republish,
            )
        except NothingToRepublishError as refusal:
            record_entry_failure(
                job.ctx, item.key, refusal, kind=SLEAP_KIND, republish=True
            )
            return None
        engine: SleapEngine | None = None
        if reusable is None:
            # The claim comes first, because a build can run for longer than
            # the claim that opening the entry took. Taking it clears nothing.
            track_claim = claim(work_dir, job.hold.marker, "track", idle)
            on_activity = phase_activity(seq_ctx, work_dir, track_claim, idle)
            # Built before the entry's marker and outputs are cleared, so a
            # failed build leaves the entry as it was.
            engine = engine_for_run(on_activity)
            predicted_models = (
                [engine.directory] if engine is not None else resolved_models.paths
            )
            clear_phase_marker(work_dir, "track")
            clear_outputs(work_dir, SLEAP_KIND, "track")
            seq_ctx.progress.on_phase("track", item.key)
            # SLEAP opens the path itself, so an imgstore recording resolves to
            # the plain video export-store wrote for it. Resolved here rather
            # than before the reuse gate: an entry already tracked needs no
            # export, and demanding one would fail a re-run over finished work.
            tool_input = resolve_tool_input(
                job.ds,
                item,
                kind=SLEAP_KIND,
                decode_probe=decode_probe,
                cancel_check=seq_ctx.cancel_token.is_cancelled,
            )
            with budget.explaining_expiry():
                nothing_to_embed = run_sleap_predict(
                    tool_input,
                    slp_path,
                    model_paths=predicted_models,
                    tracker=tracker,
                    save_embeddings=embedding is not None,
                    max_instances=params.max_instances,
                    peak_threshold=params.peak_threshold,
                    batch_size=params.batch_size,
                    frames=frames_arg,
                    input_scale=params.input_scale,
                    runtime=params.runtime,
                    device=params.device,
                    extra_settings=params.sleap_extra_settings,
                    env_overlay=env_overlay,
                    idle_timeout=idle,
                    max_runtime=params.max_runtime,
                    sleap_conda_env=sleap_conda_env,
                    sleap_bin=sleap_bin,
                    cancel_check=seq_ctx.cancel_token.is_cancelled,
                    on_activity=on_activity,
                )
            if nothing_to_embed is None:
                slp_out = slp_path
            else:
                # Only an embedding run maps sleap-nn's usage error to a report.
                _write_no_detections(
                    no_detections_path,
                    nothing_to_embed,
                    sleap_nn_version=probe.sleap_nn_version,
                )
                slp_out = no_detections_path
            track_marker = record_phase(
                job.ds,
                work_dir,
                "track",
                ctx=seq_ctx,
                run_id=minted.run_id,
                params_hash=minted.params_hash,
                item=item,
                output=slp_out,
            )
            recomputed = True
        else:
            track_marker, slp_out = reusable
            recomputed = False
        # The marker's recorded output names the no-detections file of an
        # entry without a detection, and nothing derives from that file.
        no_detections = (
            embedding is not None and slp_out.name == no_detections_path.name
        )

        # Analysis export: deterministic and cheap, so ensured rather than
        # marker-gated. Re-run only when its output is missing or the inference
        # it derives from was just recomputed. The export publishes through a
        # .partial file, because this step, unlike inference, is gated on the
        # existence of its output rather than on a completion marker.
        if not no_detections and (recomputed or not h5_path.exists()):
            export_claim = claim(work_dir, job.hold.marker, "track", idle)
            with budget.explaining_expiry():
                _ = run_sleap_analysis_export(
                    slp_out,
                    h5_path,
                    idle_timeout=idle,
                    max_runtime=params.max_runtime,
                    sleap_conda_env=sleap_conda_env,
                    sleap_bin=sleap_bin,
                    cancel_check=seq_ctx.cancel_token.is_cancelled,
                    on_activity=phase_activity(seq_ctx, work_dir, export_claim, idle),
                )

        # The readback of an embedding run's vectors is ensured on the same
        # rule as the export, and publishes through its own ``.partial`` file.
        if (
            embedding is not None
            and not no_detections
            and (recomputed or not readback_path.exists())
        ):
            readback_claim = claim(work_dir, job.hold.marker, "track", idle)
            _ = read_back_embeddings(
                slp_out,
                readback_path,
                sleap_conda_env=sleap_conda_env,
                sleap_bin=sleap_bin,
                cancel_check=seq_ctx.cancel_token.is_cancelled,
                on_activity=phase_activity(seq_ctx, work_dir, readback_claim, idle),
            )

        def bridge() -> BridgeCounts:
            """Publish the entry's tables, empty for an entry without a detection."""
            # A republish exists to replace the tables that stand.
            overwrite_table = job.overwrite or recomputed or republish
            checkpoints = list(resolved_models.significant_files)
            if no_detections and embedding is not None:
                return _bridge_no_detections(
                    job.ds,
                    item.group,
                    item.sequence,
                    slp_out,
                    tracks_variant=minted.tracks_variant,
                    producer_run_id=minted.run_id,
                    consumed_media=item.consumed_media,
                    model_checkpoints=checkpoints,
                    overwrite=overwrite_table,
                    axis=axis,
                    recorded_row=job.recorded_row,
                    carries_tracklets=params.tracking,
                    camera=params.camera,
                    dim=embedding.dim,
                )
            return bridge_analysis_h5_to_tracks(
                job.ds,
                item.group,
                item.sequence,
                h5_path,
                tracks_variant=minted.tracks_variant,
                producer_run_id=minted.run_id,
                consumed_media=item.consumed_media,
                model_checkpoints=checkpoints,
                measured_fps=item.measured_fps,
                fallback_fps=job.ds.meta_float("fps_default"),
                overwrite=overwrite_table,
                axis=axis,
                recorded_row=job.recorded_row,
                carries_tracklets=params.tracking,
                camera=params.camera,
                readback=readback_path if embedding is not None else None,
            )

        if republish:
            # The inference that the row records stands, and so does its row.
            _ = publish_or_record(
                job.ctx,
                item.key,
                bridge,
                kind=SLEAP_KIND,
                republish=True,
                hold=job.hold,
            )
            return None

        cells = _entry_cells(
            recorded_cells.get((item.group, item.sequence), {}),
            recomputed=recomputed,
            engine=engine,
            probe=probe,
        )
        row = SleapIndexRow(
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
            # than what the scope resolves to now.
            video_abs_path=(
                track_marker.source
                if track_marker.source
                else job.ds.relative_to_root(item.video_path)
            ),
            params_hash=minted.params_hash,
            model_id=resolved_models.model_id,
            # Every model of the set, in the order the run applied them.
            model_type="+".join(resolved_models.model_types),
            n_ids=0,
            # Blank for an entry without a detection, which has neither file.
            slp_path="" if no_detections else job.ds.relative_to_root(slp_out),
            analysis_h5_path=(
                "" if no_detections else job.ds.relative_to_root(h5_path)
            ),
            media=item.media,
            camera=params.camera,
            n_vectors_unmatched=cells["n_vectors_unmatched"],
            engine_key=cells["engine_key"],
            tensorrt_version=cells["tensorrt_version"],
            gpu_name=cells["gpu_name"],
        )

        if not params.convert_to_tracks:
            return row

        bridged = publish_or_record(
            job.ctx, item.key, bridge, kind=SLEAP_KIND, hold=job.hold
        )
        if bridged is None:
            return row
        unmatched = bridged.n_vectors_unmatched
        return dataclasses.replace(
            row,
            n_ids=bridged.n_ids,
            n_vectors_unmatched=(
                row.n_vectors_unmatched if unmatched is None else str(unmatched)
            ),
        )

    return run_tracker(
        ds,
        kind=SLEAP_KIND,
        target=sleap_nn_command(),
        minted=minted,
        work_items=work_items,
        index=sleap_index(sleap_index_path(ds)),
        run_entry=track_one,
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


def list_sleap_runs(ds: Dataset) -> pd.DataFrame:
    """List sleap runs tracked in the sleap index."""
    return list_tracker_runs(ds, SLEAP_KIND, SleapIndexRow)


# The reconciler opens this root's index through the registry, so
# ``core`` never imports ``tracking`` to reach a row class.
register_reconcilable_index(SLEAP_KIND, sleap_index)
