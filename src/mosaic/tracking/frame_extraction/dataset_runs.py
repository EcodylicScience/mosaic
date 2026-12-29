from __future__ import annotations

import contextlib
import dataclasses
import json
import shutil
import sys
from collections.abc import Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeIs

from mosaic_media import MediaFacts
from pydantic import Field, ValidationInfo, field_validator

from mosaic.core.entry import CameraEntry, Entry, entry_label
from mosaic.core.helpers import entry_camera_path, make_entry_key
from mosaic.core.pipeline._utils import (
    ResolvedScope,
    hash_params,
    json_ready,
    staging_path,
)
from mosaic.core.media.store_division import StoreWindow
from mosaic.core.pipeline.composition import compositions_disagree
from mosaic.core.pipeline.sequence_index import (
    media_compositions_for,
    media_uuids_for,
)
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.entry_claim import ClaimLost, held_entries, require_claim
from mosaic.core.pipeline.file_digest import output_digest
from mosaic.core.pipeline.job import CancelToken, Cancelled, JobContext
from mosaic.core.pipeline.markers import InflightMarker
from mosaic.core.pipeline.joined_export import (
    JoinedExportMissingError,
    join_to_read,
    missing_joins,
)
from mosaic.core.pipeline.parallelism import host_cpus
from mosaic.core.pipeline.process_pool import caller_guarded_process_pool
from mosaic.core.pipeline.ops import Op, OpIdentity, register_op, run_op
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.params import (
    HASH_EXCLUDE,
    IDENTITY_TERM,
    Declared,
    Params,
)
from mosaic.core.scope import Scope
from mosaic.core.stored_paths import manifest_file_path
from mosaic.tracking.common.entry_ref import EntryRef
from mosaic.tracking.common.scope import (
    reads_current_media,
    record_unresolved,
    shared_key_failures,
)

from .extraction import extract_frames as _extract_frames
from .extraction import extract_frames_multi as _extract_frames_multi
from .frame_runs import (
    FramesIndexRow,
    frame_run_roots,
    frames_claim_key,
    frames_index,
    frames_index_path,
    frames_run_root,
    latest_frame_run_id,
)
from .sampling import DEFAULT_FRAMES_PER_CAMERA, Exclusion, ExtractionMethod

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset, ResolvedScopeEntry
    from mosaic.core.pipeline.progress import ProgressCallback


# --- Frame extraction op (registered under the Job Contract) ---


ParallelMode = Literal["thread", "process"]
"""Which executor runs the per-camera work."""

_N_FRAMES_DESCRIPTION = (
    f"How many frames to write per camera. {DEFAULT_FRAMES_PER_CAMERA} when "
    "unset under 'uniform' and 'kmeans'. Refused by 'list', whose listed frames "
    "are what is written."
)

_METHOD_DESCRIPTION = (
    "How the frames are chosen: 'uniform' spaces them evenly over the "
    "candidate range, 'kmeans' clusters the candidates by pixel content and "
    "keeps one frame per cluster, and 'list' writes exactly the frames "
    "listed in frames."
)

_FRAMES_DESCRIPTION = (
    "The frames to write under 'list', one item per entry, and refused by the "
    "other methods. The list chooses the entries: a run covers every listed "
    "entry, narrowed by its scope. Each item's frames apply to every camera of "
    "the entry. An index is below the frame_count of each camera's media, as "
    "Dataset.resolve_media_scope returns it. A camera whose frame_count is None "
    "has a clip with no counted frames, and listing frames for it is refused."
)

_EXCLUDE_DESCRIPTION = (
    "Frames that 'uniform' and 'kmeans' do not write and sample around, one item "
    "per entry, on the axis of frames. Each item's frames apply to every camera "
    "of the entry, and an entry the run does not cover is ignored. An item with "
    "no frames is dropped. Refused by 'list'. An index is below the frame_count "
    "of each camera's media, as Dataset.resolve_media_scope returns it. A "
    "camera whose frame_count is None has a clip with no counted frames, and "
    "excluding frames from it is refused."
)

_EXCLUDE_SPACING_DESCRIPTION = (
    "The largest distance from an excluded frame at which a candidate is "
    "removed too, so 0 removes each excluded frame alone. Refused above 0 when "
    "exclude is unset."
)

_ENTRY_INDICES_DESCRIPTION = (
    "Frame indices on the entry's media: 0 is its first frame, and an "
    "entry in several clips counts across them in order. A sequence of a "
    "continuous group counts from 0 too. A frame of its tracks is the index "
    "plus the sequence's first frame. Order and repeats do not matter."
)

_START_FRAME_DESCRIPTION = (
    "First frame of the range frames are chosen from, inclusive. Unset starts "
    "at the beginning of the video. Refused by 'list'."
)

_END_FRAME_DESCRIPTION = (
    "Last frame of the range frames are chosen from, inclusive. Unset runs to "
    "the end of the video. Refused by 'list'."
)

_CANDIDATE_STEP_DESCRIPTION = (
    "Stride between candidate frames within the range. A wider stride samples "
    "a long recording without decoding every frame of it."
)

_CROP_DESCRIPTION = (
    "Crop rectangle (x, y, width, height) applied to every written frame. "
    "Unset writes the full frame."
)

_RANDOM_STATE_DESCRIPTION = "Seed for k-means and for breaking ties between candidates."

_KMEANS_RESIZE_DESCRIPTION = (
    "Width and height a candidate frame is resized to before its pixels become "
    "the clustering feature vector."
)

_KMEANS_GRAYSCALE_DESCRIPTION = (
    "Convert a candidate frame to grayscale before flattening it into a "
    "feature vector, which clusters on layout instead of color."
)

_KMEANS_MAX_CANDIDATES_DESCRIPTION = (
    "Cap on how many candidate frames are decoded for clustering; the stride "
    "widens to stay under it. Unset decodes every candidate in the range."
)

_KMEANS_BATCH_SIZE_DESCRIPTION = (
    "How many feature vectors one mini-batch k-means update reads."
)

_KMEANS_MAX_ITER_DESCRIPTION = "Ceiling on mini-batch k-means iterations."

_KMEANS_N_INIT_DESCRIPTION = (
    "How many centroid seedings k-means tries before keeping the best. 'auto' "
    "leaves the count to scikit-learn."
)

_PARALLEL_MODE_DESCRIPTION = (
    "Which executor runs the cameras: 'thread' shares one process, 'process' "
    "forks, which a decoder holding the interpreter lock needs."
)


_REVISION_DESCRIPTION = (
    "Bump to extract a second selection under the same settings. The extraction "
    "identifier includes a non-zero revision, a frames list, and an exclude with "
    "its exclude_spacing, and omits each when unset. Revision 0 reproduces every "
    "identifier already on disk."
)

_PARALLEL_WORKERS_DESCRIPTION = (
    "How many cameras are extracted at once. 'auto' reads the machine, and an "
    "integer pins the count."
)


class EntryFrames(EntryRef):
    """The frames of one entry, written by ``list`` or excluded by a sampling method."""

    indices: Annotated[
        tuple[Annotated[int, Field(ge=0)], ...],
        Field(min_length=1),
        Declared(_ENTRY_INDICES_DESCRIPTION, descriptive_name="Frame indices"),
    ]


def _validated_method(info: ValidationInfo) -> ExtractionMethod | None:
    """The method a field validator runs under, or ``None`` when it was refused.

    ``info.data`` holds the fields validated so far, which is why ``method`` is
    declared first. A refused method is absent from it, and that refusal is
    reported alone rather than beside a second one it caused.
    """
    method: object = info.data.get("method")
    if not isinstance(method, str):
        return None
    match method:
        case "uniform" | "kmeans" | "list":
            return method
        case _:
            return None


def normalized_frames(
    items: tuple[EntryFrames, ...], *, field: str
) -> tuple[EntryFrames, ...]:
    """*items* sorted by entry, each entry's indices sorted and de-duplicated.

    The identifier is hashed from this form, so the same frames listed in
    another order, or with an index repeated, name the same run. An entry named
    twice is refused rather than merged: two items for one entry is a list built
    wrong, and merging would hide which of them was meant. *field* is the name
    of the parameter the items came from, which the refusal names.
    """
    by_entry: dict[Entry, tuple[int, ...]] = {}
    for item in items:
        if item.entry in by_entry:
            message = (
                f"{field} names ({item.group}, {item.sequence}) twice. List each "
                f"entry once, with all of its frames."
            )
            raise ValueError(message)
        by_entry[item.entry] = tuple(sorted(set(item.indices)))
    return tuple(
        EntryFrames(group=group, sequence=sequence, indices=indices)
        for (group, sequence), indices in sorted(by_entry.items())
    )


def _is_item_list(value: object) -> TypeIs[list[object] | tuple[object, ...]]:
    """Whether *value* is a list or tuple, whatever it holds."""
    return isinstance(value, (list, tuple))


def _is_raw_item(item: object) -> TypeIs[Mapping[str, object]]:
    """Whether *item* is a mapping, which a raw item of a JSON list is."""
    return isinstance(item, Mapping)


def _has_empty_indices(item: object) -> bool:
    """Whether *item* is a mapping whose ``indices`` is an empty list or tuple."""
    if not _is_raw_item(item):
        return False
    indices = item.get("indices")
    return _is_item_list(indices) and not indices


def without_empty_items(value: object) -> object:
    """*value* without its raw items that name an entry and no frames.

    Runs before the items validate, which refuse an empty ``indices``. An
    ``exclude`` item with no frames excludes nothing, so it names the same run as
    leaving the entry out. Anything that is not a list of items passes
    unchanged, and the validation that follows reports it.
    """
    if not _is_item_list(value):
        return value
    return tuple(item for item in value if not _has_empty_indices(item))


def entry_frames_from_mapping(
    mapping: Mapping[Entry, Iterable[int]] | None, *, skip_empty: bool = False
) -> tuple[EntryFrames, ...] | None:
    """One :class:`EntryFrames` per entry of *mapping*, or ``None`` for ``None``.

    An entry with no frames is refused, or skipped under *skip_empty*.
    """
    if mapping is None:
        return None
    by_entry = {entry: tuple(indices) for entry, indices in mapping.items()}
    return tuple(
        EntryFrames(group=group, sequence=sequence, indices=indices)
        for (group, sequence), indices in by_entry.items()
        if indices or not skip_empty
    )


def frames_by_entry(
    items: tuple[EntryFrames, ...] | None,
) -> dict[Entry, tuple[int, ...]] | None:
    """Each entry's indices in *items*, or ``None`` for ``None``."""
    if items is None:
        return None
    return {item.entry: item.indices for item in items}


class ExtractFramesParams(Params):
    """Typed parameters for the ``extract-frames`` tracking op.

    The extraction settings, plus the parallelism knobs and ``revision``. The
    parallelism knobs are ``HASH_EXCLUDE``, selecting how fast the work runs
    rather than what comes out. One set of settings therefore shares a run_id
    and adds per-sequence subdirectories under it.

    ``revision``, ``frames``, ``exclude`` and ``exclude_spacing`` are
    ``IDENTITY_TERM`` and name the run. Each enters the payload only when
    set, and ``exclude_spacing`` only beside an ``exclude``
    (:func:`frames_identity_payload`). Every identifier already on disk is
    therefore reproduced. What a run covers and whether it recomputes are
    arguments to the run, not fields here.

    ``method`` is declared first because the validators below read it, and
    ``exclude`` precedes ``exclude_spacing``, whose validator reads it. Each
    validator is declared with ``check_fields=False``, so a consumer can remove
    the field it checks from a subclass and supply the value itself, as
    mosaic-api does for the fields it owns.
    """

    method: Annotated[
        ExtractionMethod,
        Declared(_METHOD_DESCRIPTION, descriptive_name="Frame selection method"),
    ] = "kmeans"
    n_frames: Annotated[
        int | None,
        Field(validate_default=True),
        Declared(_N_FRAMES_DESCRIPTION, descriptive_name="Number of frames to choose"),
    ] = None
    frames: Annotated[
        tuple[EntryFrames, ...] | None,
        Field(validate_default=True),
        IDENTITY_TERM,
        Declared(_FRAMES_DESCRIPTION, descriptive_name="Frames to write"),
    ] = None
    exclude: Annotated[
        tuple[EntryFrames, ...] | None,
        IDENTITY_TERM,
        Declared(_EXCLUDE_DESCRIPTION, descriptive_name="Frames to exclude"),
    ] = None
    exclude_spacing: Annotated[
        int,
        Field(ge=0),
        IDENTITY_TERM,
        Declared(
            _EXCLUDE_SPACING_DESCRIPTION,
            unit="frames",
            descriptive_name="Exclusion distance",
        ),
    ] = 0
    start_frame: Annotated[
        int | None, Declared(_START_FRAME_DESCRIPTION, descriptive_name="Start frame")
    ] = None
    end_frame: Annotated[
        int | None, Declared(_END_FRAME_DESCRIPTION, descriptive_name="End frame")
    ] = None
    candidate_step: Annotated[
        int,
        Declared(
            _CANDIDATE_STEP_DESCRIPTION,
            descriptive_name="Step between candidate frames",
        ),
    ] = 1
    crop: Annotated[
        tuple[int, int, int, int] | None,
        Declared(_CROP_DESCRIPTION, descriptive_name="Crop rectangle"),
    ] = None
    random_state: Annotated[
        int, Declared(_RANDOM_STATE_DESCRIPTION, descriptive_name="Random seed")
    ] = 42
    kmeans_resize: Annotated[
        tuple[int, int],
        Declared(
            _KMEANS_RESIZE_DESCRIPTION,
            unit="px",
            descriptive_name="Clustering image size",
        ),
    ] = (64, 64)
    kmeans_grayscale: Annotated[
        bool,
        Declared(
            _KMEANS_GRAYSCALE_DESCRIPTION,
            descriptive_name="Cluster on grayscale frames",
        ),
    ] = True
    kmeans_max_candidates: Annotated[
        int | None,
        Declared(
            _KMEANS_MAX_CANDIDATES_DESCRIPTION,
            descriptive_name="Maximum number of candidate frames",
        ),
    ] = 5000
    kmeans_batch_size: Annotated[
        int,
        Declared(
            _KMEANS_BATCH_SIZE_DESCRIPTION, descriptive_name="Clustering batch size"
        ),
    ] = 1024
    kmeans_max_iter: Annotated[
        int,
        Declared(
            _KMEANS_MAX_ITER_DESCRIPTION, descriptive_name="Maximum k-means iterations"
        ),
    ] = 100
    kmeans_n_init: Annotated[
        str | int,
        Declared(
            _KMEANS_N_INIT_DESCRIPTION,
            descriptive_name="Number of k-means initializations",
        ),
    ] = "auto"
    revision: Annotated[
        int,
        IDENTITY_TERM,
        Declared(_REVISION_DESCRIPTION, descriptive_name="Revision number"),
    ] = 0
    parallel_workers: Annotated[
        int | str | None,
        HASH_EXCLUDE,
        Declared(
            _PARALLEL_WORKERS_DESCRIPTION, descriptive_name="Number of parallel cameras"
        ),
    ] = "auto"
    parallel_mode: Annotated[
        ParallelMode,
        HASH_EXCLUDE,
        Declared(
            _PARALLEL_MODE_DESCRIPTION, descriptive_name="Parallel execution mode"
        ),
    ] = "thread"

    @field_validator("n_frames", check_fields=False)
    @classmethod
    def _n_frames_agrees_with_method(
        cls, value: int | None, info: ValidationInfo
    ) -> int | None:
        """Resolved to the default under a sampling method, refused by ``list``."""
        method = _validated_method(info)
        if method == "list" and value is not None:
            message = (
                "n_frames is not read under method 'list', whose listed frames "
                "are what is written. Leave it unset."
            )
            raise ValueError(message)
        if method is not None and method != "list" and value is None:
            return DEFAULT_FRAMES_PER_CAMERA
        return value

    @field_validator("frames", check_fields=False)
    @classmethod
    def _frames_agree_with_method(
        cls, value: tuple[EntryFrames, ...] | None, info: ValidationInfo
    ) -> tuple[EntryFrames, ...] | None:
        """Required by ``list`` and refused by the others; normalized when given."""
        method = _validated_method(info)
        if method is None:
            return value
        if method != "list":
            if value is not None:
                message = (
                    f"frames is read only under method 'list', and method "
                    f"{method!r} chooses its own frames. Set method to 'list', "
                    f"or leave frames unset."
                )
                raise ValueError(message)
            return value
        if not value:
            message = (
                "method 'list' needs frames: each entry to extract, with the "
                "frame indices to write for it."
            )
            raise ValueError(message)
        return normalized_frames(value, field="frames")

    @field_validator("exclude", mode="before", check_fields=False)
    @classmethod
    def _exclude_drops_empty_items(cls, value: object) -> object:
        """Drop each item that names an entry and no frames."""
        return without_empty_items(value)

    @field_validator("exclude", check_fields=False)
    @classmethod
    def _exclude_agrees_with_method(
        cls, value: tuple[EntryFrames, ...] | None, info: ValidationInfo
    ) -> tuple[EntryFrames, ...] | None:
        """Refused by ``list``. Otherwise normalized, and ``None`` when empty."""
        if value is None:
            return None
        if _validated_method(info) == "list":
            message = (
                "exclude is not read under method 'list', which writes exactly "
                "the listed frames. Leave the excluded frames out of frames, and "
                "leave exclude unset."
            )
            raise ValueError(message)
        return normalized_frames(value, field="exclude") or None

    @field_validator("exclude_spacing", check_fields=False)
    @classmethod
    def _spacing_needs_exclude(cls, value: int, info: ValidationInfo) -> int:
        """Refused above 0 when ``exclude`` was validated as unset.

        ``info.data`` omits a refused ``exclude`` and one that a subclass
        removed, and either passes. A refused ``exclude`` is then reported
        alone, and a consumer that supplies ``exclude`` itself accepts a spacing.
        """
        validated: Mapping[str, object] = info.data
        if value > 0 and "exclude" in validated and validated["exclude"] is None:
            message = (
                "exclude_spacing widens exclude, which is unset. Set exclude, or "
                "leave exclude_spacing at 0."
            )
            raise ValueError(message)
        return value

    @field_validator("start_frame", "end_frame", check_fields=False)
    @classmethod
    def _no_range_under_list(
        cls, value: int | None, info: ValidationInfo
    ) -> int | None:
        """A range is a sampling window; listed frames are written where they fall."""
        if value is not None and _validated_method(info) == "list":
            message = (
                f"{info.field_name} is not read under method 'list', whose "
                f"listed frames are written wherever they fall. Leave it unset."
            )
            raise ValueError(message)
        return value


def _source_identity_maps(
    ds: Dataset, entries: Iterable[tuple[str, str]]
) -> tuple[dict[tuple[str, str, str], str], dict[tuple[str, str], str]]:
    """What each camera was cut from: its ordered uuids, and its entry's composition.

    Both are read through the helpers that a tracker's row and the inventory use, so
    every record of an entry's media answers alike. Both are empty for a dataset
    whose media root is ``media`` (rule P6).
    """
    wanted = set(entries)
    return media_uuids_for(ds, wanted), media_compositions_for(ds, wanted)


@dataclass(frozen=True, slots=True)
class _CameraClaim:
    """The claim an execution holds on one camera, which its worker checks to publish.

    Attributes:
        directory: The claimed directory, beside the camera's own.
        marker: This execution's claim on it.
        idle_seconds: How long the claim lasts without a refresh.
    """

    directory: Path
    marker: InflightMarker
    idle_seconds: float


@dataclass(frozen=True, slots=True)
class _ExtractSpec:
    """Picklable unit of work for one (group, sequence, camera) -- process-safe.

    ``exclude_indices`` is ``None`` when the run's ``exclude`` is unset, and
    otherwise the entry's excluded frames, empty for an entry that the exclude
    does not name. ``exclude_entries_ignored`` counts the run's exclude entries
    without a camera in the run. ``indexed`` is true when the frames index holds
    the camera's row for the run and ``seq_dir`` exists: the only state in which
    the camera is done. ``replaced`` says why such a camera fails: its video is not the
    one that its frames were extracted from. It is empty for every other camera.
    ``claim`` is the execution's claim on the camera, which the
    worker checks before it publishes the frames; ``None`` for a camera no claim
    covers.
    """

    group: str
    sequence: str
    camera: str
    video_paths: tuple[Path, ...]
    facts: tuple[MediaFacts, ...]
    windows: tuple[StoreWindow | None, ...]
    video_uuids: str
    media_composition: str
    seq_dir: Path
    run_id: str
    params_hash: str
    n_frames: int | None
    method: str
    frame_indices: tuple[int, ...] | None
    exclude_indices: tuple[int, ...] | None
    exclude_spacing: int
    exclude_entries_ignored: int
    n_media_frames: int | None
    start_frame: int | None
    end_frame: int | None
    candidate_step: int
    crop: tuple[int, int, int, int] | None
    random_state: int
    kmeans_resize: tuple[int, int]
    kmeans_grayscale: bool
    kmeans_max_candidates: int | None
    kmeans_batch_size: int
    kmeans_max_iter: int
    kmeans_n_init: str | int
    overwrite: bool
    indexed: bool
    replaced: str = ""
    claim: _CameraClaim | None = None


def _spec_label(spec: _ExtractSpec) -> str:
    """Display label for a work spec, camera-qualified for a multi-camera entry."""
    return entry_label((spec.group, spec.sequence, spec.camera))


@dataclass(frozen=True, slots=True)
class _Extracted:
    """A camera whose frames were written, with its index row."""

    row: FramesIndexRow


@dataclass(frozen=True, slots=True)
class _Skipped:
    """A camera left as it was, and why."""

    reason: str


@dataclass(frozen=True, slots=True)
class _Failed:
    """A camera whose extraction raised, by the error's type name and message."""

    error_type: str
    message: str


@dataclass(frozen=True, slots=True)
class _Lost:
    """A camera whose claim another process took, so its frames were not published."""


type _Outcome = _Extracted | _Skipped | _Failed | _Lost
"""What the worker returns for one camera. Each member pickles, for process mode."""


class FrameExtractionFailed(RuntimeError):
    """One or more cameras of an entry raised while their frames were extracted.

    The message names each failed camera with its error's type and message. The
    run records the entry as lost after every camera has run. The entry's
    cameras that succeeded are still indexed.
    """


def _discard_output(spec: _ExtractSpec) -> None:
    """Remove a camera's directory and its staging directory, whatever they hold."""
    shutil.rmtree(spec.seq_dir, ignore_errors=True)
    shutil.rmtree(staging_path(spec.seq_dir), ignore_errors=True)


def _claim_held(spec: _ExtractSpec) -> bool:
    """Whether this process still holds *spec*'s camera, from its claim on disk."""
    if spec.claim is None:
        return True
    try:
        require_claim(spec.claim.directory, spec.claim.marker, spec.claim.idle_seconds)
    except ClaimLost:
        return False
    return True


def _extract_one(spec: _ExtractSpec) -> _Outcome:
    """Extract one (group, sequence, camera), and return its outcome.

    It is module-scope and its outcome pickles, which process mode requires. A
    camera whose row the index holds is skipped, or fails with its frames kept when
    its video was replaced since. Any other directory of the
    camera, whole or partial, is a leftover of a run that stopped, and is
    removed first. The frames are written to a staging directory beside
    ``seq_dir`` and renamed into place when complete, so ``seq_dir`` exists only
    whole. The camera's claim is checked before anything of the camera is
    removed, before the failure path removes it, and just before the rename. A
    camera another process took is left to it, with every directory it holds,
    and returned as lost.

    An error is returned as a :class:`_Failed`, which the caller records against
    the entry. A camera that failed to extract leaves no directory. The next run then
    extracts the camera again. Manifest path-rewriting (which needs the Dataset) and
    the index row are the caller's.
    """
    seq_dir = spec.seq_dir
    if spec.indexed:
        # Reached only with overwrite=False: `_refuse_to_overwrite` has already
        # raised for the other case, before any worker started.
        if spec.replaced:
            return _Failed(error_type="SourceVideoReplaced", message=spec.replaced)
        return _Skipped("indexed, overwrite=False")
    if not _claim_held(spec):
        return _Lost()
    _discard_output(spec)
    staged = staging_path(seq_dir)

    kmeans_kw = dict(
        kmeans_resize=spec.kmeans_resize,
        kmeans_grayscale=spec.kmeans_grayscale,
        kmeans_max_candidates=spec.kmeans_max_candidates,
        kmeans_batch_size=spec.kmeans_batch_size,
        kmeans_max_iter=spec.kmeans_max_iter,
        kmeans_n_init=spec.kmeans_n_init,
    )
    excluded = (
        None
        if spec.exclude_indices is None
        else Exclusion(
            spec.exclude_indices, spec.exclude_spacing, spec.exclude_entries_ignored
        )
    )
    try:
        if len(spec.video_paths) == 1:
            # No facts for a join, which has no index row: the reader probes it.
            result = _extract_frames(
                video_path=spec.video_paths[0],
                n_frames=spec.n_frames,
                method=spec.method,
                start_frame=spec.start_frame,
                end_frame=spec.end_frame,
                candidate_step=spec.candidate_step,
                crop=spec.crop,
                random_state=spec.random_state,
                run_id=spec.run_id,
                output_dir=staged,
                facts=spec.facts[0] if spec.facts else None,
                frame_indices=spec.frame_indices,
                excluded=excluded,
                window=spec.windows[0],
                **kmeans_kw,
            )
        else:
            result = _extract_frames_multi(
                video_paths=list(spec.video_paths),
                n_frames=spec.n_frames,
                method=spec.method,
                start_frame=spec.start_frame,
                end_frame=spec.end_frame,
                candidate_step=spec.candidate_step,
                crop=spec.crop,
                random_state=spec.random_state,
                run_id=spec.run_id,
                output_dir=staged,
                facts=list(spec.facts),
                frame_indices=spec.frame_indices,
                excluded=excluded,
                windows=list(spec.windows),
                **kmeans_kw,
            )
        if spec.claim is not None:
            require_claim(
                spec.claim.directory, spec.claim.marker, spec.claim.idle_seconds
            )
        _ = staged.rename(seq_dir)
    except ClaimLost:
        # The camera is its taker's, whose directories this one does not remove.
        return _Lost()
    except Exception as exc:
        if not _claim_held(spec):
            return _Lost()
        # Both directories were absent on entry, so they hold only this
        # attempt's frames.
        _discard_output(spec)
        return _Failed(error_type=type(exc).__name__, message=str(exc))

    return _Extracted(
        FramesIndexRow(
            run_id=spec.run_id,
            method=spec.method,
            group=spec.group,
            sequence=spec.sequence,
            camera=spec.camera,
            abs_path=seq_dir,
            n_frames_extracted=result.n_extracted,
            n_frames_requested=result.n_requested,
            video_abs_path=str(spec.video_paths[0])
            if len(spec.video_paths) == 1
            else json.dumps([str(p) for p in spec.video_paths]),
            params_hash=spec.params_hash,
            video_uuids=spec.video_uuids,
            media_composition=spec.media_composition,
        )
    )


def _lost_entry_message(failed: Sequence[tuple[str, _Failed]]) -> str:
    """Name each failed camera of one entry with its error, by camera label."""
    named = "; ".join(
        f"{label}: {failure.error_type}: {failure.message}"
        for label, failure in sorted(failed, key=lambda item: item[0])
    )
    return f"frame extraction failed for {len(failed)} camera(s): {named}"


def _relative_video_paths(ds: Dataset, stored: str) -> str:
    """Make a ``video_abs_path`` cell dataset-root-relative, keeping its shape.

    The cell is a JSON array for a multi-clip camera and a bare path otherwise.
    That encoding is **not** changed here: no production code parses it, so a
    second spelling would be pure cost, and adding one would mean an index could
    hold two forms of the same answer -- the shape this program keeps arguing
    against. Only the paths inside it move.
    """
    if not stored:
        return stored
    if not stored.startswith("["):
        return ds.relative_to_root(Path(stored))
    try:
        parsed: object = json.loads(stored)
    except ValueError:
        return stored
    if not isinstance(parsed, list):
        return stored
    listed: list[object] = parsed
    return json.dumps([ds.relative_to_root(Path(str(item))) for item in listed])


def _rewrite_manifest(ds: Dataset, seq_dir: Path) -> None:
    """Rewrite run_info.json with dataset-relative paths for portability."""
    manifest_path = seq_dir / "run_info.json"
    if not manifest_path.exists():
        return
    try:
        mdata = json.loads(manifest_path.read_text())
        mdata["output_dir"] = ds.relative_to_root(seq_dir)
        if "manifest_path" in mdata:
            mdata["manifest_path"] = ds.relative_to_root(manifest_path)
        if "video_path" in mdata:
            mdata["video_path"] = ds.relative_to_root(Path(mdata["video_path"]))
        manifest_path.write_text(json.dumps(mdata, indent=2))
    except Exception as exc:
        print(
            f"[extract_frames] manifest rewrite failed for {seq_dir}: {exc}",
            file=sys.stderr,
        )


def _indexed_cameras(
    ds: Dataset, method: ExtractionMethod, run_id: str
) -> dict[CameraEntry, str]:
    """The ``video_uuids`` of every row the index holds for a run, by camera."""
    path = frames_index_path(ds, method)
    if not path.exists():
        return {}
    return {
        (row["group"], row["sequence"], row["camera"]): row["video_uuids"]
        for row in index_records(frames_index(path).read())
        if row["run_id"] == run_id
    }


def _replaced_message(spec: _ExtractSpec) -> str:
    """Why *spec*'s camera fails, and how to extract its current video."""
    again = "set a new `revision`"
    if spec.facts and not reads_current_media(
        spec.video_paths, spec.facts, spec.video_uuids
    ):
        again = "transcode it again, because its transcode is of another video, then "
        again += "set a new `revision`"
    return (
        "its video was replaced after these frames were extracted. The frames are "
        "kept, because annotations reference them by path. To extract the current "
        f"video, {again}, which makes a new run"
    )


def _mark_indexed(
    specs: Sequence[_ExtractSpec], indexed: Mapping[CameraEntry, str]
) -> list[_ExtractSpec]:
    """Return *specs* with ``indexed`` and ``replaced`` set from the index's rows.

    A camera is indexed when the index names it and its directory exists. Its
    video is compared by the camera's own uuids, because the composition of the
    entry also changes with the videos of its other cameras.
    """
    marked: list[_ExtractSpec] = []
    for spec in specs:
        recorded = indexed.get((spec.group, spec.sequence, spec.camera))
        done = recorded is not None and spec.seq_dir.exists()
        replaced = done and compositions_disagree(recorded or "", spec.video_uuids)
        marked.append(
            dataclasses.replace(
                spec,
                indexed=done,
                replaced=_replaced_message(spec) if replaced else "",
            )
        )
    return marked


def _remove_unindexed_output(
    specs: Sequence[_ExtractSpec], indexed: Collection[Path]
) -> None:
    """Remove each camera's output that no index row names and this run holds.

    Called once no worker is running, so a camera that finished after a stop is
    removed with the cameras that were cut off. A camera another process took
    holds its taker's output, which stays, whether or not a worker of this run
    reached it.
    """
    for spec in specs:
        if spec.seq_dir not in indexed and _claim_held(spec):
            _discard_output(spec)


def _remove_empty_entry_directories(specs: Sequence[_ExtractSpec]) -> None:
    """Remove the directory of each multi-camera entry that holds nothing."""
    for spec in specs:
        if spec.camera:
            with contextlib.suppress(OSError):
                spec.seq_dir.parent.rmdir()


def resolve_max_workers(parallel_workers: int | str | None) -> int:
    """Return the extraction's worker count: ``auto`` is the usable processors, at most 8."""
    if parallel_workers == "auto":
        return min(host_cpus(), 8)
    try:
        n = int(parallel_workers)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 1
    return n if n > 1 else 1


class AnnotatedFramesWouldBeDestroyed(RuntimeError):
    """``overwrite=True`` would remove a frame set an annotation may reference."""


def _refuse_to_overwrite(specs: Sequence[_ExtractSpec]) -> None:
    """Refuse to re-extract over a directory that already holds frames.

    Rule P4's first carve-out. ``overwrite`` is ``HASH_EXCLUDE``, so it does not
    reach the identifier -- meaning ``overwrite=True`` removed the *same*
    directory ``AnnotationFrame.image_path`` names, on Dolt-tracked rows carrying
    keypoint annotation labor, recoverable only by re-annotating.

    Unconditional, and that is the point. Mosaic cannot ask whether a frame set
    carries annotations: it imports no control plane and queries no Dolt. A
    marker file written by the control plane would fail *open* -- an absent
    marker is indistinguishable from a control plane that never wrote one -- and
    failing open on human labor is the one direction P4 forbids. Refusing every
    overwrite is stronger, needs no cross-repo contract, and costs only an
    operation that was never useful: re-extracting into a directory whose
    contents nothing describes.

    Only a camera whose row the index holds counts. A directory without a row
    was never registered, so no annotation names it, and the run extracts it
    again.

    A deliberate new selection is a new run, through ``revision``.

    Raised before any worker starts, naming every conflict at once. Raising
    inside ``_extract_one`` would abort partway with some sequences extracted and
    the index carrying rows for them -- a half-applied run whose report is a
    traceback.
    """
    occupied = sorted(
        {str(spec.seq_dir) for spec in specs if spec.overwrite and spec.indexed}
    )
    if not occupied:
        return
    listed = "\n  ".join(occupied)
    message = (
        f"overwrite=True would remove {len(occupied)} existing frame "
        f"directory(ies):\n  {listed}\n"
        f"Annotations reference these images by path, and mosaic cannot tell "
        f"whether any exist. Extract a new selection instead by bumping "
        f"`revision`, which mints a new run and leaves these in place."
    )
    raise AnnotatedFramesWouldBeDestroyed(message)


class ListedFramesRefused(ValueError):
    """A ``list`` extraction names frames or entries the run cannot write.

    An exclude whose frames fall past the end of a camera's media is refused
    with it. So are listed and excluded frames of a camera with a clip whose
    frames were never counted.
    """


_SHOWN_PER_CAMERA: Final = 5
"""How many out-of-range indices a refusal names per camera."""

type _FrameListField = Literal["frames", "exclude"]
"""A parameter that lists frame indices per entry."""


def _refuse_out_of_range(
    specs: Sequence[_ExtractSpec], *, field: _FrameListField
) -> None:
    """Refuse the indices of *field* that a camera's media does not contain.

    *field* names the parameter that the indices came from, and the refusal
    names it too.

    Checked against each camera's
    :attr:`~mosaic.core.dataset.ResolvedMedia.frame_count`, which is the length
    the reader indexes and the length ``export-joined`` verifies a join against.
    A camera without one, because a clip's frames were never counted, has no
    length to check against and is refused. A camera that *field* lists no
    index of needs none. Raised before any worker starts, for the reason
    :func:`_refuse_to_overwrite` gives: a worker's failure loses its entry and
    the run continues. A wrong listed index would otherwise leave that camera
    with no frames and no refusal. An excluded index past the end means the
    excluded set was cut from another arrangement of the media.
    """
    problems: list[str] = []
    uncounted: list[str] = []
    for spec in specs:
        indices = spec.frame_indices if field == "frames" else spec.exclude_indices
        if not indices:
            continue
        if spec.n_media_frames is None:
            uncounted.append(_spec_label(spec))
            continue
        past = [index for index in indices if index >= spec.n_media_frames]
        if not past:
            continue
        shown = ", ".join(str(index) for index in past[:_SHOWN_PER_CAMERA])
        rest = len(past) - _SHOWN_PER_CAMERA
        more = f" and {rest} more" if rest > 0 else ""
        problems.append(
            f"{_spec_label(spec)} has {spec.n_media_frames} frames (0 to "
            f"{spec.n_media_frames - 1}); {field} {shown}{more} fall past its end"
        )
    if uncounted:
        listed = "\n  ".join(uncounted)
        message = (
            f"{len(uncounted)} camera(s) have {field} indices and a clip with no "
            f"counted frames, so their length is unknown:\n"
            f"  {listed}\n"
            f"Run 'mosaic reprobe-media --apply' to measure the clips."
        )
        raise ListedFramesRefused(message)
    if not problems:
        return
    listed = "\n  ".join(problems)
    message = (
        f"{len(problems)} camera(s) have {field} indices their media does not hold:\n"
        f"  {listed}\n"
        f"Indices count from 0 across a recording's clips in order, as its "
        f"tracks' frame column does."
    )
    raise ListedFramesRefused(message)


def _refuse_unjoined(ds: Dataset, media_scope: Sequence[ResolvedScopeEntry]) -> None:
    """Refuse every camera whose clips need a join that cannot be read.

    ``MultiVideoReader`` refuses clips whose frame rates disagree, and stays
    strict; such a recording is read through its ``export-joined`` file.
    Building one is minutes of I/O and belongs to that op, so a missing join is
    refused here, every camera at once, before any worker starts.
    """
    missing = missing_joins(ds, media_scope, asker="extract-frames")
    if not missing:
        return
    reasons = "\n".join(join.reason for join in missing)
    message = (
        f"{len(missing)} camera(s) have clips at different frame rates and no "
        f"join to read them through:\n{reasons}"
    )
    raise JoinedExportMissingError(message)


def listed_entries(
    listed: Mapping[Entry, tuple[int, ...]], scoped: list[Entry] | None
) -> tuple[list[Entry], int]:
    """Return the entries a ``list`` run extracts, and how many scoped entries it skips.

    The list chooses the entries and the scope can only narrow them. An unset
    scope covers every listed entry; a scope naming some entries covers those it
    shares with the list, and one sharing none is refused rather than run over
    nothing, because the two were built for different entries. A scope that
    names no entry at all is the empty scope every method treats the same way.

    Args:
        listed: The listed frame indices, by entry.
        scoped: The entries the run's scope names, or ``None`` for an unset scope.

    Returns:
        The entries, sorted, and the count of scoped entries the list lacks.

    Raises:
        ListedFramesRefused: If the scope names entries and the list shares none.
    """
    if scoped is None:
        return sorted(listed), 0
    kept = sorted(set(scoped) & set(listed))
    if scoped and not kept:
        named = ", ".join(f"({group}, {sequence})" for group, sequence in scoped)
        message = (
            f"The scope names {named}, and frames lists none of them. The list "
            f"chooses the entries and the scope can only narrow it."
        )
        raise ListedFramesRefused(message)
    return kept, len(set(scoped) - set(listed))


def _refuse_listed_without_media(
    entries: Sequence[Entry], media_scope: Sequence[ResolvedScopeEntry]
) -> None:
    """Refuse listed entries the dataset has no media for, naming each one."""
    resolved = {(entry.group, entry.sequence) for entry in media_scope}
    absent = [entry for entry in entries if entry not in resolved]
    if not absent:
        return
    named = ", ".join(f"({group}, {sequence})" for group, sequence in absent)
    message = (
        f"frames lists {named}, which this dataset holds no media for. Check "
        f"the group and sequence names against the media index."
    )
    raise ListedFramesRefused(message)


def _entry_frames_payload(items: tuple[EntryFrames, ...]) -> list[list[object]]:
    """One ``[group, sequence, [indices]]`` item per entry, in the order given."""
    return [[item.group, item.sequence, list(item.indices)] for item in items]


def frames_identity_payload(params: ExtractFramesParams) -> dict[str, object]:
    """What an extraction identifier is hashed from, and what ``run_params.json`` holds.

    ``identity_dump()``, plus the four ``IDENTITY_TERM`` terms that name a run
    when they are set: ``_revision`` when non-zero, ``_frames`` under ``list``,
    and ``_exclude`` with ``_exclude_spacing`` when ``exclude`` is set. Each is
    added only when set, the omit-when-absent rule ``compute_run_id`` applies to
    ``_tracks`` and ``_scope_entries``, because ``json.dumps(sort_keys=True)``
    digests an absent key differently from a key whose value is empty. So a run
    of either sampling method at revision 0 without an exclude hashes exactly
    what it always did.

    ``_frames`` and ``_exclude`` are the lists as the params validators
    normalized them, with entries in order and each entry's indices sorted and
    unique. The same frames listed another way therefore name the same run. An
    exclude entry without a camera in the run still enters.
    """
    payload = params.identity_dump()
    if params.revision:
        payload["_revision"] = int(params.revision)
    if params.frames is not None:
        payload["_frames"] = _entry_frames_payload(params.frames)
    if params.exclude is not None:
        payload["_exclude"] = _entry_frames_payload(params.exclude)
        payload["_exclude_spacing"] = int(params.exclude_spacing)
    return payload


def frames_run_id(method: ExtractionMethod, params: ExtractFramesParams) -> str:
    """Mint an extraction run identifier. **Frozen -- do not change this.**

    Deliberately does *not* call ``op_run_id``, and deliberately carries no
    version segment. This is the only mosaic identifier pinned outside mosaic:
    ``mosaic-api`` writes it to ``AnnotationFrame.run_id``, a Dolt-tracked
    column, *and embeds it mid-string* in ``image_path`` on rows carrying
    keypoint annotation labor, where ``image_path`` is additionally a restorable
    value column -- and it discovers runs by reading this directory name off
    disk. Moving it orphans every annotated frame path, recoverable only by
    re-annotating.

    Frozen in algorithm, digest width **and payload**: adding a field to
    ``ExtractFramesParams`` that reaches ``identity_dump()`` moves it just as
    surely as changing the format would. A deliberate new selection is expressed
    through ``revision``, never by re-minting this.

    ``ExtractFramesOp.version`` stays declared -- ``list_ops`` and ``describe_op``
    read it -- but it is provenance here, not identity.

    **``revision``, ``frames``, ``exclude`` and ``exclude_spacing`` are the
    four terms that may enter, and only when set**
    (:func:`frames_identity_payload`), ``exclude_spacing`` only beside an
    ``exclude``. All four are ``IDENTITY_TERM``, so ``identity_dump()`` never
    carries them, and each is added only when set. So revision 0 of either
    sampling method without an exclude reproduces every identifier on every
    dataset in existence, byte for byte, and the golden corpus proves it rather
    than this docstring asserting it. A ``list`` run is named by its frames, and
    a run with an exclude by its exclude and spacing. Each is a new identifier
    and moves none.
    """
    return f"{method}-{hash_params(frames_identity_payload(params))}"


_EXTRACT_IDLE_SECONDS: Final = 600.0
"""How long an execution's claim on a camera lasts without a refresh."""


def _claim_key(spec: _ExtractSpec) -> str:
    """Where an execution claims one camera, beside the camera's own directory."""
    return frames_claim_key(spec.group, spec.sequence, spec.camera)


def _state_expected_cameras(
    ds: Dataset,
    ctx: JobContext,
    run_id: str,
    method: ExtractionMethod,
    cameras: Sequence[Entry | CameraEntry],
) -> None:
    """State the cameras a run owes, and the frames index and run they are judged in.

    A batch of one records *cameras*; a split batch's definer wrote its record
    already, and the run adopts it. A run in a batch declares the method's frames
    index and the run as the pair its cameras are judged in, camera by camera. A run
    outside a batch states nothing and writes no event.
    """
    pair = (frames_index_path(ds, method), run_id)
    ctx.state_entries(cameras, [pair], families={pair: FramesIndexRow})


def _run_extract_frames(
    ds: Dataset,
    p: ExtractFramesParams,
    scope: ResolvedScope,
    overwrite: bool,
    ctx: JobContext,
) -> str:
    """Extraction body executed inside a job_context (the op's payload)."""
    params_hash = hash_params(p.identity_dump())
    # Through the op's plan_identity, so this run is named in one place.
    run_id = ExtractFramesOp().plan_identity(ds, p, scope).run_id
    ctx.set_run_id(run_id)
    run_root = frames_run_root(ds, p.method, run_id)

    listed = frames_by_entry(p.frames)
    skipped = 0
    entries = scope.op_entries
    if listed is not None:
        entries, skipped = listed_entries(listed, entries)

    shared: dict[Entry, FileNotFoundError] = {}
    media_scope = ds.resolve_media_scope(entries, shared=shared)
    if listed is not None and entries is not None:
        named = [entry for entry in entries if entry not in shared]
        _refuse_listed_without_media(named, media_scope)
    lost_names = shared_key_failures(shared)
    record_unresolved(ctx, lost_names)
    if not media_scope and lost_names:
        _state_expected_cameras(ds, ctx, run_id, p.method, sorted(shared))
        keys = ", ".join(failure.key for failure in lost_names)
        message = (
            f"[extract_frames:{p.method}] every entry in scope was lost, so "
            f"run_id={run_id} extracted no frames: {keys}. The per-entry errors are "
            "in this attempt's run-log."
        )
        raise AllEntriesFailed(message)
    if not media_scope:
        print(
            "[extract_frames] No media entries match the given scope.", file=sys.stderr
        )
        _state_expected_cameras(ds, ctx, run_id, p.method, [])
        return run_id
    _refuse_unjoined(ds, media_scope)

    # An exclude may name more entries than this run covers. Each entry without
    # a camera here is ignored, and every camera's sampling record counts them.
    excluded = frames_by_entry(p.exclude)
    ignored = 0
    if excluded is not None:
        covered = {(entry.group, entry.sequence) for entry in media_scope}
        ignored = len(excluded.keys() - covered)
        print(
            f"[extract_frames] {ignored} of {len(excluded)} exclude entries have "
            f"no camera in this run and are ignored"
        )

    # Build picklable per-(group, sequence, camera) work specs (temporal chunks
    # of one camera merged). resolve_media_scope yields one entry per camera, so
    # the cameras of a synchronized recording run independently rather than as
    # one concatenated timeline; it also routes each entry by its transcode
    # verdict, so a required-but-unlinked entry raises (fail loud) rather than
    # opening a defective original, and a routed entry carries the analysis
    # derivative's facts.
    # Resolved once for the whole scope rather than per entry: one media-index
    # read and one pass per source root, where a per-entry lookup would re-read
    # both files for every camera.
    source_uids, source_compositions = _source_identity_maps(
        ds, [(entry.group, entry.sequence) for entry in media_scope]
    )
    specs: list[_ExtractSpec] = []
    for entry in media_scope:
        group, sequence, camera, resolved = (
            entry.group,
            entry.sequence,
            entry.camera,
            entry.resolved,
        )
        # A camera whose clips differ in frame rate is read through its join,
        # which holds the same frames on one timeline; _refuse_unjoined has
        # already refused any camera without one.
        joined = join_to_read(ds, entry, asker="extract-frames")
        paths = (joined,) if joined is not None else tuple(resolved.paths)
        facts = () if joined is not None else tuple(resolved.facts)
        windows = (None,) if joined is not None else tuple(resolved.windows)
        # A named camera has its own subdir, so the cameras of a recording never
        # collide. Media without a camera keeps the flat layout, a store that is
        # the only camera of its entry included.
        seq_dir = entry_camera_path(run_root, group, sequence, camera)
        specs.append(
            _ExtractSpec(
                group=group,
                sequence=sequence,
                camera=camera,
                video_paths=paths,
                facts=facts,
                windows=windows,
                video_uuids=source_uids.get((group, sequence, camera), ""),
                media_composition=source_compositions.get((group, sequence), ""),
                seq_dir=seq_dir,
                run_id=run_id,
                params_hash=params_hash,
                n_frames=p.n_frames,
                method=p.method,
                frame_indices=None if listed is None else listed[(group, sequence)],
                exclude_indices=None
                if excluded is None
                else excluded.get((group, sequence), ()),
                exclude_spacing=int(p.exclude_spacing),
                exclude_entries_ignored=ignored,
                n_media_frames=resolved.frame_count,
                start_frame=p.start_frame,
                end_frame=p.end_frame,
                candidate_step=int(p.candidate_step),
                crop=p.crop,
                random_state=int(p.random_state),
                kmeans_resize=p.kmeans_resize,
                kmeans_grayscale=p.kmeans_grayscale,
                kmeans_max_candidates=p.kmeans_max_candidates,
                kmeans_batch_size=int(p.kmeans_batch_size),
                kmeans_max_iter=int(p.kmeans_max_iter),
                kmeans_n_init=p.kmeans_n_init,
                overwrite=overwrite,
                indexed=False,
            )
        )

    specs = _mark_indexed(specs, _indexed_cameras(ds, p.method, run_id))
    # A camera whose video was replaced fails alone and extracts nothing, so its
    # current length refuses no other camera.
    extractable = [spec for spec in specs if not spec.replaced]
    _refuse_out_of_range(extractable, field="frames")
    _refuse_out_of_range(extractable, field="exclude")
    _refuse_to_overwrite(specs)
    owed: list[Entry | CameraEntry] = [
        (spec.group, spec.sequence, spec.camera)
        if spec.camera
        else (spec.group, spec.sequence)
        for spec in specs
    ]
    # An entry lost for its key is owed too, once: its owner can share its label.
    owed = list(dict.fromkeys((*owed, *sorted(shared))))
    _state_expected_cameras(ds, ctx, run_id, p.method, owed)

    # Created only once every refusal has passed, so a refused run leaves no
    # run directory for a scan of the frames root to list as a run with none.
    run_root.mkdir(parents=True, exist_ok=True)
    # Two executions of one run harm each other only on a camera both cover:
    # each removes what the other has written and not yet indexed. A camera is
    # claimed before it is touched, and one another live execution holds is left
    # to it, so executions over other cameras of the run go on side by side.
    with contextlib.ExitStack() as stack:
        # Registered first, so it runs once the claims are released.
        stack.callback(_remove_empty_entry_directories, specs)
        held = stack.enter_context(
            held_entries(
                ds,
                ctx,
                run_root,
                [_claim_key(spec) for spec in specs],
                kind=ExtractFramesOp.kind,
                idle_seconds=_EXTRACT_IDLE_SECONDS,
            )
        )
        left_to_others = [spec for spec in specs if _claim_key(spec) not in held]
        contended = len(left_to_others)
        total = len(specs)
        specs = [
            dataclasses.replace(
                spec,
                claim=_CameraClaim(
                    held[_claim_key(spec)].work_dir,
                    held[_claim_key(spec)].marker,
                    _EXTRACT_IDLE_SECONDS,
                ),
            )
            for spec in specs
            if _claim_key(spec) in held
        ]
        # Read again under the claims: an execution that held a camera until
        # now has indexed it if it finished.
        specs = _mark_indexed(specs, _indexed_cameras(ds, p.method, run_id))
        _refuse_to_overwrite(specs)
        try:
            (run_root / "run_params.json").write_text(
                json.dumps(json_ready(frames_identity_payload(p)), indent=2)
            )
        except Exception as exc:
            print(
                f"[extract_frames:{p.method}] failed to save run_params.json: {exc}",
                file=sys.stderr,
            )

        ctx.set_total(total)
        # A camera another execution holds ends at once, naming its holder. The
        # holder was recorded under the camera's claim key, which is not the
        # camera's own label. The record moves to the label.
        for ended, spec in enumerate(left_to_others, start=1):
            holder = ctx.entry_holders.pop(_claim_key(spec), "")
            if holder:
                ctx.entry_holders[_spec_label(spec)] = holder
            ctx.entry_ended(ended, total, _spec_label(spec), None)
        idx = frames_index(frames_index_path(ds, p.method))
        idx.ensure()
        # The cameras the index names: those it held when the run started, and
        # each one appended since. Everything else this run's specs cover on disk
        # is removed when the run ends.
        indexed: set[Path] = {spec.seq_dir for spec in specs if spec.indexed}
        written = 0
        # The cameras the index names, which the run's finish covers: those it held
        # when the run started and each one this run appends.
        covered: list[tuple[str, str, str]] = [
            (spec.group, spec.sequence, spec.camera) for spec in specs if spec.indexed
        ]
        # By entry key: an entry is attempted when a camera of it was not skipped,
        # and lost when an attempted camera failed.
        attempted: set[str] = set()
        failures: dict[str, list[tuple[str, _Failed]]] = {}

        def _held_by(spec: _ExtractSpec, outcome: _Outcome) -> str:
            """The execution that took *spec*'s camera, when *outcome* says it was."""
            if not isinstance(outcome, _Lost):
                return ""
            return held[_claim_key(spec)].holder

        def _collect(spec: _ExtractSpec, outcome: _Outcome) -> None:
            nonlocal written
            label = _spec_label(spec)
            if isinstance(outcome, _Skipped):
                print(f"[extract_frames] skip {label} ({outcome.reason})")
                return
            if isinstance(outcome, _Lost):
                print(
                    f"[extract_frames] {label} was taken by another process; "
                    "publishing nothing for it"
                )
                return
            key = make_entry_key(spec.group, spec.sequence)
            attempted.add(key)
            if isinstance(outcome, _Failed):
                print(
                    f"[extract_frames] ERROR processing {label}: "
                    f"{outcome.error_type}: {outcome.message}",
                    file=sys.stderr,
                )
                failures.setdefault(key, []).append((label, outcome))
                return
            row = outcome.row
            # _rewrite_manifest needs the absolute seq_dir; store the row with a
            # dataset-root-relative abs_path so the index stays portable.
            #
            # ``video_abs_path`` is made relative the same way and for the same
            # reason. It was the one path cell in this row left absolute, and
            # "frames" is absent from ``_INDEX_PATH_COLUMNS``, so no portability
            # pass ever reached it -- a moved or synced dataset kept a frames
            # index pointing at the old machine's tree. Registering it there
            # instead would not work: those passes do prefix substring
            # replacement with no split support, and this cell is multi-valued
            # for a multi-clip camera. Storing it relative makes it portable by
            # construction. Rows written before this stay absolute and keep
            # resolving, because ``Dataset.resolve_path`` reads both forms and no
            # stored row is rewritten.
            _rewrite_manifest(ds, row.abs_path)
            # The listing the camera's directory holds once the manifest names
            # dataset-relative paths, which reads no frame.
            listing_digest = output_digest(row.abs_path)
            # The row lands as the camera finishes, so a run that stops or dies
            # later keeps this camera.
            idx.append(
                [
                    dataclasses.replace(
                        row,
                        output_digest=listing_digest,
                        abs_path=Path(ds.relative_to_root(row.abs_path)),
                        video_abs_path=_relative_video_paths(ds, row.video_abs_path),
                    )
                ]
            )
            indexed.add(spec.seq_dir)
            covered.append((spec.group, spec.sequence, spec.camera))
            written += 1

        max_workers = resolve_max_workers(p.parallel_workers)
        p_mode = (p.parallel_mode or "thread").lower()
        if p_mode not in {"thread", "process"}:
            p_mode = "thread"

        try:
            if max_workers > 1:
                with (
                    caller_guarded_process_pool(max_workers)
                    if p_mode == "process"
                    else ThreadPoolExecutor(max_workers=max_workers)
                ) as pool:
                    futures = {pool.submit(_extract_one, spec): spec for spec in specs}
                    done = contended
                    for future in as_completed(futures):
                        if ctx.cancel_token.is_cancelled():
                            for f in futures:
                                f.cancel()
                            raise Cancelled()
                        outcome = future.result()
                        done += 1
                        spec = futures[future]
                        ctx.entry_ended(
                            done,
                            total,
                            _spec_label(spec),
                            None,
                            rowed=isinstance(outcome, _Extracted),
                            held_by=_held_by(spec, outcome),
                        )
                        ctx.heartbeat(done)
                        _collect(spec, outcome)
            else:
                for i, spec in enumerate(specs):
                    ctx.check_cancel()
                    key = _spec_label(spec)
                    ctx.progress.on_entry_start(contended + i, total, key)
                    outcome = _extract_one(spec)
                    _collect(spec, outcome)
                    ctx.entry_ended(
                        contended + i + 1,
                        total,
                        key,
                        None,
                        rowed=isinstance(outcome, _Extracted),
                        held_by=_held_by(spec, outcome),
                    )
                    ctx.heartbeat(i + 1)
        finally:
            # Every worker has ended by now, so a camera still writing is not
            # removed from under it. What the run wrote and did not index goes:
            # the cameras that finished after a stop, and the one an interrupt cut
            # off.
            _remove_unindexed_output(specs, indexed)
            if indexed:
                idx.mark_finished(run_id, entries=covered)
            # Raised and caught so that the run-log record of each lost entry
            # includes a traceback, which only an exception being handled has.
            for key in sorted(failures):
                try:
                    raise FrameExtractionFailed(_lost_entry_message(failures[key]))
                except FrameExtractionFailed as exc:
                    ctx.entry_failed(key, exc)
            # Emitted in the `finally`, because a cancelled run keeps its written entries.
            ctx.entries_written(len(attempted) - len(failures))

    # Raised after the `finally`; the successful cameras are indexed already.
    if attempted and failures.keys() == attempted:
        message = (
            f"[extract_frames:{p.method}] every one of {len(attempted)} attempted "
            f"entries lost a camera. run_id={run_id} completed none of them: "
            f"{', '.join(sorted(failures))}. The cameras that succeeded are "
            f"indexed, and the per-entry errors are in this attempt's run-log."
        )
        raise AllEntriesFailed(message)
    unlisted = f"; {skipped} scoped entries list no frames" if skipped else ""
    lost = f"; {len(failures)} entries lost a camera" if failures else ""
    held_by_others = (
        f"; {contended} cameras held by another execution" if contended else ""
    )
    print(
        f"[extract_frames:{p.method}] completed run_id={run_id} "
        f"({written}/{len(specs)} sequences{unlisted}{lost}{held_by_others}) -> {run_root}"
    )
    return run_id


@register_op
class ExtractFramesOp(Op[ExtractFramesParams]):
    """Sample representative video frames as PNGs for annotation."""

    kind = "extract-frames"
    category = "extract"
    domain = "tracking"
    version = "0.1"
    scope_takes = "any"
    scope_camera = "refuses"
    scope_dependent = False
    per_entry = True
    Params = ExtractFramesParams

    def target(self, params: ExtractFramesParams, scope: ResolvedScope) -> str:
        return f"extract-{params.method}"

    def plan_identity(
        self,
        ds: Dataset,
        params: ExtractFramesParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        """What this extraction run will be called.

        Pure in the params -- no dataset read, and nothing to defer. The
        identifier is frozen: mosaic-api embeds it mid-string in the paths of the
        images an annotator works on, so a change here moves work somebody has
        already done.
        """
        return OpIdentity(run_id=frames_run_id(params.method, params))

    def run(
        self,
        ds: Dataset,
        params: ExtractFramesParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        return _run_extract_frames(ds, params, scope, overwrite, ctx)


def extract_frames(
    ds: Dataset,
    params: ExtractFramesParams,
    scope: Scope | None = None,
    *,
    overwrite: bool = False,
    execution_id: str | None = None,
    owner: str = "",
    track: bool = True,
    progress_callback: "ProgressCallback | None" = None,
    cancel_token: CancelToken | None = None,
) -> str:
    """Extract representative frames from media as a tracked Job-Contract run.

    Ergonomic typed front door for the ``extract-frames`` tracking op: it
    dispatches *params* via :func:`mosaic.core.pipeline.ops.run_op`, which
    records the attempt, reports per-sequence progress, and supports
    cooperative cancellation. Returns the content ``run_id``.

    *params* is an :class:`ExtractFramesParams`: the method, the frames to list
    or exclude, the k-means knobs, ``revision`` and ``parallel_workers`` /
    ``parallel_mode``. A ``list`` extraction passes
    ``ExtractFramesParams(method="list", frames=(EntryFrames(...), ...))``. The
    list chooses the entries, and *scope* can only narrow it.

    ``exclude`` names frames that ``uniform`` and ``kmeans`` do not write and
    sample around. An entry with no frames is dropped, so the run is the one
    that leaves the entry out. ``exclude_spacing`` also removes the candidates
    at most that many frames from an excluded frame. Every entry of ``exclude``
    enters the run identifier, so narrow it to the entries in scope.

    A mapping of ``(group, sequence)`` to frame indices becomes ``frames`` or
    ``exclude`` through :func:`entry_frames_from_mapping`. Its ``skip_empty``
    option drops an entry with no frames, as the raw items do. Without it an
    entry with no frames is refused.

    *scope* is the selector every other entry point takes, and *overwrite* says
    whether an existing frame set is recomputed. Both reach the op through
    ``run_op`` and neither enters the params. What a run covers and whether it
    recomputes describe the attempt, where the params describe the recipe. The
    remaining arguments are the standard contract knobs
    (``execution_id``/``owner``/``track``/``progress_callback``/``cancel_token``).

    A camera is done once the frames index holds its row, which lands as the
    camera finishes. A run with the same parameters extracts the cameras the
    index does not hold and keeps the others. When the video of an indexed camera
    was replaced since, its entry fails and its frames stay as they are. A new
    ``revision`` extracts the new video beside them. A directory of a camera without a
    row is the leftover of a run that stopped or was killed, and the run
    replaces it, with *overwrite* or without. A run that stops removes the
    cameras it wrote and did not index. A run skips a camera that another
    execution holds, which a killed run's cameras stay until its attempt is
    recorded as ended or its claim expires after 10 minutes.
    """
    return run_op(
        ds,
        "extract-frames",
        params,
        scope=scope,
        overwrite=overwrite,
        execution_id=execution_id,
        owner=owner,
        track=track,
        progress_callback=progress_callback,
        cancel_token=cancel_token,
    )


def _run_files(
    ds: Dataset,
    method: str,
    run_id: str | None,
    group: str | None,
    sequence: str | None,
    pattern: str,
) -> list[tuple[Dataset, Path]]:
    """The files matching *pattern* under each entry directory of a frames run.

    The run's roots are read in lookup order (:func:`frame_run_roots`), and an
    entry directory of an earlier root shadows the same entry's directory in a
    later one. A missing *run_id* takes :func:`latest_frame_run_id`. The search
    descends the optional per-camera subdirectory, which a multi-camera
    recording writes as ``frames/<seq>/<camera>/``.

    Returns:
        Each file, sorted by path, with the dataset whose run root holds it.
    """
    if run_id is None:
        run_id = latest_frame_run_id(ds, method)
        if run_id is None:
            return []
    entry = (
        None
        if group is None and sequence is None
        else make_entry_key(group or "", sequence or "")
    )
    found: list[tuple[Dataset, Path]] = []
    seen: set[str] = set()
    for owner, root in frame_run_roots(ds, method, run_id):
        directories = [
            child
            for child in sorted(root.iterdir())
            if child.is_dir()
            and child.name not in seen
            and (entry is None or child.name == entry)
        ]
        seen.update(child.name for child in directories)
        found.extend(
            (owner, path) for child in directories for path in child.rglob(pattern)
        )
        if entry is None:
            found.extend((owner, path) for path in root.glob(pattern))
    return sorted(found, key=lambda item: item[1])


def get_frame_paths(
    ds: Dataset,
    method: str,
    run_id: str | None = None,
    group: str | None = None,
    sequence: str | None = None,
) -> list[Path]:
    """The extracted frame PNGs of a frames run, read through the dataset's links.

    Args:
        ds: The reading dataset.
        method: Extraction method (``"uniform"``, ``"kmeans"`` or ``"list"``).
        run_id: The run, or ``None`` for the latest: *ds*'s own latest run,
            else the first linked dataset's.
        group: With *sequence*, only the frames of the entry ``(group,
            sequence)``.
        sequence: See *group*.

    Returns:
        The PNG paths, sorted. An entry directory of *ds*'s own run root
        shadows the same entry's in a linked one.
    """
    return [
        path
        for _owner, path in _run_files(ds, method, run_id, group, sequence, "*.png")
    ]


def get_frame_manifests(
    ds: Dataset,
    method: str,
    run_id: str | None = None,
    group: str | None = None,
    sequence: str | None = None,
) -> list[dict[str, object]]:
    """The ``run_info.json`` manifests of a frames run, read through its links.

    Each file record's ``path`` is made absolute against the manifest's
    directory, and a relative ``output_dir`` or ``video_path`` against the
    dataset whose run root holds the manifest.

    Args:
        ds: The reading dataset.
        method: Extraction method (``"uniform"``, ``"kmeans"`` or ``"list"``).
        run_id: The run, or ``None`` for the latest: *ds*'s own latest run,
            else the first linked dataset's.
        group: With *sequence*, only the manifests of the entry ``(group,
            sequence)``.
        sequence: See *group*.

    Returns:
        One manifest per entry camera directory, sorted by path. Each holds
        ``video_path``, ``files``, ``video_meta``, ``selected_frame_indices``
        and the other fields the extraction wrote.
    """
    manifests: list[dict[str, object]] = []
    for owner, manifest_path in _run_files(
        ds, method, run_id, group, sequence, "run_info.json"
    ):
        data = json.loads(manifest_path.read_text())
        manifest_dir = manifest_path.parent
        for f in data.get("files", []):
            if "path" in f:
                relative = manifest_file_path(str(f["path"]))
                f["path"] = str((manifest_dir / relative).resolve())
        if "output_dir" in data:
            od = Path(data["output_dir"])
            if not od.is_absolute():
                data["output_dir"] = str(owner.resolve_path(od))
        if "video_path" in data:
            vp = Path(data["video_path"])
            if not vp.is_absolute():
                data["video_path"] = str(owner.resolve_path(vp))
        manifests.append(data)
    return manifests
