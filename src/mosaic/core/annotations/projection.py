"""Saving a keypoint set, the tag table or a scoring's events as a series revision.

The authoring tool keeps its state somewhere editing is cheap -- a database
with history. What a training run or an analysis reads has to be in the
dataset, and it has to be a *specific version*, so a model or a result can be
tied to exactly what it saw. This is the seam between the two: the caller hands
over the current state, and mosaic writes it as the next revision, or
recognizes that nothing changed and writes nothing.

A keypoint revision holds the full state
(:mod:`mosaic.core.annotations.pose_annotations`) and a COCO Keypoints export
generated from it (:mod:`mosaic.core.annotations.writers.coco`) for the tools
that read COCO. Only the first is the revision's identity. A tag revision holds
the whole tag table (:mod:`mosaic.core.annotations.tag_table`) and nothing
else. A behavior revision holds one scoring's events across its sequences
(:mod:`mosaic.core.annotations.behavior_events`) and the CSV the authoring
store wrote from the same events; only the events are its identity.

mosaic owns the layout under ``labels_raw/<series>/``. The caller chooses no
filename and no revision number. See :mod:`mosaic.core.pipeline.label_series`
for the rule a series follows and why it is not the rule the rest of
``labels_raw`` follows.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.core.annotations.behavior_events import (
    BehaviorEventSet,
    behavior_events_payload,
)
from mosaic.core.annotations.pose_annotations import (
    FrameRecording,
    PoseAnnotationSet,
    PoseFrame,
    pose_annotations_payload,
)
from mosaic.core.annotations.tag_table import TagTable, tag_table_payload
from mosaic.core.annotations.writers.coco import coco_keypoints_payload
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.label_series import TAG_TABLE_KEY, TAGS_SERIES, series_spec
from mosaic.core.pipeline.label_series_index import (
    SeriesRevision,
    write_series_revision,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "COCO_EXPORT_FILENAME",
    "KEYPOINTS_SERIES",
    "anchored_keypoint_set",
    "write_keypoint_set_revision",
    "write_scoring_revision",
    "write_tag_table_revision",
]

KEYPOINTS_SERIES: Final = "keypoints"
"""The series a keypoint annotation set is saved into."""

COCO_EXPORT_FILENAME: Final = series_spec(KEYPOINTS_SERIES).exports[0]
"""The COCO Keypoints export every revision holds beside its saved state."""

_BEHAVIOR_SERIES: Final = "behavior"


def anchored_keypoint_set(
    ds: Dataset, annotations: PoseAnnotationSet
) -> PoseAnnotationSet:
    """*annotations* with every image named relative to *ds*, frames in path order.

    Root-relative is what makes a revision portable. It names the same pinned
    image after the dataset moves, and a reader in another dataset finds it from
    the ``image_root`` the revision's manifest records. An image outside the
    dataset keeps its absolute path, the rule every index follows for a file the
    dataset does not own. Anchoring comes first because a relative path and an
    absolute one can name the same image.

    Each frame records its recording as *ds* declares the frame's group now
    (:func:`_saved_recording`), in place of the recording that it was given.
    """
    frames = sorted(
        (
            replace(
                frame,
                image_path=Path(ds.relative_to_root(annotations.resolve(frame))),
                recording=_saved_recording(ds, frame),
            )
            for frame in annotations.frames
        ),
        key=lambda frame: frame.image_path.as_posix(),
    )
    return replace(annotations, frames=tuple(frames), image_root=ds.base_dir)


def _saved_recording(ds: Dataset, frame: PoseFrame) -> FrameRecording | None:
    """Return the divided recording that *ds* declares *frame*'s group to be.

    A frame of any other group records none, because its sequence is not part of
    a divided recording. A preparation then reads the recording from the
    revision, so a declaration made after a save applies from the next save.
    """
    if not frame.group or ds.recording_kind(frame.group) != "divided":
        return None
    return FrameRecording(
        kind="divided", key=ds.recording_of(frame.group, frame.sequence)
    )


def write_keypoint_set_revision(
    ds: Dataset,
    *,
    set_key: str,
    annotations: PoseAnnotationSet,
    origin: Mapping[str, JsonValue],
    origin_ref: str = "",
) -> SeriesRevision:
    """Save *annotations* as the next revision of *set_key*, unless nothing changed.

    Pass the set's whole state: every frame, finished or not, with its
    ``usable`` sign-off, its group and its sequence, and every object. What a
    training run uses of it is chosen when the run is prepared, so one saved state
    serves every run. Each frame of a group that *ds* declares continuous records
    that divided recording.

    Safe to call whenever a pinned copy is needed -- when a training run is
    submitted, or when the annotations are exported. An unchanged state returns
    the revision already there and writes nothing. The returned revision is what
    a training run should name, so the model is tied to exactly this state.

    Args:
        ds: The dataset the annotated images belong to.
        set_key: What the set is called on disk. One path component, and stable
            across saves: a key that changes starts a new series of revisions.
        annotations: The state to save. Nothing time-dependent may reach it: a
            timestamp would make every save a new revision.
        origin: Provenance from the authoring store, recorded verbatim beside the
            payload. A database commit belongs here, and so does any timestamp.
        origin_ref: A short pointer into *origin* for the index row, such as
            ``"dolt:1a2b3c4d5e"``.

    Returns:
        The revision, and whether this call wrote it. Its ``path`` is the saved
        state; the COCO export sits beside it as :data:`COCO_EXPORT_FILENAME`.

    Raises:
        ValueError: Two frames name one image once anchored.
    """
    spec = series_spec(KEYPOINTS_SERIES)
    anchored = anchored_keypoint_set(ds, annotations)
    return write_series_revision(
        ds,
        series=spec.name,
        key=set_key,
        payload=pose_annotations_payload(anchored),
        exports={COCO_EXPORT_FILENAME: coco_keypoints_payload(anchored)},
        origin=origin,
        n_records=len(anchored.frames),
        origin_ref=origin_ref,
    )


def write_tag_table_revision(
    ds: Dataset,
    *,
    table: TagTable,
    origin: Mapping[str, JsonValue],
    origin_ref: str = "",
    check: Callable[[], None] | None = None,
) -> SeriesRevision:
    """Save *table* as the next tag table revision, unless nothing changed.

    A revision is the whole table, so pass every sequence's tags and every
    individual's rows, not the change. The payload is deterministic, which
    makes an unchanged table an unchanged digest: the existing revision is
    returned and nothing is written.

    Args:
        ds: The dataset the table describes.
        table: The state to save.
        origin: Provenance recorded verbatim beside the payload. It is not
            part of the revision's identity, so a new origin alone writes
            nothing.
        origin_ref: A short pointer into *origin* for the index row.
        check: Called with no argument inside the write's decision, under the
            series index's lock. It raises to refuse the save.

    Returns:
        The revision, and whether this call wrote it.
    """
    return write_series_revision(
        ds,
        series=TAGS_SERIES,
        key=TAG_TABLE_KEY,
        payload=tag_table_payload(table),
        origin=origin,
        n_records=len(table.sequences),
        origin_ref=origin_ref,
        check=check,
    )


def write_scoring_revision(
    ds: Dataset,
    *,
    scoring_key: str,
    events: BehaviorEventSet,
    csv: bytes,
    origin: Mapping[str, JsonValue],
    origin_ref: str = "",
) -> SeriesRevision:
    """Save *events* as the next revision of *scoring_key*, unless nothing changed.

    A revision is one scoring's events across all its sequences, so pass every
    sequence's events, not the change. The payload is deterministic, which makes
    unchanged events an unchanged digest: the existing revision is returned and
    nothing is written. *csv* is written beside the payload as the export
    ``events.csv``. It is not part of the identity, so a changed CSV alone
    writes nothing.

    Args:
        ds: The dataset the scoring's sequences belong to.
        scoring_key: The scoring's id as text, such as ``"7"``. One path
            component, and stable across saves.
        events: The state to save.
        csv: The export the authoring store wrote from *events*.
        origin: Provenance from the authoring store, recorded verbatim beside
            the payload. It is not part of the revision's identity.
        origin_ref: A short pointer into *origin* for the index row.

    Returns:
        The revision, and whether this call wrote it.
    """
    spec = series_spec(_BEHAVIOR_SERIES)
    return write_series_revision(
        ds,
        series=spec.name,
        key=scoring_key,
        payload=behavior_events_payload(events),
        exports={spec.exports[0]: csv},
        origin=origin,
        n_records=sum(len(sequence.events) for sequence in events.sequences),
        origin_ref=origin_ref,
    )
