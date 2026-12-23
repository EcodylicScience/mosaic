"""Choose the cameras that a per-entry consumer reads of each resolved entry.

``Dataset.resolve_media_scope`` yields one entry per ``(group, sequence, camera)``,
while a tracker, an ``infer-*`` op and the ``tracks/`` layer they publish into all
address an entry by ``(group, sequence)`` alone. The reducer is in ``core``
because ``core`` may not import ``tracking``. Every consumer that must agree with a
tracker about the cameras that it reads therefore calls this one implementation.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

from mosaic.core.helpers import make_entry_key

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from mosaic_media import MediaProbeError

    from mosaic.core.dataset import ResolvedScopeEntry
    from mosaic.core.entry import Entry
    from mosaic.core.pipeline.entry_cameras import ResolvedEntryMedia

__all__ = [
    "ConsumedMedia",
    "consumed_cameras",
    "first_cameras",
    "one_camera_per_entry",
]

type ConsumedMedia = ResolvedScopeEntry | FileNotFoundError | MediaProbeError
"""An entry's first consumed camera, or the error that explains its absence."""


def one_camera_per_entry(
    kind: str, scope: Sequence[ResolvedScopeEntry], *, report_skipped: bool = True
) -> list[ResolvedScopeEntry]:
    """*scope* with a second camera of an entry dropped, and reported.

    ``Dataset.resolve_media_scope`` yields one entry per
    ``(group, sequence, camera)``. A per-entry working directory is keyed on
    ``(group, sequence)`` with no camera. Two cameras of one sequence therefore
    resolve to one directory. Left as two items, the second reads the first's
    source, records that as a change, recomputes over the first's outputs and
    replaces its index row, on every run. Dropping the second is what stops that,
    and the line on stderr is what stops it being invisible.

    Per-camera output needs the tracks layer to address a camera, and it does
    not. ``tracks_table_path`` names one parquet per
    ``(variant, group, sequence)``, the tracks index holds one row per
    ``(run_id, group, sequence)``, and no registered track schema declares a
    ``camera`` column.

    The kept camera is the one that the trackers and the ``infer-*`` ops read, and
    anything that must agree with them about that camera reduces here too. The
    rule was once written inline in both the tracker loop and the inference
    loop, and only the tracker's copy ran.

    Args:
        kind: The caller's op kind, prefixing each message so it names the op
            the user invoked rather than the shared machinery.
        scope: What ``Dataset.resolve_media_scope`` returned.
        report_skipped: Print the line for each camera dropped. A caller that
            reduces the same scope again later, as a plan does before its run,
            passes ``False`` so the line prints once.

    Returns:
        The entries to work on, in the order they arrived, one per
        ``(group, sequence)``.
    """
    claimed: set[str] = set()
    kept: list[ResolvedScopeEntry] = []
    for entry in scope:
        key = make_entry_key(entry.group, entry.sequence)
        if key in claimed:
            if report_skipped:
                print(
                    f"[{kind}] ({entry.group}, {entry.sequence}) camera "
                    f"{entry.camera or '<unnamed>'} shares one output directory "
                    f"with an earlier camera; skipping it.",
                    file=sys.stderr,
                )
            continue
        claimed.add(key)
        kept.append(entry)
    return kept


def consumed_cameras(
    kind: str,
    resolved: Mapping[Entry, ResolvedEntryMedia],
    *,
    report_skipped: bool,
) -> dict[Entry, ResolvedEntryMedia]:
    """Return the cameras that a per-entry consumer reads of each resolved entry.

    The cameras of every resolved entry reduce together through
    :func:`one_camera_per_entry`, as a tracker reduces its scope, with the
    entries sorted by their keys in *resolved*. Two entries with one entry key
    share one output path. A named entry keeps at most one camera. Each camera
    of a nameless entry is labeled by its first file's stem, and is kept unless
    an earlier camera has the same entry key. Such a label can equal the key of
    another entry.

    Args:
        kind: The consumer's op kind, prefixing each line printed.
        resolved: What :func:`resolve_entry_media` returned.
        report_skipped: Print a line for each camera dropped beside the one read.
            A check made before a run passes ``False``, and a run prints each
            line once.

    Returns:
        Per entry of *resolved*, in its order, the cameras kept, or the error
        that resolving the entry raised. An entry with no camera kept fails with
        a ``FileNotFoundError`` naming the entry of the camera kept under its
        first camera's key.
    """
    cameras = {
        entry: media for entry, media in resolved.items() if isinstance(media, list)
    }
    # A scoped entry is keyed as indexed. Sorted, the scoped entries are in the
    # order of a tracker's read of the media index. An unscoped entry is keyed
    # by its label. Sorting by label can move a nameless entry's camera out of
    # that order.
    read = [(camera, entry) for entry in sorted(cameras) for camera in cameras[entry]]
    kept = {
        make_entry_key(media.group, media.sequence): media
        for media in one_camera_per_entry(
            kind, [camera for camera, _ in read], report_skipped=report_skipped
        )
    }
    owners: dict[str, Entry] = {}
    for camera, entry in read:
        key = make_entry_key(camera.group, camera.sequence)
        if kept[key] is camera:
            owners[key] = entry
    consumed: dict[Entry, ResolvedEntryMedia] = {}
    for entry, media in resolved.items():
        if not isinstance(media, list):
            consumed[entry] = media
            continue
        read_here = [
            camera
            for camera in media
            if kept[make_entry_key(camera.group, camera.sequence)] is camera
        ]
        if read_here:
            consumed[entry] = read_here
            continue
        key = make_entry_key(media[0].group, media[0].sequence)
        message = (
            f"{entry!r} shares the output name {key} with {owners[key]!r}, "
            "which is indexed first"
        )
        consumed[entry] = FileNotFoundError(message)
    return consumed


def first_cameras(
    consumed: Mapping[Entry, ResolvedEntryMedia],
) -> dict[Entry, ConsumedMedia]:
    """Return the first camera of each entry of *consumed*, or its error.

    ``preprocess`` writes one file per entry, from this camera.

    Args:
        consumed: What :func:`consumed_cameras` returned.
    """
    return {
        entry: media[0] if isinstance(media, list) else media
        for entry, media in consumed.items()
    }
