"""Delete the current store exports of a dataset.

A store export is a copy that ``export-store`` makes of an imgstore for a tool
that reads a video file, and the op makes it again when it is asked for. This
deletes the copies that are current, which
:func:`~mosaic.core.media.prune.prune_media` keeps: an export under the current
export recipe, linked from the store's row or not. Each deletion clears the
store's forward link and drops the export's row together with the file.
Superseded exports stay with ``prune_media``.

Classification is :func:`~mosaic.core.media.prune.reconcile` over the same kind
directory, given the export recipe alone, so a transcode derivative is never a
candidate. Joined exports are not covered.

**What a current export is kept for.** A playback link, which a player reads.
A source that is no longer indexed, or whose store is not on disk, since the
export may be the last copy of the recording. A linked file with no row. An
export linked under another recipe, such as a non-default ``av1_crf``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from mosaic.core.media.facts_columns import (
    derivative_column_for_target,
    media_row_uuid,
    read_link_cell,
)
from mosaic.core.media.prune import (
    DeclineReason,
    PruneEntry,
    clear_links,
    commit_prune,
    live_link_targets,
    modified_after,
    parse_derivative_name,
    reconcile,
    row_identity,
)
from mosaic.core.pipeline.media_index import read_media_index


@dataclass(frozen=True)
class PruneExportsReport:
    """What the run found, and what it did about it."""

    # False when a gate declined to look at all, as on `PruneReport`.
    considered: bool = False
    declined: DeclineReason | None = None
    applied: bool = False
    changed: bool = False
    backups: list[Path] = field(default_factory=list)
    files_deleted: list[Path] = field(default_factory=list)
    rows_dropped: int = 0
    links_cleared: list[str] = field(default_factory=list)
    bytes_reclaimed: int = 0
    held_for_age: int = 0
    export_recipes: dict[str, str] = field(default_factory=dict)
    # The exports the run kept, by the reason for keeping them.
    playback_linked: list[Path] = field(default_factory=list)
    unsourced: list[Path] = field(default_factory=list)
    source_missing: list[Path] = field(default_factory=list)
    unrowed: list[Path] = field(default_factory=list)
    other_recipe: list[Path] = field(default_factory=list)

    def payload(self) -> dict[str, object]:
        """The ``--json`` document: one flat object, no nested optionals."""
        return {
            "considered": self.considered,
            "declined": self.declined or "",
            "applied": self.applied,
            "changed": self.changed,
            "files_deleted_count": len(self.files_deleted),
            "files_deleted": [str(path) for path in self.files_deleted],
            "rows_dropped": self.rows_dropped,
            "bytes_reclaimed": self.bytes_reclaimed,
            "links_cleared": self.links_cleared,
            "held_for_age": self.held_for_age,
            "export_recipes": self.export_recipes,
            "backups": [str(path) for path in self.backups],
            "playback_linked": [str(path) for path in self.playback_linked],
            "unsourced": [str(path) for path in self.unsourced],
            "source_missing": [str(path) for path in self.source_missing],
            "unrowed": [str(path) for path in self.unrowed],
            "other_recipe": [str(path) for path in self.other_recipe],
        }


def declined_exports_report(reason: DeclineReason) -> PruneExportsReport:
    """A report for a run that a gate stopped before it read anything."""
    return PruneExportsReport(considered=False, declined=reason)


def prune_exports(
    originals_index_path: Path,
    *,
    derivative_index_path: Path,
    media_root: Path,
    transcode_root: Path,
    base_directory: Path,
    export_recipes: Mapping[str, str],
    source_path: Callable[[str], Path],
    apply: bool,
    min_age_hours: float = 24.0,
    now: datetime | None = None,
) -> PruneExportsReport:
    """Delete the current store exports, with their links and rows.

    *export_recipes* maps a target to the recipe hash an export would produce
    today. *source_path* resolves an originals row's ``abs_path`` cell, under the
    dataset's path map. *now* is injectable so the age window can be tested
    without sleeping.

    Dry-run unless *apply*, and a run with nothing to delete writes nothing. A
    caller that applies holds the dataset lock around the whole call, as
    :meth:`~mosaic.core.dataset.Dataset.prune_exports` does. The writes and their
    order are :func:`~mosaic.core.media.prune.commit_prune`'s: a run interrupted
    between them leaves an unlinked current export, which the next run deletes.
    """
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(hours=min_age_hours)
    originals = [dict(row) for row in read_media_index(originals_index_path)]
    derivative_rows = [dict(row) for row in read_media_index(derivative_index_path)]
    entries = reconcile(
        originals=originals,
        derivative_rows=derivative_rows,
        media_root=media_root,
        transcode_root=transcode_root,
        base_directory=base_directory,
        live_recipes={},
        export_recipes=export_recipes,
        cutoff=cutoff,
    )

    links = live_link_targets(originals, media_root)
    playback_column = derivative_column_for_target("playback")
    playback = {
        (media_root / cell).resolve()
        for row in originals
        if (cell := read_link_cell(row, playback_column))
    }
    stores: dict[str, list[str]] = {}
    for row in originals:
        uuid = media_row_uuid(row)
        if uuid:
            stores.setdefault(uuid, []).append(read_link_cell(row, "abs_path"))
    linked_store_uuids = {
        uuid
        for row in originals
        if read_link_cell(row, "media_type") == "imgstore"
        and (uuid := media_row_uuid(row))
    }
    recipes = set(export_recipes.values())

    delete: list[PruneEntry] = []
    playback_linked: list[Path] = []
    unsourced: list[Path] = []
    source_missing: list[Path] = []
    unrowed: list[Path] = []
    other_recipe: list[Path] = []
    held_for_age = 0
    for entry in entries:
        if entry.verdict == "live_legacy_recipe":
            # A store's playback file is linked from a store too and is no export.
            parsed = parse_derivative_name(entry.path.name)
            if (
                parsed is not None
                and parsed[2] in export_recipes
                and linked_store_uuids.intersection(links.get(entry.path, []))
            ):
                other_recipe.append(entry.path)
            continue
        if entry.recipe_hash not in recipes:
            continue
        if entry.verdict == "unsourced":
            unsourced.append(entry.path)
        if entry.verdict not in ("live", "relinkable", "unrowed"):
            continue
        sources = links.get(entry.path) or [entry.video_uuid]
        if entry.path in playback:
            playback_linked.append(entry.path)
        elif entry.verdict == "unrowed":
            unrowed.append(entry.path)
        elif not any(
            source_path(cell).exists()
            for uuid in sources
            for cell in stores.get(uuid, [])
        ):
            source_missing.append(entry.path)
        elif modified_after(entry.path, cutoff):
            held_for_age += 1
        else:
            delete.append(entry)

    files = {entry.path for entry in delete}
    judged = {
        row_identity(derivative_rows[entry.row_index])
        for entry in delete
        if entry.row_index is not None
    }
    cleared = clear_links([dict(row) for row in originals], files, media_root)
    changed = bool(delete)
    backups: list[Path] = []
    if apply and changed:
        backups = commit_prune(
            originals_index_path=originals_index_path,
            derivative_index_path=derivative_index_path,
            edit_originals=(
                (lambda rows: clear_links(rows, files, media_root)) if cleared else None
            ),
            judged=judged,
            files=[entry.path for entry in delete],
        )

    return PruneExportsReport(
        considered=True,
        applied=apply and changed,
        changed=changed,
        backups=backups,
        files_deleted=[entry.path for entry in delete],
        rows_dropped=len(judged),
        links_cleared=sorted(cleared),
        bytes_reclaimed=sum(entry.size_bytes for entry in delete),
        held_for_age=held_for_age,
        export_recipes=dict(export_recipes),
        playback_linked=playback_linked,
        unsourced=unsourced,
        source_missing=source_missing,
        unrowed=unrowed,
        other_recipe=other_recipe,
    )
