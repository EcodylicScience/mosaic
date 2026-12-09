"""Promoting a manual correction into ``tracks_raw``.

A corrected track set cannot be recomputed. That makes it *source*, not a
derived variant, and rule P1 says source lives under a source root -- so
promotion is a copy from a tracker working directory into
``tracks_raw/<sequence>/``, after which the ordinary machinery does the rest:
checksums are on by default, the composition already covers that sequence, and
every artifact built from ``tracks_raw`` is invalidated by the composition
moving. There is no new identity machinery here.

**An append-only revision series.** A second correction of the same sequence is
not a conflict requiring a force every time; it is the next revision of a
source file. This is the one place a revision counter earns its place, and it
earns it on the source file, not on the recipe. Nothing is overwritten, every
earlier correction stays addressable, and each one moves the composition, which
is what invalidates downstream artifacts correctly rather than silently.

**What blocks is derivatives, not history.** P4's rule is that a source change
blocks while derivatives exist and forcing it proceeds; the preview is
``reached_by``, which is documented as answering *membership* when run before
the change. So the block is "these artifacts were built from this sequence's
``tracks_raw`` and will be stale", and forcing does not delete them -- deleting
is ``delete_set``'s gesture, behind its own force. Promotion refuses to be two
destructive operations wearing one name.
"""

from __future__ import annotations

import dataclasses
import shutil
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pandas as pd

from mosaic.core.entry import (
    EntryKeyCollisionError,
    validate_entry_name,
    validate_group_name,
)
from mosaic.core.helpers import entry_directory, make_entry_key
from mosaic.core.pipeline.entry_keys import key_collision_at_write
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.pipeline.op_identity import parse_op_run_id
from mosaic.core.pipeline.provenance import reached_by
from mosaic.core.pipeline.sequence_index import (
    SequenceLabelRow,
    amend_sequence_labels,
)
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS
from mosaic.core.track_converter import (
    format_correction_format,
    format_merges_per_sequence,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "PromotionReport",
    "correction_revision",
    "next_revision",
    "promote_correction",
]

REVISION_STEM: Final = "corrected"
"""Stem every promoted file carries, before its revision number.

Fixed rather than derived from the source filename, so the revision series is
readable as one: ``corrected.rev1.npz`` beside ``corrected.rev2.npz`` says what
it is, where ``vid1_fish0.npz`` beside ``vid1_fish0.rev2.npz`` does not.
"""


@dataclass(frozen=True)
class PromotionReport:
    """What a promotion would do, or did."""

    applied: bool
    group: str
    sequence: str
    revision: int
    promoted: tuple[Path, ...] = ()
    derived_from: str = ""
    blocked: tuple[str, ...] = ()
    reached: pd.DataFrame = field(default_factory=lambda: pd.DataFrame())

    @property
    def would_proceed(self) -> bool:
        """Is this promotion unblocked, or forced past its blocks?"""
        return not self.blocked


def correction_revision(path: Path | str) -> int:
    """Which revision of a promoted correction *path* is, or 0 if it is not one.

    Read from the name, which is where promotion puts it: a promoted file is
    ``corrected.rev<N>`` plus, for a multi-file correction, a member token and
    the original suffixes. Conversion asks this to tell a correction from the
    upload it corrects, because the two are the same format and would otherwise
    merge into one table holding both.
    """
    name = Path(path).name
    fields = name.split(".")
    if len(fields) < 2 or fields[0] != REVISION_STEM:
        return 0
    marker = fields[1]
    if not marker.startswith("rev"):
        return 0
    try:
        revision = int(marker[3:])
    except ValueError:
        return 0
    return revision if revision > 0 else 0


def next_revision(destination: Path) -> int:
    """The next revision number for *destination*, counting from 1.

    Reads the directory rather than a stored counter: the files *are* the series,
    so a counter could disagree with them, and the disagreement would be silent.
    """
    highest = 0
    for existing in destination.glob(f"{REVISION_STEM}.rev*"):
        highest = max(highest, correction_revision(existing))
    return highest + 1


def promote_correction(
    ds: Dataset,
    group: str,
    sequence: str,
    source: Path | Iterable[Path],
    *,
    src_format: str,
    derived_from: str = "",
    apply: bool = False,
    force: bool = False,
) -> PromotionReport:
    """Copy a corrected track set into ``tracks_raw`` as the next revision.

    Dry-run unless *apply*, and blocked while derivatives built from this
    sequence's ``tracks_raw`` exist -- pass *force* to promote anyway, leaving
    them to be reported or removed by ``delete_set``.

    Args:
        ds: The dataset.
        group: Entry group; may be empty.
        sequence: Entry sequence.
        source: The corrected file, or files, to promote. Typically the contents
            of a tracker working directory under ``_tracking``.
        src_format: The converter that reads the promoted files. Required, with
            no default: this lands in ``tracks_raw/index.csv`` and is the only
            thing that says how the file converts, while ``_tracking`` holds
            three trackers' working directories -- a default would quietly index
            a SLEAP or Lightning Pose correction as TRex, and the error would
            surface at conversion rather than here. It matches
            ``TracksRawIndexScope.src_format``, which the scope below is built
            from and which has never had a default either.
        derived_from: The producer run this was corrected from, recorded on the
            dataset-level ``sequences.csv`` so the correction's lineage survives
            the working directory being swept.
        apply: Perform the copy and re-index.
        force: Promote despite existing derivatives.

    Returns:
        A :class:`PromotionReport`.

    Raises:
        EntryKeyCollisionError: If *apply* is set and the entry's key names a
            different entry of ``tracks_raw`` or the media index. A dry run
            reports the collision in ``blocked`` instead.
        FileNotFoundError: If a file to promote does not exist.
        ValueError: In a dry run and under *apply* alike, and *force* overrides
            neither:

            - Several files are given and the converter of *src_format* does
              not merge several files into one sequence. A promoted correction
              names its sequence, so a conversion reads one file of such a
              format per sequence and would keep one of the files and drop the
              rest. A format with no registered converter counts as one that
              does not merge.
            - The converter of *src_format* names a ``correction_format``: its
              conversion needs a companion file that a correction landed alone
              lacks. The message names the format to promote instead.
            - *derived_from* names a tracker run that read a media variant.
              That run's output is in the variant's pixels and frames, and a
              promoted file is converted as it is, without a mapping back into
              the entry media.
    """
    from mosaic.core.pipeline.tracks_raw_index import TracksRawIndexScope

    group = validate_group_name(group)
    sequence = validate_entry_name(sequence, "sequence")
    # Refused before any file is copied. A dry run reports it as blocked, and
    # *force* does not lift it.
    collision = key_collision_at_write(
        ds, [(group, sequence)], ds.get_root("tracks_raw") / "index.csv"
    )
    if collision is not None and apply:
        raise EntryKeyCollisionError(collision)
    sources = (
        [Path(source)] if isinstance(source, (str, Path)) else [Path(p) for p in source]
    )
    missing = [p for p in sources if not p.is_file()]
    if missing:
        named = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(f"nothing to promote at: {named}")
    if len(sources) > 1 and not format_merges_per_sequence(src_format):
        named = ", ".join(str(p) for p in sources)
        raise ValueError(
            f"{make_entry_key(group, sequence)}: {src_format} does not merge "
            f"several files into one sequence, so a correction of one entry "
            f"cannot hold several files: a conversion would keep one and drop "
            f"the rest. Promote one file, or name a format that merges several "
            f"files per sequence. Files: {named}."
        )
    instead = format_correction_format(src_format)
    if instead is not None:
        named = ", ".join(str(p) for p in sources)
        raise ValueError(
            f"{make_entry_key(group, sequence)}: {src_format} cannot be promoted "
            f"as a correction, because its conversion reads a companion file found "
            f"by the source's name, and a correction landed alone as "
            f"{REVISION_STEM}.rev<N> has none. Promote the recording's {instead} "
            f"file instead. Files: {named}."
        )
    variant = _media_variant_read(ds, derived_from) if derived_from else ""
    if variant:
        message = (
            f"{make_entry_key(group, sequence)}: {derived_from} tracked the media "
            f"variant {variant}, and its output is in that variant's pixels and "
            f"frames. A promoted correction is converted as it is, without a "
            f"mapping back into the entry's media, and its variant pixels and "
            f"frames would be recorded as source pixels and frames. Correct the "
            f"output of a run over the entry's original media instead."
        )
        raise ValueError(message)

    # O3 decided per-sequence subdirectories for tracks_raw, and this is the
    # gesture that needs them: a flat root cannot hold a revision series without
    # the sequence name being part of every filename.
    destination = entry_directory(ds.get_root("tracks_raw"), group, sequence)
    revision = next_revision(destination) if destination.exists() else 1

    # Run *before* the change, where every row reads `current` and the answer is
    # membership: what this promotion would make stale. Only the dataset's own
    # artifacts block. A row a link holds belongs to the linked dataset, which
    # this promotion does not change, and the next run computes that entry into
    # this dataset.
    reached = reached_by(ds, [(group, sequence)], "tracks_raw")
    own_rows = reached[reached["link_id"] == ""]
    own = len(own_rows)
    downstream = int((own_rows["via"] == "inputs").sum())
    blocked: tuple[str, ...] = () if collision is None else (collision,)
    if own and not force:
        remedy = (
            "Re-run them, or pass force=True to promote anyway and use "
            "delete_set to remove what became wrong."
        )
        if downstream:
            blocked += (
                f"{own} derived artifact(s) would become stale: {own - downstream} "
                f"built from this sequence's tracks_raw and {downstream} downstream "
                f"of them, built on the output of a run that was. {remedy}",
            )
        else:
            blocked += (
                f"{own} derived artifact(s) were built from this sequence's "
                f"tracks_raw and would become stale. {remedy}",
            )

    report = PromotionReport(
        applied=False,
        group=group,
        sequence=sequence,
        revision=revision,
        derived_from=derived_from,
        blocked=blocked,
        reached=reached,
    )
    if blocked or not apply:
        return report

    destination.mkdir(parents=True, exist_ok=True)
    promoted: list[Path] = []
    ordered = sorted(sources)
    for original in ordered:
        # One revision, one file per member. A correction of a sequence whose
        # tracker wrote a file per individual is still *one* event, so the
        # revision number is shared -- but the members need distinct names or
        # each copy lands on the last one's path and only the final file
        # survives, with the index recording that survivor's checksum so nothing
        # downstream can tell the rest are gone. The token sits after the
        # revision marker, which the series reader takes as the second
        # dot-separated field, so it stays readable.
        member = f".{_member_token(original)}" if len(ordered) > 1 else ""
        landed = (
            destination / f"{REVISION_STEM}.rev{revision}{member}{_suffixes(original)}"
        )
        _ = shutil.copy2(original, landed)
        promoted.append(landed)

    # The scope form, not `index_tracks_raw`: the caller knows this entry's
    # identity and must not have it re-derived from a filename that now reads
    # `corrected.rev2` rather than the sequence name.
    _ = ds.write_tracks_raw_index(
        [
            TracksRawIndexScope(
                directory=destination,
                group=group,
                sequence=sequence,
                src_format=src_format,
            )
        ],
        patterns=[f"{REVISION_STEM}.rev*"],
    )
    if derived_from:
        _record_lineage(ds, group, sequence, derived_from)

    return PromotionReport(
        applied=True,
        group=group,
        sequence=sequence,
        revision=revision,
        promoted=tuple(promoted),
        derived_from=derived_from,
        reached=reached,
    )


def _media_variant_read(ds: Dataset, run_id: str) -> str:
    """Return the media variant that tracker run *run_id* read, or ``""``.

    The variant is read from the run's rows in its tracker's run index, the
    ``index.csv`` at the top of that tracker's root, whose ``media`` column records
    the variant that each entry was read from. The function returns ``""`` when
    the run read the entry media, when *run_id* does not name a tracker's run, and
    when the index is absent or unreadable.
    """
    parsed = parse_op_run_id(run_id)
    if parsed is None or parsed.kind not in TRACKING_ROOTS:
        return ""
    if not ds.has_root(parsed.kind):
        return ""
    try:
        frame = pd.read_csv(
            ds.get_root(parsed.kind) / "index.csv", dtype=str, keep_default_na=False
        )
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return ""
    for record in index_records(frame):
        if record.get("run_id", "") == run_id and record.get("media", ""):
            return record["media"]
    return ""


def _suffixes(path: Path) -> str:
    """``.npz``, or ``.tar.gz`` -- every suffix, so a double extension survives."""
    return "".join(path.suffixes)


def _member_token(path: Path) -> str:
    """What distinguishes one file of a multi-file correction from its siblings.

    The original name without its suffixes, which for a tracker writing one file
    per individual is what names the individual. Dots become hyphens so the
    revision series stays readable as dot-separated fields.
    """
    stem = path.name[: len(path.name) - len(_suffixes(path))] or path.stem
    return stem.replace(".", "-")


def _record_lineage(ds: Dataset, group: str, sequence: str, derived_from: str) -> None:
    """Write ``derived_from`` on the dataset-level sequence row.

    Its own writer rather than a keyword on ``set_display_name``: that method
    means "call this sequence X", and promotion is not a relabel. Folding them
    would make one gesture mean two things and give each the other's failure
    modes -- a promotion that clears a display name, a rename that claims a
    lineage.

    The column was declared in M3 and left unused for exactly this.

    **Accumulated, not replaced.** There is one label row per sequence and a
    sequence can be corrected more than once, so writing only the newest dropped
    every earlier revision's producer. The one reader is
    ``Dataset._promoted_from``, which feeds ``sweep-tracking``'s
    primary eviction signal -- so a second promotion silently un-superseded the
    first correction's tracker output and left it waiting on its age window
    instead. Comma-joined and sorted, the spelling ``consumed_source_roots``
    already uses for a set in a cell.
    """

    def add_lineage(row: SequenceLabelRow) -> SequenceLabelRow:
        runs = {run for run in row.derived_from.split(",") if run}
        runs.add(derived_from)
        # The label cells are carried: a promotion must not silently un-name a
        # sequence somebody labelled.
        return dataclasses.replace(row, derived_from=",".join(sorted(runs)))

    amend_sequence_labels(ds, [(group, sequence)], add_lineage)
