"""Concatenating an entry's clips into the one video an external tool can read.

A recorder that chops a session into clips leaves an entry whose frames are one
continuous axis spread over several files. mosaic reads that natively --
``MultiVideoReader`` and :class:`~mosaic.core.media.timeline.ConcatenatedTimeline`
present the clips as one timeline, so every in-process consumer sees the whole
recording. An external binary cannot: it is handed a path and opens it itself.

**Both ways of coping with that were wrong, in opposite directions.** For SLEAP,
Lightning Pose and Ultralytics the scope builder truncated the entry to clip 0,
and they tracked none of the rest. TREx was handed the whole list, and its
``FFmpegVideoCapture`` under-counts every file it opens, then reads only as many
frames as it counted, so each clip lost its tail and the published table's
``frame`` column stopped addressing the video. Measured on a six-clip fixture
carrying its own frame numbers: 1,800 media frames converted to 1,788, the
offset constant inside each clip and stepping by two at every boundary.

``JoinedExportOp`` (``kind="export-joined"``, ``domain="media"``) removes the
choice by removing the premise. It writes **one** video holding the entry's clips
back to back in ``video_order``, so exported frame *i* is global frame *i*, and
every tool then opens one file with one unambiguous frame index. The same fixture
concatenated converts with the ``.pv`` index equal to the media index at every
former boundary; only the tail is lost, and a tail loss costs no registration
because frame ``F`` still means frame ``F``.

**Stream copy, or a refusal.** The clips are copied, never re-encoded: a copy is
minutes rather than hours, it cannot lose a frame to a rate conversion, and it
leaves the pixels exactly as the tracker would have seen them clip by clip.
Clips that cannot be copied as one stream -- different codecs, geometry or pixel
format, which is what a single analysis derivative among the originals produces
-- are **refused**, naming ``mosaic run --kind transcode`` as the way to make
them uniform first. Re-encoding them here would hide a real disagreement inside a
long CPU-bound pass and produce a file whose relationship to the originals nobody
recorded.

**The count is verified, never assumed.** ``ffmpeg``'s concat demuxer is
frame-exact for matching streams and silently is not for mismatched ones, so the
result is counted against the sum of the clips' own frame counts, and a short
concatenation is refused rather than published. That check is the whole value of
the op: it is the thing TREx does not do.

**Frames are counted, not timestamps** (:func:`~mosaic.core.pipeline.stream_copy.coded_frame_count`), and the
timeline is then *imposed* rather than inherited. Those are two rules, and the
second one replaced a mistake.

The count is what proves nothing was lost: ``probe_media`` reports distinct
presentation timestamps, which undercounts a join across a frame-rate change, so
packets are counted instead.

The timeline is what makes the file addressable. The concat demuxer does not
rescale between inputs -- it offsets each segment by the previous one's duration
expressed in the *first* clip's ticks -- so a clip that counts time differently
lands at a wildly wrong timestamp and ffmpeg then nudges every following packet
to keep the stream monotonic. This op used to *note* that and publish anyway, on
the reasoning that exported frame ``i`` is still global frame ``i`` and that
nothing reads this file's timing, ``retime_joined_frame`` taking ``time`` from
the source clips' own facts.

**The second half of that was false.** TREx seeks by timestamp:
``FFmpegVideoCapture`` maps each packet's PTS back to a frame index and seeks
backwards whenever it disagrees, and ``video_conversion_range`` addresses the
file by time. Measured on a 17-clip session, one re-encoded clip carrying its
encoder's own tick rate made TREx read frame 108,324 for every frame between
1,745 and 216,760: it ran at 2 fps instead of 45 -- about thirty hours for the
session -- and returned the wrong pixels the whole way.

So the clips are written in one tick rate (:func:`~mosaic.core.pipeline.stream_copy.stream_timescale`,
``-video_track_timescale``), the copy restamps every packet onto a uniform grid
by its index, and a join whose timestamps still do not step evenly is refused
before it is published rather than noted after. Frame ``i`` at ``i`` periods is
the promise; it is now enforced, not assumed. What the grid is *not* is a clock:
a mixed-rate session is labelled at its first clip's rate, and real time per
frame still comes from the clips' own facts.

**Addressed by what it holds, not by a run.** The filename carries the ordered
composition digest of the clips it joined -- the same value
:attr:`~mosaic.tracking.common.scope.TrackerWorkItem.source_uid` computes for the
reuse gate -- plus the recipe. So adding, removing, reordering or replacing a
clip addresses a different file, and a file at this path is this clip set joined
by this recipe. There is no index row and no forward link: nothing routes to a
joined export, and only a caller that explicitly asks for one follows it --
:func:`mosaic.tracking.common.tool_input.resolve_tool_inputs` for a tracker, and
:func:`join_to_read` for mosaic's own reader over clips whose rates differ. Both
look it up through :func:`current_join`.

**A consumer reads a join under a current recipe, and never under any other.**
Current means one this op writes today for some valid parameters
(:data:`CURRENT_JOINED_PARAMS`), so a ``reencode`` join is as visible as a
default one. A join named under an older :attr:`JoinedExportOp.version` is
superseded: the op no longer vouches for it, and the bump from 0.1 to 0.2 is the
case that shows why -- the 0.1 join held the right frames on a timeline TREx
could not seek. :func:`joins_of` sorts one clip set's joins into the two, and
``mosaic prune-joined`` reclaims the superseded ones.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal

from mosaic_media import MediaFacts, probe_media
from mosaic_media.ffmpeg import run_to_completion
from mosaic_media.transcode import TranscodeError

from mosaic.core.entry import Entry
from mosaic.core.media.store_division import MediaRowKey, StoreWindow
from mosaic.core.params import Declared
from mosaic.core.pipeline._utils import ResolvedScope, hash_params, staging_path
from mosaic.core.params import Params
from mosaic.core.pipeline.encoder_requirement import require_encoder
from mosaic.core.pipeline.entry_claim import EntryHold, held_export
from mosaic.core.pipeline.ops import Op, OpIdentity, register_op
from mosaic.core.pipeline.run_commands import mosaic_run_command
from mosaic.core.pipeline.stream_copy import (
    coded_frame_count,
    first_packet_dts,
    restamp_expression,
    stream_timescale,
    write_concat_listing,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset, ResolvedScopeEntry
    from mosaic.core.pipeline.job import JobContext

__all__ = [
    "CURRENT_JOINED_PARAMS",
    "JOINED_KIND_DIRECTORY",
    "EntryJoinMissingError",
    "JoinedExportMissingError",
    "JoinedExportOp",
    "JoinedExportParams",
    "MissingJoin",
    "MissingJoinCause",
    "current_join",
    "current_joined_recipes",
    "entry_source_uid",
    "join_codec",
    "join_frame_total",
    "joined_export_path",
    "joined_recipe_hash",
    "joined_run_id",
    "joined_source_uid",
    "join_needs_reencode",
    "join_to_read",
    "joins_of",
    "missing_joins",
    "needs_join",
    "parse_joined_name",
    "refuse_unidentified_clips",
    "write_joined_export",
]

JOINED_KIND_DIRECTORY: Final = "joined"
"""Where a joined export lives, under the ``media`` root.

Its own kind directory rather than ``transcode``'s. A transcode derivative is one
file per source row and is reached through that row's forward link; this is one
file per *entry*, derived from several rows, and belongs to none of them. Sharing
the directory would put two addressing schemes in one place and let
``prune-media`` judge one by the other's rules.
"""

_ENCODERS: Final[dict[str, str]] = {
    "h264": "libx264",
    "av1": "libsvtav1",
    "hevc": "libx265",
}
"""Which encoder re-makes a clip in a given codec.

Only the three this corpus produces. An outlier in any other codec is refused by
name rather than guessed at: picking an encoder mosaic did not choose would put
an unrecorded decision in the middle of a file a tracker then reads as truth.
"""

_NORMALISE_CRF: Final = 18
"""Quality for a normalised clip -- visually lossless, and not archival.

A joined export is a tool input, addressed by recipe and disposable, not a
derivative anything keeps. What matters is that it decodes to the same frames in
the same order; this is high enough that a second generation does not show.
"""

_MAX_TIMESTAMP_GAP_FRAME_PERIODS: Final = 1.5
"""How far apart neighbouring timestamps may be before the join is refused.

Not a taste threshold. ``MediaFacts.max_timestamp_gap_frame_periods`` is what
:class:`mosaic_media.io.VideoReader` uses to decide whether a decoded frame
arrived suspiciously late, and it *stops checking* once that value reaches 1.5
(``reader.py``: ``threshold = gap + 0.5``, returning early at ``>= 2.0``). Above
this number mosaic's own reader has no per-frame protection either, so it is the
exact point past which a file cannot be vouched for.

Measured on the 17-clip session this check was written for: 106,546.65 on the
join that made TREx crawl, 1.008 on the restamped one, 1.0000 on a session whose
clips shared a time base.
"""

_CONCAT_TIMEOUT_SECONDS: Final = 3600.0
"""How long one concatenation may take.

A stream copy runs at disk speed -- a 30 GB session is minutes -- so an hour is
not a budget, it is the point at which something has gone wrong and the operator
should hear about it rather than wait.
"""


_REENCODE_DESCRIPTION = (
    "Normalise clips whose stream profile differs from the rest before joining "
    "them, instead of refusing. Off by default: it re-encodes, which costs time "
    "and a generation of quality, so it is opted into rather than inherited. "
    "Re-encoding to H.264 or HEVC needs an ffmpeg built with libx264 or libx265, "
    "which an LGPL build lacks."
)


class JoinedExportParams(Params):
    """Parameters for one entry's joined export.

    One knob, and it exists because of a real corpus. ``transcode`` gives a
    *defective* clip an analysis derivative and leaves its clean siblings alone,
    and :meth:`~mosaic.core.dataset.Dataset.route_media_row` then follows the
    link only for the rows whose verdict demanded it -- so a session where one
    clip of seventeen was defective resolves to sixteen h264 originals and one
    AV1 derivative. That mix cannot be stream-copied, and nothing upstream can
    make it uniform: routing is per row and verdict-driven by design.
    """

    reencode: Annotated[
        bool,
        Declared(_REENCODE_DESCRIPTION, descriptive_name="Re-encode mismatched clips"),
    ] = False


def joined_recipe_hash(params: JoinedExportParams) -> str:
    """The recipe every joined export is named after.

    The op version and the params, exactly as a transcode's and an export's are,
    and for the same reason: the installed ``ffmpeg`` build is deliberately
    absent and :attr:`JoinedExportOp.version` stands in for it. **So the version
    is bumped by hand when an upstream change alters what this writes.**

    A bump retires every join already on disk. Trackers stop reading them
    (:func:`joins_of`), each entry has to be joined again before its next
    tracking run, and ``mosaic prune-joined`` reclaims the old files.
    """
    return hash_params(
        {"op_version": JoinedExportOp.version, "params": params.identity_dump()}
    )


CURRENT_JOINED_PARAMS: Final[tuple[JoinedExportParams, ...]] = (
    JoinedExportParams(reencode=False),
    JoinedExportParams(reencode=True),
)
"""Every parameter set the op accepts, spelled out.

Spelled out rather than derived, because the parameter space is enumerable only
while every field is a flag. A field added to :class:`JoinedExportParams` has to
be added here as well, or a join made with it is superseded the moment it is
written; the suite fails on a field this tuple does not cover.
"""


def joined_run_id(params: JoinedExportParams) -> str:
    """Return the run id of a join under *params*, before any clip is read.

    The recipe alone names it. Like a transcode's and an export's, the id does
    not address a file, because the filename contains the recipe and the clip
    set. The id names the attempt.
    """
    return f"export-joined-{joined_recipe_hash(params)}"


def current_joined_recipes() -> frozenset[str]:
    """The recipe of every join this op writes today, whatever its parameters."""
    return frozenset(joined_recipe_hash(params) for params in CURRENT_JOINED_PARAMS)


_JOINED_NAME_PARTS: Final = 4


def parse_joined_name(name: str) -> tuple[str, str] | None:
    """Split ``<source_uid>.<recipe>.joined.mp4`` into its two parts, or ``None``.

    Exactly four dot-separated parts. The op's working files fail the parse:
    ``.joined.partial.mp4``, ``.joined.concat.txt`` and
    ``.joined.normalised<i>.mp4`` each carry a fifth part.
    """
    parts = name.split(".")
    if len(parts) != _JOINED_NAME_PARTS:
        return None
    source_uid, recipe_hash, kind, suffix = parts
    if not source_uid or not recipe_hash or kind != "joined" or suffix != "mp4":
        return None
    return source_uid, recipe_hash


def joins_of(media_root: Path, source_uid: str) -> tuple[list[Path], list[Path]]:
    """Every join of one clip set, as ``(current, superseded)``, each sorted.

    Only files, and only names :func:`parse_joined_name` accepts. The one place
    that looks a clip set's joins up, shared by the consumer, by the op checking
    what it is about to add to, and by ``prune-joined``.
    """
    root = media_root / JOINED_KIND_DIRECTORY
    if not source_uid or not root.is_dir():
        return [], []
    recipes = current_joined_recipes()
    current: list[Path] = []
    superseded: list[Path] = []
    for path in sorted(root.glob(f"{source_uid}.*.joined.mp4")):
        parsed = parse_joined_name(path.name)
        if parsed is None or parsed[0] != source_uid or not path.is_file():
            continue
        (current if parsed[1] in recipes else superseded).append(path)
    return current, superseded


def joined_source_uid(facts: Sequence[MediaFacts]) -> str:
    """The ordered composition digest of the clips a joined export holds.

    The same value
    :attr:`~mosaic.tracking.common.scope.TrackerWorkItem.source_uid` computes, by
    the same call, so the name a tracker looks for and the name this op writes
    cannot drift. ``""`` when any clip carries no content identity, which is the
    one state a joined export cannot be addressed in -- see
    :meth:`JoinedExportOp.run`.
    """
    from mosaic.core.pipeline.composition import MediaMember, media_composition

    if not facts:
        return ""
    if any(not clip.video_uuid for clip in facts):
        return ""
    members = [
        MediaMember(camera="", video_order=order, uid=clip.video_uuid)
        for order, clip in enumerate(facts)
    ]
    return media_composition(members).digest


def entry_source_uid(facts: Sequence[MediaFacts]) -> str:
    """The identity of an entry's media, whichever file a consumer reads of it.

    One clip's ``video_uuid``, and several clips' ordered composition digest
    (:func:`joined_source_uid`): the value that
    :attr:`~mosaic.tracking.common.scope.TrackerWorkItem.source_uid` gives the
    same facts. An inference op handed the clips' join or a store's export, or
    reading the clips themselves, records this value, so one entry has one
    identity whatever path read it.

    ``""`` for no facts, and when any clip carries no identity.
    """
    if len(facts) == 1:
        return facts[0].video_uuid
    return joined_source_uid(facts)


def joined_export_path(ds: "Dataset", source_uid: str, recipe_hash: str) -> Path:
    """Where the join of one clip set by one recipe lives."""
    root = ds.get_root("media") / JOINED_KIND_DIRECTORY
    return root / f"{source_uid}.{recipe_hash}.joined.mp4"


class JoinedExportMissingError(FileNotFoundError):
    """A multi-clip entry has no joined video for its reader to open.

    Its own class rather than a reuse of ``StoreExportMissingError``, because the
    two have different remedies -- ``export-store`` and ``export-joined`` -- and a
    caller catching one should not silently swallow the other.
    """


type MissingJoinCause = Literal[
    "no_join", "superseded_join", "several_joins", "unidentified_clips"
]
"""Why one camera's clips have no single current join to read. A closed set.

- ``no_join``: none was built. ``export-joined`` builds it.
- ``superseded_join``: only an earlier version of ``export-joined`` built one.
  The current version builds it again, and ``prune-joined`` reclaims the old.
- ``several_joins``: two current recipes built one each, and which to keep is
  the user's call.
- ``unidentified_clips``: a clip carries no content identity, so no join of the
  clips can be addressed. ``reprobe-media --apply`` mints one first.
"""


class EntryJoinMissingError(JoinedExportMissingError):
    """One camera's clips have no single current join, for the reason it names.

    Attributes:
        cause: Why, as a member of a closed set a caller can branch on.
    """

    def __init__(self, message: str, *, cause: MissingJoinCause) -> None:
        super().__init__(message)
        self.cause: MissingJoinCause = cause


def _join_command(
    ds: "Dataset",
    group: str,
    sequence: str,
    paths: Sequence[Path],
    facts: Sequence[MediaFacts],
    windows: Sequence[StoreWindow | None],
) -> str:
    """The indented command that builds the current join of an entry's clips.

    It names the entry by its first clip's indexed key, its path and its
    window in *windows* (:meth:`~mosaic.core.dataset.Dataset.indexed_entry`),
    which a run's scope resolves. It sets ``reencode`` when
    :func:`join_needs_reencode` says the clips need it. The command then works
    as shown.
    """
    key = MediaRowKey.of(str(paths[0]), windows[0])
    entry = ds.indexed_entry(key, (group, sequence))
    params = '{"reencode": true}' if join_needs_reencode(facts) else ""
    command = mosaic_run_command("export-joined", [entry], params=params)
    return f"    {command}"


def refuse_unidentified_clips(
    ds: "Dataset",
    group: str,
    sequence: str,
    paths: Sequence[Path],
    facts: Sequence[MediaFacts],
    *,
    windows: Sequence[StoreWindow | None],
    asker: str,
) -> None:
    """Raise when several clips include one that carries no content identity.

    A join is addressed by its clips' ordered composition digest
    (:func:`joined_source_uid`), so clips of which one has no identity have no
    join to read, and no tracker output to reuse can name them. One clip is read
    as itself and passes.

    Args:
        ds: The dataset, whose media index names the entry in the command.
        group: The entry's group, for the refusal.
        sequence: The entry's sequence, likewise.
        paths: The clips, in order.
        facts: The clips' facts, parallel to *paths*.
        windows: The chunks of each store in *paths* that the entry reads,
            parallel to them, ``None`` for a file read whole.
        asker: The op asking, which prefixes the refusal.

    Raises:
        EntryJoinMissingError: If there are several clips and any carries no
            content identity.
    """
    if len(facts) < 2 or joined_source_uid(facts):
        return
    message = (
        f"[{asker}] ({group}, {sequence}) has {len(facts)} clips and at least "
        f"one carries no content identity, so the join of them cannot be "
        f"addressed. Run 'mosaic reprobe-media --apply' to mint one for every "
        f"clip, then:\n{_join_command(ds, group, sequence, paths, facts, windows)}"
    )
    raise EntryJoinMissingError(message, cause="unidentified_clips")


def current_join(
    ds: "Dataset",
    group: str,
    sequence: str,
    paths: Sequence[Path],
    facts: Sequence[MediaFacts],
    *,
    windows: Sequence[StoreWindow | None],
    asker: str,
    why: str,
) -> Path:
    """The one current join of a clip set, or a refusal naming how to build it.

    Found by the clip set's own ordered composition digest, as
    :func:`joined_source_uid` computes it, so this looks for the join of *these*
    clips in *this* order and never for whatever join happens to be on disk.

    **Any current recipe answers the question, and a superseded one never
    does.** A consumer is asking "give me these clips as one video". Every join
    the current op writes answers that, whatever its parameters, because the op
    verifies the frames and the timeline before publishing either. Re-deriving
    the name from default parameters instead made every non-default join
    invisible: a ``reencode`` run wrote one file and the tracker looked for
    another, then reported the join missing on a session that had just been
    joined.

    A join named under an earlier op version is not an answer, because the op no
    longer vouches for it. The 0.1 join held the right frames on a timeline TREx
    could not seek, and TREx read the wrong pixels from it at 2 fps. So a
    superseded join is ignored: when a current one exists this one is not read,
    and when none does the entry is refused as unjoined.

    Two current joins of one clip set are refused rather than chosen between,
    for the reason ``select_variant_rows`` refuses two recipes for one entry:
    they are different inputs, and picking by sort order would make what a
    consumer read -- and so what it published -- depend on a filesystem accident.

    Refused rather than built here. Joining is minutes of I/O over tens of
    gigabytes: it belongs to an op with a ledger entry, a claim and a
    cancellation point, not to a path resolution that a planner also calls. The
    command a refusal names sets ``reencode`` when :func:`join_needs_reencode`
    says these clips need it, so the first remedy shown is one that works.

    Args:
        ds: The dataset. Its ``media`` root contains the joins, and its media
            index names the entry in a refusal's command.
        group: The entry's group, for the refusal.
        sequence: The entry's sequence, likewise.
        paths: The clips, in order: the routed ones, as
            ``ds.resolve_media(group, sequence).paths`` returns them.
        facts: The clips' facts, parallel to *paths*.
        windows: The chunks of each store in *paths* that the entry reads,
            parallel to them, ``None`` for a file read whole.
        asker: The op asking, which prefixes every refusal.
        why: Why *asker* needs one file rather than the clips, stated where no
            join exists at all.

    Returns:
        The current join's path.

    Raises:
        EntryJoinMissingError: If the clip set cannot be addressed, has two
            current joins, has only superseded ones, or has none.
    """
    refuse_unidentified_clips(
        ds, group, sequence, paths, facts, windows=windows, asker=asker
    )
    source_uid = joined_source_uid(facts)
    n_sources = len(facts)
    current, superseded = joins_of(ds.get_root("media"), source_uid)
    if len(current) > 1:
        listed = "\n".join(f"      {p.name}" for p in current)
        message = (
            f"[{asker}] ({group}, {sequence}) has {len(current)} current joins of "
            f"the same clips, made by different recipes:\n{listed}\n"
            f"They are different inputs, and choosing between them here would "
            f"make what this run read depend on which sorts first. Each is "
            f"current, so which to keep is your call: delete the rest and "
            f"re-run."
        )
        raise EntryJoinMissingError(message, cause="several_joins")
    if current:
        return current[0]
    where = _join_command(ds, group, sequence, paths, facts, windows)
    if superseded:
        listed = "\n".join(f"      {p.name}" for p in superseded)
        message = (
            f"[{asker}] ({group}, {sequence}) was joined by an earlier version of "
            f"export-joined, which the current version would not write:\n"
            f"{listed}\nBuild the current join:\n{where}\n"
            f"then `mosaic prune-joined --apply` reclaims the old one."
        )
        raise EntryJoinMissingError(message, cause="superseded_join")
    message = (
        f"[{asker}] ({group}, {sequence}) is one recording in {n_sources} clips. "
        f"{why} Build it:\n{where}"
    )
    raise EntryJoinMissingError(message, cause="no_join")


def needs_join(paths: Sequence[Path], facts: Sequence[MediaFacts]) -> bool:
    """Whether mosaic's own reader must read these clips through their join.

    ``MultiVideoReader`` refuses clips whose frame rates disagree, and it stays
    strict: one rate is what lets it place a global frame index. The join holds
    the same frames restamped onto one timeline and verified against the clips'
    summed counts, so it is the one file that reads such a session frame for
    frame. The rule is :func:`~mosaic.core.media.uniformity.rate_uniform`'s,
    which is the reader's own check, so this and the reader cannot disagree about
    a marginal session.

    ``False`` for one clip, which is its own timeline, and for an imgstore
    sequence. ``export-joined`` does not join stores, and the store reader reads
    them natively. It compares their rates by the stores' own rule
    (:func:`~mosaic.core.media.store_rate.store_rate_mismatch`), a relative
    difference, because a store's rate is estimated from its timestamps. Stores
    that the rule finds at two rates are refused by the trackers and the
    inference ops before they start, and by the reader.
    """
    # Local: `uniformity` reaches `core.pipeline.media_index`, and this module is
    # imported from `core.pipeline.__init__`. A module-level import would make
    # the order two modules happen to be imported in decide whether either loads.
    from mosaic.core.media.imgstore_io import is_imgstore
    from mosaic.core.media.uniformity import rate_uniform

    if len(paths) < 2 or any(is_imgstore(path) for path in paths):
        return False
    return not rate_uniform(facts)


_MIXED_RATE_WHY: Final = (
    "Its clips differ in frame rate, and mosaic reads such a recording only "
    "through its join, which holds every frame on one timeline."
)


def join_to_read(
    ds: "Dataset", entry: "ResolvedScopeEntry", *, asker: str
) -> Path | None:
    """The join mosaic's reader opens for one camera, or ``None`` for its clips.

    Looked up by the camera's own clip set. ``export-joined`` joins an entry's
    clips, so for a single-camera entry the two are the same set; a multi-camera
    entry's per-camera join is not something the op writes, and is refused as
    missing.

    Raises:
        EntryJoinMissingError: If the camera :func:`needs_join` and
            :func:`current_join` refuses.
    """
    paths = entry.resolved.paths
    facts = entry.resolved.facts
    if not needs_join(paths, facts):
        return None
    return current_join(
        ds,
        entry.group,
        entry.sequence,
        paths,
        facts,
        windows=entry.resolved.windows,
        asker=asker,
        why=_MIXED_RATE_WHY,
    )


@dataclass(frozen=True, slots=True)
class MissingJoin:
    """One camera that needs a join and has no single current one.

    Attributes:
        group: The entry's group.
        sequence: The entry's sequence.
        camera: The camera whose clips need the join.
        reason: The refusal's message, naming the remedy.
        cause: Why, as a member of a closed set a caller can branch on.
    """

    group: str
    sequence: str
    camera: str
    reason: str
    cause: MissingJoinCause


def missing_joins(
    ds: "Dataset", media_scope: Iterable["ResolvedScopeEntry"], *, asker: str
) -> list[MissingJoin]:
    """Every camera in *media_scope* whose join :func:`join_to_read` refuses.

    A lookup that raises nothing, so a caller can name every missing join at
    once before any work starts, or report readiness without starting any.
    """
    missing: list[MissingJoin] = []
    for entry in media_scope:
        try:
            _ = join_to_read(ds, entry, asker=asker)
        except EntryJoinMissingError as exc:
            missing.append(
                MissingJoin(
                    entry.group, entry.sequence, entry.camera, str(exc), exc.cause
                )
            )
    return missing


def _refuse_mismatched_geometry(paths: list[Path], facts: list[MediaFacts]) -> None:
    """Raise if the clips do not share a frame geometry. Never negotiable.

    Unlike a codec difference this one cannot be normalised away, and must not
    be: making the clips agree would mean rescaling or rotating one of them, and
    every coordinate a tracker then reported for those frames would be in a
    different space from the rest of the session -- a plausible number recorded
    nowhere, which is what the schema's forbidden set exists to refuse.

    The remedy is to fix the arrangement, the same one
    :class:`~mosaic.tracking.common.scope.JoinedSourceMismatchError` names.
    """
    first = facts[0]
    for path, clip in zip(paths[1:], facts[1:], strict=True):
        differences = [
            f"{name} {getattr(first, name)!r} then {getattr(clip, name)!r}"
            for name in ("width", "height", "rotation_degrees")
            if getattr(first, name) != getattr(clip, name)
        ]
        if differences:
            message = (
                f"{path.name} cannot be joined to {paths[0].name}: "
                f"{'; '.join(differences)}. Clips of one session have to share a "
                f"frame geometry -- joining them by rescaling or rotating one "
                f"would put its coordinates in a different space from the rest "
                f"of the session. Fix the arrangement instead."
            )
            raise TranscodeError(message)


def _stream_profile(clip: MediaFacts) -> tuple[str, str]:
    """What has to match for two clips to be copied into one stream."""
    return (clip.codec_name, clip.pixel_format)


def _outliers(facts: Sequence[MediaFacts]) -> tuple[tuple[str, str], list[int]]:
    """The profile most clips share, and the positions of the ones that do not.

    Majority rather than "whatever the first clip is", because normalising one
    derivative back to its sixteen siblings is minutes and normalising sixteen
    originals to one derivative is hours. Ties go to the earliest profile, which
    keeps the answer deterministic.
    """
    profiles = [_stream_profile(clip) for clip in facts]
    ranked = sorted(
        dict.fromkeys(profiles),
        key=lambda p: (-profiles.count(p), profiles.index(p)),
    )
    majority = ranked[0]
    return majority, [i for i, p in enumerate(profiles) if p != majority]


def join_codec(facts: Sequence[MediaFacts]) -> str:
    """Return the codec of the join of *facts*: that of the profile most clips share.

    A join keeps that stream profile, and under ``reencode`` re-makes the other
    clips in it (:func:`write_joined_export`).

    Args:
        facts: The clips the join is built from, at least one: the routed ones,
            as ``ds.resolve_media(group, sequence).facts`` returns them.
    """
    return _outliers(facts)[0][0]


def join_needs_reencode(facts: Sequence[MediaFacts]) -> bool:
    """Whether joining these clips needs ``reencode=True``.

    True exactly when they do not all share one stream profile (codec and pixel
    format), so never for fewer than two. :func:`write_joined_export` copies
    packets and refuses such clips unless *reencode* is set, so a caller
    queueing :class:`JoinedExportOp` sets that parameter from this. Frame
    geometry is not part of the answer, because no parameter makes mismatched
    geometry joinable.

    Args:
        facts: The clips the join is built from: the routed ones, after
            analysis-transcode routing, as
            ``ds.resolve_media(group, sequence).facts`` returns them. A
            derivative's profile can differ from its original's, so the
            originals' facts answer for a join the op does not build.
    """
    return len(facts) > 1 and bool(_outliers(facts)[1])


def join_frame_total(facts: Sequence[MediaFacts]) -> int:
    """Return the number of frames that a join of clips with *facts* must contain.

    The total is the sum of the clips' own frame counts. A total of zero or less
    means the clips report none, and :func:`write_joined_export` refuses to
    join them.
    """
    return sum(int(clip.frame_count) for clip in facts)


def _joined_frame_rate(facts: list[MediaFacts], dest: Path) -> float:
    """The rate the joined file's uniform timeline is built on.

    The **first** clip's, because the first clip is what the output's tick rate
    comes from, and a grid has to be expressed in the ticks it is written in.

    A session recorded at several rates therefore gets one label for all of it,
    and that is deliberate: this file's timing is not authoritative and never
    was. Real time per frame comes from the source clips' own facts through
    ``retime_joined_frame``. What the grid has to be is *uniform*, so that frame
    ``i`` is findable at ``i`` periods by a tool that seeks -- which is the
    property the clips' real rates cannot provide and the concat demuxer
    destroys.
    """
    rate = facts[0].fps if facts else 0.0
    if rate <= 0:
        message = (
            f"{dest.name}: the first clip reports no frame rate, so the join "
            f"could not be given a uniform timeline. Run `mosaic reprobe-media "
            f"--apply` to measure it."
        )
        raise TranscodeError(message)
    return rate


def _require_reencode_encoder(
    codec: str, odd_names: Sequence[str], total: int, dest: Path
) -> None:
    """Refuse the join unless ffmpeg can re-encode *odd_names* to *codec*.

    Checked before any clip is re-encoded, because a build without the encoder
    otherwise fails inside the first encode with ffmpeg's own text, which names
    neither the missing encoder nor what to install.

    Args:
        codec: The codec of the profile that the odd clips are re-encoded to.
        odd_names: The file names of the clips to re-encode.
        total: How many clips the join holds.
        dest: The joined file, which the message names.

    Raises:
        TranscodeError: If mosaic declares no encoder for *codec*, or the ffmpeg on
            ``PATH`` does not list it.
    """
    named = ", ".join(odd_names[:3]) + (" ..." if len(odd_names) > 3 else "")
    encoder = _ENCODERS.get(codec)
    if encoder is None:
        message = (
            f"{dest.name}: {len(odd_names)} of {total} clips ({named}) would have "
            f"to be re-encoded to {codec!r} to join the rest, and mosaic declares "
            f"no encoder for that codec (it knows {', '.join(sorted(_ENCODERS))}). "
            f"Make the clips uniform with `mosaic run --kind transcode` instead."
        )
        raise TranscodeError(message)
    require_encoder(
        encoder,
        reason=(
            f"{dest.name}: {len(odd_names)} of {total} clips ({named}) have to be "
            f"re-encoded to {codec} to join the rest, which {encoder} does"
        ),
    )


def _normalise_clip(
    source: Path,
    clip: MediaFacts,
    profile: tuple[str, str],
    dest: Path,
    *,
    timescale: int,
) -> None:
    """Re-encode *source* into *profile*, keeping every frame and its order.

    ``-fps_mode passthrough`` is what makes this safe to do to one clip of a
    session: it writes one output frame per input frame and never resamples, so
    a mixed-rate session keeps each clip's own count. Verified afterwards
    anyway, because a silent frame drop here would be indistinguishable from the
    concat defect this whole op exists to prevent.

    ``-video_track_timescale`` is the other half, and it is not cosmetic. An
    encoder picks its own tick rate -- libx264 chose 1/953497 for the clip this
    argument was added for -- and :func:`write_joined_export` then copies packets
    into a track whose timescale came from a *different* clip. The concat
    demuxer does not rescale between them, so the re-encoded clip's timestamps
    landed 62x too large and every frame after it was addressed wrongly. Writing
    the clip in its neighbours' ticks means its numbers mean what theirs mean.

    *profile* is one whose codec has an entry in ``_ENCODERS`` and whose encoder
    ffmpeg lists, which :func:`_require_reencode_encoder` checks before any clip is
    re-encoded.
    """
    codec, pixel_format = profile
    encoder = _ENCODERS[codec]
    _ = run_to_completion(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-c:v",
            encoder,
            "-crf",
            str(_NORMALISE_CRF),
            "-pix_fmt",
            pixel_format,
            "-fps_mode",
            "passthrough",
            "-video_track_timescale",
            str(timescale),
            str(dest),
        ],
        timeout=_CONCAT_TIMEOUT_SECONDS,
        action=f"re-encoding {source.name} to {codec} so it can be joined",
        error_type=TranscodeError,
    )
    written = coded_frame_count(dest)
    expected = coded_frame_count(source)
    if written != expected:
        dest.unlink(missing_ok=True)
        message = (
            f"{source.name}: re-encoding it to {codec} produced {written} frames "
            f"where the clip holds {expected}. A normalisation that loses a frame "
            f"would shift every later frame of the session."
        )
        raise TranscodeError(message)


def write_joined_export(
    paths: list[Path],
    facts: list[MediaFacts],
    dest: Path,
    *,
    reencode: bool = False,
    hold: EntryHold,
) -> int:
    """Copy *paths* into *dest* back to back, and return the frames written.

    Writes to a sibling partial and renames, so an interrupted copy never leaves
    a truncated video at the recipe address -- where the name alone would
    otherwise claim it is that clip set's complete join.

    The clips are joined by **copying packets**, which is minutes rather than
    hours and cannot lose a frame to a rate conversion. *reencode* handles the
    corpus where that is not possible outright: clips whose stream profile
    differs from the majority are re-made in the majority's profile first, one
    file at a time, and the copy proceeds over the result. The majority is
    normalised *to*, never *from*, so a single derivative among sixteen
    originals costs one re-encode and not sixteen.

    *hold* is the claim on the clip set. It is checked before each ffmpeg run and
    just before the rename, and a join whose claim another process took is
    neither started, published nor swept, since its partial and listing are the
    taker's.

    Raises:
        ClaimLost: *hold* shows that another process holds the clip set.
        TranscodeError: If the clips disagree on frame geometry; if they
            disagree on stream profile and *reencode* is off; if *reencode* needs
            an encoder that the ffmpeg on ``PATH`` lacks; if normalising one
            of them changes its frame count; or if the join does not decode to
            exactly the sum of the clips' own counts.
    """
    _refuse_mismatched_geometry(paths, facts)
    expected = join_frame_total(facts)
    if expected <= 0:
        message = (
            f"{dest.name}: the clips report no frame counts, so a join of them "
            f"could not be checked against anything. Run `mosaic reprobe-media "
            f"--apply` to measure them."
        )
        raise TranscodeError(message)

    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = staging_path(dest)
    listing = dest.with_name(f"{dest.stem}.concat.txt")
    majority, odd = _outliers(facts)
    if not reencode and join_needs_reencode(facts):
        named = ", ".join(
            f"{paths[i].name} ({facts[i].codec_name}/{facts[i].pixel_format})"
            for i in odd[:3]
        )
        message = (
            f"{dest.name}: {len(odd)} of {len(paths)} clips do not share the "
            f"stream profile of the rest ({majority[0]}/{majority[1]}): {named}"
            f"{' ...' if len(odd) > 3 else ''}. A joined export copies packets, "
            f"so the clips have to agree. Either make them uniform with "
            f"`mosaic run --kind transcode`, or pass reencode=true to re-make "
            f"just the odd ones in the majority profile before joining."
        )
        raise TranscodeError(message)
    if odd:
        _require_reencode_encoder(
            majority[0], [paths[i].name for i in odd], len(paths), dest
        )
    # The ticks every clip in this join is written in. Taken from a clip already
    # in the majority profile, never from an outlier: an outlier is about to be
    # re-encoded, and an encoder picks a tick rate of its own that no other clip
    # shares. `majority` is non-empty by construction, so this always resolves.
    odd_positions = set(odd)
    reference = next(i for i in range(len(paths)) if i not in odd_positions)
    timescale = stream_timescale(paths[reference])
    # Normalised beside the partial and swept with it, so an interrupted run
    # leaves no half-encoded clip at a name a later run would trust.
    normalised: list[Path] = []
    keep_partial = False
    try:
        for i in odd:
            temp = dest.with_name(f"{dest.stem}.normalised{i}{dest.suffix}")
            normalised.append(temp)
            hold.require()
            _normalise_clip(paths[i], facts[i], majority, temp, timescale=timescale)
            paths = [*paths[:i], temp, *paths[i + 1 :]]
        hold.require()
        write_concat_listing(paths, listing)
        # One uniform grid for the whole join, imposed rather than inherited. The
        # concat demuxer's own arithmetic is what this op exists to distrust: it
        # offsets each segment by the previous one's duration in the *first* clip's
        # ticks, so any clip that counts differently lands at the wrong timestamp
        # and drags every frame after it along. Restamping by packet index makes
        # that arithmetic unreachable -- frame `i` is at `i` ticks*period, whatever
        # the inputs disagreed about.
        #
        # `PTS-DTS` is carried through unchanged, which is what preserves B-frame
        # reordering: the concat demuxer shifts both ends of that difference
        # equally, so the difference itself is the one quantity it cannot corrupt.
        restamp = restamp_expression(
            timescale=timescale,
            fps=_joined_frame_rate(facts, dest),
            origin=first_packet_dts(paths[0]),
        )
        _ = run_to_completion(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(listing),
                "-c",
                "copy",
                "-bsf:v",
                restamp,
                "-map",
                "0:v:0",
                str(partial),
            ],
            timeout=_CONCAT_TIMEOUT_SECONDS,
            action=f"joining {len(paths)} clips into {dest.name}",
            error_type=TranscodeError,
        )
        written = coded_frame_count(partial)
        if written != expected:
            # Measured, not guessed. The index's counts and the clips on disk
            # are different things, and a message that cannot say which one is
            # short sends the reader to re-probe media that was never wrong.
            measured = [coded_frame_count(path) for path in paths]
            stale = [
                f"{path.name} holds {held} where the index records {int(clip.frame_count)}"
                for path, clip, held in zip(paths, facts, measured, strict=True)
                if held != int(clip.frame_count)
            ]
            if stale:
                detail = (
                    f"The clips do not hold what the index says they do: "
                    f"{'; '.join(stale[:3])}{' ...' if len(stale) > 3 else ''}. "
                    f"Run `mosaic reprobe-media --apply` to re-measure them."
                )
            else:
                detail = (
                    f"The clips hold exactly what the index records, so the "
                    f"copy itself lost them. The short join is kept at "
                    f"{partial.name} for inspection."
                )
            keep_partial = not stale
            message = (
                f"{dest.name}: joined {written} frames from clips holding "
                f"{sum(measured)} and recorded as {expected}; the join would "
                f"not line up with the media, which is the one thing it exists "
                f"to guarantee. {detail}"
            )
            raise TranscodeError(message)
        # Measured on the partial, before it is published: a join whose timeline
        # is wrong must not reach the recipe address, where the name alone would
        # claim it is this clip set joined correctly. This is the probe pass the
        # op used to spend *after* publishing, moved to where it can still
        # withhold the file.
        #
        # The gap, and deliberately not `frame_count`. That value counts
        # distinct timestamps, and gating on it is the regression
        # `_coded_frame_count` exists to document: it refused a complete
        # 390,986-frame session. The widest step between neighbours answers a
        # different question -- is this timeline uniform enough to seek -- and
        # answers it without depending on how the probe counts.
        gap = probe_media(partial).max_timestamp_gap_frame_periods
        if gap > _MAX_TIMESTAMP_GAP_FRAME_PERIODS:
            keep_partial = True
            message = (
                f"{dest.name}: neighbouring timestamps in the join step as far "
                f"as {gap:.2f} frame periods apart, where a uniform timeline "
                f"steps 1.00. A tool that seeks by timestamp -- TREx does -- "
                f"lands on the wrong frame past the gap and reads the wrong "
                f"pixels, and mosaic's own reader stops checking for missing "
                f"frames above {_MAX_TIMESTAMP_GAP_FRAME_PERIODS}. The join is "
                f"kept at {partial.name} for inspection."
            )
            raise TranscodeError(message)
        hold.require()
        partial.replace(dest)
        return written
    finally:
        if not hold.lost:
            if not keep_partial:
                partial.unlink(missing_ok=True)
            listing.unlink(missing_ok=True)
            for temp in normalised:
                temp.unlink(missing_ok=True)


def _refuse_a_second_current_join(
    group: str, sequence: str, dest: Path, current: list[Path]
) -> None:
    """Raise if another current join of these clips exists. Checked before any I/O.

    A tracker refuses an entry with two current joins, since choosing between
    them by name would make what it read depend on which sorts first. Writing
    the second one would cost minutes of I/O and leave the entry untrackable, so
    the op refuses up front. The two recipes are both valid, so which one to keep
    is a person's call and not this op's.

    The op calls this under the claim on the clip set, so two runs of different
    recipes take it in turn: the second sees the first's join and refuses.
    Someone adding a join by hand still leaves the tracker's own refusal to catch it.
    """
    others = [path for path in current if path != dest]
    if not others:
        return
    message = (
        f"{group}/{sequence} is already joined under another current recipe: "
        f"{others[0].name}. A second current join of the same clips would make "
        f"every tracker refuse the entry. If this recipe is the one wanted, "
        f"delete {others[0].name} and re-run."
    )
    raise TranscodeError(message)


def _report_superseded(
    ctx: "JobContext", group: str, sequence: str, superseded: list[Path]
) -> None:
    """Name the joins an earlier version of this op left for these clips.

    Reported and never deleted. Deleting is ``prune-joined``'s job, done
    explicitly and dry-run first. No tracker reads these files, so leaving them
    in place blocks nothing; it only costs the disk.
    """
    if not superseded:
        return
    size = sum(path.stat().st_size for path in superseded if path.is_file())
    line = (
        f"{group}/{sequence}: {len(superseded)} join(s) from an earlier "
        f"export-joined remain ({size} bytes); `mosaic prune-joined --apply` "
        f"reclaims them"
    )
    ctx.progress.on_phase("export-joined", line)


def _one_entry(scope: ResolvedScope) -> Entry:
    """The single entry *scope* covers.

    ``scope_takes = "exactly-one"`` restricts a run to one entry and
    :func:`~mosaic.core.pipeline.ops.check_scope_takes` enforces it before any op
    body runs. This unwraps rather than re-checks, and what it reports is the
    bypass -- a caller arriving here has skipped the check.
    """
    entries = sorted(scope.entries)
    if len(entries) != 1:
        message = (
            f"export-joined was called outside run_op, with a scope of "
            f"{len(entries)} entries. Call mosaic.core.pipeline.ops.run_op, "
            f"which resolves the scope, refuses one this op does not accept, "
            f"and states the arity."
        )
        raise TranscodeError(message)
    return entries[0]


@register_op
class JoinedExportOp(Op[JoinedExportParams]):
    """Join one entry's clips into the single video an external tool opens.

    Reuse is decided by the recipe-addressed filename alone: the name carries the
    ordered composition of the clips *and* the recipe, so a file at that path is
    this clip set joined this way. ``overwrite`` rewrites it, which is how a file
    left by a build no longer trusted is replaced.

    A run holds a claim on the clip set from its check for a join to the end of its
    write, and a second run of the clips waits for it, whatever the recipe. It then
    reuses the join, or is refused by the check below.

    A second *current* join of the same clips is refused before anything is
    written, because a tracker refuses an entry that has two. A join left by an
    earlier version is named in the progress output and left in place.

    A single-clip entry is a no-op that reports itself: there is nothing to join,
    and the tool already opens the one file.
    """

    kind = "export-joined"
    domain = "media"
    category = "transcode"
    version = "0.2"
    # A stream copy is disk-bound, not CPU-bound, and touches no GPU -- but a
    # session is tens of gigabytes and two of these on one host will contend for
    # the same disk, which is what this class exists to serialize.
    resource_class = "heavy"
    scope_takes = "exactly-one"
    scope_camera = "refuses"
    scope_dependent = False
    Params = JoinedExportParams

    def target(self, params: JoinedExportParams, scope: ResolvedScope) -> str:
        """The entry. A short human label for the ledger, not a key."""
        group, sequence = _one_entry(scope)
        return f"{group}/{sequence}"

    def plan_identity(
        self,
        ds: "Dataset",
        params: JoinedExportParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        """What this join will be called, without reading a frame.

        The recipe alone names it (:func:`joined_run_id`), and this method does
        not raise :class:`~mosaic.core.pipeline.ops.IdentityDeferred`.
        """
        return OpIdentity(run_id=joined_run_id(params))

    def run(
        self,
        ds: "Dataset",
        params: JoinedExportParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: "JobContext",
    ) -> str:
        group, sequence = _one_entry(scope)
        run_id = self.plan_identity(ds, params, scope).run_id
        ctx.set_run_id(run_id)
        ctx.expect_entries(None)
        ctx.set_total(1)

        resolved = ds.resolve_media(group, sequence)
        paths = list(resolved.paths)
        facts = list(resolved.facts)
        if len(paths) < 2:
            # Reported rather than refused: "this entry is already one file" is a
            # correct answer to "join it", and a pipeline running this over every
            # entry of a dataset should not fail on the single-clip ones.
            ctx.progress.on_phase(
                "export-joined", f"{group}/{sequence}: one clip, nothing to join"
            )
            ctx.heartbeat(done=1)
            # Nothing was joined, so nothing is reported: zero means "not
            # reported" by the run-log's own convention, which is the honest
            # answer for an entry that needed no join.
            return run_id

        source_uid = joined_source_uid(facts)
        if not source_uid:
            # The name is the registration, so a clip set that cannot be named
            # cannot be addressed -- and a join written under a guessed name would
            # be served for a clip set it does not hold.
            message = (
                f"{group}/{sequence}: a clip carries no content identity, so this "
                f"clip set cannot be addressed. Run `mosaic reprobe-media --apply` "
                f"to mint one for every clip, then join them."
            )
            raise TranscodeError(message)

        # One claim for the clip set, whatever the recipe: two runs of one recipe
        # would write one partial file, and two recipes would each pass the check
        # for a second current join before either had written.
        with held_export(ds, ctx, self.kind, source_uid) as hold:
            self._join(
                ds,
                params,
                ctx,
                group,
                sequence,
                paths,
                facts,
                source_uid,
                overwrite,
                hold,
            )
        if hold.lost:
            ctx.progress.on_phase(
                "export-joined",
                f"{group}/{sequence}: taken over by {hold.holder}, which joins it",
            )
        return run_id

    def _join(
        self,
        ds: "Dataset",
        params: JoinedExportParams,
        ctx: "JobContext",
        group: str,
        sequence: str,
        paths: list[Path],
        facts: list[MediaFacts],
        source_uid: str,
        overwrite: bool,
        hold: EntryHold,
    ) -> None:
        """Reuse the join of this clip set, or write it, under the clip set's claim."""
        dest = joined_export_path(ds, source_uid, joined_recipe_hash(params))
        current, superseded = joins_of(ds.get_root("media"), source_uid)
        _refuse_a_second_current_join(group, sequence, dest, current)
        if dest.is_file() and not overwrite:
            ctx.progress.on_phase("export-joined", f"{group}/{sequence}: reused")
            _report_superseded(ctx, group, sequence, superseded)
            ctx.entries_written(1)
            ctx.heartbeat(done=1)
            return

        ctx.check_cancel()
        note = ""
        if params.reencode and join_needs_reencode(facts):
            _, odd = _outliers(facts)
            note = f", re-encoding {len(odd)} of them first"
        ctx.progress.on_phase(
            "export-joined", f"{group}/{sequence}: joining {len(paths)} clips{note}"
        )
        written = write_joined_export(
            paths, facts, dest, reencode=params.reencode, hold=hold
        )
        ctx.progress.on_phase(
            "export-joined", f"{group}/{sequence}: {written} frames -> {dest.name}"
        )
        _report_superseded(ctx, group, sequence, superseded)
        # No timestamp check here any more. It used to live at this point as a
        # note, on the premise that seeking this file was nobody's business;
        # TREx seeks it, so the check became a refusal and moved inside
        # write_joined_export, where it runs on the partial and can still
        # withhold the file. Checking after `partial.replace(dest)` could only
        # ever describe a video already published at its recipe address.
        # Reported, because "finished" alone could not tell a joined session
        # from one the op decided needed no join -- which is exactly the
        # ambiguity that hid a recipe-addressing bug behind a clean exit.
        ctx.entries_written(1)
        ctx.heartbeat(done=1)
