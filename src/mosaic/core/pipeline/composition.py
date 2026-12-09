"""What a sequence is made of, as one comparable value per source root.

A recipe name cannot carry source content. ``run_id`` therefore names how an
artifact was produced and never what it was produced from. Source content is
tracked separately, and this is where it is turned into something comparable: a
composition hash, per sequence, per source root.

``media_raw`` composes the ordered video uids of a sequence; ``tracks_raw`` the
checksums of its raw track files. They are deliberately separate values rather
than one hash over everything a sequence has, because a single value cannot
answer the question that matters. A track-only sequence gaining its first video
changes its media composition and nothing else, and everything built from its
tracks is untouched -- where one combined hash would have thrown away a feature
chain months deep to no purpose.

**No I/O here.** No pandas, no ``Dataset``, no ``mosaic_media``: this module
turns already-read rows into a digest and nothing else. That is what lets the
golden corpus pin these values as literals with no fixture, and what keeps the
storage half (:mod:`mosaic.core.pipeline.sequence_index`) free of the hashing
half -- the same split ``tracks_index`` and ``tracks_identity`` already have.

**The ordering rule is mixed, and a naive reading gets it wrong.**
The outer list of ``(camera, uids)`` pairs is sorted, because two callers may
hand the cameras over in either order and mean the same thing. The inner uid list
is **never** sorted: it is ``video_order``, it is semantic, and sorting it would
make two different arrangements of one sequence hash alike -- which is the exact
change a composition exists to detect. ``identity_ready`` already preserves list
order and sorts only sets, so the rule survives by construction; the comment
there naming this rule is the other half of the contract.

**Nothing here is ever a ``set``.** A set deduplicates at construction, before
``identity_ready`` ever sees it, so a set of uids would silently drop the second
of two byte-identical videos and a set of checksums the second of two identical
files. Both are real states -- two byte-identical videos in one sequence share
one ``video_uuid`` by design -- so cardinality has to survive, and only a list
carries it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

from mosaic.core.entry import Entry

from ._utils import InputTracksPart, hash_params

__all__ = [
    "LABELS_RAW_COMPOSITION_SCHEME",
    "MEDIA_COMPOSITION_SCHEME",
    "TRACKS_RAW_COMPOSITION_SCHEME",
    "MediaMember",
    "SequenceComposition",
    "SourceMember",
    "blank_tracks_parts",
    "CacheDisposition",
    "cached_entry_disposition",
    "composition_drift",
    "compositions_disagree",
    "input_part",
    "join_input_cells",
    "labels_raw_composition",
    "media_composition",
    "media_composition_payload",
    "source_composition_payload",
    "tracks_raw_composition",
]

MEDIA_COMPOSITION_SCHEME: Final = "1"
"""The contract :func:`media_composition` implements today.

Per family, like ``FEATURE_IDENTITY_SCHEME`` and ``TRACKS_IDENTITY_SCHEME``: one
number cannot honestly cover two independent hash functions over two different
shapes, and this one will gain terms the checksum composition will not. Bumped
for a change to what the digest covers, never for anything else, and recorded on
the row rather than folded into the payload -- a marker that changed the value it
marks would cause the event it exists to detect.
"""

TRACKS_RAW_COMPOSITION_SCHEME: Final = "1"
"""The contract :func:`tracks_raw_composition` implements today. See above."""

LABELS_RAW_COMPOSITION_SCHEME: Final = "1"
"""The contract :func:`labels_raw_composition` implements today. See above.

A third family rather than a reuse of ``TRACKS_RAW_COMPOSITION_SCHEME``: the two
roots hash the same *shape* (a checksum list) but over independent membership,
and one raw file can belong to both -- ``calms21_npy`` is a track source and a
label source at once -- so ``source_composition_payload`` separates them by
``kind`` and each carries its own marker.
"""


@dataclass(frozen=True, slots=True)
class MediaMember:
    """One video's place in a sequence, and what names it.

    ``uid`` is the row's ``video_uuid``: content plus exact timing, and the only
    value that identifies a single file. ``content_digest`` deliberately cannot
    serve -- it is timing-blind and not unique, so a composition over it could
    not tell two sequences apart that differ only in timing. ``""`` means the
    member carries no identity, which makes the whole composition unestablishable
    rather than partially guessed.
    """

    camera: str
    video_order: int
    uid: str


@dataclass(frozen=True, slots=True)
class SourceMember:
    """One raw source file: a within-sequence label and a checksum of its bytes.

    ``name`` is the basename rather than the stored path, so a sequence's
    composition survives the dataset moving between machines -- the same
    portability the index's root-relative ``abs_path`` buys, applied to a value
    that is hashed and therefore cannot be rewritten later.

    ``algo`` rides *inside* the hashed payload rather than beside it, following
    ``mosaic-media``'s rule for its own content digest: hashed whole, algorithm
    included, so changing the algorithm changes every composition instead of
    producing an incomparable one that looks comparable.
    """

    name: str
    digest: str
    algo: str


@dataclass(frozen=True, slots=True)
class SequenceComposition:
    """A sequence's composition under one root: the digest, and what it covered.

    ``member_count`` is load-bearing rather than diagnostic. It is the only thing
    that tells an empty ``digest`` meaning "three files are here and one carries
    no checksum" apart from one meaning "there is nothing here", and it is the
    single cell a human can read without recomputing anything.
    """

    digest: str
    member_count: int


def media_composition_payload(
    members: Sequence[MediaMember],
) -> dict[str, object]:
    """What determines a sequence's media composition.

    A named builder rather than a dict literal at the mint site, for the reason
    ``tracks_identity``'s three payload builders give: it lets the golden corpus
    pin the **wrapper**, not just the digest. Renaming ``"cameras"`` would move
    every stored composition in existence, and a corpus that called
    ``hash_params`` with a hand-built dict would stay green straight through it.

    The shape is a sorted list of ``[camera, [uid, ...]]`` pairs, ``camera=""``
    for single-camera media. Sorted outside, ordered inside -- see the module
    docstring. The outer sort is total because camera keys are unique by
    construction, so the comparison never descends into a uid list whose order is
    semantic.
    """
    by_camera: dict[str, list[MediaMember]] = {}
    for member in members:
        by_camera.setdefault(member.camera, []).append(member)
    return {
        "kind": "media_raw",
        "cameras": [
            [
                camera,
                [
                    member.uid
                    for member in sorted(group, key=lambda m: (m.video_order, m.uid))
                ],
            ]
            for camera, group in sorted(by_camera.items())
        ],
    }


def source_composition_payload(
    kind: str, members: Sequence[SourceMember]
) -> dict[str, object]:
    """What determines a sequence's composition over a root of raw files.

    ``kind`` is domain separation: the same set of members under two roots must
    not mint one digest, or a ``tracks_raw`` change would read as a ``labels_raw``
    one to anything comparing values without knowing which root it asked about.

    Raw sources have no within-sequence ordering -- no ``video_order``, no camera
    axis -- so the file list is sorted here, by the builder. It stays a list
    rather than a set so a legitimately duplicated file survives as two members.
    """
    return {
        "kind": kind,
        "files": sorted(
            [member.name, member.algo, member.digest] for member in members
        ),
    }


def _mint(
    payload: Mapping[str, object], members: int, complete: bool
) -> SequenceComposition:
    """Digest *payload*, or state honestly that it cannot be established."""
    if not complete:
        return SequenceComposition("", members)
    return SequenceComposition(hash_params(dict(payload)), members)


def media_composition(members: Sequence[MediaMember]) -> SequenceComposition:
    """Mint a sequence's ``media_raw`` composition.

    One member without a uid makes the whole composition unestablishable, not
    partially established: a digest over "the members that happened to have an
    identity" would compare equal to a genuinely different sequence whose missing
    member differed, which is a confident wrong answer where an empty is an
    honest one.
    """
    return _mint(
        media_composition_payload(members),
        len(members),
        all(member.uid for member in members),
    )


def tracks_raw_composition(members: Sequence[SourceMember]) -> SequenceComposition:
    """Mint a sequence's ``tracks_raw`` composition. Same completeness rule."""
    return _mint(
        source_composition_payload("tracks_raw", members),
        len(members),
        all(member.digest for member in members),
    )


def labels_raw_composition(members: Sequence[SourceMember]) -> SequenceComposition:
    """Mint a sequence's ``labels_raw`` composition. Same completeness rule.

    Uploaded label files and, in a later milestone, files projected from the
    Dolt scoring store land in the same root, so one composition covers both:
    membership is by index row, and the digest cannot tell -- nor need it --
    which writer put a member there.
    """
    return _mint(
        source_composition_payload("labels_raw", members),
        len(members),
        all(member.digest for member in members),
    )


CacheDisposition = Literal["serve", "recompute", "undetectable"]
"""What may be done with a cached entry, given what it recorded consuming.

Three answers rather than two. ``serve`` and ``recompute`` are the obvious
pair; ``undetectable`` is the case that has to be named separately or the rule
defeats the cache permanently.
"""


def cached_entry_disposition(recorded: str, current: str) -> CacheDisposition:
    """Whether a cached entry may be served, must be recomputed, or cannot be told.

    Fail closed means *recompute* here, not prompt: a library has no one to ask,
    and the cost of being wrong is CPU rather than data. But it has to converge,
    and that is what splits ``unknown`` in two.

    - **Both sides known and equal**: serve. The ordinary answer.
    - **Both known and different**: recompute. The source moved under an output
      still on disk.
    - **Exactly one side known**: recompute. Either the entry predates its
      composition column and nothing says what it was built from, or the
      projection that would say has gone. Recomputing resolves it: the row then
      records what is true now, and the next run serves. One cache miss.
    - **Neither side known**: ``undetectable``. Recomputing would resolve
      nothing, because the row it wrote would record the same empty and the next
      run would recompute again, forever. A dataset whose media was indexed
      before the sequence projection existed is in this state. Failing closed
      here would mean an unbounded recompute on every run of the features that
      declare a root. Serve it, and say that drift cannot be detected until the
      projection exists.

    An empty needs a companion saying which kind of empty it is, and here the
    companion is the other side.
    """
    if recorded and current:
        return "serve" if recorded == current else "recompute"
    if recorded or current:
        return "recompute"
    return "undetectable"


def compositions_disagree(recorded: str, current: str) -> bool:
    """Return whether a recorded and a current composition name different contents.

    A blank on either side is unknown, and unknown is not drift. A blank recorded
    cell is a row written before its composition column existed, and a blank
    current one is a projection that cannot be established now. Only two known
    values that differ disagree.
    """
    return bool(recorded) and bool(current) and recorded != current


def composition_drift(
    recorded: Mapping[tuple[str, str], str], current: Mapping[tuple[str, str], str]
) -> tuple[tuple[str, str], ...]:
    """Return the entries whose recorded composition disagrees with the current one.

    Each entry of *recorded* is compared with its cell in *current* under
    :func:`compositions_disagree`. A blank on either side, or an entry that
    *current* does not name, is not drift.

    Returns:
        The drifted entries, sorted.
    """
    return tuple(
        sorted(
            entry
            for entry, was in recorded.items()
            if compositions_disagree(was, current.get(entry, ""))
        )
    )


def input_part(own: str, inherited: str, state: str, summary_join: str) -> str:
    """One feature input's part of a downstream's ``consumed_input_composition``.

    The part is ``f"{own}/{inherited}"``: *own* is the upstream row's
    ``consumed_composition``, the composition of the roots it declares, and
    *inherited* its ``consumed_input_composition``, which carries what the
    upstream's own feature inputs recorded. A part with both halves, *state*
    and *summary_join* blank is ``""``. A non-blank *state*, the upstream row's
    ``consumed_model_state``, leads the part as ``f"{state}|{own}/{inherited}"``.
    A fit written again therefore moves the part of every row that reads it.
    A non-blank *summary_join*, the upstream row's ``consumed_summary_join``,
    leads the part and its state as
    ``f"join={summary_join};{state}|{own}/{inherited}"``, and the part is then
    never blank. An upstream entry merged under another rule therefore moves
    the part of every row that reads it, and a blank join adds nothing.

    The spelling is injective. *own*, *state* and *summary_join* hold none of
    ``/``, ``|`` and ``;``: they are digests, ``root=digest`` and
    ``field=digest`` pairs joined with ``,``, and key names joined with ``,``. A
    part's text before its first ``/`` is therefore its own prefix, whatever
    ``/``, ``+``, ``|`` or ``;`` *inherited* holds from deeper parts. That
    prefix carries a join exactly when it starts with ``join=``, which ends at
    its first ``;``, and a state exactly when the rest of it holds a ``|``.

    Args:
        own: The upstream row's ``consumed_composition``.
        inherited: The upstream row's ``consumed_input_composition``.
        state: The upstream row's ``consumed_model_state``.
        summary_join: The upstream row's ``consumed_summary_join``.
    """
    body = f"{own}/{inherited}" if own or inherited or state or summary_join else ""
    stated = f"{state}|{body}" if state else body
    return f"join={summary_join};{stated}" if summary_join else stated


def join_input_cells(per_input: Sequence[Mapping[Entry, str]]) -> dict[Entry, str]:
    """Per entry, the inputs' parts joined with ``+`` in input order.

    An input that names no part for an entry contributes a blank one, and an
    entry whose every part is blank is ``""``, the unknown a cache check reads as
    nothing recorded.

    Args:
        per_input: Each input's parts by entry, in declared input order.

    Returns:
        The joined cell of every entry that any input names.
    """
    entries = sorted({entry for parts in per_input for entry in parts})
    joined: dict[Entry, str] = {}
    for entry in entries:
        parts = [cells.get(entry, "") for cells in per_input]
        joined[entry] = "+".join(parts) if any(parts) else ""
    return joined


def blank_tracks_parts(
    parts: Sequence[InputTracksPart], entry: Entry
) -> list[tuple[str, str] | None]:
    """The sources of the inputs whose tracks part for *entry* is blank.

    Judged per input, because the joined cell is not blank while any part is
    known: ``X+`` reads as recorded although its second half cannot be checked.
    An input that did not resolve *entry* has no part of it, so a stacked run's
    other input is not listed. A feature input is named by its
    ``(storage, run_id)`` and the ``"tracks"`` input by ``None``.

    Args:
        parts: Each input's tracks part, in declared input order.
        entry: The entry to judge.
    """
    return [
        part.source
        for part in parts
        if entry in part.entries and not part.cells.get(entry, "")
    ]
