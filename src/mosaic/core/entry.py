"""What a run covers: the ``(group, sequence)`` pair, importing the standard library only.

A leaf module on purpose, for the reason :mod:`mosaic.core.json_value` is one.
Both aliases began in :mod:`mosaic.core.pipeline.inventory.model`, which a
parameter model cannot import without pointing ``types`` at a package ``graph``
and ``tracking`` already import. Declaring the pair here lets a scope name the
entries a run covers while every edge keeps pointing one way.

Every consumer imports the aliases and the token parser from here,
:mod:`mosaic.core.pipeline.inventory.model` included. That module re-exports
neither alias, and :mod:`mosaic.core.helpers` does not re-export the parser.
One import path per name.

The entry key and the safe-name encoding it is built from are defined here too, so
a reader of run-logs and failure records can name an entry without loading pandas.
:mod:`mosaic.core.helpers` re-exports those four functions, because mosaic-api
imports them from there. The entry-name rule (:func:`validate_entry_name`) is
defined here as well.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from urllib.parse import quote, unquote

__all__ = [
    "CameraEntry",
    "Entry",
    "EntryKeyCollisionError",
    "entry_key_collision",
    "entry_label",
    "entry_token",
    "from_safe_name",
    "make_entry_key",
    "parse_camera_entry_token",
    "parse_entry_key",
    "parse_entry_label",
    "parse_entry_tokens",
    "to_safe_name",
    "validate_entry_name",
    "validate_group_name",
]


type Entry = tuple[str, str]
"""``(group, sequence)`` -- what a feature run, a tracks table or a tracker covers.

A tuple rather than a model: it is a key, used in a ``frozenset`` and as a
dictionary key throughout ``inventory``, ``graph`` and ``tracking``. It renders
in a JSON Schema as a two-item ``prefixItems`` array.
"""

type CameraEntry = tuple[str, str, str]
"""``(group, sequence, camera)`` -- what a frame run covers.

The camera axis is part of the key rather than a detail: the cameras of one
recording share a ``(group, sequence)``, so without it a run that extracted one
camera would read as covering the entry and the other camera would never be seen
as missing.
"""


def parse_entry_tokens(tokens: Iterable[str] | None) -> list[Entry]:
    """``["group:sequence", ...]`` as ``[(group, sequence), ...]``.

    The grammar a user types when naming entries on a command line or in an op's
    ``entries`` parameter, as distinct from
    :func:`parse_entry_key`, which reads the ``__``-joined
    key those entries are *stored* under.

    Splits on the **first** ``:``, so a sequence name containing one keeps it.
    A token with no ``:`` is a bare sequence in the empty group, which is the
    common case rather than the edge: every dataset the control plane creates has
    ``group=""``, and ``make_entry_key("", seq)`` is just ``seq``. Rejecting it
    would mean a user has to type a colon to say nothing.
    """
    pairs: list[Entry] = []
    for token in tokens or []:
        group, separator, sequence = token.partition(":")
        pairs.append((group, sequence) if separator else ("", group))
    return pairs


def parse_camera_entry_token(token: str) -> Entry | CameraEntry:
    """Parse ``group:sequence`` or ``group:sequence/camera`` as an entry.

    The grammar of :func:`parse_entry_tokens` with a camera suffix after the first
    ``/``, which no entry name holds (:func:`validate_entry_name`). Only a record of the
    entries a batch owes names a camera this way. A token of an entry on a command line
    or in an op's ``entries`` parameter does not.

    Args:
        token: The token.

    Returns:
        The entry, or the camera entry when the token has a suffix.

    Raises:
        ValueError: The token names no sequence, or has a ``/`` and no camera after it.
    """
    named, separator, camera = token.partition("/")
    ((group, sequence),) = parse_entry_tokens([named])
    if not sequence:
        msg = f"{token!r} names no sequence"
        raise ValueError(msg)
    if not separator:
        return (group, sequence)
    if not camera:
        msg = f"{token!r} names no camera after the '/'"
        raise ValueError(msg)
    return (group, sequence, camera)


def entry_token(group: str, sequence: str) -> str:
    """Return the token that names an entry to a person: ``group:sequence``.

    A sequence in the empty group is its bare name, as
    :func:`parse_entry_tokens` reads a token without a ``:``.
    """
    return f"{group}:{sequence}" if group else sequence


# Characters that turn an entry name into more than one path component. NUL is
# rejected by every filesystem; the two separators are the ones that silently
# nest a directory where a single component was meant.
_ENTRY_NAME_FORBIDDEN: tuple[tuple[str, str], ...] = (
    ("/", "forward slash"),
    ("\\", "backslash"),
    ("\x00", "NUL"),
)

_SEQUENCE_ADVICE = (
    "Join the levels with '__' instead, which parse_hierarchy reads by default. "
    "A joined sequence in the empty group must not spell another entry's group "
    "and sequence, which share its key."
)

_ENTRY_NAME_ADVICE: dict[str, str] = {
    "group": "Join the levels with '_' instead.",
    "camera": "Name the camera as the media index does, without a separator.",
}
"""What a refusal advises, by field. Any other field is read as a sequence."""


def validate_entry_name(value: str, field: str) -> str:
    """Reject a ``group``, ``sequence`` or ``camera`` that cannot be one path component.

    mosaic itself survives a ``/`` -- :func:`to_safe_name` percent-encodes it, so
    ``tracks/`` stays flat and every lookup round-trips. The constraint is one
    layer out: in the control plane an entry name *is* a directory name, where
    ``sequence_of()`` splits on the first ``/`` and the media directory
    interpolates the name straight into a path. A name that cannot round-trip
    there is not a name mosaic should mint.

    Enforced at the **write** boundaries only -- where a name is chosen -- and at
    none of the read paths. A dataset whose index already holds a slash-bearing
    name keeps resolving exactly as it did, which is what makes this additive
    rather than a migration.

    Returns *value* unchanged, so it can wrap an assignment.

    Raises:
        ValueError: naming the offending character and the field it was in.
    """
    for char, name in _ENTRY_NAME_FORBIDDEN:
        if char in value:
            advice = _ENTRY_NAME_ADVICE.get(field, _SEQUENCE_ADVICE)
            raise ValueError(
                f"{field} may not contain a {name}: {value!r}. An entry name has "
                f"to be usable as a single path component. {advice}"
            )
    return value


def validate_group_name(value: str) -> str:
    """Reject a group that is not one path component or that breaks its key.

    A group is the level of a key before its first ``__``
    (:func:`parse_entry_key`). A group that holds ``__`` would read back as a
    shorter group and a longer sequence, and a group that ends in ``_`` would
    run into the separator (``wt_`` and ``b`` key as ``wt___b``, which reads
    back as ``wt`` and ``_b``). A group named from several folders joins them
    with ``_``. A sequence may hold ``__``, which ``parse_hierarchy`` reads as
    further levels.

    Enforced at the write boundaries, as :func:`validate_entry_name` is, and on
    no read path.

    Returns *value* unchanged, so it can wrap an assignment.

    Raises:
        ValueError: naming the group and the rule, or the character
            :func:`validate_entry_name` refuses.
    """
    _ = validate_entry_name(value, "group")
    if "__" in value or value.endswith("_"):
        raise ValueError(
            f"group {value!r} may not contain '__' or end in '_', which would "
            "run into the '__' that separates a group from its sequence in an "
            "entry key. Name a group from several folders with a single '_' "
            "between them, and rename a folder or a group that holds '__' or "
            "ends in '_'."
        )
    return value


def to_safe_name(s: str) -> str:
    """Return *s* stripped and percent-encoded as one path component."""
    return quote(s.strip(), safe="")


def from_safe_name(safe: str) -> str:
    """Return the name that :func:`to_safe_name` encoded as *safe*."""
    return unquote(safe)


def make_entry_key(group: str, sequence: str) -> str:
    """Return the composite key of a (group, sequence) dataset entry.

    The key is the filename stem that the pipeline uses throughout:
    ``{safe_group}__{safe_seq}`` when group is non-empty, else ``{safe_seq}``.

    ``group`` is a namespace, or the recording that a continuous group's
    sequences divide. An empty one yields a flat ``{safe_seq}`` key. Sequences
    are categorized by tags (mosaic-api) and selected with
    ``run_feature(scope=Scope(entries=...))``.

    Two entries can share a key: ``("", "a__b")`` and ``("a", "b")`` both key
    as ``a__b``. A write refuses the second through
    ``Dataset.refuse_entry_key_collision``.
    """
    safe_group = to_safe_name(group) if group else ""
    safe_seq = to_safe_name(sequence)
    return f"{safe_group + '__' if safe_group else ''}{safe_seq}"


def entry_label(entry: Sequence[str]) -> str:
    """Return the label of *entry* in a run-log: its key, and its camera if it has one.

    Args:
        entry: ``(group, sequence)``, or ``(group, sequence, camera)``. An empty
            camera names the entry itself.
    """
    key = make_entry_key(entry[0], entry[1])
    return f"{key}/{entry[2]}" if len(entry) > 2 and entry[2] else key


def parse_entry_key(key: str) -> tuple[str, str]:
    """Return the ``(group, sequence)`` that :func:`make_entry_key` built *key* from.

    A key without ``__`` is a sequence in the empty group. Every dataset the
    control plane creates has ``group=""``. A key written before collisions were
    refused may belong to ``("", "a__b")`` and parses as ``("a", "b")``.

    The key is split on the first ``__``, as it was built. The group never holds
    ``__`` or ends in ``_`` (:func:`validate_group_name`), and a sequence
    containing ``__`` (which ``parse_hierarchy`` reads as further levels) keeps
    it. Both halves are percent-decoded, and a name that needed encoding
    round-trips.
    """
    safe_group, separator, safe_sequence = key.partition("__")
    if not separator:
        return "", from_safe_name(key)
    return from_safe_name(safe_group), from_safe_name(safe_sequence)


def parse_entry_label(label: str) -> tuple[str, str, str]:
    """Return the ``(group, sequence, camera)`` of an :func:`entry_label` result.

    The camera is split off at the first ``/``, which no entry key holds, and ``""``
    when the label names none. The rest parses as :func:`parse_entry_key` does.
    """
    key, _, camera = label.partition("/")
    group, sequence = parse_entry_key(key)
    return group, sequence, camera


class EntryKeyCollisionError(ValueError):
    """Raised when a written entry would share its key with a different entry."""


def entry_key_collision(
    written: Iterable[Entry], existing: Iterable[Entry]
) -> str | None:
    """Return why a new entry's :func:`make_entry_key` names a different entry.

    An entry of *written* that *existing* already contains is not new. A
    collision recorded before this check therefore keeps resolving, and a
    rewrite of its rows is accepted. A new entry is checked against *existing*
    and against the rest of *written*.

    Returns:
        A message naming both entries and their shared key, or ``None`` when
        no new entry collides.
    """
    held = set(existing)
    batch = set(written)
    by_key: dict[str, set[Entry]] = {}
    for entry in held | batch:
        by_key.setdefault(make_entry_key(*entry), set()).add(entry)
    for entry in sorted(batch - held):
        key = make_entry_key(*entry)
        others = sorted(by_key[key] - {entry})
        if others:
            return (
                f"entry {entry!r} would be stored under the key {key!r}, which "
                f"entry {others[0]!r} already names. A key joins the group and "
                "the sequence with '__', and the two entries cannot be told "
                "apart on disk. Rename one of them."
            )
    return None
