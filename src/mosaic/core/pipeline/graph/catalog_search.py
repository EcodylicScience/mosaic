"""The step types of the catalog index that a query matches, most relevant first.

A query and a step type's name are compared as words: lowercase, with spaces,
hyphens and underscores alike, so ``speed_angvel``, ``speed angvel`` and
``Speed-Angvel`` name ``speed-angvel``. Every word of a query must occur in a
step type's name, summary, keywords or category for it to match. When no step
type matches every word, the step types that match some of the words come back
instead, the more words the better, and :func:`unmatched_words` names the words
that no step type has.

:func:`catalog_listing` lists the matches by name within a character budget.

The module imports nothing beyond the standard library at run time, so a search
loads neither the feature library nor pandas.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

if TYPE_CHECKING:
    from mosaic.core.spaces import TrackSpace

    from .wire import CatalogIndexEntry

_SEPARATORS: Final = re.compile(r"[\s_-]+")

_KEY_WIDTH: Final = 6
"""The digits of each number in a ranking key, so that keys compare as strings."""

_LAST_FULL_TIER: Final = 4
"""The last tier of a full match. A partial match's tier is this plus its missed words."""

_MIN_SUMMARY_CHARS: Final = 16
"""The shortest summary a listing keeps. Below it, a listing names the step types alone."""

_ELLIPSIS: Final = "..."


@dataclass(frozen=True, slots=True)
class CatalogMatch:
    """One step type that a query matches, with its place in relevance order.

    Attributes:
        entry: The step type's index row.
        key: The tuple that orders the matches of one query, best first. Its
            parts are strings, so a page cursor can record it.
    """

    entry: CatalogIndexEntry
    key: tuple[str, ...]


def _computes_in_track_space(entry: CatalogIndexEntry, space: TrackSpace) -> bool:
    """Whether *entry* computes in *space*, or in no space at all.

    A feature computes in the spaces it declares. An op and ``tracks`` declare
    none, which this counts as computing in every space.
    """
    return not entry.track_spaces or space in entry.track_spaces


def filter_catalog(
    entries: Iterable[CatalogIndexEntry],
    *,
    type: Literal["feature", "op", "tracks"] | None = None,
    category: str | None = None,
    track_space: TrackSpace | None = None,
    available_only: bool = False,
    lane: str | None = None,
) -> list[CatalogIndexEntry]:
    """Return the entries of *entries* that satisfy every filter given.

    Filter before :func:`search_catalog`, so that a query with no whole match
    among the kept entries still lists their partial matches.

    Args:
        entries: The step types to filter.
        type: Keep this type only.
        category: Keep this category only.
        track_space: Keep the entries that compute in this space, per
            :func:`_computes_in_track_space`.
        available_only: Leave out the entries this installation cannot run.
        lane: Keep the entries whose work is offered to this queue only.
    """
    return [
        entry
        for entry in entries
        if (type is None or entry.type == type)
        and (category is None or entry.category == category)
        and not (available_only and entry.unavailable)
        and (lane is None or entry.lane == lane)
        and (track_space is None or _computes_in_track_space(entry, track_space))
    ]


def _search_words(text: str) -> tuple[str, ...]:
    """Return the lowercase words of *text*, split on spaces, hyphens and underscores."""
    return tuple(word for word in _SEPARATORS.split(text.lower()) if word)


def search_catalog(
    entries: Iterable[CatalogIndexEntry], query: str
) -> list[CatalogMatch]:
    """Return the entries that match *query*, most relevant first.

    These are the entries that match every word of *query*. When no entry
    matches every word, the entries that match some of them return instead, with
    the most matched words first. The tier of a partial match is 4 plus the
    number of words it misses, so it sorts after every full match.

    The ranking tiers of a full match, best first:

    0. The query's words are the name's words.
    1. Each word equals or begins a word of the name.
    2. Each word occurs in the name.
    3. Some words occur in the name and the rest in the summary, keywords or
       category.
    4. The words occur in the summary, keywords or category only.

    The keywords count as summary text. Within a partial match's tier, the
    entries rank by the tiers above, taken over the words each matches.

    Within a tier an entry ranks higher with more words that equal a word of the
    name or its singular, then with fewer words found only in the category,
    then with a shorter name, then by name. A query without words matches every
    entry, ordered by name. Every key has the same parts, whatever the query.
    """
    words = _search_words(query)
    matches = [
        match for entry in entries if (match := _match(entry, words)) is not None
    ]
    full = [match for match in matches if int(match.key[0]) <= _LAST_FULL_TIER]
    if full:
        matches = full
    return sorted(matches, key=lambda match: match.key)


def unmatched_words(
    entries: Iterable[CatalogIndexEntry], query: str
) -> tuple[str, ...]:
    """Return the words of *query* that occur in no entry, in the query's order.

    A word occurs in an entry when it is in the entry's name, summary, keywords
    or category. A query that some entry matches whole has no such word.
    """
    words = _search_words(query)
    found = [False] * len(words)
    for entry in entries:
        found = [
            seen or any(flags)
            for seen, flags in zip(found, _occurrences(entry, words), strict=True)
        ]
    return tuple(dict.fromkeys(word for word, seen in zip(words, found) if not seen))


def _occurrences(
    entry: CatalogIndexEntry, words: Sequence[str]
) -> list[tuple[bool, bool, bool]]:
    """Return, for each word, whether it is in the entry's name, summary and category."""
    name = " ".join(_search_words(entry.name))
    summary = " ".join((entry.summary, *entry.keywords)).lower()
    category = entry.category.lower()
    return [(word in name, word in summary, word in category) for word in words]


def _match(entry: CatalogIndexEntry, words: Sequence[str]) -> CatalogMatch | None:
    """Return *entry* ranked against *words*, ``None`` when no word is in it."""
    if not words:
        return CatalogMatch(entry=entry, key=_key(entry, (0, 0, 0, 0, 0)))
    tokens = _search_words(entry.name)
    name = " ".join(tokens)
    occurrences = _occurrences(entry, words)
    present = [
        word for word, flags in zip(words, occurrences, strict=True) if any(flags)
    ]
    if not present:
        return None
    kept = [flags for flags in occurrences if any(flags)]
    in_name = [flags[0] for flags in kept]
    in_summary = [flags[1] for flags in kept]
    in_category = [flags[2] for flags in kept]
    if " ".join(present) == name:
        tier = 0
    elif all(any(token.startswith(word) for token in tokens) for word in present):
        tier = 1
    elif all(in_name):
        tier = 2
    elif any(in_name):
        tier = 3
    else:
        tier = 4
    inexact = sum(word not in tokens and f"{word}s" not in tokens for word in present)
    category_only = sum(
        found_in_category and not (found_in_name or found_in_summary)
        for found_in_name, found_in_summary, found_in_category in zip(
            in_name, in_summary, in_category, strict=True
        )
    )
    missed = len(words) - len(present)
    if missed:
        numbers = (_LAST_FULL_TIER + missed, tier, inexact, category_only)
    else:
        numbers = (tier, 0, inexact, category_only)
    numbers = (*numbers, len(entry.name))
    return CatalogMatch(entry=entry, key=_key(entry, numbers))


def _key(entry: CatalogIndexEntry, numbers: tuple[int, ...]) -> tuple[str, ...]:
    """Return the ranking key of *entry*: *numbers* zero-padded, then its name."""
    return (*(f"{number:0{_KEY_WIDTH}d}" for number in numbers), entry.name)


type CatalogListing = dict[str, dict[str, str]]
"""Step type names by category, each with its summary, shortened or empty."""


def catalog_listing(
    entries: Iterable[CatalogIndexEntry], budget: int
) -> CatalogListing:
    """List *entries* by category, name to summary, within *budget* characters.

    Categories are in the order of their first entry, and names in the order
    given. When the compact JSON of the listing would exceed *budget*, every
    summary is cut at a word to one common length, the longest that fits,
    ending in ``...``. When no summary of at least ``_MIN_SUMMARY_CHARS`` fits,
    the summaries are empty and the listing names the step types alone.

    Args:
        entries: The index rows to list, in the order to list them.
        budget: The most characters of the listing's compact JSON.

    Returns:
        A mapping of category to a mapping of name to summary.
    """
    rows = tuple(entries)
    full = _listing(rows, None)
    if _length(full) <= budget:
        return full
    longest = max(len(entry.summary) for entry in rows)
    for limit in range(longest - 1, _MIN_SUMMARY_CHARS - 1, -1):
        shortened = _listing(rows, limit)
        if _length(shortened) <= budget:
            return shortened
    return _listing(rows, 0)


def _listing(rows: Sequence[CatalogIndexEntry], limit: int | None) -> CatalogListing:
    """Group *rows* by category, each summary shortened to *limit* characters."""
    listed: CatalogListing = {}
    for entry in rows:
        summary = entry.summary if limit is None else _shorten(entry.summary, limit)
        listed.setdefault(entry.category, {})[entry.name] = summary
    return listed


def _shorten(text: str, limit: int) -> str:
    """Return *text* cut at a word to at most *limit* characters, ending in ``...``.

    Text that fits is returned whole, and text with no word that fits as ``""``.
    """
    if len(text) <= limit:
        return text
    room = limit - len(_ELLIPSIS)
    if room <= 0:
        return ""
    head = text[:room]
    if text[room] != " ":
        head = head.rpartition(" ")[0]
    head = head.rstrip(" ,;:")
    return f"{head}{_ELLIPSIS}" if head else ""


def _length(listed: CatalogListing) -> int:
    """Return the length of *listed* as compact JSON, as a wire model writes it."""
    return len(json.dumps(listed, ensure_ascii=False, separators=(",", ":")))
