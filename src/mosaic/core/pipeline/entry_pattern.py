"""The names that the ``entry_pattern`` of a media source gives a video.

The pattern is searched in the video's path below the source, and its named groups
give the ``group``, the ``sequence`` and the ``camera``. No file is opened. A scan can
name every video before it probes one.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from mosaic.core.entry import Entry, validate_entry_name, validate_group_name
from mosaic.core.pipeline.tracks_raw_index import (
    SequenceCaptureError,
    path_below,
    source_label,
)

__all__ = ["EntryPatternRule", "PatternNames", "entry_pattern_rule"]


@dataclass(frozen=True, slots=True)
class PatternNames:
    """What a path names.

    Attributes:
        group: The group, ``""`` where the pattern names none.
        sequence: The sequence.
        camera: The camera, ``""`` where the pattern names none.
    """

    group: str
    sequence: str
    camera: str

    @property
    def entry(self) -> Entry:
        """The ``(group, sequence)`` that the path names."""
        return (self.group, self.sequence)


type EntryPatternRule = Callable[[Path], PatternNames | None]
"""A function of a video's path that returns its names, or ``None`` for a miss."""


def entry_pattern_rule(
    pattern: str, *, path_root: Path, source: str
) -> EntryPatternRule:
    """Return the rule that names a video from its path below *path_root*.

    Args:
        pattern: A regular expression with a group named ``sequence``, and
            optionally ``group`` and ``camera``.
        path_root: The folder that the pattern is searched below.
        source: The id of the media source, for the message of a refusal.

    Returns:
        The rule. A ``group`` or a ``camera`` that took no part in the match is
        ``""``.

    Raises:
        SequenceCaptureError: From the rule, when the pattern matches a path but its
            ``sequence`` took no part in the match or matched nothing but blanks.
        ValueError: From the rule, when a name cannot be used in an entry. Both
            messages name the file, the source and the pattern.
    """
    compiled = re.compile(pattern)

    def names_of(path: Path) -> PatternNames | None:
        found = compiled.search(path_below(path_root, path))
        if found is None:
            return None
        captured = found.groupdict()
        names = PatternNames(
            group=captured.get("group") or "",
            sequence=captured["sequence"] or "",
            camera=captured.get("camera") or "",
        )
        who = f"entry_pattern {pattern!r} of {source_label(source)}"
        if not names.sequence.strip():
            message = (
                f"{who} matches {path} but its group 'sequence' took no part in the "
                "match or matched nothing but blanks, so it names no sequence"
            )
            raise SequenceCaptureError(message)
        try:
            _ = validate_group_name(names.group)
            _ = validate_entry_name(names.sequence, "sequence")
            _ = validate_entry_name(names.camera, "camera")
        except ValueError as error:
            message = f"{who} names {path} by a name that is refused: {error}"
            raise ValueError(message) from error
        return names

    return names_of
