"""The agent guide split at its headings, for a client that cannot show it whole.

A client may cut a large resource down to a preview of its first 2 KB. The server
therefore serves a contents list, :func:`guide_contents`, and one resource per
part of ``SKILL.md``. A part runs from a ``#``, ``##`` or ``###`` heading to the
next, so the parts in order are the guide, and no text of it is kept twice.

A part's name is its heading in lower case with hyphens, and is its address,
``mosaic://guide/{section}``, which other text may point to.

The module imports only the standard library and :mod:`mosaic.agent`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

from mosaic.agent import guide_text

__all__ = [
    "MAX_PART_BYTES",
    "PART_SUMMARIES",
    "GuidePart",
    "guide_contents",
    "guide_parts",
    "split_guide",
]

MAX_PART_BYTES: Final = 20_000
"""The most UTF-8 bytes a part of the guide may hold.

Claude Code 2.1.355 delivered a resource result of 42,864 characters whole and cut
one of 51,000 to its preview. The result is the text inside JSON, which escaping
makes longer. The limit is under half of what arrived whole. A part that outgrows
it takes a ``###`` heading in ``SKILL.md``.
"""

PART_SUMMARIES: Final[dict[str, str]] = {
    "using-mosaic-in-a-project": "ground rules, bug reports",
    "reading-this-guide-in-parts": "reading it in a shell",
    "mosaic-in-brief": "what mosaic does",
    "the-workflow-end-to-end": "from new dataset to results",
    "finding-answers-for-this-version": "docs, help cards, reports",
    "python-entry-points": "which module to import",
    "installation": "extras, environments, licenses",
    "dataset-files": "dataset.yaml, what not to edit",
    "moving-or-sharing-a-dataset": "export, import",
    "bringing-data-in": "scan, convert, cameras",
    "arenas-and-sequence-tags": "tanks, regions, tags",
    "track-tables": "columns, units, posture",
    "tables-from-particular-tools": "3D, Tracktor, idTracker",
    "time-labels-and-keypoints": "gaps, dropped rows",
    "converters-and-raw-files": "SLEAP, NWB, TRex files",
    "running-features": "run ids, refits, variants",
    "derived-columns-and-movement": "new columns, smoothing",
    "aggregates-neighbors-and-events": "summaries, social",
    "reusing-fits-and-partial-runs": "pins, failed entries",
    "inputs-rows-and-entries": "joining several inputs",
    "behavior-models-pairs-and-spectra": "arhmm, wavelet",
    "custom-features": "writing your own feature",
    "trackers-pose-models-and-annotations": "tracking, training",
    "pipelines-and-inventory": "recipes, refusals",
    "reading-results-with-labels": "scoring, classifiers",
    "mosaics-mcp-tools": "recipes through MCP",
    "results-and-confirmations": "reports, confirm",
    "waiting-workers-and-memory": "long runs, GPUs, deletion",
    "pitfalls": "locks, ffmpeg, scans",
    "examples": "worked examples",
}
"""One line on what each part answers, by the part's name, in the guide's order."""

_HEADING: Final = re.compile(r"#{1,3} +(?P<title>.+?) *$")
"""A heading that starts a part."""

_FENCE: Final = "```"


@dataclass(frozen=True, slots=True)
class GuidePart:
    """One part of the guide.

    Attributes:
        name: Its address below ``mosaic://guide/``.
        title: Its heading.
        text: Its text, heading included.
    """

    name: str
    title: str
    text: str


def _name_of(title: str) -> str:
    """Return *title* in lower case, its words joined by hyphens."""
    plain = title.lower().replace("'", "").replace("`", "")
    return re.sub(r"[^a-z0-9]+", "-", plain).strip("-")


def split_guide(text: str) -> tuple[GuidePart, ...]:
    """Split *text* before each ``#``, ``##`` and ``###`` heading outside a code block.

    What precedes the first heading belongs to the first part, so the parts'
    texts joined are *text*.
    """
    starts: list[tuple[int, str]] = []
    offset = 0
    fenced = False
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith(_FENCE):
            fenced = not fenced
        elif not fenced and (heading := _HEADING.match(line.rstrip("\n"))):
            starts.append((offset, heading["title"]))
        offset += len(line)
    begins = [0, *(start for start, _ in starts[1:])]
    ends = [*begins[1:], len(text)]
    return tuple(
        GuidePart(name=_name_of(title), title=title, text=text[begin:end])
        for (_, title), begin, end in zip(starts, begins, ends, strict=False)
    )


def guide_parts() -> tuple[GuidePart, ...]:
    """Return the parts of the installed guide, in its order.

    Raises:
        FileNotFoundError: The installation holds no guide.
    """
    return split_guide(guide_text())


def guide_contents() -> str:
    """Return the contents list of the installed guide.

    Raises:
        FileNotFoundError: The installation holds no guide.
    """
    lines = [
        "# Contents of the mosaic agent guide",
        "",
        "Read only the part you need, at mosaic://guide/{section}. Each line is",
        "{section}, the part's heading in hyphens, and what it answers.",
        "",
        *(f"{part.name}: {PART_SUMMARIES[part.name]}" for part in guide_parts()),
    ]
    return "".join(f"{line}\n" for line in lines)
