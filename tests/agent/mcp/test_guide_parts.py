"""The agent guide is split at its headings into parts that a client can show whole."""

from __future__ import annotations

import re
from typing import Final

from mosaic.agent import guide_text
from mosaic.agent.mcp.guide_parts import (
    MAX_PART_BYTES,
    PART_SUMMARIES,
    guide_contents,
    guide_parts,
    split_guide,
)

SHOWN_BYTES: Final = 2048
"""What Claude Code shows of a result that it finds too large."""


def test_the_parts_hold_the_whole_guide() -> None:
    assert "".join(part.text for part in guide_parts()) == guide_text()


def test_no_part_is_larger_than_a_client_shows_whole() -> None:
    over = {
        part.name: len(part.text.encode())
        for part in guide_parts()
        if len(part.text.encode()) > MAX_PART_BYTES
    }
    assert not over, f"split these at a ### heading of SKILL.md: {over}"


def test_every_part_has_a_stable_name_and_a_line_of_what_it_answers() -> None:
    names = [part.name for part in guide_parts()]
    assert len(names) == len(set(names)), "two headings of the guide share a name"
    assert all(re.fullmatch(r"[a-z][a-z-]*", name) for name in names), names
    # A renamed, added or removed heading changes an address, and fails here.
    assert names == list(PART_SUMMARIES)


def test_the_contents_list_fits_what_a_client_shows_and_names_every_part() -> None:
    contents = guide_contents()
    assert len(contents.encode()) < SHOWN_BYTES
    assert "mosaic://guide/" in contents
    for name, summary in PART_SUMMARIES.items():
        assert f"\n{name}: {summary}\n" in contents


def test_a_heading_inside_a_code_block_starts_no_part() -> None:
    text = (
        "---\nname: x\n---\n\n# Title\n\n## Mosaic's `run`\n\n```bash\n"
        "## a comment\n```\n\n#### Deeper\n\n### Sub part\n\ntail\n"
    )

    parts = split_guide(text)

    assert [(part.name, part.title) for part in parts] == [
        ("title", "Title"),
        ("mosaics-run", "Mosaic's `run`"),
        ("sub-part", "Sub part"),
    ]
    assert "".join(part.text for part in parts) == text
