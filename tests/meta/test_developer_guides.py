"""Each developer guide is one ``AGENTS.md``, and Claude Code reads it through an import.

Codex reads ``AGENTS.md`` and Claude Code reads ``CLAUDE.md``. A ``CLAUDE.md``
that holds only ``@AGENTS.md`` makes both read one file, so the two cannot drift.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Final

from tests.helpers import REPO_ROOT

GUIDE_TREES: Final = ("src", "tests")
IMPORT_LINE: Final = "@AGENTS.md\n"


def _guide_directories() -> Iterator[Path]:
    """The root, and each directory under the guide trees outside hidden ones."""
    yield REPO_ROOT
    for tree in GUIDE_TREES:
        for directory, subdirectories, _ in (REPO_ROOT / tree).walk():
            subdirectories[:] = [
                name
                for name in subdirectories
                if not name.startswith(".") and name != "__pycache__"
            ]
            yield directory


def test_every_claude_md_imports_its_agents_md() -> None:
    wrong: list[str] = []
    for directory in _guide_directories():
        agents = directory / "AGENTS.md"
        claude = directory / "CLAUDE.md"
        where = directory.relative_to(REPO_ROOT).as_posix()
        if agents.is_file() and not claude.is_file():
            wrong.append(f"{where}: AGENTS.md without a CLAUDE.md")
        elif claude.is_file() and not agents.is_file():
            wrong.append(f"{where}: CLAUDE.md without an AGENTS.md")
        elif claude.is_file() and claude.read_text(encoding="utf-8") != IMPORT_LINE:
            wrong.append(f"{where}: CLAUDE.md holds more than {IMPORT_LINE!r}")

    assert not wrong, f"move the guidance into AGENTS.md: {wrong}"


def test_the_walk_finds_the_guides() -> None:
    found = {
        directory.relative_to(REPO_ROOT).as_posix()
        for directory in _guide_directories()
        if (directory / "AGENTS.md").is_file()
    }

    assert {".", "tests", "src/mosaic/core"} <= found
