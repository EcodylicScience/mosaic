"""The worktree skill's teardown removes the mutation worktree of the branch.

``mutate`` keeps a detached worktree beside the branch's worktree, named
``.<branch>-mutate``, for its next run. Teardown that leaves it behind keeps it
registered in ``git worktree list`` and on disk after the branch is gone.
"""

from __future__ import annotations

import re
from typing import Final

from tests.helpers import REPO_ROOT

SKILL: Final = REPO_ROOT / ".claude" / "skills" / "mosaic-worktree" / "SKILL.md"
REMOVAL: Final = "git worktree remove --force .claude/worktrees/.<branch>-mutate"
BRANCH_DELETION: Final = "git branch -d <branch>"


def _finish_section() -> str:
    text = SKILL.read_text(encoding="utf-8")
    start = text.index("\n## Finish\n") + 1
    following = re.search(r"\n## ", text[start:])
    return (
        text[start:] if following is None else text[start : start + following.start()]
    )


def test_teardown_removes_the_mutation_worktree() -> None:
    assert REMOVAL in _finish_section(), "the teardown does not run " + REMOVAL


def test_the_mutation_worktree_is_removed_before_the_branch_is_deleted() -> None:
    section = _finish_section()
    assert 0 <= section.find(REMOVAL) < section.find(BRANCH_DELETION)
