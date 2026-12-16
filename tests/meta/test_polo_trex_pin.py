"""The install page builds TRex's POLO environment at the commit mosaic's POLO lock pins.

The page tells the user which commit of the POLO fork to install over TRex's
Ultralytics, and ``polo-env/uv.lock`` pins the commit that mosaic's own POLO
environment runs. A commit changed in one leaves TRex loading models that the
other environment trains with another fork.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

from tests.helpers import REPO_ROOT

_INSTALL_PAGE: Final = Path("docs", "installation.md")
_POLO_LOCK: Final = Path("src", "mosaic", "tracking", "external", "polo-env", "uv.lock")
_FORK: Final = "github.com/mooch443/POLO"
_PAGE_PIN: Final = re.compile(rf"{re.escape(_FORK)}(?:\.git)?@([0-9a-f]{{40}})\b")
_LOCK_PIN: Final = re.compile(rf"{re.escape(_FORK)}(?:\.git)?#([0-9a-f]{{40}})\b")


def test_the_install_page_pins_the_commit_of_the_polo_lock() -> None:
    page = (REPO_ROOT / _INSTALL_PAGE).read_text(encoding="utf-8")
    lock = (REPO_ROOT / _POLO_LOCK).read_text(encoding="utf-8")

    on_page = _PAGE_PIN.findall(page)
    locked = _LOCK_PIN.findall(lock)

    assert len(locked) == 1, f"{_POLO_LOCK} pins the fork {len(locked)} times"
    assert on_page == locked, (
        f"{_INSTALL_PAGE} installs the fork at {on_page}, and {_POLO_LOCK} pins {locked}"
    )
