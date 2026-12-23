"""``mosaic.behavior`` serves neither ``media`` nor ``tracking``.

They are ``mosaic.core.media`` and ``mosaic.tracking``.
"""

from __future__ import annotations

import pytest

from mosaic import behavior


@pytest.mark.parametrize("name", ["media", "tracking"])
def test_an_old_import_route_is_gone(name: str) -> None:
    with pytest.raises(AttributeError):
        _ = getattr(behavior, name)
    with pytest.raises(ImportError):
        exec(f"from mosaic.behavior import {name}")
