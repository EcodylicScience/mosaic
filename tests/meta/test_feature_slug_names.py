"""A built-in feature slug leaves ``__`` to the features of installed packages.

An installed feature is named ``<namespace>__<name>``, and a built-in slug is
lowercase words joined by single hyphens, so a later built-in cannot take an
installed feature's name.
"""

from __future__ import annotations

import re

import pytest

from mosaic.behavior.feature_library.registry import builtin_features

SLUG = re.compile(r"[a-z0-9]+(-[a-z0-9]+)*")
BUILT_IN_SLUGS = sorted(cls.name for cls in builtin_features().values())


@pytest.mark.parametrize("slug", BUILT_IN_SLUGS)
def test_a_built_in_slug_is_lowercase_words_joined_by_single_hyphens(
    slug: str,
) -> None:
    assert SLUG.fullmatch(slug)
