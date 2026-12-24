"""A built-in track schema's name stays apart from an installed one's.

An installed schema is named ``<namespace>__<name>``. A built-in contains no
``__``, so a later built-in cannot take an installed schema's name.
"""

from __future__ import annotations

import pytest

from mosaic.core.schema import builtin_track_schemas

BUILT_IN_SCHEMAS = sorted(builtin_track_schemas())


@pytest.mark.parametrize("name", BUILT_IN_SCHEMAS)
def test_a_built_in_schema_name_has_no_double_underscore(name: str) -> None:
    assert "__" not in name
