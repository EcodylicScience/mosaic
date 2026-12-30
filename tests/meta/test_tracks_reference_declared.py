"""Each op declares the params field that names the tracks variant it reads.

A plan and a validation read ``Op.tracks_reference`` to substitute a step
reference and to check what it names. An op with such a field and no declaration
would get the run id of the step it names.
"""

from __future__ import annotations

import pytest

from mosaic.core.pipeline.ops import OPS
from mosaic.tracking import register_ops

# The op registry fills on an explicit call, not on importing the package.
register_ops()


@pytest.mark.parametrize("kind", sorted(OPS))
def test_an_op_declares_the_field_that_names_its_tracks(kind: str) -> None:
    op = OPS[kind]
    named = {name for name in op.Params.model_fields if name.endswith("tracks_run_id")}

    assert named == ({op.tracks_reference} - {""})
