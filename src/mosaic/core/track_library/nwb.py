"""Track converters for Neurodata Without Borders (NWB) files.

The converters read a file through ``pynwb`` and ``ndx-pose``, which the ``nwb``
extra installs. They import both only when they read a file.
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mosaic.optional_dependency import OptionalModule

__all__ = ["nwb_prerequisites"]


@cache
def nwb_prerequisites() -> tuple[OptionalModule, ...]:
    """Return the prerequisites that name the ``pynwb`` and ``ndx-pose`` packages.

    Every reader of an NWB file lists them, and their ``load`` imports the package
    or refuses with the install line of the ``nwb`` extra.

    Built on the first call, because ``optional_dependency`` imports
    ``mosaic.core.pipeline``, which importing ``mosaic.core.track_library`` must
    not load.
    """
    from mosaic.optional_dependency import OptionalModule

    purpose = "reading NWB files"
    return (
        OptionalModule("pynwb", "nwb", purpose),
        OptionalModule("ndx_pose", "nwb", purpose),
    )
