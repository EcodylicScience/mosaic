"""Choosing a CUDA device for a tool that takes none by argument.

``CUDA_VISIBLE_DEVICES`` is what selects the card for a subprocess whose own
options name no device, or name only a family. A caller that sends an index lays
this variable over the subprocess environment.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

__all__ = ["CUDA_VISIBLE_DEVICES", "visible_devices"]

CUDA_VISIBLE_DEVICES: Final = "CUDA_VISIBLE_DEVICES"
"""The variable that selects which GPUs a CUDA process sees."""


def visible_devices(indices: Sequence[str], inherited: str | None) -> str:
    """*indices* as a ``CUDA_VISIBLE_DEVICES`` value, read within *inherited*.

    Where a ``CUDA_VISIBLE_DEVICES`` is *inherited*, an index counts within it:
    ``0`` is its first entry, not physical GPU 0. Replacing the list would send a
    run to a card that another job holds.

    Args:
        indices: CUDA indices as digit strings, in the order to name them.
        inherited: The ``CUDA_VISIBLE_DEVICES`` of the launching process, or
            ``None`` where it sets none.

    Returns:
        The value to set.

    Raises:
        ValueError: An index names a device that the inherited list does not
            hold.
    """
    if inherited is None:
        return ",".join(indices)
    visible = [entry.strip() for entry in inherited.split(",") if entry.strip()]
    beyond = [index for index in indices if int(index) >= len(visible)]
    if beyond:
        msg = (
            f"device index {', '.join(beyond)} is beyond the {len(visible)} "
            f"device(s) this process may use (CUDA_VISIBLE_DEVICES="
            f"{inherited!r}); indices count within that list"
        )
        raise ValueError(msg)
    return ",".join(visible[int(index)] for index in indices)
