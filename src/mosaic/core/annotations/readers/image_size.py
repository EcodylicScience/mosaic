"""An image's pixel size, for the readers whose sources do not record it."""

from __future__ import annotations

from pathlib import Path

__all__ = ["image_size"]


def image_size(path: Path) -> tuple[int, int]:
    """The image's pixel size as ``(width, height)``.

    A reader whose source stores normalized coordinates, or none of the image's
    dimensions, needs it. Pillow is imported here rather than at module scope:
    ``core`` should not require an imaging library to be installed for the rest
    of this package to import, and only the readers that open an image need one.

    Args:
        path: An image file.

    Returns:
        The width and height in pixels.
    """
    from PIL import Image

    with Image.open(path) as image:
        return image.width, image.height
