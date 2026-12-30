"""Read a camera's ``frametimes.npy``.

The file is one ``(2, N)`` array: row 0 is the number of each frame and row 1 its
time in seconds.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import numpy.typing as npt
from mosaic_media import MediaProbeError


def read_frametimes_npy(
    path: Path,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]:
    """Return the frame numbers and the times of the ``frametimes.npy`` at *path*.

    Args:
        path: The file. It is read without unpickling.

    Returns:
        The numbers, which increase, and the seconds, which do not decrease.

    Raises:
        MediaProbeError: If the file is not an array of numbers of shape
            ``(2, N)``, a value is not finite, a number is not whole or does not
            increase, or a time decreases. The message gives the file. Where the
            file could not be read, the cause is the ``OSError``. A damaged file
            has no cause.
    """
    try:
        content = path.read_bytes()
    except OSError as exc:
        message = f"could not read {path}: {exc}"
        raise MediaProbeError(message) from exc
    # The file is read, so whatever numpy raises is of its content. An OSError of
    # numpy is no cause of the refusal, which would then read as a failed read.
    # A MemoryError is damage too: a damaged header can claim a huge shape.
    try:
        loaded = np.load(io.BytesIO(content), allow_pickle=False)
    except Exception as exc:
        message = f"could not read an array of numbers from {path}: {exc}"
        raise MediaProbeError(message) from None
    if isinstance(loaded, np.lib.npyio.NpzFile):
        message = f"an archive, not an array of numbers: {path}"
        raise MediaProbeError(message)
    array: npt.NDArray[np.generic] = loaded
    if array.dtype.kind not in "iuf":
        message = f"not an array of numbers: {path}"
        raise MediaProbeError(message)
    if array.ndim != 2 or array.shape[0] != 2:
        message = f"array of shape {array.shape} instead of (2, N): {path}"
        raise MediaProbeError(message)
    values = np.asarray(array, dtype=np.float64)
    numbers, times = values[0], values[1]
    if not np.isfinite(numbers).all() or (np.mod(numbers, 1) != 0).any():
        message = f"a frame number is not a whole number: {path}"
        raise MediaProbeError(message)
    if (np.diff(numbers) <= 0).any():
        message = f"the frame numbers are not increasing: {path}"
        raise MediaProbeError(message)
    if not np.isfinite(times).all():
        message = f"a frame time is not finite: {path}"
        raise MediaProbeError(message)
    if (np.diff(times) < 0).any():
        message = f"the frame times decrease: {path}"
        raise MediaProbeError(message)
    return numbers.astype(np.int64), times
