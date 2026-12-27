"""Move a complete temporary file onto its final path without losing its content.

A rename over an existing file is not one step on every mount. A Linux CIFS client
whose server refuses the rename with ``EACCES`` unlinks the target and renames
again. When the second rename fails too, the call returns ``EACCES`` and the target
is gone, so the temporary file holds the only copy of the new content and must not
be removed. :func:`move_into_place` retries a refusal, and keeps the temporary file
when it gives up on a target that is no longer there.

The module imports the standard library only.
"""

from __future__ import annotations

import errno
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Final

__all__ = [
    "REPLACE_RETRY_SECONDS",
    "move_into_place",
    "retry_pauses",
]

REPLACE_RETRY_SECONDS: Final = 30.0
"""How long one refused rename is retried. A writer that publishes several files under
one lock, the sidecars of an index and then the index, retries each for this long, so
it can hold the lock for longer."""

_FIRST_PAUSE_SECONDS: Final = 0.05
_LONGEST_PAUSE_SECONDS: Final = 1.0

_REFUSALS: Final = frozenset({errno.EACCES, errno.EBUSY})


def retry_pauses(clock: Callable[[], float]) -> Iterator[float]:
    """The pauses between the retries of a bounded wait, in seconds.

    The pause doubles from 0.05 s and stops growing at 1 s. The iterator ends once
    :data:`REPLACE_RETRY_SECONDS` have passed on *clock* since its first pause was
    asked for.
    """
    began = clock()
    pause = _FIRST_PAUSE_SECONDS
    while clock() - began < REPLACE_RETRY_SECONDS:
        yield pause
        pause = min(pause * 2.0, _LONGEST_PAUSE_SECONDS)


def move_into_place(
    temporary: Path,
    final: Path,
    *,
    rename: Callable[[Path, Path], object] | None = None,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
    target_lost: bool = False,
) -> None:
    """Rename *temporary* over *final*, and own *temporary* from the call on.

    A rename refused with ``EACCES`` or ``EBUSY`` is retried with a short growing
    pause for :data:`REPLACE_RETRY_SECONDS`. A target that a refused rename removed
    is covered by the same retry, which is then a plain rename. Any other error is
    raised at once.

    The caller does not remove *temporary* afterwards. It is gone on success. A
    call that fails or is interrupted removes it, except after a refused rename
    that left *final* absent, or empty while *temporary* is not, or that left
    *final* in a state that cannot be examined. *temporary* then holds the only
    copy of the new content: it stays, and the error says where it is. With
    *target_lost* the same holds after any failure, a refused rename or not.

    Args:
        temporary: The complete file, in the directory of *final*.
        final: The path to publish it at.
        rename: The rename to use, ``os.replace`` when ``None``.
        clock: A monotonic clock in seconds, ``time.monotonic`` when ``None``.
        sleep: The pause between retries, ``time.sleep`` when ``None``.
        target_lost: That *final* is known to be absent or empty before the call, as
            when a kept temporary file is published over it.

    Raises:
        OSError: The rename failed. When *temporary* was kept, the error has the
            errno of the last failure and names both paths.
    """
    now = time.monotonic if clock is None else clock
    pause_for = time.sleep if sleep is None else sleep
    pauses = retry_pauses(now)
    refused = False
    try:
        while True:
            try:
                if rename is None:
                    os.replace(temporary, final)
                else:
                    _ = rename(temporary, final)
                return
            except OSError as error:
                if error.errno not in _REFUSALS:
                    raise
                refused = True
                pause = next(pauses, None)
                if pause is None:
                    raise
            pause_for(pause)
    except BaseException as error:
        if not ((refused or target_lost) and _holds_the_only_copy(temporary, final)):
            temporary.unlink(missing_ok=True)
            raise
        kept = (
            f"{final} is gone or empty, and {temporary} holds the only copy of its "
            "new content. Do not delete it"
        )
        if isinstance(error, OSError) and error.errno is not None:
            message = f"{error.strerror}. {kept}"
            raise OSError(
                error.errno, message, str(temporary), None, str(final)
            ) from error
        error.add_note(kept)
        raise


def _holds_the_only_copy(temporary: Path, final: Path) -> bool:
    """Whether removing *temporary* could lose the content meant for *final*.

    ``False`` for a *temporary* that is gone. ``True`` when *final* is absent or
    empty and *temporary* is not, and when either cannot be examined.
    """
    try:
        size = temporary.stat().st_size
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if size == 0:
        return False
    try:
        return final.stat().st_size == 0
    except OSError:
        return True
