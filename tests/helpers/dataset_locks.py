"""A dataset lock held by another thread, as a running reconcile holds it."""

from __future__ import annotations

import threading
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from mosaic.core.pipeline.dataset_lock import exclusive_dataset_lock


@contextmanager
def reconcile_holds_the_dataset_lock(base_dir: Path) -> Generator[None]:
    """Hold the dataset lock exclusive on a thread of its own for the block.

    The thread that holds the lock exclusive writes through the shared one, so a
    writer that the pass excludes has to run on another thread: the test's.
    """
    held = threading.Event()
    release = threading.Event()

    def hold() -> None:
        with exclusive_dataset_lock(base_dir, purpose="reconcile"):
            held.set()
            _ = release.wait()

    holder = threading.Thread(target=hold)
    holder.start()
    _ = held.wait()
    try:
        yield
    finally:
        release.set()
        holder.join()
