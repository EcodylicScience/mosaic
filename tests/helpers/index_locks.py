"""Whether another process can take an index's lock at this moment.

The probe runs in a child process because ``index_lock`` serializes the threads
of one process with an ``RLock`` and is re-entrant within a thread. A thread of
the test process would therefore block whether or not the file lock is held.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Final

from tests.helpers.processes import CHILD_TIMEOUT_SECONDS

__all__ = [
    "LOCAL_ROOT_MOUNT_LINE",
    "cifs_mountinfo_line",
    "index_locked_out",
    "nfs_mountinfo_line",
]

LOCAL_ROOT_MOUNT_LINE: Final = (
    "22 1 259:2 / / rw,relatime shared:1 - ext4 /dev/nvme0n1p2 rw"
)
"""The ``/proc/self/mountinfo`` line of a local root disk."""

_CIFS_OPTIONS: Final = "rw,vers=3.0,cache=strict,soft,nounix,serverino"


def nfs_mountinfo_line(mount_point: Path | str) -> str:
    """One ``/proc/self/mountinfo`` line for a hard NFS version 4 mount at *mount_point*."""
    return (
        f"700 22 0:70 / {mount_point} rw,relatime shared:400 - nfs4 "
        f"server:/export rw,vers=4.2,hard"
    )


def cifs_mountinfo_line(
    mount_point: Path | str, options: str, number: int = 512
) -> str:
    """One mountinfo line for a CIFS share at *mount_point* whose options end in *options*.

    *mount_point* is written as given, so a caller names the resolved path of a
    directory it wants the share to hold.
    """
    return (
        f"{number} 22 0:61 / {mount_point} rw,relatime shared:300 - cifs "
        f"//server/share {_CIFS_OPTIONS},{options}"
    )


_LOCK_PROBE = """
import sys
from pathlib import Path
from mosaic.core.pipeline.index_lock import IndexLockTimeout, index_lock

try:
    with index_lock(Path(sys.argv[1]), timeout=float(sys.argv[2])):
        pass
except IndexLockTimeout:
    sys.exit(0)   # still held by the parent
sys.exit(3)       # acquired: the parent's grip is gone
"""


def index_locked_out(index_path: Path, timeout: float = 1.0) -> bool:
    """Return whether a separate process fails to acquire *index_path*'s lock now.

    Args:
        index_path: The index whose lock is probed.
        timeout: How long the child waits for the lock before it reports it held.

    Raises:
        AssertionError: The child failed for a reason other than the lock.
    """
    proc = subprocess.run(
        [sys.executable, "-c", _LOCK_PROBE, str(index_path), str(timeout)],
        capture_output=True,
        timeout=CHILD_TIMEOUT_SECONDS,
        check=False,
    )
    if proc.returncode not in (0, 3):
        raise AssertionError(proc.stderr.decode()[-800:])
    return proc.returncode == 0
