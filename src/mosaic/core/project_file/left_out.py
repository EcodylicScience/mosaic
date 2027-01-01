"""What an export leaves out of a dataset.

A path is left out because it names a process of the original, or because it can be
made again. :class:`LeftOutRules` says which, by the path from the dataset root.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import MANIFEST_FILENAMES
from mosaic.core.pipeline.arena_index import ARENAS_ROOT
from mosaic.core.pipeline.camera_index import CAMERAS_ROOT
from mosaic.core.pipeline.definitions.store import CURRENT_NAME, DEFINITIONS_ROOT
from mosaic.core.pipeline.graph.driver_lease import TAKEOVER_GUARD_NAME
from mosaic.core.pipeline.graph.store import SUBMISSION_GUARD_NAME
from mosaic.core.pipeline.index_lock import LOCK_PROBE_NAME, LOCK_SUFFIX
from mosaic.core.pipeline.markers import (
    is_atomic_temp,
    is_claim_file,
    is_process_claim,
)
from mosaic.core.pipeline.tracking_roots import (
    EXTRACT_PARAMS_FILE_NAME,
    TRACKING_ROOT,
)
from mosaic.core.selections import GUARD_NAME
from mosaic.user_paths import user_path

__all__ = ["NAME_RULES", "LeftOutRules", "root_parts"]

_EXAMPLE_LOCK = ".mosaic-example.lock"
"""The record of a fetch of an example that is running, which holds its process."""

_COUNTED_FILES = frozenset({"*.lock", "process claims"})
"""The rules whose files are mosaic's alone, so that a report only counts them."""

NAME_RULES = frozenset(
    {".mosaic-train", "claim files", "temporary files", _EXAMPLE_LOCK} | _COUNTED_FILES
)
"""The rules that go by a name. A file that a source takes and one of them leaves
out is named."""

_STATE = ".mosaic"

_STATE_FOLDERS = ("index-generations", "rows")

_RUN_LOGS = (_STATE, "runs")

_LOCK_NAMES = ("dataset.lock", "dataset.lock.holders")

_LOCKS = frozenset(
    f"{name}{LOCK_SUFFIX}"
    for name in (
        "index.csv",
        "sequences.csv",
        *MANIFEST_FILENAMES,
        EXTRACT_PARAMS_FILE_NAME,
        LOCK_PROBE_NAME,
    )
)
"""The names of the locks that mosaic takes in any folder of a dataset."""

_STATE_LOCKS = frozenset(
    (_STATE, *folder, f"{name}{LOCK_SUFFIX}")
    for folder, name in (
        (("selections",), GUARD_NAME),
        (("pipelines", "requests"), SUBMISSION_GUARD_NAME),
        (("drivers",), TAKEOVER_GUARD_NAME),
    )
)
"""The locks of one folder of the state that mosaic keeps."""


def root_parts(ds: Dataset, key: str) -> tuple[str, ...] | None:
    """The names that lead from the dataset to the root *key*, as it is spelled.

    A link in the path keeps its name, as a walk of the dataset finds it.

    Returns:
        The names, ``()`` for the dataset itself, or ``None`` for a root that is not
        declared or lies outside the dataset.
    """
    if not ds.has_root(key):
        return None
    base = ds.base_dir
    spelled = Path(os.path.normpath(base / user_path(ds.roots[key])))
    if spelled.is_relative_to(base):
        return spelled.relative_to(base).parts
    resolved = ds.get_root(key).resolve()
    return resolved.relative_to(base).parts if resolved.is_relative_to(base) else None


def _is_empty(file: Path | str) -> bool:
    """Whether *file* is a regular file, and not a link, that holds nothing."""
    try:
        status = os.lstat(file)
    except OSError:
        return False
    return stat.S_ISREG(status.st_mode) and status.st_size == 0


@dataclass(frozen=True)
class LeftOutRules:
    """The paths of one dataset that no export copies.

    Attributes:
        tracking: The names that lead to the ``_tracking`` root.
        models: The names that lead to the ``models`` root.
        layouts: The names that lead to the ``cameras`` and ``arenas`` roots,
            whose files are written under a lock each.
        definitions: The names that lead to the feature definitions.
        manifest: The name of the manifest.
    """

    tracking: tuple[str, ...] | None
    models: tuple[str, ...] | None
    layouts: tuple[tuple[str, ...], ...] = ()
    definitions: tuple[str, ...] | None = None
    manifest: str = ""

    @classmethod
    def of(cls, ds: Dataset) -> LeftOutRules:
        """The rules for *ds*."""
        layouts = (root_parts(ds, CAMERAS_ROOT), root_parts(ds, ARENAS_ROOT))
        return cls(
            root_parts(ds, TRACKING_ROOT),
            root_parts(ds, "models"),
            tuple(parts for parts in layouts if parts is not None),
            root_parts(ds, DEFINITIONS_ROOT),
            ds.manifest_path.name,
        )

    def _is_own_lock(self, parts: tuple[str, ...]) -> bool:
        """Whether mosaic takes a lock at the path of *parts*."""
        name = parts[-1]
        if not name.endswith(LOCK_SUFFIX):
            return False
        if name in _LOCKS or parts in _STATE_LOCKS:
            return True
        if self.manifest and parts == (f"{self.manifest}{LOCK_SUFFIX}",):
            return True
        # The files of a camera or an arena layout are JSON.
        if name.endswith(f".json{LOCK_SUFFIX}") and parts[:-1] in self.layouts:
            return True
        definitions = self.definitions
        return (
            definitions is not None
            and name == f"{CURRENT_NAME}{LOCK_SUFFIX}"
            and len(parts) == len(definitions) + 2
            and parts[: len(definitions)] == definitions
        )

    def pattern(
        self, parts: tuple[str, ...], file: Path | str | None = None
    ) -> str | None:
        """The rule that leaves out the path of *parts*, or ``None`` to keep it.

        A folder that a rule names is left out with everything below it.

        Args:
            parts: The names that lead from the dataset to the path.
            file: The file on disk that is at *parts*. A lock of mosaic is left
                out only when it is an empty file, so without one no lock is.
        """
        name = parts[-1]
        if self.tracking and parts == self.tracking:
            return "/".join(parts)
        if parts[0] == _STATE and len(parts) > 1:
            if len(parts) == 2 and name in _STATE_FOLDERS:
                return f"{_STATE}/{name}"
            if len(parts) == 2 and name in _LOCK_NAMES:
                return f"{_STATE}/{name}"
            if len(parts) == 3 and parts[1] == "drivers" and name.endswith(".log"):
                return f"{_STATE}/drivers/*.log"
        models = self.models
        if (
            models is not None
            and len(parts) == len(models) + 2
            and parts[: len(models)] == models
            and name.startswith(".copy-")
        ):
            return "models/<kind>/.copy-*"
        if file is not None and self._is_own_lock(parts) and _is_empty(file):
            return "*.lock"
        if name == _EXAMPLE_LOCK:
            return name
        if name == ".mosaic-train":
            return name
        if is_claim_file(name):
            return "claim files"
        if parts[:2] == _RUN_LOGS and len(parts) > 2 and is_process_claim(name):
            return "process claims"
        if is_atomic_temp(name):
            return "temporary files"
        return None

    def named(self, parts: tuple[str, ...], rule: str, *, folder: bool) -> bool:
        """Whether a report names *parts*, which *rule* leaves out.

        A folder or a file of the user can have the name, so it gets a line of its
        own. A training run's folder below the models is the run's, and is counted.
        """
        if not folder and rule in _COUNTED_FILES:
            return False
        models = self.models
        below = models is not None and parts[: len(models)] == models
        return rule in NAME_RULES and not (rule == ".mosaic-train" and below)

    def matched(
        self, parts: tuple[str, ...], file: Path | str | None = None
    ) -> tuple[tuple[str, ...], str] | None:
        """The first part of a path that a rule leaves out, or ``None`` to keep it.

        Args:
            parts: The names that lead from the dataset to the path.
            file: The file on disk that is at *parts*.

        Returns:
            The names that lead to that part, and the rule.
        """
        for end in range(1, len(parts) + 1):
            rule = self.pattern(parts[:end], file if end == len(parts) else None)
            if rule is not None:
                return parts[:end], rule
        return None
