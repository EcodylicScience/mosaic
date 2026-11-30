"""The folder of stock weights that ``MOSAIC_PRETRAINED_DIR`` names, and its lookup.

A machine without network access cannot let a training library download the base
model it starts from. An operator fetches those files once into a folder, and
``MOSAIC_PRETRAINED_DIR`` names that folder::

    $MOSAIC_PRETRAINED_DIR/
      ultralytics/<asset name>                     yolo11l-pose.pt, yolo26n.pt, ...
      torch/hub/checkpoints/<checkpoint file name> convnext_tiny-983f1562.pth, ...
      MANIFEST.tsv                                 the manifest it was fetched from

``ultralytics/`` holds Ultralytics release assets under their release names.
``torch/hub/checkpoints/`` holds torch.hub checkpoints under the base name of
their download URL, the layout of ``<TORCH_HOME>/hub/checkpoints/``. Files beside
the weights, such as ``<file>.ok`` and ``MANIFEST.tsv``, are ignored.

mosaic reads the folder and does not write to it, so a deployment may mount it
read-only. A tool's torch home takes symlinks to the checkpoints
(:func:`link_stock_checkpoints`). With the variable unset, mosaic behaves as it does
without this module: each library resolves and downloads its own weights.

The module imports the standard library, :mod:`mosaic.core.pipeline.error_kind` and
:mod:`mosaic.user_paths` only, so any layer may import it.
"""

from __future__ import annotations

import os
import threading
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Final

from mosaic.core.pipeline.error_kind import ClassifiedError, ErrorKind
from mosaic.user_paths import user_path

if TYPE_CHECKING:
    from mosaic.core.json_value import JsonValue

__all__ = [
    "PRETRAINED_DIR_VARIABLE",
    "TORCH_CHECKPOINTS_SUBFOLDER",
    "ULTRALYTICS_SUBFOLDER",
    "PretrainedLinkWarning",
    "PretrainedWeightsMissing",
    "link_stock_checkpoints",
    "pretrained_dir",
    "stock_weights",
]

PRETRAINED_DIR_VARIABLE: Final = "MOSAIC_PRETRAINED_DIR"
"""The environment variable that names the folder of stock weights."""

ULTRALYTICS_SUBFOLDER: Final = "ultralytics"
"""The subfolder that holds Ultralytics release assets."""

TORCH_CHECKPOINTS_SUBFOLDER: Final = "torch/hub/checkpoints"
"""The subfolder that holds torch.hub checkpoints."""


class PretrainedLinkWarning(UserWarning):
    """The torch home could not take links to the stock checkpoints."""


class PretrainedWeightsMissing(ClassifiedError, FileNotFoundError):
    """The folder of stock weights, or a file in it, is absent.

    Attributes:
        directory: The folder ``MOSAIC_PRETRAINED_DIR`` names.
        expected: The file or the folder that is absent.
    """

    error_kind: ClassVar[ErrorKind] = "unavailable"

    def __init__(self, message: str, *, directory: Path, expected: Path) -> None:
        self.directory = directory
        self.expected = expected
        super().__init__(message)

    def error_detail(self) -> dict[str, JsonValue]:
        """Return the variable, the folder it names and the path that is absent."""
        return {
            "variable": PRETRAINED_DIR_VARIABLE,
            "value": str(self.directory),
            "expected": str(self.expected),
        }


def pretrained_dir(environ: Mapping[str, str] | None = None) -> Path | None:
    """Return the folder of stock weights, or ``None`` when none is configured.

    A leading ``~`` expands with the home of this process, and a relative value
    becomes absolute against the working directory. The path is not resolved, so
    a symlinked mount keeps its spelling.

    Args:
        environ: The environment to read, or ``None`` for this process's.

    Returns:
        The absolute folder, or ``None`` when the variable is unset, empty or blank.
    """
    value = (os.environ if environ is None else environ).get(PRETRAINED_DIR_VARIABLE)
    if value is None or not value.strip():
        return None
    return user_path(value).absolute()


def stock_weights(
    subfolder: str, name: str, *, consumer: str, remedy: str
) -> Path | None:
    """Return the path of a stock weights file in the folder, or ``None`` when unset.

    Args:
        subfolder: The folder's subfolder that holds the file, such as
            :data:`ULTRALYTICS_SUBFOLDER`.
        name: The file name.
        consumer: What asked for the file, named in the message when it is absent.
        remedy: The caller's ending of both messages, as the clause that follows
            "Add the file there, " and "torch/hub/checkpoints/, ".

    Returns:
        ``<folder>/<subfolder>/<name>``, or ``None`` when ``MOSAIC_PRETRAINED_DIR``
        is not set.

    Raises:
        PretrainedWeightsMissing: The variable is set, and the folder or the file is
            not there.
    """
    directory = pretrained_dir()
    if directory is None:
        return None
    if not directory.is_dir():
        raise PretrainedWeightsMissing(
            f"{PRETRAINED_DIR_VARIABLE}={directory} is not a directory. Create or "
            "mount the folder of stock weights there, with Ultralytics assets "
            f"under {ULTRALYTICS_SUBFOLDER}/ and torch.hub checkpoints under "
            f"{TORCH_CHECKPOINTS_SUBFOLDER}/, {remedy}.",
            directory=directory,
            expected=directory,
        )
    path = directory / subfolder / name
    if not path.is_file():
        raise PretrainedWeightsMissing(
            f"{consumer} names the stock weights {name}, and {path} "
            f"({PRETRAINED_DIR_VARIABLE}={directory}) does not exist. Add the "
            f"file there, {remedy}.",
            directory=directory,
            expected=path,
        )
    return path


_link_warning_lock = threading.Lock()
_link_warning_issued = False


def _torch_home(run_env: Mapping[str, str]) -> Path | None:
    """Return the torch home that torch.hub uses in a process running in *run_env*.

    It is ``TORCH_HOME``, else ``$XDG_CACHE_HOME/torch``, else ``~/.cache/torch``,
    with a leading ``~`` taken from ``HOME`` of *run_env*. A ``~user`` prefix
    expands through the user database, which torch.hub also reads, and stays
    unexpanded, so relative, for a user that does not exist.

    Returns:
        The absolute torch home, or ``None`` when it is relative, because torch.hub
        then resolves it against a working directory that is not known here.
    """
    value = run_env.get("TORCH_HOME")
    if value is None:
        cache_home = run_env.get("XDG_CACHE_HOME", "~/.cache")
        value = os.path.join(cache_home, "torch")
    if value == "~" or value.startswith(("~/", "~" + os.sep)):
        home = run_env.get("HOME") or str(Path.home())
        value = home + value[1:]
    else:
        value = str(user_path(value))
    path = Path(value)
    return path if path.is_absolute() else None


def _warn_links_skipped(torch_home: Path, error: OSError) -> None:
    """Warn that the links were skipped, once per process."""
    global _link_warning_issued
    with _link_warning_lock:
        if _link_warning_issued:
            return
        _link_warning_issued = True
    warnings.warn(
        f"Cannot link the stock checkpoints of {PRETRAINED_DIR_VARIABLE} into the "
        f"torch home {torch_home}: {error}. Tools download their checkpoints as "
        "they do without the variable.",
        PretrainedLinkWarning,
        stacklevel=3,
    )


def _link_one(source: Path, directory: Path) -> None:
    """Make ``directory/<name>`` a link to *source* unless that name is a file."""
    link = directory / source.name
    if link.is_symlink():
        if os.path.realpath(link) == os.path.realpath(source):
            return
        temporary = (
            directory / f".{source.name}.{os.getpid()}.{threading.get_ident()}.link"
        )
        temporary.unlink(missing_ok=True)
        temporary.symlink_to(source)
        try:
            os.replace(temporary, link)
        except OSError:
            temporary.unlink(missing_ok=True)
            raise
        return
    if os.path.lexists(link):
        return
    try:
        link.symlink_to(source)
    except FileExistsError:
        pass


def link_stock_checkpoints(run_env: Mapping[str, str]) -> None:
    """Link the folder's torch.hub checkpoints into the torch home of *run_env*.

    torch.hub looks a checkpoint up in ``<torch home>/hub/checkpoints/`` before it
    downloads. Each file of ``<folder>/torch/hub/checkpoints/`` that is absent there
    gets a symlink of its name. A regular file of that name is kept, because torch
    names carry a hash prefix of their content. A link that dangles or points
    elsewhere is replaced through a temporary link and ``os.replace``, so concurrent
    callers, threads and forked children never see a missing name. Names ending in
    ``.ok`` and anything that is not a regular file are skipped.

    Nothing happens when the variable is unset, the folder has no checkpoints
    subfolder, or the torch home is relative. An ``OSError`` from the torch home
    stops the call with one :class:`PretrainedLinkWarning` per process.

    Args:
        run_env: The environment a tool runs in. It is read and not changed.
    """
    folder = pretrained_dir(run_env)
    if folder is None:
        return
    source = folder / TORCH_CHECKPOINTS_SUBFOLDER
    if not source.is_dir():
        return
    torch_home = _torch_home(run_env)
    if torch_home is None:
        return
    directory = torch_home / "hub" / "checkpoints"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        for file in sorted(source.iterdir()):
            if file.suffix != ".ok" and file.is_file():
                _link_one(file, directory)
    except OSError as error:
        _warn_links_skipped(torch_home, error)
