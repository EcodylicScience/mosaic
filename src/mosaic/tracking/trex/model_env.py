"""Which TREx environment a detection model runs in.

TREx loads a detection model with the Ultralytics of the environment it runs in.
A POLO point model pickles ``LocalizationModel``, a class only the POLO fork of
Ultralytics defines, and the fork cannot share an environment with upstream. A
machine that detects with both therefore holds two TREx environments, the second
named by ``MOSAIC_TREX_POLO_CONDA_ENV`` or ``MOSAIC_TREX_POLO_BIN``
(:data:`~mosaic.tracking.trex.run.TREX_POLO_ENV`).

Which one a run uses follows its detection model:

* a ``train-points`` run id names a POLO point model;
* any other run id names a model upstream loads;
* a bare weights file is read for ``LocalizationModel`` without unpickling it,
  because a path says nothing about the model's kind;
* a machine that names no second environment runs everything in the first, so an
  install whose one TREx environment holds the fork keeps working.

The choice is placement, as every tool location is, and never reaches a run id.
"""

from __future__ import annotations

import os
import pickletools
import zipfile
from pathlib import Path
from typing import Final

from mosaic.core.pipeline.op_identity import parse_op_run_id
from mosaic.core.pipeline.toolenv import ToolEnv
from mosaic.tracking.trex.run import TREX_ENV, TREX_POLO_ENV

__all__ = ["checkpoint_holds_polo_model", "trex_env_for_detect_model"]

POLO_MODEL_CLASS: Final = "LocalizationModel"
"""The class of a POLO point model, which upstream Ultralytics does not define."""

POLO_MODEL_RUN_KIND: Final = "train-points"
"""The training op whose models are POLO point models."""

_PICKLE_MEMBER: Final = "data.pkl"
"""The member of a ``torch.save`` archive that holds the pickled object."""


def checkpoint_holds_polo_model(path: Path) -> bool:
    """Whether the checkpoint at *path* pickles a reference to ``LocalizationModel``.

    The pickle's opcodes are read and never executed, so no class is imported and
    no code in the file runs. A file that is not a zip archive with a pickle in it,
    or that cannot be read, holds no such reference.

    Args:
        path: A weights file.

    Returns:
        ``True`` when a global named ``LocalizationModel`` is referenced.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            members = [
                name
                for name in archive.namelist()
                if name == _PICKLE_MEMBER or name.endswith(f"/{_PICKLE_MEMBER}")
            ]
            return any(
                _references_class(archive.read(name), POLO_MODEL_CLASS)
                for name in members
            )
    except (OSError, zipfile.BadZipFile, ValueError, EOFError):
        return False


def _references_class(pickled: bytes, class_name: str) -> bool:
    """Whether *pickled* imports a global called *class_name*.

    ``GLOBAL`` carries ``module name`` in one argument. ``STACK_GLOBAL`` reads
    them from the two strings pushed before it, and the first reference to a class
    always pushes its name as a string, because a memoized one has nothing to
    point back to yet.
    """
    pushed: list[str] = []
    try:
        for opcode, argument, _ in pickletools.genops(pickled):
            if opcode.name == "GLOBAL" and isinstance(argument, str):
                if argument.rsplit(" ", 1)[-1] == class_name:
                    return True
            elif opcode.name == "STACK_GLOBAL":
                if pushed and pushed[-1] == class_name:
                    return True
            elif isinstance(argument, str):
                pushed = [*pushed[-1:], argument]
    except (ValueError, EOFError):
        return False
    return False


def _polo_environment_named() -> bool:
    """Whether the machine names a second TREx environment for POLO models."""
    return bool(
        os.environ.get(TREX_POLO_ENV.conda_env_var)
        or os.environ.get(TREX_POLO_ENV.bin_var)
    )


def trex_env_for_detect_model(ref: str | None, weights: Path | None) -> ToolEnv:
    """The placement of the TREx that runs the detection model *ref* names.

    Args:
        ref: The run's ``detect_model`` reference: a training run id or a weights
            path. ``None`` for a run with no detection model.
        weights: The resolved weights file of *ref*. Read only when *ref* is not a
            run id.

    Returns:
        :data:`~mosaic.tracking.trex.run.TREX_POLO_ENV` for a POLO point model
        when the machine names that environment, else
        :data:`~mosaic.tracking.trex.run.TREX_ENV`.
    """
    if ref is None:
        return TREX_ENV
    parsed = parse_op_run_id(ref)
    if parsed is not None:
        polo = parsed.kind == POLO_MODEL_RUN_KIND
    else:
        polo = weights is not None and checkpoint_holds_polo_model(weights)
    return TREX_POLO_ENV if polo and _polo_environment_named() else TREX_ENV
