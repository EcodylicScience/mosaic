"""How long a request driver waits for a cancelled step before it kills the step.

Importing this module imports the standard library alone, so a cancel reads the
grace without loading the driver (``tests/meta/test_status_imports.py``).
"""

from __future__ import annotations

from typing import Final

__all__ = ["STEP_CANCEL_GRACE_SECONDS"]

STEP_CANCEL_GRACE_SECONDS: Final = 1800.0
"""How long a step has to stop after its driver forwards SIGTERM, before SIGKILL.

A feature step stops at its next cancel checkpoint: between entries for
``run_feature``, and between iterations for a fit that reports them, such as
``arhmm``. A training op stops cooperatively at the end of its epoch and
kills its tool only after a grace of its own, so the driver plays the part a
substrate plays for a queued run: its grace equals the termination grace a
mosaic-queue pod is given by default and exceeds every in-step grace. A shorter
one would kill the step while its tool, in a session of its own, kept writing.
"""
