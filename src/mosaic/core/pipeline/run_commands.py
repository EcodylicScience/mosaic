"""The ``mosaic`` command lines that a refusal, a plan or a report prints for a user.

This module imports only the standard library. A reader that prints a command loads
no third-party package to build it.
"""

from __future__ import annotations

import json
import shlex
from collections.abc import Iterable
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from mosaic.core.entry import Entry

__all__ = ["MANIFEST_PLACEHOLDER", "camera_run_clause", "mosaic_run_command"]

MANIFEST_PLACEHOLDER: Final = "<manifest>"
"""The slot for a manifest path in a command that a message prints."""


def mosaic_run_command(
    kind: str,
    entries: Iterable[Entry],
    *,
    params: str = "",
    manifest: str = MANIFEST_PLACEHOLDER,
) -> str:
    """Return the ``mosaic run`` line that runs op *kind* over *entries*, unindented.

    Each entry is one ``--entries group:sequence``, sorted and named once.
    :func:`shlex.quote` quotes the manifest, each entry and the params. The
    ``<manifest>`` placeholder is printed bare, as the slot for a manifest path.

    Args:
        kind: The op kind, for ``--kind``.
        entries: The ``(group, sequence)`` pairs that the run covers.
        params: The ``--params`` value, a JSON object or ``@file``. An empty value
            omits ``--params``.
        manifest: The manifest path, for ``-m``.
    """
    target = manifest if manifest == MANIFEST_PLACEHOLDER else shlex.quote(manifest)
    words = [f"mosaic run -m {target} --kind {kind}"]
    words.extend(
        f"--entries {shlex.quote(f'{group}:{sequence}')}"
        for group, sequence in sorted(set(entries))
    )
    if params:
        words.append(f"--params {shlex.quote(params)}")
    return " ".join(words)


def camera_run_clause(producer: str = "", camera: str = "") -> str:
    """Return the command that runs *producer* at *camera*, to put in a message.

    ``mosaic track`` takes a tracker's camera in ``--set``. ``mosaic run`` takes the
    camera of an ``infer-*`` op in ``--params``. ``...`` stands for the other options
    and params of the run.

    Args:
        producer: The tracker kind or ``infer-*`` op, or ``""`` when it is not known,
            which returns the command of each.
        camera: The camera, or ``""`` for the slot ``<camera>``.
    """
    setting = f"camera={shlex.quote(camera)}" if camera else "camera=<camera>"
    name = json.dumps(camera or "<camera>", ensure_ascii=False)
    params = shlex.quote(f'{{"camera": {name}, ...}}')
    if not producer:
        return (
            f"`mosaic track ... --set {setting}` for a tracker, "
            f"`mosaic run ... --params {params}` for an infer-* op"
        )
    if producer.startswith("infer-"):
        return f"`mosaic run --kind {producer} ... --params {params}`"
    return f"`mosaic track {producer} ... --set {setting}`"
