"""Check an override dictionary against the config paths an op writes.

A training op writes some paths of its backend's config from typed fields and
fixes others. A free-form override dictionary that names one of those paths
shadows the typed value: the run identity holds both, the progress total and the
model index read the typed one, and the backend trains on the other. The check
here compares each override key with the paths the op writes and refuses a key
that names one, or names a section that holds one.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Literal, NamedTuple


class OverrideCollision(NamedTuple):
    """One override key that names a path the op writes, or a section holding it."""

    key: str
    """The key as the caller spelled it."""

    path: str
    """The dotted config path that *key* names."""

    written: str
    """The path the op writes that *key* names or holds."""

    reason: str
    """What to do instead, or why the op fixes the path."""


type HydraForm = Literal["", "+", "++", "~"]


def split_hydra_key(key: str) -> tuple[HydraForm, str]:
    """Split an override key into its Hydra form and the dotted path it names.

    Hydra spells appending ``+key=value``, forcing an append ``++key=value`` and
    deleting ``~key``. A bare key has the empty form.
    """
    if key.startswith("++"):
        return "++", key[2:]
    if key.startswith("+"):
        return "+", key[1:]
    if key.startswith("~"):
        return "~", key[1:]
    return "", key


def hydra_config_path(key: str) -> str:
    """The dotted config path a Hydra override key names, without its mark.

    Pass it as ``path_of`` to :func:`colliding_overrides` for a Hydra backend.
    """
    return split_hydra_key(key)[1]


def _unchanged(key: str) -> str:
    return key


def colliding_overrides(
    keys: Iterable[str],
    written: Mapping[str, str],
    *,
    path_of: Callable[[str], str] = _unchanged,
) -> list[OverrideCollision]:
    """The keys that name a path in *written*, or a section that holds one.

    Args:
        keys: The override keys.
        written: Each dotted config path the op writes, with what to do instead
            or why the op fixes it.
        path_of: The dotted path a key names, for a backend whose keys carry a
            prefix that is not part of the path.

    Returns:
        One collision per key, in the order of *keys*. A key that is itself a
        written path reports that path. A key holding several written paths
        reports the first of them in the order of *written*.
    """
    collisions: list[OverrideCollision] = []
    for key in keys:
        path = path_of(key)
        if path in written:
            collisions.append(OverrideCollision(key, path, path, written[path]))
            continue
        for target, reason in written.items():
            if target.startswith(f"{path}."):
                collisions.append(OverrideCollision(key, path, target, reason))
                break
    return collisions


def refuse_colliding_overrides(
    param: str, collisions: Sequence[OverrideCollision]
) -> None:
    """Raise one ``ValueError`` that names each collision of the parameter *param*.

    Raises:
        ValueError: *collisions* is not empty.
    """
    if not collisions:
        return
    lines: list[str] = []
    for collision in collisions:
        if collision.path == collision.written:
            lines.append(f"{param} may not set {collision.key}: {collision.reason}.")
        else:
            lines.append(
                f"{param} may not set {collision.key}, a section that holds "
                f"{collision.written}: {collision.reason}. Set the keys inside "
                "it that the op leaves alone."
            )
    raise ValueError(" ".join(lines))
