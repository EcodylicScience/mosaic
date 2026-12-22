"""Which group a conversion files an entry under.

A raw file that records its own groups meets a scan that may record a file-level
group for it. The conversion's ``group_from`` policy picks between the two. It is
entry policy: no run id reads it. It is not the index-time
:data:`~mosaic.core.manifest.GroupFrom` of a scan source, which says where a
multi-sequence file's group comes from while scanning.
"""

from __future__ import annotations

from typing import Final, Literal, get_args

__all__ = ["DEFAULT_GROUP_POLICY", "GroupPolicy", "group_policy"]

GroupPolicy = Literal["infile", "filename"]
"""``infile`` files an entry under the group the source file records. ``filename``
files it under the raw row's file-level group where the scan recorded one, and under
the group inside the file otherwise."""

DEFAULT_GROUP_POLICY: Final[GroupPolicy] = "filename"
"""The policy a conversion applies when its caller names none."""


def group_policy(value: object | None) -> GroupPolicy:
    """The conversion group policy that *value* names.

    Args:
        value: ``"infile"`` or ``"filename"`` exactly. ``None`` means the default.

    Raises:
        ValueError: *value* is anything else, including ``"both"``, which named
            the same policy as ``"filename"``, and a spelling in another case.
    """
    if value is None:
        return DEFAULT_GROUP_POLICY
    for policy in get_args(GroupPolicy):
        if value == policy:
            return policy
    hint = (
        " 'both' was removed: it filed entries exactly as 'filename' does"
        if value == "both"
        else ""
    )
    raise ValueError(f"group_from must be 'infile' or 'filename'; got {value!r}.{hint}")
