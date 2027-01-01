"""The checks that a tar member passes before it is unpacked.

:func:`checked_member` is the filter for ``tarfile`` extraction.
:func:`plain_name_problem` says why a name is refused where no link is unpacked, so
that a writer can refuse it too. :func:`windows_name_problem` says why Windows cannot
hold a name. This module imports the standard library only, so that
``mosaic.examples`` stays a leaf.
"""

from __future__ import annotations

import os
import re
import tarfile
from pathlib import Path, PurePosixPath
from typing import Final

__all__ = [
    "UnsafeMember",
    "checked_member",
    "plain_name_problem",
    "windows_name_problem",
]

_DRIVE_LETTER: Final = re.compile(r"[A-Za-z]:")

_WINDOWS_DEVICES: Final = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {
        f"{port}{number}"
        for port in ("COM", "LPT")
        for number in "0123456789\xb9\xb2\xb3"
    }
)

_WINDOWS_CHARACTERS: Final = '<>:"|?*'

_WINDOWS_COMPONENT_LIMIT: Final = 255


class UnsafeMember(ValueError):
    """A tar member that must not be unpacked.

    Attributes:
        member: The name of the member as the archive records it.
        reason: Why the member is refused.
    """

    def __init__(self, member: str, reason: str) -> None:
        super().__init__(f"the unsafe member {member!r}: {reason}")
        self.member = member
        self.reason = reason


def plain_name_problem(name: str) -> str:
    """Why *name* is not a plain relative name of a member.

    A plain name has no NUL, backslash or drive letter, no leading ``/``, no empty,
    ``.`` or ``..`` component, and can be encoded.

    Args:
        name: The name of a member.

    Returns:
        The problem, or ``""``.
    """
    if "\0" in name:
        return "its name holds a NUL"
    if "\\" in name:
        return "its name holds a backslash"
    if _DRIVE_LETTER.match(name):
        return "its name has a drive letter"
    if name.startswith("/"):
        return "it is an absolute name"
    for component in name.split("/"):
        if component == "":
            return "its name has an empty component"
        if component in (".", ".."):
            return f"its name has a {component!r} component"
    try:
        _ = name.encode("utf-8")
        _ = os.fsencode(name)
    except UnicodeError:
        return "its name cannot be encoded"
    return ""


def _strict_problem(member: tarfile.TarInfo) -> str:
    """Why *member* is not a regular file under a plain relative name, or ``""``."""
    problem = plain_name_problem(member.name)
    if problem:
        return problem
    if member.issym() or member.islnk():
        return "it is a link"
    if not member.isreg():
        return "it is not a regular file"
    return ""


def checked_member(
    member: tarfile.TarInfo, destination: Path, *, top: str, links: bool
) -> tarfile.TarInfo:
    """Check *member* before it is unpacked into *destination*.

    ``tarfile.data_filter`` refuses names and links that leave the destination and
    device or FIFO members, and clears set-user-id and group or other write bits.
    The member must also lie in ``<destination>/<top>``, as its name begins and as
    the file system resolves it.

    Args:
        member: The member as the archive records it.
        destination: The folder that the archive is unpacked into.
        top: The folder that every member must lie in.
        links: Whether a symbolic or hard link is unpacked when its target lies
            in ``<destination>/<top>``. Without links, only a regular file under
            a plain relative name is unpacked: no backslash, drive letter,
            leading ``/``, empty, ``.`` or ``..`` component, and no name that
            cannot be encoded.

    Returns:
        The member to unpack.

    Raises:
        UnsafeMember: The member is refused.
    """
    original = member.name
    if "\0" in original:
        raise UnsafeMember(original, "its name holds a NUL")
    if not links:
        problem = _strict_problem(member)
        if problem:
            raise UnsafeMember(original, problem)
    path = str(destination)
    try:
        checked = tarfile.data_filter(member, path)
    except tarfile.FilterError as error:
        raise UnsafeMember(original, str(error)) from error
    parts = PurePosixPath(checked.name).parts
    root = os.path.realpath(destination / top)
    if (
        not parts
        or parts[0] != top
        or not Path(os.path.realpath(os.path.join(path, checked.name))).is_relative_to(
            root
        )
    ):
        raise UnsafeMember(original, f"it is not under {top}/")
    if checked.issym() or checked.islnk():
        base = (
            os.path.join(path, os.path.dirname(checked.name))
            if checked.issym()
            else path
        )
        target = Path(os.path.realpath(os.path.join(base, checked.linkname)))
        if not target.is_relative_to(root):
            raise UnsafeMember(
                original, f"it links to {checked.linkname!r}, outside {top}/"
            )
    return checked


def windows_name_problem(name: str) -> str:
    """Why Windows cannot hold *name*.

    Args:
        name: One name, or several joined by ``/``.

    Returns:
        The problem of the first component that has one, or ``""``.
    """
    for component in name.split("/"):
        if component.split(".")[0].rstrip(" ").upper() in _WINDOWS_DEVICES:
            return f"{component!r} is a reserved device name"
        if component.endswith((".", " ")):
            return f"{component!r} ends with a dot or a space"
        if any(char in _WINDOWS_CHARACTERS or char < " " for char in component):
            return f"{component!r} holds a character that Windows does not allow"
        if len(component) > _WINDOWS_COMPONENT_LIMIT:
            return f"{component!r} is longer than {_WINDOWS_COMPONENT_LIMIT} characters"
    return ""
