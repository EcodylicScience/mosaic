"""Storing and resolving the paths an index CSV or a frame-extraction manifest stores.

An index stores a file's location root-relative when it lives inside the dataset
tree and absolute otherwise. :func:`stored_form` applies that two-case rule to
store a path. :func:`resolve_stored_path` reverses it to read a path back, and
remaps a path recorded before a tree moved. The dataset layer and the media
tooling underneath it share both functions, so the write rule and the read rule
cannot drift apart. A frame-extraction manifest's ``files`` records are read by
one rule too (:func:`manifest_file_path`), shared by the frames readers and the
dataset's repair.

Deliberately dependency-free and free of the ``Dataset`` object: it holds the
*mechanism*, while which remapping applies and when it is established stays with
the dataset that owns the manifest. ``core.helpers`` is not a home for this -- it
pulls numpy and pandas, and a caller that needs one path rule should not pay for
those. Its two imports, ``mosaic.user_paths`` and ``mosaic.core.narrowing``, are
leaves of the same shape.

The environment's path map is parsed here too (:func:`path_map_from_environment`)
into the ``(source_prefix, destination_prefix)`` pairs that
:func:`remap_single_path` applies.

A dataset that adopts another's rows through a relative link stores a cell
relative to itself when the file lies in the link's tree and no symlink lies on
its path (:func:`link_tree`, :func:`tree_relative_cell`).
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path, PurePosixPath

from mosaic.core.narrowing import is_str_mapping
from mosaic.user_paths import user_path

PATH_MAP_VARIABLE = "MOSAIC_PATH_MAP"
"""The environment variable that maps one storage's mount point to another."""


class PathMapError(Exception):
    """``MOSAIC_PATH_MAP`` holds a value that is not a prefix map.

    Not a ``ValueError``: a caller that reads a dataset treats a ``ValueError``
    as a dataset that does not read, and would take a bad environment for one.
    """


def lies_within(resolved: Path, roots: Iterable[Path]) -> bool:
    """Whether *resolved* is one of *roots* or lies under one.

    Both sides are resolved by the caller, so a root reached through a symlink
    and a file under it compare by the place they are.
    """
    return any(root == resolved or root in resolved.parents for root in roots)


def normalize_path_map(path_map: Mapping[str, str]) -> list[tuple[Path, Path]]:
    """Turn ``{source_prefix: destination_prefix}`` into pairs, longest source first.

    An empty prefix and a pair that maps a prefix to itself are dropped. A ``~``
    is expanded.
    """
    normalized: list[tuple[Path, Path]] = []
    for src, dst in path_map.items():
        if not src or not dst:
            continue
        normalized.append((user_path(src), user_path(dst)))
    return _longest_first([pair for pair in normalized if pair[0] != pair[1]])


def _longest_first(pairs: Iterable[tuple[Path, Path]]) -> list[tuple[Path, Path]]:
    """*pairs* ordered by the length of the first prefix, longest first.

    The one order of every prefix list, so the most specific prefix wins.
    """
    return sorted(pairs, key=lambda pair: len(pair[0].as_posix()), reverse=True)


def reverse_path_map(pairs: Sequence[tuple[Path, Path]]) -> list[tuple[Path, Path]]:
    """Each pair of *pairs* as ``(destination, source)``, longest destination first."""
    return normalize_path_map(
        {str(destination): str(source) for source, destination in pairs}
    )


def resolved_mounts(pairs: Sequence[tuple[Path, Path]]) -> list[tuple[Path, Path]]:
    """*pairs* with each first prefix also as it resolves, longest first.

    A mount reached through a symlink holds the paths that the symlink leads to,
    so a pair matches its mount as written and as resolved, and the most
    specific of all the mounts wins. The filesystem is read once here, and not
    when a path is matched.

    Args:
        pairs: ``(mount, recorded prefix)`` pairs, as :func:`reverse_path_map`
            returns them.

    Returns:
        Each pair, and a pair for the resolved mount when it differs, without
        repeats.
    """
    expanded = dict.fromkeys(
        pair
        for mount, recorded in pairs
        for pair in ((mount, recorded), (mount.resolve(), recorded))
    )
    return _longest_first(expanded)


def path_map_from_environment(
    environ: Mapping[str, str] | None = None,
) -> list[tuple[Path, Path]]:
    """The prefix pairs that ``MOSAIC_PATH_MAP`` declares, longest source first.

    The value is a JSON object ``{source_prefix: destination_prefix}`` that
    declares one storage at two mount points: a path under a source prefix is
    read under the destination prefix. Prefixes match by path component, so
    ``/data`` does not match ``/data2/x``, and a trailing slash does not matter.

    Args:
        environ: The environment to read. ``os.environ`` when ``None``.

    Returns:
        The normalized pairs. Empty when the variable is unset, empty, blank or
        ``{}``.

    Raises:
        PathMapError: The value is not JSON, not an object, holds a key or value
            that is not a non-empty string, holds a prefix that is not absolute
            after ``~`` expansion, or maps two source prefixes to one
            destination prefix.
    """
    source = os.environ if environ is None else environ
    raw = source.get(PATH_MAP_VARIABLE, "").strip()
    if not raw:
        return []
    try:
        declared: object = json.loads(raw)
    except json.JSONDecodeError as error:
        raise _path_map_error(f"{raw!r} is not JSON") from error
    if not is_str_mapping(declared):
        raise _path_map_error("it must be a JSON object")
    prefixes: dict[str, str] = {}
    destinations: set[Path] = set()
    for key, value in declared.items():
        if not isinstance(value, str) or not key or not value:
            raise _path_map_error(
                f"the entry {key!r}: {value!r} must map a prefix to a prefix"
            )
        for prefix in (key, value):
            if not user_path(prefix).is_absolute():
                raise _path_map_error(f"the prefix {prefix!r} is not absolute")
        destination = user_path(value)
        if destination in destinations:
            raise _path_map_error("two source prefixes map to one destination prefix")
        destinations.add(destination)
        prefixes[key] = value
    return normalize_path_map(prefixes)


def _path_map_error(reason: str) -> PathMapError:
    return PathMapError(
        f"{PATH_MAP_VARIABLE} is malformed: {reason}. Expected a JSON object of "
        f'absolute prefixes, for example {PATH_MAP_VARIABLE}={{"/data": '
        f'"/mnt/share/data"}}.'
    )


def remap_single_path(path: Path, mapping: Sequence[tuple[Path, Path]]) -> Path | None:
    """Rewrite *path* under the first matching prefix pair, or ``None``.

    *mapping* is ``(source_prefix, destination_prefix)`` pairs; the caller orders
    them, longest prefix first, so the most specific match wins.
    """
    for source, destination in mapping:
        try:
            relative = path.relative_to(source)
        except ValueError:
            continue
        return destination / relative
    return None


def resolve_stored_path(
    stored: str | Path,
    anchor: Path,
    *,
    path_map: Sequence[tuple[Path, Path]] | None = None,
) -> Path:
    """Resolve a stored index path cell to an absolute path.

    A relative cell is resolved against *anchor* and returned immediately: it
    names a location inside the tree, which is true whether or not the file
    exists yet, so it is never a candidate for remapping. *anchor* is read only
    in that case.

    An absolute cell is returned as it stands when the caller has no *path_map*
    (``None`` or empty), without a stat, and when it exists. When it does not
    exist, it is a path recorded on another machine or before a move, so
    *path_map* gets to rewrite it; an unmapped path is returned unchanged rather
    than raising, leaving the caller to report the miss.

    A ``~`` is expanded before either test. ``Path("~/x").is_absolute()`` is
    False, so an unexpanded cell would take the relative branch and be anchored
    into ``<anchor>/~/x`` -- a plausible path naming nothing. Cells mosaic writes
    never begin with ``~``; ones reaching this through an op's params can.
    """
    path = user_path(stored)
    if not path.is_absolute():
        return (anchor / path).resolve()
    if not path_map:
        return path
    if path.exists():
        return path
    remapped = remap_single_path(path, path_map)
    return path if remapped is None else remapped


def stored_form(resolved: Path, base: Path) -> str:
    """The cell that an index stores for *resolved*.

    The cell is root-relative inside *base* and absolute outside it, which
    :func:`resolve_stored_path` reverses. Neither argument is resolved here and
    the filesystem is not touched, so a caller that stores many paths under one
    directory resolves *base* and that directory once.

    Args:
        resolved: A resolved absolute path.
        base: The resolved dataset directory that a relative cell is anchored to.

    Returns:
        *resolved* relative to *base* when it lies under it, else *resolved*.
    """
    try:
        return str(resolved.relative_to(base))
    except ValueError:
        return str(resolved)


def resolve_stored_paths(
    stored: Iterable[str | Path],
    anchor: Callable[[], Path],
    *,
    path_map: Sequence[tuple[Path, Path]] | None = None,
) -> list[Path]:
    """Resolve each cell of *stored* as :func:`resolve_stored_path` does.

    The answers are those of the one-at-a-time call. The difference is cost for a
    list of thousands of cells: *anchor* is called once, and each directory is
    resolved once, where the call resolves every component of every path. A cell
    that is absolute, or that holds ``..``, goes through the one-at-a-time call.

    Args:
        stored: The cells to resolve.
        anchor: Gives the directory that a relative cell is resolved against. It is
            called when the first relative cell needs it, and not at all when none
            does.
        path_map: As for :func:`resolve_stored_path`.
    """
    base: Path | None = None
    directories: dict[Path, Path] = {}
    resolved: list[Path] = []
    for cell in stored:
        path = user_path(cell)
        if path.is_absolute():
            resolved.append(resolve_stored_path(path, path, path_map=path_map))
            continue
        if base is None:
            base = anchor()
        if ".." in path.parts or not path.parts:
            resolved.append(resolve_stored_path(path, base, path_map=path_map))
            continue
        joined = base / path
        parent = directories.get(joined.parent)
        if parent is None:
            parent = directories[joined.parent] = joined.parent.resolve()
        target = parent / joined.name
        resolved.append(target.resolve() if target.is_symlink() else target)
    return resolved


def manifest_file_path(recorded: str) -> str:
    """The path of a frame-extraction manifest's ``files`` record, from its directory.

    A manifest written before relative paths names each file by the absolute
    path of the machine that extracted it. The file sits beside the manifest,
    so only that path's file name is kept. A relative record is returned as
    recorded.

    Args:
        recorded: The record's ``path`` as the manifest stores it.

    Returns:
        The file's path relative to the manifest's directory.
    """
    path = PurePosixPath(recorded)
    return path.name if path.is_absolute() else recorded


def link_tree(base: Path, target: Path) -> Path | None:
    """The directory that a relative link's ``..`` steps lead to, or ``None``.

    The tree is the common directory of *base* and the link's target, both taken
    lexically: neither path is resolved. A link that crosses no symlink reaches
    its target and any sibling of it inside the tree by a relative path,
    wherever the tree is mounted.

    Args:
        base: The resolved directory of the dataset that declares the link.
        target: The linked dataset's directory, the link's relative path joined
            to *base* and normalized without resolving it.

    Returns:
        The tree, or ``None`` when it is the file-system root (its own anchor)
        or when ``os.path.commonpath`` refuses the two paths, as it does on
        Windows for paths on two drives.
    """
    try:
        tree = Path(os.path.commonpath([base, target]))
    except ValueError:
        return None
    return None if tree == Path(tree.anchor) else tree


def tree_relative_cell(
    lexical: Path, resolved: Path, anchor: Path, tree: Path | None, target: Path
) -> str | None:
    """The cell that names a file from inside a link's tree, or ``None``.

    The cell is relative only when the file lies under *tree* and neither the
    link's target nor the file is reached through a symlink: *target* and
    *lexical* each resolve to themselves, and *lexical* is the file that
    *resolved* names. A cell that a path map remapped then differs from its
    lexical form, and a file behind a symlink would move apart from the tree, so
    each is stored absolute by the caller.

    Args:
        lexical: The file's normalized path, built from the link's target
            without resolving it.
        resolved: The file as the linked dataset resolves its stored cell,
            with that dataset's path map applied.
        anchor: The resolved directory that the relative cell is read against.
        tree: The link's tree, from :func:`link_tree`.
        target: The link's normalized target, built without resolving it.

    Returns:
        *lexical* relative to *anchor* in POSIX form, or ``None`` when the cell
        is stored absolute, including when ``os.path.relpath`` refuses the two
        paths.
    """
    if tree is None or not lexical.is_relative_to(tree):
        return None
    if target.resolve() != target or lexical.resolve() != lexical:
        return None
    if lexical != resolved.resolve():
        return None
    try:
        return Path(os.path.relpath(lexical, anchor)).as_posix()
    except ValueError:
        return None
