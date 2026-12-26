"""Installed entry points for the tests of what a package declares to mosaic.

:func:`install_entry_points` makes a set of entry points the installed ones, in this
process, and records which groups the code under test asks for.
:func:`run_with_distribution` runs a fresh interpreter that sees one installed
distribution, ``x`` at version ``1.0``, which declares entry points and ships the
modules they name. :class:`CountingEntryPoint` counts its loads, and
:class:`FailingEntryPoint` raises when it loads.
"""

from __future__ import annotations

import importlib
import os
import sys
import textwrap
import uuid
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from importlib.metadata import Distribution, EntryPoint
from pathlib import Path
from subprocess import CompletedProcess
from typing import ClassVar, override

import pytest

import mosaic.entry_points as entry_points_module
from mosaic.core.label_converter import (
    INSTALLED_STATE as LABEL_STATE,
)
from mosaic.core.label_converter import (
    LABEL_CONVERTERS,
    ensure_label_converters_registered,
)
from mosaic.core.schema import INSTALLED_STATE as SCHEMA_STATE
from mosaic.core.schema import TRACK_SCHEMAS, ensure_track_schemas_registered
from mosaic.core.track_converter import (
    INSTALLED_STATE as TRACK_STATE,
)
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    ensure_track_converters_registered,
)
from mosaic.entry_points import InstalledState, drop_carried_registrations
from tests.helpers.processes import run_child

__all__ = [
    "AcmeEntryPoint",
    "CountingEntryPoint",
    "FailingEntryPoint",
    "install_entry_points",
    "installed_features",
    "installed_label_converters",
    "installed_track_schemas",
    "installed_track_converters",
    "plugin_module",
    "run_with_distribution",
]


class CountingEntryPoint(EntryPoint):
    """An entry point that counts its loads in :attr:`loads`, across instances.

    A test sets ``loads`` to zero before it installs one.
    """

    loads: ClassVar[int] = 0

    @override
    def load(self) -> object:
        type(self).loads += 1
        return super().load()


class FailingEntryPoint(EntryPoint):
    """An entry point whose load raises ``ImportError("the module is broken")``."""

    @override
    def load(self) -> object:
        msg = "the module is broken"
        raise ImportError(msg)


class AcmeDistribution(Distribution):
    """The installed distribution ``acme-tracks`` at version 1.2.0."""

    @override
    def read_text(self, filename: str) -> str | None:
        if filename == "METADATA":
            return "Metadata-Version: 2.1\nName: acme-tracks\nVersion: 1.2.0\n"
        return None

    @override
    def locate_file(self, path: str | os.PathLike[str]) -> Path:
        return Path(path)


class AcmeEntryPoint(EntryPoint):
    """An entry point that the distribution ``acme-tracks`` 1.2.0 declares."""

    def __init__(self, name: str, value: str, group: str) -> None:
        super().__init__(name, value, group)
        vars(self).update(dist=AcmeDistribution())


def install_entry_points(
    monkeypatch: pytest.MonkeyPatch, *found: EntryPoint
) -> list[str]:
    """Make *found* the installed entry points, and record the groups asked for.

    Args:
        monkeypatch: The test's monkeypatch, which restores the lookup afterwards.
        *found: The entry points that exist, whatever their group.

    Returns:
        The list that each lookup appends its group to, in order.
    """
    groups: list[str] = []

    def lookup(*, group: str) -> tuple[EntryPoint, ...]:
        groups.append(group)
        return tuple(each for each in found if each.group == group)

    monkeypatch.setattr(entry_points_module, "entry_points", lookup)
    return groups


def write_distribution(
    directory: Path,
    entry_points_txt: str,
    modules: Mapping[str, str],
    *,
    name: str = "x",
) -> None:
    """Write the metadata and modules of a distribution *name* of version 1.0.

    Args:
        directory: A directory that a child finds on ``PYTHONPATH``.
        entry_points_txt: The content of the distribution's ``entry_points.txt``.
        modules: The source of each module the entry points name, by module name.
        name: The distribution's name.
    """
    dist_info = directory / f"{name}.dist-info"
    dist_info.mkdir(exist_ok=True)
    _ = (dist_info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n", encoding="utf-8"
    )
    _ = (dist_info / "entry_points.txt").write_text(entry_points_txt, encoding="utf-8")
    for module, source in modules.items():
        _ = (directory / f"{module}.py").write_text(
            textwrap.dedent(source), encoding="utf-8"
        )


def run_with_distribution(
    tmp_path: Path,
    entry_points_txt: str,
    modules: Mapping[str, str],
    argv: Sequence[str],
) -> CompletedProcess[str]:
    """Run *argv* in a child process that sees a distribution ``x`` of version 1.0.

    Args:
        tmp_path: A directory that the distribution's metadata and modules are
            written into and that the child finds on ``PYTHONPATH``.
        entry_points_txt: The content of the distribution's ``entry_points.txt``.
        modules: The source of each module the entry points name, by module name.
        argv: The command to run, its first item usually ``sys.executable``.
    """
    write_distribution(tmp_path, entry_points_txt, modules)
    inherited = os.environ.get("PYTHONPATH")
    path = os.pathsep.join([str(tmp_path), inherited] if inherited else [str(tmp_path)])
    return run_child(argv, env={**os.environ, "PYTHONPATH": path})


@contextmanager
def installed_track_converters(
    monkeypatch: pytest.MonkeyPatch, *found: EntryPoint
) -> Generator[list[str]]:
    """Make *found* the installed entry points, to be loaded by the next ``ensure``.

    The group of the installed packages loads before the block, and the load of
    *found* runs inside it. On exit the registered converters, their origins and the
    recorded refusals are what they were on entry, and no further load runs.

    Args:
        monkeypatch: The test's monkeypatch, which restores the lookup afterwards.
        *found: The entry points that exist, whatever their group.

    Yields:
        The groups that each lookup asked for, in order.
    """
    ensure_track_converters_registered()
    groups = install_entry_points(monkeypatch, *found)
    with _reloaded(monkeypatch, TRACK_CONVERTERS, TRACK_STATE):
        yield groups


@contextmanager
def installed_label_converters(
    monkeypatch: pytest.MonkeyPatch, *found: EntryPoint
) -> Generator[list[str]]:
    """Do what :func:`installed_track_converters` does, for label converters."""
    ensure_label_converters_registered()
    groups = install_entry_points(monkeypatch, *found)
    with _reloaded(monkeypatch, LABEL_CONVERTERS, LABEL_STATE):
        yield groups


@contextmanager
def installed_features(
    monkeypatch: pytest.MonkeyPatch, *found: EntryPoint
) -> Generator[list[str]]:
    """Do what :func:`installed_track_converters` does, for features.

    Both cached step catalogs are dropped on exit, so that no later test reads one
    built with the features of this block.
    """
    # Imported here: the helpers are imported by every test, and the feature
    # library is not.
    from mosaic.behavior.feature_library.registry import (
        FEATURES,
        INSTALLED_STATE,
        ensure_features_registered,
    )
    from mosaic.core.pipeline.graph.resolve import (
        builtin_declaration_catalog,
        builtin_editor_catalog,
    )

    ensure_features_registered()
    groups = install_entry_points(monkeypatch, *found)
    try:
        with _reloaded(monkeypatch, FEATURES, INSTALLED_STATE):
            yield groups
    finally:
        builtin_declaration_catalog.cache_clear()
        builtin_editor_catalog.cache_clear()


@contextmanager
def installed_track_schemas(
    monkeypatch: pytest.MonkeyPatch, *found: EntryPoint
) -> Generator[list[str]]:
    """Do what :func:`installed_track_converters` does, for track schemas.

    Both converter groups load again too, because a schema's module may add
    converters and a converter may name a schema.
    """
    _ = ensure_track_schemas_registered()
    ensure_track_converters_registered()
    ensure_label_converters_registered()
    groups = install_entry_points(monkeypatch, *found)
    with (
        _reloaded(monkeypatch, TRACK_SCHEMAS, SCHEMA_STATE),
        _reloaded(monkeypatch, TRACK_CONVERTERS, TRACK_STATE),
        _reloaded(monkeypatch, LABEL_CONVERTERS, LABEL_STATE),
    ):
        yield groups


@contextmanager
def _reloaded[Key, Registered](
    monkeypatch: pytest.MonkeyPatch,
    registry: dict[Key, Registered],
    state: InstalledState,
) -> Generator[None]:
    """Let the next ``ensure`` load again, then restore *registry* and *state*."""
    registered = dict(registry)
    origins = dict(state.origins)
    refusals = dict(state.refusals)
    monkeypatch.setattr(state, "loaded", False)
    try:
        yield
    finally:
        _ = drop_carried_registrations(registry=registry)
        registry.clear()
        registry.update(registered)
        state.origins.clear()
        state.origins.update(origins)
        state.refusals.clear()
        state.refusals.update(refusals)
        state.loaded = True


def plugin_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source: str) -> str:
    """Write *source* as a module of a name unique to the call and return its name.

    The module lies under *tmp_path*, which the test's imports find first, so its
    first import is the one that runs *source*.
    """
    name = f"acme_plugin_{uuid.uuid4().hex}"
    _ = (tmp_path / f"{name}.py").write_text(textwrap.dedent(source), encoding="utf-8")
    monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
    importlib.invalidate_caches()
    return name
