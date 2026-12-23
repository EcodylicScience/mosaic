"""No external environment locks another wheel that loads ffmpeg in its process.

Two ffmpeg builds in one process can crash it. The Ultralytics and POLO
environments hold two on purpose: the ``av`` wheel, which the runner decodes
through, and the ``opencv-python-headless`` wheel, which Ultralytics imports. On a
Mac that pair prints a duplicate-class warning, which is expected there
(``src/mosaic/tracking/external/README.md``). The check below keeps a lock from
adding a third.

A lock does not list wheel contents. The check knows the wheels in
:data:`_WHEELS_THAT_LOAD_FFMPEG` by name, and a wheel that is not on the list can
bring ffmpeg without failing it. ``imageio-ffmpeg`` is not on the list, because it
runs its ffmpeg as a separate program.

The root ``uv.lock`` is not read. It resolves every extra at once, and no
environment is built from it.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel, Field

from tests.helpers import SOURCE_ROOT

_WHEELS_THAT_LOAD_FFMPEG: Final = frozenset(
    {
        "av",
        "decord",
        "decord2",
        "eva-decord",
        "ffpyplayer",
        "nvidia-dali-cuda110",
        "nvidia-dali-cuda120",
        "nvidia-dali-cuda130",
        "opencv-contrib-python",
        "opencv-contrib-python-headless",
        "opencv-python",
        "opencv-python-headless",
        "pynvvideocodec",
        "torchcodec",
        "video-reader-rs",
    }
)

_ALLOWED: Final = frozenset({"av", "opencv-python-headless"})

_NEVER_INSTALLED: Final = "sys_platform == 'never'"
"""The marker that an override gives a dependency that no platform installs."""

_LOCKS: Final = sorted(SOURCE_ROOT.rglob("uv.lock"))


class _Dependency(BaseModel):
    name: str
    marker: str = ""


class _Package(BaseModel):
    name: str
    dependencies: list[_Dependency] = []
    optional_dependencies: dict[str, list[_Dependency]] = Field(
        default={}, alias="optional-dependencies"
    )
    dev_dependencies: dict[str, list[_Dependency]] = Field(
        default={}, alias="dev-dependencies"
    )


class _Lock(BaseModel):
    package: list[_Package]


def _installable(lock: str) -> set[str]:
    """The packages of *lock* that a platform can install."""
    packages = _Lock.model_validate(tomllib.loads(lock)).package
    edges = [
        dependency
        for package in packages
        for group in (
            [package.dependencies],
            package.optional_dependencies.values(),
            package.dev_dependencies.values(),
        )
        for dependencies in group
        for dependency in dependencies
    ]
    named = {edge.name for edge in edges}
    reached = {edge.name for edge in edges if edge.marker != _NEVER_INSTALLED}
    return {package.name for package in packages} - (named - reached)


def _further_ffmpeg_wheels(lock: str) -> set[str]:
    return (_installable(lock) & _WHEELS_THAT_LOAD_FFMPEG) - _ALLOWED


def _lock_id(lock: Path) -> str:
    return lock.parent.name


def test_the_external_environments_are_found() -> None:
    assert {"ultralytics-env", "polo-env"} <= {_lock_id(lock) for lock in _LOCKS}


@pytest.mark.parametrize("lock", _LOCKS, ids=_lock_id)
def test_an_external_environment_locks_no_further_ffmpeg_wheel(lock: Path) -> None:
    further = _further_ffmpeg_wheels(lock.read_text())

    assert not further, (
        f"{lock} installs {sorted(further)}, which loads ffmpeg in the process. "
        "Allowed are av and opencv-python-headless."
    )


def _lock_depending_on(dependency: str, marker: str = "") -> str:
    name = dependency.partition(" ")[0]
    suffix = f', marker = "{marker}"' if marker else ""
    return f"""
[[package]]
name = "environment"
dependencies = [{{ name = "{name}"{suffix} }}]

[[package]]
name = "{name}"
"""


@pytest.mark.parametrize("wheel", ["decord", "torchcodec", "opencv-python"])
def test_a_further_ffmpeg_wheel_is_reported(wheel: str) -> None:
    assert _further_ffmpeg_wheels(_lock_depending_on(wheel)) == {wheel}


@pytest.mark.parametrize("wheel", ["av", "opencv-python-headless", "imageio-ffmpeg"])
def test_an_allowed_wheel_is_not_reported(wheel: str) -> None:
    assert _further_ffmpeg_wheels(_lock_depending_on(wheel)) == set()


def test_a_wheel_that_no_platform_installs_is_not_reported() -> None:
    lock = _lock_depending_on("opencv-python", "sys_platform == 'never'")

    assert _further_ffmpeg_wheels(lock) == set()
