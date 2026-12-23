"""The keypoint-MoSeq lock installs on Apple silicon with the documented Python.

The Mac instructions run ``uv sync`` with one Python version. A package that the
lock gives no Mac wheel for stops that command, or has to compile on the user's
machine. These tests read the lock and need neither keypoint-MoSeq nor its
license. A lock does not say whether a source distribution builds, so a package
may build from source only when it is named here.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Final, NotRequired, TypedDict, cast

from packaging.markers import Marker
from packaging.tags import compatible_tags, cpython_tags, mac_platforms
from packaging.utils import parse_wheel_filename

from tests.helpers import REPO_ROOT

_ENVIRONMENT: Final = Path("src", "mosaic", "behavior", "feature_library", "external")
_PROJECT: Final = "mosaic-kpms-env"
_MAC_PYTHON: Final = (3, 12)
_MAC_COMMAND: Final = f"uv sync --python {_MAC_PYTHON[0]}.{_MAC_PYTHON[1]}"
_MACOS: Final = (13, 0)
"""The oldest macOS that the guides name."""
_GUIDES: Final = {
    Path("docs", "installation.md"): "### keypoint-MoSeq",
    _ENVIRONMENT / "README.md": "## Install",
}
"""Each guide, with the heading of its install section."""
# Pure Python packages that publish a source distribution and no wheel.
_BUILDS_FROM_SOURCE: Final = frozenset(
    {"commentjson", "jax-moseq", "keypoint-moseq", "lark-parser"}
)
_CUDA: Final = ("jax-cuda12-pjrt", "jax-cuda12-plugin")


class _Dependency(TypedDict):
    name: str
    version: NotRequired[str]
    marker: NotRequired[str]
    extra: NotRequired[list[str]]


_Wheel = TypedDict("_Wheel", {"url": str})

_Package = TypedDict(
    "_Package",
    {
        "name": str,
        "version": str,
        "dependencies": NotRequired[list[_Dependency]],
        "optional-dependencies": NotRequired[dict[str, list[_Dependency]]],
        "wheels": NotRequired[list[_Wheel]],
    },
)


def _locked() -> list[_Package]:
    text = (REPO_ROOT / _ENVIRONMENT / "uv.lock").read_text(encoding="utf-8")
    return cast("list[_Package]", tomllib.loads(text)["package"])


def _installed(sys_platform: str, system: str, machine: str) -> list[_Package]:
    """The locked packages that a sync installs on one platform."""
    version = f"{_MAC_PYTHON[0]}.{_MAC_PYTHON[1]}"
    environment = {
        "sys_platform": sys_platform,
        "platform_system": system,
        "platform_machine": machine,
        "python_version": version,
        "python_full_version": f"{version}.0",
        "implementation_name": "cpython",
        "platform_python_implementation": "CPython",
        "os_name": "posix",
    }
    packages = _locked()
    pending: list[_Dependency] = [{"name": _PROJECT}]
    visited: set[tuple[str, str, str]] = set()
    found: dict[tuple[str, str], _Package] = {}
    while pending:
        dependency = pending.pop()
        marker = dependency.get("marker")
        if marker is not None and not Marker(marker).evaluate(environment):
            continue
        for package in packages:
            if package["name"] != dependency["name"]:
                continue
            if dependency.get("version", package["version"]) != package["version"]:
                continue
            key = (package["name"], package["version"])
            for extra in ["", *dependency.get("extra", [])]:
                if (*key, extra) in visited:
                    continue
                visited.add((*key, extra))
                found[key] = package
                if extra:
                    optional = package.get("optional-dependencies", {})
                    pending.extend(optional.get(extra, []))
                else:
                    pending.extend(package.get("dependencies", []))
    return list(found.values())


def test_every_package_has_a_wheel_for_apple_silicon() -> None:
    platforms = list(mac_platforms(_MACOS, "arm64"))
    interpreter = f"cp{_MAC_PYTHON[0]}{_MAC_PYTHON[1]}"
    supported = {
        *cpython_tags(_MAC_PYTHON, platforms=platforms),
        *compatible_tags(_MAC_PYTHON, interpreter, platforms),
    }

    without_wheel = {
        package["name"]
        for package in _installed("darwin", "Darwin", "arm64")
        if package["name"] != _PROJECT
        and not any(
            parse_wheel_filename(wheel["url"].rsplit("/", 1)[1])[3] & supported
            for wheel in package.get("wheels", [])
        )
    }

    assert without_wheel == _BUILDS_FROM_SOURCE


def test_linux_installs_the_cuda_packages_at_the_jax_version() -> None:
    for machine in ("x86_64", "aarch64"):
        versions = {
            package["name"]: package["version"]
            for package in _installed("linux", "Linux", machine)
        }
        assert [versions.get(name) for name in _CUDA] == [versions["jax"]] * 2


def test_the_project_pins_the_locked_keypoint_moseq() -> None:
    text = (REPO_ROOT / _ENVIRONMENT / "pyproject.toml").read_text(encoding="utf-8")
    dependencies = tomllib.loads(text)["project"]["dependencies"]
    locked = [p["version"] for p in _locked() if p["name"] == "keypoint-moseq"]

    assert [f"keypoint-moseq=={version}" for version in locked] == [
        line for line in dependencies if line.startswith("keypoint-moseq")
    ]


def test_the_guides_give_the_mac_command() -> None:
    for guide, heading in _GUIDES.items():
        text = (REPO_ROOT / guide).read_text(encoding="utf-8")
        level = heading.split(" ", 1)[0]
        section = text.split(f"\n{heading}\n", 1)[1].split(f"\n{level} ", 1)[0]
        assert _MAC_COMMAND in section, guide
