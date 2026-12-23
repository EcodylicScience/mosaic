"""Reports the newest release of each tool that mosaic runs.

The locks and the pinned versions keep two machines on one release, and so nothing
in the repository moves when a tool publishes a new one. ``table`` prints, as
Markdown, the version that mosaic has of each tool beside the newest release and
its date. ``detection-defaults`` names what an Ultralytics ``default.yaml`` changed
against the detection settings recorded here.

Both report and neither judges: a newer release, a changed default and a version
that cannot be read all leave the exit status 0. A value that cannot be read is
written as ``unknown``. ``.github/workflows/releases.yml`` runs both every week.
"""

from __future__ import annotations

import argparse
import http.client
import os
import re
import sys
import tomllib
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import yaml
from pydantic import BaseModel, TypeAdapter

type Fetch = Callable[[str], bytes]
"""Returns the body of the response to a ``GET`` of a URL."""

_ROOT: Final = Path(__file__).resolve().parents[1]
_UNKNOWN: Final = "unknown"
_UNREADABLE: Final = (OSError, ValueError, LookupError, http.client.HTTPException)
"""What reading a file or an index raises. A pydantic error is a ``ValueError``."""


@dataclass(frozen=True, slots=True)
class Release:
    """One published version of a tool, and the day it was published."""

    version: str
    date: str


@dataclass(frozen=True, slots=True)
class Tool:
    """A tool that mosaic runs.

    Attributes:
        name: The name in the table.
        in_mosaic: Reads the version that mosaic has from a checkout.
        newest: Reads the newest release from the tool's index.
        tested: Where mosaic's tests run against that release, or why none do.
    """

    name: str
    in_mosaic: Callable[[Path], str]
    newest: Callable[[Fetch], Release]
    tested: str


# --- what mosaic has --------------------------------------------------------

_ENVIRONMENTS: Final = "src/mosaic/tracking/external"
_FEATURE_ENVIRONMENTS: Final = "src/mosaic/behavior/feature_library/external"


class _Source(BaseModel):
    git: str = ""


class _Locked(BaseModel):
    name: str
    version: str = ""
    source: _Source = _Source()


class _Lock(BaseModel):
    package: list[_Locked]


def _locked(root: Path, lock: str, package: str) -> _Locked:
    document = _Lock.model_validate(tomllib.loads((root / lock).read_text()))
    for locked in document.package:
        if locked.name == package:
            return locked
    raise LookupError(f"{lock} locks no {package}")


def _lock_version(lock: str, package: str) -> Callable[[Path], str]:
    def read(root: Path) -> str:
        return _locked(root, lock, package).version

    return read


def _polo_version(root: Path) -> str:
    locked = _locked(root, f"{_ENVIRONMENTS}/polo-env/uv.lock", "ultralytics")
    _, _, commit = locked.source.git.partition("#")
    if not commit:
        raise LookupError("the POLO lock names no commit")
    return f"{locked.version} (commit {commit[:7]})"


def _found(root: Path, path: str, pattern: str) -> str:
    match = re.search(pattern, (root / path).read_text())
    if match is None:
        raise LookupError(f"{path} does not match {pattern!r}")
    return match.group(1)


def _constant(path: str, name: str) -> Callable[[Path], str]:
    def read(root: Path) -> str:
        return _found(root, path, rf'(?m)^{name}: Final = "([^"]+)"')

    return read


def _measured(tool: str) -> Callable[[Path], str]:
    """The release that the installation guide says was measured."""

    def read(root: Path) -> str:
        sentence = _found(
            root, "docs/installation.md", r"The versions\s+were ([^_]+?)\.\n"
        )
        match = re.search(rf"\b{tool}\s+([0-9]+(?:\.[0-9]+)*)", sentence)
        if match is None:
            raise LookupError(f"the guide names no measured {tool} release")
        return match.group(1)

    return read


def _sleap_nn_range(root: Path) -> str:
    version = "src/mosaic/tracking/sleap/version.py"
    oldest = _constant(version, "SLEAP_NN_EMBEDDING_MIN")(root)
    below = _constant(version, "SLEAP_NN_BELOW")(root)
    return f"{oldest}, training and export below {below}"


def _unpinned(_root: Path) -> str:
    return "not pinned (default branch)"


def _hidra_weights(root: Path) -> str:
    feature = "src/mosaic/behavior/feature_library/hidra_feature.py"
    return _constant(feature, "DEFAULT_WEIGHTS_REVISION")(root)[:7]


# --- what is published ------------------------------------------------------


class _File(BaseModel):
    upload_time_iso_8601: str


class _Info(BaseModel):
    version: str


class _Project(BaseModel):
    info: _Info
    releases: dict[str, list[_File]]


class _GitHubRelease(BaseModel):
    tag_name: str
    published_at: str


class _Committer(BaseModel):
    date: str


class _Commit(BaseModel):
    committer: _Committer


class _Head(BaseModel):
    sha: str
    commit: _Commit


class _Model(BaseModel):
    sha: str
    lastModified: str  # noqa: N815 - the name in the response


_HEADS: Final = TypeAdapter(list[_Head])


def _day(timestamp: str) -> str:
    return timestamp.partition("T")[0]


def _pypi(distribution: str) -> Callable[[Fetch], Release]:
    def read(fetch: Fetch) -> Release:
        url = f"https://pypi.org/pypi/{distribution}/json"
        project = _Project.model_validate_json(fetch(url))
        version = project.info.version
        first = project.releases[version][0]
        return Release(version, _day(first.upload_time_iso_8601))

    return read


def _github_release(repository: str) -> Callable[[Fetch], Release]:
    def read(fetch: Fetch) -> Release:
        url = f"https://api.github.com/repos/{repository}/releases/latest"
        release = _GitHubRelease.model_validate_json(fetch(url))
        return Release(release.tag_name.removeprefix("v"), _day(release.published_at))

    return read


def _github_head(repository: str) -> Callable[[Fetch], Release]:
    """The newest commit, for a project that publishes no releases."""

    def read(fetch: Fetch) -> Release:
        url = f"https://api.github.com/repos/{repository}/commits?per_page=1"
        head = _HEADS.validate_json(fetch(url))[0]
        date = _day(head.commit.committer.date)
        return Release(f"commit {head.sha[:7]}", date)

    return read


def _hugging_face(repository: str) -> Callable[[Fetch], Release]:
    def read(fetch: Fetch) -> Release:
        url = f"https://huggingface.co/api/models/{repository}"
        model = _Model.model_validate_json(fetch(url))
        return Release(model.sha[:7], _day(model.lastModified))

    return read


# --- the tools --------------------------------------------------------------

_NO_REAL_TEST: Final = "Notice only: no mosaic test runs the real tool"


def _job(name: str) -> str:
    return f"Job `{name}` of `releases.yml`"


TOOLS: Final = (
    Tool(
        "Ultralytics",
        _lock_version(f"{_ENVIRONMENTS}/ultralytics-env/uv.lock", "ultralytics"),
        _pypi("ultralytics"),
        _job("tracking (ultralytics-env)"),
    ),
    Tool(
        "POLO",
        _polo_version,
        _github_head("mooch443/POLO"),
        _job("tracking (polo-env)"),
    ),
    Tool("FERAL", _lock_version("uv.lock", "feral"), _pypi("feral"), _job("feral")),
    Tool("SLEAP", _measured("SLEAP"), _pypi("sleap"), _NO_REAL_TEST),
    Tool("SLEAP (sleap-nn)", _sleap_nn_range, _pypi("sleap-nn"), _NO_REAL_TEST),
    Tool("TRex", _measured("TRex"), _github_release("mooch443/trex"), _NO_REAL_TEST),
    Tool(
        "Lightning Pose",
        _constant(
            "src/mosaic/tracking/litpose/templates/__init__.py",
            "LIGHTNING_POSE_VERSION",
        ),
        _pypi("lightning-pose"),
        _NO_REAL_TEST,
    ),
    Tool(
        "lightning-action",
        _lock_version("uv.lock", "lightning-action"),
        _pypi("lightning-action"),
        _job("lightning-action"),
    ),
    Tool(
        "HiDRA",
        _unpinned,
        _github_head("neuroethology/HiDRA"),
        "Job `hidra` of `ci.yml`, every week",
    ),
    Tool(
        "HiDRA weights",
        _hidra_weights,
        _hugging_face("Neuroethology/HiDRA"),
        "Notice only: the tests run the pinned revision",
    ),
    Tool(
        "keypoint-MoSeq",
        _lock_version(f"{_FEATURE_ENVIRONMENTS}/uv.lock", "keypoint-moseq"),
        _pypi("keypoint-moseq"),
        "Notice only: CI cannot accept its license",
    ),
    Tool(
        "VAME",
        _lock_version(f"{_FEATURE_ENVIRONMENTS}/vame-env/uv.lock", "vame-py"),
        _pypi("vame-py"),
        "Notice only: pinned to one version on purpose",
    ),
)


def release_table(root: Path, fetch: Fetch) -> str:
    """The Markdown table of the tools, for the checkout at *root*."""
    lines = [
        "## Releases of the tools mosaic runs",
        "",
        "| Tool | In mosaic | Newest release | Released | Tested against the newest |",
        "| --- | --- | --- | --- | --- |",
    ]
    for tool in TOOLS:
        try:
            current = tool.in_mosaic(root)
        except _UNREADABLE as error:
            print(f"{tool.name}: {error}", file=sys.stderr)
            current = _UNKNOWN
        try:
            newest = tool.newest(fetch)
        except _UNREADABLE as error:
            print(f"{tool.name}: {error}", file=sys.stderr)
            newest = Release(_UNKNOWN, _UNKNOWN)
        cells = (tool.name, current, newest.version, newest.date, tool.tested)
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


# --- Ultralytics' detection defaults ----------------------------------------

RECORDED_DETECTION_VERSION: Final = "8.4.121"
"""The Ultralytics release that :data:`RECORDED_DETECTION_DEFAULTS` is taken from."""

RECORDED_DETECTION_DEFAULTS: Final[Mapping[str, object]] = {
    "val": True,
    "split": "val",
    "save_json": False,
    "conf": None,
    "iou": 0.7,
    "max_det": 300,
    "quantize": None,
    "dnn": False,
    "plots": True,
    "end2end": None,
    "source": None,
    "vid_stride": 1,
    "stream_buffer": False,
    "visualize": False,
    "augment": False,
    "agnostic_nms": False,
    "classes": None,
    "retina_masks": False,
    "embed": None,
}
"""The ``Val/Test`` and ``Predict`` settings of that release's ``default.yaml``.

The runner states most of what decides a detection. A setting that it does not
state takes this default, and an upgrade that changes it can change what a model
detects under an unchanged run id.
"""

_DETECTION_SECTIONS: Final = ("Val/Test settings", "Predict settings")
_SECTION: Final = re.compile(r"(?m)^# (.+?) -{5,}$")
_SETTINGS: Final = TypeAdapter(dict[str, object])


def changed_detection_defaults(default_yaml: str) -> list[str]:
    """What *default_yaml* changed against the recorded detection settings.

    Raises:
        ValueError: *default_yaml* lacks one of the two detection sections.
    """
    # The split alternates a section's name with its body, after the preamble.
    parts = _SECTION.split(default_yaml)
    sections = dict(zip(parts[1::2], parts[2::2], strict=True))
    newest: dict[str, object] = {}
    for name in _DETECTION_SECTIONS:
        if name not in sections:
            raise ValueError(f"default.yaml has no section named {name!r}")
        newest.update(_SETTINGS.validate_python(yaml.safe_load(sections[name])))

    changes: list[str] = []
    for key in sorted(RECORDED_DETECTION_DEFAULTS.keys() | newest.keys()):
        if key not in newest:
            changes.append(f"`{key}` is gone")
            continue
        now = yaml.safe_dump(newest[key]).partition("\n")[0]
        if key not in RECORDED_DETECTION_DEFAULTS:
            changes.append(f"`{key}` is new, with `{now}`")
            continue
        recorded = RECORDED_DETECTION_DEFAULTS[key]
        if newest[key] != recorded:
            was = yaml.safe_dump(recorded).partition("\n")[0]
            changes.append(f"`{key}` was `{was}` and is `{now}`")
    return changes


def _detection_report(default_yaml: Path) -> str:
    heading = (
        f"## Ultralytics detection defaults against {RECORDED_DETECTION_VERSION}\n\n"
    )
    try:
        changes = changed_detection_defaults(default_yaml.read_text())
    except (*_UNREADABLE, yaml.YAMLError) as error:
        print(f"::warning::detection defaults unknown: {error}", file=sys.stderr)
        return f"{heading}unknown: the file could not be read.\n"
    if not changes:
        return f"{heading}No detection default changed.\n"
    # A workflow command: GitHub shows it on the run's page.
    print(
        f"::warning::{len(changes)} Ultralytics detection defaults changed",
        file=sys.stderr,
    )
    return heading + "".join(f"- {change}\n" for change in changes)


def _fetch(url: str) -> bytes:
    headers = {"User-Agent": "release-watch"}
    token = os.environ.get("GITHUB_TOKEN")
    # GitHub limits requests without a token by address, which runners share.
    if token and url.startswith("https://api.github.com/"):
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        body: bytes = response.read()
    return body


class _Arguments(argparse.Namespace):
    command: str = ""
    default_yaml: Path = Path()


def main(argv: Sequence[str] | None = None, *, fetch: Fetch = _fetch) -> int:
    parser = argparse.ArgumentParser(description="Report the tools' newest releases.")
    commands = parser.add_subparsers(dest="command", required=True)
    _ = commands.add_parser("table", help="the table of the tools and their releases")
    defaults = commands.add_parser(
        "detection-defaults", help="what a default.yaml changed"
    )
    _ = defaults.add_argument("--default-yaml", type=Path, required=True)
    arguments = parser.parse_args(argv, namespace=_Arguments())

    if arguments.command == "table":
        print(release_table(_ROOT, fetch))
    else:
        print(_detection_report(arguments.default_yaml))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
