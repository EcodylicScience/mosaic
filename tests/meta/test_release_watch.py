"""``tools/release_watch.py``, the notice of new releases of the tools mosaic runs."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from tests.helpers import REPO_ROOT
from tools import release_watch

_TOOLS = (
    "Ultralytics",
    "POLO",
    "FERAL",
    "SLEAP",
    "TRex",
    "Lightning Pose",
    "lightning-action",
    "HiDRA",
    "keypoint-MoSeq",
    "VAME",
)


def _answer(url: str) -> bytes:
    """What each index answers with, for one invented release of every tool."""
    date = "2030-01-02T03:04:05Z"
    if url.startswith("https://pypi.org/"):
        body: object = {
            "info": {"version": "99.1.0"},
            "releases": {"99.1.0": [{"upload_time_iso_8601": date}]},
        }
    elif url.endswith("/releases/latest"):
        body = {"tag_name": "v99.2.0", "published_at": date}
    elif url.startswith("https://api.github.com/"):
        body = [{"sha": "abcdef0123456789", "commit": {"committer": {"date": date}}}]
    else:
        body = {"sha": "fedcba9876543210", "lastModified": date}
    return json.dumps(body).encode()


def _offline(url: str) -> bytes:
    raise OSError(url)


def _rows(table: str) -> dict[str, list[str]]:
    """The cells of each row of *table*, by the tool in the first cell."""
    lines = [line for line in table.splitlines() if line.startswith("|")]
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    return {row[0]: row[1:] for row in cells[2:]}


def test_every_tool_has_a_row() -> None:
    rows = _rows(release_watch.release_table(REPO_ROOT, _answer))

    assert set(_TOOLS) <= set(rows)


def test_the_version_in_mosaic_of_every_tool_is_readable() -> None:
    """A moved constant or a reworded sentence fails here, not as a silent unknown."""
    rows = _rows(release_watch.release_table(REPO_ROOT, _answer))

    assert [name for name, row in rows.items() if "unknown" in row[:3]] == []


def test_a_row_gives_the_locked_version_and_the_newest_release_with_its_date() -> None:
    lock = REPO_ROOT / "src/mosaic/tracking/external/ultralytics-env/uv.lock"
    [locked] = [
        package["version"]
        for package in tomllib.loads(lock.read_text())["package"]
        if package["name"] == "ultralytics"
    ]

    row = _rows(release_watch.release_table(REPO_ROOT, _answer))["Ultralytics"]

    assert row[:3] == [locked, "99.1.0", "2030-01-02"]


def test_an_index_that_cannot_be_read_shows_unknown() -> None:
    row = _rows(release_watch.release_table(REPO_ROOT, _offline))["VAME"]

    assert row[1:3] == ["unknown", "unknown"]


def test_a_version_that_cannot_be_read_in_mosaic_shows_unknown(tmp_path: Path) -> None:
    rows = _rows(release_watch.release_table(tmp_path, _answer))

    assert rows["Ultralytics"][0] == "unknown"
    assert rows["Ultralytics"][1] == "99.1.0"


@pytest.mark.parametrize("name", ["SLEAP", "TRex", "keypoint-MoSeq", "VAME"])
def test_a_notice_only_tool_gives_its_reason(name: str) -> None:
    row = _rows(release_watch.release_table(REPO_ROOT, _answer))[name]

    assert row[3].startswith("Notice only: ")


def _default_yaml(values: dict[str, object]) -> str:
    """A ``default.yaml`` with *values* among its detection settings."""
    body = "".join(f"{key}: {json.dumps(value)}\n" for key, value in values.items())
    return (
        "task: detect\n"
        "# Train settings ----------\n"
        "epochs: 100\n"
        "# Val/Test settings ----------\n"
        f"{body}"
        "# Predict settings ----------\n"
        "source:\n"
        "# Export settings ----------\n"
        "format: onnx\n"
    )


def test_unchanged_detection_defaults_are_reported_as_unchanged() -> None:
    recorded = dict(release_watch.RECORDED_DETECTION_DEFAULTS)

    assert release_watch.changed_detection_defaults(_default_yaml(recorded)) == []


def test_each_changed_detection_default_is_named() -> None:
    newest = dict(release_watch.RECORDED_DETECTION_DEFAULTS)
    newest["iou"] = None
    del newest["end2end"]
    newest["nms"] = None

    changes = release_watch.changed_detection_defaults(_default_yaml(newest))

    assert changes == [
        "`end2end` is gone",
        "`iou` was `0.7` and is `null`",
        "`nms` is new, with `null`",
    ]


def test_a_file_without_the_detection_sections_is_not_read_as_unchanged() -> None:
    with pytest.raises(ValueError, match="no section named"):
        _ = release_watch.changed_detection_defaults("task: detect\n")


def test_the_recorded_detection_defaults_are_those_of_the_locked_release() -> None:
    """A relock of Ultralytics records its detection defaults again."""
    lock = REPO_ROOT / "src/mosaic/tracking/external/ultralytics-env/uv.lock"
    [locked] = [
        package["version"]
        for package in tomllib.loads(lock.read_text())["package"]
        if package["name"] == "ultralytics"
    ]

    assert locked == release_watch.RECORDED_DETECTION_VERSION


def test_the_command_succeeds_when_no_index_answers(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert release_watch.main(["table"], fetch=_offline) == 0
    assert "unknown" in capsys.readouterr().out


def test_a_missing_default_yaml_is_reported_without_failing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    arguments = ["detection-defaults", "--default-yaml", str(tmp_path / "absent")]

    assert release_watch.main(arguments) == 0
    assert "unknown" in capsys.readouterr().out
