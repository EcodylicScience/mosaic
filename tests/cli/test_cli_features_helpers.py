"""``mosaic features helpers``: which stored versions hold which helper files.

The command reads each version's sidecar and imports no definition and no helper.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Final

import pytest
from pydantic import TypeAdapter
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.definitions.define import define_feature
from mosaic.core.pipeline.definitions.store import DefinitionRecord
from tests.helpers import (
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    SHARED_DISTANCE_NAME,
    SHARED_DISTANCE_SOURCE,
    SHARED_HELPER_NAME,
    SHARED_HELPER_SECOND_SOURCE,
    SHARED_HELPER_SOURCE,
    SHARED_OFFSET_NAME,
    SHARED_OFFSET_SOURCE,
    defined_dataset,
    imported_definitions,
    invoke_ok,
)

pytestmark = pytest.mark.usefixtures("fresh_definitions")

GROUPS: Final = TypeAdapter(list[dict[str, object]])
FIRST: Final = hashlib.sha256(SHARED_HELPER_SOURCE.encode("utf-8")).hexdigest()
SECOND: Final = hashlib.sha256(SHARED_HELPER_SECOND_SOURCE.encode("utf-8")).hexdigest()


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    """Two definitions with one copy of a helper file, and one without any."""
    return defined_dataset(
        tmp_path,
        {
            SHARED_DISTANCE_NAME: SHARED_DISTANCE_SOURCE,
            SHARED_OFFSET_NAME: SHARED_OFFSET_SOURCE,
            MINIMAL_NAME: MINIMAL_SOURCE,
        },
        {
            SHARED_DISTANCE_NAME: {SHARED_HELPER_NAME: SHARED_HELPER_SOURCE},
            SHARED_OFFSET_NAME: {SHARED_HELPER_NAME: SHARED_HELPER_SOURCE},
        },
    )


def _redefine(dataset: Dataset, name: str) -> DefinitionRecord:
    """Define *name* again with the second content of the helper file."""
    sources = {
        SHARED_DISTANCE_NAME: SHARED_DISTANCE_SOURCE,
        SHARED_OFFSET_NAME: SHARED_OFFSET_SOURCE,
    }
    return define_feature(
        dataset,
        name,
        sources[name],
        {SHARED_HELPER_NAME: SHARED_HELPER_SECOND_SOURCE},
    )


def _helpers(dataset: Dataset, *flags: str) -> tuple[str, str]:
    """The standard output and standard error of ``features helpers``."""
    result = invoke_ok(
        ["features", "helpers", "--manifest", str(dataset.manifest_path), *flags]
    )
    assert not imported_definitions()
    return result.stdout, result.stderr


def _table(stdout: str) -> list[dict[str, str]]:
    header, *lines = stdout.splitlines()
    columns = header.split("\t")
    return [dict(zip(columns, line.split("\t"), strict=True)) for line in lines]


def _current_versions(dataset: Dataset, name: str) -> list[tuple[str, str]]:
    """The stem's date and digest of the version ``current`` of *name* names."""
    path = dataset.get_root("feature_definitions") / name / "current"
    day, digest = path.read_text(encoding="utf-8").strip().split("_")
    return [(day, digest)]


def test_two_features_with_one_copy_are_listed_together(dataset: Dataset) -> None:
    stdout, stderr = _helpers(dataset)

    ((day, distance),) = _current_versions(dataset, SHARED_DISTANCE_NAME)
    ((_, offset),) = _current_versions(dataset, SHARED_OFFSET_NAME)
    assert _table(stdout) == [
        {
            "helper": SHARED_HELPER_NAME,
            "sha256": FIRST[:12],
            "definition": name,
            "digest": digest[:12],
            "defined": day,
            "current": "yes",
        }
        for name, digest in (
            (SHARED_DISTANCE_NAME, distance),
            (SHARED_OFFSET_NAME, offset),
        )
    ]
    assert stderr == ""


def test_two_contents_among_the_current_versions_are_named(dataset: Dataset) -> None:
    _ = _redefine(dataset, SHARED_OFFSET_NAME)

    stdout, stderr = _helpers(dataset)

    assert {row["sha256"] for row in _table(stdout)} == {FIRST[:12], SECOND[:12]}
    contents = sorted([(FIRST, SHARED_DISTANCE_NAME), (SECOND, SHARED_OFFSET_NAME)])
    named = "; ".join(f"{sha256[:12]} in {name}" for sha256, name in contents)
    assert stderr.splitlines() == [
        f"helper '{SHARED_HELPER_NAME}' has different contents among the current "
        f"versions: {named}"
    ]


def test_a_content_that_is_not_current_gives_no_line(dataset: Dataset) -> None:
    _ = _redefine(dataset, SHARED_DISTANCE_NAME)
    _ = _redefine(dataset, SHARED_OFFSET_NAME)

    stdout, stderr = _helpers(dataset)

    rows = _table(stdout)
    assert [(row["sha256"], row["current"]) for row in rows] == sorted(
        [(FIRST[:12], "no")] * 2 + [(SECOND[:12], "yes")] * 2
    )
    assert stderr == ""


def test_a_version_left_before_current_is_listed_as_not_current(
    dataset: Dataset,
) -> None:
    (dataset.get_root("feature_definitions") / SHARED_OFFSET_NAME / "current").unlink()

    stdout, _ = _helpers(dataset)

    assert [(row["definition"], row["current"]) for row in _table(stdout)] == [
        (SHARED_DISTANCE_NAME, "yes"),
        (SHARED_OFFSET_NAME, "no"),
    ]


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(False, id="not-json"),
        pytest.param(True, id="prerequisite-name"),
    ],
)
def test_an_unreadable_sidecar_is_named_and_the_others_are_listed(
    dataset: Dataset, damage: bool
) -> None:
    directory = dataset.get_root("feature_definitions") / SHARED_OFFSET_NAME
    (path,) = directory.glob("*.json")
    text = "not json"
    if damage:
        sidecar = json.loads(path.read_bytes())
        sidecar["prerequisites"] = [{"module": "a.b", "extra": "e", "purpose": "p"}]
        text = json.dumps(sidecar)
    _ = path.write_text(text, encoding="utf-8")

    stdout, stderr = _helpers(dataset)

    assert [row["definition"] for row in _table(stdout)] == [SHARED_DISTANCE_NAME]
    (line,) = stderr.splitlines()
    assert line.startswith(f"{path}: ")
    assert ("'a.b'" if damage else "is corrupt") in line


def test_as_json_the_versions_are_grouped_by_helper_and_content(
    dataset: Dataset,
) -> None:
    ((day, distance),) = _current_versions(dataset, SHARED_DISTANCE_NAME)
    ((_, offset),) = _current_versions(dataset, SHARED_OFFSET_NAME)
    redefined = _redefine(dataset, SHARED_OFFSET_NAME)

    stdout, _ = _helpers(dataset, "--json")

    def version(name: str, digest: str, current: bool) -> dict[str, object]:
        return {
            "definition": name,
            "digest": digest,
            "defined_on": day,
            "current": current,
        }

    expected = {
        FIRST: [
            version(SHARED_DISTANCE_NAME, distance, True),
            version(SHARED_OFFSET_NAME, offset, False),
        ],
        SECOND: [version(SHARED_OFFSET_NAME, redefined.digest, True)],
    }
    assert GROUPS.validate_json(stdout) == [
        {"helper": SHARED_HELPER_NAME, "sha256": sha256, "versions": expected[sha256]}
        for sha256 in sorted(expected)
    ]


def test_a_dataset_without_helpers_lists_nothing(tmp_path: Path) -> None:
    dataset = defined_dataset(tmp_path, {MINIMAL_NAME: MINIMAL_SOURCE})

    stdout, _ = _helpers(dataset, "--json")

    assert GROUPS.validate_json(stdout) == []


def test_the_command_needs_a_manifest() -> None:
    result = CliRunner().invoke(app, ["features", "helpers"])

    assert result.exit_code == 2
