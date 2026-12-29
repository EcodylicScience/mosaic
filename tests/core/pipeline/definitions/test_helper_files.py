"""The checks of a definition's helper files, made without running any file."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.pipeline.definitions.helper_files import (
    helper_findings,
    helpers_from_paths,
)
from mosaic.core.pipeline.definitions.store import DefinitionInvalid
from tests.helpers import CANARY_PREFIX, CANARY_VARIABLE

NAME: Final = "outbound-speed"
BROKEN: Final = "def broken(:\n"


@pytest.fixture(autouse=True)
def no_file_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    canary = tmp_path / "canary"
    monkeypatch.setenv(CANARY_VARIABLE, str(canary))
    yield
    assert not canary.exists()


def _file(body: str) -> bytes:
    return (CANARY_PREFIX + body).encode("utf-8")


def _found(source: bytes, helpers: Mapping[str, bytes]) -> list[tuple[str | None, str]]:
    """The field and message of each finding, all of them ``helpers`` findings."""
    findings = helper_findings(source, helpers)
    assert {finding.check for finding in findings} <= {"helpers"}
    return [(finding.field, finding.message) for finding in findings]


def _only(source: bytes, helpers: Mapping[str, bytes]) -> tuple[str | None, str]:
    found = _found(source, helpers)
    assert len(found) == 1, found
    return found[0]


def test_used_helpers_give_no_finding() -> None:
    source = _file(
        "from .base import Base\n"
        "from . import tools as renamed\n"
        "def late():\n"
        "    from .inside import value\n"
        "    return value\n"
    )
    helpers = {
        "base": _file("from ._shared import Shared\n"),
        "_shared": _file("Shared = object\n"),
        "tools": _file("from . import base, _shared\n"),
        "inside": _file("value = 1\n"),
    }
    assert _found(source, helpers) == []


def test_absolute_imports_without_helpers_give_no_finding() -> None:
    assert _found(_file("import math\nfrom os import path\n"), {}) == []


@pytest.mark.parametrize(
    "name", ["Gait", "1gait", "gait-speed", "__gait", "class", "g" * 65]
)
def test_a_name_outside_the_grammar_is_refused(name: str) -> None:
    found = _found(_file("SOURCE = 1\n"), {name: _file("")})
    refused = [message for _, message in found if "name" in message]
    assert [field for field, _ in found] == [name, name]
    assert len(refused) == 1
    assert repr(name) in refused[0]


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        pytest.param(_file("") + b"\xff\n", "not UTF-8", id="not UTF-8"),
        pytest.param(_file(BROKEN), "SyntaxError", id="syntax"),
        pytest.param(_file("return 1\n"), "SyntaxError", id="compile only"),
        pytest.param(_file("x = 1\x00\n"), "SyntaxError", id="null byte"),
        pytest.param(_file("x = " + "-" * 100_000 + "1\n"), "Error", id="deep unary"),
        pytest.param(_file("x = " + "1+" * 100_000 + "1\n"), "Error", id="deep binary"),
    ],
)
def test_a_helper_that_cannot_be_read_as_python_is_refused(
    data: bytes, reason: str
) -> None:
    field, message = _only(_file("from . import gait\n"), {"gait": data})
    assert field == "gait"
    assert "'gait'" in message
    assert reason in message


def test_warnings_of_the_parse_are_not_shown(
    recwarn: pytest.WarningsRecorder,
) -> None:
    source = _file("from . import gait\nSOURCE = '\\d'\n")
    assert _found(source, {"gait": _file("HELPER = '\\d'\n")}) == []
    assert list(recwarn) == []


def test_the_features_own_file_is_refused_as_its_helper() -> None:
    source = _file("from . import feature\n")
    field, message = _only(source, {"feature": source})
    assert field == "feature"
    assert "'feature'" in message
    assert "own file" in message


@pytest.mark.parametrize(
    "statement",
    [
        "from .gait import speed\n",
        "from . import gait\n",
        "def late():\n    from .gait import speed\n",
        "class Late:\n    def late(self):\n        from . import gait\n",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from . import gait\n",
        "from .gait import *\n",
    ],
)
def test_an_import_of_an_absent_helper_is_refused_by_name(statement: str) -> None:
    field, message = _only(_file(statement), {})
    assert field == "gait"
    assert "'gait'" in message
    assert "the source" in message


def test_each_absent_helper_of_one_import_is_refused() -> None:
    found = _found(_file("from . import a, b\n"), {})
    assert [field for field, _ in found] == ["a", "b"]


def test_an_absent_helper_of_a_helper_names_both() -> None:
    field, message = _only(
        _file("from . import base\n"), {"base": _file("from . import gait\n")}
    )
    assert field == "gait"
    assert "the helper 'base'" in message


@pytest.mark.parametrize(
    ("statement", "text"),
    [
        ("from . import *\n", "from . import *"),
        ("from .. import gait\n", "from .. import gait"),
        ("from ..gait import speed\n", "from ..gait import speed"),
        ("from ...gait import speed\n", "from ...gait import speed"),
        ("from .a.b import speed\n", "from .a.b import speed"),
    ],
)
def test_a_relative_import_of_another_form_is_refused(
    statement: str, text: str
) -> None:
    field, message = _only(_file(statement), {})
    assert field is None
    assert text in message

    helper_field, helper_message = _only(
        _file("from . import base\n"), {"base": _file(statement)}
    )
    assert helper_field == "base"
    assert text in helper_message


@pytest.mark.parametrize(
    "helpers",
    [
        pytest.param({"gait": ""}, id="not imported"),
        pytest.param({"gait": "from . import gait\n"}, id="itself"),
        pytest.param(
            {"gait": "from . import pace\n", "pace": "from . import gait\n"},
            id="each other",
        ),
    ],
)
def test_a_helper_that_the_source_does_not_reach_is_unused(
    helpers: Mapping[str, str],
) -> None:
    files = {name: _file(body) for name, body in helpers.items()}
    found = _found(_file("SOURCE = 1\n"), files)
    assert [field for field, _ in found] == sorted(helpers)
    for name, message in found:
        assert repr(name) in message
        assert "unused" in message


def test_an_absolute_import_of_a_helper_does_not_use_it() -> None:
    field, message = _only(_file("from gait import speed\n"), {"gait": _file("")})

    assert field == "gait"
    assert "no relative import, such as 'from .gait import ...'" in message


def test_every_fault_is_a_finding() -> None:
    source = _file("from . import gait, absent\nfrom .. import above\n")
    helpers = {
        "gait": _file("from .a.b import c\n"),
        "Unused": _file(""),
    }
    assert [field for field, _ in _found(source, helpers)] == [
        "absent",
        None,
        "Unused",
        "gait",
        "Unused",
    ]


def test_a_source_that_does_not_parse_gives_no_finding() -> None:
    assert _found(_file(BROKEN), {"gait": _file("")}) == []


def test_a_helper_that_does_not_parse_skips_the_unused_check() -> None:
    source = _file("from . import base\n")
    helpers = {
        "base": _file("from . import gait\n" + BROKEN),
        "gait": _file(""),
    }
    field, _ = _only(source, helpers)
    assert field == "base"


def test_a_source_that_does_not_parse_leaves_the_other_checks() -> None:
    field, _ = _only(_file(BROKEN), {"gait": _file("from . import absent\n")})
    assert field == "absent"


def _write(directory: Path, name: str, body: str) -> Path:
    directory.mkdir(exist_ok=True)
    path = directory / name
    _ = path.write_bytes(_file(body))
    return path


def test_helpers_are_read_by_stem(tmp_path: Path) -> None:
    gait = _write(tmp_path, "gait.py", "A = 1\n")
    pace = _write(tmp_path, "pace.py", BROKEN)
    assert helpers_from_paths(NAME, [gait, pace]) == {
        "gait": gait.read_bytes(),
        "pace": pace.read_bytes(),
    }


def test_refused_helper_paths_are_every_finding(tmp_path: Path) -> None:
    paths = [
        _write(tmp_path / "one", "gait.py", ""),
        _write(tmp_path / "two", "gait.py", ""),
        _write(tmp_path, "pace.txt", ""),
    ]
    with pytest.raises(DefinitionInvalid) as caught:
        _ = helpers_from_paths(NAME, paths)

    assert caught.value.name == NAME
    found = [(f.check, f.field) for f in caught.value.findings]
    assert found == [("helpers", "gait"), ("helpers", "pace")]
    first, second = (f.message for f in caught.value.findings)
    assert str(paths[0]) in first
    assert str(paths[1]) in first
    assert str(paths[2]) in second
