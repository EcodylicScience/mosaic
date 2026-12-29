"""``mosaic features define``: store a feature's source in a dataset."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
from pydantic import BaseModel
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.pipeline.definitions import helper_files
from mosaic.core.pipeline.definitions.store import (
    DEFINITIONS_ROOT,
    DefinitionRecord,
    VersionStem,
)
from mosaic.core.pipeline.error_envelope import ErrorEnvelope
from tests.helpers import (
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    PAIRED_HELPERS,
    PAIRED_SOURCE,
    invoke_json,
    invoke_ok,
    make_dataset,
)


class _Finding(BaseModel):
    check: str
    field: str | None
    message: str


class _InvalidDetail(BaseModel):
    name: str
    findings: list[_Finding]


def _define(tmp_path: Path, manifest: Path, name: str, source: str) -> list[str]:
    path = tmp_path / f"{name}.py"
    _ = path.write_text(source, encoding="utf-8")
    return ["features", "define", name, str(path), "--manifest", str(manifest)]


def _refused(args: list[str]) -> ErrorEnvelope:
    """Run *args*, assert a failure, and return the error on standard output."""
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1, result.output
    return ErrorEnvelope.model_validate_json(result.stdout)


def test_json_prints_a_record_that_validates(tmp_path: Path) -> None:
    manifest = make_dataset(tmp_path / "dataset").manifest_path
    args = _define(tmp_path, manifest, MINIMAL_NAME, MINIMAL_SOURCE)

    payload = invoke_json([*args, "--json"])

    record = DefinitionRecord.model_validate(payload)
    assert record.name == MINIMAL_NAME
    assert not record.reused
    assert len(record.digest) == 64


def test_defining_the_same_source_again_prints_reused(tmp_path: Path) -> None:
    manifest = make_dataset(tmp_path / "dataset").manifest_path
    args = [*_define(tmp_path, manifest, MINIMAL_NAME, MINIMAL_SOURCE), "--json"]

    first = invoke_json(args)
    second = invoke_json(args)

    assert second["reused"] is True
    assert second["digest"] == first["digest"]


def test_the_sentence_names_the_name_the_digest_prefix_and_the_date(
    tmp_path: Path,
) -> None:
    manifest = make_dataset(tmp_path / "dataset").manifest_path
    args = _define(tmp_path, manifest, MINIMAL_NAME, MINIMAL_SOURCE)

    first = invoke_ok(args).stdout
    second = invoke_ok(args).stdout
    record = DefinitionRecord.model_validate(invoke_json([*args, "--json"]))

    for sentence in (first, second):
        assert MINIMAL_NAME in sentence
        assert record.digest[:12] in sentence
        assert record.digest[:13] not in sentence
        assert record.defined_on.isoformat() in sentence
    assert "Reused" not in first
    assert "Reused" in second


def test_a_refused_source_exits_with_its_findings(tmp_path: Path) -> None:
    manifest = make_dataset(tmp_path / "dataset").manifest_path
    args = _define(tmp_path, manifest, MINIMAL_NAME, "raise RuntimeError('boom')\n")

    error = _refused([*args, "--json"])

    assert error.kind == "invalid"
    assert error.reason == "definition_invalid"
    detail = _InvalidDetail.model_validate(error.detail)
    assert detail.name == MINIMAL_NAME
    assert detail.findings
    assert any("boom" in finding.message for finding in detail.findings)


def test_a_refused_source_prints_each_finding_on_standard_error(
    tmp_path: Path,
) -> None:
    manifest = make_dataset(tmp_path / "dataset").manifest_path
    args = _define(tmp_path, manifest, MINIMAL_NAME, "raise RuntimeError('boom')\n")

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 1
    assert MINIMAL_NAME in result.stderr
    assert "boom" in result.stderr


def test_a_built_in_name_is_definition_name_taken(tmp_path: Path) -> None:
    manifest = make_dataset(tmp_path / "dataset").manifest_path
    args = _define(tmp_path, manifest, "speed-angvel", MINIMAL_SOURCE)

    error = _refused([*args, "--json"])

    assert error.kind == "conflict"
    assert error.reason == "definition_name_taken"


def test_a_name_outside_the_grammar_is_definition_name_invalid(
    tmp_path: Path,
) -> None:
    manifest = make_dataset(tmp_path / "dataset").manifest_path
    args = _define(tmp_path, manifest, "Not_Kebab", MINIMAL_SOURCE)

    error = _refused([*args, "--json"])

    assert error.reason == "definition_name_invalid"


def test_a_missing_file_exits_without_defining(tmp_path: Path) -> None:
    manifest = make_dataset(tmp_path / "dataset").manifest_path

    result = CliRunner().invoke(
        app,
        [
            "features",
            "define",
            MINIMAL_NAME,
            str(tmp_path / "absent.py"),
            "--manifest",
            str(manifest),
        ],
    )

    assert result.exit_code == 2
    # Typer's error panel wraps the temporary path at the terminal width, which
    # can break the file name across lines.
    joined = "".join(result.output.replace("\u2502", "").split())
    assert "absent.py" in joined


def _with_helpers(
    tmp_path: Path, manifest: Path, source: str, *helpers: Path
) -> list[str]:
    args = _define(tmp_path, manifest, MINIMAL_NAME, source)
    for helper in helpers:
        args.extend(["--helper", str(helper)])
    return args


def _written(path: Path, text: str) -> Path:
    path.parent.mkdir(exist_ok=True)
    _ = path.write_text(text, encoding="utf-8")
    return path


def test_each_helper_is_stored_under_its_stem(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path / "dataset")
    helpers = [
        _written(tmp_path / "study" / f"{name}.py", text)
        for name, text in PAIRED_HELPERS.items()
    ]
    args = _with_helpers(tmp_path, dataset.manifest_path, PAIRED_SOURCE, *helpers)

    record = DefinitionRecord.model_validate(invoke_json([*args, "--json"]))

    stem = VersionStem(record.defined_on, record.digest).stem
    directory = dataset.get_root(DEFINITIONS_ROOT) / MINIMAL_NAME / stem
    stored = {path.name: path.read_text() for path in directory.iterdir()}
    assert stored == {f"{name}.py": text for name, text in PAIRED_HELPERS.items()}


def _not_python(tmp_path: Path) -> tuple[list[Path], str]:
    return [_written(tmp_path / "first.txt", "A = 1\n")], "does not end in .py"


def _one_stem(tmp_path: Path) -> tuple[list[Path], str]:
    paths = [_written(tmp_path / each / "first.py", "A = 1\n") for each in "ab"]
    return paths, "have one module name"


def _the_file(tmp_path: Path) -> tuple[list[Path], str]:
    return [tmp_path / f"{MINIMAL_NAME}.py"], "is the feature's own file"


def _a_link_to_the_file(tmp_path: Path) -> tuple[list[Path], str]:
    link = tmp_path / "linked.py"
    link.symlink_to(tmp_path / f"{MINIMAL_NAME}.py")
    return [link], "is the feature's own file"


@pytest.mark.parametrize("as_json", [False, True], ids=["text", "json"])
@pytest.mark.parametrize(
    "given", [_not_python, _one_stem, _the_file, _a_link_to_the_file]
)
def test_refused_helper_paths_store_no_version(
    tmp_path: Path,
    given: Callable[[Path], tuple[list[Path], str]],
    as_json: bool,
) -> None:
    dataset = make_dataset(tmp_path / "dataset")
    _ = _define(tmp_path, dataset.manifest_path, MINIMAL_NAME, MINIMAL_SOURCE)
    helpers, sentence = given(tmp_path)
    args = _with_helpers(tmp_path, dataset.manifest_path, MINIMAL_SOURCE, *helpers)

    result = CliRunner().invoke(app, [*args, "--json"] if as_json else args)

    assert result.exit_code == 1, result.output
    assert "  helpers (" in result.stderr
    assert sentence in result.stderr
    if as_json:
        error = ErrorEnvelope.model_validate_json(result.stdout)
        assert error.reason == "definition_invalid"
        detail = _InvalidDetail.model_validate(error.detail)
        assert [finding.check for finding in detail.findings] == ["helpers"]
    assert not (dataset.get_root(DEFINITIONS_ROOT) / MINIMAL_NAME).exists()


def test_a_missing_helper_file_exits_without_defining(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path / "dataset")
    args = _with_helpers(
        tmp_path, dataset.manifest_path, MINIMAL_SOURCE, tmp_path / "absent.py"
    )

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 2
    joined = "".join(result.output.replace("\u2502", "").split())
    assert "--helper" in joined
    assert "absent.py" in joined
    assert not (dataset.get_root(DEFINITIONS_ROOT) / MINIMAL_NAME).exists()


def test_a_helper_that_cannot_be_read_is_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreadable(*_args: object, **_kwargs: object) -> dict[str, bytes]:
        raise PermissionError("no access")

    monkeypatch.setattr(helper_files, "helpers_from_paths", unreadable)
    dataset = make_dataset(tmp_path / "dataset")
    helper = _written(tmp_path / "first.py", "A = 1\n")
    args = _with_helpers(tmp_path, dataset.manifest_path, MINIMAL_SOURCE, helper)

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 2, result.output
    assert "no access" in result.output
    assert "--helper" in result.output
    assert not (dataset.get_root(DEFINITIONS_ROOT) / MINIMAL_NAME).exists()


EXCURSIONS: Final = '''"""Shared base of the nest-excursion features."""

from mosaic.behavior.feature_library.feature_template__per_sequence import (
    MyPerSequenceFeature,
)
from mosaic.core.params import Params


class ExcursionFeature(MyPerSequenceFeature):
    """Reads tracks per entry and leaves `measure` to the subclass."""

    class Params(Params):
        """No parameters."""

    def apply(self, df):
        return self.measure(df[df["speed"] > 0])
'''

OUTBOUND_SPEED: Final = '''from .excursions import ExcursionFeature


class OutboundSpeed(ExcursionFeature):
    """The speed of each animal on its way out."""

    name = "outbound-speed"
    version = "1"

    def measure(self, moving):
        return moving[["frame", "time", "id", "speed"]]
'''


def test_a_feature_and_its_base_define_by_relative_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = make_dataset(tmp_path / "study").manifest_path
    assert manifest == tmp_path / "study" / "dataset.yaml"
    _ = _written(tmp_path / "excursions.py", EXCURSIONS)
    _ = _written(tmp_path / "outbound_speed.py", OUTBOUND_SPEED)
    monkeypatch.chdir(tmp_path)
    command = (
        "features define outbound-speed outbound_speed.py "
        "--helper excursions.py --manifest study/dataset.yaml"
    )

    stdout = invoke_ok(command.split()).stdout

    assert "Defined 'outbound-speed'" in stdout


def test_a_definition_without_helpers_prints_the_same_keys(tmp_path: Path) -> None:
    manifest = make_dataset(tmp_path / "dataset").manifest_path
    args = _define(tmp_path, manifest, MINIMAL_NAME, MINIMAL_SOURCE)

    payload = invoke_json([*args, "--json"])

    keys = {"name", "digest", "defined_on", "reused", "previous_digest"}
    assert set(payload) == keys
