"""The name grammar, the slug grammar, the version listing and the error codes of definitions."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping
from datetime import date, datetime, tzinfo
from pathlib import Path
from typing import Final, get_args

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import _utils
from mosaic.core.pipeline.definitions import store
from mosaic.core.pipeline.definitions.declare import declare_source
from mosaic.core.pipeline.definitions.sidecar import (
    DefinitionSidecar,
    HelperRecord,
    read_sidecar,
    sidecar_format_version,
    sidecar_json,
)
from mosaic.core.pipeline.definitions.store import (
    DEFINITIONS_ROOT,
    DIGEST_PREFIX_MIN,
    NAME_MAX_LENGTH,
    NAME_PATTERN,
    SLUG_PATTERN,
    DefinitionCheck,
    DefinitionCorrupt,
    DefinitionDigestAmbiguous,
    DefinitionFinding,
    DefinitionInvalid,
    DefinitionMismatch,
    DefinitionModelMissing,
    DefinitionModelRefused,
    DefinitionNameInvalid,
    DefinitionNameTaken,
    DefinitionNotFound,
    DefinitionNotLoaded,
    DefinitionRecord,
    DefinitionReferenceMissing,
    DefinitionToolkitModelMissing,
    FeatureDefinitionsNotAllowed,
    VersionStem,
    check_definition_name,
    definition_digest,
    definition_helpers,
    definition_module_name,
    is_helper_name,
    is_under_definitions_root,
    list_definition_names,
    list_versions,
    parse_definition_slug,
    read_current,
    resolve_digest,
    write_definition,
)
from mosaic.core.pipeline.error_envelope import error_envelope
from mosaic.core.pipeline.error_kind import ClassifiedError
from tests.helpers import (
    LABELED_SOURCE,
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    MULTI_LABEL_SOURCE,
    TABLED_NAME,
    TABLED_SOURCE,
    make_dataset,
)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _write_version(
    directory: Path, day: str, digest: str, *, py: bool = True, js: bool = True
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    if py:
        (directory / f"{day}_{digest}.py").write_text("")
    if js:
        (directory / f"{day}_{digest}.json").write_text("{}")


@pytest.mark.parametrize("name", ["speed-x", "a1", "a" * 64, "a-b-c", "x2-3"])
def test_the_name_grammar_accepts(name: str) -> None:
    check_definition_name(name)


@pytest.mark.parametrize(
    "name",
    [
        "Speed",
        "a_b",
        "a.b",
        "a:b",
        "a@b",
        "-a",
        "a-",
        "a--b",
        "a" * 65,
        "",
        "1a",
        "a b",
    ],
)
def test_the_name_grammar_refuses(name: str) -> None:
    with pytest.raises(DefinitionNameInvalid) as caught:
        check_definition_name(name)
    detail = caught.value.error_detail()
    assert detail is not None
    assert detail["name"] == name
    assert "pattern" in detail


def test_the_root_names_the_directory() -> None:
    assert DEFINITIONS_ROOT == "feature_definitions"


def test_a_slug_without_a_digest_parses_to_the_name() -> None:
    assert parse_definition_slug("def:x") == ("x", None)


def test_a_slug_keeps_a_short_and_a_full_digest() -> None:
    short, full = "a" * 12, "0123456789abcdef" * 4
    assert parse_definition_slug(f"def:x@{short}") == ("x", short)
    assert parse_definition_slug(f"def:speed-x@{full}") == ("speed-x", full)


@pytest.mark.parametrize(
    "slug",
    [
        "def:",
        "def:x@" + "a" * 11,
        "def:x@" + "A" * 12,
        "def:x@" + "a" * 65,
        "def:x@",
        "def:X",
        "def:x@@" + "a" * 12,
        "speed",
        "def.x",
    ],
)
def test_a_malformed_slug_is_refused(slug: str) -> None:
    assert DIGEST_PREFIX_MIN == 12
    with pytest.raises(DefinitionNameInvalid):
        parse_definition_slug(slug)


def test_the_slug_pattern_states_the_name_grammar_and_the_digest_range() -> None:
    assert NAME_PATTERN in SLUG_PATTERN
    assert f"at most {NAME_MAX_LENGTH} characters" in SLUG_PATTERN
    assert f"{DIGEST_PREFIX_MIN} to 64" in SLUG_PATTERN
    with pytest.raises(DefinitionNameInvalid) as caught:
        parse_definition_slug("def:Bad")
    assert NAME_PATTERN in str(caught.value)
    assert f"at most {NAME_MAX_LENGTH} characters" in str(caught.value)


def test_the_finding_checks_are_the_declared_set() -> None:
    assert get_args(DefinitionCheck.__value__) == (
        "class",
        "attribute",
        "flag_in_init",
        "temporal_reach",
        "inputs",
        "params_base",
        "params_default",
        "params_type",
        "params_metadata",
        "params_alias",
        "params_config",
        "params_validator",
        "params_serializer",
        "params_post_init",
        "params_reference",
        "model_marker",
        "model_rebuild",
        "construction",
        "source",
        "registry",
        "helpers",
    )


def test_the_module_name_ends_in_the_full_digest_and_swaps_hyphens() -> None:
    digest = _digest("source")
    assert definition_module_name("a-b", digest) == f"mosaic_definitions.a_b__{digest}"


def test_the_module_name_refuses_the_underscore_spelling_of_a_hyphenated_name() -> None:
    digest = _digest("source")
    with pytest.raises(DefinitionNameInvalid):
        definition_module_name("a_b", digest)


def test_a_version_stem_names_its_date_and_digest() -> None:
    digest = _digest("a")
    stem = VersionStem(date(2026, 11, 13), digest)
    assert stem.stem == f"2026-11-13_{digest}"
    assert VersionStem.parse(stem.stem) == stem
    assert VersionStem.parse("2026-11-13_short") is None
    assert VersionStem.parse(f"2026-13-45_{digest}") is None
    assert VersionStem.parse(f"2026-11-13_{digest.upper()}") is None


def test_list_versions_sorts_by_stem_and_skips_the_remains(tmp_path: Path) -> None:
    directory = tmp_path / "x"
    first, second, third = _digest("1"), _digest("2"), _digest("3")
    _write_version(directory, "2026-11-12", second)
    _write_version(directory, "2026-11-10", third)
    _write_version(directory, "2026-11-10", first)
    _write_version(directory, "2026-11-01", _digest("lone-py"), js=False)
    _write_version(directory, "2026-11-01", _digest("lone-json"), py=False)
    (directory / f".2026-11-12_{second}-abc.tmp").write_text("")
    (directory / "current.lock").write_text("")
    (directory / "current").write_text(f"2026-11-12_{second}\n")
    (directory / "notes.txt").write_text("")
    (directory / f"2026-11-12_{second}.py.bak").write_text("")
    expected = sorted(
        [
            VersionStem(date(2026, 11, 12), second),
            VersionStem(date(2026, 11, 10), third),
            VersionStem(date(2026, 11, 10), first),
        ],
        key=lambda stem: stem.stem,
    )
    assert list_versions(directory) == expected
    assert [v.stem for v in list_versions(directory)] == sorted(
        v.stem for v in expected
    )


def test_list_versions_of_an_absent_directory_is_empty(tmp_path: Path) -> None:
    assert list_versions(tmp_path / "absent") == []


def test_read_current_of_an_absent_file_is_none(tmp_path: Path) -> None:
    assert read_current(tmp_path / "x") is None
    (tmp_path / "x").mkdir()
    assert read_current(tmp_path / "x") is None


def test_read_current_of_an_empty_file_is_none(tmp_path: Path) -> None:
    (tmp_path / "current").write_text("")
    assert read_current(tmp_path) is None
    (tmp_path / "current").write_text("\n")
    assert read_current(tmp_path) is None


def test_read_current_reads_the_stem(tmp_path: Path) -> None:
    digest = _digest("a")
    (tmp_path / "current").write_text(f"2026-11-13_{digest}\n")
    assert read_current(tmp_path) == VersionStem(date(2026, 11, 13), digest)


def test_read_current_of_text_that_is_no_stem_is_corrupt(tmp_path: Path) -> None:
    directory = tmp_path / "x"
    directory.mkdir()
    (directory / "current").write_text("garbage\n")
    with pytest.raises(DefinitionCorrupt) as caught:
        read_current(directory)
    detail = caught.value.error_detail()
    assert detail is not None
    assert detail["name"] == "x"
    assert detail["path"] == str(directory / "current")


def test_list_definition_names_lists_names_whose_current_names_a_complete_pair(
    tmp_path: Path,
) -> None:
    digest = _digest("a")
    stem = f"2026-11-13_{digest}"
    _write_version(tmp_path / "b-def", "2026-11-13", digest)
    (tmp_path / "b-def" / "current").write_text(f"{stem}\n")
    _write_version(tmp_path / "a-def", "2026-11-13", digest)
    (tmp_path / "a-def" / "current").write_text(f"{stem}\n")
    _write_version(tmp_path / "no-current", "2026-11-13", digest)
    _write_version(tmp_path / "empty-current", "2026-11-13", digest)
    (tmp_path / "empty-current" / "current").write_text("")
    _write_version(tmp_path / "half", "2026-11-13", digest, js=False)
    (tmp_path / "half" / "current").write_text(f"{stem}\n")
    _write_version(tmp_path / "Bad_Name", "2026-11-13", digest)
    (tmp_path / "Bad_Name" / "current").write_text(f"{stem}\n")
    (tmp_path / "stray.txt").write_text("")
    assert list_definition_names(tmp_path) == ["a-def", "b-def"]


def test_list_definition_names_skips_a_name_whose_current_is_no_stem(
    tmp_path: Path,
) -> None:
    digest = _digest("a")
    _write_version(tmp_path / "good", "2026-11-13", digest)
    (tmp_path / "good" / "current").write_text(f"2026-11-13_{digest}\n")
    _write_version(tmp_path / "bad", "2026-11-13", digest)
    (tmp_path / "bad" / "current").write_text("garbage\n")
    assert list_definition_names(tmp_path) == ["good"]


def test_read_current_of_bytes_that_are_not_utf8_is_corrupt(tmp_path: Path) -> None:
    directory = tmp_path / "speed"
    directory.mkdir()
    _ = (directory / "current").write_bytes(b"\xff\xfe")

    with pytest.raises(DefinitionCorrupt) as caught:
        _ = read_current(directory)

    assert caught.value.path == directory / "current"


def test_list_definition_names_skips_a_name_whose_current_is_not_utf8(
    tmp_path: Path,
) -> None:
    for name in ("whole", "damaged"):
        _write_version(tmp_path / name, "2026-01-02", _digest(name))
        _ = (tmp_path / name / "current").write_text(
            f"2026-01-02_{_digest(name)}\n", encoding="utf-8"
        )
    _ = (tmp_path / "damaged" / "current").write_bytes(b"\xff\xfe")

    assert list_definition_names(tmp_path) == ["whole"]


def test_list_definition_names_of_an_absent_root_is_empty(tmp_path: Path) -> None:
    assert list_definition_names(tmp_path / "absent") == []


def test_a_full_digest_resolves_to_itself(tmp_path: Path) -> None:
    directory = tmp_path / "x"
    digest = _digest("a")
    _write_version(directory, "2026-11-13", digest)
    assert resolve_digest(directory, digest) == digest


def test_a_unique_prefix_resolves_to_the_full_digest(tmp_path: Path) -> None:
    directory = tmp_path / "x"
    first, second = _digest("a"), _digest("b")
    assert first[:12] != second[:12]
    _write_version(directory, "2026-11-13", first)
    _write_version(directory, "2026-11-13", second)
    assert resolve_digest(directory, first[:12]) == first
    assert resolve_digest(directory, first[:40]) == first


def test_an_unknown_digest_is_not_found(tmp_path: Path) -> None:
    directory = tmp_path / "x"
    _write_version(directory, "2026-11-13", _digest("a"))
    for given in (_digest("zzz"), "f" * 12):
        with pytest.raises(DefinitionNotFound) as caught:
            resolve_digest(directory, given)
        detail = caught.value.error_detail()
        assert detail is not None
        assert detail["slug"] == f"def:x@{given}"


def test_a_digest_of_an_incomplete_version_is_not_found(tmp_path: Path) -> None:
    directory = tmp_path / "x"
    digest = _digest("a")
    _write_version(directory, "2026-11-13", digest, js=False)
    with pytest.raises(DefinitionNotFound):
        resolve_digest(directory, digest)


def test_two_versions_sharing_a_prefix_are_ambiguous_and_both_are_named(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "x"
    first = "ab" * 6 + "0" * 52
    second = "ab" * 6 + "1" * 52
    _write_version(directory, "2026-11-12", first)
    _write_version(directory, "2026-11-13", second)
    with pytest.raises(DefinitionDigestAmbiguous) as caught:
        resolve_digest(directory, "ab" * 6)
    detail = caught.value.error_detail()
    assert detail is not None
    assert detail["slug"] == "def:x@" + "ab" * 6
    assert detail["matches"] == [first, second]
    assert first in str(caught.value) and second in str(caught.value)
    assert resolve_digest(directory, "ab" * 6 + "0") == first


def test_a_prefix_shorter_than_the_minimum_is_refused(tmp_path: Path) -> None:
    directory = tmp_path / "x"
    digest = _digest("a")
    _write_version(directory, "2026-11-13", digest)
    with pytest.raises(DefinitionNameInvalid):
        resolve_digest(directory, digest[:11])


def test_a_record_holds_the_facts_of_a_define() -> None:
    record = DefinitionRecord(
        name="x", digest=_digest("a"), defined_on=date(2026, 11, 13), reused=False
    )
    assert record.previous_digest is None
    assert record.model_dump(mode="json")["defined_on"] == "2026-11-13"
    with pytest.raises(ValueError):
        DefinitionRecord.model_validate({**record.model_dump(), "extra": 1})


FINDING = DefinitionFinding(check="class", field=None, message="no class named 'x'")
DIGEST = _digest("a")


@pytest.mark.parametrize(
    ("error", "kind", "code", "detail"),
    [
        (
            DefinitionNameInvalid("A", pattern="p"),
            "invalid",
            "definition_name_invalid",
            {"name": "A", "pattern": "p"},
        ),
        (DefinitionNameTaken("x"), "conflict", "definition_name_taken", {"name": "x"}),
        (
            DefinitionInvalid("x", [FINDING]),
            "invalid",
            "definition_invalid",
            {
                "name": "x",
                "findings": [
                    {"check": "class", "field": None, "message": "no class named 'x'"}
                ],
            },
        ),
        (
            DefinitionCorrupt("x", DIGEST, Path("/a/b.py")),
            "conflict",
            "definition_corrupt",
            {"name": "x", "digest": DIGEST, "path": "/a/b.py"},
        ),
        (
            DefinitionNotFound("def:x"),
            "not_found",
            "definition_not_found",
            {"slug": "def:x"},
        ),
        (
            DefinitionDigestAmbiguous("def:x@ab", ["1", "2"]),
            "conflict",
            "definition_digest_ambiguous",
            {"slug": "def:x@ab", "matches": ["1", "2"]},
        ),
        (
            DefinitionMismatch("x", DIGEST, ["version", "flags"]),
            "conflict",
            "definition_mismatch",
            {"name": "x", "digest": DIGEST, "fields": ["version", "flags"]},
        ),
        (
            DefinitionToolkitModelMissing("x", "mosaic.a.B"),
            "unavailable",
            "definition_toolkit_model_missing",
            {"name": "x", "ref": "mosaic.a.B"},
        ),
        (
            DefinitionNotLoaded("x", "apply"),
            "invalid",
            "definition_not_loaded",
            {"name": "x", "method": "apply"},
        ),
        (
            DefinitionModelMissing(
                "x",
                "def.x__from__tracks",
                None,
                "unpinned",
                "m",
                candidates=("r1", "r2"),
            ),
            "not_found",
            "definition_model_missing",
            {
                "name": "x",
                "feature": "def.x__from__tracks",
                "run_id": None,
                "reason": "unpinned",
                "candidates": ["r1", "r2"],
            },
        ),
        (
            DefinitionModelMissing("x", "def.x__from__tracks", None, "unpinned", "m"),
            "not_found",
            "definition_model_missing",
            {
                "name": "x",
                "feature": "def.x__from__tracks",
                "run_id": None,
                "reason": "unpinned",
                "candidates": [],
            },
        ),
        (
            DefinitionReferenceMissing(
                "x",
                "bouts",
                "def.b__from__tracks",
                None,
                "unpinned",
                "m",
                candidates=("r1", "r2"),
            ),
            "not_found",
            "definition_reference_missing",
            {
                "name": "x",
                "field": "bouts",
                "feature": "def.b__from__tracks",
                "run_id": None,
                "reason": "unpinned",
                "candidates": ["r1", "r2"],
            },
        ),
        (
            DefinitionReferenceMissing(
                "x", "bouts", "def.b__from__tracks", "r1", "no_output", "m"
            ),
            "not_found",
            "definition_reference_missing",
            {
                "name": "x",
                "field": "bouts",
                "feature": "def.b__from__tracks",
                "run_id": "r1",
                "reason": "no_output",
            },
        ),
        (
            DefinitionModelMissing("x", "def.x__from__tracks", "r1", "missing", "m"),
            "not_found",
            "definition_model_missing",
            {
                "name": "x",
                "feature": "def.x__from__tracks",
                "run_id": "r1",
                "reason": "missing",
            },
        ),
        (
            DefinitionModelMissing("x", "def.x__from__tracks", "r1", "unfitted", "m"),
            "not_found",
            "definition_model_missing",
            {
                "name": "x",
                "feature": "def.x__from__tracks",
                "run_id": "r1",
                "reason": "unfitted",
            },
        ),
        (
            DefinitionModelRefused("x", "f", "r1", "other_feature", "m"),
            "invalid",
            "definition_model_refused",
            {"name": "x", "feature": "f", "run_id": "r1", "reason": "other_feature"},
        ),
        (
            DefinitionModelRefused("x", "f", "r1", "is_apply", "m"),
            "invalid",
            "definition_model_refused",
            {"name": "x", "feature": "f", "run_id": "r1", "reason": "is_apply"},
        ),
        (
            DefinitionModelRefused("x", "f", "r1", "other_version", "m"),
            "invalid",
            "definition_model_refused",
            {"name": "x", "feature": "f", "run_id": "r1", "reason": "other_version"},
        ),
        (
            DefinitionModelRefused("x", "f", "r1", "not_loaded", "m"),
            "invalid",
            "definition_model_refused",
            {"name": "x", "feature": "f", "run_id": "r1", "reason": "not_loaded"},
        ),
        (
            FeatureDefinitionsNotAllowed("def:x"),
            "unavailable",
            "feature_definitions_not_allowed",
            {"slug": "def:x"},
        ),
    ],
)
def test_each_error_declares_its_kind_code_and_detail(
    error: ClassifiedError, kind: str, code: str, detail: dict[str, object]
) -> None:
    envelope = error_envelope(error)
    assert (envelope.kind, envelope.reason, envelope.detail) == (kind, code, detail)
    assert str(error)


def test_the_definitions_root_test_is_component_wise_not_a_prefix() -> None:
    assert is_under_definitions_root(("ds", DEFINITIONS_ROOT, "speed", "x.json"))
    assert not is_under_definitions_root(("ds", f"{DEFINITIONS_ROOT}_backup", "x"))
    assert not is_under_definitions_root(("ds", "tracks_raw", "x.json"))


RECORDED_DATE: Final = date(2026, 1, 2)
WITHOUT_HELPERS: Final = [
    pytest.param(
        MINIMAL_NAME,
        MINIMAL_SOURCE,
        1,
        "5a516c1e1fa82b24afc7c0a94023ae2d3f3c412bf0eef295ad16ea23cff8eac5",
        "8b2adb1629762fa491027a6b6376b65f6d9a95a59f55af95cc217289da9bfed4",
        id="format 1",
    ),
    pytest.param(
        TABLED_NAME,
        TABLED_SOURCE,
        2,
        "c503e2333adeda0b3af3440a8257931075d0b61560d7ef7333e809677ba5f318",
        "1d4575fe3c45a7b97ffe13df3550736329efb5f73bfdc0401aa5fd1769d1885f",
        id="format 2",
    ),
    pytest.param(
        MINIMAL_NAME,
        MULTI_LABEL_SOURCE,
        3,
        "773db9bf9fe7bc8c46b494adbcb9e9b8a921e6c1f2abc3d2c8e7264f88708710",
        "e09d7be16d1fe4307d2f344d5556bad2fce2bf2cb507143c7ae88a914237772d",
        id="format 3",
    ),
    pytest.param(
        MINIMAL_NAME,
        LABELED_SOURCE,
        4,
        "c106c4d2e5ac491de740248be4dff5304a9d162b6f351203867973388b8ab768",
        "d412d73ece0c86e9a5897754c051dd9bdd7fa0f9b39c2e7fc8015c24919bb3cd",
        id="format 4",
    ),
]
"""A source of each sidecar format, the digest of its bytes and that of its sidecar."""


@pytest.mark.parametrize(
    ("name", "source", "format_version", "digest", "sidecar_digest"), WITHOUT_HELPERS
)
def test_a_definition_without_helpers_keeps_its_bytes_and_file_names(
    tmp_path: Path,
    name: str,
    source: str,
    format_version: int,
    digest: str,
    sidecar_digest: str,
) -> None:
    data = source.encode("utf-8")
    sidecar = declare_source(data, name).model_copy(
        update={"mosaic_version": "0.0.0", "defined_on": RECORDED_DATE}
    )
    assert (sidecar.format_version, sidecar.digest) == (format_version, digest)
    assert hashlib.sha256(sidecar_json(sidecar)).hexdigest() == sidecar_digest
    directory = tmp_path / name
    directory.mkdir()
    stem = f"2026-01-02_{digest}"
    _ = (directory / f"{stem}.py").write_bytes(data)

    _ = write_definition(tmp_path, name, data, sidecar)

    assert sorted(path.name for path in directory.iterdir()) == [
        f"{stem}.json",
        f"{stem}.py",
        "current",
        "current.lock",
    ]
    assert (directory / f"{stem}.json").read_bytes() == sidecar_json(sidecar)


@pytest.mark.parametrize(
    ("name", "source", "format_version", "digest", "sidecar_digest"), WITHOUT_HELPERS
)
def test_a_stored_sidecar_without_helpers_is_rewritten_byte_for_byte(
    tmp_path: Path,
    name: str,
    source: str,
    format_version: int,
    digest: str,
    sidecar_digest: str,
) -> None:
    data = source.encode("utf-8")
    first = write_definition(tmp_path, name, data, declare_source(data, name))
    stem = VersionStem(first.defined_on, digest).stem
    path = tmp_path / name / f"{stem}.json"
    written = path.read_bytes()

    sidecar = read_sidecar(path)
    again = write_definition(tmp_path, name, data, sidecar, {})

    assert sidecar.format_version == format_version
    assert sidecar_json(sidecar) == written
    assert path.read_bytes() == written
    assert again.reused
    assert all(entry.is_file() for entry in (tmp_path / name).iterdir())


HELPED_SOURCE: Final = b"from .b import x\n"
HELPERS: Final = {"b": b"from .a import x\n", "a": b"x = 1\n"}


def test_the_digest_of_a_source_alone_is_its_sha256() -> None:
    expected = hashlib.sha256(HELPED_SOURCE).hexdigest()
    assert definition_digest(HELPED_SOURCE) == expected
    assert definition_digest(HELPED_SOURCE, {}) == expected


def test_the_digest_of_a_fixed_set_is_fixed() -> None:
    expected = "60e178da3375d4ae1788748826251c0a37040ead807bf8243f342bede93a8baf"
    assert definition_digest(HELPED_SOURCE, HELPERS) == expected
    reordered = {name: HELPERS[name] for name in ("a", "b")}
    assert definition_digest(HELPED_SOURCE, reordered) == expected


@pytest.mark.parametrize(
    "helpers",
    [
        pytest.param({"c": HELPERS["b"], "a": HELPERS["a"]}, id="renamed"),
        pytest.param({**HELPERS, "a": b"x = 2\n"}, id="edited"),
        pytest.param({**HELPERS, "c": b""}, id="added"),
        pytest.param({"b": HELPERS["b"]}, id="removed"),
    ],
)
def test_a_change_of_the_helpers_moves_the_digest(helpers: dict[str, bytes]) -> None:
    assert definition_digest(HELPED_SOURCE, helpers) != definition_digest(
        HELPED_SOURCE, HELPERS
    )


@pytest.mark.parametrize("name", ["a", "_a", "gait_2", "match", "a" * 64])
def test_a_helper_name_is_a_module_name(name: str) -> None:
    assert is_helper_name(name)


@pytest.mark.parametrize(
    "name", ["", "_", "__init__", "2a", "X", "a-b", "a.b", "../x", "class", "a" * 65]
)
def test_a_name_no_helper_can_have(name: str) -> None:
    assert not is_helper_name(name)


HELPED_NAME: Final = MINIMAL_NAME
FIRST_DAY: Final = date(2026, 1, 2)
LATER_DAY: Final = date(2026, 3, 4)


def _helped_sidecar(source: bytes, helpers: Mapping[str, bytes]) -> DefinitionSidecar:
    """The sidecar of ``MINIMAL_SOURCE``, describing *source* and *helpers*."""
    declared = declare_source(MINIMAL_SOURCE.encode("utf-8"), HELPED_NAME)
    if not helpers:
        return declared.model_copy(update={"digest": definition_digest(source)})
    records = tuple(
        HelperRecord(name=name, sha256=hashlib.sha256(helpers[name]).hexdigest())
        for name in sorted(helpers)
    )
    return declared.model_copy(
        update={
            "digest": definition_digest(source, helpers),
            "helpers": records,
            "format_version": sidecar_format_version(
                declared.flags, declared.attributes, declared.params, records
            ),
        }
    )


def _store(
    root: Path, helpers: Mapping[str, bytes], source: bytes = HELPED_SOURCE
) -> DefinitionRecord:
    return write_definition(
        root, HELPED_NAME, source, _helped_sidecar(source, helpers), helpers
    )


def _files(directory: Path) -> dict[str, bytes]:
    """Every file under *directory* but the lock, by its relative path."""
    return {
        path.relative_to(directory).as_posix(): path.read_bytes()
        for path in sorted(directory.rglob("*"))
        if path.is_file() and path.name != "current.lock"
    }


def _set_clock(monkeypatch: pytest.MonkeyPatch, day: date) -> None:
    class Clock(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> Clock:
            return cls(day.year, day.month, day.day, 12, tzinfo=tz)

    monkeypatch.setattr(store, "datetime", Clock)


def test_a_version_with_helpers_holds_each_file_under_its_stem(tmp_path: Path) -> None:
    record = _store(tmp_path, HELPERS)

    directory = tmp_path / HELPED_NAME
    stem = VersionStem(record.defined_on, definition_digest(HELPED_SOURCE, HELPERS))
    assert sorted(_files(directory)) == sorted(
        [
            f"{stem.stem}.py",
            f"{stem.stem}/a.py",
            f"{stem.stem}/b.py",
            f"{stem.stem}.json",
            "current",
        ]
    )
    assert (directory / stem.stem / "a.py").read_bytes() == HELPERS["a"]
    assert list_versions(directory) == [stem]
    assert read_sidecar(directory / f"{stem.stem}.json").format_version == 5


def test_a_sidecar_of_other_files_is_not_written(tmp_path: Path) -> None:
    sidecar = _helped_sidecar(HELPED_SOURCE, HELPERS)
    refused: list[dict[str, bytes] | None] = [None, {"a": HELPERS["a"]}]
    for helpers in refused:
        with pytest.raises(ValueError, match="digest"):
            _ = write_definition(tmp_path, HELPED_NAME, HELPED_SOURCE, sidecar, helpers)
    unrecorded = sidecar.model_copy(update={"helpers": sidecar.helpers[:1]})
    with pytest.raises(ValueError, match="helper files"):
        _ = write_definition(tmp_path, HELPED_NAME, HELPED_SOURCE, unrecorded, HELPERS)
    assert not (tmp_path / HELPED_NAME).exists()


def _failing_write(monkeypatch: pytest.MonkeyPatch, call: int) -> Callable[[], int]:
    """Make ``atomic_write`` raise at its *call*-th call, and count the calls."""
    real = _utils.atomic_write
    calls: list[Path] = []

    def write(final_path: Path, write_fn: Callable[[Path], object]) -> None:
        calls.append(final_path)
        if len(calls) == call:
            raise OSError("interrupted")
        real(final_path, write_fn)

    monkeypatch.setattr(_utils, "atomic_write", write)
    return lambda: len(calls)


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(1, id="source"),
        pytest.param(2, id="first helper"),
        pytest.param(3, id="second helper"),
        pytest.param(4, id="sidecar"),
        pytest.param(5, id="current"),
    ],
)
def test_an_interrupted_write_is_completed_by_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: int
) -> None:
    directory = tmp_path / HELPED_NAME
    previous = _store(tmp_path, {}, source=b"previous = 1\n")
    digest = definition_digest(HELPED_SOURCE, HELPERS)
    sidecar = _helped_sidecar(HELPED_SOURCE, HELPERS)
    _set_clock(monkeypatch, FIRST_DAY)
    with monkeypatch.context() as patch:
        calls = _failing_write(patch, call)
        with pytest.raises(OSError, match="interrupted"):
            _ = write_definition(tmp_path, HELPED_NAME, HELPED_SOURCE, sidecar, HELPERS)
        assert calls() == call

    current = read_current(directory)
    assert current is not None and current.digest == previous.digest
    listed = [version.digest for version in list_versions(directory)]
    if call <= 4:
        assert digest not in listed
        with pytest.raises(DefinitionNotFound):
            _ = resolve_digest(directory, digest)
    else:
        assert digest in listed
        assert resolve_digest(directory, digest) == digest

    _set_clock(monkeypatch, LATER_DAY)
    record = write_definition(tmp_path, HELPED_NAME, HELPED_SOURCE, sidecar, HELPERS)

    day = LATER_DAY if call == 1 else FIRST_DAY
    stem = VersionStem(day, digest)
    assert (record.defined_on, record.reused) == (day, call == 5)
    assert read_current(directory) == stem
    assert stem in list_versions(directory)
    assert (directory / stem.stem / "a.py").read_bytes() == HELPERS["a"]
    assert (directory / stem.stem / "b.py").read_bytes() == HELPERS["b"]
    assert read_sidecar(directory / f"{stem.stem}.json").defined_on == day


def test_a_deleted_helper_is_restored_by_the_same_files(tmp_path: Path) -> None:
    first = _store(tmp_path, HELPERS)
    directory = tmp_path / HELPED_NAME
    before = _files(directory)
    stem = VersionStem(first.defined_on, first.digest).stem
    (directory / stem / "a.py").unlink()

    again = _store(tmp_path, HELPERS)

    assert again.reused
    assert _files(directory) == before


@pytest.mark.parametrize(
    ("edited", "reason"),
    [
        pytest.param(
            ".py",
            "and its helper files do not give the digest in its name",
            id="source",
        ),
        pytest.param(
            "/b.py",
            "holds bytes whose SHA-256 is not the one that the version's digest covers",
            id="helper",
        ),
    ],
)
def test_an_edited_file_of_a_version_with_helpers_is_refused_before_any_write(
    tmp_path: Path, edited: str, reason: str
) -> None:
    first = _store(tmp_path, HELPERS)
    directory = tmp_path / HELPED_NAME
    stem = VersionStem(first.defined_on, first.digest).stem
    path = directory / f"{stem}{edited}"
    _ = path.write_bytes(b"x = 9\n")
    (directory / stem / "a.py").unlink()
    before = _files(directory)

    with pytest.raises(DefinitionCorrupt) as caught:
        _ = _store(tmp_path, HELPERS)

    assert caught.value.path == path
    assert str(caught.value) == f"{path} of the definition {HELPED_NAME!r} {reason}"
    assert _files(directory) == before


@pytest.mark.parametrize(
    "helpers", [pytest.param(HELPERS, id="helpers"), pytest.param({}, id="without")]
)
def test_a_version_stored_again_keeps_its_stored_sidecar(
    tmp_path: Path, helpers: dict[str, bytes]
) -> None:
    first = _store(tmp_path, helpers)
    stem = VersionStem(first.defined_on, first.digest).stem
    path = tmp_path / HELPED_NAME / f"{stem}.json"
    recorded = json.loads(path.read_bytes())
    recorded["mosaic_version"] = "0.0.0"
    _ = path.write_text(json.dumps(recorded, indent=2, sort_keys=True) + "\n")
    written = path.read_bytes()

    again = _store(tmp_path, helpers)

    assert again.reused
    assert path.read_bytes() == written


def _store_of(
    dataset: Dataset, name: str, source: bytes, helpers: Mapping[str, bytes]
) -> DefinitionRecord:
    """Store *source* and *helpers* as a version of *name* in *dataset*."""
    sidecar = _helped_sidecar(source, helpers).model_copy(update={"name": name})
    return write_definition(
        dataset.get_root(DEFINITIONS_ROOT), name, source, sidecar, helpers
    )


def _sidecar_path(dataset: Dataset, name: str, record: DefinitionRecord) -> Path:
    stem = VersionStem(record.defined_on, record.digest).stem
    return dataset.get_root(DEFINITIONS_ROOT) / name / f"{stem}.json"


def test_definition_helpers_are_sorted_by_helper_file_definition_date_and_digest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = make_dataset(tmp_path / "dataset")
    stored = [
        ("beta", b"beta = 1\n", FIRST_DAY, {"b": b"x = 1\n"}),
        ("alpha", b"alpha = 1\n", LATER_DAY, {"b": b"x = 1\n", "a": b"y = 1\n"}),
        ("alpha", b"alpha = 2\n", FIRST_DAY, {"b": b"x = 1\n"}),
        ("alpha", b"alpha = 3\n", FIRST_DAY, {"b": b"x = 1\n"}),
        ("gamma", b"gamma = 1\n", FIRST_DAY, {"b": b"x = 2\n"}),
    ]
    records: list[DefinitionRecord] = []
    for name, source, day, helpers in stored:
        _set_clock(monkeypatch, day)
        records.append(_store_of(dataset, name, source, helpers))

    rows = definition_helpers(dataset)

    beta, later, second, third, gamma = records
    one, two = (hashlib.sha256(text).hexdigest() for text in (b"x = 1\n", b"x = 2\n"))
    same_day = sorted([second, third], key=lambda record: record.digest)
    copies = sorted(
        [
            (
                one,
                [("alpha", each) for each in same_day]
                + [("alpha", later), ("beta", beta)],
            ),
            (two, [("gamma", gamma)]),
        ]
    )
    expected = [
        ("a", hashlib.sha256(b"y = 1\n").hexdigest(), "alpha", later),
        *(
            ("b", sha256, name, record)
            for sha256, versions in copies
            for name, record in versions
        ),
    ]
    assert [
        (row.helper, row.sha256, row.definition, row.digest, row.defined_on)
        for row in rows
    ] == [
        (helper, sha256, name, record.digest, record.defined_on)
        for helper, sha256, name, record in expected
    ]
    current = {(row.definition, row.digest) for row in rows if row.current}
    assert current == {
        ("alpha", third.digest),
        ("beta", beta.digest),
        ("gamma", gamma.digest),
    }


@pytest.mark.parametrize(
    "current",
    [
        pytest.param(None, id="absent"),
        pytest.param(b"not a stem\n", id="no-stem"),
        pytest.param(b"\xff\xfe", id="not-utf8"),
    ],
)
def test_a_version_of_a_name_without_a_current_is_listed_as_not_current(
    tmp_path: Path, current: bytes | None
) -> None:
    dataset = make_dataset(tmp_path / "dataset")
    record = _store_of(dataset, HELPED_NAME, HELPED_SOURCE, {"a": b"x = 1\n"})
    path = dataset.get_root(DEFINITIONS_ROOT) / HELPED_NAME / "current"
    if current is None:
        path.unlink()
    else:
        _ = path.write_bytes(current)

    (row,) = definition_helpers(dataset)

    assert (row.definition, row.digest, row.current) == (
        HELPED_NAME,
        record.digest,
        False,
    )


def test_a_dataset_without_the_root_has_no_definition_helpers(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path / "dataset", roots=["tracks"])

    assert not dataset.has_root(DEFINITIONS_ROOT)
    assert definition_helpers(dataset) == []


@pytest.mark.parametrize(
    "damaged",
    [
        pytest.param(b"not json", id="not-json"),
        pytest.param(None, id="prerequisite-name"),
    ],
)
def test_definition_helpers_warns_of_an_unreadable_sidecar_and_lists_the_others(
    tmp_path: Path, damaged: bytes | None
) -> None:
    dataset = make_dataset(tmp_path / "dataset")
    broken = _store_of(dataset, "broken", b"broken = 1\n", {"a": b"x = 1\n"})
    _ = _store_of(dataset, "whole", b"whole = 1\n", {"a": b"x = 1\n"})
    path = _sidecar_path(dataset, "broken", broken)
    if damaged is None:
        sidecar = json.loads(path.read_bytes())
        sidecar["prerequisites"] = [{"module": "a.b", "extra": "e", "purpose": "p"}]
        damaged = json.dumps(sidecar).encode("utf-8")
    _ = path.write_bytes(damaged)

    with pytest.warns(RuntimeWarning, match=re.escape(str(path))):
        rows = definition_helpers(dataset)

    assert [row.definition for row in rows] == ["whole"]
