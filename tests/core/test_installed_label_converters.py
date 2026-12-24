"""The ``mosaic.label_converters`` group: an installed package's label converters.

An entry point of the group names a ``LabelConverter`` subclass under the name
``<src_format>.<label_kind>``. ``ensure_label_converters_registered`` loads every one
once per process, after the built-ins, and a refused entry point is recorded and not
registered, so a package that fails does not take the built-ins down with it.
"""

from __future__ import annotations

import json
import re
import sys
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import EntryPoint
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.label_converter import (
    INSTALLED_STATE,
    LABEL_CONVERTER_GROUP,
    LABEL_CONVERTERS,
    LabelConverter,
    builtin_label_converters,
    ensure_label_converters_registered,
    get_label_converter,
    label_converter_origin,
    label_sequence_from_stem,
    refused_label_converters,
    register_label_converter,
    validate_label_format,
)
from mosaic.core.pipeline.graph.resolve import registry_snapshot
from mosaic.core.pipeline.labels_index import (
    LABELS_INDEX_COLUMNS,
    labels_index_path,
    read_labels_index,
    write_labels_row,
)
from mosaic.entry_points import InstalledOrigin
from tests.helpers import (
    REPO_ROOT,
    AcmeEntryPoint,
    FailingEntryPoint,
    installed_label_converters,
    make_dataset,
    plugin_module,
    run_fresh,
    run_with_distribution,
    write_calms21_json,
)

HEADER = """
from mosaic.core.label_converter import LabelConverter, register_label_converter
"""

FMT = "acme__scores"
NAME = "acme__scores.behavior"


def _class_source(
    class_name: str,
    src_format: object = FMT,
    label_kind: object = "behavior",
    *,
    version: object = "1.0",
    decorate: bool = False,
    body: str = "",
) -> str:
    """The source of a label converter class, decorated when asked."""
    decorator = "@register_label_converter\n" if decorate else ""
    return f"""
{decorator}class {class_name}(LabelConverter):
    src_format = {src_format!r}
    label_kind = {label_kind!r}
    version = {version!r}
{body}
"""


_OWN_STEM_RULE = """
    @classmethod
    def sequence_from_stem(cls, stem):
        return stem.removesuffix("_x")
"""

_DATA_NAMED = """
    data_named_kinds = True
"""

ACME_SOURCE = HEADER + _class_source("AcmeConverter")


def _entry_point(
    name: str,
    module: str,
    attribute: str,
    kind: type[EntryPoint] = AcmeEntryPoint,
) -> EntryPoint:
    return kind(name=name, value=f"{module}:{attribute}", group=LABEL_CONVERTER_GROUP)


def _imported(module: str, attribute: str) -> type[LabelConverter]:
    cls = getattr(sys.modules[module], attribute)
    assert isinstance(cls, type)
    return cls


def _assert_builtins_intact(builtins: Mapping[tuple[str, str], type]) -> None:
    for key, cls in builtins.items():
        assert LABEL_CONVERTERS[key] is cls


def test_an_installed_converter_is_registered_beside_the_built_ins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builtins = builtin_label_converters()
    module = plugin_module(tmp_path, monkeypatch, ACME_SOURCE)
    found = _entry_point(NAME, module, "AcmeConverter")

    with installed_label_converters(monkeypatch, found):
        converter = get_label_converter(FMT, "behavior")

        assert type(converter) is _imported(module, "AcmeConverter")
        assert NAME in registry_snapshot()["LABEL_CONVERTERS"]
        assert validate_label_format(FMT) == FMT
        assert label_converter_origin(converter) == InstalledOrigin(
            group=LABEL_CONVERTER_GROUP,
            name=NAME,
            distribution="acme-tracks",
            version="1.2.0",
            value=f"{module}:AcmeConverter",
        )
        built_in = get_label_converter("boris_aggregated_csv", "behavior")
        assert label_converter_origin(built_in) is None
        assert (FMT, "behavior") not in builtin_label_converters()
        assert refused_label_converters() == {}
        _assert_builtins_intact(builtins)
    assert (FMT, "behavior") not in LABEL_CONVERTERS


@dataclass(frozen=True, slots=True)
class Refusal:
    """A plugin module, the entry point names and attributes, and the refusal."""

    source: str
    entries: tuple[tuple[str, str], ...]
    refused: str
    message: str
    kind: type[EntryPoint] = AcmeEntryPoint


def _one(source: str, message: str, *, name: str = NAME) -> Refusal:
    return Refusal(source, ((name, "AcmeConverter"),), name, message)


REFUSALS = {
    "two-entry-points-of-a-name": Refusal(
        ACME_SOURCE,
        ((NAME, "AcmeConverter"), (NAME, "AcmeConverter")),
        NAME,
        r"declared twice.*distribution 'acme-tracks'.*Neither is registered",
    ),
    "no-kind": _one(ACME_SOURCE, r"names no label kind", name=FMT),
    "no-namespace": _one(ACME_SOURCE, r"namespace", name="scores.behavior"),
    "kind-outside-the-rule": _one(ACME_SOURCE, r"kind", name=f"{FMT}.Be-havior"),
    "two-dots": _one(ACME_SOURCE, r"kind", name=f"{FMT}.a.b"),
    "load-error": Refusal(
        ACME_SOURCE,
        ((NAME, "AcmeConverter"),),
        NAME,
        r"entry point 'acme__scores.behavior'.*could not be loaded: ImportError",
        FailingEntryPoint,
    ),
    "not-a-class": _one(HEADER + "AcmeConverter = 'text'\n", r"is a str"),
    "outside-the-hierarchy": _one(
        "class AcmeConverter:\n    pass\n", r"not a LabelConverter subclass"
    ),
    "kind-of-another-name": _one(
        HEADER + _class_source("AcmeConverter", label_kind="id_tags"),
        r"'acme__scores.id_tags', not 'acme__scores.behavior'",
    ),
    "format-of-another-name-decorated": _one(
        HEADER + _class_source("AcmeConverter", "acme__other", decorate=True),
        r"'acme__other.behavior', not 'acme__scores.behavior'",
    ),
    "version-outside-the-pattern": _one(
        HEADER + _class_source("AcmeConverter", version="v1"), r"version 'v1'"
    ),
    "a-built-in-pair": _one(
        ACME_SOURCE, r"names a built-in converter", name="calms21_npy.behavior"
    ),
}


@pytest.mark.parametrize("case", REFUSALS.values(), ids=REFUSALS.keys())
def test_a_refused_entry_point_is_recorded_and_registers_nothing(
    case: Refusal, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builtins = builtin_label_converters()
    module = plugin_module(tmp_path, monkeypatch, case.source)
    found = [_entry_point(name, module, attr, case.kind) for name, attr in case.entries]

    with installed_label_converters(monkeypatch, *found):
        ensure_label_converters_registered()

        recorded = refused_label_converters()[case.refused]
        assert re.search(case.message, recorded), recorded
        assert set(LABEL_CONVERTERS) == set(builtins)
        _assert_builtins_intact(builtins)
        assert INSTALLED_STATE.origins == {}


def test_a_refused_entry_point_is_raised_where_its_format_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = plugin_module(tmp_path, monkeypatch, ACME_SOURCE)
    found = _entry_point(NAME, module, "AcmeConverter", FailingEntryPoint)

    with installed_label_converters(monkeypatch, found):
        recorded = refused_label_converters()[NAME]
        with pytest.raises(ValueError) as by_pair:
            _ = get_label_converter(FMT, "behavior")
        with pytest.raises(ValueError) as by_format:
            _ = validate_label_format(FMT)

    assert str(by_pair.value) == recorded
    assert recorded in str(by_format.value)


def test_an_unknown_pair_is_refused_in_the_entry_point_spelling() -> None:
    with pytest.raises(ValueError) as caught:
        _ = get_label_converter("acme__absent", "behavior")

    message = str(caught.value)
    assert "calms21_npy.behavior" in message
    assert LABEL_CONVERTER_GROUP in message
    assert "<src_format>.<label_kind>" in message


def test_an_unknown_format_is_refused_naming_the_group() -> None:
    with pytest.raises(ValueError, match=LABEL_CONVERTER_GROUP):
        _ = validate_label_format("acme__absent")


def test_a_key_that_no_entry_point_names_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = (
        HEADER
        + _class_source("AcmeConverter", decorate=True)
        + _class_source("Stray", label_kind="stray", decorate=True)
    )
    module = plugin_module(tmp_path, monkeypatch, source)
    found = _entry_point(NAME, module, "AcmeConverter")

    with installed_label_converters(monkeypatch, found):
        ensure_label_converters_registered()

        assert LABEL_CONVERTERS[(FMT, "behavior")] is _imported(module, "AcmeConverter")
        assert (FMT, "stray") not in LABEL_CONVERTERS
        assert "no entry point" in refused_label_converters()[f"{FMT}.stray"]


@pytest.mark.parametrize("decorate", [False, True])
def test_an_entry_point_that_names_sequences_by_another_rule_is_refused(
    decorate: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = (
        HEADER
        + _class_source("AcmeConverter", decorate=decorate)
        + _class_source(
            "AcmeTags", label_kind="id_tags", decorate=decorate, body=_OWN_STEM_RULE
        )
    )
    module = plugin_module(tmp_path, monkeypatch, source)
    found = (
        _entry_point(f"{FMT}.id_tags", module, "AcmeTags"),
        _entry_point(NAME, module, "AcmeConverter"),
    )

    with installed_label_converters(monkeypatch, *found):
        ensure_label_converters_registered()

        refusal = refused_label_converters()[f"{FMT}.id_tags"]
        assert "sequence" in refusal and "AcmeConverter" in refusal
        assert (FMT, "id_tags") not in LABEL_CONVERTERS
        assert label_sequence_from_stem(FMT)("a_x") == "a_x"


# --- Kinds that no converter declares ----------------------------------------


def test_an_installed_converter_of_data_named_kinds_answers_other_kinds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = HEADER + _class_source("AcmeConverter", body=_DATA_NAMED)
    module = plugin_module(tmp_path, monkeypatch, source)
    found = _entry_point(NAME, module, "AcmeConverter")

    with installed_label_converters(monkeypatch, found):
        converter = get_label_converter(FMT, "approach")

        assert converter.produced_kind == "approach"
        assert label_converter_origin(converter) is not None


def test_a_second_installed_converter_of_data_named_kinds_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = (
        HEADER
        + _class_source("AcmeConverter", body=_DATA_NAMED)
        + _class_source("AcmeTags", label_kind="id_tags", body=_DATA_NAMED)
    )
    module = plugin_module(tmp_path, monkeypatch, source)
    found = (
        _entry_point(NAME, module, "AcmeConverter"),
        _entry_point(f"{FMT}.id_tags", module, "AcmeTags"),
    )

    with installed_label_converters(monkeypatch, *found):
        ensure_label_converters_registered()

        refusal = refused_label_converters()[f"{FMT}.id_tags"]
        assert "AcmeConverter" in refusal and "AcmeTags" in refusal
        converter = get_label_converter(FMT, "approach")
        assert type(converter) is _imported(module, "AcmeConverter")
        with pytest.raises(ValueError, match="AcmeTags"):
            _ = get_label_converter(FMT, "id_tags")


def test_a_built_in_keeps_the_undeclared_kinds_of_its_format(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = HEADER + _class_source(
        "AcmeConverter", "calms21_npy", "approach", body=_DATA_NAMED
    )
    module = plugin_module(tmp_path, monkeypatch, source)
    found = _entry_point("calms21_npy.approach", module, "AcmeConverter")

    with installed_label_converters(monkeypatch, found):
        converter = get_label_converter("calms21_npy", "approach")
        assert type(converter) is LABEL_CONVERTERS[("calms21_npy", "behavior")]
        assert "namespace" in refused_label_converters()["calms21_npy.approach"]


def test_a_built_in_answers_before_a_converter_registered_in_python(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ensure_label_converters_registered()
    built_in = LABEL_CONVERTERS[("calms21_npy", "behavior")]

    class _Caller(LabelConverter):
        src_format = "calms21_npy"
        label_kind = "caller_kind"
        data_named_kinds = True

    ordered = {("calms21_npy", "caller_kind"): _Caller, **LABEL_CONVERTERS}
    with monkeypatch.context() as patched:
        patched.setattr("mosaic.core.label_converter.LABEL_CONVERTERS", ordered)
        assert type(get_label_converter("calms21_npy", "approach")) is built_in


# --- Registration in Python ---------------------------------------------------


def test_a_second_class_under_a_registered_pair_is_refused() -> None:
    class _First(LabelConverter):
        src_format = "refused_second_class"
        label_kind = "behavior"

    class _Second(LabelConverter):
        src_format = "refused_second_class"
        label_kind = "behavior"

    key = ("refused_second_class", "behavior")
    _ = register_label_converter(_First)
    try:
        with pytest.raises(ValueError) as raised:
            _ = register_label_converter(_Second)

        message = str(raised.value)
        assert "'refused_second_class.behavior'" in message
        assert _First.__qualname__ in message and _Second.__qualname__ in message
        assert LABEL_CONVERTERS[key] is _First
        assert register_label_converter(_First) is _First
    finally:
        _ = LABEL_CONVERTERS.pop(key, None)


def test_registering_a_converter_first_keeps_the_built_ins() -> None:
    script = textwrap.dedent("""
        import json
        from mosaic.core.label_converter import (
            LabelConverter, get_label_converter, register_label_converter,
        )

        @register_label_converter
        class Caller(LabelConverter):
            src_format = "caller_first"
            label_kind = "behavior"

        built_in = get_label_converter("boris_aggregated_csv", "behavior")
        print(json.dumps(built_in.src_format))
    """)

    assert json.loads(run_fresh(script, cwd=REPO_ROOT)) == "boris_aggregated_csv"


# --- The labels index ---------------------------------------------------------


def test_an_index_without_the_distribution_column_reads_and_writes_blank(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    origin = InstalledOrigin(
        group=LABEL_CONVERTER_GROUP,
        name=NAME,
        distribution="acme-scores",
        version="1.2.0",
        value="acme:Converter",
    )

    def row(sequence: str, converter_origin: InstalledOrigin | None) -> None:
        out = ds.get_root("labels") / "behavior" / "v" / f"{sequence}.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        _ = out.write_bytes(b"x")
        write_labels_row(
            ds,
            run_id="v",
            group="",
            sequence=sequence,
            out_path=out,
            producer="convert-labels-x",
            label_kind="behavior",
            n_frames=1,
            converter_origin=converter_origin,
        )

    row("old", None)
    path = labels_index_path(ds, "behavior")
    older = pd.read_csv(path, dtype=str, keep_default_na=False)
    older.drop(columns=["converter_distribution"]).to_csv(path, index=False)
    assert (
        str(read_labels_index(ds, "behavior").iloc[0]["converter_distribution"]) == ""
    )

    row("new", origin)

    assert path.read_text().splitlines()[0].split(",") == LABELS_INDEX_COLUMNS
    frame = read_labels_index(ds, "behavior").set_index("sequence")
    assert str(frame.loc["old", "converter_distribution"]) == ""
    assert str(frame.loc["new", "converter_distribution"]) == "acme-scores 1.2.0"


# --- An installed distribution, in processes of its own -------------------------

PLUGIN = """
import pandas as pd

from mosaic.core.label_converter import LabelConverter, LabelEntry


class ScoresConverter(LabelConverter):
    src_format = "acme__scores"
    label_kind = "behavior"
    label_format = "individual_pair_v1"
    version = "1.0"

    def convert(self, path, params, raw_row):
        rows = pd.read_csv(path)
        frames = rows["frame"].to_numpy()
        payload = {
            "group": "",
            "sequence": path.stem,
            "sequence_key": path.stem,
            "label_format": self.label_format,
            "frames": frames,
            "labels": rows["label"].to_numpy(),
            "individual_ids": rows[["frame", "frame"]].to_numpy() * 0 - 1,
            "label_ids": rows["label"].unique(),
            "label_names": rows["label"].unique().astype(str),
        }
        return [LabelEntry("", path.stem, payload, int(frames.max()) + 1)]
"""

ENTRY_POINTS_TXT = """
[mosaic.label_converters]
acme__scores.behavior = acme_scores:ScoresConverter
"""

DRIVER = """
import subprocess, sys

manifest, scores, calms, script = sys.argv[1:]


def run(*argv):
    done = subprocess.run([sys.executable, *argv], capture_output=True, text=True)
    if done.returncode:
        sys.exit(f"{argv}\\n{done.stdout}\\n{done.stderr}")


def mosaic(*argv):
    run("-m", "mosaic", *argv)


for source, folder, fmt, pattern in (
    ("plugin", scores, "acme__scores", "*.csv"),
    ("builtin", calms, "calms21_json", "*.json"),
):
    mosaic("sources", "add", "-m", manifest, "--kind", "labels", "--id", source,
           "--path", folder, "--src-format", fmt, "--patterns", pattern)
mosaic("scan", "-m", manifest, "--kind", "labels")
mosaic("convert-labels", "-m", manifest, "--source-format", "acme__scores")
mosaic("convert-labels", "-m", manifest, "--source-format", "calms21_json")
# Every page read from a registry. The command page is read from the Typer app,
# whose spelling of an option follows the installed Typer.
pages = ("features", "help-cards", "index", "media-steps", "ops", "track-formats")
run(script, "--check", *(arg for page in pages for arg in ("--page", page)))
"""


def test_an_installed_distribution_converts_its_format_beside_a_built_in_one(
    tmp_path: Path,
) -> None:
    dataset = make_dataset(tmp_path / "ds")
    scores = tmp_path / "scores"
    scores.mkdir()
    _ = (scores / "plugin_seq.csv").write_text("frame,label\n0,0\n1,1\n")
    calms = tmp_path / "calms"
    write_calms21_json(calms / "c.json", {"task": {"builtin_seq": 4}})
    plugin = tmp_path / "plugin"
    plugin.mkdir()

    done = run_with_distribution(
        plugin,
        ENTRY_POINTS_TXT,
        {"acme_scores": PLUGIN},
        [
            sys.executable,
            "-c",
            DRIVER,
            str(dataset.manifest_path),
            str(scores),
            str(calms),
            str(REPO_ROOT / "scripts" / "gen_docs_reference.py"),
        ],
    )

    assert done.returncode == 0, done.stderr
    rows = read_labels_index(dataset, "behavior")
    recorded = dict(
        zip(rows["producer"], rows["converter_distribution"].astype(str), strict=True)
    )
    assert recorded == {
        "convert-labels-acme__scores": "x 1.0",
        "convert-labels-calms21_json": "",
    }
