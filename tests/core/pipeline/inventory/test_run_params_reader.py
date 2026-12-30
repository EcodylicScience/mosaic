"""One reader for ``params.json``, and the divergence it must preserve.

Three parsers read this document before the ``inventory`` package: a typed model
in ``reconcile_features`` reading every key, and two raw ``json.loads`` walks --
in ``provenance`` and ``track_universe`` -- reading ``_resolved`` and nothing
else. Folding three readers into one is only safe if the one keeps every
behaviour the three had, and the two walks **deliberately disagree** on a case
that decides whether a legacy run is ever seen as another run's upstream.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from mosaic.core.filter_bounds import TimeWindow
from mosaic.core.pipeline.index import FitReference, feature_run_root
from mosaic.core.pipeline.input_join import InputJoin
from mosaic.core.pipeline.label_series import LabelRevisionRef
from mosaic.core.pipeline.inventory import params as params_module
from mosaic.core.pipeline.inventory.params import (
    REPORT_MAX_CHARS,
    ReportTooLarge,
    RunKey,
    RunParams,
    RunParamsRead,
    TagReadRecord,
    TracksVariantWalk,
    features_roots,
    named_references,
    read_run_params,
    read_run_report,
    run_key_of,
    run_tracks_variants,
    upstream_runs,
)

from mosaic.core.pipeline.tag_reads import TagCompositionRead
from tests.helpers import is_third_party_source, runs_in_an_external_environment

# One document holding every case the two walks disagree about, plus the two
# that neither keeps. Written once so a change to either rule is a visible diff.
DIVERGENCE_DOC: dict[str, object] = {
    "_resolved": [
        # The unlabelled tracks variant: a real upstream whose name is "".
        {"where": "inputs[tracks]", "feature": "tracks", "run_id": ""},
        {"where": "inputs[tracks]", "feature": "tracks", "run_id": "v1"},
        {"where": "params[templates]", "feature": "extract-templates", "run_id": "r9"},
        # Never pinned at all, which is not the same as the unlabelled variant.
        {"where": "inputs[labels]", "feature": "labels", "run_id": None},
    ]
}


def _write(root: Path, document: object) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "params.json").write_text(json.dumps(document))
    return root


def test_consumed_variants_drops_the_unlabelled_variant() -> None:
    """The blast-radius rule: an unnamed variant is not a member of one."""
    params = RunParams.model_validate(DIVERGENCE_DOC)

    assert params.consumed_variants() == frozenset({"v1"})
    assert params.consumed_variants("inputs[labels]") == frozenset()


def test_consumed_run_ids_keeps_the_unlabelled_variant() -> None:
    """The leaf-of-chain rule, and the case the two walks disagree about.

    Dropped, a feature that consumed the unlabelled variant looks as though it
    consumed no tracks, so it never appears as another run's upstream and reads
    as a leaf of its chain forever -- on exactly the legacy datasets where a
    chain is most likely to already exist.
    """
    params = RunParams.model_validate(DIVERGENCE_DOC)

    assert params.consumed_run_ids() == frozenset({"", "v1", "r9"})


def test_a_null_run_id_is_kept_by_neither() -> None:
    """A JSON null records a reference never pinned, not the unlabelled variant."""
    params = RunParams.model_validate(DIVERGENCE_DOC)

    assert None not in params.consumed_run_ids()
    assert params.consumed_variants("inputs[labels]") == frozenset()


# --- absent is not unreadable is not empty -----------------------------------


def test_a_run_with_no_sidecar_reads_absent(tmp_path: Path) -> None:
    """The write sits inside a bare ``except`` that prints, so this is real."""
    read = read_run_params(tmp_path / "nothing-here")

    assert read.state == "absent"
    assert read.params is None
    assert read.finding == "params.json is missing"


def test_a_corrupt_sidecar_reads_unreadable_and_says_why(tmp_path: Path) -> None:
    """Distinct from absent, because the remedies are: one is a file to look at."""
    root = tmp_path / "run"
    root.mkdir()
    (root / "params.json").write_text("{not json at all")

    read = read_run_params(root)

    assert read.state == "unreadable"
    assert read.params is None
    assert read.finding.startswith("params.json is unreadable: ")


def test_a_readable_sidecar_reads_present(tmp_path: Path) -> None:
    read = read_run_params(_write(tmp_path / "run", DIVERGENCE_DOC))

    assert read.state == "present"
    assert read.params is not None
    assert read.finding == ""


# --- a block that cannot be read is dropped, never fatal ---------------------


def test_a_garbage_block_costs_that_block_and_not_the_document(
    tmp_path: Path,
) -> None:
    """The regression the fold could have introduced, and the reason for the
    shape check.

    The two raw walks read ``_resolved`` and never looked at the other keys, so
    they tolerated a document whose other keys were junk. Validating strictly
    would have failed the whole document and silently emptied both provenance
    walks on such a file -- a run reading as dependency-free, which is the
    reading that moves an artifact under a lineage it never had.
    """
    document: dict[str, object] = {
        "_frame_range": "not a range at all",
        "_overlap_frames": "seventeen",
        "_scope": ["not", "a", "block"],
        **DIVERGENCE_DOC,
    }

    read = read_run_params(_write(tmp_path / "run", document))

    assert read.state == "present"
    assert read.params is not None
    assert read.params.consumed_run_ids() == frozenset({"", "v1", "r9"})
    assert read.params.frames() == (None, None)
    assert read.params.overlap_frames == 0
    assert read.params.entry_scope() == set()


def test_the_time_window_is_read_back_and_an_absent_one_is_open(
    tmp_path: Path,
) -> None:
    recorded = read_run_params(
        _write(tmp_path / "timed", {"_time_range": [0.5, None]})
    ).params
    older = read_run_params(_write(tmp_path / "older", {"_frame_range": [1, 2]})).params
    garbage = read_run_params(
        _write(tmp_path / "garbage", {"_time_range": "not a range"})
    ).params

    assert recorded is not None and older is not None and garbage is not None
    assert recorded.time_window() == TimeWindow(start=0.5, end=None)
    assert older.time_window() == TimeWindow()
    assert garbage.time_window() == TimeWindow()


def test_the_declared_join_is_read_back_and_an_absent_or_null_one_is_undeclared(
    tmp_path: Path,
) -> None:
    declared = read_run_params(
        _write(tmp_path / "declared", {"_join": {"missing": "keep", "extra": "drop"}})
    ).params
    null = read_run_params(_write(tmp_path / "null", {"_join": None})).params
    older = read_run_params(_write(tmp_path / "older", {"_frame_range": [1, 2]})).params
    garbage = read_run_params(_write(tmp_path / "garbage", {"_join": "keep"})).params

    assert declared is not None and null is not None
    assert older is not None and garbage is not None
    assert declared.join == InputJoin(missing="keep", extra="drop")
    assert null.join is None
    assert older.join is None
    assert garbage.join is None


def test_a_malformed_resolved_entry_costs_that_entry(tmp_path: Path) -> None:
    """Per element, matching what both raw walks did: they skipped a bad entry."""
    document: dict[str, object] = {
        "_resolved": [
            "not a reference",
            {"where": "inputs[tracks]", "run_id": "v1"},
        ]
    }

    read = read_run_params(_write(tmp_path / "run", document))

    assert read.params is not None
    assert read.params.consumed_variants() == frozenset({"v1"})


def test_a_scope_block_with_one_bad_key_keeps_the_others(tmp_path: Path) -> None:
    document: dict[str, object] = {
        "_scope": {
            "entries": [["", "seq_a"]],
            "compositions": "not a mapping",
            "scope_dependent": True,
        }
    }

    read = read_run_params(_write(tmp_path / "run", document))

    assert read.params is not None
    assert read.params.entry_scope() == {("", "seq_a")}
    assert read.params.entry_compositions({("", "seq_a")}) == {}
    assert read.params.scope.scope_dependent is True


def test_the_asked_scope_is_read_beside_the_latest_invocations_entries(
    tmp_path: Path,
) -> None:
    document: dict[str, object] = {
        "_scope": {
            "entries": [["", "seq_b"]],
            "asked": [["", "seq_a"], ["", "seq_b"]],
            "asked_all": True,
        }
    }

    read = read_run_params(_write(tmp_path / "run", document))

    assert read.params is not None
    assert read.params.entry_scope() == {("", "seq_b")}
    assert read.params.asked_scope() == {("", "seq_a"), ("", "seq_b")}
    assert read.params.scope.asked_all is True


def test_a_document_without_the_asked_key_asked_for_its_entries(
    tmp_path: Path,
) -> None:
    """A file written before the key existed records only its latest scope."""
    document: dict[str, object] = {"_scope": {"entries": [["", "seq_b"]]}}

    read = read_run_params(_write(tmp_path / "run", document))

    assert read.params is not None
    assert read.params.scope.asked is None
    assert read.params.asked_scope() == {("", "seq_b")}
    assert read.params.scope.asked_all is False


def test_an_absent_resolved_block_is_not_an_empty_one(tmp_path: Path) -> None:
    """``run_feature`` writes the key unconditionally, empty list included, so an
    absent one dates the file rather than saying the run resolved nothing."""
    without = read_run_params(_write(tmp_path / "old", {"_params": {}}))
    with_empty = read_run_params(_write(tmp_path / "new", {"_resolved": []}))

    assert without.params is not None
    assert with_empty.params is not None
    assert without.params.records_resolutions is False
    assert with_empty.params.records_resolutions is True


# --- the tracks a run read, walked upstream ----------------------------------


class _FeatureRoots:
    """A dataset's roots under one directory, the only part the walk reads."""

    def __init__(self, base: Path) -> None:
        self.base: Path = base

    def get_root(self, key: str, /) -> Path:
        return self.base / key


def _feature_run(
    roots: _FeatureRoots, storage: str, run_id: str, *edges: object
) -> None:
    _ = _write(
        roots.get_root("features") / storage / run_id, {"_resolved": list(edges)}
    )


def _edge(where: str, feature: str, run_id: str | None) -> dict[str, str | None]:
    return {"where": where, "feature": feature, "run_id": run_id}


def test_a_run_reading_a_feature_reads_that_features_tracks(tmp_path: Path) -> None:
    """A feature that reads another feature's output omits the tracks edge."""
    roots = _FeatureRoots(tmp_path)
    _feature_run(roots, "up", "r1", _edge("inputs[tracks]", "tracks", "v1"))
    _feature_run(
        roots,
        "down",
        "r2",
        _edge("inputs[0]", "up", "r1"),
        _edge("inputs[labels]", "labels", "l1"),
    )

    assert run_tracks_variants(roots, "down", "r2") == frozenset({"v1"})


def test_a_run_over_the_unlabeled_tables_read_no_variant(tmp_path: Path) -> None:
    """``run_feature`` records only labeled variants on the tracks edge, so a
    run over the unlabeled tables records ``_resolved`` without one."""
    roots = _FeatureRoots(tmp_path)
    _feature_run(roots, "f", "r")

    assert run_tracks_variants(roots, "f", "r") == frozenset()


def test_a_run_older_than_its_resolved_block_leaves_the_answer_unknown(
    tmp_path: Path,
) -> None:
    """An absent ``_resolved`` dates the file and does not say the run read no
    tracks."""
    roots = _FeatureRoots(tmp_path)
    _ = _write(roots.get_root("features") / "f" / "r", {"_params": {}})

    assert run_tracks_variants(roots, "f", "r") is None


def test_an_upstream_older_than_its_resolved_block_leaves_the_answer_unknown(
    tmp_path: Path,
) -> None:
    roots = _FeatureRoots(tmp_path)
    _ = _write(roots.get_root("features") / "up" / "r1", {"_params": {}})
    _feature_run(roots, "down", "r2", _edge("inputs[0]", "up", "r1"))

    assert run_tracks_variants(roots, "down", "r2") is None


def test_an_absent_params_on_the_walk_leaves_the_answer_unknown(
    tmp_path: Path,
) -> None:
    roots = _FeatureRoots(tmp_path)
    _feature_run(
        roots,
        "down",
        "r2",
        _edge("inputs[tracks]", "tracks", "v1"),
        _edge("inputs[1]", "up", "missing"),
    )

    assert run_tracks_variants(roots, "down", "r2") is None


def test_a_walk_reads_a_known_run_from_its_known_params(tmp_path: Path) -> None:
    """A held inventory's params answer for its runs, and only an upstream it
    does not hold is read from disk."""
    roots = _FeatureRoots(tmp_path)
    _feature_run(roots, "up", "r1", _edge("inputs[tracks]", "tracks", "on-disk"))
    known = RunParams.model_validate({"_resolved": [_edge("inputs[0]", "up", "r1")]})

    walk = TracksVariantWalk(roots, {("down", "r2"): known})

    assert walk("down", "r2") == frozenset({"on-disk"})
    assert TracksVariantWalk(roots, {("down", "r2"): None})("down", "r2") is None


def _counting_reads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Count every ``params.json`` the walks read, by run root."""
    reads: list[Path] = []

    def counted(run_root: Path) -> RunParamsRead:
        reads.append(run_root)
        return read_run_params(run_root)

    monkeypatch.setattr(params_module, "read_run_params", counted)
    return reads


def test_two_walks_of_one_walker_read_a_shared_upstream_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One walk built for a whole inventory reads each upstream once."""
    roots = _FeatureRoots(tmp_path)
    _feature_run(roots, "up", "r1", _edge("inputs[tracks]", "tracks", "v1"))
    _feature_run(roots, "a", "ra", _edge("inputs[0]", "up", "r1"))
    _feature_run(roots, "b", "rb", _edge("inputs[0]", "up", "r1"))
    reads = _counting_reads(monkeypatch)

    walk = TracksVariantWalk(roots)

    assert walk("a", "ra") == frozenset({"v1"})
    assert walk("b", "rb") == frozenset({"v1"})
    up_root = roots.get_root("features") / "up" / "r1"
    assert reads.count(up_root) == 1


# --- every run upstream of a run ----------------------------------------------


def _walked(
    roots: _FeatureRoots, *starts: RunKey
) -> list[tuple[RunKey, RunParams | None]]:
    return list(upstream_runs(roots, starts))


def test_a_diamonds_shared_upstream_is_yielded_once_after_the_starts(
    tmp_path: Path,
) -> None:
    """Each run once per call, the starts first, the tracks and labels edges
    left unfollowed."""
    roots = _FeatureRoots(tmp_path)
    _feature_run(roots, "up", "r1", _edge("inputs[tracks]", "tracks", "v1"))
    _feature_run(roots, "a", "ra", _edge("inputs[0]", "up", "r1"))
    _feature_run(roots, "b", "rb", _edge("inputs[0]", "up", "r1"))
    _feature_run(
        roots,
        "down",
        "rd",
        _edge("inputs[0]", "a", "ra"),
        _edge("inputs[1]", "b", "rb"),
        _edge("inputs[labels]", "labels", "l1"),
    )

    keys = [key for key, _ in _walked(roots, ("down", "rd"), ("a", "ra"))]

    assert keys[:2] == [("down", "rd"), ("a", "ra")]
    assert sorted(keys) == sorted(
        [("down", "rd"), ("a", "ra"), ("b", "rb"), ("up", "r1")]
    )


def test_the_walk_follows_a_templates_reference_and_an_input(tmp_path: Path) -> None:
    roots = _FeatureRoots(tmp_path)
    _feature_run(roots, "extract-templates", "rt")
    _feature_run(roots, "up", "r1")
    _feature_run(
        roots,
        "down",
        "rd",
        _edge("inputs[0]", "up", "r1"),
        _edge("params[templates]", "extract-templates", "rt"),
        _edge("params[model]", "unpinned", None),
    )

    keys = {key for key, _ in _walked(roots, ("down", "rd"))}

    assert keys == {("down", "rd"), ("up", "r1"), ("extract-templates", "rt")}


def test_a_run_with_unreadable_params_is_yielded_and_not_followed(
    tmp_path: Path,
) -> None:
    roots = _FeatureRoots(tmp_path)
    broken = roots.get_root("features") / "up" / "r1"
    broken.mkdir(parents=True)
    (broken / "params.json").write_text("{not json")
    _feature_run(roots, "down", "rd", _edge("inputs[0]", "up", "r1"))

    walked = _walked(roots, ("down", "rd"))

    assert [key for key, _ in walked] == [("down", "rd"), ("up", "r1")]
    assert walked[1][1] is None


def test_a_file_without_resolved_is_followed_through_its_literal_references(
    tmp_path: Path,
) -> None:
    """Only the references that carry a run id are followed."""
    roots = _FeatureRoots(tmp_path)
    _feature_run(roots, "up", "r1")
    _feature_run(roots, "extract-templates", "rt")
    _ = _write(
        roots.get_root("features") / "down" / "rd",
        {
            "_inputs": [{"feature": "up", "run_id": "r1"}, "tracks"],
            "_params": {
                "templates": {"feature": "extract-templates", "run_id": "rt"},
                "model": {"feature": "unpinned", "run_id": None},
                "window": 5,
            },
        },
    )

    keys = {key for key, _ in _walked(roots, ("down", "rd"))}

    assert keys == {("down", "rd"), ("up", "r1"), ("extract-templates", "rt")}


def test_a_cache_given_to_the_walk_answers_its_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    roots = _FeatureRoots(tmp_path)
    _feature_run(roots, "up", "r1")
    _feature_run(roots, "down", "rd", _edge("inputs[0]", "up", "r1"))
    reads = _counting_reads(monkeypatch)
    cache: dict[RunKey, RunParams | None] = {}

    first = list(upstream_runs(roots, [("down", "rd")], cache))
    second = list(upstream_runs(roots, [("down", "rd")], cache))

    assert first == second
    assert set(cache) == {("down", "rd"), ("up", "r1")}
    assert len(reads) == 2


def test_named_references_split_pinned_runs_from_storages() -> None:
    pairs, storages = named_references(
        {
            "inputs[0]": {"feature": "up", "run_id": "r1"},
            "templates": {"feature": "extract-templates", "run_id": None},
            "window": 5,
            "label": {"feature": ""},
        }
    )

    assert pairs == frozenset({("up", "r1")})
    assert storages == frozenset({"extract-templates"})


def test_features_roots_resolve_a_sibling_run_and_refuse_other_roots(
    tmp_path: Path,
) -> None:
    """A feature's ``load_state`` holds its run root and no dataset."""
    features = tmp_path / "features"
    _ = _write(features / "up" / "r1", {"_resolved": []})
    roots = features_roots(features / "down" / "rd")

    assert roots.get_root("features") == features
    assert read_run_params(feature_run_root(roots, "up", "r1")).state == "present"
    with pytest.raises(KeyError, match="media"):
        _ = roots.get_root("media")


def test_run_key_of_names_the_storage_and_the_run_id(tmp_path: Path) -> None:
    run_root = tmp_path / "features" / "up" / "r1"

    assert run_key_of(run_root) == ("up", "r1")


# --- and it is the only reader -----------------------------------------------


def _modules_naming_the_file() -> dict[str, list[int]]:
    """Every module holding the exact string literal ``"params.json"``.

    Matched in the parse tree against the literal, not by searching the text: a
    docstring that mentions the filename in a sentence is not a second reader,
    and half a dozen modules legitimately do. Anything that *opens* the document
    has to name it, so the literal is the honest anchor.
    """
    import mosaic

    source_root = Path(mosaic.__file__).parent
    found: dict[str, list[int]] = {}
    for source in sorted(source_root.rglob("*.py")):
        # Both exclusions, because both reasons are real here. A program in an
        # external-environment tree may take no import from mosaic at all, so it
        # cannot be a fourth reader of this document; and an installed virtualenv
        # is not mosaic's code wherever it lands, which the first predicate only
        # happens to cover while every such environment is built inside one of
        # the two named trees.
        if is_third_party_source(
            source, source_root
        ) or runs_in_an_external_environment(source, source_root):
            continue
        for node in ast.walk(ast.parse(source.read_text())):
            if isinstance(node, ast.Constant) and node.value == "params.json":
                found.setdefault(str(source.relative_to(source_root)), []).append(
                    node.lineno
                )
    return found


def test_nothing_else_opens_params_json() -> None:
    """The test that keeps this a consolidation rather than a fourth reader."""
    allowed = {
        # The reader's name for the file and its tolerant parse.
        "core/pipeline/run_params_document.py",
        # run_feature builds the document and hands it to the index write, which
        # merges it through the reader's parser. Reconcile restamps it the same way.
        "core/pipeline/run.py",
        # A *different* document that happens to share the name: the tracks and
        # labels variant sidecar, whose schema has nothing in common with this
        # one. Named here so the exemption is a decision rather than an omission.
        "core/pipeline/reconcile_variants.py",
        "core/pipeline/tracks_identity.py",
        "core/pipeline/labels_identity.py",
    }
    matched = set(_modules_naming_the_file())

    assert sorted(matched - allowed) == [], (
        "these name params.json outside the one reader and its two writers: "
        f"{sorted(matched - allowed)}"
    )
    assert allowed - matched == set(), (
        "expected every allowlisted module to still name params.json, but these "
        f"did not: {sorted(allowed - matched)} -- a rename may have made this "
        "guard scan for something that no longer exists"
    )


def test_no_module_parses_a_params_document_itself() -> None:
    """A raw ``json.loads`` beside the literal is the defect this retired.

    Scoped to the modules that name the file, so an unrelated json read stays
    unremarkable; the variant-sidecar modules are exempt for the reason above.
    """
    import mosaic

    source_root = Path(mosaic.__file__).parent
    exempt = {
        "core/pipeline/run_params_document.py",
        "core/pipeline/reconcile_variants.py",
        "core/pipeline/tracks_identity.py",
        "core/pipeline/labels_identity.py",
    }
    named = _modules_naming_the_file()
    # The walk proves it happened before its verdict is believed: an exclusion
    # one predicate too broad would find no module naming the file at all, and
    # this test would report a clean result having read nothing.
    assert "core/pipeline/run_params_document.py" in named, (
        "the walk did not find the reader itself naming params.json, so it read "
        f"none of the modules this rule is about; it found {sorted(named)}"
    )
    offenders: list[str] = []
    for relative in named:
        if relative in exempt:
            continue
        tree = ast.parse((source_root / relative).read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr in {"loads", "load"}
                and isinstance(node.value, ast.Name)
                and node.value.id == "json"
            ):
                offenders.append(f"{relative}:{node.lineno}")

    assert offenders == [], f"these parse a params document themselves: {offenders}"


def test_a_run_report_is_read_bounded_and_by_one_path_component(
    tmp_path: Path,
) -> None:
    """Absent reads as none, too long is refused, and a path is not a file name."""
    run_root = tmp_path / "run"
    assert read_run_report(run_root, "metrics.json") is None

    run_root.mkdir()
    (run_root / "metrics.json").write_text(json.dumps({"accuracy": 0.5}))
    assert read_run_report(run_root, "metrics.json") == {"accuracy": 0.5}

    (run_root / "big.json").write_text(json.dumps("x" * REPORT_MAX_CHARS))
    with pytest.raises(ReportTooLarge):
        _ = read_run_report(run_root, "big.json")
    with pytest.raises(ValueError, match="one path component"):
        _ = read_run_report(run_root, "../metrics.json")


class TestFitReferences:
    """The fits a run read, as its recorded ``_fit_references`` names them."""

    def test_the_recorded_references_are_read(self) -> None:
        params = RunParams.model_validate(
            {
                "_params": {"model": {"feature": "ignored", "run_id": "0.1-x"}},
                "_fit_references": [
                    {
                        "field": "model",
                        "feature": "def:mine",
                        "run_id": "0.1-fit",
                        "pattern": None,
                    },
                    {
                        "field": "templates",
                        "feature": "extract-templates",
                        "run_id": "0.1-tpl",
                        "pattern": "templates.parquet",
                    },
                ],
            }
        )

        assert params.fit_references() == (
            FitReference("model", "def:mine", "0.1-fit", None),
            FitReference(
                "templates", "extract-templates", "0.1-tpl", "templates.parquet"
            ),
        )

    def test_an_empty_record_names_no_fit(self) -> None:
        params = RunParams.model_validate(
            {
                "_params": {"model": {"feature": "def:mine", "run_id": "0.1-fit"}},
                "_fit_references": [],
            }
        )

        assert params.fit_references() == ()

    @staticmethod
    def _recorded(model: object) -> RunParams:
        return RunParams.model_validate({"_params": {"model": model}})

    def test_a_file_without_the_record_reads_its_artifact_model(self) -> None:
        params = self._recorded(
            {"feature": "global-kmeans", "run_id": "0.1-abc", "pattern": "model.joblib"}
        )

        assert params.fit_references() == (
            FitReference("model", "global-kmeans", "0.1-abc", "model.joblib"),
        )

    def test_a_file_without_the_record_reads_its_definition_model(self) -> None:
        params = self._recorded({"feature": "def:mine", "run_id": "0.1-abc"})

        assert params.fit_references() == (
            FitReference("model", "def:mine", "0.1-abc", None),
        )

    @pytest.mark.parametrize(
        "model",
        [
            pytest.param(None, id="null"),
            pytest.param("global-kmeans", id="not-a-record"),
            pytest.param({"feature": "", "run_id": "0.1-abc"}, id="empty-feature"),
            pytest.param({"run_id": "0.1-abc"}, id="no-feature"),
            pytest.param({"feature": "global-kmeans"}, id="no-run"),
            pytest.param({"feature": "global-kmeans", "run_id": ""}, id="empty-run"),
        ],
    )
    def test_a_model_that_names_no_fit_gives_none(self, model: object) -> None:
        assert self._recorded(model).fit_references() == ()

    def test_a_file_with_neither_names_no_fit(self) -> None:
        assert RunParams.model_validate({}).fit_references() == ()


class TestTagRead:
    """The tag revision a run read, as its ``_scope.tag_read`` records it."""

    @staticmethod
    def _recorded(tag_read: object) -> RunParams:
        return RunParams.model_validate({"_scope": {"tag_read": tag_read}})

    def test_the_record_is_read(self) -> None:
        params = self._recorded(
            {"sequence_tags": ["site", "treatment"], "origin_uuid": "o1", "revision": 3}
        )

        assert params.scope.tag_read == TagReadRecord(
            sequence_tags=["site", "treatment"], origin_uuid="o1", revision=3
        )

    def test_a_payload_that_was_not_written_records_no_revision(self) -> None:
        params = self._recorded(
            {"sequence_tags": ["site"], "origin_uuid": "o1", "revision": None}
        )

        assert params.scope.tag_read == TagReadRecord(
            sequence_tags=["site"], origin_uuid="o1", revision=None
        )

    def test_a_file_without_the_record_reads_none(self) -> None:
        params = RunParams.model_validate({"_scope": {"entries": []}})

        assert params.scope.tag_read is None
        assert params.tag_composition_read() is None

    def test_a_record_with_an_unknown_key_reads(self) -> None:
        params = self._recorded(
            {"sequence_tags": ["site"], "origin_uuid": "o1", "revision": 2, "x": 1}
        )

        assert params.scope.tag_read is not None
        assert params.scope.tag_read.revision == 2

    def test_a_malformed_record_costs_the_record_and_not_the_document(
        self, tmp_path: Path
    ) -> None:
        document: dict[str, object] = {
            "_scope": {"entries": [["", "seq_a"]], "tag_read": "not a record"}
        }

        read = read_run_params(_write(tmp_path / "run", document))

        assert read.params is not None
        assert read.params.scope.tag_read is None
        assert read.params.entry_scope() == {("", "seq_a")}

    def test_the_read_status_compares_against_names_the_origin_and_no_number(
        self,
    ) -> None:
        params = self._recorded(
            {"sequence_tags": ["treatment", "site"], "origin_uuid": "o1", "revision": 3}
        )

        assert params.tag_composition_read() == TagCompositionRead(
            sequence_tags=("site", "treatment"),
            revision=LabelRevisionRef(key="dataset", origin_uuid="o1"),
        )

    def test_the_recorded_compositions_hold_the_tags_digests_as_recorded(self) -> None:
        params = RunParams.model_validate(
            {
                "_scope": {
                    "entries": [["g", "s1"]],
                    "compositions": {"g__s1": {"tags": "digest-1"}},
                }
            }
        )

        assert params.entry_compositions({("g", "s1")}) == {
            ("g", "s1"): {"tags": "digest-1"}
        }


@pytest.mark.parametrize(
    ("params", "sources"),
    [
        ({}, ()),
        ({"views": {"a": "v1", "b": "v2"}}, ("tracks",)),
        ({"views": {"a": "v1", "b": "elsewhere"}}, ()),
        ({"names": {"a": "v1"}}, ()),
    ],
    ids=["no-views", "two-variants", "other-names", "one-name"],
)
def test_a_run_without_inputs_reads_tracks_only_through_views(
    params: dict[str, object], sources: tuple[str, ...]
) -> None:
    record = RunParams.model_validate(
        {
            "_inputs": [],
            "_params": params,
            "_resolved": [
                _edge("inputs[tracks]", "tracks", "v1"),
                _edge("inputs[tracks]", "tracks", "v2"),
            ],
        }
    )

    assert record.input_sources() == sources
    assert record.reads_views() is bool(sources)
    assert record.view_cameras() == ({"a", "b"} if sources else set())


def test_a_run_over_views_of_runs_reads_the_run_of_each_view() -> None:
    record = RunParams.model_validate(
        {
            "_inputs": [],
            "_resolved": [
                _edge("views[a]", "up", "r1"),
                _edge("views[b]", "up", "r2"),
                _edge("params.model", "fit", "f1"),
            ],
        }
    )

    assert record.input_sources() == (("up", "r1"), ("up", "r2"))
    assert record.input_runs() == (("up", "r1"), ("up", "r2"))
    assert record.view_cameras() == {"a", "b"}


def test_a_malformed_run_references_block_costs_only_itself(tmp_path: Path) -> None:
    document: dict[str, object] = {
        "_scope": {"entries": [["", "seq_a"]]},
        "_run_references": "not a list",
    }

    read = read_run_params(_write(tmp_path / "run", document))

    assert read.params is not None
    assert read.params.run_references() == ()
    assert read.params.entry_scope() == {("", "seq_a")}
