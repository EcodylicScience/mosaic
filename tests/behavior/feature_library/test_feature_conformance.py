"""What every registered feature must declare, asserted for all of them at once.

The tracker suite next door explains the shape and the reason: a declaration
nobody parametrized is a declaration the next copied-from-a-neighbour class ships
without, and the omission surfaces later as silence rather than as a failure.

The feature-side sweeps that existed before this file were unparametrized loops
inside ``test_hashing_rules.py`` that collected every violation into one
assertion message. That reports *that* something is undeclared; parametrizing
reports *which*, by name, which is what a person fixing it needs.
"""

from __future__ import annotations

import ast
import sys
import inspect
import textwrap
from collections.abc import Iterator
from types import UnionType
from typing import Annotated, Union, get_args, get_origin

import pytest
from pydantic import BaseModel, Field

from mosaic.behavior.feature_library.registry import FEATURES
from mosaic.core.json_value import JsonValue
from mosaic.core.narrowing import is_object_tuple
from mosaic.core.pipeline.behavior_reads import BEHAVIOR_ROOT
from mosaic.core.pipeline.column_contract import (
    Column,
    ParamIs,
    declared_provides,
)
from mosaic.core.pipeline.graph import build_feature
from mosaic.core.pipeline.graph.resolve import (
    builtin_declaration_catalog,
    declared_fit,
)
from mosaic.core.pipeline.loading import CROSS_JOIN_FEATURES, reads_multi_label
from mosaic.core.pipeline.parallelism import process_capable
from mosaic.core.pipeline.run_tables import run_table_name_problems
from mosaic.core.pipeline.types.feature import NarrowsScopeDependence
from mosaic.core.spaces import TRACK_SPACES, TrackSpace

EMITS_LEVELS = frozenset({"individual", "pair", "unidentified", "as-input"})
"""Spelled out rather than derived from the type alias, so a value silently
added to the alias still has to be added here deliberately."""

ALWAYS_FITS = frozenset({"CalibrateProbabilitiesFeature", "TuneThresholdFeature"})
"""The scope-free fitters with no mode that fits nothing, so ``fits`` is never narrowed.

``tune-threshold`` applies the thresholds it chose to its input and has no param
that names a fit to apply instead. A consumer of its thresholds is another step.
``calibrate-probabilities`` likewise applies the maps it fitted and takes no stored
maps.
"""

FEATURE_CLASSES = sorted(FEATURES.values(), key=lambda cls: cls.__name__)
FEATURE_IDS = [cls.__name__ for cls in FEATURE_CLASSES]


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_every_feature_declares_accepts_overlap(cls: type) -> None:
    """Whether a feature may be handed several entries at once is not a default.

    With ``overlap_frames > 0`` the frame handed to ``apply`` spans the
    neighbouring sequences, so ``group`` and ``sequence`` are no longer constant
    down it. A feature that reads its identity off row 0 then stamps its
    neighbour's name onto its output, and one that opens media for that identity
    reads the wrong video -- neither of which raises. Only the feature knows, so
    an undeclared one is an error rather than an assumed ``False``.
    """
    assert hasattr(cls, "accepts_overlap"), (
        f"{cls.__name__} declares no 'accepts_overlap'. Declare it: True if "
        f"apply() reads nothing from the frame that is true of one entry alone, "
        f"False otherwise."
    )
    assert isinstance(cls.accepts_overlap, bool)


RELATES_LEVELS = frozenset({"none", "arena-aware", "arena-blind"})
"""Spelled out, as ``EMITS_LEVELS`` is."""

ARENA_AWARE = frozenset(
    {
        "approach-avoidance",
        "hidra",
        "interaction-crop-pipeline",
        "multi-head-classifier",
        "neighbor-delta-response",
        "neighbor-map",
        "orientation-rel",
        "pair-egocentric",
        "pair-facing",
        "pair-interaction-filter",
        "pair-keypoints",
        "pair-posedistance-pca",
        "pair-position",
        "pair-series-correlation",
        "pair-wavelet",
        "pair-world",
        "temporal-stack",
        "visual-network",
    }
)
"""The features that pair individuals within one arena, or read pairs so formed."""

ARENA_BLIND = frozenset(
    {
        "attention-target",
        "collective-motion-metrics",
        "ffgroups",
        "ffgroups-metrics",
        "local-order-metrics",
        "nearest-neighbor",
        "nn-delta-bins",
        "nn-delta-response",
        "social-motion-summary",
    }
)
"""The features that measure across individuals without arenas, refused on several."""


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_every_feature_declares_how_it_relates_individuals(cls: type) -> None:
    """Whether a feature pairs animals across tanks is not a default.

    An undeclared feature reads as ``"none"`` in ``run_feature``, which a feature
    measuring nearest neighbors would pass while pairing fish of two tanks.
    """
    assert "relates" in vars(cls), (
        f"{cls.__name__} declares no 'relates'. Declare it: 'none' when it "
        f"measures each individual alone, 'arena-aware' when it pairs through "
        f"individual_pairs, 'arena-blind' when it relates individuals otherwise."
    )
    assert vars(cls)["relates"] in RELATES_LEVELS


@pytest.mark.parametrize("name", sorted(CROSS_JOIN_FEATURES))
def test_every_cross_join_feature_computes_in_threads(name: str) -> None:
    """A cross-join run loads its input in the run's process, so no process task holds one.

    A worker process reads its own input. The cross join is the one shape the run
    loads and hands over, and a process worker would receive that table pickled.
    """
    by_name = {cls.name: cls for cls in FEATURE_CLASSES}
    assert name in by_name, f"{name} is in CROSS_JOIN_FEATURES and is no feature."
    assert not process_capable(by_name[name]), (
        f"{name} is in CROSS_JOIN_FEATURES and may compute in worker processes, "
        f"which would be handed the table the run loaded."
    )


def test_the_features_that_relate_individuals_are_pinned() -> None:
    declared = {cls.name: vars(cls)["relates"] for cls in FEATURE_CLASSES}

    assert {name for name, level in declared.items() if level == "arena-aware"} == (
        ARENA_AWARE
    )
    assert {name for name, level in declared.items() if level == "arena-blind"} == (
        ARENA_BLIND
    )


def test_no_feature_pairs_ids_without_the_arena_rule() -> None:
    """``combinations``/``permutations`` over ids pair animals of two tanks."""
    stray: list[str] = []
    for cls in FEATURE_CLASSES:
        tree = ast.parse(inspect.getsource(sys.modules[cls.__module__]))
        stray.extend(
            f"{cls.__name__}: {node.func.id}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in {"combinations", "permutations"}
        )

    assert not stray, stray


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_every_global_and_media_feature_declares_costly_fit(cls: type) -> None:
    """Whether a superseded run may be removed is not a default for a fit.

    A superseded-run cleanup keeps every run of a feature that declares
    ``costly_fit``: a model that took a GPU or hours to fit is not removed to
    reclaim disk. A global or media feature that declared nothing would be read
    as cheap, which is the wrong direction for one copied from a cheap neighbour.
    """
    category: object = getattr(cls, "category", "")
    if category not in ("global", "media"):
        pytest.skip("not a global or media feature")
    assert "costly_fit" in vars(cls), (
        f"{cls.__name__} is a {category} feature and declares no "
        f"'costly_fit'. Declare it: True when fitting it again costs a GPU or "
        f"hours, False otherwise."
    )
    assert isinstance(vars(cls)["costly_fit"], bool)


def _run_tables_tuple_problem(cls: type) -> str | None:
    """Why *cls* declares ``run_tables`` as something other than a tuple, or ``None``.

    Read raw: ``declared_run_tables`` answers ``()`` for a list, which hides the
    declaration that ``_attributes`` refuses for a definition.
    """
    declared: object = getattr(cls, "run_tables", None)
    if declared is None or is_object_tuple(declared):
        return None
    return (
        f"{cls.__name__} declares run_tables as {type(declared).__name__}, not a tuple."
    )


def _run_table_name_problems(cls: type) -> list[str]:
    """The naming problems of the tables *cls* declares, read raw."""
    declared: object = getattr(cls, "run_tables", ())
    if not is_object_tuple(declared):
        return []
    report_file: object = getattr(cls, "report_file", "")
    return run_table_name_problems(
        declared, report_file=report_file if isinstance(report_file, str) else ""
    )


def _run_tables_without_a_fit_problem(cls: type) -> str | None:
    """Why *cls* declares tables and declares neither ``fits`` nor ``scope_dependent`` true."""
    declared: object = getattr(cls, "run_tables", ())
    if not is_object_tuple(declared) or not declared:
        return None
    if (
        getattr(cls, "fits", False) is True
        or getattr(cls, "scope_dependent", False) is True
    ):
        return None
    return (
        f"{cls.__name__} declares run_tables and neither 'fits' nor "
        f"'scope_dependent' is true. A feature that writes a table saves state "
        f"from a fit pass."
    )


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_run_tables_is_absent_or_a_tuple(cls: type) -> None:
    assert _run_tables_tuple_problem(cls) is None


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_run_tables_names_follow_the_naming_rule(cls: type) -> None:
    assert _run_table_name_problems(cls) == []


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_a_feature_declaring_run_tables_fits_or_depends_on_scope(cls: type) -> None:
    """A table is written by ``save_state``, which only a fit pass reaches.

    ``sequence-tag-columns`` returns true from ``load_state`` and never saves, so
    it could never write a declared table.
    """
    assert _run_tables_without_a_fit_problem(cls) is None


class _StubTablesWithoutAFit:
    name = "stub"
    run_tables = ("a.parquet",)
    fits = False
    scope_dependent = False


class _StubTablesThatFit:
    name = "stub"
    run_tables = ("a.parquet",)
    fits = True


class _StubTablesOfAScopeDependentRun:
    name = "stub"
    run_tables = ("a.parquet",)
    scope_dependent = True


class _StubTablesAsAList:
    name = "stub"
    run_tables = ["a.parquet"]
    fits = True


class _StubWithoutTables:
    name = "stub"


def test_a_stub_declaring_tables_with_neither_flag_fails_the_rule() -> None:
    assert _run_tables_without_a_fit_problem(_StubTablesWithoutAFit) is not None


@pytest.mark.parametrize(
    "stub",
    [_StubTablesThatFit, _StubTablesOfAScopeDependentRun, _StubWithoutTables],
)
def test_a_stub_that_fits_or_depends_on_scope_or_declares_none_passes(
    stub: type,
) -> None:
    assert _run_tables_without_a_fit_problem(stub) is None


def test_a_stub_declaring_a_list_fails_the_tuple_rule() -> None:
    assert _run_tables_tuple_problem(_StubTablesAsAList) is not None
    assert _run_tables_tuple_problem(_StubTablesThatFit) is None
    assert _run_tables_tuple_problem(_StubWithoutTables) is None


def test_a_stub_with_a_bad_name_fails_the_naming_rule() -> None:
    class Stub:
        run_tables = ("params.json",)
        fits = True

    assert _run_table_name_problems(Stub) != []


def _sets_on_instance(cls: type, attribute: str, method: str = "__init__") -> bool:
    """Whether the class's own *method* assigns ``self.<attribute>``."""
    own = vars(cls).get(method)
    if own is None:
        return False
    tree = ast.parse(textwrap.dedent(inspect.getsource(own)))
    return any(
        isinstance(node, ast.Attribute)
        and node.attr == attribute
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
        and isinstance(node.ctx, ast.Store)
        for node in ast.walk(tree)
    )


def _learns_or_depends_on_scope(cls: type) -> bool:
    """Whether a feature is a global fitter or names its run by its scope.

    The class default or an instance assignment in ``__init__`` counts for
    ``scope_dependent``, because a feature may declare it only per instance.
    """
    return (
        getattr(cls, "category", "") == "global"
        or getattr(cls, "scope_dependent", False) is True
        or _sets_on_instance(cls, "scope_dependent")
    )


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_every_global_or_scope_dependent_feature_declares_fits(cls: type) -> None:
    """Whether a feature learns from its inputs is not implied by its scope.

    ``scope_dependent`` is not "fits": ``xgboost`` and the ``global-*`` fitters
    learn and name their run without the entries in scope, and ``evaluate-labels``
    names its run by them and learns nothing. A guard that keeps a held-out group
    out of a fit reads ``fits``, so a feature copied from a neighbour that
    declared nothing would be read as learning nothing, the wrong direction for
    a fitter.
    """
    if not _learns_or_depends_on_scope(cls):
        pytest.skip("neither a global feature nor scope-dependent")
    assert hasattr(cls, "fits"), (
        f"{cls.__name__} is global or scope-dependent and declares no 'fits'. "
        f"Declare it: True when it learns something from its inputs, False when "
        f"it only scores or applies them."
    )
    declared: object = getattr(cls, "fits")  # noqa: B009
    assert isinstance(declared, bool)


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_a_feature_that_clears_scope_dependent_per_instance_clears_fits(
    cls: type,
) -> None:
    """A run given a model or fixed weights fits nothing, and says so on the instance.

    The class declares the fitting answer, which the catalog reads. The instance
    narrows ``scope_dependent`` when the params make the run apply instead of
    fit, and ``fits`` must narrow beside it or a planner reading the instance
    would take an apply step for a fit. This covers the classes whose ``fits`` is
    True. A class that never fits cannot break it, and the test below covers it.
    """
    if not _sets_on_instance(cls, "scope_dependent"):
        pytest.skip("scope_dependent is not set per instance")
    if getattr(cls, "fits", False) is not True:
        pytest.skip("does not fit")
    assert _sets_on_instance(cls, "fits"), (
        f"{cls.__name__} narrows 'scope_dependent' in __init__ and does not "
        f"narrow 'fits' beside it."
    )


def _narrowing_without_a_rule_problem(cls: type) -> str | None:
    """Why *cls*, which fits nothing, cannot set ``scope_dependent`` per instance."""
    if getattr(cls, "fits", False) is True:
        return None
    if not _sets_on_instance(cls, "scope_dependent"):
        return None
    if getattr(cls, "scope_dependent", False) is not True:
        return (
            f"{cls.__name__} sets 'scope_dependent' per instance and does not "
            "declare True on the class, which a step's params can only narrow"
        )
    rule = inspect.getattr_static(cls, "scope_dependent_for", None)
    if not isinstance(rule, staticmethod):
        return (
            f"{cls.__name__} sets 'scope_dependent' per instance and declares "
            "no static 'scope_dependent_for', which a plan reads for a step "
            "it cannot build"
        )
    return None


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_a_feature_that_never_fits_declares_the_rule_it_narrows_by(cls: type) -> None:
    """A plan reads a step's scope dependence before its feature can be built.

    A class with ``fits`` not True that sets ``scope_dependent`` on the instance
    declares ``scope_dependent_for``, so that ``declared_fit`` answers as the
    instance does.
    """
    assert _narrowing_without_a_rule_problem(cls) is None


def _assert_rule_instance_and_plan_agree(
    slug: str, params: dict[str, JsonValue]
) -> bool:
    """The instance flag, the class rule and ``declared_fit`` over *params* agree."""
    cls = next(cls for cls in FEATURES.values() if getattr(cls, "name", None) == slug)
    assert isinstance(cls, NarrowsScopeDependence)
    instance = build_feature(slug, None, params)
    declared = builtin_declaration_catalog()[slug]
    answer = declared_fit(slug, params, declared)[1]
    assert instance.scope_dependent == cls.scope_dependent_for(instance.params)
    assert instance.scope_dependent == answer
    return answer


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_a_feature_with_the_rule_builds_the_instance_that_a_plan_reads(
    cls: type,
) -> None:
    """An ``__init__`` that ignores its rule would differ from what a plan reads."""
    if not isinstance(cls, NarrowsScopeDependence):
        pytest.skip("declares no scope_dependent_for")
    name: object = vars(cls).get("name")
    assert isinstance(name, str)
    _ = _assert_rule_instance_and_plan_agree(name, {})


@pytest.mark.parametrize(
    ("params", "scope_dependent"),
    [
        pytest.param({}, False, id="ground-truth"),
        pytest.param({"labels": {"column": "cluster"}}, True, id="collecting"),
        pytest.param(
            {"labels": {"column": "cluster"}, "states": [0]}, False, id="named-states"
        ),
    ],
)
def test_label_statistics_depends_on_its_scope_only_while_it_collects(
    params: dict[str, JsonValue], scope_dependent: bool
) -> None:
    assert (
        _assert_rule_instance_and_plan_agree("label-statistics", params)
        == scope_dependent
    )


def test_params_the_rule_cannot_read_leave_label_statistics_scope_dependent() -> None:
    """A step reference below a labels source leaves an unchecked, raw dict."""
    params: dict[str, JsonValue] = {
        "labels": {"kind": "behavior", "revisions": {"step": "up"}}
    }
    declared = builtin_declaration_catalog()["label-statistics"]

    assert declared_fit("label-statistics", params, declared) == (False, True)


class _StubNarrowsWithoutARule:
    scope_dependent = True
    fits = False

    def __init__(self) -> None:
        self.scope_dependent = False


class _StubNarrowsByARule(_StubNarrowsWithoutARule):
    @staticmethod
    def scope_dependent_for(params: object) -> bool:
        return False

    def __init__(self) -> None:
        self.scope_dependent = self.scope_dependent_for(None)


def test_a_stub_that_narrows_without_the_rule_fails_it() -> None:
    assert _narrowing_without_a_rule_problem(_StubNarrowsWithoutARule) is not None
    assert _narrowing_without_a_rule_problem(_StubNarrowsByARule) is None


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_a_fitting_feature_given_a_model_param_narrows_fits_per_instance(
    cls: type,
) -> None:
    """A run told which model to apply fits nothing, whatever its identity covers.

    The held-out guard reads ``fits`` off the instance, and an apply step left
    declaring ``True`` would be refused over the test group. A fitter that hashes
    its scope narrows ``scope_dependent`` beside it (``arhmm``, ``kpms``, ``vame``,
    the identity models), which the check above also covers. A scope-free fitter
    narrows ``fits`` too: ``sequence-classifier``, ``lightning-action`` and the
    global fitters hash no scope and still clear ``fits`` for a given ``model``,
    which the planner and the held-out guard read.
    """
    params: object = getattr(cls, "Params", None)
    if not (isinstance(params, type) and issubclass(params, BaseModel)):
        pytest.skip("no Params model")
    fits: object = getattr(cls, "fits", False)
    if "model" not in params.model_fields or fits is not True:
        pytest.skip("takes no model, or does not fit")
    assert _sets_on_instance(cls, "fits"), (
        f"{cls.__name__} fits and takes a 'model' param to apply, and does not "
        f"narrow 'fits' in __init__ for a run given one."
    )


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_a_scope_free_fitter_declares_fits_and_narrows_it_per_instance(
    cls: type,
) -> None:
    """A fit set pinned outside the scope leaves the identity scope-free and ``fits`` set.

    The class says ``fits = True`` for the catalog, and the instance clears it for
    a run that applies a stored model or fixed weights. Nothing sets
    ``scope_dependent`` on the instance: the identity does not depend on the params.
    """
    if getattr(cls, "fit_set_pinned_by", None) is None:
        pytest.skip("does not pin its fit set outside the scope")
    assert getattr(cls, "scope_dependent", None) is False
    assert not _sets_on_instance(cls, "scope_dependent"), (
        f"{cls.__name__} pins its fit set and sets 'scope_dependent' per instance."
    )
    assert getattr(cls, "fits", False) is True
    if cls.__name__ in ALWAYS_FITS:
        pytest.skip("every run fits: it has no mode that applies a stored fit")
    assert _sets_on_instance(cls, "fits"), (
        f"{cls.__name__} pins its fit set and does not narrow 'fits' in __init__ "
        "for a run that fits nothing."
    )


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_a_fit_pinned_to_its_training_set_reports_the_entries_it_streams(
    cls: type,
) -> None:
    """``fitted_entries`` names every entry the fit streams, and ``load_state`` sets it.

    A fit pinned outside its scope trains on entries the invocation does not name.
    The entries its fit reads are the ones that can drift. ``feral`` streams its
    train and test entries both, and reports both. ``load_state`` sets the
    attribute, ``None`` when it finds a fitted state to load.
    """
    if getattr(cls, "fit_set_pinned_by", None) is None:
        pytest.skip("does not pin its fit set outside the scope")
    assert _sets_on_instance(cls, "fitted_entries", "load_state"), (
        f"{cls.__name__} pins its fit set and does not assign "
        "'self.fitted_entries' in its own load_state."
    )


def _names_identity(expression: str) -> bool:
    """Whether *expression* names the ``group`` or ``sequence`` column."""
    return "seq_col" in expression or "group_col" in expression


def _identity_loop_names(node: ast.AST) -> set[str]:
    """Names a ``for`` loop under *node* binds to the ``group`` or ``sequence`` column.

    ``for col in (C.seq_col, C.group_col): ... df[col].iloc[0]`` reads the
    identity through a name that does not say so.
    """
    names: set[str] = set()
    for child in ast.walk(node):
        if not (isinstance(child, ast.For) and isinstance(child.target, ast.Name)):
            continue
        if not isinstance(child.iter, ast.Tuple | ast.List):
            continue
        if any(_names_identity(ast.unparse(item)) for item in child.iter.elts):
            names.add(child.target.id)
    return names


def _reads_row_zero_of(node: ast.AST, frame_name: str) -> list[str]:
    """Identity columns read as ``<frame_name>[...].iloc[0]`` under *node*.

    Precise about *which* frame is indexed, because the distinction is the whole
    point. Reading row 0 of the frame ``apply`` was handed is the defect: with
    overlap that row belongs to the previous sequence. Reading row 0 of a
    per-frame group is correct and is how a feature that accepts overlap has to
    get its identity, since identity is constant within a frame.
    """
    loop_names = _identity_loop_names(node)
    found: list[str] = []
    for child in ast.walk(node):
        if not isinstance(child, ast.Subscript):
            continue
        # <expr>.iloc[0]
        value = child.value
        if not (isinstance(value, ast.Attribute) and value.attr == "iloc"):
            continue
        if not (isinstance(child.slice, ast.Constant) and child.slice.value == 0):
            continue
        inner = value.value
        if not isinstance(inner, ast.Subscript):
            continue
        base = inner.value
        if not (isinstance(base, ast.Name) and base.id == frame_name):
            continue
        column = ast.unparse(inner.slice)
        if _names_identity(column) or column in loop_names:
            found.append(column)
    return found


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_a_feature_accepting_overlap_never_reads_row_zero_identity(cls: type) -> None:
    """A feature that accepts overlap must not read its identity from row 0.

    Under overlap the frame handed to ``apply`` spans the neighbouring
    sequences, so its row 0 belongs to the *previous* one. A feature that reads
    ``group`` or ``sequence`` there labels its whole output with the neighbour's
    name, and one that resolves a per-entry dependency with it -- a body-scale
    run, a video -- silently uses the neighbour's. Neither raises.

    Checked against ``apply``'s own parameter only. Reading row 0 of a per-frame
    group is the correct way to do this and must stay available: a frame belongs
    to exactly one sequence, so identity is constant within it.
    """
    if not getattr(cls, "accepts_overlap", False):
        pytest.skip("declares accepts_overlap = False")
    apply_fn = getattr(cls, "apply", None)
    if apply_fn is None:  # pragma: no cover - every feature has apply
        pytest.skip("no apply")
    try:
        source = textwrap.dedent(inspect.getsource(apply_fn))
    except OSError:  # pragma: no cover - source always available in-tree
        pytest.skip("source unavailable")
    tree = ast.parse(source)
    function = tree.body[0]
    assert isinstance(function, ast.FunctionDef)
    frame_param = function.args.args[1].arg
    offenders = _reads_row_zero_of(function, frame_param)
    assert not offenders, (
        f"{cls.__name__} declares accepts_overlap = True but reads "
        f"{offenders} from row 0 of the frame apply() was given, which under "
        f"overlap belongs to the previous sequence. Take identity per frame "
        f"instead."
    )


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_every_feature_declares_what_it_emits(cls: type) -> None:
    """At what entity level a feature's output is keyed is not a default.

    It is what lets a chain be refused before it runs. ``alignment_verdict``
    reads the level off the identity columns of a produced parquet; before
    anything has run there is no parquet, so the declaration is the only source.
    And the mistake it exists to catch is the expensive one: joining an
    individual-level output to a pair-level one shares no identity column, so
    the merge pairs every row of one with every row of the other and nothing
    raises.

    An undeclared feature would have to be assumed passthrough, which is wrong
    in the dangerous direction -- a pair-producing feature read as passthrough
    has its cartesian join permitted rather than refused.
    """
    assert hasattr(cls, "emits"), (
        f"{cls.__name__} declares no 'emits'. Declare it: 'individual' for one "
        f"row per (frame, id), 'pair' for one row per pair, 'unidentified' for "
        f"an aggregate carrying no per-animal identity, 'as-input' when the "
        f"level follows whatever was handed in."
    )
    declared: object = getattr(cls, "emits")
    assert declared in EMITS_LEVELS, (
        f"{cls.__name__} declares emits = {declared!r}, which is not one of "
        f"{sorted(EMITS_LEVELS)}."
    )


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_every_feature_declares_whether_it_follows_ids(cls: type) -> None:
    """Whether a feature follows ``id`` across frames is not a default.

    The plan refuses a feature that follows ids over tracks whose ids restart
    each frame. A feature that declares nothing reads ``True`` in the catalog,
    which is the safe answer, but the declaration is still required so that the
    answer is the author's. It is declared on the class itself, so a subclass
    does not inherit another feature's answer.
    """
    assert "follows_ids" in vars(cls), (
        f"{cls.__name__} declares no 'follows_ids' on the class. Declare it "
        f"beside 'emits': True unless apply() reads each row alone."
    )
    declared: object = vars(cls)["follows_ids"]
    assert isinstance(declared, bool), (
        f"{cls.__name__} declares follows_ids = {declared!r}, not a bool."
    )


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_an_empty_output_condition_names_a_params_field(cls: type) -> None:
    """``empty_output_when`` is optional, and names a field of the feature's params.

    A condition on a field that is not there never holds, so a misspelled one
    would let a step read an empty table.
    """
    declared: object = getattr(cls, "empty_output_when", None)
    if declared is None:
        return
    assert isinstance(declared, ParamIs), (
        f"{cls.__name__} declares empty_output_when = {declared!r}, not a ParamIs."
    )
    params: object = getattr(cls, "Params", None)
    assert isinstance(params, type) and issubclass(params, BaseModel)
    assert declared.field.split(".")[0] in params.model_fields, (
        f"{cls.__name__} declares empty_output_when on {declared.field!r}, which "
        f"its Params do not have."
    )


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_declared_keywords_are_distinct_lowercase_stripped_phrases(cls: type) -> None:
    """A feature's search keywords are a tuple of normalized, distinct phrases."""
    declared: object = getattr(cls, "keywords", ())

    assert is_object_tuple(declared), (
        f"{cls.__name__} declares keywords = {declared!r}, not a tuple."
    )
    phrases = [phrase for phrase in declared if isinstance(phrase, str)]
    assert len(phrases) == len(declared)
    assert all(phrase and phrase == phrase.strip().lower() for phrase in phrases)
    assert len(set(phrases)) == len(phrases)


@pytest.mark.parametrize(
    ("slug", "follows"),
    [
        ("heading", False),
        ("collective-motion-metrics", False),
        ("frame-aggregate", False),
        ("sequence-aggregate", False),
        ("individual-aggregate", True),
        ("event-response", True),
        ("pair-series-correlation", True),
        ("roi-occupancy", False),
        ("feral", False),
        ("extract-labeled-templates", True),
        ("id-tag-columns", True),
        ("sequence-tag-columns", False),
        ("derive-columns", False),
        ("track-coverage", True),
        ("align-views", False),
    ],
)
def test_these_features_declare_follows_ids(slug: str, follows: bool) -> None:
    """A feature that reads each row alone declares False, one that groups by id True."""
    by_slug = {cls.name: cls for cls in FEATURE_CLASSES}
    assert vars(by_slug[slug])["follows_ids"] is follows


def test_multi_head_classifier_alone_reads_labels_as_multi_label() -> None:
    """The multi-label reading is declared by the one feature that reads it."""
    readers = [cls.name for cls in FEATURE_CLASSES if reads_multi_label(cls)]

    assert readers == ["multi-head-classifier"]


BEHAVIOR_READERS = frozenset(
    {
        "calibrate-probabilities",
        "evaluate-labels",
        "event-response",
        "extract-labeled-templates",
        "fit-label-map",
        "label-statistics",
        "lightning-action",
        "multi-head-classifier",
        "overlay",
        "probability-ensemble",
        "sequence-classifier",
        "tune-threshold",
    }
)
"""The features whose labels field takes a revision of a scoring.

``feral`` and ``label-predictions`` take a labels source too and refuse revisions,
and ``xgboost`` reads its labels through the templates step.
"""


def test_the_twelve_readers_of_revisions_declare_the_behavior_root() -> None:
    """A feature reads a revision only where it declares the root that is compared."""
    declaring = {
        cls.name for cls in FEATURE_CLASSES if BEHAVIOR_ROOT in cls.consumed_roots
    }

    assert declaring == BEHAVIOR_READERS


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_a_declared_multi_label_reader_is_a_bool(cls: type) -> None:
    """A value that is not True reads per frame, so a non-bool is a misspelling."""
    declared: object = getattr(cls, "multi_label_reader", False)

    assert isinstance(declared, bool), (
        f"{cls.__name__} declares multi_label_reader = {declared!r}, not a bool."
    )


_EVERY_SPACE: frozenset[TrackSpace] = frozenset(TRACK_SPACES)
_CROP_SPACES: frozenset[TrackSpace] = frozenset({"image_px", "plane_cm"})

TRACK_SPACES_DECLARED: dict[str, frozenset[TrackSpace]] = {
    "keypoint-kinematics": _EVERY_SPACE,
    "label-statistics": _EVERY_SPACE,
    "frame-aggregate": _EVERY_SPACE,
    "sequence-aggregate": _EVERY_SPACE,
    "individual-aggregate": _EVERY_SPACE,
    "event-response": _EVERY_SPACE,
    "pair-series-correlation": _EVERY_SPACE,
    "id-tag-columns": _EVERY_SPACE,
    "sequence-tag-columns": _EVERY_SPACE,
    "label-predictions": _EVERY_SPACE,
    "arhmm": _EVERY_SPACE,
    "global-kmeans": _EVERY_SPACE,
    "global-ward": _EVERY_SPACE,
    "global-tsne": _EVERY_SPACE,
    "global-scaler": _EVERY_SPACE,
    "extract-templates": _EVERY_SPACE,
    "extract-labeled-templates": _EVERY_SPACE,
    "temporal-stack": _EVERY_SPACE,
    "individual-wavelet": _EVERY_SPACE,
    "pair-wavelet": _EVERY_SPACE,
    "derive-columns": _EVERY_SPACE,
    "track-coverage": _EVERY_SPACE,
    "body-length": _EVERY_SPACE,
    "neighbor-map": _EVERY_SPACE,
    "pose-egocentric": _EVERY_SPACE,
    "pair-world": frozenset({"world_m"}),
    "pair-posedistance-pca": _EVERY_SPACE,
    "roi-occupancy": frozenset({"image_px"}),
    "attention-target": _EVERY_SPACE,
    "evaluate-labels": _EVERY_SPACE,
    "fit-label-map": _EVERY_SPACE,
    "lightning-action": _EVERY_SPACE,
    "multi-head-classifier": _EVERY_SPACE,
    "probability-ensemble": _EVERY_SPACE,
    "sequence-classifier": _EVERY_SPACE,
    "calibrate-probabilities": _EVERY_SPACE,
    "smooth-probabilities": _EVERY_SPACE,
    "tune-threshold": _EVERY_SPACE,
    "xgboost": _EVERY_SPACE,
    "global-identity-model": _CROP_SPACES,
    "global-identity-embedding": _CROP_SPACES,
    "global-identity-dinov2-temporal": _CROP_SPACES,
    "align-views": _EVERY_SPACE,
}
"""The features that declare their track spaces, and the spaces each declares.

Every space for a feature that reads no spatial column, such as one that reads
only other features' columns, or whose computation is independent of the space,
and every space for one with a ``dimensions`` param that refuses a table of the
other kind when it runs. ``world_m`` alone for one defined on world up, which a
planar table does not have. ``image_px`` alone for one whose geometry is in the
pixels of the arena layouts. The two planar spaces for an identity model, which
fits on crops cut in pixels. Every other registered feature declares nothing and
so computes in the two 2D spaces, which is what refuses it a world-frame table.
"""


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_only_the_listed_features_declare_track_spaces(cls: type) -> None:
    slug: object = getattr(cls, "name", None)
    declared: object = getattr(cls, "track_spaces", None)
    if isinstance(slug, str) and slug in TRACK_SPACES_DECLARED:
        assert declared == TRACK_SPACES_DECLARED[slug]
    else:
        assert declared is None, (
            f"{cls.__name__} declares track_spaces = {declared!r}. Add it to "
            f"TRACK_SPACES_DECLARED with the spaces it computes in."
        )


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_a_feature_reading_no_tracks_declares_its_track_spaces(cls: type) -> None:
    """A feature that takes no tracks declares ``track_spaces``, which lists it."""
    slug: object = getattr(cls, "name", None)
    assert isinstance(slug, str)
    consumes = builtin_declaration_catalog().entries[slug].consumes
    if consumes.accepts_tracks:
        return
    assert "track_spaces" in vars(cls), (
        f"{cls.__name__} reads no tracks and declares no track_spaces. For such a "
        f"feature the declaration sets only the catalog listing, since the step "
        f"that reads the tracks is the one checked. Declare "
        f"frozenset(TRACK_SPACES) for a feature that interprets no coordinate, "
        f"and the planar set otherwise."
    )


def test_every_declared_track_space_is_a_feature_and_a_set_of_spaces() -> None:
    by_slug = {cls.name: cls for cls in FEATURE_CLASSES}
    assert TRACK_SPACES_DECLARED.keys() <= by_slug.keys()
    for slug in TRACK_SPACES_DECLARED:
        declared: object = getattr(by_slug[slug], "track_spaces", None)
        assert isinstance(declared, frozenset)
        assert declared
        assert declared <= set(TRACK_SPACES)


BANNED_IDENTITY_NAMES = frozenset(
    {"id_a", "id_b", "id_A", "id_B", "focal_id", "target_id"}
)
"""Pair spellings that used to coexist with ``id1`` / ``id2``.

Four of them, across six features, and the cost was not untidiness.
``entity_level_of`` reads identity by name, so a ``focal_id`` frame read as
carrying *no* identity and was permitted a frame-only join against an
individual-level input. ``feature_columns`` excludes only the canonical names, so
every one of these was handed to the scaler and the embedding as a measurement.
And two producers spelled the same pair differently, so a merge between them bound
each row to the wrong partner.

One spelling is what makes it a rule. This is the assertion that keeps it one.
"""


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_no_feature_writes_a_second_pair_spelling(cls: type) -> None:
    """No feature assigns a column under a retired identity name.

    Read out of the source rather than by running the feature, because most
    features need a shaped input to produce a frame at all, and the point is to
    catch the name at the moment somebody writes it.

    String literals only: a *local variable* named ``id_a`` is fine and common --
    six features enumerate their pairs that way -- so what is looked for is the
    name used as a column key.
    """
    try:
        source = textwrap.dedent(inspect.getsource(cls))
    except (OSError, TypeError):  # pragma: no cover - defensive
        pytest.skip(f"{cls.__name__} has no readable source")

    offenders = {
        node.value
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value in BANNED_IDENTITY_NAMES
    }

    assert not offenders, (
        f"{cls.__name__} names {sorted(offenders)}. A pair row is keyed by "
        f"(frame, id1, id2, perspective) -- id1 the focal, id2 the other."
    )


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_a_pair_feature_writes_perspective(cls: type) -> None:
    """A feature declaring ``emits = "pair"`` names ``perspective`` somewhere.

    A pair feature emits one row per *ordered* pair, so without ``perspective``
    its two rows per frame are the same row twice as far as any join can tell.
    Presence of the name is a weak check -- the values are asserted in
    ``tests/behavior/feature_library/test_pair_identity_convention.py``, which
    runs the producers -- but it is the one that covers every registered feature,
    including the ones that need a video or a fitted model to run.
    """
    if getattr(cls, "emits", None) != "pair":
        pytest.skip("does not declare emits = 'pair'")

    try:
        source = textwrap.dedent(inspect.getsource(cls))
    except (OSError, TypeError):  # pragma: no cover - defensive
        pytest.skip(f"{cls.__name__} has no readable source")

    assert "perspective" in source, (
        f"{cls.__name__} declares emits = 'pair' but never names 'perspective'. "
        f"Two rows of one frame that differ in nothing cannot be joined apart."
    )


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_a_declared_temporal_reach_is_a_frame_count_or_unknown(cls: type) -> None:
    """``temporal_reach`` is optional, and a feature that declares it declares a number.

    The gap check of a classifier cross-validated by blocks adds the declared
    reaches along the recipe. A feature that declares nothing is cautioned on, so
    nothing here requires one. One that does declare must give an int of at least
    0 under its default params, or ``None`` for a reach no params bound, and never
    a bool, a float or a negative count.
    """
    from mosaic.core.pipeline.graph.reach import UNDECLARED, class_reach

    if not hasattr(cls, "temporal_reach"):
        assert class_reach(cls) == UNDECLARED
        pytest.skip("declares no temporal_reach")
    declared: object = getattr(cls, "temporal_reach")  # noqa: B009
    if not callable(declared):
        assert declared is None or (
            isinstance(declared, int)
            and not isinstance(declared, bool)
            and declared >= 0
        ), f"{cls.__name__}.temporal_reach is {declared!r}"
    reach = class_reach(cls)
    assert reach != UNDECLARED
    assert reach == "unknown" or (isinstance(reach, int) and reach >= 0)


PAIR_SYMMETRY: dict[str, tuple[tuple[str, ...], bool]] = {
    "approach-avoidance": (("aa_event", "label_id"), True),
    "pair-position": (("AB_dist", "rel_heading_cos"), True),
    "pair-egocentric": (("AB_dist", "rel_heading_cos"), True),
    "pair-facing": (("distance",), True),
    "pair-interaction-filter": (
        ("interaction_end", "interaction_id", "interaction_start"),
        True,
    ),
    "pair-keypoints": ((), True),
    "pair-world": (
        ("closing_speed", "dist", "dist_xy", "heading_angle", "rel_yaw_cos"),
        True,
    ),
    "hidra": ((), True),
    "pair-series-correlation": (
        ("correlation", "n_samples", "peak_correlation"),
        True,
    ),
}
"""Each feature's symmetric columns and whether it writes both rows of every pair.

Read from the code that builds each perspective, and checked on rows in
``test_pair_symmetry.py``, or in ``test_pair_series_correlation.py`` for
``pair-series-correlation``, whose rows are per sequence. A feature left out
declares neither. A downstream ``sum`` or ``count`` reads one perspective of a
symmetric column over mirrored rows, so a change here bumps the feature's
``version``.
"""


def _symmetry(cls: type) -> tuple[tuple[str, ...], bool]:
    """The symmetric column names and the mirror flag that *cls* declares."""
    provides = declared_provides(cls)
    if provides is None:
        return (), False
    names = sorted(
        ref.name if isinstance(ref, Column) else repr(ref) for ref in provides.symmetric
    )
    return tuple(names), provides.is_mirrored


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_each_pair_feature_declares_its_symmetric_columns(cls: type) -> None:
    expected = PAIR_SYMMETRY.get(str(getattr(cls, "name", "")), ((), False))
    assert _symmetry(cls) == expected


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=FEATURE_IDS)
def test_only_pair_features_declare_symmetric_columns(cls: type) -> None:
    symmetric, mirrored = _symmetry(cls)
    if symmetric or mirrored:
        assert getattr(cls, "emits", None) == "pair"


def test_no_built_in_name_collides_with_the_definition_syntax() -> None:
    """A ``def:`` slug and its ``def.`` storage name never read as a built-in's."""
    offenders = sorted(
        cls.name
        for cls in FEATURE_CLASSES
        if any(character in cls.name for character in ":.@")
        or cls.name.startswith("def")
    )
    assert offenders == []


def _admits_float_alone(annotation: object) -> bool:
    """Whether validation turns an int given for *annotation* into a float."""
    origin: object = get_origin(annotation)
    members: tuple[object, ...] = get_args(annotation)
    if origin is Annotated:
        return _admits_float_alone(members[0])
    if isinstance(annotation, UnionType) or origin == Union:
        return int not in members and any(map(_admits_float_alone, members))
    return annotation is float


def _model_classes(annotation: object) -> Iterator[type[BaseModel]]:
    """Every model class named anywhere in *annotation*."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
    members: tuple[object, ...] = get_args(annotation)
    for member in members:
        yield from _model_classes(member)


def _int_defaults_for_float(
    model: type[BaseModel], seen: set[type[BaseModel]]
) -> list[str]:
    """The float fields of *model* and its nested models with an int default.

    A default is not validated, so it is hashed as the int it is written as,
    while the same value given by a caller is hashed as a float.
    """
    if model in seen:
        return []
    seen.add(model)
    found: list[str] = []
    for name, field in model.model_fields.items():
        default: object = (
            None
            if field.is_required()
            else field.get_default(call_default_factory=True)
        )
        if type(default) is int and _admits_float_alone(field.annotation):
            found.append(f"{model.__name__}.{name} = {default}")
        for nested in _model_classes(field.annotation):
            found.extend(_int_defaults_for_float(nested, seen))
    return found


@pytest.mark.parametrize("cls", FEATURE_CLASSES)
def test_no_float_param_has_an_int_default(cls: type) -> None:
    params: object = getattr(cls, "Params", None)
    assert isinstance(params, type) and issubclass(params, BaseModel)

    assert _int_defaults_for_float(params, set()) == []


def test_a_stub_with_an_int_default_for_a_float_fails_the_rule() -> None:
    class Nested(BaseModel):
        scale: float = 1

    class Stub(BaseModel):
        optional: float | None = 2
        named: float | str = 3
        either: float | int = 4
        counted: int = 5
        nested: Nested = Field(default_factory=Nested)

    assert _int_defaults_for_float(Stub, set()) == [
        "Stub.optional = 2",
        "Stub.named = 3",
        "Nested.scale = 1",
    ]
