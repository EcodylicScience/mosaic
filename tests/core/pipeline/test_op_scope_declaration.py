"""Every op declares its scope: its arity, its dependence and its cameras.

``scope_takes`` says how much scope an op accepts, ``scope_dependent`` whether
coverage names its output, and ``scope_camera`` whether a camera-addressed scope
narrows it. They are declared on the class rather than inferred from its params
model. The four ops that spell a scope four ways -- a required list, a singular
field, a nullable default, an absence -- gave inference four answers to one
question.
"""

import inspect
import json
from pathlib import Path

import pytest

from mosaic.core.arenas import ArenaLayout
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.params import Params
from mosaic.core.pipeline import ops
from mosaic.core.pipeline.graph.compatibility import TRACKS_DECLARATION
from mosaic.core.pipeline.graph.resolve import declaration_catalog
from mosaic.core.pipeline.ops import (
    OPS,
    SCOPE_CAMERA_VALUES,
    SCOPE_TAKES_VALUES,
    IdentityDeferred,
    Op,
    OpIdentity,
    ScopeTakes,
    describe_op,
    list_ops,
    register_op,
)
from mosaic.core.pipeline.visibility import change_directories
from mosaic.core.scope import Scope
from mosaic.tracking import register_ops
from tests.helpers import add_tracks_variant, make_dataset, minimal_op_params

register_ops()

LEGAL_VALUES = frozenset(["none", "any", "at-least-one", "exactly-one"])
"""The vocabulary, restated so widening it is a decision rather than a drift."""


class TestTheVocabulary:
    def test_the_declared_values_are_the_ones_ops_may_use(self) -> None:
        assert SCOPE_TAKES_VALUES == LEGAL_VALUES

    def test_the_declared_camera_values_are_the_ones_ops_may_use(self) -> None:
        assert SCOPE_CAMERA_VALUES == {"narrows", "refuses"}


class TestEveryOpDeclares:
    @pytest.mark.parametrize("kind", sorted(OPS))
    def test_scope_takes_is_declared_and_legal(self, kind: str) -> None:
        assert OPS[kind].scope_takes in LEGAL_VALUES

    @pytest.mark.parametrize("kind", sorted(OPS))
    def test_scope_dependent_is_declared(self, kind: str) -> None:
        assert isinstance(OPS[kind].scope_dependent, bool)

    @pytest.mark.parametrize("kind", sorted(OPS))
    def test_scope_camera_is_declared_and_legal(self, kind: str) -> None:
        assert OPS[kind].scope_camera in SCOPE_CAMERA_VALUES


class TestRegistrationRefuses:
    def test_an_op_without_scope_takes_is_refused(self) -> None:
        class Undeclared(Op[Params]):
            kind = "undeclared-scope-takes"
            category = "convert"
            domain = "tracking"
            scope_dependent = False
            scope_camera = "refuses"
            Params = Params

        with pytest.raises(TypeError, match="scope_takes"):
            _ = register_op(Undeclared)

    def test_an_op_without_scope_dependent_is_refused(self) -> None:
        class Undeclared(Op[Params]):
            kind = "undeclared-scope-dependent"
            category = "convert"
            domain = "tracking"
            scope_takes = "any"
            scope_camera = "refuses"
            Params = Params

        with pytest.raises(TypeError, match="scope_dependent"):
            _ = register_op(Undeclared)

    def test_an_illegal_scope_takes_is_refused(self) -> None:
        """A typo the annotation cannot catch, because a payload can carry one."""

        class Illegal(Op[Params]):
            kind = "illegal-scope-takes"
            category = "convert"
            domain = "tracking"
            scope_dependent = False
            scope_camera = "refuses"
            Params = Params

        # Set after the class body. Inside it the declared Literal narrows the
        # assignment and the checker rejects the typo, which is the case a
        # checker already covers. Registration is what catches the rest.
        setattr(Illegal, "scope_takes", "some")
        with pytest.raises(TypeError, match="some"):
            _ = register_op(Illegal)

    def test_an_op_without_scope_camera_is_refused(self) -> None:
        class Undeclared(Op[Params]):
            kind = "undeclared-scope-camera"
            category = "convert"
            domain = "tracking"
            scope_takes = "any"
            scope_dependent = False
            Params = Params

        with pytest.raises(TypeError, match="scope_camera"):
            _ = register_op(Undeclared)
        assert "undeclared-scope-camera" not in OPS

    def test_an_illegal_scope_camera_is_refused(self) -> None:
        class Illegal(Op[Params]):
            kind = "illegal-scope-camera"
            category = "convert"
            domain = "tracking"
            scope_takes = "any"
            scope_dependent = False
            Params = Params

        setattr(Illegal, "scope_camera", "some")
        with pytest.raises(TypeError, match="some"):
            _ = register_op(Illegal)
        assert "illegal-scope-camera" not in OPS

    def test_a_refused_op_does_not_enter_the_registry(self) -> None:
        """A refusal leaves the registry as it was."""
        assert "undeclared-scope-takes" not in OPS
        assert "undeclared-scope-dependent" not in OPS
        assert "illegal-scope-takes" not in OPS


class TestTheDeclarationsAreWhatWeIntend:
    """Pinned so a change to one is deliberate and shows in a diff."""

    def test_the_scope_free_ops(self) -> None:
        free = {kind for kind, op in OPS.items() if op.scope_takes == "none"}
        assert free == {
            "convert-labels",
            "convert-points",
            "export-sleap",
            "prepare-embedding-data",
            "prepare-training-data",
            "retire-recipes",
            "score-predictions",
            "train-pose",
            "train-points",
            "train-localizer",
            "train-sleap",
            "train-litpose",
        }

    def test_the_ops_a_recipe_plans_without_a_scope(self) -> None:
        sourced = {kind for kind, op in OPS.items() if op.entries_from_sources}
        assert sourced == {"convert-tracks"}
        assert OPS["convert-tracks"].scope_takes == "any"

    def test_the_scope_dependent_ops(self) -> None:
        dependent = {kind for kind, op in OPS.items() if op.scope_dependent}
        assert dependent == {"assign-arenas", "rebuild-lmt-events"}

    def test_the_arity_constrained_ops(self) -> None:
        assert OPS["transcode"].scope_takes == "at-least-one"
        assert OPS["export-store"].scope_takes == "exactly-one"
        assert OPS["export-joined"].scope_takes == "exactly-one"

    def test_the_ops_a_camera_narrows(self) -> None:
        narrowing = {kind for kind, op in OPS.items() if op.scope_camera == "narrows"}
        assert narrowing == {"export-store"}
        assert OPS["extract-frames"].scope_camera == "refuses"

    def test_the_ops_the_scope_gates_cover(self) -> None:
        """Pinned so the gates below cannot quietly cover more ops or fewer."""
        assert _gated_kinds() == GATED_OPS


ENTRY_SETS: tuple[list[Entry] | None, ...] = (
    None,
    [("A", "one")],
    [("A", "two"), ("B", "one")],
)
"""Three scopes over one dataset: unset, one entry, and two others."""

NARROWED_ENTRY_SETS: tuple[list[Entry] | None, ...] = ENTRY_SETS[1:]
"""The two of :data:`ENTRY_SETS` an op refusing an unset selector can take."""

SINGLE_ENTRY_SETS: tuple[list[Entry] | None, ...] = (
    [("A", "one")],
    [("A", "two")],
)
"""Two scopes an ``exactly-one`` op can receive: one entry, then another.

Reached by ``export-joined``, which is ``exactly-one`` and *can* be fed by this
dataset: its identity is the recipe alone, so it needs no store, no weights and
no ``data.yaml``. ``export-store`` is the other ``exactly-one`` op and is
skipped by the gate for want of a recording.
"""


def _entry_sets_for(scope_takes: ScopeTakes) -> tuple[list[Entry] | None, ...]:
    """The scopes the gate below asks an op declaring *scope_takes* about.

    Chosen from the declaration, so an op is only ever handed a scope its own
    declaration admits. ``check_scope_takes`` refuses the rest before any op
    body runs, in ``run_op`` and in the planner alike, so a gate handing an op
    a wider scope than it accepts tests a path production cannot reach -- and
    what gets bent to survive such a test is the op.

    An unset selector resolves to no entries and carries "every indexed entry"
    in the selector, so ``at-least-one`` and ``exactly-one`` both refuse it and
    both drop it here. ``any`` and ``none`` keep all three: an op declaring it
    reads no scope still takes the argument and can still read it, which is
    the defect this gate is here to find.

    The ``exactly-one`` branch answers for no op today -- ``export-store`` is
    the only one and :data:`OPS_THE_FIXTURE_CANNOT_FEED` skips it first -- and
    is written rather than raised because the day such an op can be fed here,
    the question it must be asked is :data:`SINGLE_ENTRY_SETS`: one entry,
    then a different one. That is the sharper form of the same question, since
    an identity moving with *which* entry was named survives a comparison
    against a wider scope.
    """
    if scope_takes == "exactly-one":
        return SINGLE_ENTRY_SETS
    if scope_takes == "at-least-one":
        return NARROWED_ENTRY_SETS
    return ENTRY_SETS


def _selector(entries: list[Entry] | None) -> Scope:
    """*entries* as the selector a caller writes.

    ``None`` gives an unset selector, which covers every indexed entry. That
    is the first member of :data:`ENTRY_SETS` and the one an op accepting it
    must name the same run under as the others.
    """
    return Scope(entries=entries)


OPS_THE_FIXTURE_CANNOT_FEED = frozenset(["export-store"])
"""Ops the dataset gate leaves out, holding no input this dataset can feed.

``export-store`` reads imgstore recordings and ``three_entry_dataset`` holds
plain videos, so ``_stores_for`` refuses every scope the op admits before an
identity exists. Fourteen of the gated ops are skipped for the same kind of reason --
no weights, no ``data.yaml``, no prediction run -- and say so through
``IdentityDeferred``, which this one cannot: nothing upstream writes a recording,
so an entry holding no store is a refusal rather than a deferral. Its invariance
is measured against a store dataset instead, by
``tests/core/media/test_store_export.py::test_two_single_entry_scopes_name_one_run``.
"""


GATED_OPS = frozenset(
    [
        "assign-identities",
        "convert-labels",
        "convert-points",
        "convert-tracks",
        "export-joined",
        "export-sleap",
        "extract-frames",
        "infer-localizer",
        "infer-points",
        "infer-pose",
        "litpose",
        "predict-frames",
        "prepare-embedding-data",
        "prepare-training-data",
        "preprocess",
        "resample-tracks",
        "retire-recipes",
        "score-predictions",
        "select-frames",
        "sleap",
        "train-litpose",
        "train-localizer",
        "train-points",
        "train-pose",
        "train-sleap",
        "transcode",
        "trex",
        "ultralytics",
    ]
)
"""The ops the dataset gate below covers.

Every op declaring independence, less the one
:data:`OPS_THE_FIXTURE_CANNOT_FEED` names. The payload gate runs over all
thirty.
"""


def _gated_kinds() -> frozenset[str]:
    """The op kinds whose declarations the gates below check.

    Two axes, and they are about different things. The population is
    selected from ``scope_dependent`` rather than from a params field name:
    reading it off a field spelled ``entries`` is the inference these
    declarations replace, and it answers wrongly for an op spelling its scope
    otherwise -- ``export-store`` spelled one ``entry``. Then the ops
    :data:`OPS_THE_FIXTURE_CANNOT_FEED` names are dropped, which is a
    statement about this dataset rather than about any declaration, and each
    is named individually so that a second one is a deliberate edit.

    ``scope_takes = "none"`` does not exclude an op. Every op takes the scope
    as an argument to ``plan_identity`` and ``run``, and one that declares it
    reads no scope can read the argument anyway. That is the same defect as a
    scoped op reading it, and the same gate finds both. The exclusion held only
    while a scope arrived through a params field a scope-free op did not
    declare.
    """
    return frozenset(
        kind
        for kind, op in OPS.items()
        if not op.scope_dependent and kind not in OPS_THE_FIXTURE_CANNOT_FEED
    )


def _op_these_gates_cover(kind: str) -> type[Op[Params]]:
    """Op *kind*, or a skip when its declaration puts it outside these gates.

    An op declaring ``scope_dependent`` claims the dependence these gates
    refuse to find. It is skipped by name rather than passed, which keeps the
    count of ops the gates exercise visible in the report. So is one this
    dataset cannot feed, under its own reason: the two exclusions are not the
    same statement.

    The population is pinned by
    :meth:`TestTheDeclarationsAreWhatWeIntend.test_the_ops_the_scope_gates_cover`,
    so a skip cannot shrink what these gates exercise.
    """
    op = OPS[kind]
    if kind in OPS_THE_FIXTURE_CANNOT_FEED:
        pytest.skip(f"{kind}: this dataset holds no input it can read")
    if kind not in _gated_kinds():
        pytest.skip(f"{kind} declares scope_dependent={op.scope_dependent}")
    return op


COVERAGE_NAMES = frozenset(["entries", "entry", "cameras", "groups", "sequences"])
"""Every spelling a coverage has worn in an op model.

A ``camera`` field is not one. It names which camera's video a run reads, a
setting that enters the run id when set, and not the entries the run covers.
A scope addresses a camera through its entry key and holds no ``camera`` of
its own.
"""


SCOPE_SHAPED_NAMES = COVERAGE_NAMES | {"overwrite"}
"""The coverage spellings plus the recompute decision.

Everything an attempt decides and a recipe does not. No op params model
declares any of them, and the two tests below pin the halves separately so a
regression names which one came back.
"""


class TestNoScopeReachesTheHashedPayload:
    """What a run covers and whether it recomputes never name the run.

    The direct leak, over **every** registered op, where the dataset gate below
    covers twenty-seven. Every op takes both as arguments and declares no
    such field, and that is why this passes for all thirty. It
    stays as the gate an op reintroducing one meets. The field would be
    ``HASH_EXCLUDE`` or the payload would name it, and a payload naming either
    gives one computation two names as soon as a caller narrows it.

    Read over the whole forbidden vocabulary rather than ``entries`` alone,
    because the spelling has differed per op and a new op is free to invent
    another one.
    """

    @pytest.mark.parametrize("kind", sorted(OPS))
    def test_no_scope_shaped_name_reaches_the_identity_payload(self, kind: str) -> None:
        params = OPS[kind].Params.model_validate(minimal_op_params(kind))
        leaked = SCOPE_SHAPED_NAMES & set(params.identity_dump())
        assert not leaked, f"{kind} hashes {sorted(leaked)}"


class TestADeclaredIndependenceHoldsAgainstTheDataset:
    """``scope_dependent = False`` names one run whatever the scope covers.

    The indirect leak, which the payload check cannot see. ``assign-arenas``
    has that shape. Its scope selects the layouts it reads and their digests
    enter its run identifier, while its params payload holds no scope at all.

    Partial today, and prospective. Twenty-eight ops declare independence,
    twenty-seven of them are gated here, and this dataset lets thirteen answer:
    ``extract-frames``, ``trex``, ``export-joined``, ``convert-tracks``,
    ``convert-labels``, ``select-frames``, ``prepare-embedding-data``,
    ``assign-identities``, ``resample-tracks`` and ``retire-recipes``, pure
    functions of their params,
    ``predict-frames``, whose identity reads nothing from disk for one model
    reference, and ``transcode`` and ``preprocess``, whose identity is their
    recipe and which read the dataset only for refusals that answer the same way
    for every entry set. The other fourteen defer, each deferral recorded as a
    skip stating the reason the op gave: a training op has no data.yaml here, an
    inference op no weights, and ``score-predictions`` no prediction run. It
    proves nothing the payload check does not, and it grows as the fixture gains
    those artifacts.

    Whole :class:`OpIdentity` values are compared. ``run_id`` alone leaves a
    ``tracks_variant`` free to move with the scope, which mints one variant
    directory for two coverages.
    """

    @pytest.mark.parametrize("kind", sorted(OPS))
    def test_the_identity_is_unchanged_across_entry_sets(
        self, kind: str, three_entry_dataset: Dataset
    ) -> None:
        op = _op_these_gates_cover(kind)
        identities: set[OpIdentity] = set()
        deferred: dict[str, str] = {}
        params = op.Params.model_validate(minimal_op_params(kind))
        entry_sets = _entry_sets_for(op.scope_takes)
        for entries in entry_sets:
            scope = three_entry_dataset.resolve_scope(_selector(entries))
            try:
                identities.add(op().plan_identity(three_entry_dataset, params, scope))
            except IdentityDeferred as exc:
                deferred[repr(entries)] = exc.because
        if len(deferred) == len(entry_sets):
            reasons = "; ".join(sorted(set(deferred.values())))
            pytest.skip(f"{kind} defers its identity: {reasons}")
        if deferred:
            scopes = "; ".join(
                f"{entries} ({because})"
                for entries, because in sorted(deferred.items())
            )
            message = (
                f"{kind} declares scope_dependent = False, defers its identity "
                f"for {scopes}, and answers for the other scopes. Deferring "
                f"under one coverage and answering under another is a "
                f"dependence on the scope."
            )
            pytest.fail(message)
        assert len(identities) == 1


class TestTheIndirectPathIsMeasured:
    """``assign-arenas`` reaches its run id from the scope off-payload.

    Its params hold no scope term the payload check can see. The scope selects
    the layouts that the run reads, and their digests enter the run identifier.
    The tracks variant names the recipe and does not move.

    The parametrized gate above cannot reach this shape, because a dataset with
    no tracks defers the identity before the scope is read. This measures it
    against a dataset holding two layouts, and ties the declaration to the
    measurement.
    """

    def test_two_scopes_over_two_layouts_name_two_runs_of_one_variant(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path / "arenas")
        add_tracks_variant(
            dataset, "trex.0.1-aaaaaaaaaa", "one", "two", std_format="mosaic_v1"
        )
        for sequence, split in (("one", 50), ("two", 60)):
            layout = ArenaLayout.grid(xs=(0, split), ys=(0, 50), capacity=None)
            _ = dataset.set_arena_layout(layout, group="", sequence=sequence)
        op = OPS["assign-arenas"]
        params = op.Params.model_validate(
            {"source_tracks_run_id": "trex.0.1-aaaaaaaaaa"}
        )

        def identity_over(sequence: str) -> OpIdentity:
            entries: list[Entry] = [("", sequence)]
            return op().plan_identity(
                dataset, params, dataset.resolve_scope(_selector(entries))
            )

        first, second = identity_over("one"), identity_over("two")
        assert first.run_id != second.run_id
        assert first.tracks_variant == second.tracks_variant
        # The one line tying a measured behavior to a declared value. The pinned
        # sets above compare a declaration with a declaration.
        assert op.scope_dependent


class TestPublished:
    """Every declaration reaches a client that reads an op without running it."""

    def test_list_ops_carries_both_declarations(self) -> None:
        rows = {row["kind"]: row for row in list_ops()}
        assert rows["resample-tracks"]["scope_takes"] == "any"
        assert rows["resample-tracks"]["scope_dependent"] is False
        assert rows["train-pose"]["scope_takes"] == "none"
        assert rows["train-pose"]["scope_dependent"] is False

    def test_describe_op_carries_both_declarations(self) -> None:
        assert describe_op("resample-tracks")["scope_dependent"] is False
        described = describe_op("export-store")
        assert described["scope_takes"] == "exactly-one"
        assert described["scope_dependent"] is False

    def test_list_ops_and_describe_op_carry_scope_camera(self) -> None:
        rows = {row["kind"]: row for row in list_ops()}
        assert rows["export-store"]["scope_camera"] == "narrows"
        assert rows["extract-frames"]["scope_camera"] == "refuses"
        assert describe_op("export-store")["scope_camera"] == "narrows"

    def test_list_ops_carries_the_model_reference(self) -> None:
        rows = {row["kind"]: row for row in list_ops()}
        assert rows["ultralytics"]["model_reference"] == {
            "field": "model_path",
            "kinds": ["train-pose"],
            "many": False,
        }
        assert rows["transcode"]["model_reference"] is None

    def test_describe_op_carries_the_model_reference(self) -> None:
        assert describe_op("ultralytics")["model_reference"] == {
            "field": "model_path",
            "kinds": ["train-pose"],
            "many": False,
        }
        assert describe_op("sleap")["model_reference"] == {
            "field": "model_paths",
            "kinds": ["train-sleap", "export-sleap"],
            "many": True,
        }
        assert describe_op("transcode")["model_reference"] is None

    def test_both_surfaces_publish_the_same_row(self) -> None:
        """A listing row is a description without its params schema."""
        for row in list_ops():
            described = describe_op(str(row["kind"]))
            assert {key: described[key] for key in row} == row

    def test_no_declaration_reaches_the_params_schema(self) -> None:
        """A client drawing controls from the schema must not draw a declaration.

        Read over the whole rendered document rather than its top-level
        properties, which covers a nested appearance too.
        """
        rendered = json.dumps(describe_op("transcode")["params_schema"], default=str)
        assert "scope_takes" not in rendered
        assert "scope_dependent" not in rendered
        assert "target" in rendered, "the settings are published"
        tracker = json.dumps(describe_op("ultralytics")["params_schema"], default=str)
        assert "model_reference" not in tracker
        assert "model_path" in tracker, "the field it names is published"

    def test_no_op_declares_a_coverage_field(self) -> None:
        """A client draws its controls from these fields, and a coverage is not one.

        Which entries a run covers is an argument to the run. No op params
        model declares a coverage under any spelling the thirty have used,
        and the published schema is generated from these fields.
        """
        declaring = {
            kind for kind in OPS if COVERAGE_NAMES & set(OPS[kind].Params.model_fields)
        }
        assert declaring == set()

    def test_no_op_params_model_declares_overwrite(self) -> None:
        """Op params are settings. Whether to recompute arrives beside them.

        Two attempts differing only in whether they redo the work are one
        recipe. Every op takes the decision as the ``overwrite`` argument
        :meth:`~mosaic.core.pipeline.ops.Op.run` receives, whose name and
        position :class:`TestOpInterface` pins for all thirty.

        That a body reads it is measured per op, in both directions, wherever
        an op has a reuse gate: the five training ops and ``convert-points`` in
        ``tests/tracking/ops/test_training_reuse.py``,
        ``tests/tracking/sleap/test_train_sleap.py`` and
        ``tests/tracking/litpose/test_train_litpose.py``, ``transcode`` and
        ``export-store`` in their suites, ``predict-frames`` in
        ``tests/tracking/ops/test_predict_frames_op.py``, and ``extract-frames`` in
        ``tests/tracking/frame_extraction/test_frame_extraction.py``, where the
        argument answers a refusal instead of a recompute.
        """
        declaring = {
            kind for kind in OPS if "overwrite" in OPS[kind].Params.model_fields
        }
        assert declaring == set()

    def test_the_declaration_catalog_carries_them(self) -> None:
        """A canvas refuses a wire with no dataset and reads them here."""
        catalog = declaration_catalog()
        assert catalog.entries["transcode"].scope_takes == "at-least-one"
        assert catalog.entries["transcode"].scope_dependent is False
        assert catalog.entries["resample-tracks"].scope_dependent is False
        assert catalog.entries["assign-arenas"].scope_dependent is True
        assert catalog.entries["export-store"].scope_camera == "narrows"

    def test_a_feature_declaration_takes_neither(self) -> None:
        """No feature refuses a scope, and one legal value teaches nothing."""
        catalog = declaration_catalog()
        assert catalog.entries["speed-angvel"].scope_takes == ""
        assert catalog.entries["speed-angvel"].scope_camera == ""

    def test_the_tracks_declaration_takes_neither(self) -> None:
        """The dataset's tracks are a producer rather than a step."""
        assert TRACKS_DECLARATION.scope_takes == ""
        assert TRACKS_DECLARATION.scope_camera == ""
        assert TRACKS_DECLARATION.scope_dependent is False


class _Planned(Exception):
    """Raised by the replaced ``target``, so that no attempt starts."""


@pytest.mark.parametrize("track", [True, False])
def test_run_op_plans_with_directory_changes_allowed_for_a_tracked_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, track: bool
) -> None:
    """The scope and the target are read before the attempt opens, and may wait."""
    ds = make_dataset(tmp_path)
    permitted: list[bool] = []
    resolve = ops.resolve_op_scope

    def noted_scope(
        dataset: Dataset, op_cls: type[Op[Params]], scope: Scope | None
    ) -> object:
        permitted.append(change_directories([dataset.base_dir]))
        return resolve(dataset, op_cls, scope)

    def noted_target(self: Op[Params], params: Params, scope: object) -> str:
        permitted.append(change_directories([ds.base_dir]))
        raise _Planned

    monkeypatch.setattr(ops, "resolve_op_scope", noted_scope)
    monkeypatch.setattr(OPS["convert-tracks"], "target", noted_target)

    with pytest.raises(_Planned):
        _ = ops.run_op(
            ds, "convert-tracks", minimal_op_params("convert-tracks"), track=track
        )

    assert permitted == [track, track]


class TestOpInterface:
    """Every op takes its coverage and its recompute decision as arguments.

    A recipe states settings. Which entries a run covers and whether it
    recomputes belong to the attempt, and the signature is the one place that
    states it for every registered op at once.
    """

    @pytest.mark.parametrize("kind", sorted(OPS))
    def test_run_takes_scope_and_overwrite(self, kind: str) -> None:
        parameters = list(inspect.signature(OPS[kind].run).parameters)
        assert parameters == ["self", "ds", "params", "scope", "overwrite", "ctx"]

    @pytest.mark.parametrize("kind", sorted(OPS))
    def test_plan_identity_takes_scope(self, kind: str) -> None:
        parameters = list(inspect.signature(OPS[kind].plan_identity).parameters)
        assert parameters[:4] == ["self", "ds", "params", "scope"]

    @pytest.mark.parametrize("kind", sorted(OPS))
    def test_plan_identity_keeps_require_data(self, kind: str) -> None:
        """An override that drops it raises TypeError where a run body passes it.

        Five run bodies call ``plan_identity(..., require_data=False)``.
        Only basedpyright catches an override that omits the parameter, and
        CI does not gate basedpyright.
        """
        parameter = inspect.signature(OPS[kind].plan_identity).parameters[
            "require_data"
        ]
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is True

    @pytest.mark.parametrize("kind", sorted(OPS))
    def test_target_takes_scope(self, kind: str) -> None:
        parameters = list(inspect.signature(OPS[kind].target).parameters)
        assert parameters == ["self", "params", "scope"]
