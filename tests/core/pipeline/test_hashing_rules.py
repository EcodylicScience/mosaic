"""Rule-level checks for the hashing and data-consistency contract.

One test per independently checkable rule from the reference document. These are
cheap invariants that hold (or should hold) across the whole registry, as distinct
from the literal-identifier pinning in ``test_feature_run_id_golden.py`` and the
end-to-end scenarios in ``test_hashing_workflows.py``. The serialization of index
writes, rule P7, is in ``test_index_lock_serialization.py``.
"""

from __future__ import annotations

import ast
import csv
import json
import inspect
import textwrap
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

from mosaic.behavior.feature_library import FEATURES
from mosaic.cli._features import build_feature
from mosaic.core.dataset import Dataset
from mosaic.core.filter_bounds import TimeWindow
from mosaic.core.pipeline._utils import (
    ResolvedScope,
    hash_params,
    identity_ready,
    json_ready,
)
from mosaic.core.pipeline.identity_scheme import (
    FEATURE_IDENTITY_SCHEME,
    MARKER_NAME,
    SUMMARY_JOIN_SCHEME,
    TAG_DEFINITIONS_SCHEME,
    read_identity_scheme,
    summary_join_pending,
    summary_join_unmarked,
)
from mosaic.core.pipeline.index import (
    FeatureIndexRow,
    feature_index,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.manifest import build_manifest
from mosaic.core.pipeline.pipeline import FeatureStep, Pipeline
from mosaic.core.pipeline.run import (
    MissingConsumedRootsDeclaration,
    MissingScopeDeclaration,
    compute_run_id,
)
from mosaic.core.scope import Scope
from tests.helpers import run_fresh

PIPELINE_DIR = Path(inspect.getfile(compute_run_id)).parent


# --- P2f: a global feature's fit source is reachable from its identity --------


def _fit_reads_its_stream(cls: type) -> bool | None:
    """Does ``cls.fit`` load its ``inputs`` parameter anywhere in its body?

    Returns None when there is no inspectable ``fit`` (no source, or no
    parameter beyond ``self``). A feature whose ``fit`` merely accepts the
    stream to satisfy the protocol -- ``xgboost`` -- reads its
    training data from params instead and correctly answers False.
    """
    fit = getattr(cls, "fit", None)
    if fit is None:
        return None
    try:
        source = textwrap.dedent(inspect.getsource(fit))
    except (OSError, TypeError):
        return None
    node = ast.parse(source).body[0]
    if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        return None
    positional = [a.arg for a in node.args.args if a.arg != "self"]
    if not positional:
        return False
    stream = positional[0]
    return any(
        isinstance(sub, ast.Name) and sub.id == stream and isinstance(sub.ctx, ast.Load)
        for sub in ast.walk(node)
    )


def _fit_set_violations(classes: Iterable[type]) -> list[str]:
    """Name the features whose stream-reading ``fit`` has no sound identity.

    A feature whose ``fit`` reads its stream either hashes the scope (the scope is
    its training set), or declares ``fit_set_pinned_by``: the name of the ``Params``
    field, or ``"inputs"``, that fixes the training set outside the request scope.
    A feature that fixes its training set that way must not also hash the scope.
    """
    violations: list[str] = []
    for cls in classes:
        label = str(getattr(cls, "name", cls.__name__))
        pinned_by = getattr(cls, "fit_set_pinned_by", None)
        scope_dependent = getattr(cls, "scope_dependent", False) is True
        if pinned_by is not None:
            params = getattr(cls, "Params", None)
            fields = getattr(params, "model_fields", {})
            if scope_dependent:
                violations.append(f"{label}: pins its fit set and hashes the scope")
            elif pinned_by != "inputs" and pinned_by not in fields:
                violations.append(
                    f"{label}: fit_set_pinned_by {pinned_by!r} is no param"
                )
            continue
        if _fit_reads_its_stream(cls) is True and not scope_dependent:
            violations.append(f"{label}: reads its stream and declares neither")
    return violations


def test_stream_fitting_features_declare_scope_dependent() -> None:
    """P2f: if ``fit()`` consumes its stream, the scope is the training set.

    A feature that fits from the ambient ``InputStream`` and does not declare
    ``scope_dependent`` gets one identifier for every training set, so a run over
    a wider scope silently reuses a model fitted on the narrower one. The one
    exemption is a feature whose training set is fixed by something its identity
    already hashes: it declares ``fit_set_pinned_by``, naming that param.
    """
    violations = _fit_set_violations(FEATURES.values())
    assert not violations, (
        "features fit from their input stream and neither declare "
        f"scope_dependent = True nor fit_set_pinned_by: {sorted(violations)}"
    )


def test_a_pinned_fit_set_is_the_only_exemption_from_scope_dependent() -> None:
    """The check refuses an undeclared stream fitter and a bad marker."""

    class _Params:
        model_fields = {"templates": None}

    class _Undeclared:
        name = "undeclared"
        scope_dependent = False

        def fit(self, inputs: object) -> None:
            _ = inputs

    class _Pinned(_Undeclared):
        name = "pinned"
        Params = _Params
        fit_set_pinned_by = "templates"

    class _PinnedByNothing(_Pinned):
        name = "pinned-by-nothing"
        fit_set_pinned_by = "scope"

    class _PinnedAndHashing(_Pinned):
        name = "pinned-and-hashing"
        scope_dependent = True

    assert _fit_set_violations([_Pinned]) == []
    assert len(_fit_set_violations([_Undeclared])) == 1
    assert len(_fit_set_violations([_PinnedByNothing])) == 1
    assert len(_fit_set_violations([_PinnedAndHashing])) == 1


def test_only_stream_fitters_with_a_pinned_fit_set_are_scope_free_fitters() -> None:
    """A feature that declares ``fit_set_pinned_by`` also declares ``fits``."""
    unfit = [
        name
        for name, cls in FEATURES.items()
        if getattr(cls, "fit_set_pinned_by", None) is not None
        and getattr(cls, "fits", False) is not True
    ]
    assert not unfit, f"pinned fit set without fits = True: {sorted(unfit)}"


def test_every_feature_declares_scope_dependent() -> None:
    """``compute_run_id`` reads the attribute directly; absence is a hard crash."""
    missing = [
        str(getattr(cls, "name", cls.__name__))
        for cls in FEATURES.values()
        if not hasattr(cls, "scope_dependent")
    ]
    assert not missing, (
        f"features with no scope_dependent declaration: {sorted(missing)}"
    )


def test_every_feature_declares_consumed_roots() -> None:
    """The mechanical mirror of the scope-declaration sweep, one field over."""
    missing = [
        str(getattr(cls, "name", cls.__name__))
        for cls in FEATURES.values()
        if not hasattr(cls, "consumed_roots")
    ]
    assert not missing, (
        f"features with no consumed_roots declaration: {sorted(missing)}"
    )


# Names a feature calls to reach media past its inputs. Closed, and therefore
# incomplete by construction -- a new accessor is a one-line addition on the
# commit that introduces it, and until then this check cannot see it. Stated
# rather than implied, exactly as ``_fit_reads_its_stream`` admits its own limits.
_MEDIA_ACCESSORS = (
    "resolve_media",
    "resolve_media_scope",
    "media_scope",
    "MultiVideoReader",
    "open_frame_reader",
    "sequence_video",
)


def test_features_that_open_video_declare_media_raw() -> None:
    """A feature that reads video says which root it read.

    Not a style rule. ``egocentric-crop`` concatenates a sequence's videos
    through ``MultiVideoReader``, so reordering them changes its pixels -- and
    the per-entry delete set reads this declaration, so an undeclared
    reader is a stale crop nothing deletes.

    Name-based and therefore imperfect: it cannot see a path carried in through
    params, and it would miss an accessor not in the list above. It fails closed
    on the ones that exist, which is what catches the *next* video feature.
    """
    violations: list[str] = []
    for cls in FEATURES.values():
        try:
            source = inspect.getsource(cls)
        except (OSError, TypeError):
            continue
        if not any(accessor in source for accessor in _MEDIA_ACCESSORS):
            continue
        if "media_raw" not in getattr(cls, "consumed_roots", ()):
            violations.append(str(getattr(cls, "name", cls.__name__)))
    assert not violations, (
        f"features read media but do not declare consumed_roots = "
        f"('media_raw',): {sorted(violations)}"
    )


def test_missing_consumed_roots_declaration_names_the_feature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The error says what to declare, not merely that something is absent.

    Against a real registered feature with the declaration removed, like its
    ``scope_dependent`` sibling, so the message is the one a genuinely undeclared
    feature would produce.
    """
    feature = build_feature("speed-angvel", None, None)
    monkeypatch.delattr(type(feature), "consumed_roots")

    with pytest.raises(MissingConsumedRootsDeclaration, match="speed-angvel"):
        _ = compute_run_id(feature, None, None, ResolvedScope())


def test_missing_scope_declaration_names_the_feature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The absence is reported as a named error, not a bare AttributeError.

    Exercised against a real registered feature with the declaration removed,
    rather than a stand-in, so the message is the one a genuinely undeclared
    feature would produce. The message has to identify the feature from a
    traceback alone.
    """
    feature = build_feature("speed-angvel", None, None)
    monkeypatch.delattr(type(feature), "scope_dependent")

    with pytest.raises(MissingScopeDeclaration, match="speed-angvel"):
        _ = compute_run_id(feature, None, None, ResolvedScope())


# --- a time window enters identity as seconds ---------------------------------


def test_an_open_time_window_leaves_identity_alone() -> None:
    feature = build_feature("speed-angvel", None, None)
    plain, _ = compute_run_id(feature, None, None, ResolvedScope())
    open_window, _ = compute_run_id(
        feature, None, None, ResolvedScope(), time_window=TimeWindow()
    )
    assert open_window == plain


def test_a_time_window_changes_identity_by_its_seconds() -> None:
    feature = build_feature("speed-angvel", None, None)

    def run_id(window: TimeWindow) -> str:
        return compute_run_id(feature, None, None, ResolvedScope(), time_window=window)[
            0
        ]

    assert run_id(TimeWindow(start=300.0)) != run_id(TimeWindow())
    assert run_id(TimeWindow(start=300.0)) != run_id(TimeWindow(end=300.0))
    assert run_id(TimeWindow(start=300.0)) != run_id(TimeWindow(start=301.0))
    assert run_id(TimeWindow(start=300)) == run_id(TimeWindow(start=300.0))


def test_a_time_window_is_not_a_frame_range() -> None:
    feature = build_feature("speed-angvel", None, None)
    by_time, _ = compute_run_id(
        feature, None, None, ResolvedScope(), time_window=TimeWindow(start=1.0)
    )
    by_frame, _ = compute_run_id(feature, 30, None, ResolvedScope())
    assert by_time != by_frame


# --- P2d: scope enters identity only for global features ----------------------


def test_scope_free_feature_identity_ignores_scope() -> None:
    """A per-frame feature computes S from S, so a subset and the full set match."""
    feature = build_feature("speed-angvel", None, None)
    narrow, _ = compute_run_id(feature, None, None, ResolvedScope(entries={("", "a")}))
    wide, _ = compute_run_id(
        feature, None, None, ResolvedScope(entries={("", "a"), ("", "b")})
    )
    assert narrow == wide


def test_scope_dependent_feature_identity_tracks_scope() -> None:
    """A scope-dependent feature fitted on more sequences is a different artifact."""
    feature = build_feature("arhmm", [{"feature": "pair-wavelet"}], None)
    narrow, _ = compute_run_id(feature, None, None, ResolvedScope(entries={("", "a")}))
    wide, _ = compute_run_id(
        feature, None, None, ResolvedScope(entries={("", "a"), ("", "b")})
    )
    assert narrow != wide


_ONE_ENTRY_SET_ASKED_FIVE_WAYS: Final[tuple[Scope, ...]] = (
    Scope(),
    Scope(entries=[("", "a"), ("", "b")]),
    Scope(entries=[("", "b"), ("", "a")]),
    Scope(groups=[""]),
    Scope(sequences=["a", "b"]),
)
"""Five selectors that resolve to the entries ``{("", "a"), ("", "b")}``."""


@pytest.mark.parametrize(
    ("name", "inputs"),
    [("speed-angvel", None), ("arhmm", [{"feature": "pair-wavelet"}])],
)
def test_the_selector_is_not_a_term_of_any_run_identifier(
    name: str, inputs: list[dict[str, str]] | None
) -> None:
    """Identity is a function of what a run resolved to, never of how it was asked.

    A ``ResolvedScope`` carries the selector beside the entries, and no term of
    the payload reads it. One entry set asked for five ways is one run, for a
    scope-free feature and a scope-dependent one alike. The scope-dependent case
    is the sharper one, being the only feature flavor whose payload holds a
    scope term at all.
    """
    feature = build_feature(name, inputs, None)
    entries = {("", "a"), ("", "b")}

    minted = {
        compute_run_id(
            feature, None, None, ResolvedScope(entries=entries, selector=selector)
        )[0]
        for selector in _ONE_ENTRY_SET_ASKED_FIVE_WAYS
    }

    assert len(minted) == 1, f"{name} minted {len(minted)} identifiers for one scope"


# --- P2: the digest itself ----------------------------------------------------


_SET_PAYLOAD_PROBE = (
    "from mosaic.core.pipeline._utils import hash_params; "
    "print(hash_params({'k': {'alpha','beta','gamma','delta','epsilon','zeta'}}))"
)


def _digest_under_hash_seed(seed: str) -> str:
    return run_fresh(
        _SET_PAYLOAD_PROBE, env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin"}
    )


def test_set_valued_identity_term_is_process_stable() -> None:
    """A collection in identity must be ordered before hashing.

    Latent today -- no ``Params`` field is set-typed and ``compute_run_id`` sorts
    ``scope.entries`` explicitly -- but the composition hashes and consumed-root
    records add exactly this shape of term.
    """
    digests = {_digest_under_hash_seed(seed) for seed in ("0", "1", "2")}
    assert len(digests) == 1, f"digest varies with PYTHONHASHSEED: {sorted(digests)}"


def test_sequence_order_is_preserved_not_sorted() -> None:
    """Ordering sets must not become ordering everything.

    Sequence order is semantic wherever identity hashes it -- ``Inputs`` is a
    tuple, ``_frame_range`` is ``[start, end]`` -- so two differently ordered
    lists are two different recipes and must not collapse to one digest.
    """
    assert hash_params({"k": [1, 2, 3]}) != hash_params({"k": [3, 2, 1]})
    assert hash_params({"k": (1, 2)}) != hash_params({"k": (2, 1)})
    # ...while two spellings of one set are one recipe.
    assert hash_params({"k": {1, 2, 3}}) == hash_params({"k": {3, 2, 1}})


def test_unrecognized_type_in_identity_raises() -> None:
    """A uid or composition hash carried as an object must not hash to a constant.

    The object must be a plain class. A dataclass is *recognized* -- converted
    through ``dataclasses.asdict`` before the fallback is reached -- and that
    conversion is lossless and deterministic, so it is correct behaviour rather
    than the defect. ``ResolvedScope`` and ``FeatureMeta`` are themselves
    dataclasses.
    """

    class Opaque:
        def __init__(self, value: int) -> None:
            self.value = value

    with pytest.raises(TypeError):
        _ = identity_ready(Opaque(1))


def test_a_dataclass_is_converted_rather_than_rejected() -> None:
    """The strict serializer rejects the unrepresentable, not the unfamiliar."""

    @dataclass
    class Point:
        x: int
        y: int

    assert identity_ready(Point(1, 2)) == {"x": 1, "y": 2}


def test_provenance_serialization_still_degrades() -> None:
    """``json_ready`` keeps the lossy behaviour its callers depend on.

    ``params.json`` and the two ``run_params.json`` writers record what ran on a
    best-effort basis inside ``try/except``. Raising there would turn a lossy
    record into a missing one, which is worse: nothing reads these to make a
    decision, and 0.4's scheme marker is about to live beside one.
    """

    class Opaque:
        pass

    assert json_ready(Opaque()) == "<Opaque>"


def test_distinct_payloads_have_distinct_digests() -> None:
    """The baseline that the payload-identity tests above rest on."""
    assert hash_params({"a": 1}) != hash_params({"a": 2})


# --- P2e: the identity payload is built in exactly one place ------------------


def _files_building_an_identity_payload() -> set[str]:
    """Pipeline modules containing a dict literal keyed ``_params`` + ``_inputs``."""
    found: set[str] = set()
    for path in sorted(PIPELINE_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            keys = {k.value for k in node.keys if isinstance(k, ast.Constant)}
            if {"_params", "_inputs"} <= keys:
                found.add(path.name)
    return found


def test_identity_payload_is_built_in_one_module() -> None:
    """P2e: one function builds the payload; no caller reconstructs it.

    ``run.py`` legitimately holds two such literals -- the hash payload and the
    ``params.json`` save payload -- so this checks the set of *modules*, not the
    count of literals.
    """
    assert _files_building_an_identity_payload() == {"run.py"}


def test_chain_runner_predicts_what_run_feature_computes(
    scenario_dataset: Dataset,
) -> None:
    """P2e, behaviourally: the prediction equals the identifier, not just the code.

    ``test_identity_payload_is_built_in_one_module`` is a structural check --
    it passes the moment the duplicated dict literal is deleted, whether or not
    the surviving call site resolves its scope the same way. This asserts the
    value, over a scope-dependent feature, where getting the scope term wrong
    is what would show.

    The prediction is load-bearing for execution: when the predicted directory
    reads complete, ``Pipeline.run`` skips ``run_feature`` and pins the
    predicted identifier into the next step's inputs.
    """
    pipeline = Pipeline()
    _ = pipeline.add(FeatureStep("pca", FEATURES["PairPoseDistancePCA"], None))
    predicted = pipeline._resolve_step_cache(scenario_dataset)[0]["expected_run_id"]

    feature = build_feature("pair-posedistance-pca", None, None)
    _, scope = build_manifest(scenario_dataset, feature.inputs)
    computed, _ = compute_run_id(feature, None, None, scope)

    assert feature.scope_dependent, "fixture must exercise the scope term"
    assert scope.entries, "fixture must resolve a non-empty scope"
    assert predicted == computed


def test_chain_runner_prediction_honours_the_tracks_selector(tmp_path: Path) -> None:
    """The selector must reach *both* halves of the chain runner or neither.

    Execution splats ``run_kwargs`` into ``run_feature``, so a ``tracks_run_id``
    there takes effect whether or not prediction knows about it. Prediction reads
    keys by name. Left unread, the two would hash different ``_tracks`` terms:
    ``status()`` would report a step permanently not-cached, and
    ``clean(dry_run=False)`` -- whose keep set is the identifiers it predicted --
    would delete the directory ``run()`` had just written.
    """
    from mosaic.core.dataset import new_dataset_manifest

    from tests.helpers import add_tracks_variant

    manifest = new_dataset_manifest(name="pinned", base_dir=tmp_path / "dataset")
    dataset = Dataset(manifest_path=manifest).load(ensure_roots=True)
    variant = "convert-trex_npz.0.1-aaaaaaaaaa"
    add_tracks_variant(dataset, variant, "seq_a", "seq_b")
    add_tracks_variant(dataset, "trex.0.1-bbbbbbbbbb", "seq_a", "seq_b")

    pipeline = Pipeline()
    _ = pipeline.add(
        FeatureStep(
            "pca",
            FEATURES["PairPoseDistancePCA"],
            None,
            run_kwargs={"tracks_run_id": variant},
        )
    )
    predicted = pipeline._resolve_step_cache(dataset)[0]["expected_run_id"]

    executed = dataset.run_feature(
        build_feature("pair-posedistance-pca", None, None), tracks_run_id=variant
    )
    assert predicted == executed.run_id

    # And the second run reads cached, which is what proves the *universe* was
    # narrowed to the pinned variant too: measured against the whole index the
    # step would look permanently incomplete.
    assert pipeline._resolve_step_cache(dataset)[0]["cached"]


def test_cold_chain_predicts_what_it_executes(scenario_dataset: Dataset) -> None:
    """The preview of a cold chain names the directories that execution produces.

    The preview pins the prediction for an uncached upstream into the
    downstream step's inputs, as execution does. Hashing
    ``Result(run_id=None)`` instead would predict directories that execution
    does not produce.

    ``TemporalStackingFeature`` is the registry key; the earlier spelling of
    this test asked for ``"TemporalStack"`` and died on a ``KeyError`` before
    reaching an assertion -- which its ``xfail`` then reported as expected
    failure. A strict xfail proves a test fails, not that it fails for the
    stated reason.
    """
    pipeline = Pipeline()
    _ = pipeline.add(FeatureStep("speed", FEATURES["SpeedAngvel"], None))
    _ = pipeline.add(
        FeatureStep(
            "stack", FEATURES["TemporalStackingFeature"], None, input_names=["speed"]
        )
    )

    predicted = pipeline._resolve_step_cache(scenario_dataset)[1]["expected_run_id"]

    # What the same step computes once its upstream is a concrete reference.
    upstream_feature = build_feature("speed-angvel", None, None)
    upstream_id, _ = compute_run_id(upstream_feature, None, None, ResolvedScope())
    executed_feature = build_feature(
        "temporal-stack",
        [{"feature": "speed-angvel__from__tracks", "run_id": upstream_id}],
        None,
    )
    executed, _ = compute_run_id(executed_feature, None, None, ResolvedScope())

    assert predicted == executed


def test_a_prediction_survives_an_upstream_that_holds_only_older_runs(
    scenario_dataset: Dataset,
) -> None:
    """``status()`` must not raise on the ordinary post-params-change state.

    Pinning the prediction unconditionally means a downstream step resolves an
    upstream ``run_id`` the index does not hold, which is what an upstream whose
    params changed since it last ran always looks like. ``IndexCSV.read`` raises
    for an absent run and ``_resolve_step_cache`` is deliberately unguarded past
    construction, so without the ``on_missing_run="empty"`` policy this would
    propagate out of a preview.

    The upstream index is written directly rather than produced by a run: the
    state under test is "the index exists and holds some *other* run", and
    building it by hand says so without depending on a feature that computes on
    the synthetic fixture.
    """
    upstream = "speed-angvel__from__tracks"
    index = feature_index(feature_index_path(scenario_dataset, upstream))
    index.append(
        [
            FeatureIndexRow(
                abs_path=Path("seq_a.parquet"),
                run_id="0.1-0000000000",
                feature=upstream,
                version="0.1",
                group="",
                sequence="seq_a",
                params_hash="0000000000",
                n_rows=3,
            )
        ]
    )

    pipeline = Pipeline()
    _ = pipeline.add(FeatureStep("speed", FEATURES["SpeedAngvel"], None))
    _ = pipeline.add(
        FeatureStep(
            "stack", FEATURES["TemporalStackingFeature"], None, input_names=["speed"]
        )
    )

    resolved = pipeline._resolve_step_cache(scenario_dataset)

    assert resolved[0]["expected_run_id"] != "0.1-0000000000"
    assert resolved[1]["expected_run_id"] is not None
    assert resolved[1]["cached"] is False


def test_a_cold_scope_dependent_step_predicts_its_scope(
    scenario_dataset: Dataset,
) -> None:
    """A step whose identity covers its scope predicts it before anything runs.

    Long the one residual in this walk, and long unowned. Its scope came from a
    manifest built over the upstream's index, and on a cold dataset that index
    does not exist -- so the entry term predicted empty while execution hashed
    the real entries, and the identifier named a directory nothing would write.

    Closing it needed no propagation mechanism, which is why it stayed open
    under a description that made it sound expensive. The scope term is the
    sorted entry names plus, for a feature declaring source roots, a per-entry
    composition digest; every ``scope_dependent`` feature declares none, and
    where roots *are* declared the compositions come from source roots that
    exist before any of this runs. So the entry set a step will see was
    knowable all along: it is the ``target`` this walk already computed for the
    completeness check.

    Asserted against what execution *would* hash rather than by running the
    chain, because the synthetic fixture carries no pose columns -- and a test
    that dies before its assertion proves nothing either way.
    """
    pipeline = Pipeline()
    _ = pipeline.add(FeatureStep("speed", FEATURES["SpeedAngvel"], None))
    _ = pipeline.add(
        FeatureStep("pca", FEATURES["PairPoseDistancePCA"], None, input_names=["speed"])
    )
    resolved = pipeline._resolve_step_cache(scenario_dataset)

    downstream = build_feature(
        "pair-posedistance-pca",
        [
            {
                "feature": "speed-angvel__from__tracks",
                "run_id": resolved[0]["expected_run_id"],
            }
        ],
        None,
    )
    assert downstream.scope_dependent, "fixture must exercise the scope term"
    executed, _ = compute_run_id(
        downstream, None, None, ResolvedScope(entries={("", "seq_a"), ("", "seq_b")})
    )

    assert resolved[1]["expected_run_id"] == executed


# --- 0.3 / 0.4: persisted scope and the identity-scheme marker ----------------


def test_a_run_records_its_scope_and_scheme(scenario_dataset: Dataset) -> None:
    """Both are written, and the marker never reaches the identifier."""
    feature = build_feature("speed-angvel", None, None)
    result = scenario_dataset.run_feature(feature)
    run_root = feature_run_root(
        scenario_dataset, "speed-angvel__from__tracks", str(result.run_id)
    )

    saved = json.loads((run_root / "params.json").read_text())
    # The flag mirrors the feature's declaration, so a reader can tell a fit
    # scope from an apply scope without knowing the feature. Exercised here for
    # a scope-free feature; a scope-dependent one needs pose columns the
    # synthetic fixture does not carry.
    assert saved["_scope"]["scope_dependent"] is feature.scope_dependent
    assert saved["_scope"]["scope_dependent"] is False
    assert sorted(tuple(e) for e in saved["_scope"]["entries"]) == [
        ("", "seq_a"),
        ("", "seq_b"),
    ]

    assert read_identity_scheme(run_root) == FEATURE_IDENTITY_SCHEME
    # The marker is provenance, so it reaches no path segment. That it reaches
    # no *hash* either is proved by the golden corpus staying byte-identical
    # across the commit that introduced it, which is a stronger check than
    # anything assertable here.
    assert MARKER_NAME not in str(run_root)


def test_the_scheme_raise_reaches_the_summary_join_scheme() -> None:
    """The toolkit's scheme is at or above the release that joins summary keys."""
    assert int(SUMMARY_JOIN_SCHEME) <= int(FEATURE_IDENTITY_SCHEME)
    assert int(TAG_DEFINITIONS_SCHEME) <= int(FEATURE_IDENTITY_SCHEME)


@pytest.mark.parametrize(
    ("marker", "unmarked"),
    [
        ("", True),
        ("0", True),
        ("5", True),
        ("6", True),
        ("not-a-scheme", True),
        ("7", False),
        ("8", False),
        ("10", False),
    ],
)
def test_a_marker_below_the_summary_join_scheme_is_unmarked(
    marker: str, unmarked: bool
) -> None:
    assert summary_join_unmarked(marker) is unmarked


@pytest.mark.parametrize(
    ("marker", "input_count", "pending"),
    [("6", 2, True), ("", 3, True), ("6", 1, False), ("7", 2, False)],
)
def test_only_a_run_of_several_inputs_below_the_scheme_awaits_reconcile(
    marker: str, input_count: int, pending: bool
) -> None:
    assert summary_join_pending(marker, input_count) is pending


def test_an_unmarked_run_root_reads_as_predating_the_scheme(tmp_path: Path) -> None:
    """An honest empty beats a confident wrong answer (migration M3)."""
    assert read_identity_scheme(tmp_path) == ""


def test_the_scheme_column_is_back_compatible(tmp_path: Path) -> None:
    """Adding the column must not break an index written before it existed.

    Old rows keep an empty cell, meaning "predates the scheme"; new rows carry
    the current one. Both must survive in one file.
    """
    path = tmp_path / "index.csv"
    legacy = (
        "abs_path,run_id,started_at,finished_at,feature,version,group,"
        "sequence,params_hash,n_rows\n"
        "a.parquet,0.1-aaaaaaaaaa,t,,speed,0.1,,seq_a,aaaaaaaaaa,3\n"
    )
    _ = path.write_text(legacy)

    index = feature_index(path)
    index.append(
        [
            FeatureIndexRow(
                abs_path=Path("b.parquet"),
                run_id="0.1-bbbbbbbbbb",
                feature="speed",
                version="0.1",
                group="",
                sequence="seq_b",
                params_hash="bbbbbbbbbb",
                n_rows=3,
                identity_scheme=FEATURE_IDENTITY_SCHEME,
            )
        ]
    )

    with path.open(newline="") as handle:
        rows = {
            r["sequence"]: r.get("identity_scheme", "") for r in csv.DictReader(handle)
        }
    assert rows == {"seq_a": "", "seq_b": FEATURE_IDENTITY_SCHEME}
