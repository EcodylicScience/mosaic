"""Declarative feature pipeline orchestrator.

Wraps ``dataset.run_feature()`` with a declarative graph of named steps.
Caching is automatic: same params + inputs → same run_id → skip.

Example:
    >>> pipe = Pipeline(default_run_kwargs={"filter_start_time": 10.0})
    >>> pipe.add(FeatureStep("smooth", TrajectorySmooth, {"window": 5}))
    >>> pipe.add(FeatureStep("speed", SpeedAngvel, {}, ["smooth"]))
    >>> pipe.status(dataset)   # show cached / stale / pending
    >>> pipe.run(dataset)      # execute, skipping cached steps
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Final, cast

import pandas as pd

from mosaic.core.filter_bounds import TimeWindow, check_one_filter_per_boundary
from mosaic.core.scope import Scope, camera_scope_refusal

from .dataset_lock import shared_dataset_lock
from .definitions.scope import definition_scope
from .storage_names import derive_storage_name
from .parquet_reader import ParquetFooterMemo
from .inventory.scan import entry_universe, narrow_target, run_coverage
from .input_join import InputJoin
from .ops import ScopeRefused
from .index import (
    DriftReads,
    drifted_entries,
    feature_index,
    feature_index_path,
    feature_run_root,
    feature_run_roots,
    fit_drift,
    list_feature_runs,
    refit_summary,
)
from .inventory.params import read_linked_run_params
from .labels_source import (
    ResolvedLabelsSource,
    labels_sources,
    reads_revisions,
    recorded_cells_now,
    resolve_labels_sources,
)
from .resolve import resolve_references
from .run import entries_failing_output_check, resolve_feature_identity
from .types import Feature, Inputs, Result, TrackLike

if TYPE_CHECKING:
    from pathlib import Path

    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry


# ---------------------------------------------------------------------------
# Step dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FeatureStep:
    """One node in the pipeline graph.

    Args:
        name: Unique identifier for this step (used in ``input_names`` of
            downstream steps).
        feature_cls: Feature class to instantiate.  Must follow the Feature protocol.
        params: Parameter overrides passed to the feature constructor.
        input_names: Names of upstream FeatureSteps whose ``Result`` objects are wired
            into this feature's ``Inputs``.  Empty means the feature reads
            directly from tracks.
        run_kwargs: Extra keyword arguments forwarded to ``dataset.run_feature()``
            (e.g. ``parallel_workers``, ``filter_start_time``).
    """

    name: str
    feature_cls: type
    params: dict | None = None
    input_names: list[str] = field(default_factory=list)
    run_kwargs: dict = field(default_factory=dict)


@dataclass
class CallbackStep:
    """A custom function that runs between feature layers.

    Args:
        name: Unique identifier for this step.
        fn: Called as ``fn(dataset, results_so_far)``.
        depends_on: Upstream step names (used for staleness tracking).
    """

    name: str
    fn: Callable[["Dataset", dict[str, Result]], None]
    depends_on: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def build_step_feature(
    step: FeatureStep, input_items: tuple[TrackLike, ...]
) -> Feature:
    """Instantiate *step*'s feature over *input_items*, on private params.

    The overrides are deep-copied because pydantic accepts an already-built
    model instance by reference, so a ``FeatureStep`` whose params dict holds a
    ``ParquetArtifact`` hands the *same object* to every feature built from it.
    Since resolution pins references in place, sharing would let a
    ``status()`` call freeze an upstream choice into a ``run()`` that happens
    much later -- and let a second ``run()`` reuse the first one's pin instead
    of re-resolving. A step describes what to build; it must not accumulate
    state from having been previewed.
    """
    return step.feature_cls(inputs=Inputs(input_items), params=deepcopy(step.params))


def _input_items(
    step: FeatureStep, results: Mapping[str, Result]
) -> tuple[TrackLike, ...]:
    """What *step* reads: the results of its input steps, else the tracks."""
    if step.input_names:
        return tuple(results[n] for n in step.input_names)
    return ("tracks",)


def _fields_naming(feature: Feature, runs: Iterable[Result]) -> list[str]:
    """The params fields of *feature* that name one of *runs*."""
    named = {(run.feature, run.run_id) for run in runs}
    params = feature.params
    return [
        field_name
        for field_name in type(params).model_fields
        if isinstance(value := getattr(params, field_name), Result)
        and (value.feature, value.run_id) in named
    ]


def _newest_mtime(run_root: "Path") -> str | None:
    """Return the newest parquet mtime in a run directory as a short timestamp."""
    from datetime import datetime, timezone

    try:
        parquets = list(run_root.glob("*.parquet"))
        if not parquets:
            return None
        newest = max(f.stat().st_mtime for f in parquets)
        return datetime.fromtimestamp(newest, tz=timezone.utc).strftime(
            "%Y-%m-%d %H:%M"
        )
    except OSError:
        return None


def storage_name(feature: object) -> str:
    """Return the storage name that ``run_feature`` writes *feature* under.

    The rule is :func:`~mosaic.core.pipeline.storage_names.derive_storage_name`'s,
    including the abbreviation of a name too long for one path component.
    """
    return derive_storage_name(feature.name, feature.inputs.storage_suffix())  # type: ignore[union-attr]


RETIRED_SCOPE_KWARGS: Final = ("groups", "sequences", "entries")
"""The run_kwargs a step used to spell its scope with.

``run_feature`` takes one ``scope`` keyword and refuses these by name. A step
still carrying one is refused here as well, because the identity is predicted
before that call: a step whose full-dataset run is already on disk reads as a
cache hit and the call never happens.
"""


def _step_scope(kwargs: Mapping[str, object], feature_name: str) -> Scope:
    """The selector *kwargs* names, as a :class:`~mosaic.core.scope.Scope`.

    An absent ``scope`` key and an explicit ``None`` are both the unset
    selector, which covers every entry the step's inputs resolve.
    ``run_kwargs`` is an untyped dict, and every other value is refused by type.

    Raises:
        TypeError: *kwargs* names a retired scope keyword, or its ``scope`` is
            neither a :class:`~mosaic.core.scope.Scope` nor ``None``.
        ScopeRefused: the scope names a camera. A cached step is served without
            ``run_feature``, which refuses it for the run of *feature_name*.
    """
    retired = [key for key in RETIRED_SCOPE_KWARGS if key in kwargs]
    if retired:
        named = ", ".join(retired)
        raise TypeError(
            f"a step's run_kwargs name {named}, which run_feature no longer "
            f"takes. Give one 'scope' key holding a Scope instead."
        )
    value = kwargs.get("scope")
    if value is None:
        return Scope()
    if isinstance(value, Scope):
        if refusal := camera_scope_refusal(feature_name, value, "refuses"):
            raise ScopeRefused(refusal)
        return value
    raise TypeError(
        f"a step's 'scope' run_kwarg must be a Scope or None, not "
        f"{type(value).__name__}."
    )


@dataclass(frozen=True)
class _RunDrift:
    """What moved under a run since it was written.

    Attributes:
        entries: The entries whose sources moved, over every channel the run
            recorded. A fit that is due a refit moves every entry.
        refit: What changed under the run's fit, ``""`` for a run whose fit
            read nothing that has changed and for a run with no fit.
    """

    entries: tuple[tuple[str, str], ...]
    refit: str


type _LabelsNow = Callable[[], Mapping[str, ResolvedLabelsSource]]


def _run_drift(
    dataset: Dataset, storage: str, run_id: str, labels_now: _LabelsNow | None
) -> _RunDrift:
    """What moved under a run, read once for its entries and its fit.

    *labels_now* resolves the labels sources of the step, and is ``None`` for a step
    that reads no scoring revision. The run is compared with the revisions they read
    when this is called, so a revision that a callback wrote is seen.
    """
    params = read_linked_run_params(dataset, storage, run_id).params
    reads = DriftReads(dataset)
    read = None if params is None else params.behavior_composition_read()
    behavior_now = (
        None
        if labels_now is None or read is None
        else recorded_cells_now(dataset, read, labels_now().values())
    )
    fit = fit_drift(dataset, storage, run_id, params, reads, behavior_now=behavior_now)
    due = fit is not None and fit.drifted
    return _RunDrift(
        entries=drifted_entries(
            dataset, storage, run_id, params, reads, due, behavior_now=behavior_now
        ),
        refit=refit_summary(fit) if fit is not None and due else "",
    )


def _frame_bound(x: object) -> int | None:
    """Narrow a ``filter_*_frame`` run_kwarg to ``int | None``."""
    if x is None:
        return None
    if isinstance(x, int):
        return x
    raise TypeError(f"a frame filter is a whole number of frames, not {x!r}")


def _time_bound(x: object) -> float | None:
    """Narrow a ``filter_*_time`` run_kwarg to ``float | None``."""
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    raise TypeError(f"a time filter is a number of seconds, not {x!r}")


def _join_of(x: object) -> InputJoin | None:
    """Narrow a ``join`` run_kwarg to ``InputJoin | None``."""
    if x is None:
        return None
    if isinstance(x, InputJoin):
        return x
    raise TypeError(f"a step's join is an InputJoin, not {x!r}")


def _as_run_id(x: object) -> str | None:
    """Coerce a ``tracks_run_id`` run_kwarg to ``str | None``.

    Unlike ``_step_scope`` an empty value is *not* "no restriction": ``""`` is a
    legal selector naming the unlabelled tables written before tracks carried an
    identity. Only an absent key means "unrestricted".
    """
    return None if x is None else str(x)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class Pipeline:
    """Lightweight feature pipeline orchestrator.

    Wraps ``dataset.run_feature()`` with a declarative graph of named
    steps.  Caching is automatic (same params → same run_id → skip).
    """

    def __init__(self, default_run_kwargs: dict | None = None) -> None:
        self.steps: list[FeatureStep | CallbackStep] = []
        self.results: dict[str, Result] = {}
        self.default_run_kwargs: dict = default_run_kwargs or {}
        self._footers: ParquetFooterMemo = ParquetFooterMemo()
        self._covered: dict[str, frozenset[Entry]] = {}
        self._labels_now: dict[str, _LabelsNow] = {}

    # -- step registration --------------------------------------------------

    def add(self, step: FeatureStep | CallbackStep) -> Pipeline:
        """Register a step and return self for chaining."""
        existing = {s.name for s in self.steps}
        if step.name in existing:
            msg = f"Duplicate step name: {step.name!r}"
            raise ValueError(msg)

        # Validate that referenced inputs exist
        refs = step.input_names if isinstance(step, FeatureStep) else step.depends_on
        for ref in refs:
            if ref not in existing:
                msg = (
                    f"Step {step.name!r} references unknown upstream "
                    f"{ref!r}. Available: {sorted(existing)}"
                )
                raise ValueError(msg)

        self.steps.append(step)
        return self

    # -- cache resolution ---------------------------------------------------

    def _refuse_scoring_revisions(self) -> None:
        """Refuse a feature step whose run arguments hold ``scoring_revisions``.

        ``run_feature`` takes no such argument, so a cached step would be served over
        another revision than the one named.
        """
        for step in self.steps:
            if not isinstance(step, FeatureStep):
                continue
            if "scoring_revisions" in {**self.default_run_kwargs, **step.run_kwargs}:
                msg = (
                    f"step {step.name!r}: scoring_revisions is not a run argument of "
                    "a Pipeline step. Name the revision in the labels reference of "
                    'its params: {"key": ..., "revision": ...}'
                )
                raise TypeError(msg)

    def _resolve_step_cache(self, dataset: Dataset) -> list[dict]:
        """Compute expected run_ids and check cache state for all steps.

        Identity comes from :func:`resolve_feature_identity`, which is also what
        the graph planner calls. **One answer to "what will this step be
        called"**, because two would eventually disagree and the divergent one
        would be the answer users meet first -- the notebooks drive this class.

        That shared site is also what closed the cold-``scope_dependent`` gap
        this walk used to carry. The scope came from a manifest built over the
        upstream's index, and on a cold dataset that index does not exist, so
        the entry term predicted empty while execution hashed the real entries.
        Prediction is now handed the entries a run *will* see: the same
        ``target`` this method already computes for the completeness check.

        It predicts in the definition scope of *dataset*, nested in its caller's,
        and loads no definition.

        Raises:
            TypeError: The run arguments of a step hold ``scoring_revisions``.
            IdentityDeferred: A step's reference names a scoring revision that does
                not exist.
        """
        self._refuse_scoring_revisions()
        with definition_scope(dataset, load=False):
            self._covered = {}
            self._labels_now = {}
            mock_results: dict[str, Result] = {}
            stale_steps: set[str] = set()
            resolved: list[dict] = []

            # The intended sequence universe, per tracks selector. Each step's
            # target scope is this universe narrowed by that step's restriction; a
            # step is "cached" only when every target sequence is present on disk.
            #
            # Cached per distinct selector rather than read once per pipeline: a step
            # pinned to a variant covering part of the index has to be measured
            # against that variant, or it reads as permanently incomplete and marks
            # every step below it stale on every invocation. Steps almost always
            # share one selector, which makes the cache one read in practice.
            universes: dict[str | None, frozenset[tuple[str, str]]] = {}

            def track_universe_for(pin: str | None) -> frozenset[tuple[str, str]]:
                if pin not in universes:
                    universes[pin] = entry_universe(dataset, pin)
                return universes[pin]

            # Inverted DAG: {parent -> [children]} for staleness propagation
            adj = self.dag()
            children_of: dict[str, list[str]] = {name: [] for name in adj}
            for child, parents in adj.items():
                for parent in parents:
                    if parent in children_of:
                        children_of[parent].append(child)

            for step in self.steps:
                step_is_stale = step.name in stale_steps

                if isinstance(step, CallbackStep):
                    # Mark stale if any dependency is not cached
                    if not step_is_stale:
                        for dep in step.depends_on:
                            dep_info = next(
                                (r for r in resolved if r["step"].name == dep), None
                            )
                            if dep_info and not dep_info["cached"]:
                                step_is_stale = True
                                break
                    # Propagate staleness to children if this callback is stale
                    if step_is_stale:
                        for child_name in children_of.get(step.name, []):
                            stale_steps.add(child_name)
                    resolved.append(
                        {
                            "step": step,
                            "storage_name": None,
                            "expected_run_id": None,
                            "cached": None,
                            "stale": step_is_stale,
                            "mock_result": None,
                        }
                    )
                    continue

                # Only construction is guarded. A mis-specified step, or one whose
                # upstream could not be constructed, is reported and skipped, and the
                # rest of the preview stays useful. Scope resolution and identity
                # after this point are unguarded. A failure there raises instead of
                # yielding an identifier that is valid under other assumptions.
                try:
                    # Build inputs from upstream results. A KeyError here means an
                    # upstream step failed to construct, and the failure cascades to
                    # this step.
                    feature = build_step_feature(step, _input_items(step, mock_results))
                    feat_storage_name = storage_name(feature)
                except Exception as e:
                    # No mock_results entry is made. A Result named by the short
                    # feature name instead of the storage name changes the Inputs of
                    # the next step and with them every downstream predicted
                    # identifier. An absent entry makes dependents fail to construct
                    # too.
                    resolved.append(
                        {
                            "step": step,
                            "storage_name": step.feature_cls.name,
                            "expected_run_id": None,
                            "cached": False,
                            "stale": step_is_stale,
                            "mock_result": None,
                            "feature_short": step.feature_cls.name,
                            "error": str(e)[:60],
                        }
                    )
                    for child_name in children_of.get(step.name, []):
                        stale_steps.add(child_name)
                    continue

                # Frame range and time window from merged kwargs
                kwargs: dict[str, object] = {
                    **self.default_run_kwargs,
                    **step.run_kwargs,
                }
                frame_start = _frame_bound(kwargs.get("filter_start_frame"))
                frame_end = _frame_bound(kwargs.get("filter_end_frame"))
                time_window = TimeWindow(
                    _time_bound(kwargs.get("filter_start_time")),
                    _time_bound(kwargs.get("filter_end_time")),
                )
                check_one_filter_per_boundary(
                    frame_start, frame_end, time_window.start, time_window.end
                )
                # Read here for the same reason as the frame range: every argument
                # the digest covers is recovered from the merged kwargs, or the
                # prediction differs from the identifier `run` mints. A complete
                # predicted directory makes `run` skip the step and pin the predicted
                # id into the next step's inputs. A missed term then reports "cached"
                # over a directory built with different edge handling.
                step_overlap = int(kwargs.get("overlap_frames") or 0)
                step_join = _join_of(kwargs.get("join"))

                # Target scope for this step: the intended sequence universe
                # narrowed by the step's selector. Used both for the completeness
                # check and (for scope_dependent features) the run_id hash.
                selector = _step_scope(kwargs, feature.name)
                target = narrow_target(
                    track_universe_for(_as_run_id(kwargs.get("tracks_run_id"))),
                    selector,
                )

                # Identity comes from the one site that answers this question. The
                # graph planner calls it too. The prediction decides execution as
                # well as display: when the predicted directory reads complete,
                # run() skips run_feature and pins the predicted identifier into the
                # next step's inputs. The single implementation keeps a "cached"
                # report consistent with what run() executes.
                #
                # Inputs are pinned first, as run_feature pins them: a params-level
                # reference (a global fitter's `templates`) that identity saw as None
                # predicts one identifier and executes another. Chain inputs arrive
                # already pinned from mock_results below. This pass covers the params
                # half.
                #
                # The entries handed over are this step's `target`, the sequences
                # the run will see. A manifest gives an uncomputed upstream an empty
                # scope. That suits reading and misleads predicting.
                # A model that names the run of an earlier step is that step's to
                # write, so it is not checked before the pipeline has run it.
                _ = resolve_references(
                    dataset,
                    feature,
                    unchecked_models=_fields_naming(feature, mock_results.values()),
                )
                labels_run_id = _as_run_id(kwargs.get("labels_run_id"))
                expected_run_id, identified = resolve_feature_identity(
                    dataset,
                    feature,
                    scope=Scope(entries=sorted(target)),
                    tracks_run_id=_as_run_id(kwargs.get("tracks_run_id")),
                    labels_run_id=labels_run_id,
                    frame_start=frame_start,
                    frame_end=frame_end,
                    overlap_frames=step_overlap,
                    time_window=time_window,
                    join=step_join,
                )
                if any(
                    reads_revisions(source) for _, source in labels_sources(feature)
                ):
                    self._labels_now[step.name] = partial(
                        resolve_labels_sources,
                        dataset,
                        feature,
                        labels_run_id=labels_run_id,
                        scope=identified,
                    )

                # Check the cache on disk. A step is cached only when the run is
                # complete for its target scope, and a non-empty run is not enough.
                # One measurement serves both the gate and the display. Separate
                # measurements disagree on a torn file: the display counts a parquet
                # that the gate rejects as unreadable. The run's roots in *dataset*
                # and in the datasets it links are measured together.
                coverage = run_coverage(
                    dataset,
                    feat_storage_name,
                    expected_run_id,
                    target,
                    footers=self._footers,
                )
                cached = coverage.is_satisfied
                n_present = len(coverage.present if not target else coverage.covered)
                n_target = len(target)
                self._covered[step.name] = coverage.covered

                # Staleness: if this step was marked stale by an upstream,
                # its cache cannot be trusted
                if step_is_stale:
                    cached = False

                # Pinned unconditionally, cached or not. `Pipeline.run` always feeds
                # a concrete `Result` from `run_feature` into the next step. A None
                # for an uncached step gives the downstream step a different inputs
                # payload to hash, and a cold chain predicts identifiers that
                # execution does not produce. The prediction is deterministic, and
                # pinning it matches execution.
                result = Result(feature=feat_storage_name, run_id=expected_run_id)
                mock_results[step.name] = result

                resolved.append(
                    {
                        "step": step,
                        "storage_name": feat_storage_name,
                        "expected_run_id": expected_run_id,
                        "cached": cached,
                        "stale": step_is_stale,
                        "mock_result": result,
                        "feature_short": feature.name,
                        "n_present": n_present,
                        "n_target": n_target,
                    }
                )

                # If this step is not cached, mark its direct children stale
                # (transitive propagation happens naturally via topological order)
                if not resolved[-1]["cached"]:
                    for child_name in children_of.get(step.name, []):
                        stale_steps.add(child_name)

            return resolved

    # -- public API ---------------------------------------------------------

    def status(self, dataset: Dataset) -> pd.DataFrame:
        """Show pipeline status: which steps are cached, their run_ids.

        Raises:
            TypeError: The run arguments of a step hold ``scoring_revisions``.
            IdentityDeferred: A step's reference names a scoring revision that does
                not exist.
        """
        resolved = self._resolve_step_cache(dataset)
        rows = []

        for info in resolved:
            step = info["step"]

            if isinstance(step, CallbackStep):
                rows.append(
                    {
                        "step": step.name,
                        "feature": "(callback)",
                        "run_id": "-",
                        "n_seq": "-",
                        "runs": "-",
                        "cached": "-" if not info["stale"] else "stale",
                        "drift": "-",
                        "refit": "-",
                        "modified": "-",
                    }
                )
                continue

            try:
                runs_df = list_feature_runs(dataset, info["storage_name"])
                n_runs = len(runs_df["run_id"].unique())
            except (FileNotFoundError, ValueError):
                n_runs = 0

            # Show how many of the target sequences are present (e.g. "30/90"),
            # so a partial run is visible instead of masked as 0.
            n_present = cast(int, info.get("n_present", 0))
            n_target = cast(int, info.get("n_target", 0))
            n_seq: object = f"{n_present}/{n_target}" if n_target else n_present

            # cached (complete) / partial (some files, not complete) / stale
            # (upstream invalidated) / False (nothing on disk).
            cached_display = info["cached"]
            if not info["cached"] and info["expected_run_id"]:
                run_roots = feature_run_roots(
                    dataset, info["storage_name"], info["expected_run_id"]
                )
                if any(any(root.glob("*.parquet")) for root in run_roots):
                    cached_display = "stale" if info["stale"] else "partial"

            # Modification timestamp (show even for stale runs if files exist)
            modified = None
            if info["expected_run_id"]:
                modified = max(
                    (
                        newest
                        for root in feature_run_roots(
                            dataset, info["storage_name"], info["expected_run_id"]
                        )
                        if (newest := _newest_mtime(root)) is not None
                    ),
                    default=None,
                )

            # Drift is a column beside `cached`. `cached` says whether the
            # output is on disk and complete, and drift says how many of its
            # entries' sources moved. A drifted run is complete and loadable,
            # and `run` recomputes the drifted entries.
            drift = (
                _run_drift(
                    dataset,
                    info["storage_name"],
                    expected,
                    self._labels_now.get(step.name),
                )
                if (expected := str(info["expected_run_id"]))
                else _RunDrift(entries=(), refit="")
            )
            row: dict[str, object] = {
                "step": step.name,
                "feature": info.get("feature_short", info["storage_name"]),
                "run_id": (info["expected_run_id"] if info["cached"] else "\u2014"),
                "n_seq": n_seq,
                "runs": n_runs,
                "cached": cached_display,
                "drift": len(drift.entries) or "",
                "refit": drift.refit,
                "modified": modified,
            }
            if "error" in info:
                row["error"] = info["error"]
            rows.append(row)

        return pd.DataFrame(rows)

    def load(self, dataset: Dataset) -> dict[str, Result]:
        """Populate ``self.results`` from cached runs on disk (no execution).

        Raises:
            TypeError: The run arguments of a step hold ``scoring_revisions``.
            IdentityDeferred: A step's reference names a scoring revision that does
                not exist.
        """
        resolved = self._resolve_step_cache(dataset)
        self.results = {}
        loaded: list[str] = []
        missing: list[tuple[str, str]] = []
        drifted: list[tuple[str, int]] = []
        refits: list[tuple[str, str]] = []

        for info in resolved:
            step = info["step"]
            if isinstance(step, CallbackStep):
                continue

            if info["cached"]:
                self.results[step.name] = Result(
                    feature=info["storage_name"],
                    run_id=info["expected_run_id"],
                )
                loaded.append(step.name)
                # Loaded and reported. A drifted run was derived from a state
                # its run_id still describes: superseded is not invalid, and
                # loading it keeps a comparison across source revisions
                # possible. `run` recomputes the drifted entries.
                moved = _run_drift(
                    dataset,
                    info["storage_name"],
                    str(info["expected_run_id"]),
                    self._labels_now.get(step.name),
                )
                if moved.entries:
                    drifted.append((step.name, len(moved.entries)))
                if moved.refit:
                    refits.append((loaded[-1], moved.refit))
            else:
                reason = "stale (upstream changed)" if info["stale"] else "not cached"
                missing.append((step.name, reason))

        total = len(loaded) + len(missing)
        print(f"Pipeline.load: {len(loaded)}/{total} steps loaded")
        if loaded:
            print(f"  Loaded: {', '.join(loaded)}")
        if missing:
            print(f"  Missing: {', '.join(f'{n} ({r})' for n, r in missing)}")
        if drifted:
            moved_by_step = ", ".join(
                f"{name} ({count} sequence(s))" for name, count in drifted
            )
            print(f"  Drift: source has moved under {moved_by_step}")
        for name, summary in refits:
            print(f"  Refit: {name} ({summary})")
        return self.results

    def run(
        self,
        dataset: Dataset,
        force_from: str | None = None,
        refit: Iterable[str] = (),
    ) -> dict[str, Result]:
        """Execute the pipeline, skipping steps with cached results.

        A fit whose inputs changed since it was fitted is fitted again without
        being asked. A step whose ``run_kwargs`` hold ``refit=True`` is run and
        fitted again on every call.

        Args:
            force_from: Step name from which to force overwrite (and all downstream).
            refit: Names of feature steps to run and fit again under their run ids
                rather than serve from the cache. A step that fits nothing runs
                as it would unasked.

        Raises:
            ValueError: *force_from* is not a step, or a name in *refit* is not a
                feature step.
            TypeError: The run arguments of a step hold ``scoring_revisions``.
            IdentityDeferred: A step's reference names a scoring revision that does
                not exist.
        """
        resolved = self._resolve_step_cache(dataset)
        cached_map: dict[str, dict] = {
            info["step"].name: info
            for info in resolved
            if not isinstance(info["step"], CallbackStep)
        }

        if force_from:
            known = {s.name for s in self.steps}
            if force_from not in known:
                msg = f"force_from={force_from!r} is not a known step. Available: {sorted(known)}"
                raise ValueError(msg)

        refit_names = set(refit)
        feature_steps = {s.name for s in self.steps if isinstance(s, FeatureStep)}
        if not refit_names <= feature_steps:
            msg = (
                f"refit={sorted(refit_names - feature_steps)!r} is not a feature "
                f"step. Available: {sorted(feature_steps)}"
            )
            raise ValueError(msg)

        self.results = {}
        force_set: set[str] = self._downstream_of(force_from) if force_from else set()
        # A step reading one that ran in this call rechecks its entries: the run
        # it reads may have recomputed some under the same run id.
        ran: set[str] = set()

        for step in self.steps:
            if isinstance(step, CallbackStep):
                print(f"  [{step.name}] running callback...")
                step.fn(dataset, self.results)
                continue

            # Served only when complete, drift-free and reading nothing that
            # ran in this call. Otherwise ``run_feature`` recomputes the moved
            # entries and serves the rest. A step asked to fit again is run.
            info = cached_map.get(step.name, {})
            kwargs = {**self.default_run_kwargs, **step.run_kwargs}
            if step.name in refit_names:
                kwargs["refit"] = True
            if (
                step.name not in force_set
                and not ("refit" in kwargs and kwargs["refit"])
                and info.get("cached")
                and not ran.intersection(step.input_names)
            ):
                cached: Result[str] = Result(
                    feature=info["storage_name"],
                    run_id=info["expected_run_id"],
                )
                run_id = cached.run_id or ""
                if not _run_drift(
                    dataset, cached.feature, run_id, self._labels_now.get(step.name)
                ).entries and not self._fails_output_check(
                    dataset, step, cached.feature, run_id
                ):
                    self.results[step.name] = cached
                    name = step.feature_cls.__name__
                    print(f"  [{step.name}] {name} -> {run_id} (cached)")
                    continue

            # Not cached — execute. Each step's run_feature() opens its own
            # append-only JSONL run-log (track=True); no shared handle to manage.
            feature = build_step_feature(step, _input_items(step, self.results))
            if step.name in force_set:
                kwargs["overwrite"] = True

            print(
                f"  [{step.name}] {step.feature_cls.__name__} ...",
                end=" ",
            )
            result = dataset.run_feature(feature, **kwargs)
            self.results[step.name] = result
            ran.add(step.name)
            print(f"-> {result.run_id}")

        return self.results

    def _fails_output_check(
        self,
        dataset: Dataset,
        step: FeatureStep,
        storage: str,
        run_id: str,
    ) -> bool:
        """Whether a covered entry of *step* fails its feature's own output check.

        A feature without a callable ``check_output`` fails none, and its class is
        all that is asked. The feature is built over the results of the steps it
        reads, as it is for a run.
        """
        if not callable(getattr(step.feature_cls, "check_output", None)):
            return False
        feature = build_step_feature(step, _input_items(step, self.results))
        covered = self._covered.get(step.name, frozenset())
        return bool(
            entries_failing_output_check(dataset, feature, storage, run_id, covered)
        )

    def _build_clean_keep_sets(
        self, resolved: list[dict]
    ) -> tuple[dict[str, set[str]], dict[str, list[str]]]:
        """Group resolved steps by on-disk storage path.

        Multiple FeatureSteps can share one storage path (same feature class
        + same input chain, different params). The returned ``keep_by_storage``
        is the union of every step's expected_run_id per storage — clean()
        must preserve all of them. Without this grouping, clean() would
        delete a sibling step's current run.

        Factored into its own method so safeguard tests can patch it to
        simulate a broken keep-set (the pre-fix bug).
        """
        keep_by_storage: dict[str, set[str]] = {}
        steps_by_storage: dict[str, list[str]] = {}
        for info in resolved:
            step = info["step"]
            if isinstance(step, CallbackStep):
                continue
            storage = info.get("storage_name")
            if not storage:
                continue
            steps_by_storage.setdefault(storage, []).append(step.name)
            rid = info.get("expected_run_id")
            if rid:
                keep_by_storage.setdefault(storage, set()).add(rid)
        return keep_by_storage, steps_by_storage

    def clean(
        self,
        dataset: Dataset,
        *,
        dry_run: bool = True,
    ) -> pd.DataFrame:
        """Remove orphaned run directories that no longer match the pipeline.

        For each FeatureStep, compares the expected run_id (from current
        params/inputs) against all run_ids found on disk.  Runs that don't
        match are deleted.

        Args:
            dry_run: If True (default), only report what would be deleted.
                If False, actually delete directories and clean index files.

        Returns:
            Summary with columns ``[step, feature, run_id, status, n_files, size_mb, modified]``.

        Raises:
            DatasetLockHeld: A deleting run while ``reconcile --apply`` holds the
                dataset lock. A dry run takes no lock.
            TypeError: The run arguments of a step hold ``scoring_revisions``.
            IdentityDeferred: A step's reference names a scoring revision that does
                not exist.
        """
        if dry_run:
            return self._clean(dataset, dry_run=True)
        with shared_dataset_lock(dataset.base_dir, purpose="pipeline clean"):
            return self._clean(dataset, dry_run=False)

    def _clean(self, dataset: Dataset, *, dry_run: bool) -> pd.DataFrame:
        import shutil
        from datetime import datetime, timezone

        resolved = self._resolve_step_cache(dataset)
        rows: list[dict] = []

        keep_by_storage, steps_by_storage = self._build_clean_keep_sets(resolved)

        # Ground-truth set of (storage, rid) pairs that any step in the
        # pipeline considers current. Built directly from `resolved` — NOT
        # derived from keep_by_storage — so safeguard #1 below can catch a
        # broken grouping (e.g. stale-kernel running pre-fix code).
        global_keepers: set[tuple[str, str]] = {
            (info["storage_name"], info["expected_run_id"])
            for info in resolved
            if not isinstance(info["step"], CallbackStep)
            and info.get("storage_name")
            and info.get("expected_run_id")
        }
        step_to_rid: dict[str, str | None] = {
            info["step"].name: info.get("expected_run_id")
            for info in resolved
            if not isinstance(info["step"], CallbackStep)
        }

        # Safeguard #2: surface shared-storage groupings so the union-keeping
        # logic is observable. A silently-bypassed clean() would print no
        # such line even when steps share storage — an easy visual check.
        for storage, names in steps_by_storage.items():
            if len(names) > 1:
                descs = ", ".join(
                    f"{n} (rid={step_to_rid.get(n) or 'none'})" for n in names
                )
                print(
                    f"Pipeline.clean: storage {storage!r} shared by "
                    f"{len(names)} steps: {descs} — keeping all."
                )

        # Safeguard #3 prep: snapshot which keepers exist BEFORE deletion.
        # After the per-storage loop completes, any keeper that vanished
        # from this set is a bug. Keepers that never existed on disk
        # (steps not yet computed) are excluded so they don't false-alarm.
        keepers_existed_before: set[tuple[str, str]] = {
            (s, r)
            for (s, r) in global_keepers
            if feature_run_root(dataset, s, r).exists()
        }

        for storage, step_names in steps_by_storage.items():
            # List all run_ids on disk for this feature
            try:
                runs_df = list_feature_runs(dataset, storage)
            except (FileNotFoundError, ValueError):
                continue

            all_rids = runs_df["run_id"].unique().tolist() if not runs_df.empty else []
            keep_set = keep_by_storage.get(storage, set())
            step_label = ", ".join(step_names)

            measured: list[tuple[str, Path, int, int, float, bool]] = []
            for rid in all_rids:
                run_dir = feature_run_root(dataset, storage, rid)
                if run_dir.exists():
                    files = list(run_dir.glob("*"))
                    n_files = len(files)
                    stats = [f.stat() for f in files if f.is_file()]
                    size_bytes = sum(s.st_size for s in stats)
                    newest_mtime = max((s.st_mtime for s in stats), default=0)
                else:
                    n_files = 0
                    size_bytes = 0
                    newest_mtime = 0

                is_current = rid in keep_set
                # Safeguard #1: would we mark a pipeline-wide keeper as
                # removable? With the current grouping fix this branch is
                # unreachable; it fires only when the keep-set build was
                # bypassed (stale kernel, non-editable install, refactor
                # regression). Hard-raise even in dry_run — the row is
                # already wrong, and nothing has been dropped or removed.
                if not is_current and (storage, rid) in global_keepers:
                    owners = [n for n, r in step_to_rid.items() if r == rid]
                    raise RuntimeError(
                        f"Pipeline.clean: refusing to mark "
                        f"(storage={storage!r}, run_id={rid!r}) as removable "
                        f"— step(s) {owners!r} in this pipeline expect it as "
                        f"current. The storage-grouping logic in clean() did "
                        f"not run as expected (possibly a stale Jupyter kernel "
                        f"or a non-editable mosaic install). Restart your "
                        f"kernel and verify `mosaic.core.pipeline.pipeline."
                        f"__file__` points at the current source tree."
                    )
                measured.append(
                    (rid, run_dir, n_files, size_bytes, newest_mtime, is_current)
                )

            # Drop the rows of the runs about to be removed, before their
            # directories go: a crash between the two leaves directories with no
            # rows, which the next clean removes, and never rows with no
            # directory. A run on disk but not in the keep set is exactly what
            # is removed below; a run the index knows and disk does not is left
            # alone.
            #
            # Through IndexCSV rather than a bare read-modify-write: that took no
            # lock, so a worker appending between its read and its write lost the
            # row, and it re-parsed every surviving cell, which rewrites a
            # `version` of "0.10" as 0.1 and a params_hash of "0123456789" as
            # 123456789 -- an index contradicting the identifiers it holds.
            if not dry_run:
                _ = feature_index(feature_index_path(dataset, storage)).drop_runs(
                    set(all_rids) - keep_set
                )

            for rid, run_dir, n_files, size_bytes, newest_mtime, is_current in measured:
                if is_current:
                    status = "current"
                elif dry_run:
                    status = "would remove"
                else:
                    # Delete the directory
                    if run_dir.exists():
                        shutil.rmtree(run_dir)
                    status = "removed"

                rows.append(
                    {
                        "step": step_label,
                        "feature": storage,
                        "run_id": rid,
                        "status": status,
                        "n_files": n_files,
                        "size_mb": round(size_bytes / 1_048_576, 1),
                        "modified": (
                            datetime.fromtimestamp(
                                newest_mtime, tz=timezone.utc
                            ).strftime("%Y-%m-%d %H:%M")
                            if newest_mtime > 0
                            else None
                        ),
                    }
                )

        # Safeguard #3: last line of defense. If any keeper directory that
        # existed before the loop is now gone, something destroyed data it
        # shouldn't have. Only meaningful on real deletion runs.
        if not dry_run:
            destroyed = [
                (s, r)
                for (s, r) in keepers_existed_before
                if not feature_run_root(dataset, s, r).exists()
            ]
            if destroyed:
                details = "\n".join(
                    f"  - storage={s!r} run_id={r!r}" for s, r in destroyed
                )
                raise RuntimeError(
                    f"Pipeline.clean: destroyed {len(destroyed)} run "
                    f"directory(ies) that should have been kept:\n{details}"
                )

        summary = pd.DataFrame(rows)
        if summary.empty:
            print("Pipeline.clean: no feature runs found on disk.")
            return summary

        orphaned = summary[summary["status"] != "current"]
        if orphaned.empty:
            print("Pipeline.clean: no orphaned runs found — everything is current.")
        else:
            action = "Would remove" if dry_run else "Removed"
            total_mb = orphaned["size_mb"].sum()
            n_runs = len(orphaned)
            print(
                f"Pipeline.clean: {action} {n_runs} orphaned run(s) "
                f"({total_mb:.1f} MB)."
            )
            if dry_run:
                print("  Pass dry_run=False to delete.")

        return summary

    # -- visualization (delegates to mosaic.core.pipeline.viz) -------------

    def show(self, **kwargs):
        """Render the pipeline as a slide-friendly diagram.

        See :func:`mosaic.core.pipeline.viz.show_pipeline_diagram` for
        keyword arguments (``highlight``, ``stop_at``, ``show_feature_class``,
        ``show_inputs``, ``save_path``, etc.).
        """
        from .viz import show_pipeline_diagram

        return show_pipeline_diagram(self, **kwargs)

    def show_text(self, **kwargs):
        """Print the pipeline as an ASCII tree.

        See :func:`mosaic.core.pipeline.viz.show_pipeline_tree` for
        keyword arguments (``highlight``, ``stop_at``, ``show_extras``,
        ``show_feature_class``, ``return_string``, etc.).
        """
        from .viz import show_pipeline_tree

        return show_pipeline_tree(self, **kwargs)

    def dag(self) -> dict[str, list[str]]:
        """Return adjacency dict: ``{step_name: [upstream_names]}``."""
        adj: dict[str, list[str]] = {}
        for step in self.steps:
            if isinstance(step, FeatureStep):
                adj[step.name] = list(step.input_names)
            else:
                adj[step.name] = list(step.depends_on)
        return adj

    def _downstream_of(self, step_name: str) -> set[str]:
        """Return all step names transitively downstream of *step_name* (inclusive)."""
        adj = self.dag()
        # Invert: {parent -> [children]}
        children: dict[str, list[str]] = {name: [] for name in adj}
        for child, parents in adj.items():
            for parent in parents:
                if parent in children:
                    children[parent].append(child)
        # BFS
        visited: set[str] = set()
        queue = [step_name]
        while queue:
            node = queue.pop()
            if node in visited:
                continue
            visited.add(node)
            queue.extend(children.get(node, []))
        return visited

    def _upstream_of(self, step_name: str) -> set[str]:
        """Return all step names transitively upstream of *step_name* (inclusive)."""
        adj = self.dag()
        visited: set[str] = set()
        queue = [step_name]
        while queue:
            node = queue.pop()
            if node in visited:
                continue
            visited.add(node)
            queue.extend(adj.get(node, []))
        return visited
