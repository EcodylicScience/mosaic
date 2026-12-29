"""The feature forward pass: recompute run_ids, re-address what the code moved.

Exercises ``Dataset.reconcile`` against a real dataset through the registry, so the
reconciler rebuilds features exactly as the runtime does. The load-bearing check is
the first one: a freshly-run feature reconciles to ``ok`` with its recomputed
identifier byte-identical to the one on disk -- the guard against a second hash
site drifting from the real one.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from pydantic import Field

from mosaic.behavior.feature_library.arhmm import ArHmmFeature
from mosaic.behavior.feature_library.individual_wavelet import IndividualWavelet
from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
from mosaic.behavior.feature_library.temporal_stacking import TemporalStackingFeature
from mosaic.core.annotations.tag_table import TagRead
from mosaic.core.arenas import ArenaLayout
from mosaic.core.dataset import Dataset, TrackVariantRecord
from mosaic.core.pipeline import parquet_reader
from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.parquet_reader import ParquetUnreadable
from mosaic.core.pipeline import reconcile_features as reconcile_features_module
from mosaic.core.pipeline import reconcile_variants as reconcile_variants_module
from mosaic.core.pipeline._utils import LabelRevisionTerm, ResolvedScope
from mosaic.core.pipeline.appearance import appearance_path, read_appearance
from mosaic.core.pipeline.identity_scheme import (
    FEATURE_IDENTITY_SCHEME,
    MARKER_NAME,
    read_identity_scheme,
    write_identity_scheme,
)
from mosaic.core.pipeline.index import (
    LEGACY_SUMMARY_JOIN,
    DriftReads,
    current_entry_cells,
    feature_index,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.input_join import InputJoin
from mosaic.core.pipeline.inventory import FeatureRunRef, inventory
from mosaic.core.pipeline.inventory.params import BehaviorReadRecord, read_run_params
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline import reconcile as reconcile_module
from mosaic.core.pipeline.commit import UncommittedRows, refuse_uncommitted_rows
from mosaic.core.pipeline.generations import (
    generation_directory,
    parse_generation_record,
)
from mosaic.core.pipeline.dataset_lock import DatasetLockHeld, dataset_lock_path
from mosaic.core.pipeline.index_commit import end_direct_files, record_direct
from mosaic.core.pipeline.visibility import OsView
from mosaic.core.pipeline.index_csv import IndexCSV, index_records
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.labels_index import labels_index
from mosaic.core.pipeline.reconcile import (
    IdentityReconciler,
    ReconcileFinding,
    ReconcileReport,
    ReconcileState,
    ReconcileStopped,
)
from mosaic.runlog import (
    batch_commit_state,
    commit_execution_id,
    now_iso,
    run_log_path,
)
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.core.pipeline.reconcile_moves import (
    MoveRecord,
    pending_moves,
    reading_of_move,
    target_rows,
    relocate_by_record,
    variant_entries,
)
from mosaic.core.pipeline.reconcile_variants import TracksReconciler, relocated_cell
from mosaic.core.pipeline.run import compute_run_id, run_feature
from mosaic.core.pipeline.tracks_identity import (
    convert_variant_payload,
    converter_op,
    tracks_run_id,
    write_tracks_variant,
)
from mosaic.core.pipeline.tracks_index import (
    TracksIndexRow,
    tracks_index,
    tracks_index_path,
)
from mosaic.core.pipeline.variant_sidecar import TRACKS_IDENTITY_SCHEME, VariantSidecar
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Feature,
    GroundTruthLabelsSource,
    InputRequire,
    Inputs,
    InputStream,
    Result,
    TrackInput,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.params import Params
from mosaic.core.scope import Scope
from mosaic.core.track_library.sleap import SleapAnalysisH5Converter

from tests.helpers import (
    assert_tree_unchanged,
    converted_read_dataset,
    registered_read_converters,
    tree_snapshot,
    CONVERTED_ENTRIES,
    BinnedRows,
    SteppedClock,
    WrittenAttempt,
    age_records,
    commit,
    commit_expecting,
    commit_over,
    execution_id,
    key_append,
    params_record,
    record_numbers,
    rows_build,
    write_attempt,
    write_process,
    EchoFeature,
    JOIN_STEPS,
    JoinConsumer,
    JoinDownstream,
    add_feature_run,
    as_source_rows,
    converted_sleap_entries,
    add_labels,
    add_moving_tracks,
    shift_feature_run,
    add_tracks_variant,
    make_dataset,
    add_tracks_table,
    track_table,
    binned_run,
    converted_source,
    copy_of,
    declared_join_dataset,
    echo_of,
    no_summary_key,
    old_merged_run,
    record_path_calls,
    result_run_root,
    registered_features,
    summary_cells,
    tag_table,
    write_tags,
)


class _StatelessFeature:
    """A minimal per-frame feature that carries no state, without inputs or params.

    Each subclass declares ``Inputs``, ``Params`` and the uniform
    ``FeatureCls(inputs, params)`` constructor the reconciler rebuilds through,
    unlike the workflow tests' local features.
    """

    version = "0.1"
    parallelizable = True
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "as-input"
    consumed_roots: tuple[str, ...] = ()

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        del run_root, artifact_paths, dependency_lookups
        return True

    def fit(self, inputs: InputStream) -> None:
        del inputs

    def save_state(self, run_root: Path) -> None:
        del run_root


class _TracksFeature(_StatelessFeature):
    """A minimal per-frame feature that reads tracks, without its params."""

    class Inputs(Inputs[TrackInput]):
        _require: ClassVar[InputRequire] = "any"

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"frame": df["frame"], "value": df["feat_a"] * 2})


class _ReconcileFeature(_TracksFeature):
    """The test feature, with no params -- registered for each test."""

    name = "reconcile-test"

    class Params(Params):
        pass

    def __init__(
        self,
        inputs: "Inputs[TrackInput] | None" = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs if inputs is not None else self.Inputs(("tracks",))
        self.params = self.Params.from_overrides(params)


@pytest.fixture
def registered_feature() -> Iterator[type[Feature]]:
    """Register ``_ReconcileFeature`` for the test, then remove it.

    The reconciler looks a run's class up in ``FEATURES`` by ``.name``, so a run's
    feature must be registered to be recomputed. Registering in a fixture keeps the
    global registry clean between tests.
    """
    try:
        with registered_features(_ReconcileFeature):
            yield _ReconcileFeature
    finally:
        _ReconcileFeature.version = "0.1"  # undo any per-test version bump


def _only_finding(report: object, verdict: str) -> None:
    """Assert the report holds exactly one finding, of *verdict*."""
    assert hasattr(report, "findings")
    findings = getattr(report, "findings")
    assert len(findings) == 1, [f.verdict for f in findings]
    assert findings[0].verdict == verdict, findings[0]


def _storage(ds: Dataset) -> str:
    """The single feature storage directory name under ``features/``.

    Derived rather than hardcoded: ``("tracks",)`` inputs give the run the storage
    name ``reconcile-test__from__tracks``, not the bare slug.
    """
    root = ds.get_root("features")
    names = sorted(child.name for child in root.iterdir() if child.is_dir())
    assert len(names) == 1, names
    return names[0]


def _run(ds: Dataset, scope: Scope | None = None) -> str:
    """Run the test feature over *scope* and return its run_id."""
    return run_feature(ds, _ReconcileFeature(), scope=scope).run_id


def _run_root(ds: Dataset, run_id: str) -> Path:
    return feature_run_root(ds, _storage(ds), run_id)


def test_fresh_run_reconciles_ok(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """A just-run feature recomputes to its own identifier: the second-hash-site guard."""
    del registered_feature
    _run(scenario_dataset)

    report = scenario_dataset.reconcile(only=("features",))

    assert not report.changed
    _only_finding(report, "ok")
    assert report.findings[0].old_address == report.findings[0].new_address


def test_a_run_over_a_time_window_reconciles_ok(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """The window is replayed from params.json, so the digest does not move."""
    del registered_feature
    _ = run_feature(
        scenario_dataset,
        _ReconcileFeature(),
        filter_start_time=0.1,
        filter_end_time=0.5,
    )

    report = scenario_dataset.reconcile(only=("features",))

    assert not report.changed
    _only_finding(report, "ok")


def test_stale_scheme_marker_is_refreshed(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """An older marker with an unchanged identifier is scheme_stale, and --apply heals it."""
    del registered_feature
    run_id = _run(scenario_dataset)
    run_root = _run_root(scenario_dataset, run_id)
    write_identity_scheme(run_root, "4")  # pretend it was minted under an older scheme

    report = scenario_dataset.reconcile()
    _only_finding(report, "scheme_stale")
    assert read_identity_scheme(run_root) == "4"  # dry run touched nothing

    applied = scenario_dataset.reconcile(apply=True)
    assert applied.findings[0].action == "marker_refreshed"
    assert read_identity_scheme(run_root) == FEATURE_IDENTITY_SCHEME
    # Idempotent: a second pass now finds it current.
    _only_finding(scenario_dataset.reconcile(), "ok")


def _fabricate_shifted_run(
    ds: Dataset, true_run_id: str, *, scheme: str | None, storage: str | None = None
) -> tuple[str, Path]:
    """Rewrite a run onto a wrong digest under *scheme*, to simulate a moved id.

    A single test run always writes the current digest, so a genuine machinery
    move cannot be produced in one process. Instead: rename the run's directory and
    index rows onto a deliberately-wrong digest and stamp an older (or absent)
    marker. Recompute from the untouched ``params.json`` then yields the *true*
    digest, which differs -- exactly the shape a real scheme change leaves behind.

    *storage* names the run's storage directory, where the dataset holds more than one.

    Returns ``(fake_run_id, true_run_root)`` -- where an ``--apply`` should land it.
    """
    version, digest = true_run_id.rsplit("-", 1)
    flipped = ("1" if digest[-1] == "0" else "0") + digest[1:]
    fake_run_id = f"{version}-{flipped}"
    storage = _storage(ds) if storage is None else storage
    true_root = feature_run_root(ds, storage, true_run_id)
    fake_root = feature_run_root(ds, storage, fake_run_id)
    _ = shutil.move(str(true_root), str(fake_root))
    index = feature_index(feature_index_path(ds, storage))
    _ = index.remap_run_id(
        true_run_id,
        fake_run_id,
        path_rewrite=lambda stored: ds.relative_to_root(fake_root / Path(stored).name),
    )
    if scheme is None:
        (fake_root / MARKER_NAME).unlink(missing_ok=True)
    else:
        write_identity_scheme(fake_root, scheme)
    return fake_run_id, true_root


def test_version_bump_stays_ok(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """A version bump is a new recipe, never a re-address of old bytes.

    The recomputed id keeps the run's recorded version, so bumping the class
    version leaves existing runs ``ok`` -- the new version is a fresh run the user
    makes deliberately, not a silent restamp of the old output.
    """
    ds = scenario_dataset
    old_run_id = _run(ds)
    old_root = _run_root(ds, old_run_id)

    registered_feature.version = "0.2"

    report = ds.reconcile(apply=True)
    _only_finding(report, "ok")
    assert old_root.exists()  # untouched, still under its recorded version


def test_scheme_change_relocates_the_run(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """A digest that moved under an older scheme is a pure, reversible re-address."""
    ds = scenario_dataset
    true_run_id = _run(ds)
    fake_run_id, true_root = _fabricate_shifted_run(ds, true_run_id, scheme="4")
    assert not true_root.exists()  # the run currently sits at the wrong digest

    preview = ds.reconcile()
    _only_finding(preview, "identity_shift_relocatable")
    assert preview.findings[0].new_address == true_run_id
    assert not true_root.exists()  # dry run moved nothing

    applied = ds.reconcile(apply=True)
    assert applied.findings[0].action == "relocated"
    assert true_root.exists()
    assert not _run_root(ds, fake_run_id).exists()
    assert read_identity_scheme(true_root) == FEATURE_IDENTITY_SCHEME
    assert applied.backups  # the index was backed up before the rewrite

    frame = feature_index(feature_index_path(ds, _storage(ds))).read(run_id=true_run_id)
    assert len(frame) == 2  # seq_a, seq_b
    for stored in frame["abs_path"]:
        assert ds.resolve_path(str(stored)).exists()

    _only_finding(ds.reconcile(), "ok")  # idempotent


def test_predates_marker_with_moved_digest_recomputes(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """A pre-marker run whose digest moved recomputes; it is never re-addressed."""
    del registered_feature
    ds = scenario_dataset
    true_run_id = _run(ds)
    _, true_root = _fabricate_shifted_run(ds, true_run_id, scheme=None)

    report = ds.reconcile(apply=True)
    _only_finding(report, "identity_shift_recompute")
    assert not true_root.exists()  # left where it is, for an ordinary run to redo

    again = ds.reconcile(apply=True)
    _only_finding(again, "identity_shift_recompute")
    assert report.changed and again.changed


def test_unexplained_digest_under_current_scheme_is_declined(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """A digest that moved under the *current* scheme with no upstream move is declined.

    That is a recorded recipe not reproducing its own identifier -- a corruption
    signal, not an honest shift -- so the reconciler refuses to guess at a move.
    """
    del registered_feature
    ds = scenario_dataset
    true_run_id = _run(ds)
    _, true_root = _fabricate_shifted_run(
        ds, true_run_id, scheme=FEATURE_IDENTITY_SCHEME
    )

    report = ds.reconcile(apply=True)
    _only_finding(report, "unresolvable_pre_provenance")
    assert not true_root.exists()  # nothing moved


def _zero_filled_identity(self: SpeedAngvel.Params) -> dict[str, object]:
    """The identity a smoothed speed had while a missing speed counted as 0."""
    dumped = Params.identity_dump(self)
    return self.drop_at_default(dumped, ("segment_col", "max_step_s"))


@pytest.mark.parametrize("scheme", ["6", FEATURE_IDENTITY_SCHEME])
def test_a_run_of_an_earlier_smoothing_is_recomputed_and_not_moved(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, scheme: str
) -> None:
    """Its stored values differ from what its recipe computes now."""
    ds = scenario_dataset
    params: dict[str, object] = {"smooth_window": 5}
    with monkeypatch.context() as earlier:
        earlier.setattr(SpeedAngvel.Params, "identity_dump", _zero_filled_identity)
        old_run_id = run_feature(ds, SpeedAngvel(params=params)).run_id
    assert old_run_id is not None
    old_root = feature_run_root(ds, "speed-angvel__from__tracks", old_run_id)
    write_identity_scheme(old_root, scheme)

    report = ds.reconcile(apply=True)

    _only_finding(report, "identity_shift_recompute")
    assert old_root.exists()
    assert run_feature(ds, SpeedAngvel(params=params)).run_id != old_run_id


def test_a_smoothed_run_of_the_current_rule_reconciles_ok(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    _ = run_feature(ds, SpeedAngvel(params={"smooth_window": 5}))

    _only_finding(ds.reconcile(), "ok")


_MORLET: dict[str, object] = {
    "method": "motionmapper",
    "omega0": 5.0,
    "cols": ["feat_a"],
}


@pytest.mark.parametrize("scheme", ["6", FEATURE_IDENTITY_SCHEME])
def test_a_run_of_the_earlier_morlet_kernel_is_recomputed_and_not_moved(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch, scheme: str
) -> None:
    """A ``motionmapper`` run without a ``kernel`` term holds other values.

    Such a run also carries the earlier feature version, which reconcile keeps.
    """
    ds = scenario_dataset
    current = IndividualWavelet.Params.identity_dump

    def without_kernel(self: IndividualWavelet.Params) -> dict[str, object]:
        return {k: v for k, v in current(self).items() if k != "kernel"}

    with monkeypatch.context() as earlier:
        earlier.setattr(IndividualWavelet.Params, "identity_dump", without_kernel)
        earlier.setattr(IndividualWavelet, "version", "0.2")
        inputs = IndividualWavelet.Inputs(("tracks",))
        old_run_id = run_feature(ds, IndividualWavelet(inputs, _MORLET)).run_id
    assert old_run_id is not None
    old_root = feature_run_root(ds, "individual-wavelet__from__tracks", old_run_id)
    write_identity_scheme(old_root, scheme)

    report = ds.reconcile(apply=True)

    _only_finding(report, "identity_shift_recompute")
    assert old_root.exists()


@pytest.mark.parametrize("kernel", ["sampled", "fourier"])
def test_a_morlet_run_of_either_kernel_reconciles_ok(
    scenario_dataset: Dataset, kernel: str
) -> None:
    ds = scenario_dataset
    inputs = IndividualWavelet.Inputs(("tracks",))
    params = {**_MORLET, "kernel": kernel}
    _ = run_feature(ds, IndividualWavelet(inputs, params))

    _only_finding(ds.reconcile(), "ok")


@pytest.mark.parametrize("scheme", ["6", FEATURE_IDENTITY_SCHEME])
def test_an_unstandardized_arhmm_fit_of_zero_filled_rows_is_not_moved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scheme: str
) -> None:
    """Such a fit without a ``missing_fill`` term read a missing value as 0."""
    ds = make_dataset(tmp_path / "dataset")
    add_moving_tracks(ds, "convert-test.0.1-aaaaaaaaaa", "s1", "s2")
    speeds = run_feature(ds, SpeedAngvel())
    current = ArHmmFeature.Params.identity_dump
    params: dict[str, object] = {"standardize": False, "n_states": 3, "n_iter": 5}

    def without_fill(self: ArHmmFeature.Params) -> dict[str, object]:
        return {k: v for k, v in current(self).items() if k != "missing_fill"}

    def fit() -> str:
        feature = ArHmmFeature(ArHmmFeature.Inputs((speeds,)), params)
        run_id = run_feature(ds, feature).run_id
        assert run_id is not None
        return run_id

    with monkeypatch.context() as earlier:
        earlier.setattr(ArHmmFeature.Params, "identity_dump", without_fill)
        old_run_id = fit()
    old_root = feature_run_root(
        ds, "arhmm__from__speed-angvel__from__tracks", old_run_id
    )
    write_identity_scheme(old_root, scheme)

    report = ds.reconcile(apply=True)

    (finding,) = [f for f in report.findings if f.old_address == old_run_id]
    assert finding.verdict == "identity_shift_recompute", finding
    assert old_root.exists()
    assert fit() != old_run_id


@pytest.mark.parametrize("moved", ["this pass", "an earlier pass"])
def test_an_unstandardized_arhmm_fit_is_not_moved_with_a_moved_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, moved: str
) -> None:
    """A move of an input leaves such a fit without ``missing_fill`` where it is."""
    ds = make_dataset(tmp_path / "dataset")
    variant = tracks_run_id(
        "convert-trex_npz", "0.1", convert_variant_payload({"threshold": 1})
    )
    add_moving_tracks(ds, variant, "s1", "s2")
    write_tracks_variant(
        ds.get_root("tracks"), variant, "convert-trex_npz", "0.1", {"threshold": 1}
    )
    speeds = Result(
        feature="speed-angvel__from__tracks",
        run_id=run_feature(ds, SpeedAngvel()).run_id,
    )

    def stacked(params: dict[str, object]) -> tuple[str, str]:
        feature = TemporalStackingFeature(
            TemporalStackingFeature.Inputs((speeds,)), params
        )
        made = run_feature(ds, feature)
        assert made.run_id is not None
        return made.feature, made.run_id

    first, second = stacked({}), stacked({"skip": 2, "half": 4})
    shifted = shift_feature_run(ds, *first)
    current = ArHmmFeature.Params.identity_dump
    params: dict[str, object] = {"standardize": False, "n_states": 3, "n_iter": 5}

    def without_fill(self: ArHmmFeature.Params) -> dict[str, object]:
        return {k: v for k, v in current(self).items() if k != "missing_fill"}

    def fit() -> str:
        inputs = ArHmmFeature.Inputs(
            (
                Result(feature=first[0], run_id=shifted.old_id),
                Result(feature=second[0], run_id=second[1]),
            )
        )
        run_id = run_feature(ds, ArHmmFeature(inputs, params)).run_id
        assert run_id is not None
        return run_id

    with monkeypatch.context() as earlier:
        earlier.setattr(ArHmmFeature.Params, "identity_dump", without_fill)
        old_run_id = fit()
    (old_root,) = ds.get_root("features").glob(f"arhmm*/{old_run_id}")
    write_identity_scheme(old_root, "6")
    if moved == "an earlier pass":
        # The first pass moves the input and does not see the fit, as when the
        # move of the fit failed.
        hidden = old_root.parent.rename(tmp_path / "hidden")
        _ = ds.reconcile(apply=True)
        _ = hidden.rename(old_root.parent)

    for apply in (False, True):
        report = ds.reconcile(apply=apply)

        (finding,) = [f for f in report.findings if f.old_address == old_run_id]
        assert finding.verdict == "identity_shift_recompute", (apply, finding)
        assert "before its values changed" in finding.reason, (apply, finding)
        assert old_root.exists()


def test_missing_provenance_is_never_relocated(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """A run whose params.json is gone is reported, never re-addressed on a guess."""
    del registered_feature
    ds = scenario_dataset
    old_run_id = _run(ds)
    old_root = _run_root(ds, old_run_id)
    (old_root / "params.json").unlink()

    applied = ds.reconcile(apply=True)
    _only_finding(applied, "unresolvable_pre_provenance")
    assert old_root.exists()  # the run stays put
    assert applied.findings[0].action == "reported"


# --- Tracks variants -------------------------------------------------------

_TRACKS_OP = "convert-testfmt"
_TRACKS_VERSION = "0.1"
_TRACKS_PARAMS: dict[str, object] = {"threshold": 1}


def _make_tracks_variant(
    ds: Dataset,
    run_id: str | None = None,
    *,
    source: Path | str = "",
    appearance_dim: int | None = None,
) -> str:
    """Build a tracks variant with a proper sidecar: parquet, index row, params.json."""
    variant = run_id or tracks_run_id(
        _TRACKS_OP, _TRACKS_VERSION, convert_variant_payload(_TRACKS_PARAMS)
    )
    add_tracks_variant(
        ds,
        variant,
        "seq_a",
        "seq_b",
        source=source,
        appearance_dim=appearance_dim,
        consumed_source_roots=() if source else ("tracks_raw",),
    )
    _ = write_tracks_variant(
        ds.get_root("tracks"), variant, _TRACKS_OP, _TRACKS_VERSION, _TRACKS_PARAMS
    )
    return variant


def _set_variant_scheme(variant_root: Path, scheme: str) -> None:
    sidecar = variant_root / "params.json"
    data = json.loads(sidecar.read_text())
    data["identity_scheme"] = scheme
    sidecar.write_text(json.dumps(data))


def _fabricate_tracks_shift(ds: Dataset, true_id: str, *, scheme: str) -> str:
    """Move a variant onto a wrong digest under *scheme*, simulating a moved id."""
    prefix, digest = true_id.rsplit("-", 1)
    fake_id = f"{prefix}-{('1' if digest[-1] == '0' else '0')}{digest[1:]}"
    root = ds.get_root("tracks")
    _ = shutil.move(str(root / true_id), str(root / fake_id))
    _ = tracks_index(tracks_index_path(ds)).remap_run_id(
        true_id,
        fake_id,
        path_rewrite=lambda stored: relocated_cell(
            ds, stored, root / true_id, root / fake_id
        ),
        path_columns=TracksReconciler.path_columns,
    )
    _set_variant_scheme(root / fake_id, scheme)
    return fake_id


def test_tracks_variant_reconciles_ok(scenario_dataset: Dataset) -> None:
    """A variant recomputes to its own id: the tracks second-hash-site guard."""
    _make_tracks_variant(scenario_dataset)
    report = scenario_dataset.reconcile(only=("tracks",))
    assert not report.changed
    _only_finding(report, "ok")


def _make_corrected_sleap_variant(
    ds: Dataset, tmp_path: Path, *, recorded: bool, revision: int = 2
) -> str:
    """A SLEAP variant converted from a promoted correction of *revision*.

    The variant's ``params.json`` holds the revision when *recorded* is true, and
    records none when it is false.
    """
    source = tmp_path / "raw" / f"corrected.rev{revision}.h5"
    source.parent.mkdir(exist_ok=True)
    _ = source.write_text("x")
    converter = SleapAnalysisH5Converter
    params = converter.Params().identity_dump()
    variant = tracks_run_id(
        converter_op(converter.src_format),
        converter.version,
        convert_variant_payload(params, revision),
    )
    add_tracks_variant(
        ds, variant, "seq_a", "seq_b", source=source, consumed_source_roots=()
    )
    ds.record_tracks_variant(
        TrackVariantRecord(
            variant,
            converter_op(converter.src_format),
            converter.version,
            params,
            correction=revision if recorded else 0,
        )
    )
    return variant


def test_a_corrected_sleap_variant_reconciles_ok(
    scenario_dataset: Dataset, tmp_path: Path
) -> None:
    ds = scenario_dataset
    variant = _make_corrected_sleap_variant(ds, tmp_path, recorded=True)
    recorded = json.loads((ds.get_root("tracks") / variant / "params.json").read_text())
    assert recorded["correction"] == 2

    report = ds.reconcile(only=("tracks",))

    assert not report.changed
    _only_finding(report, "ok")


def test_a_corrected_variant_whose_params_file_predates_the_record_reconciles_ok(
    scenario_dataset: Dataset, tmp_path: Path
) -> None:
    ds = scenario_dataset
    variant = _make_corrected_sleap_variant(ds, tmp_path, recorded=False)
    params_file = ds.get_root("tracks") / variant / "params.json"
    assert "correction" not in json.loads(params_file.read_text())

    report = ds.reconcile(only=("tracks",))

    assert not report.changed
    _only_finding(report, "ok")


def test_reconciling_a_variant_whose_params_file_predates_the_record_writes_nothing_back(
    scenario_dataset: Dataset, tmp_path: Path
) -> None:
    ds = scenario_dataset
    variant = _make_corrected_sleap_variant(ds, tmp_path, recorded=False)
    params_file = ds.get_root("tracks") / variant / "params.json"
    before = params_file.read_bytes()

    _ = ds.reconcile(apply=True, only=("tracks",))

    assert params_file.read_bytes() == before


def test_a_relocated_corrected_variant_keeps_its_correction(
    scenario_dataset: Dataset, tmp_path: Path
) -> None:
    ds = scenario_dataset
    true_id = _make_corrected_sleap_variant(ds, tmp_path, recorded=True)
    _ = _fabricate_tracks_shift(ds, true_id, scheme="1")

    applied = ds.reconcile(apply=True, only=("tracks",))

    assert [finding.action for finding in applied.findings] == ["relocated"]
    document = json.loads((ds.get_root("tracks") / true_id / "params.json").read_text())
    assert document["correction"] == 2
    _only_finding(ds.reconcile(only=("tracks",)), "ok")


def test_tracks_scheme_stale_is_refreshed(scenario_dataset: Dataset) -> None:
    """An older sidecar scheme with an unchanged digest is scheme_stale; --apply heals it."""
    ds = scenario_dataset
    variant = _make_tracks_variant(ds)
    variant_root = ds.get_root("tracks") / variant
    _set_variant_scheme(variant_root, "1")

    _only_finding(ds.reconcile(only=("tracks",)), "scheme_stale")

    applied = ds.reconcile(apply=True, only=("tracks",))
    assert applied.findings[0].action == "marker_refreshed"
    refreshed = json.loads((variant_root / "params.json").read_text())
    assert refreshed["identity_scheme"] == TRACKS_IDENTITY_SCHEME
    _only_finding(ds.reconcile(only=("tracks",)), "ok")


def test_tracks_variant_relocates(scenario_dataset: Dataset) -> None:
    """A digest that moved under an older scheme is a pure, reversible re-address."""
    ds = scenario_dataset
    true_id = _make_tracks_variant(ds)
    fake_id = _fabricate_tracks_shift(ds, true_id, scheme="1")
    root = ds.get_root("tracks")
    assert not (root / true_id).exists()

    _only_finding(ds.reconcile(only=("tracks",)), "identity_shift_relocatable")

    applied = ds.reconcile(apply=True, only=("tracks",))
    assert applied.findings[0].action == "relocated"
    assert applied.findings[0].new_address == true_id
    assert (root / true_id).exists()
    assert not (root / fake_id).exists()
    frame = tracks_index(tracks_index_path(ds)).read(run_id=true_id)
    assert len(frame) == 2
    for stored in frame["abs_path"]:
        assert ds.resolve_path(str(stored)).exists()
    _only_finding(ds.reconcile(only=("tracks",)), "ok")


def _tracks_cells(ds: Dataset, run_id: str) -> pd.DataFrame:
    return tracks_index(tracks_index_path(ds)).read(run_id=run_id).set_index("sequence")


def test_a_relocated_variant_keeps_its_appearance_tables(
    scenario_dataset: Dataset, tmp_path: Path
) -> None:
    """Each appearance cell keeps ``appearance/`` under the new root, and reads back."""
    ds = scenario_dataset
    source = tmp_path / "raw" / "tracks.csv"
    source.parent.mkdir()
    _ = source.write_text("x")
    true_id = _make_tracks_variant(ds, source=source, appearance_dim=4)
    expected = read_appearance(ds, true_id, ("", "seq_a"))
    assert expected is not None
    recorded_source = _tracks_cells(ds, true_id)["source_abs_path"].tolist()
    fake_id = _fabricate_tracks_shift(ds, true_id, scheme="1")

    applied = ds.reconcile(apply=True, only=("tracks",))

    assert [finding.action for finding in applied.findings] == ["relocated"]
    root = ds.get_root("tracks") / true_id
    cells = _tracks_cells(ds, true_id)
    for sequence in ("seq_a", "seq_b"):
        assert cells.loc[sequence, "abs_path"] == ds.relative_to_root(
            root / f"{sequence}.parquet"
        )
        assert cells.loc[sequence, "appearance_abs_path"] == ds.relative_to_root(
            appearance_path(root, sequence)
        )
    assert cells["source_abs_path"].tolist() == recorded_source
    assert read_appearance(ds, fake_id, ("", "seq_a")) is None
    table = read_appearance(ds, true_id, ("", "seq_a"))
    assert table is not None
    np.testing.assert_array_equal(table.vectors, expected.vectors)


def test_a_relocated_variant_keeps_its_blank_cells_blank(
    scenario_dataset: Dataset,
) -> None:
    """A row without an appearance table or a source keeps both cells blank."""
    ds = scenario_dataset
    true_id = _make_tracks_variant(ds)
    _ = _fabricate_tracks_shift(ds, true_id, scheme="1")

    _ = ds.reconcile(apply=True, only=("tracks",))

    cells = _tracks_cells(ds, true_id)
    assert cells["appearance_abs_path"].tolist() == ["", ""]
    assert cells["source_abs_path"].tolist() == ["", ""]
    assert read_appearance(ds, true_id, ("", "seq_a")) is None


def test_a_relocated_cell_keeps_its_subpath_under_the_new_root(
    scenario_dataset: Dataset, tmp_path: Path
) -> None:
    """A cell in the old root moves with its subpath; others are returned unchanged."""
    ds = scenario_dataset
    root = ds.get_root("tracks")
    old_root, new_root = root / "old", root / "new"
    outside = str(tmp_path / "raw" / "tracks.csv")

    def relocate(cell: str) -> str:
        return relocated_cell(ds, cell, old_root, new_root)

    assert relocate(ds.relative_to_root(old_root / "seq_a.parquet")) == (
        ds.relative_to_root(new_root / "seq_a.parquet")
    )
    assert relocate(ds.relative_to_root(old_root / "appearance" / "x.parquet")) == (
        ds.relative_to_root(new_root / "appearance" / "x.parquet")
    )
    assert relocate(outside) == outside
    assert relocate("") == ""
    assert relocate("/otherhost/ds/tracks/old/appearance/x.parquet") == (
        ds.relative_to_root(new_root / "appearance" / "x.parquet")
    )


def test_a_relocated_variant_repairs_cells_written_on_another_host(
    scenario_dataset: Dataset, tmp_path: Path
) -> None:
    """Absolute cells from another host map under the new root; the source stays."""
    ds = scenario_dataset
    source = tmp_path / "raw" / "tracks.csv"
    source.parent.mkdir()
    _ = source.write_text("x")
    true_id = _make_tracks_variant(ds, source=source, appearance_dim=4)
    fake_id = _fabricate_tracks_shift(ds, true_id, scheme="1")
    recorded_source = _tracks_cells(ds, fake_id)["source_abs_path"].tolist()
    stale = f"/otherhost/ds/tracks/{fake_id}"
    _ = tracks_index(tracks_index_path(ds)).remap_run_id(
        fake_id,
        fake_id,
        path_rewrite=lambda stored: stored.replace(
            ds.relative_to_root(ds.get_root("tracks") / fake_id), stale
        ),
        path_columns=("abs_path", "appearance_abs_path"),
    )
    stale_cells = _tracks_cells(ds, fake_id)
    assert stale_cells.loc["seq_a", "abs_path"] == f"{stale}/seq_a.parquet"

    applied = ds.reconcile(apply=True, only=("tracks",))

    assert [finding.action for finding in applied.findings] == ["relocated"]
    root = ds.get_root("tracks") / true_id
    cells = _tracks_cells(ds, true_id)
    for sequence in ("seq_a", "seq_b"):
        assert cells.loc[sequence, "abs_path"] == ds.relative_to_root(
            root / f"{sequence}.parquet"
        )
        assert cells.loc[sequence, "appearance_abs_path"] == ds.relative_to_root(
            appearance_path(root, sequence)
        )
    assert cells["source_abs_path"].tolist() == recorded_source


def test_reconcile_registers_no_appearance_table_as_a_variant(
    scenario_dataset: Dataset,
) -> None:
    """The ``appearance/`` directory is not a variant, and its cells are kept."""
    ds = scenario_dataset
    variant = _make_tracks_variant(ds, appearance_dim=4)
    before = _tracks_cells(ds, variant)

    report = ds.reconcile(apply=True, only=("tracks",))

    _only_finding(report, "ok")
    pd.testing.assert_frame_equal(_tracks_cells(ds, variant), before)


def test_an_assign_identities_variant_reconciles_ok(
    scenario_dataset: Dataset,
) -> None:
    """Its sidecar records the source, which is hashed as the upstream."""
    ds = scenario_dataset
    source = _make_tracks_variant(ds, appearance_dim=4)
    params = {
        "source_tracks_run_id": source,
        "references": [
            {"identity": "a", "entry": {"group": "", "sequence": "seq_a"}, "id": 0},
            {"identity": "b", "entry": {"group": "", "sequence": "seq_a"}, "id": 1},
        ],
    }
    _ = run_op(ds, "assign-identities", params, track=False)
    index = tracks_index(tracks_index_path(ds))
    (relabeled,) = {str(run_id) for run_id in index.read()["run_id"]} - {"", source}
    before = _tracks_cells(ds, relabeled)

    report = ds.reconcile(apply=True, only=("tracks",))

    verdicts = {finding.old_address: finding for finding in report.findings}
    assert verdicts[source].verdict == "ok"
    assert verdicts[relabeled].verdict == "ok", verdicts[relabeled]
    assert (ds.get_root("tracks") / relabeled).is_dir()
    pd.testing.assert_frame_equal(_tracks_cells(ds, relabeled), before)


# --- variants that an op computed from another variant ----------------------


def _chain_dataset(tmp_path: Path, *, labeled: bool) -> tuple[Dataset, str]:
    """A dataset with one pixel-space source, and arenas for its two sequences.

    Returns the dataset and the source variant, ``""`` for unlabeled tables.
    """
    ds = make_dataset(tmp_path / "chain", name="chain")
    source = (
        tracks_run_id(
            _TRACKS_OP, _TRACKS_VERSION, convert_variant_payload(_TRACKS_PARAMS)
        )
        if labeled
        else ""
    )
    for sequence in ("seq_a", "seq_b"):
        table = track_table("", sequence, n_ids=2)
        add_tracks_table(ds, source, table, std_format="mosaic_v1")
    if labeled:
        _ = write_tracks_variant(
            ds.get_root("tracks"), source, _TRACKS_OP, _TRACKS_VERSION, _TRACKS_PARAMS
        )
    layout = ArenaLayout.grid(xs=(0, 50), ys=(0, 50), capacity=None)
    for sequence in ("seq_a", "seq_b"):
        _ = ds.set_arena_layout(layout, group="", sequence=sequence)
    return ds, source


def _run_chained(ds: Dataset, kind: str, source: str | None) -> str:
    """Run the chained op *kind* over *source*, unset when None, and return its variant."""
    params: dict[str, object] = {}
    if kind == "resample-tracks":
        params["target_fps"] = 15.0
    if source is not None:
        params["source_tracks_run_id"] = source
    index = tracks_index(tracks_index_path(ds))
    before = {str(run_id) for run_id in index.read()["run_id"]}
    _ = run_op(ds, kind, params, track=False)
    (variant,) = {str(run_id) for run_id in index.read()["run_id"]} - before
    return variant


def _tracks_findings(report: object) -> dict[str, ReconcileFinding]:
    """The tracks finding of each variant of *report*, by the address it had."""
    assert isinstance(report, ReconcileReport)
    return {
        finding.old_address: finding
        for finding in report.findings
        if finding.key == "tracks"
    }


_CHAINED_KINDS = ["resample-tracks", "assign-arenas"]


@pytest.mark.parametrize(
    ("labeled", "asked"),
    [(True, "source"), (True, None), (False, None), (False, "")],
    ids=["named", "unset", "unset-unlabeled", "empty"],
)
@pytest.mark.parametrize("kind", _CHAINED_KINDS)
def test_a_chained_variant_and_the_run_that_reads_it_reconcile_ok(
    tmp_path: Path,
    registered_feature: type[Feature],
    kind: str,
    labeled: bool,
    asked: str | None,
) -> None:
    del registered_feature
    ds, source = _chain_dataset(tmp_path, labeled=labeled)
    given = source if asked == "source" else asked
    chained = _run_chained(ds, kind, given)
    sidecar = json.loads((ds.get_root("tracks") / chained / "params.json").read_text())
    assert sidecar["params"].get("source_tracks_run_id") == given
    run_id = run_feature(ds, _ReconcileFeature(), tracks_run_id=chained).run_id
    assert run_id is not None
    before = _tracks_cells(ds, chained)

    for apply in (False, True):
        report = ds.reconcile(apply=apply, only=("tracks", "features"))

        finding = _tracks_findings(report)[chained]
        assert finding.verdict == "ok", finding
        assert _feature_verdicts(report) == {run_id: "ok"}
    assert (ds.get_root("tracks") / chained).is_dir()
    pd.testing.assert_frame_equal(_tracks_cells(ds, chained), before)


def _set_source_cells(ds: Dataset, variant: str, cells: list[str]) -> None:
    """Set the ``source_abs_path`` of the rows of *variant*, in index order."""
    path = tracks_index_path(ds)
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.loc[frame["run_id"] == variant, "source_abs_path"] = cells
    frame.to_csv(path, index=False)


@pytest.mark.parametrize("scheme", [TRACKS_IDENTITY_SCHEME, "1"])
@pytest.mark.parametrize(
    "cells",
    [
        ["tracks/{source}/seq_a.parquet", "tracks/seq_b.parquet"],
        ["tracks/{source}/seq_a.parquet", ""],
        ["", ""],
        ["tracks/{other}/seq_a.parquet", "tracks/{other}/seq_b.parquet"],
    ],
    ids=["disagree", "one-blank", "blank", "other-variant"],
)
def test_a_record_without_a_source_that_the_rows_do_not_settle_is_unresolvable(
    tmp_path: Path,
    registered_feature: type[Feature],
    cells: list[str],
    scheme: str,
) -> None:
    del registered_feature
    ds, source = _chain_dataset(tmp_path, labeled=True)
    chained = _run_chained(ds, "resample-tracks", None)
    run_id = run_feature(ds, _ReconcileFeature(), tracks_run_id=chained).run_id
    assert run_id is not None
    other = "convert-trex_npz.0.2-bbbbbbbbbb"
    _set_source_cells(
        ds, chained, [cell.format(source=source, other=other) for cell in cells]
    )
    _set_variant_scheme(ds.get_root("tracks") / chained, scheme)

    report = ds.reconcile(apply=True, only=("tracks", "features"))

    finding = _tracks_findings(report)[chained]
    assert finding.verdict == "unresolvable_pre_provenance", finding
    assert finding.new_address == chained
    assert "the record names no source variant" in finding.reason
    settled = cells == ["tracks/{other}/seq_a.parquet", "tracks/{other}/seq_b.parquet"]
    assert ("does not reproduce its identifier" in finding.reason) is settled
    assert ("name no single one" in finding.reason) is not settled
    assert "predates" not in finding.reason
    assert not finding.reason.startswith("recompute failed:")
    assert "does not reproduce its own identifier" not in finding.reason
    assert (ds.get_root("tracks") / chained).is_dir()
    assert _feature_verdicts(report) == {run_id: "identity_shift_recompute"}


@pytest.mark.parametrize(
    ("labeled", "cell"),
    [
        (True, "/other/host/tracks/{source}/{sequence}.parquet"),
        (True, "C:\\data\\tracks\\{source}\\{sequence}.parquet"),
        (False, "/other/host/tracks/{sequence}.parquet"),
        (False, "C:\\data\\tracks\\{sequence}.parquet"),
    ],
    ids=["posix", "windows", "posix-unlabeled", "windows-unlabeled"],
)
def test_the_source_is_read_from_a_path_written_on_another_host(
    tmp_path: Path, labeled: bool, cell: str
) -> None:
    ds, source = _chain_dataset(tmp_path, labeled=labeled)
    chained = _run_chained(ds, "resample-tracks", None)
    _set_source_cells(
        ds,
        chained,
        [cell.format(source=source, sequence=name) for name in ("seq_a", "seq_b")],
    )

    finding = _tracks_findings(ds.reconcile(only=("tracks",)))[chained]

    assert finding.verdict == "ok", finding


@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
def test_an_old_scheme_chained_variant_moves_to_the_id_of_its_recorded_source(
    tmp_path: Path, apply: bool
) -> None:
    ds, source = _chain_dataset(tmp_path, labeled=True)
    true_id = _run_chained(ds, "resample-tracks", source)
    shifted = _fabricate_tracks_shift(ds, true_id, scheme="1")

    finding = _tracks_findings(ds.reconcile(apply=apply, only=("tracks",)))[shifted]

    assert finding.verdict == "identity_shift_relocatable", finding
    assert finding.new_address == true_id
    assert (ds.get_root("tracks") / true_id).is_dir() is apply


def test_an_old_scheme_record_without_a_source_is_refreshed(tmp_path: Path) -> None:
    ds, _ = _chain_dataset(tmp_path, labeled=True)
    chained = _run_chained(ds, "resample-tracks", None)
    _set_variant_scheme(ds.get_root("tracks") / chained, "1")

    report = ds.reconcile(apply=True, only=("tracks",))

    finding = _tracks_findings(report)[chained]
    assert finding.verdict == "scheme_stale", finding
    assert finding.action == "marker_refreshed"
    later = _tracks_findings(ds.reconcile(only=("tracks",)))[chained]
    assert later.verdict == "ok", later


@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
@pytest.mark.parametrize(
    ("middle_kind", "top_kind", "top_sorts_first"),
    [
        ("resample-tracks", "assign-arenas", True),
        ("assign-arenas", "resample-tracks", False),
    ],
)
def test_a_chained_variant_over_a_chained_one_that_moves_says_so(
    tmp_path: Path,
    middle_kind: str,
    top_kind: str,
    top_sorts_first: bool,
    apply: bool,
) -> None:
    ds, source = _chain_dataset(tmp_path, labeled=True)
    true_id = _run_chained(ds, middle_kind, source)
    middle = _fabricate_tracks_shift(ds, true_id, scheme="1")
    top = _run_chained(ds, top_kind, middle)
    assert (top < middle) is top_sorts_first

    findings = _tracks_findings(ds.reconcile(apply=apply, only=("tracks",)))

    assert findings[middle].verdict == "identity_shift_relocatable"
    assert findings[top].verdict == "ok", findings[top]
    assert f"its source {middle} moved to {true_id}" in findings[top].reason


def test_every_link_of_a_chain_names_the_move_below_it(tmp_path: Path) -> None:
    ds, source = _chain_dataset(tmp_path, labeled=True)
    ids = [source]
    for kind in ("resample-tracks", "assign-arenas", "resample-tracks"):
        true_id = _run_chained(ds, kind, ids[-1])
        ids.append(_fabricate_tracks_shift(ds, true_id, scheme="1"))

    findings = _tracks_findings(ds.reconcile(only=("tracks",)))

    for below, above in zip(ids[1:], ids[2:], strict=False):
        assert findings[above].verdict == "identity_shift_relocatable"
        assert f"its source {below} moved to" in findings[above].reason


@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
def test_a_chained_variant_that_moves_with_its_source_says_so(
    tmp_path: Path, apply: bool
) -> None:
    ds, true_id = _chain_dataset(tmp_path, labeled=True)
    source = _fabricate_tracks_shift(ds, true_id, scheme="1")
    chained_id = _run_chained(ds, "resample-tracks", source)
    chained = _fabricate_tracks_shift(ds, chained_id, scheme="1")

    findings = _tracks_findings(ds.reconcile(apply=apply, only=("tracks",)))

    finding = findings[chained]
    assert finding.verdict == "identity_shift_relocatable", finding
    assert finding.new_address == chained_id
    assert f"its source {source} moved to {true_id}" in finding.reason


def test_chained_records_that_cannot_be_ordered_are_all_reported(
    tmp_path: Path,
) -> None:
    ds, source = _chain_dataset(tmp_path, labeled=True)
    first = _run_chained(ds, "resample-tracks", source)
    second = _run_chained(ds, "assign-arenas", first)
    third = _run_chained(ds, "resample-tracks", second)
    record = ds.get_root("tracks") / first / "params.json"
    loop = json.loads(record.read_text())
    loop["params"]["source_tracks_run_id"] = second
    record.write_text(json.dumps(loop))
    (ds.get_root("tracks") / third / "params.json").write_text("{")

    report = ds.reconcile(only=("tracks",))

    assert not report.errors
    assert set(_tracks_findings(report)) == {source, first, second, third}


def test_a_record_with_a_source_that_does_not_reproduce_its_id_says_so(
    tmp_path: Path,
) -> None:
    ds, source = _chain_dataset(tmp_path, labeled=True)
    chained = _run_chained(ds, "resample-tracks", source)
    path = ds.get_root("tracks") / chained / "params.json"
    record = json.loads(path.read_text())
    record["params"]["target_fps"] = 16.0
    path.write_text(json.dumps(record))

    finding = _tracks_findings(ds.reconcile(only=("tracks",)))[chained]

    assert finding.verdict == "unresolvable_pre_provenance"
    assert "does not reproduce its own identifier" in finding.reason


@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
@pytest.mark.parametrize("named", [True, False], ids=["named", "unset"])
@pytest.mark.parametrize(
    ("kind", "sorts_before_source"),
    [("assign-arenas", True), ("resample-tracks", False)],
)
def test_a_chained_variant_whose_source_moves_stays_and_says_so(
    tmp_path: Path,
    registered_feature: type[Feature],
    kind: str,
    sorts_before_source: bool,
    named: bool,
    apply: bool,
) -> None:
    del registered_feature
    ds, true_id = _chain_dataset(tmp_path, labeled=True)
    source = _fabricate_tracks_shift(ds, true_id, scheme="1")
    chained = _run_chained(ds, kind, source if named else None)
    assert (chained < source) is sorts_before_source
    run_id = run_feature(ds, _ReconcileFeature(), tracks_run_id=chained).run_id
    assert run_id is not None

    report = ds.reconcile(apply=apply, only=("tracks", "features"))

    findings = _tracks_findings(report)
    assert findings[source].verdict == "identity_shift_relocatable"
    assert findings[source].new_address == true_id
    assert findings[chained].verdict == "ok", findings[chained]
    assert findings[chained].new_address == chained
    assert f"its source {source} moved to {true_id}" in findings[chained].reason
    assert f"a new run of {kind} from {true_id}" in findings[chained].reason
    assert _feature_verdicts(report) == {run_id: "ok"}

    again = ds.reconcile(apply=apply, only=("tracks", "features"))

    finding = _tracks_findings(again)[chained]
    assert finding.verdict == "ok", finding
    assert ("moved to" in finding.reason) is not apply
    assert _feature_verdicts(again) == {run_id: "ok"}
    assert (ds.get_root("tracks") / chained).is_dir()


def test_a_variant_directory_that_cannot_be_entered_is_reported_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused directory is an error of its own variant and ends no sweep."""
    ds, source = _chain_dataset(tmp_path, labeled=True)
    refused = _run_chained(ds, "resample-tracks", source)
    read_sidecar = reconcile_variants_module.read_variant_sidecar

    def refuse(path: Path) -> VariantSidecar | None:
        if path.parent.name == refused:
            raise PermissionError(13, "Permission denied", str(path))
        return read_sidecar(path)

    monkeypatch.setattr(reconcile_variants_module, "read_variant_sidecar", refuse)

    report = ds.reconcile(only=("tracks",))

    assert _tracks_findings(report)[source].verdict == "ok"
    (error,) = report.errors
    assert refused in error and "Permission denied" in error


def test_tracks_missing_sidecar_is_unresolvable(scenario_dataset: Dataset) -> None:
    """A variant with no sidecar cannot be recomputed, so it is reported, never moved."""
    ds = scenario_dataset
    variant = tracks_run_id(
        _TRACKS_OP, _TRACKS_VERSION, convert_variant_payload(_TRACKS_PARAMS)
    )
    add_tracks_variant(ds, variant, "seq_a")  # no write_tracks_variant -> no sidecar
    _only_finding(ds.reconcile(only=("tracks",)), "unresolvable_pre_provenance")


def test_tracks_move_cascades_into_features(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """A relocated tracks variant carries its feature consumers to new ids too."""
    del registered_feature
    ds = scenario_dataset
    # A variant sitting at a wrong digest under an older scheme, that a feature read.
    true_id = tracks_run_id(
        _TRACKS_OP, _TRACKS_VERSION, convert_variant_payload(_TRACKS_PARAMS)
    )
    prefix, digest = true_id.rsplit("-", 1)
    fake_id = f"{prefix}-{('1' if digest[-1] == '0' else '0')}{digest[1:]}"
    _ = _make_tracks_variant(ds, run_id=fake_id)
    _set_variant_scheme(ds.get_root("tracks") / fake_id, "1")

    feature_run_id = run_feature(ds, _ReconcileFeature()).run_id
    storage = _storage(ds)
    assert feature_run_root(ds, storage, feature_run_id).exists()

    applied = ds.reconcile(apply=True)
    by_key = {f.key: f for f in applied.findings}
    assert by_key["tracks"].verdict == "identity_shift_relocatable"
    assert by_key["tracks"].new_address == true_id
    assert by_key["features"].verdict == "identity_shift_relocatable"
    # The feature moved because its tracks input moved, not on its own.
    assert by_key["features"].old_address == feature_run_id
    assert by_key["features"].new_address != feature_run_id
    assert not feature_run_root(ds, storage, feature_run_id).exists()
    assert feature_run_root(ds, storage, by_key["features"].new_address).exists()
    # Idempotent once both have landed (identity kinds; the fixture's absolute
    # tracks paths are a separate, hygiene-pass concern).
    assert not ds.reconcile(only=("features", "tracks")).changed


def test_pre_tracks_term_run_is_not_declared_current(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """An equal digest is not evidence of sameness when a term was never recorded.

    A run minted before ``_resolved`` existed records no tracks variant, so
    ``_resolved_variants`` yields nothing and the recompute omits the ``_tracks``
    term -- reproducing the recorded digest by construction. The equality is an
    artifact of the missing term, not a confirmation of the recipe: a live run
    resolves the tracks index, finds the labelled variant, and mints a different
    identifier.

    Declaring such a run ``scheme_stale`` and refreshing its marker asserts it is
    current under a scheme whose identity for those inputs is a different digest,
    stranding it at an address nothing will address again while claiming the
    opposite. So the verdict must not be ``ok`` or ``scheme_stale``.
    """
    del registered_feature
    ds = scenario_dataset

    # The legacy shape: run against unlabelled tracks, then strip the provenance
    # block a run of that vintage never wrote and stamp the scheme it was minted
    # under.
    legacy_run_id = _run(ds)
    run_root = _run_root(ds, legacy_run_id)
    params_path = run_root / "params.json"
    recorded = json.loads(params_path.read_text())
    _ = recorded.pop("_resolved", None)
    params_path.write_text(json.dumps(recorded))
    write_identity_scheme(run_root, "1")

    # The migration that gives those entries a labelled variant.
    _ = _make_tracks_variant(ds)

    report = ds.reconcile(only=("features",))
    verdict = report.findings[0].verdict
    assert verdict not in {"ok", "scheme_stale"}, (
        f"reconcile declared a pre-_tracks-term run {verdict!r}; a live run mints "
        f"{run_feature(ds, _ReconcileFeature()).run_id!r}, not {legacy_run_id!r}"
    )


# --- Composition of the index-hygiene passes ------------------------------


def test_full_reconcile_composes_hygiene_passes(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """A full run folds in dangling-row and non-portable-path hygiene.

    The scenario fixture writes absolute tracks paths, so a full reconcile surfaces
    them under ``repathed`` (``make_portable``) while the identity findings stay
    ``ok``; a narrowed ``only`` run skips hygiene entirely.
    """
    del registered_feature
    ds = scenario_dataset
    _run(ds)

    preview = ds.reconcile()
    assert preview.changed
    assert preview.repathed  # the fixture's absolute tracks paths are surfaced
    assert all(f.verdict == "ok" for f in preview.findings)

    # Narrowing to one kind is a question about that kind, not the whole tree.
    assert not ds.reconcile(only=("features",)).repathed

    applied = ds.reconcile(apply=True)
    assert applied.repathed
    # Now portable: a second full run is clean.
    assert not ds.reconcile().changed


def test_a_relocated_run_keeps_the_attempt_that_produced_it(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """A re-address moves an artifact somebody else produced.

    ``_rewrite_provenance`` rebuilds ``params.json`` from scratch, so a stamp it
    did not carry forward would be silently replaced -- with this pass's empty
    execution and the reconciling toolkit's version. Every artifact would then
    claim it was computed by whichever mosaic last reconciled, which is the one
    thing the two keys exist to be able to deny.
    """
    ds = scenario_dataset
    true_run_id = _run(ds)
    recorded = json.loads((_run_root(ds, true_run_id) / "params.json").read_text())
    produced_by = str(recorded["_execution_id"])
    under = str(recorded["_mosaic_version"])
    assert produced_by, "fixture wrote no attempt to carry"

    fake_run_id, true_root = _fabricate_shifted_run(ds, true_run_id, scheme="5")
    _ = ds.reconcile(apply=True)

    moved = json.loads((true_root / "params.json").read_text())
    assert moved["_execution_id"] == produced_by
    assert moved["_mosaic_version"] == under
    assert fake_run_id not in str(true_root)


def test_a_relocated_run_keeps_the_entries_every_invocation_asked_for(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """The restamp rebuilds ``_scope`` from the latest invocation's scope.

    The inventory measures the run against ``asked``, which names the entries
    of the earlier invocations too.
    """
    del registered_feature
    ds = scenario_dataset
    _ = _run(ds, Scope(sequences=["seq_a"]))
    true_run_id = _run(ds, Scope(sequences=["seq_b"]))

    _, true_root = _fabricate_shifted_run(ds, true_run_id, scheme="5")
    _ = ds.reconcile(apply=True)

    moved = json.loads((true_root / "params.json").read_text())
    assert moved["_scope"]["entries"] == [["", "seq_b"]]
    assert moved["_scope"]["asked"] == [["", "seq_a"], ["", "seq_b"]]
    assert moved["_scope"]["asked_all"] is False


def test_a_relocated_run_keeps_the_behavior_revisions_it_read(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """The restamp carries ``_scope.behavior_reads``, from which a status read rebuilds the cells."""
    del registered_feature
    ds = scenario_dataset
    true_run_id = _run(ds)
    read = BehaviorReadRecord(
        key="7",
        origin_uuid="0b7c1d52-aaaa-bbbb-cccc-000000000001",
        revision=2,
        categories=[11, 12],
        tracks_run_id="convert-trex.0.2-1111111111",
    )
    params_path = _run_root(ds, true_run_id) / "params.json"
    recorded = json.loads(params_path.read_text())
    recorded["_scope"]["behavior_reads"] = [read.model_dump()]
    params_path.write_text(json.dumps(recorded))

    _, true_root = _fabricate_shifted_run(ds, true_run_id, scheme="5")
    _ = ds.reconcile(apply=True)

    moved = json.loads((true_root / "params.json").read_text())
    assert moved["_scope"]["behavior_reads"] == [read.model_dump()]


def _restamped_output_space(
    ds: Dataset, run_id: str, record: dict[str, str | None] | None
) -> dict[str, object]:
    """The ``params.json`` of a run after a relocation, its output-space key set first.

    *record* ``None`` removes the key, as a run stored before the record has it.
    """
    params_path = _run_root(ds, run_id) / "params.json"
    document = json.loads(params_path.read_text())
    if record is None:
        del document["_output_track_space"]
    else:
        document.update(record)
    params_path.write_text(json.dumps(document))
    _, true_root = _fabricate_shifted_run(ds, run_id, scheme="5")
    _ = ds.reconcile(apply=True)
    return json.loads((true_root / "params.json").read_text())


def test_a_relocated_run_keeps_the_output_space_it_recorded(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    del registered_feature
    ds = scenario_dataset
    moved = _restamped_output_space(ds, _run(ds), {"_output_track_space": "plane_cm"})

    assert moved["_output_track_space"] == "plane_cm"


def test_a_relocated_run_keeps_an_output_space_this_release_does_not_know(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """A space a later release records is carried as written, not rewritten as ``null``."""
    del registered_feature
    ds = scenario_dataset
    moved = _restamped_output_space(
        ds, _run(ds), {"_output_track_space": "a_space_of_a_later_release"}
    )

    assert moved["_output_track_space"] == "a_space_of_a_later_release"


def test_a_relocated_run_that_predates_the_output_space_record_stays_without_it(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    del registered_feature
    ds = scenario_dataset
    moved = _restamped_output_space(ds, _run(ds), None)

    assert "_output_track_space" not in moved


def test_a_relocated_run_keeps_the_neighbors_each_entry_read(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """The re-address rewrites the run id of each row and keeps its other cells."""
    del registered_feature
    ds = scenario_dataset
    true_run_id = _run(ds)
    path = feature_index_path(ds, _storage(ds))
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows["consumed_neighbors"] = "neighbors-of-" + rows["sequence"]
    rows.to_csv(path, index=False)

    _ = _fabricate_shifted_run(ds, true_run_id, scheme="5")
    _ = ds.reconcile(apply=True)

    moved = feature_index(path).read(run_id=true_run_id)
    assert dict(zip(moved["sequence"], moved["consumed_neighbors"], strict=True)) == {
        "seq_a": "neighbors-of-seq_a",
        "seq_b": "neighbors-of-seq_b",
    }


def test_a_relocated_run_keeps_the_model_state_each_entry_recorded(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    del registered_feature
    ds = scenario_dataset
    true_run_id = _run(ds)
    path = feature_index_path(ds, _storage(ds))
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows["consumed_model_state"] = "state-of-" + rows["sequence"]
    rows.to_csv(path, index=False)

    _ = _fabricate_shifted_run(ds, true_run_id, scheme="5")
    _ = ds.reconcile(apply=True)

    moved = feature_index(path).read(run_id=true_run_id)
    assert dict(zip(moved["sequence"], moved["consumed_model_state"], strict=True)) == {
        "seq_a": "state-of-seq_a",
        "seq_b": "state-of-seq_b",
    }


# --- Recorded params of a labels source -------------------------------------


class _LabelsReconcileFeature(_TracksFeature):
    """The reconcile test feature, with a labels source among its params."""

    name = "reconcile-labels-test"

    class Params(Params):
        labels: GroundTruthLabelsSource = Field(default_factory=GroundTruthLabelsSource)

    def __init__(
        self,
        inputs: "Inputs[TrackInput] | None" = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs if inputs is not None else self.Inputs(("tracks",))
        self.params = self.Params.from_overrides(params)


def test_a_run_recording_the_withdrawn_labels_keys_reconciles_as_ok(
    scenario_dataset: Dataset,
) -> None:
    """A run whose ``params.json`` spells ``source``, ``load`` and ``pattern`` rebuilds.

    Every labels source recorded those three keys at one value, and a run that
    recorded them keeps the identifier it was computed under.
    """
    ds = scenario_dataset
    for sequence in ("seq_a", "seq_b"):
        _ = add_labels(ds, "", sequence, [(0, 0, 1, 0)])
    with registered_features(_LabelsReconcileFeature):
        run_id = run_feature(ds, _LabelsReconcileFeature()).run_id
        assert run_id is not None
        params_path = _run_root(ds, run_id) / "params.json"
        recorded = json.loads(params_path.read_text())
        recorded["_params"]["labels"].update(
            {
                "source": "labels",
                "load": {"kind": "npz", "key": "labels", "transpose": False},
                "pattern": None,
            }
        )
        params_path.write_text(json.dumps(recorded))

        report = ds.reconcile(only=("features",))

    _only_finding(report, "ok")
    assert report.findings[0].old_address == report.findings[0].new_address


def test_a_run_recording_a_label_revision_reconciles_as_ok(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """A run named over a label revision term replays it from ``params.json``."""
    del registered_feature
    ds = scenario_dataset
    plain_id = _run(ds)
    term = LabelRevisionTerm(
        series="tags",
        origin_uuid="0b7c1d52-aaaa-bbbb-cccc-000000000001",
        key="dataset",
        digest="d" * 64,
        revision=2,
        payload_digest="p" * 64,
    )
    feature = _ReconcileFeature()
    assert compute_run_id(feature, None, None, ResolvedScope())[0] == plain_id
    termed_id = compute_run_id(
        feature,
        None,
        None,
        ResolvedScope(label_revisions=(term,)),
    )[0]
    assert termed_id != plain_id

    storage = _storage(ds)
    plain_root = feature_run_root(ds, storage, plain_id)
    termed_root = feature_run_root(ds, storage, termed_id)
    _ = shutil.move(str(plain_root), str(termed_root))
    _ = feature_index(feature_index_path(ds, storage)).remap_run_id(
        plain_id,
        termed_id,
        path_rewrite=lambda stored: ds.relative_to_root(
            termed_root / Path(stored).name
        ),
    )
    params_path = termed_root / "params.json"
    recorded = json.loads(params_path.read_text())
    recorded["_resolved"].append(
        {
            "where": "series[tags]",
            "feature": "",
            "run_id": None,
            "series": term.series,
            "key": term.key,
            "origin_uuid": term.origin_uuid,
            "revision": term.revision,
            "digest": term.digest,
            "payload_digest": term.payload_digest,
        }
    )
    params_path.write_text(json.dumps(recorded))

    report = ds.reconcile(apply=True)

    _only_finding(report, "ok")
    assert report.findings[0].new_address == termed_id
    assert termed_root.exists()


def test_a_run_recording_labels_content_reconciles_as_ok(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    """A run named over authored label content replays it from ``params.json``."""
    del registered_feature
    ds = scenario_dataset
    plain_id = _run(ds)
    feature = _ReconcileFeature()
    contented_id = compute_run_id(
        feature, None, None, ResolvedScope(labels_content=("a1b2c3d4e5",))
    )[0]
    assert contented_id != plain_id

    storage = _storage(ds)
    plain_root = feature_run_root(ds, storage, plain_id)
    contented_root = feature_run_root(ds, storage, contented_id)
    _ = shutil.move(str(plain_root), str(contented_root))
    _ = feature_index(feature_index_path(ds, storage)).remap_run_id(
        plain_id,
        contented_id,
        path_rewrite=lambda stored: ds.relative_to_root(
            contented_root / Path(stored).name
        ),
    )
    params_path = contented_root / "params.json"
    recorded = json.loads(params_path.read_text())
    recorded["_scope"]["labels_content"] = ["a1b2c3d4e5"]
    params_path.write_text(json.dumps(recorded))

    report = ds.reconcile(apply=True)

    _only_finding(report, "ok")
    assert report.findings[0].new_address == contented_id


class _TagReconcileFeature(_TracksFeature):
    """The reconcile test feature, reading the ``treatment`` sequence tag."""

    name = "reconcile-tag-test"
    consumed_roots: tuple[str, ...] = ("tags",)

    class Params(Params):
        pass

    def __init__(
        self,
        inputs: "Inputs[TrackInput] | None" = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs if inputs is not None else self.Inputs(("tracks",))
        self.params = self.Params.from_overrides(params)

    def tag_read(self) -> TagRead:
        return TagRead(sequence_tags=("treatment",), writes=frozenset())


class _AfterTagReconcileFeature(_StatelessFeature):
    """A feature that reads the run of :class:`_TagReconcileFeature`."""

    name = "reconcile-after-tag-test"

    class Inputs(Inputs[Result]):
        pass

    class Params(Params):
        pass

    def __init__(
        self,
        inputs: "Inputs[Result]",
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({"frame": df["frame"], "value": df["value"] * 2})


OLD_TAG_DIGEST = "e" * 64
"""A digest of the tag term as scheme 6 took it, over the values of every sequence."""


def _tags_run_of_scheme_six(ds: Dataset) -> Result[str]:
    """Run :class:`_TagReconcileFeature` and leave its run as scheme 6 left one.

    Its marker is ``"6"`` and its recorded tag term holds a digest that the scheme
    took over the tag values.
    """
    _ = write_tags(
        ds,
        tag_table(
            {("", "seq_a"): {"treatment": "a"}, ("", "seq_b"): {"treatment": "b"}},
            {"treatment": "categorical"},
        ),
    )
    result = run_feature(ds, _TagReconcileFeature())
    run_root = result_run_root(ds, result)
    write_identity_scheme(run_root, "6")
    params_path = run_root / "params.json"
    recorded = json.loads(params_path.read_text())
    for item in recorded["_resolved"]:
        if item["series"] == "tags":
            item["digest"] = OLD_TAG_DIGEST
    params_path.write_text(json.dumps(recorded))
    return result


def test_a_tag_run_of_scheme_six_is_recomputed_and_not_moved(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    with registered_features(_TagReconcileFeature, _AfterTagReconcileFeature):
        tags = _tags_run_of_scheme_six(ds)
        after = run_feature(ds, _AfterTagReconcileFeature(Inputs((tags,))))
        tags_root = result_run_root(ds, tags)

        report = ds.reconcile(apply=True, only=("features",))

    findings = {finding.old_address: finding for finding in report.findings}
    found = findings[tags.run_id or ""]
    assert found.verdict == "identity_shift_recompute"
    assert "digested over the tag values" in found.reason
    assert found.new_address == tags.run_id
    assert found.action == "reported"
    assert tags_root.is_dir()
    assert read_identity_scheme(tags_root) == "6"
    blocked = findings[after.run_id or ""]
    assert blocked.verdict == "identity_shift_recompute"
    assert "could not be re-addressed" in blocked.reason


def test_a_tag_run_of_the_current_scheme_reconciles_as_ok(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    with registered_features(_TagReconcileFeature):
        _ = write_tags(
            ds,
            tag_table(
                {("", "seq_a"): {"treatment": "a"}, ("", "seq_b"): {"treatment": "b"}},
                {"treatment": "categorical"},
            ),
        )
        _ = run_feature(ds, _TagReconcileFeature())

        report = ds.reconcile(apply=True, only=("features",))

    _only_finding(report, "ok")


def test_a_run_of_scheme_six_without_a_tag_term_has_its_marker_refreshed(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    del registered_feature
    run_id = _run(scenario_dataset)
    run_root = _run_root(scenario_dataset, run_id)
    write_identity_scheme(run_root, "6")

    report = scenario_dataset.reconcile(apply=True)

    _only_finding(report, "scheme_stale")
    assert report.findings[0].action == "marker_refreshed"
    assert read_identity_scheme(run_root) == "7"


# --- A copy whose linked dataset is away ------------------------------------

_RAW_INDEXES = ("tracks_raw", "media_raw", "labels_raw", "media")
"""The roots whose index files hold the rows a copy adopts."""


def _copy_with_source_away(tmp_path: Path) -> tuple[Dataset, str]:
    """A copy linking its source by an absolute path, and the source moved away."""
    source = converted_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy", relative=False)
    link_id = f"source-{source.uuid}"
    _ = source.base_dir.rename(tmp_path / "away")
    return Dataset(manifest_path=copy.manifest_path).load(), link_id


def _adopted_index_bytes(ds: Dataset) -> dict[str, bytes]:
    return {
        key: (ds.get_root(key) / "index.csv").read_bytes()
        for key in _RAW_INDEXES
        if (ds.get_root(key) / "index.csv").is_file()
    }


def test_a_copy_whose_source_is_away_keeps_its_adopted_rows_and_names_the_link(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy, link_id = _copy_with_source_away(tmp_path)
    before = _adopted_index_bytes(copy)
    assert before, "the copy adopted no rows"

    _ = copy.reconcile(apply=True)

    assert _adopted_index_bytes(copy) == before
    stderr = capsys.readouterr().err
    assert link_id in stderr
    assert "rewrite_index_paths" not in stderr


def _source_rows_with_an_offline_raw_source(
    tmp_path: Path, *, tracks_dir: Path | None = None
) -> Dataset:
    """Entries ``a`` and ``b`` as ``source`` rows, their raw files gone.

    The raw files lie outside the dataset. Each row's ``source_abs_path`` is
    therefore absolute, as its ``abs_path`` is when *tracks_dir* lies outside
    too. The ``tracks`` root holds no table.
    """
    ds, raw = converted_sleap_entries(
        tmp_path / "ds",
        ["a", "b"],
        raw_dir=tmp_path / "share",
        tracks_dir=tracks_dir,
    )
    as_source_rows(ds)
    for path in raw.values():
        path.unlink()
    _ = add_feature_run(ds, "demo", "0.1-0123456789", entries=[("", "a"), ("", "b")])
    return ds


@pytest.mark.parametrize("outside", [False, True])
def test_source_rows_of_an_offline_raw_source_leave_the_pruning_running(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], outside: bool
) -> None:
    """Also with a ``tracks`` root outside the dataset, whose paths are absolute."""
    ds = _source_rows_with_an_offline_raw_source(
        tmp_path, tracks_dir=tmp_path / "tables" if outside else None
    )
    index = feature_index(feature_index_path(ds, "demo"))
    ds.resolve_path(str(index.read().iloc[0]["abs_path"])).unlink()

    _ = ds.reconcile(apply=True)

    assert "rewrite_index_paths" not in capsys.readouterr().err
    assert list(index.read(validate_paths=False)["sequence"]) == ["b"]
    assert list(read_tracks_index(ds)["sequence"]) == ["a", "b"]


def test_a_copied_dataset_with_source_rows_still_skips_the_pruning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ds = _source_rows_with_an_offline_raw_source(tmp_path)
    index = feature_index(feature_index_path(ds, "demo"))
    rows = index.read(validate_paths=False)
    rows["abs_path"] = "/another-machine/demo/run.parquet"
    rows.to_csv(index.path, index=False)

    _ = ds.reconcile(apply=True)

    stderr = capsys.readouterr().err
    assert "1 index hold" in stderr
    assert len(index.read(validate_paths=False)) == 2


def test_reconcile_names_a_link_again_after_it_comes_back_and_goes_away(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy, link_id = _copy_with_source_away(tmp_path)
    _ = copy.reconcile()
    assert link_id in capsys.readouterr().err
    _ = copy.reconcile()
    assert link_id not in capsys.readouterr().err

    _ = (tmp_path / "away").rename(tmp_path / "source")
    _ = copy.reconcile()
    assert link_id not in capsys.readouterr().err

    _ = (tmp_path / "source").rename(tmp_path / "away")
    _ = copy.reconcile()
    assert link_id in capsys.readouterr().err


def test_a_foreign_path_in_a_reconcilable_index_still_skips_the_pruning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    copy, _link_id = _copy_with_source_away(tmp_path)
    _ = add_feature_run(copy, "demo", "0.1-0123456789", entries=CONVERTED_ENTRIES)
    index = feature_index(feature_index_path(copy, "demo"))
    rows = index.read(validate_paths=False)
    rows["abs_path"] = "/another-machine/demo/run.parquet"
    rows.to_csv(index.path, index=False)

    _ = copy.reconcile(apply=True)

    stderr = capsys.readouterr().err
    assert "rewrite_index_paths" in stderr
    assert "1 index hold" in stderr


# --- Rows merged before summary keys joined -----------------------------------


@pytest.fixture
def summary_join_steps() -> Iterator[None]:
    with registered_features(*JOIN_STEPS):
        yield


def _consumer_finding(report: object, run_id: str) -> object:
    """The finding of the run *run_id* in a features pass."""
    assert hasattr(report, "findings")
    found = [f for f in getattr(report, "findings") if f.old_address == run_id]
    assert len(found) == 1, found
    return found[0]


def test_reconcile_marks_the_rows_the_new_rule_merges_differently(
    scenario_dataset: Dataset, summary_join_steps: None
) -> None:
    del summary_join_steps
    ds = scenario_dataset
    result, _ = old_merged_run(ds, unjoined="seq_b")
    assert result.run_id is not None
    assert read_identity_scheme(result_run_root(ds, result)) == "6"

    _ = ds.reconcile(apply=True, only=("features",))

    assert summary_cells(ds, result) == {"seq_a": "legacy:arena", "seq_b": ""}
    assert read_identity_scheme(result_run_root(ds, result)) == "7"


def test_the_dry_run_counts_the_rows_it_would_mark_and_writes_nothing(
    scenario_dataset: Dataset, summary_join_steps: None
) -> None:
    del summary_join_steps
    ds = scenario_dataset
    result, _ = old_merged_run(ds, unjoined="seq_b")
    assert result.run_id is not None
    index = feature_index_path(ds, result.feature)
    before = index.read_bytes()

    report = ds.reconcile(only=("features",))

    finding = _consumer_finding(report, result.run_id)
    assert "would mark 1 entry(ies)" in getattr(finding, "reason")
    assert index.read_bytes() == before
    assert read_identity_scheme(result_run_root(ds, result)) == "6"
    assert not list(index.parent.glob("*.backup"))


def test_the_next_run_recomputes_the_marked_entries_alone(
    scenario_dataset: Dataset, summary_join_steps: None
) -> None:
    del summary_join_steps
    ds = scenario_dataset
    result, inputs = old_merged_run(ds, unjoined="seq_b")
    _ = ds.reconcile(apply=True, only=("features",))
    consumer = JoinConsumer(inputs)

    again = run_feature(ds, consumer)

    assert again.run_id == result.run_id
    assert consumer.apply_calls == 1
    assert summary_cells(ds, again) == {"seq_a": "arena", "seq_b": ""}


def _pending(ds: Dataset, result: Result[str]) -> frozenset[str] | None:
    """The rows the inventory notes as pending for the run *result* names, if any."""
    record = inventory(ds, kinds=["feature"]).record(
        FeatureRunRef(name=result.feature, run_id=str(result.run_id))
    )
    assert record is not None
    pending = record.extra.get("reconcile_pending")
    return None if pending is None else frozenset(pending)


def test_a_rerun_before_reconcile_recomputes_each_row_the_new_rule_merges_differently(
    scenario_dataset: Dataset, summary_join_steps: None
) -> None:
    del summary_join_steps
    ds = scenario_dataset
    result, inputs = old_merged_run(ds, unjoined="seq_b")
    root = result_run_root(ds, result)
    consumer = JoinConsumer(inputs)

    again = run_feature(ds, consumer)

    assert again.run_id == result.run_id
    assert consumer.apply_calls == 1
    assert summary_cells(ds, again) == {"seq_a": "arena", "seq_b": ""}
    assert read_identity_scheme(root) == "6"
    assert _pending(ds, result) == frozenset({"seq_a", "seq_b"})


def test_a_rerun_of_some_entries_leaves_the_marker_for_reconcile_to_raise(
    scenario_dataset: Dataset, summary_join_steps: None
) -> None:
    del summary_join_steps
    ds = scenario_dataset
    result, inputs = old_merged_run(ds, unjoined="seq_b")
    root = result_run_root(ds, result)
    scoped = JoinConsumer(inputs)

    _ = run_feature(ds, scoped, scope=Scope(sequences=["seq_b"]))

    assert scoped.apply_calls == 0
    assert read_identity_scheme(root) == "6"
    assert _pending(ds, result) == frozenset({"seq_a", "seq_b"})
    assert summary_cells(ds, result) == {"seq_a": "", "seq_b": ""}

    _ = ds.reconcile(apply=True, only=("features",))

    assert summary_cells(ds, result) == {"seq_a": "legacy:arena", "seq_b": ""}
    assert read_identity_scheme(root) == "7"
    assert _pending(ds, result) is None
    full = JoinConsumer(inputs)
    _ = run_feature(ds, full)
    assert full.apply_calls == 1
    assert summary_cells(ds, result) == {"seq_a": "arena", "seq_b": ""}


def test_a_rerun_of_a_run_reconcile_would_not_mark_writes_the_current_marker(
    scenario_dataset: Dataset,
    summary_join_steps: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mosaic.core.pipeline.graph import columns as graph_columns

    del summary_join_steps
    ds = scenario_dataset
    result, inputs = old_merged_run(ds, unjoined="seq_b")
    monkeypatch.setattr(graph_columns, "may_share_summary_key", no_summary_key)

    _ = run_feature(ds, JoinConsumer(inputs))

    assert read_identity_scheme(result_run_root(ds, result)) == "7"


def test_a_row_already_marked_keeps_its_mark(
    scenario_dataset: Dataset, summary_join_steps: None
) -> None:
    del summary_join_steps
    ds = scenario_dataset
    result, _ = old_merged_run(ds, unjoined="seq_b")
    assert result.run_id is not None
    _ = feature_index(feature_index_path(ds, result.feature)).update_entry_cells(
        result.run_id, {("", "seq_a"): {"consumed_summary_join": "legacy:bin_end"}}
    )

    _ = ds.reconcile(apply=True, only=("features",))

    assert summary_cells(ds, result) == {"seq_a": "legacy:bin_end", "seq_b": ""}


def test_a_run_whose_declarations_admit_no_shared_summary_key_is_not_read(
    scenario_dataset: Dataset,
    summary_join_steps: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mosaic.core.pipeline.graph import columns as graph_columns

    del summary_join_steps
    ds = scenario_dataset
    result, _ = old_merged_run(ds, unjoined="seq_b")
    monkeypatch.setattr(graph_columns, "may_share_summary_key", no_summary_key)
    footers = record_path_calls(monkeypatch, parquet_reader, "parse_footer")

    _ = ds.reconcile(apply=True, only=("features",))

    assert summary_cells(ds, result) == {"seq_a": "", "seq_b": ""}
    assert read_identity_scheme(result_run_root(ds, result)) == "7"
    assert [path for path in footers if path.name.startswith("seq_")] == []


def test_a_crash_after_the_marks_and_before_the_marker_leaves_the_run_selected(
    scenario_dataset: Dataset,
    summary_join_steps: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del summary_join_steps
    ds = scenario_dataset
    result, _ = old_merged_run(ds, unjoined="seq_b")
    root = result_run_root(ds, result)
    real = reconcile_features_module.write_identity_scheme

    def dies_on_the_consumer(run_root: Path, scheme: str) -> None:
        if run_root == root:
            raise KeyboardInterrupt
        real(run_root, scheme)

    with monkeypatch.context() as crashing:
        crashing.setattr(
            reconcile_features_module, "write_identity_scheme", dies_on_the_consumer
        )
        with pytest.raises(KeyboardInterrupt):
            _ = ds.reconcile(apply=True, only=("features",))

    assert summary_cells(ds, result) == {"seq_a": "legacy:arena", "seq_b": ""}
    assert read_identity_scheme(root) == "6"

    _ = ds.reconcile(apply=True, only=("features",))

    assert summary_cells(ds, result) == {"seq_a": "legacy:arena", "seq_b": ""}
    assert read_identity_scheme(root) == "7"


class _InputsRefused(ClassifiedError):
    """A classified failure of the catalog or the manifest."""

    error_kind = "not_found"


def _raising_manifest(error: Exception) -> Callable[..., object]:
    """An ``input_manifest`` that raises *error*, as it does for an input that is gone."""

    def build(*args: object, **kwargs: object) -> object:
        _ = args, kwargs
        raise error

    return build


_UNREADABLE_INPUTS = [
    pytest.param(
        FileNotFoundError("an upstream run was deleted by hand"), id="missing-run"
    ),
    pytest.param(ValueError("an upstream run was deleted by hand"), id="value"),
    pytest.param(
        _InputsRefused("an upstream run was deleted by hand"), id="classified"
    ),
    pytest.param(
        ParquetUnreadable(
            Path("a.parquet"), OSError("an upstream run was deleted by hand")
        ),
        id="parquet",
    ),
]


def _chain_over_a_shifted_variant(
    ds: Dataset,
) -> tuple[Result, JoinConsumer.Inputs, Result]:
    """Runs of the join steps over a variant that sits at a wrong digest.

    Every run moves with the variant, so each is relocatable. Returns the run of
    the consumer, its inputs (the runs of alpha and beta) and the run that reads
    the consumer.
    """
    true_id = tracks_run_id(
        _TRACKS_OP, _TRACKS_VERSION, convert_variant_payload(_TRACKS_PARAMS)
    )
    prefix, digest = true_id.rsplit("-", 1)
    shifted = f"{prefix}-{('1' if digest[-1] == '0' else '0')}{digest[1:]}"
    _ = _make_tracks_variant(ds, run_id=shifted)
    _set_variant_scheme(ds.get_root("tracks") / shifted, "1")
    consumer, inputs = old_merged_run(ds, unjoined="seq_b")
    reader = run_feature(ds, JoinDownstream(JoinDownstream.Inputs((consumer,))))
    return consumer, inputs, reader


def _feature_verdicts(report: object) -> dict[str, str]:
    """The verdict of each feature run in *report*, by the address it had."""
    assert hasattr(report, "findings")
    return {
        finding.old_address: finding.verdict
        for finding in getattr(report, "findings")
        if finding.key == "features"
    }


@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
@pytest.mark.parametrize("error", _UNREADABLE_INPUTS)
def test_a_run_whose_inputs_cannot_be_read_is_blocked_with_the_runs_that_read_it(
    scenario_dataset: Dataset,
    summary_join_steps: None,
    monkeypatch: pytest.MonkeyPatch,
    apply: bool,
    error: Exception,
) -> None:
    del summary_join_steps
    ds = scenario_dataset
    consumer, _, reader = _chain_over_a_shifted_variant(ds)
    monkeypatch.setattr(
        reconcile_features_module, "input_manifest", _raising_manifest(error)
    )

    report = ds.reconcile(apply=apply, only=("tracks", "features"))

    verdicts = _feature_verdicts(report)
    assert consumer.run_id is not None and reader.run_id is not None
    assert verdicts[consumer.run_id] == "unresolvable_pre_provenance"
    assert verdicts[reader.run_id] == "identity_shift_recompute"
    assert any("deleted by hand" in message for message in report.errors)
    assert result_run_root(ds, consumer).exists()
    assert result_run_root(ds, reader).exists()


def test_an_error_of_no_input_read_is_not_taken_for_an_unreadable_run(
    scenario_dataset: Dataset,
    summary_join_steps: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del summary_join_steps
    ds = scenario_dataset
    _ = _chain_over_a_shifted_variant(ds)
    monkeypatch.setattr(
        reconcile_features_module,
        "input_manifest",
        _raising_manifest(RuntimeError("a defect of the reconciler")),
    )

    with pytest.raises(RuntimeError, match="a defect of the reconciler"):
        _ = ds.reconcile(apply=True, only=("tracks", "features"))


def _named_runs_that_are_missing(ds: Dataset, run_root: Path) -> list[str]:
    """The upstream runs that the ``params.json`` of *run_root* names and no directory holds."""
    recorded = json.loads((run_root / "params.json").read_text())
    named = [
        (str(item["feature"]), str(item["run_id"]))
        for item in recorded["_resolved"]
        if item.get("feature") and item.get("run_id")
    ]
    return [
        run_id
        for feature, run_id in named
        if not feature_run_root(ds, feature, run_id).exists()
    ]


def _tracks_variants_named_and_missing(ds: Dataset, run_root: Path) -> list[str]:
    """The tracks variants that the ``params.json`` of *run_root* names and no index row holds."""
    recorded = json.loads((run_root / "params.json").read_text())
    named = [
        str(item["run_id"])
        for item in recorded["_resolved"]
        if item.get("where") == "inputs[tracks]" and item.get("run_id")
    ]
    held = {
        str(run_id) for run_id in tracks_index(tracks_index_path(ds)).read()["run_id"]
    }
    return [variant for variant in named if variant not in held]


@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
def test_a_variant_whose_new_address_is_taken_is_blocked_with_the_runs_that_read_it(
    scenario_dataset: Dataset, registered_feature: type[Feature], apply: bool
) -> None:
    del registered_feature
    ds = scenario_dataset
    true_id = tracks_run_id(
        _TRACKS_OP, _TRACKS_VERSION, convert_variant_payload(_TRACKS_PARAMS)
    )
    prefix, digest = true_id.rsplit("-", 1)
    shifted = f"{prefix}-{('1' if digest[-1] == '0' else '0')}{digest[1:]}"
    _ = _make_tracks_variant(ds, run_id=shifted)
    _set_variant_scheme(ds.get_root("tracks") / shifted, "1")
    run_id = run_feature(ds, _ReconcileFeature()).run_id
    assert run_id is not None
    (ds.get_root("tracks") / true_id).mkdir()

    report = ds.reconcile(apply=apply, only=("tracks", "features"))

    verdicts = {f.old_address: f.verdict for f in report.findings}
    assert verdicts[shifted] == "identity_shift_recompute"
    assert verdicts[run_id] == "identity_shift_recompute"
    assert any("target directory already exists" in e for e in report.errors)
    assert (ds.get_root("tracks") / shifted).is_dir()
    assert _tracks_variants_named_and_missing(ds, _run_root(ds, run_id)) == []


@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
def test_a_run_whose_new_address_is_taken_is_blocked_with_the_runs_that_read_it(
    scenario_dataset: Dataset,
    summary_join_steps: None,
    apply: bool,
) -> None:
    del summary_join_steps
    ds = scenario_dataset
    consumer, inputs, reader = _chain_over_a_shifted_variant(ds)
    alpha = inputs.root[0]
    assert isinstance(alpha, Result) and alpha.run_id is not None
    preview = ds.reconcile(only=("tracks", "features"))
    [moved] = [f for f in preview.findings if f.old_address == alpha.run_id]
    assert moved.verdict == "identity_shift_relocatable"
    feature_run_root(ds, alpha.feature, moved.new_address).mkdir()

    report = ds.reconcile(apply=apply, only=("tracks", "features"))

    verdicts = _feature_verdicts(report)
    assert consumer.run_id is not None and reader.run_id is not None
    assert verdicts[alpha.run_id] == "identity_shift_recompute"
    assert verdicts[consumer.run_id] == "identity_shift_recompute"
    assert verdicts[reader.run_id] == "identity_shift_recompute"
    for result in (alpha, consumer, reader):
        assert result_run_root(ds, result).exists()
    for result in (consumer, reader):
        assert _named_runs_that_are_missing(ds, result_run_root(ds, result)) == []


# --- Exclusion, interrupted moves and stopping at the first error ----------


def _shift_a_run(ds: Dataset) -> tuple[str, str]:
    """Run the test feature and move it onto a wrong digest, returning both ids."""
    true_run_id = _run(ds)
    fake_run_id, _ = _fabricate_shifted_run(ds, true_run_id, scheme="4")
    return fake_run_id, true_run_id


class _FailsOnce:
    """Stands in for ``IndexCSV.remap_run_id``, raising on its first call."""

    def __init__(self, original: Callable[..., int]) -> None:
        self._original = original
        self.calls = 0

    def __call__(
        self, index: IndexCSV[TracksIndexRow], *args: object, **kwargs: object
    ) -> int:
        self.calls += 1
        if self.calls == 1:
            raise OSError(28, "No space left on device")
        return self._original(index, *args, **kwargs)


def test_an_apply_refuses_while_a_run_holds_the_dataset(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    del registered_feature
    ds = scenario_dataset
    fake_run_id, _ = _shift_a_run(ds)

    with job_context(ds, kind="feature", target="reconcile-test"):
        preview = ds.reconcile(only=("features",))
        with pytest.raises(DatasetLockHeld, match="reconcile-test") as refused:
            _ = ds.reconcile(apply=True, only=("features",))

    assert "feature reconcile-test" in str(refused.value)
    _only_finding(preview, "identity_shift_relocatable")
    assert _run_root(ds, fake_run_id).exists()
    assert pending_moves(ds.base_dir) == []


def test_a_run_is_refused_while_reconcile_applies(
    scenario_dataset: Dataset,
    registered_feature: type[Feature],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del registered_feature
    ds = scenario_dataset
    refused: list[Exception] = []
    real_run_reconcile = reconcile_module.run_reconcile

    def attempt() -> None:
        try:
            _ = run_feature(ds, _ReconcileFeature())
        except DatasetLockHeld as error:
            refused.append(error)

    def run_reconcile_beside_a_run(
        reconcilers: list[IdentityReconciler],
        *,
        apply: bool,
        stop_on_error: bool = False,
    ) -> ReconcileReport:
        worker = threading.Thread(target=attempt)
        worker.start()
        worker.join()
        return real_run_reconcile(reconcilers, apply=apply, stop_on_error=stop_on_error)

    monkeypatch.setattr(reconcile_module, "run_reconcile", run_reconcile_beside_a_run)

    _ = ds.reconcile(apply=True, only=("features",))

    assert len(refused) == 1
    assert "reconcile" in str(refused[0])
    assert not list(ds.get_root("features").glob("*/index.csv"))


def test_an_apply_on_windows_runs_unlocked_beside_a_run(
    scenario_dataset: Dataset,
    registered_feature: type[Feature],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Windows has no record locks: neither side locks, and the pass still relocates."""
    del registered_feature
    ds = scenario_dataset
    fake_run_id, true_run_id = _shift_a_run(ds)
    dataset_lock_path(ds.base_dir).unlink(missing_ok=True)
    monkeypatch.setattr(sys, "platform", "win32")

    with job_context(ds, kind="feature", target="reconcile-test"):
        applied = ds.reconcile(apply=True, only=("features",))

    [done] = [f for f in applied.findings if f.old_address == fake_run_id]
    assert done.action == "relocated"
    assert _run_root(ds, true_run_id).exists()
    assert not _run_root(ds, fake_run_id).exists()
    assert pending_moves(ds.base_dir) == []
    assert not dataset_lock_path(ds.base_dir).exists()


def test_the_lock_is_free_again_after_an_apply(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    del registered_feature
    ds = scenario_dataset
    _ = _run(ds)

    _ = ds.reconcile(apply=True)

    with job_context(ds, kind="feature", target="reconcile-test"):
        pass


def _a_move_to_make(ds: Dataset) -> tuple[MoveRecord, ReconcileFinding]:
    record = MoveRecord(
        key="features",
        old_address="0.1-old",
        new_address="0.1-new",
        index_path=str(ds.base_dir / "index.csv"),
        old_root=str(ds.base_dir / "old"),
        new_root=str(ds.base_dir / "new"),
    )
    finding = ReconcileFinding(
        key="features",
        verdict="identity_shift_relocatable",
        old_address=record.old_address,
        new_address=record.new_address,
        index_path=Path(record.index_path),
        run_root=record.old_root,
        reason="moved",
    )
    return record, finding


def test_a_relocation_holds_its_record_through_the_move_and_deletes_it_last(
    scenario_dataset: Dataset,
) -> None:
    record, finding = _a_move_to_make(scenario_dataset)
    seen: list[list[MoveRecord]] = []

    def finish(made: MoveRecord) -> None:
        seen.append(pending_moves(scenario_dataset.base_dir))
        assert made == record

    relocated, errors = relocate_by_record(
        scenario_dataset, record, finding, finish, ReconcileState()
    )

    assert seen == [[record]]
    assert pending_moves(scenario_dataset.base_dir) == []
    assert (relocated.action, errors) == ("relocated", ())


def test_a_relocation_that_stops_mid_move_keeps_its_record(
    scenario_dataset: Dataset,
) -> None:
    record, finding = _a_move_to_make(scenario_dataset)

    def finish(made: MoveRecord) -> None:
        del made
        raise OSError("No space left")

    with pytest.raises(OSError, match="No space left"):
        _ = relocate_by_record(
            scenario_dataset, record, finding, finish, ReconcileState()
        )

    assert pending_moves(scenario_dataset.base_dir) == [record]


def test_a_move_cut_off_before_the_remap_is_completed_by_the_next_pass(
    scenario_dataset: Dataset,
    registered_feature: type[Feature],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del registered_feature
    ds = scenario_dataset
    fake_run_id, true_run_id = _shift_a_run(ds)
    index_path = feature_index_path(ds, _storage(ds))
    cut_off = _FailsOnce(IndexCSV[TracksIndexRow].remap_run_id)
    with monkeypatch.context() as patched:
        patched.setattr(IndexCSV, "remap_run_id", cut_off)
        (error,) = ds.reconcile(apply=True, only=("features",)).errors
    assert "No space left" in error
    true_root = _run_root(ds, true_run_id)
    assert true_root.exists()
    assert not _run_root(ds, fake_run_id).exists()
    assert len(feature_index(index_path).read(run_id=fake_run_id)) == 2
    assert [record.new_address for record in pending_moves(ds.base_dir)] == [
        true_run_id
    ]

    preview = ds.reconcile(only=("features",))
    assert pending_moves(ds.base_dir) != []
    assert len(feature_index(index_path).read(run_id=fake_run_id)) == 2
    [pending] = [f for f in preview.findings if f.old_address == fake_run_id]
    assert pending.verdict == "identity_shift_relocatable"
    assert pending.action == "none"
    assert "interrupted" in pending.reason

    finished = ds.reconcile(apply=True, only=("features",))

    [done] = [f for f in finished.findings if f.old_address == fake_run_id]
    assert done.action == "relocated"
    assert done.new_address == true_run_id
    assert "interrupted" in done.reason
    assert pending_moves(ds.base_dir) == []
    assert len(feature_index(index_path).read(run_id=true_run_id)) == 2
    assert fake_run_id not in set(feature_index(index_path).read()["run_id"])
    assert read_identity_scheme(true_root) == FEATURE_IDENTITY_SCHEME
    for stored in feature_index(index_path).read(run_id=true_run_id)["abs_path"]:
        assert ds.resolve_path(str(stored)).exists()
    _only_finding(ds.reconcile(only=("features",)), "ok")


def test_a_variant_move_cut_off_before_the_remap_is_completed_by_the_next_pass(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = scenario_dataset
    true_id = _make_tracks_variant(ds)
    fake_id = _fabricate_tracks_shift(ds, true_id, scheme="1")
    root = ds.get_root("tracks")
    cut_off = _FailsOnce(IndexCSV[TracksIndexRow].remap_run_id)
    with monkeypatch.context() as patched:
        patched.setattr(IndexCSV, "remap_run_id", cut_off)
        interrupted = ds.reconcile(apply=True, only=("tracks",))
    assert any("No space left" in error for error in interrupted.errors)
    assert (root / true_id).exists()
    assert len(tracks_index(tracks_index_path(ds)).read(run_id=fake_id)) == 2

    finished = ds.reconcile(apply=True, only=("tracks",))

    [done] = [f for f in finished.findings if f.old_address == fake_id]
    assert done.action == "relocated"
    assert pending_moves(ds.base_dir) == []
    frame = tracks_index(tracks_index_path(ds)).read(run_id=true_id)
    assert len(frame) == 2
    for stored in frame["abs_path"]:
        assert ds.resolve_path(str(stored)).exists()
    refreshed = json.loads((root / true_id / "params.json").read_text())
    assert refreshed["identity_scheme"] == TRACKS_IDENTITY_SCHEME
    _only_finding(ds.reconcile(only=("tracks",)), "ok")


def test_a_move_recorded_before_it_was_made_is_dropped_by_the_next_pass(
    scenario_dataset: Dataset,
    registered_feature: type[Feature],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stop before the move leaves the run in place and the pass moves it."""
    del registered_feature
    ds = scenario_dataset
    fake_run_id, true_run_id = _shift_a_run(ds)

    def refuse_to_move(source: str, destination: str) -> str:
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as patched:
        patched.setattr(reconcile_features_module.shutil, "move", refuse_to_move)
        (error,) = ds.reconcile(apply=True, only=("features",)).errors
    assert "Input/output error" in error
    assert _run_root(ds, fake_run_id).exists()
    assert len(pending_moves(ds.base_dir)) == 1

    finished = ds.reconcile(apply=True, only=("features",))

    assert [f.action for f in finished.findings] == ["relocated"]
    assert pending_moves(ds.base_dir) == []
    assert _run_root(ds, true_run_id).exists()


def test_a_run_whose_new_address_is_taken_names_the_one_to_remove(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    del registered_feature
    ds = scenario_dataset
    fake_run_id, true_run_id = _shift_a_run(ds)
    assert _run(ds) == true_run_id

    (error,) = ds.reconcile(apply=True, only=("features",)).errors

    assert f"{fake_run_id} -> {true_run_id}; target directory already exists" in error
    assert "the new run is there, and the old run can be removed" in error
    assert _run_root(ds, fake_run_id).exists()


def _leave_rows(index: Path, run_id: str, deleted: str) -> None:
    """Repeat the rows of *run_id* as a deleted run *deleted* left them."""
    rows = pd.read_csv(index, dtype=str, keep_default_na=False)
    left = rows[rows["run_id"] == run_id].copy()
    for column in ("run_id", "abs_path"):
        left[column] = left[column].str.replace(run_id, deleted)
    if "started_at" in left.columns:
        left["started_at"] = "2020-01-01T00:00:00+00:00"
    pd.concat([left, rows]).to_csv(index, index=False)


def test_a_relocated_run_drops_the_rows_that_a_deleted_one_left(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    del registered_feature
    ds = scenario_dataset
    fake_run_id, true_run_id = _shift_a_run(ds)
    index = feature_index_path(ds, _storage(ds))
    before = pd.read_csv(index, dtype=str, keep_default_na=False)
    _leave_rows(index, fake_run_id, true_run_id)

    report = ds.reconcile(apply=True, only=("features",))

    assert report.errors == ()
    after = pd.read_csv(index, dtype=str, keep_default_na=False)
    assert set(after["run_id"]) == {true_run_id}
    assert list(after["started_at"]) == list(before["started_at"])


@pytest.mark.parametrize("files_exist", [False, True])
def test_a_variant_of_an_older_scheme_drops_the_rows_of_a_deleted_one(
    scenario_dataset: Dataset, files_exist: bool
) -> None:
    ds = scenario_dataset
    fake_id, true_id = _shifted_variant(ds, "convert-afmt", target_taken=False)
    index = tracks_index_path(ds)
    _leave_rows(index, fake_id, true_id)
    if files_exist:
        rows = pd.read_csv(index, dtype=str, keep_default_na=False)
        (ds.base_dir / "kept.parquet").touch()
        rows.loc[rows["run_id"] == true_id, "abs_path"] = "kept.parquet"
        rows.to_csv(index, index=False)

    report = ds.reconcile(apply=True, only=("tracks",))

    after = pd.read_csv(index, dtype=str, keep_default_na=False)
    after = after[after["run_id"].isin([fake_id, true_id])]
    if files_exist:
        assert any("kept.parquet" in error for error in report.errors)
        assert (ds.get_root("tracks") / fake_id).is_dir()
        assert sorted(set(after["run_id"])) == sorted([fake_id, true_id])
    else:
        assert report.errors == ()
        assert set(after["run_id"]) == {true_id}
        assert sorted(after["sequence"]) == ["seq_a", "seq_b"]


def _shifted_variant(ds: Dataset, op: str, *, target_taken: bool) -> tuple[str, str]:
    """Add a variant of *op* that sits on a wrong digest under the old scheme."""
    params: dict[str, object] = {"threshold": 1}
    true_id = tracks_run_id(op, _TRACKS_VERSION, convert_variant_payload(params))
    prefix, digest = true_id.rsplit("-", 1)
    fake_id = f"{prefix}-{('1' if digest[-1] == '0' else '0')}{digest[1:]}"
    add_tracks_variant(ds, fake_id, "seq_a", "seq_b")
    _ = write_tracks_variant(
        ds.get_root("tracks"), fake_id, op, _TRACKS_VERSION, params
    )
    _set_variant_scheme(ds.get_root("tracks") / fake_id, "1")
    if target_taken:
        (ds.get_root("tracks") / true_id).mkdir()
    return fake_id, true_id


def test_apply_without_stop_on_error_goes_on_past_an_error(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    first, first_true = _shifted_variant(ds, "convert-afmt", target_taken=False)
    taken, _ = _shifted_variant(ds, "convert-bfmt", target_taken=True)
    last, last_true = _shifted_variant(ds, "convert-cfmt", target_taken=False)

    report = ds.reconcile(apply=True, only=("tracks",))

    assert any("target directory already exists" in e for e in report.errors)
    root = ds.get_root("tracks")
    assert (root / first_true).exists() and (root / last_true).exists()
    assert (root / taken).exists() and (root / first).exists() is False
    assert (root / last).exists() is False


def test_stop_on_error_stops_before_the_next_relocation(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    first, first_true = _shifted_variant(ds, "convert-afmt", target_taken=False)
    taken, _ = _shifted_variant(ds, "convert-bfmt", target_taken=True)
    last, last_true = _shifted_variant(ds, "convert-cfmt", target_taken=False)

    with pytest.raises(ReconcileStopped) as stopped:
        _ = ds.reconcile(apply=True, only=("tracks",), stop_on_error=True)

    root = ds.get_root("tracks")
    assert "target directory already exists" in str(stopped.value)
    assert [f.old_address for f in stopped.value.applied] == [first]
    assert [f.action for f in stopped.value.applied] == ["relocated"]
    assert first in str(stopped.value)
    assert (root / first_true).exists()
    assert (root / last).is_dir() and not (root / last_true).exists()
    assert (root / taken).is_dir()
    assert pending_moves(ds.base_dir) == []


def test_stop_on_error_and_recorded_moves_still_apply_on_windows(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = scenario_dataset
    first, first_true = _shifted_variant(ds, "convert-afmt", target_taken=False)
    _, _ = _shifted_variant(ds, "convert-bfmt", target_taken=True)
    last, last_true = _shifted_variant(ds, "convert-cfmt", target_taken=False)
    dataset_lock_path(ds.base_dir).unlink(missing_ok=True)
    monkeypatch.setattr(sys, "platform", "win32")

    with pytest.raises(ReconcileStopped) as stopped:
        _ = ds.reconcile(apply=True, only=("tracks",), stop_on_error=True)

    root = ds.get_root("tracks")
    assert [f.old_address for f in stopped.value.applied] == [first]
    assert (root / first_true).exists()
    assert (root / last).is_dir() and not (root / last_true).exists()
    assert pending_moves(ds.base_dir) == []
    assert not dataset_lock_path(ds.base_dir).exists()


def test_a_dry_run_collects_every_error_whatever_stop_on_error_says(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    _ = _shifted_variant(ds, "convert-afmt", target_taken=True)
    _ = _shifted_variant(ds, "convert-bfmt", target_taken=True)

    report = ds.reconcile(only=("tracks",), stop_on_error=True)

    assert len(report.errors) == 2


def test_stop_on_error_names_what_earlier_kinds_applied(
    scenario_dataset: Dataset, registered_feature: type[Feature]
) -> None:
    del registered_feature
    ds = scenario_dataset
    fake_run_id, true_run_id = _shift_a_run(ds)
    _run_root(ds, true_run_id).mkdir()
    variant, variant_true = _shifted_variant(ds, "convert-afmt", target_taken=False)

    with pytest.raises(ReconcileStopped) as stopped:
        _ = ds.reconcile(apply=True, only=("tracks", "features"), stop_on_error=True)

    assert [f.old_address for f in stopped.value.applied] == [variant]
    assert (ds.get_root("tracks") / variant_true).exists()
    assert _run_root(ds, fake_run_id).exists()


# --- Runs of a step that declares how its later inputs merge -------------------------

_KEEP_DROP = InputJoin(missing="keep", extra="drop")
_REFUSING = InputJoin()


@pytest.fixture
def declared_join_steps() -> Iterator[None]:
    with registered_features(BinnedRows, EchoFeature):
        yield


def _recorded_join(root: Path) -> object:
    """The ``_join`` that the run at *root* records."""
    return json.loads((root / "params.json").read_text())["_join"]


@pytest.mark.parametrize("join", [None, _KEEP_DROP, _REFUSING], ids=str)
def test_a_declared_run_replays_to_its_own_id_and_an_undeclared_one_keeps_its_id(
    tmp_path: Path, declared_join_steps: None, join: InputJoin | None
) -> None:
    del declared_join_steps
    ds = declared_join_dataset(tmp_path, "s1", "s2")
    first, second = binned_run(ds, "a"), binned_run(ds, "b")
    result = run_feature(ds, echo_of(first, second), join=join)
    root = feature_run_root(ds, result.feature, str(result.run_id))
    recorded = _recorded_join(root)

    report = ds.reconcile(apply=True, only=("features",))

    mine = [f for f in report.findings if f.old_address == result.run_id]
    assert [f.verdict for f in mine] == ["ok"], report.findings
    assert root.exists()
    assert _recorded_join(root) == recorded


def test_a_relocated_declared_run_lands_on_its_id_and_keeps_its_join(
    tmp_path: Path, declared_join_steps: None
) -> None:
    del declared_join_steps
    ds = declared_join_dataset(tmp_path, "s1", "s2")
    first, second = binned_run(ds, "a"), binned_run(ds, "b")
    result = run_feature(ds, echo_of(first, second), join=_KEEP_DROP)
    assert result.run_id is not None
    _, true_root = _fabricate_shifted_run(
        ds, result.run_id, scheme="5", storage=result.feature
    )

    applied = ds.reconcile(apply=True, only=("features",))

    assert true_root.exists(), applied.findings
    assert _recorded_join(true_root) == {"missing": "keep", "extra": "drop"}
    assert not ds.reconcile(only=("features",)).changed


def test_the_marks_of_a_declared_run_read_the_merge_as_it_declares_it(
    tmp_path: Path, declared_join_steps: None
) -> None:
    """An input that holds no row is left out of the undeclared merge and kept in the declared one."""
    del declared_join_steps
    ds = declared_join_dataset(tmp_path, "s1", "s2")
    first = binned_run(ds, "a")
    second = binned_run(ds, "b", skip={"s1": (0, 1, 2)})
    result = run_feature(ds, echo_of(first, second), join=_KEEP_DROP)
    assert result.run_id is not None
    root = feature_run_root(ds, result.feature, result.run_id)
    write_identity_scheme(root, "6")
    _ = feature_index(feature_index_path(ds, result.feature)).update_cells(
        result.run_id, {"consumed_summary_join": ""}
    )

    _ = ds.reconcile(apply=True, only=("features",))

    marked = feature_index(feature_index_path(ds, result.feature)).read(
        run_id=result.run_id
    )
    cells = dict(zip(marked["sequence"], marked["consumed_summary_join"], strict=True))
    assert cells == {
        "s1": f"{LEGACY_SUMMARY_JOIN}bin_end,bin_start",
        "s2": f"{LEGACY_SUMMARY_JOIN}bin_end,bin_start",
    }


def test_the_drift_check_of_a_declared_run_holds_an_entry_only_input_0_holds(
    tmp_path: Path,
) -> None:
    ds = declared_join_dataset(tmp_path, "s1", "s2")
    only_s1 = Scope(entries=[("g", "s1")])
    first, second = binned_run(ds, "a"), binned_run(ds, "b", scope=only_s1)
    declared = run_feature(ds, echo_of(first, second), join=InputJoin())
    undeclared = run_feature(ds, echo_of(first, second))
    entries = [("g", "s1"), ("g", "s2")]

    def held(result: Result[str]) -> frozenset[tuple[str, str]]:
        assert result.run_id is not None
        params = read_run_params(
            feature_run_root(ds, result.feature, result.run_id)
        ).params
        return current_entry_cells(DriftReads(ds), params, entries)[1]

    assert held(declared) == {("g", "s1"), ("g", "s2")}
    assert held(undeclared) == {("g", "s1")}


# --- rows files that no generation names ------------------------------------------

ROWS_INDEX = "extras/keys/index.csv"
SECOND_ROWS_INDEX = "extras/others/index.csv"
ROWS_BATCH = "array-9001"
OTHER_ROWS_BATCH = "array-9002"


def _rows_file_of(ds: Dataset, batch: str, number: int, *keys: str) -> str:
    """Write an ended attempt of *batch* that appends *keys*, and return its id."""
    return write_attempt(
        ds.base_dir,
        batch,
        execution_id(number),
        [key_append(ROWS_INDEX, *keys)],
    ).execution_id


def test_an_apply_refuses_while_a_rows_file_belongs_to_an_attempt_no_record_names(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    first = _rows_file_of(ds, ROWS_BATCH, 1, "a")
    second = _rows_file_of(ds, ROWS_BATCH, 2, "b")
    other = _rows_file_of(ds, OTHER_ROWS_BATCH, 3, "c")

    with pytest.raises(UncommittedRows) as refused:
        _ = ds.reconcile(apply=True)

    message = str(refused.value)
    assert (
        f"mosaic runs commit -m dataset.yaml --batch {ROWS_BATCH} --attempt {first} --attempt {second}"
        in message
    )
    assert (
        f"mosaic runs commit -m dataset.yaml --batch {OTHER_ROWS_BATCH} --attempt {other}"
        in message
    )
    assert message.index(ROWS_BATCH) < message.index(OTHER_ROWS_BATCH)
    detail = refused.value.error_detail()
    assert detail is not None
    assert detail["batches"] == [ROWS_BATCH, OTHER_ROWS_BATCH]
    assert pending_moves(ds.base_dir) == []


def test_a_dry_run_reports_while_a_rows_file_is_uncommitted(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    _ = _rows_file_of(ds, ROWS_BATCH, 1, "a")

    report = ds.reconcile()

    assert not report.applied


def test_an_apply_goes_on_once_the_batch_is_committed(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    attempt = _rows_file_of(ds, ROWS_BATCH, 1, "a")
    with pytest.raises(UncommittedRows):
        _ = ds.reconcile(apply=True)

    ran = commit(ds, [attempt], batch=ROWS_BATCH)

    assert ran.outcome.status == "finished"
    assert ds.reconcile(apply=True).applied


def test_an_apply_refuses_while_one_of_the_indexes_a_rows_file_names_lacks_it(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    written = write_attempt(
        ds.base_dir,
        ROWS_BATCH,
        execution_id(1),
        [key_append(ROWS_INDEX, "a"), key_append(SECOND_ROWS_INDEX, "b")],
    )
    _ = commit_over(
        OsView(),
        ds.base_dir,
        ds.base_dir / ROWS_INDEX,
        rows_build(ds.base_dir, written.relative, 1, 2, ROWS_INDEX),
        SteppedClock(),
    )
    with pytest.raises(UncommittedRows):
        _ = ds.reconcile(apply=True)

    _ = commit_over(
        OsView(),
        ds.base_dir,
        ds.base_dir / SECOND_ROWS_INDEX,
        rows_build(ds.base_dir, written.relative, 1, 2, SECOND_ROWS_INDEX),
        SteppedClock(),
    )

    assert ds.reconcile(apply=True).applied


def test_an_apply_does_not_wait_on_a_rows_file_the_commit_left_out(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE

    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "30")
    ds = scenario_dataset
    lost = write_process(
        ds.base_dir,
        ROWS_BATCH,
        execution_id(1),
        "PROCESS001",
        [key_append(ROWS_INDEX, "lost")],
        ending="killed",
        task="0",
    )
    _ = write_attempt(
        ds.base_dir,
        ROWS_BATCH,
        execution_id(2),
        [key_append(ROWS_INDEX, "a")],
        task="0",
    )
    ran = commit_expecting(ds, 1, batch=ROWS_BATCH)
    assert ran.outcome.files_left_out == (lost.relative,)

    assert ds.reconcile(apply=True).applied


def test_an_apply_waits_on_a_rows_file_of_parameters_alone_until_a_generation_names_it(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    written = write_attempt(
        ds.base_dir,
        ROWS_BATCH,
        execution_id(1),
        [params_record(ROWS_INDEX, "r", "a")],
    )
    with pytest.raises(UncommittedRows):
        _ = ds.reconcile(apply=True)

    _ = commit_over(
        OsView(),
        ds.base_dir,
        ds.base_dir / ROWS_INDEX,
        rows_build(ds.base_dir, written.relative, 1, 1, ROWS_INDEX),
        SteppedClock(),
    )

    assert ds.reconcile(apply=True).applied


def test_an_apply_ignores_a_range_in_the_direct_directory_that_no_record_names(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    _ = record_direct(ds.base_dir, [key_append(ROWS_INDEX, "a")])
    end_direct_files()
    assert list((ds.base_dir / ".mosaic" / "rows" / "direct").glob("*.jsonl"))

    assert ds.reconcile(apply=True).applied


def test_an_apply_goes_on_over_a_record_that_retention_deleted(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE

    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "30")
    ds = scenario_dataset
    index = ds.base_dir / ROWS_INDEX
    attempts: list[WrittenAttempt] = []
    for number in (1, 2, 3, 4):
        batch = f"array-{9000 + number}"
        attempts.append(
            write_attempt(
                ds.base_dir,
                batch,
                execution_id(number),
                [key_append(ROWS_INDEX, f"k{number}")],
            )
        )
        _ = commit(ds, [attempts[-1]], batch=batch)
    held = record_numbers(ds.base_dir, index)
    age_records(ds.base_dir, index, *held[:-1])
    directory = generation_directory(ds.base_dir, index)
    naming: list[int] = []
    for number in held:
        record = parse_generation_record((directory / f"{number}.json").read_bytes())
        assert record is not None
        if any(item.file == attempts[1].relative for item in record.applied):
            naming.append(number)
    assert len(naming) == 1
    (directory / f"{naming[0]}.json").unlink()
    attempts[1].path.unlink()
    later = _rows_file_of(ds, "array-9009", 9, "late")

    ran = commit(ds, [later], batch="array-9009")

    assert ran.outcome.status == "finished"
    assert ds.reconcile(apply=True).applied


def test_an_apply_ignores_the_committed_file_of_a_killed_attempt_after_its_records_expired(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    index = ds.base_dir / ROWS_INDEX
    killed = write_attempt(
        ds.base_dir,
        ROWS_BATCH,
        execution_id(1),
        [key_append(ROWS_INDEX, "a")],
        ending="launcher",
    )
    _ = commit(ds, [killed], batch=ROWS_BATCH)
    for number in (2, 3, 4):
        batch = f"array-{9000 + number}"
        attempt = _rows_file_of(ds, batch, number, f"k{number}")
        _ = commit(ds, [attempt], batch=batch)
    age_records(ds.base_dir, index, *record_numbers(ds.base_dir, index))
    for number in (5, 6):
        batch = f"array-{9000 + number}"
        attempt = _rows_file_of(ds, batch, number, f"k{number}")
        _ = commit(ds, [attempt], batch=batch)

    assert killed.path.exists()
    assert refuse_uncommitted_rows(ds.base_dir) is None
    assert ds.reconcile(apply=True).applied


def test_the_command_counts_the_tasks_of_every_file_of_the_batch(
    scenario_dataset: Dataset,
) -> None:
    ds = scenario_dataset
    for task in range(3):
        _ = write_attempt(
            ds.base_dir,
            ROWS_BATCH,
            execution_id(task + 1),
            [key_append(ROWS_INDEX, f"t{task}")],
            task=str(task),
        )
    ran = commit_expecting(ds, 3, batch=ROWS_BATCH)
    assert ran.outcome.status == "finished"
    commit_log = run_log_path(ds.base_dir, commit_execution_id(ROWS_BATCH))
    with commit_log.open("a", encoding="utf-8") as stream:
        for event in ("started", "failed"):
            stream.write(json.dumps({"t": now_iso(), "ev": event}) + "\n")
    assert batch_commit_state(ds.base_dir, ROWS_BATCH).status == "failed"
    _ = write_attempt(
        ds.base_dir,
        ROWS_BATCH,
        execution_id(4),
        [key_append(ROWS_INDEX, "again")],
        task="0",
    )

    with pytest.raises(UncommittedRows) as refused:
        refuse_uncommitted_rows(ds.base_dir)

    assert f"--batch {ROWS_BATCH} --expect-tasks 3" in str(refused.value)


# --- Moves of a tracks variant whose rows are converted when they are read ----


@pytest.fixture
def read_converters() -> Iterator[None]:
    """The converters of :func:`converted_read_dataset`."""
    with registered_read_converters():
        yield


def _shifted_source_variant(
    tmp_path: Path,
    *,
    while_stored: Callable[[Dataset], None] | None = None,
    source: list[tuple[str, str]] | None = None,
) -> tuple[Dataset, str, str]:
    """A converted variant of entries ``a`` and ``b``, shifted, as ``source`` rows.

    *while_stored* runs over the shifted variant before its tables are removed:
    a ``source`` row cannot be read under an id that its params do not name.
    *source* names the entries whose rows become ``source`` rows, all of them
    where it is ``None``. The other rows keep their tables.

    Returns:
        The dataset, the id the variant stands at and the id its params name.
    """
    ds = converted_read_dataset(tmp_path / "ds", ["a", "b"], columns={"feat_a": 1.0})
    true_id = str(read_tracks_index(ds)["run_id"].iloc[0])
    fake_id = _fabricate_tracks_shift(ds, true_id, scheme="1")
    if while_stored is not None:
        while_stored(ds)
    as_source_rows(ds, source)
    return ds, fake_id, true_id


def _cut_off_move(ds: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop an apply pass after the directory moved and before the rows did."""
    cut_off = _FailsOnce(IndexCSV[TracksIndexRow].remap_run_id)
    with monkeypatch.context() as patched:
        patched.setattr(IndexCSV, "remap_run_id", cut_off)
        report = ds.reconcile(apply=True, only=("tracks",))
    assert any("No space left" in error for error in report.errors)


def _rows_by_variant(ds: Dataset) -> dict[tuple[str, str], dict[str, str]]:
    """The cells of each tracks row, by run id and sequence."""
    return {
        (record["run_id"], record["sequence"]): record
        for record in index_records(read_tracks_index(ds))
    }


def _measured_under(ds: Dataset, sequence: str, old: str, new: str) -> dict[str, str]:
    """Add a row of *sequence* under *new*, as a conversion that measured it would.

    Returns the cells of the added row.
    """
    rows = read_tracks_index(ds)
    measured = rows[(rows["run_id"] == old) & (rows["sequence"] == sequence)].copy()
    measured["run_id"] = new
    root = ds.get_root("tracks")
    measured["abs_path"] = [
        relocated_cell(ds, str(cell), root / old, root / new)
        for cell in measured["abs_path"]
    ]
    measured["table_digest"] = "measured-again"
    pd.concat([rows, measured]).to_csv(tracks_index_path(ds), index=False)
    return _rows_by_variant(ds)[new, sequence]


def _variant_of(ds: Dataset) -> str:
    """The run id of the one variant of *ds*."""
    (run_id,) = set(read_tracks_index(ds)["run_id"])
    return str(run_id)


def _values(ds: Dataset, run_id: str) -> dict[str, float]:
    """The first ``X`` of each entry of the variant *run_id*, read from its row."""
    return {
        sequence: float(ds.load_tracks("g", sequence, run_id=run_id)["X"].iloc[0])
        for sequence in ("a", "b")
    }


def _one_modification_time(root: Path) -> None:
    for path in (root, *root.rglob("*")):
        os.utime(path, (1_600_000_000, 1_600_000_000))


@pytest.mark.usefixtures("read_converters")
@pytest.mark.parametrize("source", [None, [("g", "b")]], ids=["all", "mixed"])
@pytest.mark.parametrize("cut_off", [False, True])
def test_a_variant_of_source_rows_moves_with_its_rows_and_params(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cut_off: bool,
    source: list[tuple[str, str]] | None,
) -> None:
    values: list[dict[str, float]] = []
    ds, fake_id, true_id = _shifted_source_variant(
        tmp_path,
        while_stored=lambda ds: values.append(_values(ds, _variant_of(ds))),
        source=source,
    )
    if cut_off:
        _cut_off_move(ds, monkeypatch)

    applied = ds.reconcile(apply=True, only=("tracks",))

    assert [finding.action for finding in applied.findings][0] == "relocated"
    assert not applied.errors
    root = ds.get_root("tracks")
    assert (root / true_id / "params.json").is_file()
    assert not (root / fake_id).exists()
    rows = _rows_by_variant(ds)
    assert sorted(rows) == [(true_id, "a"), (true_id, "b")]
    assert [row["storage"] for row in rows.values()] == [
        "source" if source is None else "",
        "source",
    ]
    assert [_values(ds, true_id)] == values


@pytest.mark.usefixtures("read_converters")
@pytest.mark.parametrize(
    "source", [None, [("g", "a")], [("g", "b")]], ids=["all", "a", "b"]
)
def test_a_row_measured_under_the_new_id_after_a_cut_off_move_is_kept(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: list[tuple[str, str]] | None,
) -> None:
    ds, fake_id, true_id = _shifted_source_variant(tmp_path, source=source)
    _cut_off_move(ds, monkeypatch)
    measured = _measured_under(ds, "a", fake_id, true_id)

    applied = ds.reconcile(apply=True, only=("tracks",))

    assert not applied.errors
    rows = _rows_by_variant(ds)
    assert sorted(rows) == [(true_id, "a"), (true_id, "b")]
    assert rows[true_id, "a"] == measured
    assert rows[true_id, "b"]["storage"] == ("" if source == [("g", "a")] else "source")


@pytest.mark.usefixtures("read_converters")
@pytest.mark.parametrize("source", [None, [("g", "b")]], ids=["all", "mixed"])
def test_a_variant_of_source_rows_made_again_under_its_old_id_is_both(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    registered_feature: type[Feature],
    source: list[tuple[str, str]] | None,
) -> None:
    """Every file has one modification time: no time decides."""
    del registered_feature
    runs: list[str] = []
    ds, fake_id, true_id = _shifted_source_variant(
        tmp_path,
        while_stored=lambda ds: runs.append(
            str(run_feature(ds, _ReconcileFeature()).run_id)
        ),
        source=source,
    )
    (run_id,) = runs
    _cut_off_move(ds, monkeypatch)
    # A conversion under the old id makes the directory for its params.json
    # before it writes a row.
    _ = write_tracks_variant(
        ds.get_root("tracks"), fake_id, _TRACKS_OP, _TRACKS_VERSION, _TRACKS_PARAMS
    )
    _one_modification_time(ds.base_dir)
    before = tree_snapshot(ds.base_dir)

    preview = ds.reconcile()

    assert any("left both" in error for error in preview.errors)
    assert not [f for f in preview.findings if f.action == "relocated"]
    assert_tree_unchanged(ds.base_dir, before)
    rows = _rows_by_variant(ds)

    applied = ds.reconcile(apply=True)

    assert any("left both" in error for error in applied.errors)
    assert _rows_by_variant(ds) == rows
    assert (ds.get_root("tracks") / fake_id).is_dir()
    assert (ds.get_root("tracks") / true_id).is_dir()
    assert feature_run_root(ds, _storage(ds), run_id).is_dir()
    assert not [
        finding
        for finding in (*preview.findings, *applied.findings)
        if finding.key == "features" and finding.new_address != run_id
    ]
    assert [record.old_address for record in pending_moves(ds.base_dir)] == [fake_id]


def test_stored_rows_under_the_old_id_let_a_cut_off_move_finish(
    scenario_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that refused every entry leaves the params alone under the old id."""
    ds = scenario_dataset
    true_id = _make_tracks_variant(ds)
    fake_id = _fabricate_tracks_shift(ds, true_id, scheme="1")
    _cut_off_move(ds, monkeypatch)
    _ = write_tracks_variant(
        ds.get_root("tracks"), fake_id, _TRACKS_OP, _TRACKS_VERSION, _TRACKS_PARAMS
    )

    applied = ds.reconcile(apply=True, only=("tracks",))

    assert not any("left both" in error for error in applied.errors)
    run_ids = set(read_tracks_index(ds)["run_id"])
    assert true_id in run_ids and fake_id not in run_ids
    assert pending_moves(ds.base_dir) == []


@pytest.mark.usefixtures("read_converters")
@pytest.mark.parametrize("copied", ["nothing", "everything"])
def test_a_stop_of_the_copy_that_a_move_makes_is_both_and_removes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, copied: str
) -> None:
    """``shutil.move`` copies and deletes when a rename fails."""
    ds, fake_id, true_id = _shifted_source_variant(tmp_path)
    root = ds.get_root("tracks")
    copytree = shutil.copytree

    def refuse_rename(source: str, destination: str) -> None:
        raise OSError(18, "Invalid cross-device link")

    def stop_copy(source: str, destination: str, **options: object) -> str:
        del options
        if copied == "everything":
            _ = copytree(source, destination)
        else:
            Path(destination).mkdir()
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as patched:
        patched.setattr(os, "rename", refuse_rename)
        patched.setattr(shutil, "copytree", stop_copy)
        stopped = ds.reconcile(apply=True, only=("tracks",))
    assert any("Input/output error" in error for error in stopped.errors)
    old = tree_snapshot(root / fake_id)
    new = tree_snapshot(root / true_id)
    rows = _rows_by_variant(ds)

    applied = ds.reconcile(apply=True, only=("tracks",))

    assert any("left both" in error for error in applied.errors)
    assert_tree_unchanged(root / fake_id, old)
    assert_tree_unchanged(root / true_id, new)
    assert _rows_by_variant(ds) == rows


@pytest.mark.usefixtures("read_converters")
def test_a_move_to_an_id_that_has_only_source_rows_is_refused(tmp_path: Path) -> None:
    """Their directory is gone, and no file lies where a row names one."""
    ds, fake_id, true_id = _shifted_source_variant(tmp_path)
    _ = _measured_under(ds, "a", fake_id, true_id)
    assert not (ds.get_root("tracks") / true_id).exists()
    rows = _rows_by_variant(ds)
    before = tree_snapshot(ds.base_dir)

    preview = ds.reconcile(only=("tracks",))

    assert_tree_unchanged(ds.base_dir, before)
    applied = ds.reconcile(apply=True, only=("tracks",))
    for report in (preview, applied):
        (error,) = report.errors
        assert "converted when they are read" in error
        assert "('g', 'a')" in error
    assert _rows_by_variant(ds) == rows
    assert (ds.get_root("tracks") / fake_id).is_dir()
    assert pending_moves(ds.base_dir) == []


@pytest.mark.usefixtures("read_converters")
def test_a_run_after_a_move_reads_source_rows_made_again_under_the_old_id(
    tmp_path: Path,
) -> None:
    ds = converted_read_dataset(tmp_path / "ds", ["a", "b"])
    old = str(read_tracks_index(ds)["run_id"].iloc[0])
    as_source_rows(ds)
    new = "convert-read__companion.0.1-0000000000"
    (ds.get_root("tracks") / new).mkdir()

    reading = reading_of_move(
        ds, variant_entries(ds), old, new, [old], {("g", "a"), ("g", "b")}
    )

    assert reading == "later"


def _run_the_remedy(error: str) -> None:
    """Run the Python at the end of *error*, exactly as it is printed."""
    _, code = error.split("run this in Python:\n\n")
    exec(compile(code, "<the printed remedy>", "exec"), {})


@pytest.mark.usefixtures("read_converters")
def test_the_remedy_of_a_refused_move_onto_source_rows_frees_the_id(
    tmp_path: Path,
) -> None:
    values: list[dict[str, float]] = []
    ds, fake_id, true_id = _shifted_source_variant(
        tmp_path, while_stored=lambda ds: values.append(_values(ds, _variant_of(ds)))
    )
    _ = _measured_under(ds, "a", fake_id, true_id)
    _ = _measured_under(ds, "b", fake_id, true_id)
    (error,) = ds.reconcile(apply=True, only=("tracks",)).errors
    assert "reindex" in error and "does not remove" in error

    _run_the_remedy(error)

    assert sorted(_rows_by_variant(ds)) == [(fake_id, "a"), (fake_id, "b")]
    applied = ds.reconcile(apply=True, only=("tracks",))
    assert not applied.errors
    assert sorted(_rows_by_variant(ds)) == [(true_id, "a"), (true_id, "b")]
    assert [_values(ds, true_id)] == values


@pytest.mark.usefixtures("read_converters")
def test_the_remedy_runs_as_a_stopped_pass_prints_it(tmp_path: Path) -> None:
    ds, fake_id, true_id = _shifted_source_variant(tmp_path)
    _ = _measured_under(ds, "a", fake_id, true_id)
    with pytest.raises(ReconcileStopped) as stopped:
        _ = ds.reconcile(apply=True, only=("tracks",), stop_on_error=True)

    _run_the_remedy(str(stopped.value))

    assert sorted(_rows_by_variant(ds)) == [(fake_id, "a"), (fake_id, "b")]


@pytest.mark.usefixtures("read_converters")
def test_the_remedy_names_the_stored_rows_that_it_leaves(tmp_path: Path) -> None:
    ds, fake_id, true_id = _shifted_source_variant(tmp_path, source=[("g", "a")])
    _ = _measured_under(ds, "a", fake_id, true_id)
    _ = _measured_under(ds, "b", fake_id, true_id)
    # A table of the new id that is there although its directory is not.
    elsewhere = ds.base_dir / "elsewhere.parquet"
    stored = _rows_by_variant(ds)[fake_id, "b"]["abs_path"]
    _ = shutil.copy(ds.resolve_path(stored), elsewhere)
    rows = read_tracks_index(ds)
    measured = (rows["run_id"] == true_id) & (rows["sequence"] == "b")
    rows.loc[measured, "abs_path"] = str(elsewhere)
    rows.to_csv(tracks_index_path(ds), index=False)
    (error,) = ds.reconcile(apply=True, only=("tracks",)).errors
    assert "rows whose table exists" in error
    assert str(elsewhere) in error

    _run_the_remedy(error)

    assert sorted(_rows_by_variant(ds)) == [
        (fake_id, "a"),
        (fake_id, "b"),
        (true_id, "b"),
    ]
    (again,) = ds.reconcile(apply=True, only=("tracks",)).errors
    assert "whose files exist" in again and str(elsewhere) in again
    elsewhere.unlink()
    assert not ds.reconcile(apply=True, only=("tracks",)).errors
    assert sorted(_rows_by_variant(ds)) == [(true_id, "a"), (true_id, "b")]


def test_an_index_whose_rows_name_files_takes_an_id_by_its_files_alone(
    scenario_dataset: Dataset, tmp_path: Path
) -> None:
    """A ``storage`` column means nothing outside the tracks index."""
    path = tmp_path / "labels" / "index.csv"
    path.parent.mkdir()
    _ = path.write_text(
        "run_id,group,sequence,abs_path,storage\nnew,g,a,labels/new/g__a.npz,source\n"
    )

    assert target_rows(scenario_dataset, labels_index(path), "new") == []


@pytest.mark.usefixtures("read_converters")
def test_an_unreadable_storage_cell_is_an_error_of_the_recorded_move(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, fake_id, _ = _shifted_source_variant(tmp_path, source=[("g", "b")])
    _cut_off_move(ds, monkeypatch)
    _ = write_tracks_variant(
        ds.get_root("tracks"), fake_id, _TRACKS_OP, _TRACKS_VERSION, _TRACKS_PARAMS
    )
    rows = read_tracks_index(ds)
    rows.loc[rows["sequence"] == "a", "storage"] = "remote"
    rows.to_csv(tracks_index_path(ds), index=False)
    before = tree_snapshot(ds.base_dir)

    preview = ds.reconcile(only=("tracks",))

    assert_tree_unchanged(ds.base_dir, before)
    index = tracks_index_path(ds).read_bytes()
    applied = ds.reconcile(apply=True, only=("tracks",))
    for report in (preview, applied):
        assert any(
            "recorded move" in error and "'remote'" in error for error in report.errors
        )
    assert tracks_index_path(ds).read_bytes() == index
    assert (ds.get_root("tracks") / fake_id).is_dir()
    assert [record.old_address for record in pending_moves(ds.base_dir)] == [fake_id]


def _shifted_with_an_unreadable_cell(tmp_path: Path) -> tuple[Dataset, str]:
    """A shifted variant one of whose rows has a ``storage`` cell of no known value.

    Returns:
        The dataset and the id that the variant's params name.
    """
    ds, _, true_id = _shifted_source_variant(tmp_path, source=[("g", "b")])
    rows = read_tracks_index(ds)
    rows.loc[rows["sequence"] == "a", "storage"] = "remote"
    rows.to_csv(tracks_index_path(ds), index=False)
    return ds, true_id


@pytest.mark.usefixtures("read_converters")
def test_a_full_pass_reports_an_unreadable_storage_cell_and_what_it_moved(
    tmp_path: Path,
) -> None:
    ds, true_id = _shifted_with_an_unreadable_cell(tmp_path)

    report = ds.reconcile(apply=True)

    (error,) = report.errors
    assert "'remote'" in error and str(tracks_index_path(ds)) in error
    assert true_id in [
        finding.new_address
        for finding in report.findings
        if finding.action == "relocated"
    ]
    assert report.pruned == {}
    assert sorted(_rows_by_variant(ds)) == [(true_id, "a"), (true_id, "b")]


@pytest.mark.usefixtures("read_converters")
def test_a_full_pass_that_stops_at_an_unreadable_storage_cell_names_what_it_moved(
    tmp_path: Path,
) -> None:
    ds, true_id = _shifted_with_an_unreadable_cell(tmp_path)

    with pytest.raises(ReconcileStopped) as stopped:
        _ = ds.reconcile(apply=True, stop_on_error=True)

    assert "'remote'" in stopped.value.message
    assert [finding.new_address for finding in stopped.value.applied] == [true_id]
