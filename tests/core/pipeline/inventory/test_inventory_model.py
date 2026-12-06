"""Coverage arithmetic and the one status rule.

Pure types, no dataset and no I/O, so every transition is a table row rather
than a scenario. That is the point of keeping the rule in one function: the
cases that matter -- a partial run, a run still writing, a superseded one -- are
otherwise only reachable through a live filesystem.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.entry import CameraEntry
from mosaic.core.pipeline.inventory.model import (
    ArtifactRecord,
    ArtifactStatus,
    Coverage,
    DatasetInventory,
    Entry,
    FeatureRunRef,
    FramePredictionsRef,
    FrameRunRef,
    FrameSelectionRef,
    InventoryScope,
    MediaDerivativeRef,
    MediaVariantRef,
    PredictionScoreRef,
    classify,
    merged_coverage,
)

A: Entry = ("", "seq_a")
B: Entry = ("", "seq_b")


def _coverage(target: set[Entry], present: set[Entry], **kw: bool) -> Coverage[Entry]:
    return Coverage(target=frozenset(target), present=frozenset(present), **kw)


# --- coverage arithmetic ------------------------------------------------------


def test_covered_and_missing_are_derived_not_stored() -> None:
    """Three fields that must agree are one field and two views of it."""
    coverage = _coverage({A, B}, {A})

    assert coverage.covered == frozenset({A})
    assert coverage.missing == frozenset({B})


def test_entries_present_but_unwanted_are_not_covered() -> None:
    """Kept on the record, because a widened scope will find them computed."""
    coverage = _coverage({A}, {A, B})

    assert coverage.covered == frozenset({A})
    assert coverage.missing == frozenset()
    assert coverage.is_satisfied


def test_an_empty_target_is_satisfied_by_anything_at_all() -> None:
    """The rule the completeness predicate this replaced already applied."""
    assert _coverage(set(), {A}).is_satisfied
    assert not _coverage(set(), set()).is_satisfied


def test_covers_all_answers_for_every_key() -> None:
    """A global fit writes one output, so asking which entries it covers is the
    wrong question -- and answering it by counting would say zero of ninety."""
    coverage = _coverage({A, B}, set(), covers_all=True)

    assert coverage.is_satisfied


def test_merged_coverage_keeps_the_reading_target_and_unions_what_is_present() -> None:
    C: Entry = ("", "seq_c")
    merged = merged_coverage(
        [_coverage({A}, {A}), _coverage({B, C}, {B, C})], frozenset({A, B})
    )

    assert merged.target == frozenset({A, B})
    assert merged.present == frozenset({A, B, C})
    assert merged.covered == frozenset({A, B})
    assert not merged.covers_all


def test_merged_coverage_covers_all_when_any_measure_does() -> None:
    merged = merged_coverage(
        [_coverage({A, B}, set()), _coverage({A, B}, set(), covers_all=True)],
        frozenset({A, B}),
    )

    assert merged.covers_all
    assert merged.is_satisfied


def test_merged_coverage_of_no_measure_holds_nothing() -> None:
    merged = merged_coverage([], frozenset({A}))

    assert merged == _coverage({A}, set())


# --- the status rule ----------------------------------------------------------

_BASE = {
    "satisfied": False,
    "any_covered": False,
    "orphan_rows": False,
    "orphan_files": False,
    "drifted": False,
    "finished": True,
    "ended": False,
}


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, "absent"),
        ({"any_covered": True}, "partial"),
        ({"satisfied": True, "any_covered": True}, "complete"),
        (
            {"satisfied": True, "any_covered": True, "drifted": True},
            "complete-but-drifted",
        ),
        ({"satisfied": True, "any_covered": True, "orphan_rows": True}, "inconsistent"),
        # A row naming a file that is gone outranks everything: it is damage,
        # and it is damage whether or not the run finished.
        ({"orphan_rows": True, "finished": False}, "inconsistent"),
        # Files ahead of rows on a finished run is the disagreement worth naming.
        (
            {"satisfied": True, "any_covered": True, "orphan_files": True},
            "inconsistent",
        ),
        # ... but on an unfinished one it is just a run in progress. Outputs are
        # written before their index rows, so calling this damage would make
        # every live run red.
        (
            {
                "satisfied": True,
                "any_covered": True,
                "orphan_files": True,
                "finished": False,
            },
            "complete",
        ),
        # An unfinished run that has ended is not in progress: no attempt will
        # write the rows its files are ahead of.
        (
            {
                "satisfied": True,
                "any_covered": True,
                "orphan_files": True,
                "finished": False,
                "ended": True,
            },
            "inconsistent",
        ),
        (
            {
                "any_covered": True,
                "orphan_files": True,
                "finished": False,
                "ended": True,
            },
            "inconsistent",
        ),
        # An ended run whose files and rows agree has nothing to name.
        (
            {
                "satisfied": True,
                "any_covered": True,
                "finished": False,
                "ended": True,
            },
            "complete",
        ),
    ],
)
def test_status_precedence(changes: dict[str, bool], expected: ArtifactStatus) -> None:
    assert classify(**{**_BASE, **changes}) == expected


def test_partial_is_not_absent() -> None:
    """The distinction the four-value vocabulary could not make.

    "Nothing has run" and "89 of 90" call for different actions, and reporting
    the second as the first is a lie a coverage bar cannot recover from.
    """
    assert classify(**{**_BASE, "any_covered": True}) == "partial"
    assert classify(**_BASE) == "absent"


# --- lookups never raise ------------------------------------------------------


def test_an_artifact_the_dataset_does_not_hold_reads_absent(tmp_path: Path) -> None:
    """Absence has to be something a caller can act on, not something it has to
    guard every lookup against."""
    inventory = DatasetInventory(
        dataset_root=tmp_path,
        scope=InventoryScope(kinds=frozenset({"feature"})),
    )
    ref = FeatureRunRef(name="speed-angvel__from__tracks", run_id="0.1-abcdef0123")

    assert inventory.record(ref) is None
    assert inventory.coverage(ref).target == frozenset()
    assert inventory.status(ref) == "absent"


def test_every_ref_kind_is_a_declared_artifact_kind() -> None:
    """A ref whose kind is not in the vocabulary would group under nothing."""
    from typing import get_args

    from mosaic.core.pipeline.inventory.model import ArtifactKind

    declared = set(get_args(ArtifactKind))
    refs = [
        FeatureRunRef("f", "r"),
        MediaDerivativeRef("analysis"),
        MediaVariantRef("preprocess.0.1-aaaaaaaaaa"),
        FramePredictionsRef("predict-frames.0.1-aaaaaaaaaa", "uniform-0123456789"),
        PredictionScoreRef("score-predictions.0.1-aaaaaaaaaa"),
        FrameSelectionRef("select-frames.0.1-aaaaaaaaaa", "trex.0.1-0123456789"),
    ]
    assert {ref.kind for ref in refs} <= declared


def test_a_frame_predictions_run_is_covered_by_entry_cameras(tmp_path: Path) -> None:
    """A predictions run writes one file per entry camera, as a frame run does."""
    ref = FramePredictionsRef(
        run_id="predict-frames.0.1-aaaaaaaaaa", frames_run_id="uniform-0123456789"
    )
    keys: frozenset[CameraEntry] = frozenset({("", "seq_a", "c1"), ("", "seq_a", "c2")})
    record = ArtifactRecord[CameraEntry](
        ref=ref,
        name="predict-frames",
        run_id=ref.run_id,
        coverage=Coverage(target=keys, present=keys),
        status="complete",
    )
    inventory = DatasetInventory(
        dataset_root=tmp_path,
        scope=InventoryScope(kinds=frozenset({"frame-predictions"})),
        records=(record,),
    )

    coverage: Coverage[CameraEntry] = inventory.coverage(ref)

    assert ref.kind == "frame-predictions"
    assert coverage.present == keys


def test_a_frame_selection_is_covered_by_entries(tmp_path: Path) -> None:
    """A selection run writes one file per entry, as a feature run does."""
    ref = FrameSelectionRef(
        run_id="select-frames.0.1-aaaaaaaaaa",
        source_tracks_run_id="trex.0.1-0123456789",
    )
    keys: frozenset[Entry] = frozenset({A, B})
    record = ArtifactRecord[Entry](
        ref=ref,
        name="select-frames",
        run_id=ref.run_id,
        coverage=Coverage(target=keys, present=frozenset({A})),
        status="partial",
        rows=keys,
    )
    inventory = DatasetInventory(
        dataset_root=tmp_path,
        scope=InventoryScope(kinds=frozenset({"frame-selection"})),
        records=(record,),
    )

    coverage: Coverage[Entry] = inventory.coverage(ref)
    rows: frozenset[Entry] = inventory.rows(ref)

    assert ref.kind == "frame-selection"
    assert (coverage.present, coverage.missing, rows) == ({A}, {B}, keys)


def test_a_frame_run_names_its_rows_by_entry_camera(tmp_path: Path) -> None:
    """A run's rows are typed by its ref's key, and an absent run names none."""
    ref = FrameRunRef(method="uniform", run_id="uniform-0123456789")
    keys: frozenset[CameraEntry] = frozenset({("", "seq_a", "c1"), ("", "seq_b", "c1")})
    record = ArtifactRecord[CameraEntry](
        ref=ref,
        name="uniform",
        run_id=ref.run_id,
        coverage=Coverage(target=keys, present=keys),
        status="complete",
        rows=keys,
    )
    inventory = DatasetInventory(
        dataset_root=tmp_path,
        scope=InventoryScope(kinds=frozenset({"frame-run"})),
        records=(record,),
    )
    absent = FrameRunRef(method="uniform", run_id="uniform-aaaaaaaaaa")

    rows: frozenset[CameraEntry] = inventory.rows(ref)

    assert rows == keys
    assert inventory.rows(absent) == frozenset()


def test_a_prediction_score_is_covered_by_its_own_run_id(tmp_path: Path) -> None:
    """A score run is one artifact, keyed as a trained model is."""
    ref = PredictionScoreRef(run_id="score-predictions.0.1-aaaaaaaaaa")
    record = ArtifactRecord[str](
        ref=ref,
        name="score-predictions",
        run_id=ref.run_id,
        coverage=Coverage(
            target=frozenset({ref.run_id}), present=frozenset({ref.run_id})
        ),
        status="complete",
    )
    inventory = DatasetInventory(
        dataset_root=tmp_path,
        scope=InventoryScope(kinds=frozenset({"prediction-score"})),
        records=(record,),
    )

    coverage: Coverage[str] = inventory.coverage(ref)

    assert ref.kind == "prediction-score"
    assert coverage.present == {ref.run_id}


def test_a_media_variant_answers_empty_camera_coverage_when_absent(
    tmp_path: Path,
) -> None:
    """A variant is keyed by entry and camera, and its absence reads as absent."""
    inventory = DatasetInventory(
        dataset_root=tmp_path,
        scope=InventoryScope(kinds=frozenset({"media-variant"})),
    )
    ref = MediaVariantRef(run_id="preprocess.0.1-aaaaaaaaaa")

    assert ref.kind == "media-variant"
    assert inventory.coverage(ref).present == frozenset()
    assert inventory.status(ref) == "absent"


def test_the_kind_vocabulary_is_spelled_once_in_two_places() -> None:
    """The tuple and the Literal are written separately so neither is untyped.

    Cheap duplication, but duplication: a kind added to one and not the other
    would be undetectable by anything except this.
    """
    from typing import get_args

    from mosaic.core.pipeline.inventory.model import ARTIFACT_KINDS, ArtifactKind

    assert set(ARTIFACT_KINDS) == set(get_args(ArtifactKind))
    assert len(ARTIFACT_KINDS) == len(set(ARTIFACT_KINDS))


@pytest.mark.parametrize(
    "kind", ["frame-predictions", "prediction-score", "frame-selection"]
)
def test_the_prediction_and_selection_kinds_are_spelled_in_both_places(
    kind: str,
) -> None:
    from typing import get_args

    from mosaic.core.pipeline.inventory.model import ARTIFACT_KINDS, ArtifactKind

    assert kind in ARTIFACT_KINDS
    assert kind in get_args(ArtifactKind)
