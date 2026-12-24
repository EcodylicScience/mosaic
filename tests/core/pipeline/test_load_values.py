"""`load_values` must be able to answer the refusal it can provoke.

It threads ``tracks_run_id`` precisely so a dataset holding two tracks recipes for
one sequence can say which to read, and its docstring explains why. For labels it
accepted nothing: it resolved each labels source with the default, where a run's
identity is built with a pinned selector. So on a dataset with two label recipes the
resolver refused and named a keyword ``load_values`` did not have.

The message compounded it by naming ``build_manifest``, which has no
``labels_run_id`` parameter either.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.core.annotations.behavior_events import (
    BehaviorEventSet,
    BehaviorIndividual,
    BehaviorSequence,
)
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline import run as run_module
from mosaic.core.pipeline.label_series import LabelRevisionRef
from mosaic.core.pipeline.loading import row_individual_pairs
from mosaic.core.pipeline.manifest import UnrunFeatureInput
from mosaic.core.pipeline.labels_index import _ambiguous_label_variant_message
from mosaic.core.pipeline.labels_source import ResolvedLabelsSource
from mosaic.core.pipeline.run import LabelsLeftOutWarning, load_values
from mosaic.core.pipeline.types import (
    DependencyLookup,
    GroundTruthLabelsSource,
    LabelsSource,
    Result,
    ResultColumn,
    TracksColumn,
)
from tests.helpers import (
    CHASE,
    FIRST_VARIANT,
    GROOM,
    NO_INDIVIDUAL_ROWS,
    REVISION_ETHOGRAM,
    SECOND_VARIANT,
    MockDataset,
    add_labels,
    add_track_sequences,
    add_tracks_table,
    individual_rows_beside_empty,
    labels_source_of,
    make_dataset,
    result_run_root,
    scored_event,
    track_table,
    tracks_edge,
    write_revision,
    write_run_params,
)


def test_an_empty_selection_returns_an_empty_table(tmp_path: Path) -> None:
    assert load_values(make_dataset(tmp_path), []).shape == (0, 0)


def test_label_sources_alone_name_the_missing_table(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one TracksColumn or ResultColumn"):
        load_values(make_dataset(tmp_path), [GroundTruthLabelsSource()])


def test_the_refusal_names_a_keyword_the_caller_can_pass() -> None:
    """It named build_manifest, which takes no such argument."""
    message = _ambiguous_label_variant_message(("", "seq"), ["a.0.1-aaa", "b.0.1-bbb"])

    assert "labels_run_id" in message
    assert "load_values" in message
    assert "build_manifest" not in message


def test_load_values_threads_the_labels_selector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The selector has to reach the lookup, which is where it stopped."""
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), n_rows=4)

    seen: list[str | None] = []

    def _record(
        read_ds: Dataset,
        _feature: object,
        field: str,
        source: LabelsSource[str],
        *,
        labels_run_id: str | None = None,
    ) -> ResolvedLabelsSource:
        seen.append(labels_run_id)
        return labels_source_of(read_ds, field, source, {})

    monkeypatch.setattr(run_module, "resolve_labels_source", _record)

    _ = load_values(
        ds,
        [TracksColumn(column="X"), GroundTruthLabelsSource()],
        labels_run_id="chosen.0.1-abc",
    )

    assert seen == ["chosen.0.1-abc"]


def test_two_label_sources_of_one_kind_read_their_own_lookups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lookup belongs to its source, so a second source of a kind is not given the first's."""
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), n_rows=4, n_ids=2)
    first = GroundTruthLabelsSource()
    second = GroundTruthLabelsSource(remap={2: 1})
    files = (
        _labels_file(tmp_path / "first.npz", label=2),
        _labels_file(tmp_path / "second.npz", label=0),
    )
    asked: list[LabelsSource[str]] = []

    def _resolve(
        read_ds: Dataset,
        _feature: object,
        field: str,
        source: LabelsSource[str],
        *,
        labels_run_id: str | None = None,
    ) -> ResolvedLabelsSource:
        asked.append(source)
        return labels_source_of(
            read_ds, field, source, {("g1", "s1"): files[len(asked) - 1]}
        )

    monkeypatch.setattr(run_module, "resolve_labels_source", _resolve)

    values = load_values(ds, [TracksColumn(column="X"), first, second])

    assert asked == [first, second]
    resident = values[values["id"] == 0]
    assert resident["labels-behavior"].unique().tolist() == [2]
    assert resident["labels-behavior-1"].unique().tolist() == [0]


def test_a_misspelled_result_column_is_refused(tmp_path: Path) -> None:
    """A ResultColumn naming no stored run is refused, not read as an empty frame."""
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), n_rows=4)

    with pytest.raises(UnrunFeatureInput, match="speed-angvle"):
        _ = load_values(
            ds,
            [
                TracksColumn(column="X"),
                ResultColumn(feature="speed-angvle", column="speed"),
            ],
        )


def test_an_empty_result_column_feature_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), n_rows=4)

    with pytest.raises(UnrunFeatureInput, match="empty"):
        _ = load_values(ds, [TracksColumn(column="X"), ResultColumn(column="speed")])


def test_an_entry_whose_result_table_is_empty_is_skipped_with_a_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its rows would lack the column, so the read leaves the entry out and says so."""
    ds, _, sparse = individual_rows_beside_empty(
        tmp_path, "s1", NO_INDIVIDUAL_ROWS, "s2"
    )

    values = load_values(
        ds,
        [
            TracksColumn(column="X"),
            ResultColumn(feature=sparse.feature, run_id=sparse.run_id, column="speed"),
        ],
    )

    assert set(values["sequence"]) == {"s1", "s2"}
    assert len(values) == 2 * 6 * 2
    assert make_entry_key("g", NO_INDIVIDUAL_ROWS) in capsys.readouterr().err


def test_selected_columns_keep_the_values_of_their_source(tmp_path: Path) -> None:
    ds, _, result = individual_rows_beside_empty(tmp_path, "s1", "s2")
    values = load_values(
        ds,
        [
            TracksColumn(column="X"),
            TracksColumn(column="Y"),
            ResultColumn(feature=result.feature, run_id=result.run_id, column="speed"),
            ResultColumn(feature=result.feature, run_id=result.run_id, column="X"),
        ],
    )
    assert set(values["sequence"]) == {"s1", "s2"}
    assert len(values) == 24
    np.testing.assert_array_equal(values["X"], 2 * values["frame"] + values["id"])
    np.testing.assert_array_equal(values["Y"], 10 - 2 * values["frame"] + values["id"])
    np.testing.assert_array_equal(values["speed"], 10 * values["frame"] + values["id"])
    assert "X-1" not in values


def test_a_literal_column_name_survives_duplicate_allocation(tmp_path: Path) -> None:
    ds, full, sparse = individual_rows_beside_empty(tmp_path, "s1")
    tracks = ds.get_root("tracks") / "g__s1.parquet"
    table = pd.read_parquet(tracks)
    table["speed-1"] = 42
    table.to_parquet(tracks)
    values = load_values(
        ds,
        [
            ResultColumn(feature=full.feature, run_id=full.run_id, column="speed"),
            ResultColumn(feature=sparse.feature, run_id=sparse.run_id, column="speed"),
            TracksColumn(column="speed-1"),
        ],
    )
    assert list(values.columns[-3:]) == ["speed", "speed-2", "speed-1"]
    assert values["speed"].eq(1).all()
    np.testing.assert_array_equal(
        values["speed-2"], 10 * values["frame"] + values["id"]
    )
    assert values["speed-1"].eq(42).all()


@pytest.mark.parametrize("incoming", [False, True], ids=["merged", "incoming"])
def test_a_literal_internal_suffix_keeps_its_source(
    tmp_path: Path, incoming: bool
) -> None:
    ds, full, sparse = individual_rows_beside_empty(tmp_path, "s1")
    tracks = ds.get_root("tracks") / "g__s1.parquet"
    literal = result_run_root(ds, sparse) / tracks.name if incoming else tracks
    table = pd.read_parquet(literal)
    table["speed__2"] = 42
    table.to_parquet(literal)
    values = load_values(
        ds,
        [
            TracksColumn(column="X"),
            ResultColumn(feature=full.feature, run_id=full.run_id, column="speed"),
            ResultColumn(feature=sparse.feature, run_id=sparse.run_id, column="speed"),
            ResultColumn(
                feature=sparse.feature, run_id=sparse.run_id, column="speed__2"
            )
            if incoming
            else TracksColumn(column="speed__2"),
        ],
    )
    assert values["speed"].eq(1).all()
    np.testing.assert_array_equal(
        values["speed-1"], 10 * values["frame"] + values["id"]
    )
    assert values["speed__2"].eq(42).all()


def _labels_file(path: Path, *, label: int = 2) -> Path:
    """A resident -> intruder event of *label* on every frame, with no background class."""
    np.savez(
        path,
        label_format="individual_pair_v1",
        frames=np.arange(4),
        individual_ids=np.tile([0, 1], (4, 1)),
        labels=np.full(4, label),
        label_ids=np.arange(4),
        label_names=np.array(["attack", "investigation", "mount", "other"]),
        background_id=np.int32(-1),
    )
    return path


def _with_labels(monkeypatch: pytest.MonkeyPatch, lookup: DependencyLookup) -> None:
    def _resolve(
        read_ds: Dataset,
        _feature: object,
        field: str,
        source: LabelsSource[str],
        *,
        labels_run_id: str | None = None,
    ) -> ResolvedLabelsSource:
        return labels_source_of(read_ds, field, source, lookup)

    monkeypatch.setattr(run_module, "resolve_labels_source", _resolve)


def test_an_entry_without_a_label_file_is_unlabeled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It used to read as all zeros, which is class 0."""
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), n_rows=4)
    _with_labels(monkeypatch, {})

    values = load_values(ds, [TracksColumn(column="X"), GroundTruthLabelsSource()])

    assert values["labels-behavior"].tolist() == [-1] * 4


@pytest.mark.parametrize(
    ("source", "resident"),
    [
        (GroundTruthLabelsSource(), 2),
        (GroundTruthLabelsSource(remap={2: 1}), 1),
        (GroundTruthLabelsSource(mask=[2]), -1),
    ],
    ids=["plain", "remap", "mask"],
)
def test_rows_are_labeled_by_their_own_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    source: GroundTruthLabelsSource,
    resident: int,
) -> None:
    """A resident -> intruder event labels the resident's rows, not the intruder's.

    The source's remap and mask then apply to the resident's label.
    """
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), n_rows=4, n_ids=2)
    _with_labels(monkeypatch, {("g1", "s1"): _labels_file(tmp_path / "s1.npz")})

    values = load_values(ds, [TracksColumn(column="X"), source])

    by_id = values.groupby("id")["labels-behavior"].unique()
    assert by_id[0].tolist() == [resident]
    assert by_id[1].tolist() == [-1]


def test_a_directed_pair_over_rows_without_ids_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The frame-only fallback drops a ``[1, 0]`` event.

    The frame would then read as unlabeled.
    """
    ds = make_dataset(tmp_path / "project")
    add_track_sequences(ds, ("g1", "s1"), n_rows=4)
    labels = _labels_file(tmp_path / "s1.npz")
    with np.load(labels, allow_pickle=True) as npz:
        payload = dict(npz)
    payload["individual_ids"] = np.tile([1, 0], (4, 1))
    np.savez(labels, **payload)
    _with_labels(monkeypatch, {("g1", "s1"): labels})
    tracks = ds.get_root("tracks") / "g1__s1.parquet"
    pd.read_parquet(tracks).drop(columns=["id"]).to_parquet(tracks)

    with pytest.raises(ValueError, match=r"frame 0.*\(1, 0\)") as raised:
        _ = load_values(ds, [TracksColumn(column="X"), GroundTruthLabelsSource()])

    assert str(labels) in str(raised.value)


def test_labels_without_a_frame_column_raise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows that cannot be aligned used to come back as class 0."""
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), n_rows=4)
    _with_labels(monkeypatch, {("g1", "s1"): _labels_file(tmp_path / "s1.npz")})
    tracks = ds.get_root("tracks") / "g1__s1.parquet"
    pd.read_parquet(tracks).drop(columns=["frame"]).to_parquet(tracks)

    with pytest.raises(ValueError, match="no 'frame' column"):
        _ = load_values(ds, [TracksColumn(column="X"), GroundTruthLabelsSource()])


def test_row_individual_pairs_prefers_pair_ids() -> None:
    """A pair row is aligned by its own direction, an individual row by its id."""
    pairs = pd.DataFrame({"frame": [0, 0], "id": [7, 7], "id1": [0, 1], "id2": [1, 0]})
    individuals = pd.DataFrame({"frame": [0, 0], "id": [0.0, np.nan]})

    pair_ids = row_individual_pairs(pairs)
    individual_ids = row_individual_pairs(individuals)

    assert pair_ids is not None and pair_ids.tolist() == [[0, 1], [1, 0]]
    assert individual_ids is not None
    assert individual_ids.tolist() == [[0, -1], [-1, -1]]
    assert row_individual_pairs(pd.DataFrame({"frame": [0]})) is None


def test_non_integer_ids_fall_back_to_frame_alignment() -> None:
    """Named individuals cannot be matched to an event's integer ids."""
    named = pd.DataFrame({"frame": [0, 1], "id": ["ant_a", "ant_b"]})
    fractional = pd.DataFrame({"frame": [0], "id1": [0.5], "id2": [1.0]})

    assert row_individual_pairs(named) is None
    assert row_individual_pairs(fractional) is None


# --- A revisions source -----------------------------------------------------------

KEY = "7"
ENTRIES: tuple[Entry, ...] = (("g", "s1"), ("g", "s2"))
"""The entries of the scoring and of the tracks that the notebook reads it over."""

REVISIONS = GroundTruthLabelsSource(revisions=(LabelRevisionRef(key=KEY),))


def _scoring(
    links: Mapping[str, tuple[int, ...]], *, self_partner: bool = False
) -> BehaviorEventSet:
    """A scoring of both entries: individual 21 grooms over frames 0-3 and chases 22.

    Individual 21 is scored over frames 0-5 and 22 is not scored. Each variant of
    *links* names the objects of 21, and 22 takes the object of the same variant that
    21 does not.
    """
    individuals = (
        BehaviorIndividual(id=21, links=links, scored=(0, 5)),
        BehaviorIndividual(
            id=22,
            links={variant: (1 - objects[0],) for variant, objects in links.items()},
            scored=None,
        ),
    )
    events = [scored_event(21, GROOM, 0, 3), scored_event(21, CHASE, 2, 5, partner=22)]
    if self_partner:
        events.append(scored_event(21, CHASE, 0, 1, partner=21))
    return BehaviorEventSet(
        ethogram=REVISION_ETHOGRAM,
        sequences=tuple(
            BehaviorSequence(
                group=group,
                sequence=sequence,
                fps=30.0,
                individuals=individuals,
                events=tuple(events),
            )
            for group, sequence in ENTRIES
        ),
    )


def _tracked(
    tmp_path: Path,
    *,
    first: str = FIRST_VARIANT,
    links: Mapping[str, tuple[int, ...]] | None = None,
    self_partner: bool = False,
) -> Dataset:
    """A dataset with the scoring as revision 1 and both entries' tracks under *first*."""
    ds = make_dataset(tmp_path / "project", name="project")
    for group, sequence in ENTRIES:
        add_tracks_table(
            ds,
            first,
            track_table(group, sequence, n_rows=6, n_ids=2),
            std_format="mosaic_v1",
        )
    _ = write_revision(
        ds, KEY, _scoring(links or {first: (0,)}, self_partner=self_partner)
    )
    return ds


def _by_object(values: pd.DataFrame, column: str, entry: Entry) -> dict[int, list[int]]:
    """The labels of each tracked object of *entry* over its frames."""
    in_entry = (values["group"] == entry[0]) & (values["sequence"] == entry[1])
    objects = values["id"].to_numpy(dtype=np.int64)
    frames = values["frame"].to_numpy(dtype=np.int64)
    labels = values[column].to_numpy(dtype=np.int64)
    found: dict[int, list[int]] = {}
    for object_id in sorted({int(o) for o in objects[in_entry.to_numpy()]}):
        chosen = in_entry.to_numpy() & (objects == object_id)
        order = np.argsort(frames[chosen])
        found[object_id] = labels[chosen][order].tolist()
    return found


def test_a_notebook_reads_a_revision_per_frame(tmp_path: Path) -> None:
    ds = _tracked(tmp_path)

    values = load_values(
        ds, [TracksColumn(column="X"), REVISIONS], tracks_run_id=FIRST_VARIANT
    )

    for entry in ENTRIES:
        assert _by_object(values, "labels-behavior", entry) == {
            0: [GROOM, GROOM, GROOM, GROOM, 0, 0],
            1: [-1] * 6,
        }


def test_a_notebook_reads_a_revision_by_its_behavior(tmp_path: Path) -> None:
    ds = _tracked(tmp_path)
    groom = GroundTruthLabelsSource(
        revisions=(LabelRevisionRef(key=KEY),), behavior="groom"
    )

    values = load_values(
        ds, [TracksColumn(column="X"), groom], tracks_run_id=FIRST_VARIANT
    )

    for entry in ENTRIES:
        assert _by_object(values, "labels-behavior", entry) == {
            0: [1, 1, 1, 1, 0, 0],
            1: [-1] * 6,
        }


def test_a_reference_reads_its_own_revision_and_else_the_latest(tmp_path: Path) -> None:
    ds = _tracked(tmp_path)
    with_loss = _scoring({FIRST_VARIANT: (0,)}, self_partner=True)
    _ = write_revision(ds, KEY, with_loss)
    first = GroundTruthLabelsSource(revisions=(LabelRevisionRef(key=KEY, revision=1),))

    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelsLeftOutWarning)
        pinned = load_values(
            ds, [TracksColumn(column="X"), first], tracks_run_id=FIRST_VARIANT
        )
        assert not pinned.empty
        with pytest.raises(LabelsLeftOutWarning, match="revision 2 of 7"):
            _ = load_values(
                ds, [TracksColumn(column="X"), REVISIONS], tracks_run_id=FIRST_VARIANT
            )


def test_a_revisions_source_and_an_index_source_of_one_kind_read_their_own_lookups(
    tmp_path: Path,
) -> None:
    ds = _tracked(tmp_path)
    for group, sequence in ENTRIES:
        _ = add_labels(ds, group, sequence, [(frame, 0, 1, 2) for frame in range(6)])

    values = load_values(
        ds,
        [TracksColumn(column="X"), REVISIONS, GroundTruthLabelsSource()],
        tracks_run_id=FIRST_VARIANT,
    )

    entry = ENTRIES[0]
    assert _by_object(values, "labels-behavior", entry)[0] == [GROOM] * 4 + [0, 0]
    assert _by_object(values, "labels-behavior-1", entry)[0] == [2] * 6


# --- The tracks variant -----------------------------------------------------------


def test_a_single_variant_is_taken_without_the_keyword(tmp_path: Path) -> None:
    ds = _tracked(tmp_path)

    values = load_values(ds, [TracksColumn(column="X"), REVISIONS])

    assert _by_object(values, "labels-behavior", ENTRIES[0])[0][0] == GROOM


def test_the_pin_picks_the_variant_whose_links_a_tracks_column_reads(
    tmp_path: Path,
) -> None:
    ds = _tracked(tmp_path, links={FIRST_VARIANT: (0,), SECOND_VARIANT: (1,)})
    for group, sequence in ENTRIES:
        add_tracks_table(
            ds,
            SECOND_VARIANT,
            track_table(group, sequence, n_rows=6, n_ids=2),
            std_format="mosaic_v1",
        )

    values = load_values(
        ds, [TracksColumn(column="X"), REVISIONS], tracks_run_id=SECOND_VARIANT
    )

    assert _by_object(values, "labels-behavior", ENTRIES[0]) == {
        0: [-1] * 6,
        1: [GROOM, GROOM, GROOM, GROOM, 0, 0],
    }


def test_two_variants_without_the_keyword_are_refused_naming_both(
    tmp_path: Path,
) -> None:
    ds = _tracked(tmp_path, links={FIRST_VARIANT: (0,), SECOND_VARIANT: (0,)})
    add_tracks_table(
        ds,
        SECOND_VARIANT,
        track_table("g", "s3", n_rows=6, n_ids=2),
        std_format="mosaic_v1",
    )

    with pytest.raises(
        ValueError, match="call reads more than one tracks variant"
    ) as refused:
        _ = load_values(ds, [TracksColumn(column="X"), REVISIONS])

    assert "tracks_run_id" in str(refused.value)
    assert FIRST_VARIANT in str(refused.value)
    assert SECOND_VARIANT in str(refused.value)


def test_no_variant_without_the_keyword_is_refused(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "project", name="project")
    add_track_sequences(ds, *ENTRIES, n_rows=6, n_ids=2)
    _ = write_revision(ds, KEY, _scoring({FIRST_VARIANT: (0,)}))

    with pytest.raises(ValueError, match="call reads no tracks variant.*tracks_run_id"):
        _ = load_values(ds, [TracksColumn(column="X"), REVISIONS])


def test_a_refusal_of_a_notebook_source_names_the_call_and_the_source(
    tmp_path: Path,
) -> None:
    ds = _tracked(tmp_path)
    unwritten = GroundTruthLabelsSource(
        revisions=(LabelRevisionRef(key=KEY),), remap={99: GROOM}
    )

    with pytest.raises(
        ValueError, match=r"^load_values: label source 0: remap names 99"
    ):
        _ = load_values(
            ds, [TracksColumn(column="X"), unwritten], tracks_run_id=FIRST_VARIANT
        )


def test_an_index_source_alone_needs_no_variant(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "project", name="project")
    add_track_sequences(ds, *ENTRIES, n_rows=6, n_ids=2)
    _ = add_labels(ds, "g", "s1", [(frame, 0, 1, 2) for frame in range(6)])

    values = load_values(ds, [TracksColumn(column="X"), GroundTruthLabelsSource()])

    assert _by_object(values, "labels-behavior", ENTRIES[0])[0] == [2] * 6


def _read_by(ds: Dataset, result: Result, *variants: str) -> None:
    """Record that the run of *result* read *variants*, or an unknown set for none."""
    edges = [tracks_edge(variant) for variant in variants]
    document: dict[str, object] = {"_inputs": ["tracks"], "_resolved": edges}
    write_run_params(result_run_root(ds, result), document if variants else {})


def _result_read(tmp_path: Path) -> tuple[Dataset, ResultColumn]:
    """A dataset whose result run covers both entries, and a scoring linked in two variants."""
    ds, full, _ = individual_rows_beside_empty(tmp_path, "s1", "s2")
    _ = write_revision(ds, KEY, _scoring({FIRST_VARIANT: (0,), SECOND_VARIANT: (1,)}))
    return ds, ResultColumn(feature=full.feature, run_id=full.run_id, column="speed")


def test_a_result_reader_takes_the_one_variant_its_run_read(tmp_path: Path) -> None:
    ds, column = _result_read(tmp_path)
    _read_by(ds, Result(feature=column.feature, run_id=column.run_id), FIRST_VARIANT)

    values = load_values(ds, [column, REVISIONS])

    assert _by_object(values, "labels-behavior", ENTRIES[0])[0][0] == GROOM
    assert _by_object(values, "labels-behavior", ENTRIES[0])[1] == [-1] * 6


def test_the_pin_picks_a_variant_among_those_a_result_run_read(tmp_path: Path) -> None:
    ds, column = _result_read(tmp_path)
    result = Result(feature=column.feature, run_id=column.run_id)
    _read_by(ds, result, FIRST_VARIANT, SECOND_VARIANT)

    with pytest.raises(ValueError, match="call reads more than one tracks variant"):
        _ = load_values(ds, [column, REVISIONS])
    values = load_values(ds, [column, REVISIONS], tracks_run_id=SECOND_VARIANT)

    assert _by_object(values, "labels-behavior", ENTRIES[0]) == {
        0: [-1] * 6,
        1: [GROOM, GROOM, GROOM, GROOM, 0, 0],
    }


def test_a_pin_outside_the_variants_a_result_run_read_is_refused(
    tmp_path: Path,
) -> None:
    ds, column = _result_read(tmp_path)
    _read_by(ds, Result(feature=column.feature, run_id=column.run_id), FIRST_VARIANT)

    with pytest.raises(ValueError, match="tracks_run_id") as refused:
        _ = load_values(ds, [column, REVISIONS], tracks_run_id=SECOND_VARIANT)

    assert FIRST_VARIANT in str(refused.value)


def test_a_result_run_that_read_no_variant_is_refused_without_the_keyword(
    tmp_path: Path,
) -> None:
    ds, column = _result_read(tmp_path)

    with pytest.raises(ValueError, match="call reads no tracks variant.*tracks_run_id"):
        _ = load_values(ds, [column, REVISIONS])


def test_an_unknown_set_is_refused_without_the_keyword_and_taken_with_it(
    tmp_path: Path,
) -> None:
    ds, column = _result_read(tmp_path)
    _read_by(ds, Result(feature=column.feature, run_id=column.run_id))

    with pytest.raises(ValueError, match="not known.*tracks_run_id"):
        _ = load_values(ds, [column, REVISIONS])
    values = load_values(ds, [column, REVISIONS], tracks_run_id=FIRST_VARIANT)

    assert _by_object(values, "labels-behavior", ENTRIES[0])[0][0] == GROOM


# --- The losses -------------------------------------------------------------------


def _warned(ds: Dataset) -> list[warnings.WarningMessage]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ = load_values(
            ds,
            [TracksColumn(column="X"), REVISIONS],
            tracks_run_id=FIRST_VARIANT,
        )
    return [item for item in caught if issubclass(item.category, UserWarning)]


def test_an_entry_that_loses_nothing_warns_of_nothing(tmp_path: Path) -> None:
    assert _warned(_tracked(tmp_path)) == []


def test_each_lossy_entry_has_one_warning_that_names_it(tmp_path: Path) -> None:
    ds = _tracked(tmp_path, self_partner=True)

    caught = _warned(ds)

    assert len(caught) == len(ENTRIES)
    assert all(item.category is LabelsLeftOutWarning for item in caught)
    messages = sorted(str(item.message) for item in caught)
    for message, entry in zip(messages, ENTRIES, strict=True):
        assert make_entry_key(*entry) in message
        assert "revision 1 of 7" in message
        assert "1 event whose partner is its individual" in message


def test_a_read_in_which_no_event_links_to_the_variant_is_refused(
    tmp_path: Path,
) -> None:
    ds = _tracked(tmp_path, links={SECOND_VARIANT: (0,)})

    with pytest.raises(
        ValueError, match=r"^load_values: label source 0: no event of the revisions"
    ) as refused:
        _ = load_values(
            ds, [TracksColumn(column="X"), REVISIONS], tracks_run_id=FIRST_VARIANT
        )

    message = str(refused.value)
    assert f"tracks variant {FIRST_VARIANT}" in message
    assert f"The revisions link {SECOND_VARIANT}, which has no tracks here" in message
    assert "`mosaic reconcile` may have moved it" in message
    assert "Save a new revision that links the current id" in message
    assert "with tracks_run_id" not in message


def test_a_read_of_another_variant_than_the_one_linked_names_tracks_run_id(
    tmp_path: Path,
) -> None:
    ds = _tracked(tmp_path, links={SECOND_VARIANT: (0,)})
    for group, sequence in ENTRIES:
        add_tracks_table(
            ds,
            SECOND_VARIANT,
            track_table(group, sequence, n_rows=6, n_ids=2),
            std_format="mosaic_v1",
        )

    with pytest.raises(ValueError, match="no event of the revisions") as refused:
        _ = load_values(
            ds, [TracksColumn(column="X"), REVISIONS], tracks_run_id=FIRST_VARIANT
        )

    message = str(refused.value)
    assert "Name the variant the scoring was linked to with tracks_run_id" in message
    assert "may have moved" not in message


def test_a_revision_with_no_sequence_reads_every_frame_unlabeled(
    tmp_path: Path,
) -> None:
    ds = _tracked(tmp_path)
    _ = write_revision(ds, KEY, replace(_scoring({FIRST_VARIANT: (0,)}), sequences=()))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        values = load_values(
            ds, [TracksColumn(column="X"), REVISIONS], tracks_run_id=FIRST_VARIANT
        )

    assert len(values) > 0
    assert values["labels-behavior"].eq(-1).all()


def test_the_warning_is_a_user_warning_that_a_filter_can_name(tmp_path: Path) -> None:
    ds = _tracked(tmp_path, self_partner=True)
    assert issubclass(LabelsLeftOutWarning, UserWarning)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.simplefilter("ignore", LabelsLeftOutWarning)
        values = load_values(
            ds, [TracksColumn(column="X"), REVISIONS], tracks_run_id=FIRST_VARIANT
        )

    assert not values.empty
    with warnings.catch_warnings():
        warnings.simplefilter("error", LabelsLeftOutWarning)
        with pytest.raises(LabelsLeftOutWarning):
            _ = load_values(
                ds, [TracksColumn(column="X"), REVISIONS], tracks_run_id=FIRST_VARIANT
            )
