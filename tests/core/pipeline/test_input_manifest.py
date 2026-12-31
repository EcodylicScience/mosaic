"""Tests for the unified manifest builder."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import manifest as manifest_module
from mosaic.core.pipeline.composition import input_part
from mosaic.core.pipeline.index import (
    FeatureIndexRow,
    drifted_entries,
    feature_index,
)
from mosaic.core.pipeline.input_join import InputJoin
from mosaic.core.pipeline.inventory.params import RunParams
from mosaic.core.pipeline.loading import (
    EntryRowsMissing,
    JoinedInputMissing,
    JoinRefused,
    UnmatchedRows,
)
from mosaic.core.pipeline.manifest import (
    FileSpecs,
    Manifest,
    ManifestEntry,
    UnrunFeatureInput,
    build_manifest,
    iter_manifest,
    verify_overlap_supported,
)
from mosaic.core.pipeline.stored_table import StoredTable
from mosaic.core.pipeline.table_reference import TableReference
from mosaic.core.pipeline.types import (
    Inputs,
    LoadSpec,
    Result,
    TrackInputs,
)
from mosaic.core.recording import OrderFacts
from mosaic.core.scope import Scope


from tests.helpers import (
    MockDataset,
    add_track_sequences,
    add_tracks_table,
    make_dataset,
    record_path_calls,
    track_table,
    stored_specs,
)


def _make_parquet(path: Path, n_rows: int = 10, *, track_shaped: bool = False) -> None:
    data: dict[str, object] = {
        "frame": range(n_rows),
        "time": [f / 30.0 for f in range(n_rows)],
        "id": [0] * n_rows,
        "feat_a": np.random.randn(n_rows),
    }
    if track_shaped:
        # A track-producing feature passes the track frame through, keeping X/Y.
        data["X"] = np.linspace(0.0, 5.0, n_rows)
        data["Y"] = np.linspace(0.0, 2.0, n_rows)
    df = pd.DataFrame(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def _setup_feature(
    ds, feat_name, pairs, run_id="v1-abc", *, track_shaped=False, **cells: str
):
    feat_dir = ds.get_root("features") / feat_name
    run_dir = feat_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    idx = feature_index(feat_dir / "index.csv")
    idx.ensure()
    rows = []
    for g, s in pairs:
        p = run_dir / f"{g}__{s}.parquet"
        _make_parquet(p, track_shaped=track_shaped)
        rows.append(
            FeatureIndexRow(
                run_id=run_id,
                feature=feat_name,
                version="0.1",
                group=g,
                sequence=s,
                abs_path=str(p),
                n_rows=10,
                params_hash="abc",
                **cells,
            )
        )
    idx.append(rows)
    idx.mark_finished(run_id)
    return run_id


def test_build_manifest_tracks_only(tmp_path):
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), ("g1", "s2"))

    inputs = Inputs(("tracks",))
    manifest, scope = build_manifest(ds, inputs)
    assert len(manifest) == 2
    assert scope.entries == {("g1", "s1"), ("g1", "s2")}
    # Each entry has one (path, ParquetLoadSpec) tuple
    for key, entry in manifest.items():
        assert isinstance(entry, ManifestEntry)
        assert len(entry.file_specs) == 1
        table, load_spec = entry.file_specs[0]
        assert table.path.exists()


def test_build_manifest_feature_result(tmp_path):
    ds = MockDataset(tmp_path)
    run_id = _setup_feature(ds, "speed-angvel", [("g1", "s1"), ("g1", "s2")])
    inputs = Inputs((Result(feature="speed-angvel", run_id=run_id),))

    manifest, scope = build_manifest(ds, inputs)
    assert len(manifest) == 2
    assert scope.entries == {("g1", "s1"), ("g1", "s2")}


def test_a_bare_slug_input_is_refused_naming_its_storage_names(tmp_path: Path):
    """A feature that reads inputs stores under ``<slug>__from__<inputs>``."""
    ds = MockDataset(tmp_path)
    _ = _setup_feature(ds, "trajectory-smooth__from__tracks", [("g1", "s1")])

    with pytest.raises(UnrunFeatureInput) as caught:
        _ = build_manifest(_dataset(ds), Inputs((Result(feature="trajectory-smooth"),)))

    message = str(caught.value)
    assert "'trajectory-smooth'" in message
    assert "trajectory-smooth__from__tracks" in message


def test_a_pinned_run_over_a_missing_index_is_refused(tmp_path: Path):
    ds = MockDataset(tmp_path)
    _ = _setup_feature(ds, "trajectory-smooth__from__tracks", [("g1", "s1")])
    inputs = Inputs((Result(feature="trajectory-smooth", run_id="v1-abc"),))

    with pytest.raises(UnrunFeatureInput, match="trajectory-smooth__from__tracks"):
        _ = build_manifest(_dataset(ds), inputs)


def test_an_empty_input_name_is_refused(tmp_path: Path):
    ds = MockDataset(tmp_path)

    with pytest.raises(UnrunFeatureInput, match="empty"):
        _ = build_manifest(_dataset(ds), Inputs((Result(feature=""),)))


def test_the_empty_policy_resolves_a_missing_index_to_nothing(tmp_path: Path):
    ds = MockDataset(tmp_path)
    _ = _setup_feature(ds, "trajectory-smooth__from__tracks", [("g1", "s1")])
    inputs = Inputs((Result(feature="trajectory-smooth", run_id="v1-abc"),))

    manifest, scope = build_manifest(_dataset(ds), inputs, on_missing_run="empty")

    assert manifest == {}
    assert scope.entries == set()


def test_a_full_storage_name_still_resolves(tmp_path: Path):
    ds = MockDataset(tmp_path)
    _ = _setup_feature(ds, "trajectory-smooth__from__tracks", [("g1", "s1")])
    inputs = Inputs(
        (Result(feature="trajectory-smooth__from__tracks", run_id="v1-abc"),)
    )

    manifest, scope = build_manifest(_dataset(ds), inputs)

    assert len(manifest) == 1
    assert scope.entries == {("g1", "s1")}


def test_track_inputs_accepts_result_type():
    """The widened track-input type accepts a feature Result (the CLI-facing fix).

    Previously ``Inputs[TrackInput]`` rejected any ``{"feature": ...}`` reference
    (``Input should be 'tracks'``), so ``mosaic run --feature speed-angvel --inputs
    '[{"feature":"trajectory-smooth__from__tracks"}]'`` could not be expressed.
    """
    inp = TrackInputs.model_validate([{"feature": "trajectory-smooth__from__tracks"}])
    assert inp.feature_inputs[0].feature == "trajectory-smooth__from__tracks"
    assert TrackInputs.model_validate(["tracks"]).has_tracks
    assert getattr(TrackInputs, "_track_input", False) is True


def test_build_manifest_track_result_ok(tmp_path):
    """A Result from a track-producing feature (output keeps X/Y) is a valid track input."""
    ds = MockDataset(tmp_path)
    run_id = _setup_feature(
        ds,
        "trajectory-smooth__from__tracks",
        [("g1", "s1"), ("g1", "s2")],
        track_shaped=True,
    )
    inputs = TrackInputs(
        (Result(feature="trajectory-smooth__from__tracks", run_id=run_id),)
    )
    manifest, scope = build_manifest(ds, inputs)
    assert scope.entries == {("g1", "s1"), ("g1", "s2")}
    assert len(manifest) == 2


def test_build_manifest_derived_result_rejected(tmp_path):
    """A Result from a derived feature (no X/Y) is refused as a track input.

    speed-angvel's output drops X/Y, so chaining speed-angvel -> a track feature is
    a type-valid Result but not a track-shaped one; resolution must reject it with a
    clear error rather than silently KeyError at apply time.
    """
    ds = MockDataset(tmp_path)
    run_id = _setup_feature(
        ds,
        "speed-angvel__from__tracks",
        [("g1", "s1")],
        track_shaped=False,
    )
    inputs = TrackInputs((Result(feature="speed-angvel__from__tracks", run_id=run_id),))
    with pytest.raises(ValueError, match="track-shaped|track-producing"):
        build_manifest(ds, inputs)


def test_build_manifest_mixed_intersects(tmp_path):
    ds = MockDataset(tmp_path)
    # Tracks have s1, s2, s3
    add_track_sequences(ds, ("g1", "s1"), ("g1", "s2"), ("g1", "s3"))
    # Feature has only s1, s2 -- no run_id, exercises latest-run resolution
    _setup_feature(ds, "nn", [("g1", "s1"), ("g1", "s2")])

    inputs = Inputs(("tracks", Result(feature="nn")))
    manifest, scope = build_manifest(ds, inputs)
    # Intersection: only s1 and s2
    assert scope.entries == {("g1", "s1"), ("g1", "s2")}
    assert len(manifest) == 2
    # Each entry has 2 file specs (track + feature)
    for key, entry in manifest.items():
        assert len(entry.file_specs) == 2


def test_build_manifest_group_filter(tmp_path):
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), ("g2", "s2"))

    inputs = Inputs(("tracks",))
    manifest, scope = build_manifest(ds, inputs, Scope(groups=["g1"]))
    assert scope.entries == {("g1", "s1")}


@pytest.mark.parametrize(
    "selector",
    [Scope(groups=[]), Scope(sequences=[]), Scope(entries=[])],
)
def test_build_manifest_narrows_a_selector_that_lists_nothing_to_nothing(
    tmp_path: Path, selector: Scope
) -> None:
    """A named selector listing nothing names nothing, and an unset one is all.

    The manifest tested the group and sequence lists for emptiness rather than
    for ``None``, which read an empty one as no restriction. Every other
    narrowing in the codebase tests ``is not None``, and one of the three arms
    disagreeing is what makes a misspelled scope resolve to the whole dataset.
    """
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), ("g2", "s2"))

    manifest, scope = build_manifest(ds, Inputs(("tracks",)), selector)

    assert scope.entries == set()
    assert manifest == {}


def test_build_manifest_covers_everything_for_an_unset_selector(
    tmp_path: Path,
) -> None:
    """The other half of the rule above, which an empty list must not reach."""
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), ("g2", "s2"))

    _, scope = build_manifest(ds, Inputs(("tracks",)), Scope())

    assert scope.entries == {("g1", "s1"), ("g2", "s2")}


def test_build_manifest_entries_filter(tmp_path):
    """An entries selector picks an arbitrary (group, sequence) subset.

    Sequence name "s1" repeats across groups g1 and g2. A bare sequences
    selector would be ambiguous there. An entries one picks the pairs it lists
    and excludes (g1, s2).
    """
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), ("g1", "s2"), ("g2", "s1"))

    inputs = Inputs(("tracks",))
    manifest, scope = build_manifest(
        ds, inputs, Scope(entries=[("g1", "s1"), ("g2", "s1")])
    )
    assert scope.entries == {("g1", "s1"), ("g2", "s1")}
    assert set(manifest.keys()) == {"g1__s1", "g2__s1"}


def test_build_manifest_refuses_entries_beside_groups() -> None:
    """The two used to intersect, narrowing an enumeration already written out.

    The selector refuses the combination. A manifest is built from one selector,
    which puts that intersection out of reach from here.
    """
    with pytest.raises(ValidationError, match="cannot be combined"):
        _ = Scope(groups=["g1"], entries=[("g1", "s1"), ("g2", "s1")])


def test_build_manifest_entries_feature_input(tmp_path):
    """An entries selector also narrows a feature-result input."""
    ds = MockDataset(tmp_path)
    run_id = _setup_feature(
        ds, "speed-angvel", [("g1", "s1"), ("g1", "s2"), ("g2", "s1")]
    )
    inputs = Inputs((Result(feature="speed-angvel", run_id=run_id),))

    manifest, scope = build_manifest(
        ds, inputs, Scope(entries=[("g1", "s2"), ("g2", "s1")])
    )
    assert scope.entries == {("g1", "s2"), ("g2", "s1")}
    assert set(manifest.keys()) == {"g1__s2", "g2__s1"}


def test_build_manifest_adjacency(tmp_path: Path) -> None:
    """A continuous group's entries name their neighbors in frame order."""
    ds = MockDataset(tmp_path, continuous_groups=("g1",))
    add_track_sequences(ds, ("g1", "s1"), ("g1", "s2"), ("g1", "s3"))

    inputs = Inputs(("tracks",))
    manifest, _ = build_manifest(ds, inputs)
    assert len(manifest) == 3

    entry_s1 = manifest["g1__s1"]
    assert entry_s1.prev_entry_key is None
    assert entry_s1.prev_file_specs is None
    assert entry_s1.next_entry_key == "g1__s2"
    assert entry_s1.next_file_specs is not None

    entry_s2 = manifest["g1__s2"]
    assert entry_s2.prev_entry_key == "g1__s1"
    assert entry_s2.prev_file_specs is not None
    assert entry_s2.next_entry_key == "g1__s3"
    assert entry_s2.next_file_specs is not None

    entry_s3 = manifest["g1__s3"]
    assert entry_s3.prev_entry_key == "g1__s2"
    assert entry_s3.prev_file_specs is not None
    assert entry_s3.next_entry_key is None
    assert entry_s3.next_file_specs is None


def _division(first_frame: int, *, follows_gap: bool = False) -> OrderFacts:
    """The order facts of a 10-frame division at *first_frame*."""
    return OrderFacts(first_frame=first_frame, frame_count=10, follows_gap=follows_gap)


@pytest.mark.parametrize(
    ("facts", "pairs"),
    [
        (
            {"s1": _division(0), "s2": _division(10), "s3": _division(20)},
            [("s1", "s2"), ("s2", "s3")],
        ),
        (
            {
                "s1": _division(0),
                "s2": _division(10),
                "s3": _division(20, follows_gap=True),
            },
            [("s1", "s2")],
        ),
        (
            {"s1": _division(0), "s2": _division(10), "s3": _division(30)},
            [("s1", "s2")],
        ),
    ],
    ids=["contiguous", "after-a-gap", "a-division-missing"],
)
def test_divisions_are_neighbors_only_where_their_frames_continue(
    tmp_path: Path, facts: dict[str, OrderFacts], pairs: list[tuple[str, str]]
) -> None:
    """A gap, a store boundary or a missing division ends the overlap between two."""
    ds = MockDataset(
        tmp_path,
        continuous_groups=("rec",),
        division_facts={("rec", name): fact for name, fact in facts.items()},
    )
    add_track_sequences(ds, ("rec", "s1"), ("rec", "s2"), ("rec", "s3"))

    manifest, _ = build_manifest(ds, Inputs(("tracks",)))

    found = [
        (entry.sequence, manifest[entry.next_entry_key].sequence)
        for entry in manifest.values()
        if entry.next_entry_key is not None
    ]
    assert sorted(found) == pairs
    for before, after in pairs:
        assert manifest[f"rec__{after}"].prev_entry_key == f"rec__{before}"
    unpaired = {"s1", "s2", "s3"} - {after for _, after in pairs}
    for name in unpaired:
        assert manifest[f"rec__{name}"].prev_entry_key is None


def test_build_manifest_adjacency_cross_group(tmp_path: Path) -> None:
    """Adjacency does not cross from one continuous group into another."""
    ds = MockDataset(tmp_path, continuous_groups=("g1", "g2"))
    add_track_sequences(ds, ("g1", "s1"), ("g1", "s2"), ("g2", "s3"))

    inputs = Inputs(("tracks",))
    manifest, _ = build_manifest(ds, inputs)

    # g1__s2 next should be None (s3 is in g2)
    assert manifest["g1__s2"].next_entry_key is None
    assert manifest["g1__s2"].next_file_specs is None

    # g2__s3 prev should be None (s2 is in g1)
    assert manifest["g2__s3"].prev_entry_key is None
    assert manifest["g2__s3"].prev_file_specs is None


def test_build_manifest_gives_no_neighbors_outside_a_continuous_group(
    tmp_path: Path,
) -> None:
    """The empty group and an undeclared named group hold independent sequences.

    Only the declared group's entries name neighbors. Every other entry has no
    neighbor key, file or extent on either side, however its group is named.
    """
    ds = MockDataset(tmp_path, continuous_groups=("rec",))
    add_track_sequences(
        ds,
        ("rec", "s1"),
        ("rec", "s2"),
        ("", "a"),
        ("", "b"),
        ("ns", "x"),
        ("ns", "y"),
    )

    manifest, _ = build_manifest(ds, Inputs(("tracks",)))

    assert manifest["rec__s1"].next_entry_key == "rec__s2"
    assert manifest["rec__s2"].prev_entry_key == "rec__s1"
    for key in ("a", "b", "ns__x", "ns__y"):
        entry = manifest[key]
        assert not entry.continuous
        assert entry.prev_entry_key is None
        assert entry.prev_file_specs is None
        assert entry.prev_extent is None
        assert entry.next_entry_key is None
        assert entry.next_file_specs is None
        assert entry.next_extent is None


def test_iter_manifest_yields_keydata(tmp_path):
    ds = MockDataset(tmp_path)
    add_track_sequences(ds, ("g1", "s1"), ("g1", "s2"), n_rows=10)

    inputs = Inputs(("tracks",))
    manifest, _ = build_manifest(ds, inputs)

    results = list(iter_manifest(manifest))
    assert len(results) == 2
    for entry_key, df in results:
        assert isinstance(entry_key, str)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 10


def test_iter_manifest_mixed_inner_join(tmp_path):
    ds = MockDataset(tmp_path)

    # Tracks: frames 0-9
    add_track_sequences(ds, ("g1", "s1"), n_rows=10)

    # Feature: frames 2-7 only
    run_id = "v1-abc"
    feat_dir = ds.get_root("features") / "narrowfeat"
    run_dir = feat_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    feat_path = run_dir / "g1__s1.parquet"
    pd.DataFrame(
        {
            "frame": range(2, 8),
            "time": [f / 30.0 for f in range(2, 8)],
            "id": [0] * 6,
            "feat_b": np.random.randn(6),
        }
    ).to_parquet(feat_path)

    idx = feature_index(feat_dir / "index.csv")
    idx.ensure()
    idx.append(
        [
            FeatureIndexRow(
                run_id=run_id,
                feature="narrowfeat",
                version="0.1",
                group="g1",
                sequence="s1",
                abs_path=str(feat_path),
                n_rows=6,
                params_hash="abc",
            )
        ]
    )
    idx.mark_finished(run_id)

    inputs = Inputs(("tracks", Result(feature="narrowfeat", run_id=run_id)))
    manifest, _ = build_manifest(ds, inputs)

    results = list(iter_manifest(manifest))
    assert len(results) == 1
    entry_key, df = results[0]
    # Inner join on frames 2-7 -> 6 rows
    assert len(df) == 6


# --- Helpers for overlap / filter_factory tests ---


def _build_three_seq_manifest(
    tmp_path: Path,
    *,
    n_ids: int = 1,
    contiguous: bool = True,
    continuous: bool = True,
    n_frames: int = 10,
) -> dict[str, ManifestEntry]:
    """A 3-sequence group with adjacency, as the resolvers would have built it.

    ``contiguous`` chooses the frame axis: numbered across the whole group, as a
    continuous recording is, or restarted at zero for each sequence, which is
    what every mosaic converter writes today and what overlap has to refuse.
    """
    names = ("s1", "s2", "s3")
    paths: dict[str, Path] = {}
    extents: dict[str, tuple[int, int]] = {}
    for index, name in enumerate(names):
        start = index * n_frames if contiguous else 0
        path = tmp_path / f"g1__{name}.parquet"
        track_table(
            "g1", name, n_rows=n_frames, n_ids=n_ids, start_frame=start
        ).to_parquet(path)
        paths[name] = path
        extents[name] = (start, start + n_frames - 1)

    def specs(name: str) -> FileSpecs:
        return stored_specs(paths[name])

    def entry(index: int) -> ManifestEntry:
        name = names[index]
        prev_name = names[index - 1] if index > 0 else None
        next_name = names[index + 1] if index < len(names) - 1 else None
        return ManifestEntry(
            file_specs=specs(name),
            prev_file_specs=None if prev_name is None else specs(prev_name),
            prev_entry_key=None if prev_name is None else f"g1__{prev_name}",
            next_file_specs=None if next_name is None else specs(next_name),
            next_entry_key=None if next_name is None else f"g1__{next_name}",
            entry_key=f"g1__{name}",
            group="g1",
            sequence=name,
            continuous=continuous,
            core_extent=extents[name],
            prev_extent=None if prev_name is None else extents[prev_name],
            next_extent=None if next_name is None else extents[next_name],
        )

    return {f"g1__{name}": entry(index) for index, name in enumerate(names)}


# --- overlap_frames tests ---


def test_verify_overlap_refuses_a_neighbor_outside_a_continuous_group(
    tmp_path: Path,
) -> None:
    """A neighbor on an entry outside a continuous group is an inconsistent manifest.

    ``build_manifest`` gives such an entry no neighbor, and the check agrees
    with the builder about which entries read context.
    """
    manifest = _build_three_seq_manifest(tmp_path, continuous=False)

    with pytest.raises(RuntimeError, match="outside a continuous group"):
        verify_overlap_supported(manifest, 3)


def test_iter_manifest_overlap_frames_zero(tmp_path):
    """overlap_frames=0 loads no neighbour and selects the whole segment."""
    manifest = _build_three_seq_manifest(tmp_path)
    results = list(iter_manifest(manifest, overlap_frames=0))
    assert len(results) == 3
    for index, (_key, df, selector) in enumerate(results):
        assert len(df) == 10
        assert (selector.first, selector.last) == (index * 10, index * 10 + 9)


def test_iter_manifest_overlap_frames_positive(tmp_path):
    """overlap_frames > 0 loads and concatenates neighbour data."""
    manifest = _build_three_seq_manifest(tmp_path)
    results = list(iter_manifest(manifest, overlap_frames=3))
    assert len(results) == 3

    # s1: no prev, has next -> 10 core + 3 next = 13
    key_s1, df_s1, sel_s1 = results[0]
    assert key_s1 == "g1__s1"
    assert (sel_s1.first, sel_s1.last) == (0, 9)
    assert len(df_s1) == 13

    # s2: has prev and next -> 3 prev + 10 core + 3 next = 16
    key_s2, df_s2, sel_s2 = results[1]
    assert key_s2 == "g1__s2"
    assert (sel_s2.first, sel_s2.last) == (10, 19)
    assert len(df_s2) == 16

    # s3: has prev, no next -> 3 prev + 10 core = 13
    key_s3, df_s3, sel_s3 = results[2]
    assert key_s3 == "g1__s3"
    assert (sel_s3.first, sel_s3.last) == (20, 29)
    assert len(df_s3) == 13


def test_overlap_context_is_counted_in_frames_not_rows(tmp_path):
    """The window is N frames wide however many individuals a frame holds.

    ``.iloc[-N:]`` took N rows, so three individuals turned a request for three
    frames of context into one. The row count then varied with the population and
    nothing said so.
    """
    manifest = _build_three_seq_manifest(tmp_path, n_ids=3)
    _key, df, selector = list(iter_manifest(manifest, overlap_frames=3))[1]

    before = sorted(df.loc[df["frame"] < selector.first, "frame"].unique())
    after = sorted(df.loc[df["frame"] > selector.last, "frame"].unique())
    assert before == [7, 8, 9]
    assert after == [20, 21, 22]
    assert len(df) == 3 * (3 + 10 + 3)


def test_iter_manifest_overlap_frames_exceeds_neighbor(tmp_path):
    """A window wider than the neighbour takes all of it, with no special case."""
    manifest = _build_three_seq_manifest(tmp_path)
    results = list(iter_manifest(manifest, overlap_frames=50))
    assert len(results) == 3

    key_s2, df_s2, sel_s2 = results[1]
    assert key_s2 == "g1__s2"
    assert (sel_s2.first, sel_s2.last) == (10, 19)
    assert len(df_s2) == 30


def test_iter_manifest_no_overlap_yields_two_tuples(tmp_path):
    """overlap_frames=None (default) yields 2-tuples."""
    manifest = _build_three_seq_manifest(tmp_path)
    results = list(iter_manifest(manifest))
    assert len(results) == 3
    for item in results:
        assert len(item) == 2


# --- filter_factory tests ---


def test_iter_manifest_filter_factory(tmp_path):
    """filter_factory filters are applied to the loaded data."""
    manifest = _build_three_seq_manifest(tmp_path)

    def factory(entry_key: str) -> Iterable[Callable[[pd.DataFrame], pd.DataFrame]]:
        # Keep only first 5 rows
        return [lambda df: df.iloc[:5]]

    results = list(iter_manifest(manifest, filter_factory=factory))
    assert len(results) == 3
    for entry_key, df in results:
        assert len(df) == 5


def test_iter_manifest_filter_factory_with_overlap(tmp_path):
    """filter_factory is applied to both core and neighbor segments."""
    manifest = _build_three_seq_manifest(tmp_path)

    def factory(entry_key: str) -> Iterable[Callable[[pd.DataFrame], pd.DataFrame]]:
        # Keep only first 5 rows of each segment
        return [lambda df: df.iloc[:5]]

    results = list(iter_manifest(manifest, filter_factory=factory, overlap_frames=3))
    assert len(results) == 3

    # Each segment is filtered to its first 5 frames, then the neighbours are
    # windowed to the 3 frames nearest the boundary of what survived.
    key_s2, df_s2, sel_s2 = results[1]
    assert key_s2 == "g1__s2"
    assert (sel_s2.first, sel_s2.last) == (10, 14)
    assert sorted(df_s2["frame"].unique()) == [2, 3, 4, 10, 11, 12, 13, 14, 20, 21, 22]


def test_iter_manifest_filter_factory_empty_skips(tmp_path):
    """Entries filtered to empty are skipped."""
    manifest = _build_three_seq_manifest(tmp_path)

    def factory(entry_key: str) -> Iterable[Callable[[pd.DataFrame], pd.DataFrame]]:
        # Return empty DataFrame
        return [lambda df: df.iloc[0:0]]

    results = list(iter_manifest(manifest, filter_factory=factory))
    assert len(results) == 0


# --------------------------------------------------------------------------- #
# Feature-chaining contract for the social/interaction features
# --------------------------------------------------------------------------- #

_CHAINED_FEATURES = [
    "ffgroups-metrics",
    "social-motion-summary",
    "nn-delta-response",
    "nn-delta-bins",
    "collective-motion-metrics",
    "local-order-metrics",
]


@pytest.mark.parametrize("feature_name", _CHAINED_FEATURES)
def test_social_features_accept_derived_results(tmp_path, feature_name):
    """These four are wired downstream of nearest-neighbor / speed-angvel / ffgroups.

    Those producers join back only ``meta_set()`` and so drop X/Y, which the
    track-input contract refuses. The features therefore declare the permissive
    ``Inputs[TrackInput | Result]`` rather than ``TrackInputs``: they take their
    positions from a track-shaped input (trajectory-smooth) and merely *merge*
    the derived columns. Reverting any of them to ``TrackInputs`` breaks the
    whole downstream half of a realistic pipeline, and it breaks it at manifest
    time with an error naming only one of the inputs -- hence this test.
    """
    from mosaic.behavior.feature_library import FEATURES

    cls = next(c for c in FEATURES.values() if getattr(c, "name", None) == feature_name)
    assert getattr(cls.Inputs, "_track_input", False) is False, (
        f"{feature_name} declares TrackInputs; it cannot be fed a derived Result"
    )

    ds = MockDataset(tmp_path)
    smooth_run = _setup_feature(
        ds, "trajectory-smooth__from__tracks", [("g1", "s1")], track_shaped=True
    )
    derived_run = _setup_feature(
        ds, "speed-angvel__from__tracks", [("g1", "s1")], track_shaped=False
    )
    inputs = cls.Inputs(
        (
            Result(feature="trajectory-smooth__from__tracks", run_id=smooth_run),
            Result(feature="speed-angvel__from__tracks", run_id=derived_run),
        )
    )
    manifest, scope = build_manifest(ds, inputs)
    assert scope.entries == {("g1", "s1")}
    assert len(manifest) == 1


@pytest.mark.parametrize("feature_name", _CHAINED_FEATURES)
def test_widening_inputs_did_not_move_the_identifier(feature_name):
    """The permissive form is a *class* change, so the hashed payload is untouched.

    ``run_id`` hashes ``feature.inputs.model_dump()``, and ``Inputs`` is a
    RootModel -- the dump is the tuple of items, not the class. If this ever
    stops holding, every cached run of these features silently orphans.
    """
    from mosaic.behavior.feature_library import FEATURES

    cls = next(c for c in FEATURES.values() if getattr(c, "name", None) == feature_name)
    assert cls.Inputs(("tracks",)).model_dump() == ("tracks",)


# --- stacked inputs --------------------------------------------------------------


def _dataset(ds: MockDataset) -> Dataset:
    """The mock, typed as the Dataset the manifest builder takes."""
    return cast("Dataset", ds)


def _two_runs(
    ds: MockDataset, first: list[tuple[str, str]], second: list[tuple[str, str]]
) -> Inputs:
    """Two runs of one feature, each over the entries given."""
    a = _setup_feature(ds, "clf", first, run_id="v1-aaa")
    b = _setup_feature(ds, "clf", second, run_id="v1-bbb")
    return Inputs(
        (
            Result(feature="clf", run_id=a),
            Result(feature="clf", run_id=b),
        )
    )


def test_stacked_inputs_hold_the_union_of_their_entries_each_from_its_own_file(
    tmp_path: Path,
):
    ds = MockDataset(tmp_path)
    inputs = _two_runs(ds, [("g1", "s1"), ("g1", "s2")], [("g2", "s3"), ("g2", "s4")])

    manifest, scope = build_manifest(_dataset(ds), inputs, stack=True)

    assert scope.entries == {("g1", "s1"), ("g1", "s2"), ("g2", "s3"), ("g2", "s4")}
    assert sorted(manifest) == sorted(
        f"{group}__{sequence}" for group, sequence in scope.entries
    )
    for entry in manifest.values():
        assert len(entry.file_specs) == 1
        assert (
            entry.file_specs[0][0].path.name
            == f"{entry.group}__{entry.sequence}.parquet"
        )
    loaded = [frame for _, frame in iter_manifest(manifest)]
    assert len(loaded) == 4
    assert all("feat_a" in frame.columns for frame in loaded)


def test_inputs_that_do_not_stack_still_intersect(tmp_path: Path):
    """The default is the entry-coverage rule: disjoint inputs share no entry."""
    ds = MockDataset(tmp_path)
    inputs = _two_runs(ds, [("g1", "s1")], [("g1", "s2")])

    manifest, scope = build_manifest(_dataset(ds), inputs)

    assert manifest == {}
    assert scope.entries == set()


def test_stacked_inputs_refuse_an_entry_that_two_of_them_hold(tmp_path: Path):
    from mosaic.core.pipeline.manifest import StackedEntryOverlap

    ds = MockDataset(tmp_path)
    inputs = _two_runs(ds, [("g1", "s1"), ("g1", "s2")], [("g1", "s2"), ("g1", "s3")])

    with pytest.raises(StackedEntryOverlap, match=r"\('g1', 's2'\) in inputs 0 and 1"):
        _ = build_manifest(_dataset(ds), inputs, stack=True)


def test_a_scope_that_leaves_the_shared_entry_out_lets_the_inputs_stack(tmp_path: Path):
    ds = MockDataset(tmp_path)
    inputs = _two_runs(ds, [("g1", "s1"), ("g1", "s2")], [("g1", "s2"), ("g2", "s3")])

    manifest, scope = build_manifest(
        _dataset(ds), inputs, Scope(entries=[("g1", "s1"), ("g2", "s3")]), stack=True
    )

    assert scope.entries == {("g1", "s1"), ("g2", "s3")}
    assert len(manifest) == 2


def test_one_stacked_input_is_the_input_itself(tmp_path: Path):
    ds = MockDataset(tmp_path)
    run = _setup_feature(ds, "clf", [("g1", "s1"), ("g1", "s2")])
    inputs = Inputs((Result(feature="clf", run_id=run),))

    stacked, stacked_scope = build_manifest(_dataset(ds), inputs, stack=True)
    plain, plain_scope = build_manifest(_dataset(ds), inputs)

    assert stacked_scope.entries == plain_scope.entries
    assert stacked == plain


def _pairs_and_individuals_manifest(tmp_path: Path) -> dict[str, ManifestEntry]:
    """Three contiguous sequences, each read as pair rows beside individual rows."""
    manifest = _build_three_seq_manifest(tmp_path, n_ids=2)
    pair_specs: dict[str, tuple[TableReference, LoadSpec]] = {}
    for key, entry in manifest.items():
        tracks = pd.read_parquet(entry.file_specs[0][0].path)
        frames = sorted(int(frame) for frame in tracks["frame"].unique())
        pairs = pd.DataFrame(
            [
                {"frame": frame, "id1": a, "id2": 1 - a, "perspective": a}
                for frame in frames
                for a in (0, 1)
            ]
        )
        pair_path = tmp_path / f"{entry.sequence}.pairs.parquet"
        pairs.to_parquet(pair_path)
        (pair_specs[key],) = stored_specs(pair_path)
    for key, entry in manifest.items():
        entry.file_specs.insert(0, pair_specs[key])
        if entry.prev_file_specs is not None and entry.prev_entry_key is not None:
            entry.prev_file_specs.insert(0, pair_specs[entry.prev_entry_key])
        if entry.next_file_specs is not None and entry.next_entry_key is not None:
            entry.next_file_specs.insert(0, pair_specs[entry.next_entry_key])
    return manifest


def test_overlap_context_is_widened_onto_the_neighbors_pair_rows(
    tmp_path: Path,
) -> None:
    """A neighbor is loaded under the entry's widening, so its rows join too."""
    manifest = _pairs_and_individuals_manifest(tmp_path)

    _key, df, selector = list(
        iter_manifest(manifest, overlap_frames=3, expands_individuals=True)
    )[1]

    assert {"X__id1", "X__id2"} <= set(df.columns)
    assert df["X__id1"].notna().all()
    assert sorted(df.loc[df["frame"] < selector.first, "frame"].unique()) == [7, 8, 9]
    assert sorted(df.loc[df["frame"] > selector.last, "frame"].unique()) == [
        20,
        21,
        22,
    ]


def test_a_neighbor_without_pair_rows_gives_no_context(tmp_path: Path) -> None:
    """The entry is reported, and its neighbor reads it as an absent neighbor."""
    manifest = _pairs_and_individuals_manifest(tmp_path)
    first = manifest["g1__s1"].file_specs[0][0].path
    pd.read_parquet(first).iloc[0:0].to_parquet(first)
    missing: list[str] = []

    loaded = list(
        iter_manifest(
            manifest,
            overlap_frames=3,
            expands_individuals=True,
            on_rows_missing=lambda key, _exc: missing.append(key),
        )
    )

    assert missing == ["g1__s1"]
    assert [key for key, _, _ in loaded] == ["g1__s2", "g1__s3"]
    _key, df, selector = loaded[0]
    assert not (df["frame"] < selector.first).any()
    assert (df["frame"] > selector.last).any()


class _NoRowsForEntry(EntryRowsMissing):
    """An entry-loss error that is not a pair loss."""


def test_an_entry_that_loses_its_rows_goes_to_on_rows_missing_and_iteration_goes_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _pairs_and_individuals_manifest(tmp_path)
    lost = manifest["g1__s2"].file_specs

    def loading(
        file_specs: list[tuple[StoredTable, LoadSpec]], *_: object, **__: object
    ) -> pd.DataFrame | None:
        if file_specs == lost:
            msg = "no rows for this entry"
            raise _NoRowsForEntry(msg)
        return pd.DataFrame({"frame": [0]})

    monkeypatch.setattr(manifest_module, "load_entry_data", loading)
    missing: list[tuple[str, Exception]] = []

    loaded = list(
        iter_manifest(
            manifest, on_rows_missing=lambda key, exc: missing.append((key, exc))
        )
    )

    assert [key for key, _exc in missing] == ["g1__s2"]
    assert type(missing[0][1]) is _NoRowsForEntry
    assert [key for key, _ in loaded] == ["g1__s1", "g1__s3"]


# --- the part a feature input adds to the inputs cell ----------------------------


def test_an_input_part_of_two_blank_halves_and_no_state_is_blank() -> None:
    assert input_part("", "", "", "", "") == ""


def test_an_input_part_without_a_state_is_its_two_halves() -> None:
    assert input_part("own", "inherited", "", "", "") == "own/inherited"
    assert input_part("own", "", "", "", "") == "own/"
    assert input_part("", "inherited", "", "", "") == "/inherited"


def test_an_input_part_with_a_state_leads_with_it() -> None:
    assert (
        input_part("own", "inherited", "model=d1", "", "") == "model=d1|own/inherited"
    )
    assert input_part("", "", "d1", "", "") == "d1|/"


def test_an_input_part_with_a_join_leads_with_the_keys() -> None:
    assert input_part("own", "inherited", "", "arena", "") == "join=arena;own/inherited"
    assert input_part("", "", "", "bin_end,bin_start", "") == "join=bin_end,bin_start;/"


def test_an_input_part_of_a_join_alone_is_not_blank() -> None:
    assert input_part("", "", "", "arena", "") == "join=arena;/"


def test_an_input_part_with_a_join_and_a_state_leads_with_the_join() -> None:
    part = input_part("own", "inherited", "model=d1", "arena", "")

    assert part == "join=arena;model=d1|own/inherited"


def test_an_input_part_with_a_blank_join_is_the_part_without_one() -> None:
    assert (
        input_part("own", "inherited", "model=d1", "", "") == "model=d1|own/inherited"
    )
    assert input_part("", "", "", "", "") == ""


def test_a_part_with_a_join_in_a_nested_part_keeps_the_prefix_of_each_level() -> None:
    inner = input_part("a", "", "", "arena", "")
    outer = input_part("b", inner, "", "bin_end,bin_start", "")

    assert inner == "join=arena;a/"
    assert outer == "join=bin_end,bin_start;b/join=arena;a/"
    assert outer != input_part("b", inner, "", "", "")
    assert input_part("b", inner, "", "", "") != input_part("b", "a/", "", "arena", "")


def test_parts_that_differ_in_where_the_state_begins_differ() -> None:
    inherited_state = input_part("a", "b|c/d", "", "", "")
    own_state = input_part("b", "c/d", "a", "", "")

    assert inherited_state == "a/b|c/d"
    assert own_state == "a|b/c/d"
    assert inherited_state != own_state
    assert input_part("a", "b/s", "", "", "") != input_part("a", "b", "s", "", "")


def test_parts_that_differ_in_where_the_join_begins_differ() -> None:
    inherited_join = input_part("a", "join=k;b/", "", "", "")
    own_join = input_part("a", "b/", "", "k", "")

    assert inherited_join == "a/join=k;b/"
    assert own_join == "join=k;a/b/"
    assert inherited_join != own_join


def test_an_input_part_with_a_media_scale_leads_with_the_cell() -> None:
    cell = "cm_per_pixel=0.25"

    assert input_part("own", "inherited", "", "", cell) == (
        "media_scale=cm_per_pixel=0.25;own/inherited"
    )
    assert input_part("", "", "", "", cell) == "media_scale=cm_per_pixel=0.25;/"
    assert input_part("own", "inherited", "model=d1", "arena", cell) == (
        "media_scale=cm_per_pixel=0.25;join=arena;model=d1|own/inherited"
    )


def test_an_input_part_with_a_blank_media_scale_is_the_part_without_one() -> None:
    assert input_part("own", "inherited", "model=d1", "arena", "") == (
        "join=arena;model=d1|own/inherited"
    )
    assert input_part("", "", "", "", "") == ""


def test_two_media_scales_give_two_parts() -> None:
    first = input_part("own", "", "", "", "cm_per_pixel=0.25")
    second = input_part("own", "", "", "", "cm_per_pixel=0.5")

    assert first != second
    assert first != input_part("own", "", "", "", "")


def test_parts_that_differ_in_where_the_media_scale_begins_differ() -> None:
    cell = "cm_per_pixel=0.25"
    inherited = input_part("a", f"media_scale={cell};b/", "", "", "")
    own = input_part("a", "b/", "", "", cell)

    assert inherited == f"a/media_scale={cell};b/"
    assert own == f"media_scale={cell};a/b/"
    assert inherited != own


def test_an_input_part_with_referred_tables_leads_with_their_cell() -> None:
    cell = "bouts=d1,zones=none"
    scale = "cm_per_pixel=0.25"

    assert input_part("own", "inherited", "", "", "", cell) == (
        "references=bouts=d1,zones=none;own/inherited"
    )
    assert input_part("", "", "", "", "", cell) == ("references=bouts=d1,zones=none;/")
    assert input_part("own", "inherited", "model=d1", "arena", scale, cell) == (
        "references=bouts=d1,zones=none;media_scale=cm_per_pixel=0.25;"
        "join=arena;model=d1|own/inherited"
    )


def test_every_input_part_over_a_small_alphabet_is_its_own_spelling() -> None:
    """No two ``(own, inherited, state, join, scale, cell)`` tuples give one part."""
    halves = ("", "a", "b")
    states = ("", "s", "references=d")
    joins = ("", "k", "k,l")
    scales = ("", "cm_per_pixel=0.5", "cm_per_pixel=unrecorded")
    cells = ("", "f=d", "f=none,g=undigested")
    # One level of upstream parts over all six arguments, two values each, so a
    # deeper part starts with each of the prefixes.
    deeper = itertools.product(
        ("", "a"),
        ("", "a/"),
        ("", "references=d"),
        ("", "k"),
        ("", "cm_per_pixel=0.5"),
        ("", "f=d"),
    )
    inherited = {input_part(*key) for key in deeper}
    spelled: dict[str, tuple[str, str, str, str, str, str]] = {}
    for key in itertools.product(
        halves, sorted(inherited), states, joins, scales, cells
    ):
        if any(key):
            assert spelled.setdefault(input_part(*key), key) == key


def test_build_manifest_and_the_current_cells_give_equal_input_parts(
    tmp_path: Path,
) -> None:
    """A row that recorded the manifest's cell is served, and one without the state drifts."""
    ds = make_dataset(tmp_path / "ds")
    pairs = [("g1", "s1"), ("g1", "s2")]
    upstream = _setup_feature(
        ds,
        "up",
        pairs,
        consumed_roots="media_raw",
        consumed_composition="own",
        consumed_input_composition="inherited",
        consumed_model_state="model=d1",
    )
    _, scope = build_manifest(ds, Inputs((Result(feature="up", run_id=upstream),)))
    expected = input_part("own", "inherited", "model=d1", "", "")
    assert scope.input_root_compositions == {entry: expected for entry in pairs}
    run_params = RunParams.model_validate(
        {"_inputs": [{"feature": "up", "run_id": upstream}]}
    )

    served = _setup_feature(ds, "served", pairs, consumed_input_composition=expected)
    stateless = _setup_feature(
        ds,
        "stateless",
        pairs,
        consumed_input_composition=input_part("own", "inherited", "", "", ""),
    )

    assert drifted_entries(ds, "served", served, run_params) == ()
    assert drifted_entries(ds, "stateless", stateless, run_params) == tuple(pairs)


def test_an_upstream_row_that_joined_a_summary_key_leads_its_part_with_it(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    pairs = [("g1", "s1"), ("g1", "s2")]
    upstream = _setup_feature(
        ds,
        "up",
        pairs,
        consumed_roots="media_raw",
        consumed_composition="own",
        consumed_input_composition="inherited",
        consumed_summary_join="arena",
    )
    _, scope = build_manifest(ds, Inputs((Result(feature="up", run_id=upstream),)))
    expected = input_part("own", "inherited", "", "arena", "")
    assert scope.input_root_compositions == {entry: expected for entry in pairs}
    assert expected == "join=arena;own/inherited"
    run_params = RunParams.model_validate(
        {"_inputs": [{"feature": "up", "run_id": upstream}]}
    )

    served = _setup_feature(ds, "served", pairs, consumed_input_composition=expected)
    before = _setup_feature(
        ds,
        "before",
        pairs,
        consumed_input_composition=input_part("own", "inherited", "", "", ""),
    )

    assert drifted_entries(ds, "served", served, run_params) == ()
    assert drifted_entries(ds, "before", before, run_params) == tuple(pairs)


def test_an_upstream_row_that_read_a_media_scale_leads_its_part_with_it(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    pairs = [("g1", "s1"), ("g1", "s2")]
    upstream = _setup_feature(
        ds,
        "up",
        pairs,
        consumed_roots="media_raw",
        consumed_composition="own",
        consumed_input_composition="inherited",
        consumed_media_scale="cm_per_pixel=0.25",
    )
    _, scope = build_manifest(ds, Inputs((Result(feature="up", run_id=upstream),)))
    expected = input_part("own", "inherited", "", "", "cm_per_pixel=0.25")
    assert scope.input_root_compositions == {entry: expected for entry in pairs}
    run_params = RunParams.model_validate(
        {"_inputs": [{"feature": "up", "run_id": upstream}]}
    )

    served = _setup_feature(ds, "served", pairs, consumed_input_composition=expected)
    before = _setup_feature(
        ds,
        "before",
        pairs,
        consumed_input_composition=input_part("own", "inherited", "", "", ""),
    )

    assert drifted_entries(ds, "served", served, run_params) == ()
    assert drifted_entries(ds, "before", before, run_params) == tuple(pairs)


# --- a row that records an earlier merge ------------------------------------------


def _footer_reads(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    from mosaic.core.pipeline import parquet_reader

    return record_path_calls(monkeypatch, parquet_reader, "parse_footer")


def _reading(upstream: str) -> RunParams:
    return RunParams.model_validate(
        {"_inputs": [{"feature": "up", "run_id": upstream}]}
    )


def test_a_row_recorded_as_an_earlier_merge_reads_as_drifted_without_a_footer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    pairs = [("g1", "s1"), ("g1", "s2"), ("g1", "s3")]
    upstream = _setup_feature(ds, "up", pairs)
    run_params = _reading(upstream)
    marked = _setup_feature(ds, "marked", pairs, consumed_summary_join="legacy:arena")
    joined = _setup_feature(ds, "joined", pairs, consumed_summary_join="arena")
    blank = _setup_feature(ds, "blank", pairs)
    reads = _footer_reads(monkeypatch)

    assert drifted_entries(ds, "marked", marked, run_params) == tuple(pairs)
    assert drifted_entries(ds, "joined", joined, run_params) == ()
    assert drifted_entries(ds, "blank", blank, run_params) == ()
    assert reads == []


def test_only_the_rows_recorded_as_an_earlier_merge_read_as_drifted(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    pairs = [("g1", "s1"), ("g1", "s2")]
    upstream = _setup_feature(ds, "up", pairs)
    run_params = _reading(upstream)
    run_id = _setup_feature(ds, "mixed", pairs)
    path = ds.get_root("features") / "mixed" / "index.csv"
    stored = pd.read_csv(path, dtype=str, keep_default_na=False)
    stored.loc[stored["sequence"] == "s2", "consumed_summary_join"] = "legacy:arena"
    stored.to_csv(path, index=False)

    assert drifted_entries(ds, "mixed", run_id, run_params) == (("g1", "s2"),)


# --- a declared step takes the entries of input 0 ----------------------------------

_S1, _S2, _S3, _S4, _S9 = (
    ("g1", "s1"),
    ("g1", "s2"),
    ("g1", "s3"),
    ("g1", "s4"),
    ("g2", "s9"),
)


def _three_inputs(ds: MockDataset) -> Inputs:
    """Tracks of four entries, a run without ``s2``, and a run without ``s3``.

    Each later run also holds an entry that the tracks lack.
    """
    add_track_sequences(ds, _S1, _S2, _S3, _S4)
    early = _setup_feature(ds, "early", [_S1, _S3, _S9], run_id="v1-aaa")
    late = _setup_feature(ds, "late", [_S1, _S2], run_id="v1-bbb")
    return Inputs(
        (
            "tracks",
            Result(feature="early", run_id=early),
            Result(feature="late", run_id=late),
        )
    )


def test_a_declared_step_takes_the_entries_of_input_0_and_notes_the_inputs_that_lack_one(
    tmp_path: Path,
) -> None:
    ds = MockDataset(tmp_path)
    inputs = _three_inputs(ds)

    manifest, scope = build_manifest(_dataset(ds), inputs, join=InputJoin())
    undeclared, undeclared_scope = build_manifest(_dataset(ds), inputs)

    assert scope.entries == {_S1, _S2, _S3, _S4}
    assert sorted(manifest) == ["g1__s1", "g1__s2", "g1__s3", "g1__s4"]
    assert {key: entry.missing_inputs for key, entry in manifest.items()} == {
        "g1__s1": (),
        "g1__s2": (1,),
        "g1__s3": (2,),
        "g1__s4": (1, 2),
    }
    assert {key: len(entry.file_specs) for key, entry in manifest.items()} == {
        "g1__s1": 3,
        "g1__s2": 2,
        "g1__s3": 2,
        "g1__s4": 1,
    }
    assert undeclared_scope.entries == {_S1}
    assert [entry.missing_inputs for entry in undeclared.values()] == [()]


def test_the_selector_narrows_the_entries_of_input_0_under_a_declaration(
    tmp_path: Path,
) -> None:
    ds = MockDataset(tmp_path)
    inputs = _three_inputs(ds)

    manifest, scope = build_manifest(
        _dataset(ds), inputs, Scope(entries=[_S2, _S9]), join=InputJoin()
    )

    assert scope.entries == {_S2}
    assert list(manifest) == ["g1__s2"]
    assert manifest["g1__s2"].missing_inputs == (1,)


def _cell_inputs(ds: MockDataset) -> Inputs:
    """Two runs, input 0 over ``s1`` and ``s2`` and input 1 over ``s2`` and ``s3``."""
    first = _setup_feature(
        ds,
        "first",
        [_S1, _S2],
        run_id="v1-aaa",
        consumed_tracks_composition="a",
        consumed_composition="own-a",
    )
    second = _setup_feature(
        ds,
        "second",
        [_S2, _S3],
        run_id="v1-bbb",
        consumed_tracks_composition="b",
        consumed_composition="own-b",
    )
    return Inputs(
        (Result(feature="first", run_id=first), Result(feature="second", run_id=second))
    )


def test_a_declared_step_builds_the_inputs_cells_over_the_entries_of_input_0(
    tmp_path: Path,
) -> None:
    ds = MockDataset(tmp_path)
    inputs = _cell_inputs(ds)
    first_part = input_part("own-a", "", "", "", "")
    second_part = input_part("own-b", "", "", "", "")

    _, declared = build_manifest(_dataset(ds), inputs, join=InputJoin())
    _, undeclared = build_manifest(_dataset(ds), inputs)

    assert declared.input_tracks_compositions == {_S1: "a+", _S2: "a+b"}
    assert declared.input_root_compositions == {
        _S1: f"{first_part}+",
        _S2: f"{first_part}+{second_part}",
    }
    assert undeclared.input_tracks_compositions == {_S1: "a+", _S2: "a+b", _S3: "+b"}
    assert [part.entries for part in declared.input_tracks_parts] == [
        {_S1, _S2},
        {_S2, _S3},
    ]


def test_a_declared_step_keeps_the_cells_of_a_neighbor_outside_the_selector(
    tmp_path: Path,
) -> None:
    ds = MockDataset(tmp_path)
    inputs = _cell_inputs(ds)

    _, declared = build_manifest(
        _dataset(ds), inputs, Scope(entries=[_S1]), join=InputJoin()
    )

    assert declared.entries == {_S1}
    assert declared.input_tracks_compositions == {_S1: "a+", _S2: "a+b"}


# --- the entries an undeclared intersection leaves out ----------------------------


def _intersected_inputs(ds: MockDataset) -> Inputs:
    """Tracks of three entries, a run of ``s1``, ``s3`` and ``s9``, and a run of ``s1``."""
    add_track_sequences(ds, _S1, _S2, _S3)
    wide = _setup_feature(ds, "wide", [_S1, _S3, _S9], run_id="v1-aaa")
    narrow = _setup_feature(ds, "narrow", [_S1], run_id="v1-bbb")
    return Inputs(
        (
            "tracks",
            Result(feature="wide", run_id=wide),
            Result(feature="narrow", run_id=narrow),
        )
    )


def test_a_selected_run_names_the_entries_the_intersection_leaves_out(
    tmp_path: Path,
) -> None:
    ds = MockDataset(tmp_path)
    inputs = _intersected_inputs(ds)

    manifest, scope = build_manifest(
        _dataset(ds), inputs, Scope(entries=[_S1, _S2, _S3])
    )

    assert list(manifest) == ["g1__s1"]
    assert scope.entries_left_out == {_S2: (1, 2), _S3: (2,)}


def test_the_entries_a_selector_does_not_name_are_not_left_out(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    inputs = _intersected_inputs(ds)

    _, scope = build_manifest(_dataset(ds), inputs, Scope(entries=[_S1, _S3]))

    assert scope.entries_left_out == {_S3: (2,)}


def test_a_scope_free_run_leaves_no_entry_out(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    inputs = _intersected_inputs(ds)

    _, unscoped = build_manifest(_dataset(ds), inputs)
    _, explicit = build_manifest(_dataset(ds), inputs, Scope())

    assert unscoped.entries == {_S1}
    assert unscoped.entries_left_out == {}
    assert explicit.entries_left_out == {}


def test_a_stack_and_a_declaration_leave_no_entry_out(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    inputs = _intersected_inputs(ds)
    selector = Scope(entries=[_S1, _S2, _S3, _S9])
    stacked_inputs = _two_runs(ds, [_S1], [_S2])

    _, undeclared = build_manifest(_dataset(ds), inputs, selector)
    _, declared = build_manifest(_dataset(ds), inputs, selector, join=InputJoin())
    _, stacked = build_manifest(_dataset(ds), stacked_inputs, selector, stack=True)

    assert undeclared.entries_left_out == {_S2: (1, 2), _S3: (2,), _S9: (0, 2)}
    assert declared.entries_left_out == {}
    assert stacked.entries_left_out == {}


def test_a_stack_ignores_a_declaration(tmp_path: Path) -> None:
    ds = MockDataset(tmp_path)
    inputs = _two_runs(ds, [_S1, _S2], [_S3])

    plain, plain_scope = build_manifest(_dataset(ds), inputs, stack=True)
    declared, declared_scope = build_manifest(
        _dataset(ds), inputs, stack=True, join=InputJoin()
    )

    assert declared == plain
    assert declared_scope.entries == plain_scope.entries
    assert all(entry.missing_inputs == () for entry in declared.values())


# --- a declared step in the iteration ----------------------------------------------


def _one_run_short(ds: MockDataset) -> Inputs:
    """Tracks of ``s1`` and ``s2`` beside a run that holds ``s1`` alone."""
    add_track_sequences(ds, _S1, _S2, n_rows=10)
    later = _setup_feature(ds, "later", [_S1], run_id="v1-aaa")
    return Inputs(("tracks", Result(feature="later", run_id=later)))


def test_an_entry_a_later_input_lacks_goes_to_on_rows_missing_under_a_declaration(
    tmp_path: Path,
) -> None:
    ds = MockDataset(tmp_path)
    manifest, _ = build_manifest(_dataset(ds), _one_run_short(ds), join=InputJoin())
    lost: list[tuple[str, EntryRowsMissing]] = []

    loaded = list(
        iter_manifest(
            manifest,
            join=InputJoin(),
            on_rows_missing=lambda key, exc: lost.append((key, exc)),
        )
    )

    assert [key for key, _ in loaded] == ["g1__s1"]
    assert [key for key, _ in lost] == ["g1__s2"]
    assert isinstance(lost[0][1], JoinedInputMissing)
    assert "input 1 holds no output for this entry" in str(lost[0][1])


def _entry_of(directory: Path, *tables: pd.DataFrame) -> Manifest:
    """A manifest of one entry whose inputs are *tables*, in order."""
    directory.mkdir(exist_ok=True)
    paths: list[Path] = []
    for position, table in enumerate(tables):
        path = directory / f"{position}.parquet"
        table.to_parquet(path)
        paths.append(path)
    return {"g__s": ManifestEntry(file_specs=stored_specs(*paths), entry_key="g__s")}


def _frames_table(frames: range, payload: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "frame": list(frames),
            "id": 0,
            payload: [float(frame) for frame in frames],
        }
    )


def test_the_rows_a_declared_merge_drops_go_to_on_unmatched_with_the_entry(
    tmp_path: Path,
) -> None:
    manifest = _entry_of(
        tmp_path, _frames_table(range(1, 4), "speed"), _frames_table(range(3), "turn")
    )
    reported: list[tuple[str, tuple[UnmatchedRows, ...]]] = []

    loaded = list(
        iter_manifest(
            manifest,
            join=InputJoin(extra="drop"),
            on_unmatched=lambda key, records: reported.append((key, records)),
        )
    )

    ((_, table),) = loaded
    assert len(table) == 3
    ((key, records),) = reported
    assert key == "g__s"
    assert [
        (one.position, one.merged_unmatched, one.incoming_unmatched) for one in records
    ] == [(1, 1, 1)]


def test_a_load_that_drops_nothing_does_not_call_on_unmatched(tmp_path: Path) -> None:
    manifest = _entry_of(
        tmp_path, _frames_table(range(3), "speed"), _frames_table(range(3), "turn")
    )
    reported: list[str] = []

    loaded = list(
        iter_manifest(
            manifest,
            join=InputJoin(extra="drop"),
            on_unmatched=lambda key, _records: reported.append(key),
        )
    )

    assert len(loaded) == 1
    assert reported == []


def test_a_load_of_no_rows_still_reports_the_rows_it_dropped(tmp_path: Path) -> None:
    manifest = _entry_of(
        tmp_path, _frames_table(range(0), "speed"), _frames_table(range(5), "turn")
    )
    reported: list[tuple[str, tuple[UnmatchedRows, ...]]] = []

    loaded = list(
        iter_manifest(
            manifest,
            join=InputJoin(extra="drop"),
            on_unmatched=lambda key, records: reported.append((key, records)),
        )
    )

    assert loaded == []
    ((_, records),) = reported
    assert [one.incoming_unmatched for one in records] == [5]


def test_a_load_that_raises_does_not_call_on_unmatched(tmp_path: Path) -> None:
    """The first later input dropped a row before the second refused the entry."""
    manifest = _entry_of(
        tmp_path,
        _frames_table(range(2), "speed"),
        _frames_table(range(3), "turn"),
        _frames_table(range(1), "share"),
    )
    reported: list[str] = []
    lost: list[EntryRowsMissing] = []

    loaded = list(
        iter_manifest(
            manifest,
            join=InputJoin(missing="refuse", extra="drop"),
            on_rows_missing=lambda _key, exc: lost.append(exc),
            on_unmatched=lambda key, _records: reported.append(key),
        )
    )

    assert loaded == []
    assert [type(exc) for exc in lost] == [JoinRefused]
    assert reported == []


def test_the_undeclared_merge_reports_the_rows_it_drops_to_on_unmatched(
    tmp_path: Path,
) -> None:
    manifest = _entry_of(
        tmp_path, _frames_table(range(3), "speed"), _frames_table(range(5), "turn")
    )
    reported: list[tuple[UnmatchedRows, ...]] = []

    _ = list(
        iter_manifest(manifest, on_unmatched=lambda _key, rows: reported.append(rows))
    )

    ((record,),) = reported
    assert record.incoming_unmatched == 2


def _neighbor_manifest(directory: Path) -> Manifest:
    """An entry over frames 10 to 12 and a previous neighbor over frames 0 to 4.

    The later input of the neighbor covers frames 0 and 1 only, so a merge that
    keeps the rows of input 0 reads three frames before the entry and an inner
    join reads two.
    """
    entry = _entry_of(
        directory / "entry",
        _frames_table(range(10, 13), "speed"),
        _frames_table(range(10, 13), "turn"),
    )["g__s"]
    previous = _entry_of(
        directory / "previous",
        _frames_table(range(5), "speed"),
        _frames_table(range(2), "turn"),
    )["g__s"]
    entry.prev_file_specs = previous.file_specs
    entry.prev_entry_key = "g__p"
    return {"g__s": entry}


def test_a_neighbor_is_merged_as_the_declaration_says(tmp_path: Path) -> None:
    manifest = _neighbor_manifest(tmp_path)

    ((_, declared, _),) = iter_manifest(manifest, overlap_frames=3, join=InputJoin())
    ((_, undeclared, _),) = iter_manifest(manifest, overlap_frames=3)

    assert sorted(declared["frame"])[:3] == [2, 3, 4]
    assert declared.loc[declared["frame"] < 10, "turn"].isna().sum() == 3
    assert sorted(undeclared["frame"])[:2] == [0, 1]
    assert undeclared["frame"].lt(10).sum() == 2


def test_the_resolved_scope_holds_each_entrys_tracks_camera(tmp_path: Path) -> None:
    """One cell per entry that every input holds, a blank cell kept as blank."""
    ds = make_dataset(tmp_path / "dataset")
    for sequence, camera in (("seq_a", "right"), ("seq_b", ""), ("seq_c", "left")):
        add_tracks_table(
            ds,
            "trex.0.1-0123456789",
            track_table("", sequence),
            std_format="mosaic_v1",
            camera=camera,
        )
    run_id = _setup_feature(ds, "nn", [("", "seq_a"), ("", "seq_b")])

    _, scope = build_manifest(
        ds, Inputs(("tracks", Result(feature="nn", run_id=run_id)))
    )

    assert scope.tracks_cameras == {("", "seq_a"): "right", ("", "seq_b"): ""}
