"""The typed index of the standardized tracks under ``tracks/``.

Covers three things the hand-written writer it replaces had no coverage for at
all: that the schema on disk matches the row class, that an older on-disk shape
is adopted without losing a row, and that an absent index reads as an empty one
rather than raising.

The module name was freed by the ``tracks_index`` -> ``tracks_raw_index`` rename;
this file tests the ``tracks/`` index, ``test_tracks_raw_index`` the
``tracks_raw/`` one.
"""

from __future__ import annotations

import dataclasses
import inspect
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.entry import EntryKeyCollisionError, entry_token, make_entry_key
from mosaic.core.helpers import text_cell
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.converted_table import ConvertedOnRead
from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.index_csv import IndexCSV, index_records
from mosaic.core.scope import Scope
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    ensure_track_converters_registered,
)
from mosaic.entry_points import InstalledOrigin
from mosaic.core.pipeline.parquet_reader import (
    FooterColumn,
    ParquetUnreadable,
    read_footer,
    values_digest,
)
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS
from mosaic.core.pipeline.source_cells import (
    SourceCompanion,
    TrackStorage,
    converter_params_cell,
    read_converter_params,
    read_source_companions,
    read_storage,
    read_table_columns,
    source_companions_cell,
    storage_cell,
    table_columns_cell,
)
from mosaic.core.pipeline.stored_table import StoredTable
from mosaic.core.pipeline.table_reference import TableReference
from mosaic.core.pipeline.tracks_index import (
    AmbiguousTracksVariant,
    DROPPED_LEGACY_COLUMNS,
    backfill_frame_extents,
    backfill_media_frames,
    conversion_is_done,
    row_tables,
    rows_with_tables,
    storage_to_write,
    frame_axis_mismatches,
    frame_axis_verdict,
    frame_extent,
    frame_tail_shortfalls,
    read_ids_per_frame,
    read_pair_frames,
    records_no_ids,
    read_frame_extent,
    read_frame_extents,
    read_carries_tracklets,
    read_first_frame,
    read_media_frames,
    TRACKS_INDEX_COLUMNS,
    TRACKS_INDEX_PATH_COLUMNS,
    TRACKS_ROWS_PATH_COLUMNS,
    TailAllowance,
    TracksRowDraft,
    adopt_legacy_columns,
    index_tracks_variant,
    is_source_row,
    measure_table,
    TracksIndexRow,
    consumed_roots_for,
    encode_source_roots,
    rows_without_tracklets,
    tracklets_by_entry,
    legacy_view,
    located_tracks_table,
    read_tracks_index,
    row_in_scope,
    rows_in_scope,
    select_variant_rows,
    variant_candidate_rows,
    tracks_index,
    tracks_index_path,
    tracks_compositions,
    tracks_rows,
    tracks_variant_location,
    write_tracks_row,
    write_tracks_rows,
)
from tests.helpers import REPO_ROOT
from tests.helpers import (
    CONVERTED_ENTRIES,
    add_track_sequences,
    add_tracks_variant,
    as_source_rows,
    refuse_raw_files,
    converted_sleap_entries,
    converted_source,
    copy_of,
    make_dataset,
    portable_columns,
    track_table,
)

# The exact header the hand-written writer emitted, in its order. Pinned as a
# literal rather than imported, because the point of the adoption tests is that
# a file written by code that no longer exists still reads.
LEGACY_COLUMNS = [
    "group",
    "sequence",
    "group_safe",
    "sequence_safe",
    "collection",
    "collection_safe",
    "abs_path",
    "std_format",
    "source_abs_path",
    "source_md5",
    "n_rows",
]


def _dataset(base: Path, roots: dict[str, str] | None = None) -> Dataset:
    base.mkdir(parents=True, exist_ok=True)
    ds = Dataset(
        manifest_path=base / "dataset.yaml",
        roots=roots
        or {"tracks": str(base / "tracks"), "tracks_raw": str(base / "tracks_raw")},
    )
    ds.ensure_roots()
    # Seed the manifest so base_dir resolves to its parent -- the same thing
    # relative_to_root measures against.
    ds.save()
    return ds


def _track_parquet(ds: Dataset, sequence: str, n_rows: int = 40) -> Path:
    """Write a real parquet under tracks/ and return it."""
    root = ds.get_root("tracks")
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{sequence}.parquet"
    track_table("", sequence, n_rows=n_rows).to_parquet(path)
    return path


def _write_legacy_index(ds: Dataset, rows: list[dict[str, object]]) -> Path:
    """Write an index in the pre-Stage-2 eleven-column shape."""
    path = tracks_index_path(ds)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=LEGACY_COLUMNS).to_csv(path, index=False)
    return path


def _write_two_variant_rows(ds: Dataset, sequence: str, *variants: str) -> Path:
    """One entry under several variants: real tables, and rows naming them.

    The rows are written past the typed writer and positionally, so adding a
    column to ``TRACKS_INDEX_COLUMNS`` breaks this loudly rather than shifting
    every cell one place along.
    """
    for variant in variants:
        table = ds.get_root("tracks") / variant / f"{sequence}.parquet"
        table.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"frame": range(40), "id": [0] * 40}).to_parquet(table)

    path = tracks_index_path(ds)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ",".join(TRACKS_INDEX_COLUMNS)
    rows = "\n".join(
        f"tracks/{variant}/{sequence}.parquet,{variant},,,,"
        f"{sequence},convert-x,trex_v1,,,,,,,40"
        for variant in variants
    )
    path.write_text(f"{header}\n{rows}\n")
    return path


# --- the schema ------------------------------------------------------------


def test_row_field_order_is_the_csv_column_order(tmp_path: Path) -> None:
    """The contract every other assertion here rests on."""
    ds = _dataset(tmp_path)
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="s",
        out_path=_track_parquet(ds, "s"),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )
    header = tracks_index_path(ds).read_text().splitlines()[0]
    assert header.split(",") == TRACKS_INDEX_COLUMNS
    assert TRACKS_INDEX_COLUMNS == [f.name for f in dataclasses.fields(TracksIndexRow)]
    assert TRACKS_INDEX_COLUMNS[:4] == [
        "abs_path",
        "run_id",
        "started_at",
        "finished_at",
    ]


def test_the_registered_path_column_is_the_one_holding_a_path(tmp_path: Path) -> None:
    """A new path column must join this tuple or stop being portable."""
    assert TRACKS_INDEX_PATH_COLUMNS == ("source_abs_path", "appearance_abs_path")
    assert all(column in TRACKS_INDEX_COLUMNS for column in TRACKS_INDEX_PATH_COLUMNS)


def test_the_appearance_cell_precedes_the_tracklets_cell() -> None:
    """The cell joined the end of the header, and an older index lacks only a tail."""
    assert TRACKS_INDEX_COLUMNS[-11:-9] == ["appearance_abs_path", "carries_tracklets"]
    fields = {f.name: f for f in dataclasses.fields(TracksIndexRow)}
    assert fields["appearance_abs_path"].default == ""


def test_a_written_appearance_path_is_stored_root_relative(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    appearance = ds.get_root("tracks") / "appearance" / "s.parquet"
    appearance.parent.mkdir(parents=True)
    _ = appearance.write_bytes(b"x")
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="s",
        out_path=_track_parquet(ds, "s"),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        appearance_path=appearance,
        carries_tracklets=None,
        camera="",
    )
    cell = str(read_tracks_index(ds).iloc[0]["appearance_abs_path"])
    assert cell == ds.relative_to_root(appearance)
    assert not Path(cell).is_absolute()
    assert ds.resolve_path(cell) == appearance


def test_a_row_without_an_appearance_table_has_a_blank_cell(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="s",
        out_path=_track_parquet(ds, "s"),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )
    assert str(read_tracks_index(ds).iloc[0]["appearance_abs_path"]) == ""


def test_an_index_without_the_appearance_column_reads_and_writes_blank(
    tmp_path: Path,
) -> None:
    """An index written before the column adopts it on read and on write."""
    ds = _dataset(tmp_path)
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="old",
        out_path=_track_parquet(ds, "old"),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )
    path = tracks_index_path(ds)
    older = pd.read_csv(path, dtype=str, keep_default_na=False)
    older = older.drop(columns=["appearance_abs_path"])
    older.to_csv(path, index=False)
    assert "appearance_abs_path" not in path.read_text().splitlines()[0]

    assert str(read_tracks_index(ds).iloc[0]["appearance_abs_path"]) == ""

    appearance = ds.get_root("tracks") / "appearance" / "new.parquet"
    appearance.parent.mkdir(parents=True)
    _ = appearance.write_bytes(b"x")
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="new",
        out_path=_track_parquet(ds, "new"),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        appearance_path=appearance,
        carries_tracklets=None,
        camera="",
    )
    assert path.read_text().splitlines()[0].split(",") == TRACKS_INDEX_COLUMNS
    frame = read_tracks_index(ds).set_index("sequence")
    assert str(frame.loc["old", "appearance_abs_path"]) == ""
    assert str(frame.loc["new", "appearance_abs_path"]) == ds.relative_to_root(
        appearance
    )


def test_reindex_registers_no_appearance_table_and_keeps_the_cell(
    tmp_path: Path,
) -> None:
    """Reindex adds and drops no row for ``appearance/``, a directory of no table."""
    ds = _dataset(tmp_path)
    add_tracks_variant(ds, "convert-x.0.1-aaaaaaaaaa", "a", "b", appearance_dim=4)
    before = read_tracks_index(ds)

    assert ds.reindex(dry_run=False) == {}

    pd.testing.assert_frame_equal(read_tracks_index(ds), before)
    assert all("/appearance/" in str(cell) for cell in before["appearance_abs_path"])


def test_a_row_count_stays_an_integer_on_disk(tmp_path: Path) -> None:
    """``40`` not ``40.0`` -- the int column widened by a concat is the classic.

    Asserted on the ``n_rows`` cell rather than on the file text. Searching the
    whole file for ``"40.0"`` also searches ``started_at``, which is an ISO
    timestamp: a row written at forty-point-zero-something seconds past the
    minute matched it, so the test failed roughly one run in six hundred for a
    reason that had nothing to do with dtypes.
    """
    ds = _dataset(tmp_path)
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="s",
        out_path=_track_parquet(ds, "s"),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )
    header, row = tracks_index_path(ds).read_text().splitlines()[:2]
    cells = dict(zip(header.split(","), row.split(","), strict=True))
    assert cells["n_rows"] == "40"


def _posed_track_parquet(ds: Dataset, sequence: str, n_keypoints: int = 7) -> Path:
    """A real parquet under tracks/ carrying *n_keypoints* keypoint pairs."""
    root = ds.get_root("tracks")
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{sequence}.parquet"
    frame = pd.DataFrame({"frame": range(40), "id": [0] * 40})
    for k in range(n_keypoints):
        frame[f"poseX{k}"] = 1.0
        frame[f"poseY{k}"] = 2.0
    frame.to_parquet(path)
    return path


def test_the_keypoint_count_is_measured_from_the_written_table(
    tmp_path: Path,
) -> None:
    """Measured, not passed in.

    Every caller holds the frame and could have passed a count, but six of them
    would each have to remember to, and one that forgot would record "no
    keypoints" about a table full of them -- a claim, not an absence.
    """
    ds = _dataset(tmp_path)
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="posed",
        out_path=_posed_track_parquet(ds, "posed"),
        producer="convert-x",
        std_format="mosaic_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )
    row = read_tracks_index(ds).iloc[0]
    assert str(row["n_keypoints"]) == "7"


def test_a_centroid_only_table_records_no_keypoints(tmp_path: Path) -> None:
    """Zero is the honest answer, and now a legal one."""
    ds = _dataset(tmp_path)
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="s",
        out_path=_track_parquet(ds, "s"),
        producer="convert-x",
        std_format="mosaic_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )
    row = read_tracks_index(ds).iloc[0]
    assert str(row["n_keypoints"]) == "0"


def test_a_keypoint_count_stays_an_integer_on_disk(tmp_path: Path) -> None:
    """``7`` not ``7.0`` -- the same concat widening ``n_rows`` guards against."""
    ds = _dataset(tmp_path)
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="posed",
        out_path=_posed_track_parquet(ds, "posed"),
        producer="convert-x",
        std_format="mosaic_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )
    header, row = tracks_index_path(ds).read_text().splitlines()[:2]
    cells = dict(zip(header.split(","), row.split(","), strict=True))
    assert cells["n_keypoints"] == "7"


def test_a_legacy_row_reads_as_unknown_not_as_no_keypoints(tmp_path: Path) -> None:
    """The distinction a reader has to respect.

    A row written before this column existed projects to ``""``. Reading that as
    zero would say "this entry has no keypoints" of a table that may be full of
    them -- and something branching on it would then skip every pose feature on
    every dataset converted before today.
    """
    ds = _dataset(tmp_path)
    _write_legacy_index(
        ds,
        [
            {
                "abs_path": "tracks/legacy.parquet",
                "group": "",
                "sequence": "legacy",
                "n_rows": 40,
            }
        ],
    )
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="posed",
        out_path=_posed_track_parquet(ds, "posed"),
        producer="convert-x",
        std_format="mosaic_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )
    df = read_tracks_index(ds)
    legacy = df[df["sequence"] == "legacy"].iloc[0]
    fresh = df[df["sequence"] == "posed"].iloc[0]
    assert str(legacy["n_keypoints"]) == ""
    assert str(fresh["n_keypoints"]) == "7"


# --- writing ---------------------------------------------------------------


def test_paths_are_stored_root_relative(tmp_path: Path) -> None:
    """Both path columns, or the index does not survive a move."""
    ds = _dataset(tmp_path)
    source = ds.get_root("tracks_raw") / "raw.npy"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"x")

    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="s",
        out_path=_track_parquet(ds, "s"),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        source=source,
        carries_tracklets=None,
        camera="",
    )
    row = read_tracks_index(ds).iloc[0]
    assert not Path(str(row["abs_path"])).is_absolute()
    assert str(row["source_abs_path"]) == "tracks_raw/raw.npy"
    assert ds.resolve_path(str(row["source_abs_path"])).exists()


def test_an_absent_source_stays_empty_not_a_dot(tmp_path: Path) -> None:
    """Why source_abs_path is a str: ``Path("")`` renders as ``"."``."""
    ds = _dataset(tmp_path)
    write_tracks_row(
        ds,
        run_id="infer-points.0.1-aaaaaaaaaa",
        group="",
        sequence="s",
        out_path=_track_parquet(ds, "s"),
        producer="infer-points",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )
    assert str(read_tracks_index(ds).iloc[0]["source_abs_path"]) == ""


def test_a_numpy_scalar_identity_is_stringified(tmp_path: Path) -> None:
    """One caller reads group/sequence off a pandas Series.

    Left as an ``np.int64`` the cell would be an integer column, and the dedup
    that holds this index to one row per entry compares against a ``str``.
    """
    ds = _dataset(tmp_path)
    series = pd.DataFrame({"group": [""], "sequence": [1]}).iloc[0]
    for _ in range(3):
        write_tracks_row(
            ds,
            run_id="convert-x.0.1-aaaaaaaaaa",
            group=series["group"],
            sequence=series["sequence"],
            out_path=_track_parquet(ds, "1"),
            producer="convert-x",
            std_format="trex_v1",
            n_rows=40,
            carries_tracklets=None,
            camera="",
        )
    df = read_tracks_index(ds)
    assert len(df) == 1
    assert str(df.iloc[0]["sequence"]) == "1"


def test_all_three_producers_keep_their_row_for_one_entry(tmp_path: Path) -> None:
    """The inversion of the M1 invariant, and the point of the stage.

    Three recipes for one sequence used to leave one row, the last writer's --
    which was right while they all overwrote one flat parquet, and is a lost
    record now that each writes into its own directory.
    """
    ds = _dataset(tmp_path)
    producers = [
        ("convert-trex_npz.0.1-aaaaaaaaaa", "convert-trex_npz"),
        ("trex.0.1-bbbbbbbbbb", "trex"),
        ("infer-points.0.1-cccccccccc", "infer-points"),
    ]
    for run_id, producer in producers:
        write_tracks_row(
            ds,
            run_id=run_id,
            group="",
            sequence="s",
            out_path=_track_parquet(ds, "s"),
            producer=producer,
            std_format="trex_v1",
            n_rows=40,
            carries_tracklets=None,
            camera="",
        )
    df = read_tracks_index(ds)
    assert len(df) == 3
    assert list(df["run_id"]) == [run_id for run_id, _ in producers]

    # Re-writing one of them still replaces its own row rather than adding a
    # fourth: the dedup key is the triple, not the run_id alone.
    write_tracks_row(
        ds,
        run_id="trex.0.1-bbbbbbbbbb",
        group="",
        sequence="s",
        out_path=_track_parquet(ds, "s"),
        producer="trex",
        std_format="trex_v1",
        n_rows=99,
        carries_tracklets=None,
        camera="",
    )
    df = read_tracks_index(ds)
    assert len(df) == 3
    assert set(df["run_id"]) == {run_id for run_id, _ in producers}


def test_the_write_is_atomic_and_leaves_no_orphan(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="s",
        out_path=_track_parquet(ds, "s"),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )
    names = sorted(p.name for p in ds.get_root("tracks").iterdir())
    # index.csv.lock is index_lock's sidecar: one zero-byte file per index,
    # created on the first locked write and never removed. What must *not* be
    # here is a ".<stem>-*.tmp" orphan from a torn atomic_write.
    assert names == ["index.csv", "index.csv.lock", "s.parquet"]


# --- consumed_source_roots -------------------------------------------------


def test_source_roots_encode_sorted_and_deduplicated() -> None:
    assert encode_source_roots(["tracks_raw", "media", "tracks_raw"]) == (
        "media,tracks_raw"
    )
    assert encode_source_roots([]) == ""
    assert encode_source_roots(["", "media"]) == "media"


def test_consumed_roots_prefers_the_deepest_containing_root(tmp_path: Path) -> None:
    """Roots nest -- trex lives under tracks_raw -- so shortest-match lies."""
    ds = _dataset(
        tmp_path,
        roots={
            "tracks_raw": str(tmp_path / "tracks_raw"),
            "trex": str(tmp_path / "tracks_raw" / "trex"),
        },
    )
    npz = ds.get_root("trex") / "seq" / "data.npz"
    npz.parent.mkdir(parents=True, exist_ok=True)
    npz.write_bytes(b"x")

    assert consumed_roots_for(ds, [npz]) == ("trex",)


def test_a_path_under_no_declared_root_contributes_nothing(tmp_path: Path) -> None:
    """Honest omission over a guess -- the M3 rule."""
    ds = _dataset(tmp_path)
    outside = tmp_path.parent / "elsewhere.npy"
    outside.write_bytes(b"x")
    assert consumed_roots_for(ds, [outside]) == ()


# --- adoption --------------------------------------------------------------


def test_adoption_widens_a_legacy_index_without_losing_a_row(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = _track_parquet(ds, "legacy")
    _write_legacy_index(
        ds,
        [
            {
                "group": "",
                "sequence": "legacy",
                "group_safe": "",
                "sequence_safe": "legacy",
                "collection": "",
                "collection_safe": "",
                "abs_path": "tracks/legacy.parquet",
                "std_format": "trex_v1",
                "source_abs_path": "tracks_raw/legacy.npy",
                "source_md5": "",
                "n_rows": 40,
            }
        ],
    )

    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="fresh",
        out_path=_track_parquet(ds, "fresh"),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )

    header = tracks_index_path(ds).read_text().splitlines()[0]
    assert header.split(",") == TRACKS_INDEX_COLUMNS
    df = read_tracks_index(ds)
    assert sorted(str(v) for v in df["sequence"]) == ["fresh", "legacy"]
    legacy = df[df["sequence"] == "legacy"].iloc[0]
    # Honestly empty: this row predates run identity, and its source pointer
    # and row count survive the widening.
    assert str(legacy["run_id"]) == ""
    assert str(legacy["producer"]) == ""
    assert str(legacy["source_abs_path"]) == "tracks_raw/legacy.npy"
    assert str(legacy["n_rows"]) == "40"


def test_adoption_drops_the_four_dead_legacy_columns(tmp_path: Path) -> None:
    """group_safe/sequence_safe are derivable; collection* had no reader."""
    ds = _dataset(tmp_path)
    _write_legacy_index(
        ds,
        [
            {
                "group": "g",
                "sequence": "s",
                "group_safe": "g",
                "sequence_safe": "s",
                "collection": "hint",
                "collection_safe": "hint",
                "abs_path": "tracks/g__s.parquet",
                "std_format": "trex_v1",
                "source_abs_path": "",
                "source_md5": "",
                "n_rows": 40,
            }
        ],
    )
    df = read_tracks_index(ds)
    assert DROPPED_LEGACY_COLUMNS == (
        "group_safe",
        "sequence_safe",
        "collection",
        "collection_safe",
    )
    for dropped in DROPPED_LEGACY_COLUMNS:
        assert dropped not in df.columns
        assert dropped in LEGACY_COLUMNS


def test_adoption_is_idempotent(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    for sequence in ("a", "b"):
        write_tracks_row(
            ds,
            run_id="convert-x.0.1-aaaaaaaaaa",
            group="",
            sequence=sequence,
            out_path=_track_parquet(ds, sequence),
            producer="convert-x",
            std_format="trex_v1",
            n_rows=40,
            carries_tracklets=None,
            camera="",
        )
    first = tracks_index_path(ds).read_text()
    adopted = adopt_legacy_columns(adopt_legacy_columns(read_tracks_index(ds)))
    assert list(adopted.columns) == TRACKS_INDEX_COLUMNS
    assert len(adopted) == 2
    assert first.splitlines()[0].split(",") == TRACKS_INDEX_COLUMNS


def test_adoption_keeps_preexisting_duplicate_entries(tmp_path: Path) -> None:
    """Adoption no longer collapses; choosing is the reader's job now.

    An index written before string columns were read as strings can already hold
    two rows for one entry. Adoption used to drop one keep-last -- but it is
    ``IndexCSV``'s ``adopt`` hook, so it runs on the way *in* as well, and would
    now discard a legitimate second variant at append time. Both rows survive
    here, and :func:`select_variant_rows` decides which one an entry means.
    """
    ds = _dataset(tmp_path)
    _write_legacy_index(
        ds,
        [
            {"group": "", "sequence": "s", "abs_path": "tracks/a.parquet", "n_rows": 1},
            {"group": "", "sequence": "s", "abs_path": "tracks/b.parquet", "n_rows": 2},
        ],
    )
    df = read_tracks_index(ds)
    assert len(df) == 2

    # Both are unlabelled, so neither supersedes the other and there is no
    # ambiguity to refuse: last wins, exactly as adoption used to do.
    selected = select_variant_rows(df)
    assert len(selected) == 1
    assert str(selected.iloc[0]["abs_path"]) == "tracks/b.parquet"


def test_adoption_coerces_nan_already_on_disk(tmp_path: Path) -> None:
    """NaN is not hypothetical: the old writer concatenated it into widened columns."""
    ds = _dataset(tmp_path)
    path = tracks_index_path(ds)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("group,sequence,abs_path,std_format\n,s,tracks/s.parquet,\n")
    df = read_tracks_index(ds)
    assert str(df.iloc[0]["std_format"]) == ""
    assert str(df.iloc[0]["producer"]) == ""


# --- reading ---------------------------------------------------------------


def test_an_absent_index_reads_as_an_empty_one_with_the_full_schema(
    tmp_path: Path,
) -> None:
    """Absence and emptiness are one dataset state and must answer alike.

    The column set matters: callers filter on group/sequence immediately, and a
    column-less empty frame turns "no tracks yet" into KeyError.
    """
    ds = _dataset(tmp_path)
    df = read_tracks_index(ds)
    assert len(df) == 0
    assert list(df.columns) == TRACKS_INDEX_COLUMNS
    assert df[df["group"] == "g"].empty


def test_a_header_only_index_reads_the_same_as_an_absent_one(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    tracks_index(tracks_index_path(ds)).ensure()
    df = read_tracks_index(ds)
    assert len(df) == 0
    assert list(df.columns) == TRACKS_INDEX_COLUMNS


def test_reading_never_writes(tmp_path: Path) -> None:
    """Adoption is on write. A read-only mount must still list its sequences."""
    ds = _dataset(tmp_path)
    path = _write_legacy_index(
        ds, [{"group": "", "sequence": "s", "abs_path": "tracks/s.parquet"}]
    )
    before = path.read_bytes()
    _ = read_tracks_index(ds)
    _ = read_tracks_index(ds)
    assert path.read_bytes() == before


def test_the_run_id_selector_filters_and_reports_an_unknown_run(
    tmp_path: Path,
) -> None:
    """The surface Stage 3.3 drives; nothing passes a non-None value in M1."""
    ds = _dataset(tmp_path)
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="s",
        out_path=_track_parquet(ds, "s"),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )
    idx = tracks_index(tracks_index_path(ds))
    assert len(idx.read(run_id="convert-x.0.1-aaaaaaaaaa")) == 1
    with pytest.raises(FileNotFoundError):
        _ = idx.read(run_id="convert-x.0.1-zzzzzzzzzz")


# --- select_variant_rows ---------------------------------------------------


def _rows(*specs: tuple[str, str, str]) -> pd.DataFrame:
    """A minimal tracks frame from ``(run_id, group, sequence)`` triples."""
    frame = pd.DataFrame(
        {column: pd.Series(dtype="object") for column in TRACKS_INDEX_COLUMNS}
    )
    built = [
        {
            **{column: "" for column in TRACKS_INDEX_COLUMNS},
            "run_id": run_id,
            "group": group,
            "sequence": sequence,
            "abs_path": f"tracks/{run_id or 'flat'}/{sequence}.parquet",
        }
        for run_id, group, sequence in specs
    ]
    return pd.concat([frame, pd.DataFrame(built)], ignore_index=True)


def test_an_unlabelled_row_is_left_alone_when_it_is_all_there_is() -> None:
    """Every pre-Stage-3 dataset is entirely unlabelled; nothing may change."""
    rows = select_variant_rows(_rows(("", "", "a"), ("", "", "b")))
    assert list(rows["sequence"]) == ["a", "b"]
    assert list(rows["run_id"]) == ["", ""]


def test_a_labelled_row_supersedes_an_unlabelled_one_for_the_same_entry() -> None:
    """The state one ordinary re-conversion of an existing dataset produces.

    An empty ``run_id`` means "predates the scheme", not "a recipe called
    nothing", so it is an ancestor rather than a competitor. Were it treated as a
    peer, the ambiguity below would fire on every dataset in existence the first
    time someone re-ran their conversion cell.
    """
    rows = select_variant_rows(_rows(("", "", "a"), ("convert-x.0.1-aa", "", "a")))
    assert list(rows["run_id"]) == ["convert-x.0.1-aa"]


def test_two_real_variants_of_one_entry_refuse_to_choose() -> None:
    """Two recipes for one table has no defensible default."""
    rows = _rows(("convert-x.0.1-aa", "", "a"), ("trex.0.1-bb", "", "a"))
    with pytest.raises(ValueError) as excinfo:
        _ = select_variant_rows(rows)
    message = str(excinfo.value)
    assert "convert-x.0.1-aa" in message
    assert "trex.0.1-bb" in message
    assert "sequence='a'" in message
    assert "tracks_run_id" in message, "the error must name the way out"


def test_the_ambiguity_message_never_offers_an_unlabelled_candidate() -> None:
    """An empty run_id is not something a caller could pass to disambiguate.

    A non-empty group here so that the only ``''`` the message could contain is
    a candidate rather than an empty group name.
    """
    rows = _rows(
        ("", "g", "a"), ("convert-x.0.1-aa", "g", "a"), ("trex.0.1-bb", "g", "a")
    )
    with pytest.raises(ValueError) as excinfo:
        _ = select_variant_rows(rows)
    message = str(excinfo.value)
    assert "2 variants" in message
    assert "''" not in message


def test_different_entries_may_carry_different_variants() -> None:
    """A mixed dataset -- some converted, some tracked -- stays resolvable."""
    rows = select_variant_rows(
        _rows(("convert-x.0.1-aa", "", "a"), ("trex.0.1-bb", "", "b"))
    )
    assert list(rows["sequence"]) == ["a", "b"]


def test_selecting_a_variant_by_name_takes_exactly_it() -> None:
    rows = select_variant_rows(
        _rows(("convert-x.0.1-aa", "", "a"), ("trex.0.1-bb", "", "a")),
        "trex.0.1-bb",
    )
    assert list(rows["run_id"]) == ["trex.0.1-bb"]


def test_the_unlabelled_tables_stay_addressable_by_name() -> None:
    """``run_id=""`` names the pre-Stage-3 flat layout, which is the way back."""
    rows = select_variant_rows(_rows(("", "", "a"), ("convert-x.0.1-aa", "", "a")), "")
    assert len(rows) == 1
    assert str(rows.iloc[0]["abs_path"]) == "tracks/flat/a.parquet"


def test_an_empty_frame_selects_to_an_empty_frame() -> None:
    """A cold dataset must not raise on the way to reporting it has no tracks."""
    assert select_variant_rows(_rows()).empty


def test_the_refusal_carries_the_entry_and_its_candidates() -> None:
    """A caller branches on these and never on the wording."""
    rows = _rows(("trex.0.1-bb", "g", "a"), ("convert-x.0.1-aa", "g", "a"))
    with pytest.raises(AmbiguousTracksVariant) as excinfo:
        _ = select_variant_rows(rows)
    assert excinfo.value.entry == ("g", "a")
    assert excinfo.value.variants == ("convert-x.0.1-aa", "trex.0.1-bb")


def test_the_candidates_of_an_ambiguous_entry_are_each_of_its_recipes() -> None:
    rows = variant_candidate_rows(
        _rows(("convert-x.0.1-aa", "", "a"), ("trex.0.1-bb", "", "a"))
    )
    assert list(rows["run_id"]) == ["convert-x.0.1-aa", "trex.0.1-bb"]


def test_a_candidate_is_chosen_as_a_selected_row_is() -> None:
    """Labelled over unlabelled, and the last row of one recipe, in index order."""
    specs = (
        ("", "", "a"),
        ("convert-x.0.1-aa", "", "a"),
        ("trex.0.1-bb", "", "a"),
        ("convert-x.0.1-aa", "", "a"),
        ("", "", "b"),
    )
    rows = variant_candidate_rows(_rows(*specs))
    assert [str(value) for value in rows["run_id"]] == [
        "trex.0.1-bb",
        "convert-x.0.1-aa",
        "",
    ]


def test_naming_a_variant_is_never_ambiguous() -> None:
    """A repeated row of the named recipe is not a second recipe to choose from."""
    rows = select_variant_rows(
        _rows(("trex.0.1-bb", "", "a"), ("trex.0.1-bb", "", "a")), "trex.0.1-bb"
    )
    assert list(rows["run_id"]) == ["trex.0.1-bb", "trex.0.1-bb"]


def test_a_named_variant_is_the_only_candidate() -> None:
    rows = variant_candidate_rows(
        _rows(("convert-x.0.1-aa", "", "a"), ("trex.0.1-bb", "", "a")), "trex.0.1-bb"
    )
    assert list(rows["run_id"]) == ["trex.0.1-bb"]


# --- row_in_scope ------------------------------------------------------------


def test_no_entry_list_covers_every_row() -> None:
    rows = _rows(("trex.0.1-bb", "", "a"), ("trex.0.1-bb", "g", "b"))
    assert [row_in_scope(row, None) for _, row in rows.iterrows()] == [True, True]


def test_an_empty_entry_list_covers_no_row() -> None:
    rows = _rows(("trex.0.1-bb", "", "a"))
    assert not row_in_scope(rows.iloc[0], [])


def test_an_entry_list_covers_the_rows_it_names() -> None:
    rows = _rows(("trex.0.1-bb", "", "a"), ("trex.0.1-bb", "g", "a"))
    covered = [row_in_scope(row, [("g", "a")]) for _, row in rows.iterrows()]
    assert covered == [False, True]


def test_a_blank_group_cell_is_the_empty_group() -> None:
    row = pd.Series({"group": float("nan"), "sequence": "a"})
    assert row_in_scope(row, [("", "a")])


def test_rows_in_scope_keeps_the_covered_rows_in_order_with_a_fresh_index() -> None:
    rows = _rows(
        ("trex.0.1-bb", "", "a"), ("trex.0.1-bb", "g", "b"), ("trex.0.1-bb", "", "c")
    )
    kept = rows_in_scope(rows, [("", "c"), ("", "a")])
    assert list(kept["sequence"]) == ["a", "c"]
    assert list(kept.index) == [0, 1]


# --- legacy_view -----------------------------------------------------------


def test_legacy_view_rederives_the_safe_names(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    write_tracks_row(
        ds,
        run_id="convert-calms21_npy.0.1-aaaaaaaaaa",
        group="calms21_task1",
        sequence="task1__test__mouse075",
        out_path=_track_parquet(ds, "seq"),
        producer="convert-calms21_npy",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )
    view = legacy_view(read_tracks_index(ds))
    assert str(view.iloc[0]["group_safe"]) == "calms21_task1"
    assert str(view.iloc[0]["sequence_safe"]) == "task1__test__mouse075"


def test_legacy_view_derives_over_a_blank_stored_cell(tmp_path: Path) -> None:
    """The old ``row.get(...) or ...`` fallback did not fire on a blank cell.

    A NaN read from a widened column is truthy, so the fallback returned the NaN
    and the next ``.lower()`` raised AttributeError. Deriving unconditionally is
    the fix, and a migrated index is exactly where blanks come from.
    """
    ds = _dataset(tmp_path)
    _write_legacy_index(
        ds,
        [
            {
                "group": "g",
                "sequence": "s",
                "group_safe": "",
                "sequence_safe": "",
                "abs_path": "tracks/g__s.parquet",
            }
        ],
    )
    view = legacy_view(read_tracks_index(ds))
    assert str(view.iloc[0]["group_safe"]) == "g"
    assert str(view.iloc[0]["sequence_safe"]) == "s"


# --- entry names -----------------------------------------------------------


def test_the_index_writer_refuses_a_path_separator(tmp_path: Path) -> None:
    """The choke point every producer goes through."""
    ds = _dataset(tmp_path)
    with pytest.raises(ValueError, match="forward slash"):
        write_tracks_row(
            ds,
            run_id="convert-x.0.1-aaaaaaaaaa",
            group="",
            sequence="task1/test/m075",
            out_path=_track_parquet(ds, "s"),
            producer="convert-x",
            std_format="trex_v1",
            n_rows=40,
            carries_tracklets=None,
            camera="",
        )


def test_an_absent_group_is_recorded_as_empty(tmp_path: Path) -> None:
    """The writer takes ``object`` because one caller reads off a pandas Series.

    A blank cell arrives there as a float NaN, which ``str()`` spells as the
    word -- and the ``is not None`` guard this used to carry never saw it. The
    table beside this row is named ``s.parquet``, so a row saying ``nan`` would
    be the index contradicting the layout it indexes.
    """
    ds = _dataset(tmp_path)
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group=float("nan"),
        sequence="s",
        out_path=_track_parquet(ds, "s"),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )
    row = read_tracks_index(ds).iloc[0]
    assert str(row["group"]) == ""
    assert str(row["sequence"]) == "s"


def test_an_absent_group_still_finds_its_composition(tmp_path: Path) -> None:
    """Why the spelling matters beyond the filename.

    The row's composition is looked up by the same key the row is written
    under, and ``index_tracks_raw`` records it under ``("", sequence)``. A group
    spelled ``nan`` misses that entry and records nothing -- silently, because
    an unestablished composition is a legitimate state.
    """
    from mosaic.core.pipeline.composition import SourceMember, tracks_raw_composition
    from tests.helpers import record_raw_row

    ds = _dataset(tmp_path)
    comp = tracks_raw_composition([SourceMember(name="s.npz", digest="d", algo="md5")])
    record_raw_row(ds, "tracks_raw", ("", "s"), "s.npz", "d")

    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group=float("nan"),
        sequence="s",
        out_path=_track_parquet(ds, "s"),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        consumed_source_roots=("tracks_raw",),
        carries_tracklets=None,
        camera="",
    )
    row = read_tracks_index(ds).iloc[0]
    assert row["consumed_composition"] == comp.digest != ""


def test_an_index_that_already_holds_a_slash_name_still_reads(tmp_path: Path) -> None:
    """Validation is on write only -- this is what keeps the change additive.

    A dataset converted before the rule existed keeps resolving; nothing
    rewrites it, and nothing refuses to read it.
    """
    ds = _dataset(tmp_path)
    _write_legacy_index(
        ds,
        [
            {
                "group": "",
                "sequence": "task1/test/m075",
                "abs_path": "tracks/task1%2Ftest%2Fm075.parquet",
                "std_format": "trex_v1",
                "n_rows": 40,
            }
        ],
    )
    df = read_tracks_index(ds)
    assert [str(s) for s in df["sequence"]] == ["task1/test/m075"]


# --- the manifest run selector ---------------------------------------------


def _feature_inputs():
    from mosaic.core.pipeline.types import Inputs

    return Inputs(("tracks",))


def test_build_manifest_defaults_to_every_variant(tmp_path: Path) -> None:
    """``None`` is every row, not "the latest run".

    A mixed dataset carries different variants on different entries, so "latest"
    would collapse the universe to whichever recipe was written last.
    """
    from mosaic.core.pipeline.manifest import build_manifest

    ds = _dataset(tmp_path)
    for sequence, variant in [("a", "convert-x.0.1-aaaaaaaaaa"), ("b", "trex.0.1-bb")]:
        write_tracks_row(
            ds,
            run_id=variant,
            group="",
            sequence=sequence,
            out_path=_track_parquet(ds, sequence),
            producer="convert-x",
            std_format="trex_v1",
            n_rows=40,
            carries_tracklets=None,
            camera="",
        )

    _, scope = build_manifest(ds, _feature_inputs())
    assert scope.entries == {("", "a"), ("", "b")}


def test_the_variant_term_is_collected_before_the_narrowing(tmp_path: Path) -> None:
    """A scope-free feature must get one identifier for every scope.

    ``tracks_variants`` names the recipes behind every entry this dataset
    resolves, not behind the subset one call wants. Collected after the
    narrowing instead, a mixed dataset would mint a separate identifier for
    every scope one computation was run over, and ``Pipeline.clean`` deletes
    every identifier it did not predict.
    """
    from mosaic.core.pipeline.manifest import build_manifest

    ds = _dataset(tmp_path)
    for sequence, variant in [("a", "convert-x.0.1-aaaaaaaaaa"), ("b", "trex.0.1-bb")]:
        write_tracks_row(
            ds,
            run_id=variant,
            group="",
            sequence=sequence,
            out_path=_track_parquet(ds, sequence),
            producer="convert-x",
            std_format="trex_v1",
            n_rows=40,
            carries_tracklets=None,
            camera="",
        )

    both = ("convert-x.0.1-aaaaaaaaaa", "trex.0.1-bb")
    _, unscoped = build_manifest(ds, _feature_inputs())
    _, narrowed = build_manifest(ds, _feature_inputs(), Scope(sequences=["a"]))
    _, enumerated = build_manifest(ds, _feature_inputs(), Scope(entries=[("", "b")]))

    assert unscoped.tracks_variants == both
    assert narrowed.entries == {("", "a")}
    assert narrowed.tracks_variants == both
    assert enumerated.entries == {("", "b")}
    assert enumerated.tracks_variants == both


def test_build_manifest_can_select_one_variant(tmp_path: Path) -> None:
    """The surface Stage 3.3 drives. Nothing passes a value in M1."""
    from mosaic.core.pipeline.manifest import build_manifest

    ds = _dataset(tmp_path)
    for sequence, variant in [("a", "convert-x.0.1-aaaaaaaaaa"), ("b", "trex.0.1-bb")]:
        write_tracks_row(
            ds,
            run_id=variant,
            group="",
            sequence=sequence,
            out_path=_track_parquet(ds, sequence),
            producer="convert-x",
            std_format="trex_v1",
            n_rows=40,
            carries_tracklets=None,
            camera="",
        )

    _, scope = build_manifest(ds, _feature_inputs(), tracks_run_id="trex.0.1-bb")
    assert scope.entries == {("", "b")}


def test_an_unknown_variant_raises_but_predicts_empty(tmp_path: Path) -> None:
    """Mirrors ``_resolve_feature``: loud when executing, quiet when predicting."""
    from mosaic.core.pipeline.manifest import build_manifest

    ds = _dataset(tmp_path)
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="a",
        out_path=_track_parquet(ds, "a"),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )

    with pytest.raises(FileNotFoundError, match="no-such-variant"):
        _ = build_manifest(ds, _feature_inputs(), tracks_run_id="no-such-variant")

    _, scope = build_manifest(
        ds,
        _feature_inputs(),
        tracks_run_id="no-such-variant",
        on_missing_run="empty",
    )
    assert scope.entries == set()


def test_an_empty_tracks_index_resolves_empty_rather_than_raising(
    tmp_path: Path,
) -> None:
    """The cold-start state two other code paths depend on.

    ``_read_track_universe``'s glob fallback and ``load_tracks``'s auto-convert
    both rely on this, which is why ``_resolve_tracks`` does not adopt
    ``_resolve_feature``'s all-missing raise.
    """
    from mosaic.core.pipeline.manifest import build_manifest

    ds = _dataset(tmp_path)
    _, scope = build_manifest(ds, _feature_inputs())
    assert scope.entries == set()


def test_loading_an_indexed_table_that_is_absent_raises_and_does_not_convert(
    tmp_path: Path,
) -> None:
    ds = converted_source(tmp_path / "ds")
    tracks = ds.get_root("tracks")
    for path in tracks.rglob("*.parquet"):
        path.unlink()

    with pytest.raises(FileNotFoundError):
        _ = ds.load_tracks(*CONVERTED_ENTRIES[0])

    assert list(tracks.rglob("*.parquet")) == []


@pytest.mark.parametrize("absent", ["convert-trex_npz.0.1-0000000000", ""])
def test_loading_a_variant_that_the_entry_lacks_raises_and_names_the_ones_it_has(
    tmp_path: Path, absent: str
) -> None:
    ds = converted_source(tmp_path / "ds")
    (held,) = set(read_tracks_index(ds)["run_id"])

    with pytest.raises(FileNotFoundError) as refused:
        _ = ds.load_tracks(*CONVERTED_ENTRIES[0], run_id=absent)

    message = str(refused.value)
    assert repr(entry_token(*CONVERTED_ENTRIES[0])) in message
    assert repr(absent) in message
    assert repr(held) in message


def test_loading_a_named_variant_reads_the_tables_of_a_linked_dataset(
    tmp_path: Path,
) -> None:
    source = converted_source(tmp_path / "source")
    (held,) = set(read_tracks_index(source)["run_id"])
    copy = copy_of(source, tmp_path / "copy")
    entry = CONVERTED_ENTRIES[0]

    pd.testing.assert_frame_equal(
        copy.load_tracks(*entry, run_id=held), source.load_tracks(*entry, run_id=held)
    )
    with pytest.raises(FileNotFoundError, match=held):
        _ = copy.load_tracks(*entry, run_id="convert-trex_npz.0.1-0000000000")


def test_loading_a_variant_that_the_index_lists_twice_says_so(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    row: dict[str, object] = {
        "group": "",
        "sequence": "a",
        "abs_path": str(_track_parquet(ds, "a")),
    }
    _ = _write_legacy_index(ds, [row, row])

    with pytest.raises(FileNotFoundError, match="several rows"):
        _ = ds.load_tracks("", "a", run_id="")


def test_loading_a_named_variant_does_not_convert_an_entry_without_tables(
    tmp_path: Path,
) -> None:
    ds = converted_source(tmp_path / "ds")
    (variant,) = set(read_tracks_index(ds)["run_id"])
    entry = CONVERTED_ENTRIES[0]
    _ = ds.drop_entries(scope=Scope(entries=[entry]), run_id=variant, delete_files=True)
    index = tracks_index_path(ds)
    before = index.read_bytes()
    tables = sorted(ds.get_root("tracks").rglob("*.parquet"))

    with pytest.raises(FileNotFoundError, match="has no tracks"):
        _ = ds.load_tracks(*entry, run_id=variant)

    assert index.read_bytes() == before
    assert sorted(ds.get_root("tracks").rglob("*.parquet")) == tables
    assert len(ds.load_tracks(*entry)) > 0


def test_two_real_variants_of_an_entry_refuse_to_resolve_unasked(
    tmp_path: Path,
) -> None:
    """The inversion, at the resolver.

    Both rows now survive the read, so ``_resolve_tracks`` is the thing that has
    to choose -- and between two genuinely different recipes it declines, rather
    than taking the last one silently as the collapse used to.
    """
    from mosaic.core.pipeline.manifest import build_manifest

    ds = _dataset(tmp_path)
    _write_two_variant_rows(ds, "a", "convert-x.0.1-aaaaaaaaaa", "trex.0.1-bbbbbbbbbb")

    assert len(read_tracks_index(ds)) == 2
    with pytest.raises(ValueError, match="tracks_run_id"):
        _ = build_manifest(ds, _feature_inputs())

    # Naming one resolves it, and the two identify differently.
    _, first = build_manifest(
        ds, _feature_inputs(), tracks_run_id="convert-x.0.1-aaaaaaaaaa"
    )
    _, second = build_manifest(
        ds, _feature_inputs(), tracks_run_id="trex.0.1-bbbbbbbbbb"
    )
    assert first.entries == second.entries == {("", "a")}
    assert first.tracks_variants != second.tracks_variants


def test_an_empty_tracks_scope_is_not_recorded_as_a_completed_run(
    tmp_path: Path,
) -> None:
    """A run over nothing must not claim it finished something.

    ``_resolve_step_cache`` -- the only caller that predicts rather than
    executes -- is reached from ``Pipeline.run`` and ``.clean`` as well as
    ``.status``, so this is not merely a display problem.
    """
    from mosaic.core.pipeline.index import feature_index, feature_index_path
    from mosaic.core.pipeline.run import run_feature
    from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel

    ds = _dataset(tmp_path)
    ds.set_root("features", str(tmp_path / "features"))
    ds.ensure_roots()

    _ = run_feature(ds, SpeedAngvel())

    index_path = feature_index_path(ds, "speed-angvel__from__tracks")
    if not index_path.exists():
        return  # nothing recorded at all is the strongest form of the guarantee
    rows = feature_index(index_path).read()
    assert "__global__" not in {str(s) for s in rows["sequence"]}, (
        "an empty tracks scope was recorded as a finished per-frame run"
    )


# --- the measured frame extent ---


def test_frame_extent_is_measured_from_the_table(tmp_path: Path) -> None:
    """Measured, not passed: no call site can record an extent the table denies."""
    path = tmp_path / "t.parquet"
    track_table(n_rows=5, n_ids=3, start_frame=10).to_parquet(path)
    assert frame_extent(path) == (10, 14)


def test_frame_extent_is_unknown_rather_than_zero_when_it_cannot_be_read(
    tmp_path: Path,
) -> None:
    """An unanswerable question must not answer ``(0, 0)``.

    Frame 0 is where the first sequence of every recording begins, so a
    substituted zero would read as a measurement rather than as its absence.
    """
    assert frame_extent(tmp_path / "missing.parquet") is None
    no_frames = tmp_path / "n.parquet"
    pd.DataFrame({"id": [1]}).to_parquet(no_frames)
    assert frame_extent(no_frames) is None


def test_a_blank_extent_cell_reads_as_unknown_not_as_frame_zero() -> None:
    """The trap this column has that ``n_keypoints`` does not."""
    assert read_frame_extent(pd.Series({"frame_min": "", "frame_max": ""})) is None
    assert read_frame_extent(pd.Series({"frame_min": "0", "frame_max": "9"})) == (0, 9)
    # A half-written pair is unknown, not a range starting at zero.
    assert read_frame_extent(pd.Series({"frame_min": "0", "frame_max": ""})) is None


def test_write_tracks_row_records_the_extent(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    out = ds.get_root("tracks") / "g__s1.parquet"
    track_table("g", "s1", n_rows=4, start_frame=100).to_parquet(out)
    write_tracks_row(
        ds,
        run_id="v1",
        group="g",
        sequence="s1",
        out_path=out,
        producer="convert-x",
        std_format="mosaic_v1",
        n_rows=4,
        carries_tracklets=None,
        camera="",
    )
    assert read_frame_extents(ds) == {("g", "s1"): (100, 103)}


def test_backfill_measures_only_the_rows_that_lack_an_extent(tmp_path: Path) -> None:
    """The migration for a dataset converted before the columns existed.

    Nothing else in the toolkit re-measures an index column: ``reindex`` prunes
    rows without opening a file, and ``reconcile`` re-addresses runs from their
    sidecars.
    """
    ds = _dataset(tmp_path)
    for index, name in enumerate(("s1", "s2")):
        add_track_sequences(ds, ("g", name), n_rows=10, start_frame=index * 10)

    assert read_frame_extents(ds) == {}

    would = backfill_frame_extents(ds, dry_run=True)
    assert len(would) == 2
    assert read_frame_extents(ds) == {}, "a dry run must not write"

    filled = backfill_frame_extents(ds, dry_run=False)
    assert len(filled) == 2
    assert read_frame_extents(ds) == {("g", "s1"): (0, 9), ("g", "s2"): (10, 19)}

    assert len(backfill_frame_extents(ds, dry_run=False)) == 0, "not idempotent"


# --- the pair and id counts ---


def _write_frames_and_ids(
    ds: Dataset, name: str, table: pd.DataFrame, *, run_id: str = "v1"
) -> pd.Series:
    """Write *table* as an entry's tracks and return the index row recorded for it."""
    out = ds.get_root("tracks") / f"g__{name}.parquet"
    table.to_parquet(out)
    write_tracks_row(
        ds,
        run_id=run_id,
        group="g",
        sequence=name,
        out_path=out,
        producer="convert-x",
        std_format="mosaic_v1",
        n_rows=len(table),
        carries_tracklets=None,
        camera="",
    )
    index = read_tracks_index(ds)
    return index[index["sequence"] == name].iloc[0]


def test_a_written_row_records_its_pair_frames_and_ids_per_frame(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    table = pd.DataFrame(
        {"frame": [0, 0, 0, 2, 2], "id": [0, 1, 2, 0, 1], "X": [0.0] * 5}
    )
    row = _write_frames_and_ids(ds, "s1", table)

    assert read_pair_frames(row) == 8
    assert read_ids_per_frame(row) == pytest.approx(1.6667)
    assert row["ids_per_frame"] == "1.6667"
    assert not records_no_ids(row)


def test_a_null_id_counts_in_neither_cell_and_its_frame_in_the_extent(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    table = pd.DataFrame(
        {
            "frame": [0, 0, 1, 5],
            "id": pd.array([0, 1, None, None], dtype="Int64"),
        }
    )
    row = _write_frames_and_ids(ds, "s1", table)

    assert read_frame_extent(row) == (0, 5)
    assert read_pair_frames(row) == 2
    assert read_ids_per_frame(row) == pytest.approx(2 / 6, abs=1e-4)


def test_a_table_without_ids_records_none_in_both_cells(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    row = _write_frames_and_ids(ds, "s1", pd.DataFrame({"frame": [0, 1, 2]}))

    assert row["pair_frames"] == "none"
    assert row["ids_per_frame"] == "none"
    assert read_pair_frames(row) is None
    assert read_ids_per_frame(row) is None
    assert records_no_ids(row)


def test_a_row_written_before_the_cells_reads_none(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    add_track_sequences(ds, ("g", "s1"), n_rows=4, n_ids=2)
    (row,) = (row for _, row in read_tracks_index(ds).iterrows())

    assert row["pair_frames"] == "" and row["ids_per_frame"] == ""
    assert read_pair_frames(row) is None
    assert read_ids_per_frame(row) is None
    assert not records_no_ids(row)


# --- the media axis, and the comparison it exists for -----------------------
#
# A table's frame axis and the axis of the media it addresses are two different
# things, and a joined conversion is where they come apart: TREx under-counts
# every file it opens and reads only that many frames, so a session's clips
# convert into a `.pv` that has dropped the tail of each one. The published
# table is then numbered on the tracker's axis while every consumer that reads
# pixels is on the media's. Recording both numbers is what makes that visible.


def test_a_blank_media_frames_cell_reads_as_unknown_not_as_zero() -> None:
    """The same trap the extent cells have, and the same answer."""
    assert read_media_frames(pd.Series({"media_frames": ""})) is None
    assert read_media_frames(pd.Series({"media_frames": "1800"})) == 1800
    assert read_media_frames(pd.Series({"media_frames": "not a number"})) is None


def test_a_legacy_row_reads_media_frames_as_unknown(tmp_path: Path) -> None:
    """A row written before the column existed asked no question, and says so."""
    ds = _dataset(tmp_path)
    _write_legacy_index(
        ds, [{"group": "g", "sequence": "s1", "abs_path": "tracks/g__s1.parquet"}]
    )
    assert read_media_frames(read_tracks_index(ds).iloc[0]) is None


def test_a_row_written_without_a_media_length_records_a_blank(tmp_path: Path) -> None:
    """The default every producer takes: a conversion opened no video to measure."""
    ds = _dataset(tmp_path)
    out = ds.get_root("tracks") / "g__s1.parquet"
    track_table("g", "s1", n_rows=4).to_parquet(out)
    write_tracks_row(
        ds,
        run_id="v1",
        group="g",
        sequence="s1",
        out_path=out,
        producer="convert-x",
        std_format="mosaic_v1",
        n_rows=4,
        carries_tracklets=None,
        camera="",
    )
    assert read_media_frames(read_tracks_index(ds).iloc[0]) is None
    assert frame_axis_mismatches(ds) == ()


def test_a_blank_first_frame_of_a_conversion_reads_as_unknown_and_a_trackers_as_zero() -> (
    None
):
    """A tracker numbers its table from frame 0 when its row says nothing else."""
    media = {"consumed_media_composition": "media-1", "first_frame": ""}
    assert (
        read_first_frame(pd.Series({**media, "producer": "convert-sleap_analysis_h5"}))
        is None
    )
    assert read_first_frame(pd.Series({**media, "producer": "infer-pose"})) == 0
    assert (
        read_first_frame(
            pd.Series({**media, "producer": "convert-calms21_npy", "first_frame": "10"})
        )
        == 10
    )
    assert (
        read_first_frame(pd.Series({"producer": "infer-pose", "first_frame": ""}))
        is None
    )


def _write_media_draft(
    ds: Dataset,
    *,
    records_media: bool,
    media_composition: str | None,
    producer: str = "convert-sleap_analysis_h5",
) -> pd.Series:
    """Write one row of a draft that carries the given media, and read it back."""
    out = ds.get_root("tracks") / "g__s1.parquet"
    track_table("g", "s1", n_rows=4).to_parquet(out)
    write_tracks_row(
        ds,
        run_id="v1",
        group="g",
        sequence="s1",
        out_path=out,
        producer=producer,
        std_format="mosaic_v1",
        n_rows=4,
        carries_tracklets=None,
        records_media=records_media,
        media_composition=media_composition,
        camera="",
    )
    return read_tracks_index(ds).iloc[0]


@pytest.mark.parametrize("records_media", [False, True])
def test_a_row_records_the_media_composition_its_draft_carries_whatever_records_media_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, records_media: bool
) -> None:
    """The read at commit moves with a re-probe, and the draft's does not."""
    import mosaic.core.pipeline.sequence_index as sequence_index

    def at_commit(
        ds: Dataset, entries: Iterable[tuple[str, str]]
    ) -> dict[tuple[str, str], str]:
        return {entry: "at-commit" for entry in entries}

    monkeypatch.setattr(sequence_index, "media_compositions_for", at_commit)
    ds = _dataset(tmp_path)

    row = _write_media_draft(
        ds, records_media=records_media, media_composition="at-start"
    )

    assert row["consumed_media_composition"] == "at-start"


def test_a_draft_without_a_media_composition_reads_it_at_commit_only_when_it_records_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mosaic.core.pipeline.sequence_index as sequence_index

    def at_commit(
        ds: Dataset, entries: Iterable[tuple[str, str]]
    ) -> dict[tuple[str, str], str]:
        return {entry: "at-commit" for entry in entries}

    monkeypatch.setattr(sequence_index, "media_compositions_for", at_commit)

    reading = _write_media_draft(
        _dataset(tmp_path / "reads"), records_media=True, media_composition=None
    )
    silent = _write_media_draft(
        _dataset(tmp_path / "silent"), records_media=False, media_composition=None
    )

    assert reading["consumed_media_composition"] == "at-commit"
    assert text_cell(silent["consumed_media_composition"]) == ""


def _entry_row(
    ds: Dataset,
    sequence: str,
    *,
    read: int | None,
    media: int | None,
    rows: int = 10,
    known_tail_loss: int | None = None,
) -> None:
    """One row of a table of *rows* frames, whose tool read *read* of *media*."""
    out = ds.get_root("tracks") / f"g__{sequence}.parquet"
    track_table("g", sequence, n_rows=rows).to_parquet(out)
    write_tracks_row(
        ds,
        run_id="v1",
        group="g",
        sequence=sequence,
        out_path=out,
        producer="trex",
        std_format="trex_v2",
        n_rows=rows,
        media_frames=media,
        frames_read=read,
        known_tail_loss=known_tail_loss,
        carries_tracklets=None,
        camera="",
    )


def test_a_mismatch_is_reported_with_both_numbers(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _entry_row(ds, "short", read=1782, media=1800)
    _entry_row(ds, "exact", read=300, media=300)
    (found,) = frame_axis_mismatches(ds)
    assert (found.group, found.sequence) == ("g", "short")
    assert (found.read, found.media) == (1782, 1800)
    assert found.run_id == "v1", "the variant is named, not resolved away"


def test_a_table_that_ends_early_is_not_a_mismatch(tmp_path: Path) -> None:
    """The table's extent is not compared: its last row is the last sighting."""
    ds = _dataset(tmp_path)
    _entry_row(ds, "left-early", read=1800, media=1800, rows=1200)
    assert frame_axis_mismatches(ds) == ()


def test_an_overshoot_is_reported_too(tmp_path: Path) -> None:
    """Still the two axes disagreeing, and still not this function's call to make.

    A container count that disagrees with what a tool decoded by a frame or two
    is mundane and the timeline already tolerates it -- but which direction is
    benign is a decision for a caller holding both numbers, not one this makes
    by dropping the row.
    """
    ds = _dataset(tmp_path)
    _entry_row(ds, "long", read=302, media=300)
    (found,) = frame_axis_mismatches(ds)
    assert (found.read, found.media) == (302, 300)


def test_a_mismatch_needs_both_cells(tmp_path: Path) -> None:
    """The honest-empty rule: one measurement cannot disagree with an absent one."""
    ds = _dataset(tmp_path)
    _entry_row(ds, "unmeasured", read=10, media=None)
    _entry_row(ds, "unread", read=None, media=300)
    assert frame_axis_mismatches(ds) == ()
    assert frame_tail_shortfalls(ds) == ()


# --- a shortfall its producer declares at the end of a file ------------------
#
# TREx stops short of the end of a file it reads by the frames its decoder holds
# back to reorder, and by one more when the container records no frame count.
# Its root declares that rule, and the row records what the rule gives the file
# its tool read. A shortfall within it is a known tail loss rather than a
# mismatch. A row whose file's header was never read is allowed the most TREx
# loses on any file, and says so.

_TREX_MOST = 3


def test_only_trex_declares_a_tail_it_reads_short() -> None:
    declared = {key for key, root in TRACKING_ROOTS.items() if root.tail_loss}
    assert declared == {"trex"}
    trex_loss = TRACKING_ROOTS["trex"].tail_loss
    assert trex_loss is not None
    assert trex_loss.most == _TREX_MOST


@pytest.mark.parametrize(
    ("producer", "read", "media", "known", "verdict"),
    [
        ("trex", 300, 300, 2, None),
        ("trex", 298, 300, 2, "tail_short"),
        ("trex", 297, 300, 2, "mismatch"),
        ("trex", 298, 300, 0, "mismatch"),
        ("trex", 299, 300, 0, "mismatch"),
        ("trex", 297, 300, 3, "tail_short"),
        ("trex", 300 - _TREX_MOST, 300, None, "tail_short"),
        ("trex", 299 - _TREX_MOST, 300, None, "mismatch"),
        ("trex", 301, 300, 2, "mismatch"),
        ("trex", 301, 300, None, "mismatch"),
        ("sleap", 299, 300, None, "mismatch"),
        ("ultralytics", 299, 300, None, "mismatch"),
        ("convert-calms21_npy", 299, 300, None, "mismatch"),
        ("", 299, 300, None, "mismatch"),
    ],
)
def test_the_verdict_on_a_read_against_its_media(
    producer: str, read: int, media: int, known: int | None, verdict: str | None
) -> None:
    assert (
        frame_axis_verdict(producer, read=read, media=media, known_tail_loss=known)
        == verdict
    )


def test_a_trex_table_short_within_its_file_s_tail_is_a_tail_shortfall(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _entry_row(ds, "tail", read=1798, media=1800, known_tail_loss=2)

    assert frame_axis_mismatches(ds) == ()
    (found,) = frame_tail_shortfalls(ds)
    assert (found.run_id, found.group, found.sequence) == ("v1", "g", "tail")
    assert (found.producer, found.read, found.media) == ("trex", 1798, 1800)
    assert found.allowance == TailAllowance(frames=2, known=True)


def test_a_trex_table_short_where_its_file_loses_nothing_is_a_mismatch(
    tmp_path: Path,
) -> None:
    """An AV1 file, or one without B-frames, gives TREx nothing to hold back."""
    ds = _dataset(tmp_path)
    _entry_row(ds, "av1", read=1798, media=1800, known_tail_loss=0)

    assert frame_tail_shortfalls(ds) == ()
    (found,) = frame_axis_mismatches(ds)
    assert (found.read, found.media) == (1798, 1800)


def test_a_trex_table_of_an_unread_file_is_allowed_the_most_and_says_so(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _entry_row(ds, "unknown", read=1800 - _TREX_MOST, media=1800)

    assert frame_axis_mismatches(ds) == ()
    (found,) = frame_tail_shortfalls(ds)
    assert found.allowance == TailAllowance(frames=_TREX_MOST, known=False)


def test_a_trex_table_short_by_more_than_the_most_is_a_mismatch(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _entry_row(ds, "beyond", read=1800 - _TREX_MOST - 1, media=1800)

    assert frame_tail_shortfalls(ds) == ()
    (found,) = frame_axis_mismatches(ds)
    assert (found.read, found.media) == (1796, 1800)


def test_a_table_of_a_producer_declaring_no_tail_short_by_one_is_a_mismatch(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    out = ds.get_root("tracks") / "g__s1.parquet"
    track_table("g", "s1", n_rows=10).to_parquet(out)
    write_tracks_row(
        ds,
        run_id="v1",
        group="g",
        sequence="s1",
        out_path=out,
        producer="ultralytics",
        std_format="mosaic_v1",
        n_rows=10,
        media_frames=300,
        frames_read=299,
        carries_tracklets=None,
        camera="",
    )

    assert frame_tail_shortfalls(ds) == ()
    (found,) = frame_axis_mismatches(ds)
    assert (found.read, found.media) == (299, 300)


def test_backfill_media_frames_fills_only_the_rows_that_lack_one(
    tmp_path: Path,
) -> None:
    """The migration for a session tracked before the column existed.

    It is the route for a table whose tracker output is gone, which no republish
    can rebuild: the bridge serves an existing table before it converts
    anything. The row's variant records that its run read the whole entry, and
    the tracking ops are registered to read that record.
    """
    from mosaic.core.pipeline.tracks_identity import write_tracks_variant
    from mosaic.tracking import register_ops
    from tests.helpers import MediaClip, write_media_index

    register_ops()
    ds = _dataset(
        tmp_path,
        roots={
            "tracks": str(tmp_path / "tracks"),
            "tracks_raw": str(tmp_path / "tracks_raw"),
            "media_raw": str(tmp_path / "media_raw"),
            # Declared because resolving an entry's media routes through the
            # derivative index, which lives under this root even when, as here,
            # nothing has been transcoded.
            "media": str(tmp_path / "media"),
        },
    )
    write_media_index(
        ds,
        [
            MediaClip(sequence="s1", filename="c0.mp4", video_order=0, frame_count=300),
            MediaClip(sequence="s1", filename="c1.mp4", video_order=1, frame_count=300),
        ],
    )
    variant = "trex.0.2-0123456789"
    _ = write_tracks_variant(
        ds.get_root("tracks"), variant, "trex", "0.2", {"analysis_range": None}
    )
    out = ds.get_root("tracks") / variant / "s1.parquet"
    track_table("", "s1", n_rows=580).to_parquet(out)
    write_tracks_row(
        ds,
        run_id=variant,
        group="",
        sequence="s1",
        out_path=out,
        producer="trex",
        std_format="trex_v2",
        n_rows=580,
        frames_read=596,
        carries_tracklets=None,
        camera="",
    )

    assert read_media_frames(read_tracks_index(ds).iloc[0]) is None

    would = backfill_media_frames(ds, dry_run=True)
    assert len(would.written) == 1
    assert read_media_frames(read_tracks_index(ds).iloc[0]) is None, (
        "a dry run must not write"
    )

    filled = backfill_media_frames(ds, dry_run=False)
    assert len(filled.written) == 1
    assert read_media_frames(read_tracks_index(ds).iloc[0]) == 600

    assert len(backfill_media_frames(ds, dry_run=False).written) == 0, "not idempotent"

    # Which is the whole point: the comparison is now answerable for a table
    # that was published before anyone was recording the second number.
    (found,) = frame_axis_mismatches(ds)
    assert (found.group, found.sequence) == ("", "s1")
    assert (found.read, found.media) == (596, 600)


def _variant_row(
    ds: Dataset, run_id: str, sequence: str, *, read: int, media: int
) -> None:
    out = ds.get_root("tracks") / run_id / f"g__{sequence}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    track_table("g", sequence, n_rows=read).to_parquet(out)
    write_tracks_row(
        ds,
        run_id=run_id,
        group="g",
        sequence=sequence,
        out_path=out,
        producer="trex",
        std_format="trex_v2",
        n_rows=read,
        media_frames=media,
        frames_read=read,
        carries_tracklets=None,
        camera="",
    )


def test_two_variants_of_one_entry_are_both_reported(tmp_path: Path) -> None:
    """Rows are reported, never resolved between -- and this is why.

    Re-tracking under a new recipe leaves the old table in place, so an entry
    holds both for a while. That is exactly the dataset most in need of this
    answer, and going through ``select_variant_rows`` would raise on it instead
    of answering: it refuses to choose between two recipes for one entry, which
    is right when a caller needs *the* table and wrong when the question is
    which tables are wrong.
    """
    ds = _dataset(tmp_path)
    _variant_row(ds, "trex.0.1-old", "s1", read=1782, media=1800)
    _variant_row(ds, "trex.0.2-new", "s1", read=1790, media=1800)

    found = frame_axis_mismatches(ds)

    assert [(m.run_id, m.read) for m in found] == [
        ("trex.0.1-old", 1782),
        ("trex.0.2-new", 1790),
    ]
    # And naming one variant answers for that one alone.
    (only,) = frame_axis_mismatches(ds, "trex.0.2-new")
    assert only.read == 1790


def test_select_variant_rows_still_refuses_to_choose(tmp_path: Path) -> None:
    """The refusal this deliberately routes around is unchanged elsewhere."""
    ds = _dataset(tmp_path)
    _variant_row(ds, "trex.0.1-old", "s1", read=1782, media=1800)
    _variant_row(ds, "trex.0.2-new", "s1", read=1798, media=1800)

    with pytest.raises(ValueError, match="no defensible default"):
        _ = select_variant_rows(read_tracks_index(ds))


# --- the tracklets cell ---------------------------------------------------


def _tracklets_row(
    ds: Dataset,
    sequence: str,
    *,
    producer: str = "convert-x",
    carries_tracklets: bool | None = None,
    run_id: str = "convert-x.0.1-aaaaaaaaaa",
) -> None:
    write_tracks_row(
        ds,
        run_id=run_id,
        group="",
        sequence=sequence,
        out_path=_track_parquet(ds, sequence),
        producer=producer,
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=carries_tracklets,
        camera="",
    )


def _distribution_row(
    ds: Dataset, sequence: str, converter_origin: InstalledOrigin | None = None
) -> None:
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence=sequence,
        out_path=_track_parquet(ds, sequence),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        converter_origin=converter_origin,
        camera="",
    )


def _origin(distribution: str, version: str) -> InstalledOrigin:
    return InstalledOrigin(
        group="mosaic.track_converters",
        name="acme__rows",
        distribution=distribution,
        version=version,
        value="acme_tracks:Rows",
    )


def test_the_tracklets_cell_precedes_the_pair_cells() -> None:
    """The pair cells join the end of the header, and an older index lacks only a tail."""
    assert TRACKS_INDEX_COLUMNS[-10:-4] == [
        "carries_tracklets",
        "pair_frames",
        "ids_per_frame",
        "converter_distribution",
        "table_digest",
        "output_digest",
    ]
    fields = {f.name: f for f in dataclasses.fields(TracksIndexRow)}
    assert fields["carries_tracklets"].default == ""
    assert fields["pair_frames"].default == ""
    assert fields["ids_per_frame"].default == ""
    assert fields["converter_distribution"].default == ""
    assert fields["table_digest"].default == ""
    assert "carries_tracklets" not in TRACKS_INDEX_PATH_COLUMNS


def test_an_index_without_the_tracklets_column_reads_and_writes_blank(
    tmp_path: Path,
) -> None:
    """An index written before the column adopts it on read and on write."""
    ds = _dataset(tmp_path)
    _tracklets_row(ds, "old")
    path = tracks_index_path(ds)
    older = pd.read_csv(path, dtype=str, keep_default_na=False)
    older = older.drop(columns=["carries_tracklets"])
    older.to_csv(path, index=False)
    assert "carries_tracklets" not in path.read_text().splitlines()[0]

    assert str(read_tracks_index(ds).iloc[0]["carries_tracklets"]) == ""

    _tracklets_row(ds, "new", carries_tracklets=False)
    assert path.read_text().splitlines()[0].split(",") == TRACKS_INDEX_COLUMNS
    frame = read_tracks_index(ds).set_index("sequence")
    assert str(frame.loc["old", "carries_tracklets"]) == ""
    assert str(frame.loc["new", "carries_tracklets"]) == "false"


def test_an_index_without_the_distribution_column_reads_and_writes_blank(
    tmp_path: Path,
) -> None:
    """An index written before the column adopts it on read and on write."""
    ds = _dataset(tmp_path)
    _distribution_row(ds, "old")
    path = tracks_index_path(ds)
    older = pd.read_csv(path, dtype=str, keep_default_na=False)
    older.drop(columns=["converter_distribution"]).to_csv(path, index=False)
    assert "converter_distribution" not in path.read_text().splitlines()[0]

    assert str(read_tracks_index(ds).iloc[0]["converter_distribution"]) == ""

    _distribution_row(ds, "new", _origin("acme-tracks", "1.2.0"))
    assert path.read_text().splitlines()[0].split(",") == TRACKS_INDEX_COLUMNS
    frame = read_tracks_index(ds).set_index("sequence")
    assert str(frame.loc["old", "converter_distribution"]) == ""
    assert str(frame.loc["new", "converter_distribution"]) == "acme-tracks 1.2.0"


def test_an_index_without_the_digest_column_reads_blank_and_a_write_records_it(
    tmp_path: Path,
) -> None:
    """A host that wrote the index before the column leaves the cell unknown."""
    ds = _dataset(tmp_path)
    _distribution_row(ds, "old")
    path = tracks_index_path(ds)
    older = pd.read_csv(path, dtype=str, keep_default_na=False)
    older.drop(columns=["table_digest"]).to_csv(path, index=False)
    assert "table_digest" not in path.read_text().splitlines()[0]

    assert str(read_tracks_index(ds).iloc[0]["table_digest"]) == ""

    _distribution_row(ds, "new")
    assert path.read_text().splitlines()[0].split(",") == TRACKS_INDEX_COLUMNS
    frame = read_tracks_index(ds).set_index("sequence")
    assert str(frame.loc["old", "table_digest"]) == ""
    assert len(str(frame.loc["new", "table_digest"])) == 16


@pytest.mark.parametrize(
    ("origin", "cell"),
    [
        (_origin("acme-tracks", "1.2.0"), "acme-tracks 1.2.0"),
        (_origin("acme-tracks", ""), "acme-tracks"),
        (_origin("", ""), ""),
        (None, ""),
    ],
    ids=["named", "unversioned", "unknown-distribution", "built-in"],
)
def test_the_writer_records_the_converter_distribution_as_text(
    tmp_path: Path, origin: InstalledOrigin | None, cell: str
) -> None:
    ds = _dataset(tmp_path)
    _distribution_row(ds, "s", origin)
    assert str(read_tracks_index(ds).iloc[0]["converter_distribution"]) == cell


def test_a_draft_carries_the_converter_origin_to_its_row(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    TracksRowDraft(
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="s",
        out_path=_track_parquet(ds, "s"),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        table_digest="digest",
        output_digest="",
        converter_origin=_origin("acme-tracks", "1.2.0"),
        camera="",
    ).write(ds)
    row = read_tracks_index(ds).iloc[0]
    assert str(row["converter_distribution"]) == "acme-tracks 1.2.0"


@pytest.mark.parametrize(
    ("answer", "cell"), [(True, "true"), (False, "false"), (None, "")]
)
def test_the_writer_records_the_answer_as_text(
    tmp_path: Path, answer: bool | None, cell: str
) -> None:
    ds = _dataset(tmp_path)
    _tracklets_row(ds, "s", carries_tracklets=answer)
    assert str(read_tracks_index(ds).iloc[0]["carries_tracklets"]) == cell


@pytest.mark.parametrize(
    "producer", ["convert-trex_npz", "convert-calms21_npy", "sleap"]
)
def test_a_blank_tracklets_cell_reads_as_unknown(tmp_path: Path, producer: str) -> None:
    """A conversion and a SLEAP run leave the answer to whoever wrote the row."""
    ds = _dataset(tmp_path)
    _tracklets_row(ds, "s", producer=producer)
    row = read_tracks_index(ds).iloc[0]
    assert read_carries_tracklets(row) is None


@pytest.mark.parametrize("producer", ["infer-pose", "infer-points", "infer-localizer"])
def test_a_blank_cell_of_an_inference_row_reads_false(
    tmp_path: Path, producer: str
) -> None:
    ds = _dataset(tmp_path)
    _tracklets_row(ds, "s", producer=producer)
    assert read_carries_tracklets(read_tracks_index(ds).iloc[0]) is False


@pytest.mark.parametrize("producer", ["trex", "ultralytics", "litpose"])
def test_a_blank_cell_of_a_trex_row_reads_true(tmp_path: Path, producer: str) -> None:
    """TREx, Ultralytics tracking and LitPose settle the answer by their kind."""
    ds = _dataset(tmp_path)
    _tracklets_row(ds, "s", producer=producer)
    assert read_carries_tracklets(read_tracks_index(ds).iloc[0]) is True


def test_a_recorded_tracklets_cell_outranks_the_producer(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _tracklets_row(ds, "a", producer="trex", carries_tracklets=False)
    _tracklets_row(ds, "b", producer="sleap", carries_tracklets=True)
    frame = read_tracks_index(ds).set_index("sequence")
    assert read_carries_tracklets(frame.loc["a"]) is False
    assert read_carries_tracklets(frame.loc["b"]) is True


def test_rows_without_tracklets_lists_only_false_rows(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _tracklets_row(ds, "z-false", carries_tracklets=False)
    _tracklets_row(ds, "a-false", carries_tracklets=False)
    _tracklets_row(ds, "true", carries_tracklets=True)
    _tracklets_row(ds, "unknown", producer="sleap")
    _tracklets_row(ds, "from-producer", producer="infer-pose")
    _tracklets_row(ds, "trex-blank", producer="trex")
    entries = [
        ("", "z-false"),
        ("", "a-false"),
        ("", "true"),
        ("", "unknown"),
        ("", "from-producer"),
        ("", "trex-blank"),
    ]
    variant = "convert-x.0.1-aaaaaaaaaa"

    found = rows_without_tracklets(ds, None, entries)

    assert found == (
        (("", "a-false"), variant),
        (("", "from-producer"), variant),
        (("", "z-false"), variant),
    )
    assert rows_without_tracklets(ds, None, [("", "true"), ("", "unknown")]) == ()
    assert rows_without_tracklets(ds, None, [("", "a-false")]) == (
        (("", "a-false"), variant),
    )


def test_rows_without_tracklets_reads_the_named_variant(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _tracklets_row(ds, "s", carries_tracklets=False, run_id="convert-x.0.1-aaaaaaaaaa")
    _tracklets_row(ds, "s", carries_tracklets=True, run_id="trex.0.1-bbbbbbbbbb")

    assert rows_without_tracklets(ds, "convert-x.0.1-aaaaaaaaaa", [("", "s")]) == (
        (("", "s"), "convert-x.0.1-aaaaaaaaaa"),
    )
    assert rows_without_tracklets(ds, "trex.0.1-bbbbbbbbbb", [("", "s")]) == ()


def test_rows_without_tracklets_leaves_an_ambiguous_entry_to_the_planner(
    tmp_path: Path,
) -> None:
    """Two variants and no named one is refused as ``variant_ambiguous`` elsewhere."""
    ds = _dataset(tmp_path)
    _tracklets_row(ds, "s", carries_tracklets=False, run_id="convert-x.0.1-aaaaaaaaaa")
    _tracklets_row(ds, "s", carries_tracklets=False, run_id="trex.0.1-bbbbbbbbbb")

    assert rows_without_tracklets(ds, None, [("", "s")]) == ()


def test_tracklets_by_entry_reads_the_row_a_run_reads(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    converted, tracked = "convert-x.0.1-aaaaaaaaaa", "trex.0.1-bbbbbbbbbb"
    _tracklets_row(ds, "b", carries_tracklets=False, run_id=converted)
    _tracklets_row(ds, "a", carries_tracklets=True, run_id=tracked)
    _tracklets_row(ds, "c", producer="infer-pose", run_id=tracked)
    _tracklets_row(ds, "d", run_id=tracked)
    _tracklets_row(ds, "unlabeled", carries_tracklets=False, run_id="")
    _tracklets_row(ds, "a", carries_tracklets=False, run_id="")
    entries = [("", s) for s in ("a", "b", "c", "d", "unlabeled", "no-row")]

    found = tracklets_by_entry(ds, None, entries)

    assert found == {
        ("", "a"): True,
        ("", "b"): False,
        ("", "c"): False,
        ("", "d"): None,
        ("", "unlabeled"): False,
    }
    assert list(found) == sorted(found)
    assert tracklets_by_entry(ds, None, [("", "b")]) == {("", "b"): False}
    assert tracklets_by_entry(ds, None, []) == {}
    assert tracklets_by_entry(ds, converted, entries) == {("", "b"): False}
    assert tracklets_by_entry(ds, "", entries) == {
        ("", "a"): False,
        ("", "unlabeled"): False,
    }


def test_tracklets_by_entry_refuses_an_entry_of_two_variants(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _tracklets_row(ds, "s", carries_tracklets=False, run_id="convert-x.0.1-aaaaaaaaaa")
    _tracklets_row(ds, "s", carries_tracklets=True, run_id="trex.0.1-bbbbbbbbbb")

    with pytest.raises(AmbiguousTracksVariant):
        _ = tracklets_by_entry(ds, None, [("", "s")])


def test_rows_without_tracklets_pairs_each_entry_with_its_variant(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _tracklets_row(ds, "b", carries_tracklets=False, run_id="convert-x.0.1-aaaaaaaaaa")
    _tracklets_row(ds, "a", carries_tracklets=False, run_id="trex.0.1-bbbbbbbbbb")
    _tracklets_row(ds, "c", carries_tracklets=True, run_id="trex.0.1-bbbbbbbbbb")

    assert rows_without_tracklets(ds, None, None) == (
        (("", "a"), "trex.0.1-bbbbbbbbbb"),
        (("", "b"), "convert-x.0.1-aaaaaaaaaa"),
    )


def test_a_row_draft_holds_the_arguments_of_write_tracks_row() -> None:
    """A field added to one without the other would be dropped or refused at write.

    The draft also holds ``table_digest`` and ``output_digest``, which the writer of
    the table measures and ``write_tracks_row`` measures from the table it is handed,
    and ``measured``, for a row without a file, which ``write_tracks_row`` does not
    write.
    """
    written = [
        name for name in inspect.signature(write_tracks_row).parameters if name != "ds"
    ]
    drafted = [field.name for field in dataclasses.fields(TracksRowDraft)]

    measured = {"table_digest", "output_digest"}
    assert [name for name in drafted if name not in {*measured, "measured"}] == [
        name for name in written if name not in measured
    ]
    assert measured <= set(drafted)


def test_a_row_draft_writes_the_row_write_tracks_row_writes(tmp_path: Path) -> None:
    drafted = _dataset(tmp_path / "drafted")
    direct = _dataset(tmp_path / "direct")

    drafted_table = _track_parquet(drafted, "s")
    TracksRowDraft(
        out_path=drafted_table,
        table_digest=values_digest(drafted_table),
        output_digest=file_digest(drafted_table),
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="g",
        sequence="s",
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=True,
        source_md5="abc",
        consumed_source_roots=("tracks_raw",),
        camera="",
    ).write(drafted)
    write_tracks_row(
        direct,
        out_path=_track_parquet(direct, "s"),
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="g",
        sequence="s",
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=True,
        source_md5="abc",
        consumed_source_roots=("tracks_raw",),
        camera="",
    )

    def cells(ds: Dataset) -> list[list[object]]:
        index = read_tracks_index(ds).drop(columns=["started_at", "finished_at"])
        return index.to_numpy().tolist()

    assert cells(drafted) == cells(direct)


def _cells_of_the_one_row(ds: Dataset) -> dict[str, str]:
    (record,) = index_records(read_tracks_index(ds))
    return record


@pytest.mark.parametrize("outside", [False, True])
def test_a_row_from_a_measured_table_equals_the_row_of_the_stored_table(
    tmp_path: Path, outside: bool
) -> None:
    """The two rows differ in the storage cells and the digest of the file's bytes.

    With the tracks root outside the dataset, the row's path is absolute and names
    no file.
    """
    base = tmp_path / "ds"
    tracks = tmp_path / "elsewhere" if outside else base / "tracks"
    ds = _dataset(base, {"tracks": str(tracks), "tracks_raw": str(base / "tracks_raw")})
    table = ds.get_root("tracks") / _BATCH_RUN / "g__s.parquet"
    table.parent.mkdir(parents=True)
    pd.DataFrame(
        {
            "frame": [3, 3, 4, 7],
            "id": [0, 1, 0, 1],
            "poseX0": [1.0, 2.0, 3.0, 4.0],
            "poseY0": [1.0, 2.0, 3.0, 4.0],
        }
    ).to_parquet(table)
    draft = TracksRowDraft(
        run_id=_BATCH_RUN,
        group="g",
        sequence="s",
        out_path=table,
        producer="convert-x",
        std_format="trex_v1",
        n_rows=4,
        carries_tracklets=True,
        camera="top",
        table_digest=values_digest(table),
        output_digest=file_digest(table),
        source=ds.base_dir / "raw.npz",
        source_md5="abc",
        consumed_source_roots=("tracks_raw",),
        consumed_composition="composition",
        media_composition="media",
        media_frames=9,
        frames_read=8,
        known_tail_loss=1,
        first_frame=3,
        converter_origin=InstalledOrigin("group", "x", "package", "1.0", "module:x"),
    )
    # The raw row that the write looks for.
    _ = (ds.base_dir / "raw.npz").write_bytes(b"raw")
    raw_index = ds.get_root("tracks_raw") / "index.csv"
    raw_index.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"abs_path": ["raw.npz"]}).to_csv(raw_index, index=False)
    assert write_tracks_rows(ds, [draft]) == []
    stored = _cells_of_the_one_row(ds)
    companions = (SourceCompanion("beside.parquet", "d41d"),)
    measured = measure_table(
        table, companions=companions, converter_params={"strict_schema": True}
    )
    columns = read_footer(table).columns
    table.unlink()

    assert write_tracks_rows(ds, [dataclasses.replace(draft, measured=measured)]) == []
    on_read = _cells_of_the_one_row(ds)

    storage_cells = {
        "storage": storage_cell("source"),
        "table_columns": table_columns_cell(columns),
        "source_companions": source_companions_cell(companions),
        "converter_params": converter_params_cell({"strict_schema": True}),
        "output_digest": "",
    }
    names = [field.name for field in dataclasses.fields(TracksIndexRow)]
    # Each write stamps its own time.
    same = [name for name in names if name not in {*storage_cells, "started_at"}]
    assert {name: on_read[name] for name in same} == {
        name: stored[name] for name in same
    }
    assert {name: on_read[name] for name in storage_cells} == storage_cells
    assert stored["output_digest"]
    assert [stored[name] for name in storage_cells if name != "output_digest"] == [
        ""
    ] * 4
    measurements = ("n_keypoints", "frame_min", "frame_max", "pair_frames")
    assert [stored[name] for name in measurements] == ["1", "3", "7", "2"]


def test_a_table_that_does_not_read_gives_no_measured_table(tmp_path: Path) -> None:
    torn = tmp_path / "torn.parquet"
    _ = torn.write_bytes(b"not a table")

    with pytest.raises(ParquetUnreadable):
        _ = measure_table(torn, companions=(), converter_params={})


def test_an_index_the_lock_just_created_reads_as_an_empty_one(tmp_path: Path) -> None:
    """``index_lock`` creates an absent index empty before its first write lands."""
    ds = _dataset(tmp_path)
    path = tracks_index_path(ds)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_bytes(b"")

    index = read_tracks_index(ds)

    assert index.empty
    assert list(index.columns) == list(
        read_tracks_index(_dataset(tmp_path / "x")).columns
    )


_BATCH_RUN = "convert-x.0.1-aaaaaaaaaa"


def _draft(
    ds: Dataset, sequence: str, *, group: str = "", source_md5: str = ""
) -> TracksRowDraft:
    out_path = _track_parquet(ds, sequence)
    return TracksRowDraft(
        run_id=_BATCH_RUN,
        group=group,
        sequence=sequence,
        out_path=out_path,
        table_digest=values_digest(out_path),
        output_digest=file_digest(out_path),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        source_md5=source_md5,
        camera="",
    )


def test_a_batch_of_drafts_gives_the_index_of_the_same_rows_written_one_by_one(
    tmp_path: Path,
) -> None:
    batched, single = _dataset(tmp_path / "a"), _dataset(tmp_path / "b")
    names = [f"s{i}" for i in range(6)]

    _ = write_tracks_rows(batched, [_draft(batched, name) for name in names])
    for name in names:
        _draft(single, name).write(single)

    def cells(ds: Dataset) -> list[list[object]]:
        return read_tracks_index(ds).drop(columns=["started_at"]).to_numpy().tolist()

    assert cells(batched) == cells(single)
    assert list(read_tracks_index(batched).columns) == TRACKS_INDEX_COLUMNS


def test_a_batch_writes_the_index_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    drafts = [_draft(ds, f"s{i}") for i in range(12)]
    appended: list[int] = []
    original = IndexCSV[TracksIndexRow].appended

    def counting(
        self: IndexCSV[TracksIndexRow], base: pd.DataFrame, new_rows: pd.DataFrame
    ) -> pd.DataFrame:
        appended.append(len(new_rows))
        return original(self, base, new_rows)

    monkeypatch.setattr(IndexCSV, "appended", counting)

    _ = write_tracks_rows(ds, drafts)

    assert appended == [12]
    assert len(read_tracks_index(ds)) == 12


def test_a_batch_keeps_the_last_draft_of_an_entry_it_names_twice(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _ = write_tracks_rows(
        ds,
        [
            _draft(ds, "a", source_md5="1"),
            _draft(ds, "b"),
            _draft(ds, "a", source_md5="2"),
        ],
    )

    index = read_tracks_index(ds)
    assert list(index["sequence"]) == ["b", "a"]
    assert list(index["source_md5"]) == ["", "2"]


def test_a_batch_replaces_the_row_an_earlier_write_made_for_an_entry(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _ = write_tracks_rows(ds, [_draft(ds, "a", source_md5="1"), _draft(ds, "b")])

    _ = write_tracks_rows(ds, [_draft(ds, "c"), _draft(ds, "a", source_md5="2")])

    index = read_tracks_index(ds)
    assert list(index["sequence"]) == ["b", "c", "a"]
    assert list(index["source_md5"]) == ["", "", "2"]


def test_a_batch_with_a_colliding_entry_writes_none_of_it(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    _ = write_tracks_rows(ds, [_draft(ds, "a__x")])

    with pytest.raises(EntryKeyCollisionError):
        _ = write_tracks_rows(ds, [_draft(ds, "fresh"), _draft(ds, "x", group="a")])

    assert list(read_tracks_index(ds)["sequence"]) == ["a__x"]


def test_an_empty_batch_creates_no_index(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)

    _ = write_tracks_rows(ds, [])

    assert not tracks_index_path(ds).exists()


# --- The lookup through links --------------------------------------------------


def test_a_copy_reads_the_tracks_rows_of_its_source(tmp_path: Path) -> None:
    source = converted_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy")

    rows = tracks_rows(copy)

    own = read_tracks_index(source)
    assert list(zip(rows["group"], rows["sequence"], strict=True)) == list(
        CONVERTED_ENTRIES
    )
    assert list(rows["run_id"]) == list(own["run_id"])
    assert set(rows["link_id"]) == {f"source-{source.uuid}"}
    assert read_tracks_index(copy).empty


def test_the_located_table_is_the_sources_until_the_copy_publishes_its_own(
    tmp_path: Path,
) -> None:
    source = converted_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy")
    (variant,) = set(read_tracks_index(source)["run_id"])
    entry = CONVERTED_ENTRIES[0]
    file_name = f"{make_entry_key(*entry)}.parquet"

    linked = located_tracks_table(copy, variant, entry)
    _ = copy.convert_all_tracks(overwrite=True)
    own = located_tracks_table(copy, variant, entry)

    assert linked == source.get_root("tracks") / variant / file_name
    assert own == copy.get_root("tracks") / variant / file_name
    assert own is not None
    assert own.is_file()


def test_an_entry_without_a_row_has_no_located_table(tmp_path: Path) -> None:
    source = converted_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy")
    (variant,) = set(read_tracks_index(source)["run_id"])

    assert located_tracks_table(copy, variant, ("g", "absent")) is None
    assert (
        located_tracks_table(copy, "convert-other.0.1-0000000000", ("g", "a")) is None
    )


def test_a_dataset_without_links_reads_its_own_rows_with_an_empty_link_id(
    tmp_path: Path,
) -> None:
    ds = converted_source(tmp_path / "source")

    rows = tracks_rows(ds)

    pd.testing.assert_frame_equal(rows, read_tracks_index(ds).assign(link_id=""))


def test_a_link_that_provides_no_tracks_adds_no_row(tmp_path: Path) -> None:
    library = converted_source(tmp_path / "library")
    project = make_dataset(tmp_path / "project", name="project")
    _ = project.add_link(
        DatasetLink(id="group", path="../library", provides=("models",))
    )

    rows = tracks_rows(project)

    assert rows.empty
    (variant,) = set(read_tracks_index(library)["run_id"])
    assert tracks_variant_location(project, variant) is None


def test_a_linked_rows_source_and_appearance_paths_name_the_sources_files(
    tmp_path: Path,
) -> None:
    source = make_dataset(tmp_path / "source", name="source")
    raw = source.get_root("tracks_raw") / "s1.npz"
    raw.parent.mkdir(parents=True, exist_ok=True)
    _ = raw.write_bytes(b"raw")
    add_tracks_variant(
        source,
        "convert-trex_npz.0.3-aaaaaaaaaa",
        "s1",
        source=raw,
        appearance_dim=4,
        consumed_source_roots=(),
    )
    reader = make_dataset(tmp_path / "reader", name="reader")
    _ = reader.add_link(DatasetLink(id="source", path="../source"))

    (row,) = tracks_rows(reader).to_dict("records")

    stored = read_tracks_index(source).iloc[0]
    for column in TRACKS_INDEX_PATH_COLUMNS:
        cell = Path(str(row[column]))
        assert cell.is_absolute(), column
        assert cell == source.resolve_path(stored[column]), column
        assert cell.is_file(), column


def test_the_linked_path_columns_are_the_portability_passes_columns(
    tmp_path: Path,
) -> None:
    probe = make_dataset(tmp_path / "probe", name="probe")
    raw = probe.get_root("tracks_raw") / "s1.npz"
    raw.parent.mkdir(parents=True, exist_ok=True)
    _ = raw.write_bytes(b"raw")
    add_tracks_variant(
        probe,
        "convert-trex_npz.0.3-aaaaaaaaaa",
        "s1",
        source=raw,
        appearance_dim=4,
        consumed_source_roots=(),
    )

    columns = portable_columns(probe, probe.get_root("tracks") / "index.csv")

    assert columns == set(TRACKS_ROWS_PATH_COLUMNS)


def test_a_variant_is_located_in_the_first_dataset_that_holds_it(
    tmp_path: Path,
) -> None:
    source = converted_source(tmp_path / "source")
    copy = copy_of(source, tmp_path / "copy")
    (variant,) = set(read_tracks_index(source)["run_id"])

    linked = tracks_variant_location(copy, variant)
    _ = copy.convert_all_tracks(overwrite=True)
    own = tracks_variant_location(copy, variant)

    assert linked == source.get_root("tracks") / variant
    assert own == copy.get_root("tracks") / variant
    assert tracks_variant_location(copy, "convert-other.0.1-0000000000") is None


# --- the camera cell --------------------------------------------------------


def _camera_row(
    ds: Dataset,
    sequence: str,
    camera: str,
    *,
    run_id: str = "convert-x.0.1-aaaaaaaaaa",
    source_md5: str = "",
) -> None:
    write_tracks_row(
        ds,
        run_id=run_id,
        group="",
        sequence=sequence,
        out_path=_track_parquet(ds, sequence),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        camera=camera,
        source_md5=source_md5,
    )


def test_the_camera_cell_joins_the_frame_cells_and_defaults_blank() -> None:
    position = TRACKS_INDEX_COLUMNS.index("camera")

    assert TRACKS_INDEX_COLUMNS[position - 1] == "first_frame"
    assert {f.name: f for f in dataclasses.fields(TracksIndexRow)}[
        "camera"
    ].default == ""
    assert "camera" not in TRACKS_INDEX_PATH_COLUMNS


def test_a_row_records_the_camera_its_writer_names(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)

    _camera_row(ds, "a", "cam1")
    _camera_row(ds, "b", "")

    frame = read_tracks_index(ds).set_index("sequence")
    assert str(frame.loc["a", "camera"]) == "cam1"
    assert str(frame.loc["b", "camera"]) == ""


def test_a_draft_carries_the_camera_to_its_row(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    out_path = _track_parquet(ds, "s")

    TracksRowDraft(
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="s",
        out_path=out_path,
        table_digest=values_digest(out_path),
        output_digest=file_digest(out_path),
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="cam1",
    ).write(ds)

    assert str(read_tracks_index(ds).iloc[0]["camera"]) == "cam1"


def test_an_index_without_the_camera_column_reads_blank_and_a_read_leaves_it(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    _camera_row(ds, "old", "")
    path = tracks_index_path(ds)
    older = pd.read_csv(path, dtype=str, keep_default_na=False)
    older.drop(columns=["camera"]).to_csv(path, index=False)
    before = path.read_bytes()
    assert "camera" not in path.read_text().splitlines()[0].split(",")

    assert str(read_tracks_index(ds).iloc[0]["camera"]) == ""
    assert path.read_bytes() == before

    _camera_row(ds, "new", "cam1")
    assert path.read_text().splitlines()[0].split(",") == TRACKS_INDEX_COLUMNS
    frame = read_tracks_index(ds).set_index("sequence")
    assert str(frame.loc["old", "camera"]) == ""
    assert str(frame.loc["new", "camera"]) == "cam1"


def test_two_rows_that_differ_only_in_camera_share_one_key(tmp_path: Path) -> None:
    """The cell is outside ``dedup_keys``, so the later row replaces the earlier."""
    ds = _dataset(tmp_path)

    _camera_row(ds, "s", "cam0", source_md5="1")
    _camera_row(ds, "s", "cam1", source_md5="2")

    index = read_tracks_index(ds)
    assert list(index["camera"]) == ["cam1"]
    assert list(index["source_md5"]) == ["2"]


def test_a_batch_names_one_row_for_two_drafts_that_differ_only_in_camera(
    tmp_path: Path,
) -> None:
    ds = _dataset(tmp_path)
    first = dataclasses.replace(_draft(ds, "a"), camera="cam0")
    second = dataclasses.replace(_draft(ds, "a"), camera="cam1")

    _ = write_tracks_rows(ds, [first, second])

    assert list(read_tracks_index(ds)["camera"]) == ["cam1"]


def test_the_composition_of_a_row_is_the_same_with_and_without_a_camera(
    tmp_path: Path,
) -> None:
    run_id = "convert-x.0.1-aaaaaaaaaa"
    plain, camera = _dataset(tmp_path / "plain"), _dataset(tmp_path / "camera")
    for ds, name in ((plain, ""), (camera, "cam1")):
        _camera_row(ds, "s", name)

    assert tracks_compositions(camera, (run_id,)) == tracks_compositions(
        plain, (run_id,)
    )
    assert tracks_compositions(plain, (run_id,)) != {}


# --- Rows of storage `source` -------------------------------------------------

_SOURCE_COLUMNS = ("storage", "table_columns", "source_companions", "converter_params")

_COLUMNS_CELL = (
    '[["frame","integer","int64"],["id","string","string"],["X","floating","double"]]'
)
_COMPANIONS_CELL = '[{"name":"a.parquet","md5":"1"},{"name":"b.parquet","md5":"2"}]'


def test_the_four_source_columns_end_the_schema() -> None:
    assert tuple(TRACKS_INDEX_COLUMNS[-4:]) == _SOURCE_COLUMNS


def test_each_source_cell_is_spelled_one_way_and_reads_back() -> None:
    columns = (
        FooterColumn("frame", "integer", "int64"),
        FooterColumn("id", "string", "string"),
        FooterColumn("X", "floating", "double"),
    )
    companions = (SourceCompanion("b.parquet", "2"), SourceCompanion("a.parquet", "1"))

    assert storage_cell("source") == "source"
    assert storage_cell("table") == ""
    assert read_storage("source") == "source"
    assert read_storage("") == "table"
    assert table_columns_cell(columns) == _COLUMNS_CELL
    assert read_table_columns(_COLUMNS_CELL) == columns
    assert read_table_columns("") == ()
    assert source_companions_cell(companions) == _COMPANIONS_CELL
    assert read_source_companions(_COMPANIONS_CELL) == (companions[1], companions[0])
    assert source_companions_cell(()) == ""
    assert read_source_companions("") == ()
    assert converter_params_cell({"strict_schema": True}) == '{"strict_schema":true}'
    assert converter_params_cell({"b": 1, "a": None}) == '{"a":null,"b":1}'
    assert read_converter_params('{"strict_schema":true}') == {"strict_schema": True}
    assert converter_params_cell({}) == ""
    assert read_converter_params("") == {}


@pytest.mark.parametrize(
    ("reader", "column", "cell"),
    [
        (read_storage, "storage", "sorce"),
        (read_storage, "storage", "table"),
        (read_table_columns, "table_columns", "not json"),
        (read_table_columns, "table_columns", '{"frame":"int64"}'),
        (read_table_columns, "table_columns", '[["frame","integer"]]'),
        (read_table_columns, "table_columns", '[["frame","whole","int64"]]'),
        (read_source_companions, "source_companions", "not json"),
        (read_source_companions, "source_companions", '[{"name":"a"}]'),
        (read_source_companions, "source_companions", '[{"name":"","md5":"1"}]'),
        (read_converter_params, "converter_params", "not json"),
        (read_converter_params, "converter_params", "[1]"),
    ],
)
def test_a_source_cell_that_does_not_parse_is_refused_by_column(
    reader: Callable[[object], object], column: str, cell: str
) -> None:
    with pytest.raises(ValueError, match=f"{column} cell"):
        _ = reader(cell)


def test_only_a_row_of_storage_source_is_a_source_row() -> None:
    assert is_source_row({"storage": "source"})
    assert not is_source_row({"storage": ""})
    assert not is_source_row({"abs_path": "x"})


def test_a_source_row_accepts_an_absolute_path_without_a_file(tmp_path: Path) -> None:
    def row(storage: str) -> TracksIndexRow:
        return TracksIndexRow(
            abs_path=tmp_path / "absent.parquet",
            run_id="convert-x.0.1-aaaaaaaaaa",
            group="",
            sequence="s",
            producer="convert-x",
            std_format="trex_v1",
            storage=storage,
        )

    assert row("source").abs_path == tmp_path / "absent.parquet"
    with pytest.raises(FileNotFoundError, match="does not exist"):
        _ = row("")


def test_an_index_without_the_source_columns_reads_them_blank_and_keeps_its_cells(
    tmp_path: Path,
) -> None:
    ds, _raw = converted_sleap_entries(tmp_path / "ds", ["a"])
    path = tracks_index_path(ds)
    older = pd.read_csv(path, dtype=str, keep_default_na=False)
    older = older.drop(columns=list(_SOURCE_COLUMNS), errors="ignore")
    older.to_csv(path, index=False)

    read = read_tracks_index(ds)
    assert [str(read.iloc[0][column]) for column in _SOURCE_COLUMNS] == [""] * 4
    _ = _track_parquet(ds, "added")
    write_tracks_row(
        ds,
        run_id="convert-x.0.1-aaaaaaaaaa",
        group="",
        sequence="added",
        out_path=ds.get_root("tracks") / "added.parquet",
        producer="convert-x",
        std_format="trex_v1",
        n_rows=40,
        carries_tracklets=None,
        camera="",
    )

    written = pd.read_csv(path, dtype=str, keep_default_na=False)
    assert list(written[list(_SOURCE_COLUMNS)].iloc[0]) == [""] * 4
    pd.testing.assert_frame_equal(written[older.columns.tolist()].iloc[:1], older)


@pytest.mark.parametrize("file_beside", [False, True])
def test_indexing_a_variant_with_source_rows_is_refused_and_writes_nothing(
    tmp_path: Path, file_beside: bool
) -> None:
    ds, _raw = converted_sleap_entries(tmp_path / "ds", ["a"])
    row = read_tracks_index(ds).iloc[0]
    table = ds.resolve_path(str(row["abs_path"]))
    bytes_before = table.read_bytes()
    as_source_rows(ds)
    if file_beside:
        _ = table.write_bytes(bytes_before)
    index_before = tracks_index_path(ds).read_bytes()

    with pytest.raises(ValueError, match="record the inputs"):
        _ = index_tracks_variant(
            ds,
            str(row["run_id"]),
            std_format=str(row["std_format"]),
            carries_tracklets=None,
        )

    assert tracks_index_path(ds).read_bytes() == index_before


_STORED: Final = StoredTable(REPO_ROOT / "pyproject.toml")
"""A stored table whose file exists."""
_ON_READ: Final = ConvertedOnRead(
    path=Path("absent.parquet"),
    entry=("g", "a"),
    variant="convert-trex_npz.0.2-aaaaaaaaaa",
    source=Path("absent.npz"),
    n_rows=1,
    table_columns="",
    table_digest="",
)


@pytest.mark.parametrize(
    ("table", "store", "done"),
    [
        pytest.param(_STORED, "table", True, id="stored-table"),
        pytest.param(_STORED, "source", True, id="stored-source"),
        pytest.param(_STORED, None, True, id="stored-unset"),
        pytest.param(_ON_READ, "table", False, id="source-table"),
        pytest.param(_ON_READ, "source", True, id="source-source"),
        pytest.param(_ON_READ, None, True, id="source-unset"),
    ],
)
def test_a_current_entry_is_done_by_the_storage_asked_for(
    table: TableReference, store: TrackStorage | None, done: bool
) -> None:
    assert conversion_is_done(table, store, current=True) is done
    assert conversion_is_done(table, store, current=False) is False


@pytest.mark.parametrize("store", ["table", "source", None])
def test_an_entry_without_a_table_is_not_done(store: TrackStorage | None) -> None:
    absent = StoredTable(Path("absent.parquet"))

    assert not conversion_is_done(None, store, current=True)
    assert not conversion_is_done(absent, store, current=True)


@pytest.mark.parametrize(
    ("table", "store", "written"),
    [
        pytest.param(None, None, "table", id="no-row"),
        pytest.param(None, "source", "source", id="no-row-source"),
        pytest.param(_STORED, None, "table", id="stored"),
        pytest.param(_STORED, "source", "source", id="stored-source"),
        pytest.param(_ON_READ, None, "source", id="source"),
        pytest.param(_ON_READ, "table", "table", id="source-table"),
    ],
)
def test_a_conversion_writes_the_storage_asked_for_or_that_of_the_row(
    table: TableReference | None,
    store: TrackStorage | None,
    written: TrackStorage,
) -> None:
    assert storage_to_write(table, store) == written


def test_a_source_row_gives_its_reference_from_its_cells_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = converted_source(tmp_path / "ds")
    as_source_rows(ds)
    rows = index_records(tracks_rows(ds))
    for row in rows:
        ds.resolve_path(row["source_abs_path"]).unlink()
    ensure_track_converters_registered()
    monkeypatch.delitem(TRACK_CONVERTERS, "trex_npz")

    assert row_tables(ds, rows) == [
        ConvertedOnRead(
            path=ds.resolve_path(row["abs_path"]),
            entry=(row["group"], row["sequence"]),
            variant=row["run_id"],
            source=ds.resolve_path(row["source_abs_path"]),
            n_rows=int(row["n_rows"]),
            table_columns=row["table_columns"],
            table_digest=row["table_digest"],
        )
        for row in rows
    ]


def test_a_raw_file_that_cannot_be_examined_still_gives_its_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = converted_source(tmp_path / "ds")
    as_source_rows(ds)
    rows = index_records(tracks_rows(ds))
    refuse_raw_files(ds, monkeypatch)
    tables = row_tables(ds, rows)

    # The recorded cell under the dataset, whatever the working directory is.
    assert [table.source for table in tables if isinstance(table, ConvertedOnRead)] == [
        ds.base_dir / row["source_abs_path"] for row in rows
    ]


def test_a_refused_raw_file_is_named_through_the_path_map(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = converted_source(tmp_path / "ds")
    as_source_rows(ds)
    offline, mounted, unmapped = (
        tmp_path / name for name in ("offline", "mounted", "unmapped")
    )
    rows = index_records(tracks_rows(ds))
    rows[0]["source_abs_path"] = str(offline / "a.npz")
    rows[1]["source_abs_path"] = str(unmapped / "b.npz")
    ds.remap_roots({str(offline): str(mounted)})
    exists = Path.exists

    def refused(path: Path, *, follow_symlinks: bool = True) -> bool:
        if path.is_relative_to(offline) or path.is_relative_to(unmapped):
            raise OSError("the share is offline")
        return exists(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, "exists", refused)
    tables = row_tables(ds, rows)

    assert [table.source for table in tables if isinstance(table, ConvertedOnRead)] == [
        mounted / "a.npz",
        unmapped / "b.npz",
    ]


NARROWED: Final = [
    pytest.param(("group", "sequence"), id="entries"),
    pytest.param(("run_id", "group", "sequence"), id="runs"),
    pytest.param(("group", "sequence", "source_abs_path"), id="sources"),
    pytest.param(("run_id", "group", "sequence", "consumed_composition"), id="facts"),
]
"""The columns that the callers that narrow a tracks frame select."""


@pytest.mark.parametrize("columns", NARROWED)
def test_a_narrowed_frame_names_the_tables_of_the_whole_one(
    tmp_path: Path, columns: tuple[str, ...]
) -> None:
    ds = converted_source(tmp_path / "ds")
    as_source_rows(ds, entries=CONVERTED_ENTRIES[:1])
    expected = row_tables(ds, index_records(tracks_rows(ds)))

    for frame in (tracks_rows(ds), read_tracks_index(ds)):
        narrowed = rows_with_tables(frame, *columns)

        assert narrowed.columns.is_unique
        assert set(columns) <= set(narrowed.columns)
        assert row_tables(ds, index_records(narrowed)) == expected


def test_a_narrowed_frame_keeps_the_link_of_a_linked_source_row(
    tmp_path: Path,
) -> None:
    source = converted_source(tmp_path / "source")
    as_source_rows(source)
    copy = copy_of(source, tmp_path / "copy")

    narrowed = rows_with_tables(tracks_rows(copy), "group", "sequence")
    tables = row_tables(copy, index_records(narrowed))

    assert [
        (type(table), table.link)
        for table in tables
        if isinstance(table, ConvertedOnRead)
    ] == [(ConvertedOnRead, f"source-{source.uuid}")] * len(CONVERTED_ENTRIES)


@pytest.mark.parametrize("column", ["storage", "table_columns", "abs_path"])
def test_a_frame_without_a_needed_column_is_not_narrowed(
    tmp_path: Path, column: str
) -> None:
    ds = converted_source(tmp_path / "ds")

    with pytest.raises(KeyError, match=column):
        _ = rows_with_tables(tracks_rows(ds).drop(columns=column), "group")
