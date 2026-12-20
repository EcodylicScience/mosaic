"""A deciding reader takes a root's compositions from the root's verified index.

``<root>/sequences.csv`` of ``tracks_raw``, ``media_raw`` and ``labels_raw`` has no
generation record: a hook or a coordinator writes it after its index. A reader that
decides takes a root's compositions from that root's ``index.csv`` through the
verified view, so a file that is stale or absent changes no answer. The files stay
written for display and for ``if_changed``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Final, get_args

import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import sequence_index as sequence_index_module
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.composition import SequenceComposition
from mosaic.core.pipeline.convert_ops import ConvertTracksParams
from mosaic.core.pipeline.graph.conversion_remainder import conversion_remainder
from mosaic.core.pipeline.index import (
    FeatureIndexRow,
    drifted_entries,
    feature_index,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    IndexBuild,
    forget_pending,
    hold_pending,
    read_index_frame,
    write_index_file,
)
from mosaic.core.pipeline.media_index import (
    frame_from_rows,
    media_raw_compositions,
    read_media_index,
)
from mosaic.core.pipeline.provenance import reached_by
from mosaic.core.pipeline.raw_companions import CompanionRecord
from mosaic.core.pipeline.rows_file import Append, frame_cells
from mosaic.core.pipeline.sequence_index import (
    SourceRoot,
    composed_compositions,
    encode_entry_composition,
    media_compositions_for,
    read_sequence_index,
    recorded_compositions,
    sequence_index_path,
    write_sequence_compositions,
)
from mosaic.core.pipeline.tracks_index import (
    consumed_compositions_for,
    read_tracks_index,
)
from mosaic.core.pipeline.tracks_raw_index import (
    labels_raw_compositions,
    rebuild_tracks_raw_compositions,
    tracks_raw_compositions,
)
from tests.helpers import (
    CONVERTED_ENTRIES,
    SOURCE_ENTRIES,
    add_feature_run,
    add_tracks_raw_file,
    converted_source,
    labelled_source,
    make_dataset,
    move_raw_composition,
    raw_row_cells,
    raw_source,
    record_consumption,
)

RAW_ROOTS: Final[tuple[SourceRoot, ...]] = get_args(SourceRoot)
STAMP: Final = "2026-12-01T10:00:00+00:00"
STALE: Final = SequenceComposition(digest="stale", member_count=1)
Stale = Callable[[Dataset], None]
Composer = Callable[[list[dict[str, str]]], dict[tuple[str, str], SequenceComposition]]

Entry = tuple[str, str]


def file_values(ds: Dataset, root: SourceRoot) -> dict[Entry, tuple[str, int]]:
    """The digest and member count of each sequence of *root*'s file, without blanks."""
    frame = read_sequence_index(ds, root)
    return {
        (str(group), str(sequence)): (str(digest), int(str(count)))
        for group, sequence, digest, count in zip(
            frame["group"],
            frame["sequence"],
            frame["composition"],
            frame["member_count"],
            strict=True,
        )
        if str(digest)
    }


def files_hold(ds: Dataset) -> dict[Entry, dict[str, str]]:
    """What the three files hold, as :func:`recorded_compositions` returns it."""
    found: dict[Entry, dict[str, str]] = {}
    for root in RAW_ROOTS:
        for entry, (digest, _count) in file_values(ds, root).items():
            found.setdefault(entry, {})[root] = digest
    return found


def become_absent(ds: Dataset) -> None:
    for root in RAW_ROOTS:
        sequence_index_path(ds, root).unlink(missing_ok=True)


def become_stale(ds: Dataset) -> None:
    for root in RAW_ROOTS:
        keys = file_values(ds, root)
        if keys:
            _ = write_sequence_compositions(
                ds, root, compositions={entry: STALE for entry in keys}
            )


stale_files = pytest.mark.parametrize(
    "go_stale", [become_stale, become_absent], ids=["stale", "absent"]
)
"""Runs a test once with every file stale and once with every file absent."""


def rewrite_index(ds: Dataset, root: SourceRoot, frame: pd.DataFrame) -> None:
    """Commit *frame* as the whole of *root*'s index, as a writer would."""
    write_index_file(
        ds.get_root(root) / "index.csv",
        lambda _base: IndexBuild(frame, None),
        dataset_dir=ds.base_dir,
    )


def move_index(ds: Dataset, root: SourceRoot, entry: Entry) -> None:
    """Change the identity of *entry*'s files in *root*'s index, but not its file.

    The file of *root* is left as it was, so it holds the composition from before.
    """
    held = sequence_index_path(ds, root).read_bytes()
    move_raw_composition(ds, root, [entry])
    assert sequence_index_path(ds, root).read_bytes() == held


def rich_raw_rows() -> list[dict[str, str]]:
    """Raw rows of the shapes a composition treats apart.

    A companion beside its source, a companion and a source without a digest, two
    files of one sequence, and a file that names no sequence.
    """
    return [
        raw_row_cells(
            "g/s1/a.npy",
            sequence="s1",
            md5="m1",
            companions=[CompanionRecord("a.mat", 3, STAMP, "c1")],
        ),
        raw_row_cells(
            "g/s2/b.npy",
            sequence="s2",
            md5="m2",
            companions=[CompanionRecord("b.mat", 3, STAMP, "")],
        ),
        raw_row_cells("g/s3/c.npy", sequence="s3", md5="m3"),
        raw_row_cells("g/s3/d.npy", sequence="s3", md5="m4"),
        raw_row_cells("g/s4/e.npy", sequence="s4", md5=""),
        raw_row_cells("g/f.npy", sequence="", md5="m5"),
    ]


def rich_media_rows(ds: Dataset) -> list[dict[str, object]]:
    """Media rows of the shapes a composition treats apart.

    Two cameras of one sequence, a row without a video identity, and a row that names
    no sequence.
    """
    base = dict(read_media_index(ds.get_root("media_raw") / "index.csv")[0])

    def row(sequence: str, **cells: object) -> dict[str, object]:
        return {**base, "group": "g", "sequence": sequence, **cells}

    return [
        row("s1", camera="", video_order="1", video_uuid="u1"),
        row("s1", camera="c2", video_order="2", video_uuid="u2"),
        row("s2", video_order="1", video_uuid=""),
        row("", video_order="1", video_uuid="u3"),
    ]


def rich_dataset(base: Path) -> Dataset:
    """A dataset whose three raw indexes hold the shapes of :func:`rich_raw_rows`.

    Each file is written by the root's own writer from the rows on disk.
    """
    ds = raw_source(base)
    rewrite_index(ds, "media_raw", frame_from_rows(rich_media_rows(ds)))
    for root in ("tracks_raw", "labels_raw"):
        rewrite_index(ds, root, pd.DataFrame(rich_raw_rows(), dtype=object).fillna(""))
    for root in RAW_ROOTS:
        _ = ds.rebuild_sequence_index(root)
    return ds


@pytest.mark.parametrize("root", RAW_ROOTS)
def test_a_current_file_holds_what_the_index_composes(
    tmp_path: Path, root: SourceRoot
) -> None:
    ds = rich_dataset(tmp_path / "ds")
    held = read_sequence_index(ds, root)
    assert (held["composition"] == "").any(), "a sequence whose composition is blank"
    if root == "media_raw":
        assert (held["sequence"] == "").any(), "a row that names no sequence"
    else:
        assert not (held["sequence"] == "").any()

    assert recorded_compositions(ds) == files_hold(ds)


def test_the_hook_of_the_raw_tracks_index_writes_what_the_index_composes(
    tmp_path: Path,
) -> None:
    ds = rich_dataset(tmp_path / "ds")
    sequence_index_path(ds, "tracks_raw").unlink()

    rebuild_tracks_raw_compositions(
        ds.base_dir, ds.get_root("tracks_raw") / "index.csv", ""
    )

    assert recorded_compositions(ds) == files_hold(ds)
    composed = tracks_raw_compositions(
        frame_cells(read_index_frame(ds.get_root("tracks_raw") / "index.csv"))
    )
    assert {
        entry: found.digest for entry, found in composed.items() if found.digest
    } == {entry: digest for entry, (digest, _) in file_values(ds, "tracks_raw").items()}


@stale_files
def test_a_stale_file_changes_no_recorded_composition(
    tmp_path: Path, go_stale: Stale
) -> None:
    ds = rich_dataset(tmp_path / "ds")
    verified = recorded_compositions(ds)
    assert {root for roots in verified.values() for root in roots} == set(RAW_ROOTS)

    go_stale(ds)

    assert recorded_compositions(ds) == verified


@stale_files
def test_the_media_compositions_follow_the_verified_index(
    tmp_path: Path, go_stale: Stale
) -> None:
    ds = raw_source(tmp_path / "ds")
    verified = media_compositions_for(ds, SOURCE_ENTRIES)
    assert all(verified.values()) and len(verified) == len(SOURCE_ENTRIES)

    go_stale(ds)

    assert media_compositions_for(ds, SOURCE_ENTRIES) == verified


@pytest.mark.parametrize("root", RAW_ROOTS)
def test_a_moved_index_moves_the_composition_its_file_has_not_caught_up_with(
    tmp_path: Path, root: SourceRoot
) -> None:
    ds = raw_source(tmp_path / "ds")
    before = recorded_compositions(ds)

    move_index(ds, root, SOURCE_ENTRIES[0])

    after = recorded_compositions(ds)
    assert after[SOURCE_ENTRIES[0]][root] != before[SOURCE_ENTRIES[0]][root]
    assert after[SOURCE_ENTRIES[1]] == before[SOURCE_ENTRIES[1]]


def conversion_is_current(ds: Dataset, group: str, sequence: str) -> bool:
    """Whether converting the raw file of an entry skips it as current.

    The file is converted with no facts read for a run, so the conversion judges the
    entry's table against the compositions it composes itself.
    """
    (row,) = [
        row
        for row in ds.read_tracks_raw_index()
        if (row["group"], row["sequence"]) == (group, sequence)
    ]
    outcome = ds.convert_track_file(pd.Series(row), {}, overwrite=False)
    return (group, sequence) in outcome.current


def converted(base: Path) -> tuple[Dataset, str]:
    ds = converted_source(base)
    (variant,) = set(read_tracks_index(ds)["run_id"])
    return ds, variant


@stale_files
def test_a_conversion_is_current_without_facts_when_only_its_file_is_stale(
    tmp_path: Path, go_stale: Stale
) -> None:
    ds, _ = converted(tmp_path / "ds")
    assert conversion_is_current(ds, "g", "a")

    go_stale(ds)

    assert conversion_is_current(ds, "g", "a")


def test_a_conversion_is_stale_without_facts_when_only_the_index_moved(
    tmp_path: Path,
) -> None:
    ds, _ = converted(tmp_path / "ds")

    move_index(ds, "tracks_raw", ("g", "a"))

    assert not conversion_is_current(ds, "g", "a")
    assert conversion_is_current(ds, "g", "b")


@stale_files
def test_the_conversion_remainder_holds_no_entry_when_only_its_file_is_stale(
    tmp_path: Path, go_stale: Stale
) -> None:
    ds, variant = converted(tmp_path / "ds")
    params = ConvertTracksParams(source_format="trex_npz")
    assert conversion_remainder(ds, params, variant).missing == frozenset()

    go_stale(ds)

    assert conversion_remainder(ds, params, variant).missing == frozenset()


def test_the_conversion_remainder_names_the_entry_whose_index_moved(
    tmp_path: Path,
) -> None:
    ds, variant = converted(tmp_path / "ds")
    params = ConvertTracksParams(source_format="trex_npz")

    move_index(ds, "tracks_raw", ("g", "a"))

    assert conversion_remainder(ds, params, variant).missing == frozenset({("g", "a")})


STORAGE: Final = "reader"
RUN: Final = "reader-run-1"


def record_feature_run(ds: Dataset, root: SourceRoot) -> None:
    """A finished run that recorded *root*'s composition of each source entry."""
    recorded = recorded_compositions(ds)
    run_root = feature_run_root(ds, STORAGE, RUN)
    run_root.mkdir(parents=True)
    _ = (run_root / "params.json").write_text("{}", encoding="utf-8")
    rows: list[FeatureIndexRow] = []
    for group, sequence in SOURCE_ENTRIES:
        output = run_root / f"{sequence}.parquet"
        _ = output.write_bytes(sequence.encode())
        rows.append(
            FeatureIndexRow(
                run_id=RUN,
                feature=STORAGE,
                version="0.1",
                group=group,
                sequence=sequence,
                abs_path=Path(ds.relative_to_root(output)),
                params_hash="hash",
                n_rows=1,
                consumed_roots=root,
                consumed_composition=encode_entry_composition(
                    recorded[(group, sequence)], [root]
                ),
            )
        )
    index = feature_index(feature_index_path(ds, STORAGE))
    index.append(rows)
    index.mark_finished(RUN)


@pytest.mark.parametrize("root", RAW_ROOTS)
@stale_files
def test_no_entry_drifts_when_only_the_file_of_its_root_is_stale(
    tmp_path: Path, root: SourceRoot, go_stale: Stale
) -> None:
    ds = raw_source(tmp_path / "ds")
    record_feature_run(ds, root)
    assert drifted_entries(ds, STORAGE, RUN, None) == ()

    go_stale(ds)

    assert drifted_entries(ds, STORAGE, RUN, None) == ()


@pytest.mark.parametrize("root", RAW_ROOTS)
def test_the_entry_whose_index_moved_drifts_while_its_file_is_stale(
    tmp_path: Path, root: SourceRoot
) -> None:
    ds = raw_source(tmp_path / "ds")
    record_feature_run(ds, root)

    move_index(ds, root, SOURCE_ENTRIES[0])

    assert drifted_entries(ds, STORAGE, RUN, None) == (SOURCE_ENTRIES[0],)


def partial_copy(tmp_path: Path) -> tuple[Dataset, Dataset]:
    """A source whose first sequence holds two raw files, and a copy of one of them."""
    source = raw_source(tmp_path / "source")
    add_tracks_raw_file(source, SOURCE_ENTRIES[0], "s1.h5", "sleap_h5", "*.h5")
    copy = make_dataset(tmp_path / "copy")
    _ = copy.add_link(DatasetLink(id="source", path="../source"))
    written = copy.adopt_tracks_raw_rows(
        source, entries={SOURCE_ENTRIES[0]}, src_format="trex_npz"
    )
    assert written == 1
    return source, copy


def test_an_adoption_of_part_of_a_sequence_records_the_composition_of_the_copy(
    tmp_path: Path,
) -> None:
    source, copy = partial_copy(tmp_path)

    kept = tracks_raw_compositions(copy.read_tracks_raw_index())[SOURCE_ENTRIES[0]]
    whole = tracks_raw_compositions(source.read_tracks_raw_index())[SOURCE_ENTRIES[0]]
    assert (kept.member_count, whole.member_count) == (1, 2)
    assert file_values(copy, "tracks_raw") == {
        SOURCE_ENTRIES[0]: (kept.digest, kept.member_count)
    }
    assert recorded_compositions(copy) == {
        SOURCE_ENTRIES[0]: {"tracks_raw": kept.digest}
    }


def test_the_files_stay_written_after_an_adoption(tmp_path: Path) -> None:
    source = raw_source(tmp_path / "source")
    copy = make_dataset(tmp_path / "copy")
    _ = copy.add_link(DatasetLink(id="source", path="../source"))

    _ = copy.adopt_raw_rows(source)

    for root in RAW_ROOTS:
        assert sequence_index_path(copy, root).exists(), root
        assert file_values(copy, root) == file_values(source, root), root
    assert recorded_compositions(copy) == files_hold(copy) == files_hold(source)


def test_the_files_stay_written_after_a_scan(tmp_path: Path) -> None:
    ds = raw_source(tmp_path / "ds")

    for root in RAW_ROOTS:
        assert file_values(ds, root), root
    assert recorded_compositions(ds) == files_hold(ds)


def test_the_writers_keep_the_blank_digests_that_the_reader_drops(
    tmp_path: Path,
) -> None:
    ds = rich_dataset(tmp_path / "ds")
    composers: dict[SourceRoot, Composer] = {
        "media_raw": media_raw_compositions,
        "tracks_raw": tracks_raw_compositions,
        "labels_raw": labels_raw_compositions,
    }

    for root, compose in composers.items():
        every = compose(frame_cells(read_index_frame(ds.get_root(root) / "index.csv")))
        assert any(not found.digest for found in every.values()), root
        assert composed_compositions(ds, root) == {
            entry: found for entry, found in sorted(every.items()) if found.digest
        }, root


@pytest.fixture
def composed_roots(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The root of each call that composes a source root, in order."""
    calls: list[str] = []
    composed = sequence_index_module.composed_compositions

    def counted(
        ds: Dataset, root: SourceRoot
    ) -> dict[tuple[str, str], SequenceComposition]:
        calls.append(root)
        return composed(ds, root)

    monkeypatch.setattr(sequence_index_module, "composed_compositions", counted)
    return calls


def test_a_walk_of_the_tracks_and_features_that_read_a_root_composes_each_root_once(
    tmp_path: Path, composed_roots: list[str]
) -> None:
    ds = converted_source(tmp_path / "ds")
    _ = add_feature_run(ds, "reader", "reader-run", CONVERTED_ENTRIES)
    record_consumption(ds, "reader", "tracks_raw")
    composed_roots.clear()

    reached = reached_by(ds, CONVERTED_ENTRIES, "tracks_raw")

    rows = Counter(str(kind) for kind in reached["kind"])
    assert rows["tracks"] == rows["features"] == len(CONVERTED_ENTRIES)
    assert sorted(composed_roots) == sorted(RAW_ROOTS)


def test_a_walk_of_the_labels_that_read_a_root_composes_each_root_once(
    tmp_path: Path, composed_roots: list[str]
) -> None:
    ds = labelled_source(tmp_path / "ds")
    composed_roots.clear()

    reached = reached_by(ds, SOURCE_ENTRIES, "labels_raw")

    assert Counter(str(kind) for kind in reached["kind"])["labels"] == len(
        SOURCE_ENTRIES
    )
    assert sorted(composed_roots) == sorted(RAW_ROOTS)


def test_a_read_of_one_root_composes_that_root_only(
    tmp_path: Path, composed_roots: list[str]
) -> None:
    ds = raw_source(tmp_path / "ds")
    entry = SOURCE_ENTRIES[0]
    composed_roots.clear()

    media = media_compositions_for(ds, [entry])

    assert media[entry]
    assert composed_roots == ["media_raw"]

    composed_roots.clear()

    consumed = consumed_compositions_for(ds, [(entry, ("tracks_raw",))])

    assert consumed[0]
    assert composed_roots == ["tracks_raw"]


def test_a_step_inside_an_attempt_composes_over_the_rows_it_holds_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = raw_source(tmp_path / "ds")
    entry = ("g", "s3")
    pending = raw_row_cells(
        "tracks_raw/g/s3/s3.npy", group="g", sequence="s3", md5="pending"
    )
    before = recorded_compositions(ds)
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, "array-1")
    forget_pending()
    index = (ds.get_root("tracks_raw") / "index.csv").relative_to(ds.base_dir)
    hold_pending(
        ds.base_dir,
        [Append(index=index.as_posix(), family="TracksRawRow", cells=(pending,))],
    )
    try:
        inside = recorded_compositions(ds)
    finally:
        forget_pending()

    assert entry not in before
    assert inside[entry] == {
        "tracks_raw": tracks_raw_compositions([pending])[entry].digest
    }
    assert {key: roots for key, roots in inside.items() if key != entry} == before
    assert recorded_compositions(ds) == before
