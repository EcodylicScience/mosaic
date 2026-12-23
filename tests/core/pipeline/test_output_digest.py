"""Each row of a family with an output records a digest of the output it names.

A holder that stalls between its build and its rename can rename its output over a
newer one at the same path. The row of each output therefore carries
``output_digest``: for a file the digest of its bytes, taken by the publisher from the
staged file before the rename, and for a directory the digest of its listing, each
file's relative path and size, which reads no frame. A path that rows a file it did not
write measures that file. A row without the column, written by an earlier release, is
read as it is and unchecked.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.file_digest import file_digest, output_digest
from mosaic.core.pipeline.index import feature_index, feature_index_path
from mosaic.core.pipeline.labels_index import read_labels_index, write_labels_row
from mosaic.core.pipeline.row_families import (
    CORE_ROW_MODULES,
    RowFamily,
    registered_families,
)
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.staged_tables import TableCommitter
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.pipeline.tracks_index import (
    read_tracks_index,
    tracks_index,
    tracks_index_path,
    write_tracks_row,
)
from mosaic.core.pipeline.upgrade_tracks import upgrade_trex_tables
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.tracking import register_ops
from mosaic.tracking.common.index import TrackerRunRowBase
from tests.helpers import (
    REPO_ROOT,
    rename_over_late,
    AsInputFeature,
    add_tracks_table,
    make_dataset,
    set_tracks_cell,
    staged_track_table,
    track_table,
    write_calms21_json,
)

TRACKER = "tracktor.0.1-bbbbbbbbbb"
"""A tracker's variant, whose rows read the media and record no raw source."""


class _Upstream(AsInputFeature):
    name = "digest-upstream"


@pytest.fixture
def late_rename(monkeypatch: pytest.MonkeyPatch) -> dict[Path, str]:
    """Make each parquet file another writer's the moment it is renamed into place."""
    return rename_over_late(monkeypatch, {".parquet"})


def _tracks_row(ds: Dataset, run_id: str, sequence: str) -> pd.Series:
    index = read_tracks_index(ds)
    (row,) = [
        row
        for _, row in index.iterrows()
        if row["sequence"] == sequence and row["run_id"] == run_id
    ]
    return row


class TestTheDigestOfAnOutput:
    def test_a_file_is_digested_by_its_bytes(self, tmp_path: Path) -> None:
        path = tmp_path / "table.parquet"
        _ = path.write_bytes(b"some bytes")

        assert output_digest(path) == file_digest(path)

    def test_a_file_of_other_bytes_has_another_digest(self, tmp_path: Path) -> None:
        path = tmp_path / "table.parquet"
        _ = path.write_bytes(b"some bytes")
        before = output_digest(path)

        _ = path.write_bytes(b"other bytes")

        assert output_digest(path) != before

    def test_a_directory_is_digested_by_the_path_and_size_of_each_file(
        self, tmp_path: Path
    ) -> None:
        frames = tmp_path / "frames"
        (frames / "sub").mkdir(parents=True)
        _ = (frames / "a.png").write_bytes(b"1234")
        _ = (frames / "sub" / "b.png").write_bytes(b"12")
        before = output_digest(frames)

        _ = (frames / "sub" / "b.png").write_bytes(b"123")
        grown = output_digest(frames)
        _ = (frames / "sub" / "b.png").write_bytes(b"12")
        (frames / "sub" / "b.png").rename(frames / "sub" / "c.png")
        renamed = output_digest(frames)

        assert grown != before
        assert renamed != before
        assert len({before, grown, renamed}) == 3

    def test_a_directory_digest_reads_no_file(self, tmp_path: Path) -> None:
        frames = tmp_path / "frames"
        frames.mkdir()
        _ = (frames / "a.png").write_bytes(b"1234")
        before = output_digest(frames)

        _ = (frames / "a.png").write_bytes(b"abcd")

        assert output_digest(frames) == before

    def test_a_directory_digest_is_the_same_wherever_the_directory_is(
        self, tmp_path: Path
    ) -> None:
        for name in ("one", "two"):
            (tmp_path / name / "frames").mkdir(parents=True)
            _ = (tmp_path / name / "frames" / "a.png").write_bytes(b"1234")

        assert output_digest(tmp_path / "one" / "frames") == output_digest(
            tmp_path / "two" / "frames"
        )

    def test_a_directory_digest_leaves_out_hidden_entries(self, tmp_path: Path) -> None:
        frames = tmp_path / "frames"
        frames.mkdir()
        _ = (frames / "a.png").write_bytes(b"1234")
        before = output_digest(frames)

        _ = (frames / ".mosaic-inflight").write_bytes(b"{}")
        (frames / ".hidden").mkdir()
        _ = (frames / ".hidden" / "x").write_bytes(b"x")

        assert output_digest(frames) == before


class TestATracksTableThatIsStaged:
    def test_its_row_records_the_digest_of_the_staged_bytes(
        self, tmp_path: Path
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        table = staged_track_table(ds, "s1", 1)
        staged_digest = file_digest(table.staged)

        committer = TableCommitter(ds, overwrite=False)
        _ = [*committer.add([table]), *committer.flush()]

        row = _tracks_row(ds, table.row.run_id, "s1")
        assert row["output_digest"] == staged_digest

    def test_the_committer_records_the_digest_its_worker_measured(
        self, tmp_path: Path
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        table = staged_track_table(ds, "s1", 1)
        measured = table.row.output_digest
        assert measured == file_digest(table.staged)
        _ = table.staged.write_bytes(table.staged.read_bytes() + b"\0")

        committer = TableCommitter(ds, overwrite=False)
        _ = [*committer.add([table]), *committer.flush()]

        row = _tracks_row(ds, table.row.run_id, "s1")
        assert row["output_digest"] == measured

    def test_a_late_rename_over_the_table_does_not_move_the_digest(
        self, tmp_path: Path, late_rename: dict[Path, str]
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        table = staged_track_table(ds, "s1", 1)
        staged_digest = file_digest(table.staged)
        committer = TableCommitter(ds, overwrite=False)

        _ = [*committer.add([table]), *committer.flush()]

        row = _tracks_row(ds, table.row.run_id, "s1")
        assert late_rename[table.row.out_path] == staged_digest
        assert file_digest(table.row.out_path) != staged_digest
        assert row["output_digest"] == staged_digest


class TestATracksTableRecordedByTheCaller:
    def test_a_row_for_a_file_it_did_not_write_measures_the_file(
        self, tmp_path: Path
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        out = tracks_variant_root(ds.get_root("tracks"), TRACKER) / "seq_a.parquet"
        _ = write_parquet_atomic(track_table("", "seq_a", n_rows=5), out)

        write_tracks_row(
            ds,
            run_id=TRACKER,
            group="",
            sequence="seq_a",
            out_path=out,
            producer="tracktor",
            std_format="mosaic_v1",
            n_rows=5,
            carries_tracklets=None,
            camera="",
        )

        assert _tracks_row(ds, TRACKER, "seq_a")["output_digest"] == file_digest(out)

    def test_a_row_records_the_digest_it_is_given(self, tmp_path: Path) -> None:
        ds = make_dataset(tmp_path / "ds")
        out = tracks_variant_root(ds.get_root("tracks"), TRACKER) / "seq_a.parquet"
        _ = write_parquet_atomic(track_table("", "seq_a", n_rows=5), out)

        write_tracks_row(
            ds,
            run_id=TRACKER,
            group="",
            sequence="seq_a",
            out_path=out,
            producer="tracktor",
            std_format="mosaic_v1",
            n_rows=5,
            carries_tracklets=None,
            output_digest="0123456789abcdef",
            camera="",
        )

        assert _tracks_row(ds, TRACKER, "seq_a")["output_digest"] == "0123456789abcdef"

    def test_a_table_written_again_records_a_new_digest(self, tmp_path: Path) -> None:
        ds = make_dataset(tmp_path / "ds")
        first = track_table("", "seq_a", n_rows=5)
        add_tracks_table(ds, TRACKER, first, consumed_source_roots=("media_raw",))
        before = str(_tracks_row(ds, TRACKER, "seq_a")["output_digest"])
        again = first.assign(X=first["X"] + 1.0)

        add_tracks_table(ds, TRACKER, again, consumed_source_roots=("media_raw",))

        after = str(_tracks_row(ds, TRACKER, "seq_a")["output_digest"])
        assert before
        assert after
        assert after != before

    def test_upgrade_tracks_writes_a_new_digest(
        self, tmp_path: Path, late_rename: dict[Path, str]
    ) -> None:
        ds = make_dataset(tmp_path / "ds", name="upgrade", save=False)
        legacy = "convert-trex_npz.0.1-aaaaaaaaaa"
        pixels = np.linspace(0.0, 100.0, 6)
        n = len(pixels)
        calibration = np.full(n, np.nan)
        calibration[0] = 0.25
        table = pd.DataFrame(
            {
                "frame": np.arange(n, dtype=np.int64),
                "time": np.arange(n, dtype=float) / 30.0,
                "id": np.zeros(n, dtype=np.int64),
                "group": [""] * n,
                "sequence": ["seq_a"] * n,
                "X": pixels * 0.25 + 5.0,
                "Y": pixels * 0.25 + 5.0,
                "X#wcentroid": pixels * 0.25,
                "Y#wcentroid": pixels * 0.25,
                "SPEED": pixels * 0.25,
                "poseX0": pixels,
                "poseY0": pixels,
                "cm_per_pixel": calibration,
            }
        )
        out = tracks_variant_root(ds.get_root("tracks"), legacy) / "seq_a.parquet"
        out.parent.mkdir(parents=True)
        table.to_parquet(out, index=False)
        write_tracks_row(
            ds,
            run_id=legacy,
            group="",
            sequence="seq_a",
            out_path=out,
            producer="convert-trex_npz",
            std_format="trex_v1",
            n_rows=n,
            consumed_source_roots=("tracks_raw",),
            carries_tracklets=None,
            camera="",
        )
        old_digest = str(_tracks_row(ds, legacy, "seq_a")["output_digest"])

        report = upgrade_trex_tables(ds, apply=True)

        assert len(report.upgraded) == 1
        upgraded = _tracks_row(ds, report.target_variant, "seq_a")
        written = ds.resolve_path(str(upgraded["abs_path"]))
        assert old_digest
        assert upgraded["output_digest"] != old_digest
        assert upgraded["output_digest"] == late_rename[written]


class TestAFeatureEntry:
    def test_its_row_records_the_digest_of_the_bytes_it_wrote(
        self, tmp_path: Path, late_rename: dict[Path, str]
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        add_tracks_table(ds, TRACKER, track_table("", "seq_a", n_rows=12))

        result = run_feature(ds, _Upstream(), tracks_run_id=TRACKER)

        rows = feature_index(feature_index_path(ds, result.feature)).read()
        (row,) = [row for _, row in rows.iterrows() if row["sequence"] == "seq_a"]
        written = ds.resolve_path(str(row["abs_path"]))
        assert late_rename[written]
        assert file_digest(written) != late_rename[written]
        assert row["output_digest"] == late_rename[written]

    def test_a_served_output_keeps_the_digest_its_row_recorded(
        self, tmp_path: Path
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        add_tracks_table(ds, TRACKER, track_table("", "seq_a", n_rows=12))
        result = run_feature(ds, _Upstream(), tracks_run_id=TRACKER)
        index = feature_index(feature_index_path(ds, result.feature))
        recorded = str(index.read().iloc[0]["output_digest"])
        written = ds.resolve_path(str(index.read().iloc[0]["abs_path"]))
        other = pd.read_parquet(written)
        other["X"] = other["X"] + 1000.0
        other.to_parquet(written, index=False)

        again = run_feature(ds, _Upstream(), tracks_run_id=TRACKER)

        assert again.run_id == result.run_id
        assert file_digest(written) != recorded
        assert str(index.read().iloc[0]["output_digest"]) == recorded


class TestAServedOutputWithoutADigest:
    def test_an_output_no_row_describes_is_measured_when_it_is_served(
        self, tmp_path: Path
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        add_tracks_table(ds, TRACKER, track_table("", "seq_a", n_rows=12))
        set_tracks_cell(ds, "table_digest", "")
        result = run_feature(ds, _Upstream(), tracks_run_id=TRACKER)
        path = feature_index_path(ds, result.feature)
        written = ds.resolve_path(str(feature_index(path).read().iloc[0]["abs_path"]))
        path.unlink()

        again = run_feature(ds, _Upstream(), tracks_run_id=TRACKER)

        (row,) = [row for _, row in feature_index(path).read().iterrows()]
        assert again.run_id == result.run_id
        assert row["output_digest"] == file_digest(written)

    def test_an_output_its_row_records_no_digest_for_is_measured_when_it_is_served(
        self, tmp_path: Path
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        add_tracks_table(ds, TRACKER, track_table("", "seq_a", n_rows=12))
        set_tracks_cell(ds, "table_digest", "")
        result = run_feature(ds, _Upstream(), tracks_run_id=TRACKER)
        path = feature_index_path(ds, result.feature)
        rows = pd.read_csv(path, keep_default_na=False, dtype=str)
        written = ds.resolve_path(str(rows.iloc[0]["abs_path"]))
        rows["output_digest"] = ""
        rows.to_csv(path, index=False)

        _ = run_feature(ds, _Upstream(), tracks_run_id=TRACKER)

        (row,) = [row for _, row in feature_index(path).read().iterrows()]
        assert row["output_digest"] == file_digest(written)


class TestALabelsTable:
    def test_a_saved_table_records_the_digest_of_the_bytes_it_staged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        staged = rename_over_late(monkeypatch, {".npz"})

        path = ds.save_id_labels("id_tags", "g", "s", {0: {"strain": "x"}})

        (row,) = [row for _, row in read_labels_index(ds, "id_tags").iterrows()]
        assert file_digest(path) != staged[path]
        assert row["output_digest"] == staged[path]

    def test_a_converted_table_records_the_digest_of_the_bytes_it_staged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ds = make_dataset(tmp_path / "ds", save=False, ensure_roots=False)
        uploads = tmp_path / "uploads"
        write_calms21_json(
            uploads / "a.json", {"annotator": {"task1/train/m1": 4}}, seed=3
        )
        ds.index_labels_raw([uploads], patterns=["*.json"], src_format="calms21_json")
        staged = rename_over_late(monkeypatch, {".npz"})

        ds.convert_all_labels(kind="behavior", source_format="calms21_json")
        by_name = {path.name: digest for path, digest in staged.items()}

        rows = read_labels_index(ds, "behavior")
        assert len(rows) == 1
        written = ds.resolve_path(str(rows.iloc[0]["abs_path"]))
        assert file_digest(written) != by_name[written.name]
        assert rows.iloc[0]["output_digest"] == by_name[written.name]

    def test_a_row_for_a_file_it_did_not_write_measures_the_file(
        self, tmp_path: Path
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        path = ds.get_root("labels") / "behavior" / "g__s.npz"
        path.parent.mkdir(parents=True)
        np.savez(path, frames=np.arange(3))

        write_labels_row(
            ds,
            run_id="",
            group="g",
            sequence="s",
            out_path=path,
            producer="authored",
            label_kind="behavior",
            n_frames=3,
        )

        (row,) = [row for _, row in read_labels_index(ds, "behavior").iterrows()]
        assert row["output_digest"] == file_digest(path)


class TestARowThatMoves:
    def test_a_restamped_run_keeps_the_digest_of_its_rows(self, tmp_path: Path) -> None:
        ds = make_dataset(tmp_path / "ds")
        add_tracks_table(ds, TRACKER, track_table("", "seq_a", n_rows=5))
        before = str(_tracks_row(ds, TRACKER, "seq_a")["output_digest"])
        moved = "tracktor.0.1-cccccccccc"

        count = tracks_index(tracks_index_path(ds)).remap_run_id(
            TRACKER,
            moved,
            path_rewrite=lambda stored: stored.replace(TRACKER, moved),
        )

        assert count == 1
        assert before
        assert _tracks_row(ds, moved, "seq_a")["output_digest"] == before


class TestARowWithoutTheColumn:
    def test_it_reads_as_unchecked_and_keeps_that_through_a_write(
        self, tmp_path: Path
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        add_tracks_table(ds, TRACKER, track_table("", "seq_a", n_rows=5))
        path = tracks_index_path(ds)
        legacy = pd.read_csv(path, keep_default_na=False, dtype=str).drop(
            columns=["output_digest"]
        )
        legacy.to_csv(path, index=False)

        assert str(_tracks_row(ds, TRACKER, "seq_a")["output_digest"]) == ""

        add_tracks_table(ds, TRACKER, track_table("", "seq_b", n_rows=5))

        assert str(_tracks_row(ds, TRACKER, "seq_a")["output_digest"]) == ""
        assert str(_tracks_row(ds, TRACKER, "seq_b")["output_digest"]) != ""


PUBLISHER_TESTS = {
    "FeatureIndexRow": "tests/core/pipeline/test_output_digest.py::"
    "test_its_row_records_the_digest_of_the_bytes_it_wrote",
    "TracksIndexRow": "tests/core/pipeline/test_output_digest.py::"
    "test_its_row_records_the_digest_of_the_staged_bytes",
    "LabelsIndexRow": "tests/core/pipeline/test_output_digest.py::"
    "test_a_converted_table_records_the_digest_of_the_bytes_it_staged",
    "MediaVariantRow": "tests/core/media/preprocess/test_preprocess_end_to_end.py::"
    "test_a_variant_row_records_the_digest_of_the_bytes_it_staged",
    "FramesIndexRow": "tests/tracking/frame_extraction/test_frame_extraction.py::"
    "test_an_extracted_frame_set_records_the_listing_digest_of_its_directory",
    "FrameSelectionRow": "tests/tracking/frame_extraction/test_select_frames.py::"
    "test_each_row_records_the_digest_of_the_selection_it_staged",
    "FramePredictionsRow": "tests/tracking/ops/test_predict_frames_op.py::"
    "test_each_row_records_the_digest_of_the_predictions_it_staged",
    "LmtRebuildIndexRow": "tests/tracking/ops/test_rebuild_lmt_events.py::"
    "test_each_row_records_the_listing_of_its_entry_directory",
    "ConversionIndexRow": "tests/tracking/trex/test_trex_conversion_cache.py::"
    "test_the_index_row_records_the_listing_digest_of_the_slot",
}
"""The test that proves each family's publisher records the digest of its output.

The four trackers' rows share one publisher, ``run_tracker``, whose test is named once
under ``TrackerRunRowBase``.
"""

TRACKER_TEST = (
    "tests/tracking/common/test_driver_rows.py::"
    "test_a_row_records_the_listing_digest_of_the_directory_it_names"
)


def _families_with_an_output() -> list[RowFamily[object]]:
    for module in CORE_ROW_MODULES:
        _ = __import__(module)
    register_ops()
    return [
        family
        for family in registered_families()
        if family.row_cls.__module__.startswith("mosaic.")
        and family.output_column is not None
    ]


def test_every_family_of_an_entry_declares_its_output() -> None:
    for module in CORE_ROW_MODULES:
        _ = __import__(module)
    register_ops()
    families = [
        family
        for family in registered_families()
        if family.row_cls.__module__.startswith("mosaic.") and family.per_entry
    ]

    assert families
    assert [family.name for family in families if family.output_column is None] == []


def test_every_family_that_declares_an_output_records_a_digest_of_it() -> None:
    families = _families_with_an_output()

    assert {family.name for family in families} >= {
        "FeatureIndexRow",
        "TracksIndexRow",
        "LabelsIndexRow",
        "MediaVariantRow",
        "FramesIndexRow",
        "FrameSelectionRow",
        "FramePredictionsRow",
        "LmtRebuildIndexRow",
        "TRexIndexRow",
        "SleapIndexRow",
        "LitposeIndexRow",
        "UltralyticsIndexRow",
    }
    for family in families:
        assert family.output_column in family.schema, family.name
        assert "output_digest" in family.schema, family.name


def test_every_family_that_records_a_digest_declares_its_output() -> None:
    for module in CORE_ROW_MODULES:
        _ = __import__(module)
    register_ops()

    recording = [
        family.name
        for family in registered_families()
        if family.row_cls.__module__.startswith("mosaic.")
        and "output_digest" in family.schema
        and family.output_column is None
    ]

    assert recording == []


def test_every_family_that_declares_an_output_names_the_test_of_its_publisher() -> None:
    for family in _families_with_an_output():
        target = PUBLISHER_TESTS.get(family.name)
        if target is None:
            assert issubclass(family.row_cls, TrackerRunRowBase), family.name
            target = TRACKER_TEST
        path, _, name = target.partition("::")
        assert f"def {name}(" in (REPO_ROOT / path).read_text(), target
