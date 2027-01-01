"""What a source scan reports when it drops or cannot place files.

A source's missing directory, a file source's listed files that a rule skips and
a file a group pattern misses are each a finding, not an empty index with exit
status 0: printed on stderr and returned for ``mosaic scan --json``.
"""

from __future__ import annotations

import errno
import os
import re
import shlex
import shutil
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core import dataset as dataset_module
from mosaic.core.annotations.projection import write_keypoint_set_revision

from mosaic.core.dataset import Dataset, MediaScanResult, new_dataset_manifest
from mosaic.core.entry import Entry
from mosaic.core.manifest import (
    LabelsScanSource,
    MediaScanSource,
    ScanSource,
    TracksScanSource,
)
from mosaic.core.media import imgstore_io
from mosaic.core.pipeline.clock_build import (
    ClockBuildReport,
    ClockCamera,
    build_entry_clocks,
)
from mosaic.core.pipeline.clock_index import read_entry_clocks
from mosaic.core.pipeline.scan_claim import ScanClaim
from mosaic.core.pipeline.tracks_raw_index import (
    CompanionRecord,
    CompanionRule,
    RawEntryNamedTwice,
    read_tracks_raw_index,
)
from mosaic.core.scan_findings import (
    FindingLog,
    ScanFinding,
    SourceAbsence,
    source_absence,
)
from tests.helpers import (
    clock_dataset,
    clock_files,
    clock_rows,
    declare_source,
    frame_times,
    frametimes_views,
    pose_frame,
    pose_object,
    pose_set,
    revision_file,
    sourced_stores,
    stores_dir,
    views_dir,
    write_clocked_store,
    write_store_chunk,
    write_trex_npz,
)

VideoWriter = Callable[..., None]


def make_dataset(tmp_path: Path) -> Dataset:
    manifest = new_dataset_manifest(name="findings", base_dir=tmp_path / "ds")
    return Dataset(manifest_path=manifest).load()


def touch(*paths: Path) -> None:
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        _ = path.write_bytes(b"\x00")


def tracks_names(dataset: Dataset) -> set[str]:
    return {Path(row["abs_path"]).name for row in dataset.read_tracks_raw_index()}


def labels_names(dataset: Dataset) -> set[str]:
    index = dataset.get_root("labels_raw") / "index.csv"
    return {Path(row["abs_path"]).name for row in read_tracks_raw_index(index)}


def groups(dataset: Dataset) -> dict[str, str]:
    return {
        Path(row["abs_path"]).name: row["group"]
        for row in dataset.read_tracks_raw_index()
    }


def problems(findings: tuple[ScanFinding, ...]) -> list[str]:
    return [finding.problem for finding in findings]


class TestAMissingPathIsReported:
    def test_a_dangling_link_names_the_source_and_its_path(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        dataset = make_dataset(tmp_path)
        link = tmp_path / "dangling"
        link.symlink_to(tmp_path / "nowhere" / "real")
        dataset.add_scan_source(
            TracksScanSource(id="s", path=str(link), patterns=("*.npy",))
        )

        scanned = dataset.scan_tracks()

        (finding,) = scanned.findings
        assert (finding.kind, finding.source, finding.problem) == (
            "tracks",
            "s",
            "path_missing",
        )
        assert finding.path == str(link)
        assert "link" in finding.message
        err = capsys.readouterr().err
        assert "'s'" in err
        assert str(link) in err

    def test_a_directory_that_never_existed_is_reported_for_labels_too(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        dataset = make_dataset(tmp_path)
        missing = tmp_path / "never"
        dataset.add_scan_source(
            LabelsScanSource(id="ann", path=str(missing), patterns=("*.csv",))
        )

        scanned = dataset.scan_labels()

        (finding,) = scanned.findings
        assert (finding.kind, finding.source, finding.problem) == (
            "labels",
            "ann",
            "path_missing",
        )
        assert finding.path == str(missing)
        assert str(missing) in capsys.readouterr().err

    def test_a_media_scan_reports_the_same_finding(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        dataset = make_dataset(tmp_path)
        missing = tmp_path / "unmounted"
        dataset.add_scan_source(MediaScanSource(id="nas", path=str(missing)))

        scanned = dataset.scan_media()

        (finding,) = scanned.findings
        assert (finding.kind, finding.source, finding.problem) == (
            "media",
            "nas",
            "path_missing",
        )
        assert finding.path == str(missing)
        assert str(missing) in capsys.readouterr().err

    def test_a_present_path_reports_nothing(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "raw"
        touch(folder / "a.npy")
        dataset.add_scan_source(
            TracksScanSource(id="s", path=str(folder), patterns=("*.npy",))
        )

        assert dataset.scan_tracks().findings == ()

    def test_a_missing_file_source_is_one_finding_not_one_per_file(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        dataset.add_scan_source(
            TracksScanSource(
                id="s", path=str(tmp_path / "never"), files=("a.npy", "b.npy")
            )
        )

        assert problems(dataset.scan_tracks().findings) == ["path_missing"]

    def test_a_listed_file_that_has_gone_is_a_finding(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "raw"
        touch(folder / "here.npy")
        dataset.add_scan_source(
            TracksScanSource(id="s", path=str(folder), files=("here.npy", "gone.npy"))
        )

        scanned = dataset.scan_tracks()

        (finding,) = scanned.findings
        assert finding.problem == "listed_file_missing"
        assert finding.path == str(folder / "gone.npy")
        assert tracks_names(dataset) == {"here.npy"}


class TestAMissingPathKeepsItsRows:
    """An unmounted share is not a decision to drop what was indexed from it."""

    def test_tracks_rows_survive_the_directory_vanishing_and_returning(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "raw"
        touch(folder / "a.npy", folder / "b.npy")
        dataset.add_scan_source(
            TracksScanSource(id="s", path=str(folder), patterns=("*.npy",))
        )
        _ = dataset.scan_tracks()
        away = tmp_path / "away"
        _ = folder.rename(away)

        gone = dataset.scan_tracks()

        assert tracks_names(dataset) == {"a.npy", "b.npy"}
        assert problems(gone.findings) == ["path_missing"]

        _ = away.rename(folder)
        back = dataset.scan_tracks()

        assert tracks_names(dataset) == {"a.npy", "b.npy"}
        assert back.findings == ()

    def test_a_dangling_link_keeps_the_rows_of_its_source(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path)
        real = tmp_path / "real"
        touch(real / "a.npy")
        link = tmp_path / "link"
        link.symlink_to(real)
        dataset.add_scan_source(
            TracksScanSource(id="s", path=str(link), patterns=("*.npy",))
        )
        _ = dataset.scan_tracks()
        away = tmp_path / "away"
        _ = real.rename(away)

        gone = dataset.scan_tracks()

        assert tracks_names(dataset) == {"a.npy"}
        assert problems(gone.findings) == ["path_missing"]

    def test_labels_rows_survive_too(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "labels"
        touch(folder / "a.csv")
        dataset.add_scan_source(
            LabelsScanSource(id="ann", path=str(folder), patterns=("*.csv",))
        )
        _ = dataset.scan_labels()
        _ = folder.rename(tmp_path / "away")

        gone = dataset.scan_labels()

        assert labels_names(dataset) == {"a.csv"}
        assert problems(gone.findings) == ["path_missing"]

    def test_a_files_source_keeps_its_rows_when_its_path_is_missing(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "raw"
        touch(folder / "a.npy")
        dataset.add_scan_source(
            TracksScanSource(id="s", path=str(folder), files=("a.npy",))
        )
        _ = dataset.scan_tracks()
        _ = folder.rename(tmp_path / "away")

        gone = dataset.scan_tracks()

        assert tracks_names(dataset) == {"a.npy"}
        assert problems(gone.findings) == ["path_missing"]

    def test_a_present_path_still_prunes_what_it_no_longer_holds(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "raw"
        touch(folder / "a.npy", folder / "b.npy")
        dataset.add_scan_source(
            TracksScanSource(id="s", path=str(folder), patterns=("*.npy",))
        )
        _ = dataset.scan_tracks()
        (folder / "b.npy").unlink()

        scanned = dataset.scan_tracks()

        assert tracks_names(dataset) == {"a.npy"}
        assert scanned.findings == ()

    def test_a_missing_source_does_not_spare_the_rows_of_another(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        kept, gone = tmp_path / "kept", tmp_path / "gone"
        touch(kept / "a.npy", gone / "b.npy")
        for name, folder in (("kept", kept), ("gone", gone)):
            dataset.add_scan_source(
                TracksScanSource(id=name, path=str(folder), patterns=("*.npy",))
            )
        _ = dataset.scan_tracks()
        (kept / "a.npy").unlink()
        # An empty folder keeps its rows, so this one keeps another file.
        touch(kept / "notes.txt")
        _ = gone.rename(tmp_path / "away")

        _ = dataset.scan_tracks()

        assert tracks_names(dataset) == {"b.npy"}

    def test_media_rows_survive_the_directory_vanishing_and_returning(
        self, tmp_path: Path, write_cfr_mp4: VideoWriter
    ) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "nas"
        write_cfr_mp4(folder / "one.mp4")
        dataset.add_scan_source(MediaScanSource(id="nas", path=str(folder)))
        _ = dataset.scan_media()
        away = tmp_path / "away"
        _ = folder.rename(away)

        gone = dataset.scan_media()

        assert {
            Path(str(row["abs_path"])).name for row in dataset.read_media_index()
        } == {"one.mp4"}
        assert problems(gone.findings) == ["path_missing"]

        _ = away.rename(folder)
        back = dataset.scan_media()

        assert {
            Path(str(row["abs_path"])).name for row in dataset.read_media_index()
        } == {"one.mp4"}
        assert back.findings == ()


class TestAFileSourceIndexesItsListedFiles:
    def test_a_tracks_file_source_indexes_exactly_its_files(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "raw"
        touch(folder / "a.npy", folder / "b.npy", folder / "c.npy")
        dataset.add_scan_source(
            TracksScanSource(id="s", path=str(folder), files=("a.npy", "c.npy"))
        )

        scanned = dataset.scan_tracks()

        assert tracks_names(dataset) == {"a.npy", "c.npy"}
        assert scanned.findings == ()

    def test_a_labels_file_source_indexes_exactly_its_files(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "labels"
        touch(folder / "a.csv", folder / "b.csv")
        dataset.add_scan_source(
            LabelsScanSource(id="ann", path=str(folder), files=("b.csv",))
        )

        scanned = dataset.scan_labels()

        assert labels_names(dataset) == {"b.csv"}
        assert scanned.findings == ()

    def test_a_listed_file_is_indexed_whatever_its_suffix(self, tmp_path: Path) -> None:
        """A file source has no patterns: it claims what it lists."""
        dataset = make_dataset(tmp_path / "one")
        folder = tmp_path / "raw"
        touch(
            folder / "fly_tracked_fixed_final.tsv",
            folder / "fish.slp",
            folder / "notes.txt",
        )
        dataset.add_scan_source(
            TracksScanSource(
                id="tracktor",
                path=str(folder),
                files=("fly_tracked_fixed_final.tsv",),
                src_format="tracktor_corrected_tsv",
            )
        )
        dataset.add_scan_source(
            TracksScanSource(
                id="sleap",
                path=str(folder),
                files=("fish.slp",),
                src_format="sleap_analysis_h5",
            )
        )

        scanned = dataset.scan_tracks()

        assert tracks_names(dataset) == {"fly_tracked_fixed_final.tsv", "fish.slp"}
        assert scanned.findings == ()

    def test_a_labels_file_source_indexes_a_suffix_outside_the_defaults(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "labels"
        touch(folder / "a.json")
        dataset.add_scan_source(
            LabelsScanSource(id="ann", path=str(folder), files=("a.json",))
        )

        scanned = dataset.scan_labels()

        assert labels_names(dataset) == {"a.json"}
        assert scanned.findings == ()

    def test_a_listed_file_that_a_rule_skips_is_reported(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "raw"
        touch(folder / "a.npy", folder / "._b.npy")
        dataset.add_scan_source(
            TracksScanSource(id="s", path=str(folder), files=("a.npy", "._b.npy"))
        )

        scanned = dataset.scan_tracks()

        (finding,) = scanned.findings
        assert finding.problem == "listed_file_skipped"
        assert finding.path == str(folder / "._b.npy")
        assert tracks_names(dataset) == {"a.npy"}

    def test_a_directory_walk_is_unchanged(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "raw"
        touch(folder / "a.npy", folder / "sub" / "b.npy", folder / "notes.txt")
        dataset.add_scan_source(
            TracksScanSource(id="s", path=str(folder), patterns=("*.npy",))
        )

        scanned = dataset.scan_tracks()

        assert tracks_names(dataset) == {"a.npy", "b.npy"}
        assert scanned.findings == ()


class TestGroupPatterns:
    def test_a_path_pattern_groups_by_the_folder_under_the_source_root(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "release"
        touch(
            root / "Behavior_data" / "strainA" / "x.npy",
            root / "Behavior_data" / "strainB" / "y.npy",
        )
        dataset.add_scan_source(
            TracksScanSource(
                id="s",
                path=str(root),
                patterns=("*.npy",),
                group_path_pattern=r"Behavior_data/([^/]+)/",
            )
        )

        scanned = dataset.scan_tracks()

        assert groups(dataset) == {"x.npy": "strainA", "y.npy": "strainB"}
        assert scanned.findings == ()

    def test_a_path_pattern_does_not_see_the_path_above_the_source_root(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "Behavior_data" / "release"
        touch(root / "strainA" / "x.npy")
        dataset.add_scan_source(
            TracksScanSource(
                id="s",
                path=str(root),
                patterns=("*.npy",),
                group_path_pattern=r"Behavior_data/([^/]+)/",
            )
        )

        scanned = dataset.scan_tracks()

        (finding,) = scanned.findings
        assert finding.problem == "group_path_pattern_unmatched"
        assert finding.pattern == r"Behavior_data/([^/]+)/"
        assert finding.message.endswith("so no file is indexed")
        assert tracks_names(dataset) == set()

    def test_a_path_pattern_groups_the_files_of_a_multi_sequence_source(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "release"
        touch(root / "strainA" / "x.npy", root / "strainB" / "y.npy")
        dataset.add_scan_source(
            TracksScanSource(
                id="s",
                path=str(root),
                patterns=("*.npy",),
                multi_sequences_per_file=True,
                group_path_pattern=r"^([^/]+)/",
            )
        )

        scanned = dataset.scan_tracks()

        assert groups(dataset) == {"x.npy": "strainA", "y.npy": "strainB"}
        assert scanned.findings == ()

    def test_a_path_pattern_applies_to_a_labels_source(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "labels"
        touch(root / "g1" / "a.csv")
        dataset.add_scan_source(
            LabelsScanSource(
                id="ann",
                path=str(root),
                patterns=("*.csv",),
                group_path_pattern=r"^([^/]+)/",
            )
        )

        _ = dataset.scan_labels()

        index = dataset.get_root("labels_raw") / "index.csv"
        assert [row["group"] for row in read_tracks_raw_index(index)] == ["g1"]

    def test_a_path_pattern_applies_to_a_file_source(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        touch(root / "g1" / "a.npy")
        dataset.add_scan_source(
            TracksScanSource(
                id="s",
                path=str(root),
                files=("g1/a.npy",),
                group_path_pattern=r"^([^/]+)/",
            )
        )

        _ = dataset.scan_tracks()

        assert groups(dataset) == {"a.npy": "g1"}

    def test_a_stem_pattern_that_matches_no_file_names_the_pattern(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        """A folder pattern given as a stem pattern matches nothing and says so."""
        dataset = make_dataset(tmp_path)
        root = tmp_path / "release"
        touch(root / "Behavior_data" / "strainA" / "x.npy")
        dataset.add_scan_source(
            TracksScanSource(
                id="s",
                path=str(root),
                patterns=("*.npy",),
                group_pattern=r"Behavior_data/([^/]+)/",
            )
        )

        scanned = dataset.scan_tracks()

        (finding,) = scanned.findings
        assert (finding.source, finding.problem) == ("s", "group_pattern_unmatched")
        assert finding.pattern == r"Behavior_data/([^/]+)/"
        assert finding.message.endswith("so no file is indexed")
        assert tracks_names(dataset) == set()
        assert r"Behavior_data/([^/]+)/" in capsys.readouterr().err

    def test_a_stem_pattern_that_matches_every_file_reports_nothing(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        touch(root / "hex_1.npy", root / "hex_2.npy")
        dataset.add_scan_source(
            TracksScanSource(
                id="s",
                path=str(root),
                patterns=("*.npy",),
                group_pattern=r"^(hex)_",
            )
        )

        scanned = dataset.scan_tracks()

        assert groups(dataset) == {"hex_1.npy": "hex", "hex_2.npy": "hex"}
        assert scanned.findings == ()

    def test_a_pattern_over_no_files_does_not_also_claim_to_match_none(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        dataset.add_scan_source(
            TracksScanSource(
                id="s",
                path=str(tmp_path / "never"),
                group_path_pattern=r"([^/]+)/",
            )
        )

        assert problems(dataset.scan_tracks().findings) == ["path_missing"]

    def test_the_two_patterns_cannot_both_be_declared(self) -> None:
        with pytest.raises(ValueError, match="group_pattern"):
            _ = TracksScanSource(
                id="s", path="/x", group_pattern="(a)", group_path_pattern="(b)/"
            )

    def test_a_path_pattern_needs_a_capture_group(self) -> None:
        with pytest.raises(ValueError, match="capture group"):
            _ = TracksScanSource(id="s", path="/x", group_path_pattern="strain/")

    def test_a_path_pattern_that_is_not_a_regex_is_refused(self) -> None:
        with pytest.raises(ValueError, match="regular expression"):
            _ = TracksScanSource(id="s", path="/x", group_path_pattern="(strain")


class TestAnUnmatchedRowNamesItsLine:
    def test_a_row_that_names_no_entry_is_recorded_printed_and_dumped(
        self, capsys: pytest.CaptureFixture[str]
    ) -> None:
        log = FindingLog(kind="labels", source="design.csv")

        log.report("row_unmatched", "row names no entry: 'x'", line=7)

        (finding,) = log.findings
        assert (finding.problem, finding.line) == ("row_unmatched", 7)
        assert capsys.readouterr().err == (
            "[WARN] labels source 'design.csv': row names no entry: 'x'\n"
        )
        assert ScanFinding.model_validate(finding.model_dump()) == finding
        assert finding.model_dump()["line"] == 7

    def test_a_finding_without_a_line_dumps_a_null_line(self) -> None:
        log = FindingLog(kind="tracks", source="s")

        log.report("path_missing", "gone")

        (finding,) = log.findings
        assert finding.line is None
        assert finding.model_dump()["line"] is None


PATTERN_KINDS = {"group_pattern": r"^(hex)_", "group_path_pattern": r"^(hex)/"}


def declare_with_a_miss(
    dataset: Dataset, root: Path, kind: str, *, misses: int = 1
) -> None:
    """A tracks source of two files the pattern matches and *misses* it misses."""
    if kind == "group_pattern":
        touch(root / "hex_1.npy", root / "hex_2.npy")
        touch(*(root / f"plain_{i}.npy" for i in range(misses)))
    else:
        touch(root / "hex" / "a.npy", root / "hex" / "b.npy")
        touch(*(root / "other" / f"m_{i}.npy" for i in range(misses)))
    pattern = PATTERN_KINDS[kind]
    dataset.add_scan_source(
        TracksScanSource(
            id="s",
            path=str(root),
            patterns=("*.npy",),
            group_pattern=pattern if kind == "group_pattern" else None,
            group_path_pattern=pattern if kind == "group_path_pattern" else None,
        )
    )


class TestAFileThePatternMissesIsNotIndexed:
    @pytest.mark.parametrize("kind", sorted(PATTERN_KINDS))
    def test_a_miss_is_skipped_and_counted_in_one_finding(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        declare_with_a_miss(dataset, root, kind)

        scanned = dataset.scan_tracks()

        (finding,) = scanned.findings
        assert (finding.kind, finding.source, finding.problem) == (
            "tracks",
            "s",
            "group_pattern_missed",
        )
        assert finding.count == 1
        missed = (
            root / "plain_0.npy" if kind == "group_pattern" else root / "other/m_0.npy"
        )
        assert finding.sample == (str(missed),)
        assert "so 1 file is not indexed" in finding.message
        assert finding.pattern == PATTERN_KINDS[kind]
        assert tracks_names(dataset) == (
            {"hex_1.npy", "hex_2.npy"}
            if kind == "group_pattern"
            else {"a.npy", "b.npy"}
        )
        assert finding.message in capsys.readouterr().err

    def test_a_stem_pattern_sees_the_sequence_the_converter_names(
        self, tmp_path: Path
    ) -> None:
        """TRex strips ``_fish0``: ``^hex_7$`` matches the sequence, not the stem."""
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        write_trex_npz(root / "hex_7_fish0.npz")
        write_trex_npz(root / "hex_7_fish1.npz")
        dataset.add_scan_source(
            TracksScanSource(
                id="s",
                path=str(root),
                patterns=("*.npz",),
                src_format="trex_npz",
                group_pattern=r"^(hex_7)$",
            )
        )

        scanned = dataset.scan_tracks()

        assert scanned.findings == ()
        assert tracks_names(dataset) == {"hex_7_fish0.npz", "hex_7_fish1.npz"}
        assert set(groups(dataset).values()) == {"hex_7"}

    def test_the_two_patterns_are_still_refused_together_by_the_indexer(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        touch(root / "a.npy")

        with pytest.raises(ValueError, match="not both"):
            _ = dataset.index_tracks_raw(
                [root],
                patterns=["*.npy"],
                src_format="calms21_npy",
                group_pattern="(a)",
                group_path_pattern="(b)/",
                group_path_root=root,
            )

    def test_a_multi_sequence_source_with_group_from_misses_nothing(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        touch(root / "s1" / "x.npy", root / "s2" / "y.npy")
        dataset.add_scan_source(
            TracksScanSource(
                id="s",
                path=str(root),
                patterns=("*.npy",),
                multi_sequences_per_file=True,
                group_from="parent",
            )
        )

        scanned = dataset.scan_tracks()

        assert scanned.findings == ()
        assert groups(dataset) == {"x.npy": "s1", "y.npy": "s2"}

    def test_an_indexer_given_a_group_rule_misses_nothing(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        touch(root / "a.npy", root / "b.npy")

        _ = dataset.index_tracks_raw(
            [root],
            patterns=["*.npy"],
            src_format="calms21_npy",
            group_from_path=lambda path: "g" if path.stem == "a" else "",
        )

        assert groups(dataset) == {"a.npy": "g", "b.npy": ""}

    def test_a_labels_source_skips_a_miss_too(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "labels"
        touch(root / "g1" / "a.csv", root / "g1" / "b.csv", root / "loose" / "c.csv")
        dataset.add_scan_source(
            LabelsScanSource(
                id="ann",
                path=str(root),
                patterns=("*.csv",),
                group_path_pattern=r"^(g\d)/",
            )
        )

        scanned = dataset.scan_labels()

        (finding,) = scanned.findings
        assert (finding.kind, finding.problem, finding.count) == (
            "labels",
            "group_pattern_missed",
            1,
        )
        assert finding.sample == (str(root / "loose" / "c.csv"),)
        assert labels_names(dataset) == {"a.csv", "b.csv"}

    def test_a_labels_indexer_given_a_group_rule_misses_nothing(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "labels"
        touch(root / "a.csv", root / "b.csv")

        _ = dataset.index_labels_raw(
            [root],
            patterns=["*.csv"],
            group_from_path=lambda path: "g" if path.stem == "a" else "",
        )

        assert labels_names(dataset) == {"a.csv", "b.csv"}

    def test_seven_misses_count_seven_and_name_five(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        declare_with_a_miss(dataset, root, "group_pattern", misses=7)

        scanned = dataset.scan_tracks()

        (finding,) = scanned.findings
        assert finding.count == 7
        assert finding.sample == tuple(str(root / f"plain_{i}.npy") for i in range(5))
        assert "so 7 files are not indexed" in finding.message

    def test_a_pattern_that_matches_no_file_is_the_only_finding(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        touch(root / "a.npy", root / "b.npy")
        dataset.add_scan_source(
            TracksScanSource(
                id="s", path=str(root), patterns=("*.npy",), group_pattern=r"^(hex)_"
            )
        )

        scanned = dataset.scan_tracks()

        assert problems(scanned.findings) == ["group_pattern_unmatched"]
        assert tracks_names(dataset) == set()

    def test_a_rescan_drops_the_row_an_earlier_scan_indexed_with_no_group(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        write_trex_npz(root / "plain_fish0.npz")
        write_trex_npz(root / "hex_1_fish0.npz")
        dataset.add_scan_source(
            TracksScanSource(
                id="s", path=str(root), patterns=("*.npz",), src_format="trex_npz"
            )
        )
        _ = dataset.scan_tracks()
        _ = dataset.convert_all_tracks()
        converted = sorted(dataset.get_root("tracks").rglob("*.parquet"))
        assert len(converted) == 2
        _ = dataset.remove_scan_source("tracks", "s")
        dataset.add_scan_source(
            TracksScanSource(
                id="s",
                path=str(root),
                patterns=("*.npz",),
                src_format="trex_npz",
                group_pattern=r"^(hex)_",
            )
        )

        scanned = dataset.scan_tracks()

        assert tracks_names(dataset) == {"hex_1_fish0.npz"}
        assert [finding.count for finding in scanned.findings] == [1]
        assert all(path.exists() for path in converted)

    def test_a_rescan_drops_the_row_of_a_missed_symlink_to_outside_the_source(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        touch(root / "hex_1.npy", tmp_path / "elsewhere" / "plain.npy")
        (root / "plain.npy").symlink_to(tmp_path / "elsewhere" / "plain.npy")
        dataset.add_scan_source(
            TracksScanSource(id="s", path=str(root), patterns=("*.npy",))
        )
        _ = dataset.scan_tracks()
        assert tracks_names(dataset) == {"hex_1.npy", "plain.npy"}
        _ = dataset.remove_scan_source("tracks", "s")
        dataset.add_scan_source(
            TracksScanSource(
                id="s",
                path=str(root),
                patterns=("*.npy",),
                group_pattern=r"^(hex)_",
            )
        )

        scanned = dataset.scan_tracks()

        assert [finding.count for finding in scanned.findings] == [1]
        assert tracks_names(dataset) == {"hex_1.npy"}

    def test_an_indexed_symlink_keeps_one_row_across_rescans(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        touch(tmp_path / "elsewhere" / "hex_2.npy", root / "plain.npy")
        (root / "hex_2.npy").symlink_to(tmp_path / "elsewhere" / "hex_2.npy")
        dataset.add_scan_source(
            TracksScanSource(
                id="s",
                path=str(root),
                patterns=("*.npy",),
                group_pattern=r"^(hex)_",
            )
        )

        _ = dataset.scan_tracks()
        _ = dataset.scan_tracks()

        assert [row["group"] for row in dataset.read_tracks_raw_index()] == ["hex"]

    @pytest.mark.parametrize("patterned_first", [True, False])
    def test_a_missed_symlink_into_another_source_leaves_that_sources_row(
        self, tmp_path: Path, patterned_first: bool
    ) -> None:
        dataset = make_dataset(tmp_path)
        touch(tmp_path / "a" / "hex_1.npy", tmp_path / "b" / "owned.npy")
        (tmp_path / "a" / "plain.npy").symlink_to(tmp_path / "b" / "owned.npy")
        patterned = TracksScanSource(
            id="a",
            path=str(tmp_path / "a"),
            patterns=("*.npy",),
            group_pattern=r"^(hex)_",
        )
        plain = TracksScanSource(id="b", path=str(tmp_path / "b"), patterns=("*.npy",))
        for source in (patterned, plain) if patterned_first else (plain, patterned):
            dataset.add_scan_source(source)

        for _ in range(2):
            _ = dataset.scan_tracks()

            assert tracks_names(dataset) == {"hex_1.npy", "owned.npy"}

    @pytest.mark.parametrize("patterned_first", [True, False])
    def test_a_missed_symlink_to_a_file_another_source_walks_to_leaves_its_row(
        self, tmp_path: Path, patterned_first: bool
    ) -> None:
        dataset = make_dataset(tmp_path)
        target = tmp_path / "elsewhere" / "z.dat"
        touch(tmp_path / "a" / "hex_1.npy", target)
        (tmp_path / "b").mkdir()
        (tmp_path / "a" / "plain.npy").symlink_to(target)
        (tmp_path / "b" / "link.npy").symlink_to(target)
        patterned = TracksScanSource(
            id="a",
            path=str(tmp_path / "a"),
            patterns=("*.npy",),
            group_pattern=r"^(hex)_",
        )
        plain = TracksScanSource(id="b", path=str(tmp_path / "b"), patterns=("*.npy",))
        for source in (patterned, plain) if patterned_first else (plain, patterned):
            dataset.add_scan_source(source)

        for _ in range(2):
            _ = dataset.scan_tracks()

            assert tracks_names(dataset) == {"hex_1.npy", "z.dat"}

    def test_a_missed_symlink_to_a_file_another_source_rejects_drops_its_row(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        touch(tmp_path / "a" / "hex_1.npy", tmp_path / "b" / "notes.txt")
        (tmp_path / "a" / "plain.npy").symlink_to(tmp_path / "b" / "notes.txt")
        _ = dataset.index_tracks_raw([tmp_path / "a"], patterns=["*.npy"])
        assert tracks_names(dataset) == {"hex_1.npy", "notes.txt"}
        dataset.add_scan_source(
            TracksScanSource(
                id="a",
                path=str(tmp_path / "a"),
                patterns=("*.npy",),
                group_pattern=r"^(hex)_",
            )
        )
        dataset.add_scan_source(
            TracksScanSource(id="b", path=str(tmp_path / "b"), patterns=("*.npy",))
        )

        _ = dataset.scan_tracks()

        assert tracks_names(dataset) == {"hex_1.npy"}


HINZ_SEQUENCE_PATTERN = r"^[^/]+/([^/]+)/(day[^/]+)/([^/]+)/segm/trajectories\.csv$"
HINZ_GROUP_PATTERN = r"^([^/]+)/"


def write_hinz_layout(root: Path, *trials: str) -> None:
    """One ``trajectories.csv`` per ``<N>/<batch>/day<d>/<trial>`` of *trials*."""
    touch(*(root / trial / "segm" / "trajectories.csv" for trial in trials))


def named(dataset: Dataset) -> dict[str, tuple[str, str]]:
    """Each indexed file's ``(group, sequence)``, by its path below the dataset."""
    return {
        row["abs_path"]: (row["group"], row["sequence"])
        for row in dataset.read_tracks_raw_index()
    }


def scan_hinz(
    dataset: Dataset,
    root: Path,
    log: FindingLog,
    *,
    sequence_path_pattern: str | None = HINZ_SEQUENCE_PATTERN,
    group_pattern: str | None = None,
    group_path_pattern: str | None = HINZ_GROUP_PATTERN,
) -> Path:
    return dataset.index_tracks_raw(
        [root],
        patterns=["*.csv"],
        src_format="calms21_npy",
        sequence_path_pattern=sequence_path_pattern,
        group_pattern=group_pattern,
        group_path_pattern=group_path_pattern,
        group_path_root=root,
        findings=log,
    )


class TestASequenceIsNamedFromThePath:
    def test_the_capture_groups_name_the_sequence_and_the_first_folder_the_group(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        write_hinz_layout(
            root, "1/batchA/day1/t1", "1/batchB/day1/t1", "2/batchA/day2/t7"
        )
        log = FindingLog("tracks", "hinz")

        _ = scan_hinz(dataset, root, log)

        assert sorted(named(dataset).values()) == [
            ("1", "batchA__day1__t1"),
            ("1", "batchB__day1__t1"),
            ("2", "batchA__day2__t7"),
        ]
        assert log.findings == []

    def test_a_pattern_missing_some_files_reports_the_count_and_a_sample(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        write_hinz_layout(root, "1/batchA/day1/t1", "1/batchA/day1/t2")
        stray = root / "1" / "batchA" / "notes" / "trajectories.csv"
        touch(stray)
        log = FindingLog("tracks", "hinz")

        _ = scan_hinz(dataset, root, log)

        (finding,) = log.findings
        assert (finding.kind, finding.source, finding.problem) == (
            "tracks",
            "hinz",
            "sequence_path_pattern_missed",
        )
        assert finding.count == 1
        assert finding.sample == (str(stray),)
        assert finding.pattern == HINZ_SEQUENCE_PATTERN
        assert "so 1 file is not indexed" in finding.message
        assert finding.message in capsys.readouterr().err
        assert len(named(dataset)) == 2

    def test_a_sample_names_five_of_seven_misses(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        write_hinz_layout(root, "1/batchA/day1/t1")
        touch(*(root / "1" / "x" / f"m{i}" / "trajectories.csv" for i in range(7)))
        log = FindingLog("tracks", "hinz")

        _ = scan_hinz(dataset, root, log)

        (finding,) = log.findings
        assert finding.count == 7
        assert len(finding.sample) == 5

    def test_a_pattern_missing_every_file_is_the_only_finding(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        touch(root / "a.csv", root / "b.csv")
        log = FindingLog("tracks", "hinz")

        _ = scan_hinz(dataset, root, log)

        (finding,) = log.findings
        assert finding.problem == "sequence_path_pattern_unmatched"
        assert finding.pattern == HINZ_SEQUENCE_PATTERN
        assert "none of the 2" in finding.message
        assert named(dataset) == {}

    def test_a_stem_group_pattern_searches_the_sequence_the_path_names(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        write_hinz_layout(
            root, "1/batchA/day1/t1", "1/batchA/day1/t2", "2/batchB/day1/t3"
        )
        stray = root / "1" / "batchA" / "notes" / "trajectories.csv"
        touch(stray)
        log = FindingLog("tracks", "hinz")

        _ = scan_hinz(
            dataset,
            root,
            log,
            group_pattern=r"^(batchA)__",
            group_path_pattern=None,
        )

        assert sorted(named(dataset).values()) == [
            ("batchA", "batchA__day1__t1"),
            ("batchA", "batchA__day1__t2"),
        ]
        sequence_miss, group_miss = log.findings
        assert sequence_miss.problem == "sequence_path_pattern_missed"
        assert sequence_miss.count == 1
        assert group_miss.problem == "group_pattern_missed"
        assert group_miss.count == 1
        assert group_miss.sample == (
            str(root / "2/batchB/day1/t3/segm/trajectories.csv"),
        )
        assert "matched 2 of 3" in group_miss.message

    def test_a_group_pattern_that_misses_every_named_file_is_unmatched(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        write_hinz_layout(root, "1/batchA/day1/t1")
        touch(root / "1" / "notes" / "trajectories.csv")
        log = FindingLog("tracks", "hinz")

        _ = scan_hinz(
            dataset, root, log, group_pattern=r"^(zzz)", group_path_pattern=None
        )

        assert [finding.problem for finding in log.findings] == [
            "sequence_path_pattern_missed",
            "group_pattern_unmatched",
        ]
        assert "none of the 1" in log.findings[1].message

    def test_a_labels_scan_applies_the_pattern(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "labels"
        write_hinz_layout(root, "1/batchA/day1/t1")
        touch(root / "1" / "loose.csv")
        log = FindingLog("labels", "ann")

        _ = dataset.index_labels_raw(
            [root],
            patterns=["*.csv"],
            sequence_path_pattern=HINZ_SEQUENCE_PATTERN,
            group_path_pattern=HINZ_GROUP_PATTERN,
            group_path_root=root,
            findings=log,
        )

        index = dataset.get_root("labels_raw") / "index.csv"
        assert [
            (row["group"], row["sequence"]) for row in read_tracks_raw_index(index)
        ] == [("1", "batchA__day1__t1")]
        (finding,) = log.findings
        assert (finding.kind, finding.problem, finding.count) == (
            "labels",
            "sequence_path_pattern_missed",
            1,
        )

    def test_a_capture_that_is_not_an_entry_name_is_refused(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        write_hinz_layout(root, "1/batchA/day1/t1")

        with pytest.raises(
            ValueError, match="sequence may not contain a forward slash"
        ):
            _ = scan_hinz(
                dataset,
                root,
                FindingLog("tracks", "hinz"),
                sequence_path_pattern=r"^([^/]+/[^/]+)/",
            )

        assert not (dataset.get_root("tracks_raw") / "index.csv").exists()


class TestACaptureThatNamesNothingIsRefused:
    @pytest.mark.parametrize(
        ("pattern", "folder"),
        [(r"(a)?(b)", "b"), (r"(x*)", "g")],
        ids=["optional group not taking part", "group matching empty"],
    )
    def test_the_refusal_names_the_file_the_source_and_the_pattern_before_a_write(
        self, tmp_path: Path, pattern: str, folder: str
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        touch(root / folder / "t.csv")

        with pytest.raises(ValueError) as caught:
            _ = dataset.index_tracks_raw(
                [root],
                patterns=["*.csv"],
                src_format="calms21_npy",
                sequence_path_pattern=pattern,
                group_path_root=root,
                findings=FindingLog("tracks", "hinz"),
            )

        message = str(caught.value)
        assert str(root / folder / "t.csv") in message
        assert "'hinz'" in message
        assert pattern in message
        assert not (dataset.get_root("tracks_raw") / "index.csv").exists()

    def test_a_pattern_without_a_capture_group_is_refused_before_a_write(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        touch(root / "t.csv")

        with pytest.raises(ValueError, match="capture group"):
            _ = dataset.index_tracks_raw(
                [root],
                patterns=["*.csv"],
                src_format="calms21_npy",
                sequence_path_pattern=r"t\.csv$",
                group_path_root=root,
            )

        assert not (dataset.get_root("tracks_raw") / "index.csv").exists()


class TestTheSequencePatternIsRefusedBesideARuleItCannotServe:
    def test_it_is_refused_beside_multi_sequences_per_file(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        touch(root / "a" / "t.csv")

        with pytest.raises(ValueError, match="multi_sequences_per_file") as caught:
            _ = dataset.index_tracks_raw(
                [root],
                patterns=["*.csv"],
                src_format="calms21_npy",
                multi_sequences_per_file=True,
                group_from="parent",
                sequence_path_pattern=r"^([^/]+)/",
                group_path_root=root,
                findings=FindingLog("tracks", "multi"),
            )

        assert "'multi'" in str(caught.value)
        assert r"^([^/]+)/" in str(caught.value)
        assert not (dataset.get_root("tracks_raw") / "index.csv").exists()

    def test_a_pattern_that_is_not_a_regular_expression_is_refused_before_a_write(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        touch(root / "a" / "t.csv")

        with pytest.raises(ValueError, match="not a regular expression") as caught:
            _ = dataset.index_tracks_raw(
                [root],
                patterns=["*.csv"],
                src_format="calms21_npy",
                sequence_path_pattern="(unclosed",
                group_path_root=root,
                findings=FindingLog("tracks", "broken"),
            )

        assert "'broken'" in str(caught.value)
        assert not (dataset.get_root("tracks_raw") / "index.csv").exists()

    def test_it_is_refused_without_a_root_to_search_below(self, tmp_path: Path) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        touch(root / "a" / "t.csv")

        with pytest.raises(ValueError, match="group_path_root") as caught:
            _ = dataset.index_tracks_raw(
                [root],
                patterns=["*.csv"],
                src_format="calms21_npy",
                sequence_path_pattern=r"^([^/]+)/",
                findings=FindingLog("tracks", "rootless"),
            )

        assert "'rootless'" in str(caught.value)
        assert r"^([^/]+)/" in str(caught.value)

        assert not (dataset.get_root("tracks_raw") / "index.csv").exists()

    def test_it_is_refused_beside_a_format_that_merges_files_per_sequence(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        root = tmp_path / "raw"
        write_trex_npz(root / "g" / "hex_7_fish0.npz")

        with pytest.raises(ValueError, match="trex_npz") as caught:
            _ = dataset.index_tracks_raw(
                [root],
                patterns=["*.npz"],
                src_format="trex_npz",
                sequence_path_pattern=r"^([^/]+)/",
                group_path_root=root,
                findings=FindingLog("tracks", "trex"),
            )

        message = str(caught.value)
        assert "'trex'" in message
        assert r"^([^/]+)/" in message
        assert "several files" in message
        assert str(root) in message
        assert not (dataset.get_root("tracks_raw") / "index.csv").exists()


class TestACountIsOptional:
    def test_a_finding_without_a_count_dumps_null_and_an_empty_sample(self) -> None:
        finding = ScanFinding(
            kind="tracks", source="s", problem="path_missing", message="gone"
        )

        dumped = finding.model_dump(mode="json")

        assert dumped["count"] is None
        assert dumped["sample"] == []


class TestADatasetWithoutCalibrations:
    def test_a_media_scan_reports_as_before_and_creates_no_cameras_directory(
        self, tmp_path: Path
    ) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "videos"
        folder.mkdir()
        dataset.add_scan_source(MediaScanSource(id="v", path=str(folder)))
        dataset.get_root("cameras").rmdir()

        assert dataset.scan_media().findings == ()
        assert not dataset.get_root("cameras").exists()


def _clock_findings(scanned: MediaScanResult) -> list[tuple[str, str]]:
    return [
        (finding.source, finding.message)
        for finding in scanned.findings
        if finding.problem == "clock_failed"
    ]


def _unreadable_source(monkeypatch: pytest.MonkeyPatch, source_id: str) -> None:
    claim = Dataset.source_claim

    def failing(self: Dataset, source: ScanSource) -> ScanClaim:
        if source.id == source_id:
            raise OSError(errno.ESTALE, "Stale file handle")
        return claim(self, source)

    monkeypatch.setattr(Dataset, "source_claim", failing)


def _decreasing_store(folder: Path, serial: str) -> None:
    _ = write_clocked_store(
        folder, serial, frame_times(10), [0, 1, 2, 3, 4, 3, 6, 7, 8, 9]
    )


class TestAFailedClockIsReported:
    def test_the_media_is_indexed_and_the_entry_has_no_clock(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        dataset = sourced_stores(tmp_path, a="A")
        second = (tmp_path / "b").resolve()
        _decreasing_store(second, "B")
        declare_source(dataset, second)

        scanned = dataset.scan_media()

        ((source, message),) = _clock_findings(scanned)
        assert source == "b"
        assert "'rec'" in message
        assert "camera 'B'" in message
        assert "keeps its former clocks" not in message
        assert len(dataset.read_media_index()) == 2
        assert clock_rows(dataset) == {}
        assert list(scanned.clocks.failed) == [("", "rec")]
        assert scanned.clocks.dropped == ()
        assert message in capsys.readouterr().err

    def test_an_entry_without_a_clock_source_is_no_finding(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataset = sourced_stores(tmp_path, a="A", b="B")
        undeclared: dict[Entry, tuple[str, ...]] = {("", "rec"): ("v",)}

        def build(
            ds: Dataset,
            entries: Mapping[Entry, Sequence[ClockCamera]],
            *,
            only_stale: bool,
            refused: Mapping[Entry, Exception],
            claims: Mapping[str, ScanClaim] | None,
            absences: Mapping[str, SourceAbsence | None] | None,
        ) -> ClockBuildReport:
            report = build_entry_clocks(
                ds,
                entries,
                only_stale=only_stale,
                refused=refused,
                claims=claims,
                absences=absences,
            )
            return replace(report, undeclared=undeclared)

        monkeypatch.setattr("mosaic.core.dataset.build_entry_clocks", build)

        scanned = dataset.scan_media()

        assert scanned.clocks.undeclared == undeclared
        assert scanned.findings == ()

    def test_a_source_that_the_scan_left_out_is_named(self, tmp_path: Path) -> None:
        dataset = clock_dataset(tmp_path)
        first, second = (tmp_path / "a").resolve(), (tmp_path / "b").resolve()
        _decreasing_store(first, "A")
        _ = write_clocked_store(second, "B", frame_times(10))
        declare_source(dataset, first)
        declare_source(dataset, second)
        _ = dataset.scan_media()

        scanned = dataset.scan_media(only=["b"])

        assert [source for source, _ in _clock_findings(scanned)] == ["a"]
        assert len(dataset.read_media_index()) == 2

    def test_a_camera_that_no_source_claims_names_the_scanned_one(
        self, tmp_path: Path
    ) -> None:
        dataset = clock_dataset(tmp_path)
        _decreasing_store(stores_dir(tmp_path), "A")
        _ = write_clocked_store(stores_dir(tmp_path), "C", frame_times(10))
        _ = dataset.index_media([stores_dir(tmp_path)])
        second = (tmp_path / "b").resolve()
        _ = write_clocked_store(second, "B", frame_times(10))
        declare_source(dataset, second)

        scanned = dataset.scan_media()

        assert [source for source, _ in _clock_findings(scanned)] == ["b"]

        shutil.rmtree(second / "rec.B")
        touch(second / "notes.txt")
        gone = dataset.scan_media()

        assert [source for source, _ in _clock_findings(gone)] == [""]
        assert len(dataset.read_media_index()) == 2

    def test_an_unreadable_earlier_source_keeps_the_clocks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataset = sourced_stores(tmp_path, a="A", b="B")
        _ = dataset.scan_media()
        written = clock_files(dataset)
        write_store_chunk(
            (tmp_path / "b") / "rec.B",
            2,
            frame_times(5, start=1.0),
            list(range(10, 15)),
        )
        _unreadable_source(monkeypatch, "a")

        scanned = dataset.scan_media(only=["b"])

        ((source, message),) = _clock_findings(scanned)
        assert source == "a"
        assert "keeps its former clocks" in message
        assert clock_files(dataset) == written
        assert sorted(row["frame_count"] for row in dataset.read_media_index()) == [
            "10",
            "15",
        ]

    def test_a_kept_entry_keeps_the_row_of_a_camera_that_left(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataset = sourced_stores(tmp_path, a="A", b="B")
        _ = dataset.scan_media()
        written = clock_files(dataset)
        shutil.rmtree((tmp_path / "b") / "rec.B")
        touch(tmp_path / "b" / "notes.txt")
        _unreadable_source(monkeypatch, "a")

        scanned = dataset.scan_media(only=["b"])

        assert [source for source, _ in _clock_findings(scanned)] == ["a"]
        assert len(dataset.read_media_index()) == 1
        assert clock_files(dataset) == written
        assert scanned.clocks.dropped == ()

    def test_a_missing_path_leaves_a_current_entry(self, tmp_path: Path) -> None:
        dataset = sourced_stores(tmp_path, a="A", b="B")
        _ = dataset.scan_media()
        written = clock_files(dataset)
        _ = (tmp_path / "a").rename(tmp_path / "unmounted")

        scanned = dataset.scan_media()

        assert problems(scanned.findings) == ["path_missing"]
        assert scanned.clocks.unchanged == (("", "rec"),)
        assert clock_files(dataset) == written


# --- A source whose folder is empty, or cannot be listed ---


SOURCE_KINDS = ("media", "tracks", "labels", "series")


@dataclass(frozen=True)
class _Sourced:
    """A dataset of one declared source ``s`` over *folder*."""

    dataset: Dataset
    folder: Path
    kind: str

    def scan(self, *, prune_unsourced: bool = False) -> tuple[ScanFinding, ...]:
        if self.kind == "media":
            return self.dataset.scan_media(prune_unsourced=prune_unsourced).findings
        if self.kind == "tracks":
            return self.dataset.scan_tracks(prune_unsourced=prune_unsourced).findings
        return self.dataset.scan_labels(prune_unsourced=prune_unsourced).findings

    @property
    def index(self) -> Path:
        if self.kind == "series":
            return self.dataset.get_root("labels_raw") / "keypoints" / "index.csv"
        root = "media_raw" if self.kind == "media" else f"{self.kind}_raw"
        return self.dataset.get_root(root) / "index.csv"

    def rows(self) -> int:
        if not self.index.exists():
            return 0
        return len(pd.read_csv(self.index))


def _fill(tmp_path: Path, folder: Path, kind: str) -> str:
    """Put one file of *kind* into *folder*, and return what a files source lists."""
    if kind == "media":
        _ = write_clocked_store(folder, "A", frame_times(10))
        return "rec.A"
    if kind in ("tracks", "labels"):
        name = "a.npy" if kind == "tracks" else "a.csv"
        touch(folder / name)
        return name
    project = make_dataset(tmp_path / "project")
    frame = pose_frame(
        "media/frames/kmeans/kmeans-d7968c97b0/mouse003/frame_000000.png",
        pose_object((1.0, 2.0), (5.0, 6.0)),
        frame_index=0,
    )
    _ = write_keypoint_set_revision(
        project,
        set_key="17-mice",
        annotations=pose_set([frame], image_root=project.base_dir),
        origin={"dolt_commit": "c"},
    )
    saved = project.get_root("labels_raw") / "keypoints" / "17-mice"
    _ = shutil.copytree(saved, folder, dirs_exist_ok=True)
    return revision_file(1)


def _declared_over(
    dataset: Dataset,
    folder: Path,
    kind: str,
    files: tuple[str, ...] = (),
    *,
    source_id: str = "s",
) -> _Sourced:
    path = str(folder)
    # A files source takes no patterns.
    if kind == "media":
        source = MediaScanSource(id=source_id, path=path, files=files)
    elif kind == "series":
        source = LabelsScanSource(
            id=source_id, path=path, files=files, series="keypoints"
        )
    else:
        source_type = TracksScanSource if kind == "tracks" else LabelsScanSource
        pattern = "*.npy" if kind == "tracks" else "*.csv"
        source = (
            source_type(id=source_id, path=path, files=files)
            if files
            else source_type(id=source_id, path=path, patterns=(pattern,))
        )
    dataset.add_scan_source(source)
    return _Sourced(dataset, folder, kind)


def _sourced(tmp_path: Path, kind: str, *, listed: bool) -> _Sourced:
    """A scanned dataset of one source over a folder of one file."""
    folder = (tmp_path / "share").resolve()
    folder.mkdir()
    name = _fill(tmp_path, folder, kind)
    sourced = _declared_over(
        make_dataset(tmp_path), folder, kind, (name,) if listed else ()
    )
    assert sourced.scan() == ()
    assert sourced.rows() == 1
    return sourced


def _empty(folder: Path, away: Path) -> None:
    away.mkdir()
    for child in folder.iterdir():
        _ = child.rename(away / child.name)


def _refill(folder: Path, away: Path) -> None:
    for child in away.iterdir():
        _ = child.rename(folder / child.name)


def _unlistable(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    """Refuse every listing of *folder*, as a share whose mount has failed does."""
    scandir = os.scandir

    def refusing(path: str | os.PathLike[str] = ".") -> Iterator[os.DirEntry[str]]:
        if os.fspath(path) == str(folder):
            raise PermissionError(errno.EACCES, "Permission denied", str(folder))
        return scandir(path)

    monkeypatch.setattr(os, "scandir", refusing)


@pytest.mark.parametrize("listed", [False, True], ids=["folder", "files"])
@pytest.mark.parametrize("kind", SOURCE_KINDS)
class TestAnEmptyFolderKeepsItsRows:
    """The empty folder that an unmounted share leaves behind drops nothing."""

    def test_an_emptied_folder_keeps_the_index_until_it_is_filled(
        self, tmp_path: Path, kind: str, listed: bool
    ) -> None:
        sourced = _sourced(tmp_path, kind, listed=listed)
        written = sourced.index.read_bytes()
        _empty(sourced.folder, tmp_path / "away")

        (finding,) = sourced.scan()

        assert sourced.index.read_bytes() == written
        assert (finding.source, finding.problem) == ("s", "path_missing")
        assert finding.path == str(sourced.folder)
        assert "is an empty folder" in finding.message
        assert "share may not be mounted" in finding.message
        drops = (
            "`mosaic sources remove --kind labels --id s --drop-rows`"
            if kind == "series"
            else f"`mosaic scan --kind {kind} --prune-unsourced`"
        )
        assert drops in finding.message
        if kind != "series":
            assert "every other row of that kind that no present source claims" in (
                finding.message
            )

        _refill(sourced.folder, tmp_path / "away")

        assert sourced.scan() == ()
        assert sourced.index.read_bytes() == written

    def test_a_folder_that_cannot_be_listed_keeps_the_index(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        kind: str,
        listed: bool,
    ) -> None:
        sourced = _sourced(tmp_path, kind, listed=listed)
        written = sourced.index.read_bytes()
        # A listed file that is there keeps its source present, so it goes first.
        if listed:
            _empty(sourced.folder, tmp_path / "away")
            touch(sourced.folder / "other")
        _unlistable(monkeypatch, sourced.folder)

        (finding,) = sourced.scan()

        assert sourced.index.read_bytes() == written
        assert (finding.source, finding.problem) == ("s", "path_missing")
        assert "cannot be listed (Permission denied)" in finding.message

    def test_a_new_source_over_an_empty_folder_is_silent(
        self, tmp_path: Path, kind: str, listed: bool
    ) -> None:
        folder = tmp_path / "new"
        folder.mkdir()
        files = ("17/rev1/a.csv",) if listed else ()
        sourced = _declared_over(make_dataset(tmp_path), folder, kind, files)

        assert sourced.scan() == ()
        assert sourced.rows() == 0

    def test_a_folder_that_keeps_another_file_loses_the_rows_of_the_deleted(
        self, tmp_path: Path, kind: str, listed: bool
    ) -> None:
        sourced = _sourced(tmp_path, kind, listed=listed)
        _empty(sourced.folder, tmp_path / "away")
        touch(sourced.folder / "notes.txt")

        findings = sourced.scan()

        assert sourced.rows() == 0
        assert [f.problem for f in findings if f.problem == "path_missing"] == []

    def test_a_prune_does_what_it_does_for_a_missing_path(
        self, tmp_path: Path, kind: str, listed: bool
    ) -> None:
        sourced = _sourced(tmp_path, kind, listed=listed)
        _empty(sourced.folder, tmp_path / "away")

        findings = sourced.scan(prune_unsourced=True)

        assert [f.problem for f in findings] == ["path_missing"]
        # A label series is never pruned as unsourced.
        assert sourced.rows() == (1 if kind == "series" else 0)


class TestAnAbsentFolder:
    def test_a_new_source_over_an_empty_folder_beside_rows_is_silent(
        self, tmp_path: Path
    ) -> None:
        sourced = _sourced(tmp_path, "tracks", listed=False)
        new = tmp_path / "new"
        new.mkdir()
        _ = _declared_over(sourced.dataset, new, "tracks", source_id="new")

        assert sourced.scan() == ()

    def test_a_folder_that_cannot_be_listed_is_reported_without_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder = (tmp_path / "new").resolve()
        touch(folder / "a.npy")
        sourced = _declared_over(make_dataset(tmp_path), folder, "tracks")
        _unlistable(monkeypatch, folder)

        assert problems(sourced.scan()) == ["path_missing"]
        assert sourced.rows() == 0

    def test_a_folder_of_one_empty_folder_is_not_empty(self, tmp_path: Path) -> None:
        sourced = _sourced(tmp_path, "tracks", listed=False)
        _empty(sourced.folder, tmp_path / "away")
        (sourced.folder / "sub").mkdir()

        assert sourced.scan() == ()
        assert sourced.rows() == 0

    @pytest.mark.parametrize("kind", SOURCE_KINDS)
    def test_a_scan_asks_each_source_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        sourced = _sourced(tmp_path, kind, listed=False)
        asked: list[Path] = []

        def counting(path: Path, listed: Sequence[str] = ()) -> SourceAbsence | None:
            asked.append(path)
            return source_absence(path, listed)

        monkeypatch.setattr("mosaic.core.dataset.source_absence", counting)

        _ = sourced.scan()

        assert asked == [sourced.folder, sourced.folder]

    def test_reassign_keeps_the_rows_of_an_empty_folder(self, tmp_path: Path) -> None:
        sourced = _sourced(tmp_path, "media", listed=False)
        written = sourced.index.read_bytes()
        _empty(sourced.folder, tmp_path / "away")

        scanned = sourced.dataset.scan_media(reassign=True)

        assert problems(scanned.findings) == ["path_missing"]
        assert sourced.index.read_bytes() == written


class TestTheClocksOfAnEmptyFolder:
    @pytest.mark.parametrize("state", ["empty", "unlistable"])
    def test_a_current_entry_is_left_as_it_is(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
    ) -> None:
        dataset = sourced_stores(tmp_path, a="A", b="B")
        _ = dataset.scan_media()
        media = dataset.get_root("media_raw") / "index.csv"
        written = clock_files(dataset), media.read_bytes()
        folder = (tmp_path / "a").resolve()
        if state == "empty":
            _empty(folder, tmp_path / "away")
        else:
            _unlistable(monkeypatch, folder)

        scanned = dataset.scan_media()

        assert problems(scanned.findings) == ["path_missing"]
        assert scanned.clocks.unchanged == (("", "rec"),)
        assert (clock_files(dataset), media.read_bytes()) == written
        clocks = read_entry_clocks(dataset, [("", "rec")])[("", "rec")]
        assert list(clocks.clocks) == ["A", "B"]

    def test_the_build_of_a_scan_takes_what_the_scan_found(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataset = sourced_stores(tmp_path, a="A", b="B")
        asked: list[Path] = []

        def counting(path: Path, listed: Sequence[str] = ()) -> SourceAbsence | None:
            asked.append(path)
            return source_absence(path, listed)

        monkeypatch.setattr("mosaic.core.dataset.source_absence", counting)
        monkeypatch.setattr("mosaic.core.pipeline.clock_build.source_absence", counting)

        scanned = dataset.scan_media()

        assert scanned.clocks.built == (("", "rec"),)
        folders = [(tmp_path / "a").resolve(), (tmp_path / "b").resolve()]
        assert asked == [*folders, *folders]

    def test_a_full_build_names_the_empty_folder_and_keeps_the_clocks(
        self, tmp_path: Path
    ) -> None:
        dataset = sourced_stores(tmp_path, a="A", b="B")
        _ = dataset.scan_media()
        written = clock_files(dataset)
        folder = (tmp_path / "a").resolve()
        _empty(folder, tmp_path / "away")

        report = dataset.build_clocks()

        message = report.failed[("", "rec")].message
        assert f"the path {folder} of the media source 'a' is an empty folder" in (
            message
        )
        assert clock_files(dataset) == written

    def test_a_companion_below_an_empty_folder_is_not_compared(
        self, tmp_path: Path
    ) -> None:
        times = frame_times(10)
        dataset = frametimes_views(tmp_path, {"a": times, "b": times}, "timestamps")
        assert not dataset.build_clocks().failed
        written = clock_files(dataset)
        _empty(views_dir(dataset), tmp_path / "away")

        report = dataset.build_clocks(only_stale=True)

        assert not report.failed, report.failed
        assert report.unchanged == (("", "rec"),)
        assert clock_files(dataset) == written


class TestThePublicScanClaim:
    def test_a_present_source_replaces_what_it_claims(self, tmp_path: Path) -> None:
        sourced = _sourced(tmp_path, "tracks", listed=False)
        (source,) = sourced.dataset.scan_sources("tracks")

        claim = sourced.dataset.scan_claim(source)

        assert claim.claims(sourced.folder / "a.npy")

    @pytest.mark.parametrize("state", ["missing", "empty", "unlistable"])
    def test_an_absent_source_replaces_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
    ) -> None:
        sourced = _sourced(tmp_path, "tracks", listed=False)
        (source,) = sourced.dataset.scan_sources("tracks")
        _make_absent(sourced.folder, tmp_path / "away", state, monkeypatch)

        assert not sourced.dataset.scan_claim(source)
        assert sourced.dataset.source_claim(source)


def _make_absent(
    folder: Path, away: Path, state: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if state == "missing":
        _ = folder.rename(away)
    elif state == "empty":
        _empty(folder, away)
    else:
        _unlistable(monkeypatch, folder)


def _named_command(message: str) -> list[str]:
    (command,) = re.findall(r"`mosaic ([^`]*)`", message)
    return shlex.split(command)


@pytest.mark.parametrize("state", ["missing", "empty", "unlistable"])
@pytest.mark.parametrize("listed", [False, True], ids=["folder", "files"])
class TestTheMessageOfAnAbsentSeriesSource:
    def test_the_command_that_it_names_drops_the_rows(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        listed: bool,
        state: str,
    ) -> None:
        sourced = _sourced(tmp_path, "series", listed=listed)
        if listed and state == "unlistable":
            _empty(sourced.folder, tmp_path / "listed")
            touch(sourced.folder / "other")
        _make_absent(sourced.folder, tmp_path / "away", state, monkeypatch)

        (finding,) = sourced.scan()

        assert "--prune-unsourced" not in finding.message
        assert "is never pruned as unsourced" in finding.message
        command = _named_command(finding.message)
        assert command == [
            "sources",
            "remove",
            "--kind",
            "labels",
            "--id",
            "s",
            "--drop-rows",
        ]
        manifest = str(sourced.dataset.manifest_path)
        result = CliRunner().invoke(app, [*command, "-m", manifest])
        assert result.exit_code == 0, result.output
        assert sourced.rows() == 0


def test_the_warning_of_a_new_series_source_names_the_removal(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path)

    result = CliRunner().invoke(
        app,
        [
            "sources",
            "add",
            "-m",
            str(dataset.manifest_path),
            "--kind",
            "labels",
            "--series",
            "keypoints",
            "--path",
            str(tmp_path / "never"),
            "--id",
            "s",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "`mosaic sources remove --kind labels --id s --drop-rows`" in result.output
    assert "--prune-unsourced" not in result.output


def _two_raw_sources(tmp_path: Path) -> tuple[Dataset, Path, Path]:
    """A scanned dataset whose tracks sources each indexed one file."""
    dataset = make_dataset(tmp_path)
    first, second = (tmp_path / "first").resolve(), (tmp_path / "second").resolve()
    touch(first / "one.npy", second / "moved.npy")
    for folder in (first, second):
        dataset.add_scan_source(
            TracksScanSource(id=folder.name, path=str(folder), patterns=("*.npy",))
        )
    _ = dataset.scan_tracks()
    return dataset, first, second


class TestARowOfAnAbsentSourceNamedTwice:
    """A file moved out of a folder that it leaves empty is still indexed there."""

    @pytest.mark.parametrize("only", [(), ("first",)], ids=["all", "restricted"])
    @pytest.mark.parametrize("left", ["empty", "missing"])
    def test_the_refusal_names_the_prune_that_drops_the_row(
        self, tmp_path: Path, left: str, only: tuple[str, ...]
    ) -> None:
        dataset, first, second = _two_raw_sources(tmp_path)
        _ = (second / "moved.npy").rename(first / "moved.npy")
        if left == "missing":
            second.rmdir()

        with pytest.raises(RawEntryNamedTwice) as refused:
            _ = dataset.scan_tracks(only=only)

        message = str(refused.value)
        assert f"The row of {second / 'moved.npy'} is kept" in message
        assert "source 'second'" in message
        assert _named_command(message) == [
            "scan",
            "--kind",
            "tracks",
            "--prune-unsourced",
        ]
        assert message.index("A share may not be mounted") < message.index("`mosaic")
        assert "scan again once it is back" in message
        assert "drops every row of that kind that no present source claims" in message

        _ = dataset.scan_tracks(prune_unsourced=True)

        assert tracks_names(dataset) == {"one.npy", "moved.npy"}
        _ = dataset.scan_tracks()
        assert tracks_names(dataset) == {"one.npy", "moved.npy"}

    def test_two_present_files_name_no_prune(self, tmp_path: Path) -> None:
        dataset, first, _second = _two_raw_sources(tmp_path)
        touch(first / "moved.npy")

        with pytest.raises(RawEntryNamedTwice) as refused:
            _ = dataset.scan_tracks()

        assert "prune-unsourced" not in str(refused.value)

    def test_the_refusal_asks_a_scanned_source_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataset, first, second = _two_raw_sources(tmp_path)
        _ = (second / "moved.npy").rename(first / "moved.npy")
        asked: list[Path] = []

        def counting(path: Path, listed: Sequence[str] = ()) -> SourceAbsence | None:
            asked.append(path)
            return source_absence(path, listed)

        monkeypatch.setattr("mosaic.core.dataset.source_absence", counting)

        with pytest.raises(RawEntryNamedTwice):
            _ = dataset.scan_tracks()

        assert asked == [first, second]


def _nested(tmp_path: Path, kind: str) -> tuple[Dataset, Path, Path]:
    """A scanned dataset of a source ``inner`` whose folder is in that of ``outer``."""
    dataset = make_dataset(tmp_path)
    outer = (tmp_path / "data").resolve()
    inner = outer / "share"
    first, second = ("npy", "npz") if kind == "tracks" else ("csv", "pkl")
    touch(outer / f"a.{first}", outer / f"gone.{first}", inner / f"b.{second}")
    source_type = TracksScanSource if kind == "tracks" else LabelsScanSource
    dataset.add_scan_source(
        source_type(id="outer", path=str(outer), patterns=(f"*.{first}",))
    )
    dataset.add_scan_source(
        source_type(id="inner", path=str(inner), patterns=(f"*.{second}",))
    )
    _ = _scan_raw(dataset, kind)
    return dataset, outer, inner


def _scan_raw(
    dataset: Dataset, kind: str, only: tuple[str, ...] = ()
) -> tuple[ScanFinding, ...]:
    scan = dataset.scan_tracks if kind == "tracks" else dataset.scan_labels
    return scan(only=only).findings


def _indexed(dataset: Dataset, kind: str) -> set[str]:
    index = dataset.get_root(f"{kind}_raw") / "index.csv"
    return {Path(str(row["abs_path"])).stem for row in read_tracks_raw_index(index)}


@pytest.mark.parametrize("only", [(), ("outer",)], ids=["all", "restricted"])
@pytest.mark.parametrize("kind", ["tracks", "labels"])
class TestAnAbsentSourceNestedInAnother:
    @pytest.mark.parametrize("state", ["empty", "missing"])
    def test_a_rescan_of_the_outer_source_keeps_the_inner_rows(
        self, tmp_path: Path, kind: str, only: tuple[str, ...], state: str
    ) -> None:
        dataset, outer, inner = _nested(tmp_path, kind)
        _empty(inner, tmp_path / "away")
        if state == "missing":
            inner.rmdir()
        next(outer.glob("gone.*")).unlink()

        findings = _scan_raw(dataset, kind, only)

        assert _indexed(dataset, kind) == {"a", "b"}
        assert [f.source for f in findings] == ([] if only else ["inner"])

    def test_a_present_inner_source_is_not_asked_without_a_gone_file(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        kind: str,
        only: tuple[str, ...],
    ) -> None:
        dataset, outer, inner = _nested(tmp_path, kind)
        asked = _counted(monkeypatch)

        _ = _scan_raw(dataset, kind, only)

        once = [outer] if only else [outer, inner]
        assert asked == [*once, *once]


def _counted(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """The paths whose absence a scan asks, in order."""
    asked: list[Path] = []

    def counting(path: Path, listed: Sequence[str] = ()) -> SourceAbsence | None:
        asked.append(path)
        return source_absence(path, listed)

    monkeypatch.setattr("mosaic.core.dataset.source_absence", counting)
    monkeypatch.setattr("mosaic.core.pipeline.clock_build.source_absence", counting)
    return asked


def _emptied_after_the_first_question(
    monkeypatch: pytest.MonkeyPatch, folder: Path, away: Path
) -> list[Path]:
    """Empty *folder* once a scan has asked for it, as a share that goes away."""
    asked: list[Path] = []

    def asking(path: Path, listed: Sequence[str] = ()) -> SourceAbsence | None:
        answer = source_absence(path, listed)
        asked.append(path)
        if path == folder and asked.count(folder) == 1:
            _empty(folder, away)
        return answer

    monkeypatch.setattr("mosaic.core.dataset.source_absence", asking)
    return asked


def _emptied_after_the_walk(
    monkeypatch: pytest.MonkeyPatch,
    folder: Path,
    away: Path,
    *,
    during: OSError | None = None,
    at: int = 2,
) -> None:
    """Empty *folder* after the walk that a media scan probes from.

    The first walk of the source builds its claim and the second finds its files.
    """
    walk: Callable[[Dataset, Sequence[Path], set[str], bool], object] = vars(
        dataset_module
    )["_walk_media"]
    walked: list[Path] = []

    def walking(
        ds: Dataset, search: Sequence[Path], exts: set[str], recursive: bool
    ) -> object:
        found = walk(ds, search, exts, recursive)
        if list(search) == [folder]:
            walked.append(folder)
            if len(walked) == at:
                _empty(folder, away)
                if during is not None:
                    raise during
        return found

    monkeypatch.setattr(dataset_module, "_walk_media", walking)


class TestAShareThatGoesAwayDuringTheScan:
    @pytest.mark.parametrize("kind", SOURCE_KINDS)
    def test_a_folder_emptied_after_the_first_question_keeps_its_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        sourced = _sourced(tmp_path, kind, listed=False)
        written = sourced.index.read_bytes()
        asked = _emptied_after_the_first_question(
            monkeypatch, sourced.folder, tmp_path / "away"
        )

        (finding,) = sourced.scan()

        assert sourced.index.read_bytes() == written
        assert (finding.source, finding.problem) == ("s", "path_missing")
        assert "is an empty folder" in finding.message
        assert asked == [sourced.folder, sourced.folder]

    def test_a_folder_emptied_after_the_walk_of_a_media_scan_keeps_its_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sourced = _sourced(tmp_path, "media", listed=False)
        written = sourced.index.read_bytes()
        _emptied_after_the_walk(monkeypatch, sourced.folder, tmp_path / "away")

        findings = sourced.scan()

        assert problems(findings) == ["path_missing"]
        assert sourced.index.read_bytes() == written

    def test_the_pattern_of_a_source_that_went_away_is_not_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder = (tmp_path / "share").resolve()
        _ = write_clocked_store(folder, "A", frame_times(10))
        touch(folder / "unnamed.mp4")
        dataset = make_dataset(tmp_path)
        declare_source(dataset, folder, entry_pattern=r"(?P<sequence>x)_y\.mp4")
        _ = dataset.scan_media()
        index = dataset.get_root("media_raw") / "index.csv"
        written = index.read_bytes()
        _emptied_after_the_walk(monkeypatch, folder, tmp_path / "away")

        scanned = dataset.scan_media()

        assert problems(scanned.findings) == ["path_missing"]
        assert index.read_bytes() == written

    @pytest.mark.parametrize("kind", ["media", "tracks"])
    def test_nothing_that_the_source_gave_the_scan_is_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        sourced = _sourced(tmp_path, kind, listed=False)
        written = sourced.index.read_bytes()
        if kind == "media":
            _ = write_clocked_store(sourced.folder, "B", frame_times(10))
            shutil.rmtree(sourced.folder / "rec.A")
        else:
            touch(sourced.folder / "b.npy")
            (sourced.folder / "a.npy").unlink()
        asked: list[Path] = []

        def gone_when_asked_again(
            path: Path, listed: Sequence[str] = ()
        ) -> SourceAbsence | None:
            asked.append(path)
            if len(asked) == 1:
                return source_absence(path, listed)
            return SourceAbsence(path, "missing")

        monkeypatch.setattr("mosaic.core.dataset.source_absence", gone_when_asked_again)

        (finding,) = sourced.scan()

        assert finding.problem == "path_missing"
        assert sourced.index.read_bytes() == written

    def test_a_present_source_is_asked_twice_and_an_absent_one_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sourced = _sourced(tmp_path, "tracks", listed=False)
        asked = _counted(monkeypatch)

        _ = sourced.scan()

        assert asked == [sourced.folder, sourced.folder]
        _empty(sourced.folder, tmp_path / "away")
        asked.clear()

        _ = sourced.scan()

        assert asked == [sourced.folder]

    def test_an_empty_folder_without_rows_that_went_away_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder = (tmp_path / "share").resolve()
        touch(folder / "a.npy")
        sourced = _declared_over(make_dataset(tmp_path), folder, "tracks")
        _ = _emptied_after_the_first_question(monkeypatch, folder, tmp_path / "away")

        (finding,) = sourced.scan()

        assert "is an empty folder" in finding.message
        assert sourced.rows() == 0

    def test_a_listed_file_of_a_source_that_went_away_is_not_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sourced = _sourced(tmp_path, "tracks", listed=True)
        _ = _emptied_after_the_first_question(
            monkeypatch, sourced.folder, tmp_path / "away"
        )

        assert problems(sourced.scan()) == ["path_missing"]

    @pytest.mark.parametrize("kind", ["tracks", "labels"])
    def test_a_nested_source_emptied_after_its_first_question_keeps_its_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        dataset, _outer, inner = _nested(tmp_path, kind)
        _ = _emptied_after_the_first_question(monkeypatch, inner, tmp_path / "away")

        findings = _scan_raw(dataset, kind)

        assert [f.source for f in findings] == ["inner"]
        assert _indexed(dataset, kind) == {"a", "gone", "b"}

    def test_the_clock_build_takes_the_later_answer(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataset = sourced_stores(tmp_path, a="A", b="B")
        _ = dataset.scan_media()
        written = clock_files(dataset)
        shutil.rmtree(tmp_path / "b" / "rec.B")
        _ = write_clocked_store((tmp_path / "b").resolve(), "B", frame_times(14))
        folder = (tmp_path / "a").resolve()
        _emptied_after_the_walk(monkeypatch, folder, tmp_path / "away")

        scanned = dataset.scan_media()

        message = scanned.clocks.failed[("", "rec")].message
        assert f"the path {folder} of the media source 'a' is an empty folder" in (
            message
        )
        assert clock_files(dataset) == written


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a folder of any mode")
@pytest.mark.parametrize("kind", ["media", "tracks"])
class TestAFolderOfListedFilesThatCannotBeListed:
    """A folder that can be entered and not listed still gives the files it names."""

    def test_a_listed_file_that_is_there_is_indexed(
        self, tmp_path: Path, kind: str
    ) -> None:
        folder = (tmp_path / "share").resolve()
        folder.mkdir()
        name = _fill(tmp_path, folder, kind)
        sourced = _declared_over(make_dataset(tmp_path), folder, kind, (name,))
        folder.chmod(0o311)
        try:
            findings = sourced.scan()
        finally:
            folder.chmod(0o755)

        assert findings == ()
        assert sourced.rows() == 1

    def test_without_a_listed_file_the_source_is_absent(
        self, tmp_path: Path, kind: str
    ) -> None:
        sourced = _sourced(tmp_path, kind, listed=True)
        written = sourced.index.read_bytes()
        _empty(sourced.folder, tmp_path / "away")
        touch(sourced.folder / "other")
        sourced.folder.chmod(0o311)
        try:
            (finding,) = sourced.scan()
        finally:
            sourced.folder.chmod(0o755)

        assert "cannot be listed" in finding.message
        assert sourced.index.read_bytes() == written


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a folder of any mode")
def test_a_clock_build_reads_listed_stores_that_cannot_be_listed(
    tmp_path: Path,
) -> None:
    dataset = clock_dataset(tmp_path)
    folders: list[Path] = []
    for name, serial in (("a", "A"), ("b", "B")):
        folder = (tmp_path / name).resolve()
        _ = write_clocked_store(folder, serial, frame_times(10))
        dataset.add_scan_source(
            MediaScanSource(id=name, path=str(folder), files=(f"rec.{serial}",))
        )
        folders.append(folder)
    assert not dataset.scan_media().clocks.failed
    for folder in folders:
        folder.chmod(0o311)
    try:
        report = dataset.build_clocks()
    finally:
        for folder in folders:
            folder.chmod(0o755)

    assert not report.failed, report.failed
    assert report.built == (("", "rec"),)


def _indexes(dataset: Dataset) -> dict[str, bytes]:
    """Each index of the raw and media roots, by its path below the dataset."""
    return {
        str(path): path.read_bytes()
        for root in ("media_raw", "tracks_raw", "labels_raw")
        for path in sorted(dataset.get_root(root).rglob("index.csv"))
    }


class TestAShareThatGoesAwayAfterTheLastMeasurement:
    """A row that is there can be measured wrong once the share is gone."""

    def test_before_the_identity_of_a_store_is_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder = (tmp_path / "share").resolve()
        for serial in "AB":
            _ = write_clocked_store(folder, serial, frame_times(10))
        dataset = make_dataset(tmp_path)
        declare_source(dataset, folder)
        _ = dataset.scan_media()
        written = _indexes(dataset)
        probe = imgstore_io.imgstore_probe

        def probing(path: Path) -> object:
            measured = probe(path)
            if path.name == "rec.B" and any(folder.iterdir()):
                _empty(folder, tmp_path / "away")
            return measured

        monkeypatch.setattr(imgstore_io, "imgstore_probe", probing)

        scanned = dataset.scan_media()

        assert problems(scanned.findings) == ["path_missing"]
        assert _indexes(dataset) == written

    def test_while_the_companions_are_listed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        folder = (tmp_path / "share").resolve()
        touch(folder / "a.npy")
        dataset = make_dataset(tmp_path)
        dataset.add_scan_source(
            TracksScanSource(id="s", path=str(folder), patterns=("*.npy",), md5=False)
        )
        gone: list[bool] = []

        def listing(
            path: Path, rule: CompanionRule, digest: Callable[[Path], str]
        ) -> tuple[CompanionRecord, ...]:
            if gone:
                _empty(folder, tmp_path / "away")
                return ()
            return (CompanionRecord(name="a.csv", size_bytes=1, mtime_iso="t", md5=""),)

        monkeypatch.setattr("mosaic.core.dataset.companion_records", listing)
        _ = dataset.scan_tracks()
        written = _indexes(dataset)
        gone.append(True)

        scanned = dataset.scan_tracks()

        assert problems(scanned.findings) == ["path_missing"]
        assert _indexes(dataset) == written


def _gone_as_it_is_read(
    monkeypatch: pytest.MonkeyPatch, name: str, folder: Path, away: Path
) -> None:
    """Empty *folder* as the dataset calls *name*, which then fails on the file."""
    real: Callable[..., object] = vars(dataset_module)[name]

    def reading(*args: object, **kwargs: object) -> object:
        if folder.exists() and any(folder.iterdir()):
            _empty(folder, away)
        return real(*args, **kwargs)

    monkeypatch.setattr(dataset_module, name, reading)


class TestAFileErrorOfAShareThatWentAway:
    def test_during_the_checksums_the_later_kinds_are_scanned(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sourced = _sourced(tmp_path, "tracks", listed=False)
        notes = (tmp_path / "notes").resolve()
        touch(notes / "a.csv")
        sourced.dataset.add_scan_source(
            LabelsScanSource(id="notes", path=str(notes), patterns=("*.csv",))
        )
        written = sourced.index.read_bytes()
        touch(sourced.folder / "b.npy")
        _gone_as_it_is_read(
            monkeypatch, "md5_digest", sourced.folder, tmp_path / "away"
        )
        manifest = str(sourced.dataset.manifest_path)

        result = CliRunner().invoke(app, ["scan", "-m", manifest])

        assert result.exit_code == 0, result.output
        assert "is an empty folder" in result.output
        assert sourced.index.read_bytes() == written
        labels = sourced.dataset.get_root("labels_raw") / "index.csv"
        assert len(read_tracks_raw_index(labels)) == 1

    def test_while_a_revision_of_a_series_is_read(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sourced = _sourced(tmp_path, "series", listed=False)
        written = sourced.index.read_bytes()
        _gone_as_it_is_read(
            monkeypatch, "row_for_revision_file", sourced.folder, tmp_path / "away"
        )

        (finding,) = sourced.scan()

        assert finding.problem == "path_missing"
        assert sourced.index.read_bytes() == written

    @pytest.mark.parametrize("pattern", [None, r"(?P<sequence>x)_y\.mp4"])
    def test_while_the_media_are_walked(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pattern: str | None
    ) -> None:
        folder = (tmp_path / "share").resolve()
        _ = write_clocked_store(folder, "A", frame_times(10))
        dataset = make_dataset(tmp_path)
        declare_source(dataset, folder, entry_pattern=pattern)
        _ = dataset.scan_media()
        written = _indexes(dataset)
        _emptied_after_the_walk(
            monkeypatch, folder, tmp_path / "away", during=OSError(errno.EIO, "I/O")
        )

        scanned = dataset.scan_media()

        assert problems(scanned.findings) == ["path_missing"]
        assert _indexes(dataset) == written

    def test_while_the_companions_are_listed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sourced = _sourced(tmp_path, "tracks", listed=False)
        written = sourced.index.read_bytes()

        def listing(
            path: Path, rule: CompanionRule, digest: Callable[[Path], str]
        ) -> tuple[CompanionRecord, ...]:
            _empty(sourced.folder, tmp_path / "away")
            raise OSError(errno.EIO, "I/O error", str(path))

        monkeypatch.setattr(dataset_module, "companion_records", listing)

        (finding,) = sourced.scan()

        assert finding.problem == "path_missing"
        assert sourced.index.read_bytes() == written

    @pytest.mark.parametrize("prune", [False, True])
    def test_during_the_walk_that_builds_the_claim_of_a_media_source(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, prune: bool
    ) -> None:
        sourced = _sourced(tmp_path, "media", listed=False)
        written = _indexes(sourced.dataset)
        _emptied_after_the_walk(
            monkeypatch,
            sourced.folder,
            tmp_path / "away",
            during=OSError(errno.ESTALE, "Stale file handle"),
            at=1,
        )

        if prune:
            with pytest.raises(ValueError, match="Nothing was written"):
                _ = sourced.scan(prune_unsourced=True)
        else:
            assert problems(sourced.scan()) == ["path_missing"]

        assert _indexes(sourced.dataset) == written

    def test_of_the_claim_walk_of_a_media_source_that_is_there_is_raised(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sourced = _sourced(tmp_path, "media", listed=False)
        stale = OSError(errno.ESTALE, "Stale file handle")

        def walking(*_: object) -> object:
            raise stale

        monkeypatch.setattr(dataset_module, "_walk_media", walking)

        with pytest.raises(OSError) as raised:
            _ = sourced.scan()

        assert raised.value is stale

    def test_of_a_source_that_is_there_is_raised(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sourced = _sourced(tmp_path, "tracks", listed=False)
        touch(sourced.folder / "b.npy")

        def failing(path: Path) -> str:
            raise OSError(errno.EIO, "I/O error", str(path))

        monkeypatch.setattr("mosaic.core.dataset.md5_digest", failing)

        with pytest.raises(OSError, match="I/O error"):
            _ = sourced.scan()


@pytest.mark.parametrize("kind", SOURCE_KINDS)
class TestAPruneOfAShareThatGoesAway:
    def test_is_refused_and_writes_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
    ) -> None:
        sourced = _sourced(tmp_path, kind, listed=False)
        written = _indexes(sourced.dataset)
        _ = _emptied_after_the_first_question(
            monkeypatch, sourced.folder, tmp_path / "away"
        )

        with pytest.raises(ValueError) as refused:
            _ = sourced.scan(prune_unsourced=True)

        message = str(refused.value)
        assert f"source 's': {sourced.folder} is an empty folder" in message
        assert "A share may have gone away" in message
        assert "Nothing was written" in message
        assert "Scan again once it is back" in message
        assert _indexes(sourced.dataset) == written


def test_a_prune_writes_no_source_of_the_kind_when_one_goes_away(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, first, second = _two_raw_sources(tmp_path)
    touch(first / "new.npy")
    written = _indexes(dataset)
    _ = _emptied_after_the_first_question(monkeypatch, second, tmp_path / "away")

    with pytest.raises(ValueError, match="source 'second'"):
        _ = dataset.scan_tracks(prune_unsourced=True)

    assert _indexes(dataset) == written


@pytest.mark.parametrize("kind", SOURCE_KINDS)
def test_a_prune_of_a_source_that_is_absent_at_the_start_says_what_it_did(
    tmp_path: Path, kind: str
) -> None:
    sourced = _sourced(tmp_path, kind, listed=False)
    _ = sourced.folder.rename(tmp_path / "away")

    (finding,) = sourced.scan(prune_unsourced=True)

    if kind == "series":
        assert "are kept" in finding.message
        assert sourced.rows() == 1
    else:
        assert "--prune-unsourced drops its indexed rows" in finding.message
        assert "kept" not in finding.message
        assert sourced.rows() == 0


def test_two_files_of_one_entry_are_refused_before_a_file_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset, first, second = _two_raw_sources(tmp_path)
    touch(first / "twice.npy", second / "twice.npy")
    read: list[Path] = []

    def reading(path: Path) -> str:
        read.append(path)
        return "0"

    monkeypatch.setattr("mosaic.core.dataset.md5_digest", reading)

    with pytest.raises(RawEntryNamedTwice):
        _ = dataset.scan_tracks()

    assert read == []


@pytest.mark.parametrize("state", ["present", "absent"])
def test_no_claim_of_another_source_is_built_under_the_index_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    dataset, outer, inner = _nested(tmp_path, "labels")
    if state == "absent":
        _empty(inner, tmp_path / "away")
        next(outer.glob("gone.*")).unlink()
    write = dataset_module.write_index_file
    claim = Dataset.source_claim
    locked: list[bool] = []
    built: list[str] = []

    def writing(*args: object, **kwargs: object) -> object:
        locked.append(True)
        try:
            real: Callable[..., object] = write
            return real(*args, **kwargs)
        finally:
            _ = locked.pop()

    def claiming(self: Dataset, source: ScanSource) -> ScanClaim:
        if locked:
            built.append(source.id)
        return claim(self, source)

    monkeypatch.setattr(dataset_module, "write_index_file", writing)
    monkeypatch.setattr(Dataset, "source_claim", claiming)

    _ = dataset.scan_labels(only=("outer",))

    assert built == []
