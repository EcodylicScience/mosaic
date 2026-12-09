"""What the media walk does with the files a file source lists.

A file source claims the files it lists and no others, so a listed file is probed
whatever its suffix, as the tracks walk indexes a listed file its patterns miss.
A listed file that a rule skips is a ``listed_file_skipped`` finding.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

from mosaic.core.dataset import Dataset, new_dataset_manifest
from mosaic.core.manifest import MediaScanSource
from mosaic.core.pipeline.preprocess_layout import media_variants_root

VideoWriter = Callable[..., None]


def make_dataset(tmp_path: Path) -> Dataset:
    manifest = new_dataset_manifest(name="media-scan", base_dir=tmp_path / "ds")
    return Dataset(manifest_path=manifest).load()


def indexed_names(dataset: Dataset) -> set[str]:
    return {
        Path(str(row["abs_path"])).name
        for row in dataset.read_media_index()
        if row.get("abs_path")
    }


class TestListedFileSuffix:
    def test_a_file_source_indexes_a_listed_mkv_and_mp4(
        self, tmp_path: Path, write_cfr_mp4: VideoWriter
    ) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "nas"
        write_cfr_mp4(folder / "c.mp4")
        _ = shutil.copy(folder / "c.mp4", folder / "a.mkv")
        dataset.add_scan_source(
            MediaScanSource(id="s", path=str(folder), files=("a.mkv", "c.mp4"))
        )

        scanned = dataset.scan_media()

        assert indexed_names(dataset) == {"a.mkv", "c.mp4"}
        assert scanned.findings == ()

    def test_a_directory_source_keeps_its_extension_filter(
        self, tmp_path: Path, write_cfr_mp4: VideoWriter
    ) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "nas"
        write_cfr_mp4(folder / "c.mp4")
        _ = shutil.copy(folder / "c.mp4", folder / "a.mkv")
        dataset.add_scan_source(MediaScanSource(id="s", path=str(folder)))

        scanned = dataset.scan_media()

        assert indexed_names(dataset) == {"c.mp4"}
        assert scanned.findings == ()


class TestListedFileSkipped:
    def test_a_listed_resource_fork_is_reported(
        self, tmp_path: Path, write_cfr_mp4: VideoWriter
    ) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "nas"
        write_cfr_mp4(folder / "a.mp4")
        _ = shutil.copy(folder / "a.mp4", folder / "._a.mp4")
        dataset.add_scan_source(
            MediaScanSource(id="s", path=str(folder), files=("a.mp4", "._a.mp4"))
        )

        scanned = dataset.scan_media()

        (finding,) = scanned.findings
        assert finding.kind == "media"
        assert finding.source == "s"
        assert finding.problem == "listed_file_skipped"
        assert finding.path == str(folder / "._a.mp4")
        assert indexed_names(dataset) == {"a.mp4"}

    def test_a_listed_tracker_file_is_reported(
        self, tmp_path: Path, write_cfr_mp4: VideoWriter
    ) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "nas"
        write_cfr_mp4(folder / "a.mp4")
        write_cfr_mp4(folder / "_tracking" / "debug.mp4")
        dataset.add_scan_source(
            MediaScanSource(
                id="s", path=str(folder), files=("a.mp4", "_tracking/debug.mp4")
            )
        )

        scanned = dataset.scan_media()

        (finding,) = scanned.findings
        assert finding.problem == "listed_file_skipped"
        assert finding.path == str(folder / "_tracking" / "debug.mp4")
        assert indexed_names(dataset) == {"a.mp4"}

    def test_a_listed_media_variant_is_reported(
        self, tmp_path: Path, write_cfr_mp4: VideoWriter
    ) -> None:
        dataset = make_dataset(tmp_path)
        variants = media_variants_root(dataset)
        write_cfr_mp4(variants / "run" / "v.mp4")
        dataset.add_scan_source(
            MediaScanSource(id="s", path=str(variants), files=("run/v.mp4",))
        )

        scanned = dataset.scan_media()

        (finding,) = scanned.findings
        assert finding.problem == "listed_file_skipped"
        assert finding.path == str(variants / "run" / "v.mp4")
        assert indexed_names(dataset) == set()
