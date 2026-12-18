"""What the media walk does with the files a file source lists.

A file source claims the files it lists and no others, so a listed file is probed
whatever its suffix, as the tracks walk indexes a listed file its patterns miss.
A listed file that a rule skips is a ``listed_file_skipped`` finding.

A scan probes its new files in worker processes and probes no file that kept its
resolved path, size and mtime since the index recorded it.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import textwrap
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from multiprocessing.context import BaseContext
from pathlib import Path

import numpy as np
import pytest

from mosaic.core import dataset as dataset_module
from mosaic.core.dataset import Dataset, new_dataset_manifest
from mosaic.core.manifest import MediaScanSource
from mosaic.core.media.facts_columns import ProbeMetadata
from mosaic.core.pipeline.preprocess_layout import media_variants_root
from mosaic.core.pipeline.process_pool import CallerGuardedPool
from tests.helpers import limit_cpus_to_quota

VideoWriter = Callable[..., None]


def make_dataset(tmp_path: Path) -> Dataset:
    manifest = new_dataset_manifest(name="media-scan", base_dir=tmp_path / "ds")
    return Dataset(manifest_path=manifest).load()


def make_clips(folder: Path, write_cfr_mp4: VideoWriter, count: int) -> list[Path]:
    """Write *count* clips of different lengths, so each has its own content."""
    clips = [folder / f"clip{index:02d}.mp4" for index in range(count)]
    for index, clip in enumerate(clips):
        write_cfr_mp4(clip, frames=4 + index)
    return clips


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

    def test_a_listed_imgstore_chunk_is_reported(
        self,
        tmp_path: Path,
        write_cfr_mp4: VideoWriter,
        make_imgstore: Callable[..., tuple[Path, list[np.ndarray]]],
    ) -> None:
        dataset = make_dataset(tmp_path)
        folder = tmp_path / "nas"
        write_cfr_mp4(folder / "a.mp4")
        store, _ = make_imgstore(name="store", nframes=2, parent=folder)
        _ = shutil.copy(folder / "a.mp4", store / "000000.mp4")
        dataset.add_scan_source(
            MediaScanSource(
                id="s", path=str(folder), files=("a.mp4", "store/000000.mp4")
            )
        )

        scanned = dataset.scan_media()

        (finding,) = scanned.findings
        assert finding.problem == "listed_file_skipped"
        assert finding.path == str(store / "000000.mp4")
        assert "000000.mp4" not in indexed_names(dataset)


class ProbeSpy:
    """The paths probed in this process and the sizes of the process pools built.

    A spy on the probe stays out of a pooled run, whose workers cannot unpickle it.
    """

    def __init__(
        self, monkeypatch: pytest.MonkeyPatch, cpus: int, *, count_probes: bool = True
    ) -> None:
        self.probed: list[str] = []
        self.pool_sizes: list[int] = []
        real_probe = dataset_module.probe_video_metadata
        real_pool = dataset_module.caller_guarded_process_pool

        def probe(path: Path) -> ProbeMetadata:
            self.probed.append(path.name)
            return real_probe(path)

        def pool(
            max_workers: int, mp_context: BaseContext | None = None
        ) -> CallerGuardedPool:
            self.pool_sizes.append(max_workers)
            return real_pool(max_workers, mp_context)

        monkeypatch.setattr(dataset_module, "default_max_workers", lambda: cpus)
        if count_probes:
            monkeypatch.setattr(dataset_module, "probe_video_metadata", probe)
        monkeypatch.setattr(dataset_module, "caller_guarded_process_pool", pool)


def scan_clips(tmp_path: Path, name: str, folder: Path) -> Dataset:
    dataset = Dataset(
        manifest_path=new_dataset_manifest(name=name, base_dir=tmp_path / name)
    ).load()
    dataset.add_scan_source(MediaScanSource(id="s", path=str(folder)))
    return dataset


class TestProbePool:
    def test_a_pooled_scan_writes_the_index_of_one_worker(
        self,
        tmp_path: Path,
        write_cfr_mp4: VideoWriter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        folder = tmp_path / "nas"
        _ = make_clips(folder, write_cfr_mp4, 6)
        single = scan_clips(tmp_path, "single", folder)
        pooled = scan_clips(tmp_path, "pooled", folder)

        with monkeypatch.context() as patch:
            one_worker = ProbeSpy(patch, cpus=1)
            _ = single.scan_media()
        assert one_worker.pool_sizes == []
        assert len(one_worker.probed) == 6

        four_workers = ProbeSpy(monkeypatch, cpus=4, count_probes=False)
        _ = pooled.scan_media()
        assert four_workers.pool_sizes == [4]

        assert [row["abs_path"] for row in pooled.read_media_index()] == sorted(
            str(path) for path in folder.glob("*.mp4")
        )
        assert pooled.read_media_index() == single.read_media_index()

    def test_the_pool_has_no_more_workers_than_files_to_probe(
        self,
        tmp_path: Path,
        write_cfr_mp4: VideoWriter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        folder = tmp_path / "nas"
        _ = make_clips(folder, write_cfr_mp4, 3)
        dataset = scan_clips(tmp_path, "ds", folder)
        spy = ProbeSpy(monkeypatch, cpus=8, count_probes=False)

        _ = dataset.scan_media()

        assert spy.pool_sizes == [3]


class TestProbePoolInAPod:
    def test_a_cpu_quota_caps_the_probe_workers(
        self,
        tmp_path: Path,
        write_cfr_mp4: VideoWriter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        folder = tmp_path / "nas"
        _ = make_clips(folder, write_cfr_mp4, 8)
        dataset = scan_clips(tmp_path, "pod", folder)
        pool_sizes: list[int] = []
        real_pool = dataset_module.caller_guarded_process_pool

        def pool(
            max_workers: int, mp_context: BaseContext | None = None
        ) -> CallerGuardedPool:
            pool_sizes.append(max_workers)
            return real_pool(max_workers, mp_context)

        _ = limit_cpus_to_quota(monkeypatch, tmp_path, quota=4, processors=32)
        monkeypatch.setattr(dataset_module, "caller_guarded_process_pool", pool)

        _ = dataset.scan_media()

        assert pool_sizes == [4]


class BrokenPool:
    """A pool whose workers died as they started: every future fails the same way."""

    def __init__(self, max_workers: int, mp_context: BaseContext | None = None) -> None:
        pass

    def __enter__(self) -> BrokenPool:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def submit(
        self, _function: Callable[[Path], ProbeMetadata], _path: Path
    ) -> Future[ProbeMetadata]:
        future: Future[ProbeMetadata] = Future()
        future.set_exception(BrokenProcessPool("a worker ended abruptly"))
        return future


class TestBrokenProbePool:
    def test_a_scan_probes_inline_and_names_the_main_guard_when_the_workers_die(
        self,
        tmp_path: Path,
        write_cfr_mp4: VideoWriter,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        folder = tmp_path / "nas"
        _ = make_clips(folder, write_cfr_mp4, 3)
        reference = scan_clips(tmp_path, "reference", folder)
        broken = scan_clips(tmp_path, "broken", folder)
        monkeypatch.setattr(dataset_module, "default_max_workers", lambda: 1)
        _ = reference.scan_media()
        _ = capsys.readouterr()
        monkeypatch.setattr(dataset_module, "default_max_workers", lambda: 3)
        monkeypatch.setattr(dataset_module, "caller_guarded_process_pool", BrokenPool)

        _ = broken.scan_media()

        warning = capsys.readouterr().err
        assert 'if __name__ == "__main__":' in warning
        assert "for example" in warning
        assert broken.read_media_index() == reference.read_media_index()

    def test_a_script_without_the_main_guard_still_scans(
        self, tmp_path: Path, write_cfr_mp4: VideoWriter
    ) -> None:
        folder = tmp_path / "nas"
        _ = make_clips(folder, write_cfr_mp4, 3)
        manifest = scan_clips(tmp_path, "ds", folder).manifest_path
        script = tmp_path / "scan_script.py"
        _ = script.write_text(
            textwrap.dedent(
                f"""
                from mosaic.core.dataset import Dataset

                dataset = Dataset(manifest_path={str(manifest)!r}).load()
                dataset.scan_media()
                print(len(dataset.read_media_index()))
                """
            )
        )

        done = subprocess.run(
            [sys.executable, str(script)],
            capture_output=True,
            text=True,
            check=False,
            cwd=tmp_path,
            timeout=300,
        )

        assert done.returncode == 0, done.stderr
        assert done.stdout.strip().splitlines()[-1] == "3"


class TestRescan:
    def test_a_rescan_probes_no_unchanged_file(
        self,
        tmp_path: Path,
        write_cfr_mp4: VideoWriter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        folder = tmp_path / "nas"
        _ = make_clips(folder, write_cfr_mp4, 3)
        dataset = scan_clips(tmp_path, "ds", folder)
        _ = dataset.scan_media()
        first = dataset.read_media_index()
        spy = ProbeSpy(monkeypatch, cpus=1)

        _ = dataset.scan_media()

        assert spy.probed == []
        assert dataset.read_media_index() == first

    def test_a_rescan_probes_a_new_and_a_changed_file_only(
        self,
        tmp_path: Path,
        write_cfr_mp4: VideoWriter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        folder = tmp_path / "nas"
        clips = make_clips(folder, write_cfr_mp4, 3)
        dataset = scan_clips(tmp_path, "ds", folder)
        _ = dataset.scan_media()
        write_cfr_mp4(clips[1], frames=30)
        write_cfr_mp4(folder / "new.mp4", frames=9)
        spy = ProbeSpy(monkeypatch, cpus=1)

        _ = dataset.scan_media()

        assert sorted(spy.probed) == ["clip01.mp4", "new.mp4"]
        assert indexed_names(dataset) == {
            "clip00.mp4",
            "clip01.mp4",
            "clip02.mp4",
            "new.mp4",
        }

    def test_a_reassign_rescan_probes_every_file(
        self,
        tmp_path: Path,
        write_cfr_mp4: VideoWriter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        folder = tmp_path / "nas"
        _ = make_clips(folder, write_cfr_mp4, 3)
        dataset = scan_clips(tmp_path, "ds", folder)
        _ = dataset.scan_media()
        spy = ProbeSpy(monkeypatch, cpus=1)

        _ = dataset.scan_media(reassign=True)

        assert sorted(spy.probed) == ["clip00.mp4", "clip01.mp4", "clip02.mp4"]

    def test_an_index_media_pass_probes_no_unchanged_file(
        self,
        tmp_path: Path,
        write_cfr_mp4: VideoWriter,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        folder = tmp_path / "nas"
        _ = make_clips(folder, write_cfr_mp4, 3)
        dataset = make_dataset(tmp_path)
        _ = dataset.index_media([folder])
        spy = ProbeSpy(monkeypatch, cpus=1)

        _ = dataset.index_media([folder])

        assert spy.probed == []
