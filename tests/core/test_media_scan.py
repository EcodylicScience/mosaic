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
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from multiprocessing.context import BaseContext
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from mosaic_media import MediaProbeError

from mosaic.core import dataset as dataset_module
from mosaic.core.dataset import Dataset, new_dataset_manifest
from mosaic.core.entry import Entry
from mosaic.core.manifest import MediaScanSource, ScanSource
from mosaic.core.media.facts_columns import ProbeMetadata
from mosaic.core.pipeline.clock_build import (
    ClockBuildReport,
    ClockCamera,
    build_entry_clocks,
)
from mosaic.core.pipeline.clock_index import ClockMissing, read_entry_clocks
from mosaic.core.pipeline.index_commit import IndexBuild, write_index_file
from mosaic.core.pipeline.media_index import load_media_index_frame
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.preprocess_layout import media_variants_root
from mosaic.core.pipeline.process_pool import CallerGuardedPool
from mosaic.core.pipeline.scan_claim import ScanClaim
from mosaic.core.scan_findings import SourceAbsence
from mosaic.core.pipeline.transcode import TranscodeParams
from mosaic.core.scope import Scope
from tests.helpers import (
    clock_dataset,
    clock_files,
    clock_rows,
    declare_source,
    frame_times,
    make_dataset as make_rooted_dataset,
    limit_cpus_to_quota,
    no_entry_lost,
    originals_index_path,
    originals_rows,
    scanned_pair,
    sourced_stores,
    store_pair,
    stores_dir,
    unsynchronize,
    write_clocked_store,
    write_h264_mp4,
    write_mjpeg_avi,
    write_store_chunk,
    write_variable_rate_mp4,
)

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


# --- Clocks ---

PAIR_ENTRY = ("", "rec")
LONE_ENTRY = ("", "rec.A")
CAMERA_PATTERN = r"(?P<sequence>rec)_(?P<camera>[ab])\.(avi|mp4)"
GROUP_PATTERN = r"(?P<group>run)/(?P<sequence>[ab])_(?P<camera>[xy])\.(avi|mp4)"


def _cameras(dataset: Dataset, sequence: str = "rec") -> list[str]:
    return sorted(camera for held, camera in clock_rows(dataset) if held == sequence)


def _payloads(dataset: Dataset) -> list[str]:
    return sorted(name for name in clock_files(dataset) if name.endswith(".parquet"))


def _digest(dataset: Dataset, entry: tuple[str, str] = PAIR_ENTRY) -> str:
    return read_entry_clocks(dataset, [entry])[entry].digest


def _rate(*cameras: str) -> dict[str, object]:
    return {"kind": "rate_offset", "offset_s": dict.fromkeys(cameras, 0.0)}


def _lone_store(tmp_path: Path, clock: Mapping[str, object] | None = None) -> Dataset:
    """A scanned store without a camera, whose clock is built."""
    dataset = clock_dataset(tmp_path)
    folder = (tmp_path / "a").resolve()
    unsynchronize(write_clocked_store(folder, "A", frame_times(10)))
    declare_source(dataset, folder, clock=clock)
    _ = dataset.scan_media()
    _ = dataset.build_clocks([LONE_ENTRY])
    assert _cameras(dataset, LONE_ENTRY[1]) == [""]
    return dataset


def _declare_video_beside(dataset: Dataset, tmp_path: Path) -> None:
    """Declare a source of one video of the store's entry, which names the store."""
    folder = (tmp_path / "b").resolve()
    write_h264_mp4(folder / "rec.A_b.mp4")
    declare_source(
        dataset, folder, entry_pattern=r"(?P<sequence>rec\.A)_(?P<camera>b)\.mp4"
    )


def _transcode(dataset: Dataset, *entries: tuple[str, str]) -> None:
    with no_entry_lost(dataset):
        _ = run_op(
            dataset,
            "transcode",
            TranscodeParams(target="analysis"),
            scope=Scope(entries=list(entries)),
        )


def _three_cameras(tmp_path: Path) -> Dataset:
    """A scanned entry of cameras ``A``, ``B`` and ``C``, and a source ``other``.

    ``A`` and ``B`` are on two clocks, and ``B``'s offset and times put it 15 s
    after ``A``.
    """
    dataset = clock_dataset(tmp_path)
    for serial, start, clock in (
        ("A", 0.0, {"kind": "timestamps", "offset_s": {"A": 0.0}, "clock_id": "x"}),
        ("B", 10.0, {"kind": "timestamps", "offset_s": {"B": 5.0}, "clock_id": "y"}),
        ("C", 0.0, None),
    ):
        path = (tmp_path / serial.lower()).resolve()
        _ = write_clocked_store(path, serial, frame_times(10, start=start))
        declare_source(dataset, path, clock=clock)
    other = (tmp_path / "other").resolve()
    _ = write_clocked_store(other, "D", frame_times(10), recording="solo")
    declare_source(dataset, other)
    _ = dataset.scan_media()
    return dataset


def _remove_media_rows(dataset: Dataset, camera: str) -> None:
    """Take *camera* out of the media index, as something other than a scan can."""
    rows = originals_rows(dataset)
    kept = rows[rows["camera"] != camera]
    kept.to_csv(originals_index_path(dataset), index=False)


def _timeline(dataset: Dataset) -> dict[str, tuple[bool, list[float]]]:
    """Whether each camera of the pair entry is placed, and its session times."""
    clocks = read_entry_clocks(dataset, [PAIR_ENTRY])[PAIR_ENTRY].clocks
    return {
        camera: (clock.placed, clock.session_time.tolist())
        for camera, clock in clocks.items()
    }


def _assert_the_clocks_of_a_full_build(dataset: Dataset) -> None:
    scanned = _timeline(dataset)

    _ = dataset.build_clocks([PAIR_ENTRY])

    assert scanned == _timeline(dataset)
    assert sorted(scanned) == ["A", "B"]
    assert all(placed for placed, _ in scanned.values())
    assert scanned["B"][1][0] - scanned["A"][1][0] == pytest.approx(15.0)


class TestScanClocks:
    def test_a_synchronized_pair_gets_two_clock_rows(self, tmp_path: Path) -> None:
        dataset = sourced_stores(tmp_path, a="A", b="B")

        scanned = dataset.scan_media()

        assert len(dataset.read_media_index()) == 2
        assert _cameras(dataset) == ["A", "B"]
        assert scanned.clocks.built == (PAIR_ENTRY,)
        assert sorted(read_entry_clocks(dataset, [PAIR_ENTRY])[PAIR_ENTRY].clocks) == [
            "A",
            "B",
        ]

    def test_each_scanned_source_is_claimed_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataset = sourced_stores(tmp_path, a="A", b="B")
        asked: list[str] = []
        claim = Dataset.source_claim

        def counted(self: Dataset, source: ScanSource) -> ScanClaim:
            asked.append(source.id)
            return claim(self, source)

        monkeypatch.setattr(Dataset, "source_claim", counted)

        _ = dataset.scan_media()

        assert sorted(asked) == ["a", "b"]

    def test_stores_of_a_camera_set_are_timed_by_their_host(
        self, tmp_path: Path
    ) -> None:
        dataset = clock_dataset(tmp_path)
        for serial in "AB":
            store = write_clocked_store(
                stores_dir(tmp_path),
                serial,
                frame_times(10, start=1.6e9),
                sync=None,
            )
            unsynchronize(store)
        declare_source(dataset, stores_dir(tmp_path), camera_sets=(("A", "B"),))

        _ = dataset.scan_media()

        rows = clock_rows(dataset)
        assert sorted(rows) == [("rec", "A"), ("rec", "B")]
        assert {(row.kind, row.clock_id) for row in rows.values()} == {
            ("timestamps", "motif:none:epoch")
        }

    @pytest.mark.parametrize("declared", [True, False])
    def test_plain_videos_need_a_declaration(
        self, tmp_path: Path, requires_ffmpeg: None, declared: bool
    ) -> None:
        nas = tmp_path / "nas"
        for camera in "ab":
            write_h264_mp4(nas / f"rec_{camera}.mp4", shade="from-name")
        dataset = clock_dataset(tmp_path)
        declare_source(
            dataset,
            nas,
            entry_pattern=CAMERA_PATTERN,
            clock=_rate("a", "b") if declared else None,
        )

        scanned = dataset.scan_media()

        assert _cameras(dataset) == (["a", "b"] if declared else [])
        assert {row.kind for row in clock_rows(dataset).values()} <= {"rate_offset"}
        assert scanned.findings == ()

    def test_a_single_camera_gets_no_clock_and_keeps_a_built_one(
        self, tmp_path: Path
    ) -> None:
        dataset = sourced_stores(tmp_path, a="A")

        scanned = dataset.scan_media()

        assert clock_files(dataset) == {}
        assert scanned.clocks == ClockBuildReport()

        assert dataset.build_clocks([PAIR_ENTRY]).built == (PAIR_ENTRY,)
        built = clock_files(dataset)

        _ = dataset.scan_media()

        assert clock_files(dataset) == built

    def test_the_build_runs_outside_the_media_index_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataset = sourced_stores(tmp_path, a="A", b="B")
        media_index = dataset.get_root("media_raw") / "index.csv"
        built: list[Entry] = []

        def build(
            ds: Dataset,
            entries: Mapping[Entry, Sequence[ClockCamera]],
            *,
            only_stale: bool,
            refused: Mapping[Entry, Exception],
            claims: Mapping[str, ScanClaim] | None,
            absences: Mapping[str, SourceAbsence | None] | None,
        ) -> ClockBuildReport:
            # A write that the thread's own hold of the index would refuse.
            write_index_file(
                media_index,
                lambda _: IndexBuild(None, None),
                dataset_dir=ds.base_dir,
            )
            built.extend(entries)
            return build_entry_clocks(
                ds,
                entries,
                only_stale=only_stale,
                refused=refused,
                claims=claims,
                absences=absences,
            )

        monkeypatch.setattr("mosaic.core.dataset.build_entry_clocks", build)

        _ = dataset.scan_media()

        assert built == [PAIR_ENTRY]

    def test_a_dataset_without_a_clocks_root_is_scanned_without_clocks(
        self, tmp_path: Path
    ) -> None:
        dataset = make_rooted_dataset(
            tmp_path / "ds", roots=("media_raw", "media", "tracks")
        )
        for serial in "AB":
            _ = write_clocked_store(stores_dir(tmp_path), serial, frame_times(10))
        declare_source(dataset, stores_dir(tmp_path))

        scanned = dataset.scan_media()

        assert len(dataset.read_media_index()) == 2
        assert scanned.findings == ()
        assert scanned.clocks == ClockBuildReport()

    def test_a_second_scan_writes_no_clock_byte(self, tmp_path: Path) -> None:
        dataset = scanned_pair(tmp_path)
        written = clock_files(dataset)

        scanned = dataset.scan_media()

        assert written
        assert clock_files(dataset) == written
        assert scanned.clocks.unchanged == (PAIR_ENTRY,)

    def test_a_restricted_scan_leaves_the_clocks_of_other_sources(
        self, tmp_path: Path
    ) -> None:
        dataset = clock_dataset(tmp_path)
        for folder, recording in (("a", "one"), ("b", "two")):
            path = (tmp_path / folder).resolve()
            for serial in "AB":
                _ = write_clocked_store(
                    path, serial, frame_times(10), recording=recording
                )
            declare_source(dataset, path)
        _ = dataset.scan_media()
        declare_source(
            dataset,
            (tmp_path / "a").resolve(),
            clock={"kind": "frame_number", "clock_id": "other"},
        )
        written = clock_files(dataset)

        _ = dataset.scan_media(only=["b"])

        assert clock_files(dataset) == written

    @pytest.mark.parametrize(("deleted", "left"), [("C", "AB"), ("BC", "A")])
    def test_a_deleted_store_leaves_no_stale_clock(
        self, tmp_path: Path, deleted: str, left: str
    ) -> None:
        dataset = clock_dataset(tmp_path)
        for serial in "ABC":
            _ = write_clocked_store(stores_dir(tmp_path), serial, frame_times(10))
        declare_source(dataset, stores_dir(tmp_path))
        _ = dataset.scan_media()
        for serial in deleted:
            shutil.rmtree(stores_dir(tmp_path) / f"rec.{serial}")

        scanned = dataset.scan_media()

        assert _cameras(dataset) == list(left)
        assert _payloads(dataset) == [f"rec/{camera}.parquet" for camera in left]
        assert scanned.clocks.built == (PAIR_ENTRY,)
        assert sorted(read_entry_clocks(dataset, [PAIR_ENTRY])[PAIR_ENTRY].clocks) == (
            list(left)
        )

    def test_an_entry_that_left_the_media_index_is_dropped(
        self, tmp_path: Path
    ) -> None:
        dataset = scanned_pair(tmp_path)
        for serial in "AB":
            shutil.rmtree(stores_dir(tmp_path) / f"rec.{serial}")
        # An empty folder keeps its rows, so this one keeps another file.
        (stores_dir(tmp_path) / "notes.txt").touch()

        scanned = dataset.scan_media()

        assert dataset.read_media_index() == []
        assert clock_rows(dataset) == {}
        assert _payloads(dataset) == []
        assert scanned.clocks.dropped == (PAIR_ENTRY,)
        assert scanned.clocks.failed == {}

    @pytest.mark.parametrize("only", [(), ("b",)])
    def test_a_camera_renamed_to_its_serial_leaves_no_unnamed_clock(
        self, tmp_path: Path, requires_ffmpeg: None, only: tuple[str, ...]
    ) -> None:
        dataset = _lone_store(tmp_path)
        assert _payloads(dataset) == ["rec.A.parquet"]
        _declare_video_beside(dataset, tmp_path)

        _ = dataset.scan_media(only=only)

        assert _cameras(dataset, LONE_ENTRY[1]) == ["A"]
        assert _payloads(dataset) == ["rec.A/A.parquet"]

    def test_a_map_keyed_by_the_old_name_fails_after_the_rename(
        self, tmp_path: Path, requires_ffmpeg: None
    ) -> None:
        counted = {"kind": "frame_number_offset", "frame_number_offset": {"": 0}}
        dataset = _lone_store(tmp_path, clock=counted)
        _declare_video_beside(dataset, tmp_path)

        scanned = dataset.scan_media()

        (finding,) = [f for f in scanned.findings if f.problem == "clock_failed"]
        assert finding.source == "a"
        assert "camera 'A'" in finding.message
        assert clock_rows(dataset) == {}

    def test_a_video_moved_out_of_an_entry_leaves_no_clock_there(
        self, tmp_path: Path, requires_ffmpeg: None
    ) -> None:
        nas = tmp_path / "nas"
        for name in ("a_rec", "b_rec", "c_other"):
            write_h264_mp4(nas / "rec" / f"{name}.mp4", shade="from-name")
        dataset = clock_dataset(tmp_path)
        declare_source(
            dataset,
            nas,
            entry_pattern=r"(?P<sequence>[^/]+)/(?P<camera>[abc])_\w+\.mp4",
            clock=_rate("a", "b", "c"),
        )
        _ = dataset.scan_media()
        assert _cameras(dataset) == ["a", "b", "c"]
        declare_source(
            dataset,
            nas,
            entry_pattern=r"(?P<camera>[abc])_(?P<sequence>\w+)\.mp4",
            clock=_rate("a", "b", "c"),
        )

        _ = dataset.scan_media(reassign=True)

        assert sorted(clock_rows(dataset)) == [("rec", "a"), ("rec", "b")]

    @pytest.mark.parametrize(
        ("deleted", "only"),
        [(True, ()), (False, ("other",))],
        ids=["store_deleted", "row_removed_and_a_restricted_scan"],
    )
    def test_a_lost_camera_refuses_the_entry_until_it_can_be_built_again(
        self, tmp_path: Path, deleted: bool, only: tuple[str, ...]
    ) -> None:
        dataset = _three_cameras(tmp_path)
        if deleted:
            shutil.rmtree(tmp_path / "c" / "rec.C")
            # An empty folder keeps its rows, so this one keeps another file.
            (tmp_path / "c" / "notes.txt").touch()
        else:
            _remove_media_rows(dataset, "C")
        shares = [tmp_path / "a", tmp_path / "b"]
        for share in shares:
            _ = share.rename(f"{share}-offline")

        for _ in range(2):
            scanned = dataset.scan_media(only=only)

            assert PAIR_ENTRY in scanned.clocks.failed
            assert "clock_failed" in [finding.problem for finding in scanned.findings]
            assert sorted(clock_rows(dataset)) == [
                ("rec", "A"),
                ("rec", "B"),
                ("rec", "C"),
            ]
            errors: dict[Entry, ClockMissing] = {}
            _ = read_entry_clocks(dataset, [PAIR_ENTRY], errors=errors)
            assert PAIR_ENTRY in errors

        for share in shares:
            _ = Path(f"{share}-offline").rename(share)

        _ = dataset.scan_media(only=only)

        _assert_the_clocks_of_a_full_build(dataset)

    def test_an_untouched_entry_that_lost_a_camera_is_built_again(
        self, tmp_path: Path
    ) -> None:
        dataset = _three_cameras(tmp_path)
        _remove_media_rows(dataset, "C")

        scanned = dataset.scan_media(only=["other"])

        assert scanned.clocks.built == (PAIR_ENTRY,)
        _assert_the_clocks_of_a_full_build(dataset)

    def test_a_concurrent_scan_keeps_its_clocks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        dataset = sourced_stores(tmp_path, a="A", b="B")
        new = (tmp_path / "new").resolve()
        for serial in "AB":
            _ = write_clocked_store(new, serial, frame_times(10), recording="new")
        declare_source(dataset, new)
        other = Dataset(manifest_path=dataset.manifest_path).load()
        ran: list[bool] = []

        def scan_after_the_read(path: Path) -> pd.DataFrame:
            frame = load_media_index_frame(path)
            if not ran:
                ran.append(True)
                _ = other.scan_media(only=["new"])
            return frame

        # The first load through this name is the read of the scan's clock pass.
        monkeypatch.setattr(
            "mosaic.core.dataset.load_media_index_frame", scan_after_the_read
        )

        scanned = dataset.scan_media(only=["a", "b"])

        assert ran
        assert scanned.clocks.dropped == ()
        assert [row for row in sorted(clock_rows(dataset)) if row[0] == "new"] == [
            ("new", "A"),
            ("new", "B"),
        ]

    def test_a_clock_of_index_media_stays_and_is_refused_once_stale(
        self, tmp_path: Path
    ) -> None:
        dataset = store_pair(tmp_path)
        _ = dataset.build_clocks()
        written = clock_files(dataset)
        store = stores_dir(tmp_path) / "rec.A"
        write_store_chunk(store, 2, frame_times(5, start=1.0), list(range(10, 15)))

        _ = dataset.index_media([stores_dir(tmp_path)])

        assert clock_files(dataset) == written
        with pytest.raises(ClockMissing):
            _ = read_entry_clocks(dataset, [PAIR_ENTRY])

    def test_a_store_that_grew_is_timed_again(self, tmp_path: Path) -> None:
        dataset = scanned_pair(tmp_path)
        before = _digest(dataset)
        uuids = [row["video_uuid"] for row in dataset.read_media_index()]
        for serial in "AB":
            write_store_chunk(
                stores_dir(tmp_path) / f"rec.{serial}",
                2,
                frame_times(5, start=1.0),
                list(range(10, 15)),
            )

        scanned = dataset.scan_media()

        assert [row["video_uuid"] for row in dataset.read_media_index()] == uuids
        assert scanned.clocks.built == (PAIR_ENTRY,)
        assert [row.n_frames for row in clock_rows(dataset).values()] == [15, 15]
        assert _digest(dataset) != before

    def test_a_scan_into_another_index_file_leaves_the_clocks(
        self, tmp_path: Path
    ) -> None:
        dataset = sourced_stores(tmp_path, a="A", b="B")

        first = dataset.scan_media(index_filename="other.csv")

        assert first.clocks == ClockBuildReport()
        assert clock_files(dataset) == {}

        _ = dataset.scan_media()
        written = clock_files(dataset)
        for serial, folder in (("A", "a"), ("B", "b")):
            shutil.rmtree((tmp_path / folder) / f"rec.{serial}")

        _ = dataset.scan_media(index_filename="other.csv")

        assert clock_files(dataset) == written

    def test_videos_that_await_a_transcode_are_timed_at_the_first_scan(
        self, tmp_path: Path, requires_ffmpeg: None
    ) -> None:
        nas = tmp_path / "nas"
        for camera in "ab":
            write_mjpeg_avi(nas / f"rec_{camera}.avi")
        dataset = clock_dataset(tmp_path)
        declare_source(
            dataset, nas, entry_pattern=CAMERA_PATTERN, clock=_rate("a", "b")
        )

        scanned = dataset.scan_media()

        rows = dataset.read_media_index()
        assert {row["analysis_transcode"] for row in rows} == {"required"}
        assert {row["analysis_derivative_path"] for row in rows} == {""}
        assert _cameras(dataset) == ["a", "b"]
        assert scanned.findings == ()
        written = clock_files(dataset)

        _transcode(dataset, PAIR_ENTRY)
        again = dataset.scan_media()

        rows = dataset.read_media_index()
        assert all(row["analysis_derivative_path"] for row in rows)
        assert again.findings == ()
        assert clock_files(dataset) == written

    @pytest.mark.parametrize(
        ("cells", "named", "advised"),
        [
            ({"analysis_transcode": "required"}, "transcode", False),
            ({"media_facts": ""}, "reprobe-media", True),
        ],
        ids=["awaits_a_transcode", "has_no_stored_facts"],
    )
    def test_a_member_whose_clips_cannot_be_read_says_what_to_do(
        self, tmp_path: Path, cells: dict[str, str], named: str, advised: bool
    ) -> None:
        dataset = clock_dataset(tmp_path)
        stores = tmp_path / "stores"
        for member in ("s1", "s2"):
            _ = write_clocked_store(
                stores, "", frame_times(10), recording=member, sync=None
            )
        dataset.index_media([stores])
        rows = originals_rows(dataset)
        rows["group"] = "rec"
        for column, value in cells.items():
            rows.loc[rows["sequence"] == "s1", column] = value
        rows.to_csv(originals_index_path(dataset), index=False)
        dataset.set_continuous_groups(["rec"])

        with pytest.raises(MediaProbeError) as raised:
            _ = dataset.resolve_media("rec", "s2").first_frame

        message = str(raised.value)
        assert "'s1'" in message
        assert named in message
        assert ("remove it from the group" in message) is advised

    @pytest.mark.parametrize("variable", [False, True])
    def test_members_after_one_that_needs_a_transcode(
        self, tmp_path: Path, requires_ffmpeg: None, variable: bool
    ) -> None:
        nas = tmp_path / "nas"
        for camera in "xy":
            if variable:
                write_variable_rate_mp4(nas / "run" / f"a_{camera}.mp4")
            else:
                write_mjpeg_avi(nas / "run" / f"a_{camera}.avi")
            write_h264_mp4(
                nas / "run" / f"b_{camera}.mp4",
                frames=15,
                fps=10.0,
                shade="from-name",
            )
        dataset = clock_dataset(tmp_path)
        declare_source(dataset, nas, entry_pattern=GROUP_PATTERN)
        _ = dataset.scan_media()
        dataset.set_continuous_groups(["run"])
        declare_source(dataset, nas, entry_pattern=GROUP_PATTERN, clock=_rate("x", "y"))
        members = [("run", "a"), ("run", "b")]

        first = dataset.scan_media()

        if variable:
            failed = [f for f in first.findings if f.problem == "clock_failed"]
            assert [f.source for f in failed] == ["nas", "nas"]
            first_member, second_member = (finding.message for finding in failed)
            assert "'run:a'" in first_member
            assert "sequence 'a'" in second_member
            assert all("transcode" in finding.message for finding in failed)
            assert clock_rows(dataset) == {}
        else:
            assert first.findings == ()
            assert len(clock_rows(dataset)) == 4
        written = clock_files(dataset)

        _transcode(dataset, *members)
        second = dataset.scan_media()

        assert second.findings == ()
        assert len(clock_rows(dataset)) == 4
        if not variable:
            assert clock_files(dataset) == written
        found = read_entry_clocks(dataset, members)
        assert all(
            found[("run", "b")].clocks[camera].frame[0]
            == found[("run", "a")].clocks[camera].frame[-1] + 1
            for camera in "xy"
        )
