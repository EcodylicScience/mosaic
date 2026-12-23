"""What a resolved media scope becomes: one work item per entry, and what it holds.

This path had no direct coverage at all, which is how it stayed true for years
that a sequence a recorder split into clips was tracked from its first clip and
the rest were dropped with a line on stderr.

Every tracker gets all of an entry's clips, whose join it is handed as one video.
An entry of several cameras is read at the camera that the params name, and fails
alone when it names none or the entry lacks it.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Generator
from pathlib import Path

import pytest
from pydantic import ValidationError

from mosaic.core.dataset import Dataset, ResolvedScopeEntry, new_dataset_manifest
from mosaic.core.entry import Entry
from mosaic.core.scope import Scope
from mosaic.core.media.facts_columns import store_facts
from mosaic.core.pipeline.entry_cameras import CameraAbsent, CameraRequired
from mosaic.core.pipeline.expected_entries import read_expected_entries
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.joined_export import JoinedExportMissingError
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.preprocess_layout import media_variant_path
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.tracking.common.scope import (
    JoinedSourceMismatchError,
    TrackerWorkItem,
    build_work_items,
    record_unresolved,
    run_entries,
)
from tests.helpers import (
    EVEN_STORE_TIMING,
    TRACKER_RUNS,
    MediaClip,
    add_media_variant,
    clip_facts,
    entry_error_reasons,
    in_a_batch,
    latest_snapshot,
    count_index_reads,
    point_at_a_store,
    tracker_run_dataset,
    write_media_index,
)

TREX = "trex"
SLEAP = "sleap"
_VARIANT = "preprocess.0.1-aaaaaaaaaa"
_ATTEMPT = "exec-cameras"


def _dataset(tmp_path: Path, clips: list[MediaClip]) -> Dataset:
    """A dataset whose media index holds exactly *clips*."""
    manifest = new_dataset_manifest("scope", base_dir=tmp_path)
    ds = Dataset(manifest_path=manifest).load(ensure_roots=True)
    write_media_index(ds, clips)
    return ds


def _items(ds: Dataset, *, kind: str) -> list[TrackerWorkItem]:
    return list(build_work_items(ds, ds.resolve_media_scope(None), kind=kind).items)


_TWO_CAMERAS = [
    MediaClip(sequence="multi", filename="cam0.mp4", camera="cam0", video_uuid="uid-a"),
    MediaClip(sequence="multi", filename="cam1.mp4", camera="cam1", video_uuid="uid-b"),
    MediaClip(sequence="solo", filename="solo.mp4", video_uuid="uid-s"),
]
"""An entry ``multi`` of cameras ``cam0`` and ``cam1``, and a one-camera ``solo``."""


def _two_camera_dataset(tmp_path: Path) -> Dataset:
    return _dataset(tmp_path, _TWO_CAMERAS)


# The measured shape of one real session, shortened.
SESSION = [
    MediaClip(filename="c0.mp4", video_order=0, video_uuid="uid-0", fps=30.0),
    MediaClip(filename="c1.mp4", video_order=1, video_uuid="uid-1", fps=29.95),
    MediaClip(filename="c2.mp4", video_order=2, video_uuid="uid-2", fps=31.0),
]


class TestOneClip:
    def test_the_ordinary_sequence_is_untouched(self, tmp_path: Path) -> None:
        ds = _dataset(tmp_path, [MediaClip(filename="v.mp4", video_uuid="uid-v")])
        (item,) = _items(ds, kind=TREX)
        assert item.n_sources == 1
        assert item.video_path.name == "v.mp4"
        assert item.measured_fps == 30.0

    def test_its_reuse_key_is_still_the_video_uuid(self, tmp_path: Path) -> None:
        """The proof that nothing already on disk is invalidated."""
        ds = _dataset(tmp_path, [MediaClip(filename="v.mp4", video_uuid="uid-v")])
        (item,) = _items(ds, kind=TREX)
        assert item.source_uid == "uid-v"

    def test_an_unmeasured_rate_is_unknown(self, tmp_path: Path) -> None:
        """Only a *joined* entry refuses a missing rate. One clip has none, and no
        default stands in for a measurement."""
        ds = _dataset(tmp_path, [MediaClip(filename="v.mp4", fps=0.0)])
        (item,) = _items(ds, kind=TREX)
        assert item.measured_fps is None


class TestSeveralClips:
    def test_a_joining_tracker_gets_them_all_in_order(self, tmp_path: Path) -> None:
        ds = _dataset(tmp_path, SESSION)
        (item,) = _items(ds, kind=TREX)
        assert item.n_sources == 3
        assert [p.name for p in item.video_paths] == ["c0.mp4", "c1.mp4", "c2.mp4"]
        assert item.video_uids == ("uid-0", "uid-1", "uid-2")

    def test_a_joining_tracker_warns_about_nothing(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = _dataset(tmp_path, SESSION)
        _ = _items(ds, kind=TREX)
        assert capsys.readouterr().err == ""

    def test_every_tracker_now_covers_the_whole_entry(self, tmp_path: Path) -> None:
        """Every kind's work item covers all of an entry's clips.

        mosaic hands each tool the clips' join as one video, so no tool joins clips
        itself, and a kind with no tracking root is covered the same way.
        """
        ds = _dataset(tmp_path, SESSION)
        for kind in (TREX, SLEAP, "litpose", "ultralytics", "unregistered-tool"):
            (item,) = _items(ds, kind=kind)
            assert item.n_sources == 3, kind

    def test_the_frame_rate_stays_the_first_clips(self, tmp_path: Path) -> None:
        """Never a mean: it describes the first clip, and a mean describes none."""
        ds = _dataset(tmp_path, SESSION)
        (item,) = _items(ds, kind=TREX)
        assert item.measured_fps == 30.0

    def test_a_heterogeneous_rate_is_carried_not_refused(self, tmp_path: Path) -> None:
        """30 / 29.95 / 31 is a real session and must survive the scope."""
        ds = _dataset(tmp_path, SESSION)
        (item,) = _items(ds, kind=TREX)
        assert [f.fps for f in item.source_facts] == [30.0, 29.95, 31.0]


class TestTheReuseKey:
    def test_several_clips_key_on_the_ordered_composition(self, tmp_path: Path) -> None:
        ds = _dataset(tmp_path, SESSION)
        (item,) = _items(ds, kind=TREX)
        assert item.source_uid not in ("", "uid-0")

    def test_reordering_the_clips_changes_it(self, tmp_path: Path) -> None:
        forward = _dataset(tmp_path / "a", SESSION)
        swapped = _dataset(
            tmp_path / "b",
            [
                dataclasses.replace(SESSION[1], video_order=0),
                dataclasses.replace(SESSION[0], video_order=1),
                SESSION[2],
            ],
        )
        (first,) = _items(forward, kind=TREX)
        (second,) = _items(swapped, kind=TREX)
        assert first.source_uid != second.source_uid

    def test_adding_a_clip_changes_it(self, tmp_path: Path) -> None:
        two = _dataset(tmp_path / "a", SESSION[:2])
        three = _dataset(tmp_path / "b", SESSION)
        (short,) = _items(two, kind=TREX)
        (long,) = _items(three, kind=TREX)
        assert short.source_uid != long.source_uid

    def test_an_unidentified_clip_empties_it(self) -> None:
        """Unestablishable, so no marker and no join can name the clips."""
        item = TrackerWorkItem(
            group="",
            sequence="s",
            key="s",
            video_paths=(Path("a.mp4"), Path("b.mp4")),
            source_facts=(clip_facts(video_uuid="uid-a"), clip_facts(video_uuid="")),
        )
        assert item.source_uid == ""


class TestRefusals:
    def test_a_differing_resolution_is_refused_by_name(self, tmp_path: Path) -> None:
        ds = _dataset(
            tmp_path,
            [SESSION[0], dataclasses.replace(SESSION[1], width=1280)],
        )
        with pytest.raises(JoinedSourceMismatchError, match="c1.mp4"):
            _ = _items(ds, kind=TREX)

    def test_an_unmeasured_rate_among_several_is_refused(self, tmp_path: Path) -> None:
        ds = _dataset(
            tmp_path,
            [SESSION[0], dataclasses.replace(SESSION[1], fps=0.0)],
        )
        with pytest.raises(JoinedSourceMismatchError, match="no frame rate"):
            _ = _items(ds, kind=TREX)

    def test_stores_at_two_rates_are_refused(self, tmp_path: Path) -> None:
        """Nothing joins stores, and the store reader needs one rate."""
        clips = [SESSION[0], dataclasses.replace(SESSION[2], video_order=1)]
        ds = _dataset(tmp_path, clips)
        for clip in clips:
            _ = point_at_a_store(
                ds,
                clip.sequence,
                ds.get_root("media_raw") / f"{clip.video_order}.store",
                video_order=clip.video_order,
            )
        with pytest.raises(JoinedSourceMismatchError, match="--kind preprocess"):
            _ = _items(ds, kind=TREX)

    @pytest.mark.parametrize("kind", [TREX, SLEAP, "litpose", "ultralytics"])
    def test_stores_at_one_rate_are_refused(self, tmp_path: Path, kind: str) -> None:
        """A tool is handed one file, and export-joined does not join stores."""
        clips = [
            MediaClip(filename="a.mp4", video_uuid="uid-a", frame_count=40),
            MediaClip(
                filename="b.mp4", video_order=1, video_uuid="uid-b", frame_count=60
            ),
        ]
        ds = _dataset(tmp_path, clips)
        for clip in clips:
            _ = point_at_a_store(
                ds,
                clip.sequence,
                ds.get_root("media_raw") / f"{clip.video_order}.store",
                video_order=clip.video_order,
            )

        with pytest.raises(JoinedSourceMismatchError) as refused:
            _ = _items(ds, kind=kind)

        message = str(refused.value)
        assert f"[{kind}]" in message
        assert "export-joined does not join stores" in message
        assert (
            "--kind preprocess --entries :sess --params "
            """'{"steps":[{"step":"trim","start":0,"stop":100}]}'"""
        ) in message

    def test_an_unidentified_clip_among_several_is_refused(
        self, tmp_path: Path
    ) -> None:
        """The first clip's path would otherwise vouch for the second clip."""
        ds = _dataset(
            tmp_path,
            [SESSION[0], dataclasses.replace(SESSION[1], video_uuid="")],
        )
        with pytest.raises(JoinedExportMissingError, match="reprobe-media --apply"):
            _ = _items(ds, kind=TREX)

    def test_one_unidentified_clip_is_not_refused(self, tmp_path: Path) -> None:
        """One clip needs no join, and its path is the whole input."""
        ds = _dataset(tmp_path, [MediaClip(filename="v.mp4")])
        (item,) = _items(ds, kind=TREX)
        assert item.source_uid == ""


class TestCameras:
    """A tracker reads the camera its params name, and refuses an entry it cannot read."""

    def test_two_cameras_with_none_named_fail_the_entry_alone(
        self, tmp_path: Path
    ) -> None:
        ds = _two_camera_dataset(tmp_path)

        built = build_work_items(ds, ds.resolve_media_scope(None), kind=TREX)

        assert [item.key for item in built.items] == ["solo"]
        (failure,) = built.failures
        assert failure.key == "multi"
        assert isinstance(failure.error, CameraRequired)
        assert failure.error.cameras == ["cam0", "cam1"]
        assert failure.run_entry == ("", "multi")
        assert not failure.variant_unreadable

    def test_an_entry_of_one_camera_reads_it_whatever_its_name(
        self, tmp_path: Path
    ) -> None:
        ds = _dataset(
            tmp_path, [MediaClip(filename="c.mp4", camera="only", video_uuid="uid-c")]
        )

        (item,) = _items(ds, kind=TREX)

        assert item.camera == "only"
        assert item.video_path.name == "c.mp4"

    def test_a_named_camera_is_the_one_the_item_reads(self, tmp_path: Path) -> None:
        ds = _two_camera_dataset(tmp_path)

        built = build_work_items(
            ds, ds.resolve_media_scope(None), kind=TREX, camera="cam1", scoped=True
        )

        (item,) = (item for item in built.items if item.key == "multi")
        assert item.camera == "cam1"
        assert item.video_path.name == "cam1.mp4"
        assert item.source_uid == "uid-b"

    def test_a_scoped_run_fails_the_entry_that_lacks_the_camera(
        self, tmp_path: Path
    ) -> None:
        ds = _two_camera_dataset(tmp_path)

        built = build_work_items(
            ds, ds.resolve_media_scope(None), kind=TREX, camera="cam1", scoped=True
        )

        assert [item.key for item in built.items] == ["multi"]
        (failure,) = built.failures
        assert failure.key == "solo"
        assert isinstance(failure.error, CameraAbsent)
        assert failure.error.camera == "cam1"

    def test_an_unscoped_run_leaves_out_the_entry_that_lacks_the_camera(
        self, tmp_path: Path
    ) -> None:
        ds = _two_camera_dataset(tmp_path)

        built = build_work_items(
            ds, ds.resolve_media_scope(None), kind=TREX, camera="cam1", scoped=False
        )

        assert [item.key for item in built.items] == ["multi"]
        assert built.failures == ()

    def test_a_variant_item_reads_the_variant_file_of_the_camera_read(
        self, tmp_path: Path
    ) -> None:
        ds = _dataset(
            tmp_path,
            [
                MediaClip(
                    sequence="multi",
                    filename=f"{camera}.mp4",
                    camera=camera,
                    video_uuid=f"uid-{camera}",
                    width=64,
                    height=48,
                    frame_count=12,
                )
                for camera in ("cam0", "cam1")
            ],
        )
        for camera in ("cam0", "cam1"):
            _ = add_media_variant(ds, _VARIANT, "multi", camera=camera)

        built = build_work_items(
            ds,
            ds.resolve_media_scope([("", "multi")]),
            kind=TREX,
            media=_VARIANT,
            camera="cam1",
            scoped=True,
        )

        assert [failure.error for failure in built.failures] == []
        (item,) = built.items
        assert item.camera == "cam1"
        assert item.video_path == media_variant_path(ds, _VARIANT, "", "multi", "cam1")

    def test_a_failure_of_either_refusal_is_recorded_with_its_reason(
        self, tmp_path: Path
    ) -> None:
        ds = _two_camera_dataset(tmp_path)
        required = build_work_items(ds, ds.resolve_media_scope(None), kind=TREX)
        absent = build_work_items(
            ds, ds.resolve_media_scope(None), kind=TREX, camera="cam1", scoped=True
        )

        with job_context(ds, kind=TREX, target=TREX, execution_id=_ATTEMPT) as job:
            record_unresolved(job, (*required.failures, *absent.failures))

        assert entry_error_reasons(ds.base_dir, _ATTEMPT) == {
            "multi": "camera_required",
            "solo": "camera_absent",
        }


# A nameless entry beside two named entries.
NAMELESS_AND_NAMED = [
    MediaClip(sequence="", filename="rec.mp4"),
    MediaClip(sequence="s", filename="s.mp4"),
    MediaClip(sequence="t", filename="t.mp4"),
]


def _labeled(
    scope: list[ResolvedScopeEntry],
) -> list[tuple[Entry, ResolvedScopeEntry]]:
    """Pair each camera of *scope* with its label, as a run pairs it."""
    return [((camera.group, camera.sequence), camera) for camera in scope]


class TestRunEntries:
    def test_a_nameless_entry_is_named_by_its_indexed_key(self, tmp_path: Path) -> None:
        """A scope labels the nameless entry ``rec``, by its file's stem."""
        ds = _dataset(tmp_path, NAMELESS_AND_NAMED)
        scope = ds.resolve_media_scope(None)

        assert [(entry.group, entry.sequence) for entry in scope] == [
            ("", "rec"),
            ("", "s"),
            ("", "t"),
        ]
        assert run_entries(ds, _labeled(scope)) == [("", ""), ("", "s"), ("", "t")]

    def test_a_camera_whose_file_is_unlisted_keeps_the_entry_that_names_it(
        self, tmp_path: Path
    ) -> None:
        ds = _dataset(tmp_path, NAMELESS_AND_NAMED)
        (camera, *_) = ds.resolve_media_scope(None)
        moved = dataclasses.replace(
            camera,
            resolved=dataclasses.replace(
                camera.resolved, paths=[tmp_path / "unlisted.mp4"]
            ),
        )

        assert run_entries(ds, [(("", "named"), moved)]) == [("", "named")]

    def test_every_entry_is_looked_up_in_one_read_of_the_index(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ds = _dataset(tmp_path, NAMELESS_AND_NAMED)
        scope = ds.resolve_media_scope(None)
        reads = count_index_reads(monkeypatch)

        _ = run_entries(ds, _labeled(scope))

        assert reads.media_rows == 1


class TestTheItemInvariant:
    def test_facts_must_be_parallel_to_paths(self) -> None:
        """A short tuple would place later clips on the first clip's rate."""
        facts = store_facts(
            width=64,
            height=48,
            fps=30.0,
            frame_count=10,
            codec="h264",
            duration=1.0,
            video_uuid="",
            identity_scheme="",
            **EVEN_STORE_TIMING,
        )
        with pytest.raises(ValueError, match="parallel"):
            _ = TrackerWorkItem(
                group="",
                sequence="s",
                key="s",
                video_paths=(Path("a.mp4"), Path("b.mp4")),
                source_facts=(facts,),
            )

    def test_absent_facts_are_allowed(self) -> None:
        """Absent is not short: the subprocess trackers never open the file."""
        item = TrackerWorkItem(
            group="",
            sequence="s",
            key="s",
            video_paths=(Path("a.mp4"),),
        )
        assert item.facts is None
        assert item.source_uid == ""

    def test_no_paths_is_refused(self) -> None:
        with pytest.raises(ValueError, match="at least one video path"):
            _ = TrackerWorkItem(group="", sequence="s", key="s", video_paths=())


class TestResolveScope:
    """A group or sequence scope becomes the entry list an op's params take.

    The enumeration is what keeps ``--groups`` expressible after the params
    dropped the field: a group named with no sequence means every sequence in
    it, and only the media index knows which those are.
    """

    def _dataset(self, tmp_path: Path) -> Dataset:
        """Two groups, a repeated sequence name, and one sequence in two clips.

        ``one`` is written under both groups, and split across two rows under
        ``A``, which is what an enumeration must keep apart and collapse.
        """
        return _dataset(
            tmp_path,
            [
                MediaClip(filename="b1.mp4", group="B", sequence="one"),
                MediaClip(filename="a2.mp4", group="A", sequence="two"),
                MediaClip(filename="a1.mp4", group="A", sequence="one", video_order=0),
                MediaClip(filename="a1b.mp4", group="A", sequence="one", video_order=1),
            ],
        )

    def test_a_group_enumerates_its_sequences(self, tmp_path: Path) -> None:
        """Three media rows under A, and the two entries they belong to.

        ``one`` is split across two clips and is named once. A pair repeated
        per media row is not a wider scope, and an op that acts per entry would
        act on that entry twice.
        """
        ds = self._dataset(tmp_path)
        resolved = ds.resolve_scope(Scope(groups=["A"]))
        assert resolved.entries == {("A", "one"), ("A", "two")}

    def test_a_sequence_name_repeated_across_groups_yields_both(
        self, tmp_path: Path
    ) -> None:
        """What the cross product cannot express, and why entries are enumerated."""
        ds = self._dataset(tmp_path)
        resolved = ds.resolve_scope(Scope(sequences=["one"]))
        assert resolved.entries == {("A", "one"), ("B", "one")}

    def test_entries_beside_groups_is_refused(self) -> None:
        """One way to name a set, not two combined."""
        with pytest.raises(ValidationError, match="cannot be combined"):
            _ = Scope(entries=[("A", "one"), ("B", "one")], groups=["A"])

    def test_an_unnamed_scope_stays_unscoped(self, tmp_path: Path) -> None:
        """An unset selector is what the commands turn into ``entries=None``."""
        ds = self._dataset(tmp_path)
        resolved = ds.resolve_scope()
        assert resolved.entries == set()
        assert resolved.selector.is_unset

    def test_an_entry_list_alone_needs_no_media_index(self, tmp_path: Path) -> None:
        """A dataset with no index still accepts an explicit scope."""
        manifest = new_dataset_manifest("no-index", base_dir=tmp_path)
        ds = Dataset(manifest_path=manifest).load(ensure_roots=True)
        resolved = ds.resolve_scope(Scope(entries=[("A", "one")]))
        assert resolved.entries == {("A", "one")}

    def test_a_group_with_no_rows_is_an_empty_scope(self, tmp_path: Path) -> None:
        """Empty is not unscoped: naming a group that holds nothing runs nothing."""
        ds = self._dataset(tmp_path)
        resolved = ds.resolve_scope(Scope(groups=["absent"]))
        assert resolved.entries == set()
        assert not resolved.selector.is_unset

    def test_a_missing_index_is_reported_where_the_scope_is_read(
        self, tmp_path: Path
    ) -> None:
        """The documented raise, which the commands turn into a message."""
        manifest = new_dataset_manifest("no-index", base_dir=tmp_path)
        ds = Dataset(manifest_path=manifest).load(ensure_roots=True)
        with pytest.raises(FileNotFoundError):
            _ = ds.resolve_scope(Scope(groups=["A"]))


@pytest.fixture(params=sorted(TRACKER_RUNS))
def tracker(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    kind: str = request.param
    _ = TRACKER_RUNS[kind][0](monkeypatch)
    return kind


class TestCameraRuns:
    """A run of each tracker fails an entry it cannot read alone, and runs the rest."""

    @pytest.fixture(autouse=True)
    def no_held_records(self) -> Generator[None]:
        """Start and end each test with no record held by this process."""
        forget_pending()
        yield
        forget_pending()

    def test_an_entry_of_several_cameras_fails_alone_and_the_run_reads_partial(
        self, tmp_path: Path, tracker: str
    ) -> None:
        ds = tracker_run_dataset(tmp_path, _TWO_CAMERAS)

        _ = run_op(
            ds, tracker, TRACKER_RUNS[tracker][1](tmp_path), execution_id=_ATTEMPT
        )

        assert entry_error_reasons(ds.base_dir, _ATTEMPT) == {
            "multi": "camera_required"
        }
        assert list(read_tracks_index(ds)["sequence"]) == ["solo"]
        snapshot = latest_snapshot(ds)
        assert (snapshot["entries_failed"], snapshot["entries_written"]) == (1, 1)

    def test_a_named_camera_fails_a_named_entry_that_lacks_it(
        self, tmp_path: Path, tracker: str
    ) -> None:
        ds = tracker_run_dataset(tmp_path, _TWO_CAMERAS)
        params = {**TRACKER_RUNS[tracker][1](tmp_path), "camera": "cam1"}

        _ = run_op(
            ds,
            tracker,
            params,
            scope=Scope(entries=[("", "multi"), ("", "solo")]),
            execution_id=_ATTEMPT,
        )

        assert entry_error_reasons(ds.base_dir, _ATTEMPT) == {"solo": "camera_absent"}
        assert list(read_tracks_index(ds)["sequence"]) == ["multi"]

    def test_an_unscoped_run_states_no_entry_that_lacks_the_camera(
        self, tmp_path: Path, tracker: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ds = tracker_run_dataset(tmp_path, _TWO_CAMERAS)
        params = {**TRACKER_RUNS[tracker][1](tmp_path), "camera": "cam1"}

        in_a_batch(monkeypatch, _ATTEMPT)

        _ = run_op(ds, tracker, params, execution_id=_ATTEMPT)

        found = read_expected_entries(ds.base_dir, _ATTEMPT)
        assert found is not None
        assert found.tasks == {"": (("", "multi"),)}
        assert entry_error_reasons(ds.base_dir, _ATTEMPT) == {}
        assert list(read_tracks_index(ds)["sequence"]) == ["multi"]

    def test_an_unscoped_run_of_a_camera_that_no_entry_holds_names_the_cameras(
        self, tmp_path: Path, tracker: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        ds = tracker_run_dataset(tmp_path, _TWO_CAMERAS)
        params = {**TRACKER_RUNS[tracker][1](tmp_path), "camera": "cam9"}

        _ = run_op(ds, tracker, params, execution_id=_ATTEMPT)

        assert (
            f"[run_{tracker}] No media entries match the given scope: no entry holds "
            "camera 'cam9', and the indexed cameras are <unnamed>, cam0, cam1."
        ) in capsys.readouterr().err
        assert latest_snapshot(ds)["status"] == "finished"

    def test_a_run_over_entries_of_several_cameras_only_fails_with_one_error_each(
        self, tmp_path: Path, tracker: str
    ) -> None:
        ds = tracker_run_dataset(
            tmp_path,
            [
                MediaClip(
                    sequence=sequence,
                    filename=f"{sequence}-{camera}.mp4",
                    camera=camera,
                )
                for sequence in ("a", "b")
                for camera in ("cam0", "cam1")
            ],
        )

        with pytest.raises(AllEntriesFailed):
            _ = run_op(
                ds, tracker, TRACKER_RUNS[tracker][1](tmp_path), execution_id=_ATTEMPT
            )

        assert entry_error_reasons(ds.base_dir, _ATTEMPT) == {
            "a": "camera_required",
            "b": "camera_required",
        }
        assert read_tracks_index(ds).empty
