"""The camera that a run reads of each entry, and the refusals when it cannot say.

With ``camera`` unset a run reads an entry's only camera, whatever its value, and
refuses an entry of several with ``camera_required``. With ``camera`` set it reads
that camera, and refuses an entry that lacks it with ``camera_absent`` when the
run's scope names the entry. An unscoped run covers the entries that hold the
camera and skips the rest.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset, ResolvedMedia, ResolvedScopeEntry
from mosaic.core.pipeline.entry_cameras import (
    CameraAbsent,
    CameraRequired,
    camera_read,
    cameras_read,
    entry_key_owners,
    indexed_cameras,
    shared_key_error,
)
from mosaic.core.pipeline._utils import new_execution_id
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.run_commands import camera_run_clause
from mosaic.core.pipeline.refusal import Refusal, RefusalReason
from mosaic.tracking import register_ops
from tests.helpers import (
    MediaClip,
    logged_events,
    make_dataset,
    write_cameras,
    write_media_index,
)


def _entry(group: str, sequence: str, camera: str) -> ResolvedScopeEntry:
    """One resolved entry, with the smallest media value the dataclass takes."""
    return ResolvedScopeEntry(
        group=group,
        sequence=sequence,
        camera=camera,
        resolved=ResolvedMedia(paths=[], facts=[], windows=[]),
    )


def _cameras_of(*names: str) -> list[ResolvedScopeEntry]:
    return [_entry("A", "one", name) for name in names]


class TestCameraRead:
    def test_two_cameras_with_no_camera_set_refuse_naming_both(self) -> None:
        refusal = camera_read(_cameras_of("b", "a"), "")

        assert isinstance(refusal, CameraRequired)
        assert refusal.reason == "camera_required"
        assert (refusal.group, refusal.sequence) == ("A", "one")
        assert refusal.cameras == ["a", "b"]
        assert refusal.camera == ""
        message = str(refusal)
        assert "A__one" in message
        assert "a, b" in message
        assert "the camera parameter must name one" in message
        assert camera_run_clause() in message
        assert "mosaic prerequisites" in message
        assert "`<step>@<camera>`" in message
        assert "a direct run sets `camera`" in message

    def test_the_only_camera_is_read_whatever_its_value(self) -> None:
        only = _entry("A", "one", "23739656")

        assert camera_read([only], "") is only

    def test_an_entry_without_a_camera_name_is_read_when_none_is_set(self) -> None:
        only = _entry("A", "one", "")

        assert camera_read([only], "") is only

    def test_a_set_camera_is_the_one_read(self) -> None:
        first, second = _cameras_of("a", "b")

        assert camera_read([first, second], "b") is second

    def test_a_set_camera_is_read_on_an_entry_that_holds_only_it(self) -> None:
        only = _entry("A", "one", "b")

        assert camera_read([only], "b") is only

    def test_a_set_camera_the_entry_lacks_refuses_naming_the_cameras(self) -> None:
        refusal = camera_read(_cameras_of("b", "a"), "c")

        assert isinstance(refusal, CameraAbsent)
        assert refusal.reason == "camera_absent"
        assert (refusal.group, refusal.sequence) == ("A", "one")
        assert refusal.cameras == ["a", "b"]
        assert refusal.camera == "c"
        message = str(refusal)
        assert "A__one" in message
        assert "'c'" in message
        assert "a, b" in message

    def test_a_set_camera_on_a_single_camera_entry_that_is_another_refuses(
        self,
    ) -> None:
        refusal = camera_read([_entry("A", "one", "a")], "c")

        assert isinstance(refusal, CameraAbsent)


class TestCamerasRead:
    def test_each_entry_key_reads_its_own_camera_in_scope_order(self) -> None:
        scope = [
            _entry("B", "one", ""),
            _entry("A", "one", "x"),
            _entry("A", "one", "y"),
            _entry("A", "two", "z"),
        ]

        result = cameras_read(scope, "y", scoped=True)

        assert list(result.read) == ["A__one"]
        assert result.read["A__one"] is scope[2]
        assert list(result.refused) == ["B__one", "A__two"]
        assert all(isinstance(r, CameraAbsent) for r in result.refused.values())
        assert result.skipped == ()

    def test_an_unset_camera_reads_single_camera_entries_and_refuses_the_rest(
        self,
    ) -> None:
        scope = [
            _entry("A", "one", "x"),
            _entry("A", "one", "y"),
            _entry("A", "two", "z"),
        ]

        result = cameras_read(scope, "", scoped=True)

        assert list(result.read) == ["A__two"]
        assert result.read["A__two"] is scope[2]
        required = result.refused["A__one"]
        assert isinstance(required, CameraRequired)
        assert required.cameras == ["x", "y"]
        assert result.skipped == ()

    def test_a_scoped_run_refuses_an_entry_that_lacks_the_set_camera(self) -> None:
        scope = [_entry("A", "one", "x"), _entry("A", "two", "y")]

        result = cameras_read(scope, "x", scoped=True)

        assert list(result.read) == ["A__one"]
        absent = result.refused["A__two"]
        assert isinstance(absent, CameraAbsent)
        assert absent.cameras == ["y"]
        assert result.skipped == ()

    def test_an_unscoped_run_skips_an_entry_that_lacks_the_set_camera(self) -> None:
        scope = [_entry("A", "one", "x"), _entry("A", "two", "y")]

        result = cameras_read(scope, "x", scoped=False)

        assert list(result.read) == ["A__one"]
        assert result.refused == {}
        assert result.skipped == ("A__two",)

    def test_an_unscoped_run_with_no_camera_set_still_refuses_a_multi_camera_entry(
        self,
    ) -> None:
        scope = [_entry("A", "one", "x"), _entry("A", "one", "y")]

        result = cameras_read(scope, "", scoped=False)

        assert result.read == {}
        assert list(result.refused) == ["A__one"]
        assert result.skipped == ()

    def test_the_same_sequence_name_under_two_groups_is_two_entries(self) -> None:
        scope = [_entry("A", "one", "x"), _entry("B", "one", "y")]

        result = cameras_read(scope, "", scoped=True)

        assert list(result.read) == ["A__one", "B__one"]

    def test_an_empty_scope_reads_nothing(self) -> None:
        empty: list[ResolvedScopeEntry] = []

        result = cameras_read(empty, "x", scoped=True)

        assert (result.read, result.refused, result.skipped) == ({}, {}, ())

    def test_a_nameless_entrys_stem_labeled_cameras_are_each_read(
        self, tmp_path: Path
    ) -> None:
        """Each camera of a nameless entry is its own entry under its file's stem."""
        ds: Dataset = make_dataset(tmp_path / "ds")
        write_media_index(
            ds,
            [
                MediaClip(filename="left.mp4", sequence="", camera="left"),
                MediaClip(filename="right.mp4", sequence="", camera="right"),
            ],
        )
        scope = ds.resolve_media_scope([("", "")])
        assert {item.sequence for item in scope} == {"left", "right"}

        result = cameras_read(scope, "", scoped=True)

        assert result.refused == {}
        assert sorted(result.read) == ["left", "right"]
        assert {key: media.camera for key, media in result.read.items()} == {
            "left": "left",
            "right": "right",
        }


class TestTheRefusalsTravel:
    def test_a_failed_entry_records_the_reason_with_the_entry_and_cameras(
        self, tmp_path: Path
    ) -> None:
        ds = make_dataset(tmp_path / "ds")
        execution_id = new_execution_id()
        required = camera_read(_cameras_of("a", "b"), "")
        absent = camera_read(_cameras_of("a", "b"), "c")
        assert isinstance(required, Refusal)
        assert isinstance(absent, Refusal)

        with job_context(ds, kind="trex", target="t", execution_id=execution_id) as ctx:
            ctx.entry_failed("A__one", required)
            ctx.entry_failed("A__two", absent)

        first, second = logged_events(ds.base_dir, execution_id, "entry_error")
        recorded = json.loads(str(first["error"]))
        assert recorded["reason"] == "camera_required"
        assert (recorded["group"], recorded["sequence"]) == ("A", "one")
        assert recorded["cameras"] == ["a", "b"]
        assert json.loads(str(second["error"]))["reason"] == "camera_absent"

    def test_a_direct_tracker_run_that_names_no_camera_fails_the_entry(
        self, tmp_path: Path
    ) -> None:
        register_ops()
        ds = make_dataset(tmp_path / "ds")
        write_cameras(ds, {("A", "one"): ["a", "b"]})
        execution_id = new_execution_id()

        with pytest.raises(AllEntriesFailed):
            _ = run_op(
                ds,
                "trex",
                {"detect_type": "background_subtraction"},
                execution_id=execution_id,
            )

        (event,) = logged_events(ds.base_dir, execution_id, "entry_error")
        recorded = json.loads(str(event["error"]))
        assert recorded["reason"] == "camera_required"
        assert "`<step>@<camera>`" in recorded["message"]
        assert "`camera`" in recorded["message"]

    def test_every_camera_reason_is_a_refusal_reason(self) -> None:
        members = RefusalReason.__value__.__args__

        assert {"camera_required", "camera_absent", "camera_unknown"} <= set(members)


def test_the_entry_that_sorts_first_owns_an_entry_key() -> None:
    named = [
        (("a__b", "c"), "a__b__c"),
        (("a", "b__c"), "a__b__c"),
        (("", "b"), "b"),
        (("", ""), "b"),
    ]

    assert entry_key_owners(named) == {"a__b__c": ("a", "b__c"), "b": ("", "")}


def test_a_shared_key_error_names_both_entries_and_the_remedy() -> None:
    error = shared_key_error(("a__b", "c"), "a__b__c", ("a", "b__c"))

    assert isinstance(error, FileNotFoundError)
    assert str(error) == (
        "('a__b', 'c') shares the output name a__b__c with ('a', 'b__c'), which "
        "sorts first by group and sequence. Give ('a__b', 'c'), not the other "
        "entry, another name: rename the media file or folder that names it, then "
        "index the media again. For a declared media source, that is "
        "`mosaic scan`, after updating its file list if it has one."
    )


class TestIndexedCameras:
    def test_each_named_entry_lists_its_cameras_sorted(self, tmp_path: Path) -> None:
        ds = make_dataset(tmp_path / "ds")
        write_media_index(
            ds,
            [
                MediaClip(group="g", sequence="s", camera="b", filename="b.mp4"),
                MediaClip(group="g", sequence="s", camera="a", filename="a0.mp4"),
                MediaClip(
                    group="g",
                    sequence="s",
                    camera="a",
                    filename="a1.mp4",
                    video_order=1,
                ),
                MediaClip(sequence="solo", filename="solo.mp4"),
            ],
        )

        assert indexed_cameras(ds) == {("g", "s"): ("a", "b"), ("", "solo"): ("",)}

    def test_a_nameless_entry_is_left_out(self, tmp_path: Path) -> None:
        ds = make_dataset(tmp_path / "ds")
        write_media_index(
            ds,
            [
                MediaClip(sequence="", camera="a", filename="first.mp4"),
                MediaClip(sequence="", camera="b", filename="second.mp4"),
                MediaClip(group="g", sequence="s", filename="s.mp4"),
            ],
        )

        assert indexed_cameras(ds) == {("g", "s"): ("",)}

    def test_no_media_index_lists_nothing(self, tmp_path: Path) -> None:
        assert indexed_cameras(make_dataset(tmp_path / "ds")) == {}

    def test_a_dataset_with_no_media_root_lists_nothing(self, tmp_path: Path) -> None:
        ds = make_dataset(tmp_path / "ds", roots=("tracks",))

        assert indexed_cameras(ds) == {}
