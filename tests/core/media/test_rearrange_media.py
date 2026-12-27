"""The rearrangement gesture, and what it refuses.

The gesture is preview-first, so most of what is asserted here is what a caller
learns *before* anything moves. The two blocks are the cases where proceeding
silently destroys something no recipe can rebuild, and the one hard refusal is
the case no force flag should be able to ask for by accident.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.media.rearrange import Arrangement, rearrange_media
from mosaic.core.pipeline.media_index import MediaIndexScope

from tests.helpers import (
    CropLike,
    MakeStore,
    add_labels,
    add_media_sequence,
    copy_of,
    make_dataset,
    motif_store,
    old_rows,
    write_mpeg4_mp4,
)


def _reverse(ds: Dataset, sequence: str = "seq_a") -> Arrangement:
    return Arrangement(
        group="", sequence=sequence, order_by_name={"b.mp4": 0, "a.mp4": 1}
    )


def _order(ds: Dataset, sequence: str = "seq_a") -> list[str]:
    """The committed clip order, by basename."""
    rows = [
        row for row in ds.read_media_index() if str(row.get("sequence", "")) == sequence
    ]
    rows.sort(key=lambda row: int(float(str(row.get("video_order", "0")) or 0)))
    return [Path(str(row["abs_path"])).name for row in rows]


@pytest.mark.usefixtures("requires_ffmpeg")
class TestPreviewIsTheDefault:
    def test_a_preview_writes_nothing(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        ds = scenario_dataset_with_media
        before = _order(ds)

        report = rearrange_media(ds, [_reverse(ds)])

        assert not report.applied
        assert _order(ds) == before, "a preview committed the arrangement"

    def test_applying_commits_the_order(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        ds = scenario_dataset_with_media
        before = _order(ds)

        report = rearrange_media(ds, [_reverse(ds)], apply=True)

        assert report.applied
        assert _order(ds) == list(reversed(before))

    def test_an_empty_request_is_a_no_op_with_the_full_schema(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        from mosaic.core.pipeline.provenance import PROVENANCE_COLUMNS

        report = rearrange_media(scenario_dataset_with_media, [], apply=True)

        assert not report.applied
        assert list(report.reached.columns) == PROVENANCE_COLUMNS


@pytest.mark.usefixtures("requires_ffmpeg")
class TestThePreviewCarriesTheBlastRadius:
    def test_a_reached_feature_is_named_before_anything_moves(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        """The preview walks the features downstream of the sequences about to move."""

        from mosaic.core.pipeline.run import run_feature

        ds = scenario_dataset_with_media
        _ = run_feature(ds, CropLike())

        report = rearrange_media(ds, [_reverse(ds)])

        reached = report.reached
        assert "prov-crop__from__tracks" in set(reached["name"]), (
            "the preview did not name the feature the reorder reaches"
        )
        assert not report.applied


@pytest.mark.usefixtures("requires_ffmpeg")
class TestBlocks:
    def _add_labels(self, ds: Dataset, sequence: str = "seq_a") -> Path:
        index_path = ds.get_root("labels") / "behavior" / "index.csv"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        _ = index_path.write_text(
            "kind,label_format,group,sequence,abs_path\n"
            f"behavior,individual_pair_v1,,{sequence},labels/behavior/{sequence}.npz\n"
        )
        return index_path

    def test_converted_labels_block_a_reorder(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        """Their frame indices are sequence-global and the remap is not built."""
        ds = scenario_dataset_with_media
        _ = self._add_labels(ds)
        before = _order(ds)

        report = rearrange_media(ds, [_reverse(ds)], apply=True)

        assert not report.applied
        assert not report.would_proceed
        assert any("converted labels" in reason for reason in report.blocked)
        assert _order(ds) == before, "a blocked reorder was committed anyway"

    def test_force_overrides_and_the_report_still_says_what_it_ran_over(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        """A forced run is not a silent one."""
        ds = scenario_dataset_with_media
        _ = self._add_labels(ds)
        before = _order(ds)

        report = rearrange_media(ds, [_reverse(ds)], apply=True, force=True)

        assert report.applied and report.forced
        assert report.blocked, "a forced run forgot what it overrode"
        assert _order(ds) == list(reversed(before))

    def test_a_sequence_without_labels_is_not_blocked(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        ds = scenario_dataset_with_media
        _ = self._add_labels(ds, sequence="seq_b")

        report = rearrange_media(ds, [_reverse(ds)])

        assert report.would_proceed, (
            "another sequence's labels blocked this one's reorder"
        )


@pytest.mark.usefixtures("requires_ffmpeg")
@pytest.mark.parametrize("sequence", ["seq_a", "7"])
def test_a_reorder_on_a_copy_is_blocked_by_its_sources_labels(
    tmp_path: Path, sequence: str
) -> None:
    """The copy holds no labels of its own, and the linked ones name the frames."""
    source = make_dataset(tmp_path / "source", name="source")
    add_media_sequence(source, sequence)
    _ = add_labels(source, "", sequence, [(0, 0, 1, 0)])
    copy = copy_of(source, tmp_path / "copy")

    report = rearrange_media(copy, [_reverse(copy, sequence)])

    assert not report.would_proceed
    assert any("converted labels (behavior)" in reason for reason in report.blocked)


@pytest.mark.usefixtures("requires_ffmpeg")
class TestTheSharedFileRefusal:
    """Not a block: no force flag should be able to merge two sequences."""

    def test_a_shared_directory_refuses(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        ds = scenario_dataset_with_media
        # Point seq_b's row at seq_a's directory, the shape a hand-edited index
        # or a flat legacy layout produces.
        from mosaic.core.pipeline.media_index import (
            frame_from_rows,
            load_media_index_frame,
            write_media_index_rows,
        )

        index_path = ds.get_root("media_raw") / "index.csv"
        frame = load_media_index_frame(index_path)
        rows = frame.to_dict(orient="records")
        intruder = dict(rows[0])
        intruder["sequence"] = "seq_b"
        intruder["abs_path"] = str(rows[0]["abs_path"])
        intruder["name"] = "intruder.mp4"
        write_media_index_rows(index_path, frame_from_rows([*rows, intruder]))

        with pytest.raises(ValueError, match="also holds media for"):
            _ = rearrange_media(ds, [_reverse(ds)])

    def test_an_unknown_sequence_refuses(
        self, scenario_dataset_with_media: Dataset
    ) -> None:
        with pytest.raises(ValueError, match="no media rows"):
            _ = rearrange_media(
                scenario_dataset_with_media,
                [Arrangement(group="", sequence="nope", order_by_name={})],
            )


@pytest.mark.usefixtures("requires_ffmpeg")
class TestTheReadabilityRule:
    """Block a regression, never a sequence that was already broken.

    Driven through the verdicts rather than through crafted media: what is under
    test is the asymmetry, and the comparison itself is asserted against real
    frame rates in the uniformity suite.
    """

    def _verdicts(self, readable: bool) -> dict[str, object]:
        from mosaic_media import PropertyMismatch

        from mosaic.core.media.uniformity import UniformityVerdict

        mismatch = (
            None if readable else PropertyMismatch(field="fps", first=29.0, other=28.0)
        )
        return {"": UniformityVerdict(mismatch=mismatch, unmeasured=())}

    def _patch(
        self,
        ds: Dataset,
        monkeypatch: pytest.MonkeyPatch,
        *,
        before: bool,
        after: bool,
    ) -> None:
        def fake(
            group: str,
            sequence: str,
            *,
            order_by_name: object = None,
            index_filename: str = "index.csv",
        ) -> dict[str, object]:
            readable = before if order_by_name is None else after
            return {} if readable else self._verdicts(readable=False)

        monkeypatch.setattr(ds, "sequence_uniformity", fake)

    def test_a_regression_blocks(
        self, scenario_dataset_with_media: Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ds = scenario_dataset_with_media
        self._patch(ds, monkeypatch, before=True, after=False)

        report = rearrange_media(ds, [_reverse(ds)], apply=True)

        assert not report.applied
        assert any("would not after this order" in reason for reason in report.blocked)

    def test_an_already_unreadable_sequence_does_not_block(
        self, scenario_dataset_with_media: Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Refusing here would strand it -- reordering may be how it gets fixed."""
        ds = scenario_dataset_with_media
        self._patch(ds, monkeypatch, before=False, after=False)

        report = rearrange_media(ds, [_reverse(ds)], apply=True)

        assert report.applied, "a sequence that was already broken was stranded"
        assert not report.blocked

    def test_a_repair_does_not_block(
        self, scenario_dataset_with_media: Dataset, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ds = scenario_dataset_with_media
        self._patch(ds, monkeypatch, before=False, after=True)

        report = rearrange_media(ds, [_reverse(ds)], apply=True)

        assert report.applied and not report.blocked


def _clips(folder: Path, *names: str) -> tuple[Path, ...]:
    paths = tuple(folder / name for name in names)
    for path in paths:
        write_mpeg4_mp4(path, shade="from-name")
    return paths


def _index(ds: Dataset, sequence: str, *files: Path, camera: str = "") -> None:
    order = {path.name: position for position, path in enumerate(files)}
    _ = ds.write_media_index(
        [
            MediaIndexScope(
                files=files,
                group="",
                sequence=sequence,
                order_by_name=order,
                camera=camera,
            )
        ]
    )


def _rows_of(ds: Dataset, sequence: str) -> list[dict[str, str]]:
    return [row for row in ds.read_media_index() if row["sequence"] == sequence]


@pytest.mark.usefixtures("requires_ffmpeg")
class TestTheSequencesOwnFiles:
    """A reorder writes the rows of the files that the sequence's rows name."""

    @pytest.fixture
    def ds(self, tmp_path: Path) -> Dataset:
        return make_dataset(tmp_path.resolve())

    def test_a_folder_shared_with_another_sequence(self, ds: Dataset) -> None:
        folder = ds.get_root("media_raw") / "flat"
        a, b, c = _clips(folder, "a.mp4", "b.mp4", "c.mp4")
        _index(ds, "seq_a", a, b)
        _index(ds, "seq_b", c)
        other = _rows_of(ds, "seq_b")

        report = rearrange_media(ds, [_reverse(ds)], apply=True)

        assert report.applied
        assert _order(ds) == ["b.mp4", "a.mp4"]
        assert _rows_of(ds, "seq_b") == other

    def test_clips_directly_in_the_media_root(self, ds: Dataset) -> None:
        root = ds.get_root("media_raw")
        a, b = _clips(root, "a.mp4", "b.mp4")
        (theirs,) = _clips(root / "seq_b", "c.mp4")
        _ = _clips(root / "seq_b", "unindexed.mp4")
        _ = _clips(root, "stray.mp4")
        _index(ds, "seq_a", a, b)
        _index(ds, "seq_b", theirs)
        other = _rows_of(ds, "seq_b")

        _ = rearrange_media(ds, [_reverse(ds)], apply=True)

        assert _order(ds) == ["b.mp4", "a.mp4"]
        assert _rows_of(ds, "seq_b") == other
        assert len(ds.read_media_index()) == 3

    def test_clips_of_another_extension_stay_indexed(self, ds: Dataset) -> None:
        a, b = _clips(ds.get_root("media_raw") / "seq_a", "a.mov", "b.mov")
        _index(ds, "seq_a", a, b)

        _ = rearrange_media(
            ds,
            [Arrangement("", "seq_a", {"b.mov": 0, "a.mov": 1})],
            apply=True,
        )

        assert _order(ds) == ["b.mov", "a.mov"]

    def test_a_sequence_spanning_folders(self, ds: Dataset) -> None:
        root = ds.get_root("media_raw")
        (a,) = _clips(root / "day1", "a.mp4")
        (b,) = _clips(root / "day2", "b.mp4")
        _index(ds, "seq_a", a)
        _ = ds.write_media_index(
            [
                MediaIndexScope(
                    files=(b,),
                    group="",
                    sequence="seq_a",
                    order_by_name={"b.mp4": 1},
                )
            ]
        )
        assert _order(ds) == ["a.mp4", "b.mp4"]

        _ = rearrange_media(ds, [_reverse(ds)], apply=True)

        assert _order(ds) == ["b.mp4", "a.mp4"]

    def test_each_file_keeps_its_camera(self, ds: Dataset) -> None:
        folder = ds.get_root("media_raw") / "flat"
        a, b = _clips(folder, "a.mp4", "b.mp4")
        _index(ds, "seq_a", a, camera="L")
        _index(ds, "seq_a", b, camera="R")

        _ = rearrange_media(ds, [_reverse(ds)], apply=True)

        cameras = {row["name"]: row["camera"] for row in _rows_of(ds, "seq_a")}
        assert cameras == {"a.mp4": "L", "b.mp4": "R"}

    @pytest.mark.parametrize("apply", [False, True], ids=["preview", "apply"])
    def test_a_name_of_two_files_refuses(self, ds: Dataset, apply: bool) -> None:
        root = ds.get_root("media_raw")
        _index(ds, "seq_a", *_clips(root / "day1", "1.mp4", "2.mp4"))
        _index(ds, "seq_a", *_clips(root / "day2", "1.mp4"))
        before = ds.read_media_index()
        swapped = Arrangement("", "seq_a", {"2.mp4": 0, "1.mp4": 1})

        with pytest.raises(ValueError, match="names more than one file"):
            _ = rearrange_media(ds, [swapped], apply=apply, force=True)

        assert ds.read_media_index() == before

    def test_a_name_of_two_cameras_orders_each(self, ds: Dataset) -> None:
        root = ds.get_root("media_raw")
        _index(ds, "seq_a", *_clips(root / "left", "1.mp4", "2.mp4"), camera="L")
        _index(ds, "seq_a", *_clips(root / "right", "1.mp4", "2.mp4"), camera="R")

        _ = rearrange_media(
            ds, [Arrangement("", "seq_a", {"2.mp4": 0, "1.mp4": 1})], apply=True
        )

        order = {
            (row["camera"], row["name"]): int(row["video_order"])
            for row in _rows_of(ds, "seq_a")
        }
        assert order == {
            ("L", "2.mp4"): 0,
            ("L", "1.mp4"): 1,
            ("R", "2.mp4"): 0,
            ("R", "1.mp4"): 1,
        }


@pytest.mark.usefixtures("requires_ffmpeg")
@pytest.mark.parametrize(
    "case", ["two-cameras", "old-rows", "one-unnamed", "beside-a-video"]
)
def test_a_reorder_of_stores_changes_no_camera(
    tmp_path: Path, make_imgstore: MakeStore, case: str
) -> None:
    """Also of a store that has no camera beside a named one."""
    ds = make_dataset(tmp_path)
    folder = ds.get_root("media_raw") / "night"
    names = {"early.A": "A", "late.A": "A"}
    if case != "beside-a-video":
        names |= {"early.B": "B", "late.B": "B"}
    files = [
        motif_store(make_imgstore, folder / name, serial)
        for name, serial in names.items()
    ]
    if case == "beside-a-video":
        files.extend(_clips(folder, "early.mp4", "late.mp4"))
    _ = ds.write_media_index(
        [MediaIndexScope(files=tuple(files), group="", sequence="night")]
        if case == "beside-a-video"
        else [
            MediaIndexScope(
                files=tuple(files[start : start + 2]), group="", sequence="night"
            )
            for start in (0, 2)
        ]
    )
    if case == "old-rows":
        old_rows(ds)
    if case == "one-unnamed":
        unnamed = MediaIndexScope(
            files=tuple(files[:2]), group="", sequence="night", camera=""
        )
        _ = ds.write_media_index([unnamed])
    before = {row["name"]: row["camera"] for row in ds.read_media_index()}
    assert len(set(before.values())) == 2
    assert ("" in before.values()) is (case in ("one-unnamed", "beside-a-video"))

    order = {name: int(name.startswith("early")) for name in before}
    _ = rearrange_media(ds, [Arrangement("", "night", order)], apply=True)

    rows = ds.read_media_index()
    assert {row["name"]: row["camera"] for row in rows} == before
    assert {row["name"]: int(row["video_order"]) for row in rows} == order
