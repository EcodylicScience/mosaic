"""Test the ``preprocess`` op, which turns each camera's media into one variant file.

Each camera's clips are read one at a time, or the upstream variant's file when
``media`` names one, the steps are applied to every selected frame, and the
frames are encoded to a partial file that is counted before it is published. The
row beside it records the file's placement in its entry's source, and a consumer
never probes the file again. Every refusal of a recipe is raised before
any entry is decoded.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt
import pytest
from mosaic_media import MediaProbeError, probe_media
from mosaic_media.hwaccel import encoder_available
from mosaic_media.transcode import TranscodeError
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.helpers import make_entry_key
from mosaic.core.media.preprocess import FrameMap, Placement
from mosaic.core.media.video_io import open_frame_reader
from mosaic.core.pipeline import encoder_requirement, entry_claim, preprocess
from mosaic.core.pipeline.expected_entries import read_expected_entries
from mosaic.core.pipeline.graph.lanes import TRANSCODE_LANE, lane_for_step
from mosaic.core.pipeline.identity_scheme import read_identity_scheme
from mosaic.core.pipeline.index_commit import index_from_root
from mosaic.core.pipeline.job import CancelToken, Cancelled, JobContext
from mosaic.core.pipeline.markers import (
    InflightMarker,
    clear_inflight,
    new_inflight,
    read_inflight,
    write_inflight,
)
from mosaic.core.pipeline.op_identity import OP_IDENTITY_SCHEME
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.preprocess import (
    H264PipeWriter,
    PreprocessOp,
    PreprocessParams,
    PreprocessRefused,
    VariantWriter,
    preprocess_entry_failures,
    preprocess_identity,
)
from mosaic.core.pipeline.preprocess_index import (
    MediaVariantDriftedError,
    MediaVariantMissingError,
    build_media_variant_row,
    media_variant_facts,
    media_variant_placement,
    media_variant_rows,
    write_media_variant_row,
)
from mosaic.core.pipeline.preprocess_layout import (
    media_variant_index_path,
    media_variant_path,
    media_variant_recipe_path,
    media_variant_run_root,
    media_variant_work_root,
    media_variants_root,
)
from mosaic.core.pipeline.rows_file import Append, Finish
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.tracks_index import media_composition_for
from mosaic.core.pipeline.variant_source import VariantLookup
from mosaic.core.scope import Scope
from mosaic.runlog import (
    DroppedEntry,
    batch_commit_state,
    commit_execution_id,
    parse_instant,
    reduce_run_log,
    run_log_path,
)

from tests.helpers import (
    GatedSeam,
    IndexReads,
    Killed,
    MediaClip,
    add_media_variant,
    assert_tree_unchanged,
    camera_variant_file,
    commit,
    declared_entries,
    declared_families,
    declared_pairs,
    end_as_killed,
    enter_attempt_mode,
    execution_id,
    expect_entries,
    expected_record_path,
    count_index_reads,
    ended_held,
    encoders_listed,
    entry_error_lines,
    hold_first_call,
    holder_on_disk,
    in_a_batch,
    index_media_sequence,
    keep_first_camera_of_variant,
    make_dataset,
    observed,
    paint_frame_code,
    printed_command_words,
    recorded_mutations,
    read_frame_code,
    rowed_entries,
    run_overlapping,
    taken_by_another_process,
    terminal_of,
    tree_snapshot,
    write_h264_mp4,
    write_media_index,
    write_painted_entry,
    write_two_camera_entry,
)

_KIND = "preprocess"
_SIZE = (64, 48)

type Image = npt.NDArray[np.uint8]
type Step = dict[str, object]


def _crop(x: int, y: int, width: int, height: int) -> Step:
    return {"step": "crop", "x": x, "y": y, "width": width, "height": height}


def _trim(start: int, stop: int) -> Step:
    return {"step": "trim", "start": start, "stop": stop}


def _decimate(every: int) -> Step:
    return {"step": "decimate", "every": every}


_GRAYSCALE: Step = {"step": "grayscale"}


_LEVEL_TOLERANCE = 5
"""The largest distance between two decodes of one flat frame, one encode apart.

One encode moves a flat frame by about 2 levels, and painted levels are 12 apart,
so a frame within this tolerance of another's level is that frame and not a
neighbor. A test identifying a frame through the source's encode and the
variant's paints a frame code instead: each conversion darkens a flat level, by
as much as 6 levels over four of them on x86_64 Linux.
"""


def _level(frame: int, base: int) -> int:
    """Return the gray level that source frame *frame* of an entry is painted with.

    There are eighteen levels 12 apart, repeating every 18 frames. Any two frames
    closer together than that are told apart after decoding.
    """
    return 16 + (base + 12 * frame) % 216


def _entry(
    ds: Dataset,
    sequence: str,
    clips: Sequence[tuple[int, float]],
    *,
    base: int = 0,
) -> None:
    """Write and index *sequence*'s clips, each ``(frames, fps)``, in order.

    Every frame is flat at :func:`_level` of its frame number across the whole
    entry. The clips continue one another.
    """
    width, height = _SIZE

    def paint(frame: int) -> Image:
        return np.full((height, width, 3), _level(frame, base), np.uint8)

    _ = write_painted_entry(ds, sequence, clips, paint, size=_SIZE)


def _params(
    steps: list[Step], *, media: str = "", fps: float | None = None
) -> PreprocessParams:
    return PreprocessParams.model_validate({"steps": steps, "media": media, "fps": fps})


def _run(
    ds: Dataset,
    steps: list[Step],
    sequences: Sequence[str] = ("s",),
    *,
    media: str = "",
    fps: float | None = None,
    codec: str = "av1",
    overwrite: bool = False,
    execution_id: str | None = None,
) -> str:
    return run_op(
        ds,
        _KIND,
        {"steps": steps, "media": media, "fps": fps, "codec": codec},
        scope=Scope(entries=[("", sequence) for sequence in sequences]),
        overwrite=overwrite,
        execution_id=execution_id,
    )


def _row(ds: Dataset, run_id: str, sequence: str = "s") -> dict[str, str]:
    row = media_variant_rows(ds, run_id).get(("", sequence, ""))
    assert row is not None, f"no row for {sequence} under {run_id}"
    return row


def _forget_composition(ds: Dataset, run_id: str, sequence: str = "s") -> None:
    """Record *sequence*'s variant row again with a blank media composition."""
    row = _row(ds, run_id, sequence)
    write_media_variant_row(
        ds,
        build_media_variant_row(
            ds,
            path=media_variant_path(ds, run_id, "", sequence, ""),
            run_id=run_id,
            group="",
            sequence=sequence,
            camera="",
            upstream="",
            upstream_video_uuid="",
            placement=media_variant_placement(row),
            facts=media_variant_facts(row),
            encoder=row["encoder"],
            consumed_media_composition="",
            output_digest=row["output_digest"],
        ),
    )


def _means(path: Path) -> list[float]:
    """Return the mean level of each frame of *path*, decoded for analysis."""
    with open_frame_reader(path, target="analysis") as reader:
        return [float(np.mean(frame)) for _, frame in reader]


def _codes(path: Path) -> list[int]:
    """Return the frame code of each frame of *path*, decoded for analysis."""
    with open_frame_reader(path, target="analysis") as reader:
        return [read_frame_code(frame) for _, frame in reader]


def _entries_written(ds: Dataset, execution_id: str) -> int:
    snapshot = reduce_run_log(run_log_path(ds.base_dir, execution_id))
    assert snapshot is not None
    return snapshot["entries_written"]


def _variant_files(ds: Dataset) -> list[Path]:
    """Return every ``.mp4`` under the variants root, work directories included."""
    root = media_variants_root(ds)
    return sorted(root.rglob("*.mp4")) if root.exists() else []


def _partial(ds: Dataset, run_id: str, sequence: str) -> Path:
    """Return the path where the op encodes *sequence*'s variant before publishing."""
    return media_variant_work_root(ds, run_id) / sequence / f"{sequence}.partial.mp4"


class _WriterSpy:
    """Counts the variant writers that the op opens, and may wrap each one."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        wrap: Callable[[VariantWriter], VariantWriter] | None = None,
        params_for: Callable[[PreprocessParams], PreprocessParams] | None = None,
    ) -> None:
        self.opened: list[Path] = []
        real = preprocess.open_variant_writer

        def spy(
            params: PreprocessParams, path: Path, width: int, height: int, fps: float
        ) -> VariantWriter:
            self.opened.append(path)
            chosen = params if params_for is None else params_for(params)
            writer = real(chosen, path, width, height, fps)
            return writer if wrap is None else wrap(writer)

        monkeypatch.setattr(preprocess, "open_variant_writer", spy)


class _DroppingWriter:
    """Writes every frame but the first, and reports all of them as written."""

    def __init__(self, inner: VariantWriter) -> None:
        self._inner = inner
        self._seen = 0

    def write(self, frame: Image) -> None:
        self._seen += 1
        if self._seen > 1:
            self._inner.write(frame)

    def close(self) -> None:
        self._inner.close()

    @property
    def frames_written(self) -> int:
        return self._seen

    @property
    def encoder_name(self) -> str:
        return self._inner.encoder_name


# --- one entry's media ------------------------------------------------------


@pytest.mark.media
def test_a_single_clip_crop_is_the_cropped_size_count_and_codec(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(20, 30.0)])

    run_id = _run(ds, [_crop(8, 8, 32, 24)])

    path = media_variant_path(ds, run_id, "", "s", "")
    facts = probe_media(path)
    assert (facts.width, facts.height, facts.codec_name) == (32, 24, "av1")
    assert facts.frame_count == 20
    row = _row(ds, run_id)
    placement = media_variant_placement(row)
    assert placement.fps == pytest.approx(30.0)
    assert placement == Placement(
        offset_x=8,
        offset_y=8,
        width=32,
        height=24,
        source_width=64,
        source_height=48,
        source_frame_count=20,
        frames=FrameMap(0, 1, 20),
        fps=placement.fps,
    )
    assert int(row["frame_count"]) == media_variant_placement(row).frames.count
    assert row["encoder"] == "libsvtav1"
    assert row["upstream"] == ""
    assert row["upstream_video_uuid"] == ""
    assert row["video_uuid"] == facts.video_uuid
    assert row["consumed_media_composition"] == media_composition_for(ds, "", "s")
    assert row["consumed_media_composition"] != ""
    assert _variant_files(ds) == [path]


@pytest.mark.media
def test_a_step_less_h264_variant_is_every_source_frame_in_h264(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _ = write_painted_entry(ds, "s", [(20, 30.0), (20, 30.0)], paint_frame_code)

    run_id = _run(ds, [], codec="h264")

    path = media_variant_path(ds, run_id, "", "s", "")
    facts = probe_media(path)
    width, height = _SIZE
    assert (facts.width, facts.height, facts.codec_name) == (width, height, "h264")
    assert _codes(path) == list(range(40))
    row = _row(ds, run_id)
    assert media_variant_placement(row).frames == FrameMap(0, 1, 40)
    assert row["encoder"] == "libx264"


@pytest.mark.media
def test_trim_and_decimate_across_clips_keep_the_mapped_source_frames(
    tmp_path: Path,
) -> None:
    """Frame ``i`` of the variant is source frame ``7 + 3 * i``, across both clips."""
    ds = make_dataset(tmp_path / "ds")
    _ = write_painted_entry(ds, "s", [(30, 30.0), (30, 30.0)], paint_frame_code)

    run_id = _run(ds, [_trim(7, 50), _decimate(3)])

    kept = list(range(7, 50, 3))
    assert len(kept) == 15
    assert _codes(media_variant_path(ds, run_id, "", "s", "")) == kept
    row = _row(ds, run_id)
    assert media_variant_placement(row).frames == FrameMap(7, 3, 15)
    assert media_variant_placement(row).fps == pytest.approx(10.0)


@pytest.mark.media
@pytest.mark.parametrize(("fps", "labeled"), [(None, 30.0), (25.0, 25.0)])
def test_a_mixed_rate_entry_is_labeled_at_the_first_clips_rate_or_at_fps(
    tmp_path: Path, fps: float | None, labeled: float
) -> None:
    """Clips at 30 and 31 fps are read one at a time onto one uniform grid.

    Each clip has three hundred frames, because rate uniformity is judged on the
    drift accumulated over a clip. Over ten frames, 30 beside 31 fps reads as
    uniform.
    """
    ds = make_dataset(tmp_path / "ds")
    _ = write_painted_entry(ds, "s", [(300, 30.0), (300, 31.0)], paint_frame_code)
    run_id = _run(ds, [_trim(290, 320)], fps=fps)

    path = media_variant_path(ds, run_id, "", "s", "")
    facts = probe_media(path)
    assert facts.fps == pytest.approx(labeled)
    assert facts.frame_count == 30
    assert media_variant_placement(_row(ds, run_id)).fps == pytest.approx(labeled)
    assert _codes(path) == list(range(290, 320))


@pytest.mark.media
def test_an_imgstore_entry_is_read_without_an_export(
    tmp_path: Path, make_imgstore: Callable[..., tuple[Path, list[Image]]]
) -> None:
    ds = make_dataset(tmp_path / "ds", roots=["media", "tracks"])
    search = tmp_path / "raw"
    _ = make_imgstore(name="rec", nframes=12, parent=search, fill=True)
    ds.index_media([search])
    (entry,) = ds.resolve_media_scope(None)

    run_id = run_op(
        ds,
        _KIND,
        {"steps": [_crop(16, 12, 32, 24)]},
        scope=Scope(entries=[(entry.group, entry.sequence)]),
    )

    path = media_variant_path(ds, run_id, entry.group, entry.sequence, entry.camera)
    facts = probe_media(path)
    assert (facts.width, facts.height, facts.frame_count) == (32, 24, 12)


# --- a variant read by another ----------------------------------------------


_UPSTREAM_STEPS: list[Step] = [_crop(8, 8, 48, 32), _trim(2, 18)]


@pytest.mark.media
def test_a_chained_variant_composes_its_placement(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(20, 30.0)])
    upstream = _run(ds, _UPSTREAM_STEPS)

    run_id = _run(ds, [_crop(16, 12, 24, 16), _decimate(2)], media=upstream)

    row = _row(ds, run_id)
    placement = media_variant_placement(row)
    assert placement.fps == pytest.approx(15.0)
    assert placement == Placement(
        offset_x=16,
        offset_y=12,
        width=24,
        height=16,
        source_width=64,
        source_height=48,
        source_frame_count=20,
        frames=FrameMap(2, 2, 8),
        fps=placement.fps,
    )
    assert row["upstream"] == upstream
    assert row["upstream_video_uuid"] == _row(ds, upstream)["video_uuid"]
    # Source frames 2, 4, ..., 16 are the upstream file's frames 0, 2, ..., 14.
    # The test compares with that file rather than the painted levels, which are
    # one encode further away.
    means = _means(media_variant_path(ds, run_id, "", "s", ""))
    upstream_means = _means(media_variant_path(ds, upstream, "", "s", ""))
    assert means == pytest.approx(upstream_means[0:16:2], abs=_LEVEL_TOLERANCE)


@pytest.mark.media
def test_a_chained_variant_is_encoded_again_when_its_upstream_is_rewritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(20, 30.0)])
    upstream = _run(ds, _UPSTREAM_STEPS)
    downstream: list[Step] = [_crop(16, 12, 24, 16)]
    run_id = _run(ds, downstream, media=upstream)
    before = _row(ds, upstream)["video_uuid"]

    # The same recipe is written again with other bytes, as another machine's
    # encoder writes it.
    with monkeypatch.context() as patched:
        _ = _WriterSpy(
            patched, params_for=lambda p: p.model_copy(update={"quality": 40})
        )
        _ = _run(ds, _UPSTREAM_STEPS, overwrite=True)
    after = _row(ds, upstream)["video_uuid"]
    assert after != before
    spy = _WriterSpy(monkeypatch)

    _ = _run(ds, downstream, media=upstream)

    assert len(spy.opened) == 1
    assert _row(ds, run_id)["upstream_video_uuid"] == after


@pytest.mark.media
def test_a_chained_variant_over_a_drifted_upstream_fails_the_entry(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(20, 30.0)])
    upstream = _run(ds, _UPSTREAM_STEPS)
    # The entry's media changes after the upstream variant was written from it.
    _entry(ds, "s", [(20, 30.0)], base=100)
    assert (
        media_composition_for(ds, "", "s")
        != _row(ds, upstream)["consumed_media_composition"]
    )

    with pytest.raises(AllEntriesFailed):
        _ = _run(ds, [_crop(16, 12, 24, 16)], media=upstream, execution_id="drift")

    (line,) = entry_error_lines(ds, "drift")
    assert "MediaVariantDriftedError" in line
    assert upstream in line


@pytest.mark.media
@pytest.mark.parametrize(
    ("steps", "named"),
    [
        ([_crop(0, 0, 24, 16)], "not inside the current image"),
        ([_trim(0, 10)], "outside the frame map"),
    ],
    ids=["a crop outside the upstream image", "a trim before the upstream frames"],
)
def test_a_chained_recipe_the_upstream_cannot_hold_is_refused_for_the_run(
    tmp_path: Path, steps: list[Step], named: str
) -> None:
    """The recipe is refused before any entry is encoded, not as a failed entry.

    ``plan_identity`` does not check a chained recipe, whose upstream may not be
    written yet when a graph plans. This refusal is raised by ``run`` alone.
    """
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(20, 30.0)])
    _entry(ds, "t", [(20, 30.0)], base=50)
    upstream = _run(ds, _UPSTREAM_STEPS, ("s", "t"))

    with pytest.raises(PreprocessRefused, match=named) as refused:
        _ = _run(ds, steps, ("s", "t"), media=upstream)

    assert "preprocess cannot make a variant of s" in str(refused.value)
    downstream = preprocess_identity(_params(steps, media=upstream)).run_id
    assert not media_variant_run_root(ds, downstream).exists()


def test_a_chained_variant_without_its_upstream_row_fails_the_entry(
    three_entry_dataset: Dataset,
) -> None:
    upstream = "preprocess.0.1-0123456789"

    with pytest.raises(AllEntriesFailed):
        _ = run_op(
            three_entry_dataset,
            _KIND,
            {"steps": [_crop(0, 0, 32, 24)], "media": upstream},
            scope=Scope(entries=[("A", "one")]),
            execution_id="missing",
        )

    (line,) = entry_error_lines(three_entry_dataset, "missing")
    assert "MediaVariantMissingError" in line
    assert upstream in line


# --- reuse ------------------------------------------------------------------


@pytest.mark.media
def test_a_second_run_reuses_the_variant_and_reports_it_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    spy = _WriterSpy(monkeypatch)

    run_id = _run(ds, [_GRAYSCALE], execution_id="first")
    again = _run(ds, [_GRAYSCALE], execution_id="second")

    assert again == run_id
    assert len(spy.opened) == 1
    assert _entries_written(ds, "first") == 1
    assert _entries_written(ds, "second") == 1


@pytest.mark.media
def test_a_changed_composition_encodes_the_entry_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    run_id = _run(ds, [_GRAYSCALE])
    recorded = _row(ds, run_id)["consumed_media_composition"]
    _entry(ds, "s", [(12, 30.0)], base=100)
    spy = _WriterSpy(monkeypatch)

    _ = _run(ds, [_GRAYSCALE])

    assert len(spy.opened) == 1
    current = media_composition_for(ds, "", "s")
    assert current != recorded
    assert _row(ds, run_id)["consumed_media_composition"] == current


@pytest.mark.media
def test_a_blank_recorded_composition_is_not_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A blank cell means unknown, and unknown is not a change."""
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    run_id = _run(ds, [_GRAYSCALE])
    _forget_composition(ds, run_id)
    spy = _WriterSpy(monkeypatch)

    _ = _run(ds, [_GRAYSCALE])

    assert spy.opened == []


@pytest.mark.media
def test_a_placement_that_no_longer_fits_is_encoded_again_and_then_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The entry now has 20 frames where its variant was made from 12.

    Its recorded composition is blank. Only the placement then shows that the
    file is out of date. A consumer refuses the file until a plain run of the same
    recipe writes it again.
    """
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    run_id = _run(ds, [_GRAYSCALE])
    _forget_composition(ds, run_id)
    _entry(ds, "s", [(20, 30.0)])
    (entry,) = ds.resolve_media_scope(None)
    with pytest.raises(MediaVariantDriftedError):
        _ = VariantLookup.read(ds, run_id, [("", "s")]).resolve(ds, entry)
    spy = _WriterSpy(monkeypatch)

    _ = _run(ds, [_GRAYSCALE])

    assert len(spy.opened) == 1
    source = VariantLookup.read(ds, run_id, [("", "s")]).resolve(ds, entry)
    assert source.placement.frames.count == 20
    assert source.facts.frame_count == 20


@pytest.mark.media
def test_a_run_records_its_recipe_and_identity_scheme(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    given: dict[str, object] = {
        "steps": [_crop(8, 8, 32, 24), _GRAYSCALE],
        "fps": 12.5,
        "quality": 20,
    }

    run_id = run_op(ds, _KIND, given, scope=Scope(entries=[("", "s")]))

    recorded = json.loads(media_variant_recipe_path(ds, run_id).read_text())
    assert recorded == PreprocessParams.model_validate(given).model_dump(mode="json")
    run_root = media_variant_run_root(ds, run_id)
    assert read_identity_scheme(run_root) == OP_IDENTITY_SCHEME


@pytest.mark.media
def test_the_printed_rewrite_command_runs_the_recorded_recipe(tmp_path: Path) -> None:
    """A consumer's remedy for a missing file, run as printed, writes it again."""
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    run_id = _run(ds, [_crop(8, 8, 32, 24), _decimate(2)], fps=12.5)
    dest = media_variant_path(ds, run_id, "", "s", "")
    dest.unlink()
    (entry,) = ds.resolve_media_scope(None)
    with pytest.raises(MediaVariantMissingError) as missing:
        _ = VariantLookup.read(ds, run_id, [("", "s")]).resolve(ds, entry)
    argv = printed_command_words(str(missing.value), manifest=ds.manifest_path)
    assert argv[:2] == ["mosaic", "run"]

    result = CliRunner().invoke(app, argv[1:])

    assert result.exit_code == 0, result.output
    assert run_id in result.output
    assert dest.is_file()
    assert _row(ds, run_id)["frame_count"] == "6"


@pytest.mark.media
def test_overwrite_encodes_a_current_variant_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    _ = _run(ds, [_GRAYSCALE])
    spy = _WriterSpy(monkeypatch)

    _ = _run(ds, [_GRAYSCALE], overwrite=True)

    assert len(spy.opened) == 1


# --- publishing -------------------------------------------------------------


@pytest.mark.media
def test_a_short_encode_is_refused_and_its_partial_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    _ = _WriterSpy(monkeypatch, wrap=_DroppingWriter)

    with pytest.raises(AllEntriesFailed):
        _ = _run(ds, [_GRAYSCALE], execution_id="short")

    run_id = preprocess_identity(_params([_GRAYSCALE])).run_id
    path = media_variant_path(ds, run_id, "", "s", "")
    assert not path.exists()
    assert _variant_files(ds) == [_partial(ds, run_id, "s")]
    assert ("", "s", "") not in media_variant_rows(ds, run_id)
    (line,) = entry_error_lines(ds, "short")
    assert "11" in line
    assert "12" in line


@pytest.mark.media
def test_an_encode_never_writes_where_another_entry_publishes(tmp_path: Path) -> None:
    """Entry ``a`` encoding again leaves entry ``a.partial``'s variant file alone.

    The partial is written inside the entry's work directory. Beside the
    destination it was ``a.partial.mp4``, the file that ``a.partial`` publishes, and
    renaming it into ``a.mp4`` took that file away.
    """
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "a", [(12, 30.0)])
    _entry(ds, "a.partial", [(12, 30.0)], base=50)
    run_id = _run(ds, [_GRAYSCALE], ("a", "a.partial"))
    neighbor = media_variant_path(ds, run_id, "", "a.partial", "")
    published = neighbor.read_bytes()

    _ = _run(ds, [_GRAYSCALE], ("a",), overwrite=True)

    assert neighbor.read_bytes() == published
    assert media_variant_path(ds, run_id, "", "a", "").is_file()
    assert _variant_files(ds) == sorted(
        media_variant_path(ds, run_id, "", sequence, "")
        for sequence in ("a", "a.partial")
    )


@pytest.mark.media
def test_one_failing_entry_does_not_stop_the_others(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "broken", [(12, 30.0)])
    _entry(ds, "fine", [(12, 30.0)], base=50)
    (ds.get_root("media_raw") / "broken" / "clip0.mp4").unlink()

    run_id = _run(ds, [_GRAYSCALE], ("broken", "fine"), execution_id="mixed")

    assert media_variant_path(ds, run_id, "", "fine", "").is_file()
    assert not media_variant_path(ds, run_id, "", "broken", "").exists()
    (line,) = entry_error_lines(ds, "mixed")
    assert '"broken"' in line
    assert _entries_written(ds, "mixed") == 1


class _CancellingWriter:
    """Asks the run to stop once the first frame is written."""

    def __init__(self, inner: VariantWriter, token: CancelToken) -> None:
        self._inner = inner
        self._token = token

    def write(self, frame: Image) -> None:
        self._inner.write(frame)
        self._token.cancel()

    def close(self) -> None:
        self._inner.close()

    @property
    def frames_written(self) -> int:
        return self._inner.frames_written

    @property
    def encoder_name(self) -> str:
        return self._inner.encoder_name


@pytest.mark.media
def test_a_cancel_during_an_encode_stops_the_run_and_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The encode heartbeats and checks for a cancel between frames.

    The partial is removed, the row is not written, the entry's claim is
    released, and the next entry is not started.
    """
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    _entry(ds, "t", [(12, 30.0)], base=50)
    token = CancelToken()
    spy = _WriterSpy(monkeypatch, wrap=lambda inner: _CancellingWriter(inner, token))

    with pytest.raises(Cancelled):
        _ = run_op(
            ds,
            _KIND,
            {"steps": [_GRAYSCALE]},
            scope=Scope(entries=[("", "s"), ("", "t")]),
            cancel_token=token,
            execution_id="cancelled",
        )

    run_id = preprocess_identity(_params([_GRAYSCALE])).run_id
    assert len(spy.opened) == 1
    assert _variant_files(ds) == []
    assert ("", "s", "") not in media_variant_rows(ds, run_id)
    assert read_inflight(media_variant_work_root(ds, run_id) / "s") is None
    events = [
        json.loads(line)["ev"]
        for line in run_log_path(ds.base_dir, "cancelled").read_text().splitlines()
    ]
    assert events[-1] == "cancelled"
    assert "heartbeat" in events


class _KilledWriter:
    """Asks the run to stop, then fails as an encoder killed by its signal does.

    A cancel reaches the process group, so the encoder dies with an error of its
    own before the op checks for the cancel.
    """

    def __init__(self, inner: VariantWriter, token: CancelToken) -> None:
        self._inner = inner
        self._token = token

    def write(self, frame: Image) -> None:
        self._token.cancel()
        raise TranscodeError("ffmpeg exited with code -15")

    def close(self) -> None:
        self._inner.close()

    @property
    def frames_written(self) -> int:
        return self._inner.frames_written

    @property
    def encoder_name(self) -> str:
        return self._inner.encoder_name


@pytest.mark.media
def test_an_encoder_killed_by_a_cancel_is_a_cancel_and_not_a_lost_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last entry's encode fails after the cancel, and no check follows it."""
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    token = CancelToken()
    _ = _WriterSpy(monkeypatch, wrap=lambda inner: _KilledWriter(inner, token))

    with pytest.raises(Cancelled):
        _ = run_op(
            ds,
            _KIND,
            {"steps": [_GRAYSCALE]},
            scope=Scope(entries=[("", "s")]),
            cancel_token=token,
            execution_id="killed",
        )

    snapshot = reduce_run_log(run_log_path(ds.base_dir, "killed"))
    assert snapshot is not None
    assert snapshot["status"] == "cancelled"
    assert entry_error_lines(ds, "killed") == []


_HOLDER = "someone-else"


def _hold(ds: Dataset, sequence: str, *, expired: bool = False) -> Path:
    """Write a claim by another execution on *sequence*'s working directory.

    Returns:
        The claimed directory. A live claim expires an hour from now, and an
        expired one a day ago, with no run-log of its holder to say it ended.
    """
    run_id = preprocess_identity(_params([_GRAYSCALE])).run_id
    held = media_variant_work_root(ds, run_id) / sequence
    held.mkdir(parents=True)
    claim = new_inflight(
        execution_id=_HOLDER, host="other-host", pid=1, phase=None, idle_seconds=3600.0
    )
    if expired:
        claim = claim.model_copy(update={"expires_at": "2000-01-01T00:00:00+00:00"})
    write_inflight(held, claim)
    return held


def _release_after(delay: float, held: Path) -> threading.Timer:
    """Start the timer that has the holder of *held* release it after *delay*."""
    timer = threading.Timer(delay, clear_inflight, (held,), {"execution_id": _HOLDER})
    timer.start()
    return timer


@pytest.mark.media
@pytest.mark.usefixtures("quick_polling")
def test_a_run_waits_for_a_held_entry_and_then_encodes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    spy = _WriterSpy(monkeypatch)
    held = _hold(ds, "s")
    timer = _release_after(0.5, held)

    run_id = _run(ds, [_GRAYSCALE], execution_id="waiting")
    timer.join()

    assert media_variant_path(ds, run_id, "", "s", "").is_file()
    assert _row(ds, run_id)["encoder"]
    assert len(spy.opened) == 1
    assert _entries_written(ds, "waiting") == 1
    snapshot = reduce_run_log(run_log_path(ds.base_dir, "waiting"))
    assert snapshot is not None
    assert snapshot["status"] == "finished"
    assert read_inflight(held) is None


@pytest.mark.media
@pytest.mark.usefixtures("quick_polling")
def test_a_waiting_run_heartbeats_while_it_waits(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    held = _hold(ds, "s")
    timer = _release_after(0.6, held)

    _ = _run(ds, [_GRAYSCALE], execution_id="waiting")
    timer.join()

    events = [
        json.loads(line)["ev"]
        for line in run_log_path(ds.base_dir, "waiting").read_text().splitlines()
    ]
    first_entry_end = events.index("entry_end")
    assert "heartbeat" in events[:first_entry_end]


@pytest.mark.media
@pytest.mark.usefixtures("quick_polling")
def test_a_cancel_ends_the_wait_and_leaves_the_holders_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    spy = _WriterSpy(monkeypatch)
    held = _hold(ds, "s")
    token = CancelToken()
    timer = threading.Timer(0.3, token.cancel)
    timer.start()

    with pytest.raises(Cancelled):
        _ = run_op(
            ds,
            _KIND,
            {"steps": [_GRAYSCALE]},
            scope=Scope(entries=[("", "s")]),
            cancel_token=token,
            execution_id="cancelled",
        )
    timer.join()

    snapshot = reduce_run_log(run_log_path(ds.base_dir, "cancelled"))
    assert snapshot is not None
    assert snapshot["status"] == "cancelled"
    assert spy.opened == []
    holder = read_inflight(held)
    assert holder is not None
    assert holder.execution_id == _HOLDER


@pytest.mark.media
@pytest.mark.usefixtures("quick_polling")
def test_an_expired_claim_is_taken_and_the_entry_encoded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    spy = _WriterSpy(monkeypatch)
    _ = _hold(ds, "s", expired=True)

    run_id = _run(ds, [_GRAYSCALE], execution_id="taking")

    assert media_variant_path(ds, run_id, "", "s", "").is_file()
    assert len(spy.opened) == 1
    assert _entries_written(ds, "taking") == 1


@pytest.mark.media
@pytest.mark.usefixtures("quick_polling")
def test_a_run_encodes_its_other_entries_before_waiting_for_a_held_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run holds no claim while it waits, so a peer waiting on it cannot deadlock."""
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "a_held", [(12, 30.0)])
    _entry(ds, "b_free", [(12, 30.0)], base=50)
    spy = _WriterSpy(monkeypatch)
    held = _hold(ds, "a_held")
    run_id = preprocess_identity(_params([_GRAYSCALE])).run_id
    free_variant = media_variant_path(ds, run_id, "", "b_free", "")

    def release_once_free_is_published() -> None:
        deadline = time.monotonic() + 60.0
        while not free_variant.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        clear_inflight(held, execution_id=_HOLDER)

    watcher = threading.Thread(target=release_once_free_is_published)
    watcher.start()

    _ = _run(ds, [_GRAYSCALE], ("a_held", "b_free"), execution_id="deferring")
    watcher.join()

    assert [path.parent.name for path in spy.opened] == ["b_free", "a_held"]
    assert _entries_written(ds, "deferring") == 2


class _HeldWriter:
    """Passes frames to *inner*, holding the first one at *seam*."""

    def __init__(self, inner: VariantWriter, seam: GatedSeam) -> None:
        self._inner = inner
        self._write = hold_first_call(inner.write, seam)

    def write(self, frame: Image) -> None:
        self._write(frame)

    def close(self) -> None:
        self._inner.close()

    @property
    def frames_written(self) -> int:
        return self._inner.frames_written

    @property
    def encoder_name(self) -> str:
        return self._inner.encoder_name


@pytest.mark.media
@pytest.mark.usefixtures("quick_polling")
def test_two_executions_of_one_entry_and_recipe_encode_it_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    seam = GatedSeam()
    spy = _WriterSpy(monkeypatch, wrap=lambda inner: _HeldWriter(inner, seam))
    run_ids: dict[str, str] = {}

    def run(execution_id: str) -> Callable[[], None]:
        def call() -> None:
            run_ids[execution_id] = _run(ds, [_GRAYSCALE], execution_id=execution_id)

        return call

    outcome = run_overlapping(seam, run("first"), run("second"), capsys)

    assert outcome.first is None
    assert outcome.second is None
    assert "waiting" in outcome.stderr
    assert run_ids["first"] == run_ids["second"]
    assert len(spy.opened) == 1
    for attempt in ("first", "second"):
        snapshot = reduce_run_log(run_log_path(ds.base_dir, attempt))
        assert snapshot is not None
        assert snapshot["status"] == "finished"
        assert snapshot["entries_written"] == 1
    assert ("", "s", "") in media_variant_rows(ds, run_ids["second"])


@pytest.mark.media
def test_an_encode_keeps_its_claim_refreshed_while_the_file_is_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refresh covers the encoder's close and the count and probe of its file.

    Frames refresh the claim as they arrive. Closing an H.264 file can take
    minutes, and no frame arrives then.
    """
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    monkeypatch.setattr(entry_claim, "INFLIGHT_REFRESH_SECONDS", 0.05)
    run_id = preprocess_identity(_params([_GRAYSCALE])).run_id
    work_dir = media_variant_work_root(ds, run_id) / "s"
    real_count = preprocess.coded_frame_count
    stamps: list[str] = []

    def slow_count(path: Path) -> int:
        def stamp() -> str:
            claim = read_inflight(work_dir)
            assert claim is not None
            return claim.expires_at

        stamps.append(stamp())
        time.sleep(0.4)
        stamps.append(stamp())
        return real_count(path)

    monkeypatch.setattr(preprocess, "coded_frame_count", slow_count)

    _ = _run(ds, [_GRAYSCALE])

    before, after = (parse_instant(stamp) for stamp in stamps)
    assert before is not None
    assert after is not None
    assert after > before


# --- refusals ---------------------------------------------------------------


_REFUSALS: dict[str, tuple[MediaClip, list[Step], str]] = {
    "a crop outside the frame": (
        MediaClip(filename="b.mp4", group="B", sequence="one", width=320, height=240),
        [_crop(400, 0, 100, 100)],
        "not inside the current image",
    ),
    "an odd frame size without a crop": (
        MediaClip(filename="b.mp4", group="B", sequence="one", width=641),
        [_GRAYSCALE],
        "641x480",
    ),
    "an empty frame map": (
        MediaClip(filename="b.mp4", group="B", sequence="one", frame_count=0),
        [_GRAYSCALE],
        "do not select a frame",
    ),
}


@pytest.mark.parametrize("case", sorted(_REFUSALS))
def test_a_refused_recipe_is_refused_before_any_entry_is_written(
    tmp_path: Path, case: str
) -> None:
    """The first entry is valid and sorts first, and its files are not written."""
    clip, steps, named = _REFUSALS[case]
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds, [MediaClip(filename="a.mp4", group="A", sequence="one"), clip]
    )

    with pytest.raises(ValueError, match=named) as refused:
        _ = run_op(
            ds,
            _KIND,
            {"steps": steps},
            scope=Scope(entries=[("A", "one"), ("B", "one")]),
        )

    assert "B__one" in str(refused.value)
    run_id = preprocess_identity(_params(steps)).run_id
    assert not media_variant_run_root(ds, run_id).exists()


def test_the_odd_size_refusal_suggests_a_crop(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, [MediaClip(filename="a.mp4", sequence="s", height=479)])

    with pytest.raises(ValueError, match="crop"):
        _ = _run(ds, [_GRAYSCALE])


def test_plan_identity_refuses_a_crop_outside_the_frame(
    three_entry_dataset: Dataset,
) -> None:
    params = _params([_crop(600, 0, 100, 100)])
    scope = three_entry_dataset.resolve_scope(Scope(entries=[("A", "one")]))

    with pytest.raises(ValueError, match="not inside the current image"):
        _ = PreprocessOp().plan_identity(three_entry_dataset, params, scope)


def test_plan_identity_names_a_chained_variant_before_its_upstream_exists(
    three_entry_dataset: Dataset,
) -> None:
    params = _params([_crop(600, 0, 100, 100)], media="preprocess.0.1-0123456789")
    scope = three_entry_dataset.resolve_scope(Scope(entries=[("A", "one")]))

    identity = PreprocessOp().plan_identity(three_entry_dataset, params, scope)

    assert identity == preprocess_identity(params)


def test_plan_identity_passes_over_an_entry_awaiting_a_transcode(
    tmp_path: Path,
) -> None:
    """A rotated original needs an analysis transcode, which a graph may run first."""
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, [MediaClip(filename="a.mp4", sequence="s", rotation=90)])
    params = _params([_crop(600, 0, 100, 100)])
    scope = ds.resolve_scope(Scope(entries=[("", "s")]))

    identity = PreprocessOp().plan_identity(ds, params, scope)

    assert identity == preprocess_identity(params)


def test_plan_identity_resolves_its_scope_in_one_read(
    three_entry_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    scope = three_entry_dataset.resolve_scope(Scope(groups=["A", "B"]))
    reads = count_index_reads(monkeypatch)

    _ = PreprocessOp().plan_identity(
        three_entry_dataset, _params([_crop(0, 0, 32, 24)]), scope
    )

    assert reads.media_scopes == 1


def test_an_entry_awaiting_a_transcode_costs_planning_no_read_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds,
        [
            MediaClip(filename="a.mp4", sequence="a", rotation=90),
            MediaClip(filename="b.mp4", sequence="b"),
            MediaClip(filename="c.mp4", sequence="c"),
        ],
    )
    scope = ds.resolve_scope(Scope(entries=[("", "a"), ("", "b"), ("", "c")]))
    reads = count_index_reads(monkeypatch)

    _ = PreprocessOp().plan_identity(ds, _params([_crop(0, 0, 32, 24)]), scope)

    assert reads.media_scopes == 1


def test_planning_without_a_media_index_reads_for_it_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    params = _params([_crop(0, 0, 32, 24)])
    scope = ds.resolve_scope(Scope(entries=[("", "a"), ("", "b"), ("", "c")]))
    reads = count_index_reads(monkeypatch)

    identity = PreprocessOp().plan_identity(ds, params, scope)

    assert identity == preprocess_identity(params)
    assert reads.media_scopes == 1


def test_an_entry_awaiting_a_transcode_leaves_the_others_checked(
    tmp_path: Path,
) -> None:
    """One entry's refusal to resolve does not end the check of the rest.

    The scope's one read records the rotated original's refusal against that
    entry alone. The rotated one is passed over, and the other is refused for a
    crop outside its frame.
    """
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds,
        [
            MediaClip(filename="a.mp4", sequence="a", rotation=90),
            MediaClip(filename="b.mp4", sequence="b", width=64, height=48),
        ],
    )
    scope = ds.resolve_scope(Scope(entries=[("", "a"), ("", "b")]))

    with pytest.raises(PreprocessRefused, match="variant of b"):
        _ = PreprocessOp().plan_identity(ds, _params([_crop(600, 0, 100, 100)]), scope)


def test_an_entry_with_no_name_is_checked_under_its_first_files_stem(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds,
        [
            MediaClip(filename="clip.mp4", sequence=""),
            MediaClip(filename="b.mp4", sequence="b", width=64, height=48),
        ],
    )
    scope = ds.resolve_scope(Scope(entries=[("", ""), ("", "b")]))

    with pytest.raises(PreprocessRefused, match="variant of clip"):
        _ = PreprocessOp().plan_identity(ds, _params([_crop(600, 0, 100, 100)]), scope)


def test_a_run_reports_no_camera_as_skipped(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The stub files cannot be decoded, and both cameras fail."""
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds,
        [
            MediaClip(filename=f"{camera}.mp4", sequence="s", camera=camera)
            for camera in ("left", "right")
        ],
    )
    scope = ds.resolve_scope(Scope(entries=[("", "s")]))

    _ = PreprocessOp().plan_identity(ds, _params([_GRAYSCALE]), scope)
    assert capsys.readouterr().err == ""

    with pytest.raises(AllEntriesFailed, match="every camera of 1 entries failed"):
        _ = _run(ds, [_GRAYSCALE], execution_id="unreadable")

    assert "skipping" not in capsys.readouterr().err
    errors = entry_error_lines(ds, "unreadable")
    assert [json.loads(line)["key"] for line in errors] == ["s/left", "s/right"]


@pytest.mark.media
def test_a_run_reads_each_index_once_for_its_scope(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chained re-run reads the upstream's rows and its own, once each."""
    ds = make_dataset(tmp_path / "ds")
    sequences = ("s", "t", "u")
    for sequence in sequences:
        _entry(ds, sequence, [(6, 30.0)])
    upstream = _run(ds, [_crop(8, 8, 32, 24)], sequences)
    _ = _run(ds, [_GRAYSCALE], sequences, media=upstream)
    reads = count_index_reads(monkeypatch)

    _ = _run(ds, [_GRAYSCALE], sequences, media=upstream)

    assert reads == IndexReads(media_scopes=1, variant_indexes=2, compositions=1)


# --- the per-entry check ---------------------------------------------------


_UPSTREAM = "preprocess.0.1-aaaaaaaaaa"
"""A variant whose rows a test writes without encoding, 64x48 and 12 frames."""


def _stub_entries(ds: Dataset, frames: dict[str, int]) -> None:
    """Index one 64x48 stub clip per sequence, with its frame count."""
    write_media_index(
        ds,
        [
            MediaClip(
                filename=f"{sequence}.mp4",
                sequence=sequence,
                width=64,
                height=48,
                frame_count=count,
            )
            for sequence, count in frames.items()
        ],
    )


def test_the_per_entry_check_leaves_out_every_entry_that_passes(
    three_entry_dataset: Dataset,
) -> None:
    failures = preprocess_entry_failures(
        three_entry_dataset,
        _params([_crop(0, 0, 32, 24)]),
        [("A", "one"), ("A", "two"), ("B", "one")],
    )

    assert failures == {}


@pytest.mark.parametrize("case", sorted(_REFUSALS))
def test_the_per_entry_check_returns_a_refusal_for_its_entry_alone(
    tmp_path: Path, case: str
) -> None:
    clip, steps, named = _REFUSALS[case]
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds, [MediaClip(filename="a.mp4", group="A", sequence="one"), clip]
    )

    failures = preprocess_entry_failures(
        ds, _params(steps), [("A", "one"), ("B", "one")]
    )

    assert list(failures) == [(("B", "one"), "")]
    refused = failures[(("B", "one"), "")]
    assert isinstance(refused, PreprocessRefused)
    assert named in str(refused)


def test_the_per_entry_check_returns_why_an_entry_cannot_be_read(
    tmp_path: Path,
) -> None:
    """The entries await a transcode, differ in frame size, and lack media.

    They are given out of sorted order, and fail in the order given.
    """
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds,
        [
            MediaClip(filename="a.mp4", sequence="a", rotation=90),
            MediaClip(filename="b0.mp4", sequence="b", width=64, height=48),
            MediaClip(
                filename="b1.mp4", sequence="b", video_order=1, width=32, height=48
            ),
            MediaClip(filename="c.mp4", sequence="c"),
        ],
    )

    failures = preprocess_entry_failures(
        ds, _params([_GRAYSCALE]), [("", "d"), ("", "b"), ("", "c"), ("", "a")]
    )

    assert list(failures) == [(("", "d"), ""), (("", "b"), ""), (("", "a"), "")]
    assert isinstance(failures[(("", "a"), "")], MediaProbeError)
    mismatched = failures[(("", "b"), "")]
    assert isinstance(mismatched, MediaProbeError)
    assert "must decode to one frame size" in str(mismatched)
    missing = failures[(("", "d"), "")]
    assert isinstance(missing, FileNotFoundError)
    assert "the media index does not list it" in str(missing)


def test_the_per_entry_check_returns_a_missing_or_drifted_upstream(
    tmp_path: Path,
) -> None:
    """The upstream lacks ``u``, and ``t`` now has more frames than its file maps."""
    ds = make_dataset(tmp_path / "ds")
    _ = add_media_variant(ds, _UPSTREAM, "s")
    _ = add_media_variant(ds, _UPSTREAM, "t")
    _stub_entries(ds, {"s": 12, "t": 20, "u": 12})

    failures = preprocess_entry_failures(
        ds, _params([_GRAYSCALE], media=_UPSTREAM), [("", "s"), ("", "t"), ("", "u")]
    )

    assert list(failures) == [(("", "t"), ""), (("", "u"), "")]
    assert isinstance(failures[(("", "t"), "")], MediaVariantDriftedError)
    assert isinstance(failures[(("", "u"), "")], MediaVariantMissingError)


def test_the_per_entry_check_reads_each_index_once_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    sequences = ("s", "t", "u")
    for sequence in sequences:
        _ = add_media_variant(ds, _UPSTREAM, sequence)
    _stub_entries(ds, dict.fromkeys(sequences, 12))
    before = tree_snapshot(ds.base_dir)
    reads = count_index_reads(monkeypatch)

    failures = preprocess_entry_failures(
        ds,
        _params([_GRAYSCALE], media=_UPSTREAM),
        [("", sequence) for sequence in sequences],
    )

    assert failures == {}
    assert reads == IndexReads(media_scopes=1, variant_indexes=1, compositions=1)
    assert_tree_unchanged(ds.base_dir, before)


def test_the_per_entry_check_passes_every_camera_and_prints_nothing(
    two_camera_dataset: Dataset, capsys: pytest.CaptureFixture[str]
) -> None:
    failures = preprocess_entry_failures(
        two_camera_dataset, _params([_GRAYSCALE]), [("A", "one")]
    )

    assert failures == {}
    assert capsys.readouterr().err == ""


def _stub_cameras(ds: Dataset, widths: dict[str, int]) -> None:
    """Index one stub clip 48 high for each camera of ``s``, with its width."""
    write_media_index(
        ds,
        [
            MediaClip(
                filename=f"{camera}.mp4",
                sequence="s",
                camera=camera,
                width=width,
                height=48,
            )
            for camera, width in widths.items()
        ],
    )


def test_the_per_entry_check_returns_the_refusal_of_one_camera_alone(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _stub_cameras(ds, {"left": 64, "right": 32})

    failures = preprocess_entry_failures(
        ds, _params([_crop(16, 8, 48, 32)]), [("", "s")]
    )

    assert list(failures) == [(("", "s"), "right")]
    refused = failures[(("", "s"), "right")]
    assert isinstance(refused, PreprocessRefused)
    assert "variant of s/right" in str(refused)


def test_the_later_entry_with_a_shared_key_fails_once_for_all_its_cameras(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds,
        [
            MediaClip(filename="first.mp4", group="a", sequence="b__c"),
            *(
                MediaClip(
                    filename=f"{camera}.mp4", group="a__b", sequence="c", camera=camera
                )
                for camera in ("left", "right")
            ),
        ],
    )

    failures = preprocess_entry_failures(
        ds, _params([_GRAYSCALE]), [("a", "b__c"), ("a__b", "c")]
    )

    assert list(failures) == [(("a__b", "c"), "")]


def test_a_recipe_that_fits_no_camera_of_an_entry_refuses_the_run(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _stub_cameras(ds, {"left": 64, "right": 32})
    steps = [_crop(56, 8, 48, 32)]
    scope = ds.resolve_scope(Scope(entries=[("", "s")]))

    with pytest.raises(PreprocessRefused, match="variant of s/left"):
        _ = PreprocessOp().plan_identity(ds, _params(steps), scope)
    with pytest.raises(PreprocessRefused, match="variant of s/left"):
        _ = _run(ds, steps)


def test_planning_passes_an_entry_with_a_camera_that_the_recipe_fits(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _stub_cameras(ds, {"left": 64, "right": 32})
    params = _params([_crop(16, 8, 48, 32)])
    scope = ds.resolve_scope(Scope(entries=[("", "s")]))

    identity = PreprocessOp().plan_identity(ds, params, scope)

    assert identity == preprocess_identity(params)


_SHARED_NAMES: dict[str, tuple[list[MediaClip], Entry, Entry]] = {
    "a group and sequence split at another separator": (
        [
            MediaClip(filename="first.mp4", group="a", sequence="b__c"),
            MediaClip(filename="later.mp4", group="a__b", sequence="c"),
        ],
        ("a", "b__c"),
        ("a__b", "c"),
    ),
    "a nameless entry labeled by its file's stem": (
        [
            MediaClip(filename="b.mp4", sequence=""),
            MediaClip(filename="other.mp4", sequence="b"),
        ],
        ("", ""),
        ("", "b"),
    ),
    "the second camera of a nameless entry labeled by its file's stem": (
        [
            MediaClip(filename="a.mp4", sequence="", camera="c0"),
            MediaClip(filename="b.mp4", sequence="", camera="c1"),
            MediaClip(filename="other.mp4", sequence="b"),
        ],
        ("", ""),
        ("", "b"),
    ),
}
"""Clips of two entries with one key, the entry that sorts first and the other."""


def _shared_key_message(later: Entry, first: Entry) -> str:
    return (
        f"{later!r} shares the output name {make_entry_key(*later)} with "
        f"{first!r}, which sorts first by group and sequence. Give {later!r}, not the "
        "other entry, "
        "another name: rename the media file or folder that names it, then index "
        "the media again. For a declared media source, that is `mosaic scan`, "
        "after updating its file list if it has one."
    )


@pytest.mark.parametrize("alone", [False, True], ids=["both", "later-alone"])
@pytest.mark.parametrize("case", sorted(_SHARED_NAMES))
def test_the_later_of_two_entries_with_one_entry_key_fails(
    tmp_path: Path, case: str, alone: bool
) -> None:
    """The entries are given in reverse, and the one that sorts first is kept."""
    clips, first, later = _SHARED_NAMES[case]
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, clips)

    entries = [later] if alone else [later, first]
    failures = preprocess_entry_failures(ds, _params([_GRAYSCALE]), entries)

    assert list(failures) == [(later, "")]
    shared = failures[(later, "")]
    assert isinstance(shared, FileNotFoundError)
    assert str(shared) == _shared_key_message(later, first)


@pytest.mark.parametrize("case", sorted(_SHARED_NAMES))
def test_an_owner_whose_media_cannot_be_routed_still_owns_its_entry_key(
    tmp_path: Path, case: str
) -> None:
    """A rotated clip needs a transcode that has not run."""
    clips, first, later = _SHARED_NAMES[case]
    ds = make_dataset(tmp_path / "ds")
    rotated = [
        replace(clip, rotation=90) if clip.sequence != later[1] else clip
        for clip in clips
    ]
    write_media_index(ds, rotated)

    failures = preprocess_entry_failures(ds, _params([_GRAYSCALE]), [first, later])

    assert list(failures) == [(first, ""), (later, "")]
    assert str(failures[(later, "")]) == _shared_key_message(later, first)


@pytest.mark.media
def _refuse_nothing(
    _self: Dataset, _written: Iterable[Entry], _existing: Iterable[Entry]
) -> None:
    """Stand in for the collision refusal while an older index is built."""


def test_a_run_encodes_only_the_first_of_two_entries_with_one_entry_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``(a, b__c)`` and ``(a__b, c)`` both publish ``a__b__c``.

    A media write now refuses the second entry, so the index is the one a dataset
    written before that refusal holds: the refusal is lifted while it is built.
    The variant contains the first entry's frames, and the later entry fails.
    """
    ds = make_dataset(tmp_path / "ds")
    _ = write_painted_entry(ds, "b__c", [(6, 30.0)], paint_frame_code, group="a")
    with monkeypatch.context() as patch:
        patch.setattr(Dataset, "refuse_entry_key_collision", _refuse_nothing)
        _ = write_painted_entry(
            ds,
            "c",
            [(6, 30.0)],
            lambda frame: paint_frame_code(100 + frame),
            group="a__b",
        )

    run_id = run_op(
        ds,
        _KIND,
        {"steps": [_GRAYSCALE]},
        scope=Scope(entries=[("a__b", "c"), ("a", "b__c")]),
        execution_id="shared",
    )

    assert _codes(media_variant_path(ds, run_id, "a", "b__c", "")) == list(range(6))
    assert list(media_variant_rows(ds, run_id)) == [("a", "b__c", "")]
    (line,) = entry_error_lines(ds, "shared")
    assert "('a__b', 'c') shares the output name a__b__c with ('a', 'b__c')" in line

    variant = media_variant_path(ds, run_id, "a", "b__c", "")
    before = (tree_snapshot(variant), variant.read_bytes(), _rows_text(ds, run_id))
    with pytest.raises(AllEntriesFailed):
        _ = run_op(
            ds,
            _KIND,
            {"steps": [_GRAYSCALE]},
            scope=Scope(entries=[("a__b", "c")]),
            execution_id="later-alone",
        )

    (line,) = entry_error_lines(ds, "later-alone")
    assert "('a__b', 'c') shares the output name a__b__c with ('a', 'b__c')" in line
    after = (tree_snapshot(variant), variant.read_bytes(), _rows_text(ds, run_id))
    assert after == before


def _rows_text(ds: Dataset, run_id: str) -> str:
    return repr(media_variant_rows(ds, run_id))


# --- H.264 ------------------------------------------------------------------


@pytest.mark.media
def test_an_h264_variant_is_written_by_libx264(tmp_path: Path) -> None:
    if not encoder_available("libx264"):
        pytest.skip("the ffmpeg on PATH has no libx264")
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])

    run_id = _run(ds, [_crop(8, 8, 32, 24)], codec="h264")

    facts = probe_media(media_variant_path(ds, run_id, "", "s", ""))
    assert (facts.codec_name, facts.pixel_format) == ("h264", "yuv420p")
    assert (facts.width, facts.height, facts.frame_count) == (32, 24, 12)
    assert _row(ds, run_id)["encoder"] == "libx264"


def _decoded(path: Path) -> npt.NDArray[np.float64]:
    """Return every frame of *path*, decoded for analysis, as one float array."""
    with open_frame_reader(path, target="analysis") as reader:
        return np.stack([np.asarray(frame, np.float64) for _, frame in reader])


@pytest.mark.media
def test_an_h264_variant_keeps_the_colors_of_its_source(tmp_path: Path) -> None:
    """Each channel of the variant is within 1.5 levels of the source, on average.

    ffmpeg converts the BGR frames to yuv420p before libx264 encodes them. With
    swscale's default rounding the conversion darkens every channel, blue by 3
    levels for this color. The source is lossless RGB, and its frames decode to
    the painted color.
    """
    if not (encoder_available("libx264") and encoder_available("libx264rgb")):
        pytest.skip("the ffmpeg on PATH has no libx264")
    ds = make_dataset(tmp_path / "ds")
    width, height = _SIZE
    painted = np.full((6, height, width, 3), (60, 120, 200), np.uint8)
    clip = ds.get_root("media_raw") / "s" / "clip0.mp4"
    write_h264_mp4(
        clip, frames=6, size=_SIZE, paint=lambda frame: painted[frame], lossless=True
    )
    index_media_sequence(ds, "s", [clip.name])

    run_id = _run(ds, [_trim(0, 6)], codec="h264")

    assert np.array_equal(_decoded(clip), painted), "the lossless source premise"
    variant = _decoded(media_variant_path(ds, run_id, "", "s", ""))
    error = np.mean(variant - painted, axis=(0, 1, 2))
    assert np.all(np.abs(error) <= 1.5), f"mean error per B, G, R channel: {error}"


def test_an_h264_variant_is_refused_by_name_without_libx264(
    three_entry_dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        encoder_requirement, "encoder_available", encoders_listed("libsvtav1")
    )

    with pytest.raises(TranscodeError, match="built without libx264"):
        _ = run_op(
            three_entry_dataset,
            _KIND,
            {"steps": [_crop(0, 0, 32, 24)], "codec": "h264"},
            scope=Scope(entries=[("A", "one")]),
        )

    assert _variant_files(three_entry_dataset) == []


@pytest.mark.media
def test_the_h264_writer_reports_what_ffmpeg_said(tmp_path: Path) -> None:
    path = tmp_path / "absent" / "variant.mp4"
    frame = np.zeros((48, 64, 3), np.uint8)

    with pytest.raises(TranscodeError, match="No such file or directory"):
        writer = H264PipeWriter(path, 64, 48, 30.0, crf=16)
        try:
            writer.write(frame)
        finally:
            writer.close()


@pytest.mark.media
def test_the_h264_writer_refuses_a_frame_of_another_size(tmp_path: Path) -> None:
    writer = H264PipeWriter(tmp_path / "variant.mp4", 64, 48, 30.0, crf=16)
    try:
        with pytest.raises(ValueError, match="does not fit"):
            writer.write(np.zeros((48, 32, 3), np.uint8))
    finally:
        writer.close()


# --- declaration ------------------------------------------------------------


def test_the_op_runs_in_the_transcode_lane() -> None:
    assert lane_for_step(_KIND) == TRANSCODE_LANE


def test_the_run_target_names_one_entry_or_counts_several(
    three_entry_dataset: Dataset,
) -> None:
    params = _params([_GRAYSCALE])
    one = three_entry_dataset.resolve_scope(Scope(entries=[("A", "one")]))
    three = three_entry_dataset.resolve_scope(Scope(groups=["A", "B"]))

    assert PreprocessOp().target(params, one) == "A/one"
    assert PreprocessOp().target(params, three) == "3 entries"


def test_the_identity_is_the_parameters_identity(
    three_entry_dataset: Dataset,
) -> None:
    params = _params([_crop(0, 0, 32, 24)], fps=12.5)
    scope = three_entry_dataset.resolve_scope(Scope(groups=["A"]))

    identity = PreprocessOp().plan_identity(three_entry_dataset, params, scope)

    assert identity == preprocess_identity(params)
    assert identity.tracks_variant == ""


@pytest.mark.media
def test_an_attempt_records_the_variant_row_and_a_finish_naming_the_camera_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(6, 10.0)])
    _ = enter_attempt_mode(monkeypatch, "array-12")

    run_id = _run(ds, [_GRAYSCALE], execution_id="exec-attempt")

    records = recorded_mutations(ds.base_dir, "array-12")
    assert [type(record) for record in records] == [Append, Finish]
    finish = records[1]
    assert isinstance(finish, Finish)
    assert (finish.run_id, finish.entries) == (run_id, (("", "s", ""),))
    events = [
        json.loads(line)
        for line in run_log_path(ds.base_dir, "exec-attempt").read_text().splitlines()
    ]
    (ended,) = [event for event in events if event["ev"] == "entry_end"]
    assert ended["rowed"] is True


# --- the entries a run owes --------------------------------------------------

ATTEMPT: Final = execution_id(94)
SPLIT: Final = f"{ATTEMPT}.s"
"""The batch of a split plan, which no attempt carries as its own name."""
COMMIT: Final = commit_execution_id(ATTEMPT)


def _variant_pair(ds: Dataset, run_id: str) -> tuple[str, str]:
    """The index and run in which a batch judges the entries of a variant."""
    return (index_from_root(ds.base_dir, media_variant_index_path(ds)), run_id)


@pytest.mark.media
def test_a_run_in_a_batch_of_one_states_its_entries_and_its_variant_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(6, 10.0)])
    _entry(ds, "t", [(6, 10.0)], base=50)
    in_a_batch(monkeypatch, ATTEMPT)

    run_id = _run(ds, [_GRAYSCALE], ("s", "t"), execution_id=ATTEMPT)

    found = read_expected_entries(ds.base_dir, ATTEMPT)
    assert found is not None
    assert found.tasks == {"": (("", "s"), ("", "t"))}
    pair = _variant_pair(ds, run_id)
    assert declared_pairs(ds.base_dir, ATTEMPT) == [[pair]]
    assert declared_entries(ds.base_dir, ATTEMPT) == {pair: None}
    assert declared_families(ds.base_dir, ATTEMPT) == {pair: "MediaVariantRow"}
    assert terminal_of(ds.base_dir, ATTEMPT)["commit"] == "finished"
    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    assert terminal_of(ds.base_dir, COMMIT)["expected"] == {
        "count": 2,
        "in": [{"index": pair[0], "run_id": pair[1]}],
    }


@pytest.mark.media
def test_an_attempt_of_a_split_batch_adopts_the_record_and_declares_its_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(6, 10.0)])
    _entry(ds, "t", [(6, 10.0)], base=50)
    _ = expect_entries(ds, [("", "s")], batch=SPLIT)
    held = expected_record_path(ds.base_dir, SPLIT).read_bytes()
    in_a_batch(monkeypatch, SPLIT)

    run_id = _run(ds, [_GRAYSCALE], ("s", "t"), execution_id=ATTEMPT)

    assert expected_record_path(ds.base_dir, SPLIT).read_bytes() == held
    assert read_expected_entries(ds.base_dir, ATTEMPT) is None
    assert declared_pairs(ds.base_dir, ATTEMPT) == [[_variant_pair(ds, run_id)]]
    assert rowed_entries(ds.base_dir, ATTEMPT) == {"s": True, "t": True}
    ran = commit(ds, [ATTEMPT], batch=SPLIT)
    assert (ran.outcome.status, ran.outcome.entries_dropped) == ("finished", ())


@pytest.mark.media
def test_a_run_killed_before_any_row_is_judged_by_its_declared_pair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(6, 10.0)])
    _ = expect_entries(ds, [("", "s")], batch=SPLIT)
    in_a_batch(monkeypatch, SPLIT)

    def killed(*_: object, **__: object) -> None:
        raise Killed

    monkeypatch.setattr(preprocess, "take_entry", killed)

    with pytest.raises(Killed):
        _ = _run(ds, [_GRAYSCALE], execution_id=ATTEMPT)

    end_as_killed(ds.base_dir, ATTEMPT)
    (pair,) = declared_pairs(ds.base_dir, ATTEMPT)[0]
    ran = commit(ds, [ATTEMPT], batch=SPLIT)
    assert ran.outcome.status == "finished"
    assert set(ran.outcome.entries_dropped) == {
        DroppedEntry(*pair, ("", "s"), "not_reached")
    }


@pytest.mark.media
def test_a_run_outside_a_batch_states_nothing(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(6, 10.0)])

    _ = _run(ds, [_GRAYSCALE], execution_id=ATTEMPT)

    assert read_expected_entries(ds.base_dir, ATTEMPT) is None
    assert declared_pairs(ds.base_dir, ATTEMPT) == []


# --- a claim another process took -------------------------------------------


def _work_dir(ds: Dataset, sequence: str = "s") -> Path:
    run_id = preprocess_identity(_params([_GRAYSCALE])).run_id
    return media_variant_work_root(ds, run_id) / sequence


class _TakingWriter:
    """Lets another process take the claim as the first frame is written, then waits."""

    def __init__(self, inner: VariantWriter, work_dir: Path) -> None:
        self._inner = inner
        self._work_dir = work_dir
        self.written = 0

    def write(self, frame: Image) -> None:
        if not self.written:
            _ = taken_by_another_process(self._work_dir, holder_on_disk(self._work_dir))
            time.sleep(0.4)
        self.written += 1
        self._inner.write(frame)

    def close(self) -> None:
        self._inner.close()

    @property
    def frames_written(self) -> int:
        return self._inner.frames_written

    @property
    def encoder_name(self) -> str:
        return self._inner.encoder_name


@pytest.mark.media
def test_an_entry_taken_before_its_file_is_published_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    _entry(ds, "t", [(12, 30.0)], base=50)
    work_dir = _work_dir(ds)
    taken: list[InflightMarker] = []

    def take(path: Path) -> None:
        if path.parent == work_dir:
            taken.append(taken_by_another_process(work_dir, holder_on_disk(work_dir)))

    monkeypatch.setattr(
        preprocess, "coded_frame_count", observed(preprocess.coded_frame_count, take)
    )

    run_id = _run(ds, [_GRAYSCALE], ("s", "t"), execution_id="taken")

    assert not media_variant_path(ds, run_id, "", "s", "").exists()
    assert ("", "s", "") not in media_variant_rows(ds, run_id)
    assert ("", "t", "") in media_variant_rows(ds, run_id)
    assert holder_on_disk(work_dir) == taken[0]
    assert _partial(ds, run_id, "s").exists(), "the partial is the taker's"
    assert ended_held(ds) == {"s": "taken"}
    assert _entries_written(ds, "taken") == 1


@pytest.mark.media
def test_an_entry_taken_after_its_file_is_published_records_no_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    work_dir = _work_dir(ds)

    def take(*_args: object, **_kwargs: object) -> None:
        _ = taken_by_another_process(work_dir, holder_on_disk(work_dir))

    monkeypatch.setattr(
        preprocess,
        "build_media_variant_row",
        observed(preprocess.build_media_variant_row, take),
    )

    run_id = _run(ds, [_GRAYSCALE], execution_id="late")

    assert ("", "s", "") not in media_variant_rows(ds, run_id)
    assert ended_held(ds) == {"s": "late"}
    assert _entries_written(ds, "late") == 0


@pytest.mark.media
def test_the_timer_stops_the_encode_of_an_entry_that_was_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast_claim_timer: None
) -> None:
    ds = make_dataset(tmp_path / "ds")
    _entry(ds, "s", [(12, 30.0)])
    writers: list[_TakingWriter] = []

    def wrap(inner: VariantWriter) -> VariantWriter:
        writer = _TakingWriter(inner, _work_dir(ds))
        writers.append(writer)
        return writer

    _ = _WriterSpy(monkeypatch, wrap=wrap)

    run_id = _run(ds, [_GRAYSCALE], execution_id="stopped")

    assert writers[0].written < 12, "the encode stopped as a cancel does"
    assert ("", "s", "") not in media_variant_rows(ds, run_id)
    assert ended_held(ds) == {"s": "stopped"}
    snapshot = reduce_run_log(run_log_path(ds.base_dir, "stopped"))
    assert snapshot is not None
    assert snapshot["status"] == "finished"


# --- an entry of several cameras ---------------------------------------------


def _state(path: Path) -> tuple[bytes, int, int]:
    """The bytes of *path*, its modification time and its inode."""
    stat = path.stat()
    return path.read_bytes(), stat.st_mtime_ns, stat.st_ino


class _FailingWriter:
    """Fails at its second frame when *fails* is set."""

    def __init__(self, inner: VariantWriter, *, fails: bool) -> None:
        self._inner = inner
        self._fails = fails

    def write(self, frame: Image) -> None:
        if self._fails and self._inner.frames_written:
            raise TranscodeError("the encoder failed")
        self._inner.write(frame)

    def close(self) -> None:
        self._inner.close()

    @property
    def frames_written(self) -> int:
        return self._inner.frames_written

    @property
    def encoder_name(self) -> str:
        return self._inner.encoder_name


@pytest.mark.media
def test_a_run_writes_a_file_and_a_row_for_each_camera(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds)

    run_id = _run(ds, [_GRAYSCALE], execution_id="both")

    root = media_variant_run_root(ds, run_id)
    assert _variant_files(ds) == [root / "s" / "left.mp4", root / "s" / "right.mp4"]
    assert _codes(root / "s" / "left.mp4") == list(range(6))
    assert _codes(root / "s" / "right.mp4") == list(range(100, 106))
    assert set(media_variant_rows(ds, run_id)) == {
        ("", "s", "left"),
        ("", "s", "right"),
    }
    snapshot = reduce_run_log(run_log_path(ds.base_dir, "both"))
    assert snapshot is not None
    assert snapshot["entries_written"] == 2
    assert (snapshot["progress_done"], snapshot["progress_total"]) == (2, 2)
    assert snapshot["cache_hit"] is False


@pytest.mark.media
def test_a_rerun_adds_a_missing_camera_and_leaves_the_first_as_it_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds)
    run_id = _run(ds, [_GRAYSCALE])
    keep_first_camera_of_variant(ds, run_id)
    before = _state(camera_variant_file(ds, run_id, "left"))
    row = media_variant_rows(ds, run_id)[("", "s", "left")]
    spy = _WriterSpy(monkeypatch)

    again = _run(ds, [_GRAYSCALE], execution_id="again")

    assert again == run_id
    assert len(spy.opened) == 1
    assert _codes(camera_variant_file(ds, run_id, "right")) == list(range(100, 106))
    assert _state(camera_variant_file(ds, run_id, "left")) == before
    rows = media_variant_rows(ds, run_id)
    assert rows[("", "s", "left")] == row
    assert set(rows) == {("", "s", "left"), ("", "s", "right")}
    snapshot = reduce_run_log(run_log_path(ds.base_dir, "again"))
    assert snapshot is not None
    assert snapshot["entries_written"] == 2
    assert snapshot["cache_hit"] is False


@pytest.mark.media
def test_a_rerun_of_a_whole_variant_is_a_cache_hit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds)
    _ = _run(ds, [_GRAYSCALE])
    spy = _WriterSpy(monkeypatch)

    _ = _run(ds, [_GRAYSCALE], execution_id="again")

    assert spy.opened == []
    snapshot = reduce_run_log(run_log_path(ds.base_dir, "again"))
    assert snapshot is not None
    assert snapshot["cache_hit"] is True
    assert snapshot["entries_written"] == 2


@pytest.mark.media
def test_a_camera_that_the_recipe_does_not_fit_fails_alone(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds, right_width=32)

    run_id = _run(ds, [_crop(16, 8, 48, 32)], execution_id="unfit")

    assert _variant_files(ds) == [camera_variant_file(ds, run_id, "left")]
    (line,) = entry_error_lines(ds, "unfit")
    assert json.loads(line)["key"] == "s/right"
    snapshot = reduce_run_log(run_log_path(ds.base_dir, "unfit"))
    assert snapshot is not None
    assert (snapshot["entries_written"], snapshot["entries_failed"]) == (1, 1)
    assert (snapshot["progress_done"], snapshot["progress_total"]) == (2, 2)


@pytest.mark.media
@pytest.mark.parametrize("failing", ["left", "right"])
def test_a_camera_whose_encode_fails_leaves_the_other_published(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds)
    order = iter(("left", "right"))
    _ = _WriterSpy(
        monkeypatch,
        wrap=lambda inner: _FailingWriter(inner, fails=next(order) == failing),
    )
    (published,) = {"left", "right"} - {failing}

    run_id = _run(ds, [_GRAYSCALE], execution_id="failing")

    assert _variant_files(ds) == [camera_variant_file(ds, run_id, published)]
    assert set(media_variant_rows(ds, run_id)) == {("", "s", published)}
    (line,) = entry_error_lines(ds, "failing")
    assert json.loads(line)["key"] == f"s/{failing}"


@pytest.mark.media
def test_an_overwrite_that_fails_in_one_camera_keeps_its_earlier_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds)
    run_id = _run(ds, [_GRAYSCALE])
    before = {
        camera: _state(camera_variant_file(ds, run_id, camera))
        for camera in ("left", "right")
    }
    row = media_variant_rows(ds, run_id)[("", "s", "right")]
    order = iter((False, True))
    _ = _WriterSpy(
        monkeypatch, wrap=lambda inner: _FailingWriter(inner, fails=next(order))
    )

    _ = _run(ds, [_GRAYSCALE], overwrite=True, execution_id="again")

    (line,) = entry_error_lines(ds, "again")
    assert json.loads(line)["key"] == "s/right"
    assert _state(camera_variant_file(ds, run_id, "right")) == before["right"]
    assert media_variant_rows(ds, run_id)[("", "s", "right")] == row
    left = _state(camera_variant_file(ds, run_id, "left"))
    assert left[1:] != before["left"][1:], "left was encoded again"


@pytest.mark.media
@pytest.mark.parametrize("failing", ["", "left", "right"])
def test_the_progress_of_a_run_moves_after_each_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: str
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds)
    done_at_open: list[int] = []
    counts = [0]
    real = JobContext.heartbeat

    def heartbeat(ctx: JobContext, done: int | None = None) -> None:
        if done is not None:
            counts.append(done)
        real(ctx, done)

    monkeypatch.setattr(JobContext, "heartbeat", heartbeat)
    order = iter(("left", "right"))

    def wrap(inner: VariantWriter) -> VariantWriter:
        done_at_open.append(counts[-1])
        return _FailingWriter(inner, fails=next(order) == failing)

    _ = _WriterSpy(monkeypatch, wrap=wrap)

    _ = _run(ds, [_GRAYSCALE], execution_id="progress")

    assert done_at_open == [0, 1], "the count when each camera's encode opened"
    assert counts[-1] == 2


@pytest.mark.media
def test_two_cameras_keep_their_partials_under_two_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds)
    _ = _WriterSpy(monkeypatch, wrap=_DroppingWriter)

    with pytest.raises(AllEntriesFailed):
        _ = _run(ds, [_GRAYSCALE], execution_id="short")

    work_dir = _work_dir(ds)
    assert _variant_files(ds) == [
        work_dir / "s.left.partial.mp4",
        work_dir / "s.right.partial.mp4",
    ]
    assert len(entry_error_lines(ds, "short")) == 2


@pytest.mark.media
def test_a_cancel_in_the_second_camera_keeps_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds)
    token = CancelToken()
    opened: list[VariantWriter] = []

    def wrap(inner: VariantWriter) -> VariantWriter:
        opened.append(inner)
        return inner if len(opened) == 1 else _KilledWriter(inner, token)

    _ = _WriterSpy(monkeypatch, wrap=wrap)

    with pytest.raises(Cancelled):
        _ = run_op(
            ds,
            _KIND,
            {"steps": [_GRAYSCALE]},
            scope=Scope(entries=[("", "s")]),
            cancel_token=token,
            execution_id="cancelled",
        )

    run_id = preprocess_identity(_params([_GRAYSCALE])).run_id
    left = camera_variant_file(ds, run_id, "left")
    assert _variant_files(ds) == [left]
    assert set(media_variant_rows(ds, run_id)) == {("", "s", "left")}
    assert entry_error_lines(ds, "cancelled") == []
    before = _state(left)
    monkeypatch.undo()

    assert _run(ds, [_GRAYSCALE]) == run_id

    assert _state(left) == before
    assert camera_variant_file(ds, run_id, "right").is_file()


@pytest.mark.media
def test_an_entry_taken_in_its_second_camera_keeps_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds)
    work_dir = _work_dir(ds)

    def take(path: Path) -> None:
        if path.name == "s.right.partial.mp4":
            _ = taken_by_another_process(work_dir, holder_on_disk(work_dir))

    monkeypatch.setattr(
        preprocess, "coded_frame_count", observed(preprocess.coded_frame_count, take)
    )

    run_id = _run(ds, [_GRAYSCALE], execution_id="taken")

    assert _codes(camera_variant_file(ds, run_id, "left")) == list(range(6))
    assert not camera_variant_file(ds, run_id, "right").exists()
    assert set(media_variant_rows(ds, run_id)) == {("", "s", "left")}
    assert ended_held(ds) == {"s": "taken"}
    assert _entries_written(ds, "taken") == 1
    assert (work_dir / "s.right.partial.mp4").exists(), "the partial is the taker's"


@pytest.mark.media
def test_a_batch_of_a_two_camera_entry_judges_and_drops_neither(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds)
    in_a_batch(monkeypatch, ATTEMPT)

    run_id = _run(ds, [_GRAYSCALE], execution_id=ATTEMPT)

    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    assert set(media_variant_rows(ds, run_id)) == {
        ("", "s", "left"),
        ("", "s", "right"),
    }


@pytest.mark.media
def test_a_batch_killed_in_the_second_camera_owes_that_camera(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds)
    _ = expect_entries(ds, [("", "s")], batch=SPLIT)
    in_a_batch(monkeypatch, SPLIT)
    real = preprocess.open_variant_writer
    opened: list[Path] = []

    def killed_at_the_second(
        params: PreprocessParams, path: Path, width: int, height: int, fps: float
    ) -> VariantWriter:
        opened.append(path)
        if len(opened) == 2:
            raise Killed
        return real(params, path, width, height, fps)

    monkeypatch.setattr(preprocess, "open_variant_writer", killed_at_the_second)

    with pytest.raises(Killed):
        _ = _run(ds, [_GRAYSCALE], execution_id=ATTEMPT)

    end_as_killed(ds.base_dir, ATTEMPT)
    (pair,) = declared_pairs(ds.base_dir, ATTEMPT)[0]
    ran = commit(ds, [ATTEMPT], batch=SPLIT)
    assert ran.outcome.status == "finished"
    assert set(ran.outcome.entries_dropped) == {
        DroppedEntry(*pair, ("", "s", "right"), "interrupted")
    }
    assert set(media_variant_rows(ds, pair[1])) == {("", "s", "left")}


@pytest.mark.media
def test_a_batch_accounts_for_a_failed_camera_by_its_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_two_camera_entry(ds, right_width=32)
    in_a_batch(monkeypatch, ATTEMPT)

    run_id = _run(ds, [_crop(16, 8, 48, 32)], execution_id=ATTEMPT)

    state = batch_commit_state(ds.base_dir, ATTEMPT)
    assert (state.status, state.entries_dropped) == ("committed", ())
    assert set(media_variant_rows(ds, run_id)) == {("", "s", "left")}
