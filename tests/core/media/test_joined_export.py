"""Joining an entry's clips into the one video an external tool opens.

Two properties carry the design and are asserted hardest here: the join holds
every frame of every clip in ``video_order`` -- so joined frame *i* is global
frame *i* -- and it is addressed by the clip set it holds, so adding, removing
or reordering a clip addresses a different file rather than silently reusing
the old one.

The op exists because handing a tool several files was wrong in both
directions. SLEAP, Lightning Pose and Ultralytics were truncated to clip 0 and
tracked none of the rest of a recording; TREx took the whole list and its
``FFmpegVideoCapture`` under-counts every file it opens, so it lost the tail of
each clip and the published table's ``frame`` column stopped addressing the
video -- measured as a staircase stepping two frames at every boundary.
"""

from __future__ import annotations

import dataclasses
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from mosaic_media import (
    MediaFacts,
    probe_media,
)
from mosaic_media.transcode import TranscodeError

from mosaic.core.dataset import Dataset
from mosaic.core.media.facts_columns import (
    store_facts,
)
from mosaic.core.media.video_io import FFmpegVideoWriter, open_frame_reader
from mosaic.core.pipeline import encoder_requirement, joined_export
from mosaic.core.pipeline._utils import hash_params
from mosaic.core.pipeline.entry_claim import (
    EXPORT_CLAIMS_DIRECTORY,
    ClaimLost,
    EntryHold,
)
from mosaic.core.pipeline.markers import InflightMarker
from mosaic.core.pipeline.joined_export import (
    CURRENT_JOINED_PARAMS,
    JoinedExportMissingError,
    JoinedExportOp,
    JoinedExportParams,
    current_joined_recipes,
    join_codec,
    join_needs_reencode,
    joined_export_path,
    joined_recipe_hash,
    joined_run_id,
    joined_source_uid,
    joins_of,
    parse_joined_name,
    write_joined_export,
)
from mosaic.core.pipeline.media_index import (
    frame_from_rows,
    read_media_index,
    write_media_index_rows,
)
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.stream_copy import coded_frame_count
from mosaic.core.scope import Scope
from mosaic.tracking.common.scope import build_work_items
from mosaic.tracking.common.tool_input import resolve_tool_inputs
from tests.helpers import (
    assert_judged_by_nothing,
    execution_id,
    in_a_batch,
    CHILD_TIMEOUT_SECONDS,
    EVEN_STORE_TIMING,
    GatedSeam,
    hold_first_call,
    add_media_sequence,
    add_transcode_derivative,
    clip_facts,
    encoders_listed,
    export_claim,
    held_by_this_process,
    holder_on_disk,
    latest_snapshot,
    make_dataset,
    PhaseLines,
    observed,
    renewed_while_silent,
    run_overlapping,
    taken_by_another_process,
)

pytestmark = pytest.mark.media

CLIP_FRAMES = 6

ATTEMPT = execution_id(61)


@pytest.fixture
def hold(tmp_path_factory: pytest.TempPathFactory) -> EntryHold:
    """The claim of this process on a clip set, which no one takes."""
    return held_by_this_process(tmp_path_factory.mktemp("claims") / "clip-set")


@pytest.fixture
def ds(tmp_path: Path, requires_ffmpeg: None) -> Dataset:
    """A dataset holding one two-clip sequence of real, differing videos."""
    dataset = make_dataset(tmp_path, roots=["media_raw", "media", "tracks"])
    add_media_sequence(dataset, "sess", videos=("a.mp4", "b.mp4"), frames=CLIP_FRAMES)
    return dataset


def _join(ds: Dataset, *, overwrite: bool = False) -> Path:
    _ = run_op(
        ds,
        "export-joined",
        {},
        scope=Scope(entries=[("", "sess")]),
        overwrite=overwrite,
    )
    resolved = ds.resolve_media("", "sess")
    return joined_export_path(
        ds,
        joined_source_uid(list(resolved.facts)),
        joined_recipe_hash(JoinedExportParams()),
    )


def test_the_join_holds_every_frame_of_every_clip(ds: Dataset) -> None:
    """The property the whole op exists for: joined frame i is global frame i."""
    assert not join_needs_reencode(ds.resolve_media("", "sess").facts)
    joined = _join(ds)
    assert joined.is_file()

    reader = open_frame_reader(joined, target="raw")
    try:
        frames = [frame for _, frame in reader]
    finally:
        reader.close()

    assert len(frames) == 2 * CLIP_FRAMES
    # add_media_sequence shades each clip by its filename, so the two halves are
    # distinguishable -- which is what makes this an ordering assertion and not
    # merely a count.
    means = [float(np.mean(f)) for f in frames]
    first, second = means[0], means[CLIP_FRAMES]
    assert abs(first - second) > 1.0, "the clips must be distinguishable"
    assert all(m == pytest.approx(first, abs=0.5) for m in means[:CLIP_FRAMES])
    assert all(m == pytest.approx(second, abs=0.5) for m in means[CLIP_FRAMES:])


def test_the_name_carries_the_clip_set(ds: Dataset) -> None:
    """Reordering the clips addresses a different file, never reuses this one."""
    joined = _join(ds)
    resolved = ds.resolve_media("", "sess")
    forwards = joined_source_uid(list(resolved.facts))
    backwards = joined_source_uid(list(reversed(list(resolved.facts))))

    assert forwards != backwards
    assert joined.name.startswith(forwards)
    other = joined_export_path(ds, backwards, joined_recipe_hash(JoinedExportParams()))
    assert not other.exists()


def test_a_second_run_reuses_the_file(ds: Dataset) -> None:
    joined = _join(ds)
    stamp = joined.stat().st_mtime_ns
    assert _join(ds) == joined
    assert joined.stat().st_mtime_ns == stamp, "reused, not rewritten"


def test_overwrite_rewrites_it(ds: Dataset) -> None:
    """How a file left by a build no longer trusted is replaced."""
    joined = _join(ds)
    joined.write_bytes(b"not a video")
    _ = _join(ds, overwrite=True)
    assert joined.stat().st_size > len(b"not a video")


def test_a_sequence_of_a_continuous_group_joins_its_own_clips(
    tmp_path: Path, requires_ffmpeg: None
) -> None:
    """Each sequence of a continuous group joins its clips alone."""
    dataset = make_dataset(tmp_path, roots=["media_raw", "media", "tracks"])
    for sequence in ("s1", "s2"):
        add_media_sequence(
            dataset,
            sequence,
            videos=(f"{sequence}a.mp4", f"{sequence}b.mp4"),
            frames=CLIP_FRAMES,
            group="rec",
        )
    dataset.set_continuous_groups(["rec"])

    _ = run_op(dataset, "export-joined", {}, scope=Scope(entries=[("rec", "s2")]))

    resolved = dataset.resolve_media("rec", "s2")
    assert [path.name for path in resolved.paths] == ["s2a.mp4", "s2b.mp4"]
    joined = joined_export_path(
        dataset,
        joined_source_uid(list(resolved.facts)),
        joined_recipe_hash(JoinedExportParams()),
    )
    assert int(probe_media(joined).frame_count) == 2 * CLIP_FRAMES
    assert sorted(path.name for path in joined.parent.glob("*.mp4")) == [joined.name]


def test_a_single_clip_entry_is_a_no_op(tmp_path: Path, requires_ffmpeg: None) -> None:
    """A correct answer to "join it", not a failure.

    A pipeline running this over every entry of a dataset must not fail on the
    single-clip ones, which are the overwhelming majority.
    """
    dataset = make_dataset(tmp_path, roots=["media_raw", "media", "tracks"])
    add_media_sequence(dataset, "one", videos=("a.mp4",), frames=CLIP_FRAMES)

    _ = run_op(dataset, "export-joined", {}, scope=Scope(entries=[("", "one")]))

    root = dataset.get_root("media") / "joined"
    assert not root.exists() or not list(root.glob("*.mp4"))


def test_clips_that_disagree_on_geometry_are_refused_outright(
    ds: Dataset, tmp_path: Path, hold: EntryHold
) -> None:
    """The one mismatch no flag unlocks, because normalising it would lie.

    Making the clips agree would mean rescaling or rotating one, and every
    coordinate a tracker reported for those frames would then be in a different
    space from the rest of the session.
    """
    resolved = ds.resolve_media("", "sess")
    paths = list(resolved.paths)
    facts = list(resolved.facts)
    wider = dataclasses.replace(facts[1], width=facts[1].width * 2)

    with pytest.raises(TranscodeError, match="frame geometry"):
        _ = write_joined_export(paths, [facts[0], wider], tmp_path / "j.mp4", hold=hold)

    with pytest.raises(TranscodeError, match="frame geometry"):
        _ = write_joined_export(
            paths, [facts[0], wider], tmp_path / "j.mp4", reencode=True, hold=hold
        )


def _as_av1(source: Path, dest: Path) -> "MediaFacts":
    """The same frames as an AV1 derivative, so a clip set is genuinely mixed.

    This direction and not the other, because it is the one that occurs: the
    clips are H.264 originals as a camera wrote them, and `transcode` gives one
    defective sibling an AV1 analysis derivative. That is the ESI corpus, and it
    is also what made a join need re-encoding at all.

    Encoded in this process by mosaic-media's writer, not by the system
    ``ffmpeg``: an SVT-AV1 older than 3.0, as a distribution's ffmpeg may link,
    refuses a frame under 64 pixels on a side, and these clips are 64x48.
    """
    with (
        open_frame_reader(source, target="raw") as reader,
        FFmpegVideoWriter(
            dest, width=reader.width, height=reader.height, fps=reader.fps, av1_crf=30
        ) as writer,
    ):
        for _, frame in reader:
            writer.write(frame)
    return probe_media(dest)


def test_a_mixed_clip_set_is_refused_by_default_naming_both_remedies(
    ds: Dataset, tmp_path: Path, hold: EntryHold
) -> None:
    """A copy cannot reconcile two streams, and re-encoding is opted into.

    This is the ESI corpus: `transcode` gives a defective clip an analysis
    derivative and leaves its clean siblings alone, so the entry resolves to a
    mix no routing change can make uniform.
    """
    resolved = ds.resolve_media("", "sess")
    paths = list(resolved.paths)
    facts = list(resolved.facts)
    other = tmp_path / "b_av1.mp4"
    mixed_facts = [facts[0], _as_av1(paths[1], other)]
    mixed_paths = [paths[0], other]
    assert not join_needs_reencode(facts)
    assert join_needs_reencode(mixed_facts)

    with pytest.raises(TranscodeError) as excinfo:
        _ = write_joined_export(mixed_paths, mixed_facts, tmp_path / "j.mp4", hold=hold)
    assert "transcode" in str(excinfo.value)
    assert "reencode=true" in str(excinfo.value)


def _route_to_an_av1_derivative(ds: Dataset, name: str) -> None:
    """Make clip *name* of ``sess`` resolve to an AV1 analysis derivative.

    What ``transcode`` leaves for a defective clip, written through the op's own
    writers: a derivative row recording that file's facts, and the original linked
    to it. The original is marked as requiring an analysis transcode by hand,
    standing for the prober's verdict on a defective clip.
    """
    _ = add_transcode_derivative(
        ds, "sess", target="analysis", clip=name, encode=_as_av1
    )
    raw_index = ds.get_root("media_raw") / "index.csv"
    originals: list[dict[str, object]] = [
        dict(row) for row in read_media_index(raw_index)
    ]
    for row in originals:
        if row["name"] == name:
            row["analysis_transcode"] = "required"
    write_media_index_rows(raw_index, frame_from_rows(originals))


def test_an_entry_routed_to_a_derivative_in_another_profile_needs_reencoding(
    ds: Dataset,
) -> None:
    """The predicate answers for the clips routing resolves, which the op joins.

    Here those are one H.264 original and one AV1 derivative.
    """
    _route_to_an_av1_derivative(ds, "b.mp4")
    scope = Scope(entries=[("", "sess")])

    assert join_needs_reencode(ds.resolve_media("", "sess").facts)
    with pytest.raises(TranscodeError, match="do not share the stream profile"):
        _ = run_op(ds, "export-joined", {}, scope=scope)
    _ = run_op(ds, "export-joined", {"reencode": True}, scope=scope)

    resolved = ds.resolve_media("", "sess")
    joined = joined_export_path(
        ds,
        joined_source_uid(list(resolved.facts)),
        joined_recipe_hash(JoinedExportParams(reencode=True)),
    )
    assert int(probe_media(joined).frame_count) == 2 * CLIP_FRAMES


def test_reencode_normalises_the_odd_clip_and_joins_every_frame(
    ds: Dataset, tmp_path: Path, hold: EntryHold
) -> None:
    """The opt-in path, and it must still hold every frame in order."""
    resolved = ds.resolve_media("", "sess")
    paths = list(resolved.paths)
    facts = list(resolved.facts)
    other = tmp_path / "b_av1.mp4"
    mixed_facts = [facts[0], _as_av1(paths[1], other)]
    dest = tmp_path / "j.mp4"

    written = write_joined_export(
        [paths[0], other], mixed_facts, dest, reencode=True, hold=hold
    )

    assert written == 2 * CLIP_FRAMES
    assert int(probe_media(dest).frame_count) == 2 * CLIP_FRAMES
    assert not list(tmp_path.glob("*.normalised*")), "the temp clip is swept"


def test_the_majority_profile_is_normalised_to_not_from(tmp_path: Path) -> None:
    """One derivative among sixteen originals must cost one re-encode, not sixteen."""
    from mosaic.core.pipeline.joined_export import _outliers

    av1 = dataclasses.replace(clip_facts(), codec_name="av1", pixel_format="yuv420p")
    h264 = dataclasses.replace(clip_facts(), codec_name="h264", pixel_format="yuv420p")
    majority, odd = _outliers([h264] * 16 + [av1])

    assert majority == ("h264", "yuv420p")
    assert odd == [16], "the single AV1 clip is the one re-encoded"


_H264 = ("h264", "yuv420p")
_AV1 = ("av1", "yuv420p")


def _clips_in(profiles: list[tuple[str, str]]) -> list[MediaFacts]:
    """Clips in the given ``(codec, pixel format)`` profiles, built and not encoded."""
    return [
        dataclasses.replace(
            store_facts(
                width=64,
                height=48,
                fps=30.0,
                frame_count=300,
                codec=codec,
                duration=10.0,
                video_uuid="",
                identity_scheme="",
                **EVEN_STORE_TIMING,
            ),
            pixel_format=pixel_format,
        )
        for codec, pixel_format in profiles
    ]


@pytest.mark.parametrize(
    ("profiles", "expected"),
    [
        pytest.param([], False, id="no-clips"),
        pytest.param([_H264], False, id="one-clip"),
        pytest.param([_H264] * 3, False, id="uniform"),
        pytest.param([_H264, _AV1, _H264], True, id="codec-differs"),
        pytest.param(
            [_H264, _H264, ("h264", "yuv422p")], True, id="pixel-format-differs"
        ),
    ],
)
def test_a_join_needs_reencoding_exactly_when_the_stream_profiles_differ(
    profiles: list[tuple[str, str]], expected: bool
) -> None:
    """The predicate a caller consults before queueing the op, without media."""
    assert join_needs_reencode(_clips_in(profiles)) is expected


@pytest.mark.parametrize(
    ("profiles", "expected"),
    [
        pytest.param([_AV1], "av1", id="one-clip"),
        pytest.param([_H264] * 16 + [_AV1], "h264", id="one-odd-clip"),
        pytest.param([_AV1, _H264], "av1", id="a-tie-goes-to-the-earliest"),
        pytest.param(
            [_H264, ("h264", "yuv422p"), ("h264", "yuv444p"), _AV1, _AV1],
            "av1",
            id="the-profile-and-not-the-codec-most-clips-share",
        ),
    ],
)
def test_a_join_keeps_the_codec_of_the_profile_most_clips_share(
    profiles: list[tuple[str, str]], expected: str
) -> None:
    """A planner names the codec of a join before it is built.

    The clips outside the majority profile are re-made in it. For example, three
    H.264 clips in three pixel formats join as the AV1 of the two that agree.
    """
    assert join_codec(_clips_in(profiles)) == expected


@pytest.mark.parametrize("params", CURRENT_JOINED_PARAMS)
def test_a_join_run_is_named_by_its_recipe_alone(
    ds: Dataset, params: JoinedExportParams
) -> None:
    """A planner names a join's run from its params, as the op names it."""
    scope = ds.resolve_scope(Scope(entries=[("", "sess")]))

    assert joined_run_id(params) == f"export-joined-{joined_recipe_hash(params)}"
    assert JoinedExportOp().plan_identity(ds, params, scope).run_id == joined_run_id(
        params
    )


def test_a_codec_mosaic_declares_no_encoder_for_is_refused_by_name(
    ds: Dataset, tmp_path: Path, hold: EntryHold
) -> None:
    resolved = ds.resolve_media("", "sess")
    paths = list(resolved.paths)
    facts = list(resolved.facts)
    exotic = dataclasses.replace(facts[0], codec_name="theora")
    # Two clips claiming theora outvote the real one, so theora is the target.
    with pytest.raises(TranscodeError, match="no encoder"):
        _ = write_joined_export(
            [paths[0], paths[1], paths[0]],
            [exotic, exotic, facts[1]],
            tmp_path / "j.mp4",
            reencode=True,
            hold=hold,
        )


@pytest.mark.parametrize(
    ("majority", "odd", "encoder"),
    [
        pytest.param("h264", "av1", "libx264", id="h264"),
        pytest.param("av1", "h264", "libsvtav1", id="av1"),
        pytest.param("hevc", "h264", "libx265", id="hevc"),
    ],
)
def test_a_reencode_is_refused_by_name_when_ffmpeg_lacks_the_encoder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    majority: str,
    odd: str,
    encoder: str,
    hold: EntryHold,
) -> None:
    """Nothing is encoded, probed or written when the target's encoder is absent."""
    profiles = [(majority, "yuv420p")] * 5 + [(odd, "yuv420p")] * 4
    facts = _clips_in(profiles)
    paths = [tmp_path / "clips" / f"c{i}.mp4" for i in range(len(facts))]
    dest = tmp_path / "joins" / "j.mp4"
    ran: list[str] = []

    def forbidden(*args: object, **kwargs: object) -> None:
        ran.append(repr(args))
        raise AssertionError("the refusal comes before any ffmpeg or ffprobe run")

    monkeypatch.setattr(encoder_requirement, "encoder_available", encoders_listed())
    monkeypatch.setattr(joined_export, "run_to_completion", forbidden)
    monkeypatch.setattr(joined_export, "stream_timescale", forbidden)

    with pytest.raises(TranscodeError) as refused:
        _ = write_joined_export(paths, facts, dest, reencode=True, hold=hold)

    message = str(refused.value)
    assert ran == []
    assert f"built without {encoder}" in message
    assert f"re-encoded to {majority}" in message
    assert "c5.mp4, c6.mp4, c7.mp4 ..." in message
    assert "c8.mp4" not in message.replace("c5.mp4, c6.mp4, c7.mp4 ...", "")
    assert ("LGPL" in message) is (encoder != "libsvtav1")
    assert not dest.parent.exists() or not list(dest.parent.iterdir())


def test_a_uniform_join_does_not_need_the_encoder(
    ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hold: EntryHold
) -> None:
    """With nothing to re-encode, an encoder absent from ffmpeg changes nothing."""
    resolved = ds.resolve_media("", "sess")
    monkeypatch.setattr(encoder_requirement, "encoder_available", encoders_listed())

    written = write_joined_export(
        list(resolved.paths),
        list(resolved.facts),
        tmp_path / "j.mp4",
        reencode=True,
        hold=hold,
    )

    assert written == 2 * CLIP_FRAMES


def _files_beside(dest: Path) -> list[str]:
    return sorted(path.name for path in dest.parent.iterdir())


def test_a_clip_with_no_frame_rate_leaves_no_listing_beside_the_destination(
    ds: Dataset, tmp_path: Path, hold: EntryHold
) -> None:
    """The listing is written before the rate is read, and is swept either way."""
    resolved = ds.resolve_media("", "sess")
    paths = list(resolved.paths)
    facts = [dataclasses.replace(clip, fps=0.0) for clip in resolved.facts]
    dest = tmp_path / "joins" / "j.mp4"

    with pytest.raises(TranscodeError, match="no frame rate"):
        _ = write_joined_export(paths, facts, dest, hold=hold)

    assert _files_beside(dest) == []


def test_a_failed_normalisation_sweeps_the_clips_already_normalised(
    ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hold: EntryHold
) -> None:
    """The second odd clip fails after the first one, and itself, were written."""
    resolved = ds.resolve_media("", "sess")
    path = resolved.paths[0]
    clip = resolved.facts[0]
    odd = dataclasses.replace(clip, codec_name="av1")
    paths = [path, path, path, path]
    facts = [clip, clip, odd, odd]
    dest = tmp_path / "joins" / "j.mp4"
    monkeypatch.setattr(
        encoder_requirement, "encoder_available", encoders_listed("libx264")
    )
    normalised: list[Path] = []

    def normalise_first_only(
        source: Path,
        clip: MediaFacts,
        profile: tuple[str, str],
        target: Path,
        *,
        timescale: int,
    ) -> None:
        _ = shutil.copyfile(source, target)
        if normalised:
            message = f"{source.name} could not be re-encoded"
            raise TranscodeError(message)
        normalised.append(target)

    monkeypatch.setattr(joined_export, "_normalise_clip", normalise_first_only)

    with pytest.raises(TranscodeError, match="could not be re-encoded"):
        _ = write_joined_export(paths, facts, dest, reencode=True, hold=hold)

    assert len(normalised) == 1, "the first odd clip was written before the failure"
    assert _files_beside(dest) == []


def test_a_join_that_does_not_line_up_is_refused_and_not_published(
    ds: Dataset, tmp_path: Path, hold: EntryHold
) -> None:
    """The check that is the whole value of the op, because TREx does not do it.

    ffmpeg's concat demuxer is frame-exact for matching streams and silently is
    not for mismatched ones, so the result is counted rather than trusted. Here
    the clips' recorded counts are made to disagree with what the files hold,
    which is the same inequality a bad concatenation produces.
    """
    resolved = ds.resolve_media("", "sess")
    paths = list(resolved.paths)
    facts = [
        dataclasses.replace(clip, frame_count=clip.frame_count + 5)
        for clip in resolved.facts
    ]
    dest = tmp_path / "j.mp4"

    with pytest.raises(TranscodeError, match="would not line up"):
        _ = write_joined_export(paths, facts, dest, hold=hold)

    assert not dest.exists(), "a short join must not reach the recipe address"
    assert not list(tmp_path.glob("*.partial*")), "nor leave its partial behind"
    assert not list(tmp_path.glob("*.concat.txt")), "nor its listing"


def _item(ds: Dataset):
    (item,) = build_work_items(ds, ds.resolve_media_scope(None), kind="trex").items
    return item


def test_a_tracker_is_handed_the_join_and_not_the_clips(ds: Dataset) -> None:
    joined = _join(ds)
    assert resolve_tool_inputs(ds, _item(ds), kind="trex") == (joined,)


def test_a_tracker_is_refused_when_the_join_is_missing(ds: Dataset) -> None:
    """Refused, not silently truncated and not silently joined by the tool."""
    with pytest.raises(JoinedExportMissingError, match="export-joined"):
        _ = resolve_tool_inputs(ds, _item(ds), kind="trex")


# --- a consumer asks for the clips, not for one recipe ---------------------
#
# The first version re-derived the filename from DEFAULT parameters, so a join
# built with any non-default setting was invisible: `export-joined` with
# reencode=true wrote one file and the tracker looked for another, then reported
# the join missing on a session that had just been joined successfully. It cost
# a canary run on a 30-clip session to find.


def test_a_join_built_with_non_default_params_is_still_found(ds: Dataset) -> None:
    """The regression. Any complete join of these clips answers the question."""
    _ = run_op(
        ds,
        "export-joined",
        {"reencode": True},
        scope=Scope(entries=[("", "sess")]),
    )
    resolved = ds.resolve_media("", "sess")
    uid = joined_source_uid(list(resolved.facts))
    built = (
        ds.get_root("media")
        / "joined"
        / f"{uid}.{joined_recipe_hash(JoinedExportParams(reencode=True))}.joined.mp4"
    )
    assert built.is_file(), "the op wrote the reencode-recipe file"
    assert not joined_export_path(
        ds, uid, joined_recipe_hash(JoinedExportParams())
    ).exists(), "and deliberately not the default-recipe one"

    assert resolve_tool_inputs(ds, _item(ds), kind="trex") == (built,)


def _address(ds: Dataset, joined: Path, recipe: str) -> Path:
    """Where the join of *joined*'s clips lives under *recipe*."""
    parsed = parse_joined_name(joined.name)
    assert parsed is not None
    return joined_export_path(ds, parsed[0], recipe)


def _earlier_recipe(params: JoinedExportParams) -> str:
    """The recipe version 0.1 of the op named its output after."""
    return hash_params({"op_version": "0.1", "params": params.identity_dump()})


def test_two_current_joins_of_one_clip_set_are_refused_not_chosen_between(
    ds: Dataset,
) -> None:
    """Different inputs, so picking by sort order would be picking by accident.

    The same refusal `select_variant_rows` makes for two recipes of one entry,
    and for the same reason: what a run read must not depend on which filename
    happens to sort first. The op refuses to write the second one, so the state
    is placed by hand, as a race between two runs would leave it.
    """
    joined = _join(ds)
    other = _address(ds, joined, joined_recipe_hash(JoinedExportParams(reencode=True)))
    _ = shutil.copyfile(joined, other)

    with pytest.raises(JoinedExportMissingError, match="different recipes"):
        _ = resolve_tool_inputs(ds, _item(ds), kind="trex")


# --- a join an earlier version made is not an answer ----------------------
#
# The bump from 0.1 to 0.2 moved every join's address, and the consumer looked
# joins up by clip set alone. A session joined before the upgrade therefore
# still handed TREx the 0.1 file, whose timeline it could not seek, and a
# session joined again held two files and was refused until someone deleted one
# by hand.


def test_a_join_an_earlier_version_made_is_not_handed_to_a_tracker(
    ds: Dataset,
) -> None:
    """Refused as unjoined, naming the old file and how to build the current one."""
    joined = _join(ds)
    stale = _address(ds, joined, _earlier_recipe(JoinedExportParams()))
    _ = joined.rename(stale)

    with pytest.raises(JoinedExportMissingError, match="earlier") as excinfo:
        _ = resolve_tool_inputs(ds, _item(ds), kind="trex")
    assert stale.name in str(excinfo.value)
    assert "export-joined" in str(excinfo.value)
    assert "prune-joined" in str(excinfo.value)


def test_joining_again_after_a_version_bump_unblocks_tracking(ds: Dataset) -> None:
    """The current join is read, and the old one is left in place and named."""
    joined = _join(ds)
    stale = _address(ds, joined, _earlier_recipe(JoinedExportParams(reencode=True)))
    _ = joined.rename(stale)

    phases = PhaseLines()
    _ = run_op(
        ds,
        "export-joined",
        {},
        scope=Scope(entries=[("", "sess")]),
        progress_callback=phases,
    )

    assert resolve_tool_inputs(ds, _item(ds), kind="trex") == (joined,)
    assert stale.is_file(), "the op reports a superseded join and never deletes it"
    assert any("prune-joined" in line for line in phases.lines)


def test_the_op_refuses_a_second_current_join_before_writing(ds: Dataset) -> None:
    """Writing it would cost the copy and leave the entry untrackable."""
    joined = _join(ds)
    other = _address(ds, joined, joined_recipe_hash(JoinedExportParams(reencode=True)))

    with pytest.raises(TranscodeError, match="another current recipe"):
        _ = run_op(
            ds,
            "export-joined",
            {"reencode": True},
            scope=Scope(entries=[("", "sess")]),
        )

    assert not other.exists()
    assert sorted(p.name for p in joined.parent.iterdir()) == [joined.name]


def test_every_parameter_is_covered_by_the_current_recipes() -> None:
    """A field missing from CURRENT_JOINED_PARAMS makes its joins superseded.

    The tuple is spelled out, so a new field has to be added there by hand. This
    fails until it is.
    """
    assert set(JoinedExportParams.model_fields) == {"reencode"}, (
        "JoinedExportParams gained a field: add its values to CURRENT_JOINED_PARAMS"
    )
    assert {params.reencode for params in CURRENT_JOINED_PARAMS} == {False, True}
    assert len(current_joined_recipes()) == len(CURRENT_JOINED_PARAMS)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("uid.1234567890.joined.mp4", ("uid", "1234567890")),
        ("uid.1234567890.joined.partial.mp4", None),
        ("uid.1234567890.joined.concat.txt", None),
        ("uid.1234567890.joined.normalised3.mp4", None),
        ("uid.1234567890.analysis.mp4", None),
        (".1234567890.joined.mp4", None),
        ("uid..joined.mp4", None),
    ],
)
def test_the_joined_name_parser(name: str, expected: tuple[str, str] | None) -> None:
    assert parse_joined_name(name) == expected


def test_the_op_reports_that_it_joined_something(ds: Dataset) -> None:
    """ "finished" alone could not tell a joined session from a skipped one.

    Which is how the addressing bug above hid behind a clean exit: the run said
    finished, entries_written 0, and 0 means "not reported".
    """
    _ = run_op(ds, "export-joined", {}, scope=Scope(entries=[("", "sess")]))

    assert latest_snapshot(ds)["entries_written"] == 1


def test_a_join_is_counted_in_frames_not_in_distinct_timestamps(
    ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hold: EntryHold
) -> None:
    """The regression that refused a complete 390,986-frame session.

    ``probe_media(...).frame_count`` is the number of *distinct presentation
    timestamps*, so two frames sharing one contribute a single count. Joining
    clips recorded at different rates does exactly that at the boundaries --
    ffmpeg re-times each segment by the previous one's duration and the rounding
    collides -- while losing nothing. Counting that value made the op refuse a
    video that held every frame and stop the session being tracked.

    Simulated by making the probe under-report, because a file whose timestamps
    genuinely collide cannot be built reliably across ffmpeg versions. The test
    still bites: restore the old measurement and this refuses again.
    """
    import mosaic.core.pipeline.joined_export as module

    real = module.probe_media

    def under_reporting(path: Path) -> MediaFacts:
        facts = real(path)
        return dataclasses.replace(facts, frame_count=facts.frame_count - 2)

    resolved = ds.resolve_media("", "sess")
    paths, facts = list(resolved.paths), list(resolved.facts)
    expected = sum(int(clip.frame_count) for clip in facts)
    monkeypatch.setattr(module, "probe_media", under_reporting)
    dest = tmp_path / "j.mp4"

    written = write_joined_export(paths, facts, dest, hold=hold)

    assert written == expected, "every frame is present, so every frame counts"
    assert dest.exists(), "a complete join must reach the recipe address"


def test_a_shortfall_names_the_clip_that_is_wrong(
    ds: Dataset, tmp_path: Path, hold: EntryHold
) -> None:
    """A refusal that cannot say which side is short sends the reader nowhere.

    The old message offered "the clips may disagree on frame rate or carry stale
    frame counts" for every failure alike. The clips are on disk and can simply
    be measured, so the message says whether they hold what the index claims --
    and when they do, that the copy itself is at fault and where the evidence is.
    """
    resolved = ds.resolve_media("", "sess")
    paths = list(resolved.paths)
    facts = list(resolved.facts)
    facts[1] = dataclasses.replace(facts[1], frame_count=facts[1].frame_count + 5)
    dest = tmp_path / "j.mp4"

    with pytest.raises(TranscodeError) as caught:
        _ = write_joined_export(paths, facts, dest, hold=hold)

    message = str(caught.value)
    assert paths[1].name in message, "the message names the clip that disagrees"
    assert "reprobe-media" in message, "and the command that re-measures it"
    assert paths[0].name not in message, "and does not accuse the sound clips"


def _clip_at_rate(dest: Path, *, fps: int, timescale: int, frames: int) -> MediaFacts:
    """A real clip recorded at *fps* and counting time in *timescale* ticks.

    Both halves matter and they are independent. A session's clips genuinely
    differ in rate -- 30, 29.948 and 31 fps is a measured example -- and each
    rate brings its own tick count, which is the quantity the concat demuxer
    does not reconcile.
    """
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc=size=64x48:rate={fps}:duration={frames / fps}",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-video_track_timescale",
            str(timescale),
            str(dest),
        ],
        check=True,
        timeout=CHILD_TIMEOUT_SECONDS,
    )
    return probe_media(dest)


def test_a_mixed_rate_join_gets_a_uniform_timeline(
    tmp_path: Path, requires_ffmpeg: None, hold: EntryHold
) -> None:
    """The defect that made TREx crawl for thirty hours and read wrong pixels.

    Clips recorded at different rates count time in different ticks. The concat
    demuxer offsets each segment by the previous one's duration in the *first*
    clip's ticks and does not rescale, so the second clip lands at the wrong
    timestamp and every frame after it is addressed wrongly. A tool that seeks
    by timestamp -- TREx does -- then lands on the wrong frame.

    Measured on this fixture before the restamp: neighbouring timestamps stepped
    4.92 frame periods apart. Nothing was lost, which is exactly why the frame
    count could not catch it.
    """
    a = _clip_at_rate(tmp_path / "a.mp4", fps=30, timescale=15360, frames=120)
    b = _clip_at_rate(tmp_path / "b.mp4", fps=31, timescale=15872, frames=124)
    dest = tmp_path / "j.mp4"

    written = write_joined_export(
        [tmp_path / "a.mp4", tmp_path / "b.mp4"], [a, b], dest, hold=hold
    )

    measured = probe_media(dest)
    assert written == 244, "every frame of both clips survives the copy"
    assert measured.max_timestamp_gap_frame_periods <= 1.5, (
        "frame i has to be findable at i periods by a tool that seeks"
    )
    assert measured.constant_frame_rate, "the imposed grid is uniform"


def test_a_normalised_clip_is_written_in_its_neighbours_ticks(
    tmp_path: Path, requires_ffmpeg: None
) -> None:
    """An encoder picks its own tick rate, and the copy will not rescale it.

    libx264 chose 1/953497 for the clip this was found on, which the concat
    demuxer then wrote into a 1/15360 track verbatim -- timestamps 62x too
    large. The re-encode has to count in the ticks its neighbours count in.
    """
    from mosaic.core.pipeline.joined_export import _normalise_clip
    from mosaic.core.pipeline.stream_copy import stream_timescale

    source = tmp_path / "odd.mp4"
    clip = _clip_at_rate(source, fps=30, timescale=953497, frames=30)
    assert stream_timescale(source) == 953497, "the fixture carries the odd rate"
    dest = tmp_path / "normalised.mp4"

    _normalise_clip(source, clip, ("h264", "yuv420p"), dest, timescale=15360)

    assert stream_timescale(dest) == 15360


def test_a_join_whose_timeline_is_not_uniform_is_refused_and_kept(
    ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hold: EntryHold
) -> None:
    """Refused before publishing, and the evidence is kept.

    Simulated through the probe, because the restamp makes a genuinely
    non-uniform join unbuildable -- which is the point. What is asserted is that
    the measurement is acted on: it was already taken, already carried on
    ``MediaFacts``, and read by nothing.
    """
    import mosaic.core.pipeline.joined_export as module

    real = module.probe_media

    def wide_gap(path: Path) -> MediaFacts:
        return dataclasses.replace(
            real(path), max_timestamp_gap_frame_periods=106546.65
        )

    resolved = ds.resolve_media("", "sess")
    monkeypatch.setattr(module, "probe_media", wide_gap)
    dest = tmp_path / "j.mp4"

    with pytest.raises(TranscodeError, match="seeks by timestamp"):
        _ = write_joined_export(
            list(resolved.paths), list(resolved.facts), dest, hold=hold
        )

    assert not dest.exists(), "a join that cannot be seeked must not be published"
    assert (tmp_path / "j.partial.mp4").is_file(), "the evidence is kept"


def test_the_restamped_recipe_addresses_a_different_file(ds: Dataset) -> None:
    """The fix changes the bytes, so it must change the address.

    A join written by the old recipe is not this one, and reusing it by name
    would hand a tracker the broken timeline the restamp exists to remove.
    """
    from mosaic.core.pipeline.joined_export import JoinedExportOp

    params = JoinedExportParams()

    assert JoinedExportOp.version == "0.2"
    assert joined_recipe_hash(params) != _earlier_recipe(params)
    assert _earlier_recipe(params) not in current_joined_recipes()


# --- two runs over one clip set -------------------------------------------
#
# A join is minutes of ffmpeg into a fixed partial beside its destination. Two runs
# that both found nothing at the recipe address wrote into one partial file, and
# the second to rename it failed at the rename of a file the first had moved.


@pytest.fixture
def concat_seam(monkeypatch: pytest.MonkeyPatch) -> GatedSeam:
    """Hold the first ffmpeg run of the join, counting every one.

    The clips are uniform, so the concat is the only ffmpeg run of a join.
    """
    seam = GatedSeam()
    monkeypatch.setattr(
        joined_export,
        "run_to_completion",
        hold_first_call(joined_export.run_to_completion, seam),
    )
    return seam


def _join_run(
    ds: Dataset, execution_id: str, params: dict[str, object]
) -> Callable[[], str]:
    def run() -> str:
        return run_op(
            ds,
            "export-joined",
            params,
            scope=Scope(entries=[("", "sess")]),
            execution_id=execution_id,
        )

    return run


@pytest.mark.usefixtures("quick_polling")
def test_two_runs_of_one_clip_set_and_recipe_write_the_join_once(
    ds: Dataset,
    concat_seam: GatedSeam,
    capsys: pytest.CaptureFixture[str],
) -> None:
    outcome = run_overlapping(
        concat_seam,
        _join_run(ds, "first", {}),
        _join_run(ds, "second", {}),
        capsys,
    )

    assert outcome.first is None
    assert outcome.second is None
    assert "waiting" in outcome.stderr
    assert concat_seam.calls == 1, "the waiting run joined the clips again"
    joined = joined_export_path(
        ds,
        joined_source_uid(list(ds.resolve_media("", "sess").facts)),
        joined_recipe_hash(JoinedExportParams()),
    )
    assert coded_frame_count(joined) == 2 * CLIP_FRAMES
    assert sorted(path.name for path in joined.parent.iterdir()) == [joined.name]
    assert not list((ds.get_root("media") / EXPORT_CLAIMS_DIRECTORY).glob("*/*")), (
        "a finished join left its claim directory"
    )


@pytest.mark.usefixtures("quick_polling")
def test_two_runs_of_one_clip_set_in_two_recipes_leave_one_current_join(
    ds: Dataset,
    concat_seam: GatedSeam,
    capsys: pytest.CaptureFixture[str],
) -> None:
    outcome = run_overlapping(
        concat_seam,
        _join_run(ds, "first", {}),
        _join_run(ds, "second", {"reencode": True}),
        capsys,
    )

    assert outcome.first is None
    assert isinstance(outcome.second, TranscodeError)
    assert "another current recipe" in str(outcome.second)
    assert concat_seam.calls == 1, "the refused run wrote a join"
    source_uid = joined_source_uid(list(ds.resolve_media("", "sess").facts))
    current, superseded = joins_of(ds.get_root("media"), source_uid)
    assert [path.name for path in current] == [
        joined_export_path(
            ds, source_uid, joined_recipe_hash(JoinedExportParams())
        ).name
    ]
    assert superseded == []
    assert sorted(path.name for path in current[0].parent.iterdir()) == [
        current[0].name
    ]


# --- a claim another process took -------------------------------------------
#
# A run suspended past its claim's expiry resumes after another process of its own
# execution id took the clip set. The join is the taker's to publish.


def _joined_destination(ds: Dataset) -> Path:
    return joined_export_path(
        ds,
        joined_source_uid(list(ds.resolve_media("", "sess").facts)),
        joined_recipe_hash(JoinedExportParams()),
    )


def test_a_join_taken_before_it_is_published_publishes_nothing(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = _joined_destination(ds)
    takers: list[InflightMarker] = []

    def take(*_args: object, **_kwargs: object) -> None:
        claim = export_claim(ds, JoinedExportOp.kind)
        takers.append(taken_by_another_process(claim, holder_on_disk(claim)))

    monkeypatch.setattr(
        joined_export,
        "coded_frame_count",
        observed(joined_export.coded_frame_count, take),
    )

    phases = PhaseLines()
    _ = run_op(
        ds,
        "export-joined",
        {},
        scope=Scope(entries=[("", "sess")]),
        progress_callback=phases,
    )

    assert not destination.exists()
    assert list(destination.parent.glob("*.partial.mp4")), "the partial is the taker's"
    assert holder_on_disk(export_claim(ds, JoinedExportOp.kind)) == takers[0]
    assert any("taken over" in line for line in phases.lines)


def _no_ffmpeg(*_args: object, **_kwargs: object) -> None:
    message = "ffmpeg was started for a join whose claim another process took"
    raise AssertionError(message)


def test_a_join_whose_claim_was_taken_starts_no_ffmpeg_and_writes_no_file(
    ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hold: EntryHold
) -> None:
    resolved = ds.resolve_media("", "sess")
    dest = tmp_path / "joins" / "j.mp4"
    monkeypatch.setattr(joined_export, "run_to_completion", _no_ffmpeg)
    _ = taken_by_another_process(hold.work_dir, hold.marker)

    with pytest.raises(ClaimLost):
        _ = write_joined_export(
            list(resolved.paths), list(resolved.facts), dest, hold=hold
        )

    assert _files_beside(dest) == []


def test_a_join_taken_while_a_clip_is_normalised_normalises_no_other_clip(
    ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hold: EntryHold
) -> None:
    resolved = ds.resolve_media("", "sess")
    clip = resolved.facts[0]
    odd = dataclasses.replace(clip, codec_name="av1")
    paths = [resolved.paths[0]] * 4
    dest = tmp_path / "joins" / "j.mp4"
    monkeypatch.setattr(
        encoder_requirement, "encoder_available", encoders_listed("libx264")
    )
    monkeypatch.setattr(joined_export, "run_to_completion", _no_ffmpeg)
    normalised: list[Path] = []

    def take_during_the_first(
        source: Path,
        clip: MediaFacts,
        profile: tuple[str, str],
        target: Path,
        *,
        timescale: int,
    ) -> None:
        _ = shutil.copyfile(source, target)
        normalised.append(target)
        _ = taken_by_another_process(hold.work_dir, hold.marker)

    monkeypatch.setattr(joined_export, "_normalise_clip", take_during_the_first)

    with pytest.raises(ClaimLost):
        _ = write_joined_export(
            paths, [clip, clip, odd, odd], dest, reencode=True, hold=hold
        )

    assert len(normalised) == 1
    assert normalised[0].exists(), "the clip written so far is the taker's now"


@pytest.mark.usefixtures("fast_claim_timer")
def test_the_timer_keeps_the_claim_of_a_silent_join_fresh(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    renewed: list[bool] = []

    def stay_silent(*_args: object, **_kwargs: object) -> None:
        renewed.append(renewed_while_silent(export_claim(ds, JoinedExportOp.kind)))

    monkeypatch.setattr(
        joined_export,
        "run_to_completion",
        observed(joined_export.run_to_completion, stay_silent),
    )

    _ = run_op(ds, "export-joined", {}, scope=Scope(entries=[("", "sess")]))

    assert renewed == [True]
    assert _joined_destination(ds).is_file()


@pytest.mark.usefixtures("on_a_local_disk")
def test_a_join_in_a_batch_of_one_is_judged_by_nothing(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_a_batch(monkeypatch, ATTEMPT)

    _ = run_op(
        ds,
        "export-joined",
        {},
        scope=Scope(entries=[("", "sess")]),
        execution_id=ATTEMPT,
    )

    assert_judged_by_nothing(ds.base_dir, ATTEMPT)
