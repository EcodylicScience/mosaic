"""End-to-end tests for the multi-video transcode job and derivative routing."""

from __future__ import annotations

import dataclasses
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from mosaic_media import (
    CHROME_149,
    DEFAULT_THRESHOLDS,
    MediaProbeError,
    derive,
    probe_media,
)
from mosaic_media.transcode import ANALYSIS_ENCODING, TranscodeError

from mosaic.core.dataset import Dataset
from mosaic.core.entry import make_entry_key
from mosaic.core.helpers import to_safe_name
from mosaic.core.media.facts_columns import MEDIA_INDEX_COLUMNS, row_to_facts
from mosaic.core.scope import Scope
from tests.helpers import (
    assert_judged_by_nothing,
    execution_id,
    in_a_batch,
    CHILD_TIMEOUT_SECONDS,
    copy_of,
    entry_error_lines,
    link_forms,
    make_dataset,
    resolved_scope,
    run_fresh,
)
from mosaic.core.pipeline.media_index import (
    MediaIndexScope,
    frame_from_rows,
    read_media_index,
    write_media_index_rows,
)
from mosaic.core.pipeline.job import CancelToken, Cancelled
from mosaic.core.pipeline.ops import list_ops, run_op
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.transcode import (
    TranscodeParams,
    transcode_recipe_hash,
    transcode_run_id,
)
from mosaic.media_probe_config import media_thresholds
from mosaic.runlog import reduce_run_log, run_log_path

GS = Scope(entries=[("g", "s")])
"""The one entry the fixtures below index, as the selector a caller writes."""

ATTEMPT = execution_id(63)


def _write_analysis_required_mp4(path: Path, duration: str = "2") -> None:
    """Write a variable-frame-rate mp4 that ``derive`` marks analysis-required.

    Height/width are >= 64 so the analysis (SVT-AV1) encoder accepts the source.
    *duration* varies the content, which is how a caller that needs two sources
    gets two distinct ``video_uuid``s rather than one shared by identical bytes.
    """
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not available")
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration}:size=128x128:rate=30",
        "-vf",
        "setpts=N/(30+8*sin(N))/TB",
        "-fps_mode",
        "vfr",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, timeout=CHILD_TIMEOUT_SECONDS)
    if result.returncode != 0 or not path.exists():
        pytest.skip("this environment could not produce an mp4 fixture with ffmpeg")


def _require_analysis_required(path: Path) -> None:
    facts = probe_media(path)
    verdict = derive(facts, CHROME_149, DEFAULT_THRESHOLDS)
    if verdict.analysis_transcode != "required":
        pytest.skip(
            "this environment's ffmpeg did not produce an analysis-required fixture"
        )


def _indexed_entry(ds: Dataset, source_dir: Path) -> tuple[str, str]:
    ds.index_media([source_dir])
    df = pd.read_csv(ds.get_root("media_raw") / "index.csv")
    row = df.iloc[0]
    group = "" if pd.isna(row["group"]) else str(row["group"])
    return group, str(row["sequence"])


def _strip_identity_columns(ds: Dataset) -> None:
    """Rewrite the media_raw index without the identity columns.

    The shape of an index written before per-file identity existed: the columns
    are absent from the header, so every row reads back unminted.
    """
    index_path = ds.get_root("media_raw") / "index.csv"
    df = pd.read_csv(index_path)
    df = df.drop(
        columns=[
            column
            for column in ("video_uuid", "content_digest", "media_facts")
            if column in df.columns
        ]
    )
    df.to_csv(index_path, index=False)


def _analysis_required_dataset(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    *,
    minted: bool = True,
) -> tuple[Dataset, str]:
    """A dataset with one indexed media_raw video whose verdict requires an
    analysis transcode, and that video's minted uuid."""
    ds = make_media_dataset((tmp_path / "dataset").resolve())
    original = ds.get_root("media_raw") / "s" / "vfr.mp4"
    _write_analysis_required_mp4(original)
    _require_analysis_required(original)
    ds.index_media([ds.get_root("media_raw") / "s"])
    index_path = ds.get_root("media_raw") / "index.csv"
    # index_media derives (group, sequence) from the absent track keymap, so the
    # single row lands under an empty group and the file stem; the tests address
    # it as ("g", "s"). Read every cell as a string so the empty group never
    # round-trips as a float NaN when the sequence key is rewritten.
    raw_df = pd.read_csv(index_path, dtype=str, keep_default_na=False)
    raw_df["group"] = "g"
    raw_df["sequence"] = "s"
    raw_df["group_safe"] = to_safe_name("g")
    raw_df["sequence_safe"] = to_safe_name("s")
    video_uuid = str(raw_df.iloc[0]["video_uuid"])
    raw_df.to_csv(index_path, index=False)
    if not minted:
        _strip_identity_columns(ds)
        return ds, ""
    return ds, video_uuid


def _clear_forward_links(ds: Dataset) -> None:
    """Blank both forward-link columns on every ``media_raw`` row.

    The state an interrupted registration leaves behind: the back-link row and
    the derivative file both exist, but the forward link that would mark the
    registration complete was never written.
    """
    index_path = ds.get_root("media_raw") / "index.csv"
    rows: list[dict[str, object]] = [
        dict(record) for record in read_media_index(index_path)
    ]
    for row in rows:
        row["analysis_derivative_path"] = ""
        row["playback_derivative_path"] = ""
    write_media_index_rows(index_path, frame_from_rows(rows))


def test_transcode_op_writes_derivative_and_links(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    ds = make_media_dataset((tmp_path / "dataset").resolve())
    source_dir = tmp_path / "raw_src"
    source_dir.mkdir()
    original = source_dir / "vfr.mp4"
    _write_analysis_required_mp4(original)
    _require_analysis_required(original)

    group, sequence = _indexed_entry(ds, source_dir)

    # Before transcoding, the required row has no derivative -> routing errors.
    with pytest.raises(MediaProbeError, match="requires an analysis transcode"):
        _ = ds.resolve_media(group, sequence)

    run_id = run_op(
        ds,
        "transcode",
        TranscodeParams(target="analysis"),
        scope=Scope(entries=[(group, sequence)]),
    )
    assert run_id.startswith("transcode-")
    transcode_dir = ds.get_root("media") / "transcode"
    assert list(transcode_dir.glob("*.mp4"))  # a derivative was written

    # A derivative exists under the transcode kind directory and re-probes clean.
    derivative_files = list(transcode_dir.glob("*.mp4"))
    assert len(derivative_files) == 1
    derivative = derivative_files[0]
    derivative_verdict = derive(probe_media(derivative), CHROME_149, DEFAULT_THRESHOLDS)
    assert derivative_verdict.analysis_transcode is None

    # Forward link: the original's media_raw row now names the analysis
    # derivative, and only that per-target column is set.
    raw_df = pd.read_csv(ds.get_root("media_raw") / "index.csv")
    assert str(raw_df.iloc[0]["analysis_derivative_path"]).strip() not in ("", "nan")
    assert str(raw_df.iloc[0]["playback_derivative_path"]).strip() in ("", "nan")

    # Back link: the media index row carries source_path and reconstructable facts.
    media_df = pd.read_csv(ds.get_root("media") / "index.csv")
    assert len(media_df) == 1
    deriv_row = {str(k): v for k, v in media_df.iloc[0].items()}
    assert str(deriv_row["source_path"]).strip() not in ("", "nan")
    reconstructed = row_to_facts(deriv_row)
    assert reconstructed.frame_count == probe_media(derivative).frame_count

    # Routing end-to-end: resolve_media now returns the derivative + its facts.
    resolved = ds.resolve_media(group, sequence)
    assert resolved.paths[0].resolve() == derivative.resolve()
    routed_verdict = derive(resolved.facts[0], CHROME_149, DEFAULT_THRESHOLDS)
    assert routed_verdict.analysis_transcode is None
    assert resolved.facts[0].frame_count == probe_media(derivative).frame_count


def test_analysis_facts_not_crossed_when_playback_transcoded_first(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    ds = make_media_dataset((tmp_path / "dataset").resolve())
    source_dir = tmp_path / "raw_src"
    source_dir.mkdir()
    original = source_dir / "vfr.mp4"
    _write_analysis_required_mp4(original)
    _require_analysis_required(original)

    group, sequence = _indexed_entry(ds, source_dir)

    # Transcode PLAYBACK first, then ANALYSIS. The playback derivative row (which
    # shares source_path with the analysis row) then precedes the analysis row in
    # the media index, so a source_path-first lookup would return playback facts
    # for the analysis route.
    _ = run_op(
        ds,
        "transcode",
        TranscodeParams(target="playback"),
        scope=Scope(entries=[(group, sequence)]),
    )
    _ = run_op(
        ds,
        "transcode",
        TranscodeParams(target="analysis"),
        scope=Scope(entries=[(group, sequence)]),
    )

    transcode_dir = ds.get_root("media") / "transcode"
    analysis_files = list(transcode_dir.glob("*.analysis.mp4"))
    playback_files = list(transcode_dir.glob("*.playback.mp4"))
    assert len(analysis_files) == 1
    assert len(playback_files) == 1
    analysis_derivative = analysis_files[0]

    # Reconstruct each per-target derivative's stored facts from its media-index row.
    media_df = pd.read_csv(ds.get_root("media") / "index.csv")

    def _stored_facts(suffix: str):
        rows = [
            {str(k): v for k, v in row.items()}
            for _, row in media_df.iterrows()
            if str(row["abs_path"]).endswith(suffix)
        ]
        assert len(rows) == 1
        return row_to_facts(rows[0])

    analysis_stored = _stored_facts(".analysis.mp4")
    playback_stored = _stored_facts(".playback.mp4")
    if analysis_stored == playback_stored:
        pytest.skip(
            "this environment produced indistinguishable analysis/playback derivatives"
        )

    # Routing opens the analysis derivative and must carry ITS facts, not the
    # playback derivative's, even though playback was transcoded (and indexed) first.
    resolved = ds.resolve_media(group, sequence)
    assert resolved.paths[0].resolve() == analysis_derivative.resolve()
    assert resolved.facts[0] == analysis_stored
    assert resolved.facts[0] != playback_stored
    assert resolved.facts[0].frame_count == probe_media(analysis_derivative).frame_count


def test_transcode_op_is_idempotent(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    ds = make_media_dataset((tmp_path / "dataset").resolve())
    source_dir = tmp_path / "raw_src"
    source_dir.mkdir()
    original = source_dir / "vfr.mp4"
    _write_analysis_required_mp4(original)
    _require_analysis_required(original)

    group, sequence = _indexed_entry(ds, source_dir)

    first = run_op(
        ds,
        "transcode",
        TranscodeParams(target="analysis"),
        scope=Scope(entries=[(group, sequence)]),
    )
    second = run_op(
        ds,
        "transcode",
        TranscodeParams(target="analysis"),
        scope=Scope(entries=[(group, sequence)]),
    )
    assert first == second  # deterministic run_id
    # The real invariant: one derivative, one media row, one raw row -- no duplication.
    assert len(list((ds.get_root("media") / "transcode").glob("*.mp4"))) == 1
    media_df = pd.read_csv(ds.get_root("media") / "index.csv")
    assert len(media_df) == 1
    raw_df = pd.read_csv(ds.get_root("media_raw") / "index.csv")
    assert len(raw_df) == 1


def test_an_existing_linked_derivative_is_reused(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    ds, video_uuid = _analysis_required_dataset(tmp_path, make_media_dataset)
    params = TranscodeParams(target="analysis")
    _ = run_op(ds, "transcode", params, scope=GS)
    recipe = transcode_recipe_hash(
        params, ANALYSIS_ENCODING, CHROME_149, media_thresholds()
    )
    dest = ds.get_root("media") / "transcode" / f"{video_uuid}.{recipe}.analysis.mp4"
    first = dest.stat().st_mtime_ns
    _ = run_op(ds, "transcode", params, scope=GS)
    assert dest.stat().st_mtime_ns == first


def _spy_on_encodes(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Record each destination ``run_transcode`` is asked to encode.

    Each call is then forwarded to the real encoder. *real* is bound as a
    default so it keeps the open callable type this wrapper forwards to. Read as
    a module attribute it narrows back to the concrete signature, which a
    ``*args`` forward cannot satisfy.
    """
    import mosaic.core.pipeline.transcode as transcode_module

    encodes: list[Path] = []

    def counted(
        source: Path,
        dest: Path,
        *args: object,
        real: Callable[..., object] = transcode_module.run_transcode,
        **kwargs: object,
    ) -> object:
        encodes.append(dest)
        return real(source, dest, *args, **kwargs)

    monkeypatch.setattr(transcode_module, "run_transcode", counted)
    return encodes


def test_overwrite_forces_a_re_encode(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A derivative already on disk is rebuilt rather than reused.

    Counted at ``run_transcode``, the call that does the encoding. A skipped
    entry never calls it. The count is therefore zero for a reuse, and the file
    still being on disk cannot satisfy it. mtime would not do. The reuse path
    leaves the file untouched, and a re-encode on a coarse clock can land in
    the same tick.

    The second run's own reuse gate is the thing under test. The first run
    therefore has to have written the file and its forward link. Both
    assertions are needed. One skip and one run together say the gate closed
    and then opened.
    """
    ds, _ = _analysis_required_dataset(tmp_path, make_media_dataset)
    params = TranscodeParams(target="analysis")
    _ = run_op(ds, "transcode", params, scope=GS)

    encodes = _spy_on_encodes(monkeypatch)

    _ = run_op(ds, "transcode", params, scope=GS)
    assert encodes == [], "the reuse gate must skip an entry already linked"

    _ = run_op(ds, "transcode", params, scope=GS, overwrite=True)
    assert len(encodes) == 1, "overwrite must re-encode the entry it would reuse"


def test_a_cancel_during_the_last_encode_is_recorded_as_cancelled(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """mosaic-media reports a cancel as a ``TranscodeError`` of its own.

    The op checks for a cancel before each source, and none follows the last one.
    Taken as an entry failure, the cancel would count the entry as lost and the
    attempt would finish with exit 0.
    """
    import mosaic.core.pipeline.transcode as transcode_module

    ds, _ = _analysis_required_dataset(tmp_path, make_media_dataset)
    token = CancelToken()

    def cancelled(
        source: Path,
        *_args: object,
        cancel_check: Callable[[], bool],
        **_kwargs: object,
    ) -> object:
        token.cancel()
        assert cancel_check()
        raise TranscodeError(f"transcode of {source} was canceled")

    monkeypatch.setattr(transcode_module, "run_transcode", cancelled)

    with pytest.raises(Cancelled):
        _ = run_op(
            ds,
            "transcode",
            TranscodeParams(target="analysis"),
            scope=GS,
            cancel_token=token,
            execution_id="cancelled",
        )

    snapshot = reduce_run_log(run_log_path(ds.base_dir, "cancelled"))
    assert snapshot is not None
    assert snapshot["status"] == "cancelled"
    assert snapshot["entries_failed"] == 0
    assert entry_error_lines(ds, "cancelled") == []


def _fail_every_encode(monkeypatch: pytest.MonkeyPatch) -> None:
    import mosaic.core.pipeline.transcode as transcode_module

    def broken(source: Path, *_args: object, **_kwargs: object) -> object:
        raise TranscodeError(f"cannot encode {source}")

    monkeypatch.setattr(transcode_module, "run_transcode", broken)


def test_a_transcode_that_loses_its_only_entry_is_a_failed_run(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every entry the run attempted failed, so it ends failed and names the loss.

    A run recorded ``finished`` here reads as success downstream while no
    derivative exists.
    """
    ds, _ = _analysis_required_dataset(tmp_path, make_media_dataset)
    _fail_every_encode(monkeypatch)

    with pytest.raises(AllEntriesFailed, match="every one of 1 entries failed"):
        _ = run_op(
            ds,
            "transcode",
            TranscodeParams(target="analysis"),
            scope=GS,
            execution_id="all-lost",
        )

    snapshot = reduce_run_log(run_log_path(ds.base_dir, "all-lost"))
    assert snapshot is not None
    assert snapshot["status"] == "failed"
    assert snapshot["entries_failed"] == 1
    assert "AllEntriesFailed" in snapshot["error_json"]
    assert make_entry_key("g", "s") in snapshot["error_json"]
    assert len(entry_error_lines(ds, "all-lost")) == 1


def test_a_transcode_that_loses_one_of_two_entries_finishes_partial(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run that keeps one entry returns, and the lost one stays an entry error."""
    import mosaic.core.pipeline.transcode as transcode_module

    ds = make_media_dataset((tmp_path / "dataset").resolve())
    scopes: list[MediaIndexScope] = []
    for sequence, duration in (("s", "2"), ("t", "3")):
        directory = ds.get_root("media_raw") / sequence
        _write_analysis_required_mp4(directory / "v.mp4", duration=duration)
        _require_analysis_required(directory / "v.mp4")
        scopes.append(
            MediaIndexScope(
                directory=directory,
                group="g",
                sequence=sequence,
                order_by_name={"v.mp4": 0},
            )
        )
    _ = ds.write_media_index(scopes, extensions=(".mp4",))

    real = transcode_module.run_transcode

    def fails_for_t(
        source: Path,
        dest: Path,
        *args: object,
        real: Callable[..., object] = real,
        **kwargs: object,
    ) -> object:
        if source.parent.name == "t":
            raise TranscodeError(f"cannot encode {source}")
        return real(source, dest, *args, **kwargs)

    monkeypatch.setattr(transcode_module, "run_transcode", fails_for_t)

    _ = run_op(
        ds,
        "transcode",
        TranscodeParams(target="analysis"),
        scope=Scope(entries=[("g", "s"), ("g", "t")]),
        execution_id="one-lost",
    )

    snapshot = reduce_run_log(run_log_path(ds.base_dir, "one-lost"))
    assert snapshot is not None
    assert snapshot["status"] == "finished"
    assert snapshot["entries_failed"] == 1
    assert len(entry_error_lines(ds, "one-lost")) == 1


def _transcoded_copy(
    tmp_path: Path, *, relative: bool
) -> tuple[Dataset, Dataset, Path]:
    """A transcoded source, a copy that adopts its rows, and the derivative."""
    source, video_uuid = _analysis_required_dataset(tmp_path, make_dataset)
    params = TranscodeParams(target="analysis")
    _ = run_op(source, "transcode", params, scope=GS)
    recipe = transcode_recipe_hash(
        params, ANALYSIS_ENCODING, CHROME_149, media_thresholds()
    )
    derivative = (
        source.get_root("media") / "transcode" / f"{video_uuid}.{recipe}.analysis.mp4"
    )
    copy = copy_of(source, (tmp_path / "copy").resolve(), relative=relative)
    return source, copy, derivative


def _first_raw_row(ds: Dataset) -> pd.Series:
    rows = read_media_index(ds.get_root("media_raw") / "index.csv")
    return pd.Series(dict(rows[0]))


@link_forms
def test_a_transcode_on_a_copy_reuses_the_adopted_derivative(
    tmp_path: Path,
    requires_ffmpeg: None,
    monkeypatch: pytest.MonkeyPatch,
    relative: bool,
) -> None:
    _source, copy, _derivative = _transcoded_copy(tmp_path, relative=relative)
    raw_index = copy.get_root("media_raw") / "index.csv"
    media_index = copy.get_root("media") / "index.csv"
    raw_before = raw_index.read_bytes()
    media_before = media_index.read_bytes()
    encodes = _spy_on_encodes(monkeypatch)

    _ = run_op(
        copy,
        "transcode",
        TranscodeParams(target="analysis"),
        scope=GS,
        execution_id="reuse",
    )

    assert encodes == []
    assert raw_index.read_bytes() == raw_before
    assert media_index.read_bytes() == media_before
    assert not list((copy.get_root("media") / "transcode").glob("*.mp4"))
    snapshot = reduce_run_log(run_log_path(copy.base_dir, "reuse"))
    assert snapshot is not None
    assert snapshot["status"] == "finished"
    assert snapshot["entries_failed"] == 0


@link_forms
def test_an_analysis_read_on_a_fresh_copy_returns_the_sources_derivative(
    tmp_path: Path, requires_ffmpeg: None, relative: bool
) -> None:
    _source, copy, derivative = _transcoded_copy(tmp_path, relative=relative)
    route_derivatives, derivative_df = copy.media_routing_context()

    path, facts = copy.route_media_row(
        "g", "s", _first_raw_row(copy), route_derivatives, derivative_df
    )

    assert path.resolve() == derivative.resolve()
    assert facts.frame_count == probe_media(derivative).frame_count


@link_forms
def test_a_derivative_the_source_removed_is_written_into_the_copy(
    tmp_path: Path, requires_ffmpeg: None, relative: bool
) -> None:
    _source, copy, derivative = _transcoded_copy(tmp_path, relative=relative)
    derivative.unlink()
    route_derivatives, derivative_df = copy.media_routing_context()
    with pytest.raises(MediaProbeError, match="does not exist"):
        _ = copy.route_media_row(
            "g", "s", _first_raw_row(copy), route_derivatives, derivative_df
        )

    _ = run_op(copy, "transcode", TranscodeParams(target="analysis"), scope=GS)

    own = list((copy.get_root("media") / "transcode").glob("*.mp4"))
    assert [path.name for path in own] == [derivative.name]
    route_derivatives, derivative_df = copy.media_routing_context()
    path, _facts = copy.route_media_row(
        "g", "s", _first_raw_row(copy), route_derivatives, derivative_df
    )
    assert path.resolve() == own[0].resolve()


def test_an_existing_but_unlinked_derivative_is_relinked(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    ds, _ = _analysis_required_dataset(tmp_path, make_media_dataset)
    params = TranscodeParams(target="analysis")
    _ = run_op(ds, "transcode", params, scope=GS)
    _clear_forward_links(ds)
    _ = run_op(ds, "transcode", params, scope=GS)
    row = read_media_index(ds.get_root("media_raw") / "index.csv")[0]
    assert row["analysis_derivative_path"]


def test_the_derivative_is_named_after_its_source_and_recipe(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    ds, video_uuid = _analysis_required_dataset(tmp_path, make_media_dataset)
    params = TranscodeParams(target="analysis")
    _ = run_op(ds, "transcode", params, scope=GS)
    recipe = transcode_recipe_hash(
        params, ANALYSIS_ENCODING, CHROME_149, media_thresholds()
    )
    expected = (
        ds.get_root("media") / "transcode" / f"{video_uuid}.{recipe}.analysis.mp4"
    )
    assert expected.exists()
    assert not list(ds.get_root("media").glob("*.mp4"))


def test_the_derivative_row_records_the_recipe(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    ds, _ = _analysis_required_dataset(tmp_path, make_media_dataset)
    params = TranscodeParams(target="analysis")
    _ = run_op(ds, "transcode", params, scope=GS)
    rows = read_media_index(ds.get_root("media") / "index.csv")
    recipe = transcode_recipe_hash(
        params, ANALYSIS_ENCODING, CHROME_149, media_thresholds()
    )
    assert rows[0]["recipe_hash"] == recipe


def test_the_derivative_row_records_the_encoder(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    """Which encoder ran is not recoverable from the rest of the row: codec is
    measured and reads "av1" either way, and recipe_hash records the recipe
    rather than the machine. Permitting hardware does not settle it either, since
    a machine whose device cannot open av1_nvenc encodes on the CPU."""
    ds, _ = _analysis_required_dataset(tmp_path, make_media_dataset)
    params = TranscodeParams(target="analysis")
    _ = run_op(ds, "transcode", params, scope=GS)
    rows = read_media_index(ds.get_root("media") / "index.csv")
    assert rows[0]["encoder"] == "libsvtav1"


def test_a_source_with_no_uuid_refuses_to_transcode(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    ds, _ = _analysis_required_dataset(tmp_path, make_media_dataset, minted=False)
    with pytest.raises(TranscodeError, match="no video_uuid"):
        _ = run_op(ds, "transcode", TranscodeParams(target="analysis"), scope=GS)


def test_an_imgstore_refuses_to_transcode(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    """The refusal is explicit now that a store has a uuid to pass the other one.

    Until open item O5 a store carried no ``video_uuid``, so the empty-uuid check
    was the only thing keeping it out of this path -- an accident, and one that
    stopped being true the moment a store started naming itself. Left implicit,
    ffmpeg would be handed a directory.
    """
    ds, _ = _analysis_required_dataset(tmp_path, make_media_dataset, minted=True)
    index_path = ds.get_root(ds.resolve_media_root()) / "index.csv"
    rows = list(read_media_index(index_path))
    for row in rows:
        row["media_type"] = "imgstore"
    write_media_index_rows(index_path, frame_from_rows(list(rows)))

    with pytest.raises(TranscodeError, match="imgstore"):
        _ = run_op(ds, "transcode", TranscodeParams(target="analysis"), scope=GS)


def test_a_reorder_produces_zero_re_encodes(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    """The M3 acceptance gate, and the whole promise of content-addressed names.

    Under the positional scheme a derivative was named by its rank within the
    sequence, so swapping two videos renamed both and re-encoded both -- in
    place, non-transactionally, which is what made a cancel mid-loop leave a row
    pointing at another video's frames. Named by source uuid, a reorder is
    metadata: the two files keep their names, the two links keep naming them, and
    the op's reuse gate skips every source.

    The two sources carry different content on purpose. Byte-identical videos
    share one ``video_uuid`` by design, so a derivative of either has one name
    and the assertion would hold without proving anything.
    """
    ds = make_media_dataset((tmp_path / "dataset").resolve())
    directory = ds.get_root("media_raw") / "s"
    for name, duration in (("a.mp4", "2"), ("b.mp4", "3")):
        _write_analysis_required_mp4(directory / name, duration=duration)
        _require_analysis_required(directory / name)

    def arrange(first: str, second: str) -> None:
        _ = ds.write_media_index(
            [
                MediaIndexScope(
                    directory=directory,
                    group="g",
                    sequence="s",
                    order_by_name={first: 0, second: 1},
                )
            ],
            extensions=(".mp4",),
        )

    arrange("a.mp4", "b.mp4")
    params = TranscodeParams(target="analysis")
    _ = run_op(ds, "transcode", params, scope=GS)

    transcode_root = ds.get_root("media") / "transcode"
    before_files = {p.name: p.stat().st_mtime_ns for p in transcode_root.iterdir()}
    assert len(before_files) == 2, f"expected two derivatives, got {before_files}"
    before_links = {
        row["name"]: row["analysis_derivative_path"]
        for row in read_media_index(ds.get_root("media_raw") / "index.csv")
    }
    before_order = {
        row["name"]: row["video_order"]
        for row in read_media_index(ds.get_root("media_raw") / "index.csv")
    }

    arrange("b.mp4", "a.mp4")
    _ = run_op(ds, "transcode", params, scope=GS)

    after_order = {
        row["name"]: row["video_order"]
        for row in read_media_index(ds.get_root("media_raw") / "index.csv")
    }
    assert after_order != before_order, "the arrangement did not actually change"
    after_files = {p.name: p.stat().st_mtime_ns for p in transcode_root.iterdir()}
    assert after_files == before_files, "a reorder re-encoded a derivative"
    after_links = {
        row["name"]: row["analysis_derivative_path"]
        for row in read_media_index(ds.get_root("media_raw") / "index.csv")
    }
    assert after_links == before_links, "a reorder moved a derivative link"


def test_reverting_the_break_leaves_every_other_cell_and_link_intact(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    """The reverse migration for the derivative rename's ``[break]``: revert the code.

    The rename relocated every derivative, and the rollback rule says a
    ``[break]`` ships its reverse migration with a test. A migration that carries
    the old positional name in a column is not what shipped, and should not be:
    it would be dead weight on the one index the pruner has to classify. What
    shipped is additive, and this is the check that says so.

    Reverted code reads this index through a schema with no ``recipe_hash``, so
    a round-trip through it drops that cell and nothing else. Every other cell
    survives byte-identical, and the forward link still resolves -- a link cell
    is a media-root-relative path string, which reverted code anchors the same
    way, and no file is moved by a revert.

    What a revert does *not* undo is the files: they keep their content-addressed
    names, which reverted code will not produce. `scripts/clear_transcode_
    derivatives.py` plus a re-run is the migration in that direction, and a
    revert also reintroduces path-keyed link matching, a known defect. That is
    the one way this differs from an additive break.
    """
    ds = make_media_dataset((tmp_path / "dataset").resolve())
    transcode_root = ds.get_root("media") / "transcode"
    transcode_root.mkdir(parents=True, exist_ok=True)
    derivative = transcode_root / "some-uuid.recipe01.analysis.mp4"
    _ = derivative.write_bytes(b"stub")
    media_index = ds.get_root("media") / "index.csv"
    row: dict[str, object] = {column: "" for column in MEDIA_INDEX_COLUMNS}
    row.update(
        {
            "name": derivative.name,
            "group": "g",
            "sequence": "s",
            "abs_path": ds.relative_to_root(str(derivative)),
            "source_path": "s/vfr.mp4",
            "source_video_uuid": "some-uuid",
            "recipe_hash": "recipe01",
            "video_order": 2,
            # A comma-bearing JSON cell is what a careless rewrite mangles.
            "media_facts": '{"video_uuid": "some-uuid", "frame_count": 6}',
        }
    )
    write_media_index_rows(media_index, frame_from_rows([row]))
    before = {k: v for k, v in read_media_index(media_index)[0].items()}

    # What reverted code sees: the same schema minus the column 7.1 added.
    reverted_columns = [c for c in MEDIA_INDEX_COLUMNS if c != "recipe_hash"]
    frame = frame_from_rows([dict(before)])[reverted_columns]
    frame.to_csv(media_index, index=False)

    after = {k: v for k, v in read_media_index(media_index)[0].items()}
    assert "recipe_hash" not in after, "the round-trip did not model a revert"
    assert after == {k: v for k, v in before.items() if k != "recipe_hash"}
    assert ds.resolve_path(after["abs_path"]).exists(), (
        "the derivative stopped resolving"
    )


def test_a_dataset_with_no_media_raw_refuses_to_transcode(tmp_path: Path) -> None:
    """With one media root the derivative index *is* the originals index.

    The op used to run here and quietly do harm: the back-link appended a
    derivative row into the originals index, the forward link went to the same
    file, and ``route_derivatives`` was then False -- so nothing ever read what
    the encode produced. The refusal is checked before any row is matched, so a
    dataset in this shape fails immediately rather than after an encode.
    """
    base = (tmp_path / "dataset").resolve()
    ds = Dataset(
        manifest_path=base / "dataset.yaml", roots={"media": str(base / "media")}
    )
    ds.ensure_roots()
    ds.save()
    index_path = ds.get_root("media") / "index.csv"
    original = base / "media" / "entry.mp4"
    original.touch()
    row: dict[str, object] = {column: "" for column in MEDIA_INDEX_COLUMNS}
    row.update(
        {
            "name": "entry.mp4",
            "group": "g",
            "sequence": "s",
            "abs_path": ds.relative_to_root(str(original)),
            "video_uuid": "U",
        }
    )
    write_media_index_rows(index_path, frame_from_rows([row]))
    before = index_path.read_bytes()

    with pytest.raises(TranscodeError, match="no media_raw root"):
        _ = run_op(ds, "transcode", TranscodeParams(target="analysis"), scope=GS)

    assert index_path.read_bytes() == before, "the originals index was written to"
    assert not (ds.get_root("media") / "transcode").exists()


def test_the_run_identity_does_not_move_across_entry_sets(
    three_entry_dataset: Dataset,
) -> None:
    """One recipe over two coverages is one run identifier.

    The identifier used to carry the sorted uuids of the sources, and this
    asked whether the sort held. It carries the recipe and nothing else now,
    which is the contract that replaced it: a derivative is addressed by its
    own filename, so widening what one attempt covers must leave the ledger
    key where it is. ``TranscodeOp.scope_dependent = False`` is the
    declaration and this is the measurement behind it.
    """
    from mosaic.core.pipeline.transcode import TranscodeOp

    op = TranscodeOp()
    params = TranscodeParams(target="analysis")

    def identity_over(*entries: tuple[str, str]) -> str:
        scope = three_entry_dataset.resolve_scope(Scope(entries=list(entries)))
        return op.plan_identity(three_entry_dataset, params, scope).run_id

    assert identity_over(("A", "one")) == identity_over(("A", "two"), ("B", "one"))


def test_the_run_identity_carries_the_recipe_verbatim() -> None:
    """Namespaced, not digested a second time.

    A hash over the recipe hash would produce an identifier of the same shape
    and the same length, differing only in that the recipe could no longer be
    read out of it -- so what pins the choice is that the digest appears
    whole, not that the value equals any particular string.
    """
    recipe = transcode_recipe_hash(
        TranscodeParams(target="analysis"),
        ANALYSIS_ENCODING,
        CHROME_149,
        media_thresholds(),
    )
    assert recipe in transcode_run_id(recipe)


def test_the_params_declare_no_coverage() -> None:
    """The recipe hash cannot read an entry, because there is no field to read.

    What a run covers reaches no identifier at all: not the recipe, and not
    ``transcode_run_id``, which is the recipe namespaced. It reaches the ledger
    through the ``runs.target`` column instead. Two scopes therefore write
    derivatives under one recipe hash, and a second scope reuses the first's
    files.
    """
    assert "entries" not in TranscodeParams.model_fields


def test_the_recipe_hash_ignores_the_hardware_permission() -> None:
    thresholds = media_thresholds()
    plain = TranscodeParams(target="analysis")
    hardware = TranscodeParams(target="analysis", allow_hardware=True)
    assert transcode_recipe_hash(plain, ANALYSIS_ENCODING, CHROME_149, thresholds) == (
        transcode_recipe_hash(hardware, ANALYSIS_ENCODING, CHROME_149, thresholds)
    )


def test_the_recipe_hash_separates_the_targets_under_one_encoding() -> None:
    thresholds = media_thresholds()
    analysis = TranscodeParams(target="analysis")
    playback = TranscodeParams(target="playback")
    assert transcode_recipe_hash(
        analysis, ANALYSIS_ENCODING, CHROME_149, thresholds
    ) != transcode_recipe_hash(playback, ANALYSIS_ENCODING, CHROME_149, thresholds)


def test_the_recipe_hash_moves_with_the_encoding_parameters() -> None:
    params = TranscodeParams(target="analysis")
    thresholds = media_thresholds()
    tuned = dataclasses.replace(
        ANALYSIS_ENCODING, quality=ANALYSIS_ENCODING.quality + 1
    )
    assert transcode_recipe_hash(
        params, ANALYSIS_ENCODING, CHROME_149, thresholds
    ) != transcode_recipe_hash(params, tuned, CHROME_149, thresholds)


def test_the_recipe_hash_is_stable_across_processes() -> None:
    # The profile carries frozensets, and json_ready serializes a set without
    # sorting. Two subprocesses under different hash seeds must agree, or the
    # derivative filename changes run to run.
    script = (
        "from mosaic.core.pipeline.transcode import ("
        "TranscodeParams, transcode_recipe_hash)\n"
        "from mosaic.media_probe_config import media_thresholds\n"
        "from mosaic_media import CHROME_149\n"
        "from mosaic_media.transcode import ANALYSIS_ENCODING\n"
        "print(transcode_recipe_hash("
        "TranscodeParams(target='analysis'), "
        "ANALYSIS_ENCODING, CHROME_149, media_thresholds()))\n"
    )
    digests = {
        run_fresh(script, env={**os.environ, "PYTHONHASHSEED": seed})
        for seed in ("0", "1", "random")
    }
    assert len(digests) == 1


def test_transcode_registered_as_media_op():
    from mosaic.core.pipeline.ops import OPS, describe_op

    assert "transcode" in OPS
    info = describe_op("transcode")
    assert info["domain"] == "media"
    assert info["category"] == "transcode"
    assert "params_schema" in info
    schema = TranscodeParams.model_json_schema()
    assert {"target", "allow_hardware"} <= set(schema["properties"])
    assert "entries" not in schema["properties"]


def test_transcode_excluded_from_tracking_listing():
    kinds = {entry["kind"] for entry in list_ops(domain="tracking")}
    assert "transcode" not in kinds
    assert "transcode" in {entry["kind"] for entry in list_ops()}


def test_transcode_resource_class_is_cpu():
    from mosaic.core.pipeline.ops import op_resource_class

    assert op_resource_class("transcode") == "cpu"


def test_transcode_params_reject_unknown_key():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        TranscodeParams.model_validate({"entries": [("", "vid1")], "bogus": 1})


def test_transcode_refuses_a_run_with_no_scope(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    """A transcode with no entries would re-encode a whole corpus.

    The refusal used to come from the params model, which declared a required
    non-empty ``entries``. It comes from the ``scope_takes`` declaration now,
    read by the one checker every op passes through. This drives ``run_op``
    rather than the checker. Only that says the two are wired together.
    """
    ds, _ = _analysis_required_dataset(tmp_path, make_media_dataset)
    from mosaic.core.pipeline.ops import ScopeRefused

    with pytest.raises(ScopeRefused, match="re-encode every video"):
        _ = run_op(ds, "transcode", {"target": "analysis"}, scope=Scope())
    with pytest.raises(ScopeRefused, match="empty entry list"):
        _ = run_op(ds, "transcode", {"target": "analysis"}, scope=Scope(entries=[]))


def test_a_repeated_entry_names_the_entry_not_the_count() -> None:
    """``target`` reads as one entry rather than as a two-entry batch.

    A duplicate names one entry twice rather than covering more, and
    :class:`~mosaic.core.scope.Scope` collapses it. Left standing it would
    transcode that entry twice, and report the pair as a two-entry batch under
    a label a reader would read as covering two entries.
    """
    from mosaic.core.pipeline.transcode import TranscodeOp

    selector = Scope(entries=[("g", "s"), ("g", "s")])
    scope = resolved_scope(selector, ("g", "s"))
    assert TranscodeOp().target(TranscodeParams(target="analysis"), scope) == "g/s"


# Two processes, each linking a different source. Both read the index before
# either writes, so an unserialized writer computes its whole output frame from a
# starting state the other has already moved past.
_LINK_PROBE = """
import sys
from pathlib import Path

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.transcode import set_forward_link

manifest, uuid, barrier = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
ds = Dataset(manifest_path=manifest).load()

barrier.write_text("ready")
while len(list(barrier.parent.glob("*.ready"))) < 2:
    pass
set_forward_link(
    ds, Path(f"{uuid}.mp4"), uuid, f"transcode/{uuid}.r.analysis.mp4", "analysis"
)
"""


def test_two_concurrent_forward_links_both_survive(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    """``set_forward_link`` is a whole-file rewrite, so it needs the lock.

    Two sources of one entry transcoding in parallel is the ordinary case: the op
    links each source after its own iteration, and a queue running two entries at
    once does the same across entries. Each writer reads the whole index, sets one
    cell, and writes the whole index back -- so without serialization the second
    writes a frame that never contained the first's cell, and the link is lost
    with no error on either side. The derivative file survives, unreferenced,
    which is precisely the state the pruner would then read as garbage.
    """
    tmp_path = tmp_path.resolve()
    ds = make_media_dataset(tmp_path)
    index_path = ds.get_root("media_raw") / "index.csv"
    rows: list[dict[str, object]] = []
    for uuid in ("uuid-a", "uuid-b"):
        row: dict[str, object] = {column: "" for column in MEDIA_INDEX_COLUMNS}
        row.update(
            {
                "name": uuid,
                "group": "g",
                "sequence": "s",
                "abs_path": f"media_raw/{uuid}.mp4",
                "video_uuid": uuid,
            }
        )
        rows.append(row)
    write_media_index_rows(index_path, frame_from_rows(rows))

    gate = tmp_path / "gate"
    gate.mkdir()
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                _LINK_PROBE,
                str(ds.manifest_path),
                uuid,
                str(gate / f"{uuid}.ready"),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for uuid in ("uuid-a", "uuid-b")
    ]
    for proc in procs:
        _, err = proc.communicate(timeout=120)
        assert proc.returncode == 0, err.decode()[-800:]

    linked = {
        str(row["video_uuid"]): str(row["analysis_derivative_path"])
        for row in read_media_index(index_path)
    }
    assert linked == {
        "uuid-a": "transcode/uuid-a.r.analysis.mp4",
        "uuid-b": "transcode/uuid-b.r.analysis.mp4",
    }, f"a concurrent forward link was lost: {linked}"


def test_an_unset_encoder_is_not_a_hash_term() -> None:
    """The seam must not re-mint a corpus just by existing.

    ``EncodingParameters.encoder`` is ``None`` for every recipe on disk, meaning
    "choose an AV1 encoder, as this always has". Hashing that ``None`` would
    give every analysis and playback derivative in every dataset a new address,
    to record a decision nobody made.

    Naming one *must* move the digest, though -- it is a different file.
    """
    import dataclasses

    params = TranscodeParams(target="analysis")
    base = transcode_recipe_hash(
        params, ANALYSIS_ENCODING, CHROME_149, media_thresholds()
    )
    named = transcode_recipe_hash(
        params,
        dataclasses.replace(ANALYSIS_ENCODING, encoder="libsvtav1"),
        CHROME_149,
        media_thresholds(),
    )

    assert ANALYSIS_ENCODING.encoder is None, "the shipped default is the seam unset"
    assert base == "49bf3aa578", (
        "the analysis recipe address is on disk in every dataset; adding a "
        "field to EncodingParameters must not move it"
    )
    assert named != base, "an encoder that was actually chosen is a different recipe"


@pytest.mark.usefixtures("on_a_local_disk")
def test_a_transcode_in_a_batch_of_one_is_judged_by_nothing(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds = make_media_dataset((tmp_path / "dataset").resolve())
    source_dir = tmp_path / "raw_src"
    source_dir.mkdir()
    _write_analysis_required_mp4(source_dir / "vfr.mp4")
    group, sequence = _indexed_entry(ds, source_dir)
    in_a_batch(monkeypatch, ATTEMPT)

    _ = run_op(
        ds,
        "transcode",
        TranscodeParams(target="analysis"),
        scope=Scope(entries=[(group, sequence)]),
        execution_id=ATTEMPT,
    )

    assert_judged_by_nothing(ds.base_dir, ATTEMPT)
