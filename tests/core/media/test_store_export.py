"""Tests for the imgstore export op and the tracker-side path it feeds.

The export exists so that a tool which opens a path itself -- T-Rex, SLEAP,
Lightning Pose -- can read a recording mosaic stores as a directory. Two
properties carry the whole design and are asserted hardest here: the export is
frame-for-frame faithful to the store, and registering it does not change what
mosaic's own readers open.
"""

from __future__ import annotations

import time
from typing import override
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic_media import MediaProbeError, probe_media
from mosaic_media.probe.ffprobe import Header, read_header
from mosaic_media.transcode import TranscodeError

from mosaic.core.dataset import Dataset
from mosaic.core.media.facts_columns import media_row_uuid, row_mapping
from mosaic.core.media.imgstore_io import is_imgstore
from mosaic.core.media.video_io import FFmpegVideoWriter, open_frame_reader
from mosaic.core.pipeline.entry_claim import EXPORT_CLAIMS_DIRECTORY
from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.markers import InflightMarker
from mosaic.core.pipeline.media_index import write_media_index_rows
from mosaic.core.pipeline.ops import OpIdentity, ScopeRefused, run_op
from mosaic.core.pipeline.progress import ProgressCallback
from mosaic.core.media.store_rate import STORE_RATE_TOLERANCE, store_rate_mismatch
from mosaic.core.pipeline import store_encode, store_export, stream_copy
from mosaic.core.pipeline.stream_copy import (
    coded_frame_count,
    copy_time_base,
    restamp_expression,
    stream_timescale,
)
from mosaic.core.scope import Scope
from mosaic.core.pipeline.tracking_roots import ToolCodecError
from mosaic.core.pipeline.store_export import (
    EXPORT_TARGET,
    StoreExportOp,
    StoreExportParams,
    copyable_chunks,
    entry_stores,
    export_codec,
    export_recipe_hash,
    export_run_id,
)
from mosaic.tracking.common.scope import TrackerWorkItem
from mosaic.tracking.common.tool_input import (
    DecodeProbe,
    StoreExportMissingError,
    resolve_tool_input,
)

from tests.helpers import (
    assert_judged_by_nothing,
    execution_id,
    in_a_batch,
    DIVISION_CREATED_UTC,
    GatedSeam,
    hold_first_call,
    MakeStore,
    export_claim,
    holder_on_disk,
    PhaseLines,
    observed,
    read_frame_code,
    renewed_while_silent,
    run_overlapping,
    taken_by_another_process,
    store_dataset,
    video_store_maker,
    write_division_rows,
)

# Only the fixtures that write real stores need the imgstore package. None of the
# imports above loads it, so the skip can follow them.
pytest.importorskip("imgstore")

# The lowest AV1 CRF, so a frame comes back close enough to its source that the
# per-frame tag is still readable. Frames are written with ``fill=True`` for the
# same reason: this writer encodes 4:2:0, whose chroma planes are subsampled 2x2,
# so a one-pixel tag on an otherwise black frame does not survive the round trip
# at any quality. Uniform frames do, which keeps the assertion about the export's
# ordering rather than about the encoder's fidelity.
_LOSSLESS = 0

ATTEMPT = execution_id(62)


def _kind(error: BaseException) -> str:
    """The kind that the command line reports for *error*."""
    assert isinstance(error, ClassifiedError)
    return error.error_kind


def _store_dataset(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    *,
    cameras: list[str] | None = None,
    nframes: int = 12,
    chunksize: int = 5,
    fmt: str = "npy",
) -> tuple[Dataset, str, str]:
    """A dataset holding one indexed store per camera, and its (group, sequence)."""
    ds = store_dataset(
        tmp_path,
        make_media_dataset,
        make_imgstore,
        cameras=cameras or [""],
        nframes=nframes,
        chunksize=chunksize,
        fill=True,
        fmt=fmt,
    )
    row = _originals(ds).iloc[0]
    return ds, str(row["group"]), str(row["sequence"])


def _export(
    ds: Dataset,
    group: str,
    sequence: str,
    camera: str | None = None,
    *,
    overwrite: bool = False,
    progress_callback: ProgressCallback | None = None,
) -> None:
    """Export one entry, or one camera of it when *camera* names one.

    The camera is part of the entry key rather than a field beside it. A
    triple names one camera, and a pair names every camera of the entry.
    """
    selector = (
        Scope(entries=[(group, sequence, camera)])
        if camera is not None
        else Scope(entries=[(group, sequence)])
    )
    _ = run_op(
        ds,
        "export-store",
        StoreExportParams(av1_crf=_LOSSLESS),
        scope=selector,
        overwrite=overwrite,
        progress_callback=progress_callback,
    )


def _exports(ds: Dataset) -> list[Path]:
    root = ds.get_root("media") / "transcode"
    return sorted(root.glob("*.mp4")) if root.is_dir() else []


def _read_all(path: Path) -> list[np.ndarray]:
    with open_frame_reader(path, target="raw") as reader:
        return [frame for _, frame in reader]


def _tags(frames: list[np.ndarray]) -> list[float]:
    """One representative value per frame, robust to a lossy round trip."""
    return [float(np.median(frame)) for frame in frames]


def _originals(ds: Dataset) -> pd.DataFrame:
    """The originals index, read as text so an empty cell stays an empty string."""
    return pd.read_csv(ds.get_root("media_raw") / "index.csv", dtype=str).fillna("")


def test_an_export_reproduces_every_store_frame_in_order(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """The property the whole op exists for: exported frame i is store frame i."""
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, make_imgstore, nframes=12, chunksize=5
    )
    _export(ds, group, sequence)

    exports = _exports(ds)
    assert len(exports) == 1

    # Compared against what mosaic reads from the *store*, not against the
    # fixture's internals: the claim is that the two read the same frames in the
    # same order, which is exactly what a tracker comparing tables from both
    # relies on. Crossing chunk 0 -> 1 -> 2 (chunksize 5 over 12 frames) is part
    # of what this covers.
    stored = _tags(_read_all(ds.resolve_media(group, sequence).paths[0]))
    exported = _tags(_read_all(exports[0]))
    assert len(exported) == len(stored) == 12
    assert len(set(stored)) == 12, "the fixture's frames must be distinguishable"
    # A tolerance, because the encode is lossy: the assertion is that frame i
    # came back as frame i, not that the codec is bit-exact.
    assert exported == pytest.approx(stored, abs=3.0)


def test_an_export_does_not_change_what_mosaic_reads(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """Routing stays inert, so the native store read path keeps being exercised.

    This is the regression that protects every in-process consumer -- most
    visibly the Ultralytics tracker, which reads a store directly and would
    silently start reading an mp4 instead if an export changed routing.
    """
    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_imgstore)
    before = ds.resolve_media(group, sequence).paths
    _export(ds, group, sequence)
    after = ds.resolve_media(group, sequence).paths

    assert after == before
    assert after[0].is_dir(), "a store must still resolve to its directory"


def test_an_export_registers_both_links(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """A back-link row under ``media`` and a forward link on the store's row."""
    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_imgstore)
    _export(ds, group, sequence)
    export = _exports(ds)[0]

    store_row = _originals(ds).iloc[0]
    assert store_row["analysis_derivative_path"] == f"transcode/{export.name}"
    assert store_row["playback_derivative_path"] == "", (
        "an export claims the analysis link, and transcode writes the playback file"
    )

    derivatives = pd.read_csv(ds.get_root("media") / "index.csv", dtype=str).fillna("")
    assert len(derivatives) == 1
    derivative = derivatives.iloc[0]
    assert derivative["source_video_uuid"] == store_row["video_uuid"]
    assert derivative["group"] == group
    assert derivative["sequence"] == sequence
    assert derivative["recipe_hash"]


def test_an_export_records_the_encoder_it_wrote_with(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """An export that encodes names its encoder on the derivative row.

    A raw store has no stream to copy, so this one is genuinely encoded. Nothing
    else on the row carries the encoder: ``codec`` is a measured fact and reads
    ``"av1"`` whichever encoder produced it.
    """
    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_imgstore)
    _export(ds, group, sequence)

    derivatives = pd.read_csv(ds.get_root("media") / "index.csv", dtype=str).fillna("")
    assert derivatives.iloc[0]["encoder"] == "libsvtav1"
    assert derivatives.iloc[0]["codec"] == "av1"


def test_a_second_export_reuses_the_first(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """The recipe-addressed name plus the forward link gate the re-encode."""
    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_imgstore)
    _export(ds, group, sequence)
    export = _exports(ds)[0]
    stamp = export.stat().st_mtime_ns

    _export(ds, group, sequence)

    assert _exports(ds) == [export]
    assert export.stat().st_mtime_ns == stamp, "the export was re-encoded"


def test_overwrite_forces_a_re_export(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An export already on disk is rebuilt rather than reused.

    Counted at ``write_export``, the call that decodes and re-encodes every
    frame. A reused store never calls it. The count is therefore zero for a
    reuse, and the file still being on disk cannot satisfy it.
    """
    import mosaic.core.pipeline.store_export as store_export_module

    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_imgstore)
    _export(ds, group, sequence)

    written: list[Path] = []

    def counted(
        store: Path,
        dest: Path,
        *args: object,
        real: Callable[..., object] = store_export_module.write_export,
        **kwargs: object,
    ) -> object:
        """Record the destination, then export it for real.

        *real* is bound as a default so it keeps the open callable type this
        wrapper forwards to. Read as a module attribute it narrows back to the
        concrete signature, which a ``*args`` forward cannot satisfy.
        """
        written.append(dest)
        return real(store, dest, *args, **kwargs)

    monkeypatch.setattr(store_export_module, "write_export", counted)

    _export(ds, group, sequence)
    assert written == [], "the reuse gate must skip a store already linked"

    _export(ds, group, sequence, overwrite=True)
    assert len(written) == 1, "overwrite must re-export the store it would reuse"


def test_two_entries_are_refused_naming_both(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """One export covers one entry, and the refusal says which two were given.

    The arity used to be a singular ``entry`` field, which a caller
    could only satisfy one way. It is the ``scope_takes`` declaration now, and
    one shared checker raises for every op that states an arity.
    """
    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_imgstore)

    with pytest.raises(ScopeRefused, match="covers one entry") as caught:
        _ = run_op(
            ds,
            "export-store",
            StoreExportParams(),
            scope=Scope(entries=[(group, sequence), ("other", "entry")]),
        )

    message = str(caught.value)
    assert sequence in message and "entry" in message


def test_a_camera_triple_exports_that_camera_and_a_pair_exports_every_one(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """The camera is part of the entry key, and a pair means every camera.

    Both halves in one test, because the pair's meaning is only visible beside
    the triple's. A triple that exported everything would pass a test that
    asserted the pair alone.
    """
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, make_imgstore, cameras=["CAMA", "CAMB"]
    )

    _export(ds, group, sequence, camera="CAMA")
    assert len(_exports(ds)) == 1, "a triple exports the one camera it names"

    _export(ds, group, sequence)
    assert len(_exports(ds)) == 2, "a pair exports every camera of the entry"


def test_two_triples_of_one_entry_export_both_named_cameras(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """Two cameras of one entry are one entry to the arity check and two stores.

    The case the ``Scope.cameras`` set exists for, and the one an
    implementation reading a single camera would get wrong: it passes
    ``exactly-one`` because the check counts pairs, and it exports both.
    """
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, make_imgstore, cameras=["CAMA", "CAMB", "CAMC"]
    )

    _ = run_op(
        ds,
        "export-store",
        StoreExportParams(av1_crf=_LOSSLESS),
        scope=Scope(entries=[(group, sequence, "CAMA"), (group, sequence, "CAMB")]),
    )

    assert len(_exports(ds)) == 2, "both named cameras, and not the third"


def test_a_camera_the_entry_does_not_have_is_named_as_such(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """A mistyped camera reads as a mistyped camera, not as a plain video.

    Both failures reach one empty store list. The message has to tell them
    apart, or a caller who typed CAMZ goes looking at the media type.
    """
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, make_imgstore, cameras=["CAMA", "CAMB"]
    )

    with pytest.raises(
        TranscodeError, match="no imgstore is recorded under camera"
    ) as caught:
        _export(ds, group, sequence, camera="CAMZ")
    assert _kind(caught.value) == "not_found"


def test_an_entrys_stores_are_listed_by_camera_without_a_refusal(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """A planner reads every store of an entry, and a camera set narrows them.

    A camera the entry lacks lists nothing, where an export refuses it.
    """
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, make_imgstore, cameras=["CAMA", "CAMB"]
    )

    stores = entry_stores(ds, group, sequence)

    assert sorted(str(row_mapping(store.row)["camera"]) for store in stores) == [
        "CAMA",
        "CAMB",
    ]
    assert all(is_imgstore(store.path) for store in stores)
    assert all(store.window is None for store in stores)
    assert all(media_row_uuid(row_mapping(store.row)) for store in stores)
    (only,) = entry_stores(ds, group, sequence, frozenset({"CAMB"}))
    assert row_mapping(only.row)["camera"] == "CAMB"
    assert entry_stores(ds, group, sequence, frozenset({"CAMZ"})) == []


def test_an_entry_of_plain_video_lists_no_store(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    write_cfr_mp4: Callable[..., None],
) -> None:
    ds = make_media_dataset((tmp_path / "dataset").resolve())
    source = ds.get_root("media_raw") / "plain" / "clip.mp4"
    write_cfr_mp4(source)
    ds.index_media([source.parent])
    row = _originals(ds).iloc[0]

    assert entry_stores(ds, str(row["group"]), str(row["sequence"])) == []


@pytest.mark.parametrize(("chunks", "codec"), [("video", "h264"), ("raw", "av1")])
def test_the_export_codec_is_the_codec_an_export_is_written_in(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    chunks: str,
    codec: str,
) -> None:
    """Named before the export exists, as the codec that the export is written in.

    A copy keeps the chunks' codec, and an encode is AV1.
    """
    make_store = video_store_maker([5, 5, 2]) if chunks == "video" else make_imgstore
    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_store)
    (store,) = entry_stores(ds, group, sequence)

    assert export_codec(store.path) == codec
    _export(ds, group, sequence)
    assert probe_media(_exports(ds)[0]).codec_name == codec


def test_each_camera_of_a_recording_exports_separately(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """Two synced cameras are one sequence, and each store gets its own export.

    The filenames are keyed on each store's own ``video_uuid``, so they cannot
    collide even though the two rows share a (group, sequence).
    """
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, make_imgstore, cameras=["CAMA", "CAMB"]
    )
    originals = _originals(ds)
    assert set(originals["camera"]) == {"CAMA", "CAMB"}
    assert originals["sequence"].nunique() == 1

    _export(ds, group, sequence)

    assert len(_exports(ds)) == 2
    links = set(_originals(ds)["analysis_derivative_path"])
    assert len(links) == 2, "each camera links to its own export"


def test_exporting_one_camera_leaves_the_other_unexported(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """``camera`` selects, and selecting does not rename what it does export."""
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, make_imgstore, cameras=["CAMA", "CAMB"]
    )
    _export(ds, group, sequence, camera="CAMA")

    assert len(_exports(ds)) == 1
    rows = _originals(ds)
    linked = rows[rows["analysis_derivative_path"] != ""]
    assert list(linked["camera"]) == ["CAMA"]

    # camera is excluded from the recipe, so exporting the rest afterwards must
    # leave the first camera's file exactly where it already is.
    first = _exports(ds)[0]
    _export(ds, group, sequence)
    assert first in _exports(ds)
    assert len(_exports(ds)) == 2


def test_the_recipe_ignores_scope_and_tracks_the_encode() -> None:
    """No coverage field to reach the recipe hash, and an encode knob in it.

    The coverage used to be two params fields marked ``HASH_EXCLUDE``. It is
    an argument to the run now. The recipe therefore cannot read it at all,
    and neither can ``export_run_id``, which is the recipe namespaced. What a
    run covered reaches the ledger through the ``runs.target`` column.
    """
    declared = set(StoreExportParams.model_fields)
    assert not declared & {"entry", "entries", "camera", "cameras"}
    base = StoreExportParams()
    assert export_recipe_hash(base) != export_recipe_hash(
        StoreExportParams(av1_crf=_LOSSLESS)
    )


def test_two_single_entry_scopes_name_one_run(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """One recipe over two entries is one run identifier.

    ``StoreExportOp.scope_dependent = False`` is the declaration and this is
    the measurement behind it.

    It lives here rather than in the shared gate in
    ``tests/core/pipeline/test_op_scope_declaration.py`` because that gate's
    dataset holds plain videos. Every scope this op admits is refused there
    before an identity exists, and a refusal is not a deferral the gate can
    record as a skip, so a store dataset is the only place the question can be
    asked.

    Two single-entry scopes, because ``scope_takes = "exactly-one"`` admits no
    wider one. That is the sharper question anyway: an identity that moved
    with *which* store was named would survive a comparison against a wider
    scope.
    """
    ds = make_media_dataset((tmp_path / "dataset").resolve())
    search = ds.get_root("media_raw") / "recordings"
    search.mkdir(parents=True, exist_ok=True)
    for name in ("first", "second"):
        _ = make_imgstore(name=name, parent=search, fill=True)
    ds.index_media([search])
    entries = [
        (str(row["group"]), str(row["sequence"]))
        for _, row in _originals(ds).iterrows()
    ]
    assert len(entries) == 2, "the two stores were not indexed as two entries"

    op = StoreExportOp()
    params = StoreExportParams()

    def identity_over(entry: tuple[str, str]) -> OpIdentity:
        scope = ds.resolve_scope(Scope(entries=[entry]))
        return op.plan_identity(ds, params, scope)

    # The whole record, not its run_id: a second field free to move with the
    # scope mints one artifact address for two coverages just as a run_id does.
    assert identity_over(entries[0]) == identity_over(entries[1])


def test_a_plan_refuses_an_entry_with_no_store(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    write_cfr_mp4: Callable[..., None],
    requires_ffmpeg: None,
) -> None:
    """Asking what an export would be called refuses what it cannot export.

    The refusal is the reason ``plan_identity`` reads the scope at all now
    that the store identities have left the identifier. A plan is where a
    corpus that cannot be exported should be refused: without this, a preview
    reports a run identifier for an entry holding no store, and the refusal
    arrives only once the submission does.
    """
    ds = make_media_dataset((tmp_path / "dataset").resolve())
    source = ds.get_root("media_raw") / "plain" / "clip.mp4"
    write_cfr_mp4(source)
    ds.index_media([source.parent])
    row = _originals(ds).iloc[0]
    scope = ds.resolve_scope(Scope(entries=[(str(row["group"]), str(row["sequence"]))]))

    with pytest.raises(TranscodeError, match="no imgstore rows") as caught:
        _ = StoreExportOp().plan_identity(ds, StoreExportParams(), scope)
    assert _kind(caught.value) == "conflict"
    del requires_ffmpeg


def test_a_plan_refuses_a_store_without_a_video_uuid(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """An export is named by its store's ``video_uuid``, which a re-probe records."""
    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_imgstore)
    originals = _originals(ds)
    originals["video_uuid"] = ""
    write_media_index_rows(ds.get_root("media_raw") / "index.csv", originals)
    scope = ds.resolve_scope(Scope(entries=[(group, sequence)]))

    with pytest.raises(TranscodeError, match="does not record a video_uuid") as caught:
        _ = StoreExportOp().plan_identity(ds, StoreExportParams(), scope)
    assert _kind(caught.value) == "conflict"


def test_the_run_identity_carries_the_recipe_verbatim() -> None:
    """Namespaced, not digested a second time.

    A hash over the recipe hash would produce an identifier of the same shape
    and the same length, differing only in that the recipe could no longer be
    read out of it -- so what pins the choice is that the digest appears
    whole, not that the value equals any particular string.
    """
    params = StoreExportParams()
    assert export_recipe_hash(params) in export_run_id(params)


def test_the_label_names_the_cameras_the_scope_named(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """``runs.target`` is where a one-camera export differs from a whole one.

    The cameras narrow what is encoded and reach no identifier, so the ledger
    label is the only place the two attempts read differently.
    """
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, make_imgstore, cameras=["CAMA", "CAMB"]
    )
    op = StoreExportOp()
    params = StoreExportParams()

    def label_over(selector: Scope) -> str:
        return op.target(params, ds.resolve_scope(selector))

    assert label_over(Scope(entries=[(group, sequence)])) == f"{group}/{sequence}"
    assert (
        label_over(Scope(entries=[(group, sequence, "CAMA")]))
        == f"{group}/{sequence}[CAMA]"
    )


def test_a_plain_video_is_refused_rather_than_exported(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    write_cfr_mp4: Callable[..., None],
    requires_ffmpeg: None,
) -> None:
    """An entry with nothing to export errors rather than re-encoding a video.

    A plain video is already the thing a tool can open, so exporting one would be
    a pointless re-encode -- and, worse, would register a derivative that makes
    the original look like it needed one.
    """
    ds = make_media_dataset((tmp_path / "dataset").resolve())
    source = ds.get_root("media_raw") / "plain" / "clip.mp4"
    write_cfr_mp4(source)
    ds.index_media([source.parent])
    row = _originals(ds).iloc[0]

    with pytest.raises(TranscodeError, match="no imgstore rows") as caught:
        _export(ds, str(row["group"]), str(row["sequence"]))
    assert _kind(caught.value) == "conflict"
    del requires_ffmpeg


# --- the tracker-side boundary -------------------------------------------


def _work_item(ds: Dataset, group: str, sequence: str) -> TrackerWorkItem:
    resolved = ds.resolve_media(group, sequence)
    return TrackerWorkItem(
        group=group,
        sequence=sequence,
        key=sequence,
        video_paths=(resolved.paths[0],),
        source_facts=(resolved.facts[0],),
    )


def test_a_tool_input_resolves_a_store_to_its_export(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_imgstore)
    _export(ds, group, sequence)

    resolved = resolve_tool_input(ds, _work_item(ds, group, sequence), kind="trex")
    assert resolved == _exports(ds)[0]
    assert resolved.is_file()


def test_a_tool_input_without_an_export_names_the_command(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """The failure has to tell the user what to run, not just that it failed."""
    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_imgstore)
    with pytest.raises(StoreExportMissingError, match="export-store"):
        resolve_tool_input(ds, _work_item(ds, group, sequence), kind="trex")


def test_a_tool_input_passes_a_plain_video_through(
    scenario_dataset_with_media: Dataset,
) -> None:
    """A video file is handed to the tool untouched -- no export, no lookup."""
    ds = scenario_dataset_with_media
    rows = pd.read_csv(
        ds.get_root(ds.resolve_media_root()) / "index.csv", dtype=str
    ).fillna("")
    row = rows.iloc[0]
    item = _work_item(ds, str(row["group"]), str(row["sequence"]))
    assert resolve_tool_input(ds, item, kind="trex") == item.video_path


def test_a_tool_input_reports_a_link_whose_file_is_gone(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """A deleted export is a distinct failure from one that never existed."""
    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_imgstore)
    _export(ds, group, sequence)
    _exports(ds)[0].unlink()

    with pytest.raises(StoreExportMissingError, match="does not exist"):
        resolve_tool_input(ds, _work_item(ds, group, sequence), kind="trex")


def test_a_pruned_export_is_asked_for_again_and_re_exports(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """Deleting a current export leaves the store as it was before the export."""
    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_imgstore)
    entry = Scope(entries=[(group, sequence)])
    # The default parameters: an export under another `av1_crf` is not current.
    _ = run_op(ds, "export-store", StoreExportParams(), scope=entry)
    export = _exports(ds)[0]

    report = ds.prune_exports(apply=True, min_age_hours=0.0)

    assert report.files_deleted == [export.resolve()]
    assert _originals(ds).iloc[0]["analysis_derivative_path"] == ""
    assert pd.read_csv(ds.get_root("media") / "index.csv").empty
    with pytest.raises(StoreExportMissingError, match="export-store"):
        _ = resolve_tool_input(ds, _work_item(ds, group, sequence), kind="trex")

    _ = run_op(ds, "export-store", StoreExportParams(), scope=entry)
    assert (
        resolve_tool_input(ds, _work_item(ds, group, sequence), kind="trex") == export
    )


def test_the_export_target_is_the_analysis_link() -> None:
    """Pinned: the column an export claims is what routing and pruning read."""
    assert EXPORT_TARGET == "analysis"


# --- a store the recorder already wrote as video ---------------------------


def test_a_video_store_is_copied_and_not_re_encoded(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    """The store that made this op worth fixing.

    A Motif store's chunks are already H.264. Decoding every frame and encoding
    it again is slower, larger, lossy, and -- while this op wrote AV1 -- made a
    file the tools it exists to feed could not open. Measured on a real
    20,000-frame store: 0.30 s copied against about 140 s re-encoded.

    ``encoder`` is empty, which is what that column already means for a copy
    remux: nothing encoded.
    """
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, video_store_maker([5, 5, 2])
    )
    _export(ds, group, sequence)

    derivatives = pd.read_csv(ds.get_root("media") / "index.csv", dtype=str).fillna("")
    assert derivatives.iloc[0]["encoder"] == "", "a copy encodes nothing"
    assert derivatives.iloc[0]["codec"] == "h264", "the recorder's own stream"


def test_a_copied_export_holds_every_frame_on_a_uniform_timeline(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    """Frame-exact against the store's own index, and seekable.

    The count comes from the store's ``.npz`` indexes, not from a probe: the
    export is addressed by store ``frame_index``, so a copy that dropped one
    would misaddress every frame after it.
    """
    frames = 12
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, video_store_maker([5, 5, 2])
    )
    _export(ds, group, sequence)

    measured = probe_media(_exports(ds)[0])
    assert coded_frame_count(_exports(ds)[0]) == frames
    assert measured.max_timestamp_gap_frame_periods <= 1.5


def test_a_copy_is_stamped_at_the_store_rate_rather_than_the_chunk_rate(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    """Motif declares 25 fps on the chunks of a store recorded at another rate.

    The store's frame times record 20 fps. A tool that reads the copy at 25 fps
    times every frame 20 percent early, and a table converted with that rate is
    stretched by as much.
    """
    ds, group, sequence = _store_dataset(
        tmp_path,
        make_media_dataset,
        video_store_maker([5, 5, 2], fps=20.0, container_fps=25.0),
    )
    _export(ds, group, sequence)

    (export,) = _exports(ds)
    measured = probe_media(export)
    assert measured.fps == pytest.approx(20.0, rel=STORE_RATE_TOLERANCE)
    assert measured.duration == pytest.approx(0.6, rel=1e-3)
    assert coded_frame_count(export) == 12
    assert [read_frame_code(frame) for frame in _read_all(export)] == list(range(12))


def test_a_rate_the_chunk_ticks_do_not_divide_is_kept(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    """A 29.97 fps store on chunks that count 1/12800 s exports at 29.97 fps.

    A frame lasts 427.09 of those ticks, and a copy stamped in them rounds every
    frame to 427.
    """
    rate = 30000 / 1001
    ds, group, sequence = _store_dataset(
        tmp_path,
        make_media_dataset,
        video_store_maker([5, 5, 2], fps=rate, container_fps=25.0),
    )
    store = ds.resolve_media(group, sequence).paths[0]
    assert stream_timescale(store / "000000.mp4") == 12800, "the fixture premise"

    _export(ds, group, sequence)

    (export,) = _exports(ds)
    assert store_rate_mismatch([rate, probe_media(export).fps]) is None
    assert coded_frame_count(export) == 12


def test_a_copy_off_the_store_rate_is_refused(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy stamped at its chunks' rate is refused, and the export is not written.

    Each frame keeps its presentation frame. The copy presents every frame at a
    distinct timestamp, 25 to the second.
    """
    ds, group, sequence = _store_dataset(
        tmp_path,
        make_media_dataset,
        video_store_maker([5, 5, 2], fps=20.0, container_fps=25.0),
    )

    def chunk_rate(
        *, timescale: int, fps: float, origin: int, out_fps: float | None = None
    ) -> str:
        del out_fps
        return restamp_expression(
            timescale=timescale, fps=fps, origin=origin, out_fps=fps
        )

    monkeypatch.setattr(store_export, "restamp_expression", chunk_rate)

    with pytest.raises(TranscodeError, match="measures 25 fps"):
        _export(ds, group, sequence)
    assert _exports(ds) == []


def test_a_copy_with_two_frames_on_one_timestamp_is_refused(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy that presents frames 0 and 1 at one timestamp is not written.

    It contains every coded frame and measures the store's rate. A tool that seeks
    by timestamp reads one frame for the two.
    """
    ds, group, sequence = _store_dataset(
        tmp_path,
        make_media_dataset,
        video_store_maker([5, 5, 2], fps=20.0, container_fps=25.0),
    )

    def first_two_frames_collide(
        *, timescale: int, fps: float, origin: int, out_fps: float | None = None
    ) -> str:
        expression = restamp_expression(
            timescale=timescale, fps=fps, origin=origin, out_fps=out_fps
        )
        frame = f"round(PTS*TB*{fps!r})"
        # Frame 0 is presented as frame 1. A comma would end the filter's option.
        return expression.replace(f":pts={frame}", f":pts=(abs({frame}-0.5)+0.5)")

    monkeypatch.setattr(store_export, "restamp_expression", first_two_frames_collide)

    with pytest.raises(TranscodeError, match="12 frames at 11 distinct timestamps"):
        _export(ds, group, sequence)
    assert _exports(ds) == []


def test_a_copy_that_skips_a_frame_period_is_refused(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A copy that presents frames 6 to 11 one period late is not written.

    Every frame is at a distinct timestamp. Over a long store, one skipped period
    moves the measured rate by less than the store tolerance, and every frame after
    the gap is presented one period late.
    """
    ds, group, sequence = _store_dataset(
        tmp_path,
        make_media_dataset,
        video_store_maker([5, 5, 2], fps=20.0, container_fps=25.0),
    )

    def frames_after_five_shift(
        *, timescale: int, fps: float, origin: int, out_fps: float | None = None
    ) -> str:
        expression = restamp_expression(
            timescale=timescale, fps=fps, origin=origin, out_fps=out_fps
        )
        frame = f"round(PTS*TB*{fps!r})"
        # (x + abs(x)) / (2x) is 1 above frame 5.5 and 0 below it. A comma would
        # end the filter's option.
        step = f"(({frame}-5.5)+abs({frame}-5.5))/(2*({frame}-5.5))"
        return expression.replace(f":pts={frame}", f":pts=({frame}+{step})")

    monkeypatch.setattr(store_export, "restamp_expression", frames_after_five_shift)

    with pytest.raises(TranscodeError, match="frame periods apart"):
        _export(ds, group, sequence)
    assert _exports(ds) == []


def test_a_rate_below_one_frame_per_second_is_kept(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    """A time-lapse store at 0.5003 fps exports at 0.5003 fps.

    A time base of 500 ticks per second, 1000 to a frame, states the rate as
    0.5 fps, 6e-4 of it away.
    """
    rate = 0.5003
    ds, group, sequence = _store_dataset(
        tmp_path,
        make_media_dataset,
        video_store_maker([5, 5, 2], fps=rate, container_fps=25.0),
    )
    _export(ds, group, sequence)

    (export,) = _exports(ds)
    assert store_rate_mismatch([rate, probe_media(export).fps]) is None
    assert coded_frame_count(export) == 12


@pytest.mark.parametrize("rate", [0.001, 0.5003, 1.0, 7.3, 20.0, 30000 / 1001, 240.0])
def test_a_copy_time_base_states_its_rate_within_a_twentieth_of_the_tolerance(
    rate: float,
) -> None:
    """The copy's time base states every rate to 2.5e-5 of itself or closer."""
    time_base = copy_time_base(rate)
    stated = time_base.ticks_per_second / time_base.ticks_per_frame
    assert abs(stated - rate) / rate <= STORE_RATE_TOLERANCE / 20


@pytest.mark.parametrize("prescales", [True, False])
def test_a_restamp_sets_prescale_only_where_the_ffmpeg_has_it(
    prescales: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ffmpeg 8.1 and later rescale a ``setts`` result into its time base.

    With ``prescale`` set they hand the expressions timestamps in that time base
    and write the results as given, as ffmpeg 8.0 and earlier do without the
    option. A frame read from ``PTS*TB`` is the same number under either.
    """
    monkeypatch.setattr(stream_copy, "setts_prescales", lambda: prescales)

    expression = restamp_expression(timescale=12800, fps=25.0, origin=0, out_fps=4.0)

    assert ":pts=round(PTS*TB*25.0)*5000" in expression
    assert expression.endswith(":prescale=1") is prescales


def test_a_store_whose_frame_times_give_no_rate_is_not_exported(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    """A store whose frames are all stamped at one time has no rate to stamp at."""
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, video_store_maker([5, 5, 2])
    )
    store = ds.resolve_media(group, sequence).paths[0]
    for index in sorted(store.glob("*.npz")):
        with np.load(index) as arrays:
            numbers = arrays["frame_number"]
        np.savez(index, frame_number=numbers, frame_time=np.zeros(len(numbers)))

    with pytest.raises(TranscodeError, match="do not give a frame rate"):
        _export(ds, group, sequence)
    assert _exports(ds) == []


def test_a_chunk_that_declares_no_rate_is_not_copied(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The copy counts a chunk's timestamps in frames of the rate that it declares."""
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, video_store_maker([5, 5, 2])
    )

    def no_declared_rate(path: Path) -> Header:
        return replace(read_header(path), declared_fps=0.0)

    monkeypatch.setattr(store_export, "read_header", no_declared_rate)

    with pytest.raises(TranscodeError, match="does not declare a frame rate"):
        _export(ds, group, sequence)
    assert _exports(ds) == []


def test_a_chunk_header_that_stops_reading_is_named(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A first chunk whose header reads for the codec and then fails is named."""
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, video_store_maker([5, 5, 2])
    )

    def unreadable(path: Path) -> Header:
        message = f"reading the header of {path}: ffprobe exited 1"
        raise MediaProbeError(message)

    monkeypatch.setattr(store_export, "read_header", unreadable)

    with pytest.raises(
        TranscodeError, match="header of chunk 000000.mp4 does not read"
    ):
        _export(ds, group, sequence)
    assert _exports(ds) == []


def test_a_raw_store_is_still_encoded(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
) -> None:
    """A store with no stream to copy has to be encoded, and says so.

    The npy format holds raw arrays: there are no packets to concatenate, so the
    fast path cannot apply and the slow one must remain.
    """
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, make_imgstore, fmt="npy"
    )
    store = next((ds.get_root("media_raw") / "recordings").iterdir())

    assert copyable_chunks(store) == [], "raw arrays are not a stream"

    _export(ds, group, sequence)
    derivatives = pd.read_csv(ds.get_root("media") / "index.csv", dtype=str).fillna("")
    assert derivatives.iloc[0]["encoder"] == "libsvtav1"


def test_a_tool_that_cannot_decode_the_export_is_refused_by_name(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Refuse the export for a tool whose environment fails to decode it.

    A raw store does not contain a stream to copy, and its export is encoded in
    AV1. SLEAP does not declare AV1 and is tested in its environment first, which
    here fails the test, as an OpenCV without dav1d does. A reader without a
    decoder returns zero frames and exits 0, and SLEAP would write a `.slp` without
    a labeled frame, recorded as a success. Lightning Pose declares that it never
    reads AV1, which the reader of DALI decodes on no GPU, and is refused untested.

    TREx and Ultralytics declare AV1 and are handed the file untested.
    """
    from mosaic.tracking.litpose.run import LITPOSE_ENV
    from mosaic.tracking.sleap.run import SLEAP_ENV

    from tests.helpers import install_fake_tool_python

    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, make_imgstore, fmt="npy"
    )
    _export(ds, group, sequence)
    item = _work_item(ds, group, sequence)
    assert probe_media(_exports(ds)[0]).codec_name == "av1", "the fixture premise"
    sleap_failure = "sleap_io could not read frame 0: IndexError: Failed to read"
    litpose_failure = "DALI could not read a frame: RuntimeError: Unhandled codec 225"
    sleap_python = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "sleap", exit_code=1, output=sleap_failure
    )
    litpose_python = install_fake_tool_python(
        monkeypatch,
        LITPOSE_ENV,
        tmp_path / "litpose",
        exit_code=1,
        output=litpose_failure,
    )

    with pytest.raises(ToolCodecError, match="OpenCV") as sleap_refused:
        _ = resolve_tool_input(
            ds, item, kind="sleap", decode_probe=DecodeProbe(SLEAP_ENV)
        )
    assert sleap_failure in str(sleap_refused.value)
    with pytest.raises(ToolCodecError, match="fn.readers.video") as litpose_refused:
        _ = resolve_tool_input(
            ds, item, kind="litpose", decode_probe=DecodeProbe(LITPOSE_ENV)
        )
    assert "decodes av1 in no environment" in str(litpose_refused.value)
    handed = str(_exports(ds)[0])
    assert sleap_python.calls() == [("-c", handed)]
    assert litpose_python.calls() == [], "Lightning Pose reads AV1 on no GPU"

    for reads_av1 in ("trex", "ultralytics", "infer-pose"):
        assert resolve_tool_input(ds, item, kind=reads_av1) == _exports(ds)[0], (
            f"{reads_av1} decodes AV1 and must not be refused"
        )


def test_an_operator_can_vouch_for_a_codec_the_declaration_refuses(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The refusal is an inference about a decoder mosaic does not own.

    Someone who has put a dav1d-linked OpenCV in their SLEAP environment is
    right, and should not have to re-encode a corpus to prove it. The variable
    only ever widens the set, so it cannot turn a working run into a broken one.
    """
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, make_imgstore, fmt="npy"
    )
    _export(ds, group, sequence)
    item = _work_item(ds, group, sequence)

    monkeypatch.setenv("MOSAIC_ALLOW_TOOL_CODECS", "av1")

    assert resolve_tool_input(ds, item, kind="sleap") == _exports(ds)[0]


def test_each_division_of_a_store_exports_its_window_under_its_uid(
    tmp_path: Path, make_media_dataset: Callable[[Path], Dataset]
) -> None:
    """Chunks 0-1 and 2-3 of a 4 fps store each export alone, at the store's rate.

    Exported frame *i* of a division is frame *i* of its window, and the export's
    file name is the division's ``video_uuid``.
    """
    ds = store_dataset(
        tmp_path,
        make_media_dataset,
        video_store_maker(
            [5, 5, 5, 5, 2],
            fps=4.0,
            container_fps=25.0,
            created_utc=DIVISION_CREATED_UTC,
        ),
    )
    store = ds.get_root("media_raw") / "recordings" / "rec"
    rows = write_division_rows(ds, store, 10)
    first, second = rows[0], rows[1]

    for row in (first, second):
        _export(ds, "rec", str(row["sequence"]))

    exports = {path.name.split(".")[0]: path for path in _exports(ds)}
    assert sorted(exports) == sorted(str(row["video_uuid"]) for row in (first, second))
    for row, start in ((first, 0), (second, 10)):
        export = exports[str(row["video_uuid"])]
        assert [read_frame_code(frame) for frame in _read_all(export)] == list(
            range(start, start + 10)
        )
        assert probe_media(export).fps == pytest.approx(4.0, rel=STORE_RATE_TOLERANCE)
    linked = _originals(ds)
    assert list(linked["analysis_derivative_path"])[:2] == [
        f"transcode/{exports[str(row['video_uuid'])].name}" for row in (first, second)
    ]
    assert list(linked["analysis_derivative_path"])[2] == ""


# --- two runs over one store ----------------------------------------------
#
# Both ways of writing an export go through a fixed partial beside the recipe
# address. Two runs that both found nothing there wrote into that one file, and
# the encode path published it on the first run's frame count alone.


def _copy_seam(monkeypatch: pytest.MonkeyPatch) -> GatedSeam:
    """Hold the first ffmpeg concat of a copied export, counting every one."""
    seam = GatedSeam()
    monkeypatch.setattr(
        store_export,
        "run_to_completion",
        hold_first_call(store_export.run_to_completion, seam),
    )
    return seam


def _encode_seam(monkeypatch: pytest.MonkeyPatch) -> GatedSeam:
    """Hold the first read of a store for an encode, counting every one."""
    seam = GatedSeam()
    monkeypatch.setattr(
        store_encode,
        "open_frame_reader",
        hold_first_call(store_encode.open_frame_reader, seam),
    )
    return seam


def _export_run(
    ds: Dataset, group: str, sequence: str, execution_id: str
) -> Callable[[], str]:
    def run() -> str:
        return run_op(
            ds,
            "export-store",
            StoreExportParams(av1_crf=_LOSSLESS),
            scope=Scope(entries=[(group, sequence)]),
            execution_id=execution_id,
        )

    return run


@pytest.mark.usefixtures("quick_polling")
@pytest.mark.parametrize("how", ["copy", "encode"])
def test_two_runs_over_one_store_export_it_once(
    how: str,
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ds, group, sequence = _store_dataset(
        tmp_path,
        make_media_dataset,
        video_store_maker([5, 5, 2]) if how == "copy" else make_imgstore,
    )
    seam = _copy_seam(monkeypatch) if how == "copy" else _encode_seam(monkeypatch)

    outcome = run_overlapping(
        seam,
        _export_run(ds, group, sequence, "first"),
        _export_run(ds, group, sequence, "second"),
        capsys,
    )

    assert outcome.first is None
    assert outcome.second is None
    assert "waiting" in outcome.stderr
    assert seam.calls == 1, "the waiting run exported the store again"
    exports = _exports(ds)
    assert len(exports) == 1
    assert coded_frame_count(exports[0]) == 12
    derivatives = pd.read_csv(ds.get_root("media") / "index.csv", dtype=str).fillna("")
    assert len(derivatives) == 1
    assert _originals(ds).iloc[0]["analysis_derivative_path"] == (
        f"transcode/{exports[0].name}"
    )
    assert sorted(path.name for path in exports[0].parent.iterdir()) == [
        exports[0].name
    ]
    assert not list((ds.get_root("media") / EXPORT_CLAIMS_DIRECTORY).glob("*/*")), (
        "a finished export left its claim directory"
    )


# --- a claim another process took -------------------------------------------
#
# A run suspended past its claim's expiry resumes after another process of its own
# execution id took the store. The export and its links are the taker's to write.


def _take_the_claim(ds: Dataset, takers: list[InflightMarker]) -> Callable[..., None]:
    """A call that lets another process take the store's claim, recorded in *takers*."""

    def take(*_args: object, **_kwargs: object) -> None:
        claim = export_claim(ds, StoreExportOp.kind)
        takers.append(taken_by_another_process(claim, holder_on_disk(claim)))

    return take


def _published(ds: Dataset) -> list[Path]:
    """The exports at their recipe addresses, which leaves out a partial."""
    return [path for path in _exports(ds) if ".partial" not in path.name]


def _links(ds: Dataset) -> tuple[str, int]:
    """The forward link of the store's row and the count of back-link rows."""
    derivatives = ds.get_root("media") / "index.csv"
    rows = len(pd.read_csv(derivatives)) if derivatives.is_file() else 0
    return str(_originals(ds).iloc[0]["analysis_derivative_path"]), rows


@pytest.mark.parametrize("how", ["copy", "encode"])
def test_an_export_taken_before_it_is_published_publishes_nothing(
    how: str,
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds, group, sequence = _store_dataset(
        tmp_path,
        make_media_dataset,
        video_store_maker([5, 5, 2]) if how == "copy" else make_imgstore,
    )
    takers: list[InflightMarker] = []
    take = _take_the_claim(ds, takers)
    if how == "copy":
        monkeypatch.setattr(
            store_export,
            "run_to_completion",
            observed(store_export.run_to_completion, take),
        )
    else:
        monkeypatch.setattr(
            store_encode,
            "open_frame_reader",
            observed(store_encode.open_frame_reader, take),
        )

    phases = PhaseLines()
    _export(ds, group, sequence, progress_callback=phases)

    assert _published(ds) == []
    assert len(_exports(ds)) == 1, "the partial is the taker's"
    assert _links(ds) == ("", 0)
    assert holder_on_disk(export_claim(ds, StoreExportOp.kind)) == takers[0]
    assert any("taken over" in line for line in phases.lines)


class _TakeAtFirstPhase(PhaseLines):
    """Let another process take the claim as the op reports its first phase."""

    def __init__(self, take: Callable[..., None]) -> None:
        super().__init__()
        self._take = take
        self._taken = False

    @override
    def on_phase(self, phase: str, message: str) -> None:
        super().on_phase(phase, message)
        if not self._taken:
            self._taken = True
            self._take()


@pytest.mark.parametrize("how", ["copy", "encode"])
def test_an_export_taken_before_it_starts_runs_no_encoder_and_writes_no_file(
    how: str,
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds, group, sequence = _store_dataset(
        tmp_path,
        make_media_dataset,
        video_store_maker([5, 5, 2]) if how == "copy" else make_imgstore,
    )
    takers: list[InflightMarker] = []
    started: list[str] = []

    def record_start(*_args: object, **_kwargs: object) -> None:
        started.append(how)

    if how == "copy":
        monkeypatch.setattr(
            store_export,
            "run_to_completion",
            observed(store_export.run_to_completion, record_start),
        )
    else:
        monkeypatch.setattr(
            store_encode,
            "open_frame_reader",
            observed(store_encode.open_frame_reader, record_start),
        )

    phases = _TakeAtFirstPhase(_take_the_claim(ds, takers))
    _export(ds, group, sequence, progress_callback=phases)

    assert started == []
    assert _exports(ds) == []
    assert _links(ds) == ("", 0)
    assert holder_on_disk(export_claim(ds, StoreExportOp.kind)) == takers[0]


def test_an_export_taken_after_its_file_is_published_writes_no_links(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_imgstore)
    takers: list[InflightMarker] = []
    monkeypatch.setattr(
        store_export,
        "derive",
        observed(store_export.derive, _take_the_claim(ds, takers)),
    )

    _export(ds, group, sequence)

    assert _links(ds) == ("", 0)
    assert holder_on_disk(export_claim(ds, StoreExportOp.kind)) == takers[0]


def test_an_export_taken_after_its_back_link_writes_no_forward_link(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_imgstore)
    takers: list[InflightMarker] = []
    monkeypatch.setattr(
        store_export,
        "set_back_link",
        observed(store_export.set_back_link, _take_the_claim(ds, takers)),
    )

    _export(ds, group, sequence)

    assert _links(ds) == ("", 1), "the back link stands, which a re-export repairs"
    assert holder_on_disk(export_claim(ds, StoreExportOp.kind)) == takers[0]


def test_the_timer_stops_the_encode_of_a_store_that_was_taken(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
    fast_claim_timer: None,
) -> None:
    ds, group, sequence = _store_dataset(
        tmp_path, make_media_dataset, make_imgstore, nframes=60, chunksize=20
    )
    takers: list[InflightMarker] = []
    take = _take_the_claim(ds, takers)
    written: list[int] = []

    def take_and_wait(*args: object, **kwargs: object) -> None:
        take(*args, **kwargs)
        time.sleep(0.4)

    def count(self: FFmpegVideoWriter, frame: npt.NDArray[np.uint8]) -> None:
        written.append(len(written))

    monkeypatch.setattr(
        FFmpegVideoWriter, "write", observed(FFmpegVideoWriter.write, count)
    )
    monkeypatch.setattr(
        store_encode,
        "open_frame_reader",
        observed(store_encode.open_frame_reader, take_and_wait),
    )

    _export(ds, group, sequence)

    assert len(written) < 60, "the encode stopped as a cancel does"
    assert _published(ds) == []
    assert _links(ds) == ("", 0)


@pytest.mark.parametrize("how", ["copy", "encode"])
def test_the_timer_keeps_the_claim_of_a_silent_export_fresh(
    how: str,
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
    fast_claim_timer: None,
) -> None:
    ds, group, sequence = _store_dataset(
        tmp_path,
        make_media_dataset,
        video_store_maker([5, 5, 2]) if how == "copy" else make_imgstore,
    )
    renewed: list[bool] = []

    def stay_silent(*_args: object, **_kwargs: object) -> None:
        renewed.append(renewed_while_silent(export_claim(ds, StoreExportOp.kind)))

    if how == "copy":
        monkeypatch.setattr(
            store_export,
            "run_to_completion",
            observed(store_export.run_to_completion, stay_silent),
        )
    else:
        monkeypatch.setattr(
            store_encode,
            "open_frame_reader",
            observed(store_encode.open_frame_reader, stay_silent),
        )

    _export(ds, group, sequence)

    assert renewed == [True]
    assert len(_exports(ds)) == 1


def test_an_export_in_a_batch_of_one_is_judged_by_nothing(
    tmp_path: Path,
    make_media_dataset: Callable[[Path], Dataset],
    make_imgstore: MakeStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ds, group, sequence = _store_dataset(tmp_path, make_media_dataset, make_imgstore)
    in_a_batch(monkeypatch, ATTEMPT)

    _ = run_op(
        ds,
        "export-store",
        StoreExportParams(av1_crf=_LOSSLESS),
        scope=Scope(entries=[(group, sequence)]),
        execution_id=ATTEMPT,
    )

    assert_judged_by_nothing(ds.base_dir, ATTEMPT)
