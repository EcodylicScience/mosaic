"""The index writers of a worker record their changes in attempt mode.

A process in attempt mode applies no index write. Each writer that a worker calls
records one kind of change in the attempt's rows file instead: the tracks, labels
and media-variant appends record ``append``, the transcode's two writes record
``media_rows`` and ``media_link``, and a run's finish records ``finish`` with the
entries the run must cover. The media records apply through the one dispatch
(:func:`~mosaic.core.pipeline.row_families.apply_records`) that every other record
uses, so a process that holds them still reads its own indexes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from contextlib import AbstractContextManager
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from mosaic_media import MediaFacts

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.entry_keys import index_entries, media_index_entries
from mosaic.core.pipeline.index import FeatureIndexRow, feature_index
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    forget_pending,
    overlaid_index,
    read_index_frame,
)
from mosaic.core.pipeline.composition import SourceMember, tracks_raw_composition
from mosaic.core.pipeline.job import JobContext, job_context
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.promotion import promote_correction
from mosaic.core.pipeline.sequence_index import read_sequence_index
from mosaic.core.pipeline.tracks_raw_index import frame_from_rows, read_tracks_raw_index
from mosaic.core.pipeline.labels_index import labels_index, write_labels_row
from mosaic.core.pipeline.preprocess_index import media_variant_index_path
from mosaic.core.pipeline.rows_file import (
    Append,
    Finish,
    IndexMutation,
    MediaLink,
    MediaRows,
    RawDigests,
    VariantCorrection,
    VariantParams,
)
from mosaic.core.pipeline.tracks_index import (
    TracksRowDraft,
    tracks_index_path,
    write_tracks_rows,
)
from mosaic.core.pipeline.types import InputRequire, Inputs, Result
from mosaic.core.scope import Scope
from mosaic.core.track_converter import ensure_track_converters_registered
from tests.helpers import (
    LossyFeature,
    PlainFeature,
    add_media_variant,
    add_track_sequences,
    add_transcode_derivative,
    clip_facts,
    commit,
    copy_dataset,
    copy_of,
    make_dataset,
    recorded_mutations,
    sleap_import_dataset,
    stub_media_dataset,
    track_table,
    write_sleap_import,
    write_tracks_raw_rows,
    write_trex_npz,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

BATCH = "array-103"
FEATURE_RUN = "0.1-aaaaaaaaaa"


@pytest.fixture(autouse=True)
def no_records_held() -> None:
    """Start each test without the records an earlier one held."""
    forget_pending()


@pytest.fixture
def batch(monkeypatch: pytest.MonkeyPatch) -> str:
    """Put this process in attempt mode."""
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    return BATCH


def _recorded(ds: Dataset) -> list[IndexMutation]:
    return recorded_mutations(ds.base_dir, BATCH)


def _bytes_of(paths: Sequence[Path]) -> dict[Path, bytes | None]:
    return {path: path.read_bytes() if path.exists() else None for path in paths}


def _attempt(ds: Dataset) -> AbstractContextManager[JobContext]:
    return job_context(ds, kind="feature", target="writers")


# --- Transcode ------------------------------------------------------------------------


def _encode(source: Path, destination: Path) -> MediaFacts:
    """Write a derivative file and give the facts a probe would measure off it."""
    _ = destination.write_bytes(b"derivative")
    return clip_facts(video_uuid="uuid-derivative")


def _transcoded_dataset(tmp_path: Path) -> Dataset:
    return stub_media_dataset(tmp_path, ["a"])


def test_transcode_records_its_two_media_writes_and_leaves_both_indexes(
    tmp_path: Path, batch: str
) -> None:
    ds = _transcoded_dataset(tmp_path)
    raw_index = ds.get_root("media_raw" if ds.has_root("media_raw") else "media")
    derivative_index = ds.get_root("media") / "index.csv"
    paths = [raw_index / "index.csv", derivative_index]
    before = _bytes_of(paths)

    with _attempt(ds):
        _ = add_transcode_derivative(ds, "a", target="analysis", encode=_encode)

    assert _bytes_of(paths) == before
    kinds = [type(record) for record in _recorded(ds)]
    assert kinds == [MediaRows, MediaLink]


def test_the_media_rows_record_holds_the_derivative_row_and_the_link_its_cell(
    tmp_path: Path, batch: str
) -> None:
    ds = stub_media_dataset(tmp_path, ["a"])

    with _attempt(ds):
        derivative = add_transcode_derivative(
            ds, "a", target="analysis", encode=_encode
        )

    rows, link = _recorded(ds)
    assert isinstance(rows, MediaRows) and isinstance(link, MediaLink)
    (cells,) = rows.cells
    assert cells["abs_path"] == ds.relative_to_root(derivative)
    assert cells["sequence"] == "a"
    assert link.column == "analysis_derivative_path"
    assert derivative.name in link.cell
    assert rows.index == "media/index.csv"


def test_a_process_reads_the_media_rows_it_recorded_through_the_overlay(
    tmp_path: Path, batch: str
) -> None:
    ds = stub_media_dataset(tmp_path, ["a"])
    derivative_index = ds.get_root("media") / "index.csv"

    with _attempt(ds):
        derivative = add_transcode_derivative(
            ds, "a", target="analysis", encode=_encode
        )
        overlaid = overlaid_index(derivative_index)
        entries = index_entries(derivative_index)

    assert overlaid is not None
    assert list(overlaid["abs_path"]) == [ds.relative_to_root(derivative)]
    assert ("", "a") in entries


def test_a_key_collision_check_after_a_transcode_reads_the_overlay_of_both_media_indexes(
    tmp_path: Path, batch: str
) -> None:
    ds = stub_media_dataset(tmp_path, ["a"])
    add_track_sequences(ds, ("", "a"))

    with _attempt(ds):
        _ = add_transcode_derivative(ds, "a", target="analysis", encode=_encode)
        entries = media_index_entries(ds)
        _write_a_tracks_row(ds, "", "b")

    assert ("", "a") in entries


# --- Tracks, labels and media variants ------------------------------------------


def _write_a_tracks_row(ds: Dataset, group: str, sequence: str) -> None:
    out = ds.base_dir / f"{group}__{sequence}.parquet"
    track_table(group, sequence, n_rows=3).to_parquet(out)
    write_tracks_rows(
        ds,
        [
            TracksRowDraft(
                run_id="convert-x.0.1-aaaaaaaaaa",
                group=group,
                sequence=sequence,
                out_path=out,
                producer="convert-x",
                std_format="mosaic_v1",
                n_rows=3,
                carries_tracklets=None,
            )
        ],
    )


def test_a_tracks_write_records_an_append_and_leaves_the_index(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)

    with _attempt(ds):
        _write_a_tracks_row(ds, "g", "a")

    (record,) = _recorded(ds)
    assert isinstance(record, Append)
    assert record.family == "TracksIndexRow"
    assert record.index == "tracks/index.csv"
    assert not tracks_index_path(ds).exists()


def test_a_labels_write_records_an_append_and_leaves_the_index(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    table = ds.base_dir / "labels.npz"
    table.touch()
    index = ds.get_root("labels") / "behavior" / "index.csv"

    with _attempt(ds):
        write_labels_row(
            ds,
            run_id="convert-labels-x.0.1-aaaaaaaaaa",
            group="g",
            sequence="a",
            out_path=table,
            producer="convert-labels-x",
            label_kind="behavior",
            n_frames=3,
        )

    (record,) = _recorded(ds)
    assert isinstance(record, Append)
    assert record.family == "LabelsIndexRow"
    assert not index.exists()
    assert labels_index(index).family.name == record.family


def test_a_media_variant_write_records_an_append_and_leaves_the_index(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)

    with _attempt(ds):
        _ = add_media_variant(ds, "preprocess.0.1-aaaaaaaaaa", "a")

    (record,) = _recorded(ds)
    assert isinstance(record, Append)
    assert record.family == "MediaVariantRow"
    assert not media_variant_index_path(ds).exists()


# --- The finish record ----------------------------------------------------------------


def _finishes(ds: Dataset) -> list[Finish]:
    return [record for record in _recorded(ds) if isinstance(record, Finish)]


def test_a_whole_run_finish_names_no_entries(tmp_path: Path, batch: str) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(ds.base_dir / "features" / "feat" / "index.csv")

    with _attempt(ds):
        index.mark_finished(FEATURE_RUN)

    (finish,) = _finishes(ds)
    assert finish.entries is None
    assert finish.run_id == FEATURE_RUN


def test_a_finish_that_names_entries_records_them_in_attempt_mode(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(ds.base_dir / "features" / "feat" / "index.csv")

    with _attempt(ds):
        index.mark_finished(FEATURE_RUN, entries=[("g", "b"), ("g", "a")])

    (finish,) = _finishes(ds)
    assert finish.entries == (("g", "a"), ("g", "b"))


def test_a_finish_lists_its_entries_in_order_and_once(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(ds.base_dir / "features" / "feat" / "index.csv")

    with _attempt(ds):
        index.mark_finished(
            FEATURE_RUN, entries=[("g", "b"), ("g", "a"), ("g", "b"), ("g", "a")]
        )

    (finish,) = _finishes(ds)
    assert finish.entries == (("g", "a"), ("g", "b"))


def test_a_finish_that_names_no_entry_records_nothing(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(ds.base_dir / "features" / "feat" / "index.csv")

    with _attempt(ds):
        index.mark_finished(FEATURE_RUN, entries=[])

    assert _finishes(ds) == []


def _row(ds: Dataset, sequence: str) -> FeatureIndexRow:
    output = ds.base_dir / f"{sequence}.parquet"
    output.touch()
    return FeatureIndexRow(
        abs_path=output,
        run_id=FEATURE_RUN,
        feature="feat",
        version="0.1",
        group="g",
        sequence=sequence,
        params_hash="aaaaaaaaaa",
    )


def test_outside_attempt_mode_a_finish_stamps_the_whole_run(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    index = feature_index(ds.base_dir / "features" / "feat" / "index.csv")
    index.append([_row(ds, "a"), _row(ds, "b")])

    index.mark_finished(FEATURE_RUN, entries=[("g", "a")])

    stamps = list(read_index_frame(index.path)["finished_at"])
    assert all(stamps)


def test_a_feature_records_a_finish_naming_every_entry_of_its_scope(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"), ("g", "b"), ("g", "c"))

    result = ds.run_feature(
        LossyFeature(), scope=Scope(entries=[("g", "a"), ("g", "c")])
    )

    (finish,) = _finishes(ds)
    assert finish.run_id == result.run_id
    assert finish.entries == (("g", "a"), ("g", "c"))


def test_a_feature_records_its_finish_though_an_entry_of_its_scope_has_no_output(
    tmp_path: Path, batch: str
) -> None:
    """The last finisher rule of shared mode is not applied: the commit decides."""
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"), ("g", "b"), ("g", "c"))

    result = ds.run_feature(LossyFeature(fail_on=("b",)))

    (finish,) = _finishes(ds)
    assert finish.run_id == result.run_id
    assert finish.entries == (("g", "a"), ("g", "b"), ("g", "c"))


def test_in_shared_mode_a_feature_that_lost_an_entry_is_not_finished(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"), ("g", "b"))

    _ = ds.run_feature(LossyFeature(fail_on=("b",)))

    (index,) = (ds.base_dir / "features").glob("*/index.csv")
    assert set(read_index_frame(index)["finished_at"]) == {""}


def test_a_recorded_finish_carries_its_time(tmp_path: Path, batch: str) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"))

    _ = ds.run_feature(LossyFeature())

    (finish,) = _finishes(ds)
    assert pd.Timestamp(finish.at).year >= 2026


class _NoInputs(Inputs[Result]):
    _require: ClassVar[InputRequire] = "empty"


class _GlobalFeature(PlainFeature):
    """A feature without pipeline inputs: it writes one row for the whole run."""

    name = "prov-global"

    def __init__(self) -> None:
        super().__init__()
        self.inputs = _NoInputs(())


def test_a_run_of_one_row_per_run_records_a_whole_run_finish(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"))

    result = ds.run_feature(_GlobalFeature())

    (finish,) = _finishes(ds)
    assert finish.run_id == result.run_id
    assert finish.entries is None


def test_a_shard_whose_scope_resolves_to_no_entry_records_no_finish(
    tmp_path: Path, batch: str
) -> None:
    ds = make_dataset(tmp_path)
    add_track_sequences(ds, ("g", "a"))

    _ = ds.run_feature(LossyFeature(), scope=Scope(entries=[("g", "missing")]))

    assert _finishes(ds) == []


def test_a_shard_served_entirely_from_a_linked_dataset_records_no_finish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = make_dataset(tmp_path / "source", name="source")
    add_track_sequences(source, ("g", "a"), ("g", "b"))
    computed = source.run_feature(LossyFeature())
    copy = copy_of(source, tmp_path / "copy")
    forget_pending()
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    result = copy.run_feature(LossyFeature())

    assert result.run_id == computed.run_id
    assert _finishes(copy) == []


# --- A conversion's variant record ----------------------------------------------------


def _trex_npz(path: Path, value: float) -> None:
    write_trex_npz(
        path,
        n=5,
        columns={
            "X": np.full(5, value),
            "Y": np.full(5, value),
            "X#wcentroid": np.full(5, value),
            "Y#wcentroid": np.full(5, value),
            "poseX": np.stack([np.full(5, value)] * 2, axis=1),
            "poseY": np.stack([np.full(5, value)] * 2, axis=1),
        },
    )


def _with_a_promoted_correction(tmp_path: Path) -> Dataset:
    """A dataset whose upload of entry ``vidA`` has a promoted correction, nothing converted."""
    ensure_track_converters_registered()
    ds = make_dataset(tmp_path / "ds", name="promote")
    raw = ds.get_root("tracks_raw")
    _trex_npz(raw / "vidA_fish0.npz", 1.0)
    _ = ds.index_tracks_raw([raw], patterns="*.npz", src_format="trex_npz")
    corrections = tmp_path / "corrections"
    corrections.mkdir()
    _trex_npz(corrections / "vidA_fish0.npz", 99.0)
    _ = promote_correction(
        ds,
        "",
        "vidA",
        corrections / "vidA_fish0.npz",
        src_format="trex_npz",
        apply=True,
        force=True,
    )
    return ds


def _variant_params_files(ds: Dataset) -> dict[str, bytes]:
    return {
        path.parent.name: path.read_bytes()
        for path in sorted(ds.get_root("tracks").glob("*/params.json"))
    }


def _corrections_of(files: dict[str, bytes]) -> dict[str, object]:
    return {name: json.loads(body).get("correction") for name, body in files.items()}


def _attempt_ids(ds: Dataset) -> list[str]:
    return sorted(
        path.stem for path in (ds.base_dir / ".mosaic" / "runs").glob("*.jsonl")
    )


def _queued_conversion(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, source_format: str = "trex_npz"
) -> list[str]:
    """Run the conversion of *source_format* in attempt mode and leave attempt mode."""
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)
    _ = run_op(ds, "convert-tracks", {"source_format": source_format})
    ids = _attempt_ids(ds)
    monkeypatch.delenv(ROWS_BATCH_VARIABLE)
    forget_pending()
    return ids


def test_a_queued_conversion_records_a_correction_only_for_a_promoted_correction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _with_a_promoted_correction(tmp_path)

    _ = _queued_conversion(ds, monkeypatch)

    records = recorded_mutations(ds.base_dir, BATCH)
    params = [record for record in records if isinstance(record, VariantParams)]
    corrections = [
        record for record in records if isinstance(record, VariantCorrection)
    ]
    assert len(params) == 2
    assert [(record.run_id, record.correction) for record in corrections] == [
        (corrections[0].run_id, 1)
    ]
    assert corrections[0].run_id in {record.run_id for record in params}
    assert corrections[0].tracks_root == "tracks"


def test_a_queued_conversion_of_a_promoted_correction_leaves_the_correction_key_to_the_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _with_a_promoted_correction(tmp_path)

    ids = _queued_conversion(ds, monkeypatch)

    assert _variant_params_files(ds) == {}
    assert commit(ds, ids, batch=BATCH).outcome.status == "finished"
    files = _variant_params_files(ds)
    assert sorted(map(str, _corrections_of(files).values()), key=str) == ["1", "None"]
    (corrected,) = (
        name for name, body in files.items() if "correction" in json.loads(body)
    )
    assert json.loads(files[corrected])["correction"] == 1


def test_a_direct_conversion_of_a_promoted_correction_writes_the_params_files_the_commit_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    queued = _with_a_promoted_correction(tmp_path / "queued")
    direct = copy_dataset(queued, tmp_path / "direct")
    ids = _queued_conversion(queued, monkeypatch)
    assert commit(queued, ids, batch=BATCH).outcome.status == "finished"

    _ = run_op(direct, "convert-tracks", {"source_format": "trex_npz"})

    assert _variant_params_files(direct) == _variant_params_files(queued)
    assert "correction" in b"".join(_variant_params_files(direct).values()).decode()


# --- The blank digests of a queued conversion -------------------------------------------

SLEAP_FORMAT = "sleap_analysis_h5"


def _md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _raw_index(ds: Dataset) -> Path:
    return ds.get_root("tracks_raw") / "index.csv"


def _two_blank_imports(tmp_path: Path) -> tuple[Dataset, Path, Path]:
    ds = sleap_import_dataset(tmp_path / "ds")
    first = write_sleap_import(ds, "a", 1.0)
    second = write_sleap_import(ds, "b", 2.0)
    return ds, first, second


def _digest_records(ds: Dataset) -> list[RawDigests]:
    return sorted(
        (record for record in _recorded(ds) if isinstance(record, RawDigests)),
        key=lambda record: record.abs_path,
    )


def test_a_queued_conversion_records_the_blank_digests_and_changes_no_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, first, second = _two_blank_imports(tmp_path)
    watched = [_raw_index(ds), ds.get_root("tracks_raw") / "sequences.csv"]
    before = _bytes_of(watched)

    ids = _queued_conversion(ds, monkeypatch, SLEAP_FORMAT)

    assert _bytes_of(watched) == before
    records = _digest_records(ds)
    assert [record.md5 for record in records] == [_md5_of(first), _md5_of(second)]
    assert {record.run_id for record in records} == {
        ds.track_conversion_variant(SLEAP_FORMAT)
    }
    assert {record.family for record in records} == {"TracksRawRow"}
    assert [row["md5"] for row in read_tracks_raw_index(_raw_index(ds))] == ["", ""]
    assert commit(ds, ids, batch=BATCH).outcome.status == "finished"
    assert [row["md5"] for row in read_tracks_raw_index(_raw_index(ds))] == [
        _md5_of(first),
        _md5_of(second),
    ]


def test_a_queued_conversion_records_the_composition_of_the_digests_it_filled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, first, _ = _two_blank_imports(tmp_path)

    _ = _queued_conversion(ds, monkeypatch, SLEAP_FORMAT)

    composed = {
        row["sequence"]: row["consumed_composition"]
        for record in _recorded(ds)
        if isinstance(record, Append)
        for row in record.cells
    }
    expected = tracks_raw_composition(
        [SourceMember(name=first.name, digest=_md5_of(first), algo="md5")]
    ).digest
    assert expected
    assert composed["a"] == expected
    assert composed["b"] != ""


def test_a_read_in_the_process_of_a_queued_conversion_sees_the_digests_it_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, first, second = _two_blank_imports(tmp_path)
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, BATCH)

    _ = run_op(ds, "convert-tracks", {"source_format": SLEAP_FORMAT})

    assert [row["md5"] for row in ds.read_tracks_raw_index()] == [
        _md5_of(first),
        _md5_of(second),
    ]
    forget_pending()


def test_after_the_commit_the_projection_holds_the_filled_composition_and_a_later_conversion_is_current(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, first, second = _two_blank_imports(tmp_path)
    ids = _queued_conversion(ds, monkeypatch, SLEAP_FORMAT)
    assert commit(ds, ids, batch=BATCH).outcome.status == "finished"

    composed = read_sequence_index(ds, "tracks_raw")
    assert dict(zip(composed["sequence"], composed["composition"], strict=True)) == {
        path.parent.parent.name: tracks_raw_composition(
            [SourceMember(name=path.name, digest=_md5_of(path), algo="md5")]
        ).digest
        for path in (first, second)
    }
    outcome = ds.convert_all_tracks(source_format=SLEAP_FORMAT)
    assert outcome.current == 2


def test_a_queued_conversion_judges_currency_against_the_digests_it_filled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = sleap_import_dataset(tmp_path / "ds")
    _ = write_sleap_import(ds, "a", 1.0)
    _ = ds.convert_all_tracks(source_format=SLEAP_FORMAT)
    _ = write_sleap_import(ds, "a", 2.0)

    _ = _queued_conversion(ds, monkeypatch, SLEAP_FORMAT)

    appended = [
        row["sequence"]
        for record in _recorded(ds)
        if isinstance(record, Append)
        for row in record.cells
    ]
    assert appended == ["a"]


def test_a_digest_record_whose_row_a_writer_removed_applies_to_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds, _, second = _two_blank_imports(tmp_path)
    ids = _queued_conversion(ds, monkeypatch, SLEAP_FORMAT)
    kept = [
        row for row in read_tracks_raw_index(_raw_index(ds)) if row["sequence"] == "b"
    ]
    write_tracks_raw_rows(_raw_index(ds), frame_from_rows(kept))

    assert commit(ds, ids, batch=BATCH).outcome.status == "finished"

    rows = read_tracks_raw_index(_raw_index(ds))
    assert [(row["sequence"], row["md5"]) for row in rows] == [("b", _md5_of(second))]


def test_a_queued_merge_records_the_composition_of_all_the_files_it_merged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = make_dataset(tmp_path / "ds")
    raw = ds.base_dir / "raw"
    files = [raw / "x_fish0.npz", raw / "x_fish1.npz"]
    write_trex_npz(files[0])
    write_trex_npz(files[1], individual=1)
    _ = ds.index_tracks_raw(
        [raw], patterns=["*.npz"], src_format="trex_npz", compute_md5=False
    )

    _ = _queued_conversion(ds, monkeypatch, "trex_npz")

    expected = tracks_raw_composition(
        [
            SourceMember(name=file.name, digest=_md5_of(file), algo="md5")
            for file in files
        ]
    ).digest
    assert expected
    assert [
        row["consumed_composition"]
        for record in _recorded(ds)
        if isinstance(record, Append)
        for row in record.cells
    ] == [expected]
