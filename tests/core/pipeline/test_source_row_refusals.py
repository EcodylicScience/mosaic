"""What cannot convert a tracks row of storage ``source`` refuses it.

An opener that needs the stored file of a tracks table refuses such a row before
it writes, digests or reads anything, and names the entry and the remedy. Each
opener of ``REFUSING_OPENERS`` has a case here. A linked ``source`` row is not
read either, and counts as converted.
"""

from __future__ import annotations

from collections.abc import Callable, Generator, Sequence
from pathlib import Path
from typing import Final

import pandas as pd
import pytest
from typer.testing import CliRunner

from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry, entry_token
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.index_csv import index_records
from mosaic.core.label_converter import TracksPlacementRefused
from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.labels_index import read_labels_index
from mosaic.core.pipeline.ops import resolve_op_scope, run_op
from mosaic.core.pipeline.run import run_feature
from mosaic.core.pipeline.tracks_identity import tracks_variant_root
from mosaic.core.scope import Scope
from mosaic.core.pipeline.tracks_index import (
    conversion_is_done,
    read_tracks_index,
    row_tables,
    tracks_rows,
)
from mosaic.core.pipeline.upgrade_tracks import upgrade_trex_tables
from mosaic.tracking.ops import assign_arenas, chained_tracks, resample
from mosaic.tracking.ops.assign_identities import AssignIdentitiesParams
from mosaic.tracking.pose_training import prep
from tests.helpers import (
    ASSIGN_SOURCE,
    REFUSING_OPENERS,
    ReceivedRowsFeature,
    add_tracks_table,
    as_source_rows,
    converted_read_dataset,
    copy_of,
    latest_events,
    make_dataset,
    mark_as_source,
    option_values,
    printed_commands,
    registered_read_converters,
    run_drop_commands,
    seed_standard,
    tree_bytes,
    write_window_spec,
)

REMEDY: Final = "--store table"
STORED: Final = ("g", "s1")
MARKED: Final = ("g", "s2")
LEGACY: Final = "convert-trex_npz.0.1-aaaaaaaaaa"


@pytest.fixture(autouse=True)
def read_converters() -> Generator[None]:
    with registered_read_converters():
        yield


def _written(ds: Dataset) -> dict[str, dict[str, bytes]]:
    """The bytes of every file of the roots that an opener here could write."""
    return {
        root: tree_bytes(ds.get_root(root))
        for root in ("tracks", "labels", "features", "models")
        if ds.get_root(root).exists()
    }


def _assert_names(message: str, *entries: Entry) -> None:
    for entry in entries:
        assert entry_token(*entry) in message
    assert "convert-tracks" in message
    assert REMEDY in message


def _refused(ds: Dataset, call: Callable[[], object], *entries: Entry) -> None:
    """Assert that *call* refuses *entries* as a whole and writes nothing."""
    before = _written(ds)
    with pytest.raises(ClassifiedError) as refusal:
        _ = call()
    assert refusal.value.error_kind == "conflict"
    _assert_names(str(refusal.value), *entries)
    assert _written(ds) == before


def _forbid_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the test if a chained op digests or opens a source table."""

    def digest(*_args: object) -> str:
        raise AssertionError("a table was digested")

    def opened(*_args: object) -> None:
        raise AssertionError("a table was opened")

    for module in (resample, assign_arenas):
        monkeypatch.setattr(module, "table_digest", digest)
        monkeypatch.setattr(module, "open_table", opened)
    monkeypatch.setattr(chained_tracks, "table_digest", digest)


# --- the chained ops -------------------------------------------------------------


def _chained_dataset(root: Path) -> tuple[Dataset, str]:
    ds = converted_read_dataset(root, ("s1", "s2"))
    (variant,) = set(read_tracks_index(ds)["run_id"])
    return ds, str(variant)


def _resample_case(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds, variant = _chained_dataset(root)
    params = resample.ResampleTracksParams(source_tracks_run_id=variant, target_fps=5.0)
    op = resample.ResampleTracksOp()
    scope = resolve_op_scope(ds, resample.ResampleTracksOp, None)
    as_source_rows(ds, [MARKED])
    _forbid_reads(monkeypatch)

    assert op.plan_identity(ds, params, scope).run_id.startswith(f"{op.kind}.")
    _refused(ds, lambda: op.stale_entries(ds, params, scope, "any"), MARKED)
    _refused(ds, lambda: run_op(ds, op.kind, params), MARKED)


def _arenas_case(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds, variant = _chained_dataset(root)
    params = assign_arenas.AssignArenasParams(source_tracks_run_id=variant)
    op = assign_arenas.AssignArenasOp()
    scope = resolve_op_scope(ds, assign_arenas.AssignArenasOp, None)
    as_source_rows(ds, [MARKED])
    _forbid_reads(monkeypatch)

    _refused(ds, lambda: op.plan_identity(ds, params, scope), MARKED)
    _refused(ds, lambda: op.stale_entries(ds, params, scope, "any"), MARKED)
    _refused(ds, lambda: run_op(ds, op.kind, params), MARKED)


def test_the_refusal_names_the_command_that_drops_an_entry(tmp_path: Path) -> None:
    ds, variant = _chained_dataset(tmp_path)
    as_source_rows(ds, [MARKED])
    params = resample.ResampleTracksParams(source_tracks_run_id=variant, target_fps=5.0)

    with pytest.raises(ClassifiedError) as refusal:
        _ = run_op(ds, resample.ResampleTracksOp.kind, params)

    assert run_drop_commands(str(refusal.value)) == 1
    assert list(read_tracks_index(ds)["sequence"]) == [STORED[1]]


def test_a_refusal_of_several_entries_leaves_the_entry_to_drop_open(
    tmp_path: Path,
) -> None:
    ds, variant = _chained_dataset(tmp_path)
    as_source_rows(ds)
    params = resample.ResampleTracksParams(source_tracks_run_id=variant, target_fps=5.0)

    with pytest.raises(ClassifiedError) as refusal:
        _ = run_op(ds, resample.ResampleTracksOp.kind, params)

    assert "entries=[('<group>', '<sequence>')]" in str(refusal.value)


# --- assign-identities -----------------------------------------------------------


def _assign_params() -> AssignIdentitiesParams:
    """Two identities, both referenced in entry ``s1``."""
    return AssignIdentitiesParams.model_validate(
        {
            "source_tracks_run_id": ASSIGN_SOURCE,
            "references": [
                {"identity": name, "entry": {"group": "", "sequence": "s1"}, "id": i}
                for i, name in enumerate(("a", "b"))
            ],
        }
    )


def _identities(root: Path, marked: Entry, scoped: Sequence[Entry] | None) -> None:
    ds = make_dataset(root)
    seed_standard(ds)
    mark_as_source(ds, [marked])
    scope = None if scoped is None else Scope(entries=list(scoped))

    _refused(
        ds,
        lambda: run_op(ds, "assign-identities", _assign_params(), scope=scope),
        marked,
    )


def _scored_case(root: Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    _identities(root, ("", "s2"), None)


def _reference_case(root: Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    # The scope leaves the reference entry out, and its rows are still read.
    _identities(root, ("", "s1"), [("", "s2")])


# --- labels ----------------------------------------------------------------------


LABELED: Final = ("", "obs__ant")
OTHER: Final = ("", "other")


def _labels_dataset(root: Path, marked: Entry) -> tuple[Dataset, str]:
    """Two entries with tracks, one of them labeled, *marked* a ``source`` row."""
    ds = converted_read_dataset(root / "ds", ("obs__ant", "other"), group="")
    (variant,) = set(read_tracks_index(ds)["run_id"])
    as_source_rows(ds, [marked])
    uploads = root / "uploads"
    uploads.mkdir()
    pd.DataFrame(
        {
            "Observation id": ["obs"],
            "Subject": ["ant"],
            "Behavior": ["approach"],
            "Behavior type": ["STATE"],
            "Start (s)": [0.2],
            "Stop (s)": [0.5],
            "FPS": [10.0],
        }
    ).to_pickle(uploads / "boris.pkl")
    ds.index_labels_raw([uploads], patterns=["*.pkl"], src_format="boris_pandas_pickle")
    return ds, str(variant)


def _convert_labels(ds: Dataset, tracks_run_id: str | None) -> None:
    _ = ds.convert_all_labels(
        kind="behavior",
        source_format="boris_pandas_pickle",
        tracks_run_id=tracks_run_id,
    )


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "unset"])
def test_labels_of_a_source_entry_are_refused(tmp_path: Path, pinned: bool) -> None:
    ds, variant = _labels_dataset(tmp_path, LABELED)
    before = _written(ds)

    with pytest.raises(TracksPlacementRefused) as refusal:
        _convert_labels(ds, variant if pinned else None)

    _assert_names(str(refusal.value), LABELED)
    assert _written(ds) == before


@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "unset"])
def test_labels_of_stored_entries_are_placed_beside_a_source_row(
    tmp_path: Path, pinned: bool
) -> None:
    ds, variant = _labels_dataset(tmp_path, OTHER)

    _convert_labels(ds, variant if pinned else None)

    assert read_labels_index(ds, "behavior")["sequence"].tolist() == ["obs__ant"]


def _labels_case(root: Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    ds, variant = _labels_dataset(root, LABELED)

    with pytest.raises(TracksPlacementRefused) as refusal:
        _convert_labels(ds, variant)

    _assert_names(str(refusal.value), LABELED)


# --- upgrade-tracks --------------------------------------------------------------


def _legacy_table(ds: Dataset, sequence: str) -> None:
    """A table of the centimeter schema that records its factor."""
    frames = [0, 1, 2]
    table = pd.DataFrame(
        {
            "frame": frames,
            "time": [frame / 30.0 for frame in frames],
            "id": [0, 0, 0],
            "group": [""] * 3,
            "sequence": [sequence] * 3,
            "X": [1.0, 2.0, 3.0],
            "Y": [1.0, 2.0, 3.0],
            "X#wcentroid": [1.0, 2.0, 3.0],
            "Y#wcentroid": [1.0, 2.0, 3.0],
            "poseX0": [10.0, 20.0, 30.0],
            "poseY0": [10.0, 20.0, 30.0],
            "cm_per_pixel": [0.1, None, None],
        }
    )
    add_tracks_table(ds, LEGACY, table, std_format="trex_v1")


def _upgrade_case(root: Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    ds = make_dataset(root)
    _legacy_table(ds, "s1")
    mark_as_source(ds, [("", "s1")])

    for apply in (False, True):
        before = _written(ds)
        (outcome,) = upgrade_trex_tables(ds, apply=apply).outcomes

        assert outcome.status == "refused"
        _assert_names(outcome.detail, ("", "s1"))
        assert _written(ds) == before


def test_an_upgrade_takes_the_stored_tables_beside_a_source_row(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path)
    _legacy_table(ds, "s1")
    _legacy_table(ds, "s2")
    mark_as_source(ds, [("", "s2")])

    report = upgrade_trex_tables(ds, apply=True)

    statuses = {outcome.sequence: outcome.status for outcome in report.outcomes}
    assert statuses == {"s1": "upgraded", "s2": "refused"}
    record = tracks_variant_root(ds.get_root("tracks"), report.target_variant)
    assert (record / "params.json").is_file()


def test_an_upgrade_that_writes_no_table_records_no_variant(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path)
    add_tracks_table(
        ds,
        LEGACY,
        pd.DataFrame({"frame": [0], "id": [0], "group": [""], "sequence": ["s1"]}),
        std_format="trex_v1",
    )

    report = upgrade_trex_tables(ds, apply=True)

    assert [outcome.status for outcome in report.outcomes] == ["refused"]
    assert not tracks_variant_root(
        ds.get_root("tracks"), report.target_variant
    ).exists()


# --- a window of a source dataset ------------------------------------------------


def _window_case(root: Path, _monkeypatch: pytest.MonkeyPatch) -> None:
    source, variant = _chained_dataset(root / "source")
    as_source_rows(source, [MARKED])
    ds = make_dataset(root / "windows")
    files = root / "files"
    _ = write_window_spec(
        files / "windows.toml",
        source=source.manifest_path,
        tracks_run_id=variant,
        windows=[{"group": "g", "sequence": name} for name in ("s1", "s2")],
    )
    _ = ds.index_tracks_raw(
        [files],
        patterns=["*.toml"],
        src_format="window_mosaic_v1",
        multi_sequences_per_file=True,
    )
    failures: list[str] = []
    before = _written(source)

    outcome = ds.convert_all_tracks(
        on_failure=lambda _key, error: failures.append(str(error))
    )

    # The window of the stored entry is written, and that of the source row is not.
    assert not outcome.ok
    (message,) = failures
    _assert_names(message, MARKED)
    (command,) = printed_commands(message)
    assert option_values(command, "-m") == [str(source.manifest_path)]
    assert option_values(command, "--entries") == [":".join(MARKED)]
    assert read_tracks_index(ds)["sequence"].tolist() == ["s1"]
    assert _written(source) == before


# --- the pose dataset ------------------------------------------------------------


def _yolo_case(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ds = converted_read_dataset(
        root / "ds",
        ("clip", "other"),
        group="",
        columns={"poseX0": 1.0, "poseY0": 2.0},
    )
    as_source_rows(ds, [("", "clip")])

    def manifests(*_args: object) -> list[dict[str, object]]:
        return [
            {
                "video_path": f"{stem}.mp4",
                "video_meta": {"width": 640, "height": 480},
                "files": [],
            }
            for stem in ("clip", "other")
        ]

    monkeypatch.setattr(prep, "get_frame_manifests", manifests)
    output = root / "out"

    _refused(
        ds,
        lambda: prep.tracks_to_yolo_pose(ds, "uniform", 1, output),
        ("", "clip"),
    )
    assert not output.exists()


# --- one case per opener ---------------------------------------------------------


type _CaseFn = Callable[[Path, pytest.MonkeyPatch], None]

CASES: Final[dict[tuple[str, str, str], _CaseFn]] = {
    (
        "core/dataset.py",
        "_EntryTracks.__call__",
        "read_parquet_table_columns",
    ): _labels_case,
    ("core/pipeline/upgrade_tracks.py", "upgrade_trex_tables", "exists"): _upgrade_case,
    (
        "core/pipeline/upgrade_tracks.py",
        "upgrade_trex_tables",
        "read_parquet_table",
    ): _upgrade_case,
    ("core/track_library/window.py", "read_window_table", "read_parquet"): _window_case,
    (
        "tracking/ops/assign_arenas.py",
        "AssignArenasOp.run",
        "value of read_parquet_table",
    ): _arenas_case,
    (
        "tracking/ops/assign_identities.py",
        "AssignIdentitiesOp._write_entry",
        "value of read_parquet_table",
    ): _scored_case,
    (
        "tracking/ops/assign_identities.py",
        "_reference_prototypes",
        "read_parquet_table_columns",
    ): _reference_case,
    (
        "tracking/ops/resample.py",
        "resample_one_entry",
        "value of read_parquet_table",
    ): _resample_case,
    ("tracking/pose_training/prep.py", "tracks_to_yolo_pose", "exists"): _yolo_case,
    (
        "tracking/pose_training/prep.py",
        "tracks_to_yolo_pose",
        "read_parquet",
    ): _yolo_case,
}


@pytest.mark.parametrize(
    "opener", REFUSING_OPENERS, ids=lambda opener: f"{opener[1]}-{opener[2]}"
)
def test_an_opener_refuses_a_source_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, opener: tuple[str, str, str]
) -> None:
    case = CASES.get(opener)
    assert case is not None, f"no refusal case for {opener}"

    case(tmp_path, monkeypatch)


def test_every_case_belongs_to_an_opener() -> None:
    assert set(CASES) <= set(REFUSING_OPENERS)


# --- what a refusal reports ------------------------------------------------------


def test_the_command_line_reports_the_refusal(tmp_path: Path) -> None:
    ds, variant = _chained_dataset(tmp_path)
    as_source_rows(ds, [MARKED])
    params = f'{{"source_tracks_run_id": "{variant}", "target_fps": 5.0}}'

    result = CliRunner().invoke(
        app,
        [
            "run",
            "-m",
            str(ds.manifest_path),
            "--kind",
            "resample-tracks",
            "--params",
            params,
            "--json",
        ],
    )

    assert result.exit_code != 0
    assert '"conflict"' in result.stdout
    assert "convert-tracks" in result.stdout


# --- a linked source row ---------------------------------------------------------


def test_a_linked_source_row_keeps_the_run_id_and_is_not_read(
    tmp_path: Path,
) -> None:
    library, _ = _chained_dataset(tmp_path / "library")
    stored = run_feature(
        copy_of(library, tmp_path / "stored copy"), ReceivedRowsFeature()
    ).run_id
    as_source_rows(library, [MARKED])
    copy = copy_of(library, tmp_path / "copy")

    result = run_feature(copy, ReceivedRowsFeature())

    assert result.run_id == stored
    assert result.failed_entries == (make_entry_key(*MARKED),)
    (event,) = latest_events(copy, "entry_error")
    # The event holds the error as JSON, which escapes the quotes of the remedy.
    message = str(event["error"]).replace('\\"', '"')
    assert "linked dataset" in message
    _assert_names(message, MARKED)
    assert run_drop_commands(message) == 1
    assert list(read_tracks_index(library)["sequence"]) == [STORED[1]]


# --- a linked source row counts as converted -------------------------------------


def test_a_conversion_counts_a_linked_source_row_as_done(tmp_path: Path) -> None:
    library, _ = _chained_dataset(tmp_path / "library")
    as_source_rows(library)
    copy = copy_of(library, tmp_path / "copy")

    outcome = copy.convert_all_tracks()

    assert outcome.ok
    assert read_tracks_index(copy).empty
    for table in row_tables(copy, index_records(tracks_rows(copy))):
        assert conversion_is_done(table, None, current=True)
        assert conversion_is_done(table, "source", current=True)
        assert not conversion_is_done(table, "table", current=True)
