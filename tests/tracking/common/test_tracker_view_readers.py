"""The readers of the tracker run indexes and the model indexes use the verified view.

A child plans from these indexes: which runs a tracker holds, which model a run id
names, which sleap rows a preparation cuts windows from. When one of them regresses
after the process verified it, because a stalled writer's late rename put an older
generation back, every reader still reads the verified frame.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.inventory._read import IndexReader
from mosaic.core.pipeline.inventory.model import InventoryScope
from mosaic.core.pipeline.models import (
    model_index_path,
    model_index_row,
    model_run_root,
)
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.generations import IndexGenerationStale
from mosaic.core.pipeline.graph import plan_pipeline
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE
from mosaic.tracking.common.index import (
    TrackerRunRowBase,
    list_tracker_runs,
    tracker_index_path,
)
from mosaic.tracking.inventory import register_inventory_contributors
from mosaic.tracking.litpose.dataset_runs import LitposeIndexRow
from mosaic.tracking.model_refs import (
    ModelNotFoundError,
    registered_run_root,
    resolve_model,
)
from mosaic.tracking.ops.prepared_datasets import prepared_dataset_records
from mosaic.tracking.sleap.dataset_runs import SleapIndexRow, sleap_index_path
from mosaic.tracking.trex.dataset_runs import TRexIndexRow
from mosaic.tracking.ultralytics_track.dataset_runs import UltralyticsIndexRow
from tests.helpers import (
    AddingCells,
    SteppedClock,
    add_tracks_variant,
    chain_recipe,
    commit_over,
    make_dataset,
    regress_cells,
    replace_file,
)

type Cells = Sequence[Mapping[str, str]]

TRACKED_RUN: Final = "tracker.0.1-aaaaaaaaaa"
SLEAP_RUN: Final = "sleap.1.6-0123456789"
MODEL_KIND: Final = "train-points"
PREPARED_KIND: Final = "prepare-training-data"
EMBEDDING_KIND: Final = "prepare-embedding-data"


@pytest.fixture(autouse=True)
def a_short_visibility_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "30")


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "ds")


def _tracker_rows(*sequences: str) -> Cells:
    return [
        {"run_id": TRACKED_RUN, "group": "", "sequence": sequence}
        for sequence in sequences
    ]


def _run_rows(*run_ids: str) -> Cells:
    return [
        {
            "run_id": run_id,
            "status": "finished",
            "best_model_path": f"models/{MODEL_KIND}/{run_id}/best.pt",
        }
        for run_id in run_ids
    ]


@dataclass(frozen=True, slots=True)
class Reader:
    """One reader of an index: where its index lies, its rows and what it reads."""

    name: str
    index: Callable[[Dataset], Path]
    older: Cells
    newer: Cells
    read: Callable[[Dataset], list[str]]
    expected: list[str]


def _listed_sequences(
    kind: str, row_cls: type[TrackerRunRowBase]
) -> Callable[[Dataset], list[str]]:
    def read(ds: Dataset) -> list[str]:
        return sorted(
            str(sequence)
            for sequence in list_tracker_runs(ds, kind, row_cls)["sequence"]
        )

    return read


def _tracker_reader(kind: str, row_cls: type[TrackerRunRowBase]) -> Reader:
    return Reader(
        f"list-{kind}-runs",
        lambda ds: tracker_index_path(ds, kind),
        _tracker_rows("a"),
        _tracker_rows("b"),
        _listed_sequences(kind, row_cls),
        ["a", "b"],
    )


def _model_row(ds: Dataset) -> list[str]:
    row = model_index_row(ds, MODEL_KIND, "r2")
    return [] if row is None else [row["run_id"]]


def _registered_root(ds: Dataset) -> list[str]:
    try:
        root = registered_run_root(ds, "r2", MODEL_KIND)
    except ModelNotFoundError:
        return []
    return [] if root is None else [root.name]


def _prepared_runs(ds: Dataset) -> list[str]:
    scope = InventoryScope(kinds=frozenset())
    records = prepared_dataset_records(ds, scope, IndexReader())
    return sorted(record.run_id for record in records)


READERS: Final = (
    _tracker_reader("trex", TRexIndexRow),
    _tracker_reader("sleap", SleapIndexRow),
    _tracker_reader("litpose", LitposeIndexRow),
    _tracker_reader("ultralytics", UltralyticsIndexRow),
    Reader(
        "model-index-row",
        lambda ds: model_index_path(ds, MODEL_KIND),
        _run_rows("r1"),
        _run_rows("r2"),
        _model_row,
        ["r2"],
    ),
    Reader(
        "registered-run-root",
        lambda ds: model_index_path(ds, MODEL_KIND),
        _run_rows("r1"),
        _run_rows("r2"),
        _registered_root,
        ["r2"],
    ),
    Reader(
        "prepared-dataset-records",
        lambda ds: model_index_path(ds, PREPARED_KIND),
        _run_rows("r1"),
        _run_rows("r2"),
        _prepared_runs,
        ["r1", "r2"],
    ),
)


@pytest.mark.parametrize("reader", READERS, ids=lambda reader: reader.name)
def test_a_regressed_index_reads_the_verified_frame(
    ds: Dataset, reader: Reader
) -> None:
    regress_cells(ds.base_dir, reader.index(ds), reader.older, reader.newer)

    assert reader.read(ds) == reader.expected


def test_a_regressed_sleap_index_gives_the_verified_rows_to_a_preparation(
    ds: Dataset,
) -> None:
    older = [{"run_id": SLEAP_RUN, "group": "", "sequence": "a", "slp_path": ""}]
    newer = [
        {
            "run_id": SLEAP_RUN,
            "group": "",
            "sequence": "b",
            "slp_path": "",
            "finished_at": "2026-01-01T00:00:00Z",
        }
    ]
    regress_cells(ds.base_dir, sleap_index_path(ds), older, newer)
    params = {
        "sleap_run_id": SLEAP_RUN,
        "train_entries": [{"sequence": "b"}],
        "val_entries": [{"sequence": "a"}],
    }

    with pytest.raises(ClassifiedError, match="no detections to cut windows from"):
        _ = run_op(ds, EMBEDDING_KIND, params)


def test_a_run_id_registered_twice_resolves_to_its_last_row(ds: Dataset) -> None:
    run_root = model_run_root(ds, MODEL_KIND, "r2")
    run_root.mkdir(parents=True)
    for name in ("first.pt", "second.pt"):
        _ = (run_root / name).write_bytes(name.encode())
    rows = [
        {
            "run_id": "r2",
            "status": "finished",
            "best_model_path": f"models/{MODEL_KIND}/r2/{name}",
        }
        for name in ("first.pt", "second.pt")
    ]
    commit_over(
        OS_VIEW,
        ds.base_dir,
        model_index_path(ds, MODEL_KIND),
        AddingCells(rows),
        SteppedClock(),
    )

    resolved = resolve_model(ds, "r2", MODEL_KIND)

    assert [artifact.root.name for artifact in resolved.artifacts] == ["second.pt"]


def _trex_index(ds: Dataset) -> Path:
    return tracker_index_path(ds, "trex")


def _model_index(ds: Dataset) -> Path:
    return model_index_path(ds, MODEL_KIND)


UNMATCHED: Final[tuple[tuple[Callable[[Dataset], Path], Cells], ...]] = (
    (_trex_index, _tracker_rows("seq_a")),
    (_model_index, _run_rows("r1")),
)


@pytest.mark.parametrize(
    ("index", "rows"), UNMATCHED, ids=["tracker-run", "trained-model"]
)
def test_planning_over_an_index_that_matches_no_record_refuses(
    ds: Dataset,
    index: Callable[[Dataset], Path],
    rows: Cells,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0.5")
    register_inventory_contributors()
    add_tracks_variant(
        ds, "convert-trex.0.2-1111111111", "seq_a", n_rows=12, std_format="mosaic_v1"
    )
    path = index(ds)
    commit_over(OS_VIEW, ds.base_dir, path, AddingCells(rows), SteppedClock())
    replace_file(path, path.read_bytes() + b"\n")

    with pytest.raises(IndexGenerationStale, match="--accept-current"):
        _ = plan_pipeline(ds, chain_recipe())
