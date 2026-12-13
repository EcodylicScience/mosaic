"""A whole-run finish record stamps the rows of a run-scoped index."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mosaic.core.pipeline.index_commit import read_index_frame
from mosaic.core.pipeline.row_families import apply_records
from mosaic.core.pipeline.rows_file import Finish
from mosaic.tracking.ops.trained_models import (
    TRAINED_MODEL_FAMILY,
    TrainedModelIndexRow,
    trained_model_index,
)

STAMP = "2026-12-12T08:00:00+00:00"


def _row(run_id: str) -> TrainedModelIndexRow:
    return TrainedModelIndexRow(
        run_id=run_id,
        kind="train-sleap",
        base_model="",
        base_run_id="",
        best_model_path="",
        metrics_path="",
        n_epochs=1,
        status="finished",
        abs_path=Path("models/train-sleap") / run_id,
    )


def _stamps(frame: pd.DataFrame) -> dict[str, str]:
    return dict(zip(frame["run_id"], frame["finished_at"], strict=True))


def _index_of(tmp_path: Path, run_ids: list[str]) -> pd.DataFrame:
    index = trained_model_index(tmp_path / "models" / "train-sleap" / "index.csv")
    index.ensure()
    index.append([_row(run_id) for run_id in run_ids])
    return read_index_frame(index.path)


def test_a_whole_run_finish_stamps_the_rows_of_that_run_and_no_other(
    tmp_path: Path,
) -> None:
    base = _index_of(tmp_path, ["r1", "r2"])
    finish = Finish(
        "models/train-sleap/index.csv", TRAINED_MODEL_FAMILY.name, "r1", None, STAMP
    )

    after = apply_records(base, [finish])

    assert _stamps(after) == {"r1": STAMP, "r2": ""}


def test_a_whole_run_finish_keeps_the_time_of_a_row_already_finished(
    tmp_path: Path,
) -> None:
    base = _index_of(tmp_path, ["r1", "r2"])
    first = Finish(
        "models/train-sleap/index.csv", TRAINED_MODEL_FAMILY.name, "r1", None, STAMP
    )
    again = Finish(
        "models/train-sleap/index.csv",
        TRAINED_MODEL_FAMILY.name,
        "r1",
        None,
        "2026-12-13T08:00:00+00:00",
    )

    after = apply_records(base, [first, again])

    assert _stamps(after) == {"r1": STAMP, "r2": ""}
