"""The commands that run work take the worker count, and refuse what it cannot mean.

``--workers`` belongs to the machine, so ``mosaic run`` and ``mosaic pipeline run``
accept it and a recipe does not. Each case drives the real command.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

import mosaic.cli._io as cli_io
import mosaic.core.pipeline.graph as graph_module
import mosaic.core.pipeline.ops as ops_module
import mosaic.core.pipeline.run as run_module
from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.parallelism import (
    MAX_WORKERS_CEILING,
    ParallelSettings,
    parallel_flags,
)
from mosaic.core.pipeline.types import Result
from tests.helpers import (
    CHAIN_RECIPE,
    calms21_dataset,
    copy_dataset,
    invoke_json,
    make_dataset,
    tracks_index_rows,
    tree_bytes,
)

runner = CliRunner()


class _Stopped(Exception):
    """Ends a command at the call under test, after its arguments are seen."""


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "ds")


def test_mosaic_run_hands_the_worker_flags_to_the_feature_run(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def run_feature(*_args: object, **kwargs: object) -> Result[str]:
        seen.update(kwargs)
        return Result(feature="speed-angvel", run_id="r1", execution_id="e1")

    monkeypatch.setattr(run_module, "run_feature", run_feature)

    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--feature",
            "speed-angvel",
            "--workers",
            "4",
            "--parallel-mode",
            "process",
            "--min-free-memory-fraction",
            "0.2",
            "--admission-margin",
            "1.5",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["parallel_workers"] == 4
    assert seen["parallel_mode"] == "process"
    assert seen["min_free_memory_fraction"] == 0.2
    assert seen["admission_margin"] == 1.5


def test_mosaic_run_without_workers_runs_in_turn(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def run_feature(*_args: object, **kwargs: object) -> Result[str]:
        seen.update(kwargs)
        return Result(feature="speed-angvel", run_id="r1", execution_id="e1")

    monkeypatch.setattr(run_module, "run_feature", run_feature)

    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--feature",
            "speed-angvel",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["parallel_workers"] is None
    assert seen["min_free_memory_fraction"] == 0.0
    assert seen["admission_margin"] == 0.0


def test_a_count_beyond_the_ceiling_is_refused_by_the_option(
    dataset: Dataset,
) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--feature",
            "speed-angvel",
            "--workers",
            str(MAX_WORKERS_CEILING + 1),
        ],
    )

    assert result.exit_code == 2


KNOB_FLAGS = [
    ["--parallel-mode", "process"],
    ["--min-free-memory-fraction", "0.2"],
    ["--admission-margin", "1.5"],
]
KNOB_IDS = ["mode", "floor", "margin"]


@pytest.mark.parametrize("flags", KNOB_FLAGS, ids=KNOB_IDS)
def test_a_knob_without_workers_takes_the_default_worker_count(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch, flags: list[str]
) -> None:
    seen: dict[str, object] = {}

    def run_feature(*_args: object, **kwargs: object) -> Result[str]:
        seen.update(kwargs)
        return Result(feature="speed-angvel", run_id="r1", execution_id="e1")

    monkeypatch.setattr(run_module, "run_feature", run_feature)
    monkeypatch.setattr(cli_io, "default_max_workers", lambda: 3)

    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--feature",
            "speed-angvel",
            *flags,
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["parallel_workers"] == 3
    assert seen["parallel_mode"] == (
        "process" if flags[0] == "--parallel-mode" else "thread"
    )
    assert seen["min_free_memory_fraction"] == (
        0.2 if flags[0] == "--min-free-memory-fraction" else 0.0
    )
    assert seen["admission_margin"] == (
        1.5 if flags[0] == "--admission-margin" else 0.0
    )


@pytest.mark.parametrize("flags", KNOB_FLAGS, ids=KNOB_IDS)
def test_a_knob_with_one_worker_is_refused(dataset: Dataset, flags: list[str]) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--feature",
            "speed-angvel",
            "--workers",
            "1",
            *flags,
        ],
    )

    assert result.exit_code == 1
    assert "--workers 1" in result.stderr
    assert "more than one worker" in result.stderr


def test_a_default_of_one_worker_runs_in_turn(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def run_feature(*_args: object, **kwargs: object) -> Result[str]:
        seen.update(kwargs)
        return Result(feature="speed-angvel", run_id="r1", execution_id="e1")

    monkeypatch.setattr(run_module, "run_feature", run_feature)
    monkeypatch.setattr(cli_io, "default_max_workers", lambda: 1)

    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--feature",
            "speed-angvel",
            "--parallel-mode",
            "process",
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["parallel_workers"] is None


def test_a_margin_under_one_is_refused(dataset: Dataset) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--feature",
            "speed-angvel",
            "--workers",
            "2",
            "--admission-margin",
            "0.5",
        ],
    )

    assert result.exit_code == 1
    assert "--admission-margin" in result.stderr
    assert "from 1 to 4" in result.stderr


def test_a_margin_under_one_is_refused_on_a_one_core_host(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli_io, "default_max_workers", lambda: 1)

    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--feature",
            "speed-angvel",
            "--admission-margin",
            "0.5",
        ],
    )

    assert result.exit_code == 1
    assert "--admission-margin" in result.stderr
    assert "from 1 to 4" in result.stderr


def test_a_margin_over_four_is_refused_by_the_option(dataset: Dataset) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--feature",
            "speed-angvel",
            "--workers",
            "2",
            "--admission-margin",
            "4.5",
        ],
    )

    assert result.exit_code == 2


def test_a_serial_op_run_takes_no_workers_and_the_refusal_names_the_op(
    dataset: Dataset,
) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--kind",
            "transcode",
            "--workers",
            "2",
        ],
    )

    assert result.exit_code == 1
    assert "transcode" in result.stderr
    assert "computes its entries in turn" in result.stderr


@pytest.mark.parametrize("flags", KNOB_FLAGS, ids=KNOB_IDS)
def test_a_serial_op_run_takes_no_knob_either(
    dataset: Dataset, flags: list[str]
) -> None:
    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--kind",
            "transcode",
            *flags,
        ],
    )

    assert result.exit_code == 1
    assert "transcode" in result.stderr
    for flag in (
        "--workers",
        "--parallel-mode",
        "--min-free-memory-fraction",
        "--admission-margin",
    ):
        assert flag in result.stderr


@pytest.mark.parametrize("kind", ["convert-tracks", "resample-tracks"])
def test_a_parallelizable_op_run_hands_the_worker_flags_to_the_op(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    seen: dict[str, object] = {}

    def run_op(*_args: object, **kwargs: object) -> str:
        seen.update(kwargs)
        raise _Stopped

    monkeypatch.setattr(ops_module, "run_op", run_op)

    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--kind",
            kind,
            "--workers",
            "4",
            "--parallel-mode",
            "process",
            "--min-free-memory-fraction",
            "0.2",
            "--admission-margin",
            "1.5",
        ],
    )

    assert isinstance(result.exception, _Stopped), result.output
    assert seen["parallel"] == ParallelSettings(
        workers=4,
        mode="process",
        min_free_memory_fraction=0.2,
        admission_margin=1.5,
    )


def test_an_op_run_without_worker_flags_runs_in_turn(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def run_op(*_args: object, **kwargs: object) -> str:
        seen.update(kwargs)
        raise _Stopped

    monkeypatch.setattr(ops_module, "run_op", run_op)

    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--kind",
            "convert-tracks",
        ],
    )

    assert isinstance(result.exception, _Stopped), result.output
    assert seen["parallel"] is None


def test_an_op_run_with_workers_writes_what_a_run_with_one_worker_writes(
    tmp_path: Path,
) -> None:
    files = {f"g{index}": {"a": {"s1": 4, "s2": 3}} for index in range(6)}
    base = calms21_dataset(tmp_path / "base", files)
    alone = copy_dataset(base, tmp_path / "alone")
    together = copy_dataset(base, tmp_path / "together")
    command = [
        "--kind",
        "convert-tracks",
        "--params",
        '{"source_format": "calms21_npy"}',
    ]

    first = invoke_json(["run", "-m", str(alone.manifest_path), *command, "--json"])
    second = invoke_json(
        [
            "run",
            "-m",
            str(together.manifest_path),
            *command,
            "--workers",
            "4",
            "--parallel-mode",
            "thread",
            "--json",
        ]
    )

    assert second["run_id"] == first["run_id"]
    assert tracks_index_rows(together) == tracks_index_rows(alone)
    assert tree_bytes(together.get_root("tracks")) == tree_bytes(
        alone.get_root("tracks")
    )


def test_pipeline_run_hands_the_worker_flags_to_the_run(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def run_pipeline(*_args: object, **kwargs: object) -> None:
        seen.update(kwargs)
        raise _Stopped

    monkeypatch.setattr(graph_module, "run_pipeline", run_pipeline)

    result = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--recipe",
            json.dumps(CHAIN_RECIPE),
            "--workers",
            "3",
            "--min-free-memory-fraction",
            "0.1",
            "--admission-margin",
            "2",
        ],
    )

    assert isinstance(result.exception, _Stopped)
    assert seen["parallel"] == ParallelSettings(
        workers=3, mode="thread", min_free_memory_fraction=0.1, admission_margin=2.0
    )


def test_pipeline_run_takes_the_default_worker_count_for_a_mode_alone(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def run_pipeline(*_args: object, **kwargs: object) -> None:
        seen.update(kwargs)
        raise _Stopped

    monkeypatch.setattr(graph_module, "run_pipeline", run_pipeline)
    monkeypatch.setattr(cli_io, "default_max_workers", lambda: 3)

    result = runner.invoke(
        app,
        [
            "pipeline",
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--recipe",
            json.dumps(CHAIN_RECIPE),
            "--parallel-mode",
            "process",
        ],
    )

    assert isinstance(result.exception, _Stopped)
    assert seen["parallel"] == ParallelSettings(workers=3, mode="process")


def test_pipeline_score_hands_the_admission_margin_to_the_scoring(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, object] = {}

    def score_heldout(*_args: object, **kwargs: object) -> None:
        seen.update(kwargs)
        raise _Stopped

    monkeypatch.setattr(graph_module, "score_heldout", score_heldout)
    answers = tmp_path / "answers.json"
    _ = answers.write_text(json.dumps({"models": {"speed": ["speed"]}}))

    result = runner.invoke(
        app,
        [
            "pipeline",
            "score",
            "--manifest",
            str(dataset.manifest_path),
            "--recipe",
            json.dumps(CHAIN_RECIPE),
            "--answers",
            str(answers),
            "--heldout",
            "held-out-group",
            "--out",
            str(tmp_path / "scored"),
            "--workers",
            "2",
            "--admission-margin",
            "1.5",
        ],
    )

    assert isinstance(result.exception, _Stopped), result.output
    assert seen["parallel"] == ParallelSettings(workers=2, admission_margin=1.5)


def test_the_argv_of_a_step_carries_the_margin_mosaic_run_hands_on(
    dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def run_feature(*_args: object, **kwargs: object) -> Result[str]:
        seen.update(kwargs)
        return Result(feature="speed-angvel", run_id="r1", execution_id="e1")

    monkeypatch.setattr(run_module, "run_feature", run_feature)
    flags = parallel_flags(ParallelSettings(workers=2, admission_margin=1.5))

    result = runner.invoke(
        app,
        [
            "run",
            "--manifest",
            str(dataset.manifest_path),
            "--feature",
            "speed-angvel",
            *flags,
            "--json",
        ],
    )

    assert result.exit_code == 0, result.output
    assert seen["admission_margin"] == 1.5
