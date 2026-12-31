"""``plan_recipe`` estimates the rows, memory and time of its steps when asked.

The plan is a chain whose ``speed`` step has run, followed by temporal stacks
over it. A stack has a calculated memory figure, so little free memory makes it
warn.
"""

from __future__ import annotations

from collections.abc import Callable, Collection
from pathlib import Path
from typing import Final

import pytest

from mosaic.agent.mcp.local import LocalBackend
from mosaic.agent.mcp import spec as spec_module
from mosaic.agent.mcp.outputs import PlanPage, PlanPageStep
from mosaic.agent.mcp.spec import (
    MAX_RESULT_CHARS,
    SubmittedPipeline,
    call_tool,
    tool_spec,
)
from mosaic.agent.mcp.summaries import summarize
from mosaic.byte_sizes import format_size
from mosaic.core.dataset import Dataset
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline import graph
from mosaic.core.pipeline.error_envelope import ErrorEnvelope
from mosaic.core.pipeline.graph import Plan
from mosaic.core.pipeline.graph import estimates as estimates_module
from mosaic.core.pipeline.graph.estimates import PlanEstimates
from mosaic.core.pipeline.graph.wire import LastRunWire, Problem, StepEstimateWire
from mosaic.core.pipeline.input_size import (
    EntryFooters,
    footer_files,
    read_entry_footers,
)
from mosaic.core.pipeline.manifest import ManifestEntry
from tests.helpers import RecordingStarter, add_tracks_variant, make_dataset, run_speed

VARIANT: Final = "convert-trex.0.2-1111111111"
SEQUENCES: Final = ("seq_a", "seq_b", "seq_c", "seq_d")

ADVISED_PAGE: Final = 20
"""The page size that the tool and the guides name for an estimated plan."""


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    ds = make_dataset(tmp_path / "tracked", name="tracked")
    add_tracks_variant(ds, VARIANT, *SEQUENCES, n_rows=20, std_format="mosaic_v1")
    _ = run_speed(ds, 1)
    return ds


@pytest.fixture
def backend(dataset: Dataset) -> LocalBackend:
    return LocalBackend(
        [dataset.manifest_path], warm=False, start_driver=RecordingStarter()
    )


def _recipe(stacks: int = 4) -> dict[str, JsonValue]:
    """A complete ``speed`` step and *stacks* temporal stacks over it."""
    speed: dict[str, JsonValue] = {
        "id": "speed",
        "type": "feature",
        "feature": "speed-angvel",
        "inputs": ["tracks"],
        "params": {"step_size": 1},
    }
    return {
        "schema_version": 1,
        "name": "estimated",
        "steps": [
            speed,
            *(
                {
                    "id": f"stack{index}",
                    "type": "feature",
                    "feature": "temporal-stack",
                    "inputs": [{"step": "speed"}],
                    "params": {"half": 5 * (index + 1)},
                }
                for index in range(stacks)
            ),
        ],
    }


def _one_sequence_each() -> dict[str, JsonValue]:
    """``stack0`` and ``stack1`` over one sequence each, ``stack2`` over two."""
    return {
        "stack0": [["", "seq_a"]],
        "stack1": [["", "seq_b"]],
        "stack2": [["", "seq_c"], ["", "seq_d"]],
    }


def _free(monkeypatch: pytest.MonkeyPatch, available: int) -> None:
    """Report *available* bytes of free memory to the estimate."""
    monkeypatch.setattr(estimates_module, "usable_memory_bytes", lambda: (0, available))


def _plan(
    backend: LocalBackend,
    dataset: Dataset,
    recipe: dict[str, JsonValue] | None = None,
    **arguments: object,
) -> PlanPage:
    uuid = dataset.manifest.uuid
    assert uuid is not None
    page = call_tool(
        backend,
        "plan_recipe",
        {"dataset": uuid, "recipe": recipe or _recipe(), **arguments},
    )
    assert isinstance(page, PlanPage), page
    return page


def _pages(
    backend: LocalBackend,
    dataset: Dataset,
    limit: int,
    recipe: dict[str, JsonValue] | None = None,
    **arguments: object,
) -> list[PlanPage]:
    pages = [_plan(backend, dataset, recipe, limit=limit, **arguments)]
    while (cursor := pages[-1].next_cursor) is not None:
        pages.append(
            _plan(backend, dataset, recipe, limit=limit, cursor=cursor, **arguments)
        )
    return pages


def _steps(pages: list[PlanPage]) -> dict[str, PlanPageStep]:
    return {step.step: step for page in pages for step in page.steps}


def _memory_cautions(page: PlanPage) -> list[str]:
    return [caution.step for caution in page.cautions if caution.where == "memory"]


def _count_estimates(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    """Record each call of ``plan_estimates``."""
    calls: list[None] = []
    real = graph.plan_estimates

    def counted(
        ds: Dataset, plan: Plan, steps: Collection[str] | None = None
    ) -> PlanEstimates:
        calls.append(None)
        return real(ds, plan, steps)

    monkeypatch.setattr(graph, "plan_estimates", counted)
    return calls


def test_a_call_without_estimate_returns_no_figures(
    backend: LocalBackend, dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_estimates(monkeypatch)

    plain = _plan(backend, dataset)
    refused = _plan(backend, dataset, estimate=False)

    assert not calls
    assert all(step.estimate is None for step in (*plain.steps, *refused.steps))
    assert '"estimate"' not in plain.model_dump_json()
    assert "memory figure" not in summarize(plain)


def test_an_estimated_plan_has_the_figures_and_the_warning(
    backend: LocalBackend, dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _free(monkeypatch, 1)

    page = _plan(backend, dataset, estimate=True)

    steps = _steps([page])
    assert steps["speed"].estimate is None
    stack = steps["stack0"].estimate
    assert stack is not None
    assert stack.rows == 160
    assert stack.memory_source == "calculated"
    assert stack.memory_bytes is not None
    assert _memory_cautions(page) == ["stack0", "stack1", "stack2", "stack3"]
    summary = summarize(page)
    assert "4 with a memory figure" in summary
    assert "4 with a gap and its reason" in summary
    assert "would take about" in summary


def test_the_summary_counts_the_memory_figures_and_not_the_estimated_steps(
    backend: LocalBackend, dataset: Dataset
) -> None:
    recipe = _recipe(2)
    heading: dict[str, JsonValue] = {
        "id": "heading",
        "type": "feature",
        "feature": "heading",
        "inputs": ["tracks"],
    }
    steps = recipe["steps"]
    assert isinstance(steps, list)
    steps.append(heading)

    page = _plan(backend, dataset, recipe, estimate=True)

    estimate = _steps([page])["heading"].estimate
    assert estimate is not None and estimate.memory_bytes is None
    assert "3 step(s) are estimated, 2 with a memory figure" in summarize(page)


def test_a_refused_estimated_page_says_that_estimate_can_be_left_out(
    backend: LocalBackend, dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(spec_module, "MAX_RESULT_CHARS", 100)
    uuid = dataset.manifest.uuid
    assert uuid is not None
    arguments = {"dataset": uuid, "recipe": _recipe(), "limit": 1}

    plain = call_tool(backend, "plan_recipe", arguments)
    estimated = call_tool(backend, "plan_recipe", {**arguments, "estimate": True})

    assert isinstance(plain, ErrorEnvelope) and isinstance(estimated, ErrorEnvelope)
    advice = "If limit 1 is refused too, leave out estimate."
    assert advice not in plain.message
    assert advice in estimated.message
    assert estimated.detail is not None
    assert estimated.detail["narrow_with"] == ["limit"]


def test_the_first_page_holds_every_warning_and_a_later_page_its_own_figures(
    backend: LocalBackend, dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _free(monkeypatch, 1)
    whole = _steps([_plan(backend, dataset, estimate=True)])

    pages = _pages(backend, dataset, 2, estimate=True)

    assert _memory_cautions(pages[0]) == ["stack0", "stack1", "stack2", "stack3"]
    assert all(page.cautions == () for page in pages[1:])
    paged = _steps(pages)
    assert list(paged) == list(whole)
    for step_id, step in paged.items():
        assert step.estimate == whole[step_id].estimate


def test_a_later_page_reads_no_footer_of_another_step(
    backend: LocalBackend, dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _plan(
        backend, dataset, limit=3, estimate=True, step_entries=_one_sequence_each()
    )
    assert first.next_cursor is not None
    read: list[str] = []

    def recording(entry: ManifestEntry) -> EntryFooters:
        read.extend(path.name for path in footer_files([entry]))
        return read_entry_footers(entry)

    monkeypatch.setattr(estimates_module, "read_entry_footers", recording)

    later = _plan(
        backend,
        dataset,
        limit=3,
        cursor=first.next_cursor,
        estimate=True,
        step_entries=_one_sequence_each(),
    )

    assert [step.step for step in later.steps] == ["stack2", "stack3"]
    # stack3 reads every sequence, stack2 two of them, and stack0 and stack1
    # are not read at all.
    assert sorted(read) == sorted(
        [f"{name}.parquet" for name in ("seq_c", "seq_d", *SEQUENCES)]
    )


def test_a_stack_over_the_file_limit_is_blank_with_the_same_reason_on_its_own_page(
    backend: LocalBackend, dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    _free(monkeypatch, 1)
    scopes = _one_sequence_each()
    recipe = _recipe(3)
    unlimited = _plan(backend, dataset, recipe, estimate=True, step_entries=scopes)
    assert "stack2" in _memory_cautions(unlimited)
    monkeypatch.setattr(estimates_module, "FILE_LIMIT", 2)

    whole = _steps(
        [_plan(backend, dataset, recipe, estimate=True, step_entries=scopes)]
    )
    pages = _pages(backend, dataset, 3, recipe, estimate=True, step_entries=scopes)

    assert [step.step for step in pages[1].steps] == ["stack2"]
    stack = pages[1].steps[0].estimate
    assert stack is not None
    assert stack.memory_bytes is None
    assert "limit of 2 input files" in stack.memory_reason
    assert stack == whole["stack2"].estimate
    assert _memory_cautions(pages[0]) == ["stack0", "stack1"]


def test_every_figure_above_the_share_on_any_page_has_its_caution_on_the_first(
    backend: LocalBackend, dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes = [
        step.estimate.memory_bytes
        for step in _plan(backend, dataset, estimate=True).steps
        if step.estimate is not None and step.estimate.memory_bytes is not None
    ]
    # Free memory that the two smallest stacks fit in and the others do not.
    available = int(sorted(sizes)[1] / 0.8) + 1
    _free(monkeypatch, available)

    pages = _pages(backend, dataset, 1, estimate=True)

    above = [
        step_id
        for step_id, step in _steps(pages).items()
        if step.estimate is not None
        and step.estimate.memory_source == "calculated"
        and step.estimate.memory_bytes is not None
        and step.estimate.memory_bytes > 0.8 * available
    ]
    assert above == ["stack2", "stack3"]
    assert _memory_cautions(pages[0]) == above


def _longest_estimate() -> StepEstimateWire:
    """A step with a memory figure and the longest fixed reasons of its times."""
    return StepEstimateWire(
        rows=999_999_999_999,
        memory_bytes=999_999_999_999,
        memory_source="calculated",
        memory_bound="at_least",
        memory_reason="",
        fit_seconds=None,
        apply_seconds=None,
        runtime_reason=(
            "the last run may be one attempt of several, such as a task of a "
            "job array; its fit record cannot be read: [Errno 13] Permission "
            "denied: '/srv/datasets/a-long-dataset-name/features/"
            "a-long-storage-name/0.1-0123456789/fit_scope.json'"
        ),
        last_run=LastRunWire(
            run_id="0.1-0123456789",
            finished_at="2000-01-01T00:00:00.000000+00:00",
            same_params=False,
            rows=999_999_999_999,
            wall_seconds=123_456.789012,
            peak_rss_bytes=999_999_999_999,
            workers=128,
            parallel_mode="process",
            machine="AMD EPYC 9754 128-Core Processor, 256 CPUs",
        ),
    )


def _longest_caution(step_id: str) -> Problem:
    """A caution with the longest advice of a feature, the one of ``xgboost``."""
    size = format_size(999_999_999_999)
    return Problem(
        step_id,
        "memory",
        f"fitting 11 models on 999,999,999 rows of 10000 columns would take "
        f"about {size} at its peak. The run refuses more than 80% of the free "
        f"memory, and this machine has {size} free now. Another machine may "
        "have more. Set max_rows_per_class, draw fewer templates (n_per_class "
        "in extract-labeled-templates), name fewer columns there with "
        "`columns`, or lower cv_folds.",
    )


def _longest_estimates(warned: int) -> Callable[..., PlanEstimates]:
    """The longest estimate for every stack, and a caution for the first *warned*."""

    def estimated(
        ds: Dataset, plan: Plan, steps: Collection[str] | None = None
    ) -> PlanEstimates:
        stacks = [
            planned.step_id for planned in plan.steps if planned.step_id != "speed"
        ]
        wanted = stacks if steps is None else [s for s in stacks if s in steps]
        return PlanEstimates(
            steps={step_id: _longest_estimate() for step_id in wanted},
            cautions=tuple(_longest_caution(s) for s in stacks[:warned]),
        )

    return estimated


def test_estimated_pages_of_the_advised_size_fit_the_result_limit(
    backend: LocalBackend, dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The stacks of the first page warn, 19 of the 39. With all 39 warned, a
    # page of 20 steps passes the limit: page 1 holds the warnings of every step.
    monkeypatch.setattr(graph, "plan_estimates", _longest_estimates(ADVISED_PAGE - 1))
    recipe = _recipe(2 * ADVISED_PAGE - 1)

    pages = _pages(backend, dataset, ADVISED_PAGE, recipe, estimate=True)

    assert [len(page.steps) for page in pages] == [ADVISED_PAGE, ADVISED_PAGE]
    assert len(_memory_cautions(pages[0])) == ADVISED_PAGE - 1
    assert all(len(page.model_dump_json()) <= MAX_RESULT_CHARS for page in pages)
    spec = tool_spec("plan_recipe")
    assert spec is not None
    assert f"limit about {ADVISED_PAGE}" in spec.description
    assert f"limit about {ADVISED_PAGE}" in str(spec.input_schema()["properties"])


def test_every_page_carries_the_fingerprint_of_the_plan_without_estimates(
    backend: LocalBackend, dataset: Dataset
) -> None:
    plain = _plan(backend, dataset)

    pages = _pages(backend, dataset, 2, estimate=True)

    assert len(pages) == 3
    assert {page.fingerprint for page in pages} == {plain.fingerprint}


def test_a_submission_computes_no_estimates(
    backend: LocalBackend, dataset: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _count_estimates(monkeypatch)
    page = _plan(backend, dataset, estimate=True)
    assert len(calls) == 1
    uuid = dataset.manifest.uuid
    assert uuid is not None

    submitted = call_tool(
        backend,
        "submit_pipeline",
        {"dataset": uuid, "recipe": _recipe(), "plan_fingerprint": page.fingerprint},
    )

    assert not isinstance(submitted, ErrorEnvelope), submitted
    assert isinstance(submitted, SubmittedPipeline)
    assert len(calls) == 1
