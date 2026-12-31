"""The text that ``pipeline plan --estimate`` prints for the estimate of a step.

The cells of the ``memory`` and ``time`` columns, and the note under the table
that says why a figure is missing and which earlier run was measured.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mosaic.byte_sizes import format_size

if TYPE_CHECKING:
    from mosaic.core.pipeline.graph.wire import StepEstimateWire

__all__ = ["duration_text", "estimate_note", "memory_cell", "time_cell"]


def duration_text(seconds: float) -> str:
    """*seconds* as seconds below 90 s, minutes below 90 min, else hours."""
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def memory_cell(estimate: StepEstimateWire | None) -> str:
    """The memory figure and where it comes from, ``-`` without one."""
    if estimate is None or estimate.memory_bytes is None:
        return "-"
    figure = f"{format_size(estimate.memory_bytes)} {estimate.memory_source}"
    return f"at least {figure}" if estimate.memory_bound == "at_least" else figure


def time_cell(estimate: StepEstimateWire | None) -> str:
    """The time of the fit and that of the entries, ``-`` when neither is known."""
    if estimate is None:
        return "-"
    parts: list[str] = []
    if estimate.fit_seconds is not None:
        parts.append(f"{duration_text(estimate.fit_seconds)} fit")
    if estimate.apply_seconds is not None:
        part = duration_text(estimate.apply_seconds)
        workers = None if estimate.last_run is None else estimate.last_run.workers
        if workers is not None:
            part += f" ({workers} {'worker' if workers == 1 else 'workers'})"
        parts.append(part)
    return " + ".join(parts) or "-"


def estimate_note(estimate: StepEstimateWire) -> str:
    """What the two cells leave out, ``""`` when that is nothing.

    It says why a figure is missing, that the last run had other settings, the
    rows that a fit read and those of this step, and when and on which machine
    the last run finished.
    """
    last = estimate.last_run
    sentences: list[str] = []
    if last is not None and estimate.fit_seconds is not None:
        # With other rows unknown, no reason for a time says so.
        if not last.same_params and estimate.rows is None:
            sentences.append("The last fit had other settings.")
        if last.rows is not None and estimate.rows is not None:
            sentences.append(
                f"The fit read {last.rows:,} rows, and this step reads "
                f"{estimate.rows:,}."
            )
        sentences.append("A fit time is not scaled.")
    elif last is not None and not last.same_params and estimate.rows is None:
        sentences.append("The last run had other settings.")
    sentences.extend(_missing(estimate))
    if last is not None:
        where = f" on {last.machine}" if last.machine else ""
        day = last.finished_at[:10]
        sentences.append(f"The last run finished on {day}{where}.")
    text = " ".join(sentences)
    return text[:1].lower() + text[1:]


def _missing(estimate: StepEstimateWire) -> list[str]:
    """A sentence for each reason why a figure is missing."""
    memory, runtime = estimate.memory_reason, estimate.runtime_reason
    no_fit = estimate.fit_seconds is None
    no_apply = estimate.apply_seconds is None
    if memory and memory == runtime and no_fit and no_apply:
        return [_sentence("No calculated memory or time", memory)]
    sentences = [_sentence("No calculated memory", memory)] if memory else []
    if runtime:
        if no_fit and no_apply:
            what = "No time"
        elif no_apply:
            what = "No time for the entries"
        else:
            what = "No fit time"
        sentences.append(_sentence(what, runtime))
    return sentences


def _sentence(what: str, reason: str) -> str:
    """*what* and its *reason*, with the period that ends the sentence."""
    return f"{what}: {reason.rstrip('.')}."
