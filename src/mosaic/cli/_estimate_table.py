"""The text that ``pipeline plan --estimate`` prints for the estimate of a step.

The cells of the ``memory`` and ``time`` columns, and the note under the table
that says why a figure is missing and which earlier run was measured.
"""

from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

from mosaic.byte_sizes import format_size

if TYPE_CHECKING:
    from mosaic.core.pipeline.graph.wire import LastRunWire, StepEstimateWire

__all__ = ["duration_text", "estimate_note", "memory_cell", "time_cell"]


def duration_text(seconds: float) -> str:
    """*seconds* as seconds below 90 s, minutes below 90 min, else hours.

    A time above 0 and below 1 s is ``under 1 s``.
    """
    if 0 < seconds < 1:
        return "under 1 s"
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

    It says that the last run had other settings, the rows that a fit read and
    those of this step, why a figure is missing, and on which local day and
    machine the last run finished.
    """
    # The estimate that is given here has loaded this module already.
    from mosaic.core.pipeline.graph.estimates import OTHER_SETTINGS

    last = estimate.last_run
    fits = estimate.fit_seconds is not None
    runtime = estimate.runtime_reason
    sentences: list[str] = []
    # Said first beside a fit time and unknown rows, and then not again among the
    # reasons. A ready step without a fit time has it as its reason.
    if OTHER_SETTINGS in runtime and (fits or estimate.rows is None):
        sentences.append(f"The last {'fit' if fits else 'run'} had other settings.")
        runtime = (
            ""
            if runtime == OTHER_SETTINGS
            else runtime.replace(f"; {OTHER_SETTINGS}", "", 1)
        )
    if fits and last is not None:
        if last.rows is not None:
            read = f"The fit read {last.rows:,} rows"
            if estimate.rows is not None:
                read = f"{read}, and this step reads {estimate.rows:,}"
            sentences.append(f"{read}.")
        sentences.append("A fit time is not scaled.")
    sentences.extend(_missing(estimate, runtime))
    if last is not None:
        where = f" on {last.machine}" if last.machine else ""
        sentences.append(f"The last run finished on {_local_day(last)}{where}.")
    text = " ".join(sentences)
    return text[:1].lower() + text[1:]


def _local_day(last: LastRunWire) -> str:
    """The day on which *last* finished, in the local time zone."""
    try:
        return datetime.fromisoformat(last.finished_at).astimezone().date().isoformat()
    except ValueError:  # a run-log may hold a time that does not read
        return last.finished_at


def _missing(estimate: StepEstimateWire, runtime: str) -> list[str]:
    """A sentence for each reason why a figure is missing.

    *runtime* is what is left to say of why a time is unknown.
    """
    memory = estimate.memory_reason
    no_fit = estimate.fit_seconds is None
    no_apply = estimate.apply_seconds is None
    if memory and memory == runtime and no_apply:
        what = (
            "No calculated memory or time"
            if no_fit
            else "No calculated memory, and no time for the entries"
        )
        return [_sentence(what, memory)]
    # A step that waits and has no last run gives the memory reason first among
    # the reasons for its time, and it is said once.
    if memory:
        runtime = runtime.removeprefix(f"{memory}; ")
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
