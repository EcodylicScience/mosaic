"""The recipe of two binned summaries of the tracks and the steps that read both.

For the tests of a declared merge in a recipe: the summaries ``x_mean`` and
``y_mean`` hold one row per ``(id, bin)`` of the entry, and each consumer step reads
them in that order.
"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = ["KEEP_AND_DROP", "joined_summaries"]

KEEP_AND_DROP: dict[str, object] = {"missing": "keep", "extra": "drop"}
"""A declared merge that keeps the rows of input 0 and drops later rows that match none."""

_BIN_SECONDS = 0.5


def _summary(step_id: str, column: str, filter_expr: str | None) -> dict[str, object]:
    """A binned ``individual-aggregate`` of *column* over the tracks."""
    params: dict[str, object] = {
        "columns": [column],
        "aggs": ["mean"],
        "bin_s": _BIN_SECONDS,
    }
    if filter_expr is not None:
        params["filter_expr"] = filter_expr
    return {
        "id": step_id,
        "type": "feature",
        "feature": "individual-aggregate",
        "inputs": ["tracks"],
        "params": params,
    }


def joined_summaries(
    *consumers: Mapping[str, object],
    join: Mapping[str, object] | None = None,
    second_filter: str | None = None,
) -> dict[str, object]:
    """The recipe document of ``x_mean``, ``y_mean`` and the *consumers*.

    Args:
        consumers: Feature steps. One that names no ``inputs`` reads ``x_mean``
            and then ``y_mean``.
        join: The merge that every consumer without a ``run`` declares, or
            ``None`` for none.
        second_filter: The ``filter_expr`` of ``y_mean``, which leaves out the
            rows it does not keep.
    """
    both: list[object] = [{"step": "x_mean"}, {"step": "y_mean"}]
    steps: list[object] = [
        _summary("x_mean", "X", None),
        _summary("y_mean", "Y", second_filter),
    ]
    for consumer in consumers:
        step = {"inputs": both, **consumer}
        if join is not None and "run" not in step:
            step["run"] = {"join": dict(join)}
        steps.append(step)
    return {"steps": steps}
