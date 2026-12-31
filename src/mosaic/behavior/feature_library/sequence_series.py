"""What the sequence classifiers share: their train entries, runs and stretches.

``sequence-classifier`` and ``multi-head-classifier`` fit networks on runs of
consecutive labeled frames and apply them to the stretches of consecutive frames of
each series. They differ in their targets and in how a stretch becomes
probabilities, so each passes those in as a function. The rest is here once: the
train entries a templates run names, the cut of the labeled frames into runs, the
loop over the stretches of an entry and the rebuilding of a fitted network.

This module imports no torch. :func:`rebuild_network` imports it when called.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from mosaic.core.helpers import UNLABELED
from mosaic.core.individuals import iter_series
from mosaic.core.pipeline.index import DatasetRoots, feature_run_root
from mosaic.core.pipeline.inventory.params import (
    RunKey,
    RunParams,
    named_references,
)
from mosaic.core.pipeline.memory_need import (
    MemoryBound,
    MemoryNeed,
    StepInput,
    UnknownMemoryNeed,
)
from mosaic.core.pipeline.types import COLUMNS, DependencyLookup, InputStream
from mosaic.core.revision_labels import LabelInput
from mosaic.core.track_quality import consecutive_runs

from .classifier_common import (
    FIT_SCOPE_REMEDY,
    note_labeled_range,
    refuse_entries_outside_scope,
)
from .helpers import (
    check_memory_headroom,
    ensure_columns,
    entries_of_templates,
    entry_identity,
    feature_columns,
    iter_series_positions,
    payload_columns_of_footer,
    refuse_repeated_series_rows,
    train_entries_and_labeled_rows_of_templates,
)
from .sequence_heads import HeadConfig, assemble_network
from .sequence_training import TrainingRun, planned_fit_bytes

if TYPE_CHECKING:
    import numpy.typing as npt
    from torch import nn

__all__ = [
    "FIT_MEMORY_ADVICE",
    "collect_runs",
    "labeled_rows_memory_need",
    "labeled_rows_preflight",
    "predict_series",
    "rebuild_network",
    "reference_in",
    "templates_train_entries",
]

log = logging.getLogger(__name__)

FIT_MEMORY_ADVICE = "Name fewer columns with `columns`, or narrow the scope."
"""What a fit that does not fit in memory tells the user to change."""


def reference_in(params: RunParams, field: str) -> RunKey | None:
    """Return the run that the params field *field* of a run names, if it names one."""
    pairs, _ = named_references({field: params.params.get(field)})
    return next(iter(pairs), None)


def templates_train_entries(
    roots: DatasetRoots, params: RunParams
) -> list[tuple[str, str]] | str:
    """Return the train entries of the templates run that a run of *params* fitted on.

    Returns:
        The entries, or why they are unknown.
    """
    templates = reference_in(params, "templates")
    if templates is None:
        return "its params.json names no templates run"
    entries = entries_of_templates(
        feature_run_root(roots, *templates) / "templates.parquet", "train"
    )
    if entries is None:
        return (
            f"its templates run {templates[0]}/{templates[1]} has no "
            "template_provenance.parquet"
        )
    return entries


def _labeled_rows_need(
    n_frames: int,
    n_columns: int,
    *,
    target_row_bytes: int,
    per_frame: int,
    bound: MemoryBound = "about",
) -> MemoryNeed:
    """The memory of holding and standardizing *n_frames* labeled rows."""
    return MemoryNeed(
        n_bytes=planned_fit_bytes(
            n_frames,
            n_columns,
            target_row_bytes=target_row_bytes,
            per_frame=per_frame,
        ),
        what=(
            f"holding and standardizing the {n_frames:,} labeled rows of the "
            f"train entries, {n_columns} columns each,"
        ),
        advice=FIT_MEMORY_ADVICE,
        bound=bound,
    )


def labeled_rows_memory_need(
    step: StepInput,
    *,
    columns: Sequence[str] | None,
    target_row_bytes: int,
    per_frame: int = 0,
    bound: MemoryBound,
) -> MemoryNeed | UnknownMemoryNeed:
    """The figure of :func:`labeled_rows_preflight`, worked out before the fit runs.

    The labeled rows of the train entries are read from the provenance beside the
    templates file. The columns are those that the fit would read.

    Args:
        step: What the plan knows of the step.
        columns: The ``columns`` param of the classifier, or ``None`` for every
            payload column of the input.
        target_row_bytes: The bytes of one frame's targets that the figure counts.
        per_frame: The bytes the fit keeps for each frame besides the matrix and
            the targets.
        bound: How the figure relates to what the preflight counts.
    """
    if not step.fit_due:
        return UnknownMemoryNeed("No fit is due, so there is no fit memory to count.")
    templates = step.artifacts.get("templates")
    if templates is None:
        return UnknownMemoryNeed("The templates file of the fit is not known.")
    try:
        provenance = train_entries_and_labeled_rows_of_templates(templates)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        NotImplementedError,
    ):
        return UnknownMemoryNeed("The provenance of the templates cannot be read.")
    if provenance is None:
        return UnknownMemoryNeed(
            "The templates run left no template_provenance.parquet beside its "
            "templates."
        )
    _, labeled_rows = provenance
    if labeled_rows is None:
        return UnknownMemoryNeed(
            "The templates run did not count the labeled rows of its train entries."
        )
    if columns is None:
        if step.several_inputs:
            return UnknownMemoryNeed(
                "The step merges more than one input and columns is unset, so the "
                "number of columns is not known."
            )
        table = step.input_table()
        if isinstance(table, UnknownMemoryNeed):
            return table
        columns = payload_columns_of_footer(table)
        if not columns:
            return UnknownMemoryNeed("The input has no payload column to train on.")
    return _labeled_rows_need(
        sum(labeled_rows.values()),
        len(columns),
        target_row_bytes=target_row_bytes,
        per_frame=per_frame,
        bound=bound,
    )


def labeled_rows_preflight(
    name: str,
    labeled_rows: Mapping[tuple[str, str], int] | None,
    *,
    target_row_bytes: int,
    per_frame: int = 0,
) -> Callable[[int], None] | None:
    """Return the check that refuses a fit before it keeps its runs, or ``None``.

    The check counts the labeled rows of the train entries, over every series of
    each, with the runs they become and the arrays a fit builds from them
    (:func:`~mosaic.behavior.feature_library.sequence_training.planned_fit_bytes`).
    It reads the rows as a run of ``extract-labeled-templates`` counts them in its
    provenance, from the labels of that run. A run that a classifier's own labels
    cover more or less of, or that ``min_run`` drops, makes the count an estimate,
    and the check after the runs are held is the exact one.

    Args:
        name: The feature, which the refusal names.
        labeled_rows: The labeled rows of each train entry that has any, or ``None``
            where the templates run did not count them.
        target_row_bytes: The bytes of one frame's targets.
        per_frame: The bytes the fit keeps for each frame besides the matrix and
            the targets.

    Returns:
        A function of the number of columns that raises ``MemoryError`` when the
        estimate exceeds the memory left, or ``None`` when there are no counts and
        the check after the runs are held is the only one.
    """
    if labeled_rows is None:
        return None
    n_frames = sum(labeled_rows.values())

    def check(n_columns: int) -> None:
        need = _labeled_rows_need(
            n_frames,
            n_columns,
            target_row_bytes=target_row_bytes,
            per_frame=per_frame,
        )
        check_memory_headroom(need.n_bytes, name, need.what, need.advice)

    return check


def collect_runs[T: np.generic](
    inputs: InputStream,
    *,
    name: str,
    train_entries: Collection[tuple[str, str]],
    label_files: DependencyLookup,
    columns: list[str] | None,
    min_run: int,
    by_block: bool,
    targets_of: Callable[[LabelInput, pd.DataFrame], npt.NDArray[T]],
    preflight: Callable[[int], None] | None = None,
    output_names: Sequence[str] | None = None,
) -> tuple[list[str], list[TrainingRun[T]], dict[tuple[str, str], tuple[int, int]]]:
    """Stream the train entries and keep each run of consecutive labeled frames.

    Args:
        inputs: The entries of the step's scope.
        name: The feature, which a message names.
        train_entries: The entries to train on.
        label_files: The label file of each entry that has one, or its entry of a
            scoring revision.
        columns: The columns the network reads, or ``None`` for every numeric
            payload column of the first train entry.
        min_run: The fewest frames a run holds.
        by_block: Whether the fit cross-validates by block, which keeps each
            run's first frame and the labeled range of each entry.
        targets_of: The targets of the rows of one series, given its label file:
            one class index per frame (:data:`~mosaic.core.helpers.UNLABELED`
            where nothing scores it), or one target per frame and output (-1
            where nothing scores it). A frame is labeled when its class index is
            not ``UNLABELED``, or when any of its outputs is not -1.
        preflight: Called once with the number of columns, before the stream is
            read when *columns* names them, else when the first train entry that
            has labels has named them. It raises to refuse a fit that the memory
            cannot hold.
        output_names: The name of each output of a multi-output target, for the
            positive frames that the *min_run* cut drops. Outputs are named by
            position without it.

    Returns:
        The columns the network reads, the runs, each with the targets of its
        frames, and for cross-validation by block the labeled frames of each
        entry as ``(first, stop)``, from the first labeled frame of any of its
        series to one past the last. Without it the last is empty.

    Raises:
        ValueError: A train entry that has labels is missing from the stream.
        RuntimeError: No run is left.
        MemoryError: *preflight* refused the fit.
    """
    train = set(train_entries)
    runs: list[TrainingRun[T]] = []
    ranges: dict[tuple[str, str], tuple[int, int]] = {}
    seen: set[tuple[str, str]] = set()
    unlabeled_entries = 0
    too_short = 0
    dropped_frames = 0
    dropped_positives: npt.NDArray[np.int64] | None = None
    if columns is not None and preflight is not None:
        preflight(len(columns))
        preflight = None
    for _, df in inputs():
        entry = entry_identity(df)
        if entry not in train:
            continue
        seen.add(entry)
        label_file = label_files.get(entry)
        if label_file is None:
            unlabeled_entries += 1
            continue
        ensure_columns(df, [COLUMNS.frame_col])
        refuse_repeated_series_rows(df, name)
        if columns is None:
            columns = feature_columns(df)
        ensure_columns(df, columns)
        if preflight is not None:
            preflight(len(columns))
            preflight = None
        for _, rows in iter_series(df):
            targets = targets_of(label_file, rows)
            frames = rows[COLUMNS.frame_col].to_numpy()
            matrix = rows[columns].to_numpy(dtype=np.float32)
            labeled = (targets != UNLABELED).reshape(len(frames), -1).any(axis=1)
            if by_block:
                note_labeled_range(ranges, entry, frames, labeled)
            for start, stop in consecutive_runs(frames, labeled):
                if stop - start < min_run:
                    too_short += 1
                    dropped_frames += stop - start
                    if targets.ndim == 2:
                        positives = np.count_nonzero(targets[start:stop] == 1, axis=0)
                        dropped_positives = (
                            positives
                            if dropped_positives is None
                            else dropped_positives + positives
                        )
                    continue
                runs.append(
                    TrainingRun(
                        entry,
                        matrix[start:stop].copy(),
                        targets[start:stop].copy(),
                        int(frames[start]) if by_block else None,
                    )
                )
    refuse_entries_outside_scope(
        name,
        "train entries of the templates run",
        train_entries,
        label_files,
        seen,
        consequence="The model would train on fewer entries than its templates name.",
        remedy=FIT_SCOPE_REMEDY,
    )
    if unlabeled_entries or too_short:
        dropped = (
            f". The short runs hold {dropped_frames} labeled frames"
            f"{_positives_sentence(dropped_positives, output_names)}"
            if too_short
            else ""
        )
        log.warning(
            "[%s] %d train entries have no label file and %d runs are shorter than "
            "min_run %d. None of them train%s",
            name,
            unlabeled_entries,
            too_short,
            min_run,
            dropped,
        )
    if columns is None or not runs:
        msg = (
            f"[{name}] no run of {min_run} or more consecutive labeled "
            f"frames is left to train on: {unlabeled_entries} train entries have "
            f"no label file and {too_short} runs are shorter than min_run"
        )
        raise RuntimeError(msg)
    return columns, runs, ranges


def _positives_sentence(
    positives: npt.NDArray[np.int64] | None, names: Sequence[str] | None
) -> str:
    """The sentence that gives the positive frames of each output, or an empty one."""
    if positives is None:
        return ""
    labels = (
        list(names)
        if names is not None and len(names) == len(positives)
        else [f"output {index}" for index in range(len(positives))]
    )
    counts = ", ".join(
        f"{label} {int(count)}" for label, count in zip(labels, positives, strict=True)
    )
    return f". Positive frames per output: {counts}"


def predict_series(
    df: pd.DataFrame,
    choice: npt.NDArray[np.intp],
    n_outputs: int,
    frames_of: Callable[[int], npt.NDArray[np.float32]],
    predict: Callable[[int, npt.NDArray[np.float32]], npt.NDArray[np.float64]],
) -> npt.NDArray[np.float64]:
    """Predict each consecutive stretch of each series of *df* with the model that *choice* names.

    Args:
        df: The rows of one entry, with a ``frame`` column.
        choice: The index of the model that scores each row. A negative index
            names none, and leaves the row NaN.
        n_outputs: The width of the probabilities.
        frames_of: The frames of every row of *df*, standardized with the
            statistics of one model. Called once for each model *choice* names.
        predict: The probabilities of one stretch of consecutive frames, given
            the model's index and the stretch's rows of ``frames_of``.

    Returns:
        One row of probabilities for each row of *df*, in its order. A row in
        no series is NaN.
    """
    probabilities = np.full((len(df), n_outputs), np.nan)
    order = df[COLUMNS.frame_col].to_numpy()
    for index in np.unique(choice):
        if index < 0:
            continue
        needed = choice == index
        frames = frames_of(int(index))
        scored = np.full_like(probabilities, np.nan)
        for positions in iter_series_positions(df):
            if not needed[positions].any():
                continue
            for start, stop in consecutive_runs(
                order[positions], np.ones(len(positions), dtype=bool)
            ):
                stretch = positions[start:stop]
                scored[stretch] = predict(int(index), frames[stretch])
        probabilities[needed] = scored[needed]
    return probabilities


def rebuild_network(
    head: str,
    config: HeadConfig,
    *,
    input_dropout: float,
    n_features: int,
    n_outputs: int,
    weights: Mapping[str, npt.NDArray[np.float32]],
    device: str,
    activation: Literal["softmax", "sigmoid"] = "softmax",
    n_categories: int = 0,
    category_embedding: int = 0,
) -> nn.Module:
    """Return a fitted network on *device*, in evaluation mode.

    Args:
        head: The name of the head.
        config: The options of the head.
        input_dropout: The dropout on the frames.
        n_features: The columns of a frame.
        n_outputs: The outputs of the network.
        weights: The parameters and buffers by name, as
            :func:`~mosaic.behavior.feature_library.sequence_training.network_state` returns them.
        device: Where the network predicts.
        activation: What a refinement stage reads the logits before it through.
        n_categories: The categories of the items, 0 for a network without any.
        category_embedding: The columns of a category's embedding.
    """
    import torch

    network = assemble_network(
        head,
        config,
        input_dropout=input_dropout,
        n_features=n_features,
        n_classes=n_outputs,
        activation=activation,
        n_categories=n_categories,
        category_embedding=category_embedding,
    )
    _ = network.load_state_dict({k: torch.as_tensor(v) for k, v in weights.items()})
    network.to(device).eval()
    return network
