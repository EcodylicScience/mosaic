"""Training of a sequence network: the batches, the loop and the determinism around it.

A network trains on random crops of the runs of consecutive labeled frames, and
predicts a whole series in one pass. The batches come from a numpy generator, so
which frames a batch holds does not depend on the device. The network's own
randomness (its initial weights and its dropout) comes from torch's generator,
which :func:`seed_torch` seeds for each model.

The order of the random draws is part of what a run id names. Changing it, the loop
or the standardizer changes the numbers a seed gives, and bumps the version of the
feature.

This module imports no torch. The functions that need it import it when called.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
from collections.abc import Callable, Generator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, Protocol, runtime_checkable

import numpy as np

from .classifier_common import RunningMoments, balanced_class_weights, standardize

if TYPE_CHECKING:
    from contextlib import AbstractContextManager

    import numpy.typing as npt
    from torch import Tensor, nn

__all__ = [
    "OutputBlocks",
    "Sampler",
    "StagedNetwork",
    "TrainingRun",
    "apply_device_for",
    "class_weights",
    "cross_entropy_loss",
    "deterministic_torch",
    "exceeds_cudnn_rnn_limit",
    "fit_peak_bytes",
    "planned_fit_bytes",
    "holds_recurrent_module",
    "masked_bce_loss",
    "network_state",
    "predict_probabilities",
    "run_statistics",
    "seed_torch",
    "stack_runs",
    "sub_seed",
    "torch_threads",
    "train_network",
]

CUBLAS_WORKSPACE: Final = ":4096:8"
"""The setting that makes cuBLAS deterministic, which torch's deterministic mode demands."""

CHECK_EVERY: Final = 50
"""Steps between two looks at the cancel token."""

_CUDNN_RNN_MAX_STEPS: Final = 65_535
"""The longest sequence that cuDNN's recurrent kernels take in one pass."""


@dataclass(frozen=True, slots=True)
class TrainingRun[T: np.generic]:
    """A stretch of consecutive labeled frames of one series.

    Attributes:
        entry: The ``(group, sequence)`` it comes from.
        x: The frames, one row each, as they are in the table.
        y: The target of each frame: its class index in the order of the model's
            classes, or one target per output.
        first_frame: The ``frame`` of its first row, which the rows then follow
            one by one. Set only where a fit cuts runs by frame, for
            cross-validation by block.
    """

    entry: tuple[str, str]
    x: npt.NDArray[np.float32]
    y: npt.NDArray[T]
    first_frame: int | None = None


def sub_seed(seed: int, role: str, index: int) -> int:
    """Return a seed for one model of a run, from the run's seed.

    The full model of a run uses the run's seed itself. A fold model uses
    ``sub_seed(seed, "fold", k)``, so that no two models of two runs of
    neighboring seeds share one.
    """
    digest = hashlib.sha256(json.dumps([seed, role, index]).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def class_weights(
    counts: npt.NDArray[np.intp], how: Literal["sqrt", "balanced", "none"]
) -> npt.NDArray[np.float64]:
    """Return the weight of each class in the loss, from its frames in the training runs.

    ``balanced`` weights a class by the inverse of its frequency, ``sqrt`` by the
    square root of that, and both are scaled to a mean of 1 over the classes the
    training runs hold. A class with no frame has weight 0: it is never a target.

    Args:
        counts: The training frames of each class.
        how: The weighting.
    """
    present = counts > 0
    if how == "none":
        return present.astype(np.float64)
    weights = balanced_class_weights(counts)
    if how == "sqrt":
        weights = np.sqrt(weights)
    return weights / weights[present].mean()


@dataclass(frozen=True, slots=True)
class Sampler:
    """Draws batches of crops from runs laid end to end in one array.

    A batch is ``batch_size`` crops of the runs, each run drawn with a probability
    proportional to its length and with replacement, each crop starting uniformly
    inside its run. The crops are cut to the shortest crop of the batch.

    Attributes:
        offsets: Where each run starts in the array.
        lengths: The frames of each run.
        crop_length: The longest crop.
        batch_size: The crops in a batch.
    """

    offsets: npt.NDArray[np.intp]
    lengths: npt.NDArray[np.intp]
    crop_length: int
    batch_size: int

    @classmethod
    def of(
        cls, lengths: npt.NDArray[np.intp], crop_length: int, batch_size: int
    ) -> Sampler:
        """Return the sampler of runs of these *lengths*, laid end to end in this order."""
        ends = np.cumsum(lengths)
        return cls(
            offsets=(ends - lengths).astype(np.intp),
            lengths=lengths,
            crop_length=crop_length,
            batch_size=batch_size,
        )

    def draw(
        self, rng: np.random.Generator, probabilities: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.intp], int]:
        """Return the first frame of each crop of a batch and the length they share.

        The order of the draws is fixed: one call chooses every run of the batch,
        then one call per crop, in the order chosen, places its start.
        """
        chosen = rng.choice(len(self.lengths), self.batch_size, p=probabilities)
        starts = np.empty(self.batch_size, dtype=np.intp)
        shortest = self.crop_length
        for slot, run in enumerate(chosen):
            run_length = int(self.lengths[run])
            crop = min(self.crop_length, run_length)
            shortest = min(shortest, crop)
            starts[slot] = int(self.offsets[run]) + int(
                rng.integers(0, run_length - crop + 1)
            )
        return starts, shortest

    def probabilities(self) -> npt.NDArray[np.float64]:
        """Return the chance of each run, proportional to its length."""
        return self.lengths / self.lengths.sum()


@contextlib.contextmanager
def torch_threads(n_threads: int) -> Generator[None]:
    """Run a block with torch's CPU thread count set to *n_threads*, then restore it."""
    import torch

    previous = torch.get_num_threads()
    torch.set_num_threads(n_threads)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


def apply_device_for(
    requested: Literal["auto", "cpu", "cuda"], device: Literal["cpu", "cuda"]
) -> Literal["cpu", "cuda"]:
    """Return the device a fitted network predicts on.

    Args:
        requested: The ``apply_device`` setting. ``cpu`` and ``cuda`` are returned
            as given. ``auto`` follows *device* where CUDA exists and is ``cpu``
            on a host without it.
        device: The device the step trains on.
    """
    if requested != "auto":
        return requested
    if device == "cuda":
        import torch

        if torch.cuda.is_available():
            return "cuda"
    return "cpu"


@contextlib.contextmanager
def deterministic_torch(*, device: str, n_threads: int) -> Generator[None]:
    """Run a block under the settings that make a fit repeat, then restore them.

    Torch's deterministic algorithms are on, with a warning and not an error where
    an operation has no deterministic form, cuDNN is deterministic with its
    benchmark off, and the CPU runs ``n_threads`` threads. On CUDA the
    cuBLAS workspace variable is set before the first CUDA call of the process. A
    process that already used CUDA warns and goes on. The results are equal on the
    CPU at one thread count. They are not promised equal across thread counts.
    """
    import warnings

    import torch

    previous_algorithms = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    previous_cudnn = (
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
    )
    set_workspace = False
    if device == "cuda":
        if torch.cuda.is_initialized() and "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
            warnings.warn(
                "CUDA was initialized before the fit, so cuBLAS may not be "
                "deterministic. Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before the "
                "process starts",
                stacklevel=2,
            )
        elif "CUBLAS_WORKSPACE_CONFIG" not in os.environ:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE
            set_workspace = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        with torch_threads(n_threads):
            yield
    finally:
        torch.use_deterministic_algorithms(
            previous_algorithms, warn_only=previous_warn_only
        )
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = (
            previous_cudnn
        )
        if set_workspace:
            _ = os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


class _Loss(Protocol):
    """The part of a loss tensor that the loop calls."""

    def backward(self) -> None: ...


class _Optimizer(Protocol):
    """The part of an optimizer that the loop calls."""

    def step(self) -> None: ...


def backpropagate(loss: _Loss) -> None:
    """Differentiate *loss*, through a signature that the type checker can read."""
    loss.backward()


def advance(optimizer: _Optimizer) -> None:
    """Take an optimizer step, through a signature that the type checker can read."""
    optimizer.step()


@runtime_checkable
class StagedNetwork(Protocol):
    """A network that returns the logits of each of its stages, the last one predicting."""

    def stage_logits(
        self, x: Tensor, category: Tensor | None = None
    ) -> list[Tensor]: ...


def seed_torch(seed: int, *, device: str) -> None:
    """Seed torch's generators for the CPU and, on ``cuda``, for every GPU."""
    import torch

    _ = torch.default_generator.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)


def cross_entropy_loss(
    weights: npt.NDArray[np.float64], label_smoothing: float
) -> Callable[[Tensor, Tensor], Tensor]:
    """Return the loss of a network of one class per frame: weighted cross-entropy.

    The loss reads the logits of one stage ``(B, T, C)`` and the class index of each
    frame ``(B, T)``, and returns the mean over the frames, each weighted by the
    weight of its class and smoothed by *label_smoothing*.

    Args:
        weights: The weight of each class in the loss.
        label_smoothing: The share of each target spread evenly over the classes.
    """
    import torch
    import torch.nn.functional as functional

    on_device: dict[torch.device, Tensor] = {}

    def loss(logits: Tensor, target: Tensor) -> Tensor:
        if logits.device not in on_device:
            on_device[logits.device] = torch.as_tensor(weights.astype(np.float32)).to(
                logits.device
            )
        n_classes = logits.shape[-1]
        return functional.cross_entropy(
            logits.reshape(-1, n_classes),
            target.reshape(-1),
            weight=on_device[logits.device],
            label_smoothing=label_smoothing,
        )

    return loss


def masked_bce_loss(
    pos_weight: npt.NDArray[np.float32],
) -> Callable[[Tensor, Tensor], Tensor]:
    """Return the loss of a network of one sigmoid per output: binary cross-entropy.

    The loss reads the logits of one stage ``(B, T, O)`` and the targets ``(B, T, O)``
    of ``1``, ``0`` and ``-1`` for a cell no label scores. It counts the cells of
    ``0`` or ``1`` and returns their mean, so an unscored cell moves no weight. A
    batch without such a cell gives ``0``.

    Args:
        pos_weight: The weight of a positive cell of each output, ``(O,)``.
    """
    import torch
    import torch.nn.functional as functional

    on_device: dict[torch.device, Tensor] = {}

    def loss(logits: Tensor, target: Tensor) -> Tensor:
        if logits.device not in on_device:
            on_device[logits.device] = torch.as_tensor(pos_weight).to(logits.device)
        scored = (target == 0) | (target == 1)
        cells = functional.binary_cross_entropy_with_logits(
            logits,
            target.clamp(min=0).to(logits.dtype),
            pos_weight=on_device[logits.device],
            reduction="none",
        )
        return (cells * scored).sum() / scored.sum().clamp(min=1)

    return loss


def run_statistics[T: np.generic](
    runs: Sequence[TrainingRun[T]], n_columns: int, *, min_std: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return the mean and the standard deviation of each column over the frames of *runs*.

    The runs are added one at a time, so only one of them is ever held as float64.

    Args:
        runs: The training runs.
        n_columns: The columns of each run's frames.
        min_std: The spread under which a column counts as constant.
    """
    moments = RunningMoments(n_columns)
    for run in runs:
        moments.add(run.x.astype(np.float64))
    return moments.standardizer(min_std=min_std)


def stack_runs[T: np.generic](
    runs: Sequence[TrainingRun[T]],
    mean: npt.NDArray[np.float64],
    std: npt.NDArray[np.float64],
    clip: float | None,
) -> tuple[npt.NDArray[np.float32], npt.NDArray[T]]:
    """Return the standardized frames and the targets of *runs*, laid end to end.

    Each array is allocated once and filled run by run, and a run is standardized
    in float64 alone, so that no copy of the whole training set is ever held.

    Args:
        runs: The training runs.
        mean: The mean of each column.
        std: The standard deviation of each column.
        clip: The bound that standardized values are limited to, or ``None``.
    """
    n_frames = sum(len(run.y) for run in runs)
    first = runs[0]
    frames = np.empty((n_frames, first.x.shape[1]), dtype=np.float32)
    targets = np.empty((n_frames, *first.y.shape[1:]), dtype=first.y.dtype)
    at = 0
    for run in runs:
        stop = at + len(run.y)
        frames[at:stop] = standardize(run.x.astype(np.float64), mean, std, clip)
        targets[at:stop] = run.y
        at = stop
    return frames, targets


def _stack_bytes(
    n_frames: int, n_columns: int, target_bytes: int, per_frame: int
) -> int:
    """Return the bytes of the float32 matrix of *n_frames*, their targets and *per_frame* of each."""
    return (
        n_frames * n_columns * np.dtype(np.float32).itemsize
        + target_bytes
        + n_frames * per_frame
    )


def fit_peak_bytes[T: np.generic](
    runs: Sequence[TrainingRun[T]], n_columns: int, *, per_frame: int = 0
) -> int:
    """Return the bytes a fit allocates on top of the *runs* it already holds.

    It counts the standardized float32 matrix of :func:`stack_runs`, its copy of the
    targets, *per_frame* bytes for each frame of whatever else the fit keeps, and
    the most that the statistics take at once: four float64 copies and a boolean
    mask of the longest run.

    Args:
        runs: The training runs, held.
        n_columns: The columns of each run's frames.
        per_frame: The bytes the fit keeps for each frame besides the matrix and
            the targets.
    """
    n_frames = sum(len(run.y) for run in runs)
    longest = max(len(run.y) for run in runs)
    return _stack_bytes(
        n_frames, n_columns, sum(run.y.nbytes for run in runs), per_frame
    ) + longest * n_columns * (4 * np.dtype(np.float64).itemsize + 1)


def planned_fit_bytes(
    n_frames: int, n_columns: int, *, target_row_bytes: int, per_frame: int = 0
) -> int:
    """Return the bytes a fit takes of the memory it is offered, runs included.

    It counts the runs that ``collect_runs`` keeps (a float32 copy of each run's
    frames and its targets) and the standardized matrix and targets that
    :func:`stack_runs` builds from them, with *per_frame* bytes for each frame of
    whatever else the fit keeps. It leaves out the statistics term of
    :func:`fit_peak_bytes`, which needs the length of the longest run.

    Args:
        n_frames: The frames the runs hold, or an upper bound of them.
        n_columns: The columns of each run's frames.
        target_row_bytes: The bytes of one frame's targets.
        per_frame: The bytes the fit keeps for each frame besides the matrix and
            the targets.
    """
    targets = n_frames * target_row_bytes
    return _stack_bytes(n_frames, n_columns, targets, 0) + _stack_bytes(
        n_frames, n_columns, targets, per_frame
    )


@dataclass(frozen=True, slots=True)
class OutputBlocks:
    """The network's outputs as blocks side by side, of which a frame's targets fill one.

    Attributes:
        count: The blocks. A network of ``count * width`` outputs is trained on
            targets of ``width`` columns.
        of_frame: The block of each frame, which a crop takes from its first frame.
    """

    count: int
    of_frame: npt.NDArray[np.intp]


def _to_device(batch: Tensor, device: str) -> Tensor:
    """Return *batch* on *device*."""
    return batch.to(device, non_blocking=True)


def _first_frames(
    per_frame: npt.NDArray[np.intp], starts: npt.NDArray[np.intp], device: str
) -> Tensor:
    """Return the value of *per_frame* at the first frame of each crop, as int64 on *device*."""
    import torch

    return _to_device(
        torch.as_tensor(np.asarray(per_frame[starts], dtype=np.int64)), device
    )


def _place_in_blocks(target: Tensor, block: Tensor, count: int) -> Tensor:
    """Return *target*, ``(B, T, width)``, in block ``block[b]`` of crop ``b`` of *count* blocks.

    Every cell of another block is -1, the value of a cell no label scores.
    """
    import torch

    n_crops, n_frames, width = target.shape
    placed = target.new_full((n_crops, n_frames, count, width), -1)
    placed[torch.arange(n_crops, device=target.device), :, block] = target
    return placed.reshape(n_crops, n_frames, count * width)


def train_network(
    network: nn.Module,
    frames: npt.NDArray[np.float32],
    targets: npt.NDArray[np.intp] | npt.NDArray[np.int8],
    sampler: Sampler,
    loss: Callable[[Tensor, Tensor], Tensor],
    *,
    steps: int,
    learning_rate: float,
    weight_decay: float,
    pct_start: float,
    grad_clip: float,
    seed: int,
    device: str,
    check: Callable[[], None],
    categories: npt.NDArray[np.intp] | None = None,
    blocks: OutputBlocks | None = None,
) -> None:
    """Train *network* in place on random crops of *frames*.

    The loop is AdamW under a one-cycle schedule, *loss* of each stage's logits and
    the target crop, gradients clipped to *grad_clip*, and the weights of the last
    step kept. Each stage of the network has a loss of its own, and the loop trains
    on their mean. The generator of the batches is seeded with *seed*. Torch's
    generator is seeded by the caller before it builds the network, so that the
    initial weights and the dropout draw from one stream, in that order.

    The frames, targets and categories stay where they are, on the host. Each step
    cuts its crops there and moves that batch alone to *device*.

    A step whose crops are longer than 65,535 frames, on a recurrent network on CUDA,
    runs its forward and backward pass without cuDNN, because cuDNN's recurrent
    kernels refuse a longer sequence. The setting is restored when the pass ends. A
    shorter crop, and a network without a recurrent layer, are unchanged.

    Args:
        network: The module, still in its initial state, on the CPU.
        frames: The standardized frames of all runs, laid end to end.
        targets: One class index per frame (``intp``, ``(n_frames,)``), or one
            target per frame and output (``int8``, ``(n_frames, n_outputs)``, with
            1, 0 and -1 for a cell no label scores). A crop of targets is cut as
            the crop of frames is. With *blocks* they hold one block's columns.
        sampler: Where the runs are, and how a batch is cut.
        loss: Maps the logits of one stage and the target crop to a scalar tensor.
            :func:`cross_entropy_loss` and :func:`masked_bce_loss` build one.
        steps: Optimizer steps.
        learning_rate: The peak of the schedule.
        weight_decay: The optimizer's weight decay.
        pct_start: The share of the steps that the schedule climbs for.
        grad_clip: The norm that gradients are clipped to.
        seed: Seeds the batches.
        device: Where to train.
        check: Called every :data:`CHECK_EVERY` steps, and raises to stop.
        categories: The category index of each frame, or ``None`` for a network
            without categories. A crop lies in one run, and a run in one entry, so
            a crop trains under the category of its first frame. It adds no random
            draw.
        blocks: Where each frame's targets sit among the network's outputs, or
            ``None`` when *targets* hold every output. A crop's targets are placed
            in the block of its first frame and every other output is -1.

    Raises:
        TypeError: *network* has no ``stage_logits``.
    """
    import torch

    if not isinstance(network, StagedNetwork):
        msg = (
            f"{type(network).__name__} has no stage_logits. Build the network "
            "with assemble_network"
        )
        raise TypeError(msg)
    rng = np.random.default_rng(seed)
    network.to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=learning_rate, total_steps=steps, pct_start=pct_start
    )
    frame_tensor = torch.as_tensor(frames)
    target_tensor = torch.as_tensor(
        targets if targets.dtype == np.int8 else np.asarray(targets, dtype=np.int64)
    )
    probabilities = sampler.probabilities()
    recurrent = holds_recurrent_module(network)
    network.train()
    for step in range(steps):
        if step % CHECK_EVERY == 0:
            check()
        starts, length = sampler.draw(rng, probabilities)
        batch = _to_device(
            torch.stack([frame_tensor[s : s + length] for s in starts.tolist()]),
            device,
        )
        target = _to_device(
            torch.stack([target_tensor[s : s + length] for s in starts.tolist()]),
            device,
        )
        if blocks is not None:
            target = _place_in_blocks(
                target, _first_frames(blocks.of_frame, starts, device), blocks.count
            )
        with _cudnn_within_rnn_limit(device, length, recurrent=recurrent):
            if categories is None:
                stages = network.stage_logits(batch)
            else:
                stages = network.stage_logits(
                    batch, _first_frames(categories, starts, device)
                )
            losses = [loss(logits, target) for logits in stages]
            total = losses[0] if len(losses) == 1 else torch.stack(losses).mean()
            optimizer.zero_grad(set_to_none=True)
            backpropagate(total)
        _ = torch.nn.utils.clip_grad_norm_(network.parameters(), grad_clip)
        advance(optimizer)
        schedule.step()


def network_state(network: nn.Module) -> dict[str, npt.NDArray[np.float32]]:
    """Return the parameters and buffers of *network* as numpy arrays on the CPU."""
    return {
        name: value.detach().cpu().numpy()
        for name, value in network.state_dict().items()
    }


def holds_recurrent_module(network: nn.Module) -> bool:
    """Return whether *network* holds a recurrent layer, such as a GRU or an LSTM."""
    from torch.nn import RNNBase

    return any(isinstance(module, RNNBase) for module in network.modules())


def exceeds_cudnn_rnn_limit(device: str, n_frames: int, *, recurrent: bool) -> bool:
    """Return whether a pass is beyond what cuDNN's recurrent kernels take.

    Args:
        device: Where the pass runs.
        n_frames: The frames of the stretch.
        recurrent: Whether the network holds a recurrent layer.
    """
    return recurrent and device.startswith("cuda") and n_frames > _CUDNN_RNN_MAX_STEPS


def _cudnn_within_rnn_limit(
    device: str, n_frames: int, *, recurrent: bool
) -> AbstractContextManager[object]:
    """Return a context that turns cuDNN off where a pass is beyond its RNN limit.

    The setting is restored when the context ends. Any other pass gets a context that
    changes nothing.
    """
    import torch

    if exceeds_cudnn_rnn_limit(device, n_frames, recurrent=recurrent):
        return torch.backends.cudnn.flags(enabled=False)
    return contextlib.nullcontext()


def predict_probabilities(
    network: nn.Module,
    frames: npt.NDArray[np.float32],
    *,
    device: str,
    activation: Literal["softmax", "sigmoid"] = "softmax",
    category: int | None = None,
) -> npt.NDArray[np.float64]:
    """Return the probabilities of every frame of one stretch, from one pass.

    A stretch longer than 65,535 frames of a recurrent network runs without cuDNN on
    CUDA, because cuDNN's recurrent kernels refuse a longer sequence. The setting is
    restored when the pass ends. A shorter stretch, and a network without a recurrent
    layer, are unchanged.

    Args:
        network: A module in evaluation mode, on *device*.
        frames: One row per frame, standardized, of consecutive frames.
        device: Where *network* is.
        activation: ``softmax`` for the probability of each class, or ``sigmoid``
            for that of each output.
        category: The category of the stretch's entry, or ``None`` for a network
            without categories.
    """
    import torch

    cudnn = _cudnn_within_rnn_limit(
        device, len(frames), recurrent=holds_recurrent_module(network)
    )
    with torch.no_grad(), cudnn:
        batch = torch.as_tensor(frames).to(device)[None]
        if category is None:
            logits = network(batch)
        else:
            logits = network(batch, torch.tensor([category], device=device))
        if activation == "sigmoid":
            probabilities = torch.sigmoid(logits[0])
        else:
            probabilities = torch.softmax(logits[0], dim=-1)
    return probabilities.cpu().numpy().astype(np.float64)
