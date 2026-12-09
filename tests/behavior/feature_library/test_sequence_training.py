"""The loss builders and the target and category handling of ``train_network``.

These tests train and run real networks on the CPU, a few parameters wide and a few
dozen steps long. ``test_sequence_classifier.py`` covers the fit of the classifier
that builds on them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import math
import tracemalloc

import numpy as np
import pytest

from mosaic.behavior.feature_library.sequence_heads import (
    GruConfig,
    HeadConfig,
    MlpConfig,
    TcnConfig,
    assemble_network,
)
from mosaic.behavior.feature_library import sequence_training
from mosaic.behavior.feature_library.classifier_common import (
    RunningMoments,
    standardize,
)
from mosaic.behavior.feature_library.sequence_training import (
    OutputBlocks,
    Sampler,
    TrainingRun,
    backpropagate,
    cross_entropy_loss,
    exceeds_cudnn_rnn_limit,
    fit_peak_bytes,
    holds_recurrent_module,
    masked_bce_loss,
    predict_probabilities,
    run_statistics,
    seed_torch,
    stack_runs,
    train_network,
)

if TYPE_CHECKING:
    import numpy.typing as npt
    from torch import Tensor, nn

N_FEATURES = 4
N_OUTPUTS = 3


def _train(
    network: nn.Module,
    frames: npt.NDArray[np.float32],
    targets: npt.NDArray[np.intp] | npt.NDArray[np.int8],
    sampler: Sampler,
    loss: Callable[[Tensor, Tensor], Tensor],
    *,
    steps: int = 12,
    categories: npt.NDArray[np.intp] | None = None,
) -> None:
    train_network(
        network,
        frames,
        targets,
        sampler,
        loss,
        steps=steps,
        learning_rate=0.02,
        weight_decay=1e-3,
        pct_start=0.1,
        grad_clip=1.0,
        seed=2,
        device="cpu",
        check=lambda: None,
        categories=categories,
    )


# --- The runs a network trains on -------------------------------------------------


def _runs(
    lengths: Sequence[int], *, width: int | None = None, n_columns: int = 5
) -> list[TrainingRun[np.int8]]:
    """Runs of float32 frames with NaN holes, and int8 targets of *width* columns."""
    rng = np.random.default_rng(4)
    runs: list[TrainingRun[np.int8]] = []
    for index, length in enumerate(lengths):
        x = rng.normal(2.0, 3.0, (length, n_columns)).astype(np.float32)
        x[rng.random(x.shape) < 0.05] = np.nan
        shape = (length,) if width is None else (length, width)
        y = rng.integers(-1, 2, shape).astype(np.int8)
        runs.append(TrainingRun(("g", f"s{index}"), x, y))
    return runs


@pytest.mark.parametrize("clip", [None, 1.5])
@pytest.mark.parametrize("width", [None, 3])
def test_stacked_runs_equal_the_runs_standardized_and_concatenated(
    clip: float | None, width: int | None
) -> None:
    runs = _runs([30, 7, 52, 11], width=width)
    moments = RunningMoments(5)
    for run in runs:
        moments.add(run.x.astype(np.float64))
    mean, std = moments.standardizer(min_std=1e-3)

    assert all(
        np.array_equal(a, b)
        for a, b in zip(run_statistics(runs, 5, min_std=1e-3), (mean, std), strict=True)
    )
    frames, targets = stack_runs(runs, mean, std, clip)

    expected = np.concatenate(
        [standardize(r.x.astype(np.float64), mean, std, clip) for r in runs]
    ).astype(np.float32)
    assert frames.dtype == np.float32
    assert frames.tobytes() == expected.tobytes()
    assert targets.dtype == np.int8
    np.testing.assert_array_equal(targets, np.concatenate([r.y for r in runs]))


def test_stacking_runs_standardizes_one_run_at_a_time_in_float64(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runs = _runs([40] * 50, width=3, n_columns=20)
    mean, std = run_statistics(runs, 20, min_std=1e-3)
    seen: list[int] = []
    original = sequence_training.standardize

    def recording(
        matrix: npt.NDArray[np.float64],
        mean: npt.NDArray[np.float64],
        std: npt.NDArray[np.float64],
        clip: float | None = None,
    ) -> npt.NDArray[np.float64]:
        seen.append(matrix.nbytes)
        return original(matrix, mean, std, clip)

    monkeypatch.setattr(sequence_training, "standardize", recording)
    tracemalloc.start()
    try:
        frames, _ = stack_runs(runs, mean, std, 5.0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert max(seen) == 40 * 20 * 8
    assert peak < 1.5 * frames.nbytes


def test_the_statistics_take_four_copies_of_the_longest_run_and_a_mask() -> None:
    runs = _runs([400] * 5, n_columns=20)
    longest = 400 * 20 * 8

    tracemalloc.start()
    try:
        _ = run_statistics(runs, 20, min_std=1e-3)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert 3.5 * longest < peak < 4.25 * longest


def test_the_peak_of_a_fit_counts_the_matrix_the_targets_and_the_statistics() -> None:
    runs = _runs([30, 70], width=3, n_columns=5)

    # 100 frames of 5 float32 columns, 300 targets, 8 bytes more per frame, and
    # four float64 copies and a mask of the 70 longest frames of 5 columns.
    assert fit_peak_bytes(runs, 5, per_frame=8) == 2000 + 300 + 800 + 70 * 5 * 33


# --- masked_bce_loss ------------------------------------------------------------


def test_an_unscored_cell_moves_no_weight() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[[0.3, -0.2, 1.1], [0.5, 0.9, -0.4]]], requires_grad=True)
    target = torch.tensor([[[1, -1, 0], [-1, -1, 1]]], dtype=torch.int8)

    loss = masked_bce_loss(np.ones(3, dtype=np.float32))(logits, target)
    backpropagate(loss)

    assert logits.grad is not None
    unscored = target == -1
    assert (logits.grad[unscored] == 0).all()
    assert (logits.grad[~unscored] != 0).all()


def test_a_batch_without_a_scored_cell_gives_a_loss_of_zero() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.randn(2, 5, 3, requires_grad=True)
    target = torch.full((2, 5, 3), -1, dtype=torch.int8)

    loss = masked_bce_loss(np.ones(3, dtype=np.float32))(logits, target)
    backpropagate(loss)

    assert loss.item() == 0.0
    assert logits.grad is not None
    assert (logits.grad == 0).all()


def test_the_loss_is_the_mean_over_the_scored_cells_alone() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.tensor([[[2.0, 0.0, 5.0], [-1.0, 3.0, 0.5]]])
    target = torch.tensor([[[1, 0, -1], [-1, 1, -1]]], dtype=torch.int8)

    loss = masked_bce_loss(np.ones(3, dtype=np.float32))(logits, target)

    scored = [(2.0, 1.0), (0.0, 0.0), (3.0, 1.0)]
    expected = np.mean(
        [
            torch.nn.functional.binary_cross_entropy_with_logits(
                torch.tensor(value), torch.tensor(goal)
            ).item()
            for value, goal in scored
        ]
    )
    assert loss.item() == pytest.approx(float(expected))


def test_a_positive_weight_scales_the_term_of_a_positive_alone() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.zeros(1, 2, 2)
    target = torch.tensor([[[1, 0], [0, 0]]], dtype=torch.int8)

    plain = masked_bce_loss(np.array([1.0, 1.0], dtype=np.float32))(logits, target)
    weighted = masked_bce_loss(np.array([3.0, 1.0], dtype=np.float32))(logits, target)

    # Every cell costs log 2 at a logit of 0. Output 0 counts its positive 3 times.
    assert plain.item() == pytest.approx(np.log(2.0))
    assert weighted.item() == pytest.approx(np.log(2.0) * (3 + 1 + 1 + 1) / 4)


def test_a_weight_of_one_output_leaves_the_others_cells_alone() -> None:
    torch = pytest.importorskip("torch")
    logits = torch.zeros(1, 1, 2)
    target = torch.tensor([[[0, 1]]], dtype=torch.int8)

    loss = masked_bce_loss(np.array([5.0, 1.0], dtype=np.float32))(logits, target)

    assert loss.item() == pytest.approx(np.log(2.0))


# --- cross_entropy_loss ---------------------------------------------------------


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_the_cross_entropy_loss_is_the_weighted_smoothed_cross_entropy(
    smoothing: float,
) -> None:
    torch = pytest.importorskip("torch")
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(3, 7, 4, generator=generator)
    target = torch.randint(0, 4, (3, 7), generator=generator)
    weights = np.array([0.5, 2.0, 1.0, 0.0])

    actual = cross_entropy_loss(weights, smoothing)(logits, target)

    expected = torch.nn.functional.cross_entropy(
        logits.reshape(-1, 4),
        target.reshape(-1),
        weight=torch.as_tensor(weights.astype(np.float32)),
        label_smoothing=smoothing,
    )
    assert actual.item() == expected.item()


# --- The loop -------------------------------------------------------------------


def _ints(values: Tensor) -> list[int]:
    return [int(v) for v in np.asarray(values.numpy(), dtype=np.int64)]


@dataclass
class _Seen:
    """What a spy network was given: the first frame of each crop, and its category."""

    firsts: list[list[int]] = field(default_factory=list[list[int]])
    categories: list[list[int]] = field(default_factory=list[list[int]])


def _spy_network() -> tuple[nn.Module, _Seen]:
    """Return a one-layer network that records what the loop gives it."""
    import torch.nn as nn

    seen = _Seen()

    class Spy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(N_FEATURES, N_OUTPUTS)

        def stage_logits(
            self, x: Tensor, category: Tensor | None = None
        ) -> list[Tensor]:
            # The first column of the frames is the index of the frame in the series.
            seen.firsts.append(_ints(x[:, 0, 0]))
            if category is not None:
                seen.categories.append(_ints(category))
            out: Tensor = self.linear(x)
            return [out]

    return Spy(), seen


def test_the_loop_cuts_int8_target_crops_of_a_batch_length_and_output() -> None:
    _ = pytest.importorskip("torch")
    n_frames = 60
    frames = np.random.default_rng(0).normal(size=(n_frames, N_FEATURES))
    targets = np.random.default_rng(1).integers(-1, 2, (n_frames, N_OUTPUTS))
    targets = targets.astype(np.int8)
    seen: list[tuple[tuple[int, ...], str]] = []

    def loss(logits: Tensor, target: Tensor) -> Tensor:
        seen.append((tuple(target.shape), str(target.dtype)))
        return masked_bce_loss(np.ones(N_OUTPUTS, dtype=np.float32))(logits, target)

    _train(
        _spy_network()[0],
        frames.astype(np.float32),
        targets,
        Sampler.of(np.array([30, 30], dtype=np.intp), 12, 4),
        loss,
    )

    assert len(seen) == 12
    assert {shape for shape, _ in seen} == {(4, 12, N_OUTPUTS)}
    assert {dtype for _, dtype in seen} == {"torch.int8"}


def test_a_target_crop_is_cut_where_the_frame_crop_is() -> None:
    _ = pytest.importorskip("torch")
    n_frames = 60
    frames = np.zeros((n_frames, N_FEATURES), dtype=np.float32)
    frames[:, 0] = np.arange(n_frames)
    # Every cell holds the index of its frame, so a crop shows where it was cut.
    targets = np.repeat(np.arange(n_frames, dtype=np.int8)[:, None], N_OUTPUTS, axis=1)
    network, seen = _spy_network()
    crops: list[list[int]] = []

    def loss(logits: Tensor, target: Tensor) -> Tensor:
        crops.append(_ints(target[:, 0, 0]))
        return logits.sum() * 0.0

    _train(
        network, frames, targets, Sampler.of(np.array([60], dtype=np.intp), 10, 4), loss
    )

    assert crops == seen.firsts


def test_a_crop_trains_under_the_category_of_its_first_frame() -> None:
    _ = pytest.importorskip("torch")
    n_frames = 40
    frames = np.zeros((n_frames, N_FEATURES), dtype=np.float32)
    frames[:, 0] = np.arange(n_frames)
    # One run whose category changes inside it.
    categories = np.where(np.arange(n_frames) < 15, 0, 1).astype(np.intp)
    targets = np.zeros(n_frames, dtype=np.intp)
    network, seen = _spy_network()

    _train(
        network,
        frames,
        targets,
        Sampler.of(np.array([n_frames], dtype=np.intp), 10, 4),
        cross_entropy_loss(np.ones(N_OUTPUTS), 0.0),
        steps=30,
        categories=categories,
    )

    firsts = [first for batch in seen.firsts for first in batch]
    given = [category for batch in seen.categories for category in batch]
    assert [int(categories[first]) for first in firsts] == given
    # The crops are long enough that some of them reach into the other category.
    assert any(
        categories[first] != categories[min(first + 9, n_frames - 1)]
        for first in firsts
    )


def test_a_loop_without_categories_calls_the_network_without_one() -> None:
    _ = pytest.importorskip("torch")
    network, seen = _spy_network()
    frames = np.zeros((20, N_FEATURES), dtype=np.float32)

    _train(
        network,
        frames,
        np.zeros(20, dtype=np.intp),
        Sampler.of(np.array([20], dtype=np.intp), 10, 2),
        cross_entropy_loss(np.ones(N_OUTPUTS), 0.0),
        steps=3,
    )

    assert seen.categories == []


def test_a_multi_head_loop_trains_a_network_with_a_category_embedding() -> None:
    torch = pytest.importorskip("torch")
    n_frames = 50
    rng = np.random.default_rng(3)
    frames = rng.normal(size=(n_frames, N_FEATURES)).astype(np.float32)
    targets = rng.integers(-1, 2, (n_frames, N_OUTPUTS)).astype(np.int8)
    categories = np.where(np.arange(n_frames) < 25, 0, 1).astype(np.intp)
    seed_torch(5, device="cpu")
    network = assemble_network(
        "tcn",
        TcnConfig(hidden=8, blocks=2, stages=2),
        input_dropout=0.1,
        n_features=N_FEATURES,
        n_classes=N_OUTPUTS,
        activation="sigmoid",
        n_categories=2,
        category_embedding=3,
    )
    before = network.state_dict()["category_embedding.weight"].clone()

    _train(
        network,
        frames,
        targets,
        Sampler.of(np.array([25, 25], dtype=np.intp), 10, 4),
        masked_bce_loss(np.ones(N_OUTPUTS, dtype=np.float32)),
        categories=categories,
    )

    assert not torch.equal(network.state_dict()["category_embedding.weight"], before)


@pytest.mark.parametrize("embedding", [0, 3])
def test_targets_of_one_block_train_the_weights_that_the_whole_targets_do(
    embedding: int,
) -> None:
    torch = pytest.importorskip("torch")
    n_frames, width, count = 60, 3, 2
    rng = np.random.default_rng(3)
    frames = rng.normal(size=(n_frames, N_FEATURES)).astype(np.float32)
    own = rng.integers(-1, 2, (n_frames, width)).astype(np.int8)
    blocks = np.where(np.arange(n_frames) < 25, 0, 1).astype(np.intp)
    whole = np.full((n_frames, count * width), -1, dtype=np.int8)
    for block in range(count):
        at = blocks == block
        whole[at, block * width : (block + 1) * width] = own[at]
    sampler = Sampler.of(np.array([25, 35], dtype=np.intp), 10, 4)

    def trained(
        targets: npt.NDArray[np.int8], placed: OutputBlocks | None
    ) -> nn.Module:
        seed_torch(5, device="cpu")
        network = assemble_network(
            "tcn",
            TcnConfig(hidden=8, blocks=2, stages=2),
            input_dropout=0.1,
            n_features=N_FEATURES,
            n_classes=count * width,
            activation="sigmoid",
            n_categories=count if embedding else 0,
            category_embedding=embedding,
        )
        train_network(
            network,
            frames,
            targets,
            sampler,
            masked_bce_loss(np.ones(count * width, dtype=np.float32)),
            steps=12,
            learning_rate=0.02,
            weight_decay=1e-3,
            pct_start=0.1,
            grad_clip=1.0,
            seed=2,
            device="cpu",
            check=lambda: None,
            categories=blocks if embedding else None,
            blocks=placed,
        )
        return network

    expanded = trained(whole, None)
    placed = trained(own, OutputBlocks(count, blocks))

    for name, value in expanded.state_dict().items():
        assert torch.equal(placed.state_dict()[name], value), name


def _recording_transfers(
    moved: list[tuple[int, ...]], kept: set[int]
) -> AbstractContextManager[object]:
    """Return a context in which each ``Tensor.to`` of a tensor outside *kept* is recorded.

    A tensor is *kept* when its data pointer is in the set. A call is recorded as the
    shape of its tensor, and then runs as usual.
    """
    import torch
    from torch.overrides import TorchFunctionMode

    class Transfers(TorchFunctionMode):
        def __torch_function__(
            self,
            func: Callable[..., object],
            types: Sequence[type],
            args: Sequence[object] = (),
            kwargs: Mapping[str, object] | None = None,
        ) -> object:
            tensor = args[0] if args else None
            if (
                func is torch.Tensor.to
                and isinstance(tensor, torch.Tensor)
                and tensor.data_ptr() not in kept
            ):
                moved.append(tuple(tensor.shape))
            return func(*args, **(kwargs or {}))

    return Transfers()


def test_the_loop_moves_one_batch_at_a_time_to_the_device() -> None:
    _ = pytest.importorskip("torch")
    n_frames, steps, batch_size, crop_length = 4000, 6, 4, 10
    rng = np.random.default_rng(0)
    frames = rng.normal(size=(n_frames, N_FEATURES)).astype(np.float32)
    targets = rng.integers(-1, 2, (n_frames, N_OUTPUTS)).astype(np.int8)
    categories = (np.arange(n_frames) // 2000).astype(np.intp)
    network, _ = _spy_network()
    kept = {parameter.data_ptr() for parameter in network.parameters()}
    moved: list[tuple[int, ...]] = []

    with _recording_transfers(moved, kept):
        _train(
            network,
            frames,
            targets,
            Sampler.of(np.array([2000, 2000], dtype=np.intp), crop_length, batch_size),
            masked_bce_loss(np.ones(N_OUTPUTS, dtype=np.float32)),
            steps=steps,
            categories=categories,
        )

    assert (batch_size, crop_length, N_FEATURES) in moved
    assert (batch_size, crop_length, N_OUTPUTS) in moved
    assert max(math.prod(shape) for shape in moved) <= (
        batch_size * crop_length * N_FEATURES
    )


# --- predict_probabilities ------------------------------------------------------


def _eval_network(*, n_categories: int) -> nn.Module:
    seed_torch(1, device="cpu")
    return assemble_network(
        "mlp",
        MlpConfig(hidden=8, layers=1, dropout=0.0),
        input_dropout=0.0,
        n_features=N_FEATURES,
        n_classes=N_OUTPUTS,
        activation="sigmoid",
        n_categories=n_categories,
        category_embedding=3 if n_categories else 0,
    ).eval()


def test_sigmoid_probabilities_are_per_output_and_move_with_the_category() -> None:
    torch = pytest.importorskip("torch")
    network = _eval_network(n_categories=2)
    frames = np.random.default_rng(0).normal(size=(9, N_FEATURES)).astype(np.float32)

    first = predict_probabilities(
        network, frames, device="cpu", activation="sigmoid", category=0
    )
    second = predict_probabilities(
        network, frames, device="cpu", activation="sigmoid", category=1
    )

    assert first.shape == (9, N_OUTPUTS)
    assert first.dtype == np.float64
    with torch.no_grad():
        expected = torch.sigmoid(
            network(torch.as_tensor(frames)[None], torch.tensor([0]))[0]
        )
    np.testing.assert_allclose(first, expected.numpy(), rtol=1e-6)
    assert not np.allclose(first.sum(axis=1), 1.0)
    assert not np.allclose(first, second)


def test_softmax_is_the_default_activation() -> None:
    _ = pytest.importorskip("torch")
    seed_torch(1, device="cpu")
    network = assemble_network(
        "mlp",
        MlpConfig(hidden=8, layers=1, dropout=0.0),
        input_dropout=0.0,
        n_features=N_FEATURES,
        n_classes=N_OUTPUTS,
    ).eval()
    frames = np.random.default_rng(0).normal(size=(9, N_FEATURES)).astype(np.float32)

    probabilities = predict_probabilities(network, frames, device="cpu")

    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


# --- stretches longer than cuDNN's RNN limit ------------------------------------


@pytest.mark.parametrize(
    ("device", "n_frames", "recurrent", "expected"),
    [
        ("cuda", 65_535, True, False),
        ("cuda", 65_536, True, True),
        ("cuda:1", 65_536, True, True),
        ("cuda", 594_030, True, True),
        ("cuda", 100, True, False),
        ("cpu", 65_536, True, False),
        ("cpu", 594_030, True, False),
        ("cuda", 65_536, False, False),
        ("cuda", 594_030, False, False),
    ],
)
def test_only_a_recurrent_cuda_stretch_over_the_rnn_limit_runs_without_cudnn(
    device: str, n_frames: int, recurrent: bool, expected: bool
) -> None:
    assert exceeds_cudnn_rnn_limit(device, n_frames, recurrent=recurrent) is expected


@pytest.mark.parametrize(
    ("head", "config", "expected"),
    [
        ("gru", GruConfig(hidden=8, layers=1, dropout=0.0), True),
        ("mlp", MlpConfig(hidden=8, layers=1, dropout=0.0), False),
        ("tcn", TcnConfig(hidden=8, blocks=2, dropout=0.0), False),
    ],
)
def test_a_network_is_recurrent_where_it_holds_an_rnn_module(
    head: str, config: HeadConfig, expected: bool
) -> None:
    _ = pytest.importorskip("torch")
    network = assemble_network(
        head,
        config,
        input_dropout=0.0,
        n_features=N_FEATURES,
        n_classes=N_OUTPUTS,
    )

    assert holds_recurrent_module(network) is expected


def _long_if_recurrent(device: str, n_frames: int, *, recurrent: bool) -> bool:
    """Stand in for ``exceeds_cudnn_rnn_limit``: any stretch of a recurrent network is long."""
    _ = (device, n_frames)
    return recurrent


def _cudnn_recorder(*, recurrent: bool) -> tuple[nn.Module, list[bool]]:
    """Return a network that records ``torch.backends.cudnn.enabled`` on each pass."""
    import torch
    import torch.nn as nn

    seen: list[bool] = []

    class Recorder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rnn = nn.GRU(N_FEATURES, N_OUTPUTS, batch_first=True)

        def forward(self, x: Tensor) -> Tensor:
            seen.append(torch.backends.cudnn.enabled)
            out: Tensor = self.rnn(x)[0]
            return out

    class Plain(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = nn.Linear(N_FEATURES, N_OUTPUTS)

        def forward(self, x: Tensor) -> Tensor:
            seen.append(torch.backends.cudnn.enabled)
            out: Tensor = self.linear(x)
            return out

    return (Recorder() if recurrent else Plain()), seen


def test_cudnn_stays_on_for_a_long_stretch_of_a_network_without_an_rnn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(
        sequence_training, "exceeds_cudnn_rnn_limit", _long_if_recurrent
    )
    network, seen = _cudnn_recorder(recurrent=False)
    frames = np.zeros((9, N_FEATURES), dtype=np.float32)
    before = torch.backends.cudnn.enabled

    _ = predict_probabilities(network, frames, device="cpu")

    assert seen == [True]
    assert torch.backends.cudnn.enabled is before


def test_cudnn_is_off_during_the_pass_of_a_long_stretch_of_an_rnn_and_restored_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(
        sequence_training, "exceeds_cudnn_rnn_limit", _long_if_recurrent
    )
    network, seen = _cudnn_recorder(recurrent=True)
    frames = np.zeros((9, N_FEATURES), dtype=np.float32)
    before = torch.backends.cudnn.enabled

    _ = predict_probabilities(network, frames, device="cpu")

    assert seen == [False]
    assert torch.backends.cudnn.enabled is before


def test_cudnn_is_restored_when_the_pass_of_a_long_stretch_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    monkeypatch.setattr(
        sequence_training, "exceeds_cudnn_rnn_limit", _long_if_recurrent
    )

    class Failing(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rnn = nn.GRU(N_FEATURES, N_OUTPUTS, batch_first=True)

        def forward(self, x: Tensor) -> Tensor:
            raise RuntimeError("the pass failed")

    before = torch.backends.cudnn.enabled

    with pytest.raises(RuntimeError, match="the pass failed"):
        _ = predict_probabilities(
            Failing(), np.zeros((9, N_FEATURES), dtype=np.float32), device="cpu"
        )

    assert torch.backends.cudnn.enabled is before


def _gru_training_passes(
    monkeypatch: pytest.MonkeyPatch, *, crop_length: int, limit: int
) -> tuple[list[bool], bool, bool]:
    """Train a GRU for three steps, and return what cuDNN was at each of its forwards.

    ``exceeds_cudnn_rnn_limit`` is replaced by a limit of *limit* frames. Also returns
    ``torch.backends.cudnn.enabled`` before and after the training.
    """
    torch = pytest.importorskip("torch")

    def beyond_limit(device: str, n_frames: int, *, recurrent: bool) -> bool:
        return recurrent and n_frames > limit and device == "cpu"

    monkeypatch.setattr(sequence_training, "exceeds_cudnn_rnn_limit", beyond_limit)
    seed_torch(1, device="cpu")
    network = assemble_network(
        "gru",
        GruConfig(hidden=8, layers=1, dropout=0.0),
        input_dropout=0.0,
        n_features=N_FEATURES,
        n_classes=N_OUTPUTS,
    )
    seen: list[bool] = []
    for module in network.modules():
        if isinstance(module, torch.nn.RNNBase):
            _ = module.register_forward_pre_hook(
                lambda _module, _inputs: seen.append(torch.backends.cudnn.enabled)
            )
    frames = np.random.default_rng(0).normal(size=(40, N_FEATURES)).astype(np.float32)
    targets = np.random.default_rng(1).integers(0, N_OUTPUTS, 40).astype(np.intp)
    before = torch.backends.cudnn.enabled

    _train(
        network,
        frames,
        targets,
        Sampler.of(np.array([40], dtype=np.intp), crop_length, 2),
        cross_entropy_loss(np.ones(N_OUTPUTS), 0.0),
        steps=3,
    )

    return seen, before, torch.backends.cudnn.enabled


def test_cudnn_is_off_in_the_steps_of_a_recurrent_network_with_crops_over_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen, before, after = _gru_training_passes(monkeypatch, crop_length=20, limit=10)

    assert seen == [False, False, False]
    assert after is before


def test_cudnn_stays_on_in_the_steps_of_a_recurrent_network_with_crops_within_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen, before, after = _gru_training_passes(monkeypatch, crop_length=20, limit=20)

    assert seen == [before, before, before]
    assert after is before


def test_cudnn_is_restored_when_a_training_step_over_the_limit_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(
        sequence_training, "exceeds_cudnn_rnn_limit", _long_if_recurrent
    )
    network = assemble_network(
        "gru",
        GruConfig(hidden=8, layers=1, dropout=0.0),
        input_dropout=0.0,
        n_features=N_FEATURES,
        n_classes=N_OUTPUTS,
    )

    def failing(_logits: Tensor, _target: Tensor) -> Tensor:
        raise RuntimeError("the step failed")

    before = torch.backends.cudnn.enabled

    with pytest.raises(RuntimeError, match="the step failed"):
        _train(
            network,
            np.zeros((40, N_FEATURES), dtype=np.float32),
            np.zeros(40, dtype=np.intp),
            Sampler.of(np.array([40], dtype=np.intp), 20, 2),
            failing,
        )

    assert torch.backends.cudnn.enabled is before


def test_a_gru_takes_a_stretch_one_frame_over_the_rnn_limit_on_cuda() -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA device")
    seed_torch(1, device="cuda")
    network = assemble_network(
        "gru",
        GruConfig(hidden=16, layers=1, dropout=0.0),
        input_dropout=0.0,
        n_features=N_FEATURES,
        n_classes=N_OUTPUTS,
    ).eval()
    frames = (
        np.random.default_rng(0).normal(size=(65_536, N_FEATURES)).astype(np.float32)
    )

    on_cuda = predict_probabilities(network.to("cuda"), frames, device="cuda")
    on_cpu = predict_probabilities(network.to("cpu"), frames, device="cpu")

    assert on_cuda.shape == (65_536, N_OUTPUTS)
    np.testing.assert_allclose(on_cuda, on_cpu, rtol=1e-3, atol=1e-4)
