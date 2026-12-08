"""The loss builders and the target and category handling of ``train_network``.

These tests train and run real networks on the CPU, a few parameters wide and a few
dozen steps long. ``test_sequence_classifier.py`` covers the fit of the classifier
that builds on them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pytest

from mosaic.behavior.feature_library.sequence_heads import (
    MlpConfig,
    TcnConfig,
    assemble_network,
)
from mosaic.behavior.feature_library.sequence_training import (
    Sampler,
    backpropagate,
    cross_entropy_loss,
    masked_bce_loss,
    predict_probabilities,
    seed_torch,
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
