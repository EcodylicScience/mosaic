"""``sequence-classifier``: fitting heads on runs of frames, and applying them to series.

These tests train real networks on the CPU, a few parameters wide and a few dozen
steps long, so that they run in seconds. CI's ``identity`` job runs them, because it
installs torch. The registry, the parameters and the batches are in
``test_sequence_heads.py`` and run without torch.

The loop is checked against a copy of the agent's script that reached the numbers
this step reproduces: the same networks, batches and optimizer, written with
nothing of mosaic's, and a mosaic fit must give the same network.
"""

from __future__ import annotations

import contextlib
import json
import logging
import zlib
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from mosaic.behavior.feature_library.classifier_common import FIT_SCOPE_REMEDY
from mosaic.behavior.feature_library import sequence_classifier as module
from mosaic.behavior.feature_library import sequence_heads
from mosaic.behavior.feature_library.sequence_classifier import (
    SequenceClassifier,
    SequenceClassifierBundle,
    SequenceClassifierModelArtifact,
)
from mosaic.behavior.feature_library.sequence_heads import (
    HEADS,
    GruConfig,
    HeadConfig,
    HeadSpec,
    TcnConfig,
    TransformerConfig,
    UnetConfig,
    assemble_network,
    register_head,
)
from mosaic.behavior.feature_library.sequence_training import (
    Sampler,
    StagedNetwork,
    advance,
    apply_device_for,
    backpropagate,
    class_weights,
    cross_entropy_loss,
    deterministic_torch,
    predict_probabilities,
    seed_torch,
    train_network,
)
from mosaic.core.pipeline.fit_scope import reported_fit_entries
from mosaic.core.pipeline.job import Cancelled, CancelToken
from mosaic.core.pipeline.progress import NullProgressCallback
from mosaic.core.pipeline.types import InputStream, Result
from tests.helpers import (
    CountingEntryPoint,
    Event,
    StudyEntry,
    TemplatesStudy,
    assert_preflight_counts_the_estimate,
    assert_preflight_precedes_the_runs,
    builds_before_training,
    install_entry_points,
    write_templates_study,
)

pytestmark = pytest.mark.identity

# A job without torch collects this module and skips it, as it skips its marker.
_ = pytest.importorskip("torch")
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as functional  # noqa: E402

Entry = StudyEntry
CLASSES = [0, 1, 2]
FEATURES = ["f0", "f1", "f2", "f3"]
FRAMES = 60
A: Entry = ("train", "a")
B: Entry = ("train", "b")
C: Entry = ("test", "c")

HEADS_SMALL: dict[str, dict[str, object]] = {
    "tcn": {"hidden": 8, "blocks": 2},
    "gru": {"hidden": 8, "layers": 1},
    "mlp": {"hidden": 8, "layers": 1},
    "transformer": {
        "hidden": 8,
        "layers": 1,
        "attention_heads": 2,
        "window": 8,
        "kernel_size": 3,
    },
    # Padded to a multiple of 8 frames, so a series of FRAMES frames is padded.
    "unet": {"hidden": 8, "depth": 3, "kernel_size": 3},
}


# --- Tables, labels and fits ------------------------------------------------------


def _label(frame: int, offset: int) -> int:
    return CLASSES[(frame // 6 + offset) % 3]


def _table(
    entry: Entry,
    frames: Sequence[int],
    *,
    offset: int = 0,
    pair: bool = True,
    seed: int = 0,
) -> pd.DataFrame:
    """One entry's rows: three columns that mark the label of the frame, and noise.

    A pair table holds two series, and only perspective 0 is labeled.
    """
    rng = np.random.default_rng(seed + zlib.crc32("/".join(entry).encode()))
    blocks: list[pd.DataFrame] = []
    for perspective in (0, 1) if pair else (0,):
        labels = np.array([_label(f, offset) for f in frames])
        block = pd.DataFrame(
            {
                "frame": np.asarray(frames, dtype=np.int64),
                "group": entry[0],
                "sequence": entry[1],
            }
        )
        if pair:
            block["id1"] = perspective
            block["id2"] = 1 - perspective
            block["perspective"] = perspective
        else:
            block["id"] = 0
        for index in range(3):
            block[f"f{index}"] = (labels == CLASSES[index]) + rng.normal(
                0, 0.1, len(frames)
            )
        block["f3"] = rng.normal(0, 1, len(frames))
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def _events(frames: Sequence[int], offset: int, *, pair: bool = True) -> list[Event]:
    return [(f, 0, 1 if pair else -1, _label(f, offset)) for f in frames]


def _study(
    root: Path,
    offsets: dict[Entry, int],
    *,
    train: Sequence[Entry],
    test: Sequence[Entry] = (),
    frames: Mapping[Entry, Sequence[int]] | None = None,
    counted: bool = False,
) -> tuple[TemplatesStudy, dict[Entry, pd.DataFrame]]:
    """The study of *offsets*, whose provenance counts each train entry's labeled rows when *counted*."""
    frames = frames or {}
    tables = {
        entry: _table(entry, frames.get(entry, range(FRAMES)), offset=offset)
        for entry, offset in offsets.items()
    }
    events = {
        entry: _events(frames.get(entry, range(FRAMES)), offset)
        for entry, offset in offsets.items()
    }
    labeled_rows = {entry: len(frames.get(entry, range(FRAMES))) for entry in train}
    study = write_templates_study(
        root,
        events,
        train=train,
        test=test,
        labeled_rows=labeled_rows if counted else None,
    )
    return study, tables


def _params(**overrides: object) -> dict[str, object]:
    head = str(overrides.get("head", "gru"))
    return {
        "templates": {"feature": "extract-labeled-templates"},
        "labels": {"kind": "behavior"},
        "default_class": 99,
        "device": "cpu",
        "head": head,
        "head_config": HEADS_SMALL.get(head, {}),
        "steps": 80,
        "batch_size": 4,
        "crop_length": 30,
        "min_run": 8,
        "learning_rate": 0.02,
        "random_state": 3,
        **overrides,
    }


def _feature(**overrides: object) -> SequenceClassifier:
    return SequenceClassifier(
        SequenceClassifier.Inputs((Result(feature="temporal-stack"),)),
        params=_params(**overrides),
    )


def _stream(tables: dict[Entry, pd.DataFrame]) -> InputStream:
    items = [(f"{g}__{s}", table) for (g, s), table in sorted(tables.items())]
    return InputStream(lambda: iter(items), n_entries=len(items))


def _fit(
    study: TemplatesStudy,
    tables: dict[Entry, pd.DataFrame],
    run: str = "run",
    **overrides: object,
) -> SequenceClassifier:
    feature = _feature(**overrides)
    assert not feature.load_state(
        study.root / run, {"templates": study.templates}, {"labels": study.label_files}
    )
    feature.fit(_stream(tables))
    return feature


def _saved(feature: SequenceClassifier, root: Path) -> SequenceClassifierBundle:
    feature.save_state(root)
    return SequenceClassifierModelArtifact().from_path(
        root / "sequence_classifier_model.joblib"
    )


def _record_training_runs(monkeypatch: pytest.MonkeyPatch) -> list[list[int]]:
    """Record the lengths of the runs each network trains on, and train as usual."""
    recorded: list[list[int]] = []
    original = module.train_network

    def spy(
        network: nn.Module,
        frames: npt.NDArray[np.float32],
        targets: npt.NDArray[np.intp],
        sampler: Sampler,
        loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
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
    ) -> None:
        recorded.append(sorted(sampler.lengths.tolist()))
        original(
            network,
            frames,
            targets,
            sampler,
            loss,
            steps=steps,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            pct_start=pct_start,
            grad_clip=grad_clip,
            seed=seed,
            device=device,
            check=check,
            categories=categories,
        )

    monkeypatch.setattr(module, "train_network", spy)
    return recorded


def _two_entries(tmp_path: Path) -> tuple[TemplatesStudy, dict[Entry, pd.DataFrame]]:
    return _study(tmp_path, {A: 0, B: 1, C: 2}, train=[A, B], test=[C])


# --- The loop against the agent's script ------------------------------------------


class _ReferenceTcn(nn.Module):
    """Non-causal dilated residual convolutions, as ``run4_seq.py`` defines them."""

    def __init__(
        self, n_in: int, hidden: int, layers: int, dropout: float, in_dropout: float
    ):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(in_dropout), nn.Conv1d(n_in, hidden, 1))
        self.blocks = nn.ModuleList()
        for i in range(layers):
            d = 2**i
            self.blocks.append(
                nn.Sequential(
                    nn.Conv1d(hidden, hidden, 3, padding=d, dilation=d),
                    nn.BatchNorm1d(hidden),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Conv1d(hidden, hidden, 1),
                )
            )
        self.out = nn.Conv1d(hidden, 3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x.transpose(1, 2))
        for block in self.blocks:
            h = h + block(h)
        return self.out(functional.relu(h)).transpose(1, 2)


class _ReferenceGru(nn.Module):
    """The bidirectional GRU of ``run4_seq.py``."""

    def __init__(
        self, n_in: int, hidden: int, layers: int, dropout: float, in_dropout: float
    ):
        super().__init__()
        self.inp = nn.Sequential(
            nn.Dropout(in_dropout), nn.Linear(n_in, hidden), nn.ReLU()
        )
        self.rnn = nn.GRU(
            hidden,
            hidden,
            num_layers=min(layers, 2),
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(self.inp(x))
        return self.out(h)


def _reference_train(
    model: nn.Module,
    frames: npt.NDArray[np.float32],
    labels: npt.NDArray[np.intp],
    bounds: list[tuple[int, int]],
    *,
    seed: int,
    steps: int,
    lr: float,
    wd: float,
    crop: int,
    batch: int,
    weight: npt.NDArray[np.float64],
) -> nn.Module:
    """The body of ``train_model`` in the agent's script, with its call order."""
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=steps, pct_start=0.1
    )
    w = torch.as_tensor(weight.astype(np.float32))
    x_all = torch.as_tensor(frames)
    y_all = torch.as_tensor(labels.astype(np.int64))
    lens = np.array([b - a for a, b in bounds])
    p = lens / lens.sum()
    model.train()
    for _ in range(steps):
        xs: list[torch.Tensor] = []
        ys: list[torch.Tensor] = []
        chosen: npt.NDArray[np.int64] = rng.choice(len(bounds), batch, p=p)
        for i in chosen:
            a, b = bounds[int(i)]
            length = min(crop, b - a)
            start = a + int(rng.integers(0, b - a - length + 1))
            xs.append(x_all[start : start + length])
            ys.append(y_all[start : start + length])
        shortest = min(x.shape[0] for x in xs)
        xb = torch.stack([x[:shortest] for x in xs])
        yb = torch.stack([v[:shortest] for v in ys])
        loss = functional.cross_entropy(
            model(xb).reshape(-1, 3), yb.reshape(-1), weight=w
        )
        optimizer.zero_grad(set_to_none=True)
        backpropagate(loss)
        _ = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        advance(optimizer)
        schedule.step()
    return model


@pytest.mark.parametrize("head", ["tcn", "gru"])
def test_a_fit_gives_the_network_the_agents_script_gives(head: str) -> None:
    rng = np.random.default_rng(11)
    lengths = np.array([70, 120, 45], dtype=np.intp)
    frames = rng.normal(size=(int(lengths.sum()), 4)).astype(np.float32)
    labels = rng.integers(0, 3, size=int(lengths.sum())).astype(np.intp)
    ends = np.cumsum(lengths)
    bounds = [(int(e - n), int(e)) for e, n in zip(ends, lengths)]
    steps, crop, batch, seed = 25, 32, 4, 9
    weights = class_weights(np.bincount(labels, minlength=3).astype(np.intp), "sqrt")
    options = HEADS_SMALL[head]

    with deterministic_torch(device="cpu", n_threads=1):
        seed_torch(seed, device="cpu")
        if head == "tcn":
            reference: nn.Module = _ReferenceTcn(4, 8, 2, 0.3, 0.1)
        else:
            reference = _ReferenceGru(4, 8, 2, 0.3, 0.1)
        reference = _reference_train(
            reference,
            frames,
            labels,
            bounds,
            seed=seed,
            steps=steps,
            lr=0.02,
            wd=1e-3,
            crop=crop,
            batch=batch,
            weight=weights,
        )
        seed_torch(seed, device="cpu")
        config = (
            TcnConfig.model_validate(options)
            if head == "tcn"
            else GruConfig(hidden=8, layers=2)
        )
        network = assemble_network(
            head, config, input_dropout=0.1, n_features=4, n_classes=3
        )
        train_network(
            network,
            frames,
            labels,
            Sampler.of(lengths, crop, batch),
            cross_entropy_loss(weights, 0.0),
            steps=steps,
            learning_rate=0.02,
            weight_decay=1e-3,
            pct_start=0.1,
            grad_clip=1.0,
            seed=seed,
            device="cpu",
            check=lambda: None,
        )
        probe = torch.as_tensor(frames[:60])[None]
        reference.eval()
        network.eval()
        with torch.no_grad():
            expected = reference(probe)
            actual = network(probe)

    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


# --- Determinism ---------------------------------------------------------------


@pytest.mark.parametrize("head", ["gru", "transformer", "unet"])
def test_two_fits_of_one_seed_are_equal_and_two_seeds_differ(
    tmp_path: Path, head: str
) -> None:
    study, tables = _two_entries(tmp_path)

    first = _saved(_fit(study, tables, "one", head=head), tmp_path / "one")
    again = _saved(_fit(study, tables, "two", head=head), tmp_path / "two")
    other = _saved(
        _fit(study, tables, "three", head=head, random_state=4), tmp_path / "three"
    )

    for name, weights in first["models"][-1]["weights"].items():
        np.testing.assert_array_equal(weights, again["models"][-1]["weights"][name])
    assert any(
        not np.array_equal(w, other["models"][-1]["weights"][name])
        for name, w in first["models"][-1]["weights"].items()
        if w.dtype.kind == "f"
    )


def test_a_fit_leaves_the_torch_settings_as_it_found_them() -> None:
    before = (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.get_num_threads(),
    )

    with deterministic_torch(device="cpu", n_threads=2):
        assert torch.are_deterministic_algorithms_enabled()
        assert torch.get_num_threads() == 2

    assert before == (
        torch.are_deterministic_algorithms_enabled(),
        torch.backends.cudnn.deterministic,
        torch.backends.cudnn.benchmark,
        torch.get_num_threads(),
    )


def test_a_fit_reads_its_environment_inside_the_deterministic_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reading the GPU name starts CUDA, which must not happen before the block sets
    the cuBLAS variable. A spy marks when the block is open.
    """
    study, tables = _two_entries(tmp_path)
    inside: list[bool] = []
    open_blocks: list[bool] = []
    deterministic = module.deterministic_torch

    @contextlib.contextmanager
    def spying(*, device: str, n_threads: int) -> Generator[None]:
        with deterministic(device=device, n_threads=n_threads):
            open_blocks.append(True)
            try:
                yield
            finally:
                open_blocks.clear()

    environment = module.fit_environment

    def recording(torch_version: str, device: str) -> dict[str, str]:
        inside.append(bool(open_blocks))
        return environment(torch_version, device)

    monkeypatch.setattr(module, "deterministic_torch", spying)
    monkeypatch.setattr(module, "fit_environment", recording)

    _ = _fit(study, tables)

    assert inside == [True]


# --- Applying ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("requested", "device", "cuda_available", "expected"),
    [
        ("auto", "cuda", True, "cuda"),
        ("auto", "cuda", False, "cpu"),
        ("auto", "cpu", True, "cpu"),
        ("auto", "cpu", False, "cpu"),
        ("cpu", "cuda", True, "cpu"),
        ("cuda", "cpu", False, "cuda"),
    ],
)
def test_the_apply_device_follows_the_training_device_where_cuda_exists(
    monkeypatch: pytest.MonkeyPatch,
    requested: Literal["auto", "cpu", "cuda"],
    device: Literal["cpu", "cuda"],
    cuda_available: bool,
    expected: str,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)

    assert apply_device_for(requested, device) == expected


def _record_prediction(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """Record the device and the thread count of each prediction pass."""
    seen: list[tuple[str, int]] = []
    predict = module.predict_probabilities

    def recording(
        network: nn.Module,
        frames: npt.NDArray[np.float32],
        *,
        device: str,
        activation: Literal["softmax", "sigmoid"],
    ) -> npt.NDArray[np.float64]:
        assert activation == "softmax"
        seen.append((device, torch.get_num_threads()))
        return predict(network, frames, device=device, activation=activation)

    monkeypatch.setattr(module, "predict_probabilities", recording)
    return seen


def test_a_model_fitted_on_the_cpu_applies_on_the_cpu_where_cuda_is_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study, tables = _two_entries(tmp_path)
    fitted = _fit(study, tables)
    _ = _saved(fitted, tmp_path / "saved")
    model = {"model": {"feature": "sequence-classifier"}, "default_class": 99}

    def applied(**overrides: object) -> pd.DataFrame:
        feature = SequenceClassifier(
            SequenceClassifier.Inputs((Result(feature="temporal-stack"),)),
            params={**model, **overrides},
        )
        assert feature.load_state(
            tmp_path / "elsewhere",
            {"model": tmp_path / "saved" / "sequence_classifier_model.joblib"},
            {},
        )
        return feature.apply(tables[C])

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    seen = _record_prediction(monkeypatch)

    automatic = applied(device="cuda")
    forced = applied(apply_device="cpu")

    assert {device for device, _ in seen} == {"cpu"}
    pd.testing.assert_frame_equal(automatic, forced)


def test_an_apply_runs_at_the_threads_the_step_names_and_restores_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study, tables = _two_entries(tmp_path)
    threads = 2 if torch.get_num_threads() == 3 else 3
    feature = _fit(study, tables, n_threads=threads)
    before = torch.get_num_threads()
    seen = _record_prediction(monkeypatch)

    _ = feature.apply(tables[C])

    assert seen
    assert {count for _, count in seen} == {threads}
    assert torch.get_num_threads() == before


def _applied_from_saved(
    tmp_path: Path, saved: Path, df: pd.DataFrame, **overrides: object
) -> pd.DataFrame:
    """Apply the model stored at *saved* to *df* with the extra params *overrides*."""
    feature = SequenceClassifier(
        SequenceClassifier.Inputs((Result(feature="temporal-stack"),)),
        params={
            "model": {"feature": "sequence-classifier"},
            "default_class": 99,
            **overrides,
        },
    )
    assert feature.load_state(
        tmp_path / "elsewhere",
        {"model": saved / "sequence_classifier_model.joblib"},
        {},
    )
    return feature.apply(df)


@pytest.mark.parametrize("perspective", [0, 1])
def test_a_perspective_predicts_the_rows_of_that_perspective_in_half_the_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, perspective: int
) -> None:
    study, tables = _two_entries(tmp_path)
    fitted = _fit(study, tables)
    _ = _saved(fitted, tmp_path / "saved")
    df = tables[C]
    seen = _record_prediction(monkeypatch)

    both = _applied_from_saved(tmp_path, tmp_path / "saved", df)
    passes_for_both = len(seen)
    seen.clear()
    one = _applied_from_saved(tmp_path, tmp_path / "saved", df, perspective=perspective)

    assert passes_for_both == 2
    assert len(seen) == 1
    assert one["perspective"].unique().tolist() == [perspective]
    expected = both.loc[both["perspective"] == perspective].reset_index(drop=True)
    pd.testing.assert_frame_equal(one, expected)


def test_a_perspective_that_the_input_lacks_is_refused(tmp_path: Path) -> None:
    study, tables = _two_entries(tmp_path)
    fitted = _fit(study, tables)
    _ = _saved(fitted, tmp_path / "saved")
    individuals = _table(C, range(FRAMES), offset=2, pair=False)

    with pytest.raises(ValueError, match="perspective"):
        _ = _applied_from_saved(
            tmp_path, tmp_path / "saved", individuals, perspective=0
        )


def test_the_perspective_is_part_of_the_run_identity_only_when_it_is_set() -> None:
    unset = _feature().params.identity_dump()
    set_to_zero = _feature(perspective=0).params.identity_dump()

    assert "perspective" not in unset
    assert set_to_zero["perspective"] == 0


@pytest.mark.parametrize("head", ["gru", "transformer", "unet"])
def test_apply_returns_a_row_for_every_row_in_order_with_the_identity(
    tmp_path: Path, head: str
) -> None:
    study, tables = _two_entries(tmp_path)
    feature = _fit(study, tables, head=head)
    df = tables[C]

    result = feature.apply(df)

    assert len(result) == len(df)
    assert result["frame"].tolist() == df["frame"].tolist()
    assert result["perspective"].tolist() == df["perspective"].tolist()
    probs = result[["prob_0", "prob_1", "prob_2"]].to_numpy()
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert result["predicted_label"].tolist() == list(
        np.array(CLASSES)[probs.argmax(axis=1)]
    )


def test_a_fit_learns_the_signal_it_was_given(tmp_path: Path) -> None:
    study, tables = _two_entries(tmp_path)
    feature = _fit(study, tables, steps=200)
    df = tables[C]

    result = feature.apply(df)

    labeled = df["perspective"] == 0
    truth = [_label(int(f), 2) for f in df.loc[labeled, "frame"].tolist()]
    predicted: list[int] = result.loc[labeled, "predicted_label"].tolist()
    hits = sum(1 for guess, label in zip(predicted, truth) if guess == label)
    assert hits / len(truth) > 0.8


def test_a_gap_in_the_frames_splits_a_series_so_each_side_is_predicted_alone(
    tmp_path: Path,
) -> None:
    study, tables = _two_entries(tmp_path)
    feature = _fit(study, tables)
    frames = [*range(0, 30), *range(40, 70)]
    whole = _table(C, frames, offset=2)
    second = whole[whole["frame"] >= 40].reset_index(drop=True)

    together = feature.apply(whole)
    alone = feature.apply(second)

    after = together[together["frame"] >= 40].reset_index(drop=True)
    np.testing.assert_allclose(
        after[["prob_0", "prob_1", "prob_2"]].to_numpy(),
        alone[["prob_0", "prob_1", "prob_2"]].to_numpy(),
        atol=1e-6,
    )


def test_the_convolutions_of_a_tcn_read_only_their_receptive_field(
    tmp_path: Path,
) -> None:
    study, tables = _two_entries(tmp_path)
    feature = _fit(study, tables, head="tcn")
    base = _table(C, range(FRAMES), offset=2, pair=False)
    far, near = base.copy(), base.copy()
    far.loc[far["frame"] == 50, FEATURES] += 5.0
    near.loc[near["frame"] == 33, FEATURES] += 5.0
    target = base["frame"] == 30

    probabilities = [
        feature.apply(table).loc[target, ["prob_0", "prob_1", "prob_2"]].to_numpy()
        for table in (base, far, near)
    ]

    # Two blocks of kernel 3 read 1 + 2 * 3 = 7 frames: three on each side.
    np.testing.assert_allclose(probabilities[1], probabilities[0], atol=1e-6)
    assert not np.allclose(probabilities[2], probabilities[0], atol=1e-6)


def test_an_mlp_scores_each_frame_by_itself(tmp_path: Path) -> None:
    study, tables = _two_entries(tmp_path)
    feature = _fit(study, tables, head="mlp")
    base = _table(C, range(FRAMES), offset=2, pair=False)
    changed = base.copy()
    changed.loc[changed["frame"] == 31, FEATURES] += 5.0

    before = feature.apply(base)
    after = feature.apply(changed)

    others = base["frame"] != 31
    np.testing.assert_allclose(
        after.loc[others, ["prob_0", "prob_1", "prob_2"]].to_numpy(),
        before.loc[others, ["prob_0", "prob_1", "prob_2"]].to_numpy(),
        atol=1e-6,
    )


def test_padding_the_last_block_of_a_transformer_changes_no_output() -> None:
    frames = torch.as_tensor(
        np.random.default_rng(5).normal(size=(30, 4)).astype(np.float32)
    )[None]
    outputs: list[torch.Tensor] = []
    # The window enters no weight, so one seed builds one network at each window:
    # one block of 30 frames, one of 32 with two padded, and two of 20 that read
    # each other, ten of them padded. Every frame reads all 30 frames in each.
    for window in (30, 32, 20):
        seed_torch(0, device="cpu")
        config = TransformerConfig(
            hidden=8, layers=2, attention_heads=2, window=window, kernel_size=3
        )
        network = assemble_network(
            "transformer", config, input_dropout=0.1, n_features=4, n_classes=3
        ).eval()
        with torch.no_grad():
            outputs.append(network(frames))

    torch.testing.assert_close(outputs[1], outputs[0], atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(outputs[2], outputs[0], atol=1e-6, rtol=1e-5)


def test_a_transformer_predicts_a_long_series_in_one_pass() -> None:
    seed_torch(0, device="cpu")
    config = TransformerConfig(hidden=16, layers=2, attention_heads=2)
    network = assemble_network(
        "transformer", config, input_dropout=0.1, n_features=4, n_classes=3
    ).eval()
    frames = np.random.default_rng(6).normal(size=(20_000, 4)).astype(np.float32)

    # Attention over the whole series would hold a 20,000 by 20,000 score matrix
    # per attention head and layer, 1.6 GB in float32. Blocks of 64 frames that
    # read their neighbors hold 192 scores per frame.
    probabilities = predict_probabilities(network, frames, device="cpu")

    assert probabilities.shape == (20_000, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_a_unet_pads_a_series_by_repeating_its_last_frame() -> None:
    seed_torch(0, device="cpu")
    config = UnetConfig(hidden=8, depth=3, kernel_size=3)
    network = assemble_network(
        "unet", config, input_dropout=0.1, n_features=4, n_classes=3
    ).eval()
    frames = torch.as_tensor(
        np.random.default_rng(8).normal(size=(1, 13, 4)).astype(np.float32)
    )
    # 13 frames pad to 16, and the series spelled out to 16 needs no padding.
    repeated = torch.cat([frames, frames[:, -1:].expand(-1, 3, -1)], dim=1)

    with torch.no_grad():
        padded = network(frames)
        spelled_out = network(repeated)[:, :13]

    torch.testing.assert_close(padded, spelled_out, atol=0.0, rtol=0.0)


def test_a_unet_trains_on_one_crop_of_one_frame_and_predicts_any_length() -> None:
    seed_torch(0, device="cpu")
    config = UnetConfig(hidden=8, depth=3, kernel_size=3)
    network = assemble_network(
        "unet", config, input_dropout=0.1, n_features=4, n_classes=3
    )
    rng = np.random.default_rng(7)

    # A crop of one frame is padded to 8, and the deepest level that normalizes a
    # batch still holds two frames of it.
    for length in (1, 5, 8, 13):
        crop = torch.as_tensor(rng.normal(size=(1, length, 4)).astype(np.float32))
        assert network.train()(crop).shape == (1, length, 3)
    frames = rng.normal(size=(FRAMES + 3, 4)).astype(np.float32)
    probabilities = predict_probabilities(network.eval(), frames, device="cpu")

    assert probabilities.shape == (FRAMES + 3, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_a_row_of_no_series_takes_the_default_class(tmp_path: Path) -> None:
    study, tables = _two_entries(tmp_path)
    feature = _fit(study, tables, default_class=2)
    df = tables[C].copy()
    df["id1"] = df["id1"].astype("float64")
    df.loc[df.index[3], "id1"] = np.nan

    result = feature.apply(df)

    assert np.isnan(result.loc[3, ["prob_0", "prob_1", "prob_2"]].to_numpy()).all()
    assert result.loc[3, "predicted_label"] == 2


def test_a_frame_that_a_series_holds_twice_is_refused(tmp_path: Path) -> None:
    study, tables = _two_entries(tmp_path)
    feature = _fit(study, tables)
    df = pd.concat([tables[C], tables[C].iloc[:1]], ignore_index=True)

    with pytest.raises(ValueError, match="appears in more than one row"):
        feature.apply(df)


# --- Label smoothing and refinement stages ---------------------------------------


def _weights(bundle: SequenceClassifierBundle) -> dict[str, npt.NDArray[np.float32]]:
    return bundle["models"][-1]["weights"]


def test_label_smoothing_trains_other_weights_from_one_seed(tmp_path: Path) -> None:
    study, tables = _two_entries(tmp_path)

    plain = _weights(_saved(_fit(study, tables, "plain"), tmp_path / "plain"))
    smoothed = _weights(
        _saved(
            _fit(study, tables, "smoothed", label_smoothing=0.1), tmp_path / "smoothed"
        )
    )

    assert plain.keys() == smoothed.keys()
    assert any(
        not np.array_equal(weights, smoothed[name])
        for name, weights in plain.items()
        if weights.dtype.kind == "f"
    )


def _staged_fit(
    stages: int, monkeypatch: pytest.MonkeyPatch
) -> tuple[nn.Module, list[int]]:
    """Train a small TCN of *stages* stages, and record the batch of every loss term."""
    recorded: list[int] = []
    original = functional.cross_entropy

    def spy(
        logits: torch.Tensor,
        target: torch.Tensor,
        weight: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> torch.Tensor:
        recorded.append(int(logits.shape[0]))
        return original(logits, target, weight=weight, label_smoothing=label_smoothing)

    rng = np.random.default_rng(4)
    lengths = np.array([50, 40], dtype=np.intp)
    frames = rng.normal(size=(int(lengths.sum()), 4)).astype(np.float32)
    labels = rng.integers(0, 3, size=int(lengths.sum())).astype(np.intp)
    with deterministic_torch(device="cpu", n_threads=1):
        seed_torch(2, device="cpu")
        network = assemble_network(
            "tcn",
            TcnConfig(hidden=8, blocks=2, stages=stages),
            input_dropout=0.1,
            n_features=4,
            n_classes=3,
        )
        monkeypatch.setattr(functional, "cross_entropy", spy)
        train_network(
            network,
            frames,
            labels,
            Sampler.of(lengths, 20, 4),
            cross_entropy_loss(np.ones(3), 0.0),
            steps=12,
            learning_rate=0.02,
            weight_decay=1e-3,
            pct_start=0.1,
            grad_clip=1.0,
            seed=2,
            device="cpu",
            check=lambda: None,
        )
    return network, recorded


def test_every_stage_of_a_network_trains_on_a_loss_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network, losses = _staged_fit(2, monkeypatch)

    # Two loss terms per step, one for each stage, over the frames of one batch.
    assert len(losses) == 2 * 12
    assert losses[0::2] == losses[1::2]
    assert isinstance(network, StagedNetwork)
    stages = network.stage_logits(torch.zeros(1, 30, 4))
    assert [tuple(logits.shape) for logits in stages] == [(1, 30, 3), (1, 30, 3)]
    for name, parameter in network.named_parameters():
        assert parameter.grad is not None, name
        assert bool(parameter.grad.abs().sum() > 0), name
    assert any(
        name.startswith("refinements.0.") for name, _ in network.named_parameters()
    )


def test_a_network_of_one_stage_keeps_the_parameters_of_its_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    network, losses = _staged_fit(1, monkeypatch)

    assert len(losses) == 12
    assert all(key.startswith("head.") for key in network.state_dict())


def test_a_two_stage_model_applies_the_same_after_it_is_saved_and_loaded(
    tmp_path: Path,
) -> None:
    study, tables = _two_entries(tmp_path)
    fitted = _fit(study, tables, head="tcn", head_config={"blocks": 2, "stages": 2})
    before = fitted.apply(tables[C])
    bundle = _saved(fitted, tmp_path / "saved")

    reloaded = SequenceClassifier(
        SequenceClassifier.Inputs((Result(feature="temporal-stack"),)),
        params={"model": {"feature": "sequence-classifier"}, "default_class": 99},
    )
    assert reloaded.load_state(
        tmp_path / "elsewhere",
        {"model": tmp_path / "saved" / "sequence_classifier_model.joblib"},
        {},
    )

    assert bundle["head_config"]["stages"] == 2
    assert any(name.startswith("refinements.") for name in _weights(bundle))
    pd.testing.assert_frame_equal(reloaded.apply(tables[C]), before)


def test_a_bundle_without_stages_loads_as_one_stage(tmp_path: Path) -> None:
    study, tables = _two_entries(tmp_path)
    fitted = _fit(study, tables, head="tcn")
    before = fitted.apply(tables[C])
    bundle = _saved(fitted, tmp_path / "saved")
    del bundle["head_config"]["stages"]
    path = tmp_path / "old" / "sequence_classifier_model.joblib"
    path.parent.mkdir()
    _ = joblib.dump(bundle, path)

    reloaded = SequenceClassifier(
        SequenceClassifier.Inputs((Result(feature="temporal-stack"),)),
        params={"model": {"feature": "sequence-classifier"}, "default_class": 99},
    )
    assert reloaded.load_state(tmp_path / "elsewhere", {"model": path}, {})

    pd.testing.assert_frame_equal(reloaded.apply(tables[C]), before)


# --- Saving and loading -----------------------------------------------------------


def test_a_fitted_model_applies_the_same_after_it_is_saved_and_loaded(
    tmp_path: Path,
) -> None:
    study, tables = _two_entries(tmp_path)
    fitted = _fit(study, tables)
    before = fitted.apply(tables[C])
    bundle = _saved(fitted, tmp_path / "saved")

    reloaded = SequenceClassifier(
        SequenceClassifier.Inputs((Result(feature="temporal-stack"),)),
        params={"model": {"feature": "sequence-classifier"}, "default_class": 99},
    )
    assert reloaded.load_state(
        tmp_path / "elsewhere",
        {"model": tmp_path / "saved" / "sequence_classifier_model.joblib"},
        {},
    )

    pd.testing.assert_frame_equal(reloaded.apply(tables[C]), before)
    assert bundle["environment"]["torch"] == torch.__version__
    assert bundle["environment"]["device"] == "cpu"
    assert bundle["classes"] == CLASSES
    assert bundle["columns"] == FEATURES


def test_a_cached_run_loads_without_a_fit(tmp_path: Path) -> None:
    study, tables = _two_entries(tmp_path)
    fitted = _fit(study, tables)
    fitted.save_state(tmp_path / "run")
    again = _feature()

    assert again.load_state(
        tmp_path / "run", {"templates": study.templates}, {"labels": study.label_files}
    )
    pd.testing.assert_frame_equal(again.apply(tables[C]), fitted.apply(tables[C]))


def test_a_bundle_that_fails_to_write_leaves_no_cached_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study, tables = _two_entries(tmp_path)
    fitted = _fit(study, tables)

    def fail(value: object, filename: object) -> None:
        Path(str(filename)).write_bytes(b"partial")
        message = "disk full"
        raise OSError(message)

    monkeypatch.setattr(joblib, "dump", fail)
    with pytest.raises(OSError, match="disk full"):
        fitted.save_state(tmp_path / "run")

    assert not (tmp_path / "run" / "sequence_classifier_model.joblib").exists()


# --- Fitting -------------------------------------------------------------------------


def test_only_the_train_entries_the_templates_run_names_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study, tables = _two_entries(tmp_path)
    seen = _record_training_runs(monkeypatch)

    _ = _fit(study, tables)

    # A and B are 60 frames each; C is a test entry and trains nothing.
    assert seen == [[FRAMES, FRAMES]]


def test_class_indices_are_the_positions_of_the_labels_among_the_classes() -> None:
    labels = np.array([7, 2, 2, 11, 7, 11], dtype=np.intp)

    indices = module.class_indices(labels, [2, 7, 11])

    assert indices.tolist() == [1, 0, 0, 2, 1, 2]
    assert indices.dtype == np.intp


def test_class_indices_follow_the_order_of_classes_that_are_not_sorted() -> None:
    labels = np.array([7, 2, 11], dtype=np.intp)

    assert module.class_indices(labels, [11, 2, 7]).tolist() == [2, 1, 0]


def test_class_indices_refuse_a_label_outside_the_classes() -> None:
    with pytest.raises(ValueError, match="label 5"):
        _ = module.class_indices(np.array([2, 5], dtype=np.intp), [2, 7])


def test_a_fit_lists_the_classes_of_each_run_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study, tables = _two_entries(tmp_path)
    original = np.unique
    scanned: list[int] = []

    def spy(array: npt.NDArray[np.intp]) -> npt.NDArray[np.intp]:
        scanned.append(len(array))
        return original(array)

    monkeypatch.setattr(np, "unique", spy)

    fitted = _fit(study, tables)

    # A and B are one run of 60 frames each.
    assert scanned == [FRAMES, FRAMES]
    assert _saved(fitted, tmp_path / "saved")["classes"] == [0, 1, 2]


def test_a_run_ends_at_a_frame_gap_and_a_short_run_does_not_train(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames: dict[Entry, Sequence[int]] = {
        A: [*range(0, 30), *range(40, 47), *range(60, 100)]
    }
    study, tables = _study(tmp_path, {A: 0, B: 1}, train=[A, B], frames=frames)
    seen = _record_training_runs(monkeypatch)

    _ = _fit(study, tables)

    # A holds runs of 30, 7 (under min_run 8) and 40 frames; B one run of 60.
    assert seen == [[30, 40, 60]]


def test_a_fit_over_one_class_is_refused(tmp_path: Path) -> None:
    events = {
        A: [(f, 0, 1, 0) for f in range(FRAMES)],
        B: [(f, 0, 1, 0) for f in range(FRAMES)],
    }
    study = write_templates_study(tmp_path, events, train=[A, B])
    tables = {A: _table(A, range(FRAMES)), B: _table(B, range(FRAMES))}
    feature = _feature()
    assert not feature.load_state(
        tmp_path / "run", {"templates": study.templates}, {"labels": study.label_files}
    )

    with pytest.raises(RuntimeError, match="a classifier needs two or more"):
        feature.fit(_stream(tables))


def test_a_train_entry_outside_the_steps_scope_is_refused(tmp_path: Path) -> None:
    study, tables = _two_entries(tmp_path)
    feature = _feature()
    assert not feature.load_state(
        tmp_path / "run", {"templates": study.templates}, {"labels": study.label_files}
    )
    narrower = {entry: table for entry, table in tables.items() if entry != B}

    with pytest.raises(
        ValueError, match=r"1 train entries .* not in this step's scope"
    ) as refused:
        feature.fit(_stream(narrower))

    assert FIT_SCOPE_REMEDY in str(refused.value)


def test_the_columns_a_network_reads_are_the_ones_named(tmp_path: Path) -> None:
    study, tables = _two_entries(tmp_path)

    bundle = _saved(_fit(study, tables, columns=["f2", "f0"]), tmp_path / "saved")

    assert bundle["columns"] == ["f2", "f0"]
    assert len(bundle["models"][0]["mean"]) == 2


def test_a_missing_value_standardizes_to_the_mean_and_the_fit_finishes(
    tmp_path: Path,
) -> None:
    study, tables = _two_entries(tmp_path)
    tables[A].loc[tables[A].index[4], "f1"] = np.nan

    feature = _fit(study, tables)

    assert np.isfinite(
        feature.apply(tables[C])[["prob_0", "prob_1", "prob_2"]].to_numpy()
    ).all()


# --- Cross-validation ------------------------------------------------------------------


def test_every_fold_model_trains_without_its_fold_and_the_full_model_on_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [("train", f"s{i}") for i in range(4)]
    frames = {entry: range(40 + 10 * index) for index, entry in enumerate(entries)}
    study, tables = _study(
        tmp_path,
        {entry: i for i, entry in enumerate(entries)},
        train=entries,
        frames=frames,
    )
    runs = _record_training_runs(monkeypatch)

    feature = _fit(study, tables, cv_folds=2, cv_seed=1, steps=20)

    bundle = _saved(feature, tmp_path / "saved")
    folds = pd.read_parquet(tmp_path / "saved" / "cv_folds.parquet")
    lengths = {entry: 40 + 10 * index for index, entry in enumerate(entries)}
    fold_of = {
        (g, s): int(f)
        for g, s, f in zip(folds["group"], folds["sequence"], folds["fold"])
    }
    assert sorted(fold_of) == sorted(entries)
    assert sorted(fold_of.values()) == [0, 0, 1, 1]
    for fold in range(2):
        outside = sorted(n for entry, n in lengths.items() if fold_of[entry] != fold)
        assert runs[fold] == outside
    assert runs[2] == sorted(lengths.values())
    assert [m["fold"] for m in bundle["models"]] == [0, 1, None]
    assert folds["n_rows"].tolist() == [
        lengths[(g, s)] for g, s in zip(folds["group"], folds["sequence"])
    ]


def _scored_by(
    bundle: SequenceClassifierBundle, model: int, df: pd.DataFrame, directory: Path
) -> npt.NDArray[np.float64]:
    """The probabilities that model *model* of *bundle* gives *df*, as a model of its own."""
    alone = {key: value for key, value in bundle.items() if key not in ("cv", "models")}
    alone["models"] = [bundle["models"][model]]
    directory.mkdir(parents=True)
    joblib.dump(alone, directory / "sequence_classifier_model.joblib")
    probe = SequenceClassifier(
        SequenceClassifier.Inputs((Result(feature="temporal-stack"),)),
        params={"model": {"feature": "sequence-classifier"}, "default_class": 99},
    )
    assert probe.load_state(
        directory / "run", {"model": directory / "sequence_classifier_model.joblib"}, {}
    )
    return probe.apply(df)[["prob_0", "prob_1", "prob_2"]].to_numpy()


def test_a_training_entry_is_scored_by_the_model_that_did_not_see_it(
    tmp_path: Path,
) -> None:
    entries = [("train", f"s{i}") for i in range(4)]
    study, tables = _study(
        tmp_path,
        {entry: i for i, entry in enumerate(entries)} | {C: 2},
        train=entries,
        test=[C],
    )
    feature = _fit(study, tables, cv_folds=2, steps=20)
    bundle = _saved(feature, tmp_path / "saved")
    cv = bundle.get("cv")
    assert cv is not None
    fold_of = {(g, s): f for g, s, f in cv["fold_of"]}
    full = len(bundle["models"]) - 1
    target = entries[0]

    scored = feature.apply(tables[target])[["prob_0", "prob_1", "prob_2"]].to_numpy()

    held_out = _scored_by(bundle, fold_of[target], tables[target], tmp_path / "fold")
    in_sample = _scored_by(bundle, full, tables[target], tmp_path / "full")
    np.testing.assert_allclose(scored, held_out, atol=1e-6)
    assert not np.allclose(scored, in_sample, atol=1e-6)
    # A test entry is scored by the model fitted on every training run.
    test_scored = feature.apply(tables[C])[["prob_0", "prob_1", "prob_2"]].to_numpy()
    np.testing.assert_allclose(
        test_scored,
        _scored_by(bundle, full, tables[C], tmp_path / "full-test"),
        atol=1e-6,
    )


def test_a_run_without_folds_fits_the_model_of_the_run_with_them(
    tmp_path: Path,
) -> None:
    entries = [("train", f"s{i}") for i in range(4)]
    study, tables = _study(
        tmp_path, {e: i for i, e in enumerate(entries)}, train=entries
    )

    plain = _saved(_fit(study, tables, "plain", steps=20), tmp_path / "plain")
    folded = _saved(
        _fit(study, tables, "folded", cv_folds=2, steps=20), tmp_path / "folded"
    )

    for name, weights in plain["models"][-1]["weights"].items():
        np.testing.assert_array_equal(weights, folded["models"][-1]["weights"][name])


def test_a_cached_run_with_folds_applies_the_same(tmp_path: Path) -> None:
    entries = [("train", f"s{i}") for i in range(4)]
    study, tables = _study(
        tmp_path, {e: i for i, e in enumerate(entries)}, train=entries
    )
    fitted = _fit(study, tables, cv_folds=2, steps=20)
    fitted.save_state(tmp_path / "run")
    again = _feature(cv_folds=2, steps=20)

    assert again.load_state(
        tmp_path / "run", {"templates": study.templates}, {"labels": study.label_files}
    )
    pd.testing.assert_frame_equal(
        again.apply(tables[entries[1]]), fitted.apply(tables[entries[1]])
    )


def test_tied_entries_share_a_fold_and_each_is_scored_by_that_fold(
    tmp_path: Path,
) -> None:
    entries = [("train", f"s{i}") for i in range(4)]
    study, tables = _study(
        tmp_path, {entry: i for i, entry in enumerate(entries)}, train=entries
    )
    group_by = {"train:s0": "mouse-a", "train:s3": ["mouse-a"]}

    feature = _fit(study, tables, cv_folds=2, cv_group_by=group_by, steps=20)

    bundle = _saved(feature, tmp_path / "saved")
    folds = pd.read_parquet(tmp_path / "saved" / "cv_folds.parquet")
    fold_of = {
        (str(g), str(s)): int(f)
        for g, s, f in zip(folds["group"], folds["sequence"], folds["fold"])
    }
    assert fold_of[entries[0]] == fold_of[entries[3]]
    assert fold_of[entries[1]] == fold_of[entries[2]] != fold_of[entries[0]]
    for index, entry in enumerate(entries):
        scored = feature.apply(tables[entry])[PROBS].to_numpy()
        held_out = _scored_by(
            bundle, fold_of[entry], tables[entry], tmp_path / f"fold-{index}"
        )
        np.testing.assert_allclose(scored, held_out, atol=1e-6)


# --- Cross-validation by block -----------------------------------------------------------


PROBS = ["prob_0", "prob_1", "prob_2"]


def _record_fit_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> list[set[tuple[tuple[str, str], int]]]:
    """Record the ``(entry, frame)`` of every frame each model fits on, and fit as usual."""
    recorded: list[set[tuple[tuple[str, str], int]]] = []
    original = SequenceClassifier._fit_model  # pyright: ignore[reportPrivateUsage]

    def spy(
        self: SequenceClassifier,
        runs: list[module.TrainingRun[np.intp]],
        columns: list[str],
        classes: list[int],
        fold: int | None,
        seed: int,
        start: module.SequenceClassifierModel | None = None,
    ) -> module.SequenceClassifierModel:
        recorded.append(
            {
                (run.entry, run.first_frame + offset)
                for run in runs
                if run.first_frame is not None
                for offset in range(len(run.y))
            }
        )
        return original(self, runs, columns, classes, fold, seed, start)

    monkeypatch.setattr(SequenceClassifier, "_fit_model", spy)
    return recorded


def _one_sequence(
    tmp_path: Path,
) -> tuple[TemplatesStudy, dict[Entry, pd.DataFrame]]:
    return _study(tmp_path, {A: 0}, train=[A])


def test_one_training_sequence_is_cut_into_blocks_that_fill_the_folds(
    tmp_path: Path,
) -> None:
    study, tables = _one_sequence(tmp_path)

    feature = _fit(
        study, tables, cv_folds=2, cv_unit="block", cv_blocks_per_sequence=4, steps=20
    )

    bundle = _saved(feature, tmp_path / "saved")
    folds = pd.read_parquet(tmp_path / "saved" / "cv_folds.parquet")
    assert folds[["block", "start", "stop"]].values.tolist() == [
        [0, 0, 15],
        [1, 15, 30],
        [2, 30, 45],
        [3, 45, 60],
    ]
    assert sorted(folds["fold"].tolist()) == [0, 0, 1, 1]
    assert folds["n_rows"].tolist() == [15, 15, 15, 15]
    assert (folds[["rows_0", "rows_1", "rows_2"]].sum(axis=1) == 15).all()
    saved_cv = bundle.get("cv")
    assert saved_cv is not None
    cv = cast("dict[str, Any]", saved_cv)
    assert cv["unit"] == "block"
    assert cv["blocks_per_sequence"] == 4
    assert cv["gap_frames"] == 0
    assert cv["fold_of"] == []
    assert [b[:5] for b in cv["blocks"]] == [
        ("train", "a", 0, 0, 15),
        ("train", "a", 1, 15, 30),
        ("train", "a", 2, 30, 45),
        ("train", "a", 3, 45, 60),
    ]
    assert [m["fold"] for m in bundle["models"]] == [0, 1, None]


def test_the_blocks_default_to_one_per_fold(tmp_path: Path) -> None:
    study, tables = _one_sequence(tmp_path)

    feature = _fit(study, tables, cv_folds=3, cv_unit="block", steps=20)

    assert feature.params.cv_blocks_per_sequence == 3
    feature.save_state(tmp_path / "saved")
    folds = pd.read_parquet(tmp_path / "saved" / "cv_folds.parquet")
    assert sorted(folds["fold"].tolist()) == [0, 1, 2]


def test_a_fold_model_trains_without_its_blocks_and_the_gap_around_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study, tables = _one_sequence(tmp_path)
    fitted = _record_fit_runs(monkeypatch)
    gap = 3

    feature = _fit(
        study,
        tables,
        cv_folds=2,
        cv_unit="block",
        cv_blocks_per_sequence=4,
        cv_gap_frames=gap,
        steps=20,
    )

    feature.save_state(tmp_path / "saved")
    folds = pd.read_parquet(tmp_path / "saved" / "cv_folds.parquet")
    assert len(fitted) == 3
    for fold in range(2):
        held = [
            (start - gap, stop + gap)
            for start, stop, f in zip(folds["start"], folds["stop"], folds["fold"])
            if f == fold
        ]
        expected = {
            (A, frame)
            for frame in range(FRAMES)
            if not any(first <= frame < stop for first, stop in held)
        }
        # A piece shorter than min_run does not train, so only a subset is promised
        # of what the gap leaves, and it is never a frame the gap took.
        assert fitted[fold] <= expected
        assert fitted[fold]
        for block_start, block_stop, f in zip(
            folds["start"], folds["stop"], folds["fold"]
        ):
            if f == fold:
                assert not any(
                    (A, frame) in fitted[fold]
                    for frame in range(block_start - gap, block_stop + gap)
                )
    assert fitted[2] == {(A, frame) for frame in range(FRAMES)}


def test_a_gap_that_leaves_a_piece_shorter_than_min_run_drops_that_piece(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study, tables = _one_sequence(tmp_path)
    runs = _record_training_runs(monkeypatch)

    _ = _fit(
        study,
        tables,
        cv_folds=2,
        cv_unit="block",
        cv_blocks_per_sequence=6,
        cv_gap_frames=2,
        min_run=8,
        steps=20,
    )

    for lengths in runs[:2]:
        assert lengths
        assert min(lengths) >= 8


def test_a_row_of_a_block_is_scored_by_the_model_of_its_fold(tmp_path: Path) -> None:
    study, tables = _study(tmp_path, {A: 0, C: 2}, train=[A], test=[C])
    feature = _fit(
        study,
        tables,
        cv_folds=2,
        cv_unit="block",
        cv_blocks_per_sequence=4,
        cv_gap_frames=2,
        steps=20,
    )
    bundle = _saved(feature, tmp_path / "saved")
    folds = pd.read_parquet(tmp_path / "saved" / "cv_folds.parquet")
    frame = tables[A]["frame"].to_numpy()
    in_fold = {fold: np.zeros(len(frame), dtype=bool) for fold in (0, 1)}
    for start, stop, fold in zip(folds["start"], folds["stop"], folds["fold"]):
        in_fold[int(fold)] |= (frame >= start) & (frame < stop)
    assert in_fold[0].sum() + in_fold[1].sum() == len(frame)

    scored = feature.apply(tables[A])[PROBS].to_numpy()

    for fold in (0, 1):
        alone = _scored_by(bundle, fold, tables[A], tmp_path / f"fold{fold}")
        np.testing.assert_allclose(
            scored[in_fold[fold]], alone[in_fold[fold]], atol=1e-6
        )
    full = _scored_by(bundle, 2, tables[C], tmp_path / "full")
    np.testing.assert_allclose(
        feature.apply(tables[C])[PROBS].to_numpy(), full, atol=1e-6
    )


def test_a_frame_outside_every_block_is_scored_by_the_full_model(
    tmp_path: Path,
) -> None:
    study, tables = _study(tmp_path, {A: 0}, train=[A])
    # Unlabeled frames beyond the labeled span are in no block.
    tables[A] = _table(A, range(FRAMES + 20))
    feature = _fit(
        study,
        tables,
        cv_folds=2,
        cv_unit="block",
        cv_blocks_per_sequence=2,
        steps=20,
    )
    bundle = _saved(feature, tmp_path / "saved")
    frame = tables[A]["frame"].to_numpy()
    outside = frame >= FRAMES

    scored = feature.apply(tables[A])[PROBS].to_numpy()

    full = _scored_by(bundle, 2, tables[A], tmp_path / "full")
    np.testing.assert_allclose(scored[outside], full[outside], atol=1e-6)
    assert not np.allclose(scored[~outside], full[~outside], atol=1e-6)


def test_the_blocks_do_not_depend_on_the_order_or_the_width_of_the_scope(
    tmp_path: Path,
) -> None:
    entries = [("train", f"s{i}") for i in range(3)]
    study, tables = _study(
        tmp_path,
        {entry: i for i, entry in enumerate(entries)} | {C: 2},
        train=entries,
        test=[C],
        frames={
            entries[0]: range(10, 70),
            entries[1]: range(45),
            entries[2]: range(60),
        },
    )
    items = [(f"{g}__{s}", table) for (g, s), table in sorted(tables.items())]

    def fitted(name: str, order: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
        feature = _feature(
            cv_folds=2, cv_unit="block", cv_blocks_per_sequence=3, steps=20
        )
        assert not feature.load_state(
            study.root / name,
            {"templates": study.templates},
            {"labels": study.label_files},
        )
        feature.fit(InputStream(lambda: iter(order), n_entries=len(order)))
        feature.save_state(tmp_path / name)
        return pd.read_parquet(tmp_path / name / "cv_folds.parquet")

    # The fit needs every training entry, so a narrower scope drops the test entry.
    train_only = [item for item in items if item[0].startswith("train")]
    base = fitted("base", train_only)
    reversed_ = fitted("reversed", train_only[::-1])
    widened = fitted("widened", items)

    pd.testing.assert_frame_equal(reversed_, base)
    pd.testing.assert_frame_equal(widened, base)
    first = base[base["sequence"] == "s0"]
    assert first["start"].min() == 10
    assert first["stop"].max() == 70


def test_the_unit_of_a_sequence_is_the_run_it_always_was(tmp_path: Path) -> None:
    entries = [("train", f"s{i}") for i in range(4)]
    study, tables = _study(
        tmp_path, {e: i for i, e in enumerate(entries)}, train=entries
    )

    default = _saved(
        _fit(study, tables, "default", cv_folds=2, steps=20), tmp_path / "default"
    )
    named = _saved(
        _fit(study, tables, "named", cv_folds=2, cv_unit="sequence", steps=20),
        tmp_path / "named",
    )

    assert list(pd.read_parquet(tmp_path / "default" / "cv_folds.parquet").columns) == [
        "group",
        "sequence",
        "fold",
        "n_rows",
        "rows_0",
        "rows_1",
        "rows_2",
    ]
    for saved in (default, named):
        cv = saved.get("cv")
        assert cv is not None
        assert sorted(cv) == ["fold_of", "folds", "seed"]
    for index, model in enumerate(default["models"]):
        for name, weights in model["weights"].items():
            np.testing.assert_array_equal(
                weights, named["models"][index]["weights"][name]
            )
    assert (tmp_path / "default" / "cv_folds.parquet").read_bytes() == (
        tmp_path / "named" / "cv_folds.parquet"
    ).read_bytes()


def test_a_cached_run_by_block_applies_the_same(tmp_path: Path) -> None:
    study, tables = _one_sequence(tmp_path)
    fitted = _fit(
        study, tables, steps=20, cv_folds=2, cv_unit="block", cv_blocks_per_sequence=4
    )
    fitted.save_state(tmp_path / "run")
    again = _feature(steps=20, cv_folds=2, cv_unit="block", cv_blocks_per_sequence=4)

    assert again.load_state(
        tmp_path / "run", {"templates": study.templates}, {"labels": study.label_files}
    )
    pd.testing.assert_frame_equal(again.apply(tables[A]), fitted.apply(tables[A]))


def test_a_cached_model_of_the_other_unit_is_refused(tmp_path: Path) -> None:
    study, tables = _one_sequence(tmp_path)
    _fit(
        study, tables, cv_folds=2, cv_unit="block", cv_blocks_per_sequence=4, steps=20
    ).save_state(tmp_path / "run")
    other = _feature(cv_folds=2, steps=20)

    with pytest.raises(RuntimeError, match="the other unit"):
        _ = other.load_state(
            tmp_path / "run",
            {"templates": study.templates},
            {"labels": study.label_files},
        )


def test_more_folds_than_blocks_is_refused(tmp_path: Path) -> None:
    study, tables = _one_sequence(tmp_path)

    with pytest.raises(ValueError, match="cannot deal 2 blocks into 3 folds"):
        _ = _fit(
            study,
            tables,
            cv_folds=3,
            cv_unit="block",
            cv_blocks_per_sequence=2,
            steps=20,
        )


def test_a_gap_that_leaves_a_fold_one_class_is_refused(tmp_path: Path) -> None:
    study, tables = _one_sequence(tmp_path)

    with pytest.raises(ValueError, match="leaves training runs"):
        _ = _fit(
            study,
            tables,
            cv_folds=2,
            cv_unit="block",
            cv_blocks_per_sequence=2,
            cv_gap_frames=40,
            steps=20,
        )


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"cv_unit": "block"}, "cut the folds of cv_folds"),
        ({"cv_gap_frames": 5}, "cut the folds of cv_folds"),
        ({"cv_folds": 2, "cv_gap_frames": 5}, "only apply with cv_unit block"),
        (
            {"cv_folds": 2, "cv_blocks_per_sequence": 4},
            "only apply with cv_unit block",
        ),
    ],
)
def test_block_settings_without_what_they_need_are_refused(
    overrides: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = _feature(**overrides)


# --- Progress and cancel ---------------------------------------------------------------


class _Recorder(NullProgressCallback):
    def __init__(self) -> None:
        self.phases: list[str] = []

    def on_phase(self, phase: str, message: str) -> None:
        self.phases.append(message)


def test_a_fit_names_each_model_and_a_cancel_stops_before_the_next(
    tmp_path: Path,
) -> None:
    entries = [("train", f"s{i}") for i in range(4)]
    study, tables = _study(
        tmp_path, {e: i for i, e in enumerate(entries)}, train=entries
    )
    feature = _feature(cv_folds=2, steps=20)
    recorder = _Recorder()
    feature.progress_callback = recorder
    assert not feature.load_state(
        tmp_path / "run", {"templates": study.templates}, {"labels": study.label_files}
    )

    feature.fit(_stream(tables))

    assert recorder.phases == ["fold 1 of 2", "fold 2 of 2", "all runs"]

    token = CancelToken()
    stopped = _feature(cv_folds=2, steps=20)
    stopped.cancel_token = token
    token.cancel()
    assert not stopped.load_state(
        tmp_path / "run2", {"templates": study.templates}, {"labels": study.label_files}
    )
    with pytest.raises(Cancelled):
        stopped.fit(_stream(tables))
    stopped.save_state(tmp_path / "run2")
    assert not (tmp_path / "run2" / "sequence_classifier_model.joblib").exists()


# --- A head of your own -----------------------------------------------------------------


class _LinearConfig(HeadConfig):
    """The options of the head that these tests register."""


def _linear_build(config: _LinearConfig, n_features: int, n_classes: int) -> nn.Module:
    return nn.Linear(n_features, n_classes)


def _linear_with_bias_build(
    config: _LinearConfig, n_features: int, n_classes: int
) -> nn.Module:
    return nn.Linear(n_features, n_classes, bias=False)


def test_a_head_registered_in_python_fits_and_applies(
    tmp_path: Path, head_registry: None
) -> None:
    _ = register_head(
        HeadSpec(
            name="linear",
            config=_LinearConfig,
            build=_linear_build,
            description="One linear layer per frame.",
        )
    )
    study, tables = _two_entries(tmp_path)

    feature = _fit(study, tables, head="linear", head_config={})

    result = feature.apply(tables[C])
    assert len(result) == len(tables[C])
    assert _saved(feature, tmp_path / "saved")["head"] == "linear"


LINEAR = HeadSpec(
    name="linear",
    config=_LinearConfig,
    build=_linear_build,
    description="One linear layer per frame.",
)


def test_a_head_that_a_distribution_installs_fits_and_applies(
    tmp_path: Path, head_registry: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    CountingEntryPoint.loads = 0
    _ = install_entry_points(
        monkeypatch,
        CountingEntryPoint(
            name="linear",
            value=f"{__name__}:LINEAR",
            group=sequence_heads.ENTRY_POINT_GROUP,
        ),
    )
    study, tables = _two_entries(tmp_path)

    feature = _fit(study, tables, head="linear", head_config={})

    assert len(feature.apply(tables[C])) == len(tables[C])
    assert _saved(feature, tmp_path / "saved")["head"] == "linear"
    assert HEADS["linear"] is LINEAR
    assert CountingEntryPoint.loads == 1


def test_a_model_warns_when_the_code_of_its_head_changed(
    tmp_path: Path,
    head_registry: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _ = register_head(
        HeadSpec(
            name="linear",
            config=_LinearConfig,
            build=_linear_build,
            description="One layer.",
        )
    )
    study, tables = _two_entries(tmp_path)
    _ = _saved(_fit(study, tables, head="linear", head_config={}), tmp_path / "run")
    monkeypatch.setitem(
        HEADS,
        "linear",
        HeadSpec(
            name="linear",
            config=_LinearConfig,
            build=_linear_with_bias_build,
            description="One layer.",
        ),
    )
    caplog.set_level(logging.WARNING)

    again = _feature(head="linear", head_config={})
    assert again.load_state(
        tmp_path / "run", {"templates": study.templates}, {"labels": study.label_files}
    )

    assert (
        "the code of head 'linear' changed since this model was fitted" in caplog.text
    )


def test_a_head_registered_in_python_takes_refinement_stages(
    tmp_path: Path, head_registry: None
) -> None:
    _ = register_head(
        HeadSpec(
            name="linear",
            config=_LinearConfig,
            build=_linear_build,
            description="One linear layer per frame.",
        )
    )
    study, tables = _two_entries(tmp_path)

    feature = _fit(study, tables, head="linear", head_config={"stages": 2})

    assert len(feature.apply(tables[C])) == len(tables[C])
    assert any(
        name.startswith("refinements.0.")
        for name in _weights(_saved(feature, tmp_path / "saved"))
    )


# --- Label controls ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("controls", "classes"),
    [({"remap": {2: 1}}, [0, 1]), ({"mask": [2]}, [0, 1])],
    ids=["remap", "mask"],
)
def test_the_network_trains_on_the_controlled_classes(
    tmp_path: Path, controls: dict[str, object], classes: list[int]
) -> None:
    study, tables = _two_entries(tmp_path)

    fitted = _fit(
        study, tables, labels={"kind": "behavior", **controls}, steps=20, head="mlp"
    )

    bundle = _saved(fitted, tmp_path / "saved")
    assert bundle["classes"] == classes
    assert "prob_2" not in fitted.apply(tables[C]).columns


# --- Warm start -------------------------------------------------------------------

SOURCE_STORAGE = "sequence-classifier__from__temporal-stack"
TEMPLATES_STORAGE = "extract-labeled-templates__from__temporal-stack"
RunKey = tuple[str, str]
OTHER: Sequence[Entry] = (("other", "x"),)


def _templates_run(
    features: Path, run_id: str, *, train: Sequence[Entry], test: Sequence[Entry] = ()
) -> RunKey:
    """Write the provenance of a templates run under *features*."""
    root = features / TEMPLATES_STORAGE / run_id
    root.mkdir(parents=True)
    listed = [*train, *test]
    pd.DataFrame(
        {
            "group": [g for g, _ in listed],
            "sequence": [s for _, s in listed],
            "split": ["train"] * len(train) + ["test"] * len(test),
            "count": 1,
            "proportion": 1.0,
        }
    ).to_parquet(root / "template_provenance.parquet")
    return TEMPLATES_STORAGE, run_id


def _source(
    features: Path,
    fitted: SequenceClassifier,
    run_id: str,
    *,
    templates: RunKey,
    init_from: RunKey | None = None,
    input_run: RunKey | None = None,
) -> RunKey:
    """Store *fitted* as a sequence-classifier run whose params name its references."""
    root = features / SOURCE_STORAGE / run_id
    fitted.save_state(root)
    named = {"templates": templates}
    if init_from is not None:
        named["init_from"] = init_from
    resolved = [
        {"where": f"params.{name}", "feature": storage, "run_id": run}
        for name, (storage, run) in named.items()
    ]
    if input_run is not None:
        resolved.append(
            {"where": "inputs[0]", "feature": input_run[0], "run_id": input_run[1]}
        )
    document = {
        "_params": {
            name: {"feature": storage, "run_id": run}
            for name, (storage, run) in named.items()
        },
        "_resolved": resolved,
    }
    (root / "params.json").write_text(json.dumps(document))
    return SOURCE_STORAGE, run_id


def _bundle_path(features: Path, source: RunKey) -> Path:
    return features / source[0] / source[1] / "sequence_classifier_model.joblib"


def _warm_feature(
    study: TemplatesStudy, features: Path, source: RunKey, **overrides: object
) -> SequenceClassifier:
    """A warm start from *source*, loaded and ready to fit."""
    feature = _feature(
        init_from={"feature": source[0], "run_id": source[1]}, **overrides
    )
    assert not feature.load_state(
        study.root / "warm",
        {"templates": study.templates, "init_from": _bundle_path(features, source)},
        {"labels": study.label_files},
    )
    return feature


def _warm(
    study: TemplatesStudy,
    tables: dict[Entry, pd.DataFrame],
    features: Path,
    source: RunKey,
    **overrides: object,
) -> SequenceClassifier:
    feature = _warm_feature(study, features, source, **overrides)
    feature.fit(_stream(tables))
    return feature


def _pretrained(
    tmp_path: Path, recorded: Sequence[Entry] = (A, B), **overrides: object
) -> tuple[TemplatesStudy, dict[Entry, pd.DataFrame], Path, RunKey]:
    """A study of A and B for training and C for testing, and a source fitted on A and B.

    The source's templates run records *recorded* as its train entries, which a
    fit under folds needs to be disjoint from A and B.
    """
    study, tables = _two_entries(tmp_path / "study")
    features = tmp_path / "features"
    templates = _templates_run(features, "t-source", train=recorded)
    source = _source(
        features,
        _fit(study, tables, "run", **overrides),
        "s-source",
        templates=templates,
    )
    return study, tables, features, source


def test_a_warm_start_standardizes_as_its_source_and_keeps_the_bundle_keys(
    tmp_path: Path,
) -> None:
    study, tables, features, source = _pretrained(tmp_path, OTHER)
    stored = SequenceClassifierModelArtifact().from_path(_bundle_path(features, source))
    full = stored["models"][-1]

    warm = _saved(_warm(study, tables, features, source, cv_folds=2), tmp_path / "warm")

    assert len(warm["models"]) == 3
    for model in warm["models"]:
        assert model["mean"] == full["mean"]
        assert model["std"] == full["std"]
    fresh = _saved(_fit(study, tables, cv_folds=2), tmp_path / "fresh")
    assert set(warm) == set(fresh)
    assert set(warm["models"][0]) == set(fresh["models"][0])


def _record_losses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record the loss of each training step, and train as usual."""
    from mosaic.behavior.feature_library import sequence_training

    losses: list[float] = []
    original = sequence_training.backpropagate

    def spy(loss: torch.Tensor) -> None:
        losses.append(float(loss.item()))
        original(loss)

    monkeypatch.setattr(sequence_training, "backpropagate", spy)
    return losses


def test_a_warm_start_begins_at_a_lower_loss_than_a_fresh_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study, tables, features, source = _pretrained(tmp_path)
    losses = _record_losses(monkeypatch)

    _ = _fit(study, tables)
    fresh = losses[0]
    losses.clear()
    _ = _warm(study, tables, features, source)

    assert losses[0] < fresh


def test_two_warm_starts_of_one_source_and_seed_are_equal(tmp_path: Path) -> None:
    study, tables, features, source = _pretrained(tmp_path)

    first = _saved(_warm(study, tables, features, source), tmp_path / "first")
    second = _saved(_warm(study, tables, features, source), tmp_path / "second")

    for name, values in _weights(first).items():
        np.testing.assert_array_equal(values, _weights(second)[name])


def test_each_model_of_a_warm_start_trains_from_the_sources_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study, tables, features, _ = _pretrained(tmp_path)
    starts: list[dict[str, npt.NDArray[np.float32]]] = []
    original = module.train_network

    def spy(network: nn.Module, *args: Any, **kwargs: Any) -> None:
        starts.append(
            {
                k: v.detach().cpu().numpy().copy()
                for k, v in network.state_dict().items()
            }
        )
        original(network, *args, **kwargs)

    monkeypatch.setattr(module, "train_network", spy)
    disjoint = _templates_run(features, "t-other", train=OTHER)
    other = _source(
        features,
        _fit(study, tables, run="other"),
        "s-other",
        templates=disjoint,
    )
    starts.clear()

    _ = _warm(study, tables, features, other, cv_folds=2)

    stored = SequenceClassifierModelArtifact().from_path(_bundle_path(features, other))
    assert len(starts) == 3
    for start in starts:
        for name, values in stored["models"][-1]["weights"].items():
            np.testing.assert_array_equal(start[name], values)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"head": "tcn"}, "head 'gru'.*head 'tcn'"),
        ({"head_config": {"hidden": 16, "layers": 1}}, "hidden"),
        ({"head_config": {"hidden": 8, "layers": 1, "stages": 2}}, "stages"),
        ({"columns": ["f0", "f1", "f2"]}, r"columns \['f0', 'f1', 'f2', 'f3'\]"),
    ],
    ids=["head", "hidden", "stages", "columns"],
)
def test_a_source_of_another_network_is_refused(
    tmp_path: Path, change: dict[str, object], message: str
) -> None:
    study, tables, features, source = _pretrained(tmp_path)
    feature = _warm_feature(study, features, source, **change)

    with pytest.raises(ValueError, match=message):
        feature.fit(_stream(tables))


def test_a_source_of_another_dropout_fits(tmp_path: Path) -> None:
    study, tables, features, source = _pretrained(tmp_path)

    warm = _warm(
        study,
        tables,
        features,
        source,
        head_config={"hidden": 8, "layers": 1, "dropout": 0.1},
    )

    assert _saved(warm, tmp_path / "warm")["head_config"]["dropout"] == 0.1


def test_a_class_the_source_lacks_is_refused(tmp_path: Path) -> None:
    study, tables, features, source = _pretrained(
        tmp_path, labels={"kind": "behavior", "mask": [2]}
    )
    feature = _warm_feature(study, features, source)

    with pytest.raises(ValueError, match=r"classes \[0, 1\].*class 2"):
        feature.fit(_stream(tables))


def _record_class_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[npt.NDArray[np.float64], npt.NDArray[np.intp]]]:
    """Record the class weights and the class index of each target of every fit."""
    recorded: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.intp]]] = []
    weights_built: list[npt.NDArray[np.float64]] = []
    build = module.cross_entropy_loss
    original = module.train_network

    def spy_loss(
        weights: npt.NDArray[np.float64], label_smoothing: float
    ) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
        weights_built.append(weights)
        return build(weights, label_smoothing)

    def spy(
        network: nn.Module,
        frames: npt.NDArray[np.float32],
        targets: npt.NDArray[np.intp],
        sampler: Sampler,
        loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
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
    ) -> None:
        recorded.append((weights_built.pop(), targets.copy()))
        original(
            network,
            frames,
            targets,
            sampler,
            loss,
            steps=steps,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            pct_start=pct_start,
            grad_clip=grad_clip,
            seed=seed,
            device=device,
            check=check,
            categories=categories,
        )

    monkeypatch.setattr(module, "cross_entropy_loss", spy_loss)
    monkeypatch.setattr(module, "train_network", spy)
    return recorded


@pytest.mark.parametrize("masked", [2, 1])
@pytest.mark.parametrize("how", ["balanced", "sqrt", "none"])
def test_a_warm_start_trains_on_a_subset_of_the_sources_classes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str, masked: int
) -> None:
    study, tables, features, source = _pretrained(tmp_path)
    recorded = _record_class_weights(monkeypatch)

    warm = _warm(
        study,
        tables,
        features,
        source,
        labels={"kind": "behavior", "mask": [masked]},
        class_weight=how,
    )

    assert _saved(warm, tmp_path / "warm")["classes"] == [0, 1, 2]
    assert {"prob_0", "prob_1", "prob_2"} <= set(warm.apply(tables[C]).columns)
    assert len(recorded) == 1
    weights, targets = recorded[0]
    kept = [c for c in CLASSES if c != masked]
    # Each class trains at its index in the source's class list.
    assert sorted(np.unique(targets).tolist()) == kept
    assert weights[masked] == 0.0
    assert np.isfinite(weights).all()
    assert (weights[kept] > 0).all()


def test_a_subset_warm_start_under_folds_does_not_report_the_absent_class_as_thin(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    study, tables, features, source = _pretrained(tmp_path, OTHER)
    caplog.set_level(logging.WARNING)

    warm = _warm(
        study,
        tables,
        features,
        source,
        labels={"kind": "behavior", "mask": [2]},
        cv_folds=2,
    )

    folds = pd.read_parquet(_saved_folds(warm, tmp_path / "warm"))
    assert folds["rows_2"].tolist() == [0, 0]
    assert "give it probability 0 there" not in caplog.text


def _saved_folds(feature: SequenceClassifier, root: Path) -> Path:
    feature.save_state(root)
    return root / "cv_folds.parquet"


@pytest.mark.parametrize("cv_folds", [None, 2])
def test_a_source_that_trained_on_a_test_entry_is_refused(
    tmp_path: Path, cv_folds: int | None
) -> None:
    study, tables, features, _ = _pretrained(tmp_path)
    seen = _templates_run(features, "t-seen", train=[A, C])
    source = _source(features, _fit(study, tables), "s-seen", templates=seen)

    with pytest.raises(ValueError, match=r"holds out: test/c"):
        _ = _warm_feature(study, features, source, cv_folds=cv_folds)


def test_under_folds_a_source_that_trained_on_a_train_entry_is_refused(
    tmp_path: Path,
) -> None:
    study, _, features, source = _pretrained(tmp_path)

    with pytest.raises(ValueError, match=r"train/a, train/b"):
        _ = _warm_feature(study, features, source, cv_folds=2)


def test_two_hops_back_a_source_that_trained_on_a_test_entry_is_refused(
    tmp_path: Path,
) -> None:
    study, tables, features, _ = _pretrained(tmp_path)
    fitted = _fit(study, tables)
    seen = _templates_run(features, "t-seen", train=[C])
    first = _source(features, fitted, "s-first", templates=seen)
    other = _templates_run(features, "t-other", train=OTHER)
    second = _source(features, fitted, "s-second", templates=other, init_from=first)

    with pytest.raises(ValueError, match=r"holds out: test/c"):
        _ = _warm_feature(study, features, second)


def test_a_chain_whose_init_from_ancestor_is_unreadable_is_refused(
    tmp_path: Path,
) -> None:
    study, tables, features, _ = _pretrained(tmp_path)
    other = _templates_run(features, "t-other", train=OTHER)
    missing = (SOURCE_STORAGE, "s-missing")
    second = _source(
        features, _fit(study, tables), "s-second", templates=other, init_from=missing
    )

    with pytest.raises(ValueError, match=r"s-missing.*params\.json is missing"):
        _ = _warm_feature(study, features, second)


def test_a_source_whose_templates_provenance_is_missing_is_refused(
    tmp_path: Path,
) -> None:
    study, tables, features, _ = _pretrained(tmp_path)
    source = _source(
        features,
        _fit(study, tables),
        "s-lost",
        templates=(TEMPLATES_STORAGE, "t-gone"),
    )

    with pytest.raises(ValueError, match=r"t-gone.*template_provenance\.parquet"):
        _ = _warm_feature(study, features, source)


def test_a_classifier_upstream_of_the_sources_input_that_trained_on_a_test_entry_is_refused(
    tmp_path: Path,
) -> None:
    study, tables, features, _ = _pretrained(tmp_path)
    fitted = _fit(study, tables)
    seen = _templates_run(features, "t-seen", train=[C])
    upstream = _source(features, fitted, "s-upstream", templates=seen)
    other = _templates_run(features, "t-other", train=OTHER)
    source = _source(features, fitted, "s-stacked", templates=other, input_run=upstream)

    with pytest.raises(ValueError, match=r"holds out: test/c"):
        _ = _warm_feature(study, features, source)


def test_an_unreadable_run_upstream_of_the_sources_input_is_not_refused(
    tmp_path: Path,
) -> None:
    study, tables, features, _ = _pretrained(tmp_path)
    other = _templates_run(features, "t-other", train=OTHER)
    source = _source(
        features,
        _fit(study, tables),
        "s-input",
        templates=other,
        input_run=("temporal-stack", "unreadable"),
    )

    warm = _warm(study, tables, features, source)

    assert _saved(warm, tmp_path / "warm")["classes"] == CLASSES


def test_a_load_that_asks_for_a_fit_reports_the_train_entries_of_the_templates(
    tmp_path: Path,
) -> None:
    study, _ = _study(tmp_path, {A: 0, B: 1, C: 2}, train=[B, A], test=[C])
    feature = _feature()

    assert not feature.load_state(
        tmp_path / "run", {"templates": study.templates}, {"labels": study.label_files}
    )

    assert reported_fit_entries(feature) == (A, B)


def test_a_load_that_finds_a_fitted_state_reports_no_fit_entries(
    tmp_path: Path,
) -> None:
    study, tables = _two_entries(tmp_path)
    _ = _saved(_fit(study, tables), tmp_path / "saved")
    reloaded = _feature()
    assert not reloaded.load_state(
        tmp_path / "other",
        {"templates": study.templates},
        {"labels": study.label_files},
    )
    assert reported_fit_entries(reloaded) == (A, B)

    assert reloaded.load_state(
        tmp_path / "saved",
        {"templates": study.templates},
        {"labels": study.label_files},
    )

    assert reported_fit_entries(reloaded) is None


# --- What a fit holds --------------------------------------------------------------


def _repeated(
    root: Path, repeats: int, *, padding: int = 36
) -> tuple[TemplatesStudy, dict[Entry, pd.DataFrame]]:
    """Two train entries of *repeats* runs of ``FRAMES`` frames, 70 frames apart.

    The gaps cut each entry's rows into runs, and *padding* noise columns widen the
    matrix.
    """
    frames = [f + 70 * repeat for repeat in range(repeats) for f in range(FRAMES)]
    study, tables = _study(
        root, {A: 0, B: 1}, train=[A, B], frames={A: frames, B: frames}
    )
    rng = np.random.default_rng(5)
    for table in tables.values():
        for column in range(padding):
            table[f"pad{column}"] = rng.standard_normal(len(table))
    return study, tables


def test_the_matrix_build_peaks_below_twice_the_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study, tables = _repeated(tmp_path, 60)
    builds = builds_before_training(monkeypatch, module)

    _ = _fit(study, tables)

    assert len(builds) == 1
    assert builds[0].matrix_bytes > 500_000
    assert builds[0].peak < 2 * builds[0].matrix_bytes
    # The estimate counts the arrays that grow with the data, not the bookkeeping.
    assert builds[0].peak <= 1.05 * builds[0].estimate


def test_the_preflight_refuses_before_the_fit_keeps_a_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [("train", f"e{i}") for i in range(16)]
    study, tables = _study(
        tmp_path,
        {entry: i % 2 for i, entry in enumerate(entries)},
        train=entries,
        counted=True,
    )

    def fit(attempt: int) -> SequenceClassifier:
        return _fit(study, tables, run=f"run{attempt}", steps=20)

    assert_preflight_precedes_the_runs(
        monkeypatch,
        fit,
        n_frames=len(entries) * FRAMES,
        target_row_bytes=np.dtype(np.intp).itemsize,
    )


def test_the_preflight_counts_the_labeled_rows_of_a_sparse_entry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    entries = [("train", f"e{i}") for i in range(16)]
    sparse = [*range(0, 40), *range(2000, 2040)]
    study, tables = _study(
        tmp_path,
        {entry: i % 2 for i, entry in enumerate(entries)},
        train=entries,
        frames=dict.fromkeys(entries, sparse),
        counted=True,
    )

    def fit(attempt: int) -> SequenceClassifier:
        return _fit(study, tables, run=f"run{attempt}", steps=20)

    assert_preflight_precedes_the_runs(
        monkeypatch,
        fit,
        n_frames=len(entries) * len(sparse),
        target_row_bytes=np.dtype(np.intp).itemsize,
    )


def test_the_preflight_refuses_at_the_peak_the_fit_reaches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    study, tables = _study(
        tmp_path,
        {A: 0, B: 1},
        train=[A, B],
        frames={A: range(10 * FRAMES), B: range(FRAMES)},
    )

    def fit(attempt: int) -> SequenceClassifier:
        return _fit(study, tables, run=f"run{attempt}", steps=20)

    assert_preflight_counts_the_estimate(monkeypatch, module, fit)
