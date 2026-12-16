"""``ClassifierIdentityNetwork``: assembly, checkpoint contract, round trip.

Two tiers, because the backbone is the expensive part and most of what can go
wrong does not need it. The first tier runs without ``torch`` or ``timm`` and
covers the checkpoint's *contract*: which keys a frozen export keeps, what
metadata it must carry for a reload to reproduce the fit, and that a stale
format version is refused rather than loaded. The second constructs a real
small backbone and trains on synthetic crops.

The frozen-backbone case is the one worth pinning hardest. It saves the head
alone and refetches the backbone by name, so a reload that quietly tolerated
missing weights would produce a network with a random backbone -- which predicts
happily and is wrong, the exact failure mode a permissive ``strict=False``
invites.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from mosaic.behavior.model_library.identity_classifier import (
    CHECKPOINT_FORMAT_VERSION,
    ClassifierIdentityNetwork,
)
from mosaic.behavior.model_library.timm_backbone import (
    ARCHITECTURE_KEY,
    MODEL_ARGS_KEY,
    PRETRAINED_CFG_KEY,
    architecture_from_metadata,
    architecture_metadata,
    builtin_timm_name,
    create_timm_backbone,
    data_config_from_metadata,
)

# Selected by CI's `identity` job with `-m identity` rather than by a filename
# list in the workflow, so a new file here is covered the day it lands.
pytestmark = pytest.mark.identity

# A tiny timm model, so the torch-backed tests stay seconds rather than minutes.
_SMALL_BACKBONE = "resnet18"
_SMALL_SIZE = (64, 64)


# --- The checkpoint contract, without torch -------------------------------


def test_metadata_round_trips_as_a_data_config() -> None:
    """Exported metadata must be readable back as a preprocessing recipe.

    ``export_checkpoint`` writes ``image_size`` / ``mean`` / ``std`` as flat
    primitives and ``from_checkpoint`` hands the whole metadata mapping to
    ``data_config_from_metadata``. If the two ever spell a key differently the
    reload silently falls back to the backbone's *current* declared config
    rather than the one the fit used, so pin the pairing directly.
    """
    metadata = {
        "format_version": CHECKPOINT_FORMAT_VERSION,
        "model_name": "timm/whatever",
        "image_size": [96, 128],
        "mean": [0.1, 0.2, 0.3],
        "std": [0.4, 0.5, 0.6],
        "num_classes": 3,
    }
    resolved = data_config_from_metadata(metadata)
    assert resolved is not None
    assert resolved.image_size == (96, 128)
    assert resolved.mean == (0.1, 0.2, 0.3)
    assert resolved.std == (0.4, 0.5, 0.6)


def test_a_stale_format_version_is_refused(tmp_path: Path) -> None:
    """A checkpoint from another layout must raise, not load partially."""
    torch = pytest.importorskip("torch")

    path = tmp_path / "stale.pth"
    torch.save(
        {
            "state_dict": {},
            "metadata": {
                "format_version": CHECKPOINT_FORMAT_VERSION + 1,
                "model_name": _SMALL_BACKBONE,
                "num_classes": 2,
            },
        },
        path,
    )
    with pytest.raises(ValueError, match="format v"):
        _ = ClassifierIdentityNetwork.from_checkpoint(path)


@pytest.mark.parametrize(
    "stored",
    [
        {},
        {ARCHITECTURE_KEY: "resnet18"},
        {PRETRAINED_CFG_KEY: {"architecture": "resnet18"}},
        {ARCHITECTURE_KEY: "", PRETRAINED_CFG_KEY: {}},
        {ARCHITECTURE_KEY: 7, PRETRAINED_CFG_KEY: {}},
        {ARCHITECTURE_KEY: "resnet18", PRETRAINED_CFG_KEY: "not a mapping"},
        {ARCHITECTURE_KEY: "no_such_architecture", PRETRAINED_CFG_KEY: {}},
        {
            ARCHITECTURE_KEY: "resnet18",
            PRETRAINED_CFG_KEY: {},
            MODEL_ARGS_KEY: "not a mapping",
        },
    ],
)
def test_an_unusable_recorded_architecture_reads_as_absent(
    stored: dict[str, object],
) -> None:
    """A missing, malformed or unregistered record falls back to today's load."""
    pytest.importorskip("timm")

    assert architecture_from_metadata(stored) is None


@pytest.mark.slow
def test_a_recorded_config_key_this_timm_does_not_know_is_dropped(
    tmp_path: Path,
) -> None:
    """A checkpoint fitted under a newer timm still rebuilds under this one.

    ``PretrainedCfg`` rejects a keyword it has no field for, so the unknown key
    must not reach ``create_model``.
    """
    pytest.importorskip("timm")
    source = _hub_style_backbone(tmp_path / "hub", {})
    metadata = architecture_metadata(source)
    recorded: Any = metadata[PRETRAINED_CFG_KEY]
    metadata[PRETRAINED_CFG_KEY] = {**recorded, "field_from_a_newer_timm": "x"}

    architecture = architecture_from_metadata(metadata)

    assert architecture is not None
    assert "field_from_a_newer_timm" not in architecture.pretrained_cfg
    rebuilt = create_timm_backbone(
        "someowner/x", load_weights=False, architecture=architecture
    )
    assert (
        architecture_metadata(rebuilt)[PRETRAINED_CFG_KEY]
        == architecture_metadata(source)[PRETRAINED_CFG_KEY]
    )


def test_a_recorded_architecture_reads_back_with_tuples() -> None:
    """Lists in the checkpoint become the tuples timm declares."""
    pytest.importorskip("timm")

    architecture = architecture_from_metadata(
        {
            ARCHITECTURE_KEY: "resnet18",
            PRETRAINED_CFG_KEY: {"input_size": [3, 64, 64], "tag": "a1_in1k"},
        }
    )

    assert architecture is not None
    assert architecture.name == "resnet18"
    assert architecture.pretrained_cfg == {"input_size": (3, 64, 64), "tag": "a1_in1k"}


# --- The real backbone ----------------------------------------------------


@pytest.fixture
def trained() -> ClassifierIdentityNetwork:
    """A two-class network trained for two epochs on synthetic crops."""
    pytest.importorskip("torch")
    pytest.importorskip("timm")

    rng = np.random.default_rng(0)
    # Two visually separable classes: dark crops and bright ones. Enough signal
    # that two epochs move the head, which is all these tests need.
    dark = rng.integers(0, 80, size=(8, *_SMALL_SIZE, 3), dtype=np.uint8)
    bright = rng.integers(175, 256, size=(8, *_SMALL_SIZE, 3), dtype=np.uint8)
    images = np.concatenate([dark, bright], axis=0)
    labels = np.array([0] * 8 + [1] * 8, dtype=np.int64)

    net = ClassifierIdentityNetwork(
        num_classes=2,
        model_name=_SMALL_BACKBONE,
        image_size=_SMALL_SIZE,
        device="cpu",
    )
    _ = net.fit(images, labels, epochs=2, batch_size=4)
    return net


@pytest.mark.slow
def test_fit_reports_every_history_key(trained: ClassifierIdentityNetwork) -> None:
    """The history keys are a cross-model contract, not this model's choice.

    All three identity features write the same ``training_history.joblib``, so a
    renamed key here breaks anything reading another model's history.
    """
    rng = np.random.default_rng(1)
    images = rng.integers(0, 256, size=(6, *_SMALL_SIZE, 3), dtype=np.uint8)
    labels = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    history = trained.fit(images, labels, epochs=2, batch_size=3)

    assert set(history) == {"train_loss", "train_acc", "val_loss", "val_acc"}
    assert all(len(v) == 2 for v in history.values())


@pytest.mark.slow
def test_two_identical_runs_produce_identical_results() -> None:
    """Identical params and inputs must give identical outputs.

    Three things would break this and each is seeded separately: the shuffle,
    dropout, and the head's starting weights. The last is the easy one to lose --
    ``nn.Linear`` initializes from torch's *global* RNG, so a head built the
    stock way starts somewhere different on every run, and the whole fit lands
    somewhere different with it. Nothing downstream would notice: the run_id
    would match, the cache would hit, and the numbers would have moved.
    """
    pytest.importorskip("torch")
    pytest.importorskip("timm")

    rng = np.random.default_rng(7)
    images = rng.integers(0, 256, size=(6, *_SMALL_SIZE, 3), dtype=np.uint8)
    labels = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    probe = rng.integers(0, 256, size=(3, *_SMALL_SIZE, 3), dtype=np.uint8)

    def run() -> tuple[dict[str, list[float]], np.ndarray]:
        net = ClassifierIdentityNetwork(
            num_classes=2,
            model_name=_SMALL_BACKBONE,
            image_size=_SMALL_SIZE,
            device="cpu",
        )
        history = net.fit(images, labels, epochs=2, batch_size=3)
        return history, net.predict(probe)

    first_history, first_probs = run()
    second_history, second_probs = run()

    assert first_history == second_history
    np.testing.assert_array_equal(first_probs, second_probs)


@pytest.mark.slow
def test_predict_returns_a_probability_per_identity(
    trained: ClassifierIdentityNetwork,
) -> None:
    """``(N, num_classes)`` rows summing to 1 -- the shape every model shares."""
    rng = np.random.default_rng(2)
    images = rng.integers(0, 256, size=(5, *_SMALL_SIZE, 3), dtype=np.uint8)

    probs = trained.predict(images)

    assert probs.shape == (5, 2)
    assert probs.dtype == np.float32
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(5), rtol=1e-5)


@pytest.mark.slow
def test_grayscale_crops_are_accepted(trained: ClassifierIdentityNetwork) -> None:
    """A 1-channel crop must reach a 3-channel backbone, not raise."""
    rng = np.random.default_rng(3)
    images = rng.integers(0, 256, size=(4, *_SMALL_SIZE, 1), dtype=np.uint8)

    assert trained.predict(images).shape == (4, 2)


@pytest.mark.slow
def test_a_frozen_export_keeps_only_the_head(
    trained: ClassifierIdentityNetwork, tmp_path: Path
) -> None:
    """The point of freezing: the backbone is refetched, never written."""
    torch = pytest.importorskip("torch")

    path = trained.export_checkpoint(tmp_path / "net.pth", class_labels=["a", "b"])
    stored = torch.load(path, map_location="cpu", weights_only=False)

    assert set(stored["state_dict"]) == {"head.weight", "head.bias"}
    assert stored["metadata"]["class_labels"] == ["a", "b"]
    assert stored["metadata"]["freeze_backbone"] is True


@pytest.mark.slow
def test_a_failed_write_leaves_no_checkpoint(
    trained: ClassifierIdentityNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A write that dies midway leaves neither a torn file nor a temporary one."""
    torch = pytest.importorskip("torch")

    def torn_save(_checkpoint: object, target: Path) -> None:
        _ = Path(target).write_bytes(b"torn")
        raise OSError("the disk is full")

    monkeypatch.setattr(torch, "save", torn_save)

    with pytest.raises(OSError, match="the disk is full"):
        _ = trained.export_checkpoint(tmp_path / "net.pth", class_labels=["a", "b"])

    assert list(tmp_path.iterdir()) == []


@pytest.mark.slow
def test_an_export_without_a_suffix_lands_at_the_pth_path(
    trained: ClassifierIdentityNetwork, tmp_path: Path
) -> None:
    path = trained.export_checkpoint(tmp_path / "net", class_labels=["a", "b"])

    assert path == tmp_path / "net.pth"
    assert [item.name for item in tmp_path.iterdir()] == ["net.pth"]


@pytest.mark.slow
def test_reload_reproduces_predictions(
    trained: ClassifierIdentityNetwork, tmp_path: Path
) -> None:
    """A round trip must be numerically identical, not merely close in shape.

    This is what a partially-loaded network fails: it returns the right shape
    from a random backbone.
    """
    rng = np.random.default_rng(4)
    images = rng.integers(0, 256, size=(5, *_SMALL_SIZE, 3), dtype=np.uint8)

    before = trained.predict(images)
    path = trained.export_checkpoint(tmp_path / "net.pth", class_labels=["a", "b"])
    reloaded = ClassifierIdentityNetwork.from_checkpoint(path)
    after = reloaded.predict(images)

    np.testing.assert_allclose(before, after, atol=1e-5)
    assert reloaded.num_classes == 2
    assert reloaded.image_size == _SMALL_SIZE


@pytest.mark.slow
def test_a_checkpoint_missing_head_weights_is_refused(tmp_path: Path) -> None:
    """Missing ``head.*`` must raise, where missing ``backbone.*`` is normal.

    ``from_checkpoint`` loads with ``strict=False`` so a frozen file's absent
    backbone keys are tolerated, then judges the result strictly. Without that
    second step every malformed file would load into a random head.
    """
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")

    torch.save(
        {
            "state_dict": {},
            "metadata": {
                "format_version": CHECKPOINT_FORMAT_VERSION,
                "model_name": _SMALL_BACKBONE,
                "image_size": list(_SMALL_SIZE),
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "num_classes": 2,
                "freeze_backbone": True,
            },
        },
        tmp_path / "headless.pth",
    )
    with pytest.raises(ValueError, match="head"):
        _ = ClassifierIdentityNetwork.from_checkpoint(tmp_path / "headless.pth")


# --- Reloading without the pretrained download ----------------------------


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        ("resnet18", "resnet18"),
        ("timm/resnet18.a1_in1k", "resnet18.a1_in1k"),
        ("hf-hub:timm/resnet18.a1_in1k", "resnet18.a1_in1k"),
        ("hf_hub:timm/resnet18.a1_in1k", "resnet18.a1_in1k"),
        ("BVRA/MegaDescriptor-L-384", None),
        ("hf-hub:BVRA/MegaDescriptor-L-384", None),
        ("timm/an_architecture_timm_lacks", None),
        ("timm/resnet18.no_such_tag", None),
        ("resnet18.no_such_tag", None),
        ("local-dir:/models/backbone", None),
    ],
)
def test_builtin_timm_name_keeps_only_names_timm_registers(
    model_name: str, expected: str | None
) -> None:
    """A name timm registers builds with no Hub request; any other needs the Hub."""
    pytest.importorskip("timm")

    assert builtin_timm_name(model_name) == expected


class _CreateModelCalls:
    """``timm.create_model`` stand-in: records each call, builds random weights.

    Keeps the tests offline and makes a request for pretrained weights or for a
    Hub repository visible instead of reaching the network.
    """

    def __init__(self, real: Callable[..., object]) -> None:
        self._real = real
        self.calls: list[tuple[str, bool]] = []
        self.configs: list[object] = []

    def __call__(
        self, model_name: str, *, pretrained: bool, **kwargs: object
    ) -> object:
        self.calls.append((model_name, pretrained))
        self.configs.append(kwargs.get("pretrained_cfg"))
        return self._real(
            model_name.removeprefix("hf-hub:").removeprefix("timm/"),
            pretrained=False,
            **kwargs,
        )


def _export_unfrozen(
    tmp_path: Path, model_name: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, np.ndarray, np.ndarray]:
    """Fit and export an unfrozen network built offline; return path, images, probs."""
    timm = pytest.importorskip("timm")
    pytest.importorskip("torch")

    rng = np.random.default_rng(5)
    images = rng.integers(0, 256, size=(8, *_SMALL_SIZE, 3), dtype=np.uint8)
    labels = np.array([0, 1] * 4, dtype=np.int64)

    writer_calls = _CreateModelCalls(timm.create_model)
    with monkeypatch.context() as patch:
        patch.setattr(timm, "create_model", writer_calls)
        net = ClassifierIdentityNetwork(
            num_classes=2,
            model_name=model_name,
            image_size=_SMALL_SIZE,
            freeze_backbone=False,
            device="cpu",
        )
    _ = net.fit(images, labels, epochs=1, batch_size=4)
    path = net.export_checkpoint(tmp_path / "net.pth", class_labels=["a", "b"])
    return path, images, net.predict(images)


def _without_architecture(path: Path, **changes: object) -> None:
    """Rewrite *path* as a checkpoint written before the architecture was recorded."""
    torch = pytest.importorskip("torch")
    stored = torch.load(path, map_location="cpu", weights_only=False)
    for key in (ARCHITECTURE_KEY, PRETRAINED_CFG_KEY):
        _ = stored["metadata"].pop(key, None)
    stored["metadata"].update(changes)
    torch.save(stored, path)


@pytest.mark.slow
@pytest.mark.parametrize("model_name", [_SMALL_BACKBONE, "timm/resnet18.a1_in1k"])
def test_an_unfrozen_checkpoint_loads_from_its_recorded_architecture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_name: str
) -> None:
    """The checkpoint holds every backbone weight and names its architecture.

    The backbone is built from the recorded architecture and ``pretrained_cfg``
    with ``pretrained=False``, whatever the name that was fitted.
    """
    timm = pytest.importorskip("timm")
    path, images, expected = _export_unfrozen(tmp_path, model_name, monkeypatch)

    reader_calls = _CreateModelCalls(timm.create_model)
    monkeypatch.setattr(timm, "create_model", reader_calls)
    reloaded = ClassifierIdentityNetwork.from_checkpoint(path)

    assert reader_calls.calls == [("resnet18", False)]
    assert reader_calls.configs[0] is not None
    np.testing.assert_allclose(reloaded.predict(images), expected, atol=1e-5)


def _hub_style_backbone(directory: Path, model_args: dict[str, object]) -> object:
    """A resnet18 built from a ``local-dir:`` config that carries *model_args*."""
    timm = pytest.importorskip("timm")
    directory.mkdir()
    pushed_args = {"num_classes": 1000, "in_chans": 3, "global_pool": "avg"}
    config = {
        "architecture": "resnet18",
        "num_classes": 0,
        "num_features": 512,
        "model_args": {**pushed_args, **model_args},
        "pretrained_cfg": {
            "tag": "x",
            "input_size": [3, 64, 64],
            "mean": [0.5, 0.5, 0.5],
            "std": [0.5, 0.5, 0.5],
        },
    }
    _ = (directory / "config.json").write_text(json.dumps(config))
    return timm.create_model(f"local-dir:{directory}", pretrained=False, num_classes=0)


@pytest.mark.slow
def test_a_rebuilt_backbone_keeps_the_constructor_args_of_its_hub_config(
    tmp_path: Path,
) -> None:
    """``model_args`` change the outputs without changing any weight shape.

    Rebuilding from the architecture name and ``pretrained_cfg`` alone would
    load every weight and predict plausible wrong identities.
    """
    torch = pytest.importorskip("torch")
    source: Any = _hub_style_backbone(tmp_path / "hub", {"global_pool": "max"})
    source.eval()

    metadata = architecture_metadata(source)
    architecture = architecture_from_metadata(metadata)
    assert metadata[MODEL_ARGS_KEY] == {
        "num_classes": 1000,
        "in_chans": 3,
        "global_pool": "max",
    }
    assert architecture is not None
    rebuilt: Any = create_timm_backbone(
        "someowner/x", load_weights=False, architecture=architecture
    )
    rebuilt.eval()
    _ = rebuilt.load_state_dict(source.state_dict(), strict=True)

    batch = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        expected = source(batch)
        actual = rebuilt(batch)
    torch.testing.assert_close(actual, expected)
    assert architecture_metadata(rebuilt) == metadata


@pytest.mark.slow
def test_a_rebuild_passes_only_keywords_every_timm_accepts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``create_model`` before 1.0.31 has no ``pretrained_model_args`` keyword.

    The constructor arguments reach the model class, which rejects an unknown
    keyword, so the rebuild must not pass it.
    """
    timm = pytest.importorskip("timm")
    source = _hub_style_backbone(tmp_path / "hub", {"global_pool": "max"})
    architecture = architecture_from_metadata(architecture_metadata(source))
    assert architecture is not None
    real_create_model = timm.create_model

    def create_model_without_the_keyword(*args: Any, **kwargs: Any) -> object:
        if "pretrained_model_args" in kwargs:
            msg = "unexpected keyword argument 'pretrained_model_args'"
            raise TypeError(msg)
        return real_create_model(*args, **kwargs)

    monkeypatch.setattr(timm, "create_model", create_model_without_the_keyword)

    rebuilt = create_timm_backbone(
        "someowner/x", load_weights=False, architecture=architecture
    )

    assert architecture_metadata(rebuilt) == architecture_metadata(source)


def test_a_backbone_that_does_not_keep_its_constructor_args_records_no_architecture() -> (
    None
):
    """Before timm 1.0.31 a model has no ``pretrained_model_args``.

    A Hub backbone's constructor arguments are then unknown, so recording an
    empty set would rebuild a different network.
    """
    backbone = SimpleNamespace(pretrained_cfg={"architecture": "resnet18"})

    assert architecture_metadata(backbone) == {}


@pytest.mark.slow
def test_a_backbone_without_constructor_args_records_none() -> None:
    """A registry-built backbone has no ``model_args`` to record."""
    timm = pytest.importorskip("timm")
    backbone = timm.create_model(_SMALL_BACKBONE, pretrained=False, num_classes=0)

    assert architecture_metadata(backbone)[MODEL_ARGS_KEY] == {}


def test_a_backbone_with_unrecordable_constructor_args_records_no_architecture() -> (
    None
):
    """An argument a ``weights_only`` reader refuses cannot be replayed.

    No architecture is recorded, so the load takes the source repository's path
    instead of building a different network.
    """
    backbone = SimpleNamespace(
        pretrained_cfg={"architecture": "resnet18"},
        pretrained_model_args={"norm_layer": object()},
    )

    assert architecture_metadata(backbone) == {}


@pytest.mark.slow
def test_the_recorded_architecture_reads_under_weights_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The metadata is primitives, so a ``weights_only`` reader loads it."""
    torch = pytest.importorskip("torch")
    path, _images, _expected = _export_unfrozen(tmp_path, _SMALL_BACKBONE, monkeypatch)

    metadata = torch.load(path, map_location="cpu", weights_only=True)["metadata"]

    assert metadata[ARCHITECTURE_KEY] == "resnet18"
    assert metadata[PRETRAINED_CFG_KEY]["architecture"] == "resnet18"
    assert metadata[PRETRAINED_CFG_KEY]["input_size"] == [3, 224, 224]
    assert architecture_from_metadata(metadata) is not None


@pytest.mark.slow
@pytest.mark.parametrize(
    ("model_name", "built_as"),
    [(_SMALL_BACKBONE, "resnet18"), ("timm/resnet18.a1_in1k", "resnet18.a1_in1k")],
)
def test_a_checkpoint_without_a_recorded_architecture_builds_from_the_builtin_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_name: str, built_as: str
) -> None:
    """A checkpoint written before the architecture was recorded loads as before."""
    timm = pytest.importorskip("timm")
    path, images, expected = _export_unfrozen(tmp_path, model_name, monkeypatch)
    _without_architecture(path)

    reader_calls = _CreateModelCalls(timm.create_model)
    monkeypatch.setattr(timm, "create_model", reader_calls)
    reloaded = ClassifierIdentityNetwork.from_checkpoint(path)

    assert reader_calls.calls == [(built_as, False)]
    np.testing.assert_allclose(reloaded.predict(images), expected, atol=1e-5)


@pytest.mark.slow
def test_an_unfrozen_checkpoint_of_a_hub_only_backbone_loads_without_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Hub id timm cannot name loads from the recorded architecture alone."""
    timm = pytest.importorskip("timm")
    torch = pytest.importorskip("torch")
    path, images, expected = _export_unfrozen(tmp_path, _SMALL_BACKBONE, monkeypatch)
    stored = torch.load(path, map_location="cpu", weights_only=False)
    stored["metadata"]["model_name"] = "BVRA/MegaDescriptor-L-384"
    torch.save(stored, path)

    real = timm.create_model
    seen: list[str] = []

    def no_hub(model_name: str, **kwargs: object) -> object:
        seen.append(model_name)
        if model_name.startswith("hf-hub:") or kwargs.get("pretrained"):
            raise OSError("the Hub is unreachable")
        return real(model_name, **kwargs)

    monkeypatch.setattr(timm, "create_model", no_hub)
    reloaded = ClassifierIdentityNetwork.from_checkpoint(path)

    assert seen == ["resnet18"]
    np.testing.assert_allclose(reloaded.predict(images), expected, atol=1e-5)


@pytest.mark.slow
def test_a_frozen_checkpoint_still_requests_the_pretrained_backbone(
    trained: ClassifierIdentityNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A frozen checkpoint omits the backbone, so its weights must be fetched."""
    timm = pytest.importorskip("timm")
    path = trained.export_checkpoint(tmp_path / "net.pth", class_labels=["a", "b"])

    reader_calls = _CreateModelCalls(timm.create_model)
    monkeypatch.setattr(timm, "create_model", reader_calls)
    _ = ClassifierIdentityNetwork.from_checkpoint(path)

    assert reader_calls.calls == [(_SMALL_BACKBONE, True)]


@pytest.mark.slow
def test_an_older_checkpoint_of_a_hub_only_architecture_keeps_the_hub_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without a recorded architecture a Hub id timm cannot name needs its Hub config."""
    timm = pytest.importorskip("timm")
    path, _images, _expected = _export_unfrozen(tmp_path, _SMALL_BACKBONE, monkeypatch)
    _without_architecture(path, model_name="BVRA/MegaDescriptor-L-384")

    seen: list[tuple[str, bool]] = []

    def hub_only(model_name: str, *, pretrained: bool, **_kwargs: object) -> object:
        seen.append((model_name, pretrained))
        raise RuntimeError("stop before the Hub")

    monkeypatch.setattr(timm, "create_model", hub_only)
    with pytest.raises(RuntimeError, match="stop before the Hub"):
        _ = ClassifierIdentityNetwork.from_checkpoint(path)

    assert seen == [("hf-hub:BVRA/MegaDescriptor-L-384", True)]


@pytest.mark.slow
def test_a_failed_download_names_the_cache_directory(
    trained: ClassifierIdentityNetwork,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cache on a mount that refuses locks raises a message that names it."""
    timm = pytest.importorskip("timm")
    from huggingface_hub import constants

    path = trained.export_checkpoint(tmp_path / "net.pth", class_labels=["a", "b"])

    def refused(_model_name: str, **_kwargs: object) -> object:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(timm, "create_model", refused)
    with pytest.raises(OSError, match="HF_HOME") as raised:
        _ = ClassifierIdentityNetwork.from_checkpoint(path)

    assert str(constants.HF_HUB_CACHE) in str(raised.value)


@pytest.mark.slow
def test_a_missing_local_directory_does_not_point_at_the_hub_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``local-dir:`` source never touches the Hugging Face cache."""
    timm = pytest.importorskip("timm")

    def missing(_model_name: str, **_kwargs: object) -> object:
        raise OSError(2, "No such file or directory")

    monkeypatch.setattr(timm, "create_model", missing)
    with pytest.raises(OSError, match="No such file") as raised:
        _ = create_timm_backbone("local-dir:/no/such/dir", load_weights=True)

    assert "HF_HOME" not in str(raised.value)
