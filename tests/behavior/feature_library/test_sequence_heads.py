"""The heads of ``sequence-classifier``, its parameters and the pieces of its training that need no torch.

The registry, the options of a head, the parameter model that selects them, the
batches the loop draws and the class weights are plain Python, and they run in the
default job. The networks and the fit are in ``test_sequence_classifier.py``.
"""

from __future__ import annotations

import sys
import textwrap
from importlib.metadata import EntryPoint
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import ValidationError

from mosaic.behavior.feature_library import sequence_heads
from mosaic.behavior.feature_library.sequence_classifier import SequenceClassifier
from mosaic.behavior.feature_library.sequence_heads import (
    HEADS,
    GruConfig,
    HeadConfig,
    HeadSpec,
    MlpConfig,
    TcnConfig,
    TransformerConfig,
    UnetConfig,
    assemble_network,
    get_head,
    head_names,
    head_source_digest,
    network_reach,
    register_head,
)
from mosaic.behavior.feature_library.sequence_training import (
    Sampler,
    StagedNetwork,
    class_weights,
    seed_torch,
    sub_seed,
)
from mosaic.core.pipeline.types import InputStream
from tests.helpers import (
    CountingEntryPoint,
    FailingEntryPoint,
    install_entry_points,
    run_with_distribution,
    write_templates_study,
)

if TYPE_CHECKING:
    from pathlib import Path

    from torch import Tensor, nn


class ToyConfig(HeadConfig):
    """The options of a head registered by a test."""

    width: int = 4


def _toy_build(config: ToyConfig, n_features: int, n_classes: int) -> nn.Module:
    raise NotImplementedError


def _other_build(config: ToyConfig, n_features: int, n_classes: int) -> nn.Module:
    raise LookupError


class ToyHeadSpec(HeadSpec[ToyConfig]):
    """A ``HeadSpec`` subclass, which an entry point may not name for an instance."""


def _toy() -> HeadSpec[ToyConfig]:
    return HeadSpec(
        name="toy", config=ToyConfig, build=_toy_build, description="A toy head."
    )


# --- The registry ---------------------------------------------------------------


def test_the_built_in_heads_are_registered_with_their_options() -> None:
    assert head_names() == ["gru", "mlp", "tcn", "transformer", "unet"]
    assert get_head("tcn").config is TcnConfig
    assert get_head("gru").config is GruConfig
    assert get_head("mlp").config is MlpConfig
    assert get_head("transformer").config is TransformerConfig
    assert get_head("unet").config is UnetConfig


def test_an_unknown_head_is_refused_with_the_registered_names() -> None:
    with pytest.raises(
        ValueError,
        match=r"'lstm'.*Registered or installed: gru, mlp, tcn, transformer, unet",
    ):
        get_head("lstm")


def test_a_head_registered_in_python_is_found_by_name(
    head_registry: None,
) -> None:
    spec = register_head(_toy())

    assert get_head("toy") is spec
    assert "toy" in head_names()


def test_a_second_head_of_one_name_is_refused(head_registry: None) -> None:
    _ = register_head(_toy())

    with pytest.raises(ValueError, match="a head named 'toy' is already registered"):
        register_head(_toy())


def test_a_head_builds_only_from_its_own_options() -> None:
    with pytest.raises(TypeError, match="head 'gru' takes GruConfig options"):
        get_head("gru").make(TcnConfig(), 3, 2)


def test_the_digest_of_a_head_follows_its_code(head_registry: None) -> None:
    first = register_head(_toy())
    changed = HeadSpec(
        name="toy-2", config=ToyConfig, build=_other_build, description="Changed."
    )

    assert first.source_digest() == _toy().source_digest()
    assert first.source_digest() != changed.source_digest()
    assert head_source_digest("toy") == first.source_digest()
    assert len(first.source_digest()) == 64


# --- Heads from an installed entry point -----------------------------------------

TOY = _toy()
NOT_A_HEAD = "a string"
MISNAMED = HeadSpec(
    name="other", config=ToyConfig, build=_toy_build, description="A toy head."
)


def _entry_point(
    name: str, attribute: str, kind: type[EntryPoint] = EntryPoint
) -> EntryPoint:
    return kind(
        name=name,
        value=f"{__name__}:{attribute}",
        group=sequence_heads.ENTRY_POINT_GROUP,
    )


def test_an_installed_head_is_loaded_registered_and_loaded_once(
    head_registry: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    CountingEntryPoint.loads = 0
    _ = install_entry_points(
        monkeypatch, _entry_point("toy", "TOY", CountingEntryPoint)
    )

    params = _params(head="toy")

    assert params.head_options() == ToyConfig()
    assert get_head("toy") is TOY
    assert HEADS["toy"] is TOY
    assert CountingEntryPoint.loads == 1
    assert get_head("toy") is TOY
    assert CountingEntryPoint.loads == 1


def test_a_registered_head_takes_precedence_over_an_entry_point_of_its_name(
    head_registry: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    registered = register_head(_toy())
    groups = install_entry_points(monkeypatch, _entry_point("toy", "MISNAMED"))

    assert get_head("toy") is registered
    assert groups == []


def test_the_names_of_installed_heads_are_listed_without_loading_them(
    head_registry: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    CountingEntryPoint.loads = 0
    _ = install_entry_points(
        monkeypatch, _entry_point("toy", "TOY", CountingEntryPoint)
    )

    assert head_names() == ["gru", "mlp", "tcn", "toy", "transformer", "unet"]
    with pytest.raises(
        ValueError,
        match=r"'lstm'.*Registered or installed: gru, mlp, tcn, toy, transformer, unet",
    ):
        get_head("lstm")
    assert CountingEntryPoint.loads == 0
    assert "toy" not in HEADS


@pytest.mark.parametrize(
    ("installed", "message"),
    [
        (
            [_entry_point("toy", "TOY", FailingEntryPoint)],
            r"entry point 'toy'.*distribution.*could not be loaded.*"
            r"ImportError: the module is broken",
        ),
        (
            [_entry_point("toy", "NOT_A_HEAD")],
            r"entry point 'toy'.*distribution.*is a str, not a HeadSpec",
        ),
        (
            [_entry_point("toy", "MISNAMED")],
            r"entry point 'toy'.*distribution.*names its head 'other'",
        ),
        (
            [_entry_point("toy", "TOY"), _entry_point("toy", "TOY")],
            r"2 entry points are named 'toy'.*distribution",
        ),
        (
            [_entry_point("toy", "ToyHeadSpec")],
            r"entry point 'toy'.*distribution.*is a type, not a HeadSpec",
        ),
    ],
    ids=[
        "load-raises",
        "not-a-spec",
        "mismatched-name",
        "two-of-one-name",
        "a-class-not-an-instance",
    ],
)
def test_a_bad_entry_point_is_refused_and_registers_nothing(
    head_registry: None,
    monkeypatch: pytest.MonkeyPatch,
    installed: list[EntryPoint],
    message: str,
) -> None:
    _ = install_entry_points(monkeypatch, *installed)

    with pytest.raises(ValueError, match=message):
        _ = _params(head="toy")
    assert "toy" not in HEADS


_HEAD_MODULE = """
from mosaic.behavior.feature_library.sequence_heads import HeadConfig, HeadSpec


class XConfig(HeadConfig):
    width: int = 4


def build(config, n_features, n_classes):
    raise NotImplementedError


SPEC = HeadSpec(name="x-head", config=XConfig, build=build, description="An x head.")
MISNAMED = HeadSpec(name="y", config=XConfig, build=build, description="Not x.")
"""


def test_a_fresh_interpreter_finds_a_head_that_a_distribution_installs(
    tmp_path: Path,
) -> None:
    script = """
        import sys

        import importlib

        importlib.import_module("mosaic.behavior")
        from mosaic.behavior.feature_library.sequence_classifier import (
            SequenceClassifier,
        )

        assert "x_heads" not in sys.modules, "an entry point loaded on import"
        params = SequenceClassifier.Params.from_overrides(
            {
                "templates": {"feature": "extract-labeled-templates"},
                "labels": {"kind": "behavior"},
                "default_class": 0,
                "head": "x-head",
                "head_config": {"width": 8},
            }
        )
        assert type(params.head_config).__name__ == "XConfig"
        assert params.head_config.width == 8
        assert "x_heads" in sys.modules
        assert "torch" not in sys.modules
        print("OK")
    """

    proc = run_with_distribution(
        tmp_path,
        "[mosaic.sequence_heads]\nx-head = x_heads:SPEC\n",
        {"x_heads": _HEAD_MODULE},
        [sys.executable, "-c", textwrap.dedent(script)],
    )

    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


def test_a_refusal_names_the_distribution_of_the_entry_point(tmp_path: Path) -> None:
    script = """
        from mosaic.behavior.feature_library.sequence_heads import get_head

        try:
            get_head("x-head")
        except ValueError as error:
            print(error)
    """

    proc = run_with_distribution(
        tmp_path,
        "[mosaic.sequence_heads]\nx-head = x_heads:MISNAMED\n",
        {"x_heads": _HEAD_MODULE},
        [sys.executable, "-c", textwrap.dedent(script)],
    )

    assert proc.returncode == 0, proc.stderr
    assert "entry point 'x-head' of distribution 'x'" in proc.stdout


@pytest.mark.parametrize(
    ("failure", "refusal"),
    [
        ("raise SystemExit(7)", "could not be loaded: SystemExit: exit code 7"),
        (
            'raise RuntimeError("the module is broken")',
            "could not be loaded: RuntimeError: the module is broken",
        ),
    ],
    ids=["exits", "raises"],
)
def test_an_entry_point_that_registers_its_head_then_fails_is_refused_on_every_lookup(
    tmp_path: Path, failure: str, refusal: str
) -> None:
    module = f"""
        from mosaic.behavior.feature_library.sequence_heads import (
            HeadConfig,
            HeadSpec,
            register_head,
        )

        class XConfig(HeadConfig):
            width: int = 4

        def build(config, n_features, n_classes):
            raise NotImplementedError

        SPEC = register_head(
            HeadSpec(name="x-head", config=XConfig, build=build, description="X.")
        )
        {failure}
    """
    script = f"""
        from mosaic.behavior.feature_library.sequence_heads import HEADS, get_head

        for _ in range(2):
            try:
                get_head("x-head")
            except ValueError as error:
                assert {refusal!r} in str(error), str(error)
            else:
                raise AssertionError("the failing entry point was accepted")
            assert "x-head" not in HEADS
    """

    proc = run_with_distribution(
        tmp_path,
        "[mosaic.sequence_heads]\nx-head = x_heads:SPEC\n",
        {"x_heads": module},
        [sys.executable, "-c", textwrap.dedent(script)],
    )

    assert proc.returncode == 0, proc.stderr


def test_an_installed_head_enters_the_run_identity_like_a_registered_one(
    head_registry: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    by_python = register_head(_toy())
    expected = _params(head="toy", head_revision=2).identity_dump()
    del HEADS[by_python.name]
    _ = install_entry_points(monkeypatch, _entry_point("toy", "TOY"))

    installed = _params(head="toy", head_revision=2).identity_dump()

    assert installed == expected
    assert installed["head"] == "toy"
    assert installed["head_revision"] == 2


# --- The options of a head ------------------------------------------------------


def test_the_defaults_of_the_built_in_heads_are_the_reference_networks() -> None:
    assert TcnConfig().model_dump() == {
        "stages": 1,
        "hidden": 128,
        "blocks": 6,
        "kernel_size": 3,
        "dropout": 0.3,
    }
    assert GruConfig().model_dump() == {
        "stages": 1,
        "hidden": 128,
        "layers": 2,
        "bidirectional": True,
        "dropout": 0.3,
    }
    assert TransformerConfig().model_dump() == {
        "stages": 1,
        "hidden": 128,
        "layers": 4,
        "attention_heads": 4,
        "window": 64,
        "kernel_size": 5,
        "dropout": 0.1,
    }
    assert UnetConfig().model_dump() == {
        "stages": 1,
        "hidden": 64,
        "depth": 4,
        "kernel_size": 5,
        "dropout": 0.3,
    }


def test_every_head_takes_stages_and_a_network_has_one_or_more() -> None:
    assert ToyConfig().stages == 1
    assert ToyConfig(stages=3).stages == 3
    with pytest.raises(ValidationError, match="stages"):
        MlpConfig(stages=0)


def test_an_option_a_head_does_not_have_is_refused() -> None:
    with pytest.raises(ValidationError, match="layers"):
        TcnConfig.model_validate({"layers": 3})


def test_an_even_kernel_is_refused() -> None:
    with pytest.raises(ValidationError, match="kernel_size 4 is even"):
        TcnConfig(kernel_size=4)
    with pytest.raises(ValidationError, match="kernel_size 4 is even"):
        TransformerConfig(kernel_size=4)
    with pytest.raises(ValidationError, match="kernel_size 4 is even"):
        UnetConfig(kernel_size=4)


def test_the_attention_heads_of_a_transformer_divide_its_width() -> None:
    assert TransformerConfig(hidden=12, attention_heads=3).attention_heads == 3
    with pytest.raises(
        ValidationError, match="attention_heads 5 do not divide hidden 128"
    ):
        TransformerConfig(attention_heads=5)


def test_the_options_of_a_head_are_frozen() -> None:
    config = TcnConfig()

    with pytest.raises(ValidationError):
        setattr(config, "hidden", 4)


# --- The reach of a network ---------------------------------------------------


@pytest.mark.parametrize(
    ("head", "config", "reach"),
    [
        ("tcn", TcnConfig(), 63),
        ("tcn", TcnConfig(blocks=2, stages=2), 3 + 63),
        ("mlp", MlpConfig(stages=3), 2 * 63),
        ("gru", GruConfig(stages=2), None),
        ("transformer", TransformerConfig(), 2 + 5 * 64 - 1),
        ("transformer", TransformerConfig(window=2, layers=2, kernel_size=1), 5),
        ("transformer", TransformerConfig(window=2, layers=2, stages=2), 2 + 5 + 63),
        ("unet", UnetConfig(), 9 * 15),
        ("unet", UnetConfig(depth=2, kernel_size=3, stages=2), 5 * 3 + 63),
    ],
)
def test_each_refinement_stage_adds_the_reach_of_a_default_tcn(
    head: str, config: HeadConfig, reach: int | None
) -> None:
    assert network_reach(head, config) == reach


def test_a_classifier_reaches_as_far_as_its_network(head_registry: None) -> None:
    params = _params(head="tcn", head_config={"blocks": 2, "stages": 3})
    _ = register_head(_toy())

    assert SequenceClassifier.temporal_reach(params) == 3 + 2 * 63
    assert SequenceClassifier.temporal_reach(_params(head="toy")) is None


# --- The parameters -------------------------------------------------------------

FIT = {
    "templates": {"feature": "extract-labeled-templates"},
    "labels": {"kind": "behavior"},
    "default_class": 0,
}


def _params(**overrides: object) -> SequenceClassifier.Params:
    return SequenceClassifier.Params.from_overrides({**FIT, **overrides})


def test_the_head_defaults_to_the_gru_with_its_own_defaults() -> None:
    params = _params()

    assert params.head == "gru"
    assert params.head_options() == GruConfig()
    assert params.head_config == GruConfig()


def test_a_mapping_of_options_is_read_as_the_options_of_the_chosen_head() -> None:
    params = _params(head="tcn", head_config={"blocks": 4})

    assert params.head_options() == TcnConfig(blocks=4)


def test_omitted_options_and_spelled_out_defaults_are_one_identity() -> None:
    omitted = _params(head="tcn")
    spelled = _params(head="tcn", head_config=TcnConfig().model_dump())

    assert omitted.identity_dump() == spelled.identity_dump()
    assert omitted.identity_dump()["head_config"] == {
        "hidden": 128,
        "blocks": 6,
        "kernel_size": 3,
        "dropout": 0.3,
    }


def test_one_stage_and_no_label_smoothing_are_the_identity_without_them() -> None:
    omitted = _params(head="tcn")
    spelled = _params(head="tcn", head_config={"stages": 1}, label_smoothing=0.0)

    assert spelled.identity_dump() == omitted.identity_dump()
    assert "label_smoothing" not in omitted.identity_dump()


def test_no_tie_mapping_is_the_identity_without_one_and_a_mapping_changes_it() -> None:
    omitted = _params(cv_folds=3)

    assert _params(cv_folds=3, cv_group_by=None).identity_dump() == (
        omitted.identity_dump()
    )
    assert "cv_group_by" not in omitted.identity_dump()
    spelled = _params(cv_folds=3, cv_group_by={"s0": "a", "g:s1": ["b", "a"]})
    respelled = _params(cv_folds=3, cv_group_by={"g:s1": ["a", "b"], ":s0": ["a"]})
    assert spelled.identity_dump() == respelled.identity_dump()
    assert spelled.identity_dump() != omitted.identity_dump()


@pytest.mark.parametrize(
    "extra, message",
    [
        ({}, "cv_group_by ties entries into the folds of cv_folds"),
        ({"cv_folds": 3, "cv_unit": "block"}, "cv_group_by ties whole entries"),
    ],
)
def test_a_tie_mapping_without_folds_or_by_block_is_refused(
    extra: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = _params(cv_group_by={"s0": "a"}, **extra)


def test_a_label_smoothing_of_one_is_refused() -> None:
    with pytest.raises(ValidationError, match="label_smoothing"):
        _ = _params(label_smoothing=1.0)


def test_an_option_of_another_head_is_refused_and_so_are_options_of_a_wrong_head() -> (
    None
):
    with pytest.raises(ValueError, match="layers"):
        _params(head="tcn", head_config={"layers": 2})
    with pytest.raises(ValueError, match="head_config holds TcnConfig options"):
        _params(head="gru", head_config=TcnConfig())


def test_an_unregistered_head_is_refused_with_the_registered_names() -> None:
    with pytest.raises(
        ValueError, match="Registered or installed: gru, mlp, tcn, transformer, unet"
    ):
        _params(head="lstm")


def test_the_dump_of_a_run_reads_back_to_the_same_params() -> None:
    params = _params(head="mlp", head_config={"layers": 3}, cv_folds=3, cv_seed=2)

    again = SequenceClassifier.Params.model_validate(params.model_dump())

    assert again.identity_dump() == params.identity_dump()


@pytest.mark.parametrize(
    "change",
    [
        {"head": "tcn"},
        {"head_config": {"hidden": 64}},
        {"head_revision": 1},
        {"device": "cpu"},
        {"steps": 50},
        {"class_weight": "balanced"},
        {"random_state": 7},
        {"columns": ["a", "b"]},
        {"label_smoothing": 0.1},
        {"head_config": {"stages": 2}},
        {"head": "transformer"},
        {"head": "unet"},
    ],
)
def test_a_setting_that_changes_the_model_changes_the_run_identity(
    change: dict[str, object],
) -> None:
    assert _params(**change).identity_dump() != _params().identity_dump()


@pytest.mark.parametrize(
    "change",
    [
        {"apply_device": "auto"},
        {"apply_device": "cpu"},
        {"apply_device": "cuda"},
        {"n_threads": 4},
    ],
)
def test_a_throughput_setting_is_not_part_of_the_run_identity(
    change: dict[str, object],
) -> None:
    assert _params(**change).identity_dump() == _params().identity_dump()


def test_the_apply_device_defaults_to_the_training_device() -> None:
    assert _params().apply_device == "auto"


def test_the_apply_device_is_one_of_auto_cpu_and_cuda() -> None:
    with pytest.raises(ValidationError):
        _ = _params(apply_device="gpu")


def test_a_schedule_needs_a_step_to_climb_over() -> None:
    with pytest.raises(
        ValueError, match="leaves no step for the schedule to climb over"
    ):
        _params(steps=10, pct_start=0.1)
    _ = _params(steps=11, pct_start=0.1)


def test_a_fit_reads_labels_and_a_model_reads_none() -> None:
    with pytest.raises(ValueError, match="labels is required with templates"):
        SequenceClassifier.Params.from_overrides(
            {"templates": FIT["templates"], "default_class": 0}
        )
    with pytest.raises(ValueError, match="labels is read when fitting"):
        SequenceClassifier.Params.from_overrides(
            {
                "model": {"feature": "sequence-classifier"},
                "labels": FIT["labels"],
                "default_class": 0,
            }
        )


def test_folds_need_templates_and_a_seed_needs_folds() -> None:
    with pytest.raises(ValueError, match="cv_seed.*cv_folds"):
        _params(cv_seed=1)
    with pytest.raises(ValueError, match="cv_folds.*templates.*model"):
        SequenceClassifier.Params.from_overrides(
            {
                "model": {"feature": "sequence-classifier"},
                "default_class": 0,
                "cv_folds": 3,
            }
        )


def test_no_run_hashes_the_scope_only_a_fit_fits_and_none_is_parallel() -> None:
    inputs = SequenceClassifier.Inputs.model_validate([{"feature": "speed-angvel"}])
    fit = SequenceClassifier(inputs, dict(FIT))
    applied = SequenceClassifier(
        inputs,
        {"model": {"feature": "sequence-classifier"}, "default_class": 0},
    )

    assert SequenceClassifier.fit_set_pinned_by == "templates"
    assert fit.scope_dependent is False
    assert applied.scope_dependent is False
    assert fit.fits is True
    assert applied.fits is False
    assert SequenceClassifier.parallelizable is False


def test_a_model_that_did_not_resolve_is_not_replaced_by_a_fit(tmp_path: Path) -> None:
    inputs = SequenceClassifier.Inputs.model_validate([{"feature": "speed-angvel"}])
    feature = SequenceClassifier(
        inputs,
        {"model": {"feature": "sequence-classifier"}, "default_class": 0},
    )

    assert feature.load_state(tmp_path, {}, {}) is False
    with pytest.raises(RuntimeError, match="did not resolve to a stored model"):
        feature.fit(InputStream(lambda: iter(()), n_entries=0))


# --- A warm start ---------------------------------------------------------------

SOURCE = {"feature": "sequence-classifier__from__speed-angvel", "run_id": "0.2-aaaa"}


def test_no_warm_start_is_the_identity_without_one() -> None:
    omitted = _params()

    assert _params(init_from=None).identity_dump() == omitted.identity_dump()
    assert "init_from" not in omitted.identity_dump()


def test_a_warm_start_names_its_source_in_the_identity() -> None:
    warm = _params(init_from=SOURCE)
    spelled = _params(
        init_from={**SOURCE, "pattern": "sequence_classifier_model.joblib"}
    )
    other = _params(init_from={**SOURCE, "run_id": "0.2-bbbb"})

    dumped = warm.identity_dump()["init_from"]
    assert isinstance(dumped, dict)
    assert dumped["run_id"] == "0.2-aaaa"
    assert spelled.identity_dump() == warm.identity_dump()
    assert other.identity_dump() != warm.identity_dump()
    assert warm.identity_dump() != _params().identity_dump()


def test_a_warm_start_beside_a_model_is_refused() -> None:
    with pytest.raises(ValueError, match="init_from.*model"):
        SequenceClassifier.Params.from_overrides(
            {
                "model": {"feature": "sequence-classifier"},
                "init_from": SOURCE,
                "default_class": 0,
            }
        )


def test_a_warm_start_that_did_not_resolve_is_refused_before_a_fit(
    tmp_path: Path,
) -> None:
    inputs = SequenceClassifier.Inputs.model_validate([{"feature": "speed-angvel"}])
    feature = SequenceClassifier(inputs, {**FIT, "init_from": SOURCE})
    study = write_templates_study(tmp_path, {}, train=[("g", "a")])

    with pytest.raises(FileNotFoundError, match=r"init_from .*0\.2-aaaa"):
        _ = feature.load_state(tmp_path / "run", {"templates": study.templates}, {})


# --- The batches ----------------------------------------------------------------


def _reference_batch(
    rng: np.random.Generator,
    bounds: list[tuple[int, int]],
    probabilities: npt.NDArray[np.float64],
    crop: int,
    batch: int,
) -> tuple[list[int], int]:
    """The draws of ``train_model`` in the agent's script, in its order."""
    starts: list[int] = []
    lengths: list[int] = []
    chosen: npt.NDArray[np.int64] = rng.choice(len(bounds), batch, p=probabilities)
    for i in chosen:
        a, b = bounds[int(i)]
        length = min(crop, b - a)
        start = a + int(rng.integers(0, b - a - length + 1))
        starts.append(start)
        lengths.append(length)
    return starts, min(lengths)


def test_a_batch_is_drawn_in_the_order_of_the_agents_script() -> None:
    run_lengths = np.array([300, 90, 1500, 64, 700], dtype=np.intp)
    ends = np.cumsum(run_lengths)
    bounds = [(int(e - n), int(e)) for e, n in zip(ends, run_lengths)]
    sampler = Sampler.of(run_lengths, crop_length=256, batch_size=16)
    probabilities = sampler.probabilities()
    ours, reference = np.random.default_rng(5), np.random.default_rng(5)

    for _ in range(40):
        starts, length = sampler.draw(ours, probabilities)
        expected_starts, expected_length = _reference_batch(
            reference, bounds, probabilities, 256, 16
        )
        assert starts.tolist() == expected_starts
        assert length == expected_length


def test_a_crop_stays_inside_its_run_and_a_batch_shares_its_shortest_crop() -> None:
    run_lengths = np.array([100, 40, 400], dtype=np.intp)
    sampler = Sampler.of(run_lengths, crop_length=64, batch_size=8)
    rng = np.random.default_rng(0)

    for _ in range(100):
        starts, length = sampler.draw(rng, sampler.probabilities())
        assert 1 <= length <= 64
        for start in starts.tolist():
            inside = [
                (int(o), int(o + n))
                for o, n in zip(sampler.offsets, sampler.lengths)
                if o <= start < o + n
            ]
            assert len(inside) == 1
            assert start + length <= inside[0][1]


def test_runs_are_drawn_in_proportion_to_their_length() -> None:
    sampler = Sampler.of(np.array([100, 300], dtype=np.intp), 10, 1)

    np.testing.assert_allclose(sampler.probabilities(), [0.25, 0.75])


# --- Weights and seeds ----------------------------------------------------------


def test_the_class_weights_are_the_agents_scaled_to_a_mean_of_one() -> None:
    counts = np.array([14039, 146615, 28615, 318469], dtype=np.intp)
    balanced = counts.sum() / (4 * counts)

    np.testing.assert_allclose(
        class_weights(counts, "balanced"), balanced / balanced.mean()
    )
    np.testing.assert_allclose(
        class_weights(counts, "sqrt"), np.sqrt(balanced) / np.sqrt(balanced).mean()
    )
    # The agent's printed weights, from its notes.
    np.testing.assert_allclose(
        class_weights(counts, "sqrt"), [1.802, 0.558, 1.262, 0.378], atol=1e-3
    )
    np.testing.assert_allclose(class_weights(counts, "none"), np.ones(4))


def test_a_class_without_a_frame_has_no_weight_and_leaves_the_mean_of_the_rest() -> (
    None
):
    counts = np.array([10, 0, 30], dtype=np.intp)

    for how in ("balanced", "sqrt", "none"):
        weights = class_weights(counts, how)
        assert weights[1] == 0.0
        assert weights[[0, 2]].mean() == pytest.approx(1.0)


def test_a_seed_for_each_model_is_stable_and_never_shared() -> None:
    seeds = {sub_seed(seed, "fold", index) for seed in (1, 2, 3) for index in range(5)}

    assert len(seeds) == 15
    assert sub_seed(7, "fold", 2) == sub_seed(7, "fold", 2)
    assert sub_seed(7, "fold", 2) != sub_seed(7, "full", 2)
    assert 0 <= sub_seed(7, "fold", 2) < 2**32


# --- Networks with a category embedding and a sigmoid activation ------------------

N_FEATURES = 5
N_OUTPUTS = 3
EMBEDDING = 4


def _network(
    head: str = "mlp",
    config: HeadConfig | None = None,
    *,
    activation: Literal["softmax", "sigmoid"] = "softmax",
    n_categories: int = 0,
    category_embedding: int = 0,
) -> nn.Module:
    _ = pytest.importorskip("torch")
    seed_torch(3, device="cpu")
    network: nn.Module = assemble_network(
        head,
        config or get_head(head).config(),
        input_dropout=0.0,
        n_features=N_FEATURES,
        n_classes=N_OUTPUTS,
        activation=activation,
        n_categories=n_categories,
        category_embedding=category_embedding,
    )
    return network.eval()


def test_each_items_embedding_joins_every_frame_of_it() -> None:
    torch = pytest.importorskip("torch")
    network = _network(n_categories=3, category_embedding=EMBEDDING)
    frame = torch.randn(1, 6, N_FEATURES)
    frames = frame.expand(2, -1, -1).contiguous()

    with torch.no_grad():
        out = network(frames, torch.tensor([0, 1]))

    assert out.shape == (2, 6, N_OUTPUTS)
    # An mlp reads each frame alone: equal frames differ at every frame by category.
    assert (out[0] - out[1]).abs().amax(dim=-1).min() > 0
    with torch.no_grad():
        same = network(frames, torch.tensor([2, 2]))
    torch.testing.assert_close(same[0], same[1])


def test_a_network_without_categories_gives_equal_items_equal_logits() -> None:
    torch = pytest.importorskip("torch")
    network = _network()
    frames = torch.randn(1, 6, N_FEATURES).expand(2, -1, -1).contiguous()

    with torch.no_grad():
        out = network(frames)

    torch.testing.assert_close(out[0], out[1])


def _staged(network: nn.Module) -> StagedNetwork:
    assert isinstance(network, StagedNetwork)
    return network


def test_the_head_of_a_network_with_categories_reads_the_embedding_columns() -> None:
    torch = pytest.importorskip("torch")
    network = _network(n_categories=2, category_embedding=EMBEDDING)

    layer = next(
        m
        for m in network.get_submodule("head").modules()
        if isinstance(m, torch.nn.Linear)
    )

    assert layer.in_features == N_FEATURES + EMBEDDING


def test_the_refinements_of_a_sigmoid_network_read_sigmoids() -> None:
    torch = pytest.importorskip("torch")
    config = TcnConfig(hidden=8, blocks=2, stages=2)
    sigmoid = _network("tcn", config, activation="sigmoid")
    softmax = _network("tcn", config)
    frames = torch.randn(2, 20, N_FEATURES)

    with torch.no_grad():
        first, second = _staged(sigmoid).stage_logits(frames)
        expected: Tensor = sigmoid.get_submodule("refinements.0")(torch.sigmoid(first))
        _, softmax_second = _staged(softmax).stage_logits(frames)

    torch.testing.assert_close(second, expected)
    assert not torch.allclose(second, softmax_second)


def test_the_refinements_of_a_softmax_network_read_softmaxes() -> None:
    torch = pytest.importorskip("torch")
    network = _network("tcn", TcnConfig(hidden=8, blocks=2, stages=2))
    frames = torch.randn(2, 20, N_FEATURES)

    with torch.no_grad():
        first, second = _staged(network).stage_logits(frames)
        expected: Tensor = network.get_submodule("refinements.0")(
            torch.softmax(first, dim=-1)
        )

    torch.testing.assert_close(second, expected)


@pytest.mark.parametrize("name", ["tcn", "gru", "mlp", "transformer", "unet"])
@pytest.mark.parametrize("stages", [1, 2])
def test_without_categories_the_state_dict_keys_are_those_of_the_head_and_stages(
    name: str, stages: int
) -> None:
    _ = pytest.importorskip("torch")
    config = get_head(name).config(stages=stages)
    network = _network(name, config)
    own = _network(name, get_head(name).config())
    refinement = _network("tcn")
    expected = [f"head.{key}" for key in own.get_submodule("head").state_dict()]
    if stages == 2:
        expected += [
            f"refinements.0.{key}"
            for key in refinement.get_submodule("head").state_dict()
        ]

    assert list(network.state_dict()) == expected


def test_a_seeded_build_with_categories_gives_the_head_of_a_direct_build() -> None:
    torch = pytest.importorskip("torch")
    with_categories = _network(n_categories=3, category_embedding=EMBEDDING)
    seed_torch(3, device="cpu")
    direct = get_head("mlp").make(
        get_head("mlp").config(), N_FEATURES + EMBEDDING, N_OUTPUTS
    )
    built = with_categories.get_submodule("head").state_dict()

    for name, value in direct.state_dict().items():
        torch.testing.assert_close(built[name], value)


@pytest.mark.parametrize("name", ["tcn", "gru", "mlp", "transformer", "unet"])
def test_an_embedding_width_without_categories_leaves_the_network_as_it_is(
    name: str,
) -> None:
    torch = pytest.importorskip("torch")
    config = get_head(name).config()
    plain = _network(name, config)
    widened = _network(name, config, n_categories=0, category_embedding=8)
    frames = torch.randn(2, 40, N_FEATURES)

    assert list(widened.state_dict()) == list(plain.state_dict())
    with torch.no_grad():
        out: Tensor = widened(frames)
        expected: Tensor = plain(frames)
    torch.testing.assert_close(out, expected)


def test_the_embedding_is_the_last_parameter_of_a_network_with_categories() -> None:
    network = _network(
        "tcn",
        TcnConfig(hidden=8, blocks=2, stages=2),
        n_categories=2,
        category_embedding=EMBEDDING,
    )

    assert list(network.state_dict())[-1] == "category_embedding.weight"


def test_a_network_that_takes_categories_refuses_a_call_without_one() -> None:
    torch = pytest.importorskip("torch")
    network = _network(n_categories=2, category_embedding=EMBEDDING)

    with pytest.raises(ValueError, match="n_categories is 2.*pass a category"):
        _ = network(torch.zeros(1, 4, N_FEATURES))


def test_a_network_without_categories_refuses_a_category() -> None:
    torch = pytest.importorskip("torch")
    network = _network()

    with pytest.raises(ValueError, match="n_categories is 0.*pass no category"):
        _ = network(torch.zeros(1, 4, N_FEATURES), torch.tensor([0]))


def test_categories_need_an_embedding_of_at_least_one_column() -> None:
    _ = pytest.importorskip("torch")

    with pytest.raises(ValueError, match="category_embedding is 0.*n_categories is 2"):
        _ = _network(n_categories=2, category_embedding=0)
