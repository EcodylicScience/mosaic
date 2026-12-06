"""A ``sleap`` run of an export, with ``runtime="onnx"`` or ``runtime="tensorrt"``.

The export is the model, so what the run may differ from it in is refused before a
run root or a tracks variant exists: the kind of the references against the
runtime, the settings that the graph bakes in, the frame size it was traced at,
an environment without ONNX Runtime, and, for an engine, one without TensorRT, a
CUDA device or fast fp16. ``sleap-nn``, the probe and the engine build are faked.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
from pydantic import ValidationError

import mosaic.tracking.sleap.dataset_runs as dataset_runs
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.markers import (
    INFLIGHT_MARKER_NAME,
    InflightMarker,
    read_inflight,
)
from mosaic.core.pipeline.models import model_run_root
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.preprocess import PreprocessParams
from mosaic.core.pipeline.tracks_identity import (
    read_variant_sidecar,
    tracks_variant_root,
)
from mosaic.core.pipeline.tracks_index import read_tracks_index
from mosaic.tracking import register_ops
from mosaic.tracking.common.scope import TrackerWorkItem
from mosaic.tracking.model_refs import resolve_model_set
from mosaic.tracking.sleap.engines import ENGINE_CACHE_VARIABLE, engine_key
from mosaic.tracking.sleap.exports import (
    EXPORT_DIRECTORY,
    SleapExportSidecar,
    require_export_frame_size,
)
from mosaic.tracking.sleap.params import SleapParams
from mosaic.tracking.sleap.run import SleapError, SleapNotFoundError

from tests.helpers import (
    FakeSleap,
    add_media_variant,
    finish_media_variant,
    MediaClip,
    ModelSizes,
    install_fake_sleap,
    make_dataset,
    record_variant_recipe,
    register_sleap_model,
    stub_media_dataset,
    write_media_index,
    write_sleap_export,
    write_sleap_model,
)

register_ops()

_BOTTOMUP = "train-sleap.0.3-cccccccccc"
_EMBEDDING = "train-sleap.0.3-dddddddddd"
_GRAYSCALE = PreprocessParams.model_validate({"steps": [{"step": "grayscale"}]})


def _dataset(tmp_path: Path, *, frames: int = 100) -> Dataset:
    """A dataset of one 640x480 entry, holding a bottom-up and an embedding model."""
    ds = make_dataset(tmp_path / "ds")
    write_media_index(ds, [MediaClip(sequence="vid1", frame_count=frames)])
    _ = register_sleap_model(ds, _BOTTOMUP, b"bottomup", head="bottomup")
    _ = register_sleap_model(ds, _EMBEDDING, b"embedding", head="embedding")
    return ds


def _export(ds: Dataset, **values: object) -> str:
    """Run ``export-sleap`` over the bottom-up model at 640x480, return its run id."""
    return run_op(
        ds,
        "export-sleap",
        {"model": [_BOTTOMUP], "input_height": 480, "input_width": 640, **values},
    )


def _export_directory(ds: Dataset, run_id: str) -> Path:
    return model_run_root(ds, "export-sleap", run_id) / EXPORT_DIRECTORY


def _onnx(models: list[str], **fields: object) -> SleapParams:
    return SleapParams.model_validate(
        {"model_paths": models, "runtime": "onnx", **fields}
    )


def _nothing_recorded(ds: Dataset, fake: FakeSleap) -> None:
    """Nothing ran, and no variant, run root or index row exists."""
    assert fake.tracked == []
    assert not dataset_runs.sleap_index_path(ds).exists()
    assert list(ds.get_root("tracks").rglob("params.json")) == []
    assert list(ds.base_dir.rglob("run_params.json")) == []


def _observed(ds: Dataset) -> Mapping[str, str]:
    variant = str(read_tracks_index(ds).iloc[0]["run_id"])
    sidecar = read_variant_sidecar(
        tracks_variant_root(ds.get_root("tracks"), variant) / "params.json"
    )
    assert sidecar is not None
    return sidecar.observed


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeSleap:
    return install_fake_sleap(monkeypatch)


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An engine cache under the test's directory, away from the user's own."""
    root = tmp_path / "engines"
    monkeypatch.setenv(ENGINE_CACHE_VARIABLE, str(root))
    return root


def _tensorrt(models: list[str], **fields: object) -> SleapParams:
    return SleapParams.model_validate(
        {"model_paths": models, "runtime": "tensorrt", **fields}
    )


# --- a run of an export -------------------------------------------------------


def test_a_run_of_a_registered_export_publishes_and_sends_runtime_onnx(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds)
    directory = _export_directory(ds, export)

    _ = dataset_runs.run_sleap(ds, _onnx([export]))

    (settings,) = fake.track_settings
    assert settings["runtime"] == "onnx"
    assert settings["model_paths"] == [directory]
    assert len(read_tracks_index(ds)) == 1
    assert fake.probed_for_export[-1] is True


def test_a_run_of_a_bare_copy_of_an_export_publishes(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    copy = tmp_path / "copy"
    _ = shutil.copytree(_export_directory(ds, _export(ds)), copy)

    _ = dataset_runs.run_sleap(ds, _onnx([str(copy)]))

    (settings,) = fake.track_settings
    assert settings["model_paths"] == [copy]
    assert len(read_tracks_index(ds)) == 1


def test_the_variant_records_the_digest_of_the_graph(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds)
    directory = _export_directory(ds, export)

    _ = dataset_runs.run_sleap(ds, _onnx([export]))

    graph = resolve_model_set(ds, [str(directory)], "export-sleap").artifacts[0]
    assert _observed(ds)["export_onnx_digest"] == graph.digest
    assert _observed(ds)["sleap_nn_version"] == fake.version


def test_a_checkpoint_run_sends_runtime_checkpoint_and_records_no_graph_digest(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)

    _ = dataset_runs.run_sleap(ds, SleapParams(model_paths=[_BOTTOMUP]))

    (settings,) = fake.track_settings
    assert settings["runtime"] == "checkpoint"
    assert "export_onnx_digest" not in _observed(ds)
    assert fake.probed_for_export[-1] is False


def test_the_op_and_run_sleap_name_one_run_of_an_export(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds)

    planned = run_op(ds, "sleap", {"model_paths": [export], "runtime": "onnx"})

    assert dataset_runs.run_sleap(ds, _onnx([export])) == planned
    assert len(fake.track_settings) == 1


def test_the_runtime_and_the_precision_enter_the_run_id() -> None:
    def run_id(**fields: object) -> str:
        params = SleapParams.model_validate({"model_paths": ["m"], **fields})
        settings = dataset_runs.sleap_settings(params, model_id="0123456789abcdef")
        return dataset_runs.sleap_run_id(settings)

    assert run_id(runtime="onnx") != run_id()
    assert run_id(runtime="onnx") == run_id(runtime="onnx", precision="fp32")


# --- a reference of the wrong kind --------------------------------------------


def test_a_training_run_id_is_refused_under_onnx(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)

    with pytest.raises(ValueError, match=r"run of train-sleap.*runtime='checkpoint'"):
        _ = dataset_runs.run_sleap(ds, _onnx([_BOTTOMUP]))

    _nothing_recorded(ds, fake)


def test_an_export_run_id_is_refused_under_checkpoint(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds)

    with pytest.raises(ValueError, match=r"run of export-sleap.*runtime='onnx'"):
        _ = dataset_runs.run_sleap(ds, SleapParams(model_paths=[export]))

    _nothing_recorded(ds, fake)


def test_references_of_both_kinds_are_refused(tmp_path: Path, fake: FakeSleap) -> None:
    ds = _dataset(tmp_path)
    params = SleapParams(model_paths=[_export(ds), _BOTTOMUP])

    with pytest.raises(ValueError, match=r"both export-sleap and train-sleap"):
        _ = dataset_runs.run_sleap(ds, params)

    _nothing_recorded(ds, fake)


def test_two_references_are_refused_under_onnx(tmp_path: Path, fake: FakeSleap) -> None:
    ds = _dataset(tmp_path)

    with pytest.raises(ValueError, match=r"takes one export-sleap export"):
        _ = dataset_runs.run_sleap(ds, _onnx([_export(ds), _BOTTOMUP]))

    _nothing_recorded(ds, fake)


def test_a_checkpoint_directory_is_refused_under_onnx(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    directory = write_sleap_model(tmp_path / "checkpoint", head="bottomup")

    with pytest.raises(
        ValueError, match=r"holds train-sleap files.*runtime='checkpoint'"
    ):
        _ = dataset_runs.run_sleap(ds, _onnx([str(directory)]))

    _nothing_recorded(ds, fake)


def test_an_export_directory_is_refused_under_checkpoint(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    copy = tmp_path / "copy"
    _ = shutil.copytree(_export_directory(ds, _export(ds)), copy)

    with pytest.raises(ValueError, match=r"holds export-sleap files.*runtime='onnx'"):
        _ = dataset_runs.run_sleap(ds, SleapParams(model_paths=[str(copy)]))

    _nothing_recorded(ds, fake)


def test_the_planner_refuses_a_reference_of_the_wrong_kind_too(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)

    with pytest.raises(ValueError, match=r"run of train-sleap.*runtime='checkpoint'"):
        _ = run_op(ds, "sleap", {"model_paths": [_BOTTOMUP], "runtime": "onnx"})

    _nothing_recorded(ds, fake)


def test_a_directory_without_the_sidecar_is_refused_naming_export_sleap(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    bare = write_sleap_export(tmp_path / "bare", model_type="bottomup")

    with pytest.raises(FileNotFoundError, match=r"mosaic_export\.json.*export-sleap"):
        _ = dataset_runs.run_sleap(ds, _onnx([str(bare)]))

    _nothing_recorded(ds, fake)


# --- what the graph bakes in --------------------------------------------------


def test_a_peak_threshold_other_than_the_exports_is_refused(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds, peak_threshold=0.4)

    with pytest.raises(ValueError, match=r"peak_threshold=0\.2.*export's 0\.4"):
        _ = dataset_runs.run_sleap(ds, _onnx([export]))

    _nothing_recorded(ds, fake)


def test_the_export_peak_threshold_is_accepted(tmp_path: Path, fake: FakeSleap) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds, peak_threshold=0.4)

    _ = dataset_runs.run_sleap(ds, _onnx([export], peak_threshold=0.4))

    assert len(fake.track_settings) == 1


def test_max_instances_above_the_exports_is_refused(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds, max_instances=3)

    with pytest.raises(ValueError, match=r"max_instances=4.*export's 3"):
        _ = dataset_runs.run_sleap(ds, _onnx([export], max_instances=4))

    _nothing_recorded(ds, fake)


@pytest.mark.parametrize("cap", [None, 2, 3])
def test_max_instances_up_to_the_exports_is_accepted(
    tmp_path: Path, fake: FakeSleap, cap: int | None
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds, max_instances=3)

    _ = dataset_runs.run_sleap(ds, _onnx([export], max_instances=cap))

    assert len(fake.track_settings) == 1


def test_input_scale_with_onnx_is_refused_naming_the_export_field() -> None:
    with pytest.raises(ValidationError) as caught:
        _ = _onnx(["export"], input_scale=0.5)

    message = str(caught.value)
    assert "input_scale=0.5" in message
    assert "runtime='onnx'" in message
    assert "export-sleap's input_scale" in message


# --- the frame size -----------------------------------------------------------


def test_media_of_another_size_than_the_exports_is_refused_naming_the_entries(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds, input_height=240, input_width=320)

    with pytest.raises(ValueError) as caught:
        _ = dataset_runs.run_sleap(ds, _onnx([export]))

    message = str(caught.value)
    assert "320x240" in message
    assert "vid1 (640x480)" in message
    _nothing_recorded(ds, fake)


def test_a_media_variant_of_another_size_than_the_exports_is_refused(
    tmp_path: Path, fake: FakeSleap
) -> None:
    """The entry media is 640x480 as the export is, and the variant is 64x48."""
    ds = _dataset(tmp_path, frames=12)
    export = _export(ds)
    variant = record_variant_recipe(ds, _GRAYSCALE)
    _ = add_media_variant(ds, variant, "vid1")
    finish_media_variant(ds, variant)

    with pytest.raises(ValueError) as caught:
        _ = dataset_runs.run_sleap(ds, _onnx([export], media=variant))

    message = str(caught.value)
    assert "640x480" in message
    assert "vid1 (64x48)" in message
    _nothing_recorded(ds, fake)


def test_the_size_of_the_media_variant_is_the_size_that_is_checked(
    tmp_path: Path, fake: FakeSleap
) -> None:
    """The entry media is 640x480, and an export at the variant's 64x48 runs."""
    ds = _dataset(tmp_path, frames=12)
    export = _export(ds, input_height=48, input_width=64)
    variant = record_variant_recipe(ds, _GRAYSCALE)
    _ = add_media_variant(ds, variant, "vid1")
    finish_media_variant(ds, variant)

    _ = dataset_runs.run_sleap(ds, _onnx([export], media=variant))

    assert len(fake.track_settings) == 1


def test_every_entry_of_the_wrong_size_is_named(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = stub_media_dataset(tmp_path / "ds", ["vid1", "vid2"])
    _ = register_sleap_model(ds, _BOTTOMUP, b"bottomup", head="bottomup")
    export = _export(ds, input_height=240, input_width=320)

    with pytest.raises(ValueError) as caught:
        _ = dataset_runs.run_sleap(ds, _onnx([export]))

    assert "vid1 (640x480), vid2 (640x480)" in str(caught.value)


# --- the stride of the input --------------------------------------------------


def _sidecar(*, version: str = "0.3.5") -> SleapExportSidecar:
    """The sidecar of a 640x480 export traced with the trained scale."""
    return SleapExportSidecar(
        input_height=480,
        input_width=640,
        input_scale=None,
        peak_threshold=0.2,
        max_instances=20,
        run_id="export-sleap.0.1-aaaaaaaaaa",
        sleap_nn_version=version,
    )


def _made_elsewhere(
    tmp_path: Path,
    sizes: ModelSizes,
    *,
    version: str = "0.3.5",
    model_type: str = "bottomup",
) -> str:
    """Write an export of one model of *sizes*, as another machine's sleap-nn would."""
    directory = write_sleap_export(
        tmp_path / "elsewhere",
        model_type=model_type,
        sidecar=_sidecar(version=version),
        trained={"": sizes},
    )
    return str(directory)


def test_a_height_that_the_stride_does_not_divide_is_refused_before_a_variant(
    tmp_path: Path, fake: FakeSleap
) -> None:
    """The scaled height is 240, and 32 does not divide it. The width, 320, is fine."""
    ds = _dataset(tmp_path)
    export = _made_elsewhere(tmp_path, ModelSizes(max_stride=32, scale=0.5))

    with pytest.raises(ValueError) as caught:
        _ = dataset_runs.run_sleap(ds, _onnx([export]))

    message = str(caught.value)
    assert "frame height 480 scaled by 0.5 is 240" in message
    assert "max_stride of 32" in message
    assert "width" not in message
    assert 'runtime="checkpoint"' in message
    _nothing_recorded(ds, fake)


def test_a_width_that_the_stride_does_not_divide_is_refused_before_a_variant(
    tmp_path: Path, fake: FakeSleap
) -> None:
    """The scaled width is 320, and 48 does not divide it. The height, 240, is fine."""
    ds = _dataset(tmp_path)
    export = _made_elsewhere(tmp_path, ModelSizes(max_stride=48, scale=0.5))

    with pytest.raises(ValueError, match=r"frame width 640 scaled by 0\.5 is 320"):
        _ = dataset_runs.run_sleap(ds, _onnx([export]))

    _nothing_recorded(ds, fake)


def _pair(tmp_path: Path, *, config_crop: int, exported_crop: int, stride: int) -> str:
    """Write a top-down export whose metadata records *exported_crop*."""
    directory = write_sleap_export(
        tmp_path / "pair",
        model_type="topdown",
        sidecar=_sidecar(),
        trained={
            "centroid": ModelSizes(max_stride=16, scale=0.5),
            "centered_instance": ModelSizes(max_stride=stride, crop_size=config_crop),
        },
        crop_size=exported_crop,
    )
    return str(directory)


def test_a_crop_that_the_stride_does_not_divide_is_refused_under_tensorrt(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _pair(tmp_path, config_crop=100, exported_crop=100, stride=16)

    with pytest.raises(ValueError) as caught:
        _ = dataset_runs.run_sleap(ds, _tensorrt([export]))

    message = str(caught.value)
    assert "crop height 100 scaled by 1.0 is 100" in message
    assert "Train the centered_instance model with a crop_size" in message
    assert "pad the media" not in message
    _nothing_recorded(ds, fake)
    assert fake.built == []


def test_the_crop_of_the_export_decides_not_the_crop_of_the_config(
    tmp_path: Path, fake: FakeSleap
) -> None:
    """An export made at crop 352 over a config of 336 is aligned to a stride of 32."""
    ds = _dataset(tmp_path)
    export = _pair(tmp_path, config_crop=336, exported_crop=352, stride=32)

    _ = dataset_runs.run_sleap(ds, _onnx([export]))

    assert len(fake.track_settings) == 1


def test_a_crop_override_that_the_stride_does_not_divide_is_refused(
    tmp_path: Path, fake: FakeSleap
) -> None:
    """The config's crop 352 is aligned to a stride of 32, and the export used 336."""
    ds = _dataset(tmp_path)
    export = _pair(tmp_path, config_crop=352, exported_crop=336, stride=32)

    with pytest.raises(ValueError, match=r"crop height 336 scaled by 1\.0 is 336"):
        _ = dataset_runs.run_sleap(ds, _onnx([export]))

    _nothing_recorded(ds, fake)


def test_a_single_centered_instance_export_is_judged_by_the_frame(
    tmp_path: Path, fake: FakeSleap
) -> None:
    """Its crop of 100 is not a multiple of 16, and its frame 480x640 is."""
    ds = _dataset(tmp_path)
    export = _made_elsewhere(
        tmp_path,
        ModelSizes(max_stride=16, scale=1.0, crop_size=100),
        model_type="centered_instance",
    )

    _ = dataset_runs.run_sleap(ds, _onnx([export]))

    assert len(fake.track_settings) == 1


def test_a_single_centered_instance_export_with_an_unaligned_frame_is_refused(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _made_elsewhere(
        tmp_path,
        ModelSizes(max_stride=32, scale=0.5, crop_size=96),
        model_type="centered_instance",
    )

    with pytest.raises(ValueError, match=r"frame height 480 scaled by 0\.5 is 240"):
        _ = dataset_runs.run_sleap(ds, _onnx([export]))

    _nothing_recorded(ds, fake)


def test_a_size_that_the_stride_divides_runs(tmp_path: Path, fake: FakeSleap) -> None:
    ds = _dataset(tmp_path)
    export = _pair(tmp_path, config_crop=96, exported_crop=96, stride=16)

    _ = dataset_runs.run_sleap(ds, _onnx([export]))

    assert len(fake.track_settings) == 1


def test_the_release_that_made_the_export_decides_not_the_running_one(
    tmp_path: Path, fake: FakeSleap
) -> None:
    """The environment runs 0.3.5, and an export of 0.4 is padded in its graph."""
    ds = _dataset(tmp_path)
    export = _made_elsewhere(
        tmp_path, ModelSizes(max_stride=32, scale=0.5), version="0.4.0a0"
    )

    _ = dataset_runs.run_sleap(ds, _onnx([export]))

    assert len(fake.track_settings) == 1


def test_a_release_below_0_4_that_made_the_export_is_judged_in_a_0_4_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch, FakeSleap(version="0.4.0"))
    export = _made_elsewhere(tmp_path, ModelSizes(max_stride=32, scale=0.5))

    with pytest.raises(ValueError, match=r"frame height 480 scaled by 0\.5 is 240"):
        _ = dataset_runs.run_sleap(ds, _onnx([export]))

    _nothing_recorded(ds, fake)


# --- the probe and the other params -------------------------------------------


def test_an_environment_without_onnxruntime_is_refused_before_anything_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)
    export = _export(ds)
    fake = install_fake_sleap(monkeypatch, FakeSleap(has_onnxruntime=False))

    with pytest.raises(SleapNotFoundError) as caught:
        _ = dataset_runs.run_sleap(ds, _onnx([export]))

    message = str(caught.value)
    assert "onnxruntime" in message
    assert "sleap-nn[export]" in message
    _nothing_recorded(ds, fake)


def test_a_checkpoint_run_needs_no_onnxruntime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch, FakeSleap(has_onnxruntime=False))

    _ = dataset_runs.run_sleap(ds, SleapParams(model_paths=[_BOTTOMUP]))

    assert len(fake.track_settings) == 1


def test_an_embedding_set_is_refused_with_an_export(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds)

    with pytest.raises(ValueError, match=r"takes one export.*embedding run"):
        _ = dataset_runs.run_sleap(ds, _onnx([export, _EMBEDDING]))

    _nothing_recorded(ds, fake)


def test_an_export_run_takes_one_reference_and_a_pair_is_refused(
    tmp_path: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds)

    with pytest.raises(ValueError, match=r"takes one export.*names 2"):
        _ = dataset_runs.run_sleap(ds, _onnx([export, export]))

    _nothing_recorded(ds, fake)


@pytest.mark.parametrize(
    ("fields", "pattern"),
    [
        (
            {"runtime": "checkpoint", "precision": "fp16"},
            r"precision='fp16'.*TensorRT.*runtime='tensorrt'",
        ),
        (
            {"runtime": "onnx", "precision": "fp16"},
            r"precision='fp16'.*TensorRT.*runtime='tensorrt'",
        ),
        ({"runtime": "checkpoint", "precision": "bf16"}, r"precision='bf16'.*0\.4"),
        ({"runtime": "onnx", "precision": "bf16"}, r"precision='bf16'.*0\.4"),
        ({"runtime": "tensorrt", "precision": "bf16"}, r"precision='bf16'.*0\.4"),
    ],
    ids=[
        "fp16-checkpoint",
        "fp16-onnx",
        "bf16-checkpoint",
        "bf16-onnx",
        "bf16-tensorrt",
    ],
)
def test_a_precision_the_runtime_cannot_run_is_refused(
    fields: dict[str, str], pattern: str
) -> None:
    with pytest.raises(ValidationError, match=pattern):
        _ = SleapParams.model_validate({"model_paths": ["m"], **fields})


def test_fp16_on_a_checkpoint_names_the_release_that_runs_it() -> None:
    with pytest.raises(ValidationError, match=r"checkpoint.*sleap-nn 0\.4"):
        _ = SleapParams(model_paths=["m"], precision="fp16")


@pytest.mark.parametrize("name", ["runtime", "precision"])
def test_the_extra_settings_may_not_set_the_runtime_or_the_precision(
    name: str,
) -> None:
    with pytest.raises(ValidationError) as caught:
        _ = SleapParams(model_paths=["m"], sleap_extra_settings={name: "onnx"})

    message = str(caught.value)
    assert "sleap_extra_settings" in message
    assert name in message
    assert "typed" in message


def test_the_default_runtime_and_precision_are_a_checkpoint_at_fp32() -> None:
    params = SleapParams(model_paths=["m"])

    assert (params.runtime, params.precision) == ("checkpoint", "fp32")


def test_an_entry_without_a_recorded_frame_size_is_refused(tmp_path: Path) -> None:
    sidecar = SleapExportSidecar(
        input_height=480,
        input_width=640,
        input_scale=None,
        peak_threshold=0.2,
        max_instances=20,
        run_id="export-sleap.0.1-aaaaaaaaaa",
        sleap_nn_version="0.3.5",
    )
    item = TrackerWorkItem(
        group="", sequence="vid1", key="vid1", video_paths=(tmp_path / "vid1.mp4",)
    )

    with pytest.raises(ValueError, match=r"no recorded frame size.*640x480.*vid1"):
        require_export_frame_size([item], sidecar)


# --- runtime tensorrt ----------------------------------------------------------


def _sleap_rows(ds: Dataset) -> list[dict[str, str]]:
    frame = dataset_runs.sleap_index(dataset_runs.sleap_index_path(ds)).read()
    return [
        {str(k): str(v) for k, v in row.items()} for row in frame.to_dict("records")
    ]


def test_a_tensorrt_run_publishes_and_predicts_with_the_cached_engine(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds)

    _ = dataset_runs.run_sleap(ds, _tensorrt([export]))

    (terms,) = fake.built_terms
    engine = cache / engine_key(terms)
    (settings,) = fake.track_settings
    assert settings["runtime"] == "tensorrt"
    assert settings["model_paths"] == [engine]
    assert (engine / "model.trt").is_file()
    assert (engine / "engine.json").is_file()
    assert terms.precision == "fp32"
    assert terms.cuda_device == "RTX Fake (compute capability 8.9)"
    assert terms.tensorrt_version == "10.9.0.34"
    assert len(read_tracks_index(ds)) == 1
    assert fake.probed_for_export[-1] is True


def test_a_bare_copy_of_an_export_builds_an_engine(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    copy = tmp_path / "copy"
    _ = shutil.copytree(_export_directory(ds, _export(ds)), copy)

    _ = dataset_runs.run_sleap(ds, _tensorrt([str(copy)]))

    assert len(fake.built) == 1
    assert len(read_tracks_index(ds)) == 1


def test_the_engine_is_built_for_the_precision_and_the_batch_the_run_states(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)

    _ = dataset_runs.run_sleap(
        ds, _tensorrt([_export(ds)], precision="fp16", batch_size=2)
    )

    (terms,) = fake.built_terms
    assert (terms.precision, terms.max_batch) == ("fp16", 2)
    (shapes,) = fake.built_shapes
    assert shapes.maximum == (2, 1, 960, 1280)


def test_the_row_records_the_engine_the_tensorrt_version_and_the_gpu(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)

    _ = dataset_runs.run_sleap(ds, _tensorrt([_export(ds)]))

    (row,) = _sleap_rows(ds)
    assert row["engine_key"] == engine_key(fake.built_terms[0])
    assert row["tensorrt_version"] == "10.9.0.34"
    assert row["gpu_name"] == "RTX Fake (compute capability 8.9)"


def test_a_reused_entry_keeps_the_engine_and_the_card_that_produced_it(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    first = install_fake_sleap(monkeypatch)
    export = _export(ds)
    params = _tensorrt([export])
    _ = dataset_runs.run_sleap(ds, params)
    (before,) = _sleap_rows(ds)
    assert before["gpu_name"] == "RTX Fake (compute capability 8.9)"

    second = install_fake_sleap(
        monkeypatch,
        FakeSleap(
            cuda_device="RTX Other (compute capability 8.0)",
            tensorrt_version="10.9.1.0",
        ),
    )
    _ = dataset_runs.run_sleap(ds, params)

    assert second.track_settings == []
    assert second.built == []
    (after,) = _sleap_rows(ds)
    assert after["engine_key"] == engine_key(first.built_terms[0])
    assert after["gpu_name"] == "RTX Fake (compute capability 8.9)"
    assert after["tensorrt_version"] == "10.9.0.34"


def test_a_run_whose_entries_are_all_reused_builds_no_engine(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)
    params = _tensorrt([_export(ds)])
    _ = dataset_runs.run_sleap(ds, params)
    built_before = sorted(path.name for path in cache.iterdir())

    second = install_fake_sleap(
        monkeypatch, FakeSleap(cuda_device="RTX Other (compute capability 8.0)")
    )
    _ = dataset_runs.run_sleap(ds, params)

    assert second.track_settings == []
    assert second.built == []
    assert second.build_overlays == []
    assert sorted(path.name for path in cache.iterdir()) == built_before
    assert len(_sleap_rows(ds)) == 1


def test_a_build_holds_the_claim_of_its_entry_and_refreshes_it(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds)
    held: list[list[InflightMarker]] = []

    def track_claims() -> list[InflightMarker]:
        found = [
            read_inflight(path.parent)
            for path in ds.base_dir.rglob(INFLIGHT_MARKER_NAME)
        ]
        return [marker for marker in found if marker and marker.phase == "track"]

    def during_build(on_activity: Callable[[str], None] | None) -> None:
        held.append(track_claims())
        assert on_activity is not None
        on_activity("building")
        held.append(track_claims())

    fake.during_build = during_build

    _ = dataset_runs.run_sleap(ds, _tensorrt([export]))

    (before,), (after,) = held
    assert after.execution_id == before.execution_id
    assert after.expires_at > before.expires_at


def test_one_engine_is_built_for_every_entry_that_predicts(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = make_dataset(tmp_path / "ds")
    write_media_index(
        ds,
        [
            MediaClip(sequence="vid1", frame_count=100),
            MediaClip(sequence="vid2", frame_count=100),
        ],
    )
    _ = register_sleap_model(ds, _BOTTOMUP, b"bottomup", head="bottomup")

    _ = dataset_runs.run_sleap(ds, _tensorrt([_export(ds)]))

    assert len(fake.track_settings) == 2
    assert len(fake.built) == 1
    assert {row["engine_key"] for row in _sleap_rows(ds)} == {
        engine_key(fake.built_terms[0])
    }
    assert {str(settings["model_paths"]) for settings in fake.track_settings} == {
        str([cache / engine_key(fake.built_terms[0])])
    }


def test_a_recomputed_entry_names_the_engine_and_the_card_of_this_run(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)
    export = _export(ds)
    params = _tensorrt([export])
    _ = dataset_runs.run_sleap(ds, params)

    second = install_fake_sleap(
        monkeypatch,
        FakeSleap(
            cuda_device="RTX Other (compute capability 8.0)",
            tensorrt_version="10.9.1.0",
        ),
    )
    _ = dataset_runs.run_sleap(ds, params, overwrite=True)

    assert len(second.track_settings) == 1
    (row,) = _sleap_rows(ds)
    assert row["engine_key"] == engine_key(second.built_terms[0])
    assert row["gpu_name"] == "RTX Other (compute capability 8.0)"
    assert row["tensorrt_version"] == "10.9.1.0"


def test_a_checkpoint_and_an_onnx_row_leave_the_engine_columns_blank(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    _ = dataset_runs.run_sleap(ds, SleapParams(model_paths=[_BOTTOMUP]))
    _ = dataset_runs.run_sleap(ds, _onnx([_export(ds)]))

    rows = _sleap_rows(ds)

    assert len(rows) == 2
    for row in rows:
        assert (row["engine_key"], row["tensorrt_version"], row["gpu_name"]) == (
            "",
            "",
            "",
        )
    assert fake.built == []


def test_a_second_run_reuses_the_engine(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds)

    first = dataset_runs.run_sleap(ds, _tensorrt([export]))
    second = dataset_runs.run_sleap(ds, _tensorrt([export], tracking=False))

    assert first != second
    assert len(fake.built) == 1
    rows = _sleap_rows(ds)
    assert {row["engine_key"] for row in rows} == {engine_key(fake.built_terms[0])}


def test_a_run_with_another_precision_builds_another_engine(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds)

    _ = dataset_runs.run_sleap(ds, _tensorrt([export]))
    _ = dataset_runs.run_sleap(ds, _tensorrt([export], precision="fp16"))

    assert len(fake.built) == 2
    assert len({engine_key(terms) for terms in fake.built_terms}) == 2


def test_the_runtime_and_the_precision_of_an_engine_enter_the_run_id() -> None:
    def run_id(**fields: object) -> str:
        params = SleapParams.model_validate({"model_paths": ["m"], **fields})
        settings = dataset_runs.sleap_settings(params, model_id="0123456789abcdef")
        return dataset_runs.sleap_run_id(settings)

    assert run_id(runtime="tensorrt") != run_id(runtime="onnx")
    assert run_id(runtime="tensorrt") != run_id(runtime="tensorrt", precision="fp16")


def test_the_device_does_not_enter_the_run_id() -> None:
    def run_id(**fields: object) -> str:
        params = SleapParams.model_validate(
            {"model_paths": ["m"], "runtime": "tensorrt", **fields}
        )
        settings = dataset_runs.sleap_settings(params, model_id="0123456789abcdef")
        return dataset_runs.sleap_run_id(settings)

    assert run_id(device="0") == run_id(device="cuda") == run_id()


def test_the_probe_the_build_and_the_run_share_the_card_the_device_selects(
    tmp_path: Path, cache: Path, fake: FakeSleap, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aa,GPU-bb")

    _ = dataset_runs.run_sleap(ds, _tensorrt([_export(ds)], device="1"))

    overlay = {"CUDA_VISIBLE_DEVICES": "GPU-bb"}
    assert fake.probe_overlays[-1] == overlay
    assert fake.build_overlays == [overlay]
    (settings,) = fake.track_settings
    assert settings["env_overlay"] == overlay


def test_an_unset_device_leaves_the_inherited_cards_alone(
    tmp_path: Path, cache: Path, fake: FakeSleap, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aa,GPU-bb")

    _ = dataset_runs.run_sleap(ds, _tensorrt([_export(ds)]))

    assert fake.probe_overlays[-1] == {}
    assert fake.build_overlays == [{}]


def test_an_index_beyond_the_inherited_cards_is_refused_before_anything_runs(
    tmp_path: Path, cache: Path, fake: FakeSleap, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds)
    probed_before = fake.probed
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")

    with pytest.raises(ValueError, match="beyond the 1 device"):
        _ = dataset_runs.run_sleap(ds, _tensorrt([export], device="1"))

    _nothing_recorded(ds, fake)
    assert fake.probed == probed_before
    assert fake.built == []


# --- what a tensorrt run refuses before it records anything -----------------------


def test_an_environment_without_tensorrt_is_refused_naming_the_extra_and_onnx(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)
    export = _export(ds)
    fake = install_fake_sleap(monkeypatch, FakeSleap(has_tensorrt=False))

    with pytest.raises(SleapNotFoundError) as caught:
        _ = dataset_runs.run_sleap(ds, _tensorrt([export]))

    message = str(caught.value)
    assert "tensorrt" in message
    assert "sleap-nn[export-gpu,tensorrt]" in message
    assert 'runtime="onnx"' in message
    _nothing_recorded(ds, fake)
    assert fake.built == []


def test_a_machine_without_a_cuda_device_is_refused_naming_the_extra_and_onnx(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)
    export = _export(ds)
    fake = install_fake_sleap(monkeypatch, FakeSleap(has_cuda=False))

    with pytest.raises(SleapNotFoundError) as caught:
        _ = dataset_runs.run_sleap(ds, _tensorrt([export]))

    message = str(caught.value)
    assert "no CUDA device is visible" in message
    assert "sleap-nn[export-gpu,tensorrt]" in message
    assert 'runtime="onnx"' in message
    _nothing_recorded(ds, fake)


def test_tensorrt_11_is_refused_before_anything_is_recorded(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)
    export = _export(ds)
    fake = install_fake_sleap(monkeypatch, FakeSleap(tensorrt_version="11.0.1"))

    with pytest.raises(SleapNotFoundError) as caught:
        _ = dataset_runs.run_sleap(ds, _tensorrt([export]))

    message = str(caught.value)
    assert "TensorRT 10 or earlier" in message
    assert "tensorrt 10.x wheel" in message
    _nothing_recorded(ds, fake)
    assert fake.built == []


def test_tensorrt_10_is_accepted(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)
    export = _export(ds)
    fake = install_fake_sleap(monkeypatch, FakeSleap(tensorrt_version="10.9.0.34"))

    _ = dataset_runs.run_sleap(ds, _tensorrt([export]))

    assert len(fake.built) == 1


def test_fp16_without_fast_fp16_is_refused_naming_fp32(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)
    export = _export(ds)
    fake = install_fake_sleap(monkeypatch, FakeSleap(fast_fp16=False))

    with pytest.raises(SleapNotFoundError) as caught:
        _ = dataset_runs.run_sleap(ds, _tensorrt([export], precision="fp16"))

    message = str(caught.value)
    assert "fast fp16" in message
    assert 'precision="fp32"' in message
    _nothing_recorded(ds, fake)
    assert fake.built == []


def test_fp32_on_a_device_without_fast_fp16_runs(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)
    export = _export(ds)
    fake = install_fake_sleap(monkeypatch, FakeSleap(fast_fp16=False))

    _ = dataset_runs.run_sleap(ds, _tensorrt([export]))

    assert len(fake.built) == 1


def test_a_directory_without_the_sidecar_is_refused_under_tensorrt(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    bare = write_sleap_export(tmp_path / "bare", model_type="bottomup")

    with pytest.raises(FileNotFoundError, match=r"mosaic_export\.json.*export-sleap"):
        _ = dataset_runs.run_sleap(ds, _tensorrt([str(bare)]))

    _nothing_recorded(ds, fake)
    assert fake.built == []


def test_media_of_another_size_than_the_exports_is_refused_under_tensorrt(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds, input_height=240, input_width=320)

    with pytest.raises(ValueError, match=r"320x240.*vid1 \(640x480\)"):
        _ = dataset_runs.run_sleap(ds, _tensorrt([export]))

    _nothing_recorded(ds, fake)
    assert fake.built == []


def test_a_peak_threshold_other_than_the_exports_is_refused_under_tensorrt(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)
    export = _export(ds, peak_threshold=0.4)

    with pytest.raises(ValueError, match=r"peak_threshold=0\.2.*export's 0\.4"):
        _ = dataset_runs.run_sleap(ds, _tensorrt([export]))

    _nothing_recorded(ds, fake)
    assert fake.built == []


def test_a_training_run_id_is_refused_under_tensorrt(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)

    with pytest.raises(ValueError, match=r"run of train-sleap.*runtime='checkpoint'"):
        _ = dataset_runs.run_sleap(ds, _tensorrt([_BOTTOMUP]))

    _nothing_recorded(ds, fake)


def test_a_checkpoint_run_is_not_probed_for_tensorrt_and_builds_nothing(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)

    _ = dataset_runs.run_sleap(ds, SleapParams(model_paths=[_BOTTOMUP]))

    assert fake.probed_for_export == [False]
    assert fake.probe_overlays == [{}]
    assert fake.built == []


# --- a build that fails ---------------------------------------------------------


def test_a_failed_build_fails_the_run_and_leaves_no_row_and_no_staging_directory(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)
    export = _export(ds)
    fake = install_fake_sleap(
        monkeypatch, FakeSleap(engine_build_error="out of memory")
    )

    with pytest.raises(SleapError, match="out of memory"):
        _ = dataset_runs.run_sleap(ds, _tensorrt([export]))

    assert fake.tracked == []
    assert _sleap_rows(ds) == []
    assert list(cache.iterdir()) == []


# --- the params -----------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_a_device_that_is_not_cuda_is_refused_under_tensorrt(device: str) -> None:
    with pytest.raises(ValidationError, match=rf"device='{device}'.*TensorRT"):
        _ = _tensorrt(["export"], device=device)


@pytest.mark.parametrize("device", [None, "auto", "cuda", "0", "cuda:1"])
def test_a_cuda_device_is_accepted_under_tensorrt(device: str | None) -> None:
    assert _tensorrt(["export"], device=device).device == device


def test_a_list_of_devices_is_refused_under_tensorrt() -> None:
    with pytest.raises(ValidationError, match="unusable device"):
        _ = _tensorrt(["export"], device="0,1")


@pytest.mark.parametrize("runtime", ["checkpoint", "onnx"])
def test_a_cpu_device_is_accepted_where_it_runs(runtime: str) -> None:
    params = SleapParams.model_validate(
        {"model_paths": ["m"], "runtime": runtime, "device": "cpu"}
    )

    assert params.device == "cpu"


def test_fp16_is_accepted_with_tensorrt() -> None:
    assert _tensorrt(["export"], precision="fp16").precision == "fp16"


def test_input_scale_with_tensorrt_is_refused_naming_the_export_field() -> None:
    with pytest.raises(ValidationError) as caught:
        _ = _tensorrt(["export"], input_scale=0.5)

    message = str(caught.value)
    assert "input_scale=0.5" in message
    assert "runtime='tensorrt'" in message
    assert "export-sleap's input_scale" in message


def test_two_references_are_refused_under_tensorrt(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    ds = _dataset(tmp_path)

    with pytest.raises(ValueError, match=r"runtime='tensorrt' takes one export-sleap"):
        _ = dataset_runs.run_sleap(ds, _tensorrt([_export(ds), _BOTTOMUP]))

    _nothing_recorded(ds, fake)


def test_the_extra_settings_may_not_set_the_engine_runtime() -> None:
    with pytest.raises(ValidationError, match="runtime"):
        _ = SleapParams(model_paths=["m"], sleap_extra_settings={"runtime": "tensorrt"})
