"""A ``sleap`` run of an ONNX export, with ``runtime="onnx"``.

The export is the model, so what the run may differ from it in is refused before a
run root or a tracks variant exists: the kind of the references against the
runtime, the settings that the graph bakes in, the frame size it was traced at,
and an environment without ONNX Runtime. ``sleap-nn`` and the probe are faked.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path

import pytest
from pydantic import ValidationError

import mosaic.tracking.sleap.dataset_runs as dataset_runs
from mosaic.core.dataset import Dataset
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
from mosaic.tracking.sleap.exports import (
    EXPORT_DIRECTORY,
    SleapExportSidecar,
    require_export_frame_size,
)
from mosaic.tracking.sleap.params import SleapParams
from mosaic.tracking.sleap.run import SleapNotFoundError

from tests.helpers import (
    FakeSleap,
    add_media_variant,
    finish_media_variant,
    MediaClip,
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
        ({"runtime": "checkpoint", "precision": "fp16"}, r"precision='fp16'.*TensorRT"),
        ({"runtime": "onnx", "precision": "fp16"}, r"precision='fp16'.*TensorRT"),
        ({"runtime": "checkpoint", "precision": "bf16"}, r"precision='bf16'.*0\.4"),
        ({"runtime": "onnx", "precision": "bf16"}, r"precision='bf16'.*0\.4"),
    ],
    ids=["fp16-checkpoint", "fp16-onnx", "bf16-checkpoint", "bf16-onnx"],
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
