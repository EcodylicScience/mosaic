"""The ``export-sleap`` op, with ``sleap-nn export`` and the probe faked.

What matters here is everything around the subprocess: the argv mosaic sends, the
row and the sidecar it leaves, the identity of an export, and the refusals that
come before a run root is claimed.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Final

import pytest
from pydantic import ValidationError

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.models import (
    TRAINING_PROVENANCE_FILENAME,
    model_index_path,
    model_run_root,
)
from mosaic.core.pipeline.ops import OPS, run_op
from mosaic.tracking import register_ops
from mosaic.tracking.model_refs import resolve_model, resolve_model_set
from mosaic.tracking.common.sleap_export_files import MOSAIC_EXPORT_FILENAME
from mosaic.tracking.ops.export_sleap import ExportSleapParams
from mosaic.tracking.sleap.run import SleapNotFoundError
from mosaic.tracking.sleap.exports import (
    EXPORT_DIRECTORY,
    read_export_sidecar,
    sleap_export_argv,
)

from tests.helpers import (
    assert_judged_by_nothing,
    execution_id,
    in_a_batch,
    FakeSleap,
    ModelSizes,
    install_fake_sleap,
    make_dataset,
    register_sleap_model,
)

register_ops()

_ATTEMPT: Final = execution_id(98)

_KIND = "export-sleap"
_CENTROID = "train-sleap.0.3-aaaaaaaaaa"
_INSTANCE = "train-sleap.0.3-bbbbbbbbbb"
_BOTTOMUP = "train-sleap.0.3-cccccccccc"
_EMBEDDING = "train-sleap.0.3-dddddddddd"
_SIZE: dict[str, object] = {"input_height": 480, "input_width": 640}
_STRIDED_BOTTOMUP = "train-sleap.0.3-eeeeeeeeee"
_STRIDED_CENTROID = "train-sleap.0.3-ffffffffff"
_STRIDED_INSTANCE = "train-sleap.0.3-gggggggggg"
_MISALIGNED_CROP = "train-sleap.0.3-hhhhhhhhhh"


def _dataset(tmp_path: Path) -> Dataset:
    """A dataset holding a bottom-up model, a top-down pair and an embedding model."""
    ds = make_dataset(tmp_path / "ds", save=False)
    _ = register_sleap_model(ds, _CENTROID, b"centroid", head="centroid")
    _ = register_sleap_model(ds, _INSTANCE, b"instance", head="centered_instance")
    _ = register_sleap_model(ds, _BOTTOMUP, b"bottomup", head="bottomup")
    _ = register_sleap_model(ds, _EMBEDDING, b"embedding", head="embedding")
    _ = register_sleap_model(
        ds,
        _STRIDED_BOTTOMUP,
        b"strided bottomup",
        head="bottomup",
        sizes=ModelSizes(max_stride=16, scale=0.5),
    )
    _ = register_sleap_model(
        ds,
        _STRIDED_CENTROID,
        b"strided centroid",
        head="centroid",
        sizes=ModelSizes(max_stride=16, scale=0.5),
    )
    _ = register_sleap_model(
        ds,
        _STRIDED_INSTANCE,
        b"strided instance",
        head="centered_instance",
        sizes=ModelSizes(max_stride=16, scale=1.0, crop_size=96),
    )
    _ = register_sleap_model(
        ds,
        _MISALIGNED_CROP,
        b"misaligned crop",
        head="centered_instance",
        sizes=ModelSizes(max_stride=16, scale=1.0, crop_size=100),
    )
    return ds


def _export(ds: Dataset, *models: str, **values: object) -> str:
    """Run ``export-sleap`` over *models*, and return its run id."""
    return run_op(ds, _KIND, {"model": list(models), **_SIZE, **values})


def _row(ds: Dataset, run_id: str) -> dict[str, str]:
    """The index row of *run_id* as strings."""
    with model_index_path(ds, _KIND).open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["run_id"] == run_id:
                return {str(column): str(cell) for column, cell in row.items()}
    msg = f"{run_id} is not in the index"
    raise AssertionError(msg)


def _source_directories(ds: Dataset, *models: str) -> list[str]:
    return [str(path) for path in resolve_model_set(ds, models, "train-sleap").paths]


def _claimed_nothing(ds: Dataset) -> bool:
    kind_root = model_index_path(ds, _KIND).parent
    return not kind_root.exists() or not any(kind_root.iterdir())


# --- what an export is ------------------------------------------------------


def test_a_single_model_is_exported_with_the_argv_the_params_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    run_id = _export(ds, _BOTTOMUP)

    root = model_run_root(ds, _KIND, run_id)
    assert fake.export_argv == [
        [
            "export",
            *_source_directories(ds, _BOTTOMUP),
            "-o",
            str(root / EXPORT_DIRECTORY),
            "--format",
            "onnx",
            "--peak-threshold",
            "0.2",
            "--max-instances",
            "20",
            "--input-height",
            "480",
            "--input-width",
            "640",
        ]
    ]
    assert fake.probed_for_export == [True]


def test_a_single_model_is_registered_as_a_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)

    run_id = _export(ds, _BOTTOMUP)

    root = model_run_root(ds, _KIND, run_id)
    row = _row(ds, run_id)
    assert row["kind"] == _KIND
    assert row["artifact_shape"] == "directory"
    assert row["artifact_path"] == ds.relative_to_root(root / EXPORT_DIRECTORY)
    assert row["base_model"] == _BOTTOMUP
    assert row["base_run_id"] == _BOTTOMUP
    assert row["model_type"] == "bottomup"
    assert row["n_epochs"] == "0"
    assert row["status"] == "finished"
    provenance = json.loads((root / TRAINING_PROVENANCE_FILENAME).read_text())
    assert provenance["tool_version"] == "0.3.5"
    assert provenance["run_id"] == run_id


def test_the_sidecar_records_what_the_graph_was_traced_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch, FakeSleap(version="0.3.4"))

    run_id = _export(
        ds, _BOTTOMUP, peak_threshold=0.35, max_instances=6, input_scale=0.5
    )

    export = model_run_root(ds, _KIND, run_id) / EXPORT_DIRECTORY
    assert (export / MOSAIC_EXPORT_FILENAME).is_file()
    sidecar = read_export_sidecar(export)
    assert sidecar.input_height == 480
    assert sidecar.input_width == 640
    assert sidecar.input_scale == 0.5
    assert sidecar.peak_threshold == 0.35
    assert sidecar.max_instances == 6
    assert sidecar.run_id == run_id
    assert sidecar.sleap_nn_version == "0.3.4"


def test_a_top_down_pair_is_exported_as_one_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    run_id = _export(ds, _CENTROID, _INSTANCE)

    root = model_run_root(ds, _KIND, run_id)
    argv = fake.export_argv[0]
    assert argv[: argv.index("-o")] == [
        "export",
        *_source_directories(ds, _CENTROID, _INSTANCE),
    ]
    assert "--input-scale" not in argv
    row = _row(ds, run_id)
    assert row["model_type"] == "topdown"
    assert row["base_model"] == f"{_CENTROID}+{_INSTANCE}"
    assert (
        row["base_run_id"]
        == resolve_model_set(ds, [_CENTROID, _INSTANCE], "train-sleap").model_id
    )
    assert read_export_sidecar(root / EXPORT_DIRECTORY).run_id == run_id


def test_an_input_scale_is_sent_and_enters_the_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    unscaled = _export(ds, _BOTTOMUP)
    scaled = _export(ds, _BOTTOMUP, input_scale=0.5)

    argv = fake.export_argv[1]
    assert argv[argv.index("--input-scale") : argv.index("--input-scale") + 2] == [
        "--input-scale",
        "0.5",
    ]
    assert scaled != unscaled


@pytest.mark.parametrize(
    "values",
    [
        {"peak_threshold": 0.3},
        {"max_instances": 5},
        {"input_height": 481},
        {"input_width": 641},
    ],
    ids=lambda values: next(iter(values)),
)
def test_every_baked_setting_enters_the_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, values: dict[str, object]
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)

    assert _export(ds, _BOTTOMUP, **values) != _export(ds, _BOTTOMUP)


def test_the_idle_timeout_stays_out_of_the_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)

    assert _export(ds, _BOTTOMUP, idle_timeout=60.0) == _export(ds, _BOTTOMUP)


@pytest.mark.parametrize("models", [(_BOTTOMUP,), (_CENTROID, _INSTANCE)])
def test_the_planned_id_is_the_run_id_and_a_second_run_reuses_the_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, models: tuple[str, ...]
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)
    params = ExportSleapParams.model_validate({"model": list(models), **_SIZE})

    planned = OPS[_KIND]().plan_identity(ds, params, ds.resolve_scope(None))
    first = _export(ds, *models)
    second = _export(ds, *models)

    assert planned.run_id == planned.model_run_id == first
    assert second == first
    assert len(fake.exported) == 1, "the second run found the finished export"


def test_a_model_by_path_is_named_by_its_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)
    by_run = _source_directories(ds, _BOTTOMUP)[0]

    from_path = _export(ds, by_run)

    resolved = resolve_model_set(ds, [by_run], "train-sleap")
    assert _row(ds, from_path)["base_run_id"] == resolved.model_id
    assert resolved.run_id == "", "a path names no run"


def _project_linking_a_library(tmp_path: Path) -> tuple[Dataset, Dataset]:
    """A project that holds no model, and the linked library that holds them all."""
    library = make_dataset(tmp_path / "library", name="library")
    _ = register_sleap_model(library, _CENTROID, b"centroid", head="centroid")
    _ = register_sleap_model(library, _INSTANCE, b"instance", head="centered_instance")
    _ = register_sleap_model(library, _BOTTOMUP, b"bottomup", head="bottomup")
    project = make_dataset(tmp_path / "project", name="project", save=False)
    _ = project.add_link(
        DatasetLink(id="group", path="../library", provides=("models",))
    )
    return project, library


@pytest.mark.parametrize("models", [(_BOTTOMUP,), (_CENTROID, _INSTANCE)])
def test_an_export_of_models_served_by_a_link_records_its_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, models: tuple[str, ...]
) -> None:
    project, library = _project_linking_a_library(tmp_path)
    _ = install_fake_sleap(monkeypatch)

    run_id = _export(project, *models)

    assert _row(project, run_id)["base_origin"] == f"group@{library.uuid}"


def test_an_export_of_models_this_dataset_holds_records_no_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)

    assert _row(ds, _export(ds, _BOTTOMUP))["base_origin"] == ""


# --- the export as a model --------------------------------------------------


@pytest.mark.parametrize(
    ("models", "model_type"),
    [((_BOTTOMUP,), "bottomup"), ((_CENTROID, _INSTANCE), "topdown")],
    ids=["single", "pair"],
)
def test_an_export_resolves_by_its_run_id_under_its_kind(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    models: tuple[str, ...],
    model_type: str,
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)
    run_id = _export(ds, *models)

    resolved = resolve_model(ds, run_id, _KIND)

    assert resolved.run_id == run_id
    assert resolved.model_id == run_id
    assert resolved.model_type == model_type
    assert [path.name for path in resolved.significant_files] == [
        "model.onnx",
        "export_metadata.json",
        "mosaic_export.json",
    ]


# --- refusals ---------------------------------------------------------------


def _assert_refused(
    ds: Dataset, fake: FakeSleap, models: tuple[str, ...], match: str, **values: object
) -> None:
    with pytest.raises((ValueError, SleapNotFoundError), match=match):
        _ = _export(ds, *models, **values)
    assert fake.exported == [], "sleap-nn export must not run"
    assert _claimed_nothing(ds), "a refused run claims no run root"


def test_an_embedding_model_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    _assert_refused(ds, fake, (_EMBEDDING,), rf"{_EMBEDDING}.*embedding model")


def test_a_pair_in_the_wrong_order_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    _assert_refused(
        ds, fake, (_INSTANCE, _CENTROID), r"centroid model, then.*centered_instance"
    )


@pytest.mark.parametrize(
    "models",
    [
        (_CENTROID, _INSTANCE, _BOTTOMUP),
        (_BOTTOMUP, _BOTTOMUP),
        (_CENTROID, _BOTTOMUP),
    ],
    ids=["three", "two-bottomup", "centroid-and-bottomup"],
)
def test_a_shape_other_than_one_model_or_a_pair_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, models: tuple[str, ...]
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    _assert_refused(ds, fake, models, r"one model or a centroid.*centered_instance")


def test_an_input_scale_is_refused_for_a_pair_at_submit() -> None:
    with pytest.raises(ValidationError, match=r"input_scale=0\.5.*one model"):
        _ = ExportSleapParams.model_validate(
            {"model": [_CENTROID, _INSTANCE], "input_scale": 0.5, **_SIZE}
        )


@pytest.mark.parametrize("version", ["0.4.0", "0.4.0a2", "0.5.0"])
def test_sleap_nn_0_4_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch, FakeSleap(version=version))

    _assert_refused(ds, fake, (_BOTTOMUP,), rf"'{version}'.*below 0\.4\.0")


@pytest.mark.parametrize(
    ("fake", "match"),
    [
        (FakeSleap(has_onnx=False), r"No module named 'onnx'.*sleap-nn\[export\]"),
        (
            FakeSleap(has_onnxruntime=False),
            r"No module named 'onnxruntime'.*sleap-nn\[export\]",
        ),
    ],
    ids=["onnx", "onnxruntime"],
)
def test_an_environment_without_the_export_libraries_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake: FakeSleap, match: str
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch, fake)

    _assert_refused(ds, fake, (_BOTTOMUP,), match)


@pytest.mark.parametrize(
    "values",
    [
        {"input_height": 0},
        {"input_width": 0},
        {"max_instances": 0},
        {"peak_threshold": 2},
    ],
    ids=lambda values: next(iter(values)),
)
def test_a_setting_out_of_range_is_refused_at_submit(values: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match=next(iter(values))):
        _ = ExportSleapParams.model_validate({"model": [_BOTTOMUP], **_SIZE, **values})


def test_the_size_has_no_default() -> None:
    with pytest.raises(ValidationError, match="input_height"):
        _ = ExportSleapParams.model_validate({"model": [_BOTTOMUP], "input_width": 640})
    with pytest.raises(ValidationError, match="input_width"):
        _ = ExportSleapParams.model_validate(
            {"model": [_BOTTOMUP], "input_height": 480}
        )


def test_the_instance_cap_names_the_cap_that_inference_enforces() -> None:
    schema = ExportSleapParams.model_json_schema()
    description = schema["properties"]["max_instances"]["description"]
    assert "20" in description
    assert "inference" in description.lower()


# --- the argv ---------------------------------------------------------------


def test_the_argv_sends_the_baked_settings_and_leaves_verification_on() -> None:
    argv = sleap_export_argv(
        [Path("/m/centroid"), Path("/m/instance")],
        Path("/run/export"),
        peak_threshold=0.25,
        max_instances=12,
        input_height=1080,
        input_width=1920,
        input_scale=None,
    )

    assert argv == [
        "export",
        "/m/centroid",
        "/m/instance",
        "-o",
        "/run/export",
        "--format",
        "onnx",
        "--peak-threshold",
        "0.25",
        "--max-instances",
        "12",
        "--input-height",
        "1080",
        "--input-width",
        "1920",
    ]
    assert "--no-verify" not in argv


def test_an_input_scale_ends_the_argv() -> None:
    argv = sleap_export_argv(
        [Path("/m/single")],
        Path("/run/export"),
        peak_threshold=0.2,
        max_instances=20,
        input_height=480,
        input_width=640,
        input_scale=0.5,
    )

    assert argv[-2:] == ["--input-scale", "0.5"]


# --- an input that is not a multiple of the stride ---------------------------

_STRIDE_ADVICE = (
    r"below 0\.4\.0 do not pad.*multiple of the stride.*runtime=\"checkpoint\""
)


def test_a_scaled_height_that_is_not_a_multiple_of_the_stride_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    _assert_refused(
        ds,
        fake,
        (_STRIDED_BOTTOMUP,),
        rf"{_STRIDED_BOTTOMUP}.*height 570.*scaled by 0\.5 is 285.*stride of 16"
        rf".*{_STRIDE_ADVICE}",
        input_height=570,
    )


def test_a_scaled_width_that_is_not_a_multiple_of_the_stride_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    _assert_refused(
        ds,
        fake,
        (_STRIDED_BOTTOMUP,),
        rf"{_STRIDED_BOTTOMUP}.*width 650.*scaled by 0\.5 is 325.*stride of 16",
        input_width=650,
    )


def test_an_input_scale_of_the_export_replaces_the_trained_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The model trained at 0.5 is aligned at 576 rows, and 0.3 of 576 is 172."""
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    _assert_refused(
        ds,
        fake,
        (_STRIDED_BOTTOMUP,),
        r"height 576.*scaled by 0\.3 is 172.*stride of 16",
        input_height=576,
        input_scale=0.3,
    )


def test_a_crop_that_is_not_a_multiple_of_the_stride_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    _assert_refused(
        ds,
        fake,
        (_STRIDED_CENTROID, _MISALIGNED_CROP),
        rf"{_MISALIGNED_CROP}.*crop height 100.*scaled by 1\.0 is 100.*stride of 16"
        r".*Train the centered_instance model with a crop_size.*scaled by the "
        r"model's scale.*multiple of its max_stride.*runtime=\"checkpoint\"",
        input_height=576,
    )


def test_the_advice_for_a_crop_is_not_to_pad_the_media(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)

    with pytest.raises(ValueError) as caught:
        _ = _export(ds, _STRIDED_CENTROID, _MISALIGNED_CROP, input_height=576)

    assert "pad the media" not in str(caught.value)


def test_the_advice_for_a_frame_is_not_to_train_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)

    with pytest.raises(ValueError) as caught:
        _ = _export(ds, _STRIDED_BOTTOMUP, input_height=570)

    message = str(caught.value)
    assert "Crop or pad the media" in message
    assert "crop_size" not in message


def test_a_single_centered_instance_model_is_judged_by_the_frame_it_is_traced_at(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sleap-nn traces it at the frame size, so its unaligned crop is not judged."""
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    _ = _export(ds, _MISALIGNED_CROP)

    assert len(fake.exported) == 1


def test_a_single_centered_instance_model_is_refused_for_an_unaligned_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    _assert_refused(
        ds,
        fake,
        (_MISALIGNED_CROP,),
        rf"{_MISALIGNED_CROP}.*frame height 570 scaled by 1\.0 is 570.*stride of 16",
        input_height=570,
    )


def test_the_centroid_stage_of_a_pair_is_judged_by_the_frame_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    _assert_refused(
        ds,
        fake,
        (_STRIDED_CENTROID, _STRIDED_INSTANCE),
        rf"{_STRIDED_CENTROID}.*height 570.*is 285.*stride of 16",
        input_height=570,
    )


def test_aligned_sizes_are_exported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    _ = _export(ds, _STRIDED_BOTTOMUP, input_height=576, input_width=640)
    _ = _export(ds, _STRIDED_CENTROID, _STRIDED_INSTANCE, input_height=576)

    assert len(fake.exported) == 2


def test_a_model_without_a_declared_stride_is_not_judged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    fake = install_fake_sleap(monkeypatch)

    _ = _export(ds, _BOTTOMUP, input_height=571, input_width=641)

    assert len(fake.exported) == 1


@pytest.mark.usefixtures("on_a_local_disk")
def test_an_export_in_a_batch_of_one_is_judged_by_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(tmp_path)
    _ = install_fake_sleap(monkeypatch)
    in_a_batch(monkeypatch, _ATTEMPT)

    _ = run_op(
        ds,
        _KIND,
        {"model": [_BOTTOMUP], **_SIZE},
        execution_id=_ATTEMPT,
    )

    assert_judged_by_nothing(ds.base_dir, _ATTEMPT)
