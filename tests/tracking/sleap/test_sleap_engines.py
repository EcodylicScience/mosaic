"""The TensorRT engine cache of a SLEAP export, with the build faked.

The build is a snippet that the SLEAP interpreter runs, and these tests need no
sleap-nn, torch, TensorRT or GPU. What mosaic owns is asserted: where the cache
lives, what keys an entry, which profile the build is handed, how an entry is
published, and which card a run is placed on.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

import mosaic.tracking.sleap.engines as engines
from mosaic.tracking.sleap.engines import (
    ENGINE_CACHE_VARIABLE,
    EngineShapes,
    EngineTerms,
    SleapEngine,
    engine_cache_root,
    engine_key,
    engine_shapes,
    engine_terms,
    ensure_engine,
)
from mosaic.tracking.sleap.exports import SleapExportSidecar
from mosaic.tracking.sleap.probe import SleapProbeResponse
from mosaic.tracking.sleap.run import SleapError, sleap_tensorrt_placement
from tests.helpers import (
    FakeSleap,
    install_fake_sleap,
    write_engine_files,
    write_sleap_export,
)

_CUDA = "CUDA_VISIBLE_DEVICES"
_FAST_DEVICE = "RTX Fake (compute capability 8.9)"


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An engine cache under the test's directory."""
    root = tmp_path / "engines"
    monkeypatch.setenv(ENGINE_CACHE_VARIABLE, str(root))
    return root


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeSleap:
    return install_fake_sleap(monkeypatch)


def _sidecar(**fields: object) -> SleapExportSidecar:
    values: dict[str, object] = {
        "input_height": 480,
        "input_width": 640,
        "input_scale": None,
        "peak_threshold": 0.2,
        "max_instances": 20,
        "run_id": "export-sleap.0.1-aaaaaaaaaa",
        "sleap_nn_version": "0.3.5",
        **fields,
    }
    return SleapExportSidecar.model_validate(values)


def _probe(**fields: object) -> SleapProbeResponse:
    values: dict[str, object] = {
        "sleap_nn_version": "0.3.5",
        "tensorrt_version": "11.0.1",
        "cuda_device": _FAST_DEVICE,
        **fields,
    }
    return SleapProbeResponse.model_validate(values)


def _terms(**fields: object) -> EngineTerms:
    return replace(
        engine_terms(
            _sidecar(),
            onnx_digest="0123abcd",
            precision="fp32",
            batch_size=4,
            probe=_probe(),
        ),
        **fields,
    )


def _export(tmp_path: Path, name: str = "export", **fields: object) -> Path:
    """A bare export directory of a bottom-up model, with its sidecar."""
    return write_sleap_export(
        tmp_path / name, model_type="bottomup", sidecar=_sidecar(**fields)
    )


def _ensure(export: Path, terms: EngineTerms, attempt: str = "a") -> SleapEngine:
    return ensure_engine(export, terms, attempt=attempt, idle_timeout=60)


# --- where the cache lives ----------------------------------------------------


def test_the_cache_is_the_variable_when_it_is_set(cache: Path) -> None:
    assert engine_cache_root() == cache


def test_the_cache_defaults_to_the_users_cache_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv(ENGINE_CACHE_VARIABLE, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))

    assert engine_cache_root() == tmp_path / ".cache" / "mosaic" / "sleap-engines"


# --- which card a run is placed on ---------------------------------------------


@pytest.mark.parametrize(
    ("device", "inherited", "overlay"),
    [
        (None, None, {}),
        (None, "2,3", {}),
        ("", "2,3", {}),
        ("auto", "2,3", {}),
        ("cuda", "2,3", {}),
        ("0", None, {_CUDA: "0"}),
        ("0", "2,3", {_CUDA: "2"}),
        ("cuda:1", "2,3", {_CUDA: "3"}),
        ("1", "GPU-aa,GPU-bb", {_CUDA: "GPU-bb"}),
    ],
)
def test_the_device_picks_a_card_within_the_inherited_list_and_the_flag_stays_cuda(
    device: str | None, inherited: str | None, overlay: Mapping[str, str]
) -> None:
    placement = sleap_tensorrt_placement(device, inherited)

    assert placement.device_args == ("-d", "cuda")
    assert dict(placement.env_overlay) == overlay


def test_an_index_beyond_the_inherited_list_is_refused() -> None:
    with pytest.raises(ValueError, match="beyond the 2 device"):
        _ = sleap_tensorrt_placement("2", "2,3")


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_a_device_that_is_not_cuda_is_refused(device: str) -> None:
    with pytest.raises(ValueError, match=rf"device='{device}'.*TensorRT.*CUDA"):
        _ = sleap_tensorrt_placement(device, None)


def test_a_list_of_devices_is_refused() -> None:
    with pytest.raises(ValueError, match="unusable device"):
        _ = sleap_tensorrt_placement("0,1", None)


# --- the profile ----------------------------------------------------------------


def test_a_bottom_up_export_gets_the_full_frame_profile() -> None:
    shapes = engine_shapes("bottomup", None, 3, 480, 640, 8)

    assert shapes == EngineShapes(
        minimum=(1, 3, 240, 320), optimal=(1, 3, 480, 640), maximum=(8, 3, 960, 1280)
    )


@pytest.mark.parametrize(
    "model_type", ["centered_instance", "single_instance", "embedding"]
)
def test_an_export_that_sees_crops_gets_the_crop_profile(model_type: str) -> None:
    shapes = engine_shapes(model_type, (64, 48), 1, 480, 640, 8)

    assert shapes == EngineShapes(
        minimum=(1, 1, 64, 48), optimal=(1, 1, 64, 48), maximum=(8, 1, 128, 96)
    )


def test_a_top_down_bundle_gets_the_full_frame_profile_though_its_metadata_holds_a_crop() -> (
    None
):
    shapes = engine_shapes("topdown", (64, 64), 1, 480, 640, 4)

    assert shapes.optimal == (1, 1, 480, 640)
    assert shapes.maximum == (4, 1, 960, 1280)


def test_a_crop_model_without_a_crop_size_gets_the_full_frame_profile() -> None:
    shapes = engine_shapes("centered_instance", None, 1, 480, 640, 4)

    assert shapes.optimal == (1, 1, 480, 640)


# --- the key --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("onnx_digest", "ffff"),
        ("input_height", 481),
        ("input_width", 641),
        ("input_scale", 0.5),
        ("peak_threshold", 0.3),
        ("max_instances", 5),
        ("precision", "fp16"),
        ("max_batch", 2),
        ("sleap_nn_version", "0.3.6"),
        ("tensorrt_version", "11.0.2"),
        ("cuda_device", "RTX Other (compute capability 8.0)"),
    ],
)
def test_the_key_changes_with_each_term(name: str, value: object) -> None:
    assert engine_key(_terms(**{name: value})) != engine_key(_terms())


def test_the_key_is_one_digest_of_the_terms() -> None:
    assert engine_key(_terms()) == engine_key(_terms())
    assert len(engine_key(_terms())) == 10


def test_the_terms_read_the_baked_settings_and_not_the_exports_provenance() -> None:
    renamed = _sidecar(run_id="export-sleap.0.1-bbbbbbbbbb", sleap_nn_version="0.3.4")

    again = engine_terms(
        renamed, onnx_digest="0123abcd", precision="fp32", batch_size=4, probe=_probe()
    )

    assert engine_key(again) == engine_key(_terms())


def test_the_key_does_not_depend_on_where_the_export_lives(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    first = _ensure(_export(tmp_path, "one"), _terms())
    second = _ensure(_export(tmp_path, "two"), _terms())

    assert first == second
    assert len(fake.built) == 1


# --- building -------------------------------------------------------------------


def test_the_build_is_handed_the_shapes_of_a_bare_export(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    export = write_sleap_export(
        tmp_path / "bare", model_type="bottomup", channels=3, sidecar=_sidecar()
    )

    engine = _ensure(export, _terms(max_batch=4))

    (shapes,) = fake.built_shapes
    assert shapes == EngineShapes(
        minimum=(1, 3, 240, 320), optimal=(1, 3, 480, 640), maximum=(4, 3, 960, 1280)
    )
    assert engine.directory == cache / engine.key


def test_a_top_down_bundle_is_built_at_the_full_frame_profile(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    export = write_sleap_export(
        tmp_path / "pair", model_type="topdown", sidecar=_sidecar()
    )

    _ = _ensure(export, _terms(max_batch=2))

    (shapes,) = fake.built_shapes
    assert shapes.optimal == (1, 1, 480, 640)
    assert shapes.maximum == (2, 1, 960, 1280)


def test_a_centered_instance_export_with_a_crop_is_built_at_the_crop_profile(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    export = write_sleap_export(
        tmp_path / "instance", model_type="centered_instance", sidecar=_sidecar()
    )
    metadata = export / "export_metadata.json"
    document = json.loads(metadata.read_text(encoding="utf-8"))
    _ = metadata.write_text(
        json.dumps({**document, "crop_size": [96, 96]}), encoding="utf-8"
    )

    _ = _ensure(export, _terms(max_batch=2))

    (shapes,) = fake.built_shapes
    assert shapes.optimal == (1, 1, 96, 96)
    assert shapes.maximum == (2, 1, 192, 192)


def test_the_build_reads_no_checkpoint(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    export = _export(tmp_path)
    assert sorted(path.name for path in export.iterdir()) == [
        "export_metadata.json",
        "model.onnx",
        "mosaic_export.json",
    ]

    engine = _ensure(export, _terms())

    assert (engine.directory / "model.trt").is_file()
    assert not list(engine.directory.rglob("*.ckpt"))


def test_the_built_entry_holds_the_engine_the_edited_metadata_and_its_record(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    terms = _terms(precision="fp16", max_batch=4)

    engine = _ensure(_export(tmp_path), terms)

    metadata = json.loads(
        (engine.directory / "export_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["export_format"] == "tensorrt"
    assert metadata["precision"] == "fp16"
    assert metadata["max_batch_size"] == 4
    record = json.loads((engine.directory / "engine.json").read_text(encoding="utf-8"))
    assert record["key"] == engine.key
    assert record["terms"]["tensorrt_version"] == "11.0.1"
    assert not (engine.directory / "model.onnx").exists()
    assert not (engine.directory / "mosaic_export.json").exists()


def test_a_published_key_is_reused(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    export = _export(tmp_path)

    first = _ensure(export, _terms())
    second = _ensure(export, _terms(), attempt="b")

    assert first == second
    assert len(fake.built) == 1


def test_another_term_builds_another_entry(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    export = _export(tmp_path)

    first = _ensure(export, _terms())
    second = _ensure(export, _terms(precision="fp16"))

    assert first.key != second.key
    assert sorted(path.name for path in cache.iterdir()) == sorted(
        [first.key, second.key]
    )


def test_a_directory_without_a_record_is_rebuilt(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    export = _export(tmp_path)
    terms = _terms()
    damaged = cache / engine_key(terms)
    damaged.mkdir(parents=True)
    _ = (damaged / "model.trt").write_bytes(b"half an engine")

    engine = _ensure(export, terms)

    assert len(fake.built) == 1
    assert (engine.directory / "engine.json").is_file()
    assert (engine.directory / "model.trt").read_bytes() != b"half an engine"
    assert [path.name for path in cache.iterdir()] == [engine.key]


def test_an_attempt_stages_in_its_own_directory(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    key = engine_key(_terms())

    _ = _ensure(_export(tmp_path), _terms(), attempt="01ABC")

    assert fake.built == [cache / f"{key}.partial-01ABC"]


def test_a_failed_build_leaves_no_entry_and_no_staging_directory(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = install_fake_sleap(monkeypatch, FakeSleap(engine_build_error="out of memory"))

    with pytest.raises(SleapError, match="out of memory"):
        _ = _ensure(_export(tmp_path), _terms())

    assert list(cache.iterdir()) == []


def test_a_precision_that_an_engine_is_not_built_at_is_refused(
    tmp_path: Path, cache: Path, fake: FakeSleap
) -> None:
    with pytest.raises(ValueError, match="bf16"):
        _ = _ensure(_export(tmp_path), _terms(precision="bf16"))

    assert fake.built == []


# --- the race -------------------------------------------------------------------


def test_two_builders_of_one_key_leave_one_complete_entry(
    tmp_path: Path, cache: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both finish a build before either publishes, so one rename loses."""
    both_built = threading.Barrier(2)
    staged: list[Path] = []

    def build(
        export_dir: Path,
        staging: Path,
        terms: EngineTerms,
        shapes: EngineShapes,
        **_kwargs: object,
    ) -> None:
        staged.append(staging)
        write_engine_files(export_dir, staging, terms)
        _ = both_built.wait(timeout=30)

    monkeypatch.setattr(engines, "build_engine", build)
    export = _export(tmp_path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(_ensure, export, _terms(), attempt) for attempt in ("a", "b")
        ]
        results = [future.result(timeout=60) for future in futures]

    key = engine_key(_terms())
    assert results[0] == results[1] == SleapEngine(key=key, directory=cache / key)
    assert len(set(staged)) == 2
    assert [path.name for path in cache.iterdir()] == [key]
    assert (cache / key / "engine.json").is_file()
    assert (cache / key / "model.trt").is_file()
