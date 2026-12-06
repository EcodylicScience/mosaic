"""What the probe reports of the SLEAP environment's analysis export."""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.tracking.sleap.probe import (
    SleapProbeResponse,
    probe_sleap,
    require_analysis_export,
    require_engine_builder,
    require_fast_fp16,
    require_onnx_export,
    require_onnx_runtime,
    require_tensorrt,
)
from mosaic.tracking.sleap.run import SLEAP_ENV, SleapNotFoundError
from tests.helpers import install_fake_tool_python, write_stub_sleap_io


def _sleap_io_without_export(directory: Path) -> Path:
    package = directory / "sleap_io"
    package.mkdir(parents=True)
    _ = (package / "__init__.py").write_text("__version__ = '0.1'\n", encoding="utf-8")
    return directory


def test_a_sleap_io_with_the_export_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = write_stub_sleap_io(tmp_path / "stub")
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap()

    assert probe.has_analysis_export
    assert probe.analysis_export_error == ""


def test_a_sleap_io_without_the_export_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _sleap_io_without_export(tmp_path / "stub")
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap()

    assert not probe.has_analysis_export
    assert "save_analysis_h5" in probe.analysis_export_error


def test_an_environment_without_sleap_io_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = tmp_path / "stub"
    imports.mkdir()
    # Shadows any sleap_io installed in the test's own environment.
    _ = (imports / "sleap_io.py").write_text(
        "raise ModuleNotFoundError(\"No module named 'sleap_io'\", name='sleap_io')\n",
        encoding="utf-8",
    )
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap()

    assert not probe.has_analysis_export
    assert "sleap_io" in probe.analysis_export_error


def test_a_missing_export_is_refused_with_the_install_that_provides_it() -> None:
    probe = SleapProbeResponse(
        analysis_export_error="ModuleNotFoundError: No module named 'sleap_io'"
    )

    with pytest.raises(SleapNotFoundError) as caught:
        require_analysis_export(probe)

    message = str(caught.value)
    assert "save_analysis_h5" in message
    assert "No module named 'sleap_io'" in message
    assert "sleap-io" in message


def test_a_present_export_is_accepted() -> None:
    require_analysis_export(SleapProbeResponse(has_analysis_export=True))


def _export_libraries(
    directory: Path, *, onnx: bool = True, onnxruntime: bool = True
) -> Path:
    """Write stand-in ``onnx`` and ``onnxruntime`` packages, or ones that fail to import."""
    for name, importable, body in (
        ("onnx", onnx, "__version__ = '1.17.0'\n"),
        (
            "onnxruntime",
            onnxruntime,
            "__version__ = '1.20.0'\n"
            "def get_available_providers():\n"
            "    return ['CUDAExecutionProvider', 'CPUExecutionProvider']\n",
        ),
    ):
        package = directory / name
        package.mkdir(parents=True)
        _ = (package / "__init__.py").write_text(
            body if importable else f"raise ImportError('No module named {name}')\n",
            encoding="utf-8",
        )
    return directory


def test_the_export_libraries_are_reported_when_the_probe_asks_for_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _export_libraries(tmp_path / "stub")
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap(exported=True)

    assert probe.onnx_version == "1.17.0"
    assert probe.onnx_import_error == ""
    assert probe.onnxruntime_version == "1.20.0"
    assert probe.onnxruntime_providers == [
        "CUDAExecutionProvider",
        "CPUExecutionProvider",
    ]
    assert probe.onnxruntime_import_error == ""


def test_the_export_libraries_are_not_imported_unless_the_probe_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _export_libraries(tmp_path / "stub", onnx=False, onnxruntime=False)
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap()

    assert probe.onnx_version == probe.onnx_import_error == ""
    assert probe.onnxruntime_version == probe.onnxruntime_import_error == ""
    assert probe.onnxruntime_providers == []


def test_a_library_that_does_not_import_is_reported_with_its_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _export_libraries(tmp_path / "stub", onnx=False)
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap(exported=True)

    assert probe.onnx_version == ""
    assert "ImportError: No module named onnx" in probe.onnx_import_error
    assert probe.onnxruntime_version == "1.20.0"


def test_a_probe_response_reads_the_export_fields_back() -> None:
    probe = SleapProbeResponse.model_validate(
        {
            "onnx_version": "1.17.0",
            "onnx_import_error": "",
            "onnxruntime_version": "1.20.0",
            "onnxruntime_providers": ["CPUExecutionProvider"],
            "onnxruntime_import_error": "",
        }
    )

    assert probe.onnx_version == "1.17.0"
    assert probe.onnxruntime_providers == ["CPUExecutionProvider"]
    assert SleapProbeResponse().onnxruntime_providers == []


@pytest.mark.parametrize(
    ("probe", "missing"),
    [
        (
            SleapProbeResponse(
                onnx_import_error="ModuleNotFoundError: No module named 'onnx'",
                onnxruntime_version="1.20.0",
            ),
            "onnx",
        ),
        (
            SleapProbeResponse(
                onnx_version="1.17.0",
                onnxruntime_import_error=(
                    "ModuleNotFoundError: No module named 'onnxruntime'"
                ),
            ),
            "onnxruntime",
        ),
    ],
    ids=["onnx", "onnxruntime"],
)
def test_a_missing_export_library_is_refused_with_the_extra_that_provides_it(
    probe: SleapProbeResponse, missing: str
) -> None:
    with pytest.raises(SleapNotFoundError) as caught:
        require_onnx_export(probe)

    message = str(caught.value)
    assert f"No module named '{missing}'" in message
    assert "sleap-nn[export]" in message


def test_both_export_libraries_are_accepted() -> None:
    require_onnx_export(
        SleapProbeResponse(onnx_version="1.17.0", onnxruntime_version="1.20.0")
    )


def test_an_environment_without_onnxruntime_cannot_run_an_export() -> None:
    probe = SleapProbeResponse(
        onnx_version="1.17.0",
        onnxruntime_import_error="ModuleNotFoundError: No module named 'onnxruntime'",
    )

    with pytest.raises(SleapNotFoundError) as caught:
        require_onnx_runtime(probe)

    message = str(caught.value)
    assert "No module named 'onnxruntime'" in message
    assert "sleap-nn[export]" in message


def test_running_an_export_needs_onnxruntime_and_not_onnx() -> None:
    require_onnx_runtime(SleapProbeResponse(onnxruntime_version="1.20.0"))


# --- TensorRT and the CUDA device ----------------------------------------------


def _tensorrt_libraries(
    directory: Path,
    *,
    tensorrt: bool = True,
    cuda: bool = True,
    fast_fp16: bool | None = True,
    builder_error: str = "",
) -> Path:
    """Write stand-in ``tensorrt`` and ``torch`` packages for the probe to import.

    The stand-in ``torch`` reports a device named after the
    ``CUDA_VISIBLE_DEVICES`` it was started under, so a test sees which card the
    probe ran on.
    """
    tensorrt_package = directory / "tensorrt"
    tensorrt_package.mkdir(parents=True)
    _ = (tensorrt_package / "__init__.py").write_text(
        "raise ImportError('No module named tensorrt')\n"
        if not tensorrt
        else (
            "__version__ = '11.0.1'\n"
            "class Logger:\n"
            "    WARNING = 1\n"
            "    def __init__(self, level):\n"
            "        self.level = level\n"
            "class Builder:\n"
            "    def __init__(self, logger):\n"
            + (
                f"        raise RuntimeError({builder_error!r})\n"
                if builder_error
                else "        pass\n"
                if fast_fp16 is None
                else f"        self.platform_has_fast_fp16 = {fast_fp16}\n"
            )
        ),
        encoding="utf-8",
    )
    torch_package = directory / "torch"
    torch_package.mkdir(parents=True)
    _ = (torch_package / "__init__.py").write_text(
        "import os\n"
        "class cuda:\n"
        "    @staticmethod\n"
        "    def is_available():\n"
        f"        return {cuda}\n"
        "    @staticmethod\n"
        "    def get_device_name():\n"
        "        return 'RTX Fake ' + os.environ.get('CUDA_VISIBLE_DEVICES', 'all')\n"
        "    @staticmethod\n"
        "    def get_device_capability():\n"
        "        return (8, 9)\n",
        encoding="utf-8",
    )
    return directory


def test_tensorrt_and_the_cuda_device_are_reported_when_the_probe_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _tensorrt_libraries(tmp_path / "stub")
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap(exported=True)

    assert probe.tensorrt_version == "11.0.1"
    assert probe.tensorrt_import_error == ""
    assert probe.tensorrt_fast_fp16 is True
    assert probe.cuda_device == "RTX Fake all (compute capability 8.9)"
    assert probe.cuda_device_error == ""


def test_the_device_is_the_one_the_overlay_selects(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _tensorrt_libraries(tmp_path / "stub")
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap(exported=True, env_overlay={"CUDA_VISIBLE_DEVICES": "3"})

    assert probe.cuda_device == "RTX Fake 3 (compute capability 8.9)"


def test_tensorrt_is_not_imported_unless_the_probe_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _tensorrt_libraries(tmp_path / "stub", tensorrt=False)
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap()

    assert probe.tensorrt_version == probe.tensorrt_import_error == ""
    assert probe.tensorrt_fast_fp16 is False


def test_the_cuda_device_is_reported_without_the_export_libraries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _tensorrt_libraries(tmp_path / "stub")
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap()

    assert probe.cuda_device == "RTX Fake all (compute capability 8.9)"
    assert probe.cuda_device_error == ""


def test_a_missing_cuda_device_is_reported_without_the_export_libraries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _tensorrt_libraries(tmp_path / "stub", cuda=False)
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap()

    assert probe.cuda_device == ""
    assert "no CUDA device is visible" in probe.cuda_device_error


def test_a_tensorrt_that_does_not_import_is_reported_with_its_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _tensorrt_libraries(tmp_path / "stub", tensorrt=False)
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap(exported=True)

    assert probe.tensorrt_version == ""
    assert "ImportError: No module named tensorrt" in probe.tensorrt_import_error
    assert probe.tensorrt_fast_fp16 is False
    assert probe.cuda_device != ""


def test_a_missing_cuda_device_is_reported_with_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _tensorrt_libraries(tmp_path / "stub", cuda=False)
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap(exported=True)

    assert probe.cuda_device == ""
    assert "no CUDA device is visible" in probe.cuda_device_error
    assert probe.tensorrt_version == "11.0.1"


def test_a_missing_fast_fp16_is_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _tensorrt_libraries(tmp_path / "stub", fast_fp16=False)
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap(exported=True)

    assert probe.tensorrt_version == "11.0.1"
    assert probe.tensorrt_fast_fp16 is False
    assert probe.tensorrt_fast_fp16_error == ""


def test_a_builder_without_the_fast_fp16_property_is_reported_with_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _tensorrt_libraries(tmp_path / "stub", fast_fp16=None)
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap(exported=True)

    assert probe.tensorrt_version == "11.0.1"
    assert probe.tensorrt_import_error == ""
    assert probe.tensorrt_fast_fp16 is False
    assert "platform_has_fast_fp16" in probe.tensorrt_fast_fp16_error
    assert "11.0.1" in probe.tensorrt_fast_fp16_error


def test_a_builder_that_fails_is_reported_with_its_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = _tensorrt_libraries(tmp_path / "stub", builder_error="no builder here")
    _ = install_fake_tool_python(
        monkeypatch, SLEAP_ENV, tmp_path / "bin", imports=imports
    )

    probe = probe_sleap(exported=True)

    assert probe.tensorrt_version == "11.0.1"
    assert probe.tensorrt_fast_fp16 is False
    assert "RuntimeError: no builder here" in probe.tensorrt_fast_fp16_error


def test_a_missing_tensorrt_is_refused_naming_the_extra_and_the_onnx_runtime() -> None:
    probe = SleapProbeResponse(
        tensorrt_import_error="ModuleNotFoundError: No module named 'tensorrt'",
        cuda_device="RTX Fake (compute capability 8.9)",
    )

    with pytest.raises(SleapNotFoundError) as caught:
        require_tensorrt(probe)

    message = str(caught.value)
    assert "No module named 'tensorrt'" in message
    assert "sleap-nn[export-gpu,tensorrt]" in message
    assert 'runtime="onnx"' in message


def test_no_visible_cuda_device_is_refused_naming_the_extra_and_the_onnx_runtime() -> (
    None
):
    probe = SleapProbeResponse(
        tensorrt_version="11.0.1",
        cuda_device_error="RuntimeError: no CUDA device is visible",
    )

    with pytest.raises(SleapNotFoundError) as caught:
        require_tensorrt(probe)

    message = str(caught.value)
    assert "no CUDA device is visible" in message
    assert "sleap-nn[export-gpu,tensorrt]" in message
    assert 'runtime="onnx"' in message


def test_a_missing_tensorrt_and_a_missing_device_are_both_named() -> None:
    with pytest.raises(SleapNotFoundError) as caught:
        require_tensorrt(SleapProbeResponse())

    message = str(caught.value)
    assert "tensorrt cannot be imported" in message
    assert "no CUDA device is visible" in message


def test_tensorrt_with_a_device_is_accepted() -> None:
    require_tensorrt(
        SleapProbeResponse(
            tensorrt_version="11.0.1", cuda_device="RTX Fake (compute capability 8.9)"
        )
    )


def test_a_device_without_fast_fp16_is_refused_naming_the_precision_to_set() -> None:
    probe = SleapProbeResponse(
        tensorrt_version="11.0.1",
        cuda_device="GTX Old (compute capability 6.1)",
        tensorrt_fast_fp16=False,
    )

    with pytest.raises(SleapNotFoundError) as caught:
        require_fast_fp16(probe)

    message = str(caught.value)
    assert "GTX Old (compute capability 6.1)" in message
    assert 'precision="fp32"' in message


def test_an_unreadable_fast_fp16_is_refused_naming_the_reason_and_not_the_device() -> (
    None
):
    probe = SleapProbeResponse(
        tensorrt_version="11.0.1",
        cuda_device="RTX Fake (compute capability 8.9)",
        tensorrt_fast_fp16_error="AttributeError: Builder has no platform_has_fast_fp16",
    )

    with pytest.raises(SleapNotFoundError) as caught:
        require_fast_fp16(probe)

    message = str(caught.value)
    assert "Builder has no platform_has_fast_fp16" in message
    assert "has no fast fp16" not in message
    assert "RTX Fake" not in message
    assert 'precision="fp32"' in message


def test_a_device_with_fast_fp16_is_accepted() -> None:
    require_fast_fp16(SleapProbeResponse(tensorrt_fast_fp16=True))


def test_tensorrt_11_with_sleap_nn_0_3_is_refused_naming_the_limit_and_the_wheel() -> (
    None
):
    probe = SleapProbeResponse(sleap_nn_version="0.3.5", tensorrt_version="11.0.1")

    with pytest.raises(SleapNotFoundError) as caught:
        require_engine_builder(probe)

    message = str(caught.value)
    assert "TensorRT 11.0.1" in message
    assert "sleap-nn 0.3.5" in message
    assert "below 0.4.0" in message
    assert "TensorRT 10 or earlier" in message
    assert "tensorrt 10.x wheel" in message


@pytest.mark.parametrize("version", ["10.9.0.34", "10.0.1", "8.6.1"])
def test_tensorrt_10_or_earlier_is_accepted_with_sleap_nn_0_3(version: str) -> None:
    require_engine_builder(
        SleapProbeResponse(sleap_nn_version="0.3.5", tensorrt_version=version)
    )


def test_tensorrt_11_is_not_refused_by_the_builder_check_for_sleap_nn_0_4() -> None:
    require_engine_builder(
        SleapProbeResponse(sleap_nn_version="0.4.0", tensorrt_version="11.0.1")
    )


def test_a_missing_tensorrt_is_left_to_the_import_check() -> None:
    require_engine_builder(SleapProbeResponse(sleap_nn_version="0.3.5"))
