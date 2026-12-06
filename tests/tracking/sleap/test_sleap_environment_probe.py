"""What the probe reports of the SLEAP environment's analysis export."""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.tracking.sleap.probe import (
    SleapProbeResponse,
    probe_sleap,
    require_analysis_export,
    require_onnx_export,
    require_onnx_runtime,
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
