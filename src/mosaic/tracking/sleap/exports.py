"""A SLEAP model stored as ONNX, and the sidecar that says how it was made.

``sleap-nn export`` traces a model into one ONNX graph that bakes in settings
which an inference run would otherwise choose: the peak threshold, the instance
cap and the input scale. sleap-nn 0.3.5 records none of them for a pose model, and
not the frame size it traced at either, so ``export-sleap`` writes
``mosaic_export.json`` beside ``export_metadata.json``
(:class:`SleapExportSidecar`). A copy of the directory keeps it, and an inference
run reads the traced size and the baked settings from it, for a registered export
and for a bare one.

:func:`run_sleap_export` is the one function that runs ``sleap-nn export``. Its
argv comes from :func:`sleap_export_argv`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, ConfigDict, ValidationError

from mosaic.core.strict_model import StrictModel, located
from mosaic.tracking.common.sleap_export_files import (
    EXPORT_METADATA_FILENAME,
    MOSAIC_EXPORT_FILENAME,
    ONNX_MODEL_FILENAME,
    SIDECAR_REMEDY,
)
from mosaic.tracking.sleap.run import (
    SLEAP_NN_SCRIPT,
    run_sleap_script,
    sleap_invocation,
)
from mosaic.tracking.sleap.stride import (
    InputKind,
    ScaledInput,
    require_stride_aligned_inputs,
    scaled_input_of_config,
    training_config_in,
)
from mosaic.core.pipeline.toolenv import missing_output_error

if TYPE_CHECKING:
    from mosaic.tracking.common.scope import TrackerWorkItem

__all__ = [
    "EXPORT_DIRECTORY",
    "SleapExportMetadata",
    "SleapExportSidecar",
    "read_export_metadata",
    "read_export_sidecar",
    "require_export_frame_size",
    "require_export_settings",
    "require_export_stride_alignment",
    "run_sleap_export",
    "sleap_export_argv",
    "write_export_sidecar",
]

EXPORT_DIRECTORY: Final = "export"
"""The directory under a run root that sleap-nn exports into."""

_SLEAP_EXPORT_SUBCOMMAND: Final = "export"
_ONNX_FORMAT: Final = "onnx"


class SleapExportSidecar(StrictModel):
    """What an export was traced and baked with.

    Provenance for a copy of the directory, and the input of an inference run:
    the run refuses frames of another size than the graph was traced at.

    Attributes:
        input_height: The frame height the graph was traced at.
        input_width: The frame width the graph was traced at.
        input_scale: The input scale baked into the graph, ``None`` when the
            graph keeps each model's trained scale.
        peak_threshold: The peak threshold baked into the graph.
        max_instances: The instance cap baked into the graph.
        run_id: The ``export-sleap`` run that wrote the directory.
        sleap_nn_version: The sleap-nn release that exported it.
    """

    input_height: int
    input_width: int
    input_scale: float | None
    peak_threshold: float
    max_instances: int
    run_id: str
    sleap_nn_version: str


class SleapExportMetadata(BaseModel):
    """The keys of ``export_metadata.json`` that mosaic reads.

    Attributes:
        model_type: The model type of the export, ``topdown`` for a pair.
        input_channels: The channels of the graph's input.
        crop_size: The crop of a top-down or centered-instance export as
            ``(height, width)``, which records a ``--crop-size`` override.
    """

    model_config = ConfigDict(extra="ignore")

    model_type: str
    input_channels: int
    crop_size: tuple[int, int] | None = None


def read_export_metadata(directory: Path) -> SleapExportMetadata:
    """Read the keys of the ``export_metadata.json`` of the export *directory*.

    Raises:
        ValueError: The file is not an export's metadata. The message names the
            file and the fields that are wrong.
        FileNotFoundError: *directory* holds no ``export_metadata.json``.
    """
    path = directory / EXPORT_METADATA_FILENAME
    try:
        return SleapExportMetadata.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        msg = f"{path} is not the metadata of a sleap-nn export: {located(exc)}"
        raise ValueError(msg) from exc


def write_export_sidecar(directory: Path, sidecar: SleapExportSidecar) -> Path:
    """Write *sidecar* into the export *directory*, and return its path."""
    path = directory / MOSAIC_EXPORT_FILENAME
    _ = path.write_text(sidecar.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def read_export_sidecar(directory: Path) -> SleapExportSidecar:
    """Read the sidecar of the export *directory*.

    Raises:
        FileNotFoundError: *directory* holds no ``mosaic_export.json``. The
            message names ``export-sleap`` as the way to make an export that does.
        ValueError: The file is not a sidecar. The message names the file and the
            fields that are wrong.
    """
    path = directory / MOSAIC_EXPORT_FILENAME
    if not path.is_file():
        msg = (
            f"The export directory {directory} holds no {MOSAIC_EXPORT_FILENAME}. "
            f"{SIDECAR_REMEDY}"
        )
        raise FileNotFoundError(msg)
    try:
        return SleapExportSidecar.model_validate_json(path.read_text(encoding="utf-8"))
    except ValidationError as exc:
        msg = f"{path} is not an export-sleap sidecar: {located(exc)}"
        raise ValueError(msg) from exc


def require_export_settings(
    sidecar: SleapExportSidecar, *, peak_threshold: float, max_instances: int | None
) -> None:
    """Refuse inference settings that the graph of an export bakes in otherwise.

    ``sleap-nn predict --runtime onnx`` ignores the peak threshold and the
    instance cap it is given and uses the values of the export, so a run that
    states others would carry params that name a computation it did not do.

    Args:
        sidecar: The export's sidecar.
        peak_threshold: The run's peak threshold, which must equal the export's.
        max_instances: The run's instance cap, which may not exceed the export's.
            ``None`` takes the export's.

    Raises:
        ValueError: A setting differs. The message names the run's value, the
            export's and the field to change.
    """
    if peak_threshold != sidecar.peak_threshold:
        msg = (
            f"peak_threshold={peak_threshold} differs from the export's "
            f"{sidecar.peak_threshold}, which is baked into its graph. Set "
            f"peak_threshold={sidecar.peak_threshold}, or export again with "
            "the threshold you want."
        )
        raise ValueError(msg)
    if max_instances is not None and max_instances > sidecar.max_instances:
        msg = (
            f"max_instances={max_instances} exceeds the export's "
            f"{sidecar.max_instances}, the most instances its graph returns per "
            f"frame. Set max_instances to {sidecar.max_instances} or less, or "
            "export again with a higher cap."
        )
        raise ValueError(msg)


def require_export_frame_size(
    items: Sequence[TrackerWorkItem], sidecar: SleapExportSidecar
) -> None:
    """Refuse entries whose frames are not the size that the export was traced at.

    An exported graph takes frames of the traced height and width. The size is
    the one of the file that the run reads: the entry's media, or its media
    variant, in display orientation.

    Args:
        items: The entries that the run reads.
        sidecar: The export's sidecar, which holds the traced size.

    Raises:
        ValueError: An entry has frames of another size, or no recorded frame
            size to compare. The message names every such entry and the size of
            the export.
    """
    from mosaic.core.media.video_io import facts_to_video_metadata

    traced = f"{sidecar.input_width}x{sidecar.input_height}"
    other: list[str] = []
    unrecorded: list[str] = []
    for item in items:
        facts = item.facts
        if facts is None:
            unrecorded.append(item.key)
            continue
        size = facts_to_video_metadata(item.video_path, facts)
        if (size.width, size.height) != (sidecar.input_width, sidecar.input_height):
            other.append(f"{item.key} ({size.width}x{size.height})")
    problems: list[str] = []
    if other:
        problems.append(
            f"The export was traced at {traced}, and these entries have frames of "
            f"another size: {', '.join(other)}."
        )
    if unrecorded:
        problems.append(
            f"These entries have no recorded frame size to compare with the "
            f"export's {traced}: {', '.join(unrecorded)}."
        )
    if not problems:
        return
    problems.append(
        "Export again with input_height and input_width set to the size of the "
        "media that the run reads."
    )
    raise ValueError(" ".join(problems))


def require_export_stride_alignment(
    directory: Path, sidecar: SleapExportSidecar
) -> None:
    """Refuse an export whose scaled input is not a multiple of its model's stride.

    sleap-nn releases below 0.4 do not pad an exported input to the stride, so the
    keypoints of such an export are scaled along the misaligned axis. The release
    that made the graph decides, from the sidecar, and not the one that runs it: an
    export made outside mosaic by another release carries its own. The strides and
    scales come from the training configs that sleap-nn copied into *directory*,
    and the crop of a top-down export from ``export_metadata.json``, which records
    the crop it was exported with. An export that holds no config is left to its
    release.

    Args:
        directory: The export directory.
        sidecar: Its sidecar, which holds the traced size, the scale baked in and
            the release that exported it.

    Raises:
        ValueError: A scaled size is not a multiple of the stride. The message
            names the model, the dimension, the scaled size and the stride.
    """
    frame = (sidecar.input_height, sidecar.input_width)
    stages: tuple[tuple[str, InputKind, str, tuple[int, int] | None], ...]
    if training_config_in(directory, "centroid") is not None:
        stages = (
            ("centroid", "frame", "the centroid model of the export", frame),
            (
                "centered_instance",
                "crop",
                "the centered_instance model of the export",
                read_export_metadata(directory).crop_size,
            ),
        )
    else:
        stages = (("", "frame", "the model of the export", frame),)
    inputs: list[ScaledInput] = []
    for label, kind, name, size in stages:
        config = training_config_in(directory, label)
        if config is None or size is None:
            continue
        scaled = scaled_input_of_config(
            config, name=name, kind=kind, size=size, input_scale=sidecar.input_scale
        )
        if scaled is not None:
            inputs.append(scaled)
    require_stride_aligned_inputs(inputs, sleap_nn_version=sidecar.sleap_nn_version)


def sleap_export_argv(
    model_paths: Sequence[Path],
    export_dir: Path,
    *,
    peak_threshold: float,
    max_instances: int,
    input_height: int,
    input_width: int,
    input_scale: float | None,
) -> list[str]:
    """The ``sleap-nn`` argv that exports *model_paths* to ONNX in *export_dir*.

    ``--verify`` stays at sleap-nn's default, on, so an export whose output
    differs from PyTorch fails in sleap-nn. ``--device`` stays at its default
    too: the graph holds no device.

    Args:
        model_paths: One model directory, or a top-down pair, centroid first.
        export_dir: Where sleap-nn writes the graph and its metadata.
        peak_threshold: Baked into the graph as the minimum peak confidence.
        max_instances: Baked into the graph as the instance cap.
        input_height: The frame height to trace at.
        input_width: The frame width to trace at.
        input_scale: Overrides the trained scale of every stage, or ``None`` to
            keep each stage's own.

    Returns:
        The argv after the executable, starting with ``export``.
    """
    argv = [
        _SLEAP_EXPORT_SUBCOMMAND,
        *(str(path) for path in model_paths),
        "-o",
        str(export_dir),
        "--format",
        _ONNX_FORMAT,
        "--peak-threshold",
        str(peak_threshold),
        "--max-instances",
        str(max_instances),
        "--input-height",
        str(input_height),
        "--input-width",
        str(input_width),
    ]
    if input_scale is not None:
        argv.extend(["--input-scale", str(input_scale)])
    return argv


def run_sleap_export(
    model_paths: Sequence[Path],
    export_dir: Path,
    *,
    peak_threshold: float,
    max_instances: int,
    input_height: int,
    input_width: int,
    input_scale: float | None,
    idle_timeout: float,
    max_runtime: float | None = None,
    sleap_conda_env: str | None = None,
    sleap_bin: Path | str | None = None,
    cancel_check: Callable[[], bool] | None = None,
    on_activity: Callable[[str], None] | None = None,
) -> Path:
    """Run ``sleap-nn export`` on *model_paths*, writing an ONNX model.

    The one function that runs it. The argv comes from :func:`sleap_export_argv`.

    Args:
        model_paths: One model directory, or a top-down pair, centroid first.
        export_dir: Where sleap-nn writes ``model.onnx`` and
            ``export_metadata.json``.
        peak_threshold: Baked into the graph as the minimum peak confidence.
        max_instances: Baked into the graph as the instance cap.
        input_height: The frame height to trace at.
        input_width: The frame width to trace at.
        input_scale: Overrides the trained scale of every stage, or ``None``.
        idle_timeout: Kill the subprocess after this many seconds with no output.
        max_runtime: Optional absolute wall-clock ceiling.
        sleap_conda_env: Run SLEAP inside this conda env (overrides
            ``MOSAIC_SLEAP_CONDA_ENV``).
        sleap_bin: Path to a SLEAP console script (overrides
            ``MOSAIC_SLEAP_BIN``).
        cancel_check: Polled while sleap-nn runs.
        on_activity: Called with each line of either output stream.

    Returns:
        *export_dir*.

    Raises:
        SleapNotFoundError: No SLEAP install could be located.
        SleapError: sleap-nn exited non-zero.
        FileNotFoundError: It exited cleanly and wrote no model or no metadata.
    """
    argv = sleap_export_argv(
        model_paths,
        export_dir,
        peak_threshold=peak_threshold,
        max_instances=max_instances,
        input_height=input_height,
        input_width=input_width,
        input_scale=input_scale,
    )
    stdout, stderr = run_sleap_script(
        sleap_invocation(
            SLEAP_NN_SCRIPT, sleap_conda_env=sleap_conda_env, sleap_bin=sleap_bin
        ),
        argv,
        idle_timeout=idle_timeout,
        max_runtime=max_runtime,
        cancel_check=cancel_check,
        on_activity=on_activity,
    )
    for name in (ONNX_MODEL_FILENAME, EXPORT_METADATA_FILENAME):
        if not (export_dir / name).is_file():
            raise missing_output_error("SLEAP", export_dir / name, stdout, stderr)
    return export_dir
