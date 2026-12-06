"""The TensorRT engine of a SLEAP export, built once per machine and kept.

A TensorRT engine is specific to the GPU and the TensorRT version that built it,
so the portable ONNX export is what a model is stored as, and a ``tensorrt`` run
compiles it on the machine that runs it. The engine is cached outside every
dataset, under ``MOSAIC_SLEAP_ENGINE_CACHE`` or ``~/.cache/mosaic/sleap-engines``,
in one directory per key (:func:`engine_key`). It is placement: it enters no
identifier, and a run records its key, the TensorRT version and the GPU on each
index row.

**Two builds of one key can differ.** The builder chooses kernels by timing
them on the card, so identical hardware gives engines whose keypoints differ
within the engine's precision. One engine per key is reused by every run on its
host or cache root, and runs there agree. Across hosts and cache roots they can
differ, and the key, version and GPU on each row say which engine a run used.

**An engine is published by one rename.** :func:`ensure_engine` builds into
``<root>/<key>.partial-<attempt>/`` and moves it onto ``<root>/<key>`` with
``os.replace``. A builder that loses the race removes its staging directory, so
concurrent builders cost time and leave one complete entry. A directory without
``engine.json`` is not an entry and is rebuilt.

The build is a snippet run by the SLEAP interpreter that calls sleap-nn's
``export_to_tensorrt`` on a copy of ``model.onnx``. mosaic imports neither
sleap-nn, torch nor TensorRT.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from pydantic import BaseModel, ConfigDict

from mosaic.core.pipeline._utils import hash_params
from mosaic.tracking.common.sleap_export_files import (
    EXPORT_METADATA_FILENAME,
    MOSAIC_EXPORT_FILENAME,
    ONNX_MODEL_FILENAME,
)
from mosaic.tracking.sleap.exports import SleapExportSidecar
from mosaic.tracking.sleap.probe import SleapProbeResponse
from mosaic.tracking.sleap.run import (
    SleapPrecision,
    run_sleap_script,
    sleap_invocation,
)
from mosaic.core.pipeline.toolenv import missing_output_error
from mosaic.user_paths import user_path

__all__ = [
    "ENGINE_CACHE_VARIABLE",
    "ENGINE_FILENAME",
    "ENGINE_RECORD_FILENAME",
    "EngineShapes",
    "EngineTerms",
    "SleapEngine",
    "build_engine",
    "engine_cache_root",
    "engine_key",
    "engine_shapes",
    "engine_terms",
    "ensure_engine",
]

ENGINE_CACHE_VARIABLE: Final = "MOSAIC_SLEAP_ENGINE_CACHE"
"""The environment variable that names the engine cache."""

ENGINE_FILENAME: Final = "model.trt"
"""The engine that ``sleap-nn predict --runtime tensorrt`` loads."""

ENGINE_RECORD_FILENAME: Final = "engine.json"
"""What marks an engine directory complete, written last."""

_CROP_MODEL_TYPES: Final = frozenset(
    {"centered_instance", "single_instance", "embedding"}
)
"""The model types whose engine sees a crop, not the frame."""

_ENGINE_PRECISIONS: Final = ("fp32", "fp16")
"""The precisions a TensorRT engine is built at."""

_ENGINE_IDLE_FLOOR_SECONDS: Final = 3600.0
"""How long a build may print nothing at least. The builder times kernels
silently, and a large graph takes minutes."""


def engine_cache_root() -> Path:
    """The directory that holds the engines of this machine.

    ``MOSAIC_SLEAP_ENGINE_CACHE`` when set, else ``~/.cache/mosaic/sleap-engines``.
    """
    chosen = os.environ.get(ENGINE_CACHE_VARIABLE)
    if chosen:
        return user_path(chosen)
    return Path.home() / ".cache" / "mosaic" / "sleap-engines"


@dataclass(frozen=True, slots=True)
class EngineTerms:
    """Everything that makes one engine the engine of one run.

    Attributes:
        onnx_digest: The digest of the stored ``model.onnx``.
        input_height: The frame height the graph was traced at.
        input_width: The frame width the graph was traced at.
        input_scale: The input scale baked into the graph, or ``None``.
        peak_threshold: The peak threshold baked into the graph.
        max_instances: The instance cap baked into the graph.
        precision: The build precision.
        max_batch: The largest batch the engine accepts: the run's
            ``batch_size``.
        sleap_nn_version: The sleap-nn release that builds the engine.
        tensorrt_version: The TensorRT version that builds it.
        cuda_device: The name and compute capability of the card that builds and
            runs it, as the probe reports it under the run's device overlay.
    """

    onnx_digest: str
    input_height: int
    input_width: int
    input_scale: float | None
    peak_threshold: float
    max_instances: int
    precision: SleapPrecision
    max_batch: int
    sleap_nn_version: str
    tensorrt_version: str
    cuda_device: str


def engine_terms(
    sidecar: SleapExportSidecar,
    *,
    onnx_digest: str,
    precision: SleapPrecision,
    batch_size: int,
    probe: SleapProbeResponse,
) -> EngineTerms:
    """The terms of the engine that a run builds or reuses.

    The sidecar's run id and the exporter's release are provenance, not terms:
    two bare directories that hold one graph hold one engine.

    Args:
        sidecar: The export's sidecar, which holds the baked settings.
        onnx_digest: The digest of the export's ``model.onnx``.
        precision: The run's precision.
        batch_size: The run's ``batch_size``, the engine's largest batch.
        probe: The probe of the SLEAP environment under the run's overlay.
    """
    return EngineTerms(
        onnx_digest=onnx_digest,
        input_height=sidecar.input_height,
        input_width=sidecar.input_width,
        input_scale=sidecar.input_scale,
        peak_threshold=sidecar.peak_threshold,
        max_instances=sidecar.max_instances,
        precision=precision,
        max_batch=batch_size,
        sleap_nn_version=probe.sleap_nn_version,
        tensorrt_version=probe.tensorrt_version,
        cuda_device=probe.cuda_device,
    )


def engine_key(terms: EngineTerms) -> str:
    """The name of the cache entry of *terms*: a digest over every term."""
    return hash_params(asdict(terms))


@dataclass(frozen=True, slots=True)
class EngineShapes:
    """The optimization profile of an engine, as (batch, channels, height, width).

    Attributes:
        minimum: The smallest input the engine accepts.
        optimal: The input it is tuned for.
        maximum: The largest input it accepts.
    """

    minimum: tuple[int, int, int, int]
    optimal: tuple[int, int, int, int]
    maximum: tuple[int, int, int, int]


def engine_shapes(
    model_type: str,
    crop_size: tuple[int, int] | None,
    channels: int,
    height: int,
    width: int,
    batch: int,
) -> EngineShapes:
    """The profile that ``sleap-nn export --format tensorrt`` would build.

    A ``centered_instance``, ``single_instance`` or ``embedding`` export with a
    crop size sees crops: its minimum and optimal shapes are one crop, and its
    maximum is *batch* crops of twice the size. Every other export, a top-down
    bundle included, even when its metadata holds a crop size for its second
    stage, sees the frame: its optimal shape is one frame, its minimum half of
    one, and its maximum *batch* frames of twice the size.

    Args:
        model_type: The ``model_type`` of ``export_metadata.json``.
        crop_size: Its ``crop_size`` as (height, width), or ``None``.
        channels: Its ``input_channels``.
        height: The frame height the graph was traced at.
        width: The frame width the graph was traced at.
        batch: The largest batch the engine accepts.
    """
    if model_type in _CROP_MODEL_TYPES and crop_size is not None:
        crop_height, crop_width = crop_size
        crop = (1, channels, crop_height, crop_width)
        return EngineShapes(
            minimum=crop,
            optimal=crop,
            maximum=(batch, channels, crop_height * 2, crop_width * 2),
        )
    return EngineShapes(
        minimum=(1, channels, height // 2, width // 2),
        optimal=(1, channels, height, width),
        maximum=(batch, channels, height * 2, width * 2),
    )


@dataclass(frozen=True, slots=True)
class SleapEngine:
    """A built engine.

    Attributes:
        key: The cache key, :func:`engine_key` of its terms.
        directory: The cache entry, which ``sleap-nn predict`` takes as ``-m``.
    """

    key: str
    directory: Path


class _ExportMetadata(BaseModel):
    """The keys of ``export_metadata.json`` that fix an engine's profile."""

    model_config = ConfigDict(extra="ignore")

    model_type: str
    input_channels: int
    crop_size: tuple[int, int] | None = None


# Run by the SLEAP interpreter. Its only inputs are argv: the export directory,
# the staging directory to fill, and a JSON request holding the profile, the
# precision and the record to write. No path is interpolated into this source.
# The placeholder module is what export_to_tensorrt needs of a module on its
# ONNX route: eval(), and the device of its first parameter. The route reuses the
# model.onnx beside the engine and parses it, so the build reads no checkpoint.
# engine.json is written last, and the staging directory is published by mosaic.
_ENGINE_BUILD_SNIPPET: str = """
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from sleap_nn.export.exporters import export_to_tensorrt
from torch import nn

_export, _staging = Path(sys.argv[1]), Path(sys.argv[2])
_request = json.loads(sys.argv[3])
_shapes = {name: tuple(shape) for name, shape in _request["shapes"].items()}
_staging.mkdir(parents=True, exist_ok=True)
for _source in _export.iterdir():
    if _source.is_file() and _source.name not in _request["not_copied"]:
        shutil.copy2(_source, _staging / _source.name)


class _Placeholder(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, images):
        return images


export_to_tensorrt(
    _Placeholder().to("cuda"),
    _staging / _request["engine"],
    input_shape=_shapes["optimal"],
    input_dtype=torch.uint8,
    precision=_request["precision"],
    min_shape=_shapes["minimum"],
    opt_shape=_shapes["optimal"],
    max_shape=_shapes["maximum"],
    method="onnx",
    static_hw=False,
    verbose=True,
)
(_staging / _request["onnx"]).unlink()

_metadata_path = _staging / _request["metadata"]
_metadata = json.loads(_metadata_path.read_text(encoding="utf-8"))
_metadata["export_format"] = "tensorrt"
_metadata["precision"] = _request["precision"]
_metadata["max_batch_size"] = _shapes["maximum"][0]
_metadata_path.write_text(json.dumps(_metadata, indent=2, sort_keys=True), encoding="utf-8")

_record = {**_request["record"], "built_at": datetime.now(timezone.utc).isoformat()}
(_staging / _request["record_file"]).write_text(
    json.dumps(_record, indent=2, sort_keys=True), encoding="utf-8"
)
print("built", flush=True)
"""


def build_engine(
    export_dir: Path,
    staging: Path,
    terms: EngineTerms,
    shapes: EngineShapes,
    *,
    idle_timeout: float,
    max_runtime: float | None = None,
    env_overlay: Mapping[str, str] | None = None,
    sleap_conda_env: str | None = None,
    sleap_bin: Path | str | None = None,
    cancel_check: Callable[[], bool] | None = None,
    on_activity: Callable[[str], None] | None = None,
) -> None:
    """Fill *staging* with the engine of the export *export_dir*.

    The SLEAP interpreter copies the export's files, calls sleap-nn's
    ``export_to_tensorrt`` on the copy of ``model.onnx``, deletes that copy, sets
    ``export_format``, ``precision`` and ``max_batch_size`` in the copied
    ``export_metadata.json`` as the sleap-nn CLI sets them for its TensorRT
    output, and writes ``engine.json`` last. The sidecar stays behind.

    Args:
        export_dir: The export directory, read and not changed.
        staging: The directory to fill. It may not exist.
        terms: The key's terms, written to ``engine.json``.
        shapes: The optimization profile.
        idle_timeout: Kill the build after this many seconds with no output.
        max_runtime: Optional absolute wall-clock ceiling.
        env_overlay: Variables laid over the environment, which select the card.
        sleap_conda_env: Run SLEAP inside this conda env.
        sleap_bin: Path to a SLEAP console script.
        cancel_check: Polled while the build runs.
        on_activity: Called with each line of either output stream.

    Raises:
        SleapNotFoundError: No SLEAP install could be located.
        SleapError: The build exited non-zero.
        FileNotFoundError: It exited cleanly and wrote no ``engine.json``.
    """
    request = {
        "shapes": {
            "minimum": shapes.minimum,
            "optimal": shapes.optimal,
            "maximum": shapes.maximum,
        },
        "precision": terms.precision,
        "engine": ENGINE_FILENAME,
        "onnx": ONNX_MODEL_FILENAME,
        "metadata": EXPORT_METADATA_FILENAME,
        "record_file": ENGINE_RECORD_FILENAME,
        "not_copied": [MOSAIC_EXPORT_FILENAME],
        "record": {"key": engine_key(terms), "terms": asdict(terms)},
    }
    stdout, stderr = run_sleap_script(
        sleap_invocation(
            "python", sleap_conda_env=sleap_conda_env, sleap_bin=sleap_bin
        ),
        [
            "-c",
            _ENGINE_BUILD_SNIPPET,
            str(export_dir),
            str(staging),
            json.dumps(request),
        ],
        idle_timeout=max(idle_timeout, _ENGINE_IDLE_FLOOR_SECONDS),
        max_runtime=max_runtime,
        cancel_check=cancel_check,
        on_activity=on_activity,
        env_overlay=env_overlay,
    )
    record = staging / ENGINE_RECORD_FILENAME
    if not record.is_file():
        raise missing_output_error("SLEAP", record, stdout, stderr)


def ensure_engine(
    export_dir: Path,
    terms: EngineTerms,
    *,
    attempt: str,
    idle_timeout: float,
    max_runtime: float | None = None,
    env_overlay: Mapping[str, str] | None = None,
    sleap_conda_env: str | None = None,
    sleap_bin: Path | str | None = None,
    cancel_check: Callable[[], bool] | None = None,
    on_activity: Callable[[str], None] | None = None,
) -> SleapEngine:
    """The engine of the export *export_dir* for *terms*, built when it is absent.

    A published entry is reused. Otherwise the engine is built into a staging
    directory of this *attempt* and published by one rename, and a staging
    directory that loses the race to another builder is removed. An entry
    without ``engine.json`` is removed and rebuilt. A failed or cancelled build
    leaves no staging directory behind.

    Args:
        export_dir: The export directory, with ``export_metadata.json``,
            ``model.onnx`` and the sidecar.
        terms: The key's terms.
        attempt: What names this builder's staging directory, so two builders of
            one key never share one. The run's execution id.
        idle_timeout: Kill the build after this many seconds with no output,
            raised to a floor that a silent kernel search needs.
        max_runtime: Optional absolute wall-clock ceiling.
        env_overlay: Variables laid over the environment, which select the card.
        sleap_conda_env: Run SLEAP inside this conda env.
        sleap_bin: Path to a SLEAP console script.
        cancel_check: Polled while the build runs.
        on_activity: Called with each line of either output stream.

    Returns:
        The engine's key and its cache directory.

    Raises:
        ValueError: *terms* name a precision that an engine is not built at, or
            ``export_metadata.json`` is not an export's.
        SleapNotFoundError: No SLEAP install could be located.
        SleapError: The build exited non-zero.
    """
    if terms.precision not in _ENGINE_PRECISIONS:
        msg = (
            f"an engine is built at {' or '.join(_ENGINE_PRECISIONS)}, not "
            f"{terms.precision!r}"
        )
        raise ValueError(msg)
    key = engine_key(terms)
    root = engine_cache_root()
    final = root / key
    if (final / ENGINE_RECORD_FILENAME).is_file():
        return SleapEngine(key=key, directory=final)
    root.mkdir(parents=True, exist_ok=True)
    if final.exists() and not (final / ENGINE_RECORD_FILENAME).is_file():
        # Not an entry, so it is moved aside by one rename and then removed.
        discarded = root / f"{key}.discard-{attempt}"
        with contextlib.suppress(FileNotFoundError):
            os.replace(final, discarded)
        shutil.rmtree(discarded, ignore_errors=True)

    metadata = _ExportMetadata.model_validate_json(
        (export_dir / EXPORT_METADATA_FILENAME).read_text(encoding="utf-8")
    )
    shapes = engine_shapes(
        metadata.model_type,
        metadata.crop_size,
        metadata.input_channels,
        terms.input_height,
        terms.input_width,
        terms.max_batch,
    )
    staging = root / f"{key}.partial-{attempt}"
    try:
        build_engine(
            export_dir,
            staging,
            terms,
            shapes,
            idle_timeout=idle_timeout,
            max_runtime=max_runtime,
            env_overlay=env_overlay,
            sleap_conda_env=sleap_conda_env,
            sleap_bin=sleap_bin,
            cancel_check=cancel_check,
            on_activity=on_activity,
        )
        try:
            os.replace(staging, final)
        except OSError:
            if not (final / ENGINE_RECORD_FILENAME).is_file():
                raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return SleapEngine(key=key, directory=final)
