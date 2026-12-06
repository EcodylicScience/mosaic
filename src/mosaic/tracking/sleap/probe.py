"""Asking a SLEAP environment what it holds, before a run pays for it.

Three questions a run cannot answer for itself, and each of them looks like
success until hours later.

**Is the trainer actually installed?** ``pip install sleap`` without the ``nn``
extra puts SLEAP's console scripts on ``$PATH`` anyway: they belong to the
``sleap`` distribution itself, while ``sleap_nn`` arrives only through
``sleap[nn]`` and its CUDA variants. So mosaic's location ladder finds the tool,
launches it, and the subprocess dies with ``ModuleNotFoundError: No module named
'sleap_nn'``. A script-presence test cannot tell the two installs apart, which
is the whole reason this exists.

**Do the labels carry identity?** The ``multi_class_`` heads classify identity,
so a ``.slp`` whose instances have no track trains one of them against no
classes at all. That run succeeds, writes a loadable model and registers a row,
and the model learned nothing.

**Can the environment write the analysis export?** A tracker run exports each
entry's predictions through ``sleap_io.save_analysis_h5`` after its inference.
An environment whose sleap-io lacks that function runs the inference, which is
the expensive part, and fails at the export.

**The probe reports; every refusal is mosaic's.** Nothing here raises on a
finding, so :func:`require_sleap_nn` and :func:`require_identity_labels` are
testable against a hand-built response with no SLEAP installed at all. That is
the arrangement
:class:`~mosaic.tracking.external.runner.ultralytics_protocol.ProbeResponse`
already states, for the same reason.

**The snippet takes only argv**, so no path is interpolated into its source and
mosaic never imports ``sleap_io`` or ``sleap_nn``. The answer comes back as a
file rather than as parsed stdout, which is how ``write_slp`` publishes its
result too.
"""

from __future__ import annotations

import json
import logging
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Final

from pydantic import BaseModel, Field

from mosaic.core.pipeline.subprocess_util import command_summary, run_supervised
from mosaic.core.pipeline.toolenv import (
    PROBE_DEADLINE_FLOOR_SECONDS,
    missing_output_error,
    subprocess_env,
    tool_invocation,
)
from mosaic.tracking.common.release import release_numbers
from mosaic.tracking.sleap.run import (
    SLEAP_ENV,
    SleapError,
    SleapNotFoundError,
)
from mosaic.tracking.sleap.version import SLEAP_NN_BELOW

if TYPE_CHECKING:
    from mosaic.tracking.sleap.training import EmbeddingPositiveScope

logger = logging.getLogger(__name__)

__all__ = [
    "SleapProbeResponse",
    "probe_sleap",
    "require_analysis_export",
    "require_engine_builder",
    "require_embedding_labels",
    "require_fast_fp16",
    "require_identity_labels",
    "require_onnx_export",
    "require_onnx_runtime",
    "require_sleap_nn",
    "require_tensorrt",
]

SLEAP_NN_BOOTSTRAP: str = (
    "sleap-nn ships as an extra, not with the base distribution: install "
    "'sleap[nn]' (or a CUDA variant such as 'sleap[nn-cuda128]') into the "
    "environment MOSAIC_SLEAP_CONDA_ENV / MOSAIC_SLEAP_BIN names."
)
"""How to turn an environment that cannot train into one that can."""

SLEAP_IO_BOOTSTRAP: str = (
    "install a release of sleap-io that provides it ('pip install -U "
    "sleap-io'), or 'sleap[nn]', whose sleap-io does, into the environment "
    "MOSAIC_SLEAP_CONDA_ENV / MOSAIC_SLEAP_BIN names."
)
"""How to turn an environment that cannot export into one that can."""

SLEAP_EXPORT_BOOTSTRAP: str = (
    "install the export extra of sleap-nn ('pip install \"sleap-nn[export]\"') "
    "into the environment MOSAIC_SLEAP_CONDA_ENV / MOSAIC_SLEAP_BIN names."
)
"""How to turn an environment that cannot store a model as ONNX into one that can."""

SLEAP_TENSORRT_BOOTSTRAP: str = (
    "install the TensorRT extras of sleap-nn ('pip install "
    '"sleap-nn[export-gpu,tensorrt]"\') into the environment '
    "MOSAIC_SLEAP_CONDA_ENV / MOSAIC_SLEAP_BIN names, on a machine with an NVIDIA "
    'GPU, or run the export with runtime="onnx".'
)
"""How to turn an environment that cannot build a TensorRT engine into one that can."""

_TENSORRT_BUILDER_BELOW: Final = 11
"""The first TensorRT major release that the builder of sleap-nn below 0.4 refuses."""

# Run by the SLEAP interpreter. Its only inputs are argv -- the labels file, or
# an empty string for none, where to write the answer, and whether to look for
# the export libraries -- so no path is ever interpolated into this source. It
# reports and never refuses: an import that fails and a labels file that will not
# load are both findings, written out for mosaic to decide about.
_PROBE_SNIPPET: str = """
import json
import sys

_labels_path, _out, _exported = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
_found = {
    "has_sleap_nn": False,
    "sleap_nn_version": "",
    "sleap_nn_import_error": "",
    "sleap_io_version": "",
    "has_analysis_export": False,
    "analysis_export_error": "",
    "n_labeled_frames": 0,
    "n_tracks": 0,
    "labels_load_error": "",
    "onnx_version": "",
    "onnx_import_error": "",
    "onnxruntime_version": "",
    "onnxruntime_providers": [],
    "onnxruntime_import_error": "",
    "tensorrt_version": "",
    "tensorrt_import_error": "",
    "tensorrt_fast_fp16": False,
    "tensorrt_fast_fp16_error": "",
    "cuda_device": "",
    "cuda_device_error": "",
}

try:
    import sleap_nn

    _found["has_sleap_nn"] = True
    _found["sleap_nn_version"] = str(getattr(sleap_nn, "__version__", ""))
except Exception as exc:
    _found["sleap_nn_import_error"] = f"{type(exc).__name__}: {exc}"

_sleap_io = None
try:
    import sleap_io as _sleap_io

    _found["sleap_io_version"] = str(getattr(_sleap_io, "__version__", ""))
    if callable(getattr(_sleap_io, "save_analysis_h5", None)):
        _found["has_analysis_export"] = True
    else:
        _found["analysis_export_error"] = "sleap_io has no save_analysis_h5"
except Exception as exc:
    _found["analysis_export_error"] = f"{type(exc).__name__}: {exc}"

if _exported:
    try:
        import onnx

        _found["onnx_version"] = str(getattr(onnx, "__version__", "unknown"))
    except Exception as exc:
        _found["onnx_import_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import onnxruntime

        _found["onnxruntime_version"] = str(
            getattr(onnxruntime, "__version__", "unknown")
        )
        _found["onnxruntime_providers"] = list(onnxruntime.get_available_providers())
    except Exception as exc:
        _found["onnxruntime_import_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import tensorrt

        _found["tensorrt_version"] = str(getattr(tensorrt, "__version__", "unknown"))
    except Exception as exc:
        _found["tensorrt_import_error"] = f"{type(exc).__name__}: {exc}"
    else:
        try:
            _builder = tensorrt.Builder(tensorrt.Logger(tensorrt.Logger.WARNING))
            if hasattr(_builder, "platform_has_fast_fp16"):
                _found["tensorrt_fast_fp16"] = bool(_builder.platform_has_fast_fp16)
            else:
                _found["tensorrt_fast_fp16_error"] = (
                    "AttributeError: the TensorRT "
                    f"{_found['tensorrt_version']} Builder has no "
                    "platform_has_fast_fp16"
                )
        except Exception as exc:
            _found["tensorrt_fast_fp16_error"] = f"{type(exc).__name__}: {exc}"
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("no CUDA device is visible")
        _major, _minor = torch.cuda.get_device_capability()
        _found["cuda_device"] = (
            f"{torch.cuda.get_device_name()} (compute capability {_major}.{_minor})"
        )
    except Exception as exc:
        _found["cuda_device_error"] = f"{type(exc).__name__}: {exc}"

if _labels_path:
    try:
        if _sleap_io is None:
            raise ImportError(_found["analysis_export_error"])
        _labels = _sleap_io.load_slp(_labels_path)
        _found["n_labeled_frames"] = len(_labels.labeled_frames)
        _found["n_tracks"] = len(_labels.tracks)
    except Exception as exc:
        _found["labels_load_error"] = f"{type(exc).__name__}: {exc}"

with open(_out, "w", encoding="utf-8") as _fh:
    json.dump(_found, _fh)
print("probed")
"""


class SleapProbeResponse(BaseModel):
    """What a SLEAP environment holds. Findings only; every refusal is mosaic's.

    Attributes:
        has_sleap_nn: Whether ``import sleap_nn`` succeeded, which is what
            separates a ``sleap`` install from a ``sleap[nn]`` one.
        sleap_nn_version: The installed sleap-nn's version, empty when it did
            not import.
        sleap_nn_import_error: Why it did not import, empty when it did. A
            missing extra and a broken torch read the same at the console
            script and differently here.
        sleap_io_version: The installed sleap-io's version, empty when it did
            not import.
        has_analysis_export: Whether ``import sleap_io`` succeeded and holds
            ``save_analysis_h5``, the call that writes a tracker run's analysis
            export.
        analysis_export_error: Why the export is not available, empty when it
            is.
        n_labeled_frames: Labeled frames in the probed file.
        n_tracks: Distinct tracks in the probed file. Zero means no instance
            carries identity, which is what the ``multi_class_`` heads need.
        labels_load_error: Why the labels would not load, empty when they did
            or when none was probed.
        onnx_version: The installed ONNX version, empty when it did not import
            or the probe was not asked for the export libraries.
        onnx_import_error: Why ONNX did not import, empty when it did or was not
            asked for.
        onnxruntime_version: The installed ONNX Runtime version, empty as
            *onnx_version* is.
        onnxruntime_providers: The execution providers that ONNX Runtime
            reports, in its order of preference.
        onnxruntime_import_error: Why ONNX Runtime did not import, empty when
            it did or was not asked for.
        tensorrt_version: The installed TensorRT version, empty when it did not
            import or the probe was not asked for the export libraries.
        tensorrt_import_error: Why TensorRT did not import, empty when it did or
            was not asked for.
        tensorrt_fast_fp16: Whether the current device has fast fp16
            (``Builder.platform_has_fast_fp16``). A TensorRT build at ``fp16``
            without it would build ``fp32``. False also where the answer could
            not be read, which :attr:`tensorrt_fast_fp16_error` then explains.
        tensorrt_fast_fp16_error: Why the property could not be read: the
            builder failed to construct, or this TensorRT release's builder has no
            ``platform_has_fast_fp16``. Empty when it was read, false included, or
            the probe was not asked for.
        cuda_device: The name and compute capability of the current CUDA device
            under the probe's environment overlay, such as ``NVIDIA RTX 2000 Ada
            Generation (compute capability 8.9)``. Empty when none is visible or
            the probe was not asked for the export libraries.
        cuda_device_error: Why no CUDA device was reported, empty when one was or
            the probe was not asked for.
    """

    has_sleap_nn: bool = False
    sleap_nn_version: str = ""
    sleap_nn_import_error: str = ""
    sleap_io_version: str = ""
    has_analysis_export: bool = False
    analysis_export_error: str = ""
    n_labeled_frames: int = 0
    n_tracks: int = 0
    labels_load_error: str = ""
    onnx_version: str = ""
    onnx_import_error: str = ""
    onnxruntime_version: str = ""
    onnxruntime_providers: list[str] = Field(default_factory=list[str])
    onnxruntime_import_error: str = ""
    tensorrt_version: str = ""
    tensorrt_import_error: str = ""
    tensorrt_fast_fp16: bool = False
    tensorrt_fast_fp16_error: str = ""
    cuda_device: str = ""
    cuda_device_error: str = ""


def probe_sleap(
    labels_path: Path | str | None = None,
    *,
    idle_timeout: float = PROBE_DEADLINE_FLOOR_SECONDS,
    max_runtime: float | None = None,
    sleap_conda_env: str | None = None,
    sleap_bin: str | Path | None = None,
    exported: bool = False,
    env_overlay: Mapping[str, str] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> SleapProbeResponse:
    """What the located SLEAP environment holds, and what *labels_path* carries.

    One subprocess answers both, because both cost the same launch and the
    caller that asks one always wants the other. Against a training run of
    hours, a cold import is the right price for not starting one that cannot
    finish.

    The request and the answer live in a temporary directory: this runs before
    a run root exists, and nothing reads either file afterwards.

    Args:
        labels_path: A ``.slp`` to report on, or ``None`` to ask about the
            environment alone.
        idle_timeout: Kill the subprocess after this long with no output.
            Floored at :data:`~mosaic.core.pipeline.toolenv.PROBE_DEADLINE_FLOOR_SECONDS`,
            because a probe prints nothing between spawn and answer.
        max_runtime: Optional absolute ceiling.
        sleap_conda_env: Run in this conda env, overriding the environment.
        sleap_bin: A SLEAP console script naming the install, overriding the
            environment.
        exported: Also report whether ONNX, ONNX Runtime and TensorRT import and
            which CUDA device is current, which a run that stores or runs an
            exported model needs. Off by default, because the imports cost
            seconds that a run of checkpoints does not need.
        env_overlay: Variables laid over the subprocess environment. A
            ``tensorrt`` run passes the ``CUDA_VISIBLE_DEVICES`` that the build
            and the run use, so the probe reports the card that will run.
        cancel_check: Polled while the subprocess runs.

    Returns:
        What was found, with nothing refused.

    Raises:
        SleapNotFoundError: No SLEAP install could be located.
        SleapError: The probe itself exited non-zero.
        FileNotFoundError: It exited cleanly and wrote no answer.
    """
    invocation = tool_invocation(
        SLEAP_ENV.placed(conda_env=sleap_conda_env, bin_path=sleap_bin),
        executable="python",
    )
    with tempfile.TemporaryDirectory(prefix="mosaic-sleap-probe-") as scratch:
        response_path = Path(scratch) / "probe-response.json"
        cmd = [
            *invocation,
            "-c",
            _PROBE_SNIPPET,
            str(labels_path) if labels_path is not None else "",
            str(response_path),
            "1" if exported else "0",
        ]
        logger.info("Running: %s", command_summary(cmd, SleapError.head))
        stdout, stderr, returncode = run_supervised(
            cmd,
            env=subprocess_env(env_overlay),
            cancel_check=cancel_check,
            timeout=max_runtime,
            idle_timeout=max(idle_timeout, PROBE_DEADLINE_FLOOR_SECONDS),
        )
        if returncode != 0:
            raise SleapError(cmd, returncode, stdout, stderr)
        if not response_path.is_file():
            raise missing_output_error("SLEAP", response_path, stdout, stderr)
        return SleapProbeResponse.model_validate(
            json.loads(response_path.read_text(encoding="utf-8"))
        )


def require_sleap_nn(probe: SleapProbeResponse) -> None:
    """Refuse an environment that holds SLEAP's verbs but not its trainer.

    The failure this replaces is a ``ModuleNotFoundError`` raised inside a
    subprocess minutes after a queue accepted the job, from a console script
    that was present on ``$PATH`` all along.
    """
    if probe.has_sleap_nn:
        return
    reason = probe.sleap_nn_import_error or "it is not installed"
    raise SleapNotFoundError(
        "the SLEAP environment resolved, and sleap_nn does not import there "
        f"({reason}), so sleap-nn train cannot train anything. "
        f"{SLEAP_NN_BOOTSTRAP}"
    )


def require_analysis_export(probe: SleapProbeResponse) -> None:
    """Refuse an environment that cannot write the analysis export.

    Without the export, a tracker run fails at its first entry's export, after
    the inference that is most of its cost.
    """
    if probe.has_analysis_export:
        return
    reason = probe.analysis_export_error or "it is not available"
    raise SleapNotFoundError(
        "the SLEAP environment resolved, and sleap_io.save_analysis_h5 is not "
        f"available there ({reason}), so the analysis export of a tracker run "
        f"cannot be written. {SLEAP_IO_BOOTSTRAP}"
    )


def require_onnx_export(probe: SleapProbeResponse) -> None:
    """Refuse an environment that cannot export a model to ONNX and check it.

    sleap-nn writes the graph with ``onnx`` and compares it with the PyTorch
    output through ``onnxruntime``, and skips that comparison with a warning when
    ``onnxruntime`` is absent. A probe of the export libraries is the input.

    Raises:
        SleapNotFoundError: ``onnx`` or ``onnxruntime`` did not import. The
            message names each missing module and the extra that installs it.
    """
    missing = [
        f"{name} ({error})"
        for name, version, error in (
            ("onnx", probe.onnx_version, probe.onnx_import_error),
            ("onnxruntime", probe.onnxruntime_version, probe.onnxruntime_import_error),
        )
        if not version
    ]
    if not missing:
        return
    raise SleapNotFoundError(
        "the SLEAP environment resolved, and "
        f"{' and '.join(missing)} cannot be imported there, so a model cannot be "
        f"exported to ONNX and verified. {SLEAP_EXPORT_BOOTSTRAP}"
    )


def require_onnx_runtime(probe: SleapProbeResponse) -> None:
    """Refuse an environment that cannot run an ONNX export.

    ``sleap-nn predict --runtime onnx`` runs the graph through ``onnxruntime``.
    ``onnx`` itself is not needed to run one, so the probe's ``onnx`` finding is
    not read.

    Raises:
        SleapNotFoundError: ``onnxruntime`` did not import. The message names the
            import error and the extra that installs it.
    """
    if probe.onnxruntime_version:
        return
    reason = probe.onnxruntime_import_error or "it is not installed"
    raise SleapNotFoundError(
        "the SLEAP environment resolved, and onnxruntime cannot be imported "
        f"there ({reason}), so an ONNX export cannot be run. "
        f"{SLEAP_EXPORT_BOOTSTRAP}"
    )


def require_tensorrt(probe: SleapProbeResponse) -> None:
    """Refuse an environment that cannot build or run a TensorRT engine.

    Building an engine needs TensorRT to import and a CUDA device to be current.
    The probe reports both under the run's device overlay.

    Raises:
        SleapNotFoundError: TensorRT did not import, or no CUDA device is
            visible. The message names the finding, the extra that installs
            TensorRT and ``runtime="onnx"`` as the runtime that needs neither.
    """
    problems: list[str] = []
    if not probe.tensorrt_version:
        reason = probe.tensorrt_import_error or "it is not installed"
        problems.append(f"tensorrt cannot be imported there ({reason})")
    if not probe.cuda_device:
        reason = probe.cuda_device_error or "none was reported"
        problems.append(f"no CUDA device is visible there ({reason})")
    if not problems:
        return
    message = (
        f"the SLEAP environment resolved, and {' and '.join(problems)}, so a "
        f"TensorRT engine cannot be built. {SLEAP_TENSORRT_BOOTSTRAP}"
    )
    raise SleapNotFoundError(message)


def require_engine_builder(probe: SleapProbeResponse) -> None:
    """Refuse a TensorRT release that the environment's sleap-nn cannot build with.

    The builder of a sleap-nn release below :data:`SLEAP_NN_BELOW` fails against
    TensorRT 11 or later, which removed the API it calls. A missing TensorRT is
    left to :func:`require_tensorrt`, and a sleap-nn release from
    :data:`SLEAP_NN_BELOW` on is not judged here.

    Raises:
        SleapNotFoundError: TensorRT is release 11 or later and sleap-nn is
            below :data:`SLEAP_NN_BELOW`. The message names both versions and
            the TensorRT wheel to install.
    """
    tensorrt = release_numbers(probe.tensorrt_version)
    sleap_nn = release_numbers(probe.sleap_nn_version)
    if not tensorrt or not sleap_nn:
        return
    if tensorrt[0] < _TENSORRT_BUILDER_BELOW:
        return
    if sleap_nn >= release_numbers(SLEAP_NN_BELOW):
        return
    message = (
        f"the SLEAP environment has sleap-nn {probe.sleap_nn_version} and "
        f"TensorRT {probe.tensorrt_version}, and sleap-nn releases below "
        f"{SLEAP_NN_BELOW} build engines only with TensorRT "
        f"{_TENSORRT_BUILDER_BELOW - 1} or earlier. Install a tensorrt "
        f"{_TENSORRT_BUILDER_BELOW - 1}.x wheel in that environment, or use "
        'runtime="onnx".'
    )
    raise SleapNotFoundError(message)


def require_fast_fp16(probe: SleapProbeResponse) -> None:
    """Refuse an ``fp16`` engine on a device without fast fp16.

    sleap-nn's builder would then build an ``fp32`` engine and print a warning,
    and the run would carry ``fp16`` over it.

    Raises:
        SleapNotFoundError: The current device has no fast fp16, or TensorRT could
            not say. The message names the device, or the reason that TensorRT
            could not say, and ``precision="fp32"``.
    """
    if probe.tensorrt_fast_fp16:
        return
    if probe.tensorrt_fast_fp16_error:
        message = (
            "the SLEAP environment's TensorRT could not report whether the "
            f"current CUDA device has fast fp16 ({probe.tensorrt_fast_fp16_error}), "
            "so an fp16 engine cannot be built with confidence. "
            'Set precision="fp32".'
        )
        raise SleapNotFoundError(message)
    device = probe.cuda_device or "the current CUDA device"
    version = probe.tensorrt_version or "(unknown)"
    message = (
        f"{device} has no fast fp16 in TensorRT {version}, so an fp16 engine "
        "would be built at fp32 and carry the wrong label. "
        'Set precision="fp32".'
    )
    raise SleapNotFoundError(message)


def require_identity_labels(
    probe: SleapProbeResponse, head: str, labels_path: Path | str
) -> None:
    """Refuse a *head* that classifies identity against labels that carry none.

    Unreadable labels are refused here too, and first: a file that did not load
    reports no tracks, so treating that as "no identity" would answer a question
    the probe never reached.

    Nothing falls back to another head. A run asked for identity, and a model
    trained without it is not a smaller version of what was asked for.
    """
    if probe.labels_load_error:
        raise ValueError(
            f"the labels at {labels_path} would not load in the SLEAP "
            f"environment: {probe.labels_load_error}"
        )
    if not head.startswith("multi_class"):
        return
    if probe.n_tracks == 0:
        raise ValueError(
            f"head {head!r} classifies identity, and no instance in "
            f"{labels_path} carries a track, so it would train against no "
            "classes at all and produce a model that learned nothing. Either "
            "give labels whose instances are tracked, or train a head that "
            "does not classify identity."
        )


def require_embedding_labels(
    probe: SleapProbeResponse, *, scope: EmbeddingPositiveScope, labels_kind: str
) -> None:
    """Refuse labels with too few tracks for a contrastive embedding *scope*.

    ``global_id`` and ``tracklet`` draw their negatives from other tracks, so
    the labels need two individuals. ``aug_view`` pairs two views of one crop
    and needs no track.

    Args:
        probe: The probe of the labels.
        scope: The positive scope of the effective training document.
        labels_kind: The op kind of the run that wrote the labels, empty for a
            labels path. It names the labels in the message.
    """
    if scope == "aug_view" or probe.n_tracks >= 2:
        return
    named = f"The {labels_kind} labels" if labels_kind else "The labels"
    noun = "track" if probe.n_tracks == 1 else "tracks"
    msg = (
        f"{named} hold {probe.n_tracks} {noun}, and an embedding run with "
        f"positive scope {scope!r} draws contrastive negatives from other "
        "tracks, which needs two individuals."
    )
    raise ValueError(msg)
