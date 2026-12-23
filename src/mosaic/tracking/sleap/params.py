"""What a SLEAP run is, declared once for every consumer.

One statement per field serves validation, run identity, subprocess invocation
and discovery. ``Field`` states the constraint pydantic enforces and
:class:`~mosaic.core.params.Declared` states the prose a client draws a control
from. SLEAP infers and tracks in one gated phase. Its fields do not name a
phase.

The model is declared beside the integration rather than beside the op, because
:func:`~mosaic.tracking.sleap.dataset_runs.run_sleap` and
:func:`~mosaic.tracking.sleap.dataset_runs.sleap_settings` take it: declared in
``tracking/ops/sleap.py``, the integration would import its own adapter.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Final, Self

from pydantic import Field, field_validator, model_validator

from mosaic.core.pipeline.media_input import MediaInputParams
from mosaic.core.pipeline.ops import ModelReference
from mosaic.core.json_value import JsonValue
from mosaic.core.params import (
    HASH_EXCLUDE,
    Declared,
    has_fields,
)
from mosaic.tracking.common.override_keys import (
    colliding_overrides,
    refuse_colliding_overrides,
)
from mosaic.tracking.common.params import DEVICE_INDEX_NOTE, TrackerOpParams
from mosaic.tracking.sleap.run import (
    SLEAP_DEFAULT_BATCH_SIZE,
    SleapCandidatesMethod,
    SleapFeatures,
    SleapMatchingMethod,
    SleapPrecision,
    SleapRuntime,
    SleapScoringMethod,
    sleap_device_args,
    sleap_tensorrt_placement,
)
from mosaic.tracking.sleap.version import (
    EXPORT_SLEAP_KIND,
    SLEAP_KIND,
    TRAIN_SLEAP_KIND,
)

__all__ = [
    "SLEAP_MODEL",
    "SleapParams",
    "refuse_input_scale_over_models",
    "runtime_model_kind",
    "runtimes_of_kind",
]

_MODEL_PATHS_DESCRIPTION = (
    "One trained SLEAP model directory, or two for a top-down model "
    "(centroid, then centered-instance). With runtime onnx or tensorrt, one "
    "export-sleap export, by run id or directory."
)

_TRACKING_DESCRIPTION = (
    "Assign identities to detections across frames. When False, no tracker is attached."
)

_USE_FLOW_DESCRIPTION = (
    "Shift each candidate pose by optical flow before matching it to a "
    "detection, sent as --use_flow."
)

_CANDIDATES_METHOD_DESCRIPTION = (
    "Where match candidates come from, sent as --candidates_method: "
    "fixed_window takes every instance of the last few frames, local_queues the "
    "last few instances of each track. Unset, it resolves to local_queues when "
    "max_tracks is set and to fixed_window otherwise."
)

_FEATURES_DESCRIPTION = (
    "What a detection and a candidate are compared by, sent as --features: "
    "keypoints, centroids, bboxes, image or embeddings. embeddings compares the "
    "appearance vectors of an embedding model, and requires one as the last model."
)

_SCORING_METHOD_DESCRIPTION = (
    "How that comparison is scored, sent as --scoring_method: oks, cosine_sim, "
    "iou or euclidean_dist."
)

_TRACK_MATCHING_METHOD_DESCRIPTION = (
    "How detections are assigned to tracks from those scores, sent as "
    "--track_matching_method: hungarian or greedy."
)

_ANALYSIS_RANGE_DESCRIPTION = (
    "The first and last frame to analyze. Unset, SLEAP analyzes the whole video."
)

_TRACKING_WINDOW_SIZE_DESCRIPTION = (
    "How many frames, or instances per track under local_queues, are kept as "
    "match candidates, sent as --tracking_window_size."
)

_MAX_INSTANCES_DESCRIPTION = "The maximum number of instances to detect per frame."

_MAX_TRACKS_DESCRIPTION = (
    "The maximum number of tracks, sent as --max_tracks. sleap-nn enforces it "
    "only through local_queues candidates, which an unset candidates_method "
    "resolves to beside it."
)

_PEAK_THRESHOLD_DESCRIPTION = "The minimum confidence for a detected peak."

_SLEAP_EXTRA_SETTINGS_DESCRIPTION = (
    "Additional sleap-nn predict options, sent as --key value pairs. A boolean "
    "value becomes a bare --key flag when true and is omitted when false, and a "
    "None value is skipped."
)

_INPUT_SCALE_DESCRIPTION = (
    "The factor every frame is resized by before the model reads it, sent as "
    "--input_scale. Unset uses the scale each model was trained at. Lower is "
    "faster and less accurate."
)

_RUNTIME_DESCRIPTION = (
    "What runs the model: checkpoint runs the train-sleap models named in "
    "model_paths, onnx runs one export-sleap export, and tensorrt runs an "
    "engine built from one, sent as --runtime. An engine is built on the "
    "machine that runs it, at the first entry that predicts, and kept in "
    "MOSAIC_SLEAP_ENGINE_CACHE, else ~/.cache/mosaic/sleap-engines, for later "
    "runs. It needs a CUDA device, so cpu and mps are refused for device. "
    "An export bakes in its peak threshold, its instance cap, its input scale and "
    "the frame size it was traced at, so a run of one needs the same "
    "peak_threshold, at most that max_instances, no input_scale, and media of "
    "that size."
)

_PRECISION_DESCRIPTION = (
    "The precision the model runs at. fp32 runs on every runtime. fp16 is the "
    "build precision of a TensorRT engine, so it needs runtime tensorrt and a "
    "GPU with fast fp16. bf16 and fp16 on a checkpoint need sleap-nn 0.4, so this "
    "release accepts fp32 alone for a checkpoint or an ONNX export."
)

_BATCH_SIZE_DESCRIPTION = "The inference batch size."

_DEVICE_DESCRIPTION = (
    "The device to run inference on: cpu, cuda, mps, a CUDA index such as 0, "
    "or cuda:<index>. Unset and auto leave the choice to sleap-nn; a named "
    "device fails where it is absent."
) + DEVICE_INDEX_NOTE


_INPUT = "mosaic names the video sleap-nn reads"
_OUTPUT = "mosaic names the .slp file it then looks for"
_MODELS = "mosaic resolves the models from model_paths"
_CHECKPOINT = (
    "sleap-nn reads the checkpoint it names, which mosaic neither resolves "
    "nor records in the run identity"
)
_EXECUTION = (
    "mosaic sends it from the field of the same name, which the run identity leaves out"
)
_WRITTEN = "sleap-nn writes the path it names, outside the run directory"
_TYPED = (
    "set the typed field of the same name instead, or the run identity names one "
    "run two ways"
)

_SLEAP_REFUSED_KEYS: Final[Mapping[str, str]] = {
    "data_path": _INPUT,
    "output_path": _OUTPUT,
    "model_paths": _MODELS,
    "backbone_ckpt_path": _CHECKPOINT,
    "head_ckpt_path": _CHECKPOINT,
    "device": _EXECUTION,
    "batch_size": _EXECUTION,
    "stream_to_file": _WRITTEN,
    "stream-to-file": _WRITTEN,
    "sam_checkpoint": _CHECKPOINT,
    "sam-checkpoint": _CHECKPOINT,
    "overlay_path": _WRITTEN,
    "overlay-path": _WRITTEN,
    "input_scale": _TYPED,
    "runtime": _TYPED,
    "precision": _TYPED,
}
"""The ``sleap-nn predict`` options that name a file or directory, that mosaic
sends from an execution field, or that a typed field of :class:`SleapParams` sets,
each with why it is refused.

Both spellings are listed for an option that sleap-nn declares with a hyphen too.
"""


class SleapParams(TrackerOpParams, MediaInputParams):
    """Parameters for the ``sleap`` tracking op and for ``run_sleap``."""

    window_fields = ("analysis_range",)
    # `--frames` is the one `sleap-nn predict` option that selects a video's frames
    # by index (sleap_nn/cli.py, sleap-nn 0.3.5), and `analysis_range` is sent as
    # it. The options that filter by annotation status read a .slp and only warn
    # on a video.
    extra_settings_window_keys = {"sleap_extra_settings": ("frames",)}
    op_kind = SLEAP_KIND

    # model: one external model directory, or two for top-down (centroid, then
    # centered-instance). Part of the run_id identity -- via a content digest of
    # the weights, never the paths themselves.
    model_paths: Annotated[
        list[str],
        Declared(_MODEL_PATHS_DESCRIPTION, descriptive_name="Trained models to use"),
    ]
    # tracking (part of the run_id identity). Named for the sleap-nn options
    # they are sent as, and every one is sent with `-t`, because `predict`
    # resolves an unset candidates method, features and scoring method from the
    # model. The values are no optical flow, fixed-window candidates, keypoint
    # OKS, hungarian matching and a five-frame window. A track cap resolves to
    # `local_queues` under `predict`, so an unset `candidates_method` resolves
    # to `local_queues` beside `max_tracks` and to `fixed_window` otherwise.
    tracking: Annotated[
        bool,
        Declared(
            _TRACKING_DESCRIPTION, descriptive_name="Track identities across frames"
        ),
    ] = True
    use_flow: Annotated[
        bool,
        Declared(_USE_FLOW_DESCRIPTION, descriptive_name="Shift poses by optical flow"),
    ] = False
    candidates_method: Annotated[
        SleapCandidatesMethod | None,
        Declared(
            _CANDIDATES_METHOD_DESCRIPTION,
            descriptive_name="Source of match candidates",
        ),
    ] = None
    features: Annotated[
        SleapFeatures,
        Declared(
            _FEATURES_DESCRIPTION, descriptive_name="Features compared for matching"
        ),
    ] = "keypoints"
    scoring_method: Annotated[
        SleapScoringMethod,
        Declared(_SCORING_METHOD_DESCRIPTION, descriptive_name="Match scoring method"),
    ] = "oks"
    track_matching_method: Annotated[
        SleapMatchingMethod,
        Declared(
            _TRACK_MATCHING_METHOD_DESCRIPTION,
            descriptive_name="Track assignment method",
        ),
    ] = "hungarian"
    # No unit: it counts frames under fixed_window and instances per track
    # under local_queues.
    tracking_window_size: Annotated[
        int,
        Declared(
            _TRACKING_WINDOW_SIZE_DESCRIPTION, descriptive_name="Tracking window size"
        ),
    ] = 5
    max_tracks: Annotated[
        int | None,
        Declared(_MAX_TRACKS_DESCRIPTION, descriptive_name="Maximum number of tracks"),
    ] = None
    max_instances: Annotated[
        int | None,
        Declared(
            _MAX_INSTANCES_DESCRIPTION, descriptive_name="Maximum instances per frame"
        ),
    ] = None
    peak_threshold: Annotated[
        float,
        Declared(
            _PEAK_THRESHOLD_DESCRIPTION, descriptive_name="Minimum peak confidence"
        ),
    ] = 0.2
    input_scale: Annotated[
        float | None,
        Field(gt=0),
        Declared(_INPUT_SCALE_DESCRIPTION, descriptive_name="Image resize factor"),
    ] = None
    runtime: Annotated[
        SleapRuntime, Declared(_RUNTIME_DESCRIPTION, descriptive_name="Model runtime")
    ] = "checkpoint"
    precision: Annotated[
        SleapPrecision,
        Declared(_PRECISION_DESCRIPTION, descriptive_name="Numerical precision"),
    ] = "fp32"
    analysis_range: Annotated[
        tuple[int, int] | None,
        Declared(
            _ANALYSIS_RANGE_DESCRIPTION, descriptive_name="Frame range to analyze"
        ),
    ] = None
    # JsonValue rather than object, so an unrepresentable value is rejected at
    # params construction (where pydantic names the field) instead of deep inside
    # hash_params. Every representable value still validates and none changes the
    # digest.
    sleap_extra_settings: Annotated[
        dict[str, JsonValue] | None,
        Declared(
            _SLEAP_EXTRA_SETTINGS_DESCRIPTION, descriptive_name="Extra SLEAP settings"
        ),
    ] = None
    # execution knobs -- throughput/environment only, excluded from the run_id.
    batch_size: Annotated[
        int,
        HASH_EXCLUDE,
        Declared(_BATCH_SIZE_DESCRIPTION, descriptive_name="Batch size"),
    ] = SLEAP_DEFAULT_BATCH_SIZE
    # cpu / cuda / mps / a CUDA index / None (auto). Where it ran, not what it
    # produced.
    device: Annotated[
        str | None,
        HASH_EXCLUDE,
        Declared(
            _DEVICE_DESCRIPTION,
            examples=["cpu", "cuda", "mps", "auto", "0"],
            descriptive_name="Compute device",
        ),
    ] = None

    @field_validator("device", check_fields=False)
    @classmethod
    def _device_is_usable(cls, value: str | None) -> str | None:
        """Refuse a device sleap-nn cannot be given, at submit time.

        :func:`~mosaic.tracking.sleap.run.sleap_device_args` is the
        translation, and calling it here refuses an unusable spelling before the
        job is scheduled rather than on a GPU node once it runs. ``check_fields``
        is off so that a consumer that sets the device itself can declare a
        subclass without the field, as the training ops' validators allow.
        """
        _ = sleap_device_args(value)
        return value

    @field_validator("sleap_extra_settings", check_fields=False)
    @classmethod
    def _paths_are_not_extra(
        cls, value: dict[str, JsonValue] | None
    ) -> dict[str, JsonValue] | None:
        """Refuse an option that mosaic sets or reads from another field.

        A path key replaces or adds to what mosaic names for the run, and neither
        the model nor the video it then reads reaches the run identity as mosaic
        resolves them. A setting that has a typed field would name one run two
        ways in the run identity. One error names every refused key.
        """
        refuse_colliding_overrides(
            "sleap_extra_settings",
            colliding_overrides(sorted(value or {}), _SLEAP_REFUSED_KEYS),
        )
        return value

    @model_validator(mode="after")
    def _input_scale_needs_one_model(self) -> Self:
        """Refuse an input scale over more than one model.

        ``--input_scale`` overrides the trained scale of every stage, so on a
        top-down pair it rescales the instance crops too, and an embedding run
        refuses it. A subclass without ``input_scale`` or ``model_paths``
        returns without a verdict.
        """
        if not has_fields(self, "input_scale", "model_paths"):
            return self
        refuse_input_scale_over_models(
            self.input_scale, len(self.model_paths), "model_paths", embedding=True
        )
        return self

    @model_validator(mode="after")
    def _input_scale_is_baked_into_an_export(self) -> Self:
        """Refuse an input scale beside an exported runtime.

        An export bakes its scale into the graph, and ``predict`` ignores
        ``--input_scale`` for it. A subclass without ``input_scale`` or
        ``runtime`` returns without a verdict.
        """
        if not has_fields(self, "input_scale", "runtime"):
            return self
        if self.input_scale is not None and self.runtime != "checkpoint":
            msg = (
                f"input_scale={self.input_scale} is refused with "
                f"runtime={self.runtime!r}: an export bakes its input scale into "
                "the graph. Set export-sleap's input_scale when you export the "
                "model."
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _precision_is_one_the_runtime_runs(self) -> Self:
        """Refuse a precision that no runtime of this release runs.

        ``fp32`` runs everywhere. ``fp16`` is the build precision of a TensorRT
        engine, and a checkpoint runs at ``fp16`` or ``bf16`` from sleap-nn 0.4.
        A subclass without ``precision`` or ``runtime`` returns without a
        verdict.
        """
        if not has_fields(self, "precision", "runtime"):
            return self
        if self.precision == "bf16":
            msg = (
                "precision='bf16' needs sleap-nn 0.4 or later, and this release "
                "runs checkpoints, ONNX exports and TensorRT engines at fp32 or "
                "fp16."
            )
            raise ValueError(msg)
        if self.precision == "fp16" and self.runtime != "tensorrt":
            later = (
                " A checkpoint runs at fp16 from sleap-nn 0.4 or later."
                if self.runtime == "checkpoint"
                else ""
            )
            msg = (
                "precision='fp16' is the build precision of a TensorRT engine, "
                f"and runtime={self.runtime!r} builds none; set "
                "runtime='tensorrt' to run an export at fp16, or leave "
                f"precision at fp32.{later}"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _tensorrt_runs_on_cuda(self) -> Self:
        """Refuse a device that a TensorRT engine cannot run on.

        :func:`~mosaic.tracking.sleap.run.sleap_tensorrt_placement` is the
        rule: ``cpu`` and ``mps`` are refused, and so is a list of devices. A
        subclass without ``runtime`` or ``device`` returns without a verdict.
        """
        if not has_fields(self, "runtime", "device"):
            return self
        if self.runtime == "tensorrt":
            _ = sleap_tensorrt_placement(self.device, None)
        return self

    @model_validator(mode="after")
    def _candidates_follow_the_track_cap(self) -> Self:
        """Resolve unset candidates from the track cap.

        sleap-nn enforces ``--max_tracks`` only through ``local_queues``, so an
        unset ``candidates_method`` becomes ``local_queues`` beside a cap and
        ``fixed_window`` otherwise. A subclass without ``candidates_method``
        returns without a verdict, and one without ``max_tracks`` resolves to
        ``fixed_window``.
        """
        if not has_fields(self, "candidates_method"):
            return self
        if self.candidates_method is None:
            capped = has_fields(self, "max_tracks") and self.max_tracks is not None
            self.candidates_method = "local_queues" if capped else "fixed_window"
        return self

    @model_validator(mode="after")
    def _max_tracks_has_local_queues(self) -> Self:
        """Refuse a track cap under candidates that cannot enforce it.

        sleap-nn enforces ``--max_tracks`` only through ``local_queues``
        candidates. Under ``fixed_window``, earlier releases discard the cap and
        later ones switch to ``local_queues`` themselves, so the same params
        would name two tracker configurations depending on the installed
        release, and neither is the one they state. A subclass without
        ``max_tracks`` or ``candidates_method`` returns without a verdict.
        """
        if not has_fields(self, "max_tracks", "candidates_method"):
            return self
        if self.max_tracks is not None and self.candidates_method != "local_queues":
            msg = (
                f"max_tracks={self.max_tracks} needs "
                "candidates_method='local_queues', the only candidates sleap-nn "
                f"enforces a track cap through; got {self.candidates_method!r}."
            )
            raise ValueError(msg)
        return self


SLEAP_MODEL: Final = ModelReference(
    field="model_paths", kinds=(TRAIN_SLEAP_KIND, EXPORT_SLEAP_KIND), many=True
)
"""The model SLEAP runs, as ``SleapOp`` declares it.

A trained checkpoint, or an ``export-sleap`` export under an exported runtime.
Declared here rather than in the op module because
:func:`~mosaic.tracking.sleap.dataset_runs.run_sleap` reads it too, and cannot
import the op.
"""

_RUNTIME_KINDS: Final[dict[SleapRuntime, str]] = {
    "checkpoint": TRAIN_SLEAP_KIND,
    "onnx": EXPORT_SLEAP_KIND,
    "tensorrt": EXPORT_SLEAP_KIND,
}


def refuse_input_scale_over_models(
    input_scale: float | None, count: int, field: str, *, embedding: bool = False
) -> None:
    """Refuse an input scale over more than one model.

    ``--input_scale`` overrides the trained scale of every stage, so on a
    top-down pair it rescales the instance crops too.

    Args:
        input_scale: The scale, or ``None`` when unset.
        count: The number of models that *field* names.
        field: The name of the model field, for the message.
        embedding: Whether the run also refuses the scale for an embedding model,
            which the message then says.

    Raises:
        ValueError: A scale is set and *count* is above one.
    """
    if input_scale is None or count <= 1:
        return
    honor = ", and an embedding run does not honor it" if embedding else ""
    msg = (
        f"input_scale={input_scale} is accepted for one model, and {field} names "
        f"{count}: it would rescale every stage of a top-down pair, the instance "
        f"crops included{honor}. Train the centroid model at a lower scale with "
        "train-sleap's input_scale to make a top-down model faster."
    )
    raise ValueError(msg)


def runtime_model_kind(runtime: SleapRuntime) -> str:
    """The op kind whose models *runtime* runs.

    A path has no kind of its own, so the runtime gives it one: a checkpoint
    directory is a ``train-sleap`` model, and an export directory, which ``onnx``
    runs and ``tensorrt`` builds an engine from, an ``export-sleap`` one.
    """
    return _RUNTIME_KINDS[runtime]


def runtimes_of_kind(kind: str) -> list[SleapRuntime]:
    """The runtimes that run models of the op kind *kind*."""
    return [runtime for runtime, named in _RUNTIME_KINDS.items() if named == kind]
