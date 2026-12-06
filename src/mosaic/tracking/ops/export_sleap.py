"""Storing a SLEAP model as ONNX as an op -- ``mosaic run --kind export-sleap``.

``sleap-nn export`` traces one model, or a top-down pair, into one ONNX graph.
The graph bakes in settings that an inference run would otherwise choose: the
peak threshold, the instance cap, the input scale and the frame size it was
traced at. Those are inference choices, so the export is its own op rather than
a step of ``train-sleap``: a top-down export is one bundle of two training runs
that no single run owns, and one checkpoint can be exported at several settings
without touching the identity of its training.

The run id covers the settings and the identity of the model that the references
resolve to: the run id of one registered model, else the content digest of the
set. It does not cover the bytes of ``model.onnx``, which embed an export
timestamp. The directory is registered as a model of kind ``export-sleap``
(``MODEL_KINDS``) and carries ``mosaic_export.json``
(:mod:`mosaic.tracking.sleap.exports`), which holds what sleap-nn does not record.

**Not a tracker op.** Like ``train-sleap``, it subclasses ``Params`` and mints
through ``train_run_id``, because ``mint_tracker_run`` would write a tracks
variant naming a table that does not exist.
"""

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING, Annotated, ClassVar, Final, Self, override

from pydantic import Field, model_validator

from mosaic.core.params import HASH_EXCLUDE, Declared, Params, Probability, has_fields
from mosaic.core.pipeline.entry_claim import claim_run_root, phase_activity
from mosaic.core.pipeline.error_kind import ClassifiedError, ErrorKind
from mosaic.core.pipeline.identity_scheme import write_identity_scheme
from mosaic.core.pipeline.models import model_run_root
from mosaic.core.pipeline.op_identity import OP_IDENTITY_SCHEME
from mosaic.core.pipeline.ops import ModelReference, Op, OpIdentity, register_op
from mosaic.tracking.common.mint import planned_model_id
from mosaic.tracking.model_refs import (
    SLEAP_EMBEDDING_HEAD,
    ResolvedModel,
    model_kind_for,
    observed_model_source,
    resolve_model,
    resolve_model_set,
)
from mosaic.tracking.common.sleap_export_files import ONNX_MODEL_FILENAME
from mosaic.tracking.ops._common import ensure_models_root
from mosaic.tracking.ops.train import finalize_training, train_run_id
from mosaic.tracking.ops.trained_models import linked_training_complete
from mosaic.tracking.sleap import exports as sleap_exports
from mosaic.tracking.sleap import probe as sleap_probe
from mosaic.tracking.sleap.stride import (
    ScaledInput,
    config_crop_size,
    require_stride_aligned_inputs,
    scaled_input_of_config,
    training_config_in,
)
from mosaic.tracking.sleap.version import (
    EXPORT_SLEAP_KIND,
    SLEAP_NN_BELOW,
    TRAIN_SLEAP_KIND,
    require_sleap_nn_below,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline._utils import ResolvedScope
    from mosaic.core.pipeline.job import JobContext

EXPORT_SLEAP_VERSION: Final = "0.1"
"""The declared version of the op, a visible segment of every run id."""

EXPORT_SLEAP_MODEL: Final = ModelReference(
    field="model", kinds=(TRAIN_SLEAP_KIND,), many=True
)
"""The models ``export-sleap`` exports, as the op declares them."""

_MODEL_DESCRIPTION = (
    "One train-sleap run to export, or the two runs of a top-down model: the "
    "centroid model, then the centered_instance model. An embedding model is "
    "refused, because sleap-nn exports a model that runs on its own."
)

_PEAK_THRESHOLD_DESCRIPTION = (
    "The minimum confidence of a detected peak, baked into the graph and sent as "
    "--peak-threshold. Changing it means exporting again."
)

_MAX_INSTANCES_DESCRIPTION = (
    "The most instances the graph returns per frame, baked into the graph and sent "
    "as --max-instances. Inference with the export enforces this cap: a frame "
    "with more animals loses the extra instances, so export with the cap the "
    "animals need. 20 is sleap-nn's own default."
)

_INPUT_SCALE_DESCRIPTION = (
    "The factor every frame is resized by inside the graph, sent as --input-scale. "
    "Unset keeps the scale each model was trained at. Accepted for one model: on a "
    "top-down pair it would rescale the instance crops too. Lower is faster and "
    "less accurate."
)

_INPUT_HEIGHT_DESCRIPTION = (
    "The frame height the graph is traced at, sent as --input-height. It must be "
    "the height of the media the export runs on."
)

_INPUT_WIDTH_DESCRIPTION = (
    "The frame width the graph is traced at, sent as --input-width. It must be "
    "the width of the media the export runs on."
)

_IDLE_TIMEOUT_DESCRIPTION = (
    "How long sleap-nn export may go without output before it is killed. An "
    "export traces the graph and then checks it against PyTorch, which is slow "
    "on a large model."
)


class ExportSleapInvalid(ClassifiedError, ValueError):
    """Refuses a set of models that sleap-nn cannot export."""

    error_kind: ClassVar[ErrorKind] = "invalid"


class ExportSleapParams(Params):
    """Parameters for the ``export-sleap`` op.

    Every field but *idle_timeout* is baked into the graph or names the model, so
    all of them enter the run id, with the resolved identity of the model in place
    of the references.
    """

    model: Annotated[list[str], Declared(_MODEL_DESCRIPTION)]
    peak_threshold: Annotated[Probability, Declared(_PEAK_THRESHOLD_DESCRIPTION)] = 0.2
    max_instances: Annotated[int, Field(ge=1), Declared(_MAX_INSTANCES_DESCRIPTION)] = (
        20
    )
    input_scale: Annotated[
        float | None, Field(gt=0, examples=[0.5]), Declared(_INPUT_SCALE_DESCRIPTION)
    ] = None
    input_height: Annotated[
        int, Field(ge=1, examples=[480]), Declared(_INPUT_HEIGHT_DESCRIPTION, unit="px")
    ]
    input_width: Annotated[
        int, Field(ge=1, examples=[640]), Declared(_INPUT_WIDTH_DESCRIPTION, unit="px")
    ]
    # An execution knob: how long to wait for output, not what was exported.
    idle_timeout: Annotated[
        float, HASH_EXCLUDE, Declared(_IDLE_TIMEOUT_DESCRIPTION, unit="s")
    ] = 1800

    @override
    def identity_dump(self) -> dict[str, object]:
        """The fields that define the export, less the references.

        The references enter the run id as the identity that they resolve to, which
        names one registered model by its run id and a set by its content, so the
        string that spelled them is left out.
        """
        dumped = super().identity_dump()
        _ = dumped.pop("model", None)
        return dumped

    @model_validator(mode="after")
    def _input_scale_needs_one_model(self) -> Self:
        """Refuse an input scale over more than one model.

        ``--input-scale`` overrides the trained scale of every stage, so on a
        top-down pair it rescales the instance crops too. A subclass without
        ``input_scale`` or ``model`` returns without a verdict.
        """
        if not has_fields(self, "input_scale", "model"):
            return self
        if self.input_scale is not None and len(self.model) > 1:
            msg = (
                f"input_scale={self.input_scale} is accepted for one model, and "
                f"model names {len(self.model)}: it would rescale every stage of a "
                "top-down pair, the instance crops included. Train the centroid "
                "model at a lower scale with train-sleap's input_scale to make a "
                "top-down model faster."
            )
            raise ValueError(msg)
        return self


def _refuse_unexportable(resolved: ResolvedModel, references: list[str]) -> None:
    """Refuse a model set that ``sleap-nn export`` cannot store as one graph.

    One model of any head but an embedding head is exported, and so is a centroid
    model followed by a centered_instance model.

    Raises:
        ExportSleapInvalid: A model is an embedding model, the pair is in the
            wrong order, or the set is neither one model nor that pair.
    """
    kinds = resolved.model_types
    for reference, model_type in zip(references, kinds):
        if model_type == SLEAP_EMBEDDING_HEAD:
            msg = (
                f"{reference!r} is an embedding model, which export-sleap does "
                "not export: sleap-nn runs an exported model on its own, and an "
                "embedding run needs a detection model beside it."
            )
            raise ExportSleapInvalid(msg)
    if len(kinds) == 1 or kinds == ("centroid", "centered_instance"):
        return
    named = ", ".join(kind or "unknown" for kind in kinds)
    if kinds == ("centered_instance", "centroid"):
        msg = (
            "A top-down pair is exported as the centroid model, then the "
            f"centered_instance model, and model names them as {named}. Swap the "
            "references."
        )
        raise ExportSleapInvalid(msg)
    msg = (
        "export-sleap takes one model or a centroid model then a centered_instance "
        f"model, and model names {len(kinds)}: {named}."
    )
    raise ExportSleapInvalid(msg)


def _scaled_inputs(
    resolved: ResolvedModel, references: list[str], params: ExportSleapParams
) -> list[ScaledInput]:
    """The input of each network that the export resizes, from the training configs.

    The frame size reaches every model, because mosaic always passes
    ``--input-height`` and ``--input-width``, except the instance stage of a pair,
    which takes the crop of its config. A model whose directory holds no config,
    or whose config declares no stride, is left to sleap-nn.
    """
    inputs: list[ScaledInput] = []
    for index, (reference, path) in enumerate(zip(references, resolved.paths)):
        config = training_config_in(path)
        if config is None:
            continue
        instance_stage = len(references) > 1 and index == 1
        size = (
            config_crop_size(config)
            if instance_stage
            else (params.input_height, params.input_width)
        )
        if size is None:
            continue
        scaled = scaled_input_of_config(
            config,
            name=reference,
            kind="crop" if instance_stage else "frame",
            size=size,
            input_scale=params.input_scale,
        )
        if scaled is not None:
            inputs.append(scaled)
    return inputs


@register_op
class ExportSleapOp(Op[ExportSleapParams]):
    """Store a SLEAP model, or a top-down pair, as one ONNX graph."""

    kind = EXPORT_SLEAP_KIND
    category = "train"
    domain = "tracking"
    version = EXPORT_SLEAP_VERSION
    scope_takes = "none"
    scope_dependent = False
    Params = ExportSleapParams
    # The SLEAP environment exists only on the gpu images.
    resource_class: ClassVar[str] = "gpu"
    model_reference = EXPORT_SLEAP_MODEL

    def target(self, params: ExportSleapParams, scope: ResolvedScope) -> str:
        return "sleap-nn export"

    def plan_identity(
        self,
        ds: Dataset,
        params: ExportSleapParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        """What this export, and the model it produces, will be called.

        A reference that is a ``train-sleap`` run id names its model before the
        run exists, so an export plans behind the training that it follows.

        Raises:
            ModelReferenceRefusedError: A reference is a run of a kind other than
                ``train-sleap``.
            IdentityDeferred: A reference is a path, or the references are a set,
                and the weights are not on disk yet.
        """
        run_id = self._identity(ds, params)
        return OpIdentity(run_id=run_id, model_run_id=run_id)

    def _identity(self, ds: Dataset, params: ExportSleapParams) -> str:
        """The run id: the params, and the resolved identity of the model."""
        references = list(params.model)
        base = planned_model_id(
            ds,
            self.kind,
            references,
            model_kind_for(self.kind, EXPORT_SLEAP_MODEL, references),
        )
        return train_run_id(self.kind, self.version, params, "", base)

    def run(
        self,
        ds: Dataset,
        params: ExportSleapParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        ensure_models_root(ds)
        references = list(params.model)
        source_kind = model_kind_for(self.kind, EXPORT_SLEAP_MODEL, references)
        resolved = resolve_model_set(ds, references, source_kind)
        _refuse_unexportable(resolved, references)

        run_id = self._identity(ds, params)
        ctx.set_run_id(run_id)
        if not overwrite and linked_training_complete(ds, self.kind, run_id):
            print(f"[{self.kind}] {run_id} already exported; reusing it.")
            ctx.cache_hit()
            return run_id

        # Before the root is claimed, so a refusal leaves no claim behind on a run
        # that was never going to start. The probe reports and the refusals are
        # mosaic's.
        probe = sleap_probe.probe_sleap(
            idle_timeout=params.idle_timeout,
            exported=True,
            cancel_check=ctx.cancel_token.is_cancelled,
        )
        sleap_probe.require_sleap_nn(probe)
        require_sleap_nn_below(probe, SLEAP_NN_BELOW)
        sleap_probe.require_onnx_export(probe)
        require_stride_aligned_inputs(
            _scaled_inputs(resolved, references, params),
            sleap_nn_version=probe.sleap_nn_version,
        )

        run_root = model_run_root(ds, self.kind, run_id)
        run_root.mkdir(parents=True, exist_ok=True)
        marker = claim_run_root(
            ds,
            ctx.execution_id,
            run_root,
            self.kind,
            params.idle_timeout,
            doing="exporting",
        )
        write_identity_scheme(run_root, OP_IDENTITY_SCHEME)
        # sleap-nn writes into the directory it is given, and a file of an earlier
        # attempt would register beside this one's.
        export_dir = run_root / sleap_exports.EXPORT_DIRECTORY
        if export_dir.exists():
            shutil.rmtree(export_dir)

        _ = sleap_exports.run_sleap_export(
            resolved.paths,
            export_dir,
            peak_threshold=params.peak_threshold,
            max_instances=params.max_instances,
            input_height=params.input_height,
            input_width=params.input_width,
            input_scale=params.input_scale,
            idle_timeout=params.idle_timeout,
            cancel_check=ctx.cancel_token.is_cancelled,
            on_activity=phase_activity(ctx, run_root, marker, params.idle_timeout),
        )
        ctx.check_cancel()
        _ = sleap_exports.write_export_sidecar(
            export_dir,
            sleap_exports.SleapExportSidecar(
                input_height=params.input_height,
                input_width=params.input_width,
                input_scale=params.input_scale,
                peak_threshold=params.peak_threshold,
                max_instances=params.max_instances,
                run_id=run_id,
                sleap_nn_version=probe.sleap_nn_version,
            ),
        )

        # Read the type back off the directory rather than echoing the sources':
        # it is what the export says it is, and resolving it is also the check
        # that the run produced something loadable before a row claims so.
        produced = resolve_model_set(None, [str(export_dir)], self.kind)
        finalize_training(
            ds,
            self.kind,
            run_id,
            run_root,
            params,
            "+".join(references),
            resolved.model_id,
            resolved.digest,
            export_dir / ONNX_MODEL_FILENAME,
            # An export has no metrics, and a path that does not exist records none.
            run_root / "metrics.csv",
            0,
            artifact_shape="directory",
            artifact_path=export_dir,
            model_type=produced.model_type,
            # Each reference is looked up on its own, because a set names no one
            # dataset that served it.
            base_origin=observed_model_source(
                *(resolve_model(ds, reference, source_kind) for reference in references)
            ).get("model_source", ""),
            tool_version=probe.sleap_nn_version,
        )
        return run_id


__all__ = [
    "EXPORT_SLEAP_MODEL",
    "EXPORT_SLEAP_VERSION",
    "ExportSleapInvalid",
    "ExportSleapOp",
    "ExportSleapParams",
]
