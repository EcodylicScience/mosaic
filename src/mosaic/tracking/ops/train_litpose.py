"""Lightning Pose training as an op -- ``mosaic run --kind train-litpose``.

The mirror of ``train-sleap``, and deliberately the same shape: a project
directory in, a registered model directory out, minted through ``train_run_id``
and resolved back through the ``litpose`` spec so the tracker can name the run.

Where it differs is single-animal. Lightning Pose has no instance axis, which
the label writer enforces rather than this op -- by the time a project directory
exists the question has been answered.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, ClassVar, Final, Literal, Self

from pydantic import Field, field_validator, model_validator

from mosaic.core.pipeline.file_digest import file_digest
from mosaic.core.pipeline.entry_claim import claim_run_root, phase_activity
from mosaic.core.pipeline.identity_scheme import write_identity_scheme
from mosaic.core.pipeline.models import model_run_root
from mosaic.core.pipeline.op_identity import OP_IDENTITY_SCHEME
from mosaic.core.pipeline.ops import Op, OpIdentity, register_op
from mosaic.core.json_value import JsonValue
from mosaic.core.params import (
    HASH_EXCLUDE,
    IDENTITY_TERM,
    Declared,
    Params,
    has_fields,
)
from mosaic.tracking.common.override_keys import (
    colliding_overrides,
    hydra_config_path,
    refuse_colliding_overrides,
)
from mosaic.tracking.common.params import DEVICE_INDEX_NOTE
from mosaic.tracking.common.training_progress import epoch_reporter
from mosaic.tracking.model_refs import (
    observed_model_source,
    resolve_model,
    resolve_model_set,
)
from mosaic.tracking.ops._common import (
    ensure_models_root,
    fingerprint_dataset,
    resolve_training_data,
)
from mosaic.tracking.ops.train import finalize_training
from mosaic.tracking.ops.trained_models import linked_training_complete
from mosaic.tracking.ops._train_descriptions import (
    BASE_MODEL_DESCRIPTION,
    EPOCHS_DESCRIPTION,
    IDLE_TIMEOUT_DESCRIPTION,
    LOADER_WORKERS_DESCRIPTION,
    MAX_RUNTIME_DESCRIPTION,
)
from mosaic.tracking.litpose.templates import default_config_path
from mosaic.tracking.litpose.training import (
    LITPOSE_LOADER_WORKER_KEY,
    litpose_device_placement,
)
from mosaic.tracking.litpose.version import TRAIN_LITPOSE_KIND

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline._utils import ResolvedScope
    from mosaic.core.pipeline.job import JobContext

TRAIN_LITPOSE_VERSION: str = "0.1"

LitposeModelType = Literal[
    "heatmap", "heatmap_mhcrnn", "regression", "heatmap_multiview_transformer"
]
"""Which prediction head. ``heatmap_mhcrnn`` adds temporal context over five
frames; the multiview transformer is for synchronized cameras."""


_PROJECT_DESCRIPTION = (
    "A Lightning Pose project directory, written with the labeled data to "
    "train on. Its config.yaml supplies only the data half of the training "
    "configuration."
)

_BASE_CONFIG_DESCRIPTION = (
    "The complete Lightning Pose config to train from, dataset-relative or "
    "absolute. Unset uses the template config included with mosaic. The "
    "project's own config.yaml supplies the data half and is merged over "
    "it."
)

_MODEL_TYPE_DESCRIPTION = (
    "Which prediction head trains. heatmap_mhcrnn adds temporal context "
    "over five frames. The multiview transformer is for synchronized "
    "cameras."
)

_BACKBONE_DESCRIPTION = (
    "The feature extractor. Defaults to a ResNet-50 pretrained on animal "
    "pose rather than ImageNet."
)

_LITPOSE_OVERRIDES_DESCRIPTION = (
    "Hydra key=value overrides applied last, for anything Lightning Pose "
    "exposes with no field here. A key set here wins over base_model and "
    "device, which only default their keys. A key naming model.model_type, "
    "model.backbone or training.max_epochs is refused, and so is the model or "
    "training section that holds them: set model_type, backbone or max_epochs "
    "instead. The data-loader worker count is refused here: set num_workers, "
    "which leaves the run identity alone."
)

_DEVICE_DESCRIPTION = (
    "Which CUDA devices train the model, as a comma-separated list of "
    "indices. auto takes whatever Lightning Pose finds. There is no cpu "
    "setting: Lightning Pose fixes its trainer's accelerator to gpu."
) + DEVICE_INDEX_NOTE


_TYPED_PATHS: Final[Mapping[str, str]] = {
    "model.model_type": "set model_type instead",
    "model.backbone": "set backbone instead",
    "training.max_epochs": "set max_epochs instead",
}
"""The config paths a field sets, each with the field to set instead."""


class TrainLitposeParams(Params):
    """Parameters for the ``train-litpose`` op."""

    project: Annotated[
        str,
        Declared(
            _PROJECT_DESCRIPTION, descriptive_name="Lightning Pose project folder"
        ),
    ]
    # A location, left out of identity_dump(). The file's content digest enters
    # the payload instead, distinguishing two configs at one path and
    # unifying one config reachable at two paths. See the extra argument of
    # train_run_id.
    base_config: Annotated[
        str,
        IDENTITY_TERM,
        Declared(_BASE_CONFIG_DESCRIPTION, descriptive_name="Base configuration file"),
    ] = ""
    base_model: Annotated[
        str,
        Declared(BASE_MODEL_DESCRIPTION, descriptive_name="Weights to fine-tune from"),
    ] = ""
    model_type: Annotated[
        LitposeModelType,
        Declared(_MODEL_TYPE_DESCRIPTION, descriptive_name="Prediction head"),
    ] = "heatmap"
    backbone: Annotated[
        str,
        Declared(
            _BACKBONE_DESCRIPTION,
            examples=["resnet50_animal_ap10k", "resnet50"],
            descriptive_name="Backbone network",
        ),
    ] = "resnet50_animal_ap10k"
    max_epochs: Annotated[
        int,
        Declared(
            EPOCHS_DESCRIPTION,
            unit="epochs",
            descriptive_name="Maximum training length",
        ),
    ] = 300
    litpose_overrides: Annotated[
        dict[str, JsonValue] | None,
        Declared(
            _LITPOSE_OVERRIDES_DESCRIPTION,
            descriptive_name="Lightning Pose configuration overrides",
        ),
    ] = None
    device: Annotated[
        str,
        HASH_EXCLUDE,
        Declared(
            _DEVICE_DESCRIPTION,
            examples=["auto", "0", "0,1"],
            descriptive_name="Compute device",
        ),
    ] = "auto"
    idle_timeout: Annotated[
        float,
        HASH_EXCLUDE,
        Declared(
            IDLE_TIMEOUT_DESCRIPTION,
            unit="s",
            descriptive_name="Maximum time without output",
        ),
    ] = 1800
    max_runtime: Annotated[
        float | None,
        HASH_EXCLUDE,
        Declared(
            MAX_RUNTIME_DESCRIPTION, unit="s", descriptive_name="Maximum run time"
        ),
    ] = None
    num_workers: Annotated[
        int | None,
        HASH_EXCLUDE,
        Field(ge=0),
        Declared(
            LOADER_WORKERS_DESCRIPTION,
            examples=[4, 8],
            descriptive_name="Number of data loading processes",
        ),
    ] = None

    # A consumer that sets the device itself narrows the field out of the model it
    # exposes; the check then has nothing to check there, and still runs here.
    @field_validator("device", check_fields=False)
    @classmethod
    def _device_is_usable(cls, value: str) -> str:
        """Refuse a device Lightning Pose cannot be given, at submit time.

        :func:`~mosaic.tracking.litpose.training.litpose_device_placement` is
        the translation, and calling it here is what lets mosaic-api answer an
        unusable spelling with a 422 rather than leaving it to fail on a GPU
        node once the job is scheduled.
        """
        _ = litpose_device_placement(value)
        return value

    @field_validator("litpose_overrides", check_fields=False)
    @classmethod
    def _worker_count_is_not_an_override(
        cls, value: dict[str, JsonValue] | None
    ) -> dict[str, JsonValue] | None:
        """Refuse the loader worker count in the hashed bag, naming its field.

        Everything in *litpose_overrides* reaches the run identity, so a worker
        count set there mints a new identifier and retrains a model that
        nothing about has changed. *num_workers* is the one route to it. A
        ``+``, ``++`` or ``~`` before the key names the same path.
        """
        if value and any(
            hydra_config_path(key) == LITPOSE_LOADER_WORKER_KEY for key in value
        ):
            msg = (
                f"litpose_overrides may not set {LITPOSE_LOADER_WORKER_KEY}: set "
                "num_workers instead, which does not retrain the model when it "
                "changes."
            )
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _written_keys_are_not_overridden(self) -> Self:
        """Refuse a ``litpose_overrides`` key that a typed field sets.

        The bag is merged last, so a key naming ``model.model_type``,
        ``model.backbone`` or ``training.max_epochs`` wins over the field. The run
        identity then holds both, the progress total and the model index read the
        typed epochs, and the epoch-coupled keys stay derived from them.
        ``base_model`` and ``device`` only default ``model.checkpoint`` and
        ``training.num_gpus``, and a key of the epoch-coupled set overrides one
        derived key alone, so the bag may set those. A subclass without
        ``litpose_overrides`` returns without a verdict.
        """
        if not has_fields(self, "litpose_overrides"):
            return self
        collisions = colliding_overrides(
            self.litpose_overrides or {}, _TYPED_PATHS, path_of=hydra_config_path
        )
        refuse_colliding_overrides("litpose_overrides", collisions)
        return self


@register_op
class TrainLitposeOp(Op[TrainLitposeParams]):
    """Train a Lightning Pose model, registering the directory it produces."""

    kind = TRAIN_LITPOSE_KIND
    category = "train"
    domain = "tracking"
    version = TRAIN_LITPOSE_VERSION
    scope_takes = "none"
    scope_camera = "refuses"
    scope_dependent = False
    Params = TrainLitposeParams
    resource_class: ClassVar[str] = "gpu"

    def target(self, params: TrainLitposeParams, scope: ResolvedScope) -> str:
        return f"litpose-train-{params.model_type}"

    def plan_identity(
        self,
        ds: Dataset,
        params: TrainLitposeParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        """What this run, and the model it produces, will be called.

        The base config enters the identity as a content digest, because two
        projects trained under different configs are different models.
        *require_data* separates planning from execution; see
        :func:`~mosaic.tracking.ops.train.planned_train_identity`.
        """
        from mosaic.tracking.ops.train import planned_train_identity

        base_config = (
            Path(ds.resolve_path(params.base_config))
            if params.base_config
            else default_config_path()
        )
        return planned_train_identity(
            ds,
            kind=self.kind,
            version=self.version,
            params=params,
            data_path=resolve_training_data(ds, params.project),
            fingerprint=fingerprint_dataset,
            base_model=params.base_model,
            extra={"config": file_digest(base_config)},
            require_data=require_data,
        )

    def run(
        self,
        ds: Dataset,
        params: TrainLitposeParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        from mosaic.tracking.litpose.training import train_litpose

        ensure_models_root(ds)
        project = resolve_training_data(ds, params.project)
        # Named or vendored, resolved once: the digest below and the trainer must
        # read the same file, and the identity is over its contents.
        base_config = (
            Path(ds.resolve_path(params.base_config))
            if params.base_config
            else default_config_path()
        )

        base_run_id = ""
        base_digest = ""
        base_origin = ""
        overrides: dict[str, JsonValue] = dict(params.litpose_overrides or {})
        if params.base_model:
            base = resolve_model(ds, params.base_model, self.kind)
            base_run_id = base.model_id
            base_digest = base.digest
            base_origin = observed_model_source(base).get("model_source", "")
            weights = base.artifacts[0].file_for("weights")
            if weights is not None:
                overrides.setdefault("model.checkpoint", str(weights))

        run_id = self.plan_identity(ds, params, scope, require_data=False).run_id
        ctx.set_run_id(run_id)
        ctx.expect_entries(None)
        if not overwrite and linked_training_complete(ds, self.kind, run_id):
            print(f"[{self.kind}] {run_id} already trained; reusing it.")
            ctx.cache_hit()
            return run_id
        # Before training, never after: see TrainPoseOp.run.
        data_fingerprint = fingerprint_dataset(project)
        ctx.set_total(params.max_epochs)
        run_root = model_run_root(ds, self.kind, run_id)
        run_root.mkdir(parents=True, exist_ok=True)
        marker = claim_run_root(
            ds,
            ctx.execution_id,
            run_root,
            self.kind,
            params.idle_timeout,
            doing="training",
        )
        write_identity_scheme(run_root, OP_IDENTITY_SCHEME)

        produced = train_litpose(
            project,
            run_root,
            base_config=base_config,
            model_type=params.model_type,
            backbone=params.backbone,
            max_epochs=params.max_epochs,
            device=params.device,
            num_workers=params.num_workers,
            overrides=overrides,
            idle_timeout=params.idle_timeout,
            max_runtime=params.max_runtime,
            cancel_check=ctx.cancel_token.is_cancelled,
            on_activity=phase_activity(ctx, run_root, marker, params.idle_timeout),
            on_output=epoch_reporter(ctx, params.max_epochs),
        )
        ctx.check_cancel()

        # Read the model type back off the artifact rather than echoing the
        # request, and let resolution be the check that it is loadable.
        resolved = resolve_model_set(None, [str(produced)], "litpose")
        weights = resolved.artifacts[0].file_for("weights")

        finalize_training(
            ds,
            self.kind,
            run_id,
            run_root,
            params,
            params.base_model,
            base_run_id,
            base_digest,
            weights if weights is not None else produced,
            # Lightning Pose copies its labelled-image predictions into the
            # model directory once training finishes. A run that never
            # validated leaves none, and finalize_training then records the
            # empty string, which is the honest answer; the config that used to
            # be recorded here always exists and never holds a metric.
            produced / "predictions_pixel_error.csv",
            params.max_epochs,
            artifact_shape="directory",
            artifact_path=produced,
            model_type=resolved.model_type,
            data_path=project,
            data_fingerprint=data_fingerprint,
            base_origin=base_origin,
        )
        return run_id
