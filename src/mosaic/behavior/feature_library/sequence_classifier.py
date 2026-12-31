"""``sequence-classifier``: a neural network that labels each frame of a series.

A head from the registry of :mod:`~mosaic.behavior.feature_library.sequence_heads`
(``tcn``, ``gru``, ``mlp``, or one registered in Python) reads the frames of a series
and writes a probability for each class at every frame. The classifier fits it on
runs of consecutive labeled frames and predicts each series whole.

**Series.** A table is read as series: one per ``id``, or one per ordered pair
(``id1``, ``id2``, ``perspective``) when it has no ``id``. A series is cut where its
frames are not consecutive, and the network never convolves or recurs across the cut.

**Perspective.** A pair table holds each pair as two series, one per perspective, and
the network runs over both. ``perspective`` names the one to predict: the other
perspective's series cost no pass, and the output holds that perspective's rows alone,
the rows that ``evaluate-labels`` and ``tune-threshold`` read with the same
``perspective``. It changes the prediction only, and fitting reads every series.

**Fitting.** The entries that the ``templates`` run assigned to ``train`` train, on
the runs of consecutive frames of their series that ``labels`` covers. A batch is a
set of random crops of whole runs, and the drawn templates are not read. Frames are
standardized by the mean and standard deviation of the training frames, which the
model stores. The ``templates`` run names the training set, so the run id does not
cover the step's scope: the step fits once, on the train entries it names, and a
wider scope applies the stored model to the new entries and fits nothing again. The
first run has to be asked for over a scope that holds the train entries. A model
fitted elsewhere is applied through ``model``.

**Cross-validation.** With ``cv_folds`` the training entries are dealt into folds as
``xgboost`` deals them, one model is fitted without each fold, and an entry of a fold
is scored by the model that did not see it, and an entry outside the training set by
the model fitted on all of it. ``cv_folds.parquet`` lists the folds.

**Cross-validation by block.** ``cv_unit="block"`` holds out blocks of frames instead of
whole sequences, so that a dataset with one training sequence is still cross-validated.
Each training entry is cut into ``cv_blocks_per_sequence`` contiguous blocks that tile
the frames from the first to the last labeled frame of any of its series (the frames
the step's inputs hold, so the cut does not depend on the scope or on the order the
entries arrive in), differing in length by at most one frame. The blocks of all entries
are ordered by the sha256 of ``[cv_seed, group, sequence, block]`` and dealt to the folds
in turn. The model of a fold trains on the labeled runs of every entry minus the blocks
of that fold and ``cv_gap_frames`` frames on each side of them; a piece of a run that this
leaves shorter than ``min_run`` does not train. A row is scored by the model of the fold
whose block holds its ``frame``, an unlabeled frame between two labeled ones included.
Only the frames outside every block, which no label covers, and the entries outside the
training set are scored by the model fitted on all of it, so every labeled frame of a
training entry is out of fold. The network predicts each series whole for every model
that scores some of its rows, so a block-mode apply costs up to one pass per fold more.
``cv_folds.parquet`` then has one row per block, with its ``start`` and ``stop`` frames
(half-open) beside ``fold``.

**Warm start.** ``init_from`` names a ``sequence-classifier`` run whose full model
every model of the fit starts from: its weights and the mean and standard deviation it
standardizes by. The head, its options apart from ``dropout``, and the columns must be
the source's. The labels may hold a subset of the source's classes, and the fit keeps
every source class in its output, a class absent from the runs with weight 0. A source
whose lineage trained on an entry this run holds out is refused: a test entry of the
templates run, or under ``cv_folds`` a train entry.

**Determinism.** The same params and inputs fit the same model on a CPU at one
thread count. A GPU repeats on the same machine with the settings below, and is
not promised to give the CPU's bytes. ``device`` is part of the run id for this
reason, and ``torch``'s version is recorded with the model and not hashed.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Annotated,
    ClassVar,
    Final,
    Literal,
    NotRequired,
    Self,
    TypedDict,
    final,
    override,
)

import numpy as np
import pandas as pd
from pydantic import (
    Field,
    SerializeAsAny,
    ValidationInfo,
    field_validator,
    model_validator,
)

from mosaic.core.pipeline.behavior_reads import BEHAVIOR_ROOT
from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.params import HASH_EXCLUDE, Declared
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.pipeline.index import DatasetRoots, feature_run_root
from mosaic.core.pipeline.inventory.params import (
    RunKey,
    RunParams,
    features_roots,
    read_run_params,
    run_key_of,
    upstream_runs,
)
from mosaic.core.pipeline.column_contract import (
    META_COLUMNS_KEPT,
    Column,
    Payload,
    Prefix,
    Provides,
    Requirement,
)
from mosaic.core.pipeline.loading import labels_for_rows
from mosaic.core.pipeline.memory_need import (
    MemoryNeed,
    StepInput,
    UnknownMemoryNeed,
)
from mosaic.core.pipeline.types import (
    COLUMNS,
    DependencyLookup,
    GlobalModelParams,
    GroundTruthLabelsSource,
    InputRequire,
    Inputs,
    InputStream,
    JoblibArtifact,
    JoblibLoadSpec,
    LabeledTemplatesRef,
    Result,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.storage_names import feature_slug_of
from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.core.revision_labels import LabelInput
from mosaic.optional_dependency import OptionalModule, Prerequisite

from .classifier_common import (
    FOLD_TABLE_FILE,
    DEFAULT_CLASS_DESCRIPTION,
    CvBlocksPerSequence,
    CvContinuousGroups,
    CvRecord,
    CvGapFrames,
    CvGroupBy,
    CvSeed,
    CvUnit,
    DecisionThreshold,
    FitReporting,
    FoldLookup,
    RunFolds,
    assemble_prediction,
    block_rows,
    check_cross_validation,
    continuous_groups_of_training,
    cv_record,
    deal_runs,
    drop_unused_cv_settings,
    scoring_folds,
    standardize,
    stored_folds,
)
from .helpers import (
    check_memory_headroom,
    ensure_columns,
    refuse_repeated_series_rows,
    entries_of_templates,
    train_entries_and_labeled_rows_of_templates,
    write_bundle,
)
from .registry import register_feature
from .sequence_heads import (
    HeadConfig,
    assemble_network,
    get_head,
    head_names,
    head_source_digest,
    network_reach,
)
from .sequence_series import (
    FIT_MEMORY_ADVICE,
    collect_runs,
    labeled_rows_memory_need,
    labeled_rows_preflight,
    predict_series,
    rebuild_network,
    reference_in,
    templates_train_entries,
)
from .sequence_training import (
    Sampler,
    TrainingRun,
    apply_device_for,
    class_weights,
    cross_entropy_loss,
    deterministic_torch,
    fit_peak_bytes,
    network_state,
    predict_probabilities,
    run_statistics,
    seed_torch,
    stack_runs,
    sub_seed,
    torch_threads,
    train_network,
)

if TYPE_CHECKING:
    import numpy.typing as npt
    from torch import nn

    from mosaic.core.dataset import Dataset

log = logging.getLogger(__name__)

TORCH: Final = OptionalModule("torch", "deep-learning", "the sequence classifier")
"""The torch package, imported when the first model is fitted or applied."""

MIN_STD: Final = 1e-6
"""A column with less spread than this standardizes by 1, as a constant column does."""

_TARGET_ROW_BYTES: Final = np.dtype(np.intp).itemsize
"""The bytes of one frame's target, a class index."""


def fit_environment(torch_version: str, device: str) -> dict[str, str]:
    """Record what fitted the models, which no run id names.

    Reading the GPU name starts CUDA, so a fit calls this inside
    ``deterministic_torch``, after that block has set the cuBLAS variable.

    Args:
        torch_version: The version of torch that fitted.
        device: The ``device`` the fit trained on.
    """
    import torch

    gpu = (
        torch.cuda.get_device_name()
        if device == "cuda" and torch.cuda.is_available()
        else ""
    )
    return {
        "torch": torch_version,
        "cuda": str(torch.version.cuda),
        "device": device,
        "gpu": gpu,
    }


def class_indices(
    labels: npt.NDArray[np.intp], classes: Sequence[int]
) -> npt.NDArray[np.intp]:
    """Give each label its position in ``classes``.

    Args:
        labels: The class labels of the frames of one run.
        classes: The classes in index order.

    Returns:
        The index of each label in ``classes``.

    Raises:
        ValueError: A label is not among the classes.
    """
    known = np.asarray(classes, dtype=np.intp)
    order = np.argsort(known, kind="stable")
    where = np.searchsorted(known, labels, sorter=order)
    indices = order[np.minimum(where, len(known) - 1)].astype(np.intp)
    missing = known[indices] != labels
    if missing.any():
        msg = (
            f"label {int(labels[missing][0])} is not among the classes {list(classes)}"
        )
        raise ValueError(msg)
    return indices


def _training_runs(
    pieces: list[tuple[TrainingRun[np.intp], int, int]],
) -> list[TrainingRun[np.intp]]:
    """Return the pieces of runs that a fold's model trains on as runs of their own."""
    return [
        run
        if start == 0 and stop == len(run.y)
        else TrainingRun(
            run.entry,
            run.x[start:stop],
            run.y[start:stop],
            None if run.first_frame is None else run.first_frame + start,
        )
        for run, start, stop in pieces
    ]


def _without_dropout(options: Mapping[str, object]) -> dict[str, object]:
    """Return head options less ``dropout``, which a warm start may change."""
    return {name: value for name, value in options.items() if name != "dropout"}


def _head_options_of(bundle: SequenceClassifierBundle) -> dict[str, object]:
    """Return the head options of *bundle* less ``dropout``, with the defaults it omits.

    A bundle fitted before refinement stages existed holds no ``stages`` option.
    """
    config = get_head(bundle["head"]).config.model_validate(bundle["head_config"])
    return _without_dropout(config.model_dump())


# --- Warm-start lineage ---


def _lineage_train_entries(
    feature: str, roots: DatasetRoots, source: RunKey
) -> set[tuple[str, str]]:
    """Return the entries that a ``sequence-classifier`` run and its lineage trained on.

    The ``templates`` train entries of the run, of each run its ``init_from``
    chain names, and of each ``sequence-classifier`` run upstream of them. A
    run elsewhere upstream whose params or templates cannot be read ends that
    branch of the walk.

    Args:
        feature: The name of the warm-started feature, for the message.
        roots: The roots of the dataset that holds the runs.
        source: The run, as its storage directory and run id.

    Raises:
        ValueError: A run on the ``init_from`` chain has no readable
            ``params.json``, or its templates provenance cannot be read. It may
            have trained on any entry.
    """
    cache: dict[RunKey, RunParams | None] = {}
    seen: set[tuple[str, str]] = set()
    chain: list[RunKey] = []
    link: RunKey | None = source
    while link is not None and link not in chain:
        chain.append(link)
        read = read_run_params(feature_run_root(roots, *link))
        cache[link] = read.params
        if read.params is None:
            found: list[tuple[str, str]] | str = read.finding
        else:
            found = templates_train_entries(roots, read.params)
        if isinstance(found, str):
            msg = (
                f"[{feature}] the init_from chain holds the run {link[0]}/{link[1]}, "
                f"and {found}, so the entries it trained on are unknown and may be "
                "ones this run holds out"
            )
            raise ValueError(msg)
        seen.update(found)
        assert read.params is not None
        link = reference_in(read.params, "init_from")
    for run, params in upstream_runs(roots, chain, cache):
        if run in chain or params is None:
            continue
        if feature_slug_of(run[0]) != feature:
            continue
        entries = templates_train_entries(roots, params)
        if not isinstance(entries, str):
            seen.update(entries)
    return seen


# --- Model artifact ---


class SequenceClassifierModel(TypedDict):
    """One fitted network: the statistics it standardizes by and its weights.

    ``fold`` is the fold it was fitted without, ``None`` for the model fitted on
    every training run. ``weights`` holds the parameters and buffers of the
    network by name, as numpy arrays.
    """

    fold: int | None
    mean: list[float]
    std: list[float]
    weights: dict[str, npt.NDArray[np.float32]]


class SequenceClassifierBundle(TypedDict):
    """What a fit leaves: the models and what is needed to rebuild their network."""

    version: str
    head: str
    head_config: dict[str, object]
    head_revision: int
    head_source_digest: str
    input_dropout: float
    clip: float
    columns: list[str]
    classes: list[int]
    models: list[SequenceClassifierModel]
    environment: dict[str, str]
    cv: NotRequired[CvRecord]


class SequenceClassifierModelArtifact(JoblibArtifact[SequenceClassifierBundle]):
    """Fitted sequence-classifier bundle (sequence_classifier_model.joblib)."""

    feature: str = "sequence-classifier"
    pattern: str = "sequence_classifier_model.joblib"
    load: JoblibLoadSpec = Field(default_factory=JoblibLoadSpec)


# --- Parameters ---

_TEMPLATES_DESCRIPTION = (
    "The extract-labeled-templates run whose train entries the model fits on. "
    "Only its template_provenance.parquet is read: the model trains on the "
    "frame runs of those entries, not on the sampled templates. An entry the "
    "run lists as test, or does not list, never trains. The step's scope is not "
    "part of its identity: a wider scope applies the fit it has and does not fit "
    "again. Mutually exclusive with model."
)

_MODEL_DESCRIPTION = (
    "A pre-fitted SequenceClassifierModelArtifact to load instead of training. "
    "Mutually exclusive with templates."
)

_INIT_FROM_DESCRIPTION = (
    "A sequence-classifier run whose network and standardization the fit starts "
    "from, with the same head, options apart from dropout, and columns, labels "
    "holding a subset of its classes, and no training on this run's held-out "
    "entries in it or its own init_from."
)

_LABELS_DESCRIPTION = (
    "The per-frame ground-truth labels that the frames of the training entries "
    "are aligned to. A frame no label covers is left out of training. Required "
    "with templates."
)

COLUMNS_DESCRIPTION = (
    "The payload columns the network reads, in this order. Unset, every numeric "
    "payload column of the inputs. A narrow set can beat a wide one, so compare "
    "sets by cross-validated score."
)

HEAD_DESCRIPTION = (
    "The network. A built-in head is tcn (dilated convolutions), gru (a "
    "bidirectional GRU), mlp (each frame by itself), transformer (attention "
    "within blocks of frames) or unet (convolutions at halving time "
    "resolutions). A recipe names an installed head too: an entry point of the "
    "group mosaic.sequence_heads whose name is the head's name. A head "
    "registered in Python with register_head exists only in the process that "
    "registered it."
)

HEAD_CONFIG_DESCRIPTION = (
    "The options of the chosen head. Unset, the head's defaults. Every head "
    "takes stages (1): each stage after the head is a default tcn that refines "
    "the logits before it, trains on a loss of its own and adds 63 frames of "
    "reach on each side. tcn takes hidden (128), blocks (6), kernel_size (3, "
    "odd) and dropout (0.3). gru takes hidden (128), layers (2), bidirectional "
    "(true) and dropout (0.3). mlp takes hidden (128), layers (2) and dropout "
    "(0.3). transformer takes hidden (128), layers (4), attention_heads (4, a "
    "divisor of hidden), window (64), kernel_size (5, odd) and dropout (0.1): "
    "each frame attends to its block of window frames and the blocks on either "
    "side, and reads kernel_size // 2 + (layers + 1) * window - 1 frames on each "
    "side, 321 by default. unet takes hidden (64), depth (4), kernel_size (5, "
    "odd) and dropout (0.3): each of depth levels convolves twice and halves the "
    "frames, and it reads at most (4 * (kernel_size // 2) + 1) * (2**depth - 1) "
    "frames on each side, 135 by default."
)

HEAD_REVISION_DESCRIPTION = (
    "A number that the author of a head registered in Python raises when its "
    "code changes, so that a changed head is a new run. A built-in head ignores "
    "it, because the version of the step names its code."
)

INPUT_DROPOUT_DESCRIPTION = "Dropout applied to the input frames while training."

CLIP_DESCRIPTION = (
    "Standardized values are limited to this many standard deviations on both "
    "sides, so that an outlier frame does not dominate a batch."
)

_CLASS_WEIGHT_DESCRIPTION = (
    "How the loss weighs a class. balanced weights it by the inverse of its "
    "frequency, sqrt by the square root of that, none equally. Each is scaled to "
    "a mean of 1 over the classes of the training runs."
)

_LABEL_SMOOTHING_DESCRIPTION = (
    "The share of each training target spread evenly over the classes, which "
    "keeps the network from growing too sure of a label. 0 trains on the labels "
    "as they are."
)

_PERSPECTIVE_DESCRIPTION = (
    "Which perspective of a pair input to predict. Set, the series of the other "
    "perspective cost no network pass and the output holds the rows of this "
    "perspective alone, as evaluate-labels and tune-threshold read them with the "
    "same perspective. An input without a perspective column is refused. Unset, "
    "every series is predicted."
)

CROP_LENGTH_DESCRIPTION = (
    "The longest crop of a run in a training batch. A batch is cut to its "
    "shortest crop."
)

BATCH_SIZE_DESCRIPTION = "The crops in a training batch."

STEPS_DESCRIPTION = "How long each model trains, counted in batches."

LEARNING_RATE_DESCRIPTION = "The peak learning rate of the one-cycle schedule."

WEIGHT_DECAY_DESCRIPTION = "The weight decay of the AdamW optimizer."

PCT_START_DESCRIPTION = "The share of the steps that the learning rate climbs for."

GRAD_CLIP_DESCRIPTION = "The norm that gradients are clipped to."

MIN_RUN_DESCRIPTION = (
    "The shortest run of consecutive labeled rows that trains. A shorter run is "
    "left out."
)

RANDOM_STATE_DESCRIPTION = (
    "The random seed of the batches, the initial weights and the dropout. The "
    "model fitted on every training run uses it as it is, and each fold's model "
    "a seed derived from it."
)

_CV_FOLDS_DESCRIPTION = (
    "Unset, one model is fitted and scores every entry. Set to K (at least 2), "
    "the training entries of the templates are dealt into K folds and K more "
    "models are fitted, each on the training runs outside one fold. A training "
    "entry is then scored by the model that did not see it, and every other "
    "entry by the model fitted on all training runs. The fold of each entry is "
    "in cv_folds.parquet. With cv_unit block, the folds hold out blocks of frames "
    "and not whole entries. Needs templates and is refused beside model."
)

DEVICE_DESCRIPTION = (
    "Where the network trains. cuda needs a CUDA device and fails without one. "
    "The device is part of the run id, since a GPU and a CPU need not give one "
    "model. The step is offered to a GPU worker whichever it is."
)

APPLY_DEVICE_DESCRIPTION = (
    "Where a fitted network predicts. auto predicts on device when CUDA is "
    "available there and on the CPU otherwise. cpu and cuda force a device. "
    "It changes the time of an apply and not the model, so it is not part of the "
    "run id. Probabilities agree across devices to about 1e-5."
)

N_THREADS_DESCRIPTION = (
    "The CPU threads a fit or an apply uses. It changes the time, not the model "
    "beyond rounding, so it is not part of the run id. One thread makes a CPU fit "
    "repeat across machines."
)


@final
@register_feature
class SequenceClassifier(FitReporting):
    """Neural sequence classifier: a registered head on runs of consecutive frames.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.sequence_classifier.SequenceClassifier.Params`.
    """

    category = "global"
    costly_fit = True  # a superseded-run cleanup keeps its runs
    resource_class = "gpu"
    fitted_model_fields = ("model",)
    name = "sequence-classifier"
    # 0.2: the run id no longer covers the step's scope. The ``templates`` run names
    # the training set, so a wider scope applies the fit it has.
    # 0.3: ``label_id``, ``chunk_id`` and ``interaction_id``, label and counter
    # columns, are no longer fitted when ``columns`` is unset
    # (``BOOKKEEPING_COLS``).
    version = "0.3"
    parallelizable = False  # one loaded network per instance, and a pass is a series
    # The fit streams the step's inputs but trains only on the entries that
    # ``templates`` assigned to train, and skips the others before touching state.
    scope_dependent = False
    fit_set_pinned_by: ClassVar[str] = "templates"
    # A run given a ``model`` fits nothing, and ``__init__`` clears this for it.
    fits = True  # learns a network
    relates: RelatesLevel = "none"
    accepts_overlap = False  # reads each series as its own sequence
    consumed_roots: tuple[str, ...] = (BEHAVIOR_ROOT,)
    prerequisites: tuple[Prerequisite, ...] = (TORCH,)
    emits: EmitsLevel = "as-input"
    follows_ids: bool = True
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    requires: ClassVar[tuple[Requirement, ...]] = (Payload(), Column(COLUMNS.frame_col))
    provides: ClassVar[Provides] = Provides(
        adds=(Prefix("prob_"), Column("predicted_label")),
        conditional=META_COLUMNS_KEPT,
    )
    ModelArtifact = SequenceClassifierModelArtifact

    @staticmethod
    def temporal_reach(params: SequenceClassifier.Params) -> int | None:
        """Frames on each side that the network reads of its input, the step's own reach.

        The head's reach and that of its refinement stages. ``None`` for a head
        whose reach no option bounds (a GRU), or one that is not registered in the
        process that asks.
        """
        try:
            return network_reach(params.head, params.head_options())
        except ValueError:
            return None

    @staticmethod
    def temporal_reach_by_option() -> dict[str, int | None]:
        """The reach of each registered head at its own defaults.

        What the catalog reports, because the step's reach is that of the head
        its params choose and the default head is a GRU.
        """
        reaches: dict[str, int | None] = {}
        for name in head_names():
            head = get_head(name)
            try:
                reaches[name] = head.temporal_reach(head.config())
            except ValueError:
                # Options with a required field: no default config to read.
                reaches[name] = None
        return reaches

    class Inputs(Inputs[Result]):
        _require: ClassVar[InputRequire] = "nonempty"

    class Params(
        GlobalModelParams[SequenceClassifierModelArtifact, LabeledTemplatesRef]
    ):
        templates: Annotated[
            LabeledTemplatesRef | None,
            Declared(_TEMPLATES_DESCRIPTION, descriptive_name="Templates to fit on"),
        ] = None
        model: Annotated[
            SequenceClassifierModelArtifact | None,
            Declared(_MODEL_DESCRIPTION, descriptive_name="Trained model to use"),
        ] = Field(default_factory=SequenceClassifierModelArtifact)
        init_from: Annotated[
            SequenceClassifierModelArtifact | None,
            Declared(
                _INIT_FROM_DESCRIPTION, descriptive_name="Classifier run to start from"
            ),
        ] = None
        labels: Annotated[
            GroundTruthLabelsSource | None,
            Declared(_LABELS_DESCRIPTION, descriptive_name="Labels to use"),
        ] = None
        columns: Annotated[
            list[str] | None,
            Field(min_length=1),
            Declared(COLUMNS_DESCRIPTION, descriptive_name="Columns to use"),
        ] = None
        # --- Network ---
        head: Annotated[
            str, Declared(HEAD_DESCRIPTION, descriptive_name="Network architecture")
        ] = "gru"
        head_config: Annotated[
            SerializeAsAny[HeadConfig] | None,
            Declared(HEAD_CONFIG_DESCRIPTION, descriptive_name="Network options"),
        ] = None
        head_revision: Annotated[
            int,
            Field(ge=0),
            Declared(
                HEAD_REVISION_DESCRIPTION, descriptive_name="Custom network revision"
            ),
        ] = 0
        input_dropout: Annotated[
            float,
            Field(ge=0.0, lt=1.0),
            Declared(INPUT_DROPOUT_DESCRIPTION, descriptive_name="Input dropout rate"),
        ] = 0.1
        clip: Annotated[
            float,
            Field(gt=0.0),
            Declared(CLIP_DESCRIPTION, descriptive_name="Limit on standardized values"),
        ] = 10.0
        # --- Training ---
        class_weight: Annotated[
            Literal["sqrt", "balanced", "none"],
            Declared(_CLASS_WEIGHT_DESCRIPTION, descriptive_name="Class weighting"),
        ] = "sqrt"
        label_smoothing: Annotated[
            float,
            Field(ge=0.0, lt=1.0),
            Declared(_LABEL_SMOOTHING_DESCRIPTION, descriptive_name="Label smoothing"),
        ] = 0.0
        crop_length: Annotated[
            int,
            Field(ge=2),
            Declared(
                CROP_LENGTH_DESCRIPTION,
                unit="frames",
                descriptive_name="Maximum training crop length",
            ),
        ] = 1024
        batch_size: Annotated[
            int,
            Field(ge=1),
            Declared(BATCH_SIZE_DESCRIPTION, descriptive_name="Batch size"),
        ] = 16
        steps: Annotated[
            int,
            Field(ge=1),
            Declared(
                STEPS_DESCRIPTION, unit="steps", descriptive_name="Training length"
            ),
        ] = 2500
        learning_rate: Annotated[
            float,
            Field(gt=0.0),
            Declared(LEARNING_RATE_DESCRIPTION, descriptive_name="Learning rate"),
        ] = 1e-3
        weight_decay: Annotated[
            float,
            Field(ge=0.0),
            Declared(WEIGHT_DECAY_DESCRIPTION, descriptive_name="Weight decay"),
        ] = 1e-3
        pct_start: Annotated[
            float,
            Field(gt=0.0, lt=1.0),
            Declared(
                PCT_START_DESCRIPTION, descriptive_name="Learning rate warmup fraction"
            ),
        ] = 0.1
        grad_clip: Annotated[
            float,
            Field(gt=0.0),
            Declared(GRAD_CLIP_DESCRIPTION, descriptive_name="Maximum gradient norm"),
        ] = 1.0
        min_run: Annotated[
            int,
            Field(ge=2),
            Declared(
                MIN_RUN_DESCRIPTION,
                unit="frames",
                descriptive_name="Minimum labeled run length",
            ),
        ] = 64
        random_state: Annotated[
            int, Declared(RANDOM_STATE_DESCRIPTION, descriptive_name="Random seed")
        ] = 42
        cv_folds: Annotated[
            int | None,
            Field(ge=2),
            Declared(
                _CV_FOLDS_DESCRIPTION,
                descriptive_name="Number of cross-validation folds",
            ),
        ] = None
        cv_seed: CvSeed = 0
        cv_unit: CvUnit = "sequence"
        cv_blocks_per_sequence: CvBlocksPerSequence = None
        cv_gap_frames: CvGapFrames = 0
        cv_group_by: CvGroupBy = None
        cv_continuous_groups: CvContinuousGroups = ()
        # Not HASH_EXCLUDE: a GPU and a CPU need not give one model.
        device: Annotated[
            Literal["cpu", "cuda"],
            Declared(DEVICE_DESCRIPTION, descriptive_name="Compute device"),
        ] = "cuda"
        # HASH_EXCLUDE: where and how fast a fitted network predicts changes no model.
        apply_device: Annotated[
            Literal["auto", "cpu", "cuda"],
            HASH_EXCLUDE,
            Declared(APPLY_DEVICE_DESCRIPTION, descriptive_name="Prediction device"),
        ] = "auto"
        n_threads: Annotated[
            int,
            Field(ge=1),
            HASH_EXCLUDE,
            Declared(N_THREADS_DESCRIPTION, descriptive_name="Number of CPU threads"),
        ] = 1
        # --- Inference ---
        decision_threshold: DecisionThreshold = None
        perspective: Annotated[
            int | None,
            Declared(
                _PERSPECTIVE_DESCRIPTION, descriptive_name="Pair perspective to use"
            ),
        ] = None
        default_class: Annotated[
            int, Declared(DEFAULT_CLASS_DESCRIPTION, descriptive_name="Fallback class")
        ]

        @field_validator("head")
        @classmethod
        def _head_is_registered(cls, value: str) -> str:
            _ = get_head(value)
            return value

        @field_validator("head_config", mode="before")
        @classmethod
        def _options_of_the_chosen_head(
            cls,
            value: Mapping[str, JsonValue] | HeadConfig | None,
            info: ValidationInfo,
        ) -> Mapping[str, JsonValue] | HeadConfig | None:
            """Read a mapping of options as those of the head that ``head`` names.

            ``head`` is declared first, so it is validated by now. A head that
            failed validation leaves the mapping to the error already raised.
            """
            head = info.data.get("head")
            if not isinstance(head, str) or not isinstance(value, Mapping):
                return value
            return get_head(head).config.model_validate(value)

        @model_validator(mode="after")
        def _a_fit_and_its_labels(self) -> Self:
            """Settle the options, and name the labels of a fit and of no loaded model."""
            self.head_config = self.head_options()
            if self.pct_start * self.steps <= 1.0:
                msg = (
                    f"pct_start {self.pct_start} of {self.steps} steps leaves no "
                    "step for the schedule to climb over, and the one-cycle "
                    "schedule needs more than one. Raise steps or pct_start"
                )
                raise ValueError(msg)
            if self.templates is not None and self.labels is None:
                msg = (
                    "labels is required with templates: the model trains on the "
                    "labeled frames of the entries the templates run assigned to "
                    "train, and reads their labels from it"
                )
                raise ValueError(msg)
            if self.model is not None and self.init_from is not None:
                msg = (
                    "init_from starts a fit from a stored network, and a run "
                    "given a model fits nothing"
                )
                raise ValueError(msg)
            if self.model is not None and self.labels is not None:
                msg = (
                    "labels is read when fitting from templates, and a run given "
                    "a model fits nothing"
                )
                raise ValueError(msg)
            self.cv_blocks_per_sequence = check_cross_validation(
                self.cv_folds,
                self.cv_seed,
                model_given="model" in self.model_fields_set and self.model is not None,
                cv_unit=self.cv_unit,
                cv_blocks_per_sequence=self.cv_blocks_per_sequence,
                cv_gap_frames=self.cv_gap_frames,
                cv_group_by=self.cv_group_by,
                cv_continuous_groups=self.cv_continuous_groups,
            )
            return self

        @override
        def identity_dump(self) -> dict[str, object]:
            """The hashed params, less the settings at the defaults that predate them.

            A run that cross-validates by sequence, or not at all, has the identity it
            had before the block settings existed. ``check_cross_validation`` leaves
            them at their defaults then, so leaving them out loses nothing. A run of
            one stage without label smoothing, ``cv_group_by``, ``init_from`` or
            ``perspective`` has the identity it had before those settings existed.
            """
            dumped = drop_unused_cv_settings(
                super().identity_dump(),
                self.cv_unit,
                self.cv_group_by,
                self.cv_continuous_groups,
            )
            dumped = self.drop_at_default(
                dumped, ("label_smoothing", "init_from", "perspective")
            )
            options = self.head_options()
            if options.stages == 1:
                dumped["head_config"] = options.model_dump(exclude={"stages"})
            return dumped

        def head_options(self) -> HeadConfig:
            """Return the options of the chosen head: those given, else its defaults.

            Raises:
                ValueError: The options are those of another head.
            """
            config_class = get_head(self.head).config
            if self.head_config is None:
                return config_class()
            if not isinstance(self.head_config, config_class):
                msg = (
                    f"head_config holds {type(self.head_config).__name__} options, "
                    f"and head {self.head!r} takes {config_class.__name__}"
                )
                raise ValueError(msg)
            return self.head_config

    def __init__(
        self,
        inputs: SequenceClassifier.Inputs,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self.fits = self.params.model is None
        self._apply_device: Literal["cpu", "cuda"] | None = None
        self._reset()

    def _reset(self) -> None:
        self._bundle: SequenceClassifierBundle | None = None
        self._source: SequenceClassifierBundle | None = None
        self._fold_of: dict[tuple[str, str], int] = {}
        self._blocks: FoldLookup | None = None
        self._cv_table: pd.DataFrame | None = None
        self._train_entries: list[tuple[str, str]] | None = None
        self._labeled_rows: dict[tuple[str, str], int] | None = None
        self._label_files: DependencyLookup = {}
        self._networks: dict[int, nn.Module] = {}

    # --- Feature protocol ---

    def pin_from_dataset(self, ds: Dataset) -> None:
        """Set ``cv_continuous_groups`` from the continuous groups the dataset declares."""
        self.params.cv_continuous_groups = continuous_groups_of_training(
            ds, self.params, self.params
        )

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._reset()
        self.fitted_entries: tuple[Entry, ...] | None = None

        cached_path = run_root / "sequence_classifier_model.joblib"
        if cached_path.exists():
            bundle = SequenceClassifierModelArtifact().from_path(cached_path)
            self._adopt(bundle, folds=self.params.cv_folds is not None)
            return True

        if self.params.model is not None and "model" in artifact_paths:
            bundle = self.params.model.from_path(artifact_paths["model"])
            self._adopt(bundle, folds=False)
            return True

        if self.params.templates is not None and "templates" in artifact_paths:
            provenance = train_entries_and_labeled_rows_of_templates(
                artifact_paths["templates"]
            )
            if provenance is None:
                msg = (
                    f"[{self.name}] the templates run left no "
                    "template_provenance.parquet beside its templates, so the "
                    "entries it held out are unknown. Rerun extract-labeled-templates"
                )
                raise ValueError(msg)
            entries, self._labeled_rows = provenance
            self._train_entries = entries
            self.fitted_entries = tuple(sorted(entries))
            self._label_files = dependency_lookups.get("labels", {})
            if self.params.init_from is not None:
                self._source = self._warm_start_source(
                    self.params.init_from,
                    artifact_paths.get("init_from"),
                    artifact_paths["templates"],
                    entries,
                )
        return False

    def _warm_start_source(
        self,
        init_from: SequenceClassifierModelArtifact,
        path: Path | None,
        templates: Path,
        train_entries: list[tuple[str, str]],
    ) -> SequenceClassifierBundle:
        """Read the bundle *init_from* resolved to, and refuse a source that saw held-out entries.

        Raises:
            FileNotFoundError: *init_from* resolved no file. A fit in its place
                would be stored under an identifier that names the source.
            ValueError: The source's lineage cannot be read, or trained on a
                test entry of *templates* or, under ``cv_folds``, a train entry.
        """
        if path is None:
            msg = (
                f"[{self.name}] init_from {init_from.feature!r} run "
                f"{init_from.run_id!r} holds no {init_from.pattern!r}, and a fit "
                "in its place would be stored under an identifier that names it. "
                "Run the source's fit first"
            )
            raise FileNotFoundError(msg)
        source_root = path.parent
        seen = _lineage_train_entries(
            self.name, features_roots(source_root), run_key_of(source_root)
        )
        test = entries_of_templates(templates, "test") or []
        held_out = [("test", test)]
        if self.params.cv_folds is not None:
            held_out.append(("train", train_entries))
        for split, entries in held_out:
            met = sorted(seen.intersection(entries))
            if met:
                named = ", ".join(f"{g}/{s}" for g, s in met[:5])
                more = f" and {len(met) - 5} more" if len(met) > 5 else ""
                msg = (
                    f"[{self.name}] the init_from source, or a run it started "
                    f"from, trained on {split} entries that this run holds out: "
                    f"{named}{more}. Their scores "
                    "would read as held out when they are not. Start from a "
                    "source that did not train on them"
                )
                raise ValueError(msg)
        return init_from.from_path(path)

    def _adopt(self, bundle: SequenceClassifierBundle, *, folds: bool) -> None:
        """Take a loaded bundle, and its folds when *folds* asks for them."""
        current = head_source_digest(bundle["head"])
        if bundle["head_source_digest"] and current != bundle["head_source_digest"]:
            log.warning(
                "[%s] the code of head %r changed since this model was fitted "
                "(%s, now %s). The model applies the head as it is now",
                self.name,
                bundle["head"],
                bundle["head_source_digest"][:12],
                current[:12],
            )
        self._bundle = bundle
        if folds:
            self._fold_of, self._blocks = stored_folds(
                self.name,
                bundle.get("cv"),
                self.params.cv_unit,
                "sequence_classifier_model.joblib",
            )

    def fit(self, inputs: InputStream) -> None:
        if self._train_entries is None:
            msg = (
                f"[{self.name}] model {self.params.model.run_id!r} did not resolve "
                "to a stored model, so there is nothing to apply and the step "
                "does not fit in its place. Check the model reference"
                if self.params.model is not None
                else f"[{self.name}] No templates loaded, so check load_state."
            )
            raise RuntimeError(msg)
        torch = TORCH.load()
        p = self.params

        columns, runs, ranges, found = self._collect_runs(inputs)
        source = self._source
        if source is not None:
            self._check_source(source, columns, found)
        classes = found if source is None else list(source["classes"])
        start = (
            None
            if source is None
            else next(m for m in source["models"] if m["fold"] is None)
        )
        # The runs hold the labels themselves until here, and class indices after.
        runs = [
            TrainingRun(
                run.entry, run.x, class_indices(run.y, classes), run.first_frame
            )
            for run in runs
        ]
        n_frames = sum(len(run.y) for run in runs)
        check_memory_headroom(
            fit_peak_bytes(runs, len(columns)),
            self.name,
            f"standardizing {n_frames:,} training frames of {len(columns)} columns",
            FIT_MEMORY_ADVICE,
        )

        plan: RunFolds[TrainingRun[np.intp]] | None = None
        if p.cv_folds is not None:
            plan = deal_runs(
                self.name,
                p,
                runs,
                classes,
                train_entries=self._train_entries,
                ranges=ranges,
                min_length=p.min_run,
            )
            self._cv_table = plan.table
            self._fold_of = dict(plan.fold_of)
            self._blocks = (
                FoldLookup.by_block(block_rows(plan.blocks)) if plan.blocks else None
            )

        total = 1 + (p.cv_folds or 0)
        models: list[SequenceClassifierModel] = []
        with deterministic_torch(device=p.device, n_threads=p.n_threads):
            environment = fit_environment(torch.__version__, p.device)
            if plan is not None and p.cv_folds is not None:
                for fold in range(p.cv_folds):
                    self._before_fit(fold, total, whole="all runs")
                    models.append(
                        self._fit_model(
                            _training_runs(plan.training[fold]),
                            columns,
                            classes,
                            fold,
                            sub_seed(p.random_state, "fold", fold),
                            start,
                        )
                    )
                    self._after_fit(fold + 1, total)
            self._before_fit(total - 1, total, whole="all runs")
            models.append(
                self._fit_model(runs, columns, classes, None, p.random_state, start)
            )
            self._after_fit(total, total)

        bundle: SequenceClassifierBundle = {
            "version": self.version,
            "head": p.head,
            "head_config": p.head_options().model_dump(),
            "head_revision": p.head_revision,
            "head_source_digest": head_source_digest(p.head),
            "input_dropout": p.input_dropout,
            "clip": p.clip,
            "columns": columns,
            "classes": classes,
            "models": models,
            "environment": environment,
        }
        if plan is not None and p.cv_folds is not None:
            bundle["cv"] = cv_record(
                p.cv_folds,
                p.cv_seed,
                plan.fold_of,
                plan.blocks,
                blocks_per_sequence=p.cv_blocks_per_sequence,
                gap_frames=p.cv_gap_frames,
            )
        self._bundle = bundle

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        bundle = self._bundle
        if bundle is None:
            msg = (
                f"[{self.name}] Model not fitted and fit() or load_state() has not run."
            )
            raise RuntimeError(msg)
        columns = bundle["columns"]
        ensure_columns(df, [COLUMNS.frame_col, *columns])
        perspective = self.params.perspective
        if perspective is not None:
            ensure_columns(df, ["perspective"])
            df = df.loc[df["perspective"] == perspective].reset_index(drop=True)
        refuse_repeated_series_rows(df, self.name)

        choice = self._scoring_models(df, bundle)
        features = df[columns].to_numpy(dtype=np.float64)

        def frames_of(index: int) -> npt.NDArray[np.float32]:
            model = bundle["models"][index]
            return standardize(
                features,
                np.asarray(model["mean"], dtype=np.float64),
                np.asarray(model["std"], dtype=np.float64),
                bundle["clip"],
            ).astype(np.float32)

        def predict(
            index: int, stretch_frames: npt.NDArray[np.float32]
        ) -> npt.NDArray[np.float64]:
            return predict_probabilities(
                self._network(index, bundle),
                stretch_frames,
                device=self._resolved_apply_device(),
                activation="softmax",
            )

        with torch_threads(self.params.n_threads):
            probs = predict_series(
                df, choice, len(bundle["classes"]), frames_of, predict
            )
        return assemble_prediction(
            df,
            probs,
            bundle["classes"],
            self.params.decision_threshold,
            self.params.default_class,
        )

    def memory_need(self, step: StepInput) -> MemoryNeed | UnknownMemoryNeed:
        """The memory that keeping and standardizing the labeled rows takes.

        This is the figure that the check before the fit reads from the templates
        run, from the labeled rows that its provenance counts.
        """
        return labeled_rows_memory_need(
            step,
            columns=self.params.columns,
            target_row_bytes=_TARGET_ROW_BYTES,
            bound="about",
        )

    def save_state(self, run_root: Path) -> None:
        if self._bundle is None:
            return
        run_root.mkdir(parents=True, exist_ok=True)
        if self._cv_table is not None:
            _ = write_parquet_atomic(self._cv_table, run_root / FOLD_TABLE_FILE)
        write_bundle(run_root / "sequence_classifier_model.joblib", self._bundle)

    # --- Fitting ---

    def _check_source(
        self, source: SequenceClassifierBundle, columns: list[str], classes: list[int]
    ) -> None:
        """Refuse a warm-start source whose network this fit cannot start from.

        Raises:
            ValueError: The source has another head, other head options apart
                from ``dropout``, other columns or another order of them, or
                lacks a class of the labels.
        """
        p = self.params
        problem = ""
        lacking = sorted(set(classes) - set(source["classes"]))
        if source["head"] != p.head:
            problem = f"head {source['head']!r}, and this run head {p.head!r}"
        elif (stored := _head_options_of(source)) != (
            options := _without_dropout(p.head_options().model_dump())
        ):
            problem = f"head_config {stored}, and this run {options} (dropout aside)"
        elif source["columns"] != columns:
            problem = f"columns {source['columns']}, and this run {columns}"
        elif lacking:
            problem = (
                f"classes {source['classes']}, and the labels of this run hold "
                f"class {', '.join(str(c) for c in lacking)} as well"
            )
        if problem:
            msg = (
                f"[{self.name}] the init_from source has {problem}. A warm start "
                "needs the source's network, its columns in order and labels "
                "among its classes"
            )
            raise ValueError(msg)

    def _collect_runs(
        self, inputs: InputStream
    ) -> tuple[
        list[str],
        list[TrainingRun[np.intp]],
        dict[tuple[str, str], tuple[int, int]],
        list[int],
    ]:
        """Stream the training entries and keep each run of consecutive labeled frames.

        Returns:
            The columns the network reads, the runs, each with the class labels of
            its frames, for cross-validation by block the labeled frames of
            each entry as ``(first, stop)``, from the first labeled frame of any of
            its series to one past the last (empty without it), and the sorted
            classes the runs hold.

        Raises:
            ValueError: A train entry that has labels is missing from the stream.
            RuntimeError: No run is left, or the runs hold one class.
        """
        assert self._train_entries is not None
        p = self.params
        source = p.labels
        assert source is not None, "templates validate with labels"

        def targets_of(
            label_file: LabelInput, rows: pd.DataFrame
        ) -> npt.NDArray[np.intp]:
            return labels_for_rows(label_file, rows, source).astype(np.intp)

        columns, runs, ranges = collect_runs(
            inputs,
            name=self.name,
            train_entries=self._train_entries,
            label_files=self._label_files,
            columns=None if p.columns is None else list(p.columns),
            min_run=p.min_run,
            by_block=p.cv_folds is not None and p.cv_unit == "block",
            targets_of=targets_of,
            preflight=labeled_rows_preflight(
                self.name,
                self._labeled_rows,
                target_row_bytes=_TARGET_ROW_BYTES,
            ),
        )
        found = sorted({int(c) for run in runs for c in np.unique(run.y)})
        if len(found) < 2:
            msg = (
                f"[{self.name}] the training runs hold {len(found)} class "
                f"({found}), and a classifier needs two or more"
            )
            raise RuntimeError(msg)
        return columns, runs, ranges, found

    def _fit_model(
        self,
        runs: list[TrainingRun[np.intp]],
        columns: list[str],
        classes: list[int],
        fold: int | None,
        seed: int,
        start: SequenceClassifierModel | None = None,
    ) -> SequenceClassifierModel:
        """Fit one network on *runs*, from *start* when it is given.

        Without *start* the network starts from seeded weights and standardizes
        by the statistics of *runs*. With it, the network starts from its
        weights and standardizes by its statistics, which those weights learned.
        """
        p = self.params
        if start is None:
            mean, std = run_statistics(runs, len(columns), min_std=MIN_STD)
        else:
            mean = np.asarray(start["mean"], dtype=np.float64)
            std = np.asarray(start["std"], dtype=np.float64)
        frames, targets = stack_runs(runs, mean, std, p.clip)
        counts = np.bincount(targets, minlength=len(classes)).astype(np.intp)
        sampler = Sampler.of(
            np.array([len(r.y) for r in runs], dtype=np.intp),
            p.crop_length,
            p.batch_size,
        )
        seed_torch(seed, device=p.device)
        network = assemble_network(
            p.head,
            p.head_options(),
            input_dropout=p.input_dropout,
            n_features=len(columns),
            n_classes=len(classes),
            activation="softmax",
        )
        if start is not None:
            import torch

            _ = network.load_state_dict(
                {k: torch.as_tensor(v) for k, v in start["weights"].items()},
                strict=True,
            )
        train_network(
            network,
            frames,
            targets,
            sampler,
            cross_entropy_loss(
                class_weights(counts, p.class_weight), p.label_smoothing
            ),
            steps=p.steps,
            learning_rate=p.learning_rate,
            weight_decay=p.weight_decay,
            pct_start=p.pct_start,
            grad_clip=p.grad_clip,
            seed=seed,
            device=p.device,
            check=self._check_cancel,
        )
        return {
            "fold": fold,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "weights": network_state(network),
        }

    def _check_cancel(self) -> None:
        if self.cancel_token is not None:
            self.cancel_token.raise_if_cancelled()

    # --- Applying ---

    def _scoring_models(
        self, df: pd.DataFrame, bundle: SequenceClassifierBundle
    ) -> npt.NDArray[np.intp]:
        """Return the index of the model that scores each row of the entry *df* holds.

        By sequence the entry is scored whole, by the model of its fold or the full
        model. By block each row is scored by the model of the fold whose block holds
        its frame, and a row in no block by the full model.
        """
        full = len(bundle["models"]) - 1
        folds = scoring_folds(df, self._fold_of, self._blocks, self.name)
        return np.where(folds < 0, full, folds).astype(np.intp)

    def _resolved_apply_device(self) -> Literal["cpu", "cuda"]:
        """Return the device the networks predict on, resolved once per instance."""
        if self._apply_device is None:
            self._apply_device = apply_device_for(
                self.params.apply_device, self.params.device
            )
        return self._apply_device

    def _network(self, index: int, bundle: SequenceClassifierBundle) -> nn.Module:
        """Return the network of model *index* in evaluation mode, built once."""
        cached = self._networks.get(index)
        if cached is not None:
            return cached
        network = rebuild_network(
            bundle["head"],
            get_head(bundle["head"]).config.model_validate(bundle["head_config"]),
            input_dropout=bundle["input_dropout"],
            n_features=len(bundle["columns"]),
            n_outputs=len(bundle["classes"]),
            weights=bundle["models"][index]["weights"],
            device=self._resolved_apply_device(),
            activation="softmax",
        )
        self._networks[index] = network
        return network
