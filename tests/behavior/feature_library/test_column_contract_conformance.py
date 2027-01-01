"""Every feature declares its columns, and writes what its declaration says.

Pipeline validation decides from a feature's ``requires`` and ``provides``. A
declaration that the code contradicts gives a wrong answer before anything runs.
Each feature is therefore run, and its output compared with the prediction
that validation makes from the same declarations.

The chain each feature runs in is built from the declarations alone. The feature
reads the tracks, or :data:`MEASUREMENTS` when it reads only other features. Its
input may leave a requirement unguaranteed, and the chain then gains the
provider that ``input_candidates`` names for it. A step named in its params,
such as the templates that a clustering fits on, joins the chain too. The chain
runs in memory, one small tracks table through the real merge, and a global
feature fits on its merged input before it applies. The tracks are the planar
:func:`_tracks`, or their 3D lift :func:`_world_tracks` for a feature whose
``track_spaces`` holds no planar space. A feature that declares both also runs
over the lift, in :data:`WORLD_CASES`. A feature of :data:`VIEWS` reads no input
but one table per camera, which its step there writes once for each, and is
bound to a dataset with their clocks. Validation's
``resolved_columns`` over the same recipe gives the columns each output must and
may contain.

A process worker keeps one instance for every entry it applies. A
process-capable feature therefore also runs over a second entry,
:data:`SECOND_SEQUENCE`, whose tracks come from another seed: the instance that
applied the first entry must give the second the output that a fresh instance,
loaded from the same state, gives it.

A feature that treats each individual on its own writes the same rows of an individual
with and without the others of the entry.

Every registered feature declares both halves. A feature registered outside
mosaic may declare neither, and validation then reports its steps as unchecked.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from mosaic.behavior.feature_library.registry import FEATURES
from mosaic.core.annotations.tag_table import tag_table_payload
from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.column_contract import (
    AnyOf,
    Column,
    ColumnRef,
    Conditional,
    MissingInputColumns,
    ParamColumn,
    ParamIs,
    Provides,
    Requirement,
    When,
    check_input_columns,
    contract_fields,
    declared_names,
    declared_provides,
    declared_requires,
    family_references_outside_provides,
    needs_of,
    param_values,
)
from mosaic.core.pipeline.graph import (
    TRACKS_INPUT,
    ColumnSet,
    Declaration,
    FeatureStepSpec,
    Recipe,
    ResolvedStep,
    build_feature,
    declaration_catalog,
    input_candidates,
    params_step_refs,
    resolve_step_spec,
    resolved_columns,
    topological_order,
)
from mosaic.core.pipeline.graph.columns import output_columns
from mosaic.core.pipeline.loading import (
    CROSS_JOIN_FEATURES,
    input_projection,
    load_entry_data,
)
from mosaic.core.pipeline._loaders import LoadSpec
from mosaic.core.pipeline.parallelism import process_capable
from mosaic.core.pipeline.table_reference import TableReference
from mosaic.core.pipeline.track_space import (
    DEFAULT_TRACK_SPACES,
    feature_track_spaces,
)
from mosaic.core.pipeline.tracks_index import write_tracks_row
from mosaic.core.pipeline.types.data_config import BOOKKEEPING_COLS, META_COLS
from mosaic.core.pipeline.types.feature import ReadsTags
from mosaic.core.typed_attribute import TypedAttributeType
from mosaic.core.pipeline.types import (
    AppliesViews,
    ArtifactSpec,
    DependencyLookup,
    Feature,
    InputStream,
)
from tests.helpers import (
    add_videos,
    assert_writes_declared_columns,
    declare_source,
    make_dataset,
    require_ffmpeg,
    tag_table,
    write_h264_mp4,
    write_predictions,
    stored_specs,
    view_clip,
    views_dir,
    write_lineage_run,
)

PARAMS: dict[str, dict[str, JsonValue]] = {
    "align-views": {
        "views": {"step": "speed-angvel", "cameras": ["a", "b"]},
        "reference_camera": "a",
        "ids": "shared",
    },
    "approach-avoidance": {"orientation_gate_cos": None},
    "arhmm": {"n_states": 2, "n_iter": 5},
    "derive-columns": {"columns": [{"name": "x_double", "expr": "X * 2"}]},
    "egocentric-crop": {"transform_keypoints": True, "heading_points": [0, 1]},
    "evaluate-labels": {"mode": "clusters", "prediction_column": "cluster"},
    "event-response": {"onset_times": [1.0]},
    "extract-labeled-templates": {"labels": {"kind": "behavior"}, "n_total": 40},
    "fit-label-map": {"prediction_column": "cluster"},
    "extract-templates": {"n_templates": 50},
    "frame-aggregate": {"columns": ["X"]},
    "individual-aggregate": {"columns": ["X"]},
    "global-kmeans": {"templates": {"step": "extract-templates"}, "k": 2, "n_init": 1},
    "global-scaler": {"templates": {"step": "extract-templates"}},
    "global-tsne": {
        "templates": {"step": "extract-templates"},
        "perplexity": 5,
        "n_jobs": 1,
        "fit": {"exaggeration_iters": 10, "iters": 10},
        "mapping": {"k": 15, "iters": 5},
    },
    "global-ward": {"templates": {"step": "extract-templates"}, "n_clusters": 2},
    "id-tag-columns": {"fields": ["focal"], "field_renames": {"focal": "Focal_fish"}},
    "lightning-action": {
        "templates": {"step": "extract-labeled-templates"},
        "labels": {"kind": "behavior"},
        "default_class": 0,
        "num_epochs": 1,
        "sequence_length": 10,
    },
    "interaction-crop-pipeline": {"heading_points": [0, 1]},
    "neighbor-map": {"half_width": 50.0},
    "label-statistics": {"states": [0, 1], "fps": 30.0},
    "local-order-metrics": {"radius": 10.0},
    "pair-egocentric": {"pose": {"pose_n": 3}, "neck_idx": 0, "tail_base_idx": 1},
    "pair-facing": {"pose_head_index": 0, "pose_abdomen_index": 1},
    "pair-interaction-filter": {
        "max_dist": 1000.0,
        "require_facing": False,
        "min_run_frames": 5,
        "morphological_structure_size": 0,
    },
    "pair-keypoints": {"heading": [0, 1], "inter_distances": [[0, 1]]},
    "pair-posedistance-pca": {"pose": {"pose_n": 3}},
    "pair-world": {"front": 0, "rear": 1},
    "pose-egocentric": {"origin": [2], "heading": [0, 1], "context": True},
    "multi-head-classifier": {
        "templates": {"step": "extract-labeled-templates"},
        "labels": {"kind": "behavior"},
        "device": "cpu",
        "steps": 20,
    },
    "probability-ensemble": {"default_class": 0},
    "roi-occupancy": {
        "rois": [
            {"name": "zone", "shape": {"kind": "circle", "cx": 5, "cy": 5, "r": 3}}
        ]
    },
    "scale-to-bl": {"length": 10.0},
    "scale-to-cm": {"cm_per_pixel": 0.1},
    "sequence-aggregate": {"columns": ["X"]},
    "sequence-tag-columns": {
        "fields": ["condition"],
        "field_renames": {"condition": "Condition"},
    },
    "smooth-probabilities": {"default_class": 0},
    "calibrate-probabilities": {"default_class": 0},
    "tune-threshold": {"default_class": 0, "nested": False},
    "sequence-classifier": {
        "templates": {"step": "extract-labeled-templates"},
        "labels": {"kind": "behavior"},
        "default_class": 0,
        "device": "cpu",
        "steps": 20,
    },
    "xgboost": {
        "templates": {"step": "extract-labeled-templates"},
        "default_class": 0,
        "n_estimators": 5,
    },
}
"""Params a feature needs, beside its defaults, to write any column it declares.

A global model's ``templates`` names the step that writes its templates, and
the sizes keep each fit small.

The keypoint features default to layouts of more than the three keypoints of
:func:`_tracks`. ``pair-interaction-filter`` writes only the frames of an
interaction, and the swimmers of :func:`_tracks` do not face each other.
``approach-avoidance`` reads ``ANGLE`` while ``orientation_gate_cos`` is set,
and its declaration does not require it.

``scale-to-cm`` reads its scale from the media index when ``cm_per_pixel`` is
unset, and the media index of :func:`_entry_dataset` records none.
``scale-to-bl`` needs a length, stated or read from a ``body-length`` run.

``egocentric-crop`` writes its crop keypoints, its one conditional output, under
``transform_keypoints``. ``pose-egocentric`` writes its yaw and origin under
``context``. ``interaction-crop-pipeline`` writes a color crop
through the AV1 writer with NVENC requested, and the NVENC probe raises on an
ffmpeg build without ``av1_nvenc``. OpenCV writes a gray crop.
"""

EXTRA_INPUTS: dict[str, tuple[str, ...]] = {
    "interaction-crop-pipeline": ("pair-interaction-filter",),
    "nn-delta-bins": ("id-tag-columns",),
}
"""Inputs a feature needs that its declared providers do not choose.

``nn-delta-bins`` requires a category column. ``id-tag-columns`` writes one only
under the params in :data:`PARAMS`, which a provider is not read under.
``interaction-crop-pipeline`` crops the segments of ``pair-interaction-filter``,
their one writer.
"""

SOURCES: dict[str, tuple[str, ...]] = {
    "attention-target": ("pair-facing",),
    "event-response": ("speed-angvel",),
    "individual-wavelet": ("keypoint-kinematics", "speed-angvel"),
    "neighbor-map": ("neighbor-delta-response",),
    "nn-delta-bins": ("nn-delta-response",),
    "pair-wavelet": ("pair-posedistance-pca",),
    "calibrate-probabilities": ("xgboost",),
    "probability-ensemble": ("xgboost",),
    "smooth-probabilities": ("xgboost",),
    "tune-threshold": ("xgboost",),
}
"""Inputs a feature reads in place of the tracks or :data:`MEASUREMENTS`.

A feature reading pair rows cannot also read the tracks, whose rows are about
individuals. ``nn-delta-bins`` reads the responses of ``nn-delta-response``,
whose rows are individuals, as the category column of ``id-tag-columns`` is;
``neighbor-delta-response`` writes the same responses as pair rows.
``individual-wavelet`` transforms the columns of ``keypoint-kinematics``, whose
measures are all conditional, so ``speed-angvel`` guarantees the numeric payload
that its declaration requires.
``event-response`` measures ``speed``, which only ``speed-angvel`` writes.
"""

FOLD_TABLES = frozenset(
    {"calibrate-probabilities", "smooth-probabilities", "tune-threshold"}
)
"""The features that read their input's ``cv_folds.parquet``, which the fixture writes."""

TWO_FOLDS = frozenset({"calibrate-probabilities"})
"""The features whose fit needs rows in two folds, which the fixture's table cuts in halves.

``calibrate-probabilities`` calibrates a row by maps fitted on the other folds.
"""

MEASUREMENTS = "speed-angvel"
"""What a feature that does not read the tracks reads in their place.

Its output contains the identity columns and three numeric measurements, the
payload that a global feature samples or fits on.
"""

VIEWS: dict[str, str] = {"align-views": MEASUREMENTS}
"""Features that read one table per camera, each with the step that writes them.

The params of :data:`PARAMS` name the same step under ``views``.
"""

VIEW_CAMERAS = ("a", "b")

VIEW_RUN_ID = "0.1-aaaaaaaaaa"
"""The run of a step of :data:`VIEWS` that the views name.

A plan names a run of each view, and ``align-views`` reads that run's
``params.json`` to say what tracks its table was made from.
"""

_NO_ONE_TABLE = "it has no inputs, and reads one table per camera in place of one"

_CROPS = "it reads the crop images that egocentric-crop writes and fits a network"

UNRUN: dict[str, str] = {
    "feral": "it reads crop videos or a sequence's media and fine-tunes a video transformer",
    "global-identity-dinov2-temporal": _CROPS,
    "global-identity-embedding": _CROPS,
    "global-identity-model": _CROPS,
    "hidra": (
        "it runs hidra-predict in its own Linux environment, which test_hidra_feature.py "
        "fakes and the hidra job's test_hidra_real.py runs"
    ),
    "kpms": "it fits keypoint-MoSeq in a separate server, as the slow kpms tests do",
    "lightning-action": (
        "its extra requires nvidia-dali-cuda110, which installs on no runner "
        "without CUDA"
    ),
    "movement-filter-interpolate": "no CI job installs the movement extra",
    "movement-smooth": "no CI job installs the movement extra",
    "multi-head-classifier": (
        "it fits a network with torch, which only the identity job installs, and "
        "test_multi_head_classifier.py runs its fits there"
    ),
    "sequence-classifier": (
        "it fits a network with torch, which only the identity job installs, and "
        "test_sequence_classifier.py runs its fits there"
    ),
    "vame": (
        "it trains VAME in a separate environment, and the slow "
        "test_vame_integration.py compares its output with its declaration"
    ),
}
"""Declared features whose chain runs in no CI job, and why.

Their declarations are still checked against their params. Each declares a
prerequisite beyond the base install: a feature that the base install runs
cannot be listed. A feature outside the list runs, and one whose prerequisites
are unmet fails rather than skipping, because a skip here is a case that runs
nowhere.
"""

GROUP = "g"
SEQUENCE = "s"
SECOND_SEQUENCE = "s2"
FRAMES = 60

Entries = tuple[tuple[str, pd.DataFrame], ...]
"""The entries of a run, each a sequence of :data:`GROUP` and its tracks."""


def _slug(cls: type) -> str:
    return str(getattr(cls, "name", cls.__name__))


FEATURE_CLASSES = sorted(FEATURES.values(), key=_slug)
SLUGS = [_slug(cls) for cls in FEATURE_CLASSES]
CATALOG = declaration_catalog()


def _declaration(slug: str) -> Declaration:
    declared = CATALOG.get(slug)
    assert declared is not None, slug
    return declared


# --- the declarations -------------------------------------------------------------


def test_every_unrun_feature_is_registered() -> None:
    assert not set(UNRUN) - set(SLUGS), sorted(set(UNRUN) - set(SLUGS))


def test_only_a_feature_with_prerequisites_goes_unrun() -> None:
    """The base install runs every other feature, and its chain must run here."""
    plain = sorted(
        slug
        for slug in UNRUN
        if not getattr(FEATURES[_class_name(slug)], "prerequisites", ())
    )
    assert not plain, (
        f"{plain} declare no prerequisite beyond the base install, and their "
        "chains run here. Remove them from UNRUN."
    )


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=_slug)
def test_a_feature_declares_its_columns(cls: type) -> None:
    """Validation checks a step of a feature that declares one half only in part."""
    halves = {"requires": declared_requires(cls), "provides": declared_provides(cls)}
    missing = [half for half, declared in halves.items() if declared is None]
    assert not missing, (
        f"{_slug(cls)} does not declare {' or '.join(missing)}. Declare requires "
        "and provides on the class, as speed-angvel does."
    )


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=_slug)
def test_every_params_field_a_declaration_reads_is_a_params_field(cls: type) -> None:
    """A misspelled field resolves as unknown, which leaves its requirement unchecked."""
    params: object = getattr(cls, "Params", None)
    assert isinstance(params, type) and issubclass(params, BaseModel), _slug(cls)
    read = contract_fields(declared_requires(cls), declared_provides(cls))

    unknown = sorted(read - set(params.model_fields))
    assert not unknown, f"{_slug(cls)}'s Params lacks {unknown}, which it declares"


ID_EXEMPTIONS: dict[str, str] = {}
"""Declared ``*_id`` columns that are measurements, each with its reason.

A column that holds an identifier of any kind (a neighbor's track id, a segment
counter, a copy of a label) is neither identity nor measurement, and belongs in
``BOOKKEEPING_COLS``: a fit that reads it as a number clusters ids 3 and 4
together and ids 0 and 9 far apart. A column whose name ends in ``_id`` but
which is a measurement is listed here with the reason.
"""


def _declared_id_columns() -> dict[str, list[str]]:
    """Each declared column that ends in ``_id``, with the features that declare it."""
    found: dict[str, list[str]] = {}
    for cls in FEATURE_CLASSES:
        for name in declared_names(None, declared_provides(cls)):
            if name.endswith("_id"):
                found.setdefault(name, []).append(_slug(cls))
    return found


def test_a_declared_id_column_is_not_payload() -> None:
    """The next identifier column that a feature writes must join ``BOOKKEEPING_COLS``.

    ``feature_columns`` and the ``Payload`` requirement read a numeric column that
    is in neither ``META_COLS`` nor ``BOOKKEEPING_COLS`` as a measurement.
    ``def:`` definitions are outside this check, and a label column without the
    suffix (``cluster``, ``predicted_label``, ``aa_event``) is a known gap.
    """
    payload = {
        name: writers
        for name, writers in _declared_id_columns().items()
        if name not in META_COLS
        and name not in BOOKKEEPING_COLS
        and name not in ID_EXEMPTIONS
    }
    assert not payload, (
        f"{payload} are declared columns ending in _id that no fit should read as a "
        "measurement. Add each to BOOKKEEPING_COLS with its reason, or list it in "
        "ID_EXEMPTIONS if it is a measurement."
    )


def test_every_id_exemption_is_still_a_declared_payload_column() -> None:
    declared = _declared_id_columns()
    stale = sorted(
        name
        for name in ID_EXEMPTIONS
        if name not in declared or name in META_COLS or name in BOOKKEEPING_COLS
    )
    assert not stale, f"{stale} no longer need an ID_EXEMPTIONS entry. Remove them."


FAMILY = ParamColumn("columns", suffixes="aggs", families=("hist",), members="bins")
OPEN_FAMILY = ParamColumn("columns", suffixes="aggs", open_families=("hist",))


def test_a_family_in_provides_is_where_families_belong() -> None:
    provides = Provides(
        adds=(FAMILY,),
        conditional=(Conditional(OPEN_FAMILY, when_param="flag"),),
        symmetric=(FAMILY,),
    )
    assert family_references_outside_provides([Column("X")], provides) == ()


@pytest.mark.parametrize(
    "requirement",
    [
        FAMILY,
        OPEN_FAMILY,
        AnyOf((Column("X"), FAMILY)),
        When(FAMILY, (ParamIs("flag"),)),
    ],
    ids=["required", "open", "any-of", "under-when"],
)
def test_a_family_in_requires_is_refused(requirement: Requirement) -> None:
    refused = family_references_outside_provides([requirement], Provides())
    assert len(refused) == 1


@pytest.mark.parametrize("ref", [FAMILY, AnyOf((Column("X"), OPEN_FAMILY))])
def test_a_family_in_a_when_present_is_refused(ref: ColumnRef) -> None:
    provides = Provides(conditional=(Conditional(Column("Y"), when_present=ref),))
    assert len(family_references_outside_provides(None, provides)) == 1


def test_a_plain_param_column_is_not_a_family() -> None:
    plain = ParamColumn("columns", suffixes="aggs")
    provides = Provides(conditional=(Conditional(Column("Y"), when_present=plain),))
    assert family_references_outside_provides([plain], provides) == ()


@pytest.mark.parametrize("cls", FEATURE_CLASSES, ids=_slug)
def test_no_feature_declares_a_family_outside_provides(cls: type) -> None:
    """A family that a requirement or a when_present names is read as absent.

    The plan drops such a requirement, leaves its missing-column message empty
    and resolves a ``when_present`` on it as unmet. A family belongs in
    ``provides``, where every output reader decides it.
    """
    refused = family_references_outside_provides(
        declared_requires(cls), declared_provides(cls)
    )
    assert not refused, (
        f"{_slug(cls)} names {[ref.field for ref in refused]} as a family in "
        "requires or in a when_present. Declare a family in provides only."
    )


# --- the fixture --------------------------------------------------------------------


def _tracks(
    n_frames: int = FRAMES,
    n_ids: int = 3,
    sequence: str = SEQUENCE,
    seed: int = 0,
) -> pd.DataFrame:
    """A ``mosaic_v1`` table: three swimmers close together, with three keypoints.

    No ``ANGLE``, which ``mosaic_v1`` forbids: a feature reading one runs
    ``heading`` first, as a real chain does. *seed* seeds the positions' noise.
    """
    rows: list[dict[str, object]] = []
    noise = np.random.default_rng(seed)
    for frame in range(n_frames):
        for identity in range(n_ids):
            phase = frame / 8.0 + identity
            x = 50.0 + 4.0 * identity + 5.0 * math.cos(phase) + noise.normal(0, 0.1)
            y = 50.0 + 5.0 * math.sin(phase) + noise.normal(0, 0.1)
            heading = phase + math.pi / 2
            row: dict[str, object] = {
                "frame": frame,
                "time": frame / 30.0,
                "id": identity,
                "group": GROUP,
                "sequence": sequence,
                "X": x,
                "Y": y,
            }
            for keypoint, offset in enumerate((2.0, -2.0, 0.0)):
                row[f"poseX{keypoint}"] = x + offset * math.cos(heading)
                row[f"poseY{keypoint}"] = y + offset * math.sin(heading)
            rows.append(row)
    return pd.DataFrame(rows)


def _world_tracks(sequence: str = SEQUENCE, seed: int = 0) -> pd.DataFrame:
    """:func:`_tracks` lifted into 3D, for a feature that refuses planar tables.

    Every keypoint gains a ``poseZ`` and the row a ``Z``. The height rises
    slowly with the frame, the same for every keypoint of a row, so the pair
    vector from one keypoint to another is horizontal and fixes a heading.
    """
    tracks = _tracks(sequence=sequence, seed=seed)
    height = 0.01 * tracks["frame"].to_numpy(dtype=np.float64)
    tracks["Z"] = height
    for keypoint in range(3):
        tracks[f"poseZ{keypoint}"] = height
    return tracks


def _planar(slug: str) -> bool:
    """Whether the feature *slug* computes in a planar track space."""
    spaces = feature_track_spaces(FEATURES[_class_name(slug)])
    return bool(spaces & DEFAULT_TRACK_SPACES)


def _first(sequence: str) -> bool:
    """Whether *sequence* is the first entry, :data:`SEQUENCE`.

    A later entry's labels, predictions and tags differ from the first's, so an
    instance that keeps the first entry's lookup gives the later entry a wrong
    output.
    """
    return sequence == SEQUENCE


def _labels(directory: Path, sequence: str) -> Path:
    """The ``id_tags`` labels of *sequence*.

    Individual 0 is the first entry's focal, and individual 1 a later one's.
    """
    path = directory / f"labels-{sequence}.npz"
    focal = np.array([1, 0, 0]) if _first(sequence) else np.array([0, 1, 0])
    np.savez(path, ids=np.array([0, 1, 2]), focal=focal)
    return path


def _classes(sequence: str) -> np.ndarray:
    """Classes 0 and 1 in turn, ten frames each, shifted by five after the first entry."""
    shift = 0 if _first(sequence) else 5
    return ((np.arange(FRAMES) + shift) // 10) % 2


def _behavior_labels(directory: Path, sequence: str) -> Path:
    """The dense behavior labels of *sequence*, :func:`_classes`."""
    path = directory / f"behavior-{sequence}.npz"
    np.savez(path, labels=_classes(sequence))
    return path


LABELS: dict[str, Callable[[Path, str], Path]] = {
    "evaluate-labels": _behavior_labels,
    "extract-labeled-templates": _behavior_labels,
    "fit-label-map": _behavior_labels,
    "label-statistics": _behavior_labels,
    "tune-threshold": _behavior_labels,
    "calibrate-probabilities": _behavior_labels,
    "overlay": _behavior_labels,
}
"""The labels file that a feature reads, where it is not the ``id_tags`` one."""


def _predictions(directory: Path, sequence: str) -> Path:
    """The predictions of *sequence*, :func:`_classes` with their probabilities."""
    labels = _classes(sequence)
    return write_predictions(
        directory / f"predictions-{sequence}.npz",
        [(frame, -1, -1, int(label)) for frame, label in enumerate(labels)],
        probabilities=np.column_stack([1 - labels, labels]).astype(float).tolist(),
    )


def _tag_revision(directory: Path, sequences: tuple[str, ...]) -> Path:
    """A tag table payload with the tag ``condition`` on each of *sequences*.

    The first entry is ``treated`` and every later one ``control``.
    """
    table = tag_table(
        {
            (GROUP, sequence): {
                "condition": "treated" if _first(sequence) else "control"
            }
            for sequence in sequences
        },
        TAG_TYPES,
    )
    path = directory / "tags.mosaic.json"
    _ = path.write_bytes(tag_table_payload(table))
    return path


TAG_TYPES: dict[str, TypedAttributeType] = {"condition": "categorical"}
"""The sequence tags of the table a feature that reads tags is given."""


PREDICTIONS: dict[str, Callable[[Path, str], Path]] = {
    "label-predictions": _predictions,
}
"""The predictions file that a feature reads through its ``predictions`` field."""


# --- the chain ------------------------------------------------------------------------


def _recipe(inputs: dict[str, list[str]]) -> Recipe:
    """A recipe with one step per feature, named by its slug."""
    return Recipe.model_validate(
        {
            "steps": [
                {
                    "id": name,
                    "type": "feature",
                    "feature": name,
                    "inputs": [
                        item if item == TRACKS_INPUT else {"step": item}
                        for item in reads
                    ],
                    "params": PARAMS.get(name, {}),
                }
                for name, reads in inputs.items()
            ]
        }
    )


def _sources(name: str) -> list[str]:
    """The inputs that *name* starts from.

    They are its :data:`SOURCES`, else the tracks, else :data:`MEASUREMENTS` for
    a feature that reads only other features.
    """
    if name in VIEWS:
        return []
    if name in SOURCES:
        return list(SOURCES[name])
    return [
        TRACKS_INPUT if _declaration(name).consumes.accepts_tracks else MEASUREMENTS
    ]


def _referenced(name: str) -> list[str]:
    """The steps that *name*'s params in :data:`PARAMS` refer to."""
    return [ref.step for ref in params_step_refs(PARAMS.get(name, {})).values()]


def _chain(target: str) -> Recipe:
    """The smallest chain the declarations say *target* needs, as a recipe."""
    inputs: dict[str, list[str]] = {}

    def add(name: str) -> None:
        if name in inputs:
            return
        sources = _sources(name)
        for upstream in (*sources, *_referenced(name)):
            if upstream != TRACKS_INPUT:
                add(upstream)
        inputs[name] = sources
        for extra in EXTRA_INPUTS.get(name, ()):
            add(extra)
            inputs[name].append(extra)
        while True:
            answer = input_candidates(_recipe(inputs), name)
            provider = next(
                (
                    provider.feature
                    for still in answer.still_needs
                    for provider in still.providers
                    if not provider.when_param
                    and not provider.when_present
                    and provider.feature != TRACKS_INPUT
                    and provider.feature not in inputs[name]
                ),
                None,
            )
            if provider is None:
                return
            add(provider)
            inputs[name].append(provider)

    add(target)
    return _recipe(inputs)


def _merged(frames: list[pd.DataFrame], directory: Path, feature: str) -> pd.DataFrame:
    """*frames* merged the way ``run_feature`` merges the inputs of *feature*."""
    directory.mkdir(parents=True)
    paths: list[Path] = []
    for position, frame in enumerate(frames):
        path = directory / f"{position}.parquet"
        frame.to_parquet(path)
        paths.append(path)
    specs: list[tuple[TableReference, LoadSpec]] = [*stored_specs(*paths)]
    merged = load_entry_data(specs, cross_join=feature in CROSS_JOIN_FEATURES)
    assert merged is not None
    return merged


@runtime_checkable
class _ReadsTheDataset(Protocol):
    """A feature that opens the entry's video, or its tracks, through the dataset."""

    def bind_dataset(self, ds: Dataset) -> None: ...


def _fold_lookup(
    directory: Path, sequences: tuple[str, ...], *, two_folds: bool = False
) -> DependencyLookup:
    """The input of a step that tunes on out-of-fold rows, keyed by each entry.

    The fold table is read from beside an output of the classifier run, which is
    only named here. ``tune-threshold`` reads the table and no output. The table
    holds the first entry alone, in one fold, because the fit streams that entry
    alone, and ``tune-threshold`` refuses a fit that misses an entry of its
    folds. The later entries are applied with the stored result. With *two_folds*
    the first entry's frames are cut in halves, one fold each.
    """
    directory.mkdir(parents=True, exist_ok=True)
    rows = (
        [
            {
                "group": GROUP,
                "sequence": sequences[0],
                "fold": fold,
                "start": a,
                "stop": b,
            }
            for fold, (a, b) in enumerate([(0, FRAMES // 2), (FRAMES // 2, FRAMES)])
        ]
        if two_folds
        else [{"group": GROUP, "sequence": sequences[0], "fold": 0}]
    )
    pd.DataFrame(rows).to_parquet(directory / "cv_folds.parquet")
    return {
        (GROUP, sequence): directory / f"{GROUP}__{sequence}.parquet"
        for sequence in sequences
    }


def _entry_dataset(directory: Path, entries: Entries) -> Dataset:
    """Return a dataset containing the tracks and a video of each of *entries*.

    The tracks rows are written first, because ``index_media`` reads the tracks
    index for the group and sequence of a video.
    """
    require_ffmpeg()
    dataset = make_dataset(directory)
    media = dataset.get_root("media_raw")
    for sequence, tracks in entries:
        table = dataset.get_root("tracks") / f"{GROUP}__{sequence}.parquet"
        tracks.to_parquet(table)
        write_tracks_row(
            dataset,
            run_id="convert-fixture.0.1-aaaaaaaaaa",
            group=GROUP,
            sequence=sequence,
            out_path=table,
            producer="convert-fixture",
            std_format="mosaic_v1",
            n_rows=len(tracks),
            carries_tracklets=None,
            camera="",
        )
        write_h264_mp4(
            media / f"{sequence}.mp4",
            frames=int(tracks["frame"].max()) + 1,
            size=(96, 64),
        )
    _ = dataset.index_media([media])
    return dataset


def _built(recipe: Recipe, step: FeatureStepSpec) -> Feature:
    """The feature that *step* runs, its references substituted as a plan does.

    Each step's output is stored under its id, which is its feature's slug.
    """
    viewed = set(VIEWS.values()) if step.feature in VIEWS else set[str]()
    resolved = {
        other.id: ResolvedStep(
            step_id=other.id,
            storage_name=other.id,
            run_id=VIEW_RUN_ID if other.id in viewed else None,
        )
        for other in recipe.steps
    }
    spec = resolve_step_spec(recipe, step.id, resolved)
    return build_feature(step.feature, list(spec.inputs), dict(spec.params))


def _state(directory: Path, step_id: str) -> Path:
    """Where the step *step_id* keeps what its fit wrote."""
    return directory / step_id / "state"


def _artifacts(
    feature: Feature, step: FeatureStepSpec, directory: Path
) -> dict[str, Path]:
    """Each artifact that *step*'s params refer to, in its writer's state."""
    found: dict[str, Path] = {}
    for name, ref in params_step_refs(step.params).items():
        if name == "views" and step.feature in VIEWS:
            continue
        spec: object = getattr(feature.params, name)
        assert isinstance(spec, ArtifactSpec), name
        found[name] = _state(directory, ref.step) / spec.pattern
    return found


def _stream(sequence: str, merged: pd.DataFrame) -> InputStream:
    """The entry *sequence* alone, as a fit reads its entries."""
    return InputStream(
        lambda: iter([(make_entry_key(GROUP, sequence), merged)]), n_entries=1
    )


def _views_dataset(directory: Path, entries: Entries) -> Dataset:
    """Return a dataset of :data:`VIEW_CAMERAS` with the clocks of each of *entries*.

    Camera ``b`` of a later entry runs at half the rate, so an instance that
    keeps the first entry's clocks gives the later entry a wrong output.
    """
    dataset = make_dataset(directory)
    add_videos(
        dataset,
        *(
            view_clip(
                camera,
                group=GROUP,
                sequence=sequence,
                frames=FRAMES,
                fps=15.0 if camera == "b" and not _first(sequence) else 30.0,
            )
            for sequence, _ in entries
            for camera in VIEW_CAMERAS
        ),
    )
    declare_source(
        dataset,
        views_dir(dataset),
        clock={"kind": "rate_offset", "offset_s": dict.fromkeys(VIEW_CAMERAS, 0.0)},
    )
    report = dataset.build_clocks([(GROUP, sequence) for sequence, _ in entries])
    assert not report.failed
    # The views read tables that the harness computes in memory, from tracks
    # without a variant, which is what the record of each run says.
    for storage in VIEWS.values():
        _ = write_lineage_run(dataset.get_root("features"), storage, VIEW_RUN_ID, {})
    return dataset


@dataclass(frozen=True)
class _Ran:
    """One step's instance, and each entry's merged input and output by sequence.

    *dataset* is the dataset the instance is bound to, ``None`` for a feature
    that does not read one. A step of :data:`VIEWS` has an empty merged input,
    and *views* holds each entry's table of each camera.
    """

    feature: Feature
    merged: dict[str, pd.DataFrame]
    outputs: dict[str, pd.DataFrame]
    dataset: Dataset | None
    views: dict[str, dict[str, pd.DataFrame]]


def _applied(
    feature: Feature, tables: pd.DataFrame | Mapping[str, pd.DataFrame]
) -> pd.DataFrame:
    """What *feature* writes from a merged input, or from one table per camera."""
    if isinstance(tables, pd.DataFrame):
        return feature.apply(tables)
    assert isinstance(feature, AppliesViews)
    return feature.apply_views(tables)


def _entry_input(ran: _Ran, sequence: str) -> pd.DataFrame | dict[str, pd.DataFrame]:
    """What the step of *ran* applied to the entry *sequence*."""
    return ran.views[sequence] if ran.views else ran.merged[sequence]


def _camera_tables(ran: _Ran, sequence: str) -> dict[str, pd.DataFrame]:
    """One table per camera of an entry, from the step of *ran* applied once each.

    Each camera after the first sees the individuals farther along ``X``.
    """
    merged = ran.merged[sequence]
    return {
        camera: ran.feature.apply(merged.assign(X=merged["X"] * (1.0 + position)))
        for position, camera in enumerate(VIEW_CAMERAS)
    }


def _prepared(
    recipe: Recipe,
    step: FeatureStepSpec,
    directory: Path,
    sequences: tuple[str, ...],
    dataset: Callable[[], Dataset],
) -> tuple[Feature, bool]:
    """The feature that *step* runs, bound and given its state, as a worker builds it.

    A feature that reads the dataset is bound to *dataset*'s. Every lookup keys
    each of *sequences*. Returns the feature and whether ``load_state`` found
    a saved state.
    """
    feature = _built(recipe, step)
    if isinstance(feature, _ReadsTheDataset):
        feature.bind_dataset(dataset())
    labels = LABELS.get(step.feature, _labels)
    lookups: dict[str, DependencyLookup] = {
        "labels": {
            (GROUP, sequence): labels(directory, sequence) for sequence in sequences
        }
    }
    if step.feature in PREDICTIONS:
        predictions = PREDICTIONS[step.feature]
        lookups["predictions"] = {
            (GROUP, sequence): predictions(directory, sequence)
            for sequence in sequences
        }
    if step.feature in FOLD_TABLES:
        lookups["_input_0"] = _fold_lookup(
            directory / step.id / "classifier",
            sequences,
            two_folds=step.feature in TWO_FOLDS,
        )
    if isinstance(feature, ReadsTags):
        tags = _tag_revision(directory, sequences)
        lookups["_tags"] = {(GROUP, sequence): tags for sequence in sequences}
    loaded = feature.load_state(
        _state(directory, step.id), _artifacts(feature, step, directory), lookups
    )
    return feature, loaded


def _default_entries(target: str) -> Entries:
    """The one entry of :data:`SEQUENCE`, its tracks in *target*'s track space."""
    return ((SEQUENCE, _tracks() if _planar(target) else _world_tracks()),)


def _run(
    recipe: Recipe, directory: Path, target: str, entries: Entries | None = None
) -> dict[str, _Ran]:
    """Every step's instance, merged inputs and outputs, run in topological order.

    *entries* default to the one entry of :data:`SEQUENCE`, whose tracks are
    :func:`_tracks` when *target*, the feature the chain is built for, computes
    in a planar space, and :func:`_world_tracks` when its ``track_spaces`` names
    neither ``image_px`` nor ``plane_cm``. A feature that reads the dataset is
    bound to one containing the tracks and a video of every entry. A step
    without a saved state fits on its first entry's merged input, as
    ``run_feature`` fits before it applies. One instance then applies every
    entry in order, as a process worker does.
    """
    entries = _default_entries(target) if entries is None else entries
    sequences = tuple(sequence for sequence, _ in entries)
    built: list[Dataset] = []

    def dataset() -> Dataset:
        if not built:
            build = _views_dataset if target in VIEWS else _entry_dataset
            built.append(build(directory / "dataset", entries))
        return built[0]

    ran: dict[str, _Ran] = {}
    for step in topological_order(recipe):
        assert isinstance(step, FeatureStepSpec)
        views = {
            sequence: _camera_tables(ran[VIEWS[step.feature]], sequence)
            for sequence in (sequences if step.feature in VIEWS else ())
        }
        merged = {
            sequence: pd.DataFrame()
            if views
            else _merged(
                [
                    tracks
                    if isinstance(item, str)
                    else ran[item.step].outputs[sequence]
                    for item in step.inputs
                ],
                directory / step.id / sequence,
                step.feature,
            )
            for sequence, tracks in entries
        }
        feature, loaded = _prepared(recipe, step, directory, sequences, dataset)
        entry_inputs = views if views else merged
        if not loaded:
            assert not views, f"{step.id} reads views and saved no state to load"
            feature.fit(_stream(sequences[0], merged[sequences[0]]))
            feature.save_state(_state(directory, step.id))
        outputs: dict[str, pd.DataFrame] = {}
        for sequence in sequences:
            if not views:
                check_input_columns(
                    feature,
                    merged[sequence].columns,
                    numeric=merged[sequence].select_dtypes("number").columns,
                )
            outputs[sequence] = _applied(feature, entry_inputs[sequence])
        bound = built[0] if isinstance(feature, _ReadsTheDataset) else None
        ran[step.id] = _Ran(feature, merged, outputs, bound, views)
    return ran


# --- the contract -----------------------------------------------------------------------


def _skip_unless_runnable(slug: str) -> None:
    """Skip a feature listed in :data:`UNRUN`, naming the reason.

    Any other feature runs. One whose prerequisites are unmet fails, naming
    them.
    """
    if slug in UNRUN:
        pytest.skip(f"{slug} is not run here: {UNRUN[slug]}")
    unavailable = _declaration(slug).unavailable
    assert unavailable is None, (
        f"{slug} cannot run here: {unavailable}. Install its prerequisites in the "
        "job that runs this module, or list it in UNRUN with the reason no job can."
    )


@pytest.mark.parametrize("slug", SLUGS)
def test_a_feature_writes_the_columns_it_declares(slug: str, tmp_path: Path) -> None:
    _skip_unless_runnable(slug)
    recipe = _chain(slug)
    predicted = resolved_columns(recipe)[slug]
    ran = _run(recipe, tmp_path, slug)[slug]
    merged, output = ran.merged[SEQUENCE], ran.outputs[SEQUENCE]
    provides = declared_provides(FEATURES[_class_name(slug)])
    assert provides is not None

    passed: set[str] = (
        {str(column) for column in merged.columns} if provides.passthrough else set()
    )
    assert_writes_declared_columns(
        slug, predicted, output, passed, declares_empty=provides.is_empty
    )


WORLD_CASES: tuple[str, ...] = ("pose-egocentric",)
"""Features that declare a planar space and also run over a 3D table.

:func:`_planar` selects the planar tracks for each of them, so the 3D table
needs a case of its own.
"""


@pytest.mark.parametrize("slug", WORLD_CASES)
def test_a_feature_of_every_space_writes_its_declared_columns_over_a_world_table(
    slug: str, tmp_path: Path
) -> None:
    recipe = _chain(slug)
    predicted = resolved_columns(recipe)[slug]
    entries: Entries = ((SEQUENCE, _world_tracks()),)
    ran = _run(recipe, tmp_path, slug, entries)[slug]
    merged, output = ran.merged[SEQUENCE], ran.outputs[SEQUENCE]
    provides = declared_provides(FEATURES[_class_name(slug)])
    assert provides is not None

    passed: set[str] = (
        {str(column) for column in merged.columns} if provides.passthrough else set()
    )
    assert_writes_declared_columns(
        slug, predicted, output, passed, declares_empty=provides.is_empty
    )
    assert {"ego_z0", "ego_z1", "ego_z2"} <= {str(column) for column in output.columns}


@pytest.mark.parametrize("slug", SLUGS)
def test_a_feature_writes_the_same_output_from_the_columns_it_is_read_for(
    slug: str, tmp_path: Path
) -> None:
    """A run reads only the columns that ``input_projection`` selects."""
    _skip_unless_runnable(slug)
    if slug in VIEWS:
        pytest.skip(f"{slug}: {_NO_ONE_TABLE}")
    ran = _run(_chain(slug), tmp_path, slug)[slug]
    feature, merged, output = ran.feature, ran.merged[SEQUENCE], ran.outputs[SEQUENCE]
    projection = input_projection(feature)
    if projection is None:
        return
    read = projection.select([str(column) for column in merged.columns])

    projected = feature.apply(merged[read])

    pd.testing.assert_frame_equal(projected, output)


@pytest.mark.parametrize("slug", SLUGS)
def test_removing_a_required_column_raises_the_uniform_error(
    slug: str, tmp_path: Path
) -> None:
    _skip_unless_runnable(slug)
    if slug in VIEWS:
        pytest.skip(f"{slug}: {_NO_ONE_TABLE}")
    ran = _run(_chain(slug), tmp_path, slug)[slug]
    feature, merged = ran.feature, ran.merged[SEQUENCE]
    requires = declared_requires(type(feature))
    assert requires is not None
    values = param_values(feature.params, contract_fields(requires, None))

    for need in needs_of(requires, values):
        meeting = [column for column in merged.columns if need.met_by({str(column)})]
        with pytest.raises(MissingInputColumns) as raised:
            check_input_columns(feature, merged.drop(columns=meeting).columns)
        assert need in raised.value.missing, (slug, need.label)
        assert need.label in str(raised.value)


@pytest.mark.parametrize("slug", SLUGS)
def test_one_instance_applies_two_entries_as_fresh_instances_do(
    slug: str, tmp_path: Path
) -> None:
    """A process worker applies every entry it is given with the instance it built.

    The instance of :func:`_run` has fitted or loaded, and a worker's has loaded,
    so both are compared with a fresh instance. A step that saved a state loads it.
    """
    _skip_unless_runnable(slug)
    if not process_capable(FEATURES[_class_name(slug)]):
        pytest.skip(f"{slug} is not process-capable, and no worker reuses it")
    tracks = _tracks if _planar(slug) else _world_tracks
    entries: Entries = (
        (SEQUENCE, tracks(sequence=SEQUENCE)),
        (SECOND_SEQUENCE, tracks(sequence=SECOND_SEQUENCE, seed=1)),
    )
    recipe = _chain(slug)
    ran = _run(recipe, tmp_path, slug, entries)[slug]
    step = next(step for step in recipe.steps if step.id == slug)
    assert isinstance(step, FeatureStepSpec)

    def dataset() -> Dataset:
        assert ran.dataset is not None
        return ran.dataset

    sequences = (SEQUENCE, SECOND_SEQUENCE)
    worker, loaded = _prepared(recipe, step, tmp_path, sequences, dataset)
    assert loaded or not _state(tmp_path, slug).exists(), (
        f"{slug} saved a state that load_state does not load"
    )
    _ = _applied(worker, _entry_input(ran, SEQUENCE))
    fresh, _ = _prepared(recipe, step, tmp_path, sequences, dataset)
    second = _entry_input(ran, SECOND_SEQUENCE)
    expected = _applied(fresh, second)

    pd.testing.assert_frame_equal(ran.outputs[SECOND_SEQUENCE], expected)
    pd.testing.assert_frame_equal(_applied(worker, second), expected)


PAIRS_ONLY_BY_INPUT = frozenset({"temporal-stack"})
"""Features that relate individuals only in the pairs of their input.

Each declares ``arena-aware`` for that input, and reads a table of individuals one
individual at a time.
"""

WITHOUT_INDIVIDUAL_ROWS = frozenset(
    {"extract-labeled-templates", "extract-templates", "overlay"}
)
"""Features that declare rows of individuals and write an entry output without ``id``.

The template steps write their sample beside the entries, and ``overlay`` a video.
"""

SELECTS_AMONG_INDIVIDUALS = frozenset({"track-subsample"})
"""Features that keep a set number of an entry's rows, with their values unchanged.

An individual keeps fewer rows beside others. The tables here have fewer rows than the
default number, and a comparison of them would pass without a selection.
"""


def _reads_individuals_alone(cls: type) -> bool:
    """Whether *cls* declares rows of individuals that depend on no other individual."""
    alone = getattr(cls, "relates", None) == "none" or _slug(cls) in PAIRS_ONLY_BY_INPUT
    return alone and getattr(cls, "emits", None) in ("individual", "as-input")


READS_INDIVIDUALS_ALONE = [
    _slug(cls)
    for cls in FEATURE_CLASSES
    if _reads_individuals_alone(cls)
    and _slug(cls) not in WITHOUT_INDIVIDUAL_ROWS | SELECTS_AMONG_INDIVIDUALS
]


@pytest.mark.parametrize("order", [["frame", "id"], ["id", "frame"]], ids="-".join)
@pytest.mark.parametrize("slug", READS_INDIVIDUALS_ALONE)
def test_the_other_individuals_of_an_entry_do_not_change_an_individuals_rows(
    slug: str, order: list[str], tmp_path: Path
) -> None:
    """The feature keeps its fit, and applies to the entry and to each individual."""
    _skip_unless_runnable(slug)
    ran = _run(_chain(slug), tmp_path, slug)[slug]
    tables = ran.views[SEQUENCE] if ran.views else {"": ran.merged[SEQUENCE]}
    together: dict[str, pd.DataFrame] = {
        camera: table.sort_values(order, ignore_index=True)
        for camera, table in tables.items()
    }

    def rows_of(individual: object, given: dict[str, pd.DataFrame]) -> pd.DataFrame:
        rows = _applied(ran.feature, given if ran.views else given[""])
        own = rows[rows["id"] == individual]
        assert not own.empty, f"{slug} writes no row of individual {individual}"
        # A summary has a row per state or event in place of a frame.
        if "frame" in own.columns:
            own = own.sort_values("frame")
        return own.reset_index(drop=True)

    individuals: list[object] = next(iter(together.values()))["id"].unique().tolist()
    for individual in individuals:
        alone = {
            camera: table[table["id"] == individual].reset_index(drop=True)
            for camera, table in together.items()
        }
        pd.testing.assert_frame_equal(
            rows_of(individual, together), rows_of(individual, alone)
        )


@pytest.mark.parametrize("slug", sorted(WITHOUT_INDIVIDUAL_ROWS))
def test_a_feature_without_individual_rows_writes_no_id(
    slug: str, tmp_path: Path
) -> None:
    ran = _run(_chain(slug), tmp_path, slug)[slug]

    assert "id" not in ran.outputs[SEQUENCE].columns


def _class_name(slug: str) -> str:
    """The registry key of the feature named *slug*."""
    return next(key for key, cls in FEATURES.items() if _slug(cls) == slug)


# --- a subgroup table has no pair key -----------------------------------------

SUBGROUPING = [
    cls
    for cls in FEATURE_CLASSES
    if "subgroup_col" in getattr(cls, "Params").model_fields
]


@pytest.mark.parametrize("cls", SUBGROUPING, ids=_slug)
def test_a_feature_that_subgroups_writes_no_pair_key_that_is_only_possible(
    cls: type,
) -> None:
    """Validation drops those keys from the columns of a step that sets
    ``subgroup_col``, so no built-in feature may write one that way.
    ``label-statistics`` declares them for a pair table, and refuses
    ``subgroup_col`` beside pair keys when it runs."""
    slug = _slug(cls)
    params: object = getattr(cls, "Params").from_overrides(
        {**PARAMS.get(slug, {}), "subgroup_col": "arena"}
    )
    declared = _declaration(slug)
    assert isinstance(params, BaseModel)
    values = param_values(params, contract_fields(declared.requires, declared.provides))

    pair_keys = {"id1", "id2", "perspective"}
    merged = ColumnSet(possible=frozenset(pair_keys))
    columns = output_columns(declared.provides, merged, values)

    only_possible = pair_keys & (columns.possible - columns.guaranteed)
    assert only_possible == (pair_keys if slug == "label-statistics" else set())
