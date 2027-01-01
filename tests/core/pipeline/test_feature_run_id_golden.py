"""Golden corpus pinning literal feature identifiers.

Every other identity test in the suite asserts identifiers *relative to each
other* (``r2.run_id == r1.run_id``), which passes for any change to the hash
payload as long as the change is self-consistent. This module pins the literal
strings, so an unintended shift fails loudly and an intended one shows up as a
reviewable diff in a single data file.

The split is deliberate: the **matrix lives in code** (``CASES`` below, so adding
coverage is a reviewed change) and the **identifiers live in data**
(``data/feature_run_id_golden.json``, so a shift is one diff).

Regenerating after a deliberate identity change::

    MOSAIC_UPDATE_GOLDEN=1 pytest tests/core/pipeline/test_feature_run_id_golden.py

Then read the resulting diff: every moved line must be explained by the change
that moved it. A line you cannot explain is a bug caught before it reached a
dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest

from mosaic.cli._features import build_feature
from mosaic.core.pipeline._utils import LabelRevisionTerm, ResolvedScope
from mosaic.core.pipeline.definitions.scope import definition_scope
from mosaic.core.pipeline.input_join import InputJoin
from mosaic.core.pipeline.run import compute_run_id

from tests.helpers import (
    MINIMAL_NAME,
    MINIMAL_SOURCE,
    UPDATE_GOLDEN_ENV,
    defined_dataset,
    read_string_golden,
    regenerate_command,
    set_attempt_mode_variables,
    updating_golden,
    write_golden,
)

GOLDEN = "feature_run_id_golden.json"
"""``case id -> run_id``. A plain map so the diff stays readable."""


@dataclass(frozen=True)
class Case:
    """One identity computation, fully specified.

    Attributes:
        case_id: Stable key into the golden file. Never reuse one for different
            content -- a renamed case reads as a moved identifier.
        feature: Registered feature slug.
        inputs: JSON inputs payload, or None for the default ``["tracks"]``.
        params: Params overrides, or None for defaults.
        frame_start: Start of the frame range term.
        frame_end: End of the frame range term.
        scope: Resolved scope entries. Only affects ``scope_dependent`` features.
        tracks_variants: Resolved tracks recipes. Affects any feature reading
            ``tracks``, scope-dependent or not, and is omitted from the payload
            when empty -- which is why every pre-existing case is unaffected.
        compositions: Per-entry ``(group, sequence, ((root, digest), ...))``
            source compositions. **Literals only.** This corpus is deliberately
            filesystem-free, so a value here stands in for what
            ``build_manifest`` would have read, never for a real one. Affects a
            ``scope_dependent`` feature that declares the matching root, and is
            omitted from the payload otherwise -- which is why every pre-existing
            case is unaffected.
        labels_content: The digests of the authored label files a run read, as a
            literal that stands in for what the resolver would measure off disk.
            Omitted from the payload when empty, so no pre-existing case is
            affected.
        label_revisions: The label series revisions a run read. Omitted from the
            payload when empty, so no pre-existing case is affected.
        overlap_frames: The neighbour-context width an overlapped run read.
            Omitted from the payload when zero, which is what keeps every case
            written before it existed at the identifier it already has.
        join: The declared merge of a step over several inputs. Omitted from the
            payload when ``None``, which is what keeps every case written before it
            existed at the identifier it already has.
    """

    case_id: str
    feature: str
    inputs: list[object] | None = None
    params: dict[str, object] | None = None
    frame_start: int | None = None
    frame_end: int | None = None
    scope: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    overlap_frames: int = 0
    join: InputJoin | None = None
    tracks_variants: tuple[str, ...] = field(default_factory=tuple)
    labels_variants: tuple[str, ...] = field(default_factory=tuple)
    labels_content: tuple[str, ...] = field(default_factory=tuple)
    label_revisions: tuple[LabelRevisionTerm, ...] = field(default_factory=tuple)
    compositions: tuple[tuple[str, str, tuple[tuple[str, str], ...]], ...] = field(
        default_factory=tuple
    )


# Features that construct from ``["tracks"]`` with default params. Listed
# explicitly rather than swept from the registry so that adding a feature is a
# deliberate corpus change; ``test_every_constructible_feature_is_covered``
# below is what stops one being forgotten.
_TRACKS_DEFAULT_FEATURES = (
    "approach-avoidance",
    "body-length",
    "body-scale",
    "collective-motion-metrics",
    "egocentric-crop",
    "ffgroups",
    "ffgroups-metrics",
    "heading",
    "hidra",
    "id-tag-columns",
    "individual-wavelet",
    "interaction-crop-pipeline",
    "keypoint-kinematics",
    "label-statistics",
    "movement-filter-interpolate",
    "movement-smooth",
    "nearest-neighbor",
    "neighbor-delta-response",
    "nn-delta-bins",
    "nn-delta-response",
    "orientation-rel",
    "overlay",
    "pair-egocentric",
    "pair-facing",
    "pair-interaction-filter",
    "pair-posedistance-pca",
    "pair-position",
    "pair-series-correlation",
    "pair-wavelet",
    "scale-to-cm",
    "social-motion-summary",
    "speed-angvel",
    "track-coverage",
    "track-subsample",
    "trajectory-smooth",
    "visual-network",
)

_TEMPLATES_REF: dict[str, object] = {
    "feature": "extract-templates",
    "pattern": "templates.parquet",
    "load": {"kind": "parquet"},
}

_PCA_MODEL_REF: dict[str, object] = {
    "feature": "pair-posedistance-pca",
    "run_id": "0.3-0123456789",
    "pattern": "model.joblib",
}

_APPLY_MODELS: dict[str, tuple[str, list[object]]] = {
    "arhmm": ("arhmm/from-pair-wavelet", [{"feature": "pair-wavelet"}]),
    "vame": ("vame", ["tracks"]),
    "global-identity-model": (
        "global-identity-model/from-egocentric-crop",
        [{"feature": "egocentric-crop"}],
    ),
    "global-identity-embedding": (
        "global-identity-embedding/from-egocentric-crop",
        [{"feature": "egocentric-crop"}],
    ),
    "global-identity-dinov2-temporal": (
        "global-identity-dinov2-temporal/from-egocentric-crop",
        [{"feature": "egocentric-crop"}],
    ),
}
"""The scope-dependent fitters that can apply a ``model``, by slug.

The value is the prefix of the fitter's own cases, and its inputs.

Each is a pair of cases below. The fit the model came from is the identity of the
apply, so the two scopes of a pair must agree where the scopes of a fit differ.
"""

_VAME_REFERENCES: dict[str, object] = {
    "centered_reference_keypoint": 0,
    "orientation_reference_keypoint": 1,
}

_TWO_RESULTS: list[object] = [
    {"feature": "speed-angvel", "run_id": "0.1-aaaaaaaaaa"},
    {"feature": "heading", "run_id": "0.1-bbbbbbbbbb"},
]

_BEHAVIOR_TERM = LabelRevisionTerm(
    series="behavior",
    origin_uuid="00000000-0000-0000-0000-000000000001",
    key="7",
    digest="9c8b7a6d5e4f3a2b",
    revision=2,
    payload_digest="1f2e3d4c5b6a7988",
)
"""One revision of the ``behavior`` series, as a resolution records it."""

CASES: tuple[Case, ...] = (
    # --- every default-constructible feature, default everything ---
    *(
        Case(case_id=f"{slug}/default", feature=slug)
        for slug in _TRACKS_DEFAULT_FEATURES
    ),
    # --- params participate in identity ---
    Case(
        case_id="scale-to-bl/length",
        feature="scale-to-bl",
        params={"length": 12.0},
    ),
    Case(
        case_id="speed-angvel/params-smooth",
        feature="speed-angvel",
        params={"smooth_window": 11},
    ),
    Case(
        case_id="pair-wavelet/params-nfreq",
        feature="pair-wavelet",
        params={"n_freq": 20},
    ),
    Case(
        case_id="individual-wavelet/params-nfreq",
        feature="individual-wavelet",
        params={"n_freq": 20},
    ),
    Case(
        case_id="pair-wavelet/method-motionmapper",
        feature="pair-wavelet",
        params={"method": "motionmapper", "omega0": 5.0},
    ),
    Case(
        case_id="individual-wavelet/method-motionmapper",
        feature="individual-wavelet",
        params={"method": "motionmapper", "omega0": 5.0},
    ),
    Case(
        case_id="pair-wavelet/method-motionmapper-kernel-fourier",
        feature="pair-wavelet",
        params={"method": "motionmapper", "omega0": 5.0, "kernel": "fourier"},
    ),
    Case(
        case_id="individual-wavelet/method-motionmapper-kernel-fourier",
        feature="individual-wavelet",
        params={"method": "motionmapper", "omega0": 5.0, "kernel": "fourier"},
    ),
    Case(
        case_id="individual-wavelet/series-recording",
        feature="individual-wavelet",
        params={"series": "recording"},
    ),
    Case(
        case_id="individual-wavelet/series-recording-method-motionmapper",
        feature="individual-wavelet",
        params={"series": "recording", "method": "motionmapper", "omega0": 5.0},
    ),
    Case(
        case_id="pair-interaction-filter/position-columns",
        feature="pair-interaction-filter",
        params={"position_columns": ["X#head", "Y#head"]},
    ),
    Case(
        case_id="keypoint-kinematics/heading",
        feature="keypoint-kinematics",
        params={"heading": [3, 6]},
    ),
    # pose-egocentric has a required ``origin`` and so is not
    # default-constructible.
    Case(
        case_id="pose-egocentric/params-heading",
        feature="pose-egocentric",
        params={"origin": [1], "heading": [0, 1]},
    ),
    # pair-world requires ``front`` and ``rear`` and so is not
    # default-constructible.
    Case(
        case_id="pair-world/params-front-rear",
        feature="pair-world",
        params={"front": 0, "rear": 1},
    ),
    Case(
        case_id="pair-keypoints/heading",
        feature="pair-keypoints",
        params={"heading": [3, 6]},
    ),
    Case(
        case_id="pair-keypoints/inter-distances",
        feature="pair-keypoints",
        params={"heading": [3, 6], "inter_distances": [[0, 0], [3, 6]]},
    ),
    Case(
        case_id="frame-aggregate/column-speed",
        feature="frame-aggregate",
        params={"columns": ["SPEED"]},
    ),
    Case(
        case_id="derive-columns/speed-scaled",
        feature="derive-columns",
        params={"columns": [{"name": "speed_scaled", "expr": "speed * 30 / 100"}]},
    ),
    Case(
        case_id="neighbor-map/half-width",
        feature="neighbor-map",
        inputs=[{"feature": "neighbor-delta-response"}],
        params={"half_width": 8.0},
    ),
    Case(
        case_id="sequence-aggregate/column-speed",
        feature="sequence-aggregate",
        params={"columns": ["SPEED"]},
    ),
    Case(
        case_id="individual-aggregate/column-speed",
        feature="individual-aggregate",
        params={"columns": ["SPEED"]},
    ),
    Case(
        case_id="event-response/onset-times",
        feature="event-response",
        params={"onset_times": [1.0, 2.5], "value_column": "SPEED"},
    ),
    Case(
        case_id="pair-series-correlation/circular-lag",
        feature="pair-series-correlation",
        params={"method": "circular", "max_lag_s": 2.0, "min_samples": 20},
    ),
    Case(
        case_id="roi-occupancy/inline-disc",
        feature="roi-occupancy",
        params={
            "rois": [
                {
                    "name": "center",
                    "shape": {"kind": "circle", "cx": 320.0, "cy": 240.0, "r": 50.0},
                }
            ]
        },
    ),
    Case(
        case_id="collective-motion-metrics/subgroups-alpha",
        feature="collective-motion-metrics",
        params={"subgroup_col": "event", "area_method": "alpha_shape", "alpha": 60.0},
    ),
    Case(
        case_id="social-motion-summary/subgroups-group-size",
        feature="social-motion-summary",
        params={"subgroup_col": "group_size"},
    ),
    Case(
        case_id="social-motion-summary/exclude-unbridgeable-frame-scope",
        feature="social-motion-summary",
        params={"exclude_cols": ["unbridgeable"], "exclude_scope": "frame"},
    ),
    Case(
        case_id="ffgroups-metrics/exclude-unbridgeable-frame-scope",
        feature="ffgroups-metrics",
        params={"exclude_cols": ["unbridgeable"], "exclude_scope": "frame"},
    ),
    Case(
        case_id="trajectory-smooth/long-run-frames-60",
        feature="trajectory-smooth",
        params={"long_run_frames": 60},
    ),
    Case(
        case_id="egocentric-crop/center-mode-xy",
        feature="egocentric-crop",
        params={"center_mode": "xy"},
    ),
    # local-order-metrics has a required ``radius`` and so is not
    # default-constructible; it is covered by these bespoke cases instead.
    Case(
        case_id="local-order-metrics/radius-position",
        feature="local-order-metrics",
        params={"radius": 150.0},
    ),
    Case(
        case_id="local-order-metrics/params-shells",
        feature="local-order-metrics",
        params={"radius": 150.0, "n_shells": 4},
    ),
    Case(
        case_id="local-order-metrics/radius-body-scale",
        feature="local-order-metrics",
        params={
            "radius": 3.0,
            "radius_units": "body_scale",
            "body_scale": {"feature": "body-scale__from__tracks"},
        },
    ),
    # --- the frame range participates in identity ---
    Case(
        case_id="speed-angvel/frames-0-100",
        feature="speed-angvel",
        frame_start=0,
        frame_end=100,
    ),
    Case(
        case_id="speed-angvel/frames-0-200",
        feature="speed-angvel",
        frame_start=0,
        frame_end=200,
    ),
    # --- overlap participates in identity, and is omitted when zero ---
    #
    # `overlap-0` exists to be *equal* to `speed-angvel/default`: that equality
    # in the data file is the omit-when-zero rule, asserted rather than
    # described, and it is what keeps every identifier on every existing dataset
    # where it is. The other two must differ from it and from each other,
    # because an overlapped run writes different numbers at the same keys.
    Case(
        case_id="speed-angvel/overlap-0",
        feature="speed-angvel",
        overlap_frames=0,
    ),
    Case(
        case_id="speed-angvel/overlap-30",
        feature="speed-angvel",
        overlap_frames=30,
    ),
    Case(
        case_id="speed-angvel/overlap-60",
        feature="speed-angvel",
        overlap_frames=60,
    ),
    # --- a declared merge participates in identity, and is omitted when unset ---
    #
    # `two-inputs` is the undeclared step the four declared ones differ from. The
    # four pairs of `missing` and `extra` are four computations: they keep or
    # refuse the rows of input 0 that a later input does not cover, and refuse or
    # drop the rows of a later input that match none.
    Case(
        case_id="individual-aggregate/two-inputs",
        feature="individual-aggregate",
        inputs=_TWO_RESULTS,
        params={"columns": ["SPEED"]},
    ),
    Case(
        case_id="individual-aggregate/join-keep-refuse",
        feature="individual-aggregate",
        inputs=_TWO_RESULTS,
        params={"columns": ["SPEED"]},
        join=InputJoin(missing="keep", extra="refuse"),
    ),
    Case(
        case_id="individual-aggregate/join-keep-drop",
        feature="individual-aggregate",
        inputs=_TWO_RESULTS,
        params={"columns": ["SPEED"]},
        join=InputJoin(missing="keep", extra="drop"),
    ),
    Case(
        case_id="individual-aggregate/join-refuse-refuse",
        feature="individual-aggregate",
        inputs=_TWO_RESULTS,
        params={"columns": ["SPEED"]},
        join=InputJoin(missing="refuse", extra="refuse"),
    ),
    Case(
        case_id="individual-aggregate/join-refuse-drop",
        feature="individual-aggregate",
        inputs=_TWO_RESULTS,
        params={"columns": ["SPEED"]},
        join=InputJoin(missing="refuse", extra="drop"),
    ),
    # --- scope participates only for scope_dependent features (P2d) ---
    Case(
        case_id="speed-angvel/scope-a", feature="speed-angvel", scope=(("", "seq_a"),)
    ),
    Case(
        case_id="speed-angvel/scope-ab",
        feature="speed-angvel",
        scope=(("", "seq_a"), ("", "seq_b")),
    ),
    Case(
        case_id="pair-posedistance-pca/dimensions-3",
        feature="pair-posedistance-pca",
        params={"dimensions": 3},
    ),
    Case(
        case_id="pair-posedistance-pca/scope-a",
        feature="pair-posedistance-pca",
        scope=(("", "seq_a"),),
    ),
    Case(
        case_id="pair-posedistance-pca/scope-ab",
        feature="pair-posedistance-pca",
        scope=(("", "seq_a"), ("", "seq_b")),
    ),
    # A model names a fitted basis, and the scope then reads no fit: the pair must
    # agree, where the two cases above differ.
    Case(
        case_id="pair-posedistance-pca/model-scope-a",
        feature="pair-posedistance-pca",
        params={"model": _PCA_MODEL_REF},
        scope=(("", "seq_a"),),
    ),
    Case(
        case_id="pair-posedistance-pca/model-scope-ab",
        feature="pair-posedistance-pca",
        params={"model": _PCA_MODEL_REF},
        scope=(("", "seq_a"), ("", "seq_b")),
    ),
    # The composition guard, and it is a guard rather than coverage: this feature
    # declares consumed_roots = (), so a composition in scope must reach nothing.
    # Its identifier must equal `pair-posedistance-pca/scope-ab` exactly -- if it
    # ever differs, a composition leaked into a feature that does not read the
    # root, which is the false invalidation the media-storage note warns about
    # and which would couple every table-only feature to media it never opened.
    Case(
        case_id="pair-posedistance-pca/scope-ab-composition-ignored",
        feature="pair-posedistance-pca",
        scope=(("", "seq_a"), ("", "seq_b")),
        compositions=(
            ("", "seq_a", (("media_raw", "aaaaaaaaaa"),)),
            ("", "seq_b", (("tracks_raw", "bbbbbbbbbb"),)),
        ),
    ),
    # --- feature-to-feature inputs ---
    Case(
        case_id="temporal-stack/from-speed-angvel",
        feature="temporal-stack",
        inputs=[{"feature": "speed-angvel"}],
    ),
    Case(
        case_id="temporal-stack/from-speed-angvel-pinned",
        feature="temporal-stack",
        inputs=[{"feature": "speed-angvel", "run_id": "0.1-deadbeef01"}],
    ),
    Case(
        case_id="extract-templates/from-pair-wavelet",
        feature="extract-templates",
        inputs=[{"feature": "pair-wavelet"}],
        params={"n_templates": 500},
    ),
    # --- scope_dependent global fitters ---
    Case(
        case_id="arhmm/from-pair-wavelet/scope-a",
        feature="arhmm",
        inputs=[{"feature": "pair-wavelet"}],
        scope=(("", "seq_a"),),
    ),
    Case(
        case_id="arhmm/from-pair-wavelet/scope-ab",
        feature="arhmm",
        inputs=[{"feature": "pair-wavelet"}],
        scope=(("", "seq_a"), ("", "seq_b")),
    ),
    # series: "recording" names the run through the field, and the scope still
    # names a fit. The same run given a model applies it, whatever the scope.
    *(
        Case(
            case_id=f"arhmm/from-pair-wavelet/series-recording-{label}",
            feature="arhmm",
            inputs=[{"feature": "pair-wavelet"}],
            params={**params, "series": "recording"},
            scope=scope,
        )
        for label, params, scope in (
            ("scope-a", {}, (("", "seq_a"),)),
            ("scope-ab", {}, (("", "seq_a"), ("", "seq_b"))),
            (
                "model-scope-a",
                {"model": {"feature": "arhmm", "run_id": "0.1-0123456789"}},
                (("", "seq_a"),),
            ),
            (
                "model-scope-ab",
                {"model": {"feature": "arhmm", "run_id": "0.1-0123456789"}},
                (("", "seq_a"), ("", "seq_b")),
            ),
        )
    ),
    # With standardize off, a fit under series: "entry" reads a missing value as
    # the column mean, which names it. A recording fit and an apply do not.
    *(
        Case(
            case_id=f"arhmm/from-pair-wavelet/unstandardized-{label}",
            feature="arhmm",
            inputs=[{"feature": "pair-wavelet"}],
            params={**params, "standardize": False},
            scope=scope,
        )
        for label, params, scope in (
            ("scope-a", {}, (("", "seq_a"),)),
            ("scope-ab", {}, (("", "seq_a"), ("", "seq_b"))),
            ("series-recording-scope-a", {"series": "recording"}, (("", "seq_a"),)),
            (
                "model-scope-a",
                {"model": {"feature": "arhmm", "run_id": "0.1-0123456789"}},
                (("", "seq_a"),),
            ),
        )
    ),
    # The default sweep cannot construct vame, which requires its two reference
    # keypoints.
    Case(
        case_id="vame/scope-a",
        feature="vame",
        inputs=["tracks"],
        params=_VAME_REFERENCES,
        scope=(("", "seq_a"),),
    ),
    Case(
        case_id="vame/scope-ab",
        feature="vame",
        inputs=["tracks"],
        params=_VAME_REFERENCES,
        scope=(("", "seq_a"), ("", "seq_b")),
    ),
    # --- identity models: stream fitters, so the scope IS the training set ---
    # These three take egocentric crops, not tracks, so they are unreachable by
    # test_every_constructible_feature_is_covered (which probes with the default
    # ``["tracks"]`` payload and skips anything that will not construct from it).
    # Each is paired scope-a/scope-ab: the two entries of a pair must differ, and
    # a pair that agrees is the P2f defect visible in the data file.
    Case(
        case_id="global-identity-model/from-egocentric-crop/scope-a",
        feature="global-identity-model",
        inputs=[{"feature": "egocentric-crop"}],
        scope=(("", "seq_a"),),
    ),
    Case(
        case_id="global-identity-model/from-egocentric-crop/scope-ab",
        feature="global-identity-model",
        inputs=[{"feature": "egocentric-crop"}],
        scope=(("", "seq_a"), ("", "seq_b")),
    ),
    Case(
        case_id="global-identity-embedding/from-egocentric-crop/scope-a",
        feature="global-identity-embedding",
        inputs=[{"feature": "egocentric-crop"}],
        scope=(("", "seq_a"),),
    ),
    Case(
        case_id="global-identity-embedding/from-egocentric-crop/scope-ab",
        feature="global-identity-embedding",
        inputs=[{"feature": "egocentric-crop"}],
        scope=(("", "seq_a"), ("", "seq_b")),
    ),
    # The rename from ``global-identity-megadescriptor`` was identity-neutral.
    # A feature's own slug is not hashed and every Params field name survived,
    # so pinning the three defaults that moved -- model_name, image_size,
    # weights_name -- reproduces the digest that feature minted under its old
    # name, ``0.1-8aebe700d2``. If this line moves, the rename changed a recipe
    # and not just a name.
    Case(
        case_id="global-identity-embedding/from-egocentric-crop/megadescriptor-pinned",
        feature="global-identity-embedding",
        inputs=[{"feature": "egocentric-crop"}],
        params={
            "model_name": "BVRA/MegaDescriptor-L-384",
            "image_size": (384, 384),
            "weights_name": "megadescriptor_identity",
        },
        scope=(("", "seq_a"),),
    ),
    Case(
        case_id="global-identity-dinov2-temporal/from-egocentric-crop/scope-a",
        feature="global-identity-dinov2-temporal",
        inputs=[{"feature": "egocentric-crop"}],
        scope=(("", "seq_a"),),
    ),
    Case(
        case_id="global-identity-dinov2-temporal/from-egocentric-crop/scope-ab",
        feature="global-identity-dinov2-temporal",
        inputs=[{"feature": "egocentric-crop"}],
        scope=(("", "seq_a"), ("", "seq_b")),
    ),
    # --- the same fitters applying a model: the scope is where it is applied ---
    *(
        Case(
            case_id=f"{prefix}/model-{label}",
            feature=slug,
            inputs=inputs,
            params={
                **(_VAME_REFERENCES if slug == "vame" else {}),
                "model": {"feature": slug, "run_id": "0.1-0123456789"},
            },
            scope=scope,
        )
        for slug, (prefix, inputs) in _APPLY_MODELS.items()
        for label, scope in (
            ("scope-a", (("", "seq_a"),)),
            ("scope-ab", (("", "seq_a"), ("", "seq_b"))),
        )
    ),
    # --- params-level global fitters: the templates ref is the training set ---
    Case(
        case_id="global-tsne/templates",
        feature="global-tsne",
        inputs=[{"feature": "pair-wavelet"}],
        params={"templates": _TEMPLATES_REF},
    ),
    Case(
        case_id="global-tsne/templates-unmapped",
        feature="global-tsne",
        inputs=[{"feature": "pair-wavelet"}],
        params={"templates": _TEMPLATES_REF, "map_rows": False},
    ),
    Case(
        case_id="global-scaler/templates",
        feature="global-scaler",
        inputs=[{"feature": "pair-wavelet"}],
        params={"templates": _TEMPLATES_REF},
    ),
    Case(
        case_id="global-kmeans/templates",
        feature="global-kmeans",
        inputs=[{"feature": "global-tsne"}],
        params={"templates": _TEMPLATES_REF},
    ),
    Case(
        case_id="xgboost/templates",
        feature="xgboost",
        inputs=[{"feature": "global-scaler"}],
        params={"templates": _TEMPLATES_REF, "default_class": 0},
    ),
    Case(
        case_id="xgboost/cv-sequence",
        feature="xgboost",
        inputs=[{"feature": "global-scaler"}],
        params={"templates": _TEMPLATES_REF, "default_class": 0, "cv_folds": 3},
    ),
    Case(
        case_id="xgboost/cv-block",
        feature="xgboost",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "default_class": 0,
            "cv_folds": 3,
            "cv_unit": "block",
            "cv_blocks_per_sequence": 6,
            "cv_gap_frames": 25,
        },
    ),
    Case(
        case_id="xgboost/cv-grouped",
        feature="xgboost",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "default_class": 0,
            "cv_folds": 3,
            "cv_group_by": {"s1": "mouse-a", "s2": ["mouse-a", "day-1"]},
        },
    ),
    Case(
        case_id="sequence-classifier/templates",
        feature="sequence-classifier",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "labels": {"kind": "behavior"},
            "default_class": 0,
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="lightning-action/templates",
        feature="lightning-action",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "labels": {"kind": "behavior"},
            "default_class": 0,
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="sequence-classifier/label-remap",
        feature="sequence-classifier",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "labels": {"kind": "behavior", "remap": {"2": 1}, "mask": [3]},
            "default_class": 0,
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="sequence-classifier/tcn-cross-validated",
        feature="sequence-classifier",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "labels": {"kind": "behavior"},
            "default_class": 0,
            "head": "tcn",
            "head_config": {"blocks": 5},
            "cv_folds": 5,
            "device": "cpu",
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="sequence-classifier/tcn-cv-block",
        feature="sequence-classifier",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "labels": {"kind": "behavior"},
            "default_class": 0,
            "head": "tcn",
            "head_config": {"blocks": 5},
            "cv_folds": 5,
            "cv_unit": "block",
            "cv_blocks_per_sequence": 10,
            "cv_gap_frames": 127,
            "device": "cpu",
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="xgboost/cv-recordings",
        feature="xgboost",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "default_class": 0,
            "cv_folds": 3,
            "cv_continuous_groups": ["rec", "hive"],
        },
    ),
    Case(
        case_id="sequence-classifier/cv-recordings",
        feature="sequence-classifier",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "labels": {"kind": "behavior"},
            "default_class": 0,
            "cv_folds": 2,
            "cv_continuous_groups": ["rec"],
            "device": "cpu",
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="sequence-classifier/cv-grouped",
        feature="sequence-classifier",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "labels": {"kind": "behavior"},
            "default_class": 0,
            "cv_folds": 2,
            "cv_group_by": {"train:s1": "mouse-a", "train:s2": "mouse-a"},
            "device": "cpu",
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="sequence-classifier/label-smoothing",
        feature="sequence-classifier",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "labels": {"kind": "behavior"},
            "default_class": 0,
            "label_smoothing": 0.1,
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="sequence-classifier/tcn-stages",
        feature="sequence-classifier",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "labels": {"kind": "behavior"},
            "default_class": 0,
            "head": "tcn",
            "head_config": {"stages": 2},
            "device": "cpu",
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="sequence-classifier/warm-start",
        feature="sequence-classifier",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "labels": {"kind": "behavior"},
            "default_class": 0,
            "init_from": {
                "feature": "sequence-classifier__from__global-scaler",
                "run_id": "0.2-aaaaaaaaaa",
            },
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="sequence-classifier/transformer",
        feature="sequence-classifier",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "labels": {"kind": "behavior"},
            "default_class": 0,
            "head": "transformer",
            "head_config": {"window": 32},
            "device": "cpu",
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="sequence-classifier/unet",
        feature="sequence-classifier",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "labels": {"kind": "behavior"},
            "default_class": 0,
            "head": "unet",
            "head_config": {"depth": 3},
            "device": "cpu",
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="multi-head-classifier/templates",
        feature="multi-head-classifier",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "labels": {"kind": "behavior"},
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="multi-head-classifier/cv-folds",
        feature="multi-head-classifier",
        inputs=[{"feature": "global-scaler"}],
        params={
            "templates": _TEMPLATES_REF,
            "labels": {"kind": "behavior", "mask": [3]},
            "category": "column",
            "category_column": "lab",
            "heads": "shared",
            "head": "tcn",
            "head_config": {"blocks": 5},
            "cv_folds": 3,
            "device": "cpu",
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    # --- averaging and blending classifier runs ---
    #
    # Two runs of one classifier are the ensemble's inputs. Only weights "fit"
    # reads its stream, so only that case's identifier holds the scope.
    Case(
        case_id="probability-ensemble/uniform",
        feature="probability-ensemble",
        inputs=[
            {"feature": "xgboost", "run_id": "0.4-aaaaaaaaaa"},
            {"feature": "xgboost", "run_id": "0.4-bbbbbbbbbb"},
        ],
        params={"default_class": 0},
        scope=(("train", "s1"),),
    ),
    Case(
        case_id="probability-ensemble/weights-listed",
        feature="probability-ensemble",
        inputs=[
            {"feature": "xgboost", "run_id": "0.4-aaaaaaaaaa"},
            {"feature": "xgboost", "run_id": "0.4-bbbbbbbbbb"},
        ],
        params={"default_class": 0, "weights": [2.0, 1.0]},
    ),
    Case(
        case_id="probability-ensemble/fit",
        feature="probability-ensemble",
        inputs=[
            {"feature": "xgboost", "run_id": "0.4-aaaaaaaaaa"},
            {"feature": "xgboost", "run_id": "0.4-bbbbbbbbbb"},
        ],
        params={
            "default_class": 0,
            "weights": "fit",
            "labels": {"kind": "behavior"},
            "score_classes": [0, 1, 2],
        },
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    # --- tuning thresholds, and applying them ---
    #
    # ``tune-threshold`` reads its input's fold table, so the scope is not hashed,
    # as for a fitted blend. The ensemble case below names its thresholds by run:
    # ``probability-ensemble/uniform`` above, with no threshold, keeps the
    # identifier it had before the field took a reference.
    Case(
        case_id="tune-threshold/default",
        feature="tune-threshold",
        inputs=[{"feature": "xgboost", "run_id": "0.4-aaaaaaaaaa"}],
        params={"default_class": 0},
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="tune-threshold/pooled-f1-positive-class",
        feature="tune-threshold",
        inputs=[{"feature": "xgboost", "run_id": "0.4-aaaaaaaaaa"}],
        params={
            "default_class": 0,
            "metric": "pooled_f1",
            "classes": [1],
            "grid": [0.1, 0.2, 0.3],
            "nested": False,
        },
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="tune-threshold/head",
        feature="tune-threshold",
        inputs=[{"feature": "multi-head-classifier", "run_id": "0.1-aaaaaaaaaa"}],
        params={
            "default_class": 0,
            "metric": "pooled_f1",
            "classes": [1],
            "head": "attack",
            "head_category": "alpha",
            "nested": False,
        },
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="probability-ensemble/head",
        feature="probability-ensemble",
        inputs=[{"feature": "multi-head-classifier", "run_id": "0.1-aaaaaaaaaa"}],
        params={
            "default_class": 0,
            "head": "attack",
            "head_category": "alpha",
        },
    ),
    Case(
        case_id="probability-ensemble/blend-behaviors",
        feature="probability-ensemble",
        inputs=[
            {"feature": "multi-head-classifier", "run_id": "0.1-aaaaaaaaaa"},
            {"feature": "multi-head-classifier", "run_id": "0.1-bbbbbbbbbb"},
        ],
        params={"blend": "behaviors"},
    ),
    Case(
        case_id="probability-ensemble/tuned-threshold",
        feature="probability-ensemble",
        inputs=[{"feature": "xgboost", "run_id": "0.4-aaaaaaaaaa"}],
        params={
            "default_class": 0,
            "decision_threshold": {
                "feature": "tune-threshold",
                "run_id": "0.1-0123456789",
                "pattern": "thresholds.parquet",
            },
        },
    ),
    Case(
        case_id="probability-ensemble/threshold-mapping",
        feature="probability-ensemble",
        inputs=[{"feature": "xgboost", "run_id": "0.4-aaaaaaaaaa"}],
        params={"default_class": 0, "decision_threshold": {0: 1.0, 1: 0.2}},
    ),
    # --- calibrating a classifier's probabilities ---
    #
    # Like ``tune-threshold``, the step reads its input's fold table, so the scope
    # is not hashed.
    Case(
        case_id="calibrate-probabilities/default",
        feature="calibrate-probabilities",
        inputs=[{"feature": "xgboost", "run_id": "0.4-aaaaaaaaaa"}],
        params={"default_class": 0},
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="calibrate-probabilities/isotonic",
        feature="calibrate-probabilities",
        inputs=[{"feature": "xgboost", "run_id": "0.4-aaaaaaaaaa"}],
        params={"default_class": 0, "method": "isotonic", "normalize": False},
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    # --- smoothing a classifier's probabilities ---
    #
    # A per-frame step over one classifier run, which hashes no scope.
    Case(
        case_id="smooth-probabilities/gaussian",
        feature="smooth-probabilities",
        inputs=[{"feature": "xgboost", "run_id": "0.4-aaaaaaaaaa"}],
        params={"default_class": 0},
    ),
    Case(
        case_id="smooth-probabilities/median-min-bout",
        feature="smooth-probabilities",
        inputs=[{"feature": "xgboost", "run_id": "0.4-aaaaaaaaaa"}],
        params={
            "default_class": 0,
            "method": "median",
            "window": 7,
            "min_bout_frames": 3,
        },
    ),
    # --- scoring against labels ---
    #
    # Both are scope-dependent: the entries scored, or the entries a label map
    # is fitted on, name the run. Each reads one labels variant.
    Case(
        case_id="evaluate-labels/classifier",
        feature="evaluate-labels",
        inputs=[{"feature": "xgboost"}],
        params={"perspective": 0, "average_over": [0, 1, 2]},
        scope=(("test", "s3"),),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="evaluate-labels/bootstrap",
        feature="evaluate-labels",
        inputs=[{"feature": "xgboost"}],
        params={
            "perspective": 0,
            "average_over": [0, 1, 2],
            "bootstrap": 200,
            "bootstrap_seed": 1,
        },
        scope=(("test", "s3"),),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="evaluate-labels/label-mask",
        feature="evaluate-labels",
        inputs=[{"feature": "xgboost"}],
        params={
            "labels": {"kind": "behavior", "mask": [3]},
            "perspective": 0,
            "average_over": [0, 1, 2],
        },
        scope=(("test", "s3"),),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="evaluate-labels/behavior",
        feature="evaluate-labels",
        inputs=[{"feature": "xgboost"}],
        params={
            "labels": {"kind": "behavior", "behavior": "attack", "mask": [3]},
            "perspective": 0,
            "average_over": [0, 1, 2],
        },
        scope=(("test", "s3"),),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="evaluate-labels/clusters-label-map",
        feature="evaluate-labels",
        inputs=[{"feature": "global-kmeans"}],
        params={
            "mode": "clusters",
            "prediction_column": "cluster",
            "label_map": {
                "feature": "fit-label-map",
                "pattern": "label_map.parquet",
                "load": {"kind": "parquet"},
            },
        },
        scope=(("test", "s3"),),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    Case(
        case_id="fit-label-map/train",
        feature="fit-label-map",
        inputs=[{"feature": "global-kmeans"}],
        scope=(("train", "s1"), ("train", "s2")),
        labels_variants=("convert-labels-calms21_npy.0.3-dddddddddd",),
    ),
    # --- predictions read onto rows ---
    #
    # The bridge reads the tracks by default and names the predictions variant it
    # reads, so a conversion with other params moves its identifier.
    Case(
        case_id="label-predictions/default",
        feature="label-predictions",
        labels_variants=("convert-labels-predictions_table.0.1-dddddddddd",),
    ),
    # --- the resolved tracks variant ---
    #
    # ``speed-angvel/default`` above is the same feature with no variants
    # resolved, so the four together pin the whole rule: absent differs from
    # present, one variant differs from two, and two orderings of one pair agree.
    Case(
        case_id="speed-angvel/tracks-one-variant",
        feature="speed-angvel",
        tracks_variants=("convert-trex_npz.0.1-aaaaaaaaaa",),
    ),
    Case(
        case_id="speed-angvel/tracks-two-variants",
        feature="speed-angvel",
        tracks_variants=("convert-trex_npz.0.1-aaaaaaaaaa", "trex.0.1-bbbbbbbbbb"),
    ),
    # Deliberately equal to the line above: which recipes a run read is a set,
    # so the two spellings must digest alike. The equality in the data file is
    # the assertion.
    Case(
        case_id="speed-angvel/tracks-two-variants-reversed",
        feature="speed-angvel",
        tracks_variants=("trex.0.1-bbbbbbbbbb", "convert-trex_npz.0.1-aaaaaaaaaa"),
    ),
    # --- the resolved labels variant ---
    #
    # id-tag-columns reads labels, so a resolved label recipe must move its
    # identifier. The pair pins the whole rule: the two are the same feature and
    # params, differing only in labels_variants, so present must differ from
    # absent -- and the ``_labels`` term is omitted when empty, which is why every
    # pre-existing case (none of which resolves a label variant) is unaffected.
    # Adjacent, so an accidental agreement would be visible in the data file.
    Case(
        case_id="id-tag-columns/no-labels-variant",
        feature="id-tag-columns",
        params={
            "labels": {"kind": "id_tags"},
            "label_kind": "id_tags",
            "fields": ["focal"],
        },
    ),
    Case(
        case_id="id-tag-columns/labels-one-variant",
        feature="id-tag-columns",
        params={
            "labels": {"kind": "id_tags"},
            "label_kind": "id_tags",
            "fields": ["focal"],
        },
        labels_variants=("convert-labels-boris_aggregated_csv.0.1-cccccccccc",),
    ),
    # --- the content of the authored labels a run read ---
    #
    # An authored label row records no run id, so the content of its file reaches
    # the identifier through a term of its own. The pair differs only in that term,
    # and the term is a literal that stands in for the digest the resolver measures
    # off disk. It is omitted when empty, so no case without it moves.
    Case(
        case_id="id-tag-columns/labels-content-a",
        feature="id-tag-columns",
        params={
            "labels": {"kind": "id_tags"},
            "label_kind": "id_tags",
            "fields": ["focal"],
        },
        labels_content=("a1b2c3d4e5",),
    ),
    Case(
        case_id="id-tag-columns/labels-content-b",
        feature="id-tag-columns",
        params={
            "labels": {"kind": "id_tags"},
            "label_kind": "id_tags",
            "fields": ["focal"],
        },
        labels_content=("f6e5d4c3b2",),
    ),
    # --- the tag table revision a run read ---
    #
    # sequence-tag-columns reads the sequence tags it names, so the term over them
    # must move its identifier. The pair differs only in label_revisions, so a run
    # that read a revision must differ from one that read none. The term is a
    # literal, standing in for what a resolved table would give.
    Case(
        case_id="sequence-tag-columns/no-tag-revision",
        feature="sequence-tag-columns",
        params={"fields": ["condition"]},
    ),
    Case(
        case_id="sequence-tag-columns/one-tag-revision",
        feature="sequence-tag-columns",
        params={"fields": ["condition"]},
        label_revisions=(
            LabelRevisionTerm(
                series="tags",
                origin_uuid="00000000-0000-0000-0000-000000000001",
                key="dataset",
                digest="a1b2c3d4e5f60718",
                revision=1,
                payload_digest="f0e1d2c3b4a59687",
            ),
        ),
    ),
    # --- behavior revisions a run read ---
    #
    # A source with ``revisions`` leaves ``revisions`` and ``categories`` out of
    # ``_params``, and the revision enters through its ``_label_revisions`` term
    # alone. The first two cases differ only in the source's fields and agree, which
    # is what drops them. A scope-free reader's term covers the categories the run
    # reads and a scope-dependent reader's also covers each entry of its scope, so
    # the terms are literals that stand in for what a resolution measures.
    Case(
        case_id="label-statistics/behavior-revision",
        feature="label-statistics",
        params={
            "labels": {
                "kind": "behavior",
                "revisions": [{"key": "7", "revision": 2}],
                "categories": [11, 12],
            }
        },
        label_revisions=(_BEHAVIOR_TERM,),
    ),
    Case(
        case_id="label-statistics/behavior-revision-fields-unset",
        feature="label-statistics",
        params={"labels": {"kind": "behavior"}},
        label_revisions=(_BEHAVIOR_TERM,),
    ),
    Case(
        case_id="label-statistics/no-transitions",
        feature="label-statistics",
        params={"transitions": False},
    ),
    # --- states collected over the scope ---
    #
    # A class column without ``states`` makes the step depend on its scope, so the
    # two cases differ in their entries alone and in their identifier.
    Case(
        case_id="label-statistics/collected-states-one-entry",
        feature="label-statistics",
        params={"labels": {"column": "cluster"}},
        scope=(("train", "s1"),),
    ),
    Case(
        case_id="label-statistics/collected-states-two-entries",
        feature="label-statistics",
        params={"labels": {"column": "cluster"}},
        scope=(("train", "s1"), ("train", "s2")),
    ),
    Case(
        case_id="evaluate-labels/behavior-revision",
        feature="evaluate-labels",
        inputs=[{"feature": "xgboost"}],
        params={
            "labels": {
                "kind": "behavior",
                "remap": {"12": 11},
                "revisions": [{"key": "7"}],
            },
            "perspective": 0,
            "average_over": [0, 1, 2],
        },
        scope=(("test", "s3"),),
        label_revisions=(replace(_BEHAVIOR_TERM, digest="5a4b3c2d1e0f9a8b"),),
    ),
    # --- archived analyses: identifiers that must never move ---
    #
    # The delivery document owes a manual re-run of the guppies analysis once per
    # identity-shifting milestone, to confirm a track-only dataset keeps
    # bit-identical identifiers. These three cases are that check, automated.
    #
    # **Their golden lines were transcribed from disk, not generated.** They are
    # the directory names under ``features/`` in the archived guppies dataset on
    # JD-SSD, together with the ``_params``/``_inputs`` recorded in each run's
    # ``params.json``. Regenerating them would pin whatever the code currently
    # produces, which is exactly the thing under test -- so if one of these moves
    # under ``MOSAIC_UPDATE_GOLDEN=1``, the change that moved it broke an archived
    # analysis and the right response is to fix the change, not the file.
    #
    # Why they are expected to hold: neither per-frame nor summary identity ever
    # contained a sequence name, and the archived ``tracks/index.csv`` predates
    # the ``run_id`` column entirely -- so the tracks term is *absent* rather than
    # empty, and an absent key digests differently from an empty one.
    Case(
        case_id="archive/guppies/trajectory-smooth",
        feature="trajectory-smooth",
        params={
            "speed_threshold": 40.0,
            "interpolate_centroid": True,
            "interpolate_pose": False,
            "expand_frames": 8,
            "savgol_window": None,
            "savgol_polyorder": 1,
        },
    ),
    Case(
        case_id="archive/guppies/id-tag-columns",
        feature="id-tag-columns",
        params={
            "labels": {"kind": "id_tags"},
            "label_kind": "id_tags",
            "fields": ["focal"],
            "field_renames": {"focal": "Focal_fish"},
        },
    ),
    Case(
        case_id="archive/guppies/speed-angvel-from-smooth",
        feature="speed-angvel",
        inputs=[
            {
                "feature": "trajectory-smooth__from__tracks",
                "run_id": "0.1-990067d93d",
            }
        ],
        params={"step_size": 4, "smooth_window": 5},
    ),
    # --- a feature over the views of several cameras ---
    Case(
        case_id="align-views/variants",
        feature="align-views",
        inputs=[],
        params={
            "views": {"a": "trex.0.1-aaaaaaaaaa", "b": "trex.0.1-bbbbbbbbbb"},
            "reference_camera": "a",
        },
        tracks_variants=("trex.0.1-aaaaaaaaaa", "trex.0.1-bbbbbbbbbb"),
    ),
)


def _identifier(case: Case) -> str:
    """Compute the identifier for *case*, with no filesystem involved."""
    feature = build_feature(case.feature, case.inputs, case.params)
    scope = ResolvedScope(
        entries=set(case.scope),
        tracks_variants=case.tracks_variants,
        labels_variants=case.labels_variants,
        labels_content=case.labels_content,
        label_revisions=case.label_revisions,
        compositions={
            (group, sequence): dict(pairs)
            for group, sequence, pairs in case.compositions
        },
    )
    run_id, _ = compute_run_id(
        feature,
        case.frame_start,
        case.frame_end,
        scope,
        overlap_frames=case.overlap_frames,
        join=case.join,
    )
    return run_id


def _regenerate() -> dict[str, str]:
    """Recompute every case and rewrite the golden file."""
    fresh = {case.case_id: _identifier(case) for case in CASES}
    write_golden(GOLDEN, fresh)
    return fresh


def test_case_ids_are_unique() -> None:
    """A duplicated case id would silently drop coverage from the golden file."""
    ids = [case.case_id for case in CASES]
    assert len(ids) == len(set(ids)), "duplicate case ids in CASES"


def test_transitions_names_a_label_statistics_run_only_when_off() -> None:
    """The default written out names the run that leaving it unset names."""
    plain = Case(case_id="plain", feature="label-statistics")
    written = replace(plain, params={"transitions": True})
    off = replace(plain, params={"transitions": False})

    assert _identifier(written) == _identifier(plain)
    assert _identifier(off) != _identifier(plain)


@pytest.mark.parametrize(
    ("params", "moves"),
    [
        pytest.param({"labels": {"column": "cluster"}}, True, id="collected-states"),
        pytest.param(
            {"labels": {"column": "cluster"}, "states": [0, 1]},
            False,
            id="named-states",
        ),
        pytest.param(None, False, id="ground-truth"),
    ],
)
def test_the_scope_names_a_label_statistics_run_only_when_it_collects(
    params: dict[str, object] | None, moves: bool
) -> None:
    one = Case(
        case_id="one",
        feature="label-statistics",
        params=params,
        scope=(("train", "s1"),),
    )
    two = replace(one, scope=(("train", "s1"), ("train", "s2")))

    assert (_identifier(one) != _identifier(two)) is moves


def test_a_source_with_and_without_revisions_has_one_identifier() -> None:
    """``revisions`` and ``categories`` are not hashed: the term carries the revision."""
    by_id = {case.case_id: case for case in CASES}

    with_fields = _identifier(by_id["label-statistics/behavior-revision"])
    without = _identifier(by_id["label-statistics/behavior-revision-fields-unset"])

    assert with_fields == without
    assert with_fields != _identifier(
        replace(by_id["label-statistics/behavior-revision"], label_revisions=())
    )


@pytest.mark.parametrize(
    "case_id",
    [
        "frame-aggregate/column-speed",
        "sequence-aggregate/column-speed",
        "individual-aggregate/column-speed",
    ],
)
def test_an_empty_keep_columns_keeps_each_aggregate_run_id(case_id: str) -> None:
    """Leaving ``keep_columns`` out and listing none are the run the golden line pins.

    A kept column adds an output column, so a list of them is another run.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    case = next(case for case in CASES if case.case_id == case_id)
    assert case.params is not None
    golden = read_string_golden(GOLDEN)[case_id]

    absent = _identifier(case)
    empty = _identifier(replace(case, params={**case.params, "keep_columns": []}))
    kept = _identifier(
        replace(case, params={**case.params, "keep_columns": ["strain"]})
    )

    assert absent == golden
    assert empty == golden
    assert kept != golden


def test_two_dimensions_keep_the_pair_posedistance_pca_run_id() -> None:
    """Leaving ``dimensions`` out and setting it to 2 are the golden run.

    Three dimensions read other columns, so they are another run.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    case = next(
        case for case in CASES if case.case_id == "pair-posedistance-pca/default"
    )
    golden = read_string_golden(GOLDEN)[case.case_id]
    params = case.params or {}

    absent = _identifier(case)
    planar = _identifier(replace(case, params={**params, "dimensions": 2}))
    spatial = _identifier(replace(case, params={**params, "dimensions": 3}))

    assert absent == golden
    assert planar == golden
    assert spatial != golden


@pytest.mark.parametrize("slug", ["pair-wavelet", "individual-wavelet"])
def test_the_pywt_method_keeps_each_wavelet_run_id(slug: str) -> None:
    """Leaving ``method`` and ``omega0`` out and setting them to their defaults is the golden run.

    The Morlet method of Berman et al. is another run.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    case = next(case for case in CASES if case.case_id == f"{slug}/default")
    golden = read_string_golden(GOLDEN)[case.case_id]
    params = case.params or {}

    absent = _identifier(case)
    pywt = _identifier(replace(case, params={**params, "method": "pywt"}))
    unset = _identifier(
        replace(case, params={**params, "method": "pywt", "omega0": None})
    )
    morlet = _identifier(
        replace(case, params={**params, "method": "motionmapper", "omega0": 5.0})
    )

    assert absent == golden
    assert pywt == golden
    assert unset == golden
    assert morlet != golden


def test_individual_wavelet_reading_series_across_a_recording_is_another_run() -> None:
    """The field names the run only when it is ``recording``, whatever the method."""
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    golden = read_string_golden(GOLDEN)
    default = next(c for c in CASES if c.case_id == "individual-wavelet/default")
    morlet = next(
        c for c in CASES if c.case_id == "individual-wavelet/method-motionmapper"
    )

    assert (
        _identifier(replace(default, params={"series": "entry"}))
        == (golden["individual-wavelet/default"])
    )
    assert (
        _identifier(
            replace(morlet, params={**(morlet.params or {}), "series": "entry"})
        )
        == (golden["individual-wavelet/method-motionmapper"])
    )
    recording = golden["individual-wavelet/series-recording"]
    assert recording != golden["individual-wavelet/default"]
    assert (
        recording != golden["individual-wavelet/series-recording-method-motionmapper"]
    )
    assert (
        golden["individual-wavelet/series-recording-method-motionmapper"]
        != (golden["individual-wavelet/method-motionmapper"])
    )


@pytest.mark.parametrize("slug", ["pair-wavelet", "individual-wavelet"])
def test_the_motionmapper_run_id_moves_with_omega0_and_not_with_the_default_wavelet(
    slug: str,
) -> None:
    """``omega0`` is part of the run, and the default ``wavelet`` beside it is not."""
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    case = next(case for case in CASES if case.case_id == f"{slug}/method-motionmapper")
    golden = read_string_golden(GOLDEN)[case.case_id]
    params = case.params or {}

    explicit = _identifier(
        replace(case, params={**params, "wavelet": "cmor1.5-1.0", "kernel": "sampled"})
    )
    other = _identifier(replace(case, params={**params, "omega0": 6.0}))

    assert _identifier(case) == golden
    assert explicit == golden
    assert other != golden


@pytest.mark.parametrize(
    "case_id",
    [
        "sequence-aggregate/column-speed",
        "individual-aggregate/column-speed",
    ],
)
def test_an_unset_categories_keeps_each_aggregate_run_id(case_id: str) -> None:
    """Leaving ``categories`` out and setting it to ``None`` are the golden run.

    A listed category adds output columns, so a list of them is another run.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    case = next(case for case in CASES if case.case_id == case_id)
    assert case.params is not None
    golden = read_string_golden(GOLDEN)[case_id]

    absent = _identifier(case)
    unset = _identifier(replace(case, params={**case.params, "categories": None}))
    listed = _identifier(
        replace(
            case,
            params={**case.params, "aggs": ["share"], "categories": ["a"]},
        )
    )

    assert absent == golden
    assert unset == golden
    assert listed != golden


@pytest.mark.parametrize(
    "case_id",
    [
        "frame-aggregate/column-speed",
        "sequence-aggregate/column-speed",
        "individual-aggregate/column-speed",
    ],
)
def test_the_default_order_column_keeps_each_aggregate_run_id(case_id: str) -> None:
    """Leaving ``order_col`` out and naming ``time`` are the run the golden line pins.

    The option is read only by ``first_pass``, which another run also names in
    ``aggs``. A first pass over another order column is not the run over time.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    case = next(case for case in CASES if case.case_id == case_id)
    assert case.params is not None
    golden = read_string_golden(GOLDEN)[case_id]
    first_pass = {**case.params, "aggs": ["first_pass"], "threshold": 1.0}

    absent = _identifier(case)
    named = _identifier(replace(case, params={**case.params, "order_col": "time"}))
    over_time = _identifier(replace(case, params=first_pass))
    named_time = _identifier(replace(case, params={**first_pass, "order_col": "time"}))
    over_frame = _identifier(replace(case, params={**first_pass, "order_col": "frame"}))

    assert absent == golden
    assert named == golden
    assert over_time != golden
    assert named_time == over_time
    assert over_frame != over_time


@pytest.mark.parametrize(
    "case_id",
    [
        "frame-aggregate/column-speed",
        "sequence-aggregate/column-speed",
        "individual-aggregate/column-speed",
    ],
)
def test_only_a_subgroup_list_beyond_one_column_moves_each_aggregate_run_id(
    case_id: str,
) -> None:
    """An unset ``subgroup_col`` is the golden run, and a one-item list is the string.

    A string and a one-item list name one column, so they are one run. A longer
    list splits the rows by more than one column, and its order is the order of
    the output's keys.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    case = next(case for case in CASES if case.case_id == case_id)
    params = case.params
    assert params is not None
    golden = read_string_golden(GOLDEN)[case_id]

    def with_subgroups(value: object) -> str:
        return _identifier(replace(case, params={**params, "subgroup_col": value}))

    assert _identifier(case) == golden
    assert with_subgroups(None) == golden
    one = with_subgroups(["event"])
    assert one == with_subgroups("event")
    assert one != golden
    two = with_subgroups(["event", "tag"])
    assert two != one
    assert with_subgroups(["tag", "event"]) != two


@pytest.mark.parametrize(
    "case_id",
    [
        "frame-aggregate/column-speed",
        "sequence-aggregate/column-speed",
        "individual-aggregate/column-speed",
    ],
)
def test_unset_subsets_keep_each_aggregate_run_id_and_a_set_mapping_moves_it(
    case_id: str,
) -> None:
    """Leaving ``subsets`` out and setting it to ``None`` are the golden run.

    A mapping adds the ``subset`` key, so it is another run, one per filter, and
    the order of its names does not change the run.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    case = next(case for case in CASES if case.case_id == case_id)
    params = case.params
    assert params is not None
    golden = read_string_golden(GOLDEN)[case_id]
    fast = "speed > 1"
    slow = "speed <= 1"

    def with_subsets(value: dict[str, str] | None) -> str:
        return _identifier(replace(case, params={**params, "subsets": value}))

    assert _identifier(case) == golden
    assert with_subsets(None) == golden
    set_once = with_subsets({"fast": fast, "slow": slow})
    assert set_once != golden
    assert with_subsets({"slow": slow, "fast": fast}) == set_once
    assert with_subsets({"fast": fast}) != set_once
    assert with_subsets({"fast": slow, "slow": fast}) != set_once


@pytest.mark.parametrize(
    "case_id",
    [
        "frame-aggregate/column-speed",
        "sequence-aggregate/column-speed",
        "individual-aggregate/column-speed",
    ],
)
def test_unset_value_bins_keep_each_aggregate_run_id_and_a_set_list_moves_it(
    case_id: str,
) -> None:
    """``value_bins`` and ``dense`` left out, or at their defaults, are the golden run.

    A list is another run, as is each change to a column, its edges, its closing
    rule or its order, and ``dense`` joins a list as another run.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    case = next(case for case in CASES if case.case_id == case_id)
    params = case.params
    assert params is not None
    golden = read_string_golden(GOLDEN)[case_id]
    speed = {"column": "speed", "edges": [0, 1, 2]}
    heading = {"column": "heading", "edges": {"linspace": ["-pi", "pi", 9]}}

    def with_params(**fields: object) -> str:
        return _identifier(replace(case, params={**params, **fields}))

    assert _identifier(case) == golden
    assert with_params(value_bins=None) == golden
    assert with_params(dense=False) == golden
    assert with_params(value_bins=None, dense=False) == golden
    one = with_params(value_bins=[speed])
    assert one != golden
    assert with_params(value_bins=[{**speed, "closed_last": True}]) == one
    assert with_params(value_bins=[{**speed, "closed_last": False}]) != one
    assert with_params(value_bins=[{**speed, "edges": [0, 1, 3]}]) != one
    assert with_params(value_bins=[{**speed, "column": "vx"}]) != one
    assert with_params(value_bins=[speed], dense=True) != one
    two = with_params(value_bins=[speed, heading])
    assert two not in (one, golden)
    assert with_params(value_bins=[heading, speed]) != two


@pytest.mark.parametrize(
    "case_id",
    [
        "frame-aggregate/column-speed",
        "sequence-aggregate/column-speed",
        "individual-aggregate/column-speed",
    ],
)
def test_unset_quantiles_keep_each_aggregate_run_id_and_a_set_list_moves_it(
    case_id: str,
) -> None:
    """``quantiles`` unset and ``quantile_method`` ``linear`` are the golden run.

    The aggregation, a list of quantiles and each method but ``linear`` are other
    runs, and the order of the list is part of the run.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    case = next(case for case in CASES if case.case_id == case_id)
    params = case.params
    assert params is not None
    golden = read_string_golden(GOLDEN)[case_id]

    def with_params(**fields: object) -> str:
        return _identifier(replace(case, params={**params, **fields}))

    def with_quantiles(**fields: object) -> str:
        return with_params(aggs=["mean", "quantile"], **fields)

    assert _identifier(case) == golden
    assert with_params(quantiles=None) == golden
    assert with_params(quantile_method="linear") == golden
    assert with_params(quantiles=None, quantile_method="linear") == golden
    mean = with_params(aggs=["mean"])
    assert mean == golden
    half = with_quantiles(quantiles=[0.5])
    assert half != golden
    assert with_quantiles(quantiles=[0.5], quantile_method="linear") == half
    assert with_quantiles(quantiles=[0.5], quantile_method="hazen") != half
    assert with_quantiles(quantiles=[0.9]) != half
    two = with_quantiles(quantiles=[0.5, 0.9])
    assert two != half
    assert with_quantiles(quantiles=[0.9, 0.5]) != two


def test_the_new_params_of_neighbor_delta_response_move_its_run_id_only_when_set() -> (
    None
):
    """Each new param at its default is the golden run, and each set value is another.

    ``reference_cols``, ``response_cols`` and ``partner_cols`` name the same
    columns here, and the three are still three runs, as are two orders of one
    list. An empty ``neighbor_columns`` is the golden run, and a list of them is
    another.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    case_id = "neighbor-delta-response/default"
    case = next(case for case in CASES if case.case_id == case_id)
    golden = read_string_golden(GOLDEN)[case_id]

    def with_params(**params: object) -> str:
        return _identifier(replace(case, params=params))

    assert _identifier(case) == golden
    no_columns: list[str] = []
    at_defaults: tuple[dict[str, object], ...] = (
        {"x_col": "X"},
        {"y_col": "Y"},
        {"delta_response": True},
        {"reference_cols": None},
        {"response_cols": None},
        {"partner_cols": None},
        {"neighbor_columns": no_columns},
    )
    for at_default in at_defaults:
        assert with_params(**at_default) == golden, at_default

    moved = {
        "x_col": with_params(x_col="x_s"),
        "y_col": with_params(y_col="y_s"),
        "delta_response": with_params(delta_response=False),
        "reference_cols": with_params(reference_cols=["vx", "vy"]),
        "response_cols": with_params(response_cols=["vx", "vy"]),
        "partner_cols": with_params(partner_cols=["vx", "vy"]),
        "reference_cols reversed": with_params(reference_cols=["vy", "vx"]),
        "neighbor_columns": with_params(neighbor_columns=["heading_deg"]),
        "neighbor_columns reversed": with_params(neighbor_columns=["b", "a"]),
        "neighbor_columns in order": with_params(neighbor_columns=["a", "b"]),
    }
    assert golden not in moved.values()
    assert len(set(moved.values())) == len(moved)


def test_an_unset_hull_perimeter_keeps_the_run_id_of_collective_motion_metrics() -> (
    None
):
    """Leaving ``hull_perimeter`` out and setting it false are the golden run.

    Set, it adds an output column, so it is another run, with or without a
    subgroup column.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    golden_ids = read_string_golden(GOLDEN)

    for case_id in (
        "collective-motion-metrics/default",
        "collective-motion-metrics/subgroups-alpha",
    ):
        case = next(case for case in CASES if case.case_id == case_id)
        params = case.params or {}
        golden = golden_ids[case_id]

        def with_params(hull_perimeter: bool, case: Case = case) -> str:
            return _identifier(
                replace(
                    case,
                    params={**(case.params or {}), "hull_perimeter": hull_perimeter},
                )
            )

        assert _identifier(case) == golden, params
        assert with_params(False) == golden, params
        assert with_params(True) != golden, params


@pytest.mark.parametrize(
    "option",
    [
        {"statistic": "mean"},
        {"statistic": "percentile", "percentile": 25.0},
        {"per": "sequence"},
        {"dimensions": 3},
        {"segment_statistic": True},
    ],
    ids=["statistic", "percentile", "per", "dimensions", "segment-statistic"],
)
def test_the_body_length_options_move_its_run_id_only_when_set(
    option: dict[str, object],
) -> None:
    """Leaving each option out and setting it to its default are the golden run.

    Each option at another value changes what is measured, so it is another run.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    case = next(case for case in CASES if case.case_id == "body-length/default")
    golden = read_string_golden(GOLDEN)["body-length/default"]
    defaults: dict[str, object] = {
        "statistic": "median",
        "per": "id",
        "dimensions": 2,
        "segment_statistic": False,
    }

    assert _identifier(case) == golden
    assert _identifier(replace(case, params=defaults)) == golden
    assert _identifier(replace(case, params=option)) != golden


@pytest.mark.parametrize(
    "option",
    [
        {"center_angle": True},
        {"center_angle": True, "angle_center": [320.0, 240.0]},
    ],
    ids=["center-angle", "angle-center"],
)
def test_the_roi_occupancy_angle_options_move_its_run_id_only_when_set(
    option: dict[str, object],
) -> None:
    """Leaving the angle options out or at their defaults is the golden run.

    Set, they add output columns, so each is another run.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    case = next(case for case in CASES if case.case_id == "roi-occupancy/inline-disc")
    assert case.params is not None
    golden = read_string_golden(GOLDEN)["roi-occupancy/inline-disc"]
    defaults: dict[str, object] = {"center_angle": False, "angle_center": None}

    assert _identifier(case) == golden
    assert _identifier(replace(case, params={**case.params, **defaults})) == golden
    assert _identifier(replace(case, params={**case.params, **option})) != golden


def test_the_movement_smooth_edges_move_its_run_id_only_when_zero_padded() -> None:
    """Leaving ``rolling_edges`` out and setting it to its default are the golden run.

    Zero padded, the edges of a series are another computation, so it is another run.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    case = next(case for case in CASES if case.case_id == "movement-smooth/default")
    golden = read_string_golden(GOLDEN)["movement-smooth/default"]
    rolling_mean: dict[str, object] = {"method": "rolling", "statistic": "mean"}

    assert _identifier(case) == golden
    assert _identifier(replace(case, params={"rolling_edges": "min_periods"})) == golden
    assert _identifier(replace(case, params=rolling_mean)) != golden
    padded = _identifier(
        replace(case, params={**rolling_mean, "rolling_edges": "zero_padded"})
    )
    assert padded != golden
    assert padded != _identifier(replace(case, params=rolling_mean))


def test_zero_overlap_digests_exactly_as_no_overlap() -> None:
    """Asking for no context must reproduce the identifier that predates the term.

    The omit-when-absent rule, asserted against the data file rather than
    described in a docstring. If ``_overlap_frames`` were written into the
    payload as ``0``, every feature run in every existing dataset would be
    re-addressed and recomputed, for a parameter none of them used.
    """
    golden = read_string_golden(GOLDEN)
    assert golden.get("speed-angvel/overlap-0") == golden.get("speed-angvel/default")


def test_a_wider_context_is_a_different_run() -> None:
    """Two context widths are two computations and must not share a directory.

    They write the same rows under the same keys, with different numbers near
    every sequence boundary -- so a shared identifier means the second run is
    served the first's parquet and nothing anywhere says so.
    """
    golden = read_string_golden(GOLDEN)
    zero = golden.get("speed-angvel/overlap-0")
    thirty = golden.get("speed-angvel/overlap-30")
    sixty = golden.get("speed-angvel/overlap-60")
    assert None not in (zero, thirty, sixty)
    assert len({zero, thirty, sixty}) == 3


def test_a_declared_merge_is_a_different_run_from_the_undeclared_one() -> None:
    """The declaration changes the rows a step writes, so it names the run.

    Each of the four pairs of ``missing`` and ``extra`` writes other rows from the
    undeclared merge and from the other three, and no two share an identifier.
    """
    golden = read_string_golden(GOLDEN)
    identifiers = [
        golden.get("individual-aggregate/two-inputs"),
        *(
            golden.get(f"individual-aggregate/join-{pair}")
            for pair in ("keep-refuse", "keep-drop", "refuse-refuse", "refuse-drop")
        ),
    ]
    assert None not in identifiers
    assert len(set(identifiers)) == 5


def test_a_pca_applying_a_model_has_one_run_for_every_scope() -> None:
    """The fit it applies is the identity, and the entries it covers are not."""
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    golden = read_string_golden(GOLDEN)
    one = golden.get("pair-posedistance-pca/model-scope-a")
    both = golden.get("pair-posedistance-pca/model-scope-ab")
    assert one is not None
    assert one == both
    assert one != golden.get("pair-posedistance-pca/scope-a")


def test_arhmm_reading_series_across_a_recording_is_another_run() -> None:
    """The field names the run, and a model it applies still ignores the scope."""
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    golden = read_string_golden(GOLDEN)
    prefix = "arhmm/from-pair-wavelet"
    recording = f"{prefix}/series-recording"

    assert golden[f"{recording}-scope-a"] != golden[f"{prefix}/scope-a"]
    assert golden[f"{recording}-scope-a"] != golden[f"{recording}-scope-ab"]
    assert golden[f"{recording}-model-scope-a"] == golden[f"{recording}-model-scope-ab"]
    assert golden[f"{recording}-model-scope-a"] != golden[f"{prefix}/model-scope-a"]


@pytest.mark.parametrize("slug", sorted(_APPLY_MODELS))
def test_a_fitter_applying_a_model_has_one_run_for_every_scope(slug: str) -> None:
    """The model it applies is the identity, and the entries it covers are not."""
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    golden = read_string_golden(GOLDEN)
    prefix, _ = _APPLY_MODELS[slug]
    one = golden.get(f"{prefix}/model-scope-a")
    both = golden.get(f"{prefix}/model-scope-ab")
    assert one is not None
    assert one == both
    assert one != golden.get(f"{prefix}/scope-a")


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.case_id)
def test_identifier_matches_golden(case: Case) -> None:
    """The literal identifier for *case* is unchanged since the file was written."""
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating, see test_regenerate_golden")

    golden = read_string_golden(GOLDEN)
    if case.case_id not in golden:
        pytest.fail(
            f"No golden identifier for '{case.case_id}'. If this case is new, run "
            f"`{regenerate_command(__name__)}` and review the diff."
        )
    assert _identifier(case) == golden[case.case_id], (
        f"Identifier for '{case.case_id}' changed. If this shift is intended, run "
        f"`{regenerate_command(__name__)}` and explain every "
        f"moved line in the commit message."
    )


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.case_id)
def test_identifier_is_the_golden_one_in_attempt_mode(
    case: Case, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every variable of attempt mode set, the identifier is the one without them."""
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    shared = _identifier(case)

    set_attempt_mode_variables(monkeypatch)

    assert _identifier(case) == shared == read_string_golden(GOLDEN)[case.case_id]


@pytest.mark.parametrize("load", [False, True])
def test_a_definition_scope_moves_no_builtin_run_id(load: bool, tmp_path: Path) -> None:
    """Every case keeps its golden identifier inside the scope of a dataset with a definition.

    The scope adds definitions to what a slug may name and changes nothing a
    built-in's identity reads, whether or not it may load code.
    """
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    golden = read_string_golden(GOLDEN)
    ds = defined_dataset(tmp_path, {MINIMAL_NAME: MINIMAL_SOURCE})

    with definition_scope(ds, load=load):
        moved = {
            case.case_id: identifier
            for case in CASES
            if (identifier := _identifier(case)) != golden[case.case_id]
        }

    assert not moved, f"a definition scope moved built-in run ids: {sorted(moved)}"


def test_regenerate_golden() -> None:
    """Rewrite the golden file. Runs only under the update environment variable."""
    if not updating_golden():
        pytest.skip(f"set {UPDATE_GOLDEN_ENV}=1 to regenerate")
    fresh = _regenerate()
    assert len(fresh) == len(CASES)


def test_golden_file_has_no_stale_entries() -> None:
    """A golden entry with no matching case is dead weight that hides removals."""
    if updating_golden():
        pytest.skip(f"{UPDATE_GOLDEN_ENV}=1: regenerating")
    stale = set(read_string_golden(GOLDEN)) - {case.case_id for case in CASES}
    assert not stale, f"golden file has entries with no case: {sorted(stale)}"


def test_every_constructible_feature_is_covered() -> None:
    """A feature that constructs from defaults has at least one golden case.

    This is what stops a newly registered feature from shipping with no identity
    coverage. If it fires, add the slug to ``_TRACKS_DEFAULT_FEATURES`` (or a
    bespoke ``Case`` if it needs explicit inputs) and regenerate.
    """
    from mosaic.cli._features import available_slugs

    covered = {case.feature for case in CASES}
    missing: list[str] = []
    for slug in available_slugs():
        if slug in covered:
            continue
        try:
            # typer.Exit subclasses RuntimeError, so this catches "needs explicit
            # inputs or params" alongside any construction error.
            _ = build_feature(slug, None, None)
        except Exception:  # noqa: BLE001 - probing constructibility, not running it
            continue  # cover it with a bespoke Case instead
        missing.append(slug)
    assert not missing, (
        f"features construct from defaults but have no golden case: {missing}. "
        f"Add them to _TRACKS_DEFAULT_FEATURES and regenerate."
    )
