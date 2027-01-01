"""
Feature library for behavior datasets.

This module provides a collection of features for behavioral analysis.
Features are automatically registered on import via the @register_feature decorator.

All features are automatically loaded when the feature_library is imported,
making them available in the global FEATURES registry. Features of installed
packages join it through :func:`~.registry.ensure_features_registered`.

Usage
-----
>>> from mosaic.behavior.feature_library import Inputs, Result
>>> from mosaic.behavior.feature_library.speed_angvel import SpeedAngvel
>>> from mosaic.behavior.feature_library.trajectory_smooth import TrajectorySmooth
>>>
>>> # Track-only feature (default inputs)
>>> feat = SpeedAngvel()
>>> dataset.run_feature(feat)
>>>
>>> # Feature consuming another feature's output: the Result a run returned,
>>> # or its storage name, such as "trajectory-smooth__from__tracks"
>>> smoothed = dataset.run_feature(TrajectorySmooth())
>>> feat = SpeedAngvel(inputs=Inputs((smoothed,)))
>>> dataset.run_feature(feat)
>>>
>>> # List all registered features
>>> from mosaic.behavior.feature_library.registry import FEATURES
>>> print(list(FEATURES.keys()))
"""

# Import all submodules to trigger @register_feature auto-registration
from mosaic.core.pipeline.types import (
    COLUMNS,
    ArtifactSpec,
    Feature,
    GlobalModelParams,
    GroundTruthLabelsSource,
    Inputs,
    InputsLike,
    Result,
    ResultColumn,
    TrackInput,
    TrackInputs,
)

from . import (
    align_views,
    arhmm,
    approach_avoidance,
    attention_target,
    body_length,
    body_scale,
    calibrate_probabilities,
    collective_math,
    collective_motion_metrics,
    derive_columns,
    dinov2_temporal_identity_model,
    event_response,
    extract_labeled_templates,
    extract_templates,
    ffgroups,
    ffgroups_metrics,
    frame_aggregate,
    global_kmeans,
    global_scaler,
    global_tsne,
    global_ward,
    heading,
    hidra_feature,
    helpers,
    id_tag_columns,
    identity_embedding_model,
    identity_model,
    individual_aggregate,
    individual_wavelet,
    kpms,
    local_order_metrics,
    multi_head_classifier,
    nearestneighbor,
    neighbor_delta_response,
    neighbor_map,
    nn_delta_bins,
    nn_delta_response,
    orientation_relative,
    pair_egocentric,
    pair_facing,
    pair_interaction_filter,
    pair_keypoints,
    pair_position,
    pair_series_correlation,
    pair_wavelet,
    pair_world,
    pairposedistancepca,
    pose_egocentric,
    probability_ensemble,
    roi_occupancy,
    scale_to_bl,
    scale_to_cm,
    sequence_aggregate,
    sequence_classifier,
    sequence_heads,
    sequence_tag_columns,
    sequence_training,
    smooth_probabilities,
    social_motion_summary,
    speed_angvel,
    temporal_stacking,
    track_coverage,
    track_subsample,
    trajectory_smooth,
    tune_threshold,
    vame_feature,
    visual_network,
    xgboost_feature,
)
from .align_views import AlignViews
from .arhmm import ArHmmFeature
from .approach_avoidance import ApproachAvoidance
from .attention_target import AttentionTarget
from .body_length import BodyLength
from .body_scale import BodyScaleFeature
from .calibrate_probabilities import CalibrateProbabilitiesFeature
from .heading import HeadingFeature
from .collective_math import STATE_HIGH, STATE_LOW, classify_state
from .collective_motion_metrics import CollectiveMotionMetrics
from .derive_columns import DeriveColumns
from .dinov2_temporal_identity_model import GlobalIdentityDinoV2Temporal
from .evaluate_labels import EvaluateLabels
from .event_response import EventResponse
from .extract_labeled_templates import ExtractLabeledTemplates
from .extract_templates import ExtractTemplates
from .ffgroups import FFGroups
from .ffgroups_metrics import FFGroupsMetrics
from .fit_label_map import FitLabelMap, LabelMapRef
from .frame_aggregate import FrameAggregate
from .global_kmeans import GlobalKMeansClustering
from .global_scaler import GlobalScaler
from .global_tsne import GlobalTSNE
from .global_ward import GlobalWardClustering
from .id_tag_columns import IdTagColumns
from .identity_embedding_model import GlobalIdentityEmbedding
from .identity_model import GlobalIdentityModel
from .individual_aggregate import IndividualAggregate
from .individual_wavelet import IndividualWavelet
from .keypoint_kinematics import KeypointKinematics
from .kpms import KpmsFeature
from .label_predictions import LabelPredictions
from .label_statistics import LabelStatistics
from .local_order_metrics import LocalOrderMetrics
from .multi_head_classifier import MultiHeadClassifier
from .nearestneighbor import NearestNeighbor
from .neighbor_delta_response import NeighborDeltaResponse
from .neighbor_map import NeighborMap
from .nn_delta_bins import NearestNeighborDeltaBins
from .nn_delta_response import NearestNeighborDelta
from .orientation_relative import OrientationRelativeFeature
from .pair_egocentric import PairEgocentricFeatures
from .pair_facing import PairFacing
from .pair_interaction_filter import PairInteractionFilter
from .pair_keypoints import PairKeypoints
from .pair_position import PairPositionFeatures
from .pair_series_correlation import PairSeriesCorrelation
from .pair_wavelet import PairWavelet
from .pairposedistancepca import PairPoseDistancePCA
from .probability_ensemble import ProbabilityEnsembleFeature
from .roi_occupancy import RoiOccupancy
from .scale_to_bl import ScaleToBodyLength
from .scale_to_cm import ScaleToCm
from .registry import FEATURES, register_feature
from .sequence_aggregate import SequenceAggregate
from .sequence_classifier import SequenceClassifier
from .sequence_tag_columns import SequenceTagColumns
from .smooth_probabilities import SmoothProbabilitiesFeature
from .social_motion_summary import SocialMotionSummary
from .speed_angvel import SpeedAngvel
from .temporal_stacking import TemporalStackingFeature
from .track_coverage import TrackCoverage
from .track_subsample import TrackSubsample
from .trajectory_smooth import TrajectorySmooth
from .tune_threshold import TuneThresholdFeature
from .vame_feature import VameFeature
from .visual_network import VisualNetwork
from .xgboost_feature import XgboostFeature

# Imported unconditionally, like every module above. None of the three imports
# its optional dependency at module scope -- each defers it into `__init__` or
# `apply` and raises there naming the extra -- so the `try/except ImportError`
# that used to wrap these caught nothing it was written for. What it could still
# catch was a genuine error inside one of them, which it would swallow: the
# feature would vanish from FEATURES and the first symptom would be a KeyError
# on an unknown feature name, far from the cause.
from .movement import MovementFilterInterpolate, MovementSmooth
from . import lightning_action_feature
from .lightning_action_feature import LightningActionFeature
from . import feral_feature
from .feral_feature import FeralFeature, FeralTrainingConfig, feral_setup_check

# Note: Templates are not imported (they're just examples)
# from . import feature_template__per_sequence
# from . import feature_template__global


__all__ = [
    "AlignViews",
    "align_views",
    # Registry
    "Feature",
    "FEATURES",
    "register_feature",
    # Types and params
    "ArtifactSpec",
    "COLUMNS",
    "GroundTruthLabelsSource",
    "Inputs",
    "InputsLike",
    "TrackInputs",
    "Result",
    "ResultColumn",
    "TrackInput",
    # Helpers
    "helpers",
    "collective_math",
    "STATE_HIGH",
    "STATE_LOW",
    "classify_state",
    # Feature classes
    "ArHmmFeature",
    "ApproachAvoidance",
    "AttentionTarget",
    "BodyLength",
    "BodyScaleFeature",
    "CalibrateProbabilitiesFeature",
    "HeadingFeature",
    "CollectiveMotionMetrics",
    "DeriveColumns",
    "EvaluateLabels",
    "EventResponse",
    "ExtractLabeledTemplates",
    "ExtractTemplates",
    "FFGroups",
    "FFGroupsMetrics",
    "FitLabelMap",
    "FrameAggregate",
    "GlobalIdentityDinoV2Temporal",
    "GlobalIdentityEmbedding",
    "GlobalIdentityModel",
    "GlobalKMeansClustering",
    "GlobalModelParams",
    "GlobalScaler",
    "GlobalTSNE",
    "GlobalWardClustering",
    "IdTagColumns",
    "IndividualAggregate",
    "IndividualWavelet",
    "KeypointKinematics",
    "KpmsFeature",
    "LabelMapRef",
    "LabelPredictions",
    "LabelStatistics",
    "LocalOrderMetrics",
    "NearestNeighbor",
    "NearestNeighborDelta",
    "NearestNeighborDeltaBins",
    "NeighborDeltaResponse",
    "NeighborMap",
    "OrientationRelativeFeature",
    "PairEgocentricFeatures",
    "PairFacing",
    "PairInteractionFilter",
    "PairKeypoints",
    "PairPositionFeatures",
    "PairPoseDistancePCA",
    "PairSeriesCorrelation",
    "MultiHeadClassifier",
    "ProbabilityEnsembleFeature",
    "RoiOccupancy",
    "PairWavelet",
    "ScaleToBodyLength",
    "ScaleToCm",
    "SequenceAggregate",
    "SequenceClassifier",
    "SequenceTagColumns",
    "SmoothProbabilitiesFeature",
    "SocialMotionSummary",
    "SpeedAngvel",
    "TemporalStackingFeature",
    "TrackCoverage",
    "TrackSubsample",
    "TrajectorySmooth",
    "TuneThresholdFeature",
    "VameFeature",
    "VisualNetwork",
    "XgboostFeature",
    # Optional, present only when their extra is installed. Named here anyway,
    # matching how the feral and lightning-action entries below are already
    # declared: the list is what this package exports when it can, not what a
    # particular environment happens to hold.
    "MovementFilterInterpolate",
    "MovementSmooth",
    "FeralFeature",
    "FeralTrainingConfig",
    "feral_setup_check",
    "feral_feature",
    "LightningActionFeature",
    "lightning_action_feature",
    # Submodules
    "arhmm",
    "approach_avoidance",
    "attention_target",
    "body_length",
    "body_scale",
    "calibrate_probabilities",
    "collective_motion_metrics",
    "derive_columns",
    "dinov2_temporal_identity_model",
    "event_response",
    "extract_labeled_templates",
    "extract_templates",
    "ffgroups",
    "ffgroups_metrics",
    "frame_aggregate",
    "global_kmeans",
    "global_scaler",
    "global_tsne",
    "global_ward",
    "heading",
    "hidra_feature",
    "id_tag_columns",
    "identity_embedding_model",
    "identity_model",
    "individual_aggregate",
    "individual_wavelet",
    "kpms",
    "local_order_metrics",
    "multi_head_classifier",
    "nearestneighbor",
    "neighbor_delta_response",
    "neighbor_map",
    "nn_delta_bins",
    "nn_delta_response",
    "orientation_relative",
    "pair_egocentric",
    "pair_facing",
    "pair_interaction_filter",
    "pair_keypoints",
    "pair_position",
    "pair_series_correlation",
    "pair_wavelet",
    "pair_world",
    "pairposedistancepca",
    "pose_egocentric",
    "probability_ensemble",
    "roi_occupancy",
    "scale_to_bl",
    "scale_to_cm",
    "sequence_aggregate",
    "sequence_classifier",
    "sequence_heads",
    "sequence_tag_columns",
    "sequence_training",
    "smooth_probabilities",
    "social_motion_summary",
    "speed_angvel",
    "temporal_stacking",
    "track_coverage",
    "track_subsample",
    "trajectory_smooth",
    "tune_threshold",
    "vame_feature",
    "visual_network",
    "xgboost_feature",
]
