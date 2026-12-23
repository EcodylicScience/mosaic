"""The annotated video, as a step a graph can end on.

Rendering was the one thing in mosaic with no identity. ``overlay.py`` carries no
``@register_feature`` and there is no render verb, so every real workflow ended
one step short of the artifact a biologist actually looks at -- the pipeline
produced a table, and somebody opened a notebook to turn it into a video. A graph
could not express "and then draw it", which meant the deliverable was outside
whatever ran the analysis and outside whatever recorded it.

**A ``media`` feature, exactly as ``egocentric-crop`` already is.** It writes an
artifact other things read rather than a table other features read, and that is
what the category means; there is deliberately no visualization category, because
a second, non-artifact status mechanism bolted to the side of the first is what
this exists to avoid. Having an identity is the whole point: the video is
addressed by ``run_id`` like everything else, so re-rendering the same overlay
over the same tracks is a cache hit and a changed palette is a new artifact.

It draws whatever it is given. Where a table carries no keypoints -- which is
every centroid-only tracker, T-Rex among them -- the drawing falls back to the
body centre, which is what the renderer underneath already does.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

import pandas as pd
from pydantic import Field, model_validator

from mosaic.core.pipeline._utils import FeatureMeta
from mosaic.core.pipeline.behavior_reads import BEHAVIOR_ROOT
from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.entry_cameras import camera_of_coordinates
from mosaic.core.pipeline.column_contract import Column, Provides, Requirement
from mosaic.core.pipeline.types import (
    COLUMNS,
    GroundTruthLabelsSource,
    Inputs,
    Result,
    TrackInput,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.params import Declared, Params
from mosaic.core.revision_labels import LabelInput

from ..feature_library.helpers import entry_identity
from ..feature_library.registry import register_feature
from .data_loading import drawn_label_values, load_ground_truth_labels
from .helpers import label_renamer, matching_feature, named_files_exist
from .playback import build_overlay, render_overlay_video

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry
    from mosaic.core.pipeline.types.feature import DependencyLookup

__all__ = ["Overlay"]

_LABELS_DESCRIPTION = (
    "The labels to draw as ground truth: a kind of converted labels, or revisions "
    "of a scoring. One class is drawn per frame as written, so behavior, remap and "
    "mask are not set. "
    "Unset, no ground truth is drawn, and an entry without labels is drawn "
    "without them."
)

_COLOR_BY_DESCRIPTION = (
    "Name of an input feature to color the drawing by, matched without "
    "regard to case, not the name of a column. An individual without a value "
    "of that input in a frame is drawn in gray, or skipped under "
    "hide_unlabeled. The reserved value gt colors by the ground-truth label."
)

_LABEL_MAPS_DESCRIPTION = (
    "Names to render per feature, keyed by the label value written as text. "
    "They apply to individual and pair labels alike."
)

_HIDE_UNLABELED_DESCRIPTION = (
    "Skip drawing individuals that lack a label after filtering and mapping. "
    "A label from any drawn input counts."
)

_START_DESCRIPTION = (
    "The first frame to draw, on the tracks frame axis. A sequence of a "
    "continuous group starts at its first frame on that axis, and an earlier "
    "start draws from there."
)

_END_DESCRIPTION = (
    "The last frame to draw, inclusive, on the tracks frame axis. Unset, "
    "drawing continues to the end of the video."
)

_DOWNSCALE_DESCRIPTION = (
    "The factor that multiplies the frame's width and height: 0.5 halves them, "
    "2 doubles them, and 1.0 keeps the frame's size."
)

_SHOW_INDIVIDUAL_BBOXES_DESCRIPTION = (
    "Draw a bounding box for each individual. Pose points and labels are "
    "drawn regardless."
)

_PAIR_BOX_FEATURE_DESCRIPTION = (
    "Name of the pair-label feature that determines when to draw a union "
    "box around both individuals of a pair."
)

_PAIR_BOX_BEHAVIORS_DESCRIPTION = (
    "Behavior values that trigger drawing a pair-level box, as label_maps renames them."
)

_HIDE_INDIVIDUAL_BBOXES_FOR_PAIR_DESCRIPTION = (
    "Skip drawing an individual's own bounding box when it is already "
    "inside a drawn pair box."
)

_DRAW_OPTIONS_DESCRIPTION = (
    "Per-frame drawing options. Recognized keys are show_labels, "
    "point_radius, bbox_thickness and font_scale."
)

_CAMERA_DESCRIPTION = (
    "Which camera of a synchronized recording to draw. Unset, the camera that "
    "the drawn coordinates were tracked on. A camera that differs from that one "
    "is refused, and so is a sequence of several cameras whose tracks record "
    "none."
)


@register_feature
class Overlay:
    """Render one annotated video per sequence, from tracks and drawn labels.

    Reads the tracks table and, for every feature wired into its inputs, that
    feature's per-frame labels -- so a classifier's predictions are drawn by
    naming the classifier as an input rather than by a second configuration
    language. The video lands in the run root as ``<group>__<sequence>.mp4``,
    beside a one-row table recording what was drawn.

    Examples:
        Draw the tracks alone::

            >>> from mosaic.core.scope import Scope
            >>> dataset.run_feature(Overlay(), scope=Scope(sequences=["hex_3"]))

        Draw a classifier's predictions over them::

            >>> Overlay(
            ...     Overlay.Inputs(("tracks", Result(feature="behavior-xgb__from__tracks"))),
            ... )

        Draw a union box around each pair that a pair-level result labels with
        a behavior. The pair-level input comes first, so the tracks are
        widened onto its rows::

            >>> Overlay(
            ...     Overlay.Inputs((Result(feature="pair-labels__from__tracks"), "tracks")),
            ...     params={
            ...         "pair_box_feature": "pair-labels__from__tracks",
            ...         "pair_box_behaviors": ["attack"],
            ...     },
            ... )
    """

    category = "media"
    costly_fit = True  # a superseded-run cleanup keeps its runs
    name = "overlay"
    version = "0.2"
    parallelizable = False  # Video I/O is sequential.
    scope_dependent = False
    relates: RelatesLevel = "none"
    accepts_overlap = False  # It opens the entry's own video.
    consumed_roots: tuple[str, ...] = ("media_raw", BEHAVIOR_ROOT)
    # A dataset without ground truth draws its tracks, as it always has.
    optional_labels: ClassVar[frozenset[str]] = frozenset({"labels"})
    emits: EmitsLevel = "as-input"
    follows_ids: bool = False
    # The drawing reads the tracks and each input feature's labels from the
    # dataset. The merged input names the entry and nothing else, so an input
    # that holds pair rows is admitted with the individual inputs widened onto
    # it, which is what ``as-input`` declares. A dataset without groups names its
    # entries with an empty group, which is read for an input without one.
    requires: ClassVar[tuple[Requirement, ...]] = (Column(COLUMNS.seq_col),)
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column(COLUMNS.group_col),
            Column(COLUMNS.seq_col),
            Column("video"),
            Column("n_ids"),
            Column("n_frames"),
        )
    )

    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(Params):
        """What to draw, and how.

        Every field changes the pixels, so every field is in the identity -- a
        re-render under a different palette is a different artifact rather than a
        silent overwrite of the first.
        """

        labels: Annotated[
            GroundTruthLabelsSource | None,
            Declared(_LABELS_DESCRIPTION, descriptive_name="Labels to use"),
        ] = Field(default_factory=GroundTruthLabelsSource)
        color_by: Annotated[
            str | None,
            Declared(_COLOR_BY_DESCRIPTION, descriptive_name="Feature to color by"),
        ] = None
        label_maps: Annotated[
            dict[str, dict[str, str]],
            Declared(
                _LABEL_MAPS_DESCRIPTION, descriptive_name="Display names of labels"
            ),
        ] = Field(default_factory=dict)
        hide_unlabeled: Annotated[
            bool,
            Declared(
                _HIDE_UNLABELED_DESCRIPTION,
                descriptive_name="Hide unlabeled individuals",
            ),
        ] = False
        start: Annotated[
            int, Declared(_START_DESCRIPTION, descriptive_name="Start frame")
        ] = 0
        end: Annotated[
            int | None, Declared(_END_DESCRIPTION, descriptive_name="End frame")
        ] = None
        downscale: Annotated[
            float,
            Declared(_DOWNSCALE_DESCRIPTION, descriptive_name="Frame resize factor"),
        ] = 1.0
        show_individual_bboxes: Annotated[
            bool,
            Declared(
                _SHOW_INDIVIDUAL_BBOXES_DESCRIPTION,
                descriptive_name="Draw individual bounding boxes",
            ),
        ] = True
        pair_box_feature: Annotated[
            str | None,
            Declared(
                _PAIR_BOX_FEATURE_DESCRIPTION, descriptive_name="Feature for pair boxes"
            ),
        ] = None
        pair_box_behaviors: Annotated[
            list[str],
            Declared(
                _PAIR_BOX_BEHAVIORS_DESCRIPTION,
                descriptive_name="Behaviors that draw pair boxes",
            ),
        ] = Field(default_factory=list)
        hide_individual_bboxes_for_pair: Annotated[
            bool,
            Declared(
                _HIDE_INDIVIDUAL_BBOXES_FOR_PAIR_DESCRIPTION,
                descriptive_name="Hide boxes inside pair boxes",
            ),
        ] = False
        draw_options: Annotated[
            dict[str, Any],
            Declared(_DRAW_OPTIONS_DESCRIPTION, descriptive_name="Drawing options"),
        ] = Field(default_factory=dict)
        camera: Annotated[
            str | None, Declared(_CAMERA_DESCRIPTION, descriptive_name="Camera name")
        ] = None

        @model_validator(mode="after")
        def _labels_as_written(self) -> Overlay.Params:
            """Refuse the controls that change what a class means or hold several.

            The overlay draws one class per frame as the labels write it, so a
            ``behavior`` selection, a ``remap`` or a ``mask`` would enter the run
            identity and draw nothing different.
            """
            if self.labels is None:
                return self
            for control in ("behavior", "remap", "mask"):
                if getattr(self.labels, control) is not None:
                    msg = (
                        f"labels.{control} is set, and the overlay draws one class "
                        f"per frame as the labels write it. Unset {control}"
                    )
                    raise ValueError(msg)
            return self

    def __init__(
        self,
        inputs: Overlay.Inputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs: Overlay.Inputs = (
            Overlay.Inputs(("tracks",)) if inputs is None else inputs
        )
        self.params: Overlay.Params = self.Params.from_overrides(params)
        self._ds: Dataset | None = None
        self._run_root: Path | None = None
        self._tracks_run_id: str | None = None
        self._label_values: list[Any] | None = None
        self._ground_truth_values: list[Any] | None = None
        self._run_entries: frozenset[tuple[str, str]] = frozenset()
        self._tracks_cameras: Mapping[Entry, str] = {}
        self._mixed_cameras: Mapping[Entry, tuple[str, ...]] = {}
        self._labels_lookup: DependencyLookup = {}

        self.storage_feature_name: str = self.name
        self.storage_use_input_suffix: bool = True
        self.skip_existing_outputs: bool = False

    # ----------------------- Dataset hooks -----------------------

    def bind_dataset(self, ds: Dataset) -> None:
        """Receive the dataset before anything is drawn."""
        self._ds = ds

    def set_scope(self, scope: object) -> None:
        """Take the tracks variant the run resolved, so the drawing reads it.

        A dataset holding two recipes for one entry has no defensible default
        between them, and the renderer refuses rather than guessing -- so the
        variant this run was built from has to reach it, or an ordinary
        two-tracker dataset could not be drawn at all.
        """
        variants: tuple[str, ...] = tuple(getattr(scope, "tracks_variants", ()))
        self._tracks_run_id = variants[0] if len(variants) == 1 else None
        self._run_entries = frozenset(getattr(scope, "entries", ()))
        self._label_values = None
        self._ground_truth_values = None

    def set_tracks_cameras(self, by_entry: Mapping[Entry, str]) -> None:
        """Receive the camera of the tracks behind each entry."""
        self._tracks_cameras = by_entry

    def set_mixed_cameras(self, by_entry: Mapping[Entry, tuple[str, ...]]) -> None:
        """Receive the cameras of each entry whose inputs come from several."""
        self._mixed_cameras = by_entry

    # ----------------------- Feature protocol ---------------------

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._run_root = run_root
        self._labels_lookup = dependency_lookups.get("labels", {})
        return True

    def save_state(self, run_root: Path) -> None:
        pass

    def check_output(self, meta: FeatureMeta, run_root: Path) -> bool:
        """Whether the entry's video, named in its ``video`` column, still exists.

        The video sits beside the entry's parquet in *run_root*. It reads
        nothing that ``load_state`` or ``bind_dataset`` sets, because the
        pipeline calls it on an instance that has loaded nothing.
        """
        return named_files_exist(meta.out_path, run_root, {"video": "file"})

    def fit(self, inputs: object) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """Render this entry's video, and record what was drawn."""
        if df.empty:
            return pd.DataFrame()
        if self._ds is None or self._run_root is None:
            raise RuntimeError(
                "[overlay] no dataset bound; run this through run_feature, which "
                "is what resolves the media and the run root."
            )

        group, sequence = entry_identity(df)
        params = self.params
        out_path = self._run_root / f"{make_entry_key(group, sequence)}.mp4"

        camera = camera_of_coordinates(
            self._ds,
            group,
            sequence,
            coordinates=self._tracks_cameras.get((group, sequence), ""),
            asked=params.camera,
            reader=self.name,
            mixed=self._mixed_cameras.get((group, sequence), ()),
        )
        feature_runs = self._feature_runs()
        ground_truth = self.ground_truth(group, sequence)
        overlay, tracks, _ = build_overlay(
            self._ds,
            group,
            sequence,
            feature_runs,
            ground_truth=ground_truth,
            color_by=params.color_by,
            label_maps=dict(params.label_maps) or None,
            hide_unlabeled=params.hide_unlabeled,
            tracks_run_id=self._tracks_run_id,
            label_values=self._colored_label_values(feature_runs),
            ground_truth_values=self.ground_truth_label_ids(),
        )
        # The camera is decided above, from every input of the run. play_video
        # would decide it again from one tracks row.
        written = render_overlay_video(
            self._ds.resolve_media(group, sequence, camera=camera),
            overlay,
            window_name=f"{group}:{sequence}",
            start=params.start,
            end=params.end,
            downscale=params.downscale,
            draw_options=dict(params.draw_options) or None,
            show_individual_bboxes=params.show_individual_bboxes,
            pair_box_feature=params.pair_box_feature,
            pair_box_behaviors=list(params.pair_box_behaviors) or None,
            hide_individual_bboxes_for_pair=params.hide_individual_bboxes_for_pair,
            output_path=out_path,
            # A rendered artifact is written, never shown: this runs under a
            # queue as readily as under a notebook, and a window opened on a
            # worker is a job that never returns.
            show_window=False,
        )
        if written is None:
            raise RuntimeError(
                f"[overlay] no video was written for {group}/{sequence}; the "
                f"encoder could not be opened for {out_path}"
            )
        return pd.DataFrame(
            [
                {
                    COLUMNS.group_col: group,
                    COLUMNS.seq_col: sequence,
                    "video": written.name,
                    "n_ids": int(tracks[COLUMNS.id_col].nunique()),
                    "n_frames": int(tracks[COLUMNS.frame_col].nunique()),
                }
            ]
        )

    # ----------------------- Internal ----------------------------

    def ground_truth(self, group: str, sequence: str) -> LabelInput | None:
        """The entry's ground-truth file or revision, or ``None`` with a warning.

        A dataset or an entry without ground truth is drawn without it.
        """
        if self.params.labels is None:
            return None
        found = self._labels_lookup.get((group, sequence))
        if found is None:
            revisions = self.params.labels.revisions
            if revisions is None:
                held = f"of kind {self.params.labels.kind!r}"
            else:
                keys = ", ".join(repr(ref.key) for ref in revisions)
                held = f"from scoring revisions {keys}"
            print(
                f"[overlay] warning: no ground-truth labels {held} for "
                f"group={group!r} sequence={sequence!r}; drawing without them."
            )
        return found

    def ground_truth_label_ids(self) -> list[Any] | None:
        """The label ids of the ground truth of every entry of the run.

        An id takes its color from its rank among them, so it has one color in
        every video of the run. Read once per run, and only when the ground truth
        colors something. ``None`` when it does not.

        An entry whose labels the reader refuses, such as a ``segments_v1`` or
        ``multi_label_v1`` file, is left out with a warning, so the other entries
        still render. That entry fails in its own render, which reads its labels
        again.
        """
        params = self.params
        colors = (params.color_by or "").strip().lower() == "gt" or (
            params.pair_box_feature or ""
        ).strip().lower() == "gt"
        if not colors or not self._labels_lookup:
            return None
        if self._ground_truth_values is None:
            values: list[Any] = []
            for (group, sequence), source in self._labels_lookup.items():
                if (group, sequence) not in self._run_entries:
                    continue
                try:
                    labels = load_ground_truth_labels(source)
                except ValueError as refused:
                    print(
                        f"[overlay] warning: the ground-truth labels of "
                        f"group={group!r} sequence={sequence!r} are not ranked "
                        f"for colors: {refused}"
                    )
                    continue
                values.extend(labels["label_id"].unique().tolist())
            self._ground_truth_values = values
        return self._ground_truth_values

    def _colored_label_values(
        self, feature_runs: dict[str, str | None]
    ) -> list[Any] | None:
        """The values of the ``color_by`` input across every entry of its run.

        A value takes its color from its rank among them, so it has one color in
        every video of the run, whichever entries the overlay is asked to draw.
        Read once per run. ``None`` when nothing is colored by an input.
        """
        if self._label_values is not None:
            return self._label_values
        color_by = (self.params.color_by or "").strip().lower()
        if self._ds is None or color_by in ("", "gt"):
            return None
        feature = matching_feature(color_by, feature_runs)
        if feature is None:
            return None
        mapping: dict[object, object] | None = None
        if feature in self.params.label_maps:
            mapping = {**self.params.label_maps[feature]}
        self._label_values = drawn_label_values(
            self._ds,
            feature,
            feature_runs[feature],
            rename=label_renamer(mapping) if mapping else None,
        )
        return self._label_values

    def _feature_runs(self) -> dict[str, str | None]:
        """The label sources this overlay draws, as the renderer names them.

        Read off the pinned inputs rather than from a params list, so what is
        drawn is what the run recorded reading -- one declaration, and a graph's
        substitution reaches it for free.
        """
        found: dict[str, str | None] = {}
        for item in self.inputs.root:
            if isinstance(item, Result):
                found[item.feature] = item.run_id
        return found
