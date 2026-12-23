"""Subsample tracks rows via k-means on body-canonical pose, or uniform stride.

Used to thin dense per-frame tracks (e.g. ~22k rows for a 15 min video at
25 fps) down to a small set of postural representatives suitable as input
to downstream features like ``EgocentricCrop``, where one tracks row maps
to one output crop. Output preserves the ``trex_v1`` schema, so any
downstream feature that accepts ``TrackInput`` can also accept this
feature's ``Result``.

Example::

    from mosaic.behavior.feature_library import TrackSubsample
    from mosaic.behavior.visualization_library.egocentric_crop import EgocentricCrop
    from mosaic.core.pipeline.types import Inputs, Result

    sub = TrackSubsample(params={"method": "kmeans", "target_frames": 300})
    sub_result = ds.run_feature(sub)

    crop = EgocentricCrop(
        inputs=EgocentricCrop.Inputs((sub_result,)),
        params={"crop_size": (224, 224), "grayscale": True, "output_mode": "frames"},
    )
    ds.run_feature(crop)
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar, Literal, final

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import Field

from mosaic.core.kinematics import angle_from_two_points
from mosaic.core.pose_columns import configured_pose_pairs, resolve_keypoint_pairs
from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.pipeline.column_contract import Provides, Requirement
from mosaic.core.pipeline.types import (
    COLUMNS,
    DependencyLookup,
    InputStream,
    POSE_CONFIG_DESCRIPTION,
    PoseConfig,
    TrackInputs,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.params import Declared, Params

from .registry import register_feature

_METHOD_DESCRIPTION = (
    "How rows are chosen. kmeans clusters the rows (one row per animal and "
    "frame) in body-canonical pose space and keeps the row closest to each "
    "cluster centroid, so a frame can keep some of its animals and not "
    "others. uniform picks frames at constant stride and keeps every row of "
    "each. clips picks seeds via kmeans and takes clip_len consecutive "
    "frames of the seed's animal from each. kmeans and clips need the pose "
    "keypoints and refuse a table without them; uniform reads no pose."
)

_TARGET_FRAMES_DESCRIPTION = (
    "The target output row count per sequence. For method=kmeans it counts "
    "rows, so a table with several animals per frame keeps that many animal "
    "rows. For method=clips this is n_clips * clip_len, where the number of "
    "clips is target_frames // clip_len, and fewer clips come out when the "
    "seeds fall too close for disjoint clips. For method=uniform it counts "
    "distinct values of the frame column, not rows: a table with no more of "
    "them is returned whole, and every row of a kept value is kept."
)

_CLIP_LEN_DESCRIPTION = "The clip length, for method=clips. Ignored otherwise."

_SEED_DESCRIPTION = "The random seed for k-means."

_FRONT_IDX_DESCRIPTION = (
    "The keypoint index of the forward landmark, such as the head or snout. "
    "The index is the number in the keypoint's column name, so 0 is poseX0 "
    "and poseY0, and a table without that pair refuses. kmeans and clips "
    "orient each row from rear_idx toward front_idx, and ignore an ANGLE "
    "column. Ignored for method=uniform."
)

_REAR_IDX_DESCRIPTION = (
    "The keypoint index of the rearward landmark, such as the tail base. "
    "The index is the number in the keypoint's column name, so 1 is poseX1 "
    "and poseY1, and a table without that pair refuses. Ignored for "
    "method=uniform."
)

_DROP_NAN_DESCRIPTION = (
    "Keep rows with a non-finite required column out of the output. The "
    "required columns are X, Y and the pose keypoints below pose.pose_n, "
    "each where the table has it. kmeans and uniform drop those rows before "
    "choosing, and so before returning an input of at most target_frames rows "
    "(uniform: frames) whole. clips returns whole, less those rows, only a "
    "table in which no animal has clip_len rows. Otherwise it starts a clip "
    "only where its clip_len rows of one animal are all finite and on "
    "consecutive frames. kmeans and clips refuse a table with no finite row, "
    "and clips one with no such start."
)


@final
@register_feature
class TrackSubsample:
    """Subsample tracks rows for downstream per-row features.

    Three methods:

    - ``"kmeans"`` (default): k-means cluster rows, one per animal and frame,
      in body-canonical pose space (translate to ``(X, Y)`` origin, rotate
      by ``-heading``), then keep the row closest to each cluster centroid.
      The heading points from the ``rear_idx`` keypoint to the ``front_idx``
      keypoint, whatever an ``ANGLE`` column says, and a table without pose
      keypoints is refused. Maximizes postural diversity for downstream
      identity/visual training, where adjacent frames in dense recordings are
      highly redundant. The unit is the animal's row, not the frame: on a
      table with several animals per frame some animals of a frame stay and
      others go, which suits the per-animal poses that crops and identity
      heads train on.
    - ``"uniform"``: pick frames at constant stride and keep every row of
      each, so every individual of a kept frame stays. Simple and
      predictable; faster but redundant on slow-moving subjects.
    - ``"clips"``: pick K seeds via k-means on canonical pose, then
      take ``clip_len`` consecutive frames of the seed's animal starting
      at each seed. Output is organized as K contiguous spans of
      ``clip_len`` frames each, every span one animal, for downstream
      features that consume short clips (e.g. temporal identity heads).
      With ``method="clips"`` we set ``K = target_frames // clip_len``.

    Rows with a non-finite ``X`` / ``Y`` / required keypoint are excluded
    from k-means clustering (they cannot be canonicalized), independent of
    ``drop_nan``. ``"kmeans"`` and ``"clips"`` refuse a table with no such
    finite row, and ``"kmeans"`` one with fewer finite rows than
    ``target_frames`` when ``drop_nan`` is off. With ``drop_nan`` (the
    default) no output row has a non-finite value in one of those columns.
    ``"kmeans"`` and ``"uniform"`` drop such rows first, and return the rest
    whole when no more than ``target_frames`` remain. ``"clips"`` returns the
    rest whole only for a table in which no animal has ``clip_len`` rows.
    Otherwise it selects clips, starting one only where all ``clip_len`` of
    its rows are finite, so a clip never spans the gap a dropped row would
    leave.

    Output preserves all input columns -- only row count changes.

    .. note::
       For ``method="clips"``, downstream temporal features (e.g.
       ``GlobalIdentityDinoV2Temporal``) sort frames alphabetically and
       slide a window of size ``clip_len`` over them. Each contiguous
       span of ``clip_len`` frames becomes one clip when the downstream
       ``clip_stride`` equals ``clip_len`` (the default). Setting
       ``clip_stride < clip_len`` downstream will produce windows that
       straddle the gap between two spans -- meaningless temporal
       samples. Use the default non-overlapping stride.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.track_subsample.TrackSubsample.Params`.
    """

    category = "per-frame"
    keywords: ClassVar[tuple[str, ...]] = ("downsample",)
    name = "track-subsample"
    # 0.3: drop_nan keeps rows with a non-finite required column out of the output.
    # 0.4: uniform strides over frames and keeps every row of a kept frame.
    # 0.5: kmeans and clips orient each row from the front_idx and rear_idx
    #      keypoints in place of ANGLE, refuse a table without keypoints or
    #      with too few finite rows in place of striding, and clips take
    #      consecutive frames of one animal.
    version = "0.5"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "none"
    accepts_overlap = False  # computes within a frame, so gains nothing
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "as-input"
    follows_ids: bool = False
    # Only the k-means methods read the pose keypoints, ``X`` and ``Y``, and a
    # requirement here cannot depend on ``method``, so ``apply`` refuses a table
    # without them for ``kmeans`` and ``clips``. ``uniform`` reads no column.
    requires: ClassVar[tuple[Requirement, ...]] = ()
    provides: ClassVar[Provides] = Provides(passthrough=True)

    class Inputs(TrackInputs):
        pass

    class Params(Params):
        method: Annotated[
            Literal["kmeans", "uniform", "clips"],
            Declared(_METHOD_DESCRIPTION, descriptive_name="Row selection method"),
        ] = "kmeans"
        target_frames: Annotated[
            int,
            Declared(
                _TARGET_FRAMES_DESCRIPTION,
                unit="frames",
                descriptive_name="Target output size per sequence",
            ),
        ] = Field(default=300, ge=1)
        clip_len: Annotated[
            int,
            Declared(
                _CLIP_LEN_DESCRIPTION, unit="frames", descriptive_name="Clip length"
            ),
        ] = Field(default=8, ge=2)
        pose: Annotated[
            PoseConfig,
            Declared(POSE_CONFIG_DESCRIPTION, descriptive_name="Keypoint settings"),
        ] = Field(default_factory=PoseConfig)
        front_idx: Annotated[
            int,
            Declared(
                _FRONT_IDX_DESCRIPTION,
                keypoint="index",
                descriptive_name="Front keypoint index",
            ),
        ] = 0
        rear_idx: Annotated[
            int,
            Declared(
                _REAR_IDX_DESCRIPTION,
                keypoint="index",
                descriptive_name="Rear keypoint index",
            ),
        ] = 1
        seed: Annotated[
            int, Declared(_SEED_DESCRIPTION, descriptive_name="Random seed")
        ] = 42
        drop_nan: Annotated[
            bool,
            Declared(
                _DROP_NAN_DESCRIPTION, descriptive_name="Drop rows with missing values"
            ),
        ] = True

    def __init__(
        self,
        inputs: TrackSubsample.Inputs = Inputs(("tracks",)),
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)

    # --- State (stateless feature) ---

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    # --- Apply ---

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if df is None or df.empty:
            return df

        p = self.params
        if p.method == "uniform":
            if p.drop_nan:
                df = df[self._finite_rows(df)]
            return self._uniform(df, p.target_frames)

        pairs = self._pose_pairs(df)
        finite = self._finite_rows(df)
        n_finite = int(finite.sum())
        if n_finite == 0:
            raise ValueError(
                f"{self.name} method={p.method} finds 0 fully finite rows among "
                f"{len(df)}: X, Y and the pose keypoints are all non-finite in "
                "every row, so no pose can be clustered."
            )

        if p.method == "kmeans":
            if p.drop_nan:
                df = df[finite]
                finite = np.ones(len(df), dtype=np.bool_)
            if len(df) <= p.target_frames:
                return df.reset_index(drop=True)
            seeds = self._kmeans_seeds(df, p.target_frames, pairs, finite)
            return df.iloc[sorted(seeds)].reset_index(drop=True)
        return self._clips(df, pairs, finite)

    def _clips(
        self,
        df: pd.DataFrame,
        pairs: list[tuple[str, str]],
        finite: npt.NDArray[np.bool_],
    ) -> pd.DataFrame:
        """``clip_len`` consecutive frames of one animal around each k-means seed."""
        p = self.params
        kept = finite if p.drop_nan else np.ones(len(df), dtype=np.bool_)

        # Rows ordered by animal, then by frame. A clip is a window of this
        # order, so it holds one animal's rows.
        order, group_sorted, rank_sorted = self._animal_order(df)
        in_run = (group_sorted[1:] == group_sorted[:-1]) & (np.diff(rank_sorted) == 1)

        group_sizes = np.unique(group_sorted, return_counts=True)[1]
        if int(group_sizes.max()) < p.clip_len:
            return df[kept].reset_index(drop=True)
        n_clips = min(
            max(1, p.target_frames // p.clip_len),
            int((group_sizes // p.clip_len).sum()),
        )

        starts = self._clip_starts(kept[order], in_run, p.clip_len)
        if not len(starts):
            raise ValueError(
                f"{self.name} method=clips finds no {p.clip_len} consecutive "
                f"frames of one animal that are all finite (clip_len="
                f"{p.clip_len}) among {int(finite.sum())} fully finite rows of "
                f"{len(df)}."
            )

        seeds = self._kmeans_seeds(df, n_clips, pairs, finite)
        position = np.empty(len(df), dtype=np.intp)
        position[order] = np.arange(len(df))
        group_end = np.searchsorted(group_sorted, group_sorted, side="right")

        # Greedy disjoint: each seed moves forward to the first valid start at
        # or after both itself and the previous span's end, within its own
        # animal, and a seed with none is dropped. The spans are strictly
        # non-overlapping, so the downstream sorted-glob + non-overlapping
        # sliding window aligns each span 1:1 with one clip.
        chosen: list[int] = []
        last_end = 0
        for seed in sorted(int(position[s]) for s in seeds):
            floor = min(seed, int(group_end[seed]) - p.clip_len)
            at = int(np.searchsorted(starts, max(floor, last_end)))
            if at == len(starts):
                break
            start = int(starts[at])
            if group_sorted[start] != group_sorted[seed]:
                continue
            chosen.append(start)
            last_end = start + p.clip_len

        if not chosen:
            raise ValueError(
                f"{self.name} method=clips finds no run of {p.clip_len} "
                "consecutive finite frames at or after any of its "
                f"{len(seeds)} k-means seeds on the seed's animal."
            )

        rows = np.concatenate([order[s : s + p.clip_len] for s in chosen])
        return df.iloc[rows].reset_index(drop=True)

    @staticmethod
    def _animal_order(
        df: pd.DataFrame,
    ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.intp]]:
        """Order the rows of *df* by animal, then by frame.

        Rows of no id form one animal. The rank counts the distinct values of
        the frame column, so two frames are consecutive when no frame of the
        table lies between them, on a frame axis counted in frames or in
        milliseconds. A table without a frame column ranks each animal's rows
        by their order in the table.

        Returns:
            The row positions in that order, then the animal code and the frame
            rank of each row in that order.
        """
        if COLUMNS.id_col in df.columns:
            group = pd.factorize(df[COLUMNS.id_col], use_na_sentinel=False)[0]
        else:
            group = np.zeros(len(df), dtype=np.intp)
        group = group.astype(np.intp)
        if COLUMNS.frame_col in df.columns:
            rank = np.unique(df[COLUMNS.frame_col].to_numpy(), return_inverse=True)[
                1
            ].astype(np.intp)
            order = np.lexsort((rank, group))
            return order, group[order], rank[order]
        order = np.argsort(group, kind="stable")
        group_sorted = group[order]
        first = np.searchsorted(group_sorted, group_sorted, side="left")
        return order, group_sorted, np.arange(len(df), dtype=np.intp) - first

    def _pose_pairs(self, df: pd.DataFrame) -> list[tuple[str, str]]:
        """The keypoint columns the k-means methods read, with the table checked.

        Raises:
            ValueError: When the table lacks ``X``, ``Y`` or every keypoint
                below ``pose.pose_n``, when ``front_idx`` and ``rear_idx`` are
                one keypoint, or when the table has no pair for either.
        """
        p = self.params
        pose = p.pose
        missing = [
            column
            for column in (COLUMNS.x_col, COLUMNS.y_col)
            if column not in df.columns
        ]
        if missing:
            raise ValueError(
                f"{self.name} method={p.method} needs the centroid columns "
                f"{COLUMNS.x_col} and {COLUMNS.y_col}, and this table lacks "
                f"{', '.join(missing)}."
            )
        pairs = configured_pose_pairs(
            df.columns,
            x_prefix=pose.x_prefix,
            y_prefix=pose.y_prefix,
            count=pose.pose_n,
        )
        if not pairs:
            raise ValueError(
                f"{self.name} method={p.method} needs pose keypoint columns "
                f"({pose.x_prefix}*/{pose.y_prefix}*) below pose.pose_n="
                f"{pose.pose_n} and this table carries none. The k-means "
                "methods cluster the body-canonical pose, which is derived from "
                "keypoints; method=uniform reads none."
            )
        if p.front_idx == p.rear_idx:
            raise ValueError(
                f"{self.name}: front_idx and rear_idx are both {p.front_idx}, "
                "which names one point rather than an axis."
            )
        columns = [column for pair in pairs for column in pair]
        for name, index in (("front_idx", p.front_idx), ("rear_idx", p.rear_idx)):
            _ = resolve_keypoint_pairs(
                [index],
                columns,
                who=f"{self.name} {name}",
                x_prefix=pose.x_prefix,
                y_prefix=pose.y_prefix,
            )
        return pairs

    def _finite_rows(self, df: pd.DataFrame) -> npt.NDArray[np.bool_]:
        """Whether each row of *df* is finite in every required column it has.

        The required columns are ``X``, ``Y`` and the pose keypoints below
        ``pose.pose_n``, the columns :meth:`_kmeans_seeds` reads.
        """
        pose = self.params.pose
        required = [COLUMNS.x_col, COLUMNS.y_col]
        for i in range(pose.pose_n):
            required += [f"{pose.x_prefix}{i}", f"{pose.y_prefix}{i}"]
        present = [column for column in required if column in df.columns]
        values = df[present].to_numpy(dtype=np.float64)
        return np.isfinite(values).all(axis=1)

    @staticmethod
    def _clip_starts(
        kept: npt.NDArray[np.bool_],
        in_run: npt.NDArray[np.bool_],
        clip_len: int,
    ) -> npt.NDArray[np.intp]:
        """The rows a clip of *clip_len* rows may start at, ascending.

        Args:
            kept: Whether each row, in the order the clips run over, may be
                part of a clip.
            in_run: Whether row ``i + 1`` follows row ``i`` on the same
                animal's next frame.
            clip_len: The rows of a clip.

        Returns:
            Every start whose *clip_len* rows are all kept and follow one
            another.
        """
        n_starts = len(kept) - clip_len + 1
        if n_starts <= 0:
            return np.empty(0, dtype=np.intp)
        skipped = np.concatenate(([0], np.cumsum(~kept)))
        broken = np.concatenate(([0], np.cumsum(~in_run)))
        kept_run = skipped[clip_len : clip_len + n_starts] == skipped[:n_starts]
        linked = broken[clip_len - 1 : clip_len - 1 + n_starts] == broken[:n_starts]
        return np.flatnonzero(kept_run & linked)

    @staticmethod
    def _uniform(df: pd.DataFrame, target_frames: int) -> pd.DataFrame:
        """Every row of *target_frames* frames at constant stride.

        A table of at most *target_frames* frames is returned whole. Without a
        ``frame`` column each row stands for a frame.
        """
        if COLUMNS.frame_col in df.columns:
            frame_of_row = df[COLUMNS.frame_col].to_numpy()
        else:
            frame_of_row = np.arange(len(df))
        frames = np.unique(frame_of_row)
        if len(frames) <= target_frames:
            return df.reset_index(drop=True)
        stride = max(1, len(frames) // target_frames)
        kept = frames[::stride][:target_frames]
        return df[np.isin(frame_of_row, kept)].reset_index(drop=True)

    def _kmeans_seeds(
        self,
        df: pd.DataFrame,
        n_clusters: int,
        pairs: list[tuple[str, str]],
        finite: npt.NDArray[np.bool_],
    ) -> list[int]:
        """Pick *n_clusters* seed rows via k-means on body-canonical pose.

        The pose of each finite row is translated to its ``(X, Y)`` and rotated
        by the heading from the ``rear_idx`` keypoint to the ``front_idx``
        keypoint.

        Args:
            df: The table, with the columns :meth:`_pose_pairs` checked.
            n_clusters: How many seeds to pick.
            pairs: The keypoint columns, as :meth:`_pose_pairs` returns them.
            finite: Whether each row of *df* is finite in every required column.

        Returns:
            Row positions in *df* (not ``frame`` values), one per cluster.

        Raises:
            ValueError: When fewer than *n_clusters* rows are finite.
        """
        p = self.params
        n_finite = int(finite.sum())
        if n_finite < n_clusters:
            raise ValueError(
                f"{self.name} method={p.method} finds {n_finite} fully finite "
                f"rows among {len(df)}, fewer than the {n_clusters} k-means "
                "clusters it needs. Set drop_nan to keep non-finite rows out "
                "of the output, or lower target_frames."
            )
        valid = np.flatnonzero(finite)
        if n_finite == n_clusters:
            return [int(i) for i in valid]

        pose_x = df[[x for x, _ in pairs]].to_numpy(dtype=np.float64)[valid]
        pose_y = df[[y for _, y in pairs]].to_numpy(dtype=np.float64)[valid]
        cx = df[COLUMNS.x_col].to_numpy(dtype=np.float64)[valid]
        cy = df[COLUMNS.y_col].to_numpy(dtype=np.float64)[valid]

        suffix = self._pair_positions(pairs)
        front, rear = suffix[p.front_idx], suffix[p.rear_idx]
        heading = angle_from_two_points(
            np.column_stack([pose_x[:, front], pose_y[:, front]]),
            np.column_stack([pose_x[:, rear], pose_y[:, rear]]),
        )

        rel_x = pose_x - cx[:, None]
        rel_y = pose_y - cy[:, None]
        a = -heading
        cos_a = np.cos(a)[:, None]
        sin_a = np.sin(a)[:, None]
        can_x = rel_x * cos_a - rel_y * sin_a
        can_y = rel_x * sin_a + rel_y * cos_a
        feats = np.hstack([can_x, can_y])

        from sklearn.cluster import KMeans

        km = KMeans(n_clusters=n_clusters, random_state=p.seed, n_init="auto").fit(
            feats
        )

        chosen_pos: list[int] = []
        for c in range(n_clusters):
            members = np.where(km.labels_ == c)[0]
            if len(members) == 0:
                continue
            d = np.linalg.norm(feats[members] - km.cluster_centers_[c], axis=1)
            chosen_pos.append(int(members[np.argmin(d)]))

        return [int(valid[i]) for i in chosen_pos]

    def _pair_positions(self, pairs: list[tuple[str, str]]) -> dict[int, int]:
        """Each keypoint index to its place among *pairs*."""
        prefix = self.params.pose.x_prefix
        return {int(x[len(prefix) :]): i for i, (x, _) in enumerate(pairs)}
