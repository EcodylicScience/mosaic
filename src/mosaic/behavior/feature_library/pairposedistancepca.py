from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
import json
from typing import (
    Annotated,
    ClassVar,
    Final,
    NotRequired,
    TypedDict,
    TypeGuard,
    final,
    override,
)

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import Field
from sklearn.decomposition import IncrementalPCA

from mosaic.core.individuals import id_arenas, individual_pairs
from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.pipeline.column_contract import (
    ORDER_COLUMN,
    Column,
    Conditional,
    Keypoints,
    ParamIs,
    Prefix,
    Provides,
    Requirement,
    When,
    kept,
)
from mosaic.core.pipeline.types import COLUMNS as C
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.types import (
    DependencyLookup,
    InputStream,
    JoblibArtifact,
    JoblibLoadSpec,
    POSE_CONFIG_DESCRIPTION,
    PoseConfig,
    TrackInputs,
    resolve_order_col,
)
from mosaic.core.params import Declared, Params
from mosaic.core.spaces import TRACK_SPACES, TrackSpace

from .helpers import (
    ID_TRACKED_COLUMNS,
    TRACKED_A,
    TRACKED_B,
    with_source_time,
    clean_tracks_grouped,
    ensure_columns,
    join_pair_tracks,
    point_distances,
    refuse_dimension_mismatch,
    report_pair_frames,
    track_frames,
    write_bundle,
)
from .registry import register_feature
from .types import (
    INTERPOLATION_CONFIG_DESCRIPTION,
    KEEP_UNTRACKED_FIELD,
    Dimensions,
    InterpolationConfig,
)

_INCLUDE_INTRA_A_DESCRIPTION = (
    "Include the pairwise distances between the focal individual's own keypoints."
)

_INCLUDE_INTRA_B_DESCRIPTION = (
    "Include the pairwise distances between the other individual's own keypoints."
)

_INCLUDE_INTER_DESCRIPTION = (
    "Include the pairwise distances between the focal individual's "
    "keypoints and the other individual's keypoints."
)

_DUPLICATE_PERSPECTIVE_DESCRIPTION = (
    "Emit each pair twice, once with each individual as id1, the focal "
    "one. False emits only the row set with the lower-id individual as "
    "id1."
)

_N_COMPONENTS_DESCRIPTION = "The number of principal components the PCA retains."

_BATCH_SIZE_DESCRIPTION = (
    "How many pair-frames are read per batch. duplicate_perspective "
    "doubles the rows each IncrementalPCA partial_fit or transform call "
    "receives."
)


_DIMENSIONS_DESCRIPTION = (
    "The number of axes the distances are measured in. 2 reads poseX{k} and "
    "poseY{k}. 3 also reads poseZ{k} of each selected keypoint and measures "
    "distances in 3D. 2 refuses a world-frame table and 3 a planar one."
)

_POSE_Z_PREFIX: Final = "poseZ"
"""The prefix of the third-axis keypoint columns, as in ``mosaic_world_v1``."""


_MODEL_DESCRIPTION = (
    "The model.joblib of a pair-posedistance-pca run to apply, such as a fit "
    "step scoped to the training groups. Unset, the feature fits a basis on "
    "the entries in its scope. Set, nothing is fitted, the entries in scope "
    "leave the run id, and n_components, pose, dimensions, include_intra_A, "
    "include_intra_B and include_inter must equal the fit's."
)


VARIANCE_FILE: Final = "explained_variance.json"
"""The report of a fit: the variance each principal component explains."""


class PairPoseDistancePCABundle(TypedDict):
    ipca: IncrementalPCA
    tri_i: np.ndarray | None
    tri_j: np.ndarray | None
    feat_len: int | None
    version: str
    axes: NotRequired[Dimensions]
    """The ``dimensions`` of the fit. A bundle without it was fitted in 2."""
    pose_indices: NotRequired[list[int]]
    """The keypoint indices of a fit that set ``pose.pose_indices``, in order.

    A bundle without it was fitted on the first ``pose_n`` keypoints, or before
    the indices were recorded, and is checked by the width of its vectors.
    """
    include: NotRequired[dict[str, bool]]
    """Which blocks of distances a fit with an ``include_*`` param off holds.

    A bundle without it held every block, or was fitted before the blocks were
    recorded, and is checked by the width of its vectors.
    """


def _is_bundle(value: object) -> TypeGuard[PairPoseDistancePCABundle]:
    """Whether *value* is a pair-posedistance-pca bundle.

    ``global-kmeans`` and others also write ``model.joblib``, so a ``model``
    naming the wrong run resolves to a file that loads.
    """
    return isinstance(value, dict) and all(
        key in value for key in ("ipca", "tri_i", "tri_j", "feat_len")
    )


class PairPoseDistancePCAModelArtifact(JoblibArtifact[PairPoseDistancePCABundle]):
    """Fitted PCA basis (model.joblib)."""

    feature: str = "pair-posedistance-pca"
    pattern: str = "model.joblib"
    load: JoblibLoadSpec = Field(default_factory=JoblibLoadSpec)


@dataclass(frozen=True, slots=True)
class _BatchMeta:
    """Row-aligned identity for one feature batch.

    ``id1`` is the focal and ``id2`` the other individual, so the pair **swaps**
    between the two perspectives: the perspective-1 rows are built as ``(b, a)``,
    and labelling them ``(a, b)`` made one ``(frame, id1, id2)`` name two different
    rows. Arrays rather than scalars for exactly that reason -- a scalar stamped
    across a batch cannot express the swap.
    """

    frames: np.ndarray | None
    id1: np.ndarray
    id2: np.ndarray
    tracked1: np.ndarray | None = None
    tracked2: np.ndarray | None = None
    """Whether ``id1`` and ``id2`` are tracked in each row, with the frames kept."""


@final
@register_feature
class PairPoseDistancePCA:
    """Principal components of the pose distances between every pair, per frame.

    Builds per-frame pairwise pose-distance features, fits an IncrementalPCA over
    every sequence, and writes the PC scores per sequence and perspective. This is
    the postural stage of a behavioral map that follows the approach of Berman et
    al. (2014), MotionMapper, with keypoint distances in place of image eigenmodes.

    One row per **ordered** pair per frame: ``id1`` is the focal, ``id2`` the other,
    so the key is ``(frame, id1, id2)``. ``perspective`` is 0 when ``id1`` is the
    lower id and 1 on the mirror row. A frame where either animal has no row after
    cleaning gets none, unless ``interpolation.keep_untracked_frames`` keeps it while
    one animal is tracked. The rows then carry ``id1_tracked`` and ``id2_tracked``,
    and the basis is fitted on the frames where both animals are tracked.

    The basis is fitted on the entries in scope, so a different scope is a
    different fit. ``model`` names a fitted run's ``model.joblib`` instead: the
    run then applies that basis and fits nothing, and its run id does not depend
    on the entries it covers. A fit step scoped to the training groups and an
    apply step over every group, with ``model`` naming the fit step, give the test
    groups the training basis. ``scope_dependent`` is therefore True on the class,
    which describes a fit, and False on an instance that was given a model.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.pairposedistancepca.PairPoseDistancePCA.Params`.
    """

    category = "per-frame"
    name = "pair-posedistance-pca"
    # 0.3: `model` applies a basis fitted by another run. Without one the output
    # is that of 0.2, and the digest of the run id is unchanged.
    version = "0.4"
    parallelizable = True
    scope_dependent = True
    fits = True  # learns its basis; ``__init__`` clears this for a run given a model
    relates: RelatesLevel = "arena-aware"
    accepts_overlap = False  # computes within a frame, so gains nothing
    temporal_reach = 0
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "pair"
    follows_ids: bool = False
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(C.id_col),
        Column(C.seq_col),
        ORDER_COLUMN,
        Keypoints(),
        When(Prefix(_POSE_Z_PREFIX), (ParamIs("dimensions", equals=3),)),
    )
    # One PC column per component, PC0 to PC<n_components - 1>. The frame column
    # contains the order column's values, and is written when the input has frame.
    provides: ClassVar[Provides] = Provides(
        adds=(
            Prefix("PC"),
            Column("perspective"),
            Column("id1"),
            Column("id2"),
            Column(C.seq_col),
        ),
        conditional=(
            *kept(C.frame_col, C.time_col, C.group_col),
            *(
                Conditional(Column(name), when_param=KEEP_UNTRACKED_FIELD)
                for name in ID_TRACKED_COLUMNS
            ),
        ),
    )

    ModelArtifact = PairPoseDistancePCAModelArtifact
    report_file: ClassVar[str] = VARIANCE_FILE
    """The file of a fit that the MCP report resource serves."""

    class Inputs(TrackInputs):
        pass

    class Params(Params):
        focus_parameters: ClassVar[tuple[str, ...]] = ("pose", "n_components")

        interpolation: Annotated[
            InterpolationConfig,
            Declared(
                INTERPOLATION_CONFIG_DESCRIPTION,
                descriptive_name="Gap interpolation settings",
            ),
        ] = Field(default_factory=InterpolationConfig)
        pose: Annotated[
            PoseConfig,
            Declared(POSE_CONFIG_DESCRIPTION, descriptive_name="Keypoint settings"),
        ] = Field(default_factory=PoseConfig)
        include_intra_A: Annotated[
            bool,
            Declared(
                _INCLUDE_INTRA_A_DESCRIPTION,
                descriptive_name="Include distances within focal",
            ),
        ] = True
        include_intra_B: Annotated[
            bool,
            Declared(
                _INCLUDE_INTRA_B_DESCRIPTION,
                descriptive_name="Include distances within partner",
            ),
        ] = True
        include_inter: Annotated[
            bool,
            Declared(
                _INCLUDE_INTER_DESCRIPTION,
                descriptive_name="Include distances between individuals",
            ),
        ] = True
        duplicate_perspective: Annotated[
            bool,
            Declared(
                _DUPLICATE_PERSPECTIVE_DESCRIPTION,
                descriptive_name="Write both pair perspectives",
            ),
        ] = True
        n_components: Annotated[
            int,
            Declared(
                _N_COMPONENTS_DESCRIPTION,
                descriptive_name="Number of principal components",
            ),
        ] = 6
        dimensions: Annotated[
            Dimensions,
            Declared(
                _DIMENSIONS_DESCRIPTION, descriptive_name="Number of spatial dimensions"
            ),
        ] = 2
        batch_size: Annotated[
            int, Declared(_BATCH_SIZE_DESCRIPTION, descriptive_name="Batch size")
        ] = Field(default=5000, gt=0)
        model: Annotated[
            PairPoseDistancePCAModelArtifact | None,
            Declared(_MODEL_DESCRIPTION, descriptive_name="Trained model to use"),
        ] = None

        @override
        def identity_dump(self) -> dict[str, object]:
            """The hashed params, with ``model`` and ``dimensions`` left out by default.

            ``model`` is left out while unset and ``dimensions`` while 2. A run
            that fits in the plane has the identity it had before either field
            existed, so only the version segment of its run id moves.
            """
            return self.drop_at_default(
                super().identity_dump(), ("model", "dimensions")
            )

    def __init__(
        self,
        inputs: PairPoseDistancePCA.Inputs = Inputs(("tracks",)),
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self._ipca: IncrementalPCA = IncrementalPCA(
            n_components=self.params.n_components,
            batch_size=self.params.batch_size,
        )
        self._fitted = False
        self._tri_i: np.ndarray | None = None
        self._tri_j: np.ndarray | None = None
        self._feat_len: int | None = None
        # A fit derives its basis from the entries in scope, so they are part of its
        # identity. A run given a model reads none of them for a fit.
        self.scope_dependent = self.params.model is None
        self.fits = self.params.model is None

    # ---------- Feature protocol ----------
    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        path = run_root / "model.joblib"
        if path.exists():
            self._adopt(joblib.load(path))
            return True
        model = self.params.model
        if model is None:
            return False
        # A named basis that is not there must not become a fit over this scope.
        if "model" not in artifact_paths:
            raise FileNotFoundError(
                f"[pair-posedistance-pca] The model {model.feature!r} run "
                f"{model.run_id!r} holds no {model.pattern!r}. Run the fit that "
                f"writes it first."
            )
        loaded: object = model.from_path(artifact_paths["model"])
        if not _is_bundle(loaded):
            raise ValueError(
                f"[pair-posedistance-pca] {artifact_paths['model']} is not a "
                f"pair-posedistance-pca model. Name the run of a "
                f"pair-posedistance-pca fit."
            )
        self._refuse_mismatch(loaded)
        self._adopt(loaded)
        return True

    def fit(self, inputs: InputStream) -> None:
        for _entry_key, df in inputs():
            for batch, _, _ in self._feature_batches(df, for_fit=True):
                if batch.size == 0:
                    continue
                self._ipca.partial_fit(batch)
                self._fitted = True

    def save_state(self, run_root: Path) -> None:
        if not self._fitted:
            return
        run_root.mkdir(parents=True, exist_ok=True)
        bundle: PairPoseDistancePCABundle = {
            "ipca": self._ipca,
            "tri_i": self._tri_i,
            "tri_j": self._tri_j,
            "feat_len": self._feat_len,
            "version": self.version,
        }
        if self.params.dimensions == 3:
            bundle["axes"] = 3
        if self.params.pose.pose_indices is not None:
            bundle["pose_indices"] = self.params.pose.selected_indices()
        blocks = self._included_blocks()
        if not all(blocks.values()):
            bundle["include"] = blocks
        atomic_write(
            run_root / VARIANCE_FILE,
            lambda tmp: tmp.write_text(
                json.dumps(self._variance_report(), indent=2) + "\n"
            ),
        )
        # The basis goes last: its presence is what ``load_state`` tests for.
        write_bundle(run_root / "model.joblib", bundle)

    def _variance_report(self) -> dict[str, object]:
        """The share of the pose-distance variance that each component keeps.

        ``explained_variance_ratio`` is per component, in order, and the
        cumulative ratio is what the first components keep together. A basis that
        keeps little of the variance is a cap on what the scores can show.
        """
        fitted: object = self._ipca
        ratio: list[float] = np.asarray(
            getattr(fitted, "explained_variance_ratio_", []), dtype=float
        ).tolist()
        return {
            "n_components": len(ratio),
            "explained_variance_ratio": ratio,
            "cumulative_explained_variance_ratio": np.cumsum(ratio).tolist(),
            "n_samples_seen": int(getattr(fitted, "n_samples_seen_", 0)),
        }

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return with_source_time(self._rows(df), df)

    def _rows(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise RuntimeError(
                "pair-posedistance-pca: not fitted yet; run fit/partial_fit first."
            )

        pcs: list[pd.DataFrame] = []
        for features, meta, persp in self._feature_batches(df, for_fit=False):
            if features.size == 0:
                continue
            scores = self._ipca.transform(features)
            out = pd.DataFrame(
                scores, columns=[f"PC{i}" for i in range(scores.shape[1])]
            )
            if meta.frames is not None:
                out[C.frame_col] = meta.frames
            out["perspective"] = persp
            out["id1"] = meta.id1
            out["id2"] = meta.id2
            if meta.tracked1 is not None and meta.tracked2 is not None:
                focal_name, other_name = ID_TRACKED_COLUMNS
                out[focal_name] = meta.tracked1
                out[other_name] = meta.tracked2
            for col in (C.seq_col, C.group_col):
                if col in df.columns:
                    out[col] = df[col].iloc[0]
            pcs.append(out)

        if not pcs:
            # The identity columns are named even when there is nothing to identify:
            # an empty frame missing them reads as unidentified rather than pair.
            return pd.DataFrame(
                columns=[C.frame_col, "id1", "id2", "perspective"]
                + [f"PC{i}" for i in range(self.params.n_components)]
            )

        out_df = pd.concat(pcs, ignore_index=True)
        sort_keys: list[str] = ["id1", "id2", "perspective"]
        if C.frame_col in out_df.columns:
            sort_keys.append(C.frame_col)
        elif C.time_col in out_df.columns:
            sort_keys.append(C.time_col)
        out_df = out_df.sort_values(sort_keys).reset_index(drop=True)
        return out_df

    # ---------- Internals ----------
    def _adopt(self, bundle: PairPoseDistancePCABundle) -> None:
        """Take a fitted basis as this feature's state."""
        self._ipca = bundle["ipca"]
        self._tri_i = bundle["tri_i"]
        self._tri_j = bundle["tri_j"]
        self._feat_len = bundle["feat_len"]
        self._fitted = True

    def _refuse_mismatch(self, bundle: PairPoseDistancePCABundle) -> None:
        """Refuse params that would not rebuild the fit's vectors or its scores."""
        _, _, feat_len = self._vector_layout()
        found: list[str] = []
        n_fitted = int(
            bundle["ipca"].n_components_  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]
        )
        if n_fitted != self.params.n_components:
            found.append(
                f"n_components is {self.params.n_components} and the model "
                f"holds {n_fitted}"
            )
        fitted_axes = bundle.get("axes", 2)
        if fitted_axes != self.params.dimensions:
            found.append(
                f"dimensions is {self.params.dimensions} and the model was "
                f"fitted with {fitted_axes}"
            )
        layout = self._layout_mismatches(bundle)
        found.extend(layout)
        if bundle["feat_len"] != feat_len and not layout:
            found.append(
                f"pose, include_intra_A, include_intra_B and include_inter make "
                f"vectors of {feat_len} distances and the model was fitted on "
                f"{bundle['feat_len']}"
            )
        if found:
            raise ValueError(
                "[pair-posedistance-pca] The params do not match the model: "
                + "; ".join(found)
                + ". Give the apply step the params of the fit step."
            )

    def _included_blocks(self) -> dict[str, bool]:
        """The ``include_*`` params, which choose the blocks of a vector."""
        return {
            "include_intra_A": self.params.include_intra_A,
            "include_intra_B": self.params.include_intra_B,
            "include_inter": self.params.include_inter,
        }

    def _layout_mismatches(self, bundle: PairPoseDistancePCABundle) -> list[str]:
        """Where the keypoints or blocks differ from the fit's, when it recorded them.

        Vectors of equal length can still hold other distances, so the width
        alone does not tell a model from a mismatch.
        """
        found: list[str] = []
        fitted_indices = bundle.get("pose_indices")
        indices = self.params.pose.selected_indices()
        if fitted_indices is not None and fitted_indices != indices:
            found.append(
                f"pose_indices is {indices} and the model was fitted on "
                f"{fitted_indices}"
            )
        fitted_blocks = bundle.get("include")
        if fitted_blocks is not None:
            for name, value in self._included_blocks().items():
                if fitted_blocks.get(name, value) != value:
                    found.append(
                        f"{name} is {value} and the model was fitted with "
                        f"{fitted_blocks[name]}"
                    )
        return found

    def _vector_layout(self) -> tuple[np.ndarray, np.ndarray, int]:
        """The lower-triangle indices of one animal's keypoints and the vector length."""
        N = self._effective_pose_n()
        tri_i, tri_j = np.tril_indices(N, k=-1)
        n_intra = len(tri_i)
        n_cross = N * N
        feat_len = 0
        if self.params.include_intra_A:
            feat_len += n_intra
        if self.params.include_intra_B:
            feat_len += n_intra
        if self.params.include_inter:
            feat_len += n_cross
        return tri_i, tri_j, feat_len

    def _effective_pose_n(self) -> int:
        """Return the number of pose points being used."""
        return len(self.params.pose.selected_indices())

    def _pose_columns(self) -> list[str]:
        """The pose columns in axis-major order: x, then y, then in 3D z."""
        x_cols, y_cols = self.params.pose.keypoint_columns()
        pose_cols = x_cols + y_cols
        if self.params.dimensions == 3:
            pose_cols += self._z_columns()
        return pose_cols

    def _z_columns(self) -> list[str]:
        """The height column of each selected keypoint."""
        return [
            f"{_POSE_Z_PREFIX}{index}" for index in self.params.pose.selected_indices()
        ]

    def _prep_pairs(
        self, df: pd.DataFrame
    ) -> tuple[
        pd.DataFrame,
        list[tuple[str, int, int]],
        np.ndarray,
        np.ndarray,
        dict[tuple[str, int], np.ndarray],
    ]:
        refuse_dimension_mismatch(
            df.columns,
            self.params.dimensions,
            self._z_columns(),
            feature=self.name,
        )
        _ = self.params.pose.table_keypoint_columns(
            df.columns, who=f"{self.name} pose.pose_indices"
        )
        pose_cols = self._pose_columns()
        order_col = resolve_order_col(df)

        ensure_columns(df, [C.id_col, C.seq_col, order_col] + pose_cols)

        need = [C.id_col, C.seq_col, order_col] + pose_cols
        df_small = df[need]

        group_cols = [C.seq_col, C.id_col]

        spans = track_frames(df_small, order_col)
        df_small = clean_tracks_grouped(
            df_small, group_cols, pose_cols, order_col, self.params.interpolation
        )

        pairs: list[tuple[str, int, int]] = []
        for seq, gseq in df_small.groupby(C.seq_col):
            ids: list[int] = sorted(gseq[C.id_col].unique())
            if len(ids) < 2:
                continue
            for id_a, id_b in individual_pairs(ids, id_arenas(df)):
                pairs.append((str(seq), int(id_a), int(id_b)))

        if not pairs:
            raise ValueError(
                "[pair-posedistance-pca] No sequence with at least two IDs found."
            )

        if self._tri_i is None or self._tri_j is None or self._feat_len is None:
            self._tri_i, self._tri_j, self._feat_len = self._vector_layout()
        return df_small, pairs, self._tri_i, self._tri_j, spans

    def _build_pair_feat(
        self,
        row_a: np.ndarray,
        row_b: np.ndarray,
        tri_i: np.ndarray,
        tri_j: np.ndarray,
    ) -> np.ndarray:
        parts: list[np.ndarray] = []
        pts_a = self._pose_to_points(row_a)
        pts_b = self._pose_to_points(row_b)
        if self.params.include_intra_A:
            parts.append(self.intra_lower_tri(pts_a, tri_i, tri_j))
        if self.params.include_intra_B:
            parts.append(self.intra_lower_tri(pts_b, tri_i, tri_j))
        if self.params.include_inter:
            parts.append(self.inter_all(pts_a, pts_b))
        return (
            np.concatenate(parts, axis=0) if parts else np.empty((0,), dtype=np.float32)
        )

    def _feature_batches(
        self, df: pd.DataFrame, for_fit: bool
    ) -> Iterator[tuple[np.ndarray, _BatchMeta, np.ndarray]]:
        pose_cols = self._pose_columns()
        order_col = resolve_order_col(df)

        df_small, pairs, tri_i, tri_j, spans = self._prep_pairs(df)
        bs = self.params.batch_size
        dup = self.params.duplicate_perspective
        has_frames = C.frame_col in df.columns

        keep = self.params.interpolation.keep_untracked_frames
        written: dict[tuple[str, int, int], npt.NDArray[np.generic]] = {}
        for seq_key, id_a, id_b in pairs:
            gseq = df_small[df_small[C.seq_col] == seq_key]
            df_a = gseq[gseq[C.id_col] == id_a][[order_col] + pose_cols]
            df_b = gseq[gseq[C.id_col] == id_b][[order_col] + pose_cols]
            if df_a.empty or df_b.empty:
                continue
            df_a = df_a.sort_values(order_col)
            df_b = df_b.sort_values(order_col)
            merged = join_pair_tracks(df_a, df_b, on=order_col, keep_untracked=keep)
            written[(seq_key, id_a, id_b)] = merged[order_col].to_numpy()
            if keep and for_fit:
                # The basis describes poses of two measured animals, not a
                # stretch of interpolated values.
                both = (merged[TRACKED_A] == 1) & (merged[TRACKED_B] == 1)
                merged = merged[both].reset_index(drop=True)
            if merged.empty:
                continue

            n = len(merged)
            for i in range(0, n, bs):
                chunk = merged.iloc[i : min(i + bs, n)]
                vals_a = chunk[[c + "_A" for c in pose_cols]].to_numpy(dtype=float)
                vals_b = chunk[[c + "_B" for c in pose_cols]].to_numpy(dtype=float)
                feat_rows = [
                    self._build_pair_feat(a, b, tri_i, tri_j)
                    for a, b in zip(vals_a, vals_b)
                ]
                feat_mat = np.vstack(feat_rows).astype(np.float32, copy=False)

                n_base = feat_mat.shape[0]
                persp = np.zeros(n_base, dtype=np.int64)
                id1 = np.full(n_base, id_a, dtype=np.int64)
                id2 = np.full(n_base, id_b, dtype=np.int64)
                frame_arr = chunk[order_col].to_numpy() if has_frames else None
                tracked1 = chunk[TRACKED_A].to_numpy() if keep else None
                tracked2 = chunk[TRACKED_B].to_numpy() if keep else None

                if dup:
                    feat_rows2 = [
                        self._build_pair_feat(b, a, tri_i, tri_j)
                        for a, b in zip(vals_a, vals_b)
                    ]
                    feat_dup = np.vstack(feat_rows2).astype(np.float32, copy=False)
                    n_dup = feat_dup.shape[0]
                    feat_mat = np.vstack([feat_mat, feat_dup])
                    persp = np.concatenate(
                        [persp, np.ones(n_dup, dtype=np.int64)], axis=0
                    )
                    # B is the focal on the mirrored block, so the ids swap with it.
                    id1 = np.concatenate([id1, np.full(n_dup, id_b, dtype=np.int64)])
                    id2 = np.concatenate([id2, np.full(n_dup, id_a, dtype=np.int64)])
                    if frame_arr is not None:
                        frame_arr = np.concatenate([frame_arr, frame_arr], axis=0)
                    if tracked1 is not None and tracked2 is not None:
                        tracked1, tracked2 = (
                            np.concatenate([tracked1, tracked2]),
                            np.concatenate([tracked2, tracked1]),
                        )

                if self._feat_len is not None and feat_mat.shape[1] != self._feat_len:
                    msg = f"Feature length mismatch: got {feat_mat.shape[1]}, expected {self._feat_len}"
                    raise ValueError(msg)

                yield (
                    feat_mat,
                    _BatchMeta(frame_arr, id1, id2, tracked1, tracked2),
                    persp,
                )

        report_pair_frames(self.name, df, spans, written, keep_untracked=keep)

    def _pose_to_points(self, row_vals: np.ndarray) -> np.ndarray:
        return row_vals.reshape(self.params.dimensions, -1).T

    @staticmethod
    def intra_lower_tri(
        pts: np.ndarray, tri_i: np.ndarray, tri_j: np.ndarray
    ) -> np.ndarray:
        """Return the distances between one animal's keypoints at the given pairs.

        Args:
            pts: ``(n_keypoints, axes)`` keypoint coordinates.
            tri_i: Row indices of the keypoint pairs, from ``np.tril_indices``.
            tri_j: Column indices of the keypoint pairs.

        Returns:
            The distance of each pair, in the order of the indices.
        """
        return point_distances(pts[tri_i], pts[tri_j])

    @staticmethod
    def inter_all(pts_a: np.ndarray, pts_b: np.ndarray) -> np.ndarray:
        """Return the distance from every keypoint of A to every keypoint of B.

        Args:
            pts_a: ``(n_keypoints, axes)`` coordinates of the first animal.
            pts_b: ``(n_keypoints, axes)`` coordinates of the second animal.

        Returns:
            The ``n_keypoints * n_keypoints`` distances in row-major order, A's
            keypoint varying slowest.
        """
        return point_distances(pts_a[:, None, :], pts_b[None, :, :]).ravel()
