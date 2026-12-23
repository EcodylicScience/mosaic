"""
Template for a per-sequence feature.

Copy this file, rename the class and `name`, and fill in your logic.

Protocol (7 attributes + 4 methods):
  - name, version, parallelizable, scope_dependent, accepts_overlap, emits,
    consumed_roots
  - load_state(run_root, artifact_paths, dependency_lookups) -> bool
  - fit(inputs: factory returning iterator of (entry_key, DataFrame)) -> None
  - save_state(run_root) -> None
  - apply(df: DataFrame) -> DataFrame

Per-sequence features are stateless by default: load_state returns True
(nothing to restore), fit/save_state are no-ops, and apply does all the work.
Set scope_dependent = False unless outputs depend on which sequences are in scope.

See SpeedAngvel for a real per-sequence feature.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar, final

import numpy as np
import pandas as pd

from mosaic.core.individuals import iter_series
from mosaic.core.pipeline.types import (
    DependencyLookup,
    Inputs,
    InputStream,
    Result,
    TrackInput,
    resolve_order_col,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.params import Declared, Params
from mosaic.core.spaces import TrackSpace

from .helpers import feature_columns, meta_columns

# from .registry import register_feature  # <-- uncomment when ready

_WINDOW_SIZE_DESCRIPTION = "Length of the sliding window."


@final
# @register_feature   # <-- uncomment when your feature is ready
class MyPerSequenceFeature:
    """
    Template for a per-sequence feature.

    Input:
      A DataFrame for a single (group, sequence) from either:
        * tracks (input_kind="tracks")
        * another feature (input_kind="feature")
        * a multi-input Inputs() tuple

    Output:
      A DataFrame with one row per frame (or per frame x pair), with:
        * frame (or time)
        * group, sequence
        * id1, id2 (when pair-aware)
        * your feature columns
    """

    category = "per-frame"  # diagram color: "per-frame" / "summary" / "tag" / "global" / custom
    name = "my-new-feature"
    version = "0.1"
    parallelizable = True
    scope_dependent = False
    accepts_overlap = False  # the template declares the conservative answer
    # "individual" / "pair" / "unidentified" / "as-input". This is what lets a
    # chain be refused before it runs, so declare what your apply() actually
    # keys its rows by -- a pair-producing feature left on "individual" has its
    # cartesian join permitted rather than caught.
    emits: EmitsLevel = "individual"
    # True unless apply() reads each row alone. The plan refuses a feature that
    # follows ids over tracks whose ids restart each frame; the template declares
    # the conservative answer.
    follows_ids: bool = True
    consumed_roots: tuple[str, ...] = ()

    # The coordinate spaces the feature computes in, named in `TRACK_SPACES`
    # (`mosaic.core.spaces`). Undeclared is the planar set, `image_px` and
    # `plane_cm`. A run over world-frame tracks (`world_m`, meters, tracks of
    # `mosaic_world_v1`) or over body-length positions (`body_lengths`, the
    # `scale-to-bl` convert output) is refused with `schema_family_mismatch`, which
    # `define` cannot see because it knows no tracks. Keep the planar set when
    # `_compute` uses X and Y alone, or a threshold in pixels or centimeters. Widen
    # it to `frozenset(TRACK_SPACES)` only when the result does not depend on the
    # units or on the number of axes, and declare `frozenset({"world_m"})` for a
    # feature that reads `Z`.
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset({"image_px", "plane_cm"})

    # What the feature reads: raw tracks (`("tracks",)`), the output of another
    # feature (a `Result`), or both. `Inputs[TrackInput | Result]` accepts any of
    # them. `Inputs[TrackInput]` reads tracks only and `Inputs[Result]` features
    # only. `TrackInputs` is for a feature that needs the track frame (X and Y): a
    # recipe refuses it after a feature that writes neither, such as
    # `keypoint-kinematics`, so a feature that reads such a feature's columns
    # must not use it.
    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(Params):
        """Per-sequence feature template parameters."""

        window_size: Annotated[
            int,
            Declared(
                _WINDOW_SIZE_DESCRIPTION,
                unit="frames",
                descriptive_name="Window length",
            ),
        ] = 15

    def __init__(
        self,
        inputs: MyPerSequenceFeature.Inputs = Inputs(("tracks",)),
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params: MyPerSequenceFeature.Params = self.Params.from_overrides(params)

    # --- State ---

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True  # stateless -- nothing to restore

    def fit(self, inputs: InputStream) -> None:
        pass  # stateless -- no fitting required

    def save_state(self, run_root: Path) -> None:
        pass  # stateless -- nothing to persist

    # --- Apply ---

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute features for a single (group, sequence).

        The df may contain several individuals, or several (id1, id2) pairs.
        Process each one alone. A window then reads the rows of one animal.
        """
        if df.empty:
            return pd.DataFrame()

        order_col = resolve_order_col(df)

        # Select numeric input columns. `feature_columns` is the one answer to
        # "which columns are measurements" -- spelling a set here is how a copy of
        # this template drifts from the pipeline's own.
        numeric_cols = feature_columns(df)
        if not numeric_cols:
            return pd.DataFrame()

        # `iter_series` splits the rows by `id`, or by `id1`, `id2` and
        # `perspective`, since a pair's two perspectives are two time series. A
        # table with neither is one series. Each comes sorted by `order_col`, and
        # a row whose id is missing is in none.
        blocks = [
            self._process_block(rows, numeric_cols)
            for _, rows in iter_series(df, order_col)
        ]
        return pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame()

    def _process_block(
        self,
        df: pd.DataFrame,
        numeric_cols: list[str],
    ) -> pd.DataFrame:
        """Process the rows of one individual or one pair-perspective, in time order."""
        X = df[numeric_cols].to_numpy(dtype=np.float32, copy=False)

        # --- YOUR LOGIC HERE ---
        features = self._compute(X)

        if features.ndim == 1:
            features = features[:, None]
        T_out = features.shape[0]

        # Align output to input frames
        if T_out != len(df):
            base = df.iloc[-T_out:].reset_index(drop=True)
        else:
            base = df

        # Build output DataFrame
        out_cols = [f"myfeat_{i}" for i in range(features.shape[1])]
        out = pd.DataFrame(features, columns=out_cols)

        # Carry the identity through. `meta_columns` rather than a list spelled
        # here: `base` is already aligned to `out` row for row, and naming the
        # columns by hand is how a copy of this template loses whichever one it
        # forgets -- `perspective` being the one that separates a pair's two rows.
        for col in meta_columns(base):
            out[col] = base[col].to_numpy()

        return out

    # --- Internal helpers ---

    def _compute(self, X: np.ndarray) -> np.ndarray:
        """
        Pure computational logic.  X is (T, D) float32 for one block.

        Replace this with your own algorithm.  This function should NOT
        touch DataFrames, dataset, or file I/O.
        """
        # EXAMPLE: sliding-window mean
        win = self.params.window_size
        if win <= 1:
            return X
        T = X.shape[0]
        out = np.zeros_like(X)
        for t in range(T):
            lo = max(0, t - win // 2)
            hi = min(T, t + win // 2 + 1)
            out[t] = X[lo:hi].mean(axis=0)
        return out
