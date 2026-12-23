from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar, final

import numpy as np
import pandas as pd
from numba import njit  # pyright: ignore[reportUnknownVariableType]
from numpy.lib.stride_tricks import sliding_window_view
from pydantic import Field

from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.pipeline.column_contract import (
    Column,
    Provides,
    Requirement,
    kept,
)
from mosaic.core.pipeline.types import COLUMNS as C
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.types import (
    DependencyLookup,
    InputStream,
    TrackInputs,
    resolve_order_col,
)
from mosaic.core.params import Declared, Params

from .registry import register_feature

# --- Numba-accelerated union-find for connected components ---


@njit
def _union_find_root(parent: np.ndarray, i: int) -> int:
    """Find root with path compression."""
    if parent[i] != i:
        parent[i] = _union_find_root(parent, parent[i])
    return parent[i]


@njit
def _union_find_union(parent: np.ndarray, rank: np.ndarray, x: int, y: int) -> None:
    """Union by rank."""
    rx, ry = _union_find_root(parent, x), _union_find_root(parent, y)
    if rx != ry:
        if rank[rx] < rank[ry]:
            parent[rx] = ry
        elif rank[rx] > rank[ry]:
            parent[ry] = rx
        else:
            parent[ry] = rx
            rank[rx] += 1


@njit
def _connected_components_numba(adj_matrix: np.ndarray, n: int) -> np.ndarray:
    """Find connected components using union-find."""
    parent = np.arange(n, dtype=np.int32)
    rank = np.zeros(n, dtype=np.int32)

    for i in range(n):
        for j in range(i + 1, n):
            if adj_matrix[i, j] > 0:
                _union_find_union(parent, rank, i, j)

    # Get component labels
    components = np.empty(n, dtype=np.int32)
    for i in range(n):
        components[i] = _union_find_root(parent, i)

    # Relabel to sequential 0, 1, 2...
    unique_roots = np.unique(components)
    label_map = np.zeros(n, dtype=np.int32)
    for new_label in range(len(unique_roots)):
        label_map[unique_roots[new_label]] = new_label

    for i in range(n):
        components[i] = label_map[components[i]]

    return components


@njit
def _calculate_gmembership_numba(
    pwdf: np.ndarray, nparticles: int, numsteps: int, threshold: float
) -> np.ndarray:
    """Vectorized group membership using Numba."""
    groupmembership = np.zeros((numsteps, nparticles), dtype=np.int32)

    for step in range(numsteps):
        # Build adjacency matrix from flattened pairwise distances
        adj = np.zeros((nparticles, nparticles), dtype=np.float32)
        for i in range(nparticles):
            for j in range(nparticles - 1):
                # pwdf shape is (T, N, N-1) - distances to other particles
                val = pwdf[step, i, j]
                # Map j back to actual particle index (skip diagonal)
                actual_j = j if j < i else j + 1
                if not np.isnan(val) and val < threshold:
                    adj[i, actual_j] = 1.0

        groupmembership[step] = _connected_components_numba(adj, nparticles)

    return groupmembership


# --- Event detection helpers ---


def _sorted_members(ids: pd.Series) -> tuple[int, ...]:
    """Aggregate group members into a sorted tuple of int IDs."""
    return tuple(sorted(ids.astype(int)))


def _find_events(
    df: pd.DataFrame,
    minimal_length: int,
    frame_col: str,
    id_col: str,
) -> list[tuple[tuple[int, ...], tuple[int, int]]]:
    """Find contiguous events where stable subgroups persist."""
    unique_frames = np.unique(df[frame_col].astype(int))
    if len(unique_frames) == 0:
        return []

    # Split into runs of consecutive frames (gap > 1 starts a new run)
    splits = np.flatnonzero(np.diff(unique_frames) > 1) + 1

    finalized: list[tuple[tuple[int, ...], tuple[int, int]]] = []
    for run in np.split(unique_frames, splits):
        start, end = int(run[0]), int(run[-1])
        if end - start < minimal_length:
            continue

        data = df.loc[(df[frame_col] >= start) & (df[frame_col] <= end)]

        # For each (frame, group_membership), compute sorted tuple of member IDs
        members = (
            data.groupby([frame_col, "group_membership"])[id_col]
            .agg(_sorted_members)
            .reset_index(name="members")
        )

        # For each unique member-set, find contiguous frame runs
        for _, grp in members.groupby("members"):
            member_key: tuple[int, ...] = grp["members"].iloc[0]
            member_frames = np.sort(grp[frame_col].to_numpy(dtype=int))
            member_splits = np.flatnonzero(np.diff(member_frames) > 1) + 1
            for member_run in np.split(member_frames, member_splits):
                duration = int(member_run[-1]) - int(member_run[0])
                if duration >= minimal_length:
                    finalized.append(
                        (member_key, (int(member_run[0]), int(member_run[-1])))
                    )

    return finalized


def _get_events_info(
    df: pd.DataFrame,
    threshold_ev_duration: int = 1,
    *,
    frame_col: str = C.frame_col,
    id_col: str = C.id_col,
) -> pd.DataFrame:
    """Label rows with event IDs for detected fission-fusion events.

    Returns a DataFrame containing only the rows that belong to an event,
    with an added ``"event"`` column that records the integer event label.
    """
    events = _find_events(
        df, minimal_length=threshold_ev_duration, frame_col=frame_col, id_col=id_col
    )
    if not events:
        return pd.DataFrame(columns=list(df.columns) + ["event"])

    frames = df[frame_col].to_numpy()
    ids = df[id_col].to_numpy()
    event_labels = np.full(len(df), -1, dtype=int)

    for event_id, (member_ids, (start, end)) in enumerate(events):
        id_set = set(member_ids)
        mask = (frames >= start) & (frames <= end) & np.isin(ids, list(id_set))
        event_labels[mask] = event_id

    in_event = event_labels >= 0
    result = df.loc[in_event].copy()
    result.insert(loc=1, column="event", value=event_labels[in_event])
    return result.reset_index(drop=True)


_DISTANCE_CUTOFF_DESCRIPTION = (
    "The pairwise distance, in position units, below which two individuals are "
    "linked. A group is a connected component of those links."
)

_WINDOW_SIZE_DESCRIPTION = (
    "The sliding-window size for smoothing the pairwise distance matrix "
    "before thresholding. Must be an odd number."
)

_MIN_EVENT_DURATION_DESCRIPTION = (
    "The minimum span, last frame minus first, of a stable subgroup's "
    "contiguous run for it to be registered as an event. It affects only the "
    "event column, which is -1 outside an event. group_membership and "
    "group_size are not filtered by it."
)

# --- Feature class ---


@final
@register_feature
class FFGroups:
    """
    Per-sequence fission-fusion grouping metrics.

    Inputs: raw tracks (columns: x, y, id, frame/time, group, sequence).
    Outputs per (frame, id):
      - group_membership (component label)
      - group_size (size of that component)
      - event (event id from _get_events_info, -1 if not in an event)

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.ffgroups.FFGroups.Params`.
    """

    category = "per-frame"
    name = "ffgroups"
    version = "0.1"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "arena-blind"
    accepts_overlap = True
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "individual"
    follows_ids: bool = True
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(C.frame_col),
        Column(C.id_col),
        Column(C.x_col),
        Column(C.y_col),
    )
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column(C.frame_col),
            Column(C.id_col),
            Column("group_membership"),
            Column("group_size"),
            Column("event"),
            Column(C.seq_col),
            Column(C.group_col),
        ),
        conditional=kept(C.time_col),
    )

    class Inputs(TrackInputs):
        pass

    class Params(Params):
        distance_cutoff: Annotated[
            float,
            Declared(
                _DISTANCE_CUTOFF_DESCRIPTION,
                descriptive_name="Maximum linking distance",
            ),
        ] = Field(default=50.0, gt=0)
        window_size: Annotated[
            int,
            Declared(
                _WINDOW_SIZE_DESCRIPTION,
                unit="frames",
                descriptive_name="Window length",
            ),
        ] = Field(default=5, ge=1)
        min_event_duration: Annotated[
            int,
            Declared(
                _MIN_EVENT_DURATION_DESCRIPTION,
                unit="frames",
                descriptive_name="Minimum event duration",
            ),
        ] = Field(default=1, ge=1)

    def __init__(
        self,
        inputs: FFGroups.Inputs = Inputs(("tracks",)),
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)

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

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()

        p = self.params
        id_col = C.id_col
        x_col, y_col = C.x_col, C.y_col
        frame_col = C.frame_col
        time_col = C.time_col
        group_col, seq_col = C.group_col, C.seq_col
        distance_cutoff = p.distance_cutoff
        win = max(1, p.window_size)
        if np.mod(win, 2) == 0:
            raise ValueError("window_size must be an odd integer")

        min_event = p.min_event_duration

        # Basic ordering and bookkeeping
        try:
            df = df.sort_values(resolve_order_col(df)).reset_index(drop=True)
        except ValueError:
            pass

        frames = np.asarray(sorted(df[frame_col].dropna().unique()), dtype=int)
        ids = np.asarray(sorted(df[id_col].dropna().unique()))
        if frames.size == 0 or ids.size == 0:
            return pd.DataFrame()

        id_to_idx = {v: i for i, v in enumerate(ids)}
        T, N = len(frames), len(ids)
        frame_to_pos = {f: i for i, f in enumerate(frames)}

        # --- Vectorized pairwise distance tensor (T, N, N) ---
        # Clean data once instead of per-frame groupby
        df_clean = df[[frame_col, id_col, x_col, y_col]].copy()
        df_clean[[x_col, y_col]] = df_clean[[x_col, y_col]].replace(
            [np.inf, -np.inf], np.nan
        )
        df_clean = df_clean.dropna(subset=[id_col, x_col, y_col])
        df_clean = df_clean.drop_duplicates(subset=[frame_col, id_col], keep="last")

        # Build (T, N, 2) position tensor via direct index assignment
        fidx = df_clean[frame_col].map(frame_to_pos)
        iidx = df_clean[id_col].map(id_to_idx)
        valid = fidx.notna() & iidx.notna()
        fidx = fidx[valid].to_numpy(dtype=int)
        iidx = iidx[valid].to_numpy(dtype=int)
        x_vals = df_clean.loc[valid, x_col].to_numpy(dtype=np.float32)
        y_vals = df_clean.loc[valid, y_col].to_numpy(dtype=np.float32)

        pos = np.full((T, N, 2), np.nan, dtype=np.float32)
        pos[fidx, iidx, 0] = x_vals
        pos[fidx, iidx, 1] = y_vals

        # Pairwise Euclidean distances via broadcasting
        # diff shape: (T, N, N, 2); NaN positions propagate naturally
        diff = pos[:, :, np.newaxis, :] - pos[:, np.newaxis, :, :]
        pairwise = np.linalg.norm(diff, axis=-1).astype(np.float32)
        del diff

        # Self-distance -> NaN
        diag_idx = np.arange(N)
        pairwise[:, diag_idx, diag_idx] = np.nan

        # Smooth along time axis with centered window
        if win > 1 and T > 0:
            pad = win // 2
            pad_block = np.full((pad, N, N), np.nan, dtype=np.float32)
            padded = np.concatenate([pad_block, pairwise, pad_block], axis=0)
            if padded.shape[0] >= win:
                # windows shape: (T, N, N, win) when sliding along time axis only
                windows = sliding_window_view(padded, window_shape=win, axis=0)
                # The mean of each window's finite distances, in chunks to bound
                # peak memory. A window without one, such as every self-distance
                # on the diagonal, is NaN. Summing and counting here gives the
                # same values as `np.nanmean` without its "Mean of empty slice"
                # warning on each such window.
                chunk_size = 1000
                pairwise_smooth = np.empty((T, N, N), dtype=np.float32)
                for i in range(0, T, chunk_size):
                    end = min(i + chunk_size, T)
                    chunk = windows[i:end]
                    seen = ~np.isnan(chunk)
                    count = seen.sum(axis=-1)
                    total = np.where(seen, chunk, np.float32(0)).sum(axis=-1)
                    pairwise_smooth[i:end] = np.where(
                        count > 0, total / np.maximum(count, 1), np.nan
                    )
                del windows
            else:
                pairwise_smooth = pairwise
            del padded, pad_block
        else:
            pairwise_smooth = pairwise

        # Prepare input for _calculate_gmembership_numba: (T, N, N-1)
        mask = ~np.eye(N, dtype=bool)
        pwdf = pairwise_smooth[:, mask].reshape(T, N, N - 1)
        groupmembership = _calculate_gmembership_numba(pwdf, N, T, distance_cutoff)

        # Group sizes per frame/id
        gm = groupmembership.astype(np.int64, copy=False)
        if gm.size:
            max_label = int(gm.max(initial=0))
            counts = np.zeros((T, max_label + 1), dtype=np.int32)
            np.add.at(counts, (np.arange(T)[:, None], gm), 1)
            group_sizes = counts[np.arange(T)[:, None], gm]
        else:
            group_sizes = np.zeros_like(gm, dtype=np.int32)

        # Build base output
        out = pd.DataFrame(
            {
                frame_col: np.repeat(frames, N),
                id_col: np.tile(ids, T),
                "group_membership": groupmembership.reshape(-1),
                "group_size": group_sizes.reshape(-1),
            }
        )

        if time_col and time_col in df.columns:
            time_map = df.groupby(frame_col)[time_col].first()
            out[time_col] = out[frame_col].map(time_map)
        # Identity per frame, the way `time` above is already carried, rather
        # than one value read off row 0. Under overlap the frame spans the
        # neighbouring sequences, so row 0 belongs to the previous one and every
        # output row would carry its name. A frame belongs to exactly one
        # sequence, so mapping is exact in both cases.
        for column, fallback in ((seq_col, ""), (group_col, "")):
            if column in df.columns:
                out[column] = out[frame_col].map(df.groupby(frame_col)[column].first())
            else:
                out[column] = fallback

        # Event detection
        df_events = _get_events_info(
            out, min_event, frame_col=frame_col, id_col=id_col
        )[[frame_col, id_col, "event"]]
        out = out.merge(df_events, how="left", on=[frame_col, id_col])
        # to_numeric first: a run that detected no event leaves an object
        # column of all-NaN, and filling that inferred int64 by a downcast
        # pandas deprecated (GH#54261). Converting explicitly states the
        # intent -- event is an integer id, -1 meaning no event.
        out["event"] = pd.to_numeric(out["event"]).fillna(-1).astype(int)
        return out
