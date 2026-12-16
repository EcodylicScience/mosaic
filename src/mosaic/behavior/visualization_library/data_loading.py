"""Data loading functions for visualization.

This module contains functions for loading tracks and labels:
- tracks_run_id_of_runs: The tracks variant that drawn feature runs read
- load_tracks_and_labels: Load tracks + feature/model labels for a sequence
- load_ground_truth_labels: Load GT labels from labels/<kind>/
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Final, Optional, Tuple

import numpy as np
import pandas as pd

from mosaic.core.helpers import detect_label_format
from mosaic.core.label_intervals import refuse_segments_only
from mosaic.core.multi_label import refuse_multi_label
from mosaic.core.pipeline.index import (
    feature_index_path,
    feature_rows,
    has_feature_index,
    latest_feature_run_root,
)
from mosaic.core.pipeline.iteration import yield_sequences
from mosaic.core.pipeline.labels_index import labels_rows, select_label_variant_rows
from mosaic.core.pipeline.manifest import tracks_variants_read
from mosaic.core.pipeline.parquet_reader import read_distinct, read_footer
from mosaic.core.pipeline.tracks_index import tracks_rows
from mosaic.core.pipeline.types import META_COLS
from mosaic.core.scope import Scope

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset


_PREFERRED_LABEL_COLUMNS: Final = (
    "label_id",
    "label",
    "prediction",
    "predicted_label",
    "syllable",
    "cluster",
    "behavior",
    "state",
)

_PROBABILITY_PREFIX: Final = "prob_"


def pick_label_column(df: pd.DataFrame) -> Optional[str]:
    """Pick the column of a feature or model output that holds its labels.

    Args:
        df: The result's table.

    Returns:
        The first of the preferred names the table has. Without one, the first
        column that is not an identity column, ``time``, ``entity_level`` or a
        ``prob_`` probability. ``None`` when every column is one of those.
    """
    for col in _PREFERRED_LABEL_COLUMNS:
        if col in df.columns:
            return col
    for col in df.columns:
        if (
            col not in META_COLS
            and col != "entity_level"
            and not str(col).startswith(_PROBABILITY_PREFIX)
        ):
            return col
    return None


def _normalize_identity_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize identity columns to canonical id1/id2 when possible.
    """
    out = df.copy()
    if "id1" not in out.columns and "id" in out.columns:
        out["id1"] = out["id"]

    if "id1" in out.columns:
        out["id1"] = pd.to_numeric(out["id1"], errors="coerce")
    if "id2" in out.columns:
        out["id2"] = pd.to_numeric(out["id2"], errors="coerce")
    return out


def _feature_run_rows(
    ds: Dataset, feature_name: str, run_id: Optional[str]
) -> pd.DataFrame:
    """The index rows of one run of a feature.

    Args:
        ds: Loaded Dataset instance.
        feature_name: The feature's storage name.
        run_id: The run, or ``None`` for the latest finished run.

    Raises:
        FileNotFoundError: The feature has no index.
    """
    resolved_run_id = run_id
    if not resolved_run_id:
        resolved_run_id, _ = latest_feature_run_root(ds, feature_name)

    if not has_feature_index(ds, feature_name):
        raise FileNotFoundError(
            f"Missing feature index for '{feature_name}': "
            f"{feature_index_path(ds, feature_name)}"
        )
    return feature_rows(ds, feature_name, run_id=str(resolved_run_id))


def _feature_table_path(
    ds: Dataset,
    feature_name: str,
    run_id: Optional[str],
    group: str,
    sequence: str,
) -> Path:
    """The parquet of one entry of a feature run.

    Args:
        ds: Loaded Dataset instance.
        feature_name: The feature's storage name.
        run_id: The run, or ``None`` for the latest finished run.
        group, sequence: The entry.

    Raises:
        FileNotFoundError: The feature has no index, or the run has no row for
            the entry.
    """
    df_idx = _feature_run_rows(ds, feature_name, run_id)
    df_idx = df_idx[df_idx["sequence"].astype(str) == str(sequence)]
    if "group" in df_idx.columns:
        df_idx = df_idx[df_idx["group"].astype(str) == str(group)]

    if df_idx.empty:
        raise FileNotFoundError(
            f"No rows in feature index for '{feature_name}' run_id='{run_id}' "
            f"group='{group}' sequence='{sequence}'."
        )
    return ds.resolve_path(df_idx.iloc[0]["abs_path"])


def drawn_label_values(
    ds: Dataset,
    feature_name: str,
    run_id: Optional[str],
    rename: Optional[Callable[[object], object]] = None,
) -> list[Any]:
    """Every value that the overlay draws from one run of a feature.

    The values come from every entry the run's index holds, whatever entries an
    overlay over it is asked to draw, so they are a function of the run alone.

    Args:
        ds: Loaded Dataset instance.
        feature_name: The feature's storage name.
        run_id: The run, or ``None`` for the latest finished run.
        rename: Applied to each value, as the overlay renames its labels.

    Returns:
        The distinct values of the column :func:`pick_label_column` chooses in
        each entry's table, sorted.

    Raises:
        FileNotFoundError: The feature has no index.
    """
    found: set[Any] = set()
    for abs_path in _feature_run_rows(ds, feature_name, run_id)["abs_path"]:
        path = ds.resolve_path(abs_path)
        names = [column.name for column in read_footer(path).columns]
        column = pick_label_column(pd.DataFrame(columns=names))
        if column is None or "frame" not in names:
            continue
        (values,) = read_distinct(path, [column])
        found.update(rename(v) if rename else v for v in values if v is not None)
    try:
        return sorted(found)
    except TypeError:
        return sorted(found, key=str)


def tracks_run_id_of_runs(
    ds: Dataset,
    feature_runs: Dict[str, Optional[str]],
    tracks_run_id: Optional[str] = None,
) -> Optional[str]:
    """The tracks variant to draw: the one named, else the one the runs read.

    A dataset that holds two tracks variants of an entry has no default between
    them. Feature runs that are drawn over the tracks were computed from one,
    and drawing another would put their labels on the wrong individuals, so the
    variant they read is the one to draw.

    Args:
        ds: The dataset holding the runs.
        feature_runs: Mapping of feature storage names -> run_id. An unpinned
            run_id is the latest finished run.
        tracks_run_id: The variant the caller named, which is kept.

    Returns:
        *tracks_run_id* when given. Otherwise the one variant that the runs
        read, and ``None`` when they read none, several, or an unknown one.
    """
    if tracks_run_id is not None or not feature_runs:
        return tracks_run_id
    read = tracks_variants_read(ds, (), feature_runs.items())
    if read is None or len(read) != 1:
        return None
    return next(iter(read))


def load_tracks_and_labels(
    ds: Dataset,
    group: str,
    sequence: str,
    feature_runs: Dict[str, Optional[str]],
    tracks_run_id: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Load a single sequence's tracks plus per-frame labels from feature/model runs.

    Args:
        ds: Loaded Dataset instance.
        group, sequence: The scope to load.
        feature_runs: Mapping of feature/model storage names -> run_id.
            If run_id is None, the latest finished run is used.
        tracks_run_id: Which tracks variant to read. Required when the entry carries
            more than one -- a dataset tracked by both Ultralytics and T-Rex holds two,
            and there is no defensible default between two recipes, so leaving this
            ``None`` raises rather than guessing. ``""`` names the unlabelled tables
            explicitly. Same spelling as ``run_feature``/``build_manifest``.

    Returns:
        A tuple ``(tracks_df, labels)``. ``tracks_df`` is a DataFrame of the
        standard tracks for the requested (group, sequence). ``labels`` is a dict::

            {
              "per_id": {feature_name: {id_value: Series}},
              "per_pair": {feature_name: {(id1, id2): Series}},   # ordered pair
              "raw": {feature_name: DataFrame}  # full frame per feature for bespoke use
            }

        Series are indexed by frame and hold the chosen label column.
    """
    tracks_df = None
    for _, _, df in yield_sequences(
        ds, Scope(entries=[(group, sequence)]), run_id=tracks_run_id
    ):
        tracks_df = df
        break
    if tracks_df is None:
        # Two different problems, and they need two different answers. An
        # unconverted dataset reported as one missing sequence sends the user to
        # check a name rather than to run the conversion.
        if tracks_rows(ds).empty:
            raise FileNotFoundError(
                "tracks/index.csv is empty or absent; run conversion first "
                "(ds.convert_all_tracks())."
            )
        raise FileNotFoundError(
            f"No tracks found for group='{group}', sequence='{sequence}'."
        )

    per_id: dict[str, dict[Any, pd.Series]] = {}
    per_pair: dict[str, dict[Tuple[Any, Any], pd.Series]] = {}
    raw: dict[str, pd.DataFrame] = {}

    for feature_name, run_id in feature_runs.items():
        path = _feature_table_path(ds, feature_name, run_id, group, sequence)
        df_feat = pd.read_parquet(path)
        raw[feature_name] = df_feat

        label_col = pick_label_column(df_feat)
        if not label_col or "frame" not in df_feat.columns:
            continue  # nothing label-like to index

        df_norm = _normalize_identity_columns(df_feat)
        if "id1" in df_norm.columns:
            has_id1 = df_norm["id1"].notna()
            has_id2 = (
                df_norm["id2"].notna()
                if "id2" in df_norm.columns
                else pd.Series(False, index=df_norm.index)
            )

            # Per-pair rows (id1 + id2 present)
            pair_rows = df_norm[has_id1 & has_id2]
            if not pair_rows.empty:
                # The ordered pair, not the sorted one: a pair feature writes
                # one row per direction, and sorting here collapsed them onto one
                # key where the last row silently won. Consumers that can only
                # draw one thing per pair collapse deliberately instead.
                pairs = pair_rows[["id1", "id2"]].apply(
                    lambda row: (int(row["id1"]), int(row["id2"])),
                    axis=1,
                )
                pair_rows = pair_rows.assign(_pair=pairs)
                for pair, sub in pair_rows.groupby("_pair"):
                    series = sub.sort_values("frame").groupby("frame")[label_col].last()
                    per_pair.setdefault(feature_name, {})[pair] = series.sort_index()

            # Per-individual rows (id1 present, id2 missing)
            indiv_rows = df_norm[has_id1 & ~has_id2]
            if not indiv_rows.empty:
                for id_val, sub in indiv_rows.groupby("id1"):
                    id_key = int(id_val)
                    series = sub.sort_values("frame").groupby("frame")[label_col].last()
                    per_id.setdefault(feature_name, {})[id_key] = series.sort_index()

            # Global rows (no id1) stay under None
            global_rows = df_norm[~has_id1]
            if not global_rows.empty:
                series = (
                    global_rows.sort_values("frame").groupby("frame")[label_col].last()
                )
                per_id.setdefault(feature_name, {})[None] = series.sort_index()
        else:
            # No identity columns: global series
            series = df_norm.sort_values("frame").groupby("frame")[label_col].last()
            per_id.setdefault(feature_name, {})[None] = series.sort_index()

    labels = {"per_id": per_id, "per_pair": per_pair, "raw": raw}
    return tracks_df, labels


def load_ground_truth_labels(
    ds: Dataset,
    label_kind: str,
    group: str,
    sequence: str,
) -> pd.DataFrame:
    """
    Load per-frame ground-truth labels for a given kind/group/sequence.

    The entry's row is the one :func:`select_label_variant_rows` resolves over
    :func:`labels_rows`, so a dataset plays back the labels of a dataset it links
    and an entry with two variants raises as every other label reader does.

    Returns a DataFrame with columns:
        frame, label_id, label_name (if mapping provided in the npz).
        For individual_pair_v1 format, also includes id1, id2 columns.

    Raises:
        FileNotFoundError: No labels of *label_kind* exist, or none of the entry.
        SegmentsOnlyLabels: The file is ``segments_v1``, which holds no frames.
        MultiLabelRefused: The file is ``multi_label_v1``, which holds no single class
            per frame.
        ValueError: The entry has two variants in one dataset.
    """
    rows = labels_rows(ds, label_kind)
    if rows.empty:
        raise FileNotFoundError(f"No labels indexed for kind='{label_kind}'.")

    hits = select_label_variant_rows(
        rows[
            (rows["group"].astype(str) == str(group))
            & (rows["sequence"].astype(str) == str(sequence))
        ]
    )
    if hits.empty:
        raise FileNotFoundError(
            f"No GT labels for kind='{label_kind}' group='{group}' sequence='{sequence}'."
        )

    path = ds.resolve_path(str(hits.iloc[0]["abs_path"]))
    with np.load(path, allow_pickle=True) as payload:
        label_format = detect_label_format(payload)
        refuse_segments_only(label_format, path, "load_ground_truth_labels")
        refuse_multi_label(
            label_format,
            path,
            "load_ground_truth_labels",
            "The overlay draws one class per frame.",
        )
        label_ids = payload["labels"]
        if "frames" in payload.files:
            frames = payload["frames"]
        else:
            # Dense label format (e.g. calms21_behavior): one entry per frame,
            # implicitly indexed 0..N-1.
            frames = np.arange(len(label_ids), dtype=np.int64)
        label_id_list = payload.get("label_ids")
        label_name_list = payload.get("label_names")
        id_to_name: dict[int, str] = {}
        if label_id_list is not None and label_name_list is not None:
            for lid, name in zip(label_id_list, label_name_list):
                id_to_name[int(lid)] = str(name)
        label_names = [id_to_name.get(int(val), str(val)) for val in label_ids]

        result = {
            "frame": frames.astype(int, copy=False),
            "label_id": label_ids.astype(int, copy=False),
            "label_name": label_names,
        }

        # Include individual_ids for pair-aware labels (individual_pair_v1 format)
        if "individual_ids" in payload.files:
            individual_ids = np.asarray(payload["individual_ids"])
            if individual_ids.ndim == 1:
                individual_ids = individual_ids.reshape(-1, 2)
            result["id1"] = individual_ids[:, 0].astype(int, copy=False)
            result["id2"] = individual_ids[:, 1].astype(int, copy=False)

        return pd.DataFrame(result)


def demo_load_visual_inputs(
    ds, group: str, sequence: str, features: Dict[str, Optional[str]]
):
    """
    Small wrapper to quickly inspect what load_tracks_and_labels returns.
    Usage (notebook):
        tracks, labels = demo_load_visual_inputs(dataset, "G1", "S1",
                                                 {"temporal-stack": None,
                                                  "behavior-xgb-pred": "<run_id>"})
    """
    tracks, labels = load_tracks_and_labels(ds, group, sequence, features)
    print(f"Tracks shape: {tracks.shape}")
    for kind in ("per_id", "per_pair"):
        print(f"{kind}:")
        for feat, mapping in labels[kind].items():
            print(f"  {feat}: {len(mapping)} series")
    return tracks, labels
