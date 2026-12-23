"""
AttentionTarget -- per-frame attention target and group-membership label.

Consumes PairFacing output. For each ``(id, frame)``, picks the facing target
with the smallest ``angle_diff_deg`` (NaN if no target satisfies the facing
thresholds), then optionally labels the focal-target relationship against a
generic ``id -> group`` mapping.

The result is **individual-level**, not pair-level: one row per focal per frame,
with the target as a nullable measurement rather than a second identity. A row
with no facing target has no second individual to name, so the target cannot be
a join key -- which is what ``emits = "pair"`` would have promised.

This generalizes the in_pair/out_pair attention metric of BeesInADish,
developed with Valerie Kuklovsky, University of Konstanz (see NOTICE):
for the petri-dish experiment the group map encodes scent role
(scented_1, scented_2 -> "scented"; unscented_1, unscented_2 -> "unscented"),
so attention_type "in_group" corresponds to her "in_pair" and "out_group" to
her "out_pair". The feature is experiment-agnostic -- any id->group mapping
works.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, ClassVar, final

import pandas as pd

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
    Inputs,
    InputStream,
    Result,
)
from mosaic.core.params import Declared, Params
from mosaic.core.spaces import TRACK_SPACES, TrackSpace

from .helpers import ensure_columns, with_source_time
from .registry import register_feature

_ID_GROUP_MAP_DESCRIPTION = (
    "Maps each individual id, as a string, to a group label. Unset, "
    "focal_group and target_group are always NA and attention_type is "
    "none (no facing target) or unknown (a target was picked but its "
    "group label is missing)."
)


def _id_key(value) -> str | None:
    """Normalize an id to the canonical str key used in id_group_map lookups.

    Floats that are whole numbers (e.g. 2.0 from a NaN-upcast merge column)
    map to "2", not "2.0".
    """
    if value is None or pd.isna(value):
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


@final
@register_feature
class AttentionTarget:
    """
    Per-frame attention target with group-membership labeling.

    Output columns (one row per (id, frame)):
      - frame
      - id                               (the focal)
      - attention_target_id              (NA if no facing target)
      - attention_target_angle_diff_deg  (NA if no facing target)
      - focal_group                      (NA if id_group_map is None or id absent)
      - target_group                     (NA if no facing target / id absent)
      - attention_type ∈ {"in_group", "out_group", "none", "unknown"}
            "none"    -- no target met the facing thresholds
            "unknown" -- a target was picked but at least one group label is
                         missing from id_group_map
            otherwise compares focal_group vs target_group

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.attention_target.AttentionTarget.Params`.
    """

    category = "per-frame"
    name = "attention-target"
    version = "0.3"
    parallelizable = True
    scope_dependent = False
    temporal_reach = 0  # picks a target within a frame
    relates: RelatesLevel = "arena-blind"
    accepts_overlap = False  # computes within a frame, so gains nothing
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "individual"
    follows_ids: bool = False
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    requires: ClassVar[tuple[Requirement, ...]] = (
        Column(C.frame_col),
        Column("id1"),
        Column("id2"),
        Column("angle_diff_deg"),
        Column("is_facing"),
    )
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column(C.frame_col),
            Column(C.id_col),
            Column("attention_target_id"),
            Column("attention_target_angle_diff_deg"),
            Column("focal_group"),
            Column("target_group"),
            Column("attention_type"),
        ),
        conditional=kept(C.time_col, C.group_col, C.seq_col),
    )

    class Inputs(Inputs[Result]):
        pass

    class Params(Params):
        id_group_map: Annotated[
            dict[str, str] | None,
            Declared(
                _ID_GROUP_MAP_DESCRIPTION, descriptive_name="Group of each individual"
            ),
        ] = None

    def __init__(
        self,
        inputs: AttentionTarget.Inputs = Inputs(
            (Result(feature="pair-facing__from__tracks"),)
        ),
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
        return with_source_time(self._rows(df), df)

    def _rows(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return self._empty_output()

        ensure_columns(
            df,
            [C.frame_col, "id1", "id2", "angle_diff_deg", "is_facing"],
        )

        # Restrict to facing candidates; for each (focal, frame) pick the one
        # with smallest angle_diff_deg.
        facing = df[df["is_facing"].astype(bool)]
        if not facing.empty:
            idx = facing.groupby(["id1", C.frame_col])["angle_diff_deg"].idxmin()
            picked = facing.loc[
                idx, ["id1", C.frame_col, "id2", "angle_diff_deg"]
            ].rename(
                columns={
                    "id1": C.id_col,
                    "id2": "attention_target_id",
                    "angle_diff_deg": "attention_target_angle_diff_deg",
                }
            )
        else:
            picked = pd.DataFrame(
                columns=[
                    C.id_col,
                    C.frame_col,
                    "attention_target_id",
                    "attention_target_angle_diff_deg",
                ]
            )

        # Outer-join onto the full (id, frame) grid so frames without a facing
        # target appear with NA target.
        full_index = (
            df[["id1", C.frame_col]]
            .drop_duplicates()
            .rename(columns={"id1": C.id_col})
            .reset_index(drop=True)
        )
        out = full_index.merge(picked, on=[C.id_col, C.frame_col], how="left")

        # Group labels. Normalize ids to canonical string keys -- the left-join
        # may upcast attention_target_id to float (NaN-bearing), so str(2.0)
        # would otherwise fail to match a dict keyed on "2".
        group_map = self.params.id_group_map
        if group_map:
            out["focal_group"] = out[C.id_col].map(lambda i: group_map.get(_id_key(i)))
            out["target_group"] = out["attention_target_id"].map(
                lambda i: group_map.get(_id_key(i))
            )
        else:
            out["focal_group"] = pd.NA
            out["target_group"] = pd.NA

        def _attention_type(row):
            if pd.isna(row["attention_target_id"]):
                return "none"
            fg = row["focal_group"]
            tg = row["target_group"]
            if pd.isna(fg) or pd.isna(tg):
                return "unknown"
            return "in_group" if fg == tg else "out_group"

        out["attention_type"] = out.apply(_attention_type, axis=1)

        for col in (C.group_col, C.seq_col):
            if col in df.columns:
                out[col] = df[col].iloc[0]

        cols = [
            C.frame_col,
            C.id_col,
            "attention_target_id",
            "attention_target_angle_diff_deg",
            "focal_group",
            "target_group",
            "attention_type",
        ]
        extra = [c for c in out.columns if c not in cols]
        return (
            out[cols + extra]
            .sort_values([C.id_col, C.frame_col])
            .reset_index(drop=True)
        )

    def _empty_output(self) -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                C.frame_col,
                C.id_col,
                "attention_target_id",
                "attention_target_angle_diff_deg",
                "focal_group",
                "target_group",
                "attention_type",
            ]
        )
