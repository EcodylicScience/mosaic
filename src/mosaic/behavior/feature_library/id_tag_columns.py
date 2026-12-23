from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, ClassVar, final

import numpy as np
import pandas as pd
from pydantic import Field

from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.pipeline.id_tags import IdTagsUnreadable, read_id_tags
from mosaic.core.pipeline.column_contract import (
    Column,
    ParamColumn,
    Provides,
    Requirement,
    kept,
)
from mosaic.core.pipeline.types import COLUMNS as C
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.types import (
    DependencyLookup,
    InputStream,
    LabelsSource,
    TrackInputs,
    path_lookup,
)
from mosaic.core.spaces import TRACK_SPACES, TrackSpace
from mosaic.core.params import Declared, Params

from .helpers import entry_identity, identity_columns
from .registry import register_feature

_LABELS_DESCRIPTION = (
    "The label dependency to load. Its kind is kept in sync with "
    "label_kind, which overwrites it when the two differ."
)

_LABEL_KIND_DESCRIPTION = (
    "The labels/<kind> subdirectory read for dependency resolution. "
    "Overwrites labels.kind at construction when the two differ."
)

_FIELDS_DESCRIPTION = (
    "Which label fields to attach as columns. Unset, every field found in any "
    "labels file is attached, so every entry carries the same columns. A "
    "file's sequence metadata (its meta__ arrays) is not a field and is never "
    "attached."
)

_FIELD_RENAMES_DESCRIPTION = (
    "A mapping from a label field's original name to its output column "
    "name. Unset, every field keeps its original name."
)


@final
@register_feature
class IdTagColumns:
    """Attach per-id label fields from labels/<label_kind> to each frame.

    The fields are merged via Inputs() and used as categories (e.g.,
    focal/nonfocal).

    Outputs per row (same granularity as input tracks/feature):
      frame/time/id/group/sequence + one column per requested label field.

    An entry without a labels file, and an id its file does not name, get a null
    in each field column. A labels file that cannot be read fails the run and names
    the file. The run's identifier covers the content of the label files it reads.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.id_tag_columns.IdTagColumns.Params`.
    """

    category = "tag"
    name = "id-tag-columns"
    version = "0.1"
    parallelizable = True
    scope_dependent = False
    relates: RelatesLevel = "none"
    accepts_overlap = False  # computes within a frame, so gains nothing
    consumed_roots: tuple[str, ...] = ()
    emits: EmitsLevel = "individual"
    follows_ids: bool = True
    track_spaces: ClassVar[frozenset[TrackSpace]] = frozenset(TRACK_SPACES)
    requires: ClassVar[tuple[Requirement, ...]] = ()
    # ``fields=None`` attaches every field in the labels file, and only the data
    # names those columns. An empty list attaches none.
    provides: ClassVar[Provides] = Provides(
        adds=(
            Column(C.group_col),
            Column(C.seq_col),
            Column(C.id_col),
            ParamColumn("fields", renamed_by="field_renames", unset="unknown"),
        ),
        conditional=kept(C.frame_col, C.time_col),
    )

    class Inputs(TrackInputs):
        pass

    class Params(Params):
        labels: Annotated[
            LabelsSource,
            Declared(_LABELS_DESCRIPTION, descriptive_name="Labels to use"),
        ] = Field(default_factory=lambda: LabelsSource(kind="id_tags"))
        label_kind: Annotated[
            str,
            Declared(
                _LABEL_KIND_DESCRIPTION,
                examples=["behavior", "id_tags"],
                descriptive_name="Label kind",
            ),
        ] = "id_tags"
        fields: Annotated[
            list[str] | None,
            Declared(_FIELDS_DESCRIPTION, descriptive_name="Fields to add as columns"),
        ] = None
        field_renames: Annotated[
            dict[str, str] | None,
            Declared(_FIELD_RENAMES_DESCRIPTION, descriptive_name="New column names"),
        ] = None

    def __init__(
        self,
        inputs: IdTagColumns.Inputs = Inputs(("tracks",)),
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        # Sync labels.kind with label_kind so _resolve_dependencies finds the right dir
        if self.params.label_kind != self.params.labels.kind:
            self.params.labels = LabelsSource(kind=self.params.label_kind)
        self._labels: dict[tuple[str, str], dict[object, dict[str, object]]] = {}
        self._fields: list[str] = []

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._labels = {}
        labels_lookup = path_lookup(dependency_lookups.get("labels", {}))
        for (group, sequence), path in labels_lookup.items():
            if not path.exists():
                continue
            if path.suffix == ".npz":
                self._labels[(group, sequence)] = read_id_tags(path).tags
            elif path.suffix == ".json":
                self._labels[(group, sequence)] = _read_json_labels(path)
        self._fields = sorted(
            {
                name
                for per_id in self._labels.values()
                for tags in per_id.values()
                for name in tags
            }
        )
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame()

        group_val, sequence_val = entry_identity(df)
        labels = self._labels.get((group_val, sequence_val), {})

        fields = self.params.fields
        if fields is None:
            fields = self._fields
        rename_map = self.params.field_renames or {}

        out = identity_columns(df)

        ids_series = out[C.id_col]
        for field in fields:
            col_name = rename_map.get(field, field)
            out[col_name] = ids_series.map(
                lambda i, f=field: labels.get(i, {}).get(f, np.nan)
            )

        return out


def _read_json_labels(path: Path) -> dict[object, dict[str, object]]:
    """The per-id tags of a JSON labels file.

    Raises:
        IdTagsUnreadable: The file is not JSON or holds no ``labels`` object.
    """
    try:
        raw = json.loads(path.read_text())
        labels = raw.get("labels", {})
    except (OSError, ValueError, AttributeError) as error:
        message = f"cannot read the id tags of {path}: {error}"
        raise IdTagsUnreadable(message) from error
    return labels
