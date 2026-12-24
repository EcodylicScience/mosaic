"""Converting a pixel table into physical units, as a recorded step.

Tracks are pixels everywhere, because a pixel is what the camera measured and a
centimetre is a pixel plus a claim about the world. A table that holds only
pixels cannot be wrong about that claim.

The scale comes from one of two places. An explicit ``cm_per_pixel`` is hashed,
so two scales passed that way are two addressable results. Without it, the scale
is read from the media row of the video it describes. It is a property of the
camera and the rig, so the row read is that of the camera of the entry's tracks,
directly or behind a feature input. Where the tracks name no one camera, every camera
of the entry must record one scale. A named camera that the media no longer lists
for the entry is refused. A dataset that mixes rigs records a different value per row.
That scale enters no run identifier. Each row records the scale its entry read in
``consumed_media_scale``, and a run compares it with the scale the media records now
as it compares a composition. After
:meth:`~mosaic.core.dataset.Dataset.set_media_calibration` changes or clears the
scale of a sequence, the next run of that feature, a recipe rerun and the inventory
find that entry drifted under its unchanged run id. The run recomputes that entry
alone, and an entry whose calibration is cleared is refused as an uncalibrated one
is. A feature that reads this output carries the cell in the part of its inputs
composition, so it recomputes that entry once this run has, under its own run
identifier, and the inventory reports it drifted from then on. A row written before
the cell existed gains it, and recomputes once, only when ``run_feature`` or
``mosaic run`` is called on this feature directly: a recipe rerun and the inventory
read such a row as current, because they do not import the feature, so a later
recalibration stays invisible to a run served only through a recipe.

**Uncalibrated refuses.** A dataset that has not been told its scale cannot be
given one by default. ``1.0`` is a scale, and assuming it would reproduce the
failure this arrangement exists to remove.

**Converting in place is a mode, and it does not move the invariant.** The claim
is about *tracks*, the tables under ``tracks/``, which this feature does not
write and which stay in pixels in either mode. This feature's output is a derived
table, in the unit it computed. Over a centimetre input, ``speed-angvel``
reports cm/s. ``mode="convert"`` makes the derived table *track-shaped* as well.
A track feature can then consume it, and a pipeline can run downstream of the
conversion. The table is addressed by its run identifier like any other output,
and the pixel original stays on disk, unmodified, one input away.

**A converted table says it is in centimeters.** ``mode="convert"`` defines
``output_track_space``, so ``run_feature`` records ``plane_cm`` as the space of the
output, and a feature that reads the table is refused when it computes in pixels
only. A run stored before the record keeps the space of its input.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Annotated, ClassVar, Literal, Self, final

import pandas as pd
from pydantic import Field, model_validator

from mosaic.core.length_columns import LENGTH_NAMES, LENGTH_PREFIXES, scalable_columns
from mosaic.core.pipeline.feature_levels import RelatesLevel
from mosaic.core.pipeline.column_contract import (
    META_KEPT,
    AnyOf,
    Column,
    Conditional,
    ParamColumn,
    ParamIs,
    Prefix,
    Provides,
    Requirement,
    When,
)
from mosaic.core.pipeline.types import COLUMNS as C
from mosaic.core.pipeline.types import (
    NON_PAYLOAD_COLS,
    DependencyLookup,
    Inputs,
    InputStream,
    Result,
    TrackInput,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.params import Declared, Params

from .media_scale import entry_cm_per_pixel
from .registry import register_feature

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry
    from mosaic.core.pipeline._utils import ResolvedScope
    from mosaic.core.spaces import TrackSpace

_CM_PER_PIXEL_DESCRIPTION = (
    "Override the dataset's recorded scale. A value that is not "
    "positive raises when the feature runs. Unset, the scale is read "
    "from the media index for the sequence being processed."
)

_MODE_DESCRIPTION = (
    "derive emits only the scaled columns, each under its own name plus "
    "suffix, alongside the metadata. convert returns the whole table with "
    "every length column converted in place, under its own name."
)

_SUFFIX_DESCRIPTION = (
    "Appended to each scaled column's name in derive mode. Names nothing "
    "in convert mode, which refuses a non-default value."
)

_COLUMNS_DESCRIPTION = (
    "Replace the length-bearing classifier with exactly these columns, "
    "scaling every one whether or not it is length-bearing. A name "
    "absent from the table raises. In convert mode, naming a subset "
    "leaves the unnamed length columns in pixels inside a table whose "
    "other lengths are centimeters."
)

LENGTH_COLUMNS: tuple[Requirement, ...] = (
    ParamColumn("columns"),
    When(
        AnyOf(
            (
                *(Column(name) for name in sorted(LENGTH_NAMES)),
                *(Prefix(prefix) for prefix in LENGTH_PREFIXES),
            )
        ),
        (ParamIs("columns", negated=True),),
    ),
)
"""The columns to scale: every one that ``columns`` names, else one length column.

Shared with ``scale-to-bl``, which scales the same columns by another unit.
"""


@final
@register_feature
class ScaleToCm:
    """Convert every length-bearing column into centimeters.

    Outputs one row per input row. **Two modes, and they are exclusive rather
    than composable.** ``"derive"`` (the default) emits *only* the scaled
    columns, each under its own name plus a suffix, alongside the metadata: the
    source table remains the authority on what was measured, and this run is the
    authority on what it means in centimetres. ``"convert"`` returns the whole
    table with every length column converted **in place, under its own name**, so
    the result is a track-shaped table in centimetres that a track feature can be
    chained onto.

    Emitting both at once -- ``X`` in pixels beside ``X_cm`` -- is the one thing
    neither mode does. That is one table holding two coordinate systems with
    nothing recording which column is which, which is the failure this whole
    module exists to remove.

    Field documentation is on
    :class:`~mosaic.behavior.feature_library.scale_to_cm.ScaleToCm.Params`.
    """

    category = "per-frame"
    name = "scale-to-cm"
    # 0.2: the length classifier gained the six fields TREx reports as lengths
    # and lost ``midline_length``, which TREx never scales. That changes what a
    # *default-params* run emits, and ``scalable_columns`` is a module function
    # rather than a Params field, so no digest can see it. The version is the
    # only mechanism that can. ``mode`` is hashed and needed no bump of its own.
    #
    # 0.3: the classifier gained the carried length names (``pos_x_wma``,
    # ``pos_y_wma``, ``travelled_dist_diff``, ``arena_center_x``,
    # ``arena_center_y`` and ``tracker_body_length``). A default-params run emits
    # more columns, and no digest sees a module set, so the version is the only
    # mechanism that can.
    version = "0.3"
    parallelizable = True
    scope_dependent = False
    temporal_reach = 0  # multiplies each row by a scale
    relates: RelatesLevel = "none"
    accepts_overlap = (
        False  # resolves one entry's calibration, and refuses a multi-entry frame
    )
    consumed_roots: tuple[str, ...] = ("media_raw",)
    emits: EmitsLevel = "individual"
    follows_ids: bool = False
    # ``apply`` reads the group and sequence to find the calibration, unless
    # ``cm_per_pixel`` is set. ``columns`` needs every column it names, and unset
    # it is met by one length column.
    requires: ClassVar[tuple[Requirement, ...]] = (
        *(
            When(Column(name), (ParamIs("cm_per_pixel", negated=True),))
            for name in (C.group_col, C.seq_col)
        ),
        *LENGTH_COLUMNS,
    )
    # ``derive`` writes ``<column><suffix>`` per scaled column beside the
    # identity columns. ``convert`` returns its input with the scaled columns
    # replaced, the bookkeeping columns included. A declared output cannot test
    # the value of ``mode``. In both modes each scaled column begins with the
    # name of the input column it scales.
    provides: ClassVar[Provides] = Provides(
        conditional=(
            *META_KEPT,
            *(
                Conditional(Column(name))
                for name in sorted(NON_PAYLOAD_COLS - C.meta_set())
            ),
        ),
        payload_families=True,
    )

    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(Params):
        focus_parameters: ClassVar[tuple[str, ...]] = ("cm_per_pixel",)

        cm_per_pixel: Annotated[
            float | None,
            Declared(
                _CM_PER_PIXEL_DESCRIPTION,
                unit="cm/px",
                descriptive_name="Spatial scale",
            ),
        ] = None
        mode: Annotated[
            Literal["derive", "convert"],
            Declared(_MODE_DESCRIPTION, descriptive_name="Output table type"),
        ] = "derive"
        suffix: Annotated[
            str,
            Declared(_SUFFIX_DESCRIPTION, descriptive_name="Suffix for scaled columns"),
        ] = "_cm"
        columns: Annotated[
            Annotated[list[str], Field(min_length=1)] | None,
            Declared(_COLUMNS_DESCRIPTION, descriptive_name="Columns to use"),
        ] = None

        @model_validator(mode="after")
        def _a_suffix_names_nothing_in_convert_mode(self) -> Self:
            """Refuse a suffix that would enter the identity and name no column.

            ``suffix`` is hashed. In ``convert`` mode it renames nothing, so two
            spellings would mint two run identifiers for one byte-identical
            table -- the same hole a throughput knob in the digest opens, and
            cheaper to close here than to document.
            """
            if self.mode == "convert" and self.suffix != "_cm":
                raise ValueError(
                    "scale-to-cm: mode='convert' converts every length column "
                    f"in place and renames none, so suffix={self.suffix!r} "
                    "names no column while still entering the run identity -- "
                    "two identifiers for one table. Drop it."
                )
            return self

    def __init__(
        self,
        inputs: ScaleToCm.Inputs = Inputs(("tracks",)),
        params: dict[str, object] | None = None,
    ):
        self.inputs = inputs
        self.params = self.Params.from_overrides(params)
        self._ds: Dataset | None = None
        self._tracks_cameras: Mapping[Entry, str] = {}

    def bind_dataset(self, ds: Dataset) -> None:
        """Called by ``run_feature`` before any apply, and in each worker."""
        self._ds = ds

    def set_tracks_cameras(self, by_entry: Mapping[Entry, str]) -> None:
        """Called by ``run_feature``, with the camera of the tracks behind an entry."""
        self._tracks_cameras = by_entry

    def output_track_space(self) -> TrackSpace | None:
        """``plane_cm`` in ``convert`` mode, whose output holds centimeters in place."""
        return "plane_cm" if self.params.mode == "convert" else None

    def reads_media_scale(self, scope: ResolvedScope) -> bool:
        """Whether this run reads each entry's scale from the media index."""
        return self.params.cm_per_pixel is None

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
        names = [str(name) for name in df.columns]
        wanted = p.columns if p.columns is not None else scalable_columns(names)
        missing = sorted(set(wanted) - set(names))
        if missing:
            raise ValueError(
                f"{self.name}: asked to scale {missing}, which this table does not "
                "carry."
            )
        if not wanted:
            raise ValueError(
                f"{self.name}: this table carries no length-bearing column, so there "
                "is nothing to convert. Pass columns= to name them explicitly."
            )

        scale = self._scale_for(df)

        if p.mode == "convert":
            # In place, under the same names, with every other column carried
            # through: the output is a track-shaped table in centimetres, which
            # is what a track feature downstream can consume. Column order is
            # the input's, so a reader matching a column by shape rather than by
            # name -- a border-distance column, say -- sees the same first match.
            out = df.copy()
            for name in wanted:
                out[name] = df[name] * scale
            return out

        out = pd.DataFrame(
            {f"{name}{p.suffix}": df[name] * scale for name in wanted},
            index=df.index,
        )
        meta = C.meta_set() & set(names)
        return out.join(df[sorted(meta)])

    def _scale_for(self, df: pd.DataFrame) -> float:
        """The centimetres-per-pixel to apply to this entry.

        An explicit parameter wins, because a caller who states a scale has said
        something the dataset does not know. Otherwise it comes from the media
        rows for this sequence, which is where a calibration belongs: those of
        the camera of the sequence's tracks.
        """
        p = self.params
        if p.cm_per_pixel is not None:
            if not p.cm_per_pixel > 0.0:
                raise ValueError(
                    f"{self.name}: cm_per_pixel={p.cm_per_pixel} is not a usable scale."
                )
            return float(p.cm_per_pixel)

        return entry_cm_per_pixel(
            self._ds,
            df,
            feature=self.name,
            override="cm_per_pixel=",
            tracks_cameras=self._tracks_cameras,
        )
