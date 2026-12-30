"""``convert-tracks`` and ``convert-labels``: a dataset's conversions as recipe steps.

A recipe used to start from tracks and labels that something outside it had
already converted. These two ops make the conversion a step, so one request can
convert a dataset's raw sources and then compute on what it converted.

**Each op names one variant.** Its identity is the variant
:meth:`~mosaic.core.dataset.Dataset.track_conversion_variant` or
:meth:`~mosaic.core.dataset.Dataset.label_conversion_variant` mints from the
converter and its params. That minting reads no index for a tracks conversion or
for a label converter of frames, so a plan names the variant before the conversion
runs. A downstream ``tracks`` or ``labels`` reference then pins it.

A label converter of second-based events also names the tracks variant its labels
are placed on, and that variant is the step's ``tracks_run_id``. A plan gives the
step the variant that the one tracks step above it writes, and the step runs with
it, so the run places its labels on the variant the plan named. A plan with several
tracks steps above and no ``tracks_run_id`` leaves the identity unresolved. Without
a tracks step above it, the variant is read from the tracks index, over the entries
the label files name when the index holds several variants, which reads those files.

**A conversion reads the raw rows of its format that its converter selects.**
``convert-tracks`` takes a scope and converts the entries it names, whichever
raw file holds them, so a second import of one format converts only its own
files. An unset scope converts every entry of the format. Its ``groups`` and
``sequences`` select among the entries of the raw sources, so a dataset with no
media, or media for some of the entries, converts as the scope says. The scope
narrows the rows and is no part of the variant. ``convert-labels`` takes none: what it
converts is decided by its scan sources, which stay with the user, and by the
converter's selection under its params. The plan refuses a format that
``tracks_raw`` or ``labels_raw`` holds no row of, and a label selection of none.

**A file or sequence that fails is an ``entry_error`` and the attempt finishes
with the rest.** The run-log names each failure, the command reports the run as
``partial``, and a rerun converts only what is missing. A sequence of a file that
holds several fails alone, and the file's other sequences convert. A run in which
every file or sequence fails raises ``AllEntriesFailed``. A label entry that has no
tracks in the variant its labels are placed on is an ``entry_error`` too, and
raises ``AllEntriesFailed`` only when none was written or kept.

**``mosaic run`` asks ``convert-tracks`` for the names it did not find.** A file
that holds several sequences may hold a name that it turns out not to hold. Once
the files are read, the attempt then fails as ``not_found``, after the tables it
converted and their count are recorded. A pipeline step and a Python call do not
ask (:func:`~mosaic.core._scope_names.names_checked_after_conversion`).

**``convert-tracks`` converts its files at once** when the run has workers. A
worker converts and writes one file or one merged sequence, and this process
writes the index rows, so the tables and the index are those of one worker.
``convert-labels`` converts in turn: it refuses an entry key two files share
before it writes any label file.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Annotated, override

from pydantic import JsonValue, field_validator, model_validator

from mosaic.core._scope_names import check_converted_names
from mosaic.core.group_policy import GroupPolicy, group_policy
from mosaic.core.params import Declared, Params, has_fields
from mosaic.core.pipeline.job import JobContext
from mosaic.core.pipeline.ops import Op, OpIdentity, ScopeRefused, register_op
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.source_cells import TrackStorage

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline._utils import ResolvedScope

__all__ = [
    "ConvertLabelsOp",
    "ConvertLabelsParams",
    "ConvertTracksOp",
    "ConvertTracksParams",
]

_LEGACY_KEYS = frozenset({"fps_default"})
"""Keys a converter's overrides accept beyond its params model, as the dataset
reads them."""


def _unknown_keys(
    given: dict[str, JsonValue], fields: frozenset[str], refused: frozenset[str]
) -> list[str]:
    """The keys of *given* that name no field, sorted, plus those always refused."""
    return sorted(
        key for key in given if key in refused or key not in fields | _LEGACY_KEYS
    )


_SOURCE_FORMAT = (
    "The registered converter's src_format, such as 'calms21_npy'. One step "
    "converts one format and names one variant."
)
_TRACK_PARAMS = (
    "The converter's own params, such as fps. A key the converter does not "
    "declare is refused."
)
_MERGE = "Merge a sequence's several files into one table. Unset asks the converter."
_GROUP_FROM = (
    "Which group a converted entry is filed under: 'filename' (the scan's "
    "file-level group where it recorded one, else the group inside the file; "
    "the default) or 'infile' (the group inside the file). Any other value is "
    "refused."
)
_STORE = (
    "Whether the converted tracks tables are written. 'table' writes them. "
    "'source' writes none: each table is converted again from its raw files at "
    "each read, so the raw files must stay reachable. resample-tracks, "
    "assign-arenas, assign-identities and label conversions that place events "
    "by time need a stored table. 'source' keeps a table that is already stored "
    "and current, unless the run overwrites, and it refuses files that merge "
    "into one sequence and files that hold several sequences. Unset keeps what "
    "each entry has, and stores a new entry."
)
_LABEL_KIND = "The label kind to convert into, such as 'behavior'."
_LABEL_PARAMS = (
    "The label converter's own params, such as fps or group_from. A key the "
    "converter does not declare is refused."
)
_LABEL_TRACKS_RUN_ID = (
    "The tracks variant that a converter of second-based events, such as BORIS, "
    "places its labels on. The labels variant names it, so labels on resampled "
    "tracks are a variant of their own. Unset uses the one variant the entries "
    "resolve to, and refuses entries that resolve to different ones."
)


class ConvertTracksParams(Params):
    """Parameters for ``convert-tracks``.

    ``strict_schema`` travels inside ``params``, where the converter declares it
    and leaves it out of the variant's identity.
    """

    source_format: Annotated[
        str, Declared(_SOURCE_FORMAT, descriptive_name="Source file format")
    ]
    params: Annotated[
        dict[str, JsonValue],
        Declared(_TRACK_PARAMS, descriptive_name="Converter settings"),
    ] = {}
    merge_per_sequence: Annotated[
        bool | None, Declared(_MERGE, descriptive_name="Merge files per sequence")
    ] = None
    group_from: Annotated[
        GroupPolicy | None,
        Declared(_GROUP_FROM, descriptive_name="Source of group name"),
    ] = None
    store: Annotated[
        TrackStorage | None,
        Declared(_STORE, descriptive_name="Storage of tracks tables"),
    ] = None

    @field_validator("group_from", mode="before", check_fields=False)
    @classmethod
    def _refuse_another_policy(cls, value: object) -> GroupPolicy | None:
        """Refuse a policy other than ``infile`` and ``filename``; ``None`` is unset."""
        return None if value is None else group_policy(value)

    @model_validator(mode="after")
    def _converter_keys(self) -> ConvertTracksParams:
        """Refuse a ``params`` key that the chosen converter does not declare.

        A subclass without ``source_format`` or ``params`` returns without a
        verdict.
        """
        if not has_fields(self, "source_format", "params"):
            return self
        from mosaic.core.track_converter import get_track_converter

        converter = get_track_converter(self.source_format)
        fields = frozenset(type(converter).Params.model_fields)
        unknown = _unknown_keys(
            self.params, fields, frozenset({"params_by_format", "group", "sequence"})
        )
        if unknown:
            msg = (
                f"params names {unknown}, which the {self.source_format!r} "
                f"converter does not declare. It declares {sorted(fields)}."
            )
            raise ValueError(msg)
        return self


@register_op
class ConvertTracksOp(Op[ConvertTracksParams]):
    """Convert one format's raw tracks into a tracks variant.

    Its progress counts the raw files of the format, and ``entries_written``
    counts the entries they produce, those it found current included. A scope
    narrows it to the entries it names.
    """

    kind = "convert-tracks"
    category = "convert"
    domain = "tracking"
    version = "0.1"
    writes_tracks = True
    scope_takes = "any"
    scope_camera = "refuses"
    scope_dependent = False
    entries_from_sources = True
    parallelizable = True
    Params = ConvertTracksParams

    def target(self, params: ConvertTracksParams, scope: ResolvedScope) -> str:
        return params.source_format

    def plan_identity(
        self,
        ds: Dataset,
        params: ConvertTracksParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        """The variant this conversion writes, minted from its params alone."""
        variant = ds.track_conversion_variant(params.source_format, params.params)
        return OpIdentity(run_id=variant, tracks_variant=variant)

    def run(
        self,
        ds: Dataset,
        params: ConvertTracksParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        from mosaic.core.pipeline.tracks_index import tracks_index_path

        identity = self.plan_identity(ds, params, scope)
        ctx.set_run_id(identity.run_id)

        convert = partial(
            ds.convert_all_tracks,
            params=dict(params.params),
            overwrite=overwrite,
            merge_per_sequence=params.merge_per_sequence,
            group_from=params.group_from,
            store=params.store,
            source_format=params.source_format,
            scope=None if scope.selector.is_unset else scope.selector,
            progress=ctx.report_progress,
            cancel_check=ctx.check_cancel,
            on_failure=ctx.entry_failed,
            parallel=ctx.parallel,
            on_resources=ctx.resources,
            execution_id=ctx.execution_id,
            on_entry_rowed=ctx.entry_rowed,
            after_commit=ctx.after_commit,
            on_expected=lambda entries, corrections: ctx.state_entries(
                entries,
                [
                    (tracks_index_path(ds), variant)
                    for variant in (identity.run_id, *corrections)
                ],
                owed={
                    (tracks_index_path(ds), variant): covered
                    for variant, covered in corrections.items()
                },
            ),
        )
        check_names = partial(
            check_converted_names,
            ds,
            source_format=params.source_format,
            group_from=params.group_from,
        )
        try:
            outcome = convert()
        except ScopeRefused:
            # A scope of names that no file holds selects nothing. They are
            # reported as not found, where a caller asked for that.
            check_names()
            raise
        # No ``tracks_variant`` event: it records the variants an attempt read,
        # and a conversion reads raw files. The variant it wrote is its run id.
        # ``converted`` counts the entries written or found current, so
        # ``entries_written`` is coverage, as it is for a feature run. A call that
        # wrote nothing, failed nothing and found a table for every entry of a
        # non-empty source is a cache hit. ``failed`` counts raw files and the failed
        # sequences of a file that holds several.
        ctx.entries_written(outcome.converted)
        check_names(failed=outcome.failed)
        if (
            outcome.converted > 0
            and outcome.converted - outcome.current == 0
            and outcome.failed == 0
        ):
            ctx.cache_hit()
        if outcome.lost_everything:
            msg = (
                f"every raw file or sequence of format {params.source_format!r} "
                f"failed to convert ({outcome.failed}). Variant "
                f"{identity.tracks_variant} has no entry. The run-log names each "
                "one."
            )
            raise AllEntriesFailed(msg)
        return identity.run_id


class ConvertLabelsParams(Params):
    """Parameters for ``convert-labels``."""

    kind: Annotated[str, Declared(_LABEL_KIND, descriptive_name="Label kind")] = (
        "behavior"
    )
    source_format: Annotated[
        str, Declared(_SOURCE_FORMAT, descriptive_name="Source file format")
    ]
    params: Annotated[
        dict[str, JsonValue],
        Declared(_LABEL_PARAMS, descriptive_name="Converter settings"),
    ] = {}
    tracks_run_id: Annotated[
        str | None,
        Declared(_LABEL_TRACKS_RUN_ID, descriptive_name="Tracks variant to use"),
    ] = None

    @field_validator("kind", check_fields=False)
    @classmethod
    def _lower_kind(cls, value: str) -> str:
        """The kind as the label root spells it, which is lower case."""
        return value.lower()

    @model_validator(mode="after")
    def _converter_keys(self) -> ConvertLabelsParams:
        """Refuse a ``params`` key that the chosen label converter does not declare.

        A subclass without ``source_format``, ``kind`` or ``params`` returns
        without a verdict.
        """
        if not has_fields(self, "source_format", "kind", "params"):
            return self
        from mosaic.core.label_converter import get_label_converter

        converter = get_label_converter(self.source_format, self.kind)
        fields = frozenset(type(converter).Params.model_fields)
        unknown = _unknown_keys(
            self.params,
            fields,
            frozenset({"params_by_format", "group", "sequence", "source_format"}),
        )
        if unknown:
            msg = (
                f"params names {unknown}, which the {self.source_format!r} "
                f"label converter does not declare. It declares {sorted(fields)}."
            )
            raise ValueError(msg)
        return self


@register_op
class ConvertLabelsOp(Op[ConvertLabelsParams]):
    """Convert one format's raw labels into a labels variant of one kind.

    Its progress counts the raw files of the format, and ``entries_written``
    counts the entries they produce.
    """

    kind = "convert-labels"
    category = "convert"
    domain = "tracking"
    version = "0.1"
    writes_tracks = False
    writes_labels = True
    scope_takes = "none"
    scope_camera = "refuses"
    scope_dependent = False
    Params = ConvertLabelsParams
    tracks_reference = "tracks_run_id"

    @override
    def opens_tracks_files(self, params: ConvertLabelsParams) -> bool:
        """Whether the converter places its labels on the entry's tracks."""
        from mosaic.core.label_converter import (
            ClockedLabelConverter,
            get_label_converter,
        )

        converter = get_label_converter(params.source_format, params.kind)
        return isinstance(converter, ClockedLabelConverter)

    def target(self, params: ConvertLabelsParams, scope: ResolvedScope) -> str:
        return f"{params.kind}/{params.source_format}"

    def plan_identity(
        self,
        ds: Dataset,
        params: ConvertLabelsParams,
        scope: ResolvedScope,
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        """The labels variant this conversion writes, minted from its params."""
        variant = ds.label_conversion_variant(
            params.kind,
            params.source_format,
            params.params,
            tracks_run_id=params.tracks_run_id,
        )
        return OpIdentity(run_id=variant, labels_variant=variant)

    def run(
        self,
        ds: Dataset,
        params: ConvertLabelsParams,
        scope: ResolvedScope,
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        from mosaic.core.pipeline.labels_index import labels_index_path

        identity = self.plan_identity(ds, params, scope)
        ctx.set_run_id(identity.run_id)

        outcome = ds.convert_all_labels(
            kind=params.kind,
            overwrite=overwrite,
            params=dict(params.params),
            source_format=params.source_format,
            tracks_run_id=params.tracks_run_id,
            progress=ctx.report_progress,
            cancel_check=ctx.check_cancel,
            on_failure=ctx.entry_failed,
            on_entry_rowed=ctx.entry_rowed,
            on_expected=lambda entries: ctx.state_entries(
                entries,
                [(labels_index_path(ds, params.kind), identity.run_id)],
            ),
        )
        ctx.entries_written(outcome.written + outcome.skipped)
        if outcome.lost_everything:
            msg = (
                f"every entry of the {params.source_format!r} labels has no tracks "
                f"in the variant they are placed on ({len(outcome.failed_entries)} "
                "entries), so variant "
                f"{identity.labels_variant} has none. The run-log names each entry."
            )
            raise AllEntriesFailed(msg)
        return identity.run_id
