"""What a run of a feature over several cameras adds to a run over inputs.

Such a feature has one :class:`~.types.views.CameraViews` field and implements
``apply_views`` (:class:`~.types.feature.AppliesViews`). It reads the table of
each camera of an entry and no ``inputs``.

A worker imports this module, so it imports no index module when it is loaded.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from mosaic.core.entry import Entry
from mosaic.core.json_value import JsonValue
from mosaic.core.params import Params

from .loading import EntryRowsMissing, named_pair_filter
from .parquet_reader import FooterColumn, ParquetUnreadable, empty_frame
from .refusal import Refusal
from .types.feature import AppliesViews
from .types.results import Result, is_reference
from .types.views import CameraViews, is_stand_in

if TYPE_CHECKING:
    import pandas as pd

    from mosaic.core.dataset import Dataset

    from .inventory.params import RunKey
    from .types import Feature

__all__ = [
    "VariantsBehind",
    "ViewMissing",
    "empty_view_tables",
    "entries_without_rows",
    "feature_references",
    "frame_camera",
    "inputs_beside_views",
    "is_view_edge",
    "missing_view_causes",
    "reads_no_entries",
    "unnamed_view",
    "unpinned_cameras",
    "variant_columns",
    "variants_behind",
    "view_camera",
    "views_fields",
    "views_of",
    "written_frame_camera",
    "views_refusals",
]

_VIEW_EDGE = "views["
"""How the ``where`` of a view's reference starts."""

_FRAME_CAMERA_PARAM = "_frame_camera_param"
"""The class attribute by which a feature names its param of the frame camera."""


class ViewMissing(Refusal, EntryRowsMissing):
    """An entry holds no rows for a camera that the views of a feature name.

    A :class:`~.loading.EntryRowsMissing`, so the run records it as the entry's
    loss and computes the other entries.
    """

    def __init__(
        self,
        entry_key: str,
        cameras: Sequence[str],
        causes: Mapping[str, str] | None = None,
    ) -> None:
        """Refuse the entry *entry_key*, which lacks a table of *cameras*.

        Args:
            entry_key: The entry's key.
            cameras: The cameras that the entry lacks.
            causes: By camera, why it has no table, as
                :func:`missing_view_causes` gives it. The message states these
                when each of *cameras* has one.
        """
        if causes is not None and all(camera in causes for camera in cameras):
            stated = "; ".join(causes[camera] for camera in cameras)
            message = (
                f"entry {entry_key!r}: {stated}. If this stays so, leave the entry "
                f"out of the scope of the step."
            )
        else:
            named = ", ".join(repr(camera) for camera in cameras)
            message = (
                f"entry {entry_key!r} holds no rows for camera {named}, which the "
                f"views name. Track or compute that camera for the entry, or leave "
                f"the entry out of the scope."
            )
        super().__init__(
            message,
            reason="view_missing",
            detail={"entry": entry_key, "cameras": [*cameras]},
        )


def views_fields(feature: Feature) -> list[tuple[str, CameraViews]]:
    """Each ``CameraViews`` field of *feature*'s params that holds a value."""
    params = feature.params
    found: list[tuple[str, CameraViews]] = []
    for field_name in type(params).model_fields:
        value: object = getattr(params, field_name)
        if isinstance(value, CameraViews):
            found.append((field_name, value))
    return found


def views_of(feature: Feature) -> CameraViews | None:
    """The views that *feature* reads, ``None`` for a feature without any.

    :func:`views_refusals` refuses a second field, so a run has at most one.
    """
    found = views_fields(feature)
    return found[0][1] if found else None


def _frame_camera_name(feature_class: type) -> str | None:
    """The params field in which *feature_class* states its frame camera."""
    name: object = getattr(feature_class, _FRAME_CAMERA_PARAM, None)
    return name if isinstance(name, str) else None


def frame_camera(feature: Feature) -> str | None:
    """The camera on whose frames *feature* writes its rows, ``None`` when unstated.

    A feature over views states it with a class attribute, ``_frame_camera_param``,
    which names the param that holds the camera.

    Raises:
        TypeError: The named param holds no text.
    """
    name = _frame_camera_name(type(feature))
    if name is None:
        return None
    camera: object = getattr(feature.params, name)
    if not isinstance(camera, str):
        message = f"{feature.name}: params.{name} names no camera"
        raise TypeError(message)
    return camera


def written_frame_camera(
    feature_class: type, params: Mapping[str, JsonValue]
) -> str | None:
    """The :func:`frame_camera` that *params* give *feature_class*, before it is built.

    A field that *params* leave out has the default of the params model. ``None``
    also where neither holds text.
    """
    name = _frame_camera_name(feature_class)
    if name is None:
        return None
    if name in params:
        camera: object = params[name]
    else:
        model: object = getattr(feature_class, "Params", None)
        if not (isinstance(model, type) and issubclass(model, Params)):
            return None
        camera = model.model_fields[name].get_default()
    return camera if isinstance(camera, str) else None


def reads_no_entries(feature: Feature) -> bool:
    """Whether *feature* reads neither inputs nor views, and so has no entries."""
    return feature.inputs.is_empty and views_of(feature) is None


def feature_references(feature: Feature) -> Iterator[tuple[str, Result[str]]]:
    """Each run reference of *feature*, with where it lives.

    The ``Result`` inputs as ``inputs[<i>]``, then the top-level params that are a
    ``Result`` as ``params.<field>``, then each view over a run as
    ``views[<camera>]`` in sorted camera order.
    """
    for position, item in enumerate(feature.inputs.root):
        # The other member of the union is the "tracks" literal.
        if isinstance(item, Result):
            yield f"inputs[{position}]", item
    params = feature.params
    for field_name in type(params).model_fields:
        value: object = getattr(params, field_name)
        if is_reference(value):
            yield f"params.{field_name}", value
    views = views_of(feature)
    if views is not None:
        for camera, view in views.ordered():
            if is_reference(view):
                yield f"{_VIEW_EDGE}{camera}]", view


def is_view_edge(where: str) -> bool:
    """Whether *where*, of :func:`feature_references`, names a view."""
    return where.startswith(_VIEW_EDGE)


def view_camera(where: str) -> str:
    """The camera of *where*, for which :func:`is_view_edge` holds."""
    return where.removeprefix(_VIEW_EDGE).removesuffix("]")


def unpinned_cameras(views: CameraViews) -> Iterator[tuple[str, Result[str]]]:
    """Each camera, in order, whose view is a run that names no run id.

    Such a view would be pinned to the latest run of its feature, which is the
    same run for every camera.
    """
    for camera, view in views.ordered():
        if isinstance(view, Result) and not view.run_id:
            yield camera, view


def unnamed_view(feature: Feature) -> tuple[str, str] | None:
    """The first view over a run that names no run id, as ``(where, message)``.

    ``None`` when every view names its run (:func:`unpinned_cameras`).
    """
    for field_name, views in views_fields(feature):
        for camera, view in unpinned_cameras(views):
            message = (
                f"view {camera!r} names feature {view.feature!r} and names no "
                f"run id. The latest run of the feature would be the same run "
                f"for every camera, so name the run of camera {camera!r}"
            )
            return f"params.{field_name}", message
    return None


def inputs_beside_views(name: str, field_name: str) -> str:
    """Why the feature *name*, with the views of *field_name*, takes no inputs."""
    return (
        f"{name} reads the cameras of {field_name!r}, so it takes no inputs beside them"
    )


def views_refusals(
    feature: Feature,
    *,
    tracks_run_id: str | None = None,
    overlap_frames: int = 0,
    filter_start_frame: int | None = None,
    filter_end_frame: int | None = None,
    filter_start_time: float | None = None,
    filter_end_time: float | None = None,
    stand_ins: bool = False,
) -> list[tuple[str, str]]:
    """Why *feature* cannot run over its views with these arguments.

    These are the checks of the feature and the arguments alone, which read no
    dataset.

    Args:
        feature: The feature, with its params and inputs.
        tracks_run_id: As :func:`~.run.run_feature` takes it, as are the
            arguments up to *filter_end_time*.
        overlap_frames: The frames of overlap.
        filter_start_frame: The first frame.
        filter_end_frame: The end frame.
        filter_start_time: The first time.
        filter_end_time: The end time.
        stand_ins: Whether a mapping that stands for cameras not known yet is no
            refusal. Validation reads a recipe without a dataset, and sets it.

    Returns:
        Each refusal as ``(where, message)``, where *where* names the field or the
        argument. Empty for a feature without views.
    """
    found = views_fields(feature)
    if not found:
        return []
    # Imported here, because labels_source imports the manifest, which imports
    # this module.
    from .labels_source import labels_sources, reads_revisions

    name = feature.name
    field_name = found[0][0]
    where = f"params.{field_name}"
    refusals: list[tuple[str, str]] = []
    if len(found) > 1:
        fields = ", ".join(repr(one) for one, _ in found)
        message = (
            f"{name} has the CameraViews fields {fields}, and a feature reads one "
            f"mapping of cameras"
        )
        refusals.append((where, message))
    if not isinstance(feature, AppliesViews):
        message = (
            f"{name} has the CameraViews field {field_name!r} and no apply_views to "
            f"read it with"
        )
        refusals.append((where, message))
    if not feature.inputs.is_empty:
        refusals.append(("inputs", inputs_beside_views(name, field_name)))
    if getattr(type(feature), "fits", False) is True:
        message = (
            f"{name} declares fits, and a feature over several cameras fits no model"
        )
        refusals.append((where, message))
    for one, value in found:
        if is_stand_in(value):
            if stand_ins:
                continue
            message = (
                f"{one!r} stands for cameras that are not known yet. Name a tracks "
                f"variant or a run for each camera"
            )
            refusals.append((f"params.{one}", message))
        elif set(value.root) == {"step", "cameras"} and value.root["cameras"] == "all":
            message = (
                f"{one!r} holds a recipe's reference that nothing resolved. Run the "
                f"recipe, or name a tracks variant or a run for each camera"
            )
            refusals.append((f"params.{one}", message))
    for source_field, source in labels_sources(feature):
        if reads_revisions(source):
            message = (
                f"{source_field!r} reads a revision of the behavior series, whose "
                f"links name one tracks variant, and {name} reads several cameras"
            )
            refusals.append((f"params.{source_field}", message))
    if tracks_run_id is not None:
        message = (
            f"tracks_run_id reaches a tracks input alone, and {name} reads the "
            f"cameras of {field_name!r}. Name the variants in the mapping"
        )
        refusals.append(("tracks_run_id", message))
    if named_pair_filter(feature.params) is not None:
        message = (
            f"pair_filter does not reach the tables of the cameras that {name} "
            f"reads. Filter in the step before"
        )
        refusals.append(("params.pair_filter", message))
    if overlap_frames > 0:
        message = (
            f"overlap_frames would be cut on each camera's own frames, so {name}, "
            f"which reads several cameras, refuses it"
        )
        refusals.append(("overlap_frames", message))
    filters = {
        "filter_start_frame": filter_start_frame,
        "filter_end_frame": filter_end_frame,
        "filter_start_time": filter_start_time,
        "filter_end_time": filter_end_time,
    }
    for argument, bound in filters.items():
        if bound is None:
            continue
        message = (
            f"{argument} would cut each camera's table on that camera's own frames "
            f"and times, so {name}, which reads several cameras, refuses it. Filter "
            f"in the step before, which writes the tables of the views, or in the "
            f"step after, which reads this run's output"
        )
        refusals.append((argument, message))
    return refusals


def variant_columns(ds: Dataset, variant: str) -> pd.DataFrame | None:
    """A frame of no rows with the columns of the tracks variant *variant*.

    The columns are the union over the tables of the variant that have rows, in
    the order in which they first appear over those tables sorted by group and
    sequence, and each has the type of the first of them that holds it. Only the
    footers of the tables are read. A table that is absent, or whose footer does
    not parse, gives no column.

    Returns:
        The frame, or ``None`` when no table of the variant has rows.
    """
    from .index_csv import index_records
    from .tracks_index import row_tables, select_variant_rows, tracks_rows

    records = sorted(
        index_records(select_variant_rows(tracks_rows(ds), variant)),
        key=lambda row: (row["group"], row["sequence"]),
    )
    columns: dict[str, FooterColumn] = {}
    holds_rows = False
    for table in row_tables(ds, records):
        if not table.is_file():
            continue
        try:
            footer = table.footer()
        except (ParquetUnreadable, ValueError):
            continue
        if footer.n_rows == 0:
            continue
        holds_rows = True
        for column in footer.columns:
            # pandas stores an index that is not a range as such a column.
            if not column.name.startswith("__index_level_"):
                _ = columns.setdefault(column.name, column)
    return empty_frame(tuple(columns.values())) if holds_rows else None


def _records_no_rows(ds: Dataset, row: Mapping[str, str]) -> bool:
    """Does the table of the tracks *row* have no rows?

    A blank ``n_rows`` cell is answered by the table's footer, ``False`` for a
    table that is absent or whose footer does not parse.
    """
    from .tracks_index import count_cell, row_table

    n_rows = count_cell(row.get("n_rows"))
    if n_rows is None:
        table = row_table(ds, row)
        if table is None:
            return False
        try:
            n_rows = table.footer().n_rows
        except ParquetUnreadable:
            return False
    return n_rows == 0


def _rows_by_entry(rows: pd.DataFrame, variant: str) -> dict[Entry, dict[str, str]]:
    """The row of each entry that the tracks *rows* hold of *variant*."""
    from .index_csv import index_records
    from .tracks_index import select_variant_rows

    return {
        (row["group"], row["sequence"]): row
        for row in index_records(select_variant_rows(rows, variant))
    }


def entries_without_rows(
    ds: Dataset, rows: pd.DataFrame, variant: str, entries: Iterable[Entry]
) -> set[Entry]:
    """The *entries* whose table of *variant* has no rows, by the tracks *rows*.

    A run gives such a table the columns of :func:`variant_columns`. An entry
    without a row of the variant is not listed.
    """
    by_entry = _rows_by_entry(rows, variant)
    return {
        entry
        for entry in entries
        if (row := by_entry.get(entry)) is not None and _records_no_rows(ds, row)
    }


def empty_view_tables(
    ds: Dataset,
    views: CameraViews,
    entries: Mapping[str, Entry],
    columns: dict[str, pd.DataFrame | None],
) -> dict[str, dict[str, pd.DataFrame | None]]:
    """The empty table of each camera of *entries* whose tracks table has no rows.

    Args:
        ds: The dataset.
        views: The views, all over tracks variants.
        entries: Each entry to compute, by its key.
        columns: What :func:`variant_columns` gave each variant so far. A variant
            that an entry asks for is read once and added.

    Returns:
        By entry key, the frame of each such camera, ``None`` for a camera whose
        variant has no table with rows. An entry without such a camera is not
        listed.
    """
    from .tracks_index import tracks_rows

    rows = tracks_rows(ds)
    found: dict[str, dict[str, pd.DataFrame | None]] = {}
    for camera, variant in views.ordered():
        if not isinstance(variant, str):
            continue
        without = entries_without_rows(ds, rows, variant, entries.values())
        for key, entry in entries.items():
            if entry not in without:
                continue
            if variant not in columns:
                columns[variant] = variant_columns(ds, variant)
            found.setdefault(key, {})[camera] = columns[variant]
    return found


@dataclass(frozen=True, slots=True)
class VariantsBehind:
    """The tracks variants that the data of one view was made from.

    Attributes:
        variants: The variants. A run over unlabeled tracks tables records none.
        unread: The runs on the way that have no ``params.json`` that names what
            they read, so that *variants* can be short of one.
    """

    variants: frozenset[str]
    unread: tuple[RunKey, ...]


def variants_behind(ds: Dataset, view: str | Result[str]) -> VariantsBehind:
    """The tracks variants behind *view*.

    A view over a variant has that variant. A view over a run has the variants
    that the run and the runs behind its data inputs read
    (``RunParams.input_runs``), in *ds* or in a dataset that *ds* links.
    """
    if isinstance(view, str):
        return VariantsBehind(frozenset({view}), unread=())
    from .inventory.params import RunParams, linked_run_params, upstream_runs

    variants: set[str] = set()
    unread: list[RunKey] = []
    for run, params in upstream_runs(
        ds,
        [(view.feature, str(view.run_id))],
        read_params=linked_run_params(ds),
        follow=RunParams.input_runs,
    ):
        if params is None or not params.records_resolutions:
            unread.append(run)
        else:
            variants.update(params.consumed_tracks_variants())
    return VariantsBehind(frozenset(variants), tuple(unread))


def _output_rows(ds: Dataset, view: Result[str]) -> dict[Entry, int | None]:
    """The row count that the index of the run of *view* records of each entry."""
    from .index import feature_rows
    from .index_csv import index_records
    from .tracks_index import count_cell

    rows = feature_rows(ds, view.feature, run_id=str(view.run_id))
    return {
        (row["group"], row["sequence"]): count_cell(row["n_rows"])
        for row in index_records(rows)
    }


def missing_view_causes(
    ds: Dataset,
    views: CameraViews,
    entries: Mapping[str, tuple[Entry, Sequence[int]]],
    empty_tables: Mapping[str, Mapping[str, pd.DataFrame | None]],
) -> dict[str, dict[str, str]]:
    """Why each camera that an entry of *entries* lacks has no table.

    An entry lacks the cameras at its missing positions. Without one it lacks,
    over variants, each camera whose empty table has no columns, and over runs
    each camera whose run records an output without rows, unless every camera's
    does. The tracks rows are read for an entry that lacks a camera alone.

    Over runs a camera lacks an output in one of three ways: its run holds no
    row of the entry, the row records no rows, or the row records an output
    whose file is gone. Over variants the file of a tracks row can be gone too.

    Args:
        ds: The dataset.
        views: The views.
        entries: By entry key, each entry to compute and the positions of the
            cameras, in sorted order, that hold no file of it.
        empty_tables: What :func:`empty_view_tables` gave, over variants.

    Returns:
        By entry key, the sentence of each camera that has one. A camera of a
        view over a variant whose table file is there and records rows has none.
    """
    cameras = views.ordered()
    outputs = {
        camera: _output_rows(ds, view)
        for camera, view in cameras
        if isinstance(view, Result)
    }
    lacking: dict[str, list[tuple[str, str | Result[str]]]] = {}
    for key, (entry, missing) in entries.items():
        if missing:
            lacking[key] = [cameras[position] for position in missing]
            continue
        carried = empty_tables.get(key, {})
        empty = [
            (camera, view)
            for camera, view in cameras
            if (camera in carried and carried[camera] is None)
            or (camera in outputs and outputs[camera].get(entry) == 0)
        ]
        # A run over views of runs writes nothing for an entry whose cameras all
        # have none, so no message is needed.
        if empty and not (outputs and len(empty) == len(cameras)):
            lacking[key] = empty
    if not lacking:
        return {}

    from .tracks_index import row_table, tracks_rows

    rows = tracks_rows(ds)
    behind = {camera: variants_behind(ds, view) for camera, view in cameras}
    # A run records labeled variants alone, so ``behind`` names no unlabeled table.
    unlabeled = _rows_by_entry(rows, "")
    held = {
        variant: _rows_by_entry(rows, variant)
        for walked in behind.values()
        for variant in walked.variants
    }
    found: dict[str, dict[str, str]] = {}
    for key, lacked in lacking.items():
        entry = entries[key][0]
        for camera, view in lacked:
            walked = behind[camera]
            cause = None
            if walked.variants and not walked.unread:
                tables = [
                    held[variant][entry]
                    for variant in walked.variants
                    if entry in held[variant]
                ]
                if tables or isinstance(view, str) or entry not in unlabeled:
                    cause = _tracks_cause(ds, camera, tables)
                if (
                    cause is None
                    and isinstance(view, str)
                    and any(row_table(ds, row) is None for row in tables)
                ):
                    cause = (
                        f"camera {camera!r} has a tracks row whose table file is gone"
                    )
            if cause is None and isinstance(view, Result):
                cause = _output_cause(
                    camera, outputs[camera], entry, bool(walked.unread)
                )
            if cause is not None:
                found.setdefault(key, {})[camera] = cause
    return found


def _output_cause(
    camera: str, outputs: Mapping[Entry, int | None], entry: Entry, unread: bool
) -> str:
    """Why the run of *camera* gives *entry* no table, from the rows of its *outputs*.

    Args:
        camera: The camera.
        outputs: What :func:`_output_rows` gave of the camera's run.
        entry: An entry that the camera lacks, or whose row records no rows.
        unread: As :attr:`VariantsBehind.unread`.
    """
    if entry in outputs and outputs[entry] != 0:
        # A row that records rows, or no count, leaves a camera missing only
        # when its file is gone.
        return (
            f"camera {camera!r} has lost its output: the run's index records the "
            f"entry and its file is gone, so compute the entry in that run again"
        )
    if unread or entry not in outputs:
        return (
            f"camera {camera!r} has no output: it was not computed, or its filters "
            f"kept no row"
        )
    return (
        f"camera {camera!r} has an output without rows: its run or a step before "
        f"it kept no row"
    )


def _tracks_cause(
    ds: Dataset, camera: str, rows: Sequence[Mapping[str, str]]
) -> str | None:
    """Why the tracks *rows* of one entry give *camera* no table, ``None`` if they do not."""
    if not rows:
        return (
            f"camera {camera!r} has no tracks table here: the tracker found no "
            f"animal, or the step that writes its variant has not run for this entry"
        )
    if all(_records_no_rows(ds, row) for row in rows):
        return f"camera {camera!r} saw no animal"
    return None
