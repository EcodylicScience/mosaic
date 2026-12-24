"""Refuse a scope that names what the dataset does not hold.

A run over a misspelled entry computes the others and reports nothing, so a
command checks the names a caller wrote out before anything runs or is recorded.
An entry, a group or a sequence is held when the dataset may name it
(:meth:`~mosaic.core.dataset.Dataset.nameable_entries`) or a linked dataset may,
which includes what a scan lists before any conversion, or when the media index
writes it, as it writes a nameless entry that media resolution names by a file
stem. A file that names no
sequence lists its entries only when it is converted, so a command whose own
conversion can still read such a file does not refuse a name the file may hold.
A promoted correction is converted too, so a conversion command also holds the
entries its corrections name (:func:`corrected_entries`).

Python callers of :class:`~mosaic.core.scope.Scope` are not checked.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import TYPE_CHECKING, ClassVar, Final

from mosaic.core.entry import Entry, entry_token
from mosaic.core.group_policy import group_policy
from mosaic.core.pipeline.error_kind import ClassifiedError, ErrorKind
from mosaic.core.scope import Scope

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.json_value import JsonValue
    from mosaic.core.pipeline.graph.conversion_remainder import UnnamedFiles
    from mosaic.core.pipeline.graph.model import Recipe

__all__ = [
    "UnknownScopeNames",
    "conversion_run_files",
    "corrected_entries",
    "not_in_dataset_message",
    "pending_conversion_files",
    "refuse_unknown_names",
]

_SHOWN: Final = 5

_CONVERSION_KIND: Final = "convert-tracks"

_LINKED_ENTRY_KINDS: Final = (
    "tracks",
    "features",
    "labels",
    "label-series",
    "frames",
)

_COMMA_ADVICE: Final = (
    "A name holds a comma, and each is given on its own: give several by "
    "repeating the option, or name a saved selection with @NAME."
)


class UnknownScopeNames(ClassifiedError, ValueError):
    """A scope that names entries, groups or sequences the dataset lacks.

    Attributes:
        missing: The names not held, under ``entries``, ``groups`` or
            ``sequences``. Empty when each name is held and no entry is in both
            a named group and a named sequence.
        selection: The saved selection the scope came from, or ``""``.
        step: The step whose scope it is, or ``""`` for the whole command.
    """

    error_kind: ClassVar[ErrorKind] = "not_found"

    def __init__(
        self,
        message: str,
        *,
        missing: dict[str, list[str]],
        selection: str = "",
        step: str = "",
    ) -> None:
        subject = [f"Step {step!r}"] if step else []
        if selection:
            subject.append(f"selection {selection!r}")
        if subject:
            named = ", ".join(subject)
            message = f"{named[0].upper()}{named[1:]}: {message}"
        super().__init__(message)
        self.missing: dict[str, list[str]] = missing
        self.selection: str = selection
        self.step: str = step

    def error_step(self) -> str | None:
        """Return the step whose scope holds the names, if it is a step's."""
        return self.step or None

    def error_detail(self) -> dict[str, JsonValue]:
        """Return up to five of the names of each kind, and the selection."""
        detail: dict[str, JsonValue] = {
            kind: [*names[:_SHOWN]] for kind, names in self.missing.items()
        }
        if self.selection:
            detail["selection"] = self.selection
        return detail


def not_in_dataset_message(ds: Dataset, missing: dict[str, list[str]]) -> str:
    """Return the sentence that names what the dataset lacks.

    Args:
        ds: The dataset, read for the note on scanned files that name no sequence.
        missing: The names by kind: ``entries``, ``groups`` or ``sequences``.

    Returns:
        One sentence per kind naming up to five, then the note and, where a name
        holds a comma, how to give several names.
    """
    sentences: list[str] = []
    for kind, names in missing.items():
        shown = ", ".join(names[:_SHOWN])
        left = len(names) - _SHOWN
        more = f" and {left} more" if left > 0 else ""
        sentences.append(
            f"{len(names)} of the {kind} are not in the dataset: {shown}{more}."
        )
    note = ds.unnamed_raw_files_note()
    if note:
        sentences.append(f"{note}.")
    if any("," in name for names in missing.values() for name in names):
        sentences.append(_COMMA_ADVICE)
    return " ".join(sentences)


def pending_conversion_files(ds: Dataset, recipe: Recipe) -> list[UnnamedFiles] | None:
    """Return the files naming no sequence that *recipe* has yet to convert.

    ``None`` when a conversion step's params do not build, so that the plan,
    which reports that problem, is not preceded by a refusal of a name.
    """
    from mosaic.core.pipeline.convert_ops import ConvertTracksParams
    from mosaic.core.pipeline.graph.conversion_remainder import conversion_remainder
    from mosaic.core.pipeline.graph.model import OpStepSpec

    found: list[UnnamedFiles] = []
    for step in recipe.steps:
        if not isinstance(step, OpStepSpec) or step.kind != _CONVERSION_KIND:
            continue
        try:
            params = ConvertTracksParams.model_validate(step.params)
            variant = ds.track_conversion_variant(params.source_format, params.params)
        except ValueError:
            return None
        found.append(conversion_remainder(ds, params, variant).files)
    return found


def _unnamed_formats(ds: Dataset) -> list[str]:
    """The formats of the raw rows of a dataset that holds a file naming no sequence."""
    if not ds.unnamed_raw_track_files():
        return []
    # Imported here: they load pandas, which the contract's imports must not.
    from mosaic.core.helpers import text_cell
    from mosaic.core.pipeline.tracks_raw_index import load_tracks_raw_index_frame

    rows = load_tracks_raw_index_frame(ds.get_root("tracks_raw") / "index.csv")
    return sorted({text_cell(cell) for cell in rows["src_format"]})


def conversion_run_files(
    ds: Dataset, source_format: str | None, group_from: str | None
) -> list[UnnamedFiles] | None:
    """Return the files naming no sequence that a tracks conversion reads.

    A run reads every file its scope can select, converted before or not.

    Args:
        ds: The dataset. Read only.
        source_format: The one format the run converts, or ``None`` for every
            format of the raw index.
        group_from: The run's group policy, ``None`` for the default.

    Returns:
        The files by format, or ``None`` when *group_from* names no policy,
        which the run reports.
    """
    from mosaic.core.pipeline.graph.conversion_remainder import UnnamedFiles

    try:
        _ = group_policy(group_from)
    except ValueError:
        return None
    formats = _unnamed_formats(ds) if source_format is None else [source_format]
    found: list[UnnamedFiles] = []
    for name in formats:
        sources = ds.track_conversion_sources(name)
        found.append(
            UnnamedFiles(
                source_format=name,
                group_from=group_from,
                groups={
                    ("", str(file)): sources.file_groups[file] for file in sources.files
                },
            )
        )
    return found


def corrected_entries(ds: Dataset, source_format: str | None) -> set[Entry]:
    """Return the entries that the promoted corrections of the raw index name.

    A tracks conversion converts them, while
    :meth:`~mosaic.core.dataset.Dataset.nameable_entries` leaves them out.

    Args:
        ds: The dataset. Read only.
        source_format: The one format the run converts, or ``None`` for every
            format of the raw index.
    """
    if not ds.has_root("tracks_raw"):
        return set()
    index = ds.get_root("tracks_raw") / "index.csv"
    if not index.exists():
        return set()
    # Imported here: they load pandas, which the contract's imports must not.
    from mosaic.core.dataset import raw_row_cells
    from mosaic.core.helpers import text_cell
    from mosaic.core.pipeline.promotion import correction_revision
    from mosaic.core.pipeline.tracks_raw_index import load_tracks_raw_index_frame

    return {
        raw_row_cells(row)
        for _, row in load_tracks_raw_index_frame(index).iterrows()
        if correction_revision(str(row["abs_path"]))
        and (source_format is None or text_cell(row["src_format"]) == source_format)
    }


def _linked_entries(ds: Dataset) -> set[Entry]:
    """The entries of the datasets whose derived data *ds* reads through a link."""
    linked = {
        found.link_id: found.dataset
        for kind in _LINKED_ENTRY_KINDS
        for found in ds.lookup_order(kind)[1:]
    }
    return {entry for other in linked.values() for entry in other.nameable_entries()}


def _missing(
    scope: Scope,
    held: set[Entry],
    pending: Sequence[UnnamedFiles],
    assumed_groups: Collection[str],
) -> tuple[dict[str, list[str]], bool]:
    """The names of *scope* that neither *held* nor *pending* has, and whether
    the scope selects nothing at all."""

    def addable(selector: Scope) -> bool:
        return any(files.selected(selector) for files in pending)

    assumed = set(assumed_groups)

    missing: dict[str, list[str]] = {}
    pairs = scope.entry_pairs
    if pairs is not None:
        lacking = [
            entry_token(group, sequence) if group else f":{sequence}"
            for group, sequence in sorted(pairs - held)
            if group not in assumed and not addable(Scope(entries=[(group, sequence)]))
        ]
        if lacking:
            missing["entries"] = lacking
        return missing, False
    groups = {group for group, _ in held} | assumed
    sequences = {sequence for _, sequence in held}
    lacking_groups = [
        group
        for group in scope.groups or ()
        if group not in groups and not addable(Scope(groups=[group]))
    ]
    lacking_sequences = [
        sequence
        for sequence in scope.sequences or ()
        if sequence not in sequences and not addable(Scope(sequences=[sequence]))
    ]
    if lacking_groups:
        missing["groups"] = lacking_groups
    if lacking_sequences:
        missing["sequences"] = lacking_sequences
    named = bool(scope.groups) or bool(scope.sequences)
    empty = (
        named
        and not addable(scope)
        and assumed.isdisjoint(scope.groups or ())
        and not any(map(scope.selecting(), held))
    )
    return missing, empty


def refuse_unknown_names(
    ds: Dataset,
    scope: Scope | None,
    *,
    pending: Sequence[UnnamedFiles] = (),
    assumed: Collection[Entry] = (),
    assumed_groups: Collection[str] = (),
    selection: str = "",
    step: str = "",
) -> None:
    """Raise when *scope* names an entry, group or sequence that *ds* lacks.

    A scope naming groups and sequences that no entry is in together is refused
    too. An unset scope and an empty list name nothing and pass.

    Args:
        ds: The dataset. Read only.
        scope: The scope as the caller wrote it out, or ``None``.
        pending: The files naming no sequence that the command can still convert.
        assumed: Entries to take as held, which the caller knows to be named
            elsewhere.
        assumed_groups: Groups that a plan is asked to treat as added, whose names
            and entries are taken as held.
        selection: The saved selection *scope* came from, or ``""``.
        step: The step whose scope it is, or ``""``.

    Raises:
        UnknownScopeNames: A name is not held.
    """
    if scope is None or scope.is_unset:
        return
    # Imported here: it loads pandas, which the contract's imports must not.
    from mosaic.core.pipeline.entry_keys import media_index_entries

    held = ds.nameable_entries() | media_index_entries(ds) | set(assumed)
    missing, empty = _missing(scope, held, pending, assumed_groups)
    if missing or empty:
        held |= _linked_entries(ds)
        missing, empty = _missing(scope, held, pending, assumed_groups)
    if not missing and not empty:
        return
    if missing:
        message = not_in_dataset_message(ds, missing)
    else:
        groups = ", ".join((scope.groups or [])[:_SHOWN])
        sequences = ", ".join((scope.sequences or [])[:_SHOWN])
        message = (
            f"The scope selects no entry of the dataset: no entry of the dataset "
            f"is in the groups {groups} with the sequences {sequences}."
        )
    raise UnknownScopeNames(message, missing=missing, selection=selection, step=step)
