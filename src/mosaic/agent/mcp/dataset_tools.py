"""The parts of ``manage_dataset`` that need no dataset: paths, fields, refusals.

A path an agent names is resolved, symbolic links and ``..`` included, and must
lie inside one of the roots the operator allowed. The source fields are mapped
onto :class:`~mosaic.core.source_fields.SourceFields`, the builder the CLI's
``sources add`` uses too. The manifest itself is written only through the
``Dataset`` methods that take its lock; nothing here touches ``splits``.

Imports the standard library, the error envelope and the tool contract only.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.core.json_value import JsonValue
from mosaic.core.pipeline.error_envelope import ErrorEnvelope

from .spec import ConfirmationFinding, ManageDatasetInput

if TYPE_CHECKING:
    from mosaic.core.source_fields import SourceFields

__all__ = [
    "OUTSIDE_ROOTS",
    "ROOTS_NOT_CONFIGURED",
    "PathRefused",
    "confined_file",
    "confined_path",
    "create_findings",
    "missing_field",
    "refuse_escaping_globs",
    "replace_findings",
    "source_fields_of",
    "source_findings",
]

OUTSIDE_ROOTS: Final = "outside_roots"
"""The ``reason`` of a path outside the roots the operator allowed."""

ROOTS_NOT_CONFIGURED: Final = "roots_not_configured"
"""The ``reason`` of an action whose roots the operator did not configure."""

_ROOTS_HELP: Final = {
    "dataset_roots": "create a dataset",
    "source_roots": "declare a source",
    "recipe_roots": "read a recipe file",
}


class PathRefused(Exception):
    """A path that the operator's roots do not allow, as its envelope."""

    def __init__(self, envelope: ErrorEnvelope) -> None:
        super().__init__(envelope.message)
        self.envelope: ErrorEnvelope = envelope


def confined_path(given: str, roots: Sequence[Path], setting: str) -> Path:
    """Return *given* resolved, when it lies inside one of *roots*.

    Args:
        given: The path as the call named it. Relative to the first root when
            it is relative.
        roots: The allowed roots, already resolved.
        setting: The configuration key that lists *roots*, for the message.

    Raises:
        PathRefused: There are no roots, or the resolved path is outside them.
    """
    return _confined(given, ((setting, roots),), _ROOTS_HELP[setting])


def confined_file(
    given: str, settings: Sequence[tuple[str, Sequence[Path]]], purpose: str
) -> Path:
    """Return the file *given* names, when it lies inside the roots of any setting.

    Args:
        given: The path as the call named it. A relative path is looked up
            under the first root of each setting in turn, and the first file
            found is returned. When none exists, the path is taken under the
            first root of the first setting that has one, so the caller reports
            a missing file there.
        settings: Each configuration key with its roots, already resolved, in
            the order a relative path is tried.
        purpose: What the roots allow, for the message: "read a tags file".

    Raises:
        PathRefused: No setting has a root, or the resolved path is outside them.
    """
    return _confined(given, settings, purpose)


def _confined(
    given: str, settings: Sequence[tuple[str, Sequence[Path]]], purpose: str
) -> Path:
    names = " or ".join(setting for setting, _ in settings)
    roots = [root for _, listed in settings for root in listed]
    if not roots:
        raise PathRefused(
            ErrorEnvelope(
                kind="unavailable",
                reason=ROOTS_NOT_CONFIGURED,
                message=(
                    f"this server lets no tool {purpose}: its operator "
                    f"lists the directories that allow it under {names} in the "
                    "server's configuration. Report this to the user."
                ),
                detail={"setting": names},
            )
        )
    from mosaic.user_paths import user_path

    candidate = user_path(given)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        starts = [listed[0] for _, listed in settings if listed]
        options = [(start / candidate).resolve() for start in starts]
        found = next((option for option in options if option.is_file()), None)
        resolved = options[0] if found is None else found
    if any(resolved == root or resolved.is_relative_to(root) for root in roots):
        return resolved
    detail: dict[str, JsonValue] = {"path": given, "resolved": str(resolved)}
    detail.update(
        {setting: [str(root) for root in listed] for setting, listed in settings}
    )
    raise PathRefused(
        ErrorEnvelope(
            kind="invalid",
            reason=OUTSIDE_ROOTS,
            message=(
                f"{given!r} resolves to {str(resolved)!r}, outside the {names} "
                f"this server allows: {', '.join(str(root) for root in roots)}"
            ),
            detail=detail,
        )
    )


def refuse_escaping_globs(args: ManageDatasetInput) -> None:
    """Refuse a glob that could match outside the source's path.

    A glob is walked from the path, and ``..`` or an absolute glob would reach
    files beside it, outside the roots the path was confined to.

    Raises:
        PathRefused: A pattern is absolute or has a ``..`` part.
    """
    for pattern in [*(args.patterns or ()), *(args.files or ())]:
        parts = pattern.replace("\\", "/").split("/")
        if pattern.startswith(("/", "\\", "~")) or ".." in parts:
            raise PathRefused(
                ErrorEnvelope(
                    kind="invalid",
                    reason=OUTSIDE_ROOTS,
                    message=(
                        f"{pattern!r} could match files outside the source's path; "
                        "a pattern or file is relative to path and has no '..'"
                    ),
                    detail={"pattern": pattern},
                )
            )


def missing_field(action: str, field: str) -> ErrorEnvelope:
    """Refuse an action called without a field it needs."""
    return ErrorEnvelope(
        kind="invalid",
        reason="field_required",
        message=f"manage_dataset {action} needs {field}",
        detail={"action": action, "field": field},
    )


def source_fields_of(args: ManageDatasetInput, path: Path) -> SourceFields:
    """The source that *args* describe, at the confined *path*."""
    from mosaic.core.source_fields import SourceFields

    assert args.kind is not None
    return SourceFields(
        kind=args.kind,
        path=str(path),
        id=args.source_id,
        files=tuple(args.files or ()),
        recursive=args.recursive,
        extensions=None if args.extensions is None else tuple(args.extensions),
        patterns=None if args.patterns is None else tuple(args.patterns),
        exclude_patterns=(
            None if args.exclude_patterns is None else tuple(args.exclude_patterns)
        ),
        src_format=args.src_format,
        multi_sequences_per_file=args.multi_sequences_per_file,
        group_from=args.group_from,
        group_pattern=args.group_pattern,
        group_path_pattern=args.group_path_pattern,
        sequence_path_pattern=args.sequence_path_pattern,
        divide_frames=args.divide_frames,
        recording_identity=args.recording_by,
        recording_name=args.recording_name,
        entry_pattern=args.entry_pattern,
        camera_sets=(
            None
            if args.camera_sets is None
            else tuple(tuple(serials) for serials in args.camera_sets)
        ),
        clock=args.clock,
    )


def create_findings(name: str, path: Path) -> list[ConfirmationFinding]:
    """What a ``create`` call asks the user to confirm."""
    return [
        ConfirmationFinding(
            "create_dataset", f"creates the dataset {name!r} at {str(path)!r}"
        )
    ]


def source_findings(
    action: str, kind: str, source_id: str, path: str | None
) -> list[ConfirmationFinding]:
    """What an ``add_source`` or ``remove_source`` call asks the user to confirm."""
    if action == "add_source":
        message = f"declares the {kind} source {source_id!r} reading {path!r}"
    else:
        message = (
            f"removes the {kind} source {source_id!r}; the files it indexed stay "
            "indexed"
        )
    return [ConfirmationFinding("add_source", message)]


def replace_findings(path: Path) -> list[ConfirmationFinding]:
    """What an ``import_sequence_tags`` call with ``replace`` asks the user to confirm."""
    message = f"removes the sequence tags that {path.name!r} does not name"
    return [ConfirmationFinding("replace_sequence_tags", message)]
