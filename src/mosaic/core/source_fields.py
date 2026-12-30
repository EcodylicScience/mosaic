"""A scan source built from the fields a person or an agent gives, checked once.

``mosaic sources add`` and the MCP's ``manage_dataset`` both declare a source
from loose fields: a kind, a path, an id, a file list, globs and the options of
one kind. :func:`scan_source_from_fields` turns them into the manifest's model
with the same refusals for both, so the two cannot drift.

Imports :mod:`mosaic.core.manifest`, :mod:`mosaic.core.strict_model`, pydantic and
the standard library only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePath
from typing import TYPE_CHECKING

from pydantic import ValidationError

from .strict_model import located, terse
from .manifest import (
    AnyScanSource,
    LabelsScanSource,
    MediaScanSource,
    SourceKind,
    TracksScanSource,
)

if TYPE_CHECKING:
    from .media.store_division import RecordingIdentity

__all__ = ["SourceFields", "SourceFieldsInvalid", "scan_source_from_fields"]


class SourceFieldsInvalid(ValueError):
    """Fields that do not describe one scan source."""


@dataclass(frozen=True, slots=True)
class SourceFields:
    """The fields of one scan source, as given.

    ``None`` leaves a field to the model's default. Each attribute is the
    source field of the same name (``MediaScanSource``, ``TracksScanSource``,
    ``LabelsScanSource``), except:

    Attributes:
        kind: Which raw root the source feeds.
        path: Where the files are.
        id: The source's handle. ``None`` takes the directory's name.
        files: Paths relative to *path*. Non-empty makes a file source.
        series: Labels only: the versioned label series whose revisions it
            claims.
        divide_frames: Media only: the frames of a full division of each
            imgstore recording (``MediaDivision.frames``).
        recording_identity: Media only, with *divide_frames*: ``store`` or
            ``camera`` (``MediaDivision.identity``).
        recording_name: Media only, with *divide_frames*: the recording's name
            (``MediaDivision.name``).
        entry_pattern: Media only.
        camera_sets: Media only.
        clock: Media only: the fields of a ``MediaClock``.
    """

    kind: SourceKind
    path: str
    id: str | None = None
    files: tuple[str, ...] = ()
    recursive: bool = True
    extensions: tuple[str, ...] | None = None
    layout: str | None = None
    match_mode: str | None = None
    patterns: tuple[str, ...] | None = None
    src_format: str | None = None
    exclude_patterns: tuple[str, ...] | None = None
    multi_sequences_per_file: bool = False
    group_from: str | None = None
    group_pattern: str | None = None
    group_path_pattern: str | None = None
    sequence_path_pattern: str | None = None
    md5: bool = True
    series: str | None = None
    divide_frames: int | None = None
    recording_identity: RecordingIdentity | None = None
    recording_name: str | None = None
    entry_pattern: str | None = None
    camera_sets: tuple[tuple[str, ...], ...] | None = None
    clock: Mapping[str, object] | None = None


def scan_source_from_fields(fields: SourceFields) -> AnyScanSource:
    """Return the scan source *fields* describe.

    Raises:
        SourceFieldsInvalid: A field belongs to another kind, a file list is
            given beside globs, a series beside per-sequence fields, or the
            source model refuses a value.
    """
    walk = {
        "extensions": fields.extensions,
        "patterns": fields.patterns,
        "exclude_patterns": fields.exclude_patterns,
    }
    given_walk = [name for name, value in walk.items() if value is not None]
    if fields.files and given_walk:
        msg = (
            f"a file list and {', '.join(given_walk)} cannot both be given: a "
            "listed file is claimed whatever a glob says"
        )
        raise SourceFieldsInvalid(msg)
    if fields.kind == "media":
        _refuse_given(
            fields,
            "media",
            {
                "patterns": fields.patterns,
                "src_format": fields.src_format,
                "exclude_patterns": fields.exclude_patterns,
                "group_from": fields.group_from,
                "group_pattern": fields.group_pattern,
                "group_path_pattern": fields.group_path_pattern,
                "sequence_path_pattern": fields.sequence_path_pattern,
                "series": fields.series,
                "multi_sequences_per_file": fields.multi_sequences_per_file or None,
            },
        )
        if fields.divide_frames is None:
            _refuse_given(
                fields,
                "media",
                {
                    "recording_identity": fields.recording_identity,
                    "recording_name": fields.recording_name,
                },
                unless="divide_frames",
            )
    else:
        _refuse_given(
            fields,
            fields.kind,
            {
                "extensions": fields.extensions,
                "layout": fields.layout,
                "match_mode": fields.match_mode,
                "divide_frames": fields.divide_frames,
                "recording_identity": fields.recording_identity,
                "recording_name": fields.recording_name,
                "entry_pattern": fields.entry_pattern,
                "camera_sets": fields.camera_sets,
                "clock": fields.clock,
            },
        )
    identifier = fields.id or PurePath(fields.path).name or "source"
    common: dict[str, object] = {"id": identifier, "path": fields.path}
    if fields.files:
        common["files"] = fields.files
    else:
        common["recursive"] = fields.recursive
    try:
        if fields.kind == "media":
            return MediaScanSource.model_validate(
                {
                    **common,
                    **_present(
                        extensions=fields.extensions,
                        layout=fields.layout,
                        match_mode=fields.match_mode,
                        division=_division(fields),
                        entry_pattern=fields.entry_pattern,
                        camera_sets=fields.camera_sets,
                        clock=fields.clock,
                    ),
                }
            )
        if fields.series is not None:
            if fields.kind != "labels":
                msg = "series applies to labels: a series is a kind of label"
                raise SourceFieldsInvalid(msg)
            per_sequence = {
                "patterns": fields.patterns,
                "src_format": fields.src_format,
                "exclude_patterns": fields.exclude_patterns,
                "group_from": fields.group_from,
                "group_pattern": fields.group_pattern,
                "group_path_pattern": fields.group_path_pattern,
                "sequence_path_pattern": fields.sequence_path_pattern,
                "multi_sequences_per_file": fields.multi_sequences_per_file or None,
            }
            given = [name for name, value in per_sequence.items() if value is not None]
            if given:
                msg = (
                    f"series and {', '.join(given)} cannot both be given: a series "
                    "fixes what its files are"
                )
                raise SourceFieldsInvalid(msg)
            return LabelsScanSource.model_validate({**common, "series": fields.series})
        raw: dict[str, object] = {
            **common,
            "md5": fields.md5,
            **_present(
                patterns=fields.patterns,
                src_format=fields.src_format,
                exclude_patterns=fields.exclude_patterns,
                group_from=fields.group_from,
                group_pattern=fields.group_pattern,
                group_path_pattern=fields.group_path_pattern,
                sequence_path_pattern=fields.sequence_path_pattern,
            ),
        }
        if fields.multi_sequences_per_file:
            raw["multi_sequences_per_file"] = True
        if fields.kind == "tracks":
            return TracksScanSource.model_validate(raw)
        return LabelsScanSource.model_validate(raw)
    except SourceFieldsInvalid:
        raise
    except ValueError as error:
        raise SourceFieldsInvalid(_reason(error)) from error


def _reason(error: ValueError) -> str:
    """Why the source model refused the fields.

    A refusal within ``clock`` names the key that it is about, which the message
    of a single value does not.
    """
    if isinstance(error, ValidationError) and any(
        failure["loc"][:1] == ("clock",) for failure in error.errors()
    ):
        return located(error)
    return terse(error)


def _present(**values: object) -> dict[str, object]:
    """The *values* that were given."""
    return {name: value for name, value in values.items() if value is not None}


def _division(fields: SourceFields) -> dict[str, object] | None:
    """The ``division`` of a media source that *fields* divide, ``None`` otherwise."""
    if fields.divide_frames is None:
        return None
    return {
        "frames": fields.divide_frames,
        **_present(identity=fields.recording_identity, name=fields.recording_name),
    }


def _refuse_given(
    fields: SourceFields,
    kind: str,
    foreign: dict[str, object],
    *,
    unless: str | None = None,
) -> None:
    """Refuse a field of another kind of source, or one given without *unless*."""
    given = [name for name, value in foreign.items() if value is not None]
    if not given:
        return
    if unless is not None:
        msg = f"{', '.join(given)} applies only beside {unless}"
    else:
        msg = f"{', '.join(given)} does not apply to a {kind} source"
    raise SourceFieldsInvalid(msg)
