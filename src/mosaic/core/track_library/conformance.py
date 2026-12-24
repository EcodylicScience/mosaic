"""The contract of a track converter, as a list of breaches.

:func:`converter_problems` returns one sentence per way a converter class breaks
the contract, and an empty list when it conforms. The registry tests of mosaic
call it for each built-in, and a package that ships a converter calls it from its
own tests, so the suite and the package check one contract.

Without a sample file it checks that:

- ``version`` and ``carries_tracklets`` are each declared by the class or a
  parent below :class:`~mosaic.core.track_converter.TrackConverter`, not left to
  the base class;
- ``output_schema``, which the base class gives no default, is declared and names
  a registered track schema, as registration requires;
- the class declares a ``src_format``, and ``version`` comes back from the run
  identifier that a conversion of that format would mint;
- the registry, when it holds a class under ``src_format``, holds this one (a
  class that nothing registered gets no verdict from this check);
- a format with ``merges_per_sequence`` overrides ``sequence_from_stem``;
- a format is not both ``enumerable`` and ``merges_per_sequence``;
- a format with a ``correction_format`` overrides ``companion_files``, and the
  format it names is registered and is not its own;
- ``Params`` names none of ``group``, ``sequence`` and ``group_from`` in the
  payload that a tracks variant hashes.

Given a sample file it also converts it with ``EntryHints()`` and checks that:

- the table passes ``ensure_track_schema(..., strict=True)`` against
  ``output_schema`` (skipped when ``output_schema`` is already reported);
- when the class declares ``writes_keypoints``, the table holds a column of each
  keypoint family of its schema (``poseX`` and ``poseY``, and ``poseZ`` in a
  3D schema);
- ``frames_read`` of the sample is ``None`` or a count no smaller than the number
  of distinct ``frame`` values in the table;
- ``companion_files`` of the sample returns paths that are sorted and without
  repeats, and each exists, is a file, lies in the sample's directory and is
  not the sample.

A conversion, a ``frames_read`` or a ``companion_files`` that raises is a
problem that names the exception.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import pandas as pd

from mosaic.core.schema import (
    ensure_track_schema,
    get_track_schema,
    keypoint_families,
)
from mosaic.core.track_converter import (
    TRACK_CONVERTERS,
    EntryHints,
    TrackConverter,
    TrackConvertParams,
    ensure_track_converters_registered,
)

__all__ = ["ENTRY_IDENTITY_KEYS", "converter_problems"]

ENTRY_IDENTITY_KEYS: Final = frozenset({"group", "sequence", "group_from"})
"""What entry identity is spelled as. A converter may accept these as hints, and
none may accept them as parameters, because a parameter reaches the tracks hash."""

_DECLARED_ATTRIBUTES: Final = ("version", "carries_tracklets")


def _declares(cls: type[TrackConverter[Any]], attribute: str) -> bool:
    """Whether *cls* or a parent below ``TrackConverter`` sets *attribute*."""
    return any(
        attribute in vars(parent)
        for parent in cls.__mro__
        if parent is not TrackConverter
    )


def converter_problems(
    cls: type[TrackConverter[Any]],
    sample: Path | None = None,
    params: TrackConvertParams | None = None,
) -> list[str]:
    """Return the ways *cls* breaks the track-converter contract.

    Args:
        cls: The converter class to check.
        sample: A raw file of the converter's format. Given one, the converter
            converts it, the table is validated against ``output_schema`` and
            ``frames_read`` of the file is compared with the table's frames,
            and the files that ``companion_files`` lists are checked.
        params: The conversion params for the sample. Defaults to
            ``cls.Params()``.

    Returns:
        One sentence per breach, empty when *cls* conforms.
    """
    # Imported here because importing a submodule of ``mosaic.core.pipeline``
    # loads the package, and importing the track library loads neither the
    # dataset nor the pipeline (``tests/core/track_library/test_window_converter.py``).
    from mosaic.core.pipeline.op_identity import op_run_id, parse_op_run_id
    from mosaic.core.pipeline.tracks_identity import converter_op

    name = cls.__name__
    problems: list[str] = []

    for attribute in _DECLARED_ATTRIBUTES:
        if not _declares(cls, attribute):
            problems.append(
                f"{name} does not declare {attribute}, so it takes the base "
                "class's value."
            )
    output_schema = getattr(cls, "output_schema", None)
    if output_schema is None:
        problems.append(
            f"{name} does not declare output_schema, which has no default, so "
            "registration refuses the class."
        )
    elif get_track_schema(output_schema) is None:
        problems.append(
            f"{name} names the unregistered schema {output_schema!r} as its "
            "output_schema, so registration refuses the class."
        )

    src_format = getattr(cls, "src_format", "")
    if not src_format:
        problems.append(f"{name} does not declare a src_format.")
    else:
        run_id = op_run_id(converter_op(src_format), cls.version, {})
        parsed = parse_op_run_id(run_id)
        if parsed is None or parsed.version != cls.version:
            problems.append(
                f"{name} has version {cls.version!r} and src_format "
                f"{src_format!r}, whose run identifier does not return that "
                "version. A version is digits separated by dots, and a "
                "src_format is lowercase letters, digits, hyphens and "
                "underscores."
            )
        ensure_track_converters_registered()
        registered = TRACK_CONVERTERS.get(src_format)
        if registered is not None and registered is not cls:
            problems.append(
                f"{name} declares src_format {src_format!r}, which the registry "
                f"holds for {registered.__module__}.{registered.__qualname__}."
            )

    if cls.merges_per_sequence and (
        cls.sequence_from_stem is TrackConverter.sequence_from_stem
    ):
        problems.append(
            f"{name} declares merges_per_sequence without overriding "
            "sequence_from_stem, so each of its files would be its own sequence."
        )
    if cls.enumerable and cls.merges_per_sequence:
        problems.append(
            f"{name} declares both enumerable and merges_per_sequence, which "
            "claim that one file holds many sequences and that many files hold "
            "one."
        )

    problems.extend(_correction_format_problems(cls, src_format))

    hashed = sorted(
        set(cls.Params.model_construct().identity_dump()) & ENTRY_IDENTITY_KEYS
    )
    if hashed:
        problems.append(
            f"{name}'s Params would hash entry identity: {', '.join(hashed)}. "
            "Entry identity travels as EntryHints, which is never hashed."
        )

    if sample is not None:
        problems.extend(_sample_problems(cls, sample, params))
    return problems


def _correction_format_problems(
    cls: type[TrackConverter[Any]], src_format: str
) -> list[str]:
    """Check the ``correction_format`` of *cls* against the rule that it states."""
    target = cls.correction_format
    if target is None:
        return []
    name = cls.__name__
    problems: list[str] = []
    if cls.companion_files is TrackConverter.companion_files:
        problems.append(
            f"{name} declares correction_format without overriding "
            "companion_files, so it names a format to promote instead for a "
            "file that needs no companion."
        )
    if target == src_format:
        problems.append(
            f"{name} declares its own format as its correction_format, which "
            "must name the other format that a correction is promoted as."
        )
    else:
        ensure_track_converters_registered()
        if target not in TRACK_CONVERTERS:
            problems.append(
                f"{name} declares correction_format {target!r}, which is not "
                "registered."
            )
    return problems


def _sample_problems(
    cls: type[TrackConverter[Any]], sample: Path, params: TrackConvertParams | None
) -> list[str]:
    """Convert *sample* and return what is wrong with the table."""
    name = cls.__name__
    output_schema = getattr(cls, "output_schema", None)
    if not output_schema or get_track_schema(output_schema) is None:
        return []
    try:
        table = cls().convert(sample, params or cls.Params(), EntryHints())
    except Exception as exc:
        return [f"{name} raised {type(exc).__name__} converting {sample.name}: {exc}"]
    try:
        _ = ensure_track_schema(table, output_schema, strict=True, source=sample.name)
    except Exception as exc:
        return [
            f"{name} converted {sample.name} to a table that fails the "
            f"{output_schema} schema: {exc}"
        ]
    return [
        *_keypoint_problems(cls, output_schema, table),
        *_frame_count_problems(cls, sample, table),
        *_companion_problems(cls, sample),
    ]


def _keypoint_problems(
    cls: type[TrackConverter[Any]], output_schema: str, table: pd.DataFrame
) -> list[str]:
    """Check that a converter that declares ``writes_keypoints`` wrote its families."""
    if not cls.writes_keypoints:
        return []
    absent = sorted(
        family
        for family in keypoint_families(output_schema)
        if not any(str(column).startswith(family) for column in table.columns)
    )
    if not absent:
        return []
    return [
        f"{cls.__name__} declares writes_keypoints, and its sample's table has no "
        f"{', '.join(absent)} column. Declare it only for a converter that writes "
        "every family of the schema's keypoints."
    ]


def _frame_count_problems(
    cls: type[TrackConverter[Any]], sample: Path, table: pd.DataFrame
) -> list[str]:
    """Compare ``frames_read`` of *sample* with the frames of its *table*.

    The hook is called directly, not through ``try_frames_read``: that method
    returns ``OSError`` and ``ValueError`` and lets any other exception
    propagate, which suits a caller recording provenance and not a check that
    reports a converter's defects. Any exception here is a problem, and the
    sample is one the converter just converted, so even an ``OSError`` is one.
    """
    name = cls.__name__
    try:
        count = cls().frames_read(sample)
    except Exception as exc:
        return [
            f"{name} raised {type(exc).__name__} in frames_read of {sample.name}: {exc}"
        ]
    frames = int(table["frame"].nunique())
    if count is not None and count < frames:
        return [
            f"{name}.frames_read returns {count} for {sample.name}, fewer than "
            f"the {frames} distinct frames of the table it converts to."
        ]
    return []


def _companion_problems[P: TrackConvertParams](
    cls: type[TrackConverter[P]], sample: Path
) -> list[str]:
    """Check what ``companion_files`` lists for *sample*.

    The hook is called directly, for the reason that ``frames_read`` is: any
    exception is a defect of the converter, and the check reports it. It gets the
    resolved sample, as a scan gives it. A hook that returns resolved paths
    therefore lists files in the sample's directory whatever the spelling of
    *sample*. A companion is not resolved, and a symlink inside the directory
    counts as a file in it.
    """
    name = cls.__name__
    sample = sample.resolve()
    try:
        listed = cls().companion_files(sample)
    except Exception as exc:
        return [
            f"{name} raised {type(exc).__name__} in companion_files of "
            f"{sample.name}: {exc}"
        ]
    prefix = f"{name}.companion_files of {sample.name}"
    problems: list[str] = []
    if list(listed) != sorted(listed):
        problems.append(f"{prefix} is not sorted.")
    if len(set(listed)) != len(listed):
        problems.append(f"{prefix} repeats a path.")
    for companion in dict.fromkeys(listed):
        if not companion.exists():
            problems.append(f"{prefix} lists {companion.name}, which does not exist.")
        elif not companion.is_file():
            problems.append(f"{prefix} lists {companion.name}, which is not a file.")
        elif companion.parent != sample.parent:
            problems.append(
                f"{prefix} lists {companion}, which is not in the sample's "
                f"directory {sample.parent}."
            )
        elif companion.samefile(sample):
            problems.append(f"{prefix} lists {companion.name}, which is the sample.")
    return problems
