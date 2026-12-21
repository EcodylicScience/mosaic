from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, ClassVar

import pandas as pd
import pyarrow.parquet as pq

from ._utils import FeatureMeta, atomic_write, atomic_write_digested
from .error_kind import ClassifiedError, ErrorKind

if TYPE_CHECKING:
    from .loading import CoreSelector

FeatureOutput = pd.DataFrame | None


# --- What an entry's own output can raise ---


def is_entry_output_error(error: Exception) -> bool:
    """Whether *error*, raised while trimming or writing one entry's output, is the entry's own.

    The entry's own are the errors of its data: a refusal of the trim and Arrow's
    refusal to convert its table, which raise ``ValueError`` (``ArrowInvalid``),
    ``TypeError`` (``ArrowTypeError``) or ``NotImplementedError``. Each ends that
    entry and no other. An ``OSError`` is the machine's, a full disk or a lost run
    root, and ends the run.
    """
    if isinstance(error, OSError):
        return False
    return isinstance(error, ValueError | TypeError | NotImplementedError)


class ComplexOutputColumn(ClassifiedError, ValueError):
    """An entry's output holds a column of a complex dtype, which parquet cannot store.

    Raised before the write, so the entry fails with the column named. It is the
    entry's own error (:func:`is_entry_output_error`).

    Attributes:
        feature: The name of the feature that produced the output.
        entry: The key of the entry whose output it is.
        columns: The dtype name of each complex column, by column name.
    """

    error_kind: ClassVar[ErrorKind] = "invalid"

    def __init__(self, feature: str, entry: str, columns: dict[str, str]) -> None:
        self.feature: str = feature
        self.entry: str = entry
        self.columns: dict[str, str] = columns
        named = ", ".join(f"{name!r} ({dtype})" for name, dtype in columns.items())
        super().__init__(
            f"{feature} wrote complex column(s) {named} for entry {entry}, and a "
            "parquet table cannot hold a complex dtype. Write the real and "
            "imaginary parts as two columns, or take the real part after checking "
            "that the imaginary part is zero"
        )


def refuse_complex_columns(df: FeatureOutput, *, feature: str, entry: str) -> None:
    """Refuse the output *df* of *feature* for *entry* when a column is complex.

    ``None`` passes: it is an entry that produced nothing.

    Raises:
        ComplexOutputColumn: A column has a complex dtype.
    """
    if df is None:
        return
    complex_columns = {
        str(name): str(dtype) for name, dtype in df.dtypes.items() if dtype.kind == "c"
    }
    if complex_columns:
        raise ComplexOutputColumn(feature, entry, complex_columns)


# --- Trimming ---


def trim_feature_output(
    df_feat: FeatureOutput,
    selector: CoreSelector,
) -> FeatureOutput:
    """Keep the rows of an overlapped output that belong to the entry.

    Selects on the frame interval the entry covers, rather than slicing by the
    row offsets the input happened to have. Those offsets assumed ``apply``
    returned one row per input row in input order -- a contract the ``Feature``
    protocol has never stated and roughly half the library breaks, by sorting, by
    filtering, or by reducing to a row per frame. The old positional slice
    returned the right *number* of rows and the wrong ones, silently; and its
    ``core_start == 0`` fast path skipped the trim entirely for the first
    sequence of every group, writing the next segment's rows into it.

    Two refusals rather than a plausible answer:

    - **No order column.** A per-sequence summary carries no frame, so there is
      nothing to select on and no honest fallback -- a positional guess is the
      thing this replaced.
    - **A non-empty output, none of which is inside the interval.** The feature
      returned rows addressed to frames the entry does not cover, which means it
      rewrote or re-based the frame axis. Writing zero rows would look like an
      entry that legitimately produced nothing.

    ``None`` and an empty frame pass through: both mean the feature produced
    nothing, which is a real result and distinguishable from the case above.
    """
    if df_feat is None or df_feat.empty:
        return df_feat

    if selector.order_col not in df_feat.columns:
        msg = (
            f"overlap trimming needs the {selector.order_col!r} column to tell "
            f"this entry's rows from its neighbors', and "
            f"{selector.entry_key or 'this feature'}'s output does not carry it. "
            f"A feature whose output has no frame axis -- a per-sequence summary "
            f"-- cannot be run with overlap_frames > 0."
        )
        raise ValueError(msg)

    keep = selector.mask(df_feat)
    if not bool(keep.any()):
        msg = (
            f"overlap trimming kept no rows of {selector.entry_key or 'the'} "
            f"output: it returned {len(df_feat)} rows, none inside frames "
            f"{selector.first}-{selector.last}, which the entry covers. The "
            f"feature re-based or replaced the frame axis it was given, so its "
            f"rows can no longer be told from its neighbors'."
        )
        raise ValueError(msg)
    return df_feat[keep].reset_index(drop=True)


# --- Parquet reading ---


def read_parquet_table(source: Path | BinaryIO) -> pd.DataFrame:
    """Read a whole parquet, from a path or an open binary file, as a frame.

    A caller that digested the file through a handle reads it through the same
    handle, so the frame is of the bytes it digested.

    A one-line delegation, and the reason is the type checker rather than the
    behavior: ``pandas.read_parquet`` carries an unknown return through its
    ``**kwargs`` overload, so every direct call leaves its result partially
    unknown and the unknown spreads into whatever reads the frame. Confining it
    to one annotated function keeps that at one site rather than at each caller.
    """
    return pd.read_parquet(source)


def read_parquet_table_columns(
    source: Path | BinaryIO, columns: list[str]
) -> pd.DataFrame:
    """Read only *columns* of a parquet, from a path or an open binary file.

    The projected sibling of :func:`read_parquet_table`, and confined here for
    the same typing reason. A column the file does not hold is not an error --
    pyarrow raises, and the callers of this are asking a question whose honest
    answer is "unknown", so they catch rather than let it escape.
    """
    return pd.read_parquet(source, columns=columns)


# --- Parquet writing ---


def write_parquet_atomic(
    df: pd.DataFrame, path: Path, *, create_parent: bool = True
) -> int:
    """Write *df* to *path* as parquet, atomically. Returns the row count.

    **The only sanctioned way to write a parquet anywhere in the toolkit**, with
    :func:`write_parquet_digested` for a writer that records the digest of what it
    publishes, and the reason it exists as one function rather than an idiom: this
    used to be ``df.to_parquet(final_path)`` at eleven independent sites, so a kill
    mid-write left a half-written file exactly where a whole one belongs. A torn
    table is worse than an absent one, because every reuse gate in the tracking layer
    tests for *presence*.

    ``atomic_write`` writes a temp file in the destination directory and renames it
    over the target, so the addressed path only ever holds a complete file, and
    creates the parent directory itself -- an adjacent ``mkdir`` beside a call here
    is redundant.

    No constraint on where a caller puts it. This used to owe ``index_lock`` a
    rule -- never inside a locked block except as its last act, because the
    rename replaced the inode the lock was held on -- and the rule is gone:
    ``index_lock`` holds a sidecar that no rename touches.

    ``create_parent=False`` creates no directory and raises
    :class:`FileNotFoundError` when the parent is missing. The entry task passes
    it, because a worker must not recreate a run root that a removal deleted.
    """
    atomic_write(path, _parquet_writer(df), create_parent=create_parent)
    return len(df)


def write_parquet_digested(
    df: pd.DataFrame, path: Path, *, create_parent: bool = True
) -> str:
    """Write *df* to *path* as :func:`write_parquet_atomic` does, and return its digest.

    The digest is that of the staged file's bytes, taken before the rename, so it is
    the digest of the file this call wrote and not of what a writer that renames over
    *path* after it leaves there (:func:`~mosaic.core.pipeline._utils.atomic_write_digested`).
    """
    return atomic_write_digested(path, _parquet_writer(df), create_parent=create_parent)


def _parquet_writer(df: pd.DataFrame) -> Callable[[Path], object]:
    """The writer of *df* as a parquet into the temp path it is handed.

    Both parquet writers of this module write through it, so the format of a toolkit
    parquet is set in one place.
    """

    def write(staged: Path) -> None:
        df.to_parquet(staged, index=False)

    return write


def write_output(
    meta: FeatureMeta,
    df_feat: FeatureOutput,
    *,
    create_parent: bool = True,
) -> str:
    """Write feature output to parquet atomically. Returns the digest of its bytes.

    The digest is :func:`write_parquet_digested`'s, taken from the staged file before
    its rename. ``create_parent`` is :func:`write_parquet_atomic`'s: the entry task
    passes ``False`` so that a worker never recreates a deleted run root.
    """
    df = pd.DataFrame() if df_feat is None else df_feat
    return write_parquet_digested(df, meta.out_path, create_parent=create_parent)


# --- Output validation (cache-hit checks) ---


def default_check_output(meta: FeatureMeta, run_root: Path) -> bool:
    """Default deep validator: the output parquet is fully readable.

    Materializes all column chunks (unlike the footer-only fast path), so
    truncated/corrupt data pages are detected. ``run_root`` is accepted for
    signature parity with a feature's own ``check_output``, which runs beside
    this check, and is unused here. Returns False on any read error.
    """
    try:
        pq.read_table(meta.out_path)
    except Exception:
        return False
    return True
