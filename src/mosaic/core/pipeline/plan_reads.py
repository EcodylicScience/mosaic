"""The index reads that every step of one plan shares.

A plan resolves each feature step's identity and checks the tracks rows of each step
that follows ids. Both read indexes whose content does not depend on the step: each
root's compositions, composed from its index, and the tracks index. Read once for each
step, a recipe of many steps reads each file as many times. A plan builds one
:class:`PlanReads` and hands it to every step, so each file is read at most once for all
of them.

The steps that read tracks which are not stored share the same way what a plan asks
of the raw files and the converters: whether each raw file can be read, what each
conversion has done, and whether its converter is installed.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Final

from mosaic.core.track_converter import get_track_converter

from .index import DriftReads
from .inventory.scan import links_providing_features, without_mismatched_links
from .manifest import tracks_variants_for
from .sequence_index import recorded_compositions
from ..stored_paths import user_path
from .tracks_identity import read_tracks_variant
from .tracks_index import AmbiguousTracksVariant, tracks_rows

if TYPE_CHECKING:
    from collections.abc import Collection
    from pathlib import Path

    import pandas as pd

    from mosaic.core.dataset import ConversionFacts, Dataset
    from mosaic.core.entry import Entry

    from .tracks_identity import VariantSidecar

__all__ = ["PlanReads", "raw_file_reachable"]

_LOOKUPS: Final = 32
"""How many raw files are looked for at once. A look at a share waits on the
network and not on a processor, so the number is not that of the processors."""


def raw_file_reachable(ds: Dataset, base: Path, cell: str) -> bool:
    """Whether the raw file that *cell* names can be read, without reading it.

    One look at the file system, for the permission to read, for a file that is
    where the cell says. A relative cell lies under *base*, the dataset's folder
    (:attr:`~mosaic.core.dataset.Dataset.base_dir`, which resolves the folder, so
    the caller reads it once for all files). An absolute cell that cannot be read
    where it says is looked for as a read looks for it
    (:meth:`~mosaic.core.dataset.Dataset.resolve_path`).
    """
    path = user_path(cell)
    try:
        if not path.is_absolute():
            return os.access(base / path, os.R_OK)
        if os.access(path, os.R_OK):
            return True
        return os.access(ds.resolve_path(path), os.R_OK)
    except (OSError, ValueError):
        return False


class PlanReads:
    """Index reads made on first use and kept for the rest of one plan.

    A plan writes nothing, so what it reads once holds for every step. Each
    answer is the one its function gives, read when a step first asks.

    Args:
        ds: The dataset whose indexes are read.
    """

    def __init__(self, ds: Dataset) -> None:
        self._ds: Dataset = ds
        self._compositions: dict[Entry, dict[str, str]] | None = None
        self._tracks_index: pd.DataFrame | None = None
        self._variants: tuple[str, ...] | AmbiguousTracksVariant | None = None
        self._reachable: dict[str, bool] = {}
        self._raw_rows: dict[str, list[pd.Series]] = {}
        self._facts: dict[str, ConversionFacts] = {}
        self._installed: dict[tuple[str, str], bool] = {}
        self._records: dict[str, VariantSidecar | None] = {}
        self._drift_reads: DriftReads | None = None

    def compositions(self) -> dict[Entry, dict[str, str]]:
        """Every entry's :func:`~.sequence_index.recorded_compositions`."""
        if self._compositions is None:
            self._compositions = recorded_compositions(self._ds)
        return self._compositions

    def drift_reads(self) -> DriftReads:
        """The index reads of every run that the plan measures the drift of.

        They leave out each link whose path holds another dataset, as an inventory
        does, so such a link costs its own runs and not the plan.
        """
        if self._drift_reads is None:
            reading, mismatches = without_mismatched_links(self._ds)
            self._drift_reads = DriftReads(
                reading,
                mismatched_links=links_providing_features(mismatches),
                compositions=self.compositions(),
            )
        return self._drift_reads

    def tracks_index(self) -> pd.DataFrame:
        """The tracks index, as :func:`~.tracks_index.tracks_rows` reads it."""
        if self._tracks_index is None:
            self._tracks_index = tracks_rows(self._ds)
        return self._tracks_index

    def tracks_variants(self) -> tuple[str, ...]:
        """What :func:`~.manifest.tracks_variants_for` answers with no variant named.

        Raises:
            AmbiguousTracksVariant: An entry holds two variants. Raised again on
                each call, as the function raises it.
        """
        if self._variants is None:
            try:
                self._variants = tracks_variants_for(self._ds, None)
            except AmbiguousTracksVariant as ambiguous:
                self._variants = ambiguous
        if isinstance(self._variants, AmbiguousTracksVariant):
            raise self._variants
        return self._variants

    def reachable(self, cells: Collection[str]) -> dict[str, bool]:
        """:func:`raw_file_reachable` of each of *cells*.

        The files that no step has asked for yet are looked for side by side, so
        that a slow share costs one wait for many files and not one for each.
        """
        wanted = [cell for cell in dict.fromkeys(cells) if cell not in self._reachable]
        if wanted:
            base = self._ds.base_dir
            with ThreadPoolExecutor(max_workers=min(_LOOKUPS, len(wanted))) as pool:
                found = pool.map(partial(raw_file_reachable, self._ds, base), wanted)
                self._reachable.update(zip(wanted, found, strict=True))
        return {cell: self._reachable[cell] for cell in cells}

    def raw_rows(self, source_format: str) -> list[pd.Series]:
        """:meth:`~mosaic.core.dataset.Dataset.track_conversion_rows`."""
        if source_format not in self._raw_rows:
            self._raw_rows[source_format] = self._ds.track_conversion_rows(
                source_format
            )
        return self._raw_rows[source_format]

    def conversion_facts(self, variant: str) -> ConversionFacts:
        """:meth:`~mosaic.core.dataset.Dataset.conversion_facts` of *variant*."""
        if variant not in self._facts:
            self._facts[variant] = self._ds.conversion_facts(
                {variant}, bounded_listed=False
            )
        return self._facts[variant]

    def variant_record(self, variant: str) -> VariantSidecar | None:
        """:func:`~.tracks_identity.read_tracks_variant` of *variant*."""
        if variant not in self._records:
            tracks_root = self._ds.get_root("tracks")
            self._records[variant] = read_tracks_variant(tracks_root, variant)
        return self._records[variant]

    def converter_installed(self, variant: str, source_format: str) -> bool:
        """Whether the converter that reads the raw files of *variant* is installed."""
        key = (variant, source_format)
        if key not in self._installed:
            try:
                _ = get_track_converter(source_format)
            except ValueError:
                self._installed[key] = False
            else:
                self._installed[key] = True
        return self._installed[key]
