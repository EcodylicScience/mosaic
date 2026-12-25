"""A minimal stand-in for :class:`~mosaic.core.dataset.Dataset`.

The pipeline reaches a dataset through a handful of methods -- root lookup, the
two halves of stored-path resolution, and the metadata accessors -- so a run can
be exercised against a directory tree without building a real dataset.

One class rather than one per test module. Two modules used to keep their own
near-identical copies, and adding a method to the real dataset's surface then
broke whichever one was forgotten; the copies could also drift apart on what
they claimed the dataset does.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from mosaic.core.arenas import ArenaKey
from mosaic.core.entry import Entry
from mosaic.core.pipeline.arena_index import DeclaredLayout
from mosaic.core.pipeline.entry_keys import index_entries
from mosaic.core.pipeline.table_reference import TableReference
from mosaic.core.recording import (
    OrderFacts,
    Recording,
    RecordingKey,
    RecordingKind,
    recording_kind,
    recording_of,
    recordings,
)


@dataclass(frozen=True, slots=True)
class MockLookupEntry:
    """The one entry of a stand-in's lookup order: the stand-in itself.

    Attributes:
        dataset: The stand-in whose own data a lookup reads.
        link_id: ``""``, the link id of a dataset's own entry.
    """

    dataset: MockDataset
    link_id: str = ""


class MockDataset:
    """A dataset-shaped object over *root*, with no manifest behind it."""

    def __init__(
        self,
        root: Path,
        continuous_groups: tuple[str, ...] = (),
        division_facts: Mapping[Entry, OrderFacts] | None = None,
    ) -> None:
        self._root = root
        self._continuous_groups = continuous_groups
        self._division_facts = dict(division_facts or {})
        for directory in ("tracks", "features"):
            (root / directory).mkdir(parents=True, exist_ok=True)

    @property
    def continuous_groups(self) -> tuple[str, ...]:
        return self._continuous_groups

    def recording_kind(self, group: str) -> RecordingKind:
        return recording_kind(self._continuous_groups, group)

    def recording_of(self, group: str, sequence: str) -> RecordingKey:
        return recording_of(self._continuous_groups, group, sequence)

    def division_facts(self, entries: Iterable[Entry]) -> dict[Entry, OrderFacts]:
        """Return the division facts given at construction for *entries*."""
        return {
            entry: self._division_facts[entry]
            for entry in entries
            if entry in self._division_facts
        }

    def prepared_tables(self, tables: Iterable[TableReference]) -> list[TableReference]:
        """Return *tables* as they are, since a mock's index holds stored tables only."""
        return list(tables)

    def recordings(
        self,
        entries: Iterable[Entry] | None = None,
        *,
        order_facts: Mapping[Entry, OrderFacts] | None = None,
    ) -> tuple[Recording, ...]:
        """Return the recordings of *entries*, or of every entry the tracks index names."""
        universe = (
            index_entries(self._root / "tracks" / "index.csv")
            if entries is None
            else entries
        )
        return recordings(self._continuous_groups, universe, order_facts)

    def measured_entry_fps(self, group: str, sequence: str) -> float | None:
        """Return no rate: a stand-in indexes no media."""
        _ = (group, sequence)
        return None

    def arena_layouts(self) -> dict[ArenaKey, DeclaredLayout]:
        """Return no arena layout: a stand-in declares none."""
        return {}

    @property
    def base_dir(self) -> Path:
        return self._root

    def lookup_order(self, kind: str | None = None) -> tuple[MockLookupEntry, ...]:
        """Return the stand-in alone, because it declares no link."""
        _ = kind
        return (MockLookupEntry(dataset=self),)

    def has_root(self, key: str) -> bool:
        """Return True: every root lives under *root*, as :meth:`get_root` says."""
        _ = key
        return True

    def get_root(self, key: str) -> Path:
        return self._root / key

    def resolve_path(self, stored_path: object, anchor: object = None) -> Path:
        _ = anchor
        path = Path(str(stored_path))
        return path if path.is_absolute() else self._root / path

    def resolve_paths(self, stored_paths: Iterable[object]) -> list[Path]:
        return [self.resolve_path(stored) for stored in stored_paths]

    def relative_to_root(self, path: object) -> str:
        try:
            return str(Path(str(path)).resolve().relative_to(self._root.resolve()))
        except ValueError:
            return str(path)

    @property
    def meta(self) -> dict[str, object]:
        return {"fps_default": 30.0}

    def meta_section(self, key: str) -> dict[str, object]:
        value = self.meta.get(key)
        return value if isinstance(value, dict) else {}

    def meta_float(self, key: str, default: float | None = None) -> float | None:
        value = self.meta.get(key)
        if isinstance(value, bool):
            return default
        if isinstance(value, (int, float)):
            return float(value)
        return default
