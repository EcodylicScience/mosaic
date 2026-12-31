"""What a run reads of a behavior revision, and the cells that compare it per entry.

A run that reads a scoring revision depends on the categories it reads, the
entry's frame rate, each individual's links and scored span, and the events of
the categories read. The ``behavior`` root compares those per entry on the cache
check, from the record in ``params.json`` alone.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Final, Literal

import pandas as pd
import pytest

from mosaic.core import revision_labels
from mosaic.core.annotations.behavior_events import (
    BEHAVIOR_SERIES,
    BehaviorCategory,
    BehaviorEventSet,
    BehaviorIndividual,
    BehaviorSequence,
    read_behavior_events,
)
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.arena_index import entry_compositions
from mosaic.core.pipeline.behavior_reads import (
    BEHAVIOR_ROOT,
    BehaviorCompositionRead,
    behavior_cell,
    behavior_compositions,
    dataset_part,
    entry_part,
    part_digest,
)
from mosaic.core.pipeline.cache_disposition import cached_entry_disposition
from mosaic.core.pipeline.index import (
    DriftReads,
    current_entry_cells,
    feature_index_path,
    feature_run_root,
)
from mosaic.core.pipeline.inventory.params import (
    BehaviorReadRecord,
    RunParams,
)
from mosaic.core.pipeline.provenance import reached_by
from mosaic.core.pipeline.run import compute_run_id, run_feature
from mosaic.core.revision_labels import categories_read
from tests.helpers import (
    FIRST_VARIANT,
    SECOND_VARIANT,
    PlainFeature,
    event_set,
    index_a_second_origin,
    modules_loaded_by,
    write_revision,
    write_run_params,
)

FIRST: Final[Entry] = ("", "seq_a")
SECOND: Final[Entry] = ("", "seq_b")
ENTRIES: Final = (FIRST, SECOND)
CHASE, HUDDLE, GROOM, FLINCH = 11, 12, 13, 14
READ: Final = (CHASE, HUDDLE, GROOM)
KEY: Final = "7"

type Format = Literal["individual_pair_v1", "multi_label_v1"]


def _scoring() -> BehaviorEventSet:
    """The two-sequence test scoring, its sequences named as the dataset's entries."""
    built = event_set(sequences=2)
    first, second = built.sequences
    return replace(
        built,
        sequences=(
            replace(first, group=FIRST[0], sequence=FIRST[1]),
            replace(second, group=SECOND[0], sequence=SECOND[1]),
        ),
    )


def _edit_sequence(
    events: BehaviorEventSet,
    entry: Entry,
    change: Callable[[BehaviorSequence], BehaviorSequence],
) -> BehaviorEventSet:
    return replace(
        events,
        sequences=tuple(
            change(sequence)
            if (sequence.group, sequence.sequence) == entry
            else sequence
            for sequence in events.sequences
        ),
    )


def _edit_category(
    events: BehaviorEventSet,
    category: int,
    change: Callable[[BehaviorCategory], BehaviorCategory],
) -> BehaviorEventSet:
    ethogram = events.ethogram
    return replace(
        events,
        ethogram=replace(
            ethogram,
            categories=tuple(
                change(item) if item.id == category else item
                for item in ethogram.categories
            ),
        ),
    )


def _edit_individual(
    events: BehaviorEventSet,
    entry: Entry,
    individual: int,
    change: Callable[[BehaviorIndividual], BehaviorIndividual],
) -> BehaviorEventSet:
    return _edit_sequence(
        events,
        entry,
        lambda sequence: replace(
            sequence,
            individuals=tuple(
                change(item) if item.id == individual else item
                for item in sequence.individuals
            ),
        ),
    )


def _part(
    events: BehaviorEventSet,
    *,
    entry: Entry = FIRST,
    read: tuple[int, ...] = READ,
    names: tuple[int, ...] = (),
    variant: str = FIRST_VARIANT,
) -> str:
    """The digest of what a run reads of *entry*: the dataset and the entry part."""
    return part_digest(
        dataset_part(events, read, names), entry_part(events, entry, variant, read)
    )


# --- The parts ---------------------------------------------------------------


def _rename_chase(events: BehaviorEventSet) -> BehaviorEventSet:
    return _edit_category(events, CHASE, lambda item: replace(item, name="pursue"))


def _rescope_chase(events: BehaviorEventSet) -> BehaviorEventSet:
    return _edit_category(
        events, CHASE, lambda item: replace(item, scope="symmetrical")
    )


def _link_in_the_variant(events: BehaviorEventSet) -> BehaviorEventSet:
    return _edit_individual(
        events, FIRST, 21, lambda item: replace(item, links={FIRST_VARIANT: (1, 7, 9)})
    )


def _scored_span(events: BehaviorEventSet) -> BehaviorEventSet:
    return _edit_individual(
        events, FIRST, 21, lambda item: replace(item, scored=(100, 161))
    )


def _frame_rate(events: BehaviorEventSet) -> BehaviorEventSet:
    return _edit_sequence(events, FIRST, lambda sequence: replace(sequence, fps=29.0))


def _longer_groom(events: BehaviorEventSet) -> BehaviorEventSet:
    def change(sequence: BehaviorSequence) -> BehaviorSequence:
        return replace(
            sequence,
            events=tuple(
                replace(event, end_frame=91) if event.category == GROOM else event
                for event in sequence.events
            ),
        )

    return _edit_sequence(events, FIRST, change)


def _modifier_value(events: BehaviorEventSet) -> BehaviorEventSet:
    def change(sequence: BehaviorSequence) -> BehaviorSequence:
        return replace(
            sequence,
            events=tuple(
                replace(event, modifiers={"5": "low"})
                if event.category == CHASE
                else event
                for event in sequence.events
            ),
        )

    return _edit_sequence(events, FIRST, change)


def _moved_point_event(events: BehaviorEventSet) -> BehaviorEventSet:
    def change(sequence: BehaviorSequence) -> BehaviorSequence:
        return replace(
            sequence,
            events=tuple(
                replace(event, start_frame=21, end_frame=21)
                if event.category == FLINCH
                else event
                for event in sequence.events
            ),
        )

    return _edit_sequence(events, FIRST, change)


def _link_in_another_variant(events: BehaviorEventSet) -> BehaviorEventSet:
    return _edit_individual(
        events,
        FIRST,
        21,
        lambda item: replace(item, links={**item.links, SECOND_VARIANT: (3, 8)}),
    )


def _other_sequence(events: BehaviorEventSet) -> BehaviorEventSet:
    return _edit_sequence(events, SECOND, lambda sequence: replace(sequence, fps=26.0))


def _renamed_point_category(events: BehaviorEventSet) -> BehaviorEventSet:
    return _edit_category(events, FLINCH, lambda item: replace(item, name="start"))


@pytest.mark.parametrize(
    "edit",
    [
        _rename_chase,
        _rescope_chase,
        _link_in_the_variant,
        _scored_span,
        _frame_rate,
        _longer_groom,
    ],
)
def test_an_edit_of_what_a_run_reads_changes_its_part(
    edit: Callable[[BehaviorEventSet], BehaviorEventSet],
) -> None:
    base = _scoring()

    assert _part(edit(base)) != _part(base)


@pytest.mark.parametrize(
    "edit",
    [
        _modifier_value,
        _moved_point_event,
        _link_in_another_variant,
        _other_sequence,
        _renamed_point_category,
    ],
)
def test_an_edit_of_what_a_run_does_not_read_keeps_its_part(
    edit: Callable[[BehaviorEventSet], BehaviorEventSet],
) -> None:
    base = _scoring()

    assert _part(edit(base)) == _part(base)


def test_an_edit_of_an_unread_category_keeps_the_part() -> None:
    base = _scoring()
    read = (CHASE, HUDDLE)

    assert _part(_longer_groom(base), read=read) == _part(base, read=read)
    renamed = _edit_category(base, GROOM, lambda item: replace(item, name="preen"))
    assert _part(renamed, read=read) == _part(base, read=read)


def test_the_part_of_one_entry_ignores_an_edit_of_another_entry_s_events() -> None:
    base = _scoring()

    def longer(sequence: BehaviorSequence) -> BehaviorSequence:
        return replace(
            sequence,
            events=tuple(replace(event, end_frame=60) for event in sequence.events),
        )

    edited = _edit_sequence(base, SECOND, longer)

    assert _part(edited, entry=SECOND) != _part(base, entry=SECOND)
    assert _part(edited, entry=FIRST) == _part(base, entry=FIRST)


def test_a_category_read_for_its_name_alone_changes_the_dataset_part_only() -> None:
    base = _scoring()
    renamed = _edit_category(base, HUDDLE, lambda item: replace(item, name="cuddle"))

    assert dataset_part(renamed, (CHASE,), (HUDDLE,)) != dataset_part(
        base, (CHASE,), (HUDDLE,)
    )
    assert dataset_part(renamed, (CHASE,), ()) == dataset_part(base, (CHASE,), ())
    assert entry_part(renamed, FIRST, FIRST_VARIANT, (CHASE,)) == entry_part(
        base, FIRST, FIRST_VARIANT, (CHASE,)
    )


def test_a_read_id_the_ethogram_lacks_changes_the_dataset_part() -> None:
    base = _scoring()

    assert dataset_part(base, (CHASE, 99), ()) != dataset_part(base, (CHASE,), ())


def test_the_dataset_part_holds_the_id_name_and_scope_of_each_category() -> None:
    base = _scoring()

    part = dataset_part(base, (CHASE,), (HUDDLE, 99))

    assert json.loads(part) == {
        "categories": [
            [CHASE, "chase", "directed"],
            [HUDDLE, "huddle", "symmetrical"],
            [99, None, None],
        ]
    }


def test_the_dataset_part_does_not_depend_on_the_order_of_the_ids() -> None:
    base = _scoring()

    assert dataset_part(base, (GROOM, CHASE), (HUDDLE,)) == dataset_part(
        base, (CHASE, GROOM), (HUDDLE,)
    )


def test_an_entry_the_payload_lacks_has_the_part_of_no_events() -> None:
    base = _scoring()
    absent = ("nowhere", "else")

    assert entry_part(base, absent, FIRST_VARIANT, READ) == entry_part(
        base, ("another", "absent"), FIRST_VARIANT, READ
    )
    assert entry_part(base, absent, FIRST_VARIANT, READ) != entry_part(
        base, FIRST, FIRST_VARIANT, READ
    )


# --- The cell ----------------------------------------------------------------


def test_a_cell_does_not_depend_on_the_order_of_the_parts() -> None:
    assert behavior_cell([("a", "1"), ("b", "2")]) == behavior_cell(
        [("b", "2"), ("a", "1")]
    )


@pytest.mark.parametrize(
    "other", [[("a", "1"), ("c", "2")], [("a", "1"), ("b", "3")], [("a", "1")]]
)
def test_a_cell_moves_with_a_key_and_a_part(other: list[tuple[str, str]]) -> None:
    assert behavior_cell(other) != behavior_cell([("a", "1"), ("b", "2")])


def test_no_part_gives_a_blank_cell() -> None:
    assert behavior_cell([]) == ""


# --- The record ----------------------------------------------------------------


@pytest.fixture
def ds(scenario_dataset: Dataset) -> Dataset:
    return scenario_dataset


def _record(
    origin_uuid: str,
    *,
    key: str = KEY,
    categories: tuple[int, ...] = READ,
    label_format: Format = "individual_pair_v1",
    remap: Mapping[int, int] | None = None,
    mask: tuple[int, ...] | None = None,
    behavior: str | None = None,
    revision: int | None = 1,
) -> BehaviorReadRecord:
    return BehaviorReadRecord(
        key=key,
        origin_uuid=origin_uuid,
        revision=revision,
        categories=list(categories),
        label_format=label_format,
        tracks_run_id=FIRST_VARIANT,
        remap=None if remap is None else dict(remap),
        mask=None if mask is None else list(mask),
        behavior=behavior,
    )


def _own_cell(
    events: BehaviorEventSet,
    entry: Entry,
    *,
    read: tuple[int, ...] = READ,
    names: tuple[int, ...] = (),
) -> str:
    """The cell a run records for *entry*, built as a run builds it."""
    return behavior_cell([(KEY, _part(events, entry=entry, read=read, names=names))])


def _cells(
    ds: Dataset, *records: BehaviorReadRecord, entries: tuple[Entry, ...] = ENTRIES
) -> dict[Entry, str]:
    return behavior_compositions(ds, BehaviorCompositionRead(records), entries)


def test_the_root_is_named_behavior() -> None:
    assert BEHAVIOR_ROOT == "behavior"


def test_a_record_rebuilds_the_cell_of_the_run_that_wrote_it(ds: Dataset) -> None:
    events = _scoring()
    revision = write_revision(ds, KEY, events)

    found = _cells(ds, _record(revision.origin_uuid))

    assert found == {entry: _own_cell(events, entry) for entry in ENTRIES}
    assert len(set(found.values())) == 2


def test_an_entry_the_payload_lacks_has_the_cell_of_no_events(ds: Dataset) -> None:
    events = _scoring()
    revision = write_revision(ds, KEY, events)
    absent = ("", "seq_c")

    found = _cells(ds, _record(revision.origin_uuid), entries=(absent,))

    assert found == {absent: _own_cell(events, absent)}
    assert found[absent] != _own_cell(events, FIRST)


def test_the_first_event_of_an_entry_the_payload_lacked_changes_its_cell(
    ds: Dataset,
) -> None:
    events = _scoring()
    only_first = replace(events, sequences=events.sequences[:1])
    revision = write_revision(ds, KEY, only_first)
    record = _record(revision.origin_uuid)
    before = _cells(ds, record)

    _ = write_revision(ds, KEY, events)
    after = _cells(ds, record)

    assert after[FIRST] == before[FIRST]
    assert after[SECOND] != before[SECOND]


def test_a_record_reads_the_latest_revision_of_its_origin(ds: Dataset) -> None:
    first = write_revision(ds, KEY, _scoring())
    edited = _longer_groom(_scoring())
    _ = write_revision(ds, KEY, edited)

    found = _cells(ds, _record(first.origin_uuid, revision=first.revision))

    assert found[FIRST] == _own_cell(edited, FIRST)


def _masked_record(origin_uuid: str) -> BehaviorReadRecord:
    return _record(
        origin_uuid,
        categories=(CHASE, HUDDLE),
        label_format="multi_label_v1",
        remap={CHASE: HUDDLE},
        mask=(HUDDLE,),
    )


def _huddle_edit(events: BehaviorEventSet) -> BehaviorEventSet:
    def change(sequence: BehaviorSequence) -> BehaviorSequence:
        return replace(
            sequence,
            events=tuple(
                replace(event, end_frame=55) if event.category == HUDDLE else event
                for event in sequence.events
            ),
        )

    return _edit_sequence(events, FIRST, change)


@pytest.mark.parametrize("as_events", [False, True], ids=["revision", "events"])
def test_a_given_revision_replaces_the_latest_for_its_own_origin_alone(
    ds: Dataset, as_events: bool
) -> None:
    first = write_revision(ds, KEY, _scoring())
    _ = write_revision(ds, KEY, _longer_groom(_scoring()))
    other = index_a_second_origin(ds, BEHAVIOR_SERIES)
    given: Mapping[tuple[str, str], int | BehaviorEventSet] = {
        (first.origin_uuid, KEY): _scoring() if as_events else 1
    }
    own, linked = (
        BehaviorCompositionRead((_record(origin),))
        for origin in (first.origin_uuid, other)
    )

    latest = behavior_compositions(ds, own, ENTRIES)

    assert behavior_compositions(ds, own, ENTRIES, given=given) == {
        entry: _own_cell(_scoring(), entry) for entry in ENTRIES
    }
    assert latest != behavior_compositions(ds, own, ENTRIES, given=given)
    assert behavior_compositions(ds, linked, ENTRIES, given=given) == latest


def test_a_record_rebuilds_a_masked_remap_target_read_for_its_name(
    ds: Dataset,
) -> None:
    events = _scoring()
    read = categories_read(
        events.ethogram,
        (CHASE, HUDDLE),
        label_format="multi_label_v1",
        remap={CHASE: HUDDLE},
        mask=(HUDDLE,),
        behavior=None,
    )
    assert (read.events, read.names_only) == ((CHASE,), (HUDDLE,))
    revision = write_revision(ds, KEY, events)

    found = _cells(ds, _masked_record(revision.origin_uuid))

    assert found == {
        entry: _own_cell(events, entry, read=read.events, names=read.names_only)
        for entry in ENTRIES
    }


def test_the_events_of_a_masked_target_do_not_enter_the_rebuilt_cell(
    ds: Dataset,
) -> None:
    revision = write_revision(ds, KEY, _scoring())
    masked = _masked_record(revision.origin_uuid)
    unmasked = _record(revision.origin_uuid, categories=(CHASE, HUDDLE))
    masked_before = _cells(ds, masked)
    unmasked_before = _cells(ds, unmasked)

    _ = write_revision(ds, KEY, _huddle_edit(_scoring()))

    assert _cells(ds, masked) == masked_before
    assert _cells(ds, unmasked)[FIRST] != unmasked_before[FIRST]


def test_a_rename_of_a_masked_target_changes_the_rebuilt_cell(ds: Dataset) -> None:
    revision = write_revision(ds, KEY, _scoring())
    record = _masked_record(revision.origin_uuid)
    before = _cells(ds, record)

    renamed = _edit_category(_scoring(), HUDDLE, lambda item: replace(item, name="x"))
    _ = write_revision(ds, KEY, renamed)

    after = _cells(ds, record)
    assert after[FIRST] != before[FIRST]
    assert after[SECOND] != before[SECOND]


def test_a_deleted_category_changes_every_entry(ds: Dataset) -> None:
    events = _scoring()
    revision = write_revision(ds, KEY, events)
    record = _record(revision.origin_uuid)
    before = _cells(ds, record)

    def drop_huddles(sequence: BehaviorSequence) -> BehaviorSequence:
        return replace(
            sequence,
            events=tuple(
                event for event in sequence.events if event.category != HUDDLE
            ),
        )

    pruned = _edit_sequence(events, FIRST, drop_huddles)
    without = replace(
        pruned,
        ethogram=replace(
            pruned.ethogram,
            categories=tuple(
                item for item in pruned.ethogram.categories if item.id != HUDDLE
            ),
        ),
    )
    _ = write_revision(ds, KEY, without)

    after = _cells(ds, record)
    assert after[SECOND] != before[SECOND]
    assert after[FIRST] != before[FIRST]


def test_two_records_of_one_entry_join_in_the_cell(ds: Dataset) -> None:
    events = _scoring()
    revision = write_revision(ds, KEY, events)
    other = write_revision(ds, "8", events)
    first = _record(revision.origin_uuid)
    second = _record(other.origin_uuid, key="8", categories=(CHASE,))

    found = _cells(ds, second, first)

    assert found[FIRST] == behavior_cell(
        [
            (KEY, _part(events, entry=FIRST)),
            ("8", _part(events, entry=FIRST, read=(CHASE,))),
        ]
    )
    assert found == _cells(ds, first, second)


def test_a_revision_that_does_not_resolve_gives_a_blank_cell(ds: Dataset) -> None:
    found = _cells(ds, _record("no-such-dataset"))

    assert found == {entry: "" for entry in ENTRIES}


def test_one_revision_that_does_not_resolve_blanks_every_cell(ds: Dataset) -> None:
    revision = write_revision(ds, KEY, _scoring())

    found = _cells(
        ds, _record(revision.origin_uuid), _record("no-such-dataset", key="9")
    )

    assert found == {entry: "" for entry in ENTRIES}


def test_a_record_of_the_per_frame_reading_ignores_its_mask(ds: Dataset) -> None:
    events = _scoring()
    revision = write_revision(ds, KEY, events)

    found = _cells(ds, _record(revision.origin_uuid, mask=(HUDDLE,)))

    assert found == {entry: _own_cell(events, entry) for entry in ENTRIES}


def test_a_revision_whose_bytes_changed_gives_a_blank_cell(ds: Dataset) -> None:
    revision = write_revision(ds, KEY, _scoring())
    record = _record(revision.origin_uuid)
    assert all(_cells(ds, record).values())

    revision.path.write_text("tampered", encoding="utf-8")

    assert _cells(ds, record) == {entry: "" for entry in ENTRIES}


def test_a_revision_of_no_record_gives_no_cell(ds: Dataset) -> None:
    _ = write_revision(ds, KEY, _scoring())

    assert _cells(ds) == {entry: "" for entry in ENTRIES}


class _ReadCount:
    """Counts the parses of a revision's payload that the opener's reader makes."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.reads = 0

        def counted(path: str | Path) -> BehaviorEventSet:
            self.reads += 1
            return read_behavior_events(path)

        monkeypatch.setattr(revision_labels, "read_behavior_events", counted)


def test_a_payload_is_parsed_once_for_two_reads(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    revision = write_revision(ds, KEY, _scoring())
    record = _record(revision.origin_uuid)
    counted = _ReadCount(monkeypatch)

    first = _cells(ds, record)
    second = _cells(ds, record)

    assert first == second
    assert counted.reads == 1


def test_a_payload_is_parsed_again_after_a_revision_is_written(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    revision = write_revision(ds, KEY, _scoring())
    record = _record(revision.origin_uuid)
    counted = _ReadCount(monkeypatch)
    before = _cells(ds, record)

    _ = write_revision(ds, KEY, _longer_groom(_scoring()))
    after = _cells(ds, record)

    assert after != before
    assert counted.reads == 2


def _snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {
        str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_a_read_writes_nothing(ds: Dataset) -> None:
    revision = write_revision(ds, KEY, _scoring())
    record = _record(revision.origin_uuid)
    before = _snapshot(ds.base_dir)

    _ = _cells(ds, record)
    _ = _cells(ds, _record("no-such-dataset"))

    assert _snapshot(ds.base_dir) == before


def test_the_module_imports_no_behavior_module() -> None:
    statement = "import mosaic.core.pipeline.behavior_reads"

    assert modules_loaded_by(statement, ("mosaic.behavior",)) == []


# --- params.json -------------------------------------------------------------


def _document(records: list[BehaviorReadRecord] | None) -> dict[str, object]:
    scope: dict[str, object] = {"consumed_roots": [BEHAVIOR_ROOT]}
    if records is not None:
        scope["behavior_reads"] = [record.model_dump(mode="json") for record in records]
    return {"_scope": scope}


def test_a_params_file_without_behavior_reads_reads_as_before() -> None:
    params = RunParams.model_validate(_document(None))

    assert params.scope.behavior_reads == []
    assert params.behavior_composition_read() is None


def test_a_params_file_holds_the_records_it_names() -> None:
    record = _record("origin-1", mask=(HUDDLE,), remap={CHASE: HUDDLE})

    params = RunParams.model_validate(_document([record]))

    assert params.scope.behavior_reads == [record]
    assert params.behavior_composition_read() == BehaviorCompositionRead((record,))


def test_a_record_survives_its_json_form() -> None:
    record = _record(
        "origin-1", remap={CHASE: HUDDLE}, mask=(HUDDLE,), behavior="chase"
    )

    again = BehaviorReadRecord.model_validate_json(record.model_dump_json())

    assert again == record


# --- entry_compositions ------------------------------------------------------


@pytest.mark.parametrize(
    ("roots", "given", "added"),
    [
        ((BEHAVIOR_ROOT,), True, True),
        ((BEHAVIOR_ROOT,), False, False),
        ((), True, False),
        (("arenas",), True, False),
    ],
)
def test_entry_compositions_add_behavior_only_with_the_root_and_the_argument(
    ds: Dataset, roots: tuple[str, ...], given: bool, added: bool
) -> None:
    events = _scoring()
    revision = write_revision(ds, KEY, events)
    read = BehaviorCompositionRead((_record(revision.origin_uuid),))

    found = entry_compositions(ds, ENTRIES, roots, behavior=read if given else None)

    assert {entry: cells.get(BEHAVIOR_ROOT) for entry, cells in found.items()} == (
        {entry: _own_cell(events, entry) for entry in ENTRIES} if added else {}
    )


def test_entry_compositions_add_nothing_for_a_revision_that_does_not_resolve(
    ds: Dataset,
) -> None:
    read = BehaviorCompositionRead((_record("no-such-dataset"),))

    found = entry_compositions(ds, ENTRIES, (BEHAVIOR_ROOT,), behavior=read)

    assert not any(BEHAVIOR_ROOT in cells for cells in found.values())


# --- current_entry_cells -----------------------------------------------------


def _params(records: list[BehaviorReadRecord] | None) -> RunParams:
    return RunParams.model_validate(_document(records))


def test_current_entry_cells_build_the_cell_from_the_record(ds: Dataset) -> None:
    events = _scoring()
    revision = write_revision(ds, KEY, events)
    params = _params([_record(revision.origin_uuid)])

    cells, _ = current_entry_cells(DriftReads(ds), params, list(ENTRIES))

    assert {entry: cells[entry].roots for entry in ENTRIES} == {
        entry: _own_cell(events, entry) for entry in ENTRIES
    }


def test_given_cells_replace_the_read_of_the_record(ds: Dataset) -> None:
    revision = write_revision(ds, KEY, _scoring())
    params = _params([_record(revision.origin_uuid)])

    cells, _ = current_entry_cells(
        DriftReads(ds),
        params,
        list(ENTRIES),
        behavior_cells={FIRST: "given-cell"},
    )

    assert cells[FIRST].roots == "given-cell"
    assert cells[SECOND].roots == ""


def test_a_run_that_declares_behavior_and_reads_no_revision_is_served(
    ds: Dataset,
) -> None:
    _ = write_revision(ds, KEY, _scoring())

    cells, _ = current_entry_cells(DriftReads(ds), _params(None), list(ENTRIES))

    assert {cells[entry].roots for entry in ENTRIES} == {""}
    assert cached_entry_disposition("", cells[FIRST].roots) == "undetectable"


def test_a_record_that_does_not_resolve_leaves_the_cell_blank(ds: Dataset) -> None:
    params = _params([_record("no-such-dataset")])

    cells, _ = current_entry_cells(DriftReads(ds), params, list(ENTRIES))

    assert {cells[entry].roots for entry in ENTRIES} == {""}


def test_an_edit_of_a_read_event_recomputes_the_entry_it_touches(ds: Dataset) -> None:
    revision = write_revision(ds, KEY, _scoring())
    params = _params([_record(revision.origin_uuid)])
    before, _ = current_entry_cells(DriftReads(ds), params, list(ENTRIES))

    _ = write_revision(ds, KEY, _longer_groom(_scoring()))
    after, _ = current_entry_cells(DriftReads(ds), params, list(ENTRIES))

    assert cached_entry_disposition(before[FIRST].roots, after[FIRST].roots) == (
        "recompute"
    )
    assert cached_entry_disposition(before[SECOND].roots, after[SECOND].roots) == (
        "serve"
    )


# --- provenance ----------------------------------------------------------------


class _BehaviorReader(PlainFeature):
    """A per-entry feature that declares the ``behavior`` root."""

    name = "prov-behavior-reader"
    accepts_overlap = False
    consumed_roots: tuple[str, ...] = (BEHAVIOR_ROOT,)


class _PlainReader(PlainFeature):
    name = "prov-behavior-undeclared"
    accepts_overlap = False


def _verdicts(reached: pd.DataFrame, name: str) -> dict[str, str]:
    rows = reached[(reached["kind"] == "features") & (reached["name"] == name)]
    return dict(zip(rows["sequence"], rows["verdict"], strict=True))


def _record_a_read(
    ds: Dataset, storage: str, run_id: str, cells: dict[Entry, str]
) -> None:
    """Give the run the record of one revision read and each row its cell."""
    root = feature_run_root(ds, storage, run_id)
    document = json.loads((root / "params.json").read_text(encoding="utf-8"))
    origin = ds.uuid or ""
    record = _record(origin)
    document["_scope"]["behavior_reads"] = [record.model_dump(mode="json")]
    write_run_params(root, document)
    path = feature_index_path(ds, storage)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows["consumed_composition"] = [
        cells[(g, s)] for g, s in zip(rows["group"], rows["sequence"], strict=True)
    ]
    rows.to_csv(path, index=False)


def test_a_reader_reads_current_before_an_edit_and_drifted_after_it(
    ds: Dataset,
) -> None:
    events = _scoring()
    _ = write_revision(ds, KEY, events)
    result = run_feature(ds, _BehaviorReader())
    storage = result.feature
    _record_a_read(
        ds, storage, str(result.run_id), {e: _own_cell(events, e) for e in ENTRIES}
    )

    before = reached_by(ds, list(ENTRIES), BEHAVIOR_ROOT)
    _ = write_revision(ds, KEY, _longer_groom(events))
    after = reached_by(ds, list(ENTRIES), BEHAVIOR_ROOT)

    assert _verdicts(before, storage) == {"seq_a": "current", "seq_b": "current"}
    assert _verdicts(after, storage) == {"seq_a": "drifted", "seq_b": "current"}


def test_a_feature_that_declares_no_behavior_root_is_not_reached(ds: Dataset) -> None:
    _ = write_revision(ds, KEY, _scoring())
    _ = run_feature(ds, _PlainReader())

    assert reached_by(ds, list(ENTRIES), BEHAVIOR_ROOT).empty


def test_a_run_that_reads_no_revision_reads_unknown(ds: Dataset) -> None:
    _ = write_revision(ds, KEY, _scoring())
    result = run_feature(ds, _BehaviorReader())

    reached = reached_by(ds, list(ENTRIES), BEHAVIOR_ROOT)

    assert set(_verdicts(reached, result.feature).values()) == {"unknown"}


# --- the run's identity --------------------------------------------------------


class _ScopedBehaviorReader(PlainFeature):
    """A scope-dependent stand-in that declares the ``behavior`` and ``arenas`` roots."""

    name = "behavior-and-arenas-scoped"
    scope_dependent = True
    accepts_overlap = False
    consumed_roots: tuple[str, ...] = ("arenas", BEHAVIOR_ROOT)


def _scope(arenas: str, behavior: str) -> ResolvedScope:
    return ResolvedScope(
        entries=set(ENTRIES),
        compositions={
            entry: {"arenas": arenas, BEHAVIOR_ROOT: behavior} for entry in ENTRIES
        },
    )


def test_a_scoped_identity_moves_with_arenas_and_stays_with_behavior() -> None:
    reader = _ScopedBehaviorReader()
    base = compute_run_id(reader, None, None, _scope("layout-a", "values-a"))

    assert compute_run_id(reader, None, None, _scope("layout-a", "values-b")) == base
    assert compute_run_id(reader, None, None, _scope("layout-b", "values-a")) != base


def test_declaring_behavior_adds_nothing_to_a_scoped_identity() -> None:
    declared = _ScopedBehaviorReader()
    undeclared = _ScopedBehaviorReader()
    undeclared.consumed_roots = ("arenas",)
    scope = _scope("layout-a", "values-a")

    assert compute_run_id(declared, None, None, scope) == compute_run_id(
        undeclared, None, None, scope
    )
