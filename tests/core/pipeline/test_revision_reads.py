"""A labels source that reads scoring revisions: its fields, its resolution and its identity.

A source with ``revisions`` reads the ``behavior`` series in place of the labels
index. ``resolve_labels_source`` resolves it once, to the lookup a reader opens, the
identity terms of the run and the records of what the run read, and refuses what no
reader can open.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import ClassVar, Final

import pandas as pd
import pytest
from pydantic import Field, ValidationError

from mosaic.core.annotations.behavior_events import (
    BehaviorEventSet,
    BehaviorSequence,
    behavior_events_payload,
)
from mosaic.core.dataset import Dataset
from mosaic.core.entry import Entry, make_entry_key
from mosaic.core.params import Params
from mosaic.core.pipeline import label_series_index
from mosaic.core.pipeline._utils import ResolvedScope
from mosaic.core.pipeline.behavior_reads import (
    BEHAVIOR_ROOT,
    BehaviorCompositionRead,
    behavior_compositions,
    behavior_root_problem,
    dataset_part,
    entry_part,
    part_digest,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.index import (
    drifted_entries,
    feature_run_root,
    recorded_consumption,
)
from mosaic.core.pipeline.inventory import FeatureRunRef, inventory
from mosaic.core.pipeline.inventory.model import AnyRecord
from mosaic.core.pipeline.inventory.params import BehaviorReadRecord, read_run_params
from mosaic.core.pipeline.label_controls import LABEL_CONTROL_FIELDS
from mosaic.core.pipeline.label_series import LabelRevisionRef
from mosaic.core.pipeline.labels_source import (
    ResolvedLabelsSource,
    behavior_cells_now,
    labels_kinds_read,
    resolve_labels_source,
)
from mosaic.core.pipeline.ops import IdentityDeferred
from mosaic.core.pipeline.run import (
    resolve_feature_identity,
    run_feature,
)
from mosaic.core.pipeline.storage_names import derive_storage_name
from mosaic.core.pipeline.types import (
    DependencyLookup,
    GroundTruthLabelsSource,
    Inputs,
    InputStream,
    Result,
)
from mosaic.core.revision_labels import RevisionLabels, open_label_arrays
from mosaic.core.scope import Scope
from tests.helpers import (
    FIRST_VARIANT,
    SECOND_VARIANT,
    FittingRevisionReader,
    LabelsClassifier,
    PlainFeature,
    RunMode,
    add_feature_run,
    add_tracks_table,
    add_tracks_variant,
    all_logged_events,
    assert_ran_in_mode,
    event_set,
    latest_events,
    latest_snapshot,
    make_dataset,
    run_modes,
    track_table,
    tracks_edge,
    write_revision,
    write_run_params,
)

FIRST: Final[Entry] = ("", "day1-cage3")
SECOND: Final[Entry] = ("g1", "day2-cage1")
KEY: Final = "7"
CHASE, HUDDLE, GROOM, FLINCH = 11, 12, 13, 14
FIELD: Final = "labels"


class RevisionReader(LabelsClassifier):
    """A scope-free reader that declares the ``behavior`` root."""

    name = "revision-reader"
    consumed_roots: tuple[str, ...] = (BEHAVIOR_ROOT,)


class ScopedRevisionReader(RevisionReader):
    """The same reader, scope dependent."""

    name = "scoped-revision-reader"
    scope_dependent = True


class MultiLabelRevisionReader(RevisionReader):
    """The same reader, which reads revisions as multi-label bouts."""

    name = "multi-label-revision-reader"
    multi_label_reader: ClassVar[bool] = True


class RootlessReader(RevisionReader):
    """A reader that does not declare the root."""

    name = "rootless-reader"
    consumed_roots: tuple[str, ...] = ()


type Edit = Callable[[BehaviorEventSet], BehaviorEventSet]


def _feature(
    kind: type[RevisionReader] = RevisionReader, **labels: object
) -> RevisionReader:
    revisions = labels.pop("revisions", [{"key": KEY}])
    return kind(params={FIELD: {"revisions": revisions, **labels}})


def _source(feature: RevisionReader) -> GroundTruthLabelsSource:
    source = feature.params.labels
    assert isinstance(source, GroundTruthLabelsSource)
    return source


def _scope(
    *entries: Entry, variants: tuple[str, ...] = (FIRST_VARIANT,)
) -> ResolvedScope:
    return ResolvedScope(
        entries=set(entries or (FIRST, SECOND)), tracks_variants=variants
    )


def _resolve(
    ds: Dataset,
    feature: RevisionReader,
    scope: ResolvedScope | None = None,
    *,
    upstream_runs: Sequence[tuple[str, str | None]] = (),
    scoring_revisions: Mapping[str, int] | None = None,
    scoring_payloads: Mapping[str, bytes] | None = None,
) -> ResolvedLabelsSource:
    return resolve_labels_source(
        ds,
        feature,
        FIELD,
        _source(feature),
        scope=scope or _scope(),
        upstream_runs=upstream_runs,
        scoring_revisions=scoring_revisions,
        scoring_payloads=scoring_payloads,
    )


def _digests(resolved: ResolvedLabelsSource) -> tuple[str, ...]:
    return tuple(term.digest for term in resolved.terms)


def _entry(resolved: ResolvedLabelsSource, entry: Entry) -> RevisionLabels:
    answer = resolved.lookup[entry]
    assert isinstance(answer, RevisionLabels)
    return answer


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    dataset = make_dataset(tmp_path / "project", name="project")
    write_revision(dataset, KEY, event_set(sequences=2))
    return dataset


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


def _longer_chase(events: BehaviorEventSet) -> BehaviorEventSet:
    def change(sequence: BehaviorSequence) -> BehaviorSequence:
        first, *rest = sequence.events
        return replace(
            sequence, events=(replace(first, end_frame=first.end_frame - 5), *rest)
        )

    return _edit_sequence(events, FIRST, change)


def _edit_other_sequence(events: BehaviorEventSet) -> BehaviorEventSet:
    def change(sequence: BehaviorSequence) -> BehaviorSequence:
        (only,) = sequence.events
        return replace(sequence, events=(replace(only, end_frame=only.end_frame - 5),))

    return _edit_sequence(events, SECOND, change)


def _other_variant_link(events: BehaviorEventSet) -> BehaviorEventSet:
    def change(sequence: BehaviorSequence) -> BehaviorSequence:
        first, *rest = sequence.individuals
        links = {**first.links, SECOND_VARIANT: (3, 9)}
        return replace(sequence, individuals=(replace(first, links=links), *rest))

    return _edit_sequence(events, FIRST, change)


def _modifier(events: BehaviorEventSet) -> BehaviorEventSet:
    def change(sequence: BehaviorSequence) -> BehaviorSequence:
        first, *rest = sequence.events
        return replace(sequence, events=(replace(first, modifiers={"5": "low"}), *rest))

    return _edit_sequence(events, FIRST, change)


def _point_event(events: BehaviorEventSet) -> BehaviorEventSet:
    def change(sequence: BehaviorSequence) -> BehaviorSequence:
        moved = tuple(
            replace(event, start_frame=21, end_frame=21)
            if event.category == FLINCH
            else event
            for event in sequence.events
        )
        return replace(sequence, events=moved)

    return _edit_sequence(events, FIRST, change)


def _huddle_edit(events: BehaviorEventSet) -> BehaviorEventSet:
    def change(sequence: BehaviorSequence) -> BehaviorSequence:
        moved = tuple(
            replace(event, end_frame=event.end_frame - 1)
            if event.category == HUDDLE
            else event
            for event in sequence.events
        )
        return replace(sequence, events=moved)

    return _edit_sequence(events, FIRST, change)


def _rename_chase(events: BehaviorEventSet) -> BehaviorEventSet:
    categories = tuple(
        replace(category, name="pursue") if category.id == CHASE else category
        for category in events.ethogram.categories
    )
    return replace(events, ethogram=replace(events.ethogram, categories=categories))


def _identity(
    ds: Dataset, feature: RevisionReader, *entries: Entry, variant: str = FIRST_VARIANT
) -> str:
    run_id, _ = resolve_feature_identity(
        ds,
        feature,
        scope=Scope(entries=list(entries or (FIRST, SECOND))),
        tracks_run_id=variant,
    )
    return run_id


# --- The source's fields ---------------------------------------------------------


def test_the_control_fields_do_not_gain_the_revision_fields() -> None:
    assert LABEL_CONTROL_FIELDS == ("remap", "mask", "behavior")


def test_revisions_beside_another_kind_are_refused() -> None:
    with pytest.raises(ValidationError, match="revisions.*behavior"):
        GroundTruthLabelsSource(kind="id_tags", revisions=(LabelRevisionRef(key=KEY),))


def test_an_empty_revisions_tuple_is_refused() -> None:
    with pytest.raises(ValidationError, match="at least one"):
        GroundTruthLabelsSource(revisions=())


def test_categories_without_revisions_are_refused() -> None:
    with pytest.raises(ValidationError, match="categories.*revisions"):
        GroundTruthLabelsSource(categories=(11,))


def test_an_empty_categories_tuple_is_refused() -> None:
    with pytest.raises(ValidationError, match="categories"):
        GroundTruthLabelsSource(revisions=(LabelRevisionRef(key=KEY),), categories=())


def test_categories_are_sorted_without_repeats() -> None:
    source = GroundTruthLabelsSource(
        revisions=(LabelRevisionRef(key=KEY),), categories=(13, 11, 13)
    )

    assert source.categories == (11, 13)


def test_the_fields_default_to_unset() -> None:
    source = GroundTruthLabelsSource()

    assert source.revisions is None
    assert source.categories is None


def test_the_identity_dump_drops_the_revision_fields() -> None:
    plain = GroundTruthLabelsSource(remap={11: 12})
    revisions = GroundTruthLabelsSource(
        remap={11: 12},
        revisions=(LabelRevisionRef(key=KEY, revision=3),),
        categories=(11, 13),
    )

    assert revisions.identity_dump() == plain.identity_dump()
    assert "revisions" not in revisions.identity_dump()
    assert "categories" not in revisions.identity_dump()


def test_a_source_with_revisions_is_left_out_of_the_kinds_read() -> None:
    feature = _feature()

    assert labels_kinds_read(feature) == ()


def test_a_source_without_revisions_stays_in_the_kinds_read() -> None:
    feature = RevisionReader(params={FIELD: {"kind": "behavior"}})

    assert labels_kinds_read(feature) == ("behavior",)


def test_a_feature_without_the_root_has_a_problem() -> None:
    problem = behavior_root_problem(RootlessReader())

    assert problem is not None
    assert BEHAVIOR_ROOT in problem
    assert behavior_root_problem(RevisionReader()) is None


# --- The resolution --------------------------------------------------------------


def test_the_resolution_reads_the_latest_revision_by_default(ds: Dataset) -> None:
    write_revision(ds, KEY, _longer_chase(event_set(sequences=2)))

    resolved = _resolve(ds, _feature())

    (term,) = resolved.terms
    assert (term.series, term.key, term.revision) == ("behavior", KEY, 2)
    assert term.origin_uuid == ds.uuid


def test_a_reference_reads_its_own_revision_first(ds: Dataset) -> None:
    write_revision(ds, KEY, _longer_chase(event_set(sequences=2)))
    feature = _feature(revisions=[{"key": KEY, "revision": 1}])

    resolved = _resolve(ds, feature, scoring_revisions={KEY: 2})

    assert [term.revision for term in resolved.terms] == [1]


def test_the_revision_of_the_plan_stands_before_the_latest(ds: Dataset) -> None:
    write_revision(ds, KEY, _longer_chase(event_set(sequences=2)))

    resolved = _resolve(ds, _feature(), scoring_revisions={KEY: 1})

    assert [term.revision for term in resolved.terms] == [1]


def test_a_payload_stands_in_for_a_revision_not_written_yet(ds: Dataset) -> None:
    edited = _longer_chase(event_set(sequences=2))
    payload = behavior_events_payload(edited)

    in_place = _resolve(ds, _feature(), scoring_payloads={KEY: payload})
    write_revision(ds, KEY, edited)
    written = _resolve(ds, _feature())

    (stand_in,) = in_place.terms
    (saved,) = written.terms
    assert stand_in.revision == 0
    assert stand_in.digest == saved.digest
    assert stand_in.payload_digest == saved.payload_digest
    assert in_place.records[0].revision is None
    with pytest.raises(ValueError, match="not written"):
        _ = in_place.lookup


def test_the_revision_of_the_plan_stands_before_a_payload(ds: Dataset) -> None:
    payload = behavior_events_payload(_longer_chase(event_set(sequences=2)))

    resolved = _resolve(
        ds, _feature(), scoring_revisions={KEY: 1}, scoring_payloads={KEY: payload}
    )

    assert [term.revision for term in resolved.terms] == [1]


def test_a_key_with_no_revision_defers_the_identity(ds: Dataset) -> None:
    with pytest.raises(IdentityDeferred, match="nobody"):
        _ = _resolve(ds, _feature(revisions=[{"key": "nobody"}]))


def test_each_revision_digest_is_checked_once_at_resolution(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    measured: list[Path] = []
    original = label_series_index.file_digest

    def counting(path: Path, *, chunk: int = 1 << 20) -> str:
        measured.append(path)
        return original(path, chunk=chunk)

    monkeypatch.setattr(label_series_index, "file_digest", counting)

    resolved = _resolve(ds, _feature())
    _ = resolved.lookup
    _ = resolved.terms

    assert len(measured) == 1


def test_the_lookup_answers_each_entry_of_the_scope_the_payload_holds(
    ds: Dataset,
) -> None:
    scope = _scope(FIRST, SECOND, ("", "without-events"))

    resolved = _resolve(ds, _feature(), scope)

    assert set(resolved.lookup) == {FIRST, SECOND}
    answer = _entry(resolved, FIRST)
    (term,) = resolved.terms
    assert answer.key == KEY
    assert answer.revision == term.revision
    assert answer.digest == term.payload_digest
    assert answer.entry == FIRST
    assert answer.tracks_run_id == FIRST_VARIANT
    assert answer.categories == (CHASE, HUDDLE, GROOM)
    assert answer.remap is None
    assert answer.label_format == "individual_pair_v1"
    assert answer.payload.is_file()


def test_the_lookup_of_an_unset_selector_is_the_run_s_entries(ds: Dataset) -> None:
    resolved = _resolve(ds, _feature(), _scope(FIRST))

    assert set(resolved.lookup) == {FIRST}


def test_the_lookup_of_a_set_selector_lists_what_it_selects(ds: Dataset) -> None:
    scope = replace(_scope(FIRST), selector=Scope(entries=[FIRST, SECOND]))

    resolved = _resolve(ds, _feature(), scope)

    assert set(resolved.lookup) == {FIRST, SECOND}


def test_a_source_with_revisions_is_not_resolved_without_a_scope(ds: Dataset) -> None:
    feature = _feature()

    with pytest.raises(ValueError, match="resolved over a run's scope"):
        _ = resolve_labels_source(ds, feature, FIELD, _source(feature))


def test_an_entry_of_the_lookup_opens_as_a_label_file(ds: Dataset) -> None:
    resolved = _resolve(ds, _feature(categories=[CHASE]))

    arrays = open_label_arrays(resolved.lookup[FIRST])

    assert arrays["label_ids"].tolist() == [0, CHASE]


def test_the_reading_follows_the_source_s_behavior_or_the_feature(ds: Dataset) -> None:
    by_source = _resolve(ds, _feature(behavior="chase"))
    by_feature = _resolve(ds, _feature(MultiLabelRevisionReader))
    per_frame = _resolve(ds, _feature())

    assert _entry(by_source, FIRST).label_format == "multi_label_v1"
    assert _entry(by_feature, FIRST).label_format == "multi_label_v1"
    assert _entry(per_frame, FIRST).label_format == "individual_pair_v1"
    assert [record.label_format for record in by_source.records] == ["multi_label_v1"]


def test_a_record_names_what_the_run_read(ds: Dataset) -> None:
    feature = _feature(categories=[CHASE, GROOM], remap={GROOM: CHASE}, mask=[CHASE])

    resolved = _resolve(ds, feature)

    (record,) = resolved.records
    (term,) = resolved.terms
    assert record.key == KEY
    assert record.origin_uuid == term.origin_uuid
    assert record.revision == term.revision
    assert record.categories == [CHASE, GROOM]
    assert record.label_format == "individual_pair_v1"
    assert record.tracks_run_id == FIRST_VARIANT
    assert record.remap == {GROOM: CHASE}
    assert record.mask == [CHASE]
    assert record.behavior is None
    assert _entry(resolved, FIRST).remap == {GROOM: CHASE}


def test_the_multi_label_record_holds_the_ids_read_for_a_name_alone(
    ds: Dataset,
) -> None:
    feature = _feature(
        MultiLabelRevisionReader,
        remap={GROOM: HUDDLE},
        mask=[HUDDLE],
        categories=[GROOM, HUDDLE],
    )

    resolved = _resolve(ds, feature)

    assert resolved.records[0].categories == [HUDDLE, GROOM]


def test_the_entry_parts_are_the_ones_the_cache_check_rebuilds(ds: Dataset) -> None:
    events = event_set(sequences=2)
    resolved = _resolve(ds, _feature())

    read = (CHASE, HUDDLE, GROOM)
    expected = part_digest(
        dataset_part(events, read, ()), entry_part(events, FIRST, FIRST_VARIANT, read)
    )
    assert resolved.parts_of(FIRST) == ((KEY, expected),)
    assert resolved.parts_of(SECOND) != resolved.parts_of(FIRST)


def test_the_losses_of_each_entry_are_counted_over_what_the_run_reads(
    ds: Dataset,
) -> None:
    resolved = _resolve(
        ds, _feature(), _scope(FIRST, SECOND, variants=(SECOND_VARIANT,))
    )

    assert resolved.losses[FIRST].unlinked_events == 3
    assert resolved.losses[SECOND].unlinked_events == 1


# --- The refusals ------------------------------------------------------------------


def test_a_feature_without_the_root_is_refused(ds: Dataset) -> None:
    with pytest.raises(ValueError, match=BEHAVIOR_ROOT):
        _ = _resolve(ds, _feature(RootlessReader))


@pytest.mark.parametrize("category", [FLINCH, 99])
def test_a_selection_outside_the_interval_categories_is_refused(
    ds: Dataset, category: int
) -> None:
    with pytest.raises(ValueError, match=rf"categories names {category}"):
        _ = _resolve(ds, _feature(categories=[category]))


def test_a_remap_key_outside_the_reading_s_ids_is_refused(ds: Dataset) -> None:
    with pytest.raises(ValueError, match="remap names 99"):
        _ = _resolve(ds, _feature(remap={99: CHASE}))


def test_a_remap_key_outside_the_selection_is_refused(ds: Dataset) -> None:
    with pytest.raises(ValueError, match=f"remap names {GROOM}"):
        _ = _resolve(ds, _feature(categories=[CHASE], remap={GROOM: CHASE}))


def test_a_mask_id_outside_the_reading_s_ids_is_refused(ds: Dataset) -> None:
    with pytest.raises(ValueError, match="mask names 99"):
        _ = _resolve(ds, _feature(mask=[99]))


def test_the_per_frame_reading_holds_none_among_its_ids(ds: Dataset) -> None:
    resolved = _resolve(ds, _feature(remap={CHASE: 0}, mask=[]))

    assert resolved.records[0].remap == {CHASE: 0}


def test_the_multi_label_reading_does_not_hold_none_among_its_ids(ds: Dataset) -> None:
    with pytest.raises(ValueError, match="mask names 0"):
        _ = _resolve(ds, _feature(MultiLabelRevisionReader, mask=[0]))


def test_a_multi_label_remap_target_outside_the_selection_is_refused(
    ds: Dataset,
) -> None:
    feature = _feature(
        MultiLabelRevisionReader, categories=[CHASE, GROOM], remap={GROOM: HUDDLE}
    )

    with pytest.raises(ValueError, match=f"remap sends {GROOM} to {HUDDLE}"):
        _ = _resolve(ds, feature)


def test_the_per_frame_reading_accepts_a_remap_target_outside_the_selection(
    ds: Dataset,
) -> None:
    resolved = _resolve(ds, _feature(categories=[CHASE, GROOM], remap={GROOM: HUDDLE}))

    assert resolved.records[0].remap == {GROOM: HUDDLE}


def _second_key(ds: Dataset, events: BehaviorEventSet) -> Dataset:
    write_revision(ds, "8", events)
    return ds


def test_two_revisions_sharing_a_dataset_entry_are_refused(ds: Dataset) -> None:
    _ = _second_key(ds, event_set(sequences=1))
    feature = _feature(revisions=[{"key": KEY}, {"key": "8"}])

    with pytest.raises(ValueError, match="share the entry"):
        _ = _resolve(ds, feature)


def test_two_revisions_whose_ethograms_differ_are_refused(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path / "two", name="two")
    both = event_set(sequences=2)
    first, second = both.sequences
    write_revision(dataset, KEY, replace(both, sequences=(first,)))
    other = replace(both.ethogram, categories=both.ethogram.categories[:3])
    write_revision(dataset, "8", replace(both, ethogram=other, sequences=(second,)))
    feature = _feature(revisions=[{"key": KEY}, {"key": "8"}])

    with pytest.raises(ValueError, match="ethogram"):
        _ = _resolve(dataset, feature)


def test_two_revisions_of_disjoint_entries_with_one_ethogram_are_read(
    tmp_path: Path,
) -> None:
    dataset = make_dataset(tmp_path / "disjoint", name="disjoint")
    both = event_set(sequences=2)
    first, second = both.sequences
    write_revision(dataset, KEY, replace(both, sequences=(first,)))
    write_revision(dataset, "8", replace(both, sequences=(second,)))
    feature = _feature(revisions=[{"key": KEY}, {"key": "8"}])

    resolved = _resolve(dataset, feature)

    assert {term.key for term in resolved.terms} == {KEY, "8"}
    assert set(resolved.lookup) == {FIRST, SECOND}
    assert _entry(resolved, SECOND).key == "8"
    assert [pair[0] for pair in resolved.parts_of(FIRST)] == [KEY, "8"]


def test_a_set_of_two_tracks_variants_is_refused(ds: Dataset) -> None:
    with pytest.raises(ValueError, match="more than one tracks variant") as refused:
        _ = _resolve(ds, _feature(), _scope(variants=(FIRST_VARIANT, SECOND_VARIANT)))

    message = str(refused.value)
    assert "align-views over the classifiers, or use converted labels" in message
    assert "tracks input alone" in message
    assert "tracks_run_id" in message


def test_an_empty_set_of_tracks_variants_is_refused(ds: Dataset) -> None:
    with pytest.raises(ValueError, match="no tracks variant"):
        _ = _resolve(ds, _feature(), _scope(variants=()))


UPSTREAM: Final = (("ghost-feature", "0.1-0123456789"),)


def _upstream_run(ds: Dataset, variant: str) -> tuple[tuple[str, str], ...]:
    """A run of a feature that read *variant*, as the ``(storage, run_id)`` it is named by."""
    root = add_feature_run(ds, "upstream", "0.1-1111111111")
    write_run_params(root, {"_inputs": ["tracks"], "_resolved": [tracks_edge(variant)]})
    return (("upstream", "0.1-1111111111"),)


def test_the_variant_of_a_result_reader_is_the_one_its_upstream_run_read(
    ds: Dataset,
) -> None:
    upstream = _upstream_run(ds, FIRST_VARIANT)

    resolved = _resolve(ds, _feature(), _scope(variants=()), upstream_runs=upstream)

    assert resolved.tracks_variant == FIRST_VARIANT
    assert _entry(resolved, FIRST).tracks_run_id == FIRST_VARIANT


def test_an_upstream_run_that_read_another_variant_makes_two(ds: Dataset) -> None:
    upstream = _upstream_run(ds, SECOND_VARIANT)

    with pytest.raises(ValueError, match="more than one tracks variant"):
        _ = _resolve(ds, _feature(), _scope(), upstream_runs=upstream)


def test_an_unknown_variant_defers_a_scope_dependent_reader(ds: Dataset) -> None:
    with pytest.raises(IdentityDeferred, match="ghost-feature"):
        _ = _resolve(
            ds,
            _feature(ScopedRevisionReader),
            _scope(variants=()),
            upstream_runs=UPSTREAM,
        )


def test_the_unknown_run_is_the_one_the_message_names(ds: Dataset) -> None:
    known = _upstream_run(ds, FIRST_VARIANT)

    with pytest.raises(IdentityDeferred, match="ghost-feature") as raised:
        _ = _resolve(
            ds,
            _feature(ScopedRevisionReader),
            _scope(variants=()),
            upstream_runs=(*known, *UPSTREAM),
        )

    assert "upstream" not in str(raised.value)


def test_an_unknown_variant_resolves_a_scope_free_reader_without_links(
    ds: Dataset,
) -> None:
    known = _resolve(ds, _feature())

    unknown = _resolve(ds, _feature(), _scope(variants=()), upstream_runs=UPSTREAM)

    assert unknown.terms == known.terms
    with pytest.raises(ValueError, match="ghost-feature"):
        _ = unknown.lookup


# --- The run's identifier ------------------------------------------------------------


@pytest.fixture(params=[RevisionReader, ScopedRevisionReader], ids=["free", "scoped"])
def reader(request: pytest.FixtureRequest) -> type[RevisionReader]:
    return request.param


def _rerun(
    ds: Dataset, kind: type[RevisionReader], edit: Edit, **labels: object
) -> tuple[str, str]:
    feature = _feature(kind, **labels)
    before = _identity(ds, feature, FIRST)
    write_revision(ds, KEY, edit(event_set(sequences=2)))
    return before, _identity(ds, feature, FIRST)


@pytest.mark.parametrize(
    "edit",
    [_edit_other_sequence, _other_variant_link, _modifier, _point_event],
    ids=["another-sequence", "another-variant-link", "modifier", "point-event"],
)
def test_an_edit_of_what_a_run_does_not_read_keeps_its_id(
    ds: Dataset, reader: type[RevisionReader], edit: Edit
) -> None:
    before, after = _rerun(ds, reader, edit)

    assert before == after


def test_an_edit_of_an_unread_category_keeps_the_id(
    ds: Dataset, reader: type[RevisionReader]
) -> None:
    before, after = _rerun(ds, reader, _huddle_edit, categories=[CHASE, GROOM])

    assert before == after


def test_a_rename_of_a_read_category_changes_the_id(
    ds: Dataset, reader: type[RevisionReader]
) -> None:
    before, after = _rerun(ds, reader, _rename_chase)

    assert before != after


def test_an_event_edit_keeps_the_id_of_a_scope_free_reader(ds: Dataset) -> None:
    before, after = _rerun(ds, RevisionReader, _longer_chase)

    assert before == after


def test_an_event_edit_changes_the_id_of_a_scope_dependent_reader(ds: Dataset) -> None:
    before, after = _rerun(ds, ScopedRevisionReader, _longer_chase)

    assert before != after


def test_a_scope_dependent_reader_hashes_every_entry_a_selector_selects(
    ds: Dataset,
) -> None:
    scope = replace(_scope(FIRST), selector=Scope(entries=[FIRST, SECOND]))
    feature = _feature(ScopedRevisionReader)
    before = _digests(_resolve(ds, feature, scope))

    write_revision(ds, KEY, _edit_other_sequence(event_set(sequences=2)))
    after = _digests(_resolve(ds, feature, scope))

    assert before != after


def test_a_scope_dependent_reader_hashes_each_entry_of_the_run(ds: Dataset) -> None:
    feature = _feature(ScopedRevisionReader)
    without_events = ("", "without-events")

    narrow = _digests(_resolve(ds, feature, _scope(FIRST)))
    wide = _digests(_resolve(ds, feature, _scope(FIRST, without_events)))

    assert narrow != wide


def test_an_unset_selector_hashes_the_run_s_entries_only(ds: Dataset) -> None:
    feature = _feature(ScopedRevisionReader)
    before = _digests(_resolve(ds, feature, _scope(FIRST)))

    write_revision(ds, KEY, _edit_other_sequence(event_set(sequences=2)))
    after = _digests(_resolve(ds, feature, _scope(FIRST)))

    assert before == after


def test_a_scope_free_reader_has_one_id_for_every_scope(ds: Dataset) -> None:
    feature = _feature()

    assert _identity(ds, feature, FIRST) == _identity(ds, feature, FIRST, SECOND)


def test_an_unset_and_a_full_selection_give_one_id(
    ds: Dataset, reader: type[RevisionReader]
) -> None:
    unset = _identity(ds, _feature(reader))
    full = _identity(ds, _feature(reader, categories=[CHASE, HUDDLE, GROOM]))

    assert unset == full


def test_a_narrower_selection_gives_another_id(
    ds: Dataset, reader: type[RevisionReader]
) -> None:
    assert _identity(ds, _feature(reader)) != _identity(
        ds, _feature(reader, categories=[CHASE])
    )


def test_the_revision_number_and_origin_are_not_hashed(ds: Dataset) -> None:
    feature = _feature()
    first = _identity(ds, feature)

    write_revision(ds, KEY, event_set(sequences=2))

    assert _identity(ds, feature) == first


def test_the_identity_names_the_terms_of_the_revision_and_no_labels_variant(
    ds: Dataset,
) -> None:
    _, resolved = resolve_feature_identity(
        ds, _feature(), scope=Scope(entries=[FIRST]), tracks_run_id=FIRST_VARIANT
    )

    (term,) = resolved.label_revisions
    assert term.series == "behavior"
    assert resolved.labels_variants == ()
    assert resolved.labels_content == ()


# --- A run's reads ---------------------------------------------------------------


class StampingReader(RevisionReader):
    """A scope-free reader that records the lookup it is handed and each entry it applies."""

    name = "stamping-revision-reader"

    def __init__(
        self,
        inputs: LabelsClassifier.Inputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        super().__init__(inputs, params)
        self.applied: list[Entry] = []
        self.lookup: DependencyLookup = {}

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self.lookup = dependency_lookups.get(FIELD, {})
        return True

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        self.applied.append((str(df["group"].iloc[0]), str(df["sequence"].iloc[0])))
        return df


class RacingReader(StampingReader):
    """The same reader, which writes the next revision when handed the dataset after its resolution."""

    def bind_dataset(self, ds: Dataset) -> None:
        _ = write_revision(ds, KEY, _longer_chase(event_set(sequences=2)))


@pytest.fixture
def run_ds(ds: Dataset) -> Dataset:
    """``ds`` with a track table of one tracks variant for each sequence of the revision."""
    add_tracks_variant(ds, FIRST_VARIANT, FIRST[1], std_format="mosaic_v1")
    add_tracks_table(ds, FIRST_VARIANT, track_table(*SECOND), std_format="mosaic_v1")
    return ds


def _stamping(
    kind: type[StampingReader] = StampingReader, **labels: object
) -> StampingReader:
    revisions = labels.pop("revisions", [{"key": KEY}])
    return kind(params={FIELD: {"revisions": revisions, **labels}})


def _run_root(ds: Dataset, feature: PlainFeature | StampingReader, run_id: str) -> Path:
    storage = derive_storage_name(feature.name, feature.inputs.storage_suffix())
    return feature_run_root(ds, storage, run_id)


def _scope_block(
    ds: Dataset, feature: PlainFeature | StampingReader, run_id: str
) -> dict[str, object]:
    document = json.loads((_run_root(ds, feature, run_id) / "params.json").read_text())
    return document["_scope"]


def _first_record(ds: Dataset) -> BehaviorReadRecord:
    return BehaviorReadRecord(
        key=KEY,
        origin_uuid=ds.uuid or "",
        categories=[CHASE, HUDDLE, GROOM],
        tracks_run_id=FIRST_VARIANT,
    )


def _cells_of(ds: Dataset, record: BehaviorReadRecord) -> dict[Entry, str]:
    return behavior_compositions(
        ds, BehaviorCompositionRead(records=(record,)), (FIRST, SECOND)
    )


def test_a_run_records_each_entry_s_behavior_cell_and_the_root(run_ds: Dataset) -> None:
    feature = _stamping()

    result = run_feature(run_ds, feature, track=False)

    cells = _cells_of(run_ds, _first_record(run_ds))
    assert cells[FIRST] != cells[SECOND]
    assert "" not in cells.values()
    storage = derive_storage_name(feature.name, feature.inputs.storage_suffix())
    assert recorded_consumption(run_ds, storage, result.run_id or "") == {
        entry: ((BEHAVIOR_ROOT,), cells[entry]) for entry in (FIRST, SECOND)
    }
    scope = _scope_block(run_ds, feature, result.run_id or "")
    assert scope["consumed_roots"] == [BEHAVIOR_ROOT]
    assert scope["compositions"] == {
        make_entry_key(*entry): {BEHAVIOR_ROOT: cells[entry]}
        for entry in (FIRST, SECOND)
    }


def test_a_run_records_what_it_read_of_the_revision(run_ds: Dataset) -> None:
    feature = _stamping()

    result = run_feature(run_ds, feature, track=False)

    assert _scope_block(run_ds, feature, result.run_id or "")["behavior_reads"] == [
        {
            "key": KEY,
            "origin_uuid": run_ds.uuid or "",
            "revision": 1,
            "categories": [CHASE, HUDDLE, GROOM],
            "label_format": "individual_pair_v1",
            "tracks_run_id": FIRST_VARIANT,
            "remap": None,
            "mask": None,
            "behavior": None,
        }
    ]
    assert set(feature.lookup) == {FIRST, SECOND}


class RootOnlyReader(PlainFeature):
    """A feature that declares the ``behavior`` root and reads no revision."""

    name = "root-only-reader"
    accepts_overlap = False
    consumed_roots: tuple[str, ...] = (BEHAVIOR_ROOT,)


def test_a_run_that_reads_no_revision_writes_no_behavior_reads(run_ds: Dataset) -> None:
    feature = RootOnlyReader()

    result = run_feature(run_ds, feature, track=False)

    scope = _scope_block(run_ds, feature, result.run_id or "")
    assert "behavior_reads" not in scope
    assert scope["compositions"] == {}
    storage = derive_storage_name(feature.name, feature.inputs.storage_suffix())
    consumption = recorded_consumption(run_ds, storage, result.run_id or "")
    assert {cell for _, cell in consumption.values()} <= {""}


def test_an_event_edit_recomputes_the_edited_entry_alone_under_the_run_id(
    run_ds: Dataset,
) -> None:
    first = run_feature(run_ds, _stamping(), track=False)

    write_revision(run_ds, KEY, _longer_chase(event_set(sequences=2)))
    again = _stamping()
    second = run_feature(run_ds, again, track=False)

    assert second.run_id == first.run_id
    assert second.cache_hit is False
    assert again.applied == [FIRST]
    cells = _cells_of(run_ds, _first_record(run_ds))
    storage = derive_storage_name(again.name, again.inputs.storage_suffix())
    assert recorded_consumption(run_ds, storage, second.run_id or "") == {
        entry: ((BEHAVIOR_ROOT,), cells[entry]) for entry in (FIRST, SECOND)
    }


def test_an_edit_of_what_the_run_does_not_read_is_served(run_ds: Dataset) -> None:
    first = run_feature(run_ds, _stamping(), track=False)

    write_revision(run_ds, KEY, _modifier(event_set(sequences=2)))
    again = _stamping()
    second = run_feature(run_ds, again, track=False)

    assert second.run_id == first.run_id
    assert second.cache_hit is True
    assert again.applied == []


def _inventoried(ds: Dataset, feature: StampingReader, run_id: str) -> AnyRecord:
    found = inventory(ds, kinds=["feature"]).record(
        FeatureRunRef(
            name=derive_storage_name(feature.name, feature.inputs.storage_suffix()),
            run_id=run_id,
        )
    )
    assert found is not None
    return found


def test_a_status_read_reports_the_edited_entry_stale(run_ds: Dataset) -> None:
    feature = _stamping()
    result = run_feature(run_ds, feature, track=False)
    storage = derive_storage_name(feature.name, feature.inputs.storage_suffix())
    record = _inventoried(run_ds, feature, result.run_id or "")
    assert record.drift == ()

    write_revision(run_ds, KEY, _longer_chase(event_set(sequences=2)))

    params = read_run_params(_run_root(run_ds, feature, result.run_id or "")).params
    assert drifted_entries(run_ds, storage, result.run_id or "", params) == (FIRST,)
    stale = _inventoried(run_ds, feature, result.run_id or "")
    assert stale.drift == (FIRST,)
    assert stale.status == "complete-but-drifted"


@pytest.mark.parametrize("kind", [StampingReader, FittingRevisionReader])
def test_drifted_entries_measures_the_cells_it_is_given_over_a_newer_revision(
    run_ds: Dataset, kind: type[StampingReader | FittingRevisionReader]
) -> None:
    feature = kind(params={FIELD: {"revisions": [{"key": KEY}]}})
    result = run_feature(run_ds, feature, track=False)
    run_id = result.run_id or ""
    recorded = _cells_of(run_ds, _first_record(run_ds))
    write_revision(run_ds, KEY, _longer_chase(event_set(sequences=2)))
    params = read_run_params(feature_run_root(run_ds, result.feature, run_id)).params
    fits = kind is FittingRevisionReader

    def as_recorded(entries: Collection[Entry]) -> Mapping[Entry, str]:
        return {entry: recorded[entry] for entry in entries}

    def other_second(entries: Collection[Entry]) -> Mapping[Entry, str]:
        return {**as_recorded(entries), SECOND: "other"}

    same = drifted_entries(
        run_ds, result.feature, run_id, params, behavior_now=as_recorded
    )
    other = drifted_entries(
        run_ds, result.feature, run_id, params, behavior_now=other_second
    )
    latest = drifted_entries(run_ds, result.feature, run_id, params)

    assert same == ()
    assert other == ((FIRST, SECOND) if fits else (SECOND,))
    assert latest == ((FIRST, SECOND) if fits else (FIRST,))


def test_the_labels_that_an_identity_read_are_those_of_the_revision_named(
    run_ds: Dataset,
) -> None:
    read: dict[str, ResolvedLabelsSource] = {}

    _, resolved = resolve_feature_identity(
        run_ds,
        _stamping(),
        scope=Scope(entries=[FIRST, SECOND]),
        tracks_run_id=FIRST_VARIANT,
        scoring_revisions={KEY: 1},
        labels_read=read,
    )

    assert [(found.key, found.revision) for found in read[FIELD].reads] == [(KEY, 1)]
    assert resolved.label_revisions == read[FIELD].terms


def test_the_cells_now_need_the_tracks_variant_of_every_source(run_ds: Dataset) -> None:
    read: dict[str, ResolvedLabelsSource] = {}
    _ = resolve_feature_identity(
        run_ds,
        _stamping(),
        scope=Scope(entries=[FIRST, SECOND]),
        tracks_run_id=FIRST_VARIANT,
        labels_read=read,
    )
    source = read[FIELD]
    unknown = replace(source, tracks_variant=None)

    behavior_now = behavior_cells_now([source])

    assert behavior_now is not None
    assert behavior_now([FIRST, SECOND]) == _cells_of(run_ds, _first_record(run_ds))
    assert behavior_cells_now([source, unknown]) is None
    assert behavior_cells_now([replace(source, reads=())]) is None


def test_a_revision_written_after_the_resolution_is_not_read(run_ds: Dataset) -> None:
    before = _cells_of(run_ds, _first_record(run_ds))
    raced = _stamping(RacingReader)

    result = run_feature(run_ds, raced, track=False)

    assert all(
        isinstance(answer, RevisionLabels) and answer.revision == 1
        for answer in raced.lookup.values()
    )
    params = read_run_params(_run_root(run_ds, raced, result.run_id or "")).params
    assert params is not None
    assert [record.revision for record in params.scope.behavior_reads] == [1]
    storage = derive_storage_name(raced.name, raced.inputs.storage_suffix())
    assert recorded_consumption(run_ds, storage, result.run_id or "") == {
        entry: ((BEHAVIOR_ROOT,), before[entry]) for entry in (FIRST, SECOND)
    }
    assert _cells_of(run_ds, _first_record(run_ds))[FIRST] != before[FIRST]
    later = _stamping()
    again = run_feature(run_ds, later, track=False)
    assert again.run_id == result.run_id
    assert later.applied == [FIRST]


# --- A run's losses --------------------------------------------------------------


class ParallelReader(StampingReader):
    """The same reader, which computes its entries in the workers of the mode asked."""

    name = "parallel-revision-reader"
    parallelizable = True


class TamperingReader(StampingReader):
    """A reader that changes its payload after the resolution and opens the second entry."""

    name = "tampering-revision-reader"

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        _ = super().load_state(run_root, artifact_paths, dependency_lookups)
        answer = self.lookup[SECOND]
        assert isinstance(answer, RevisionLabels)
        answer.payload.write_bytes(answer.payload.read_bytes() + b" ")
        return True

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        entry = (str(df["group"].iloc[0]), str(df["sequence"].iloc[0]))
        if entry == SECOND:
            _ = open_label_arrays(self.lookup[entry])
        return super().apply(df)


def _unlink(*ids: int) -> Edit:
    """An edit that drops the links of the individuals *ids* of the first sequence."""

    def edit(events: BehaviorEventSet) -> BehaviorEventSet:
        def change(sequence: BehaviorSequence) -> BehaviorSequence:
            return replace(
                sequence,
                individuals=tuple(
                    replace(individual, links={})
                    if individual.id in ids
                    else individual
                    for individual in sequence.individuals
                ),
            )

        return _edit_sequence(events, FIRST, change)

    return edit


def _unlink_everyone(events: BehaviorEventSet) -> BehaviorEventSet:
    return replace(
        events,
        sequences=tuple(
            replace(
                sequence,
                individuals=tuple(
                    replace(individual, links={}) for individual in sequence.individuals
                ),
            )
            for sequence in events.sequences
        ),
    )


def _unlink_second_too(events: BehaviorEventSet) -> BehaviorEventSet:
    """The first entry loses its chase and the second entry its chase's partner."""

    def change(sequence: BehaviorSequence) -> BehaviorSequence:
        return replace(
            sequence,
            individuals=tuple(
                replace(individual, links={}) if individual.id == 32 else individual
                for individual in sequence.individuals
            ),
        )

    return _edit_sequence(_unlink(22)(events), SECOND, change)


def _groomed_by_the_unlinked(events: BehaviorEventSet) -> BehaviorEventSet:
    """Individual 22, whose links are gone, grooms where individual 23 did."""

    def change(sequence: BehaviorSequence) -> BehaviorSequence:
        return replace(
            sequence,
            events=tuple(
                replace(event, individual=22) if event.category == GROOM else event
                for event in sequence.events
            ),
        )

    return _unlink(22)(_edit_sequence(events, FIRST, change))


def _losses(ds: Dataset) -> list[dict[str, object]]:
    """The ``labels_left_out`` events of the attempt that logged last, as logged."""
    return latest_events(ds, "labels_left_out")


def _scenario(ds: Dataset, edit: Edit) -> Dataset:
    write_revision(ds, KEY, edit(event_set(sequences=2)))
    return ds


def test_a_lossy_entry_gets_one_event_and_an_entry_without_loss_none(
    run_ds: Dataset,
) -> None:
    _ = _scenario(run_ds, _unlink(22))

    result = run_feature(run_ds, _stamping())

    [event] = _losses(run_ds)
    assert event["key"] == make_entry_key(*FIRST)
    assert event["revision_key"] == KEY
    assert event["revision"] == 2
    assert (
        event["unlinked_events"],
        event["self_partner_events"],
        event["overlap_frames"],
    ) == (1, 0, 0)
    assert KEY in str(event["message"])
    assert result.failed_entries == ()


def test_a_run_that_leaves_labels_out_is_finished_and_not_partial(
    run_ds: Dataset,
) -> None:
    _ = _scenario(run_ds, _unlink(22))

    result = run_feature(run_ds, _stamping())

    assert result.failed_entries == ()
    snapshot = latest_snapshot(run_ds)
    assert snapshot["status"] == "finished"
    assert snapshot["entries_labels_left_out"] == 1
    assert latest_events(run_ds, "entry_error") == []


def test_the_events_follow_the_attempt_s_start_and_precede_every_entry(
    run_ds: Dataset,
) -> None:
    _ = _scenario(run_ds, _unlink(22))

    result = run_feature(run_ds, _stamping())

    kinds = [
        str(event["ev"])
        for event in all_logged_events(run_ds.base_dir, result.execution_id or "")
    ]
    assert kinds.index("started") < kinds.index("labels_left_out")
    assert kinds.index("labels_left_out") < kinds.index("entry_end")


@pytest.mark.parametrize("mode", run_modes(2), ids=lambda mode: mode.name)
def test_each_lossy_entry_has_one_event_in_every_mode(
    run_ds: Dataset, mode: RunMode
) -> None:
    _ = _scenario(run_ds, _unlink_second_too)

    _ = run_feature(run_ds, _stamping(ParallelReader), **mode.run_kwargs())

    assert_ran_in_mode(run_ds, mode, entries=2)
    assert sorted(str(event["key"]) for event in _losses(run_ds)) == [
        make_entry_key(*FIRST),
        make_entry_key(*SECOND),
    ]


def test_a_cache_hit_reports_the_losses_again(run_ds: Dataset) -> None:
    _ = _scenario(run_ds, _unlink(22))
    first = run_feature(run_ds, _stamping())
    before = _losses(run_ds)

    again = run_feature(run_ds, _stamping())

    assert first.cache_hit is False
    assert again.cache_hit is True
    assert len(_losses(run_ds)) == 1
    assert {k: v for k, v in _losses(run_ds)[0].items() if k != "t"} == {
        k: v for k, v in before[0].items() if k != "t"
    }


def test_the_counts_follow_an_edit_of_what_the_run_reads(run_ds: Dataset) -> None:
    _ = _scenario(run_ds, _unlink(22))
    _ = run_feature(run_ds, _stamping())
    assert _losses(run_ds)[0]["unlinked_events"] == 1

    write_revision(run_ds, KEY, _groomed_by_the_unlinked(event_set(sequences=2)))
    _ = run_feature(run_ds, _stamping())

    [event] = _losses(run_ds)
    assert event["unlinked_events"] == 2
    assert event["revision"] == 3


def test_the_counts_stay_through_an_edit_of_what_the_run_does_not_read(
    run_ds: Dataset,
) -> None:
    _ = _scenario(run_ds, _unlink(22))
    _ = run_feature(run_ds, _stamping())
    before = _losses(run_ds)[0]

    write_revision(run_ds, KEY, _modifier(_unlink(22)(event_set(sequences=2))))
    again = _stamping()
    result = run_feature(run_ds, again)

    assert result.cache_hit is True
    [event] = _losses(run_ds)
    assert event["revision"] == 3
    assert {
        k: v for k, v in event.items() if k not in ("t", "revision", "message")
    } == {k: v for k, v in before.items() if k not in ("t", "revision", "message")}


def test_a_run_with_no_loss_records_no_event(run_ds: Dataset) -> None:
    result = run_feature(run_ds, _stamping())

    assert result.failed_entries == ()
    assert _losses(run_ds) == []
    assert latest_snapshot(run_ds)["entries_labels_left_out"] == 0


def test_a_run_in_which_no_event_maps_to_the_tracks_variant_is_refused(
    run_ds: Dataset,
) -> None:
    _ = _scenario(run_ds, _unlink_everyone)
    feature = _stamping()

    with pytest.raises(ValueError, match=FIRST_VARIANT):
        _ = run_feature(run_ds, feature)

    assert feature.applied == []
    assert latest_snapshot(run_ds)["status"] == "failed"
    assert not _run_root(run_ds, feature, "0.1-0000000000").parent.exists()


def _no_sequences(events: BehaviorEventSet) -> BehaviorEventSet:
    return replace(events, sequences=())


def test_a_run_over_a_revision_with_no_sequence_is_refused_before_its_run_root(
    run_ds: Dataset,
) -> None:
    _ = _scenario(run_ds, _no_sequences)
    feature = _stamping()

    with pytest.raises(ValueError, match="hold no sequence") as refused:
        _ = run_feature(run_ds, feature)

    message = str(refused.value)
    assert f"{KEY!r}" in message
    assert "revision 2" in message
    assert make_entry_key(*FIRST) in message
    assert feature.applied == []
    assert latest_snapshot(run_ds)["status"] == "failed"
    assert not _run_root(run_ds, feature, "0.1-0000000000").parent.exists()


def test_a_run_over_a_scope_holding_no_sequence_of_the_revision_is_refused(
    run_ds: Dataset,
) -> None:
    other: Entry = ("g9", "elsewhere")
    add_tracks_table(run_ds, FIRST_VARIANT, track_table(*other), std_format="mosaic_v1")
    feature = _stamping()

    with pytest.raises(ValueError, match="hold no sequence") as refused:
        _ = run_feature(run_ds, feature, scope=Scope(entries=[other]))

    message = str(refused.value)
    assert f"{KEY!r}" in message
    assert "revision 1" in message
    assert make_entry_key(*other) in message
    assert feature.applied == []
    assert not _run_root(run_ds, feature, "0.1-0000000000").parent.exists()


def test_an_opener_that_meets_a_tampered_revision_fails_the_entry(
    run_ds: Dataset,
) -> None:
    feature = _stamping(TamperingReader)

    result = run_feature(run_ds, feature)

    assert result.failed_entries == (make_entry_key(*SECOND),)
    [event] = latest_events(run_ds, "entry_error")
    error = json.loads(str(event["error"]))
    assert error["type"] == "LabelSeriesTamperedError"
    answer = feature.lookup[SECOND]
    assert isinstance(answer, RevisionLabels)
    assert str(answer.payload) in error["message"]
    assert latest_snapshot(run_ds)["status"] == "finished"


class UpstreamReader:
    """A scope-free reader of another run's output, which reads revisions as labels."""

    name = "upstream-revision-reader"
    version = "0.1"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "as-input"
    consumed_roots: tuple[str, ...] = (BEHAVIOR_ROOT,)

    class Inputs(Inputs[Result]):
        pass

    class Params(Params):
        labels: GroundTruthLabelsSource = Field(default_factory=GroundTruthLabelsSource)

    def __init__(
        self, inputs: UpstreamReader.Inputs, params: dict[str, object]
    ) -> None:
        self.inputs: UpstreamReader.Inputs = inputs
        self.params: UpstreamReader.Params = self.Params.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df


def test_a_scope_free_run_whose_upstream_records_no_tracks_variant_is_refused(
    run_ds: Dataset,
) -> None:
    upstream_feature = RootOnlyReader()
    upstream = run_feature(run_ds, upstream_feature)
    storage = derive_storage_name(
        upstream_feature.name, upstream_feature.inputs.storage_suffix()
    )
    (feature_run_root(run_ds, storage, upstream.run_id or "") / "params.json").unlink()
    reader = UpstreamReader(
        UpstreamReader.Inputs(
            (Result(feature=upstream.feature, run_id=upstream.run_id),)
        ),
        {FIELD: {"revisions": [{"key": KEY}]}},
    )

    with pytest.raises(ValueError, match=upstream.run_id or ""):
        _ = run_feature(run_ds, reader)
