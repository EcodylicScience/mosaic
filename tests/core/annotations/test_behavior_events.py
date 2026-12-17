"""A scoring's events are saved as one canonical file, and read back as the same set.

A revision of the ``behavior`` series holds this file, and a run's identity is
taken over what it reads of it. These tests pin the promises that makes: one set is
one sequence of bytes whatever order it was collected in, what is written reads
back equal, a set that no reader could take back is refused when it is built, and a
file of another format or version is refused when it is read.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from mosaic.core.json_value import JsonValue
from mosaic.core.annotations.behavior_events import (
    BehaviorEthogram,
    BehaviorEventSet,
    BehaviorIndividual,
    BehaviorSequence,
    behavior_events_payload,
    read_behavior_events,
)
from tests.helpers import (
    FIRST_VARIANT,
    SECOND_VARIANT,
    event_set,
    golden_path,
    updating_golden,
    write_golden,
)

GOLDEN = "behavior_events_golden.json"


def _written(tmp_path: Path, events: BehaviorEventSet) -> Path:
    path = tmp_path / "behavior_events.json"
    _ = path.write_bytes(behavior_events_payload(events))
    return path


def _file_sequences(
    events: BehaviorEventSet,
) -> list[dict[str, list[dict[str, JsonValue]]]]:
    sequences: list[dict[str, list[dict[str, JsonValue]]]] = json.loads(
        behavior_events_payload(events)
    )["sequences"]
    return sequences


def _document(events: BehaviorEventSet) -> dict[str, object]:
    loaded: dict[str, object] = json.loads(behavior_events_payload(events))
    return loaded


# ------------------------------------------------------------- one set, one bytes


@pytest.mark.parametrize("sequences", [1, 2])
def test_a_set_reads_back_as_the_set_that_was_written(
    tmp_path: Path, sequences: int
) -> None:
    events = event_set(sequences=sequences)

    assert read_behavior_events(_written(tmp_path, events)) == events


def test_the_bytes_of_a_payload_read_as_the_file_does() -> None:
    events = event_set(sequences=2)

    assert read_behavior_events(behavior_events_payload(events)) == events


def test_bytes_of_another_format_are_refused_naming_the_payload() -> None:
    with pytest.raises(ValueError, match="the payload is not a mosaic-behavior-events"):
        _ = read_behavior_events(b'{"format": "other", "version": 1}')


def test_the_bytes_are_exactly_what_they_were() -> None:
    """The file is read outside mosaic, and a revision's digest is taken over it.

    The golden is kept indented so a diff reads. The bytes a revision holds are the
    canonical form, and that is what is compared. Regenerate after a deliberate
    change with ``MOSAIC_UPDATE_GOLDEN=1`` and read the diff.
    """
    written = behavior_events_payload(event_set(sequences=2))
    if updating_golden():
        write_golden(GOLDEN, json.loads(written))
    canonical = json.dumps(
        json.loads(golden_path(GOLDEN).read_text()),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    assert written == canonical


def test_the_order_a_set_was_collected_in_is_not_a_change() -> None:
    events = event_set(sequences=2)
    shuffled = BehaviorEventSet(
        ethogram=BehaviorEthogram(
            id=events.ethogram.id,
            categories=tuple(reversed(events.ethogram.categories)),
            modifiers=tuple(reversed(events.ethogram.modifiers)),
        ),
        sequences=tuple(
            replace(
                sequence,
                individuals=tuple(
                    replace(
                        individual,
                        links={
                            variant: tuple(reversed(objects))
                            for variant, objects in reversed(
                                list(individual.links.items())
                            )
                        },
                    )
                    for individual in reversed(sequence.individuals)
                ),
                events=tuple(
                    replace(
                        event,
                        modifiers=dict(reversed(list(event.modifiers.items()))),
                    )
                    for event in reversed(sequence.events)
                ),
            )
            for sequence in reversed(events.sequences)
        ),
    )

    assert behavior_events_payload(shuffled) == behavior_events_payload(events)


def test_events_sort_with_a_missing_partner_first_and_a_point_before_its_frames() -> (
    None
):
    """Individual 23 has two events without a partner and one with partner 21.

    The point event is earlier than the groom beside it, so the sort key's order of
    ``point`` and ``start_frame`` shows in the file.
    """
    events = _file_sequences(event_set())[0]["events"]

    assert [
        (e["individual"], e["partner"], e["point"], e["category"]) for e in events
    ] == [
        (21, 22, False, 11),
        (23, None, False, 13),
        (23, None, True, 14),
        (23, 21, False, 12),
    ]


def test_frames_and_ids_are_integers_and_fps_is_a_float() -> None:
    written = behavior_events_payload(event_set(sequences=2)).decode("utf-8")

    assert '"fps":30.0' in written
    assert '"fps":25.0' in written
    assert '"start_frame":100' in written
    assert '"id":21' in written


def test_an_integer_fps_is_written_as_a_float() -> None:
    whole = replace(event_set().sequences[0], fps=24)

    written = behavior_events_payload(
        BehaviorEventSet(ethogram=event_set().ethogram, sequences=(whole,))
    ).decode("utf-8")

    assert '"fps":24.0' in written


def test_links_keep_each_variant_and_sort_their_objects() -> None:
    first = _file_sequences(event_set())[0]["individuals"][0]
    unsorted = replace(
        event_set().sequences[0].individuals[0],
        links={FIRST_VARIANT: (7, 1), SECOND_VARIANT: (3,)},
    )

    assert first["links"] == {FIRST_VARIANT: [1, 7], SECOND_VARIANT: [3]}
    reordered = replace(
        event_set().sequences[0],
        individuals=(unsorted, *event_set().sequences[0].individuals[1:]),
    )
    assert behavior_events_payload(
        BehaviorEventSet(ethogram=event_set().ethogram, sequences=(reordered,))
    ) == behavior_events_payload(event_set())


def test_a_self_partner_event_is_kept() -> None:
    first = event_set().sequences[0]
    mirrored = replace(first.events[1], partner=23)
    sequence = replace(first, events=(first.events[0], mirrored, *first.events[2:]))

    events = BehaviorEventSet(ethogram=event_set().ethogram, sequences=(sequence,))

    assert events.sequences[0].events[1].partner == 23


def test_the_interval_categories_are_answered_by_id() -> None:
    interval = event_set().ethogram.interval_categories()

    assert sorted(interval) == [11, 12, 13]
    assert interval[11].name == "chase"
    assert all(category.type == "interval" for category in interval.values())


# ------------------------------------------------------------------- the refusals


def _first() -> BehaviorSequence:
    return event_set().sequences[0]


def _build(sequence: BehaviorSequence) -> BehaviorEventSet:
    return BehaviorEventSet(ethogram=event_set().ethogram, sequences=(sequence,))


def _with_event(**changes: object) -> BehaviorEventSet:
    first = _first()
    return _build(replace(first, events=(replace(first.events[0], **changes),)))


def _with_sequence(**changes: object) -> BehaviorEventSet:
    return _build(replace(_first(), **changes))


def _with_ethogram(**changes: object) -> BehaviorEventSet:
    return BehaviorEventSet(
        ethogram=replace(event_set().ethogram, **changes),
        sequences=event_set().sequences,
    )


def _with_individual(**changes: object) -> BehaviorEventSet:
    first = _first()
    return _with_sequence(
        individuals=(replace(first.individuals[0], **changes), *first.individuals[1:])
    )


def _twice_sequence() -> BehaviorEventSet:
    return BehaviorEventSet(
        ethogram=event_set().ethogram, sequences=(_first(), _first())
    )


def _extra_individual() -> BehaviorEventSet:
    first = _first()
    return _with_sequence(
        individuals=(
            *first.individuals,
            BehaviorIndividual(id=24, links={}, scored=None),
        )
    )


def _repeated_individual() -> BehaviorEventSet:
    first = _first()
    return _with_sequence(individuals=(*first.individuals, first.individuals[0]))


def _repeated_category() -> BehaviorEventSet:
    categories = event_set().ethogram.categories
    return _with_ethogram(categories=(*categories, categories[0]))


def _repeated_modifier() -> BehaviorEventSet:
    modifiers = event_set().ethogram.modifiers
    return _with_ethogram(modifiers=(*modifiers, modifiers[0]))


def _point_event_over_two_frames() -> BehaviorEventSet:
    first = _first()
    point = first.events[2]
    return _with_sequence(
        events=(*first.events[:2], replace(point, end_frame=21), first.events[3])
    )


def _point_event_of_an_interval_category() -> BehaviorEventSet:
    return _with_event(point=True, end_frame=100)


def _interval_event_of_a_point_category() -> BehaviorEventSet:
    first = _first()
    interval = replace(first.events[2], point=False)
    return _with_sequence(events=(*first.events[:2], interval, first.events[3]))


REFUSALS: list[tuple[str, Callable[[], BehaviorEventSet], str]] = [
    ("repeated-category", _repeated_category, r"ethogram 3.*category id 11"),
    ("repeated-modifier", _repeated_modifier, r"ethogram 3.*modifier id 5"),
    ("repeated-individual", _repeated_individual, r"day1-cage3.*individual id 21"),
    ("repeated-sequence", _twice_sequence, r"'', 'day1-cage3'"),
    (
        "unknown-category",
        lambda: _with_event(category=99),
        r"day1-cage3.*individual 21.*category 99.*ethogram",
    ),
    (
        "unlisted-individual",
        lambda: _with_event(individual=98),
        r"day1-cage3.*individual 98.*category 11.*individual",
    ),
    (
        "unlisted-partner",
        lambda: _with_event(partner=97),
        r"day1-cage3.*partner 97.*category 11.*partner",
    ),
    (
        "frames-reversed",
        lambda: _with_event(start_frame=161),
        r"day1-cage3.*individual 21.*frames 161-160.*after",
    ),
    (
        "point-over-two-frames",
        _point_event_over_two_frames,
        r"day1-cage3.*category 14.*frames 20-21.*point",
    ),
    (
        "point-event-of-an-interval-category",
        _point_event_of_an_interval_category,
        r"day1-cage3.*category 11.*interval",
    ),
    (
        "interval-event-of-a-point-category",
        _interval_event_of_a_point_category,
        r"day1-cage3.*category 14.*point",
    ),
    (
        "modifier-key-not-a-modifier",
        lambda: _with_event(modifiers={"77": "high"}),
        r"day1-cage3.*category 11.*modifier '77'",
    ),
    (
        "sequence-without-events",
        lambda: _with_sequence(events=()),
        r"day1-cage3.*no events",
    ),
    ("individual-no-event-names", _extra_individual, r"day1-cage3.*individual 24"),
    ("zero-fps", lambda: _with_sequence(fps=0.0), r"day1-cage3.*fps"),
    ("negative-fps", lambda: _with_sequence(fps=-30.0), r"day1-cage3.*fps"),
    (
        "infinite-fps",
        lambda: _with_sequence(fps=float("inf")),
        r"day1-cage3.*fps",
    ),
    ("nan-fps", lambda: _with_sequence(fps=float("nan")), r"day1-cage3.*fps"),
    (
        "scored-span-reversed",
        lambda: _with_individual(scored=(160, 100)),
        r"day1-cage3.*individual 21.*scored",
    ),
]


@pytest.mark.parametrize(
    ("build", "message"),
    [pytest.param(build, message, id=name) for name, build, message in REFUSALS],
)
def test_a_set_no_reader_could_take_back_is_refused_when_built(
    build: Callable[[], BehaviorEventSet], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _ = build()


# ------------------------------------------------------------------ the reader


def test_a_file_of_another_format_is_refused(tmp_path: Path) -> None:
    document = _document(event_set())
    document["format"] = "mosaic-pose-annotations"
    path = tmp_path / "other.json"
    _ = path.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="not a mosaic-behavior-events file"):
        _ = read_behavior_events(path)


@pytest.mark.parametrize(
    ("version", "message"),
    [(2, "Upgrade mosaic"), (0, "not a mosaic-behavior-events file")],
)
def test_a_file_of_another_version_is_refused(
    tmp_path: Path, version: int, message: str
) -> None:
    document = _document(event_set())
    document["version"] = version
    path = tmp_path / "other.json"
    _ = path.write_text(json.dumps(document))

    with pytest.raises(ValueError, match=message):
        _ = read_behavior_events(path)


def test_a_file_with_a_key_it_does_not_know_is_refused(tmp_path: Path) -> None:
    document = _document(event_set())
    document["annotator"] = "someone"
    path = tmp_path / "other.json"
    _ = path.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="Extra inputs are not permitted"):
        _ = read_behavior_events(path)


def test_a_file_with_a_misspelled_modifier_type_is_refused(tmp_path: Path) -> None:
    document = _document(event_set())
    ethogram = document["ethogram"]
    assert isinstance(ethogram, dict)
    ethogram["modifiers"][0]["type"] = "categoricl"
    path = tmp_path / "other.json"
    _ = path.write_text(json.dumps(document))

    with pytest.raises(ValueError, match="'categorical'"):
        _ = read_behavior_events(path)


def test_a_file_that_holds_a_refused_set_names_its_path(tmp_path: Path) -> None:
    document = _document(event_set())
    sequences = document["sequences"]
    assert isinstance(sequences, list)
    sequences[0]["events"][0]["start_frame"] = 161
    path = tmp_path / "other.json"
    _ = path.write_text(json.dumps(document))

    with pytest.raises(ValueError, match=rf"{path.name}.*day1-cage3.*frames 161-160"):
        _ = read_behavior_events(path)
