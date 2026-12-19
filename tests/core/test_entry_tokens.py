"""One grammar for naming an entry, whichever surface a user names it through.

``--entries g:seq`` on the command line and ``{"entries": ["g:seq"]}`` inside an
op's ``--params`` are the same value arriving two ways, and they used to be
parsed by two functions that disagreed: the CLI rejected a token with no ``:``
while the three tracker ops read it as a bare sequence in the empty group. Since
every dataset the control plane creates has ``group=""``, the rejected spelling
was the common case, and a user had to type a colon to say nothing.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from pathlib import Path

import pytest

import mosaic.core.helpers as helpers_module
from mosaic.cli._io import parse_entries
from mosaic.core.entry import (
    Entry,
    EntryKeyCollisionError,
    entry_key_collision,
    entry_label,
    entry_token,
    parse_camera_entry_token,
    parse_entry_label,
    parse_entry_tokens,
    validate_entry_name,
    validate_group_name,
)
from mosaic.core.helpers import is_nameless_entry, make_entry_key, parse_entry_key
from mosaic.core.pipeline import entry_keys
from mosaic.core.pipeline.tracks_index import read_tracks_index
from tests.helpers import (
    MediaClip,
    add_tracks_table,
    make_dataset,
    track_table,
    write_media_index,
)


@pytest.mark.parametrize("group", ["N10_wtA", "_lead", "a-b", "a b", "a%2Fb"])
@pytest.mark.parametrize("sequence", ["trial1", "day1__trial1", "a b"])
def test_a_key_reads_back_the_group_and_sequence_it_was_built_from(
    group: str, sequence: str
) -> None:
    assert parse_entry_key(make_entry_key(group, sequence)) == (group, sequence)


def test_a_group_holding_a_double_underscore_is_refused_naming_the_rule() -> None:
    with pytest.raises(
        ValueError, match="group 'N10__wtA' may not contain '__'"
    ) as raised:
        _ = validate_group_name("N10__wtA")

    assert "separates a group from its sequence" in str(raised.value)


@pytest.mark.parametrize("group", ["wt_", "a_", "N10_wtA_"])
def test_a_group_ending_in_an_underscore_is_refused_naming_the_rule(
    group: str,
) -> None:
    with pytest.raises(ValueError, match="may not contain '__' or end in '_'"):
        _ = validate_group_name(group)


def test_the_advice_for_a_group_joins_levels_with_one_underscore() -> None:
    with pytest.raises(ValueError, match="Join the levels with '_' instead") as raised:
        _ = validate_group_name("N10/wtA")

    assert "'__'" not in str(raised.value)


def test_the_advice_for_a_sequence_joins_levels_with_a_double_underscore() -> None:
    with pytest.raises(ValueError, match="Join the levels with '__' instead"):
        _ = validate_entry_name("day1/trial1", "sequence")


def test_a_group_name_is_returned_unchanged() -> None:
    assert validate_group_name("N10_wtA") == "N10_wtA"


def test_a_group_name_is_checked_as_an_entry_name_too() -> None:
    with pytest.raises(ValueError, match="group may not contain a forward slash"):
        _ = validate_group_name("a/b")


_CASES: list[tuple[list[str], list[tuple[str, str]]]] = [
    (["g:seq"], [("g", "seq")]),
    ([":seq"], [("", "seq")]),
    # A bare token is a sequence in the empty group -- the spelling the CLI used
    # to reject and the ops accepted.
    (["seq"], [("", "seq")]),
    # Split on the first colon only, so a sequence name may contain one.
    (["g:a:b"], [("g", "a:b")]),
    (["g1:s1", "g2:s2"], [("g1", "s1"), ("g2", "s2")]),
    ([], []),
]


@pytest.mark.parametrize(("tokens", "expected"), _CASES)
def test_the_grammar(tokens: list[str], expected: list[tuple[str, str]]) -> None:
    assert parse_entry_tokens(tokens) == expected


@pytest.mark.parametrize(("tokens", "expected"), _CASES)
def test_the_cli_agrees_with_the_ops(
    tokens: list[str], expected: list[tuple[str, str]]
) -> None:
    """The regression the split guarded against: two surfaces, one answer."""
    assert parse_entries(tokens) == parse_entry_tokens(tokens) == expected


@pytest.mark.parametrize("entry", [("g", "seq"), ("", "seq"), ("g", "a:b"), ("g", "")])
def test_an_entry_token_reads_back_as_its_entry(entry: tuple[str, str]) -> None:
    assert parse_entry_tokens([entry_token(*entry)]) == [entry]


def test_none_is_empty_rather_than_an_error() -> None:
    """Unset scope means every indexed entry, not a malformed one."""
    assert parse_entry_tokens(None) == []
    assert parse_entries(None) == []


def test_a_bare_token_names_the_key_it_is_stored_under() -> None:
    """Why the permissive reading is the correct one, not merely the lenient one.

    ``make_entry_key("", "seq")`` is ``"seq"``, so a bare token already spells
    the directory and filename the entry lives at. Rejecting it would have meant
    the name a user reads off disk is not a name they may type.
    """
    [(group, sequence)] = parse_entry_tokens(["seq"])

    assert make_entry_key(group, sequence) == "seq"


@pytest.mark.parametrize(
    ("group", "sequence", "nameless"),
    [("", "", True), ("", "  ", True), ("", "seq", False), ("g", "", False)],
)
def test_an_entry_is_nameless_exactly_when_its_key_is_empty(
    group: str, sequence: str, nameless: bool
) -> None:
    assert is_nameless_entry(group, sequence) is nameless
    assert (make_entry_key(group, sequence) == "") is nameless


def test_the_parser_lives_beside_the_type_it_produces() -> None:
    """Assert the one import path ``core/entry.py``'s docstring declares.

    It moved off core/helpers.py because that module imports pandas, and
    mosaic-queue parses these tokens in a process that must not.
    """
    assert not hasattr(helpers_module, "parse_entry_tokens"), (
        "core/helpers.py must not re-export it. A second import path is the "
        "compatibility alias this move avoids"
    )


def test_two_entries_can_spell_one_key() -> None:
    """The collision a write refuses: the empty group joins nothing to the name."""
    assert make_entry_key("", "R__0900") == make_entry_key("R", "0900") == "R__0900"


def test_a_new_entry_that_spells_another_entrys_key_is_refused() -> None:
    assert "'R__0900'" in (
        entry_key_collision([("", "R__0900")], [("R", "0900")]) or ""
    )
    assert "'R__0900'" in (
        entry_key_collision([("R", "0900"), ("", "R__0900")], []) or ""
    )


def test_entries_already_held_are_not_new() -> None:
    """A collision recorded before the check is rewritten without a refusal."""
    held = [("", "R__0900"), ("R", "0900")]

    assert entry_key_collision(held, held) is None
    assert entry_key_collision([("R", "1000")], held) is None


def test_a_tracks_write_refuses_the_key_of_an_entry_with_media(tmp_path: Path) -> None:
    dataset = make_dataset(tmp_path / "ds")
    write_media_index(
        dataset, [MediaClip(group="R", sequence="0900", filename="R-0900.mp4")]
    )

    with pytest.raises(EntryKeyCollisionError, match="R__0900"):
        add_tracks_table(dataset, "convert.a", track_table("", "R__0900"))

    assert read_tracks_index(dataset).empty


def _no_entries(_path: Path) -> set[Entry]:
    """An index read that finds no entry."""
    return set()


def test_the_tracks_check_reads_the_index_under_its_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row appended while a writer waits for the lock is seen by its check.

    A second thread starts writing ``("", "R__0900")`` while the main thread holds
    the tracks index lock inside its own write of ``("R", "0900")``. The check
    before the lock reads an empty index here. Only the check inside the lock can
    refuse the second row.
    """
    monkeypatch.setattr(entry_keys, "index_entries", _no_entries)
    dataset = make_dataset(tmp_path / "ds")
    _ = dataset.get_root("tracks")
    raised: list[BaseException] = []

    def write_flat() -> None:
        try:
            add_tracks_table(dataset, "convert.b", track_table("", "R__0900"))
        except EntryKeyCollisionError as error:
            raised.append(error)

    writer = threading.Thread(target=write_flat)
    main = threading.get_ident()
    checks: list[int] = []
    refuse = dataset.refuse_entry_key_collision

    def refuse_and_start_the_writer(
        written: Iterable[Entry], existing: Iterable[Entry]
    ) -> None:
        if threading.get_ident() == main:
            checks.append(1)
            if len(checks) == 2:
                writer.start()
        refuse(written, existing)

    monkeypatch.setattr(
        dataset, "refuse_entry_key_collision", refuse_and_start_the_writer
    )

    add_tracks_table(dataset, "convert.a", track_table("R", "0900"))
    writer.join()

    assert len(checks) == 2
    assert len(raised) == 1
    assert list(read_tracks_index(dataset)["sequence"]) == ["0900"]


def test_a_collision_already_in_the_index_still_reads(tmp_path: Path) -> None:
    """Refusal is at the write. An index that contains both entries resolves each."""
    dataset = make_dataset(tmp_path / "ds")
    write_media_index(
        dataset,
        [
            MediaClip(group="R", sequence="0900", filename="R-0900.mp4"),
            MediaClip(group="", sequence="R__0900", filename="R__0900.mp4"),
        ],
    )

    assert list(dataset.match_media_rows("R", "0900")["name"]) == ["R-0900.mp4"]
    assert list(dataset.match_media_rows("", "R__0900")["name"]) == ["R__0900.mp4"]


@pytest.mark.parametrize(
    ("token", "entry"),
    [
        ("g:s1", ("g", "s1")),
        ("g:s1/left", ("g", "s1", "left")),
        ("s1", ("", "s1")),
        ("s1/left", ("", "s1", "left")),
        ("g:a:b/left", ("g", "a:b", "left")),
    ],
)
def test_a_camera_suffix_follows_the_sequence_and_stays_apart_from_it(
    token: str, entry: tuple[str, ...]
) -> None:
    assert parse_camera_entry_token(token) == entry


@pytest.mark.parametrize("token", ["", "g:", "g:/left", "g:s1/"])
def test_a_token_without_a_sequence_or_with_an_empty_camera_is_refused(
    token: str,
) -> None:
    with pytest.raises(ValueError, match="names no"):
        parse_camera_entry_token(token)


@pytest.mark.parametrize("token", ["g:s1", "s1", "g:a:b"])
def test_a_token_without_a_camera_reads_as_parse_entry_tokens_reads_it(
    token: str,
) -> None:
    assert (parse_camera_entry_token(token),) == tuple(parse_entry_tokens([token]))


@pytest.mark.parametrize(
    "entry",
    [
        ("g", "s1"),
        ("g", "s1", "front"),
        ("", "s1"),
        ("g", "a__b", "left"),
        ("g/x", "s"),
    ],
)
def test_an_entry_label_parses_back_to_its_entry_and_camera(
    entry: tuple[str, ...],
) -> None:
    group, sequence, camera = parse_entry_label(entry_label(entry))

    assert (group, sequence, camera) == (*entry[:2], entry[2] if len(entry) > 2 else "")
