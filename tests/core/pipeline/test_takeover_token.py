"""A dead holder's claim is taken over through a token only one taker can create."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from mosaic.core.pipeline import markers
from mosaic.core.pipeline.markers import (
    INFLIGHT_MARKER_NAME,
    InflightMarker,
    InflightState,
    clear_inflight,
    current_boot_id,
    new_inflight,
    read_inflight,
    take_over,
    write_inflight,
)

_TOKEN_GLOB = ".mosaic-inflight.taken-*"
_BOOT = "linux:test-boot"


def _claim(
    execution_id: str, *, host: str = "node-a", pid: int = 100, started_at: str = ""
) -> InflightMarker:
    marker = new_inflight(
        execution_id=execution_id,
        host=host,
        pid=pid,
        phase=None,
        idle_seconds=60.0,
    )
    return marker.model_copy(
        update={
            "boot_id": _BOOT,
            "started_at": started_at or f"2026-12-18T10:00:{pid % 60:02d}+00:00",
        }
    )


def _tokens(work_dir: Path) -> list[Path]:
    return sorted(work_dir.glob(_TOKEN_GLOB))


def _holder(work_dir: Path) -> InflightMarker:
    held = read_inflight(work_dir)
    assert held is not None
    return held


def test_a_marker_without_a_boot_id_parses(tmp_path: Path) -> None:
    text = '{"schema_version": 1, "execution_id": "E", "host": "h", "pid": 7}'
    _ = (tmp_path / INFLIGHT_MARKER_NAME).write_text(text)

    held = _holder(tmp_path)

    assert held.execution_id == "E"
    assert held.boot_id == ""


def test_a_new_claim_names_the_boot_of_its_host() -> None:
    marker = new_inflight(
        execution_id="E", host="h", pid=1, phase=None, idle_seconds=60.0
    )

    assert marker.boot_id == current_boot_id()


def test_a_taker_replaces_a_dead_claim_with_its_own(tmp_path: Path) -> None:
    dead = _claim("DEAD", pid=1)
    write_inflight(tmp_path, dead)
    me = _claim("ME", host="node-b", pid=2)

    assert take_over(tmp_path, dead, me) == "mine"

    assert _holder(tmp_path) == me
    assert len(_tokens(tmp_path)) == 1


def test_the_token_holds_its_creator_in_the_claim_format(tmp_path: Path) -> None:
    dead = _claim("DEAD", pid=1)
    write_inflight(tmp_path, dead)
    me = _claim("ME", host="node-b", pid=2)
    _ = take_over(tmp_path, dead, me)

    (token,) = _tokens(tmp_path)
    parsed = InflightMarker.model_validate_json(token.read_text())

    assert token.name.startswith(".mosaic-inflight.taken-DEAD.")
    assert (parsed.execution_id, parsed.host, parsed.pid, parsed.boot_id) == (
        "ME",
        "node-b",
        2,
        _BOOT,
    )


def test_a_taker_that_finds_the_token_reads_the_claim_as_live(tmp_path: Path) -> None:
    dead = _claim("DEAD", pid=1)
    write_inflight(tmp_path, dead)
    first = _claim("FIRST", pid=2)
    second = _claim("SECOND", pid=3)
    _ = take_over(tmp_path, dead, first)

    assert take_over(tmp_path, dead, second) == "live"

    assert _holder(tmp_path) == first
    assert len(_tokens(tmp_path)) == 1


def test_a_stale_taker_leaves_a_later_claimant_alone(tmp_path: Path) -> None:
    dead = _claim("DEAD", pid=1)
    write_inflight(tmp_path, dead)
    _ = take_over(tmp_path, dead, _claim("FIRST", pid=2))
    clear_inflight(tmp_path, execution_id="FIRST")
    third = _claim("THIRD", pid=4)
    assert markers.try_create_inflight(tmp_path, third)

    assert take_over(tmp_path, dead, _claim("STALE", pid=3)) == "live"

    assert _holder(tmp_path) == third


def test_takers_racing_on_one_dead_marker_leave_one_token_and_one_claim(
    tmp_path: Path,
) -> None:
    dead = _claim("DEAD", pid=1)
    write_inflight(tmp_path, dead)
    takers = [_claim(f"TAKER-{index}", pid=10 + index) for index in range(8)]
    barrier = threading.Barrier(len(takers))
    states: list[InflightState] = []
    lock = threading.Lock()

    def run(me: InflightMarker) -> None:
        _ = barrier.wait()
        state = take_over(tmp_path, dead, me)
        with lock:
            states.append(state)

    threads = [threading.Thread(target=run, args=(me,)) for me in takers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(states) == ["live"] * 7 + ["mine"]
    assert len(_tokens(tmp_path)) == 1
    assert _holder(tmp_path) in takers


def test_a_second_death_of_one_execution_id_is_taken_through_its_own_token(
    tmp_path: Path,
) -> None:
    first_dead = _claim("COMMIT", pid=1)
    write_inflight(tmp_path, first_dead)
    _ = take_over(tmp_path, first_dead, _claim("TAKER-1", pid=2))
    clear_inflight(tmp_path)
    second_dead = _claim("COMMIT", pid=3)
    write_inflight(tmp_path, second_dead)
    second_taker = _claim("TAKER-2", pid=4)

    assert take_over(tmp_path, second_dead, second_taker) == "mine"

    assert _holder(tmp_path) == second_taker
    assert len(_tokens(tmp_path)) == 2


def test_a_resumed_attempt_is_a_new_process_of_the_same_execution(
    tmp_path: Path,
) -> None:
    dead = _claim("COMMIT", host="node-a", pid=1)
    write_inflight(tmp_path, dead)
    resumed = _claim("COMMIT", host="node-b", pid=1)

    assert take_over(tmp_path, dead, resumed) == "mine"

    assert _holder(tmp_path) == resumed


def _winner_creates_first(
    monkeypatch: pytest.MonkeyPatch, winner: InflightMarker
) -> None:
    """Make *winner* create its claim just before the taker's own create."""
    real = markers.try_create_inflight

    def create(
        work_dir: Path,
        marker: InflightMarker,
        *,
        claim_name: str = INFLIGHT_MARKER_NAME,
    ) -> bool:
        _ = real(work_dir, winner, claim_name=claim_name)
        return real(work_dir, marker, claim_name=claim_name)

    monkeypatch.setattr(markers, "try_create_inflight", create)


def test_a_losing_taker_removes_its_token_when_the_resumed_holder_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = _claim("DEAD", pid=1)
    write_inflight(tmp_path, dead)
    _winner_creates_first(monkeypatch, dead)

    assert take_over(tmp_path, dead, _claim("ME", pid=2)) == "live"

    assert _holder(tmp_path) == dead
    assert _tokens(tmp_path) == []


def test_a_losing_taker_keeps_its_token_when_another_claimant_wins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = _claim("DEAD", pid=1)
    write_inflight(tmp_path, dead)
    other = _claim("OTHER", pid=3)
    _winner_creates_first(monkeypatch, other)

    assert take_over(tmp_path, dead, _claim("ME", pid=2)) == "live"

    assert _holder(tmp_path) == other
    assert len(_tokens(tmp_path)) == 1


def test_the_release_of_a_claim_leaves_the_tokens(tmp_path: Path) -> None:
    dead = _claim("DEAD", pid=1)
    write_inflight(tmp_path, dead)
    me = _claim("ME", pid=2)
    _ = take_over(tmp_path, dead, me)

    clear_inflight(tmp_path, execution_id="ME")

    assert read_inflight(tmp_path) is None
    assert len(_tokens(tmp_path)) == 1


def _never_claimed(*gone: str) -> Callable[[InflightMarker], bool]:
    return lambda creator: creator.execution_id in gone


def test_a_token_of_a_creator_that_died_before_its_claim_is_taken_over(
    tmp_path: Path,
) -> None:
    dead = _claim("DEAD", pid=1)
    write_inflight(tmp_path, dead)
    creator = _claim("CREATOR", pid=2)
    assert take_over(tmp_path, dead, creator) == "mine"
    clear_inflight(tmp_path)
    write_inflight(tmp_path, dead)
    taker = _claim("TAKER", pid=3)

    state = take_over(
        tmp_path, dead, taker, creator_never_claimed=_never_claimed("CREATOR")
    )

    assert state == "mine"
    assert _holder(tmp_path) == taker
    names = [token.name for token in _tokens(tmp_path)]
    assert len(names) == 2
    assert (
        sum(name.startswith(".mosaic-inflight.taken-CREATOR.") for name in names) == 1
    )
    assert sum(name.startswith(".mosaic-inflight.taken-DEAD.") for name in names) == 1


def test_a_token_of_a_creator_that_still_runs_is_left_alone(tmp_path: Path) -> None:
    dead = _claim("DEAD", pid=1)
    write_inflight(tmp_path, dead)
    _ = take_over(tmp_path, dead, _claim("CREATOR", pid=2))
    clear_inflight(tmp_path)
    write_inflight(tmp_path, dead)

    state = take_over(
        tmp_path, dead, _claim("TAKER", pid=3), creator_never_claimed=_never_claimed()
    )

    assert state == "live"
    assert _holder(tmp_path) == dead


def test_takers_racing_for_a_token_of_a_gone_creator_leave_one_claim(
    tmp_path: Path,
) -> None:
    dead = _claim("DEAD", pid=1)
    write_inflight(tmp_path, dead)
    _ = take_over(tmp_path, dead, _claim("CREATOR", pid=2))
    clear_inflight(tmp_path)
    write_inflight(tmp_path, dead)
    takers = [_claim(f"TAKER-{index}", pid=10 + index) for index in range(8)]
    barrier = threading.Barrier(len(takers))
    states: list[InflightState] = []
    lock = threading.Lock()

    def run(me: InflightMarker) -> None:
        _ = barrier.wait()
        state = take_over(
            tmp_path, dead, me, creator_never_claimed=_never_claimed("CREATOR")
        )
        with lock:
            states.append(state)

    threads = [threading.Thread(target=run, args=(me,)) for me in takers]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert states.count("mine") == 1
    assert _holder(tmp_path) in takers


def test_a_token_of_a_gone_creator_does_not_open_a_claim_another_now_holds(
    tmp_path: Path,
) -> None:
    dead = _claim("DEAD", pid=1)
    write_inflight(tmp_path, dead)
    creator = _claim("CREATOR", pid=2)
    _ = take_over(tmp_path, dead, creator)

    state = take_over(
        tmp_path,
        dead,
        _claim("TAKER", pid=3),
        creator_never_claimed=_never_claimed("CREATOR"),
    )

    assert state == "live"
    assert _holder(tmp_path) == creator


def test_a_stale_taker_cannot_open_the_claim_of_a_creator_that_did_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dead = _claim("DEAD", pid=1)
    write_inflight(tmp_path, dead)
    first = _claim("FIRST", pid=2)
    assert take_over(tmp_path, dead, first) == "mine"
    clear_inflight(tmp_path, execution_id="FIRST")
    third = _claim("THIRD", pid=4)
    assert markers.try_create_inflight(tmp_path, third)

    def stale_read(
        work_dir: Path, *, claim_name: str = INFLIGHT_MARKER_NAME
    ) -> InflightMarker:
        return dead

    monkeypatch.setattr(markers, "read_inflight", stale_read)

    state = take_over(
        tmp_path,
        dead,
        _claim("STALE", pid=3),
        creator_never_claimed=lambda creator: False,
    )

    assert state == "live"
    monkeypatch.undo()
    assert _holder(tmp_path) == third


def test_the_token_of_a_taken_over_creator_names_the_new_creator(
    tmp_path: Path,
) -> None:
    dead = _claim("DEAD", pid=1)
    write_inflight(tmp_path, dead)
    _ = take_over(tmp_path, dead, _claim("CREATOR", pid=2))
    clear_inflight(tmp_path)
    write_inflight(tmp_path, dead)
    taker = _claim("TAKER", pid=3)
    _ = take_over(
        tmp_path, dead, taker, creator_never_claimed=_never_claimed("CREATOR")
    )
    clear_inflight(tmp_path)
    write_inflight(tmp_path, dead)
    (token,) = (
        path
        for path in _tokens(tmp_path)
        if path.name.startswith(".mosaic-inflight.taken-DEAD.")
    )

    assert InflightMarker.model_validate_json(token.read_text()) == taker
    successor = _claim("SUCCESSOR", pid=5)
    state = take_over(
        tmp_path, dead, successor, creator_never_claimed=_never_claimed("TAKER")
    )

    assert state == "mine"
    assert _holder(tmp_path) == successor


def test_a_process_on_another_boot_is_another_process(tmp_path: Path) -> None:
    first_dead = _claim("COMMIT", pid=1)
    write_inflight(tmp_path, first_dead)
    _ = take_over(tmp_path, first_dead, _claim("TAKER-1", pid=2))
    clear_inflight(tmp_path)
    second_dead = first_dead.model_copy(update={"boot_id": "linux:another-boot"})
    write_inflight(tmp_path, second_dead)
    second_taker = _claim("TAKER-2", pid=3)

    assert take_over(tmp_path, second_dead, second_taker) == "mine"

    assert len(_tokens(tmp_path)) == 2
