"""The simulated share behaves as each of its faults says, and as a plain disk without them.

The commit tests run several hosts over one directory through ``SimulatedShare``,
and they trust its faults to be the ones a network mount shows. Each case here
turns one fault on and checks what a host reads, lists and stats, and that the
other hosts and the disk are untouched.
"""

from __future__ import annotations

import errno
import random
from pathlib import Path

import pytest

from tests.helpers import (
    UNPARSABLE_READ,
    HostFaults,
    RecordingView,
    SimulatedShare,
    SteppedClock,
)


def _share(tmp_path: Path, seed: int = 0) -> SimulatedShare:
    return SimulatedShare(tmp_path, seed=seed, sleep=SteppedClock().sleep)


def test_without_faults_every_host_sees_what_another_wrote_at_once(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    writer, reader = share.host("writer"), share.host("reader")
    target = tmp_path / "index.csv"

    writer.write_bytes(target, b"v1")
    writer.write_bytes(target, b"v2")

    assert reader.read_bytes(target) == b"v2"
    assert reader.list_directory(tmp_path) == ("index.csv",)
    assert reader.stat(target).size == 2


def test_a_host_with_a_file_lag_reads_an_earlier_version_of_a_replaced_file(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    writer, reader = share.host("writer"), share.host("reader")
    reader.faults.file_lag = 1
    target = tmp_path / "index.csv"

    writer.write_bytes(target, b"v1")
    writer.write_bytes(target, b"v2")
    behind = (reader.read_bytes(target), reader.stat(target).size)
    writer.write_bytes(target, b"version three")
    still_behind = reader.read_bytes(target)
    reader.refresh_directory(tmp_path)

    assert behind == (b"v1", 2)
    assert still_behind == b"v2"
    assert reader.read_bytes(target) == b"version three"
    assert writer.read_bytes(target) == b"version three"


def test_a_file_that_existed_before_a_replacement_is_the_earlier_version(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    target = tmp_path / "index.csv"
    target.write_bytes(b"original")
    reader = share.host("reader")
    reader.faults.file_lag = 1

    share.host("writer").write_bytes(target, b"replacement")

    assert reader.read_bytes(target) == b"original"


def test_a_file_replaced_by_rename_is_replaced_for_the_lagging_host_later(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    writer, reader = share.host("writer"), share.host("reader")
    target = tmp_path / "index.csv"
    staged = tmp_path / ".stage"
    writer.write_bytes(target, b"old")
    reader.faults.file_lag = 1
    staged.write_bytes(b"new")

    writer.rename(staged, target)

    assert reader.read_bytes(target) == b"old"
    writer.write_bytes(tmp_path / "other", b"x")
    assert reader.read_bytes(target) == b"new"


def test_a_new_file_stays_invisible_by_path_until_the_directory_changes_again(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    writer, reader = share.host("writer"), share.host("reader")
    reader.faults.file_lag = 1
    first, second = tmp_path / "1.json", tmp_path / "2.json"

    writer.write_bytes(first, b"{}")
    with pytest.raises(FileNotFoundError):
        reader.read_bytes(first)
    with pytest.raises(FileNotFoundError):
        reader.stat(first)
    writer.write_bytes(second, b"{}")

    assert reader.read_bytes(first) == b"{}"
    with pytest.raises(FileNotFoundError):
        reader.read_bytes(second)


def test_opening_the_directory_makes_the_newest_file_visible_by_path(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    writer, reader = share.host("writer"), share.host("reader")
    reader.faults.file_lag = 1
    record = tmp_path / "1.json"
    writer.write_bytes(record, b"{}")

    reader.refresh_directory(tmp_path)

    assert reader.read_bytes(record) == b"{}"


def test_listing_the_directory_makes_the_newest_file_visible_by_path(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    writer, reader = share.host("writer"), share.host("reader")
    reader.faults.file_lag = 1
    record = tmp_path / "1.json"
    writer.write_bytes(record, b"{}")

    names = reader.list_directory(tmp_path)

    assert names == ("1.json",)
    assert reader.read_bytes(record) == b"{}"


def test_a_refresh_of_one_directory_leaves_another_directory_lagging(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    writer, reader = share.host("writer"), share.host("reader")
    reader.faults.file_lag = 1
    (tmp_path / "records").mkdir()
    (tmp_path / "rows").mkdir()
    writer.write_bytes(tmp_path / "records" / "1.json", b"{}")
    writer.write_bytes(tmp_path / "rows" / "a.jsonl", b"{}")

    reader.refresh_directory(tmp_path / "records")

    assert reader.read_bytes(tmp_path / "records" / "1.json") == b"{}"
    with pytest.raises(FileNotFoundError):
        reader.read_bytes(tmp_path / "rows" / "a.jsonl")


def test_a_host_sees_its_own_writes_whatever_its_lag(tmp_path: Path) -> None:
    share = _share(tmp_path)
    host = share.host("host")
    host.faults.file_lag = 5
    host.faults.listing_lag = 5
    target = tmp_path / "1.json"

    host.write_bytes(target, b"mine")

    assert host.read_bytes(target) == b"mine"
    assert host.list_directory(tmp_path) == ("1.json",)


def test_a_host_with_a_listing_lag_lists_the_directory_as_it_was(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    writer, reader = share.host("writer"), share.host("reader")
    reader.faults.listing_lag = 1
    writer.write_bytes(tmp_path / "1.json", b"{}")
    writer.write_bytes(tmp_path / "2.json", b"{}")

    assert reader.list_directory(tmp_path) == ("1.json",)
    assert writer.list_directory(tmp_path) == ("1.json", "2.json")
    writer.unlink(tmp_path / "1.json")
    assert reader.list_directory(tmp_path) == ("1.json", "2.json")


def test_a_jittering_lag_reads_several_versions_and_repeats_from_its_seed(
    tmp_path: Path,
) -> None:
    def versions_read(seed: int, directory: Path) -> list[bytes]:
        share = _share(directory, seed=seed)
        writer, reader = share.host("writer"), share.host("reader")
        reader.faults.file_lag = 3
        reader.faults.jitter = True
        target = directory / "index.csv"
        for number in range(6):
            writer.write_bytes(target, f"v{number}".encode())
        return [reader.read_bytes(target) for _ in range(30)]

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "c").mkdir()
    first = versions_read(11, tmp_path / "a")
    again = versions_read(11, tmp_path / "b")
    other = versions_read(12, tmp_path / "c")

    assert first == again
    assert set(first) <= {b"v2", b"v3", b"v4", b"v5"}
    assert len(set(first)) > 1
    assert first != other


def test_a_hole_is_zero_filled_below_the_length_for_one_read(tmp_path: Path) -> None:
    share = _share(tmp_path)
    writer, reader = share.host("writer"), share.host("reader")
    target = tmp_path / "rows.jsonl"
    writer.append_bytes(target, b"first line\n")
    writer.append_bytes(target, b"second line\n")
    reader.faults.holes[target] = [(2, 8)]

    with_hole = reader.read_bytes(target)
    healed = reader.read_bytes(target)

    assert with_hole == b"fi" + bytes(6) + b"ne\nsecond line\n"
    assert len(with_hole) == len(healed)
    assert healed == b"first line\nsecond line\n"
    assert writer.read_bytes(target) == healed


def test_a_link_can_report_eexist_after_it_succeeded(tmp_path: Path) -> None:
    share = _share(tmp_path)
    writer = share.host("writer")
    writer.faults.link_reports_exists = 1
    first, second = tmp_path / ".stage-1", tmp_path / ".stage-2"
    first.write_bytes(b"one")
    second.write_bytes(b"two")

    with pytest.raises(FileExistsError):
        writer.link(first, tmp_path / "1.json")
    writer.link(second, tmp_path / "2.json")

    assert (tmp_path / "1.json").read_bytes() == b"one"
    assert writer.stat(tmp_path / "1.json").link_count == 2
    assert (tmp_path / "2.json").read_bytes() == b"two"


def test_a_link_to_a_name_that_exists_reports_eexist_to_the_loser(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    winner, loser = share.host("winner"), share.host("loser")
    (tmp_path / ".stage-w").write_bytes(b"winner")
    (tmp_path / ".stage-l").write_bytes(b"loser")

    winner.link(tmp_path / ".stage-w", tmp_path / "1.json")
    with pytest.raises(FileExistsError):
        loser.link(tmp_path / ".stage-l", tmp_path / "1.json")

    assert (tmp_path / "1.json").read_bytes() == b"winner"


def test_a_read_after_eexist_is_missing_empty_or_unparsable_before_it_heals(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    winner, loser = share.host("winner"), share.host("loser")
    loser.faults.read_after_exists = ("enoent", "empty", "unparsable")
    record = tmp_path / "1.json"
    (tmp_path / ".stage-w").write_bytes(b'{"token": "w"}')
    (tmp_path / ".stage-l").write_bytes(b'{"token": "l"}')
    winner.link(tmp_path / ".stage-w", record)
    with pytest.raises(FileExistsError):
        loser.link(tmp_path / ".stage-l", record)

    with pytest.raises(FileNotFoundError):
        loser.read_bytes(record)
    empty = loser.read_bytes(record)
    unparsable = loser.read_bytes(record)

    assert empty == b""
    assert unparsable == UNPARSABLE_READ
    assert loser.read_bytes(record) == b'{"token": "w"}'
    assert winner.read_bytes(record) == b'{"token": "w"}'


def test_a_read_after_eexist_is_clean_for_a_host_that_did_not_lose(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    winner, loser, bystander = (
        share.host("winner"),
        share.host("loser"),
        share.host("bystander"),
    )
    loser.faults.read_after_exists = ("empty",)
    bystander.faults.read_after_exists = ("empty",)
    record = tmp_path / "1.json"
    (tmp_path / ".stage-w").write_bytes(b"w")
    (tmp_path / ".stage-l").write_bytes(b"l")
    winner.link(tmp_path / ".stage-w", record)
    with pytest.raises(FileExistsError):
        loser.link(tmp_path / ".stage-l", record)

    assert bystander.read_bytes(record) == b"w"


def test_a_scripted_read_outcome_applies_to_the_next_read_of_that_path_only(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    host = share.host("host")
    target, other = tmp_path / "1.json", tmp_path / "2.json"
    host.write_bytes(target, b"{}")
    host.write_bytes(other, b"{}")
    host.faults.read_outcomes[target] = ["empty"]

    assert host.read_bytes(other) == b"{}"
    assert host.read_bytes(target) == b""
    assert host.read_bytes(target) == b"{}"


def test_a_refused_open_raises_einval_for_the_scripted_reads_and_lookups_only(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    host = share.host("host")
    target = tmp_path / "index.csv"
    host.write_bytes(target, b"v1")
    host.faults.read_outcomes[target] = ["einval"]
    host.faults.refused_stats[target] = 1

    with pytest.raises(OSError) as read_refused:
        _ = host.read_bytes(target)
    with pytest.raises(OSError) as stat_refused:
        _ = host.stat(target)

    assert read_refused.value.errno == errno.EINVAL
    assert stat_refused.value.errno == errno.EINVAL
    assert host.read_bytes(target) == b"v1"
    assert host.stat(target).size == 2


def _stalls_for(share: SimulatedShare, host_name: str, directory: Path) -> list[float]:
    host = share.host(host_name)
    host.faults.stall_probability = 0.5
    host.faults.stall_seconds = 4.0
    for number in range(20):
        host.write_bytes(directory / f"{host_name}-{number}", b"x")
    return [seconds for name, seconds in share.stalls if name == host_name]


def test_stalls_between_operations_repeat_from_the_seed(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "c").mkdir()
    first = _stalls_for(_share(tmp_path / "a", seed=5), "writer", tmp_path / "a")
    again = _stalls_for(_share(tmp_path / "b", seed=5), "writer", tmp_path / "b")
    other = _stalls_for(_share(tmp_path / "c", seed=6), "writer", tmp_path / "c")

    assert first == again
    assert first != other
    assert 0 < len(first) < 20
    assert all(0.0 <= seconds <= 4.0 for seconds in first)


def test_the_stalls_of_one_host_do_not_depend_on_the_operations_of_another(
    tmp_path: Path,
) -> None:
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    alone = _share(tmp_path / "a", seed=5)
    mixed = _share(tmp_path / "b", seed=5)
    noisy = mixed.host("noisy")
    noisy.faults.stall_probability = 1.0
    noisy.faults.stall_seconds = 1.0
    noisy.write_bytes(tmp_path / "b" / "noise", b"x")

    assert _stalls_for(alone, "writer", tmp_path / "a") == _stalls_for(
        mixed, "writer", tmp_path / "b"
    )


def test_a_stall_comes_before_each_kind_of_operation(tmp_path: Path) -> None:
    share = _share(tmp_path)
    host = share.host("host")
    host.faults.stall_probability = 1.0
    host.faults.stall_seconds = 1.0
    staged, target = tmp_path / ".stage", tmp_path / "1.json"
    staged.write_bytes(b"{}")

    host.write_bytes(tmp_path / "a", b"x")
    host.append_bytes(tmp_path / "a", b"y")
    host.link(staged, target)
    host.read_bytes(target)
    host.stat(target)
    host.list_directory(tmp_path)
    host.refresh_directory(tmp_path)
    host.fsync_directory(tmp_path)
    host.rename(tmp_path / "a", tmp_path / "b")
    host.unlink(tmp_path / "b")

    assert len(share.stalls) == 10


def test_a_path_outside_the_share_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "share"
    root.mkdir()
    host = _share(root).host("host")

    with pytest.raises(ValueError, match="outside"):
        host.read_bytes(tmp_path / "elsewhere")


def test_drawn_faults_repeat_from_the_seed_and_stay_in_range() -> None:
    first = HostFaults.drawn(random.Random(4))
    again = HostFaults.drawn(random.Random(4))
    draws = [HostFaults.drawn(random.Random(seed)) for seed in range(40)]

    assert first == again
    assert len({(d.file_lag, d.listing_lag, d.link_reports_exists) for d in draws}) > 3
    assert all(0 <= d.file_lag <= 3 and 0 <= d.listing_lag <= 3 for d in draws)
    assert all(0 <= d.link_reports_exists <= 2 for d in draws)
    assert all(0.0 <= d.stall_probability <= 1.0 for d in draws)


def test_a_directory_made_through_a_host_is_seen_by_a_lagging_host_after_its_lag(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    writer, reader = share.host("writer"), share.host("reader")
    reader.faults.file_lag = 2
    folder = tmp_path / "features" / "run"

    writer.make_directory(folder)
    with pytest.raises(FileNotFoundError):
        reader.stat(folder)
    writer.write_bytes(tmp_path / "features" / "one", b"1")
    writer.write_bytes(tmp_path / "features" / "two", b"2")

    assert reader.stat(folder).size >= 0
    assert writer.stat(folder).size >= 0


def test_a_directory_made_through_a_host_is_seen_at_once_after_a_refresh(
    tmp_path: Path,
) -> None:
    share = _share(tmp_path)
    writer, reader = share.host("writer"), share.host("reader")
    reader.faults.file_lag = 5
    folder = tmp_path / "features" / "run"

    writer.make_directory(folder)
    reader.refresh_directory(tmp_path / "features")

    assert reader.stat(folder).size >= 0


def test_a_directory_that_was_not_made_through_a_host_stats_from_the_disk(
    tmp_path: Path,
) -> None:
    reader = _share(tmp_path).host("reader")
    reader.faults.file_lag = 3
    (tmp_path / "plain").mkdir()

    assert reader.stat(tmp_path / "plain").size >= 0
    with pytest.raises(FileNotFoundError):
        reader.stat(tmp_path / "missing")


def test_a_recording_view_notes_each_call_and_runs_its_hook_before_the_call(
    tmp_path: Path,
) -> None:
    host = _share(tmp_path).host("host")
    view = RecordingView(host)
    target = tmp_path / "a"
    seen: list[tuple[str, Path]] = []
    view.hook = lambda operation, path: seen.append((operation, path))

    host.write_bytes(target, b"x")
    view.read_bytes(target)
    view.stat(target)

    assert [name for name, _ in view.calls] == ["read_bytes", "stat"]
    assert seen == view.calls
    assert view.count("read_bytes", under=tmp_path) == 1
    assert view.count("read_bytes", under=tmp_path / "elsewhere") == 0


def test_a_recording_view_hides_a_path_and_everything_below_it(tmp_path: Path) -> None:
    host = _share(tmp_path).host("host")
    folder = tmp_path / "run"
    folder.mkdir()
    host.write_bytes(folder / "params.json", b"{}")
    host.write_bytes(tmp_path / "kept", b"x")
    view = RecordingView(host)
    view.invisible.add(folder)

    with pytest.raises(FileNotFoundError):
        view.read_bytes(folder / "params.json")
    with pytest.raises(FileNotFoundError):
        view.stat(folder)

    assert view.list_directory(tmp_path) == ("kept",)
    assert view.read_bytes(tmp_path / "kept") == b"x"


def test_a_recording_view_lists_the_paths_a_stat_or_a_read_found_nothing_for(
    tmp_path: Path,
) -> None:
    host = _share(tmp_path).host("host")
    view = RecordingView(host)
    present, absent = tmp_path / "present", tmp_path / "absent"
    host.write_bytes(present, b"x")

    _ = view.stat(present)
    with pytest.raises(FileNotFoundError):
        _ = view.stat(absent)
    with pytest.raises(FileNotFoundError):
        _ = view.read_bytes(absent)

    assert view.misses == [absent, absent]


def _hides_until_changed(tmp_path: Path) -> tuple[SimulatedShare, Path]:
    """A share whose reader misses a file until its directory changes again."""
    share = _share(tmp_path)
    share.host("reader").faults.hidden_until_changed = True
    record = tmp_path / "records" / "1.json"
    record.parent.mkdir()
    share.host("writer").write_bytes(record, b"{}")
    return share, record


def test_a_file_hidden_until_its_directory_changes_stays_so_after_refresh_and_listing(
    tmp_path: Path,
) -> None:
    share, record = _hides_until_changed(tmp_path)
    reader = share.host("reader")

    for _ in range(2):
        reader.refresh_directory(record.parent)
        assert reader.list_directory(record.parent) == ()
        with pytest.raises(FileNotFoundError):
            reader.stat(record)
        with pytest.raises(FileNotFoundError):
            reader.read_bytes(record)

    assert share.host("writer").read_bytes(record) == b"{}"


@pytest.mark.parametrize("changer", ["reader", "writer"])
def test_a_change_of_the_directory_by_either_host_shows_the_hidden_file(
    tmp_path: Path, changer: str
) -> None:
    share, record = _hides_until_changed(tmp_path)
    reader = share.host("reader")

    share.host(changer).change_directory(record.parent)

    assert reader.read_bytes(record) == b"{}"
    assert reader.list_directory(record.parent) == ("1.json",)
    assert sorted(entry.name for entry in record.parent.iterdir()) == ["1.json"]


def test_a_file_written_after_a_change_is_hidden_again(tmp_path: Path) -> None:
    share, record = _hides_until_changed(tmp_path)
    reader, writer = share.host("reader"), share.host("writer")
    reader.change_directory(record.parent)
    second = record.with_name("2.json")

    writer.write_bytes(second, b"{}")

    assert reader.read_bytes(record) == b"{}"
    with pytest.raises(FileNotFoundError):
        reader.read_bytes(second)


def test_a_host_cannot_change_a_directory_that_it_does_not_see(tmp_path: Path) -> None:
    share = _share(tmp_path)
    writer, reader = share.host("writer"), share.host("reader")
    reader.faults.hidden_until_changed = True
    folder = tmp_path / "run"
    writer.make_directory(folder)

    with pytest.raises(FileNotFoundError):
        reader.change_directory(folder)
    reader.change_directory(tmp_path)
    reader.change_directory(folder)

    assert list(folder.iterdir()) == []


def test_a_recording_view_passes_a_change_on_and_hides_a_hidden_directory(
    tmp_path: Path,
) -> None:
    share, record = _hides_until_changed(tmp_path)
    view = RecordingView(share.host("reader"))

    view.change_directory(record.parent)
    view.invisible.add(record.parent)
    with pytest.raises(FileNotFoundError):
        view.change_directory(record.parent)

    assert view.count("change_directory") == 2
    assert share.host("reader").read_bytes(record) == b"{}"
