"""The history of the run ids that reconcile renamed."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from mosaic.core.pipeline.rename_history import (
    RenameHistory,
    RenameHistoryUnreadable,
    read_rename_history,
    record_rename,
    refresh_rename_history,
    rename_history_path,
)
from mosaic.core.pipeline.visibility import OsView
from mosaic.version import installed_version


def _rename(
    base_dir: Path,
    old_run_id: str,
    new_run_id: str,
    *,
    kind: str = "features",
    storage: str = "speed",
) -> RenameHistory:
    return record_rename(
        base_dir,
        kind=kind,
        storage=storage,
        old_run_id=old_run_id,
        new_run_id=new_run_id,
    )


def _entry(
    old_run_id: str,
    new_run_id: str,
    renamed_at: str = "2026-05-01T12:00:00+00:00",
) -> dict[str, object]:
    return {
        "kind": "features",
        "storage": "speed",
        "old_run_id": old_run_id,
        "new_run_id": new_run_id,
        "renamed_at": renamed_at,
        "mosaic_version": "0.1.0",
    }


def _put(base_dir: Path, text: str) -> Path:
    path = rename_history_path(base_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(text, encoding="utf-8")
    return path


def _put_entries(base_dir: Path, *entries: dict[str, object]) -> Path:
    return _put(base_dir, json.dumps({"format": 1, "renames": list(entries)}))


def test_the_history_lives_in_the_reconcile_directory(tmp_path: Path) -> None:
    assert rename_history_path(tmp_path) == (
        tmp_path / ".mosaic" / "reconcile" / "renames.json"
    )


def test_a_rename_is_recorded_with_every_field(tmp_path: Path) -> None:
    before = datetime.now(UTC)
    history = _rename(tmp_path, "0.5-aaaa", "0.5-bbbb")
    after = datetime.now(UTC)

    document = json.loads(rename_history_path(tmp_path).read_text(encoding="utf-8"))
    assert document["format"] == 1
    (written,) = document["renames"]
    renamed_at = datetime.fromisoformat(written.pop("renamed_at"))
    assert before <= renamed_at <= after
    assert renamed_at.utcoffset() == timedelta(0)
    assert written == {
        "kind": "features",
        "storage": "speed",
        "old_run_id": "0.5-aaaa",
        "new_run_id": "0.5-bbbb",
        "mosaic_version": installed_version(),
    }
    assert history == read_rename_history(tmp_path)


def test_a_missing_history_reads_empty_and_is_not_created(tmp_path: Path) -> None:
    history = read_rename_history(tmp_path)

    assert history.entries == ()
    assert history.current("features", "speed", "0.5-aaaa") == "0.5-aaaa"
    assert not (tmp_path / ".mosaic").exists()


def test_current_follows_a_chain(tmp_path: Path) -> None:
    _ = _rename(tmp_path, "a", "b")
    history = _rename(tmp_path, "b", "c")

    assert history.current("features", "speed", "a") == "c"
    assert history.current("features", "speed", "b") == "c"
    assert history.current("features", "speed", "c") == "c"


def test_current_follows_a_rename_back(tmp_path: Path) -> None:
    _ = _rename(tmp_path, "a", "b")
    history = _rename(tmp_path, "b", "a")

    assert history.current("features", "speed", "a") == "a"
    assert history.current("features", "speed", "b") == "a"


@pytest.mark.parametrize(
    ("since", "expected"),
    [
        (None, "b"),
        (datetime(2026, 5, 1, 11, tzinfo=UTC), "b"),
        (datetime(2026, 5, 1, 12, tzinfo=UTC), "b"),
        (datetime(2026, 5, 1, 13, tzinfo=UTC), "a"),
    ],
)
def test_current_skips_the_renames_made_before_since(
    tmp_path: Path, since: datetime | None, expected: str
) -> None:
    _ = _put_entries(tmp_path, _entry("a", "b", "2026-05-01T12:00:00+00:00"))

    history = read_rename_history(tmp_path)

    assert history.current("features", "speed", "a", since=since) == expected


@pytest.mark.parametrize(("hour", "expected"), [(12, "b"), (13, "a")])
def test_a_since_without_a_zone_is_utc(
    tmp_path: Path, hour: int, expected: str
) -> None:
    _ = _put_entries(tmp_path, _entry("a", "b", "2026-05-01T14:00:00+02:00"))
    since = datetime(2026, 5, 1, hour, tzinfo=UTC).replace(tzinfo=None)

    history = read_rename_history(tmp_path)

    assert history.current("features", "speed", "a", since=since) == expected


def test_current_keeps_storages_and_kinds_with_one_id_apart(tmp_path: Path) -> None:
    _ = _rename(tmp_path, "a", "b", storage="speed")
    history = _rename(tmp_path, "a", "c", storage="angle")

    assert history.current("features", "speed", "a") == "b"
    assert history.current("features", "angle", "a") == "c"
    assert history.current("features", "other", "a") == "a"
    assert history.current("labels", "speed", "a") == "a"


def test_an_id_written_again_and_renamed_again_gives_two_entries(
    tmp_path: Path,
) -> None:
    _ = _put_entries(
        tmp_path,
        _entry("a", "b", "2026-05-01T12:00:00+00:00"),
        _entry("a", "c", "2026-05-03T12:00:00+00:00"),
    )

    history = read_rename_history(tmp_path)

    assert len(history.entries) == 2
    assert history.current("features", "speed", "a") == "b"
    written_again = datetime(2026, 5, 2, tzinfo=UTC)
    assert history.current("features", "speed", "a", since=written_again) == "c"


@pytest.mark.parametrize(
    "renames",
    [
        [("a", "b"), ("a", "b")],
        [("a", "b"), ("b", "c"), ("b", "c")],
        [("a", "b"), ("b", "a"), ("b", "a")],
    ],
)
def test_an_entry_listed_twice_changes_no_answer(
    tmp_path: Path, renames: list[tuple[str, str]]
) -> None:
    once = list(dict.fromkeys(renames))
    _ = _put_entries(tmp_path / "once", *(_entry(old, new) for old, new in once))
    _ = _put_entries(tmp_path / "twice", *(_entry(old, new) for old, new in renames))
    single = read_rename_history(tmp_path / "once")
    repeated = read_rename_history(tmp_path / "twice")

    for run_id in ("a", "b", "c"):
        assert repeated.current("features", "speed", run_id) == single.current(
            "features", "speed", run_id
        )


def test_unknown_fields_survive_a_later_rename(tmp_path: Path) -> None:
    entry = {**_entry("a", "b"), "reason": {"moved": [1, 2]}}
    path = _put(tmp_path, json.dumps({"format": 1, "note": "kept", "renames": [entry]}))

    history = _rename(tmp_path, "b", "c")

    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["note"] == "kept"
    assert document["renames"][0] == entry
    assert document["renames"][1]["new_run_id"] == "c"
    assert history.current("features", "speed", "a") == "c"


def _document(**changes: object) -> str:
    entry = {**_entry("a", "b"), **changes}
    return json.dumps({"format": 1, "renames": [entry]})


def _without(field: str) -> str:
    entry = _entry("a", "b")
    del entry[field]
    return json.dumps({"format": 1, "renames": [entry]})


UNREADABLE = {
    "empty": "",
    "cut-short": '{"format": 1, "renames": [',
    "not-utf-8": "\udcff",
    "a-list": "[]",
    "a-string": '"renames"',
    "no-format": '{"renames": []}',
    "higher-format": '{"format": 2, "renames": []}',
    "format-zero": '{"format": 0, "renames": []}',
    "boolean-format": '{"format": true, "renames": []}',
    "float-format": '{"format": 1.0, "renames": []}',
    "text-format": '{"format": "1", "renames": []}',
    "no-renames": '{"format": 1}',
    "renames-not-a-list": '{"format": 1, "renames": {}}',
    "entry-not-an-object": '{"format": 1, "renames": ["a"]}',
    **{f"no-{field}": _without(field) for field in _entry("a", "b")},
    "number-kind": _document(kind=1),
    "null-storage": _document(storage=None),
    "number-old-id": _document(old_run_id=5),
    "number-new-id": _document(new_run_id=5),
    "number-version": _document(mosaic_version=1),
    "number-time": _document(renamed_at=1_700_000_000),
    "text-time": _document(renamed_at="yesterday"),
    "date-only-time": _document(renamed_at="2026-05-01"),
    "time-without-zone": _document(renamed_at="2026-05-01T12:00:00"),
}


@pytest.mark.parametrize("text", UNREADABLE.values(), ids=UNREADABLE.keys())
def test_an_unreadable_history_is_refused_and_left_as_it_is(
    tmp_path: Path, text: str
) -> None:
    path = rename_history_path(tmp_path)
    path.parent.mkdir(parents=True)
    content = text.encode("utf-8", errors="surrogateescape")
    _ = path.write_bytes(content)

    for call in (
        lambda: read_rename_history(tmp_path),
        lambda: _rename(tmp_path, "b", "c"),
    ):
        with pytest.raises(RenameHistoryUnreadable) as raised:
            _ = call()
        assert str(path) in str(raised.value)
        detail = raised.value.error_detail()
        assert detail is not None and detail["path"] == str(path)
        assert raised.value.error_kind == "unavailable"
        assert path.read_bytes() == content


def test_a_history_that_cannot_be_opened_is_unreadable(tmp_path: Path) -> None:
    path = rename_history_path(tmp_path)
    path.mkdir(parents=True)

    with pytest.raises(RenameHistoryUnreadable) as raised:
        _ = read_rename_history(tmp_path)

    assert str(path) in str(raised.value)


class _ArrivingView(OsView):
    """A mount on which another host's history is seen after a refresh."""

    def __init__(self, path: Path, content: str) -> None:
        self.path = path
        self.content = content
        self.refreshed: list[Path] = []

    def refresh_directory(self, path: Path) -> None:
        self.refreshed.append(path)
        if path == self.path.parent:
            path.mkdir(parents=True, exist_ok=True)
            _ = self.path.write_text(self.content, encoding="utf-8")


def test_a_refresh_covers_both_directories_outermost_first(tmp_path: Path) -> None:
    path = rename_history_path(tmp_path)
    view = _ArrivingView(path, "")

    refresh_rename_history(tmp_path, view=view)

    assert view.refreshed == [tmp_path / ".mosaic", tmp_path / ".mosaic" / "reconcile"]


def test_a_rename_is_recorded_on_what_a_refresh_shows(tmp_path: Path) -> None:
    content = json.dumps({"format": 1, "renames": [_entry("x", "y")]})
    view = _ArrivingView(rename_history_path(tmp_path), content)

    history = record_rename(
        tmp_path,
        kind="features",
        storage="speed",
        old_run_id="a",
        new_run_id="b",
        view=view,
    )

    assert [entry.old_run_id for entry in history.entries] == ["x", "a"]
    assert read_rename_history(tmp_path) == history
