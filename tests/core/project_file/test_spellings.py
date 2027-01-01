"""The spelling of folders, with the disk's answer given, so that any disk runs it.

``one_file`` is replaced by a comparison that ignores case, as the disk of a Mac
answers.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.manifest import LabelsScanSource, TracksScanSource
from mosaic.core.project_file import plan_export, spellings
from mosaic.core.project_file.places import OutsideSource, Places
from mosaic.core.project_file.spellings import FolderSpellings
from tests.helpers import make_dataset


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Path, Path]]:
    """The folders that the disk was asked to compare."""
    found: list[tuple[Path, Path]] = []

    def one_file(first: Path, second: Path) -> bool:
        found.append((first, second))
        return first.name.casefold() == second.name.casefold()

    monkeypatch.setattr(spellings, "one_file", one_file)
    return found


def _folders(tmp_path: Path, *names: str) -> list[Path]:
    paths = [tmp_path / "far" / name for name in names]
    for path in paths:
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _parts(folder: str, name: str = "x.csv") -> tuple[str, ...]:
    return ("imported", "tracks", "t", "far", folder, name)


def test_a_name_that_no_walk_gave_follows_the_walk(
    asked: list[tuple[Path, Path]], tmp_path: Path
) -> None:
    upper, lower = _folders(tmp_path, "A", "a")
    found = FolderSpellings()
    found.add(_parts("A"), upper / "x.csv")
    found.add(_parts("a", "y.csv"), lower / "y.csv", walked=True)

    assert found.choose() == set()
    assert found.spell(_parts("A"), upper / "x.csv") == _parts("a")
    assert found.spell(_parts("a"), lower / "x.csv") == _parts("a")
    assert asked


def test_two_walks_that_spell_a_folder_in_two_ways_are_torn(
    asked: list[tuple[Path, Path]], tmp_path: Path
) -> None:
    upper, lower = _folders(tmp_path, "A", "a")
    found = FolderSpellings()
    found.add(_parts("A"), upper / "x.csv", walked=True)
    found.add(_parts("a", "y.csv"), lower / "y.csv", walked=True)
    # A third spelling that no walk gave is not named.
    [third] = _folders(tmp_path / "other", "a")
    found.add(_parts("a", "z.csv"), third / "z.csv")

    assert found.choose() == {str(upper), str(lower)}


def test_folders_that_the_disk_tells_apart_keep_their_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upper, lower = _folders(tmp_path, "A", "a")

    def same_path(first: Path, second: Path) -> bool:
        return first == second

    monkeypatch.setattr(spellings, "one_file", same_path)
    found = FolderSpellings()
    found.add(_parts("A"), upper / "x.csv", walked=True)
    found.add(_parts("a"), lower / "x.csv", walked=True)

    assert found.choose() == set()
    assert found.spell(_parts("A"), upper / "x.csv") == _parts("A")
    assert found.spell(_parts("a"), lower / "x.csv") == _parts("a")


def test_a_name_that_none_recorded_takes_the_first_seen(
    asked: list[tuple[Path, Path]], tmp_path: Path
) -> None:
    upper, lower = _folders(tmp_path, "A", "a")
    found = FolderSpellings()
    _ = found.choose()

    assert found.spell(_parts("A"), upper / "x.csv") == _parts("A")
    assert found.spell(_parts("a"), lower / "x.csv") == _parts("A")
    assert asked


def test_one_spelling_of_a_folder_asks_the_disk_nothing(
    asked: list[tuple[Path, Path]], tmp_path: Path
) -> None:
    [upper] = _folders(tmp_path, "A")
    found = FolderSpellings()
    for name in ("x.csv", "y.csv"):
        found.add(_parts("A", name), upper / name, walked=True)
    _ = found.choose()
    for name in ("x.csv", "y.csv"):
        _ = found.spell(_parts("A", name), upper / name)

    assert asked == []


def test_a_source_without_files_follows_the_walked_folder(
    asked: list[tuple[Path, Path]], tmp_path: Path
) -> None:
    far = tmp_path / "far"
    upper, lower = _folders(tmp_path, "A", "a")
    places = Places(
        [
            OutsideSource("tracks", "outer", far),
            OutsideSource("tracks", "inner", lower),
        ]
    )
    place = ("imported", "tracks", "outer", "far")
    places.walked(upper / "x.csv", (*place, "A", "x.csv"))
    places.allocate()

    assert places.unify() == set()
    assert places.member(upper / "x.csv") == (*place, "A", "x.csv")
    assert places.source_parts("tracks", "inner") == (*place, "A")
    assert asked


def test_a_walked_name_keeps_the_mark_of_its_walk(
    asked: list[tuple[Path, Path]], tmp_path: Path
) -> None:
    upper, lower = _folders(tmp_path, "A", "a")
    found = FolderSpellings()
    found.add(_parts("a"), lower / "x.csv", walked=True)
    found.add(_parts("a"), lower / "x.csv")
    found.add(_parts("A", "y.csv"), upper / "y.csv")

    assert found.choose() == set()
    assert found.spell(_parts("A", "y.csv"), upper / "y.csv") == _parts("a", "y.csv")
    assert asked


def test_a_row_follows_the_spelling_of_a_walk(
    asked: list[tuple[Path, Path]], tmp_path: Path
) -> None:
    far = tmp_path / "far"
    upper, lower = _folders(tmp_path, "A", "a")
    for path in (upper / "x.csv", lower / "y.csv"):
        _ = path.write_text("x\n")
    places = Places([OutsideSource("tracks", "t", far)])
    place = ("imported", "tracks", "t", "far")
    places.walked(lower / "y.csv", (*place, "a", "y.csv"))
    places.named(upper / "x.csv", "tracks")
    places.allocate()

    assert places.unify() == set()
    assert places.member(upper / "x.csv") == (*place, "a", "x.csv")
    assert asked


def test_one_file_that_two_walks_spell_in_two_ways_refuses(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    far = (tmp_path / "far").resolve()
    far.mkdir()
    first, second = far / "x.csv", far / "X.csv"
    _ = first.write_text("x\n")
    # A disk that ignores case finds it. Another gets a second name.
    if not second.exists():
        second.hardlink_to(first)
    ds.add_scan_source(
        TracksScanSource(
            id="t", path=str(far), src_format="trex_npz", files=(first.name,)
        )
    )
    ds.add_scan_source(
        LabelsScanSource(
            id="l",
            path=str(far),
            src_format="boris_aggregated_csv",
            files=(second.name,),
        )
    )
    # Each row then names the file as its own source lists it.
    _ = ds.scan_tracks()
    _ = ds.scan_labels()

    [refusal] = plan_export(ds).refusals

    assert "Write the source path the same way" in refusal.message
    assert refusal.reason == "outside_files"
    assert set(refusal.paths) == {str(first), str(second)}
