"""Resolving a list of stored paths gives the answers that resolving each one does."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mosaic.core.stored_paths import (
    PATH_MAP_VARIABLE,
    PathMapError,
    link_tree,
    normalize_path_map,
    path_map_from_environment,
    remap_single_path,
    resolve_stored_path,
    resolve_stored_paths,
    reverse_path_map,
    stored_form,
    tree_relative_cell,
)
from tests.helpers import count_stats


def test_a_list_resolves_as_each_cell_does(tmp_path: Path) -> None:
    anchor = (tmp_path / "study").resolve()
    (anchor / "tracks" / "v1").mkdir(parents=True)
    (anchor / "elsewhere").mkdir()
    (anchor / "alias").symlink_to(anchor / "elsewhere", target_is_directory=True)
    _ = (anchor / "elsewhere" / "real.parquet").write_bytes(b"x")
    (anchor / "tracks" / "link.parquet").symlink_to(
        anchor / "elsewhere" / "real.parquet"
    )
    outside = tmp_path / "outside" / "a.parquet"
    outside.parent.mkdir()
    _ = outside.write_bytes(b"x")
    cells = [
        "tracks/v1/a.parquet",
        "tracks/v1/b.parquet",
        "alias/real.parquet",
        "alias/missing.parquet",
        "tracks/link.parquet",
        "tracks/../tracks/v1/c.parquet",
        "never/made/d.parquet",
        str(outside),
        str(tmp_path / "gone" / "e.parquet"),
        "a.parquet",
    ]

    resolved = resolve_stored_paths(cells, lambda: anchor)

    assert resolved == [resolve_stored_path(cell, anchor) for cell in cells]


def test_an_absent_path_is_remapped_as_a_single_one_is(tmp_path: Path) -> None:
    anchor = tmp_path / "study"
    moved = tmp_path / "moved"
    (moved / "tracks").mkdir(parents=True)
    path_map = [(tmp_path / "gone", moved)]
    cell = str(tmp_path / "gone" / "tracks" / "a.parquet")

    [resolved] = resolve_stored_paths([cell], lambda: anchor, path_map=path_map)

    assert resolved == resolve_stored_path(cell, anchor, path_map=path_map)
    assert resolved == moved / "tracks" / "a.parquet"


def test_the_anchor_is_asked_for_only_when_a_cell_is_relative(tmp_path: Path) -> None:
    asked: list[int] = []

    def anchor() -> Path:
        asked.append(1)
        return tmp_path

    _ = resolve_stored_paths([str(tmp_path / "a")], anchor)
    assert asked == []

    _ = resolve_stored_paths(["a", "b/c", "b/d"], anchor)
    assert asked == [1]


def test_a_path_under_the_base_is_stored_relative_to_it(tmp_path: Path) -> None:
    base = tmp_path / "study"

    assert stored_form(base / "tracks" / "a.parquet", base) == str(
        Path("tracks") / "a.parquet"
    )


def test_a_path_outside_the_base_is_stored_as_it_is(tmp_path: Path) -> None:
    base = tmp_path / "study"
    outside = tmp_path / "elsewhere" / "a.parquet"

    assert stored_form(outside, base) == str(outside)


def test_a_sibling_that_shares_the_base_prefix_is_outside_it(tmp_path: Path) -> None:
    base = tmp_path / "study"
    sibling = tmp_path / "study2" / "a.parquet"

    assert stored_form(sibling, base) == str(sibling)


def test_the_base_itself_is_stored_as_a_dot(tmp_path: Path) -> None:
    base = tmp_path / "study"

    assert stored_form(base, base) == str(Path("."))


def test_a_stored_form_resolves_back_to_its_path(tmp_path: Path) -> None:
    anchor = tmp_path.resolve() / "study"
    inside = anchor / "tracks" / "a.parquet"
    outside = tmp_path.resolve() / "elsewhere" / "a.parquet"

    assert resolve_stored_path(stored_form(inside, anchor), anchor) == inside
    assert resolve_stored_path(stored_form(outside, anchor), anchor) == outside


# --- the tree of a relative link ------------------------------------------------


def _raise_value_error(*_args: object) -> str:
    raise ValueError("paths on two drives")


@pytest.mark.parametrize(
    ("link", "tree"),
    [("../share", "data"), ("../../examples/calms21", ".")],
    ids=["sibling", "two-levels-up"],
)
def test_a_links_tree_is_where_its_parent_steps_lead(
    tmp_path: Path, link: str, tree: str
) -> None:
    base = tmp_path.resolve() / "data" / "fork"

    assert link_tree(base, Path(os.path.normpath(base / link))) == Path(
        os.path.normpath(tmp_path.resolve() / tree)
    )


def test_a_links_tree_is_found_without_resolving_a_path(tmp_path: Path) -> None:
    base = tmp_path.resolve() / "data" / "fork"
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "share").symlink_to(
        tmp_path / "elsewhere", target_is_directory=True
    )

    assert link_tree(base, base.parent / "share") == tmp_path.resolve() / "data"


def test_a_tree_at_the_file_system_root_is_none() -> None:
    base = Path(Path.cwd().anchor) / "fork"

    assert link_tree(base, base.parent / "share") is None


def test_a_tree_that_commonpath_refuses_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(os.path, "commonpath", _raise_value_error)

    assert link_tree(tmp_path.resolve() / "fork", tmp_path.resolve() / "share") is None


def _tree(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """A tree holding a fork, a share and a video, as resolved paths."""
    tree = tmp_path.resolve() / "data"
    fork = tree / "fork"
    share = tree / "share"
    video = share / "media_raw" / "s1.mp4"
    fork.mkdir(parents=True)
    video.parent.mkdir(parents=True)
    _ = video.write_bytes(b"video")
    return tree, fork, share, video


def test_a_file_under_the_tree_is_stored_relative_to_the_anchor(
    tmp_path: Path,
) -> None:
    tree, fork, share, video = _tree(tmp_path)

    cell = tree_relative_cell(video, video, fork, tree, share)

    assert cell == "../share/media_raw/s1.mp4"
    assert cell == Path(os.path.relpath(video, fork)).as_posix()


def test_a_file_outside_the_tree_is_none(tmp_path: Path) -> None:
    tree, fork, share, _video = _tree(tmp_path)
    outside = tmp_path.resolve() / "outside" / "s3.npy"
    outside.parent.mkdir()
    _ = outside.write_bytes(b"s3")

    assert tree_relative_cell(outside, outside, fork, tree, share) is None


def test_a_file_reached_through_a_symlink_is_none(tmp_path: Path) -> None:
    tree, fork, share, video = _tree(tmp_path)
    alias = tree / "alias"
    alias.symlink_to(share, target_is_directory=True)
    lexical = alias / "media_raw" / "s1.mp4"

    assert tree_relative_cell(lexical, video, fork, tree, share) is None


def test_a_target_reached_through_a_symlink_is_none(tmp_path: Path) -> None:
    tree, fork, share, video = _tree(tmp_path)
    alias = tree / "alias"
    alias.symlink_to(share, target_is_directory=True)

    assert tree_relative_cell(video, video, fork, tree, alias) is None


def test_a_file_a_path_map_moved_is_none(tmp_path: Path) -> None:
    tree, fork, share, video = _tree(tmp_path)
    moved = tree / "moved" / "s1.mp4"
    moved.parent.mkdir()
    _ = moved.write_bytes(b"video")

    assert tree_relative_cell(video, moved, fork, tree, share) is None


def test_a_file_with_no_tree_is_none(tmp_path: Path) -> None:
    _tree_path, fork, share, video = _tree(tmp_path)

    assert tree_relative_cell(video, video, fork, None, share) is None


def test_a_cell_that_relpath_refuses_is_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tree, fork, share, video = _tree(tmp_path)
    monkeypatch.setattr(os.path, "relpath", _raise_value_error)

    assert tree_relative_cell(video, video, fork, tree, share) is None


def test_the_variable_is_named_mosaic_path_map() -> None:
    assert PATH_MAP_VARIABLE == "MOSAIC_PATH_MAP"


def test_an_unset_variable_gives_no_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PATH_MAP_VARIABLE, raising=False)
    assert path_map_from_environment() == []


@pytest.mark.parametrize("value", ["", "   ", "\n", "{}", " {} "])
def test_an_empty_value_gives_no_map(value: str) -> None:
    assert path_map_from_environment({PATH_MAP_VARIABLE: value}) == []


def test_the_process_environment_is_read_when_none_is_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        PATH_MAP_VARIABLE, '{"/data": "/mnt/share/jacob/mosaic_datasets"}'
    )
    assert path_map_from_environment() == [
        (Path("/data"), Path("/mnt/share/jacob/mosaic_datasets"))
    ]


def test_a_given_environment_is_read_instead_of_the_process_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PATH_MAP_VARIABLE, '{"/data": "/mnt"}')
    assert path_map_from_environment({}) == []


def test_two_pairs_sort_longest_source_first() -> None:
    environ = {PATH_MAP_VARIABLE: '{"/data": "/mnt/a", "/data/deep/er": "/mnt/b"}'}
    assert path_map_from_environment(environ) == [
        (Path("/data/deep/er"), Path("/mnt/b")),
        (Path("/data"), Path("/mnt/a")),
    ]


def test_a_tilde_prefix_is_expanded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", "/home/someone")
    pairs = path_map_from_environment({PATH_MAP_VARIABLE: '{"/data": "~/mounted"}'})
    assert pairs == [(Path("/data"), Path("/home/someone/mounted"))]


@pytest.mark.parametrize(
    "value",
    [
        "not json",
        '{"/data": "/mnt"',
        '[["/data", "/mnt"]]',
        '"/data"',
        "3",
        '{"/data": 3}',
        '{"/data": null}',
        '{"": "/mnt"}',
        '{"/data": ""}',
        '{"data": "/mnt"}',
        '{"/data": "mnt"}',
        '{"/data": "/mnt", "/other": "/mnt/"}',
        '{"/a": "/a", "/b": "/a"}',
        '{"/a": "/a/", "/b": "/a"}',
    ],
)
def test_a_malformed_value_names_the_variable(value: str) -> None:
    with pytest.raises(PathMapError, match=PATH_MAP_VARIABLE):
        _ = path_map_from_environment({PATH_MAP_VARIABLE: value})


def test_a_malformed_value_is_not_a_value_error() -> None:
    with pytest.raises(PathMapError) as caught:
        _ = path_map_from_environment({PATH_MAP_VARIABLE: "not json"})
    assert not isinstance(caught.value, ValueError)


def test_the_message_gives_the_expected_shape_and_an_example() -> None:
    with pytest.raises(PathMapError) as caught:
        _ = path_map_from_environment({PATH_MAP_VARIABLE: "[1]"})
    assert '{"/data": "/mnt/share/data"}' in str(caught.value)


def test_a_prefix_matches_by_path_component() -> None:
    pairs = path_map_from_environment({PATH_MAP_VARIABLE: '{"/data": "/mnt"}'})
    assert remap_single_path(Path("/data2/x"), pairs) is None
    assert remap_single_path(Path("/data/x"), pairs) == Path("/mnt/x")


def test_a_trailing_slash_on_a_prefix_maps_alike() -> None:
    plain = path_map_from_environment({PATH_MAP_VARIABLE: '{"/data": "/mnt"}'})
    slashed = path_map_from_environment({PATH_MAP_VARIABLE: '{"/data/": "/mnt/"}'})
    assert slashed == plain
    assert remap_single_path(Path("/data/x"), slashed) == Path("/mnt/x")


def test_normalizing_drops_empty_and_identical_pairs_and_sorts_longest_first() -> None:
    assert normalize_path_map(
        {"": "/a", "/b": "", "/c": "/c", "/d": "/e", "/d/f": "/g"}
    ) == [(Path("/d/f"), Path("/g")), (Path("/d"), Path("/e"))]


def test_reversing_a_map_puts_the_longest_destination_first() -> None:
    assert reverse_path_map(
        [(Path("/a"), Path("/mnt")), (Path("/b"), Path("/mnt/deep"))]
    ) == [(Path("/mnt/deep"), Path("/b")), (Path("/mnt"), Path("/a"))]


def test_a_lone_identity_pair_gives_no_map() -> None:
    assert path_map_from_environment({PATH_MAP_VARIABLE: '{"/a": "/a"}'}) == []


@pytest.mark.parametrize("path_map", [None, []])
def test_an_absolute_path_with_no_pairs_is_returned_without_a_stat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path_map: list[tuple[Path, Path]] | None,
) -> None:
    cell = tmp_path / "gone" / "a.parquet"
    calls = count_stats(monkeypatch)

    assert resolve_stored_path(cell, tmp_path, path_map=path_map) == cell
    assert calls == []
