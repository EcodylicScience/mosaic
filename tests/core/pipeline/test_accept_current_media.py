"""``accept_current`` over a media index: derivative rows and links come back.

A transcode registers a derivative's row in the derivative media index
(``MediaRows``) and links the original's row to it (``MediaLink``). A writer outside
the fence that held an older copy of an index drops both, and accepting the file
applies the retained media records again, in record order with the others. A media
row that a later retained record removed on purpose stays removed, and so does a link
to a row that was removed. A link is judged by the last whole-index write after it, since the cell ends with the
value the last fenced write gave it: with none the link is applied, a write that lacks
the row removed it, and one that holds the row decides the cell, so the link is applied
only where that cell holds the link's value.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.media.facts_columns import MEDIA_INDEX_COLUMNS
from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.generations import GenerationBuild
from mosaic.core.pipeline.index_commit import (
    IndexBuild,
    accept_current,
    read_index_frame,
    write_index_file,
)
from mosaic.core.pipeline.media_frame import link_media_cell, merge_media_rows
from mosaic.core.pipeline.media_index import media_row_cells
from mosaic.core.pipeline.rows_file import (
    MediaLink,
    MediaRows,
    csv_text,
    list_field,
    parse_rows_file,
)
from mosaic.core.pipeline.visibility import OsView
from mosaic.runlog import is_record
from tests.helpers import SteppedClock, accepted_rows, commit_over, records_of

INDEX_PATH: Final = "media/index.csv"
LINK_COLUMN: Final = "analysis_derivative_path"
PLAYBACK_COLUMN: Final = "playback_derivative_path"


def media_row(path: str, **cells: object) -> dict[str, object]:
    """A media row of the file *path*, its video identity named after the path."""
    row: dict[str, object] = {column: "" for column in MEDIA_INDEX_COLUMNS}
    row.update(
        {
            "name": Path(path).name,
            "group": "g",
            "sequence": "s",
            "abs_path": path,
            "size_bytes": 100,
            "width": 640,
            "height": 480,
            "fps": 30.0,
            "frame_count": 90,
            "video_order": 0,
            "video_uuid": f"uuid-{path}",
        }
    )
    row.update(cells)
    return row


def unchanged(base: pd.DataFrame) -> GenerationBuild[None]:
    return GenerationBuild(base.copy(), None)


def tracked_media_index(base_dir: Path, *rows: dict[str, object]) -> Path:
    """A media index that holds *rows* and has its first generation."""
    index = base_dir / INDEX_PATH
    index.parent.mkdir(parents=True, exist_ok=True)
    text = csv_text(pd.DataFrame(media_row_cells(rows), columns=MEDIA_INDEX_COLUMNS))
    atomic_write(index, lambda temporary: temporary.write_text(text, encoding="utf-8"))
    _ = commit_over(OsView(), base_dir, index, unchanged, SteppedClock())
    return index


def register(base_dir: Path, index: Path, row: dict[str, object]) -> None:
    """Merge the row of a derivative the way a transcode does, recording it."""
    cells = media_row_cells([row])

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        return IndexBuild(
            merge_media_rows(base, cells),
            None,
            mutations=[MediaRows(str(index), tuple(cells))],
        )

    write_index_file(index, build, dataset_dir=base_dir)


def link(
    base_dir: Path, index: Path, uuid: str, cell: str, column: str = LINK_COLUMN
) -> None:
    """Set the link cell of the row of *uuid* the way a transcode does, recording it."""

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        linked = link_media_cell(base, uuid, column, cell)
        assert linked is not None
        return IndexBuild(
            linked, None, mutations=[MediaLink(str(index), uuid, column, cell)]
        )

    write_index_file(index, build, dataset_dir=base_dir)


def remove(base_dir: Path, index: Path, *paths: str) -> None:
    """Write the index again without the rows of *paths*, as a whole-index write."""

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        kept = base[~base["abs_path"].isin(paths)].reset_index(drop=True)
        return IndexBuild(kept, None)

    write_index_file(index, build, dataset_dir=base_dir)


def set_cell(base_dir: Path, index: Path, path: str, column: str, cell: str) -> None:
    """Write the index again with *cell* in *column* of the row of *path*, as a whole write."""

    def build(base: pd.DataFrame) -> IndexBuild[None]:
        changed = base.copy()
        changed.loc[changed["abs_path"] == path, column] = cell
        return IndexBuild(changed, None)

    write_index_file(index, build, dataset_dir=base_dir)


def foreign_write(index: Path, stale: pd.DataFrame, *added: dict[str, object]) -> None:
    """Replace *index* with the rows of *stale* and *added*, outside the fence."""
    rows = pd.DataFrame(media_row_cells(added), columns=MEDIA_INDEX_COLUMNS)
    text = csv_text(pd.concat([stale, rows], ignore_index=True))
    atomic_write(index, lambda temporary: temporary.write_text(text, encoding="utf-8"))


def column_of(index: Path, column: str) -> dict[str, str]:
    frame = read_index_frame(index)
    return dict(zip(frame["abs_path"], frame[column], strict=True))


def paths_of(index: Path) -> list[str]:
    return read_index_frame(index)["abs_path"].tolist()


def test_a_foreign_write_gets_a_derivative_row_and_its_link_back(
    tmp_path: Path,
) -> None:
    index = tracked_media_index(tmp_path, media_row("media/src.mp4"))
    stale = read_index_frame(index)
    register(tmp_path, index, media_row("media/d.mp4"))
    link(tmp_path, index, "uuid-media/src.mp4", "media/d.mp4")
    foreign_write(index, stale, media_row("media/m.mp4"))

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 1
    assert paths_of(index) == ["media/src.mp4", "media/m.mp4", "media/d.mp4"]
    assert column_of(index, LINK_COLUMN) == {
        "media/src.mp4": "media/d.mp4",
        "media/m.mp4": "",
        "media/d.mp4": "",
    }
    assert records_of(tmp_path, index)[-1]["foreign"] is True


def test_media_records_apply_again_in_the_order_they_were_written(
    tmp_path: Path,
) -> None:
    index = tracked_media_index(tmp_path, media_row("media/src.mp4"))
    stale = read_index_frame(index)
    register(tmp_path, index, media_row("media/d.mp4"))
    link(tmp_path, index, "uuid-media/d.mp4", "first.mp4", PLAYBACK_COLUMN)
    link(tmp_path, index, "uuid-media/d.mp4", "second.mp4", PLAYBACK_COLUMN)
    foreign_write(index, stale, media_row("media/m.mp4"))

    _ = accept_current(tmp_path, index)

    assert column_of(index, PLAYBACK_COLUMN)["media/d.mp4"] == "second.mp4"


def test_a_row_the_file_holds_is_not_replaced_by_the_record_of_its_file(
    tmp_path: Path,
) -> None:
    index = tracked_media_index(tmp_path, media_row("media/src.mp4"))
    stale = read_index_frame(index)
    register(tmp_path, index, media_row("media/d.mp4", fps=30.0))
    held = media_row("media/d.mp4", fps=25.0)
    foreign_write(index, stale, held)

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 0
    assert column_of(index, "fps")["media/d.mp4"] == "25.0"
    assert paths_of(index) == ["media/src.mp4", "media/d.mp4"]


def test_a_derivative_row_removed_on_purpose_stays_removed(tmp_path: Path) -> None:
    index = tracked_media_index(tmp_path, media_row("media/src.mp4"))
    stale = read_index_frame(index)
    register(tmp_path, index, media_row("media/d.mp4"))
    remove(tmp_path, index, "media/d.mp4")
    foreign_write(index, stale, media_row("media/m.mp4"))

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 0
    assert paths_of(index) == ["media/src.mp4", "media/m.mp4"]


def test_a_derivative_row_registered_after_the_removal_comes_back(
    tmp_path: Path,
) -> None:
    index = tracked_media_index(tmp_path, media_row("media/src.mp4"))
    stale = read_index_frame(index)
    register(tmp_path, index, media_row("media/d.mp4"))
    remove(tmp_path, index, "media/d.mp4")
    register(tmp_path, index, media_row("media/e.mp4"))
    foreign_write(index, stale, media_row("media/m.mp4"))

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 1
    assert paths_of(index) == ["media/src.mp4", "media/m.mp4", "media/e.mp4"]


def test_a_link_to_a_row_that_was_removed_is_not_applied_and_one_that_was_kept_is(
    tmp_path: Path,
) -> None:
    index = tracked_media_index(
        tmp_path, media_row("media/one.mp4"), media_row("media/two.mp4")
    )
    stale = read_index_frame(index)
    link(tmp_path, index, "uuid-media/one.mp4", "media/d1.mp4")
    link(tmp_path, index, "uuid-media/two.mp4", "media/d2.mp4")
    remove(tmp_path, index, "media/two.mp4")
    foreign_write(index, stale, media_row("media/m.mp4"))

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 0
    assert column_of(index, LINK_COLUMN) == {
        "media/one.mp4": "media/d1.mp4",
        "media/two.mp4": "",
        "media/m.mp4": "",
    }


def test_a_whole_index_write_that_clears_the_cell_decides_it(tmp_path: Path) -> None:
    index = tracked_media_index(tmp_path, media_row("media/src.mp4"))
    stale = read_index_frame(index)
    link(tmp_path, index, "uuid-media/src.mp4", "media/d.mp4")
    set_cell(tmp_path, index, "media/src.mp4", LINK_COLUMN, "")
    foreign_write(index, stale, media_row("media/m.mp4"))

    _ = accept_current(tmp_path, index)

    assert column_of(index, LINK_COLUMN)["media/src.mp4"] == ""


def test_a_whole_index_write_that_gives_the_cell_another_value_decides_it(
    tmp_path: Path,
) -> None:
    index = tracked_media_index(tmp_path, media_row("media/src.mp4"))
    stale = read_index_frame(index)
    link(tmp_path, index, "uuid-media/src.mp4", "media/d.mp4")
    set_cell(tmp_path, index, "media/src.mp4", LINK_COLUMN, "media/other.mp4")
    foreign_write(index, stale, media_row("media/m.mp4"))

    _ = accept_current(tmp_path, index)

    assert column_of(index, LINK_COLUMN)["media/src.mp4"] == ""


def test_a_whole_index_write_that_kept_the_linked_value_leaves_the_link_to_restore(
    tmp_path: Path,
) -> None:
    index = tracked_media_index(
        tmp_path, media_row("media/src.mp4"), media_row("media/gone.mp4")
    )
    stale = read_index_frame(index)
    link(tmp_path, index, "uuid-media/src.mp4", "media/d.mp4")
    remove(tmp_path, index, "media/gone.mp4")
    foreign_write(index, stale, media_row("media/m.mp4"))

    _ = accept_current(tmp_path, index)

    assert column_of(index, LINK_COLUMN)["media/src.mp4"] == "media/d.mp4"


def test_the_last_whole_index_write_after_the_link_decides_the_cell(
    tmp_path: Path,
) -> None:
    index = tracked_media_index(
        tmp_path, media_row("media/src.mp4"), media_row("media/gone.mp4")
    )
    stale = read_index_frame(index)
    link(tmp_path, index, "uuid-media/src.mp4", "media/d.mp4")
    remove(tmp_path, index, "media/gone.mp4")
    set_cell(tmp_path, index, "media/src.mp4", LINK_COLUMN, "")
    foreign_write(index, stale, media_row("media/m.mp4"))

    _ = accept_current(tmp_path, index)

    assert column_of(index, LINK_COLUMN)["media/src.mp4"] == ""


def test_a_link_after_the_last_whole_index_write_is_applied(tmp_path: Path) -> None:
    index = tracked_media_index(tmp_path, media_row("media/src.mp4"))
    stale = read_index_frame(index)
    link(tmp_path, index, "uuid-media/src.mp4", "media/first.mp4")
    set_cell(tmp_path, index, "media/src.mp4", LINK_COLUMN, "")
    link(tmp_path, index, "uuid-media/src.mp4", "media/second.mp4")
    foreign_write(index, stale, media_row("media/m.mp4"))

    _ = accept_current(tmp_path, index)

    assert column_of(index, LINK_COLUMN)["media/src.mp4"] == "media/second.mp4"


def test_a_link_to_a_row_the_file_lacks_adds_no_row(tmp_path: Path) -> None:
    index = tracked_media_index(
        tmp_path, media_row("media/one.mp4"), media_row("media/two.mp4")
    )
    stale = read_index_frame(index)
    link(tmp_path, index, "uuid-media/two.mp4", "media/d2.mp4")
    foreign_write(index, stale[stale["abs_path"] == "media/one.mp4"])

    restored = accepted_rows(accept_current(tmp_path, index))

    assert restored == 0
    assert paths_of(index) == ["media/one.mp4"]


@pytest.mark.parametrize("kind", [MediaRows, MediaLink])
def test_the_generation_that_accepts_the_file_records_the_media_records_it_applied(
    tmp_path: Path, kind: type[MediaRows | MediaLink]
) -> None:
    index = tracked_media_index(tmp_path, media_row("media/src.mp4"))
    stale = read_index_frame(index)
    if kind is MediaRows:
        register(tmp_path, index, media_row("media/d.mp4"))
    else:
        link(tmp_path, index, "uuid-media/src.mp4", "media/d.mp4")
    foreign_write(index, stale, media_row("media/m.mp4"))

    _ = accept_current(tmp_path, index)

    accepted = records_of(tmp_path, index)[-1]
    ranges = [item for item in list_field(accepted, "applied") if is_record(item)]
    assert len(ranges) == 1
    first, last = ranges[0]["from"], ranges[0]["to"]
    assert isinstance(first, int)
    assert isinstance(last, int)
    written = parse_rows_file((tmp_path / str(ranges[0]["file"])).read_bytes())
    applied = [item.mutation for item in written.records if first <= item.seq <= last]
    assert [type(mutation) for mutation in applied] == [kind]
