"""The test helper that shows the error of each entry an attempt loses."""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.ops import run_op
from mosaic.core.pipeline.run import AllEntriesFailed
from mosaic.core.pipeline.transcode import TranscodeParams
from mosaic.core.scope import Scope
from tests.helpers import make_dataset, no_entry_lost, write_mjpeg_avi

GOOD = ("", "good")
BAD = ("", "bad")


@pytest.fixture
def ds(tmp_path: Path, requires_ffmpeg: None) -> Dataset:
    """Two indexed videos that need a transcode, one emptied after its indexing."""
    ds = make_dataset(tmp_path, roots=("media_raw", "media", "tracks"))
    raw = ds.get_root("media_raw")
    for _, sequence in (GOOD, BAD):
        write_mjpeg_avi(raw / f"{sequence}.avi")
    ds.index_media([raw], extensions=(".avi",))
    _ = (raw / "bad.avi").write_bytes(b"")
    return ds


def _transcode(ds: Dataset, *entries: tuple[str, str]) -> None:
    _ = run_op(
        ds,
        "transcode",
        TranscodeParams(target="analysis"),
        scope=Scope(entries=list(entries)),
    )


def test_a_block_that_loses_no_entry_passes(ds: Dataset) -> None:
    with no_entry_lost(ds):
        _transcode(ds, GOOD)


def test_an_entry_lost_beside_another_fails_with_its_error(ds: Dataset) -> None:
    with pytest.raises(AssertionError, match=r"bad: .*bad\.avi"), no_entry_lost(ds):
        _transcode(ds, GOOD, BAD)


def test_a_run_that_loses_every_entry_fails_with_their_errors(ds: Dataset) -> None:
    with (
        pytest.raises(AssertionError, match=r"bad: .*bad\.avi") as failed,
        no_entry_lost(ds),
    ):
        _transcode(ds, BAD)

    assert isinstance(failed.value.__cause__, AllEntriesFailed)


def test_an_entry_lost_before_the_block_does_not_count(ds: Dataset) -> None:
    with pytest.raises(AllEntriesFailed):
        _transcode(ds, BAD)

    with no_entry_lost(ds):
        _transcode(ds, GOOD)
