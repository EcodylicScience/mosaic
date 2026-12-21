"""A test reads no mount table of its host unless it patches one."""

from __future__ import annotations

from pathlib import Path

from mosaic.core.pipeline.index_lock import mount_of


def test_a_test_reads_no_mount_unless_it_patches_one(tmp_path: Path) -> None:
    assert mount_of(tmp_path) is None
