"""Tracker working directories, as the sweeper finds them."""

from __future__ import annotations

import datetime
from pathlib import Path

from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.markers import (
    PhaseMarker,
    new_inflight,
    write_inflight,
    write_phase_marker,
)
from mosaic.core.track_library.lmt_rebuild import REBUILD_KIND

SWEEP_NOW = datetime.datetime(2026, 7, 29, 12, 0, tzinfo=datetime.timezone.utc)
"""The time that the age of a marker is counted back from."""


def tracking_entry(
    ds: Dataset,
    *,
    root_key: str = "trex",
    run_id: str = "trex.1.0-aaaa",
    sequence: str = "seq_a",
    group: str = "",
    finished_days_ago: float | None = None,
    rowed: bool = True,
    claim_expires_in: float | None = None,
) -> Path:
    """A tracker working directory in a chosen state.

    Built through the real marker writers rather than by hand: a fixture that
    writes its own JSON would keep passing after the marker schema moved.
    """
    seq_dir = ds.get_root(root_key) / run_id / make_entry_key(group, sequence)
    seq_dir.mkdir(parents=True, exist_ok=True)
    (seq_dir / "out.pv").write_bytes(b"x" * 16)

    if finished_days_ago is not None:
        stamp = (SWEEP_NOW - datetime.timedelta(days=finished_days_ago)).isoformat()
        from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS

        for phase in TRACKING_ROOTS[root_key].phases:
            write_phase_marker(
                seq_dir,
                PhaseMarker(phase=phase, run_id=run_id, completed_at=stamp),
            )
    if claim_expires_in is not None:
        claim = new_inflight(
            execution_id="other-exec",
            host="other-host",
            pid=1,
            phase=None,
            idle_seconds=claim_expires_in,
        )
        write_inflight(seq_dir, claim)
    if rowed:
        tracker_row(ds, root_key, run_id, sequence, seq_dir, group=group)
    return seq_dir


def tracker_row(
    ds: Dataset,
    root_key: str,
    run_id: str,
    sequence: str,
    path: Path,
    *,
    group: str = "",
) -> None:
    from mosaic.tracking.trex.dataset_runs import (
        TRexIndexRow,
        trex_index,
        trex_index_path,
    )

    from mosaic.tracking.trex.conversion_cache import (
        CONVERT_KIND,
        ConversionIndexRow,
        conversion_index,
        conversion_index_path,
    )

    if root_key == CONVERT_KIND:
        cache = conversion_index(conversion_index_path(ds))
        cache.ensure()
        cache.append(
            [
                ConversionIndexRow(
                    run_id=run_id,
                    group=group,
                    sequence=sequence,
                    abs_path=Path(ds.relative_to_root(path)),
                    video_abs_path="",
                    params_hash="",
                )
            ]
        )
        return

    if root_key == REBUILD_KIND:
        from mosaic.tracking.ops.rebuild_lmt_events import (
            LmtRebuildIndexRow,
            rebuild_index,
        )

        copies = rebuild_index(ds.get_root(REBUILD_KIND) / "index.csv")
        copies.ensure()
        copies.append(
            [
                LmtRebuildIndexRow(
                    run_id=run_id,
                    abs_path=Path(ds.relative_to_root(path)),
                    group=group,
                    sequence=sequence,
                    source_md5="",
                )
            ]
        )
        return

    assert root_key == "trex", "only the trex row shape is built here"
    idx = trex_index(trex_index_path(ds))
    idx.ensure()
    idx.append(
        [
            TRexIndexRow(
                run_id=run_id,
                group=group,
                sequence=sequence,
                abs_path=Path(ds.relative_to_root(path)),
                video_abs_path="",
                params_hash="",
            )
        ]
    )
