"""Chained tracks variants whose record names no source variant.

A run of ``resample-tracks`` or ``assign-arenas`` with ``source_tracks_run_id``
unset records ``None`` as its source and takes its ids from that. A dataset that
holds such a variant is still read and reconciled, so the tests of it need one.
"""

from __future__ import annotations

import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal, get_args

import pandas as pd

from mosaic.core.arenas import ArenaLayout
from mosaic.core.dataset import Dataset
from mosaic.core.helpers import make_entry_key
from mosaic.core.pipeline.op_identity import op_run_id
from mosaic.core.pipeline.ops import OPS, run_op
from mosaic.core.pipeline.tracks_identity import (
    chained_variant_payload,
    convert_variant_payload,
    tracks_run_id,
    write_tracks_variant,
)
from mosaic.core.pipeline.tracks_index import read_tracks_index, tracks_index_path
from mosaic.tracking import register_ops

from tests.helpers.datasets import make_dataset
from tests.helpers.tracks import add_tracks_table, track_table

ChainedKind = Literal["resample-tracks", "assign-arenas"]
"""The chained ops whose record this module writes."""

CHAINED_KINDS: Final[tuple[ChainedKind, ...]] = get_args(ChainedKind)

TESTFMT_OP: Final = "convert-testfmt"
TESTFMT_VERSION: Final = "0.1"
TESTFMT_PARAMS: Final[Mapping[str, object]] = {"threshold": 1}
"""The recipe of a labeled tracks variant that no real converter writes."""


def chain_dataset(base: Path, *, labeled: bool) -> tuple[Dataset, str]:
    """A dataset with one pixel-space source, and arenas for its two sequences.

    Returns the dataset and the source variant, ``""`` for unlabeled tables.
    """
    ds = make_dataset(base, name="chain")
    source = (
        tracks_run_id(
            TESTFMT_OP, TESTFMT_VERSION, convert_variant_payload(TESTFMT_PARAMS)
        )
        if labeled
        else ""
    )
    for sequence in ("seq_a", "seq_b"):
        table = track_table("", sequence, n_ids=2)
        add_tracks_table(ds, source, table, std_format="mosaic_v1")
    if labeled:
        _ = write_tracks_variant(
            ds.get_root("tracks"), source, TESTFMT_OP, TESTFMT_VERSION, TESTFMT_PARAMS
        )
    layout = ArenaLayout.grid(xs=(0, 50), ys=(0, 50), capacity=None)
    for sequence in ("seq_a", "seq_b"):
        _ = ds.set_arena_layout(layout, group="", sequence=sequence)
    return ds, source


def chained_test_params(kind: ChainedKind) -> dict[str, object]:
    """The params that a test runs *kind* with, without the source."""
    return {"target_fps": 15.0} if kind == "resample-tracks" else {}


def unsourced_variant_id(
    kind: ChainedKind, source: str, params: Mapping[str, object]
) -> str:
    """The variant that a run of *kind* over *source* with an unset source named.

    Args:
        kind: The chained op.
        source: The variant the op read, ``""`` for unlabeled tables.
        params: The op's params, without ``source_tracks_run_id``.
    """
    register_ops()
    return tracks_run_id(
        kind,
        OPS[kind].version,
        chained_variant_payload(_unsourced_identity(kind, source, params)),
        upstream=source,
    )


def _unsourced_identity(
    kind: ChainedKind, source: str, params: Mapping[str, object]
) -> dict[str, object]:
    """The identity params of a run of *kind* that named no source."""
    named = OPS[kind].Params.model_validate({**params, "source_tracks_run_id": source})
    return {**named.identity_dump(), "source_tracks_run_id": None}


def write_unsourced_variant(
    ds: Dataset, kind: ChainedKind, source: str, params: Mapping[str, object]
) -> str:
    """Leave *ds* as a run of *kind* with an unset source leaves it.

    The op runs with *source* named, and the tables, the rows and
    ``params.json`` it wrote are then given the ids of a run that named none.

    Args:
        ds: The dataset, which holds *source* and no variant of this recipe.
        kind: The chained op.
        source: The variant the op reads, ``""`` for unlabeled tables.
        params: The op's params, without ``source_tracks_run_id``.

    Returns:
        The variant that the record names.
    """
    register_ops()
    op = OPS[kind]
    named_run_id = run_op(
        ds, kind, {**params, "source_tracks_run_id": source}, track=False
    )
    unsourced = _unsourced_identity(kind, source, params)
    named_params = {**unsourced, "source_tracks_run_id": source}
    named = tracks_run_id(
        kind, op.version, chained_variant_payload(named_params), upstream=source
    )
    variant = unsourced_variant_id(kind, source, params)

    index = read_tracks_index(ds)
    written = index[index["run_id"] == named]
    run_payload: dict[str, object] = {"params": unsourced, "upstream": source}
    if kind == "assign-arenas":
        run_payload["layouts"] = _layout_digests(ds, written)
    run_id = op_run_id(kind, op.version, run_payload)

    tracks_root = ds.get_root("tracks")
    _ = shutil.move(tracks_root / named, tracks_root / variant)
    (tracks_root / variant / "params.json").unlink()
    _ = write_tracks_variant(tracks_root, variant, kind, op.version, unsourced)
    _rename_rows(tracks_index_path(ds), {named: variant, named_run_id: run_id})
    return variant


def _layout_digests(ds: Dataset, rows: pd.DataFrame) -> dict[str, str]:
    """The layout digest of each entry of *rows*, as an arena run id holds them."""
    digests: dict[str, str] = {}
    for group, sequence in zip(rows["group"], rows["sequence"], strict=True):
        declared = ds.arena_layout(str(group), str(sequence))
        assert declared is not None
        digests[make_entry_key(str(group), str(sequence))] = (
            declared.layout.assignment_digest()
        )
    return dict(sorted(digests.items()))


def _rename_rows(path: Path, renamed: Mapping[str, str]) -> None:
    """Give the rows of the tracks index at *path* the ids of *renamed*."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    for old, new in renamed.items():
        for column in ("run_id", "producer_run_id"):
            frame.loc[frame[column] == old, column] = new
        frame["abs_path"] = frame["abs_path"].str.replace(
            f"/{old}/", f"/{new}/", regex=False
        )
    frame.to_csv(path, index=False)
