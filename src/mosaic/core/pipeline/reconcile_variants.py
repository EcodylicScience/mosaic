"""The forward pass for op-addressed variants: tracks and labels.

A tracks variant is ``tracks/<op>.<version>-<digest>/`` and a label variant is
``labels/<kind>/<op>.<version>-<digest>/`` -- structurally the same thing: a
directory holding a sidecar ``params.json`` (the recipe) beside the tables it
names, with one index row per ``(group, sequence)`` all sharing the variant id.
Both are minted by :func:`op_run_id`, so both recompute the same way and share the
:class:`_VariantReconciler` base here; only enumeration, the per-op payload, and
which writer refreshes the sidecar differ.

The recompute keeps the recorded *version* and swaps in the freshly recomputed
*digest*, exactly as the feature pass does: a version bump is a new recipe, never a
re-address of old bytes. A digest that moves under an older scheme is the machinery
having changed -- a pure re-address. A digest that moves under the *current* scheme
is a recorded recipe not reproducing its own identifier, which is declined rather
than guessed at.

``resample-tracks``, ``assign-arenas`` and ``assign-identities`` hash the source
variant as ``upstream``. Their sidecars record it as ``source_tracks_run_id``. A
run that named no source records none, and the source is then the variant that the
``source_abs_path`` of every index row names, accepted only when it reproduces the
digest. Such a variant is never moved on that source. The id of a variant does not
follow a move of its source, since that move changes neither its tables nor its
record. The tracks pass visits each variant after the one it read, so that its reason
names the move.

A tracker or ``infer-*`` variant made before a run named its camera is decided by the
camera that it read (:func:`~mosaic.core.pipeline.reconcile_cameras.camera_readdress`)
once its record reproduces its id. It moves to the id of a run naming that camera, or
stays and is reported for tracking per camera. The working root of its run has the
variant's name, so the tracks pass records that root's move before it moves the
variant, and the ``tracking`` pass makes it.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING

from mosaic.core.index_backup import backup_index
from mosaic.core.entry import Entry
from mosaic.core.helpers import text_cell
from mosaic.core.pipeline.converted_table import drop_rows_lines
from mosaic.core.pipeline.dataset_indexes import label_kinds, reconcilable_index
from mosaic.core.pipeline.entry_cameras import indexed_cameras
from mosaic.core.pipeline.inventory.cameras import resolved_pairs
from mosaic.core.pipeline.labels_identity import (
    LABELS_IDENTITY_SCHEME,
    label_convert_variant_payload,
    write_labels_variant,
)
from mosaic.core.pipeline.labels_index import (
    labels_index,
    labels_index_path,
    read_labels_index,
)
from mosaic.core.pipeline.op_identity import op_run_id, parse_op_run_id
from mosaic.core.pipeline.reconcile_moves import (
    MovableIndex,
    MoveRecord,
    drop_rows_of_deleted_target,
    mark_tracks_moved,
    movable_run_index,
    relocate_by_record,
    resume_recorded_moves,
    retract_move,
    target_rows,
    write_move_record,
)
from mosaic.core.pipeline.reconcile import (
    PassBuilder,
    ReconcileFinding,
    ReconcileKey,
    ReconcilePass,
    ReconcileState,
    ReconcileStopped,
    Verdict,
    known_keys,
    register_identity_reconciler,
)
from mosaic.core.pipeline.run_commands import camera_run_clause
from mosaic.core.pipeline.reconcile_cameras import (
    CameraReaddress,
    camera_readdress,
    tracks_terms,
)
from mosaic.core.pipeline.promotion import correction_revision
from mosaic.core.pipeline.rows_file import IndexMutation
from mosaic.core.pipeline.tracking_roots import reads_media, tracking_root_default
from mosaic.core.pipeline.tracks_identity import (
    CHAINED_OPS,
    read_variant_sidecar,
    recorded_camera,
    recorded_source,
    variant_params_record,
    write_tracks_variant,
)
from mosaic.core.pipeline.tracks_index import (
    TRACKS_INDEX_PATH_COLUMNS,
    read_tracks_index,
    tracks_index,
    tracks_index_path,
)
from mosaic.core.pipeline.variant_sidecar import TRACKS_IDENTITY_SCHEME, VariantSidecar

if TYPE_CHECKING:
    import pandas as pd

    from mosaic.core.dataset import Dataset


def relocated_cell(ds: Dataset, cell: str, old_root: Path, new_root: Path) -> str:
    """Returns the stored path *cell* re-addressed from *old_root* to *new_root*.

    A cell inside *old_root* maps to the same relative subpath under *new_root*, so
    a table in a subdirectory such as ``appearance/`` keeps it. A cell that resolves
    elsewhere but names the old run-id directory as a segment, such as an absolute
    path written on another host, maps the tail after that segment. A blank cell
    stays blank, and any other cell is returned unchanged.
    """
    if not cell:
        return cell
    try:
        subpath = ds.resolve_path(cell).resolve().relative_to(old_root.resolve())
    except ValueError:
        # PureWindowsPath splits on both separators, whichever host wrote the cell.
        parts = PureWindowsPath(cell).parts
        last = _last_segment(parts, old_root.name)
        if last is None:
            return cell
        subpath = Path(*parts[last + 1 :])
    return ds.relative_to_root(new_root / subpath)


def _last_segment(parts: Sequence[str], name: str) -> int | None:
    """Return the position of the last of *parts* that equals *name*."""
    if name not in parts:
        return None
    return len(parts) - 1 - parts[::-1].index(name)


@dataclass(frozen=True)
class _VariantSite:
    """One variant on disk, and where its row and metadata live."""

    run_id: str
    variant_root: Path
    index_path: Path
    parent: Path  # the tracks root, or ``labels/<kind>`` -- where the variant sits
    kind: str = ""
    source_revision: int = 0
    """The newest revision of a promoted correction among the sources of the
    variant's index rows, for a tracks variant, and 0 when none is one."""
    rows: pd.DataFrame | None = None
    """The dataset's own index rows of a tracks variant."""


def _classify_variant(
    recorded_run_id: str,
    new_run_id: str,
    recorded_scheme: str,
    current_scheme: str,
) -> tuple[Verdict, str, str]:
    """Classify a variant by comparing recorded and recomputed digests.

    The digest is machinery-governed; the version is a visible bump. A moved digest
    is a re-address only when the scheme moved, because the recompute reads the
    recorded recipe and nothing that could explain the move otherwise. A digest
    that moved under the current scheme is declined.
    """
    old = parse_op_run_id(recorded_run_id)
    new = parse_op_run_id(new_run_id)
    if old is None or new is None:
        return (
            "unresolvable_pre_provenance",
            recorded_run_id,
            "identifier is not <op>.<version>-<digest>",
        )
    scheme_current = recorded_scheme == current_scheme
    if new.digest == old.digest:
        if scheme_current:
            return "ok", recorded_run_id, "identifier and scheme current"
        return (
            "scheme_stale",
            recorded_run_id,
            f"identifier unchanged; scheme {recorded_scheme or 'absent'!r} "
            f"-> {current_scheme!r}",
        )
    if scheme_current:
        return (
            "unresolvable_pre_provenance",
            new_run_id,
            "digest changed under the current scheme; recorded recipe does not "
            "reproduce its own identifier",
        )
    return (
        "identity_shift_relocatable",
        new_run_id,
        f"identity machinery moved ({recorded_run_id} -> {new_run_id}); "
        f"recipe confirmed unchanged",
    )


def _drop_source_rows_code(manifest_path: Path, run_id: str) -> str:
    """Return the Python that drops every ``source`` row of *run_id*.

    Unindented, so that it runs as printed. It ends the message that holds it.
    """
    dataset, scope, load, drop = drop_rows_lines(manifest_path, run_id, "entries")
    lines = (
        dataset,
        "from mosaic.core.pipeline.index_csv import index_records",
        "from mosaic.core.pipeline.tracks_index import is_source_row, read_tracks_index",
        scope,
        "",
        load,
        "entries = [",
        '    (row["group"], row["sequence"])',
        "    for row in index_records(read_tracks_index(ds))",
        f'    if row["run_id"] == {run_id!r} and is_source_row(row)',
        "]",
        drop,
    )
    return "\n".join(lines)


def _add_with_errors(
    builder: PassBuilder, applied: tuple[ReconcileFinding, tuple[str, ...]]
) -> None:
    """Add the finding of *applied*, then record what did not follow it.

    The finding comes first, so that stopping at an error lists the move.
    """
    finding, errors = applied
    builder.add(finding)
    for message in errors:
        builder.error(message)


class _VariantReconciler:
    """Shared forward pass for tracks and label variants."""

    key: ReconcileKey
    depends_on: tuple[ReconcileKey, ...] = ()
    current_scheme: str
    path_columns: tuple[str, ...] = ("abs_path",)
    """The index columns whose cells a re-address rewrites."""

    def __init__(self, ds: Dataset) -> None:
        self._ds = ds

    # -- per-kind hooks ----------------------------------------------------

    def _sites(self) -> Iterable[_VariantSite]:
        raise NotImplementedError

    def _terms(self, site: _VariantSite, sidecar: VariantSidecar) -> dict[str, object]:
        raise NotImplementedError

    def _index(self, index_path: Path) -> MovableIndex:
        raise NotImplementedError

    def _write_variant(
        self, site: _VariantSite, target_run_id: str, sidecar: VariantSidecar
    ) -> None:
        raise NotImplementedError

    def _relocated_sidecars(
        self, site: _VariantSite, target_run_id: str, sidecar: VariantSidecar
    ) -> tuple[IndexMutation, ...]:
        """The records of the variant's sidecar that its index write carries.

        A reconciler whose sidecar is a file of its own writes it here and gives no
        record. One whose index commits its sidecar gives the record, and the write
        that remaps the rows writes the file.
        """
        self._write_variant(site, target_run_id, sidecar)
        return ()

    # -- shared flow -------------------------------------------------------

    def reconcile(
        self,
        state: ReconcileState,
        *,
        apply: bool,
        stop_on_error: bool = False,
    ) -> ReconcilePass:
        builder = PassBuilder(stop_on_error=stop_on_error and apply)
        resume_recorded_moves(
            self._ds,
            self.key,
            state,
            builder,
            apply=apply,
            finish=self._finish_move,
        )
        for site in self._sites():
            if state.is_pending(self.key, site.run_id):
                continue
            try:
                self._process(site, state, builder, apply=apply)
            except ReconcileStopped:
                raise
            except Exception as exc:  # noqa: BLE001 - a bad variant must not abort the sweep
                if (self.key, site.run_id) in state.remap:
                    retract_move(state, self.key, site.run_id)
                builder.error(f"{self.key}/{site.run_id}: {exc}")
        return builder.build()

    def _process(
        self,
        site: _VariantSite,
        state: ReconcileState,
        builder: PassBuilder,
        *,
        apply: bool,
    ) -> None:
        sidecar = read_variant_sidecar(site.variant_root / "params.json")
        if sidecar is None:
            state.record_blocked(self.key, site.run_id)
            builder.add(
                self._finding(
                    site,
                    "unresolvable_pre_provenance",
                    site.run_id,
                    "variant sidecar params.json missing or unreadable",
                    apply=apply,
                    action="reported",
                )
            )
            return
        try:
            new_run_id = op_run_id(
                sidecar.op, sidecar.version, self._terms(site, sidecar)
            )
        except Exception as exc:  # noqa: BLE001 - a raising recompute is unresolvable, not fatal
            state.record_blocked(self.key, site.run_id)
            builder.add(
                self._finding(
                    site,
                    "unresolvable_pre_provenance",
                    site.run_id,
                    f"recompute failed: {exc}",
                    apply=apply,
                    action="reported",
                )
            )
            return

        if new_run_id == site.run_id and self._decide_camera(
            site, sidecar, state, builder, apply=apply
        ):
            return
        verdict, address, reason = self._classify(site, sidecar, new_run_id, state)
        taken = ""
        if verdict == "identity_shift_relocatable":
            if (site.parent / address).exists():
                taken = "target directory already exists"
            else:
                taken = self._rows_in_use(self._index(site.index_path), address)
        if taken:
            # Decided here, where the move is recorded, so that a variant that
            # cannot move is blocked like any other and no run reads an address
            # that has no directory. A dry run reports the same.
            reason = f"cannot re-address {site.run_id} -> {address}; {taken}"
            builder.error(f"{self.key}: {reason}")
            verdict = "identity_shift_recompute"
        if verdict == "identity_shift_relocatable":
            state.record_move(self.key, site.run_id, address)
        elif verdict in ("identity_shift_recompute", "unresolvable_pre_provenance"):
            state.record_blocked(self.key, site.run_id)

        finding = ReconcileFinding(
            key=self.key,
            verdict=verdict,
            old_address=site.run_id,
            new_address=address,
            index_path=site.index_path,
            run_root=str(site.variant_root),
            reason=reason,
        )
        if not apply:
            builder.add(finding)
            return
        _add_with_errors(builder, self._apply(site, sidecar, finding, state, builder))

    def _classify(
        self,
        site: _VariantSite,
        sidecar: VariantSidecar,
        new_run_id: str,
        state: ReconcileState,
    ) -> tuple[Verdict, str, str]:
        """Return the verdict, the address and the reason of a recomputed variant."""
        del state
        return _classify_variant(
            site.run_id, new_run_id, sidecar.identity_scheme, self.current_scheme
        )

    def _rows_in_use(self, index: MovableIndex, address: str) -> str:
        """Return why the rows of *index* keep *address* from being moved to, or ``""``."""
        rows = target_rows(self._ds, index, address)
        if not rows:
            return ""
        filed = [row for row in rows if not row.needs_no_file]
        unfiled = [row for row in rows if row.needs_no_file]
        if not unfiled:
            return (
                f"{index.path} has rows of {address} whose files exist, such as "
                f"{filed[0].path}; move those files away, or remove the variant that "
                "is not wanted"
            )
        kept = ""
        if filed:
            kept = (
                f" The id also has rows whose table exists ({len(filed)}, such as "
                f"{filed[0].path}). The call below leaves them, and they keep the id "
                "in use until those files are moved away, after which the move drops "
                "their rows."
            )
        return (
            f"{index.path} has rows of {address} that are converted when they are "
            f"read ({len(unfiled)}, such as {unfiled[0].entry}); such a row is a "
            "finished measurement. Deleting the directory of the variant or running "
            f"`mosaic reindex` does not remove it.{kept} To give up those "
            "measurements, run this in Python:\n\n"
            f"{_drop_source_rows_code(self._ds.manifest_path.absolute(), address)}"
        )

    def _decide_camera(
        self,
        site: _VariantSite,
        sidecar: VariantSidecar,
        state: ReconcileState,
        builder: PassBuilder,
        *,
        apply: bool,
    ) -> bool:
        """Decide a variant by the camera it read, and return whether that decided it.

        Called for a variant whose record reproduces its id. A kind that reads no
        camera decides none.
        """
        del site, sidecar, state, builder, apply
        return False

    def _finding(
        self,
        site: _VariantSite,
        verdict: Verdict,
        address: str,
        reason: str,
        *,
        apply: bool,
        action: str,
    ) -> ReconcileFinding:
        finding = ReconcileFinding(
            key=self.key,
            verdict=verdict,
            old_address=site.run_id,
            new_address=address,
            index_path=site.index_path,
            run_root=str(site.variant_root),
            reason=reason,
        )
        return (
            finding.with_action("reported")
            if apply and action == "reported"
            else finding
        )

    def _apply(
        self,
        site: _VariantSite,
        sidecar: VariantSidecar,
        finding: ReconcileFinding,
        state: ReconcileState,
        builder: PassBuilder,
    ) -> tuple[ReconcileFinding, tuple[str, ...]]:
        """Apply *finding*, and return what was done and what did not follow."""
        if finding.verdict == "scheme_stale":
            self._write_variant(site, site.run_id, sidecar)
            return finding.with_action("marker_refreshed"), ()
        if finding.verdict != "identity_shift_relocatable":
            return finding.with_action("reported"), ()
        return self._relocate(site, finding, state, builder)

    def _relocate(
        self,
        site: _VariantSite,
        finding: ReconcileFinding,
        state: ReconcileState,
        builder: PassBuilder,
        params_payload: dict[str, object] | None = None,
    ) -> tuple[ReconcileFinding, tuple[str, ...]]:
        state.refuse_reserved(self.key, site.kind, site.run_id, finding.new_address)
        builder.backed_up(backup_index(site.index_path))
        record = MoveRecord(
            key=self.key,
            old_address=site.run_id,
            new_address=finding.new_address,
            index_path=str(site.index_path),
            old_root=str(site.variant_root.resolve()),
            new_root=str(site.parent / finding.new_address),
            variant_kind=site.kind,
            params_payload=params_payload,
        )
        return relocate_by_record(
            self._ds,
            record,
            finding,
            self._finish_move,
            state,
            stop_on_error=builder.stop_on_error,
        )

    def _finish_move(self, record: MoveRecord) -> None:
        """The steps of a relocation, each safe to repeat from its record.

        Moves the variant directory unless it has moved, rewrites the sidecar it
        carries with the current scheme, and with the params of the record when it
        has them, and remaps the index rows, which a repeat finds already remapped
        and leaves. A camera move sets the rows' camera and run in that same write.
        The rows that a deleted variant left under the new id are dropped first,
        before the directory moves.
        """
        cells = _camera_cells(record)
        old_root = Path(record.old_root)
        new_root = Path(record.new_root)
        index = self._index(Path(record.index_path))
        drop_rows_of_deleted_target(self._ds, record, index)
        if old_root.exists() and not new_root.exists():
            _ = shutil.move(str(old_root), str(new_root))
        sidecar = read_variant_sidecar(new_root / "params.json")
        if sidecar is None:
            raise ValueError(f"the sidecar of {new_root} is missing or unreadable")
        if record.params_payload is not None:
            sidecar = sidecar.model_copy(update={"params": record.params_payload})
        producer = sidecar.op
        moved = _VariantSite(
            record.old_address,
            new_root,
            Path(record.index_path),
            new_root.parent,
            record.variant_kind,
        )
        sidecars = self._relocated_sidecars(moved, record.new_address, sidecar)

        def _rewrite(stored: str) -> str:
            return self._moved_cell(record, producer, stored)

        _ = index.remap_run_id(
            record.old_address,
            record.new_address,
            path_rewrite=_rewrite,
            path_columns=self.path_columns,
            sidecars=sidecars,
            cells=cells,
            resolver=self._ds.resolve_path,
        )

    def _moved_cell(self, record: MoveRecord, producer: str, cell: str) -> str:
        """Return the stored path *cell* after the move of a variant of *producer*."""
        del producer
        return relocated_cell(
            self._ds, cell, Path(record.old_root), Path(record.new_root)
        )


def _camera_cells(record: MoveRecord) -> dict[str, str]:
    """Return the cells that a camera move sets on the variant's rows, else none.

    They come from the record, so that a resumed move sets them too: the rows still
    name the old id, and no later pass fills a blank cell of a moved row.
    """
    if record.params_payload is None:
        return {}
    camera = record.params_payload.get("camera")
    if not isinstance(camera, str) or not camera:
        raise ValueError("the record of the move names no camera")
    return {"camera": camera, "producer_run_id": record.new_address}


def _sources_first(sources: Mapping[str, str | None]) -> list[str]:
    """Return the run ids of *sources*, each after the variant it was made from.

    Args:
        sources: Each variant and the variant it read, or ``None``. A source that
            is no key of *sources* orders nothing, and a cycle is cut.
    """
    ordered: dict[str, None] = {}
    for run_id in sorted(sources):
        chain: dict[str, None] = {}
        current: str | None = run_id
        while (
            current is not None
            and current in sources
            and current not in ordered
            and current not in chain
        ):
            chain[current] = None
            current = sources[current]
        ordered.update(dict.fromkeys(reversed(chain)))
    return list(ordered)


def _source_of_rows(rows: pd.DataFrame) -> str | None:
    """Return the tracks variant that the source cell of every one of *rows* names.

    A chained table records the table it read, ``tracks/<variant>/<key>.parquet``.
    An unlabeled one lies outside every variant directory, which is ``""``. The
    cell can be an absolute path written on another host. ``None`` when a cell is
    blank or the rows name different variants.
    """
    named: set[str] = set()
    for cell in rows["source_abs_path"]:
        source = text_cell(cell)
        if not source:
            return None
        # PureWindowsPath splits on both separators, whichever host wrote the cell.
        parent = PureWindowsPath(source).parent.name
        named.add(parent if parse_op_run_id(parent) else "")
    return named.pop() if len(named) == 1 else None


def _source_read(variant_root: Path, rows: pd.DataFrame) -> str | None:
    """Return the variant that the chained variant at *variant_root* read.

    The recorded one, or else the one its *rows* name. ``None`` for a variant of
    another op, and where neither names one or the record cannot be read. The pass
    reports a directory that cannot be entered when it comes to that variant.
    """
    try:
        sidecar = read_variant_sidecar(variant_root / "params.json")
    except OSError:
        return None
    if sidecar is None or sidecar.op not in CHAINED_OPS:
        return None
    source = recorded_source(sidecar)
    return _source_of_rows(rows) if source is None else source


def _labels_terms(sidecar: VariantSidecar) -> dict[str, object]:
    """The hashed payload behind a label variant, rebuilt from its sidecar.

    A label converter records the inner params and the kind separately and wraps
    them at mint time, so both are re-wrapped here. No derived-label producer
    exists yet; when one does, its sidecar shape decides this branch.
    """
    return label_convert_variant_payload(sidecar.kind, sidecar.params)


@dataclass(frozen=True, slots=True)
class _IndexedCameras:
    """What one pass reads of the dataset's cameras.

    Attributes:
        cameras: The cameras of each entry.
        resolved: Each ``(variant, group, sequence)`` whose blank camera is resolved.
    """

    cameras: Mapping[Entry, tuple[str, ...]]
    resolved: frozenset[tuple[str, str, str]]


class TracksReconciler(_VariantReconciler):
    """Recompute and re-address tracks variants. Registered under ``"tracks"``."""

    key: ReconcileKey = "tracks"
    current_scheme = TRACKS_IDENTITY_SCHEME
    path_columns = ("abs_path", *TRACKS_INDEX_PATH_COLUMNS)

    def __init__(self, ds: Dataset) -> None:
        super().__init__(ds)
        self._indexed: _IndexedCameras | None = None

    def reconcile(
        self,
        state: ReconcileState,
        *,
        apply: bool,
        stop_on_error: bool = False,
    ) -> ReconcilePass:
        self._indexed = None
        return super().reconcile(state, apply=apply, stop_on_error=stop_on_error)

    def _sites(self) -> Iterable[_VariantSite]:
        if not self._ds.has_root("tracks"):
            return
        root = self._ds.get_root("tracks")
        if not root.exists():
            return
        index_path = tracks_index_path(self._ds)
        frame = read_tracks_index(self._ds)
        rows_of = {
            run_id: frame.loc[frame["run_id"] == run_id]
            for run_id in {str(value) for value in frame["run_id"] if str(value)}
        }
        sources = {
            run_id: _source_read(root / run_id, rows)
            for run_id, rows in rows_of.items()
        }
        # A source first, so that its move is decided before what reads it.
        for run_id in _sources_first(sources):
            rows = rows_of[run_id]
            revision = max(
                (
                    correction_revision(str(source))
                    for source in rows["source_abs_path"]
                ),
                default=0,
            )
            yield _VariantSite(
                run_id,
                root / run_id,
                index_path,
                root,
                source_revision=revision,
                rows=rows,
            )

    def _terms(self, site: _VariantSite, sidecar: VariantSidecar) -> dict[str, object]:
        """The payload of *sidecar*, with the revision its sources name if it has none.

        A corrected variant whose ``params.json`` records no revision has no
        ``correction`` key, and its index rows name the promoted file it converted.
        The file is not written.
        """
        if sidecar.op in CHAINED_OPS:
            assert site.rows is not None
            return tracks_terms(sidecar, unrecorded_source=_source_of_rows(site.rows))
        if sidecar.correction or not site.source_revision:
            return tracks_terms(sidecar)
        return tracks_terms(
            sidecar.model_copy(update={"correction": site.source_revision})
        )

    def _classify(
        self,
        site: _VariantSite,
        sidecar: VariantSidecar,
        new_run_id: str,
        state: ReconcileState,
    ) -> tuple[Verdict, str, str]:
        """Classify a variant, and a chained one by its source as well.

        A chained variant whose record names no source is current only when the
        source its rows name reproduces its digest, and it is never moved. A move
        of its source in this pass does not change its id, and its reason names
        that move.
        """
        verdict, address, reason = super()._classify(site, sidecar, new_run_id, state)
        if sidecar.op not in CHAINED_OPS:
            return verdict, address, reason
        assert site.rows is not None
        source = recorded_source(sidecar)
        if source is None:
            source = _source_of_rows(site.rows)
            if source is None or verdict not in ("ok", "scheme_stale"):
                found = (
                    "the index rows name no single one"
                    if source is None
                    else "the source that the index rows name does not reproduce "
                    "its identifier"
                )
                unsettled = f"the record names no source variant, and {found}"
                return "unresolvable_pre_provenance", site.run_id, unsettled
        moved = state.remap.get((self.key, source))
        if moved is not None and verdict in (
            "ok",
            "scheme_stale",
            "identity_shift_relocatable",
        ):
            reason = (
                f"{reason}; its source {source} moved to {moved} in this pass, and "
                f"a new run of {sidecar.op} from {moved} makes a new variant"
            )
        return verdict, address, reason

    # -- the camera of a variant that names none ---------------------------

    def _cameras(self) -> _IndexedCameras:
        """Return the cameras of the dataset, read once in a pass."""
        if self._indexed is None:
            self._indexed = _IndexedCameras(
                indexed_cameras(self._ds), resolved_pairs(self._ds)
            )
        return self._indexed

    def _decide_camera(
        self,
        site: _VariantSite,
        sidecar: VariantSidecar,
        state: ReconcileState,
        builder: PassBuilder,
        *,
        apply: bool,
    ) -> bool:
        if site.rows is None or recorded_camera(sidecar) or not reads_media(sidecar.op):
            return False
        indexed = self._cameras()
        entries = zip(site.rows["group"], site.rows["sequence"], strict=True)
        if not any(
            len(indexed.cameras.get((str(group), str(sequence)), ())) > 1
            for group, sequence in entries
        ):
            return False
        old = site.run_id
        if state.is_blocked(self.key, old):
            # A recorded move of the variant could not be resumed, which the pass
            # has reported.
            return True
        if "tracking" not in known_keys():
            builder.error(
                f"{self.key}/{old}: the variant covers entries of several cameras and "
                "names none, and the pass that moves its working root is not "
                "registered; call mosaic.tracking.register_ops() before reconcile"
            )
            return True
        found = camera_readdress(
            self._ds,
            sidecar,
            site.rows,
            cameras=indexed.cameras,
            resolved=indexed.resolved,
        )
        if found is None:
            return False
        reason, taken = found.reason, ""
        resolved = found.verdict == "resolved"
        if found.verdict == "move":
            superseded, taken = self._target(site, sidecar, found)
            if taken:
                reason = f"cannot re-address {old} -> {found.new_run_id}; {taken}"
                builder.error(f"{self.key}: {reason}")
                state.record_blocked(self.key, old)
            elif not superseded:
                self._move_to_camera(site, sidecar, found, state, builder, apply=apply)
                return True
            else:
                # Runs of a later version can resolve the rows of an empty target.
                made = self._has_tracks(found.new_run_id)
                resolved = made and all(
                    (old, *item.entry) in indexed.resolved for item in found.entries
                )
                if made:
                    reason = (
                        f"superseded by {found.new_run_id}, made by the same recipe "
                        f"from camera {found.camera!r}; "
                    ) + (
                        "every multi-camera entry is tracked per camera"
                        if resolved
                        else "track the multi-camera entries again per camera "
                        f"({camera_run_clause(sidecar.op)})"
                    )
                else:
                    empty = self._existing(site, sidecar, found)
                    reason = (
                        f"{found.new_run_id}, the variant of the same recipe from "
                        f"camera {found.camera!r}, has no tracks; run "
                        f"{camera_run_clause(sidecar.op, found.camera)}, or remove "
                        f"{' and '.join(empty)} and reconcile again, which moves "
                        "this variant there"
                    )
        if resolved and sidecar.identity_scheme != self.current_scheme:
            # The variant is current at its id, and only its marker is not.
            return False
        # A variant to track again keeps its address and is not blocked, so the
        # runs that read it stay current.
        builder.add(
            self._finding(
                site,
                "ok" if resolved else "identity_shift_recompute",
                found.new_run_id if taken else old,
                reason,
                apply=apply,
                action="reported",
            )
        )
        return True

    def _target(
        self, site: _VariantSite, sidecar: VariantSidecar, found: CameraReaddress
    ) -> tuple[bool, str]:
        """Return what holds the ids that a variant and its run would move to.

        Returns:
            Whether a run of the same recipe has made the target variant, and what
            stands in the way, ``""`` for nothing.
        """
        root = site.parent / found.new_run_id
        made = read_variant_sidecar(root / "params.json")
        if made is not None:
            recipe = (sidecar.op, sidecar.version, found.new_params)
            if (made.op, made.version, made.params) == recipe:
                return True, ""
            return False, f"{root} records another recipe"
        taken = self._existing(site, sidecar, found)
        if not taken:
            return False, self._rows_in_use(
                self._index(site.index_path), found.new_run_id
            ) or self._run_rows_in_use(sidecar.op, found.new_run_id)
        return False, (
            f"no readable {root / 'params.json'} describes {' and '.join(taken)}, "
            "as after a run that stopped; run "
            f"{camera_run_clause(sidecar.op, found.camera)}, which writes the variant"
        )

    def _run_rows_in_use(self, producer: str, run_id: str) -> str:
        """Return :meth:`_rows_in_use` of the run index of *producer*, if it keeps one."""
        index = movable_run_index(
            producer, self._working_root(producer, run_id).parent / "index.csv"
        )
        return "" if index is None else self._rows_in_use(index, run_id)

    def _existing(
        self, site: _VariantSite, sidecar: VariantSidecar, found: CameraReaddress
    ) -> list[str]:
        """Return the directories that exist at the id a variant would move to."""
        root = site.parent / found.new_run_id
        work = self._working_root(sidecar.op, found.new_run_id)
        return [str(path) for path in (root, work) if path.exists()]

    def _has_tracks(self, run_id: str) -> bool:
        """Return whether the dataset's own index has a row of the variant *run_id*."""
        return run_id in set(read_tracks_index(self._ds)["run_id"])

    def _move_to_camera(
        self,
        site: _VariantSite,
        sidecar: VariantSidecar,
        found: CameraReaddress,
        state: ReconcileState,
        builder: PassBuilder,
        *,
        apply: bool,
    ) -> None:
        """Move a variant to its camera's id, and record the move of its working root.

        The working root's record is written first. A stop after it leaves either a
        record of a move not made, which the ``tracking`` pass discards, or one that
        the pass finishes.
        """
        old, new = site.run_id, found.new_run_id
        state.record_move(self.key, old, new)
        state.record_move("tracking", old, new)
        finding = self._finding(
            site,
            "identity_shift_relocatable",
            new,
            found.reason,
            apply=apply,
            action="none",
        )
        if not apply:
            builder.add(finding)
            return
        # Before the record of the working root, which a refused move must not
        # overwrite.
        state.refuse_reserved(self.key, site.kind, old, new)
        old_work = self._working_root(sidecar.op, old)
        # An inference op keeps no run index, and none is registered for it.
        index_path = (
            ""
            if reconcilable_index(sidecar.op) is None
            else str(old_work.parent / "index.csv")
        )
        write_move_record(
            self._ds,
            MoveRecord(
                key="tracking",
                old_address=old,
                new_address=new,
                index_path=index_path,
                old_root=str(old_work),
                new_root=str(self._working_root(sidecar.op, new)),
                variant_kind=sidecar.op,
                params_payload=found.new_params,
            ),
        )
        _add_with_errors(
            builder,
            self._relocate(site, finding, state, builder, found.new_params),
        )

    def _working_root(self, producer: str, run_id: str) -> Path:
        """Return the working root of the run *run_id* of *producer*."""
        ds = self._ds
        root = (
            ds.get_root(producer)
            if ds.has_root(producer)
            else ds.base_dir / tracking_root_default(producer)
        )
        return root / run_id

    def _finish_move(self, record: MoveRecord) -> None:
        super()._finish_move(record)
        mark_tracks_moved(self._ds, record.old_address, record.new_address)

    def _moved_cell(self, record: MoveRecord, producer: str, cell: str) -> str:
        """Return *cell* in the new working root, or else in the new variant root.

        The two roots of a camera move share the old id as their name, so a cell
        follows the working root only when it lies there: it resolves inside it, or,
        written on another host, names it under the producer's directory.
        """
        if cell and record.params_payload is not None:
            old_work = self._working_root(producer, record.old_address)
            parts = PureWindowsPath(cell).parts
            last = _last_segment(parts, old_work.name)
            named = (
                last is not None
                and last > 0
                and parts[last - 1] == old_work.parent.name
            )
            resolved = self._ds.resolve_path(cell).resolve()
            if named or resolved.is_relative_to(old_work.resolve()):
                return relocated_cell(
                    self._ds,
                    cell,
                    old_work,
                    self._working_root(producer, record.new_address),
                )
        return super()._moved_cell(record, producer, cell)

    def _index(self, index_path: Path) -> MovableIndex:
        return tracks_index(index_path)

    def _write_variant(
        self, site: _VariantSite, target_run_id: str, sidecar: VariantSidecar
    ) -> None:
        _ = write_tracks_variant(
            site.parent,
            target_run_id,
            sidecar.op,
            sidecar.version,
            sidecar.params,
            sidecar.observed,
        )

    def _relocated_sidecars(
        self, site: _VariantSite, target_run_id: str, sidecar: VariantSidecar
    ) -> tuple[IndexMutation, ...]:
        return (
            variant_params_record(
                site.parent,
                target_run_id,
                sidecar.op,
                sidecar.version,
                sidecar.params,
                sidecar.observed,
            ),
        )


class LabelsReconciler(_VariantReconciler):
    """Recompute and re-address label variants. Registered under ``"labels"``."""

    key: ReconcileKey = "labels"
    current_scheme = LABELS_IDENTITY_SCHEME

    def _sites(self) -> Iterable[_VariantSite]:
        # ``label_kinds`` already requires the ``index.csv``, which is what makes
        # a kind a kind, so the existence check this used to repeat is gone. An
        # unset or absent root yields no kinds, so ``get_root`` below is reached
        # only once one has resolved.
        kinds = label_kinds(self._ds)
        if not kinds:
            return
        labels_root = self._ds.get_root("labels")
        for kind in kinds:
            kind_dir = labels_root / kind
            index_path = labels_index_path(self._ds, kind)
            # read_labels_index projects onto the current schema, so a legacy flat
            # index with no run_id column reads as rows with an empty run_id (which
            # are not variants) rather than raising -- the generic IndexCSV.read
            # does not adopt, so it must not be used here.
            frame = read_labels_index(self._ds, kind)
            if "run_id" not in frame.columns:
                continue
            for run_id in sorted({str(v) for v in frame["run_id"] if str(v)}):
                yield _VariantSite(
                    run_id, kind_dir / run_id, index_path, kind_dir, kind
                )

    def _terms(self, site: _VariantSite, sidecar: VariantSidecar) -> dict[str, object]:
        del site
        return _labels_terms(sidecar)

    def _index(self, index_path: Path) -> MovableIndex:
        return labels_index(index_path)

    def _write_variant(
        self, site: _VariantSite, target_run_id: str, sidecar: VariantSidecar
    ) -> None:
        _ = write_labels_variant(
            site.parent,
            target_run_id,
            sidecar.op,
            sidecar.version,
            sidecar.kind or site.kind,
            sidecar.params,
            sidecar.observed,
        )


register_identity_reconciler("tracks", TracksReconciler)
register_identity_reconciler("labels", LabelsReconciler)
