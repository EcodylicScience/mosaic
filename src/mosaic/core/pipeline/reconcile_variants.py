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

``resample-tracks``, ``assign-arenas`` and ``assign-identities`` pass the
``upstream`` term, the source variant, and their sidecars do not record it. The
recompute here omits the term. The digest of such a variant then moves under the
current scheme, and the variant is reported and not moved. These reconcilers
declare no upstream.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Protocol

from mosaic.core.index_backup import backup_index
from mosaic.core.pipeline.dataset_indexes import label_kinds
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
    MoveRecord,
    relocate_by_record,
    resume_recorded_moves,
)
from mosaic.core.pipeline.reconcile import (
    PassBuilder,
    ReconcileFinding,
    ReconcileKey,
    ReconcilePass,
    ReconcileState,
    ReconcileStopped,
    Verdict,
    register_identity_reconciler,
)
from mosaic.core.pipeline.promotion import correction_revision
from mosaic.core.pipeline.rows_file import IndexMutation
from mosaic.core.pipeline.tracks_identity import (
    convert_variant_payload,
    converted_format,
    read_variant_sidecar,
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
    from mosaic.core.dataset import Dataset


class _Remappable(Protocol):
    """The one index method a re-address needs, shared by the two typed indexes."""

    def remap_run_id(
        self,
        old_run_id: str,
        new_run_id: str,
        *,
        path_rewrite: Callable[[str], str] | None = None,
        path_columns: Sequence[str] = ("abs_path",),
        sidecars: Sequence[IndexMutation] = (),
        dry_run: bool = False,
    ) -> int: ...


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
        if old_root.name not in parts:
            return cell
        last = len(parts) - 1 - parts[::-1].index(old_root.name)
        subpath = Path(*parts[last + 1 :])
    return ds.relative_to_root(new_root / subpath)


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


def _classify_variant(
    recorded_run_id: str,
    new_run_id: str,
    recorded_scheme: str,
    current_scheme: str,
) -> tuple[Verdict, str, str]:
    """Classify a variant by comparing recorded and recomputed digests.

    The digest is machinery-governed; the version is a visible bump. A moved digest
    is a re-address only when the scheme moved, because the recompute reads no
    ``upstream`` term that could explain it otherwise. A digest that moved under
    the current scheme is declined.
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

    def _index(self, index_path: Path) -> _Remappable:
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

        verdict, address, reason = _classify_variant(
            site.run_id, new_run_id, sidecar.identity_scheme, self.current_scheme
        )
        if verdict == "identity_shift_relocatable" and (site.parent / address).exists():
            # Decided here, where the move is recorded, so that a variant that
            # cannot move is blocked like any other and no run reads an address
            # that has no directory. A dry run reports the same.
            reason = (
                f"cannot re-address {site.run_id} -> {address}; "
                "target directory already exists"
            )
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
        builder.add(self._apply(site, sidecar, finding, builder))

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
        builder: PassBuilder,
    ) -> ReconcileFinding:
        if finding.verdict == "scheme_stale":
            self._write_variant(site, site.run_id, sidecar)
            return finding.with_action("marker_refreshed")
        if finding.verdict != "identity_shift_relocatable":
            return finding.with_action("reported")
        return self._relocate(site, finding, builder)

    def _relocate(
        self,
        site: _VariantSite,
        finding: ReconcileFinding,
        builder: PassBuilder,
    ) -> ReconcileFinding:
        builder.backed_up(backup_index(site.index_path))
        record = MoveRecord(
            key=self.key,
            old_address=site.run_id,
            new_address=finding.new_address,
            index_path=str(site.index_path),
            old_root=str(site.variant_root.resolve()),
            new_root=str(site.parent / finding.new_address),
            variant_kind=site.kind,
        )
        return relocate_by_record(self._ds, record, finding, self._finish_move)

    def _finish_move(self, record: MoveRecord) -> None:
        """The steps of a relocation, each safe to repeat from its record.

        Moves the variant directory unless it has moved, rewrites the sidecar it
        carries with the current scheme, and remaps the index rows, which a repeat
        finds already remapped and leaves.
        """
        ds = self._ds
        old_root = Path(record.old_root)
        new_root = Path(record.new_root)
        if old_root.exists() and not new_root.exists():
            _ = shutil.move(str(old_root), str(new_root))
        sidecar = read_variant_sidecar(new_root / "params.json")
        if sidecar is None:
            raise ValueError(f"the sidecar of {new_root} is missing or unreadable")
        moved = _VariantSite(
            record.old_address,
            new_root,
            Path(record.index_path),
            new_root.parent,
            record.variant_kind,
        )
        sidecars = self._relocated_sidecars(moved, record.new_address, sidecar)

        def _rewrite(stored: str) -> str:
            return relocated_cell(ds, stored, old_root, new_root)

        _ = self._index(Path(record.index_path)).remap_run_id(
            record.old_address,
            record.new_address,
            path_rewrite=_rewrite,
            path_columns=self.path_columns,
            sidecars=sidecars,
        )


def _tracks_terms(sidecar: VariantSidecar) -> dict[str, object]:
    """The hashed payload behind a tracks variant, rebuilt from its sidecar.

    A converter records the inner params and wraps them at mint time, so it is
    re-wrapped here; every other producer (trex/sleap/litpose, inference) records
    the payload already assembled, so the sidecar params are it. See the mint sites
    in ``tracks_identity``'s callers.
    """
    if converted_format(sidecar.op) is not None:
        return convert_variant_payload(sidecar.params, sidecar.correction)
    return dict(sidecar.params)


def _labels_terms(sidecar: VariantSidecar) -> dict[str, object]:
    """The hashed payload behind a label variant, rebuilt from its sidecar.

    A label converter records the inner params and the kind separately and wraps
    them at mint time, so both are re-wrapped here. No derived-label producer
    exists yet; when one does, its sidecar shape decides this branch.
    """
    return label_convert_variant_payload(sidecar.kind, sidecar.params)


class TracksReconciler(_VariantReconciler):
    """Recompute and re-address tracks variants. Registered under ``"tracks"``."""

    key: ReconcileKey = "tracks"
    current_scheme = TRACKS_IDENTITY_SCHEME
    path_columns = ("abs_path", *TRACKS_INDEX_PATH_COLUMNS)

    def _sites(self) -> Iterable[_VariantSite]:
        if not self._ds.has_root("tracks"):
            return
        root = self._ds.get_root("tracks")
        if not root.exists():
            return
        index_path = tracks_index_path(self._ds)
        frame = read_tracks_index(self._ds)
        for run_id in sorted({str(value) for value in frame["run_id"] if str(value)}):
            sources = frame.loc[frame["run_id"] == run_id, "source_abs_path"]
            revision = max(
                (correction_revision(str(source)) for source in sources), default=0
            )
            yield _VariantSite(
                run_id, root / run_id, index_path, root, source_revision=revision
            )

    def _terms(self, site: _VariantSite, sidecar: VariantSidecar) -> dict[str, object]:
        """The payload of *sidecar*, with the revision its sources name when it has none.

        A corrected variant recorded before its revision was has no ``correction`` key
        in its file, and its index rows name the promoted file it converted. The file
        is not written.
        """
        if sidecar.correction or not site.source_revision:
            return _tracks_terms(sidecar)
        return _tracks_terms(
            sidecar.model_copy(update={"correction": site.source_revision})
        )

    def _index(self, index_path: Path) -> _Remappable:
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

    def _index(self, index_path: Path) -> _Remappable:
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
