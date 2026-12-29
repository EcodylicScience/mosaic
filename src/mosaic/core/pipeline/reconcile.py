"""The forward pass: recompute every artifact's identifier, re-address what moved.

Every other maintenance pass in the toolkit reconciles the *index* against the
*disk* -- ``Dataset.reindex`` drops rows whose file is gone, ``reprobe-media``
re-probes media, ``prune-media``/``sweep-tracking`` delete stranded or expired
derivatives. None of them recomputes a feature/tracks/labels ``run_id`` from the
current code and moves the artifact under its new address. That is the one gap
this module fills, and it is the pass the identity-scheme marker was built to make
possible: the marker records *which hashing contract* minted a run, so a change to
the contract is detectable and a migration over it is idempotent and resumable.

**The mechanism.** For each addressable artifact: read the recorded old
identifier (never recompute it -- once the hash machinery has moved, the code that
produced the old value is gone); reconstruct the identity inputs from recorded
provenance (``params.json``, the index row, ``<root>/sequences.csv``); recompute
the new identifier by handing those inputs to the *current* identity function; and
if it moved, confirm from that provenance that the inputs did not change and
re-address the artifact -- move its directory, rewrite its index row, refresh its
marker. It runs bottom-up over the dependency graph, because each level's new
identifier is a function of the level below's.

**The honest bound.** An identifier moves for two reasons: the inputs changed, or
the identity function changed while the inputs are identical. Only the second is a
safe re-address. When recorded provenance cannot confirm the inputs unchanged --
a run that predates provenance, an upstream that was never pinned, a fit whose
scope was not recorded -- the artifact is reported and left, to be recomputed by
an ordinary run, never re-stamped with the current version. A loud wrong cache
*miss* beats a silent wrong *hit*. This is the ``identity_shift_recompute`` /
``unresolvable_pre_provenance`` half of the taxonomy, and it propagates: a
downstream whose upstream could not be re-addressed cannot be re-addressed either.

The engine here is artifact-kind-agnostic. Each kind (features, tracks, labels,
sources) registers an :class:`IdentityReconciler`; the driver orders them
bottom-up by ``depends_on`` and threads a shared remap of old-id to new-id down
the graph. A future identity change is a bumped scheme constant plus, at most, an
updated reconciler -- the driver, taxonomy and report do not move.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal, Protocol

from mosaic.core.pipeline.error_kind import ClassifiedError

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.json_value import JsonValue
    from mosaic.core.pipeline.run_log_renames import RunLogs

__all__ = [
    "FindingAction",
    "IdentityReconciler",
    "PassBuilder",
    "ReconcileFinding",
    "ReconcileKey",
    "ReconcilePass",
    "ReconcileReport",
    "ReconcileState",
    "ReconcileStopped",
    "UpstreamRemap",
    "Verdict",
    "applied_findings",
    "identity_reconcilers",
    "known_keys",
    "register_identity_reconciler",
    "run_reconcile",
    "substitute_upstreams",
]

ReconcileKey = Literal[
    "media_raw", "tracks_raw", "labels_raw", "tracks", "tracking", "labels", "features"
]
"""One addressable artifact kind. Source roots first, then derived roots.

The order also states the bottom-up dependency direction the driver relies on: a
source is read by tracks and features, tracks are read by features, and so on.
``tracking`` is the working roots of tracking runs, which follow their tracks
variants.
"""

Verdict = Literal[
    "ok",
    "scheme_stale",
    "identity_shift_relocatable",
    "identity_shift_recompute",
    "unresolvable_pre_provenance",
]
"""What the pass found about one artifact.

- ``ok`` -- the recomputed identifier equals the recorded one and the marker
  names the current scheme. Nothing to do.
- ``scheme_stale`` -- the identifier is unchanged but the marker names an older
  scheme (the payload's *value* did not move even though its *contract* did).
  Refresh the marker; touch nothing else.
- ``identity_shift_relocatable`` -- the identifier moved and recorded provenance
  confirms the inputs did not, so the move is a pure re-address.
- ``identity_shift_recompute`` -- the identifier moved but provenance cannot
  confirm the inputs unchanged. Decline to re-address; recompute by an ordinary
  run. Cascades to every downstream, except from a tracks variant that stays at its
  address while its multi-camera entries are to be tracked per camera: the runs that
  read it keep their addresses.
- ``unresolvable_pre_provenance`` -- the recorded inputs are unreadable or
  predate provenance, so no honest recompute is possible.
"""

FindingAction = Literal[
    "none",
    "reported",
    "marker_refreshed",
    "relocated",
]
"""What ``--apply`` actually did about a finding (``none`` on a dry run)."""

# (kind, old_id) -> new_id, for every artifact re-addressed this pass. Threaded
# down the graph so a downstream substitutes its parents' new addresses before it
# recomputes its own. Mutable on purpose: the driver fills it as each level lands.
UpstreamRemap = dict[tuple[ReconcileKey, str], str]


@dataclass
class ReconcileState:
    """What one level of the pass hands the next, threaded bottom-up.

    ``remap`` names every artifact re-addressed this pass, so a downstream
    substitutes its parents' new addresses before recomputing its own. ``blocked``
    names every artifact that *should* have moved but could not be confirmed
    (``identity_shift_recompute`` / ``unresolvable_pre_provenance``): a downstream
    that consumed one cannot itself be re-addressed, because one of its inputs is
    now at an unknown address. The honesty rule propagating up the graph.
    """

    remap: UpstreamRemap = field(default_factory=dict)
    blocked: set[tuple[ReconcileKey, str]] = field(default_factory=set)
    pending: set[tuple[ReconcileKey, str]] = field(default_factory=set)
    """Artifacts an interrupted move was recorded for, still named by their old id.

    Their rows name an address whose directory has moved, so a reconciler leaves
    them to the recorded move and reads no run under that id.
    """

    earlier: set[tuple[ReconcileKey, str]] = field(default_factory=set)
    """The moves in ``remap`` that an earlier pass finished, by their old id."""

    reserved: set[tuple[ReconcileKey, str, str]] = field(default_factory=set)
    """The ids of each rename that is not yet followed, as ``(kind, storage, id)``.

    The storage is the feature storage name, the label kind, or ``""`` for tracks.
    A move from or to one of them would break the order of the rename history, or
    overwrite the record that finishes the rename, so
    :meth:`refuse_reserved` refuses it.
    """

    run_logs: RunLogs | None = None
    """The run logs of the dataset, read at the first rename of the pass."""

    def refuse_reserved(
        self, key: ReconcileKey, storage: str, old_id: str, new_id: str
    ) -> None:
        """Refuse a move from or to an id that an unfinished rename holds.

        Args:
            key: The artifact kind.
            storage: The feature storage name, the label kind, or ``""`` for tracks.
            old_id: The id the move starts from.
            new_id: The id it gives.

        Raises:
            ValueError: *old_id* or *new_id* is reserved.
        """
        for used in (old_id, new_id):
            if (key, storage, used) in self.reserved:
                msg = (
                    f"cannot move {old_id} -> {new_id} while the rename of {used} "
                    "is not finished; a later apply makes the move"
                )
                raise ValueError(msg)

    def record_move(self, key: ReconcileKey, old_id: str, new_id: str) -> None:
        self.remap[(key, old_id)] = new_id

    def record_blocked(self, key: ReconcileKey, old_id: str) -> None:
        self.blocked.add((key, old_id))

    def resolved(self, key: ReconcileKey, old_id: str) -> str:
        """The address *old_id* now lives at (itself, when it did not move)."""
        return self.remap.get((key, old_id), old_id)

    def is_blocked(self, key: ReconcileKey, old_id: str) -> bool:
        return (key, old_id) in self.blocked

    def is_pending(self, key: ReconcileKey, old_id: str) -> bool:
        return (key, old_id) in self.pending


@dataclass(frozen=True, slots=True)
class ReconcileFinding:
    """One artifact, what the pass decided about it, and what it did."""

    key: ReconcileKey
    verdict: Verdict
    old_address: str
    new_address: str
    index_path: Path
    run_root: str
    reason: str
    action: FindingAction = "none"
    from_marked_record: bool = False
    """Whether it reports what is left of a rename whose record is marked. Such a
    finding is ``ok`` and counts as no rename, and the command prints its reason.
    ``--json`` does not carry this."""

    def with_action(self, action: FindingAction) -> "ReconcileFinding":
        """A copy recording what ``apply`` did, leaving the diagnosis intact."""
        return ReconcileFinding(
            key=self.key,
            verdict=self.verdict,
            old_address=self.old_address,
            new_address=self.new_address,
            index_path=self.index_path,
            run_root=self.run_root,
            reason=self.reason,
            action=action,
            from_marked_record=self.from_marked_record,
        )


@dataclass(frozen=True, slots=True)
class ReconcilePass:
    """What one reconciler found and did over its own artifact kind."""

    findings: tuple[ReconcileFinding, ...] = ()
    backups: tuple[Path, ...] = ()
    errors: tuple[str, ...] = ()


_UNCHANGED_ACTIONS: tuple[FindingAction, ...] = ("none", "reported")


def applied_findings(
    findings: Iterable[ReconcileFinding],
) -> tuple[ReconcileFinding, ...]:
    """The *findings* that changed something, in their order."""
    return tuple(f for f in findings if f.action not in _UNCHANGED_ACTIONS)


class ReconcileStopped(ClassifiedError):
    """An apply with ``stop_on_error`` met an error and made no later change.

    ``applied`` lists the findings that changed something before the stop, across
    every kind, in the order they were applied. The text ends with the error, which
    may end with code to run.
    """

    error_kind: ClassVar = "conflict"

    def __init__(
        self, message: str, applied: tuple[ReconcileFinding, ...] = ()
    ) -> None:
        self.message = message
        self.applied = applied
        listing = (
            "; ".join(
                f"{finding.key} {finding.old_address} -> {finding.new_address} "
                f"({finding.action})"
                for finding in applied
            )
            or "none"
        )
        super().__init__(
            f"reconcile stopped at an error. Applied before it: {listing}. "
            f"The error: {message}"
        )

    def error_detail(self) -> dict[str, JsonValue] | None:
        return {
            "error": self.message,
            "applied": [
                {
                    "key": finding.key,
                    "action": finding.action,
                    "old_address": finding.old_address,
                    "new_address": finding.new_address,
                }
                for finding in self.applied
            ],
        }


class IdentityReconciler(Protocol):
    """The forward pass for one artifact kind.

    Registered rather than imported, so a producer that lives outside ``core``
    (a tracker's ``_tracking`` output) can add itself without ``core`` importing
    it -- the same seam ``FEATURES``/``OPS`` and ``register_reconcilable_index``
    already use.
    """

    key: ReconcileKey
    depends_on: tuple[ReconcileKey, ...]

    def reconcile(
        self,
        state: ReconcileState,
        *,
        apply: bool,
        stop_on_error: bool = False,
    ) -> ReconcilePass:
        """Sweep this kind: read, recompute, classify, and (if apply) act.

        Reads every artifact's recorded identity, recomputes it through the
        current identity function, records any confirmed re-address into *state*
        (so a downstream reconciler sees its parents' new addresses, and a
        downstream of a blocked parent declines), and returns one finding per
        artifact. Must never raise on a single bad artifact -- catch it, record it
        in ``ReconcilePass.errors`` or as an ``unresolvable_pre_provenance``
        finding, and continue. Under ``apply`` with *stop_on_error* the first error
        recorded raises :class:`ReconcileStopped` instead, before any later change.
        """
        ...


_FACTORIES: dict[ReconcileKey, Callable[[Dataset], IdentityReconciler]] = {}


def register_identity_reconciler(
    key: ReconcileKey, factory: Callable[[Dataset], IdentityReconciler]
) -> None:
    """Declare how to build the forward-pass reconciler for *key*.

    Each built-in reconciler calls this on import; ``Dataset.reconcile`` imports
    the reconciler modules (triggering registration) and reads the registry back.
    """
    _FACTORIES[key] = factory


_builtins_registered = False


def _ensure_registered() -> None:
    """Import the built-in reconcilers so the registry is populated.

    Registration is a module import side effect (the ``FEATURES``/``OPS`` seam), so
    a caller that reads the registry before any reconciler module was imported --
    the CLI validating ``--only`` before ``Dataset.reconcile`` runs -- would see it
    empty. The imports are lazy and here, not at module top, because the reconciler
    modules import *from* this one; deferring to call time breaks that cycle.

    The ``tracking`` reconciler is not built in: ``mosaic.tracking.register_ops``
    registers it.
    """
    global _builtins_registered
    if _builtins_registered:
        return
    _builtins_registered = True
    from mosaic.core.pipeline import reconcile_features, reconcile_variants

    _ = (reconcile_features, reconcile_variants)


def known_keys() -> tuple[ReconcileKey, ...]:
    """Every artifact kind that has a registered reconciler, in registration order."""
    _ensure_registered()
    return tuple(_FACTORIES)


def identity_reconcilers(
    ds: Dataset, only: tuple[str, ...] = ()
) -> list[IdentityReconciler]:
    """Every registered reconciler for *ds*, optionally filtered to *only*.

    *only* is plain ``str`` rather than ``ReconcileKey`` so a CLI flag can reach it
    without validation gymnastics; an unknown key simply matches nothing. Naming
    ``tracks`` brings ``tracking`` when it is registered, so a variant and the
    working root of its run move together. Order is
    not meaningful here -- :func:`run_reconcile` toposorts on ``depends_on`` -- but
    is stable (registration order) for a readable report.
    """
    _ensure_registered()
    wanted = set(only)
    if "tracks" in wanted:
        wanted.add("tracking")
    return [
        factory(ds)
        for key, factory in _FACTORIES.items()
        if not wanted or key in wanted
    ]


def _ordered(reconcilers: list[IdentityReconciler]) -> list[IdentityReconciler]:
    """Toposort *reconcilers* so every kind runs after the kinds it depends on.

    A dependency naming a kind not present in this run (filtered out by ``--only``)
    is simply ignored -- the remap for that kind stays empty, which is exactly the
    "nothing moved upstream" case, so a partial run is a narrower correct pass
    rather than an error.
    """
    present = {rec.key: rec for rec in reconcilers}
    ordered: list[IdentityReconciler] = []
    placed: set[ReconcileKey] = set()

    def place(rec: IdentityReconciler) -> None:
        if rec.key in placed:
            return
        placed.add(rec.key)  # mark first, so a dependency cycle terminates
        for dep in rec.depends_on:
            parent = present.get(dep)
            if parent is not None:
                place(parent)
        ordered.append(rec)

    for rec in reconcilers:
        place(rec)
    return ordered


@dataclass(frozen=True)
class ReconcileReport:
    """What the whole pass found across every kind, and what it did about it.

    ``findings`` are the identity forward pass (features, tracks, labels).
    ``pruned`` and ``repathed`` are the composed index-hygiene passes -- dangling
    rows dropped by :meth:`Dataset.reindex` and non-portable ``abs_path`` cells
    rewritten by :meth:`Dataset.make_portable` -- each a ``{path: count}`` map,
    kept apart from the findings because they are index operations rather than
    per-artifact identity verdicts.
    """

    applied: bool
    findings: tuple[ReconcileFinding, ...]
    backups: tuple[Path, ...]
    errors: tuple[str, ...]
    pruned: dict[str, int] = field(default_factory=dict)
    repathed: dict[str, int] = field(default_factory=dict)

    @property
    def changed(self) -> bool:
        """True when anything other than ``ok`` was found across all passes."""
        if any(finding.verdict != "ok" for finding in self.findings):
            return True
        return bool(self.pruned) or bool(self.repathed)

    def counts(self) -> dict[Verdict, int]:
        """How many findings landed on each verdict (zeros omitted)."""
        tally: dict[Verdict, int] = {}
        for finding in self.findings:
            tally[finding.verdict] = tally.get(finding.verdict, 0) + 1
        return tally

    def of_verdict(self, verdict: Verdict) -> tuple[ReconcileFinding, ...]:
        """Every finding with *verdict*, in report order."""
        return tuple(f for f in self.findings if f.verdict == verdict)

    def payload(self) -> dict[str, object]:
        """The ``--json`` document: one flat object, no nested optionals."""
        return {
            "applied": self.applied,
            "changed": self.changed,
            "counts": {verdict: n for verdict, n in self.counts().items()},
            "findings": [
                {
                    "key": f.key,
                    "verdict": f.verdict,
                    "action": f.action,
                    "old_address": f.old_address,
                    "new_address": f.new_address,
                    "index": str(f.index_path),
                    "run_root": f.run_root,
                    "reason": f.reason,
                }
                for f in self.findings
            ],
            "backups": [str(path) for path in self.backups],
            "errors": list(self.errors),
            "pruned": dict(self.pruned),
            "repathed": dict(self.repathed),
        }


def run_reconcile(
    reconcilers: list[IdentityReconciler],
    *,
    apply: bool,
    stop_on_error: bool = False,
) -> ReconcileReport:
    """Drive the forward pass over *reconcilers*, bottom-up.

    Toposorts on ``depends_on`` so a source runs before the tracks that read it
    and tracks before the features that read them, threads one shared *state* down
    the graph, and aggregates every reconciler's findings into one report. The
    state is what makes the pass bottom-up: a re-address (or a blocked artifact)
    recorded by one level is seen by the next.
    """
    state = ReconcileState()
    findings: list[ReconcileFinding] = []
    backups: list[Path] = []
    errors: list[str] = []
    for rec in _ordered(reconcilers):
        try:
            result = rec.reconcile(state, apply=apply, stop_on_error=stop_on_error)
        except ReconcileStopped as stopped:
            raise ReconcileStopped(
                stopped.message, applied_findings(findings) + stopped.applied
            ) from None
        findings.extend(result.findings)
        backups.extend(result.backups)
        errors.extend(result.errors)
    return ReconcileReport(
        applied=apply,
        findings=tuple(findings),
        backups=tuple(backups),
        errors=tuple(errors),
    )


# A per-reconciler accumulator, so a concrete reconciler builds its ReconcilePass
# without repeating the list plumbing. Kept here beside the pass it produces.
@dataclass
class PassBuilder:
    """Mutable collector a reconciler fills, then freezes into a ReconcilePass."""

    findings: list[ReconcileFinding] = field(default_factory=list)
    backups: list[Path] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    stop_on_error: bool = False
    """Raise :class:`ReconcileStopped` at the first error instead of recording it on."""

    def add(self, finding: ReconcileFinding) -> None:
        self.findings.append(finding)

    def backed_up(self, path: Path) -> None:
        self.backups.append(path)

    def add_with_errors(
        self, finding: ReconcileFinding, messages: Sequence[str]
    ) -> None:
        """Add *finding*, then each error of what did not follow it.

        The finding comes first, so that stopping at an error names the move.
        """
        self.add(finding)
        for message in messages:
            self.error(message)

    def error(self, message: str) -> None:
        """Record *message*, or raise :class:`ReconcileStopped` when stopping on it."""
        self.errors.append(message)
        if self.stop_on_error:
            raise ReconcileStopped(message, applied_findings(self.findings))

    def build(self) -> ReconcilePass:
        return ReconcilePass(
            findings=tuple(self.findings),
            backups=tuple(self.backups),
            errors=tuple(self.errors),
        )


def substitute_upstreams(
    state: ReconcileState, edges: Mapping[ReconcileKey, str]
) -> dict[ReconcileKey, str]:
    """Resolve a mapping of upstream ``(kind -> old_id)`` edges through *state*.

    A small shared helper for the concrete reconcilers: each value becomes the new
    id its upstream landed on this pass, or the old id when that upstream did not
    move.
    """
    return {kind: state.resolved(kind, old) for kind, old in edges.items()}
