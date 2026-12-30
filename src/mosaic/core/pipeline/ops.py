"""Registry of ops under the Job Contract.

Every long-running operation that rides the Job Contract -- frame extraction,
pose/point/localizer training, pose/point/localizer inference, annotation
conversion, TREx, media transcode, and future domains -- is an ``Op``: a class
carrying a ``kind`` (its ``runs.kind``), a ``domain`` (which package owns it),
a Pydantic ``Params`` model, and a ``run(ds, params, scope, overwrite, ctx)``
body that computes a content ``run_id``, does the work, writes an index row,
and returns the ``run_id``. What a run covers and whether it redoes the work
are arguments rather than params fields, because they describe an attempt and
not a recipe. Ops self-register via ``@register_op`` -- so a new op plugs in by
adding a module, with no edit to the runner, the CLI, or the API.

One generic entry point, :func:`run_op`, wraps *every* op in the Job Contract
(`core/pipeline/job.py`), so attempt-recording, progress, heartbeat, and
cooperative cancellation are written once. Because each op declares a Pydantic
``Params``, discovery is schema-driven -- ``op.Params.model_json_schema()``
gives a CLI / mosaic-api / MCP a full param spec exactly the way features are
discovered today, with zero per-op schema code.

**Registration must stay import-light.** Op modules import only their ``Params``
and light deps at module top; heavy backends (``ultralytics`` / ``torch`` /
POLO) are imported *inside* ``run()`` so importing an op package never fails
when an optional extra is absent.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from importlib import import_module
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Final,
    Generic,
    Literal,
    TypeAlias,
    TypeVar,
    get_args,
)

from mosaic.core.pipeline.commit import commit_own_attempt
from mosaic.core.pipeline.error_kind import ClassifiedError, ErrorKind
from mosaic.core.pipeline.job import Cancelled, CancelToken, JobContext, job_context
from mosaic.core.pipeline.parallelism import ParallelSettings, effective_parallel
from mosaic.core.params import Params
from mosaic.core.scope import ScopeCameraRule, camera_scope_refusal
from mosaic.core.pipeline.subprocess_util import ProcessCancelled
from mosaic.core.pipeline.visibility import directory_changes_allowed

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry
    from mosaic.core.pipeline._utils import ResolvedScope
    from mosaic.core.pipeline.progress import ProgressCallback
    from mosaic.core.scope import Scope


# ---------------------------------------------------------------------------
# Identity, resolvable before the work happens
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class OpIdentity:
    """What one op run will be called, worked out without running it.

    Every op mints its own identifier, and it used to do so **inside** ``run()``
    -- so the only way to learn what a run would be named was to perform it.
    Planning a graph needs the answer first: a step's identity is what its
    downstream steps hash, so a chain resolves in one topological walk or not at
    all.

    Attributes:
        run_id: The content-addressed op run identifier.
        tracks_variant: What names the ``tracks/`` tables this run produces, or
            ``""`` for an op that writes none. **A different identifier from**
            ``run_id``, even where the two coincide: the tracker variant payload
            is an unwrapped passthrough of the settings today, so they are
            byte-identical, and reading one as the other is a latent bug rather
            than a shortcut.
        model_run_id: What names the model a training op produces, or ``""``.
            Separate because a downstream inference step references the *model*,
            and a training run and its model need not always be one name.
        labels_variant: What names the ``labels/<kind>/`` variant a label
            conversion produces, or ``""`` for an op that writes no labels.
    """

    run_id: str
    tracks_variant: str = ""
    model_run_id: str = ""
    labels_variant: str = ""


class IdentityDeferred(Exception):
    """This op's identity needs an artifact an upstream step has not written yet.

    Not a failure and not a bug: a few ops hash the *content* of what they read
    -- a training op fingerprints its dataset directory, so that two runs over
    changed annotations are two models -- and when that directory is itself
    produced by an earlier step in the same graph, there is nothing on disk to
    fingerprint at planning time.

    The honest answer is to say so. Guessing an identifier would produce one that
    execution then contradicts, and a plan is read as a preview: a wrong
    identifier there is a wrong answer, where an absent one is a stated
    limitation. Nothing downstream is blocked by it, because a resolved
    identifier is never load-bearing at execution -- every step resolves its own
    at its own start.
    """

    def __init__(self, kind: str, because: str) -> None:
        self.kind: str = kind
        self.because: str = because
        super().__init__(f"{kind}: identity is not resolvable yet -- {because}")


# ---------------------------------------------------------------------------
# Op spec + registry
# ---------------------------------------------------------------------------

P = TypeVar("P", bound=Params)


type ScopeTakes = Literal["none", "any", "at-least-one", "exactly-one"]
"""How much scope one op accepts.

- ``"none"`` -- reads a prepared directory or a training set, never a scope.
- ``"any"`` -- any scope, and an unset one covers every indexed entry.
- ``"at-least-one"`` -- refuses an unset selector and a resolution of zero.
- ``"exactly-one"`` -- the above, and refuses a resolution of more than one.
"""

SCOPE_TAKES_VALUES: Final[frozenset[str]] = frozenset(get_args(ScopeTakes.__value__))
"""The legal values, read off :data:`ScopeTakes` rather than restated.

A runtime check needs the same vocabulary the annotation declares. A second
literal set is free to drift from the first, and the direction it drifts in is
the harmful one: a value the checker rejects and the registry accepts.
"""


SCOPE_CAMERA_VALUES: Final[frozenset[str]] = frozenset(
    get_args(ScopeCameraRule.__value__)
)
"""The legal values, read off :data:`~mosaic.core.scope.ScopeCameraRule`."""


@dataclass(frozen=True, slots=True)
class ModelReference:
    """Which params field names the trained model an op runs, and what fills it.

    Declared rather than read out of the params model, as ``scope_takes`` is. A
    field's name says that it holds a model, not which training produced one. A
    caller choosing a model by run identifier reads this to learn where the
    identifier goes and whether this op can run it, before anything is queued.

    Attributes:
        field: The ``Params`` field the reference goes in.
        kinds: The training op kinds whose run identifiers the field accepts. A
            run identifier names the op that trained it, so a run identifier of
            any other kind is refused. A reference that is not a run identifier
            is a weights path, which this declaration does not govern.
        many: Whether the field holds a list of references rather than one.
        trained_fields: The ``Params`` fields whose value ``"auto"`` is the one
            of the same-named field of the training. A plan whose step names a
            training step of the recipe as its model writes that step's value
            into the step.
    """

    field: str
    kinds: tuple[str, ...]
    many: bool = False
    trained_fields: tuple[str, ...] = ()


FromTraining: TypeAlias = Literal["auto"]
"""The value of a field that takes its value from the model's training."""

FROM_TRAINING: Final[FromTraining] = "auto"
"""Stands for the value of the same-named field of the training.

:attr:`ModelReference.trained_fields` declares the fields that take it.
"""


class ScopeRefused(ClassifiedError, ValueError):
    """A scope that an op or a feature run does not accept.

    An op refuses what its ``scope_takes`` or ``scope_camera`` declaration does
    not admit. A feature run refuses a camera.

    A ``ValueError`` because that is what the command line already renders as a
    message. ``mosaic run`` and the three ``mosaic pipeline`` verbs catch it by
    name and print it beside the flags they offer. ``mosaic track`` does not,
    and needs no handler. Every tracker declares ``scope_takes = "any"``, for
    which this function returns before refusing anything.

    A graph step does **not** record it on the attempt. The failure record wraps
    the feature arm of ``execute_step`` only. A refusal from an op step
    propagates out uncaught. It is raised before any work starts, and the
    planner raises the same refusal earlier for the same step.

    The subclass exists so a caller that wants to tell a scope refusal apart
    from an invalid parameter can.
    """

    error_kind: ClassVar[ErrorKind] = "invalid"


class RepublishUnsupported(ValueError):
    """A republish asked of an op that has no way to do one.

    A ``ValueError`` for the reason :class:`ScopeRefused` is one: the command
    line renders it as a message. :func:`run_op` raises it before opening the
    attempt, so a request the op cannot serve records no failed run.
    """

    def __init__(self, kind: str) -> None:
        msg = (
            f"op {kind!r} has no republish path: its published outputs can be "
            "rebuilt only by running it again, with overwrite."
        )
        super().__init__(msg)


_UNSCOPED_CONSEQUENCE: Final[dict[str, str]] = {
    "transcode": "re-encode every video in the dataset",
    "export-store": "export every imgstore in the dataset",
    "export-joined": "join the clips of every multi-clip entry in the dataset",
    "preprocess": "re-encode every entry in the dataset",
}
"""What an unscoped run of one op covers, in the words its refusal uses.

Named per op because the count is what a person weighs. An op absent from this
table falls back to a general phrasing rather than to silence.
"""


def check_scope_takes(
    kind: str,
    scope_takes: ScopeTakes,
    resolved: "ResolvedScope",
    *,
    scope_camera: ScopeCameraRule,
) -> None:
    """Raise unless *resolved* is a scope that an op's declarations accept.

    **The only place an op's scope refusal is raised.** An op implements no scope
    validation and writes no scope message. ``Dataset`` and ``run_feature``'s
    camera refusal raise :class:`ScopeRefused` for scopes that are not an op's
    declaration to judge.

    Reads the selector as well as the resolved entries. Three scopes resolve to
    zero entries and mean three things. An unset selector covers every indexed
    entry, an empty entry list names none, and a selector naming an absent group
    was looked up and missed. Each gets its own refusal, and only the first is
    what ``"at-least-one"`` exists to refuse. ``"none"`` reads the selector alone
    and opens no index.

    Args:
        kind: The op's registered kind, named in every message.
        scope_takes: The op's declaration. See :data:`ScopeTakes`.
        resolved: What the caller's scope resolved to.
        scope_camera: What the op does with a scope that names cameras. See
            :data:`~mosaic.core.scope.ScopeCameraRule`.

    Raises:
        ScopeRefused: The scope is one these declarations do not accept.
    """
    selector = resolved.selector
    count = len(resolved.entries)

    if scope_takes == "none":
        if not selector.is_unset:
            message = (
                f"{kind} takes no entry scope. It reads a prepared directory "
                f"rather than a set of sequences. Pass Scope(), or omit the "
                f"scope argument."
            )
            raise ScopeRefused(message)
        return

    # After "none", whose op refuses the entry without its camera as well.
    if refusal := camera_scope_refusal(kind, selector, scope_camera):
        raise ScopeRefused(refusal)

    if scope_takes == "any":
        return

    if selector.is_unset:
        consequence = _UNSCOPED_CONSEQUENCE.get(kind, "cover every indexed entry")
        # A group selector is offered only where more than one entry is
        # acceptable. For an exactly-one op it resolves to several on any
        # populated dataset and meets the refusal below.
        if scope_takes == "exactly-one":
            remedy = "Pass Scope(entries=[(group, sequence)]) naming the one entry."
        else:
            remedy = (
                "Pass Scope(entries=[(group, sequence), ...]) or Scope(groups=[...])."
            )
        message = (
            f"{kind} must be told which entries to cover. An unset scope names "
            f"every indexed entry, and an unscoped run would {consequence}. "
            f"{remedy}"
        )
        raise ScopeRefused(message)
    if selector.entries is not None and not selector.entries:
        message = (
            f"{kind} was given an empty entry list, which names no entry to "
            f"cover. Name at least one, as "
            f"Scope(entries=[(group, sequence), ...])."
        )
        raise ScopeRefused(message)
    if count == 0:
        message = (
            f"{kind} was given {selector!r}, which matches no entry in the "
            f"media index. Check the names against 'mosaic sequences'."
        )
        raise ScopeRefused(message)
    if scope_takes == "exactly-one" and count > 1:
        listed = ", ".join(
            f"({group!r}, {sequence!r})" for group, sequence in sorted(resolved.entries)
        )
        message = (
            f"{kind} covers one entry and this scope resolves {count}: "
            f"{listed}. Narrow the scope to one entry, or run {kind} once per "
            f"entry."
        )
        raise ScopeRefused(message)


class Op(Generic[P]):
    """Base class for a registered op.

    Generic over its ``Params`` type so a subclass can narrow ``run``/``target``
    without an LSP-incompatible override. Subclasses set the class attributes,
    implement :meth:`run`, and are stateless (the registry stores the class and
    instantiates it per call).
    """

    kind: ClassVar[str]
    # "extract" | "train" | "infer" | "convert" | "transcode" | "preprocess" | "cleanup"
    category: ClassVar[str]
    domain: ClassVar[str]  # "tracking" | "media" | "pipeline"
    version: ClassVar[str] = "0.1"
    # Compute-placement hint for schedulers / the execution router ("gpu" | "heavy" |
    # "cpu"). Empty ("") derives it from ``category`` (train/infer -> gpu, else cpu) via
    # :func:`op_resource_class`; an op overrides it when category is misleading (e.g. TREx
    # is category "convert" but needs the GPU for YOLO detection, so it declares "gpu").
    resource_class: ClassVar[str] = ""
    # Whether this op writes into ``tracks/``, which is what lets a downstream
    # recipe step wire its ``tracks`` reference to this one. Declared rather than
    # inferred: it used to be read as ``kind in TRACKING_ROOTS``, which is the
    # table a producer must appear in to *bridge from a tracker run root* -- true
    # of every tracks producer there was, and false for one that reads a tracks
    # table and writes another. ``None`` keeps the old inference, so no existing
    # op declares anything and none of their declarations move.
    writes_tracks: ClassVar[bool | None] = None
    writes_labels: ClassVar[bool] = False
    """Whether this op writes a ``labels/<kind>/`` variant, which is what lets a
    downstream feature's labels field reference it."""
    scope_takes: ClassVar[ScopeTakes]
    """How much scope this op accepts. See :data:`ScopeTakes`.

    Declared rather than inferred from the params model. Inference let four ops
    spell one question four ways: a required list, a singular field, a nullable
    default and an absence. One shared validator reads this and raises every
    refusal, and an op implements no scope checking of its own. A wrong value
    here either refuses a run the op can do or admits one it cannot.
    """

    scope_camera: ClassVar[ScopeCameraRule]
    """What this op does with a scope that names cameras.

    See :data:`~mosaic.core.scope.ScopeCameraRule`.
    """

    scope_dependent: ClassVar[bool]
    """Whether the set of entries in scope decides the output.

    The same question the feature side asks, and the op-side twin of the
    declaration ``compute_run_id`` demands. The discriminator is whether the
    identity addresses an artifact whose address is resolved from the dataset
    under the scope, rather than being a function of the params alone.
    ``resample-tracks`` meets it: its identity carries the tracks variant it
    chains from, resolved by filtering the tracks index with the scope, and
    the variant directory it writes is named for that. What that resolution
    finds is whatever the index holds when it runs, so a scope resolving
    today can refuse tomorrow, once a second producer has written another
    labelled variant for the same entries. The declaration is the
    conservative record that such an identity is not a pure function of the
    recipe. A ``False`` written on an op whose identity does move mints one
    identifier for two different computations.
    """

    entries_from_sources: ClassVar[bool] = False
    """Whether the entries this op writes are those its own raw sources hold.

    A recipe plans such an op as it plans one that takes no scope while neither the
    request's scope nor the step's narrows it: it is not asked for the plan's
    entries, its sources decide what it writes, and the entries need no media. A
    scope narrows what it reads, as ``convert-tracks`` does, whether the scope comes
    from a recipe or from ``mosaic run`` or :func:`run_op`. :func:`run_op` leaves
    such a scope unresolved against the originals index, and the op reads its
    ``groups`` and ``sequences`` against its sources.
    """

    per_entry: ClassVar[bool] = False
    """Whether each entry's output depends on that entry alone.

    A planner leaves out of such a step's scope each entry that only a linked dataset's
    output covers, which is then not computed again into this dataset.
    ``scope_dependent`` does not answer this question. An op that reads its whole scope
    to write any entry, such as ``assign-identities``, declares ``scope_dependent =
    False`` and leaves this ``False``, and is asked for its whole scope.
    """

    compares_written_tables: ClassVar[bool] = False
    """Whether :meth:`stale_entries` answers for the tables this op wrote.

    A recipe step whose variant covers its scope is served as it is. One that
    sets this is planned as drifted while :meth:`stale_entries` names an entry in
    its scope, and a recipe then runs it, which writes those tables again. Each
    plan reads every source table in full the first time its process asks, which
    on a large or network-mounted dataset takes minutes; the process then keeps
    the digest while the file's inode, size and modification time hold. A new
    process, such as each ``mosaic`` command, reads the tables again. A step of a
    queued recipe asks only about itself, so the steps below the op read none.
    """

    def opens_tracks_files(self, params: P) -> bool:
        """Whether a run under *params* opens stored tracks table files itself.

        Such a run needs the file of every row it reads, which a row of storage
        ``source`` does not have, so a plan refuses it for one. An op that reads
        its tracks through a table reference leaves this ``False``.
        """
        _ = params
        return False

    def extra_tracks_entries(self, params: P) -> frozenset[Entry]:
        """The entries whose tracks a run reads beside those of its scope."""
        _ = params
        return frozenset()

    model_reference: ClassVar[ModelReference | None] = None
    """The trained model this op tracks or predicts with. See :class:`ModelReference`.

    ``None`` for an op that runs no trained model. A training op's starting
    weights are not declared here: they are what a run refines, not what it
    runs. The op reads this declaration wherever it chooses the training kind a
    reference resolves under, so a planner, a run and a caller resolving a model
    ahead of either refuse the same references.
    """

    tracks_reference: ClassVar[str] = ""
    """The params field that names the tracks variant the op reads, ``""`` for none.

    A recipe's step reference in this field gives the tracks variant that the named
    step writes. An op whose params name a tracks variant declares it here.
    """

    parallelizable: ClassVar[bool] = False
    """Whether :meth:`run` computes its entries at once when the run has workers.

    A run reads the workers it was given from ``ctx.parallel``, which holds one
    worker for an op that leaves this ``False``. The worker count is a property of
    the machine and is no part of the op's identity.
    """

    keywords: ClassVar[tuple[str, ...]] = ()
    """Lowercase phrases a person may search for that the kind and summary lack.

    The catalog search reads them as summary words. They are catalog metadata and
    enter no run id, version or op identity.
    """

    Params: ClassVar[type[Params]]

    def target(self, params: P, scope: "ResolvedScope") -> str:
        """A short human label for the ``runs.target`` column.

        Args:
            params: The validated params this run uses.
            scope: What this run covers, for a label that names its entries.

        Returns:
            The label recorded under ``runs.target``.
        """
        return self.kind

    def plan_identity(
        self,
        ds: "Dataset",
        params: P,
        scope: "ResolvedScope",
        *,
        require_data: bool = True,
    ) -> OpIdentity:
        """What this run will be called, without doing any of it.

        **The one place this op's identity is minted**, and ``run`` calls it
        rather than computing the same thing a second way. Two answers to "what
        will this run be named" is the shape of mistake that reports a cache hit
        over another run's output, and the second copy is always the one that
        gets forgotten when a payload changes.

        It may read the dataset -- a tracker's identity covers the content
        digest of the weights it was pointed at -- but it must not write, and
        it must not do the work.

        Args:
            ds: The dataset, for the recorded facts the identity covers.
            params: The validated params this run would use.
            scope: What this run would cover. An op whose identity moves with
                its coverage reads it, and ``scope_dependent`` declares which
                ops those are.
            require_data: Whether a training input that is not on disk defers
                the identity. A planner asks whether the run is nameable at all
                and must be told when it is not. An execution has its data
                already, and the refusal for a missing file belongs to the tool
                that reads it. An op whose identity reads a dataset fact it
                cannot obtain refuses regardless of this flag.

        Returns:
            The identifiers this run would produce.

        Raises:
            IdentityDeferred: The payload needs an artifact an upstream step has
                not written yet.
        """
        raise NotImplementedError(
            f"op {self.kind!r} ({type(self).__name__}) does not implement "
            f"plan_identity, so a graph cannot say what it will produce or "
            f"whether it has already run. Implement it, and have run() call it "
            f"rather than minting a second identifier of its own."
        )

    def stale_entries(
        self,
        ds: "Dataset",
        params: P,
        scope: "ResolvedScope",
        variant: str,
    ) -> "frozenset[Entry]":
        """The entries of *variant* whose written table no longer matches its sources.

        Read only when :attr:`compares_written_tables` is set. A table that is
        written again under the row it already has leaves that row's own
        composition as it was, so an op that derives a variant from another one
        answers here from the digests it recorded, and a re-run compares the same
        record. A source that cannot be read names no entry, since a run could not
        write the table again.

        Args:
            ds: The dataset. Read only.
            params: The validated params the step runs under.
            scope: What the step covers.
            variant: The tracks variant the step writes.

        Returns:
            The stale entries. An entry with no row in *variant* is not among
            them: it is a table still to be written.
        """
        return frozenset()

    def run(
        self,
        ds: "Dataset",
        params: P,
        scope: "ResolvedScope",
        overwrite: bool,
        ctx: JobContext,
    ) -> str:
        """Do the work using *ctx* (progress/cancel/run_id) and return the run_id.

        Args:
            ds: The dataset the work is done against.
            params: The validated settings this run uses.
            scope: What this run covers.
            overwrite: Whether to recompute what is already there. Two attempts
                differing only in it produce the same run identifier.
            ctx: The Job-Contract context that reports progress, answers a
                cancellation and records the run identifier.

        Returns:
            The content ``run_id`` this run produced.
        """
        raise NotImplementedError

    def republish(
        self,
        ds: "Dataset",
        params: P,
        scope: "ResolvedScope",
        ctx: JobContext,
    ) -> str:
        """Rebuild this op's published outputs from its own finished work.

        What reaches data already produced when the step *after* the expensive
        one changes -- a converter fix, say -- without redoing the expensive
        one. An op that can do this overrides it; the arguments are
        :meth:`run`'s without ``overwrite``, which a republish contradicts.

        Returns:
            The content ``run_id`` whose outputs were republished.

        Raises:
            RepublishUnsupported: Always, here. This op has no republish path.
        """
        raise RepublishUnsupported(self.kind)


OPS: dict[str, type[Op[Any]]] = {}


def register_op(cls: type[Op[Any]]) -> type[Op[Any]]:
    """Class decorator: register *cls* under its ``kind``.

    Raises:
        ValueError: *cls* defines no non-empty ``kind``.
        TypeError: *cls* omits ``scope_takes``, ``scope_dependent`` or
            ``scope_camera``, declares a ``scope_takes`` outside
            :data:`SCOPE_TAKES_VALUES`, or declares a ``scope_camera`` outside
            :data:`SCOPE_CAMERA_VALUES`.
    """
    if not getattr(cls, "kind", None):
        raise ValueError(f"{cls.__name__} must define a non-empty 'kind'")
    for name in ("scope_takes", "scope_dependent"):
        if not hasattr(cls, name):
            raise TypeError(
                f"{cls.__name__} declares no {name!r}. Every op states how much "
                f"scope it takes and whether coverage decides its output, and a "
                f"missing declaration cannot be guessed from the params model. "
                f"See mosaic.core.pipeline.ops.ScopeTakes."
            )
    if cls.scope_takes not in SCOPE_TAKES_VALUES:
        raise TypeError(
            f"{cls.__name__}.scope_takes is {cls.scope_takes!r}, which is not "
            f"one of {sorted(SCOPE_TAKES_VALUES)}."
        )
    if not hasattr(cls, "scope_camera"):
        raise TypeError(
            f"{cls.__name__} declares no 'scope_camera'. Every op states what a "
            f"camera-addressed scope does, and a missing declaration cannot be "
            f"guessed from the params model. "
            f"See mosaic.core.scope.ScopeCameraRule."
        )
    if cls.scope_camera not in SCOPE_CAMERA_VALUES:
        raise TypeError(
            f"{cls.__name__}.scope_camera is {cls.scope_camera!r}, which is not "
            f"one of {sorted(SCOPE_CAMERA_VALUES)}."
        )
    OPS[cls.kind] = cls
    return cls


CORE_OP_MODULES: Final[tuple[str, ...]] = (
    "mosaic.core.pipeline.convert_ops",
    "mosaic.core.pipeline.joined_export",
    "mosaic.core.pipeline.preprocess",
    "mosaic.core.pipeline.retire_recipes",
    "mosaic.core.pipeline.store_export",
    "mosaic.core.pipeline.transcode",
)
"""The modules under ``core`` that register an op when imported."""


def ensure_core_ops_registered() -> None:
    """Import every module of :data:`CORE_OP_MODULES`, registering its op.

    The imports are deferred to the call because those modules import this one,
    and the media ops load cv2 and av. ``mosaic.tracking.register_ops`` calls this too, and one
    call there registers every built-in op.
    """
    for module in CORE_OP_MODULES:
        import_module(module)


def _registered_ops() -> dict[str, type[Op[Any]]]:
    """Return :data:`OPS` after registering the core ops.

    Every reader of the registry in this module calls it, so a lookup returns
    the core ops whether or not their modules were imported first.
    """
    ensure_core_ops_registered()
    return OPS


def registered_op(kind: str) -> type[Op[Params]]:
    """The op class registered under *kind*, after registering the core ops.

    Raises:
        KeyError: *kind* names no registered op. The message names
            ``mosaic.tracking.register_ops()``, which registers the tracking ops.
    """
    ops = _registered_ops()
    op_cls = ops.get(kind)
    if op_cls is None:
        registered = sorted(ops)
        message = (
            f"Unknown op '{kind}'. Registered: {registered}. "
            "The tracking ops register when mosaic.tracking.register_ops() is called."
        )
        raise KeyError(message)
    return op_cls


# ---------------------------------------------------------------------------
# Generic runner (the single Job-Contract wrapper for all ops)
# ---------------------------------------------------------------------------


def _overrides_republish(op_cls: type[Op[Any]]) -> bool:
    """Does *op_cls*, or a class between it and :class:`Op`, define ``republish``?

    Asked before the attempt opens, so a republish the op cannot serve is
    refused without recording a failed run.
    """
    return any(
        "republish" in vars(klass) for klass in op_cls.__mro__ if klass is not Op
    )


def resolve_op_scope(
    ds: "Dataset", op_cls: type[Op[Params]], scope: "Scope | None"
) -> "ResolvedScope":
    """Resolve *scope* for an op of class *op_cls*.

    An op whose entries come from its own raw sources
    (:attr:`Op.entries_from_sources`) is not enumerated against the originals
    index: its entries need no media, and an index that holds some of them would
    shrink a group to those. Its resolved scope names the entries the caller wrote
    out, and the op reads ``groups`` and ``sequences`` from the selector against
    its sources. Any other op resolves through
    :meth:`~mosaic.core.dataset.Dataset.resolve_scope`.
    """
    if not op_cls.entries_from_sources:
        return ds.resolve_scope(scope)
    from mosaic.core.pipeline._utils import ResolvedScope
    from mosaic.core.scope import Scope

    selector = scope if scope is not None else Scope()
    return ResolvedScope(entries=selector.entry_pairs or set(), selector=selector)


def run_op(
    ds: "Dataset",
    kind: str,
    params: Params | dict[str, Any],
    *,
    execution_id: str | None = None,
    owner: str = "",
    track: bool = True,
    progress_callback: "ProgressCallback | None" = None,
    cancel_token: CancelToken | None = None,
    scope: "Scope | None" = None,
    overwrite: bool = False,
    republish: bool = False,
    step_id: str = "",
    parallel: ParallelSettings | None = None,
) -> str:
    """Run a registered op as a tracked Job-Contract attempt.

    *params* may be a validated ``Params`` instance or a plain dict (validated
    against the op's ``Params`` model). Returns the content ``run_id``.

    Args:
        ds: The dataset the op runs against.
        kind: The registered op kind.
        params: A validated ``Params`` instance, or a dict this validates.
        execution_id: An externally minted ULID to reuse.
        owner: Who to record the attempt under.
        track: Whether to write a run-log for the attempt.
        progress_callback: Where per-entry progress is reported.
        cancel_token: How a caller asks the run to stop.
        scope: What to cover. Resolved through :func:`resolve_op_scope`, checked
            against the op's ``scope_takes`` and ``scope_camera``
            declarations, and handed to the op.
        overwrite: Whether the op recomputes what is already there. Every op
            reads it from here. Two attempts differing only in it produce the
            same run identifier.
        republish: Call :meth:`Op.republish` instead of :meth:`Op.run`,
            rebuilding the published outputs of work already done. The attempt
            is recorded with the target ``<kind>-republish``.
        step_id: The pipeline step this attempt runs, or ``""`` outside a
            pipeline. A refusal recorded for the attempt names it.
        parallel: What the caller asks for. The op receives it through
            ``ctx.parallel``, as :func:`~mosaic.core.pipeline.parallelism.effective_parallel`
            resolves it for an op that is or is not ``parallelizable``. ``None``
            runs the op's entries one at a time.

    Returns:
        The content ``run_id`` the op produced.

    Raises:
        KeyError: *kind* names no registered op.
        ValueError: *republish* and *overwrite* were both asked for.
        RepublishUnsupported: *republish* was asked of an op without a
            republish path.
        ScopeRefused: *scope* is one the op's declarations do not accept.
        FileNotFoundError: *scope* names groups or sequences, the op does not
            take its entries from its own raw sources
            (:attr:`Op.entries_from_sources`), and the originals index does not
            exist.
        Cancelled: The run was cancelled, including by killing a tool it ran.
    """
    op_cls = registered_op(kind)
    if republish and overwrite:
        msg = (
            "republish and overwrite cannot be combined: a republish rebuilds "
            "outputs from finished work, and overwrite discards that work."
        )
        raise ValueError(msg)
    op = op_cls()
    if republish and not _overrides_republish(op_cls):
        raise RepublishUnsupported(kind)
    p = op.Params.model_validate(params) if isinstance(params, dict) else params
    # The seam every op reads its scope from, and the one place a scope is
    # refused. Resolved here so one enumeration answers for every op, and checked
    # here so no op implements an arity rule of its own.
    # Both may wait for another host's file before the attempt opens. A run that
    # keeps a run-log may change directories to end such a wait.
    with directory_changes_allowed(ds.base_dir) if track else nullcontext():
        resolved = resolve_op_scope(ds, op_cls, scope)
        check_scope_takes(
            kind, op.scope_takes, resolved, scope_camera=op_cls.scope_camera
        )
        target = f"{kind}-republish" if republish else op.target(p, resolved)
    with job_context(
        ds,
        kind=kind,
        target=target,
        execution_id=execution_id,
        owner=owner,
        track=track,
        progress_callback=progress_callback,
        cancel_token=cancel_token,
        step_id=step_id,
        parallel=effective_parallel(parallel, parallelizable=op_cls.parallelizable),
        commit_own=commit_own_attempt,
    ) as ctx:
        try:
            if republish:
                return op.republish(ds, p, resolved, ctx)
            return op.run(ds, p, resolved, overwrite, ctx)
        except ProcessCancelled as killed:
            # A tool killed on a cancel is a cancelled attempt, not a failed one.
            # Converted here, inside the context, so every op's attempt records
            # it that way.
            raise Cancelled() from killed


# ---------------------------------------------------------------------------
# Discovery (schema-driven; consumed by the CLI / mosaic-api / MCP)
# ---------------------------------------------------------------------------


def _published_declarations(op_cls: type[Op[Params]]) -> dict[str, object]:
    """What *op_cls* declares, as :func:`list_ops` and :func:`describe_op` publish it.

    One builder for both, so a listing row and a description cannot disagree.
    ``model_reference`` is ``None`` for an op that runs no trained model, else a
    mapping of ``field``, ``kinds`` and ``many``.
    """
    declared = op_cls.model_reference
    return {
        "scope_takes": op_cls.scope_takes,
        "scope_dependent": op_cls.scope_dependent,
        "scope_camera": op_cls.scope_camera,
        "model_reference": None
        if declared is None
        else {
            "field": declared.field,
            "kinds": list(declared.kinds),
            "many": declared.many,
        },
    }


def list_ops(
    category: str | None = None, domain: str | None = None
) -> list[dict[str, object]]:
    """Enumerate registered ops as one dict each.

    Each row contains ``kind``, ``domain``, ``category``, ``version``, the three
    scope declarations and ``model_reference``. A client reads how much scope
    an op takes, and which trained model it runs, without running it and
    without reading either out of the params model. The core ops are
    registered first, and the tracking ops are listed once
    ``mosaic.tracking.register_ops`` has run.
    """
    ops = sorted(_registered_ops().values(), key=lambda c: c.kind)
    return [
        {
            "kind": c.kind,
            "domain": c.domain,
            "category": c.category,
            "version": c.version,
            **_published_declarations(c),
        }
        for c in ops
        if (category is None or c.category == category)
        and (domain is None or c.domain == domain)
    ]


_CATEGORY_RESOURCE_CLASS: dict[str, str] = {
    "train": "gpu",
    "infer": "gpu",
    "extract": "cpu",
    "convert": "cpu",
    "transcode": "cpu",
}


def op_resource_class(kind: str) -> str:
    """Return an op's compute-placement class (``"gpu"`` | ``"heavy"`` | ``"cpu"``).

    Prefers the op's explicit ``resource_class`` classvar; otherwise derives it from
    ``category`` (train/infer -> gpu, else cpu). Unknown kinds fall back to ``"cpu"``. Used by
    the execution router to send GPU work (training, inference, TREx) to a GPU lane / k8s
    without any per-op routing edits. The core ops are registered first.
    """
    op_cls = _registered_ops().get(kind)
    if op_cls is None:
        return "cpu"
    declared = getattr(op_cls, "resource_class", "")
    if declared:
        return declared
    return _CATEGORY_RESOURCE_CLASS.get(op_cls.category, "cpu")


def describe_op(kind: str) -> dict[str, object]:
    """Describe one op, as its identity, its declarations and its params schema.

    The declarations in a :func:`list_ops` row are keys beside ``kind`` and
    never inside ``params_schema``. They describe the op rather than its params,
    and a client drawing controls from that schema draws only fields a caller
    fills in.

    Raises:
        KeyError: *kind* names no registered op.
    """
    op_cls = registered_op(kind)
    return {
        "kind": op_cls.kind,
        "domain": op_cls.domain,
        "category": op_cls.category,
        "version": op_cls.version,
        **_published_declarations(op_cls),
        "params_schema": op_cls.Params.model_json_schema(),
    }
