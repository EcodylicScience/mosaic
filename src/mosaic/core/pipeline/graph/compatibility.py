"""Which steps may be wired to which, answered without a dataset.

Not every feature accepts every other as input, and the same is true of ops.
Today that is discovered at run time, or not at all -- the sharpest case being a
multi-input join of mismatched entity granularity, which produces a silent
per-frame cartesian product rather than an error. A recipe is a declarative file,
so the same question can be asked **before it runs**, and a canvas can ask it
constantly while a wire is being drawn.

**Dataset-independent, and that separation is deliberate.** A canvas has no
dataset selected while its user is connecting things, so folding this into
``plan_pipeline`` would mean no connection could be checked until one was chosen.
Everything here works on *declarations* -- the small frozen records below --
rather than on registry classes, which is also what keeps this module free of the
feature-library import. ``resolve.declaration_catalog`` builds them once from
``FEATURES`` and ``OPS``; the same catalog is what an API serves so a client can
answer these questions itself, with no round trip per candidate wire.

**Two questions, because they diverge the moment a consumer takes more than one
input.** :func:`can_connect` asks whether one producer is admissible as *an*
input to a consumer. :func:`can_join` asks whether a *set* of producers can be
aligned into one frame, and that is where the cartesian-product refusal lives --
the second wire into a join is refusable when the first was not. The enumeration
a palette wants is built on both.

**A declaration also contains a feature's column contract**, ``requires`` and
``provides`` from :mod:`~mosaic.core.pipeline.column_contract`: the columns it
reads from its merged input and the columns of its output. :func:`can_connect`
reads one fact of it, whether a producer's output keeps the track frame.
Validation reads the rest, propagating each step's columns through the recipe.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, cast

from mosaic.core.json_value import JsonValue
from mosaic.core.scope import ScopeCameraRule
from mosaic.core.spaces import TrackSpace

from ..column_contract import Provides, Requirement
from ..definitions.store import is_definition_slug
from ..loading import alignment_verdict, widening_hint, widens
from ..types.data_config import COLUMNS
from ..feature_levels import EmitsLevel

if TYPE_CHECKING:
    # Annotation only. Importing ``ops`` at module scope would put the op
    # registry behind every reader of a declaration, and this module answers
    # a canvas with no registry loaded at all.
    from ..ops import ScopeTakes

__all__ = [
    "ConsumerDecl",
    "Declaration",
    "DeclarationCatalog",
    "EntityLevel",
    "GpuWhen",
    "ProducerDecl",
    "Reach",
    "TRACKS_DECLARATION",
    "Verdict",
    "applies_fitted_model",
    "can_connect",
    "can_join",
    "columns_for_level",
    "compatible_consumers",
    "compatible_producers",
    "join_verdicts",
    "possible_connections",
    "resolve_emits",
]

type EntityLevel = Literal["individual", "pair", "global"]
"""The vocabulary ``entity_level_of`` answers in, and what a declaration resolves to.

``"global"`` is its name for *no identity column*, which is what an aggregate over
everyone present carries. The declaration side spells the same thing
``"unidentified"``, because on a feature "global" already means a fit-then-apply
feature and one word cannot carry both.
"""

type Reach = int | Literal["unknown", "undeclared"]
"""Frames on each side that one output row reads, or why that is not a number.

``unknown`` is a declared reach that no params bound. ``undeclared`` is a feature
that declares none (:mod:`~.reach`).
"""

_LEVEL_COLUMNS: Mapping[EntityLevel, frozenset[str]] = {
    "individual": frozenset({"id", "frame", "time"}),
    "pair": frozenset({"id1", "id2", "frame", "time"}),
    "global": frozenset({"frame", "time"}),
}
"""The identity columns each level implies, as ``alignment_verdict`` reads them.

Only these five names decide the question. ``ALIGN_COLS`` is
``{id, frame, time, id1, id2, perspective}`` and ``entity_level_of`` looks at the id
columns alone, so ``perspective`` narrows a pair-to-pair join at the merge but
answers nothing here: it says which ordering a row is, never whether two inputs
share an entity. Adding it to ``"pair"`` would also make the declaration lie about
any pair feature that does not write one. Everything else a feature emits is
payload, and payload cannot make a join legal or illegal.
"""


def columns_for_level(level: EntityLevel) -> frozenset[str]:
    """The identity columns *level* implies, for the alignment predicate."""
    return _LEVEL_COLUMNS[level]


@dataclass(frozen=True, slots=True)
class ProducerDecl:
    """What a step offers as an input to something else.

    Attributes:
        name: The slug, ``tracks``, or an op kind -- whatever a recipe would
            write to refer to it.
        kind: What sort of step it is. A canvas renders these differently and
            some consumers accept only one of them.
        level: The **resolved** entity level of its output. Never
            ``"as-input"``: a feature declaring that has its level resolved from
            its own upstream by :func:`resolve_emits` before it becomes a
            producer, because a passthrough with nothing upstream of it has no
            level to offer.
        writes_tracks: Whether it produces a ``tracks/`` variant, which is what
            a step-level ``tracks`` reference may point at.
        writes_labels: Whether it produces a ``labels/<kind>/`` variant, which
            is what a feature's labels field may reference.
        writes_media: Whether it writes or relinks media other steps read. What
            makes an ordering-only edge from it meaningful, and what
            ``validate`` pairs against ``reads_media``.
        keeps_track_frame: Whether its output keeps the track frame: ``True``
            when it passes its input through or always writes ``X`` and ``Y``,
            ``False`` when its declared output lacks both, and ``None`` when its
            output columns are undeclared or named after its input's payload
            columns.
    """

    name: str
    kind: Literal["feature", "op", "tracks"]
    level: EntityLevel
    writes_tracks: bool = False
    writes_media: bool = False
    keeps_track_frame: bool | None = None
    writes_labels: bool = False


@dataclass(frozen=True, slots=True)
class ConsumerDecl:
    """What a step accepts as input.

    Attributes:
        name: The slug or op kind.
        kind: What sort of step it is.
        accepts_tracks: Whether the raw ``tracks`` literal is a valid input.
        accepts_features: Whether another feature's output is a valid input.
        requires_track_shape: Whether an input must carry the track frame --
            positions and pose passed through. ``TrackInputs`` declares it, and
            accepts a ``Result`` only from a feature whose output keeps the
            track frame. :func:`can_connect` refuses a producer whose
            declaration says its output does not (``speed-angvel``), allows one
            whose declaration says it does (``trajectory-smooth``), and allows a
            producer with undeclared output columns. Input resolution checks
            that producer's resolved output at run time.
        takes_no_inputs: Whether it must have none at all, which is what an
            ``Inputs`` requiring empty means.
        cross_joins: Whether it deliberately joins across entity levels.
            ``interaction-crop-pipeline`` merges tracks against a pair-level
            filter and groups afterwards, so its fan-out costs memory rather
            than correctness -- the one sanctioned escape from the alignment
            refusal, and closed rather than a per-feature flag.
        expands_individuals: Whether it widens an individual-level input onto
            the pair rows of a pair-level input 0, joining it once as ``id1``
            and once as ``id2``
            (:func:`~mosaic.core.pipeline.loading.expands_individuals`): a
            feature whose ``emits`` is ``as-input`` or ``pair``.
        reads_media: Whether it opens video, which is what makes an ordering-only
            edge from a media writer worth declaring.
        stacks_inputs: Whether several inputs are runs over disjoint entries that
            it reads as one stack (``evaluate-labels`` over one classifier run per
            fold), in place of joining them column-wise. The inputs must then be
            alike, at one entity level, and the merged columns are the ones every
            input has.
    """

    name: str
    kind: Literal["feature", "op"]
    accepts_tracks: bool = False
    accepts_features: bool = False
    requires_track_shape: bool = False
    takes_no_inputs: bool = False
    cross_joins: bool = False
    expands_individuals: bool = False
    reads_media: bool = False
    stacks_inputs: bool = False


@dataclass(frozen=True, slots=True)
class GpuWhen:
    """The param whose value makes a feature GPU work.

    Attributes:
        field: The name of a field of the feature's params model.
        values: The values of that field that mean a GPU.
    """

    field: str
    values: tuple[JsonValue, ...]


@dataclass(frozen=True, slots=True)
class Declaration:
    """One step type, from both sides.

    Kept as one record because a canvas lists steps rather than roles, and every
    feature is both: it consumes and it produces.
    """

    produces: ProducerDecl
    consumes: ConsumerDecl
    emits: EmitsLevel
    """As declared, before resolution. ``"as-input"`` survives here and not on
    ``produces``, so a caller resolving a chain has the original to work from."""
    category: str = ""
    """What sort of work this is -- the feature's category, or the op's.

    Display, and one decision: a GPU op splits by category so fair-share can pool
    training separately from inference.
    """
    resource_class: str = "cpu"
    """The bottleneck this step contends for: ``gpu``, ``heavy`` or ``cpu``.

    Read from what the step declares, so a new heavy step routes correctly by
    declaring rather than by being added to a list. It rides on the declaration
    rather than being looked up where it is needed, because the lookup would
    otherwise need the feature registry -- and deciding a lane is one of the read
    paths that must not pay for it.
    """
    gpu_when: GpuWhen | None = None
    """The param that makes the step GPU work, ``None`` when its class is fixed.

    A feature that fits on a GPU only for some values of a param, such as
    ``device="cuda"``, declares it here in place of ``resource_class``, and the
    lane follows the step's params (:func:`~.lanes.lane_for`).
    """
    fitted_model_fields: tuple[str, ...] = ()
    """The params fields that name a fitted model for the step to apply.

    Read off the feature's optional ``fitted_model_fields`` class attribute, which
    is ``("model",)`` for a feature that declares ``fits`` and names nothing else.
    A run that sets one of these fields applies the model and fits nothing
    (:func:`applies_fitted_model`), so :func:`~.lanes.lane_for` offers it to
    inference in place of training. A step reference to the fit step sets the field.
    Empty for an op and for a feature that does not fit.
    """
    scope_takes: ScopeTakes | Literal[""] = ""
    """How much scope an op accepts, or ``""`` for a step that is not an op.

    A canvas reads it to say whether a step needs an entry named before it can
    run. A feature declaration keeps the empty default, because a feature
    refuses no scope and a field with one legal value teaches a reader nothing.
    """
    scope_dependent: bool = False
    """Whether the entries in scope decide what an op run is named.

    ``False`` for a step that is not an op. The feature-side twin lives on the
    feature class and is read from there.
    """
    scope_camera: ScopeCameraRule | Literal[""] = ""
    """What an op does with a camera-addressed scope, or ``""`` for a step that
    is not an op.

    A feature declaration keeps the empty default, as it does for
    ``scope_takes``.
    """
    requires: tuple[Requirement, ...] | None = None
    """The columns a feature reads from its merged input, ``None`` when undeclared."""
    provides: Provides | None = None
    """The columns of a feature's output, ``None`` when undeclared."""
    param_defaults: Mapping[str, JsonValue] = field(
        default_factory=dict[str, JsonValue]
    )
    """The default of each params field that a declaration reads.

    The fields are those of ``requires``, ``provides`` and ``gpu_when``. A
    reference, and the lane, resolve to the default for a step that does not
    set the field. It is read off the params model when the catalog is built,
    and a reader of the declaration resolves a reference without the registry.
    """
    costly_fit: bool = False
    """Whether a run of this feature is costly to fit again: a GPU, or hours.

    Read off the feature's optional ``costly_fit`` class attribute, which every
    ``global`` and ``media`` feature declares. A superseded-run cleanup keeps
    every run of such a feature (:mod:`~.cleanup`). ``False`` for an op.
    """
    fits: bool = False
    """Whether a run of this feature learns something from its inputs.

    Read off the feature's optional ``fits`` class attribute. It is not
    ``scope_dependent``: ``xgboost`` and the ``global-*`` fitters learn but name
    their run without the entries in scope, and ``evaluate-labels`` is
    scope-dependent and learns nothing. A feature whose instances differ
    (``sequence-classifier`` given a ``model``, ``probability-ensemble`` with
    fixed weights) declares the fitting answer on the class, and its instance
    narrows it. ``False`` for an op and for a feature that declares nothing.
    """
    follows_ids: bool = False
    """Whether a feature follows ``id`` across frames.

    Read off the feature's ``follows_ids`` class attribute. ``True`` unless the
    feature reads each row alone, so ids that restart each frame (tracks that carry
    no tracklets) give it nothing it can read. ``False`` for an op and for
    ``tracks``; a feature that declares nothing reads ``True``, since a step that
    is not known to read each row alone is not safe over ids that restart. It is
    not hashed.
    """
    track_spaces: tuple[TrackSpace, ...] = ()
    """The track spaces a feature computes in, sorted.

    Read off the feature's ``track_spaces`` class attribute. When it declares
    none: every space for a feature whose Inputs take no tracks, the two 2D
    spaces otherwise
    (:func:`~mosaic.core.pipeline.track_space.feature_track_spaces`).
    A plan refuses a step whose tracks are in another space. Empty for an op and
    for ``tracks``, which compute nothing in a space. It is not hashed.
    """
    temporal_reach: Reach = "undeclared"
    """The frames on each side that one output row depends on, at default params.

    Read off the feature's optional ``temporal_reach`` declaration
    (:mod:`~.reach`). ``0`` is a feature that computes within a frame, and
    ``unknown`` a declared reach that no params bound, such as a bidirectional
    recurrent network. ``undeclared`` is a feature that says nothing, which is not
    zero. A reach that depends on params reads as it does with none set, and the
    planner reads each step's own params. Always ``undeclared`` for an op.
    """
    temporal_reach_by_option: tuple[tuple[str, Reach], ...] = ()
    """The reach for each choice of the option that decides it, when one does.

    A sequence classifier reads the frames its network reads, so it lists each head
    here and ``temporal_reach`` says only what the default head reads. Empty for a
    feature whose reach no single option decides.
    """
    pair_rule_column: str | None = None
    """The params field naming the columns an aggregate reduces, beside its ``pairs``.

    Read off the feature's optional ``pair_rule_column`` class attribute
    (``"columns"`` on ``frame-aggregate``). A plan resolves the ``pairs`` rule of
    a step whose declaration names one (:func:`~.validate.pair_rules`).
    ``None`` for an op and for a feature without a pair rule.
    """
    unavailable: str | None = None
    """What this installation lacks to run the step, ``None`` when it lacks nothing.

    The sentences of the feature's unmet prerequisites
    (:mod:`mosaic.optional_dependency`), each naming what is missing and how to
    install or enable it. Evaluated when the catalog is built. Validation reports
    the sentence as a problem of a step that runs the feature, and an attach
    candidate is refused with it.
    """


def applies_fitted_model(
    declared: Declaration, params: Mapping[str, object] | None
) -> bool:
    """Whether *params* set a field that names the fitted model *declared* applies.

    The one answer to whether a fitter step fits nothing: the lane, the fit
    advice and the apply locks all read it.
    """
    if params is None:
        return False
    return any(params.get(field) is not None for field in declared.fitted_model_fields)


@dataclass(frozen=True, slots=True)
class DeclarationCatalog:
    """Every step type this installation knows, keyed by the name a recipe writes.

    Its declarations are frozen dataclasses. The editor catalog
    (:class:`~mosaic.core.pipeline.graph.wire.EditorCatalog`) serializes each one
    as JSON for an API to hand a browser, and the canvas then answers connection
    questions without a round trip.

    A ``def:`` slug is answered from the definition scope in force when it is
    asked, whatever the scope the catalog was built under. A catalog handed to
    another caller therefore answers for that caller's dataset.
    """

    entries: Mapping[str, Declaration] = field(
        default_factory=lambda: cast("dict[str, Declaration]", {})
    )

    def __contains__(self, name: str) -> bool:
        return self.get(name) is not None

    def __getitem__(self, name: str) -> Declaration:
        """The declaration for *name*, as :meth:`get` finds it.

        Raises:
            KeyError: Nothing declares *name*.
        """
        declared = self.get(name)
        if declared is None:
            raise KeyError(name)
        return declared

    def get(self, name: str) -> Declaration | None:
        """The declaration for *name*, or ``None`` if nothing declares it.

        A ``def:`` slug names the version of a definition that it resolves to in
        the scope in force, ``None`` under no scope and under a disabled one.
        """
        if is_definition_slug(name):
            from .resolve import definition_declaration

            return definition_declaration(name)
        return self.entries.get(name)

    def names(self) -> tuple[str, ...]:
        """Every declared name, sorted."""
        return tuple(sorted(self.entries))


TRACKS_DECLARATION: Declaration = Declaration(
    produces=ProducerDecl(
        name="tracks", kind="tracks", level="individual", keeps_track_frame=True
    ),
    consumes=ConsumerDecl(name="tracks", kind="feature", takes_no_inputs=True),
    emits="individual",
)
"""The dataset's standardized tracks, as a producer.

Not a step and not in any registry, but a canvas has to offer it and every chain
starts from it. Individual-level: one row per ``(frame, id)``, which is what
``mosaic_v1`` requires.
"""


def resolve_emits(
    emits: EmitsLevel, upstream: Sequence[EntityLevel] = ()
) -> EntityLevel:
    """Turn a declared level into the level a producer actually offers.

    ``"as-input"`` is the only value needing anything: it means the output is
    keyed the way the input was, so it resolves to the first upstream level. A
    passthrough with no upstream resolves to ``"individual"``, which is what
    reading raw tracks gives it -- the only thing a feature with no feature
    inputs can be reading.

    Args:
        emits: What the feature declared.
        upstream: The resolved levels of its inputs, in order.

    Returns:
        A concrete level, never ``"as-input"``.
    """
    if emits == "as-input":
        return upstream[0] if upstream else "individual"
    if emits == "unidentified":
        return "global"
    return emits


@dataclass(frozen=True, slots=True)
class Verdict:
    """Whether a connection is allowed, and why not when it is not.

    Truthy when allowed, so a caller wanting a plain boolean writes
    ``if can_connect(...)``. The reason is there because a greyed-out option a
    user cannot explain is worse than one that is simply absent.
    """

    allowed: bool
    reason: str = ""

    def __bool__(self) -> bool:
        return self.allowed


_ALLOWED: Verdict = Verdict(allowed=True)


def can_connect(producer: ProducerDecl, consumer: ConsumerDecl) -> Verdict:
    """May *producer*'s output be **an** input to *consumer*?

    One wire in isolation: the right sort of thing, an accepted input type, and,
    for a consumer of a track-shaped table, a producer whose output keeps the
    track frame. Whether a *set* of wires into one consumer can be aligned is
    :func:`can_join`, and a canvas drawing the second wire into a join needs both.
    """
    if consumer.takes_no_inputs:
        return Verdict(
            False, f"{consumer.name} takes no pipeline inputs; it reads its own"
        )
    if producer.kind == "op" and not consumer.accepts_tracks:
        return Verdict(
            False,
            f"{producer.name} is an op, so it produces tracks rather than a "
            f"feature output, and {consumer.name} reads feature outputs only; "
            f"put a feature step that reads the tracks between them",
        )
    if producer.kind == "op":
        return Verdict(
            False,
            f"{producer.name} is an op, so it produces tracks rather than a "
            f'feature output; to read its tracks, name "tracks" in the step\'s '
            f'"inputs" and add "tracks": {{"step": "<id of the '
            f'{producer.name} step>"}} to the step, beside "inputs"',
        )
    if producer.kind == "tracks" and not consumer.accepts_tracks:
        return Verdict(False, f"{consumer.name} does not read tracks directly")
    if producer.kind == "feature" and not consumer.accepts_features:
        return Verdict(
            False, f"{consumer.name} reads tracks only, not another feature's output"
        )
    if (
        consumer.requires_track_shape
        and producer.kind == "feature"
        and producer.keeps_track_frame is False
    ):
        reason = (
            f"{consumer.name} reads a track-shaped table, and {producer.name} "
            f"neither passes its input through nor writes {COLUMNS.x_col} and "
            f"{COLUMNS.y_col}"
        )
        return Verdict(False, reason)
    return _ALLOWED


def can_join(producers: Sequence[ProducerDecl], consumer: ConsumerDecl) -> Verdict:
    """May *producers* together be the inputs of *consumer*?

    Where the expensive refusal lives. Two inputs at different concrete entity
    levels share no identity column, so merging them on ``frame`` alone pairs
    every row of one with every row of the other -- a per-frame cartesian
    product that raises nothing and produces a plausible table.

    A consumer that expands individuals takes an individual-level producer
    after a pair-level producer 0, which the merge widens onto the pair rows
    (:func:`~mosaic.core.pipeline.loading.widens`).

    Decided by ``alignment_verdict``, the same rule the merge itself enforces, so
    a chain checked here cannot be refused at run time for a reason this did not
    see. It is name-based, so no data and no dataset are read.
    """
    for producer in producers:
        single = can_connect(producer, consumer)
        if not single:
            return single
    if len(producers) < 2:
        return _ALLOWED
    if consumer.stacks_inputs:
        return _stack_verdict(producers, consumer)
    if consumer.cross_joins:
        return _ALLOWED
    joined = producers
    hint = ""
    if consumer.expands_individuals:
        pairs = columns_for_level(producers[0].level)
        joined = [p for p in producers if not widens(pairs, columns_for_level(p.level))]
        hint = widening_hint(p.level for p in producers)
    verdict = alignment_verdict([columns_for_level(p.level) for p in joined])
    if verdict.compatible:
        return _ALLOWED
    named = ", ".join(f"{p.name} ({p.level})" for p in producers)
    reason = f"{consumer.name} cannot align {named}: {verdict.reason}{hint}"
    return Verdict(False, reason)


def _stack_verdict(
    producers: Sequence[ProducerDecl], consumer: ConsumerDecl
) -> Verdict:
    """May *producers* be stacked by *consumer*?

    A stack unions the entries of its inputs, so the rows must be of one kind:
    inputs at different concrete entity levels would stack an individual-level
    table beneath a pair-level one. No join happens, so shared identity columns
    are not asked for.
    """
    levels = {p.level for p in producers}
    if len(levels) <= 1:
        return _ALLOWED
    named = ", ".join(f"{p.name} ({p.level})" for p in producers)
    return Verdict(
        False,
        f"{consumer.name} stacks its inputs, and {named} are at different entity "
        "levels, so their rows are not alike",
    )


def possible_connections(
    consumer: ConsumerDecl,
    catalog: DeclarationCatalog,
    existing: Sequence[ProducerDecl] = (),
    candidates: Iterable[str] | None = None,
) -> dict[str, Verdict]:
    """What may be wired into *consumer* next, given what is already wired in.

    The question a canvas actually asks, and the reason it takes *existing*: the
    second wire into a join is refusable when the first was not, so an answer
    computed from the consumer alone would offer options that stop being valid
    the moment one is taken.

    Args:
        consumer: The step being wired into.
        catalog: Every declaration this installation knows.
        existing: The producers already feeding *consumer*, resolved.
        candidates: Which names to consider. ``None`` is every declared name.

    Returns:
        One verdict per candidate, keyed by name, so a caller can render the
        refused ones greyed out with their reason rather than hiding them.
    """
    wanted = sorted(catalog.names() if candidates is None else candidates)
    offered: dict[str, ProducerDecl] = {}
    for name in wanted:
        declared = catalog.get(name)
        if declared is not None:
            offered[name] = declared.produces
    verdicts = join_verdicts(consumer, offered, existing)
    return {
        name: verdicts[name]
        if name in verdicts
        else Verdict(False, f"nothing declares {name!r}")
        for name in wanted
    }


def join_verdicts(
    consumer: ConsumerDecl,
    offered: Mapping[str, ProducerDecl],
    existing: Sequence[ProducerDecl] = (),
) -> dict[str, Verdict]:
    """Whether each of *offered* may join *existing* as an input of *consumer*.

    The rule of :func:`possible_connections`, for producers given by the caller.
    It takes every level as known. A recipe's validation, where a level can be
    unknown, uses ``_level_verdict`` in ``validate.py``.

    Args:
        consumer: The step being wired into.
        offered: The producers that may be added, keyed by what names each.
        existing: The producers already feeding *consumer*, resolved.

    Returns:
        One verdict per offered producer, keyed as *offered* is.
    """
    return {
        name: can_join([*existing, producer], consumer)
        for name, producer in offered.items()
    }


def compatible_producers(
    consumer: ConsumerDecl,
    catalog: DeclarationCatalog,
    candidates: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Which steps may feed *consumer* as its only input, sorted.

    The palette listing. For "what may I add to what is already there", use
    :func:`possible_connections`.
    """
    answers = possible_connections(consumer, catalog, candidates=candidates)
    return tuple(name for name, verdict in answers.items() if verdict)


def compatible_consumers(
    producer: ProducerDecl,
    catalog: DeclarationCatalog,
    candidates: Iterable[str] | None = None,
) -> tuple[str, ...]:
    """Which steps may read *producer*'s output, sorted.

    The forward listing, and the exact mirror of :func:`compatible_producers`:
    a producer appears in one iff the consumer appears in the other.
    """
    wanted = sorted(catalog.names() if candidates is None else candidates)
    found: list[str] = []
    for name in wanted:
        declared = catalog.get(name)
        if declared is not None and can_connect(producer, declared.consumes):
            found.append(name)
    return tuple(found)
