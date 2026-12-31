"""``mosaic pipeline``: read a graph, say what it would do, and do it.

Thirteen verbs, and the split between them is the split the library makes.
``catalog`` lists the step types a recipe may run. ``validate`` asks only about
the document and opens no dataset.
``plan`` and ``show`` resolve it against a dataset and write nothing. ``run``
executes it here, in this process, one step after another -- which is what a
notebook or a bare compute node has, and is not a lesser path than a queue.
``run --request`` runs the unfinished steps of a submitted request, one process
per step, and ``--detach`` starts that driver in a new session and returns.

``submit`` and ``status`` are the other half of that last point: ``submit``
records the pipeline against the dataset, assigns every step an attempt id, and
prints the command each step is run by, so a graph can be driven by anything that
starts processes in order -- a shell loop, a job array, a scheduler. ``status``
then says how far that submission got, reading only the attempts' own logs.
``list`` reports a page of the dataset's submissions the same way.
``input-size`` reports how much one step of a submission reads and which of its
entries a plain attempt would compute, largest first, and writes nothing.
``settle`` sizes a step the same way and, when the step needs no work, records
its attempt for a scheduler without starting a job.

``verify`` fits the fitting steps of a finished recipe again in a scratch directory
and compares them with the stored runs (``core/pipeline/verify.py``). It writes
nothing under the dataset.

``score`` is the verb of a held-out protocol (``pipeline_score.py``). It copies
the study, adds held-out data to the copy, refuses when that would move the run
id of any step, and otherwise runs the recipe and its evaluations there.

``retire`` removes the runs that saved recipes' requests wrote, without a
submission (``pipeline_retire.py``). It previews by default and, with
``--apply``, runs the ``retire-recipes`` op in this process.

``--recipe`` takes the same ``@file.json`` / inline-JSON argument every other
JSON option on this CLI takes, so a recipe can be piped in with ``@-``.
"""

from __future__ import annotations

import json
import math
import shlex
import warnings
from collections.abc import Generator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal, NoReturn

import typer
from typer.models import OptionInfo

from mosaic.byte_sizes import format_size
from mosaic.cli._context import (
    after_batches_or_exit,
    definitions_of,
    displayed_reads,
    load_dataset,
)
from mosaic.cli._io import (
    EntriesOption,
    GroupOption,
    AdmissionMarginOption,
    MinFreeMemoryOption,
    ParallelModeOption,
    StepScopeOption,
    TagOption,
    WorkersOption,
    parallel_settings,
    parse_gpu_cards,
    emit_json,
    entries_scope,
    exit_refused,
    fail,
    fail_classified,
    json_file_arg,
    load_json_arg,
    log,
    parse_labels_run_ids,
    parse_pins,
    refuse_unknown_choices,
    resolve_choices,
    stdout_to_stderr,
    with_command_line_scope,
)
from mosaic.core.entry import Entry
from mosaic.core.pipeline.error_kind import ClassifiedError
from mosaic.core.pipeline.graph.status import MAX_WAIT_SECONDS
from mosaic.core.pipeline.ops import ScopeRefused
from mosaic.core.pipeline.refusal import Refusal
from mosaic.core.pipeline.tracks_index import unknown_camera_message
from mosaic.cli._estimate_table import estimate_note, memory_cell, time_cell
from mosaic.cli._render import (
    excluded_entry_lines,
    render_step_type_detail,
    render_table,
)
from mosaic.cli.features.describe import DetailOption
from mosaic.cli.tags import DefinitionsManifestOption
from mosaic.core.pipeline.definitions.scope import definition_scope

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.parallelism import ParallelSettings
    from mosaic.core.pipeline.graph import (
        CleanupPolicy,
        CleanupStatusWire,
        OpenDuplicate,
        Plan,
        PlannedStep,
        Problem,
        Recipe,
        Request,
        RequestStatusWire,
        RequestSummaryWire,
        RetirableRecipeWire,
    )
    from mosaic.core.pipeline.generations import IndexGenerationStale
    from mosaic.core.pipeline.graph.estimates import PlanEstimates
    from mosaic.core.pipeline.graph.input_size import StepInputSizeWire
    from mosaic.core.pipeline.graph.wire import StepEstimateWire
    from mosaic.core.pipeline.refusal import StepRefused
    from mosaic.core.pipeline.verified_view import ReadNotYetVerified
    from mosaic.core.pipeline.verify import VerifyReport

pipeline_app = typer.Typer(
    name="pipeline",
    help="Validate, plan and run a pipeline recipe.",
    no_args_is_help=True,
    add_completion=False,
)

RecipeOption = Annotated[
    str,
    typer.Option(
        "--recipe",
        "-r",
        help=(
            "Recipe as a path to a JSON file, @file.json, @- for stdin, or an "
            "inline JSON object."
        ),
    ),
]
ManifestOption = Annotated[
    Path,
    typer.Option(
        "--manifest", "-m", help="Path to the dataset manifest (dataset.yaml)."
    ),
]
JsonOption = Annotated[bool, typer.Option("--json", help="Emit as a JSON object.")]

DeadlineOption = Annotated[
    float | None,
    typer.Option(
        "--deadline",
        min=0.0,
        help=(
            "Seconds from the start after which a read that still waits for a "
            "generation record, of its index or of a parent's commit, exits 75 "
            "with status not_yet_verified."
        ),
    ),
]
UnverifiedSinceOption = Annotated[
    float | None,
    typer.Option(
        "--unverified-since",
        min=0.0,
        help=(
            "When an earlier run first saw the bytes of --unverified-digest, on this "
            "host's boot clock, as its not_yet_verified report gave it. Requires "
            "--unverified-digest and --boot-id."
        ),
    ),
]
UnverifiedDigestOption = Annotated[
    str | None,
    typer.Option(
        "--unverified-digest",
        help=(
            "The digest the --unverified-since time belongs to, as the "
            "not_yet_verified report gave it. The time counts only for a file that "
            "holds these bytes, and other bytes start their own count. Requires "
            "--unverified-since."
        ),
    ),
]
BootIdOption = Annotated[
    str | None,
    typer.Option(
        "--boot-id",
        help=(
            "The boot the --unverified-since time was read on. A time from another "
            "boot is ignored, and the wait counts from this run's first sight."
        ),
    ),
]

_NOT_YET_VERIFIED_EXIT_CODE: Final = 75
"""The exit status of a sizing verb whose read still waited at its deadline."""

CleanupChoice = Literal["none", "superseded"]

CleanupOption = Annotated[
    CleanupChoice,
    typer.Option(
        "--cleanup",
        help=(
            "'superseded' reports the other runs of the recipe's feature storages, "
            "each removable or kept with its reason; on submit and run they are "
            "removed after every step finished. Needs --expect-plan there."
        ),
    ),
]
KEEP_NEWEST = 1
"""How many runs of each storage a cleanup or a retirement keeps by default."""

MIN_AGE_HOURS = 24.0
"""The age in hours below which a cleanup or a retirement keeps a run by default."""


def keep_newest_option(help_text: str) -> OptionInfo:
    """The ``--keep-newest`` option, with the help a verb gives it."""
    return typer.Option("--keep-newest", min=0, help=help_text)


def min_age_option(help_text: str) -> OptionInfo:
    """The ``--min-age-hours`` option, with the help a verb gives it."""
    return typer.Option("--min-age-hours", min=0, help=help_text)


KeepNewestOption = Annotated[
    int,
    keep_newest_option(
        "With --cleanup, keep this many superseded runs per storage, newest first."
    ),
]
MinAgeOption = Annotated[
    float,
    min_age_option("With --cleanup, keep every run younger than this many hours."),
]

RetireOption = Annotated[
    list[str] | None,
    typer.Option(
        "--retire",
        help=(
            "With --cleanup superseded, also judge the runs that this saved "
            "recipe's requests wrote, in any storage (repeatable; a recipe "
            "digest, which 'pipeline plan --cleanup superseded' lists). It "
            "applies to this plan or submission only: give it to the plan and "
            "again to the submission."
        ),
    ),
]

TracksRunIdOption = Annotated[
    str | None,
    typer.Option(
        "--tracks-run-id",
        help=(
            "The tracks variant that each feature step reading the tracks without "
            "a 'tracks' reference reads, e.g. 'convert-trex.0.2-abc123def0'. "
            "Needed when an entry holds two variants. Recorded on the request a "
            "submission makes: give it to the plan and again to the submission."
        ),
    ),
]

LabelsRunIdOption = Annotated[
    list[str] | None,
    typer.Option(
        "--labels-run-id",
        metavar="KIND=VARIANT",
        help=(
            "The labels variant that each feature step reading this label kind "
            "reads, e.g. 'behavior=convert-labels-boris_aggregated_csv.0.2-"
            "abc123def0' (repeatable, one per kind). Needed when an entry holds "
            "two labeled variants of the kind. A step whose labels reference "
            "names a convert-labels step keeps that step's variant. Recorded on "
            "the request a submission makes: give it to the plan and again to "
            "the submission."
        ),
    ),
]

PinOption = Annotated[
    list[str] | None,
    typer.Option(
        "--pin",
        metavar="STEP=RUN_ID",
        help=(
            "Serve a fitted step from this finished run instead of running it "
            "(repeatable; STEP is a step of the recipe that fits over its "
            "scope, RUN_ID the run of its storage). The steps below it derive "
            "their identity from the run. Recorded on the request a submission "
            "makes: give it to the plan and again to the submission. Not with "
            "--applies-request."
        ),
    ),
]

RefitOption = Annotated[
    list[str] | None,
    typer.Option(
        "--refit",
        metavar="STEP",
        help=(
            "Fit this feature step again under its run id, though its inputs "
            "did not change (repeatable). Each entry it is asked for is then "
            "computed from the new fit. Not for a step that applies a model, "
            "or one given --pin. Recorded on the request a submission makes: "
            "give it to the plan and again to the submission."
        ),
    ),
]

AppliesRequestOption = Annotated[
    str | None,
    typer.Option(
        "--applies-request",
        metavar="REQUEST_ID",
        help=(
            "Reuse the fit of this finished request of the dataset over other "
            "entries. Its fitted steps are pinned to the runs it made, those "
            "steps and the steps they read are locked, and the tracks variant "
            "is its own: leave --tracks-run-id unset, since another variant is "
            "refused. Refused when a locked step differs from that request's "
            "recipe. Recorded on the request a "
            "submission makes: give it to the plan and again to the "
            "submission. Not with --pin."
        ),
    ),
]

AssumeAddedOption = Annotated[
    list[str] | None,
    typer.Option(
        "--assume-added",
        metavar="GROUP",
        help=(
            "Assume this group joins the dataset (repeatable) and note which "
            "steps of the plan would refit and which would only re-score, as "
            "the same scope covers it. It changes nothing else."
        ),
    ),
]

SCOPE_FLAGS_REMEDY = (
    "--entry group:sequence (repeatable). Omit it to cover the whole dataset."
)
"""How to name a scope on this command, appended to a refusal the library wrote.

``check_scope_takes`` answers in ``Scope(...)``, which is right for the library
and for mosaic-api. This command offers one flag and it is spelled ``--entry``.
"""


EstimateOption = Annotated[
    bool,
    typer.Option(
        "--estimate",
        help=(
            "Estimate the rows, memory and time of each step that still computes "
            "something, from its input files and its earlier runs. The table gets "
            "a memory and a time column."
        ),
    ),
]


def recipe_document(argument: str) -> object:
    """Return the JSON document that the ``--recipe`` argument names.

    An argument that does not open with ``{``, ``[`` or ``@`` is the file it
    names, read as ``@file.json`` is, and otherwise inline JSON. Any other is
    read by :func:`load_json_arg`.
    """
    from mosaic.user_paths import user_path

    if argument.lstrip().startswith(("{", "[", "@")):
        return load_json_arg(argument)
    path = user_path(argument)
    try:
        named = path.is_file()
    except OSError:
        # A value too long to be a path, which only inline JSON can be.
        named = False
    if named:
        return json_file_arg(path)
    try:
        return json.loads(argument)
    except json.JSONDecodeError as exc:
        fail(f"--recipe: no file named {argument!r}, and not inline JSON: {exc}")


def recipe_argument(argument: str, *, as_json: bool) -> "Recipe":
    """Parse the ``--recipe`` argument, failing cleanly on a bad document."""
    from mosaic.core.pipeline.graph import RecipeInvalid, read_recipe

    try:
        return read_recipe(recipe_document(argument))
    except RecipeInvalid as exc:
        fail_classified(exc, as_json=as_json)


def _pins_and_apply(
    pin: list[str] | None, applies_request: str | None
) -> tuple[dict[str, str], str | None]:
    """The pins that ``--pin`` gives and the request that ``--applies-request`` names.

    Exits 2 for a malformed pin, a blank request id, or both options, since an
    apply derives its own pins.
    """
    pins = parse_pins(pin)
    if applies_request is not None and not applies_request.strip():
        fail("--applies-request names no request.", code=2)
    if pins and applies_request is not None:
        fail(
            "--pin and --applies-request are both given; an apply derives its pins "
            "from the request it names.",
            code=2,
        )
    return pins, applies_request


def _cleanup_policy(
    cleanup: CleanupChoice, keep_newest: int, min_age_hours: float
) -> CleanupPolicy | None:
    """The policy that ``--cleanup`` and its flags name, ``None`` for no cleanup."""
    from mosaic.core.pipeline.graph import CleanupPolicy

    if cleanup == "none":
        return None
    return CleanupPolicy(keep_newest=keep_newest, min_age_hours=min_age_hours)


def fail_unrunnable(
    error: ClassifiedError, *, as_json: bool, step: str = ""
) -> NoReturn:
    """Report a classified error that stopped a recipe, and exit 1.

    A scope refusal is reported with the flag that answers it.

    Args:
        error: The error, raised while planning, submitting or running a step.
        as_json: Whether ``--json`` was given.
        step: The step that failed, or ``""`` before any step started.
    """
    message = (
        with_command_line_scope(str(error), SCOPE_FLAGS_REMEDY)
        if isinstance(error, ScopeRefused)
        else None
    )
    fail_classified(error, as_json=as_json, message=message, step=step)


def validate_command(
    recipe: RecipeOption,
    manifest: DefinitionsManifestOption = None,
    as_json: JsonOption = False,
) -> None:
    """Check a recipe against the registries.

    Without --manifest it opens no dataset, and a step that names a feature
    definition (def:<name>) is reported, since only a dataset holds one. With
    --manifest the dataset is opened read-only, and its definitions are checked
    from their stored sidecars without importing any.
    """
    from mosaic.core.pipeline.graph import merge_cautions, validation_report

    with definitions_of(manifest):
        report = validation_report(recipe_document(recipe))
    if as_json:
        emit_json(report.model_dump(mode="json"))
        if not report.valid:
            raise typer.Exit(code=1)
        return
    for caution in merge_cautions(report.cautions):
        typer.echo(f"caution: {caution}", err=True)
    if report.unchecked:
        steps = ", ".join(report.unchecked)
        typer.echo(f"Columns not checked for {steps}", err=True)
    if report.valid:
        typer.echo("This recipe is valid.")
        return
    for problem in report.problems:
        typer.echo(str(problem), err=True)
    raise typer.Exit(code=1)


def catalog_command(
    name: Annotated[
        str | None,
        typer.Argument(
            metavar="NAME",
            help="A feature slug, an op kind or 'tracks', to describe that one.",
        ),
    ] = None,
    detail: DetailOption = "fields",
    as_json: JsonOption = False,
) -> None:
    """List the step types a recipe may run, or describe the one NAME names.

    Without NAME, ``--json`` prints the whole catalog with its params schemas.
    With NAME, the step type's facts and a row per params field are printed,
    and ``--detail schema`` adds its params JSON Schema.
    """
    from mosaic.core.pipeline.graph import (
        StepTypeNotFound,
        editor_catalog,
        step_type_detail,
    )

    if name is not None:
        try:
            described = step_type_detail(name, detail=detail)
        except StepTypeNotFound as error:
            fail_classified(error, as_json=as_json)
        if as_json:
            emit_json(described.model_dump(mode="json"))
        else:
            render_step_type_detail(described)
        return
    catalog = editor_catalog()
    if as_json:
        emit_json(catalog.model_dump(mode="json"))
        return
    render_table(
        [
            {
                "name": entry.name,
                "type": entry.type,
                "category": entry.category,
                "resource_class": entry.declaration.resource_class,
                "available": "no" if entry.unavailable else "yes",
            }
            for entry in catalog.entries
        ],
        ["name", "type", "category", "resource_class", "available"],
    )


def plan_command(
    recipe: RecipeOption,
    manifest: ManifestOption,
    entry: EntriesOption = None,
    group: GroupOption = None,
    tag: TagOption = None,
    step_scope: StepScopeOption = None,
    cleanup: CleanupOption = "none",
    keep_newest: KeepNewestOption = KEEP_NEWEST,
    min_age_hours: MinAgeOption = MIN_AGE_HOURS,
    retire: RetireOption = None,
    assume_added: AssumeAddedOption = None,
    tracks_run_id: TracksRunIdOption = None,
    labels_run_id: LabelsRunIdOption = None,
    pin: PinOption = None,
    refit: RefitOption = None,
    applies_request: AppliesRequestOption = None,
    estimate: EstimateOption = False,
    as_json: JsonOption = False,
) -> None:
    """Resolve a recipe against a dataset: identities, coverage, what is left.

    Exits 1 when the dataset refuses the recipe. Under ``--json`` the plan is
    printed with its problems. A ``schema_family_mismatch`` or
    ``variant_ambiguous`` refusal prints the error envelope with its reason
    instead of the plan, and also exits 1. The running requests of any recipe
    that compute a run of the plan, and the orphaned requests of this recipe
    over an overlapping scope, are listed with it. ``--tracks-run-id`` names the
    tracks variant that the steps reading the tracks read, which an entry of two
    variants requires.
    ``--labels-run-id KIND=VARIANT`` names the labels variant of a kind that the
    steps reading it read. ``--pin`` serves a
    fitted step from a finished run, and ``--applies-request`` reuses the fit of
    a finished request; the steps it locks are listed with the plan.
    ``--refit`` fits a step again over its whole target, named below the table.
    ``--step-scope`` narrows one step, as a train/test split narrows the fit
    to the training groups and the scoring to the test groups. A recipe step's
    ``scope`` does the same without a flag. ``pipeline submit``, ``run``,
    ``verify`` and ``score`` print none of the cautions on step scopes. Plan
    first. ``--tag
    NAME=VALUE`` selects the entries holding a sequence tag, from the latest
    revision of the dataset's tag table, and plans the same runs as naming
    those entries with ``--entry``.
    ``--cleanup superseded`` also reports the superseded runs of the recipe's
    feature storages, and the fingerprint then covers the ones removable. It
    also lists the saved recipes whose requests wrote runs, and ``--retire
    <digest>`` judges the runs of one of them too, in any storage.
    ``--assume-added GROUP`` notes which steps would refit, and which would
    only re-score, if that group joined the dataset. ``--estimate`` adds what
    each step that still computes something is expected to cost, and a caution
    for one that would probably be refused for lack of memory on this machine.
    It writes nothing.
    """
    from mosaic.core.pipeline.graph import (
        RecipeRefused,
        assume_added_cautions,
        plan_estimates,
        plan_wire,
        plan_open_requests,
        plan_with_cleanup,
        retirable_recipes,
    )
    from mosaic.core.pipeline.index import feature_run_root
    from mosaic.core.scope import Scope

    ds = load_dataset(manifest, read_only=True)
    parsed = recipe_argument(recipe, as_json=as_json)
    chosen = resolve_choices(
        ds, entries_scope(entry, group, tags=tag), step_scope, as_json=as_json
    )
    scope = chosen.scope
    refuse_unknown_choices(
        ds, chosen, parsed, as_json=as_json, assumed_groups=assume_added or ()
    )
    step_scopes = chosen.step_scopes
    tag_revision = chosen.tag_revision
    pins, applies_request_id = _pins_and_apply(pin, applies_request)
    labels_run_ids = parse_labels_run_ids(labels_run_id)
    with definition_scope(ds, load=False):
        try:
            with stdout_to_stderr():
                plan = plan_with_cleanup(
                    ds,
                    parsed,
                    cleanup=_cleanup_policy(cleanup, keep_newest, min_age_hours),
                    scope=scope,
                    step_scopes=step_scopes,
                    retire=retire or (),
                    tracks_run_id=tracks_run_id,
                    labels_run_ids=labels_run_ids,
                    tag_revision=tag_revision,
                    pins=pins or None,
                    refit=refit or (),
                    applies_request_id=applies_request_id,
                )
        except RecipeRefused as refusal:
            if as_json:
                with stdout_to_stderr():
                    estimates = plan_estimates(ds, refusal.plan) if estimate else None
                wire = plan_wire(refusal.plan, estimates=estimates)
                emit_json(wire.model_dump(mode="json"))
                raise typer.Exit(code=1) from refusal
            fail(str(refusal))
        except ClassifiedError as error:
            fail_unrunnable(error, as_json=as_json)
        unended = plan_open_requests(
            ds.base_dir, plan, Scope() if scope is None else scope
        )
        retirable, omitted = (
            retirable_recipes(
                ds.base_dir,
                exclude_digest=plan.recipe_digest,
                present=lambda storage, run_id: feature_run_root(
                    ds, storage, run_id
                ).is_dir(),
            )
            if plan.cleanup is not None
            else ((), 0)
        )
        with stdout_to_stderr():
            estimates = plan_estimates(ds, plan) if estimate else None
        _emit_plan(
            plan,
            estimates=estimates,
            open_requests=unended,
            retirable=retirable,
            retirable_omitted=omitted,
            extra_cautions=assume_added_cautions(
                parsed, plan, assume_added or (), scope=scope
            ),
            as_json=as_json,
        )


AtolOption = Annotated[
    float,
    typer.Option(
        "--atol",
        min=0,
        help=(
            "How far a tolerant feature's new fit may sit from the stored one, "
            "per value. Only a feature that trains a network is tolerant (it has "
            "an n_threads param, or a device other than cpu). Every other "
            "feature must match exactly."
        ),
    ),
]
ScratchOption = Annotated[
    Path | None,
    typer.Option(
        "--scratch",
        help=(
            "Where the new fits go, outside the dataset. It must be absent or "
            "empty, and is kept afterwards. Without it a temporary directory is "
            "used and removed."
        ),
    ),
]
VerifyStepOption = Annotated[
    list[str] | None,
    typer.Option(
        "--step",
        help=(
            "A step id to verify (repeatable). The id of a step planned once per "
            "camera verifies every camera, and `<step>@<camera>` one. Every other "
            "step is skipped. Unset verifies every step that can be."
        ),
    ),
]
VerifyThreadsOption = Annotated[
    int,
    typer.Option(
        "--n-threads",
        min=1,
        help=(
            "The thread count a feature with an n_threads param is fitted with, "
            "and the most threads any BLAS or OpenMP library uses while a step is "
            "fitted. It is outside the run id."
        ),
    ),
]


def verify_command(
    recipe: RecipeOption,
    manifest: ManifestOption,
    entry: EntriesOption = None,
    group: GroupOption = None,
    tag: TagOption = None,
    step_scope: StepScopeOption = None,
    atol: AtolOption = 1e-5,
    scratch: ScratchOption = None,
    n_threads: VerifyThreadsOption = 1,
    step: VerifyStepOption = None,
    as_json: JsonOption = False,
) -> None:
    """Fit a finished recipe's fitting steps again and compare them with the stored runs.

    Plans the recipe as 'pipeline plan' does (same --entry, --group, --tag and
    --step-scope). Each step whose feature fits and whose run is complete is
    fitted again into a scratch directory, never into the dataset, and then:
    its stored per-entry outputs are compared with the same entries applied
    from the new fit (largest absolute difference, and for prob_* columns the
    share of rows keeping their most probable class), and so are the files the
    fit saves. Each evaluation step (evaluate-labels) is scored again, on the
    predictions of the new fit where its input was just verified, and its
    metrics.json is compared with the stored one. Exits 0 when everything is
    within tolerance and 1 otherwise, with --json giving every difference. It
    also exits 1 when no step was compared (a recipe never run, a --step-scope the
    run did not use, or a recipe scope whose roles or tags changed since the
    run).

    The tolerance is a decision, not a default to loosen. Most features are
    deterministic and must match exactly. A feature that trains a network
    (sequence-classifier, lightning-action) matches exactly on CPU at the same
    thread count, with n_threads fixed at 1 here unless --n-threads says
    otherwise. Across thread counts on Linux its probabilities move (mean
    about 7e-3, about 99% of rows keep their argmax), and across a GPU and a
    CPU they move more. A tolerant feature is held to --atol (1e-5) and an
    evaluation of its predictions inherits it. To verify a run that was fitted
    at another thread count or on a GPU, raise --atol and read the argmax
    agreement. The dataset is opened read-only and nothing is written under it.

    --step (repeatable) verifies only the steps named and skips the rest. An
    evaluation named without the fit it scores reads the stored predictions.
    """
    from mosaic.core.pipeline.graph import RecipeRefused, plan_pipeline
    from mosaic.core.pipeline.verify import (
        ScratchRefused,
        UnknownStepsNamed,
        verify_plan,
    )

    ds = load_dataset(manifest, read_only=True)
    parsed = recipe_argument(recipe, as_json=as_json)
    chosen = resolve_choices(
        ds, entries_scope(entry, group, tags=tag), step_scope, as_json=as_json
    )
    scope = chosen.scope
    step_scopes = chosen.step_scopes
    tag_revision = chosen.tag_revision
    try:
        with stdout_to_stderr():
            plan = plan_pipeline(
                ds,
                parsed,
                scope=scope,
                step_scopes=step_scopes,
                tag_revision=tag_revision,
                refuse=True,
            )
    except RecipeRefused as refusal:
        if as_json:
            from mosaic.core.pipeline.graph import plan_wire

            emit_json(plan_wire(refusal.plan).model_dump(mode="json"))
            raise typer.Exit(code=1) from refusal
        fail(str(refusal))
    except ClassifiedError as error:
        fail_unrunnable(error, as_json=as_json)
    _warn_left_out(plan.unknown_camera)
    try:
        with stdout_to_stderr():
            report = verify_plan(
                ds, plan, atol=atol, n_threads=n_threads, scratch=scratch, steps=step
            )
    except (ScratchRefused, UnknownStepsNamed) as refusal:
        fail(str(refusal))
    if as_json:
        emit_json(report.model_dump(mode="json"))
    else:
        _emit_verify(report)
    if not report.ok:
        raise typer.Exit(code=1)


def _emit_verify(report: "VerifyReport") -> None:
    """Render a verification as a table with the differences listed below it."""

    def number(value: float | None, pattern: str = "{:.3g}") -> str:
        return "-" if value is None else pattern.format(value)

    rows = [
        {
            "step": step.step,
            "runs": step.runs,
            "role": step.role,
            "status": step.status,
            "tolerance": f"{step.tolerance:g}",
            "max_abs_diff": number(step.max_abs_diff),
            "argmax": number(step.argmax_agreement, "{:.4f}"),
            "entries": step.entries_checked,
            "note": step.reason,
        }
        for step in report.steps
    ]
    render_table(
        rows,
        [
            "step",
            "runs",
            "role",
            "status",
            "tolerance",
            "max_abs_diff",
            "argmax",
            "entries",
            "note",
        ],
    )
    for step in report.steps:
        for entry in step.entries:
            if entry.status == "differs":
                typer.echo(
                    f"{step.step}: {entry.group}/{entry.sequence} differs "
                    f"(max {number(entry.max_abs_diff)}) {entry.detail}".rstrip(),
                    err=True,
                )
        for state in step.state:
            if state.status == "differs":
                typer.echo(
                    f"{step.step}: {state.file} differs "
                    f"(max {number(state.max_abs_diff)}) {state.detail}".rstrip(),
                    err=True,
                )
    differing = sum(1 for step in report.steps if step.status == "differs")
    raised = sum(1 for step in report.steps if step.status == "error")
    causes = [
        f"{count} step(s) {what}"
        for count, what in (
            (differing, "differ"),
            (report.unfinished, "have no complete run"),
            (raised, "raised"),
        )
        if count
    ]
    if report.verified == 0:
        outcome = "nothing was compared, so nothing is verified" + (
            f" ({'; '.join(causes)})." if causes else "."
        )
    elif report.ok:
        outcome = "all within tolerance."
    else:
        outcome = "; ".join(causes) + "."
    typer.echo(f"verified {report.verified} step(s): {outcome}", err=not report.ok)


DiagramOption = Annotated[
    Path | None,
    typer.Option(
        "--diagram",
        help=(
            "Also draw the recipe to this image file (.png, or .pdf for vector "
            "graphics): steps as an indented tree, feature steps named by slug "
            "and ops by kind."
        ),
    ),
]


def show_command(
    recipe: RecipeOption,
    as_json: JsonOption = False,
    diagram: DiagramOption = None,
) -> None:
    """Print a recipe's steps and the references between them. No dataset."""
    from mosaic.core.pipeline.graph import edges, recipe_digest, topological_order

    parsed = recipe_argument(recipe, as_json=as_json)
    ordered = topological_order(parsed)
    wires = edges(parsed)
    if diagram is not None:
        _draw_recipe(parsed, diagram)
    if as_json:
        document: dict[str, object] = {
            "name": parsed.name,
            "digest": recipe_digest(parsed),
            "steps": [
                {"id": step.id, "type": step.type, "runs": _runs(step)}
                for step in ordered
            ],
            "edges": [
                {
                    "producer": wire.producer,
                    "consumer": wire.consumer,
                    "site": wire.site,
                    "where": wire.where,
                }
                for wire in wires
            ],
        }
        if diagram is not None:
            document["diagram"] = str(diagram)
        emit_json(document)
        return
    typer.echo(f"{parsed.name or '(unnamed)'}  {recipe_digest(parsed)}")
    render_table(
        [
            {
                "step": step.id,
                "type": step.type,
                "runs": _runs(step),
                "reads": ", ".join(
                    wire.producer for wire in wires if wire.consumer == step.id
                ),
            }
            for step in ordered
        ],
        ["step", "type", "runs", "reads"],
    )


def _draw_recipe(recipe: "Recipe", path: Path) -> None:
    """Draw *recipe* to *path*, exiting 2 when its directory does not exist."""
    from mosaic.core.pipeline.viz import show_recipe_diagram

    if not path.parent.is_dir():
        fail(f"--diagram {path}: the directory {path.parent} does not exist.", code=2)
    _ = show_recipe_diagram(recipe, save_path=path, title=recipe.name or None)
    log(f"wrote the recipe diagram to {path}")


def _failed_attempt(
    base_dir: Path, request: Request | None, error: ClassifiedError
) -> tuple[str, str]:
    """Return the step of *request* that raised *error*, and its attempt.

    An error that names its step names the attempt too, because the request
    assigned every step one. A refused step can be refused after its attempt
    finished, when the run finds coverage did not move. An error raised inside an
    attempt, such as a tracker's refusal of a codec or a missing optional
    dependency, does not name its step, and neither does a refusal of the saved
    recipe, which can follow the failure of another step. Its attempt is the first
    failed one whose run-log records the error's message, whole or cut at its end.
    Both are empty when neither answers, as for an error raised before any step
    started.
    """
    from mosaic.core.pipeline.graph import request_rollup
    from mosaic.runlog import error_fields, record_text

    named = error.error_step() or ""
    if request is None:
        return named, ""
    if named:
        return named, request.step_executions.get(named, "")
    for attempt in request_rollup(base_dir, request).steps:
        message = record_text(error_fields(attempt.error_json) or {}, "message")
        if message and str(error).startswith(message):
            return attempt.step_id, attempt.execution_id
    return "", ""


def _left_out_payload(
    unread: Mapping[Entry, tuple[str, ...]],
) -> list[dict[str, object]]:
    """The ``unknown_camera`` list of a payload."""
    from mosaic.core.pipeline.graph.serialize import unknown_camera_wire

    return [each.model_dump(mode="json") for each in unknown_camera_wire(unread)]


def _warn_left_out(unread: Mapping[Entry, tuple[str, ...]]) -> None:
    """Say once on stderr why the tracks of the entries of *unread* are not read."""
    if unread:
        log(f"warning: {unknown_camera_message(unread)}")


@contextmanager
def _without_repeating(
    unread: Mapping[Entry, tuple[str, ...]],
) -> Generator[None]:
    """Keep the steps run here from warning again of what :func:`_warn_left_out` said."""
    if not unread:
        yield
        return
    from mosaic.core.pipeline.tracks_index import UnknownCameraWarning

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UnknownCameraWarning)
        yield


def _warn_duplicates(duplicates: tuple[OpenDuplicate, ...]) -> None:
    """Warn on stderr about the open requests that compute runs of a submission."""
    from mosaic.core.pipeline.graph.store import open_requests_sentence

    if not duplicates:
        return
    warning = (
        f"warning: {open_requests_sentence(duplicates)}. Running both computes "
        f"those runs twice at once."
    )
    log(warning)


def run_command(
    manifest: ManifestOption,
    recipe: Annotated[
        str | None,
        typer.Option(
            "--recipe",
            "-r",
            help=(
                "Recipe to submit and run, as @file.json, @- for stdin, or an "
                "inline JSON object."
            ),
        ),
    ] = None,
    request_id: Annotated[
        str | None,
        typer.Option(
            "--request",
            help=(
                "Run the unfinished steps of this submitted request, each as its "
                "own process, instead of submitting --recipe. Running it again "
                "resumes it."
            ),
        ),
    ] = None,
    detach: Annotated[
        bool,
        typer.Option(
            "--detach",
            help=(
                "With --request, start the driver in a new session, print its pid "
                "and return. The driver and its steps append their output to the "
                "request's log under .mosaic/drivers/."
            ),
        ),
    ] = False,
    entry: EntriesOption = None,
    group: GroupOption = None,
    tag: TagOption = None,
    step_scope: StepScopeOption = None,
    allow_partial: Annotated[
        bool,
        typer.Option(
            "--allow-partial",
            help=(
                "Proceed when a step would run over less than it was planned "
                "for, or when it produces nothing new."
            ),
        ),
    ] = False,
    owner: Annotated[
        str, typer.Option("--owner", help="Recorded on each attempt.")
    ] = "",
    cleanup: CleanupOption = "none",
    keep_newest: KeepNewestOption = KEEP_NEWEST,
    min_age_hours: MinAgeOption = MIN_AGE_HOURS,
    retire: RetireOption = None,
    tracks_run_id: TracksRunIdOption = None,
    labels_run_id: LabelsRunIdOption = None,
    pin: PinOption = None,
    refit: RefitOption = None,
    applies_request: AppliesRequestOption = None,
    expect_plan: Annotated[
        str | None,
        typer.Option(
            "--expect-plan",
            help=(
                "With --recipe, the fingerprint that 'mosaic pipeline plan' "
                "printed. Refuses the run, writing nothing, when the plan has "
                "changed since. Required with --cleanup."
            ),
        ),
    ] = None,
    workers: WorkersOption = None,
    parallel_mode: ParallelModeOption = None,
    min_free_memory_fraction: MinFreeMemoryOption = 0.0,
    admission_margin: AdmissionMarginOption = 0.0,
    gpu_cards: Annotated[
        str | None,
        typer.Option(
            "--gpu-cards",
            help=(
                "With --request, the cards its GPU steps may lease, as one "
                "comma-separated value of nvidia-smi indexes (PCI bus order) or "
                "UUIDs among the visible cards, such as 0,1. Without it every "
                "visible card is leased."
            ),
        ),
    ] = None,
    as_json: JsonOption = False,
) -> None:
    """Run every step of a recipe here, in order, skipping what is already done.

    An open request, of any recipe, that computes a run of the plan is reported
    on stderr. With ``--request`` the steps of a submitted request run instead, and
    the command exits 1 when the request failed. Either way it exits 130 when the
    run was cancelled, by SIGTERM, SIGINT or ``mosaic cancel``.

    With ``--cleanup superseded --expect-plan`` the runs that plan found
    removable are removed once every step has finished, and the command exits 1
    when that cleanup failed. ``--retire <digest>`` adds the runs that a saved
    recipe's requests wrote, in any storage, to what that plan reviewed.
    ``--request`` runs the cleanup its request recorded.

    ``--tag NAME=VALUE`` runs over the entries holding a sequence tag, from the
    latest revision of the dataset's tag table. The request records those
    entries and the revision read.

    ``--refit STEP`` fits a feature step again under its run id, once, and
    computes each of its entries from the new fit. The request records it.

    ``--workers`` computes several entries of each parallelizable step at once.
    It belongs to the machine and changes neither a run's identity nor its
    outputs, so ``--request`` accepts it where it rejects the options above.
    Memory grows with the worker count, most steeply with ``--parallel-mode
    process``.

    A step on a GPU lane of a ``--request`` run takes one card of the host for as
    long as it runs, and waits while every card is held. A step whose run, and
    the runs of all its upstream steps, were complete when the request was
    submitted takes none. ``--gpu-cards`` limits the cards the driver may take.
    It belongs to the machine like ``--workers``, and a card the host does not
    show ends the command before any step runs. A run of ``--recipe`` takes no
    card.
    """
    from mosaic.core.pipeline.graph import (
        request_status_wire,
        run_pipeline,
        submit_request,
    )
    from mosaic.core.pipeline.job import Cancelled, CancelToken, install_signal_handler

    parallel = parallel_settings(
        workers, parallel_mode, min_free_memory_fraction, admission_margin
    )
    if request_id is not None:
        if recipe is not None:
            fail("Provide exactly one of --recipe or --request.")
        if (
            entry
            or group
            or tag
            or step_scope
            or allow_partial
            or owner
            or cleanup != "none"
            or retire
            or tracks_run_id is not None
            or labels_run_id
            or pin
            or refit
            or applies_request is not None
            or expect_plan is not None
        ):
            fail(
                "--entry, --group, --tag, --step-scope, --allow-partial, --owner, "
                "--cleanup, --retire, --tracks-run-id, --labels-run-id, --pin, "
                "--refit, --applies-request and --expect-plan are recorded on a "
                "request at submit, and are not used with --request."
            )
        _run_request(
            manifest,
            request_id,
            detach=detach,
            as_json=as_json,
            parallel=parallel,
            gpu_cards=parse_gpu_cards(gpu_cards),
        )
        return
    if recipe is None:
        fail("Provide exactly one of --recipe or --request.")
    if gpu_cards is not None:
        fail(
            "--gpu-cards is used with --request. A --recipe run happens in this "
            "process and takes no card."
        )
    if detach:
        fail("--detach is used with --request. Submit the recipe first.")
    ds = load_dataset(manifest)
    parsed = recipe_argument(recipe, as_json=as_json)
    chosen = resolve_choices(
        ds, entries_scope(entry, group, tags=tag), step_scope, as_json=as_json
    )
    scope = chosen.scope
    refuse_unknown_choices(ds, chosen, parsed, as_json=as_json)
    step_scopes = chosen.step_scopes
    tag_revision = chosen.tag_revision
    pins, applies_request_id = _pins_and_apply(pin, applies_request)
    labels_run_ids = parse_labels_run_ids(labels_run_id)
    with definition_scope(ds, load=False):
        submitted: Request | None = None
        token = CancelToken()
        install_signal_handler(token)
        try:
            with stdout_to_stderr():
                # Submitted here instead of inside run_pipeline. A refusal raised by
                # one step can then be traced to that step's attempt.
                recorded = submit_request(
                    ds,
                    parsed,
                    scope=scope,
                    allow_partial=allow_partial,
                    owner=owner,
                    step_scopes=step_scopes,
                    selections=chosen.selections,
                    expect_plan=expect_plan,
                    cleanup=_cleanup_policy(cleanup, keep_newest, min_age_hours),
                    retire=retire or (),
                    tracks_run_id=tracks_run_id,
                    labels_run_ids=labels_run_ids,
                    tag_revision=tag_revision,
                    pins=pins or None,
                    refit=refit or (),
                    applies_request_id=applies_request_id,
                )
                submitted = recorded.request
                _warn_duplicates(recorded.duplicates)
                unread = recorded.plan.unknown_camera
                _warn_left_out(unread)
                with _without_repeating(unread):
                    done = run_pipeline(
                        ds,
                        parsed,
                        request=submitted,
                        owner=owner,
                        cancel_token=token,
                        parallel=parallel,
                    )
        except Cancelled:
            if submitted is not None:
                report = request_status_wire(ds.base_dir, submitted)
                if as_json:
                    emit_json(report.model_dump(mode="json"))
                else:
                    _render_request_status(report)
            raise typer.Exit(code=130) from None
        except Refusal as refusal:
            # A step's own refusal, or one raised inside a step's attempt, such as a
            # tracker's refusal of a codec. The run raises the first one after the
            # steps on other branches have run, or at once one that every step meets.
            step_id, execution_id = _failed_attempt(ds.base_dir, submitted, refusal)
            exit_refused(execution_id, refusal, step_id=step_id, as_json=as_json)
        except ClassifiedError as error:
            step_id, _ = _failed_attempt(ds.base_dir, submitted, error)
            fail_unrunnable(error, as_json=as_json, step=step_id)

        rows = [
            {
                "step": outcome.step_id,
                "type": outcome.kind,
                "run_id": outcome.run_id,
                "state": outcome.state,
            }
            for outcome in done.outcomes
        ]
        report = request_status_wire(ds.base_dir, submitted)
        removal = report.cleanup
        if as_json:
            emit_json(
                {
                    "request_id": done.request_id,
                    "cleanup": None
                    if removal is None
                    else removal.model_dump(mode="json"),
                    "partial": _partial_steps(report),
                    "recipe_digest": done.recipe_digest,
                    "scope": sorted(list(pair) for pair in done.scope),
                    "unknown_camera": _left_out_payload(unread),
                    "steps": [
                        {
                            **row,
                            "planned_run_id": outcome.planned_run_id,
                            "execution_id": outcome.execution_id,
                            "covered": outcome.covered,
                            "target": outcome.target,
                        }
                        for row, outcome in zip(rows, done.outcomes, strict=True)
                    ],
                }
            )
            _exit_on_failed_cleanup(done.cleanup_status)
            return
        render_table(rows, ["step", "type", "run_id", "state"])
        if removal is not None:
            render_cleanup_status(removal)
        for outcome in done.outcomes:
            if outcome.diverged:
                # The plan is a preview. A step that recorded a different identifier
                # than the plan resolved shows that the plan diverged from execution,
                # most often because a scope changed after planning.
                log(
                    f"note: step {outcome.step_id!r} recorded {outcome.run_id}, "
                    f"where the plan resolved {outcome.planned_run_id}"
                )
        _exit_on_failed_cleanup(done.cleanup_status)


def _exit_on_failed_cleanup(status: str) -> None:
    """Exit 1 when the request's cleanup failed, after its report was printed."""
    if status == "failed":
        raise typer.Exit(code=1)


def _left_out_to_drive(
    ds: Dataset, request: Request
) -> Mapping[Entry, tuple[str, ...]]:
    """What driving *request* reports as left out, nothing once it has ended."""
    from mosaic.core.pipeline.graph.request import request_unknown_camera
    from mosaic.core.pipeline.graph.rollup import request_rollup

    if request_rollup(ds.base_dir, request).is_terminal:
        return {}
    return request_unknown_camera(ds, request)


def _run_request(
    manifest: Path,
    request_id: str,
    *,
    detach: bool,
    as_json: bool,
    parallel: ParallelSettings | None,
    gpu_cards: tuple[str, ...] | None,
) -> None:
    """Drive one submitted request here, or start its driver in a new session.

    Args:
        manifest: The dataset's manifest.
        request_id: The submitted request.
        detach: Whether to start the driver in a new session and return.
        as_json: Whether ``--json`` was given.
        parallel: The ``--workers`` settings, or ``None``.
        gpu_cards: The ``--gpu-cards`` names, or ``None`` to allow every visible
            card. A detached run checks them here, since the driver would only
            log the refusal.
    """
    from mosaic.core.pipeline.graph import (
        load_request,
        request_status_wire,
        run_request,
        start_detached_driver,
    )
    from mosaic.core.pipeline.gpu_lease import leasable_cards
    from mosaic.core.pipeline.job import CancelToken, install_signal_handler

    ds = load_dataset(manifest)
    with definition_scope(ds, load=False):
        try:
            request = load_request(ds.base_dir, request_id)
        except FileNotFoundError as exc:
            fail(str(exc))
        if detach:
            try:
                if gpu_cards is not None:
                    _ = leasable_cards(gpu_cards)
                unread = _left_out_to_drive(ds, request)
                _warn_left_out(unread)
                driver = start_detached_driver(
                    ds, request, parallel=parallel, gpu_cards=gpu_cards
                )
            except Refusal as refusal:
                exit_refused("", refusal, as_json=as_json)
            except ClassifiedError as error:
                fail_unrunnable(error, as_json=as_json, step=error.error_step() or "")
            if as_json:
                emit_json(
                    {
                        "request_id": driver.request_id,
                        "driver_pid": driver.pid,
                        "log_path": str(driver.log_path),
                        "unknown_camera": _left_out_payload(unread),
                    }
                )
            else:
                log(
                    f"[mosaic] request {driver.request_id} is driven by pid "
                    f"{driver.pid}; its output is appended to {driver.log_path}"
                )
            return
        token = CancelToken()
        install_signal_handler(token)
        try:
            with stdout_to_stderr():
                unread = _left_out_to_drive(ds, request)
                _warn_left_out(unread)
                done = run_request(
                    ds,
                    request,
                    cancel_token=token,
                    parallel=parallel,
                    gpu_cards=gpu_cards,
                )
        except Refusal as refusal:
            exit_refused("", refusal, as_json=as_json)
        except ClassifiedError as error:
            fail_unrunnable(error, as_json=as_json, step=error.error_step() or "")
        report = request_status_wire(ds.base_dir, request)
        if as_json:
            emit_json(
                {
                    "request_id": done.request_id,
                    "status": report.status,
                    "verdict": report.verdict,
                    "ran": list(done.ran),
                    "partial": _partial_steps(report),
                    "skipped": list(done.skipped),
                    "cancelled": list(done.cancelled),
                    "blocked": list(done.blocked),
                    "log_path": str(done.log_path),
                    "unknown_camera": _left_out_payload(unread),
                    "cleanup": None
                    if report.cleanup is None
                    else report.cleanup.model_dump(mode="json"),
                }
            )
        else:
            _render_request_status(report)
            log(f"note: the steps' output is in {done.log_path}")
        if done.status == "failed" or done.cleanup_status == "failed":
            raise typer.Exit(code=1)
        if done.status == "cancelled":
            raise typer.Exit(code=130)


def submit_command(
    recipe: RecipeOption,
    manifest: ManifestOption,
    entry: EntriesOption = None,
    group: GroupOption = None,
    tag: TagOption = None,
    step_scope: StepScopeOption = None,
    allow_partial: Annotated[
        bool,
        typer.Option(
            "--allow-partial",
            help="Let a step proceed when it would run over less than planned.",
        ),
    ] = False,
    max_concurrent_steps: Annotated[
        int | None,
        typer.Option(
            "--max-concurrent-steps",
            help="How many of this request's steps may run at once. Advisory here.",
        ),
    ] = None,
    owner: Annotated[
        str, typer.Option("--owner", help="Recorded on the request and its attempts.")
    ] = "",
    expect_plan: Annotated[
        str | None,
        typer.Option(
            "--expect-plan",
            help=(
                "The fingerprint that 'mosaic pipeline plan' printed. Refuses the "
                "submission, writing nothing, when the plan has changed since."
            ),
        ),
    ] = None,
    refuse_duplicates: Annotated[
        bool,
        typer.Option(
            "--refuse-duplicates",
            help=(
                "Refuse the submission, writing nothing, while a request that "
                "computes one of its runs, of any recipe, has not ended. A "
                "submitted request whose steps were never run has not ended."
            ),
        ),
    ] = False,
    cleanup: CleanupOption = "none",
    keep_newest: KeepNewestOption = KEEP_NEWEST,
    min_age_hours: MinAgeOption = MIN_AGE_HOURS,
    retire: RetireOption = None,
    tracks_run_id: TracksRunIdOption = None,
    labels_run_id: LabelsRunIdOption = None,
    pin: PinOption = None,
    refit: RefitOption = None,
    applies_request: AppliesRequestOption = None,
    as_json: JsonOption = False,
) -> None:
    """Record a submission of a recipe, and print the command for every step.

    Writes the recipe and a request beside it into the dataset, assigns one
    attempt id per step, and pins the version every step's producer declares.
    Nothing is executed: the printed commands are, and any driver that can run
    them in dependency order will run the graph correctly.

    An open request, of any recipe, that computes a run of the plan is reported
    on stderr and under ``duplicates`` with the steps whose runs it shares, or
    refuses the submission with ``--refuse-duplicates``.

    ``--labels-run-id KIND=VARIANT`` names the labels variant that the steps
    reading that kind read, which an entry of two labeled variants requires.

    ``--pin STEP=RUN_ID`` serves a fitted step from a finished run, and
    ``--applies-request RID`` reuses the fit of a finished request over other
    entries. The request records the pins and the apply. ``--refit STEP``
    fits a feature step again under its run id, once, and the request records
    it: give it to the plan whose fingerprint ``--expect-plan`` names.

    ``--tag NAME=VALUE`` submits over the entries holding a sequence tag, from
    the latest revision of the dataset's tag table. The request records those
    entries and the revision read, so a revision written later leaves its runs
    unchanged.

    ``--cleanup superseded`` records the runs that the plan reviewed under
    ``--expect-plan`` found removable, and whatever runs the request removes
    them after every step has finished. ``--retire <digest>`` adds the runs that
    a saved recipe's requests wrote, in any storage, and the plan reviewed must
    have been planned with the same digests. A queue that dispatches the steps
    itself runs no cleanup: ``pipeline run --request`` does.
    """
    from mosaic.core.pipeline.graph import plan_fingerprint, step_argv, submit_request

    ds = load_dataset(manifest)
    parsed = recipe_argument(recipe, as_json=as_json)
    chosen = resolve_choices(
        ds, entries_scope(entry, group, tags=tag), step_scope, as_json=as_json
    )
    scope = chosen.scope
    refuse_unknown_choices(ds, chosen, parsed, as_json=as_json)
    step_scopes = chosen.step_scopes
    tag_revision = chosen.tag_revision
    pins, applies_request_id = _pins_and_apply(pin, applies_request)
    labels_run_ids = parse_labels_run_ids(labels_run_id)
    try:
        with stdout_to_stderr():
            submitted = submit_request(
                ds,
                parsed,
                scope=scope,
                allow_partial=allow_partial,
                max_concurrent_steps=max_concurrent_steps,
                owner=owner,
                expect_plan=expect_plan,
                refuse_duplicates=refuse_duplicates,
                step_scopes=step_scopes,
                selections=chosen.selections,
                cleanup=_cleanup_policy(cleanup, keep_newest, min_age_hours),
                retire=retire or (),
                tracks_run_id=tracks_run_id,
                labels_run_ids=labels_run_ids,
                tag_revision=tag_revision,
                pins=pins or None,
                refit=refit or (),
                applies_request_id=applies_request_id,
            )
    except ClassifiedError as error:
        fail_unrunnable(error, as_json=as_json)
    request = submitted.request
    _warn_duplicates(submitted.duplicates)
    _warn_left_out(submitted.plan.unknown_camera)
    steps = [
        {
            "step": planned.step_id,
            "type": planned.kind,
            "runs": planned.runs,
            "execution_id": request.execution_of(planned.step_id),
            "lane": planned.lane,
            "run_id": planned.run_id or "-",
            "status": planned.status,
            "parents": list(planned.parents),
            "depends_on": [request.execution_of(parent) for parent in planned.parents],
            "argv": step_argv(ds.manifest_path, request, planned.step_id),
        }
        for planned in submitted.plan.steps
    ]
    if as_json:
        emit_json(
            {
                "request_id": request.request_id,
                "recipe_digest": request.recipe_digest,
                "plan_fingerprint": plan_fingerprint(submitted.plan),
                "recipe_path": str(submitted.recipe_path),
                "request_path": str(submitted.request_path),
                "allow_partial": request.allow_partial,
                "max_concurrent_steps": request.max_concurrent_steps,
                "unknown_camera": _left_out_payload(submitted.plan.unknown_camera),
                "scope": sorted(list(pair) for pair in submitted.plan.scope),
                "step_scopes": {
                    step_id: narrowed.model_dump(mode="json")
                    for step_id, narrowed in sorted(request.step_scopes.items())
                },
                "steps": steps,
                "duplicates": [
                    duplicate.as_json() for duplicate in submitted.duplicates
                ],
                "cleanup": None
                if request.cleanup is None
                else request.cleanup.model_dump(mode="json"),
            }
        )
        return
    typer.echo(f"request {request.request_id}  recipe {request.recipe_digest}")
    render_table(
        [
            {
                "step": row["step"],
                "runs": row["runs"],
                "execution_id": row["execution_id"],
                "lane": row["lane"],
                "status": row["status"],
            }
            for row in steps
        ],
        ["step", "runs", "execution_id", "lane", "status"],
    )
    for row in steps:
        argv = row["argv"]
        assert isinstance(argv, list)
        typer.echo(" ".join(shlex.quote(str(word)) for word in argv))
    if request.cleanup is not None:
        retiring = (
            f", {len(request.cleanup.retired)} recipe(s) retired"
            if request.cleanup.retired
            else ""
        )
        log(
            f"note: {len(request.cleanup.approved)} superseded run(s){retiring} are "
            f"removed once every step has finished, by 'mosaic pipeline run "
            f"--request {request.request_id}'"
        )


def status_command(
    manifest: ManifestOption,
    request_id: Annotated[
        str, typer.Option("--request", help="Which submission to report on.")
    ],
    wait_seconds: Annotated[
        int,
        typer.Option(
            "--wait-seconds",
            help=(
                "Wait up to this many seconds for a step to end, and report as "
                "soon as one has, or the request has. 0 reports at once."
            ),
            min=0,
            max=MAX_WAIT_SECONDS,
        ),
    ] = 0,
    brief: Annotated[
        bool,
        typer.Option(
            "--brief",
            help=(
                "List only the steps that are running, waiting for a GPU, "
                "failed, cancelled or partial, and those that ended during the "
                "wait. Count the rest."
            ),
        ),
    ] = False,
    as_json: JsonOption = False,
) -> None:
    """Say how far one submission got, from its steps' own attempt logs.

    Deliberately not a coverage report: whether every step's *work* is done is a
    question about artifacts, which ``plan`` answers. This one is about attempts,
    so it stays cheap enough to poll. Each step reports its outcome, progress,
    recorded error and first 20 failed entries, its phase and its liveness, and
    the request a ``verdict`` that names a finished request with lost entries
    ``partial``. A running request reads ``orphaned`` when nothing drives it:
    its driver lease is stale and none of its step processes may still run, or
    it has no lease and each of its running steps is provably dead (its pid
    exited, its host rebooted, or it wrote nothing for ten heartbeat intervals).
    ``pipeline run --request`` resumes it. A step of ``unknown`` liveness runs on
    another host whose run-log declares no heartbeat, and ``mosaic cancel
    --assume-exited`` records it once its process is known to have exited.

    ``--wait-seconds`` waits instead of polling: the report comes as soon as a
    step has ended since the command began, or the request has ended or reads
    ``orphaned``, and otherwise when the time is up. ``--brief`` lists the steps
    that are running, waiting for a GPU or did not finish cleanly, and counts the
    others.
    """
    from mosaic.core.pipeline.graph import load_request, request_status_wire

    with displayed_reads():
        ds = load_dataset(manifest, read_only=True)
        try:
            request = load_request(ds.base_dir, request_id)
        except FileNotFoundError as exc:
            fail(str(exc))
        with definition_scope(ds, load=False, pins=request.definitions):
            report = request_status_wire(
                ds.base_dir, request, brief=brief, wait_seconds=wait_seconds
            )
        if as_json:
            emit_json(report.model_dump(mode="json"))
            return
        _render_request_status(report)


def input_size_command(
    manifest: ManifestOption,
    request_id: Annotated[
        str, typer.Option("--request", help="Which submission the step belongs to.")
    ],
    step: Annotated[str, typer.Option("--step", help="Which step of its recipe.")],
    as_json: JsonOption = False,
    deadline: DeadlineOption = None,
    unverified_since: UnverifiedSinceOption = None,
    unverified_digest: UnverifiedDigestOption = None,
    boot_id: BootIdOption = None,
) -> None:
    """Say how much one step of a submission reads, and which entries it would compute.

    Plans the step as it plans itself when it starts and reads each input file's
    footer, so no table is read and nothing is written, except by a feature that
    defines its own output check: a media feature reads a few columns of each
    covered entry's output and stats the files they name. The report gives the
    step's entries and rows, those a plain attempt would compute, and every entry
    to compute with its rows, largest first. Each entry's token is the
    ``group:sequence`` form that names an entry on a command line. Each entry
    also carries the covariates its work scales with, read from the tracks and
    media indexes: ``ids_per_frame``, ``pair_frames`` (``pair_frames_bound`` marks
    the lower bound that a row without a recorded pair count gives), ``frames``,
    ``keypoints`` and ``fps``, each null where it cannot be read. For a feature
    step the report gives the feature's ``feature_version``, the level it
    ``emits``, the ``params_digest`` of the step's params as they enter its run
    id and whether they equal the feature's defaults (``params_default``), also
    for a step whose inputs are not ready, and null for an op. A bound or pinned
    step computes nothing, and a complete step computes the entries that fail
    their feature's own output check. An entry held back after repeated
    failures is left out, and the step reports ``inputs_ready`` false unless the
    request proceeds without such entries. A step that cannot be measured yet (an
    op, or a step whose inputs are not written) also reports ``inputs_ready``
    false, and why. ``run_id`` is the run the plan names, null where an op of the
    recipe has not written what the step reads, and the step plans it again when
    it starts.

    When ``MOSAIC_AFTER_BATCHES`` names batches, the command first waits, up to the
    visibility limit, for each batch's commit to finish and for this host to see
    its rows, and refuses with ``parent_uncommitted`` when the commit failed or
    stays invisible. A name in it that is no batch exits 2.

    An index whose file matches no visible generation record is waited for until the
    visibility limit has passed since its first sight, and then refused with
    ``index_unverified`` and exit 65, naming ``mosaic runs commit --accept-current``,
    or ``--repair`` for a file that holds an older generation. ``--deadline`` ends
    that wait, and the wait for a parent's generation, sooner: the command exits 75
    with status ``not_yet_verified``, naming the index, the digest of the bytes its
    file holds and their first sight on this host's boot clock with the boot's id. A
    caller that runs the command again passes these as ``--unverified-since``,
    ``--unverified-digest`` and ``--boot-id``, and the limit of a wait on those bytes
    counts from that first sight; other bytes start their own count. Once it has
    passed, a parent's generation is refused with ``parent_uncommitted``. A first
    sight of another boot is ignored.
    """
    from mosaic.core.pipeline.graph import load_request
    from mosaic.core.pipeline.graph.input_size import step_input_size
    from mosaic.core.pipeline.graph.request import request_unknown_camera

    started = _boot_seconds()
    _require_first_sight(unverified_since, unverified_digest, boot_id)
    _ = after_batches_or_exit()
    ds = load_dataset(manifest, read_only=True)
    try:
        request = load_request(ds.base_dir, request_id)
    except FileNotFoundError as exc:
        fail(str(exc))
    _require_request_step(request, step)
    try:
        with (
            _bounded_sizing(
                started,
                deadline,
                unverified_since,
                unverified_digest,
                boot_id,
                base_dir=ds.base_dir,
                step=step,
                as_json=as_json,
            ),
            stdout_to_stderr(),
        ):
            report = step_input_size(ds, request, step)
            _warn_left_out(request_unknown_camera(ds, request))
    except Refusal as refusal:
        exit_refused("", refusal, step_id=step, as_json=as_json)
    if as_json:
        emit_json(report.model_dump(mode="json"))
        return
    _render_input_size(report)


def settle_command(
    manifest: ManifestOption,
    request_id: Annotated[
        str, typer.Option("--request", help="Which submission the step belongs to.")
    ],
    step: Annotated[str, typer.Option("--step", help="Which step of its recipe.")],
    owner: Annotated[
        str, typer.Option("--owner", help="Recorded on the attempt.")
    ] = "",
    as_json: JsonOption = False,
    deadline: DeadlineOption = None,
    unverified_since: UnverifiedSinceOption = None,
    unverified_digest: UnverifiedDigestOption = None,
    boot_id: BootIdOption = None,
) -> None:
    """Record a step that needs no work, after sizing it as ``input-size`` does.

    The report is the step's input size and a ``settle`` object. A complete,
    bound or unread step (one that no step which runs reads, because every step
    below it is bound) is settled: its attempt is recorded under the step's own execution
    id, as an ordinary attempt that finds the work done records it, so the
    step's children, the request's rollup and its status read it as finished.
    The command never computes. A step with entries to compute, one that quarantine
    narrowing alone would leave complete, one that an attempt would refuse, one
    whose inputs are not ready, an op and one whose run-log exists are left as they
    are, and the report says why. Only a settled step leaves a file: its run-log.
    A refusal, a cancel and any other error leave no file.

    The command records under the step's own execution id and treats the step as
    one that does not overwrite. Do not call it for an overwrite step. It opens
    the dataset without creating the declared root directories.

    When ``MOSAIC_AFTER_BATCHES`` names batches, the command first waits, up to the
    visibility limit, for each batch's commit to finish and for this host to see
    its rows, and refuses with ``parent_uncommitted`` when the commit failed or
    stays invisible. A name in it that is no batch exits 2.

    ``--deadline``, ``--unverified-since``, ``--unverified-digest`` and ``--boot-id``
    bound the wait for an index that matches no visible generation record and the
    wait for a parent's generation, as for ``input-size``, and a wait that reaches the
    deadline settles nothing. A wait that reaches the visibility limit refuses with
    ``index_unverified``, or ``parent_uncommitted`` for a parent's generation.

    Exit status is 0 whenever the report is printed, 65 when the size read
    refuses, 75 when a read still waits at the deadline, 130 when a signal cancels
    it, 2 for a name in ``MOSAIC_AFTER_BATCHES`` that is no batch or a first sight
    without its digest or boot, and 1 for an unknown request or step.
    """
    from mosaic.core.pipeline.graph.request import request_unknown_camera
    from mosaic.core.pipeline.graph import load_request
    from mosaic.core.pipeline.graph.settle import settle_step
    from mosaic.core.pipeline.job import Cancelled, CancelToken, install_signal_handler
    from mosaic.tracking import register_ops

    started = _boot_seconds()
    _require_first_sight(unverified_since, unverified_digest, boot_id)
    _ = after_batches_or_exit()
    ds = load_dataset(manifest, ensure_roots=False)
    try:
        request = load_request(ds.base_dir, request_id)
    except FileNotFoundError as exc:
        fail(str(exc))
    _require_request_step(request, step)
    # The wait for the parents' commits reads their indexes, and finds the row family of
    # each by its columns, so the families of tracking register first.
    register_ops()
    token = CancelToken()
    install_signal_handler(token)
    try:
        with (
            _bounded_sizing(
                started,
                deadline,
                unverified_since,
                unverified_digest,
                boot_id,
                base_dir=ds.base_dir,
                step=step,
                as_json=as_json,
            ),
            stdout_to_stderr(),
        ):
            report = settle_step(ds, request, step, owner=owner, cancel_token=token)
            _warn_left_out(request_unknown_camera(ds, request))
    except Refusal as refusal:
        exit_refused("", refusal, step_id=step, as_json=as_json)
    except Cancelled:
        raise typer.Exit(code=130) from None
    if as_json:
        emit_json(report.model_dump(mode="json"))
        return
    _render_input_size(report)
    settle = report.settle
    line = f"{settle.outcome}: {settle.reason}" if settle.reason else settle.outcome
    if settle.outcome == "settled":
        line += f" as {settle.state}, run {settle.run_id}"
    typer.echo(line)


def _require_request_step(request: Request, step: str) -> None:
    """Exit 1 for a *step* that *request* assigns no attempt, naming those it has."""
    if step not in request.step_executions:
        listed = ", ".join(repr(name) for name in request.step_executions)
        fail(
            f"request {request.request_id!r} has no step {step!r}. Its steps are {listed}"
        )


def _boot_seconds() -> float:
    """Seconds on this host's boot clock, which the verified reads wait on."""
    from mosaic.core.pipeline.generations import boot_seconds

    return boot_seconds()


def _require_first_sight(
    unverified_since: float | None,
    unverified_digest: str | None,
    boot_id: str | None,
) -> None:
    """Exit 2 for a first sight given without its digest or its boot, or the reverse."""
    if (unverified_since is None) != (unverified_digest is None):
        fail("--unverified-since and --unverified-digest go together", code=2)
    if unverified_since is not None and boot_id is None:
        fail("--unverified-since needs --boot-id, the boot it was read on", code=2)


def _first_sight_of_this_boot(
    unverified_since: float | None, boot_id: str | None
) -> float | None:
    """*unverified_since* when *boot_id* names this host's current boot, else ``None``.

    A time of another boot, of a boot named another way, or read where this host
    names no boot proves nothing on this boot clock, and the count starts again.
    """
    if unverified_since is None or boot_id is None:
        return None
    from mosaic.core.pipeline.markers import boots_differ, current_boot_id

    current = current_boot_id()
    same_kind = boot_id.partition(":")[0] == current.partition(":")[0]
    if not current or not same_kind or boots_differ(boot_id, current):
        return None
    return unverified_since


def _from_root(path: Path | None, base_dir: Path) -> str:
    """*path* from the dataset root, as written when it lies outside, ``""`` for none."""
    if path is None:
        return ""
    try:
        return path.relative_to(base_dir).as_posix()
    except ValueError:
        return path.as_posix()


@contextmanager
def _bounded_sizing(
    started: float,
    deadline: float | None,
    unverified_since: float | None,
    unverified_digest: str | None,
    boot_id: str | None,
    *,
    base_dir: Path,
    step: str,
    as_json: bool,
) -> Generator[None]:
    """Bound the verified waits of a sizing verb, and report how one ended.

    A wait still open at *started* plus *deadline* exits 75 with status
    ``not_yet_verified``. A wait that reached the visibility limit, counted from the
    first sight given here when its digest is the one given, refuses with
    ``index_unverified`` and exit 65, unless the wait was for a parent's commit,
    which refuses ``parent_uncommitted`` on its own. Without a deadline or a first
    sight the waits are those of any verified read. Under ``--json`` each report is
    also the one JSON value on stdout.

    Raises:
        typer.Exit: With code 75 for a wait open at the deadline, and with
            ``REFUSED_EXIT_CODE`` for a wait that reached the limit.
    """
    from mosaic.core.pipeline.generations import IndexGenerationStale
    from mosaic.core.pipeline.verified_view import ReadNotYetVerified, bounded_reads

    block: AbstractContextManager[None]
    if deadline is None and unverified_since is None:
        block = nullcontext()
    else:
        block = bounded_reads(
            math.inf if deadline is None else started + deadline,
            unverified_since=_first_sight_of_this_boot(unverified_since, boot_id),
            unverified_digest=unverified_digest,
        )
    try:
        with block:
            yield
    except IndexGenerationStale as stale:
        refusal = _unverified_refusal(stale, base_dir, step)
        exit_refused("", refusal, step_id=step, as_json=as_json)
    except ReadNotYetVerified as waiting:
        _exit_not_yet_verified(waiting, base_dir, step=step, as_json=as_json)


def _unverified_refusal(
    stale: "IndexGenerationStale", base_dir: Path, step: str
) -> "StepRefused":
    """The refusal ``index_unverified`` of a sizing verb whose read reached the limit."""
    from mosaic.core.pipeline.refusal import StepRefused

    return StepRefused(
        "index_unverified",
        step,
        str(stale),
        {
            "index": _from_root(stale.path, base_dir),
            "digest": stale.digest,
            "state": "regressed" if stale.regressed else "unmatched",
            "command": stale.command,
        },
    )


def _exit_not_yet_verified(
    waiting: "ReadNotYetVerified", base_dir: Path, *, step: str, as_json: bool
) -> NoReturn:
    """Report a read still waiting at the deadline, and exit 75."""
    from mosaic.core.pipeline.markers import current_boot_id

    index = _from_root(waiting.path, base_dir)
    message = (
        f"{index} shows no verified generation yet; run the step again with "
        "--unverified-since, --unverified-digest and --boot-id as reported"
    )
    log(f"[mosaic] not yet verified: {message}")
    if as_json:
        emit_json(
            {
                "status": "not_yet_verified",
                "step": step,
                "index": index,
                "digest": waiting.digest,
                "unverified_since": waiting.unverified_since,
                "boot_id": current_boot_id(),
                "message": message,
            }
        )
    raise typer.Exit(code=_NOT_YET_VERIFIED_EXIT_CODE) from None


def _render_input_size(report: "StepInputSizeWire") -> None:
    """Print a step's sizes and its entries to compute, largest first."""
    step_line = f"step {report.step} ({report.kind}) of request {report.request_id}"
    if report.feature_version is not None:
        step_line += (
            f", version {report.feature_version}, params {report.params_digest}"
        )
    typer.echo(step_line)
    if not report.inputs_ready:
        typer.echo(f"inputs not ready: {report.reason}")
    typer.echo(
        f"entries {report.entries}, to compute {report.entries_to_compute}; "
        f"rows {report.rows}, to compute {report.rows_to_compute}; "
        f"largest entry {report.largest_entry_rows} rows; "
        f"at most {report.columns_max} columns"
    )
    typer.echo(f"run {report.run_id or '(not yet resolved)'}")
    if report.entries_to_compute_by_rows:
        render_table(
            [
                {
                    "entry": row.token,
                    "rows": row.rows,
                    "pair_frames": _covariate_cell(
                        row.pair_frames, bound=row.pair_frames_bound
                    ),
                    "frames": _covariate_cell(row.frames),
                }
                for row in report.entries_to_compute_by_rows
            ],
            ["entry", "rows", "pair_frames", "frames"],
        )


def _covariate_cell(value: int | None, *, bound: bool = False) -> str:
    """Return a covariate for a table cell: ``-`` when unknown, ``>=`` when a bound."""
    if value is None:
        return "-"
    return f">={value}" if bound else str(value)


def _partial_steps(report: RequestStatusWire) -> list[dict[str, object]]:
    """The steps of *report* that finished with entries lost or left out.

    Each item holds the step, its attempt and run, how many entries it lost, and
    the first of them with their errors (``failed_entries``, whose
    ``failed_entries_has_more`` says that more were lost than it lists).
    ``entries_excluded``, ``excluded_entries`` and ``excluded_entries_has_more`` say
    the same of the entries that the step was computed without because they had
    failed too often, each with the step whose failures led to it.
    """
    return [
        {
            "step": step.step,
            "execution_id": step.execution_id,
            "run_id": step.run_id,
            "entries_failed": step.entries_failed,
            "failed_entries": [
                entry.model_dump(mode="json") for entry in step.failed_entries
            ],
            "failed_entries_has_more": step.failed_entries_has_more,
            "entries_excluded": step.entries_excluded,
            "excluded_entries": [
                entry.model_dump(mode="json") for entry in step.excluded_entries
            ],
            "excluded_entries_has_more": step.excluded_entries_has_more,
        }
        for step in report.steps
        if step.outcome == "partial"
    ]


def _render_request_status(report: RequestStatusWire) -> None:
    """Print a request's verdict, a table of its steps and the entries they left out."""
    typer.echo(f"request {report.request_id}: {report.verdict}")
    columns = ["step", "execution_id", "status", "run_id", "entries_failed"]
    if any(step.entries_excluded for step in report.steps):
        columns.append("entries_excluded")
    if any(step.gpu_card for step in report.steps):
        columns.append("gpu_card")
    render_table(
        [
            {
                "step": step.step,
                "execution_id": step.execution_id,
                "status": "waiting for a GPU" if step.waiting_for_gpu else step.outcome,
                "run_id": step.run_id or "-",
                "entries_failed": step.entries_failed,
                "entries_excluded": step.entries_excluded,
                "gpu_card": step.gpu_card or "-",
                "phase": step.phase or "-",
                "liveness": step.liveness or "-",
            }
            for step in report.steps
        ],
        [*columns, "phase", "liveness"],
    )
    for step in report.steps:
        for line in excluded_entry_lines(step):
            typer.echo(f"{step.step}: {line}")
    if report.omitted_finished or report.omitted_pending:
        log(
            f"note: {report.omitted_finished} finished and {report.omitted_pending} "
            "not started step(s) are not listed"
        )
    if report.cleanup is not None:
        render_cleanup_status(report.cleanup)
    if report.poll_after_seconds is not None:
        log(f"note: poll again in {report.poll_after_seconds} s")


def render_cleanup_status(cleanup: CleanupStatusWire) -> None:
    """Print a request's cleanup: its status, its totals and the runs it kept."""
    typer.echo(
        f"cleanup {cleanup.execution_id}: {cleanup.status}, removed "
        f"{cleanup.removed_runs} of {cleanup.approved_runs} approved run(s) "
        f"({format_size(cleanup.removed_bytes)}), kept {cleanup.kept_runs}, failed "
        f"{cleanup.failed_runs}, interrupted {cleanup.interrupted_runs}"
    )
    if cleanup.kept:
        render_table(
            [
                {
                    "storage": run.storage,
                    "run_id": run.run_id,
                    "reason": run.reason,
                    "detail": run.detail,
                }
                for run in cleanup.kept
            ],
            ["storage", "run_id", "reason", "detail"],
        )


def list_command(
    manifest: ManifestOption,
    limit: Annotated[
        int | None,
        typer.Option("--limit", help="List at most this many requests.", min=1),
    ] = None,
    after: Annotated[
        str | None,
        typer.Option(
            "--after", help="Start after the page that printed this next_after."
        ),
    ] = None,
    as_json: JsonOption = False,
) -> None:
    """List the dataset's pipeline requests newest first, each with its verdict.

    Only the requests on the page are read, each from its steps' attempt logs.
    """
    from mosaic.core.pipeline.graph import list_requests

    with displayed_reads():
        ds = load_dataset(manifest, read_only=True)
        try:
            page = list_requests(ds.base_dir, limit=limit, after=after)
        except ValueError as exc:
            fail(str(exc))
        if as_json:
            emit_json(page.model_dump(mode="json"))
            return
        if not page.items:
            typer.echo("No pipeline requests recorded in this dataset.")
        else:
            render_table(
                [
                    {
                        "request_id": item.request_id,
                        "created_at": item.created_at or "-",
                        "recipe": item.recipe_digest,
                        "steps": item.step_count,
                        "verdict": item.verdict,
                    }
                    for item in page.items
                ],
                ["request_id", "created_at", "recipe", "steps", "verdict"],
            )
        if page.next_after is not None:
            log(f"note: --after {page.next_after} lists the next page")


def _runs(step: object) -> str:
    """What a step runs: its feature slug or its op kind."""
    return str(getattr(step, "feature", "") or getattr(step, "kind", ""))


def _emit_plan(
    plan: "Plan",
    *,
    open_requests: "tuple[RequestSummaryWire, ...]" = (),
    retirable: "tuple[RetirableRecipeWire, ...]" = (),
    retirable_omitted: int = 0,
    extra_cautions: "tuple[Problem, ...]" = (),
    estimates: "PlanEstimates | None" = None,
    as_json: bool,
) -> None:
    """Render a plan as its fingerprint and a table, or as the JSON an API serves.

    Each of the plan's cautions, those *extra_cautions* add and of *open_requests*
    is noted below the table, and so is each step's narrowing and the refit of
    each step whose fit is due one, followed by the *retirable* recipes of a plan
    asked for a cleanup. With *estimates*, the table has a memory and a time
    column, and a note says what they leave out.
    """
    from mosaic.core.pipeline.graph import plan_wire
    from mosaic.core.pipeline.graph.source_cautions import conversions_line

    wire = plan_wire(
        plan,
        open_requests=open_requests,
        retirable=retirable,
        retirable_omitted=retirable_omitted,
        extra_cautions=extra_cautions,
        estimates=estimates,
    )
    if as_json:
        emit_json(wire.model_dump(mode="json"))
        return
    typer.echo(f"plan {wire.fingerprint}")
    figures: Mapping[str, StepEstimateWire] = (
        {} if estimates is None else estimates.steps
    )
    columns = ["step", "type", "runs", "run_id", "status", "coverage", "lane"]
    if estimates is not None:
        columns += ["memory", "time"]
    columns.append("reason")
    rows = [
        {
            "step": planned.step_id,
            "type": planned.kind,
            "runs": planned.runs,
            "run_id": planned.run_id or "-",
            "status": planned.status,
            "coverage": _coverage_cell(planned),
            "lane": planned.lane,
            "memory": memory_cell(figures.get(planned.step_id)),
            "time": time_cell(figures.get(planned.step_id)),
            "reason": _reason_cell(planned),
        }
        for planned in plan.steps
    ]
    render_table(rows, columns)
    if wire.locked_steps:
        typer.echo(f"locked: {', '.join(wire.locked_steps)}")
    if line := conversions_line(plan):
        typer.echo(line)
    for caution in wire.cautions:
        log(f"caution: {caution}")
    for planned in plan.steps:
        narrowed = plan.step_scope(planned.step_id)
        if narrowed is not None:
            selector = json.dumps(narrowed.model_dump(mode="json", exclude_none=True))
            phrase = plan.scope_notes.phrase_of(planned.step_id)
            origin = "" if phrase is None else f" by the recipe scope {phrase}"
            log(
                f"note: step {planned.step_id!r} is narrowed to {selector}{origin}, "
                f"{len(planned.coverage.target)} of {len(plan.scope)} entries"
            )
        if planned.refit is not None:
            log(f"refit: step {planned.step_id!r}: {planned.refit.note()}")
        figure = figures.get(planned.step_id)
        if figure is not None and (note := estimate_note(figure)):
            log(f"note: step {planned.step_id!r}: {note}")
    if wire.cleanup is not None:
        superseded = [run for step in wire.steps for run in step.superseded]
        if superseded:
            typer.echo("superseded runs")
            retiring = any(run.retired for run in superseded)
            render_table(
                [
                    {
                        "step": step.step,
                        "run_id": run.run_id,
                        "removable": "yes" if run.removable else "kept",
                        "reason": run.reason,
                        "size": format_size(run.bytes),
                        "recipe": run.retired or "-",
                    }
                    for step in wire.steps
                    for run in step.superseded
                ],
                ["step", "run_id", "removable", "reason", "size"]
                + (["recipe"] if retiring else []),
            )
        if wire.cleanup.retired_runs:
            typer.echo("retired runs")
            render_table(
                [
                    {
                        "recipe": run.retired,
                        "storage": run.storage,
                        "run_id": run.run_id,
                        "removable": "yes" if run.removable else "kept",
                        "reason": run.reason,
                        "size": format_size(run.bytes),
                    }
                    for run in wire.cleanup.retired_runs
                ],
                ["recipe", "storage", "run_id", "removable", "reason", "size"],
            )
        omitted = (
            sum(step.superseded_omitted for step in wire.steps)
            + wire.cleanup.retired_omitted
        )
        log(
            f"cleanup: {wire.cleanup.removable_runs} superseded run(s) removable "
            f"({format_size(wire.cleanup.removable_bytes)}), {wire.cleanup.kept_runs} "
            f"kept ({format_size(wire.cleanup.kept_bytes)})"
            + (f"; {omitted} not listed" if omitted else "")
        )
        if wire.retirable:
            typer.echo("retirable recipes (pass a digest to --retire)")
            render_table(
                [
                    {
                        "recipe": row.digest,
                        "name": row.name or "-",
                        "requests": row.requests,
                        "runs": row.runs,
                        "open": "yes" if row.open else "no",
                    }
                    for row in wire.retirable
                ],
                ["recipe", "name", "requests", "runs", "open"],
            )
            if wire.retirable_omitted:
                log(f"note: {wire.retirable_omitted} more recipe(s) not listed")
    for summary in open_requests:
        if summary.verdict == "orphaned":
            log(
                f"note: request {summary.request_id} of this recipe is orphaned; "
                f"'mosaic pipeline run --request' resumes it"
            )
        else:
            owner = (
                "of this recipe"
                if summary.recipe_digest == wire.recipe_digest
                else f"of recipe {summary.recipe_digest}"
            )
            log(
                f"note: request {summary.request_id} {owner} is "
                f"{summary.verdict} and computes runs of this plan"
            )


def _coverage_cell(planned: "PlannedStep") -> str:
    """``covered/target``, or ``all`` for an artifact answering for every key."""
    if planned.coverage.covers_all:
        return "all"
    return f"{len(planned.coverage.covered)}/{len(planned.coverage.target)}"


def _reason_cell(planned: "PlannedStep") -> str:
    """Why this step is not simply running, in one short phrase."""
    from mosaic.core.pipeline.graph import (
        CoverageShort,
        DepsIncomplete,
        HeldOnParents,
        IdentityUnresolved,
        Stalled,
        WaitingOnResource,
    )

    reason = planned.reason
    match reason:
        case None:
            return ""
        case DepsIncomplete():
            return f"waiting on {', '.join(reason.blocking)}"
        case CoverageShort():
            return f"has {reason.covered} of {reason.target}"
        case HeldOnParents():
            return f"held on {', '.join(reason.parents)}"
        case WaitingOnResource():
            return f"{reason.resource_class} at {reason.in_use}/{reason.capacity}"
        case Stalled():
            return f"stalled at {reason.covered} of {reason.target}"
        case IdentityUnresolved():
            return f"unresolvable: {reason.because}"


_ = pipeline_app.command(name="catalog")(catalog_command)
_ = pipeline_app.command(name="validate")(validate_command)
_ = pipeline_app.command(name="plan")(plan_command)
_ = pipeline_app.command(name="verify")(verify_command)
_ = pipeline_app.command(name="show")(show_command)
_ = pipeline_app.command(name="submit")(submit_command)
_ = pipeline_app.command(name="run")(run_command)
_ = pipeline_app.command(name="status")(status_command)
_ = pipeline_app.command(name="list")(list_command)
_ = pipeline_app.command(name="input-size")(input_size_command)
_ = pipeline_app.command(name="settle")(settle_command)
