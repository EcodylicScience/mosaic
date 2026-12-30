"""``mosaic run``: execute a feature, an op, or one step of a pipeline request.

This command is the executor's *unit of work* -- the Layer-2 executor shells out
to ``mosaic run --json`` in its own process group. It pre-mints the ULID
``execution_id`` so it can be printed up front (and injected via ``--execution-id``
by the executor), installs a SIGTERM/SIGINT -> cooperative-cancel handler, and
prints ``{execution_id, feature|kind, run_id, status, cache_hit, entries_written}``.
Every run adds ``entries_rows_unmatched`` and ``entries_unmatched``.

The third form, ``--graph-request <id> --step <id>``, is **step-addressed**: it
names a step of a submitted pipeline and lets the step read the rest out of the
request and the recipe. That is strictly more expressive than spelling the run
out, because several of the arguments that reach a feature's identity have no
flag here at all -- the entry narrowing, the frame filters, the overlap width.

**The request is found from the manifest's parent, and there is deliberately no
second path flag.** A path the queue does not know about is one it cannot
translate for a substrate that mounts the dataset somewhere else, and that would
break precisely where it is hardest to see.
"""

from __future__ import annotations

import os
from pathlib import Path
from collections.abc import Sequence
from typing import TYPE_CHECKING, Annotated, Final, cast

import typer
from pydantic import ValidationError

from mosaic.cli._context import (
    after_batches_or_exit,
    attempt_facts,
    load_dataset,
    run_log_dir_for,
)
from mosaic.cli._features import build_feature
from mosaic.cli._io import (
    RUN_SCOPE_FLAGS_REMEDY,
    AdmissionMarginOption,
    MinFreeMemoryOption,
    ParallelModeOption,
    RunEntriesOption,
    RunGroupsOption,
    RunKindOption,
    RunParamsOption,
    RunScopeOption,
    RunSequencesOption,
    WorkersOption,
    command_line_params,
    command_line_scope,
    op_camera_rule,
    parallel_settings,
    emit_json,
    exit_refused,
    fail,
    fail_classified,
    load_json_arg,
    log,
    refuse_scope_named_twice,
    resolve_choices,
    stdout_to_stderr,
    with_command_line_scope,
)
from mosaic.cli._render import render_kv
from mosaic.core.pipeline.definitions.scope import definition_scope
from mosaic.core.pipeline.definitions.store import is_definition_slug
from mosaic.core.strict_model import terse
from mosaic.runlog import (
    attempt_outcome,
    dropped_entry_fields,
    read_entries_excluded,
    read_run,
)

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.cli._io import ResolvedChoices
    from mosaic.core.entry import Entry
    from mosaic.core.pipeline.graph.subset import StepSubset
    from mosaic.runlog import DroppedEntry


def run_command(
    manifest: Annotated[
        Path,
        typer.Option(
            "--manifest", "-m", help="Path to the dataset manifest (dataset.yaml)."
        ),
    ],
    feature: Annotated[
        str | None,
        typer.Option("--feature", help="Feature slug to run, e.g. 'speed-angvel'."),
    ] = None,
    kind: RunKindOption = None,
    graph_request: Annotated[
        str | None,
        typer.Option(
            "--graph-request",
            help=(
                "Run one step of this submitted pipeline request. The request is "
                "read from the dataset that --manifest names."
            ),
        ),
    ] = None,
    step: Annotated[
        str | None,
        typer.Option("--step", help="Which step of --graph-request to run."),
    ] = None,
    probe: Annotated[
        int | None,
        typer.Option(
            "--probe",
            help=(
                "With --graph-request: compute only the N largest entries of the "
                "step (1 to 5), the first alone and then two at once in threads, "
                "to measure what the step costs. A process phase runs at 5: the "
                "two smallest entries run as a pair of worker processes after the "
                "three in threads. A feature that is not process-capable computes "
                "at most 3. Needs --execution-id."
            ),
        ),
    ] = None,
    step_entries: Annotated[
        list[str] | None,
        typer.Option(
            "--step-entries",
            help=(
                "With --graph-request: compute only this group:sequence entry of "
                "the step (repeatable). Needs --execution-id."
            ),
        ),
    ] = None,
    params: RunParamsOption = None,
    inputs: Annotated[
        str | None,
        typer.Option(
            "--inputs",
            help=(
                'Feature inputs as JSON (default ["tracks"], and [] for a feature '
                "that reads camera views). Feature runs only."
            ),
        ),
    ] = None,
    groups: RunGroupsOption = None,
    sequences: RunSequencesOption = None,
    entries: RunEntriesOption = None,
    scope_json: RunScopeOption = None,
    tracks_run_id: Annotated[
        str | None,
        typer.Option(
            "--tracks-run-id",
            help=(
                "Which tracks variant to read, e.g. 'trex.0.1-abc123def0'. "
                "Feature runs only; needed when one sequence has two recipes."
            ),
        ),
    ] = None,
    labels_run_id: Annotated[
        str | None,
        typer.Option(
            "--labels-run-id",
            help=(
                "Which labels variant to read, e.g. "
                "'convert-labels-boris_aggregated_csv.0.2-abc123def0'. "
                "Feature runs only; needed when one sequence has two labeled "
                "variants of a kind."
            ),
        ),
    ] = None,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Recompute even if a cached run exists.")
    ] = False,
    refit: Annotated[
        bool,
        typer.Option(
            "--refit",
            help=(
                "Fit a fitting step again under its run id, then compute every "
                "entry asked for from the new fit. A step that applies a model "
                "ignores it, and so does a definition with neither fits = True "
                "nor scope_dependent = True. Not used with --probe or "
                "--step-entries."
            ),
        ),
    ] = False,
    republish: Annotated[
        bool,
        typer.Option(
            "--republish",
            help=(
                "With --kind: rebuild the op's published outputs from its "
                "finished work without redoing it. Ops without a republish path "
                "refuse it."
            ),
        ),
    ] = False,
    owner: Annotated[
        str,
        typer.Option("--owner", help="Free-form attribution recorded on the attempt."),
    ] = "",
    execution_id: Annotated[
        str | None,
        typer.Option(
            "--execution-id",
            help=(
                "Reuse an externally minted ULID (executor unit-of-work). With "
                "--probe or --step-entries, an id other than the one the request "
                "assigned the step. One process runs an id at a time: a second "
                "process of a live id waits for the liveness window (ten times "
                "MOSAIC_LIVENESS_INTERVAL_SECONDS, ten minutes by default), then "
                "exits 65 with the reason execution_running and writes nothing to "
                "the run-log."
            ),
        ),
    ] = None,
    rows_batch: Annotated[
        str | None,
        typer.Option(
            "--rows-batch",
            help=(
                "Run in attempt mode, in the batch of this name: the attempt records "
                "its index changes in a rows file under .mosaic/rows/NAME and "
                "applies none, and mosaic runs commit applies them. Sets "
                "MOSAIC_ROWS_BATCH for the attempt. A name that equals the "
                "attempt's own --execution-id makes the attempt a batch of one, "
                "which commits its rows itself when it ends. A task of a job array "
                "that runs again under the same batch also sets MOSAIC_ROWS_TASK to "
                "its index. The name is 1 to 100 characters of A-Z, a-z, 0-9, '.', "
                "'_' and '-', and not 'direct'. The run's identity and outputs are "
                "the same without it."
            ),
        ),
    ] = None,
    after_batch: Annotated[
        list[str] | None,
        typer.Option(
            "--after-batch",
            help=(
                "Run after the commit of this batch of attempts (repeatable): before "
                "it plans, the run waits for the batch's commit to finish and for "
                "this host to see the generations it reached, and refuses with "
                "parent_uncommitted when the commit failed or the generations stay "
                "invisible for the visibility limit (state regressed when the file "
                "holds an older generation, which mosaic runs commit --repair puts "
                "right). It then checks the outputs of the entries the commit "
                "fenced, and an output that differs from its row is a failed input, "
                "output_replaced. The names add to "
                "MOSAIC_AFTER_BATCHES, which a queue sets for each step after a "
                "batched parent. Name every batch whose rows the run reads. The "
                "run's identity and outputs are the same without it."
            ),
        ),
    ] = None,
    workers: WorkersOption = None,
    parallel_mode: ParallelModeOption = None,
    min_free_memory_fraction: MinFreeMemoryOption = 0.0,
    admission_margin: AdmissionMarginOption = 0.0,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json", help="Emit one JSON object on stdout; logs go to stderr."
        ),
    ] = False,
) -> None:
    """Run a feature (--feature), an op (--kind), or one step of a request.

    --feature also takes a feature definition of the dataset, def:<name> or
    def:<name>@<digest>. Its source is imported to build the feature, and no
    other definition is.
    """
    _name_rows_batch(rows_batch)
    _name_after_batches(after_batch)
    named = [feature is not None, kind is not None, graph_request is not None]
    if sum(named) != 1:
        fail("Provide exactly one of --feature, --kind or --graph-request.")
    refuse_scope_named_twice(entries, groups, sequences, scope_json)
    if (graph_request is not None) != (step is not None):
        fail("--graph-request and --step are used together, or not at all.")
    parallel_named = (
        workers is not None
        or parallel_mode is not None
        or min_free_memory_fraction > 0.0
        or admission_margin > 0.0
    )
    subset = _step_subset(
        probe,
        step_entries,
        graph_request=graph_request,
        execution_id=execution_id,
        parallel_named=parallel_named,
        overwrite=overwrite,
        refit=refit,
    )
    if kind is not None and refit:
        fail("--refit fits a feature step again, so it is not used with --kind.")
    if kind is not None and parallel_named:
        _refuse_parallel_flags_of_serial_op(kind)
    parallel = parallel_settings(
        workers, parallel_mode, min_free_memory_fraction, admission_margin
    )
    if republish and kind is None:
        msg = (
            "--republish rebuilds an op's published outputs, so it is used with "
            "--kind only."
        )
        fail(msg)
    # Below the pairing check, which reports the more actionable fault, and above
    # ``load_dataset``. A step covers the entries its plan resolved: the
    # submission's narrowing minus what is computed and minus what is
    # quarantined. A flag here would name a fourth thing that nothing reads.
    if graph_request is not None and (
        entries is not None
        or groups is not None
        or sequences is not None
        or scope_json is not None
    ):
        fail(
            "--entries / --groups / --sequences / --scope are not supported "
            "with --graph-request. A step covers the entries its plan resolved. "
            "Narrow the submission instead, with "
            "'mosaic pipeline submit --entry group:sequence', or compute some of "
            "the step's entries under an attempt of their own with --step-entries."
        )
    if graph_request is not None and tracks_run_id is not None:
        fail(
            "--tracks-run-id is not supported with --graph-request. A request "
            "records its tracks variant when it is submitted. Name it with "
            "'mosaic pipeline submit --tracks-run-id'."
        )
    if graph_request is not None and labels_run_id is not None:
        fail(
            "--labels-run-id is not supported with --graph-request. A request "
            "records its labels variants when it is submitted. Name them with "
            "'mosaic pipeline submit --labels-run-id KIND=VARIANT'."
        )

    from mosaic.core._scope_names import names_checked_after_conversion
    from mosaic.core.pipeline._utils import new_execution_id
    from mosaic.core.pipeline.error_kind import ClassifiedError
    from mosaic.core.pipeline.graph.resolve import op_class_for_kind
    from mosaic.core.pipeline.ops import ScopeRefused
    from mosaic.core.pipeline.job import (
        CancelToken,
        Cancelled,
        install_signal_handler,
        parents_dropped_for_job,
    )
    from mosaic.core.pipeline.parent_commits import (
        after_batches_from_environment,
        await_parent_batches,
        dropped_in_scope,
    )
    from mosaic.core.pipeline.refusal import Refusal
    from mosaic.core.pipeline.visibility import directory_changes_allowed
    from mosaic.tracking import register_ops

    ds = load_dataset(manifest)
    # The wait for the parents' commits reads their indexes, and finds the row family of
    # each by its columns. The families of tracking register here, for the feature, the
    # op and the graph arm alike.
    register_ops()

    params_dict = command_line_params(params)
    # The --feature arm and the --kind arm read one selector. A tag selection is
    # lowered against the revision that the feature run then reads.
    # An op declares what it does with a camera. A feature and a step refuse one.
    subject, scope_camera = "--graph-request", "refuses"
    if feature is not None:
        subject = feature
    elif kind is not None:
        subject = kind
        scope_camera = op_camera_rule(op_class_for_kind(kind))
    scope_choice = command_line_scope(
        entries,
        groups,
        sequences,
        scope_json,
        subject=subject,
        scope_camera=scope_camera,
    )
    # A run writes the dataset, so its waits for other batches and for the files
    # it reads may change the dataset's directories.
    with directory_changes_allowed(ds.base_dir):
        chosen = resolve_choices(ds, scope_choice, None, as_json=as_json)
        scope = chosen.scope

        exec_id = execution_id or new_execution_id()
        token = CancelToken()
        install_signal_handler(token)

        payload: dict[str, object]
        parents_dropped: tuple[DroppedEntry, ...] = ()
        try:
            if graph_request is None:
                # A step waits for its parents' commits where it plans, and refuses
                # their dropped entries unless its request allows partial input. A
                # feature or an op run reads the indexes the batches wrote, so it
                # waits first, reports the dropped entries of its scope and goes on.
                parents_dropped = dropped_in_scope(
                    await_parent_batches(
                        ds, after_batches_from_environment(), scope=scope
                    ),
                    scope,
                )
                _report_parents_dropped(parents_dropped)
                _refuse_unknown_scope(
                    ds, chosen, kind, params_dict, parents_dropped=parents_dropped
                )
            if graph_request is not None:
                from mosaic.core.entry import entry_token
                from mosaic.core.pipeline.graph import (
                    execute_step,
                    load_request,
                )

                # The request is found from the manifest's parent rather than from a
                # flag of its own: a second path is one a queue cannot translate for
                # a substrate that mounts the dataset somewhere else.
                request = load_request(ds.base_dir, graph_request)
                step_id = cast("str", step)
                if subset is not None and exec_id == request.execution_of(step_id):
                    fail(
                        f"--execution-id {exec_id} is the attempt the request assigned "
                        f"step {step_id!r}, whose run-log is the step's status. Run "
                        f"--probe or --step-entries under an id of its own.",
                        code=2,
                    )
                log(f"[mosaic] execution_id={exec_id} running step {step_id}")
                with stdout_to_stderr():
                    outcome = execute_step(
                        ds,
                        request,
                        step_id,
                        execution_id=exec_id,
                        overwrite=overwrite,
                        refit=refit,
                        owner=owner,
                        cancel_token=token,
                        parallel=parallel,
                        subset=subset,
                    )
                excluded = _excluded_entries(ds, exec_id)
                payload = {
                    "execution_id": exec_id,
                    "request_id": request.request_id,
                    "step": outcome.step_id,
                    "run_id": outcome.run_id,
                    "status": attempt_outcome(
                        "finished", len(outcome.failed_entries), len(excluded)
                    ),
                    "state": outcome.state,
                    "cache_hit": outcome.state in ("cached", "bound", "unread"),
                    "covered": outcome.covered,
                    "target": outcome.target,
                    "failed_entries": list(outcome.failed_entries),
                    "entries_excluded": len(excluded),
                    "excluded_entries": excluded,
                    "subset": outcome.subset,
                    "entries_asked": [
                        entry_token(group, sequence)
                        for group, sequence in outcome.entries_asked
                    ],
                    **_unmatched_counts(ds, exec_id),
                }
            elif feature is not None:
                # Only the build of a definition loads its source. The run reads the
                # sidecars. A definition it builds is therefore the only one imported.
                with definition_scope(ds, load=is_definition_slug(feature)):
                    feat = build_feature(
                        feature, load_json_arg(inputs), params_dict, as_json=as_json
                    )
                from mosaic.core.pipeline.run import run_feature

                log(f"[mosaic] execution_id={exec_id} running {feature}")
                with stdout_to_stderr(), parents_dropped_for_job(parents_dropped):
                    result = run_feature(
                        ds,
                        feat,
                        scope=None if scope.is_unset else scope,
                        overwrite=overwrite,
                        refit=refit,
                        tracks_run_id=tracks_run_id,
                        labels_run_id=labels_run_id,
                        tag_revision=chosen.tag_revision,
                        execution_id=exec_id,
                        owner=owner,
                        cancel_token=token,
                        parallel_workers=None if parallel is None else parallel.workers,
                        parallel_mode="thread" if parallel is None else parallel.mode,
                        min_free_memory_fraction=(
                            0.0
                            if parallel is None
                            else parallel.min_free_memory_fraction
                        ),
                        admission_margin=(
                            0.0 if parallel is None else parallel.admission_margin
                        ),
                    )
                # "partial" rather than "finished" when entities were lost. It is
                # deliberately not a new *terminal* status: `partial` is absent from
                # `runlog.TERMINAL_STATUSES` on purpose, because mosaic-api's sweeper
                # treats that set as terminal and would reap a live run. The exit code
                # stays 0, so `terminal_status_for_exit` still records `finished` in
                # the ledger -- with `entries_failed` and the per-entity errors
                # alongside it, which is what a reader needs and what stderr could
                # never carry under the queue.
                payload = {
                    "execution_id": result.execution_id,
                    "feature": result.feature,
                    "run_id": result.run_id,
                    "status": attempt_outcome(
                        "finished", len(result.failed_entries) + len(parents_dropped)
                    ),
                    "cache_hit": result.cache_hit,
                    "failed_entries": list(result.failed_entries),
                    "entries_written": result.entries_written,
                    **_unmatched_counts(ds, exec_id),
                    **_parents_dropped_fields(parents_dropped),
                }
            else:
                if inputs is not None:
                    fail(
                        "--inputs is not supported with --kind (ops declare inputs in Params)."
                    )
                if tracks_run_id is not None or labels_run_id is not None:
                    fail(
                        "--tracks-run-id / --labels-run-id are not supported with --kind; "
                        "an op produces these rather than reading them."
                    )
                op_kind = cast("str", kind)
                from mosaic.core.pipeline.ops import run_op

                log(f"[mosaic] execution_id={exec_id} running {op_kind}")
                # A conversion reports the names its files turned out not to hold.
                names = names_checked_after_conversion(
                    scope,
                    assumed=_dropped_entries(parents_dropped),
                    selection=chosen.selections.get("", ""),
                )
                with (
                    stdout_to_stderr(),
                    parents_dropped_for_job(parents_dropped),
                    names,
                ):
                    run_id = run_op(
                        ds,
                        op_kind,
                        params_dict or {},
                        scope=scope,
                        overwrite=overwrite,
                        republish=republish,
                        execution_id=exec_id,
                        owner=owner,
                        cancel_token=token,
                        parallel=parallel,
                    )
                facts = attempt_facts(ds, exec_id)
                payload = {
                    "execution_id": exec_id,
                    "kind": op_kind,
                    "run_id": run_id,
                    **facts,
                    **_unmatched_counts(ds, exec_id),
                    **_parents_dropped_fields(parents_dropped),
                }
        except Cancelled:
            if as_json:
                emit_json({"execution_id": exec_id, "status": "cancelled"})
            else:
                log(f"[mosaic] cancelled {exec_id}")
            raise typer.Exit(code=130) from None
        except Refusal as refusal:
            # A step declining to run, a tracker refusing a file's codec, or the wait
            # for a parent's commit. A reserved exit code rather than a new terminal
            # status: that set is read by three repositories and mosaic-api's sweeper
            # reaps it, so the ledger row stays ``failed`` and the reason is recorded in
            # ``error_json``. The run-log of a step or a tracker holds it. The wait for
            # a parent's commit of a --feature or --kind run ends before the run-log
            # opens, as a scope refusal does, so the exit code and the --json report
            # carry the reason and the attempt has no run-log.
            exit_refused(exec_id, refusal, step_id=step or "", as_json=as_json)
        except ScopeRefused as refusal:
            # The checker owns the sentence; this command owns the flags that answer it.
            message = with_command_line_scope(str(refusal), RUN_SCOPE_FLAGS_REMEDY)
            fail_classified(refusal, as_json=as_json, message=message, step=step or "")
        except ClassifiedError as error:
            # Before the arms below, whose bases a classified error may also have,
            # so that --json reports its kind.
            fail_classified(error, as_json=as_json, step=step or "")
        except KeyError as exc:
            fail(str(exc))
        except ImportError as exc:
            fail(
                f"Missing optional dependency for this operation: {exc}. "
                "Install the matching extra (e.g. pip install "
                "'mosaic-behavior[deep-learning]')."
            )
        except FileNotFoundError as exc:
            fail(str(exc))
        except OSError as exc:
            # An attempt that wrote a run-log began, and its failure is recorded and
            # keeps its traceback. One that has no run-log never began: the process
            # claim of the id, taken before the run-log opens, could not be taken.
            if read_run(run_log_dir_for(ds), exec_id) is not None:
                raise
            fail(f"[mosaic] {type(exc).__name__}: {exc}")
        except ValidationError as exc:
            fail(f"Invalid params: {terse(exc)}")
        except ValueError as exc:
            # An invalid input chain (a Result that is not track-shaped), and
            # anything else raised as a plain ValueError. The two ValueError
            # subclasses this command answers in its own words -- ValidationError
            # and ScopeRefused -- are caught above. This arm takes the rest, and
            # renders it as a message rather than a traceback.
            fail(str(exc))

    if as_json:
        emit_json(payload)
    else:
        render_kv(payload)


def _dropped_entries(dropped: Sequence[DroppedEntry]) -> set[Entry]:
    """The ``(group, sequence)`` of each entry that the parents' commits dropped."""
    return {(item.entry[0], item.entry[1]) for item in dropped}


def _refuse_unknown_scope(
    ds: Dataset,
    chosen: ResolvedChoices,
    kind: str | None,
    params: dict[str, object] | None,
    *,
    parents_dropped: Sequence[DroppedEntry],
) -> None:
    """Refuse a feature or op run whose scope names what the dataset lacks.

    An entry that a parent's commit dropped is reported as dropped instead. A
    ``convert-tracks`` run lists the entries of a file that names none only when
    it reads it, so it does not refuse a name such a file may hold. It reports one
    that the file turns out not to hold once it has read it.
    """
    from mosaic.core._scope_names import (
        conversion_run_files,
        corrected_entries,
        refuse_unknown_names,
    )

    pending = []
    assumed = _dropped_entries(parents_dropped)
    if kind == "convert-tracks":
        from mosaic.core.pipeline.convert_ops import ConvertTracksParams

        try:
            built = ConvertTracksParams.model_validate(params or {})
        except ValueError:
            # The run reports params that do not build.
            return
        pending = conversion_run_files(ds, built.source_format, built.group_from)
        if pending is None:
            return
        assumed |= corrected_entries(ds, built.source_format)
    refuse_unknown_names(
        ds,
        chosen.scope,
        pending=pending,
        assumed=assumed,
        selection=chosen.selections.get("", ""),
    )


def _name_rows_batch(rows_batch: str | None) -> None:
    """Put this process in attempt mode in the batch *rows_batch* names.

    The name is checked as ``MOSAIC_ROWS_BATCH`` is checked, and the command exits 2
    on one that is no batch, before it opens the dataset.

    Args:
        rows_batch: The ``--rows-batch`` value, ``None`` when the flag is absent.
    """
    if rows_batch is None:
        return
    from mosaic.core.pipeline.index_commit import ROWS_BATCH_VARIABLE
    from mosaic.core.pipeline.rows_file import check_batch_name

    try:
        check_batch_name(rows_batch)
    except ValueError as exc:
        fail(f"--rows-batch: {exc}", code=2)
    os.environ[ROWS_BATCH_VARIABLE] = rows_batch


def _name_after_batches(after_batch: list[str] | None) -> None:
    """Add the batches *after_batch* names to those ``MOSAIC_AFTER_BATCHES`` names.

    The variable is checked whether or not the flag is given, and each flag value is
    checked as the variable is. The command exits 2 on a name that is no batch, before
    it opens the dataset.

    Args:
        after_batch: The ``--after-batch`` values, ``None`` when the flag is absent.
    """
    held = after_batches_or_exit()
    if not after_batch:
        return
    from mosaic.core.pipeline.parent_commits import AFTER_BATCHES_VARIABLE
    from mosaic.core.pipeline.rows_file import check_batch_name

    try:
        for name in after_batch:
            check_batch_name(name)
    except ValueError as exc:
        fail(f"--after-batch: {exc}", code=2)
    os.environ[AFTER_BATCHES_VARIABLE] = ",".join(dict.fromkeys([*held, *after_batch]))


_DROPPED_LISTED: Final = 20
"""How many dropped entries the report names. The run-log of the run lists them all."""


def _report_parents_dropped(dropped: Sequence[DroppedEntry]) -> None:
    """Print the entries that the parents' commits dropped from the run's scope.

    A count and one line per entry, naming its run and, when it has one, its index.
    Nothing prints for none. The run goes on whatever is reported: a plain run does
    not refuse a shortfall, as a pipeline step does.
    """
    if not dropped:
        return
    from mosaic.core.entry import entry_label

    count = len(dropped)
    noun = "entry" if count == 1 else "entries"
    log(
        f"[mosaic] parent commits dropped {count} {noun} in this run's scope. "
        f"The commit's entries_dropped lists them:"
    )
    for item in dropped[:_DROPPED_LISTED]:
        where = f" in {item.index}" if item.index else ""
        log(f"[mosaic]   {entry_label(item.entry)}: run {item.run_id}{where}")
    if count > _DROPPED_LISTED:
        log(f"[mosaic]   and {count - _DROPPED_LISTED} more, listed in the run-log")


def _parents_dropped_fields(dropped: Sequence[DroppedEntry]) -> dict[str, object]:
    """The payload field for the entries the parents' commits dropped from the scope.

    ``parents_dropped`` is always present, empty when the parents dropped none. A
    reader need not tell an absent key from an empty one. The run-log of a run that
    lost entries folds to ``partial``, and the payload's status follows it.

    Args:
        dropped: The entries of the run's scope that the parents' commits dropped.
    """
    return {"parents_dropped": dropped_entry_fields(dropped)}


def _excluded_entries(ds: Dataset, execution_id: str) -> list[dict[str, object]]:
    """The entries that a step's attempt was computed without, from its run-log."""
    from mosaic.core.pipeline.graph import excluded_entry_wire

    page = read_entries_excluded(run_log_dir_for(ds), execution_id)
    return [excluded_entry_wire(item).model_dump(mode="json") for item in page["items"]]


def _unmatched_counts(ds: Dataset, execution_id: str) -> dict[str, int]:
    """The entries a merge left rows or entries out of, from the attempt's run-log.

    The run reports them as it reports ``entries_written``: through the log, which
    the queue leaves as the only record of what the child did.
    ``entries_rows_unmatched`` counts the entries that had rows dropped, and
    ``entries_unmatched`` the entries that the run lost before any ran: those
    the inputs' intersection left out, those whose tracks are of unknown
    camera, and those of an op's scope that hold no table of the source variant
    it names. An attempt with no log reports 0 of each.
    """
    snapshot = read_run(run_log_dir_for(ds), execution_id)
    if snapshot is None:
        return {"entries_rows_unmatched": 0, "entries_unmatched": 0}
    return {
        "entries_rows_unmatched": snapshot["entries_rows_unmatched"],
        "entries_unmatched": snapshot["entries_unmatched"],
    }


def _refuse_parallel_flags_of_serial_op(kind: str) -> None:
    """Fail when *kind* names a registered op that computes its entries in turn.

    A kind that names no op passes, and the run reports it as unknown.

    Args:
        kind: The ``--kind`` value.
    """
    from mosaic.core.pipeline.graph.resolve import op_class_for_kind
    from mosaic.core.pipeline.ops import OPS

    op_cls = op_class_for_kind(kind)
    if op_cls is None or op_cls.parallelizable:
        return
    parallelizable = sorted(name for name, cls in OPS.items() if cls.parallelizable)
    fail(
        "--workers, --parallel-mode, --min-free-memory-fraction and "
        "--admission-margin are used with --feature, --graph-request or a --kind "
        f"that computes entries at once ({', '.join(parallelizable)}). "
        f"{kind} computes its entries in turn."
    )


def _step_subset(
    probe: int | None,
    step_entries: list[str] | None,
    *,
    graph_request: str | None,
    execution_id: str | None,
    parallel_named: bool,
    overwrite: bool,
    refit: bool,
) -> StepSubset | None:
    """Return the subset that ``--probe`` or ``--step-entries`` names, or fail.

    Args:
        probe: The ``--probe`` value.
        step_entries: The ``--step-entries`` values.
        graph_request: The ``--graph-request`` value.
        execution_id: The ``--execution-id`` value.
        parallel_named: Whether any parallel flag was given.
        overwrite: The ``--overwrite`` value.
        refit: The ``--refit`` value.

    Returns:
        The subset, ``None`` when neither flag is given.
    """
    if probe is None and step_entries is None:
        return None
    if probe is not None and step_entries is not None:
        fail("--probe and --step-entries name two subsets; give one.", code=2)
    flag = "--probe" if probe is not None else "--step-entries"
    if refit:
        fail(
            f"--refit fits the step again over its whole attempt, so it is not "
            f"used with {flag}, which computes some of the step's entries.",
            code=2,
        )
    if graph_request is None:
        fail(
            f"{flag} runs some entries of a step, with --graph-request and --step.",
            code=2,
        )
    if execution_id is None:
        fail(
            f"{flag} runs under an attempt of its own. Name it with --execution-id, "
            f"an id other than the one the request assigned the step.",
            code=2,
        )
    from mosaic.core.entry import parse_entry_tokens
    from mosaic.core.pipeline.graph.subset import (
        MAX_PROBE_ENTRIES,
        NamedSubset,
        ProbeSubset,
    )

    if probe is None:
        return NamedSubset(entries=tuple(parse_entry_tokens(step_entries)))
    if parallel_named or overwrite:
        fail(
            "--probe sets its own workers and keeps the outputs it computes, so "
            "--workers, --parallel-mode, --min-free-memory-fraction, "
            "--admission-margin and --overwrite are not used with it.",
            code=2,
        )
    if not 1 <= probe <= MAX_PROBE_ENTRIES:
        fail(f"--probe takes 1 to {MAX_PROBE_ENTRIES} entries, not {probe}.", code=2)
    return ProbeSubset(count=probe)
