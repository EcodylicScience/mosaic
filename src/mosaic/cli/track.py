"""``mosaic track <kind>``: run an integrated tracker with flags instead of JSON.

``mosaic run --kind trex --params '{...}'`` can already do this, and is what the
executor shells out to. This is the same path with the params spelled as flags,
because a person typing a tracker invocation should not have to hand-write JSON.

**The flags are derived, never declared.** They come from the op's Pydantic
``Params`` schema, so a tracker that adds a knob gets a flag for it, and one that
renames a knob renames the flag, without this file being touched. That is the
whole reason ``mosaic trex`` is gone: it was 211 hand-wired lines that could
drift from the params they mirrored, and had no equivalent for SLEAP or
Lightning Pose.

**Placement is not a flag.** Which conda environment or binary a tool lives at is
a property of the machine, so it is read from ``MOSAIC_<TOOL>_CONDA_ENV`` /
``MOSAIC_<TOOL>_BIN`` (and ``MOSAIC_TREX_DISPLAY``) rather than typed here. A run
identifier must not depend on where the tool was installed, and a queued job's
recorded params must not carry a path that is valid on exactly one machine.
"""

from __future__ import annotations

import json
from pathlib import Path, PurePath
from types import UnionType
from typing import Annotated, Literal, TypeAliasType, Union, get_args, get_origin

import typer
from pydantic import ValidationError

from mosaic.cli._context import attempt_facts, load_dataset
from mosaic.cli._io import (
    emit_json,
    exit_refused,
    fail,
    fail_classified,
    log,
    parse_entries,
    stdout_to_stderr,
)
from mosaic.cli._render import render_kv
from mosaic.core.scope import Scope
from mosaic.core.strict_model import terse

__all__ = ["read_set_value", "track_command", "tracker_kinds"]


def tracker_kinds() -> list[str]:
    """Every registered op that is an integrated tracker, sorted.

    Read from the roots table rather than a list here, so a tracker that lands
    is runnable through this command on the day its row does.
    """
    from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS
    from mosaic.tracking import register_ops

    register_ops()
    from mosaic.core.pipeline.ops import OPS

    return sorted(
        key
        for key, root in TRACKING_ROOTS.items()
        if root.retention == "tracker" and key in OPS
    )


def read_set_value(raw: str, annotation: object) -> object:
    """Read the value of one ``--set key=value`` token.

    JSON first, so a number, a list, a mapping or a null can be given verbatim.
    A bare word that is not valid JSON stays the string it looks like, because
    quoting every string on a command line would be its own annoyance. A number
    or a boolean also stays the text typed when the parameter takes a string and
    no number, such as a camera serial. Pydantic validates the result against
    the field's declared type, so a value of the wrong shape is refused by name.

    Args:
        raw: The text after the ``=``.
        annotation: The type that the parameter's field declares.
    """
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return raw
    if not isinstance(value, int | float):
        return value
    taken = _scalar_types(annotation)
    if str not in taken or taken & {int, float} or type(value) in taken:
        return value
    return raw


def _scalar_types(annotation: object) -> set[type]:
    """Return which of ``str``, ``int``, ``float`` and ``bool`` *annotation* takes.

    A path takes a string. Any other type takes none of the four.
    """
    if isinstance(annotation, TypeAliasType):
        return _scalar_types(annotation.__value__)
    origin = get_origin(annotation)
    members: tuple[object, ...] = get_args(annotation)
    if origin is Annotated:
        return _scalar_types(members[0])
    if origin is Literal:
        return {type(member) for member in members}
    if origin in (Union, UnionType):
        return {taken for member in members for taken in _scalar_types(member)}
    if not isinstance(annotation, type):
        return set()
    if issubclass(annotation, PurePath):
        return {str}
    for scalar in (str, bool, int, float):
        if issubclass(annotation, scalar):
            return {scalar}
    return set()


def track_command(
    kind: Annotated[
        str,
        typer.Argument(help="Which tracker to run, e.g. 'trex', 'sleap', 'litpose'."),
    ],
    manifest: Annotated[
        Path,
        typer.Option(
            "--manifest", "-m", help="Path to the dataset manifest (dataset.yaml)."
        ),
    ],
    set_: Annotated[
        list[str] | None,
        typer.Option(
            "--set",
            help=(
                "A tracker parameter, as key=value (repeatable). Values are read "
                "as JSON when they parse as JSON, else as a string. A parameter "
                "that takes a string and no number keeps the text typed. Run "
                "'mosaic tracking describe <kind>' for the available keys."
            ),
        ),
    ] = None,
    groups: Annotated[
        list[str] | None, typer.Option("--groups", help="Scope to these groups.")
    ] = None,
    sequences: Annotated[
        list[str] | None, typer.Option("--sequences", help="Scope to these sequences.")
    ] = None,
    entries: Annotated[
        list[str] | None,
        typer.Option(
            "--entries",
            help="Scope to group:sequence pairs (repeatable). A bare token is a "
            "sequence in the empty group.",
        ),
    ] = None,
    overwrite: Annotated[bool, typer.Option("--overwrite")] = False,
    republish: Annotated[
        bool,
        typer.Option(
            "--republish",
            help=(
                "Rebuild each entry's tracks table from the tracker's existing "
                "output without running the tracker. Pass the original run's "
                "--set values: they name the run being republished."
            ),
        ),
    ] = False,
    convert_to_tracks: Annotated[
        bool, typer.Option("--convert-to-tracks/--no-convert-to-tracks")
    ] = True,
    idle_timeout: Annotated[
        float,
        typer.Option(
            "--idle-timeout",
            help="Kill a phase after this many seconds with no output from the tool.",
        ),
    ] = 900,
    max_runtime: Annotated[
        float | None,
        typer.Option("--max-runtime", help="Optional absolute wall-clock ceiling."),
    ] = None,
    owner: Annotated[str, typer.Option("--owner")] = "",
    execution_id: Annotated[
        str | None,
        typer.Option("--execution-id", help="Reuse an externally minted ULID."),
    ] = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit one JSON object on stdout.")
    ] = False,
) -> None:
    """Run an integrated tracker over scoped videos, bridging results into tracks/."""
    from mosaic.core.pipeline._utils import new_execution_id
    from mosaic.core.pipeline.ops import OPS, run_op
    from mosaic.core.pipeline.job import CancelToken, Cancelled, install_signal_handler
    from mosaic.core.pipeline.error_kind import ClassifiedError
    from mosaic.core.pipeline.refusal import Refusal

    known = tracker_kinds()
    if kind not in known:
        fail(f"Unknown tracker {kind!r}; registered trackers are {', '.join(known)}.")

    ds = load_dataset(manifest)
    fields = OPS[kind].Params.model_json_schema().get("properties", {})
    declared = {
        field.alias or name: field.annotation
        for name, field in OPS[kind].Params.model_fields.items()
    }

    # --groups and --sequences are a cross product, and a group named with no
    # sequence means every sequence in it, which only the media index can
    # answer. run_op enumerates that against the index; the selector is checked
    # here so an --entries named beside either of the other two becomes a
    # message rather than a traceback, the way every other failure of this
    # command does. A missing index is caught by the FileNotFoundError handler
    # on the run_op call below and reads the same way.
    try:
        scope = Scope(
            entries=parse_entries(entries) or None,
            groups=groups or None,
            sequences=sequences or None,
        )
    except ValidationError as exc:
        fail(f"{kind} run failed: {terse(exc)}")
    params: dict[str, object] = {
        "convert_to_tracks": convert_to_tracks,
        "idle_timeout": idle_timeout,
        "max_runtime": max_runtime,
    }
    for token in set_ or []:
        key, separator, value = token.partition("=")
        if not separator:
            fail(f"Invalid --set value {token!r}; expected key=value.")
        if key not in fields:
            available = ", ".join(sorted(fields))
            fail(f"{kind} has no parameter {key!r}. Available: {available}.")
        params[key] = read_set_value(value, declared.get(key))

    exec_id = execution_id or new_execution_id()
    token_ = CancelToken()
    install_signal_handler(token_)
    log(f"[mosaic] execution_id={exec_id} running {kind}")

    try:
        with stdout_to_stderr():
            run_id = run_op(
                ds,
                kind,
                params,
                scope=scope,
                overwrite=overwrite,
                republish=republish,
                execution_id=exec_id,
                owner=owner,
                cancel_token=token_,
            )
    except Cancelled:
        if as_json:
            emit_json({"execution_id": exec_id, "status": "cancelled"})
        else:
            log(f"[mosaic] cancelled {exec_id}")
        raise typer.Exit(code=130) from None
    except Refusal as refusal:
        exit_refused(exec_id, refusal, as_json=as_json)
    except ClassifiedError as error:
        fail_classified(error, as_json=as_json, message=f"{kind} run failed: {error}")
    except (ImportError, FileNotFoundError) as exc:
        fail(f"{kind} run failed: {exc}")
    except ValueError as exc:
        # A request the tracker cannot honor -- a republish combined with
        # --overwrite or --no-convert-to-tracks -- and anything else raised as a
        # plain ValueError, rendered as a message rather than a traceback.
        fail(f"{kind} run failed: {exc}")

    payload: dict[str, object] = {
        "execution_id": exec_id,
        "kind": kind,
        "run_id": run_id,
        **attempt_facts(ds, exec_id),
    }
    if as_json:
        emit_json(payload)
    else:
        render_kv(payload)
