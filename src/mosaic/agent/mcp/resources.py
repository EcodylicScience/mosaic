"""The resources that the local server offers, and how each one is read.

A resource is a document a client reads by URI: the agent guide in parts, the step-type
catalog, the parameter help cards, and per dataset its manifest, inventory, stored
recipes, requests, attempts, run-logs, recorded params, run reports and the previews
of declared run tables. :data:`RESOURCES` declares each by its URI template. The
server matches a URI against the templates and calls the spec's reader with the
variables that the match bound. A reader returns the text and its media type, or raises
:class:`~mosaic.agent.mcp.local.ToolFailure` with the envelope that names the
fault. It may instead let a :class:`~mosaic.core.pipeline.error_kind.ClassifiedError`
of the library propagate, which the server's binding turns into the same envelope.

The module imports no MCP SDK, and imports the library inside its readers.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal

from pydantic import BaseModel

from mosaic.core.pipeline.artifact_kinds import (
    ARTIFACT_STATUSES,
    ArtifactKind,
    ArtifactStatus,
    is_artifact_kind,
    is_artifact_status,
)
from mosaic.core.pipeline.error_envelope import ErrorEnvelope

from .guide_parts import guide_contents, guide_parts
from .local import LocalBackend, ToolFailure
from .spec import (
    MAX_PAGE_SIZE,
    MAX_PREVIEW_ROWS,
    PREVIEW_DEFAULT_ROWS,
    PREVIEW_MAX_COLUMNS,
    GetInventoryInput,
    GetRequestStatusInput,
)

if TYPE_CHECKING:
    from mosaic.core.json_value import JsonValue

__all__ = [
    "DEFAULT_LOG_TAIL",
    "MAX_LOG_TAIL",
    "RESOURCES",
    "MimeType",
    "ResourceSpec",
    "ResourceText",
    "UriVariables",
]

type UriVariables = Mapping[str, str | Sequence[str]]
"""The variables that matching a URI against a template binds."""

type MimeType = Literal["application/json", "application/x-ndjson", "text/markdown"]
"""The media type of a resource's text."""

DEFAULT_LOG_TAIL: Final = 50
"""The run-log lines that a log resource returns when its URI names no ``tail``."""

MAX_LOG_TAIL: Final = 1000
"""The most run-log lines that a log resource returns."""

_SEGMENT: Final = re.compile(r"^(?!\.{1,2}$)[^/\\\x00]+$")
"""One path component: no separator, no NUL, and neither ``.`` nor ``..``."""


@dataclass(frozen=True, slots=True)
class ResourceText:
    """A resource as read: its text and the media type of the text.

    Attributes:
        text: The document.
        mime_type: Its media type.
    """

    text: str
    mime_type: MimeType


@dataclass(frozen=True, slots=True)
class ResourceSpec:
    """One resource or resource template that the server lists.

    Attributes:
        uri: The URI, or an RFC 6570 template of URIs.
        name: A short name for it.
        description: What it holds, written for a model.
        mime_type: The media type of its text.
        read: Reads it from the backend and the variables that the URI bound.
    """

    uri: str
    name: str
    description: str
    mime_type: MimeType
    read: Callable[[LocalBackend, UriVariables], ResourceText]

    @property
    def is_template(self) -> bool:
        """Whether :attr:`uri` names a family of resources by its variables."""
        return "{" in self.uri


def _json(document: JsonValue | BaseModel) -> ResourceText:
    """Return *document* as indented JSON text."""
    if isinstance(document, BaseModel):
        return ResourceText(document.model_dump_json(indent=2), "application/json")
    return ResourceText(json.dumps(document, indent=2), "application/json")


def _answered[T: BaseModel](result: T | ErrorEnvelope) -> T:
    """Return a tool's output, raising its envelope when it failed."""
    if isinstance(result, ErrorEnvelope):
        raise ToolFailure(result)
    return result


def _variable(variables: UriVariables, name: str) -> str:
    """Return the variable *name* as one path component.

    Raises:
        ToolFailure: It is absent, a list, or not one path component.
    """
    value = variables.get(name)
    if isinstance(value, str) and _SEGMENT.match(value):
        return value
    raise ToolFailure(
        ErrorEnvelope(
            kind="invalid",
            reason="invalid_uri",
            message=f"the URI's {name} is not one path component",
            detail={"variable": name},
        )
    )


def _listed(variables: UriVariables, name: str) -> list[str]:
    """Return the comma-separated values of the query variable *name*."""
    value = variables.get(name)
    if value is None:
        return []
    joined = value if isinstance(value, str) else ",".join(value)
    return [part for part in joined.split(",") if part]


def _not_found(what: str, detail: dict[str, JsonValue]) -> ToolFailure:
    return ToolFailure(
        ErrorEnvelope(
            kind="not_found",
            reason="resource_not_found",
            message=f"{what} does not exist",
            detail=detail,
        )
    )


def _guide_not_installed() -> ToolFailure:
    return _not_found("the agent guide of this installation", {})


def _read_guide(_backend: LocalBackend, _variables: UriVariables) -> ResourceText:
    try:
        return ResourceText(guide_contents(), "text/markdown")
    except FileNotFoundError as error:
        raise _guide_not_installed() from error


def _read_guide_part(_backend: LocalBackend, variables: UriVariables) -> ResourceText:
    section = _variable(variables, "section")
    try:
        parts = guide_parts()
    except FileNotFoundError as error:
        raise _guide_not_installed() from error
    for part in parts:
        if part.name == section:
            return ResourceText(part.text, "text/markdown")
    raise _not_found(
        f"part {section} of the agent guide",
        {"sections": [part.name for part in parts]},
    )


def _read_catalog(backend: LocalBackend, _variables: UriVariables) -> ResourceText:
    return _json(backend.catalog())


def _read_catalog_entry(backend: LocalBackend, variables: UriVariables) -> ResourceText:
    return _json(backend.step_type_entry(_variable(variables, "name")))


def _read_help_card(_backend: LocalBackend, variables: UriVariables) -> ResourceText:
    from mosaic.core.pipeline.graph import read_help_cards

    return _json(read_help_cards(_variable(variables, "name")))


def _read_manifest(backend: LocalBackend, variables: UriVariables) -> ResourceText:
    from mosaic.core.manifest import manifest_payload, read_manifest

    dataset = backend.dataset(_variable(variables, "id"))
    return _json(manifest_payload(read_manifest(dataset.manifest_path)))


def _read_inventory(backend: LocalBackend, variables: UriVariables) -> ResourceText:
    kinds = _listed(variables, "kind")
    statuses = _listed(variables, "status")
    known_kinds: list[ArtifactKind] = [kind for kind in kinds if is_artifact_kind(kind)]
    known_statuses: list[ArtifactStatus] = [
        status for status in statuses if is_artifact_status(status)
    ]
    unknown = sorted({*kinds} - {*known_kinds} | {*statuses} - {*known_statuses})
    if unknown:
        raise ToolFailure(
            ErrorEnvelope(
                kind="invalid",
                reason="invalid_uri",
                message=f"no artifact kind or status is named {', '.join(unknown)}",
                detail={"unknown": list(unknown)},
            )
        )
    status_not: list[ArtifactStatus] = (
        [status for status in ARTIFACT_STATUSES if status not in known_statuses]
        if known_statuses
        else []
    )
    request = GetInventoryInput(
        dataset=_variable(variables, "id"),
        kinds=known_kinds or None,
        status_not=status_not,
        limit=MAX_PAGE_SIZE,
    )
    return _json(backend.inventory_document(request))


def _read_recipe(backend: LocalBackend, variables: UriVariables) -> ResourceText:
    from mosaic.core.pipeline.graph import load_recipe, recipe_path

    dataset = backend.dataset(_variable(variables, "id"))
    digest = _variable(variables, "digest")
    try:
        recipe = load_recipe(recipe_path(dataset.base_dir, digest))
    except FileNotFoundError as error:
        raise _not_found(f"recipe {digest}", {"digest": digest}) from error
    except ValueError as error:
        raise ToolFailure(
            ErrorEnvelope(
                kind="invalid",
                reason="recipe_unreadable",
                message=f"recipe {digest} does not read: {error}",
                detail={"digest": digest},
            )
        ) from error
    return _json(recipe.model_dump(mode="json"))


def _read_request(backend: LocalBackend, variables: UriVariables) -> ResourceText:
    from mosaic.core.pipeline.cancel import read_request

    uuid = _variable(variables, "id")
    request_id = _variable(variables, "rid")
    dataset = backend.dataset(uuid)
    status = _answered(
        backend.get_request_status(
            GetRequestStatusInput(dataset=uuid, request_id=request_id, brief=False)
        )
    )
    request = read_request(dataset.base_dir, request_id)
    return _json(
        {
            "request": request.model_dump(mode="json"),
            "status": status.model_dump(mode="json"),
        }
    )


def _read_run(backend: LocalBackend, variables: UriVariables) -> ResourceText:
    from mosaic.core.pipeline.graph import run_status_wire

    dataset = backend.dataset(_variable(variables, "id"))
    execution_id = _variable(variables, "eid")
    found = run_status_wire(dataset.base_dir, execution_id)
    if found is None:
        raise _not_found(f"attempt {execution_id}", {"execution_id": execution_id})
    return _json(found)


def _read_run_log(backend: LocalBackend, variables: UriVariables) -> ResourceText:
    from mosaic.runlog import run_log_lines, run_log_path

    dataset = backend.dataset(_variable(variables, "id"))
    execution_id = _variable(variables, "eid")
    tail = _bounded_int(
        variables, "tail", default=DEFAULT_LOG_TAIL, maximum=MAX_LOG_TAIL
    )
    path = run_log_path(dataset.base_dir, execution_id)
    try:
        lines, _ = run_log_lines(path.read_bytes())
    except FileNotFoundError as error:
        raise _not_found(
            f"the run-log of attempt {execution_id}", {"execution_id": execution_id}
        ) from error
    kept = lines[-tail:] if tail else []
    return ResourceText("".join(f"{line}\n" for line in kept), "application/x-ndjson")


def _bounded_int(
    variables: UriVariables, name: str, *, default: int, maximum: int
) -> int:
    """Return the query variable *name*, *default* when the URI names none.

    Raises:
        ToolFailure: It is not a whole number from 0 to *maximum*.
    """
    given = _listed(variables, name)
    if not given:
        return default
    if len(given) == 1 and given[0].isdecimal() and int(given[0]) <= maximum:
        return int(given[0])
    raise ToolFailure(
        ErrorEnvelope(
            kind="invalid",
            reason="invalid_uri",
            message=f"{name} is a whole number from 0 to {maximum}",
            detail={"variable": name},
        )
    )


def _read_params(backend: LocalBackend, variables: UriVariables) -> ResourceText:
    from mosaic.core.pipeline.inventory.params import read_linked_run_params
    from mosaic.core.pipeline.verified_view import display_reads

    dataset = backend.dataset(_variable(variables, "id"))
    kind = _variable(variables, "kind")
    if kind != "feature":
        raise ToolFailure(
            ErrorEnvelope(
                kind="invalid",
                reason="invalid_uri",
                message=(
                    f"artifacts of kind {kind} record no params.json that this "
                    "resource reads; it reads feature runs. get_inventory reports "
                    "the params of every artifact by its ref"
                ),
                detail={"variable": "kind"},
            )
        )
    name = _variable(variables, "name")
    run_id = _variable(variables, "run_id")
    # The resource shows the file, so a sidecar that its generation record does
    # not match is returned as it is, at once.
    with display_reads():
        read = read_linked_run_params(dataset, name, run_id)
    params = (
        None
        if read.params is None
        else read.params.model_dump(mode="json", by_alias=True)
    )
    return _json(
        {
            "kind": kind,
            "name": name,
            "run_id": run_id,
            "state": read.state,
            "error": read.error,
            "params": params,
        }
    )


def _read_report(backend: LocalBackend, variables: UriVariables) -> ResourceText:
    from mosaic.core.pipeline.storage_names import feature_slug_of
    from mosaic.core.pipeline.graph.resolve import feature_class_for_slug
    from mosaic.core.pipeline.inventory.params import (
        ReportTooLarge,
        read_linked_run_report,
    )

    dataset = backend.dataset(_variable(variables, "id"))
    name = _variable(variables, "name")
    run_id = _variable(variables, "run_id")
    slug = feature_slug_of(name)
    # A definition's class is declared from its sidecar in the dataset's scope,
    # which refuses it when the server does not allow feature definitions.
    with backend.definitions(dataset):
        cls = feature_class_for_slug(slug)
    report_file: object = getattr(cls, "report_file", None)
    if not isinstance(report_file, str):
        raise _not_found(
            f"a report of feature {slug!r}", {"name": name, "feature": slug}
        )
    try:
        report = read_linked_run_report(dataset, name, run_id, report_file)
    except ReportTooLarge as error:
        raise ToolFailure(
            ErrorEnvelope(
                kind="invalid",
                reason="result_too_large",
                message=str(error),
                detail={"name": name, "run_id": run_id, "size": error.size},
            )
        ) from error
    if report is None:
        raise _not_found(
            f"the report of run {run_id} of {name}",
            {"name": name, "run_id": run_id, "file": report_file},
        )
    return _json(
        {"name": name, "run_id": run_id, "file": report_file, "report": report}
    )


def _read_run_table(backend: LocalBackend, variables: UriVariables) -> ResourceText:
    from mosaic.core.pipeline.inventory.model import FeatureRunRef
    from mosaic.core.pipeline.preview import preview_run_table
    from mosaic.core.pipeline.run_tables import declared_tables_of_run
    from mosaic.core.pipeline.verified_view import display_reads

    dataset = backend.dataset(_variable(variables, "id"))
    name = _variable(variables, "name")
    run_id = _variable(variables, "run_id")
    table = _variable(variables, "table")
    limit = _bounded_int(
        variables, "limit", default=PREVIEW_DEFAULT_ROWS, maximum=MAX_PREVIEW_ROWS
    )
    # A definition's declaration comes from the sidecar of the version that wrote
    # the run, in the dataset's scope, which refuses it when the server does not
    # allow feature definitions.
    # The run's rows come from its index, read for display like any listing.
    with display_reads(), backend.definitions(dataset):
        declared = declared_tables_of_run(dataset, name, run_id)
        if table not in declared:
            raise _not_found(
                f"table {table} of run {run_id} of {name}",
                {
                    "name": name,
                    "run_id": run_id,
                    "table": table,
                    "tables": list(declared),
                },
            )
        preview = preview_run_table(
            dataset,
            FeatureRunRef(name, run_id),
            table,
            limit=limit,
            max_columns=PREVIEW_MAX_COLUMNS,
            listed="read",
        )
    return _json(preview)


_DATASET_URI: Final = "mosaic://dataset/{id}"

RESOURCES: Final[tuple[ResourceSpec, ...]] = (
    ResourceSpec(
        uri="mosaic://guide",
        name="guide",
        description=(
            "The contents list of the guide to mosaic for an agent: each part's name "
            "and what it answers. Read it, then only the part you need, at "
            "mosaic://guide/{section}."
        ),
        mime_type="text/markdown",
        read=_read_guide,
    ),
    ResourceSpec(
        uri="mosaic://guide/{section}",
        name="guide-section",
        description=(
            "One part of the guide to mosaic, by a name that mosaic://guide lists, "
            "such as running-features."
        ),
        mime_type="text/markdown",
        read=_read_guide_part,
    ),
    ResourceSpec(
        uri="mosaic://catalog",
        name="catalog",
        description=(
            "Every built-in feature and op a recipe may run, without params schemas. "
            "mosaic://catalog/{name} has one in full."
        ),
        mime_type="application/json",
        read=_read_catalog,
    ),
    ResourceSpec(
        uri="mosaic://catalog/{name}",
        name="step-type",
        description="One built-in feature or op in full, with its params schema.",
        mime_type="application/json",
        read=_read_catalog_entry,
    ),
    ResourceSpec(
        uri="mosaic://help/{name}",
        name="help-card",
        description=(
            "How to choose a parameter's value: what the setting does, how to choose "
            "it for one's own data, the value to start from and on what basis, how to "
            "check it and the mistake it invites. {name} is a card (wavelet.f_max), a "
            "parameter (individual-wavelet.f_max) or a step type (ffgroups, all its "
            "cards). Only some parameters have a card."
        ),
        mime_type="application/json",
        read=_read_help_card,
    ),
    ResourceSpec(
        uri=f"{_DATASET_URI}/manifest",
        name="manifest",
        description="A dataset's manifest, dataset.yaml, as JSON.",
        mime_type="application/json",
        read=_read_manifest,
    ),
    ResourceSpec(
        uri=f"{_DATASET_URI}/inventory{{?kind,status}}",
        name="inventory",
        description=(
            "The first 100 artifacts a dataset holds, narrowed to the "
            "comma-separated kinds and statuses the query names."
        ),
        mime_type="application/json",
        read=_read_inventory,
    ),
    ResourceSpec(
        uri=f"{_DATASET_URI}/recipes/{{digest}}",
        name="recipe",
        description="A recipe stored in a dataset, by its digest.",
        mime_type="application/json",
        read=_read_recipe,
    ),
    ResourceSpec(
        uri=f"{_DATASET_URI}/requests/{{rid}}",
        name="request",
        description="A submitted request and its status.",
        mime_type="application/json",
        read=_read_request,
    ),
    ResourceSpec(
        uri=f"{_DATASET_URI}/runs/{{eid}}",
        name="run",
        description="One attempt's status, as its run-log reports it.",
        mime_type="application/json",
        read=_read_run,
    ),
    ResourceSpec(
        uri=f"{_DATASET_URI}/runs/{{eid}}/log{{?tail}}",
        name="run-log",
        description=(
            f"The last lines of one attempt's JSON-lines run-log, {DEFAULT_LOG_TAIL} "
            f"unless tail names up to {MAX_LOG_TAIL}."
        ),
        mime_type="application/x-ndjson",
        read=_read_run_log,
    ),
    ResourceSpec(
        uri=f"{_DATASET_URI}/artifacts/{{kind}}/{{name}}/{{run_id}}/params",
        name="params",
        description=(
            "The params.json that a feature run recorded, by kind feature, its "
            "storage name and its run id."
        ),
        mime_type="application/json",
        read=_read_params,
    ),
    ResourceSpec(
        uri=f"{_DATASET_URI}/artifacts/feature/{{name}}/{{run_id}}/report",
        name="report",
        description=(
            "The report a feature run saved, such as evaluate-labels' "
            "metrics.json, by its storage name and its run id."
        ),
        mime_type="application/json",
        read=_read_report,
    ),
    ResourceSpec(
        uri=(
            f"{_DATASET_URI}/artifacts/feature/{{name}}/{{run_id}}"
            "/tables/{table}{?limit}"
        ),
        name="run-table",
        description=(
            "The bounded preview of a table that a feature run declares in its run "
            "root, such as evaluate-labels' confusion.parquet: its columns, row "
            f"count, statistics and the first rows, {PREVIEW_DEFAULT_ROWS} unless "
            f"limit names up to {MAX_PREVIEW_ROWS}. The table is named by file "
            "name, and a table the run does not declare is not found."
        ),
        mime_type="application/json",
        read=_read_run_table,
    ),
)
"""The resources and resource templates, in the order a server lists them."""
