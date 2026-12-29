"""``mosaic features describe <slug>``: one feature's params as a table."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import Annotated, Literal

import typer

from mosaic.cli._context import definitions_of
from mosaic.cli._features import feature_class_for_slug
from mosaic.cli._io import emit_json
from mosaic.cli._render import render_step_type_detail
from mosaic.cli.features.helpers import (
    definition_helper_digests,
    json_with_helpers,
)
from mosaic.cli.tags import DefinitionsManifestOption

DescribeDetail = Literal["fields", "schema"]
"""How much of a step type's params ``--detail`` prints."""

DetailOption = Annotated[
    DescribeDetail,
    typer.Option(
        "--detail",
        help=(
            "'fields' prints a row per params field, nested ones as dotted "
            "paths. 'schema' also prints the params JSON Schema."
        ),
    ),
]


def describe_command(
    slug: Annotated[str, typer.Argument(help="Feature slug, e.g. 'speed-angvel'.")],
    detail: DetailOption = "fields",
    manifest: DefinitionsManifestOption = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the description as JSON.")
    ] = False,
) -> None:
    """Describe one feature: its params and the columns it reads and writes.

    Also names its version, category and lane, what it consumes, whether its
    output depends on its scope, what the installation lacks to run it, and any
    use its license forbids. Each params field is a row, nested ones as dotted
    paths; ``--detail schema`` adds the params JSON Schema.

    With --manifest the slug may be def:<name>, the current version of a feature
    definition of the dataset, or def:<name>@<digest>, one stored version, named by
    12 or more characters of its digest. It is described from its stored sidecar
    without importing its source. A definition's helper files are named as
    <helper>@<12 characters of its SHA-256>, and under --json `definition` maps
    each name to the full SHA-256 in `helpers`.
    """
    from mosaic.core.pipeline.graph import step_type_detail

    with definitions_of(manifest):
        _ = feature_class_for_slug(slug, as_json=as_json)
        with _listed_name(slug) as step_type:
            described = step_type_detail(step_type, detail=detail)
        definition = described.definition
        helpers = None if definition is None else definition_helper_digests(definition)
    if as_json:
        emit_json(json_with_helpers(described, helpers))
    else:
        render_step_type_detail(described, helpers=helpers)


@contextmanager
def _listed_name(slug: str) -> Generator[str]:
    """The catalog's name for *slug*, listed at the version the slug names.

    The catalog names a definition def:<name> and lists the version that the
    definition scope pins, so the block pins the version of a def: slug.
    """
    from mosaic.core.pipeline.definitions.scope import (
        definition_scope,
        resolve_definition_slug,
    )
    from mosaic.core.pipeline.definitions.store import is_definition_slug

    if not is_definition_slug(slug):
        yield slug
        return
    name, digest = resolve_definition_slug(slug)
    with definition_scope(None, load=False, pins={name: digest}):
        yield f"def:{name}"
