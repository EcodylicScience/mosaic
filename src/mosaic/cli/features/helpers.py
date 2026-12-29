"""``mosaic features helpers``, and the helper files that ``list`` and ``describe`` add."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import groupby
from typing import TYPE_CHECKING, Annotated

import typer

from mosaic.cli._context import load_dataset
from mosaic.cli._io import emit_json, log
from mosaic.cli._render import DIGEST_PREFIX_LENGTH, render_table
from mosaic.cli.tags import ManifestOption

if TYPE_CHECKING:
    from mosaic.core.pipeline.definitions.store import HelperRow
    from mosaic.core.pipeline.graph import CatalogIndexEntry, StepTypeDetail
    from mosaic.core.pipeline.graph.wire import DefinitionWire


def helpers_command(
    manifest: ManifestOption,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the list as a JSON array.")
    ] = False,
) -> None:
    """List the helper files of the dataset's feature definitions.

    Prints one row per helper file and stored version: the helper's name, the first
    12 characters of the file's SHA-256, the definition, the first 12 characters of
    the version's digest, the date it was defined and whether it is the current
    version. The features with one copy of a file come together. A line on standard
    error names each helper whose current versions have different contents, and the
    definitions of each content. A version whose sidecar cannot be read is left out
    and named on standard error. Nothing is imported.

    Under --json the list has one object per helper name and file digest, with
    `helper`, `sha256` and `versions`, each version with its `definition`, full
    `digest`, `defined_on` and `current`.
    """
    from mosaic.core.pipeline.definitions.store import helper_listing

    rows, unreadable = helper_listing(load_dataset(manifest, read_only=True))
    for each in unreadable:
        log(f"{each.path}: {each.reason}")
    for line in _differing_lines(rows):
        log(line)
    if as_json:
        emit_json(_grouped(rows))
        return
    render_table(
        [
            {
                "helper": row.helper,
                "sha256": row.sha256[:DIGEST_PREFIX_LENGTH],
                "definition": row.definition,
                "digest": row.digest[:DIGEST_PREFIX_LENGTH],
                "defined": row.defined_on,
                "current": "yes" if row.current else "no",
            }
            for row in rows
        ],
        ["helper", "sha256", "definition", "digest", "defined", "current"],
    )


def definition_helper_digests(definition: DefinitionWire) -> dict[str, str] | None:
    """The SHA-256 of each helper file of *definition*'s version, by module name.

    Read from the version's sidecar in the definition scope in force. ``None`` for a
    definition whose files cannot be read, which has no digest.
    """
    from mosaic.core.pipeline.definitions.scope import definition_sidecar_for_slug

    if definition.digest is None:
        return None
    sidecar = definition_sidecar_for_slug(f"def:{definition.name}@{definition.digest}")
    if sidecar is None:
        return None
    return {helper.name: helper.sha256 for helper in sidecar.helpers}


def json_with_helpers(
    model: CatalogIndexEntry | StepTypeDetail, helpers: dict[str, str] | None
) -> dict[str, object]:
    """*model* as JSON, its ``definition`` object given *helpers*.

    The ``definition`` of a built-in feature stays null.
    """
    dumped = model.model_dump(mode="json")
    if model.definition is None:
        return dumped
    definition = model.definition.model_dump(mode="json")
    return {**dumped, "definition": {**definition, "helpers": helpers}}


def _grouped(rows: Sequence[HelperRow]) -> list[dict[str, object]]:
    """One object per helper name and file digest of *rows*, which are sorted."""
    return [
        {
            "helper": helper,
            "sha256": sha256,
            "versions": [
                {
                    "definition": row.definition,
                    "digest": row.digest,
                    "defined_on": row.defined_on.isoformat(),
                    "current": row.current,
                }
                for row in group
            ],
        }
        for (helper, sha256), group in groupby(
            rows, key=lambda row: (row.helper, row.sha256)
        )
    ]


def _differing_lines(rows: Sequence[HelperRow]) -> list[str]:
    """One line for each helper name whose current versions have different contents."""
    lines: list[str] = []
    current = [row for row in rows if row.current]
    for helper, of_helper in groupby(current, key=lambda row: row.helper):
        contents = [
            (sha256, ", ".join(row.definition for row in group))
            for sha256, group in groupby(of_helper, key=lambda row: row.sha256)
        ]
        if len(contents) > 1:
            named = "; ".join(
                f"{sha256[:DIGEST_PREFIX_LENGTH]} in {definitions}"
                for sha256, definitions in contents
            )
            lines.append(
                f"helper {helper!r} has different contents among the current "
                f"versions: {named}"
            )
    return lines
