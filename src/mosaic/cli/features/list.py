"""``mosaic features list``: every registered feature, as its catalog index row."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

import typer

from mosaic.cli._context import definitions_of
from mosaic.cli._io import emit_json, log
from mosaic.cli._render import DIGEST_PREFIX_LENGTH, helpers_text, render_table
from mosaic.cli.features.helpers import (
    definition_helper_digests,
    json_with_helpers,
)
from mosaic.cli.tags import DefinitionsManifestOption
from mosaic.core.spaces import TRACK_SPACES, is_track_space

if TYPE_CHECKING:
    from mosaic.core.pipeline.graph.wire import DefinitionWire


def list_command(
    query: Annotated[
        str,
        typer.Option(
            "--query",
            help=(
                "List only the features whose name, summary, keywords or category "
                "contain every word, best match first. When no feature has every "
                "word, list those that have some."
            ),
        ),
    ] = "",
    track_space: Annotated[
        str | None,
        typer.Option(
            "--track-space",
            help=(
                "List only the features that compute in this track space (image_px, "
                "plane_cm, world_m or body_lengths)."
            ),
        ),
    ] = None,
    manifest: DefinitionsManifestOption = None,
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit the list as a JSON array.")
    ] = False,
) -> None:
    """List the registered features with their lanes and columns.

    Without --query the list is sorted by slug. With --query it holds only the
    features that match, best match first: the name, then words of the name,
    then the summary, keywords or category. When no feature has every word, the
    list holds those that have some, the most words first, and a note on stderr
    names the words no feature has. Under --json each row also lists its
    keywords and names what the installation lacks to run the feature and any
    use its license forbids, and its track_spaces.

    With --track-space the list holds only the features that compute in that
    space. The spaces column lists the spaces each feature computes in, which
    are image_px and plane_cm for a feature that declares none. body_lengths is
    the space of the scale-to-bl convert output, which only a feature declaring it
    or every space accepts.

    With --manifest the dataset's feature definitions are listed beside the
    built-in features as def:<name>, each with its version, the first 12
    characters of its digest and the date it was defined. Listing imports no
    definition. A helpers column names each helper file of a listed definition
    that has any, as <helper>@<12 characters of its SHA-256>. Under --json a
    definition's row carries its name, full digest, date and helpers, a map from
    name to SHA-256, in `definition`, which is null for a built-in feature.
    """
    from mosaic.core.pipeline.graph import (
        catalog_index,
        filter_catalog,
        search_catalog,
        unmatched_words,
    )

    if track_space is not None and not is_track_space(track_space):
        msg = f"{track_space!r} is not one of {', '.join(TRACK_SPACES)}"
        raise typer.BadParameter(msg, param_hint="--track-space")
    with definitions_of(manifest):
        index = catalog_index()
        features = filter_catalog(
            index.entries, type="feature", track_space=track_space
        )
        missing = unmatched_words(features, query)
        entries = [match.entry for match in search_catalog(features, query)]
        helpers = {
            entry.name: definition_helper_digests(entry.definition)
            for entry in entries
            if entry.definition is not None
        }
    if missing:
        log(f"No feature has the words: {', '.join(missing)}.")
    if as_json:
        emit_json(
            [json_with_helpers(entry, helpers.get(entry.name)) for entry in entries]
        )
        return
    columns = [
        "name",
        "version",
        "category",
        "lane",
        "spaces",
        "available",
        "restricted",
    ]
    if any(entry.definition is not None for entry in entries):
        columns.extend(["digest", "defined"])
    if any(helpers.values()):
        columns.append("helpers")
    render_table(
        [
            {
                **entry.model_dump(mode="json"),
                "spaces": ",".join(entry.track_spaces),
                "available": "no" if entry.unavailable else "yes",
                "restricted": "yes" if entry.license_note else "no",
                **_definition_cells(entry.definition),
                "helpers": helpers_text(helpers.get(entry.name) or {}),
            }
            for entry in entries
        ],
        columns,
    )


def _definition_cells(definition: DefinitionWire | None) -> dict[str, str]:
    """The ``digest`` and ``defined`` cells of a row, blank for a built-in feature."""
    if definition is None:
        return {"digest": "", "defined": ""}
    return {
        "digest": (definition.digest or "")[:DIGEST_PREFIX_LENGTH],
        "defined": "" if definition.defined_on is None else str(definition.defined_on),
    }
