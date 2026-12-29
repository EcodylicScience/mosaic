"""A link to a dataset whose manifest cannot be used."""

from __future__ import annotations

import yaml

from mosaic.core.dataset import Dataset
from mosaic.core.manifest import DatasetLink
from mosaic.core.pipeline.artifact_kinds import LinkedKind

BROKEN_LINKS = ["mismatch", "newer", "schema", "yaml", "empty"]
"""The ways a manifest at a link's path can be unusable."""


def broken_link(ds: Dataset, source: Dataset, kind: LinkedKind, broken: str) -> Dataset:
    """Link *source* to *ds* for *kind*, and make opening it fail with *broken*.

    Returns:
        *ds*, loaded again.
    """
    source.save()
    link = DatasetLink(
        id=f"source-{source.uuid}",
        path=str(source.base_dir),
        uuid=source.uuid or "",
        provides=(kind,),
    )
    _ = ds.add_link(link, save=False)
    ds.save()
    manifest = source.manifest_path
    document = yaml.safe_load(manifest.read_text())
    if broken == "mismatch":
        document["uuid"] = "00000000-0000-4000-8000-000000000000"
    elif broken == "newer":
        document["manifest_version"] = 999
    elif broken == "schema":
        document["links"] = [{"nonsense": 1}]
    text = yaml.safe_dump(document)
    if broken == "yaml":
        text = "a: [1,\n b: }{"
    elif broken == "empty":
        text = ""
    _ = manifest.write_text(text)
    return Dataset(manifest_path=ds.manifest_path).load()
