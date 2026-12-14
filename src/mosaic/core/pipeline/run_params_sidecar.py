"""The merge of a feature run's ``params.json``.

Every invocation of a run builds the document of the whole run and writes it, so two
invocations that overlap in time must not lose each other's asked scope. A
:class:`~mosaic.core.pipeline.rows_file.FeatureParams` record carries the document one
invocation built. :func:`merge_run_params` folds the records of a run, over the file
as it is, into the document to write:

- ``_scope.asked`` is the union of the entries of every record and of the file;
- ``_scope.asked_all`` is true when any of them is;
- every other field comes from the last record, in the order the records are given.

The fields other than the asked scope are provenance and enter no identity. Folding a
record over a file that already holds it changes nothing, so a replay that writes the
file again leaves it as it is.

:data:`FEATURE_PARAMS_RULE` names the file and the merge for the generation that
writes it, and a writer that repairs or replays a generation is given it as a rule
(:data:`~mosaic.core.pipeline.sidecar_rules.SIDECAR_RULES`).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath

from mosaic.runlog import is_record

from .generations import SidecarRule
from .rows_file import FeatureParams, IndexMutation
from .run_params_document import RUN_PARAMS_NAME, read_asked_scope

__all__ = ["FEATURE_PARAMS_RULE", "merge_run_params", "run_params_path"]


def run_params_path(mutation: IndexMutation) -> str:
    """The run's params file that *mutation* names, beside its feature index.

    Raises:
        TypeError: *mutation* is not a record of a run's parameters.
    """
    if not isinstance(mutation, FeatureParams):
        msg = f"{type(mutation).__name__} is not a record of a run's parameters"
        raise TypeError(msg)
    return (
        PurePosixPath(mutation.index).parent / mutation.run_id / RUN_PARAMS_NAME
    ).as_posix()


def merge_run_params(
    current: bytes | None, mutations: Sequence[IndexMutation]
) -> bytes:
    """The document bytes after *mutations* are merged over *current*.

    Args:
        current: The file as it is, ``None`` when it does not exist. A file whose
            scope does not read asked for nothing.
        mutations: The :class:`~mosaic.core.pipeline.rows_file.FeatureParams` records
            of one run, in commit order.

    Raises:
        ValueError: *mutations* holds no record of a run's parameters.
    """
    asked: set[tuple[str, str]] = set()
    asked_all = False
    if current is not None:
        before = read_asked_scope(current.decode("utf-8", errors="replace"))
        asked, asked_all = set(before.entries), before.every_entry
    last: Mapping[str, object] | None = None
    for mutation in mutations:
        if not isinstance(mutation, FeatureParams):
            continue
        given = read_asked_scope(json.dumps(mutation.document))
        asked |= given.entries
        asked_all = asked_all or given.every_entry
        last = mutation.document
    if last is None:
        msg = "no record of a run's parameters to merge"
        raise ValueError(msg)
    document: object = copy.deepcopy(dict(last))
    if is_record(document):
        scope = document.get("_scope")
        if is_record(scope):
            scope["asked"] = [list(entry) for entry in sorted(asked)]
            scope["asked_all"] = asked_all
    return json.dumps(document, indent=2).encode("utf-8")


FEATURE_PARAMS_RULE = SidecarRule(path_of=run_params_path, merge=merge_run_params)
"""How a run's params file is named and rebuilt from its records."""
