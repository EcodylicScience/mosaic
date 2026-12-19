"""``register_ops`` imports every module that registers something at import."""

from __future__ import annotations

import ast
from importlib import import_module
from pathlib import Path

import pytest

from mosaic.core.pipeline.row_families import row_family
from mosaic.tracking.registration import REGISTERING_MODULES
from tests.helpers import REPO_ROOT, run_fresh

PACKAGE = REPO_ROOT / "src" / "mosaic" / "tracking"


def _callee_name(node: ast.expr) -> str | None:
    """The name a call or decorator refers to: ``f`` for ``f`` and ``mod.f``."""
    if isinstance(node, ast.Call):
        node = node.func
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _is_registering_call(node: ast.expr | None) -> bool:
    """Is *node* a call to a ``register_*`` function?"""
    if not isinstance(node, ast.Call):
        return False
    name = _callee_name(node)
    return name is not None and name.startswith("register_")


def _registers_at_import(source: Path) -> bool:
    """Does *source* call a ``register_*`` function or apply ``@register_op`` at module scope?

    A call counts as a statement of its own or as the value of an assignment, and a
    callee counts by its bare or attribute name.
    """
    for node in ast.parse(source.read_text()).body:
        if isinstance(
            node, ast.Expr | ast.Assign | ast.AnnAssign
        ) and _is_registering_call(node.value):
            return True
        if isinstance(node, ast.ClassDef | ast.FunctionDef) and any(
            _callee_name(decorator) == "register_op"
            for decorator in node.decorator_list
        ):
            return True
    return False


def test_the_listed_modules_are_the_ones_that_register_at_import() -> None:
    """Read from the source: a module left off the list registers nothing until
    something else happens to import it."""
    registering = {
        ".".join(source.relative_to(PACKAGE.parent.parent).with_suffix("").parts)
        for source in sorted(PACKAGE.rglob("*.py"))
        if "external" not in source.relative_to(PACKAGE).parts
        and _registers_at_import(source)
    }

    assert registering == set(REGISTERING_MODULES)


@pytest.mark.parametrize(
    "root_key", ["frame_predictions", "selections", "rebuild-lmt-events"]
)
def test_register_ops_registers_the_index_of_a_derived_root(root_key: str) -> None:
    """A fresh interpreter, because an earlier test may have imported the index."""
    code = (
        "from mosaic.core.pipeline.dataset_indexes import reconcilable_index\n"
        "from mosaic.tracking import register_ops\n"
        "register_ops()\n"
        f"print(reconcilable_index({root_key!r}) is not None)"
    )

    assert run_fresh(code) == "True"


_TRACKING_FAMILIES = [
    ("mosaic.tracking.common.index", "TrackerRunRowBase"),
    ("mosaic.tracking.frame_extraction.frame_runs", "FramesIndexRow"),
    ("mosaic.tracking.frame_extraction.selection_index", "FrameSelectionRow"),
    ("mosaic.tracking.frame_predictions.index", "FramePredictionsRow"),
    ("mosaic.tracking.frame_predictions.index", "ScoreRunRow"),
    ("mosaic.tracking.ops.convert", "ConvertedDatasetIndexRow"),
    ("mosaic.tracking.ops.prepare", "PreparedDatasetIndexRow"),
    ("mosaic.tracking.ops.prepare_embedding", "EmbeddingDataIndexRow"),
    ("mosaic.tracking.ops.rebuild_lmt_events", "LmtRebuildIndexRow"),
    ("mosaic.tracking.ops.trained_models", "TrainedModelIndexRow"),
    ("mosaic.tracking.trex.dataset_runs", "TRexIndexRow"),
    ("mosaic.tracking.trex.conversion_cache", "ConversionIndexRow"),
    ("mosaic.tracking.sleap.dataset_runs", "SleapIndexRow"),
    ("mosaic.tracking.litpose.dataset_runs", "LitposeIndexRow"),
    ("mosaic.tracking.ultralytics_track.dataset_runs", "UltralyticsIndexRow"),
]


@pytest.mark.parametrize(("module", "name"), _TRACKING_FAMILIES)
def test_a_tracking_module_registers_the_family_of_each_row_class_it_indexes(
    module: str, name: str
) -> None:
    _ = import_module(module)

    family = row_family(name)

    assert family.name == name
    assert family.dedup_keys
    assert module in REGISTERING_MODULES


_TRACKING_JUDGING = [
    ("TrackerRunRowBase", True, False),
    ("FramesIndexRow", True, True),
    ("FrameSelectionRow", True, False),
    ("FramePredictionsRow", True, True),
    ("ScoreRunRow", False, False),
    ("ConvertedDatasetIndexRow", False, False),
    ("PreparedDatasetIndexRow", False, False),
    ("EmbeddingDataIndexRow", False, False),
    ("LmtRebuildIndexRow", True, False),
    ("TrainedModelIndexRow", False, False),
    ("TRexIndexRow", True, False),
    ("ConversionIndexRow", False, False),
    ("SleapIndexRow", True, False),
    ("LitposeIndexRow", True, False),
    ("UltralyticsIndexRow", True, False),
]


@pytest.mark.parametrize(("name", "per_entry", "per_camera"), _TRACKING_JUDGING)
def test_a_tracking_family_declares_whether_it_owes_a_row_per_entry_and_camera(
    name: str, per_entry: bool, per_camera: bool
) -> None:
    for module in REGISTERING_MODULES:
        _ = import_module(module)

    family = row_family(name)

    assert (family.per_entry, family.per_camera) == (per_entry, per_camera)


def test_the_selection_family_registers_its_rebuild_as_the_hook() -> None:
    _ = import_module("mosaic.tracking.frame_extraction.selection")

    assert row_family("FrameSelectionRow").post_commit is not None


def test_a_process_that_imported_only_the_selection_row_still_runs_the_selection_hook() -> (
    None
):
    code = (
        "from mosaic.tracking.frame_extraction.selection_index import "
        "frame_selection_index\n"
        "from mosaic.core.pipeline.row_families import post_commit_hook\n"
        "hook = post_commit_hook('FrameSelectionRow')\n"
        "print('none' if hook is None else hook.__module__)"
    )

    assert run_fresh(code) == "mosaic.tracking.frame_extraction.selection"
