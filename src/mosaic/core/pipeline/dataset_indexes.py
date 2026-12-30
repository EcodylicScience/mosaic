"""Every index in a dataset, enumerated once.

Three passes want the same list and each had its own copy: the two path passes
(``rewrite_index_paths`` and ``make_portable``) enumerated it in parallel sets of
local closures, and the reconciler could not exist without a third. Three copies
of "which files are indexes" is three answers to one question, and the way they
diverge is silent -- a root missing from one pass is a root that stops being
portable, or stops being reconciled, with nothing failing.

**A declarative table, not a walk.** An index is found by asking the dataset for
a root, not by globbing for ``index.csv``: a glob would reach a file under
``_tracking`` that a sweep is about to delete, and would miss a declared root
that has not been created yet. Roots resolve through ``get_root`` rather than out
of ``ds.roots`` directly, because a stored root is relative to the dataset and
``Path(root)`` would resolve it against the process working directory instead.

**Four shapes, and the distinction is not cosmetic.** Some roots hold one
``index.csv`` at the top (``tracks``, ``media``, a tracker root); some hold one
per subdirectory (``features/<name>/``, ``labels/<kind>/``, ``frames/<method>/``).
``labels_raw`` also has one per label series. One kind directory under the media
root, ``media/preprocess/``, contains the media variants' index.
``features`` and ``labels`` are both of the first two -- they carry a root-level
index *and* per-child ones -- which is why this is a table of (root, shape) pairs
rather than a list of roots.

**And one answer to "what does a root hold".** :func:`root_subdirectories` is
that answer, with :func:`feature_storages` and :func:`label_kinds` as its two
named cases. The listing used to be written five times in three mutually
incompatible spellings -- ``try``/``except KeyError`` around ``get_root``,
``has_root``, and a truthiness test on ``ds.roots`` -- which is three answers to
one question, diverging silently: a guard that returns early where another
raises makes a root invisible to one pass and not another, with nothing failing.
It lives here rather than higher up because this module already owns the
question, and because ``feature_storages`` sits on the ``build_manifest`` path.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Protocol

import pandas as pd

from mosaic.core.pipeline.label_series import LABEL_SERIES, SERIES_MARKER
from mosaic.core.pipeline.preprocess_layout import (
    MEDIA_ROOT_KEY,
    PREPROCESS_KIND,
)
from mosaic.core.pipeline.tracking_roots import TRACKING_ROOTS
from mosaic.core.pipeline.verified_view import index_present
from mosaic.core.scope import Scope

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

__all__ = [
    "DatasetIndex",
    "IndexShape",
    "ReconcilableIndex",
    "feature_storages",
    "iter_dataset_indexes",
    "label_kinds",
    "reconcilable_index",
    "register_reconcilable_index",
    "root_subdirectories",
    "roots_sharing_directory",
]

IndexShape = Literal["root", "per_subdir", "label_series", "media_kind"]
"""An index's location: at a root, in each child, in each series, or in a media kind.

``label_series`` is ``labels_raw``'s second shape. ``per_subdir`` would be wrong
for it: that root's children are mostly uploaded entry folders, which hold no
index, so every one of them would be offered to every pass as an absent file.
A series directory is recognized by its marker instead.

``media_kind`` is one ``index.csv`` in a kind directory under the media root,
the kind named by the table's key. The key is not a root. The passes look an
index's opener and path columns up by the key. A key equal to the media root's
would make the passes open ``media/index.csv`` with the variant index's opener.
"""


@dataclass(frozen=True, slots=True)
class DatasetIndex:
    """One index file, and enough about it to rewrite or reconcile it.

    Attributes:
        root_key: The root that contains the index, or for a ``media_kind`` index the
            kind directory's name. The passes find the index's opener and path
            columns under it.
        path: The index file, which may not exist yet.
        path_columns: The columns besides ``abs_path`` that contain a path.
    """

    root_key: str
    path: Path
    path_columns: tuple[str, ...]


# Which roots hold indexes, and in which shape. Ordered for a stable report:
# sources, then derived, then the generated roots under `_tracking`.
_ROOT_SHAPES: Final[tuple[tuple[str, IndexShape], ...]] = (
    ("media_raw", "root"),
    ("tracks_raw", "root"),
    # ``labels_raw`` belongs beside ``tracks_raw``, and its absence was an
    # asymmetry rather than a decision: ``Dataset.index_labels_raw`` writes
    # ``labels_raw/index.csv`` through the same body ``tracks_raw`` uses and
    # ``convert_all_labels`` reads it, but no portability, reindex or reconcile
    # pass could see it. A dataset moved between machines kept its raw-label rows
    # naming the old machine's filesystem and reported itself portable. It
    # declares no extra path columns for the same reason ``tracks_raw`` declares
    # none: its rows carry ``abs_path`` and nothing else that is a path.
    ("labels_raw", "root"),
    # The versioned series under the same root, each with an index of its own.
    # Without this a library's claimed revisions -- absolute paths into other
    # datasets -- would be invisible to the portability passes.
    ("labels_raw", "label_series"),
    ("media", "root"),
    # The media variants' index, in their kind directory under the media root.
    (PREPROCESS_KIND, "media_kind"),
    ("tracks", "root"),
    # ``per_subdir``, not ``root``: every model index is ``models/<kind>/index.csv``
    # -- one per training kind, plus ``models/convert-points/`` for a converted
    # dataset -- and nothing has ever written ``models/index.csv``. Registered
    # under the wrong shape, the whole root was invisible to ``make_portable``,
    # ``rewrite_index_paths`` and ``reconcile``.
    ("models", "per_subdir"),
    ("features", "root"),
    ("features", "per_subdir"),
    ("labels", "root"),
    ("labels", "per_subdir"),
    ("frames", "per_subdir"),
    # One index per kind directory: ``predict-frames/`` and ``score-predictions/``.
    ("frame_predictions", "per_subdir"),
    # ``select-frames/``, in a root apart from ``frames``, whose every child the
    # inventory reads as an extraction method.
    ("selections", "per_subdir"),
    # The camera files' index, one row per recording, camera and kind.
    ("cameras", "root"),
    # The arena layouts' index, one row per recording and camera.
    ("arenas", "root"),
    # The camera clocks' index. It has no opener: a closed-form clock has no
    # file, and an opener needs a row class that refuses a blank path.
    ("clocks", "root"),
    *((key, "root") for key in TRACKING_ROOTS),
)


def root_subdirectories(
    ds: Dataset, root_key: str, *, require_index: bool = False
) -> list[str]:
    """Every child directory of *root_key*, by name, in sorted order.

    Reached through ``get_root`` inside a ``try``, rather than through
    ``has_root`` or a truthiness test on ``ds.roots``. That is the permissive
    spelling of the three this replaced, and it is the one that has to win:
    :func:`feature_storages` sits on the ``build_manifest`` path, which dataset
    *stand-ins* reach, and a stand-in provides the accessors and not the
    predicate.

    Args:
        ds: The dataset, or a stand-in providing ``get_root``.
        root_key: Which root to list, e.g. ``"features"`` or ``"labels"``.
        require_index: Keep only children holding an ``index.csv``. What
            separates a label *kind* from the variant directories one level
            below it, which hold none.

    Returns:
        Child directory names, sorted. Empty when the root is unset or when it
        is declared but does not exist on disk -- a pass over a dataset that has
        only been indexed must not raise on the parts not created yet.
    """
    try:
        root = ds.get_root(root_key)
    except KeyError:
        return []
    if not root.exists():
        return []
    return sorted(
        child.name
        for child in root.iterdir()
        if child.is_dir() and (not require_index or index_present(child / "index.csv"))
    )


def feature_storages(ds: Dataset) -> list[str]:
    """Every feature storage directory, sorted. Empty when the root is unset."""
    return root_subdirectories(ds, "features")


def label_kinds(ds: Dataset) -> list[str]:
    """Every converted-label kind, sorted. Empty when the ``labels`` root is unset.

    A kind is a ``labels/<kind>/`` subdirectory that holds an ``index.csv`` --
    the variant directories one level below hold none, so they are not mistaken
    for a kind.
    """
    return root_subdirectories(ds, "labels", require_index=True)


def roots_sharing_directory(ds: Dataset, root_key: str) -> tuple[str, ...]:
    """Return the other declared roots whose directory is that of *root_key*.

    Directories are compared as the file system resolves them, so another
    spelling, a symlink and, on a disk that ignores it, another letter case name
    one directory. Empty when *root_key* is unset.
    """
    if not ds.has_root(root_key):
        return ()
    directory = ds.get_root(root_key)
    return tuple(
        other
        for other in sorted(ds.roots)
        if other != root_key
        and ds.has_root(other)
        and _same_directory(directory, ds.get_root(other))
    )


def _same_directory(first: Path, second: Path) -> bool:
    try:
        return first.samefile(second)
    except OSError:
        # One of them is not there.
        return first.resolve() == second.resolve()


def iter_dataset_indexes(
    ds: Dataset,
    path_columns: Mapping[str, Sequence[str]] | None = None,
) -> list[DatasetIndex]:
    """Every index file this dataset declares a root for, in a stable order.

    Only roots that are *set and present on disk* are visited -- a root may be
    declared in a manifest and never created, and a pass over a dataset that has
    only been indexed must not raise on the parts that do not exist yet.

    An index file that a root declares but disk does not hold is still returned:
    the passes each decide what an absent file means, and for the reconciler it
    means "nothing to reconcile" rather than "error".

    A ``cameras`` or ``clocks`` root whose directory another root declares too has
    no index of its own: the ``index.csv`` there is the other root's, and no pass may
    open it as the index of the camera files
    (:mod:`~mosaic.core.pipeline.camera_index`) or of the clocks
    (:mod:`~mosaic.core.pipeline.clock_index`).

    *path_columns* is a mapping rather than a callback so that a root it does not
    mention yields ``()`` instead of whatever ``Mapping.get`` hands back. Passing
    the bare ``.get`` was the first spelling here, and it returns ``None``.
    """
    lookup = path_columns or {}
    found: list[DatasetIndex] = []
    for key, shape in _ROOT_SHAPES:
        root_key = MEDIA_ROOT_KEY if shape == "media_kind" else key
        if not ds.has_root(root_key):
            continue
        if root_key in ("cameras", "clocks") and roots_sharing_directory(ds, root_key):
            continue
        root = ds.get_root(root_key)
        if not root.exists():
            continue
        columns = tuple(lookup.get(key, ()))
        if shape == "media_kind":
            found.append(DatasetIndex(key, root / key / "index.csv", columns))
            continue
        if shape == "root":
            found.append(DatasetIndex(key, root / "index.csv", columns))
            continue
        if shape == "label_series":
            for name in sorted(LABEL_SERIES):
                if (root / name / SERIES_MARKER).is_file():
                    found.append(DatasetIndex(key, root / name / "index.csv", columns))
            continue
        for name in root_subdirectories(ds, key):
            found.append(DatasetIndex(key, root / name / "index.csv", columns))
    return found


# --- Reconciling: dropping rows whose file is gone ---------------------------


class ReconcilableIndex(Protocol):
    """What the reconciler and the sweeper need from an index, and nothing more.

    A structural type rather than ``IndexCSV[SomeRow]``, because ``IndexCSV`` is
    generic in its row and invariant, so no single parameterization names the
    features index and the tracker indexes at once. What they share is these two
    methods, which are what the two passes actually call: the reconciler drops
    rows whose file is gone, the sweeper drops the rows for entries it is about
    to remove.
    """

    def prune_missing(
        self,
        resolver: Callable[[str], Path],
        *,
        keep_runs: Collection[str] = (),
        dry_run: bool = False,
    ) -> pd.DataFrame: ...

    def drop_entries(
        self,
        *,
        scope: Scope,
        run_id: str | None = None,
        dry_run: bool = False,
    ) -> pd.DataFrame: ...


_FACTORIES: Final[dict[str, Callable[[Path], ReconcilableIndex]]] = {}


def register_reconcilable_index(
    root_key: str, factory: Callable[[Path], ReconcilableIndex]
) -> None:
    """Declare how to open *root_key*'s index for reconciliation.

    Registration rather than import, for the reason this package states
    elsewhere: ``core`` does not import ``tracking``, and the tracker row classes
    live there. Each producer registers itself when its module is imported, the
    same seam ``FEATURES``, ``TRACK_CONVERTERS`` and ``OPS`` already use.

    A root with no factory is simply not reconciled, and that is deliberate --
    ``media_raw``, ``media`` and ``tracks_raw`` are raw-pandas indexes with no
    ``IndexCSV`` behind them, so they need their own pass rather than a wrong one.
    """
    _FACTORIES[root_key] = factory


CORE_INDEX_MODULES: Final[tuple[str, ...]] = (
    "mosaic.core.pipeline.arena_index",
    "mosaic.core.pipeline.camera_index",
    "mosaic.core.pipeline.index",
    "mosaic.core.pipeline.labels_index",
    "mosaic.core.pipeline.preprocess_index",
    "mosaic.core.pipeline.tracks_index",
)
"""The modules under ``core`` that register a reconcilable index when imported."""


def reconcilable_index(root_key: str) -> Callable[[Path], ReconcilableIndex] | None:
    """The registered opener for *root_key*, or ``None`` if it has none.

    Imports :data:`CORE_INDEX_MODULES` first. Those modules import this one, so
    the imports are deferred to the call.
    """
    for module in CORE_INDEX_MODULES:
        import_module(module)
    return _FACTORIES.get(root_key)
