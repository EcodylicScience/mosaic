"""Feature definition sources, and a dataset with tracks that defines them.

Each source is the text of one definition file, whose class ``name`` is the
definition name of the same constant (``MINIMAL_NAME`` for ``MINIMAL_SOURCE``):

- ``MINIMAL_SOURCE``: a per-sequence feature, each row's distance from the origin.
- ``MULTI_LABEL_SOURCE``: ``MINIMAL_SOURCE`` declaring itself a reader of
  multi-label bouts.
- ``LABELED_SOURCE``: ``MINIMAL_SOURCE`` whose param ``scale`` has a descriptive
  name.
- ``CANARY_SOURCE``: the same feature, whose top level appends a line holding
  ``os.getpid()`` and ``sys.argv`` to the file that ``CANARY_VARIABLE`` names, once
  per import.
- ``GLOBAL_SOURCE``: a feature that fits over its scope and whose ``save_state``
  pickles an instance of a class of its own file.
- ``TABLED_SOURCE``: ``GLOBAL_SOURCE``'s feature behind the top level of
  ``CANARY_SOURCE``, declaring the run table ``means.parquet`` that its
  ``save_state`` writes through ``write_parquet_atomic``.
- ``POSE_SOURCE``: a per-sequence feature whose params hold a ``PoseConfig``
  default.
- ``APPLYING_SOURCE``: ``GLOBAL_SOURCE``'s feature with the param ``model``.
  ``load_state`` reads the state from the root of the fit that ``model`` names,
  and ``fit`` appends a line to the file that ``CANARY_VARIABLE`` names.
  ``APPLYING_SECOND_SOURCE`` is a second version of it.
- ``MISREADING_SOURCE``: ``APPLYING_SOURCE`` whose ``load_state`` reads the state
  from the run root alone, whatever ``model`` names.
- ``PARALLEL_APPLYING_SOURCE``: ``APPLYING_SOURCE`` that may run in process
  workers. Each ``apply`` appends ``{"applied": <pid>}`` to the canary file.
- ``NARROWING_SOURCE``: ``MINIMAL_SOURCE`` whose ``__init__`` sets
  ``scope_dependent`` under the param ``wide``, which its sidecar cannot declare, so
  loading it with ``wide`` set fails the identity check.
- ``SHARED_HELPER_SOURCE``: the helper file ``excursions``: a feature base class
  whose subclass gives ``measure``, a ``Params`` base, a nested model, a state
  class that pickles and a function. ``SHARED_HELPER_SECOND_SOURCE`` is a second
  version of it. ``SHARED_DISTANCE_SOURCE`` and ``SHARED_OFFSET_SOURCE`` are the
  features built on it.
- ``NOTED_HELPER_SOURCE`` and ``NOTED_SOURCE``: the helper ``noted`` and a
  feature that imports it, each with the top level of ``CANARY_SOURCE``.
- ``MEAN_HELPER_SOURCE`` and ``HELPED_MEAN_SOURCE``: the helper ``means``, a state
  class that pickles, and ``GLOBAL_SOURCE``'s feature fitting an instance of it.
- ``PAIRED_SOURCE``: ``MINIMAL_SOURCE`` importing the two helper files of
  ``PAIRED_HELPERS``.
- ``BOUTS_SOURCE``: a per-sequence feature that writes one bout per animal, over
  the frames whose ``X`` is over the param ``threshold``.
- ``IN_BOUT_SOURCE``: a feature whose param ``bouts`` names a run of such a table,
  and which marks the frames of each animal that lie in one of its bouts.
- ``BOUT_TOTAL_SOURCE``: a feature that fits the number of bout frames of the run
  that its param ``bouts`` names, and that applies another fit through ``model``.
  Each fit, and each digest of its inputs, adds a line to the canary file.
  ``SCOPE_FREE_BOUT_TOTAL_SOURCE`` does not depend on its scope,
  ``UNDECLARED_BOUT_TOTAL_SOURCE`` is that without ``fits``, and
  ``PINNED_BOUT_TOTAL_SOURCE``, which does not depend on its scope either,
  reports the training entries of its fit and reads their referred tables,
  whatever its stream holds.

``NO_INPUT_BOUTS_SOURCE`` and ``NO_INPUT_FIT_SOURCE`` take no inputs, and the
inputs of ``OPTIONAL_IN_BOUT_SOURCE`` may be left empty.

``noting_loaded_entries`` lists the entries that later runs load.
``plan_refused`` plans a recipe the dataset cannot run, refusing and not.
``settled_bouts_dataset`` makes a run of ``BOUTS_SOURCE`` that settled with no
rows.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from functools import reduce
from pathlib import Path
from types import ModuleType
from typing import Final

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from mosaic.core.dataset import Dataset
from mosaic.core.params import Declared, own_declaration
from mosaic.core.pipeline.definitions import loader
from mosaic.core.pipeline.definitions.scope import (
    clear_definition_caches,
    definition_scope,
)
from mosaic.core.pipeline.definitions.store import definition_digest
from mosaic.core.pipeline.entry_task import EntryLoad, NeighborLoad
from mosaic.core.pipeline.graph import (
    BoundRef,
    Plan,
    Recipe,
    RecipeRefused,
    plan_pipeline,
)
from mosaic.core.pipeline.graph.resolve import StepSpec, build_feature
from mosaic.core.pipeline.series_context import SeriesLoad
from mosaic.core.pipeline.types import Feature, Result
from tests.helpers.datasets import make_dataset
from tests.helpers.tracks import (
    add_track_sequences,
    add_tracks_variant,
    empty_tracks_table,
    track_table,
)

__all__ = [
    "OPTIONAL_IN_BOUT_SOURCE",
    "NO_INPUT_FIT_SOURCE",
    "NO_INPUT_FIT_NAME",
    "NO_INPUT_BOUTS_SOURCE",
    "noting_loaded_entries",
    "UNDECLARED_BOUT_TOTAL_SOURCE",
    "SCOPE_FREE_BOUT_TOTAL_SOURCE",
    "PINNED_BOUT_TOTAL_SOURCE",
    "BOUT_TOTAL_SOURCE",
    "BOUT_TOTAL_NAME",
    "APPLYING_NAME",
    "APPLYING_SECOND_SOURCE",
    "APPLYING_SOURCE",
    "APPLYING_STORAGE",
    "BOUTS_NAME",
    "BOUTS_SOURCE",
    "BOUTS_STORAGE",
    "CANARY_NAME",
    "CANARY_PREFIX",
    "CANARY_SOURCE",
    "CANARY_VARIABLE",
    "GLOBAL_NAME",
    "GLOBAL_SOURCE",
    "HELPED_MEAN_NAME",
    "HELPED_MEAN_SOURCE",
    "IN_BOUT_NAME",
    "IN_BOUT_SOURCE",
    "IN_BOUT_STORAGE",
    "LABELED_SOURCE",
    "MEAN_HELPER_NAME",
    "MEAN_HELPER_SOURCE",
    "MINIMAL_NAME",
    "MINIMAL_SOURCE",
    "MISREADING_NAME",
    "MISREADING_SOURCE",
    "MULTI_LABEL_SOURCE",
    "NARROWING_NAME",
    "NARROWING_SOURCE",
    "NOTED_HELPER_NAME",
    "NOTED_HELPER_SOURCE",
    "NOTED_NAME",
    "NOTED_SOURCE",
    "OP_REMOVAL",
    "OP_REPLACEMENT",
    "PAIRED_HELPERS",
    "PAIRED_SOURCE",
    "REPLACED_OP",
    "PARALLEL_APPLYING_NAME",
    "PARALLEL_APPLYING_SOURCE",
    "SHARED_DISTANCE_NAME",
    "SHARED_DISTANCE_SOURCE",
    "SHARED_HELPER_NAME",
    "SHARED_HELPER_SECOND_SOURCE",
    "SHARED_HELPER_SOURCE",
    "SHARED_OFFSET_NAME",
    "SHARED_OFFSET_SOURCE",
    "POSE_NAME",
    "POSE_SOURCE",
    "TABLED_NAME",
    "TABLED_SOURCE",
    "TABLED_STORAGE",
    "TABLED_TABLE",
    "applying_instance",
    "built_by_class",
    "defined_dataset",
    "definitions_forgotten",
    "distances_from_origin",
    "files_digest",
    "fits_noted",
    "fit_over",
    "fit_result",
    "forget_imported_definitions",
    "imported_definitions",
    "noting_definition_loads",
    "plan_refused",
    "settled_bouts_dataset",
]

MINIMAL_NAME: Final = "origin-distance"
CANARY_NAME: Final = "canary-distance"
GLOBAL_NAME: Final = "mean-distance"
POSE_NAME: Final = "pose-count"
NARROWING_NAME: Final = "narrow-distance"
APPLYING_NAME: Final = "centered-distance"
APPLYING_STORAGE: Final = f"def.{APPLYING_NAME}__from__tracks"
"""The storage of the runs of ``APPLYING_NAME`` over the tracks."""
MISREADING_NAME: Final = "misreading-distance"
PARALLEL_APPLYING_NAME: Final = "parallel-centered-distance"
TABLED_NAME: Final = "tabled-distance"
TABLED_STORAGE: Final = f"def.{TABLED_NAME}__from__tracks"
"""The storage of the runs of ``TABLED_NAME`` over the tracks."""
TABLED_TABLE: Final = "means.parquet"
"""The run table that ``TABLED_SOURCE`` declares and writes."""
BOUTS_NAME: Final = "bouts"
BOUTS_STORAGE: Final = f"def.{BOUTS_NAME}__from__tracks"
"""The storage of the runs of ``BOUTS_NAME`` over the tracks."""
IN_BOUT_NAME: Final = "in-bout"
IN_BOUT_STORAGE: Final = f"def.{IN_BOUT_NAME}__from__tracks"
"""The storage of the runs of ``IN_BOUT_NAME`` over the tracks."""

BOUT_TOTAL_NAME: Final = "bout-total"

CANARY_VARIABLE: Final = "MOSAIC_TEST_DEFINITION_CANARY"
"""The environment variable naming the file that ``CANARY_SOURCE`` appends to."""

_PER_SEQUENCE_BODY: Final = '''
from pathlib import Path

import numpy as np
import pandas as pd

from mosaic.core.params import Params as ParamsBase
from mosaic.core.pipeline.types import DependencyLookup, InputStream, TrackInputs

_KEYS = ("frame", "time", "id", "group", "sequence")


class OriginDistance:
    """Each row's distance from the origin."""

    name = "{name}"
    version = "1"
    parallelizable = True
    scope_dependent = False
    accepts_overlap = False
    emits = "individual"
    consumed_roots = ()

    class Inputs(TrackInputs):
        pass

    class Params(ParamsBase):
        scale: float = 1.0

    def __init__(self, inputs=None, params=None):
        self.inputs = inputs if inputs is not None else self.Inputs(("tracks",))
        self.params = self.Params.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        return None

    def save_state(self, run_root: Path) -> None:
        return None

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[[key for key in _KEYS if key in df.columns]].copy()
        out["distance"] = np.hypot(df["X"], df["Y"]) * self.params.scale
        return out
'''

MINIMAL_SOURCE: Final = (
    '"""Each row\'s distance from the origin."""\n'
    + _PER_SEQUENCE_BODY.format(name=MINIMAL_NAME)
)

MULTI_LABEL_SOURCE: Final = MINIMAL_SOURCE.replace(
    "    consumed_roots = ()\n",
    "    consumed_roots = ()\n    multi_label_reader = True\n",
    1,
)

LABELED_SOURCE: Final = (
    MINIMAL_SOURCE.replace(
        "from pathlib import Path\n",
        "from pathlib import Path\nfrom typing import Annotated\n",
        1,
    )
    .replace(
        "from mosaic.core.params import Params as ParamsBase\n",
        "from mosaic.core.params import Declared\n"
        "from mosaic.core.params import Params as ParamsBase\n",
        1,
    )
    .replace(
        "        scale: float = 1.0\n",
        "        scale: Annotated[\n"
        '            float, Declared("The factor.", descriptive_name="Scale")\n'
        "        ] = 1.0\n",
        1,
    )
)

CANARY_SOURCE: Final = (
    '"""Each row\'s distance from the origin, noting each import."""\n'
    "\n"
    "import json\n"
    "import os\n"
    "import sys\n"
    f"_canary = os.environ.get({CANARY_VARIABLE!r})\n"
    "if _canary:\n"
    "    with open(_canary, 'a', encoding='utf-8') as _handle:\n"
    "        _handle.write(json.dumps({'pid': os.getpid(), 'argv': sys.argv}) + '\\n')\n"
    + _PER_SEQUENCE_BODY.format(name=CANARY_NAME)
)

CANARY_PREFIX: Final = CANARY_SOURCE.partition("\nfrom pathlib import Path\n")[0] + "\n"
"""The top level of ``CANARY_SOURCE`` that notes each import, before its feature."""

NARROWING_SOURCE: Final = (
    MINIMAL_SOURCE.replace(f'name = "{MINIMAL_NAME}"', f'name = "{NARROWING_NAME}"')
    .replace("scale: float = 1.0", "scale: float = 1.0\n        wide: bool = False")
    .replace(
        "        self.params = self.Params.from_overrides(params)\n",
        "        self.params = self.Params.from_overrides(params)\n"
        "        if self.params.wide:\n"
        "            self.scope_dependent = True\n",
    )
)

GLOBAL_SOURCE: Final = f'''"""The mean distance from the origin over the scope."""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from mosaic.core.params import Params as ParamsBase
from mosaic.core.pipeline.types import DependencyLookup, InputStream, TrackInputs

_KEYS = ("frame", "time", "id", "group", "sequence")
_STATE = "mean.pkl"


class Mean:
    """The fitted mean distance."""

    def __init__(self, value: float) -> None:
        self.value = value


class MeanDistance:
    """Each row's distance from the origin less the mean over the scope."""

    name = "{GLOBAL_NAME}"
    version = "1"
    parallelizable = False
    scope_dependent = True
    accepts_overlap = False
    emits = "individual"
    consumed_roots = ()
    fits = True

    class Inputs(TrackInputs):
        pass

    class Params(ParamsBase):
        pass

    def __init__(self, inputs=None, params=None):
        self.inputs = inputs if inputs is not None else self.Inputs(("tracks",))
        self.params = self.Params.from_overrides(params)
        self.mean = None

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        path = run_root / _STATE
        if not path.exists():
            return False
        with path.open("rb") as handle:
            self.mean = pickle.load(handle)
        return True

    def fit(self, inputs: InputStream) -> None:
        distances = [
            np.hypot(df["X"], df["Y"]).to_numpy() for _key, df in inputs()
        ]
        self.mean = Mean(float(np.concatenate(distances).mean()))

    def save_state(self, run_root: Path) -> None:
        with (run_root / _STATE).open("wb") as handle:
            pickle.dump(self.mean, handle)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[[key for key in _KEYS if key in df.columns]].copy()
        out["centered"] = np.hypot(df["X"], df["Y"]) - self.mean.value
        return out
'''

POSE_SOURCE: Final = f'''"""The number of keypoints a pose holds."""

from pathlib import Path

import pandas as pd
from pydantic import Field

from mosaic.core.params import Params as ParamsBase
from mosaic.core.pipeline.types import DependencyLookup, InputStream, TrackInputs
from mosaic.core.pipeline.types.data_config import PoseConfig

_KEYS = ("frame", "time", "id", "group", "sequence")


class PoseCount:
    """The number of keypoints the pose config declares, on every row."""

    name = "{POSE_NAME}"
    version = "1"
    parallelizable = True
    scope_dependent = False
    accepts_overlap = False
    emits = "individual"
    consumed_roots = ()

    class Inputs(TrackInputs):
        pass

    class Params(ParamsBase):
        pose: PoseConfig = Field(default_factory=PoseConfig)
        keypoints: list[int | str] = [0]

    def __init__(self, inputs=None, params=None):
        self.inputs = inputs if inputs is not None else self.Inputs(("tracks",))
        self.params = self.Params.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        return None

    def save_state(self, run_root: Path) -> None:
        return None

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[[key for key in _KEYS if key in df.columns]].copy()
        out["keypoints"] = len(self.params.keypoints)
        return out
'''


BOUTS_SOURCE: Final = f'''"""One bout of each animal, where its X is over a threshold."""

from pathlib import Path

import pandas as pd

from mosaic.core.params import Params as ParamsBase
from mosaic.core.pipeline.types import DependencyLookup, InputStream, TrackInputs


class Bouts:
    """One bout per animal with a frame whose ``X`` is over ``threshold``.

    ``start`` is the first such frame. ``stop`` is the frame after the last one,
    so the stop frame does not count.
    """

    name = "{BOUTS_NAME}"
    version = "1"
    parallelizable = True
    scope_dependent = False
    accepts_overlap = False
    emits = "individual"
    consumed_roots = ()

    class Inputs(TrackInputs):
        pass

    class Params(ParamsBase):
        threshold: float = 5.0

    def __init__(self, inputs=None, params=None):
        self.inputs = inputs if inputs is not None else self.Inputs(("tracks",))
        self.params = self.Params.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        return None

    def save_state(self, run_root: Path) -> None:
        return None

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        over = df[df["X"] > self.params.threshold]
        bouts = over.groupby("id", as_index=False).agg(
            start=("frame", "min"), stop=("frame", "max")
        )
        bouts["stop"] += 1
        bouts["group"] = df["group"].iloc[0]
        bouts["sequence"] = df["sequence"].iloc[0]
        return bouts
'''

NO_INPUT_FIT_NAME: Final = "no-input-constant"

IN_BOUT_SOURCE: Final = f'''"""Marks the frames that lie in a bout of another run."""

from pathlib import Path
from typing import Annotated

import pandas as pd

from mosaic.behavior.feature_library.feature_template__per_sequence import (
    MyPerSequenceFeature,
)
from mosaic.core.params import Declared, Params
from mosaic.core.pipeline.types import Result


class InBout(MyPerSequenceFeature):
    """Marks the frames of each animal that lie in one of its bouts."""

    name = "{IN_BOUT_NAME}"
    version = "1"

    class Params(Params):
        bouts: Annotated[Result | None, Declared("The bouts to mark.")] = None

    def load_state(self, run_root, artifact_paths, dependency_lookups) -> bool:
        self._bouts: dict[tuple[str, str], Path] | None = dependency_lookups.get(
            "bouts"
        )
        return True

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[["frame", "time", "id", "group", "sequence"]].copy()
        out["in_bout"] = False
        if self._bouts is None:
            raise ValueError("{IN_BOUT_NAME} needs the params field bouts")
        entry = (str(df["group"].iloc[0]), str(df["sequence"].iloc[0]))
        path = self._bouts.get(entry)
        if path is None:
            return out
        for bout in pd.read_parquet(path).itertuples():
            inside = out["frame"].between(bout.start, bout.stop, inclusive="left")
            out.loc[inside & (out["id"] == bout.id), "in_bout"] = True
        return out
'''


_TRACK_INPUTS: Final = "    class Inputs(TrackInputs):\n        pass\n"
_NO_INPUTS: Final = '    class Inputs(Inputs[Result]):\n        _require = "empty"\n'

NO_INPUT_BOUTS_SOURCE: Final = reduce(
    lambda source, edit: source.replace(*edit, 1),
    (
        (
            "InputStream, TrackInputs\n",
            "InputStream, Inputs, Result\n",
        ),
        (_TRACK_INPUTS, _NO_INPUTS),
        ('self.Inputs(("tracks",))', "self.Inputs(())"),
    ),
    BOUTS_SOURCE,
)
"""``BOUTS_SOURCE`` taking no inputs, so a run of it has a ``__global__`` row alone."""

OPTIONAL_IN_BOUT_SOURCE: Final = IN_BOUT_SOURCE.replace(
    "from mosaic.core.pipeline.types import Result\n",
    "from mosaic.core.pipeline.types import Inputs, Result, TrackInput\n",
    1,
).replace(
    "    class Params(Params):\n",
    "    class Inputs(Inputs[TrackInput | Result]):\n"
    '        _require = "any"\n\n'
    "    class Params(Params):\n",
    1,
)
"""``IN_BOUT_SOURCE`` whose inputs may be left empty."""

NO_INPUT_FIT_SOURCE: Final = f'''"""A constant that a fit over no inputs saves."""

from pathlib import Path
from typing import Annotated

import pandas as pd

from mosaic.core.params import Declared
from mosaic.core.params import Params as ParamsBase
from mosaic.core.pipeline.types import (
    DefinitionModel,
    DependencyLookup,
    InputStream,
    Inputs,
    Result,
)

_STATE = "constant.txt"


class Constant:
    """Saves a constant, and applies the fit that ``model`` names."""

    name = "{NO_INPUT_FIT_NAME}"
    version = "1"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits = "individual"
    consumed_roots = ()
    fits = True

{_NO_INPUTS}
    class Params(ParamsBase):
        model: Annotated[
            DefinitionModel | None, Declared("The fit to apply.")
        ] = None

    def __init__(self, inputs=None, params=None):
        self.inputs = inputs if inputs is not None else self.Inputs(())
        self.params = self.Params.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return (artifact_paths.get("model", run_root) / _STATE).exists()

    def fit(self, inputs: InputStream) -> None:
        return None

    def save_state(self, run_root: Path) -> None:
        (run_root / _STATE).write_text("1", encoding="utf-8")

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df
'''


REPLACED_OP: Final = "assign-arenas"
"""The built-in op that ``OP_REPLACEMENT`` and ``OP_REMOVAL`` change."""

OP_REPLACEMENT: Final = f"""\
from mosaic.core.pipeline.ops import OPS, register_op

@register_op
class Replacement(OPS["{REPLACED_OP}"]):
    kind = "{REPLACED_OP}"
"""
"""Statements that put a class of the running source in place of a built-in op."""

OP_REMOVAL: Final = f"""\
from mosaic.core.pipeline.ops import OPS

del OPS["{REPLACED_OP}"]
"""
"""Statements that remove a built-in op from its registry."""


def _replaced(source: str, old: str, new: str) -> str:
    """*source* with its one occurrence of *old* replaced by *new*."""
    assert source.count(old) == 1, old
    return source.replace(old, new)


_SAVE_STATE_END: Final = (
    '        with (run_root / _STATE).open("wb") as handle:\n'
    "            pickle.dump(self.mean, handle)\n"
)

TABLED_SOURCE: Final = CANARY_PREFIX + reduce(
    lambda source, edit: _replaced(source, *edit),
    (
        (f'name = "{GLOBAL_NAME}"', f'name = "{TABLED_NAME}"'),
        (
            "from mosaic.core.params import Params as ParamsBase\n",
            "from mosaic.core.params import Params as ParamsBase\n"
            "from mosaic.core.pipeline.writers import write_parquet_atomic\n",
        ),
        (
            "    fits = True\n",
            f"    fits = True\n    run_tables = ({TABLED_TABLE!r},)\n",
        ),
        (
            _SAVE_STATE_END,
            _SAVE_STATE_END
            + "        _ = write_parquet_atomic(\n"
            + '            pd.DataFrame({"mean": [self.mean.value]}),\n'
            + f"            run_root / {TABLED_TABLE!r},\n"
            + "        )\n",
        ),
    ),
    GLOBAL_SOURCE,
)

_FIT_START: Final = "    def fit(self, inputs: InputStream) -> None:\n"
_STATE_PATH: Final = "        path = run_root / _STATE\n"

APPLYING_SOURCE: Final = reduce(
    lambda source, edit: _replaced(source, *edit),
    (
        (f'name = "{GLOBAL_NAME}"', f'name = "{APPLYING_NAME}"'),
        ("import pickle\n", "import json\nimport os\nimport pickle\n"),
        (
            "from pathlib import Path\n",
            "from pathlib import Path\nfrom typing import Annotated\n",
        ),
        (
            "from mosaic.core.params import Params as ParamsBase\n"
            "from mosaic.core.pipeline.types import DependencyLookup, InputStream, TrackInputs\n",
            "from mosaic.core.params import Declared\n"
            "from mosaic.core.params import Params as ParamsBase\n"
            "from mosaic.core.pipeline.types import (\n"
            "    DefinitionModel,\n"
            "    DependencyLookup,\n"
            "    InputStream,\n"
            "    TrackInputs,\n"
            ")\n",
        ),
        (
            "    class Params(ParamsBase):\n        pass\n",
            "    class Params(ParamsBase):\n"
            "        model: Annotated[\n"
            '            DefinitionModel | None, Declared("The fit to apply.")\n'
            "        ] = None\n",
        ),
        (
            _STATE_PATH,
            '        path = artifact_paths.get("model", run_root) / _STATE\n',
        ),
        (
            _FIT_START,
            _FIT_START + f"        _canary = os.environ.get({CANARY_VARIABLE!r})\n"
            "        if _canary:\n"
            "            with open(_canary, 'a', encoding='utf-8') as _handle:\n"
            "                _handle.write(json.dumps({'pid': os.getpid()}) + '\\n')\n",
        ),
    ),
    GLOBAL_SOURCE,
)

APPLYING_SECOND_SOURCE: Final = (
    APPLYING_SOURCE + "# A second version of the same name.\n"
)

MISREADING_SOURCE: Final = _replaced(
    _replaced(
        APPLYING_SOURCE,
        'path = artifact_paths.get("model", run_root) / _STATE',
        "path = run_root / _STATE",
    ),
    f'name = "{APPLYING_NAME}"',
    f'name = "{MISREADING_NAME}"',
)

BOUT_TOTAL_SOURCE: Final = f'''"""The frames of the referred bouts over the entries that a fit reads."""

import os
import pickle
from pathlib import Path
from typing import Annotated

import pandas as pd

from mosaic.core.params import Declared
from mosaic.core.params import Params as ParamsBase
from mosaic.core.pipeline.types import (
    DefinitionModel,
    DependencyLookup,
    InputStream,
    Result,
    TrackInputs,
)

_STATE = "total.pkl"


def _note(line: str) -> None:
    canary = os.environ.get({CANARY_VARIABLE!r})
    if canary:
        with open(canary, "a", encoding="utf-8") as handle:
            handle.write(line + "\\n")


class BoutTotal:
    """Writes on each row the bout frames that the fit counted."""

    name = "{BOUT_TOTAL_NAME}"
    version = "1"
    parallelizable = False
    scope_dependent = True
    accepts_overlap = False
    emits = "individual"
    consumed_roots = ()
    fits = True

    class Inputs(TrackInputs):
        pass

    class Params(ParamsBase):
        bouts: Annotated[Result | None, Declared("The bouts to count.")] = None
        model: Annotated[
            DefinitionModel | None, Declared("The fit to apply.")
        ] = None

    def __init__(self, inputs=None, params=None):
        self.inputs = inputs if inputs is not None else self.Inputs(("tracks",))
        self.params = self.Params.from_overrides(params)
        self.total = 0

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._bouts = dependency_lookups.get("bouts") or {{}}
        path = artifact_paths.get("model", run_root) / _STATE
        if not path.exists():
            return False
        with path.open("rb") as handle:
            self.total = pickle.load(handle)
        return True

    def bind_fit_inputs(self, digest: str) -> None:
        _note(f"inputs {{digest}}")

    def fit(self, inputs: InputStream) -> None:
        _note("fit")
        self.total = 0
        for _key, df in inputs():
            entry = (str(df["group"].iloc[0]), str(df["sequence"].iloc[0]))
            path = self._bouts.get(entry)
            if path is not None:
                bouts = pd.read_parquet(path)
                self.total += int((bouts["stop"] - bouts["start"]).sum())

    def save_state(self, run_root: Path) -> None:
        with (run_root / _STATE).open("wb") as handle:
            pickle.dump(self.total, handle)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[["frame", "time", "id", "group", "sequence"]].copy()
        out["total"] = self.total
        return out
'''

SCOPE_FREE_BOUT_TOTAL_SOURCE: Final = _replaced(
    BOUT_TOTAL_SOURCE, "scope_dependent = True", "scope_dependent = False"
)

# Only a class that declares ``fits`` may hold a ``model``.
UNDECLARED_BOUT_TOTAL_SOURCE: Final = reduce(
    lambda source, edit: _replaced(source, *edit),
    (
        ("    fits = True\n", ""),
        (
            "        model: Annotated[\n"
            '            DefinitionModel | None, Declared("The fit to apply.")\n'
            "        ] = None\n",
            "",
        ),
    ),
    SCOPE_FREE_BOUT_TOTAL_SOURCE,
)

PINNED_BOUT_TOTAL_SOURCE: Final = reduce(
    lambda source, edit: _replaced(source, *edit),
    (
        (
            "    fits = True\n",
            '    fits = True\n    fit_set_pinned_by = "bouts"\n',
        ),
        (
            "        if not path.exists():\n            return False\n",
            "        if not path.exists():\n"
            '            self.fitted_entries = (("g", "s1"), ("g", "s2"))\n'
            "            return False\n"
            "        self.fitted_entries = None\n",
        ),
        (
            "        for _key, df in inputs():\n"
            '            entry = (str(df["group"].iloc[0]), str(df["sequence"].iloc[0]))\n',
            "        for entry in self.fitted_entries or ():\n",
        ),
    ),
    SCOPE_FREE_BOUT_TOTAL_SOURCE,
)

HELPED_MEAN_NAME: Final = "helped-mean-distance"
MEAN_HELPER_NAME: Final = "means"

_MEAN_CLASS: Final = '''class Mean:
    """The fitted mean distance."""

    def __init__(self, value: float) -> None:
        self.value = value
'''

MEAN_HELPER_SOURCE: Final = f'''"""The state of a mean distance."""


{_MEAN_CLASS}'''

HELPED_MEAN_SOURCE: Final = reduce(
    lambda source, edit: _replaced(source, *edit),
    (
        (f'name = "{GLOBAL_NAME}"', f'name = "{HELPED_MEAN_NAME}"'),
        (f"\n\n{_MEAN_CLASS}", ""),
        (
            "from mosaic.core.pipeline.types import DependencyLookup, InputStream, TrackInputs\n",
            "from mosaic.core.pipeline.types import DependencyLookup, InputStream, TrackInputs\n"
            f"\nfrom .{MEAN_HELPER_NAME} import Mean\n",
        ),
    ),
    GLOBAL_SOURCE,
)

_APPLY_START: Final = "    def apply(self, df: pd.DataFrame) -> pd.DataFrame:\n"

PARALLEL_APPLYING_SOURCE: Final = reduce(
    lambda source, edit: _replaced(source, *edit),
    (
        (f'name = "{APPLYING_NAME}"', f'name = "{PARALLEL_APPLYING_NAME}"'),
        ("parallelizable = False", "parallelizable = True"),
        (
            _APPLY_START,
            _APPLY_START + f"        _canary = os.environ.get({CANARY_VARIABLE!r})\n"
            "        if _canary:\n"
            "            with open(_canary, 'a', encoding='utf-8') as _handle:\n"
            "                _handle.write(json.dumps({'applied': os.getpid()}) + '\\n')\n",
        ),
    ),
    APPLYING_SOURCE,
)


SHARED_HELPER_NAME: Final = "excursions"
SHARED_DISTANCE_NAME: Final = "shared-distance"
SHARED_OFFSET_NAME: Final = "shared-offset"

SHARED_HELPER_SOURCE: Final = '''"""The shared base of the distance features."""

from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import Field

from mosaic.core.params import DeclaredModel
from mosaic.core.params import Params as ParamsBase
from mosaic.core.pipeline.types import DependencyLookup, InputStream, TrackInputs

_KEYS = ("frame", "time", "id", "group", "sequence")


class Scaling(DeclaredModel):
    """How a distance is scaled."""

    factor: float = 1.0
    offset: float = 0.0


class Origin:
    """A state that pickles."""

    def __init__(self, x: float) -> None:
        self.x = x


def distance(df: pd.DataFrame) -> pd.Series:
    """Each row's distance from the origin."""
    return np.hypot(df["X"], df["Y"])


class DistanceParams(ParamsBase):
    """The params every distance feature has."""

    scaling: Scaling = Field(default_factory=Scaling)


class DistanceFeature:
    """Reads tracks per entry and leaves ``measure`` to the subclass."""

    version = "1"
    parallelizable = True
    scope_dependent = False
    accepts_overlap = False
    emits = "individual"
    consumed_roots = ()

    class Inputs(TrackInputs):
        pass

    class Params(DistanceParams):
        pass

    def __init__(self, inputs=None, params=None):
        self.inputs = inputs if inputs is not None else self.Inputs(("tracks",))
        self.params = self.Params.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        return None

    def save_state(self, run_root: Path) -> None:
        return None

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df[[key for key in _KEYS if key in df.columns]].copy()
        out["distance"] = self.measure(df)
        return out
'''

SHARED_HELPER_SECOND_SOURCE: Final = SHARED_HELPER_SOURCE.replace(
    'return np.hypot(df["X"], df["Y"])', 'return 2 * np.hypot(df["X"], df["Y"])', 1
)

SHARED_DISTANCE_SOURCE: Final = f'''"""Each row's scaled distance from the origin."""

import pandas as pd

from .{SHARED_HELPER_NAME} import DistanceFeature, distance


class SharedDistance(DistanceFeature):
    """Each row's scaled distance from the origin."""

    name = "{SHARED_DISTANCE_NAME}"

    def measure(self, df: pd.DataFrame) -> pd.Series:
        return distance(df) * self.params.scaling.factor
'''

SHARED_OFFSET_SOURCE: Final = f'''"""Each row's offset distance from the origin."""

import pandas as pd

from . import {SHARED_HELPER_NAME}


class SharedOffset({SHARED_HELPER_NAME}.DistanceFeature):
    """Each row's offset distance from the origin."""

    name = "{SHARED_OFFSET_NAME}"

    def measure(self, df: pd.DataFrame) -> pd.Series:
        return {SHARED_HELPER_NAME}.distance(df) + self.params.scaling.offset
'''

NOTED_NAME: Final = "noted-distance"
NOTED_HELPER_NAME: Final = "noted"
NOTED_HELPER_SOURCE: Final = CANARY_PREFIX + "\nSCALE = 2.0\n"
NOTED_SOURCE: Final = (
    CANARY_PREFIX
    + f"\nfrom .{NOTED_HELPER_NAME} import SCALE\n"
    + _PER_SEQUENCE_BODY.format(name=NOTED_NAME).replace(
        "scale: float = 1.0", "scale: float = SCALE", 1
    )
)


PAIRED_HELPERS: Final = {"first": "FIRST = 1\n", "second": "SECOND = 2\n"}
PAIRED_SOURCE: Final = MINIMAL_SOURCE + "\nfrom . import first, second\n"


def files_digest(source: str, helpers: Mapping[str, str]) -> str:
    """The digest of the version that *source* and the helper texts give."""
    return definition_digest(
        source.encode("utf-8"),
        {name: text.encode("utf-8") for name, text in helpers.items()},
    )


def built_by_class(cls: type[Feature], params: Mapping[str, object] | None) -> Feature:
    """An instance of *cls*, built by calling the class with default inputs.

    A worker builds a feature the same way, by calling its class directly
    rather than through ``build_feature``, so the instance holds what its
    constructor gave it. The ``Feature`` protocol declares no constructor, so
    the call goes through ``type.__call__`` and the result is narrowed by
    ``isinstance``.
    """
    built: object = type.__call__(cls, None, None if params is None else dict(params))
    assert isinstance(built, cls)
    return built


def fit_result(ds: Dataset, slug: str, entry: tuple[str, str]) -> Result[str]:
    """Run the definition *slug* over the one entry *entry*.

    The run is a fit of a definition that fits, and tracks no attempt.

    Args:
        ds: The dataset that defines *slug*.
        slug: The ``def:`` slug, bare or pinned to a digest.
        entry: The ``(group, sequence)`` the run covers.

    Returns:
        The result of the run.
    """
    from mosaic.core.pipeline.definitions.define import load_feature_definition
    from mosaic.core.pipeline.run import run_feature
    from mosaic.core.scope import Scope

    feature = load_feature_definition(ds, slug)()
    return run_feature(ds, feature, scope=Scope(entries=[entry]), track=False)


def fit_over(ds: Dataset, slug: str, entry: tuple[str, str]) -> str:
    """The run id of the definition *slug* run over the one entry *entry*.

    Args:
        ds: The dataset that defines *slug*.
        slug: The ``def:`` slug, bare or pinned to a digest.
        entry: The ``(group, sequence)`` the run covers.
    """
    run_id = fit_result(ds, slug, entry).run_id
    assert run_id is not None
    return run_id


def applying_instance(
    ds: Dataset,
    model: Mapping[str, object],
    slug: str = f"def:{APPLYING_NAME}",
) -> Feature:
    """An instance of the applying definition *slug* whose ``model`` is *model*.

    The instance is built as a recipe step is, by ``build_feature`` under a
    definition scope that loads code.

    Args:
        ds: The dataset that defines *slug*.
        model: The ``model`` param: a mapping naming a storage and, to name a
            run, its ``run_id``.
        slug: The ``def:`` slug, bare or pinned to a digest.
    """
    with definition_scope(ds, load=True):
        return build_feature(slug, None, {"model": dict(model)})


def distances_from_origin(group: str, sequence: str, n_ids: int = 1) -> pd.Series:
    """The distance from the origin of each row of an entry's track table.

    Args:
        group: The entry's group.
        sequence: The entry's sequence.
        n_ids: The individuals per frame of the table.
    """
    table = track_table(group, sequence, n_ids=n_ids)
    return pd.Series(np.hypot(table["X"], table["Y"]))


def defined_dataset(
    tmp_path: Path,
    sources: Mapping[str, str],
    helpers: Mapping[str, Mapping[str, str]] | None = None,
) -> Dataset:
    """A dataset under *tmp_path* with two tracked sequences that defines *sources*.

    Args:
        tmp_path: The directory the dataset is made in, as ``tmp_path / "dataset"``.
        sources: Each definition name and the source defined under it, defined in
            order.
        helpers: The helper files of the definitions that have any, by definition
            name, each the text of a file by its module name.
    """
    from mosaic.core.pipeline.definitions.define import define_feature

    dataset = make_dataset(tmp_path / "dataset")
    add_track_sequences(dataset, ("g", "s1"), ("g", "s2"))
    for name, source in sources.items():
        _ = define_feature(dataset, name, source, (helpers or {}).get(name))
    return dataset


def noting_loaded_entries(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The keys of the entries whose load the runs after this call describe."""
    from mosaic.core.pipeline.run import EntryLoader

    loaded: list[str] = []
    entry_load = EntryLoader.entry_load

    def noting(
        loader: EntryLoader, key: str, series: SeriesLoad[NeighborLoad] | None = None
    ) -> EntryLoad:
        loaded.append(key)
        return entry_load(loader, key, series)

    monkeypatch.setattr(EntryLoader, "entry_load", noting)
    return loaded


def settled_bouts_dataset(tmp_path: Path) -> tuple[Dataset, Result]:
    """A dataset defining ``in-bout`` and ``bouts``, with a settled run of ``bouts``.

    The tracks of both sequences are empty. The run therefore stays out of the
    index, and it settled by rule.
    """
    from mosaic.core.pipeline.definitions.define import define_feature
    from mosaic.core.pipeline.run import run_feature

    ds = make_dataset(tmp_path / "dataset")
    variant = "convert-trex.0.2-1111111111"
    add_tracks_variant(ds, variant, "s1", "s2", std_format="mosaic_v1")
    for sequence in ("s1", "s2"):
        empty_tracks_table(ds, variant, ("", sequence))
    _ = define_feature(ds, IN_BOUT_NAME, IN_BOUT_SOURCE)
    _ = define_feature(ds, BOUTS_NAME, BOUTS_SOURCE)
    with definition_scope(ds, load=True):
        bouts = build_feature(f"def:{BOUTS_NAME}", None, None)
    return ds, run_feature(ds, bouts, track=False)


def redeclare_field(
    monkeypatch: pytest.MonkeyPatch,
    model: type[BaseModel],
    field: str,
    changed: Callable[[Declared], Declared],
) -> None:
    """Replace the ``Declared`` of *model*'s *field* with *changed* of it for one test.

    Change the model before a subclass of it is created: the subclass copies the
    field as it then is.
    """
    info = model.model_fields[field]
    declared = own_declaration(info)
    assert declared is not None, f"{model.__name__}.{field} carries no Declared"
    metadata: list[object] = info.metadata
    redeclared = changed(declared)
    monkeypatch.setattr(
        info,
        "metadata",
        [redeclared if each is declared else each for each in metadata],
    )


def label_field(
    monkeypatch: pytest.MonkeyPatch, model: type[BaseModel], field: str, label: str
) -> None:
    """Give the ``Declared`` of *model*'s *field* a descriptive name for one test."""
    redeclare_field(
        monkeypatch,
        model,
        field,
        lambda declared: replace(declared, descriptive_name=label),
    )


def imported_definitions() -> list[str]:
    """The names of the definition modules this process has imported."""
    return [name for name in sys.modules if name.startswith("mosaic_definitions.")]


def fits_noted(canary: Path) -> int:
    """The fits that a definition noted in *canary*, one line ``fit`` each."""
    return canary.read_text().splitlines().count("fit")


def forget_imported_definitions() -> None:
    """Remove every definition module from ``sys.modules``, and every refusal."""
    loader.forget_registry_refusals()
    for name in imported_definitions():
        del sys.modules[name]


def plan_refused(
    ds: Dataset,
    recipe: Recipe,
    *,
    bind: Mapping[str, BoundRef] | None = None,
    pins: Mapping[str, str] | None = None,
    applies_request_id: str | None = None,
) -> Plan:
    """The plan of *recipe*, after checking that a refusing plan raises its problems.

    The plan is made twice: without refusing, and refusing, which must raise
    ``RecipeRefused`` with the same problems. The definition modules imported
    before are forgotten first, and neither plan may import one.

    Returns:
        The plan made without refusing.
    """
    forget_imported_definitions()
    plan = plan_pipeline(
        ds,
        recipe,
        bind=bind,
        pins=pins,
        applies_request_id=applies_request_id,
        refuse=False,
    )
    with pytest.raises(RecipeRefused) as refused:
        _ = plan_pipeline(
            ds, recipe, bind=bind, pins=pins, applies_request_id=applies_request_id
        )
    assert not imported_definitions()
    assert refused.value.plan.problems == plan.problems
    return plan


@contextmanager
def definitions_forgotten() -> Generator[None]:
    """Remove the definition modules imported inside, and the caches filled inside.

    The loader's registry refusals are forgotten on entry and on exit.

    Two datasets that define one source share a module name. A module left in
    ``sys.modules`` answers a later test's load without reading its files.
    """
    before = set(imported_definitions())
    loader.forget_registry_refusals()
    clear_definition_caches()
    try:
        yield
    finally:
        loader.forget_registry_refusals()
        clear_definition_caches()
        for name in set(imported_definitions()) - before:
            _ = sys.modules.pop(name)


def noting_definition_loads(
    monkeypatch: pytest.MonkeyPatch, builders: ModuleType
) -> list[tuple[str, str]]:
    """Note each step feature that *builders* builds and each definition loaded.

    Replaces ``builders.build_step_feature`` and ``loader.load_definition`` for the
    test. The events, in order, are ``("build", <the step's feature slug>)`` and
    ``("load", "def:<name>@<digest>")``.
    """
    events: list[tuple[str, str]] = []
    build = builders.build_step_feature
    load = loader.load_definition

    def noting_build(spec: StepSpec) -> Feature:
        events.append(("build", spec.feature))
        return build(spec)

    def noting_load(definitions_dir: Path, name: str, digest: str) -> type[Feature]:
        events.append(("load", f"def:{name}@{digest}"))
        return load(definitions_dir, name, digest)

    monkeypatch.setattr(builders, "build_step_feature", noting_build)
    monkeypatch.setattr(loader, "load_definition", noting_load)
    return events
