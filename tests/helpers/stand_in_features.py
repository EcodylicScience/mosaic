"""Stand-in features that declare which source roots they consume.

The provenance walk, delete sets, media rearrangement and source staleness are all
decided by a feature's ``consumed_roots``. Their tests run a feature that does nothing
but declare one. :class:`LossyFeature` loses the entries it is told to and
:class:`ScopedFeature` also declares ``scope_dependent``, for the tests of how a run is
measured against the entries it was asked for. :class:`PairClusterFeature` writes pair
rows for the tests of scoring them. :class:`FittingFeature` fits once per run root and
saves its state, for the tests of the claim a fit holds, and
:class:`ScopedFittingFeature` fits over its scope, for the tests of a fit whose recorded
entries change. :class:`CenteringFeature` fits a mean and applies it, in worker
processes too, for the tests of a fit that a linked dataset holds.
:class:`TracksFit` fits over the tracks of its scope, for the tests of the camera that a
fit is of.
:class:`ParallelFeature` declares ``parallelizable``, and a subclass that sets
``kill_on`` ends the process computing those sequences, for the tests of a run that
computes several entries at once. :class:`LabelsClassifier` reads ground-truth labels
and records the file of each entry it is handed, for the tests of labels that a linked
dataset holds. :class:`CountsItsBuilds`, :class:`FailsItsFirstBuild` and
:class:`AlwaysFailsItsBuild` count or fail the builds of a process worker, for the tests
of a worker that builds its feature once. :class:`HoldsUntilReleased` stops in the
entries it names until the test releases them, and can make the write or the trim of an
entry fail, slow or end in the worker process that computes it, for the tests of how a
run ends with entries in flight and of what it measures. Its ``unreadable-input`` fault
fails the load of an entry in the worker process that loads it. :class:`HoldsBC` holds
``seq_b`` and ``seq_c``. :class:`SidecarFeature` writes a flag file beside each entry and
accepts a cached entry only while its flag exists, for the tests of a feature's own
output check.
"""

from __future__ import annotations

import errno
import json
import multiprocessing
import os
import signal
import threading
import time
from collections.abc import Callable, Collection, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
import pandas as pd
from pydantic import Field

from mosaic.core.annotations.tag_table import TagRead
from mosaic.core.entry import parse_entry_key
from mosaic.core.json_value import JsonValue
from mosaic.core.params import Params
from mosaic.core.pipeline import entry_task, writers
from mosaic.core.pipeline._loaders import LoadSpec
from mosaic.core.pipeline._utils import FeatureMeta, atomic_write
from mosaic.core.pipeline.behavior_reads import BEHAVIOR_ROOT
from mosaic.core.pipeline.stored_table import StoredTable
from mosaic.core.pipeline.types import (
    DependencyLookup,
    InputRequire,
    path_lookup,
    GroundTruthLabelsSource,
    Inputs,
    InputStream,
    Result,
    TrackInput,
    TrackInputs,
)
from mosaic.core.pipeline.feature_levels import EmitsLevel
from mosaic.core.pipeline.loading import CoreSelector
from mosaic.core.pipeline.writers import FeatureOutput
from mosaic.core.revision_labels import RevisionLabels
from tests.helpers.entry_writes import wrapped_write
from tests.helpers.spies import around


class _P(Params):
    pass


class CropLike:
    """A per-frame feature that opens video: it declares ``media_raw``.

    The four protocol methods carry the protocol's own parameter names and types
    rather than ``object`` stand-ins. A structural protocol matches on parameter
    *names*, so a stub spelling them differently is not a ``Feature``, and every
    module passing one to ``run_feature`` inherited that error.
    """

    name = "prov-crop"
    version = "0.1"
    parallelizable = False
    scope_dependent = False
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = ("media_raw",)

    def __init__(
        self,
        inputs: Inputs | None = None,
        params: dict[str, object] | _P | None = None,
    ) -> None:
        self.inputs = inputs if inputs is not None else Inputs(("tracks",))
        self.params = params if isinstance(params, _P) else _P.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df


class PlainFeature(CropLike):
    """The ordinary shape: forty of forty-two features declare no source root."""

    name = "prov-plain"
    consumed_roots: tuple[str, ...] = ()


class _NoInputs(Inputs[Result]):
    _require: ClassVar[InputRequire] = "empty"


class GlobalFeature(PlainFeature):
    """A feature without pipeline inputs: it writes one row for the whole run."""

    name = "prov-global"

    def __init__(self) -> None:
        super().__init__()
        self.inputs = _NoInputs(())


class _TagFields(_P):
    fields: list[str] = Field(default_factory=list)


class TagReader(PlainFeature):
    """A per-entry feature that reads the sequence tags of ``fields`` and writes none.

    It declares the ``tags`` root. Each row of its run records its entry's digest
    of those tags, for the tests of the cells that a tag edit moves.
    """

    name = "prov-tag-reader"
    accepts_overlap = False
    emits: EmitsLevel = "as-input"
    consumed_roots: tuple[str, ...] = ("tags",)

    def __init__(
        self, fields: tuple[str, ...] = ("treatment",), inputs: Inputs | None = None
    ) -> None:
        super().__init__(inputs=inputs, params=_TagFields(fields=list(fields)))
        self.fields = fields

    def tag_read(self) -> TagRead:
        """The tags named by ``fields``, with no column written."""
        return TagRead(sequence_tags=self.fields, writes=frozenset())


class AsInputFeature(PlainFeature):
    """A per-entry feature that declares no root and whose output another feature reads."""

    name = "prov-as-input"
    accepts_overlap = False
    emits: EmitsLevel = "as-input"


class FeatureInputReader(AsInputFeature):
    """A per-entry feature built over the output of the feature runs it is given."""

    name = "prov-input-reader"


class MediaDeclarer(AsInputFeature):
    """An :class:`AsInputFeature` that declares ``media_raw``."""

    name = "prov-media-declarer"
    consumed_roots: tuple[str, ...] = ("media_raw",)


class ArenaDeclarer(AsInputFeature):
    """An :class:`AsInputFeature` that declares ``arenas``."""

    name = "prov-arena-declarer"
    consumed_roots: tuple[str, ...] = ("arenas",)


def _lose_the_named(df: pd.DataFrame, lost: Collection[str]) -> None:
    """Raise the error of a lost entry when *df* is an entry of a sequence of *lost*."""
    if not df.empty and str(df["sequence"].iloc[0]) in lost:
        raise RuntimeError("a lost entry")


class LossyFeature(PlainFeature):
    """A scope-free per-entry feature that fails on the sequences it is told to.

    Its apply raises for the sequences named in *fail_on*, so a test can make a
    run lose an entry inside the scope it was asked for.
    """

    name = "prov-lossy"

    def __init__(self, fail_on: tuple[str, ...] = ()) -> None:
        super().__init__()
        self.fail_on = frozenset(fail_on)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        _lose_the_named(df, self.fail_on)
        return df


class ScopedFeature(LossyFeature):
    """A :class:`LossyFeature` whose scope is hashed into its run id."""

    name = "prov-scoped"
    scope_dependent = True


class ParallelFeature(PlainFeature):
    """A per-entry feature that may compute several entries at once.

    A subclass that names sequences in ``kill_on`` ends the process computing one
    of them with SIGKILL, as a host does a process it runs out of memory for, and
    one that names sequences in ``fail_on`` loses their entries as
    :class:`LossyFeature` does. The names are class attributes because a process
    worker rebuilds the feature from its class and parameters, and an instance
    attribute would not reach it.
    """

    name = "prov-parallel"
    parallelizable = True
    accepts_overlap = False
    emits: EmitsLevel = "as-input"
    kill_on: tuple[str, ...] = ()
    fail_on: tuple[str, ...] = ()

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if not df.empty and str(df["sequence"].iloc[0]) in self.kill_on:
            os.kill(os.getpid(), signal.SIGKILL)
        _lose_the_named(df, self.fail_on)
        return df


class SidecarFeature:
    """A per-entry feature whose entry is valid only while its ``<sequence>.flag`` exists.

    Each computed entry writes its flag into the run root its feature loaded. The
    validator reads only its arguments, as a pipeline calls it on an instance that
    has loaded nothing. ``checked_roots`` collects the roots the validator receives
    and ``computed`` the sequences computed, both across instances.
    """

    name = "test-sidecar-output"
    version = "0.1"
    category = "per-frame"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "as-input"
    consumed_roots: tuple[str, ...] = ()
    checked_roots: ClassVar[list[Path]] = []
    computed: ClassVar[list[str]] = []

    class Inputs(Inputs[TrackInput]):
        pass

    class Params(Params):
        pass

    def __init__(
        self,
        inputs: SidecarFeature.Inputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs: SidecarFeature.Inputs = inputs or self.Inputs(("tracks",))
        self.params: SidecarFeature.Params = self.Params.from_overrides(params)
        self._flag_root: Path | None = None

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        self._flag_root = run_root
        return True

    def fit(self, inputs: InputStream) -> None:
        return None

    def save_state(self, run_root: Path) -> None:
        return None

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        assert self._flag_root is not None
        sequence = str(df["sequence"].iloc[0])
        _ = (self._flag_root / f"{sequence}.flag").write_text("x")
        self.computed.append(sequence)
        return df

    def check_output(self, meta: FeatureMeta, run_root: Path) -> bool:
        self.checked_roots.append(run_root)
        return (run_root / f"{meta.sequence}.flag").exists()


class RaisingSidecarFeature(SidecarFeature):
    """A :class:`SidecarFeature` whose validator raises."""

    name = "test-sidecar-output-raising"

    def check_output(self, meta: FeatureMeta, run_root: Path) -> bool:
        raise RuntimeError("validator boom")


HOLD_DIRECTORY_VARIABLE = "MOSAIC_TEST_HOLD_DIRECTORY"
"""The variable naming the directory that :class:`HoldsUntilReleased` marks in."""

_HOLD_SECONDS = 120.0


_RELEASE_POLL_SECONDS = 0.02

type InWorkerFault = Literal[
    "full-disk",
    "trim",
    "slow-write",
    "kill-in-write",
    "kill-after-rename",
    "unreadable-input",
]
"""A fault :class:`HoldsUntilReleased` installs in the worker process it runs in.

``full-disk`` makes the write of an entry raise ``OSError``, as a full disk does,
and ``trim`` makes the trim of an overlapped entry raise ``ValueError``.
``unreadable-input`` makes the load of an entry in its task raise
``OSError(errno.EIO)``, as an unreadable disk does.
``slow-write`` waits ``write_seconds`` before the write of an entry.
``kill-in-write`` ends the worker with SIGKILL once the write of an entry has filled
its temporary file and before the rename, and ``kill-after-rename`` once the write
has returned. Each kill first waits for the ``computed-<sequence>`` mark of every
sequence of ``kill_once_computed``, and touches ``killed``, in the hold directory.
"""

_INSTALLED_FAULTS: set[InWorkerFault] = set()
"""The faults installed in this process, each once."""


def _await_files(paths: Collection[Path], timed_out: str) -> None:
    """Return once every file of *paths* exists.

    Raises:
        TimeoutError: After ``_HOLD_SECONDS`` with a file missing, with the
            message *timed_out*.
    """
    deadline = time.monotonic() + _HOLD_SECONDS
    while not all(path.exists() for path in paths):
        if time.monotonic() >= deadline:
            raise TimeoutError(timed_out)
        time.sleep(_RELEASE_POLL_SECONDS)


def _kill_this_worker(marks: Path) -> None:
    """Touch ``killed`` in *marks*, then end this process with SIGKILL."""
    (marks / "killed").touch()
    os.kill(os.getpid(), signal.SIGKILL)


def _install_fault(
    fault: InWorkerFault,
    sequences: frozenset[str],
    *,
    write_seconds: float,
    once_computed: tuple[str, ...],
) -> None:
    """Make *fault* reach the entries of *sequences* in this process, once per process.

    The fault replaces a module global of ``entry_task`` or ``writers``, which the
    entry task and ``write_parquet_atomic`` look up at the call, so it takes effect
    for the load, the write or the trim of the entry being computed.
    """
    if fault in _INSTALLED_FAULTS:
        return
    _INSTALLED_FAULTS.add(fault)
    if fault == "unreadable-input":
        real_load = entry_task.load_entry_data

        def load(
            file_specs: list[tuple[StoredTable, LoadSpec]],
            load_now: Callable[[], pd.DataFrame | None],
        ) -> pd.DataFrame | None:
            if any(table.path.stem in sequences for table, _ in file_specs):
                raise OSError(errno.EIO, "input/output error")
            return load_now()

        entry_task.load_entry_data = around(real_load, load)
    elif fault in ("full-disk", "slow-write"):

        def before(meta: FeatureMeta) -> None:
            if meta.sequence in sequences:
                if fault == "full-disk":
                    message = "no space left on device"
                    raise OSError(message)
                time.sleep(write_seconds)

        entry_task.write_output = wrapped_write(before)
    elif fault == "trim":
        real_trim = entry_task.trim_feature_output

        def trim_feature_output(
            df: FeatureOutput, selector: CoreSelector
        ) -> FeatureOutput:
            if parse_entry_key(selector.entry_key)[1] in sequences:
                message = "the overlap could not be trimmed"
                raise ValueError(message)
            return real_trim(df, selector)

        entry_task.trim_feature_output = trim_feature_output
    else:
        real_atomic_write = writers.atomic_write_digested
        in_write = fault == "kill-in-write"

        def atomic_write_digested(
            final_path: Path,
            write_fn: Callable[[Path], object],
            *,
            create_parent: bool = True,
        ) -> str:
            if parse_entry_key(final_path.stem)[1] not in sequences:
                return real_atomic_write(
                    final_path, write_fn, create_parent=create_parent
                )
            marks = Path(os.environ[HOLD_DIRECTORY_VARIABLE])
            computed = [marks / f"computed-{name}" for name in once_computed]
            _await_files(computed, f"the run never computed {', '.join(once_computed)}")

            def write_then_die(temp: Path) -> None:
                _ = write_fn(temp)
                _kill_this_worker(marks)

            if in_write:
                return real_atomic_write(
                    final_path, write_then_die, create_parent=create_parent
                )
            written = real_atomic_write(
                final_path, write_fn, create_parent=create_parent
            )
            _kill_this_worker(marks)
            return written

        writers.atomic_write_digested = atomic_write_digested


class HoldsUntilReleased(ParallelFeature):
    """Waits in each entry named in ``hold_on`` until the test releases it.

    Each entry it applies leaves an empty file ``applied-<sequence>`` in the
    directory that ``HOLD_DIRECTORY_VARIABLE`` names, so a test reads what a run
    computed in any worker. On entering an entry named in ``hold_on`` it writes its
    process id into a file named for the sequence there, then waits for a file
    named ``release`` and returns once it exists. It fails after ``_HOLD_SECONDS``
    without one. It holds in serial, thread and process mode alike, and the names
    are a class attribute for the reason ``kill_on`` is.

    A subclass that names a ``fault`` makes the load, the write or the trim of the
    entries of ``fault_on`` fail, slow or end in the worker process that computes
    them, where a test's monkeypatch does not reach. ``write_seconds`` is the wait
    of ``slow-write``, and ``kill_once_computed`` the sequences whose computed marks
    a kill waits for. In a spawned worker ``load_state`` installs the fault once per
    process, before the task loads, and so does ``apply``. Outside a spawned worker
    ``load_state`` installs nothing and ``apply`` raises, so the fault never reaches
    the test's own process.
    """

    name = "prov-parallel-released"
    hold_on: tuple[str, ...] = ()
    fault: InWorkerFault | None = None
    fault_on: tuple[str, ...] = ()
    write_seconds: float = 0.0
    kill_once_computed: tuple[str, ...] = ()

    def _install(self) -> None:
        """Install the fault in this process, which must be a spawned worker."""
        if self.fault is None:
            return
        _install_fault(
            self.fault,
            frozenset(self.fault_on),
            write_seconds=self.write_seconds,
            once_computed=self.kill_once_computed,
        )

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        if multiprocessing.parent_process() is not None:
            self._install()
        return super().load_state(run_root, artifact_paths, dependency_lookups)

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.fault is not None:
            if multiprocessing.parent_process() is None:
                message = f"the fault {self.fault} runs only in a spawned worker"
                raise RuntimeError(message)
            self._install()
        sequence = str(df["sequence"].iloc[0]) if not df.empty else ""
        marks = Path(os.environ[HOLD_DIRECTORY_VARIABLE])
        (marks / f"applied-{sequence}").touch()
        if sequence in self.hold_on:
            process = str(os.getpid())
            atomic_write(marks / sequence, lambda temp: temp.write_text(process))
            _await_files([marks / "release"], f"the test never released {sequence}")
        return super().apply(df)


class HoldsBC(HoldsUntilReleased):
    """Holds ``seq_b`` and ``seq_c`` until the test releases them."""

    hold_on = ("seq_b", "seq_c")


def _in_a_spawned_worker() -> bool:
    """Whether this process is a worker that a pool spawned."""
    return multiprocessing.parent_process() is not None


class CountsItsBuilds(ParallelFeature):
    """Appends its process id to ``builds`` in the hold directory at each build.

    A build calls ``load_state`` once, so the file holds a line per build. Only a
    spawned worker writes one, so the run's own instance and its loads count none.
    """

    name = "prov-parallel-counts-builds"

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        if _in_a_spawned_worker():
            builds = Path(os.environ[HOLD_DIRECTORY_VARIABLE]) / "builds"
            with builds.open("a") as stream:
                _ = stream.write(f"{os.getpid()}\n")
        return super().load_state(run_root, artifact_paths, dependency_lookups)


class FailsItsFirstBuild(ParallelFeature):
    """Fails the first build in each spawned worker, as an unreadable state file does.

    ``load_state`` raises ``OSError`` on its first call in a spawned worker and
    touches ``build-failed-<pid>`` in the hold directory. In a spawned worker
    ``apply`` raises unless ``load_state`` returned on the same instance, so an
    instance kept from a failed build fails every entry it is handed.
    """

    name = "prov-parallel-fails-first-build"

    def __init__(
        self,
        inputs: Inputs | None = None,
        params: dict[str, object] | _P | None = None,
    ) -> None:
        super().__init__(inputs, params)
        self.loaded = False

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        if _in_a_spawned_worker():
            failed = (
                Path(os.environ[HOLD_DIRECTORY_VARIABLE])
                / f"build-failed-{os.getpid()}"
            )
            if not failed.exists():
                failed.touch()
                raise OSError(errno.EIO, "the first build in this worker fails")
        loaded = super().load_state(run_root, artifact_paths, dependency_lookups)
        self.loaded = True
        return loaded

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if _in_a_spawned_worker() and not self.loaded:
            raise RuntimeError("applied without its state")
        return super().apply(df)


class AlwaysFailsItsBuild(ParallelFeature):
    """Fails every build in a spawned worker, as a state file no worker can read does."""

    name = "prov-parallel-always-fails-build"

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        if _in_a_spawned_worker():
            raise OSError(errno.EIO, "no build in a worker succeeds")
        return super().load_state(run_root, artifact_paths, dependency_lookups)


class PairClusterFeature(PlainFeature):
    """Both perspectives of the pair ``(0, 1)`` on every frame, with a ``cluster``.

    Perspective 0 is focal on id 0 and perspective 1 on id 1, as the pair
    features write them. ``cluster`` is ``frame % 2`` on both rows of a frame.
    """

    name = "prov-pair-cluster"
    emits: EmitsLevel = "pair"

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        frames = np.unique(df["frame"].to_numpy())
        n_frames = len(frames)
        return pd.DataFrame(
            {
                "frame": np.repeat(frames, 2),
                "id1": np.tile([0, 1], n_frames),
                "id2": np.tile([1, 0], n_frames),
                "perspective": np.tile([0, 1], n_frames),
                "group": str(df["group"].iloc[0]),
                "sequence": str(df["sequence"].iloc[0]),
                "cluster": np.repeat(frames % 2, 2),
            }
        )


_GATE_SECONDS = 30.0
"""How long a gated stand-in waits to be let through before its test fails."""


@dataclass
class FitControl:
    """What a test sees of the :class:`FittingFeature` runs sharing it, and steers.

    Attributes:
        fits: How many times any of them fitted.
        fitting: Set once a fit has begun.
        finish_fit: A fit waits for this before it returns, when given.
        applying: Set once an apply has begun.
        finish_apply: An apply waits for this before it returns, when given.
        fit_error: Raised by every fit, when given.
        peer_saves_first: The first ``load_state`` writes the state, as a peer
            finishing its fit at that moment would, and still answers ``False``.
        loads: How many times any of them loaded state.
        lock: Guards the two counts across the threads of one test.
    """

    fits: int = 0
    fitting: threading.Event = field(default_factory=threading.Event)
    finish_fit: threading.Event | None = None
    applying: threading.Event = field(default_factory=threading.Event)
    finish_apply: threading.Event | None = None
    fit_error: BaseException | None = None
    peer_saves_first: bool = False
    loads: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)


def _wait(gate: threading.Event | None) -> None:
    if gate is not None and not gate.wait(_GATE_SECONDS):
        raise TimeoutError("the test never let the stand-in feature through")


class FittingFeature(PlainFeature):
    """A scope-free feature whose state is one ``state.json`` that its fit makes.

    Instances sharing one :class:`FitControl` share one identity and so one run
    root, which is how a test runs two executions of one fit at once.
    """

    name = "prov-fitting"
    accepts_overlap = False
    emits: EmitsLevel = "as-input"

    def __init__(self, control: FitControl) -> None:
        super().__init__()
        self.control = control

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        state = run_root / "state.json"
        with self.control.lock:
            self.control.loads += 1
            first = self.control.loads == 1
        if first and self.control.peer_saves_first:
            self.save_state(run_root)
            return False
        return state.exists()

    def fit(self, inputs: InputStream) -> None:
        with self.control.lock:
            self.control.fits += 1
        self.control.fitting.set()
        _wait(self.control.finish_fit)
        if self.control.fit_error is not None:
            raise self.control.fit_error

    def save_state(self, run_root: Path) -> None:
        atomic_write(run_root / "state.json", lambda temp: temp.write_text("{}"))

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        self.control.applying.set()
        _wait(self.control.finish_apply)
        return df


class ScopedFittingFeature(FittingFeature):
    """A :class:`FittingFeature` over its scope, recording its entries in its fit."""

    name = "prov-fitting-scoped"
    scope_dependent = True


class CenteringFeature(PlainFeature):
    """A scope-free feature that fits the mean of ``X`` and subtracts it from ``X``.

    Its state is one ``centering.json`` in the run root. Its apply raises while
    no state is loaded, so a worker process that fails to load the state fails
    the entry rather than writing a table. It is ``parallelizable`` and rebuilds
    from its class and parameters, as a process worker rebuilds a feature.
    """

    name = "prov-centering"
    parallelizable = True
    accepts_overlap = False
    emits: EmitsLevel = "as-input"
    state_file = "centering.json"

    def __init__(
        self,
        inputs: Inputs | None = None,
        params: dict[str, object] | _P | None = None,
    ) -> None:
        super().__init__(inputs, params)
        self.mean: float | None = None

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        state = run_root / self.state_file
        if not state.is_file():
            return False
        self.mean = float(json.loads(state.read_text(encoding="utf-8"))["mean"])
        return True

    def fit(self, inputs: InputStream) -> None:
        tables = [df["X"] for _key, df in inputs()]
        self.mean = float(pd.concat(tables).mean())

    def save_state(self, run_root: Path) -> None:
        document = json.dumps({"mean": self.mean})
        atomic_write(run_root / self.state_file, lambda temp: temp.write_text(document))

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.mean is None:
            raise RuntimeError("no fitted mean is loaded")
        return df.assign(X=df["X"] - self.mean)


class TracksFit(CenteringFeature):
    """A step that fits over its scope and reads the tracks themselves."""

    name = "test-tracks-fit"
    scope_dependent = True
    fits = True

    class Inputs(TrackInputs):
        pass


class LabelsClassifier:
    """A scope-free classifier stand-in over tracks that reads ground-truth labels.

    Each run records the labels file of every entry it is handed in
    :attr:`read`, and passes its tracks through. :func:`labels_classifier_registered`
    registers it by its slug, so a recipe can wire its ``labels`` field to a
    conversion step.
    """

    name = "prov-labels-classifier"
    version = "0.1"
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = ()
    read: ClassVar[dict[tuple[str, str], Path]] = {}
    """The labels file of each entry that the runs read."""

    class Inputs(Inputs[TrackInput]):
        pass

    class Params(Params):
        labels: GroundTruthLabelsSource = Field(default_factory=GroundTruthLabelsSource)

    def __init__(
        self,
        inputs: LabelsClassifier.Inputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs: LabelsClassifier.Inputs = inputs or self.Inputs(("tracks",))
        self.params: LabelsClassifier.Params = self.Params.from_overrides(params)

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        LabelsClassifier.read.update(path_lookup(dependency_lookups["labels"]))
        return True

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        pass

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df


class FittingRevisionReader:
    """A scope-free reader of scoring revisions whose fit records the revisions it read.

    It reads tracks or the output of another step, declares the ``behavior`` root and
    saves the number of each revision that its ``labels`` lookup holds in
    ``revisions.json``, so a refit that reads another revision than the stored run
    did writes another file.
    """

    name = "prov-fitting-revision-reader"
    version = "0.1"
    fits = True
    parallelizable = False
    scope_dependent = False
    accepts_overlap = False
    emits: EmitsLevel = "individual"
    consumed_roots: tuple[str, ...] = (BEHAVIOR_ROOT,)
    state_file = "revisions.json"

    class Inputs(Inputs[TrackInput | Result]):
        pass

    class Params(Params):
        labels: GroundTruthLabelsSource = Field(default_factory=GroundTruthLabelsSource)

    def __init__(
        self,
        inputs: FittingRevisionReader.Inputs | None = None,
        params: dict[str, object] | None = None,
    ) -> None:
        self.inputs: FittingRevisionReader.Inputs = inputs or self.Inputs(("tracks",))
        self.params: FittingRevisionReader.Params = self.Params.from_overrides(params)
        self.revisions: list[int] = []

    def load_state(
        self,
        run_root: Path,
        artifact_paths: dict[str, Path],
        dependency_lookups: dict[str, DependencyLookup],
    ) -> bool:
        lookup = dependency_lookups.get("labels", {})
        self.revisions = sorted(
            {
                label.revision
                for label in lookup.values()
                if isinstance(label, RevisionLabels)
            }
        )
        return (run_root / self.state_file).is_file()

    def fit(self, inputs: InputStream) -> None:
        pass

    def save_state(self, run_root: Path) -> None:
        document = json.dumps(self.revisions)
        atomic_write(run_root / self.state_file, lambda temp: temp.write_text(document))

    def apply(self, df: pd.DataFrame) -> pd.DataFrame:
        return df


class ScopedFittingRevisionReader(FittingRevisionReader):
    """The same reader, scope dependent, so its identity covers each entry's links."""

    name = "prov-scoped-revision-reader"
    scope_dependent = True


LABELS_CLASSIFIER_STEP: dict[str, JsonValue] = {
    "id": "classifier",
    "type": "feature",
    "feature": LabelsClassifier.name,
    "inputs": ["tracks"],
    "tracks": {"step": "tracks"},
    "params": {"labels": {"step": "labels"}},
}
"""A :class:`LabelsClassifier` step over the ``tracks`` and ``labels`` steps."""


@contextmanager
def labels_classifier_registered() -> Generator[type[LabelsClassifier]]:
    """Register :class:`LabelsClassifier` for the block, with nothing read yet.

    The declaration catalog is memoized, so it is cleared on the way in and out.
    """
    from mosaic.behavior.feature_library import FEATURES
    from mosaic.core.pipeline.graph.resolve import builtin_declaration_catalog

    FEATURES[LabelsClassifier.__name__] = LabelsClassifier
    builtin_declaration_catalog.cache_clear()
    LabelsClassifier.read.clear()
    try:
        yield LabelsClassifier
    finally:
        del FEATURES[LabelsClassifier.__name__]
        builtin_declaration_catalog.cache_clear()
        LabelsClassifier.read.clear()
