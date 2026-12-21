"""Shared pytest fixtures."""

from __future__ import annotations

import os as _os

# Pin OpenMP to one thread before any library that links it is imported.
#
# torch and xgboost each bundle their own OpenMP runtime, and a process holding
# both *segfaults* on macOS -- in either import order, inside whichever of them
# is asked to do real work first. Nothing imported torch until the T-Rex
# checkpoint tests arrived, so the suite never met this; with them, a full run
# dies at 92% with SIGSEGV in `load_state_dict` or in an xgboost booster call.
#
# The two OpenMP copies are the disease (`torch/lib/libomp.dylib` and
# `sklearn/.dylibs/libomp.dylib` both ship in the venv). Single-threading them
# is the mitigation that actually holds: `KMP_DUPLICATE_LIB_OK=TRUE`, the usual
# advice, does *not* stop the crash here, and it is documented as being able to
# produce silently wrong results -- not a trade worth making in this codebase.
# One thread costs the suite ~15s and changes no numerics.
#
# `setdefault`, so a caller who wants threads back can say so.
#
# This is a real hazard for users too: xgboost is a core dependency and torch an
# optional extra, so a session that trains an identity model and an XGBoost
# classifier hits the same crash outside the tests. That half is not fixable
# from here -- it needs a venv with one OpenMP runtime.
_os.environ.setdefault("OMP_NUM_THREADS", "1")

# Typer forces a color terminal when GITHUB_ACTIONS is set, read once at its import,
# so on CI every help and usage error the CLI tests read is full of ANSI escapes and
# box drawing that a local run never shows.
_os.environ.setdefault("_TYPER_FORCE_DISABLE_TERMINAL", "1")

# Many fixtures write CalMS21 `.npy` files, which load only when pickled files are
# trusted. `setdefault`, so a test that removes or zeroes the variable sees the refusal.
_os.environ.setdefault("MOSAIC_TRUST_PICKLED_FILES", "1")

import csv
import gc
import importlib.metadata
import importlib.util
import itertools
import os
import shutil
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from mosaic_media.io.writer import FFmpegVideoWriter

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.pretrained import PRETRAINED_DIR_VARIABLE
from mosaic.core.pipeline.toolenv import ToolNotFoundError, tool_invocation
from mosaic.core.stored_paths import PATH_MAP_VARIABLE

# The plain helpers live in `tests.helpers`; only the ones the fixtures below
# call are imported here. Test modules import from the facade, never from
# this file.
from tests.helpers import (
    CI_FERAL_MODULES,
    CI_LIGHTNING_ACTION_MODULES,
    CI_IDENTITY_MODULES,
    CI_MCP_MODULES,
    CI_REQUIRED_MODULES,
    CI_NWB_MODULES,
    CI_SLEAP_IO_MODULES,
    FFMPEG_TOOLCHAIN,
    SEPARATED_TOOLS,
    ExampleServer,
    LineChildren,
    LmtAnalysisInstaller,
    MediaClip,
    add_media_sequence,
    add_shard_option,
    add_track_sequences,
    import_runner_program,
    read_mounts_as_local,
    isolate_card_leases,
    keep_shard,
    lmt_analysis_installer,
    make_dataset,
    missing_ffmpeg_tools,
    require_ffmpeg as _require_ffmpeg,
    serve_example_server,
    write_media_index,
)

# The same argument, for binaries rather than modules. Probing shells out to the
# system toolchain, so every test that indexes real media hard-*fails* without it
# rather than skipping -- and the failure names a codec, not a missing tool.
# ``requires_ffmpeg`` turns that into a skip locally; under CI a missing binary
# is a broken environment, exactly as a missing extra is.
#
# **Both binaries, not just ffprobe.** The guard was named and scoped for
# ``ffprobe`` alone, but the transcode op and the raw-H.264 packet scan shell out
# to ``ffmpeg``, and it is the one that goes missing first: with a stripped PATH
# the media suites died on `FileNotFoundError: 'ffmpeg'` while the guard reported
# the toolchain present.
#
# The list and the probe live in `tests.helpers.environment`, because the plain
# helpers there need the same answer and a second copy is how the two drift.
CI_REQUIRED_BINARIES = FFMPEG_TOOLCHAIN


def _refuse_an_unresolvable_external_environment() -> None:
    """Refuse to start when an environment that this CI job builds does not resolve.

    It checks each environment of ``SEPARATED_TOOLS`` whose building job sets its
    variable: ``MOSAIC_CI_TRACKING`` for the Ultralytics and POLO environments,
    and ``MOSAIC_CI_VAME`` for VAME's. Without the check, the tests that need an
    environment skip, and the job passes without running them: the tracker-table
    drift check, the point-inference path against the POLO fork, and the VAME
    integration tests.

    Each environment is resolved through `tool_invocation`, the five-step ladder
    of a real run. This check and the lookup that it stands in for then agree on
    whether the environment is there. Locating VAME's environment imports the
    feature library, which happens only once ``MOSAIC_CI_VAME`` is set.
    """
    built = (
        environment
        for tool in SEPARATED_TOOLS
        for environment in tool.environments
        if environment.built_by is not None
        and os.environ.get(environment.built_by.variable)
    )
    for environment in built:
        env = environment.located_by()
        try:
            _ = tool_invocation(env, executable="python")
        except ToolNotFoundError as absent:
            raise pytest.UsageError(
                f"CI builds the {env.tool} environment for this job, but it does "
                f"not resolve: {absent} The checks that need it would skip "
                "silently instead of running against the release that will run "
                f"them. Check that the environment was built and that "
                f"{env.bin_var} or {env.conda_env_var} names it."
            ) from absent


def _refuse_two_opencv_builds() -> None:
    """Two *builds* of ``cv2`` in one environment is a broken install, everywhere.

    ``mosaic-behavior``, ``albumentations`` and ``albucore`` require
    ``opencv-python-headless``; ``feral`` and ``ultralytics`` require
    ``opencv-python``. Install both wheels and pip is happy: they are different
    distributions, so nothing conflicts -- but they ship the *same* import package,
    so one overwrites the other's files and both leave their bundled native
    libraries in one ``cv2/.dylibs``. That directory then holds two ffmpeg builds
    (``libavcodec.61.19.100`` beside ``.101``), and the suite dies with
    ``Trace/BPT trap: 5`` at a different place on every run.

    **Counting distribution names is not the test; counting builds is.** conda-forge
    ships one ``py-opencv`` that deliberately registers *both* ``opencv-python`` and
    ``opencv-python-headless`` metadata for its single build -- which is exactly what
    lets one install satisfy mosaic's requirement and albumentations' at once, with no
    vendored ffmpeg at all because it links the environment's shared one. Refusing on
    the name count would reject the environment that has this right and accept nothing
    in exchange. So conda's providers collapse to the one build they describe, and
    every wheel counts on its own. A wheel installed *over* a conda build still fails
    the check, which is correct: it overwrites those files.

    Unlike the checks below this fires outside CI too, because the failure mode is a
    crash rather than a skip, and because the other half of it is silent: whichever
    wheel wins may be the headless one, which has no ``imshow``, so a playback
    function that asks for a window refuses with ``WindowSupportError``. Mosaic
    itself requires the headless wheel, so a GUI wheel in the environment is one
    that something else asked for.

    Not covered, deliberately: ``av`` and ``opencv-python`` each vendor a *complete*
    ffmpeg, so two of those wheels collide the same way even when only one provides
    ``cv2``. That is the environment CI installs and has never crashed on, so it is a
    documented hazard rather than a refusal here -- see the conda-forge recipe in
    docs/installation.md, which is what removes it.
    """
    conda: list[str] = []
    wheels: list[str] = []
    for dist in importlib.metadata.distributions():
        name = (dist.metadata["Name"] or "").lower()
        if "opencv" not in name:
            continue
        installer = (dist.read_text("INSTALLER") or "").strip().lower()
        (conda if installer == "conda" else wheels).append(name)

    builds = sorted(wheels) + ([f"conda ({', '.join(sorted(conda))})"] if conda else [])
    if len(builds) > 1:
        raise pytest.UsageError(
            f"{len(builds)} builds of cv2 are installed ({', '.join(builds)}). "
            "They share one import package, so their bundled ffmpeg libraries land in "
            "one directory and the suite crashes nondeterministically. Keep exactly "
            "one -- `pip uninstall opencv-python opencv-python-headless` then either "
            "`pip install 'opencv-python-headless>=4.7'`, or "
            "`conda install -c conda-forge py-opencv`, which links the environment's "
            "shared ffmpeg and registers both names for one build."
        )


def pytest_addoption(parser: pytest.Parser) -> None:
    """Register ``--shard=K/N``, which runs one disjoint part of the selection."""
    add_shard_option(parser)


def pytest_configure() -> None:
    """Under CI, a missing optional dependency is an error rather than a skip.

    Local runs are unaffected: a developer without ``imgstore`` installed still
    gets skips, which is the point of ``importorskip``. Only CI, which installs
    them explicitly, treats their absence as a broken environment. A job that
    builds an external environment depends on that environment, and the call at
    the end refuses to start when it does not resolve.
    """
    _refuse_two_opencv_builds()
    if not os.environ.get("CI"):
        return
    required = CI_REQUIRED_MODULES
    if os.environ.get("MOSAIC_CI_IDENTITY"):
        required += CI_IDENTITY_MODULES
    if os.environ.get("MOSAIC_CI_FERAL"):
        required += CI_FERAL_MODULES
    if os.environ.get("MOSAIC_CI_LIGHTNING_ACTION"):
        required += CI_LIGHTNING_ACTION_MODULES
    if os.environ.get("MOSAIC_CI_MCP"):
        required += CI_MCP_MODULES
    if os.environ.get("MOSAIC_CI_SLEAP_IO"):
        required += CI_SLEAP_IO_MODULES
    if os.environ.get("MOSAIC_CI_NWB"):
        required += CI_NWB_MODULES
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        raise pytest.UsageError(
            f"CI installs {', '.join(missing)}, but they are not "
            "importable. The suite would skip silently instead of failing. Check "
            "that the test step does not re-sync the environment away "
            "(uv run --no-sync)."
        )
    _refuse_an_unresolvable_external_environment()
    absent = [name for name in CI_REQUIRED_BINARIES if shutil.which(name) is None]
    if absent:
        raise pytest.UsageError(
            f"CI installs {', '.join(absent)} through ffmpeg, but it is not on "
            "PATH. Every media test would skip instead of running."
        )


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Keep one shard's tests, and skip ``media`` tests when ffmpeg is absent.

    ``--shard=K/N`` keeps the tests whose node id hashes to shard K and reports
    the others deselected. The hash depends on the id alone, so the shards stay
    disjoint under any ``-m`` or ``-k`` and across xdist workers.

    The fixture below covers a test that reaches the toolchain *through* a
    fixture. This covers the rest: a module that shells out directly marks itself
    ``pytestmark = pytest.mark.media`` and gets the same outcome. Two routes to
    one answer, rather than one missing binary producing a skip in some files and
    a bare ``FileNotFoundError`` in others.

    Under CI ``pytest_configure`` has already refused to start, so the skip is a
    local-only path.
    """
    keep_shard(config, items)
    missing = missing_ffmpeg_tools()
    if not missing:
        return
    skip = pytest.mark.skip(reason=f"not on PATH: {', '.join(missing)}")
    for item in items:
        # The marker itself, not ``item.keywords``: keywords also hold every node
        # name above the item, so a directory named ``media`` would match.
        if item.get_closest_marker("media") is not None:
            item.add_marker(skip)


_FREEZE_INTERVAL = 100
"""How many tests run between two freezes of the objects that outlive them."""

_tests_since_freeze = 0


def _freeze_survivors() -> None:
    """Collect the garbage, then exempt every live object from later collections.

    ``run_feature`` calls ``gc.collect()`` after every entry, and a full collection
    walks every tracked object in the process. In a worker that holds the collected
    test items, the imported libraries and the caches of the tests before, one
    collection takes about 60 ms, and a pipeline test of a few hundred tiny entries
    spent most of its time there. Frozen objects are skipped, so a collection walks
    only what the current test made. Collecting first keeps garbage from being
    frozen with them.
    """
    gc.collect()
    gc.freeze()


def pytest_collection_finish() -> None:
    """Freeze the objects that collection left, the bulk of a worker's heap."""
    _freeze_survivors()


def pytest_runtest_teardown() -> None:
    """Freeze again every :data:`_FREEZE_INTERVAL` tests, for what tests imported."""
    global _tests_since_freeze
    _tests_since_freeze += 1
    if _tests_since_freeze >= _FREEZE_INTERVAL:
        _tests_since_freeze = 0
        _freeze_survivors()


@pytest.fixture
def install_lmt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> LmtAnalysisInstaller:
    """Write a stand-in lmt-analysis checkout and point the location ladder at it."""
    return lmt_analysis_installer(monkeypatch, tmp_path)


@pytest.fixture
def requires_ffmpeg() -> None:
    """Skip a test that needs the ffmpeg toolchain when it is not on ``PATH``.

    Requested by fixtures rather than by tests, so a test inherits the guard from
    the media it asks for. Under CI ``pytest_configure`` has already refused to
    start, so this never fires there.

    Both binaries: probing shells to ``ffprobe``, while the transcode op and the
    raw-H.264 packet scan shell to ``ffmpeg``. A PATH carrying one and not the
    other used to produce a bare ``FileNotFoundError`` naming whichever came
    first, from inside a test that never mentions either.

    The fixture form for a test that reaches media through a fixture;
    ``tests.helpers.require_ffmpeg`` is the same guard for a helper a test calls
    directly. One answer, two shapes.
    """
    _require_ffmpeg()


_CARD_LEASE_DIRECTORIES = itertools.count()
"""Numbers each test's lease directory within this process's base temporary directory."""


@pytest.fixture(autouse=True)
def no_pending_index_records() -> Iterator[None]:
    """End each test with no uncommitted index record held by the process.

    A process in attempt mode keeps the records it wrote for its own reads, which
    outlive the attempt. A later test in the same worker must not read them.
    """
    yield
    from mosaic.core.pipeline.index_commit import forget_pending

    forget_pending()


@pytest.fixture(autouse=True)
def no_mount_table_unless_a_test_reads_one(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read no mount table, so no test depends on the filesystem of its temporary directory.

    A shared mount changes how an index is written, and the type of the disk that
    holds pytest's temporary directory differs by host. A test that needs a mount
    patches ``mount_of`` of ``index_commit`` or the table that ``index_lock`` reads,
    and its patch replaces this one. A child process that a test starts does not see
    the patch.
    """
    read_mounts_as_local(monkeypatch)


@pytest.fixture
def on_a_local_disk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read every mount as unknown, which no mount rule warns for."""
    read_mounts_as_local(monkeypatch)


@pytest.fixture
def fast_claim_timer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Read the interval at which a holder's timer refreshes its claim as 50 ms."""
    entry_claim = importlib.import_module("mosaic.core.pipeline.entry_claim")
    monkeypatch.setattr(entry_claim, "INFLIGHT_REFRESH_SECONDS", 0.05)


@pytest.fixture(autouse=True)
def an_empty_verified_view() -> Iterator[None]:
    """Start each test with a process that has verified no index.

    The fixture patches through a monkeypatch of its own, for the reason
    ``isolated_card_leases`` gives.
    """
    view_module = importlib.import_module("mosaic.core.pipeline.verified_view")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(view_module, "_PROCESS", view_module.VerifiedView())
        yield


@pytest.fixture(autouse=True)
def isolated_card_leases(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Keep every test off the real GPU cards of the machine that runs the suite.

    The lease directory is the test's own, under the session's base temporary
    directory, and is created only when a lease needs it. A test that wants cards
    installs a fake ``nvidia-smi`` (``install_fake_nvidia_smi``).

    The fixture patches through a monkeypatch of its own. Requesting the
    ``monkeypatch`` fixture here would set it up before every fixture a test
    names, and so undo it after them: a test's ``monkeypatch.setitem`` on a
    registry that a fixture restores would then outlive the restore.
    """
    number = next(_CARD_LEASE_DIRECTORIES)
    directory = tmp_path_factory.getbasetemp() / "gpu-leases" / str(number)
    with pytest.MonkeyPatch.context() as patch:
        isolate_card_leases(patch, directory)
        yield


@pytest.fixture(autouse=True)
def no_machine_environment_variables() -> Iterator[None]:
    """Run each test without the shell's ``MOSAIC_PATH_MAP`` or pretrained folder.

    Deletes ``MOSAIC_PATH_MAP`` and ``MOSAIC_PRETRAINED_DIR``, so a developer's
    exports reach no test. A test that wants a map sets it through its own
    ``monkeypatch``, and one that wants the folder calls ``pretrained_folder``,
    which also points the torch home under the test's own directory.
    ``TORCH_HOME`` is left alone, because the identity tests read the cache of
    torch.hub's downloaded models.

    The fixture patches through a monkeypatch of its own, for the reason
    ``isolated_card_leases`` gives.
    """
    with pytest.MonkeyPatch.context() as patch:
        for variable in (PATH_MAP_VARIABLE, PRETRAINED_DIR_VARIABLE):
            patch.delenv(variable, raising=False)
        yield


@pytest.fixture
def fresh_catalogs() -> Iterator[None]:
    """Build both memoized step catalogs again on entry and on exit.

    ``declaration_catalog`` keeps what each feature's prerequisites answered when
    a process first built it. A test that installs a package stub or changes a
    registry would otherwise read a catalog another test built in the same
    worker, and leave its own behind for the next.
    """
    from mosaic.core.pipeline.graph.resolve import (
        builtin_declaration_catalog,
        builtin_editor_catalog,
    )

    builtin_declaration_catalog.cache_clear()
    builtin_editor_catalog.cache_clear()
    try:
        yield
    finally:
        builtin_declaration_catalog.cache_clear()
        builtin_editor_catalog.cache_clear()


@pytest.fixture
def example_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[ExampleServer]:
    """A local stand-in for Hugging Face, with ``HF_ENDPOINT`` pointed at it."""
    with serve_example_server() as server:
        monkeypatch.setenv("HF_ENDPOINT", server.url)
        yield server


@pytest.fixture
def line_children(tmp_path: Path) -> Iterator[LineChildren]:
    """Line children that are closed when the test ends, whatever its outcome.

    Each child's standard error is appended to a separate file in *tmp_path*.
    """
    spawned = LineChildren(tmp_path)
    yield spawned
    spawned.close_all()


@pytest.fixture
def read_index_header() -> Callable[[Path], list[str]]:
    """Factory reading an index CSV's header line, before any schema widening.

    The only place a file's real column set survives: every reader in the
    toolkit widens to ``MEDIA_INDEX_COLUMNS``, so an absent column and an empty
    one are indistinguishable afterwards. Returns a callable
    ``(index_path) -> [column]``.
    """

    def _read(index_path: Path) -> list[str]:
        no_header: list[str] = []
        with index_path.open(newline="") as handle:
            return next(csv.reader(handle), no_header)

    return _read


@pytest.fixture
def write_cfr_mp4(requires_ffmpeg: None) -> Callable[..., None]:
    """Factory writing a small constant-frame-rate mp4 (parent dirs created).

    The shape every media test needs: a real file ffprobe can measure, and
    cheap enough to write per test at roughly 14 ms a clip. Returns a callable
    ``(path, frames=, size=)``.

    Written through the toolkit's own writer, so the fixture encodes AV1. The
    codec is load-bearing rather than incidental: the read-target gate refuses
    an ``"analysis"`` read whose verdict carries
    ``unverified_frame_correspondence``, which every codec outside the measured
    frame-exact set does, and AV1 is in that set. The writer is also the one
    mosaic already ships and the codec its analysis transcode targets, so a
    fixture and a real derivative are the same kind of file.

    An OpenCV ``VideoWriter`` is not used, but not because it could not be: its
    ``mp4v`` fourcc encodes MPEG-4, which is not frame exact, though its ``VP80``
    and ``VP90`` fourccs are. Those write WebM rather than the mp4 this
    fixture's name and its callers' ``.mp4`` paths promise.
    """

    def _write(path: Path, frames: int = 6, size: tuple[int, int] = (64, 48)) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with FFmpegVideoWriter(path, width=size[0], height=size[1], fps=30.0) as writer:
            for _ in range(frames):
                writer.write(np.zeros((size[1], size[0], 3), np.uint8))

    return _write


@pytest.fixture
def make_media_dataset(requires_ffmpeg: None) -> Callable[[Path], Dataset]:
    """Factory building a saved Dataset with ``media_raw``, ``media`` and
    ``tracks`` roots.

    Guarded on the ffmpeg toolchain because a media-shaped dataset exists to be
    indexed, and indexing shells out. The guard used to sit only on
    ``scenario_dataset_with_media``, so the 14 files reaching media through this
    factory met a bare ``FileNotFoundError`` where the other files skipped.

    The ``tracks`` root is present because ``index_media`` reads its index to
    derive each media file's ``(group, sequence)``, so a transcode test that
    indexes real media needs it. Returns a callable ``(base_dir) -> Dataset``.
    """

    def _make(base: Path) -> Dataset:
        return make_dataset(base, roots=("media_raw", "media", "tracks"))

    return _make


@pytest.fixture
def scenario_dataset(tmp_path: Path) -> Dataset:
    """A real dataset with two synthetic track sequences.

    The backdrop the hashing workflows reference. A real ``Dataset`` rather than
    a stand-in, so scenario assertions exercise the same root resolution and
    index handling the control plane and notebooks do.
    """
    dataset = make_dataset(tmp_path / "dataset", name="scenario")
    add_track_sequences(dataset, "seq_a", "seq_b")
    return dataset


@pytest.fixture
def make_imgstore(tmp_path: Path) -> Callable[..., tuple[Path, list[np.ndarray]]]:
    """Factory writing a synthetic imgstore for tests (no Motif required).

    Each frame is tagged uniquely in its first pixel (``frame[0, 0, 0] == i``)
    so read-back order/identity can be asserted. Defaults to the ``npy``
    (DirectoryImgStore) format, which is lossless and needs no codec/ffmpeg.
    ``extra_metadata`` writes document-root keys into ``metadata.yaml`` (e.g.
    Motif ``camera_serial`` / ``synchronizationuuid`` / ``synchronization``) so a
    multi-camera recording can be simulated.

    ``fill`` tags the *whole* frame with ``i`` rather than only its first pixel.
    A one-pixel tag cannot survive an encode to 4:2:0, whose chroma planes are
    subsampled 2x2, so a test that reads frames back through a lossy codec (the
    store export) needs frames that are uniform enough to stay distinguishable.
    The ``frame[0, 0, 0] == i`` invariant holds either way.

    Returns a callable ``(name=, nframes=, fmt=, shape=, dtype=, chunksize=,
    parent=, fill=, extra_metadata=) -> (store_dir, frames)``.

    The guard stays *inside* the fixture and carries an explicit reason. It
    cannot move to module scope -- ``conftest.py`` is imported by every run, so a
    top-level import would make ``imgstore`` mandatory for the whole suite -- and
    it should not move to the files that request this fixture: only 4 of
    ``test_media_reprobe.py``'s 44 tests and 4 of
    ``test_media_identity_matching.py``'s 9 touch a store, so a module-level
    guard there would skip 45 tests to protect 8. What was actually wrong is that
    the skip named nothing; ``-ra`` in ``addopts`` now prints this reason in
    every run's summary.
    """
    imgstore = pytest.importorskip(
        "imgstore",
        reason="imgstore is not installed (pip install --group test)",
    )

    def _make(
        name: str = "store",
        nframes: int = 12,
        fmt: str = "npy",
        shape: tuple[int, ...] = (48, 64, 3),
        dtype: type = np.uint8,
        chunksize: int = 5,
        parent: Path | None = None,
        fps: float = 30.0,
        fill: bool = False,
        extra_metadata: Mapping[str, object] | None = None,
    ) -> tuple[Path, list[np.ndarray]]:
        base = parent if parent is not None else tmp_path
        base.mkdir(parents=True, exist_ok=True)
        dest = base / name
        # imgstore merges a passed metadata dict at the document root (its own
        # block lives under __store), so extra_metadata lands where is_imgstore /
        # imgstore_store_identity read Motif keys. Pass it only when set: a None
        # metadata would blow up the store's __store merge.
        extra = {"metadata": dict(extra_metadata)} if extra_metadata else {}
        store = imgstore.new_for_format(
            fmt,
            path=str(dest),
            mode="w",
            imgshape=shape,
            imgdtype=dtype,
            chunksize=chunksize,
            **extra,
        )
        frames: list[np.ndarray] = []
        for i in range(nframes):
            if fill:
                # Spread across the middle of the range rather than using i
                # directly. Consecutive small integers are indistinguishable
                # after a lossy encode -- everything below the limited-range
                # floor comes back as 0 -- and the point of a filled frame is to
                # stay identifiable through one.
                value = 16 + (i * 200) // max(1, nframes - 1)
                img = np.full(shape, value, dtype=dtype)
            else:
                img = np.zeros(shape, dtype=dtype)
            img.reshape(-1)[0] = i % 256  # unique per-frame tag at [0, 0(, 0)]
            frames.append(img)
            store.add_image(img, frame_number=i, frame_time=float(i) / fps)
        store.close()
        return dest, frames

    return _make


@pytest.fixture
def scenario_dataset_with_media(
    scenario_dataset: Dataset, requires_ffmpeg: None
) -> Dataset:
    """``scenario_dataset``, plus two videos on ``seq_a``.

    **Composed rather than widened.** Three modules use the track-only
    ``scenario_dataset``, and giving it media would give all of them an ffprobe
    dependency for scenarios that never open a video. A scenario that needs media
    asks for it, and inherits the skip guard by asking.

    ``seq_b`` deliberately stays media-less, and the track-only fixture stays
    track-only: two H3 scenarios *are* the transition from no media to media, and
    seeding it would make one vacuous and fail the other outright.
    """
    add_media_sequence(scenario_dataset, "seq_a")
    return scenario_dataset


@pytest.fixture
def dataset_without_index(tmp_path: Path) -> Dataset:
    """An initialized dataset whose originals index does not exist.

    What proves an entries-only scope needs no index: resolving one here must
    not raise.
    """
    return make_dataset(tmp_path, name="no-index")


@pytest.fixture
def three_entry_dataset(tmp_path: Path) -> Dataset:
    """Media rows for (A, one), (A, two) and (B, one), each one video.

    Group B repeats the sequence name 'one' on purpose. That is what makes a
    sequences-only selector resolve to two entries, and what a cross product
    cannot express.
    """
    dataset = make_dataset(tmp_path, name="three-entry")
    write_media_index(
        dataset,
        [
            MediaClip(
                filename="a1.mp4", group="A", sequence="one", video_uuid="uid-a1"
            ),
            MediaClip(
                filename="a2.mp4", group="A", sequence="two", video_uuid="uid-a2"
            ),
            MediaClip(
                filename="b1.mp4", group="B", sequence="one", video_uuid="uid-b1"
            ),
        ],
    )
    return dataset


@pytest.fixture
def two_camera_dataset(tmp_path: Path) -> Dataset:
    """One entry, (A, one), with two media rows differing only by camera."""
    dataset = make_dataset(tmp_path, name="two-camera")
    write_media_index(
        dataset,
        [
            MediaClip(
                filename="cam0.mp4",
                group="A",
                sequence="one",
                camera="cam0",
                video_uuid="uid-cam0",
            ),
            MediaClip(
                filename="cam1.mp4",
                group="A",
                sequence="one",
                camera="cam1",
                video_uuid="uid-cam1",
            ),
        ],
    )
    return dataset


@pytest.fixture(scope="module")
def runner_module() -> Iterator[ModuleType]:
    """The Ultralytics runner program, imported into this process, and then unimported.

    Every Ultralytics import in it is deferred into a function body, so the module
    imports in an environment that has none. A test then runs the program's code
    in mosaic's environment.
    """
    from mosaic.tracking.external import runner as runner_package

    with import_runner_program(
        Path(runner_package.__file__).parent / "ultralytics_runner.py",
        ("ultralytics_protocol",),
    ) as program:
        yield program


@pytest.fixture
def lapsed_request_holds(monkeypatch: pytest.MonkeyPatch) -> None:
    """A request that has ended holds the runs it recorded for no time at all.

    A cleanup keeps those runs for at least an hour
    (``REQUEST_HOLD_FLOOR_HOURS``), so a test that removes a run an earlier request
    recorded lapses the hold, with a policy whose ``min_age_hours`` is 0.
    """
    module = importlib.import_module("mosaic.core.pipeline.graph.cleanup")
    monkeypatch.setattr(module, "REQUEST_HOLD_FLOOR_HOURS", 0)
