"""The pytest configuration itself, asserted rather than assumed.

Settings in ``[tool.pytest.ini_options]``, and the CI workflows' selection by its
markers, are load-bearing in ways that fail silently when they drift, so each
gets a test naming what it protects.
"""

from __future__ import annotations

import ast
import re
import shlex
import tomllib
from dataclasses import dataclass

import pytest
import yaml
from pydantic import BaseModel, Field, TypeAdapter

from tests.helpers import (
    REPO_ROOT,
    SEPARATED_TOOLS,
    TESTS_ROOT,
    CiJob,
    source_tree,
)

PYPROJECT = REPO_ROOT / "pyproject.toml"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
_WORKFLOWS_RUNNING_PYTEST = ("ci.yml", "slow.yml")
_RELEASES = "releases.yml"
"""The weekly watch of new releases. It runs some tests again, against newer releases
than the locks name, so it is outside the partition that the two workflows above keep.
"""

_UNCLAIMED_MARKERS = frozenset({"slow", "media"})
"""The markers that no CI job selects by name.

``slow`` divides each job's selection by cost. It also selects ``slow.yml``,
the only workflow that builds VAME's environment. A test needing VAME's
environment is therefore marked ``slow``. ``media`` marks a test needing the
ffmpeg toolchain, which every job installs. Every other marker is a job marker:
it names the job whose environment its tests need.
"""


def _ini_options() -> dict[str, object]:
    with PYPROJECT.open("rb") as handle:
        config = tomllib.load(handle)
    tool = config["tool"]
    assert isinstance(tool, dict)
    options = tool["pytest"]["ini_options"]
    assert isinstance(options, dict)
    return options


def _declared_markers() -> list[str]:
    """The ``markers`` entries, as strings.

    ``tomllib`` types every value as ``object``, so the narrowing happens once
    here rather than at each use.
    """
    markers = _ini_options()["markers"]
    assert isinstance(markers, list)
    return [str(entry) for entry in markers]


class _Step(BaseModel):
    uses: str = ""
    with_: dict[str, object] = Field(default={}, alias="with")
    run: str = ""
    env: dict[str, object] = {}
    working_directory: str = Field(default="", alias="working-directory")

    @property
    def arguments(self) -> list[str]:
        """The words of :attr:`run`, without its comments."""
        return shlex.split(self.run, comments=True)


class _Matrix(BaseModel):
    shard: list[int] = []


class _Strategy(BaseModel):
    fail_fast: bool = Field(default=True, alias="fail-fast")
    matrix: _Matrix = _Matrix()


class _Job(BaseModel):
    name: str = ""
    strategy: _Strategy = _Strategy()
    steps: list[_Step] = []


class _Workflow(BaseModel):
    jobs: dict[str, _Job]


@dataclass(frozen=True, slots=True)
class _PytestJob:
    """A job that runs pytest.

    Attributes:
        job: The job.
        step: The step that runs pytest.
        expression: The ``-m`` expression that the step passes. Empty when it
            passes none.
    """

    job: _Job
    step: _Step
    expression: str


def _pytest_jobs(workflow: str) -> dict[str, _PytestJob]:
    """Each job of *workflow* that runs pytest, by name."""
    text = (WORKFLOWS / workflow).read_text()
    document = _Workflow.model_validate(yaml.safe_load(text))
    found: dict[str, _PytestJob] = {}
    for name, job in document.jobs.items():
        for step in job.steps:
            arguments = step.arguments
            if "pytest" not in arguments:
                continue
            selects = "-m" in arguments
            expression = arguments[arguments.index("-m") + 1] if selects else ""
            found[name] = _PytestJob(job, step, expression)
    return found


def _marker_expressions(workflow: str) -> dict[str, str]:
    """Each job of *workflow* that runs pytest, and the ``-m`` expression it passes.

    A job passing no ``-m`` maps to the empty string.
    """
    return {name: job.expression for name, job in _pytest_jobs(workflow).items()}


def _terms(expression: str) -> set[str]:
    """The terms of an ``-m`` expression joined by ``and``."""
    return {term.strip() for term in expression.split(" and ")}


def _job_markers() -> set[str]:
    declared = {entry.split(":", 1)[0] for entry in _declared_markers()}
    return declared - _UNCLAIMED_MARKERS


def test_the_default_invocation_deselects_slow() -> None:
    """A bare ``pytest`` must stay the fast run, and it is one option away.

    pytest takes the *last* ``-m`` it is given rather than intersecting them, so
    the day someone runs ``pytest -m "not media"`` the ``slow`` deselection is
    gone and the keypoint-MoSeq integration suite silently joins the run. That is
    a four-minute suite becoming a much longer one with nothing on screen to say
    why, which is exactly the kind of drift a comment does not survive.
    """
    addopts = _ini_options()["addopts"]
    assert isinstance(addopts, list), (
        "addopts must be a list; the string form hides the quoting around "
        "`not slow` and reads as one argument containing a space"
    )
    assert ["-m", "not slow"] == addopts[:2], (
        f"addopts no longer begins with the slow deselection: {addopts}. "
        "A bare `pytest` is documented in CONTRIBUTING.md as running everything except "
        "the slow tests."
    )


def test_every_marker_used_in_the_suite_is_declared() -> None:
    """``--strict-markers`` only helps if the declarations stay complete.

    It turns an undeclared marker into an error, which is the point -- a typo
    like ``@pytest.mark.slwo`` would otherwise attach a marker nobody selects on
    and leave the test running in every invocation it was meant to be excluded
    from. This asserts the other half: that the declared set is the one the
    suite's own markers need, so adding a marker without declaring it fails here
    with a readable message rather than at collection with a bare ``UsageError``.
    """
    declared = {entry.split(":", 1)[0] for entry in _declared_markers()}
    assert {
        "slow",
        "media",
        "tracker",
        "identity",
        "feral",
        "lightning_action",
        "hidra",
    } <= declared


@pytest.mark.parametrize(
    "marker",
    ["slow", "media", "tracker", "identity", "feral", "lightning_action", "hidra"],
)
def test_each_declared_marker_carries_a_description(marker: str) -> None:
    """A bare name in ``markers`` tells ``pytest --markers`` nothing."""
    entry = next(m for m in _declared_markers() if m.split(":", 1)[0] == marker)
    _, _, description = entry.partition(":")
    assert description.strip(), f"marker {marker!r} is declared with no description"


def test_the_import_mode_is_pinned_to_prepend() -> None:
    """``from tests.helpers import`` must resolve to this checkout's ``tests``.

    Under ``prepend`` the repository root leads ``sys.path``. An installed
    distribution may ship a top-level ``tests`` package of its own, as an
    Ultralytics wheel does, and under ``importlib`` that package can answer the
    import instead.
    """
    addopts = _ini_options()["addopts"]
    assert isinstance(addopts, list)
    assert "--import-mode=prepend" in addopts


def test_each_job_marker_is_selected_by_exactly_one_ci_job() -> None:
    """A job marker that no job selects runs nowhere its environment exists.

    One that two jobs select reports each failure twice, which is how the
    Ultralytics runner's tests came to fail in both ``test`` and ``tracking``.
    """
    expressions = _marker_expressions("ci.yml")
    for marker in sorted(_job_markers()):
        selecting = sorted(job for job, expr in expressions.items() if expr == marker)
        assert len(selecting) == 1, f"ci.yml jobs selecting {marker!r}: {selecting}"


def test_the_test_job_runs_what_no_job_marker_claims() -> None:
    """``test`` deselects ``slow`` and every job marker, so each test runs once."""
    expected = {f"not {marker}" for marker in {"slow", *_job_markers()}}

    assert _terms(_marker_expressions("ci.yml")["test"]) == expected


_SHARD_ARGUMENT = re.compile(r"--shard=\$\{\{\s*matrix\.shard\s*\}\}/(\d+)")


def test_the_test_job_runs_each_shard_once_of_the_count_it_passes() -> None:
    """The matrix lists shards 1..N once each, and the command splits into those N.

    A matrix entry that the command's denominator does not cover would leave part
    of the suite running nowhere, and one beyond it would pass pytest an invalid
    shard.
    """
    job = _pytest_jobs("ci.yml")["test"]
    denominators = _SHARD_ARGUMENT.findall(job.step.run)

    assert len(denominators) == 1, f"the test job's pytest command: {job.step.run!r}"
    count = int(denominators[0])
    assert job.job.strategy.matrix.shard == list(range(1, count + 1))
    assert job.job.strategy.fail_fast is False
    assert f"/{count})" in job.job.name, job.job.name


def test_the_slow_workflow_runs_the_slow_tests_no_job_marker_claims() -> None:
    """Every slow test runs in CI: in its marker's job, or else in ``slow.yml``."""
    expected = {"slow", *(f"not {marker}" for marker in _job_markers())}

    assert _terms(_marker_expressions("slow.yml")["slow"]) == expected


def _building_jobs() -> list[CiJob]:
    """The CI jobs that build an environment of a separated tool."""
    built = {
        environment.built_by
        for tool in SEPARATED_TOOLS
        for environment in tool.environments
        if environment.built_by is not None
    }
    return sorted(built, key=lambda job: job.variable)


def _job_id(job: CiJob) -> str:
    return job.variable


@pytest.mark.parametrize("ci_job", _building_jobs(), ids=_job_id)
def test_the_job_selected_by_a_building_marker_builds_and_requires_the_environment(
    ci_job: CiJob,
) -> None:
    """Checks the job that ``SEPARATED_TOOLS`` names against the workflows.

    The job whose ``-m`` expression selects the marker builds each environment
    that the registry records it building, and its pytest step sets the
    variable. ``tests/conftest.py`` reads that variable and refuses to start
    when an environment does not resolve. Without the variable, or without the
    build, the tests that need the environment skip and the job passes.
    """
    selecting = {
        f"{workflow}:{name}": job
        for workflow in _WORKFLOWS_RUNNING_PYTEST
        for name, job in _pytest_jobs(workflow).items()
        if ci_job.marker in _terms(job.expression)
    }
    assert len(selecting) == 1, (
        f"jobs selecting {ci_job.marker!r}: {sorted(selecting)}. The registry "
        f"records one job that builds environments under {ci_job.variable}."
    )
    [(name, selected)] = selecting.items()

    assert ci_job.variable in selected.step.env, (
        f"{name} does not set {ci_job.variable} in its pytest step. The tests "
        "that need the environment then skip, and the job passes."
    )
    builds = [
        step.working_directory
        for step in selected.job.steps
        if step.arguments[:2] == ["uv", "sync"]
    ]
    unbuilt = sorted(
        environment.directory
        for tool in SEPARATED_TOOLS
        for environment in tool.environments
        if environment.built_by == ci_job
        and not any(
            build.endswith(f"src/mosaic/{environment.directory}") for build in builds
        )
    )
    assert not unbuilt, (
        f"{name} does not build {unbuilt}. It runs `uv sync` in {builds}."
    )


def test_an_empty_parameter_set_fails_collection() -> None:
    """A parametrize over nothing would otherwise report one skip and check nothing.

    ``test_tools_import`` parametrizes over the scripts under ``tools/``, and
    pointed at a directory that is not there it would find none.
    """
    assert _ini_options()["empty_parameter_set_mark"] == "fail_at_collect"


_HASH_FILES_PATTERNS = re.compile(r"hashFiles\((?P<patterns>[^)]*)\)")


def test_the_identity_job_collects_the_torch_free_import_test() -> None:
    """The torch-free import test runs where the block it installs changes anything.

    The ``identity`` job installs torch, so only there does the import block change
    what the child interpreter sees. A ``pytestmark`` assigned inside the child's
    program string is an ordinary variable, so the module carries the marker at
    module level and the child program never imports pytest.
    """
    module = source_tree(REPO_ROOT / "tests/meta/test_behavior_import_is_torch_free.py")
    assignments = {
        target.id: node.value
        for node in module.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    assert ast.unparse(assignments["pytestmark"]) == "pytest.mark.identity"
    program = assignments["_BLOCK_TORCH_AND_IMPORT"]
    assert isinstance(program, ast.Constant)
    assert isinstance(program.value, str)
    assert "pytest" not in program.value


def test_the_identity_weight_cache_key_hashes_files_of_this_repository() -> None:
    """The cache key moves when a file that names a downloaded backbone does.

    ``hashFiles`` resolves patterns against the workspace, and the ``identity`` job
    checks this repository out under ``mosaic/``. A pattern without that prefix, or
    one that names a path since moved, matches nothing, and ``hashFiles`` then
    returns an empty string: the key becomes a constant and the first saved entry
    is restored for ever.
    """
    steps = (
        _Workflow.model_validate(yaml.safe_load((WORKFLOWS / "ci.yml").read_text()))
        .jobs["identity"]
        .steps
    )
    [checkout] = [
        step
        for step in steps
        if step.uses.startswith("actions/checkout") and "repository" not in step.with_
    ]
    checkout_directory = str(checkout.with_["path"])
    [cache] = [step for step in steps if step.uses.startswith("actions/cache")]
    key = str(cache.with_["key"])
    found = _HASH_FILES_PATTERNS.search(key)
    assert found is not None, key
    patterns = [
        word.strip().strip("'\"")
        for word in found["patterns"].split(",")
        if word.strip()
    ]
    prefix = f"{checkout_directory}/"
    assert patterns
    assert all(pattern.startswith(prefix) for pattern in patterns), patterns

    matched = {
        path.relative_to(REPO_ROOT).as_posix()
        for pattern in patterns
        for path in REPO_ROOT.glob(pattern.removeprefix(prefix))
    }
    assert "src/mosaic/behavior/model_library/timm_backbone.py" in matched
    assert "tests/behavior/model_library/test_identity_classifier.py" in matched
    assert cache.with_["restore-keys"] == "pretrained-weights-"


_ENVIRONMENT_VARIABLES = {
    "tracker": "MOSAIC_CI_TRACKING",
    "feral": "MOSAIC_CI_FERAL",
    "lightning_action": "MOSAIC_CI_LIGHTNING_ACTION",
}


def _releases() -> _Workflow:
    text = (WORKFLOWS / _RELEASES).read_text()
    return _Workflow.model_validate(yaml.safe_load(text))


def test_the_release_workflow_runs_weekly_or_on_demand_and_reads_only() -> None:
    document = TypeAdapter(dict[object, object]).validate_python(
        yaml.safe_load((WORKFLOWS / _RELEASES).read_text())
    )
    # YAML 1.1 reads the key `on` as the boolean true.
    triggers = TypeAdapter(dict[str, object]).validate_python(document[True])

    assert set(triggers) == {"schedule", "workflow_dispatch"}
    assert document["permissions"] == {"contents": "read"}
    jobs = TypeAdapter(dict[str, dict[str, object]]).validate_python(document["jobs"])
    assert [name for name, job in jobs.items() if "permissions" in job] == []


def test_the_release_workflow_upgrades_single_packages_and_publishes_nothing() -> None:
    """It moves a lock only in the runner's checkout, and never all of one.

    A full upgrade would also move torch, and a failure would then not say which
    release caused it.
    """
    commands = [
        step.arguments
        for job in _releases().jobs.values()
        for step in job.steps
        if step.run
    ]
    locks = [words for words in commands if "lock" in words]

    assert locks
    for words in locks:
        assert "--upgrade-package" in words, words
        assert "--upgrade" not in words and "-U" not in words, words
    assert [words for words in commands if "git" in words or "gh" in words] == []


def test_the_release_workflow_writes_its_table_in_a_job_of_its_own() -> None:
    """A failing test then leaves the table in place."""
    writing = [
        job
        for job in _releases().jobs.values()
        if any("tools/release_watch.py table" in step.run for step in job.steps)
    ]

    [job] = writing
    assert not any("pytest" in step.arguments for step in job.steps)
    assert any("$GITHUB_STEP_SUMMARY" in step.run for step in job.steps)


def test_each_release_test_names_files_of_the_marker_it_selects() -> None:
    """The files are named so that an unrelated import error turns no job red."""
    jobs = _pytest_jobs(_RELEASES)

    assert {job.expression for job in jobs.values()} == set(_ENVIRONMENT_VARIABLES)
    for name, job in jobs.items():
        files = [word for word in job.step.arguments if word.startswith("tests/")]
        assert files, name
        for file in files:
            text = (REPO_ROOT / file).read_text()
            assert f"pytest.mark.{job.expression}" in text, f"{name}: {file}"
        assert _ENVIRONMENT_VARIABLES[job.expression] in job.step.env, name


def test_the_release_workflow_runs_every_tracker_test_file() -> None:
    [job] = [
        job for job in _pytest_jobs(_RELEASES).values() if job.expression == "tracker"
    ]
    tracker_files = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (TESTS_ROOT / "tracking").rglob("test_*.py")
        if "pytest.mark.tracker" in path.read_text()
    }

    assert {
        word for word in job.step.arguments if word.startswith("tests/")
    } == tracker_files
