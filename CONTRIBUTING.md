# Contributing to mosaic

Thanks for your interest in contributing.

## Scope

This repository contains backend tooling for behavioral analysis pipelines. Please open an issue before large changes so architecture, scope, and compatibility can be agreed first.

## Contribution Workflow

1. Fork the repository and create a focused branch.
2. Make your changes with tests and documentation updates where relevant.
3. Ensure the project installs and imports cleanly:
   - `pip install -e .`
   - `python -c "from mosaic.core.dataset import Dataset; print('OK')"`
4. Open a pull request with:
   - clear summary of the change
   - motivation and design notes
   - testing evidence (commands run and outcomes)

## Environment Notes

`pip install -e .` is enough: every dependency, `mosaic-media` included,
resolves from PyPI.

To work against an unreleased `mosaic-media`, clone it as a sibling and install
it editable *over* the released wheel:

```bash
pip install -e "../mosaic-media[io,cli]"
```

Order matters only in that the editable install wins whenever it is the later
one. CI does exactly this, so the suite runs against that repository's `main`
rather than its last release.

Prefer `uv pip install` over `uv sync`. `uv sync` installs the project without
extras and prunes anything it considers extraneous, silently undoing an extras
install.

**`uv lock` resolves, and it does so only because DALI's metadata is declared
for it.** `lightning-action` requires `nvidia-dali-cuda110` with no environment
marker, and NVIDIA serves that as a placeholder sdist that downloads the real
wheel from pypi.nvidia.com at build time. There is no macOS wheel to download,
so resolving it meant building it, and building it fails on any machine without
CUDA — which stopped `uv lock` on every platform and left the lock stale at
0.12.0. A `[[tool.uv.dependency-metadata]]` entry in `pyproject.toml` declares
the stub's requirements, so uv resolves without building it. Two things about
that entry: `requires-dist` must carry DALI's real dependencies, because
declaring `[]` also unblocks the lock but silently drops five distributions from
the resolved set and so shrinks the licence inventory; and it pins no version, so
if NVIDIA ever changes the stub's requirements it needs updating. (Ultralytics
used to be the blocker, for a different reason; it no longer appears in mosaic's
dependency graph at all.) Nothing in the repository consumes the lock: every CI
job installs with `uv pip install`, and `scripts/gen_third_party_inventory.py` is
the one reader.

**Regenerate `docs/reference/` under the `docs` dependency group.** The CLI page
is rendered by the Typer that is installed, and `[dependency-groups] docs` pins
the one the docs job's `--check` compares against. Install that group before
running `scripts/gen_docs_reference.py --write`:

```bash
uv pip install --group docs
python scripts/gen_docs_reference.py --write
```

Regenerating under any other Typer rewrites the page's metavars and CI rejects
it.

The rules for the environment itself:

Install from conda before pip. Conda-forge's `av` and `py-opencv` then satisfy pip's
requirements, and pip installs neither wheel. A `uv venv` cannot take conda packages.
`ffmpeg` and `ffprobe` must be on `PATH`. Every CI job runs Python 3.13.

**One ffmpeg build per environment.** Two ffmpeg builds in one process crash it at a
different point on every run. Two `cv2` wheels (`opencv-python` beside
`opencv-python-headless`) collide on every platform, and `tests/conftest.py` refuses to
start with them. Mosaic requires `opencv-python-headless`, so `show_window=True` needs
conda-forge's `py-opencv`. The `av` wheel beside a `cv2` wheel collides on macOS
whichever `cv2` flavor is installed, and a dependency edit cannot fix it. Use conda
on macOS. On Linux, CI's wheels against an apt `ffmpeg` work. The Ultralytics
environments declare headless OpenCV and override the GUI wheel away, and
`tests/tracking/ultralytics_track/test_ultralytics_preflight.py` checks their locks.
They are the one accepted exception: each holds the `av` wheel beside the
`opencv-python-headless` wheel, and the duplicate-class warning on a Mac is expected
there. `tests/meta/test_external_environment_ffmpeg.py` keeps every external lock from
adding a further wheel that loads ffmpeg.

**One OpenMP runtime per environment (macOS).** The macOS wheels of torch,
scikit-learn, faiss and xgboost each bring their own OpenMP runtime, and two in one
process abort it (`OMP: Error #15`) or crash it in a threaded step, depending on import
order. On macOS install `pytorch torchvision scikit-learn xgboost faiss-cpu` from
conda-forge with `av` and `py-opencv`, then `pip install -e ".[deep-learning]"`: `all`
adds the `faiss-cpu` wheel, since conda's faiss registers as `faiss`. Linux keeps pip's
CUDA builds of torch ([docs/installation.md](docs/installation.md)).

A `[tool.uv.sources]` path to a `mosaic-media` checkout breaks `pip install -e .`, because
pip does not read that table.
## Dependency invariants

- A bare `pip install -e .` is a complete analysis install.
- `deep-learning` (`torch`, `timm`) serves mosaic's PyTorch code, the heatmap localizer
  and the identity models. The `feral` and `lightning-action` packages also require
  PyTorch.
- `all` is `mosaic-behavior[deep-learning,faiss]` and resolves only non-AGPL
  distributions. It leaves out `lightning-action` (its DALI requirement installs only
  with CUDA), `movement` and `sleap-io` (heavy and single-purpose), `nwb`
  (single-purpose) and `feral` (its exact pins downgrade mosaic's floors).
- `sleap-io` (`sleap-io>=0.9.2`) is outside `all`: it brings `pynwb`, `skia-python`,
  `shapely`, `aiohttp` and `imageio-ffmpeg`, and only the SLEAP labels-file converters
  read through it. They import it only when they convert, through
  `sleap_io_prerequisite()` (`core/track_library/sleap_slp.py`). It adds no `cv2` or
  `av` wheel, and `imageio-ffmpeg` runs its ffmpeg as a separate program. The `test`
  CI job installs `.[mcp,sleap-io,nwb,faiss]`.
- `nwb` (`pynwb>=4.1`, `ndx-pose>=0.3`, both BSD-3-Clause) is outside `all`, and only
  the NWB track converters read through it. They import both only when they convert,
  through `nwb_prerequisites()` (`core/track_library/nwb.py`). The extra declares both
  packages, so the `test` CI job relies on no transitive dependency of `sleap-io`.
- `lightning-action` stays uncapped. Every release requires the DALI sdist that builds
  only with CUDA. A version cap leaves the extra on an older release with the same
  requirement. The `lightning-action` CI job therefore installs the package with
  `--no-deps`, beside the requirements its import needs.
- Retired extras stay retired, without aliases
  (`tests/meta/test_optional_dependency_messages.py`).
- `feral>=1.0.4,<1.1`: mosaic imports FERAL internals outside its `__all__`, which
  changed shape within 1.0.x, and 1.0.4 is the release tested. The `feral` CI job fails
  on a release that moves one.
- `imgstore` is in the `test` dependency group, because only the suite writes stores.
- `mcp` (`mcp>=2.3,<3`) is outside `all`. The `test` CI job installs `.[mcp]`, and
  the extra stays out of the `test` group, which the feral job installs over FERAL's
  pins. `mosaic.agent.mcp.server` calls `MCP_SDK.load()` before importing
  `_binding`, the one module that imports the SDK.
- Ultralytics, POLO, keypoint-MoSeq, VAME and lmt-analysis run only as separate programs
  in environments the user builds. No extra or dependency group declares them. The
  [behavior](src/mosaic/behavior/AGENTS.md) and [tracking](src/mosaic/tracking/AGENTS.md)
  guides give the runners and the separation test. keypoint-MoSeq's non-commercial
  license cannot combine with the AGPL. Do not bundle it into a packaged installer.
- Model weights come from their hubs or from the user. [NOTICE](NOTICE) states their
  terms.

## Running the tests

A bare `pytest` runs every test not marked `slow`, in parallel over one worker per
core. Pytest is configured in `pyproject.toml`.

```bash
pytest                          # everything except the slow tests
pytest -m slow                  # the slow tests only
pytest -m "slow or not slow"    # everything
pytest tests/core/media         # one area
pytest -n0                      # one process, for a debugger or -s
pytest --shard=2/3              # the second of three disjoint parts of the selection
```

`--shard=K/N` (1 <= K <= N) keeps the tests whose node id hashes to part K, so the N
parts together run each selected test once, whatever `-m`, `-k` and the number of
workers select. Add `-n0` to see the number deselected in the summary.

Six markers are declared. `slow` takes seconds to minutes. `media` needs both
`ffmpeg` and `ffprobe` on `PATH`. `tracker`, `identity`, `feral` and
`lightning_action` are job markers.
Each selects the CI job whose environment its tests need, and `pytest -m identity`
runs what the `identity` job runs. A test in one of those areas is marked with it.

`-m` on the command line replaces the `-m "not slow"` in `addopts` instead of
combining with it. `pytest -m "not media"` therefore runs the slow tests too.

CI's `test` job skips the slow tests, and a weekly workflow runs them. Run
`pytest -m "slow or not slow"` before a change that touches slow code paths.

## Where a test goes

A test module belongs in the directory that mirrors the `src/mosaic` package of the
concept it exercises: `tests/core/pipeline/graph/` for the pipeline graph,
`tests/tracking/trex/` for TREx.

- **The concept decides, ahead of the implementing module.** The preprocess op is
  implemented in `core/pipeline/preprocess.py`, and its tests are in
  `tests/core/media/preprocess/` beside the media steps. A tracker op's tests are in
  `tests/tracking/<tool>/`.
- **A subpackage gets a directory once it has several test modules.** Until then
  its tests belong in the nearest enclosing one, as `test_inputs_subclass.py` for
  `core/pipeline/types/` is in `tests/core/pipeline/`.
- **Tests of a top-level module (`src/mosaic/*.py`) go to `tests/core/`,** as those
  of `user_paths` do, or to the `core` package of their concept, as those of
  `media_probe_config` go to `tests/core/media/`.
- **`tests/meta/` contains the tests of the repository, its configuration and the
  suite itself.** It is the one directory without a `src/mosaic` counterpart.
- **Every test directory contains an `__init__.py`, and test module basenames are
  unique across the suite.**
- **Only the root `conftest.py` implements hooks.** A nested conftest declares
  fixtures. A nested `pytest_collection_modifyitems` receives every item of the
  session, and a nested `pytest_configure` runs only once pytest collects its
  directory.
- **Shared test code is imported only as `from tests.helpers import X`.** A test
  does not import another test module or a helper submodule. It takes repository
  paths from `REPO_ROOT`, `TESTS_ROOT`, `SOURCE_ROOT` and `GOLDEN_DIR` in
  `tests.helpers` and derives none from its `__file__`.

`tests/meta/test_suite_layout.py` fails on a test directory without a `src/mosaic`
counterpart or an `__init__.py`, a module at the top of `tests/` other than
`conftest.py` and `__init__.py`, a duplicate basename, a nested hook, and an import or
`__file__` path outside these rules. The hook, import and `__file__` failures name the
file and line.
`tests/meta/test_repository_references.py` fails on a reference to a test module,
or a link into the repository on GitHub, whose target does not exist. A move or a
rename therefore rewrites its references in the same change.

## CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs seven jobs on a push to
`main` and on pull requests. The six test jobs install the `test` dependency group.

- `test`: `-m "not slow and not tracker and not identity and not feral and not
  lightning_action and not hidra"`, split into four shards that run in parallel as
  `test (shard K/4)`. Each passes `--shard=K/4`. To reproduce one locally, run the
  same `-m` expression with that option:

  ```bash
  pytest -m "not slow and not tracker and not identity and not feral and not lightning_action and not hidra" --shard=2/4
  ```

  The shard count is in the matrix and in the `--shard` denominator, which
  `tests/meta/test_pytest_config.py` checks agree.
- `identity`, `feral`: every test of that marker, in a `deep-learning` or `feral`
  environment.
- `lightning-action`: every `lightning_action` test, which fits the real package on CPU.
- `hidra`: every `hidra` test, against `hidra-predict` in its own environment with CPU
  torch and the cached weights. It installs HiDRA from git unpinned, and also runs
  weekly on its own, so an upstream change surfaces without a push here.
- `tracking`: every `tracker` test against built Ultralytics and POLO environments.
- `lint`: `ruff check` and `ruff format --check` over `src`, `tests` and `tools`.

[`.github/workflows/slow.yml`](.github/workflows/slow.yml) runs the other slow tests
weekly and on dispatch, against a built VAME environment. Each test runs in exactly one
job (`tests/meta/test_pytest_config.py` reads both workflows). A change that breaks only
an unmarked slow test goes green on push.

[`.github/workflows/releases.yml`](.github/workflows/releases.yml) watches the tools
mosaic runs, weekly and on dispatch. It reads the repository and changes nothing.
`tools/release_watch.py` writes each tool's version and newest release to the run's
summary page. Its other jobs run some tests again, against the newest release:

| Tool | Tested against the newest release |
| --- | --- |
| Ultralytics, POLO, FERAL, lightning-action | in `releases.yml` |
| HiDRA | in `ci.yml`'s weekly `hidra` job |
| SLEAP, TRex, Lightning Pose | no: no mosaic test runs the real tool |
| keypoint-MoSeq | no: CI cannot accept its license |
| VAME | no: pinned to one version on purpose |

Upgrading a lock follows the
[checklist](src/mosaic/tracking/external/README.md#new-releases-and-upgrading).

## Package map

```
src/mosaic/
  cli/                          every `mosaic` verb (Typer)
  agent/                        the guide for users' agents; `agent/mcp/` the MCP tools
  runlog.py                     append-only JSONL run-log; stdlib-only leaf
  run_cost.py                   what a run-log says an attempt cost; stdlib-only
  lazy_exports.py               the body of a package `__getattr__`; stdlib-only leaf
  byte_sizes.py                 a byte count as `12.6 MB`; imports nothing
  archive_members.py            the checks of a tar member before it is unpacked; stdlib-only
  examples/                     the example catalog and its download; stdlib-only
  core/                         Dataset, manifest, schema, Params, Scope, converters
  core/pipeline/                run_feature, indexes, locks, inventory, ops, placement
  core/pipeline/graph/          a pipeline as a JSON recipe: validate, plan, run a step
  core/pipeline/appearance.py   the appearance table beside a tracks table
  core/pipeline/appearance_assignment.py
                                prototypes, tracklets and assignment (numpy)
  core/media/                   frame read/decode/encode; preprocess media steps
  core/track_quality.py         the criteria that flag track rows and frames
  core/cameras.py               calibrated cameras, calibration files, world frame
  core/triangulation.py         points from the pixels of several cameras (numpy)
  core/project_file/            a whole dataset in one archive: export and import
  behavior/feature_library/     registered features; sandboxed kpms and VAME runners
  behavior/label_library/       label converters (BORIS, CalMS21)
  behavior/model_library/       identity networks
  behavior/visualization_library/  overlay renderer and the media features
  tracking/ops/                 the @register_op layer behind `mosaic run --kind`
  tracking/common/              the run loop shared by every tracker
  tracking/{trex,sleap,litpose,ultralytics_track}/  one package per tracker
  tracking/external/            the Ultralytics and POLO environments and runner
  tracking/pose_training/       annotation prep and pose-model training
  tracking/frame_extraction/    frame sampling (`extract_frames`) and `select-frames`
  tracking/frame_predictions/   predictions on extracted frames, and their scores
```

## Agent skills and hooks

`.claude/skills/` has the skills for work on this repository: `mosaic-worktree`,
`mosaic-testing`, `extending-mosaic` and `mosaic-release`. A skill that a session loads
from another open repository applies only to that repository. `.agents/skills` is a
symlink to `.claude/skills`, where Codex reads the same skills.

`.claude/settings.json`, for Claude Code, and `.codex/hooks.json`, for Codex, run
these PreToolUse hooks from `.claude/skills/tools/`:

- `mosaic-suite-hook.py` denies a full test suite on this machine.
- `mosaic-worktree-hook.py` makes a python or pytest run in a worktree import that
  worktree's `src/`. It also applies the shared `chores-hook.py` rewrite, because
  two hooks that rewrite one call do not combine.
- `mosaic-commit-hook.py` refuses a commit with a ruff finding, a stale
  `docs/reference/` page, or an added line naming something private to this machine.
- The shared `heavy-hook.py` and `remote-leak-hook.py`.

Both files list the same hooks, and a test compares them. Codex runs each one through
`codex-hook-adapter.py`, which also gives it the `env` block of the main checkout's
`.claude/settings.local.json`, so a session in a linked worktree scans for the same
private names. Codex runs a project's hooks only when the project is trusted and you
have approved them in `/hooks`. Approve them again after `.codex/hooks.json` changes.

Their tests run with `python3 -B -m unittest mosaic_hook_tests` from
`.claude/skills/tools/`. The repository is public: a task machine's names and paths
stay in `.claude/settings.local.json` and on that machine.

## Code and Review Expectations

- Keep changes minimal and scoped to one concern per PR.
- Preserve backward compatibility unless a breaking change is explicitly discussed.
- Add or update tests for behavior changes, in the directory that mirrors the
  package they exercise (see [Where a test goes](#where-a-test-goes)).
- Update docs/notebooks if user-facing behavior changes, and update
  `src/mosaic/agent/SKILL.md` when the change alters what a user does.
- Guidance for coding agents is the root [AGENTS.md](AGENTS.md) plus the
  `AGENTS.md` files in subdirectories. Each `CLAUDE.md` beside them holds only
  `@AGENTS.md`, which makes Claude Code read the same file
  (`tests/meta/test_developer_guides.py`). Edit the `AGENTS.md`.

## Releasing

A release is a commit on `main` followed by a tag. The tag starts
`.github/workflows/release.yml`, which publishes to PyPI.

**The release commit.** It changes three things and is titled `Release X.Y.Z: ...`:

- In `CHANGELOG.md`, the `## Unreleased: ...` heading becomes `## X.Y.Z: ...`.
- `version` in `pyproject.toml` becomes `X.Y.Z`.
- In `uv.lock`, the version of the `mosaic-behavior` entry becomes `X.Y.Z`. Leave
  every other entry as it is.

**Before tagging**, run these on the release commit:

```bash
basedpyright
pytest -m "slow or not slow"
python scripts/gen_docs_reference.py --check
mkdocs build --strict
```

Then push the commit to `main` and wait for the CI workflow to pass on it. The
tag is created only after that.

**Tag and push.**

```bash
git tag vX.Y.Z
git push origin vX.Y.Z
```

`release.yml` runs four jobs in order:

- `verify` fails the run unless the tag equals the version in `pyproject.toml`,
  the tagged commit is an ancestor of `origin/main`, `CHANGELOG.md` has a
  `## X.Y.Z` heading with no `Unreleased` heading above it, and the CI workflow
  succeeded for that exact commit.
- `build` builds the sdist and wheel, runs `twine check --strict`, and checks that
  the wheel carries `SKILL.md`, the LitPose template, `LICENSE` and `NOTICE` and
  carries no `tests/` or `docs/`. It then installs the wheel into a clean
  environment, where `mosaic-media` resolves from PyPI, and checks the installed
  version, `mosaic --help` and the packaged `SKILL.md`.
- `publish` uploads to PyPI through trusted publishing, in the `pypi` environment.
- `release` creates the GitHub release for the tag from the `## X.Y.Z` section of
  `CHANGELOG.md`, with the wheel and sdist attached.

A failure in `verify` or `build` publishes nothing. Delete the tag, fix the cause
on `main`, and tag again. Once `publish` has run, the version is taken for good:
PyPI refuses to replace a file under a version number it has served. Yank a bad
release on pypi.org and publish the next version.

The workflow's header comment lists the one-time PyPI and GitHub setup it needs.

## Contributor License Agreement

Two things are true at once, and both are intended. Your contribution enters this repository under the repository's own license, and separately you grant the Max-Planck-Gesellschaft zur Foerderung der Wissenschaften e.V. (MPG), which holds the rights in this project, a license broad enough to also distribute the work under other terms. The second does not narrow the first: the AGPL grant to everyone who receives this repository is irrevocable, so nothing contributed here can later be withdrawn from the AGPL version, and a differently licensed distribution by MPG, or by those it licenses, is an additional channel rather than a replacement.

By submitting a contribution, you confirm that:
- you have the right to submit the contribution,
- the contribution is your original work (or you have required permissions),
- your contribution is offered to this project, and distributed by this project, under the GNU Affero General Public License v3.0 or any later version — the same license as the rest of the repository,
- you additionally grant MPG a perpetual, worldwide, non-exclusive, royalty-free, irrevocable license to use, modify, sublicense, and distribute your contribution under any license terms, including terms other than the AGPL, so that MPG, and those it licenses, may offer this project under a commercial license alongside the AGPL one,
- you retain copyright in your contribution; the grant above is a license, not an assignment.

## License

Contributions are provided under the AGPL-3.0-or-later license in `LICENSE`. The additional grant above lets MPG, and those it licenses, also distribute this project under other terms; it changes neither the license under which you received this repository nor the license under which any contribution reaches a recipient of it.

Third-party components that mosaic invokes, optionally installs, or downloads weights from carry their own licenses, and some carry obligations the AGPL does not — keypoint-MoSeq prohibits commercial use outright, and TRex requires a paid license for company use. See [NOTICE](NOTICE).

## Security

Please do not open public issues for sensitive vulnerabilities. Report security concerns privately to the maintainers.
