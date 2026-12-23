# The Ultralytics environments

Mosaic drives [Ultralytics](https://github.com/ultralytics/ultralytics) and the
[mooch443/POLO](https://github.com/mooch443/POLO) fork in separate Python
environments. Mosaic does not install either and never ships them. This directory
holds the two environment definitions (`ultralytics-env/`, `polo-env/`) and the
one program that runs inside them (`runner/`). You build them yourself, once
each.

| Environment | Built for | Located by |
| --- | --- | --- |
| `ultralytics-env/` | `mosaic track ultralytics`, `mosaic run --kind infer-pose`, `--kind train-pose` | `MOSAIC_ULTRALYTICS_CONDA_ENV` / `MOSAIC_ULTRALYTICS_BIN` |
| `polo-env/` | `mosaic run --kind infer-points`, `--kind train-points` | `MOSAIC_POLO_CONDA_ENV` / `MOSAIC_POLO_BIN` |

You need only the one your work reaches.

`lmt-env/` is a third environment of another kind. It holds the interpreter that
the `rebuild-lmt-events` op runs [lmt-analysis](https://github.com/fdechaumont/lmt-analysis)
in, on a copy of a Live Mouse Tracker database. lmt-analysis is GPL-3.0 and is cloned
beside the environment rather than installed. The program that runs inside it is
`runner/lmt_rebuild_runner.py`, and `lmt-env/README.md` gives the build, the license
terms and the variables that locate it.

## Why the separation exists

> **Ultralytics is licensed AGPL-3.0**, and so is the
> [mooch443/POLO](https://github.com/mooch443/POLO) fork.

A program that imports Ultralytics is one work with it, and cannot be offered
under terms of its own without also licensing Ultralytics. Mosaic has to remain
distributable under its own terms, so what it does is spawn a second program in
the environment you build and exchange JSON files and command-line arguments
with it -- and two programs exchanging files are two programs.

`src/mosaic/tracking/common/ultralytics_env.py` locates either environment and
launches `runner/` inside it; `ultralytics_track/run.py`,
`pose_training/ultralytics_infer.py` and `pose_training/ultralytics_train.py`
are the tracker's, the inference ops' and the training ops' sides of that
exchange. `ultralytics_infer.py` is also the side of the frame adapters that
predict on extracted frames. None of the four imports Ultralytics.

**Every path that reaches Ultralytics runs here**, so no mosaic install carries
it: there is no extra to install, and `pip install -e ".[all]"` resolves no
AGPL-licensed dependency. Training was the last path to move, and the hardest,
because a cancelled run had to keep stopping the way it always had -- see
"Cancelling a training run" below.

The same reasoning puts keypoint-MoSeq's environment in
[`src/mosaic/behavior/feature_library/external/`](../../behavior/feature_library/external/README.md)
and VAME's in
[`src/mosaic/behavior/feature_library/external/vame-env/`](../../behavior/feature_library/external/vame-env/README.md).
[NOTICE](../../../../NOTICE) records all three, and the other third-party terms.

**Building the environment installs Ultralytics from its own publisher under its
own terms.** Mosaic asks for none of them on your behalf: you are the licensee,
and AGPL-3.0 obligations -- notably the network-use clause -- attach to your
deployment, not to mosaic's.

## Install

From the repository root, for whichever you need:

```bash
cd src/mosaic/tracking/external/ultralytics-env
uv sync --python 3.12
```

```bash
cd src/mosaic/tracking/external/polo-env
uv sync --python 3.12
```

Python 3.12 is pinned rather than left to uv, which would otherwise take the
newest interpreter it can find. `pyproject.toml` here admits `>=3.12`, and the
lock resolves on 3.12 and 3.13 alike. A build on a still newer interpreter
resolves a different set of wheels, or none at all for the first months after a
Python release, which is exactly the reproducibility the committed lock is
there to give.

### Augmentation is opt-in, and lives here

```bash
uv sync --python 3.12 --extra augment
```

Ultralytics builds its `Albumentations` transform whenever the package is
importable, and swallows the ImportError when it is not -- so a build carrying
`--extra augment` additionally applies Blur, MedianBlur, ToGray and CLAHE at
p=0.01 to every training run, and nothing records which way a run went. That is
why it is a choice rather than a default, and why the choice belongs to whoever
builds the environment: this is the process that reads it. It was a mosaic extra
(`yolo-augment`) until training moved here, and no extra in mosaic's own
`pyproject.toml` can install a package into an environment mosaic does not build.

`opencv-python-headless` is declared outright and the GUI wheel Ultralytics asks
for is excluded. They are two distributions shipping one import package, so
installed together they overwrite each other's files and leave two vendored
ffmpeg builds in a single `cv2` -- which crashes the process nondeterministically.
Nothing here needs a GUI build.

### The duplicate-class warning on a Mac is expected

Each environment still holds two ffmpeg builds: one in the `av` wheel, which the
runner decodes through, and one in the `opencv-python-headless` wheel, which
Ultralytics imports. On macOS a run therefore prints that `AVFFrameReceiver` and
`AVFAudioReceiver` are each implemented twice. This is expected, and nothing needs
repair. The classes are ffmpeg's capture devices, which the runner never opens, and
the runner writes no video. A test keeps either lock from adding another wheel
known to load ffmpeg.

### Older GPUs need torch from another index

The lock resolves torch from PyPI, whose build carries kernels for current GPUs
only: the CUDA 12.8 and later builds dropped Maxwell and Pascal (sm_50 to sm_61).
On such a card -- a GTX 1080 Ti, say -- `torch.cuda.is_available()` still answers
`True`, and the first kernel fails with `no kernel image is available for
execution on the device`, partway into a run. Keep the lock's version and take its
build from PyTorch's cu126 index, the newest that still ships them:

```bash
uv sync --python 3.12
uv pip install --reinstall --index-url https://download.pytorch.org/whl/cu126 \
    "torch==<the lock's version>" "torchvision==<the lock's version>"
```

A later `uv sync` puts PyPI's build back, so repeat the second step after one.

### Training fetches its base weights the first time

`train-pose`'s default `model` is the bare asset name `yolo11n-pose.pt`, which
Ultralytics resolves as a path, then under its own weights directory, and
otherwise **downloads** from the `ultralytics/assets` GitHub release into the
working directory the run inherits. A machine with no network, or a queued job
that must not write outside the dataset, wants `model` given as a path to weights
that are already there, or `MOSAIC_PRETRAINED_DIR` set to a folder of stock
weights, which
[docs/installation.md](../../../../docs/installation.md#stock-weights-without-network-access)
describes. Point training fetches nothing: `polo26n.yaml` is package data,
resolved inside the fork.

The build works from a source checkout only: this directory is excluded from the
uv workspace, and its non-Python files are not part of the installed wheel.

`uv.lock` is committed and `uv sync` resolves from it. That is not bookkeeping:
an Ultralytics patch release can re-tune the detection defaults that
`runner/ultralytics_runner.py` passes explicitly for exactly that reason, so two
machines resolving the environment freshly would track the same video under one
run identifier and two sets of numbers.

### New releases and upgrading

The weekly [`releases.yml`](../../../../.github/workflows/releases.yml) workflow
writes each tool's version in mosaic beside its newest release, on the run's summary
page. It also runs mosaic's tests against the newest Ultralytics and POLO, and names
the detection defaults that the newest Ultralytics changed. It changes no lock.

To move an Ultralytics or POLO lock:

1. `uv lock --upgrade-package ultralytics` in the environment's directory, and
   `uv sync --python 3.12`. Upgrading the whole lock would move torch too.
2. Run the tracker tests against it (`pytest -m tracker`).
3. Where a tracker table changed, transcribe `tracker_defaults.py` again and raise
   `ULTRALYTICS_VERSION` (`ultralytics_track/version.py`). Raise it also where a
   changed default or a changed library gives other results for the same settings:
   a run id must not name two results.
4. Read what changed among the detection defaults against the arguments the runner
   states. Then record the new release's in `tools/release_watch.py`
   (`RECORDED_DETECTION_VERSION` and `RECORDED_DETECTION_DEFAULTS`).
5. Add a tracker backend that mosaic does not offer to `TRACKERS_NOT_OFFERED`.
6. If torch moved, check that PyTorch's cu126 index carries the version, and update
   the version the preflight test pins.
7. Rebuild and check every image or host that installs the lock.

## How mosaic finds it

The same ladder every other external tool uses, first match wins:

1. `MOSAIC_<TOOL>_CONDA_ENV` -- a conda environment name or prefix.
2. `MOSAIC_<TOOL>_BIN` -- the `yolo` console script. The `python` beside it in
   the same `bin/` is what mosaic runs, so pointing at any one of the
   environment's scripts names the directory the interpreter lives in.
3. `yolo` on `$PATH`.

```bash
export MOSAIC_ULTRALYTICS_BIN=src/mosaic/tracking/external/ultralytics-env/.venv/bin/yolo
export MOSAIC_POLO_BIN=src/mosaic/tracking/external/polo-env/.venv/bin/yolo
```

**Set the variable for the fork rather than relying on `$PATH`.** POLO installs
the same `yolo` and `ultralytics` console scripts as upstream, under the same
distribution name, so the third rung cannot tell the two apart: it resolves to
whichever is on the path. Point detection therefore checks what the environment
reported -- whether its `ultralytics` defines the `locate` task -- and refuses an
upstream build by name rather than running it.

The ladder resolves **placement, never identity**: which environment a tool ran
in is a property of the machine, so none of these values reaches a `run_id`, and
two machines with Ultralytics installed differently still agree on what a run is
called.

## Why the fork has an environment of its own

POLO is a full fork of Ultralytics -- it keeps every upstream task and adds
`locate` (point detection) -- and it ships under the **same distribution name**,
`ultralytics`. Installed into one environment the two cannot coexist: pip
resolves one and the other silently is not there. Two environments is exactly
what makes them coexist, which is why `runner/` is a sibling of both rather than
inside either: they run the same program, and which one runs is chosen by the
interpreter mosaic spawns.

`polo-env/pyproject.toml` carries no version floor where its sibling pins
`ultralytics>=8.4.63`, because pairing a direct git reference with a version
specifier for one distribution is unresolvable. The `uv.lock` beside it pins the
commit that was resolved, which is what the floor would have been for.

The directories are `ultralytics-env` and `polo-env`, not `ultralytics` and
`polo`, for a smaller reason: a hyphen is not a valid Python identifier, so
neither can ever be read as a package shadowing the real `ultralytics` if it
reaches `sys.path`.

## What runs inside

The directory holds three files: the two below, and an `__init__.py` whose whole
body is a docstring -- which is what lets mosaic locate the program by importing
the package without importing the module that imports Ultralytics.

- `runner/ultralytics_protocol.py` -- the request and response models, and the
  row extraction. Imported from **both** environments, so it depends on the
  standard library, numpy and pydantic and nothing else. It imports neither
  `ultralytics` nor `mosaic`.
- `runner/ultralytics_runner.py` -- the program that imports Ultralytics, and
  the only program of mosaic's that does. Eight subcommands, each reading one JSON
  request file and writing one JSON response file:

  ```bash
  .venv/bin/python ../runner/ultralytics_runner.py probe --request req.json --out resp.json
  .venv/bin/python ../runner/ultralytics_runner.py tracker-defaults --request req.json --out resp.json
  .venv/bin/python ../runner/ultralytics_runner.py track --request req.json --out result.json
  .venv/bin/python ../runner/ultralytics_runner.py infer-pose --request req.json --out result.json
  .venv/bin/python ../runner/ultralytics_runner.py infer-points --request req.json --out result.json
  .venv/bin/python ../runner/ultralytics_runner.py predict-images --request req.json --out result.json
  .venv/bin/python ../runner/ultralytics_runner.py train-pose --request req.json --out result.json
  .venv/bin/python ../runner/ultralytics_runner.py train-points --request req.json --out result.json
  ```

  The two inference subcommands write their predictions parquet themselves, the
  way `track` does, and convert each batch as it arrives rather than keeping the
  results: a video's worth of live tensors cannot cross the boundary, and holding
  them was a memory profile that grew with the recording. `predict-images` runs a
  pose or point model over a list of PNG images the same way, and writes the same
  progress lines. It batches the images by shape and numbers each image's rows by
  its position in the request.

  The response goes to a file rather than to standard output because
  Ultralytics' own logger is a stream handler on standard output -- a weights
  download, a warning, anything `verbose=False` does not suppress lands there --
  so a response parsed from that stream would be fragile. Importing torch and
  Ultralytics, by contrast, writes nothing there at all, which is why `probe`
  and `tracker-defaults` are silent from spawn to answer and mosaic gives them a
  deadline floor rather than an inactivity bound.

  Under `track` and the two inference subcommands, standard output carries one
  JSON line as soon as Ultralytics is imported and one per decoded batch after
  that, which is what mosaic's inactivity watchdog reads, what it reports position
  from, and what keeps an entry's claim refreshed through a long video. Loading the
  weights happens between the first line and the second, so the `idle_timeout` a
  run is given has to exceed a cold model load: that is the longest silence a
  healthy run contains.

`probe` reports and never refuses: it says what the environment holds -- whether
Ultralytics and `lap` import, whether this build is the fork, the version, the
known backends, the model's task and keypoint count, and **why the weights would
not load** when they do not -- and mosaic decides what to refuse, because the
refusal messages name mosaic commands and mosaic's own installation
documentation.

That last field is what lets a checkpoint from the wrong fork be refused by name.
POLO pickles its weights under a class upstream does not define, so an upstream
build fails inside `torch.load` before the task the checkpoint declares can be
read -- reporting the failure instead of raising it is what makes the refusal
that routes those weights to `infer-points` reachable at all.

`tracker-defaults` reports every backend's shipped configuration table in one
process. No run calls it: mosaic transcribes those tables so that an upstream
retune cannot silently re-mean an identifier already on disk, and this is how
the transcription is compared against the release that will run it.

## Cancelling a training run

Ultralytics cannot be interrupted inside an epoch. It reads a stop flag between
them, and the epoch that was running writes `last.pt` and appends to
`results.csv` before it ends -- so a run stopped at a boundary leaves a complete
checkpoint and a complete curve, where a killed process loses whichever epoch was
in flight.

Every other tool mosaic drives is cancelled by killing its process group, because
the unit of loss there is one video that will simply be redone. Training is the
exception, so `mosaic cancel` on a training run does something else: mosaic writes
a file inside the run root, the runner stats it at each epoch boundary, and the
run ends the way it always did. The kill is still there as a backstop, after a
grace long enough for an epoch -- a tool that ignores the file is not immortal.

Two consequences worth knowing. A cancel takes effect at the *next* epoch
boundary, so on a long epoch it is not immediate; that was equally true when
training ran in mosaic's own process. And the grace has to stay shorter than
whatever the substrate running mosaic allows -- a container runtime that SIGKILLs
the process tree on its own timer will win, and the ordering wants to be one
epoch, then mosaic's grace, then the runtime's.
