# Installation

Mosaic needs Python 3.13 or newer. Install it into a conda environment:

```bash
conda create -n mosaic python=3.13 -y
conda activate mosaic
conda install -c conda-forge ffmpeg av py-opencv -y
pip install "mosaic-behavior[all]"
```

On macOS, take the libraries that use OpenMP from conda-forge as well, and install the
`deep-learning` extra instead of `all`
([one OpenMP runtime per environment](#one-openmp-runtime-per-environment-macos)):

```bash
conda create -n mosaic python=3.13 -y
conda activate mosaic
conda install -c conda-forge ffmpeg av py-opencv pytorch torchvision scikit-learn xgboost faiss-cpu -y
pip install "mosaic-behavior[deep-learning]"
```

The PyPI distribution is `mosaic-behavior` and the import name is `mosaic`. An unrelated
project named `mosaic` exists on PyPI, so never run `pip install mosaic`.

`av` and `py-opencv` are installed from conda-forge, before pip runs, so that the
environment holds a single ffmpeg build. conda's `py-opencv` registers itself as
`opencv-python` and `opencv-python-headless`, which lets pip accept it, and its `av`
satisfies the `av>=18,<20` requirement of mosaic-media. `ffmpeg` and `ffprobe` must
be on `PATH`. They are used for media indexing and for `mosaic media transcode`.

Confirm the install:

```bash
mosaic --help
python -c "from mosaic.core.dataset import Dataset; print('OK')"
```

## One ffmpeg build per environment

Two ffmpeg builds loaded into one process crash it at a different point on each run,
often with `Trace/BPT trap: 5`. On macOS every import also warns that
`AVFFrameReceiver` is implemented twice, with or without a crash. Either symptom means
the environment contains two builds.

The [Ultralytics and POLO environments](https://github.com/EcodylicScience/mosaic/blob/main/src/mosaic/tracking/external/README.md)
are the exception. Each holds two builds, the `av` wheel and the
`opencv-python-headless` wheel, so on a Mac the duplicate-class warning is expected
there and needs no repair. Both run as programs of their own, apart from the
environment mosaic is installed in.

A pip install without the conda step produces two builds in two ways.
`pip install mosaic-behavior` resolves the `opencv-python-headless` wheel and, through
`mosaic-media[io]`, the `av` wheel. Each bundles a complete ffmpeg, and on macOS the two
collide. On Linux mosaic's CI runs use both wheels without a crash, and on Windows
OpenCV loads its ffmpeg as a separate library on demand. Mosaic requires the headless
wheel because the `lightning-action` and `movement` extras do, and pip installs the
GUI `opencv-python` wheel into the same `cv2` package on every platform when something
else asks for it. The conda-forge builds avoid both, because they link the environment's
ffmpeg and one `py-opencv` registers both OpenCV names.

The headless wheel has no window functions: `cv2.imshow` raises `cv2.error`. So
`play_video`, `play_video_with_spec` and pose inference (`visualize_inference`)
show no window unless you pass `show_window=True`, which needs conda-forge's
`py-opencv`, the build the install above provides. With the headless wheel,
`show_window=True` raises `WindowSupportError` before any work starts. Pass
`show_window=False` and write the video to a file with `output_path`.

On macOS, install `av` and `py-opencv` from conda-forge, and do not install either one
with pip afterward. To repair an environment that shows either symptom, remove the
wheels and reinstall the conda builds:

```bash
pip uninstall -y av opencv-python opencv-python-headless
conda install -c conda-forge --force-reinstall ffmpeg av py-opencv -y
```

`--force-reinstall` restores conda files that a wheel overwrote or the uninstall
removed.

### Upgrading from 0.18.0 or earlier with pip

pip does not remove `opencv-python` when it installs the headless wheel, and
the two wheels share the files of `cv2/`. Uninstalling one of them alone breaks
`import cv2`. In a pip environment, run both uninstalls and one install,
whether or not you have upgraded yet:

```bash
pip uninstall -y opencv-python opencv-python-headless && pip install "opencv-python-headless>=4.7,<6"
```

## One OpenMP runtime per environment (macOS)

On macOS the pip wheels of PyTorch, scikit-learn, faiss and XGBoost each bring their own
OpenMP runtime, and conda's numpy brings another. Two runtimes in one process abort it
with `OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already
initialized`, or crash it later in a parallel step, depending on which library was
imported first. Do not set `KMP_DUPLICATE_LIB_OK`, which hides the error and lets the
process compute wrong results.

The conda-forge builds of these libraries all link the environment's one OpenMP
runtime. Install them before pip, and install mosaic with the `deep-learning` extra:
`all` also requests the `faiss-cpu` wheel, because conda's faiss registers under the
name `faiss`. conda-forge's PyTorch can trail the PyPI release by a version, and it
supports Apple GPUs (MPS).

To repair an environment that shows either symptom, remove the wheels and reinstall the
conda builds:

```bash
pip uninstall -y torch torchvision scikit-learn xgboost faiss-cpu
conda install -c conda-forge --force-reinstall pytorch torchvision scikit-learn xgboost faiss faiss-cpu libfaiss -y
```

Linux is not affected, and there the pip install above, with its CUDA builds of PyTorch,
is the one to use.

## Optional extras

`pip install mosaic-behavior` on its own is a complete analysis install: every track
and label converter, all per-frame and social features, wavelets, scaling, t-SNE,
k-means, Ward, ARHMM, the XGBoost classifier, overlays and crops. What `[all]` adds is
the deep-learning surface (the heatmap localizer, the identity models and the
sequence classifier), which means
PyTorch, and on Linux about 4 GB of CUDA wheels.

| Extra              | Adds                                                            |
| ------------------ | --------------------------------------------------------------- |
| `all`              | `deep-learning` + `faiss`: the documented install               |
| `deep-learning`    | `torch` + `timm` — the heatmap localizer, all three identity models and the `sequence-classifier` |
| `faiss`            | The `"faiss"` kNN backend for `global-tsne`; its default `"annoy"` backend needs nothing |
| `movement`         | The [movement](https://movement.neuroinformatics.dev/) smoothing and filtering features, and the xarray / netCDF4 / pynwb / sleap-io stack they sit on |
| `sleap-io`         | The [sleap-io](https://io.sleap.ai) reader behind the `sleap_slp` track format and the `sleap_slp_events` label converter, for `.slp` files and `.pkg.slp` packages, and the pynwb / skia-python / shapely / aiohttp / imageio-ffmpeg stack it sits on. Not part of `all` |
| `nwb`              | The [pynwb](https://pynwb.readthedocs.io) and [ndx-pose](https://github.com/rly/ndx-pose) readers behind the `nwb_pose` and `nwb_position` track formats. Not part of `all` |
| `lightning-action` | Lightning-Action temporal action classifier                     |
| `feral`            | FERAL V-JEPA behavior classifier, training and inference        |
| `mcp`              | The MCP SDK behind `mosaic agent serve`, [mosaic's tools for an MCP client](agents.md#tools-for-an-mcp-client) such as Claude Code. Not part of `all` |

Three things to know before choosing:

- **`faiss` installs `faiss-cpu`.** On Linux with CUDA, install `faiss-gpu` yourself
  instead.
- **No extra installs cuML.** `global-kmeans` with `device: cuda` fits with cuML's
  GPU k-means and stops with an error where cuML cannot be imported. It never fits
  with scikit-learn in its place. Install cuML 25.02 or newer from RAPIDS, built for
  your CUDA version, into the same environment, for example
  `conda install -c rapidsai -c conda-forge cuml`. RAPIDS' install selector gives the
  command for a pip install. The default `device: cpu` needs none of it. A model that
  scikit-learn fit under a `cuda` run id is refused: delete the `model.joblib` the
  error names and run again.
- **`lightning-action` installs only on a machine with CUDA.** It requires NVIDIA's
  `nvidia-dali-cuda110`. PyPI serves that as a source package whose build needs CUDA,
  and the extra therefore fails to install on macOS and on any machine without CUDA.

Note: for an install without CUDA, take PyTorch from its own index:

```bash
pip install "mosaic-behavior[all]" --extra-index-url https://download.pytorch.org/whl/cpu
```

Spectral features, the SLEAP analysis reader and the DeepLabCut HDF5 reader are **not**
extras: PyWavelets, h5py and PyTables are base dependencies, because each one gates
reading a file you already have rather than an integration you opted into.

### Extra names that no longer exist

An install command saved from an older mosaic may name an extra that is gone. pip
warns about an unknown extra and installs the base without it.
`pip install "mosaic-behavior[recommended]"` therefore gives an environment with no PyTorch.
Replace each retired name:

| Retired extra | Install instead |
| ------------- | --------------- |
| `recommended` | `all` |
| `identity`, `localizer` | `deep-learning` |
| `gpu` | `faiss` |
| `pose`, `polo` | `deep-learning`, and for YOLO work the [Ultralytics or POLO environment](#ultralytics-and-polo) |
| `yolo-augment` | `--extra augment` on that environment's `uv sync` |

## Install from source

To work on mosaic itself, or to build one of the tool environments below that come from
the repository, clone it and install it editable into the same kind of conda
environment:

```bash
git clone https://github.com/EcodylicScience/mosaic.git
cd mosaic
conda create -n mosaic python=3.13 -y
conda activate mosaic
conda install -c conda-forge ffmpeg av py-opencv -y
pip install -e ".[all]"
```

On macOS, use the conda line of the macOS install above, then
`pip install -e ".[deep-learning]"`.

The
[environment notes](https://github.com/EcodylicScience/mosaic/blob/main/CONTRIBUTING.md#environment-notes)
of CONTRIBUTING.md cover working against an unreleased `mosaic-media`. The notebooks
under `notebooks/` are in the repository only, and the pip package does not carry them.

## Tools that run in their own environment

Eight of the tools mosaic drives are **not installed by mosaic**. Install each
one yourself, then tell mosaic where it went, and mosaic launches it there. The
Ultralytics, POLO, keypoint-MoSeq, VAME and lmt-analysis environments are built from
files that live in the repository and that the pip package does not carry, so they need
a [clone](#install-from-source).

| Install it yourself | Used by | Tell mosaic where it is |
| ------------------- | ------- | ----------------------- |
| [**TRex**](https://trex.run) | `mosaic track trex` | `MOSAIC_TREX_CONDA_ENV`, or `MOSAIC_TREX_BIN` for the binary itself; with a POLO point model, `MOSAIC_TREX_POLO_CONDA_ENV` or `MOSAIC_TREX_POLO_BIN` for a second TRex ([below](#trex)) |
| [**SLEAP**](https://sleap.ai) | `mosaic track sleap`, the `train-sleap` and `export-sleap` ops | `MOSAIC_SLEAP_CONDA_ENV`, or `MOSAIC_SLEAP_BIN` |
| [**Lightning Pose**](https://lightning-pose.readthedocs.io) | `mosaic track litpose`, the `train-litpose` op | `MOSAIC_LITPOSE_CONDA_ENV`, or `MOSAIC_LITPOSE_BIN` |
| [**Ultralytics**](https://github.com/ultralytics/ultralytics) | `mosaic track ultralytics`, the `infer-pose` and `train-pose` ops | `MOSAIC_ULTRALYTICS_CONDA_ENV`, or `MOSAIC_ULTRALYTICS_BIN` for the environment's `yolo` script |
| [**POLO**](https://github.com/mooch443/POLO) | the `infer-points` and `train-points` ops | `MOSAIC_POLO_CONDA_ENV`, or `MOSAIC_POLO_BIN` for the environment's `yolo` script |
| [**keypoint-MoSeq**](https://keypoint-moseq.readthedocs.io) | the `kpms` feature | `MOSAIC_KPMS_CONDA_ENV`, or `MOSAIC_KPMS_PYTHON` for the environment's interpreter |
| [**VAME**](https://github.com/EthoML/VAME) | the `vame` feature | `MOSAIC_VAME_CONDA_ENV`, or `MOSAIC_VAME_PYTHON` for the environment's interpreter |
| [**lmt-analysis**](https://github.com/fdechaumont/lmt-analysis) | the `rebuild-lmt-events` op | `MOSAIC_LMT_CONDA_ENV`, or `MOSAIC_LMT_PYTHON` for the environment's interpreter, and `MOSAIC_LMT_ANALYSIS_DIR` for its checkout |

A `_CONDA_ENV` variable names a conda environment, which mosaic activates with `conda
run`. A `_BIN` or `_PYTHON` variable names a path directly. With neither set, mosaic
looks on `$PATH`. For keypoint-MoSeq it looks in the environment built under
`src/mosaic/behavior/feature_library/external` of the clone that mosaic is installed
from instead, for VAME under `.../external/vame-env`, and for lmt-analysis under
`src/mosaic/tracking/external/lmt-env`. A tool's location does not enter a `run_id`.
Two machines that place a tool differently therefore agree on what a run is called.

Mosaic looks for a conda environment in each directory that `CONDA_ENVS_DIRS` lists,
then in the `envs` directory of the conda installation, then in `~/.conda/envs`. Only
the name `base` names the installation itself. An environment kept elsewhere, such as in
an `envs_dirs` directory of `.condarc`, needs its directory in `CONDA_ENVS_DIRS`, or the
tool's `_BIN` or `_PYTHON` variable instead. Otherwise keypoint-MoSeq, VAME and
lmt-analysis refuse the environment, and any other tool runs by its bare name, which
`conda run` resolves on `$PATH`.

### Video codecs each tool reads

Every tool reads H.264. Mosaic's analysis transcodes, media variants and imgstore
exports are AV1 by default, and the software in a tool's environment decides whether
the tool reads AV1:

| Tool | Decodes video with | Reads AV1 |
| ---- | ------------------ | --------- |
| TRex | the ffmpeg of its conda environment, which links libdav1d | Yes |
| Ultralytics, `infer-pose`, `infer-points` | PyAV, in the tool's environment | Yes |
| `infer-localizer` | PyAV, in mosaic's process | Yes |
| SLEAP | OpenCV, through sleap-io | With conda-forge's OpenCV, as [below](#sleap) |
| Lightning Pose | NVIDIA DALI's `fn.readers.video` | No |

The GPU does not change the AV1 column, although two error messages name hardware:

- OpenCV prints "Your platform doesn't support hardware accelerated AV1 decoding"
  when its build lacks a software AV1 decoder. The Linux OpenCV wheel from PyPI
  lacks one, and fails on every GPU.
- DALI raises "Unhandled codec 225" for an AV1 file on every GPU, including GPUs
  whose hardware decodes AV1. Its reader accepts H.264, HEVC, MPEG-4, VP8, VP9 and
  MJPEG.

SLEAP, Lightning Pose and Ultralytics were measured on a GeForce GTX 1080 Ti (compute
capability 6.1) and an RTX 4000 Ada (8.9), and TRex on the GTX 1080 Ti. The versions
were SLEAP 1.6, Lightning Pose 2.3.1 and 2.4.2, DALI 1.50.0 and 2.3.0, and TRex 2.0.
The `infer-*` ops read through the same PyAV reader as Ultralytics.

Before SLEAP is handed an AV1 file, mosaic reads one frame of it with SLEAP's reader
in SLEAP's environment, once per run. SLEAP is handed the file when the frame
decodes. Otherwise the run is refused with the reader's error. Lightning Pose is
refused an AV1 file at once, without a test, and reads an H.264 media variant
instead. `MOSAIC_ALLOW_TOOL_CODECS=av1` skips the test for SLEAP and the refusal for
Lightning Pose.

TRex decodes H.264 on the GPU with hardware acceleration, and NVIDIA's decoder reads
H.264 only as 8-bit 4:2:0 (`yuv420p`). A 4:4:4 or 10-bit H.264 file opens, fails on its
first frame, and TRex then stops with "Cannot generate segmentation: EOF before
anything was written". Mosaic reads the pixel format from the file's header and refuses
such a file for TRex before it starts, naming the format. Hand TRex an H.264 media
variant instead, which mosaic encodes as `yuv420p`. The Ultralytics tracker and
`infer-pose` read the same file through software decoding.
`MOSAIC_ALLOW_TOOL_PIXEL_FORMATS=yuv444p` hands TRex such a file anyway, for an
environment that decodes in software, such as a host without a GPU. TRex decodes AV1 in
software through libdav1d, as measured on a GPU older than Ampere, so the missing
hardware AV1 decoder needs no pixel-format declaration.

A GPU older than Turing (compute capability below 7.5), such as a GTX 1080 Ti, limits
every codec. It needs builds that still contain kernels for it:

- DALI's `cuda130` build fails on it with `cudaErrorNoKernelImageForDevice`. The
  `nvidia-dali-cuda110` build that `pip install lightning-pose` installs works.
- PyTorch from PyPI fails with "no kernel image is available". Install PyTorch from
  the cu126 index into the tool's environment, as the
  [Ultralytics environments README](https://github.com/EcodylicScience/mosaic/blob/main/src/mosaic/tracking/external/README.md#older-gpus-need-torch-from-another-index)
  describes.

### TRex

TRex's conda package pins `python=3.11` and `numpy=1.26`, so it needs an environment of
its own:

```bash
conda create -n trex -c conda-forge -c trexing trex -y
export MOSAIC_TREX_CONDA_ENV=trex
```

**A POLO point model needs a second TRex environment.** TRex loads a detection model
with the Ultralytics of its own environment. A `train-points` model is pickled with
`LocalizationModel`, a class only the [POLO](https://github.com/mooch443/POLO) fork of
Ultralytics defines, so upstream Ultralytics in `trex` fails to load it with
`AttributeError: Can't get attribute 'LocalizationModel'`. The fork installs under the
name `ultralytics`, so it cannot share an environment with upstream. Build a second
TRex environment and install the fork over upstream's Ultralytics, at the commit that
`src/mosaic/tracking/external/polo-env/uv.lock` pins:

```bash
conda create -n trex-polo -c conda-forge -c trexing trex -y
conda run -n trex-polo pip install --no-deps \
    "ultralytics @ git+https://github.com/mooch443/POLO.git@dc3c45b97ea41a648c99a3d914eb32820150a817"
export MOSAIC_TREX_POLO_CONDA_ENV=trex-polo
```

`MOSAIC_TREX_POLO_BIN` names the second environment's `trex` binary in place of its
conda environment. With either set, mosaic launches TRex there for a detection model
that is a `train-points` run, or a weights file that pickles `LocalizationModel`
(mosaic reads the file's pickle without loading it), and in `trex` for any other.
Without either set, every run uses `trex`, so an install whose one TRex environment
already holds the fork needs nothing more. A weights file that is not a checkpoint with a
pickle in it runs in `trex`. Where TRex runs never changes a run's identifier.

### SLEAP

SLEAP 1.6 brings PyTorch and Qt, so it installs on its own:

```bash
uv tool install "sleap[nn]"
```

This puts `sleap-convert` on `$PATH`, where mosaic finds it. `sleap-nn` itself need
not be on `$PATH`, because mosaic runs `sleap-nn predict` from the same environment
for every inference.
Installed into a conda environment instead, name it with
`export MOSAIC_SLEAP_CONDA_ENV=sleap`. Such an environment needs only `sleap-nn`,
because mosaic writes the analysis export with the `sleap-io` that it brings. Any
other environment with only `sleap-nn`, such as a virtual environment, is named
with `export MOSAIC_SLEAP_BIN=<env>/bin/sleap-nn`.

**Add the export extras to run a model as ONNX or TensorRT.** `export-sleap`
and `runtime="onnx"` need `sleap-nn[export]` in the same environment.
`runtime="tensorrt"` needs `sleap-nn[export-gpu,tensorrt]` and an NVIDIA GPU:

```bash
pip install "sleap-nn[export]"
pip install "sleap-nn[export-gpu,tensorrt]"
```

With sleap-nn below 0.4, install TensorRT 10. A TensorRT 11 or later is
refused. A run that lacks one of these names the extra to install before it
starts. sleap-nn marks its export experimental, and
[Faster SLEAP inference](guides/tracking/run-a-tracker.md#faster-sleap-inference)
says what to check before relying on it. mosaic builds a TensorRT engine at the
first entry that predicts. It keeps the engine in the folder that
`MOSAIC_SLEAP_ENGINE_CACHE` names, `~/.cache/mosaic/sleap-engines` unless set.

**Give it an OpenCV that decodes AV1.** SLEAP reads video through OpenCV, and the
Linux OpenCV wheel from PyPI lacks an AV1 decoder. In a conda environment, replace
it with conda-forge's headless build:

```bash
pip uninstall -y opencv-python opencv-python-headless
conda install -c conda-forge "py-opencv=*=headless*" "libopencv=*=headless*"
```

Remove the pip wheels first. conda does not remove them, and a wheel left
installed provides a second `cv2` beside conda's build. If the solve fails on
packages that the environment's history pins, such as `ffmpeg`, add `--update-all`
to the `conda install`.

That build links the conda ffmpeg beside it, which carries `libdav1d`, and
satisfies SLEAP's unpinned `opencv-python` requirement. Take the headless build.
conda-forge's default build loads conda's Qt, and SLEAP's PySide6 then fails to
import with "No Qt bindings could be found" whenever the two Qt versions differ.
`sleap-io` reads through OpenCV whenever OpenCV is importable, and a working PyAV in
the same environment does not help.

### Lightning Pose

Lightning Pose brings PyTorch, Lightning and NVIDIA DALI, and its video inference needs
a Linux CUDA GPU:

```bash
conda create -n litpose python=3.10 -y
conda activate litpose
pip install lightning-pose
export MOSAIC_LITPOSE_CONDA_ENV=litpose
```

**Hand it H.264 video.** Lightning Pose reads video through DALI's
`fn.readers.video`, which reads AV1 on no GPU. Give it an H.264 [media
variant](guides/media/preprocess.md#codec), made with `"codec": "h264"`, or media
that was not transcoded for analysis. mosaic's test before each run allows AV1
under a DALI release whose reader adds it.

### Ultralytics and POLO

These are two separate environments, and one machine can hold both. Each is built from
a directory of the repository that the pip package does not carry, so build them from a
[clone](#install-from-source). Build whichever you need:

```bash
cd src/mosaic/tracking/external/ultralytics-env
uv sync --python 3.12
export MOSAIC_ULTRALYTICS_BIN="$PWD/.venv/bin/yolo"
```

```bash
cd src/mosaic/tracking/external/polo-env
uv sync --python 3.12
export MOSAIC_POLO_BIN="$PWD/.venv/bin/yolo"
```

Pass `--python 3.12` rather than letting uv choose. The committed lock resolves on
Python 3.12 and 3.13 (`--python 3.13` works too), and an interpreter newer than
both may not resolve at all.

Set `MOSAIC_POLO_BIN` and `MOSAIC_ULTRALYTICS_BIN` explicitly rather than relying on
`$PATH`. Both environments install a `yolo` script, and a `$PATH` lookup cannot tell
them apart.

Add `--extra augment` to either `uv sync` to install `albumentations`. Ultralytics then
applies Blur, MedianBlur, ToGray and CLAHE at p=0.01 during training. Nothing records
which way a run went, so opt in deliberately.

Both tools read an entry's files themselves: the clips of a split recording, and the
chunk files of an imgstore whose chunks are video. Neither needs `export-joined` or
`export-store` for those. A store whose chunks hold images, raw arrays, or Bayer or YUV
data needs an `export-store` run first, as it does for TRex, SLEAP and Lightning Pose.
`mosaic prerequisites` prints its command before the run, and the run's error message
names it. `infer-localizer` reads a store directly, without an export.

### keypoint-MoSeq

Built the same way, from its own directory of a [clone](#install-from-source) of the
repository, since the pip package does not carry it:

```bash
cd src/mosaic/behavior/feature_library/external
uv sync --python 3.13
export MOSAIC_KPMS_LICENSE_ACCEPTED=1
```

On a Mac, run `uv sync --python 3.12` instead. The locked matplotlib has no Mac wheel
for Python 3.13 and does not compile there. The environment needs Apple silicon,
because the locked JAX has no wheel for an Intel Mac, and macOS 13 or later, because
the locked OpenCV wheel needs it.

On Linux a fit uses an NVIDIA GPU only if CUDA 12 and cuDNN are installed on the
machine. The environment includes JAX's CUDA plugin, but not those libraries. To see
which devices JAX finds, run this in the same directory:

```bash
.venv/bin/python -c "import jax; print(jax.devices())"
```

If the list has no CUDA device, a fit runs on the CPU and takes days. This is always
the case on a Mac. Use a Mac for small fits and tests.

Built in the clone that mosaic is installed from, mosaic finds the interpreter by
itself. Built anywhere else, name it:
`export MOSAIC_KPMS_PYTHON=/path/to/env/bin/python`, or, for a conda environment,
`export MOSAIC_KPMS_CONDA_ENV=kpms`.

Mosaic will not start keypoint-MoSeq until `MOSAIC_KPMS_LICENSE_ACCEPTED` is set to
exactly `1`. Harvard OTD licenses keypoint-MoSeq for non-commercial research and
academic use only, and setting the variable asserts that your use is permitted;
[`external/README.md`](https://github.com/EcodylicScience/mosaic/blob/main/src/mosaic/behavior/feature_library/external/README.md)
has the terms in full.

### VAME

Built the same way, in a separate directory of the clone:

```bash
cd src/mosaic/behavior/feature_library/external/vame-env
uv sync --python 3.12
```

Built in the clone that mosaic is installed from, mosaic finds the interpreter by
itself. Built anywhere else, name it:
`export MOSAIC_VAME_PYTHON=/path/to/env/bin/python`, or, for a conda environment,
`export MOSAIC_VAME_CONDA_ENV=vame`. On a GPU older than Turing, such as a GTX
1080 Ti, reinstall torch from the cu126 index as the
[environment's README](https://github.com/EcodylicScience/mosaic/blob/main/src/mosaic/behavior/feature_library/external/vame-env/README.md#older-gpus-need-torch-from-another-index)
describes, or run on the CPU.

VAME is licensed GPL-3.0, which does not restrict running it. Whoever conveys a
built environment conveys VAME's source under the GPL. The environment's README
and NOTICE describe the obligation.

`vame`'s `device` parameter chooses `cpu`, `cuda` or `mps` directly, or `auto`,
which tries CUDA, then MPS, then the CPU. It does not enter the run
identifier. One recipe runs under one name on a laptop and on a GPU server.
The device changes the trained model. CPU and MPS fits differ materially from
each other and from a GPU fit. Only training on the CPU is bit-reproducible.
Two CPU fits of one recipe give identical models. The model bundle and the run
log record the device that ran.

### lmt-analysis

[lmt-analysis](https://github.com/fdechaumont/lmt-analysis) rebuilds the events of a
Live Mouse Tracker database. Mosaic runs it on a copy, and the `rebuild-lmt-events` op
needs it. Build its environment in the `lmt-env` directory of a
[clone](#install-from-source), then clone lmt-analysis beside it:

```bash
cd src/mosaic/tracking/external/lmt-env
uv sync --python 3.12
git clone https://github.com/fdechaumont/lmt-analysis.git lmt-analysis
git -C lmt-analysis checkout 3ac90ec842b38e945a5d226dd2486880afbd766d
```

Pass that commit to the op as `lmt_analysis_commit`. The op refuses a checkout at
another commit and a checkout with a modified tracked file. The
[import guide](guides/tracking/import.md#rebuild-the-events-with-lmt-analysis) describes
the op and [rebuilding by hand](guides/tracking/import.md#rebuild-by-hand).

Built in the clone that mosaic is installed from, mosaic finds the interpreter and the
checkout by itself. Built anywhere else, name them:
`export MOSAIC_LMT_PYTHON=/path/to/env/bin/python`, or, for a conda environment,
`export MOSAIC_LMT_CONDA_ENV=lmt`, and
`export MOSAIC_LMT_ANALYSIS_DIR=/path/to/lmt-analysis`.

lmt-analysis is licensed GPL-3.0, which does not restrict running it. Whoever conveys a
built environment conveys lmt-analysis's source under the GPL. The environment's
[README](https://github.com/EcodylicScience/mosaic/blob/main/src/mosaic/tracking/external/lmt-env/README.md)
and NOTICE describe the obligation.

### FERAL

FERAL runs inside mosaic's own process, but install it in an environment of its own:
FERAL pins exact dependency versions, and installing `[feral]` beside a normal mosaic
environment downgrades several packages in it. Build a second environment holding
mosaic and `[feral]`, and point it at the same datasets.

Third-party licenses, and what mosaic does about each, are recorded in
[NOTICE](https://github.com/EcodylicScience/mosaic/blob/main/NOTICE).

## Settings for raw track and label files

Two environment variables govern the raw files that `convert-tracks` and
`convert-labels` read. The [import guide](guides/tracking/import.md#files-mosaic-will-not-unpickle)
says what mosaic refuses.

| Variable | Does |
| -------- | ---- |
| `MOSAIC_TRUST_PICKLED_FILES` | Set to exactly `1` to load formats that can only be read by unpickling: CalMS21 `.npy` and BORIS `.pkl`. It also lets a DeepLabCut `.h5` of an unrecognized layout load through pandas. Unset, mosaic refuses those files and names the safe form. Unpickling can run code in the file, so set it only for files you trust, and never on a deployment that accepts uploads |
| `MOSAIC_RAW_ARRAY_LIMIT_BYTES` | The most array data one raw file may declare, in bytes. The default is 2 GiB (`2147483648`). A value that is not an integer raises an error naming the variable |

## Stock weights without network access

A training run that names a stock base model makes its library download the weights.
A machine without network access cannot, so the run fails. `MOSAIC_PRETRAINED_DIR`
names a folder that holds the weights, and mosaic reads them from there.

| Variable | Does |
| -------- | ---- |
| `MOSAIC_PRETRAINED_DIR` | A folder of stock weights, laid out as below. `train-pose` and `train-points` read a bare Ultralytics `.pt` name such as `yolo11l-pose.pt` from `ultralytics/`. `train-sleap` and `train-litpose` start from the ImageNet or animal-pose checkpoint of their backbone, which mosaic links into each tool's torch home from `torch/hub/checkpoints/`. mosaic reads the folder and never writes to it, so it may be mounted read-only. Unset, the libraries download as before |

```text
$MOSAIC_PRETRAINED_DIR/
  ultralytics/<asset name>                      yolo11l-pose.pt, yolo26n.pt, ...
  torch/hub/checkpoints/<checkpoint file name>  convnext_tiny-983f1562.pth, ...
```

`ultralytics/` holds Ultralytics release assets under their release names.
`torch/hub/checkpoints/` holds torch.hub checkpoints under the file name of their
download URL, the layout of `<TORCH_HOME>/hub/checkpoints/`. Other files in the folder
are ignored.

With the variable set, a stock name or checkpoint that the folder lacks fails before
the tool starts, also where the network is reachable:

```text
train-pose names the stock weights yolo11l-pose.pt, and
/opt/mosaic/pretrained/ultralytics/yolo11l-pose.pt
(MOSAIC_PRETRAINED_DIR=/opt/mosaic/pretrained) does not exist. Add the file there,
unset MOSAIC_PRETRAINED_DIR to let Ultralytics download it, or pass model as a path to
weights.
```

`mosaic run --json` reports that failure with the error kind `unavailable`. A
`train-sleap` run checks the checkpoint of the backbone it ends up with, after every
override, and a `train-litpose` run checks the two animal backbones
(`resnet50_animal_ap10k` and `resnet50_animal_apose`). A backbone outside those tables
downloads, or fails with its library's own error where there is no network. A run's
identifier does not depend on the variable.

## Docker images

The `mosaic-compute` images hold mosaic with its tools already installed, for
running `mosaic run` under a job queue, on Kubernetes or with `docker run`. They
are published to an authenticated registry,
`ccu-k8s.inf.uni-konstanz.de:32250/jacob.davidson/mosaic-compute`, so run
`docker login` for it first.

| Image | Holds | Use it on |
| ----- | ----- | --------- |
| `cpu` | mosaic with the `faiss`, `movement` and `mcp` extras, and a PyAV that links an LGPL ffmpeg (`movement` also brings imageio-ffmpeg's GPL ffmpeg binary) | machines without a GPU |
| `gpu-cu130` | `cpu`, plus PyTorch, the `deep-learning` and `lightning-action` extras, and the TRex, SLEAP, Lightning Pose, Ultralytics, POLO, VAME and HiDRA environments | Turing and newer GPUs (compute capability 7.5 or higher) with NVIDIA driver 580 or newer |
| `gpu-cu126` | the same, with PyTorch's CUDA 12.6 build | Pascal and Volta GPUs, such as a GTX 1080 Ti or a V100, or a driver older than 580 |

Each tool's locator variable is set in the gpu images, so `mosaic track` and the
tool ops find their tools without configuration. keypoint-MoSeq and FERAL are not in
any image.

**Tags.** `cpu-<version>`, `gpu-cu130-<version>` and `gpu-cu126-<version>` name one
build of a mosaic release and never move. A rebuild of the same release gets `-r2`,
`-r3`. `cpu`, `gpu-cu130` and `gpu-cu126` move to each new release, and `gpu` follows
`gpu-cu130`. For a deployment, pin the digest rather than a tag
(`mosaic-compute@sha256:<digest>`): a tag can move under a running stack, and the
digest is the image that was tested.

**Running them.**

- The images run as any user id on a read-only root filesystem. The default is
  `1000:1000`. Run them as the owner of your data (`--user "$(id -u):$(id -g)"`), so
  that every process writing a dataset has the same uid.
- Everything a process writes outside the dataset goes under `HOME=/tmp`, so give the
  container a writable `/tmp`.
- Model weights are not in the images. Mount them, and point mosaic at them: stock
  pose-training weights with
  [`MOSAIC_PRETRAINED_DIR`](#stock-weights-without-network-access), and HiDRA's with
  `MOSAIC_HIDRA_MODELS_ROOT`.
- The gpu images do not yet include `sleap-nn[export-gpu,tensorrt]`, so a `sleap` run in
  them cannot use `runtime="tensorrt"`. In an environment that has them, an engine is
  cached under `HOME=/tmp`, and each container then builds a separate engine. Mount a
  folder and set `MOSAIC_SLEAP_ENGINE_CACHE` to it for the containers to share engines.
- The images show no windows: mosaic uses `opencv-python-headless`, and `show_window`
  defaults to `False`.
- Docker's default 64 MB `/dev/shm` is too small for PyTorch data-loader workers, and a
  training job fails with a bus error. Pass `--shm-size=8g`.
- Give a container a stable host name (`--hostname`), as
  [the pipeline guide](guides/pipelines/run-and-see-what-ran.md) explains.

```bash
docker run --rm --gpus device=0 --shm-size=8g --user "$(id -u):$(id -g)" --read-only --tmpfs /tmp \
    --hostname worker1 -v /data/myproject:/data/myproject \
    ccu-k8s.inf.uni-konstanz.de:32250/jacob.davidson/mosaic-compute@sha256:<digest> \
    mosaic run --json ...
```

`/opt/mosaic/licenses/` in each image lists every component it holds, with its
license and, for each GPL and AGPL one, where its source is.

## Platform support

mosaic runs natively on **macOS** and **Linux**. On **Windows** the core analysis
pipeline runs natively, but several capabilities depend on components with no
native-Windows build and need **WSL2**:

| Capability                                                        | Native Windows          | WSL2 / Linux | macOS |
| ----------------------------------------------------------------- | ----------------------- | ------------ | ----- |
| Core analysis (indexing, tracks, features, clustering, ARHMM, XGBoost, visualization) | Yes | Yes | Yes |
| keypoint-MoSeq (`kpms`)                                           | Untested                | Yes; a fit without an NVIDIA GPU takes days | Apple silicon, macOS 13+; a fit takes days |
| VAME (`vame`)                                                     | Untested, CPU only from PyPI | Yes     | Apple silicon, macOS 14+ |
| FERAL (`feral`) -- `decord`                                       | Untested                | Yes          | Yes   |
| GPU kNN (`faiss`, `faiss-gpu`)                                    | No (`faiss-cpu` works)  | Yes          | n/a   |
| GPU k-means (`global-kmeans` with `device: cuda`, cuML)           | No                      | Yes          | n/a   |
| imgstore recordings (reading is native)                           | Partial                 | Yes          | Yes   |
| TRex tracking and pose-model training                             | Partial                 | Yes          | Yes   |

For any **No**, **Partial** or **Untested** capability, install **WSL2** (`wsl --install`
in an admin PowerShell) and follow the Linux setup above inside Ubuntu. Under WSL, keep
the repository and your datasets under home (`~/`) rather than `/mnt/c`.
