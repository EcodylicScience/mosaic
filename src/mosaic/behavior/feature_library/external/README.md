# The keypoint-MoSeq environment

The `kpms` feature drives [keypoint-MoSeq](https://github.com/dattalab/keypoint-moseq)
in a separate Python environment. mosaic does not install it, does not import
it, and never ships it. This directory holds the environment's definition
(`pyproject.toml`, `uv.lock`) and the program that mosaic starts in it and
drives over its standard input and output (`kpms_server.py`, with
`kpms_protocol.py` and `runner_wire.py` beside it). You build the environment
yourself, once. VAME's program, `vame_runner.py` in this directory, runs in the
environment that [`vame-env/`](vame-env/README.md) defines.

## Before you install: the license

> **keypoint-MoSeq is licensed by the Harvard University Office of Technology
> Development for non-commercial research and academic use only. Commercial use
> is expressly prohibited.**

Harvard's definition of commercial use reaches:

- use in fee-for-service arrangements;
- use by core facilities or laboratories providing research services to, or in
  collaboration with, for-profit third parties for a fee;
- use in industry-sponsored or collaborative research projects where any
  commercial rights are granted to the sponsor or collaborator.

This is not a copyleft license, so no paid exception cures it. It restricts who
may run the software and for what purpose. Read the terms in full before you
install: <https://github.com/dattalab/keypoint-moseq/blob/main/LICENSE.md>

If your use is not permitted, the `arhmm` feature fits a comparable
autoregressive hidden Markov model in mosaic's own code and carries no such
restriction.

Mosaic's [NOTICE](../../../../../NOTICE) records the wider picture, including
why this environment is separate at all.

## Install

From the repository root, on Linux:

```bash
cd src/mosaic/behavior/feature_library/external
uv sync --python 3.13
```

On a Mac:

```bash
cd src/mosaic/behavior/feature_library/external
uv sync --python 3.12
```

The Mac command names Python 3.12 because the locked matplotlib 3.8.4 has no Mac
wheel for Python 3.13 and does not compile there. The Mac needs Apple silicon,
because the locked JAX has no wheel for an Intel Mac, and macOS 13 or later, because
the locked OpenCV wheel needs it.

On Linux a fit uses an NVIDIA GPU only if CUDA 12 and cuDNN are installed on the
machine. The lock includes JAX's CUDA plugin, which is not published for a Mac, but
not those libraries. To see which devices JAX finds, run this in the same directory:

```bash
.venv/bin/python -c "import jax; print(jax.devices())"
```

If the list has no CUDA device, a fit runs on the CPU and takes days. This is always
the case on a Mac. Use a Mac for small fits and tests.

The build works from a source checkout only. This directory is excluded from
the uv workspace, and its non-Python files are not part of the installed wheel.

`uv sync` installs the versions in `uv.lock`. It rewrites that file only when the
file no longer matches `pyproject.toml`.

## Confirm the license terms are met

`KpmsFeature` will not start the program until you say the terms apply to
your use:

```bash
export MOSAIC_KPMS_LICENSE_ACCEPTED=1
```

Exactly `1`, and nothing else, is accepted. Setting it is an assertion that
your use of keypoint-MoSeq is permitted under Harvard's terms.

## Use an environment you already have

If keypoint-moseq is installed somewhere else, point mosaic at that
interpreter instead of building this one, either as a conda environment:

```bash
export MOSAIC_KPMS_CONDA_ENV=kpms
```

or as a direct path:

```bash
export MOSAIC_KPMS_PYTHON=/path/to/env/bin/python
```

Such an environment needs Python 3.10 or later, and the runner program needs
pydantic 2.5 or later in it.

Resolution takes the first match among the feature's `kpms_python` parameter,
`MOSAIC_KPMS_CONDA_ENV`, `MOSAIC_KPMS_PYTHON` and `.venv/bin/python` here, in
that order. The resolved path is excluded from the run identity hash. Moving
between machines then does not recompute a fitted model.

## Check it works

```bash
pytest -m slow tests/behavior/feature_library/test_kpms_integration.py
```

These tests skip unless both an interpreter resolves and the acceptance is set,
so a skip is the answer to "which precondition is missing" rather than a
failure.
