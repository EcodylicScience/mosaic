"""The declared identity of mosaic's SLEAP integration.

A light module, because both users need it at *module* scope and one of them
must stay import-light: ``SleapOp`` defers every SLEAP import into ``run()`` so
registering the op does not drag in the subprocess machinery, and reading a
version constant must not undo that. Its only runtime import is the stdlib-only
:mod:`mosaic.tracking.common.release`, and it imports the probe's response type
for annotations alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from mosaic.tracking.common.release import release_numbers

if TYPE_CHECKING:
    from mosaic.tracking.sleap.probe import SleapProbeResponse

SLEAP_KIND: Final = "sleap"

TRAIN_SLEAP_KIND: str = "train-sleap"
"""The op kind that *produces* the models this integration tracks with.

Here rather than beside ``TrainSleapOp`` because both halves of "train here,
track with it there" need it, and the tracker cannot reach the op module without
dragging the whole op-registration machinery into its import path.

A model reference resolves against ``models/<kind>/index.csv``, and the kind that
names that index is the one that *wrote* the row -- the training op's, never the
tracker's. ``MODEL_KINDS`` already declares ``train-sleap``, so passing it still
selects SLEAP's artifact shape; the two names answer different questions, which
is exactly what ``spec_for`` is written to keep apart.
"""

EXPORT_SLEAP_KIND: Final = "export-sleap"
"""The op kind that stores a SLEAP model as ONNX.

Here for the reason :data:`TRAIN_SLEAP_KIND` is: the model references name it as
the kind whose index a registered export resolves against, and they cannot import
the op module.
"""

PREPARE_EMBEDDING_DATA_KIND: Final = "prepare-embedding-data"
"""The op kind that cuts embedding training labels from a sleap tracker run.

train-sleap reads it off a labels run id to choose the embedding objective, so
it is here, beside the kinds that op already reads.
"""

SLEAP_VERSION: Final = "1.7"
"""The declared compatibility version of the SLEAP integration.

Named for the SLEAP release line this integration targets, so
``tracks/sleap.1.7-<digest>/`` reads legibly against the SLEAP version a human
knows. It is still the *integration's* number, **declared, never detected**: it
is not read from the installed ``sleap-nn``. Deriving it from the installed
tool would invalidate every tracks variant on every upstream patch release for
bit-identical output. Bump it by hand when the integration's *output semantics*
change -- typically at an upstream major/minor release, or when the settings
this integration builds stop meaning what they meant. What the installed SLEAP
reports is provenance, recorded on the index row / variant ``observed``, and
never part of identity.

``1.7`` moved every inference from sleap-nn's legacy ``track`` verb to ``predict``,
with ``--integral_refinement integral`` pinned against the ``auto`` default of
sleap-nn 0.4. The two verbs differ in defaults and in which models they accept,
so the variants of ``1.6`` are not the variants of ``1.7``.

``SleapOp.version`` and the standalone ``run_sleap`` both read this, so the two
entry points cannot drift into naming one run two ways.
"""

SLEAP_NN_EMBEDDING_MIN: Final = "0.3.5"
"""The oldest sleap-nn release that trains and predicts with an embedding model.

0.3.4 shipped the model type, and 0.3.5 is the oldest release measured with an
embedding model.
The installed release is provenance and enters no identifier.
"""

SLEAP_NN_BELOW: Final = "0.4.0"
"""The first sleap-nn release that ``train-sleap`` and ``export-sleap`` refuse.

0.4 changes training and export results without a switch: the single-device
sample order, the warmup, the validation frames of a centroid model and the
traced graph of an export. No document makes a 0.4 training reproduce a 0.3.5
one, and an unchanged run id over a different model cannot be detected, so
their identities cover the releases below this one.
"""


def require_sleap_nn_at_least(probe: SleapProbeResponse, minimum: str) -> None:
    """Refuse a sleap-nn release older than *minimum*.

    Compares the leading release numbers. A pre-release of *minimum* such as
    ``0.3.5rc1`` is accepted.

    Args:
        probe: The probe of the SLEAP environment.
        minimum: The oldest acceptable release, such as
            :data:`SLEAP_NN_EMBEDDING_MIN`.

    Raises:
        ValueError: The installed release is older than *minimum*, or names no
            release. The message names both versions.
    """
    installed = probe.sleap_nn_version
    if release_numbers(installed) >= release_numbers(minimum):
        return
    message = (
        f"The SLEAP environment has sleap-nn {installed!r}, and this needs "
        f"{minimum} or later. Install a later release in the environment that "
        "MOSAIC_SLEAP_CONDA_ENV or MOSAIC_SLEAP_BIN names."
    )
    raise ValueError(message)


def require_sleap_nn_below(probe: SleapProbeResponse, maximum: str) -> None:
    """Refuse a sleap-nn release from *maximum* on.

    Compares the leading release numbers, which read a pre-release as its
    release: ``0.4.0a2`` is ``(0, 4, 0)`` and is refused under ``"0.4.0"``,
    with its release and every later one.

    Args:
        probe: The probe of the SLEAP environment.
        maximum: The first refused release, such as :data:`SLEAP_NN_BELOW`.

    Raises:
        ValueError: The installed release is *maximum* or later, or names no
            release. The message names both versions.
    """
    installed = probe.sleap_nn_version
    numbers = release_numbers(installed)
    if numbers and numbers < release_numbers(maximum):
        return
    message = (
        f"The SLEAP environment has sleap-nn {installed!r}, and this needs a "
        f"release below {maximum}, a pre-release of {maximum} included: later "
        "releases change training and export results without a switch. Point "
        "MOSAIC_SLEAP_CONDA_ENV or MOSAIC_SLEAP_BIN at an environment with an "
        f"earlier release, such as {SLEAP_NN_EMBEDDING_MIN}."
    )
    raise ValueError(message)
