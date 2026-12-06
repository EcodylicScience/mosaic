"""The files of a SLEAP export directory, named once.

A leaf module that imports only the standard library, because two layers read the
names. The model kind of an export (``MODEL_KINDS`` in ``tracking/model_refs.py``)
lists the files it resolves, and ``export-sleap`` and the export runner
(``tracking/sleap/exports.py``) write and check them. Neither can import the
other: the SLEAP package imports the model references, and the references
import nothing from it.
"""

from __future__ import annotations

from typing import Final

ONNX_MODEL_FILENAME: Final = "model.onnx"
"""The graph that sleap-nn writes into an export directory."""

EXPORT_METADATA_FILENAME: Final = "export_metadata.json"
"""The metadata that sleap-nn writes into an export directory."""

MOSAIC_EXPORT_FILENAME: Final = "mosaic_export.json"
"""The sidecar that ``export-sleap`` writes into an export directory."""

TRAINING_CONFIG_FILENAMES: Final = ("training_config.yaml", "training_config.json")
"""The training config of a SLEAP model, in the order a reader tries them.

A model directory holds one, and ``sleap-nn export`` copies it into the export
directory, with ``_centroid`` or ``_centered_instance`` before the suffix for each
model of a top-down pair.
"""

SIDECAR_REMEDY: Final = "Make an export with the export-sleap op, which writes it."
"""What to do about an export directory that has no sidecar."""
