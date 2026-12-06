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

SIDECAR_REMEDY: Final = "Make an export with the export-sleap op, which writes it."
"""What to do about an export directory that has no sidecar."""
