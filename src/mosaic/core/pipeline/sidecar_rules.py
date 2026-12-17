"""The rules that name and rebuild each kind of sidecar a generation holds.

A writer that repairs or replays a generation rebuilds a sidecar from the records
that name it, so it is given the rule of every kind of record that names one.
:data:`SIDECAR_RULES` is that set for the index writers and the commit. The rules
live in the modules of the kinds (``run_params_sidecar``, ``variant_sidecar``) and
this module, which imports both, is the one place that lists them.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Final

from .generations import SidecarRules
from .rows_file import FeatureParams, VariantCorrection, VariantParams
from .run_params_sidecar import FEATURE_PARAMS_RULE
from .variant_sidecar import VARIANT_CORRECTION_RULE, VARIANT_PARAMS_RULE

__all__ = ["SIDECAR_RULES"]

SIDECAR_RULES: Final[SidecarRules] = MappingProxyType(
    {
        FeatureParams: FEATURE_PARAMS_RULE,
        VariantParams: VARIANT_PARAMS_RULE,
        VariantCorrection: VARIANT_CORRECTION_RULE,
    }
)
"""The rule of each kind of record that names a ``params.json``."""
