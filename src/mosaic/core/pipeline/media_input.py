"""Declare the ``media`` and ``camera`` parameters that every consumer of media shares.

A tracker or an inference op reads an entry's original recording from
``media_raw`` unless ``media`` names a media variant, the run identifier of a
``preprocess`` run. Then it reads that derived video instead, and its tracks are
mapped back into the entry's own pixels and frames.

An entry that holds several cameras is read at one of them, the camera that
``camera`` names. With ``camera`` empty a run reads an entry's only camera and
fails an entry of several alone (:mod:`mosaic.core.pipeline.entry_cameras`).

A variant is already cut to a frame range by its ``trim`` and ``decimate`` steps,
while every frame number that a user types on a consumer is a source frame. A tool
applies a consumer's frame window to the frames that it reads, which for a variant
are variant frames. :class:`MediaInputParams` therefore refuses the combination.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, ClassVar, Self

from pydantic import field_validator, model_validator

from mosaic.core.entry import validate_entry_name
from mosaic.core.narrowing import is_str_mapping
from mosaic.core.params import IDENTITY_TERM, Declared, Params, has_fields
from mosaic.core.pipeline.op_identity import parse_op_run_id
from mosaic.core.pipeline.preprocess_layout import PREPROCESS_KIND

__all__ = ["MediaInputParams", "media_identity_terms"]

_MEDIA_DESCRIPTION = (
    "The run id of a preprocess media variant to read in place of the entry's "
    "original media. The tool reads that derived video, and its tracks are "
    "published in the entry's own pixels and frames. Empty reads the original "
    "recording from media_raw. A frame window cannot be combined with it. The "
    "variant's trim and decimate steps set the range."
)
_CAMERA_DESCRIPTION = (
    "The camera to read of each entry, as the media index's camera cell names it: "
    "a recorder's serial, a capture of the entry pattern, or an assigned name. "
    "Empty reads an entry's only camera, whatever its name, and fails an entry of "
    "several cameras alone, naming them. A named camera fails alone each entry "
    "that the run's scope names and that lacks it, and an unscoped run leaves "
    "such entries out. The camera is part of the run's name, so two cameras are "
    "two runs and two tracks variants."
)


class MediaInputParams(Params):
    """Declare ``media`` and ``camera`` for every op that reads an entry's media.

    ``media`` and ``camera`` are ``IDENTITY_TERM``, and ``identity_dump()`` omits
    them. Each consumer adds :func:`media_identity_terms` to the payload that it
    mints from. A term is absent when its field is empty. Every identifier minted
    before the fields existed is unchanged.

    A subclass declares the fields and tool settings that select frames, and the
    op kind that a refusal names.
    """

    media: Annotated[
        str,
        IDENTITY_TERM,
        Declared(_MEDIA_DESCRIPTION, descriptive_name="Preprocessed video to read"),
    ] = ""
    camera: Annotated[
        str,
        IDENTITY_TERM,
        Declared(_CAMERA_DESCRIPTION, descriptive_name="Camera name"),
    ] = ""

    window_fields: ClassVar[tuple[str, ...]] = ()
    """The fields that select the frames that the op reads."""

    extra_settings_window_keys: ClassVar[dict[str, tuple[str, ...]]] = {}
    """Per pass-through settings field, the tool settings that select frames."""

    op_kind: ClassVar[str] = ""
    """The op these parameters belong to, named in a refusal."""

    @property
    def frame_window(self) -> tuple[str, ...]:
        """Name every setting that narrows the frames the op reads, in declared order.

        A field counts as set when it differs from its default. Restating a
        default does not narrow anything. A settings key counts as set when its
        value is not null. The tools read null as the setting left unset. Each
        name is spelled as a refusal spells it. Empty when the op reads every
        frame. A window or settings field that the class does not declare is
        passed over.
        """
        names = (*self.window_fields, *self.extra_settings_window_keys)
        return type(self).frame_window_of(
            {name: getattr(self, name) for name in names if has_fields(self, name)}
        )

    @classmethod
    def frame_window_of(cls, values: Mapping[str, object]) -> tuple[str, ...]:
        """Name every setting in *values* that narrows the frames the op reads.

        The rule of :attr:`frame_window`, applied to parameter values by name, as
        a run recorded them. A field absent from *values* is at its default. A
        recorded value is compared with the default as it is, and every window
        field's default is null or a number, which a record spells as the field
        holds it. A window field that the class does not declare is passed over.
        """
        fields = cls.model_fields
        named: list[str] = []
        for name in cls.window_fields:
            info = fields.get(name)
            if info is None:
                continue
            default: object = info.get_default(call_default_factory=True)
            if values.get(name, default) != default:
                named.append(f"`{name}`")
        for settings_field, keys in cls.extra_settings_window_keys.items():
            settings = values.get(settings_field)
            if not is_str_mapping(settings):
                continue
            named.extend(
                f"`{key}` in `{settings_field}`"
                for key in keys
                if settings.get(key) is not None
            )
        return tuple(named)

    @field_validator("camera", check_fields=False)
    @classmethod
    def _camera_is_one_path_component(cls, value: str) -> str:
        """Refuse a camera that is not one path component, as an entry name is."""
        return validate_entry_name(value, "camera")

    @model_validator(mode="after")
    def _refuse_a_frame_window_on_derived_media(self) -> Self:
        """Refuse a frame window (:attr:`frame_window`) when ``media`` names a variant.

        The refusal names the variant only when ``media`` is a preprocess run
        identifier. A recipe step that refers to another step's variant is checked
        with a stand-in identifier in place of a preprocess run id. The refusal
        then describes ``media`` as the output of a preprocess step.

        A subclass without ``media`` names no variant. A control plane that sets
        ``media`` itself removes the field from the model that it exposes.
        """
        if not has_fields(self, "media") or not self.media:
            return self
        offending = self.frame_window
        if not offending:
            return self
        parsed = parse_op_run_id(self.media)
        named = (
            f"{self.media}, which is derived media"
            if parsed is not None and parsed.kind == PREPROCESS_KIND
            else f"derived media (the output of a {PREPROCESS_KIND} step)"
        )
        refused = (
            f"{self.op_kind}: {', '.join(offending)} cannot be combined with "
            f"`media`. `media` names {named}: a video already cut to its frame "
            f"range. Put the range in that variant with a `trim` or `decimate` "
            f"step, or leave `media` empty to read the original recording from "
            f"`media_raw` with this frame range."
        )
        raise ValueError(refused)


def media_identity_terms(params: MediaInputParams) -> dict[str, str]:
    """Return the identity terms that ``media`` and ``camera`` contribute to a run id.

    Args:
        params: A consumer's parameters.

    Returns:
        ``{"media": params.media}`` when a variant is named, and
        ``{"camera": params.camera}`` when a camera is. An empty field adds no
        term, so an empty dict when neither is set.
    """
    terms: dict[str, str] = {}
    if params.media:
        terms["media"] = params.media
    if params.camera:
        terms["camera"] = params.camera
    return terms
