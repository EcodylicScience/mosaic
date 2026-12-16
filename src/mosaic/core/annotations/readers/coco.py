"""Reading COCO Keypoints into the canonical representation.

COCO is the closest of the three sources to what mosaic wants: it already has an
instance axis, per-keypoint visibility on the same nought-to-two scale, and an
optional per-instance box. So this reader mostly renames things, which is why
COCO's visibility scale was chosen as the canonical one.

**Parsed into models rather than indexed as dictionaries.** A JSON file is
untyped at the boundary and something has to narrow it; doing that with casts
moves the risk rather than removing it, and a malformed file then fails somewhere
downstream with a ``KeyError`` naming a field the user never heard of. Declaring
the shape means the failure happens here, says which field, and the rest of the
module is ordinary typed code.

Three things it does not pass through unchanged:

**An unlabelled keypoint arrives as literal ``(0, 0, 0)``.** Keeping those
coordinates would drag an instance's box corner to the image origin, so
visibility zero becomes NaN here rather than a position at the top left. That
distinction is the reason the representation has one.

**Category selection is a filter, not a merge.** A COCO file may describe several
categories with different keypoint layouts, and one set has one schema.

**A keypoint subset renumbers the skeleton**, because dropping names without
remapping edges leaves them naming positions that no longer exist.
"""

from __future__ import annotations

import json
import warnings
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, cast, get_args

from pydantic import BaseModel, BeforeValidator, Field, TypeAdapter

from mosaic.core.annotations.model import (
    AnnotationFrame,
    AnnotationObject,
    AnnotationSet,
    Bbox,
    Keypoint,
    KeypointSchema,
    Visibility,
)

__all__ = ["IdentityKey", "read_coco_keypoints"]

IdentityKey = Literal[
    "track_id", "attributes.track_id", "attributes.object_id", "instance_id"
]
"""Where in a COCO annotation a producer keeps an instance's identity.

``track_id`` is where mosaic's own writer puts it. ``attributes.track_id`` is
CVAT's, ``attributes.object_id`` is sleap-io's, and ``instance_id`` is the last
key sleap-io tries.
"""

_IDENTITY_KEYS: tuple[IdentityKey, ...] = get_args(IdentityKey)


def _as_track_id(value: object) -> object:
    """Accept the two spellings of "no identity" and the common integer one.

    A track id is a name, not a number, so the representation holds a ``str``.
    But a COCO producer numbering instances writes ``7`` and one marking an
    untracked instance writes ``null``, and a bare ``str`` field rejects both --
    which would stop a file parsing that parsed before this key was read at all.
    That is a worse outcome than losing the identity, so those two are narrowed
    here and everything else is left to fail with pydantic's own message.
    """
    if value is None:
        return ""
    # ``bool`` is an ``int``; a boolean track id is malformed, not a number.
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return value


def _as_mapping(value: object) -> object:
    """Treat an ``attributes`` that is not an object as absent.

    The key is read only for identity, so a file that carried it as something
    else parsed before and must keep parsing.
    """
    return cast("dict[str, object]", value) if isinstance(value, dict) else None


class _Category(BaseModel):
    """The subset of a COCO category this reader needs."""

    id: int = 0
    name: str = "animal"
    keypoints: list[str] = Field(default_factory=list)
    skeleton: list[list[int]] = Field(default_factory=list)


class _Image(BaseModel):
    id: int = 0
    file_name: str = ""
    width: int = 0
    height: int = 0
    # Not part of base COCO: the COCO Camera Traps names for the recording a
    # frame came from and its position in it. Absent from most foreign files,
    # where they read as the representation's own "unknown". mosaic's writer
    # emits them when a frame carries them, because a split that keeps one
    # recording's frames together needs to know which recording a frame came
    # from, and the file name is the only other place that survives -- a
    # convention, not a fact.
    seq_id: str = ""
    frame_num: int = -1


class _Annotation(BaseModel):
    id: int = 0
    image_id: int = 0
    category_id: int = 0
    keypoints: list[float] = Field(default_factory=list)
    bbox: list[float] = Field(default_factory=list)
    # One key per read, named by the caller. Producers disagree on where the
    # identity goes -- mosaic and sleap-io's fallback at top level, CVAT in
    # ``attributes.track_id``, sleap-io in ``attributes.object_id`` -- and reading
    # several in a fixed order would make mosaic pick a winner when a file
    # carries two, and move the identity, on a round trip, to the one key the
    # writer emits. The caller that knows the source names the key; a read whose
    # named key is empty while another known key carries identity warns instead
    # of dropping it silently. Presence is tested on the key, never on
    # truthiness: CVAT numbers tracks from 0, and an ``or`` chain would lose the
    # first one.
    #
    # Which key is read is the caller's choice (``identity_key``): the model
    # keeps each candidate raw, and the reader narrows only the one named.
    track_id: object = None
    instance_id: object = None
    attributes: Annotated[dict[str, object] | None, BeforeValidator(_as_mapping)] = None

    def raw_identity(self, key: IdentityKey) -> object:
        """The value under ``key`` as the file wrote it, ``None`` when absent."""
        if key == "track_id":
            return self.track_id
        if key == "instance_id":
            return self.instance_id
        if self.attributes is None:
            return None
        return self.attributes.get(key.removeprefix("attributes."))


class _CocoFile(BaseModel):
    """Only what a keypoint reader reads; COCO's other sections are ignored."""

    images: list[_Image] = Field(default_factory=list)
    annotations: list[_Annotation] = Field(default_factory=list)
    categories: list[_Category] = Field(default_factory=list)


def _visibility(flag: float) -> Visibility:
    """COCO's flag, narrowed to the three values the representation allows."""
    value = int(flag)
    if value <= 0:
        return 0
    return 1 if value == 1 else 2


def read_coco_keypoints(
    coco_json_path: str | Path,
    images_dir: str | Path,
    *,
    category_name: str | None = None,
    keypoint_indices: Sequence[int] | None = None,
    identity_key: IdentityKey = "track_id",
) -> AnnotationSet:
    """Read a COCO Keypoints file as one annotation set.

    Args:
        coco_json_path: The COCO JSON.
        images_dir: What ``file_name`` values are relative to.
        category_name: Which category to read. Defaults to the first declared,
            which is right for the single-category files this mostly meets and
            wrong for anything else, so a file with several should say.
        keypoint_indices: Read only these keypoints, renumbering the skeleton.
        identity_key: Where the file keeps an instance's identity: ``"track_id"``
            (mosaic's own files), ``"attributes.track_id"`` (CVAT),
            ``"attributes.object_id"`` (sleap-io) or ``"instance_id"``. An
            integer, zero included, reads as its decimal string. When the named
            key is empty on an instance while another of these keys carries a
            value, a ``UserWarning`` names that key once for the file.

    Returns:
        Every image in the file, annotated or not. An image with no instances is
        a real state -- looked at, nothing present -- and the caller decides what
        it means.

    Raises:
        ValueError: The file declares no categories, or names one that is absent,
            or ``identity_key`` is not one of the four above.
    """
    if identity_key not in _IDENTITY_KEYS:
        raise ValueError(
            f"identity_key must be one of {list(_IDENTITY_KEYS)}, got {identity_key!r}"
        )
    coco_json_path = Path(coco_json_path)
    coco = _CocoFile.model_validate(json.loads(coco_json_path.read_text()))

    if not coco.categories:
        raise ValueError(f"{coco_json_path.name} declares no categories")
    if category_name is None:
        category = coco.categories[0]
    else:
        matches = [c for c in coco.categories if c.name == category_name]
        if not matches:
            available = sorted(c.name for c in coco.categories)
            raise ValueError(
                f"Category {category_name!r} not found in {coco_json_path.name}. "
                f"Available: {available}"
            )
        category = matches[0]

    # COCO indexes skeleton endpoints from one; this representation indexes
    # from zero. Read straight through, a two-edge skeleton on three keypoints
    # names node 3, which does not exist -- and nothing downstream checks, so
    # the dangling edge simply travelled.
    schema = KeypointSchema(
        names=tuple(category.keypoints),
        skeleton=tuple(
            (edge[0] - 1, edge[1] - 1)
            for edge in category.skeleton
            if len(edge) >= 2 and edge[0] >= 1 and edge[1] >= 1
        ),
    )
    selected = (
        list(keypoint_indices)
        if keypoint_indices is not None
        else list(range(len(category.keypoints)))
    )
    if keypoint_indices is not None:
        schema = schema.subset(selected)

    by_image: dict[int, list[_Annotation]] = defaultdict(list)
    for annotation in coco.annotations:
        if annotation.category_id == category.id:
            by_image[annotation.image_id].append(annotation)

    _warn_about_unread_identity(
        [a for annotations in by_image.values() for a in annotations],
        identity_key,
        coco_json_path.name,
    )

    frames = tuple(
        AnnotationFrame(
            image_path=Path(image.file_name),
            width=image.width,
            height=image.height,
            objects=tuple(
                _read_object(annotation, selected, category.name, identity_key)
                for annotation in by_image.get(image.id, [])
            ),
            video=image.seq_id,
            frame_index=image.frame_num,
        )
        for image in coco.images
    )

    return AnnotationSet(
        schema=schema,
        frames=frames,
        categories=(category.name,),
        image_root=Path(images_dir),
        source_format="coco",
    )


_TRACK_ID = TypeAdapter(Annotated[str, BeforeValidator(_as_track_id)])


def _identity(annotation: _Annotation, key: IdentityKey) -> str:
    """The identity under ``key``; ``""`` when absent or null."""
    raw = annotation.raw_identity(key)
    return "" if raw is None else _TRACK_ID.validate_python(raw)


def _warn_about_unread_identity(
    annotations: Sequence[_Annotation], identity_key: IdentityKey, file_name: str
) -> None:
    """Warn once when instances carry identity under keys other than the named one."""
    unread: set[IdentityKey] = set()
    for annotation in annotations:
        if _identity(annotation, identity_key):
            continue
        for key in _IDENTITY_KEYS:
            if key == identity_key:
                continue
            raw = annotation.raw_identity(key)
            if raw is not None and raw != "":
                unread.add(key)
    if unread:
        found = ", ".join(repr(key) for key in _IDENTITY_KEYS if key in unread)
        warnings.warn(
            f"{file_name}: instances have no identity under {identity_key!r}, but "
            f"carry one under {found}; pass identity_key= to read it, or their "
            "track_id stays empty",
            UserWarning,
            stacklevel=3,
        )


def _read_object(
    annotation: _Annotation,
    selected: Sequence[int],
    category: str,
    identity_key: IdentityKey,
) -> AnnotationObject:
    """One COCO annotation as one instance."""
    flat = annotation.keypoints
    triplets = [flat[i : i + 3] for i in range(0, len(flat), 3)]

    keypoints: list[Keypoint] = []
    for index in selected:
        if index >= len(triplets) or len(triplets[index]) < 3:
            keypoints.append(Keypoint.absent())
            continue
        x, y, flag = triplets[index]
        visibility = _visibility(flag)
        # An unlabelled point arrives as (0, 0, 0). Those coordinates are
        # filler, not a position, and must not reach a box.
        keypoints.append(
            Keypoint.absent()
            if visibility == 0
            else Keypoint(x=x, y=y, visibility=visibility)
        )

    box = annotation.bbox
    return AnnotationObject(
        keypoints=tuple(keypoints),
        category=category,
        track_id=_identity(annotation, identity_key),
        source_id=str(annotation.id),
        bbox=(
            Bbox(x=box[0], y=box[1], width=box[2], height=box[3])
            if len(box) >= 4
            else None
        ),
    )
