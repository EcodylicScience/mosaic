"""What names one *variant* of a dataset's standardized tracks.

Three producers write into ``tracks/``: a registered converter reading an
upload, the TREx tracker, and an inference op running a detection model. Each
records *which recipe* produced a table, so two tracker runs with different
settings, or a re-conversion with different parameters, are distinct variants
and neither is discarded.

The identity here is **params-only and scope-free**, so one value names one
variant across every sequence it covers rather than one per sequence. Source
*content* is tracked separately; this names the recipe, not the input.

Shape is ``<op>.<version>-<digest>``, the same as an op run identifier and for
the same reasons -- the version is a visible segment so two producer versions
are distinguishable and readable on disk, and it stays out of the digest so a
version bump does not re-derive anything. The value is also a directory level
(``tracks/<op>.<version>-<hash>/``), so it is minted in full, with no ambiguity
about which variant a row belongs to.

**Omit an absent term; never pass it empty.** ``json.dumps(..., sort_keys=True)``
digests an absent key differently from a key whose value is empty, which is the
same mechanism that lets ``compute_run_id`` add ``_scope_entries`` only for
scope-dependent features without disturbing the others. So a producer that
chains from another tracks variant can gain that term later without moving the
identifier of one that does not.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mosaic.core.narrowing import is_str_mapping
from mosaic.core.release import release_numbers

from ._utils import json_ready
from .index_commit import IndexBuild, write_index_file
from .op_identity import op_run_id, parse_op_run_id
from .rows_file import IndexMutation, VariantCorrection, VariantParams
from .variant_sidecar import VariantSidecar

__all__ = [
    "CHAINED_OPS",
    "SET_ONLY_TERMS",
    "TracksRecipe",
    "convert_variant_payload",
    "converted_format",
    "converter_op",
    "infer_variant_payload",
    "names_model_by_path",
    "read_tracks_variant",
    "recipe_without_camera",
    "read_variant_sidecar",
    "recorded_camera",
    "recorded_media",
    "recorded_model_id",
    "recorded_op_params",
    "recorded_source",
    "chained_variant_payload",
    "tracker_variant_payload",
    "variant_params_record",
    "tracks_run_id",
    "tracks_variant_media",
    "tracks_variant_record",
    "tracks_variant_root",
    "write_tracks_variant",
]


def tracks_run_id(
    op: str,
    version: str,
    payload: Mapping[str, object],
    upstream: str | None = None,
) -> str:
    """Mint the identity of one tracks variant.

    Args:
        op: What produced it -- ``convert-<src_format>``, ``trex``, or an
            inference kind. Becomes a readable segment of the directory name,
            so two producers are distinguishable without decoding a digest.
        version: The producer's *declared* version. A visible segment, kept out
            of the digest.
        payload: Everything about the recipe that determines the table. Sort any
            collection in it: the suite runs under ``PYTHONHASHSEED=random``, so
            an unordered term names a different variant in every process.
        upstream: The tracks variant this one was computed from, when a producer
            chains. Omitted from the digest entirely when None -- see the module
            docstring for why that is not the same as hashing an empty value.
    """
    terms: dict[str, object] = dict(payload)
    if upstream is not None:
        terms["upstream"] = upstream
    return op_run_id(op, version, terms)


def convert_variant_payload(
    params_identity: Mapping[str, object], correction: int = 0
) -> dict[str, object]:
    """What determines a table produced by converting an upload.

    The three payload builders exist as named functions rather than dict literals
    at their mint sites so the golden corpus can pin the **wrapper**, not just
    ``tracks_run_id``. Renaming this ``"params"`` key would move every tracks
    variant on disk, and a corpus that only called ``tracks_run_id`` with a
    hand-built payload would stay green through it.

    *correction* is the revision of a promoted correction, and 0 when the upload
    is not one. It reaches the identity so a corrected table is a **different
    variant** from the uncorrected one rather than the same table with different
    contents: both are legitimate, comparable and selectable side by side, which
    is what ``tracks/`` being a contract root means. Omitted from the payload
    entirely when it is 0, so every variant minted before corrections existed
    keeps the identifier it has.
    """
    payload: dict[str, object] = {"params": dict(params_identity)}
    if correction:
        payload["correction"] = correction
    return payload


def tracker_variant_payload(settings: Mapping[str, object]) -> dict[str, object]:
    """What determines a table bridged from an integrated tracker: its settings.

    Passed through unwrapped, so the value this mints is byte-identical to the
    tracker's own ``<tool>_run_id(settings)``. That is deliberate rather than
    incidental: ``tracks/sleap.<v>-<digest>/`` and
    ``_tracking/sleap/sleap.<v>-<digest>/`` then read as obviously the same run,
    and the op run identity and the tracks variant identity are one digest
    rather than two. Wrapping the settings would mint a second digest for one
    recipe and produce two near-identical directory names.

    Every tracker's settings are scope-free -- knobs only, and the model as a
    content digest, never a path or a video -- so one value names one variant
    across every sequence the run covered.

    This exists as a named function rather than a bare call to
    :func:`tracks_run_id` so the golden corpus can pin the **wrapper**: were the
    unwrapped passthrough ever to become a wrap, a corpus that only called
    ``tracks_run_id`` with a hand-built payload would stay green through it while
    every tracked variant on disk moved. One function rather than three, because
    the three were the same body under three names, and a fourth tracker copying
    one of them is how that stops being noticed.
    """
    return dict(settings)


_PARAMS: Final = "params"
"""The key of an inference variant's payload that contains its op params."""

_MODEL: Final = "model"
"""The key of an inference variant's payload that names its model."""


def infer_variant_payload(
    params_identity: Mapping[str, object],
    model_id: str,
    media: str = "",
    camera: str = "",
) -> dict[str, object]:
    """What determines a table bridged from an inference run.

    The op params plus the model that produced the predictions, matching
    ``infer_run_id`` term for term and for the same reason: leaving the model
    out would let two detectors share one identifier.

    *media* is the media variant that the predictions were made on, and empty
    when they were made on the entry's original media. *camera* is the camera of
    each entry that the predictions were made on, and empty when the run read
    each entry's only camera. Each term is omitted from the payload when empty,
    so every tracks variant minted before the term existed keeps its identifier.

    *model_id* is what **names** the model, never where it sits: a training run
    identity, or the weights' content digest when there is no run to name them.
    Scheme 1 digested the path string, which meant swapping ``best.pt`` in
    place reused the identifier and moving unchanged weights minted a new one
    -- wrong in both directions, and the first is the one that reports a cache
    hit over another model's output.
    """
    payload: dict[str, object] = {_PARAMS: dict(params_identity), _MODEL: model_id}
    if media:
        payload["media"] = media
    if camera:
        payload["camera"] = camera
    return payload


def chained_variant_payload(
    params_identity: Mapping[str, object],
) -> dict[str, object]:
    """What determines a table that an op computed from another tracks variant.

    Its op params and nothing else. The other half of what determines it, the
    variant it was computed from, is the ``upstream`` term :func:`tracks_run_id`
    adds separately, so one recipe is recognized as the same recipe applied to
    two sources. ``resample-tracks``, ``assign-arenas`` and ``assign-identities``
    mint through it.

    A named wrapper for the reason the other three give: the golden corpus pins
    the wrapper, so a later change to how a chained variant is addressed fails
    there instead of moving every such directory on disk.
    """
    return {"params": dict(params_identity)}


CHAINED_OPS: Final = frozenset(
    {"assign-arenas", "assign-identities", "resample-tracks"}
)
"""The op kinds whose tracks variant :func:`chained_variant_payload` names.

Each of them reads the variant that its ``source_tracks_run_id`` param names, or
the one that its scope resolves to when the param is unset, and passes it to
:func:`tracks_run_id` as ``upstream``. The ops live outside ``core``, so their
kinds are listed here.
"""


def recorded_source(sidecar: VariantSidecar) -> str | None:
    """Return the source variant that a chained variant's record names.

    ``""`` names the unlabeled tables. ``None`` is a record that names no source,
    as the record of a run with ``source_tracks_run_id`` unset.
    """
    source = sidecar.params.get("source_tracks_run_id")
    return source if isinstance(source, str) else None


_CONVERT_PREFIX: Final = "convert-"
"""What a conversion's producer segment starts with, before its ``src_format``."""


def converter_op(src_format: str) -> str:
    """The ``op`` segment naming a conversion from *src_format*.

    Prefixed rather than bare, so a tracks variant produced by converting an
    upload cannot collide with one produced by an op that happens to share the
    format's name, and so the directory says what kind of thing made it.
    """
    return f"{_CONVERT_PREFIX}{src_format}"


def converted_format(producer: str) -> str | None:
    """The ``src_format`` that the conversion producer *producer* names, or ``None``.

    The inverse of :func:`converter_op`: ``None`` for a producer that is no
    conversion, such as a tracker, an inference op or ``resample-tracks``.
    """
    src_format = producer.removeprefix(_CONVERT_PREFIX)
    return None if src_format == producer else src_format


def tracks_variant_root(tracks_root: Path, run_id: str) -> Path:
    """Where a variant's metadata and its parquet tables live."""
    return tracks_root / run_id


def variant_params_record(
    tracks_root: Path,
    run_id: str,
    op: str,
    version: str,
    params_identity: Mapping[str, object],
    observed: Mapping[str, str] | None = None,
) -> VariantParams:
    """The record of a write of a tracks variant's ``params.json``.

    It carries the arguments of :func:`write_tracks_variant`, with the params made
    JSON-ready. Its ``tracks_root`` is the path the caller has, and the writer of
    the index restamps it relative to the dataset.
    """
    ready = json_ready(dict(params_identity))
    return VariantParams(
        tracks_root=tracks_root.as_posix(),
        run_id=run_id,
        operation=op,
        version=version,
        params_identity=dict(ready) if is_str_mapping(ready) else {},
        observed=None if observed is None else dict(observed),
    )


def write_tracks_variant(
    tracks_root: Path,
    run_id: str,
    op: str,
    version: str,
    params_identity: Mapping[str, object],
    observed: Mapping[str, str] | None = None,
    correction: int = 0,
) -> Path:
    """Record what a tracks variant is, beside the tables it names.

    Idempotent: one variant is described once, however many sequences it covers,
    and re-running a conversion rewrites the same content.

    A rewrite replaces what was observed, except the models that made the
    variant (:func:`observed_models`), which it keeps as a union, those recorded
    first. One SLEAP model set named once by run ids and once by the paths of the
    same artifacts is one variant, because its digest covers the artifacts only,
    and the second record names each member by its digest. The union keeps the
    run ids that :func:`~mosaic.core.pipeline.tracks_index.tracks_made_with`
    reads.

    The write is one :func:`~mosaic.core.pipeline.index_commit.write_index_file` of
    the tracks index that returns no frame, so the index is neither read for its
    rows nor created. Under the index's lock the record is merged over the file, and
    for a tracked index the file is a sidecar of a generation. Two runs minting one
    variant at once keep the models of both. The variant's folder is made in both
    modes, so the commit finds it. In attempt mode the arguments are recorded in
    the attempt's rows file, and the commit writes the file.

    Args:
        tracks_root: The dataset's ``tracks`` root.
        run_id: The variant identity from :func:`tracks_run_id`.
        op: The producer segment.
        version: The producer's declared version.
        params_identity: The hashed payload, persisted so a variant is
            explicable from disk rather than only comparable.
        observed: What the *installed* tooling reported -- a TREx build string,
            an ultralytics release, a model digest. Provenance, never identity:
            folding it in would re-derive every variant on an unrelated upgrade
            of a tool that produced byte-identical output.
        correction: The revision of the promoted correction that the variant
            converts, ``0`` for every other variant. A revision is recorded in a
            :class:`~mosaic.core.pipeline.rows_file.VariantCorrection` after the
            parameters, in the same write, and the key is absent at ``0``, so the
            file of a variant that is no correction is the one written before
            corrections were recorded. A rewrite without it keeps the key that the
            file holds.

    The scheme marker rides inside this file rather than as a sibling dotfile.
    Tracks variants are born under scheme 1, so there is no pre-scheme state to
    distinguish, and one file is one thing to keep consistent.
    """
    root = tracks_variant_root(tracks_root, run_id)
    root.mkdir(parents=True, exist_ok=True)
    records: list[IndexMutation] = [
        variant_params_record(
            tracks_root, run_id, op, version, params_identity, observed
        )
    ]
    if correction:
        records.append(VariantCorrection(tracks_root.as_posix(), run_id, correction))
    write_index_file(
        tracks_root / "index.csv",
        lambda _base: IndexBuild(None, None, mutations=records),
    )
    return root / "params.json"


def read_variant_sidecar(path: Path) -> VariantSidecar | None:
    """Return the variant sidecar at *path*, or ``None`` when absent or unreadable."""
    if not path.exists():
        return None
    try:
        return VariantSidecar.model_validate_json(path.read_text())
    except (OSError, ValueError):
        return None


def names_model_by_path(sidecar: VariantSidecar) -> bool:
    """Whether *sidecar* names its model by a digest of the model's path.

    An inference variant recorded under tracks identity scheme 1 names a model
    handed in by path this way (see :data:`TRACKS_IDENTITY_SCHEME`). The digest
    names neither the training run nor the weights' content, so no run id or
    content digest matches it. A model handed in by run id was named by the run
    id under scheme 1 too.
    """
    model = sidecar.params.get(_MODEL)
    return (
        sidecar.identity_scheme == "1"
        and sidecar.op.startswith("infer-")
        and isinstance(model, str)
        and parse_op_run_id(model) is None
    )


_MODEL_ID: Final = "model_id"
"""The ``observed`` key a tracker records its model's identity under.

That identity is the training run id when the model was named by one, and
otherwise a content digest. SLEAP, Lightning Pose and Ultralytics record it.
"""


def recorded_model_id(sidecar: VariantSidecar) -> str:
    """Return the model identity a tracker recorded in *sidecar*, or ``""``."""
    return sidecar.observed.get(_MODEL_ID, "")


def read_tracks_variant(tracks_root: Path, run_id: str) -> VariantSidecar | None:
    """Return what :func:`write_tracks_variant` recorded for tracks variant *run_id*.

    ``None`` when the record is absent or unreadable.
    """
    return read_variant_sidecar(tracks_variant_record(tracks_root, run_id))


def tracks_variant_record(tracks_root: Path, run_id: str) -> Path:
    """The ``params.json`` of tracks variant *run_id*."""
    return tracks_variant_root(tracks_root, run_id) / "params.json"


def recorded_op_params(sidecar: VariantSidecar) -> Mapping[str, object]:
    """Return the op parameters recorded in a variant's payload, by name.

    A payload built by :func:`convert_variant_payload`,
    :func:`infer_variant_payload` or :func:`chained_variant_payload` contains them
    under ``params``. A tracker's payload is its settings
    (:func:`tracker_variant_payload`), and no tracker declares a parameter
    named ``params``.
    """
    nested = sidecar.params.get("params")
    return nested if is_str_mapping(nested) else sidecar.params


def tracks_variant_media(tracks_root: Path, run_id: str) -> str:
    """Return the media variant that tracks variant *run_id* was made from, or ``""``.

    The value is read from the payload that :func:`write_tracks_variant` recorded
    (:func:`recorded_media`). The function returns ``""`` for a variant made from
    the entry media, and for one whose sidecar is absent or unreadable.
    """
    sidecar = read_tracks_variant(tracks_root, run_id)
    return recorded_media(sidecar) if sidecar is not None else ""


def recorded_media(sidecar: VariantSidecar) -> str:
    """Return the media variant that a variant's payload names, or ``""``.

    A tracker's or an inference op's payload contains its ``media`` term when it
    names a variant, and none when the run read the entry media.
    """
    media = sidecar.params.get("media", "")
    return media if isinstance(media, str) else ""


def recorded_camera(sidecar: VariantSidecar) -> str:
    """Return the camera that a variant's payload names, or ``""``.

    A tracker's or an inference op's payload contains its ``camera`` term when
    the run named a camera, and none when it read each entry's only camera.
    """
    camera = sidecar.params.get("camera", "")
    return camera if isinstance(camera, str) else ""


SET_ONLY_TERMS: Final = frozenset({"camera", "media"})
"""The payload terms that a tracker or an ``infer-*`` op records only when set.

A payload without one of them says that the run left it unset. Every other term is
recorded by each run of a version, whatever its value
(``tests/meta/test_set_only_terms.py``).
"""


@dataclass(frozen=True, slots=True)
class TracksRecipe:
    """What a tracks variant was made with, apart from the camera it read.

    Attributes:
        op: The producer.
        version: The producer's version.
        payload: The recorded payload without its ``camera`` term.
    """

    op: str
    version: str
    payload: Mapping[str, object]

    def is_repeated_by(self, other: TracksRecipe) -> bool:
        """Return whether *other* is this recipe at the same or a later version.

        At one version the payloads are equal. A later version may record params
        that this one does not have, which are no difference, and it records each
        param that this one has with the same value. A term of
        :data:`SET_ONLY_TERMS` that one payload lacks is unset there, and it is
        compared in both directions. The keys within one setting are part of its
        value. An earlier version repeats nothing, and neither does another version
        when this one has no release numbers to compare.
        """
        if self.op != other.op:
            return False
        if self.version == other.version:
            return self.payload == other.payload
        numbers = release_numbers(self.version)
        if not numbers or release_numbers(other.version) <= numbers:
            return False
        if any(
            self.payload.get(term) != other.payload.get(term) for term in SET_ONLY_TERMS
        ):
            return False
        return _records_each(other.payload, self.payload)


def _records_each(later: Mapping[str, object], earlier: Mapping[str, object]) -> bool:
    """Return whether *later* records every term of *earlier* with the same value.

    An ``infer-*`` payload contains its op params under ``params``, which are
    compared one by one.
    """
    for name, value in earlier.items():
        if name not in later:
            return False
        recorded = later[name]
        if name == _PARAMS and is_str_mapping(value) and is_str_mapping(recorded):
            if not _records_each(recorded, value):
                return False
        elif recorded != value:
            return False
    return True


def recipe_without_camera(run_id: str, sidecar: VariantSidecar) -> TracksRecipe | None:
    """Return what a variant was made with, apart from the camera it read.

    Args:
        run_id: The variant, whose name gives the producer and its version.
        sidecar: The variant's record.

    Returns:
        The recipe, or ``None`` for a *run_id* that names no version.
    """
    parsed = parse_op_run_id(run_id)
    if parsed is None:
        return None
    payload = {name: term for name, term in sidecar.params.items() if name != "camera"}
    return TracksRecipe(parsed.kind, parsed.version, payload)
